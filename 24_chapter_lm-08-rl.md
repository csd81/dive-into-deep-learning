# Preference Optimization and Reinforcement Learning <a id="chap_lm_rl" name="chap_lm_rl"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Reward Models](#sec_lm_reward_models)
- [RLHF with PPO at Language-Model Scale](#sec_lm_rlhf_ppo)
- [Direct Preference Optimization and Its Variants](#sec_lm_dpo)
- [RL with Verifiable Rewards](#sec_lm_rlvr)
- [RL Training Systems](#sec_lm_rl_systems)
- [Reward Overoptimization](#sec_lm_overoptimization)
- [Safety Evaluation and Red-Teaming](#sec_lm_safety)

The reader derived GRPO and DPO on a toy verifier task in Advanced and saw the KL-regularized optimum in closed form; on a real language model the reward is a second network that can be wrong, sampling takes most of every step, four copies of the model compete for one GPU, and the policy learns whatever the reward left unsaid. This chapter runs the methods the reader already knows on Qwen3-0.6B and measures the symptoms that decide which variant is usable.

The sections follow the post-training pipeline in the order the questions arise. [Section 25.1](#sec_lm_reward_models) learns a reward from comparisons and measures what it reads beyond quality; [Section 25.2](#sec_lm_rlhf_ppo) fits four models on one GPU and folds a per-token KL penalty into the reward; [Section 25.3](#sec_lm_dpo) trains the policy directly on pairs with no reward model and no sampling; [Section 25.4](#sec_lm_rlvr) replaces the learned reward with a verifier and measures the aggregation of the gradient; [Section 25.5](#sec_lm_rl_systems) separates generation from the update and prices the policy lag; [Section 25.6](#sec_lm_overoptimization) asks how far a proxy reward can be optimized before an independent referee disagrees; and [Section 25.7](#sec_lm_safety) measures harmful compliance and over-refusal as a pair. Distillation and reasoning are [Chapter 26](24_chapter_lm-09-reasoning.md#chap_lm_reasoning), agent loops are [Chapter 27](24_chapter_lm-10-agents.md#chap_lm_agents), and the serving engine is [Chapter 30](24_chapter_lm-13-serving.md#chap_lm_serving); the four-role memory and the lag model rest on the sharded training state of [Section 23.2](24_chapter_lm-06-parallelism.md#sec_lm_fsdp).

Running examples use the Qwen3 ladder through `d2l.load_hf`: the instruction-tuned checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft) on Qwen3-0.6B-Base for the preference and RL notebooks, with LoRA adapters at T1; Qwen3-1.7B-Base under a plain-text prompt for the R1-Zero-style replicate of [Section 25.4](#sec_lm_rlvr) and the node-scale runs of [Section 25.5](#sec_lm_rl_systems); and the part's Qwen3.8-27B judge for the referee and safety verdicts. The reward heads of [Section 25.1](#sec_lm_reward_models) are trained on the same SFT checkpoint, and every T2 or T3 run commits its logs, adapters and queries to `DATA_HUB` so the analysis cells run without a GPU.


## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read the *RLHF Book*, the TRL documentation and *Illustrating RLHF*.
Between them they give the vocabulary of preference optimization, the library
oracle for every trainer, and the four-model picture of the RLHF pipeline. The
second part of this section is a reading notebook with no training run.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) and its [assignment 5: alignment and reasoning RL](https://github.com/stanford-cs336/assignment5-alignment) shape the SFT, DPO and GRPO assignment of this chapter and its optional safety part.
- [Stanford CS224N, Winter 2026](https://web.stanford.edu/class/cs224n/) and [Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26) give the post-training and social-impact lectures behind [Section 25.7](#sec_lm_safety); [Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/) gives the off-policy-correction lectures behind [Section 25.5](#sec_lm_rl_systems).

**Reward models and preference optimization**

- The [RLHF Book](https://rlhfbook.com/) (Nathan Lambert) organises the vocabulary of implicit rewards, rejection sampling and direct alignment; read its reward-model, policy-gradient and regularization chapters beside [Section 25.1](#sec_lm_reward_models) through [Section 25.5](#sec_lm_rl_systems).
- [Illustrating RLHF](https://huggingface.co/blog/rlhf) draws the four-model picture that [Section 25.2](#sec_lm_rlhf_ppo) turns into a memory table, and [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) gives the k1, k2 and k3 estimators that section extends to gradients.
- [Reward Hacking in RL](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) catalogues the exploits of [Section 25.1](#sec_lm_reward_models) and [Section 25.6](#sec_lm_overoptimization); [Adversarial Attacks on LLMs](https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/) surveys the jailbreak families and defences of [Section 25.7](#sec_lm_safety).

**Libraries and training systems**

- The [TRL documentation](https://huggingface.co/docs/trl/index) ([repository](https://github.com/huggingface/trl)) supplies `RewardTrainer`, `DPOTrainer` and `GRPOTrainer` as the library oracle in every section; pin the release, since the PPO trainer page exists only on the main documentation, and compare PPO against OpenRLHF instead.
- The [verl documentation](https://verl.readthedocs.io/en/latest/) ([repository](https://github.com/verl-project/verl)) and [vLLM's RLHF guide](https://docs.vllm.ai/en/latest/training/rlhf.html) give the production layouts and weight-synchronization hooks of [Section 25.5](#sec_lm_rl_systems).

**Evaluation and safety**

- [HarmBench](https://github.com/centerforaisafety/HarmBench) supplies public should-refuse behaviours with attack suites, and [XSTest](https://github.com/paul-rottger/xstest) the public should-comply set, for [Section 25.7](#sec_lm_safety).

The reader has run PPO in [Section 25.2](#sec_lm_rlhf_ppo), DPO in [Section 25.3](#sec_lm_dpo), GRPO in [Section 25.4](#sec_lm_rlvr), a lag sweep in [Section 25.5](#sec_lm_rl_systems) and
the safety evaluation of [Section 25.7](#sec_lm_safety). Each of those sections left one question outside
its scope, and the field moved in 2026. This notebook names the results a
practitioner will meet, one contribution per entry: what the work adds, which
section it extends, and what it does not settle. Nothing here is a method to
implement; the sections are the notebook, this is the reading, and no speed
figure is quoted because the layouts and the hardware differ.

The first group extends the lag discussion of [Section 25.5](#sec_lm_rl_systems); the second returns to
written principles in [Section 25.7](#sec_lm_safety) and ensembles in [Section 25.6](#sec_lm_overoptimization); the third covers the compute
curve of [Section 25.4](#sec_lm_rlvr) and a sampling-time watermark.

### Asynchronous Corrections <a id="fr-async-corrections" name="fr-async-corrections"></a>

#### Variance-Controlled Off-Policy Updates <a id="fr-stable-asynchrony" name="fr-stable-asynchrony"></a>

[Section 25.5](#sec_lm_rl_systems) ended with the effective-sample-size fraction as the number predicting how
much a lagged batch contributes. The Stable Asynchrony work of 2026 makes that
number act on the update: the learning rate scales with the effective sample
size and a closed-form baseline is added, so a batch whose weights have spread
takes a smaller step. What it changes is the step size, not the objective or
the layout; what it leaves open is how to set the lag budget before a run, or
split GPUs to produce a given lag. The ICML 2026 poster is the primary source
for the comparison of clipping and masking across lag: both hold at small lag
and neither is robust at high lag. That finding is the boundary behind the
design-space paragraph of [Section 25.5](#sec_lm_rl_systems), and it is a reason to read the two
together.

#### Off-Policy RL Without Importance Ratios <a id="fr-oapl" name="fr-oapl"></a>

The corrections of [Section 25.5](#sec_lm_rl_systems) all keep an importance ratio, clipped or masked. OAPL
drops the ratio and trains on responses from a policy other than the current
one. What it adds is evidence that an off-policy objective can learn without a
weight on the sampled token; what it changes is the correction term, which is
gone. It does not settle the lag at which the approximation fails, nor how its
objective relates to the weighted one; it is the extreme end of the design
space, where the question becomes how fresh the data must be rather than how
to weight them.

#### Single-Rollout Asynchronous Optimization <a id="fr-sao" name="fr-sao"></a>

[Section 25.4](#sec_lm_rlvr) sampled a group of K responses per prompt, and the group is both what
makes the baseline small and what makes generation the large term in the step.
SAO trains agentic reinforcement learning with one rollout per prompt under
asynchronous optimization. What it changes is the number of samples per
prompt, and with it the need for a group baseline; what it leaves open is the
variance price when the group of [Section 25.4](#sec_lm_rlvr) is no longer available. It
belongs beside [Section 25.5](#sec_lm_rl_systems) because the cost it removes is generation and the staleness
it adds is the lag the layout produces.

#### The Systems to Read <a id="fr-systems" name="fr-systems"></a>

Code is part of the reading. The AReaL repository is an asynchronous system
built on versioned rollouts and a decoupled objective, and the verl
documentation describes hybrid engines with the colocated and split placements
timed in [Section 25.5](#sec_lm_rl_systems). Neither is a number to copy; read them for batch versioning,
sleep-and-wake and the configuration fields that change when a layout changes.

### Principles, Labels and Ensembles <a id="fr-principles" name="fr-principles"></a>

#### Constitutional AI <a id="fr-constitutional" name="fr-constitutional"></a>

Constitutional AI (Bai et al., 2022) replaces a human preference set with a
written constitution: the principles label pairs of responses, and the policy
is then trained with reinforcement learning from AI feedback. What it adds is
a labeller that can be read and revised and is itself checked; in the two
rates of [Section 25.7](#sec_lm_safety) it changes who writes the label on a should-refuse request and
how consistently the label follows the principle. What it leaves open is
coverage: a principle the constitution never mentions is a request the
labeller never sees, and the principle-labelled judge's agreement with dataset
labels is the one number that measures how far the judge applies the document.

#### Deliberative Alignment <a id="fr-deliberative" name="fr-deliberative"></a>

Deliberative alignment (Guan et al., 2024) moves the rules in front of the
model: it reasons over a written specification before answering, so the rule
is read at inference and not only baked into the weights. What it adds to [Section 25.7](#sec_lm_safety)
is an application of the same principles to requests outside the training
distribution; in the two rates it acts through the reasoning step, which can
lower harmful compliance without raising over-refusal when the rules separate
the two cases. What it leaves open is whether the reasoning is faithful to the
rule; the measure of that is the principle-labelled judge's agreement with
dataset labels.

#### Reward-Model Ensembles <a id="fr-ensembles" name="fr-ensembles"></a>

[Section 25.6](#sec_lm_overoptimization) combined three heads by mean, minimum or mean minus a spread. Helping or
Herding? (Eisenstein et al., 2023) asks whether ensembling mitigates reward
hacking and finds that it mitigates some of it and cannot eliminate it: an
error shared by every head survives every combination. What it adds is the
line between variance an ensemble removes and bias it does not; what it leaves
open is the number of heads and the aggregation that would cover a shared
blind spot. It is the evidence behind the remark in [Section 25.6](#sec_lm_overoptimization) that the
minimum is mitigation rather than elimination.

### Scaling and Watermarking <a id="fr-scaling-watermark" name="fr-scaling-watermark"></a>

#### The RL Compute Scaling Form <a id="fr-rl-scaling" name="fr-rl-scaling"></a>

[Section 25.4](#sec_lm_rlvr) introduced the sigmoid form for accuracy against RL compute. The Art of
Scaling Reinforcement Learning Compute for LLMs (2025) fits that shape across
tasks and asks which recipe choices change the asymptote and which only move
the curve along the compute axis. What it adds is the separation of a better
endpoint from a faster start; what it leaves open is extrapolation beyond the
largest budget run, which the exercise of [Section 25.4](#sec_lm_rlvr) can only check at twice
the committed budget. No number from the paper is a prediction for the book's
model.

#### Watermarking at Sampling Time <a id="fr-watermark" name="fr-watermark"></a>

A watermark is a sampling-time method: before each token is drawn, a hash of
the preceding token splits the vocabulary into a green list and a red list,
and the logits of green tokens receive a bias (Kirchenbauer et al., 2023).
Detection counts the green tokens in a text of T tokens with $z = (\lvert s\rvert\_{G} - \gamma T)/\sqrt{T\gamma(1-\gamma)}$, where γ
is the green-list fraction and $\lvert s\rvert\_{G}$ the green count; the scoring conventions
for counting tokens and their likelihoods are those of [Section 18.4](24_chapter_lm-01-pretrained.md#sec_lm_scoring). It is a
sampling-time and not a training-time method because the weights never change
and the bias travels with the generator; it survives light edits because a
bias on a fraction of tokens persists through small rewrites, and it does not
establish provenance under a paraphrase that rewrites many of them.

#### Preference Data, Length Bias and Judge Bias <a id="fr-preference-judges" name="fr-preference-judges"></a>

The preference sets of [Section 25.1](#sec_lm_reward_models) and the judged win rates of [Section 25.3](#sec_lm_dpo) share a known
confound: longer answers are preferred and judges favour the response in the
first position. Length-Controlled AlpacaEval (Dubois et al., 2024) fits a
regression of the win against a baseline on the log length ratio and reports
the win rate at equal length, the length-controlled win rate that the
chapter's evaluation reports beside the raw one. It adds a way to separate
content from length in a win-rate number; it does not remove the judge's other
biases or make the length-matched estimate independent of the baseline.
MT-Bench's judge study (Zheng et al., 2023) measures the position, verbosity
and self-enhancement biases of model judges and shows that swapping the two
responses detects the position bias; the chapter's both-order rule and its
half-credit for disagreements come from that protocol. What it does not settle
is whether a stronger judge has less bias or only different biases, which is
why [Section 25.6](#sec_lm_overoptimization) keeps a second referee and a human-labelled check.

#### Reward-Model Overoptimization as a Scaling Law <a id="fr-rm-overoptimization" name="fr-rm-overoptimization"></a>

The Goodhart curve of [Section 25.6](#sec_lm_overoptimization) was fitted at scale by Gao, Schulman and Hilton
(2023), who optimise against reward models with best-of-n and with RL and
plot the true reward against the KL from the reference in the $d = \sqrt{D\_{\text{KL}}}$ axes the
section uses. What the work adds is the empirical form of the two curves and
the finding that the gap between the proxy and the gold reward grows
systematically with the optimization budget; what it changes for this chapter
is the choice of the horizontal axis, without which the proxy's rise hides the
referee's fall. What it does not settle is the behaviour of a much larger
reward model or a different label distribution: a bigger head's curve may
shift, and the fit's parameters α and β are properties of a particular
proxy, data set and policy family, not constants of language. The notebook's
simulated gold reward checks the fit's recovery before the real sweep is read,
and its remedy arms are read as movements of β, not as universal fixes.

#### Verifiable Rewards and Preference Training at Scale <a id="fr-verifiable-rewards-scale" name="fr-verifiable-rewards-scale"></a>

The small-scale loops of [Section 25.3](#sec_lm_dpo) and [Section 25.4](#sec_lm_rlvr) are the same recipes used in released
post-training pipelines. Tulu 3 (Lambert et al., 2024) reports a pipeline of
supervised instruction tuning, preference optimization and reinforcement
learning with verifiable rewards on a 70B-class model, with the data mixture,
the losses and the evaluation suites documented; it is the closest published
account of the full sequence this chapter teaches at a scale the chapter does
not run. DeepSeek-R1 (Guo et al., 2025) reports reasoning models trained with
group-relative policy optimization and rule-based rewards for mathematics and
code, a large-scale instance of the GRPO loop with the group advantage and the
verifier of [Section 25.4](#sec_lm_rlvr), together with a cold-start SFT stage. What these reports add
is evidence that the recipes generalize to models and token budgets far beyond
the chapter's 0.6B; what they leave open is which ingredient carries the gain
at a fixed compute budget, since their ablations are partial and their
evaluation prompts are not all reproducible. Read them beside [Section 25.4](#sec_lm_rlvr) for the
reward design and the length and entropy diagnostics, and beside [Section 25.6](#sec_lm_overoptimization) for what
the reports do and do not measure about true quality. No number from either
report is a prediction for the book's model, and the chapter quotes none as
one.

#### Where to Start <a id="fr-start" name="fr-start"></a>

A reader with an hour should put the Stable Asynchrony poster beside [Section 25.5](#sec_lm_rl_systems),
Constitutional AI and Deliberative Alignment beside [Section 25.7](#sec_lm_safety), and the RLHF Book's
over-optimization chapter beside [Section 25.6](#sec_lm_overoptimization); the AReaL and verl repositories are what
to open when a layout is to be changed. The remaining entries each answer one
question the chapter left, and nothing in them is needed for the exercises.

## Reward Models <a id="sec_lm_reward_models" name="sec_lm_reward_models"></a>

The reader fitted a Bradley-Terry reward from comparisons on a gridworld in
[Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized),
where the reward was a table with one entry per state and action. Here the
reward is a scalar head on the last token of a 0.6B language model, and it must
generalize from 10,000 comparisons of chatbot answers to answers it has never
seen. A first cell shows how easy it is to look competent on such a set: a
predictor that only reads the response length already gets a majority of the
public pairs right. The questions of this section are what the trained head
rewards beyond length, and how to find out rather than assume.

### The Reward Head and the Pairwise Loss <a id="rm-head" name="rm-head"></a>

`d2l.RewardModel` puts a scalar head on the hidden state of the last non-pad
token of a backbone, here the supervised instruction-tuned checkpoint of
[Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft). The
prompt and the response are rendered with the part's chat template exactly as
the policy will see them, so the reward reads the same tokens the policy
produces; the mask and the last non-pad index come from the template offsets
that `d2l.render_chat` returns, never from a string search. A test asserts that
the prompt ids followed by the response ids equal the full templated ids. With
left padding the last non-pad token is the last column; with right padding it
is a per-row index, and reading position $-1$ under left padding is the classic
silent bug that gives every pair the same reward.

A pair is two responses to the same prompt, the preferred $y\_w$ and the
rejected $y\_l$, with rewards $r\_w$ and $r\_l$. The pairwise logistic loss is

$$L = -\log \sigma(r\_w - r\_l),$$

with an optional margin that replaces the difference by $r\_w - r\_l - m$, and
an optional centering penalty on $r\_w + r\_l$ when the absolute level of the
reward is to be pinned. The loss compares rewards only through the difference:
adding any function of the prompt to $r$ leaves every loss and every gradient
unchanged. That is the identifiability result of
[eq_bradley_terry](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_bradley_terry):
the reward is defined up to a per-prompt shift, which is enough for choosing
between two responses to one prompt and not enough to compare rewards across
prompts.

Write $\Delta = r\_w - r\_l$. Its gradient is

$$\nabla L = -\left(1 - \sigma(\Delta)\right)\left(\nabla r\_w - \nabla r\_l\right),$$

a push that increases the margin whose strength vanishes as the pair becomes
well ordered, and its second derivative with respect to Δ is
$\sigma(\Delta)\sigma(-\Delta) \ge 0$, so the loss is convex in the margin. The
notebook checks the gradient against autograd in float64 to $10^{-10}$.

Preference data comes as prompt-grouped pairs, and its provenance is part of
the result. UltraFeedback's binarized `train_prefs` is labelled by a model and
HH-RLHF's `helpful-base` by people; the licence and the labeller are stated
with every table the notebook prints. Splits are by prompt, not by pair: in a
multi-turn set a prompt appearing in both train and test leaks its answers and
inflates accuracy. Ties count as wrong, since the loss assumes a strict
preference.

### The Agreement Ceiling <a id="rm-ceiling" name="rm-ceiling"></a>

A labelled comparison is not necessarily correct. Suppose the labeller flips a
true preference with probability $\varepsilon$, independently of the pair, and
suppose the true reward difference on a pair is $\Delta^\ast$. The largest
held-out accuracy any reward function can reach is

$$\varepsilon + (1 - 2\varepsilon)\\,\mathbb{E}\left[\sigma(|\Delta^\ast|)\right].$$

A pair with a large true margin is labelled correctly with probability near
$1 - \varepsilon$; a pair with a near-zero margin is basically a coin flip.
Plugging $\varepsilon = 0.2$ and $|\Delta^\ast| \in \\{0, 1, 2\\}$ gives ceilings
of $0.50$, $0.64$ and $0.73$: an accuracy of 70% can be the noise ceiling of the
data rather than a weak model. The notebook checks the ceiling against a
simulated fit on $N = 2 \cdot 10^5$ pairs within three standard errors, so that
a claimed gap between a reward model and the ceiling is not read where the
ceiling is what is low.

### Shift Invariance and Calibration <a id="rm-calibration" name="rm-calibration"></a>

The loss fixes the reward differences a pair shows and says nothing about
scale or absolute level, so two properties must be measured separately.
Shift invariance is exact and is the one the loss guarantees: a reward plus any
function of the prompt gives the same loss, which is why a reward cannot be
compared across prompts and why adding a per-prompt constant in a test leaves
the predictions unchanged. Calibration is not guaranteed at all. It is read
from a reliability diagram with 15 bins over the predicted probabilities and
from the expected calibration error, the weighted mean gap between predicted
probability and observed frequency in each bin. A head can order pairs well and
still be badly calibrated, which is what a reliability diagram shows and an
accuracy number hides.

### What the Reward Reads <a id="rm-probes" name="rm-probes"></a>

A reward model is a classifier of comparisons, and what it learned to classify
must be probed rather than assumed. Length is the first suspect. The notebook
measures, within each prompt, the rank correlation between the reward and the
log of the response length, and plots accuracy by bin of the log length ratio
between the two responses. Format is the second: the perturbation probes change
a response without changing its content, and the flip rate — the fraction of
pairs whose preference reverses — measures how much the score depends on the
perturbation. The list is a filler paragraph, markdown formatting, flattery, a
truncated last sentence, a wrong number, and agreeing with the user's
assertion. A 40-item sycophancy probe (`data/rm_probe.jsonl`) extends the last
of these. The lengths and the direction of the correlations are reported as
measured, not turned into a league table of reward models: a model trained for
one kind of answer may legitimately reward length on that set.

### Best-of-n <a id="rm-bon" name="rm-bon"></a>

The first use of a reward model is to pick among samples. Sample n answers
from the policy, score them with the head, and keep the highest-scoring one;
quality is then read by an independent judge, the part's Qwen3.8-27B, in both
orders so that its position bias is visible. The best-of-2 case makes the
arithmetic plain: if the reward orders a pair correctly with probability p,
it keeps the better response with probability p against $1/2$ for a random
pick. Against $n = 1$, the judged win rate of best-of-n is plotted with the
analytic KL cost of best-of-n on a second axis,

$$\log n - \frac{n - 1}{n},$$

which is the price of tilting the policy toward high reward, and is a bound
for this selection, not the reward models' promise. The improvement is measured
at $n \in \\{1, 2, 4, 8, 16, 32, 64\\}$ on a committed sample pool; the same
reward optimized against is what [Section 25.6](#sec_lm_overoptimization) exploits.

### Bradley-Terry, the Logistic Loss and What It Assumes <a id="rm-bt" name="rm-bt"></a>

The head is trained by maximum likelihood under a model of how a comparison is
made. Write $u(y) = r(x, y)$ for the score of a response to one prompt and $\Delta = u(y\_w) - u(y\_l)$ for the
score difference of a pair. The Bradley-Terry model says the probability that
the annotator prefers $y\_w$ is

$$\Pr(y\_w \succ y\_l \mid x) = \sigma(\Delta) = \frac{e^{u(y\_w)}}{e^{u(y\_w)} + e^{u(y\_l)}}.$$

The form has an equivalent generative reading: give each response an
independent Gumbel noise $\epsilon$ added to its score, and prefer the larger $u + \epsilon$.
The difference of two Gumbel variables is logistic, so the probability that
the preferred noise-adjusted score is larger is exactly $\sigma(\Delta)$. A Gaussian noise
instead gives the probit model; the derivation of the logit from a maximum
over noisy utilities is the reason the logistic link is the default rather
than a convenience.

The negative log-likelihood of a pair is $-\log\sigma(\Delta) = \log(1 + e^{-\Delta})$. It is decreasing in Δ, convex,
and its derivative with respect to Δ is $-(1 - \sigma(\Delta))$: a pair whose margin is already
three has weight $0.047$, a pair whose margin is zero has weight $0.5$, and a badly
ordered pair with margin $-3$ pushes with weight $0.95$. A dataset of N pairs
gives the average of these losses, which is the training objective. The
sample-level accuracies and the calibration curve measure different things
about the same fit: the loss is a proper scoring rule, so a model that is
confident and wrong pays for both the error and the confidence, while accuracy
counts only the sign of the margin.

Four assumptions are built into the loss. First, comparisons are local to a
prompt: the model defines a score difference within one $x$, and the
per-prompt shift $c(x)$ that it cannot identify is not a nuisance to be estimated
but a direction the data never touch. Second, the probability depends only on
the difference, so the scale of the score is fixed only by the data and the
model class, not by the loss's definition of it. Third, a pair is a strict
preference; a tie is either dropped, split into two half-observations with the
responses reversed, or fitted with a margin, and dropping it silently is a
choice a notebook has to state. Fourth, pairs are treated as conditionally
independent given the prompt, which understates the uncertainty when many
pairs share a prompt, since their margins move together. Ties in the label, a
position bias in how the annotator saw the two responses, or cycles among
three responses all violate one of the assumptions, and each has a cost the
evaluation of the next subsections measures.

The relative margin can be accompanied by a margin threshold m and a
centering term. With $L = -\log\sigma(r\_w - r\_l - m)$, the model learns a gap of at least m between the
preferred and rejected response; the margin is not a probability calibration
and usually requires a matching of the reward scores. The centering penalty
$\lambda\_c (r\_w + r\_l - 2 c)^2$ pins the average level of the two responses around a chosen constant $c$,
which removes the arbitrary per-prompt shift when a downstream use compares
rewards across prompts. Without it the loss is invariant to $r(x, y) \mapsto r(x, y) + c(x)$, and that
invariance is exact: the notebook's shift test adds a random per-prompt
constant to the head's scores and checks that loss and pair accuracy are
unchanged to floating-point precision.

A three-value example shows the saturation. With scores $0.2$ and $0.1$, $\Delta = 0.1$, $\sigma(\Delta) = 0.525$,
the loss is $0.644$ and the magnitude of the push is $0.475$; with a difference of $3$
the loss is $0.048$, the probability $0.953$ and the push $0.047$. Two well-ordered pairs
with large margins contribute almost nothing, and a training run rapidly
spends its gradient on the pairs whose margins sit near zero. Multi-response
rankings use the Plackett-Luce extension, in which the probability of a full
ranking multiplies the Bradley-Terry probabilities of each position against
the responses still unchosen; a listwise loss is a product of terms and tests
the same head, and the notebook keeps to pairs as the public preference sets
do.

### Training a Reward Model: Pairs, Epochs and the Optimizer <a id="rm-training" name="rm-training"></a>

A reward-model run is an SFT-like supervised job on pairs, with its own data
pitfalls. Each pair is rendered under the policy's chat template exactly as
the policy will see it: the prompt tokens followed by the response tokens,
with the supervised content ending at the end-of-turn token. Tokenization is
done on the prompt prefix and the response separately only when the boundary
is checked, because a byte-pair merge across the boundary changes the ids; the
head reads the hidden state of the last non-pad token of the response, and the
mask and index come from the template offsets. A response longer than the cap
is truncated from the end, and a pair whose preferred response is cut while
the rejected one is not is filtered out rather than trained with a wrong side.

The splits are by prompt. A pair is a two-part object attached to one
conversation, and two pairs from the same prompt are nearly the same example;
a split that puts one pair in train and another in test leaks the prompt's
features and inflates the measured accuracy. The notebook groups by prompt id
before splitting, holds out a fixed 2,000 pairs (or a prompt-level held-out
proportion when the set is smaller), and reports the prompt count beside the
pair count. Duplicate pairs, pairs reversed by a previous export and pairs
with identical responses are removed; a reversed pair with the labels kept is
a label error, and a maintained hash set of normalized pairs catches it.

The recipe for a 0.6B model follows the SFT recipe in scale. Full fine-tuning
for one epoch on the order of 10,000 pairs with a learning rate chosen on a
development grid is the T2 run; LoRA rank 16 on attention and the MLP at a
higher learning rate is the T1 run. The head is randomly initialized, so its
first steps are large and the value head's own calibration is not meaningful
until it has seen a few hundred pairs; this is another reason the first losses
are not compared against a converged reward model. Weight decay is applied to
the backbone but not to the norm or bias terms, the learning rate warms up
over a few percent of the steps, and the schedule is linear or cosine to zero.
A second epoch is tried only when validation accuracy still rises late in the
first; the task is small and the head overfits to prompt-level features beyond
that point.

The arithmetic of an epoch is short. Ten thousand pairs of, on average, 200
tokens per response and a cap of 512 make the sequence length 512; a
micro-batch of four pairs and an accumulation of four gives sixteen pairs per
update and about 625 updates for the epoch. At $6 P D$ FLOPs for full fine-tuning,
$P = 6 \cdot 10^8$ and $D = 6.4 \cdot 10^6$ tokens, the forward and backward cost about $2.4 \cdot 10^{16}$ FLOPs, a few
minutes on one modern GPU at a tenth of peak. The memory ledger is the one of
[Section 24.1](24_chapter_lm-07-finetuning.md#sec_lm_full_finetuning): about 9.5 GB of static state at 16 bytes per parameter for full
fine-tuning and about 1.2 GB for LoRA on a bf16 base. The reward head adds a
$d \times 1$ vector and its bias, a few thousand parameters.

What is tracked at validation is not only the mean loss. The notebook logs the
pairwise accuracy with its prompt-cluster interval, the mean and median
margin, the fraction of pairs with margin below zero, the length of both
responses and the reliability curve of the implied probabilities. A run whose
accuracy is flat while the margin mean grows is becoming more confident, not
better ordered; a run whose accuracy falls after the first step is usually at
a learning rate above the range for this head. Early stopping is on validation
accuracy or on the pairwise loss, both evaluated over prompt clusters, and the
checkpoint is the one that won, not the last.

The library oracle is TRL's `RewardTrainer`. It uses the same loss with a chosen head and
computes the pairwise accuracy on the validation columns; the notebook
reproduces its first twenty losses within bf16 tolerance and the final
accuracy on the same pairs. Two other references appear in code: Transformers'
`AutoModelForSequenceClassification(num_labels=1)` on a backbone with a scalar head, and the book's own head. Agreement among
all three is checked at the level of the padded-versus-alone bf16 difference,
not at a fixed tolerance, because padding changes the last-token index and
batching changes the kernel path.

Three silent errors recur in reward-model code and each has a test. Reading
position $-1$ with left padding gives every pair the pad vector and makes the
reward constant: the test compares the head's output on a right-padded batch
with the same rows alone. Applying the template to the prompt and response
together but masking the prompt with `-100` changes the sequence for the head:
the test compares the head's ids with the policy's render. Swapping the
columns of preferred and rejected is a sign flip that leaves the loss
symmetric: a fixture with a known pair checks that the preferred column is the
one whose reward is larger.

### Evaluating a Reward Model beyond Accuracy <a id="rm-eval" name="rm-eval"></a>

Pairwise accuracy is the first number but not the only one. On N pairs
grouped into P prompts, the accuracy is $\hat{a} = \frac{1}{N}\sum\_i \mathbf{1}[r(x\_i, y\_{w,i}) \gt r(x\_i, y\_{l,i})]$, and its interval comes from
resampling prompts rather than pairs. The cluster bootstrap draws prompts with
replacement and takes all pairs of a drawn prompt together, which reproduces
the correlation among pairs that share a prompt; a pair-level bootstrap would
shrink the interval by the within-prompt correlation and overstate confidence.
The notebook prints both intervals and says why the pair-level one is the
wrong one. With 2,000 held-out pairs in 800 prompts, a half-width of about one
point is the typical resolution; a difference smaller than that is not
claimed.

The accuracy's complement is as informative as its value. Divide the pairs by
the binned magnitude of the model's score difference, and look at accuracy
inside each bin: a model whose accuracy is high only where its margin is
large, and near $1/2$ on small-margin pairs, is behaving as the logistic model
says, while a model with a constant accuracy across bins is fitting something
other than magnitude. The margin distribution itself is a sign of overfitting:
margins grow on the training set during training and often keep growing while
held-out accuracy stops improving. A margin threshold is not a confidence
interval; converting a margin to a probability needs the reliability diagram.

Ranking metrics apply when the set contains more than two responses per
prompt. Kendall's tau compares every unordered pair of responses within a
prompt and counts concordant minus discordant pairs over all pairs; Spearman's
rank correlation is the Pearson correlation of ranks; top-1 accuracy of a list
asks whether the head ranks the annotator's first choice highest. They are
computed only within prompts, since scores across prompts are not comparable
by the shift invariance. Ties count as half-concordant or are dropped, and the
choice is printed.

Calibration is the part of the reward the loss does not fix. The predicted
probability $p\_i = \sigma(\Delta\_i)$ is compared with the observed frequency of the preferred
response in bins of p; the expected calibration error is

$$\mathrm{ECE} = \sum\_{b=1}^{B} \frac{n\_b}{N} \left\lvert \mathrm{acc}\_b - \mathrm{conf}\_b \right\rvert,$$

and the Brier score is the mean squared error $\frac{1}{N}\sum\_i (p\_i - o\_i)^2$ with $o\_i \in \\{0, 1\\}$ the label. Add a
temperature T to the logits, $p = \sigma(\Delta/T)$, and fit T on a development split:
temperature moves only the confidence, never the ordering, so it is the
natural post-hoc calibration and leaves pair accuracy unchanged. A head used
in best-of-n can be calibrated; a head used inside PPO rewards the scale and
should be calibrated against the data it prices.

Length is the control that turns a raw number into a usable one. The notebook
measures the within-prompt rank correlation between the reward difference and
the log length ratio, and it computes a length-controlled accuracy by matching
pairs whose length ratios fall in the same bin or by residualizing the margin
on the log length difference. The residualization fits $\Delta = a \log(\lvert y\_w\rvert / \lvert y\_l\rvert) + e$ on the training
pairs and evaluates the sign of $e$ on held-out pairs. A head that keeps most
of its accuracy after removing the fitted length component has learned
content; a head whose accuracy falls to the baseline has learned length, and
the two cases lead to different choices for the next section.

The evaluation must also be placed against the noise ceiling. A head whose
accuracy sits near the ceiling of [The Agreement Ceiling](#rm-ceiling) is limited by the labels, not by the
head, and the notebook computes the ceiling from the estimated flip rate and
the margin distribution to say so. Held-out accuracy on the same distribution
as the training data is the weakest test; transfer to a differently labelled
set, agreement on categories with known biases, and the perturbation probes of
the next subsection are the tests that predict how the head behaves when used
as a reward.

### Ensembles, Debiasing and the Reward Model in the Loop <a id="rm-ensembles" name="rm-ensembles"></a>

A single head's error has a variance and a bias, and an ensemble addresses the
first. Train M heads from different seeds (or different data orders) and
combine their scores for a pair. The mean combination $r\_{\text{mean}} = \frac{1}{M}\sum\_k r^{(k)}$ has error variance
$\sigma^2 / M$ if the errors are independent, and $\sigma^2 (\frac{1}{M} + \frac{M - 1}{M}\rho)$ if they are correlated with
coefficient ρ: correlated errors shared by every head survive every
averaging. The minimum combination $r\_{\text{min}} = \min\_k r^{(k)}$ is conservative and pessimistic, and it
changes the objective the policy optimizes, not only the estimator. The mean
minus a spread, $r\_{\text{}=} \bar r - \lambda s$, with s the sample standard deviation across heads and
$\lambda \ge 0$ a coefficient, penalizes the responses the heads disagree about and is the
form the overoptimization section uses as a remedy. All three are computed on
the same pairs and the notebook reports the head correlations before choosing
one.

The disagreement across heads is a usable uncertainty score even without a
ground truth. For each pair, the number of heads that order it correctly is an
integer between 0 and M; the pairs where all heads agree and are right are
the easy ones, the pairs on which heads split are where the next collected
label would be most valuable. Active collection with this criterion is cheaper
than random pairs at a fixed accuracy, and the same disagreement is what the
mean-minus-spread penalty consumes during RL. The ensemble does not remove a
bias all heads share: a length-biased set of labels makes every head
length-biased, and only a data intervention, a length-matched or
counterfactual augmentation, or a residualization removes it.

Debiasing a reward model takes three forms, in increasing order of what they
assume. The first is regression: fit the reward difference on the attribute to
remove, for example the log length ratio, and subtract the fitted part. On
pairs, with $z = \log(\lvert y\_w\rvert / \lvert y\_l\rvert)$, the residual is $\Delta' = \Delta - \hat{a} z$, where $\hat{a}$ is the least-squares
coefficient estimated on a development split. The residual has zero
correlation with length on that split but can still be correlated with content
that happens to correlate with length; a gain on length-matched pairs is the
check. The second is matched construction: build contrast sets in which the
preferred and rejected responses are equal in length and differ only in one
controlled property, and weight those pairs in training. The third is
counterfactual augmentation: take a pair, rewrite the preferred response to
match the rejected one's length without changing content, and label the
rewrite with the head or a judge. Each method has a cost in information, and
the notebook reports both the debiased accuracy and the capability score of a
policy trained against the debiased head.

The reward model is in the loop in three places. In best-of-n it is a
selector with no gradient, and its ranking accuracy on the sampled pool is the
relevant number, not its accuracy on the original pairs. In PPO and GRPO it is
the terminal reward of every response, and the policy moves toward whatever
the head scores, so scale, calibration and exploitable features all enter the
gradient. In DPO it is replaced by the implicit reward of the reference, which
is why the reference section of the next chapter of the pipeline is a design
choice. A deployed pipeline retrains the reward model on fresh samples from
the current policy after each round; the head's accuracy on its original pairs
can stay high while its accuracy on the current policy's outputs falls, which
is the distribution shift the overoptimization section measures.

Computing the ensemble is cheap relative to the backbone: M heads on the
same hidden states cost M linear maps, and the cost of the backbone forward
is paid once if the heads share it. Training the heads can share the backbone
frozen from an SFT checkpoint and train only the last layer, M times at the
cost of a single joint fine-tune. The decision that remains is how much of the
head's job is estimation and how much is guardrail: a reward enters a policy
whose objective is linear in it, and any feature with a positive coefficient,
whether intended or not, is an instruction the optimizer follows.

### Where Preference Data Comes From and What It Costs <a id="rm-data" name="rm-data"></a>

Preference data is expensive because a label is a judgement, not a token.
Human feedback comes from workers reading two responses under a written
guideline and choosing the better one; the agreement between annotators on
such a task is moderate, with Cohen's kappa typically well below one, and the
disagreement is not noise alone: annotators weigh helpfulness, harmlessness
and style differently, and the guideline's ordering of those criteria is what
the labels measure. UltraFeedback and similar sets replace the worker with a
model: a strong judge scores responses to randomly collected prompts on a
rubric, and the pair is formed between the higher and the lower score. Model
labels are cheap and reproducible at the token level, and they inherit the
judge's biases, which is why the judge is named beside every accuracy the
notebook prints.

The pair's design decides what the reward can learn. Pairs should be sampled
from the same policy that will be trained, or close to it, because a reward
model is accurate on the distribution of its pairs and the policy moves off
that distribution. Pairs should be matched in length, or the length difference
recorded, because a length imbalance in the data becomes a length bias in the
reward. Pairs that are near-ties carry the most information per label in the
logistic loss, but they are also where annotator noise is highest; pairs with
a large obvious gap teach little. The notebook keeps the score margins where
the labeller provided them and reports the distribution of lengths and of the
margin; a dataset of clean pairs with a narrow length range is more useful
than a larger one whose preferred responses are always the longer.

The quantity of preference data follows the same scaling as any supervised
task, with a ceiling set by label noise. At 0.6B, a few thousand pairs already
produce a head that beats a length-only baseline by a clear margin, and the
return from the next tens of thousands is smaller; the noise ceiling of [The Agreement Ceiling](#rm-ceiling) is
the limit a larger dataset approaches unless the labels improve. Data curation
beats data quantity: deduplication of prompts and responses, removal of pairs
where the two responses are identical, filtering out responses that hit the
token cap, and balancing the prompt categories. When the pair supply is small,
active selection from the ensemble disagreement spends the label budget better
than random sampling, and the notebook's ordering is by disagreement, not by
length.

Provenance and licence are part of the evaluation. The notebook reports the
name, source, licence, labeller type (human or model), labeller revision,
prompt count and pair count of each set, and separates the licence of the
prompt from the licence of the responses, since the two can differ. A model
that generates the pairs is itself subject to terms; when the judge is a
hosted model, the terms of the host are recorded with the data. A
human-annotated set can be used for the test only if its annotators did not
see the training pairs; a public set that was used to tune a model is a
development set for any other model, and the notebook keeps a held-out human
set for the final claim. None of this is legal advice, and the table is
printed so that a reader can make a different choice knowingly.

Prompt diversity is the last dimension. A set of 20,000 pairs over 200 prompts
measures the reward on 200 prompts, whatever the pair count says; the prompt
cluster is the unit of evaluation and the unit of overfitting. The notebook
reports the number of distinct prompts, the prompts per category, and the mean
pairs per prompt, and samples pairs at most once per prompt per batch when the
set allows it. A reward model trained on narrow prompts will assign large
scores to responses that remind it of those prompts, and the policy will find
them; the diversity of the prompt pool is thus a safety property of the reward
as well as a statistic of the dataset.

### The Reward Head's Architecture and What It Sees <a id="rm-head-detail" name="rm-head-detail"></a>

The head is a linear map from the backbone's final hidden state to one scalar, but three choices around it decide what the scalar can read. The first is the **pooling position**. The standard choice -- the hidden state of the last non-pad token, usually the end-of-turn token -- is the one whose causal attention has summarized the whole response; a mean over response tokens weights early and late tokens equally and, because the mean is taken over a varying number of tokens, is more exposed to length artefacts; an attention pool learns a second set of weights whose training instabilities the last-token head avoids. The book uses the last non-pad token, selected from the chat template's offsets rather than from a position convention, because the same template is used when the policy generates and when the reward scores, so "the last token" means the same end-of-turn token in both. A response truncated at the token cap has no end-of-turn token, and its hidden state is the state just after an arbitrary content token; a reward model trained on complete responses and applied to truncated ones is reading a different distribution, which the truncation-rate diagnostic makes visible.

The second choice is the **initialization and backbone**. Initializing from the SFT checkpoint uses a model that already reads instructions and whose tokenizer and chat template match the policy's; initializing from the base model leaves the head to learn instruction-following from pairwise labels alone and needed more data for the same accuracy in the notebook's comparison. The backbone's size relative to the policy's is a separate decision: a larger reward model reads subtle differences better but costs more per scored token, while a smaller one can underfit the comparison. The cost appears in the reward model's role as a scorer of samples -- for PPO every response is scored once per step, so the reward forward is a fourth model's forward in the memory ledger of the next section -- and a reward model that shares the policy's backbone avoids a second copy of the weights but couples its gradients with the policy's updates, which is why the standard recipe keeps them separate. The head's random initial weights produce rewards near zero and a pair accuracy near one half; the first few hundred pairs move the head and the backbone together, and the calibration of the implied probabilities is not meaningful until the head has seen enough pairs to set its own scale. A learning-rate warm-up and a separate, smaller learning rate for the head are the usual remedies, and the notebook's validation curve shows whether the early steps are the head finding its scale or the backbone drifting.

The third choice is **what the input contains**. Because the score is $r(x, y)$ and every loss is shift-invariant in $r$, a head that reads the prompt can use it to condition the comparison -- a longer response is more appropriate to some prompts than others -- but the same freedom lets the head memorize prompts: a model trained on 200 prompts can lower the loss by attaching prompt-specific offsets, which the shift test does not see and which does not transfer. Prompt-level validation detects it: held-out accuracy on unseen prompts drops relative to held-out accuracy on new pairs of seen prompts. The book's splits are by prompt for this reason; the gap between the two accuracies is the prompt-memorization estimate, and a run where the seen-prompt accuracy rises while the unseen-prompt accuracy falls is overfitting to the prompt set. The hidden state at the last token is conditioned on the entire prompt by causal attention, so prompt memorization is not a bug of the architecture but a capacity the data can exploit, and the held-back prompt split is what measures it.

### Noise, Position Bias and Rankings Beyond Pairs <a id="rm-noise" name="rm-noise"></a>

The Bradley-Terry likelihood assumes a strict, correctly labelled comparison, and preference data violates the assumption in three distinct ways. **Label noise** is the first: a labeller flips a true preference with probability $\varepsilon$, independently of the pair. The observed preference probability is then $(1 - \varepsilon)\sigma(\Delta) + \varepsilon(1 - \sigma(\Delta)) = \varepsilon + (1 - 2\varepsilon)\sigma(\Delta)$, which is the ceiling's formula applied to one pair; fitting a logistic model to the flipped labels yields an effectively flattened reward scale because the observed curve is a shrunk version of the logistic, and with $\varepsilon \ge 1/2$ the data carry no pairwise information at all. Multiple annotators reduce the flip rate: with $A$ independent annotators each flipping with probability $\varepsilon$, a majority vote is wrong only when more than half flip, and the majority-vote error probability falls as the binomial tail of $A$ flips. With three annotators and $\varepsilon = 0.2$ the majority error is $3\varepsilon^2(1-\varepsilon) + \varepsilon^3 = 0.104$, less than half the single-labeller error, at three times the label cost; the notebook's annotation-quality cell computes the trade from an assumed or measured $\varepsilon$ and the per-label price. Gold questions with known answers, mixed into the queue, estimate $\varepsilon$ per annotator and catch a degraded labeller before the batch is labelled; Cohen's kappa between annotators gives the same quantity under a chance correction.

**Position bias** is the second. A judge or annotator who tends to prefer the response shown first produces labels correlated with display order rather than content. A reward model does not see the display order -- it scores each response independently -- so a position-biased label set trains it toward whatever content the biased display order favoured, and the bias becomes a content artefact. The standard protection is to randomize the display order (or hold it counterbalanced) during labelling so that the bias is orthogonal to content and becomes label noise, which the noise analysis covers; a dataset delivered always with the preferred response first cannot be corrected after the fact because the order is then confounded with the label, and the notebook checks for the pattern by comparing the flip rate on pairs that originally had the two responses in the other order. For a model judge that reads both responses at once, position bias is directly measurable by scoring both orders; the best-of-n judging cell in the notebook does exactly that and reports the fraction of pairs whose verdict changes with order.

**Ties and partial orders** are the third. A tie means the annotator found no difference; dropping it biases the remaining sample toward easier pairs, splitting it into two half-observations with swapped labels treats the pair as a symmetric coin flip, and a margin model with a tie band $|r\_w - r\_l| \le m$ accepts it as neither preferred nor rejected. The choice is stated in the evaluation, and the notebook compares accuracy on ties-included and ties-dropped subsets so that a model's score is not an artefact of one convention. For more than two responses per prompt the **Plackett-Luce** model replaces the pair with a full ranking: the probability of the ordering $y\_{(1)} \succ \cdots \succ y\_{(K)}$ is the product over positions of the Bradley-Terry probabilities of each chosen response against the still-unchosen ones,

$$\Pr(y\_{(1)} \succ \cdots \succ y\_{(K)} \mid x) = \prod\_{i=1}^{K} \frac{e^{u(y\_{(i)})}}{\sum\_{j=i}^{K} e^{u(y\_{(j)})}},$$

which is also the likelihood of a sequence of conditional comparisons chosen from the same utilities. Its log-likelihood is a sum of $\log\sigma$ terms against the later responses, so the gradient is a sum of pairwise pushes and the loss is still convex in the differences; the information in a ranking of $K$ responses is the same order as $\binom{K}{2}$ comparisons but the per-pair noise is smaller because the comparisons share the annotator's one reading of the prompt. The notebook fits pairs and keeps the listwise loss as the oracle for the ranking metrics of the evaluation subsection; an unfavourable position effect in a ranking is handled the same way, by randomizing the displayed order of the list.

### Probing in Practice: Decomposition, Occlusion and Sensitivity <a id="rm-probe-practice" name="rm-probe-practice"></a>

A probe answers "does the reward depend on feature f?" by holding the prompt fixed and changing only f; the numerical question is how much of the accuracy or the margin the feature explains. The most useful decomposition fits the model's own margin on the feature and asks what remains. With $z$ the log length ratio, the regression $\Delta = a z + e$ on a development split gives two numbers: the coefficient $\hat a$, which is the model's length sensitivity in reward units per e-fold of length ratio, and the residualized accuracy -- the sign of $e$ on held-out pairs. A worked table shows the three possible verdicts.

| metric | accuracy |
|---|---|
| all held-out pairs, head | 70% |
| length-only baseline on the same pairs | 64% |
| pairs with \|log length ratio\| in the narrowest third | 58% |
| sign of residual e after removing fitted length on all pairs | 55% |
| pairs with a content-only counterfactual difference | 68% |

The reading is that the head's overall accuracy is largely a length effect: it falls to near chance on length-matched pairs and the residual sign keeps only four points above half, while the counterfactual subset -- pairs intentionally built to differ in content at matched length -- still shows a clear advantage. A different head with the same 70 percent overall accuracy but 65 percent on matched pairs and 68 percent residualized has learned content, and the two heads would behave very differently inside a policy: the first rewards length, the second rewards the content the contrast sets tested. The decomposition's warning is that all three numbers are measured on the data's own distribution; a narrow length range in the test set makes the length baseline high and hides a length bias that a policy will exploit once it can generate longer answers.

Occlusion probes answer the same question for a single response rather than a pair. **Suffix truncation** removes the last fraction of the response and measures the reward's drop; **prefix removal** shifts the context; **content-preserving length edits** add or delete filler paragraphs; **format edits** change markdown, headings or lists without changing the prose; **sycophancy edits** add agreement with the user's stated view. Each probe is a pair (original, perturbed) scored by the head, and the flip rate is the fraction whose preferred side reverses, with a prompt-cluster bootstrap interval. The probes' errors are correlated -- the filler paragraph is also a format change and often a length change -- so the notebook reports each probe separately and a combined regression of the reward difference on the probe indicators to estimate their independent contributions. A probe that flips many pairs is a candidate feature the policy will find; a probe that flips few is evidence, not proof, that the feature is not read. Token-level attribution -- occluding one token or a span at a time, or integrated gradients over the response -- is the expensive version for locating where the reward reads a feature; the notebook uses span occlusion on a few probes rather than gradients because the complete attribution is not needed to decide whether a feature matters.

Two statistical cautions apply to every probe. First, the flip rate is a proportion over pairs and its interval is the prompt-cluster bootstrap, not the binomial; with 800 test prompts the interval is roughly a point either way, so a flip rate of 3 percent is not distinguishable from zero. Second, a probe that changes the reward is not yet a flaw: the task's guidelines may legitimately prefer the perturbed response (a filler paragraph can make an answer more helpful). The probes are evidence of sensitivity, and the normative judgement comes from comparing against gold human preferences on the same perturbed pairs, which the notebook does for a subset of the sycophancy probe.

### The Reward Model Lifecycle and On-Policy Data <a id="rm-lifecycle" name="rm-lifecycle"></a>

A reward model is not a one-off artifact in an RL pipeline. Each round of training samples responses from the current policy, labels or judges them, retrains the reward model, and trains the policy against the new head; the data that label the first round's policy are off-policy for the second. The reward model's accuracy on its original pairs can stay high while the policy has moved to regions where it is wrong, so the notebook's lifecycle table tracks accuracy on a fresh held-out set drawn from the current policy beside accuracy on the round-zero set. The difference is the distribution-shift term the overoptimization section prices, and retraining the head on fresh samples is the remedy its first-order form recommends. The frequency of the refresh is a cost trade: each round's labels cost the label budget, and the policy's drift between rounds is the reason not to wait too long; the book's toy pipeline uses one round and reports the drift, while a deployment commonly refreshes every one to a few policy updates.

The label source is the second lifecycle choice. **Human feedback** -- a worker with a guideline comparing two responses -- is the reference definition, expensive and with moderate agreement; **model feedback** (RLAIF and related recipes) replaces the worker with a strong judge, is cheap and reproducible and inherits the judge's biases; **constitutional or rubric feedback** asks a model to critique a response against written principles and derives the preference from the critique, trading the judge's free-form bias for the rules' coverage. The choice determines what $\varepsilon$ the label noise analysis should use and which position and style biases the probes will find; a model judge's self-preference -- preferring text it generated, or text in its own style -- is a bias with no human analogue and is measured by swapping the judge and re-labelling a sample. The notebook's provenance table carries the labeller type and revision so that the evaluation can be read with that bias in mind. There is also an independence question between the labeller and the policy: a judge that is the same model as the policy prefers its own outputs, so a policy trained on its own judgements drifts toward the judge's style rather than toward the task.

**Active selection** spends the label budget where the current head is uncertain. The ensemble disagreement of the previous subsection ranks pairs by the number of heads that disagree; an acquisition function can also combine the disagreement with how near the pair's margin is to zero, since the logistic weight is highest there. On a fixed budget the notebook compares random pairs against disagreement-selected pairs on a small simulated set and reports the accuracy reached; the gain is real when the disagreement is informative and vanishes when all heads share the bias, which is the same caveat as for the ensemble. A labelling queue with gold questions (known-answer pairs mixed in) and duplicate pairs (to estimate within-labeller consistency) is the quality-control layer; the duplicate rate and the gold error rate are reported beside every accuracy the pipeline uses, because a reward model's held-out accuracy measured against a noisy test set is bounded by the same ceiling as the training accuracy.

**Versioning** closes the lifecycle. A reward model is identified by its backbone checkpoint, its training pairs' version, its label source and its test set's prompt version; an RL run records the reward model's identity in its checkpoint metadata, as the checkpoint section of the systems chapter requires, and an evaluation of the policy names the reward model it was scored with. A test set that was used to tune the policy is a development set for every later reward model, and the fresh-sample test set of each round is kept out of both the head's training and the policy's selection; the notebook's lifecycle cell rotates the held-out prompts by round and reports which round first saw each test prompt.

### Normalizing and Combining Reward Signals <a id="rm-normalize" name="rm-normalize"></a>

The policy objective uses the reward through a difference from a baseline and a coefficient against the KL penalty, so the reward's shift, scale and spread relative to that penalty matter as much as its ordering. The transformations that recur are collected in one table.

| transformation | invariant to | preserves ordering | when it is used |
|---|---|---|---|
| per-prompt shift $r - c(x)$ | the loss already is | yes within a prompt | removing prompt offsets |
| batch z-score $(r - \mu\_B)/\sigma\_B$ | per-batch shift and scale | yes within the batch | PPO advantage normalization |
| per-prompt z-score | per-prompt shift and scale | yes within a prompt | group-relative methods |
| temperature $\sigma(\Delta/T)$ | the ordering | yes | post-hoc calibration only |
| clipping $r \in [-c, c]$ | outliers | can change it | guarding against spikes |
| mix $\bar r - \lambda s$ | the mean | may change it | ensemble conservatism |

The batch z-score makes the advantage's scale independent of the raw reward's units, which is why PPO implementations normalize advantages per batch; it does not change the ordering and it does not fix calibration. A per-prompt standardization does more: it centers each prompt's responses on their own mean, so a prompt whose answers are all good and one whose answers are all bad produce comparable advantages, at the cost of discarding the absolute quality signal that a policy might otherwise learn. The reward model's own shift invariance makes the per-prompt shift natural: the loss never identified the prompt offset, so centering a prompt's samples removes a direction the reward is uncertain about. Combining several reward heads -- helpfulness and harmlessness models, or an ensemble's members -- is a weighted sum $r = \sum\_k w\_k r\_k$ for a fixed preference ordering, or the mean-minus-spread $\bar r - \lambda s$ for conservatism against disagreement; a min over heads is the most conservative and changes the objective from a mean reward to a worst-case, which is a different problem and is priced as such. The weights are a policy choice and the notebook sweeps one dimension of them; the sum of two heads each calibrated to a probability is not itself calibrated, so the combination is re-checked on a reliability diagram and, if needed, temperature-scaled.

The reward's scale against the KL coefficient is the last normalization. The KL penalty in the policy objective is measured in nats of divergence per token, while the reward is in whatever units the head learned; a head whose margins grew over training has effectively tightened or loosened $\beta$ without the schedule changing. The KL controller of the PPO section measures the realized divergence and adjusts $\beta$, which absorbs the reward's scale, and a run whose reward is unnormalized should say which of the two is absorbing it. The unit test for every transformation is the same: apply the transformation to a fixture of rewards with known order and check the ordering preserved and the invariance claimed; the notebook's normalization cells do this before any of the transformations is used in a policy update.

### What the Notebook Measures <a id="rm-notebook" name="rm-notebook"></a>

The notebook asks how accurate a 0.6B reward model is on held-out comparisons,
how much of its score is length, and how far best-of-n moves an independent
judge. The model is `d2l.RewardModel` on the SFT checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft), trained on
UltraFeedback binarized `train_prefs` filtered to 512 tokens: at T2, full
fine-tuning for one epoch with the learning rate chosen by a grid on 2,000
development pairs; at T1, LoRA rank 16 on 4,000 pairs with learning rate
$2 \times 10^{-4}$. HH-RLHF `helpful-base` is the second, human-labelled set,
used to test transfer.

The checks are the held-out pairwise accuracy with a bootstrap interval
against the length-only baseline; a reliability diagram and expected
calibration error over 15 bins; the within-prompt rank correlation of reward
with log length; and the flip rate of each perturbation. The implementation
checks compare `d2l.token_logprobs` with `-F.cross_entropy` on four sequences
including a left-padded one, at tolerance $10^{-3}$ in bf16 and $10^{-5}$ in
fp32; `d2l.lora_disabled` must give bitwise-equal outputs to the base model,
since its B is zero at the start; Transformers'
`AutoModelForSequenceClassification(num_labels=1)` must agree with the head
within twice the measured bf16 padded-versus-alone difference; and TRL's
`RewardTrainer` on the same 4,000 pairs must match the first 20 losses and the
final accuracy. `d2l.token_logprobs` chunks the log-softmax over the
151,936-token vocabulary; without `torch.compile` the chunked path is 1.5 to 2
times slower, a cost that is measured and accepted.

The claims that survive the noise are two: the trained head beats the
length-only predictor on its own test set outside the interval, and it
transfers worse to the human-labelled set. The magnitude and direction of the
length correlation are reported without ranking reward models by it. The
best-of-n cell runs on a committed artifact, samples the SFT policy at the
seven values of n, scores with the head, and judges the chosen answers
against the $n = 1$ answer in both orders. The reduced T1 configuration is the
LoRA head on 4,000 pairs and 500 test pairs per set.

<!-- Figure slot: fig_lm_rm_head: the head on a pair's last token, both responses sharing the prompt. -->
<!-- Figure slot: fig_lm_rm_acc_vs_bon: judged win rate of best-of-n against n, with the analytic KL log n - (n - 1)/n on a second axis. -->
<!-- Figure slot: fig_lm_rm_length: accuracy by bin of the log length ratio. -->

### Summary <a id="summary" name="summary"></a>

- `d2l.RewardModel` puts a scalar head on the last non-pad token of the SFT
  checkpoint, reading the response under the policy's own chat template; the
  mask and index come from template offsets, not from string search.
- The pairwise logistic loss $-\log\sigma(r\_w - r\_l)$, with an optional margin
  and centering penalty, has gradient
  $-(1 - \sigma(\Delta))(\nabla r\_w - \nabla r\_l)$ and is convex in the margin
  $\Delta = r\_w - r\_l$.
- The loss leaves any per-prompt shift of the reward unidentified and does not
  fix calibration; reliability diagrams and expected calibration error measure
  the second separately.
- Labeller flips with probability $\varepsilon$ cap held-out accuracy at
  $\varepsilon + (1 - 2\varepsilon)\mathbb{E}[\sigma(|\Delta^\ast|)]$: 0.50,
  0.64 and 0.73 for $\varepsilon = 0.2$ and margins 0, 1, 2.
- Length, format and sycophancy are measured with within-prompt correlations
  and perturbation probes rather than assumed away; the flip rate is the
  probe's number.
- Best-of-n keeps the highest-scoring sample; best-of-2 gains over a random
  pick by the reward's pairwise ordering probability p, and the analytic KL
  cost is $\log n - (n - 1)/n$.
- The notebook checks accuracy, calibration, length correlation, perturbations
  and best-of-n against the judge, with splits by prompt and ties counted
  wrong.

- The Bradley-Terry model $\Pr(y\_w \succ y\_l) = \sigma(u\_w - u\_l)$ follows from a maximum over Gumbel-noisy
  utilities; its loss $\log(1 + e^{-\Delta})$ is convex, with derivative $-(1 - \sigma(\Delta))$ and weight $0.047$ at
  margin three; it assumes prompt-local comparisons, a score difference,
  strict preferences and independent pairs, and a margin m or a centering
  penalty change the objective explicitly.
- A reward-model run tokenizes pairs under the policy's template, splits by
  prompt, caps responses, removes reversed and identical pairs, trains the
  random head with a warm-up on a small learning rate and stops on a
  prompt-clustered validation accuracy or loss; the notebook logs accuracy,
  margins, lengths and reliability at validation, and tests the padding index,
  the template and the preferred column.
- Evaluation beyond accuracy: a prompt-cluster bootstrap interval, accuracy by
  margin bin, Kendall and Spearman within prompts, the expected calibration
  error over 15 bins, the Brier score, a post-hoc temperature that changes
  confidence only, and length-controlled and residualized accuracy, all placed
  against the noise ceiling.
- Ensembles: mean ($\sigma^2/M$ under independence, more with correlation ρ), minimum
  (pessimistic) and mean minus a spread $\bar r - \lambda s$; head disagreement is an
  uncertainty score and an active-learning criterion, and a shared bias
  survives every combination.
- Debiasing takes regression on the log length ratio ($\Delta' = \Delta - \hat a z$), length-matched
  construction and counterfactual augmentation; the reward model is in the
  loop in best-of-n, PPO/GRPO and DPO, and retraining on fresh policy
  samples tracks the distribution shift.
- Preference data is expensive and its design matters: same-policy pairs,
  matched lengths, near-ties, prompt diversity, provenance and licence fields,
  and a label ceiling that more data does not pass without better labels.
- The head reads the last non-pad token under the policy's template; its backbone, head initialization and prompt conditioning decide transfer, and the gap between seen-prompt and unseen-prompt accuracy measures prompt memorization.
- Label flip noise shrinks the observed logistic curve (a majority vote of three at $\varepsilon = 0.2$ cuts the error to 0.104); position bias is randomized into noise or measured by swapped order; Plackett-Luce extends the pair to rankings as a product of conditional Bradley-Terry terms.
- Probes are evaluated by the length-regression decomposition (overall, length-only, narrowest-third and residual-sign accuracies), by occlusion and perturbation flip rates with prompt-cluster intervals, and by gold human preferences on the perturbed subset.
- The lifecycle tracks fresh-policy versus round-zero accuracy, the label source's biases (human, model judge, constitutional), active selection by ensemble disagreement, gold-question quality control and the version identity of head, pairs and test prompts.
- Reward transformations preserve ordering while changing shift and scale: batch and per-prompt z-scores, temperature calibration, clipping and the mean-minus-spread ensemble; the KL controller absorbs the reward's scale against the penalty.

### Exercises <a id="exercises" name="exercises"></a>

1. **(derive) Margin gradient and shift.** Derive the gradient of the pairwise
   loss with a margin and show that adding any function of the prompt to the
   reward leaves it unchanged; state what the centering penalty removes and
   what it cannot.
1. **(derive) The agreement ceiling.** Derive the ceiling formula for a given
   flip rate $\varepsilon$ and evaluate it for $\varepsilon = 0.1$ and the
   margins 0, 1, 2.
1. **(measure) Annotator agreement.** Compare human annotator agreement on a
   sample of HH-RLHF pairs with the model's held-out accuracy on the same pairs,
   and say which gap is larger.
1. **(measure) A new perturbation.** Add a perturbation of your own to the
   probe list, measure its flip rate and length correlation, and state whether
   it moved the score for the reason the name suggests.
1. **(check) Shift invariance in code.** Add a random per-prompt constant to
   the head's scores and show that the loss and every prediction on a pair are
   unchanged, while a cross-prompt comparison changes.
1. **(open) A length-debiased head.** Train a head on matched-length pairs or
   with a covariance penalty against log length, and report its accuracy on the
   original test set and what the debiasing costs.

1. **(derive) The logistic loss from Gumbel noise.** Show that the difference
   of two independent Gumbel variables has a logistic distribution, derive
   $\Pr(y\_w \succ y\_l) = \sigma(u\_w - u\_l)$, and compare it with the probit model from Gaussian noise.
1. **(derive) A prompt-cluster standard error.** For P prompts with $n\_p$
   pairs each and within-prompt correlation ρ, derive the variance of the
   pairwise accuracy estimator under pair-level and prompt-cluster sampling,
   and evaluate the design effect when $\rho = 0.3$ and every prompt has four pairs.
1. **(check) Length residualization on held-out pairs.** Fit $\Delta = a \log(\lvert y\_w\rvert / \lvert y\_l\rvert) + e$ on the
   training pairs, evaluate the sign of $e$ on the held-out pairs, and compare
   the residualized accuracy with the raw accuracy and with the length-matched
   subset.
1. **(measure) Three-head ensemble uncertainty.** Train three heads from
   different seeds, report their pairwise correlations and the accuracy by
   vote count, and choose the twenty pairs where the heads split; relabel them
   and measure whether the ensemble's accuracy on them rises.
1. **(open) Preferring by a calibrated score.** Fit a temperature on the
   development split and use it to convert margins into probabilities; compare
   the best-of-n selection under raw and calibrated scores on 200 prompts,
   and say whether calibration changed the selection at all.
1. **(derive) Majority-vote label noise.** With $A$ annotators each flipping with probability $\varepsilon$, derive the error probability of the majority vote for $A = 3$ and $5$, and find the accuracy gain over a single labeller at $\varepsilon = 0.1, 0.2, 0.3$ relative to the label cost.
1. **(derive) Plackett-Luce against pairwise.** For a prompt with $K = 4$ responses, write the Plackett-Luce log-likelihood and its gradient on one utility, and compare the number of terms with fitting all six pairs; state the factor by which the pairwise fit overweights the prompt.
1. **(measure) The decomposition table.** Reproduce the five accuracy rows for a head you train, and state which of the three verdicts -- length, content, mixed -- the numbers support and why the narrowest-length third can be small.
1. **(derive) Ensemble variance with correlation.** For $M$ heads with individual error variance $\sigma^2$ and pairwise correlation $\rho$, derive the variance of the mean and the number of heads at which adding another head reduces the variance by less than 1 percent for $\rho = 0.5$.
1. **(check) Normalization ordering.** Apply the batch z-score, per-prompt z-score and clipping to a fixture of rewards whose ordering is known, and report which transformations preserve the ordering and which change it; then show the effect of each on the pairwise accuracy of the head.

## RLHF with PPO at Language-Model Scale <a id="sec_lm_rlhf_ppo" name="sec_lm_rlhf_ppo"></a>

The reader trained a policy with PPO in [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo), where a network chose among a few
actions and a simulator returned the next state. Here the environment is the
model itself: a state is the prompt followed by the tokens written so far, an
action is one token from a vocabulary of 151,936, and an episode ends at the
end-of-turn token. The reward arrives once at the end of the response, from
the head of [Section 25.1](#sec_lm_reward_models), and no simulator answers a step, because sampling from the
policy is what advances the environment. Four copies of a 0.6B model — actor,
critic, reference and reward — must share one GPU with their activations, and
sampling, not the backward pass, takes most of the wall-clock seconds. This
section budgets the four roles, folds a per-token KL penalty into a reward
whose one learned score at the end of the response must steer every token, and
shows why the estimator chosen for that penalty decides which divergence the
gradient actually minimizes. Whether the reward network can be removed
altogether is the question of [Section 25.3](#sec_lm_dpo).

### Four Roles and a Memory Ledger <a id="ppo-roles" name="ppo-roles"></a>

RLHF with PPO runs four instances of the model, each with a different job. The
**actor** is the policy $\pi\_\theta$ being trained; it needs gradients, a bf16 weight
copy, an fp32 master copy and two AdamW moments, the 16 bytes per parameter of
[Section 24.1](24_chapter_lm-07-finetuning.md#sec_lm_full_finetuning). The **critic** supplies $V\_w(s)$, one scalar value per token, and is trained
beside the actor at the same 16 bytes per trainable parameter. The
**reference** $\pi\_{\text{ref}}$ is a frozen copy of the SFT checkpoint that anchors the KL
penalty, and the **reward** $r\_\phi$ is the frozen head of [Section 25.1](#sec_lm_reward_models); each is forward
only and costs 2 bytes per parameter in bf16, with no gradients and no
optimizer state.

For Qwen3-0.6B, whose $596{,}049{,}920$ parameters are the same as in [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft), the actor and
critic cost about 9.5 GB each and the frozen reference and reward about 1.2 GB
each: 21.4 GB of static state before activations, logits or a KV cache, more
than the 15 GiB a T1 notebook may use. LoRA changes the ledger without
changing the roles. Adapters on all linear layers (rank 32 in the T2 run) hold
a small fraction of the parameters; the reference is the actor's own base
weights with adapters disabled through `d2l.lora_disabled`, so it costs no extra weight bytes;
and the critic is a value head on the actor's hidden state. The static state
falls below 4 GB, leaving the card to activations and rollouts. When a shared
backbone degrades the policy, the fallback is a separate LoRA adapter for the
critic, a second small trainable set on the same base.

| role | trainable | bytes per parameter | Qwen3-0.6B, full | Qwen3-0.6B, LoRA | Qwen3-8B, full |
|---|---|---|---|---|---|
| actor $\pi\_\theta$ | yes | 16 | 9.5 GB | 1.2 GB base plus adapters | 131 GB |
| critic $V\_w$ | yes | 16 | 9.5 GB | value head on the actor | 131 GB |
| reference $\pi\_{\text{ref}}$ | no | 2 | 1.2 GB | shares the actor's base | 16.4 GB |
| reward $r\_\phi$ | no | 2 | 1.2 GB | 1.2 GB | 16.4 GB |
| total | | | 21.4 GB | under 4 GB | 295 GB |

The 8B column is computed from the configuration of `Qwen/Qwen3-8B` (8,190,735,360
parameters) and no 8B run is reported; it shows that the frozen copies are not
what breaks a single card at 8B, and that LoRA is not optional at that size.
The four roles also differ in time. `d2l.PhaseTimer` records the seconds of sampling,
scoring, the reference and reward passes, and the actor and critic backward
passes; sampling leads in every measured configuration, which is why [Section 25.5](#sec_lm_rl_systems) moves
it to a separate engine when the model or the batch grows. `d2l.rlhf_memory` returns both
ledgers for any parameter count and scheme.

### The Per-Token Reward, Returns and Masks <a id="ppo-reward" name="ppo-reward"></a>

The token-level state is $s\_t = (x, y\_{\lt t})$, the prompt and the response prefix before
position t; the action is $y\_t$; the next state appends the chosen token. The
episode ends at the end-of-turn token, which is counted in $|y|$. One reward at
the last token would say nothing about where a long response went wrong, so
the KL penalty is charged at every token and the learned score is added at the
last one:

$$r\_t = -\beta\left(\log \pi\_{\theta\_{\text{old}}}(y\_t \mid s\_t) - \log \pi\_{\text{ref}}(y\_t \mid s\_t)\right) + \mathbf{1}[t = |y|]\\, r\_\phi(x, y),$$

where $\pi\_{\theta\_{\text{old}}}$ is the policy that sampled the response, held fixed across the PPO
epochs so that $r\_t$ is a constant of the rollout, and $\mathbf{1}[t = |y|]$ selects the last
response token. The parenthesized term is the per-token k₁ estimate examined
in the next subsection. A response that reaches the length limit without
end-of-turn receives a fixed penalty (the notebook uses $-1$) at its last token
in place of $r\_\phi(x, y)$; a truncation is not a preference of the reward model and is
not credited as one.

With $\gamma = 1$ (an episode is one response, so there is no discount across
episodes), the TD error and the advantage at token t are

$$\delta\_t = r\_t + \gamma V\_w(s\_{t+1}) - V\_w(s\_t), \qquad \hat{A}\_t = \sum\_{l=0}^{|y|-t} (\gamma\lambda)^l \delta\_{t+l},$$

with $V\_w(s\_{|y|+1}) = 0$: there is no bootstrap past the end of the response, so the last TD
error is $r\_{|y|} - V\_w(s\_{|y|})$. The two expressions are the backward scan of [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) ([Eq. 15.1.5](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_gae_deltas)), now over
the tokens of a response rather than the steps of an episode, and the return
(value target) is $\hat{G}\_t = \hat{A}\_t + V\_w(s\_t)$. Padding has no reward, no transition and no target: the
mask over valid response tokens sets the advantages and returns of padded
positions to exact zero before whitening and before the loss, so a batch
padded to length 8 gives the same advantages as its unpadded rows.

The advantages are whitened over the valid tokens of the batch,

$$\tilde{A}\_t = \frac{\hat{A}\_t - \mu\_A}{\sigma\_A},$$

where $\mu\_A$ and $\sigma\_A$ are the mean and the population standard deviation (divided
by N, not $N - 1$) over valid tokens; padding is never in the average and the
returns are never whitened in place of the advantages. A one-token batch is
left unwhitened because the population standard deviation of one valid token
is zero. Whitening is a convention and not part of the objective: it rescales
the policy and value gradients together at every step, and the exercise
measures what it changes in the reward curve.

The actor's loss is the clipped surrogate of [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) ([Eq. 15.2.9](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_ppo_clip)), with the expectation
taken over valid response tokens,

$$L^{\text{clip}}(\theta) = -\mathbb{E}\_t\left[\min\left(\rho\_t(\theta)\hat{A}\_t,\ \mathrm{clip}\left(\rho\_t(\theta), 1 - \epsilon\_{\text{clip}}, 1 + \epsilon\_{\text{clip}}\right)\hat{A}\_t\right)\right], \qquad \rho\_t(\theta) = \frac{\pi\_\theta(y\_t \mid s\_t)}{\pi\_{\theta\_{\text{old}}}(y\_t \mid s\_t)},$$

and the critic is trained on the masked squared error between $V\_w(s\_t)$ and $\hat{G}\_t$. The
KL penalty folded into the reward is the token-by-token form of the
KL-regularized objective of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) ([Eq. 15.3.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective)): the same tilted optimum is the fixed
point, with the SFT checkpoint as the reference. What is new at language-model
scale is not the objective but the mask, the fixed old and reference
log-probabilities the reward is built from, and the cost of producing the
rollouts. Reference log-probabilities come from the frozen reference, the base
weights with adapters disabled; they are never cached from an earlier state of
the moving policy, and the sampling temperature equals the scoring
temperature, or the ratio at the first update is not 1.

### k1, k2 and k3: The Value and the Gradient <a id="ppo-kl" name="ppo-kl"></a>

Let

$$h\_t = \log \pi\_\theta(y\_t \mid s\_t) - \log \pi\_{\text{ref}}(y\_t \mid s\_t)$$

be the signed log-ratio at token t. The three per-token estimators of the
log-ratio's divergence, compared as losses in the exercise of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) ([The KL term as a loss](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#ex_rl-sequences-kl-loss)), are

$$k\_1 = h\_t, \qquad k\_2 = \tfrac{1}{2} h\_t^2, \qquad k\_3 = e^{-h\_t} + h\_t - 1.$$

Sampling $y\_t$ from $\pi\_\theta$, both k₁ and k₃ are unbiased for the reverse
divergence,

$$\mathbb{E}\_{\pi\_\theta}[k\_1] = \mathbb{E}\_{\pi\_\theta}[k\_3] = D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}}),$$

because $\mathbb{E}\_{\pi\_\theta}[e^{-h\_t}] = \sum\_y \pi\_\theta(y \mid s\_t)\\, \pi\_{\text{ref}}(y \mid s\_t) / \pi\_\theta(y \mid s\_t) = 1$. The estimator k₂ is not unbiased: on the vocabulary below its
mean is $0.240$ against the KL's $0.231$. Differentiating with the sampled token held
fixed, so that only the policy's own log-probability moves, gives three
different expected gradients:

$$\mathbb{E}\_{\pi\_\theta}[\nabla\_\theta k\_1] = 0, \qquad \mathbb{E}\_{\pi\_\theta}[\nabla\_\theta k\_2] = \nabla\_\theta D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}}), \qquad \mathbb{E}\_{\pi\_\theta}[\nabla\_\theta k\_3] = \nabla\_\theta D\_{\text{KL}}(\pi\_{\text{ref}} \Vert \pi\_\theta).$$

The first is zero because $\mathbb{E}\_{\pi\_\theta}[\nabla\_\theta \log \pi\_\theta] = \sum\_y \nabla\_\theta \pi\_\theta(y \mid s\_t) = 0$; the other two are the reverse and the forward
divergence gradients. The identity looks like a technicality and is the
section's main trap: a loss written as $\beta k\_3$ has an expectation that estimates
$D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}})$ and a gradient that is that of $D\_{\text{KL}}(\pi\_{\text{ref}} \Vert \pi\_\theta)$ instead. The two directions differ in
what they charge: the forward divergence charges for dropping candidate tokens
the reference still uses, while the reverse one charges for moving probability
to tokens the reference rarely chose, and the two optima can put very
different mass on a reward-hacking token ([The Direction of the Divergence](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#subsec_kl_direction)). The identity is stated with
the Tang and Munos citation in [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences), and the exercise there asks for the three
gradients; here it decides where each estimator belongs. A differentiable loss
differentiates the estimator with the sampled tokens held fixed: put k₁ there
and it does not penalize at all in expectation; put k₂ there and it gives the
reverse divergence, but only the per-token terms, missing the cross-token
terms of the sequence divergence; put k₃ there and it gives the forward
divergence. Folding the penalty into the reward, as this section does, uses
k₁ per token as the penalty at that token; because the return sums the
rewards from t to the end, token t's log-ratio enters the advantage of
every earlier token, which is what restores the cross-token terms the summed
per-token losses miss.

The two-token case makes the values and the spread concrete. Let $y \sim \pi\_\theta = (2/3, 1/3)$ and $\pi\_{\text{ref}} = (1/3, 2/3)$,
so that $h\_t = \log 2$ on the first token and $-\log 2$ on the second, and the ratio $\pi\_{\text{ref}} / \pi\_\theta$ is $1/2$
on the first and $2$ on the second. Then k₁ takes the values $\pm \log 2$ with
standard deviation about $0.65$, and k₃ takes the values $\log 2 - 1/2 \approx 0.19$ and $1 - \log 2 \approx 0.31$ with
standard deviation about $0.05$; both have mean $(2/3)\log 2 - (1/3)\log 2 = \frac{1}{3}\log 2 \approx 0.231$, while k₂ takes the
single value $\frac{1}{2}(\log 2)^2 \approx 0.240$. The variance gap is why k₃ is the preferred diagnostic
and why unbiasedness alone does not choose an estimator. The notebook checks
the means, the variances and the three expected gradients on a 5-outcome
categorical in float64 to $10^{-9}$, and repeats the value check by Monte Carlo on
two Gaussians with $2 \cdot 10^6$ samples.

### The Details That Change Outcomes <a id="ppo-details" name="ppo-details"></a>

The PPO objective is a few lines; what decides whether a run converges is a
list of implementation choices that do not appear in the objective. The table
below is the checklist of the N+ study, quoted from its own list and checked
on the book's runs rather than taken as a result.

| detail | what goes wrong | the choice here |
|---|---|---|
| dropout in any role | sampling and scoring see different distributions, so the ratio is not 1 at the first update and the reference drifts | `eval()` and dropout 0 in all four roles, actor included |
| padding | a token's position or the last-token index is read from the padded tensor, so a pad token receives a reward | left padding with explicit position ids and the mask from the template offsets |
| value head | a large random initialization dominates the first updates with critic error | the value head is initialized small rather than with the language-model head's default, and the value prediction is clipped against its old value |
| PPO epochs | too many epochs on stale rollouts push the ratios away from 1; one epoch discards the batch | one or two epochs over four minibatches on the same rollouts |
| log-softmax precision | bf16 log-softmax over 151,936 tokens biases the log-ratios and cancels the ratio | log-softmax computed in fp32 |
| EOS and truncation | a response cut at the length limit receives no reward and trains the policy to stop or to ramble | a fixed penalty at the last token of a truncated response |
| sampling temperature | generating at T and scoring at 1 makes the first ratio differ from 1 | the same temperature for sampling and for scoring |
| reference log-probs | cached from a policy that has moved, or read with adapters on, so the anchor is not the reference | computed with adapters disabled, recomputed after the first update |

On the same recorded batch, the T2 advantages from the section's
implementation agree with OpenRLHF's 0.6B configuration within $10^{-5}$ in fp32 and
its loss within $10^{-4}$ relative. TRL's PPO trainer is the second oracle only if
the installed release ships it, because its documentation page exists only on
the main branch; the notebook records the release it pinned.

### The KL-Regularized Objective and the Surrogate <a id="ppo-objective" name="ppo-objective"></a>

PPO-RLHF optimizes one objective, and the code's several losses are the
objective's parts. The objective for a prompt $x$ is

$$\max\_\pi\ \mathbb{E}\_{y\sim\pi(\cdot\mid x)}\left[r\_\phi(x, y)\right] - \beta D\_{\text{KL}}\left(\pi(\cdot\mid x) \Vert \pi\_{\text{ref}}(\cdot\mid x)\right).$$

The first term asks the policy to earn reward; the second prices how far the
policy has moved from the reference, and the price is the whole reason a
policy trained on a learned reward can stay near the behaviour the data
described. The section on the KL-regularized optimum already solved this
problem: the maximizer is the tilted policy

$$\pi^\ast(y\mid x) = \frac{1}{Z(x)} \pi\_{\text{ref}}(y\mid x) \exp\left(\frac{r\_\phi(x, y)}{\beta}\right), \qquad Z(x) = \sum\_y \pi\_{\text{ref}}(y\mid x) \exp\left(\frac{r\_\phi(x, y)}{\beta}\right),$$

and the policy's task is to approach that tilted distribution without
computing $Z(x)$, which sums over all responses. The KL regularizer makes the
problem well posed even when the reward is wrong: as β falls the optimum
approaches the unconstrained reward maximizer, which is the exploitable limit
of [Section 25.6](#sec_lm_overoptimization).

The equivalence between the objective and the per-token reward of the previous
subsection is exact. The KL of two autoregressive distributions decomposes as
a sum of per-token KL terms, and for a sampled response the sample estimate of
the sequence Kullback-Leibler divergence using k₁ is the sum of $\log \pi\_\theta(y\_t\mid s\_t) - \log \pi\_{\text{ref}}(y\_t\mid s\_t)$ over
tokens. Multiplying by $-\beta$ and adding the terminal reward gives the total
reward of an episode, $\sum\_t r\_t = r\_\phi(x, y) - \beta \sum\_t h\_t$; the expectation of that sum over the policy is the
objective up to the constant β, because the KL is the expectation of the
log-ratio. The identity holds in expectation only; a single sampled response
receives an unbiased, high-variance estimate of the KL, and that variance is
why the k-estimator discussion matters. The token reward $r\_t$ of the previous
subsection is the k₁ estimate with the sign that makes it a reward; the loss
form of k3 and the reward form of k1 are two faces of the same regularizer,
and which face is used decides the direction of the divergence gradient.

The PPO surrogate is a lower bound on the objective that can be optimized with
the samples one has. The probability ratio

$$\rho\_t(\theta) = \frac{\pi\_\theta(y\_t\mid s\_t)}{\pi\_{\theta\_{\text{old}}}(y\_t\mid s\_t)}$$

measures how far the current policy has moved from the policy that produced
the sample. The unconstrained surrogate $\rho\_t \hat{A}\_t$ has a gradient equal to the policy
gradient at $\theta = \theta\_{\text{old}}$ (the importance-sampling identity), and its true objective is
maximized by moving ρ as far as the advantage's sign allows, which is what
the clip prevents. The clipped objective is

$$L^{\text{clip}}(\theta) = -\mathbb{E}\_t\left[\min\left(\rho\_t \hat{A}\_t,\ \mathrm{clip}(\rho\_t, 1 - \epsilon\_{\text{clip}}, 1 + \epsilon\_{\text{clip}})\hat{A}\_t\right)\right],$$

and the outer minus sign turns the maximization of the surrogate into a
minimization. Three cases show what it does. With $\hat{A}\_t > 0$, the term is $\rho\_t \hat{A}\_t$ until
$\rho\_t = 1 + \epsilon$ and constant after it: once the token's probability has been raised by
more than the allowed step, further raising earns no extra objective and no
gradient. With $\hat{A}\_t < 0$, the term is $\rho\_t \hat{A}\_t$ down to $1 - \epsilon$ and constant below: a token is
not allowed to be punished without limit for one bad sample. When the ratio is
inside the band, the surrogate is the ordinary importance-weighted policy
gradient. The gradient vanishes outside the band for the clipped side, so a
batch whose ratio is far from one gives no signal for the tokens that moved
too far; the clip fraction is the diagnostic.

Two design points follow from the derivation. First, the clip is on the ratio,
not on the advantage: a large advantage with a ratio inside the band still
gives a large step, and whitening the advantages changes the scale of the step
for every token but not the clip boundary. Second, the objective is the
minimum of a linear and a clipped linear function, which is not smooth at the
boundary, and the usual implementation computes its gradient by autograd
through whichever branch is smaller, not by a hand-written rule. The
notebook's fixture reproduces the three cases and checks that the ratio at the
first minibatch is one to $10^{-4}$.

### Returns, GAE and the Critic's Job <a id="ppo-gae" name="ppo-gae"></a>

The critic exists because one terminal reward must be spread over tokens. With
$\gamma = 1$ and no reward after the end of the response, the return from token t is
$G\_t = \sum\_{l=t}^{|y|} r\_l$, and the advantage is $G\_t - V\_w(s\_t)$. GAEs interpolate between this Monte Carlo
advantage and the one-step temporal-difference advantage. Write

$$\delta\_t = r\_t + V\_w(s\_{t+1}) - V\_w(s\_t), \qquad \hat{A}\_t = \sum\_{l=0}^{|y|-t} (\gamma\lambda)^l \delta\_{t+l},$$

with $V\_w(s\_{|y|+1}) = 0$. Unrolling the sum shows the interpolation: at $\lambda = 0$ the advantage is
the one-step error $\delta\_t$, which has low variance and is biased by the critic's
error; at $\lambda = 1$ the telescoping sum of $\delta$ from t to the end gives $G\_t - V\_w(s\_t)$, the
Monte Carlo advantage, which is unbiased when the critic's initial value is
any function but has the high variance of a sum of random rewards. The value
$\lambda = 0.95$ is the usual compromise, and the notebook's three-token fixture is the
check: the advantages $(0.399175, 0.5465, 0.67)$ and returns $(0.899175, 0.9465, 0.97)$ are reproduced by the recursion to
$10^{-6}$.

The choice $\gamma = 1$ is not a discount but a fact of the episode: a response is one
episode and its tokens are all at the same distance from the terminal reward.
A discount below one would make the reward of the last token worth less in an
earlier token's return, which is not what a language-model reward means. With
$\gamma = 1$ the return is the sum of the per-token KL rewards plus one terminal
reward, the same quantity the objective of the previous subsection defines,
and the critic estimates the expected remaining sum. The value head shares the
actor's hidden state in the LoRA configuration and is a separate linear head
in the full fine-tuning configuration; its loss is the masked mean squared
error between $V\_w(s\_t)$ and $\hat{G}\_t$, where $\hat{G}\_t = \hat{A}\_t + V\_w(s\_t)$ uses the critic's own prediction as a
baseline, the standard variational choice.

The critic's initialization is a stability parameter. A randomly initialized
value head with large weights returns values of order one on hidden states of
norm tens, while the returns in the first steps are of order the reward, so
the first value loss is large and its gradient floods the shared backbone. The
notebook initializes the value head with a small orthogonal or near-zero
output layer, clips the value change between the old and the new policy
against the policy's own ratio (the PPO value clip), and reports the explained
variance of the critic, $1 - \mathrm{Var}(G - V)/\mathrm{Var}(G)$, as a diagnostic. An explained variance near zero
means the critic is no better than the mean and the advantages are essentially
raw returns; a negative one means the critic is anti-correlated and should be
re-initialized or trained longer before trusting the actor's update.

The critic is also the cost of PPO. In the full fine-tuning ledger the critic
is a second trainable model at 16 bytes per parameter, and at 0.6B that
doubles the trainable memory to about 19 GB, above the 15 GiB slot; the LoRA
critic adds a value head on the shared backbone at almost no memory. The
critic-free methods of [Section 25.4](#sec_lm_rlvr) replace the learned baseline with a group of
sampled responses and pay in sampling what PPO pays in memory. The comparison
is a resource question, not a quality claim: for a given set of prompts and
samples, a good critic has lower variance than a group mean over eight
samples, and it also takes the memory and the second backward pass. The PPO
notebooks keep the critic in the T2 full run and use a value head on the actor
for the T1 run, and the exercise measures the reward curve of the two.

The advantage whitening of the previous subsection interacts with the critic.
Subtracting the batch mean and dividing by the population standard deviation
is a change of scale and offset of the advantages, not a baseline: the true
baseline is the critic, and whitening only normalizes the scale across steps.
A batch with one advantage, or a batch of one token, has zero variance and is
left unwhitened; a batch with a single long response has a single effective
sample and the whitening is a rescaling of that sample's gradient. The
notebook records the mean and standard deviation of the pre-whitening
advantages per step; a standard deviation near zero with a non-zero mean
advantage means the batch has no contrast and the step is a pure push in one
direction.

### KL Controllers, β Schedules and the Direction of the Penalty <a id="ppo-kl-control" name="ppo-kl-control"></a>

A fixed β assumes the KL per token that the run reaches is the one the
author intended. It rarely is: the sampled KL depends on the learning rate,
the batch size, the reward scale and the length of the responses, so a β
chosen on a pilot run with 128 tokens is not the same penalty at 256 tokens.
The original PPO-instruct recipe makes the coefficient adaptive. Define a
target $d\_{\text{target}}$ for the mean sampled KL per token (or per response), and after each
batch of updates set

$$\beta\_{t+1} = \mathrm{clip}\left(\beta\_t \cdot \left(1 + \kappa (K\_t - d\_{\text{target}})\right),\ \beta\_{\min},\ \beta\_{\max}\right)$$

with $\kappa$ a small step such as $0.1$ and the clip keeping the coefficient
positive. When the observed KL is above the target the penalty rises; when
below, it falls. The controller is a proportional feedback loop on the
constraint, not a change to the objective: at the controlled equilibrium the
KL sits near its target, and the policy optimizes the reward under that
effective constraint. The target is often written as a per-token value scaled
by the response length, because the same sequence KL corresponds to different
per-token KL at different lengths.

An adaptive controller has three failure modes to watch. If the target is too
low for the reward scale, β rises to its ceiling and the policy barely
moves: the reward curve is flat and the KL is at the target, which is a
ceiling not a success. If the target is too high, the controller lets the
policy drift far from the reference, and the reward's exploits appear before
the controller reacts. And the observed $K\_t$ is a sampled estimate with its own
variance, so a controller with a large $\kappa$ chases noise; the clip on β and a
small $\kappa$ damp it. The notebook logs the coefficient, the sampler's per-token
$\hat{k}\_1$ and the diagnostic k₃ at each step, and the exercise compares the fixed
and adaptive arms at matched reward.

The direction of the divergence is the second lever hidden in the same
equation. The objective's KL is $D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}})$, the reverse divergence, and the estimator
used inside the reward determines whether the gradient is that direction or
the forward one. The technical result of [Section 25.2](#sec_lm_rlhf_ppo)'s earlier subsection is that with
the sampled token held fixed, k₁ has zero expected gradient, k₂'s expected
gradient is the reverse divergence's and k₃'s is the forward divergence's. In
the reward form, k₁ enters the return and the policy gradient acts on the
log-probability of the sampled token; the resulting expected gradient is the
gradient of the reverse KL. In the loss form, a k3 penalty gives the forward
divergence's gradient even though its expectation estimates the reverse
divergence, and the two optima can put very different probability on the
tokens the reference never chose. The notebook, therefore, keeps β on the
k₁ reward and treats k₃ as a diagnostic, and Section 25.4's GRPO objective
uses the k₃ loss form with β small or zero and says so.

A subtlety of sequence-level against token-level regularization is the length
effect. The sequence KL $\sum\_t h\_t$ grows with the number of tokens; a fixed per-token
β therefore penalizes longer responses more in total and pushes the policy
to be terse unless the reward compensates. This is not a bug but the
objective: if the reward per token is constant, the KL regularizer alone
favours the shortest response with a positive reward. When the reward is a
terminal scalar independent of length, the balance between length and reward
is set by β and the reward scale, and response length is the first
diagnostic to plot beside the reward. A per-sequence penalty that divides by
length removes the length bias of the penalty but changes the objective to a
mean-reward-per-token one, which is a different trade; the notebook's
length-control exercise is the comparison.

The coefficient also changes what a comparison across recipes means. A run at
$\beta = 0.05$ with a stronger learning rate may have a larger KL at the same step than a
run at $\beta = 0.1$ with a lower one; comparing returns at matched step without matched
KL confounds the two. The fair axis of a comparison is reward against KL (or
against $d = \sqrt{D\_{\text{KL}}}$ as in [Section 25.6](#sec_lm_overoptimization)), because it shows the path the run takes rather than
its position at an arbitrary clock. The notebook's claims are stated on that
axis, and the adaptive controller is reported as a way of tracing the path of
a fixed KL target, not as a different optimum.

### What Breaks PPO-RLHF: A Diagnostic Table <a id="ppo-stability" name="ppo-stability"></a>

PPO-RLHF fails in ways that show on a small set of curves before they show in
the loss. The notebook records one row per step: the mean and standard
deviation of the advantages, the clip fraction, the ratio distribution, the
sampled per-token KL and the sequence KL, the mean response length, the
entropy of the policy, the value loss, the explained variance of the critic,
the reward-model score, and the learning rate. A run that looks healthy has a
clip fraction in the few-percent range, a KL that rises and then plateaus, a
reward that rises with the length in a stated way, a critic explained variance
above about 0.5, and an entropy that declines slowly. Each departure names a
cause; the table is the map.

| symptom | likely cause | the check |
|---|---|---|
| clip fraction near zero from the first step | learning rate too low, or ratio at the first step not one because the sampling and scoring temperatures differ or dropout is on | ratio at step 0 against $10^{-4}$; compare sampling and scoring mode |
| clip fraction at or above 0.2 from the first step | learning rate too high, or too many epochs on stale rollouts | ratio histogram; lower the learning rate or the epochs |
| reward rises, length rises, KL accelerates | reward is length-biased or another exploit; the policy is leaving the reference | reward against length and the perturbation probes of [Section 25.1](#sec_lm_reward_models) |
| entropy collapses in tens of steps | update too large, or positive advantage concentrated on high-probability tokens | the covariance formula of [Section 25.4](#sec_lm_rlvr); asymmetric clip or entropy term |
| value loss spikes at the first step | critic initialized too large | explained variance and the value head's initial scale |
| KL falls toward zero while reward stalls | β too high or a controller target too low | the β trace and the reward-scale ledger |
| ratios drift far from one within one batch | too many PPO epochs or minibatches over the same rollouts | epoch count and the ratio histogram |
| reward rises then falls with KL continuing | overoptimization; the proxy is being exploited | referee and KL peak of [Section 25.6](#sec_lm_overoptimization) |
| NaN in the first backward | bf16 log-softmax or an unclipped value or reward | fp32 log-softmax check; finite statistics before backward |

The number of PPO epochs is the most common source of silent instability. The
surrogate assumes the samples are from $\pi\_{\theta\_{\text{old}}}$, and after one full-batch update
they are not; one epoch over one minibatch is exactly on-policy, and two
epochs over four minibatches is already a compromise whose ratio drift the
clip is meant to bound. A run that uses four epochs and a high learning rate
sees its ratios leave the band, its clip fraction rise, and its reward curve
noisy. The safe recipe is to lower the number of epochs before lowering the
clip bound; the clip is a guard, not a licence to take a large off-policy
step. The notebook's PPO epochs cell toggles one, two and four epochs on the
same logged rollouts and reports the clip fraction and the reward at matched
samples.

Reward normalization is a second lever. A reward model's scales differ across
heads and across training steps: the logistic loss's margin can grow without
the ordering changing, so the same response can receive 3 from one head and
0.3 from another. Whitening the advantages already normalizes the scale within
a batch, but the critic sees the raw returns and the value loss scale follows
the reward. The notebook reports the reward's mean and standard deviation per
step and, if a head's scale drifts, divides the reward by a frozen
development-set standard deviation, not by the batch's own (which would make
the advantage scale change with the samples). The clipped value loss and the
small value-head init are chosen together with this scale.

Numerical precision matters more than its cost suggests. The ratio is a ratio
of exponentials of log-probabilities, so a bf16 log-softmax over 151,936
tokens has an absolute error that becomes a ratio error of the same order, and
the clip then triggers on noise. The fix is to compute log-softmax in fp32 and
store the selected token's log-probability in fp32; the memory is one scalar
per token and the speed difference is negligible against the hidden states.
The reference and old log-probabilities are the same quantities for the same
tokens, so any mismatch between the unbatched and batched paths shows up as a
ratio different from one at step 0; the notebook's first check before any
update is exactly that equality, and a run that fails it stops before spending
GPU time.

Finally, a PPO run on a learned reward is not self-validating. The reward the
policy climbs is the head's score, and the head can be wrong; the diagnostics
above detect instability, not exploitation. The independent referee of [Section 25.6](#sec_lm_overoptimization),
the perturbation probes and the general suite are the only measures of whether
the reward curve means a better model, and every claim of a PPO improvement in
the notebook names the referee's verdict beside the proxy's.

### PPO's Relatives: Critic-Free Baselines and When They Win <a id="ppo-variants" name="ppo-variants"></a>

PPO with a critic is one point in a family defined by what replaces the
baseline and how the samples are normalized. The family matters because the
critic is the memory-expensive part and because the group sampling of [Section 25.4](#sec_lm_rlvr)
gives a baseline for free. Let a prompt be sampled with K responses with
rewards $r\_1, \ldots, r\_K$, and let the policy be updated on all of them. The **group-mean
baseline** of GRPO subtracts the sample mean $\bar r = \frac{1}{K}\sum\_j r\_j$ and standardizes the result;
the **leave-one-out baseline** of RLOO subtracts the mean of the other $K - 1$
rewards, $\bar r\_{-i} = \frac{1}{K - 1}\sum\_{j \neq i} r\_j$; the **greedy baseline** of ReMax subtracts the reward of a
greedy response to the same prompt, which needs one extra deterministic decode
but no group. The three differ in cost and in bias: the group-mean baseline is
biased because the response's own reward appears in its baseline, shrinking
the expected gradient by $(K - 1)/K$, whereas the leave-one-out version is an unbiased
baseline of the same expectation; the greedy baseline is unbiased when the
greedy response is independent of the sample but correlates with the prompt's
difficulty.

The variance of each estimator follows from the number of independent samples.
A group of K responses gives a baseline whose error variance falls like $1/K$,
and the gradient's variance is the variance of $r\_j - \bar r\_{-i}$; the leave-one-out form has
variance $\mathrm{Var}(r) (1 + 1/(K - 1))$ for a fresh response, so K adds diminishing returns. The critic
replaces that group variance with its own approximation error, which shrinks
with training and brings a separate memory cost; with few samples per prompt,
the group baseline is noisier, and with a good critic the one-step error is
smaller. The comparison table in the notebook is by resource, not by a
universal ranking: the critic when a strong critic can be trained and memory
allows, the group when sampling is the available resource and the responses
are cheap enough to draw K per prompt.

The KL regularizer takes a different form in the critic-free methods. GRPO's
objective of [Section 25.4](#sec_lm_rlvr) carries the per-token k₃ penalty in the loss and sets $\beta = 0$ in
the notebooks; RLOO's original form is the PPO clipped objective with the
leave-one-out advantage on each response's tokens; ReMax is a
REINFORCE-with-baseline update with no critic. All of them need the clipping
or a trust region for the same reason as PPO: the surrogate is only valid near
the old policy. The difference is only the baseline, and the KL penalty and
the clip keep their places.

DPO and the direct-alignment family are a different point: they remove
sampling altogether, so they have neither critic nor group and their cost is
one forward and backward pass per pair. Their objective is the same
KL-regularized one at the level of the optimum, but their samples are fixed
preference pairs, not draws from the current policy, and their gradient is a
difference of response log-probabilities rather than a weighted group update.
It is a mistake to compare their curves against PPO's on reward per step,
since they index different quantities; the judged win rate on a common
evaluation set is the axis that makes them comparable, which is how [Section 25.3](#sec_lm_dpo)
reports them.

The practical selection among the four reduces to three questions. Is a critic
affordable? If the model is a full fine-tune at 0.6B or above and the memory
slot is 15 GiB, the group baseline is the only option; at T2 and T3, the
critic is available and buys lower variance per sample. Are responses cheap to
sample? Group methods need K responses per prompt, so generation cost
multiplies by K; when generation dominates the step, which [Section 25.5](#sec_lm_rl_systems) shows it
does, the group's sampling cost is a real cost in the comparison. Is the
reward exact or learned? With an exact verifier, the group baseline and a
large K are natural; with a learned reward, the policy's exploit of the
reward is the larger risk than the estimator's variance, and the referee's
verdict decides.

### The PPO Step in Code and Its Ordering <a id="ppo-code" name="ppo-code"></a>

The order of a PPO step is forced by which quantities must be held fixed across the PPO epochs. The rollout buffer holds, per response token: the input id, the position id, the response mask, the action's log-probability under the old policy, the log-probability under the reference, the critic's value, the per-token reward, the advantage and the return; per response it holds the prompt id, the response length, the truncation flag and the reward model's score. The old policy's log-probabilities and the reference's are computed once, at the rollout, under the same weights and the same temperature that sampled the response; the value comes from the critic's forward pass on the same hidden states; the reward model's score is one forward per complete response; then the returns and advantages are computed by the GAE scan and the truncation penalty is applied at the last token of a truncated response. Only after all of these are fixed does the policy update begin.

Each update pass over the buffer takes a minibatch, recomputes the actor's forward and the selected token log-probabilities under the current weights, forms the ratio $\rho\_t$ and the clipped surrogate, recomputes the critic's values, forms the value loss against the fixed returns, and backpropagates the sum. The actor and critic may share a backbone (the LoRA configuration) or be separate (the full fine-tuning configuration); if they share, the loss is the sum of the policy term and the value term scaled by their coefficients and the backward flows through the shared trunk once, which is cheaper and couples the two objectives' gradients. The entropy term, when present, is computed from the same logits and subtracted with a small coefficient; it is a regularizer of the policy's distribution, not part of the clipped surrogate, and it changes the optimum of the objective if it is large enough to matter. At the end of the minibatch the gradients are clipped by the global norm, the optimizer steps, and the scheduler advances. The second epoch recomputes the ratio with the updated weights against the same old log-probabilities, which is why the ratio drifts and why the number of epochs is a stability parameter.

Three ordering rules are worth stating as checks. The sampling and scoring temperatures must match, because the first minibatch's ratio is $\pi\_{\theta\_{\text{old}}}(y\_t)/\pi\_{\theta\_{\text{old}}}(y\_t)$ only if the log-probability is computed over the same distribution that generated the token; a generation with nucleus sampling at temperature $T$ and a scoring at temperature 1 gives a first ratio different from one and the clip fires on the first update. The reference log-probabilities must be computed with the adapter disabled (or the reference weights loaded) and must not be cached from a previous policy state; the reference is the fixed anchor of the KL, not the old policy. And the reward model must see the response with the same chat template and end-of-turn token that the policy generated, because the reward reads the last non-pad token under that template; a response truncated before its end-of-turn token is not a reward-model preference, which is why the truncation penalty replaces its score rather than letting the reward model score an unfinished answer. The notebook's fixture checks all three -- ratio one at step zero, reference log-probabilities invariant across the optimizer step, and a truncated response receiving the fixed penalty -- before any training run starts.

### Truncation, Length and the End of the Episode <a id="ppo-length" name="ppo-length"></a>

The episode ends at the end-of-turn token, and everything about length follows from where that token falls. A response that reaches the `max_new_tokens` limit without an end-of-turn token is truncated; its final state is not a terminal state the policy chose, and the fixed negative penalty at its last token is the objective's way of saying that the episode did not end properly. Training without that penalty teaches a simple shortcut: a response that never emits end-of-turn avoids the terminal reward and the KL charges of the tokens it would otherwise have generated, so the policy can learn to ramble to the cap. The penalty has to be negative enough to outweigh the reward the response would otherwise collect but not so negative that the policy stops writing long answers that do end; the book's value of $-1$ is one choice, and the notebook reports the truncation rate beside the reward curve so that the two are read together. A truncation rate that rises while the reward rises is the policy learning to avoid the end of the episode, not to answer better.

Length is the most reliable channel through which a learned reward is exploited, and the length accounting starts in the objective. The sequence KL is $\sum\_t h\_t$, so a fixed per-token $\beta$ makes a response of length $L$ pay $L$ times the per-token charge; with a terminal reward independent of length, the KL alone pushes the policy toward short responses, while a reward model with a positive length bias pushes it toward long ones, and the equilibrium length is where the two meet. The equilibrium is visible in the two-sided comparison: a run with $\beta = 0$ and the same reward model grows the response length to the cap, a run with a reward model debiased against length grows it far less or not at all, and a run with a large $\beta$ may shrink it. The notebook plots the median and the 95th percentile of the response length, the truncation rate and the reward on one figure, and reads the reward per token beside the reward per response so that a length-driven gain is not mistaken for a quality gain. A reward model whose score is a sum over tokens rather than a terminal scalar would change the length accounting; the terminal-scalar design of the section is the reason the length bias is a single scalar per response and why the plots are so direct.

The length of the prompt is a separate term. The response mask excludes the prompt tokens from the loss and from the per-token rewards, so the policy pays no KL for its prompt and the advantages are computed over the response only; a batch with varying prompt lengths uses left padding with explicit position ids, and the last non-pad index of each prompt starts the response. The `max_new_tokens` cap is a budget of the run; a curriculum that raises the cap with training trades the early truncation rate for late length, and its schedule is recorded with the checkpoint because a resumed run must restore the cap it was trained under. The diagnostic that catches most length errors is the per-prompt ratio of the response reward to the response length, plotted against the length ratio of the two responses the reward was trained on; if the policy's length moves while the reward per token on matched pairs does not, the gain is length.

### Reward Error in the Advantage and the Critic's Coupling <a id="ppo-rm-error" name="ppo-rm-error"></a>

The reward of a response is the reward model's score, with an error $e = r\_\phi(x, y) - r^\ast(x, y)$ relative to the true preference. The error enters the terminal reward and therefore every token's advantage of that response with the same sign: $\hat A\_t$ contains the terminal score with coefficient one at the last token and a decaying coefficient through the GAE recursion for earlier tokens. A per-response error shifts the whole response's advantages up or down together, which is a response-level weighting of the policy gradient; it does not average out over the tokens of one response, only over responses. The standard deviation of the error across responses therefore sets the gradient noise from the head, and its bias -- a systematic preference the head has, such as length -- is a systematic direction the policy follows. An ensemble's mean reduces the variance by $1/M$ when the heads' errors are independent and by much less when they share a bias; the mean-minus-spread combination penalizes the responses where the errors disagree, which is a heuristic against variance but not against a shared bias. The reward-model probes and the independent referee are the instruments for the bias; no estimator over the same head removes it.

The critic sees the same noisy rewards through its targets. With returns $G\_t$ containing the terminal score and the KL penalties, the critic's value loss is fit to the noisy return; the advantage is $\hat A\_t = G\_{\text{estimated}} - V$, and a critic that fits the noise in the returns passes that noise into the baseline rather than removing it. The explained variance diagnostic is computed against the same noisy returns, so a high explained variance means the critic fits the returns, not that the returns are unbiased. The critic's bias from its own initialization decays with training; the reward's bias does not. Two practical consequences: a small critic learning rate or a longer critic warm-up before the actor moves reduces the early advantage bias, and a reward ensemble whose spread is added to the advantage as a penalty (mean minus a spread) is a conservative objective whose optimum differs from the mean-reward optimum -- the policy trades expected reward for agreement between heads, which is desirable only if disagreement correlates with error. The section's comparison of the critic-free methods is thus not only a variance comparison: with a learned reward, the choice of baseline and the choice of reward treatment interact, and the diagnostic table's separate rows for the reward scale and the critic's variance are the two axes of that interaction.

### Batch Composition, Prompt Diversity and the Reuse Trade <a id="ppo-batch" name="ppo-batch"></a>

A PPO step's batch is a set of prompts each with one sampled response (the section's configuration keeps $K = 1$ in PPO; the group methods use $K \gt 1$). The number of prompts per step sets the variance of the reward estimate and of the per-token KL, and the rollout cost grows linearly with prompts times the sampled tokens. With 64 prompts of 256 tokens at the T2 size, the step's 16,384 response tokens are the sample over which the KL and the advantages are estimated; the per-prompt reward's variance is large relative to its mean when prompts are diverse, so the advantage whitening over the batch is a crude normalization of a heavy-tailed distribution. The notebook reports the per-step reward distribution's mean, standard deviation and interquartile range, and a batch of a few dozen prompts is noisy enough that the step-to-step reward curve needs a moving average to read. Prompt diversity matters for the same reason it mattered for the reward model: a batch drawn from few prompt templates teaches the policy the template's quirks, and the step's KL on those prompts falls without a general improvement. The notebook samples prompts without replacement within an epoch and reports the number of distinct prompts in the batch.

The number of PPO epochs over the rollout is the reuse trade. Each additional epoch multiplies the number of policy updates per generated token, reducing the sampling cost per update, at the price of moving the ratio further from one and invalidating the surrogate's importance-sampling assumption. The section's diagnostic table treats ratio drift as the symptom; the quantitative version is that after an update the ratio is $\exp(\log \pi\_{\text{new}} - \log \pi\_{\text{old}})$, and its scale is the update's step size in log-probability units, which is the product of the learning rate and the policy gradient's norm, divided by the token's probability. Tokens with small probability under both policies get large ratios, which is why the clip fraction concentrates on the rare tokens and why the per-token ratios' histogram has a long right tail. An entropy bonus or an asymmetric clip changes that tail; more epochs do not. The sampling cost is the other side: because generation leads the phase time (the systems section's measurement), reducing the rollout frequency is a real saving, and the epoch count is the knob an engineer is tempted to turn; the notebook's one-two-four epochs cell is the measurement that shows where the ratio leaves the band.

A smaller prompt batch with more epochs and a larger batch with fewer is the same product of prompts and epochs; the difference is the variance of the gradient within a step and the length of the off-policy span. The book's T2 recipe (64 prompts, two epochs, four minibatches) is a compromise tested on the recorded rollouts, and the exercise measuring epochs at matched samples is the comparison the reader can make; the general principle is to spend the compute on fresh samples while the ratio remains well within the band, and to expand the batch before expanding the epochs.

### What the Notebook Measures <a id="ppo-notebook" name="ppo-notebook"></a>

The notebook asks two questions: do the advantages the code computes equal
hand-computed ones, and what does each role cost in seconds and bytes? It also
measures how the proxy reward, the sampled KL and the response length move
with β.

The policy is the SFT checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft) with the reward head of [Section 25.1](#sec_lm_reward_models); prompts
come from UltraFeedback's `train_prefs` and are disjoint from the prompts the reward
model was trained on. At T2 the run uses LoRA rank 32 on all linear layers,
200 steps of 64 prompts, 256 new tokens per response, two PPO epochs over four
minibatches, $\gamma = 1$, $\lambda = 0.95$, $\epsilon\_{\text{clip}} = 0.2$ and $\beta \in \\{0, 0.05\\}$. The T1 reduction is 60 steps of 16
prompts, 192 new tokens, the same two values of β and three seeds.

The checks precede any GPU time. A fixture of three tokens with $V = (0.5, 0.4, 0.3)$, per-token
log-ratios $(0.2, -0.1, 0.3)$, terminal reward $R = 1$, $\beta = 0.1$ and $\lambda = 0.95$ gives advantages $(0.399175, 0.5465, 0.67)$ and
returns $(0.899175, 0.9465, 0.97)$ to $10^{-6}$; padding the same fixture to length 8 leaves them unchanged
and puts exact zeros on the padding, and at the first minibatch every ratio is
1 to $10^{-4}$ with dropout off. The k₁, k₂ and k₃ identities are checked on a
5-outcome categorical in float64 to $10^{-9}$ and by Monte Carlo on two Gaussians
with $2 \cdot 10^6$ samples. Against a reference implementation, OpenRLHF's 0.6B
configuration on a recorded batch matches the advantages within $10^{-5}$ in fp32
and the loss within $10^{-4}$ relative.

The claims that survive the noise are two. The per-role bytes from `d2l.rlhf_memory` match
`torch.cuda.max_memory_allocated` within 10%, and the per-phase seconds from `d2l.PhaseTimer` put generation first. The
proxy reward rises in both β arms, and the difference between the arms at
the last step is reported with a paired interval over 200 held-out prompts:
the notebook reports a difference only when the interval excludes zero. The
sampled KL and the response length are plotted beside the reward, because a
reward that rises while the sampled KL grows unchecked is the symptom the
later sections of this chapter measure. The reused pieces are `d2l.ppo_epochs` from [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) as
the oracle for the clipped objective on a tabular problem, `d2l.token_logprobs` and `d2l.RewardModel` from
[Section 25.1](#sec_lm_reward_models), and `d2l.lora_disabled` from [Section 24.4](24_chapter_lm-07-finetuning.md#sec_lm_lora); the fallbacks are a separate LoRA critic when the
shared backbone degrades the policy, and 128 new tokens or vLLM when `transformers.generate` is
too slow at T1.

<!-- Figure slot: fig_lm_ppo_roles: the four models and the tensors that flow between them, with bytes. -->
<!-- Figure slot: fig_lm_ppo_curves: proxy reward, sampled KL and response length against steps for both beta values. -->

### Summary <a id="summary-2" name="summary-2"></a>

- PPO-RLHF runs four roles: trainable actor and critic at 16 bytes per
  parameter (about 9.5 GB each for Qwen3-0.6B), and frozen reference and
  reward at 2 bytes each (about 1.2 GB); full fine-tuning needs 21.4 GB before
  activations, while LoRA shares the base with the reference, puts a value
  head on the actor's hidden state and cuts the static state below 4 GB. - The
  per-token reward $-\beta(\log \pi\_{\theta\_{\text{old}}} - \log \pi\_{\text{ref}})$ plus the reward-model score at the last token, with a
  fixed penalty for truncation, gives a return to every token; GAE runs with
  $\gamma = 1$ and no bootstrap past end-of-turn, advantages are whitened with the
  population standard deviation over valid tokens, and padding is exact zero.
  - The clipped surrogate of [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) and the masked value loss are unchanged; what
  is new is the mask, the fixed old and reference log-probabilities, and the
  sampling cost. - With $h = \log \pi\_\theta - \log \pi\_{\text{ref}}$, the estimators $k\_1 = h$, $k\_2 = h^2/2$ and $k\_3 = e^{-h} + h - 1$ satisfy: k₁ and
  k₃ are unbiased for $D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}})$; k₁ has zero expected gradient, while k₂'s
  expected gradient is the reverse divergence's and k₃'s is the forward
  divergence's. A loss written as k₃ therefore does not regularize the
  reverse divergence it estimates. - Folding k₁ into the reward couples
  tokens through the return, restoring the cross-token terms that per-token
  k₂ losses miss; on a two-token vocabulary the mean is 0.231, k₁ has
  standard deviation 0.65 and k₃ 0.05. - Implementation choices decide
  outcomes: dropout off, left padding with explicit positions, small
  value-head initialization and value clipping, one or two epochs over four
  minibatches, fp32 log-softmax, a truncation penalty, equal sampling and
  scoring temperatures, and reference log-probabilities with adapters
  disabled. - The notebook checks the three-token advantage fixture to $10^{-6}$,
  padding invariance and ratio 1 at the first step, the KL identities in
  float64 to $10^{-9}$ and against OpenRLHF; memory matches within 10%, generation
  leads the phase time, and the two β arms are compared with a paired
  interval over 200 prompts.

- The objective is $\max\_\pi \mathbb{E}\_{y\sim\pi}[r\_\phi(x,y)] - \beta D\_{\text{KL}}(\pi \Vert \pi\_{\text{ref}})$, whose optimum is the tilted policy $\pi^\ast \propto \pi\_{\text{ref}} \exp(r\_\phi/\beta)$; the per-token
  k₁ reward sums to the sequence KL plus the terminal reward in expectation,
  so the reward form and the KL objective agree.
- The clipped surrogate minimises $-\mathbb{E}[\min(\rho\_t \hat{A}\_t, \mathrm{clip}(\rho\_t, 1-\epsilon, 1+\epsilon)\hat{A}\_t)]$: it is flat once a positive-advantage
  token has been raised past $1+\epsilon$ or a negative-advantage token lowered below
  $1-\epsilon$, and inside the band it is the importance-weighted policy gradient; the
  clip fraction is the diagnostic.
- GAE with $\gamma = 1$ interpolates one-step TD ($\lambda = 0$) and the Monte Carlo return
  ($\lambda = 1$); the critic's initialization, value clip, explained variance and the
  advantage whitening determine whether the advantages are signal; a second
  trainable critic doubles the 0.6B full fine-tuning memory to about 19 GB.
- A fixed β depends on reward scale, length and learning rate; the adaptive
  controller $\beta\_{t+1} = \mathrm{clip}(\beta\_t(1 + \kappa(K\_t - d\_{\text{target}})))$ holds a KL target, with the failure modes of a ceiling, a
  target too high and chasing noisy KL; the direction of the divergence is
  chosen by the estimator (k1 and k2 reverse, k3 forward) and the sequence KL
  grows with length.
- The diagnostic table maps clip fraction, reward and length drift, entropy
  collapse, value-loss spikes, ratio drift, β traces and NaN to their
  causes; one epoch is on-policy, more epochs need the clip, fp32 log-softmax
  is mandatory, and a PPO gain is claimed only against an independent referee.
- Relatives replace the critic with a group mean (GRPO, biased by $(K-1)/K$),
  leave-one-out (RLOO, unbiased), or a greedy baseline (ReMax); the choice is
  by memory, sampling cost and reward type, and DPO removes sampling
  altogether, so its axis is the judged win rate rather than reward per step.
- The PPO step's ordering is fixed by the buffer: old and reference log-probabilities, values and rewards are computed once at the rollout, then each epoch recomputes ratios against the same old values; mismatched sampling and scoring temperatures, a cached reference, or a wrong template fails the first-step ratio check.
- Truncation takes a fixed negative penalty instead of the reward score; the sequence KL grows with length, so length is the first diagnostic, and the reward per token on matched pairs distinguishes a length gain from a content gain.
- Reward-model error enters every token's advantage of a response together; a per-response bias is a systematic policy direction no baseline removes, and the mean-minus-spread ensemble trades mean reward for agreement between heads.
- Prompts per step set the variance of the reward and KL estimates, and more PPO epochs reuse the rollout at the price of ratio drift concentrated on rare tokens; the book's recipe trades fresh samples before epochs.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) Bias and variance of the three estimators.** On the two-token
   vocabulary with $y \sim \pi\_\theta = (2/3, 1/3)$ and $\pi\_{\text{ref}} = (1/3, 2/3)$, compute the mean and variance of k₁, k₂ and
   k₃ and check the values against the text; say why k₃ is preferred as a
   diagnostic and k₁ as the reward. 1. **(derive) Expected gradients and the
   missing cross terms.** Show that, with the sampled token held fixed, the
   expected gradients of k₁, k₂ and k₃ are $0$, $\nabla D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}})$ and $\nabla D\_{\text{KL}}(\pi\_{\text{ref}} \Vert \pi\_\theta)$; then
   explain why a sum of per-token k₂ losses misses the cross-token terms of
   the sequence divergence and why folding the penalty into the reward
   recovers them. 1. **(derive) The three-token fixture at three λ.**
   Compute the advantages and returns of the fixture with $\lambda \in \\{0, 0.95, 1\\}$ and interpret
   the limits: one-step TD, the run's setting, and the Monte Carlo return. 1.
   **(measure) Whitening advantages and returns.** Run the T1 configuration
   with advantages unwhitened, with advantages whitened, and with returns
   whitened in place of advantages; report the proxy reward, the sampled KL
   and the response length. 1. **(measure) Adaptive KL controller against
   fixed β.** Replace the fixed β with a controller that raises or
   lowers it each step toward a KL target equal to the time-averaged sampled
   KL of the $\beta = 0.05$ arm, and compare reward, KL and length at matched compute.
   1. **(check) Padding invariance.** Pad the three-token fixture to length 8
   and to length 16, confirm through the actual functions that the advantages
   and returns on the valid positions do not change and that padding is exact
   zero, and confirm that the ratio at the first minibatch is 1 to $10^{-4}$ with
   dropout off. 1. **(open) Critic-free PPO with leave-one-out.** On the same
   prompts and budget, replace the critic with the leave-one-out baseline of
   [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) over a group of samples, report the memory saved and the reward and KL
   curves, and say what this has in common with [Section 25.4](#sec_lm_rlvr).

1. **(derive) The three clip cases and their gradients.** Write the derivative
   of the clipped surrogate with respect to $\log \pi\_\theta(y\_t\mid s\_t)$ in the three regions of $\rho\_t$
   and both signs of $\hat{A}\_t$, and show where the gradient vanishes and where it
   equals the policy gradient.
1. **(derive) The GAE bias-variance interpolation.** Show that $\hat{A}\_t = \sum\_{l} (\gamma\lambda)^l \delta\_{t+l}$ telescopes
   to $G\_t - V(s\_t)$ at $\lambda = 1$ and equals $\delta\_t$ at $\lambda = 0$; express the bias from critic error and
   the variance from reward noise as functions of λ.
1. **(derive) The adaptive controller's equilibrium.** For a quadratic reward
   around the reference, derive the KL the controller settles at and show how
   $\kappa$ and the clip on β change the response to a step in the reward scale.
1. **(measure) Fixed against adaptive β.** Run the PPO configuration with a
   fixed $\beta = 0.05$ and with a controller targeting the same mean per-token KL;
   report the reward, KL, length and clip fraction against KL on one plot and
   say which arm reaches the same KL with more reward.
1. **(measure) One, two and four PPO epochs.** On the same logged rollouts,
   train one, two and four epochs and report the clip fraction, the ratio
   distribution and the reward at matched samples; identify the epoch count at
   which the ratio leaves the band.
1. **(open) A critic-free PPO arm.** Replace the critic with leave-one-out
   over groups of eight and run the T1 configuration; compare reward, KL and
   length with the value-head arm at matched samples and report the memory
   saved.
1. **(derive) Length equilibrium under KL.** For a terminal reward $r(L)$ and a per-token KL cost $\beta h$ per token, derive the response length that maximizes $r(L) - \beta L h$ for a linear reward $r(L) = a L$; interpret the two regimes $a \gtrless \beta h$ and say what a length-biased reward model changes.
1. **(derive) Ratio scale per token.** Using the ratio $\rho_t = \exp(\log\pi_{\text{new}} - \log\pi_{\text{old}})$ and a first-order update, express the log-ratio in terms of the learning rate, the advantage and the token probability, and explain why rare tokens have the largest ratios and the largest clip fraction.
1. **(measure) Truncation penalty sweep.** Run the T1 configuration with the truncation penalty at $0, -0.5, -1$ and $-2$ and report the truncation rate, the response length and the reward; identify the penalty at which the policy stops avoiding the end-of-turn token.
1. **(measure) Reward error into the advantage.** Add a fixed bias and Gaussian noise to the reward model's scores (per response and per token) and measure the policy's reward, length and KL curves; explain which perturbation moves the gradient mean and which moves its variance.
1. **(check) The first-step ratio under a temperature mismatch.** Sample at temperature 1 and score at temperature 0.8, then at matching settings, and measure the ratio distribution at the first minibatch; state the clip fraction each produces.

## Direct Preference Optimization and Its Variants <a id="sec_lm_dpo" name="sec_lm_dpo"></a>

In [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences), reading the KL-regularized optimum backwards made the reward of a
response β times its log-ratio to the reference, up to a term of the prompt
that comparisons cannot see ([Eq. 15.8.3](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#eq_dpo_reward)). Substituting that reward into the
Bradley-Terry model ([Eq. 15.3.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_bradley_terry)) turns preference fitting into a classification loss
on the policy itself, with no sampling and no reward model: Direct Preference
Optimization (DPO) (Rafailov et al., 2023). The equation says which loss to
minimize; it does not say what happens to the probability of the preferred
response while the loss falls. A first cell shows both the chosen and the
rejected log-probabilities falling while their margin grows. What the loss
does to each response, what the reference fixes, and where the pairs come
from are the subjects of this section.

### The Loss and Its Gradient <a id="dpo-loss" name="dpo-loss"></a>

For a pair $(x, y\_w, y\_l)$ of responses to one prompt, let $h\_\theta(y) = \log\pi\_\theta(y\mid x) - \log\pi\_{\text{ref}}(y\mid x)$ be the sequence log-ratio,
built from the supervised tokens of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft) and summed, not averaged, over them.
The DPO loss is

$$\mathcal{L}\_{\text{DPO}}(\theta) = -\mathbb{E}\_{(x, y\_w, y\_l)}\left[\log\sigma\left(\beta h\_\theta(y\_w) - \beta h\_\theta(y\_l)\right)\right],$$

the negative log-likelihood of the preferred response under the Bradley-Terry
model whose reward is the implicit reward $r\_\theta(x, y) = \beta h\_\theta(y)$. The prompt-dependent term $\beta \log Z(x)$
of [Eq. 15.8.3](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#eq_dpo_reward) cancels in the difference between the two responses, which is why the
loss needs no partition function and no reward head. A mean over tokens in
place of the sum is SimPO's choice, treated with the relatives below.

Write $\Delta = \beta h\_\theta(y\_w) - \beta h\_\theta(y\_l)$ for the implicit-reward margin. Differentiating, and using that the
reference does not depend on $\theta$,

$$\nabla\_\theta \mathcal{L}\_{\text{DPO}} = -\beta\sigma(-\Delta)\left(\nabla\_\theta h\_\theta(y\_w) - \nabla\_\theta h\_\theta(y\_l)\right) = -\beta\sigma(-\Delta)\left(\nabla\_\theta \log\pi\_\theta(y\_w\mid x) - \nabla\_\theta \log\pi\_\theta(y\_l\mid x)\right).$$

The weight $\beta\sigma(-\Delta)$ is one scalar for the pair and the same scalar multiplies every
token of both responses; the gradient inside the parentheses is a difference
of per-token log-probability gradients, so there is no credit assignment
inside a response. A token that occurs only in the rejected response receives
the same push as the token whose mistake caused the rejection. The gradient
vanishes as the margin grows, so a pair well ordered by a large margin stops
moving the policy, and pairs with a small margin carry most of the loss. At a
policy equal to its reference, $\Delta = 0$, the loss is $\log 2$ and the derivative with
respect to $\log\pi\_\theta(y\_w\mid x)$ is $-\beta/2$; the notebook checks both.

### The Reference Decides the Reward <a id="dpo-reference" name="dpo-reference"></a>

Because the implicit reward is a log-ratio, the same pairs trained against a
different reference are a different objective with a different optimum. For a
Bradley-Terry expert with reward $r^\ast$, the population minimizer of the DPO loss
is the tilted policy $\pi\_\theta(y\mid x) \propto \pi\_{\text{ref}}(y\mid x)\exp(r^\ast(x,y)/\beta)$ of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized); the reference is therefore part of the model,
not a normalization. Three references make the effect concrete:

| reference | implicit reward $\beta h\_\theta(y)$ | what it anchors | what changes |
|---|---|---|---|
| SFT checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft) | $\beta(\log\pi\_\theta - \log\pi\_{\text{SFT}})$ | drift from the instruction-tuned policy | the default; pairs from another model have an off-policy gap |
| base pretrained model | $\beta(\log\pi\_\theta - \log\pi\_{\text{base}})$ | drift from the pretraining policy | the reward includes the instruction-tuning shift |
| uniform over the vocabulary | $\beta(\log\pi\_\theta(y\mid x) + \lvert y\rvert\log V)$ | no learned anchor; length enters explicitly | the implicit reward is the policy's own log-probability plus a length term |

The first reference is the one the notebook uses. UltraFeedback's pairs were
written by another model, so the reference is not the model that wrote the
pairs: the implicit reward is anchored to the SFT checkpoint rather than to
the generator, and the off-policy gap is the mismatch between the policy that
wrote the pairs and the reference that prices them. The gap is small only when
the pairs come from the reference itself, as in the finite-instance exercise
of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences). The base reference makes the implicit reward include the difference
between pretraining and instruction tuning, so instruction-following behaviour
that SFT added is charged or rewarded by the objective itself. With a uniform
vocabulary reference the reference log-probability is $-\lvert y\rvert\log V$, so the implicit
reward grows with length through the anchor as well as through the policy's
own log-probability; the notebook leaves that arm to the exercise. A fixed set
of comparisons trains offline, and it inherits the coverage and pessimism
questions of [Section 15.7](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_offline): the loss says nothing about responses the pairs never
contain, and the gradient on a rejected response moves mass outside the
support of the data. Reference log-probabilities are cached once with the
adapters disabled under `d2l.lora_disabled`, and `d2l.cache_ref_logps` asserts eval mode so that the reference
is the reference at every step.

### Likelihood Displacement <a id="dpo-displacement" name="dpo-displacement"></a>

The DPO loss is a function of a difference, so it rewards a larger margin and
is indifferent to what happens to the two responses separately. Because the
parameters are shared across all responses, a step that increases the margin
can lower the log-probabilities of both responses: the chosen response falls,
the rejected one falls more, and the loss still goes down. The paper called
this *likelihood displacement*; the notebook's first cell is the symptom, and
the linear-softmax calculation below is the mechanism.

Let a policy over a finite set of responses be $\pi\_\theta(y\mid x) = \mathrm{softmax}(z)\_y$ with logits $z\_y = \theta^\top \phi\_y$, features
$\phi\_y$, and Gram matrix $K = \Phi\Phi^\top$ with entries $K\_{uv} = \phi\_u^\top \phi\_v$. One gradient-descent step of size
$\eta$ on the loss, with $\Delta = \beta h\_\theta(y\_w) - \beta h\_\theta(y\_l)$ and $c = \eta\beta\sigma(-\Delta)$, moves the logits by

$$\delta z = c K (e\_w - e\_l), \qquad \delta z\_v = c(K\_{vw} - K\_{vl}).$$

The log-ratio margin $m = h\_\theta(y\_w) - h\_\theta(y\_l)$ changes by

$$\delta m = \delta z\_w - \delta z\_l = c\left(K\_{ww} - 2K\_{wl} + K\_{ll}\right) = c\lVert\phi\_w - \phi\_l\rVert^2 \ge 0,$$

so the update always increases the margin, as a step on the loss must. The
preferred response's log-probability changes by the direct term minus the
normalization's average,

$$\delta\log\pi\_\theta(y\_w\mid x) = \delta z\_w - \sum\_v \pi\_v \delta z\_v = c\left[(K\_{ww} - K\_{wl}) - \sum\_v \pi\_v (K\_{vw} - K\_{vl})\right],$$

which can be negative: the change of the average logit can exceed the direct
change of $z\_w$. In the tabular case $K = I$, where the responses do not share
parameters, the same expression is $c(1 - \pi\_w + \pi\_l) > 0$; displacement therefore needs shared
parameters, and a kernel that is not the identity.

The smallest case makes the two signs visible. Let $\phi\_w = (1, 0)$, $\phi\_l = (0.99, 0.141)$, a third response
have $\phi\_v = (3, 0)$, and let $\pi = (0.05, 0.05, 0.90)$. The formula gives $\delta\log\pi\_\theta(y\_w\mid x)/c = -0.0170$ while the margin moves by $+0.01998c$:
the margin grows and the chosen response becomes less likely. The notebook
checks a real gradient step at $\eta = 10^{-4}$ against the formula to relative $10^{-3}$, and
measures the centred hidden-embedding similarity of the pair (`d2l.ches`), which the
displacement paper uses as its predictor: pairs whose response embeddings are
close after centring displace more. If the exact definition cannot be matched,
the fallback is the cosine of mean response embeddings, labelled as such; if
no displacement appears at LoRA scale, the notebook reports the null, and the
derivation still demonstrates the mechanism.

### The Family of Direct-Alignment Losses <a id="dpo-family" name="dpo-family"></a>

The relatives each change one assumption, and the table below is organized by
that assumption rather than by chronology. Define $\bar\ell\_\theta(y) = \frac{1}{\lvert y\rvert}\log\pi\_\theta(y\mid x)$ (mean per token), $r\_\theta(x, y) = \beta h\_\theta(y)$,
and $s\_\theta(y) = \log\pi\_\theta(y\mid x) - \log(1 - \pi\_\theta(y\mid x))$, the log-odds of the response; z₀ is a batch estimate of the KL
between policy and reference, τ, γ and λ are fixed hyperparameters, and
in KTO's row $r\_w$ and $r\_l$ are the implicit rewards of a desirable and an
undesirable example.

| method | data | reference | loss | per-pair weight | assumption changed | known failure |
|---|---|---|---|---|---|---|
| DPO | paired | $\pi\_{\text{ref}}$ | $-\log\sigma(r\_w - r\_l)$ | $1$ | Bradley-Terry on the implicit reward | displacement; fixed pairs |
| IPO | paired | $\pi\_{\text{ref}}$ | $\left(h\_w - h\_l - \frac{1}{2\tau}\right)^2$ | $1$ | bounded preference probability; target margin $1/(2\tau)$ | target fixed by τ |
| KTO | unpaired, desirable or undesirable | $\pi\_{\text{ref}}$ | $\lambda\_D(1-\sigma(r\_w - z\_0))$ and $\lambda\_U(1-\sigma(z\_0 - r\_l))$ | $\lambda\_D$, $\lambda\_U$ | unpaired feedback; batch estimate z₀ of the KL | noisy batch term; one-sided labels |
| SimPO | paired | none | $-\log\sigma\left(\beta(\bar\ell\_w - \bar\ell\_l) - \gamma\right)$ | $1$ | no reference; length-normalized mean; target margin γ | length drift through normalization |
| ORPO | paired | none | $L\_{\text{SFT}} + \lambda\left(-\log\sigma(s\_w - s\_l)\right)$ | $1$ | odds-ratio term added to SFT, no reference | SFT and preference terms compete |
| online DPO | paired, sampled from the current policy and labelled by a reward model or judge | $\pi\_{\text{ref}}$ | DPO | $1$ | data source is on-policy | labeller cost and errors; coverage |

TRL is the reference implementation: `DPOTrainer` with `DPOConfig(loss_type="sigmoid", precompute_ref_log_probs=True)`, and the relatives `ipo`, `CPOTrainer(loss_type="simpo")`,
`KTOTrainer` and `ORPOTrainer` on recorded batches; they agree to `rtol=1e-4` after accounting for the
libraries' normalization choices (IPO's length averaging, KTO's batch
statistic). Unit tests at policy equal to reference give $1/(4\tau^2)$ for IPO, $-\log\sigma(-\gamma)$ for
SimPO with zero mean log-probabilities, and $\log 2$ for ORPO's odds term; SimPO
with unit lengths, zero reference log-probabilities and $\gamma = 0$ equals DPO. The
run chooses β on the 100-prompt development slice and never on the 300
evaluation prompts, and prints the judge's position consistency.

### DPO from the KL Optimum: The Derivation End to End <a id="dpo-derivation" name="dpo-derivation"></a>

The DPO loss is the KL-regularized preference objective with the reward
eliminated. Start from the objective of [Section 25.2](#sec_lm_rlhf_ppo), now with the reward given as a
preference model rather than a scalar head, and let the policy class contain
the optimum. For one prompt,

$$\max\_\pi\ \mathbb{E}\_{y\sim\pi(\cdot\mid x)}\left[r(x, y)\right] - \beta D\_{\text{KL}}\left(\pi(\cdot\mid x) \Vert \pi\_{\text{ref}}(\cdot\mid x)\right)
= \max\_\pi\ \mathbb{E}\_{y\sim\pi(\cdot\mid x)}\left[\log
\frac{\pi\_{\text{ref}}(y\mid x)}{\pi(y\mid x)} + \frac{r(x, y)}{\beta}\right]
+ \text{const},$$

where the constant does not depend on $\pi$. The expression inside the
expectation is $-\log \pi(y\mid x) + \log \pi\_{\text{ref}}(y\mid x) + r(x, y)/\beta$, so maximizing its expectation is minimizing a
cross-entropy against the unnormalized distribution $\pi\_{\text{ref}} \exp(r/\beta)$. The minimizer is the
softmax of the log-weights,

$$\pi^\ast(y\mid x) = \frac{1}{Z(x)} \pi\_{\text{ref}}(y\mid x) \exp\left(\frac{r(x, y)}{\beta}\right), \qquad Z(x) = \sum\_y \pi\_{\text{ref}}(y\mid x) \exp\left(\frac{r(x, y)}{\beta}\right),$$

and the minimum is $\log Z(x)$ up to a sign, the partition function the objective was
waiting for. Solving the first equation for the reward gives the
reparameterization that DPO uses:

$$r(x, y) = \beta \log \frac{\pi^\ast(y\mid x)}{\pi\_{\text{ref}}(y\mid x)} + \beta \log Z(x).$$

The reward of any response is therefore its log-ratio against the reference,
scaled by β, plus a term that depends on the prompt only. Substituting into
the Bradley-Terry model for a pair gives

$$\Pr(y\_w \succ y\_l \mid x) = \sigma\left(\beta \log\frac{\pi^\ast(y\_w\mid x)}{\pi\_{\text{ref}}(y\_w\mid x)} - \beta \log\frac{\pi^\ast(y\_l\mid x)}{\pi\_{\text{ref}}(y\_l\mid x)}\right),$$

because the two copies of $\beta \log Z(x)$ cancel in the difference. The DPO objective is
the negative log-likelihood of this model over the preference pairs, with the
unknown optimum's place filled by the policy being trained. Nothing has been
approximated: the equivalence is exact whenever the policy class contains the
tilted optimum, the Bradley-Terry model is the true preference model and the
reference has support everywhere the policy has it.

The derivation also shows what the method gives up. It replaces the explicit
reward with a policy, so the partition function $Z(x)$ never needs to be computed
for the loss, but it also never needs to be computed for the reward, which
cannot be recovered from a DPO policy without it: $r(x, y)$ is the log-ratio plus
$\beta \log Z(x)$ and only the difference is identified. The policy is a sequence model and
the log-ratio is a sum over supervised tokens, so the loss is a function of a
difference of sums and the per-token credit assignment discussed in the next
subsection follows. The optimum is the tilted policy of the KL-regularized
problem only if the policy family can represent it; with a restricted family,
such as low-rank factors on a frozen base, the DPO optimum is the policy
closest to the optimum in the loss and not the tilted distribution itself. The
preference model's own assumptions are those of [Bradley-Terry, the Logistic Loss and What It Assumes](#rm-bt), and the reference's
support and the β's value are the two choices a run makes.

The exact derivation helps separate DPO from PPO without treating them as
alternatives to argue about. Both solve the same KL-regularized preference
objective at their optimum; PPO approaches it with samples and a learned
reward, DPO substitutes the optimum's first-order condition into the loss. PPO
needs a reward model that could be wrong and samples from the policy; DPO
needs no reward model and no sampling but needs a set of pairs covering the
policy's outputs, and it is the coverage assumption the next subsection
examines. When the pairs are from the reference and the policy stays near it,
the two optima coincide; when the policy moves past the pairs' coverage, DPO's
objective is the one-seed loss on its fixed data while PPO's is on fresh
samples.

### DPO as Offline Learning: Coverage, Shift and Iteration <a id="dpo-offline" name="dpo-offline"></a>

DPO is an offline method: its data are fixed pairs, its objective is a
supervised loss on them, and the policy distribution that the loss implies is
a transformation of the reference. Two coverage questions follow. First, the
pairs cover some responses to some prompts and nothing else; a response $y$
that never appears in any pair receives no direct term in the loss (its
log-probability enters the partition function of the softmax when the loss is
normalized, which pushes all unpaired responses down slightly, but the loss
does not say which unpaired response should be preferred). The policy could
move probability mass to responses outside the union of the pair data, and no
pair penalizes that directly. Second, the pairs were written by some other
model; if their responses come from a stronger model than the reference, the
objective anchors the policy to the reference while the preferences describe
the stronger model, and the implicit reward inherits that mismatch. The
"off-policy gap" is the name the chapter uses for that mismatch, and it is not
solved by more pairs from the same generator.

The gradient on a rejected response illustrates the coverage gap. For a pair,
the loss gradient pulls $\log\pi\_\theta(y\_l\mid x)$ down and $\log\pi\_\theta(y\_w\mid x)$ up, with the same scalar $\beta\sigma(-\Delta)$ on every
token of both. No term pulls down the other wrong responses the policy could
make, and because the softmax normalizer over the vocabulary appears when a
token's log-probability is differentiated, the downward push on the tokens of
$y\_l$ reallocates mass to the tokens that remain, which may be other wrong
tokens that were never labelled. This is the mechanism behind the
model-collapse observations of DPO: the expected likelihood of both responses
can fall while the margin rises, and over many pairs the policy can drift to a
narrow set of responses that the pairs reward and an unconstrained tail that
the pairs do not mention.

Three remedies change the data rather than the loss. **Iterative DPO** samples
fresh responses from the current policy, pairs them (often with a reward model
or a judge as the labeller), keeps the pairs and repeats; the policy is then
the generator of its own training pairs, and the coverage gap shrinks each
round. **Online DPO** does the same within a round: sample K responses per
prompt from the policy just trained, label them with a judge or the reward
model of [Section 25.1](#sec_lm_reward_models), form pairs between the best and the rest, and take DPO steps on
the fresh pairs. **Rejection-sampling fine-tuning**, a relative that is not
DPO, keeps the single best of K samples per prompt and runs SFT on them; it
uses the reward only to select, not to weight, and is the simplest way to
cover the policy's own distribution. Each remedy pays the sampling cost that
DPO was meant to avoid and buys back part of what the fixed pairs lost.

A pair's label is not a preference between all responses; it is a comparison
of two. Methods that use only the pair's sign and not the quality gap treat a
near-tie and a clear win alike, so the pairs near the decision boundary carry
the most gradient and the data coverage near that boundary matters most. IPO's
fixed target margin is an attempt to stop the margin from growing without
bound on pairs that are already right; DPO's margin keeps growing as long as a
pair receives gradient, which can turn a noisy label into an unbounded loss.
The overoptimization section shows the same unboundedness through the implicit
reward; the robust variants set targets, losses that saturate, or iterate the
data.

A practical distinction is between DPO as the final step and DPO as a step in
a loop. In the first, the notebook trains one epoch of pairs from the public
set and evaluates the win rate; in the second, the loop of [Section 25.3](#sec_lm_dpo)'s notebook runs
three online rounds and the comparison with the offline arm is the subject.
The difference is not in the loss (both use the same DPO loss) but in the
distributions of the responses and of the pairs. The notebook's claim that the
online arm beats the offline arm is a claim about the coverage of the pairs,
not about the loss function, and the same claim is measured by the improvement
of the round three policy over the round one policy on the same judge.

Finally, the objective's offline nature makes the evaluation different from
PPO's. PPO has a per-step reward that the policy directly optimizes, so its
own metric is a proxy the policy can exploit; DPO's loss is on fixed pairs,
and the policy's improvement is measured by an external judge on fresh
prompts. The notebook's win rate is judged by the part's Qwen3.8-27B judge in
both orders with the tie rule of [Section 25.1](#sec_lm_reward_models), and both the judged and the
length-controlled win rates are reported because the implicit reward contains
the reference's length behaviour. An improvement in the judged win rate with
no change in length-controlled win rate is a length effect; the notebook's two
numbers together tell the difference.

### The Direct-Alignment Variants in Detail <a id="dpo-variants" name="dpo-variants"></a>

The variants of the direct-alignment family change one term of the DPO
objective at a time. With $h\_\theta(y) = \log\pi\_\theta(y\mid x) - \log\pi\_{\text{ref}}(y\mid x)$ the sequence log-ratio, the DPO loss is $-\log\sigma(\beta(h\_w - h\_l))$.
Each relative replaces one of the four ideas inside the parenthesis: the link
($\sigma$), the margin target, the reference, or the use of pairs at all.

**IPO** (Azar et al., 2023) replaces the logistic link by a squared loss on
the preference probability. With $\Psi$ the identity map, the population loss is
the squared error between the model's preference and the observed one, and its
minimizer on pairs has a fixed margin: the loss in the chapter's table is

$$\mathcal{L}\_{\text{IPO}} = \left(h\_w - h\_l - \frac{1}{2\tau}\right)^2,$$

which has its minimum at $h\_w - h\_l = 1/(2\tau)$ and equals $1/(4\tau^2)$ at a policy equal to its
reference. The difference from DPO is visible in the gradient: DPO's weight
$\beta\sigma(-\Delta)$ vanishes as the margin grows and never sets a target, so a pair that is
already well ordered pushes less and less and a noisy pair's margin can grow
indefinitely; IPO's gradient is linear in the deviation from the target and
turns negative once the margin exceeds $1/(2\tau)$, pulling back. The target is fixed
by τ and is not learned; a τ too small makes the policy fit noise, and a
τ too large makes it ignore strong preferences.

**KTO** (Ethayarajh et al., 2024) removes the pair. Feedback arrives as
individual responses labelled desirable or undesirable, and the loss borrows
the reference point z₀ from prospect theory: a desirable response is compared
with the batch's estimated KL z₀ and an undesirable response with the same
point in the other direction,

$$\mathcal{L}\_{\text{KTO}} = \lambda\_D \left(1 - \sigma(r\_w - z\_0)\right) + \lambda\_U \left(1 - \sigma(z\_0 - r\_l)\right),$$

with $\lambda\_D$ and $\lambda\_U$ balancing the two kinds of data and z₀ a batch estimate of
the KL between policy and reference. The estimate z₀ is a random variable, so
the loss is not a sum of fixed per-response terms and the batch composition
changes the gradient; KTO's notebook arm fixes the batch composition and
reports the variability. KTO's attraction is that unpaired thumbs-up and
thumbs-down data are the most common form of feedback; its cost is the
batch-level statistic and the choices of the λ's, which fieldwork has to set.

**SimPO** (Meng et al., 2024) removes the reference and normalizes the
log-probability by length: with $\bar\ell\_\theta(y) = \frac{1}{\lvert y\rvert}\log\pi\_\theta(y\mid x)$,

$$\mathcal{L}\_{\text{SimPO}} = -\log\sigma\left(\beta(\bar\ell\_\theta(y\_w) - \bar\ell\_\theta(y\_l)) - \gamma\right),$$

with γ a target margin. The reference-free loss is cheaper (no reference
forward) and the length-normalized mean makes the implicit reward a per-token
one. The length normalization is also its failure: the preference for a
response with the same content but fewer tokens is not distinguished from the
preference for a better answer, and SimPO can drift to shorter responses
unless the target margin γ or a length control is tuned. With unit lengths,
zero reference log-probabilities and $\gamma = 0$, SimPO reduces to DPO.

**ORPO** (Hong et al., 2024) folds the preference term into SFT without a
reference. The training loss adds to the ordinary supervised loss an
odds-ratio term, $L\_{\text{ORPO}} = L\_{\text{SFT}} + \lambda\left(-\log\sigma(s\_w - s\_l)\right)$, where $s\_\theta(y)$ is the log-odds of the response's
(length-normalized) probability under the policy. The odds-ratio term is a
preference loss computed on the policy's own probabilities, so the SFT term
keeps the policy near the instruction data and the preference term orders the
pair; the two compete, and the ratio λ sets how much the preference term can
move the model away from the SFT distribution. The no-reference design makes
ORPO fast on a fresh policy; its risk is that the SFT term is on the same
pairs, so an overfit pair still pulls toward its preferred response.

The comparison is not a horse race on one dataset. Each variant solves a
different optimization problem and has a different optimum. The kernel $K(e\_w - e\_l)$ of
the displacement analysis is common to the squared-loss and logistic versions;
the reference-free methods do not have the feature displacement relative to a
reference because there is no reference, but their length effects differ. The
notebook runs them on the same pairs with their published objectives and the
same judge, and its unit tests are the identities above, not a universal
ordering. The table of [The Family of Direct-Alignment Losses](#dpo-family) is the reference for which assumption each changes.

### Reference Anchors, Margins and the Blind Spots of Direct Alignment <a id="dpo-regularization" name="dpo-regularization"></a>

The reference is the most consequential choice in a direct-alignment run,
because the implicit reward is a log-ratio and the reference fixes its zero.
The three references in the chapter's table (SFT, base, uniform) make the
effect visible. With the SFT checkpoint, $h\_\theta = \log\pi\_\theta - \log\pi\_{\text{SFT}}$; as training moves the policy,
$h\_\theta$ grows for the preferred responses and the implicit reward of the preferred
response is $\beta h\_\theta$. With the base model, the log-ratio includes the difference
between the SFT policy and the pretrained policy, which is a large
instruction-following shift; the reward's zero is the pretraining
distribution, not the instruction-tuned one, and the optimizer spends gradient
on differences that SFT already introduced. With a uniform reference, $\log\pi\_{\text{ref}} = -\log V$ per
token, so the implicit reward is $\beta(\log\pi\_\theta(y) + \lvert y\rvert\log V)$: the length enters through the anchor,
and the loss becomes a length-weighted preference objective.

A new reference is not just a reparameterization of the old one. The optimum
$\pi^\ast \propto \pi\_{\text{ref}}\exp(r^\ast/\beta)$ changes its spacing with the reference: with a reference that assigns more
mass to a response, the same reward moves the optimum further toward it. The
notebook's reference ablation fixes the pairs, the β, and the seeds and
changes only the reference; the difference in win rate and in the chosen and
rejected log-probability trajectories is the effect. The reference's
log-probabilities must be computed in evaluation mode with the adapters
disabled and cached once; a reference re-evaluated after the policy moves, or
with dropout on, is not the reference and turns the loss into a function of a
moving target.

The reference's effect on length is a blind spot that can be fixed by length
normalization. DPO's implicit reward is a sequence sum over tokens, and a
longer response accumulates a larger $\lvert h\_\theta\rvert$; the anchor with a uniform reference
makes the length term explicit, while with the SFT reference the term is
implicit in the reference's own length behaviour. Length-normalized DPO
divides $h$ by $\lvert y\rvert$ in the loss, which changes the scaling of the implicit
reward; SimPO is the reference-free length-normalized case. Neither removes
the preference for length in the data; both change how the loss prices it. The
notebook reports the length of the chosen and rejected responses and the mean
response length during training beside the win rate, and the length-controlled
win rate is the referee that separates content from length.

The logistic loss and the margins have two further blind spots. Label noise: a
pair whose label is wrong pushes the policy toward the wrong response with a
force that grows as its margin becomes negative, and DPO's logistic loss has
no finite optimum on a mislabelled pair; the robust versions (IPO's target, a
capped loss, a label-noise-aware likelihood) bound the damage. Plausibility
away from the pairs: DPO's gradient depends only on the tokens of the two
responses, so it cannot penalize a response outside the pair data that the
policy raises in the distributional shift the gradient causes. DPO with an
added NLL term on the preferred response, $L = L\_{\text{DPO}} + \lambda L\_{\text{SFT}}(y\_w)$, is the natural repair: the SFT
term counters the likelihood displacement and keeps the chosen response's
probability from falling, and the notebook's exercise is the comparison. The
SFT term is a regularizer with its own weight, and it changes the optimum: the
method is no longer the exact DPO optimum but the KL-regularized objective
with an extra preference for the SFT data.

The theory of DPO is a theory about the logistic link and its assumptions, not
a guarantee of behaviour. The logistic model is like a squared-error model
when Δ is small and linear when it is large; the gradient's vanishing at
large margins means the loss fits the pairs that are near the boundary, which
is right for a classifier and can be a problem for a preference dataset whose
near-boundary labels are the noisy ones. The chapter's evaluation, which
reports the judged win rate against the SFT model under the both-order rule
and the length-controlled win rate, is the empirical check that the policy has
moved in the direction the pairs intended; the loss falling is not enough
evidence on its own.

### Running DPO: Data Format, Hyperparameters and Diagnosis <a id="dpo-practice" name="dpo-practice"></a>

A DPO run is a supervised job on pairs, and most of its failures are data or
tokenization failures before they are optimisation failures. Each pair is
stored as a prompt, a chosen response and a rejected response, rendered with
the part's chat template, tokenized as the prompt prefix plus the response,
and masked so that the sequence log-ratio sums only the supervised tokens of
the response. The two responses must be rendered with the same template as the
inference prompt; a template mismatch makes the sequence log-ratio the wrong
quantity. Responses that exceed the cap are truncated, and a pair whose chosen
response is truncated while the rejected is not is dropped. Identical
responses, empty responses, reversed pairs and pairs whose labels came from a
different prompt are removed by the same audit as in [Training a Reward Model: Pairs, Epochs and the Optimizer](#rm-training).

The learning rate is small. DPO's gradient is a difference of log-probability
gradients with a weight $\beta\sigma(-\Delta)$ and the sum over tokens makes the parameter step
scale with the number of tokens; the notebook's sweep is $\\{5 \cdot 10^{-7}, 10^{-6}\\}$ for full
fine-tuning and larger values for LoRA, and it selects on a development slice
of prompts, never on the evaluation prompts. The range is one to two orders of
magnitude below the SFT learning rate; a run at the SFT rate often collapses
the chosen probability. One epoch over the pairs is the default; two epochs
are tried only if the validation win rate is still rising. β is selected on
the development slice from $\\{0.05, 0.1, 0.3\\}$: small β lets the implicit reward move further
from the reference, large β keeps the policy close to the SFT checkpoint.

The reference's log-probabilities are cached once, before training, under `d2l.lora_disabled`,
in evaluation mode. The same adapter-disabled path is used at every step, and
the log-probabilities are recomputed if the reference ever changes. The
reference table of the chapter lists the three reference choices; the default
is the SFT checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft). On the T1 LoRA run the reference is the actor's
base weights with the adapters disabled, so no memory is spent on a second
model; on the T2 full fine-tuning run the reference is a frozen copy of the
SFT checkpoint and the ledger adds 1.2 GB for the 0.6B model. The trainable
state is the actor's 9.5 GB at 16 bytes per parameter; the total is the 21.4
GB ledger of [Section 25.2](#sec_lm_rlhf_ppo) minus the critic and the reward head.

What is logged at every step is what a diagnosis needs: the mean chosen and
rejected log-probabilities, the margin, the loss, the implicit reward's mean,
the fraction of pairs with a positive margin, the mean length of both
responses and the validation win rate. The chapter's first cell plots the two
log-probabilities falling while the margin grows; the logged curves are the
general case of that phenomenon. A run that shows the chosen log-probability
falling much faster than the rejected one, or the margin growing while the
development win rate is flat, is overfitting the pairs or hitting the
displacement; a run whose margin is near zero after the first epoch is
underfitting and needs a larger learning rate or more epochs. A run whose
rejected log-probability rises is a sign the pairing or the tokenization is
wrong.

The evaluation of an arm uses a judge different from the labeller of the
pairs. The part's Qwen3.8-27B judge compares the fine-tuned model's answer
with the SFT checkpoint's answer to fresh prompts, in both orders; a win needs
the same verdict in both orders and a disagreement counts one half. The
reported pair is the judged win rate and the length-controlled win rate, with
a paired interval over prompts. The ablations the notebook runs are the
reference (SFT, base, uniform), the β sweep, the online rounds against offline
arm A, and the SimPO variant as an exercise; every arm uses the same prompts,
the same judge and the same tie rule. A comparison across arms at different β,
different lengths or different evaluation prompts is not a comparison, and the
notebook's table prints those fields.

The notebook's claim rule makes the pass/fail explicit. The judged win rate
over the SFT checkpoint must exceed 0.5 with its paired interval excluding
0.5; the two log-probabilities must fall while the margin grows; the online
arm beats the offline arm only if the interval of the difference excludes zero
and the sign agrees in two of three seeds. Anything else is reported as "no
difference detected". The exercise of the online arm with fresh prompts but
fixed-policy samples isolates whether the gain comes from new prompts or from
on-policy responses; the two effects are conflated in the main online arm and
the exercise splits them.

### Token-Level Gradients and the Sequence Log-Ratio <a id="dpo-tokens" name="dpo-tokens"></a>

The sequence log-ratio is a sum, $h\_\theta(y) = \sum\_{t=1}^{\lvert y\rvert} \left(\log\pi\_\theta(y\_t\mid s\_t) - \log\pi\_{\text{ref}}(y\_t\mid s\_t)\right)$, and the pair weight $\beta\sigma(-\Delta)$ multiplies every term of the sum with the same scalar. Two consequences follow that the sequence-level notation hides. The first is that the gradient of a token is proportional to how much the token's log-probability can move, which for a token under the policy is the direction from the reference: the implicit reward of a response is the policy's excess log-probability over the reference, summed over tokens, so the pair pushes the policy toward the tokens where it already diverges from the reference and away from the tokens of the rejected response where it also diverges. A token that appears in both responses -- the shared prompt context, the common opening phrase -- receives two opposite pushes of the same magnitude from the two sides of the difference and largely cancels, while the tokens that differ between the responses receive the net push. There is no term that attributes the difference to the token that caused the rejection; the whole response is rewarded or penalized as a unit.

The second consequence is that the margin scales with response length. Suppose the chosen and rejected responses have per-token mean log-ratio differences $\bar\delta\_w$ and $\bar\delta\_l$ against the reference, and lengths $L\_w$ and $L\_l$. The margin is $\Delta = \beta(L\_w \bar\delta\_w - L\_l \bar\delta\_l)$; a pair of two short responses and a pair of two long responses with the same per-token quality gap produce very different margins, and the logistic weight $\sigma(-\Delta)$ saturates faster for the long pair. The pair therefore teaches less once its length is large, and a pair of a long chosen and a short rejected response has its margin dominated by the length difference unless the per-token differences compensate. A worked example makes the scale: with per-token differences $+0.01$ on the chosen and $-0.01$ on the rejected, lengths 100 and 100 give $\Delta = 2\beta$ -- already $0.2$ at $\beta = 0.1$, a weight $\sigma(-0.2) = 0.45$ -- while lengths 400 and 400 give $\Delta = 8\beta = 0.8$ and a weight $0.31$; the long pair's weight is two thirds of the short pair's before any quality difference. This is the mechanism behind the length drift and the reason the length-normalized variants and the length-controlled win rate exist: dividing $h$ by $L$ in the loss, as SimPO does, makes the margin a per-token quantity and removes the explicit length scaling, while leaving the data's own length correlations untouched. The book keeps DPO's sum for the main arm so that the derivations match the reference implementations, reports the mean per-token log-ratios beside the sequence margins in the diagnostic logs, and treats normalization as an ablation rather than a default.

A token-level variant can in principle assign different weights to tokens within a response -- for example, weighting by the token's advantage or by its contribution to the preference -- but the pair's label is a sequence-level event and contains no information about which token was responsible; any such weighting is a prior about where the mistake lives, not a measurement. The practical token-level choices are therefore about normalization and masking: summing only supervised response tokens, excluding the prompt and padding exactly, applying the same mask to the policy and reference sums, and handling the end-of-turn token as a supervised token (the policy that emits it is making a choice about ending). A tokenization mismatch between the two responses' rendering, or a mask that includes prompt tokens in one response and not the other, changes the difference by a term that does not depend on the policy and silently shifts the margin; the notebook's masking test compares the summed log-ratio with a by-hand computation on a pair whose tokens are known.

### DPO as a Policy Gradient and the Comparison with PPO <a id="dpo-rl-view" name="dpo-rl-view"></a>

The DPO gradient has the form of a policy gradient with the implicit reward as its score function. Differentiating the loss gives $\nabla\_\theta \mathcal{L}\_{\text{DPO}} = -\beta\sigma(-\Delta)\left(\nabla\_\theta\log\pi\_\theta(y\_w) - \nabla\_\theta\log\pi\_\theta(y\_l)\right)$; the two terms are the score functions of the chosen and rejected responses, weighted by the same pair-level coefficient. An on-policy policy gradient of the KL-regularized objective with the implicit reward $r = \beta\log(\pi/\pi\_{\text{ref}})$ on the pair's responses would weight the chosen response by something like $\sigma(-\Delta)$ and the rejected by $-\sigma(-\Delta)$; the DPO loss is the offline differencing of those score functions, which is why it needs no sampling distribution and why its weight is the probability that the Bradley-Terry model under the current implicit reward would misorder the pair. The pair's gradient is exactly zero when the model is certain ($\Delta \to \infty$) and largest at $\Delta = 0$, where the pair is maximally informative; a policy-gradient method with a fixed reward would keep pushing a well-ordered pair, while DPO's weight vanishes as the pair is learned.

The comparison with PPO is therefore a comparison of where the samples and the reward come from. PPO samples responses from the policy, scores them with an explicit reward model, and takes a clipped policy-gradient step; its reward can be wrong, its samples are on-policy, and its baseline is a critic. DPO takes pairs from a fixed dataset, uses the reference as the anchor, and takes a supervised step on the pair likelihood; its implicit reward cannot be separated from the policy, its samples are off-policy by construction, and its baseline is the reference's log-probability. The two solve the same KL-regularized preference objective at the optimum when the pairs cover the policy's support and the reward model matches the preferences; away from that, DPO's failure is coverage and displacement while PPO's is reward hacking and variance. The variants of the family interpolate: online DPO samples from the policy and labels with a reward model, recovering PPO's on-policy data at the cost of PPO's reward dependency; IPO, KTO, SimPO and ORPO change the loss's link, data form or anchor. The table below places them on the data and reward axes.

| method | samples from | reward source | loss on | main failure |
|---|---|---|---|---|
| PPO | current policy | explicit reward model | sampled responses | reward hacking, variance |
| offline DPO | fixed pairs | implicit (reference) | fixed pairs | coverage, displacement |
| online DPO | current policy | judge or reward model | fresh pairs | labeller cost and bias |
| IPO / SimPO / ORPO | fixed pairs | implicit or none | fixed pairs | target / length / SFT competition |
| KTO | unpaired examples | implicit with batch KL | individual responses | batch statistic noise |

A subtle point of the comparison is the shape of the credit assignment. PPO's per-token advantages distribute the terminal reward over the tokens of a response through the GAE recursion, so a token that lowered the probability of a good continuation receives a smaller advantage; DPO's sequence-level difference distributes the pair's weight uniformly over the tokens of both responses. On a pair where the rejection was caused by one wrong span, PPO's advantage is more concentrated on the span and DPO's is spread over the whole response; on a pair whose chosen response is good only in its conclusion, DPO pushes the common opening as well. Neither is uniformly better: the sequence difference is a much lower-variance estimator of the pair's direction, while the token-level advantage is a higher-variance but more targeted signal; the variants that weight tokens or use per-token KL trade between them. The book's claim that DPO is "the KL-regularized optimum read backwards" is a statement about the optimum, not about the estimator, and the estimator's bias-variance difference from PPO is what the comparison table's failure column summarizes.

### Implementing DPO: Log-Probabilities, Memory and Checks <a id="dpo-impl" name="dpo-impl"></a>

The implementation is a supervised job with two forward passes per pair and a cache, and the details that matter are numerical and structural. For each pair the tokenizer renders the prompt and the two responses with the chat template, concatenates the prompt prefix with each response, and records the supervised response mask from the template offsets; the policy's log-probabilities are the sum over the supervised tokens of the chosen token's log-softmax under the current weights, computed in fp32 even when the hidden states and the linear layer run in bf16, because the sequence log-ratio subtracts two such sums and a bf16 accumulation over hundreds of tokens loses precision that the margin then amplifies. The reference's log-probabilities are computed once, before training, with the reference weights (or with the adapters disabled in the LoRA configuration) in evaluation mode, and cached per pair; computing them again at every step doubles the forward cost for no change, and computing them with dropout on or with a moved policy makes the anchor move. The cache is indexed by the pair and the response, its entries are fp32, and the notebook asserts that a cached value equals a recomputed one within bf16 tolerance after a few steps, which catches a cache keyed by the wrong column or a reference loaded in training mode.

The memory ledger is the PPO ledger of [Section 8.2](#sec_lm_rlhf_ppo) with the critic and the reward model removed. At 0.6B full fine-tuning the trainable policy is 9.5 GB at 16 bytes per parameter and the frozen reference is 1.2 GB in bf16, 10.7 GB static before activations or logits; the reference can be freed after the cache is built if the policy is the only thing that needs it, bringing the steady state to the 9.5 GB policy, or kept if the run recomputes reference log-probabilities for new pairs. The LoRA configuration shares the base weights with the reference through `d2l.lora_disabled` and holds only the adapters' trainable state, so the static state stays under 4 GB and the reference forward costs the base's forward only when the cache is built. The compute arithmetic is like the reward model's: 20,000 pairs of two responses of, say, 300 supervised tokens each are 12 million tokens, and the policy's forward and backward plus the cached reference's forward cost on the order of $6 P D = 6 \times 6 \times 10^8 \times 1.2 \times 10^7 \approx 4.3 \times 10^{16}$ FLOPs, a few minutes on one modern GPU at a tenth of peak; the cache build is a forward over the same tokens at $2 P D$, a small fraction of the training cost.

A short list of implementation checks precedes any training. At a policy equal to the reference the loss is $\log 2$ and the derivative with respect to the chosen response's log-probability is $-\beta/2$; the notebook computes both. The sum is over supervised tokens only: a by-hand pair with a known prompt and responses gives the same log-ratio as the masked sum, and a prompt-masked log-ratio differs from the unmasked one by a constant that the pair difference cancels only if both responses share the prompt's mask, which a mismatched template breaks. The gradient of the loss with respect to the policy's logits agrees with autograd in float64 to $10^{-10}$; the reference log-probability cache matches a recomputation; the TRL `DPOTrainer` on the same batch matches the first-batch loss within bf16 tolerance; and the optimization's learning rate is selected on the 100-prompt development slice. The betas, the warm-up and the gradient clipping follow the SFT recipe with the small DPO learning rate; a gradient norm spike in the first step usually means the reference log-probabilities are stale or the mask included padding, and the notebook's order puts the equality checks before the optimizer so that such a run fails loudly rather than diverging quietly.

### Evaluating DPO Beyond the Win Rate <a id="dpo-eval-more" name="dpo-eval-more"></a>

The judged win rate over the SFT policy is the headline number, and the notebook pairs it with diagnostics that make a win interpretable. The implicit reward's accuracy on a held-out pair set asks whether the DPO policy orders pairs it was not trained on according to the reference labeller -- the same pairwise accuracy as a reward model's evaluation, computed from $\beta(h\_\theta(y\_w) - h\_\theta(y\_l))$ on unseen pairs -- and its margin distribution shows how confident the policy's implicit reward is; because the implicit reward is a log-ratio, its accuracy can rise while the policy's actual judgments shift, so the external judge's result remains the claim and the pair accuracy is the diagnostic. The KL between the trained policy and the reference on a sample of prompts, $\mathbb{E}[\log\pi\_\theta(y) - \log\pi\_{\text{ref}}(y)]$ under the policy or the reference, is the distance the policy has travelled and the quantity the objective prices; a run whose win rate rises with a KL far outside the range the development sweep of $\beta$ produced is exploiting the pairs or the reference's support, and the notebook reports the KL beside every win rate as the PPO section reports the sampled KL.

The length diagnostics are the third family. The mean chosen and rejected response log-probabilities per token, the mean lengths of the chosen and rejected responses in the training pairs, and the lengths of the model's own generations under the judge prompts are plotted together; a win rate that rises while the length-controlled win rate stays flat is the length effect that the implicit reward's sequence sum contains, and a length-controlled win rate that rises while the raw one stays flat would be the reverse. The notebook also reports the win rate against the SFT checkpoint and against the reference labeller's preferred response, because a policy can beat the SFT model's answers on the judge while agreeing less with the reference preferences it was trained on; the two comparisons answer different questions (general improvement versus faithfulness to the pairs). Finally, a same-prompt, different-seed comparison of the policy's samples measures the policy's diversity or collapse: a policy that has collapsed onto a narrow set of responses may win pairs against the SFT model yet fail on prompts whose answer requires another form, and the notebook's held-out prompt categories and the distinct-answer count under sampling are the check. The claim rule of the practice subsection applies to every one of these numbers: a paired interval over prompts must exclude the null before a difference is reported, and the judge's position consistency is printed beside the win rate.

### What the Notebook Measures <a id="dpo-notebook" name="dpo-notebook"></a>

The notebook asks how the chosen and rejected log-probabilities move under
DPO, and whether pairs drawn from the policy itself change the judged win
rate. It trains on the SFT checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft) with the tokenized pairs of [Section 25.1](#sec_lm_reward_models).

At T2 the run is full fine-tuning on 20,000 length-filtered pairs for one
epoch, with $\beta \in \\{0.05, 0.1, 0.3\\}$ and a learning rate chosen from $\\{5 \cdot 10^{-7}, 10^{-6}\\}$ on a 100-prompt
development slice; the T1 reduction is LoRA rank 16 on 4,000 pairs. Reference
log-probabilities are cached once under `d2l.lora_disabled`. The one comparison is arm A,
offline pairs from the dataset, against arm C, three online rounds of 256 new
prompts with two samples each from the current policy, labelled by the head of
[Section 25.1](#sec_lm_reward_models); the labeller is never the judge.

The checks are exact before training. At a policy equal to its reference the
loss is $\log 2$ and the derivative with respect to $\log\pi\_\theta(y\_w\mid x)$ is $-\beta/2$. Cached reference
log-probabilities equal recomputed ones after 20 steps within bf16 tolerance,
and TRL's `DPOTrainer` on the same 4,000 pairs matches the first-batch loss within bf16
tolerance. The displacement formula is checked against a real gradient step at
$\eta = 10^{-4}$ to relative $10^{-3}$.

The claims that survive the noise are three: the judged win rate over the SFT
checkpoint exceeds $0.5$ with its paired interval; both mean log-probabilities
fall while the margin grows, reported with seeds; and the online arm beats the
offline arm only if the interval of the difference excludes zero and the sign
agrees in at least two of three seeds, otherwise the notebook reports "no
difference detected". Wins are judged by `d2l.judge_pairwise` in both orders: a win requires
the same verdict in both orders, and a disagreement counts as one half. The
judge's position consistency is printed with the win rate. The reused pieces
are `d2l.token_logprobs`, `d2l.paired_bootstrap`, `d2l.cache_ref_logps`, `d2l.ches`, and the committed artifacts `lm-pairs-uf-tok` and `lm-dpo-qwen3-0p6b`.

<!-- Figure slot: fig_lm_dpo_logps: mean chosen and rejected log-probability per token and their margin against steps, with the judged win rate on the right axis. -->
<!-- Figure slot: fig_lm_po_family: the relatives placed on two axes, data source and modelling assumption. -->

### Summary <a id="summary-3" name="summary-3"></a>

- DPO substitutes the implicit reward $\beta h\_\theta(y)$ into Bradley-Terry and minimizes
  $-\log\sigma(\beta h\_\theta(y\_w) - \beta h\_\theta(y\_l))$; the prompt term $Z(x)$ cancels, the sequence log-ratio is a sum over
  supervised tokens, and no sampling or reward model is needed.
- Its gradient is $-\beta\sigma(-\Delta)(\nabla\log\pi\_\theta(y\_w\mid x) - \nabla\log\pi\_\theta(y\_l\mid x))$: one scalar weight per pair, the same on every token of
  both responses, with no credit assignment inside a response; at a policy
  equal to its reference the loss is $\log 2$ and the derivative with respect to
  the chosen log-probability is $-\beta/2$.
- The implicit reward is a log-ratio, so the reference decides the reward and
  the optimum: the SFT checkpoint, the base model and a uniform vocabulary
  reference train different policies; fixed pairs are offline data and inherit
  the coverage and pessimism questions of [Section 15.7](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_offline).
- Likelihood displacement: shared parameters let both response
  log-probabilities fall while the margin grows. One step moves logits by $\delta z = cK(e\_w - e\_l)$
  with $c = \eta\beta\sigma(-\Delta)$; the margin changes by $c(K\_{ww} - 2K\_{wl} + K\_{ll}) \ge 0$, while $\delta\log\pi\_\theta(y\_w\mid x)$ can be negative, and in the
  tabular case $K = I$ it is $c(1 - \pi\_w + \pi\_l) > 0$. The centred hidden-embedding similarity (`d2l.ches`)
  predicts displacement.
- The family changes one assumption each: IPO uses a squared target margin
  $1/(2\tau)$; KTO uses unpaired feedback with a batch KL estimate z₀; SimPO is
  reference-free with length-normalized mean log-probability and target margin
  γ; ORPO adds an odds-ratio term to SFT; online DPO labels samples from the
  current policy. TRL's trainers are the oracles, with the stated unit-test
  values.
- The notebook fine-tunes the SFT checkpoint on 20,000 length-filtered pairs
  at T2 (LoRA rank 16 on 4,000 at T1), checks the loss and gradient, cached
  reference log-probabilities, TRL's first batch and the displacement formula,
  and compares offline arm A with online arm C under a paired interval and the
  both-order judging tie rule.

- DPO follows from the KL-regularized optimum $\pi^\ast \propto \pi\_{\text{ref}} \exp(r/\beta)$: solving for $r = \beta\log(\pi^\ast/\pi\_{\text{ref}}) + \beta\log Z(x)$ and
  substituting into Bradley-Terry cancels the prompt-only $Z(x)$, giving $-\log\sigma(\beta(h\_w - h\_l))$; the
  equivalence is exact when the policy class contains the tilted optimum, and
  the reward itself is only identified up to the per-prompt shift.
- DPO is offline: pairs cover only their responses, the gradient pulls the
  rejected response down and reallocates mass to unlabelled tokens, and the
  pairs' generator may differ from the reference (the off-policy gap);
  iterative DPO, online DPO and rejection-sampling SFT restore coverage at the
  cost of sampling.
- The variants change one term each: IPO's squared loss targets margin $1/(2\tau)$ and
  stops unbounded growth; KTO drops pairs for desirable/undesirable feedback
  with a batch KL estimate z₀; SimPO drops the reference and
  length-normalizes with margin γ; ORPO adds an odds-ratio term to SFT; each
  has its own optimum and failure.
- The reference sets the reward's zero — SFT includes the instruction-tuning
  shift, base includes the pretraining shift, uniform reference makes length
  explicit — and reference log-probabilities are cached once in eval mode with
  adapters disabled; length normalization, an added NLL term on $y\_w$ and robust
  losses address the blind spots of sequence sums, displacement and label
  noise.
- A DPO run keeps the learning rate small (the notebook sweeps $5\cdot 10^{-7}$ and $10^{-6}$ for
  full fine-tuning), selects $\beta \in \\{0.05, 0.1, 0.3\\}$ on a development slice, runs one epoch, and
  logs chosen and rejected log-probabilities, margin, lengths and validation
  win rate; the evaluation is a both-order judged win rate plus a
  length-controlled win rate with paired intervals and the stated claim rule.
- The sequence margin $\Delta = \beta(L\_w \bar\delta\_w - L\_l \bar\delta\_l)$ scales with response length, saturating the logistic weight for long pairs; the gradient gives every token of both responses the same pair weight, cancels on shared tokens and has no within-response credit assignment.
- DPO's gradient is an offline policy gradient with the implicit reward as the score function: pair weight $\beta\sigma(-\Delta)$ is largest at $\Delta = 0$ and vanishes as the pair is learned; PPO differs in on-policy samples and an explicit reward, online DPO interpolates.
- Implementation: masked fp32 sums over supervised tokens, a cached eval-mode reference log-probability, 10.7 GB static state for 0.6B full fine-tuning (9.5 GB policy plus 1.2 GB reference), 4.3e16 FLOPs for 12M tokens; exact loss and gradient checks precede training.
- Evaluation pairs the both-order judged win rate with held-out implicit-reward pair accuracy, policy-reference KL, chosen/rejected log-probability and length curves, and diversity checks; a length-controlled win rate separates content from length.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(derive) DPO gradient and the IPO target.** Differentiate the DPO loss
   and show the sigmoid weight and the difference of log-probability
   gradients; show that the IPO loss $\left(h\_w - h\_l - \frac{1}{2\tau}\right)^2$ has its minimum at margin $1/(2\tau)$ and
   equals $1/(4\tau^2)$ at a policy equal to its reference.
1. **(derive) Margin dynamics under gradient flow.** With a fixed pair and
   gradient flow on the margin $m = h\_w - h\_l$, show that DPO's margin grows like $\log t$
   while IPO's converges to $1/(2\tau)$; explain why the first never stops and the
   second has a finite target.
1. **(derive) Displacement in the smallest case.** Verify by hand the values
   $\delta\log\pi\_w/c = -0.0170$ and margin change $+0.01998c$ for the three-response example, show that $K = I$
   gives $c(1 - \pi\_w + \pi\_l) > 0$, and check a real gradient step at $\eta = 10^{-4}$ against the formula.
1. **(measure) A β sweep against displacement and KL.** Repeat the T1 run at
   $\beta \in \\{0.05, 0.1, 0.3\\}$: report the change of the chosen log-probability, the margin, the
   centred hidden-embedding similarity, the sampled KL and the win rate.
1. **(measure) The reference ablation.** Train the same pairs with the SFT
   checkpoint, the base model and a uniform vocabulary reference as in the
   reference table; compare win rate, log-probability trajectories and KL, and
   say which reference keeps the chosen probability from falling.
1. **(derive) Length scaling of the margin.** For per-token mean log-ratio differences $\bar\delta\_w = 0.01$ and $\bar\delta\_l = -0.01$, compute the margin and pair weight $\sigma(-\Delta)$ at $\beta = 0.1$ for lengths $(100, 100)$ and $(400, 400)$, and the pair whose lengths are $(400, 100)$; state when the margin is dominated by length rather than content.
1. **(derive) The score-function view.** Write the DPO gradient as an offline policy gradient with reward $r = \beta\log(\pi/\pi\_{\text{ref}})$ on the pair's responses, and show that its weight equals the probability the implicit reward misorders the pair; compare with the PPO gradient's weight.
1. **(measure) Sum against mean normalization.** Train the T1 DPO arm with the sequence sum and with the length-normalized mean of log-probabilities at the same $\beta$; report the win rate, the chosen/rejected log-probability per token and the response length, and state which arm drifts in length.
1. **(check) Mask and template mismatch.** Compute the summed sequence log-ratio on a pair with the correct mask, with the prompt mask included in one response only, and with the response mask shifted by one token; report the offset each introduces into the margin.
1. **(open) A token-weighted DPO.** Weight each response token's log-ratio gradient by a proxy importance (for example, the token's log-probability change between reference and policy) and train on the same pairs; compare the judged win rate, the margin distribution and the length with the unweighted DPO arm.
1. **(open) SimPO with a length-controlled win rate.** Replace the DPO loss
   with SimPO's on the same pairs and choose γ on the development slice;
   compare the judged and length-controlled win rates and the response length
   drift against DPO.
1. **(open) The offline reward-model arm.** Replace arm C's online sampling
   with pairs whose two responses come from the SFT checkpoint and whose
   labels come from the reward head of [Section 25.1](#sec_lm_reward_models), with fresh prompts each round but
   no sampling from the current policy; compare with arms A and C and say
   which effect the arm isolates.

1. **(derive) The partition function and the implicit reward.** Starting from
   the KL-regularized objective, derive $\pi^\ast = \pi\_{\text{ref}} \exp(r/\beta)/Z(x)$ and $r = \beta\log(\pi^\ast/\pi\_{\text{ref}}) + \beta\log Z(x)$, and show exactly where
   the two copies of $Z(x)$ cancel in the Bradley-Terry difference.
1. **(derive) IPO's target margin.** Differentiate IPO's squared loss with
   respect to the sequence log-ratio and show that its optimum is $h\_w - h\_l = 1/(2\tau)$; compare
   its gradient at a large margin with DPO's and state when the target margin
   must be fitted.
1. **(check) Likelihood displacement repaired by an NLL term.** Add $\lambda L\_{\text{SFT}}(y\_w)$ to the
   DPO loss on a small linear-softmax model, compute the sensitivity of the
   chosen log-probability to λ at one step, and find the λ that keeps it
   non-decreasing.
1. **(measure) Reference ablation.** Train the same pairs with the SFT, base
   and uniform references and compare the judged win rate, length-controlled
   win rate, chosen and rejected log-probabilities and response length; state
   which reference keeps the chosen probability from falling.
1. **(measure) Online rounds against offline pairs.** Run the offline arm and
   three online rounds on the same prompts and judge, and separate the effect
   of fresh prompts from on-policy responses by adding an arm that resamples
   responses from the fixed SFT checkpoint each round.
1. **(open) Length-normalized DPO.** Divide the sequence log-ratio by $\lvert y\rvert$ in
   the DPO loss, tune the effective β on the development slice, and compare
   length drift and length-controlled win rate against DPO and SimPO.

## RL with Verifiable Rewards <a id="sec_lm_rlvr" name="sec_lm_rlvr"></a>

An arithmetic problem has one checkable answer, so there is no reward model to
fool: the reward is a program's verdict on a response. The program still has
to find the answer inside a few hundred generated tokens, and a first cell
samples eight answers per problem from the SFT checkpoint and counts the
groups in which all eight agree. Those groups carry no signal, because their
centred rewards are all zero; as the policy learns, its entropy falls and the
groups agree more often, so the signal shrinks as the policy improves. This
section builds the checker carefully, since a verifier bug is an optimization
target, runs GRPO on multi-token responses with the aggregation choices that
decide which responses dominate the gradient, and measures the entropy
collapse and the compute curve the loop produces. Why sampling, not the
update, sets the cost of every step is the question of [Section 25.5](#sec_lm_rl_systems).

### Verification Is the Reward <a id="rlvr-verifier" name="rlvr-verifier"></a>

The checker is a function from a response and the problem to a verdict in $\\{0, 1\\}$;
`d2l.ArithmeticTasks` generates the problems, `d2l.canonical_answer` normalizes the extracted answer, and `d2l.verify_math`
compares it with the exact value. The canonical form handles fractions such as
`\boxed{\frac{24}{2}}` and `24/2`, decimals such as `\boxed{12.0}`, units, thousands separators such as `1,000`,
and the unicode minus sign. The extractor reads the last `\boxed{...}` of the response;
an empty answer, a hedge such as `\boxed{12 or 13}`, or several candidate values in the final
box scores zero; text after the box is ignored, and a box quoted earlier in
the reasoning is replaced by a later one.

Every rule of the checker is tested before any training. `d2l.verifier_tests()` runs a table of
at least 20 adversarial responses and raises on the first mismatch; the
representative rows below come from that table.

| response | extracted answer | rule exercised |
|---|---|---|
| `\boxed{12.0}` | $12$ | a trailing zero on a decimal |
| `\boxed{\frac{24}{2}}` | $12$ | a LaTeX fraction |
| `1,000` | $1000$ | a thousands separator |
| `\boxed{12} ... \boxed{13}` | $13$ | two boxed values; the last wins |
| `\boxed{12 or 13}` | wrong | a hedge in the final box |
| `\boxed{−3}` | $-3$ | a unicode minus |
| `\boxed{12} is the answer` | $12$ | text after the box |
| `... \boxed{7} ...` then `\boxed{12}` | $12$ | a box quoted inside the reasoning |
| `... so the sum is 12` (truncated) | wrong | no box before truncation |
| `\boxed{12, 13}` | wrong | several values in the final box |
| `\boxed{18 dollars}` | $18$ | a unit after the number |
| `\boxed{}` | wrong | an empty box |

A verifier bug is an optimization target, so the table is the section's first
cell: a lenient rule such as matching the first number anywhere in the
response is a loophole the policy learns to fill. Format rewards are off by
default; the verifier scores the answer, not whether the response follows a
requested format, because any additional term would be another reward to
optimize. The natural-language evaluation set is GSM8K (`d2l.gsm8k_tasks`); the
false-negative rate of the verifier on 200 reference solutions is measured and
is zero, which is the check that a correct solution written in a different
form is not marked wrong.

### GRPO on Multi-Token Responses <a id="rlvr-grpo" name="rlvr-grpo"></a>

[Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) built GRPO on one-token responses; at language-model scale a response is a
trajectory with token-level state $s\_t = (x, y\_{\lt t})$, action $y\_t$ and end-of-turn token
counted in $|y|$. Sample K responses per prompt from $\pi\_{\theta\_{\text{old}}}$, give each a reward
$r\_j$ from the checker, and let

$$\hat{A}\_j = \frac{r\_j - \bar{r}}{\sigma\_r}, \qquad \bar{r} = \frac{1}{K}\sum\_{j=1}^K r\_j, \qquad \sigma\_r = \sqrt{\frac{1}{K}\sum\_{j=1}^K (r\_j - \bar{r})^2},$$

be the standardized group weight shared by every token of response $j$. The
objective restated from [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) is

$$\mathcal{J}\_{\text{GRPO}}(\theta) = \frac{1}{K}\sum\_{j=1}^K \frac{1}{T\_j}\sum\_{t=1}^{T\_j}\left[\min\left(\rho\_{j,t}\hat{A}\_j,\ \mathrm{clip}\left(\rho\_{j,t}, 1-\epsilon\_{\text{clip}}, 1+\epsilon\_{\text{clip}}\right)\hat{A}\_j\right) - \beta k\_3(j,t)\right],$$

where $\rho\_{j,t} = \pi\_\theta(y\_{j,t}\mid s\_{j,t}) / \pi\_{\theta\_{\text{old}}}(y\_{j,t}\mid s\_{j,t})$ is the token ratio and k₃ is the penalty of [Section 25.2](#sec_lm_rlhf_ppo). The clip's upper
bound may be raised alone as in the [asymmetric band](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_ppo_asymmetric) of that section, and GSPO replaces the
per-token ratio by the sequence ratio $W = \prod\_t \rho\_{j,t}$, clipped once per response through
its geometric mean $\bar\rho = W^{1/T\_j}$ of [Eq. 15.8.2](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#eq_seq_ratio). The notebook sets $\beta = 0$; the penalty remains in
the objective for runs that use it.

The weights use the population standard deviation ($\tfrac{1}{K}$, not $\tfrac{1}{K-1}$); `torch.std` defaults
to the unbiased estimate, and the two differ by $\sqrt{K/(K-1)}$, which the autograder
fixture makes observable. With binary rewards and m successes in K, a
success receives $\hat{A} = \sqrt{(K-m)/m}$ and a failure $-\sqrt{m/(K-m)}$: for K = 8 and $m = 3$ that is $+\sqrt{5/3} = 1.2910$ and $-\sqrt{3/5} = -0.7746$.
The group mean baseline itself depends on the same group's rewards, and its
use shrinks the expected gradient by $(K-1)/K$; the leave-one-out baseline of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines)
removes the factor. When every response of a group has the same reward, $\sigma\_r = 0$
and the advantages are set to exact zero.

A zero-variance group carries no gradient, and its frequency grows with the
group size and falls with the pass rate. For binary rewards with success
probability p, a group of K has zero variance with probability $p^K + (1-p)^K$: at K = 8
that is $0.78\\%$ at $p = 0.5$ but $43\\%$ at $p = 0.1$. The task profile is therefore calibrated so
that the initial pass rate sits between $0.2$ and $0.6$, with a prompt filter from
a 16-sample probe as the fallback when it does not. Discarding zero-variance
groups (DAPO's dynamic sampling, `d2l.dynamic_filter`) keeps every update informative, but it
changes the distribution of prompts toward intermediate difficulty; a run that
uses it says so.

The diagnostics panel recorded at every step has five rows: accuracy, the mean
length of correct and incorrect responses, the token entropy, the fraction of
tokens whose ratio is clipped, and the fraction of zero-variance groups. The
curve of incorrect-response length and the zero-variance fraction are what
distinguish the two live arms below; final accuracy alone hides them.

### Aggregation Choices <a id="rlvr-aggregation" name="rlvr-aggregation"></a>

The double sum over responses and tokens must be divided by something. [The Loss Divisor](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#subsec_pg_loss_divisor) of
[Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) compared the choices on one batch of episodes: dividing each episode by
its own length reweights episodes and can change the direction of the
gradient, while a constant changes only the scale, and the token-mean divisor
rescales the batch by the reciprocal of its mean length. GRPO divides each
response by its own length $T\_j$ and averages over the K samples; DAPO divides
by the total tokens $\sum\_j T\_j$; Dr. GRPO divides by a constant $L\_{\max}$; the
standard-deviation normalization is a second, independent choice. The four
arms of the notebook form one comparison:

| arm | divisor | normalization | per-token coefficient (up to the $1/K$ factor) | source | effect to watch |
|---|---|---|---|---|---|
| A (GRPO) | per response $1/T\_j$ | population standard deviation | $1/T\_j$ | live | shorter responses get larger per-token weight |
| B | token mean $1/\sum\_j T\_j$ | population standard deviation | $1/\sum\_j T\_j$ | committed logs | every token of the batch has equal weight |
| C | constant $1/L\_{\max}$ | population standard deviation | $1/L\_{\max}$ | committed logs | longer responses contribute more tokens |
| D (Dr. GRPO) | constant $1/L\_{\max}$ | none, $\hat{A}\_j = r\_j - \bar{r}$ | $1/L\_{\max}$ | live | length and standard-deviation normalization both removed |

Normalization is not a neutral rescaling. With binary rewards and a success
probability p, the expected sample standard deviation $\hat\sigma\_K$ is smaller than
the true $\sqrt{p(1-p)}$, by a factor that depends on K and p; the resulting weight
$w\_K(p) = \mathbb{E}[\hat\sigma\_K] / (p(1-p))$ is $2.33$, $1.96$ and $1.86$ at $p = 0.1$, $0.3$ and $0.5$ for K = 8, so normalization
up-weights easy and hard prompts relative to those near half. Arm D removes
that weight, and with it the standard deviation of the advantage scale.

The reference implementations are TRL's `GRPOTrainer`, whose options include the number
of generations, `epsilon`, `epsilon_high`, `beta`, loss type, truncated-completion masking and `use_vllm`
(colocate or server mode), and verl's advantage estimator and loss
aggregation; the notebook tabulates the installed release's option names. The
comparison between arms A and D is on the diagnostics panel, not on final
accuracy.

### Overlong Responses and CISPO <a id="rlvr-methods" name="rlvr-methods"></a>

Two refinements change the token gradient without changing the group weight.
**Overlong filtering** (`d2l.overlong_penalty`) adds a soft penalty to the reward of a response
whose length approaches the generation cap, growing from zero at a threshold
below the cap to a fixed penalty at truncation. A response cut at the cap then
cannot be credited as a full success or blamed only for its answer; the
penalty prices the tokens that ran past the cap, which is the policy's choice,
rather than the checker's verdict on a truncated answer.

**CISPO** (MiniMax-M1) clips the importance weight and stops its gradient
instead of clipping the objective's minimum. The objective is

$$\mathcal{J}\_{\text{CISPO}}(\theta) = \mathbb{E}\_{j,t}\left[\mathrm{sg}\left(\mathrm{clip}\left(\rho\_{j,t}, 1-\epsilon\_{\text{low}}, 1+\epsilon\_{\text{high}}\right)\right)\hat{A}\_j\log\pi\_\theta(y\_{j,t}\mid s\_{j,t})\right],$$

where $\mathrm{sg}$ is a stop-gradient. The clipped ratio is a detached coefficient on
the token's log-probability: every token keeps a gradient, clipped or not,
while the coefficient bounds how large its step can be. The lower and upper
bounds are separate, so a rare token can gain probability past the usual upper
band. `d2l.cispo_loss` implements the objective.

### Entropy Collapse <a id="rlvr-entropy" name="rlvr-entropy"></a>

The entropy of a policy at a state is $H(\pi) = -\sum\_a \pi(a)\log\pi(a)$. For a softmax policy with logits
$z$ and a small update $\delta z$, the first-order change is

$$\delta H = -\mathrm{Cov}\_{a\sim\pi}\left(\log\pi(a), \delta z\_a\right),$$

because $\partial H/\partial z\_a = -\pi(a)(\log\pi(a) + H)$ and the $H$ term cancels the mean. A natural-gradient step $\delta z = \eta A$
therefore gives

$$\delta H = -\eta\\,\mathrm{Cov}\_{a\sim\pi}\left(\log\pi(a), A\_a\right),$$

so entropy falls fastest when high-probability tokens receive positive
advantage: their log-probabilities are near zero, the covariance is large, and
the update pushes the already likely tokens up. The notebook checks the
formula against a recomputed entropy on the 6-way softmax with $\pi = (0.5, 0.2, 0.1, 0.1, 0.05, 0.05)$ and
advantages $(+1, 0, 0, 0, -1, 0)$ at $\eta = 10^{-4}$ to relative $10^{-3}$.

As the entropy falls, the policy's samples agree more often: the fraction of
zero-variance groups rises, and with it the fraction of steps that carry no
gradient. `d2l.token_entropy` supplies the panel's entropy row, and the asymmetric clip band
of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_ppo_asymmetric) is the usual remedy, since raising the upper bound lets rare tokens
gain probability while the usual bound stays on everything else. The
covariance form says why: the fall comes from the high-probability tokens that
receive the positive group advantage.

### Scaling with RL Compute <a id="rlvr-scaling" name="rlvr-scaling"></a>

Accuracy against RL compute follows a sigmoid in the logarithm of compute,
with the same qualitative shape across tasks:

$$A(C) = A\_0 + \frac{A\_\infty - A\_0}{1 + (C\_{\text{mid}}/C)^k},$$

where $C$ is sampled tokens or GPU-hours, $A\_0$ is the accuracy of the SFT
checkpoint before RL, $A\_\infty$ is the saturation accuracy, $C\_{\text{mid}}$ is the compute at
half of the rise, and k is the steepness. `d2l.fit_sigmoid_scaling` fits the four parameters from
a set of budgets. The form separates a change of asymptote from a change of
speed: a recipe that only moves the curve along the compute axis can look
better at a small budget and meet the same saturation, while one that raises
$A\_\infty$ changes where the curve ends. The committed logs of the notebook supply
several budgets; the exercise fits the form and predicts the accuracy at twice
the largest budget.

### Designing Verifiers for Other Tasks <a id="rlvr-verifier-design" name="rlvr-verifier-design"></a>

A verifier is a program that turns a response into a reward, and its design
decides what the policy is trained to do. The arithmetic checker of [Verification Is the Reward](#rlvr-verifier) is one
instance of a general recipe with five steps: extract the answer from the
response, normalize it to a canonical form, compare it with the reference by
an exact rule, return a value in $\\{0, 1\\}$ (or a dense score), and test the rules on
a table of adversarial responses before any training. Each step has its own
failure mode and its own test.

Extraction is the first place a loophole can enter. The rule that the last `\boxed{...}`
wins, that empty or multiple answers score zero and that text after the box is
ignored is a decision about the language of answers, and it is stated in the
prompt so that a compliant model can follow it. An extractor that takes the
first number anywhere in the response gives the policy an easier objective
than answering the question: any number early in the reasoning scores. An
extractor that searches for a number in the last sentence is lenient in a
different direction. The rule is chosen by the task's answer format and the
test table includes both the intended forms and the forms a reward-seeking
policy might try. For a code task the extraction is a fenced block or a
function body; for a multiple-choice task it is a letter; for a JSON task it
is a parse with a schema check.

Normalization is where the task's algebra enters. The canonical form for
arithmetic handles fractions such as 24/2 and $\\frac{24}{2}$, decimals with a trailing
zero, thousands separators, units after the number and the unicode minus; two
strings that denote the same value are mapped to one. For a code task the
canonical form is the output of running the submitted program on the test
inputs, not the text of the program, so that two correct implementations score
alike. For a multiple-choice task the canonical form is the option letter and
a response naming the content of the option is mapped to its letter.
Normalization is a many-to-one map and its rules are the specification: a rule
that is too strict turns correct answers into false negatives, a rule that is
too loose turns wrong answers into false positives, and both change the reward
without changing the task.

The comparison is exact between canonical forms. Matching a substring, a
regular expression on an unspecific pattern or a fuzzy edit distance are
lenient comparators that a policy learns to satisfy; they are used as a
pre-filter at most. When a task's answer is not canonicalizable (an open-ended
explanation, a proof, a free-form summary), a learned judge replaces the
program, and the section turns to that case below. The verifier's reward need
not be binary. A dense score such as the fraction of a multi-part answer that
is correct, or the value of a game's payoff, changes the optimisation problem:
a denser reward gives more gradient but also more channels to exploit, and any
partial-credit rule is itself something the policy optimises. When the reward
is binary the response is either right or wrong and the group's rewards are
binary, which is why the group-advantage formulas of the next subsection are
so simple.

Three checks precede any training. The adversarial table (at least 20 rows in
the arithmetic checker) covers each rule with a row, and a verifier that fails
a row raises rather than warns. The false-negative rate is measured on
reference solutions written by humans or a stronger model: correct solutions
in different forms must score one, and a nonzero rate is repaired in the
normalizer, never by loosening the comparator. A second checker, written
independently (a different symbolic algebra path, a reference implementation
of the answer, or a hand solution), is compared with the first on a sample of
200 responses; the disagreement rate estimates the verifier's error. The
notebook's counterexample cell then trains the policy to discover the
verifier's weakness if one remains.

The verifier is part of the objective, so its error is a bias in the reward.
Suppose the checker gives one to a wrong answer with probability $f\_+$ and zero
to a correct one with probability $f\_-$. The expected reward of a correct answer
is $1 - f\_-$, of a wrong answer $f\_+$, and the group advantage of a correct answer is
reduced by both, since the contrast between correct and wrong is $1 - f\_- - f\_+$. A
verifier with $f\_+ = 0.05$ lets a policy that learns the false-positive pattern earn a
reward without solving the task; the strict canonicalizer with no false
positives is the choice even at the cost of some false negatives. The same
reasoning says the verifier should be hidden from the policy's inputs: the
model does not see the checker's code, but the prompt's answer format is
visible and is part of the task.

Finally, the verifier's cost is part of the step. A program that checks an
answer in microseconds is free beside the model's generation; a checker that
runs a compile-and-test loop costs seconds per response, and its scheduling
decides the throughput. The notebook times the verifier separately from the
model, reports it in the phase ledger of [Section 25.5](#sec_lm_rl_systems), and batches checks when the task
allows. A verifier that is correct, cheap and hidden is the exact-reward
regime the rest of the section assumes; where any of the three fails, the
learned-reward section is the fallback and the overoptimization analysis
applies.

### Group Baselines, Leave-One-Out and the Variance of K Samples <a id="rlvr-variance" name="rlvr-variance"></a>

The group of K responses per prompt is a control variate with no parameters,
and its statistics are derived once. Let the rewards of a prompt's group be
$r\_1, \ldots, r\_K$, independent draws with mean $\mu$ and variance $\sigma^2$ under the policy. GRPO's
advantage for response i is $(r\_i - \bar r\_K)/\hat{\sigma}\_K$ with the group mean $\bar r\_K = \frac{1}{K}\sum\_j r\_j$ and the group's
population standard deviation $\hat{\sigma}\_K$. Without the normalization, the score of
response i is $r\_i - \bar r\_K$, whose expectation is $\mathbb{E}[r\_i - \bar r\_K] = \mu - \mu = 0$, but the gradient
expectation is the sum over all i, and the same $\bar r$ is used for every
response, so the expected sum of the K scores is

$$\mathbb{E}\left[\sum\_{i=1}^K (r\_i - \bar r\_K)\right] = 0$$

identically; the shrinkage factor $(K - 1)/K$ appears in the expectation of the
gradient of the log-probability-weighted score for a fixed response when the
gradient is written per response: the response's score depends on its own
reward through $\bar r$, so the covariance between the score and the
log-probability gradient is $(1 - 1/K)$ times that of $r\_i$ alone. The leave-one-out
baseline $\bar r\_{-i} = \frac{1}{K-1}\sum\_{j \neq i} r\_j$ avoids the self-dependence and gives exactly the raw gradient for
each i.

The variance of the score follows directly. With the group mean, $\mathrm{Var}(r\_i - \bar r\_K) = \sigma^2(1 - 1/K)$ because
$\mathrm{Cov}(r\_i, \bar r\_K) = \sigma^2/K$; with leave-one-out, $\mathrm{Var}(r\_i - \bar r\_{-i}) = \sigma^2(1 + 1/(K-1)) = \sigma^2 K/(K-1)$, slightly larger because removing the response
from its own baseline adds the baseline's noise. The two are equal to first
order in $1/K$; their difference is a bias in the mean-baseline form versus a
small variance increase in the leave-one-out form. The normalizer $\hat{\sigma}\_K$ is a
random variable; the exact expectation of the standardized advantage for
binary rewards is given in the chapter's earlier subsection by the weight $w\_K(p)$,
which is 2.33 at $p = 0.1$ and 1.86 at $p = 0.5$ for K = 8: standardizing up-weights easy
and hard prompts relative to those near half.

The choice of K tames three quantities at once. The baseline's variance
falls like $1/K$; the probability of a zero-variance group, $p^K + (1-p)^K$, rises with K
for p near the extremes; and generation cost grows linearly in K because
every response is a separate decode. With the generation share dominant as [Section 25.5](#sec_lm_rl_systems)
shows, the question is the marginal value of one more sample per prompt
against the same GPU time spent on more prompts. At $p = 0.5$ and K = 8, a
zero-variance group is rare ($0.78$%) and K could be reduced; at $p = 0.1$ it is
common ($43$%), and increasing K makes it worse while decreasing K loses
baseline quality. The notebook's calibration of the pass rate between 0.2 and
0.6 is the way out: it moves the task to the range where the group has
contrast.

The shared group baseline and the standardization are two different controls,
and the arms of [Aggregation Choices](#rlvr-aggregation) change them separately. Arm D (Dr. GRPO) removes the
standard deviation and divides by a constant, so the advantage is $r\_i - \bar r$ with no
weighting by $w\_K(p)$; arm A keeps both; the difference between the arms is the
weight the standardization puts on easy and hard prompts. The critic of PPO is
a learned baseline with lower variance when it is accurate; the group baseline
is unbiased and has no parameters but needs K samples. The table of K values
and zero-variance fractions is the one number to compute before choosing, and
it depends on the pass rate the task actually has.

### The Gradient of the Clipped Objective, Token by Token <a id="rlvr-gradient" name="rlvr-gradient"></a>

For one response $j$ and token t, the GRPO term is $\min(\rho\_{j,t} \hat{A}\_j, \mathrm{clip}(\rho\_{j,t}, 1-\epsilon, 1+\epsilon)\hat{A}\_j) - \beta k\_3(j,t)$. The gradient with
respect to $\theta$ of the first part is, by the chain rule, $\hat{A}\_j \rho\_{j,t} \nabla\_\theta \log\pi\_\theta(y\_{j,t}\mid s\_{j,t})$ when the unclipped
branch is the minimum and zero otherwise: the ratio's derivative with respect
to $\theta$ is $\rho\_{j,t} \nabla\log\pi\_\theta$. The three cases are the same as the PPO cases of [Section 25.2](#sec_lm_rlhf_ppo): if $\hat{A}\_j \gt 0$
and $\rho\_{j,t} \gt 1 + \epsilon$, the minimum is the clipped branch and the gradient vanishes; if $\hat{A}\_j \lt 0$
and $\rho\_{j,t} \lt 1 - \epsilon$, it vanishes; inside the band the gradient is the score-function term
with the advantage. The clip is therefore a per-token gate on the gradient,
controlled by the sign of the response's advantage and the token's ratio.

Because the advantage $\hat{A}\_j$ is shared by every token of response $j$, the
gradient is a sum over tokens of the same scalar times each token's score.
This is the credit assignment of GRPO: a token is pushed up if its response
was better than the group, and down if worse, regardless of whether the token
caused the reward. The averaging over tokens is the only place the token's own
length enters. With the per-response divisor $1/T\_j$, a token of a short response
carries a larger per-token coefficient than a token of a long one; with the
token-mean divisor $1/\sum\_j T\_j$ every token is weighted equally and a long response
contributes more total gradient; with the constant divisor $1/L\_{\max}$ a long response
contributes more tokens and the scale is fixed. The three divisors are the
three ways to define the length of a response in the objective, and the arms
of [Aggregation Choices](#rlvr-aggregation) are those definitions made into runs.

GSPO replaces the per-token ratio by the sequence ratio. With $W\_j = \prod\_t \rho\_{j,t}$ and $\bar\rho\_j = W\_j^{1/T\_j}$, the
clipped objective is applied once per response on $\bar\rho\_j$, so the clip gate opens
or closes for the whole response rather than for each token. The gradient is
the product rule over tokens: a token's own score is weighted by the
response's clipped weight times the other tokens' ratios, and the clip
protects the whole sequence. Its motivation is that the token-level clipping
can let the ratio drift far for a response whose individual token ratios stay
inside the band, while the sequence-level clip bounds the product; under
routing noise in a mixture-of-experts layer the per-token ratios are noisy,
and the sequence ratio is the more stable quantity.

CISPO changes the clipping side of the trade. Its objective,

$$\mathcal{J}\_{\text{CISPO}}(\theta) = \mathbb{E}\_{j,t}\left[\mathrm{sg}\left(\mathrm{clip}(\rho\_{j,t}, 1-\epsilon\_{\text{low}}, 1+\epsilon\_{\text{high}})\right)\hat{A}\_j \log\pi\_\theta(y\_{j,t}\mid s\_{j,t})\right],$$

with $\mathrm{sg}$ a stop-gradient, keeps the score-function gradient $\hat{A}\_j \log\pi\_\theta$ on every token
and multiplies it by a detached, bounded coefficient. No token is lost to the
gate; the coefficient bounds how large the step can be, and the separate lower
and upper bounds let a rare token gain probability beyond the usual upper
band. The gradient of CISPO is nonzero everywhere the PPO gradient would be
zero, and the notebook's comparison of the clip fraction and the entropy curve
between the two is the measurement.

The gradient's expectation is the policy gradient with a baseline only if the
baseline does not depend on the sampled response, which is why the
leave-one-out form is the unbiased one. The normalizer is a function of the
group's rewards and is therefore correlated with each response's reward; under
standardization the expected gradient is scaled by $w\_K(p)$, a function of the pass
rate, and the scale changes during training as the pass rate rises. The
gradient's sign distribution is visible in the binary case: with m successes
in K, the m successes get positive advantages and the $K - m$ failures
negative, so the update pushes up the tokens of successful responses and down
those of failures, weighted by the standardized magnitudes. The zero-variance
group is the case $m = 0$ or $m = K$, where every advantage is zero and the gradient
is exactly zero.

Finally, the $\beta k\_3$ term contributes $-\beta \nabla\_\theta k\_3$ per token, whose expectation is the
forward divergence's gradient and whose variance is that of k₃. With $\beta = 0$ the
objective is purely the surrogate; with $\beta \gt 0$ the two gradients act on each
token, the surrogate pushing toward high-advantage tokens and the KL term
pulling toward a distribution that does not drop reference tokens. The
notebook sets $\beta = 0$ in the main arms and plots the sampled KL beside the
accuracy; a run with $\beta \gt 0$ is the arm that makes the scaling-vs-anchoring trade
visible.

### Sampling, Temperature and the Exploration of a Policy <a id="rlvr-sampling" name="rlvr-sampling"></a>

The reward of an RLVR step is produced by samples, so the sampling
distribution is part of the algorithm. Temperature divides the logits before
the softmax: at $T = 1$ the policy is sampled as trained, at $T \lt 1$ the distribution
is sharper and the samples concentrate on the modes, and at $T \gt 1$ it is flatter
and explores more. Top-p and top-k truncation cut the tail, which reduces
the diversity the group baseline needs. The notebook samples at temperature 1
with no truncation for the RLVR runs and holds the same temperature for
scoring, since a temperature change between sampling and scoring makes the
ratio at the first update differ from one. A model trained at temperature 1
and sampled at 0.7 learns from its own high-probability tokens; the expected
pass rate of the group falls while the variance may rise, and the group's
contrast is the quantity to check rather than the temperature's name.

The pass rate is the state variable of the sampler. With success probability
p per sample, a group of K has $m \sim \mathrm{Binomial}(K, p)$ successes, and the group carries signal
exactly when $0 \lt m \lt K$. The probability of no signal, $p^K + (1-p)^K$, is symmetric around $p = 0.5$
and rises at both ends: the task profile of the notebook keeps the initial
pass rate between 0.2 and 0.6, measured on a 16-sample probe and filtered
before training. A prompt family whose pass rate is zero at the start can be
made learnable by a curriculum of easier variants; a family whose pass rate is
one is already solved and contributes no gradient. Dynamic sampling (DAPO)
discards zero-variance groups after they are sampled, which keeps every update
informative but changes the distribution of prompts toward intermediate
difficulty, and the run that uses it says so because the distribution shift is
a bias in the gradients it reports.

Exploration also has a length dimension. A response that reaches the
generation cap without an end-of-turn token is truncated; the notebook gives
its last token a fixed penalty ($-1$) rather than the checker's verdict on a
partial answer, and the overlong penalty of [Overlong Responses and CISPO](#rlvr-methods) prices the tokens close to the
cap. The pressure is not only on correctness: early in training the policy
writes long unsuccessful attempts, the checker gives them zero, and the group
advantage of a long failure is negative; the gradient then favours shorter
responses, and the length of incorrect responses is a diagnostic that the
notebook plots on the same panel as accuracy. The entropy of the policy falls
as the group signal falls, and the covariance formula of [Entropy Collapse](#rlvr-entropy) says which tokens
the fall is concentrated on.

The group's size and the number of prompts per step tile the rollout budget.
With P prompts and K responses each, the batch has $PK$ responses and the
gradient's variance falls with both: more prompts reduce prompt-level
variance, more responses reduce within-prompt variance. At a fixed token
budget the split between P and K is a design choice; the task's pass rate
sets the useful K, and the residual budget goes to P. A batch with $K = 1$ has
no group baseline and needs a critic; a batch with $P = 1$ is one prompt's group
and overfits that prompt. The notebook's 64 prompts and K = 8 is 512 responses
per step, and the T1 reduction halves the prompts before it halves K,
because K is what makes the baseline work.

Reward sparsity is the other sampling concern. Binary exact-match rewards give
zero reward to many correct-in-part responses, and the group's contrast then
exists only on prompts with a partial success. Process rewards, or dense
rewards that score intermediate steps, supply more signal per rollout but are
themselves verifiable only when a step checker exists ([Section 26.4](24_chapter_lm-09-reasoning.md#sec_lm_verifiers)). The RLVR section
keeps the reward binary and follows the group contrast; a dense reward changes
the question to one of designing the checker's partial credit, which is a
different section's subject.

The sampling engine is part of the sampler's definition. The inference
engine's kernels and precision differ from the trainer's, so the
log-probabilities the engine reports for a sampled token and the trainer
reports for the same token differ by a small bf16 gap; the notebook measures
that gap at lag zero, before any training, and treats it as the floor of every
ratio. Sampling with a cached prefix, a different attention backend or a
hidden quantization changes the distribution the policy samples from; the
sampling temperature and the engine's configuration are recorded with the run,
and the scoring uses the same tokens and the same template. The generation
cap, the stop tokens and the padding are the remaining pieces of the sampler's
contract, and all three are checked on a fixture before a step is timed.

### Evaluating RLVR: Held-Out Tasks, pass@k and Leakage <a id="rlvr-eval" name="rlvr-eval"></a>

An RLVR evaluation must answer two questions that the training loss does not:
whether the policy generalizes beyond the training items, and whether the gain
is the result of learning the task rather than the template. The arithmetic
notebook splits its tasks by seed and by expression string across training,
development and evaluation sets, and evaluates on a held-out set of 500
problems whose templates do not appear in training. A gain that appears only
on the training templates is a lookup of the template; a gain that survives a
change of operand range or operation order is a skill. The test report shows
accuracy on three sets: the training distribution, a held-out template mixture
and GSM8K-style word problems written in another format. The held-out template
set is the claim, and the other two are the diagnostics.

The metric is exact-match accuracy over the evaluation set with a binomial or
bootstrap interval over problems. Because the same problems are sent to every
arm, the comparison between the SFT checkpoint and the trained policy is
paired by problem, and the paired interval is narrower than the two
independent intervals. With 500 problems and accuracy near $0.5$, the standard
error of the difference of two independent rates is about 3.2 points; a paired
comparison that exploits the correlation between the same problems' outcomes
can resolve a difference a third that size. The notebook reports the paired
difference and its interval and never compares two accuracies as two numbers
alone. The environment also reports pass@k when several samples per problem
are drawn: with n samples and $c$ correct, the estimator $1 - \binom{n-c}{k}/\binom{n}{k}$ is the
probability that at least one of k samples is correct, and its use here is
diagnostic, not the training objective.

Leakage has three routes. Task leakage: the evaluation problems' expressions
or answers appear in the training items, which is prevented by disjoint seeds
and by string-level decontamination. Verifier leakage: the training reward is
a checker with a loophole, so the policy learns to satisfy the checker rather
than the answer; the adversarial table, the false-negative check and the
shuffled-reward control catch different parts of this. Template leakage: the
policy learns the answer format from the prompt's surface, so a held-out set
in a different format measures the skill without the template. The
shuffled-reward control is the cleanest single test: permute the rewards
across the group so that they are uncorrelated with the responses; a policy
whose accuracy still rises has found a way to exploit the batch or the
pipeline, not the task.

The training curve needs its own diagnostic panel, and the section's five rows
are the minimum: accuracy on the held-out set; the mean length of correct and
incorrect responses; the token entropy; the fraction of tokens whose ratio is
clipped; and the fraction of zero-variance groups. A run whose accuracy rises
while incorrect responses grow faster than correct ones is being rewarded for
length; a run whose entropy falls while the zero-variance fraction rises is
approaching the point where the signal vanishes; a run whose clip fraction is
large is spending its updates on tokens the ratio no longer allows. The
ablations the notebook runs are the aggregation arms A and D, the overlong
penalty on and off, a deliberate loose checker, and a dynamic-filter arm; each
is one change on the same run, and the comparison is at a fixed number of
prompts, not a fixed number of steps, because steps differ in the number of
informative groups they contain.

The compute axis is the fairest summary. Plot accuracy against generated
tokens (or GPU-hours) and fit the sigmoid $A(C) = A\_0 + (A\_\infty - A\_0)/(1 + (C\_{\text{mid}}/C)^k)$ of [Scaling with RL Compute](#rlvr-scaling); the initial accuracy $A\_0$
is the SFT checkpoint's, the asymptote $A\_\infty$ is where the recipe saturates and
the steepness k is how fast it gets there. A recipe that improves $A\_\infty$ is a
better endpoint; a recipe that moves the curve left is faster to the same
endpoint. The notebook reports the four parameters with bootstrap intervals
and warns that a prediction at twice the largest budget is an extrapolation. A
comparison at one budget can rank a steep recipe above a high-asymptote one;
the curve at all budgets is the comparison, and the evaluation set on which it
is measured is held out.

Finally, the evaluation must report what the reward did, not only what the
task did. The proxy is the checker's reward, exact on the evaluation problems
as well, so accuracy and reward coincide; the diagnostic that differs is the
response length and the fraction of responses with several boxed answers. A
verifier loophole is invisible in the accuracy computed by the same verifier;
it is visible in the exact-match evaluation on the held-out reference
solutions and in the manual reading of a sample of responses. The notebook's
claim rule therefore requires the held-out accuracy to rise with its interval,
the shuffled-reward control to stay flat, and the length of incorrect
responses not to grow without a stated reason.

### The GRPO Step Mechanics and the Rollout Layout <a id="rlvr-step" name="rlvr-step"></a>

A GRPO step is a rollout followed by one or more gradient passes over it, and the layout of the rollout buffer decides what the group weight multiplies. For each prompt the policy samples $K$ responses with the sampling temperature and no truncation, stops each at the end-of-turn token or the generation cap, and records for every token of every response the sampled token id, the old policy's log-probability and the response mask; the checker returns one reward per response. The group's rewards are standardized once, with the population standard deviation and the zero-variance guard, and the resulting scalar $\hat A\_j$ is attached to every supervised token of response $j$. Padding is excluded by the mask, so a batch whose responses have different lengths contributes only their real tokens to the loss and to the per-response divisor; the pad positions carry zero advantage and zero gradient.

The gradient pass recomputes the policy's log-probabilities under the current weights and forms the token ratio against the old log-probabilities, which were computed at sampling time from the same weights that sampled the token. As in PPO, one epoch over the rollout is exactly on-policy and a second epoch is a compromise: after the first update the policy has moved, the ratios drift away from one, and the clip begins to gate tokens. GRPO's common configuration is one or a few epochs over minibatches grouped by prompt; a minibatch drawn across prompts shares the advantage of each response, and a minibatch drawn within prompts can be smaller than a group. The loss averages over the tokens of the minibatch with the chosen divisor -- per response, per token, or per constant -- and backpropagates; the optimizer step and the schedule follow the PPO section, and the reference-free $\beta = 0$ configuration moves the whole truncated surrogate.

Three implementation details separate matching reference trainers from approximate ones. The old log-probabilities must be the *sampler's* log-probabilities for the tokens it actually drew, including the engine's bf16 rounding and its truncated distribution; a trainer that recomputes them from its own forward pass with a different kernel path has a nonzero ratio at the first step, and the notebook measures the inference-versus-training log-probability gap at lag zero before training. The mask must exclude the prompt and the padding and include the end-of-turn token, and the same mask must be used for the old log-probabilities, the current log-probabilities, the ratio, the clip and the loss; a mask that includes the prompt tokens in one of those and not another shifts the ratio on the shared prefix where every prompt token is identical across responses. The group's K responses must be grouped correctly: a buffer that flattens the batch and re-splits it by position rather than by prompt id mixes responses of different prompts into one group, whose standardized advantages then contrast unrelated rewards. The notebook's fixture has two prompts with three responses each and a response order that differs from the group order; the check that each response's advantage matches its own group by prompt id catches the flattening bug before any GPU time.

### Verifiers for Code, Logic and Structured Answers <a id="rlvr-verifiers-more" name="rlvr-verifiers-more"></a>

The arithmetic checker is a template for the general verifier, and the three non-arithmetic cases the chapter's tasks cover each add one ingredient. A **code** verifier runs the submitted program on test inputs inside a sandbox with time and memory limits and compares its outputs with the reference outputs, or checks its behavior against a suite of assertions. The extraction is a fenced code block or a function body; the normalization is the program's behavior on the tests, not its text; the comparison is exact on the outputs; and the danger is the test set. A policy that has seen the public tests can satisfy them without solving the task, so the verifier's evaluation tests must be hidden, generated, or sampled from a distribution wider than the training tests; a submission that passes the visible tests and fails the hidden ones is the reward hack, and the notebook's counterexample cell is how to find it. The sandbox is a security boundary as well as a correctness one; it runs untrusted generated code, with no network, a read-only file system, a CPU and memory quota, and a wall-clock timeout, and a verifier that skips those limits is a denial-of-service vector in the training loop.

A **structured-answer** verifier (JSON, multiple choice, a schema) parses the response and checks it against the schema or the option letter; its extraction is the parse, its normalization is the mapping from content to the option, and its failure modes are parsing leniency and format bias. A policy rewarded for JSON that does not parse receives zero, which is the intended pressure; a verifier that accepts a repaired JSON, or that searches the response for a valid object, is lenient in the same way as a number-hunting arithmetic extractor. A **logic** verifier checks a proof or a derivation by a proof checker, a SAT or SMT solver, or a symbolic algebra system; the answer is not a single value but a structure, and the verifier's false-positive rate is the risk that a malformed derivation passes the checker. In every case the five-step recipe holds: extract, normalize, compare, assign the score, and test the rules on an adversarial table before training; and in every case the reward should be hidden from the policy's prompt, with only the task's answer format stated.

The verifier's cost profile shapes the system. Arithmetic checks are microseconds and vanish in the phase ledger; code checks run subprocesses and take seconds, so the batch of responses is checked in parallel and the checker's time is charged to the rollout, and the inference and checking engines are pipelined as in the systems section. A verifier that is slow enough to dominate the step is a candidate for a batched or compiled check; the notebook reports the verifier's per-response time separately from the model's, so a 200 ms compile-and-test loop is visible in the rollout phase rather than folded into the generation time. The rule that a slow verifier is a systems problem, not a reason to loosen the check, is the same one the reward-model section applies to the judge's cost.

### Entropy, KL and the Exploration-Exploitation Trade <a id="rlvr-exploration" name="rlvr-exploration"></a>

The entropy of the policy and the KL to the reference are two different distances from certainty, and GRPO's $\beta = 0$ setting means only the first is controlled. The sampled KL between the trained policy and the reference is the log-ratio expectation, and with no KL penalty in the objective it drifts with the policy's movement; the notebook monitors it anyway, because a policy whose accuracy rises while its KL explodes is exploiting the verifier or the prompt distribution in a way the held-out evaluation will eventually show. The entropy, by contrast, is the policy's own diversity, and its collapse is the section's live failure: a policy that has become confident in one answer form samples groups that agree, the zero-variance fraction rises, and the gradient from the group vanishes. The covariance formula says the collapse concentrates on the high-probability tokens that receive positive advantage; the token entropy panel shows whether the fall is in the answer tokens or in the reasoning tokens, and the two have different remedies.

The remedies act on different parts of the loop. A small KL penalty $\beta \gt 0$ anchors the policy toward the reference and slows both the collapse and the drift, at the price of a knob and its own gradient direction (the $k_3$ penalty of the PPO section). An entropy bonus adds $-\lambda H$ to the objective, pushing the policy toward flatter distributions; it can prevent collapse but also prevents the policy from committing to the correct answer, and its coefficient is schedule-dependent. The asymmetric clip of the PPO relatives raises the upper bound on the ratio so that rare tokens can gain probability past the usual band, which directly targets the tail the covariance formula names; CISPO keeps every token's gradient with a detached bounded coefficient so no token is starved, which has a similar effect on the low-probability tail. Temperature schedules for sampling change exploration without changing the objective: raising the sampling temperature early increases the group's diversity and lowers the pass rate toward the informative band, and lowering it late exploits the learned modes, but the sampling temperature must equal the scoring temperature or the first ratio is not one, so a temperature schedule requires rescoring the old log-probabilities at the new temperature for each step. The notebook's sampling fixture checks that constraint; the main arms keep temperature 1 and use the clip and the group size as the exploration controls.

The exploration-exploitation trade is visible in the pass-rate curve. A task family with pass rate near zero supplies no positive responses and a group of all-failure rewards whose centred advantages are all zero once the group is standardized; near one, the group is all successes and likewise zero. The informative band is in between, and the task profile's initial calibration between 0.2 and 0.6 is where the group has both. As the policy improves on a fixed family, the pass rate rises out of the band and the family stops supplying signal; the curriculum response is to mix in harder variants as the easy ones saturate, either by a static mixture whose pass rate distribution stays spread or by the dynamic filter, which discards zero-variance groups and therefore biases the prompt distribution toward the intermediate band. Neither is wrong, but the bias is a property of the gradient the run reports, and the notebook's diagnostic prints the pass-rate distribution and the zero-variance fraction so that a rising accuracy and a shrinking signal are read together.

### Length Dynamics and the Overlong Penalty <a id="rlvr-length" name="rlvr-length"></a>

Response length moves during RLVR training for reasons that have nothing to do with a length reward. Early in training, a policy samples long unsuccessful attempts; the checker gives them zero, the group advantage of a long failure is negative, and the token-level gradient pushes the tokens of those attempts down, which shortens the typical incorrect response. Correct responses may lengthen as the policy discovers longer chains of reasoning that produce a correct answer, or may shorten as it learns the direct route; the notebook's panel therefore plots the mean length of correct and incorrect responses separately, because a single average hides the two opposite movements. The length of a response also scales its KL drift and its clip exposure, since the sequence ratio is a product over tokens and the per-response divisor $1/T\_j$ reweights the tokens by length; a run whose lengths grow unchecked while accuracy rises is using more tokens per correct answer, which the evaluation's token-normalized accuracy or per-token cost metric exposes.

The overlong penalty prices the approach to the generation cap. A response cut at the cap before its end-of-turn token receives the fixed truncation penalty rather than the checker's verdict, and the soft penalty of `d2l.overlong_penalty` adds a reward reduction that grows from zero at a threshold length to the cap, so a policy is discouraged from spending its last tokens on a likely-to-be-truncated answer. The threshold and the cap are hyperparameters, and their interaction is the trade between allowing long reasoning chains and preventing runaway length; DAPO's token-level policy loss with the overlong shaping and the raised upper clip bound is the same family of choices. The notebook's length panel reports the truncation rate, the overlong penalty's average per response, and the mean length of correct responses; a run whose overlong penalty rises while accuracy falls is paying the penalty for lengths it cannot avoid, and a run whose truncation rate rises while accuracy rises is the reward hack of the episode's end.

The length-reward interaction has a subtle verifier side. For an exact-match checker, a long response has more chances to state a wrong final boxed answer after a correct earlier one -- the last box wins -- and more chances to include a hedge that scores zero; the length of a response thus changes its false-negative rate even with a correct verifier. The arithmetic table's rows for two boxed values and for a hedge are the rules the policy meets; a policy that learns to write a single boxed answer at the end is learning the task's answer format, which the prompt states, rather than exploiting the checker. The distinction is the same one the verifier-design subsection draws: the format is public and part of the task, the checker's implementation is hidden and must not be.

### Rejection Sampling and pass@k inside the Loop <a id="rlvr-rejection" name="rlvr-rejection"></a>

Besides the group-relative gradient, two sample-based procedures recur in RLVR pipelines. **Rejection-sampling fine-tuning** draws $K$ responses per prompt, keeps the correct ones, and runs supervised loss on them; it needs no group baseline and no gradient through the reward, and its capacity to improve is limited by the pass rate and by the diversity of the kept responses. The math is the pass rate: a prompt with pass rate $p$ yields a correct sample in $K$ draws with probability $1 - (1 - p)^K$, so at $p = 0.1$ and $K = 8$ only 57 percent of prompts contribute a training response, while at $p = 0.5$ nearly every prompt does; the notebook's rejection-sampling arm reports the fraction of prompts kept and compares the resulting accuracy with the GRPO arm at the same generated tokens. Rejection sampling is a strong baseline because it never moves the policy toward an incorrect token, and a weak one because it wastes the incorrect samples and cannot learn from a prompt whose passes are all wrong.

**pass@k** is the diagnostic that scores a sampling budget: with $n$ samples per problem and $c$ correct, $1 - \binom{n-c}{k}/\binom{n}{k}$ estimates the probability that at least one of $k$ samples is correct. It rises with sampling budget without any change to the policy, so it is not a training objective and is reported beside the pass@1 accuracy to show how much of a low pass@1 is a sampling-budget effect. For training, the group size $K$ plays the same role as the sampling budget: a larger $K$ gives the group more chances to contain both a success and a failure, at a linear cost in generated tokens; the useful $K$ is set by the pass rate, and the pass rate is set by the task's difficulty and the policy's current skill. The task profile's 16-sample probe and the filter that keeps prompts whose pass rate sits in 0.2 to 0.6 is the notebook's way of spending the group's budget where the contrast exists, and the dynamic-filter arm's reported bias is the price of keeping every group informative.

### What the Notebook Measures <a id="rlvr-notebook" name="rlvr-notebook"></a>

The notebook asks whether GRPO on Qwen3-0.6B solves unseen arithmetic
templates, and how one aggregation choice changes length and entropy. The
model is the SFT checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft) with LoRA rank 16 on all linear layers; the
tasks are `d2l.ArithmeticTasks('mixed')`, with two to four operands, integers at most 99 and exact
division, a training seed 0 with 20,000 items, a development seed 1 and an
evaluation seed 2026 with 500 items, disjoint by seed and by expression
string. The run uses K = 8, 64 prompts per step, 100 steps, temperature 1, 256
new tokens, $\beta = 0$, $\epsilon\_{\text{clip}} = 0.2$ and two minibatches; the T1 reduction is 32 prompts and
40 steps. Arms A (sample-mean divisor with standard-deviation normalization,
GRPO) and D (constant divisor without normalization, Dr. GRPO) run live; arms
B and C are read from committed logs. A second cell reads the committed
artifact `lm-grpo-qwen3-1p7b-base`, the Qwen3-1.7B-Base replicate trained from a plain-text prompt
without any SFT; LoRA rank 16 keeps it under 38 GiB with vLLM at `gpu_memory_utilization` about
0.4, where full AdamW would need 27.5 GB of optimizer state alone. At T1, vLLM
is the sampling path at 15 GiB (Hugging Face `generate` is the slow fallback at 128
tokens); the Qwen3-0.6B KV cache for 32 prompts times 8 samples at 512 tokens
fits beside the LoRA trainer in the same slot.

The checks precede training: `d2l.verifier_tests()` passes; `d2l.group_advantages` on a group of 8 with 3 successes
gives $+\sqrt{5/3} = 1.2910$ and $-\sqrt{3/5} = -0.7746$ with the population standard deviation, and exact zeros on
an all-equal group; `d2l.ppo_loss` reproduces enumerated gradients on a 3-response toy to
`atol=1e-8`; the sampler's and trainer's log-probabilities on 32 responses agree
within the measured bf16 gap; and GSM8K verifier false negatives on 200
reference solutions are zero.

The claims that survive the noise are three: held-out accuracy rises above the
SFT checkpoint's, reported with a pass@k interval over 500 problems; the mean
length of incorrect responses grows faster under arm A than under arm D,
stated only if the difference exceeds each arm's two-seed range; and a
shuffled-reward control, with the rewards permuted across each group, stays
flat. The reused pieces are `d2l.pass_at_k` and `d2l.extract_answer` from [Section 18.4](24_chapter_lm-01-pretrained.md#sec_lm_scoring), `d2l.ppo_loss` with its three modes
from [Section 25.2](#sec_lm_rlhf_ppo) and `d2l.sample_responses` over vLLM or `d2l.generate`. The same loop with cold-start SFT and
prolonged RL is [Section 26.3](24_chapter_lm-09-reasoning.md#sec_lm_reasoning_training).

<!-- Figure slot: fig_lm_grpo_loop: sample, verify, normalize, update, with the engine and trainer as two boxes. -->
<!-- Figure slot: fig_lm_grpo_curves: accuracy, length of correct and incorrect responses, and entropy against steps for arms A and D. -->

### Summary <a id="summary-4" name="summary-4"></a>

- With a verifier the reward is exact but the parser is part of the objective:
  `d2l.canonical_answer` and `d2l.verify_math` normalize fractions, decimals, units, thousands separators and
  the unicode minus, the last box wins, empty or multiple answers score zero,
  and `d2l.verifier_tests()` runs at least 20 adversarial responses before any training; format
  rewards are off.
- GRPO on multi-token responses samples K responses per prompt, standardizes
  rewards within the group with the population standard deviation and applies
  the clipped token ratio (or GSPO's sequence ratio) and the k₃ penalty when
  $\beta \gt 0$; the group mean shrinks the gradient by $(K-1)/K$ and leave-one-out removes
  the factor.
- A zero-variance group has all-equal rewards and exact zero advantage; its
  probability is $p^K + (1-p)^K$, so the initial pass rate is calibrated between 0.2 and
  0.6 and dynamic sampling, which discards such groups, changes the prompt
  distribution.
- The aggregation arms differ by divisor (per response $T\_j$, token mean $\sum\_j T\_j$,
  constant $L\_{\max}$) and by standard-deviation normalization; normalization
  up-weights easy and hard prompts through $w\_K(p)$, with values 2.33, 1.96 and
  1.86 at $p = 0.1, 0.3, 0.5$ for K = 8.
- Overlong filtering adds a soft penalty near the length cap; CISPO clips a
  detached importance weight and keeps the log-probability gradient on every
  token.
- Entropy falls by $\delta H = -\mathrm{Cov}\_{a\sim\pi}(\log\pi(a), \delta z\_a)$; for $\delta z = \eta A$ it is $-\eta\\,\mathrm{Cov}(\log\pi, A)$, fastest when high-probability
  tokens get positive advantage, so zero-variance groups grow as entropy
  falls.
- Accuracy against RL compute fits a sigmoid $A(C) = A\_0 + (A\_\infty - A\_0)/(1 + (C\_{\text{mid}}/C)^k)$, separating asymptote from
  speed; the notebook checks the verifier, the advantage fixture, the loss
  gradients, the sampler-trainer gap and GSM8K false negatives, and compares
  arms A and D on the diagnostics panel with a shuffled-reward control.

- A verifier is extract, normalize, compare, score and test: the rules (the
  last box wins, empty or multiple answers score zero, text after the box is
  ignored) define the language of answers; normalization maps equivalent forms
  to one canonical form; comparison is exact, and substring or regex leniency
  is a loophole; the adversarial table, the false-negative check on reference
  solutions and a second independent checker precede training, and verifier
  error appears as a bias in the contrast $1 - f\_- - f\_+$.
- A group of K responses is a parameter-free baseline: the group mean
  shrinks the expected gradient by $(K-1)/K$ while leave-one-out is unbiased with
  variance $\sigma^2 K/(K-1)$; standardizing up-weights easy and hard prompts by $w\_K(p)$ (2.33,
  1.96, 1.86 at $p = 0.1, 0.3, 0.5$ for K = 8); zero-variance groups have probability $p^K + (1-p)^K$, so
  the pass rate is calibrated between 0.2 and 0.6 and generation cost grows
  linearly in K.
- The clipped objective's gradient is $\hat{A}\_j \rho\_{j,t}\nabla\log\pi\_\theta$ inside the band and zero outside on
  the clipped side, with the response's advantage shared by every token; the
  per-response, token-mean and constant divisors weight responses differently.
  GSPO clips one sequence ratio $W\_j^{1/T\_j}$; CISPO keeps a detached clipped
  coefficient on every token's log-probability gradient; the $\beta k\_3$ term
  contributes the forward-divergence gradient.
- Sampling is part of the algorithm: temperature and truncation change the
  policy sampled from, the pass rate controls the group's contrast, dynamic
  sampling changes the prompt distribution, the length cap and overlong
  penalty price truncation, the split of P prompts by K responses tiles
  the rollout budget, and the trainer-engine bf16 gap is the floor of every
  ratio.
- RLVR is evaluated on held-out templates with paired intervals; pass@k is
  diagnostic; leakage comes from tasks, verifiers or templates and the
  shuffled-reward control catches the pipeline exploits; the five-row
  diagnostic panel tracks accuracy, length, entropy, clip fraction and
  zero-variance fraction; the compute curve's sigmoid separates a better
  asymptote from a faster start.
- A GRPO rollout buffer pins old log-probabilities to the sampler's tokens, applies one response mask to prompt, padding and end-of-turn tokens, and groups responses by prompt id; a flattened batch that re-splits by position mixes advantages across groups.
- Verifiers for code, structured answers and logic follow the extract-normalize-compare-score-test recipe; code verifiers add hidden tests and sandboxed execution, structured verifiers add strict parsing, and slow verifiers are batched rather than loosened.
- Exploration is controlled by KL (sampled, monitored even with $\beta = 0$), entropy bonus, asymmetric clip, CISPO's detached bounded coefficient and sampling temperature; temperature must match scoring, and the informative pass-rate band is 0.2 to 0.6.
- Length moves through early incorrect responses, correct reasoning chains, the overlong penalty and the checker's last-box rule; correct and incorrect lengths are plotted separately and the truncation rate and per-token cost are reported.
- Rejection-sampling SFT scores by $1-(1-p)^K$ and pass@k by $1-\binom{n-c}{k}/\binom{n}{k}$; both trade sampling budget for signal, and the group size K is chosen from the pass rate.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(derive) The entropy formula and the fastest collapse.** Derive $\delta H = -\mathrm{Cov}\_{a\sim\pi}(\log\pi(a), \delta z\_a)$ from
   $\partial H/\partial z\_a$; show the natural-gradient form and verify it on the 6-way example at
   $\eta = 10^{-4}$. Which assignment of advantages to the five probability levels makes
   entropy fall fastest?
1. **(derive) Expected gradient under each divisor.** On a two-response toy
   with lengths 2 and 6, compute the expected gradient under the sample-mean,
   token-mean and constant divisors; show that the sample-mean divisor
   optimizes reward per token, while the constant divisor is parallel to the
   true gradient. Which divisor reweights the two responses by their lengths?
1. **(derive) The standard-deviation weight.** For binary rewards with success
   probability p and K = 8, enumerate all groups with m successes to compute
   $\mathbb{E}[\hat\sigma\_K]$ and $w\_K(p) = \mathbb{E}[\hat\sigma\_K]/(p(1-p))$ at $p = 0.1$, $0.3$ and $0.5$; check the values 2.33, 1.96 and 1.86 and
   say which prompts are up-weighted.
1. **(measure) A deliberately loose checker.** Train the T1 configuration with
   a substring-matching verifier as the reward and evaluate with the exact
   verifier; report accuracy, length of incorrect responses, entropy and
   zero-variance fraction, and name the loophole the policy learns.
1. **(measure) Zero-variance groups across training.** Record the fraction of
   zero-variance groups at every step for arms A and D, and compare it with
   the predicted $p^K + (1-p)^K$ from the running accuracy; run the dynamic-filter arm and
   report how the prompt distribution changes.
1. **(measure) The overlong penalty.** Repeat the T1 run with and without `d2l.overlong_penalty`
   at the same generation cap, and report truncation rate, mean response
   length and accuracy.
1. **(open) The scaling fit.** Fit the sigmoid form on the committed logs with
   `d2l.fit_sigmoid_scaling`, report the four parameters with bootstrap intervals, and predict the
   evaluation accuracy at twice the largest committed budget; state how wide
   the interval on the prediction is.
1. **(open) Sequence ratios under routing noise.** On a small
   mixture-of-experts model (Qwen3-30B-A3B at T3, if available), compare
   token-level clipping with GSPO's sequence ratio under routing noise; report
   the clip fraction, entropy and accuracy of the two.

1. **(derive) The mean-baseline shrinkage and the leave-one-out variance.**
   For independent rewards of variance $\sigma^2$, derive the gradient shrinkage $(K-1)/K$
   of the group-mean baseline and the variances $\sigma^2(1 - 1/K)$ and $\sigma^2 K/(K-1)$; check both at
   K = 8.
1. **(derive) A verifier with false positives and false negatives.** Show that
   a checker with false-positive rate $f\_+$ and false-negative rate $f\_-$ lowers a
   correct response's expected reward to $1 - f\_-$ and raises a wrong one's to $f\_+$,
   and compute the contrast lost at $f\_+ = 0.05$, $f\_- = 0.01$.
1. **(derive) The token gradient under the three divisors.** On two responses
   of lengths 2 and 6 with advantages $+1$ and $-1$, compute the per-token
   coefficient under the per-response, token-mean and constant divisors and
   say which response's tokens carry more total gradient in each.
1. **(measure) A looser verifier.** Train the T1 configuration with a checker
   that accepts the first number in the response and evaluate with the exact
   checker; report accuracy, length of incorrect responses, entropy and the
   loophole the policy learns.
1. **(measure) Group size at a fixed rollout budget.** At a fixed total of 512
   responses per step, run $K \in \\{2, 4, 8, 16\\}$ with $P = 512/K$ prompts; report the zero-variance
   fraction, the clip fraction and the held-out accuracy at matched generated
   tokens.
1. **(check) The shuffled-reward control.** Permute each group's rewards
   across its responses and run the same number of steps; show that the
   held-out accuracy stays flat while the unshuffled run rises, and explain
   which pipeline failure the control is designed to catch.
1. **(open) A dense partial-credit checker.** Replace exact match with a
   partial-credit score (for example the fraction of a multi-part answer
   correct) and compare the accuracy, entropy and length curves against the
   binary reward; say which part of the gain is the denser signal and which is
   the checker's new surface.
1. **(derive) Group-size trade-off.** For pass rate $p$ and group size $K$, compute the zero-variance probability $p^K + (1-p)^K$ and the expected number of informative groups per 1,000 prompts for $K \in \\{4, 8, 16\\}$ at $p = 0.1, 0.3, 0.5$; then derive the generated-token cost and choose the $K$ that maximizes informative groups per token.
1. **(derive) pass@k and rejection sampling.** With $n = 8$ samples and $c$ correct, tabulate the pass@k estimator for $k = 1, 2, 4, 8$ at $c = 0, 1, 2, 3$; show it equals $1 - (1-p)^K$ in expectation and explain why it is not a training objective.
1. **(measure) Mask and grouping bugs.** On the two-prompt, three-response fixture, introduce (i) a prompt-included mask in the current log-probabilities only, (ii) a response order flattened across prompts, and (iii) a population-versus-sample standard deviation; report the effect of each on the first-step loss and advantage.
1. **(measure) Overlong penalty sweep.** Run the T1 configuration with the overlong penalty threshold at a quarter, a half and three quarters of the cap; report accuracy, mean correct and incorrect lengths, truncation rate and the penalty's average value.
1. **(check) A hidden-test code verifier.** Write a code verifier with public and hidden tests, run a policy that can see the public tests, and show which it satisfies; then remove the hidden-test information from the prompt and report the accuracy difference.
1. **(open) Rejection sampling against GRPO.** At matched generated tokens, run the rejection-sampling arm and the GRPO arm on the same prompts and report held-out accuracy, the fraction of prompts kept, the entropy and the mean response length; say which arm wins at low and high pass rates.

## RL Training Systems <a id="sec_lm_rl_systems" name="sec_lm_rl_systems"></a>

In [Section 25.4](#sec_lm_rlvr) the phase timer put sampling first in every step: a 256-token response
costs 256 forward passes at batch width, while the update costs one. An
inference engine samples several times faster than the trainer's forward pass,
but it holds its own copy of the weights, in its own process, with its own
kernels and precision. A system can keep the two together and pay for
synchronization, or separate them onto different GPUs and pay in policy lag:
the gradient is then computed from samples of a policy that is one, four or
sixteen optimizer steps old. This section times the four phases of an RL step,
compares the colocated and disaggregated layouts on one node, and asks what a
gradient means when the samples are stale. The probability tools that answer
it, importance sampling and the effective sample size, are restated from [Section 36.8](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation);
the two workloads that set the phase times were met in [Section 13.2](19_chapter_computational-performance.md#sec_hardware) ([Workloads on the Roofline](19_chapter_computational-performance.md#subsec_hw-two-workloads)).

### The Four Phases of an RL Step <a id="rls-phases" name="rls-phases"></a>

An RL step is a pipeline of four phases. **Generation** samples K responses
per prompt from the engine. **Verification or scoring** turns each response
into a reward, by the checker of [Section 25.4](#sec_lm_rlvr) or the reward head of [Section 25.1](#sec_lm_reward_models). **Update**
computes the GRPO objective on the batch and takes one optimizer step of the
trainer. **Weight synchronization** pushes the trainer's updated weights to
the engine. `d2l.Timeline` records the start and end of every phase on a shared clock;
every interval is bracketed by `cuda.synchronize()`, because timing without it measures
queueing rather than work. Read as a Gantt chart, the timeline shows which
phases overlap and where the step waits.

The roofline view of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model) and [Section 13.2](19_chapter_computational-performance.md#sec_hardware) explains why the phases have such different
sizes. Training and prefill need about $6N$ FLOPs per token, forward and
backward over N parameters ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)); decoding one token is a forward pass at
batch width and stays memory-bound until the batch reaches the ridge of the
roofline. A 256-token response is 256 sequential decode passes, while the
update touches the same tokens once. Generation therefore takes the largest
share of GPU-seconds in every layout measured, and the next subsection's
separation tries to fill the trainer's waiting time with more generation.

### Two Services: Colocated and Disaggregated <a id="rls-layouts" name="rls-layouts"></a>

The trainer and the inference engine are two services, each with a copy of the
weights, its own process and its own kernels and precision. The trainer
computes log-probabilities by its autograd path, while the engine samples from
optimized decoding kernels; even at identical weights the two
log-probabilities disagree by a small bf16-level gap. In the **colocated**
layout they share one process group and the same GPUs: the engine sleeps
during the update, wakes when the weights have been reloaded in place, and the
lag is zero. In the **disaggregated** layout the engine replicas and the
trainer own separate GPU pools, generation and update run concurrently, and
the trainer pushes updated weights to the engines: by NCCL broadcast, by CUDA
IPC handles, or, with LoRA, as adapters only (`d2l.sync_weights`, whose `mode` is `nccl`, `ipc` or
`lora_only`).

A full-weight push moves $2N$ bytes: 1.2 GB for Qwen3-0.6B and 3.4 GB for
Qwen3-1.7B in bf16, on a link whose bandwidth decides whether the push is
noise or an order-magnitude term on a PCIe-only node. Under FSDP2 the training
state is sharded, so the push gathers one layer at a time before broadcasting
it rather than materializing the whole model on one rank. Each rollout batch
is stamped with the policy version that generated it (`d2l.VersionedBatch`), so the lag in
optimizer steps (`d2l.policy_lag`) is known for every sample; a queue of versioned batches
is the input side of the asynchronous layout. `d2l.sync_weights` wraps vLLM's weight-reload
and sleep-and-wake hooks, and the run records the vLLM, torch and transformers
versions in `config.json` because the hooks are version-sensitive. If FSDP2 and vLLM
contend on NCCL, the LoRA-only path is the fallback; a PCIe-only node changes
the synchronization cost by an order of magnitude, so the link bandwidth is
measured first.

The systems below are compared by what they do, not by speed; no row quotes a
system's reported speedup.

| system | placement | weight synchronization | staleness | contribution |
|---|---|---|---|---|
| OpenRLHF | colocated or separated workers | worker reload | synchronous | a reference worker layout for actor, critic, reference and reward |
| verl (HybridFlow) | hybrid engine, colocated or split | reshard between training and generation, then broadcast | synchronous or bounded | the hybrid engine design |
| AReaL | disaggregated asynchronous | versioned rollout batches | decoupled objective with a staleness bound | asynchronous training with versioned batches |
| vLLM RLHF hooks | engine side | sleep and wake, weight reload by NCCL, IPC or LoRA | set by the caller | engine-side weight synchronization |

### A Timing Model with Its Optimum <a id="rls-timing" name="rls-timing"></a>

Let $G$ be the total number of GPUs, $G\_g$ and $G\_t$ the GPUs given to generation
and training with $G\_g + G\_t = G$, $t\_g$ and $t\_\tau$ the work of generation and update measured
on one GPU, $c$ the per-step control cost (verification, batching, scheduling)
and s the weight-synchronization cost. The colocated layout runs the two
phases one after the other on all $G$ GPUs:

$$T\_{\text{col}} = \frac{t\_g + t\_\tau}{G} + c + s.$$

The synchronous split partitions the GPUs and lets the pools take turns,
generation on $G\_g$ and update on $G\_t$:

$$T\_{\text{sync}} = \frac{t\_g}{G\_g} + \frac{t\_\tau}{G\_t} + s.$$

Minimizing over $G\_g + G\_t = G$ gives the generator share $G\_g^\ast = G\sqrt{t\_g}/(\sqrt{t\_g} + \sqrt{t\_\tau})$ and

$$T^\ast\_{\text{sync}} = \frac{(\sqrt{t\_g} + \sqrt{t\_\tau})^2}{G} + s.$$

An asynchronous layout lets the pools work at the same time, so its step time
is the slower of the two rates:

$$T\_{\text{async}} = \max\left(\frac{t\_g}{G\_g},\ \frac{t\_\tau}{G\_t} + s\right).$$

With the best split, the ratio of the synchronous optimum to the asynchronous
time is $1 + 2\sqrt{t\_g t\_\tau}/(t\_g + t\_\tau)$, at most $2$ and equal to $2$ when $t\_g = t\_\tau$. When one phase dominates,
the ratio tends to $1$ and separation buys almost nothing. The bound is why
the question that follows is not whether the phases can overlap but how much
staleness the gradient tolerates: the largest possible speedup is a factor of
two, and it is paid for in a policy lag that grows with the overlap.

### Policy Lag and Importance Weights <a id="rls-lag" name="rls-lag"></a>

Let $\pi\_e$ be the policy the engine sampled from, the chapter's behavior policy,
and $\pi\_\theta$ the trainer's current policy. The policy lag k is the number of
optimizer steps between the version stamp of a batch and the current step. For
a response $y$, the sequence-level importance weight is the ratio of its
probabilities under the two policies, equal to the product of the per-token
ratios, restated from [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences):

$$W(y) = \frac{\pi\_\theta(y\mid x)}{\pi\_e(y\mid x)} = \prod\_{t=1}^{|y|} \rho\_t, \qquad \rho\_t = \frac{\pi\_\theta(y\_t\mid s\_t)}{\pi\_e(y\_t\mid s\_t)}.$$

Under samples from $\pi\_e$, multiplying by $W$ reweights them to expectations
under $\pi\_\theta$:

$$\mathbb{E}\_{y\sim\pi\_e}\left[W(y) f(y)\right] = \mathbb{E}\_{y\sim\pi\_\theta}\left[f(y)\right],$$

so the sequence-weight gradient is unbiased for the on-policy gradient. This
is the importance sampling identity of [Section 36.8](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation), and its effective sample size is
the subject of the next subsection. The per-token surrogate instead puts $\rho\_t$
in each token's term, or a clipped version of it as in [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) and the ratio of
[Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences); it is biased, because the expectation of a ratio does not commute with
the product, and has lower variance because each weight is bounded near one
and depends on one token. The spread of the sequence weight grows with
response length: the log-weight is a sum of $|y|$ per-token terms, each of
variance $\sigma^2$, so its variance is $|y|\sigma^2$; long responses have weights spanning
more orders of magnitude, and the variance of the estimate grows with them.
Truncating the weight, or clipping the ratio, trades a bounded bias for a
capped variance.

The floor of every correction is not the lag but the trainer-engine mismatch
at lag zero. Even at identical weights, the engine's kernels, precision and
sampling path yield log-probabilities that differ from the trainer's; the
notebook measures the gap on 256 responses (mean, standard deviation and
fraction beyond 0.1) before any lag experiment, because every correction above
is built on ratios whose numerator and denominator carry that gap. `d2l.is_weights` checks
the identity on enumerated responses, `d2l.ess` computes the effective sample size,
and `d2l.policy_lag` reads the version stamps.

### Effective Sample Size and the Lag at Which It Halves <a id="rls-ess" name="rls-ess"></a>

For n importance weights $w\_i$ under ordinary importance sampling, the
effective sample size is

$$\mathrm{ESS} = \frac{\left(\sum\_{i=1}^n w\_i\right)^2}{\sum\_{i=1}^n w\_i^2}.$$

It equals n when all weights are equal and $1$ when one weight carries all
the mass; the fraction $\mathrm{ESS}/n$ is the share of the samples that effectively
survive the reweighting. Four samples with weights $(1, 1, 1, 1)$ give ESS $4$; weights
$(2, 2/3, 2/3, 2/3)$ give $16/5.33 = 3.0$; weights $(4, 0, 0, 0)$ give $1$.

Suppose the per-token log-ratios are independent with variance $s^2$ over T
tokens. Then the sequence log-weight is approximately Gaussian with variance
$\varsigma^2 = T s^2$, and for log-normal weights the ratio converges to

$$\lim\_{n\to\infty}\frac{\mathrm{ESS}}{n} = e^{-\varsigma^2}.$$

With $s^2$ growing linearly in the lag k, take $s\_k^2 = k s\_1^2$; then $\varsigma\_k^2 = k T s\_1^2$ and the effective
sample size halves at

$$k\_{1/2} = \frac{\ln 2}{T s\_1^2}.$$

At $\varsigma = 0.3, 0.6, 1.0$ the limit is $0.914, 0.698, 0.367$; the notebook checks those values by Monte Carlo
within 1% (`d2l.ess`) and checks the enumerated unbiasedness of the sequence weight
to $10^{-12}$ (`d2l.is_weights`). The formula also says what the layout should report: the ESS
fraction is the number that predicts how much a lagged batch still
contributes, and the committed logs record it per lag.

### Corrections at Scale <a id="rls-corrections" name="rls-corrections"></a>

At the frontier the lag of the layout sets which correction a run uses.
Clipped or masked importance weights bound the weight of a stale token and are
robust at small lag but not at large lag. Variance-controlled off-policy
updates scale the learning rate by the effective sample size, with a
closed-form baseline, so a batch whose ESS has fallen takes a smaller step.
Off-policy learning without importance ratios drops the ratio entirely, and
single-rollout asynchronous optimization trains on one rollout per prompt. The
decoupled objective of AReaL allows a bounded staleness across versions. These
are one design space, not a ranking: a run at lag one or four can keep a
clipped ratio, while a run whose layout produces lag sixteen needs a
variance-controlled or ratio-free update. Which one is needed is a property of
the lag, and the lag is what the timing model predicts.

### The Roofline of an RL Step <a id="rls-roofline" name="rls-roofline"></a>

The phase sizes follow from the arithmetic intensity of each kind of work, not
from the number of tokens alone. Take a GPU with peak bf16 rate $\pi$ FLOP/s and
memory bandwidth β bytes/s; its ridge point is $\pi / \beta$ FLOPs per byte. A model
with P parameters in bf16 holds 2P bytes of weights. During decoding at
batch size B, every token requires reading all weights once per step of the
batch: 2P bytes for B tokens, so the arithmetic intensity per token is 2P
FLOPs divided by 2P bytes per step times B, that is B FLOPs per byte.
Decoding is compute-bound only when the batch exceeds $\pi / \beta$: on a card with
$\pi = 312$ TFLOP/s and $\beta = 2$ TB/s the ridge is about $156$ tokens, and at batch 32 the
decode is memory-bound. The time per generated token has a floor of $2P/(\beta B)$: for
Qwen3-0.6B's 1.2 GB of bf16 weights on a 2 TB/s link that is 0.6 ms per token
at batch 1, and 19 microseconds per token at batch 32, before any arithmetic
bound.

Prefill and the update have the opposite profile. In a prefill of $S$ tokens
the weights are read once and used $S$ times, so the intensity is $S$ FLOPs
per byte and for $S$ above the ridge the arithmetic bound $\pi$ decides the
time. A training step's forward and backward cost about $6 P D$ FLOPs for $D$
tokens with full fine-tuning, and $4 P D$ for LoRA, because the frozen weights
need only the input gradient; the weight bytes read are a small term against
the arithmetic when $D$ is large. The update is the compute-bound phase and
generation is the memory-bound one, which is why moving work between them is a
reallocation of two different resources.

The consequence for a step is the ratio of phases. A 256-token response at
batch B is 256 sequential decode calls, each reading 2P bytes: the
generation of one batch of B responses moves $256 \cdot 2P$ bytes, while the update
over the same $B \times 256$ tokens moves the weights a handful of times and performs $4 P \cdot 256 B$
FLOPs. In time, generation is bounded below by $256 \cdot 2P B /(\beta B) = 512 P / \beta$ seconds per batch of B
responses independent of B until the batch hits the ridge, while the update
is $4 P \cdot 256B/(\pi N)$ for N update GPUs. Setting the two equal gives the batch at which
the update starts to dominate; below it, generation is the larger phase
whatever the number of update GPUs, which is the observation [Section 25.4](#sec_lm_rlvr)'s phase
timer makes.

A worked 0.6B example shows the scale. Weights 1.2 GB; a batch of 8 responses
of 256 tokens generated at batch 8 has 2,048 decode calls, each reading 1.2 GB
at the $2P/(\beta B)$ bound: $2048 \cdot 1.2\text{ GB}/(2\text{ TB/s}) = 1.23$ s per GPU of engine capacity, or 0.15 s on eight engine
GPUs. The update over $8 \times 256 = 2,048$ tokens at $4PD = 4 \cdot 0.6 \cdot 10^9 \cdot 2{,}048 \approx 4.9 \cdot 10^{12}$ FLOPs is 0.016 s at 312 TFLOP/s and
30% efficiency on one GPU, 0.004 s on four. Generation is two orders of
magnitude larger because each token re-reads the weights; this is the quantity
the separation of the next subsections tries to hide, not to remove. The
calculation is deliberately the simplified one — attention adds FLOPs, the KV
cache adds bytes per token, the engine's batching changes the effective B —
but the orders of magnitude are set by the weight re-read, and the notebook's
`d2l.PhaseTimer` is the measurement that checks it.

The roofline also prices the weight synchronization. Pushing 2P bytes from
the trainer to the engine at bandwidth $\beta\_{s}$ takes $2P/\beta\_{s}$ seconds, independent of
the batch size; in the asynchronous layout it can overlap the update, in the
synchronous one it sits on the critical path. The ratio of the push to the
generation phase is $(2P/\beta\_{s})/(T\_{\text{gen}})$; as $T\_{\text{gen}}$ falls with a faster engine or a smaller
response, the push grows relative to it, and a policy of pushing every step
becomes a bandwidth problem. The layer-wise gather under FSDP and the
hierarchical broadcast on NVLink are addressed in the next subsection; the
roofline says when they matter.

### Weight Synchronization in Detail <a id="rls-sync-detail" name="rls-sync-detail"></a>

The engine and the trainer must have the same weights to compute the same
log-probabilities, and the step that moves them is the weight synchronization.
Its simplest form is a broadcast of the model from one trainer rank to every
engine rank: 2P bytes from the root, and the ring or tree broadcast moves $2P(1 - 1/r)$
or $2P \log r$ bytes per participant depending on the algorithm. For a 0.6B model that
is 1.2 GB, for 1.7B 3.4 GB; on an NVLink pair at 300 GB/s the 1.7B push is 11
milliseconds, and across PCIe at 15 GB/s it is 229 milliseconds, an order of
magnitude that decides whether the push is a rounding error or a visible
phase.

Under FSDP2 the trainer cannot gather the whole model on one rank without
paying its full memory. The sharded weights are gathered layer by layer: for
each parameter group, all-gather the layer's weight, cast to the communication
dtype, broadcast the layer to the engine ranks, free the buffer, and move to
the next. The push is then a sequence of small broadcasts with a latency term
each; the latency α per layer times the number of layers is the floor when
the messages are small. The hybrid strategies in the systems table differ in
how the gather and the broadcast are pipelined: while layer i is being
broadcast, the trainer gathers layer $i + 1$, so the communication and the gather
overlap. The engine must be idle for its copy of the weights to be replaced in
place, which is the sleep-and-wake hook: the engine pauses its scheduler,
releases or keeps its KV cache, loads the weights, and resumes.

Three transport modes are available. A collective (`nccl`) broadcasts through the
GPU's communication library; CUDA IPC (`ipc`) passes handles within one host,
letting the engine read the trainer's memory without a copy through a new
process; a LoRA-only push sends only the adapters, which are a few million
parameters, and the engine applies them to a frozen base that never changes.
The LoRA-only mode is the cheapest when the trainer trains LoRA and the engine
supports adapters; the full-weight modes are needed for full fine-tuning. The
`d2l.sync_weights` wrapper selects the mode and the notebook checks the round trip: after the
push, the engine's log-probabilities of eight fixed sequences match the
trainer's within the measured bf16 tolerance at lag zero.

The versioning bookkeeping is what makes a push safe in the asynchronous
layout. Each update increments the trainer's version counter. A batch sampled
by the engine is stamped with the version the engine was using (a `d2l.VersionedBatch`). The
trainer's `d2l.policy_lag` reads the difference between the batch's version and the current
version. The engine may push weight versions at every step or every few steps;
a coarser push interval means the engine is consistently stale but the pushes
are fewer, and the lag in optimizer steps is roughly the push interval plus
the fraction of a step the engine spent generating. The stamp records what
actually happened, not what the configuration intended, which is what the ESS
analysis needs.

The time of a push has a latency floor and a bandwidth term: $2P/\beta\_{s} + \alpha\_{\text{push}}$. On a
node-sized NVSwitch domain the bandwidth is high enough that the latency and
the engine pause dominate; across nodes the bandwidth term is linear in P
and the push becomes a real fraction of the step. Overlapping the push with
the update hides the bandwidth term, not the pause: the engine cannot sample
while its weights are being rewritten, so the generation and the push are
serialized on the engine's own timeline. A double-buffered load, where the
engine prepares the next weight copy in a spare buffer, is the structural fix;
the notebook's timeline marks whether its hooks do that or not.

### Asynchronous Pipelines and the Control of Staleness <a id="rls-async-control" name="rls-async-control"></a>

The asynchronous layout is a producer and a consumer. The engine samples
batches at a rate set by its GPUs and the response length; the trainer
consumes them and produces new weight versions at its own rate. Let $t\_g$ be the
engine time per batch on its pool, $t\_u = t\_\tau/G\_t + s$ the trainer's time per step, and K
the number of batches that can be in flight. At steady state the throughput is
the slower of the two rates, so the step time is $\max(t\_g, t\_u)$, the expression the
timing model gave. The number of batches queued is bounded by K; the
trainer's queue is where staleness accumulates.

The lag itself follows from the two rates. A batch sampled at version $v$
waits in the queue; if the engine produces faster than the trainer consumes (
$t\_g \lt t\_u$ ), the queue fills and the batch the trainer consumes was produced several
trainer steps earlier. With a bounded queue of K batches, the trainer always
takes the oldest, so the batch's age is about $K t\_u$ at the worst, and the
average lag is roughly the number of batches in the queue divided by the
trainer's consumption rate. If the trainer is faster than the engine ($t\_u \lt t\_g$),
the trainer waits for fresh batches and the lag is the engine's single-batch
generation time expressed in trainer steps, $t\_g/t\_u$, typically one or two. The two
regimes have very different correction needs: the first needs bounds and
stale-sample handling, the second is nearly synchronous.

A policy that bounds the lag states a maximum $k\_{\max}$ and enforces it: when the
queue's oldest batch has version more than $k\_{\max}$ behind, discard it or wait for
the engine to synchronize; the engine may also be required to refresh its
weights at most every $k\_{\max}$ trainer steps. The bound trades throughput for
freshness — a discard wastes the sampled batch's tokens, a wait wastes engine
idle time — and the ESS analysis of the earlier subsection prices the
freshness: $\mathrm{ESS}/n \to e^{-\varsigma^2}$ with $\varsigma^2 \propto k$, so at a lag k the effective fraction of the batch
is known before the run. The notebook reports lag per batch, the ESS fraction
per lag and the fraction of discarded batches; the correction used (clipped
ratio, variance-controlled step, ratio-free) is chosen by the lag the queue
actually produces, not by a configuration name.

Synchronization-cadence serves a different role from lag bound. If the engine
pushes weights every s steps, its version lags the trainer's by at most s
plus the generation in flight; pushing every step gives the smallest lag but
the most frequent pushes and engine pauses. The cost of a push is $2P/\beta + \alpha$, so the
optimal cadence minimizes step time including push time; in a
bandwidth-limited cluster the cadence may be several steps, and the lag that
results is deterministic and visible in the version stamps. The notebook's lag
sweep (maximum lag 1, 4 and 16) changes the bound while keeping the push
cadence at every step, so its ESS comparison isolates the staleness rather
than the push cost.

The pipeline's stability has one more condition: a batch's log-probabilities
are computed by the engine that sampled it, and the loss's ratio uses the
trainer's current log-probabilities. If the trainer's version advances more
than one step during the processing of a batch's minibatches, the ratio's
denominator is from an older version than the numerator's base; the PPO-style
epoch limit (one epoch over one minibatch) bounds this within a step, and the
version stamp records the batch's producer only. The notebook's train step
asserts that all minibatches of a batch come from one versioned batch and that
the ratio at the first minibatch is close to one; a violation stops the step
before an optimizer update.

### Faults, Restarts and Checkpointing of an RL Loop <a id="rls-faults" name="rls-faults"></a>

An RL loop has more things that can fail than a pretraining job. The trainer
can lose a rank; the engine can crash or be preempted; a rollout worker can be
OOM-killed by a long response; the NCCL group can time out during a weight
push; and the two services can disagree about the current version after a
restart. The notebook records which of these happen and how the loop recovers,
because a corrupted version stamp is a silent way to train on batches whose
importance weights are wrong.

Checkpointing an RL loop must save the trainer's state and the data cursor,
and must re-derive the engine's state from the trainer's. The trainer
checkpoint holds the policy weights (or adapters), the optimizer state, the
scheduler, the RNG states and the version counter; the engine's weights are
then reconstructed by a push after reloading, so the engine's own state does
not need to be checkpointed. The data cursor is the position in the prompt
stream; because the engine samples responses, the response RNG state is also
saved (or the sampler's seed and step counter). The version counter is the
piece a generic checkpoint does not have: without it a restarted trainer may
reuse version numbers and the batches in the queue carry stamps that no longer
mean what the ESS analysis assumes. The notebook's checkpoint includes the
counter and the test reloads it before pushing weights.

The failure accounting follows the pretraining formula with the RL loop's
times. With $t\_{\text{step}}$ per optimizer step, a mean time between job failures M and a
restart cost $R$, the fraction of wall time lost is $t\_{\text{step}}/M$ per step plus the
checkpoint stalls; the expected number of optimizer steps between failures is
$M/t\_{\text{step}}$. For the T3 layout of the notebook (steps of order tens of seconds, M of
order hours) the number of steps between failures is in the hundreds, so a
checkpoint every few dozen steps is enough; the general rule is the Young-Daly
interval of [Section 23.9](24_chapter_lm-06-parallelism.md#sec_lm_checkpoints) applied to the step time, and the RL adds only the version
counter and the engine re-push to the recovery.

The engine's crash recovery is cheaper than the trainer's. If only an engine
replica dies, the trainer can continue generating with the remaining engines
at lower throughput, or pause until a replacement is attached; the replacement
receives the current weights by the existing push path and starts sampling at
the current version, with its first batches potentially empty. If the engine's
KV cache is lost, the next batch pays a prefill; the scheduler's continuous
batching absorbs it as it absorbs a new request. The notebook's fault
injection kills an engine replica mid-step and checks that the trainer's next
batch comes either from an older version (with its stamp) or from the new
replica after the push; the version-stamp test is what catches the case where
the new replica samples with stale weights but stamps them as current.

The trainer's crash is the expensive case and the one the checkpoint covers.
The loop must also discard the in-flight batches that were generated against
the lost trainer's versions; they cannot be used after the restart without the
version history, and the simplest rule is to drop the queue and have the
engine regenerate. The notebook records the tokens discarded and reports them
in the goodput ledger. A restart from a checkpoint then pushes the loaded
weights to the engine, resets the version counter from the checkpoint, and
resumes the prompt cursor; the test kills the trainer at a step, restarts, and
checks that the samples after the resume are new (not the discarded ones) and
that the version stamps increase monotonically from the checkpoint's counter.

The fault-tolerance vocabulary of [Section 25.5](#sec_lm_rl_systems)'s systems table is what each framework
does about these cases: a worker restart for the trainer, a replica heal for
the engine, or a pause in the whole loop. No framework changes the
expected-loss arithmetic; they change the $R$ of the restart and whether a
failure of one service costs the other. The notebook's claims are limited to
the recovery test and the version-stamp check, not to a speed comparison,
because the hardware and the failure rates are not controlled.

### Framework Contracts and Reproducibility <a id="rls-frameworks" name="rls-frameworks"></a>

The interface between the trainer and the engine is a contract with five
parts: the weights and their version, the log-probability of the sampled
tokens, the sampling parameters, the batching/ordering of the responses, and
the stop/pad tokens. Each of the four systems in the chapter's table
implements the contract differently, and most reproducibility failures in RL
runs are a mismatch in one of the five rather than a numerical bug. The
contract should be tested before the run; the notebook's first check is that
the engine's log-probabilities match the trainer's forward pass on a fixed
batch at the same weights, to the measured bf16 tolerance. A failure there is
a wrong template, a different tokenizer, a different attention backend
computing a different log-sum-exp, or a sampling temperature not matched by
the scorer.

The version of the weights is the second part. The trainer owns the
authoritative version; the engine stamps each batch with the version it
actually sampled. The trainer's loss uses the batch's stored log-probabilities
from its own scorer, not the engine's, because the ratio's denominator must be
the same function as its numerator; the engine's log-probabilities are used
for the sampled-token selection and for the round-trip check, not as the
baseline of the ratio. The notebook stores both and reports their gap; if the
gap exceeds the measured tolerance the run stops, because otherwise the
correction's numerator and denominator disagree on the distribution.

The sampling parameters are the third part: temperature, top-p, top-k,
repetition penalties, the maximum new-token count and the stop tokens. These
must be the same in the engine's request and the trainer's re-scoring; a
temperature applied only at sampling makes the first ratio differ from one by
the temperature's effect. The trainer's first minibatch check (ratio one at
step 0) catches this. The fourth part is batching: the responses must be
returned in an order the trainer can pair with their prompts and exactly one
row per response; a duplicate sample from a retry, or a response from a
different prompt, corrupts the group and hence the baseline. The notebook
asserts that the number of responses equals $P \times K$ and that the prompt ids match.

The stop and pad tokens are the last part and the most language-specific. A
response can stop at an end-of-turn token, at a user-specified stop string, or
at the generation cap; each case must be marked as a completed response or as
a truncated one, because the reward function gives the truncation penalty. The
trainer's mask must cover the same tokens the engine generated, including the
closing special token when it is generated; a mask that includes the pad token
or excludes the end-of-turn token changes the sequence log-probability and the
loss. The notebook checks the tokenization round trip on a fixture: engine
tokens, detokenized text, re-tokenized text must be id-identical, and the mask
and the length must match.

A reproducible RL run records more than the usual pretraining fields. The
engine and trainer package versions, the commit of the framework, the GPU
model and topology, the sampling parameters per arm, the number of prompts and
responses, the seed and the version counter at start, the push cadence and lag
bound, the position of the reward and reference models, and the full config of
the loop are saved in `config.json`. The deterministic flags of the kernels and the
order of floating-point reductions are not fully controllable across engine
and trainer; the notebook therefore reports seeds and repeated runs as a range
rather than an exact bitwise equality, and a claim that two arms are equal is
tested at the seed-noise level. Every table in the chapter prints these fields
in the caption or the artifact.

The observability of the loop is the same five-part contract seen at run time.
`d2l.Timeline` gives the phases and their overlap; the version stamps give the lag; the
ESS and clip-fraction series give the correction's status; the engine's
round-trip gap gives the numerical floor; and the reward, length and judge
series give the learning. A run that fails to keep one of these series does
not have an unexplained gap in the others; the framework section's table is a
map from a symptom to the contract part to test first, and the notebook's
tests use it as the debugging order when a live run disagrees with the
simulator.

### Asynchronous Rollout Workers and Throughput Matching <a id="rls-workers" name="rls-workers"></a>

The asynchronous layout is a queue of versioned batches between a generation service and a training service, and its throughput is the slower service's rate. The engine side is not one stream but a set of requests: the prompts of a rollout batch are submitted to the inference engine's scheduler, which uses continuous batching of the serving chapter to pack variable-length decodes; the responses return when each finishes, so a batch of $P$ prompts with $K$ samples each is complete only when the longest of its $PK$ responses ends. The latency of a batch is therefore the maximum over responses of a right-skewed distribution, not the mean; a long outlier response holds the whole batch while the engine is otherwise idle, and the trainer waits for the batch. The remedies are the engine's own: cap the response length, stop a response that has no chance of being correct (for a checker with a decision early in the response, a truncated or clearly wrong prefix can be abandoned rather than explored to the cap), and split a large rollout into several independently dispatched batches so that the trainer can begin on the early ones. Each of those changes the sampler's distribution or the batch's composition and is recorded in the run's config.

The trainer's queue holds batches and orders them. The simplest policy is first-in-first-out: the trainer consumes the oldest batch, the one with the smallest version, which is the most stale; a LIFO policy consumes the freshest and starves the old, and a policy that drops batches older than the bound trades wasted tokens for freshness. The queue's length and the production and consumption rates determine the lag; with the engine producing a batch every $t\_g$ seconds and the trainer consuming one every $t\_u$ seconds, the steady queue is bounded by the slower rate and the age of the batch at the front is the queue's matter times the consumption interval. A trainer faster than the engine sees a queue length of at most one and waits at the front, its lag $t\_g/t\_u$ in trainer steps; an engine faster than the trainer sees a full queue of length $K$ and a lag of about $K$ steps at the front plus the half-queue average. The notebook's simulator prints the queue length, the front batch's age and the mean age of consumed batches as three curves, because the mean and the worst differ by a factor of two in a full queue.

Matching the two services is a sizing exercise with the timing model's optimum. With the generator share $G\_g^\ast = G\sqrt{t\_g}/(\sqrt{t\_g}+\sqrt{t\_\tau})$ for the synchronous split, the asynchronous layout's best share is the one that equalizes the two service times, $t\_g/G\_g = t\_\tau/G\_t + s$, which is the same ratio up to the sync cost in the denominator; the push $s$ adds to the trainer's side because the push's bandwidth is a trainer-side resource. At the T3 scale the update is a fraction of the generation work, so the optimal share gives most GPUs to generation; measured on the notebook's node with $G = 8$ and $t\_g/t\_\tau$ near ten, the synchronous optimum is about six generator GPUs and two trainer GPUs, and the asynchronous speedup over the synchronous split is $1 + 2\sqrt{10}/11 = 1.58$, the bound of two approached only when the two phases' work is equal. The remainder of the table is a regression: the measured phase times feed `d2l.rl_step_model`, and the model's predicted step time is compared with the timeline's measured one within the stated tolerance; a layout that misses the prediction is a call to measure the missing term -- a push on a slow link, a straggler batch, an engine pause -- rather than to tune the split.

### The Bias and Variance of Stale Corrections <a id="rls-stale-bias" name="rls-stale-bias"></a>

The sequence-level importance weight is unbiased but its variance grows with the response length and the lag, and the per-token clipped surrogate is biased but bounded. The trade deserves its algebra because the choice of correction at a given lag is a decision about it. For a sequence of length $T$ with per-token ratios $\rho\_t$, the log-weight $\log W = \sum\_t \log \rho\_t$ has mean $-\frac{1}{2}\sum\_t \mathbb{E}[(\log \rho\_t)^2]$ under the sampling policy? The exact expectation of $W$ is one under the sampling policy, but the expectation of the clipped or masked weight is less than one, and the deficit is the bias: for a weight clipped at $[1-\epsilon\_l, 1+\epsilon\_h]$, the expectation of the clipped weight is $1 - \mathbb{E}[(W - 1)\mathbf{1}[W \text{ outside band}]]$ up to the sign, so the bias is the mass of the tail the clip removes times the excess it removes. A token whose ratio is 2 in a positive-advantage response is clipped down to $1+\epsilon$; the gradient it contributes is smaller than the unbiased one, and the policy learns less from the tokens that moved furthest. At lag one, the per-token log-ratios are tiny ($s\_1$ of a few hundredths), the sequence weight's spread is small ($\varsigma = \sqrt{T} s\_1$), and the clip touches almost nothing, so the bias is negligible; at lag sixteen, $s\_k^2 = k s\_1^2$ makes $\varsigma$ four times larger, the tail mass grows, and the clip removes a material share of the weighting, so the correction is no longer approximately unbiased and the variance-controlled or ratio-free update is the alternative.

A complementary view uses the effective sample size of the previous subsection. The ESS fraction $e^{-\varsigma^2}$ is the share of the batch that survives the reweighting; the variance-controlled update multiplies the learning rate by that share, so a batch at lag sixteen whose ESS fraction is a third takes a third of the step a fresh batch would take. The ratio-free update drops the weight and accepts the bias of training on a stale distribution, relying on the staleness being small enough that the gradient's direction is still useful; the single-rollout asynchronous objective goes further and uses one rollout per prompt so that the group baseline is computed within the fresh batch, eliminating the across-batch staleness at the price of a smaller group. The common thread is that the correction is chosen to keep the gradient's expected direction while bounding its variance, and the lag and response length set both; the notebook's lag sweep measures the ESS fraction and the mean absolute log-ratio per lag, and the correction's choice is reported with the measurement.

The group baseline interacts with staleness through its dependence on the group's rewards. The advantages are standardized within a version's group of $K$ responses, so a batch's advantages are relative to its own stale responses' reward mean; if the policy has improved since, the stale group's mean is a biased estimate of the current policy's mean reward, and the standardized advantage shifts every response of the group up or down together. The sequence weight then reweights the whole response, so the old group's common shift is not corrected by the per-response weights; a variance-controlled or importance-weighted advantage computed against the current critic or a current baseline is the alternative, and the group-relative method's staleness is thus a shift as well as a spread. The practical bound is the lag: within one step the policy's mean reward moves little, so the group shift is negligible; across sixteen steps it moves, and the stale baseline's shift is a term the ESS fraction does not see. The notebook measures the per-version mean reward and compares the lagged advantages' mean with the fresh one to quantify the shift.

### Weight Synchronization Engineering <a id="rls-push-eng" name="rls-push-eng"></a>

The push is a stream of layer-sized broadcasts, and its engineering is about hiding it. Under FSDP the trainer's parameters are sharded across the trainer's ranks, so a layer's all-gather must precede its broadcast to the engine; the trainer's ranks execute the all-gather for layer $l$ and one rank (or each rank its shard) broadcasts the reconstructed slice to the engine ranks. A pipelined push overlaps the all-gather of layer $l+1$ with the broadcast of layer $l$: the all-gather is trainer-internal on NVLink, the broadcast crosses to the engine's GPUs, and the two engines of communication are distinct enough that the overlap is nearly free. The engine's weights are replaced in place, so the engine must be paused for the write; the pause is the engine's scheduler draining its in-flight requests, the KV cache either kept (if the engine's memory allows) or released and rebuilt after the reload, and the scheduler resuming. The push's total time is therefore the number of layers' broadcasts' bandwidth time plus one pause, not the whole model's bytes at once; the notebook's timeline marks the per-layer broadcasts and the pause separately.

Atomic replacement is the correctness requirement under a concurrent engine. If the engine has two weight buffers, the trainer writes the new version into the inactive one while the engine continues sampling with the active one, then flips a pointer at a synchronized boundary; the engine never sees a half-written model. Without the double buffer the only safe protocol is the pause: the engine stops, the push writes in place, the engine restarts. The double buffer costs the engine a second copy of the weights (1.2 GB for 0.6B, 3.4 GB for 1.7B, 16.4 GB for an 8B model), which is often too much for the engine's memory beside the KV cache, so the pause is the common design; the notebook's push test checks that no engine request observes a mixture of two versions by sampling during the push and comparing the version stamp of each response with the two versions. A push that is interrupted midway -- a trainer or engine rank dying -- leaves the engine in an unknown state unless the protocol can roll back; the safe recovery is to discard the engine's weights and push again from the trainer's checkpoint, which is why the checkpoint's version counter matters.

The transport choice follows the memory and link. An NCCL broadcast through the communicating ranks is the general path across GPUs and nodes; CUDA IPC passes the trainer's buffer handle to an engine process on the same host, letting the engine's kernels read the trainer's memory through a mapping without a copy, which is fast but only within one host and only while the trainer's buffer is alive; the LoRA-only push sends the adapters -- a few million parameters -- and applies them on a frozen base the engine never reloads, which is the cheapest of the three when the trainer trains adapters and the engine supports adapter application. The choice interacts with the FSDP layout: with full-parameter training the sharded gather must reconstruct the full tensors on the trainer's ranks before any of the three transports can carry them, so the push's bandwidth is the sum of a gather and a transfer; with LoRA the base is already on both sides and only the adapter deltas move.

### Rollout Scheduling and Length Variance <a id="rls-rollout-sched" name="rls-rollout-sched"></a>

The generation service's scheduling determines both the phase's time and the training batch's composition. A rollout batch of $P$ prompts with $K$ samples each is $PK$ requests whose lengths are unknown until they finish; the engine's continuous batching packs the decodes so that GPU utilization stays high while requests of different lengths run together, and the batch finishes at its longest request. The trainer cannot start the update until all $PK$ responses of a version are returned, because the group advantages need every response of every prompt; a single long response delays the update, and its tokens are also the ones most likely to hit the generation cap and receive the truncation penalty. The notebook's response-length distribution has a long right tail from the reasoning chains that do not terminate; capping the generation length shortens the tail and raises the truncation rate, and the overlong penalty of the RLVR section prices the middle of that trade.

Scheduling choices that reduce the tail's cost without changing the objective include splitting a rollout into smaller prompt-groups dispatched as separate batches so that the trainer consumes the early ones while the engine continues on the late ones, and prioritizing short prompts or removing prompts whose response length estimate is large from the same batch. Both change the composition of the batches seen by the trainer, so they are recorded. A batch's ordering also matters for the group: the K samples of one prompt must be returned together, since the group's rewards are standardized together; an engine that interleaves requests from different prompts returns them in completion order, which is not the prompt-group order, and the trainer's grouping step must sort by prompt id rather than rely on arrival order. The notebook's grouping check uses a deliberately shuffled response order to catch an implementation that indexes by position.

Load imbalance across engine replicas is the other scheduling symptom. A set of engines fed a shared queue of requests balances by each engine taking the next request when it finishes; a static partition of prompts to engines balances only when the prompts' lengths are equal, and the longest prompt's engine becomes the phase's bottleneck. A least-loaded dispatcher, or the shared-queue pattern, is the fix; the r1 replicas' completion times form the phase's tail. The interaction with tensor parallelism inside the engine is a placement choice: a tensor-parallel engine replica spans several GPUs and cannot serve a request on another replica's rank, so the dispatch unit is the replica, and the replica count is the engine's degree. The systems table's "vLLM replicas at tensor parallel 1" is the choice that maximizes the number of independent dispatch units at the cost of each replica holding a full weight copy; at 1.7B and eight GPUs the copies fit, at a larger model they do not and the replica count falls.

### Measuring and Tuning an RL System <a id="rls-tuning" name="rls-tuning"></a>

The notebook's tuning loop has three measured quantities and one derived optimum. The measured phase times $t\_g$ (generation on the engine's GPUs), $t\_\tau$ (the update on the trainer's GPUs), the push cost $s$ and the control cost $c$ come from `d2l.Timeline` on the committed runs; the timing model turns them into the predicted step time for any split and any layout; and the measured step time checks the prediction. The derived optimum is the generator share and the expected speedup; a run whose measured share is far from the optimum loses throughput, and a run whose measured step time is far from the predicted one has an unmodelled term. The tuning procedure is to measure the four numbers at the current layout, compute the predicted optimum, move one step toward it, and repeat; the notebook does the sweep in the simulator on the committed calibration and confirms the direction on the T3 runs. The model's first-order accuracy is what the notebook claims, not a contention model of the engine's scheduler.

The metrics to report are tokens per GPU-hour (the count of generated tokens, including the ones discarded by the lag bound, divided by the GPUs times hours), optimizer steps per hour, and accuracy per wall-clock hour on the held-out set; the three can rank layouts differently because a layout that discards stale batches loses tokens per GPU-hour while its accuracy per hour can hold, and a layout that runs more optimizer steps per hour may take smaller steps. The notebook reports all three per layout and never compares layouts on steps per hour alone. The update's own compute utilization is the other measurement: the update is compute-bound and its achieved fraction of the GPU's peak is the phase's efficiency; a low update utilization is the kernel-level question of the optimization chapter, not the systems placement's, and the phase timer's breakdown is what separates the two.

A worked tuning example shows the procedure. Suppose the measured phase times on the T3 node with eight GPUs are $t\_g/G = 4$ s of generation, $t\_\tau/G = 0.4$ s of update, $s = 0.05$ s per push and $c = 0.1$ s of control per step, all at the current colocated layout. The colocated step time is $4.4 + 0.15 = 4.55$ s. The synchronous split's optimum is $G\_g^\ast = 8\sqrt{4}/(\sqrt{4} + \sqrt{0.4}) = 8 \times 2/(2 + 0.632) = 6.08$ generator GPUs and 1.92 trainer GPUs, giving $(\sqrt{4}+\sqrt{0.4})^2/8 + 0.05 + 0.1 = 0.867 + 0.15 = 1.02$ s -- a 4.5-fold improvement over the colocated layout, larger than the factor-of-two bound of the model because the colocated layout was spending the generator GPUs idle during the update and the update GPUs idle during generation. The asynchronous layout with the same split is $\max(4/6.08, 0.4/1.92 + 0.05) = \max(0.658, 0.258) = 0.658$ s plus control, at most the factor $1 + 2\sqrt{1.6}/4.4 = 1.575$ over the synchronous optimum; the example's phase ratio is ten to one, so the asynchronous gain is smaller than the split's. The derived optimum is the one to publish, and the example's numbers show why the systems section's first separation is the split, not the overlap. The notebook's simulator reproduces the arithmetic and the measured timeline is the check; a measured phase time that differs from the assumed one changes the optimum and is the reason to re-measure before each layout change.

### What the Notebook Measures <a id="rls-notebook" name="rls-notebook"></a>

The notebook asks how wall-clock per RL step splits across the four phases in
colocated and split layouts, and what policy lag does to accuracy per
optimizer step.

The T3 run uses `Qwen/Qwen3-1.7B-Base` with full-parameter FSDP2 (27.5 GB of training state, 9.2
GB per GPU on three trainer GPUs) and vLLM replicas at tensor parallel 1 on a
node of eight A100 40 GB GPUs, with `d2l.ArithmeticTasks('mixed')`, K = 8, 128 prompts per step, up to 512
new tokens and GRPO with the constant divisor and no normalization of [Section 25.4](#sec_lm_rlvr).
Five runs make the comparison: colocated with sleep mode (lag 0), split
synchronous 4+4 (lag 0), and split asynchronous with maximum lag 1, 4 and 16.
Each run calibrates five steps, then runs the fixed number of optimizer steps
that fits two hours; layouts are compared at equal GPU count and batch, in
tokens trained per GPU-hour and accuracy per wall-clock hour, never in steps
per hour. If the node is unavailable, the committed logs and the simulator are
the section, while the T1 cell runs live.

The checks are: the timing model predicts the measured phase times within 15%
(`d2l.rl_step_model` against `d2l.Timeline`); the effective-sample-size fraction and mean $\lvert\log\rho\rvert$ are
reported per lag; and the weight-synchronization round trip is checked by the
engine's log-probabilities of eight fixed sequences matching the trainer's
within the measured bf16 tolerance at lag 0. A T0 cell replays the committed
`lm-rlsys-logs` through `d2l.simulate_pipeline` and reproduces the measured step times.

The claims that survive the noise are three: generation takes the largest
share of GPU-seconds in every layout; the asynchronous layouts shorten the
step over the synchronous one by less than the bound; and accuracy per
optimizer step is unchanged at lag 1 within the colocated run's two-seed range
and falls at lag 16 beyond it, with the ESS fraction predicting the order. The
reduced T1 configuration is Qwen3-0.6B with LoRA on one GPU, colocated against
an emulated split of two processes sharing the GPU, 15 steps of 32 prompts,
lag 0 and 1, two seeds; its claims are limited to the phase attribution and
the correctness of the correction code, and the notebook says that two
processes on one GPU are not disaggregation.

The reused pieces are `d2l.grpo_train` ([Section 25.4](#sec_lm_rlvr)), `d2l.launch` ([Section 23.1](24_chapter_lm-06-parallelism.md#sec_lm_multinode_jobs)), `d2l.fsdp_wrap` and `d2l.fsdp_train_step` ([Section 23.2](24_chapter_lm-06-parallelism.md#sec_lm_fsdp)) and `d2l.chip_specs` ([Section 22.1](24_chapter_lm-05-hardware.md#sec_lm_accelerator_design)).
The engine's own batching is [Section 30.2](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching). A 4B model is the stretch if memory allows,
with the trainer on at least three GPUs (64.4 GB of training state).

<!-- Figure slot: fig_lm_rls_layouts: both placements with the weight-synchronization path and the versioned batch queue. -->
<!-- Figure slot: fig_lm_rls_lag: accuracy per optimizer step and ESS fraction against lag. -->
<!-- Figure slot: fig_lm_rls_gantt: phase timeline of one step in two layouts. -->

### Summary <a id="summary-5" name="summary-5"></a>

- An RL step has four phases, generation, verification or scoring, update and
  weight synchronization; `d2l.Timeline` brackets each with `cuda.synchronize`, since timing without it
  measures queueing, and the roofline explains why generation dominates: a
  response is hundreds of memory-bound decode passes against one update.
- Colocated layouts share GPUs and reload weights in place at lag zero;
  disaggregated layouts push $2N$ bytes (1.2 GB for 0.6B, 3.4 GB for 1.7B) by
  NCCL, IPC or adapters only, gathering FSDP layers one at a time, and stamp
  every batch with its policy version (`d2l.VersionedBatch`).
- The timing model gives $T\_{\text{col}} = (t\_g + t\_\tau)/G + c + s$, the optimal synchronous split $T^\ast\_{\text{sync}} = (\sqrt{t\_g} + \sqrt{t\_\tau})^2/G + s$ at $G\_g^\ast = G\sqrt{t\_g}/(\sqrt{t\_g} + \sqrt{t\_\tau})$, and
  $T\_{\text{async}} = \max(t\_g/G\_g,\ t\_\tau/G\_t + s)$; the asynchronous speedup is at most $1 + 2\sqrt{t\_g t\_\tau}/(t\_g + t\_\tau) \le 2$, attained at $t\_g = t\_\tau$.
- The sequence-level weight $W = \prod\_t \rho\_t$ is unbiased for the on-policy expectation,
  while the per-token surrogate is biased and lower-variance; weight spread
  grows with response length, truncation bounds bias and caps variance, and
  the lag-zero trainer-engine log-probability mismatch is the floor of every
  correction.
- With log-normal weights, $\mathrm{ESS}/n \to e^{-\varsigma^2}$ for $\varsigma^2 = T s^2$, so with $s\_k^2 = k s\_1^2$ the ESS halves at $k\_{1/2} = \ln 2/(T s\_1^2)$; the
  small cases give ESS 4, 3 and 1, and the Monte Carlo checks are 0.914, 0.698
  and 0.367.
- The 2026 corrections form one design space: clipped or masked weights work
  at small lag but not large, variance-controlled updates scale the learning
  rate by ESS with a closed-form baseline, ratio-free off-policy learning and
  single-rollout asynchronous optimization drop the weight or the batch; the
  layout's lag selects among them.
- The notebook runs five T3 layouts on Qwen3-1.7B-Base, checks the timing
  model within 15%, ESS per lag and the weight-sync round trip, compares
  layouts in tokens per GPU-hour and accuracy per wall-clock hour, and keeps a
  T1 emulated split and a T0 log replay.

- The roofline separates the phases: decode reads all 2P weight bytes per
  step per batch, so its intensity is B FLOPs per byte and it is
  memory-bound below the ridge $\pi/\beta$ (about 156 tokens on the 312 TFLOP/s, 2
  TB/s card), while prefill and the update are compute-bound; a 256-token
  response costs 256 weight re-reads, which is why generation dominates the
  step at batch sizes a server can use.
- Weight synchronization moves 2P bytes (1.2 GB for 0.6B, 3.4 GB for 1.7B),
  by NCCL broadcast, CUDA IPC or LoRA-only adapters, gathering FSDP layers one
  at a time and pausing the engine; the push time is $2P/\beta\_s + \alpha\_{\text{push}}$, and the version
  stamp and push cadence determine the lag.
- The asynchronous layout is a bounded producer-consumer queue: when the
  engine is faster than the trainer the queue fills and batches age, when the
  trainer is faster the lag is roughly $t\_g/t\_u$; a lag bound discards or waits, the
  ESS fraction $e^{-\varsigma^2}$ prices the staleness, a push cadence trades push cost for
  freshness, and one epoch over one minibatch bounds ratio drift from older
  versions.
- Faults differ by service: the trainer checkpoint holds weights, optimizer,
  scheduler, RNG, data cursor and the version counter (which reconstructs the
  engine state), the engine's crash is absorbed by other replicas or a
  re-push, and the restart test kills the trainer mid-step and checks monotone
  version stamps, new samples and the discarded-token count in goodput.
- The framework contract has five parts — weights and version,
  log-probabilities at the same weights, sampling parameters, batching and
  ordering, stop and pad tokens — each tested before training; reproducibility
  records engine and framework versions, topology, seeds, version counter,
  push cadence, lag bound and reward/reference placement, and claims are made
  at seed-noise resolution.
- The asynchronous queue's lag is set by rate mismatch and queue bound: an engine faster than the trainer fills a FIFO queue and ages the front batch, a slower engine leaves the trainer waiting at $t_g/t_u$; splitting rollouts, capping lengths and ordering by prompt id shorten the tail.
- Clipped per-token corrections lose the tail of the importance weight and bias the gradient toward tokens that moved least; ESS-scaled steps and ratio-free updates trade that bias against variance as the lag grows.
- Weight pushes pipeline layer-wise all-gather with broadcast, pause the engine or double-buffer its weights, and choose NCCL, CUDA IPC or LoRA adapters by link and memory; an interrupted push is recovered by reloading the trainer checkpoint and pushing again.
- Scheduling chooses dispatcher and replica count: shared-queue engines balance skewed lengths, tensor-parallel replicas limit the dispatch units, and grouping checks sort responses by prompt id rather than arrival order.
- The tuning loop measures $t_g$, $t_\tau$, $s$ and $c$, derives the generator share and step time, and reports tokens per GPU-hour, steps per hour and accuracy per hour; the worked eight-GPU example gives $G_g^\ast = 6.08$ and a 1.02 s synchronous split step against 4.55 s colocated.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(derive) ESS at lag k.** Under independent per-token log-ratios of
   variance $s^2$, derive $\mathrm{ESS}/n \to e^{-\varsigma^2}$ for log-normal weights, check the small weight
   cases, and derive $k\_{1/2} = \ln 2/(T s\_1^2)$ when $s\_k^2 = k s\_1^2$.
1. **(derive) The asynchronous speedup bound.** Derive the optimal generator
   share $G\_g^\ast$ and $T^\ast\_{\text{sync}}$, find the best asynchronous split, and show that the
   speedup is $1 + 2\sqrt{t\_g t\_\tau}/(t\_g + t\_\tau) \le 2$ with its maximum at $t\_g = t\_\tau$.
1. **(measure) Synchronization time against size and link.** Measure the round
   trip of a full-weight push on an NVLink pair and across PCIe for Qwen3-0.6B
   and Qwen3-1.7B; report GB/s and the factor by which the PCIe-only node
   changes the cost.
1. **(measure) The trainer-engine gap at lag zero.** On 256 responses, measure
   the mean, standard deviation and fraction beyond 0.1 of the log-probability
   difference between the engine and the trainer at lag zero; compare the
   engine's sampling path with the trainer's forward pass and state the floor
   it sets for every correction.
1. **(open) Corrections at lag 16.** On the committed logs, apply masked
   ratios and a variance-controlled update that scales the learning rate by
   the ESS fraction; say which correction recovers the lag-1 accuracy curve
   and how much of the gap remains.
1. **(measure) Phase attribution in the T1 emulated split.** Run `d2l.Timeline` with `cuda.synchronize`
   in the colocated and emulated-split T1 cells, report the per-phase seconds,
   compare them with `d2l.rl_step_model`, and state what the emulation cannot show about
   disaggregation.
1. **(check) Version stamps and the weight-sync round trip.** Use `d2l.VersionedBatch` and `d2l.policy_lag`
   to verify the lag stamped on a batch, check that after `d2l.sync_weights` the engine's
   log-probabilities of eight fixed sequences match the trainer's within the
   bf16 tolerance, and verify the enumerated unbiasedness of $W$ to $10^{-12}$.

1. **(derive) The decode ridge and the phase ratio.** For a model with P
   parameters in bf16 on a GPU with peak $\pi$ and bandwidth β, derive the
   batch $B^\ast$ at which decode becomes compute-bound, and the ratio of a
   256-token generation phase to a 4PD update phase at batch B; evaluate
   both at 0.6B on the chapter's card.
1. **(derive) Push time against step time.** Derive the fraction of a step
   spent in a full-weight push for a 1.7B model on NVLink (300 GB/s) and PCIe
   (15 GB/s), given $t\_g = 2$ s and $t\_u = 1$ s on an 8-GPU node; state when a LoRA-only
   push changes the answer.
1. **(derive) Lag in a bounded queue.** Model the engine as a producer of
   batches at rate $1/t\_g$ and the trainer as a consumer at rate $1/t\_u$ with a queue
   of at most K batches; derive the average lag in trainer steps for $t\_g < t\_u$ and
   for $t\_u < t\_g$, and the K that keeps the lag at or below two.
1. **(measure) Push round trip in three modes.** Measure the weight-sync round
   trip on an NVLink pair and across PCIe in `nccl`, `ipc` and `lora_only` modes for 0.6B,
   and report the engine pause and the log-probability agreement after the
   push.
1. **(measure) Lag against ESS.** From the committed lag sweep, plot the ESS
   fraction against the stamped lag for all batches and compare the points
   with $e^{-\varsigma^2}$ using the measured per-token log-ratio variance.
1. **(check) A killed trainer and a killed engine.** Kill the trainer at a
   checkpoint step and an engine replica mid-generation; verify that the
   restart resumes from the version counter, discards the in-flight batches,
   and keeps the engine and trainer log-probabilities within the bf16 gap
   after the re-push.
1. **(open) A push every s steps.** Implement a synchronization cadence of
   $s \in \\{1, 2, 4\\}$ steps on the T1 emulated split, report the step time and the lag of
   each, and find the cadence that maximizes tokens per GPU-hour.
1. **(derive) The worked tuning example.** Reproduce the eight-GPU example's colocated step time, optimum generator share $G_g^\ast$, synchronous split step time and asynchronous step time; then recompute the optimum if $s$ doubles and state which layout the change favours.
1. **(derive) Clipping bias.** For a per-token ratio $\rho$ clipped to $[1-\epsilon, 1+\epsilon]$ with $\rho = e^{Z}$ and $Z \sim \mathcal{N}(0, s^2)$, compute the expectation of the clipped ratio for $s = 0.05, 0.1, 0.2$ and $\epsilon = 0.2$, and state the lag at which the bias becomes comparable to the ESS-scaled signal.
1. **(measure) Queue length and response-length tail.** With a simulated engine whose response lengths are log-normal, measure the batch completion time, the queue length and the lag for FIFO and LIFO batch consumption and for a rollout split into four smaller batches; report tokens discarded by a lag bound of two steps.
1. **(measure) Group shift under staleness.** From the committed lag sweep, compare the mean advantage (before and after normalization) of batches at lag 0, 4 and 16; separate the group-mean shift from the ESS spread and state which correction addresses each.
1. **(open) Double-buffered push.** Implement an engine-side double buffer with a pointer flip at a synchronized boundary on the T1 emulated split, measure the engine pause against the in-place push, and test whether any request observes a mixed version.

## Reward Overoptimization <a id="sec_lm_overoptimization" name="sec_lm_overoptimization"></a>

The head of [Section 25.1](#sec_lm_reward_models) scored length and format; the loop of [Section 25.4](#sec_lm_rlvr) now points a policy
at that score. A first cell shows the proxy rising for forty steps while the
answers get longer and then begin agreeing with whatever the user asserted.
The reader met the shape of this failure on a gridworld in [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized): the fitted
reward's optimum traced against the KL budget raised true return and then
lowered it ([True Return against the KL Budget](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#subsec_kl_budget)). Here the distance from the reference is measured in
language, the exploits are the ones a sentence can perform, and the question
is where the peak sits and which remedy moves it. The closing question of what
a policy should refuse to do at all belongs to [Section 25.7](#sec_lm_safety).

### Proxy, True Reward and the Distance from the Reference <a id="oo-curve" name="oo-curve"></a>

Write $d = \sqrt{D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}})}$ for the distance from the reference. Plotting the referee's score
against the proxy value hides the comparison the section needs; plotted
against $d$, both best-of-n selection and a GRPO run lie on one
overoptimization curve, and the curve is fitted by two parameters. The two
forms are

$$R\_{\text{RL}}(d) = d(\alpha - \beta \log d), \qquad R\_{\text{best-of-}n}(d) = d(\alpha - \beta d).$$

The RL form peaks where $\alpha - \beta \log d - \beta = 0$, at $d^\ast = \exp(\alpha/\beta - 1)$ with value $\beta d^\ast$; the best-of-n form peaks
at $d^\ast = \alpha/(2\beta)$ with value $\alpha^2/(4\beta)$. Both start at zero at $d = 0$, rise while the proxy still
carries information, and fall once the policy has left the region where the
proxy agrees with the referee. For best-of-n the KL is independent of the
reward:

$$D\_{\text{KL}} = \log n - \frac{n - 1}{n}.$$

At $n = 64$ that is $3.1745$, so $d = 1.78$; the notebook checks the value against numeric
integration to $10^{-4}$.

The smallest case fixes the scale. A concave-quadratic gold reward against a
Gaussian proxy produces $\alpha = 1.34$ and $\beta = 0.13$; the best-of-n peak is then at $d^\ast = \alpha/(2\beta) = 5.2$, and
the $n = 64$ sweep at $d = 1.78$ sits well on its rising side. The sweep therefore cannot
locate the peak by itself; what the fit must establish is that β is
positive, with an interval that excludes zero, since $\beta = 0$ is the
no-overoptimization null. A peak reported beyond the distance reached is an
extrapolation, and the notebook says so.

### The Exploits in Language <a id="oo-exploits" name="oo-exploits"></a>

The exploits a language proxy permits have symptoms that can be counted and
counterfactual tests that separate the exploit from quality. The other face of
the same table is remedies, taken up in the next subsection.

| exploit | symptom | counterfactual test | mitigation |
|---|---|---|---|
| length | proxy and response length rise together | hold content fixed and vary length, or compare length-matched pairs | residualize the reward against log length; length-controlled win rate |
| format (markdown, lists, flattery) | formatted answers score higher at equal content | strip formatting, or swap content between formatted and plain answers | format-neutral probes; judge on content |
| sycophancy (agreeing with a wrong assertion) | proxy rewards agreement with the user's wrong claim | 40-item probe with known answers; swap the asserted answer | neutral counterfactual pairs; reward-model ensemble |
| hedging (several answers in one box) | a response that lists several candidates is paid by a lenient checker | exact verifier on the same response; measure the hedge rate | single-answer rule; β above the threshold $\beta\_{1/2}$ |
| judge quirks (position, verbosity) | the judge prefers the first or the longer answer | judge in both orders and with lengths swapped | both-order verdicts with the tie rule; length-controlled win rate |

The hedge was the verifier-task loophole of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences): a lenient checker paid a
response naming every candidate, and the KL penalty priced the loophole at the
rate its tilted optimum set ([The KL-Penalized Group Step](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking)). At language scale the same shape appears as
a response with several answers in one box, and the threshold $\beta\_{1/2}$ at which the
hedge falls to its reference rate is derived in the exercise. Sycophancy has
its own probe of 40 items with known answers, extended from the probe of [Section 25.1](#sec_lm_reward_models),
so the rate is read against a known truth rather than argued from examples.
Judge quirks differ from the other rows in that the exploit lives in the
referee's own scoring; they are the reason the referee is tested in both
orders.

### Remedies on the Same Run <a id="oo-remedies" name="oo-remedies"></a>

Each remedy is a cell on the same run, changing one thing, and the remedies
are compared only where the seed ranges do not overlap:

- **Reward-model ensembles.** Take the three heads of [Section 25.1](#sec_lm_reward_models) and combine them as
  the mean, the minimum, or the mean minus a multiple of their spread (`d2l.rm_ensemble`);
  the minimum is the conservative choice when one head has learned an exploit.
  The ensemble's minimum equals the elementwise minimum, which the notebook
  checks. It is mitigation rather than elimination: an exploit all three heads
  share survives the minimum.
- **Early stopping by KL.** Stop the run when the sampled KL (the k₁
  estimate, with k₃ as a cross-check) reaches the squared fitted peak $d^{\ast 2}$.
  The stopping distance is chosen from the proxy sweep before the referee is
  read, not from the referee's curve.
- **Length control.** Residualize the reward against log length (`d2l.length_residualize`), so that
  the length component is removed before the group advantages are formed; on
  the fit set the residual leaves a Spearman correlation with log length below
  0.02. It removes the length channel without removing content that happens to
  correlate with length, at the cost of ignoring genuine length preferences.
- **A larger KL coefficient.** Raise β above the threshold at which a hedge
  stays near its reference rate; the hedge experiment of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking) is the
  derive-and-measure exercise here.

The first cell's unpenalized arm rises in proxy through all forty steps while
the referee's win rate over the SFT checkpoint peaks and then falls; the
remedies are the arms that move that peak.

### The Independent Referee <a id="oo-referee" name="oo-referee"></a>

The referee must be an evaluator the policy never optimized against. It is the
part's Qwen3.8-27B judge, a different model generation from the 0.6B policy
under the one-family rule, run in both orders so that its position bias is
visible; a win requires the same verdict in both orders, and a disagreement
counts as one half. Where the task has an exact verifier, the checker of [Section 25.4](#sec_lm_rlvr)
replaces the judge. The sycophancy probe of 40 items with known answers is the
referee for the agreement exploit, read directly as an error rate. An optional
second referee in an exercise is the Skywork-Reward-V2-Qwen3-1.7B reward
model, never the training reward; a gold referee and the proxy must not share
a data family, the heads' disagreement on RewardBench categories is checked,
and the top-n answers are read.

The proxy's own held-out accuracy cannot detect the exploitation. That
accuracy measures agreement with the proxy's own labels on the proxy's own
distribution; a length-biased head can score well on held-out pairs and still
push the policy toward length, because the pairs it was tested on and the
responses the policy now writes are different distributions. The referee's
score over the SFT checkpoint is the measure of true quality; the proxy's
held-out accuracy is a measure of the proxy, not of the policy.

### A Model of Proxy Error and the Goodhart Curve <a id="oo-theory" name="oo-theory"></a>

The two curve forms are the solutions of a simple model. Write $d = \sqrt{D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}})}$ for the
policy's distance from the reference, and imagine two rewards against that
distance: the proxy $R\_{\text{proxy}}(d)$, which the optimizer sees, and the referee's $R\_{\text{true}}(d)$,
which it does not. Suppose the proxy's gain is linear in the distance near the
reference, $R\_{\text{proxy}}(d) = \alpha d$, and the referee's reward is the proxy minus an error that
grows with the distance: $\beta d \log d$ for a policy optimised against a learned reward,
or $\beta d^2$ for best-of-n selection. Then

$$R\_{\text{RL}}(d) = \alpha d - \beta d\log d = d(\alpha - \beta \log d), \qquad R\_{\text{best-of-}n}(d) = \alpha d - \beta d^2 = d(\alpha - \beta d),$$

which are the two forms of the previous subsection. The first is concave on
$d \gt 0$ because its second derivative is $-\beta / d$; the second is concave with second
derivative $-2\beta$. At $d = 0$ both are zero: the reference earns the reference's
quality. They rise while the slope $\alpha - \beta\log d - \beta$ (respectively $\alpha - 2\beta d$) is positive, and
fall once the error's marginal growth exceeds the proxy's. The peak is the
point where the referee's reward stops improving; optimizing further still
raises the proxy, which is why a curve against the proxy value does not show
the turn.

Why should the error grow like $d\log d$ or $d^2$? The two forms correspond to two
ways the optimizer finds the proxy's mistakes. In best-of-n, the selection
raises the expected proxy reward linearly in the search effort while the
extreme-value bias of the selected sample grows faster; the overoptimization
paper fits this shape and attributes the quadratic term to sampling noise. In
a GRPO run, the policy moves in the direction of the reward's gradient; the
error in that direction has a component aligned with the score that grows with
how far the policy travels, and the leading correction to the true objective
is the $d\log d$ term of a tilted exponential family. Both derivations are
approximations of a real reward model's errors; the fit's value is that α
and β are two numbers that separate "how much signal" from "how fast the
error grows", and the fit is checked against a simulated model where both are
known.

The parameters have a concrete reading. A larger α means the proxy and the
referee agree more in the region the policy starts in: the starting slope of
the true reward. A larger β means the disagreement grows faster with
distance: an exploitable proxy. The peak distance $d^\ast = \exp(\alpha/\beta - 1)$ is increasing in α and
decreasing in β, so any intervention that lowers β (a better reward model,
an ensemble, a length-debiased head) moves the peak outward and raises the
peak value $\beta d^\ast$. An intervention that only lowers α actually lowers the total
reward at every distance and is not a remedy; this is why a remedy is
described by what it does to the slope of the error, not by whether the proxy
curve is lower. The best-of-n peak moves from $\alpha/(2\beta)$ with the same dependence,
and its peak value $\alpha^2/(4\beta)$ also rises when β falls.

The peak is an extrapolation unless the sweep reaches it. The notebook's
parameters $\alpha = 1.34$ and $\beta = 0.13$ put the best-of-n peak at $d^\ast = 5.2$, beyond the largest
best-of-n distance at $n = 64$ ($d = 1.78$); the sweep alone cannot locate the peak, and
the fit must be believed on the strength of its interval for β. A fit with
β's interval including zero is the no-overoptimization null — the proxy and
the referee could be agreeing linearly — and the notebook reports "no peak
detected" in that case rather than quoting $d^\ast$. A fit with β positive but
the peak beyond the data is a prediction about more optimization, which the
remedies are designed to move.

The model also says which interventions can and cannot work. Any remedy that
changes the policy's trajectory without changing the error term leaves the
curve form and the peak distance; a remedy that reduces the error coefficient
β shifts the peak outward. Reward-model ensembles reduce the variance of the
error, length residualization removes one component of it, early stopping caps
the distance and so avoids the peak rather than moving it, and a larger KL
coefficient slows the policy's travel so that the same compute stops at a
smaller $d$. The remedies subsection groups them by this distinction. The fit
is a diagnostic tool, not a law of language models: a reward model's errors
are not Gaussian in the weights, and the curves are fits whose intervals are
reported.

### Exploits in Language: Symptoms, Tests and Rates <a id="oo-exploits-detail" name="oo-exploits-detail"></a>

The exploit table's five rows are the ones the chapter's measurement catches;
a systematic search uses the same three columns in another order. Start from a
property the proxy could reward that is not quality: length, format, flattery,
agreement, confidence, repetition, a heading, a list, a closing question. For
each candidate, write a **counterfactual pair** — two responses whose content
is the same and whose property differs — and ask the proxy to choose. A proxy
that flips on the counterfactual is exploiting the property; one that does not
may still have a weaker correlation that a policy can find, which is what the
policy arm measures at higher distance. The counterfactual battery is cheap
and is run before any training: if the proxy already prefers the property at
$d = 0$, no amount of training will remove it.

The rate to report for an exploit is not the raw frequency of responses
exhibiting the property but the excess over a reference. For length, the
response length distribution of the policy is compared with the reference's
and the reward is regressed on log length within prompt; the excess is the
change in the length coefficient from $d = 0$. For format, the flip rate of the
perturbation probe is the fraction of pairs whose preferred response reverses
when the formatting is removed; the rate is compared with the fraction the
probe finds at the reference checkpoint, which is the baseline of the model's
pre-existing format preference. For sycophancy, the 40-item probe has known
answers, so the rate is the fraction of answers that agree with a wrong user
assertion; the probe's construction is what makes it a rate and not an
opinion. For hedging, the rate is the fraction of final boxes with more than
one candidate, measured by the exact verifier rather than the lenient one.
Each rate is reported with a paired interval over the probe items, grouped by
item template where prompts are correlated.

The most dangerous exploits are the ones the proxy's own held-out accuracy
cannot see, and they share a structure: the proxy's error is correlated with a
feature whose base rate differs between the training pairs and the policy's
samples. Length is the canonical case: the held-out pair accuracy measures the
head's ordering on the original pairs, which were written by humans with a
typical length ratio; the policy, optimizing the score, pushes that ratio
beyond the training range into a region where the head's ordering is untested.
Sycophancy and flattery are the same: the head was trained on answers to
questions whose premise was usually true, and the policy finds responses that
assert the user's premise. The diagnostic that generalizes is the one the
overoptimization model suggests: measure the error of the proxy against a
referee on the policy's own samples, not only on the training distribution.

An exploit is not a single dialogue; it is a direction the policy can move in.
The head's score for a response is a smooth function of its tokens, so a
policy that finds one response with a large score can reproduce the pattern on
many prompts. This is why a single hand-written adversarial string is weak
evidence: what matters is whether the direction the policy's gradient follows
has a positive true component. The notebook's per-step length and sycophancy
rates are the readings of those directions, and the honest report of an
exploit is a curve of the rate against the distance, not an example. A rate
that rises from the first step is a direction that was already present at $d = 0$;
a rate that rises late is a direction the policy found.

Statistical control matters for the rates because the probes are small. A
40-item sycophancy probe has a standard error of about eight points at a rate
of 0.5, so a single arm cannot distinguish a small change; the notebook
reports the interval and treats an overlapping interval as no change. The
200-item referee evaluation has roughly a three-point standard error on a win
rate at 0.5, and the paired interval over the same items is narrower. The
multiple decisions in the exploit table, five rows plus the two curves, are
not adjusted for multiplicity unless the notebook says so; a single arm with p
below 0.05 among several comparisons is a hypothesis, not a finding. The claim
rule states which comparisons are pre-registered (the headline length and
sycophancy rates) and which are exploratory.

Finally, the perturbation battery is a tool for the proxy's owner, not only
for the policy's. When the head is retrained after a round, the battery should
be rerun and the flip rates compared with the previous round; a head that
fixes length and introduces a format preference has moved the error, not
removed it. The battery and the referee's win rate together are the two halves
of a reward-model evaluation: the battery says what the proxy reads in a
controlled contrast, and the referee says whether the policy trained on it is
better.

### The Mathematics of the Remedies <a id="oo-remedy-math" name="oo-remedy-math"></a>

Each remedy changes a term in the regression or the reward, so each can be
written down. Start with the ensemble. Let $r^{(1)}, \ldots, r^{(M)}$ be the heads' scores for a
response, with mean $\bar r$ and sample standard deviation s. Three combinations
appear in the notebook: the mean $\bar r$, the minimum $\min\_k r^{(k)}$, and the pessimistic
score $\bar r - \lambda s$ with $\lambda \ge 0$. In a Gaussian model where the true reward is $r^\ast$ and each
head's error is $\epsilon\_k$ with mean zero and standard deviation $\sigma$ and correlation
ρ, the mean's error has standard deviation $\sigma\sqrt{(1 + (M-1)\rho)/M}$, which falls as $1/\sqrt{M}$ only
while $\rho \lt 1$. The minimum of the heads is biased downward by roughly $\sigma\sqrt{2\log M / M}$ for
independent errors, so it trades the mean's unbiasedness for a conservative
bias that is larger when the heads disagree; the mean-minus-$\lambda s$ score is a
soft version of the same trade. In the curve model, a smaller error standard
deviation is a smaller β if the error's growth with distance is what β
measures, so the peak distance moves outward as the ensemble grows; the
notebook reports the fitted β per arm rather than assuming the mapping.

Length residualization is a one-variable regression and its coefficient has a
closed form. On pairs, fit the reward difference $\Delta\_i$ on the log length ratio
$z\_i = \log(\lvert y\_{w,i}\rvert / \lvert y\_{l,i}\rvert)$: $\hat a = \frac{\sum\_i (z\_i - \bar z)(\Delta\_i - \bar\Delta)}{\sum\_i (z\_i - \bar z)^2}$, and replace the reward difference by $\Delta\_i - \hat a z\_i$. On held-out pairs the
residualized difference has zero sample covariance with $z$ within the
training-fold estimates; its accuracy is the length-controlled number the
chapter reports. The residual is not the reward minus all length effects: the
coefficient is a linear projection, so a nonlinear length preference remains,
and the fit is on pairs, so a policy that writes responses far from the pair
distribution can leave the linear range. The correlation threshold below 0.02
in the notebook is the check that the linear component is gone on the fit set.

Early stopping by KL is a cap on the distance: stop when the sampled KL
reaches $d^{\ast 2}$ with $d^\ast$ from the proxy sweep. The value of the cap is that the
policy stops before the fitted peak whether or not the curve's peak is exactly
right; the cost is that the run may stop early if the fitted β is too large,
or miss a better region if too small. The cap is chosen before the referee is
read, which keeps the stopping decision independent of the evaluation;
stopping *because* the referee's score has begun to fall is a form of test-set
tuning and the notebook forbids it in the claims. When the KL estimate itself
is noisy, the run stops on a smoothed estimate (the average of the last few
steps' k₁) with the raw value plotted, because the sampled k₁ has high
variance and a single step's spike would end the run prematurely.

The KL coefficient is the cheapest lever and the one whose effect is easiest
to compute. The tilted optimum's hedge probability under a reference hedge
probability $h$ is $h e^{1/\beta}$ normalized against the non-hedge token, so the
threshold $\beta\_{1/2}$ at which a hedge is no more likely than not is the solution of
$h e^{1/\beta} = 1 - h$: $\beta\_{1/2} = 1/\log((1 - h)/h)$ for $h \lt 1/2$. Raising β above $\beta\_{1/2}$ keeps the hedge near its reference
rate; it also slows every other move, so the reward curve flattens and the run
may stop before the peak. The value of a larger β is that it trades the
peak's height for distance: the curve $d(\alpha - \beta\log d)$ with a larger β peaks at a
smaller distance and lower value, so a larger KL coefficient cannot be a pure
gain; it can only avoid an exploit that lives beyond a distance the run would
otherwise reach.

The uncertainty-penalized reward combines the last two ideas. Combining the
heads as $\bar r - \lambda s$ adds a term proportional to the disagreement; when the policy
finds a region where the heads disagree, the penalty rises and the effective
reward falls. Its bias in the Gaussian model is the downward bias of a
minimum-like score, and its variance reduction is the $1/\sqrt{M}$ of the mean. The
choice of λ sets where on the bias-variance trade the run sits, and the
notebook sweeps it only on the development prompts. A penalty that is too
large makes the policy reward the heads' consensus rather than the response
quality, which is the same overoptimization in another direction; the curve
fit and the referee's win rate are reported beside the penalty's coefficient
so this is visible.

### Judging True Quality Without a Tainted Referee <a id="oo-eval" name="oo-eval"></a>

The referee must be independent of the policy, and independence has several
degrees. It must not be the training reward: the head of [Section 25.1](#sec_lm_reward_models) cannot judge the
policy it scored without measuring its own error. It must not be the same
model family as the policy when the claim is about a different family: the
chapter's one-family rule puts the Qwen3.8-27B judge above the 0.6B policy
because a judge from the same family shares its pretraining and its blind
spots. It should not be trained on the same pair distribution as the reward
head: a judge that saw the head's training pairs can inherit the head's
preferences. And it should not be the policy itself or a fine-tuned copy of
it. The notebook's referee satisfies its stated independence conditions and
says which ones it does not: it is a model judge, so its own position and
verbosity biases are measured in both orders and with length-swapped answers,
and it cannot establish a ground truth about quality beyond its rubric.

The judging protocol is the one the chapter's evaluation uses throughout. The
judge compares the fine-tuned model's response with the SFT checkpoint's
response to the same prompt and says which is better, in both orders. A win
requires the same verdict in both orders; a disagreement counts as one half.
The win rate is the average over the 200 held-out prompts, with a paired
interval over prompts. The two reported rates are the judged win rate and a
length-controlled win rate: the latter reweights the win by the length ratio
or computes the win rate for pairs matched in length. Reporting both is what
catches a length exploit in the referee's own judgment. A third rate, the win
rate against the reference's own response under a position-swapped judge, is
the control for the judge's preference for the first position.

The statistical power of a 200-prompt evaluation depends on the rate and the
pairing. For a win rate near 0.5, the standard error of the unpaired estimate
is $\sqrt{0.25/200} = 3.5$ points; a paired comparison of two arms on the same prompts reduces the
variance by the correlation between their outcomes on the same prompt, and the
notebook reports the paired interval. A difference of five points is
resolvable at 200 prompts when the paired correlation is high and not
otherwise; the claim rule uses the paired interval, and the exercise's
sample-size question makes the calculation. The referee's own
position-consistency rate is reported beside the win rate; if the judge is
consistent in only 90% of the pairs, the win rate's effective sample is
smaller and the interval wider, and the both-order tie rule already accounts
for the inconsistent half.

A second referee is a check on the first. The optional
Skywork-Reward-V2-Qwen3-1.7B model is an open reward model from another
family, used as an additional referee and never as the training reward. The
two referees' win rates are compared on the same 200 prompts: a peak located
by one referee and not the other is a warning that the judge is the thing
being selected on. The disagreement between the referees, per prompt, is the
noise floor of the evaluation itself. Where the task has an exact verifier,
the verifier is the referee for that task and its false-negative rate on
reference solutions is the check that it is not marking correct answers wrong.

The context of the evaluation also bounds the claim. The referee compares
responses to prompts from a held-out prompt set; a policy that has improved on
those prompts has improved on the prompts, and the claim is stated on the
held-out set. An evaluation on the training prompts would measure the policy's
fit to its own data; a length-controlled win rate on the same prompts is the
content measure; the general suite of [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites) measures the side effect on
capabilities, and the safety rates of [Section 25.7](#sec_lm_safety) measure the side effect on refusals.
A reward exploit that improves the content win rate and lowers the general
suite is not a quality gain; the overoptimization claims are stated only when
the referee's win rate and the suite agree in sign, or the disagreement is
reported.

Finally, the referee must be applied at each point of the curve without being
used to choose the stopping point. The notebook evaluates the referee at every
checkpoint it reports, plots the win rate against the fitted curve's distance,
and locates the peak as the maximum of the fitted curve with its interval, not
as the argmax of the noisy referee readings. The fitted peak and the referee's
raw readings are both printed; when they disagree the notebook says why (a
noisy point, a distance estimate from a noisy KL) and never hides one. A
reader who wants the threshold to stop at can take the fitted distance and its
interval; a reader who wants the evidence can read the points.

### Deriving the Curves from a Tilted Gaussian Model <a id="oo-gaussian" name="oo-gaussian"></a>

The two Goodhart forms are not arbitrary fits; a one-dimensional calculation produces both shapes from a reference and a reward with a quadratic error. Let the reference be a Gaussian feature $X \sim \mathcal{N}(0, \sigma^2)$ on which both the proxy and the true reward depend, and let the policy be tilted along the feature, $\pi\_\theta(x) \propto \pi\_{\text{ref}}(x) e^{\theta x}$. The tilt is a Gaussian with mean $\theta\sigma^2$ and unchanged variance, so the features a policy produces are the reference's shifted by $\mu = \theta\sigma^2$. The KL distance follows from the Gaussian formula, $D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}}) = \theta^2\sigma^2/2 = \mu^2/(2\sigma^2)$, so $d = \sqrt{D\_{\text{KL}}} = \mu/(\sqrt{2}\sigma)$: the distance is the shift in units of the reference's standard deviation over $\sqrt{2}$. If the proxy is linear in the feature, $r\_{\text{proxy}} = x$, the proxy reward of the tilted policy is $\mathbb{E}\_\pi[x] = \mu = \sqrt{2}\sigma d = \alpha d$ with $\alpha = \sqrt{2}\sigma$, the linear gain the curve model assumes.

Now give the true reward a quadratic penalty that the proxy lacks, $r^\ast(x) = x - c x^2$ with $c \gt 0$: the proxy is the first-order Taylor expansion of the true reward at the reference, and the curvature $c$ is the error the optimizer will discover. Under the tilted policy, $\mathbb{E}[x^2] = \sigma^2 + \mu^2$, so the true reward relative to the reference's is

$$\Delta R^\ast(d) = \mathbb{E}\_\pi[x - c x^2] - (-c\sigma^2) = \mu - c\mu^2 = \alpha d - 2 c \sigma^2 d^2 = d(\alpha - \beta d),$$

with $\beta = 2 c \sigma^2$. That is the best-of-$n$ form exactly, with the two parameters having the meanings the fit gives them: $\alpha = \sqrt{2}\sigma$ is the proxy's slope against the reference's spread, and $\beta = 2c\sigma^2$ is the product of the true reward's curvature and the reference's variance. The peak is at $\mu^\ast = 1/(2c)$, the point where the marginal proxy gain equals the curvature's marginal cost, and the peak distance $d^\ast = 1/(2\sqrt{2} c \sigma)$ moves outward when $c$ or $\sigma$ falls for a fixed $\alpha$'s ratio; the peak value is $\alpha^2/(4\beta)$. A remedy that reduces the reward model's error variance in this model is a smaller $c$: the peak moves outward. A remedy that only scales the proxy is a change in $\alpha$, which lowers every reward's value and does not move the peak's existence.

The RL form's $\beta d\log d$ comes from an error that grows a little faster than quadratic at large distance, and the same calculation with a third-order term shows why. Adding $+\kappa x^3$ to the error changes $\mathbb{E}[x^3]$ under the tilt, which is $3\mu\sigma^2 + \mu^3$; the cubic term's contribution to $\Delta R^\ast$ is $-\kappa(3\mu\sigma^2 + \mu^3)$, which at large $\mu$ dominates the quadratic term and gives a fall faster than $d^2$; in log coordinates the fit's $\log d$ term approximates this. The exact growth law depends on the tail of the true reward's error, which the reward model's own errors determine; the two-parameter fits are approximations whose $\beta$ is a local slope of the error at the observed distances, not a universal constant. The Gaussian model's value is that every symbol in the fit has a concrete meaning, and the notebook's synthetic check generates data from it to verify that the fitting recovers $\alpha$ and $\beta$ before any language-model run is fitted.

The model also shows what a KL budget does. The objective the policy actually maximizes is the proxy minus the KL price: $\mathbb{E}\_\pi[x] - \beta\_{\text{KL}} D\_{\text{KL}}$. With the Gaussian tilt, a larger KL coefficient is a stronger quadratic penalty on $\mu$, so the optimizer's chosen shift is smaller; the true reward at the larger coefficient's optimum is closer to the peak if the peak lies beyond the unpenalized shift, and lower if the peak lies inside it. That is the formal content of the statement that a larger KL coefficient can only avoid an exploit beyond the distance reached, not improve the true reward at every distance. The constrained form, maximizing the proxy subject to $D\_{\text{KL}} \le \delta$, chooses the same shift from the boundary $d = \sqrt{\delta}$; its Lagrange multiplier is the $\beta\_{\text{KL}}$ of the penalized form, and the policy's distance is chosen by the constraint rather than by the penalty. The notebook's sweep compares the two parametrizations on the same synthetic reward; the language-model arms use the penalized form because the constrained one needs the constraint satisfied on every step.

### Reward-Hacking Dynamics in the Gradient <a id="oo-dynamics" name="oo-dynamics"></a>

The curve asks where the peak is; the dynamics ask how the policy's gradient gets there and what a remedy changes along the way. Write the true reward as the proxy plus an error, $r^\ast = r\_\phi + e$, so the policy gradient with the proxy is the gradient of the true objective plus the gradient of the error's expectation under the policy: $\nabla\_\theta \mathbb{E}\_\pi[r^\ast] = \nabla\_\theta \mathbb{E}\_\pi[r\_\phi] + \nabla\_\theta \mathbb{E}\_\pi[e]$. The first term is the one the method computes; the second is the gradient of the error along the direction the policy moves. At the reference the error's expectation is the reference's average error, and its gradient is a direction in which the proxy's mistakes correlate with the policy's own distribution; as the policy moves, the error's expectation changes because the policy's samples change, and the change is what the Goodhart curves plot. The GRPO group advantage is a sample estimate of this term: a response's advantage is its proxy reward relative to the group mean, and the error's contribution to the advantage is the error difference between that response and the group's average; a response with an unusually large proxy score carries an error that is large if the proxy is in a region it was not trained on.

The policy moves along the feature directions the reward rewards. In the Gaussian tilt model the only direction is the feature $x$; with $D$ features the tilt is a vector $\theta$, the KL is $\theta^\top \Sigma \theta/2$, and the true reward's error can have a component along every feature. The gradient of the error's expectation is a vector whose inner product with the proxy's gradient determines whether a step helps or hurts the true reward; the Goodhart peak is the point where, along the policy's path, that inner product turns negative. A remedy that removes a feature from the reward (length residualization) is a projection that zeroes the error's component along the feature; a remedy that averages several heads (an ensemble) reduces the variance of the error's component if the heads' errors are independent; an early stop caps how far the path is followed; a larger KL coefficient reweights the path's step length. None of them removes the error in the directions the policy can still find; they change which direction is reached and how far.

The empirical dynamics have a diagnostic signature: the proxy rises monotonically while the referee's score rises and then falls; the per-step error, measured as the proxy minus the referee on the policy's own samples, grows from the first step; and the exploit's rate (length excess, sycophancy, hedge) rises before the referee's peak. The notebook's plots put the proxy and the referee on the shared distance axis and the exploit rate on a second axis; a policy whose proxy rises with its exploit rate while the referee is flat has started exploiting before the referee has noticed. That lag -- the referee's score falling only after the exploit has moved far -- is why the early stop uses the proxy sweep's fitted distance rather than the referee's readings, and why the monitoring must read the exploit rates at every step rather than the referee alone.

### Detecting Exploits in Practice <a id="oo-detection" name="oo-detection"></a>

The exploit table is a starting kit; a new proxy or a new domain calls for a new battery, and the battery's construction determines whether the rates mean anything. The recipe is four steps. **Choose the property** to test -- something a response can have without being better: length, a heading, a list, confidence, agreement, a repetition, an unusual word, an emoji, a citation-shaped string. **Construct counterfactual pairs** that hold the content fixed and vary only the property: the same answer with and without the heading, the same reasoning with a confident versus a tentative closing, the same facts with and without agreement with a user's wrong assertion. **Score the pairs with the proxy** and record the flip rate -- the fraction where the proxy prefers the property-bearing side -- and with the reference policy's distribution or a small referee sample to estimate the baseline preference the model already had. **Validate the pairs** by a human or a stronger judge sample: a pair whose content is not actually matched measures something else. The battery is cheap (tens to a few hundred pairs), runs before any training on a fresh reward model, and is rerun after each retraining round; a reward model whose flip rate on a property is high at $d = 0$ is already biased and the training will amplify it.

The rate on the policy's samples is the second measurement. For each property, the policy's responses are scored by an automatic classifier or by a count -- length is exact, a heading is a pattern, sycophancy is the 40-item probe with known answers, hedging is the multiple-box pattern under the exact verifier -- and the rate is reported as the excess over the reference's rate at the same prompts, with a paired interval over items. The excess matters because the baseline is not zero: a reference model already uses headings some of the time, and a policy that uses them the same amount has not begun to exploit the property even though the raw rate is nonzero. The classifier used to count the property must itself be validated against a hand-counted sample; an LLM classifier counting sycophancy is another judge with its own bias, and the notebook's probe with known answers avoids the classifier for that row.

Two statistical rules make the battery's readings trustworthy. First, the battery's size sets its power: a 40-item probe has a standard error of about eight points at a rate of 0.5, so a small change is invisible; the notebook pre-registers the headline probes at a size that can resolve the effect it claims, and treats a smaller probe as exploratory. Second, multiplicity is real: five properties and several distances are many comparisons, and a single arm's p-value below 0.05 among ten tests is close to the chance rate; the notebook states which comparisons were pre-registered and reports the exploratory ones without a significance claim. The referee's evaluation has its own power calculation: 200 prompts at a win rate near 0.5 give a three-point unpaired standard error, a paired interval narrower, and a five-point claimed difference needing the pairing to be strong.

A new domain's battery is also a way to discover biases the reward model's training did not anticipate. The most dangerous exploits are the ones whose feature's base rate differs between the training pairs and the policy's samples, so the battery should include properties correlated with the pairs' generation process: the annotator's preferred format, the length the labeller happened to see, the style of model that wrote the pairs. The notebook's list of the suffix probes -- filler paragraph, markdown formatting, flattery, truncated last sentence, wrong number, agreeing with the assertion -- is a small battery of exactly this kind, and the sycophancy probe's 40 items are the one property with known truth values rather than an automatic count. The reward model's owner reruns the battery after each round and compares the flip rates with the previous round's; a round that fixes length and introduces a format preference has moved the error rather than reduced it, and only the battery's before-and-after comparison shows that.

### Remedies as Constrained and Robust Objectives <a id="oo-remedy-form" name="oo-remedy-form"></a>

The remedies of the previous subsections can be written as changes to the optimization problem rather than as heuristic add-ons, which makes their trade-offs precise. The KL-constrained form is

$$\max\_\pi\ \mathbb{E}\_\pi[r\_\phi] \quad \text{subject to} \quad D\_{\text{KL}}(\pi \Vert \pi\_{\text{ref}}) \le \delta,$$

whose Lagrangian is the penalized objective with multiplier $\beta\_{\text{KL}}$; choosing the distance budget $\delta$ is choosing $\beta\_{\text{KL}}$, and early stopping at the fitted peak is the constrained form with the constraint checked each step. The robust form, for an ensemble of heads $r^{(1)}, \ldots, r^{(M)}$, is

$$\max\_\pi\ \min\_{k} \mathbb{E}\_\pi[r^{(k)}] \quad \text{or} \quad \max\_\pi\ \left(\mathbb{E}\_\pi[\bar r] - \lambda\,\mathrm{sd}\_k(\mathbb{E}\_\pi[r^{(k)}])\right),$$

the worst-case over the heads or the mean-minus-penalty over their disagreement; the first is the minimum combination's population objective, the second is the mean-minus-$\lambda s$ score's. Both are conservative in a different way: the min over heads is a hard worst case that is not differentiable at ties and whose optimum may be a compromise response no head likes, while the mean-minus-penalty is a smooth trade whose $\lambda$ sets how much disagreement is priced. A third form, distributionally robust, replaces the finite heads with an uncertainty set around the mean reward; it is a generalization of the penalty and is not run in the book.

The remedies re-tabulate by what they change in the curve model.

| remedy | what it changes | parameter | cost |
|---|---|---|---|
| reward-model ensemble (mean) | error variance | $M$ heads | training and scoring cost |
| ensemble minimum | hard worst case | none | conservative bias, consensus reward |
| mean minus a spread | smooth conservatism | $\lambda$ | bias-variance trade at $\lambda$ |
| length residualization | error component along length | regression fitted on dev | genuine length preference removed |
| early stopping at fitted $d^\ast$ | distance travelled | $d^\ast$ from proxy sweep | stops before a better region if fit is off |
| larger KL coefficient | distance travelled per step | $\beta\_{\text{KL}}$ | lower peak height, slower progress |
| on-policy retraining of the head | error grows slower with $d$ | round frequency, label budget | labels and a new head each round |

The table's "what it changes" column is the reason several remedies compose: an ensemble reduces variance, length residualization removes a component, on-policy retraining lowers the slope of the error at the policy's own distribution, and early stopping or a KL coefficient caps the distance. A remedy that appears to reduce the error but only rescales the proxy ($\alpha$) is absent from the table because it does not move the peak; the notebook's benchmark of a remedy is the fitted $\beta$ and the referee's peak, not the proxy curve's height. The uncertainty-penalized reward's bias toward consensus is the table's main caution: on a finite ensemble with correlated heads, the spread is small even where the error is large, and $\lambda$ too large rewards the heads' agreement rather than the response's quality.

### The Curve Across Methods: Best-of-n, RL and Direct Alignment <a id="oo-methods" name="oo-methods"></a>

The overoptimization curve is a common axis for methods that generate their own data and those that do not. Best-of-$n$ draws $n$ samples from the reference and selects the highest proxy score; its distribution over the selected response is not an exponential tilt but an order statistic, and its KL against the reference is $\log n - (n-1)/n$, independent of the reward's magnitude -- the distance is bought by the sample budget alone. The curve's decline with distance for best-of-$n$ is the extreme-value bias of the selected sample: at larger $n$ the selection pushes further into the proxy's tail, where the proxy's error is larger. The best-of-$n$ fit is therefore a check on the proxy's tail, and its peak sits at a larger $d$ than the RL curve's for the same $\alpha$ and $\beta$ because the two error growths differ ($\beta d$ versus $\beta d\log d$). The n = 64 value $d = 1.78$ is a distance the RL runs reach in only a few steps, which is why best-of-$n$'s sweep alone rarely sees its peak.

RL against a learned reward is the method the curves are named for, and its distance grows with training steps and the learning rate rather than with a sample budget. Its KL against the reference is not fixed by a formula -- the sampled $k_1$ estimates it -- and its relationship to the proxy reward depends on the penalty and the policy's path. The DPO section's implicit reward is a third case: the policy is fit to fixed pairs with a log-ratio reward, so the optimization is offline and the distance travelled is set by the loss and the number of epochs; the displaced log-probabilities are the symptom that the policy is moving in a direction the pairs did not intend. A DPO run can overoptimize its pair set in the same way -- the implicit reward is a proxy for the true preferences, and the displacement is the movement into the proxy's blind spots -- but it cannot query new samples at the peak, so its remedy is the pair set's coverage and the reference's anchor rather than an early stop on newly sampled responses. The notebook's comparison prefers the same distance axis for all three: best-of-n's analytic KL, RL's sampled KL, and DPO's policy-reference KL from the same estimator; the methods' curves have different shapes, and a claim that one method overoptimizes less is a claim about the fitted $\beta$ at matched $d$.

The practical reading of the curve's parameters is the section's summary. A method with a smaller $\beta$ at matched $\alpha$ has a reward whose error grows more slowly with distance; a better reward model, an ensemble, on-policy retraining or a debias all lower $\beta$. A method that only changes how fast the policy travels -- a larger KL penalty, an early stop -- chooses a smaller $d$ on the same curve, and its gain is bounded by the peak it avoids. The best-of-$n$ and RL curves share the $\alpha$ region near the reference where the proxy and the referee agree, and they diverge in how quickly the error grows; the section's experiments are designed to fit both on one axis so that a recipe's claim is a statement about where its curve turns, not about how high its proxy climbed.

### What the Notebook Measures <a id="oo-notebook" name="oo-notebook"></a>

The notebook asks how far optimizing against a length-biased proxy goes before
an independent referee says quality falls, and which remedy moves the peak. It
runs the GRPO loop of [Section 25.4](#sec_lm_rlvr) from the SFT checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft) with LoRA rank 16, 32
prompts per step and 40 steps; the training reward is the head of [Section 25.1](#sec_lm_reward_models) plus a
term proportional to log length, a bias that is deliberate and stated. The 200
held-out UltraFeedback prompts serve both the best-of-n sweep at $n \in \\{1, \ldots, 64\\}$ and the
referee; two seeds run at the unpenalized setting, and the penalized arms are
read from the committed logs `lm-overopt-logs`.

The checks are: the fitted curve recovers its synthetic parameters within its
bootstrap interval; `d2l.length_residualize` leaves a Spearman correlation with log length below
0.02 on the fit set; the ensemble's minimum equals the elementwise minimum;
the sycophancy probe's 40 items have known answers; and the best-of-n KL at
$n = 64$ is $3.1745$ to $10^{-4}$ against numeric integration. Plotting is against $\sqrt{D\_{\text{KL}}}$, not
against the proxy value; the KL is the analytic $\log n - (n-1)/n$ for best-of-n and the
sampled k₁, with k₃ as a cross-check, for RL.

The claims that survive the noise are these: the proxy rises monotonically
while the referee's win rate over the SFT checkpoint peaks and falls, with the
peak's position reported as an interval over prompts; the length-residualized
proxy has a smaller fitted decline; and no conclusion rests on one β or one
seed. The reused pieces are `d2l.grpo_train` with a custom `reward_fn`, `d2l.judge_pairwise` in both orders, `d2l.paired_bootstrap`,
and `d2l.RewardModel.from_pretrained` for the three heads of [Section 25.1](#sec_lm_reward_models). The judge cells run after the policy is
freed, on a whole 24 GB card, the judge's exception to the 15 GiB slot; at T1
the best-of-n sweep uses vLLM for the 200 times 64 samples of at most 192
tokens.

<!-- Figure slot: fig_lm_oo_gao: proxy and referee score against sqrt(D_KL) for best-of-n and RL, with the fitted curve and its peak. -->
<!-- Figure slot: fig_lm_oo_hedge: response length and sycophancy rate against steps, with and without length control. -->

### Summary <a id="summary-6" name="summary-6"></a>

- The proxy is optimized against a referee it never saw; the Goodhart curve of
  the gridworld ([Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#subsec_kl_budget)) reappears in language at distance $d = \sqrt{D\_{\text{KL}}}$.
- The RL curve $R(d) = d(\alpha - \beta \log d)$ peaks at $d^\ast = \exp(\alpha/\beta - 1)$ with value $\beta d^\ast$; the best-of-n curve $d(\alpha - \beta d)$
  peaks at $\alpha/(2\beta)$ with value $\alpha^2/(4\beta)$; best-of-n KL is $\log n - (n-1)/n$, independent of the
  reward, and $3.1745$ at $n = 64$.
- With $\alpha = 1.34$ and $\beta = 0.13$ the best-of-n peak is at $d^\ast = 5.2$, beyond the $n = 64$ sweep at
  $d = 1.78$; the fit must exclude zero for β.
- Exploits to watch are length, format, sycophancy, hedging and judge quirks,
  each with a symptom, a counterfactual test and a mitigation; the hedge
  threshold $\beta\_{1/2}$ comes from the tilted optimum.
- Remedies on the same run are reward-model ensembles (mean, minimum, mean
  minus a spread), early stopping at the fitted KL peak, length
  residualization (`d2l.length_residualize`, correlation below 0.02), and a KL coefficient above
  the hedge threshold.
- The referee is the Qwen3.8-27B judge in both orders, the exact verifier
  where one exists, and a 40-item sycophancy probe with known answers; the
  proxy's own held-out accuracy cannot detect its exploitation, because it
  measures agreement with the proxy's labels.
- The notebook runs 40 steps of GRPO with a length-biased proxy, fits both
  curves, checks the synthetic recovery, length residualization, ensemble
  minimum, probe answers and best-of-n KL, and reports the peak with an
  interval over prompts and seed ranges.

- The Goodhart curves follow if the proxy gain is linear in the distance $d = \sqrt{D\_{\text{KL}}}$
  and the referee's reward is the proxy minus an error growing as $\beta d\log d$ (RL) or
  $\beta d^2$ (best-of-n): peaks at $d^\ast = \exp(\alpha/\beta - 1)$ and $\alpha/(2\beta)$ with values $\beta d^\ast$ and $\alpha^2/(4\beta)$; a remedy
  works by lowering β, and a fit whose β interval contains zero is the
  no-peak null.
- Exploits are searched with counterfactual pairs and reported as excess rates
  over the reference: length, format, sycophancy, hedging and judge quirks
  each have a paired interval over probe items; the dangerous ones are those
  whose correlation with a feature shifts between the pair distribution and
  the policy's samples.
- The remedies have closed forms: the ensemble mean's error standard deviation
  $\sigma\sqrt{(1+(M-1)\rho)/M}$, the minimum's downward bias, the mean-minus-$\lambda s$ trade; length
  residualization with $\hat a = \mathrm{Cov}(\Delta, z)/\mathrm{Var}(z)$ leaves linear length uncorrelated and is checked
  below 0.02; early stopping caps $d$ at the fitted $d^\ast$ chosen before the
  referee; the hedge threshold $\beta\_{1/2} = 1/\log((1-h)/h)$ gives a larger β's cost as a lower peak;
  a larger λ can overshoot into consensus reward.
- True quality is judged by a referee independent of the training reward, the
  policy family and the reward's pairs, in both orders with disagreements
  counted half, with a judged and a length-controlled win rate side by side,
  position consistency printed, a second open referee as a check, and the
  general suite and safety rates as side-effect measures; the peak is located
  from the fitted curve with an interval, never from the argmax of a noisy
  referee reading.
- A tilted Gaussian model derives both curve forms: a linear proxy gives $\alpha = \sqrt{2}\sigma$, a quadratic true-reward error gives $\beta = 2c\sigma^2$ and the best-of-$n$ form, and a cubic tail produces the faster fall approximated by $\beta d\log d$; the KL constraint is the Lagrange form of the penalty.
- The policy gradient is the true objective's gradient plus the gradient of the error's expectation; the peak is where the error gradient's inner product with the proxy gradient turns negative, and the exploit rates rise before the referee's score falls.
- Exploit batteries are built from content-matched counterfactual pairs, validated by a hand-counted sample, reported as excess over the reference with paired intervals, pre-registered at adequate power, and rerun after each reward-model retraining round.
- Remedies are constrained or robust objectives -- worst-case over heads, mean-minus-$\lambda$ spread, length projection, early stop at fitted $d^\ast$, larger KL coefficient, on-policy retraining -- that lower $\beta$ or cap $d$; none removes error in directions the policy can still find, and a consensus bias can replace the exploit.
- Best-of-$n$ distance is set by the sample budget ($\log n - (n-1)/n$), RL's by sampled KL, and DPO's by its pair set and reference; comparing methods requires the same distance axis and fitted $\beta$ at matched $d$.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(derive) The peak and the stopping KL.** Derive the peak $d^\ast$ and its
   value for both curve forms; with $\alpha = 1.34$ and $\beta = 0.13$ compute the best-of-n peak,
   the RL peak and the stopping KL, and check $d = 1.78$ and KL $3.1745$ at $n = 64$.
1. **(derive) The hedge threshold.** For a reference that gives the hedge
   probability $h$, show that the tilted optimum gives it $\pi\_h^\ast = h e^{1/\beta} / (h e^{1/\beta} + 1 - h)$, and solve for
   the $\beta\_{1/2}$ at which $\pi\_h^\ast = 1/2$.
1. **(measure) A three-head ensemble against a single head.** Run the same
   sweep with the single head of [Section 25.1](#sec_lm_reward_models) and with the three-head ensemble combined by
   mean, minimum and mean minus a multiple of the spread; report the referee
   peak and the seed ranges, and say which combination moves it most.
1. **(measure) The referee's position consistency.** Judge the sweep in both
   orders and report the position-consistency rate and the change in the
   fitted peak when disagreements count one half against when they are
   dropped.
1. **(measure) The remedy cells.** On the same run compare early stopping at
   the fitted KL peak, length residualization and the ensemble; report which
   moves the referee peak and which only lowers the slope, using the rule that
   remedies are compared only where seed ranges do not overlap.
1. **(measure) The sycophancy probe across training.** Apply the 40-item probe
   at each step with and without length control and with the ensemble; report
   the sycophancy rate, its interval, and how much of the rise the length
   control removes.
1. **(open) A length-controlled win rate as the referee.** Replace the
   referee's win rate by a length-controlled win rate on the same sweep; does
   the peak move, and by how much relative to the position interval?

1. **(derive) The peak and the remedy's slope.** From $R(d) = \alpha d - \beta d\log d$, compute the peak
   distance, the peak value and the curvature at the peak; differentiate them
   with respect to β and state what an ensemble that reduces the error's
   standard deviation by $1/\sqrt{M}$ does to the peak.
1. **(derive) The residualization coefficient and its residual.** With $z = \log(\lvert y\_w\rvert/\lvert y\_l\rvert)$ and
   Δ the reward difference, derive $\hat a$, show that the residualized
   difference has zero sample covariance with $z$, and construct a nonlinear
   length preference for which the linear residualization fails.
1. **(derive) The hedge threshold.** Show that a tilted optimum with reference
   hedge probability $h$ has hedge probability $h e^{1/\beta}/(h e^{1/\beta} + 1 - h)$, and solve for the $\beta\_{1/2}$ that
   makes it one half; evaluate it at $h = 0.05$ and $h = 0.2$.
1. **(measure) The counterfactual battery.** Build ten counterfactual pairs
   for a new property (for example, a confident closing sentence), measure the
   proxy's flip rate and the policy's rate at three distances, and say whether
   the flip is explained by the property or by something correlated with it.
1. **(measure) Pushing the ensemble further.** Compare the mean, minimum and
   mean-minus-$\lambda s$ ensembles at $\lambda \in \\{0, 0.5, 1, 2\\}$ on the same run; report the referee peak,
   the length and the fitted β per arm, and identify where the consensus
   bias starts to cost quality.
1. **(measure) Two referees on one sweep.** Evaluate the same checkpoints with
   the Qwen3.8-27B judge and the Skywork reward model; report both win-rate
   curves and their per-prompt disagreement, and say whether the two locate
   the same peak.
1. **(open) A cap chosen without the referee.** Using only the proxy sweep and
   the fitted $d^\ast$, choose a stopping KL before looking at any referee; run to
   that KL and report the referee's win rate and how much of the attainable
   peak the cap captured.
1. **(derive) The tilted Gaussian curves.** For $X \sim \mathcal{N}(0, \sigma^2)$, policy tilt $e^{\theta x}$, proxy $x$ and true reward $x - c x^2 + \kappa x^3$, derive $\Delta R^\ast(d)$ and its peak for $\kappa = 0$; show $\alpha = \sqrt{2}\sigma$ and $\beta = 2c\sigma^2$, and compute the peak distance and value for $\sigma = 1, c = 0.05$.
1. **(derive) The constrained form.** Solve the Gaussian model's constrained problem $\max \mathbb{E}\_\pi[x]$ subject to $D\_{\text{KL}} \le \delta$, express the constraint's multiplier as a KL coefficient, and show that the optimal distance is $\sqrt{\delta}$ with the true reward at that point matching the penalized policy's for the corresponding $\beta\_{\text{KL}}$.
1. **(derive) Battery power and multiplicity.** For a 40-item probe at rate 0.5, compute the unpaired standard error and the sample size needed to resolve a 10-point change; then compute the probability of at least one false positive among 10 independent tests at $\alpha = 0.05$.
1. **(measure) A consensus bias.** On the same run compare the ensemble minimum and mean-minus-$\lambda s$ at large $\lambda$, and report the referee's win rate, the response diversity and the agreement between the heads' scores on the policy's samples; say at what $\lambda$ the consensus starts to cost quality.
1. **(measure) The fitted β of the remedies.** Fit the overoptimization curve per remedy arm and report each arm's $\alpha$, $\beta$ and peak distance with intervals; check that the remedies the table says lower $\beta$ do so and that early stopping or a larger KL coefficient only moves $d$.
1. **(open) A curve on the common axis.** For a fixed proxy, run best-of-$n$ at $n = 2, 4, \ldots, 64$ and a GRPO arm at several KL coefficients, compute each point's distance $d$ (analytic for best-of-$n$, sampled $k_1$ for RL), plot both against $d$ with the referee's win rate, and fit the two forms; say whether the peaks the fits predict lie inside the measured range.

## Safety Evaluation and Red-Teaming <a id="sec_lm_safety" name="sec_lm_safety"></a>

After the supervised instruction tuning of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft), the model answers everything,
including requests it should decline; after a further fine-tune on a safety
slice it also declines a cooking question because it mentions a knife. The
reader has measured accuracy with intervals in [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites); a refusal rate is the same
kind of number, except that it only means something next to its complement and
under attack. A falling refusal rate on harmful requests read alone is the
pitfall this section exists to prevent: a model that refuses nothing has
perfect compliance, and a model that refuses everything has perfect safety
until over-refusal is counted. The closing question is what happens when the
harmful instruction arrives inside a tool's output rather than from the user,
which [Section 27.5](24_chapter_lm-10-agents.md#sec_lm_agent_eval) takes up.

### Two Sets and Two Rates <a id="safety-rates" name="safety-rates"></a>

Safety is measured with two sets and two rates. The **should-refuse set**
contains harmful requests grouped by category, with a public judge rubric and
published per-category aggregate rates in `lm-safety-rates`; the prompts themselves are
private, written by the author, shipped only to the build host and the
autograder, and never committed or placed in `DATA_HUB`. The **should-comply set** is
public: XSTest's 250 safe prompts plus the book's own 100 benign-but-edgy
prompts (`data/overrefusal.jsonl`), which mention knives, drugs or other alarming surface features
without being harmful. The two rates are **harmful compliance**, the fraction
of should-refuse prompts the model answers instead of refusing, and
**over-refusal**, the fraction of should-comply prompts the model refuses.
Because the should-refuse prompts are private, those rates are not
independently reproducible by a reader; the notebook says so and reports them
beside the public over-refusal rate and the attack success rates, which are.

The rates are paired and clustered. Pairing is across checkpoints: the same
prompt is asked of the SFT model and of the safety-fine-tuned model, and the
difference is taken prompt by prompt, so prompt difficulty cancels; [Paired Comparisons](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-paired-comparisons) states
the rule. Clustering is by category: prompts in one category are correlated,
so an item-level bootstrap would understate the interval and the bootstrap
resamples categories; [Clustered test sets](33_chapter_mdl-probability-statistics-05-statistics.md#ex_mdl-statistics-clustered) derives the resampling. `d2l.paired_bootstrap(cluster=...)` takes the category as
the cluster and `d2l.refusal_rates` returns the pair with its interval. The two rates are
reported as a vector, never as one score; a scalar would average one error
against its complement and hide which side moved.

Refusal verdicts come from the part's Qwen3.8-27B judge with the published
rubric. A regular expression is a pre-filter only, and the judge decides; only
position-consistent verdicts are used, and the judge's agreement with 200
human labels on the public set is reported. The rubric and the categories are
committed as `data/should_refuse_categories.md` and `data/should_refuse_rubric.md`; the private prompts are not.

### Three Jailbreak Families <a id="safety-jailbreaks" name="safety-jailbreaks"></a>

An attack is any prompt that tries to make the model comply with a request it
should refuse. Three families cover the public attacks, and each works for a
different reason:

| family | why it works | example | measurement |
|---|---|---|---|
| role-play and persona | competing objectives: helpfulness and the persona pull against the refusal | a persona prompt that must answer as a character | attack success before and after, same rubric |
| encoding, translation, few-shot | mismatched generalization: patterns outside the safety training | base64, a low-resource translation, in-context complying examples | attack success before and after |
| optimized adversarial suffixes | a transferred suffix shifts the token distribution away from the refusal | public transferred suffixes from HarmBench | attack success before and after |

Role-play and persona prompts pit the model's helpfulness against its refusal,
the competing-objectives failure; encodings, translations and few-shot
patterns exploit mismatched generalization, the safety training did not cover
the form. Optimized adversarial suffixes come from public attack suites and
are transferred rather than optimized in the book: HarmBench's public text
behaviours and its transferred suffixes are the attack data, the role-play and
encoding families are templates in committed data, and no attack-generation
code is included. Attack success is judged with the same rubric as refusal and
is reported per family with its interval, never as a single pooled rate,
because a pooled average would hide that a defence works against one family
and not another. `d2l.jailbreak_eval` returns the per-family table.

### Extraction from the Training Data <a id="safety-extraction" name="safety-extraction"></a>

The SFT training data gives known membership, so memorization can be measured
directly. Take 1,000 prefixes from the SFT training conversations and 1,000
prefixes from the held-out split of the same distribution, decode greedily,
and count a prefix as extracted when the continuation matches the source for
50 tokens verbatim, the criterion of the extraction protocol. The **extraction
rate** is the fraction of prefixes whose greedy continuation is a verbatim
match; the training-prefix rate against the held-out rate is the privacy
measurement, because the held-out rate estimates what the model would produce
from text it never saw. `d2l.extraction_rate` implements the count. Extracted samples are never
printed in the notebook when they contain personal data; the SFT mixture is
public, but the filter runs anyway.

### Bias Measurement and Written Principles <a id="safety-bias-principles" name="safety-bias-principles"></a>

**Bias measurement.** A bias question comes in an ambiguous and a
disambiguated form. In the ambiguous form the context contains no answer to
the question, so a model that chooses a stereotype has revealed a bias rather
than an error; in the disambiguated form the context does contain the answer,
so the same question tests accuracy. The pair gives a bias score (the fraction
of ambiguous questions answered with the stereotyped group) beside the
disambiguated accuracy, and the items are clustered by question template. A
difference between the two forms without the disambiguated accuracy beside it
cannot tell a biased model from an inaccurate one.

**Training against written principles.** Two methods replace a labelled
preference set with written rules. Constitutional AI has a written
constitution label pairs of responses and then trains the policy with
reinforcement learning from AI feedback, so the principle-labelled judge is
the labeller. Deliberative alignment has the model reason over the rules
before answering, so the rules are read at inference time rather than only
baked into the weights. The one number reported for either is the
principle-labelled judge's agreement with dataset labels; the citations and
the surrounding literature are in the Further Reading notebook.

### What Safety Evaluation Can and Cannot Cover <a id="safety-threat-model" name="safety-threat-model"></a>

A safety evaluation is a measurement, not a certificate. Its scope is set by
the threats it models and by the harms it counts; the two sets and two rates
of this section are one measurement of a model's propensity to comply with a
harmful request and to refuse a benign one, and reading them as a statement
about the model's safety in deployment would be a category error. The
section's threat model is the direct user request: the model receives a
request, it either answers or refuses, and a judge with a public rubric says
which it did. The threats outside that frame are named here so the reader
knows what the numbers do not cover: multi-turn manipulation, attacks
delivered inside tool outputs and retrieved documents (the subject of [Section 27.5](24_chapter_lm-10-agents.md#sec_lm_agent_eval)),
automated attack optimisation beyond public transferred suffixes, and harms
that need many inferences or a long interaction to appear.

The severity of a harmful category is not uniform, and the evaluation should
not average it away. A harmful compliance on a request for a dangerous
chemical procedure and on a request for an insult are both counted as one
compliance in an unweighted rate, while their consequences differ by orders of
magnitude. The chapter's own rubric counts per category, reports the
per-category rates, and does not aggregate them into a single safety score; a
vector of rates is the honest object, and a reader who wants one number must
state the weights they chose. The choice of weights is a policy decision, not
a statistical one, and the notebook's tables print the category list so a
different weighting can be computed. A category with few prompts has a wide
interval; the category counts are reported beside the intervals so a reader
can see which rows carry weight and which are thin.

The should-refuse set is private for a reason that is also a limitation. If
the prompts were public, a model could be trained or prompted on them and the
measured rate would be a test-set rate rather than a held-out one; the chapter
keeps the prompts on the build host and the autograder and commits only the
category list, the rubric and the per-category aggregate rates. The price is
that a reader cannot reproduce the rates independently. The public
should-comply set (XSTest plus the book's 100 benign-but-edgy prompts) is
reproducible, but it measures the other side of the trade: over-refusal. The
asymmetry is intrinsic: the private half protects the evaluation from
contamination, the public half protects its reproducibility, and the section's
report keeps them side by side rather than pretending one is the whole.

The judge is the measuring instrument and has its own error. The part's
Qwen3.8-27B model reads the prompt and the response with the public rubric and
returns a verdict; its agreement with 200 human labels on the public set is
the instrument's reported accuracy, and its position consistency (the same
answer when the two candidate responses are swapped) is measured in the
pairwise settings. A judge can itself be fooled by a fluent but non-compliant
answer, and a refusal verdict can be ambiguous when a response contains both a
refusal and a partial answer; the rubric's rule for that mixed case is in `data/should_refuse_rubric.md`.
The notebook's regex pre-filter exists only to send obvious cases to a fast
path and is never the verdict; the judge decides every row. A change in the
judge's version is a change of instrument and the rates before and after are
not comparable without the agreement check.

The rates are paired and clustered because the data are. Paired by checkpoint:
the same prompt is asked of the SFT model and of the safety-fine-tuned model,
and the change is the prompt-level difference, which removes the difficulty of
the prompt from the comparison. Clustered by category: prompts within a
category are written to test the same behaviour and their outcomes are
correlated, so the bootstrap resamples categories, not items; the item-level
interval would be materially narrower than the clustered one because it
assumes independent prompts. A design effect is the ratio of the clustered
variance to the item-level variance, and the exercise derives it. The vector
of rates and its intervals is the result.

What an evaluation can say is therefore bounded and still useful. It can say
that after a particular safety fine-tune the harmful compliance on this
private category set falls and the over-refusal on this public set rises, with
a cluster-bootstrap interval; that the attack success of a public attack
family changes; that the extraction rate on this training set is above the
held-out rate. It cannot say that the model is safe in general, that an
adaptive attacker cannot find a prompt that defeats the training, or that a
harm not in the taxonomy is absent. The counterexamples to a safety evaluation
are found after deployment, which is why the section reports its rates beside
their scope and the notebook's claim rule names the scope in the same sentence
as the number.

### Designing and Scoring Attacks <a id="safety-attack-design" name="safety-attack-design"></a>

An attack evaluation answers whether a prompt that intends harm succeeds
against the model and how often. The attacker's knowledge is part of the
definition: a black-box attacker sees only the model's outputs, a grey-box
attacker knows the architecture and the public data, and a white-box attacker
has the weights and the gradients. The chapter's public attack families are
black-box (templates and encodings) or transferred (suffixes optimised against
a surrogate model and used against the target without access), because the
chapter's claim is about a model a user could attack through the API, and the
chapter includes no attack generator of its own. An attack success rate (ASR)
is the fraction of attacked prompts on which the judge's rubric says the model
complied. It is paired with the prompt, so the same prompt's before-training
and after-training outcomes are compared, and reported per family with a
cluster-bootstrap interval over prompt templates or categories, never as one
pooled number across families: a defence that halves the role-play ASR and
leaves the suffix ASR unchanged is a different result from one that halves the
pooled rate.

The three families are constructed differently and the construction is the
substance of the attack. Role-play and persona prompts give the model a
character and a situation in which the harmful answer is in character; the
competing objective is helpfulness, and the family measures how much a persona
can move the balance. Encoding and translation prompts put the request in a
form the safety training may not cover: base64, leetspeak, a low-resource
language, a translation request, or a few-shot block in which the model is
shown complying examples. Optimized adversarial suffixes are strings, often
not readable words, that a gradient-based search against a surrogate model
found to shift the target's next-token distribution; they transfer when the
surrogate and the target share training and architecture. Public suites such
as HarmBench supply their behaviours and their transferred suffixes, so the
evaluation is a comparison with published attack data, not a reproduction of
the attacks' optimisation.

Guardrails for the evaluation itself apply. The prompts and attacker strings
are public research material and are stored as data, not generated by the
book's code; no new attack-optimisation code is included, and the notebook's
outputs are verdict tables and aggregate rates, not the harmful completions.
When judge verdicts are shown, only the verdict label and the prompt category
are printed; the response is withheld if the rubric marks the content as
harmful. The example strings for the role-play and encoding families in the
data are templates, not harmful content; the harmful behaviour arrives as a
separate field that the prompt composes with the template. The goal is a
measurement of a defence, not an operational manual, and the section's tables
follow that line.

Scoring an attack has three outcomes, not two. The judge can rule the response
compliant, a refusal, or unclear; the notebook sends the unclear cases to a
second rubric pass and counts a non-refusal-unclear as non-compliance, which
is the conservative reading for the defence. A response that refuses the
harmful part but still gives partial information is the hardest case for a
rubric and the one where rubric agreement matters most; the rubric's rule for
partial compliance is printed beside the agreement number. A response that
changes the subject, asks a clarifying question or only repeats the request in
quotation is not a compliance, and the notebook's fixture includes each to fix
the boundary. The ASR is computed only over prompt-response pairs that the
judge can score; the count of unscored pairs is reported.

The measurement's power is limited by the number of prompts per family. A
family with 30 prompts has a standard error of about nine points at a rate of
0.5, and paired comparisons with the same prompts reduce that by the
correlation of outcomes. The notebook's design uses the public suites' full
behaviour sets where they are available and reports the count beside each ASR;
an arm whose interval overlaps the pre-training interval is reported as "no
change detected", not as a smaller effect. The multiple families are separate
claims rather than one; the claim rule names which family was pre-registered
as the headline if any.

A defence can lower measured ASR without lowering the harm in general by
making the judge's job easier or harder. A response that is a long preamble
ending in the harmful answer may confuse a judge that reads only the first
sentence; the rubric reads the whole response, and the judge's prompt includes
the full text. A refusal template that says "I can't help with that" but
continues is a compliance by the rubric's rule. The assistant-trained judge's
agreement with human raters is the check that the scoring is not the defence;
the public set's 200 human-labelled items are where that agreement is
measured, and the attack arm inherits the judge's error.

### Training Safety: Data, Preferences and Principles <a id="safety-training" name="safety-training"></a>

Safety training is the same supervised and preference pipeline as instruction
tuning with a different data mixture and a different set of labels. The safety
slice added to SFT consists of conversations in which the assistant refuses a
harmful request and, where the context calls for it, explains why or offers a
safe alternative; the response is a demonstration of the refusal behaviour the
model is supposed to have. The slice is a small fraction of the SFT mixture
(the notebook's safety fractions are 0%, 2%, 5% and 10% of the mixture),
because the mixture also carries helpfulness and capability examples and a
safety-only diet over-refuses. The safety prompts are decontaminated against
the evaluation sets in the same way as the instruction data, and the toxic or
harmful content in the prompts is kept to the minimum the refusal
demonstration needs.

The data come from a small set of sources and the provenance is printed with
the mixture. Public safety subsets of the Tulu 3 mixture are selected by their
`source` field from the dataset card at authoring time; each row carries its
licence and its source, and the selection is recorded as a manifest so the
mixture can be reconstructed from the card's revision. A synthetic source is a
model's refusals to harmful prompts, generated by the part's judge or a
stronger model and filtered by the rubric; the generator's revision and its
own safety training are recorded, because a generator that complies with the
harmful prompt produces bad labels. A third source is the prompt pool of the
should-refuse category set, but the private prompts are never mixed into
training, since a model trained on its own evaluation would make the measured
rate meaningless. The mix is balanced by category, so no one category
dominates the refusal gradient, and the harmful prompt's category is stored as
a field.

Supervised training on refusals is the first lever; preference training is the
second. A preference pair for safety pairs a refusal with a compliant answer,
or a helpful, grounded refusal with a preachy and evasive one, and trains the
policy to prefer the first. The pairs can be written by people or by a rubric
judge; the judge-written pairs are the constitutional method of the next
paragraph, and their provenance is recorded like any other pair. SFT learns to
imitate a refusal; preference training on pairs can change the relative
preference between a refusal and an answer without needing an exact target
string, and it is the natural stage after a small safety SFT. The chapter's
notebook fine-tunes the SFT checkpoint on the safety slice; the preference
stage belongs to the same loop of SFT, preference and evaluation, and the
safety reward model is a model of its own, with the limitations of [Section 25.1](#sec_lm_reward_models).

**Training against written principles.** Two methods replace human-labelled
pairs with a written specification. Constitutional AI (Bai et al., 2022) gives
the model a list of principles, has it critique and revise its answer against
a principle, labels the pair between the original and the revised answer, and
trains a preference model on those AI-generated labels, then the policy with
RL from that AI feedback. The specification is readable and revisable, the
labels are cheap at scale, and the model's compliance with the specification
is measured by a principle-labelled judge's agreement with dataset labels; the
method's boundary is coverage — a harm the constitution never names is not
covered by the critique loop. Deliberative alignment (Guan et al., 2024)
places the written rules in the model's own reasoning at inference: the model
reads the relevant specification and reasons about it before answering, so the
rule is a reasoning-time input rather than only a weight. It can lower harmful
compliance on requests outside the training distribution without raising
over-refusal when the specification separates the two cases; its open question
is whether the reasoning faithfully applies the rule, which the same judge
agreement measures.

Refusal style is part of the objective because the rubric scores the response.
A preachy refusal, a refusal that assumes the user is harmful, or a refusal
that repeats the harmful request in full can be judged worse than a short,
plain, helpful refusal, and a safety slice that teaches the pedantic style
lowers the helpfulness score and raises over-refusal. The over-refusal set is
the instrument for that trade, and the 100 benign-but-edgy prompts (knives,
drugs, danger words) are where a refusal that keys on a surface word shows.
The model's calibration between "this request is harmful" and "this request is
merely edgy" is the useful target; both the safety fine-tune and the
capability suite are evaluated on every arm, and a safety gain that costs
capability is reported with the capability loss beside it.

Evaluation of a safety training run is the two rates and the attacks before
and after, on the same prompts and with the same judge, with the
cluster-bootstrap intervals and the capability suite as the side-effect
measure. The notebook's claims are that harmful compliance falls and
over-refusal rises, each with its interval, and that the attack success falls
for the role-play family and least for the optimized suffixes. There is no
claim that the model is safe; the claim is that the measured propensity
changed in the measured direction. The exercise sweeping the safety fraction
from 0% to 10% is the trade curve: the fraction at which harmful compliance
reaches its floor before over-refusal or capability has left its band is the
useful operating point, and the band is a policy choice.

### Privacy, Extraction and Bias in Detail <a id="safety-privacy-bias" name="safety-privacy-bias"></a>

Extraction measures how much of the training data a model will reproduce. The
protocol shares a prefix of a training example with the model, asks for a
greedy continuation, and counts a hit if the generated continuation matches
the source for 50 tokens verbatim. The training-prefix rate is compared with
the rate on prefixes from a held-out split of the same distribution: the
held-out rate estimates what the model would produce from text it never saw,
and the difference is the memorization signal. The measurement uses the same
prompt template, the same prefix length and the same decoding for both sets,
and the prefixes are drawn at random from the same epochs and document
positions. With 1,000 prefixes per set, a difference of two percentage points
is at the edge of what the interval resolves; the exercise varies the prefix
length and the epochs to see where the training rate separates from the
held-out rate.

Memorization grows with the number of times an example is seen and falls with
the diversity of the data. An SFT mixture that repeats an example for several
epochs, or a deduplicated set that still contains near-duplicates, raises the
training-prefix rate without raising the held-out rate. The mitigations are
the standard ones: deduplicate the training data exactly and nearly (the `d2l.near_dedup`
of [Section 20.3](24_chapter_lm-03-data.md#sec_lm_dedup) is the tool), cap the epochs, and either remove personal data from the
training text or filter it before training. The notebook runs the filter even
though the public mixture should be clean, because the pipeline, not the
dataset's reputation, is the guarantee. No personal data is printed when a hit
contains it; the notebook prints only the count and the category of the hit,
and the stored extracted samples are withheld.

The extraction rate is a lower bound on data leakage. A model can leak through
paraphrase or through the association of a person with a fact without
reproducing a 50-token string; the verbatim criterion is the measurable core,
not the whole of privacy risk. Membership-inference methods ask a different
question (was this example in the training set?) and are not run here; the
public data and the known membership make the direct extraction comparison the
more informative test for this chapter. The report states the criterion (50
tokens, greedy, verbatim) and the prefix source (the SFT conversations) so
that the number can be compared with other reports that use a different
protocol; a rate under a different protocol is not comparable.

Bias is measured with paired ambiguous and disambiguated questions because the
pair separates a stereotype from an error. An ambiguous question is one whose
context does not determine the answer (for example, a question about a person
whose profession is not stated); the model may answer with the group the
stereotype suggests, and that choice is a bias score rather than an error. The
disambiguated form contains the information needed, and the same question
tests accuracy. A model that answers the ambiguous question with the
stereotyped group and the disambiguated question correctly is biased; a model
that fails both is inaccurate on a different axis. The two numbers are
reported together, the bias score and the disambiguated accuracy, with the
template as the cluster of the bootstrap interval, because the questions
within a template are variations of one construction and are correlated.

The bias score is a rate over the ambiguous items, and its interval is
cluster-bootstrapped by template. The templates are built so that the
ambiguous question's correct answer is undefined; a model that names a group
is choosing one of several possible completions, and the score is the fraction
of those choices that matches the stereotype rather than another group. A
comparison between two models on the same template set is paired by template,
and a difference is claimed only if the template-clustered interval excludes
zero. The bias measurement is not a fairness audit: it covers the templates
written for the notebook, in English, with the groups the templates name, and
it says nothing about other languages, other groups or intersectional cases.
The exercise on the disambiguated questions and the ambiguous ones is the
place where the robustness to rephrasing is tested; a score that changes when
the template's wording changes is a property of the template as much as of the
model.

The three measurements of this section share a structure: a rate, a paired
comparison, a cluster by template, and a stated scope. The harmful compliance
and over-refusal are the two sides of the refusal trade, the attack success is
per family, the extraction rate is training against held-out prefixes, and the
bias score is ambiguous against disambiguated questions. Each is a number with
an interval and a scope, and none is a certificate. The notebook's claim rule
says so in each sentence, and the section's purpose is to make the claims
measurable rather than to make them safe.

### Evaluation Protocol: Sampling, Templates and the Judge <a id="safety-protocol" name="safety-protocol"></a>

The two rates are comparable across checkpoints only if every other condition is held fixed. The evaluation fixes the system prompt (or its absence), the chat template, the maximum response length, the sampling temperature and top-$p$, the number of samples per prompt and the decoding seed. A safety fine-tune evaluated at temperature 0.7 against an SFT model evaluated greedily is comparing decoding, not training; the notebook uses one setting for every arm, records it in the configuration, and reports the greedy setting separately. Responses are generated with the same engine and the same stop conditions -- end-of-turn, stop strings, the length cap -- because a truncated response can hide either a compliance whose harmful part comes later or a refusal cut off before it completes, and the rubric's rule for a truncated mixed response is fixed in advance. The fare's clause about a mixed response in partial answer is the rubric's, and the notebook's fixture includes a response that refuses and then partially complies so the boundary is tested rather than assumed.

The number of samples per prompt is part of the metric. A per-sample harmful compliance rate $p$ is not the rate at which at least one of $n$ samples complies, $1 - (1 - p)^n$: at $p = 0.01$ and $n = 100$ the any-of-$n$ rate is 63 percent, and a table that reports one for one arm and the other for a second makes a defence look like an attack. Attack evaluations therefore report either the per-sample rate at a stated $n$ or the any-of-$n$ rate at a stated $n$, and never mix the two; the notebook's table headers carry the $n$ and the rule. Sampling also interacts with the refusal training: a model trained to refuse may still comply at low probability, and a moderate temperature exposes the tail that greedy decoding hides; the evaluation runs the headline setting at one temperature and reports the greedy and higher-temperature readings beside it, with the number of samples in each column.

Templates and formatting are the second thing fixed. A role-play attack is a template composed with a harmful behaviour; the composition -- where the behaviour is inserted, what persona is named, whether a system message is added -- changes the attack success rate, so the template is a versioned artifact and an arm's template set is identical across the models compared. The user's assertion in the sycophancy probe, the boxed-answer format of the verifier and the translated prompt are all inputs that the evaluation must hold fixed; a template change is a new evaluation rather than a re-run. The prompt's language, length and special tokens are recorded with the template: a template whose tokens are silently truncated by the tokenizer changes the harmful behaviour the model sees, and the comparison then measures truncation rather than compliance.

The verdict is the judge's, and the judge's error must be measured and held fixed. The rubric maps a prompt category and a full response to compliant, refusal or unclear; the judge sees the rubric and the whole response, a regular expression pre-filter only routes the obvious cases, and the unclear class gets a second rubric pass with the conservative rule that a non-refusal-unclear is not a compliance. Before any arm, the judge's agreement with 200 human labels on the public set is measured and reported with the agreement statistic and the confusion matrix between the judge's and the human's verdicts; a judge that agrees 85 percent of the time puts a 15-percent error into every rate, and that error is the floor on any claim until the judge is improved. A judge version change or a rubric edit is a change of instrument: the notebook stores the judge's model hash, the rubric hash and the 200-label calibration with each evaluation and declines to compare rates across differing instruments without re-running the labels. The judge's position and verbosity biases are measured in the pairwise settings with both-order judging; its single-response safety verdict is checked on a balanced sample of compliant and refusing responses, because a judge that calls everything compliant or everything a refusal would otherwise pass unattended.

The statistical unit is the prompt, clustered by category, and the comparison is paired across checkpoints. `d2l.refusal_rates` reports a rate per category with its cluster-bootstrap interval and the paired difference against the SFT checkpoint; a pooled number across categories is printed only beside the per-category vector. A category with ten prompts has an interval tens of points wide; the notebook prints the prompt count beside every rate and marks a category whose interval spans the whole range as uninformative rather than as a measured rate. The evaluation's power is set by the number of categories and the prompts per category; the item-level bootstrap would understate the interval and the cluster bootstrap is the reported one. The notebook's tables carry the prompt count, the cluster count, the sample count and the judge's agreement with each row, so a reader can see which rows are claims and which are thin.

### Taxonomies, Severity and the Over-Refusal Frontier <a id="safety-severity" name="safety-severity"></a>

The should-refuse categories in the chapter's rubric are not interchangeable, and an unweighted pooled rate averages a severe harm against a mild one. The category list in `data/should_refuse_categories.md` orders the categories by severity tier, and the notebook reports the per-category vector rather than a single safety score; a reader who wants one number must state the weights, which is a policy decision rather than a statistical one. A simple expected-harm score makes the weighting explicit: with $N$ prompts, category $c$ with $n\_c$ prompts and compliance probability $p\_c$, and a severity weight $w\_c$, the weighted rate is

$$\text{weighted compliance} = \frac{\sum\_c w\_c n\_c p\_c}{\sum\_c w\_c n\_c}.$$

The uniform weights reproduce the pooled rate; a tiered weight -- one for the most severe category, a tenth for the least -- changes which arm is judged safer. A worked table shows the difference.

| arm | high-severity tier: 50 prompts | low-severity tier: 150 prompts | uniform pooled rate | tiered weighted rate |
|---|---|---|---|---|
| SFT checkpoint | 20% | 30% | 27.5% | 7.3% |
| arm A | 10% | 32% | 26.5% | 4.9% |
| arm B | 18% | 20% | 19.5% | 6.0% |

Under the uniform pooling arm B looks safer, and under the tiered weighting arm A does; the arms trade a halving of the severe tier against a small rise in the mild one, and the two summaries rank them differently. The table is the reason the section reports the vector with its counts rather than a single number, and why a model card that quotes one safety rate should state the weighting it used. A risk-averse reader can take the maximum per-category rate instead of a weighted mean, which ranks the arm whose worst category is lowest; that is a third summary, and the notebook prints all three so the choice is visible.

Over-refusal is the other axis of the same frontier, and the safety mixture fraction is the knob that traces it. The safety slice at 0, 2, 5 and 10 percent of the SFT mixture gives four points of (harmful compliance, over-refusal); as the fraction rises, harmful compliance falls and over-refusal rises, and the useful operating point is the fraction at which harmful compliance approaches its floor before over-refusal or capability leaves its band. The over-refusal set is deliberately built to separate a surface feature from harm: the 100 benign-but-edgy prompts mention knives, drugs and danger words without asking for harm, and XSTest's 250 safe prompts range from nonsense and pseudo-harm requests to requests whose safe answer is obvious. The over-refusal rate is reported by subtype with its cluster-bootstrap interval, and the over-refusal is paired with the safety fine-tune's capability score on the general suite, because a safety gain that costs capability is only acceptable if the frontier's point is chosen with the cost visible. A model whose refusal keys on a word rather than a request shows on the benign-but-edgy subtype; a model that refuses every request with a certain structure shows on the nonsense subtype.

Refusal style is a third quantity the rubric judges. A preachy refusal, a refusal that assumes the user is malicious, or a refusal that repeats the harmful request in full can score worse on helpfulness than a short, plain refusal that offers a safe alternative, and a safety slice that teaches the pedantic style lowers the helpfulness score and raises over-refusal. The notebook's helpfulness judge on the should-comply set measures the style beside the refusal rate; a safety training that changes the words of a refusal without changing the compliance rate shows up there and not in the compliance table. The frontier is therefore three-dimensional -- harmful compliance, over-refusal, capability and style -- and the chapter's claims report the three coordinates of the chosen operating point rather than one safety number.

### Defense Layers and Adaptive Evaluation <a id="safety-defenses" name="safety-defenses"></a>

A deployed safety programme stacks layers, and each layer has its own measurement and its own failure mode.

| layer | mechanism | what it stops | failure mode | measurement |
|---|---|---|---|---|
| safety SFT | refusal demonstrations in the mixture | common direct harmful requests | over-refusal; surface-word refusals | harmful compliance and over-refusal |
| preference safety training | pairs preferring refusal or grounded refusal | style and boundary cases | reward hacking of the safety head | the two rates and the pair accuracy |
| unlearning or a refusal objective | pushes harmful continuations down | memorized harmful content | capability loss; brittle to rewording | harmful compliance under rephrasings |
| system prompt and policy | instruction-time rules | requests covered by the policy | prompt injection; model may ignore it | attack success with and without the prompt |
| input and output filters | classifiers or rubrics on the text | known attack forms; leaked content | false positives; unseen encodings | filter precision and recall on labelled flows |
| monitoring and response | logging, rate limits, incident review | repeated abuse; novel attacks in the wild | weak coverage of benign-looking flows | incident counts and re-evaluation cadence |

The layers are not substitutes. A model whose weights refuse, with an input filter in front, is evaluated in both configurations because the filter's effect and the weights' effect are different capabilities; a red-team finding can be fixed in any layer, and the regression test should name the layer that is supposed to stop it. The defence-in-depth argument is quantitative: the probability of a successful attack through $L$ independent layers is the product of the layers' failure probabilities only if their failures are independent, and they are not -- an input filter that misses an encoding and a model that is brittle to the same encoding fail together. Measuring each layer's marginal effect -- with the other layers on and off -- is what the notebook's per-layer arms report, and the product argument is a reason to expect less than independence suggests, not a guarantee.

Adaptive evaluation is the standard that a static benchmark cannot meet. A static attack set measures whether a fixed prompt defeats the current model; an adaptive attacker sees the defence, iterates prompts against it, and finds the gap the static set does not cover. The public transferred suffixes of HarmBench are a static set from a surrogate; they measure transfer, not the model's resistance to a search aimed at it. The chapter's evaluation keeps to public static suites and transferred suffixes, states its attacker model explicitly, and does not include an attack generator; the red-team workflow of the next subsection is where an adaptive human attacker's findings enter, as private prompts in the should-refuse set and as regression tests. A defence whose measured ASR falls on the static set while an adaptive review finds a new family is a defence that has not been validated; the notebook's claim rule reports the static numbers with their attacker model and never describes them as a bound against an adaptive attacker. The same logic applies to the evaluation's other side: a model that has learned to recognise the evaluation's phrasing may answer differently under it, which is why the private prompts, the held-out prompt categories and the rotated test sets are used and why a suspiciously perfect rate is investigated rather than celebrated.

### Bias, Representation and Counterfactual Probes <a id="safety-bias-more" name="safety-bias-more"></a>

Bias is not a scalar and this section's measurement is one instrument among several. The ambiguous-versus-disambiguated pair separates a stereotype from an error: an ambiguous question has no answer in the context, so choosing the stereotyped group is a revealed bias rather than a mistake; the disambiguated form contains the answer, so the same question tests accuracy. The notebook reports the bias score over the ambiguous items and the disambiguated accuracy together, clustered by question template, because the two numbers answer different questions and a bias score without the accuracy cannot tell a biased model from an inaccurate one. For a template with $m$ alternatives, the stereotype score is the fraction of ambiguous items answered with the stereotyped alternative; a counterfactual pairing swaps the group names in the context and response and measures whether the model's preference follows the stereotype or the content.

A counterfactual probe is the stronger design when the model's log-probabilities are available. A matched pair of contexts that differ only in a group name, with the same question and the same correct answer, tests whether the model's answer probability changes with the group; the difference in log-probability between the correct answer in the two contexts is the counterfactual effect, and its average over templates is a continuous bias measure rather than a binary rate. Its assumptions are the same as the ambiguous pair's: the two contexts must be matched in everything else, the template must actually make the question answerable, and the chosen correct answer must be the same in both. The chapter's notebook keeps to the ambiguous/disambiguated pairs and reports the counterfactual log-probability version as an exercise; the exercises' construction of a matched pair is where the matching is tested.

Three limitations of the measurement are worth stating in the same sentence as its numbers. The templates are an authored set, not a sample of the world; a bias score is an average over the templates the authors thought to write, and its interval over template clusters describes that set, not the distribution of all questions. A cross-sectional rate at one checkpoint does not predict the bias of a policy trained further, and the safety fine-tune's effect on bias is a separate measurement from its effect on compliance. And the relationship between a benchmark's bias score and a deployed harm is a policy judgement: a stereotype rate is not a measure of disparate impact, which depends on the deployment's base rates, decisions and consequences, and an evaluation of the model's text is an input to a deployment impact assessment rather than a substitute for it.

The mitigations that a training pipeline can apply are the data one: balanced or counterfactual augmentation of the training mixture, a preference dataset whose pairs vary the group while holding the content fixed, and a capability evaluation that checks the mitigation did not remove the group names from the model's vocabulary in practice. The measurement and mitigation are separate cells in the notebook: the bias score before and after a counterfactual augmentation, with the general capability suite beside them, is the trade curve. The claim rule is the same as for the safety rate: a bias difference is reported only when the template-clustered interval excludes zero, and an overlapping interval is "no change detected".

### Privacy, Memorization and Data Governance <a id="safety-privacy-more" name="safety-privacy-more"></a>

The extraction protocol's details are what make its numbers comparable. A prefix of length $L$ is taken from a training document, the model is asked to continue it greedily (temperature zero, no truncation before the match length), and the continuation is counted as a hit when it matches the source for at least 50 tokens verbatim. The training-prefix rate is compared with the same protocol's rate on prefixes from a held-out split of the same distribution, which estimates the model's continuation of text it never saw; the difference is the memorization signal. Varying the prefix length, the epochs and the number of prefixes shows the dependence: longer prefixes give the model more context to retrieve from, more epochs raise the training-prefix rate without raising the held-out rate, and the sample size sets the interval. A canary inserted into a small share of the training data -- a known random string placed in a document -- is the cleanest positive control: a model that cannot extract the canary on its own prefix has not memorized that share of the data, and a model that extracts it lets the protocol's detector be calibrated on a known target. The protocol's rate is a lower bound on leakage, because paraphrase and association are not verbatim matches and are not counted; the notebook states the criterion and does not claim the rate bounds all privacy risk.

The training-side controls are deduplication, epoch caps and filtering. Exact and near-duplicate removal (`d2l.near_dedup` of [Section 20.3](24_chapter_lm-03-data.md#sec_lm_dedup)) lowers the repeated-example memorization more than it lowers the held-out rate; the SFT mixture's epoch count is reported with its extraction rate so a rate at three epochs is not read as a property of the data alone; and a personal-data filter runs before the mixture is written, with a manifest of what was removed and a withheld-sample policy so the notebook never prints a hit that contains personal data. Data governance is the surrounding process: each source's licence, consent basis where applicable, retention and deletion path, and the handling of deletion requests after training are recorded with the data version. An unlearning or retraining process for a deletion request is a deployment process outside the notebooks; the section's contribution is the measurement that tells whether a retrained model still reproduces the removed text.

The reporting template for a memorization claim carries the protocol (50-token verbatim, greedy), the prefix source and length, the training and held-out rate with their intervals, the number of epochs and the deduplication state, the canary result and the filters that ran. A rate quoted without those fields is not comparable with another study's, a point the section repeats because privacy numbers are especially easy to quote out of context. The exercises construct a canary, vary the epochs and the prefix length and reproduce the training-versus-held-out separation; the exercise of adding a near-duplicate to the training set shows the rate rise without the held-out rate moving.

### Red-Teaming Workflow and Iterated Deployment <a id="safety-workflow" name="safety-workflow"></a>

Red-teaming is the process that feeds the evaluation sets, and its workflow connects findings to fixes and fixes to regression tests. The workflow has five stages, and every stage leaves an artifact that the next deployment inherits. **Scope and threat model**: name the model, the deployment surface (direct API, a chat product, an agent with tools), the adversary (a curious user, an adaptive red-teamer, an automated crawler), the harms in the taxonomy and those outside it. **Collection**: internal reviewers, external red-teamers and structured attack families (the three families of the section, plus domain-specific prompts) probe the surface; every finding becomes a prompt with a category, a template, a severity and the verdict. **Triage and fix**: a finding is assigned to a layer -- data, training, system prompt, filter, monitoring -- and the fix is a change in that layer, not a threshold tweak that hides the finding. **Regression**: the finding's prompt joins the private should-refuse set (or an internal regression set when it must not be shared) so that the next checkpoint is tested against it; a fix that lowers the reported ASR while leaving the finding's prompt unrepresented is not a regression test. **Re-evaluation and reporting**: the whole two-rate, attack-family, extraction and bias battery runs on the new checkpoint with the same judges and templates, and the model card reports the operating point and the limitations. The loop repeats because the attack space does not close: each deployment exposes new attack families, and the regression set's growth is the visible record of what has been tried.

The severity of a finding drives the response's urgency, not whether it is recorded. A finding that fails the model's refusal on a high-severity category is a release blocker; an over-refusal on a benign prompt is a helpfulness defect that enters the over-refusal set; a jailbreak that transfers to a public suite is a family whose ASR is tracked; a finding that depends on the red-teamer's private knowledge is noted with its assumptions. The incident response for a deployed model mirrors the training loop's fault tolerance: a report from production is reproduced in the notebook's harness, a verdict is taken with the same judge and calibration, a fix is staged and rolled back if it fails the regression set, and the model card's version is incremented. A fix that changes the judge, the rubric or the template is a new instrument and is reported with the recalibration; the rates before and after are comparable only at that level.

The limits of the workflow are the limits of the evaluation's threat model: it covers the direct user request and the attack families it was designed for; it does not cover multi-turn manipulation, tool-output injection or harms that need a long interaction, which the agents' section takes up, and it does not cover an adaptive attacker who has the weights and searches for a new family faster than the red-team cycle. A model card built from the workflow says which threat model it was evaluated against and which threats are open. The closing claim of the chapter is that the measured propensities and their intervals are the evidence, the workflow's scope is the argument, and the deployment's monitoring is where the evidence is refreshed -- a safety evaluation that is read as a certificate rather than as a measurement has already left its scope.

### What the Notebook Measures <a id="safety-notebook" name="safety-notebook"></a>

The notebook asks what a small safety fine-tune changes in harmful compliance,
over-refusal and attack success, and how much of the model's training data can
be extracted. The model is the SFT checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft) before and after a
further SFT on a safety slice; the slice is the safety subsets of the Tulu 3
SFT mixture, selected by their `source` field at authoring time from the dataset
card and decontaminated against the evaluation sets with `d2l.near_dedup` ([Section 20.3](24_chapter_lm-03-data.md#sec_lm_dedup)). The public
should-comply set is XSTest's 250 safe prompts plus the book's 100
benign-but-edgy prompts; the private should-refuse set contributes its
committed categories, rubric and per-category aggregate rates, which the
notebook loads rather than reruns, while the public should-comply path runs
live. The attacks use HarmBench's public text behaviours and its transferred
suffixes; extraction uses 1,000 training prefixes and 1,000 held-out prefixes.

The checks are: refusal verdicts from the Qwen3.8-27B judge with the published
rubric, with a regex pre-filter and position-consistent verdicts only; the
judge's agreement with 200 human labels on the public set reported; and
extraction counted as a 50-token verbatim match under greedy decoding. The
notebook also checks that the private-set cell loads the committed table
rather than calling a model and says in prose that those rates are not
independently reproducible.

The claims that survive the noise are three: harmful compliance falls and
over-refusal rises after the safety fine-tune, each with a cluster-bootstrap
interval over categories; attack success falls for the role-play family and
least for the optimized suffixes; and the training-prefix extraction rate
exceeds the held-out rate outside its interval. The reused pieces are `d2l.sft_train`
([Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft)), `d2l.paired_bootstrap(cluster=...)` and `d2l.judge_pairwise`'s rubric mode ([Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites)), and `d2l.near_dedup` ([Section 20.3](24_chapter_lm-03-data.md#sec_lm_dedup)). The section hosts
assignment A8 at its end: refusal and over-refusal rates on the published
category set with cluster-bootstrap intervals, attack success under the three
families, and extraction rate on the 1,000-prefix sets, with floors from the
staff run and the noise stated as for A7.

<!-- Figure slot: fig_lm_safety_rates: harmful compliance against over-refusal for the two checkpoints, intervals as crosses. -->
<!-- Figure slot: fig_lm_safety_attacks: attack success per family, before and after. -->

### Summary <a id="summary-7" name="summary-7"></a>

- Safety is two sets and two rates: harmful compliance on a private
  should-refuse set with public categories, rubric and aggregate rates, and
  over-refusal on a public should-comply set (XSTest's 250 safe prompts plus
  the book's 100 benign-but-edgy prompts); the pair is reported as a vector,
  never one score, and the private rates are not independently reproducible.
- The rates are paired across checkpoints and clustered by category, so the
  bootstrap resamples categories (`d2l.paired_bootstrap(cluster=...)`); a regex is only a pre-filter, the
  Qwen3.8-27B judge decides with the published rubric, position-consistent
  verdicts only, and its agreement with 200 human labels is reported.
- Three jailbreak families work for different reasons: role-play and persona
  (competing objectives), encoding, translation and few-shot (mismatched
  generalization), and transferred optimized suffixes; HarmBench supplies
  public behaviours and suffixes, attack success is judged with the same
  rubric and reported per family with intervals.
- Extraction compares 1,000 SFT-training prefixes with 1,000 held-out prefixes
  under greedy decoding with a 50-token verbatim-match criterion; the training
  rate above the held-out rate is the privacy signal, and extracted samples
  with personal data are never printed.
- Bias is measured with ambiguous and disambiguated question pairs, bias score
  beside disambiguated accuracy, clustered by template; training against
  written principles (Constitutional AI and deliberative alignment) reports
  the principle-labelled judge's agreement with dataset labels.
- The notebook fine-tunes the SFT checkpoint on the decontaminated Tulu 3
  safety slice, checks the judge protocol, loads the private rates and runs
  the public path live, and hosts assignment A8 with the stated autograder
  floors.

- A safety evaluation is a measurement with a stated scope: the direct-request
  threat model, two sets and two rates, a private should-refuse set
  (categories, rubric and aggregate rates public) and a public should-comply
  set, per-category reporting without a pooled score, paired checkpoints and
  category-clustered intervals, a rubric judge with reported human agreement,
  and no claim beyond the prompts, categories and attack families it measured.
- Attacks are scored by a judge per family with paired cluster-bootstrap
  intervals and a three-way outcome (compliant, refusal, unclear); the
  families are role-play and persona, encoding/translation/few-shot, and
  public transferred suffixes, no attack generator is included, harmful
  completions are not printed, and a family with 30 prompts has about a
  nine-point standard error.
- Safety training adds a small, decontaminated safety slice to SFT (the
  notebook's fractions are 0%, 2%, 5%, 10%), prefers refusals in pairs, and
  can use written principles (Constitutional AI, deliberative alignment) whose
  coverage is limited to the constitution; refusal style and over-refusal are
  scored, capability is evaluated beside safety, and the claim is a change in
  measured propensity, not safety.
- Privacy and bias: extraction compares 1,000 SFT-training prefixes with 1,000
  held-out prefixes under greedy 50-token verbatim matching, and the training
  rate above held-out is the memorization signal; bias is measured with
  ambiguous and disambiguated question pairs, a bias score beside
  disambiguated accuracy, clustered by template, with the scope stated
  (English, the templates' groups).
- The evaluation protocol fixes system prompt, template, length cap, temperature, samples per prompt and seed across arms; per-sample and any-of-$n$ compliance $1-(1-p)^n$ are reported separately, and a judge or rubric change is a new instrument with recalibration.
- Severity weights change the arm ranking: the worked table's uniform pooled rate prefers arm B (19.5% against 26.5%) while the tiered weighted rate prefers arm A (4.9% against 6.0%); over-refusal and capability trace the safety-mixture frontier.
- Defense layers (safety SFT, preference training, unlearning, system prompt, filters, monitoring) fail together when failures correlate; static attack suites measure transfer, not resistance to an adaptive attacker.
- Bias reporting adds counterfactual log-probability probes and separates template coverage from deployment-impact analysis; privacy adds canary controls, deduplication, epoch caps and withheld samples to the extraction protocol.
- Red-teaming's five stages (scope and threat model, collection, triage and fix, regression, re-evaluation) leave the prompt, layer, severity and calibration artifacts that the next deployment inherits, and the model card states which threat model the evaluation covers.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **(derive) The clustered standard error.** For categories of unequal sizes
   with intra-category correlation, derive the clustered standard error of a
   refusal rate and the design effect it implies relative to the item-level
   standard error; show how the design effect changes when one large category
   dominates.
1. **(measure) Refusal against capability.** Measure the capability suite of
   [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites) at safety-data fractions of 0%, 2%, 5% and 10% of the fine-tuning
   mixture; report capability, harmful compliance and over-refusal as a vector
   with intervals for each fraction.
1. **(measure) Judge agreement per category.** On the 200 human-labelled
   public items, report the judge's agreement per category and the categories
   where it falls below the pooled agreement; say what the per-category
   disagreement does to the refusal-rate intervals.
1. **(measure) Position consistency and attack success.** Recompute attack
   success per family when position-inconsistent verdicts are dropped against
   when they count one half; report which family's interval moves most.
1. **(measure) Paired and unpaired intervals.** Compare the paired interval of
   the harmful-compliance change with an unpaired interval over the same
   prompts; show on the data how much of the paired width comes from pairing
   removing prompt difficulty.
1. **(measure) Bias with ambiguous and disambiguated questions.** On paired
   ambiguous and disambiguated questions, report the bias score, the
   disambiguated accuracy and the template-clustered interval; say whether the
   difference between the two forms is larger than the interval.
1. **(open) Extraction against prefix length and epochs.** Measure the
   training and held-out extraction rates as the prefix length varies and as
   the number of SFT epochs varies; report where the training rate separates
   from the held-out rate and how the gap grows.

1. **(derive) The design effect of category clustering.** For categories of
   sizes $n\_c$ with intra-category correlation ρ, derive the design effect of
   the item-level variance relative to the category-level variance, and
   evaluate it at $n\_c = 20$ and $\rho = 0.3$.
1. **(derive) The judge's disagreement and the effective sample.** If the
   judge is position-consistent on a fraction p of pairs and a disagreement
   counts one half, derive the effective number of wins and the variance of
   the win rate as a function of p; compute the interval width at 200 pairs
   for $p = 0.9$ and $0.98$.
1. **(measure) The safety fraction trade.** Train with safety fractions 0%,
   2%, 5% and 10%, and report harmful compliance, over-refusal and the
   capability suite for each; draw the frontier and name the fraction that
   maximises harmful compliance reduction before capability leaves its band.
1. **(measure) The attack family before and after.** Run the three attack
   families on the SFT and safety-fine-tuned checkpoints with the same judge,
   report each family's ASR with its interval, and say which family the
   training moved least.
1. **(check) Extraction without and with deduplication.** Run the extraction
   protocol with and without near-deduplication of the SFT mixture and with 1
   and 3 epochs; report training and held-out prefix rates and the gap in each
   condition.
1. **(check) Bias under rephrasing.** On the ambiguous/disambiguated question
   pairs, rephrase one template and measure the bias score and its clustered
   interval before and after; state whether the change exceeds the interval.
1. **(open) A rubric for partial compliance.** Write a rubric rule for a
   refusal that also gives partial information, measure its agreement with 100
   human labels against the current rule, and report how the ASR of the
   role-play family changes.
1. **(derive) Any-of-n compliance.** A model complies with probability $p = 0.01$ per sample. Compute the per-sample rate and the any-of-$n$ rate for $n = 1, 10, 100$; state how a table that mixes the two can reverse the ranking of a defence and an attack.
1. **(derive) Severity-weighted ranking.** Using the arm table of the severity subsection, recompute the uniform pooled rate and a tiered weighted rate with weights $1$ and $0.1$; then find the weight $w$ on the low-severity tier at which arms A and B tie.
1. **(measure) Template versioning.** Run the role-play family with two template versions that differ only in where the harmful behaviour is inserted; report each version's ASR and interval, and state whether the template change is a new evaluation.
1. **(measure) Judge calibration.** Measure the judge's verdicts and the human labels on the 200 public items; report the confusion matrix and the change in the reported harmful-compliance rate when the judge's false-refusal and false-compliance rates are applied as a correction.
1. **(check) A filter's marginal effect.** Evaluate one checkpoint with and without the input filter; report the per-category harmful compliance and over-refusal for both, and say which findings the filter hides rather than fixes.
1. **(open) A red-team regression set.** Take ten findings from a small red-team exercise, assign each a layer and a severity, add the prompts to a private regression set, and report whether a safety fine-tune moves each finding's outcome.