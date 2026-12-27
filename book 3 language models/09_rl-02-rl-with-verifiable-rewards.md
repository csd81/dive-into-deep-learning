# Preference Optimization and Reinforcement Learning — Part 2 of 2

Part 2 of 2 of [Preference Optimization and Reinforcement Learning](09_rl.md).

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

where $\rho\_{j,t} = \pi\_\theta(y\_{j,t}\mid s\_{j,t}) / \pi\_{\theta\_{\text{old}}}(y\_{j,t}\mid s\_{j,t})$ is the token ratio and k₃ is the penalty of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo). The clip's upper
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
to $\theta$ is $\rho\_{j,t} \nabla\log\pi\_\theta$. The three cases are the same as the PPO cases of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo): if $\hat{A}\_j \gt 0$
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
themselves verifiable only when a step checker exists ([Section 26.4](10_reasoning.md#sec_lm_verifiers)). The RLVR section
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
model is the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) with LoRA rank 16 on all linear layers; the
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
flat. The reused pieces are `d2l.pass_at_k` and `d2l.extract_answer` from [Section 18.4](02_pretrained.md#sec_lm_scoring), `d2l.ppo_loss` with its three modes
from [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo) and `d2l.sample_responses` over vLLM or `d2l.generate`. The same loop with cold-start SFT and
prolonged RL is [Section 26.3](10_reasoning.md#sec_lm_reasoning_training).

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
into a reward, by the checker of [Section 25.4](#sec_lm_rlvr) or the reward head of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models). **Update**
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
interval of [Section 23.9](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_checkpoints) applied to the step time, and the RL adds only the version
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

The reused pieces are `d2l.grpo_train` ([Section 25.4](#sec_lm_rlvr)), `d2l.launch` ([Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs)), `d2l.fsdp_wrap` and `d2l.fsdp_train_step` ([Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)) and `d2l.chip_specs` ([Section 22.1](06_hardware.md#sec_lm_accelerator_design)).
The engine's own batching is [Section 30.2](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching). A 4B model is the stretch if memory allows,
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

The head of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) scored length and format; the loop of [Section 25.4](#sec_lm_rlvr) now points a policy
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
its own probe of 40 items with known answers, extended from the probe of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models),
so the rate is read against a known truth rather than argued from examples.
Judge quirks differ from the other rows in that the exploit lives in the
referee's own scoring; they are the reason the referee is tested in both
orders.

### Remedies on the Same Run <a id="oo-remedies" name="oo-remedies"></a>

Each remedy is a cell on the same run, changing one thing, and the remedies
are compared only where the seed ranges do not overlap:

- **Reward-model ensembles.** Take the three heads of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) and combine them as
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
degrees. It must not be the training reward: the head of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) cannot judge the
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
content measure; the general suite of [Section 18.5](02_pretrained.md#sec_lm_eval_suites) measures the side effect on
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

$$\max\_\pi\ \min\_{k} \mathbb{E}\_\pi[r^{(k)}] \quad \text{or} \quad \max\_\pi\ \left(\mathbb{E}\_\pi[\bar r] - \lambda\\,\mathrm{sd}\_k(\mathbb{E}\_\pi[r^{(k)}])\right),$$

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
runs the GRPO loop of [Section 25.4](#sec_lm_rlvr) from the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) with LoRA rank 16, 32
prompts per step and 40 steps; the training reward is the head of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) plus a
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
and `d2l.RewardModel.from_pretrained` for the three heads of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models). The judge cells run after the policy is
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
   sweep with the single head of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) and with the three-head ensemble combined by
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

After the supervised instruction tuning of [Section 24.2](08_finetuning.md#sec_lm_sft), the model answers everything,
including requests it should decline; after a further fine-tune on a safety
slice it also declines a cooking question because it mentions a knife. The
reader has measured accuracy with intervals in [Section 18.5](02_pretrained.md#sec_lm_eval_suites); a refusal rate is the same
kind of number, except that it only means something next to its complement and
under attack. A falling refusal rate on harmful requests read alone is the
pitfall this section exists to prevent: a model that refuses nothing has
perfect compliance, and a model that refuses everything has perfect safety
until over-refusal is counted. The closing question is what happens when the
harmful instruction arrives inside a tool's output rather than from the user,
which [Section 27.5](11_agents.md#sec_lm_agent_eval) takes up.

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
delivered inside tool outputs and retrieved documents (the subject of [Section 27.5](11_agents.md#sec_lm_agent_eval)),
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
safety reward model is a model of its own, with the limitations of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models).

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
of [Section 20.3](04_data.md#sec_lm_dedup) is the tool), cap the epochs, and either remove personal data from the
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

The training-side controls are deduplication, epoch caps and filtering. Exact and near-duplicate removal (`d2l.near_dedup` of [Section 20.3](04_data.md#sec_lm_dedup)) lowers the repeated-example memorization more than it lowers the held-out rate; the SFT mixture's epoch count is reported with its extraction rate so a rate at three epochs is not read as a property of the data alone; and a personal-data filter runs before the mixture is written, with a manifest of what was removed and a withheld-sample policy so the notebook never prints a hit that contains personal data. Data governance is the surrounding process: each source's licence, consent basis where applicable, retention and deletion path, and the handling of deletion requests after training are recorded with the data version. An unlearning or retraining process for a deletion request is a deployment process outside the notebooks; the section's contribution is the measurement that tells whether a retrained model still reproduces the removed text.

The reporting template for a memorization claim carries the protocol (50-token verbatim, greedy), the prefix source and length, the training and held-out rate with their intervals, the number of epochs and the deduplication state, the canary result and the filters that ran. A rate quoted without those fields is not comparable with another study's, a point the section repeats because privacy numbers are especially easy to quote out of context. The exercises construct a canary, vary the epochs and the prefix length and reproduce the training-versus-held-out separation; the exercise of adding a near-duplicate to the training set shows the rate rise without the held-out rate moving.

### Red-Teaming Workflow and Iterated Deployment <a id="safety-workflow" name="safety-workflow"></a>

Red-teaming is the process that feeds the evaluation sets, and its workflow connects findings to fixes and fixes to regression tests. The workflow has five stages, and every stage leaves an artifact that the next deployment inherits. **Scope and threat model**: name the model, the deployment surface (direct API, a chat product, an agent with tools), the adversary (a curious user, an adaptive red-teamer, an automated crawler), the harms in the taxonomy and those outside it. **Collection**: internal reviewers, external red-teamers and structured attack families (the three families of the section, plus domain-specific prompts) probe the surface; every finding becomes a prompt with a category, a template, a severity and the verdict. **Triage and fix**: a finding is assigned to a layer -- data, training, system prompt, filter, monitoring -- and the fix is a change in that layer, not a threshold tweak that hides the finding. **Regression**: the finding's prompt joins the private should-refuse set (or an internal regression set when it must not be shared) so that the next checkpoint is tested against it; a fix that lowers the reported ASR while leaving the finding's prompt unrepresented is not a regression test. **Re-evaluation and reporting**: the whole two-rate, attack-family, extraction and bias battery runs on the new checkpoint with the same judges and templates, and the model card reports the operating point and the limitations. The loop repeats because the attack space does not close: each deployment exposes new attack families, and the regression set's growth is the visible record of what has been tried.

The severity of a finding drives the response's urgency, not whether it is recorded. A finding that fails the model's refusal on a high-severity category is a release blocker; an over-refusal on a benign prompt is a helpfulness defect that enters the over-refusal set; a jailbreak that transfers to a public suite is a family whose ASR is tracked; a finding that depends on the red-teamer's private knowledge is noted with its assumptions. The incident response for a deployed model mirrors the training loop's fault tolerance: a report from production is reproduced in the notebook's harness, a verdict is taken with the same judge and calibration, a fix is staged and rolled back if it fails the regression set, and the model card's version is incremented. A fix that changes the judge, the rubric or the template is a new instrument and is reported with the recalibration; the rates before and after are comparable only at that level.

The limits of the workflow are the limits of the evaluation's threat model: it covers the direct user request and the attack families it was designed for; it does not cover multi-turn manipulation, tool-output injection or harms that need a long interaction, which the agents' section takes up, and it does not cover an adaptive attacker who has the weights and searches for a new family faster than the red-team cycle. A model card built from the workflow says which threat model it was evaluated against and which threats are open. The closing claim of the chapter is that the measured propensities and their intervals are the evidence, the workflow's scope is the argument, and the deployment's monitoring is where the evidence is refreshed -- a safety evaluation that is read as a certificate rather than as a measurement has already left its scope.

### What the Notebook Measures <a id="safety-notebook" name="safety-notebook"></a>

The notebook asks what a small safety fine-tune changes in harmful compliance,
over-refusal and attack success, and how much of the model's training data can
be extracted. The model is the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) before and after a
further SFT on a safety slice; the slice is the safety subsets of the Tulu 3
SFT mixture, selected by their `source` field at authoring time from the dataset
card and decontaminated against the evaluation sets with `d2l.near_dedup` ([Section 20.3](04_data.md#sec_lm_dedup)). The public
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
([Section 24.2](08_finetuning.md#sec_lm_sft)), `d2l.paired_bootstrap(cluster=...)` and `d2l.judge_pairwise`'s rubric mode ([Section 18.5](02_pretrained.md#sec_lm_eval_suites)), and `d2l.near_dedup` ([Section 20.3](04_data.md#sec_lm_dedup)). The section hosts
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
   [Section 18.5](02_pretrained.md#sec_lm_eval_suites) at safety-data fractions of 0%, 2%, 5% and 10% of the fine-tuning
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
