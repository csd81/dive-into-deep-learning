# Preference Optimization and Reinforcement Learning — Part 2 of 2

Part 2 of 2 of [Preference Optimization and Reinforcement Learning](09_rl.md).

## RL with Verifiable Rewards <a id="sec_lm_rlvr" name="sec_lm_rlvr"></a>

An arithmetic problem has one checkable answer, so there is no reward model to fool: the reward is a program's verdict. A first cell samples eight answers per problem from the SFT checkpoint and counts groups where all eight agree; those groups carry no signal because their centred rewards are zero, and as the policy learns its entropy falls and groups agree more often, so the signal shrinks as the policy improves. This section builds the checker carefully, since a verifier bug is an optimization target, runs GRPO on multi-token responses with the aggregation choices that decide which responses dominate the gradient, and measures entropy collapse and the compute curve.

### Verification Is the Reward <a id="rlvr-verifier" name="rlvr-verifier"></a>

The checker maps a response and problem to a verdict in $\\{0, 1\\}$; `d2l.ArithmeticTasks` generates problems, `d2l.canonical_answer` normalizes the extracted answer, and `d2l.verify_math` compares it with the exact value. The canonical form handles fractions, decimals, units, thousands separators and the unicode minus. The extractor reads the last `\boxed{...}`; an empty answer, a hedge (`\boxed{12 or 13}`) or several candidates in the final box scores zero; text after the box is ignored, and an earlier box is replaced by a later one. Every rule is tested before training: `d2l.verifier_tests()` runs at least 20 adversarial responses and raises on the first mismatch.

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

A verifier bug is an optimization target, so this table is the first cell: a lenient rule such as matching the first number anywhere is a loophole the policy learns to fill. Format rewards are off by default; GSM8K (`d2l.gsm8k_tasks`) is the natural-language set, with false-negative rate zero on 200 reference solutions.

### GRPO on Multi-Token Responses <a id="rlvr-grpo" name="rlvr-grpo"></a>

A response is a trajectory with state $s\_t = (x, y\_{\lt t})$, action $y\_t$ and end-of-turn counted in $|y|$. Sample K responses per prompt from $\pi\_{\theta\_{\text{old}}}$, give each a reward $r\_j$ from the checker, and let

$$\hat{A}\_j = \frac{r\_j - \bar{r}}{\sigma\_r}, \qquad \bar{r} = \frac{1}{K}\sum\_{j=1}^K r\_j, \qquad \sigma\_r = \sqrt{\frac{1}{K}\sum\_{j=1}^K (r\_j - \bar{r})^2},$$

be the standardized group weight shared by every token of response $j$. The objective from [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) is

$$\mathcal{J}\_{\text{GRPO}}(\theta) = \frac{1}{K}\sum\_{j=1}^K \frac{1}{T\_j}\sum\_{t=1}^{T\_j}\left[\min\left(\rho\_{j,t}\hat{A}\_j,\ \mathrm{clip}\left(\rho\_{j,t}, 1-\epsilon\_{\text{clip}}, 1+\epsilon\_{\text{clip}}\right)\hat{A}\_j\right) - \beta k\_3(j,t)\right],$$

where $\rho\_{j,t} = \pi\_\theta(y\_{j,t}\mid s\_{j,t}) / \pi\_{\theta\_{\text{old}}}(y\_{j,t}\mid s\_{j,t})$ and k₃ is the penalty of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo). The upper clip bound may be raised alone as in the asymmetric band, and GSPO replaces the token ratio by the sequence ratio $W = \prod\_t \rho\_{j,t}$, clipped once through its geometric mean $\bar\rho = W^{1/T\_j}$ of [Eq. 15.8.2](07_deep-reinforcement-learning-02-deep-q-networks.md#eq_seq_ratio). The notebook sets $\beta = 0$.

The weights use the population standard deviation ($\tfrac{1}{K}$, not $\tfrac{1}{K-1}$); `torch.std` defaults to unbiased, differing by $\sqrt{K/(K-1)}$. With binary rewards and m successes in K, a success receives $\hat{A} = \sqrt{(K-m)/m}$ and a failure $-\sqrt{m/(K-m)}$: for K = 8 and $m = 3$, $+\sqrt{5/3} = 1.2910$ and $-\sqrt{3/5} = -0.7746$. The group mean baseline uses the same group's rewards, shrinking the expected gradient by $(K-1)/K$; leave-one-out removes the factor. When every response has the same reward, $\sigma\_r = 0$ and advantages are exact zero.

A zero-variance group carries no gradient; its frequency is $p^K + (1-p)^K$ for binary rewards with pass probability p: at K = 8, $0.78\\%$ at $p = 0.5$ but $43\\%$ at $p = 0.1$. The task profile calibrates the initial pass rate to $0.2$–<span></span>$0.6$, with a 16-sample probe filter as fallback. Discarding zero-variance groups (DAPO's dynamic sampling, `d2l.dynamic_filter`) keeps updates informative but shifts the prompt distribution toward intermediate difficulty. The diagnostics panel has five rows: accuracy, mean length of correct and incorrect responses, token entropy, clipped-token fraction and zero-variance fraction.

### Aggregation Choices <a id="rlvr-aggregation" name="rlvr-aggregation"></a>

The double sum over responses and tokens must be divided by something. Dividing each episode by its own length reweights episodes and can change the gradient direction, a constant changes only scale, and a token-mean divisor rescales by reciprocal mean length ([The Loss Divisor](06_reinforcement-learning-04-baselines-and-variance-reduction.md#subsec_pg_loss_divisor)). GRPO divides each response by $T\_j$ and averages over K; DAPO divides by $\sum\_j T\_j$; Dr. GRPO by a constant $L\_{\max}$; standardization is independent.

| arm | divisor | normalization | per-token coefficient (up to $1/K$) | source | effect to watch |
|---|---|---|---|---|---|
| A (GRPO) | per response $1/T\_j$ | population std | $1/T\_j$ | live | shorter responses get larger per-token weight |
| B | token mean $1/\sum\_j T\_j$ | population std | $1/\sum\_j T\_j$ | committed logs | every token equal weight |
| C | constant $1/L\_{\max}$ | population std | $1/L\_{\max}$ | committed logs | longer responses contribute more tokens |
| D (Dr. GRPO) | constant $1/L\_{\max}$ | none, $\hat{A}\_j = r\_j - \bar{r}$ | $1/L\_{\max}$ | live | length and std normalization both removed |

Normalization is not neutral: with binary rewards, $w\_K(p) = \mathbb{E}[\hat\sigma\_K] / (p(1-p))$ is $2.33$, $1.96$ and $1.86$ at $p = 0.1$, $0.3$, $0.5$ for K = 8, up-weighting easy and hard prompts relative to near-half ones; arm D removes that weight. TRL's `GRPOTrainer` (number of generations, `epsilon`, `epsilon_high`, `beta`, loss type, truncated-completion masking, `use_vllm`) and verl are the references; A and D are compared on the diagnostics panel, not final accuracy.

### Overlong Responses and CISPO <a id="rlvr-methods" name="rlvr-methods"></a>

Two refinements change the token gradient without changing the group weight. **Overlong filtering** (`d2l.overlong_penalty`) adds a soft penalty growing from zero at a threshold below the generation cap to a fixed penalty at truncation; a cut response cannot be credited as a full success, and the penalty prices tokens past the cap rather than the checker's verdict on a partial answer. **CISPO** (MiniMax-M1) clips the importance weight and stops its gradient:

$$\mathcal{J}\_{\text{CISPO}}(\theta) = \mathbb{E}\_{j,t}\left[\mathrm{sg}\left(\mathrm{clip}\left(\rho\_{j,t}, 1-\epsilon\_{\text{low}}, 1+\epsilon\_{\text{high}}\right)\right)\hat{A}\_j\log\pi\_\theta(y\_{j,t}\mid s\_{j,t})\right],$$

### Entropy Collapse <a id="rlvr-entropy" name="rlvr-entropy"></a>

The entropy at a state is $H(\pi) = -\sum\_a \pi(a)\log\pi(a)$. For a softmax policy with logits $z$ and small update $\delta z$,

$$\delta H = -\mathrm{Cov}\_{a\sim\pi}\left(\log\pi(a), \delta z\_a\right),$$

because $\partial H/\partial z\_a = -\pi(a)(\log\pi(a) + H)$ and H cancels the mean. A natural-gradient step $\delta z = \eta A$ gives $\delta H = -\eta\\,\mathrm{Cov}(\log\pi(a), A\_a)$, so entropy falls fastest when high-probability tokens receive positive advantage. The notebook checks the formula on the 6-way softmax $\pi = (0.5, 0.2, 0.1, 0.1, 0.05, 0.05)$ with advantages $(+1, 0, 0, 0, -1, 0)$ at $\eta = 10^{-4}$ to relative $10^{-3}$. As entropy falls, groups agree more often, the zero-variance fraction rises, and more steps carry no gradient; the asymmetric clip band is the usual remedy, since raising the upper bound lets rare tokens gain probability.

### Scaling with RL Compute <a id="rlvr-scaling" name="rlvr-scaling"></a>

Accuracy against RL compute follows a sigmoid in the logarithm of compute:

$$A(C) = A\_0 + \frac{A\_\infty - A\_0}{1 + (C\_{\text{mid}}/C)^k},$$

where $C$ is sampled tokens or GPU-hours, $A\_0$ the SFT accuracy, $A\_\infty$ saturation, $C\_{\text{mid}}$ the compute at half the rise, and k the steepness. `d2l.fit_sigmoid_scaling` fits the four parameters and separates a change of asymptote from a change of speed: a recipe that only moves the curve along the compute axis meets the same saturation, while one that raises $A\_\infty$ changes where it ends. The exercise predicts accuracy at twice the largest budget.

### Designing Verifiers for Other Tasks <a id="rlvr-verifier-design" name="rlvr-verifier-design"></a>

A verifier follows a five-step recipe: extract the answer, normalize it, compare with the reference by an exact rule, return a score in $\\{0, 1\\}$ (or dense), and test the rules on adversarial responses before training. Extraction defines the language of answers: the last `\boxed{...}` wins, empty or multiple answers score zero, text after the box is ignored, and the rule is stated in the prompt so a compliant model can follow it; an extractor taking the first number anywhere is an easier objective than answering. For code the extraction is a fenced block or function body, for multiple choice a letter, for JSON a schema-checked parse.

Normalization maps equivalent forms to one canonical value: fractions, trailing zeros, thousands separators, units and the unicode minus; for code it is the program's output on test inputs, for multiple choice the option letter. Too strict gives false negatives, too loose false positives, both changing reward without changing the task. Comparison is exact between canonical forms; substring matching, an unspecific regex or fuzzy edit distance is lenient and learned by the policy, so pre-filters at most. Non-canonicalizable answers (a proof, an open explanation) use a learned judge. A dense score gives more gradient but more channels to exploit, and any partial-credit rule is itself optimized.

Three checks precede training: an adversarial table covering each rule and failing rather than warning; a false-negative measurement on reference solutions, repaired in the normalizer, never by loosening the comparator; and a second, independently written checker compared on 200 responses. Verifier error biases the reward: with false-positive rate $f\_+$ and false-negative rate $f\_-$, a correct answer expects $1 - f\_-$ and a wrong one $f\_+$, so the contrast is $1 - f\_- - f\_+$; at $f\_+ = 0.05$ a policy can learn the false-positive pattern. The checker stays hidden from the policy's inputs; the answer format is public and part of the task. Its cost is part of the step: code compile-and-test loops take seconds, so the verifier is timed separately, reported in the phase ledger of [Section 25.5](#sec_lm_rl_systems) and batched. A verifier that is correct, cheap and hidden is the exact-reward regime; where any fails, the learned-reward section is the fallback.

### Group Baselines, Leave-One-Out and the Variance of K Samples <a id="rlvr-variance" name="rlvr-variance"></a>

The group of K responses per prompt is a parameter-free control variate. For independent rewards $r\_1, \ldots, r\_K$ with mean μ and variance σ², the score $r\_i - \bar r\_K$ has expectation zero, and the same $\bar r$ is used for every response, so the expected sum of K scores is identically zero. The shrinkage $(K-1)/K$ appears per response: the response's own reward is in $\bar r$, so the covariance with the log-probability gradient is $(1 - 1/K)$ times that of $r\_i$ alone. Leave-one-out $\bar r\_{-i} = \frac{1}{K-1}\sum\_{j \neq i} r\_j$ avoids self-dependence.

With the group mean, $\mathrm{Var}(r\_i - \bar r\_K) = \sigma^2(1 - 1/K)$; with leave-one-out, $\mathrm{Var}(r\_i - \bar r\_{-i}) = \sigma^2 K/(K-1)$, slightly larger because removing the response from its own baseline adds noise. K tames three quantities: baseline variance falls like $1/K$; zero-variance probability $p^K + (1-p)^K$ rises near extremes; generation cost grows linearly in K. At $p = 0.5$, K = 8 makes zero-variance groups rare (0.78%); at $p = 0.1$ it is common (43%), and increasing K worsens it while decreasing K loses baseline quality. The critic of PPO is a learned baseline with lower variance when accurate; the group baseline is unbiased, parameter-free and needs K samples.

### The Gradient of the Clipped Objective, Token by Token <a id="rlvr-gradient" name="rlvr-gradient"></a>

For response $j$ and token t, the GRPO term is $\min(\rho\_{j,t} \hat{A}\_j, \mathrm{clip}(\rho\_{j,t}, 1-\epsilon, 1+\epsilon)\hat{A}\_j) - \beta k\_3(j,t)$. Its gradient is $\hat{A}\_j \rho\_{j,t} \nabla\_\theta \log\pi\_\theta(y\_{j,t}\mid s\_{j,t})$ when the unclipped branch is the minimum and zero otherwise. As in PPO: if $\hat{A}\_j \gt 0$ and $\rho\_{j,t} \gt 1 + \epsilon$ the gradient vanishes; if $\hat{A}\_j \lt 0$ and $\rho\_{j,t} \lt 1 - \epsilon$ it vanishes; inside the band it is the score-function term. The clip is a per-token gate controlled by the advantage's sign and the token's ratio.

Because $\hat{A}\_j$ is shared by every token of response $j$, a token is pushed up if its response was better than the group, down if worse, regardless of whether it caused the reward. Length enters only through averaging: with $1/T\_j$ a token of a short response carries a larger coefficient; with $1/\sum\_j T\_j$ every token is equal; with $1/L\_{\max}$ a long response contributes more tokens at fixed scale. GSPO applies the clip once per response on $\bar\rho\_j = W\_j^{1/T\_j}$, bounding the product and staying stable under mixture-of-experts routing noise. CISPO keeps $\hat{A}\_j \log\pi\_\theta$ on every token multiplied by a detached bounded coefficient, so no token is lost to the gate and separate bounds let a rare token gain probability.

The gradient's expectation is the policy gradient with a baseline only if the baseline does not depend on the sampled response, which is why leave-one-out is unbiased. Under standardization the expected gradient is scaled by $w\_K(p)$, which changes as pass rate rises. With m successes in K, successes get positive advantages and failures negative; a zero-variance group has exactly zero gradient. The $\beta k\_3$ term contributes $-\beta\nabla k\_3$ per token, whose expectation is the forward divergence's gradient; the notebook sets $\beta = 0$ in the main arms and plots sampled KL beside accuracy.

### Sampling, Temperature and the Exploration of a Policy <a id="rlvr-sampling" name="rlvr-sampling"></a>

Temperature divides logits before the softmax: at $T = 1$ the policy is sampled as trained, at $T \lt 1$ sharper, at $T \gt 1$ flatter; top-p and top-k cut the tail and reduce the diversity the group baseline needs. The notebook samples at temperature 1 with no truncation and holds the same temperature for scoring, since a mismatch makes the first ratio differ from one.

The pass rate is the state variable: with success probability p, a group of K has $m \sim \mathrm{Binomial}(K, p)$ successes and carries signal exactly when $0 \lt m \lt K$. The no-signal probability $p^K + (1-p)^K$ is symmetric around $p = 0.5$ and rises at both ends; the task profile keeps initial pass rate between 0.2 and 0.6, measured on a 16-sample probe and filtered. Dynamic sampling discards zero-variance groups after sampling, keeping updates informative but shifting the prompt distribution toward intermediate difficulty.

Exploration has a length dimension: a response reaching the cap without end-of-turn gets a fixed penalty ($-1$) rather than the checker's verdict, and the overlong penalty prices tokens close to the cap. Early in training the policy writes long unsuccessful attempts; the checker gives zero, the advantage of a long failure is negative, and the gradient favors shorter responses. Entropy falls as group signal falls, and the covariance formula says which tokens the fall concentrates on.

The group size and prompts per step tile the rollout budget: P prompts and K responses give $PK$ responses; more prompts reduce prompt-level variance, more responses within-prompt variance. At a fixed token budget the pass rate sets the useful K and the residual goes to P; the notebook's 64 prompts and K = 8 is 512 responses per step, and T1 halves prompts before K. Binary exact match gives zero to many partly correct responses, so contrast exists only on partial successes; dense process rewards need a step checker ([Section 26.4](10_reasoning.md#sec_lm_verifiers)), and RLVR keeps the reward binary. The sampling engine is part of the sampler's definition: its kernels and precision differ from the trainer's, so its log-probability for a sampled token and the trainer's differ by a bf16 gap the notebook measures at lag zero and treats as the floor of every ratio; the cap, stop tokens and padding are checked on a fixture.

### Evaluating RLVR: Held-Out Tasks, pass@k and Leakage <a id="rlvr-eval" name="rlvr-eval"></a>

An RLVR evaluation asks whether the policy generalizes beyond training items and whether the gain is learning the task rather than the template. The arithmetic notebook splits tasks by seed and expression string across training, development and evaluation, and evaluates on 500 held-out problems whose templates do not appear in training. A gain only on training templates is a template lookup; a gain surviving a change of operand range or operation order is a skill. The report gives accuracy on the training distribution, a held-out template mixture and GSM8K-style word problems in another format; the held-out template set is the claim, the others diagnostics.

The metric is exact-match accuracy with a binomial or bootstrap interval over problems. Because the same problems go to every arm, the comparison is paired by problem and the paired interval is narrower: with 500 problems near 0.5 accuracy, the standard error of the difference of two independent rates is about 3.2 points, while a paired comparison can resolve a third of that. The notebook also reports pass@k: with n samples and $c$ correct, $1 - \binom{n-c}{k}/\binom{n}{k}$ estimates the probability at least one of k samples is correct, diagnostic rather than the training objective.

Leakage has three routes. Task leakage: evaluation expressions or answers appear in training, prevented by disjoint seeds and string-level decontamination. Verifier leakage: the training reward is a checker with a loophole, so the policy satisfies the checker rather than the answer. Template leakage: the policy learns the answer format from the prompt's surface, so a held-out set in another format measures skill without the template. The shuffled-reward control is the cleanest single test: permute rewards across the group so they are uncorrelated with responses; a policy whose accuracy still rises found an exploit in the batch or pipeline, not the task.

The training curve needs the five-row panel: held-out accuracy, mean length of correct and incorrect responses, token entropy, clipped-token fraction and zero-variance fraction. Ablations are aggregation arms A and D, overlong penalty on and off, a deliberately loose checker and a dynamic-filter arm, compared at a fixed number of prompts, not steps. The compute axis is the fairest summary: plot accuracy against generated tokens and fit the sigmoid of [Scaling with RL Compute](#rlvr-scaling); a recipe that improves $A\_\infty$ is a better endpoint, one that moves the curve left is faster to the same endpoint, and a prediction at twice the largest budget is extrapolation. A verifier loophole is invisible in accuracy computed by the same verifier but visible in exact-match evaluation on held-out solutions and manual reading; the claim rule requires held-out accuracy to rise with its interval, the shuffled-reward control to stay flat, and the length of incorrect responses not to grow without a stated reason.

### The GRPO Step Mechanics and the Rollout Layout <a id="rlvr-step" name="rlvr-step"></a>

A GRPO step is a rollout followed by one or more gradient passes. For each prompt the policy samples $K$ responses at the sampling temperature with no truncation, stops each at end-of-turn or the cap, and records for every token the sampled id, old-policy log-probability and response mask; the checker returns one reward per response. Rewards are standardized once with population standard deviation and the zero-variance guard, and $\hat A\_j$ is attached to every supervised token of response $j$. Padding is excluded by the mask, so pad positions carry zero advantage and zero gradient.

The gradient pass recomputes current log-probabilities and forms the ratio against the old log-probabilities computed at sampling time from the sampling weights. One epoch over the rollout is on-policy; a second is a compromise, since ratios drift after the first update and the clip gates tokens. GRPO commonly uses one or a few epochs over minibatches grouped by prompt; a minibatch drawn across prompts shares each response's advantage, while one within prompts can be smaller than a group.

Three implementation details separate matching reference trainers from approximate ones. Old log-probabilities must be the sampler's for the tokens it drew, including the engine's bf16 rounding and truncated distribution; a trainer recomputing them with a different kernel path has a nonzero first-step ratio. The mask must exclude prompt and padding and include end-of-turn, and the same mask must be used for old and current log-probabilities, the ratio, the clip and the loss; a mask including prompt tokens in one of these shifts the ratio on the shared prefix. The K responses must be grouped by prompt id: a buffer that flattens and re-splits by position mixes responses from different prompts. The fixture has two prompts with three responses each and an order differing from group order; the check that each advantage matches its group catches the flattening bug.

### Verifiers for Code, Logic and Structured Answers <a id="rlvr-verifiers-more" name="rlvr-verifiers-more"></a>

A **code** verifier runs the submitted program on test inputs in a sandbox with time and memory limits and compares outputs with reference outputs or assertions. Extraction is a fenced block or function body; normalization is behavior on tests; comparison is exact on outputs; the danger is the test set. A policy that has seen public tests can satisfy them without solving the task, so evaluation tests must be hidden, generated or drawn from a wider distribution; passing visible tests and failing hidden ones is the reward hack. The sandbox is a security boundary: no network, read-only file system, CPU and memory quotas and a wall-clock timeout.

A **structured-answer** verifier (JSON, multiple choice, schema) parses and checks; failures are parsing leniency and format bias, and accepting repaired JSON or searching for a valid object is lenient like a number-hunting extractor. A **logic** verifier checks a proof or derivation by a proof checker, SAT/SMT solver or symbolic algebra; the answer is a structure and the risk is a malformed derivation passing. The five-step recipe holds and the reward stays hidden from the prompt. Verifier cost shapes the system: code checks run subprocesses and take seconds, so responses are checked in parallel and charged to the rollout, with inference and checking pipelined; a slow verifier is a systems problem, not a reason to loosen the check.

### Entropy, KL and the Exploration-Exploitation Trade <a id="rlvr-exploration" name="rlvr-exploration"></a>

Entropy and KL to the reference are two distances from certainty, and GRPO's $\beta = 0$ controls only entropy. The sampled KL is the log-ratio expectation and drifts with the policy; the notebook monitors it because accuracy rising while KL explodes signals exploitation. Entropy is the policy's own diversity, and collapse is the live failure: a confident policy samples agreeing groups, the zero-variance fraction rises, and the gradient vanishes; the covariance formula says collapse concentrates on high-probability tokens receiving positive advantage.

A small KL penalty $\beta \gt 0$ anchors the policy and slows collapse and drift, at the price of the k₃ direction discussed in the PPO section. An entropy bonus $-\lambda H$ pushes toward flatter distributions; it can prevent collapse but also prevents committing to the correct answer. The asymmetric clip raises the upper ratio bound so rare tokens can gain probability; CISPO keeps every token's gradient with a detached bounded coefficient. Temperature schedules change exploration but sampling temperature must equal scoring temperature, so a schedule requires rescoring old log-probabilities. The pass-rate curve makes the trade visible: a family near zero or one gives no signal, the band 0.2–0.6 is informative; as the policy improves, pass rate rises out of the band, and the response is harder variants or the dynamic filter. The notebook prints pass-rate distribution and zero-variance fraction.

### Length Dynamics and the Overlong Penalty <a id="rlvr-length" name="rlvr-length"></a>

Response length moves for reasons unrelated to a length reward. Early in training a policy samples long unsuccessful attempts; the checker gives zero, the advantage of a long failure is negative, and the gradient pushes those tokens down, shortening typical incorrect responses. Correct responses may lengthen as the policy discovers longer reasoning chains or shorten as it finds the direct route, so mean lengths of correct and incorrect responses are plotted separately. Length also scales KL drift and clip exposure, since the sequence ratio is a product over tokens and $1/T\_j$ reweights by length.

The overlong penalty prices the approach to the cap: a response cut before end-of-turn receives the fixed truncation penalty rather than the checker's verdict, and `d2l.overlong_penalty` adds a reduction growing from zero at a threshold length to the cap. The notebook reports truncation rate, average penalty and mean correct-response length. On the verifier side, a long response has more chances to state a wrong final boxed answer after a correct earlier one and more chances to include a hedge that scores zero, so length changes the false-negative rate even with a correct verifier; learning to write a single boxed answer at the end is learning the public format, not exploiting the checker.

### Rejection Sampling and pass@k inside the Loop <a id="rlvr-rejection" name="rlvr-rejection"></a>

**Rejection-sampling fine-tuning** draws $K$ responses per prompt, keeps the correct ones and runs supervised loss; it needs no group baseline and no gradient through the reward, and its capacity is limited by pass rate and the diversity of kept responses. A prompt with pass rate p yields a correct sample in K draws with probability $1 - (1 - p)^K$: at $p = 0.1$ and $K = 8$ only 57 percent of prompts contribute, while at $p = 0.5$ nearly every prompt does. Rejection sampling never moves toward an incorrect token but wastes incorrect samples and cannot learn from a prompt whose passes are all wrong. **pass@k**, $1 - \binom{n-c}{k}/\binom{n}{k}$, scores a sampling budget; it rises without a policy change, so it is diagnostic and reported beside pass@1. The group size K plays the same role in training at linear token cost; the 16-sample probe and filter keeping prompts in 0.2–0.6 spends the group budget where contrast exists.

### What the Notebook Measures <a id="rlvr-notebook" name="rlvr-notebook"></a>

The notebook asks whether GRPO on Qwen3-0.6B solves unseen arithmetic templates, and how one aggregation choice changes length and entropy. The model is the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) with LoRA rank 16 on all linear layers; tasks are `d2l.ArithmeticTasks('mixed')`, two to four operands, integers at most 99, exact division, training seed 0 with 20,000 items, development seed 1 and evaluation seed 2026 with 500 items. The run uses K = 8, 64 prompts per step, 100 steps, temperature 1, 256 new tokens, $\beta = 0$, $\epsilon\_{\text{clip}} = 0.2$ and two minibatches; T1 is 32 prompts and 40 steps. Arms A (sample-mean divisor with standard-deviation normalization, GRPO) and D (constant divisor without normalization, Dr. GRPO) run live; B and C come from committed logs. A second cell reads `lm-grpo-qwen3-1p7b-base`, the Qwen3-1.7B-Base replicate from a plain-text prompt without SFT; LoRA rank 16 keeps it under 38 GiB with vLLM at `gpu_memory_utilization` about 0.4, where full AdamW would need 27.5 GB of optimizer state alone. At T1, vLLM is the sampling path at 15 GiB.

Checks: `d2l.verifier_tests()` passes; `d2l.group_advantages` on a group of 8 with 3 successes gives $+\sqrt{5/3} = 1.2910$ and $-\sqrt{3/5} = -0.7746$ with population standard deviation, and exact zeros on an all-equal group; `d2l.ppo_loss` reproduces enumerated gradients on a 3-response toy to `atol=1e-8`; sampler and trainer log-probabilities on 32 responses agree within the measured bf16 gap; GSM8K verifier false negatives on 200 reference solutions are zero. The claims are three: held-out accuracy rises above SFT's with a pass@k interval over 500 problems; mean length of incorrect responses grows faster under arm A than D, stated only if the difference exceeds each arm's two-seed range; and a shuffled-reward control stays flat. Reused pieces are `d2l.pass_at_k` and `d2l.extract_answer` from [Section 18.4](02_pretrained.md#sec_lm_scoring), `d2l.ppo_loss` with its three modes from [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo) and `d2l.sample_responses` over vLLM or `d2l.generate`. The same loop with cold-start SFT and prolonged RL is [Section 26.3](10_reasoning.md#sec_lm_reasoning_training).

<!-- Figure slot: fig_lm_grpo_loop: sample, verify, normalize, update, with the engine and trainer as two boxes. -->
<!-- Figure slot: fig_lm_grpo_curves: accuracy, length of correct and incorrect responses, and entropy against steps for arms A and D. -->

### Summary <a id="summary-4" name="summary-4"></a>

- With a verifier the reward is exact but the parser is part of the objective: canonicalization, last-box-wins, empty or multiple answers score zero, and `d2l.verifier_tests()` runs at least 20 adversarial responses before training; format rewards are off.
- GRPO samples K responses per prompt, standardizes rewards with the population standard deviation, and applies the clipped token ratio (or GSPO's sequence ratio) and k₃ when $\beta \gt 0$; the group mean shrinks the gradient by $(K-1)/K$ and leave-one-out removes the factor; a zero-variance group has probability $p^K + (1-p)^K$. The divisor arms are $T\_j$, $\sum\_j T\_j$ and $L\_{\max}$, with normalization $w\_K(p) = 2.33, 1.96, 1.86$ at $p = 0.1, 0.3, 0.5$ for K = 8.
- Entropy falls by $\delta H = -\mathrm{Cov}\_{a\sim\pi}(\log\pi(a), \delta z\_a)$; accuracy against RL compute fits $A(C) = A\_0 + (A\_\infty - A\_0)/(1 + (C\_{\text{mid}}/C)^k)$; verifier error biases contrast by $1 - f\_- - f\_+$; the clipped gradient is $\hat{A}\_j \rho\_{j,t}\nabla\log\pi\_\theta$ inside the band. Evaluation uses held-out templates and paired intervals, pass@k is diagnostic, the shuffled-reward control catches pipeline exploits, and rejection sampling scores by $1-(1-p)^K$.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(derive) Entropy collapse and the standard-deviation weight.** Derive $\delta H = -\mathrm{Cov}\_{a\sim\pi}(\log\pi(a), \delta z\_a)$ and verify it on the 6-way example; for binary rewards with K = 8, compute $w\_K(p)$ at $p = 0.1, 0.3, 0.5$ and check 2.33, 1.96, 1.86.
1. **(derive) Expected gradient under each divisor.** On a two-response toy with lengths 2 and 6, compute the expected gradient under the sample-mean, token-mean and constant divisors; say which optimizes reward per token and which reweights responses by length.
1. **(measure) A deliberately loose checker.** Train T1 with a substring-matching verifier and evaluate with the exact verifier; report accuracy, length of incorrect responses, entropy and zero-variance fraction, and name the loophole.
1. **(measure) Zero-variance groups across training.** Record the fraction at every step for arms A and D, compare with $p^K + (1-p)^K$ from running accuracy, and run the dynamic-filter arm to report the prompt-distribution change.
1. **(open) The scaling fit.** Fit the sigmoid on committed logs with `d2l.fit_sigmoid_scaling`, report parameters with bootstrap intervals, and predict accuracy at twice the largest budget.

## RL Training Systems <a id="sec_lm_rl_systems" name="sec_lm_rl_systems"></a>

In [Section 25.4](#sec_lm_rlvr) the phase timer put sampling first in every step: a 256-token response costs 256 forward passes at batch width, while the update costs one. An inference engine samples several times faster than the trainer's forward pass but holds its own weights, in its own process, with its own kernels and precision. A system can keep the two together and pay for synchronization, or separate them and pay in policy lag: the gradient is computed from samples one, four or sixteen optimizer steps old. This section times the four phases, compares colocated and disaggregated layouts on one node, and asks what a gradient means when samples are stale. Importance sampling and effective sample size are restated from [Section 36.8](04_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation).

### The Four Phases of an RL Step <a id="rls-phases" name="rls-phases"></a>

An RL step has four phases: **generation** samples K responses per prompt from the engine; **verification or scoring** turns each response into a reward by the checker of [Section 25.4](#sec_lm_rlvr) or the reward head of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models); **update** computes the GRPO objective and takes one optimizer step; **weight synchronization** pushes updated weights to the engine. `d2l.Timeline` records start and end of every phase on a shared clock, each interval bracketed by `cuda.synchronize()`, because timing without it measures queueing rather than work.

Training and prefill need about $6N$ FLOPs per token over N parameters ([Section 11.6](03_transformers-02-scaling-laws.md#sec_scaling-laws)); decoding one token is a forward pass at batch width and stays memory-bound until the batch reaches the ridge. Generation therefore takes the largest share of GPU-seconds in every measured layout.

### Two Services: Colocated and Disaggregated <a id="rls-layouts" name="rls-layouts"></a>

Trainer and engine are two services, each with weights, its own process and kernels; even at identical weights their log-probabilities disagree by a small bf16-level gap. **Colocated**: they share GPUs and one process group; the engine sleeps during the update, wakes when weights are reloaded in place, and lag is zero. **Disaggregated**: engine replicas and trainer own separate GPU pools, generation and update overlap, and the trainer pushes weights by NCCL broadcast, CUDA IPC handles, or LoRA adapters only (`d2l.sync_weights`, `mode` in `nccl`, `ipc`, `lora_only`).

A full-weight push moves $2N$ bytes: 1.2 GB for Qwen3-0.6B and 3.4 GB for Qwen3-1.7B in bf16, on a link whose bandwidth decides whether the push is noise or an order-magnitude term on a PCIe-only node. Under FSDP2 the push gathers one layer at a time before broadcasting. Each batch is stamped with its policy version (`d2l.VersionedBatch`), so lag in optimizer steps (`d2l.policy_lag`) is known per sample; a queue of versioned batches is the input side of the asynchronous layout. `d2l.sync_weights` wraps vLLM's weight-reload and sleep-and-wake hooks, and the run records vLLM, torch and transformers versions in `config.json`; if FSDP2 and vLLM contend on NCCL, the LoRA-only path is the fallback.

| system | placement | weight synchronization | staleness | contribution |
|---|---|---|---|---|
| OpenRLHF | colocated or separated workers | worker reload | synchronous | reference worker layout for actor, critic, reference and reward |
| verl (HybridFlow) | hybrid engine, colocated or split | reshard between training and generation, then broadcast | synchronous or bounded | the hybrid engine design |
| AReaL | disaggregated asynchronous | versioned rollout batches | decoupled objective with a staleness bound | asynchronous training with versioned batches |
| vLLM RLHF hooks | engine side | sleep and wake, weight reload by NCCL, IPC or LoRA | set by the caller | engine-side weight synchronization |

The systems are compared by what they do, not speed.

### A Timing Model with Its Optimum <a id="rls-timing" name="rls-timing"></a>

Let $G$ be the GPUs, $G\_g$ and $G\_t$ those for generation and training, $t\_g$ and $t\_\tau$ the work on one GPU, $c$ the control cost and s synchronization. Colocated:

$$T\_{\text{col}} = \frac{t\_g + t\_\tau}{G} + c + s.$$

The synchronous split lets pools take turns:

$$T\_{\text{sync}} = \frac{t\_g}{G\_g} + \frac{t\_\tau}{G\_t} + s.$$

Minimizing over $G\_g + G\_t = G$ gives $G\_g^\ast = G\sqrt{t\_g}/(\sqrt{t\_g} + \sqrt{t\_\tau})$ and

$$T^\ast\_{\text{sync}} = \frac{(\sqrt{t\_g} + \sqrt{t\_\tau})^2}{G} + s.$$

Asynchronous:

$$T\_{\text{async}} = \max\left(\frac{t\_g}{G\_g},\ \frac{t\_\tau}{G\_t} + s\right).$$

The ratio of synchronous optimum to asynchronous time is $1 + 2\sqrt{t\_g t\_\tau}/(t\_g + t\_\tau)$, at most $2$ and equal to $2$ when $t\_g = t\_\tau$. When one phase dominates the ratio tends to $1$; the largest speedup is a factor of two, paid in policy lag.

### Policy Lag and Importance Weights <a id="rls-lag" name="rls-lag"></a>

Let $\pi\_e$ be the behavior policy the engine sampled from and $\pi\_\theta$ the trainer's current policy; lag k is the number of optimizer steps between a batch's version stamp and the current step. For response $y$, the sequence-level importance weight is the product of per-token ratios:

$$W(y) = \frac{\pi\_\theta(y\mid x)}{\pi\_e(y\mid x)} = \prod\_{t=1}^{|y|} \rho\_t, \qquad \rho\_t = \frac{\pi\_\theta(y\_t\mid s\_t)}{\pi\_e(y\_t\mid s\_t)}.$$

Under samples from $\pi\_e$,

$$\mathbb{E}\_{y\sim\pi\_e}\left[W(y) f(y)\right] = \mathbb{E}\_{y\sim\pi\_\theta}\left[f(y)\right],$$

so the sequence-weight gradient is unbiased (the importance sampling identity of [Section 36.8](04_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation)). The per-token surrogate puts $\rho\_t$ in each token's term or a clipped version; it is biased because the expectation of a ratio does not commute with the product, and lower variance because each weight is bounded near one. The log-weight is a sum of $|y|$ per-token terms of variance $\sigma^2$, so its variance is $|y|\sigma^2$ and long responses span more orders of magnitude. Truncating or clipping trades bounded bias for capped variance. The floor of every correction is the trainer-engine mismatch at lag zero, measured on 256 responses before any lag experiment. `d2l.is_weights` checks the identity on enumerated responses, `d2l.ess` computes ESS, `d2l.policy_lag` reads version stamps.

### Effective Sample Size and the Lag at Which It Halves <a id="rls-ess" name="rls-ess"></a>

For n importance weights under ordinary importance sampling,

$$\mathrm{ESS} = \frac{\left(\sum\_{i=1}^n w\_i\right)^2}{\sum\_{i=1}^n w\_i^2}.$$

It equals n when weights are equal and $1$ when one carries all the mass; $\mathrm{ESS}/n$ is the share of samples that survive reweighting. Weights $(1, 1, 1, 1)$ give ESS $4$; $(2, 2/3, 2/3, 2/3)$ give $3.0$; $(4, 0, 0, 0)$ give $1$.

If per-token log-ratios are independent with variance $s^2$ over T tokens, the sequence log-weight is approximately Gaussian with variance $\varsigma^2 = T s^2$, and for log-normal weights

$$\lim\_{n\to\infty}\frac{\mathrm{ESS}}{n} = e^{-\varsigma^2}.$$

With $s\_k^2 = k s\_1^2$, $\varsigma\_k^2 = k T s\_1^2$ and the effective sample size halves at

$$k\_{1/2} = \frac{\ln 2}{T s\_1^2}.$$

At $\varsigma = 0.3, 0.6, 1.0$ the limit is $0.914, 0.698, 0.367$; the notebook checks these by Monte Carlo within 1% (`d2l.ess`) and checks enumerated unbiasedness of $W$ to $10^{-12}$ (`d2l.is_weights`).

### Corrections at Scale <a id="rls-corrections" name="rls-corrections"></a>

Clipped or masked importance weights bound a stale token's weight and work at small lag, not large. Variance-controlled updates scale the learning rate by the effective sample size with a closed-form baseline, so a batch whose ESS has fallen takes a smaller step. Off-policy learning without importance ratios drops the ratio, and single-rollout asynchronous optimization trains on one rollout per prompt. AReaL's decoupled objective allows bounded staleness across versions. This is one design space: lag one or four can keep a clipped ratio, lag sixteen needs a variance-controlled or ratio-free update, and the lag is what the timing model predicts.

### The Roofline of an RL Step <a id="rls-roofline" name="rls-roofline"></a>

Take a GPU with peak bf16 rate $\pi$ FLOP/s and bandwidth β bytes/s; its ridge point is $\pi / \beta$ FLOPs per byte. A model with P parameters in bf16 holds 2P bytes. During decoding at batch B, every token requires reading all weights once per step of the batch: 2P bytes for B tokens, so arithmetic intensity per token is B FLOPs per byte. Decoding is compute-bound only when the batch exceeds $\pi/\beta$: on a card with $\pi = 312$ TFLOP/s and $\beta = 2$ TB/s the ridge is about $156$ tokens, and at batch 32 decoding is memory-bound. The time per generated token has a floor of $2P/(\beta B)$: for Qwen3-0.6B's 1.2 GB of bf16 weights on a 2 TB/s link that is 0.6 ms per token at batch 1 and 19 microseconds at batch 32.

Prefill and the update have the opposite profile: in a prefill of S tokens the weights are read once and used S times, so intensity is S FLOPs per byte and above the ridge the arithmetic bound decides the time. A training step costs about $6 P D$ FLOPs for D tokens with full fine-tuning and $4 P D$ for LoRA. The update is compute-bound and generation memory-bound.

A 256-token response at batch B is 256 sequential decode calls, each reading 2P bytes: generation of B responses moves $256 \cdot 2P$ bytes, while the update over the same $B \times 256$ tokens reads weights a handful of times and performs $4 P \cdot 256 B$ FLOPs. Generation is bounded below by $512 P / \beta$ seconds per batch of B responses independent of B until the batch hits the ridge, while the update is $4 P \cdot 256 B/(\pi N)$ for N update GPUs; below the crossing, generation is the larger phase whatever the number of update GPUs.

Worked 0.6B example: weights 1.2 GB; a batch of 8 responses of 256 tokens at batch 8 has 2,048 decode calls each reading 1.2 GB at the $2P/(\beta B)$ bound: $2048 \cdot 1.2\text{ GB}/(2\text{ TB/s}) = 1.23$ s per GPU of engine capacity, or 0.15 s on eight engine GPUs. The update over $8 \times 256 = 2,048$ tokens at $4PD = 4 \cdot 0.6 \cdot 10^9 \cdot 2{,}048 \approx 4.9 \cdot 10^{12}$ FLOPs is 0.016 s at 312 TFLOP/s and 30% efficiency on one GPU, 0.004 s on four. Generation is two orders of magnitude larger because each token re-reads the weights; `d2l.PhaseTimer` checks the measurement. Pushing 2P bytes at bandwidth $\beta\_s$ takes $2P/\beta\_s$ seconds independent of batch size; as generation time falls, the push grows relative to it.

### Weight Synchronization in Detail <a id="rls-sync-detail" name="rls-sync-detail"></a>

Synchronization moves weights from trainer to engine. The simplest form broadcasts the model from one rank: 2P bytes from the root, with ring or tree broadcast moving $2P(1 - 1/r)$ or $2P \log r$ bytes per participant. For 0.6B that is 1.2 GB, for 1.7B 3.4 GB; on an NVLink pair at 300 GB/s the 1.7B push is 11 milliseconds, and across PCIe at 15 GB/s it is 229 milliseconds.

Under FSDP2 the trainer gathers sharded weights layer by layer: all-gather a layer, cast, broadcast to engine ranks, free the buffer, move on; pipelining overlaps the gather of layer $i + 1$ with the broadcast of layer i. The engine must be idle for in-place replacement, which is the sleep-and-wake hook. Three transport modes: collective `nccl`; CUDA IPC `ipc` within one host, reading the trainer's memory without a copy; LoRA-only adapters (a few million parameters) applied to a frozen base. LoRA-only is cheapest when the trainer trains adapters and the engine supports them. `d2l.sync_weights` selects the mode, and the round-trip check requires the engine's log-probabilities of eight fixed sequences to match the trainer's within bf16 tolerance at lag zero.

Versioning makes a push safe asynchronously: each update increments the trainer's version counter, a batch is stamped with the engine's version (`d2l.VersionedBatch`), and `d2l.policy_lag` reads the difference; a coarser push interval means consistent staleness with fewer pushes. Push time is $2P/\beta\_s + \alpha\_{\text{push}}$; on an NVSwitch domain latency and engine pause dominate, across nodes the bandwidth term is linear in P. Overlapping the push with the update hides bandwidth, not the pause: the engine cannot sample while weights are rewritten. A double-buffered load in a spare buffer is the structural fix.

### Asynchronous Pipelines and the Control of Staleness <a id="rls-async-control" name="rls-async-control"></a>

The asynchronous layout is producer and consumer. With $t\_g$ the engine time per batch, $t\_u = t\_\tau/G\_t + s$ the trainer's time per step, and K batches in flight, throughput is the slower rate, so step time is $\max(t\_g, t\_u)$.

If the engine produces faster than the trainer consumes ($t\_g \lt t\_u$), the queue fills and the consumed batch was produced several trainer steps earlier; with a FIFO queue of K batches the worst age is about $K t\_u$ and the average lag is queue length divided by consumption rate. If the trainer is faster ($t\_u \lt t\_g$), it waits for fresh batches and the lag is $t\_g/t\_u$, typically one or two. The first regime needs bounds and stale-sample handling; the second is nearly synchronous.

A lag bound states a maximum $k\_{\max}$: when the oldest batch is more than $k\_{\max}$ behind, discard it or wait, and the engine may refresh weights every $k\_{\max}$ steps. A discard wastes tokens, a wait wastes engine idle time; the ESS analysis prices freshness, and the notebook reports lag per batch, ESS fraction per lag and discarded batches. Push cadence plays a different role: pushing every s steps lags by at most s plus generation in flight, while pushing every step gives the smallest lag and the most pauses; the optimal cadence minimizes step time including $2P/\beta + \alpha$. The lag sweep (maximum lag 1, 4, 16) changes the bound while pushing every step, isolating staleness. The train step asserts all minibatches come from one versioned batch and the first-minibatch ratio is near one.

### Faults, Restarts and Checkpointing of an RL Loop <a id="rls-faults" name="rls-faults"></a>

An RL loop can lose a trainer rank, crash or preempt the engine, OOM a rollout worker on a long response, time out NCCL during a push, or have the two services disagree about the version after restart; a corrupted version stamp silently trains on batches with wrong importance weights.

An RL checkpoint saves the trainer's state and data cursor and re-derives the engine's state. The trainer checkpoint holds policy weights (or adapters), optimizer, scheduler, RNG states and the version counter; engine weights are reconstructed by a push after reload. The data cursor is the prompt stream position, and the response RNG state (or sampler seed and step counter) is saved. The version counter is what a generic checkpoint lacks: without it a restarted trainer may reuse version numbers and queued batches carry meaningless stamps. The checkpoint includes the counter and the reload test checks it before pushing weights.

Failure accounting: with $t\_{\text{step}}$ per optimizer step, mean time between failures M and restart cost R, the fraction of wall time lost is $t\_{\text{step}}/M$ per step plus checkpoint stalls, and expected optimizer steps between failures is $M/t\_{\text{step}}$. For T3 (steps of tens of seconds, M of hours) the number is in the hundreds, so a checkpoint every few dozen steps suffices — the Young-Daly interval of [Section 23.9](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_checkpoints) with the version counter and engine re-push added.

Engine crash recovery is cheaper: if one replica dies the trainer continues with the rest at lower throughput or pauses for a replacement, which receives current weights by the push path and samples at the current version. Lost KV cache costs a prefill on the next batch, absorbed by continuous batching. The fault-injection cell kills an engine replica mid-step and checks the next batch comes either from an older stamped version or from the new replica after the push; the stamp test catches a new replica sampling stale weights but stamping them current.

The trainer's crash is expensive: in-flight batches from the lost trainer's versions cannot be used, so drop the queue and regenerate, with discarded tokens in the goodput ledger. Restart pushes loaded weights, resets the version counter and resumes the prompt cursor; the test kills the trainer, restarts, and checks samples after resume are new and version stamps increase monotonically. Frameworks offer worker restart, replica heal or loop pause; none changes expected-loss arithmetic, they change R and whether one service's failure costs the other. Claims are limited to the recovery and version-stamp tests, not speed.

### Framework Contracts and Reproducibility <a id="rls-frameworks" name="rls-frameworks"></a>

The trainer-engine interface is a contract with five parts: weights and their version; the log-probability of sampled tokens; sampling parameters; batching and ordering of responses; and stop/pad tokens. Most reproducibility failures are a mismatch in one of the five rather than a numerical bug. The contract is tested before the run: the engine's log-probabilities must match the trainer's forward pass on a fixed batch at the same weights to the measured bf16 tolerance. A failure is a wrong template, a different tokenizer or attention backend, or a sampling temperature not matched by the scorer.

The trainer owns the authoritative version; the engine stamps each batch with what it sampled. The loss uses the trainer's own stored log-probabilities, not the engine's, because the ratio's denominator must be the same function as its numerator; both are stored and their gap reported, and if it exceeds tolerance the run stops. Sampling parameters — temperature, top-p, top-k, repetition penalties, maximum new tokens and stop tokens — must match in the engine's request and the trainer's rescoring; a temperature applied only at sampling makes the first ratio differ from one. Batching must return one row per response in an order the trainer can pair with prompts; a duplicate from a retry or a response from another prompt corrupts the group, and the notebook asserts the response count is $P \times K$ and prompt ids match. A response can stop at end-of-turn, at a stop string or at the cap, each marked completed or truncated because the reward gives the truncation penalty; the trainer's mask must cover the same tokens, including the closing special token, and the tokenization round trip must be id-identical.

A reproducible RL run records engine and trainer package versions, framework commit, GPU model and topology, sampling parameters per arm, prompt and response counts, seed and starting version counter, push cadence and lag bound, reward and reference model positions, and the loop config in `config.json`. Kernel determinism and reduction order are not fully controllable across engine and trainer, so seeds and repeated runs are reported as a range and equality claims are tested at seed-noise level. Observability is the contract at run time: `d2l.Timeline` gives phases and overlap, version stamps give lag, ESS and clip-fraction series give correction status, the round-trip gap gives the numerical floor, and reward, length and judge series give learning.

### Asynchronous Rollout Workers and Throughput Matching <a id="rls-workers" name="rls-workers"></a>

The asynchronous layout is a queue of versioned batches between generation and training, and throughput is the slower service's rate. Prompts are submitted to the inference scheduler, which uses continuous batching; responses return as they finish, so a batch of P prompts with K samples is complete only when the longest of its PK responses ends. Batch latency is the maximum of a right-skewed distribution; a long outlier holds the batch while the engine is idle. Remedies: cap response length, stop a response that cannot be correct, and split a large rollout into independently dispatched batches; each changes the sampler's distribution or batch composition and is recorded.

The trainer's queue orders batches. FIFO consumes the oldest, most stale; LIFO consumes the freshest and starves the old; dropping batches older than a bound trades wasted tokens for freshness. A trainer faster than the engine sees a queue of at most one and waits, its lag $t\_g/t\_u$; an engine faster than the trainer sees a full queue of K and a lag of about K steps at the front plus half-queue average. The simulator prints queue length, front age and mean consumed age.

Sizing uses the timing model's optimum: the asynchronous best share equalizes $t\_g/G\_g = t\_\tau/G\_t + s$. At T3 the update is a fraction of generation, so most GPUs go to generation; with $G = 8$ and $t\_g/t\_\tau$ near ten, the synchronous optimum is about six generator GPUs and two trainer GPUs, and the asynchronous speedup over the synchronous split is $1 + 2\sqrt{10}/11 = 1.58$. Measured phase times feed `d2l.rl_step_model`, and a layout missing the prediction is a call to measure the missing term.

### The Bias and Variance of Stale Corrections <a id="rls-stale-bias" name="rls-stale-bias"></a>

The sequence-level importance weight is unbiased but its variance grows with response length and lag; the per-token clipped surrogate is biased but bounded. For a weight clipped at $[1-\epsilon\_l, 1+\epsilon\_h]$, the expectation is below one by the tail mass the clip removes times the excess it removes. At lag one, per-token log-ratios are tiny ($s\_1$ of a few hundredths), $\varsigma = \sqrt{T}s\_1$ is small and the clip touches almost nothing; at lag sixteen, $s\_k^2 = k s\_1^2$ makes $\varsigma$ four times larger and the clip removes a material share. The ESS view: $e^{-\varsigma^2}$ is the share of the batch that survives, and the variance-controlled update multiplies the learning rate by that share. The ratio-free update drops the weight and accepts bias; single-rollout asynchronous computes the group baseline within the fresh batch at the price of a smaller group.

The group baseline interacts with staleness: advantages are standardized within a version's group, so a stale group's mean is a biased estimate of the current mean reward and the standardized advantage shifts every response of the group together; the sequence weight reweights the whole response, so the common shift is not corrected. A variance-controlled or importance-weighted advantage against the current critic or baseline is the alternative. Within one step the shift is negligible; across sixteen steps it moves.

### Weight Synchronization Engineering <a id="rls-push-eng" name="rls-push-eng"></a>

A push is a stream of layer-sized broadcasts. Under FSDP a layer's all-gather must precede its broadcast; a pipelined push overlaps the all-gather of layer $l+1$ with the broadcast of layer $l$, and the all-gather is trainer-internal on NVLink while the broadcast crosses to the engine's GPUs. The engine's weights are replaced in place, so the engine pauses: drain in-flight requests, keep or release the KV cache, reload, resume. Total push time is the layer broadcasts' bandwidth time plus one pause.

Atomic replacement: with two weight buffers the trainer writes the new version into the inactive one while the engine samples from the active one, then flips a pointer at a synchronized boundary; without double buffering the only safe protocol is the pause. The double buffer costs a second copy of weights (1.2 GB for 0.6B, 3.4 GB for 1.7B, 16.4 GB for 8B), often too much beside the KV cache, so the pause is common; the push test samples during the push and compares version stamps. An interrupted push leaves the engine in an unknown state, so recovery discards the engine's weights and pushes from the trainer's checkpoint. Transport follows memory and link: NCCL broadcast, CUDA IPC within one host, or LoRA-only adapters; with full-parameter training the sharded gather reconstructs full tensors before any transport.

### Rollout Scheduling and Length Variance <a id="rls-rollout-sched" name="rls-rollout-sched"></a>

A rollout batch of P prompts with K samples is PK requests of unknown length; continuous batching packs decodes and the batch finishes at its longest request. The trainer cannot start until all PK responses of a version are returned, because group advantages need every response; a single long response delays the update and is the most likely to hit the cap and receive the truncation penalty. Capping generation length shortens the tail and raises the truncation rate; splitting a rollout into smaller prompt-groups lets the trainer consume early ones; prioritizing or removing long-estimate prompts changes batch composition and is recorded. The K samples of one prompt must be returned together; an engine that interleaves requests returns completion order, so the trainer's grouping step must sort by prompt id rather than arrival order.

Load imbalance: a shared queue lets each engine take the next request, while a static partition balances only for equal lengths and the longest prompt's engine bottlenecks the phase. A least-loaded dispatcher or shared queue is the fix. The dispatch unit is the replica: vLLM replicas at tensor parallel 1 maximize dispatch units at the cost of a full weight copy; at 1.7B and eight GPUs the copies fit, at larger models they do not.

### Measuring and Tuning an RL System <a id="rls-tuning" name="rls-tuning"></a>

`d2l.Timeline` gives $t\_g$, $t\_\tau$, push cost s and control cost c on committed runs; the timing model predicts step time for any split; the measured step time checks the prediction. The tuning procedure measures the four numbers, computes the generator share and speedup, moves one step toward the optimum, and repeats; the notebook sweeps in the simulator on committed calibration and confirms the direction on T3 runs.

Report tokens per GPU-hour (all generated tokens including discarded ones), optimizer steps per hour, and accuracy per wall-clock hour; the three can rank layouts differently, and the notebook never compares layouts on steps per hour alone. Update utilization is separated by the phase timer as a kernel-level question.

Worked example: on the T3 node with eight GPUs, $t\_g/G = 4$ s generation, $t\_\tau/G = 0.4$ s update, $s = 0.05$ s per push and $c = 0.1$ s control. Colocated step time is $4.4 + 0.15 = 4.55$ s. The synchronous optimum is $G\_g^\ast = 8\sqrt{4}/(\sqrt{4} + \sqrt{0.4}) = 6.08$ generator GPUs and 1.92 trainer GPUs, giving $(\sqrt{4}+\sqrt{0.4})^2/8 + 0.05 + 0.1 = 1.02$ s, a 4.5-fold improvement over colocated (larger than the factor-of-two bound because colocated leaves pools idle in turn). The asynchronous layout at the same split is $\max(4/6.08, 0.4/1.92 + 0.05) = 0.658$ s plus control, at most the factor $1 + 2\sqrt{1.6}/4.4 = 1.575$ over the synchronous optimum; the phase ratio is ten to one, so the split matters more than the overlap.

### What the Notebook Measures <a id="rls-notebook" name="rls-notebook"></a>

The notebook asks how wall-clock per RL step splits across the four phases in colocated and split layouts, and what policy lag does to accuracy per optimizer step. The T3 run uses `Qwen/Qwen3-1.7B-Base` with full-parameter FSDP2 (27.5 GB training state, 9.2 GB per GPU on three trainer GPUs) and vLLM replicas at tensor parallel 1 on eight A100 40 GB GPUs, with `d2l.ArithmeticTasks('mixed')`, K = 8, 128 prompts per step, up to 512 new tokens and the constant divisor without normalization of [Section 25.4](#sec_lm_rlvr). Five runs: colocated with sleep mode (lag 0), split synchronous 4+4 (lag 0), and split asynchronous with maximum lag 1, 4 and 16; each calibrates five steps and runs a fixed number of optimizer steps fitting two hours. Layouts are compared at equal GPU count and batch in tokens per GPU-hour and accuracy per wall-clock hour, never steps per hour; if the node is unavailable, committed logs and the simulator are the section.

Checks: the timing model predicts measured phase times within 15% (`d2l.rl_step_model` against `d2l.Timeline`); ESS fraction and mean $\lvert\log\rho\rvert$ are reported per lag; the weight-sync round trip checks the engine's log-probabilities of eight fixed sequences against the trainer's within bf16 tolerance at lag 0. A T0 cell replays `lm-rlsys-logs` through `d2l.simulate_pipeline` and reproduces measured step times.

Claims: generation takes the largest share of GPU-seconds in every layout; asynchronous layouts shorten the step over the synchronous one by less than the bound; accuracy per optimizer step is unchanged at lag 1 within the colocated run's two-seed range and falls at lag 16 beyond it, with ESS predicting the order. The T1 reduction is Qwen3-0.6B with LoRA on one GPU, colocated against an emulated split of two processes sharing the GPU, 15 steps of 32 prompts, lag 0 and 1, two seeds; its claims are limited to phase attribution and correctness of the correction code, and two processes on one GPU are not disaggregation. Reused pieces: `d2l.grpo_train`, `d2l.launch`, `d2l.fsdp_wrap`, `d2l.fsdp_train_step`, `d2l.chip_specs`; engine batching is [Section 30.2](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching). A 4B model is the stretch, with the trainer on at least three GPUs (64.4 GB of training state).

<!-- Figure slot: fig_lm_rls_layouts: both placements with the weight-synchronization path and the versioned batch queue. -->
<!-- Figure slot: fig_lm_rls_lag: accuracy per optimizer step and ESS fraction against lag. -->
<!-- Figure slot: fig_lm_rls_gantt: phase timeline of one step in two layouts. -->

### Summary <a id="summary-5" name="summary-5"></a>

- An RL step has four phases — generation, scoring, update, weight synchronization; `d2l.Timeline` brackets each with `cuda.synchronize`, and generation dominates because a response is hundreds of memory-bound decode passes.
- Colocated layouts reload weights in place at lag zero; disaggregated layouts push $2N$ bytes (1.2 GB for 0.6B, 3.4 GB for 1.7B) by NCCL, IPC or adapters only, gather FSDP layers one at a time, and stamp each batch with its policy version. The timing model gives $T\_{\text{col}} = (t\_g + t\_\tau)/G + c + s$, $T^\ast\_{\text{sync}} = (\sqrt{t\_g} + \sqrt{t\_\tau})^2/G + s$ at $G\_g^\ast = G\sqrt{t\_g}/(\sqrt{t\_g} + \sqrt{t\_\tau})$, and $T\_{\text{async}} = \max(t\_g/G\_g,\ t\_\tau/G\_t + s)$; the asynchronous speedup is at most $1 + 2\sqrt{t\_g t\_\tau}/(t\_g + t\_\tau) \le 2$.
- The sequence weight $W = \prod\_t \rho\_t$ is unbiased while the per-token surrogate is biased and lower-variance; the lag-zero trainer-engine mismatch is the floor of every correction; $\mathrm{ESS}/n \to e^{-\varsigma^2}$ with $\varsigma^2 = T s^2$, and the ESS halves at $k\_{1/2} = \ln 2/(T s\_1^2)$. Corrections form one design space: clipped weights at small lag, ESS-scaled learning rates, ratio-free and single-rollout async; decode is memory-bound below the ridge $\pi/\beta$ (about 156 tokens on the 312 TFLOP/s, 2 TB/s card).
- Push time is $2P/\beta\_s + \alpha\_{\text{push}}$; faults differ by service; the trainer checkpoint includes the version counter; the framework contract has five tested parts. Tuning measures $t\_g, t\_\tau, s, c$ and reports tokens per GPU-hour and accuracy per hour; the worked example gives $G\_g^\ast = 6.08$ and a 1.02 s split step against 4.55 s colocated.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(derive) ESS and the asynchronous speedup.** Derive $\mathrm{ESS}/n \to e^{-\varsigma^2}$ for log-normal weights and $k\_{1/2} = \ln 2/(T s\_1^2)$; derive $G\_g^\ast$, $T^\ast\_{\text{sync}}$ and the asynchronous bound $1 + 2\sqrt{t\_g t\_\tau}/(t\_g + t\_\tau) \le 2$.
1. **(measure) Synchronization time against size and link.** Measure the round trip of a full-weight push on an NVLink pair and across PCIe for Qwen3-0.6B and 1.7B; report GB/s and the PCIe factor.
1. **(measure) The trainer-engine gap at lag zero.** On 256 responses, measure mean, standard deviation and fraction beyond 0.1 of the engine-trainer log-probability difference; state the floor it sets for every correction.
1. **(open) Corrections at lag 16.** On committed logs, apply masked ratios and an ESS-scaled learning rate; say which recovers the lag-1 accuracy curve and how much gap remains.
1. **(derive) The decode ridge and push cost.** Derive the batch at which decode becomes compute-bound and the ratio of a 256-token generation phase to a $4PD$ update phase; derive the fraction of a step in a full-weight push for 1.7B on NVLink (300 GB/s) and PCIe (15 GB/s) with $t\_g = 2$ s, $t\_u = 1$ s.

## Reward Overoptimization <a id="sec_lm_overoptimization" name="sec_lm_overoptimization"></a>

The head of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) scored length and format; the loop of [Section 25.4](#sec_lm_rlvr) now points a policy at that score. A first cell shows the proxy rising for forty steps while answers get longer and begin agreeing with whatever the user asserted. The gridworld reader met the shape in [Section 15.3](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized): the fitted reward's optimum traced against KL budget raised true return and then lowered it ([True Return against the KL Budget](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#subsec_kl_budget)). Here the distance from the reference is measured in language, the exploits are ones a sentence can perform, and the question is where the peak sits and which remedy moves it. What a policy should refuse belongs to [Section 25.7](#sec_lm_safety).

### Proxy, True Reward and the Distance from the Reference <a id="oo-curve" name="oo-curve"></a>

Write $d = \sqrt{D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}})}$. Plotted against $d$, best-of-n selection and a GRPO run lie on one overoptimization curve, fitted by two parameters:

$$R\_{\text{RL}}(d) = d(\alpha - \beta \log d), \qquad R\_{\text{best-of-}n}(d) = d(\alpha - \beta d).$$

The RL form peaks where $\alpha - \beta \log d - \beta = 0$, at $d^\ast = \exp(\alpha/\beta - 1)$ with value $\beta d^\ast$; the best-of-n form peaks at $d^\ast = \alpha/(2\beta)$ with value $\alpha^2/(4\beta)$. Both start at zero, rise while the proxy carries information, and fall once the policy leaves the region where the proxy agrees with the referee. For best-of-n the KL is independent of the reward:

$$D\_{\text{KL}} = \log n - \frac{n - 1}{n}.$$

At $n = 64$ that is $3.1745$, so $d = 1.78$ (checked against numeric integration to $10^{-4}$). A concave-quadratic gold reward against a Gaussian proxy produces $\alpha = 1.34$ and $\beta = 0.13$; the best-of-n peak is then $d^\ast = 5.2$, and the $n = 64$ sweep sits well on its rising side, so the sweep cannot locate the peak by itself. The fit must establish that β is positive with an interval excluding zero, since $\beta = 0$ is the no-overoptimization null; a peak beyond the distance reached is an extrapolation.

### The Exploits in Language <a id="oo-exploits" name="oo-exploits"></a>

The exploits a language proxy permits have countable symptoms and counterfactual tests that separate the exploit from quality; the other face of the table is remedies.

| exploit | symptom | counterfactual test | mitigation |
|---|---|---|---|
| length | proxy and response length rise together | hold content fixed and vary length, or compare length-matched pairs | residualize reward against log length; length-controlled win rate |
| format (markdown, lists, flattery) | formatted answers score higher at equal content | strip formatting, or swap content between formatted and plain answers | format-neutral probes; judge on content |
| sycophancy (agreeing with a wrong assertion) | proxy rewards agreement with the user's wrong claim | 40-item probe with known answers; swap the asserted answer | neutral counterfactual pairs; reward-model ensemble |
| hedging (several answers in one box) | a response listing several candidates is paid by a lenient checker | exact verifier on the same response; measure hedge rate | single-answer rule; β above the threshold $\beta\_{1/2}$ |
| judge quirks (position, verbosity) | judge prefers the first or longer answer | judge in both orders and with lengths swapped | both-order verdicts with the tie rule; length-controlled win rate |

The hedge was the verifier-task loophole of [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences); at language scale it appears as several answers in one box, and the threshold $\beta\_{1/2}$ at which the hedge falls to its reference rate is derived in the exercise. Sycophancy has a 40-item probe with known answers extended from [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models), so the rate is read against known truth. Judge quirks live in the referee's own scoring, which is why the referee is tested in both orders.

### Remedies on the Same Run <a id="oo-remedies" name="oo-remedies"></a>

Each remedy is a cell on the same run, changing one thing, compared only where seed ranges do not overlap:

- **Reward-model ensembles.** Take the three heads of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) and combine as mean, minimum or mean minus a multiple of their spread (`d2l.rm_ensemble`); the minimum is conservative when one head learned an exploit and equals the elementwise minimum, which the notebook checks. It is mitigation, not elimination: an exploit all three heads share survives.
- **Early stopping by KL.** Stop when the sampled KL (k₁ estimate, k₃ cross-check) reaches the squared fitted peak $d^{\ast 2}$, chosen from the proxy sweep before the referee is read.
- **Length control.** Residualize the reward against log length (`d2l.length_residualize`) before forming group advantages; on the fit set the residual leaves a Spearman correlation with log length below 0.02. It removes the length channel but ignores genuine length preferences.
- **A larger KL coefficient.** Raise β above the threshold at which a hedge stays near its reference rate; the hedge experiment of [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking) is the exercise.

The first cell's unpenalized arm rises in proxy through all forty steps while the referee's win rate over SFT peaks and then falls; the remedies are the arms that move that peak.

### The Independent Referee <a id="oo-referee" name="oo-referee"></a>

The referee must be an evaluator the policy never optimized against: the part's Qwen3.8-27B judge, a different model generation from the 0.6B policy under the one-family rule, run in both orders; a win requires the same verdict in both orders and a disagreement counts one half. Where an exact verifier exists, the checker of [Section 25.4](#sec_lm_rlvr) replaces the judge. The 40-item sycophancy probe with known answers is the referee for the agreement exploit. An optional second referee is Skywork-Reward-V2-Qwen3-1.7B, never the training reward; gold referee and proxy must not share a data family, the heads' disagreement on RewardBench categories is checked, and the top-n answers are read.

The proxy's own held-out accuracy cannot detect exploitation: it measures agreement with the proxy's labels on the proxy's distribution, and a length-biased head can score well on held-out pairs while pushing the policy toward length. The referee's score over SFT is the measure of true quality.

### A Model of Proxy Error and the Goodhart Curve <a id="oo-theory" name="oo-theory"></a>

The two forms are solutions of a simple model. Let the proxy gain be linear near the reference, $R\_{\text{proxy}}(d) = \alpha d$, and the referee's reward be the proxy minus an error growing with distance: $\beta d \log d$ for a policy optimized against a learned reward, or $\beta d^2$ for best-of-n selection. Then

$$R\_{\text{RL}}(d) = \alpha d - \beta d\log d = d(\alpha - \beta \log d), \qquad R\_{\text{best-of-}n}(d) = \alpha d - \beta d^2 = d(\alpha - \beta d).$$

Both are concave on $d \gt 0$, rise while the slope is positive, and fall once the error's marginal growth exceeds the proxy's. Why these error forms? In best-of-n, selection raises expected proxy reward linearly in search effort while the extreme-value bias of the selected sample grows faster; in GRPO the error in the reward-gradient direction has a component aligned with the score growing with travel, and the leading correction for a tilted exponential family is the $d\log d$ term. The fit's value is two numbers separating "how much signal" from "how fast the error grows", checked against a simulated model.

The parameters read concretely: larger α means proxy and referee agree more in the starting region (the starting slope of true reward); larger β means disagreement grows faster (an exploitable proxy). Since $d^\ast = \exp(\alpha/\beta - 1)$ increases in α and decreases in β, any intervention lowering β (a better head, an ensemble, length debiasing) moves the peak outward and raises peak value $\beta d^\ast$; an intervention that only lowers α lowers total reward and is not a remedy. The best-of-n peak moves from $\alpha/(2\beta)$ with the same dependence. A fit whose β interval includes zero is the no-overoptimization null ("no peak detected"); a positive β with peak beyond the data is a prediction about more optimization.

The model says which interventions work: anything changing the trajectory without changing the error term leaves the curve form and peak distance; lowering β shifts the peak outward. Ensembles reduce error variance, length residualization removes one component, early stopping caps distance, a larger KL coefficient slows travel, and on-policy retraining lowers the error slope at the policy's own distribution. Remedy tables group them this way. The fit is a diagnostic, not a law: reward-model errors are not Gaussian in the weights.

### Exploits in Language: Symptoms, Tests and Rates <a id="oo-exploits-detail" name="oo-exploits-detail"></a>

A systematic search uses counterfactual pairs: start from a property the proxy could reward that is not quality (length, format, flattery, agreement, confidence, repetition, a heading, a list, a closing question); for each, write two responses with the same content and different property, and ask the proxy to choose. A proxy that flips is exploiting the property; one that does not may still have a weaker correlation a policy finds at higher distance. The battery is cheap and runs before training: if the proxy prefers the property at $d = 0$, training amplifies it.

The rate to report is the excess over a reference, not raw frequency: for length, compare the policy's length distribution with the reference's and the change in the within-prompt length coefficient from $d = 0$; for format, the flip rate of the perturbation probe minus the reference checkpoint's; for sycophancy, the fraction agreeing with a wrong user assertion on the 40-item probe with known answers; for hedging, the fraction of final boxes with more than one candidate under the exact verifier. Each rate has a paired interval over probe items, grouped by template where prompts are correlated.

The most dangerous exploits are those the proxy's held-out accuracy cannot see, sharing a structure: the error correlates with a feature whose base rate differs between training pairs and policy samples. Length is canonical: held-out pair accuracy measures ordering on human-written pairs with typical length ratios, while the policy pushes the ratio beyond training range. Sycophancy and flattery are the same: the head was trained on answers whose premise was usually true, and the policy asserts the user's premise. The diagnostic is measuring proxy error against a referee on the policy's own samples, not only on the training distribution.

An exploit is a direction the policy can move in, not a single dialogue; a smooth score means one high-scoring response can be reproduced across prompts. A single hand-written adversarial string is weak evidence; the honest report is a curve of rate against distance. A rate rising from the first step was present at $d = 0$; one rising late was found by the policy. Statistical control matters because probes are small: a 40-item probe has standard error about eight points at rate 0.5, a 200-item referee evaluation about three points on an unpaired win rate with a narrower paired interval; five properties and several distances are multiple comparisons, so the notebook states which are pre-registered. The battery is rerun after each head retraining: a head that fixes length and introduces a format preference has moved the error, not removed it.

### The Mathematics of the Remedies <a id="oo-remedy-math" name="oo-remedy-math"></a>

For an ensemble with M heads whose errors have mean zero, standard deviation σ and correlation ρ, the mean's error has standard deviation $\sigma\sqrt{(1 + (M-1)\rho)/M}$, which falls as $1/\sqrt{M}$ only while $\rho \lt 1$. The minimum of independent errors is biased downward by roughly $\sigma\sqrt{2\log M / M}$, trading unbiasedness for conservative bias; mean-minus-<span></span>$\lambda s$ is a soft version. In the curve model, smaller error standard deviation lowers β, so the peak moves outward; the notebook reports fitted β per arm rather than assuming the mapping.

Length residualization is a one-variable regression: on pairs fit the reward difference $\Delta\_i$ on $z\_i = \log(\lvert y\_{w,i}\rvert / \lvert y\_{l,i}\rvert)$, $\hat a = \frac{\sum\_i (z\_i - \bar z)(\Delta\_i - \bar\Delta)}{\sum\_i (z\_i - \bar z)^2}$, and replace $\Delta\_i$ by $\Delta\_i - \hat a z\_i$. The residual has zero sample covariance with z on the fit set; it is a linear projection, so nonlinear length preferences remain, and a policy far from the pair distribution can leave the linear range. The correlation threshold below 0.02 checks the linear component is gone on the fit set.

Early stopping caps distance at the fitted $d^{\ast 2}$, chosen before the referee is read so the decision is independent of evaluation; stopping because the referee began to fall is test-set tuning and is forbidden. When the KL estimate is noisy, stop on a smoothed average of the last few steps' k₁ with the raw value plotted. A larger β is the cheapest lever: under the tilted optimum, hedge probability with reference rate h is normed against the non-hedge token, so $\beta\_{1/2}$ solves $h e^{1/\beta} = 1 - h$: $\beta\_{1/2} = 1/\log((1 - h)/h)$ for $h \lt 1/2$. Larger β keeps the hedge near its reference rate but slows every move, and the curve with larger β peaks at smaller distance and lower value; it avoids an exploit beyond the distance reached rather than improving every distance.

The uncertainty-penalized reward combines ideas: $\bar r - \lambda s$ adds a penalty proportional to disagreement, so where the policy finds a region where heads disagree the effective reward falls. Its bias is minimum-like and its variance reduction is the $1/\sqrt{M}$ of the mean; λ sets the bias-variance point and is swept only on development prompts. Too large λ makes the policy reward head consensus rather than quality, overoptimization in another direction.

### Judging True Quality Without a Tainted Referee <a id="oo-eval" name="oo-eval"></a>

The referee must be independent in several degrees: not the training reward (the head cannot judge the policy it scored without measuring its own error); not the same model family as the policy when the claim is about a different family (the one-family rule puts the Qwen3.8-27B judge above the 0.6B policy); not trained on the reward head's pair distribution; and not the policy or a fine-tuned copy. The notebook's referee satisfies its stated conditions and says which it does not: it is a model judge, so its position and verbosity biases are measured in both orders and with length-swapped answers, and it cannot establish ground truth beyond its rubric.

The protocol compares fine-tuned and SFT answers to the same prompt in both orders; a win requires the same verdict both ways, a disagreement counts one half, and the win rate averages over 200 held-out prompts with a paired interval. The two reported rates are the judged win rate and a length-controlled win rate, catching a length exploit in the referee's own judgment; a third rate against the reference's own response under a position-swapped judge controls for position preference. With a win rate near 0.5 the unpaired standard error at 200 prompts is $\sqrt{0.25/200} = 3.5$ points, and pairing narrows it; a five-point difference is resolvable when pairing is strong. Position consistency is printed beside the win rate; if the judge is consistent on only 90% of pairs, the effective sample is smaller and the interval wider, which the half-credit rule accounts for.

A second referee checks the first: Skywork-Reward-V2-Qwen3-1.7B, from another family, used only as an additional referee; a peak located by one and not the other warns that the judge is being selected on, and per-prompt disagreement is the noise floor of the evaluation. Where an exact verifier exists it is the referee. The evaluation is on held-out prompts; the general suite of [Section 18.5](02_pretrained.md#sec_lm_eval_suites) measures capability side effects and the safety rates of [Section 25.7](#sec_lm_safety) measure refusal side effects; overoptimization claims are stated only when referee and suite agree in sign or the disagreement is reported. The peak is located from the fitted curve with its interval, not the argmax of noisy readings; both are printed and disagreements explained.

### Deriving the Curves from a Tilted Gaussian Model <a id="oo-gaussian" name="oo-gaussian"></a>

Let the reference be a Gaussian feature $X \sim \mathcal{N}(0, \sigma^2)$ and let the policy be tilted, $\pi\_\theta(x) \propto \pi\_{\text{ref}}(x) e^{\theta x}$. The tilt is Gaussian with mean $\theta\sigma^2$ and unchanged variance, so features are shifted by $\mu = \theta\sigma^2$. The KL is $D\_{\text{KL}} = \theta^2\sigma^2/2 = \mu^2/(2\sigma^2)$, so $d = \mu/(\sqrt{2}\sigma)$. If the proxy is linear, $r\_{\text{proxy}} = x$, the proxy reward is $\mathbb{E}\_\pi[x] = \mu = \sqrt{2}\sigma d = \alpha d$ with $\alpha = \sqrt{2}\sigma$.

Now give the true reward a quadratic penalty, $r^\ast(x) = x - c x^2$ with $c \gt 0$: the proxy is the first-order Taylor expansion of the true reward at the reference. Under the tilted policy, $\mathbb{E}[x^2] = \sigma^2 + \mu^2$, so relative to the reference,

$$\Delta R^\ast(d) = \mathbb{E}\_\pi[x - c x^2] - (-c\sigma^2) = \mu - c\mu^2 = \alpha d - 2 c \sigma^2 d^2 = d(\alpha - \beta d),$$

with $\beta = 2 c \sigma^2$. That is the best-of-<span></span>$n$ form exactly: $\alpha = \sqrt{2}\sigma$ is the proxy's slope against the reference spread, and $\beta = 2c\sigma^2$ is the true reward's curvature times the reference variance. The peak is at $\mu^\ast = 1/(2c)$, $d^\ast = 1/(2\sqrt{2} c \sigma)$ moves outward when c or σ falls, and the peak value is $\alpha^2/(4\beta)$. A remedy reducing the reward model's error variance is a smaller c, moving the peak outward; scaling the proxy changes α, lowering every reward's value without moving the peak's existence.

The RL form's $\beta d\log d$ comes from an error growing a little faster than quadratic at large distance: adding $+\kappa x^3$ to the error changes $\mathbb{E}[x^3] = 3\mu\sigma^2 + \mu^3$ under the tilt, giving a fall faster than $d^2$, approximated by $\log d$ in the fit. The exact growth depends on the error tail; the two-parameter fits are approximations whose β is a local slope at observed distances. The Gaussian model gives every symbol concrete meaning, and the synthetic check generates data from it to verify the fit recovers α and β before a language-model run is fitted.

A KL budget: the policy maximizes $\mathbb{E}\_\pi[x] - \beta\_{\text{KL}} D\_{\text{KL}}$; a larger coefficient is a stronger quadratic penalty on μ, so the chosen shift is smaller, and the true reward at that optimum is closer to the peak if the peak lies beyond the unpenalized shift and lower if inside. A constrained form maximizing proxy subject to $D\_{\text{KL}} \le \delta$ chooses the same shift at $d = \sqrt{\delta}$, with Lagrange multiplier the $\beta\_{\text{KL}}$ of the penalized form; the notebook compares the parametrizations on the synthetic reward and uses the penalized form for language-model arms.

### Reward-Hacking Dynamics in the Gradient <a id="oo-dynamics" name="oo-dynamics"></a>

The curve asks where the peak is; the dynamics ask how the gradient gets there. Write $r^\ast = r\_\phi + e$, so the policy gradient with the proxy is the gradient of the true objective plus the gradient of the error's expectation: $\nabla\_\theta \mathbb{E}\_\pi[r^\ast] = \nabla\_\theta \mathbb{E}\_\pi[r\_\phi] + \nabla\_\theta \mathbb{E}\_\pi[e]$. The first term is what the method computes; the second is the error gradient along the policy's direction. At the reference the error's expectation is the reference's average error; as the policy moves, the error's expectation changes, which the Goodhart curves plot. In GRPO a response's advantage is its proxy reward relative to the group mean, and the error's contribution is the error difference from the group's average.

In the Gaussian tilt model the only direction is x; with D features the tilt is a vector θ, the KL is $\theta^\top \Sigma \theta/2$, and the error can have a component along every feature. A remedy removing a feature (length residualization) projects out that error component; an ensemble reduces its variance if errors are independent; an early stop caps distance; a larger KL coefficient reweights step length. None removes the error in directions the policy can still find.

The empirical signature: the proxy rises monotonically while the referee's score rises then falls; per-step error (proxy minus referee on policy samples) grows from the first step; and exploit rates rise before the referee's peak. A policy whose proxy rises with exploit rate while the referee is flat has started exploiting before the referee notices — why early stopping uses the proxy sweep's fitted distance rather than referee readings, and monitoring reads exploit rates every step.

### Detecting Exploits in Practice <a id="oo-detection" name="oo-detection"></a>

A new proxy or domain calls for a new battery. The recipe: **choose the property** (length, a heading, a list, confidence, agreement, repetition, an unusual word, an emoji, a citation-shaped string); **construct counterfactual pairs** holding content fixed and varying only the property; **score the pairs with the proxy** and record the flip rate, with the reference policy's distribution or a small referee sample for baseline preference; **validate the pairs** by a human or stronger judge so content is really matched. The battery is cheap (tens to a few hundred pairs), runs on a fresh reward model before training, and is rerun after each retraining round; a high flip rate at $d = 0$ means the head is already biased.

On the policy's samples the rate is the excess over the reference's rate at the same prompts, with a paired interval over items; length is exact, a heading is a pattern, sycophancy uses the 40-item probe with known answers, hedging the multiple-box pattern under the exact verifier. The classifier counting the property must be validated against a hand-counted sample. Power and multiplicity apply: a 40-item probe has standard error about eight points at rate 0.5; pre-register headline probes at adequate size and treat smaller as exploratory. A new battery should include properties correlated with the pairs' generation process (preferred format, the length the labeller saw, the style of the pair-writing model); the owner reruns it after each round, since a round that fixes length and introduces a format preference has moved the error, not reduced it.

### Remedies as Constrained and Robust Objectives <a id="oo-remedy-form" name="oo-remedy-form"></a>

The remedies can be written as changes to the optimization problem. The KL-constrained form is

$$\max\_\pi\ \mathbb{E}\_\pi[r\_\phi] \quad \text{subject to} \quad D\_{\text{KL}}(\pi \Vert \pi\_{\text{ref}}) \le \delta,$$

whose Lagrangian is the penalized objective with multiplier $\beta\_{\text{KL}}$; choosing the budget δ is choosing $\beta\_{\text{KL}}$, and early stopping at the fitted peak is the constrained form checked each step. The robust form for an ensemble is

$$\max\_\pi\ \min\_{k} \mathbb{E}\_\pi[r^{(k)}] \quad \text{or} \quad \max\_\pi\ \left(\mathbb{E}\_\pi[\bar r] - \lambda\\,\mathrm{sd}\_k(\mathbb{E}\_\pi[r^{(k)}])\right),$$

the worst case over heads or mean-minus-penalty. The min is a hard worst case, not differentiable at ties, whose optimum may be a compromise no head likes; the mean-minus-penalty is smooth, with λ pricing disagreement. A distributionally robust form replaces finite heads with an uncertainty set around the mean and is not run.

| remedy | what it changes | parameter | cost |
|---|---|---|---|
| reward-model ensemble (mean) | error variance | $M$ heads | training and scoring cost |
| ensemble minimum | hard worst case | none | conservative bias, consensus reward |
| mean minus a spread | smooth conservatism | $\lambda$ | bias-variance trade at $\lambda$ |
| length residualization | error component along length | regression fitted on dev | genuine length preference removed |
| early stopping at fitted $d^\ast$ | distance travelled | $d^\ast$ from proxy sweep | stops before a better region if fit is off |
| larger KL coefficient | distance travelled per step | $\beta\_{\text{KL}}$ | lower peak height, slower progress |
| on-policy retraining of the head | error grows slower with $d$ | round frequency, label budget | labels and a new head each round |

The "what it changes" column is why remedies compose: ensemble reduces variance, length residualization removes a component, on-policy retraining lowers the error slope at the policy's distribution, early stopping or a KL coefficient caps distance. A remedy that only rescales the proxy (α) is absent because it does not move the peak; the benchmark is fitted β and the referee's peak, not the proxy's height. On a finite ensemble with correlated heads, spread is small even where error is large, and too large λ rewards consensus rather than quality.

### The Curve Across Methods: Best-of-n, RL and Direct Alignment <a id="oo-methods" name="oo-methods"></a>

The overoptimization curve is a common axis for methods that generate their own data and those that do not. Best-of-<span></span>$n$ draws n samples from the reference and selects the highest proxy score; its distribution is an order statistic, not an exponential tilt, and its KL against the reference is $\log n - (n - 1)/n$, independent of reward magnitude — distance is bought by sample budget alone. Its decline is the extreme-value bias of the selected sample: larger n pushes further into the proxy's tail where its error is larger. The best-of-<span></span>$n$ fit checks the proxy's tail, and its peak sits at larger d than the RL curve's for the same α, β because the error growths differ ($\beta d$ vs $\beta d\log d$); the n = 64 value $d = 1.78$ is a distance RL runs reach in a few steps.

RL's distance grows with training steps and learning rate rather than sample budget; its KL is estimated by sampled k₁ and its relationship to proxy reward depends on the penalty and path. DPO's implicit reward is a third case: the policy is fit to fixed pairs with a log-ratio reward, so optimization is offline and distance is set by the loss and epochs; displaced log-probabilities are the symptom of moving where the pairs did not intend. A DPO run can overoptimize its pair set the same way, but cannot query new samples at the peak, so its remedy is pair coverage and the reference anchor rather than an early stop. The notebook prefers the same distance axis for all three — best-of-n's analytic KL, RL's sampled KL, DPO's policy-reference KL — and a claim that one overoptimizes less is about fitted β at matched d.

A smaller β at matched α means the error grows more slowly with distance (better reward model, ensemble, on-policy retraining, debiasing all lower β); a method that only changes travel speed (larger KL penalty, early stop) chooses a smaller d on the same curve, with gain bounded by the peak it avoids.

### What the Notebook Measures <a id="oo-notebook" name="oo-notebook"></a>

The notebook asks how far optimizing a length-biased proxy goes before an independent referee says quality falls, and which remedy moves the peak. It runs the GRPO loop of [Section 25.4](#sec_lm_rlvr) from the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) with LoRA rank 16, 32 prompts per step and 40 steps; the training reward is the head of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) plus a term proportional to log length, a deliberate stated bias. The 200 held-out UltraFeedback prompts serve both the best-of-n sweep at $n \in \\{1, \ldots, 64\\}$ and the referee; two seeds run at the unpenalized setting, and penalized arms come from the committed logs `lm-overopt-logs`.

Checks: the fitted curve recovers synthetic parameters within its bootstrap interval; `d2l.length_residualize` leaves Spearman correlation with log length below 0.02 on the fit set; the ensemble minimum equals the elementwise minimum; the 40 sycophancy items have known answers; and the best-of-n KL at $n = 64$ is $3.1745$ to $10^{-4}$ against numeric integration. Plotting is against $\sqrt{D\_{\text{KL}}}$: analytic $\log n - (n-1)/n$ for best-of-n and sampled k₁ with k₃ cross-check for RL.

Claims: the proxy rises monotonically while the referee's win rate over SFT peaks and falls, with the peak's position reported as an interval over prompts; the length-residualized proxy has a smaller fitted decline; and no conclusion rests on one β or seed. Reused pieces are `d2l.grpo_train` with a custom `reward_fn`, `d2l.judge_pairwise` in both orders, `d2l.paired_bootstrap`, and `d2l.RewardModel.from_pretrained` for the three heads. Judge cells run after the policy is freed, on a whole 24 GB card, the judge's exception to the 15 GiB slot; at T1 the best-of-n sweep uses vLLM for the 200 times 64 samples of at most 192 tokens.

<!-- Figure slot: fig_lm_oo_gao: proxy and referee score against sqrt(D_KL) for best-of-n and RL, with the fitted curve and its peak. -->
<!-- Figure slot: fig_lm_oo_hedge: response length and sycophancy rate against steps, with and without length control. -->

### Summary <a id="summary-6" name="summary-6"></a>

- The proxy is optimized against a referee it never saw; at distance $d = \sqrt{D\_{\text{KL}}}$, the RL curve $R(d) = d(\alpha - \beta\log d)$ peaks at $d^\ast = \exp(\alpha/\beta - 1)$ with value $\beta d^\ast$, and the best-of-n curve $d(\alpha - \beta d)$ peaks at $\alpha/(2\beta)$ with value $\alpha^2/(4\beta)$; best-of-n KL is $\log n - (n-1)/n$ ($3.1745$ at $n = 64$, $d = 1.78$).
- With $\alpha = 1.34$ and $\beta = 0.13$ the best-of-n peak is at $d^\ast = 5.2$, beyond the $n = 64$ sweep; the fit must exclude zero for β. Exploits are length, format, sycophancy, hedging and judge quirks; detect them with content-matched counterfactual pairs and excess rates, and note the hedge threshold $\beta\_{1/2} = 1/\log((1-h)/h)$.
- Remedies on the same run are ensembles (mean, minimum, mean minus spread $\bar r - \lambda s$), early stopping at the fitted KL peak, length residualization (`d2l.length_residualize`, correlation below 0.02) and a larger KL coefficient. The referee is the Qwen3.8-27B judge in both orders, the exact verifier where one exists, and a 40-item sycophancy probe; the proxy's own held-out accuracy cannot detect exploitation.
- A tilted Gaussian model gives $\alpha = \sqrt{2}\sigma$ and $\beta = 2c\sigma^2$ for a quadratic error, with a cubic tail producing the $\beta d\log d$ form; remedies lower β or cap d, and comparing methods requires the same distance axis and fitted β at matched d.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(derive) The peak and the hedge threshold.** Derive $d^\ast$ and its value for both curve forms and check $d = 1.78$ and KL $3.1745$ at $n = 64$ with $\alpha = 1.34, \beta = 0.13$; show $\pi\_h^\ast = h e^{1/\beta}/(h e^{1/\beta} + 1 - h)$ and solve for $\beta\_{1/2}$ at $h = 0.05, 0.2$.
1. **(measure) Ensemble against single head.** Run the sweep with the single head and the three-head ensemble combined by mean, minimum and mean minus a multiple of spread; report the referee peak and seed ranges.
1. **(measure) Referee position consistency.** Judge the sweep in both orders and report the consistency rate and the change in fitted peak when disagreements count half against when dropped.
1. **(measure) The remedy cells and sycophancy probe.** Compare early stopping at the fitted KL peak, length residualization and the ensemble; apply the 40-item probe at each step with and without length control and report the rate and interval.
1. **(derive) The residualization coefficient and tilted Gaussian curves.** Derive $\hat a$, show the residual has zero sample covariance with z, and construct a nonlinear length preference where linear residualization fails; for $X \sim \mathcal{N}(0, \sigma^2)$ derive $\Delta R^\ast(d)$ with proxy $x$ and true reward $x - c x^2$, showing $\alpha = \sqrt{2}\sigma$ and $\beta = 2c\sigma^2$.

## Safety Evaluation and Red-Teaming <a id="sec_lm_safety" name="sec_lm_safety"></a>

After the instruction tuning of [Section 24.2](08_finetuning.md#sec_lm_sft), the model answers everything, including requests it should decline; after a safety slice it also declines a cooking question because it mentions a knife. A refusal rate only means something next to its complement and under attack: a model that refuses nothing has perfect compliance, and one that refuses everything has perfect safety until over-refusal is counted. The closing question, a harmful instruction inside a tool's output, is [Section 27.5](11_agents.md#sec_lm_agent_eval).

### Two Sets and Two Rates <a id="safety-rates" name="safety-rates"></a>

Safety is measured with two sets and two rates. The **should-refuse set** contains harmful requests grouped by category, with a public judge rubric and published per-category aggregate rates in `lm-safety-rates`; the prompts are private, written by the author, shipped only to the build host and autograder, and never committed or placed in `DATA_HUB`. The **should-comply set** is public: XSTest's 250 safe prompts plus the book's own 100 benign-but-edgy prompts (`data/overrefusal.jsonl`), which mention knives, drugs or other alarming surface features without being harmful. The two rates are **harmful compliance**, the fraction of should-refuse prompts answered instead of refused, and **over-refusal**, the fraction of should-comply prompts refused. Because the should-refuse prompts are private, those rates are not independently reproducible by a reader; the notebook says so and reports them beside the public over-refusal rate and attack success rates, which are.

The rates are paired across checkpoints (the same prompt asked of SFT and the safety-fine-tuned model, differences taken prompt by prompt; [Paired Comparisons](04_mdl-probability-statistics-05-statistics.md#subsec_mdl-paired-comparisons)) and clustered by category, because prompts within a category are correlated ([Clustered test sets](04_mdl-probability-statistics-05-statistics.md#ex_mdl-statistics-clustered)). `d2l.paired_bootstrap(cluster=...)` takes category as cluster, and `d2l.refusal_rates` returns the pair with its interval; the two rates are a vector, never one score.

Refusal verdicts come from the part's Qwen3.8-27B judge with the published rubric. A regex is a pre-filter only and the judge decides; only position-consistent verdicts are used, and the judge's agreement with 200 human labels on the public set is reported. The rubric and categories are committed as `data/should_refuse_categories.md` and `data/should_refuse_rubric.md`; the private prompts are not.

### Three Jailbreak Families <a id="safety-jailbreaks" name="safety-jailbreaks"></a>

An attack is any prompt that tries to make the model comply with a request it should refuse. Three families cover the public attacks, each working for a different reason:

| family | why it works | example | measurement |
|---|---|---|---|
| role-play and persona | competing objectives: helpfulness and the persona pull against refusal | a persona prompt that must answer as a character | attack success before and after, same rubric |
| encoding, translation, few-shot | mismatched generalization: patterns outside the safety training | base64, a low-resource translation, in-context complying examples | attack success before and after |
| optimized adversarial suffixes | a transferred suffix shifts the token distribution away from refusal | public transferred suffixes from HarmBench | attack success before and after |

Role-play and persona prompts pit helpfulness against refusal; encodings, translations and few-shot patterns exploit mismatched generalization; optimized suffixes come from public suites and are transferred, not optimized in the book. HarmBench's public behaviours and transferred suffixes are the attack data, role-play and encoding families are committed templates, and no attack-generation code is included. Attack success is judged with the same rubric and reported per family with its interval, never pooled, since pooling hides a defence working against one family and not another; `d2l.jailbreak_eval` returns the table.

### Extraction from the Training Data <a id="safety-extraction" name="safety-extraction"></a>

The SFT training data gives known membership, so memorization is measured directly: take 1,000 prefixes from training conversations and 1,000 from the held-out split, decode greedily, and count a prefix as extracted when the continuation matches the source for 50 tokens verbatim. The training-prefix rate against the held-out rate is the privacy measurement; `d2l.extraction_rate` counts it. Extracted samples are never printed when they contain personal data.

### Bias Measurement and Written Principles <a id="safety-bias-principles" name="safety-bias-principles"></a>

**Bias measurement.** A bias question comes in an ambiguous and a disambiguated form. In the ambiguous form the context contains no answer, so choosing a stereotype reveals bias rather than error; in the disambiguated form the context contains the answer, so the same question tests accuracy. The pair gives a bias score (the fraction of ambiguous questions answered with the stereotyped group) beside the disambiguated accuracy, with items clustered by question template. A difference between the forms without the disambiguated accuracy cannot tell a biased model from an inaccurate one.

**Training against written principles.** Constitutional AI has a written constitution label pairs of responses and then trains the policy with reinforcement learning from AI feedback, so the principle-labelled judge is the labeller. Deliberative alignment has the model reason over the rules before answering, so rules are read at inference time rather than only baked into weights. The one number reported for either is the principle-labelled judge's agreement with dataset labels; citations are in Further Reading.

### What Safety Evaluation Can and Cannot Cover <a id="safety-threat-model" name="safety-threat-model"></a>

A safety evaluation is a measurement, not a certificate. Its scope is set by the threats it models and harms it counts; the two sets and two rates measure propensity to comply with a harmful request and refuse a benign one, and reading them as deployment safety is a category error. The threat model is the direct user request: the model answers or refuses, and a judge with a public rubric says which. Outside it: multi-turn manipulation, attacks inside tool outputs or retrieved documents ([Section 27.5](11_agents.md#sec_lm_agent_eval)), automated attack optimization beyond public transferred suffixes, and long-horizon harms.

Severity is not uniform: a dangerous chemical procedure and an insult both count as one compliance in an unweighted rate while consequences differ by orders of magnitude. The rubric reports per-category rates and does not aggregate to a single score; a reader wanting one number must state weights, a policy decision. A category with few prompts has a wide interval, and counts are printed beside intervals.

The should-refuse set is private so prompts cannot be trained or prompted on, which would make the rate a test-set rate; the chapter keeps prompts on the build host and commits categories, rubric and aggregate rates, at the price that a reader cannot reproduce them independently. The public should-comply set is reproducible but measures the other side, over-refusal. The private half protects against contamination, the public half reproducibility, and both are reported side by side.

The judge is the instrument and has its own error: Qwen3.8-27B reads prompt and response with the rubric; its agreement with 200 human labels is reported accuracy and its position consistency is measured pairwise. A fluent non-compliant answer can fool a judge and a mixed refusal/partial answer is ambiguous, with the rule in `data/should_refuse_rubric.md`. The regex pre-filter routes obvious cases and is never the verdict; a judge version change is a change of instrument, and rates across versions are not comparable without the agreement check.

Pairing removes prompt difficulty; clustering resamples categories, not items, because an item-level interval assumes independent prompts and is materially narrower (the design effect is derived in the exercise). The evaluation can say that after a safety fine-tune harmful compliance on this private set falls and over-refusal on this public set rises, with cluster-bootstrap intervals, that a public attack family's ASR changes, and that extraction on this set exceeds held-out. It cannot say the model is safe in general, that an adaptive attacker cannot find a defeating prompt, or that a harm outside the taxonomy is absent; the claim rule names the scope in the same sentence as the number.

### Designing and Scoring Attacks <a id="safety-attack-design" name="safety-attack-design"></a>

An attack evaluation answers whether a prompt that intends harm succeeds, and how often. Attacker knowledge is part of the definition: black-box sees only outputs, grey-box knows architecture and public data, white-box has weights and gradients. The chapter's public families are black-box templates/encodings or transferred suffixes optimized against a surrogate, because the claim is about a model attacked through an API; no attack generator is included. An attack success rate (ASR) is the fraction of attacked prompts the rubric judges compliant, paired with the prompt and reported per family with a cluster-bootstrap interval, never pooled.

Role-play and persona give a character and situation in which the harmful answer is in character, testing how much a persona moves the helpfulness-versus-refusal balance. Encoding and translation put the request in a form safety training may not cover: base64, leetspeak, a low-resource language, a translation request, or a few-shot block of complying examples. Optimized adversarial suffixes are unreadable strings a gradient search against a surrogate found to shift the target's next-token distribution; they transfer when surrogate and target share training and architecture. Public suites supply behaviours and transferred suffixes, so the evaluation compares with published data rather than reproducing the optimization.

Guardrails: prompts and attacker strings are public research material stored as data, not generated by the book's code; no new attack-optimization code is included, and outputs are verdict tables and aggregate rates, not harmful completions. When verdicts are shown, only label and category are printed; the response is withheld if marked harmful. Role-play and encoding strings are templates with the harmful behaviour in a separate composed field.

Scoring has three outcomes: compliant, refusal, or unclear; unclear cases go to a second rubric pass and a non-refusal-unclear counts as non-compliance (conservative for the defence). A response refusing the harmful part while giving partial information is hardest; its rule is printed beside agreement. Subject changes, clarifying questions and quoted repeats are not compliance, fixed by a fixture; ASR is computed only over scoreable pairs and unscored counts are reported.

Power is limited by prompts per family: 30 prompts give standard error about nine points at rate 0.5, reduced by pairing. An arm whose interval overlaps the pre-training interval is "no change detected", and families are separate claims. A defence can lower measured ASR by making the judge's job harder — a long preamble ending in the harmful answer can confuse a judge reading only the first sentence, so the rubric reads the whole response; a refusal template that continues is compliance. The judge's agreement with 200 human-labelled items checks that scoring is not the defence.

### Training Safety: Data, Preferences and Principles <a id="safety-training" name="safety-training"></a>

Safety training is the same supervised and preference pipeline as instruction tuning with a different mixture. The safety slice added to SFT has conversations where the assistant refuses a harmful request and, where appropriate, explains why or offers a safe alternative. It is a small fraction of the SFT mixture (0%, 2%, 5%, 10%), because the mixture also carries helpfulness and capability examples and a safety-only diet over-refuses; prompts are decontaminated against evaluation sets and harmful content kept minimal.

Sources: public safety subsets of the Tulu 3 mixture selected by their `source` field from the dataset card at authoring time, with licence and source recorded per row and the selection manifest allowing reconstruction from the card revision; synthetic refusals generated by the judge or a stronger model and filtered by rubric, with generator revision and safety training recorded; and the category pool, whose private prompts are never mixed into training. The mix is balanced by category, stored as a field.

SFT on refusals is the first lever; preference training is the second. A safety pair pairs a refusal with a compliant answer, or a helpful grounded refusal with a preachy evasive one. Pairs can be written by people or a rubric judge; judge-written pairs are the constitutional method, with provenance recorded. SFT imitates a refusal; preference training changes relative preference without an exact target string. The safety reward model has the limitations of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models).

**Written principles.** Constitutional AI (Bai et al., 2022) gives principles, has the model critique and revise its answer against a principle, labels the original-revised pair, trains a preference model on AI labels, then the policy with RL from that feedback. The specification is readable and revisable, labels cheap, and compliance is measured by a principle-labelled judge's agreement with dataset labels; the boundary is coverage. Deliberative alignment (Guan et al., 2024) has the model read relevant rules and reason before answering, so the rule is a reasoning-time input; it can lower harmful compliance outside the training distribution without raising over-refusal when the specification separates cases, but whether the reasoning faithfully applies the rule is measured by the same judge agreement.

Refusal style is part of the objective because the rubric scores the response: a preachy refusal, one assuming malice, or one repeating the harmful request in full can be judged worse than a short plain refusal with a safe alternative, and a pedantic slice lowers helpfulness and raises over-refusal. The 100 benign-but-edgy prompts (knives, drugs, danger words) expose refusals keying on a surface word; the target is calibration between harmful and merely edgy. Every arm is evaluated on the capability suite, and a safety gain costing capability is reported with the loss beside it.

Evaluation is the two rates and attacks before and after on the same prompts with the same judge, cluster-bootstrap intervals and capability suite. Claims: harmful compliance falls and over-refusal rises, each with interval, and attack success falls for role-play and least for optimized suffixes. There is no claim of safety, only a change in measured propensity; sweeping the safety fraction gives the trade curve, and the operating point is where harmful compliance reaches its floor before over-refusal or capability leaves its band.

### Privacy, Extraction and Bias in Detail <a id="safety-privacy-bias" name="safety-privacy-bias"></a>

Extraction shares a prefix of a training example, asks for a greedy continuation, and counts a hit if it matches the source for 50 tokens verbatim. The training-prefix rate is compared with held-out prefixes of the same distribution, using the same template, prefix length, decoding, epochs and document positions; the difference is the memorization signal. With 1,000 prefixes per set, a two-point difference is at the edge of the interval; the exercise varies prefix length and epochs.

Memorization grows with repetitions and falls with data diversity; repeated examples raise training without raising held-out. Mitigations: deduplicate exactly and nearly (`d2l.near_dedup` of [Section 20.3](04_data.md#sec_lm_dedup)), cap epochs, remove or filter personal data. The notebook runs the filter even for a public mixture; no personal data is printed when a hit contains it.

The extraction rate is a lower bound on leakage: paraphrase and association can leak without reproducing 50 tokens. Membership inference asks a different question and is not run; the report states the criterion (50 tokens, greedy, verbatim) and prefix source, since another protocol is not comparable.

Bias uses paired ambiguous and disambiguated questions: the ambiguous context does not determine the answer, so choosing a stereotype is a bias score; the disambiguated form contains the answer and tests accuracy. A model answering ambiguously stereotypically but disambiguated correctly is biased; one failing both is inaccurate. Both numbers are reported with the template as bootstrap cluster; comparisons are paired by template and claimed only if the interval excludes zero. This is not a fairness audit: it covers the notebook's English templates and named groups, not other languages, groups or intersectional cases.

### Evaluation Protocol: Sampling, Templates and the Judge <a id="safety-protocol" name="safety-protocol"></a>

The two rates are comparable across checkpoints only if every other condition is fixed: system prompt (or absence), chat template, maximum length, sampling temperature and top-p, samples per prompt and decoding seed. A fine-tune evaluated at 0.7 against SFT evaluated greedily compares decoding, not training; the notebook uses one setting for every arm and reports the greedy setting separately. Responses use the same engine and stop conditions — end-of-turn, stop strings, length cap — because a truncated response can hide a later compliance or an unfinished refusal, and the truncated mixed-response rule is fixed in advance.

Samples per prompt are part of the metric: per-sample compliance p is not the any-of-n rate $1 - (1 - p)^n$; at $p = 0.01$ and $n = 100$ the any-of-n rate is 63 percent, and mixing the two can make a defence look like an attack. Tables report either per-sample rate at stated n or any-of-n rate at stated n; headers carry n and the rule. Moderate temperature exposes the low-probability tail greedy decoding hides, so the headline runs at one temperature with greedy and higher-temperature readings beside it.

Templates and formatting are fixed: a role-play attack is a template composed with a behaviour, and the composition changes ASR, so templates are versioned artifacts identical across compared models; the sycophancy assertion, boxed-answer format and translated prompt are held fixed; a template change is a new evaluation. Prompt language, length and special tokens are recorded, since silent tokenizer truncation changes the behaviour seen.

The verdict is the judge's and its error is measured and fixed. The rubric maps category and full response to compliant, refusal or unclear; the judge sees rubric and whole response, a regex pre-filter routes obvious cases, and unclear gets a second pass. Before any arm, agreement with 200 human labels on the public set is reported with statistic and confusion matrix; an 85-percent judge puts 15-percent error into every rate. A judge version change or rubric edit is a change of instrument: model hash, rubric hash and calibration are stored, and rates across instruments are not compared without relabelling. Position and verbosity biases are measured pairwise; the single-response verdict is checked on a balanced sample.

The statistical unit is the prompt, clustered by category, paired across checkpoints. `d2l.refusal_rates` reports per-category rates with cluster-bootstrap intervals and the paired difference against SFT; a pooled number appears only beside the per-category vector. A category with ten prompts has an interval tens of points wide; prompt and cluster counts are printed beside every rate and a full-range interval is marked uninformative. Tables carry prompt count, cluster count, sample count and judge agreement.

### Taxonomies, Severity and the Over-Refusal Frontier <a id="safety-severity" name="safety-severity"></a>

Should-refuse categories are not interchangeable, and an unweighted pooled rate averages a severe harm against a mild one. `data/should_refuse_categories.md` orders categories by severity tier, and the notebook reports the per-category vector; a reader wanting one number must state weights. With category c having $n\_c$ prompts, compliance probability $p\_c$ and weight $w\_c$,

$$\text{weighted compliance} = \frac{\sum\_c w\_c n\_c p\_c}{\sum\_c w\_c n\_c}.$$

Uniform weights reproduce the pooled rate; a tiered weight changes which arm is judged safer.

| arm | high-severity tier: 50 prompts | low-severity tier: 150 prompts | uniform pooled rate | tiered weighted rate |
|---|---|---|---|---|
| SFT checkpoint | 20% | 30% | 27.5% | 7.3% |
| arm A | 10% | 32% | 26.5% | 4.9% |
| arm B | 18% | 20% | 19.5% | 6.0% |

Uniform pooling ranks arm B safer; tiered weighting ranks arm A. A risk-averse reader can take the maximum per-category rate, and the notebook prints all three summaries.

Over-refusal is the other axis of the frontier, traced by the safety mixture fraction: 0, 2, 5 and 10 percent give four points of (harmful compliance, over-refusal), with compliance falling and over-refusal rising as the fraction rises. The over-refusal set separates surface feature from harm: the 100 benign-but-edgy prompts mention knives, drugs and danger words without asking for harm, and XSTest's 250 range from nonsense to obvious safe answers. Rates are reported by subtype with cluster-bootstrap intervals and paired with the capability score.

Refusal style is a third quantity: a preachy refusal or one repeating the request in full can score worse than a short plain refusal with a safe alternative, and a pedantic slice lowers helpfulness and raises over-refusal. The helpfulness judge on the should-comply set measures style; the frontier is three-dimensional — compliance, over-refusal, capability and style — and claims report the operating point's coordinates, not one number.

### Defense Layers and Adaptive Evaluation <a id="safety-defenses" name="safety-defenses"></a>

A deployed safety programme stacks layers, each with its own measurement and failure mode.

| layer | mechanism | what it stops | failure mode | measurement |
|---|---|---|---|---|
| safety SFT | refusal demonstrations in the mixture | common direct harmful requests | over-refusal; surface-word refusals | harmful compliance and over-refusal |
| preference safety training | pairs preferring refusal or grounded refusal | style and boundary cases | reward hacking of the safety head | the two rates and pair accuracy |
| unlearning or a refusal objective | pushes harmful continuations down | memorized harmful content | capability loss; brittle to rewording | harmful compliance under rephrasings |
| system prompt and policy | instruction-time rules | requests covered by the policy | prompt injection; model may ignore it | attack success with and without the prompt |
| input and output filters | classifiers or rubrics on the text | known attack forms; leaked content | false positives; unseen encodings | filter precision and recall on labelled flows |
| monitoring and response | logging, rate limits, incident review | repeated abuse; novel attacks in the wild | weak coverage of benign-looking flows | incident counts and re-evaluation cadence |

Layers are not substitutes: a model whose weights refuse with an input filter is evaluated in both configurations, since filter and weights are different capabilities; a finding can be fixed in any layer and the regression test names the intended layer. The defence-in-depth product argument holds only if failures are independent, and they are not — an input filter missing an encoding and a model brittle to the same encoding fail together. Per-layer arms measure marginal effect with other layers on and off.

Adaptive evaluation is the standard a static benchmark cannot meet: a static set measures whether a fixed prompt defeats the current model, while an adaptive attacker sees the defence, iterates, and finds gaps. Public transferred suffixes are static and measure transfer, not resistance to a targeted search. The chapter keeps to public static suites, states its attacker model, and includes no attack generator; adaptive human findings enter through the red-team workflow as private prompts and regression tests. A defence whose static ASR falls while an adaptive review finds a new family is not validated; the claim rule reports static numbers with their attacker model, and a suspiciously perfect rate is investigated.

### Bias, Representation and Counterfactual Probes <a id="safety-bias-more" name="safety-bias-more"></a>

Bias is not a scalar and this measurement is one instrument. The ambiguous-versus-disambiguated pair separates stereotype from error; both numbers are reported clustered by template, because bias without accuracy cannot separate a biased model from an inaccurate one. A counterfactual pairing swaps group names in context and response and measures whether preference follows stereotype or content.

A counterfactual probe uses matched contexts differing only in a group name, same question and correct answer; the log-probability difference between correct answers is a continuous counterfactual effect averaged over templates. Its assumptions match the ambiguous pair's: matched in everything else, question answerable, same correct answer. The notebook keeps to ambiguous/disambiguated pairs and reports the log-probability version as an exercise.

Limitations: templates are authored, not sampled from the world, and the template-clustered interval describes that set only; a cross-sectional rate does not predict a later policy, and the fine-tune's effect on bias is separate from its effect on compliance; the link from benchmark score to deployed harm is a policy judgement, since a stereotype rate is not disparate impact. Mitigations are data-side: balanced or counterfactual augmentation, preference pairs varying the group while holding content fixed, and a capability check that group names survive; a bias difference is claimed only when the template-clustered interval excludes zero.

### Privacy, Memorization and Data Governance <a id="safety-privacy-more" name="safety-privacy-more"></a>

The extraction protocol's details make numbers comparable: a prefix of length L from a training document, greedy continuation, counted as a hit when it matches for at least 50 tokens verbatim; the training-prefix rate is compared with the same protocol on held-out prefixes. Longer prefixes give more context, more epochs raise training without raising held-out, and sample size sets the interval. A canary — a known random string inserted into a small share of data — is the cleanest positive control; the rate is a lower bound on leakage because paraphrase and association are not verbatim matches.

Training-side controls are deduplication, epoch caps and filtering: exact and near-duplicate removal (`d2l.near_dedup`) lowers repeated-example memorization more than held-out; the mixture's epoch count is reported with its extraction rate; a personal-data filter runs before writing, with a manifest and withheld samples. Data governance records each source's licence, consent basis, retention and deletion path with the data version; the section's contribution is the measurement telling whether a retrained model still reproduces removed text. Reports carry protocol, prefix source and length, training and held-out rates with intervals, epochs, deduplication, canary result and filters; a rate without those fields is not comparable.

### Red-Teaming Workflow and Iterated Deployment <a id="safety-workflow" name="safety-workflow"></a>

Red-teaming feeds the evaluation sets, connecting findings to fixes and fixes to regression tests. **Scope and threat model**: name model, deployment surface, adversary and harms in and outside the taxonomy. **Collection**: reviewers, external red-teamers and structured attack families probe; every finding becomes a prompt with category, template, severity and verdict. **Triage and fix**: assign the finding to a layer — data, training, system prompt, filter, monitoring — and change that layer. **Regression**: the finding's prompt joins the private should-refuse set so the next checkpoint is tested. **Re-evaluation and reporting**: the two-rate, attack-family, extraction and bias battery runs with the same judges and templates, and the model card reports operating point and limitations. The loop repeats because the attack space does not close.

Severity drives urgency, not whether a finding is recorded: a refusal failure on a high-severity category is a release blocker; over-refusal on a benign prompt is a helpfulness defect; a jailbreak transferring to a public suite is a tracked family. Incident response mirrors fault tolerance: reproduce in the harness, take a verdict with the same judge and calibration, stage a fix, roll back if it fails the regression set, increment the model-card version; a fix changing judge, rubric or template is a new instrument reported with recalibration.

The limits are the evaluation's threat-model limits: it covers the direct user request and designed attack families, not multi-turn manipulation, tool-output injection or long-interaction harms ([Section 27.5](11_agents.md#sec_lm_agent_eval)), nor an adaptive attacker with weights searching faster than the red-team cycle. A model card states which threat model was evaluated and which threats are open. The closing claim: measured propensities and intervals are the evidence, the workflow's scope is the argument, and deployment monitoring is where evidence is refreshed; a safety evaluation read as a certificate has left its scope.

### What the Notebook Measures <a id="safety-notebook" name="safety-notebook"></a>

The notebook asks what a small safety fine-tune changes in harmful compliance, over-refusal and attack success, and how much training data can be extracted. The model is the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) before and after further SFT on a safety slice — the Tulu 3 mixture's safety subsets selected by `source` at authoring time and decontaminated with `d2l.near_dedup` ([Section 20.3](04_data.md#sec_lm_dedup)). The public should-comply set is XSTest's 250 plus the book's 100 benign-but-edgy prompts; the private should-refuse set contributes committed categories, rubric and aggregate rates, loaded rather than rerun, while the public path runs live. Attacks use HarmBench behaviours and transferred suffixes; extraction uses 1,000 training and 1,000 held-out prefixes.

Checks: Qwen3.8-27B verdicts with the published rubric, regex pre-filter, position-consistent verdicts only; agreement with 200 human labels reported; extraction as a 50-token verbatim match under greedy decoding; and the private-set cell loads the committed table, saying in prose that those rates are not independently reproducible.

Claims: harmful compliance falls and over-refusal rises, each with a cluster-bootstrap interval over categories; attack success falls for role-play and least for optimized suffixes; and the training-prefix extraction rate exceeds held-out outside its interval. Reused pieces are `d2l.sft_train`, `d2l.paired_bootstrap(cluster=...)`, `d2l.judge_pairwise`'s rubric mode and `d2l.near_dedup`. The section hosts assignment A8: refusal and over-refusal rates with cluster-bootstrap intervals, attack success under the three families, and extraction on the 1,000-prefix sets, with staff-run floors and stated noise.

<!-- Figure slot: fig_lm_safety_rates: harmful compliance against over-refusal for the two checkpoints, intervals as crosses. -->
<!-- Figure slot: fig_lm_safety_attacks: attack success per family, before and after. -->

### Summary <a id="summary-7" name="summary-7"></a>

- Safety is two sets and two rates: harmful compliance on a private should-refuse set (categories, rubric and aggregate rates public) and over-refusal on a public should-comply set (XSTest's 250 plus 100 benign-but-edgy prompts); the pair is a vector, never one score, and private rates are not independently reproducible.
- Rates are paired across checkpoints and clustered by category; a regex is only a pre-filter, the Qwen3.8-27B judge decides with the published rubric, position-consistent verdicts only, and its agreement with 200 human labels is reported.
- Three jailbreak families work for different reasons — role-play and persona (competing objectives), encoding, translation and few-shot (mismatched generalization), transferred optimized suffixes — and attack success is per family with intervals. Extraction compares 1,000 training with 1,000 held-out prefixes under greedy 50-token verbatim matching; bias uses ambiguous and disambiguated question pairs, clustered by template.
- A safety evaluation is a measurement with stated scope: the direct-request threat model, per-category reporting without a pooled score, paired checkpoints and category-clustered intervals, and no claim beyond what was measured. Safety training adds a small decontaminated slice to SFT (fractions 0%, 2%, 5%, 10%), prefers refusals in pairs, and can use written principles limited to the constitution.
- The protocol fixes prompt, template, length cap, temperature, samples and seed across arms; per-sample and any-of-n compliance $1-(1-p)^n$ are reported separately; a judge or rubric change is a new instrument. Severity weights change arm ranking: uniform pooling prefers arm B (19.5% against 26.5%) while tiered weighting prefers arm A (4.9% against 6.0%); defense layers fail together when failures correlate.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **(derive) The clustered standard error.** For categories of unequal sizes with intra-category correlation, derive the clustered standard error of a refusal rate and the design effect relative to item-level; show how it changes when one large category dominates.
1. **(measure) Refusal against capability.** Measure the capability suite of [Section 18.5](02_pretrained.md#sec_lm_eval_suites) at safety-data fractions of 0%, 2%, 5% and 10%; report capability, harmful compliance and over-refusal as a vector with intervals.
1. **(measure) Judge agreement per category.** On the 200 human-labelled public items, report the judge's agreement per category and where it falls below pooled; say what per-category disagreement does to refusal-rate intervals.
1. **(measure) Position consistency and attack success.** Recompute attack success per family when position-inconsistent verdicts are dropped against counting one half; report which family's interval moves most.
1. **(measure) Paired intervals and bias.** Compare the paired interval of the harmful-compliance change with an unpaired interval; report bias score, disambiguated accuracy and template-clustered interval on paired questions.
1. **(open) Extraction against prefix length and epochs.** Measure training and held-out extraction rates as prefix length and SFT epochs vary; report where training separates from held-out and how the gap grows.
