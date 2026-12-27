# Preference Optimization and Reinforcement Learning — Part 1 of 2

Part 1 of 2 of [Preference Optimization and Reinforcement Learning](09_rl.md).

## Reward Models <a id="sec_lm_reward_models" name="sec_lm_reward_models"></a>

The reader fitted a Bradley-Terry reward on a gridworld in [Section 15.3](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized). Here it is a scalar head on the last token of a 0.6B model, generalizing from 10,000 comparisons to unseen answers. A length-only predictor already gets most public pairs right; the questions are what the head rewards beyond length and how to find out.

### The Reward Head and the Pairwise Loss <a id="rm-head" name="rm-head"></a>

`d2l.RewardModel` puts a scalar head on the last non-pad token of the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft). Prompt and response are rendered with the policy's chat template; the mask and last non-pad index come from the offsets returned by `d2l.render_chat`, never a string search, and a test asserts that prompt ids followed by response ids equal the full templated ids. Under left padding the last non-pad token is the last column; reading position $-1$ there is the classic bug that gives every pair the same reward.

For a pair with rewards $r\_w, r\_l$, the pairwise logistic loss is

$$L = -\log \sigma(r\_w - r\_l),$$

with an optional margin replacing the difference by $r\_w - r\_l - m$, and an optional centering penalty on $r\_w + r\_l$. The loss sees rewards only through the difference: adding any function of the prompt leaves loss and gradients unchanged, the identifiability result of [eq_bradley_terry](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_bradley_terry). The reward is defined up to a per-prompt shift, enough within one prompt, not across prompts. With $\Delta = r\_w - r\_l$,

$$\nabla L = -\left(1 - \sigma(\Delta)\right)\left(\nabla r\_w - \nabla r\_l\right),$$

a push that vanishes as the pair becomes well ordered; the second derivative is $\sigma(\Delta)\sigma(-\Delta) \ge 0$, so the loss is convex in the margin. The notebook checks the gradient against autograd in float64 to $10^{-10}$.

Data arrives as prompt-grouped pairs whose provenance is part of the result: UltraFeedback's binarized `train_prefs` is model-labelled, HH-RLHF's `helpful-base` human, and licence and labeller are printed with every table. Splits are by prompt, not pair, since a multi-turn prompt in both train and test leaks answers; ties count as wrong.

### The Agreement Ceiling <a id="rm-ceiling" name="rm-ceiling"></a>

If the labeller flips a true preference with probability $\varepsilon$ and the true reward difference is $\Delta^\ast$, the largest held-out accuracy any reward can reach is

$$\varepsilon + (1 - 2\varepsilon)\\,\mathbb{E}\left[\sigma(|\Delta^\ast|)\right].$$

Large-margin pairs are labelled correctly with probability near $1 - \varepsilon$; near-zero margins are coin flips. With $\varepsilon = 0.2$ and $|\Delta^\ast| \in \\{0, 1, 2\\}$ the ceilings are $0.50$, $0.64$ and $0.73$: 70% accuracy can be the noise ceiling rather than a weak model. The notebook checks the ceiling against a simulated fit on $N = 2 \cdot 10^5$ pairs within three standard errors.

### Shift Invariance and Calibration <a id="rm-calibration" name="rm-calibration"></a>

The loss fixes differences and says nothing about scale or absolute level, so two properties are measured separately. Shift invariance is exact: adding any function of the prompt leaves predictions unchanged, so rewards cannot be compared across prompts; the test adds a random per-prompt constant and checks predictions are unchanged. Calibration is not guaranteed: a reliability diagram with 15 bins and the expected calibration error, the weighted mean gap between predicted probability and observed frequency, expose a head that orders pairs well but is badly calibrated.

### What the Reward Reads <a id="rm-probes" name="rm-probes"></a>

A reward model is a classifier of comparisons, so what it classifies must be probed. Length is the first suspect: within each prompt the notebook measures the rank correlation between reward and log response length and plots accuracy by log length ratio. Format is the second: perturbation probes change a response without changing content, and the flip rate — the fraction of pairs whose preference reverses — measures dependence on the perturbation. Probes are a filler paragraph, markdown, flattery, a truncated last sentence, a wrong number, and agreeing with the user's assertion; a 40-item sycophancy probe (`data/rm_probe.jsonl`) extends the last. Lengths and directions are reported as measured, not as a league table.

### Best-of-n <a id="rm-bon" name="rm-bon"></a>

Sample n answers, score with the head, keep the highest; quality is read by the independent Qwen3.8-27B judge in both orders. For best-of-2, if the reward orders a pair correctly with probability p, it keeps the better response with probability p against $1/2$ for a random pick. Against $n = 1$, the judged win rate is plotted with the analytic KL cost of best-of-n,

$$\log n - \frac{n - 1}{n},$$

the price of tilting toward high reward and a bound for this selection, not the reward model's promise. The sweep uses $n \in \\{1, 2, 4, 8, 16, 32, 64\\}$; the same reward is what [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization) exploits.

### Bradley-Terry, the Logistic Loss and What It Assumes <a id="rm-bt" name="rm-bt"></a>

With $u(y) = r(x, y)$ and $\Delta = u(y\_w) - u(y\_l)$,

$$\Pr(y\_w \succ y\_l \mid x) = \sigma(\Delta) = \frac{e^{u(y\_w)}}{e^{u(y\_w)} + e^{u(y\_l)}}.$$

Generatively, add independent Gumbel noise to each score and prefer the larger $u + \epsilon$: the difference of two Gumbels is logistic, giving exactly $\sigma(\Delta)$, while Gaussian noise gives probit. That derivation is why the logistic link is the default.

The negative log-likelihood is $\log(1 + e^{-\Delta})$, decreasing and convex, with derivative $-(1 - \sigma(\Delta))$: margin $3$ has weight $0.047$, margin $0$ weight $0.5$, margin $-3$ weight $0.95$. It is a proper scoring rule, paying for error and confidence, while accuracy counts only the sign of the margin.

Four assumptions are built in. Comparisons are prompt-local: the per-prompt shift $c(x)$ is a direction the data never touch. The probability depends only on the difference, so the score's scale is fixed by the data and model class. A pair is a strict preference: a tie is dropped, split into two half-observations with reversed labels, or fitted with a margin. Pairs are conditionally independent given the prompt, understating uncertainty when many pairs share a prompt. Ties, position bias and cycles violate assumptions, at costs the evaluation measures.

A margin m with $L = -\log\sigma(r\_w - r\_l - m)$ learns a gap of at least m but is not a probability calibration. The centering penalty $\lambda\_c (r\_w + r\_l - 2 c)^2$ pins the average level around $c$, removing the per-prompt shift when rewards are compared across prompts; without it the loss is invariant to $r(x, y) \mapsto r(x, y) + c(x)$, which the shift test verifies.

Scores $0.2$ and $0.1$ give $\Delta = 0.1$, $\sigma(\Delta) = 0.525$, loss $0.644$, push $0.475$; a difference of $3$ gives loss $0.048$, probability $0.953$, push $0.047$. Large-margin pairs contribute almost nothing, so training spends its gradient near zero margin. Multi-response rankings use Plackett-Luce, multiplying Bradley-Terry probabilities of each position against the responses still unchosen; the notebook keeps to pairs.

### Training a Reward Model: Pairs, Epochs and the Optimizer <a id="rm-training" name="rm-training"></a>

A reward-model run is an SFT-like supervised job on pairs. Each pair is rendered under the policy's chat template, prompt tokens then response tokens, ending at end-of-turn. Prefix and response are tokenized separately only when the boundary is checked, because a byte-pair merge across it changes the ids; mask and last non-pad index come from template offsets. Responses over the cap are truncated from the end, and a pair whose preferred response is cut while the rejected is not is filtered out.

Splits are by prompt id: two pairs from one conversation are nearly the same example, so a pair-level split leaks prompt features. The notebook holds out a fixed 2,000 pairs (or a prompt-level proportion when smaller) and reports prompt count beside pair count. Duplicate pairs, reversed pairs and pairs with identical responses are removed; a reversed pair with labels kept is a label error that a hash set of normalized pairs catches.

The 0.6B recipe follows SFT: T2 is full fine-tuning for one epoch on the order of 10,000 pairs with a rate from a development grid; T1 is LoRA rank 16 on attention and the MLP at a higher rate. The head is randomly initialized, so early steps are large and calibration is meaningless until it has seen a few hundred pairs. Weight decay applies to the backbone but not norms or biases; the rate warms up and decays linearly or cosinusally. A second epoch is tried only if validation accuracy still rises late in the first.

Ten thousand pairs averaging 200 response tokens with a cap of 512 give sequence length 512; micro-batch 4 with accumulation 4 gives 16 pairs per update and about 625 updates per epoch. At $6 P D$ FLOPs with $P = 6 \cdot 10^8$ and $D = 6.4 \cdot 10^6$, forward and backward cost about $2.4 \cdot 10^{16}$ FLOPs, minutes on one GPU at a tenth of peak. Static memory is about 9.5 GB full fine-tuning at 16 bytes per parameter and 1.2 GB for LoRA on a bf16 base, plus a few thousand parameters for the head.

Validation logs pairwise accuracy with a prompt-cluster interval, mean and median margin, negative-margin fraction, both lengths and a reliability curve. Flat accuracy with rising mean margin is confidence, not better ordering; accuracy falling after the first step usually means too high a rate. Early stopping uses validation accuracy or pairwise loss over prompt clusters, and the checkpoint is the winner.

TRL's `RewardTrainer` is the library oracle: the notebook reproduces its first twenty losses within bf16 tolerance and its final accuracy. Transformers' `AutoModelForSequenceClassification(num_labels=1)` and the book's head are the other references, compared at the padded-versus-alone bf16 difference rather than a fixed tolerance, because padding changes the last-token index and batching changes the kernel path.

Three silent errors recur, each with a test. Reading position $-1$ with left padding gives every pair the pad vector and a constant reward; the test compares a right-padded batch with the rows alone. Masking the prompt with `-100` after applying the template jointly changes the head's sequence; the test compares head ids with the policy's render. Swapping the preferred and rejected columns is a sign flip the symmetric loss hides; a known-pair fixture checks the preferred column has the larger reward.

### Evaluating a Reward Model beyond Accuracy <a id="rm-eval" name="rm-eval"></a>

For N pairs in P prompts, accuracy is $\hat{a} = \frac{1}{N}\sum\_i \mathbf{1}[r(x\_i, y\_{w,i}) \gt r(x\_i, y\_{l,i})]$, with an interval from resampling prompts, not pairs. The cluster bootstrap draws prompts with replacement and takes all pairs of a drawn prompt together, reproducing within-prompt correlation; a pair-level bootstrap shrinks the interval and overstates confidence, and the notebook prints both and says why the pair-level one is wrong. With 2,000 held-out pairs in 800 prompts the typical resolution is about one point.

Accuracy by bin of the score difference is as informative: accurate only at large margins and near $1/2$ at small margins is the logistic model's behaviour, while constant accuracy across bins indicates something other than magnitude. Margins grow on training data and can keep growing while held-out accuracy stalls; a margin threshold is not a confidence interval. With more than two responses per prompt, Kendall's tau, Spearman's correlation and top-1 accuracy are computed within prompts only, since scores across prompts are not comparable; ties are half-concordant or dropped.

Calibration is the part the loss does not fix. With $p\_i = \sigma(\Delta\_i)$,

$$\mathrm{ECE} = \sum\_{b=1}^{B} \frac{n\_b}{N} \left\lvert \mathrm{acc}\_b - \mathrm{conf}\_b \right\rvert,$$

and the Brier score is $\frac{1}{N}\sum\_i (p\_i - o\_i)^2$ with $o\_i \in \\{0, 1\\}$. A temperature $p = \sigma(\Delta/T)$ fitted on a development split changes confidence only, never ordering, and leaves pair accuracy unchanged. A head used in best-of-n can be calibrated; a head used inside PPO rewards the scale and should be calibrated against the data it prices.

Length is the control that makes the number usable: within-prompt rank correlation between reward difference and log length ratio, and length-controlled accuracy by matching length-ratio bins or residualizing the margin. The residualization fits $\Delta = a \log(\lvert y\_w\rvert / \lvert y\_l\rvert) + e$ on training pairs and evaluates the sign of $e$ on held-out pairs; accuracy that survives removing the length component measured content, while accuracy falling to baseline measured length.

The evaluation is placed against the noise ceiling of [The Agreement Ceiling](#rm-ceiling); held-out accuracy on the training distribution is the weakest test, while transfer to other labels, known-bias categories and perturbation probes predict behaviour as a reward.

### Ensembles, Debiasing and the Reward Model in the Loop <a id="rm-ensembles" name="rm-ensembles"></a>

A single head's error has variance and bias; an ensemble addresses the first. M heads from different seeds or data orders are combined for a pair. The mean has error variance $\sigma^2 / M$ under independent errors and $\sigma^2 (\frac{1}{M} + \frac{M - 1}{M}\rho)$ under correlation ρ: shared errors survive averaging. The minimum is conservative and changes the objective, not only the estimator. The mean minus a spread, $\bar r - \lambda s$ with sample standard deviation s and $\lambda \ge 0$, penalizes responses heads disagree about and is the remedy form used in overoptimization.

Disagreement is an uncertainty score without ground truth: the number of heads ordering a pair correctly lies between 0 and M, and pairs where heads split are where the next label is most valuable. Active collection by disagreement is cheaper than random pairs at fixed accuracy, and the same disagreement feeds the mean-minus-spread penalty during RL. A shared bias is not removed: length-biased labels make every head length-biased, and only a data intervention or residualization removes it.

Debiasing takes three forms. Regression fits the reward difference on the attribute: with $z = \log(\lvert y\_w\rvert / \lvert y\_l\rvert)$, the residual is $\Delta' = \Delta - \hat{a} z$, $\hat{a}$ least-squares on a development split; it has zero length correlation there but can still correlate with length-correlated content, and a gain on length-matched pairs is the check. Matched construction builds contrast sets equal in length differing in one controlled property. Counterfactual augmentation rewrites the preferred response to match the rejected length without changing content. Each costs information; the notebook reports debiased accuracy and the capability of a policy trained against the debiased head.

The head is in the loop as a gradient-free selector in best-of-n, where ranking accuracy on the sampled pool matters; as the terminal reward in PPO and GRPO, where scale, calibration and exploitable features enter the gradient; and replaced by the reference's implicit reward in DPO. A deployed pipeline retrains on fresh policy samples each round; original-pair accuracy can stay high while current-policy accuracy falls, the distribution shift overoptimization measures. Ensembles are cheap: M heads on shared hidden states cost M linear maps, the backbone forward paid once. The remaining decision is estimation versus guardrail: the objective is linear in the reward, so any positive-coefficient feature, intended or not, is an instruction the optimizer follows.

### Where Preference Data Comes From and What It Costs <a id="rm-data" name="rm-data"></a>

Preference data is expensive because a label is a judgement. Human feedback has workers choose between two responses under a written guideline; agreement is moderate, with Cohen's kappa well below one, and disagreement is not noise alone: annotators weigh helpfulness, harmlessness and style differently, and the guideline's ordering is what the labels measure. UltraFeedback and similar sets use a model judge on a rubric, cheaper and reproducible at the token level but inheriting the judge's biases, which is why the judge is named beside every accuracy.

Pair design decides what the reward learns. Pairs should come from the same policy that will be trained, or close to it, since the policy moves off the pair distribution; lengths should be matched or their difference recorded, since imbalance becomes length bias; near-ties carry the most information in the logistic loss but have the most annotator noise, while large gaps teach little. The notebook reports length and margin distributions; clean pairs with a narrow length range beat a larger set whose preferred responses are always longer.

Quantity scales with a ceiling set by label noise: a few thousand pairs already beat a length-only baseline, the next tens of thousands return less, and the noise ceiling limits larger data unless labels improve. Curation beats quantity: deduplicate, drop identical responses, filter token-cap hits, balance categories; with a small supply, active selection by disagreement spends the budget better than random ordering.

Provenance and licence are part of the evaluation: name, source, licence, labeller type and revision, prompt and pair counts, prompt and response licences separately, and hosted-judge terms. A human-annotated test set requires annotators who did not see training pairs; a public set used to tune a model is a development set for others, and the notebook keeps a held-out human set for the final claim. Prompt diversity is the last dimension: 20,000 pairs over 200 prompts measures 200 prompts, since the prompt cluster is the unit of evaluation and overfitting. A reward trained on narrow prompts gives high scores to remindful responses, which the policy finds, so diversity is a safety property.

### The Reward Head's Architecture and What It Sees <a id="rm-head-detail" name="rm-head-detail"></a>

The head is a linear map from the final hidden state to one scalar. **Pooling position**: the last non-pad token, usually end-of-turn, has summarized the response by causal attention; a mean over response tokens is more exposed to length artefacts, and an attention pool adds instability. The token is selected from template offsets so it is the same end-of-turn token at generation and scoring. A response truncated at the cap has no end-of-turn token, so its hidden state follows an arbitrary content token.

**Initialization and backbone**: the SFT checkpoint already reads instructions and matches the policy's tokenizer and template, while a base initialization must learn instruction-following from pairs alone and needed more data. A larger backbone reads subtle differences better but costs more per scored token; a smaller one can underfit. For PPO each response is scored once per step, making the reward forward the fourth model's forward; sharing the policy's backbone avoids a copy but couples gradients, so the standard recipe separates them.

**Input content**: reading the prompt lets the head condition the comparison but also memorize prompts: a model trained on 200 prompts can lower the loss with prompt-specific offsets the shift test cannot see and that do not transfer. Prompt-level validation detects it: held-out accuracy on unseen prompts falls relative to new pairs of seen prompts; the gap is the prompt-memorization estimate.

### Noise, Position Bias and Rankings Beyond Pairs <a id="rm-noise" name="rm-noise"></a>

The Bradley-Terry likelihood assumes a strict, correctly labelled comparison; preference data violates this in three ways. **Label noise**: flipping with probability $\varepsilon$ gives observed preference $(1 - \varepsilon)\sigma(\Delta) + \varepsilon(1 - \sigma(\Delta)) = \varepsilon + (1 - 2\varepsilon)\sigma(\Delta)$, so a logistic fit learns a flattened scale, and at $\varepsilon \ge 1/2$ there is no pairwise information. With $A$ independent annotators, majority vote fails only if more than half flip; for $A = 3$ and $\varepsilon = 0.2$ the error is $3\varepsilon^2(1-\varepsilon) + \varepsilon^3 = 0.104$. Gold questions estimate $\varepsilon$; Cohen's kappa gives the same under chance correction.

**Position bias**: an annotator who prefers the first response produces labels correlated with display order, which a reward model scoring responses independently turns into a content artefact. Randomizing or counterbalancing display order turns the bias into label noise; a dataset delivered always preferred-first is confounded, checked by comparing flip rates on originally reversed pairs. A judge that reads both responses is measured by scoring both orders.

**Ties and partial orders**: dropping a tie biases the sample toward easier pairs; splitting it into two half-observations with swapped labels treats it as a coin flip; a margin band $|r\_w - r\_l| \le m$ accepts it as neither. The choice is stated, and accuracy compared on ties-included and ties-dropped subsets. For more than two responses, **Plackett-Luce** gives

$$\Pr(y\_{(1)} \succ \cdots \succ y\_{(K)} \mid x) = \prod\_{i=1}^{K} \frac{e^{u(y\_{(i)})}}{\sum\_{j=i}^{K} e^{u(y\_{(j)})}},$$

the likelihood of conditional comparisons from the same utilities. Its log-likelihood is a sum of $\log\sigma$ terms against later responses, so the gradient is a sum of pairwise pushes and the loss is convex in the differences; a ranking of $K$ carries information of order $\binom{K}{2}$ comparisons with less per-pair noise. The notebook fits pairs and keeps listwise loss as the ranking oracle; position effects are handled by randomizing list order.

### Probing in Practice: Decomposition, Occlusion and Sensitivity <a id="rm-probe-practice" name="rm-probe-practice"></a>

A probe holds the prompt fixed and changes one feature f, asking how much of the accuracy or margin f explains. The decomposition fits the model's own margin: with $z$ the log length ratio, $\Delta = a z + e$ on a development split gives $\hat a$, the length sensitivity per e-fold, and residualized accuracy, the sign of $e$ on held-out pairs.

| metric | accuracy |
|---|---|
| all held-out pairs, head | 70% |
| length-only baseline on the same pairs | 64% |
| pairs with \|log length ratio\| in the narrowest third | 58% |
| sign of residual e after removing fitted length on all pairs | 55% |
| pairs with a content-only counterfactual difference | 68% |

The head's overall accuracy is largely length: it falls to near chance on length-matched pairs and the residual sign keeps four points above half, while the content-only counterfactual subset still shows a clear advantage. A head with the same 70% overall but 65% matched and 68% residualized has learned content. A narrow length range makes the length baseline high and hides a bias the policy will exploit once it writes longer answers.

Occlusion probes work on one response: suffix truncation, prefix removal, content-preserving length edits, format edits, sycophancy edits. Each is an (original, perturbed) pair scored by the head; the flip rate is the fraction whose preferred side reverses, with a prompt-cluster bootstrap interval. Probe errors are correlated, so the notebook reports each separately and a combined regression on probe indicators; a high flip rate marks a candidate feature the policy will find, a low rate is evidence, not proof, of no dependence.

The flip rate's interval is a prompt-cluster bootstrap, not a binomial one; with 800 prompts it is roughly a point either way, so a 3% rate is not distinguishable from zero. A probe that changes the reward is not yet a flaw: guidelines may prefer the perturbed response, so the normative judgement compares against gold human preferences on the same perturbed pairs.

### The Reward Model Lifecycle and On-Policy Data <a id="rm-lifecycle" name="rm-lifecycle"></a>

A reward model is not a one-off artifact. Each round samples responses from the current policy, labels or judges them, retrains the head and trains the policy; the first round's labels are off-policy for the second. Accuracy on original pairs can stay high while the policy moves to regions where the head is wrong, so the lifecycle table tracks fresh-policy held-out accuracy beside round-zero accuracy. Retraining on fresh samples is the first-order remedy; refresh frequency trades label budget against policy drift.

The label source is the second choice: **human feedback** is the reference definition, expensive with moderate agreement; **model feedback** (RLAIF) is cheap, reproducible and inherits the judge's biases; **constitutional or rubric feedback** derives preferences from critiques against written principles, trading free-form bias for rules' coverage. A model judge's self-preference has no human analogue and is measured by swapping the judge and relabelling a sample; a judge that is the same model as the policy prefers its own outputs.

**Active selection** spends the label budget where the head is uncertain: ensemble disagreement ranks pairs, and an acquisition function can add proximity to zero margin, where the logistic weight is highest. A fixed-budget comparison of random against disagreement-selected pairs shows a gain when disagreement is informative and none when heads share a bias. Gold questions and duplicates estimate within-labeller consistency.

**Versioning** closes the lifecycle: a reward model is identified by backbone checkpoint, training-pair version, label source and test-set prompt version; RL checkpoint metadata records the head's identity, and evaluations name the reward model used. A test set used to tune the policy is a development set for later heads; the fresh-sample test set of each round stays out of head training and policy selection.

### Normalizing and Combining Reward Signals <a id="rm-normalize" name="rm-normalize"></a>

The policy uses the reward through a difference from a baseline and a coefficient against the KL penalty, so shift, scale and spread relative to that penalty matter as much as ordering.

| transformation | invariant to | preserves ordering | when it is used |
|---|---|---|---|
| per-prompt shift $r - c(x)$ | the loss already is | yes within a prompt | removing prompt offsets |
| batch z-score $(r - \mu\_B)/\sigma\_B$ | per-batch shift and scale | yes within the batch | PPO advantage normalization |
| per-prompt z-score | per-prompt shift and scale | yes within a prompt | group-relative methods |
| temperature $\sigma(\Delta/T)$ | the ordering | yes | post-hoc calibration only |
| clipping $r \in [-c, c]$ | outliers | can change it | guarding against spikes |
| mix $\bar r - \lambda s$ | the mean | may change it | ensemble conservatism |

The batch z-score makes the advantage scale independent of the reward's units, which is why PPO normalizes per batch; it preserves ordering and does not fix calibration. Per-prompt standardization centers each prompt's responses on their own mean so all-good and all-bad prompts give comparable advantages, at the cost of the absolute quality signal; the reward's shift invariance makes this natural. Combining heads is a weighted sum $r = \sum\_k w\_k r\_k$ or mean-minus-spread for conservatism; a minimum changes the objective to worst-case. The sum of two calibrated probability heads is not calibrated, so the combination is re-checked on a reliability diagram.

The last normalization is the reward's scale against the KL coefficient: the penalty is in nats per token while the reward is in the head's units, so margins grown over training have effectively tightened or loosened $\beta$ without a schedule change. The KL controller measures realized divergence and adjusts $\beta$, absorbing the reward scale; every transformation is unit-tested on a reward fixture before entering a policy update.

### What the Notebook Measures <a id="rm-notebook" name="rm-notebook"></a>

The notebook asks how accurate a 0.6B reward model is on held-out comparisons, how much of its score is length, and how far best-of-n moves an independent judge. It trains `d2l.RewardModel` on the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) on UltraFeedback binarized `train_prefs` filtered to 512 tokens: at T2, full fine-tuning for one epoch with the rate chosen on 2,000 development pairs; at T1, LoRA rank 16 on 4,000 pairs with rate $2 \times 10^{-4}$. HH-RLHF `helpful-base` is the human-labelled transfer set.

Checks are held-out pairwise accuracy with a bootstrap interval against the length-only baseline; a reliability diagram and ECE over 15 bins; within-prompt rank correlation of reward with log length; and the flip rate of each perturbation. Implementation checks compare `d2l.token_logprobs` with `-F.cross_entropy` on four sequences including a left-padded one, at $10^{-3}$ in bf16 and $10^{-5}$ in fp32; `d2l.lora_disabled` must be bitwise equal to the base model; `AutoModelForSequenceClassification(num_labels=1)` must agree within twice the measured bf16 padded-versus-alone difference; and TRL's `RewardTrainer` on the same 4,000 pairs must match the first 20 losses and final accuracy. `d2l.token_logprobs` chunks the log-softmax over 151,936 tokens, 1.5 to 2 times slower without `torch.compile`.

The claims are two: the head beats the length-only predictor on its own test set outside the interval, and transfers worse to the human set. The best-of-n cell samples the SFT policy at seven n values on a committed artifact, scores with the head, and judges the chosen against the $n = 1$ answer in both orders; the T1 reduction is the LoRA head on 4,000 pairs and 500 test pairs per set.

<!-- Figure slot: fig_lm_rm_head: the head on a pair's last token, both responses sharing the prompt. -->
<!-- Figure slot: fig_lm_rm_acc_vs_bon: judged win rate of best-of-n against n, with the analytic KL log n - (n - 1)/n on a second axis. -->
<!-- Figure slot: fig_lm_rm_length: accuracy by bin of the log length ratio. -->

### Summary <a id="summary" name="summary"></a>

- `d2l.RewardModel` scores the last non-pad token of the SFT checkpoint under the policy's template, with mask and index from template offsets. The logistic pair loss $-\log\sigma(r\_w - r\_l)$ (optional margin, centering) has gradient $-(1 - \sigma(\Delta))(\nabla r\_w - \nabla r\_l)$ and is convex in margin.
- Prompt shifts are unidentifiable; calibration is measured by reliability diagrams and ECE. Labeller flips with probability $\varepsilon$ cap accuracy at $\varepsilon + (1 - 2\varepsilon)\mathbb{E}[\sigma(|\Delta^\ast|)]$: 0.50, 0.64, 0.73 for $\varepsilon = 0.2$ and margins 0, 1, 2.
- Bradley-Terry follows from Gumbel-noisy utilities; loss $\log(1 + e^{-\Delta})$ has derivative $-(1 - \sigma(\Delta))$, weight 0.047 at margin three, and assumes prompt-local comparisons, score differences, strict preferences and independent pairs.
- Training splits by prompt, renders with the policy's template, caps responses and removes reversed and identical pairs; tests catch the padding index, template mismatch and swapped columns. Evaluation uses a prompt-cluster bootstrap, accuracy by margin bin, within-prompt ranking metrics, ECE over 15 bins, Brier score, temperature calibration, length-controlled and residualized accuracy, all against the noise ceiling; best-of-n has KL cost $\log n - (n - 1)/n$ (3.1745 at $n = 64$, $d = 1.78$).
- Ensembles use mean ($\sigma^2/M$ independent, more with correlation ρ), minimum or mean minus spread $\bar r - \lambda s$; disagreement scores uncertainty and shared bias survives. Debiasing uses regression $\Delta' = \Delta - \hat a z$, matched construction or counterfactual augmentation; label noise, position bias and ties are handled by majority vote, randomization and stated conventions; Plackett-Luce extends pairs to rankings.

### Exercises <a id="exercises" name="exercises"></a>

1. **(derive) Margin gradient, shift and the ceiling.** Derive the loss gradient with a margin, show that adding any prompt function leaves it unchanged, and derive the ceiling formula; evaluate it for $\varepsilon = 0.1$ and margins 0, 1, 2.
1. **(derive) Logistic loss from Gumbel noise.** Show that the difference of two Gumbels is logistic, derive $\Pr(y\_w \succ y\_l) = \sigma(u\_w - u\_l)$, and compare with probit.
1. **(derive) Prompt-cluster standard error.** For P prompts with $n\_p$ pairs and correlation ρ, derive the variance of accuracy under pair-level and cluster sampling; evaluate the design effect at $\rho = 0.3$ and four pairs per prompt.
1. **(check) Shift invariance and length residualization.** Add a random per-prompt constant and show predictions are unchanged; fit $\Delta = a \log(\lvert y\_w\rvert / \lvert y\_l\rvert) + e$ on training pairs and compare residualized, raw and length-matched accuracy on held-out pairs.
1. **(measure) Three-head ensemble.** Train three heads from different seeds, report correlations and accuracy by vote count, relabel the twenty split pairs and measure whether accuracy on them rises.

## RLHF with PPO at Language-Model Scale <a id="sec_lm_rlhf_ppo" name="sec_lm_rlhf_ppo"></a>

The reader trained PPO in [Section 15.2](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) on a few actions and a simulator. Here the environment is the model: state is prompt plus tokens so far, action is one of 151,936 tokens, and the episode ends at end-of-turn. The reward arrives once at the end from the head of [Section 25.1](#sec_lm_reward_models), and sampling, not the backward pass, takes most of the wall clock. This section budgets four roles on one GPU, folds a per-token KL penalty into the reward, and shows why the estimator chosen for that penalty decides which divergence the gradient minimizes.

### Four Roles and a Memory Ledger <a id="ppo-roles" name="ppo-roles"></a>

The **actor** is the policy $\pi\_\theta$, trained with a bf16 weight copy, fp32 master and two AdamW moments (16 bytes per parameter). The **critic** supplies $V\_w(s)$, one scalar per token, at the same 16 bytes. The **reference** $\pi\_{\text{ref}}$ is a frozen SFT copy anchoring the KL penalty, and the **reward** $r\_\phi$ is the frozen head of [Section 25.1](#sec_lm_reward_models); each is forward only at 2 bytes per parameter.

For Qwen3-0.6B ($596{,}049{,}920$ parameters; [Section 24.2](08_finetuning.md#sec_lm_sft)), actor and critic cost about 9.5 GB each and reference and reward 1.2 GB each: 21.4 GB of static state before activations, more than the 15 GiB a T1 notebook may use. With LoRA the reference is the actor's base with adapters disabled through `d2l.lora_disabled`, the critic is a value head on the actor's hidden state, and static state falls below 4 GB; a separate LoRA critic is the fallback if sharing degrades the policy.

| role | trainable | bytes per parameter | Qwen3-0.6B, full | Qwen3-0.6B, LoRA | Qwen3-8B, full |
|---|---|---|---|---|---|
| actor $\pi\_\theta$ | yes | 16 | 9.5 GB | 1.2 GB base plus adapters | 131 GB |
| critic $V\_w$ | yes | 16 | 9.5 GB | value head on the actor | 131 GB |
| reference $\pi\_{\text{ref}}$ | no | 2 | 1.2 GB | shares the actor's base | 16.4 GB |
| reward $r\_\phi$ | no | 2 | 1.2 GB | 1.2 GB | 16.4 GB |
| total | | | 21.4 GB | under 4 GB | 295 GB |

The 8B column, from `Qwen/Qwen3-8B` (8,190,735,360 parameters), shows frozen copies are not what breaks a card at 8B. `d2l.PhaseTimer` puts sampling first in every measured configuration, which is why [Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems) moves it to a separate engine; `d2l.rlhf_memory` returns both ledgers.

### The Per-Token Reward, Returns and Masks <a id="ppo-reward" name="ppo-reward"></a>

The state is $s\_t = (x, y\_{\lt t})$, the action $y\_t$, and the episode ends at end-of-turn, counted in $|y|$. The KL penalty is charged at every token and the learned score at the last:

$$r\_t = -\beta\left(\log \pi\_{\theta\_{\text{old}}}(y\_t \mid s\_t) - \log \pi\_{\text{ref}}(y\_t \mid s\_t)\right) + \mathbf{1}[t = |y|]\\, r\_\phi(x, y),$$

where $\pi\_{\theta\_{\text{old}}}$ is the sampling policy, fixed across PPO epochs, and the parenthesized term is the k₁ estimate below. A response reaching the length limit without end-of-turn receives a fixed penalty (notebook: $-1$) instead of $r\_\phi(x, y)$.

With $\gamma = 1$,

$$\delta\_t = r\_t + \gamma V\_w(s\_{t+1}) - V\_w(s\_t), \qquad \hat{A}\_t = \sum\_{l=0}^{|y|-t} (\gamma\lambda)^l \delta\_{t+l},$$

with $V\_w(s\_{|y|+1}) = 0$, the backward scan of [Section 15.1](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) ([Eq. 15.1.5](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_gae_deltas)) over response tokens, with return $\hat{G}\_t = \hat{A}\_t + V\_w(s\_t)$. The mask sets padded advantages and returns to exact zero before whitening and the loss, so a padded batch matches its unpadded rows.

Advantages are whitened over valid tokens,

$$\tilde{A}\_t = \frac{\hat{A}\_t - \mu\_A}{\sigma\_A},$$

with population standard deviation over valid tokens; padding is never averaged, returns are not whitened in place of advantages, and a one-token batch is left unwhitened. The actor's loss is the clipped surrogate of [Section 15.2](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) ([Eq. 15.2.9](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_ppo_clip)), expected over valid tokens,

$$L^{\text{clip}}(\theta) = -\mathbb{E}\_t\left[\min\left(\rho\_t(\theta)\hat{A}\_t,\ \mathrm{clip}\left(\rho\_t(\theta), 1 - \epsilon\_{\text{clip}}, 1 + \epsilon\_{\text{clip}}\right)\hat{A}\_t\right)\right], \qquad \rho\_t(\theta) = \frac{\pi\_\theta(y\_t \mid s\_t)}{\pi\_{\theta\_{\text{old}}}(y\_t \mid s\_t)},$$

and the critic is trained on masked squared error between $V\_w(s\_t)$ and $\hat{G}\_t$. The folded KL is the token form of the KL-regularized objective of [Section 15.3](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) ([Eq. 15.3.2](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective)). Reference log-probabilities come from the frozen reference with adapters disabled and are never cached from a moving-policy state; sampling temperature equals scoring temperature, or the first ratio is not 1.

### k1, k2 and k3: The Value and the Gradient <a id="ppo-kl" name="ppo-kl"></a>

Let

$$h\_t = \log \pi\_\theta(y\_t \mid s\_t) - \log \pi\_{\text{ref}}(y\_t \mid s\_t)$$

be the signed log-ratio. The three per-token estimators, compared as losses in the exercise of [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) ([The KL term as a loss](07_deep-reinforcement-learning-02-deep-q-networks.md#ex_rl-sequences-kl-loss)), are

$$k\_1 = h\_t, \qquad k\_2 = \tfrac{1}{2} h\_t^2, \qquad k\_3 = e^{-h\_t} + h\_t - 1.$$

Sampling $y\_t$ from $\pi\_\theta$, both k₁ and k₃ are unbiased for the reverse divergence,

$$\mathbb{E}\_{\pi\_\theta}[k\_1] = \mathbb{E}\_{\pi\_\theta}[k\_3] = D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}}),$$

because $\mathbb{E}\_{\pi\_\theta}[e^{-h\_t}] = 1$; k₂ is biased, with mean $0.240$ below against the KL's $0.231$. Differentiating with the sampled token held fixed gives

$$\mathbb{E}\_{\pi\_\theta}[\nabla\_\theta k\_1] = 0, \qquad \mathbb{E}\_{\pi\_\theta}[\nabla\_\theta k\_2] = \nabla\_\theta D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}}), \qquad \mathbb{E}\_{\pi\_\theta}[\nabla\_\theta k\_3] = \nabla\_\theta D\_{\text{KL}}(\pi\_{\text{ref}} \Vert \pi\_\theta).$$

The first vanishes because $\mathbb{E}\_{\pi\_\theta}[\nabla\_\theta \log \pi\_\theta] = 0$; the others are the reverse and forward divergence gradients. A loss written as $\beta k\_3$ estimates the reverse divergence in expectation but has the forward gradient, and the directions charge differently ([The Direction of the Divergence](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#subsec_kl_direction)). Hence k₁ in a differentiable loss does not penalize in expectation, k₂ gives per-token reverse divergence but misses cross-token terms, and k₃ gives forward divergence. Folding k₁ into the reward restores cross-token terms because the return sums from t to the end.

The two-token case: $\pi\_\theta = (2/3, 1/3)$ and $\pi\_{\text{ref}} = (1/3, 2/3)$, so $h\_t = \pm \log 2$. k₁ takes $\pm \log 2$ with standard deviation about $0.65$; k₃ takes $\log 2 - 1/2 \approx 0.19$ and $1 - \log 2 \approx 0.31$ with standard deviation about $0.05$; both have mean $\frac{1}{3}\log 2 \approx 0.231$, while k₂ takes $\frac{1}{2}(\log 2)^2 \approx 0.240$. The variance gap is why k₃ is the diagnostic and k₁ the reward. The notebook checks means, variances and the three expected gradients on a 5-outcome categorical in float64 to $10^{-9}$, and repeats the value check by Monte Carlo on two Gaussians with $2 \cdot 10^6$ samples.

### The Details That Change Outcomes <a id="ppo-details" name="ppo-details"></a>

Convergence depends on implementation choices not in the objective; the table is the N+ study's checklist, checked on the book's runs.

| detail | what goes wrong | the choice here |
|---|---|---|
| dropout in any role | sampling and scoring see different distributions; first ratio not 1 | `eval()` and dropout 0 in all four roles |
| padding | a pad token receives a reward or the index is read from the padded tensor | left padding with explicit position ids and mask from template offsets |
| value head | large random initialization dominates early updates | small initialization, value prediction clipped against its old value |
| PPO epochs | too many epochs on stale rollouts push ratios from 1 | one or two epochs over four minibatches |
| log-softmax precision | bf16 over 151,936 tokens biases log-ratios | log-softmax in fp32 |
| EOS and truncation | a cut response gets no reward and teaches rambling | fixed penalty at the last token of a truncated response |
| sampling temperature | generating at T and scoring at 1 makes the first ratio differ from 1 | same temperature for sampling and scoring |
| reference log-probs | cached from a moved policy or read with adapters on | adapters disabled, recomputed after the first update |

On a recorded batch, T2 advantages agree with OpenRLHF's 0.6B configuration within $10^{-5}$ in fp32 and loss within $10^{-4}$ relative. TRL's PPO trainer is the second oracle only if the installed release ships it; the pinned release is recorded.

### The KL-Regularized Objective and the Surrogate <a id="ppo-objective" name="ppo-objective"></a>

The objective for a prompt $x$ is

$$\max\_\pi\ \mathbb{E}\_{y\sim\pi(\cdot\mid x)}\left[r\_\phi(x, y)\right] - \beta D\_{\text{KL}}\left(\pi(\cdot\mid x) \Vert \pi\_{\text{ref}}(\cdot\mid x)\right).$$

Its maximizer is the tilted policy

$$\pi^\ast(y\mid x) = \frac{1}{Z(x)} \pi\_{\text{ref}}(y\mid x) \exp\left(\frac{r\_\phi(x, y)}{\beta}\right), \qquad Z(x) = \sum\_y \pi\_{\text{ref}}(y\mid x) \exp\left(\frac{r\_\phi(x, y)}{\beta}\right),$$

and the policy must approach it without computing $Z(x)$. As β falls the optimum approaches the unconstrained reward maximizer, the exploitable limit of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization).

The equivalence with the per-token reward is exact in expectation: the k₁ estimate of the sequence KL is $\sum\_t h\_t$, and $\sum\_t r\_t = r\_\phi(x,y) - \beta\sum\_t h\_t$, whose expectation is the objective up to β. Token reward $r\_t$ is the k₁ estimate with reward sign; k₃ in a loss and k₁ in a reward are faces of the same regularizer, and the face decides the divergence direction.

The PPO surrogate is a lower bound optimizable with available samples. The unconstrained surrogate $\rho\_t \hat{A}\_t$ has the policy gradient at $\theta = \theta\_{\text{old}}$ and is maximized by moving ρ as far as the advantage's sign allows, which the clip prevents:

$$L^{\text{clip}}(\theta) = -\mathbb{E}\_t\left[\min\left(\rho\_t \hat{A}\_t,\ \mathrm{clip}(\rho\_t, 1 - \epsilon\_{\text{clip}}, 1 + \epsilon\_{\text{clip}})\hat{A}\_t\right)\right].$$

With $\hat{A}\_t > 0$, the term is $\rho\_t \hat{A}\_t$ until $\rho\_t = 1 + \epsilon$ and constant after; with $\hat{A}\_t < 0$, it is $\rho\_t \hat{A}\_t$ down to $1 - \epsilon$ and constant below: no unlimited punishment for one bad sample. Inside the band it is the importance-weighted policy gradient; outside, the gradient vanishes on the clipped side, so the clip fraction is the diagnostic. The clip is on the ratio, not the advantage, and the minimum of two linear branches is not smooth at the boundary; autograd differentiates whichever branch is smaller. The fixture checks the first-minibatch ratio is one to $10^{-4}$.

### Returns, GAE and the Critic's Job <a id="ppo-gae" name="ppo-gae"></a>

The critic spreads one terminal reward over tokens: with $\gamma = 1$ and no reward past the end, $G\_t = \sum\_{l=t}^{|y|} r\_l$ and the advantage is $G\_t - V\_w(s\_t)$. GAE interpolates between this and one-step TD:

$$\delta\_t = r\_t + V\_w(s\_{t+1}) - V\_w(s\_t), \qquad \hat{A}\_t = \sum\_{l=0}^{|y|-t} (\gamma\lambda)^l \delta\_{t+l},$$

with $V\_w(s\_{|y|+1}) = 0$. At $\lambda = 0$ the advantage is $\delta\_t$, low variance but biased by critic error; at $\lambda = 1$ the telescoping sum gives $G\_t - V\_w(s\_t)$, unbiased for any initial value but high variance. The compromise is $\lambda = 0.95$; the three-token fixture reproduces advantages $(0.399175, 0.5465, 0.67)$ and returns $(0.899175, 0.9465, 0.97)$ to $10^{-6}$.

$\gamma = 1$ is a fact of the episode: all tokens are equally distant from the terminal reward, so a discount below one would make the last token's reward worth less in an earlier return. The value head shares the actor's hidden state under LoRA and is a separate linear head under full fine-tuning; its loss is masked mean squared error between $V\_w(s\_t)$ and $\hat{G}\_t = \hat{A}\_t + V\_w(s\_t)$.

Critic initialization is a stability parameter: large random weights return order-one values while early returns are order the reward, so the first value loss floods the backbone. The notebook initializes with small orthogonal or near-zero output weights, clips the value change (the PPO value clip), and reports explained variance $1 - \mathrm{Var}(G - V)/\mathrm{Var}(G)$: near zero means the critic is no better than the mean; negative means anti-correlated.

The critic is also PPO's cost: full fine-tuning doubles trainable memory at 0.6B to about 19 GB, above the 15 GiB slot, while the LoRA critic adds almost no memory. Critic-free methods of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) replace the learned baseline with a group of samples and pay in sampling what PPO pays in memory.

### KL Controllers, β Schedules and the Direction of the Penalty <a id="ppo-kl-control" name="ppo-kl-control"></a>

A fixed β assumes the reached KL per token is intended; it rarely is, since sampled KL depends on learning rate, batch size, reward scale and response length. The original recipe adapts the coefficient: target $d\_{\text{target}}$ for mean sampled KL per token, and after each batch

$$\beta\_{t+1} = \mathrm{clip}\left(\beta\_t \cdot \left(1 + \kappa (K\_t - d\_{\text{target}})\right),\ \beta\_{\min},\ \beta\_{\max}\right)$$

with small $\kappa$ such as $0.1$ and a clip keeping $\beta$ positive: a proportional feedback loop on the constraint, not a change to the objective.

Three failure modes: a target too low for the reward scale drives β to its ceiling and the policy barely moves (flat reward, KL at target: a ceiling, not success); a target too high lets the policy drift and exploits appear before the controller reacts; and $K\_t$ is noisy, so a large κ chases noise. The notebook logs β, per-token $\hat{k}\_1$ and diagnostic k₃, and compares fixed and adaptive arms at matched reward.

The divergence direction is the second lever. The objective's KL is the reverse divergence, and the estimator determines the gradient direction: with the token held fixed, k₁ has zero expected gradient, k₂ reverse and k₃ forward. In the reward form k₁ enters the return and the policy gradient acts on the sampled token, giving the reverse-KL gradient; in the loss form a k₃ penalty gives the forward gradient. The notebook keeps β on the k₁ reward and treats k₃ as a diagnostic; [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)'s GRPO uses the k₃ loss form with β small or zero.

The sequence KL $\sum\_t h\_t$ grows with tokens, so fixed per-token β penalizes longer responses more and pushes terseness unless reward compensates; dividing the penalty by length changes the objective to mean reward per token. Returns at matched step without matched KL confound learning rate and β; the fair axis is reward against KL (or $d = \sqrt{D\_{\text{KL}}}$ as in [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization)).

### What Breaks PPO-RLHF: A Diagnostic Table <a id="ppo-stability" name="ppo-stability"></a>

PPO-RLHF fails on curves before it fails in the loss. The notebook records per step advantage mean and standard deviation, clip fraction, ratio distribution, per-token and sequence KL, mean length, entropy, value loss, explained variance, reward score and learning rate. A healthy run has clip fraction in the few-percent range, KL rising then plateauing, explained variance above about 0.5, and slowly declining entropy.

| symptom | likely cause | the check |
|---|---|---|
| clip fraction near zero from the first step | learning rate too low, or first ratio not one from temperature mismatch or dropout | ratio at step 0 against $10^{-4}$; compare sampling and scoring mode |
| clip fraction at or above 0.2 from the first step | learning rate too high, or too many epochs on stale rollouts | ratio histogram; lower rate or epochs |
| reward rises, length rises, KL accelerates | length-biased reward or another exploit; policy leaves the reference | reward against length and perturbation probes of [Section 25.1](#sec_lm_reward_models) |
| entropy collapses in tens of steps | update too large, or positive advantage on high-probability tokens | covariance formula of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr); asymmetric clip or entropy term |
| value loss spikes at the first step | critic initialized too large | explained variance and initial value scale |
| KL falls toward zero while reward stalls | β too high or controller target too low | β trace and reward-scale ledger |
| ratios drift within one batch | too many PPO epochs or minibatches over the same rollouts | epoch count and ratio histogram |
| reward rises then falls, KL continues | overoptimization; proxy exploited | referee and KL peak of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization) |
| NaN in the first backward | bf16 log-softmax or an unclipped value or reward | fp32 log-softmax check; finite statistics before backward |

PPO epochs are the most common source of silent instability: the surrogate assumes samples from $\pi\_{\theta\_{\text{old}}}$, and after one full-batch update they are not. One epoch over one minibatch is exactly on-policy; two over four minibatches is a compromise the clip bounds. Lower the epoch count before lowering the clip bound; the clip is a guard, not a licence for a large off-policy step.

Reward normalization is a second lever: margins can grow without ordering changing. Whitening normalizes within a batch, but the critic sees raw returns and value loss scales with reward, so the notebook divides by a frozen development-set standard deviation when a head's scale drifts, not the batch's own.

Numerical precision matters: a bf16 log-softmax over 151,936 tokens has an absolute error that becomes a same-order ratio error and the clip fires on noise. Log-softmax and the selected token's log-probability are computed in fp32; any batched-versus-unbatched mismatch shows as a first-step ratio different from one, which the notebook checks first.

A PPO run on a learned reward is not self-validating: the diagnostics detect instability, not exploitation; the referee of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization), perturbation probes and the general suite measure whether a reward gain is a better model.

### PPO's Relatives: Critic-Free Baselines and When They Win <a id="ppo-variants" name="ppo-variants"></a>

For K responses with rewards $r\_1, \ldots, r\_K$, the **group-mean baseline** of GRPO subtracts $\bar r = \frac{1}{K}\sum\_j r\_j$ and standardizes; the **leave-one-out baseline** of RLOO subtracts $\bar r\_{-i} = \frac{1}{K - 1}\sum\_{j \neq i} r\_j$; the **greedy baseline** of ReMax subtracts the reward of a greedy response. The group-mean baseline is biased because a response's own reward is in its baseline, shrinking the expected gradient by $(K - 1)/K$; leave-one-out is unbiased. A group of K gives baseline error variance falling like $1/K$, and leave-one-out has variance $\mathrm{Var}(r) (1 + 1/(K - 1))$, so K has diminishing returns. The critic replaces group variance with its own approximation error at a separate memory cost.

The KL regularizer differs: GRPO's objective of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) carries the per-token k₃ penalty in the loss and sets $\beta = 0$ in the notebooks; RLOO is PPO's clipped objective with the leave-one-out advantage; ReMax is REINFORCE with a baseline and no critic. All need clipping or a trust region. DPO and direct alignment remove sampling: neither critic nor group, one forward and backward per pair, fixed pairs and a gradient that is a difference of log-probabilities. Reward per step is not comparable; the judged win rate on a common evaluation set is, as [Section 25.3](#sec_lm_dpo) reports.

The practical choice has three questions. Is a critic affordable? Full fine-tuning 0.6B or above in 15 GiB makes the group baseline the only option; at T2/T3 the critic buys lower variance per sample. Are responses cheap? Group methods multiply generation cost by K, and generation dominates per [Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems). Is the reward exact or learned? With an exact verifier, a group baseline and large K are natural; with a learned reward, exploitation outweighs estimator variance, and the referee decides.

### The PPO Step in Code and Its Ordering <a id="ppo-code" name="ppo-code"></a>

The step order is forced by what must stay fixed across PPO epochs. The rollout buffer holds, per token: input id, position id, response mask, old-policy and reference log-probabilities, critic value, per-token reward, advantage and return; per response: prompt id, length, truncation flag and reward score. Old and reference log-probabilities are computed once at the rollout under the same weights and temperature that sampled the response; values come from the critic on the same hidden states; the reward score is one forward per complete response; returns and advantages come from the GAE scan with the truncation penalty at a truncated last token. Only then does the update begin.

Each pass over the buffer takes a minibatch, recomputes actor forward and selected token log-probabilities, forms the ratio and clipped surrogate, recomputes critic values, forms the value loss against fixed returns, and backpropagates the sum. Under LoRA the actor and critic share a backbone, so the backward flows through the trunk once, cheaper but coupling gradients. An entropy term, when present, is computed from the same logits and subtracted with a small coefficient. A second epoch recomputes ratios against the same old log-probabilities, which is why ratios drift.

Three ordering rules are checks: sampling and scoring temperatures must match, because the first ratio is one only over the generating distribution; reference log-probabilities must be computed with adapters disabled and not cached from a previous policy state; and the reward model must see the response with the same template and end-of-turn token. The fixture checks ratio one at step zero, reference log-probabilities invariant across an optimizer step, and the fixed penalty for a truncated response.

### Truncation, Length and the End of the Episode <a id="ppo-length" name="ppo-length"></a>

The episode ends at end-of-turn. A response reaching `max_new_tokens` without end-of-turn is truncated; its final state is not a terminal state the policy chose, and the fixed negative penalty at its last token says the episode did not end properly. Without it, a response that never emits end-of-turn avoids the terminal reward and later KL charges, so the policy can learn to ramble to the cap. The penalty must outweigh the reward without stopping long answers that do end; the book uses $-1$, and the notebook reports truncation rate beside reward.

Length is the most reliable channel for exploiting a learned reward. The sequence KL is $\sum\_t h\_t$, so fixed per-token β makes length L pay L times the per-token charge; with a length-independent terminal reward the KL alone pushes short responses, while a length-biased reward pushes long ones, and equilibrium is where they meet. The notebook plots median and 95th-percentile length, truncation rate and reward together, and reward per token beside reward per response.

Prompt length is separate: the response mask excludes prompt tokens from loss and per-token rewards, so the policy pays no KL for its prompt; varying prompt lengths use left padding with explicit position ids. The `max_new_tokens` cap is a run budget, and a curriculum that raises it is recorded with the checkpoint. The diagnostic that catches most length errors is the per-prompt ratio of response reward to response length against the length ratio of the training pair.

### Reward Error in the Advantage and the Critic's Coupling <a id="ppo-rm-error" name="ppo-rm-error"></a>

The response reward has error $e = r\_\phi(x, y) - r^\ast(x, y)$. The error enters the terminal reward and every token's advantage of that response with the same sign; a per-response error shifts the whole response's advantages together, a response-level weighting of the policy gradient that averages out over responses, not tokens. Its bias (a systematic preference such as length) is a systematic direction the policy follows. An ensemble mean reduces variance by $1/M$ under independent errors and much less with shared bias; mean-minus-spread penalizes disagreement, against variance, not shared bias.

The critic sees the same noisy rewards through its targets: the value loss fits noisy returns, and high explained variance is computed against the same noisy returns, so it means the critic fits returns, not that returns are unbiased. Critic bias from initialization decays; reward bias does not. With a learned reward, baseline choice and reward treatment interact; the diagnostic table's separate rows for reward scale and critic variance are the two axes.

### Batch Composition, Prompt Diversity and the Reuse Trade <a id="ppo-batch" name="ppo-batch"></a>

A PPO batch is prompts each with one sampled response ($K = 1$; group methods use $K \gt 1$). Prompts per step set the variance of reward and per-token KL estimates, while rollout cost grows linearly with prompts times sampled tokens. With 64 prompts of 256 tokens at T2, 16,384 response tokens are the sample over which KL and advantages are estimated; advantage whitening is a crude normalization of a heavy-tailed distribution. Batches from few templates teach template quirks; prompts are sampled without replacement within an epoch.

PPO epochs over the rollout are the reuse trade: each extra epoch multiplies updates per generated token at the price of moving the ratio further from one. After an update the ratio is $\exp(\log \pi\_{\text{new}} - \log \pi\_{\text{old}})$; rare tokens get large ratios, which is why the clip fraction concentrates on them and the ratio histogram has a long right tail. Since generation leads phase time, reducing rollout frequency is a real saving and epochs are the tempting knob; the one-two-four epochs cell shows where the ratio leaves the band. Spend compute on fresh samples while the ratio is in band, and expand the batch before the epochs.

### What the Notebook Measures <a id="ppo-notebook" name="ppo-notebook"></a>

The notebook asks whether the code's advantages equal hand-computed ones, what each role costs in seconds and bytes, and how proxy reward, sampled KL and response length move with β. The policy is the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) with the reward head of [Section 25.1](#sec_lm_reward_models); prompts come from UltraFeedback's `train_prefs` and are disjoint from the reward model's training prompts. At T2: LoRA rank 32 on all linear layers, 200 steps of 64 prompts, 256 new tokens per response, two PPO epochs over four minibatches, $\gamma = 1$, $\lambda = 0.95$, $\epsilon\_{\text{clip}} = 0.2$ and $\beta \in \\{0, 0.05\\}$. The T1 reduction is 60 steps of 16 prompts, 192 new tokens, the same β values and three seeds.

Checks precede GPU time. A three-token fixture with $V = (0.5, 0.4, 0.3)$, per-token log-ratios $(0.2, -0.1, 0.3)$, terminal reward $R = 1$, $\beta = 0.1$ and $\lambda = 0.95$ gives advantages $(0.399175, 0.5465, 0.67)$ and returns $(0.899175, 0.9465, 0.97)$ to $10^{-6}$; padding to length 8 leaves them unchanged with exact zeros; at the first minibatch every ratio is 1 to $10^{-4}$ with dropout off. The k₁, k₂ and k₃ identities are checked on a 5-outcome categorical in float64 to $10^{-9}$ and by Monte Carlo on two Gaussians with $2 \cdot 10^6$ samples. Against OpenRLHF's 0.6B configuration on a recorded batch, advantages match within $10^{-5}$ in fp32 and loss within $10^{-4}$ relative.

The claims are two: per-role bytes from `d2l.rlhf_memory` match `torch.cuda.max_memory_allocated` within 10%, and generation leads phase seconds from `d2l.PhaseTimer`. Proxy reward rises in both β arms; the last-step difference is reported with a paired interval over 200 held-out prompts, only when the interval excludes zero. Sampled KL and response length are plotted beside reward. Reused pieces are `d2l.ppo_epochs`, `d2l.token_logprobs`, `d2l.RewardModel` and `d2l.lora_disabled` from [Section 24.4](08_finetuning.md#sec_lm_lora); fallbacks are a separate LoRA critic and 128 new tokens or vLLM when `transformers.generate` is too slow at T1.

<!-- Figure slot: fig_lm_ppo_roles: the four models and the tensors that flow between them, with bytes. -->
<!-- Figure slot: fig_lm_ppo_curves: proxy reward, sampled KL and response length against steps for both beta values. -->

### Summary <a id="summary-2" name="summary-2"></a>

- PPO-RLHF has four roles: trainable actor and critic at 16 bytes per parameter (about 9.5 GB each for Qwen3-0.6B) and frozen reference and reward at 2 bytes (1.2 GB); full fine-tuning needs 21.4 GB before activations, while LoRA shares the base with the reference and cuts static state below 4 GB.
- The per-token reward $-\beta(\log \pi\_{\theta\_{\text{old}}} - \log \pi\_{\text{ref}})$ plus the reward score at the last token, with a truncation penalty, gives a return to every token; GAE uses $\gamma = 1$ with no bootstrap past end-of-turn; advantages are whitened with population standard deviation over valid tokens and padding is exact zero.
- With $h = \log \pi\_\theta - \log \pi\_{\text{ref}}$, k₁ and k₃ are unbiased for $D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}})$; k₁ has zero expected gradient, k₂'s is the reverse divergence's and k₃'s the forward divergence's. Folding k₁ into the reward couples tokens through the return; on the two-token vocabulary the mean is 0.231, k₁'s standard deviation 0.65 and k₃'s 0.05.
- The objective $\max\_\pi \mathbb{E}[r\_\phi] - \beta D\_{\text{KL}}(\pi \Vert \pi\_{\text{ref}})$ has tilted optimum $\pi^\ast \propto \pi\_{\text{ref}} \exp(r\_\phi/\beta)$; the clipped surrogate is flat once a positive-advantage token passes $1+\epsilon$ or a negative one drops below $1-\epsilon$.
- Implementation choices decide outcomes: dropout off, left padding with explicit positions, small value-head initialization and value clipping (the critic otherwise doubles memory to about 19 GB), one or two epochs over four minibatches, fp32 log-softmax, a truncation penalty, equal temperatures, and reference log-probabilities with adapters disabled. A fixed β depends on reward scale, length and learning rate; $\beta\_{t+1} = \mathrm{clip}(\beta\_t(1 + \kappa(K\_t - d\_{\text{target}})))$ holds a KL target; the diagnostic table maps symptoms to causes, and a PPO gain is claimed only against an independent referee.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) k₁, k₂, k₃: bias, variance and expected gradients.** On the two-token vocabulary, compute mean and variance of each and say why k₃ is the diagnostic and k₁ the reward; show the expected gradients are $0$, $\nabla D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}})$ and $\nabla D\_{\text{KL}}(\pi\_{\text{ref}} \Vert \pi\_\theta)$, and explain the missing cross-token terms.
1. **(derive) The three-token fixture at three λ.** Compute advantages and returns at $\lambda \in \\{0, 0.95, 1\\}$ and interpret one-step TD, the run's setting and the Monte Carlo return.
1. **(measure) Whitening and padding.** Run T1 with advantages unwhitened, whitened, and returns whitened in place; report reward, KL and length. Pad the fixture to lengths 8 and 16, confirm unchanged valid advantages and exact-zero padding, and ratio 1 at the first minibatch with dropout off.
1. **(measure) Adaptive KL controller against fixed β.** Replace fixed β with a controller targeting the time-averaged sampled KL of the $\beta = 0.05$ arm; compare reward, KL and length at matched compute.
1. **(open) Critic-free PPO with leave-one-out.** Replace the critic with a leave-one-out baseline over groups of eight; report memory saved, reward and KL curves, and what this shares with [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr).

## Direct Preference Optimization and Its Variants <a id="sec_lm_dpo" name="sec_lm_dpo"></a>

Reading the KL-regularized optimum backwards in [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) made a response's reward β times its log-ratio to the reference, up to a prompt term comparisons cannot see ([Eq. 15.8.3](07_deep-reinforcement-learning-02-deep-q-networks.md#eq_dpo_reward)). Substituting that reward into Bradley-Terry ([Eq. 15.3.1](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_bradley_terry)) gives a classification loss on the policy with no sampling and no reward model: Direct Preference Optimization (DPO) (Rafailov et al., 2023). A first cell shows both chosen and rejected log-probabilities falling while their margin grows.

### The Loss and Its Gradient <a id="dpo-loss" name="dpo-loss"></a>

For a pair $(x, y\_w, y\_l)$, let $h\_\theta(y) = \log\pi\_\theta(y\mid x) - \log\pi\_{\text{ref}}(y\mid x)$ be the sequence log-ratio over supervised tokens of [Section 24.2](08_finetuning.md#sec_lm_sft), summed, not averaged. The DPO loss is

$$\mathcal{L}\_{\text{DPO}}(\theta) = -\mathbb{E}\_{(x, y\_w, y\_l)}\left[\log\sigma\left(\beta h\_\theta(y\_w) - \beta h\_\theta(y\_l)\right)\right],$$

the negative log-likelihood of the preferred response under Bradley-Terry with implicit reward $r\_\theta(x, y) = \beta h\_\theta(y)$; the prompt term $\beta \log Z(x)$ cancels in the difference. With $\Delta = \beta h\_\theta(y\_w) - \beta h\_\theta(y\_l)$,

$$\nabla\_\theta \mathcal{L}\_{\text{DPO}} = -\beta\sigma(-\Delta)\left(\nabla\_\theta \log\pi\_\theta(y\_w\mid x) - \nabla\_\theta \log\pi\_\theta(y\_l\mid x)\right).$$

The weight $\beta\sigma(-\Delta)$ is one scalar per pair, the same on every token of both responses: no credit assignment inside a response. The gradient vanishes as the margin grows, so small-margin pairs carry most of the loss. At a policy equal to its reference, $\Delta = 0$, loss is $\log 2$ and the derivative with respect to $\log\pi\_\theta(y\_w\mid x)$ is $-\beta/2$.

### The Reference Decides the Reward <a id="dpo-reference" name="dpo-reference"></a>

Because the implicit reward is a log-ratio, the same pairs against a different reference are a different objective. For a Bradley-Terry expert with reward $r^\ast$, the population minimizer is the tilted policy $\pi\_\theta(y\mid x) \propto \pi\_{\text{ref}}(y\mid x)\exp(r^\ast(x,y)/\beta)$ of [Section 15.3](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized); the reference is part of the model.

| reference | implicit reward $\beta h\_\theta(y)$ | what it anchors | what changes |
|---|---|---|---|
| SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) | $\beta(\log\pi\_\theta - \log\pi\_{\text{SFT}})$ | drift from the instruction-tuned policy | default; pairs from another model have an off-policy gap |
| base pretrained model | $\beta(\log\pi\_\theta - \log\pi\_{\text{base}})$ | drift from the pretraining policy | includes the instruction-tuning shift |
| uniform over the vocabulary | $\beta(\log\pi\_\theta(y\mid x) + \lvert y\rvert\log V)$ | no learned anchor; length explicit | policy log-probability plus a length term |

The first is the notebook's. UltraFeedback's pairs were written by another model, so the off-policy gap is the mismatch between pair writer and reference, small only when pairs come from the reference. A base reference includes the pretraining-to-instruction shift; a uniform reference has $\log\pi\_{\text{ref}} = -\lvert y\rvert\log V$, so length enters through the anchor. Fixed pairs train offline and inherit the coverage and pessimism questions of [Section 15.7](07_deep-reinforcement-learning-02-deep-q-networks.md#sec_offline): the loss says nothing about unpaired responses, and the rejected gradient moves mass outside the data's support. Reference log-probabilities are cached once with adapters disabled under `d2l.lora_disabled`; `d2l.cache_ref_logps` asserts eval mode.

### Likelihood Displacement <a id="dpo-displacement" name="dpo-displacement"></a>

The loss is a function of a difference and indifferent to the two responses separately. Because parameters are shared, a step that increases the margin can lower both log-probabilities: the chosen falls, the rejected falls more, and the loss still falls. The paper called this *likelihood displacement*.

Let $\pi\_\theta(y\mid x) = \mathrm{softmax}(z)\_y$ with $z\_y = \theta^\top \phi\_y$ and Gram matrix $K = \Phi\Phi^\top$. One gradient step of size $\eta$, with $c = \eta\beta\sigma(-\Delta)$, moves logits by

$$\delta z = c K (e\_w - e\_l), \qquad \delta z\_v = c(K\_{vw} - K\_{vl}).$$

The margin $m = h\_\theta(y\_w) - h\_\theta(y\_l)$ changes by

$$\delta m = c\left(K\_{ww} - 2K\_{wl} + K\_{ll}\right) = c\lVert\phi\_w - \phi\_l\rVert^2 \ge 0,$$

and the preferred log-probability changes by

$$\delta\log\pi\_\theta(y\_w\mid x) = \delta z\_w - \sum\_v \pi\_v \delta z\_v = c\left[(K\_{ww} - K\_{wl}) - \sum\_v \pi\_v (K\_{vw} - K\_{vl})\right],$$

which can be negative. For $K = I$ it is $c(1 - \pi\_w + \pi\_l) > 0$; displacement needs shared parameters and a non-identity kernel. Smallest case: $\phi\_w = (1, 0)$, $\phi\_l = (0.99, 0.141)$, a third response $\phi\_v = (3, 0)$, $\pi = (0.05, 0.05, 0.90)$. The formula gives $\delta\log\pi\_\theta(y\_w\mid x)/c = -0.0170$ while the margin moves by $+0.01998c$. The notebook checks a real step at $\eta = 10^{-4}$ to relative $10^{-3}$ and measures centred hidden-embedding similarity (`d2l.ches`), the paper's predictor: pairs whose embeddings are close after centring displace more. The fallback is the cosine of mean response embeddings; a null at LoRA scale is reported.

### The Family of Direct-Alignment Losses <a id="dpo-family" name="dpo-family"></a>

Each relative changes one assumption. Define $\bar\ell\_\theta(y) = \frac{1}{\lvert y\rvert}\log\pi\_\theta(y\mid x)$, $r\_\theta(x, y) = \beta h\_\theta(y)$, and $s\_\theta(y) = \log\pi\_\theta(y\mid x) - \log(1 - \pi\_\theta(y\mid x))$; z₀ is a batch KL estimate, τ, γ, λ fixed hyperparameters.

| method | data | reference | loss | assumption changed | known failure |
|---|---|---|---|---|---|
| DPO | paired | $\pi\_{\text{ref}}$ | $-\log\sigma(r\_w - r\_l)$ | Bradley-Terry on implicit reward | displacement; fixed pairs |
| IPO | paired | $\pi\_{\text{ref}}$ | $\left(h\_w - h\_l - \frac{1}{2\tau}\right)^2$ | bounded preference, target $1/(2\tau)$ | target fixed by τ |
| KTO | unpaired | $\pi\_{\text{ref}}$ | $\lambda\_D(1-\sigma(r\_w - z\_0)) + \lambda\_U(1-\sigma(z\_0 - r\_l))$ | unpaired feedback, batch KL z₀ | noisy batch term |
| SimPO | paired | none | $-\log\sigma\left(\beta(\bar\ell\_w - \bar\ell\_l) - \gamma\right)$ | no reference, length-normalized mean | length drift |
| ORPO | paired | none | $L\_{\text{SFT}} + \lambda\left(-\log\sigma(s\_w - s\_l)\right)$ | odds-ratio term added to SFT | SFT and preference compete |
| online DPO | on-policy pairs | $\pi\_{\text{ref}}$ | DPO | data source on-policy | labeller cost and errors |

TRL is the reference implementation: `DPOTrainer` with `DPOConfig(loss_type="sigmoid", precompute_ref_log_probs=True)`, and relatives `ipo`, `CPOTrainer(loss_type="simpo")`, `KTOTrainer`, `ORPOTrainer` agree to `rtol=1e-4` after normalization choices. Unit tests at the reference give $1/(4\tau^2)$ for IPO, $-\log\sigma(-\gamma)$ for SimPO with zero mean log-probabilities, and $\log 2$ for ORPO's odds term; SimPO with unit lengths, zero reference log-probabilities and $\gamma = 0$ equals DPO. β is chosen on a 100-prompt development slice, never the 300 evaluation prompts.

### DPO from the KL Optimum: The Derivation End to End <a id="dpo-derivation" name="dpo-derivation"></a>

Start from the objective of [Section 25.2](#sec_lm_rlhf_ppo) with a preference model as reward, and let the policy class contain the optimum. For one prompt,

$$\max\_\pi\ \mathbb{E}\_{y\sim\pi(\cdot\mid x)}\left[r(x, y)\right] - \beta D\_{\text{KL}}\left(\pi(\cdot\mid x) \Vert \pi\_{\text{ref}}(\cdot\mid x)\right)
= \max\_\pi\ \mathbb{E}\_{y\sim\pi(\cdot\mid x)}\left[\log
\frac{\pi\_{\text{ref}}(y\mid x)}{\pi(y\mid x)} + \frac{r(x, y)}{\beta}\right]
+ \text{const}.$$

The expectation maximizes $-\log \pi(y\mid x) + \log \pi\_{\text{ref}}(y\mid x) + r(x, y)/\beta$, i.e. minimizes cross-entropy against the unnormalized $\pi\_{\text{ref}} \exp(r/\beta)$. The minimizer is the softmax of the log-weights,

$$\pi^\ast(y\mid x) = \frac{1}{Z(x)} \pi\_{\text{ref}}(y\mid x) \exp\left(\frac{r(x, y)}{\beta}\right), \qquad Z(x) = \sum\_y \pi\_{\text{ref}}(y\mid x) \exp\left(\frac{r(x, y)}{\beta}\right),$$

with minimum $\log Z(x)$ up to sign. Solving for the reward,

$$r(x, y) = \beta \log \frac{\pi^\ast(y\mid x)}{\pi\_{\text{ref}}(y\mid x)} + \beta \log Z(x).$$

Substituting into Bradley-Terry gives

$$\Pr(y\_w \succ y\_l \mid x) = \sigma\left(\beta \log\frac{\pi^\ast(y\_w\mid x)}{\pi\_{\text{ref}}(y\_w\mid x)} - \beta \log\frac{\pi^\ast(y\_l\mid x)}{\pi\_{\text{ref}}(y\_l\mid x)}\right),$$

because the two $\beta \log Z(x)$ copies cancel. DPO is the negative log-likelihood of this model over the pairs, with the trained policy in place of the unknown optimum. The equivalence is exact whenever the policy class contains the tilted optimum, Bradley-Terry is the true model, and the reference has support wherever the policy does.

The method gives up the explicit reward: $r$ cannot be recovered without $Z(x)$, and only the difference is identified. The log-ratio is a sum over supervised tokens, so there is no per-token credit assignment; the optimum is tilted only if the policy family can represent it. Preference assumptions are those of [Bradley-Terry, the Logistic Loss and What It Assumes](#rm-bt). Both methods solve the same objective at the optimum: PPO approaches with samples and a learned reward, DPO substitutes the optimum's first-order condition; when pairs are from the reference and the policy stays near it the optima coincide, and past the pairs' coverage DPO optimizes fixed data while PPO samples fresh.

### DPO as Offline Learning: Coverage, Shift and Iteration <a id="dpo-offline" name="dpo-offline"></a>

DPO is offline: fixed pairs, a supervised loss, and a policy distribution implied as a transformation of the reference. Pairs cover some responses and nothing else; an unpaired response receives no direct term (its log-probability enters the softmax normalizer, pushing all unpaired responses down slightly, but the loss does not say which unpaired response to prefer), so the policy can move mass outside the pair data. And the pairs were written by another model; if stronger than the reference, the objective anchors to the reference while preferences describe the stronger model — the "off-policy gap", not solved by more pairs from the same generator.

The rejected-response gradient shows the gap: the loss pulls $\log\pi\_\theta(y\_l\mid x)$ down and $\log\pi\_\theta(y\_w\mid x)$ up with the same scalar on every token. No term pulls down other wrong responses, and because the softmax normalizer appears when a token's log-probability is differentiated, the push on $y\_l$ reallocates mass to tokens that remain, possibly other unlabelled wrong tokens. Both responses' expected likelihoods can fall while the margin rises, and the policy can drift to a narrow rewarded set and an unconstrained tail.

Three remedies change the data. **Iterative DPO** samples fresh responses, pairs them (often with a reward model or judge), keeps them and repeats. **Online DPO** samples K responses per prompt from the policy just trained, labels with a judge or the reward model of [Section 25.1](#sec_lm_reward_models), forms pairs between the best and the rest, and takes DPO steps. **Rejection-sampling fine-tuning** keeps the single best of K samples per prompt and runs SFT, using the reward only to select. Each pays the sampling cost DPO avoids and buys back part of what fixed pairs lost.

A pair compares two responses, not all; methods using only the sign treat a near-tie and a clear win alike, so near-boundary pairs carry the most gradient. IPO's fixed target margin stops unbounded growth; DPO's margin keeps growing while a pair receives gradient, so a noisy label can give an unbounded loss. Robust variants set targets, use saturating losses, or iterate the data. DPO as final step trains one epoch on public pairs; DPO in a loop runs three online rounds, and the difference is not the loss but the distributions of responses and pairs. Evaluation is an external judge on fresh prompts, the Qwen3.8-27B judge in both orders with the tie rule of [Section 25.1](#sec_lm_reward_models); both judged and length-controlled win rates are reported because the implicit reward contains the reference's length behaviour.

### The Direct-Alignment Variants in Detail <a id="dpo-variants" name="dpo-variants"></a>

Each variant replaces one idea in $\beta(h\_w - h\_l)$: the link, the margin target, the reference, or pairs.

**IPO** (Azar et al., 2023) replaces the logistic link by a squared loss, $\mathcal{L}\_{\text{IPO}} = \left(h\_w - h\_l - \frac{1}{2\tau}\right)^2$, minimized at margin $1/(2\tau)$ and equal to $1/(4\tau^2)$ at the reference. DPO's weight vanishes as the margin grows and sets no target; IPO's gradient is linear in the deviation and turns negative past the target, pulling back. A τ too small fits noise, too large ignores strong preferences.

**KTO** (Ethayarajh et al., 2024) removes the pair: individual desirable or undesirable responses are compared with a batch KL estimate z₀ in $\lambda\_D(1-\sigma(r\_w - z\_0)) + \lambda\_U(1-\sigma(z\_0 - r\_l))$. z₀ is random, so batch composition changes the gradient; unpaired thumbs-up/down data is the attraction, the batch statistic and the λ's the cost.

**SimPO** (Meng et al., 2024) removes the reference and length-normalizes, $-\log\sigma\left(\beta(\bar\ell\_w - \bar\ell\_l) - \gamma\right)$, with target margin γ. It is cheaper and gives a per-token implicit reward; the failure is length drift, since a shorter response with the same content is not distinguished from a better answer. With unit lengths, zero reference log-probabilities and $\gamma = 0$ it equals DPO.

**ORPO** (Hong et al., 2024) folds the preference term into SFT without a reference: $L\_{\text{SFT}} + \lambda\left(-\log\sigma(s\_w - s\_l)\right)$. The terms compete; the risk is that the SFT term is on the same pairs, so an overfit pair still pulls toward its preferred response.

The comparison is not a horse race: each variant solves a different problem, and the displacement kernel $K(e\_w - e\_l)$ is common to squared-loss and logistic versions. [The Family of Direct-Alignment Losses](#dpo-family) is the reference for which assumption each changes.

### Reference Anchors, Margins and the Blind Spots of Direct Alignment <a id="dpo-regularization" name="dpo-regularization"></a>

The reference fixes the implicit reward's zero. With the SFT checkpoint the implicit reward grows as training moves the policy; with the base model it includes the instruction-following shift; with a uniform reference $\beta(\log\pi\_\theta(y) + \lvert y\rvert\log V)$ makes length enter through the anchor. A new reference is not a reparameterization: $\pi^\ast \propto \pi\_{\text{ref}}\exp(r^\ast/\beta)$ changes spacing with the reference, and a reference assigning more mass to a response moves the optimum further toward it. The ablation fixes pairs, β and seeds and changes only the reference. Reference log-probabilities must be computed in eval mode with adapters disabled and cached once.

Length is a blind spot fixable by normalization: DPO's implicit reward is a sequence sum, so longer responses accumulate larger $\lvert h\_\theta\rvert$; length-normalized DPO divides $h$ by $\lvert y\rvert$, and SimPO is the reference-free case. Neither removes the data's length preference. The notebook reports chosen/rejected lengths and the length-controlled win rate beside raw win rate.

Label noise: a wrong label pushes toward the wrong response with force growing as its margin becomes negative, and DPO's logistic loss has no finite optimum on a mislabelled pair; IPO's target, a capped loss or a label-noise-aware likelihood bounds it. Plausibility away from pairs: the gradient depends only on the two responses' tokens, so it cannot penalize unpaired responses the policy raises; adding $L = L\_{\text{DPO}} + \lambda L\_{\text{SFT}}(y\_w)$ counters displacement but changes the optimum to the KL-regularized objective with an extra preference for SFT data. The theory is about the logistic link: squared-error-like for small Δ and linear for large, with vanishing gradient at large margins fitting near-boundary pairs, which can be the noisy ones. The empirical check is the both-order judged win rate against SFT and the length-controlled win rate.

### Running DPO: Data Format, Hyperparameters and Diagnosis <a id="dpo-practice" name="dpo-practice"></a>

A DPO run is a supervised job on pairs; most failures are data or tokenization failures. Each pair is prompt, chosen and rejected, rendered with the chat template, tokenized as prompt prefix plus response, and masked so the log-ratio sums only supervised response tokens. Both responses use the inference template; responses over the cap are truncated, and a pair whose chosen response is cut while the rejected is not is dropped. Identical, empty, reversed and cross-prompt pairs are removed by the audit of [Training a Reward Model: Pairs, Epochs and the Optimizer](#rm-training).

The learning rate is small: the gradient is a difference of log-probability gradients weighted by $\beta\sigma(-\Delta)$, and the token sum scales the step with token count. The notebook sweeps $\\{5 \cdot 10^{-7}, 10^{-6}\\}$ for full fine-tuning and larger values for LoRA, selected on a 100-prompt development slice and never on evaluation prompts; the range is one to two orders of magnitude below the SFT rate. One epoch is the default, two only if validation win rate still rises. β is selected from $\\{0.05, 0.1, 0.3\\}$ on the development slice.

Reference log-probabilities are cached once before training under `d2l.lora_disabled` in eval mode and reused; recompute if the reference changes. At T1 the reference is the actor's base with adapters disabled, costing no extra memory; at T2 it is a frozen SFT copy adding 1.2 GB for 0.6B. Trainable state is 9.5 GB at 16 bytes per parameter; the total is the 21.4 GB ledger of [Section 25.2](#sec_lm_rlhf_ppo) minus critic and reward head.

Logging: mean chosen and rejected log-probabilities, margin, loss, implicit reward mean, fraction of positive margins, mean lengths and validation win rate. A chosen log-probability falling much faster than the rejected, or a margin growing while development win rate is flat, is overfitting or displacement; a near-zero margin after the first epoch is underfitting; a rising rejected log-probability signals a pairing or tokenization error.

Evaluation uses the Qwen3.8-27B judge, different from the pair labeller, comparing the fine-tuned answer with SFT's to fresh prompts in both orders; a win requires the same verdict in both orders and a disagreement counts one half, with judged and length-controlled win rates and a paired interval over prompts. Ablations are the reference (SFT, base, uniform), the β sweep, online versus offline arm A, and SimPO as an exercise; every arm uses the same prompts, judge and tie rule. The claim rule: judged win rate over SFT must exceed 0.5 with its paired interval excluding 0.5; both log-probabilities must fall while the margin grows; online beats offline only if the difference's interval excludes zero and the sign agrees in two of three seeds, otherwise "no difference detected".

### Token-Level Gradients and the Sequence Log-Ratio <a id="dpo-tokens" name="dpo-tokens"></a>

The sequence log-ratio is a sum, $h\_\theta(y) = \sum\_{t=1}^{\lvert y\rvert} \left(\log\pi\_\theta(y\_t\mid s\_t) - \log\pi\_{\text{ref}}(y\_t\mid s\_t)\right)$, and the pair weight multiplies every term with the same scalar. A token's gradient is proportional to how much its log-probability can move: the pair pushes toward tokens where the policy already diverges from the reference and away from the rejected response's diverging tokens. A token in both responses (shared context, common opening) receives opposite pushes and largely cancels; differing tokens get the net push. No term attributes the difference to the token that caused the rejection.

Length scales the margin: with per-token mean log-ratio differences $\bar\delta\_w, \bar\delta\_l$ and lengths $L\_w, L\_l$, $\Delta = \beta(L\_w \bar\delta\_w - L\_l \bar\delta\_l)$, so short and long pairs with the same per-token gap differ and the logistic weight saturates faster for long pairs. With per-token differences $+0.01$ and $-0.01$, lengths 100 and 100 give $\Delta = 2\beta$ — $0.2$ at $\beta = 0.1$, weight $\sigma(-0.2) = 0.45$ — while lengths 400 and 400 give $\Delta = 8\beta = 0.8$ and weight $0.31$; the long pair's weight is two thirds of the short pair's before any quality difference. Dividing $h$ by L (SimPO) makes the margin per-token while leaving the data's length correlations untouched. The book keeps DPO's sum, reports mean per-token log-ratios beside sequence margins, and treats normalization as an ablation.

A token-level variant could weight tokens within a response, but the pair's label is a sequence-level event with no information about which token was responsible; any weighting is a prior. The practical choices are normalization and masking: sum only supervised response tokens, exclude prompt and padding exactly, apply the same mask to policy and reference, and count end-of-turn as supervised. A tokenization mismatch or a mask including prompt tokens in one response only shifts the margin by a policy-independent term; the masking test compares the summed log-ratio with a by-hand computation.

### DPO as a Policy Gradient and the Comparison with PPO <a id="dpo-rl-view" name="dpo-rl-view"></a>

The DPO gradient has the form of a policy gradient with the implicit reward as score function: score functions of chosen and rejected responses weighted by the same pair-level coefficient. An on-policy policy gradient with $r = \beta\log(\pi/\pi\_{\text{ref}})$ would weight the chosen by something like $\sigma(-\Delta)$ and the rejected by $-\sigma(-\Delta)$; DPO is the offline differencing, which is why it needs no sampling distribution and why its weight is the probability the Bradley-Terry model under the current implicit reward misorders the pair. The gradient is zero when the model is certain and largest at $\Delta = 0$; a policy-gradient method with a fixed reward keeps pushing a well-ordered pair, while DPO's weight vanishes as the pair is learned.

PPO samples from the policy, scores with an explicit reward model and takes a clipped step; DPO takes fixed pairs, uses the reference as anchor and takes a supervised step. Both solve the same objective at the optimum when pairs cover the policy's support; otherwise DPO fails on coverage and displacement while PPO fails on reward hacking and variance.

| method | samples from | reward source | loss on | main failure |
|---|---|---|---|---|
| PPO | current policy | explicit reward model | sampled responses | reward hacking, variance |
| offline DPO | fixed pairs | implicit (reference) | fixed pairs | coverage, displacement |
| online DPO | current policy | judge or reward model | fresh pairs | labeller cost and bias |
| IPO / SimPO / ORPO | fixed pairs | implicit or none | fixed pairs | target / length / SFT competition |
| KTO | unpaired examples | implicit with batch KL | individual responses | batch statistic noise |

Credit assignment differs: PPO's per-token advantages concentrate on the span that mattered through GAE; DPO's sequence difference spreads the weight uniformly over both responses. DPO's sequence difference is a lower-variance estimator of the pair's direction, while the token-level advantage is higher-variance but more targeted.

### Implementing DPO: Log-Probabilities, Memory and Checks <a id="dpo-impl" name="dpo-impl"></a>

The tokenizer renders prompt and both responses with the chat template, concatenates prompt prefix and response, and records the supervised mask from template offsets; policy log-probabilities are the sum over supervised tokens of the chosen token's log-softmax under current weights, computed in fp32 because the log-ratio subtracts two sums and bf16 accumulation over hundreds of tokens loses precision the margin amplifies. Reference log-probabilities are computed once before training with reference weights (or adapters disabled) in eval mode and cached per pair; recomputing doubles forward cost, and dropout or a moved policy makes the anchor move. The cache is indexed by pair and response, entries are fp32, and the notebook asserts a cached value equals a recomputed one within bf16 tolerance, catching a cache keyed by the wrong column or a training-mode reference.

The memory ledger is the PPO ledger with critic and reward removed: at 0.6B full fine-tuning 9.5 GB policy plus 1.2 GB frozen reference, 10.7 GB static before activations; the reference can be freed after the cache is built, or kept for new pairs. LoRA shares the base with the reference through `d2l.lora_disabled`, holding only adapter state, so static state stays under 4 GB. Compute: 20,000 pairs of two responses of 300 supervised tokens are 12 million tokens; policy forward and backward plus the cached reference forward cost about $6 P D = 6 \times 6 \times 10^8 \times 1.2 \times 10^7 \approx 4.3 \times 10^{16}$ FLOPs, minutes on one GPU at a tenth of peak; the cache build is a forward at $2 P D$.

Checks precede training: at a policy equal to the reference the loss is $\log 2$ and the derivative with respect to $\log\pi\_\theta(y\_w\mid x)$ is $-\beta/2$; a by-hand pair gives the same log-ratio as the masked sum, and a prompt-masked log-ratio differs by a constant that cancels only if both responses share the prompt mask; the gradient with respect to logits agrees with autograd in float64 to $10^{-10}$; the reference cache matches recomputation; TRL's `DPOTrainer` matches the first-batch loss within bf16 tolerance; the learning rate is selected on the development slice. A gradient-norm spike in the first step usually means stale reference log-probabilities or a mask including padding, and the equality checks run before the optimizer.

### Evaluating DPO Beyond the Win Rate <a id="dpo-eval-more" name="dpo-eval-more"></a>

The judged win rate over SFT is the headline. The implicit reward's accuracy on held-out pairs — pairwise accuracy from $\beta(h\_\theta(y\_w) - h\_\theta(y\_l))$ — can rise while actual judgments shift, so the external judge remains the claim. The KL between trained policy and reference on sampled prompts is the distance travelled; a win rate rising with KL far outside the development β sweep is exploiting pairs or the reference's support. Length diagnostics (mean chosen/rejected log-probabilities per token, mean pair lengths, generation lengths) expose a length effect when raw win rate rises while length-controlled win rate stays flat. The notebook reports win rate against SFT and against the reference labeller's preferred response, and a same-prompt, different-seed comparison measures diversity or collapse via held-out prompt categories and distinct-answer counts. A paired interval over prompts must exclude the null, and the judge's position consistency is printed beside the win rate.

### What the Notebook Measures <a id="dpo-notebook" name="dpo-notebook"></a>

The notebook asks how chosen and rejected log-probabilities move under DPO, and whether pairs from the policy itself change the judged win rate. It trains on the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) with the tokenized pairs of [Section 25.1](#sec_lm_reward_models). At T2: full fine-tuning on 20,000 length-filtered pairs, one epoch, $\beta \in \\{0.05, 0.1, 0.3\\}$ and a learning rate from $\\{5 \cdot 10^{-7}, 10^{-6}\\}$ chosen on a 100-prompt development slice; T1 is LoRA rank 16 on 4,000 pairs. Reference log-probabilities are cached once under `d2l.lora_disabled`. The comparison is arm A, offline pairs, against arm C, three online rounds of 256 new prompts with two samples each from the current policy, labelled by the head of [Section 25.1](#sec_lm_reward_models); the labeller is never the judge.

Checks: at the reference the loss is $\log 2$ and the derivative with respect to $\log\pi\_\theta(y\_w\mid x)$ is $-\beta/2$; cached reference log-probabilities equal recomputed ones after 20 steps within bf16 tolerance; TRL's `DPOTrainer` on the same 4,000 pairs matches the first-batch loss within bf16 tolerance; the displacement formula is checked against a gradient step at $\eta = 10^{-4}$ to relative $10^{-3}$. The claims are three: judged win rate over SFT exceeds $0.5$ with its paired interval; both mean log-probabilities fall while the margin grows; online beats offline only if the difference's interval excludes zero and the sign agrees in at least two of three seeds. Wins are judged by `d2l.judge_pairwise` in both orders: same verdict in both orders, disagreement half. Reused pieces are `d2l.token_logprobs`, `d2l.paired_bootstrap`, `d2l.cache_ref_logps`, `d2l.ches`, and the committed artifacts `lm-pairs-uf-tok` and `lm-dpo-qwen3-0p6b`.

<!-- Figure slot: fig_lm_dpo_logps: mean chosen and rejected log-probability per token and their margin against steps, with the judged win rate on the right axis. -->
<!-- Figure slot: fig_lm_po_family: the relatives placed on two axes, data source and modelling assumption. -->

### Summary <a id="summary-3" name="summary-3"></a>

- DPO substitutes the implicit reward $\beta h\_\theta(y)$ into Bradley-Terry and minimizes $-\log\sigma(\beta h\_\theta(y\_w) - \beta h\_\theta(y\_l))$; $Z(x)$ cancels, the log-ratio is a sum over supervised tokens, and no sampling or reward model is needed. Gradient: $-\beta\sigma(-\Delta)(\nabla\log\pi\_\theta(y\_w\mid x) - \nabla\log\pi\_\theta(y\_l\mid x))$, one scalar weight per pair on every token; at the reference loss is $\log 2$ and the chosen log-probability derivative is $-\beta/2$.
- DPO follows from the KL-regularized optimum $\pi^\ast \propto \pi\_{\text{ref}} \exp(r/\beta)$: solving $r = \beta\log(\pi^\ast/\pi\_{\text{ref}}) + \beta\log Z(x)$ and substituting into Bradley-Terry cancels $Z(x)$; the equivalence is exact when the policy class contains the tilted optimum. The reference fixes the reward's zero: SFT, base and uniform references train different policies.
- Likelihood displacement: shared parameters let both log-probabilities fall while the margin grows. One step moves logits by $\delta z = cK(e\_w - e\_l)$ with $c = \eta\beta\sigma(-\Delta)$; the margin changes by $c(K\_{ww} - 2K\_{wl} + K\_{ll}) \ge 0$, while $\delta\log\pi\_\theta(y\_w\mid x)$ can be negative; for $K = I$ it is $c(1 - \pi\_w + \pi\_l) > 0$; `d2l.ches` predicts displacement.
- DPO is offline: pairs cover only their responses, the rejected gradient reallocates mass to unlabelled tokens, and the generator may differ from the reference; iterative DPO, online DPO and rejection-sampling SFT restore coverage. The variants change one assumption each: IPO targets margin $1/(2\tau)$; KTO uses unpaired feedback with batch KL z₀; SimPO drops the reference and length-normalizes with margin γ; ORPO adds an odds-ratio term to SFT.
- A run keeps the learning rate small ($5\cdot 10^{-7}$, $10^{-6}$ full fine-tuning), selects $\beta \in \\{0.05, 0.1, 0.3\\}$ on a development slice, runs one epoch, and logs chosen/rejected log-probabilities, margin, lengths and validation win rate; evaluation is a both-order judged win rate plus length-controlled win rate with paired intervals.
- The margin $\Delta = \beta(L\_w \bar\delta\_w - L\_l \bar\delta\_l)$ scales with length; the gradient weights all tokens equally and has no within-response credit assignment; DPO's gradient is an offline policy gradient with the implicit reward as score function, largest at $\Delta = 0$. Implementation: masked fp32 sums, cached eval-mode reference log-probabilities, 10.7 GB static state, $4.3 \times 10^{16}$ FLOPs for 12M tokens; exact loss and gradient checks precede training.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(derive) DPO gradient and the IPO target.** Differentiate the DPO loss, show the sigmoid weight and difference of log-probability gradients, and show that the IPO loss has its minimum at margin $1/(2\tau)$ and equals $1/(4\tau^2)$ at the reference.
1. **(derive) Margin dynamics under gradient flow.** With a fixed pair and gradient flow on $m = h\_w - h\_l$, show that DPO's margin grows like $\log t$ while IPO's converges to $1/(2\tau)$.
1. **(derive) Displacement in the smallest case.** Verify $\delta\log\pi\_w/c = -0.0170$ and margin change $+0.01998c$ for the three-response example, show $K = I$ gives $c(1 - \pi\_w + \pi\_l) > 0$, and check a real gradient step at $\eta = 10^{-4}$.
1. **(measure) A β sweep against displacement and KL.** Repeat T1 at $\beta \in \\{0.05, 0.1, 0.3\\}$: report chosen log-probability change, margin, centred hidden-embedding similarity, sampled KL and win rate.
1. **(measure) The reference ablation.** Train the same pairs with the SFT, base and uniform references; compare win rate, log-probability trajectories and KL, and say which reference keeps the chosen probability from falling.
