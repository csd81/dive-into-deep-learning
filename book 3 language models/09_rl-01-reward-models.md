# Preference Optimization and Reinforcement Learning — Part 1 of 2

Part 1 of 2 of [Preference Optimization and Reinforcement Learning](09_rl.md).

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
[Section 24.2](08_finetuning.md#sec_lm_sft). The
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
reward optimized against is what [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization) exploits.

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
[Section 24.1](08_finetuning.md#sec_lm_full_finetuning): about 9.5 GB of static state at 16 bytes per parameter for full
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
judge. The model is `d2l.RewardModel` on the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft), trained on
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
[Section 24.1](08_finetuning.md#sec_lm_full_finetuning). The **critic** supplies $V\_w(s)$, one scalar value per token, and is trained
beside the actor at the same 16 bytes per trainable parameter. The
**reference** $\pi\_{\text{ref}}$ is a frozen copy of the SFT checkpoint that anchors the KL
penalty, and the **reward** $r\_\phi$ is the frozen head of [Section 25.1](#sec_lm_reward_models); each is forward
only and costs 2 bytes per parameter in bf16, with no gradients and no
optimizer state.

For Qwen3-0.6B, whose $596{,}049{,}920$ parameters are the same as in [Section 24.2](08_finetuning.md#sec_lm_sft), the actor and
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
passes; sampling leads in every measured configuration, which is why [Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems) moves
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
of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization).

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
critic-free methods of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) replace the learned baseline with a group of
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
against $d = \sqrt{D\_{\text{KL}}}$ as in [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization)), because it shows the path the run takes rather than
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
| entropy collapses in tens of steps | update too large, or positive advantage concentrated on high-probability tokens | the covariance formula of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr); asymmetric clip or entropy term |
| value loss spikes at the first step | critic initialized too large | explained variance and the value head's initial scale |
| KL falls toward zero while reward stalls | β too high or a controller target too low | the β trace and the reward-scale ledger |
| ratios drift far from one within one batch | too many PPO epochs or minibatches over the same rollouts | epoch count and the ratio histogram |
| reward rises then falls with KL continuing | overoptimization; the proxy is being exploited | referee and KL peak of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization) |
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
above detect instability, not exploitation. The independent referee of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization),
the perturbation probes and the general suite are the only measures of whether
the reward curve means a better model, and every claim of a PPO improvement in
the notebook names the referee's verdict beside the proxy's.

### PPO's Relatives: Critic-Free Baselines and When They Win <a id="ppo-variants" name="ppo-variants"></a>

PPO with a critic is one point in a family defined by what replaces the
baseline and how the samples are normalized. The family matters because the
critic is the memory-expensive part and because the group sampling of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)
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
objective of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) carries the per-token k₃ penalty in the loss and sets $\beta = 0$ in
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
multiplies by K; when generation dominates the step, which [Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems) shows it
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

The policy is the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) with the reward head of [Section 25.1](#sec_lm_reward_models); prompts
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
[Section 25.1](#sec_lm_reward_models), and `d2l.lora_disabled` from [Section 24.4](08_finetuning.md#sec_lm_lora); the fallbacks are a separate LoRA critic when the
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
   curves, and say what this has in common with [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr).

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
built from the supervised tokens of [Section 24.2](08_finetuning.md#sec_lm_sft) and summed, not averaged, over them.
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
| SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) | $\beta(\log\pi\_\theta - \log\pi\_{\text{SFT}})$ | drift from the instruction-tuned policy | the default; pairs from another model have an off-policy gap |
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
is the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft). On the T1 LoRA run the reference is the actor's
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

The memory ledger is the PPO ledger of [Section 25.2](#sec_lm_rlhf_ppo) with the critic and the reward model removed. At 0.6B full fine-tuning the trainable policy is 9.5 GB at 16 bytes per parameter and the frozen reference is 1.2 GB in bf16, 10.7 GB static before activations or logits; the reference can be freed after the cache is built if the policy is the only thing that needs it, bringing the steady state to the 9.5 GB policy, or kept if the run recomputes reference log-probabilities for new pairs. The LoRA configuration shares the base weights with the reference through `d2l.lora_disabled` and holds only the adapters' trainable state, so the static state stays under 4 GB and the reference forward costs the base's forward only when the cache is built. The compute arithmetic is like the reward model's: 20,000 pairs of two responses of, say, 300 supervised tokens each are 12 million tokens, and the policy's forward and backward plus the cached reference's forward cost on the order of $6 P D = 6 \times 6 \times 10^8 \times 1.2 \times 10^7 \approx 4.3 \times 10^{16}$ FLOPs, a few minutes on one modern GPU at a tenth of peak; the cache build is a forward over the same tokens at $2 P D$, a small fraction of the training cost.

A short list of implementation checks precedes any training. At a policy equal to the reference the loss is $\log 2$ and the derivative with respect to the chosen response's log-probability is $-\beta/2$; the notebook computes both. The sum is over supervised tokens only: a by-hand pair with a known prompt and responses gives the same log-ratio as the masked sum, and a prompt-masked log-ratio differs from the unmasked one by a constant that the pair difference cancels only if both responses share the prompt's mask, which a mismatched template breaks. The gradient of the loss with respect to the policy's logits agrees with autograd in float64 to $10^{-10}$; the reference log-probability cache matches a recomputation; the TRL `DPOTrainer` on the same batch matches the first-batch loss within bf16 tolerance; and the optimization's learning rate is selected on the 100-prompt development slice. The betas, the warm-up and the gradient clipping follow the SFT recipe with the small DPO learning rate; a gradient norm spike in the first step usually means the reference log-probabilities are stale or the mask included padding, and the notebook's order puts the equality checks before the optimizer so that such a run fails loudly rather than diverging quietly.

### Evaluating DPO Beyond the Win Rate <a id="dpo-eval-more" name="dpo-eval-more"></a>

The judged win rate over the SFT policy is the headline number, and the notebook pairs it with diagnostics that make a win interpretable. The implicit reward's accuracy on a held-out pair set asks whether the DPO policy orders pairs it was not trained on according to the reference labeller -- the same pairwise accuracy as a reward model's evaluation, computed from $\beta(h\_\theta(y\_w) - h\_\theta(y\_l))$ on unseen pairs -- and its margin distribution shows how confident the policy's implicit reward is; because the implicit reward is a log-ratio, its accuracy can rise while the policy's actual judgments shift, so the external judge's result remains the claim and the pair accuracy is the diagnostic. The KL between the trained policy and the reference on a sample of prompts, $\mathbb{E}[\log\pi\_\theta(y) - \log\pi\_{\text{ref}}(y)]$ under the policy or the reference, is the distance the policy has travelled and the quantity the objective prices; a run whose win rate rises with a KL far outside the range the development sweep of $\beta$ produced is exploiting the pairs or the reference's support, and the notebook reports the KL beside every win rate as the PPO section reports the sampled KL.

The length diagnostics are the third family. The mean chosen and rejected response log-probabilities per token, the mean lengths of the chosen and rejected responses in the training pairs, and the lengths of the model's own generations under the judge prompts are plotted together; a win rate that rises while the length-controlled win rate stays flat is the length effect that the implicit reward's sequence sum contains, and a length-controlled win rate that rises while the raw one stays flat would be the reverse. The notebook also reports the win rate against the SFT checkpoint and against the reference labeller's preferred response, because a policy can beat the SFT model's answers on the judge while agreeing less with the reference preferences it was trained on; the two comparisons answer different questions (general improvement versus faithfulness to the pairs). Finally, a same-prompt, different-seed comparison of the policy's samples measures the policy's diversity or collapse: a policy that has collapsed onto a narrow set of responses may win pairs against the SFT model yet fail on prompts whose answer requires another form, and the notebook's held-out prompt categories and the distinct-answer count under sampling are the check. The claim rule of the practice subsection applies to every one of these numbers: a paired interval over prompts must exclude the null before a difference is reported, and the judge's position consistency is printed beside the win rate.

### What the Notebook Measures <a id="dpo-notebook" name="dpo-notebook"></a>

The notebook asks how the chosen and rejected log-probabilities move under
DPO, and whether pairs drawn from the policy itself change the judged win
rate. It trains on the SFT checkpoint of [Section 24.2](08_finetuning.md#sec_lm_sft) with the tokenized pairs of [Section 25.1](#sec_lm_reward_models).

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
