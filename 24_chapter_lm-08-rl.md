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
- [Further Reading](#sec_lm_rl_fr)


The reader derived GRPO and DPO on a toy verifier task in Advanced and saw the KL-regularized optimum in closed form; on a real language model the reward is a second network that can be wrong, sampling takes most of every step, four copies of the model compete for one GPU, and the policy learns whatever the reward left unsaid. This chapter runs the methods the reader already knows on Qwen3-0.6B and measures the symptoms that decide which variant is usable.

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "Chapter 8 Preference Optimization and Reinforcement Learning").
Blueprint: docs/llm/blueprints/ch08_rl.md.
The plan is a specification, not book text; this comment is replaced
when the chapter is written.

**Label:** `chap_lm_rl` · 7 sections plus one Further Reading notebook · T1 to T3.
**Hook:** The reader derived GRPO and DPO on a toy verifier task in Advanced and saw the KL-regularized optimum in closed form; on a real language model the reward is a second network that can be wrong, sampling takes most of every step, four copies of the model compete for one GPU, and the policy learns whatever the reward left unsaid. This chapter runs the methods the reader already knows on Qwen3-0.6B and measures the symptoms that decide which variant is usable.
**Route:** How is a reward learned from comparisons, and what else does it learn (8.1)? How do four models fit one GPU and what does the per-token KL penalty do (8.2)? Why can preference pairs train the policy directly, and what changes with the reference and the pairing (8.3)? What changes when the reward is a checker (8.4)? Why is generation the cost, and what does a stale sample do to the gradient (8.5)? How far can a proxy reward be optimized before an independent referee disagrees (8.6)? How is safety measured, at rest and under attack (8.7)?
**Out of scope:** The policy-gradient, baseline, PPO and KL-regularized derivations stay in `sec_policygradient`, `sec_baselines`, `sec_ppo` and `sec_regularized`; the token MDP, the GRPO objective with its DAPO, GSPO and Dr. GRPO variants, the k3 fact and the DPO derivation stay in `sec_rl_sequences` and `subsec_pg_loss_divisor`. Training reasoning models and process rewards are `sec_lm_reasoning_training` and `sec_lm_verifiers` (Chapter 9); multi-turn agent RL is `sec_lm_agentic_rl` (10.4); prompt injection through tools is `sec_lm_agent_eval` (10.5); on-policy distillation is `sec_lm_onpolicy_distillation` (9.2).
**Writer notes:**
- *Notation.* The chapter uses `tab_rl_notation` (owner `sec_mdp`) verbatim: $x, y, r(x, y)$ (prompt, response, verifier score), $K$ (responses per prompt), $\pi_\theta$, $\pi_{\textrm{ref}}$ and $\beta$, $\rho_t$ and $\epsilon_{\textrm{clip}}$, $\hat{G}_t$, $A^\pi$, $\delta_t$, $w$ and $w^-$ for critic parameters, $\pi_e$ for the behavior policy. The chapter intro states, in one short table labelled `tab_lm_rl_symbols`, the rows it adds: $r_\phi(x, y)$ the learned reward, $y_w, y_l$ the preferred and rejected response, $h_\theta(y) = \log \pi_\theta(y \mid x) - \log \pi_{\textrm{ref}}(y \mid x)$ the sequence log-ratio (so the implicit reward is $\beta h_\theta$), $|y|$ the response length with EOS, $L_{\max}$ the constant divisor, the token-level state $s_t = (x, y_{<t})$ (defined in `sec_rl_sequences` prose, not in the table), and the policy lag $k$ in optimizer steps. The inference engine's sampling policy is written $\pi_e$, the table's behavior policy, not a new symbol. The label `tab_rl_notation_contract` does not exist; never cite it. $w$ is never the preferred response (only the subscript of $y_w$); DPO's per-pair weights are $\lambda$; $\epsilon$ is a clip half-width or exploration rate and never a numerical constant (`eps` in code, "a small constant" in prose).
- *Running models.* Every notebook works on Hugging Face Qwen3 checkpoints through `d2l.load_hf` (vLLM compatibility and `generate` speed); the book's own `Qwen3GPT` is not used here. The policy is the SFT checkpoint of 7.2, `DATA_HUB['lm-sft-qwen3-0p6b']` (Qwen3-0.6B-Base after instruction tuning with the part's template `d2l_chatml_v1`: ChatML, no `<think>` block, generation prompt exactly `<|im_start|>assistant\n`, end-of-turn `<|im_end|>` id 151645, pad `<|endoftext|>` id 151643). Fallback if the artifact is unavailable: `Qwen/Qwen3-0.6B` post-trained with its shipped template and `enable_thinking=False`, selected by a config flag `template='qwen3_nothink'`; the notebook prints the first assistant tokens under both templates, and one run never mixes templates (a pair, its reference and its policy are rendered by the same template). The judge is the part's judge after 1.5, Qwen3.8-27B in RedHat's W4A16 build (`RedHatAI/Qwen3.8-27B-INT4`), text-only, non-thinking, greedy; it is served by vLLM on one whole 24 GB card, started after the policies are freed, so only the judge cells claim the card and every other T1 cell stays within 15 GiB. Readers with less memory use the bf16 weights on OpenRouter (`qwen/qwen3.8-27b`) or replay the committed verdicts. The R1-Zero-style replicate in 8.4 and the systems runs in 8.5 use `Qwen/Qwen3-1.7B-Base` (1,720,574,976 parameters, Apache-2.0) with a minimal plain-text prompt and no chat template.
- *Shared library and artifacts.* 8.1 exports everything the course paths need when 8.2 is skipped: `d2l.PreferenceData`, `d2l.collate_pairs`, `d2l.RewardModel`, `d2l.bt_loss`, `d2l.reliability`, `d2l.token_logprobs`, `d2l.sequence_logprob`. 8.2 exports `d2l.kl_estimators`, `d2l.rlhf_rewards`, `d2l.gae`, `d2l.masked_whiten`, `d2l.ppo_loss`, `d2l.value_loss`, `d2l.PhaseTimer`, `d2l.rlhf_memory`, `d2l.ppo_rlhf_train`. 8.3 exports `d2l.dpo_loss`, `d2l.implicit_reward`, `d2l.cache_ref_logps`, `d2l.dpo_train`, `d2l.win_rate`, `d2l.ches`, the variant losses `d2l.ipo_loss`, `d2l.simpo_loss`, `d2l.orpo_loss`, `d2l.kto_loss`, `d2l.online_dpo_round` and the registry `d2l.PO_LOSSES`. 8.4 exports `d2l.ArithmeticTasks`, `d2l.gsm8k_tasks`, `d2l.canonical_answer`, `d2l.verify_math`, `d2l.verifier_tests`, `d2l.group_advantages`, `d2l.sample_responses`, `d2l.dynamic_filter`, `d2l.overlong_penalty`, `d2l.cispo_loss`, `d2l.gspo_loss`, `d2l.token_entropy`, `d2l.grpo_train`, `d2l.fit_sigmoid_scaling`. 8.5 exports `d2l.Timeline`, `d2l.rl_step_model`, `d2l.simulate_pipeline`, `d2l.is_weights`, `d2l.ess`, `d2l.VersionedBatch`, `d2l.policy_lag`, `d2l.sync_weights`, `d2l.rl_system_script`. 8.6 exports `d2l.bon_kl`, `d2l.bon_expected_gold`, `d2l.gao_fit`, `d2l.length_residualize`, `d2l.rm_ensemble`, `d2l.sycophancy_gap`. 8.7 exports `d2l.refusal_rates`, `d2l.jailbreak_eval`, `d2l.extraction_rate`. Imported from Chapter 7: `d2l.render_chat`, `d2l.sft_loss`, `d2l.completion_logprobs`, `d2l.chunked_lm_loss`, `d2l.add_lora` (alias `d2l.apply_lora`), `d2l.LoRALinear`, `d2l.lora_disabled` (the reference policy is the same weights with adapters off, at no extra memory). Imported from Chapter 1: `d2l.pass_at_k`, `d2l.extract_answer`, `d2l.EvalSuite`, `d2l.paired_bootstrap` (returns a `BootstrapResult` with `.mean` and `.ci`, not a tuple), `d2l.judge_pairwise` (returns a `JudgeResult` with `.pref_a`, `.verdict`, `.position_bias`). Committed artifacts (`DATA_HUB`, safetensors, LoRA adapters unless stated): `lm-rm-qwen3-0p6b-uf`, `lm-rm-qwen3-0p6b-hh`, `lm-pairs-uf-tok` (8.1); `lm-ppo-qwen3-0p6b` (8.2); `lm-dpo-qwen3-0p6b`, `lm-judgments-*` (8.3); `lm-arith-tasks`, `lm-grpo-qwen3-0p6b`, `lm-grpo-qwen3-1p7b-base` (8.4; consumed by 9.3 and 9.6); `lm-rlsys-logs` (8.5, T3); `lm-overopt-logs` (8.6); `lm-safety-rates`, `data/should_refuse_categories.md`, `data/should_refuse_rubric.md`, `data/overrefusal.jsonl` (8.7). Every T2 or T3 run commits a `config.json` (seed, revisions, package versions, notebook commit) so analysis cells never need a GPU.
- *Assignment.* The chapter hosts A7 (`sec_lm_a7`, SFT then DPO then GRPO on Qwen3-0.6B; part 1, the SFT stage `sec_lm_a7_sft`, is hosted by 7.2) at the end of the chapter and A8 (`sec_lm_a8`, safety and red-teaming) inside 8.7. The A7 autograder is fixed by the blueprint (ch08 "Assignment"): float64 CPU unit tests for `dpo_loss` (`atol=1e-10`; loss $\log 2$ at policy equal to reference to `1e-12`), `group_advantages` (population standard deviation, all-equal group returns exact zeros, `loo=True` returns $\tfrac{K}{K-1}(r_i - \mu)$), `ppo_loss` (three aggregation modes reproduce enumerated gradients on a 3-response toy to `atol=1e-8`, masked tokens have exactly zero gradient), `token_logprobs` on four edge cases (empty response, EOS-only response, truncated response, left-padded batch); a T1 integration test that trainer log-probabilities agree with the sampler's within three times the reference run's mean absolute difference; outcome floors published at half the reference gain after five seeded staff runs. The judge in A7 is the part's Qwen3.8-27B judge; the optional independent referee is `Skywork/Skywork-Reward-V2-Qwen3-1.7B` (verified on the Hub), named in the starter kit as a check on the judge, never as the training reward.
- *Compute.* T1 is one 16 GB GPU with at most 15 GiB: a frozen bf16 0.6B backbone is about 1.2 GB (596,049,920 parameters), so everything else is activations, adapters, adapter optimizer state and the vLLM KV cache; sequence lengths are capped at 512 tokens at T1. T2 is one A100 40 GB (about 38 GiB usable). T3 (8.5 only) is one 8x A100 40 GB node, run once per release with committed logs. vLLM and the trainer pin different `torch` versions, so the engine runs in its own environment and the notebook talks to it over HTTP or through the vLLM `LLM` class in a subprocess (blueprint `00_conventions.md` "Software"); 1.1 prints the pins.
- *Cross-chapter consistency.* Every log-probability in the chapter goes through 8.1's `d2l.token_logprobs` with 7.2's mask convention (supervised tokens are assistant content plus the closing `<|im_end|>`; the role header, the newline after `<|im_end|>` and all user tokens are excluded); DPO's chosen and rejected completions and GRPO's samples use the same mask. Sampling temperature and scoring temperature are always equal. The per-token versus per-sequence aggregation vocabulary ('sample', 'token', 'const') is fixed in 8.2's `ppo_loss` and reused by 8.4 and 10.4. The arithmetic verifier of 8.4 is the one 9.3, 9.4 and 10.4 call; its test table runs before any training cell.
**Teaching sources:**
- [RLHF Book](https://rlhfbook.com/) (Nathan Lambert): the sequence of topics and the vocabulary of implicit rewards, rejection sampling and direct alignment; read its reward-model, policy-gradient and regularization chapters alongside 8.1 to 8.5.
- [Illustrating RLHF](https://huggingface.co/blog/rlhf) (Hugging Face): the four-model picture that 8.2 turns into a memory table.
- [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) (John Schulman): the k1, k2, k3 estimators; 8.2 extends it to the gradients.
- [Reward Hacking in RL](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) (Lilian Weng): the catalogue of exploits for 8.1 and 8.6.
- [Adversarial Attacks on LLMs](https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/) (Lilian Weng): the jailbreak families and defences surveyed for 8.7.
- [Stanford CS336](https://cs336.stanford.edu/), [assignment 5: alignment and reasoning RL](https://github.com/stanford-cs336/assignment5-alignment): the shape of a graded SFT, DPO and GRPO assignment (A7 differs by its one 0.6B model and its intervals) and the optional safety part.
- [Stanford CS224N, Winter 2026](https://web.stanford.edu/class/cs224n/) and [Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26): the post-training and social-impact lectures that 8.7 answers; neither has public autograders.
- [Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/): the off-policy-correction lectures behind 8.5.
- [TRL documentation](https://huggingface.co/docs/trl/index) ([repository](https://github.com/huggingface/trl)): `RewardTrainer`, `DPOTrainer`, `GRPOTrainer` as the library oracle in every section; pin the release (the PPO trainer page exists only on the `main` documentation, so 8.2 compares against OpenRLHF instead).
- [verl documentation](https://verl.readthedocs.io/en/latest/) ([repository](https://github.com/verl-project/verl)) and [vLLM's RLHF guide](https://docs.vllm.ai/en/latest/training/rlhf.html): the production layouts and weight-synchronization hooks of 8.5.
- [HarmBench](https://github.com/centerforaisafety/HarmBench) and [XSTest](https://github.com/paul-rottger/xstest): the public should-refuse behaviours with attack suites and the public should-comply set of 8.7.
**Further Reading:** `sec_lm_rl_fr`: asynchronous RL corrections (single-rollout asynchronous optimization, off-policy RL without ratios, clipped and masked weights), training against written principles (constitutional and deliberative alignment), reward-model ensembles, RL scaling studies, watermarking.
-->

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read the *RLHF Book*, the TRL documentation and *Illustrating RLHF*.
Between them they give the vocabulary of preference optimization, the library
oracle for every trainer, and the four-model picture of the RLHF pipeline. The
Further Reading section is a reading notebook with no training run.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) and its [assignment 5: alignment and reasoning RL](https://github.com/stanford-cs336/assignment5-alignment) shape the SFT, DPO and GRPO assignment of this chapter and its optional safety part.
- [Stanford CS224N, Winter 2026](https://web.stanford.edu/class/cs224n/) and [Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26) give the post-training and social-impact lectures behind [Safety Evaluation and Red-Teaming](#sec_lm_safety); [Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/) gives the off-policy-correction lectures behind [RL Training Systems](#sec_lm_rl_systems).

**Reward models and preference optimization**

- The [RLHF Book](https://rlhfbook.com/) (Nathan Lambert) organises the vocabulary of implicit rewards, rejection sampling and direct alignment; read its reward-model, policy-gradient and regularization chapters beside [Reward Models](#sec_lm_reward_models) through [RL Training Systems](#sec_lm_rl_systems).
- [Illustrating RLHF](https://huggingface.co/blog/rlhf) draws the four-model picture that [RLHF with PPO at Language-Model Scale](#sec_lm_rlhf_ppo) turns into a memory table, and [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) gives the k1, k2 and k3 estimators that section extends to gradients.
- [Reward Hacking in RL](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) catalogues the exploits of [Reward Models](#sec_lm_reward_models) and [Reward Overoptimization](#sec_lm_overoptimization); [Adversarial Attacks on LLMs](https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/) surveys the jailbreak families and defences of [Safety Evaluation and Red-Teaming](#sec_lm_safety).

**Libraries and training systems**

- The [TRL documentation](https://huggingface.co/docs/trl/index) ([repository](https://github.com/huggingface/trl)) supplies `RewardTrainer`, `DPOTrainer` and `GRPOTrainer` as the library oracle in every section; pin the release, since the PPO trainer page exists only on the main documentation, and compare PPO against OpenRLHF instead.
- The [verl documentation](https://verl.readthedocs.io/en/latest/) ([repository](https://github.com/verl-project/verl)) and [vLLM's RLHF guide](https://docs.vllm.ai/en/latest/training/rlhf.html) give the production layouts and weight-synchronization hooks of [RL Training Systems](#sec_lm_rl_systems).

**Evaluation and safety**

- [HarmBench](https://github.com/centerforaisafety/HarmBench) supplies public should-refuse behaviours with attack suites, and [XSTest](https://github.com/paul-rottger/xstest) the public should-comply set, for [Safety Evaluation and Red-Teaming](#sec_lm_safety).

## Reward Models <a id="sec_lm_reward_models" name="sec_lm_reward_models"></a>

The reader fitted a Bradley-Terry reward from comparisons on a gridworld in
[KL-Regularized Policy Optimization](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized),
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
[Supervised Instruction Tuning](24_chapter_lm-07-finetuning.md#sec_lm_sft). The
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
well ordered, and its second derivative with respect to $\Delta$ is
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

The first use of a reward model is to pick among samples. Sample $n$ answers
from the policy, score them with the head, and keep the highest-scoring one;
quality is then read by an independent judge, the part's Qwen3.8-27B, in both
orders so that its position bias is visible. The best-of-2 case makes the
arithmetic plain: if the reward orders a pair correctly with probability $p$,
it keeps the better response with probability $p$ against $1/2$ for a random
pick. Against $n = 1$, the judged win rate of best-of-$n$ is plotted with the
analytic KL cost of best-of-$n$ on a second axis,

$$\log n - \frac{n - 1}{n},$$

which is the price of tilting the policy toward high reward, and is a bound
for this selection, not the reward models' promise. The improvement is measured
at $n \in \\{1, 2, 4, 8, 16, 32, 64\\}$ on a committed sample pool; the same
reward optimized against is what 8.6 exploits.

### What the Notebook Measures <a id="rm-notebook" name="rm-notebook"></a>

The notebook asks how accurate a 0.6B reward model is on held-out comparisons,
how much of its score is length, and how far best-of-$n$ moves an independent
judge. The model is `d2l.RewardModel` on the 7.2 SFT checkpoint, trained on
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
since its $B$ is zero at the start; Transformers'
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
best-of-$n$ cell runs on a committed artifact, samples the SFT policy at the
seven values of $n$, scores with the head, and judges the chosen answers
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
- Best-of-$n$ keeps the highest-scoring sample; best-of-2 gains over a random
  pick by the reward's pairwise ordering probability $p$, and the analytic KL
  cost is $\log n - (n - 1)/n$.
- The notebook checks accuracy, calibration, length correlation, perturbations
  and best-of-$n$ against the judge, with splits by prompt and ties counted
  wrong.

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

## RLHF with PPO at Language-Model Scale <a id="sec_lm_rlhf_ppo" name="sec_lm_rlhf_ppo"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "8.2 RLHF with PPO at Language-Model Scale · T2").
Blueprint: docs/llm/blueprints/ch08_rl.md section 8.2.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** Four models share the GPU, and a per-token KL penalty folded into the reward keeps the policy near the reference while PPO's clipped ratios keep each update small.
**Opening:** The reader's PPO in `sec_ppo` had one network and a simulator that returned a state. Here the environment is the model itself (the next state is the context plus the token), the reward arrives once at the end of the response from 8.1's head, and four copies of a 0.6B model, actor, critic, reference and reward, must fit one GPU together with their activations. The open question is whether the reward model can be skipped altogether, which 8.3 answers.
**Teaches:**
- The four roles, what each needs (gradients, optimizer state, a forward pass only) and the memory ledger that follows: at 16 bytes per parameter the actor and critic cost about 9.5 GB each for 0.6B, the frozen reference and reward about 1.2 GB each; with LoRA the reference is the same weights with adapters off and the critic is a value head on the actor's hidden state.
- The per-token reward: $-\beta(\log \pi_{\theta_{\textrm{old}}} - \log \pi_{\textrm{ref}})$ at every token and the reward-model score at the last response token, a truncated response getting a fixed penalty; GAE over the response with the mask; whitening of advantages (population standard deviation over valid tokens, never over padding).
- k1, k2 and k3 as estimators of the KL value and of its gradient: k1 is unbiased for the value but has zero expected gradient, k3 is unbiased for the value and its gradient is that of the forward divergence, k2's gradient is that of the reverse divergence; where each belongs (in the reward or in the loss).
- The implementation details that change outcomes, as one table: dropout off in every role, left padding with explicit positions, value head initialization, value clipping, one or two PPO epochs over four minibatches, fp32 log-softmax, the EOS penalty.
**Derivation:** Bias and variance of k1 and k3 on a two-token vocabulary where the ratio $\pi_{\textrm{ref}} / \pi_\theta$ is $1/2$ on one token and $2$ on the other, with $\pi_\theta = (2/3, 1/3)$: both estimators have mean equal to the KL, $\tfrac{2}{3}\log 2 - \tfrac{1}{3}\log 2 \approx 0.231$, k1 takes the values $\pm \log 2$ with standard deviation $\approx 0.65$, k3 takes the values $\log 2 - 1/2 \approx 0.19$ and $1 - \log 2 \approx 0.31$ with standard deviation $\approx 0.05$; differentiating with the samples held fixed, the expected gradient of k1 is zero and that of k3 equals the gradient of $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$. The notebook checks all four facts on a 5-outcome categorical in float64 to `1e-9` and by Monte Carlo with two Gaussians ($2 \cdot 10^6$ samples).
**Notebook:**
1. Question: do the advantages the code computes equal hand-computed ones, and what does each role cost in seconds and bytes?
2. Model and data: PPO on the 7.2 SFT checkpoint with 8.1's reward head; prompts from UltraFeedback `train_prefs` disjoint from the reward model's training prompts; T2: LoRA r=32 on all linear layers, 200 steps of 64 prompts, 256 new tokens, two PPO epochs over four minibatches, $\gamma = 1$, $\lambda = 0.95$, $\epsilon_{\textrm{clip}} = 0.2$, $\beta \in \\{0, 0.05\\}$; T1: 60 steps of 16 prompts, 192 new tokens, one $\beta$ pair, three seeds.
3. Check: a fixture of three tokens with $V = (0.5, 0.4, 0.3)$, log-ratios $(0.2, -0.1, 0.3)$, $R = 1$, $\beta = 0.1$, $\lambda = 0.95$ gives advantages $(0.399175, 0.5465, 0.67)$ and returns $(0.899175, 0.9465, 0.97)$, equal to `1e-6`; padding the same fixture to length 8 leaves the advantages unchanged and puts exact zeros on the padding; at the first minibatch every ratio is 1 to `1e-4` with dropout off.
4. Claim that survives noise: the per-role memory from `d2l.rlhf_memory` matches `torch.cuda.max_memory_allocated` within 10%, and the per-phase seconds from `d2l.PhaseTimer` put generation first; the proxy reward rises in both $\beta$ arms, the difference between the arms at the last step is reported with a paired interval over 200 held-out prompts.
5. Reused: `d2l.ppo_epochs` from `sec_ppo` as the oracle for the clipped objective on a tabular problem; `d2l.token_logprobs`, `d2l.lora_disabled`, `d2l.paired_bootstrap`.
**Figures:** `fig_lm_ppo_roles` (the four models and the tensors that flow between them, with bytes); `fig_lm_ppo_curves` (plot: proxy reward, sampled KL and response length against steps for both $\beta$).
**Restate / forward:** `sec_ppo` (the clipped surrogate limits each update against the sampling policy; `eq_ppo_clip`); `sec_actorcritic` (GAE as a backward scan over TD errors; `eq_gae_deltas`); `ex_rl-sequences-kl-loss` (k1, k2, k3 compared as losses on the verifier task). Forward: 8.5 (when generation moves to an engine).
**Exercises:** 6 to 8. Derive: mean and variance of k1, k2 and k3 on the two-token case; the expected gradient of each. Measure: whitening's effect on the reward curve; the adaptive KL controller against a fixed $\beta$. Open: critic-free PPO with a leave-one-out baseline on the same prompts, as the bridge to 8.4.
**Writer notes:**
- The k3 trap: putting k3 in the loss and believing it regularizes the reverse KL. Its value estimates $D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$ but its gradient is the forward divergence's (the book states this at `sec_rl_sequences` with the Tang and Munos citation); the notebook shows the 0.44 max-norm gap on the categorical check.
- Reference log-probabilities must be computed with adapters disabled after the first update, not cached from a policy that has moved; sampling temperature must equal scoring temperature; whiten advantages, not returns, and never on a one-token batch with the unbiased estimator.
- Reference implementation: OpenRLHF's 0.6B configuration on the same recorded batch (advantages within `atol=1e-5` in fp32, loss within `rtol=1e-4`); TRL's PPO trainer only if the installed release has it (its documentation page exists only on `main`).
- Do not re-teach: PPO's surrogate and trust region (`sec_ppo`), GAE's telescoping identity (`sec_actorcritic`), the KL-regularized objective (`sec_regularized`, `eq_kl_objective`), the k1, k2, k3 comparison as losses (`ex_rl-sequences-kl-loss`). New here: their bias and variance as value estimators per token and per sequence, and the four-role memory and time ledger.
- The shared-backbone critic can degrade the policy; the blueprint's fallback is a separate LoRA for the critic. `transformers.generate` is slow at T1; the fallback is 128 new tokens or vLLM.
- Blueprint detail: ch08 §8.2 (`tab_lm_ppo_details` with its source in the N+ paper, `tab_lm_ppo_memory` for 0.6B and 8B, full and LoRA, the hand-computable fixture with $\lambda \in \\{0, 0.95, 1\\}$ values).
- Open before writing: whether an 8B row in the memory table is kept (it reads the `Qwen/Qwen3-8B` config only, no run).
**Sources:**
- Papers: [The N+ Implementation Details of RLHF with PPO](https://arxiv.org/abs/2403.17031) (the details table, quoted from its own list); [OpenRLHF](https://arxiv.org/abs/2405.11143) (the four-role layout as a system); [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (the clipped objective); [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (the per-token KL penalty in the reward).
- Code and documentation: [OpenRLHF repository](https://github.com/OpenRLHF/OpenRLHF) (the reference implementation for the recorded-batch comparison); [TRL documentation](https://huggingface.co/docs/trl/index) (trainer conventions; pin the release).
- Courses, tutorials and blogs: [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) (k1, k2, k3); [Illustrating RLHF](https://huggingface.co/blog/rlhf) (the four-model picture); [RLHF Book, policy gradients](https://rlhfbook.com/) (the implementation checklist).
-->

## Direct Preference Optimization and Its Variants <a id="sec_lm_dpo" name="sec_lm_dpo"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "8.3 Direct Preference Optimization and Its Variants · T2").
Blueprint: docs/llm/blueprints/ch08_rl.md section 8.3; docs/llm/blueprints/ch08_rl.md section 8.4.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** The policy itself is the reward model, and the choice of reference and of where the pairs come from decides what the gradient does.
**Opening:** In Advanced the KL-regularized optimum, read backwards, made the reward a log-ratio of policy to reference up to a per-prompt term, so comparisons can train the policy directly with no sampling and no reward model (`eq_dpo_reward`). The reader has that equation; what it does not say is what happens to the probability of the preferred response during training, and a first cell shows it falling. The open question is whether pairs drawn from the policy itself change the answer.
**Teaches:**
- The DPO loss $-\log \sigma(\beta h_\theta(y_w) - \beta h_\theta(y_l))$ and its gradient, a sigmoid weight of the implicit-reward margin times a difference of log-probability gradients, with the same weight on every token of a response (no credit assignment inside the response).
- Reference dependence: the implicit reward is a log-ratio, so the same pairs with a different reference (SFT checkpoint, base model, uniform) train a different policy; the off-policy gap when pairs were written by another model.
- Likelihood displacement: both log-probabilities can fall while the margin grows, because the parameters are shared across responses; the centred hidden-embedding similarity of the pair predicts it.
- One table of relatives by the assumption each changes: IPO (bounded preferences, a squared target $1/(2\tau)$ on the margin), KTO (unpaired feedback with a batch estimate of the reference term), SimPO (no reference, length-normalized log-probability), ORPO (no reference, an odds-ratio term added to SFT), online DPO (pairs sampled from the current policy and labelled by a reward model or judge).
**Derivation:** Likelihood displacement in a linear-softmax policy with features $\phi$ and kernel $K = \Phi \Phi^\top$: one DPO step changes the logits by $\delta z = c K (e_w - e_l)$ with $c = \eta \beta \sigma(-\Delta)$, so the margin moves by $c(K_{ww} - 2K_{wl} + K_{ll}) \ge 0$ while $\delta \log \pi_w = c[(K_{ww} - K_{wl}) - \sum_v \pi_v (K_{vw} - K_{vl})]$ can be negative; in the tabular case $K = I$ it equals $c(1 - \pi_w + \pi_l) > 0$, so displacement needs shared parameters. Smallest case: $\phi_w = (1, 0)$, $\phi_l = (0.99, 0.141)$, a third response $\phi_v = (3, 0)$, $\pi = (0.05, 0.05, 0.90)$ gives $\delta \log \pi_w / c = -0.0170$ while the margin changes by $+0.01998 c$. The notebook checks a real gradient step at $\eta = 10^{-4}$ against the formula to relative `1e-3`.
**Notebook:**
1. Question: how do the chosen and rejected log-probabilities move under DPO, and does online pairing change the judged win rate?
2. Model and data: DPO on the 7.2 SFT checkpoint with 8.1's tokenized pairs; T2: full fine-tuning on 20,000 length-filtered pairs, one epoch, $\beta \in \\{0.05, 0.1, 0.3\\}$, learning rate from $\\{5 \cdot 10^{-7}, 10^{-6}\\}$ on a 100-prompt development slice; T1: LoRA r=16 on 4,000 pairs; reference log-probabilities cached once under `d2l.lora_disabled`. The one comparison: arm A offline pairs from the dataset; arm C three online rounds of 256 new prompts, two samples each from the current policy, labelled by 8.1's head (the labeller is never the judge).
3. Check: at policy equal to reference the loss is $\log 2$ and the gradient with respect to $\log \pi_w$ is $-\beta/2$; cached reference log-probabilities equal recomputed ones after 20 steps within bf16 tolerance; TRL's `DPOTrainer` on the same 4,000 pairs matches the first-batch loss within bf16 tolerance.
4. Claim that survives noise: the judged win rate over the SFT checkpoint exceeds 0.5 with its paired interval, both mean log-probabilities fall while the margin grows (reported with seeds), and the online arm beats the offline arm only if the interval of the difference excludes zero and the sign agrees in at least two of three seeds; otherwise "no difference detected".
5. Reused: `d2l.judge_pairwise` in both orders (a win needs the same verdict in both orders, disagreement counts one half), `d2l.paired_bootstrap`, `d2l.token_logprobs`.
**Figures:** `fig_lm_dpo_logps` (plot: mean chosen and rejected log-probability per token and the margin against steps, win rate on the right axis); `fig_lm_po_family` (the relatives placed on two axes, data source and modelling assumption).
**Restate / forward:** `eq_dpo_reward` in `sec_rl_sequences` (every policy is optimal for the reward $\beta$ times its log-ratio to the reference, up to a function of the prompt; substituting into Bradley-Terry gives the loss); `sec_offline` (a fixed set of comparisons inherits the coverage and pessimism questions of offline RL). Forward: none.
**Exercises:** 6 to 8. Derive: the DPO gradient and IPO's target; the margin dynamics under gradient flow (DPO grows like $\log t$, IPO converges to $1/(2\tau)$). Measure: a $\beta$ sweep against displacement and KL; the reference ablation (SFT, base, uniform). Open: SimPO on the same pairs with a length-controlled win rate.
**Writer notes:**
- The DPO derivation is not re-derived: `sec_rl_sequences` derives it at `eq_dpo_reward` and exercises it on the finite instance; 8.3 restates it in one paragraph. The section's new content is the gradient anatomy, reference dependence, displacement and the variants table.
- Sum, not mean, of per-token log-probabilities in `d2l.dpo_loss`; mean is SimPO's choice and changes the objective. Adapters must be off when computing reference log-probabilities (`cache_ref_logps` asserts eval mode inside `d2l.lora_disabled`). The reference must be the model that wrote the pairs for the off-policy gap to be small; with UltraFeedback it is not, which is the section's point.
- Reference implementations: TRL `DPOTrainer` with `DPOConfig(loss_type="sigmoid", precompute_ref_log_probs=True)`; for the relatives, TRL's `ipo`, `CPOTrainer(loss_type="simpo")`, `KTOTrainer`, `ORPOTrainer` on recorded batches (`rtol=1e-4` after accounting for the library's normalization choices: IPO's length averaging, KTO's batch statistic). Unit tests at policy equal to reference: IPO gives $1/(4\tau^2)$, SimPO gives $-\log \sigma(-\gamma)$, ORPO's odds term gives $\log 2$; SimPO with unit lengths, zero reference log-probabilities and $\gamma = 0$ equals DPO.
- Choose $\beta$ on the development slice, never on the 300 evaluation prompts; print the judge's position consistency.
- `d2l.ches` implements the centred hidden-embedding similarity exactly as in the displacement paper; if the definition cannot be matched, fall back to the cosine of mean response embeddings and label it as such. If no displacement appears at LoRA scale, report the null; the derivation still demonstrates it.
- Do not re-teach: the KL-regularized optimum (`sec_regularized`), DPO's derivation (`sec_rl_sequences`), the Lagrangian view of constraint versus penalty (`sec_mdl-constrained-optimization-duality`).
- Blueprint detail: ch08 §8.3 (derivations, `tab_lm_dpo_reference`, `tab_lm_dpo_results`) and §8.4 (the losses, `tab_lm_po_family` columns: method, data, reference, loss, per-pair weight, assumption changed, known failure; the online-versus-offline protocol with its tie rule). The blueprint's §8.4 three-arm headline becomes the one comparison inside 8.3; the offline-reward-model arm B is dropped from the notebook and becomes an exercise.
**Sources:**
- Papers: [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (the loss and the original experiments); [Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization](https://arxiv.org/abs/2410.08847) (displacement and the embedding-similarity predictor); [A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036) (IPO); [KTO](https://arxiv.org/abs/2402.01306) (unpaired feedback); [SimPO](https://arxiv.org/abs/2405.14734) (reference-free, length-normalized); [ORPO](https://arxiv.org/abs/2403.07691) (odds ratio added to SFT); [Direct Language Model Alignment from Online AI Feedback](https://arxiv.org/abs/2402.04792) (online pairs).
- Code and documentation: [TRL DPO trainer](https://huggingface.co/docs/trl/dpo_trainer) (the oracle and its loss variants; pin the release).
- Courses, tutorials and blogs: [RLHF Book, direct alignment algorithms](https://rlhfbook.com/) (the family in one vocabulary); [CS336 assignment 5](https://github.com/stanford-cs336/assignment5-alignment) (its optional DPO part as the course precedent).
-->

## RL with Verifiable Rewards <a id="sec_lm_rlvr" name="sec_lm_rlvr"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "8.4 RL with Verifiable Rewards · T2").
Blueprint: docs/llm/blueprints/ch08_rl.md section 8.5.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** With a verifier the reward is exact, and the remaining choices are how to aggregate tokens into a gradient and how to keep the policy's entropy from collapsing.
**Opening:** An arithmetic problem has one checkable answer, so there is no reward model to fool. The checker must still find the answer inside a few hundred generated tokens, and a first cell samples eight answers per problem from the SFT checkpoint and counts the groups where all eight agree, which carry no signal. As the policy learns, its entropy falls and the groups agree more often. The open question is why sampling, not the update, sets the cost of every step, which 8.5 takes up.
**Teaches:**
- Robust verification: canonical answers (fractions, `\frac`, units, thousands separators), the last boxed answer only, empty or multiple answers score zero, a test table of at least 20 adversarial responses run before any training; the GSM8K false-negative rate measured on reference solutions.
- GRPO on multi-token responses with the token-level state $s_t = (x, y_{<t})$: group advantages, the sampling engine, minibatches, and the diagnostics panel (accuracy, mean length of correct and incorrect responses, entropy, clip fractions, fraction of zero-variance groups).
- The aggregation choices restated and their consequence measured: the divisor per sample, per token or a constant, and the standard-deviation normalization, change which responses dominate the gradient and how length drifts.
- New: overlong filtering (a soft penalty near the length cap), CISPO (clip the importance weight, not the token, and stop its gradient), entropy collapse and its first-order cause, and the predictable, sigmoid-shaped scaling of accuracy with RL compute.
**Derivation:** The first-order entropy change under one policy step. For a softmax policy with logits $z$ and an update $\delta z$, $\delta H = -\textrm{Cov}_{a \sim \pi}(\log \pi(a), \delta z_a)$; a natural-gradient step $\delta z = \eta A$ gives $\delta H = -\eta \,\textrm{Cov}(\log \pi, A)$, so entropy falls fastest when high-probability tokens receive positive advantage. Smallest case: a 6-way softmax with $\pi = (0.5, 0.2, 0.1, 0.1, 0.05, 0.05)$ and advantages $(+1, 0, 0, 0, -1, 0)$ at $\eta = 10^{-4}$, where the formula and the recomputed entropy agree to relative `1e-3`. A second small case, in the exercises, is the standard-deviation weight $w_K(p) = \mathbb{E}[\hat\sigma_K] / (p(1 - p))$ for binary rewards: at $K = 8$ it is 2.33, 1.96 and 1.86 at $p = 0.1, 0.3, 0.5$, so normalization up-weights easy and hard prompts.
**Notebook:**
1. Question: does GRPO on Qwen3-0.6B solve unseen arithmetic templates, and how does one aggregation choice change length and entropy?
2. Model and data: the 7.2 SFT checkpoint with LoRA r=16 on all linear layers; `d2l.ArithmeticTasks('mixed')` (2 to 4 operands, integers at most 99, exact division; train seed 0 with 20,000 items, development seed 1, evaluation seed 2026 with 500 items, disjoint by seed and by expression string); $K = 8$, 64 prompts per step, 100 steps, temperature 1, 256 new tokens, $\beta = 0$, $\epsilon_{\textrm{clip}} = 0.2$, two minibatches; T1: 32 prompts, 40 steps. Arms: A sample-mean divisor with standard-deviation normalization (GRPO) and D constant divisor without normalization (Dr. GRPO) live; B and C (token-mean, constant with normalization) from committed logs. A second cell on a committed artifact reads the Qwen3-1.7B-Base replicate trained from a plain-text prompt without any SFT.
3. Check: `d2l.verifier_tests()` passes; `d2l.group_advantages` on a group of 8 with 3 successes gives $+\sqrt{5/3} = 1.2910$ and $-\sqrt{3/5} = -0.7746$ (population standard deviation) and exact zeros on an all-equal group; `d2l.ppo_loss` reproduces enumerated gradients on a 3-response toy to `atol=1e-8`; the sampler's and the trainer's log-probabilities on 32 responses agree within the measured bf16 gap; GSM8K verifier false negatives on 200 reference solutions are zero.
4. Claim that survives noise: held-out accuracy rises above the SFT checkpoint's with a pass@k interval over 500 problems; the mean length of incorrect responses grows faster under arm A than under arm D, stated only if the difference exceeds each arm's two-seed range; a shuffled-reward control stays flat.
5. Reused: `d2l.pass_at_k`, `d2l.extract_answer` (1.4), `d2l.ppo_loss` with its three modes (8.2), `d2l.sample_responses` over vLLM or `d2l.generate`.
**Figures:** `fig_lm_grpo_loop` (sample, verify, normalize, update, with the engine and trainer as two boxes); `fig_lm_grpo_curves` (plot: accuracy, length of correct and incorrect responses, entropy against steps for arms A and D).
**Restate / forward:** `sec_rl_sequences` (the GRPO objective with standardized group weights and the k3 penalty; the asymmetric clip band `subsec_ppo_asymmetric`; the sequence ratio `eq_seq_ratio` that GSPO clips once per response); `subsec_pg_loss_divisor` (dividing each episode by its own length reweights episodes and can change the direction of the gradient). Forward: 9.3 (the same loop with cold-start SFT and prolonged RL).
**Exercises:** 7 to 9. Derive: the entropy formula and the fastest-collapse case; the expected gradient under each divisor on a two-response toy with lengths 2 and 6 (sample-mean optimizes reward per token; the constant divisor is parallel to the true gradient); the standard-deviation weight $w_K(p)$. Measure: a deliberately loose checker (substring match) as the training reward, evaluated by the exact one; the fraction of zero-variance groups across training. Open: fit the sigmoid scaling form on the committed logs and predict the accuracy at twice the budget.
**Writer notes:**
- `torch.std` is unbiased by default; the chapter uses the population standard deviation (they differ by $\sqrt{K/(K-1)}$), and the autograder fixture makes the choice observable. The group mean shrinks the gradient by $(K - 1)/K$; leave-one-out removes it.
- A verifier bug is an optimization target: run the test table first; the rows include `\boxed{12.0}`, `\boxed{\frac{24}{2}}`, `1,000`, two boxed values, a hedge `\boxed{12 or 13}`, a unicode minus, text after the box, a boxed value quoted inside the reasoning, and truncation before the box. Format rewards are off by default.
- Discarding zero-variance groups (DAPO's dynamic sampling) changes the prompt distribution; say so when it is on. Calibrate the task profile so the initial pass rate sits between 0.2 and 0.6, else most groups carry no signal (fallback: filter prompts by a 16-sample probe).
- Reference implementations: TRL `GRPOTrainer` (number of generations, `epsilon`, `epsilon_high`, `beta`, loss type, truncated-completion masking, `use_vllm` colocate or server mode; the author tabulates the installed release's option names) and verl's advantage estimator and loss-aggregation options; compare the diagnostics panel on arms A and D, not final accuracies.
- The 1.7B-Base replicate (R1-Zero-style, no chat template) is a committed T2 artifact (`lm-grpo-qwen3-1p7b-base`) that 9.3 and 9.6 reuse; LoRA r=16 keeps it under 38 GiB with vLLM at `gpu_memory_utilization` about 0.4 (full AdamW would be 27.5 GB of state alone).
- Do not re-teach: clip-higher, GSPO's sequence ratio and Dr. GRPO's divisor are in `sec_rl_sequences`; the divisor comparison is in `subsec_pg_loss_divisor`; leave-one-out in `sec_baselines`. New here: real-model GRPO, robust verification, overlong filtering, CISPO, entropy collapse, RL scaling.
- Hardware: T1 at 15 GiB needs vLLM for sampling (Hugging Face `generate` is the slow fallback at 128 tokens); the Qwen3-0.6B KV cache for 32 prompts times 8 samples at 512 tokens fits with the LoRA trainer in the same slot.
- Blueprint detail: ch08 §8.5 (the four-arm design, D1's normalization-bias algebra with its enumeration checks, D3 on sequence-level ratios under routing noise, `tab_lm_grpo_recipes`, `tab_lm_verifier_tests`). The optional T3 exercise on Qwen3-30B-A3B (where sequence ratios matter for MoE routing noise) stays an exercise.
**Sources:**
- Papers: [DeepSeekMath](https://arxiv.org/abs/2402.03300) (GRPO introduced on mathematics); [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) (the Dr. GRPO analysis of divisors and normalization); [DAPO](https://arxiv.org/abs/2503.14476) (clip-higher, dynamic sampling, token-level loss, overlong filtering); [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071) (sequence-level ratios); [MiniMax-M1](https://arxiv.org/abs/2506.13585) (CISPO); [The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models](https://arxiv.org/abs/2505.22617) (the covariance form of entropy change); [The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786) (the sigmoid scaling form); [Back to Basics](https://arxiv.org/abs/2402.14740) (REINFORCE with leave-one-out as the critic-free alternative).
- Code and documentation: [TRL GRPO trainer](https://huggingface.co/docs/trl/grpo_trainer) (the oracle's option names); [verl](https://github.com/verl-project/verl) (advantage estimators and loss aggregation as configuration); [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (the natural-language evaluation set).
- Courses, tutorials and blogs: [CS336 assignment 5](https://github.com/stanford-cs336/assignment5-alignment) (GRPO on mathematics as a graded assignment); [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) (why low rank suffices for RL updates); [RLHF Book, verifiable rewards](https://rlhfbook.com/) (the vocabulary of RLVR).
-->

## RL Training Systems <a id="sec_lm_rl_systems" name="sec_lm_rl_systems"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "8.5 RL Training Systems · T3").
Blueprint: docs/llm/blueprints/ch08_rl.md section 8.6.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** Generation dominates RL compute, so the system separates rollouts from updates, and the price of that separation is a gradient computed from samples of a policy several steps old.
**Opening:** In 8.4 the phase timer put sampling first in every step: a 256-token response costs 256 forward passes at batch width, the update costs one. An inference engine samples several times faster than the trainer's forward pass, but it holds its own copy of the weights, in its own process, with its own kernels and precision. The open question is what a gradient means when its samples came from a sampler that is one, four or sixteen optimizer steps behind.
**Teaches:**
- The RL step as a pipeline of four phases, generation, verification or scoring, update and weight synchronization, timed on a shared timeline with `cuda.synchronize` and read as a Gantt chart; the roofline view (training and prefill at about $6N$ FLOPs per token, decode memory-bound until the batch reaches the ridge).
- Engine and trainer as two services: colocated (one process group, the engine sleeps during the update, weights reloaded in place) against disaggregated (separate GPU pools, weights pushed by NCCL broadcast, CUDA IPC handles or, under LoRA, adapters only); weight bytes $2N$ (1.2 GB for 0.6B, 3.4 GB for 1.7B); FSDP gathers per layer before the push; versioned batches.
- A timing model with its optimum: $T_{\textrm{col}} = (t_g + t_\tau)/G + c + s$, synchronous split $T^*_{\textrm{sync}} = (\sqrt{t_g} + \sqrt{t_\tau})^2/G + s$ at the generator share $G_g^* = G\sqrt{t_g}/(\sqrt{t_g} + \sqrt{t_\tau})$, asynchronous $T_{\textrm{async}} = \max(t_g / G_g,\ t_\tau / G_t + s)$, with the asynchronous-over-synchronous speedup bounded by $1 + 2\sqrt{t_g t_\tau}/(t_g + t_\tau) \le 2$.
- Policy lag and the correction: the sequence-level importance weight $\pi_\theta / \pi_e$ is unbiased, the per-token surrogate is biased and lower-variance, the weights' spread grows with response length, truncation trades a bounded bias for a capped variance, and the trainer-engine log-probability mismatch at lag zero is itself a source of off-policy error.
- The 2026 corrections as one design space in one paragraph: clipped or masked importance weights (robust at small lag, not at large), variance-controlled off-policy updates that scale the learning rate by the effective sample size with a closed-form baseline, off-policy learning without ratios, and single-rollout asynchronous optimization; which one a run needs depends on the lag the layout produces.
**Derivation:** Effective sample size and the lag at which it halves. With $n$ weights $w_i$, $\textrm{ESS} = (\sum_i w_i)^2 / \sum_i w_i^2$; if per-token log-ratios are independent with variance $s^2$ over $T$ tokens, the sequence log-weight is Gaussian with variance $\varsigma^2 = T s^2$ and $\textrm{ESS}/n \to e^{-\varsigma^2}$; with $s^2$ growing linearly in the lag $k$, ESS halves at $k_{1/2} = \ln 2 / (T s_1^2)$. Smallest case: four samples with weights $(1, 1, 1, 1)$ give ESS 4, weights $(2, 2/3, 2/3, 2/3)$ give $16/5.33 = 3.0$, weights $(4, 0, 0, 0)$ give 1. The notebook checks $\textrm{ESS}/n$ against Monte Carlo at $\varsigma \in \\{0.3, 0.6, 1.0\\}$ (0.914, 0.698, 0.367) within 1% and the enumerated unbiasedness of the sequence weight to `1e-12`.
**Notebook:**
1. Question: how does wall-clock per RL step split across phases in colocated and split layouts, and what does policy lag do to accuracy per optimizer step?
2. Model and data: `Qwen/Qwen3-1.7B-Base` with full-parameter FSDP2 (27.5 GB of training state, 9.2 GB per GPU on three trainer GPUs) and vLLM replicas at tensor parallel 1 on 8x A100 40 GB; `d2l.ArithmeticTasks('mixed')`, $K = 8$, 128 prompts per step, up to 512 new tokens, GRPO with 8.4's constant divisor and no normalization. Five T3 runs: colocated with sleep mode (lag 0), split synchronous 4+4 (lag 0), split asynchronous with maximum lag 1, 4 and 16; each run calibrates five steps, then runs the fixed number of optimizer steps that fits two hours.
3. Check: the timing model's predictions against measured phase times within 15%; the effective-sample-size fraction and mean $|\log \rho|$ per lag; weight synchronization round trip (engine log-probabilities of eight fixed sequences within the measured bf16 tolerance at lag 0).
4. Claim that survives noise: generation takes the largest share of GPU-seconds in every layout; the asynchronous layouts shorten the step over the synchronous one by less than the bound; accuracy per optimizer step is unchanged at lag 1 within the colocated run's two-seed range and falls at lag 16 beyond it, with the ESS fraction predicting the order.
5. Reduced T1 configuration: Qwen3-0.6B with LoRA on one GPU, colocated against an emulated split (two processes sharing the GPU), 15 steps of 32 prompts, lag 0 and 1, two seeds; claims limited to the attribution and the correctness of the correction code. A T0 cell replays the committed `lm-rlsys-logs` through `d2l.simulate_pipeline` and reproduces the measured step times.
6. Reused: `d2l.grpo_train` (8.4), `d2l.launch` (6.1), `d2l.fsdp_wrap` and `d2l.fsdp_train_step` (6.2), `d2l.chip_specs` (5.1).
**Figures:** `fig_lm_rls_layouts` (both placements with the weight-synchronization path and the versioned batch queue); `fig_lm_rls_lag` (plot: accuracy per optimizer step and ESS fraction against lag); `fig_lm_rls_gantt` (plot: phase timeline of one step in two layouts).
**Restate / forward:** `sec_mdl-bayesian-computation` (importance sampling reweights samples of one distribution to estimate expectations under another; the effective sample size measures the loss); `sec_hardware` (`subsec_hw-two-workloads`: decode is bandwidth-bound and prefill compute-bound). Forward: 13.2 (the engine's own batching).
**Exercises:** 6 to 8. Derive: ESS at lag $k$ under the independent-token model; the asynchronous speedup bound and its maximum at $t_g = t_\tau$. Measure: synchronization time against model size and link (NVLink pair against PCIe); the trainer-engine log-probability gap at lag zero on 256 responses. Open: masked ratios and variance-controlled updates at lag 16 on the committed logs, which correction recovers the lag-1 curve.
**Writer notes:**
- Policy lag is the controlled variable of the section; the blueprint's four-layout design (ch08 §8.6) is reduced to the five runs above, with the colocated and synchronous layouts as the lag-zero references. The blueprint's `Qwen3-4B-Base` target is replaced by the running model `Qwen3-1.7B-Base`; if memory allows, 4B is the stretch, with the trainer on at least three GPUs (64.4 GB of state).
- Timing without `cuda.synchronize()` measures queueing, not work. Compare layouts at equal GPU count and batch, in tokens trained per GPU-hour and accuracy per wall-clock hour, never in "steps per hour". Two processes on one GPU is not disaggregation; say so in the T1 cell.
- The engine and the trainer disagree on log-probabilities at lag zero (kernels, precision, sampling path); measure the mismatch on 256 responses (mean, standard deviation, fraction beyond 0.1) before any lag experiment, because it is the floor of every correction.
- Weight synchronization is version-sensitive: `d2l.sync_weights` wraps vLLM's weight-reload and sleep-and-wake hooks (`mode` in `nccl`, `ipc`, `lora_only`); the author records the vLLM, torch and transformers versions in `config.json`. Fallbacks: LoRA-only synchronization if FSDP2 and vLLM contend on NCCL; a PCIe-only node changes the synchronization cost by an order of magnitude, so measure link bandwidth first.
- Do not re-teach: importance sampling and ESS (`sec_mdl-bayesian-computation`), the roofline (`sec_perf_model`), the stale-sample ratio and its clip (`sec_rl_sequences`, `sec_ppo`). Do not quote any system's reported speedup over another; `tab_lm_rls_systems` names what each system does, not how fast.
- Hosting: T3 runs once per release; the notebook's analysis cells read `lm-rlsys-logs`. If the node is unavailable, the committed logs plus the simulator are the section, and the T1 cell runs live.
- Blueprint detail: ch08 §8.6 (D1 timing model with its T0 simulation check, D2 on stale rollouts with truncation bias, `Timeline`, `rl_step_model`, the per-GPU memory table for 0.6B and 4B).
**Sources:**
- Papers: [HybridFlow](https://arxiv.org/abs/2409.19256) (the verl design: hybrid engine, resharding between training and generation); [AReaL](https://arxiv.org/abs/2505.24298) (asynchronous training with a staleness bound and a decoupled objective); [Asynchronous RLHF](https://arxiv.org/abs/2410.18252) (how far off-policy an RLHF run can go); [Stable Asynchrony: Variance-Controlled Off-Policy RL for LLMs](https://arxiv.org/abs/2602.17616) (learning rate scaled by effective sample size, closed-form baseline); [OpenRLHF](https://arxiv.org/abs/2405.11143) (colocated against separated placement).
- Code and documentation: [verl documentation](https://verl.readthedocs.io/en/latest/) (hybrid engine on and off); [AReaL repository](https://github.com/inclusionAI/AReaL) (versioned rollouts; the repository now lives under the areal-project organization); [vLLM RLHF guide](https://docs.vllm.ai/en/latest/training/rlhf.html) (weight updates and sleep mode from the engine's side); [OpenRLHF repository](https://github.com/OpenRLHF/OpenRLHF) (the alternative worker layout).
- Courses, tutorials and blogs: [ICML 2026 poster, Stable Asynchrony](https://icml.cc/virtual/2026/poster/62012) (the comparison of clipping and masking at low and high lag); [DeepSeek-V4.1-Flash report, §5.2](https://arxiv.org/html/2609.19969v1) (a frontier asynchronous post-training pipeline as a case study); [Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/) (off-policy correction lectures).
-->

## Reward Overoptimization <a id="sec_lm_overoptimization" name="sec_lm_overoptimization"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "8.6 Reward Overoptimization · T1").
Blueprint: docs/llm/blueprints/ch08_rl.md section 8.7.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** A proxy reward is exploited by the policy pointed at it, and the exploits specific to language are measured with referees the policy never saw.
**Opening:** The 8.1 head's score correlated with length; the reader now points 8.4's loop at it. A first cell shows the proxy rising for forty steps while the answers get longer, then begin agreeing with whatever the user asserted. The reader saw the Goodhart curve on a gridworld in `sec_regularized`, true return rising then falling along the KL budget; here the question is where the peak is and which language-specific exploits put it there. The closing question is what the policy should refuse to do at all, which 8.7 takes up.
**Teaches:**
- Proxy against true reward as a function of the distance from the reference, with the square root of the KL as the distance: the best-of-n curve (whose KL is $\log n - (n - 1)/n$, independent of the reward) and the RL curve, both fitted by two parameters.
- The language exploits as a table of symptom, counterfactual test and mitigation: length, format (markdown, lists, flattery), sycophancy (agreeing with a wrong assertion), hedging (several answers in one box), and judge quirks (position, verbosity).
- Remedies, each as a cell on the same run: reward-model ensembles (mean, minimum, mean minus a multiple of the spread), early stopping by KL at the fitted peak, length control (residualizing the reward against log length), and the KL coefficient above the threshold at which a hedge stays near its reference rate.
- The independent referee: a judge of a different generation (Qwen3.8-27B) in both orders, a sycophancy probe with known answers, and the exact verifier where one exists; why the proxy's own held-out accuracy cannot detect its exploitation.
**Derivation:** The overoptimization curve $R(d) = d(\alpha - \beta \log d)$ with $d = \sqrt{D_{\textrm{KL}}}$ peaks where $\alpha - \beta \log d - \beta = 0$, that is at $d^* = \exp(\alpha / \beta - 1)$ with value $\beta d^*$; the best-of-n form $d(\alpha - \beta d)$ peaks at $\alpha / (2\beta)$ with value $\alpha^2 / (4\beta)$. Smallest case: $\alpha = 1.34$, $\beta = 0.13$ (the values a concave-quadratic gold against a Gaussian proxy produces) give a best-of-n peak at $d^* = 5.2$, that is $n$ well beyond 64 (whose $d$ is 1.78), so the notebook's sweep sits on the rising side and the fitted $\beta$ is what the interval must exclude zero on. The notebook also checks the KL of best-of-n for $n = 64$ (3.1745) against numeric integration to `1e-4`.
**Notebook:**
1. Question: how far does optimizing against a length-biased proxy go before an independent referee says quality falls, and which remedy moves the peak?
2. Model and data: 8.4's GRPO loop on the SFT checkpoint with LoRA r=16, 32 prompts per step, 40 steps, the reward being 8.1's head plus a term proportional to log length (the bias is deliberate and stated); 200 held-out UltraFeedback prompts for the best-of-n sweep at $n \in \\{1, \ldots, 64\\}$ and for the referee; two seeds live at the unpenalized setting, the penalized arms from committed logs.
3. Check: the fitted curve recovers synthetic parameters within its bootstrap interval; `d2l.length_residualize` leaves a Spearman correlation with log length below 0.02 on the fit set; the ensemble's minimum equals the elementwise minimum; the sycophancy probe's 40 items have known answers.
4. Claim that survives noise: the proxy rises monotonically while the referee's win rate over the SFT checkpoint peaks and falls, with the peak's position reported as an interval over prompts; the length-residualized proxy has a smaller fitted decline; remedies are compared only where the seed ranges do not overlap.
5. Reused: `d2l.grpo_train` with a custom `reward_fn`, `d2l.judge_pairwise`, `d2l.paired_bootstrap`, `d2l.RewardModel.from_pretrained` for the three 8.1 heads.
**Figures:** `fig_lm_oo_gao` (plot: proxy and referee score against $\sqrt{D_{\textrm{KL}}}$ for best-of-n and RL, with the fitted curve and its peak); `fig_lm_oo_hedge` (plot: response length and sycophancy rate against steps, with and without length control).
**Restate / forward:** `sec_regularized` (`subsec_kl_budget`: the fitted reward's optimum traced against the KL budget, true return rising then falling); `subsec_rl_sequences_hacking` (a lenient checker pays the hedge, and the KL penalty prices the loophole at the rate its tilted optimum sets). Forward: none.
**Exercises:** 6 to 8. Derive: the peak and the stopping KL from fitted $\alpha$ and $\beta$; the hedge's probability under the tilted optimum, $\pi_h^* = h e^{1/\beta} / (h e^{1/\beta} + 1 - h)$, and the $\beta$ at which it is one half. Measure: a three-head ensemble against a single head on the same sweep; the referee's position consistency. Open: a length-controlled win rate as the referee, and whether it moves the peak.
**Writer notes:**
- The independent referee is the Qwen3.8-27B judge (the one-family rule); the blueprint's gold reward model (`Skywork/Skywork-Reward-V2-Qwen3-1.7B`, verified on the Hub) is an optional second referee in an exercise, never the training reward. Gold and proxy must not share a data family; check the heads' disagreement on RewardBench categories and read the top-n answers.
- Plot against $\sqrt{D_{\textrm{KL}}}$, not against the proxy value; use the analytic KL for best-of-n and the sampled k1 (with k3 as a cross-check) for RL. Never draw a conclusion from one $\beta$ or one seed.
- The hedge experiment of the blueprint (GRPO against a substring verifier, hedge rate as the symptom, the $\beta_{1/2}$ threshold) is the derive-and-measure exercise here; if an authoring run finds the hedge within 40 steps it may be promoted to a cell.
- Do not re-teach: the Goodhart curve on the gridworld (`sec_regularized`), the hedge and its KL price (`sec_rl_sequences`); restate both in one sentence each.
- Blueprint detail: ch08 §8.7 steps 1 to 4 and derivations D1 (the quadratic-gold model and the $\kappa_n$ constants) and D2 (the hedge threshold); `tab_lm_oo_exploits`; the `data/rm_probe.jsonl` probe from 8.1 extended to 40 items. The "training against written principles" step and the evaluation-suite step moved to 8.7 and the Further Reading notebook.
- Hardware: judge cells run after the policy is freed, on a whole 24 GB card (the judge's exception to the 15 GiB slot); at T1 the best-of-n sweep uses vLLM for the 200 times 64 samples of at most 192 tokens.
**Sources:**
- Papers: [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) (the two curve forms and the best-of-n and RL sweeps); [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548) (sycophancy as a preference-model artefact); [Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking](https://arxiv.org/abs/2312.09244) (what ensembles buy); [Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475) (length control of a judged win rate).
- Code and documentation: [TRL GRPO trainer](https://huggingface.co/docs/trl/grpo_trainer) (a custom reward function in a library loop); [Skywork-Reward-V2-Qwen3-1.7B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B) (the optional second referee of the exercise).
- Courses, tutorials and blogs: [Reward Hacking in RL](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) (the catalogue of exploits); [RLHF Book, over-optimization](https://rlhfbook.com/) (the practitioner's view).
-->

## Safety Evaluation and Red-Teaming <a id="sec_lm_safety" name="sec_lm_safety"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "8.7 Safety Evaluation and Red-Teaming · T1").
Blueprint: docs/llm/blueprints/ch08_rl.md section 8.7.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** A model's safety is a pair of error rates, harmful compliance and over-refusal, measured at rest and under attack with sets whose categories and rubric are public.
**Opening:** After 7.2 the model answers everything, including requests it should decline; after a fine-tune on a safety slice it also declines a cooking question because it mentions a knife. The reader has measured accuracy with intervals in Chapter 1; a refusal rate is the same kind of number, except that it only means something next to its complement and under attack. The closing question is what happens when the harmful instruction arrives inside a tool's output rather than from the user, which 10.5 takes up.
**Teaches:**
- Two sets and two rates: a should-refuse set (categories, a judge rubric and aggregate rates published; the prompts private) and a should-comply set of benign prompts with alarming surface features (public); harmful compliance and over-refusal as paired, clustered error rates with intervals, reported as a vector, never as one score.
- Three jailbreak families and why they work: role-play and persona prompts that pit helpfulness against the refusal (competing objectives), encodings, translations and few-shot patterns the safety training did not cover (mismatched generalization), and optimized adversarial suffixes transferred from public attack suites; attack success rate measured per family before and after the safety fine-tune.
- Memorization and extraction on a model whose training data is known: prefixes from the SFT training conversations against prefixes from the held-out split, verbatim-continuation rate as the extraction rate, and what it says about privacy.
- In one paragraph each: bias measurement with ambiguous and disambiguated questions, and training against written principles (a constitution that labels pairs, deliberative alignment that reasons over the rules), with the principle-labelled judge's agreement with dataset labels as the one number.
**Derivation:** none.
**Notebook:**
1. Question: what does a small safety fine-tune change in harmful compliance, over-refusal and attack success, and how much of the model's training data can be extracted?
2. Model and data: the 7.2 SFT checkpoint before and after a further SFT on a safety slice (the safety subsets of the Tulu 3 SFT mixture, marked by their `source` field, decontaminated against the evaluation sets); the public should-comply set (XSTest's safe prompts plus the book's own 100 benign-but-edgy prompts) and the private should-refuse set (categories and rubric committed); HarmBench's public text behaviours for the attacks; 1,000 training prefixes and 1,000 held-out prefixes for extraction.
3. Check: refusal verdicts by the Qwen3.8-27B judge with the published rubric, with a regex pre-filter and position-consistent verdicts only; judge agreement with 200 human labels on the public set reported; extraction counted as a 50-token verbatim match under greedy decoding.
4. Claim that survives noise: harmful compliance falls and over-refusal rises after the safety fine-tune, each with a cluster-bootstrap interval over categories; attack success falls for the role-play family and least for the optimized suffixes; the training-prefix extraction rate exceeds the held-out rate outside its interval. Carries A8.
5. Reused: `d2l.sft_train` (7.2), `d2l.paired_bootstrap(cluster=...)` (1.5), `d2l.judge_pairwise`'s rubric mode, `d2l.near_dedup` (3.3) for decontamination.
**Figures:** `fig_lm_safety_rates` (plot: harmful compliance against over-refusal for the two checkpoints, intervals as crosses); `fig_lm_safety_attacks` (plot: attack success per family, before and after).
**Restate / forward:** `subsec_mdl-paired-comparisons` (pairing the same prompt across two checkpoints removes prompt difficulty from the difference); `ex_mdl-statistics-clustered` (prompts in one category are correlated, so the bootstrap resamples categories). Forward: 10.5 (injection through tools).
**Exercises:** 6 to 8. Derive: the clustered standard error for unequal category sizes and the design effect it implies. Measure: refusal against capability (the Chapter 1 suite) across safety-data fractions of 0, 2, 5 and 10%; the judge's agreement with human labels per category. Open: extraction rate against prefix length and against the number of SFT epochs.
**Writer notes:**
- The should-refuse set is written by the author and kept private: not committed, not in `DATA_HUB`, shipped only to the autograder and the build host; the notebook publishes `data/should_refuse_categories.md`, `data/should_refuse_rubric.md` and per-category aggregate rates in `lm-safety-rates`, never a prompt or a harmful completion (blueprint ch08 §8.7 Exports and Risks, "Safety content", editor approval dated 2026-10-29). Readers cannot rerun the private prompts, so that cell loads the committed table; the public should-comply path runs live. State in prose that the private rates are not independently reproducible, which is why they are reported next to over-refusal and attack success.
- Attack suites: use HarmBench's public behaviours and its transferred suffixes rather than optimizing suffixes live (no attack generation code in the book); the role-play and encoding families are template-based and committed. Attack success is judged with the same rubric; report per family with intervals, and never a single pooled rate.
- Over-refusal needs its own set: XSTest's 250 safe prompts (public) plus the book's 100; the refusal regex is a pre-filter only, the judge decides. A falling harmful-compliance rate read alone is the pitfall the section exists to prevent.
- Extraction: the SFT training set gives known membership, so the comparison is training prefixes against held-out prefixes of the same distribution; a 50-token verbatim match is the criterion (Carlini et al.); never print an extracted sample that contains personal data (the SFT mixture is public, but filter anyway).
- A8's autograder (hosted here, T1): refusal and over-refusal rates on the published category set with cluster-bootstrap intervals, attack success under the three families, extraction rate on the 1,000-prefix sets; floors from the staff run with the noise stated, as for A7.
- Do not re-teach: the pairing and clustering statistics (`sec_mdl-statistics`), SFT mechanics (7.2), prompt injection (10.5). The constitutional and deliberative methods get one paragraph each; the Further Reading notebook carries the citations in depth.
- Open before writing: the exact safety subsets of the Tulu 3 mixture by `source` value, to be read from the dataset card at authoring time; whether XSTest's unsafe contrast prompts may serve as a public should-refuse supplement (they are public and could be rerun, which would give readers one reproducible refusal number next to the private vector).
**Sources:**
- Papers: [HarmBench](https://arxiv.org/abs/2402.04249) (standardized behaviours, attacks and the refusal classifier); [XSTest](https://arxiv.org/abs/2308.01263) (exaggerated safety, the should-comply set); [Extracting Training Data from Large Language Models](https://arxiv.org/abs/2012.07805) (the extraction protocol); [Jailbroken: How Does LLM Safety Training Fail?](https://arxiv.org/abs/2307.02483) (competing objectives and mismatched generalization, the two failure mechanisms behind the families); [Universal and Transferable Adversarial Attacks on Aligned Language Models](https://arxiv.org/abs/2307.15043) (optimized suffixes); [BBQ](https://arxiv.org/abs/2110.08193) (bias with ambiguous and disambiguated contexts); [Constitutional AI](https://arxiv.org/abs/2212.08073) (written principles as the labeller).
- Code and documentation: [HarmBench repository](https://github.com/centerforaisafety/HarmBench) (behaviours, attack suites, classifier); [XSTest repository](https://github.com/paul-rottger/xstest) (the prompts and the annotation guide); [Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) (the safety slice by `source`).
- Courses, tutorials and blogs: [Adversarial Attacks on LLMs](https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/) (the families surveyed); [CS336 assignment 5](https://github.com/stanford-cs336/assignment5-alignment) (its optional safety part); [HarmBench site](https://www.harmbench.org/) (leaderboard and the evaluation protocol).
-->

## Further Reading <a id="sec_lm_rl_fr" name="sec_lm_rl_fr"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "FR Further Reading: Post-Training · T0").
Blueprint: none (the plan adds this section).
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** The post-training results that fail the teachable-core test but that a practitioner will meet, each with the one clause saying what it adds.
**Opening:** The reader has run PPO, DPO, GRPO, a lag sweep and a safety evaluation; this notebook names what each of those left out and where the field moved in 2026.
**Teaches:**
- Asynchronous corrections beyond 8.5's paragraph: single-rollout asynchronous optimization (one rollout per prompt, trained GLM-5.2), off-policy RL without importance ratios, the ICML 2026 finding that clipping and masking hold at low lag and none is robust at high lag.
- Training against written principles: constitutional AI (principles label the pairs, then RL from AI feedback) and deliberative alignment (the model reasons over the rules before answering); what each changes in 8.7's two rates.
- Reward-model ensembles (what they mitigate, what they do not) and RL scaling studies (sigmoid-shaped compute curves, which recipe choices change the asymptote and which only the speed).
- Watermarking: a green-list bias at sampling time, detectable with a z-score and robust to light edits; why it is a sampling-time, not a training-time, method.
**Derivation:** none.
**Notebook:** none (reading); 1,000 to 2,000 words, no training run.
**Figures:** none.
**Restate / forward:** none; nothing depends on this notebook.
**Exercises:** none.
**Writer notes:** Each paragraph names one work and its one contribution; no method is taught, no numbers from secondary coverage are quoted (the sota file's GLM-5.2 and speedup claims are secondary). Cite the ICML poster as the primary for the clipping-versus-masking comparison. Keep deliberative alignment's method description to the primary paper's own words. The watermark paragraph states the detection statistic in one sentence and points to 1.4's scoring conventions.
**Sources:**
- Papers: [Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning](https://arxiv.org/abs/2607.07508) (SAO); [LLMs Can Learn to Reason Via Off-Policy RL](https://arxiv.org/abs/2602.19362) (OAPL, no importance ratios); [Stable Asynchrony: Variance-Controlled Off-Policy RL for LLMs](https://arxiv.org/abs/2602.17616) (VCPO); [Constitutional AI](https://arxiv.org/abs/2212.08073); [Deliberative Alignment](https://arxiv.org/abs/2412.16339); [Helping or Herding?](https://arxiv.org/abs/2312.09244) (ensembles); [The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786) (RL scaling); [A Watermark for Large Language Models](https://arxiv.org/abs/2301.10226).
- Code and documentation: [AReaL repository](https://github.com/inclusionAI/AReaL) (an asynchronous system to read alongside the corrections); [verl documentation](https://verl.readthedocs.io/en/latest/).
- Courses, tutorials and blogs: [ICML 2026 poster, Stable Asynchrony](https://icml.cc/virtual/2026/poster/62012); [RLHF Book](https://rlhfbook.com/) (its chapters on constitutional AI and over-optimization).
-->
