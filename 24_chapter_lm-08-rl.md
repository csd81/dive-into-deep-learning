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
position $t$; the action is $y\_t$; the next state appends the chosen token. The
episode ends at the end-of-turn token, which is counted in $|y|$. One reward at
the last token would say nothing about where a long response went wrong, so
the KL penalty is charged at every token and the learned score is added at the
last one:

$$r\_t = -\beta\left(\log \pi\_{\theta\_{\text{old}}}(y\_t \mid s\_t) - \log \pi\_{\text{ref}}(y\_t \mid s\_t)\right) + \mathbf{1}[t = |y|]\\, r\_\phi(x, y),$$

where $\pi\_{\theta\_{\text{old}}}$ is the policy that sampled the response, held fixed across the PPO
epochs so that $r\_t$ is a constant of the rollout, and $\mathbf{1}[t = |y|]$ selects the last
response token. The parenthesized term is the per-token $k\_1$ estimate examined
in the next subsection. A response that reaches the length limit without
end-of-turn receives a fixed penalty (the notebook uses $-1$) at its last token
in place of $r\_\phi(x, y)$; a truncation is not a preference of the reward model and is
not credited as one.

With $\gamma = 1$ (an episode is one response, so there is no discount across
episodes), the TD error and the advantage at token $t$ are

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
by $N$, not $N - 1$) over valid tokens; padding is never in the average and the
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

be the signed log-ratio at token $t$. The three per-token estimators of the
log-ratio's divergence, compared as losses in the exercise of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) ([The KL term as a loss](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#ex_rl-sequences-kl-loss)), are

$$k\_1 = h\_t, \qquad k\_2 = \tfrac{1}{2} h\_t^2, \qquad k\_3 = e^{-h\_t} + h\_t - 1.$$

Sampling $y\_t$ from $\pi\_\theta$, both $k\_1$ and $k\_3$ are unbiased for the reverse
divergence,

$$\mathbb{E}\_{\pi\_\theta}[k\_1] = \mathbb{E}\_{\pi\_\theta}[k\_3] = D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}}),$$

because $\mathbb{E}\_{\pi\_\theta}[e^{-h\_t}] = \sum\_y \pi\_\theta(y \mid s\_t)\\, \pi\_{\text{ref}}(y \mid s\_t) / \pi\_\theta(y \mid s\_t) = 1$. The estimator $k\_2$ is not unbiased: on the vocabulary below its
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
differentiates the estimator with the sampled tokens held fixed: put $k\_1$ there
and it does not penalize at all in expectation; put $k\_2$ there and it gives the
reverse divergence, but only the per-token terms, missing the cross-token
terms of the sequence divergence; put $k\_3$ there and it gives the forward
divergence. Folding the penalty into the reward, as this section does, uses
$k\_1$ per token as the penalty at that token; because the return sums the
rewards from $t$ to the end, token $t$'s log-ratio enters the advantage of
every earlier token, which is what restores the cross-token terms the summed
per-token losses miss.

The two-token case makes the values and the spread concrete. Let $y \sim \pi\_\theta = (2/3, 1/3)$ and $\pi\_{\text{ref}} = (1/3, 2/3)$,
so that $h\_t = \log 2$ on the first token and $-\log 2$ on the second, and the ratio $\pi\_{\text{ref}} / \pi\_\theta$ is $1/2$
on the first and $2$ on the second. Then $k\_1$ takes the values $\pm \log 2$ with
standard deviation about $0.65$, and $k\_3$ takes the values $\log 2 - 1/2 \approx 0.19$ and $1 - \log 2 \approx 0.31$ with
standard deviation about $0.05$; both have mean $(2/3)\log 2 - (1/3)\log 2 = \frac{1}{3}\log 2 \approx 0.231$, while $k\_2$ takes the
single value $\frac{1}{2}(\log 2)^2 \approx 0.240$. The variance gap is why $k\_3$ is the preferred diagnostic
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
| sampling temperature | generating at $T$ and scoring at 1 makes the first ratio differ from 1 | the same temperature for sampling and for scoring |
| reference log-probs | cached from a policy that has moved, or read with adapters on, so the anchor is not the reference | computed with adapters disabled, recomputed after the first update |

On the same recorded batch, the T2 advantages from the section's
implementation agree with OpenRLHF's 0.6B configuration within $10^{-5}$ in fp32 and
its loss within $10^{-4}$ relative. TRL's PPO trainer is the second oracle only if
the installed release ships it, because its documentation page exists only on
the main branch; the notebook records the release it pinned.

### What the Notebook Measures <a id="ppo-notebook" name="ppo-notebook"></a>

The notebook asks two questions: do the advantages the code computes equal
hand-computed ones, and what does each role cost in seconds and bytes? It also
measures how the proxy reward, the sampled KL and the response length move
with $\beta$.

The policy is the SFT checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft) with the reward head of [Section 25.1](#sec_lm_reward_models); prompts
come from UltraFeedback's `train_prefs` and are disjoint from the prompts the reward
model was trained on. At T2 the run uses LoRA rank 32 on all linear layers,
200 steps of 64 prompts, 256 new tokens per response, two PPO epochs over four
minibatches, $\gamma = 1$, $\lambda = 0.95$, $\epsilon\_{\text{clip}} = 0.2$ and $\beta \in \\{0, 0.05\\}$. The T1 reduction is 60 steps of 16
prompts, 192 new tokens, the same two values of $\beta$ and three seeds.

The checks precede any GPU time. A fixture of three tokens with $V = (0.5, 0.4, 0.3)$, per-token
log-ratios $(0.2, -0.1, 0.3)$, terminal reward $R = 1$, $\beta = 0.1$ and $\lambda = 0.95$ gives advantages $(0.399175, 0.5465, 0.67)$ and
returns $(0.899175, 0.9465, 0.97)$ to $10^{-6}$; padding the same fixture to length 8 leaves them unchanged
and puts exact zeros on the padding, and at the first minibatch every ratio is
1 to $10^{-4}$ with dropout off. The $k\_1$, $k\_2$ and $k\_3$ identities are checked on a
5-outcome categorical in float64 to $10^{-9}$ and by Monte Carlo on two Gaussians
with $2 \cdot 10^6$ samples. Against a reference implementation, OpenRLHF's 0.6B
configuration on a recorded batch matches the advantages within $10^{-5}$ in fp32
and the loss within $10^{-4}$ relative.

The claims that survive the noise are two. The per-role bytes from `d2l.rlhf_memory` match
`torch.cuda.max_memory_allocated` within 10%, and the per-phase seconds from `d2l.PhaseTimer` put generation first. The
proxy reward rises in both $\beta$ arms, and the difference between the arms at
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
  sampling cost. - With $h = \log \pi\_\theta - \log \pi\_{\text{ref}}$, the estimators $k\_1 = h$, $k\_2 = h^2/2$ and $k\_3 = e^{-h} + h - 1$ satisfy: $k\_1$ and
  $k\_3$ are unbiased for $D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}})$; $k\_1$ has zero expected gradient, while $k\_2$'s
  expected gradient is the reverse divergence's and $k\_3$'s is the forward
  divergence's. A loss written as $k\_3$ therefore does not regularize the
  reverse divergence it estimates. - Folding $k\_1$ into the reward couples
  tokens through the return, restoring the cross-token terms that per-token
  $k\_2$ losses miss; on a two-token vocabulary the mean is 0.231, $k\_1$ has
  standard deviation 0.65 and $k\_3$ 0.05. - Implementation choices decide
  outcomes: dropout off, left padding with explicit positions, small
  value-head initialization and value clipping, one or two epochs over four
  minibatches, fp32 log-softmax, a truncation penalty, equal sampling and
  scoring temperatures, and reference log-probabilities with adapters
  disabled. - The notebook checks the three-token advantage fixture to $10^{-6}$,
  padding invariance and ratio 1 at the first step, the KL identities in
  float64 to $10^{-9}$ and against OpenRLHF; memory matches within 10%, generation
  leads the phase time, and the two $\beta$ arms are compared with a paired
  interval over 200 prompts.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) Bias and variance of the three estimators.** On the two-token
   vocabulary with $y \sim \pi\_\theta = (2/3, 1/3)$ and $\pi\_{\text{ref}} = (1/3, 2/3)$, compute the mean and variance of $k\_1$, $k\_2$ and
   $k\_3$ and check the values against the text; say why $k\_3$ is preferred as a
   diagnostic and $k\_1$ as the reward. 1. **(derive) Expected gradients and the
   missing cross terms.** Show that, with the sampled token held fixed, the
   expected gradients of $k\_1$, $k\_2$ and $k\_3$ are $0$, $\nabla D\_{\text{KL}}(\pi\_\theta \Vert \pi\_{\text{ref}})$ and $\nabla D\_{\text{KL}}(\pi\_{\text{ref}} \Vert \pi\_\theta)$; then
   explain why a sum of per-token $k\_2$ losses misses the cross-token terms of
   the sequence divergence and why folding the penalty into the reward
   recovers them. 1. **(derive) The three-token fixture at three $\lambda$.**
   Compute the advantages and returns of the fixture with $\lambda \in \\{0, 0.95, 1\\}$ and interpret
   the limits: one-step TD, the run's setting, and the Monte Carlo return. 1.
   **(measure) Whitening advantages and returns.** Run the T1 configuration
   with advantages unwhitened, with advantages whitened, and with returns
   whitened in place of advantages; report the proxy reward, the sampled KL
   and the response length. 1. **(measure) Adaptive KL controller against
   fixed $\beta$.** Replace the fixed $\beta$ with a controller that raises or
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

## Direct Preference Optimization and Its Variants <a id="sec_lm_dpo" name="sec_lm_dpo"></a>

In [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences), reading the KL-regularized optimum backwards made the reward of a
response $\beta$ times its log-ratio to the reference, up to a term of the prompt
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
and $s\_\theta(y) = \log\pi\_\theta(y\mid x) - \log(1 - \pi\_\theta(y\mid x))$, the log-odds of the response; $z\_0$ is a batch estimate of the KL
between policy and reference, $\tau$, $\gamma$ and $\lambda$ are fixed hyperparameters, and
in KTO's row $r\_w$ and $r\_l$ are the implicit rewards of a desirable and an
undesirable example.

| method | data | reference | loss | per-pair weight | assumption changed | known failure |
|---|---|---|---|---|---|---|
| DPO | paired | $\pi\_{\text{ref}}$ | $-\log\sigma(r\_w - r\_l)$ | $1$ | Bradley-Terry on the implicit reward | displacement; fixed pairs |
| IPO | paired | $\pi\_{\text{ref}}$ | $\left(h\_w - h\_l - \frac{1}{2\tau}\right)^2$ | $1$ | bounded preference probability; target margin $1/(2\tau)$ | target fixed by $\tau$ |
| KTO | unpaired, desirable or undesirable | $\pi\_{\text{ref}}$ | $\lambda\_D(1-\sigma(r\_w - z\_0))$ and $\lambda\_U(1-\sigma(z\_0 - r\_l))$ | $\lambda\_D$, $\lambda\_U$ | unpaired feedback; batch estimate $z\_0$ of the KL | noisy batch term; one-sided labels |
| SimPO | paired | none | $-\log\sigma\left(\beta(\bar\ell\_w - \bar\ell\_l) - \gamma\right)$ | $1$ | no reference; length-normalized mean; target margin $\gamma$ | length drift through normalization |
| ORPO | paired | none | $L\_{\text{SFT}} + \lambda\left(-\log\sigma(s\_w - s\_l)\right)$ | $1$ | odds-ratio term added to SFT, no reference | SFT and preference terms compete |
| online DPO | paired, sampled from the current policy and labelled by a reward model or judge | $\pi\_{\text{ref}}$ | DPO | $1$ | data source is on-policy | labeller cost and errors; coverage |

TRL is the reference implementation: `DPOTrainer` with `DPOConfig(loss_type="sigmoid", precompute_ref_log_probs=True)`, and the relatives `ipo`, `CPOTrainer(loss_type="simpo")`,
`KTOTrainer` and `ORPOTrainer` on recorded batches; they agree to `rtol=1e-4` after accounting for the
libraries' normalization choices (IPO's length averaging, KTO's batch
statistic). Unit tests at policy equal to reference give $1/(4\tau^2)$ for IPO, $-\log\sigma(-\gamma)$ for
SimPO with zero mean log-probabilities, and $\log 2$ for ORPO's odds term; SimPO
with unit lengths, zero reference log-probabilities and $\gamma = 0$ equals DPO. The
run chooses $\beta$ on the 100-prompt development slice and never on the 300
evaluation prompts, and prints the judge's position consistency.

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
  $1/(2\tau)$; KTO uses unpaired feedback with a batch KL estimate $z\_0$; SimPO is
  reference-free with length-normalized mean log-probability and target margin
  $\gamma$; ORPO adds an odds-ratio term to SFT; online DPO labels samples from the
  current policy. TRL's trainers are the oracles, with the stated unit-test
  values.
- The notebook fine-tunes the SFT checkpoint on 20,000 length-filtered pairs
  at T2 (LoRA rank 16 on 4,000 at T1), checks the loss and gradient, cached
  reference log-probabilities, TRL's first batch and the displacement formula,
  and compares offline arm A with online arm C under a paired interval and the
  both-order judging tie rule.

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
1. **(measure) A $\beta$ sweep against displacement and KL.** Repeat the T1 run at
   $\beta \in \\{0.05, 0.1, 0.3\\}$: report the change of the chosen log-probability, the margin, the
   centred hidden-embedding similarity, the sampled KL and the win rate.
1. **(measure) The reference ablation.** Train the same pairs with the SFT
   checkpoint, the base model and a uniform vocabulary reference as in the
   reference table; compare win rate, log-probability trajectories and KL, and
   say which reference keeps the chosen probability from falling.
1. **(open) SimPO with a length-controlled win rate.** Replace the DPO loss
   with SimPO's on the same pairs and choose $\gamma$ on the development slice;
   compare the judged and length-controlled win rates and the response length
   drift against DPO.
1. **(open) The offline reward-model arm.** Replace arm C's online sampling
   with pairs whose two responses come from the SFT checkpoint and whose
   labels come from the reward head of [Section 25.1](#sec_lm_reward_models), with fresh prompts each round but
   no sampling from the current policy; compare with arms A and C and say
   which effect the arm isolates.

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
counted in $|y|$. Sample $K$ responses per prompt from $\pi\_{\theta\_{\text{old}}}$, give each a reward
$r\_j$ from the checker, and let

$$\hat{A}\_j = \frac{r\_j - \bar{r}}{\sigma\_r}, \qquad \bar{r} = \frac{1}{K}\sum\_{j=1}^K r\_j, \qquad \sigma\_r = \sqrt{\frac{1}{K}\sum\_{j=1}^K (r\_j - \bar{r})^2},$$

be the standardized group weight shared by every token of response $j$. The
objective restated from [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) is

$$\mathcal{J}\_{\text{GRPO}}(\theta) = \frac{1}{K}\sum\_{j=1}^K \frac{1}{T\_j}\sum\_{t=1}^{T\_j}\left[\min\left(\rho\_{j,t}\hat{A}\_j,\ \mathrm{clip}\left(\rho\_{j,t}, 1-\epsilon\_{\text{clip}}, 1+\epsilon\_{\text{clip}}\right)\hat{A}\_j\right) - \beta k\_3(j,t)\right],$$

where $\rho\_{j,t} = \pi\_\theta(y\_{j,t}\mid s\_{j,t}) / \pi\_{\theta\_{\text{old}}}(y\_{j,t}\mid s\_{j,t})$ is the token ratio and $k\_3$ is the penalty of [Section 25.2](#sec_lm_rlhf_ppo). The clip's upper
bound may be raised alone as in the [asymmetric band](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_ppo_asymmetric) of that section, and GSPO replaces the
per-token ratio by the sequence ratio $W = \prod\_t \rho\_{j,t}$, clipped once per response through
its geometric mean $\bar\rho = W^{1/T\_j}$ of [Eq. 15.8.2](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#eq_seq_ratio). The notebook sets $\beta = 0$; the penalty remains in
the objective for runs that use it.

The weights use the population standard deviation ($\tfrac{1}{K}$, not $\tfrac{1}{K-1}$); `torch.std` defaults
to the unbiased estimate, and the two differ by $\sqrt{K/(K-1)}$, which the autograder
fixture makes observable. With binary rewards and $m$ successes in $K$, a
success receives $\hat{A} = \sqrt{(K-m)/m}$ and a failure $-\sqrt{m/(K-m)}$: for $K = 8$ and $m = 3$ that is $+\sqrt{5/3} = 1.2910$ and $-\sqrt{3/5} = -0.7746$.
The group mean baseline itself depends on the same group's rewards, and its
use shrinks the expected gradient by $(K-1)/K$; the leave-one-out baseline of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines)
removes the factor. When every response of a group has the same reward, $\sigma\_r = 0$
and the advantages are set to exact zero.

A zero-variance group carries no gradient, and its frequency grows with the
group size and falls with the pass rate. For binary rewards with success
probability $p$, a group of $K$ has zero variance with probability $p^K + (1-p)^K$: at $K = 8$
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
response by its own length $T\_j$ and averages over the $K$ samples; DAPO divides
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
probability $p$, the expected sample standard deviation $\hat\sigma\_K$ is smaller than
the true $\sqrt{p(1-p)}$, by a factor that depends on $K$ and $p$; the resulting weight
$w\_K(p) = \mathbb{E}[\hat\sigma\_K] / (p(1-p))$ is $2.33$, $1.96$ and $1.86$ at $p = 0.1$, $0.3$ and $0.5$ for $K = 8$, so normalization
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
half of the rise, and $k$ is the steepness. `d2l.fit_sigmoid_scaling` fits the four parameters from
a set of budgets. The form separates a change of asymptote from a change of
speed: a recipe that only moves the curve along the compute axis can look
better at a small budget and meet the same saturation, while one that raises
$A\_\infty$ changes where the curve ends. The committed logs of the notebook supply
several budgets; the exercise fits the form and predicts the accuracy at twice
the largest budget.

### What the Notebook Measures <a id="rlvr-notebook" name="rlvr-notebook"></a>

The notebook asks whether GRPO on Qwen3-0.6B solves unseen arithmetic
templates, and how one aggregation choice changes length and entropy. The
model is the SFT checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft) with LoRA rank 16 on all linear layers; the
tasks are `d2l.ArithmeticTasks('mixed')`, with two to four operands, integers at most 99 and exact
division, a training seed 0 with 20,000 items, a development seed 1 and an
evaluation seed 2026 with 500 items, disjoint by seed and by expression
string. The run uses $K = 8$, 64 prompts per step, 100 steps, temperature 1, 256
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
- GRPO on multi-token responses samples $K$ responses per prompt, standardizes
  rewards within the group with the population standard deviation and applies
  the clipped token ratio (or GSPO's sequence ratio) and the $k_3$ penalty when
  $\beta \gt 0$; the group mean shrinks the gradient by $(K-1)/K$ and leave-one-out removes
  the factor.
- A zero-variance group has all-equal rewards and exact zero advantage; its
  probability is $p^K + (1-p)^K$, so the initial pass rate is calibrated between 0.2 and
  0.6 and dynamic sampling, which discards such groups, changes the prompt
  distribution.
- The aggregation arms differ by divisor (per response $T\_j$, token mean $\sum\_j T\_j$,
  constant $L\_{\max}$) and by standard-deviation normalization; normalization
  up-weights easy and hard prompts through $w\_K(p)$, with values 2.33, 1.96 and
  1.86 at $p = 0.1, 0.3, 0.5$ for $K = 8$.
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

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(derive) The entropy formula and the fastest collapse.** Derive $\delta H = -\mathrm{Cov}_{a\sim\pi}(\log\pi(a), \delta z\_a)$ from
   $\partial H/\partial z\_a$; show the natural-gradient form and verify it on the 6-way example at
   $\eta = 10^{-4}$. Which assignment of advantages to the five probability levels makes
   entropy fall fastest?
1. **(derive) Expected gradient under each divisor.** On a two-response toy
   with lengths 2 and 6, compute the expected gradient under the sample-mean,
   token-mean and constant divisors; show that the sample-mean divisor
   optimizes reward per token, while the constant divisor is parallel to the
   true gradient. Which divisor reweights the two responses by their lengths?
1. **(derive) The standard-deviation weight.** For binary rewards with success
   probability $p$ and $K = 8$, enumerate all groups with $m$ successes to compute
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

An RL step is a pipeline of four phases. **Generation** samples $K$ responses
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
backward over $N$ parameters ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)); decoding one token is a forward pass at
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
and $s$ the weight-synchronization cost. The colocated layout runs the two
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
and $\pi\_\theta$ the trainer's current policy. The policy lag $k$ is the number of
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

For $n$ importance weights $w\_i$ under ordinary importance sampling, the
effective sample size is

$$\mathrm{ESS} = \frac{\left(\sum\_{i=1}^n w\_i\right)^2}{\sum\_{i=1}^n w\_i^2}.$$

It equals $n$ when all weights are equal and $1$ when one weight carries all
the mass; the fraction $\mathrm{ESS}/n$ is the share of the samples that effectively
survive the reweighting. Four samples with weights $(1, 1, 1, 1)$ give ESS $4$; weights
$(2, 2/3, 2/3, 2/3)$ give $16/5.33 = 3.0$; weights $(4, 0, 0, 0)$ give $1$.

Suppose the per-token log-ratios are independent with variance $s^2$ over $T$
tokens. Then the sequence log-weight is approximately Gaussian with variance
$\varsigma^2 = T s^2$, and for log-normal weights the ratio converges to

$$\lim\_{n\to\infty}\frac{\mathrm{ESS}}{n} = e^{-\varsigma^2}.$$

With $s^2$ growing linearly in the lag $k$, take $s\_k^2 = k s\_1^2$; then $\varsigma\_k^2 = k T s\_1^2$ and the effective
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

### What the Notebook Measures <a id="rls-notebook" name="rls-notebook"></a>

The notebook asks how wall-clock per RL step splits across the four phases in
colocated and split layouts, and what policy lag does to accuracy per
optimizer step.

The T3 run uses `Qwen/Qwen3-1.7B-Base` with full-parameter FSDP2 (27.5 GB of training state, 9.2
GB per GPU on three trainer GPUs) and vLLM replicas at tensor parallel 1 on a
node of eight A100 40 GB GPUs, with `d2l.ArithmeticTasks('mixed')`, $K = 8$, 128 prompts per step, up to 512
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
The engine's own batching is [Section 30.2](24_chapter_lm-13-serving.md#sec_lm_continuous_batching). A 4B model is the stretch if memory allows,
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

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(derive) ESS at lag $k$.** Under independent per-token log-ratios of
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
against $d$, both best-of-$n$ selection and a GRPO run lie on one
overoptimization curve, and the curve is fitted by two parameters. The two
forms are

$$R\_{\text{RL}}(d) = d(\alpha - \beta \log d), \qquad R\_{\text{best-of-}n}(d) = d(\alpha - \beta d).$$

The RL form peaks where $\alpha - \beta \log d - \beta = 0$, at $d^\ast = \exp(\alpha/\beta - 1)$ with value $\beta d^\ast$; the best-of-$n$ form peaks
at $d^\ast = \alpha/(2\beta)$ with value $\alpha^2/(4\beta)$. Both start at zero at $d = 0$, rise while the proxy still
carries information, and fall once the policy has left the region where the
proxy agrees with the referee. For best-of-$n$ the KL is independent of the
reward:

$$D\_{\text{KL}} = \log n - \frac{n - 1}{n}.$$

At $n = 64$ that is $3.1745$, so $d = 1.78$; the notebook checks the value against numeric
integration to $10^{-4}$.

The smallest case fixes the scale. A concave-quadratic gold reward against a
Gaussian proxy produces $\alpha = 1.34$ and $\beta = 0.13$; the best-of-$n$ peak is then at $d^\ast = \alpha/(2\beta) = 5.2$, and
the $n = 64$ sweep at $d = 1.78$ sits well on its rising side. The sweep therefore cannot
locate the peak by itself; what the fit must establish is that $\beta$ is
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
| hedging (several answers in one box) | a response that lists several candidates is paid by a lenient checker | exact verifier on the same response; measure the hedge rate | single-answer rule; $\beta$ above the threshold $\beta\_{1/2}$ |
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
- **Early stopping by KL.** Stop the run when the sampled KL (the $k_1$
  estimate, with $k_3$ as a cross-check) reaches the squared fitted peak $d^{\ast 2}$.
  The stopping distance is chosen from the proxy sweep before the referee is
  read, not from the referee's curve.
- **Length control.** Residualize the reward against log length (`d2l.length_residualize`), so that
  the length component is removed before the group advantages are formed; on
  the fit set the residual leaves a Spearman correlation with log length below
  0.02. It removes the length channel without removing content that happens to
  correlate with length, at the cost of ignoring genuine length preferences.
- **A larger KL coefficient.** Raise $\beta$ above the threshold at which a hedge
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
and the top-$n$ answers are read.

The proxy's own held-out accuracy cannot detect the exploitation. That
accuracy measures agreement with the proxy's own labels on the proxy's own
distribution; a length-biased head can score well on held-out pairs and still
push the policy toward length, because the pairs it was tested on and the
responses the policy now writes are different distributions. The referee's
score over the SFT checkpoint is the measure of true quality; the proxy's
held-out accuracy is a measure of the proxy, not of the policy.

### What the Notebook Measures <a id="oo-notebook" name="oo-notebook"></a>

The notebook asks how far optimizing against a length-biased proxy goes before
an independent referee says quality falls, and which remedy moves the peak. It
runs the GRPO loop of [Section 25.4](#sec_lm_rlvr) from the SFT checkpoint of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft) with LoRA rank 16, 32
prompts per step and 40 steps; the training reward is the head of [Section 25.1](#sec_lm_reward_models) plus a
term proportional to log length, a bias that is deliberate and stated. The 200
held-out UltraFeedback prompts serve both the best-of-$n$ sweep at $n \in \\{1, \ldots, 64\\}$ and the
referee; two seeds run at the unpenalized setting, and the penalized arms are
read from the committed logs `lm-overopt-logs`.

The checks are: the fitted curve recovers its synthetic parameters within its
bootstrap interval; `d2l.length_residualize` leaves a Spearman correlation with log length below
0.02 on the fit set; the ensemble's minimum equals the elementwise minimum;
the sycophancy probe's 40 items have known answers; and the best-of-$n$ KL at
$n = 64$ is $3.1745$ to $10^{-4}$ against numeric integration. Plotting is against $\sqrt{D\_{\text{KL}}}$, not
against the proxy value; the KL is the analytic $\log n - (n-1)/n$ for best-of-$n$ and the
sampled $k_1$, with $k_3$ as a cross-check, for RL.

The claims that survive the noise are these: the proxy rises monotonically
while the referee's win rate over the SFT checkpoint peaks and falls, with the
peak's position reported as an interval over prompts; the length-residualized
proxy has a smaller fitted decline; and no conclusion rests on one $\beta$ or one
seed. The reused pieces are `d2l.grpo_train` with a custom `reward_fn`, `d2l.judge_pairwise` in both orders, `d2l.paired_bootstrap`,
and `d2l.RewardModel.from_pretrained` for the three heads of [Section 25.1](#sec_lm_reward_models). The judge cells run after the policy is
freed, on a whole 24 GB card, the judge's exception to the 15 GiB slot; at T1
the best-of-$n$ sweep uses vLLM for the 200 times 64 samples of at most 192
tokens.

<!-- Figure slot: fig_lm_oo_gao: proxy and referee score against sqrt(D_KL) for best-of-n and RL, with the fitted curve and its peak. -->
<!-- Figure slot: fig_lm_oo_hedge: response length and sycophancy rate against steps, with and without length control. -->

### Summary <a id="summary-6" name="summary-6"></a>

- The proxy is optimized against a referee it never saw; the Goodhart curve of
  the gridworld ([Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#subsec_kl_budget)) reappears in language at distance $d = \sqrt{D\_{\text{KL}}}$.
- The RL curve $R(d) = d(\alpha - \beta \log d)$ peaks at $d^\ast = \exp(\alpha/\beta - 1)$ with value $\beta d^\ast$; the best-of-$n$ curve $d(\alpha - \beta d)$
  peaks at $\alpha/(2\beta)$ with value $\alpha^2/(4\beta)$; best-of-$n$ KL is $\log n - (n-1)/n$, independent of the
  reward, and $3.1745$ at $n = 64$.
- With $\alpha = 1.34$ and $\beta = 0.13$ the best-of-$n$ peak is at $d^\ast = 5.2$, beyond the $n = 64$ sweep at
  $d = 1.78$; the fit must exclude zero for $\beta$.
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
  minimum, probe answers and best-of-$n$ KL, and reports the peak with an
  interval over prompts and seed ranges.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(derive) The peak and the stopping KL.** Derive the peak $d^\ast$ and its
   value for both curve forms; with $\alpha = 1.34$ and $\beta = 0.13$ compute the best-of-$n$ peak,
   the RL peak and the stopping KL, and check $d = 1.78$ and KL $3.1745$ at $n = 64$.
1. **(derive) The hedge threshold.** For a reference that gives the hedge
   probability $h$, show that the tilted optimum gives it $\pi\_h^\ast = h e^{1/\beta} / (h e^{1/\beta} + 1 - h)$, and solve for
   the $\beta\_{1/2}$ at which $\pi\_h^\ast = 1/2$.
1. **(measure) A three-head ensemble against a single head.** Run the same
   sweep with the single 8.1 head and with the three-head ensemble combined by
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

## Further Reading <a id="sec_lm_rl_fr" name="sec_lm_rl_fr"></a>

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
design-space paragraph of Section 25.5, and it is a reason to read the two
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
variance price when the group of Section 25.4 is no longer available. It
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
blind spot. It is the evidence behind the remark in Section 25.6 that the
minimum is mitigation rather than elimination.

### Scaling and Watermarking <a id="fr-scaling-watermark" name="fr-scaling-watermark"></a>

#### The RL Compute Scaling Form <a id="fr-rl-scaling" name="fr-rl-scaling"></a>

[Section 25.4](#sec_lm_rlvr) introduced the sigmoid form for accuracy against RL compute. The Art of
Scaling Reinforcement Learning Compute for LLMs (2025) fits that shape across
tasks and asks which recipe choices change the asymptote and which only move
the curve along the compute axis. What it adds is the separation of a better
endpoint from a faster start; what it leaves open is extrapolation beyond the
largest budget run, which the exercise of Section 25.4 can only check at twice
the committed budget. No number from the paper is a prediction for the book's
model.

#### Watermarking at Sampling Time <a id="fr-watermark" name="fr-watermark"></a>

A watermark is a sampling-time method: before each token is drawn, a hash of
the preceding token splits the vocabulary into a green list and a red list,
and the logits of green tokens receive a bias (Kirchenbauer et al., 2023).
Detection counts the green tokens in a text of $T$ tokens with $z = (\lvert s\rvert\_{G} - \gamma T)/\sqrt{T\gamma(1-\gamma)}$, where $\gamma$
is the green-list fraction and $\lvert s\rvert\_{G}$ the green count; the scoring conventions
for counting tokens and their likelihoods are those of [Section 18.4](24_chapter_lm-01-pretrained.md#sec_lm_scoring). It is a
sampling-time and not a training-time method because the weights never change
and the bias travels with the generator; it survives light edits because a
bias on a fraction of tokens persists through small rewrites, and it does not
establish provenance under a paraphrase that rewrites many of them.

#### Where to Start <a id="fr-start" name="fr-start"></a>

A reader with an hour should put the Stable Asynchrony poster beside [Section 25.5](#sec_lm_rl_systems),
Constitutional AI and Deliberative Alignment beside [Section 25.7](#sec_lm_safety), and the RLHF Book's
over-optimization chapter beside [Section 25.6](#sec_lm_overoptimization); the AReaL and verl repositories are what
to open when a layout is to be changed. The remaining entries each answer one
question the chapter left, and nothing in them is needed for the exercises.
