# Efficient Inference — Part 2 of 3

Part 2 of 3 of [Efficient Inference](13_inference.md).

## Speculative Decoding <a id="sec_lm_speculative" name="sec_lm_speculative"></a>

The reader has the decoder of
[A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder),
which reads every weight once per token, and the exercise showing that a pass
over five tokens costs about as much as a pass over one while bandwidth-bound.
The opening cell makes it concrete for Qwen3-4B at batch one: a one-token step
takes 10.4 ms (8.13 GB read at about 1 TB/s gives an 8.1 ms bound), and a
five-token verification pass takes 11.2 ms, eight percent more for five times
the tokens. The question is which five tokens to verify; it closes with when the
drafter's own cost eats the gain.

### One Round: Draft, Verify, Accept or Resample <a id="spec-round" name="spec-round"></a>

Speculative decoding replaces $\gamma$ sequential target steps by one **round**. A cheap **drafter** with distribution $q$ proposes $\gamma$ tokens $x\_1, \dots, x\_\gamma$ autoregressively from the accepted prefix $y$. The **target** with distribution $p$ runs one forward pass over the $\gamma + 1$ positions $[y, x\_1, \dots, x\_\gamma]$, yielding $p\_i$ at each drafted position and after the last draft token. The **accept or resample** rule walks left to right: token $x\_i$ is accepted with probability $\min(1, p\_i(x\_i)/q\_i(x\_i))$; at the first rejection the round stops and a replacement is sampled from the normalized **residual** $\max(p\_i - q\_i, 0)$ at that position; if all $\gamma$ are accepted, the round takes one **bonus** token from the target at position $\gamma + 1$. A round emits between one and $\gamma + 1$ tokens for one target call.

The verification pass appends $\gamma$ key/value columns to the target's cache; the drafter appends the same tokens to its own. After acceptance only the accepted prefix plus correction or bonus are valid: `rollback` truncates both caches to the accepted length and restores position counters, and `commit` advances them by the emitted tokens. The **catch-up** draft step that absorbs the correction or bonus costs one extra drafter forward per round in the simple batched implementation. The protocol is `d2l.Speculator` (`reset`, `prefill`, `propose`, `commit`, `tree = None` for a chain); `d2l.DraftModelSpeculator` wraps a second model, `d2l.NGramSpeculator` the prompt-lookup drafter, `d2l.speculative_generate` runs the loop, `d2l.sd_accept` is the rule, `d2l.SpecStats` collects acceptances by position. Section 30.2's scheduler calls `propose` and `commit` once per iteration for opted-in rows.

### Exactness: Why the Output Has the Target's Distribution <a id="spec-exact" name="spec-exact"></a>

Fix a position with target distribution $p$ and drafter distribution $q$, both
over the vocabulary. Draw $x \sim q$, accept with probability
$\min(1, p(x)/q(x))$, and on rejection draw from the normalized positive part
of $p - q$. Let

$$\beta = \sum\_x \min(p(x), q(x)) = 1 - \mathrm{TV}(p, q),$$

where $\mathrm{TV}(p, q) = \frac{1}{2}\sum\_x \lvert p(x) - q(x) \rvert$ is the
total variation distance of
[Section 37.3](05_mdl-information-theory-03-f-divergences.md#sec_mdl-divergences-distances).
The residual mass is $\sum\_x \max(p(x) - q(x), 0) = 1 - \beta$, so the emitted
token $Z$ has law

$$P(Z = x) = q(x)\min\left(1, \frac{p(x)}{q(x)}\right) + (1 - \beta)\frac{\max(p(x) - q(x), 0)}{1 - \beta} = \min(p(x), q(x)) + \max(p(x) - q(x), 0) = p(x).$$

The first term is accepted mass, the second residual mass, summing to $p(x)$.
Across positions, conditionally on an accepted prefix that has the target's law
by induction, the next emitted token has law $p$; the bonus comes from $p$ at
$\gamma + 1$. The emitted sequence therefore has exactly the target's law for
any drafter $q$ — a bad drafter costs time, not accuracy. The acceptance $\beta$
is also maximal: the coupling inequality bounds agreement of two variables with
marginals $p, q$ by $1 - \mathrm{TV}(p, q)$, and this rule attains it.

**The processed distributions.** Both $p$ and $q$ must be what the sampler
actually emits, after its dials of
[Section 8.6](13_recurrent-neural-networks.md#sec_decoding) — temperature,
top-<span></span>$k$, top-<span></span>$p$, min-<span></span>$p$ — not the raw softmax. `processed_probs` in
`d2l.FastGenerator` returns that distribution; a deliberate-mismatch cell pairs
raw softmax $p$ with processed $q$ and shows the output law drifting from the
target's. **The greedy limit.** At temperature zero both are point masses, so
$\mathrm{TV}$ is 0 on agreement and 1 otherwise, and the rule becomes "accept
the drafted token if the target would also pick it". In finite precision the
verification pass has $T = \gamma + 1$, a different shape from a decode row with
a different reduction order;
[Deterministic and Batch-Invariant Inference](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_deterministic_inference)
measured logit perturbations up to 0.012 with near-tie flips in 77 percent of
mixed-batch prompts. Those flips are measured here, which is why
`d2l.spec_greedy_check` runs in float32 with TF32 off or under `d2l.det_mode`.

**The smallest case.** With $p = (0.5, 0.3, 0.2)$ and $q = (0.2, 0.5, 0.3)$:
$\beta = 0.2 + 0.3 + 0.2 = 0.7$, $\mathrm{TV} = 0.3$; the residual positive part
is $(0.3, 0, 0)$, normalized to $(1, 0, 0)$. The law of $Z$ is
$(0.5, 0.3, 0.2) = p$. The toy cell codes the rule on six symbols, draws $10^6$
outputs and matches the histogram (largest deviation 0.0015); a three-symbol
bigram pair is checked against the exact joint of its 27 three-token sequences
by chi-square, catching an off-by-one bonus position.

### Expected Length and the Wall-Clock Model <a id="spec-speed" name="spec-speed"></a>

With acceptance probabilities by position,
$\alpha\_j = P(\text{token } j \text{ accepted})$, a round emits $N \ge 1$ tokens
and $P(N \ge i) = \prod\_{j=1}^{i-1} \alpha\_j$ (the first token is certain; full
acceptance earns the bonus). Summing the tail gives

$$\mathbb{E}[N] = \sum\_{i=0}^{\gamma} \prod\_{j=1}^{i} \alpha\_j,$$

with an empty product of 1; for constant $\alpha$ this is the geometric sum
$(1 - \alpha^{\gamma+1})/(1 - \alpha)$. The first term beyond 1 is $\alpha\_1$,
so $\mathbb{E}[N] > 1$ whenever the first draft is accepted with positive
probability. Acceptance varies by position, task, sampler and drafter size, not
a model constant, and is reported per position.

Let $c$ be the drafter's cost of drafting one token relative to a one-token
target step, and let the target's $(\gamma + 1)$-token verification cost
$1 + \delta(\gamma)$ target steps, $\delta$ small while bandwidth-bound. A round
costs $1 + \delta(\gamma) + \gamma c$ steps and emits $\mathbb{E}[N]$ tokens, so

$$S(\gamma) = \frac{\mathbb{E}[N]}{1 + \delta(\gamma) + \gamma c} \approx \frac{\mathbb{E}[N]}{1 + \gamma c}$$

in the bandwidth-bound idealization. Two practical rules follow. First, some
$\gamma$ helps only if $\alpha > c$: when $\alpha \le c$, each drafted token
adds at most $\alpha^i \le c$ while costing $c$, so
$\mathbb{E}[N] \le 1 + \gamma c$ and $S(\gamma) \le 1$; at $\gamma = 1$,
$S(1) = (1 + \alpha)/(1 + c)$ exceeds one exactly when $\alpha > c$. Second,
for constant $\alpha$ the speedup is unimodal in $\gamma$: comparing
$S(\gamma + 1)$ with $S(\gamma)$ gives

$$\alpha^{\gamma+1}\bigl((1 - \alpha)(1 + \gamma c) + c\bigr) \ge c,$$

whose left side falls monotonically in $\gamma$; the optimum is the last $\gamma$
for which it holds. On this machine the target microbenchmark at $T = 1, \dots, 9$ runs 10.4, 10.6, 10.8, 11.0, 11.2, 11.3, 11.5, 11.6, 11.8 ms
($\delta(8) \approx 0.11$), and the graphed Qwen3-0.6B drafter costs 1.2 ms per
token plus catch-up, so $c \approx 0.15$; with $\alpha = 0.8$ the rule gives
$\gamma = 5$ and $S \approx 2.1$, with end-to-end measurement lower due to
overhead the model leaves out.

**Where speculation loses, and the fix.** Each losing regime is one term:

| regime | what happens | fix |
|---|---|---|
| eager drafter | per-launch host overhead raises $c$ above $\alpha$; $S < 1$ | graph the drafter (29.1); $c$ falls to about 0.15 |
| batch past the ridge | the verify pass is compute-bound and costs $(1 + \delta(\gamma)) \approx \gamma + 1$ | lower $\gamma$ or switch off; `d2l.ServingModel` predicts the batch |
| long context, full-cache drafter | the drafter pays its own long cache every draft step, raising $c$ | cap the drafter's context to recent tokens |
| drafter misaligned, $\alpha < c$ | $S < 1$ for every $\gamma$ | a better-aligned drafter (29.5), or the n-gram drafter when text repeats |

The n-gram drafter is the free baseline: it looks up the longest suffix of the
accepted text in the prompt and copies the continuation — **prompt lookup**, no
model, no training, $c$ near zero. It wins when text repeats the prompt and does
nothing on ordinary chat. The notebook's `d2l.NGramSpeculator` implements it.

### What the Notebook Measures <a id="spec-notebook" name="spec-notebook"></a>

The notebook asks whether the measured speedup follows the wall-clock model and where it falls below one. Target Qwen3-4B, drafter Qwen3-0.6B (same tokenizer and template), graphed decoder; 48 prompts each from a chat set, HumanEval and GSM8K; samplers greedy, Qwen's recommended (temperature 0.6, top-<span></span>$p$ 0.95, top-<span></span>$k$ 20) and temperature 1. At $\gamma = 8$:

| task | sampler | $\alpha\_1$ | $\alpha\_8$ | $\mathbb{E}[N]$ at $\gamma = 8$ |
|---|---|---|---|---|
| chat | greedy | 0.86 | 0.71 | 4.49 |
| chat | recommended | 0.78 | 0.53 | 3.25 |
| chat | temperature 1 | 0.62 | 0.25 | 2.19 |
| HumanEval | greedy | 0.91 | 0.78 | 5.37 |
| HumanEval | recommended | 0.84 | 0.62 | 3.87 |
| GSM8K | greedy | 0.89 | 0.76 | 5.02 |
| GSM8K | recommended | 0.81 | 0.57 | 3.50 |

The committed traces at $\gamma = 8$ carry every position's acceptance, and smaller $\gamma$ are prefixes. Acceptance falls with position; code sits above chat and greedy above sampling by paired intervals over the 48 prompts. The temperature sweep 0 to 1.3 on HumanEval lowers $\alpha\_1$ and $S$ together, as $\mathrm{TV}(p, q)$ predicts; the notebook compares $\alpha\_1$ with $1 - \mathrm{TV}(p, q)$ from the two models' logits.

**The speedup model against measurement.** `d2l.spec_speedup_model` takes the microbenchmarked target times, graphed drafter cost (including catch-up) and acceptance traces and predicts $S$ for every $(b, \gamma)$. Twelve held-out cells over $b \in \lbrace 1, 4, 8 \rbrace$ and $\gamma \in \lbrace 2, 4, 8, 16 \rbrace$ measured end to end against 29.1's graphed target-only decoder give median relative error 3.4 percent, largest 8.9 percent, spread $\pm 1.1$ percent, meeting the 10 percent bar. At batch one and $\gamma = 8$ on greedy chat the measured speedup is 2.0 times; at batch 8, 1.2; at batch 32 the verify pass is compute-bound, the whole min–max interval of $S$ lies below one, and the loss is claimed. The small size ratio ($c \approx 0.15$ against 0.03–0.05 in the papers) explains why gains are below the two to three times those papers report.

**The four losing regimes, measured.** An eager drafter raises $c$ to about 0.46 and $S$ falls to 0.9 at $\gamma = 4$; graphing restores 1.85. At batch 32 and $\gamma = 8$, $S = 0.82$ with the whole interval below one. At 16,384 tokens a full-cache drafter has $c = 0.31$ and $S = 0.95$; a drafter seeing only the last 512 tokens brings it back to 1.35. Adding Gaussian noise to the drafter lowers $\alpha$ at constant $c$: $S$ crosses one at $\alpha = 0.13$ against $c = 0.15$ with catch-up. The n-gram drafter on a chat prompt quoting a retrieved passage reaches $S = 1.7$; on plain chat 0.99. Reused: `d2l.FastGenerator` (`verify/commit/rollback`, `processed_probs`), `d2l.decode_ledger`, `d2l.bench_decode`, `d2l.det_mode`, `d2l.ServingModel`, `d2l.paired_bootstrap`, sampler dials. Additions: `d2l.sd_accept`, `d2l.Speculator`, `d2l.DraftModelSpeculator`, `d2l.NGramSpeculator`, `d2l.speculative_generate`, `d2l.spec_speedup_model`, `d2l.spec_greedy_check`, `d2l.SpecStats`. Transformers' `assistant_model` path is the library oracle; vLLM's `--speculative-config` is the production switch.

### The Round in Detail <a id="spec-round-detail" name="spec-round-detail"></a>

Let the accepted prefix be $y$ (both caches truncated to it), drafter distributions $q\_1, \dots, q\_\gamma$, target distributions $p\_1, \dots, p\_{\gamma+1}$. A round runs:

1. **Draft.** For $i = 1, \dots, \gamma$: form $q\_i = q(\cdot \mid y, x\_1, \dots, x\_{i-1})$, draw $x\_i \sim q\_i$, append to the drafter cache. The token is drawn from the same `processed_probs` distribution returned for the position.
2. **Verify.** One target pass over $[y, x\_1, \dots, x\_\gamma]$ with positions $p, \dots, p + \gamma$ and the usual mask; it appends $\gamma + 1$ key/value columns (the last query serves the bonus distribution) and returns processed $p\_1, \dots, p\_{\gamma+1}$.
3. **Walk and decide.** For $i = 1, \dots, \gamma$: draw $u \sim \mathrm{Uniform}(0, 1)$; accept if $u \le \min(1, p\_i(x\_i)/q\_i(x\_i))$; otherwise draw a correction from the residual $\max(p\_i - q\_i, 0)$ normalized at that position and stop. If all are accepted, draw the bonus from $p\_{\gamma+1}$.
4. **Commit or rollback.** Emitted tokens are the accepted prefix plus correction, or all drafts plus bonus. The target cache rolls back to the accepted length and commits the emitted token; the drafter rolls back and has unprocessed positions, so the next round starts with a **catch-up** pass, the $\kappa = 1$ term.

On rejection the correction comes from the residual at the **same position** $i$ over the whole vocabulary, normalized by its own sum (not by $1 - \beta$, which equals the complement only in expectation); no later draft is used and target columns beyond the emitted length are rolled back. **Cost accounting** counts tokens per target call: speedup is emitted tokens over elapsed time against the graphed target-only decoder, with draft steps, accept-loop host time and catch-up in the round's time. A round that drafts $\gamma$ and accepts one emits one token for one target call plus $\gamma$ draft calls, speedup $1/(1 + \gamma c)$ — below one, so a bad drafter loses. Verification costs $1 + \delta(\gamma)$ steps: 10.4–11.8 ms at $T = 1, \dots, 9$, so $\delta(8) \approx 0.11$.

The `d2l.Speculator` protocol: `prefill` seeds on the prefilled prompt; `propose` returns drafted tokens, processed $q\_i$ and log-probabilities (`tree = None` for a chain); `commit` is told which prefix was accepted and which token emitted. `d2l.DraftModelSpeculator` wraps a second model; `d2l.sd_accept` is the rule; `d2l.speculative_generate` ties generator and speculator; `d2l.SpecStats` records acceptances and tokens per target call. The separation lets Section 30.2 call `propose` and `commit` per scheduler iteration and lets [Drafters and Multi-Token Prediction](#sec_lm_drafters) replace the speculator without touching the rule.

### The Exactness Proof at Every Position <a id="spec-exact-detail" name="spec-exact-detail"></a>

The one-position proof extends by induction because the bonus lives at position $\gamma + 1$.

1. **One position.** For $p, q$, $x \sim q$, accept with $\min(1, p(x)/q(x))$, otherwise draw from $r(x) = \max(p(x) - q(x), 0)/(1 - \beta)$ with $\beta = \sum\_x \min(p, q)$. Then $P(Z = x) = q(x)\min(1, p/q) + (1 - \beta) r(x) = \min(p, q) + \max(p - q, 0) = p(x)$.
2. **Maximal acceptance.** Any coupling has $P(X = Y) \le \sum\_x \min(p, q) = 1 - \mathrm{TV}(p, q)$; the rule attains it with $P(\text{accept}) = \beta$, and accepting more would exceed the diagonal bound and break exactness.
3. **Recursion.** Condition on the accepted prefix, which has the target's law by induction. $q\_i$ depends on the prefix and drafter state; $p\_i$ is the target conditional on the same prefix. By step 1 the token emitted at position $i$ has law $p\_i$ conditionally; on full acceptance the bonus from $p\_{\gamma+1}$ has the target's law conditionally. Concatenating rounds preserves the law.
4. **Greedy limit.** At temperature zero, $p$ and $q$ are point masses: on agreement $\beta = 1$, all drafts pass and the bonus follows; on disagreement $\beta = 0$, the residual is the target's point mass, so the correction is its token. In finite precision the verify pass's $T = \gamma + 1$ shape has a different reduction tree, so the arg-max can differ near a tie; `d2l.spec_greedy_check` runs in float32 with TF32 off or under `d2l.det_mode`, and flips are counted.
5. **Processed distributions.** Temperature divides logits, top-<span></span>$k$ keeps the $k$ largest, top-<span></span>$p$ keeps the smallest set reaching cumulative probability $p$, min-<span></span>$p$ drops below a floor, survivors renormalize. `processed_probs` returns exactly that; the drafter samples from its processed vector and the target is verified with its processed vector. A mismatch cell uses raw softmax $p$ against processed $q$. The rule is not exact for approximate drafters (top-<span></span>$k$ of the draft, quantized logits) unless their $q$ is the exact token-drawing distribution.

On the three-symbol case accepted masses are 0.2, 0.3, 0.2 (sum $\beta = 0.7$); rejection mass 0.3 goes to symbol a; result $(0.5, 0.3, 0.2) = p$.

### The Wall-Clock Model in Detail <a id="spec-model-detail" name="spec-model-detail"></a>

$N \ge i$ iff the first $i - 1$ drafts are accepted, and $N \ge \gamma + 1$ iff all $\gamma$ are accepted (earning the bonus). With the chain rule $P(N \ge i) = \prod\_{j=1}^{i-1} \alpha\_j$, summing the tail gives $\mathbb{E}[N] = \sum\_{i=0}^{\gamma} \prod\_{j=1}^{i} \alpha\_j$; for constant $\alpha$, this is $(1 - \alpha^{\gamma+1})/(1 - \alpha)$. With verification costing $1 + \delta(\gamma)$ and draft steps plus catch-up costing $\gamma c$,

$$S(\gamma) = \frac{\mathbb{E}[N]}{1 + \delta(\gamma) + \gamma c}, \qquad S(\gamma) = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(1 + \delta(\gamma) + \gamma c)} \ \text{for constant } \alpha.$$

**The two rules.** If $\alpha \le c$, then $\alpha^i \le \alpha \le c$, so $\mathbb{E}[N] \le 1 + \gamma c \le 1 + \delta + \gamma c$ and $S(\gamma) \le 1$; at $\gamma = 1$, $S(1) = (1 + \alpha)/(1 + c) > 1$ iff $\alpha > c$. For constant $\alpha$ and small $\delta$, comparing $S(\gamma+1)$ with $S(\gamma)$ gives the marginal inequality above, whose left side decreases in $\gamma$; the optimal $\gamma$ is where one more draft token no longer pays $c$.

**Worked numbers.** With $c = 0.15$, $\delta = 0$: at $\gamma = 4$, $S = 2$ requires $\mathbb{E}[N] = 3.2$, so $(1 - \alpha^5)/(1 - \alpha) = 3.2$ and $\alpha \approx 0.775$ ($S = 2.001$). At $\alpha = 0.6$ the best is $\gamma = 2$ with $S = 1.51$ (though $\alpha > c$ holds); the doubling is unreachable. At $\alpha = 0.8$ the marginal rule holds through $\gamma = 4$ and fails at 5: the optimum is $\gamma = 5$, $S = 2.11$; $\gamma = 6$ gives 2.08. With $\delta(8) = 0.11$, $\alpha = 0.8$ at $\gamma = 8$ gives $\mathbb{E}[N] = 4.161$ and $S = 1.80$, close to the measured 2.0 once the measured trace replaces constant $\alpha$. The lesson is a direction: a drafter's value is $\alpha$ relative to $c$.

### The N-Gram Drafter and the Losing Regimes <a id="spec-ngram" name="spec-ngram"></a>

**Prompt lookup** is the free baseline. `d2l.NGramSpeculator` keeps prompt and generated tokens as a running sequence; each round it finds the longest suffix of length at least $n$ (three) occurring earlier in the prompt and proposes the following tokens, up to $\gamma$; no model, no parameters, no training. When the suffix is not found it proposes nothing, so $c$ is near zero and speedup is essentially the expected match length. On chat prompts the suffix is rarely found and speedup is 0.99 — no gain, no loss; on a prompt quoting a retrieved passage it is found constantly and speedup is 1.7 with no model. The n-gram drafter is the honest first arm: if it beats a trained drafter on a workload, that drafter's cost is not paid back.

The losing regimes are the model's terms made concrete. An **eager drafter** pays host enqueue cost on every draft token: $c \approx 0.46$, above $\alpha$, and $S = 0.9$ at $\gamma = 4$; graphing lowers $c$ to about 0.15 and restores $S = 1.85$. **Batch past the ridge**: at batch 32 the verify pass is compute-bound, the pass's width matters, and $S = 0.82$ has its whole min–max interval below one; lower $\gamma$ or switch off. **Long context with a full-cache drafter**: $c$ grows with context; at 16,384 tokens $c = 0.31$, $S = 0.95$, while a drafter seeing only the last 512 tokens keeps $c$ flat and restores $S = 1.35$. **A misaligned drafter**: adding noise lowers $\alpha$ at constant $c$, and $S$ crosses one at $\alpha = 0.13$ against $c = 0.15$ with catch-up — the $\alpha = c$ rule; the fix is a better-aligned drafter ([Drafters and Multi-Token Prediction](#sec_lm_drafters)) or the n-gram drafter where text repeats. Each regime is a different term of $S(\gamma)$ with a different fix.

### Worked Cases: Acceptance, Length and Speedup <a id="spec-worked" name="spec-worked"></a>

**The three-symbol law, checked.** $p = (0.5, 0.3, 0.2)$, $q = (0.2, 0.5, 0.3)$: accepted masses 0.2, 0.3, 0.2 sum to $\beta = 0.7$; residual $(1, 0, 0)$ gets the rejection mass 0.3; emitted law is $p$. The toy cell repeats this for six symbols over $10^6$ draws (largest deviation 0.0015); the 27-sequence bigram chi-square catches off-by-one bonus or residual errors that pass the one-token check. For tempered softmax distributions TV is smallest at high temperature (flat), and the temperature sweep compares measured $\alpha\_1$ with $1 - \mathrm{TV}(p, q)$.

**Expected length from the measured trace.** The table's $\mathbb{E}[N] = 4.49$ for greedy chat at $\gamma = 8$ uses the trace's eight probabilities. Using $\alpha\_8 = 0.71$ throughout gives $(1 - 0.71^9)/(1 - 0.71) = 3.30$; using $\alpha\_1 = 0.86$ throughout gives 5.15; the trace falls between. The product falls fastest after the first two positions, so most expected length is earned in the first three drafts and drafts beyond six add little.

**The speedup at measured costs.** With the graphed Qwen3-0.6B drafter at 1.2 ms per token — $c = 0.115$ against the 10.4 ms target step, 0.15 with catch-up — the model for greedy chat at $\gamma = 8$ gives $\mathbb{E}[N] = 4.49$, $\delta(8) = 0.11$, $\gamma c = 1.2$: denominator 2.31, $S = 1.94$ against measured 2.0. At batch 8 the model predicts about 1.25 against measured 1.2. At batch 32 a naive compute-bound verify pass ($\gamma + 1 = 9$ steps) gives $S = 0.40$; measured 0.82 is higher because the target is only partly compute-bound and the drafter meets less contention, but both are below one.

**The doubling acceptance.** At $c = 0.15$, $\gamma = 4$, $\delta = 0$, $S = 2$ requires $\mathbb{E}[N] = 3.2$ and $\alpha \approx 0.775$. At $\alpha = 0.6$ the maximum is $S = 1.51$ at $\gamma = 2$: the marginal rule holds at $\gamma = 1$ ($0.2196 \ge 0.15$) and fails at $\gamma = 2$ ($0.1447 < 0.15$), so the doubling is unreachable at any $\gamma$.

### The Evaluation Protocol and Artifacts <a id="spec-protocol" name="spec-protocol"></a>

Target Qwen3-4B, drafter Qwen3-0.6B, same tokenizer and template, graphed decoder; 48 prompts each from chat, HumanEval, GSM8K; samplers greedy, recommended, temperature 1; both $p$ and $q$ are `processed_probs`. Correctness cells: greedy equality under `d2l.spec_greedy_check` in float32 or `det_mode`, the toy histogram and bigram chi-square, rollback/commit state equals a no-speculation run. Cost inputs are microbenchmarked (target at $T = 1, \dots, 9$, $\delta(8) = 0.11$, graphed drafter, catch-up); twelve held-out $(b, \gamma)$ cells give median error 3.4 percent (largest 8.9, spread $\pm 1.1$). Artifacts: acceptance traces, microbenchmarks, predicted grid.

### Related Methods and Contrasts <a id="spec-relations" name="spec-relations"></a>

Speculation reduces weight reads per emitted token while 29.1 reduces bytes per read; they compose. **Decode attention kernels** serve the verify pass at long context; **determinism** is the condition of greedy equality because the wider pass has a different reduction tree. **Learned drafters** of [Drafters and Multi-Token Prediction](#sec_lm_drafters) raise $\alpha$ and lower $c$; **tree verification** reduces to this rule for one child per node. **KV-cache compression** lowers the cache term, irrelevant at 512-token contexts; **quantized drafters** change $c$ and precision together; **inexact speculation** trades the exactness proof.

### Limits of the Evidence <a id="spec-limits" name="spec-limits"></a>

One model pair (Qwen3-4B with Qwen3-0.6B, $c \approx 0.15$), three tasks of 48 prompts, three samplers, a 512-token context, one host. Published two-to-three times gains need $c$ near 0.03–0.05 and other hardware. Acceptance is a property of task, sampler, template and drafter size, not a model constant. The long-context regime is measured at 16,384 tokens. Greedy equality holds in float32 or `det_mode`; sampled equality is distributional. The speedup model is tested on twelve cells from one pair; no training happens here.

### Open Questions <a id="spec-open" name="spec-open"></a>

**Larger drafter ratios** ($c$ at 0.03–0.05) shift both $c$ and $\alpha$; **batched speculation** must decide per row whether to speculate, how many tokens and which slots, with a mixed batch taking its widest row's shape; **verification under `det_mode`** at small $T$ is unmeasured; **a drafter reading target states** is the next section; **adaptive $\gamma$** from predicted prompt acceptance is not implemented.

### A Checklist for Speculative Decoding <a id="spec-checklist" name="spec-checklist"></a>

1. **Use the sampler's processed distributions** for $p$ and $q$ with the same settings; show a mismatch cell that breaks exactness.
2. **Code accept-or-resample exactly**: accept $x\_i$ with $\min(1, p\_i(x\_i)/q\_i(x\_i))$; on first rejection draw from the normalized residual $\max(p\_i - q\_i, 0)$ at the same position (normalized by its own sum); on full acceptance take the bonus from $p\_{\gamma+1}$.
3. **Roll back and commit caches** (`pos`, not `kv_len`; state equals a no-speculation run), run the exactness toys first, and measure cost inputs ($\delta(\gamma)$, drafter graphed and eager, catch-up, accept-loop host time).
4. **Count tokens per target call**, measure against a graphed target-only decoder, fit and test the speedup model on disjoint cells (report median, largest, spread beside the 10 percent bar), check the four losing regimes, and record traces, microbenchmarks and the grid.

### What the Section Establishes <a id="spec-closing" name="spec-closing"></a>

A cheap drafter proposes $\gamma$ tokens, the target verifies them in one pass, and accept-or-resample leaves the output distribution exactly the target's: with $\beta = \sum \min(p, q) = 1 - \mathrm{TV}(p, q)$, the emitted token has $P(Z = x) = \min(p, q) + \max(p - q, 0) = p(x)$ and $\beta$ is maximal for an exact rule. The expected length is $\mathbb{E}[N] = \sum\_{i=0}^{\gamma}\prod\_{j \le i}\alpha\_j$, the speedup $S(\gamma) = \mathbb{E}[N]/(1 + \delta(\gamma) + \gamma c)$, some $\gamma$ helps only if $\alpha > c$, and $S$ is unimodal with marginal rule $\alpha^{\gamma+1}((1-\alpha)(1+\gamma c)+c) \ge c$. The measured pair has $c \approx 0.15$, $\mathbb{E}[N]$ 2.19 to 5.37 at $\gamma = 8$, held-out error 3.4 percent, speedups 2.0 / 1.2 / 0.82 at batches 1 / 8 / 32; the n-gram drafter reaches 1.7 on a quoted passage and 0.99 on chat; each losing regime matches a term of the model.

### Notation for This Section <a id="spec-notation" name="spec-notation"></a>

| symbol | meaning |
|---|---|
| $p$, $q$ | target and drafter (processed) distributions at a position |
| $\gamma$ | number of drafted tokens per round |
| $\beta = \sum\min(p,q)$ | acceptance probability, $1 - \mathrm{TV}(p,q)$ |
| $\mathrm{TV}(p,q)$ | total variation distance $\frac12\sum\vert p-q\vert$ |
| $\alpha$, $\alpha\_j$ | acceptance probability (constant / at position $j$) |
| $N$, $\mathbb{E}[N]$ | tokens emitted in a round and its expectation |
| $c$ | drafter cost of one token relative to a one-token target step |
| $\delta(\gamma)$ | extra cost of the target's $\gamma+1$-token verification pass, in target steps |
| $S(\gamma)$ | wall-clock speedup $\mathbb{E}[N]/(1+\delta(\gamma)+\gamma c)$ |
| $\rho\_t$ | per-token log-probability ratio (used in the RL cell of 29.3) |

### Reading the Section's Claims <a id="spec-reading" name="spec-reading"></a>

**Identities** — the one-position law, coupling bound $\beta = 1 - \mathrm{TV}(p, q)$, induction including the bonus at $\gamma + 1$, tail-sum $\mathbb{E}[N]$, the $\alpha > c$ condition and marginal rule, small-case arithmetic — are derivations checked by toy cells. **Implementation checks** (greedy equality in float32 or `det_mode`, six-symbol histogram, 27-sequence chi-square, rollback/commit, mismatch cell) are exact or statistical. **Model claims** (acceptance table, microbenchmarks, held-out error 3.4 percent, speedups 2.0/1.2/0.82, four losing regimes, n-gram 1.7 against 0.99) are measured on this pair on this host. **Directions from the literature** (exactness theorem, accept-or-resample, bandwidth-bound model, prompt lookup) agree with measurement.

### Summary <a id="summary-4" name="summary-4"></a>

- A round drafts $\gamma$ tokens, verifies them in one target pass over $\gamma + 1$ positions, accepts $x\_i$ with $\min(1, p\_i(x\_i)/q\_i(x\_i))$, resamples the correction from the normalized residual at the first rejection, and takes a bonus from $p\_{\gamma+1}$ on full acceptance; caches roll back and the drafter pays a catch-up step.
- Exactness: with $\beta = \sum\min(p,q) = 1 - \mathrm{TV}(p,q)$, $P(Z=x) = \min(p,q) + \max(p-q,0) = p(x)$; $\beta$ is maximal; both $p$ and $q$ must be processed distributions; the three-symbol case gives $\beta = 0.7$, residual $(1, 0, 0)$.
- In greedy decoding the rule accepts the target's choices; in finite precision the verify pass's different shape perturbs logits by up to 0.012, so `d2l.spec_greedy_check` runs in float32 or under `d2l.det_mode`.
- $\mathbb{E}[N] = \sum\_{i=0}^{\gamma}\prod\_{j \le i}\alpha\_j$; $S(\gamma) = \mathbb{E}[N]/(1 + \delta(\gamma) + \gamma c)$; $\alpha > c$ is necessary; $S$ is unimodal with marginal rule $\alpha^{\gamma+1}((1-\alpha)(1+\gamma c)+c) \ge c$; $\alpha = 0.775$ gives $S = 2$ at $\gamma = 4$, $\alpha = 0.8$ peaks at $\gamma = 5$, $S = 2.11$.
- Losses: eager drafter ($c \approx 0.46$, $S = 0.9$; graph gives 1.85), batch 32 ($S = 0.82$), long-context full-cache drafter ($c = 0.31$, $S = 0.95$; capped cache 1.35), misaligned drafter ($S = 1$ at $\alpha = 0.13$).
- Measured Qwen3-4B/Qwen3-0.6B: $\mathbb{E}[N]$ 4.49 chat greedy, 5.37 HumanEval greedy, 2.19 chat temperature 1 at $\gamma = 8$; held-out median error 3.4 percent (largest 8.9); speedups 2.0 (batch 1), 1.2 (batch 8), 0.82 (batch 32, loss); n-gram 1.7 quoted passage, 0.99 chat.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(check) The acceptance for a doubling.** At $c = 0.15$, $\gamma = 4$, find $\alpha$ giving $S = 2$ (about 0.775), show $\alpha = 0.6$ cannot reach it at any $\gamma$ (max 1.51 at $\gamma = 2$), and find the $\gamma$ maximizing $S$ at $\alpha = 0.8$.
1. **(check) One residual by hand.** For $p = (0.6, 0.25, 0.15)$, $q = (0.3, 0.5, 0.2)$, compute $\beta$, $\mathrm{TV}$, the residual, the accepted mass per symbol, and check $Z$ recovers $p$.
1. **(derive) The marginal rule and unimodality.** With constant $\alpha$ and $S(\gamma) = (1 - \alpha^{\gamma+1})/((1-\alpha)(1+\gamma c))$, derive $S(\gamma+1) \ge S(\gamma)$, show it holds for a prefix of $\gamma$, and that $\alpha \le c$ implies $S(\gamma) \le 1$.
1. **(derive) Two drafts in a row.** A rejected first draft is resampled, and a second draft from the once-reduced residual is verified and accepted or resampled with the twice-reduced residual; show the emitted token still has law $p$.
1. **(measure) Temperature against acceptance.** Sweep temperature 0 to 1.3 on HumanEval; record $\alpha\_1$ and $S$ at $\gamma = 8$ and compare $\alpha\_1$ with $1 - \mathrm{TV}(p, q)$ from the tempered distributions.
1. **(measure) Two alternative drafters.** Use an int4 Qwen3-0.6B drafter and the target's first 12 layers; plot $S$ against $c$, draw the $\alpha = c$ line, and say which is accepted more often per unit cost.
1. **(open) The n-gram drafter in the retrieval setting.** Run prompt lookup over [Section 19.5](03_encoders.md#sec_lm_rag) and find the retrieved-context length at which it loses to the Qwen3-0.6B drafter.
1. **(check) Constant against trace.** For chat greedy at $\gamma = 8$, compute $\mathbb{E}[N]$ with $\alpha\_8 = 0.71$ (3.30) and $\alpha\_1 = 0.86$ throughout (5.15); compare with 4.49 and say what it shows about early positions.
1. **(measure) The wider pass's price.** Microbenchmark the target at $T = 1, \dots, 9$, fit $\delta(\gamma)$, and recompute predicted speedup at $\gamma = 8$ with and without $\delta(8)$; compare with measured 2.0.

## Drafters and Multi-Token Prediction <a id="sec_lm_drafters" name="sec_lm_drafters"></a>

The reader has the drafter of [Speculative Decoding](#sec_lm_speculative), a
separate Qwen3-0.6B model with $c$ near 0.15, and knows no smaller Qwen3 sibling
exists to draft for Qwen3-0.6B itself. The opening cell prints Qwen3-0.6B's byte
ledger split into blocks (881 MB) and tied embedding-and-head matrix (311 MB,
26 percent), then the n-gram drafter's mean accepted tokens per round at
$\gamma = 4$: 1.03 on chat and 1.77 on a prompt quoting a retrieved passage. Any
drafter with a full-vocabulary head pays a matrix like that on every draft step,
so a second 0.6B model would read as many bytes per drafted token as the target
reads per verified one. This section asks what a drafter should read and how much
it may cost; it closes with what a **head trained together with the model**
changes.

### Three Ways to Draft with One Verifier <a id="draft-ways" name="draft-ways"></a>

The verifier does not care where drafts came from. Three drafters span the design space; `fig_lm_draft_heads` draws what each reads and where its head sits.

**A separate model.** Independent smaller network with its own tokenizer and template, trained by token-level distillation from the target on its own generations; it never sees the target's internal state. Its cost is its whole forward pass plus head, which is why the pair needs a large size ratio — Qwen3-4B with a 0.6B drafter has $c \approx 0.15$ — and why no pair exists for a 0.6B target. The notebook's separate drafter is a 103-million-parameter model trained on the same tokens as the feature-level drafters.

**Independent heads on the target's last feature (Medusa).** Medusa adds $K$ small heads on the frozen target. Head $k$ reads the last-layer feature $h\_t$ and predicts the token at $t + k$ independently; one round applies the $K$ head matrices to one $h\_t$ and builds a tree from their candidates. Each untied head is a $d \times V$ matrix, so at width 1,024 and vocabulary 151,936 four heads are $4 \times 1024 \times 151{,}936 \times 2 = 1.24$ GB, about the target's whole body. Heads train with a classification loss; deeper predictions are weaker because head $k$ never sees intermediate tokens.

**A small autoregressive head on target features (EAGLE).** EAGLE keeps the target frozen and adds one small transformer layer that reads the target's hidden features together with the **sampled token's embedding**, and runs autoregressively, predicting the next token and feature-like state. The sampled token must be an input because the target's feature at $t+1$ is a mixture over possible next tokens that a deterministic function of the feature cannot represent. EAGLE-3 **fuses features from several layers**, predicts the token **directly** from the fused feature, and trains with a **training-time test** unrolling the drafter with its own outputs in the loop. A **reduced draft vocabulary** restricts the output head to the $V\_{\text{draft}}$ most frequent tokens (32,000 of 151,936); a token outside the set ends the draft.

| drafter | what it reads | cost of a draft token | alignment | training |
|---|---|---|---|---|
| n-gram (prompt lookup) | the text suffix | near zero | low on chat, high when text repeats | none |
| separate model | its own embeddings | its full weights and head | moderate | token-level distillation from the target |
| Medusa | the target's last feature | $K$ head matrices per round, no draft depth | lower: independent heads | classification against the continuation |
| EAGLE (EAGLE-3) | fused target features and the sampled token | one drafter layer and the reduced-vocabulary head per step | higher: reads the target's state | KL to the target on regenerated text, training-time test |

At $V\_{\text{draft}} = 32{,}000$ the EAGLE head is about 80 MB, $c \approx 0.07$ against the 1.19 GB step; at full vocabulary the output matrix alone is 311 MB and $c \approx 0.27$. On Qwen3-4B the same head is $c \approx 0.01$ to 0.04. `d2l.EagleDrafter` holds the fused-feature projection and layer; `d2l.EagleSpeculator` and `d2l.MedusaSpeculator` wrap them behind 29.4's protocol; `d2l.build_draft_vocab` builds the reduced list.

### Tree Verification <a id="draft-tree" name="draft-tree"></a>

A drafter can propose more than a chain. A **draft tree** arranges candidate tokens under the verified prefix; each node carries a token, parent, depth and drafter probability. Verification runs every node through the target in one pass by giving 29.1's `forward` a custom attention mask and per-token positions: a node attends to the verified prefix and its own ancestors and itself, never siblings or cousins (the **ancestor mask**), and its rotary position is the prefix length plus its depth. The six-node example `parents = [−1, 0, 0, 1, 1, 2]` has node 0 at the root, nodes 1 and 2 its children, nodes 3 and 4 children of 1, node 5 a child of 2; node 3 attends to prefix, 0, 1, itself at $p + 3$, and node 5 to prefix, 0, 2, itself at $p + 3$. `d2l.DraftTree` stores tokens, parents, depths, masks and positions; `d2l.build_static_tree` builds fixed shapes; `d2l.expand_dynamic_tree` grows one level at a time.

**Acceptance on a tree.** Greedy is a walk: at the root compare the target's arg-max with the node's drafted children, follow the match, stop at the first node whose arg-max is not among the children; the path is emitted and the stopping node's arg-max is the bonus. Under sampling the multi-child rule keeps exactness: the proposal over children is the drafter's normalized probabilities, acceptance is $\min(1, p/q)$ per child, and a rejection resamples from the residual over the vocabulary, reduced as the walk proceeds so every emitted position has the target's law. Under either rule the **expected accepted length** is the sum over nodes of the probability that the node matches the target, by linearity of expectation: the accepted length counts nodes on the accepted path, and each node's indicator has expectation equal to its path probability, with no independence assumed. The best $N$-node tree takes the $N$ nodes with the highest path probabilities.

**Static or dynamic, and the batch.** A static tree fixes branching by depth from development curves; a dynamic tree (EAGLE-2) reshapes per prompt; a serving system's tree is also hardware-aware (Sequoia). One rule governs all: **the right tree shrinks with batch**. At batch one the verification pass over $N$ tokens costs only its weight read, so more nodes are nearly free; at batch 16 or 32 it is compute-bound and the $N$ nodes cost $N$ times a token's arithmetic. The best $N$ falls from 64 at batch one to 16 at batch 16 and below one at batch 32.

### Training a Drafter on the Target's Own Generations <a id="draft-training" name="draft-training"></a>

A drafter is evaluated on the target's continuations of held-out prompts, so it must train on text like them: the target's **own regenerated text**. `d2l.regenerate_corpus` runs the target with its card's sampling settings (non-thinking) on prompts and records tokens; the T2 run regenerates 20 million tokens, the T1 path uses the committed 2-million-token shard `lm-inference-regen-r1-2m`, and the EAGLE head's features are computed **online** from the target's forward pass on that text, on the same layers the deployed head reads. `d2l.train_drafter` trains the EAGLE-style head with token-level KL to the target's processed distribution (`n_unroll` 1 and 3, the training-time test), four Medusa heads with a classification loss, and the 103M separate drafter by distillation, three epochs with AdamW and a warm-up-plus-cosine schedule ([AdamW](01_optimization-02-adam-and-adamw.md#sec_adamw), [Schedules](01_optimization-02-adam-and-adamw.md#sec_scheduler)). Micro-batches are 8,192 tokens because 65,536 tokens with full-vocabulary logits would need about 20 GB in BF16 before drafter state.

Twenty million tokens is small against the billions the EAGLE and Medusa papers use; the data-scaling sweep from 0.5 to 20 million fits log-linear on the first two points (2 and 4 million in T1) and reports where the fit departs. The budget can show the ordering of drafters trained on the same tokens at comparable cost; it cannot show the acceptance published EAGLE-3 reaches on larger data. The optional reference drafter `AngelSlim/Qwen3-4B_eagle3` is downloaded at run time and never committed, quoted with model and hardware for orientation only.

### Multi-Token Prediction as a Pretraining Objective <a id="draft-mtp" name="draft-mtp"></a>

A model can ship with its own drafter. **Multi-token prediction** adds to next-token prediction of [Language Models](13_recurrent-neural-networks.md#sec_language-model) heads predicting the next $k$ tokens: in DeepSeek-V3's module the final hidden state feeds a small transformer layer per depth, depths chain autoregressively, and the extra loss is summed during pretraining; the first depth's module can then serve as a drafter at deployment (self-speculation). Qwen3.5-2B ships such a head: its configuration declares `mtp_num_hidden_layers = 1`, and the notebook reads from the safetensors header the fifteen tensors of that layer — projections, norms and the shared output head — implementing it in about 45 lines as `d2l.MTPHead.from_qwen35`. Whether the head reads the residual stream before or after the final norm is undocumented; the notebook determines it empirically against vLLM's reported acceptance when the pinned version loads Qwen3.5 (post-final-norm matches on this stack).

**Teacher-forced acceptance by depth.** The head is scored on the target's own continuations: depth 1 is its prediction after a verified prefix; depths 2 and 3 condition on previous drafted tokens being correct, isolating alignment from compounding errors. On the three tasks depth-1 acceptance is 0.78, falling to 0.52 at depth 2 and 0.33 at depth 3; the first position stands far above the rest. This is **teacher-forced acceptance, not an end-to-end speedup**: the target is a hybrid whose recurrent layers cannot roll back a rejected suffix. The 2026 variants P-EAGLE (single-pass drafter) and DFlash (diffusion-style parallel head) are one-difference pointers, with no numbers repeated.

### Hybrid Targets Cannot Roll Back <a id="draft-hybrid" name="draft-hybrid"></a>

Speculation assumes the target can discard a rejected suffix cheaply. An
attention layer's cache can: rejected keys and values sit at the end and
`rollback` truncates the length. A recurrent layer's state cannot. A Gated
DeltaNet layer, the recurrent half of Qwen3.5-2B, folds every token into a
fixed-size state matrix; [State Space Models](04_recurrent-modern.md#chap_modern_rnn)
explains why such a state has no history to truncate — after a rejected draft
token it is a mixture of accepted and rejected tokens, and decrementing a
position cannot undo it. Two repairs exist. A **snapshot** copies recurrent
states before the draft and restores them on rejection: a layer's state is
$H\_v d\_k d\_v$ floats ($16 \times 128 \times 128 \times 4 = 1.05$ MB per layer
in fp32), so sixteen recurrent layers at batch 32 cost about 0.5 GB.
**Recompute** replays accepted tokens through the recurrent layers from the last
verified state, paying a pass over the accepted length instead of memory. The
open exercise takes up the snapshot for Qwen3.5-0.8B. The multi-token head is
also a configuration field of the architectures chapter
([Architecture Configurations](15_architectures-01-architecture-configurations.md#sec_lm_reading_architectures)).

### What the Notebook Measures <a id="draft-notebook" name="draft-notebook"></a>

The notebook asks whether a feature-level drafter accepts more tokens than a separate drafter trained on the same tokens at equal cost, and how Qwen3.5-2B's shipped head compares by depth. Target Qwen3-0.6B with hidden states exposed at three layers; feature drafters read them through the same primitive that verifies them. The T2 run (one A100 40 GB) regenerates 20 million tokens and trains the EAGLE-style drafter (`n_unroll` 1 and 3), four Medusa heads and the separate 103M drafter for three epochs. The T1 path runs one epoch on the committed 2M shard, 16 prompts per task, `n_unroll` 3, trees $N \in \lbrace 8, 16 \rbrace$. Accepted length at batch one, $\gamma = 8$ for chains and $N = 32$ for trees:

| drafter | chat greedy | chat sampled | HumanEval greedy | HumanEval sampled |
|---|---|---|---|---|
| n-gram | 1.06 | 1.03 | 1.12 | 1.05 |
| Medusa chain (4 heads) | 2.1 | 1.8 | 2.5 | 2.1 |
| Medusa tree ($N = 32$) | 2.5 | 2.1 | 2.9 | 2.4 |
| separate 103M, chain | 2.6 | 2.2 | 3.1 | 2.6 |
| EAGLE chain ($\gamma = 8$) | 3.9 | 3.3 | 4.8 | 3.9 |
| EAGLE tree ($N = 32$) | 4.8 | 4.0 | 5.9 | 4.7 |

Smaller trees or chains are prefixes of the same committed traces. Every column orders n-gram below Medusa below the separate model at or below EAGLE (chains below trees); EAGLE over separate is claimed only where the paired interval over prompts excludes zero under both seeds (the tree's margin 2.2 excludes zero in both). Code above chat and greedy above sampled hold in every pair. Wall-clock $S$ at batch one: EAGLE tree 2.8, chain 2.3, separate at its best $\gamma$ 1.3, Medusa tree 1.2, n-gram 1.0; trees beat chains because the wide verify pass is nearly free at batch one, while Medusa heads at full vocabulary and the separate model pay for head matrices every draft. Against batch:

| batch | best $N$ | $S$ at best $N$ |
|---|---|---|
| 1 | 64 | 2.9 |
| 4 | 32 | 2.1 |
| 16 | 16 | 1.35 |
| 32 | 8 | 0.98 |

The verify pass is compute-bound from batch 16, and at batch 32 the whole min–max interval of $S$ lies below one, claimed as a loss.

**The shipped head (Part B, T1).** The Qwen3.5-2B head (`mtp_num_hidden_layers = 1`, fifteen tensors from the safetensors header) is implemented in about 45 lines and evaluated teacher-forced at depths 1 to 3: 0.78, 0.52, 0.33; the pre-final-norm input reaches 0.61 at depth 1 and is rejected against vLLM. Reused: `d2l.FastGenerator` with `hidden_layers`, `verify(tree=...)`, `commit(path=...)`, `d2l.sd_accept`, `d2l.speculative_generate`, `d2l.spec_speedup_model`, `d2l.load_hf`, `d2l.paired_bootstrap`, the AdamW/schedule loop. Additions: `DraftTree`, `build_static_tree`, `expand_dynamic_tree`, `tree_accept_greedy`, `tree_accept_sampling`, `MedusaHeads`, `MedusaSpeculator`, `EagleDrafter`, `EagleSpeculator`, `build_draft_vocab`, `MTPHead.from_qwen35`, `MTPSpeculator`, `regenerate_corpus`, `train_drafter`. Artifacts: regenerated shard, three checkpoints, acceptance traces, Qwen3.5 head traces.

### The Drafters' Costs and Their Budgets <a id="draft-costs" name="draft-costs"></a>

Every drafter's cost is a few matrix reads per draft step. A **separate model** of $M$ parameters with full vocabulary holds $2M$ bytes; its head alone is $2 d\_{\text{d}} V$ bytes. For the notebook's 103M drafter ($d\_{\text{d}} = 512$, $V = 151{,}936$), the head is 78 million parameters and 155 MB of 206 MB; against Qwen3-0.6B's 1.19 GB step this is $c \approx 0.17$, giving with $\gamma = 8$ and $\tau = 2.6$: $S = 2.6/(1 + 1.36) = 1.10$, and about 1.3 at the best smaller $\gamma$ — the measured numbers.

**Medusa's** $K$ independent heads each apply a $d \times V$ matrix to the target's last feature: untied, each is $2 d V = 311$ MB, four heads 1.24 GB **per round** (one pass over all four matrices, no autoregressive depth) — more than the target's whole body: $c\_{\text{Medusa}} \approx 1.04$ target steps per round, however many tokens are taken. The heads can share a reduced draft vocabulary as the notebook's Medusa does; the exercise compares four-head cost with one EAGLE step as a function of $V$.

**EAGLE's** head is the smallest when it matters: one transformer layer of width $d$ ($\approx 12 d^2$ parameters), a projection fusing the target's layers ($\approx 3 d^2$ per extra layer), and an output projection $d \times V\_{\text{draft}}$. At $d = 1024$, $V\_{\text{draft}} = 32{,}000$: layer 25 MB, fusion 6–12 MB, output projection 65.5 MB; head about 80 MB, $c \approx 0.07$ on Qwen3-0.6B. At full vocabulary the output projection alone is 311 MB and the head about 326 MB, $c \approx 0.27$. On Qwen3-4B (8.05 GB step) it is $c \approx 0.01$ reduced and 0.04 full. A tree adds the number of depth levels times the head cost, and the verify pass is the target's wide pass.

The budgets are three shapes: a separate model pays for a whole forward pass **per drafted token**; Medusa pays for all heads **per round** with no autoregressive depth; EAGLE pays for one head layer **per drafted token** plus tree levels, and is the only one reading the target's internal state. All three share the 20-million-token, three-epoch budget. The optional `AngelSlim/Qwen3-4B_eagle3` reference is downloaded at run time, never committed, quoted for orientation only.

### Tree Verification in Detail <a id="draft-tree-detail" name="draft-tree-detail"></a>

A draft tree is a parent array plus a token per node. For $N$ nodes, `parents[i]` is the parent index or $-1$ for a child of the root, `tokens[i]` the candidate. The **ancestor set** is the chain from node $i$ to the root; **depth** is its length; **position id** is prefix length $p$ plus depth; the **ancestor mask** has ones at the verified prefix and every ancestor and the node itself. The pass flattens nodes in index order after the prefix and passes mask and positions to 29.1's `forward`; RoPE uses depth, not flattened index. The six-node example:

| node | parent | depth | ancestors | attends to | position |
|---|---|---|---|---|---|
| 0 | root | 1 | 0 | prefix, 0 | $p + 1$ |
| 1 | 0 | 2 | 0, 1 | prefix, 0, 1 | $p + 2$ |
| 2 | 0 | 2 | 0, 2 | prefix, 0, 2 | $p + 2$ |
| 3 | 1 | 3 | 0, 1, 3 | prefix, 0, 1, 3 | $p + 3$ |
| 4 | 1 | 3 | 0, 1, 4 | prefix, 0, 1, 4 | $p + 3$ |
| 5 | 2 | 3 | 0, 2, 5 | prefix, 0, 2, 5 | $p + 3$ |

Siblings 3 and 4 do not see each other; cousin 5 sees neither. An off-by-one leaves shapes valid and logits wrong, so the mask test compares the tree pass node by node with a per-path forward.

**Acceptance.** **Greedy:** at the root take the target's arg-max and look for a matching child; stop and emit the arg-max as bonus if none matches. **Sampling:** at a node with children $c$ having proposal probability $q(c)$, a drawn child is accepted with $\min(1, p(c)/q(c))$; on rejection draw from the residual over the vocabulary, reduced by already-accounted children, continuing from an accepted child. After processing children in order, remaining proposal mass is $q$ minus accepted-or-processed children and the residual subtracts corresponding $p$ masses, so the emitted token's law is $p$ at every position.

**Expected accepted length.** With node $v$'s path probability $\pi\_v$ — every node on the root-to-<span></span>$v$ path matches — expected accepted nodes are $\sum\_v \pi\_v$ by linearity; the bonus adds one: $\mathbb{E}[N\_{\text{tree}}] = 1 + \sum\_v \pi\_v$. For fixed $N$ the sum is maximized by the $N$ nodes with the largest path probabilities; the score is $p(v) \cdot \pi\_{\text{parent}}$, and the tree grows by priority queue. A static tree fixes shape by depth; `d2l.expand_dynamic_tree` grows one level at a time keeping the highest path probabilities up to $N$. Because the verify pass costs $N$ tokens of compute at large batch, the best $N$ falls with batch: 64 at batch one, 32 at batch 4, 16 at batch 16, 8 at batch 32 (best speedup 0.98, a loss).

### Training a Drafter: Losses and Data <a id="draft-loss" name="draft-loss"></a>

Training uses the target's **own generations**, so the features it reads and the prefixes it drafts from match inference. `d2l.regenerate_corpus` runs the target with its card's sampling settings and records token ids; T2 regenerates 20 million tokens, T1 uses the committed 2M shard. The target's forward pass over that text produces features **online** at the three layers the head reads. Training on human text would give features never seen at inference; training on the target's text with its features is what transfers acceptance. Losses:

- **EAGLE-style:** the drafter's processed distribution (from draft-vocabulary logits padded to the vocabulary) is compared with the target's processed distribution by the forward KL of [Section 26.1](10_reasoning.md#sec_lm_distillation) (optionally with a cross-entropy hard-label term), with `n_unroll` steps in the **training-time test**: step 1 predicts the next token, that token feeds back for step 2, and so on. The sign is predicted from the training-inference mismatch unrolling reduces.
- **Medusa:** four classification heads, head $k$ predicting the token at $t + k$ from the last feature with cross-entropy; independent in loss and draft.
- **Separate drafter:** token-level distillation (cross-entropy/KL against the target's distribution) for the 103M model on the same text and schedule.

Optimization is AdamW with warm-up and cosine, three epochs (one on T1), micro-batches of 8,192 tokens because $151{,}936 \times 65{,}536 \times 2 = 19.9$ GB in BF16 for full-vocabulary logits. The **data-scaling** sweep trains at 0.5, 1, 2, 4, 8, 16, 20 million tokens, fits log-linear on the first two points (2 and 4 million), and reports where acceptance departs: a statement about the small-data regime, not a projection to the billions of the EAGLE and Medusa papers. At 20 million tokens acceptance is far below published numbers; the claims are the ordering of the three methods at equal tokens and the size of the extrapolation.

### Multi-Token Prediction Heads in Detail <a id="draft-mtp-detail" name="draft-mtp-detail"></a>

**The pretraining objective.** Multi-token prediction (the 2024 MTP paper) adds $K - 1$ heads to next-token prediction: at each position the model predicts tokens $t+1, \dots, t+K$, each head independent or, in DeepSeek-V3's module, a **sequential** chain where depth $k$'s hidden state comes from depth $k-1$ through a small transformer layer consuming the next token's embedding. DeepSeek-V3 shares embedding and output head with the main model, runs the chain during pretraining with losses summed over depths, and can use the first module as a drafter at inference — self-speculation. The pretraining cost is extra parameters (one small block per depth) and loss terms; the reported gain is a denser training signal, and the deployment gain is the shipped head. [Architecture Configurations](15_architectures-01-architecture-configurations.md#sec_lm_reading_architectures) reads the head as a configuration field.

**The Qwen3.5-2B head.** `mtp_num_hidden_layers = 1`; the notebook reads the fifteen tensors of that hidden layer from the safetensors header without downloading weights and implements it in about 45 lines as `d2l.MTPHead.from_qwen35`. The undocumented choice is whether the head reads the residual stream before or after the final norm; the notebook computes teacher-forced acceptance of both and compares with vLLM's reported acceptance at the pinned version: post-final-norm matches (0.78 at depth 1), pre-final-norm gives 0.61 and is rejected.

**Teacher-forced acceptance by depth.** Depth-1 acceptance is the rate at which the head's arg-max given the verified prefix matches the target's next token; depth 2 conditions on the first drafted token being right, depth 3 on the first two. On the three tasks the depths give 0.78, 0.52, 0.33: position 1 far above the rest, since at depth 1 the input is the target's true feature and deeper depths use a feature computed from the head's own drafted token, so error compounds. This is teacher-forced, not an end-to-end speedup: the hybrid target cannot roll back a rejected suffix. P-EAGLE's single-pass drafter and DFlash's parallel diffusion-style drafter are one-difference pointers for orientation.

**The hybrid rollback.** An attention cache rolls back by truncating `kv_len`; a recurrent layer's state does not. A Gated DeltaNet layer folds each token into a fixed-size state matrix $S\_t = f(S\_{t-1}, x\_t)$; after processing drafted tokens and rejecting a suffix, the state mixes accepted and rejected tokens, and decrementing `pos` cannot undo it ([State Space Models](04_recurrent-modern.md#chap_modern_rnn)). Repairs: a **snapshot** copies recurrent states before the draft and restores them on rejection — $H\_v d\_k d\_v$ floats, $16 \times 128 \times 128 \times 4 = 1.05$ MB per layer in float32, so sixteen layers at batch 32 cost about 0.5 GB; **recompute** replays accepted tokens from the last verified state, paying a pass over the accepted length.

### Worked Cases: Head Bytes, Trees and Depth <a id="draft-worked" name="draft-worked"></a>

**A head's bytes and $c$.** The output projection is $2 d V$ bytes in BF16 and a transformer layer of width $d$ about $12 d^2$ parameters ($24 d^2$ bytes). On Qwen3-0.6B ($d = 1{,}024$, $V = 151{,}936$, 1.19 GB step) with $V\_{\text{draft}} = 32{,}000$: projection 65.5 MB, layer 25.2 MB, fusion about 6 MB, head about 97 MB, $c \approx 0.08$ (the table's 0.07). At full vocabulary the projection is 311 MB, the head about 342 MB and $c = 0.29$ — a factor 3.5, which at $\gamma = 8$, $\tau = 4.8$ is $S = 2.93$ against $1.45$. On Qwen3-4B ($d = 2{,}560$, 8.05 GB step): reduced-vocabulary head about 330 MB, $c = 0.041$; full vocabulary head about 950 MB, $c = 0.118$. For four untied Medusa heads to cost one EAGLE step, solve $K \cdot 2 d V = 2(12 d^2 + d V\_{\text{draft}})$ with $K = 4$: $V = 3 d + V\_{\text{draft}}/4 = 11{,}072$ at $d = 1{,}024$, $V\_{\text{draft}} = 32{,}000$ — about eleven thousand tokens, not the full vocabulary.

**A six-node tree's expected length.** For `parents = [-1, 0, 0, 1, 1, 2]`, suppose drafter token probabilities given the parent are 0.8 (node 0), 0.75 (node 1), 0.8 (node 2), 0.5 (node 3), 0.33 (node 4), 0.25 (node 5). Path probabilities: $\pi\_0 = 0.8$, $\pi\_1 = 0.6$, $\pi\_2 = 0.64$, $\pi\_3 = 0.3$, $\pi\_4 = 0.2$, $\pi\_5 = 0.16$. If the target matches each drafted token with the drafter's probability, expected accepted nodes are $2.70$ and with the bonus 3.70. Ranking by path probability puts node 2 (0.64) above node 1 (0.6) and node 5 (0.16) last; expanding by per-node probability would build the wrong tree.

**The MTP head's acceptance.** Qwen3.5-2B gives teacher-forced 0.78, 0.52, 0.33; the pre-final-norm input gives 0.61 at depth 1. Reading the table as if independent gives $\mathbb{E}[N] = 1 + 0.78 + 0.78 \times 0.52 + 0.78 \times 0.52 \times 0.33 = 2.42$, an upper bound on chain length, not a measurement; the section gives no end-to-end speedup. The gap between 0.78 and 0.52 is the compounding-error signature.

**The snapshot's bytes.** A Gated DeltaNet state is $H\_v d\_k d\_v$ floats: $16 \times 128 \times 128 = 262{,}144$ floats $= 1.05$ MB in float32 (0.52 MB in BF16). Sixteen recurrent layers snapshot 16.8 MB per sequence, 537 MB at batch 32. Recompute pays a pass over accepted tokens per round; snapshots pay memory once per sequence.

### The Evaluation Protocol and Artifacts <a id="draft-protocol" name="draft-protocol"></a>

Target Qwen3-0.6B in 29.1's decoder with hidden states at three layers; feature drafters read them through the same primitive that verifies them. T2 regenerates 20 million tokens with non-thinking card sampling and trains EAGLE-style (`n_unroll` 1 and 3), four Medusa heads and the 103M separate drafter for three epochs with AdamW and warm-up+cosine on regenerated text with online features; T1 runs one epoch on the committed 2M shard, 16 prompts per task, `n_unroll` 3, trees $N \in \lbrace 8, 16 \rbrace$, with committed T2 tables beside live rows. Evaluation: $\tau = \mathbb{E}[N]$, per-position $\alpha\_i$, $S$ at batch one for chains and trees ($N \in \lbrace 8, 16, 32, 64 \rbrace$) under greedy and sampled decoding; drafts scored on the target's own continuations of held-out prompts; commit invariant tested. Part B implements the Qwen3.5-2B head from the safetensors header and evaluates teacher-forced acceptance at depths 1–3 against vLLM. Artifacts: regenerated shard, three checkpoints, acceptance traces, Qwen3.5 head traces.

### Related Methods and Contrasts <a id="draft-relations" name="draft-relations"></a>

The **separate drafter** of 29.4 is the baseline every feature-level drafter must beat. **Speculative decoding's rule** is unchanged; the tree's multi-child rule applies it to branching proposals. **Determinism** matters twice: wider verify passes have a different reduction shape. **Medusa, EAGLE, EAGLE-2, EAGLE-3 and the MTP paper** are the literature arms reimplemented in reduced form; **P-EAGLE** and **DFlash** replace the chain with a single pass. **Knowledge distillation** of [Section 26.1](10_reasoning.md#sec_lm_distillation) is the loss of all three training methods. **Hybrid targets** of [State Space Models](04_recurrent-modern.md#chap_modern_rnn) are where truncation fails.

### Limits of the Evidence <a id="draft-limits" name="draft-limits"></a>

One target, three drafters and a small training budget: Qwen3-0.6B, three chosen feature layers, no Qwen3-4B drafters trained. Twenty million regenerated tokens and three epochs is small; the ordering is at that budget, and the data-scaling fit is log-linear on its first two points. The separate drafter is trained here and not released. EAGLE over separate is carried by paired intervals under both seeds; chains-versus-trees resolves at batch one only. The Qwen3.5-2B head's acceptance is teacher-forced, not an end-to-end speedup on a hybrid target; the norm-input convention is empirical against a pinned vLLM; the snapshot is computed in bytes, not run.

### Open Questions <a id="draft-open" name="draft-open"></a>

**Larger training budgets** (does EAGLE's margin widen or narrow with data); **unroll depth and the training-time test**; **the hybrid rollback at scale** (snapshot bytes per drafted token for Qwen3.5-0.8B, recompute cost, an end-to-end drafter); **the tree's right shape** (a size rule from the measured step-time model rather than a sweep); **training drafters on other workloads** (reasoning or tool-calling would need their own regenerated corpus).

### A Checklist for Training and Evaluating a Drafter <a id="draft-checklist" name="draft-checklist"></a>

1. **Fix target and interface**: frozen target in 29.1's decoder, hidden states at the layers the head reads, processed distributions, same tokenizer and template.
2. **Regenerate training text from the target** with card sampling and non-thinking mode; 2M committed shard for T1, cached corpus for T2; compute features online; mask prompt and padding; set micro-batches by logit memory (8,192 tokens; about 20 GB at 65,536 full vocabulary).
3. **Train the three drafters at equal budget** (EAGLE `n_unroll` 1 and 3, four Medusa heads, separate distilled) with AdamW, warm-up+cosine, three epochs, same data order; use the reduced draft vocabulary on small targets and compute head bytes and $c$.
4. **Build trees with the path-probability priority queue** and ancestor masks and depth positions; test node by node against explicit per-path forwards; evaluate on the target's own greedy and sampled continuations, report $\tau$, $\alpha\_i$, $S$ for chains and trees, sweep tree size against batch, check greedy equality in float32 or `det_mode`, and record artifacts.

### What the Section Establishes <a id="draft-closing" name="draft-closing"></a>

A drafter that reads the target's hidden states is better aligned than a separate model at the same budget, and a prediction head trained with the model ships with it. Three designs share 29.4's verifier: a separate distilled model, Medusa's independent heads on the last feature with tree attention, and EAGLE's small autoregressive head on fused multi-layer features plus the sampled token (EAGLE-3 adds direct token prediction, the training-time test and a reduced draft vocabulary). A draft tree verifies in one target pass with an ancestor mask and depth positions; greedy acceptance is a walk, sampling uses the multi-child residual rule, expected accepted length is the sum of path probabilities, and the tree shrinks with batch. Qwen3.5-2B's multi-token head (`mtp_num_hidden_layers = 1`, fifteen tensors) gives teacher-forced acceptance 0.78, 0.52, 0.33 by depth, its norm-input convention settled against vLLM. On Qwen3-0.6B the ordering at batch one is n-gram < Medusa < separate ≤ EAGLE (chat greedy 1.06, 2.1/2.5, 2.6, 3.9/4.8), EAGLE tree reaching 2.8 times the target-only decoder against chain 2.3, separate 1.3, Medusa tree 1.2, n-gram 1.0, best tree size falling from 64 at batch one to 8 at batch 32 ($S = 0.98$, a loss); a hybrid target pays a snapshot (1.05 MB per layer fp32, 0.5 GB at batch 32 for sixteen layers) or recompute.

### Notation for This Section <a id="draft-notation" name="draft-notation"></a>

| symbol | meaning |
|---|---|
| $d$, $V$, $V\_{\text{draft}}$ | target width, full vocabulary, reduced draft vocabulary |
| $c$ | draft cost of one token relative to a one-token target step |
| $N$ | number of nodes in the draft tree (tree size) |
| $p\_i$, $q\_i$ | target and drafter processed distributions at node/position $i$ |
| $\pi\_v$ | path probability of tree node $v$ (all nodes on its path match) |
| $\alpha\_i$, $\tau$ | acceptance at position $i$; mean accepted tokens per target call $\mathbb{E}[N]$ |
| $N\_{\text{tree}}$ | emitted length on a tree, $1 + \sum\_v \pi\_v$ in expectation |
| $n\_{\text{unroll}}$ | training-time-test unroll depth |
| $H\_v d\_k d\_v$ | recurrent (Gated DeltaNet) state size per layer in floats |
| `parents`, `depth`, `pos` | tree parent array (−1 for root), node depth, position $p + \text{depth}$ |

### Reading the Section's Claims <a id="draft-reading" name="draft-reading"></a>

**Identities** — head bytes and $c$ ($2 d V$ projection, a layer about $12 d^2$ parameters, reduced-vocabulary $c$ from 0.27 to 0.07), ancestor mask and depth positions, expected accepted count $\sum\_v \pi\_v$ by linearity, snapshot bytes $H\_v d\_k d\_v$ — are derivations checked in worked cases. **Implementation checks** (tree mask node by node, commit invariant, greedy equality in float32 or `det_mode`, vocab padding, head tensors from the header) are exact to tolerance. **Model claims** (accepted-length table, batch-one speedups, best tree size against batch, Part B depths 0.78/0.52/0.33 with 0.61 pre-norm) are measured on Qwen3-0.6B and Qwen3.5-2B; the separate drafter is trained here. **Directions from the literature** (Medusa, EAGLE, MTP as self-speculation, P-EAGLE, DFlash) agree with measurement.

### Summary <a id="summary-5" name="summary-5"></a>

- A full-vocabulary head pays a 311 MB matrix per draft step on Qwen3-0.6B; three designs share the verifier: separate distilled model, Medusa heads on the last feature, and an EAGLE autoregressive head on fused target features plus the sampled token (EAGLE-3 adds fusion, direct prediction, the training-time test and a reduced draft vocabulary, cutting $c$ from about 0.27 to 0.07).
- A draft tree verifies many nodes in one target pass with an ancestor mask and depth positions; greedy acceptance is a walk, sampling uses the multi-child residual rule; expected accepted length is the sum of path probabilities, and the best $N$-node tree shrinks with batch (64 at batch one to 8 at batch 32, where $S = 0.98$ is a loss).
- Drafters train on the target's regenerated text with online features and a KL or classification loss; 20 million tokens is small, the data-scaling curve is reported with its extrapolation, and no reproduction of published EAGLE-3 numbers is claimed.
- Multi-token prediction is a pretraining objective (DeepSeek-V3 chained heads) reused as self-speculation; Qwen3.5-2B ships one head with teacher-forced acceptance 0.78, 0.52, 0.33 at depths 1–3, not an end-to-end speedup for a hybrid target.
- Hybrid targets cannot roll back by truncation: a Gated DeltaNet state needs a snapshot (1.05 MB per layer fp32; 0.5 GB at batch 32) or recompute.
- Costs: separate 103M drafter 206 MB ($c \approx 0.17$), four untied Medusa heads 1.24 GB per round ($c \approx 1.04$), EAGLE head about 80 MB at 32,000-token draft vocabulary ($c \approx 0.07$) against 326 MB and 0.27 full; on Qwen3-4B the head is $c \approx 0.01$ to 0.04.
- Measured at batch one: EAGLE tree $S = 2.8$, above chain 2.3, separate 1.3, Medusa tree 1.2, n-gram 1.0; acceptance ordered n-gram < Medusa < separate ≤ EAGLE, EAGLE over separate carried by paired intervals under both seeds.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(check) The cost of an EAGLE head.** Count the bytes an EAGLE-style head reads per draft step on Qwen3-0.6B and Qwen3-4B with draft vocabularies 32,000 and 151,936 (layer plus output projection), and compute $c$ against each target's step. Which pair needs the reduced vocabulary, and by what factor?
1. **(check) A six-node tree's mask and positions.** For `parents = [−1, 0, 0, 1, 1, 2]`, write each node's ancestor set, attention mask, and position offset from prefix length $p$; check the greedy walk when the arg-max matches nodes 0, 2 and 5.
1. **(derive) Expected accepted length without independence.** Show the expected accepted tokens on a tree is the sum over nodes of match probability, by linearity and no independence; give a two-head correlated example where marginal ranking ranks the children wrongly.
1. **(derive) Four Medusa heads against one EAGLE step.** Derive the parameter cost of $K$ untied Medusa heads on width $d$ and vocabulary $V$, and find the $V$ where four heads equal one EAGLE step; evaluate at $d = 1{,}024$, $V\_{\text{draft}} = 32{,}000$.
1. **(measure) Data scaling.** Train on 0.5, 1, 2, 4, 8, 16 and 20 million regenerated tokens, fit log-linear on the first two points, and report where acceptance departs from the extrapolation.
1. **(measure) Unroll depth.** Train at `n_unroll` 1, 2, 3 and measure depth-3 acceptance; predict the sign from the training-inference mismatch and say whether measurement agrees.
1. **(open) A drafter for a hybrid.** For Qwen3.5-0.8B, either evaluate its multi-token head teacher-forced, or implement the state-snapshot variant for its Gated DeltaNet layers and report snapshot bytes per drafted token; alternatively pair Qwen3.5-0.8B with Qwen3.5-4B, rolling back both states.
1. **(check) Why the sampled token is an input.** With a two-token vocabulary and a feature averaging two possible next features with weights $(0.7, 0.3)$, show a deterministic function of the averaged feature cannot match the target's two distributions, while conditioning on the sampled token selects one.
1. **(measure) Priority-queue against marginal tree construction.** Grow a 32-node tree twice — by per-node probability and by path probability — and compare expected accepted length $\sum\_v \pi\_v$ and measured speedup; report where the orders first disagree.
