## Continuous Batching and Chunked Prefill <a id="sec_lm_continuous_batching" name="sec_lm_continuous_batching"></a>

The reader runs 13.1's static batch of eight on mixed-length requests. The
opening cell prints the slot utilization — useful token-steps over $B$ times
steps — and the result sits near two fifths: for a batch whose lengths differ
by a factor of four, more than half of the slot-steps hold nothing while the
batch waits for its longest member. The cell then adds one long prompt,
1,500 tokens, in the middle of the run and prints the largest gap between
consecutive tokens that the other seven requests saw: a gap of about eleven
milliseconds against a decode step of about one and a half, because the whole
batch stopped decoding while the prompt was prefilled. How can slots be filled
as they free, and how can a long prompt be taken without stalling the batch?
What does the engine do between two GPU steps? The first two questions are
answered by scheduling per iteration and chunking prefill under a token budget;
the third leads to the CPU work that decides whether the GPU ever sees the
next step on time.

### Iteration-Level Scheduling <a id="cb-iteration" name="cb-iteration"></a>

The static batch of [Workloads and Service Objectives](24_chapter_lm-13-serving-01-workloads-and-service-objectives.md#sec_lm_serving_workloads)
admits $B$ requests, prefills them together, and decodes all $B$ rows until
every row has finished; only then does the next batch form. Its cost is a
formation wait before the batch starts and a barrier at the end: the slot of a
request that finishes after ten tokens sits idle until the request that
finishes after eighty tokens retires. Let the requests of a batch have output
lengths $n\_1, \dots, n\_B$ and let the batch run for $\max\_i n\_i$ decode
steps. The useful token-steps are $\sum\_i n\_i$ and the slot-steps paid are
$B \max\_i n\_i$, so the slot utilization of a batch is

$$U\_{\text{static}} = \frac{\sum\_i n\_i}{B \max\_i n\_i},$$

whose average over batches of independent lengths is
$\mathbb{E}[n]/\mathbb{E}[\max\_B n]$. For exponential lengths
$\mathbb{E}[\max\_B n] = H\_B \mathbb{E}[n]$ with $H\_B$ the $B$-th harmonic
number, so the average utilization is $1/H\_B$: 0.62 at $B = 2$, 0.37 at
$B = 8$, and falling like $1/\ln B$ as the batch grows. The smallest case is
four requests of 10, 20, 40 and 80 output tokens in a static batch of four:
the useful token-steps are $10 + 20 + 40 + 80 = 150$ against
$4 \times 80 = 320$ paid, a utilization of 46.9% and 53.1% of the slot-steps
idle. The idle slot-steps are not free: they are memory bandwidth and weights
read for rows that are padding.

Iteration-level scheduling removes both waits by making the unit of scheduling
the step rather than the request. An **iteration** is one engine step: a
forward pass over the rows that are active at this step, followed by the
sampling and bookkeeping that choose each row's next token and decide which
requests leave. Between two steps the scheduler may retire any number of
requests — the ones whose output reached its end-of-sequence token or its
length limit — and admit any number of waiting requests into the slots they
free. A slot is a place for one request's state, one slice of the cache and
one position counter; it is reused by the next request the step it is freed,
not when the slowest request of its batch finishes. The resulting engine looks
like a constant-size batch only when every request is long, which is why the
name **continuous batching** describes a utilization property of the workload
and not a bigger batch. A trace with equal-length outputs has nothing to gain
from continuous batching; the trace with outputs of 10 to 80 tokens has 53%
of its static slot-steps to recover.

There is a second half to the change, and it is what makes one forward pass
serve a mixed batch. In the model, every operator before attention —
embeddings, the layer norms, the query/key/value and output projections, the
rotary rotation, the gated feed-forward block, the final norm and the output
head — acts on each token independently: token $t$ of row $r$ has no
interaction with token $t'$ of row $r'$, so all $T$ tokens of a step can be
laid out as one flat matrix of shape $[T, d]$ and passed through those
operators in one call. Only two operators care which sequence a token belongs
to: the cache write knows each token's slot and absolute position, and
attention knows which keys each query may see. This is the **ragged forward**:
one call through the weights for the flattened tokens, and then per-sequence
attention whose rows are grouped by the sequence they belong to. Orca called
the same idea **selective batching** — batch the non-attention operators, run
attention per request — and it is the separation of concerns that lets decode
rows and prefill chunks share a step without padding one to the length of the
other.

### The Ragged Forward <a id="cb-ragged" name="cb-ragged"></a>

The primitive a ragged step needs is a token layout and a small set of index
arrays. `d2l.StepBatch` is the step's description: the flat token ids of length
$T$; the absolute position of every token, which the rotary embedding reads;
the slot id of every token; the sequence id, used by attention to separate the
rows; and the segment boundaries that say which tokens are a decode row (one
token at position `kv_len`) and which are a prefill chunk (tokens at positions
`n_computed` to `n_computed + c - 1`). The scheduler builds one `StepBatch` per
iteration from its running and admitted requests, `d2l.RaggedLM.forward(step)`
runs it, and the model returns one logit row per token. Every decode row's
token is its next input token; every chunk's logits are the chunk's
predictions, all of them computed in this forward pass even though only the
last chunk token will feed the next decode row. The cache writes use the same
arrays: token $t$ with slot `slot_ids[t]` and position `positions[t]` writes its
key and value into column `positions[t]` of that slot's slab.

The cached forward of [The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-cached-forward)
is the special case of one row and one token; the ragged forward removes its
one-token restriction. For a query at absolute position $q\_\text{pos}$ in slot
$s$, the keys it may see are those in slot $s$ at absolute columns
$j \le q\_\text{pos}$ — the already-cached prefix, from column 0 through
`kv_len - 1` of the slot, plus the chunk's own positions up to and including
the query's own offset. A decode row has $q\_\text{pos} = \text{kv\_len}$ and
sees every key the slot holds: the cached prefix and its own new key. A chunk of
$c$ tokens starting after $n\_\text{computed}$ cached tokens has query $t$ at
$q\_\text{pos} = n\_\text{computed} + t$ and sees the cached prefix and its
own chunk columns up to $n\_\text{computed} + t$. The mask for the two cases is
one rule, `key_idx <= q_pos`, with the key's slot checked against the query's
slot; [The Ragged Mask and Rotary Positions](#cb-mask) writes the two mask
shapes out and explains why the usual square causal mask is wrong for a chunk
appended to a cache.

The attention implementation is two calls per layer. The decode rows have one
query each against a cache of length `kv_len`, so their attention is a
single-query pass over the slab; the chunk rows have $c$ queries each against
the cached prefix plus the chunk, padded to the longest chunk, so theirs is a
short multi-query pass. The two calls are cheap to separate because attention
reads no weights (the projections already ran once over the flat tokens), so
splitting attention does not read the weights twice. The alternative, one
padded call that gives every decode row the chunk's query length and pads the
chunk to the longest decode row's cache, was kept as the two-call comparison
arm of the notebook's step-time sweep: it reads the same weights, but the
padding multiplies the decode rows' cache reads and the chunk's query rows by
the longest shape. The exactness claim is the one the online softmax of
[Section 10.5](16_chapter_attention-02-positional-information.md#eq_online-softmax)
makes: a chunk's attention over the cached prefix plus its own columns equals
the corresponding rows of a full causal attention over the sequence. The
notebook checks it before any timing, in float32 with TF32 off, at chunk sizes
1, 7, 64 and 512 and on a mixed step of two decode rows and one chunk, against
the full-sequence forward at every position, with `atol = rtol = 1e-4`. In
BF16 the maximum logit difference and the top-1 agreement are reported without
a threshold, because the exactness claim belongs to the float path and the
BF16 gap is the subject of the deterministic-mode cell.

The ragged forward's cache contract is a small protocol, `d2l.KVManager`, and
the slot store `d2l.SlotKV` is its first implementation. `SlotKV` owns the
$32$ slots of $2{,}560$ tokens the notebook uses, a static slab per slot like
`d2l.StaticKVCache` of [A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#fast-cache),
and exposes each slot's valid length `kv_len`, its current `pos` and the
operations a step needs: read a slot's cache for attention, append the new
keys and values at the tokens' positions, and reset or free a slot when a
request retires. Paged memory replaces the static slab with blocks in
[Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv)
without changing the ragged forward's interface; prefix caching adds shared
blocks in
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching)
under the same protocol. The protocol is what keeps the model code untouched as
the cache's storage changes.

### The Scheduler's Step <a id="cb-scheduler" name="cb-scheduler"></a>

The scheduler is a loop that runs once per iteration, and its work fits in
four moves. The engine keeps two collections: the **running** requests, each
with a slot, a position and either an unfinished prefill or a decode row; and
the **waiting** queue of admitted requests that have not started. One iteration
of `d2l.ContinuousScheduler.step()` does the following.

1. **Decodes first.** Every running request whose prefill is finished
   contributes one decode token at its current position, provided a slot and
   the token budget can hold it. These rows are the ones with a latency
   contract; the token budget counts them before anything else is scheduled.
2. **Continue running prefills.** A running request whose prompt is not yet
   fully prefilled receives the next chunk of its prompt, up to the remaining
   token budget. A prefill chunk that does not fit in what remains is deferred
   whole rather than split further; the step schedules only whole chunks of a
   request that has already started.
3. **Admit while budget and cache room remain.** Requests at the head of the
   waiting queue are admitted into free slots as long as the number of running
   requests stays within `max_num_seqs`, the token budget has room for at least
   one token, and the cache has room for the tokens the admission would hold.
   An admitted request's prompt is prefilled in this step up to the remaining
   budget, or in chunks over later steps if the prompt is longer than what
   remains.
4. **Otherwise defer.** When the budget or the slot count or the cache room is
   exhausted, the remaining waiting requests stay queued for the next step. A
   step with unused budget and a non-empty queue is a scheduler bug, not a
   policy choice.

The scheduler asserts its invariants every step, and the assertions are the
part of the engine the tests check first. The tokens scheduled are the decode
rows plus the prefill chunks and their sum does not exceed the token budget;
the number of decode rows does not exceed `max_num_seqs`; no slot appears
twice in a step and every scheduled token's slot is a running request's slot;
no token is scheduled past its request's length limit; every request is in
exactly one of waiting, running or finished; a request that has finished
prefill contributes exactly one decode token, a request that has not finished
prefill contributes a chunk and not a decode token, and no request contributes
both in the same step. The engine enforces `max_num_seqs < token_budget`: if
the batch limit equaled or exceeded the token budget, decode rows would consume
the whole budget every step and a prefilled request could never receive a
token — prefill would starve while every decode runs. With the inequality
enforced, at least `token_budget - max_num_seqs` tokens are available to
prefill every step, and the exercise derives the bound: a prompt of $n$ tokens
finishes its prefill within $\lceil n / (B\_{\text{tok}} - S\_{\max}) \rceil$
steps and no decode starves.

The three policies of the notebook are a handful of lines in the same loop,
because they differ only in what the four moves admit. The **static** policy is
13.1's batch server: admit only when $B = 8$ requests are waiting, prefill
them whole, and decode all of them until every one finishes before admitting
again; it has no chunking and no per-step admission. The **prefill-first**
policy admits a new request as soon as a slot is free and prefills its whole
prompt up to a budget of 2,048 tokens in one step, then decodes it; a long
prompt may take several steps if it exceeds the budget, but no prompt is split
finer than that. The **chunked** policy admits under the same conditions but
gives every prompt a chunk of at most the remaining budget — budgets 64, 256
and 1,024 in the sweep — and spreads a long prompt over the decode steps its
chunks ride on. The policies share the running and waiting collections, the
step-batch builder and the assertions; the diff between them is the admission
condition and the chunk size, which is what lets the sweep compare them without
confounding the engine with the policy.

Two bookkeeping details in the loop become tests later. A request admitted
with `add(req, prefilled=True)` is the hook for a request whose prefix has
already been computed elsewhere: the scheduler skips its prefill and schedules
its first decode row at the request's `pos`, which is what the disaggregation
hand-off of
[Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
and the simulator of [Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#sec_lm_overload_scheduling)
use. Sampling randomness is tied to `(request, position)` with a per-request
generator rather than to a single global stream, so that preemption and
recompute in 13.5, which change the order and the steps in which a request is
served, change timing but not outputs; with a global stream, two runs of the
same request would draw different tokens whenever the schedule differed.

### The Token Budget and the Free Chunk <a id="cb-budget" name="cb-budget"></a>

The token budget is the scheduler's second resource after the slot count. It
caps the total tokens a single step may contain — decode rows plus prefill
chunk tokens — and it is the same quantity as vLLM's `--max-num-batched-tokens`
and SGLang's chunked-prefill budget. Why a budget helps follows from the two
roofs of the hardware chapter's [The Decode Step](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step):
a decode step with $n\_\text{dec}$ rows is memory-bound, reading the weights
once and each row's cache once, so its time is

$$t\_\text{dec} \approx \frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta} + t\_{\text{ovh}},$$

while the arithmetic it does is $2 N n\_\text{dec}$ operations against a card
whose ridge point $P/\beta$ is about 165 operations per byte for BF16 on the
RTX 4090 of this chapter, far above the one operation per byte a decode step
offers. Adding $c$ prefill tokens to the same step adds $2 N c$ operations and
almost no extra weight reads, because the weights are already read for the
decode rows. The step stays as long as the decode-only step while the arithmetic
term stays below the memory term:

$$\frac{2 N (n\_\text{dec} + c)}{P} \le \frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta}.$$

With weights counted in BF16 so $W = 2N$ bytes and the cache term set aside for
a moment, this reduces to $n\_\text{dec} + c \le P/\beta$, or

$$c \le c\_\text{free} = \frac{P}{\beta} - n\_\text{dec}.$$

For the RTX 4090's 165 TFLOP/s and 1 TB/s, $P/\beta = 165$ tokens and a decode
step of $n\_\text{dec} = 16$ rows absorbs about $c\_\text{free} = 149 \approx
150$ prefill tokens at no measureable cost. That is the **free chunk**: a
long prompt's chunk riding on the memory-bound decode step, turning decode's
idle arithmetic into prefill work. With the cache read counted in, the
condition is $n\_\text{dec} + c \le (P/\beta)(W + n\_\text{dec} L
k\_{\text{KV}})/(2N)$ and the free chunk grows with the context; the exercise
computes it at $L = 1{,}024$ and finds the context term dominates above about
650 tokens for 16 decode rows. The derivation's simple form is what the text
quotes, and [Deriving the Free Chunk and the Stall Rate](#cb-derivation)
writes both forms out.

Past the free chunk the step time grows with the compute term,
$2N(n\_\text{dec} + c)/P$, at about 0.007 ms per token for Qwen3-0.6B on this
card — the time to run one token through the weights at the card's arithmetic
rate. A budget chosen far above the free chunk therefore lengthens every decode
step by the arithmetic of the extra prefill tokens; a budget far below it
leaves free arithmetic unused and stretches the long prompts' prefill over many
more steps. The budget that holds a stalled-free inter-token latency under a
limit $T\_\text{slo}$ is obtained by setting the compute-bound step time equal
to the limit and solving for the chunk tokens:

$$c \le \frac{P}{2 N}\left(T\_\text{slo} - t\_{\text{ovh}}\right) - n\_\text{dec},$$

which is the scheduler's rule for choosing a budget from the objective and the
measured step, not from a fixed table. The notebook's sweep uses the fixed
budgets 64, 256 and 1,024 around the free chunk's order of magnitude and
reports the tail inter-token latency each one buys.

Unchunked, there is no free chunk and a prompt becomes a stall. If a prompt of
$n$ tokens is prefilled in one step, every running decode row waits for that
step's prefill time $t\_p(n) \approx 2 N n / P$ before its next token appears.
Arrivals at rate $\lambda$ make the fraction of time the server spends in such
stalls $\lambda t\_p(n)$ when prefills are served one at a time; a stall
fraction above 1% — the threshold the notebook uses — is reached at
$\lambda = 0.01 / t\_p(n)$. For the 1,500-token prompt at the card's rate
$t\_p \approx 10.8$ ms and the threshold is about 0.93 prompts per second:
above roughly one long prompt a second, an unchunked engine spends more than a
percent of its time stalling every decode row. A budget near the free chunk
replaces the whole-prompt stall with a chunk per step that the decode step
already had room for; the tail inter-token latency then moves from the stall
time of a typical prompt toward the decode step's own time.

### Between Two GPU Steps <a id="cb-between" name="cb-between"></a>

The GPU step is not the engine's only work. Between two forward passes the
engine must sample each decode row's next token from its logits, detokenize
the emitted tokens into text for the stream, compute the mask that a
structured-output constraint imposes on the next token, decide which requests
finished and which waiting requests to admit, build the next `StepBatch`, and
write the new tokens and positions into the cache. On a small model such as
Qwen3-0.6B a decode step of the ragged forward is a couple of milliseconds on
the GPU, and a Python loop that samples with a host read, detokenizes, walks
the scheduler and computes a grammar mask can take as long or longer on the
CPU; the GPU then finishes its step and sits idle until the host enqueues the
next one. The `What the Notebook Measures` cell of this section profiles the
steady-state window for the GPU-busy fraction and the five largest kernels,
and the gap between the busy fraction and one is the size of this CPU work.

The structured-output mask is the item worth a sentence because it looks
optional and is not. A grammar — a JSON schema, a regular expression, a
tool-call envelope — defines an automaton whose state advances with each
emitted token; at each step a mask over the vocabulary marks the tokens the
automaton allows next, and sampling is restricted to the marked tokens. That
is the constrained decoding of
[Structured Outputs and Constrained Decoding](24_chapter_lm-10-agents.md#sec_lm_structured_outputs)
restated in one sentence: a mask per step from the grammar state, and the
grammar automaton itself is that section's. Computed on the critical path, the
mask's construction and its transfer to the GPU are part of every step's
latency; engines overlap that work by computing the masks one step ahead on a
second thread — the state after the token sampled this step is known as soon
as the token is chosen, so next step's mask can be built while the GPU runs the
current step — and the same overlap removes the scheduler's own CPU time by
scheduling the next step asynchronously.

Two production patterns are named for the reader to look for when reading an
engine's code. **Asynchronous scheduling** in vLLM V1 overlaps the next
iteration's scheduler work with the current iteration's GPU step: the
scheduler prepares the next step's batch while the GPU executes the current
one, and the update from the output that decides admissions and retirements
happens as soon as the sampled tokens are available, so the Python schedule is
not serialized with the replay. **Mask overlap** in XGrammar and its relatives
computes the structured-output masks off the critical path on a second thread
or ahead of the step. Both are CPU-side overlaps that leave the forward pass
unchanged; they buy the engine back the GPU-busy fraction the profile loses
between kernels.

The engine's deterministic mode is [Deterministic and Batch-Invariant Inference](24_chapter_lm-12-inference-03-deterministic-and-batch-invariant-inference.md#sec_lm_deterministic_inference)'s
`d2l.det_mode` applied to the ragged step. A ragged step's shapes — the number
of decode rows, the chunk sizes, the co-batched requests — vary from step to
step, so the batch-invariance question is sharper here than in 12.3's
single-stream test: under `det_mode` the engine's logits at every generated
position must be bitwise equal to its own batch-one run of the same request
across policies, chunk sizes and co-batched neighbors, or the first operation
that diverges is named and the fallback recorded. The notebook's deterministic
cell makes that comparison and reports tokens per second in both modes, so the
cost of invariance on the ragged step is a measured number rather than an
assumption. The ragged step is not captured in a CUDA graph — its shapes
change every iteration — and the graphs of 12.1's pure-decode step remain the
graph relative for a fixed batch; the exercise asks how much of the gap to
vLLM the graphs would close on the pure-decode steps.

### What the Notebook Measures <a id="cb-notebook" name="cb-notebook"></a>

The notebook asks what continuous batching and chunked prefill do to
throughput, tail time to first token and tail inter-token latency on one
trace, and whether a fitted step model predicts it. The model is Qwen3-0.6B;
the engine is `d2l.RaggedLM` over 12.1's slots, the clipped Azure conversation
trace of [Workloads and Service Objectives](24_chapter_lm-13-serving-01-workloads-and-service-objectives.md#sec_lm_serving_workloads),
`max_num_seqs = 32` and a slot store of 32 slots of 2,560 tokens each. The
opening cell runs the static batch of eight twice, once on the trace and once
with a 1,500-token prompt inserted mid-run, and prints the slot utilization
and the largest gap between consecutive tokens that the other seven requests
saw. The trace's utilizations are printed beside the formula
$U\_\text{static} = \sum\_i n\_i/(B \max\_i n\_i)$ and the $1/H\_B$ expectation.

Correctness comes before timing. The exactness cell compares `RaggedLM`'s
logits against the full-sequence forward at every position for chunk sizes 1,
7, 64 and 512 and for a mixed step of two decode rows and one chunk, in
float32 with TF32 off at `atol = rtol = 1e-4`; a chunk's logits must match the
rows of full causal attention over the cached prefix and the chunk, and the
decode rows' logits must match the single-token forward at their positions. In
BF16 the maximum logit difference and the top-1 agreement are reported without
a threshold, which sets up the deterministic-mode cell below. The cache
positions of a chunk's first token — `n_computed`, not zero — are checked by
the same cell: a chunk whose rotary positions started at zero fails the
long-chunk comparison loudly.

The step-time sweep measures forward-pass time for $n\_\text{dec}$ in
$\lbrace 1, 8, 32 \rbrace$ by chunk size 0 to 1,024 on the same slots. The
step time is plotted against chunk size with the fitted model overlaid, and
the knee is marked where it crosses the predicted $c\_\text{free}$: flat up to
the knee, rising with the compute slope past it. `d2l.ServeStepModel` fits

$$t\_\text{step}(n\_\text{dec}, c) = t\_{\text{ovh}} + \max\left(\frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta\_\text{eff}},\\; \frac{2 N (n\_\text{dec} + c)}{P\_\text{eff}}\right)$$

<a id="eq_lm_cb_step_time" name="eq_lm_cb_step_time"></a>

by non-negative least squares on about 280 measured steps, holding out 20% for
the error report: the fitted `P_eff`, `β_eff` and `t_ovh`, the median and
90th-percentile relative error on the held-out steps, and the two-call
comparison arm — the padded single attention call — all appear in the artifact.
The fitted effective constants are this reference implementation's: `RaggedLM`
reads the cache through a `view` plus a row copy per layer, so `β_eff`
includes that copy and the fit says nothing about vLLM's kernels.

The golden-schedule test runs the same 60-request trace through the live
executor with a virtual clock — the same scheduler, the same `StepBatch`
builder and a clock that advances only when the engine would wait — and through
`d2l.SimExecutor` with the fitted step model. The two runs must produce the
same batch composition per step, the same admit and retire decisions and the
same token counts; a mismatch points at the scheduler or the simulator, not at
the GPU. The live-against-simulated error is stated per load once the sweep is
run: the simulator's curves carry bands from five seeds, the three live loads
per policy come from three seeds each, and any live point outside the seed
band widened by 15% is flagged rather than attributed to the model.

The main sweep compares static ($B = 8$), prefill-first (budget 2,048) and
chunked at budgets 64, 256 and 1,024. Each policy is first given twelve loads
from 0.2 to 1.4 times its own simulated saturation rate, five seeds per load,
in the simulator; then three live loads per policy, three seeds per load, are
measured on the server for calibration, and vLLM at matching
`--max-num-batched-tokens` is measured from the committed artifact or live.
Each load row reports tail time to first token, tail inter-token latency,
tokens per second and goodput as percentiles with intervals, and one profiled
steady-state window per policy gives the GPU-busy fraction and the five largest
kernels. The profile is what attributes the gap between the from-scratch
engine and vLLM: the kernel times are close, and the idle time between kernels
is the difference.

The deterministic-mode cell runs the engine under `d2l.det_mode` (12.3) and
compares its logits at every generated position with its own batch-one run of
the same requests, across the three policies, the chunk sizes and several
co-batched neighbors; the comparison is bitwise, and a mismatch either names
the first differing operation or records the fallback. Tokens per second are
reported with the mode on and off. The claims that survive the noise are six:
above the stall rate, prefill-first has a higher tail inter-token latency than
chunked at a budget near $c\_\text{free}$, by about the stall time of a typical
prompt; chunked's tail time to first token is within the seed spread of
prefill-first except for the longest prompts; step time is flat in the budget
up to about $c\_\text{free}$ and grows beyond it; static saturates earlier by
about $\mathbb{E}[\max\_B n]/\mathbb{E}[n]$; the from-scratch engine trails
vLLM, and the profile attributes the gap mostly to GPU idle time between
kernels, not kernel time; and the simulator's live-against-simulated error is
stated per load, with any live point outside the seed band widened by 15%
flagged. A chunked-prefill speedup is never quoted without the two tail
latencies it came with — time to first token and inter-token latency — because
a budget can improve one and worsen the other, and the trace's mix of prompts
and outputs moves both.


### Deriving the Free Chunk and the Stall Rate <a id="cb-derivation" name="cb-derivation"></a>

The free-chunk bound is a comparison of the two roofs of a ragged step. A
decode step with $n\_\text{dec}$ rows reads the weights once and each row's
cache once, so its memory time is $(W + n\_\text{dec} L k\_{\text{KV}})/\beta$;
its arithmetic is $2 N n\_\text{dec}$ operations, which for a batch far below
the ridge $P/\beta$ is less than the memory time. Adding $c$ prefill tokens
adds $2 N c$ operations, because the prefill tokens run through the same
weights the decode rows are already reading, and few additional bytes, because
the weights stay read once. The step's time is approximately the larger of the
two terms of [The Decode Step](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step),
and it is unchanged when the compute term of the combined step does not exceed
the memory term of the decode-only step:

$$\frac{2 N (n\_\text{dec} + c)}{P} \le \frac{W + n\_\text{dec} L k\_{\text{KV}}}{\beta}
\quad\Longrightarrow\quad
c \le c\_\text{free} = \frac{P}{\beta}\\,\frac{W + n\_\text{dec} L k\_{\text{KV}}}{2 N} - n\_\text{dec}.$$

For Qwen3-0.6B in BF16, $W = 2N$ bytes, so the factor $W/(2N)$ is one byte per
operation and the weight-only bound is $c\_\text{free} \le P/\beta - n\_\text{dec}$;
with $P = 165$ TFLOP/s, $\beta = 1$ TB/s and $n\_\text{dec} = 16$, that is
$165 - 16 = 149$, the "about 150 tokens" of the text. Including the cache term
and a 1,024-token context: $n\_\text{dec} L k\_{\text{KV}} = 16 \times 1{,}024
\times 114{,}688 \approx 1.88$ GB against the 1.19 GB of weights, so
$(W + n\_\text{dec} L k\_{\text{KV}})/(2N) \approx 2.58$ bytes per operation
and $c\_\text{free} \approx 165 \times 2.58 - 16 \approx 410$ tokens. The cache
term dominates when $n\_\text{dec} L k\_{\text{KV}} \gt W$, i.e. for
$n\_\text{dec} = 16$ above $L \approx 648$ tokens and for $n\_\text{dec} = 32$
above about 324. The attention itself adds $O(c L)$ operations for the chunk's
queries over the cached keys, which is the second correction the exercise
asks the reader to include; the two corrections move the knee together, and
the notebook's fitted knee is the measured form of the same comparison with
the reference implementation's effective constants. Note also that the fitted
$P\_\text{eff}$ of the reference engine is lower than the card's peak — a
measured efficiency near half the peak would put the weight-only free chunk
near 65 tokens rather than 150 — which is why the text quotes the hardware
bound and the notebook reports the fitted knee beside it.

The stall rate is the other side of the same accounting. Without chunking, a
prompt of $n$ tokens is prefilled in one step whose compute time is
$t\_p(n) \approx 2 N n / P$ for the weight-bound part, plus the attention of
the prompt over itself. Every decode row that is running when the prompt is
prefilled waits for that step, so each arrival of a prompt inserts a pause of
$t\_p(n)$ into the inter-token stream of every running request. With prompts
arriving at rate $\lambda$ and served one at a time, the fraction of time the
engine spends in prefill is $\lambda t\_p$ if the prefill steps do not overlap
each other; the stall fraction is the same number, and the tail inter-token
latency of a decode row is its ordinary step time plus $t\_p$ with probability
about $\lambda t\_p$ per step. The stall fraction exceeds 1% when
$\lambda \gt 0.01/t\_p$. For the 1,500-token prompt, $t\_p \approx 2 \times
0.596 \times 10^9 \times 1{,}500 / 165 \times 10^{12} = 10.8$ ms, and the
threshold is $0.01/0.0108 \approx 0.93$ prompts per second. Chunking replaces
the whole-prompt pause $t\_p(n)$ with the per-step pause $t\_p(c)$ of a chunk;
choosing $c$ at or below $c\_\text{free}$ makes that pause nearly zero in the
memory-bound step, and the tail inter-token latency then loses the stall term
entirely. The two bounds — the free chunk from the roofline and the stall rate
from the arrival rate — are the section's two quantitative statements, and
both are checked against the fitted step model and the measured sweep.

### The Ragged Mask and Rotary Positions <a id="cb-mask" name="cb-mask"></a>

The mask of a ragged step is built from each query's absolute position and
each key's absolute position, and the difference between a decode row and a
chunk row is only which positions exist. For a decode row in slot $s$ at
position $p = \text{kv\_len}$, the slot's cache holds keys at absolute columns
$0, \dots, p - 1$ and the row's own key is at column $p$; the query sees the
cached keys and its own new key, every column $j \le p$ — the rule
`key_idx <= q_pos` with $q\_\text{pos} = p$. For a chunk of $c$ tokens in slot $s$ whose first token is at
$n\_\text{computed}$, query $t$ ($0 \le t \lt c$) is at absolute position
$q\_\text{pos} = n\_\text{computed} + t$ and sees the cached columns
$0, \dots, n\_\text{computed} - 1$ and the chunk's columns $n\_\text{computed},
\dots, n\_\text{computed} + t$: the cached prefix is visible to every chunk
query, and the chunk's own tokens see each other causally. Written as an array
of booleans over query rows and key columns, the chunk mask is
`j <= n_computed + t` with the cached prefix $j \lt n\_\text{computed}$
included for every $t$; the decode mask is `j <= kv_len` for its single row.

The square causal mask that the cached forward of
[The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-cached-forward)
uses — and PyTorch's `is_causal=True` — is wrong for a chunk appended to a
cache for two reasons. It builds a mask between the queries and the keys of
the *same* tile, so a $c$-token chunk attending to a cached prefix of
$n\_\text{computed}$ keys would treat the prefix as a square tile whose first
row excludes all but the first key, hiding the cache from the early chunk
queries; and it aligns the causal corner at the top left of the combined
matrix rather than the bottom right, so query $t$ is allowed keys
$0, \dots, t$ instead of $0, \dots, n\_\text{computed} + t$. The correct mask
of a chunk appended to a cache is the **bottom-right-aligned causal mask** of
`torch.nn.attention.bias.causal_lower_right` (or a hand-built boolean mask
with the rule above): shift the square causal mask to the bottom-right corner
of the query-by-key rectangle so that the last query sees all keys and the
first query sees the cached prefix plus its own token. The exactness cell
catches the error at chunk size 7 and 64: a top-left mask gives a chunk's
first tokens logits that differ from the full causal forward at every position
where the cache should have been visible.

The rotary embedding has the same distinction and a single rule: the rotary
position of every token is its absolute position, and the rotary position of a
chunk's first token is `n_computed`, not zero. The positions array of the
`StepBatch` carries them; a chunk whose positions started at zero would rotate
its keys and queries to the wrong angle, and the resulting logits would still
be finite and plausible and fail the exactness comparison loudly rather than
crash. The decode row's position is its `kv_len`, the chunk's row positions
are `n_computed + t`, and the cache writes at those same positions so the keys
stored for the chunk are the keys the next decode row will read. The padding
rows of a graph bucket or a padded step are a separate hazard: a padding row
is a slot beyond `n_active` with `pos = 0`, and a hand-built step that points
its padding at slot 0 corrupts a live request's cache — a bug that appears
only when the batch is not full and the padding writes land on the first
request's first column. The notebook's tests include a step with padding
beside live rows and verify that the live cache columns are unchanged.

### Reading the Opening Cell <a id="cb-opening" name="cb-opening"></a>

The opening cell's two numbers are the section in miniature. The slot
utilization $U\_\text{static}$ is the average of $\sum\_i n\_i/(B
\max\_i n\_i)$ over the trace's static batches; for a mixed-length batch it is
a direct measure of the slot-steps the barrier wastes, and on the clipped
Azure conversation trace it sits well below the $1/H\_B = 0.37$ that
exponential lengths would give, because the trace's output lengths are capped
at 128 and many are much shorter. The gap after the long prompt is the second
number: when the 1,500-token prompt arrives mid-run and the engine prefills it
unchunked, every running decode row sees a pause of about $t\_p(1{,}500)
\approx 11$ ms in an inter-token stream that was stepping every 1.5 ms. Read
as a tail, that pause is a single outlier one arrival long; read as a rate, it
is the stall fraction $\lambda t\_p$ that the notebook's load sweep measures.
The two numbers point at the two mechanisms of the section: fill the slots as
they free to recover $U\_\text{static}$, and chunk the prompt to remove the
gap. After chunked prefill at a budget near $c\_\text{free}$, the same trace's
largest gap shrinks toward the ragged step's own time, and the utilization
rises toward one because the batch is no longer held for its longest member.

### Worked Cases: A 1,500-Token Prompt under Two Budgets <a id="cb-worked" name="cb-worked"></a>

**Two budgets for one prompt.** Take the exercise's numbers: 40 decoding
requests are running and a 1,500-token prompt arrives. At a token budget of
512, the 40 decode rows take 40 tokens and leave $512 - 40 = 472$ tokens for
the prompt in the first step; the prompt's chunks are 472 tokens, then 472,
then 472, then the remaining 84, so it needs
$\lceil 1{,}500/472 \rceil = 4$ steps to finish its prefill and produce its
first token. The lower bound on its time to first token is one step's time
per chunk step, four times over: with the 40 decode rows at an average context
of 512 tokens the memory term is
$(1.19\\,\text{GB} + 40 \times 512 \times 114{,}688\\,\text{bytes})/1\\,\text{TB/s}
\approx (1.19 + 2.35)/1{,}000 = 3.54$ ms per step, and the chunk's compute is
$2N(40 + 472)/P \approx 1.19 \times 10^9 \times 512 / 165 \times 10^{12} =
3.7$ ms — right at the memory term, the knee of $c\_\text{free}$ for this
many decode rows. Four steps give a lower bound of about 14 ms. At a budget of
64, the decode rows leave $64 - 40 = 24$ tokens for the prompt, so it needs
$\lceil 1{,}500/24 \rceil = 63$ steps; the step is memory-bound at 3.54 ms
because 24 prefill tokens add only 0.17 ms of compute, and the lower bound on
time to first token is $63 \times 3.54\\,\text{ms} \approx 223$ ms. The two
budgets thus buy the prompt's first token by spending decode steps: budget 512
gives the prompt about 14 ms but stretches every decode row's step to the knee;
budget 64 keeps each decode step at its memory-bound time but makes the prompt
wait 63 steps. The lower bounds ignore queueing and the slack after prefill
finishes, and the exercise asks the reader to state both and the tail each
budget produces.

**The four-row static batch.** Four requests of 10, 20, 40 and 80 output
tokens in a static batch of four run for $\max\_i n\_i = 80$ steps. The
useful token-steps are $10 + 20 + 40 + 80 = 150$; the slot-steps paid are
$4 \times 80 = 320$; utilization is $150/320 = 0.469$, so $170/320 = 53.1\\%$
of slot-steps are idle, the number the opening cell quotes. In
the exponential-length ideal with $B = 4$, $H\_4 = 2.083$ and the expected
utilization is $1/2.083 = 0.48$, close to the four-row case because small
samples of the exponential tail are uneven; for $B = 8$, $1/H\_8 = 0.368$.
Iteration-level scheduling recovers the 53.1%: each slot is refilled the step
its request retires, so the four slots carry new 10-token requests while the
80-token request is still decoding. The batch is not larger — its slot count
is still four — but its useful token-steps per slot-step approach one.

**The stall fraction at one prompt per second.** A 1,500-token prompt
prefilled unchunked takes $t\_p \approx 2 N \cdot 1{,}500 / P = 10.8$ ms at
the card's BF16 peak. At an arrival rate of one prompt per second the fraction
of time the engine is in such a prefill is $\lambda t\_p = 0.0108$, just above
the notebook's 1% threshold; every running decode row's tail inter-token
latency gains about 10.8 ms on those steps against a 1.5 ms baseline. At
$\lambda = 0.01/t\_p \approx 0.93$ prompts per second the stall fraction crosses
1%; at two prompts per second it is 2.2% and the tail doubles again. With
chunked prefill at $c = 150 \approx c\_\text{free}$ and $n\_\text{dec} = 16$,
the prompt is split into ten chunks, each absorbed by a decode step whose time
stays at its memory bound; the tail inter-token latency falls from the 10.8 ms
pause to the step time, and the prompt's time to first token grows to ten
steps (about 15–18 ms on the 1.5 ms step) instead of one 10.8 ms stall. This
is the trade the claims describe: chunking moves latency from every decode
row's tail into the arriving prompt's own time to first token, and the two
tail latencies must be quoted together.

### The Evaluation Protocol and Artifacts <a id="cb-protocol" name="cb-protocol"></a>

Every number in the sweep is produced under one protocol. The host, GPU model
and driver, the pinned library versions, the model Qwen3-0.6B, the slot store
of 32 slots of 2,560 tokens, `max_num_seqs = 32`, the clipped Azure
conversation trace and its window, the seeds and the budgets are printed at
the top of the notebook and recorded in the artifact. The exactness cells run
before the timing cells and on the same model, in float32 with TF32 off for
the tolerance checks and in BF16 for the reported gap; a failure stops the
notebook before any step-time row is measured. The step-time sweep holds out
20% of its about 280 measured steps for the `ServeStepModel` error report, and
the NNLS fit is deterministic given the steps and the feature columns; the
two-call variant is run in the same interleaved order as the two-call arm
beside the main model.

The golden-schedule test is a prerequisite for reading the live sweep: the same
60-request trace through the live executor with a virtual clock and through
`d2l.SimExecutor` must produce identical batch compositions per step, and a
mismatch stops the sweep. The live sweep then runs the three live loads per
policy with three seeds each after a warm-up that includes graph capture and
autotuning discarded from the steady state and counted in the report. The
simulator's twelve loads come from five seeds, and each live point is compared
with the simulator's band at the same load; a live point outside the seed band
widened by 15% is flagged in the table rather than dropped. The profiled
steady-state window runs long enough to contain several hundred stable steps
and reports the GPU-busy fraction and the five largest kernels; the window's
trace and seed are the load row's.

The deterministic-mode cell runs under `d2l.det_mode` with the same trace and
seed as the timing cell; the comparison is bitwise against the engine's own
batch-one run of the same requests, and a mismatch either names the first
differing operation or records the fallback. Tokens per second in both modes
are recorded. The artifacts are `lm-serving-step-model-r1` (the fitted
`P_eff`, `β_eff`, `t_ovh`, the held-out errors and the two-call arm), the
13.2 rows of `lm-serving-curves-t1` (one row per policy, budget, load, seed,
with tail time to first token, tail inter-token latency, tokens per second and
goodput and their intervals), the profiler summary with the GPU-busy fraction
and kernels, the golden-schedule log, and the deterministic-mode comparison.
The figure slots draw the timeline, the step-time knee and the policy curves
from the artifact, so a row and a figure trace to the same recorded entry.

<!-- Figure slot: fig_lm_cb_timeline: a slot-against-time diagram for static, prefill-first and chunked on the same eight requests, drawn from a scheduler log. -->
<!-- Figure slot: fig_lm_cb_step: step time against chunk size with the fitted model and the predicted knee. -->
<!-- Figure slot: fig_lm_cb_curves: tail time to first token, tail inter-token latency, tokens per second and goodput against offered load for the policies and vLLM, simulator bands with live markers. -->

### Related Methods and Contrasts <a id="cb-relations" name="cb-relations"></a>

The section's mechanisms are the serving side of the cached forward and the
batching the earlier chapters introduce. [The Cached Forward Pass](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-cached-forward)
and [Batched Decoding](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-batching)
give the cached step and its per-token mask; this section removes the one-token
restriction with an explicit offset mask and a ragged step. The single-token
step and its static cache are
[A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)'s;
the decode attention kernel that the chunked step calls for long caches is
[Decode Attention Kernels](24_chapter_lm-12-inference-02-decode-attention-kernels.md#sec_lm_decode_kernels)'s;
the batch-invariance contract applied to the ragged step is
[Deterministic and Batch-Invariant Inference](24_chapter_lm-12-inference-03-deterministic-and-batch-invariant-inference.md#sec_lm_deterministic_inference)'s.
The iteration-level scheduler is **Orca**'s, whose iteration-level scheduling
and selective batching are the originals this section restates in the book's
own code; **SARATHI** introduced the chunked prefill that lets prefills ride
on decode steps, and **Sarathi-Serve** the stall-free token budget and the
stall-rate argument. Production loops to read after the notebook are the
[vLLM V1 scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
and the [SGLang scheduler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py),
with the compact [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) as a
short relative; the **Vidur** simulator is the relative of `SimExecutor`, and
its lesson — that a fitted simulator predicts ranking and trends better than
absolute timings — is why the sweep reports the live-against-simulated error
per load.

The serving relatives that move past this section are the rest of the chapter.
13.1's static batch and queueing curve are the policy this section replaces;
[Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv)
replaces the slot store's fixed slab with blocks so the cache room in the
scheduler's admission test stops being a slot count;
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching)
lets two requests share prefill blocks, so a chunk that would be prefilled is
skipped on a hit;
[Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#sec_lm_overload_scheduling)
adds shedding and preemption to the scheduler's four moves;
[Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
uses the `add(req, prefilled=True)` hook to hand a computed prefix into another
pool. The speculative decoding and multi-token prediction of
[Speculative Decoding](24_chapter_lm-12-inference-04-speculative-decoding.md#sec_lm_speculative)
and [Drafters and Multi-Token Prediction](24_chapter_lm-12-inference-05-drafters-and-multi-token-prediction.md#sec_lm_drafters)
add rows with $T = \gamma + 1$ or a tree's tokens to the same ragged step, and
the structured-output masks of
[Structured Outputs and Constrained Decoding](24_chapter_lm-10-agents.md#sec_lm_structured_outputs)
are the other CPU work between steps. The hardware chapter's
[The Decode Step](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step) and
[The Throughput-Interactivity Frontier](24_chapter_lm-05-hardware.md#subsec_lm_hw_frontier)
supply the step-time formula and the ridge that set the token budget; the
roofline's optimum batch is the same $P/\beta$ comparison asked at the level
of a batch rather than a chunk.

### Limits of the Evidence <a id="cb-limits" name="cb-limits"></a>

The evidence is one model, one host, one trace and one reference engine. The
model is Qwen3-0.6B with 28 layers, eight key-value heads and the tied head of
12.1; a larger model has a different balance of weight bytes and cache bytes,
moves $c\_\text{free}$ and the stall threshold, and changes the step model's
constants. The host is one RTX 4090 of the build box at its measured 1 TB/s and
165 TFLOP/s; the fitted `P_eff` and `β_eff` are lower than those peaks and
belong to the reference implementation, whose cache read goes through a `view`
plus a row copy per layer, so the fitted efficiency says nothing about vLLM's
kernels. The trace is the clipped Azure conversation trace with outputs capped
at 128; its length mix is prefill-heavy, and a decode-heavy chat or agent trace
would move the balance between chunked prefill and decode batching. The slot
store is the static 32-slot store of 2,560 tokens; paged blocks and prefix
hits change the cache room and therefore which admission the scheduler can
make, and those are 13.3 and 13.4.

The simulator is calibrated on the same host and model and compared with three
live loads per policy; its bands are only as good as the fitted step model and
the golden-schedule test, which checks order but not GPU time. The from-scratch
`RaggedLM` trails vLLM, and the notebook's profile attributes the gap to idle
time between kernels rather than kernel time; closing that gap needs graphs on
the pure-decode steps and the kernels of 12.2, neither of which the ragged step
uses. The ragged step is not captured in a graph, so its step time includes
the host launch cost of every kernel; the step-time sweep measures the launch
overhead in `t_ovh` and the limits section of 12.1's graph analysis applies to
it. The deterministic mode's cost is measured only on this engine and model,
and the structured-output masks are named as the next CPU cost but not measured
in a live structured-output arm; the exercise asks for that arm. The sweep's
budgets 64, 256 and 1,024 are three points around the free chunk, not a search
for the optimum, and the queueing and overload behavior past saturation is
[Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#sec_lm_overload_scheduling)'s.

### Open Questions <a id="cb-open" name="cb-open"></a>

**What the production gap costs.** The profile attributes the from-scratch
engine's distance from vLLM mostly to GPU idle time between kernels; the
ragged step is not graph-captured and its launch count grows with the number
of slots. A graph strategy for the ragged step — padded buckets, per-shape
captures, or a graph over the pure-decode rows only — and the amount of the gap
it closes without padding away the ragged step's advantage is open, and the
pure-decode exercise is one measurement of it.

**Choosing the budget from the objective.** The section's budget rule solves
for the chunk that holds a single inter-token limit at a known decode-row
count. A serving engine serves requests with different objectives and a mix of
prompt lengths; how to choose a per-step budget, or per-request chunk shares,
when the tokens have different deadlines and the decode count changes every
step is not settled. The weighted fairness and classes of 13.5 are the next
layer, and the budget is their token-denominated sibling.

**Composition-aware step models.** The fitted model's inputs are the decode
row count and the chunk size; a real step's time also depends on the decode
context lengths, the chunk's attention over its cached prefix, the number of
chunks in the step and whether speculative rows share it. A step model whose
features are the batch's composition would tighten the simulator's live
agreement above the 15% flag and let the scheduler choose budgets from a
prediction instead of a measurement; the features exist in `StepBatch`, but
the fitted form and its extrapolation to unseen mixes are open.

**Speculative rows in the ragged step.** The verification pass of
[Speculative Decoding](24_chapter_lm-12-inference-04-speculative-decoding.md#sec_lm_speculative)
runs $T = \gamma + 1$ queries per speculative row and a draft tree runs more;
their shapes are prefill-like passes against the full cache, and the budget and
mask of a ragged step that mixes them with decode rows and chunks are not
covered here. Whether speculative rows should ride in the free chunk or be
scheduled as chunks is a policy question the scheduler's four moves do not yet
have.

**Overlapping the CPU work in the book's own engine.** Asynchronous scheduling
and mask-ahead computation are named from vLLM V1 and XGrammar and left
outside the reference engine; the structured-output exercise asks for a
two-thread mask cell, but the general overlap — sampling ahead, detokenizing
off the critical path, building the next `StepBatch` while the GPU runs — is
the largest identified remaining component of the gap to a production server
and is not implemented in the notebook.

### A Checklist for a Continuous-Batching Engine <a id="cb-checklist" name="cb-checklist"></a>

1. **Make the step batch explicit.** Build a `StepBatch` with flat tokens,
   absolute positions, slot ids, sequence ids and segment boundaries; run all
   non-attention operators once on the flattened tokens and split only
   attention by sequence.
2. **Get the mask and the rotary positions right first.** Use the
   bottom-right-aligned causal mask for a chunk appended to a cache; the
   chunk's first rotary position is `n_computed`, not zero; check the exactness
   cell at chunk sizes 1, 7, 64 and 512 and on a mixed step of decode rows and a
   chunk.
3. **Assert the scheduler's invariants every step** — the budget is not
   exceeded, decode rows are at most `max_num_seqs`, no slot appears twice,
   no row writes a padding slot, every request is in exactly one state — and
   enforce `max_num_seqs < token_budget` so prefill cannot starve.
4. **Schedule decodes first, then running prefills, then admissions, then
   defer.** Keep the three policies in one loop with the admission condition
   and the chunk size as the only differences; a step with unused budget and a
   non-empty queue is a bug.
5. **Choose the budget from the free chunk.** Compute $c\_\text{free}$ from
   the roofline — $P/\beta - n\_\text{dec}$ for the weight term, more with the
   cache term — and the stall rate $\lambda t\_p$; hold the inter-token limit
   by solving for the chunk; quote the time to first token and the inter-token
   latency together for every chunked speedup.
6. **Keep padding harmless.** Padding rows are slots beyond `n_active` with
   `pos = 0`; never point them at a live slot, and test a step with padding
   beside a live row.
7. **Tie randomness to the request and position.** Use a per-request generator
   keyed by `(request, position)` so preemption and recompute change timing
   but not outputs; never use one global sampling stream.
8. **Check the schedule before the GPU.** Run the golden-schedule test
   between the live executor with a virtual clock and the simulator; compare
   batch compositions, admissions and retirements step by step, and flag any
   live point outside the simulator's seed band widened by 15%.
9. **Find the CPU critical path.** Profile the steady-state window for the
   GPU-busy fraction and the five largest kernels; compute structured-output
   masks one step ahead and schedule asynchronously where the engine allows;
   do not add a graph to a ragged step whose shapes change.
10. **Test the deterministic mode on the ragged step.** Under the engine's
    deterministic mode compare generated logits bitwise with the batch-one
    run across policies, chunk sizes and co-batched requests; name the first
    differing operation on failure and report tokens per second in both modes.

### What the Section Establishes <a id="cb-closing" name="cb-closing"></a>

A static batch wastes slot-steps whenever output lengths differ:
$U\_\text{static} = \sum\_i n\_i/(B \max\_i n\_i)$, averaging $1/H\_B$ for
exponential lengths and 46.9% for the four-row example of 10, 20, 40 and 80
tokens. Iteration-level scheduling makes the step the unit: it retires and
admits requests between steps, runs all non-attention operators on flattened
tokens once, and splits only attention per sequence — the ragged forward whose
mask is bottom-right-aligned (`key_idx <= q_pos`) and whose rotary positions
are the absolute positions, with `n_computed` for a chunk's first token. The
scheduler's four moves — decodes first, continue running prefills, admit while
budget and cache room remain, otherwise defer — assert their invariants every
step and enforce `max_num_seqs < token_budget`. The token budget rides prefill
chunks on memory-bound decode steps while $c \le c\_\text{free} = P/\beta -
n\_\text{dec}$ (about 150 tokens on the RTX 4090 with 16 decode rows, more
with the cache term), and chunking removes the stall fraction
$\lambda t\_p$ of unchunked prompts, which exceeds 1% at $\lambda =
0.01/t\_p$ (about 0.93 prompts per second for a 1,500-token prompt).
`d2l.ServeStepModel` fits the step time of [eq_lm_cb_step_time](#eq_lm_cb_step_time)
on held-out steps, the golden-schedule test ties the simulator to the live
executor, and the notebook's sweep compares static, prefill-first and chunked
policies and vLLM in tail time to first token, tail inter-token latency,
throughput and goodput, attributing the remaining gap to GPU idle time between
kernels. Between steps the engine samples, detokenizes, builds grammar masks
and schedules — the CPU critical path that asynchronous scheduling and
mask-ahead computation overlap — and its deterministic mode makes the ragged
step batch-invariant at a measured cost. The cache's static slots are the next
thing to replace, with blocks in 13.3.

### Notation for This Section <a id="cb-notation" name="cb-notation"></a>

| symbol | meaning |
|---|---|
| $n\_\text{dec}$ | decode rows in a step |
| $c$ | prefill tokens (chunk size) in a step |
| $c\_\text{free}$ | free chunk absorbed by a decode step, $P/\beta - n\_\text{dec}$ (weight-only bound) |
| $T$, $t\_\text{step}$ | tokens in a ragged step; step time, [eq_lm_cb_step_time](#eq_lm_cb_step_time) |
| $W$, $N$ | weight bytes; active parameters in the arithmetic |
| $L$, $k\_{\text{KV}}$ | context length; cache bytes per token |
| $\beta$, $P$, $\beta\_\text{eff}$, $P\_\text{eff}$ | memory bandwidth and arithmetic rate; fitted effective values |
| $t\_\text{ovh}$ | per-step host and launch overhead |
| $B\_{\text{tok}}$, $S\_{\max}$ | token budget per step; `max_num_seqs` |
| $n\_\text{computed}$ | tokens already cached for a prompt when a chunk starts |
| $q\_\text{pos}$ | absolute position of a query token |
| $t\_p(n)$, $\lambda$ | prefill time of $n$ tokens; prompt arrival rate |
| $U\_\text{static}$, $H\_B$ | slot utilization of a static batch; $B$-th harmonic number |

### Reading the Section's Claims <a id="cb-reading" name="cb-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the slot utilization $\sum\_i n\_i/(B \max\_i n\_i)$ and its $1/H\_B$
expectation, the ragged mask rule `key_idx <= q_pos` and the rotary position
`n_computed`, the free chunk $c\_\text{free} = P/\beta - n\_\text{dec}$ with
its cache correction, the stall fraction $\lambda t\_p$ and its 1% threshold,
and the step-time model of [eq_lm_cb_step_time](#eq_lm_cb_step_time) — are
checked in the worked cases on numbers small enough to recompute. The
**implementation checks** — logits against the full forward at chunk sizes 1,
7, 64, 512 and on a mixed step at `atol = rtol = 1e-4` in float32, the BF16
gap reported without a threshold, the cache positions, the padding test, the
scheduler invariants and the golden-schedule equality between the live executor
and `SimExecutor` — are exact to tolerance and fail loudly. The **model
claims** — flat step time up to $c\_\text{free}$ and growth beyond, prefill-
first's higher tail inter-token latency above the stall rate against chunked
at a budget near $c\_\text{free}$, chunked's tail time to first token within
the seed spread of prefill-first except for the longest prompts, static's
earlier saturation by about $\mathbb{E}[\max\_B n]/\mathbb{E}[n]$, the
from-scratch engine trailing vLLM with the gap attributed to GPU idle time,
the simulator's per-load error with the 15% flag, and the deterministic-mode
cost — are measured on Qwen3-0.6B on this host against the notebook's policies
and vLLM under the stated protocol. The **directions from the literature** —
Orca's iteration-level scheduling and selective batching, SARATHI's chunked
prefill, Sarathi-Serve's stall-free budget, Vidur's simulator lessons, vLLM
V1's asynchronous scheduling and XGrammar's mask overlap — are stated where
the measurement agrees; the derivations carry, the measured magnitudes are the
notebook's and the host's.

### Summary <a id="summary-2" name="summary-2"></a>

- A static batch's slot utilization is $\sum\_i n\_i/(B \max\_i n\_i)$,
  averaging $1/H\_B$ for exponential lengths (0.37 at $B = 8$); four rows of
  10, 20, 40 and 80 tokens leave 53.1% of slot-steps idle. Continuous batching
  recovers those steps by retiring and admitting requests between steps, not by
  making the batch bigger.
- The ragged forward runs all non-attention operators once on flattened
  tokens, with positions, slot ids and sequence ids; attention is two calls per
  layer (decode rows at `q_len = 1`, chunks padded to the longest) with the
  mask `key_idx <= q_pos`, which is the bottom-right-aligned causal mask of a
  chunk appended to a cache. A chunk's output equals the rows of full causal
  attention; the rotary position of a chunk's first token is `n_computed`, not
  zero; padding rows never point at a live slot.
- The scheduler's step is four moves — decodes first, continue running
  prefills, admit while budget and cache room remain, otherwise defer — with
  invariants asserted every step and `max_num_seqs < token_budget` enforced so
  prefill cannot starve. Static, prefill-first and chunked are one loop with
  different admission conditions and chunk sizes; `add(req, prefilled=True)`
  is the hand-off hook for 13.8.
- The free chunk is $c\_\text{free} = P/\beta - n\_\text{dec}$ (about 150
  tokens on the RTX 4090 at $n\_\text{dec} = 16$, more with the cache term);
  past it a step grows at $2N/P$ per token — about 0.007 ms per token for
  Qwen3-0.6B. Unchunked, a prompt of $n$ tokens stalls every decode row for
  $t\_p(n) \approx 2Nn/P$ and occupies a fraction $\lambda t\_p(n)$ of the
  time, crossing 1% at $\lambda = 0.01/t\_p(n)$ (about 0.93 prompts per second
  for 1,500 tokens at peak).
- The step model $t\_\text{step} = t\_\text{ovh} + \max((W + n\_\text{dec} L
  k\_{\text{KV}})/\beta\_\text{eff}, 2N(n\_\text{dec} + c)/P\_\text{eff})$ is
  fitted by non-negative least squares on about 280 measured steps with 20%
  held out, and its fitted constants belong to the reference `RaggedLM`, whose
  cache read includes a `view` plus row copy per layer.
- Between two GPU steps the CPU samples, detokenizes, builds structured-output
  grammar masks and schedules; asynchronous scheduling and mask-ahead
  computation overlap that work. The engine's deterministic mode is 12.3's
  `d2l.det_mode` applied to the ragged step, bitwise across policies, chunk
  sizes and co-batched requests, with the cost in tokens per second reported.
- The sweep compares static, prefill-first (budget 2,048), chunked (64, 256,
  1,024) and vLLM at matching budgets in tail time to first token, tail
  inter-token latency, tokens per second and goodput; the from-scratch engine
  trails vLLM and the profile attributes the gap mostly to GPU idle time
  between kernels. A chunked speedup is never quoted without both tail
  latencies.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(check) Two budgets for a long prompt.** With a budget of 512 and 40
   decoding requests, compute the steps a 1,500-token prompt needs and the
   lower bound on its time to first token at the memory-bound step of the
   worked case; repeat at a budget of 64. State what each budget does to the
   tail inter-token latency of the 40 decode rows.
1. **(check) Why `is_causal=True` is wrong.** Explain why a square causal
   mask misaligns a chunk appended to a cached prefix, and write the correct
   bottom-right-aligned mask for a chunk of $c$ tokens starting after
   `n_computed` cached tokens: which keys may query $t$ see?
1. **(derive) The free chunk with the cache term.** Derive $c\_\text{free}$
   with the cache-read and attention terms for Qwen3-0.6B at $n\_\text{dec} =
   16$ and $L = 1{,}024$, and state the context above which the cache term
   dominates the weight term.
1. **(derive) Progress under the budget.** Show that with
   `max_num_seqs <= token_budget - 1` every prompt finishes its prefill within
   $\lceil n/(\text{token\_budget} - \text{max\_num\_seqs}) \rceil$ steps and
   no decode starves; say what breaks when `max_num_seqs` equals the budget.
1. **(measure) The budget sweep at 0.9 saturation.** Run the budget sweep at
   0.9 of each policy's saturation, predict the inter-token knee from the
   fitted $c\_\text{free}$ before looking at the curve, and compare the
   measured knee with the prediction.
1. **(measure) Graphs on the pure-decode steps.** After warm-up, capture the
   pure-decode steps through 12.1's `decode_step`, predict from the profile
   how much of the gap to vLLM they close and which cause remains, and measure
   the gap closed.
1. **(open) Structured output ahead of the step.** Build a structured-output
   arm with the grammar masks of
   [Structured Outputs and Constrained Decoding](24_chapter_lm-10-agents.md#sec_lm_structured_outputs)
   computed on the critical path and one step ahead on a second thread, and
   report the tail inter-token latency of both at three offered loads.
1. **(check) Static utilization.** For the four requests of 10, 20, 40 and 80
   output tokens, compute the slot utilization and the idle fraction; compare
   with $1/H\_4$ for exponential lengths and say which policy moves the
   utilization toward one.
