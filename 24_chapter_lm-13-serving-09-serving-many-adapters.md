## Serving Many Adapters <a id="sec_lm_multi_model_serving" name="sec_lm_multi_model_serving"></a>

The reader has eight adapters from Chapter 7 on one base model. The opening
cell prints the memory of eight full copies of Qwen3-0.6B — eight times the
1.19 GB of BF16 weights, 9.5 GB — against the memory of one base plus eight
adapters, about 1.35 GB for a rank-16 adapter on all seven projections at
20.2 MB each, and the decode throughput of an engine that serves one adapter
at a time by merging and unmerging as requests interleave. The adapters fit
with room to spare, and the serial engine's throughput falls with the number
of adapters in flight because every switch pays a merge pass. How many
adapters can one batch carry, and what does it cost? The answer is bytes per
distinct adapter, not arithmetic: the base term is shared by every token and
only the low-rank term depends on the request. Is a prefix computed under one
adapter worth anything to another? That is the cache-key question the section
answers with a no — an adapter changes every later layer's keys and values, so
the prefix cache's key carries the adapter and a cache without it returns
wrong tokens.

### Why Adapters Share a Batch <a id="adapt-why" name="adapt-why"></a>

A LoRA adapter modifies each adapted projection by a low-rank update of the
base weight. With input $x$ of width $d\_{\text{in}}$, the base weight
$W$ of shape $[d\_{\text{out}}, d\_{\text{in}}]$, and adapter $a$'s factors
$A\_a$ of shape $[r, d\_{\text{in}}]$ and $B\_a$ of shape $[d\_{\text{out}},
r]$ with rank $r$ and scaling $s = \alpha / r$, the adapted projection is

$$y = x W^{\mathsf{T}} + s (x A\_a^{\mathsf{T}}) B\_a^{\mathsf{T}}.$$

The two terms behave differently in a batch. The **base term** $x
W^{\mathsf{T}}$ is the same matrix for every token of every request in the
step: the base weights $W$ are read once and every token's row multiplies
them, regardless of which adapter the token's request carries. The
**low-rank term** is per request: the token's adapter $a$ selects its own
$A\_a$ and $B\_a$, of $r(d\_{\text{in}} + d\_{\text{out}})$ parameters, $2r
(d\_{\text{in}} + d\_{\text{out}})$ BF16 bytes, per adapted projection. The
adapter, its scaling, its merge and unmerge are those of
[Low-Rank Adaptation](24_chapter_lm-07-finetuning.md#sec_lm_lora) and are not
re-taught; what the serving engine adds is the observation that a batch of
tokens from different adapters shares one base product and pays only the
low-rank products of the adapters actually present in the step.

**Merged serving** folds the adapter into a copy of the base weights: $W'
= W + s B\_a A\_a$, and the adapted projection is one matrix product $x
W'^{\mathsf{T}}$ with no extra bytes or arithmetic per token. It costs one
full copy of the base weights per adapter — or a merge and unmerge of a
shared base whenever the served adapter changes — and it serves exactly one
adapter per replica. **Unmerged serving** keeps one base weight and the
adapters' small factors, and computes the low-rank term for each distinct
adapter present in the step: the base weights are read once, and the step
adds the bytes of the distinct adapters' factors, not their per-token
arithmetic. The choice is a traffic statistic, not a model property: when one
adapter dominates a replica's traffic, merging it into the replica's weights
removes even the small per-token overhead and the adapter lookup, and the
long tail of rare adapters can be batched; when the traffic is a long tail of
many adapters, each used by a few requests, unmerged batching serves them all
from one base and pays bytes per distinct adapter instead of a weight copy per
adapter. The serial engine of the opening cell makes the wrong choice for the
long tail: it merges and unmerges the base as requests interleave, so its
throughput falls as the number of adapters in flight rises, while the batched
engine's throughput stays near the base-only engine's. The break-even between
merging and batching is derived in
[Bytes of Heterogeneous Batching](#adapt-derivation).

The opening cell's serial engine shows the cost on the build box's numbers.
Merging a rank-16 adapter into a merged copy touches the seven adapted
projections of each layer: the base weights of those projections are read and
written once per merge, and an unmerge restores the base. Each pass touches
roughly the block weights' 0.88 GB of BF16 matrices read and written (1.76 GB
of traffic) at the GPU's 1 TB/s, about 1.8 ms, against a decode step of about
1.5 ms; when requests of different adapters interleave at every token, the
engine pays a merge or unmerge about every step and its throughput falls by
half or more, and the fall deepens with the number of adapters swapping in and
out. The batched engine of the rest of the section does none of this: its
base weights stay intact and the tokens of all adapters share one forward
pass, so the opening cell's third number — the serial throughput falling as
adapters interleave — is the motivation for the bytes account.

### Three Ways to Compute the Batched Term <a id="adapt-modes" name="adapt-modes"></a>

The low-rank term $s (x A\_a^{\mathsf{T}}) B\_a^{\mathsf{T}}$ for a step's
$T$ tokens with $A\_{\text{dist}}$ distinct adapters and $N$ resident adapters
can be computed in three ways, and they trade bytes, launches and
implementation simplicity differently. **Grouped by adapter** sorts the
tokens by adapter id and for each adapter's segment computes the two small
matrix products $x\_\text{seg} A\_a^{\mathsf{T}}$ and then $(\cdot)
B\_a^{\mathsf{T}}$; each adapter's factors are read once per step, the base
product is shared, and the cost is $2 A\_{\text{dist}} r(d\_{\text{in}} +
d\_{\text{out}})$ bytes per projection — the fewest bytes of the three — at
the price of two small launches per adapter segment (plus the gather and
scatter of the segments). **Gathered per token** computes, for every token,
its adapter's two small products: one launch per projection that gathers each
token's $A\_a$ row and multiplies, then the $B\_a$ row; it reads an adapter's
factors per token, $2 T r(d\_{\text{in}} + d\_{\text{out}})$ bytes, which is
independent of the number of distinct adapters but grows with the batch $T$ —
at a large $T$ it is the most bytes of the three — and it is simple and
launch-efficient. **Dense masking** stacks the $N$ resident adapters into
dense matrices of shape $[N r, d\_{\text{in}}]$ and $[d\_{\text{out}}, N r]$,
builds a mask that zeros every adapter but the token's own, and runs two
dense matrix products over the full batch: $2 N r(d\_{\text{in}} +
d\_{\text{out}})$ bytes, independent of $T$ and $A\_{\text{dist}}$ but
growing with the resident count $N$, with two dense launches. The three modes
are the same arithmetic with different storage layouts; the production
kernels — Punica's **SGMV** (segmented gather matrix-vector) for the
per-token and grouped forms, **BGMV** (batched gather matrix-vector) for the
batched form, and an engine's own fused kernel — are fused forms of the
grouped and gathered modes that remove the intermediate tensor and the launch
per projection.

The three modes' byte accounts are the section's first derivation. For one
projection, with base weight bytes $2 d\_{\text{in}} d\_{\text{out}}$, the
low-rank term reads

$$2 A\_{\text{dist}} r (d\_{\text{in}} + d\_{\text{out}})
\quad\text{(grouped)}, \qquad
2 T r (d\_{\text{in}} + d\_{\text{out}})
\quad\text{(gathered)}, \qquad
2 N r (d\_{\text{in}} + d\_{\text{out}})
\quad\text{(dense)}.$$

Over Qwen3-0.6B's seven projections at $r = 16$ the grouped overhead is
0.0229 $A\_{\text{dist}}$ of the base bytes, so grouped batching doubles the
decode bytes at about 44 distinct adapters; the dense mode's overhead is
0.0229 $N$, so it costs the same as grouped with $N$ resident; the gathered
mode's overhead is 0.0229 $T$, so at the notebook's $T = 32$ it adds 73% of
the base bytes for any number of adapters. The ranking at the notebook's
smallest case — $T = 32$ tokens, $A\_{\text{dist}} = 4$ distinct adapters,
$N = 16$ resident — is in the worked case: grouped has the fewest bytes and
the most launches, gathered the fewest launches and the most bytes, and dense
sits between them. The reference grouped mode is launch-bound for large
$A\_{\text{dist}}$ and can look worse than dense masking for a small pool;
the fused kernel is the remedy, and the text says so rather than tuning the
reference into a production kernel it is not.

The production kernels remove the reference's two handicaps. Punica's
**SGMV** (segmented gather matrix-vector) takes the tokens sorted by adapter,
the adapter ids and the stacked factors with per-adapter offsets and ranks,
and computes the two small products for all segments in a single launch per
projection — the grouped mode's bytes with the gathered mode's launch count —
by gathering each segment's $A_a$ and $B_a$ inside the kernel. **BGMV**
(batched gather matrix-vector) is the batched form for a few adapters with
large batches; the engine's own fused kernel in vLLM's LoRA path is a further
specialization for its tensor-parallel layout. The kernels do not change the
byte account — SGMV still reads each distinct adapter once, BGMV reads per
token — they change the launch term the reference grouped mode pays; the
notebook's timing of the reference modes therefore shows the bytes ordering
clearly and the launch penalty of its grouped implementation, and the text
names the fused kernel as the production form rather than hiding the
reference's launch-bound cost.

### Adapters in the Engine <a id="adapt-engine" name="adapt-engine"></a>

Adding adapters to 13.2's ragged step is small in the model and large in the
scheduler. The `d2l.StepBatch` of
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)
gains an `adapter_ids` array, one small integer per token: the adapter id of
the request the token belongs to, with `-1` for a token served by the base
model with no adapter. `d2l.multi_lora_linear(x, W, A_stack, B_stack,
adapter_ids, scale, mode)` is the adapted projection: it takes the base
weight, the stacked adapter factors, the per-token adapter ids and the mode of
[Three Ways to Compute the Batched Term](#adapt-modes); `d2l.attach_adapters`
installs the adapter-aware projections into the model in place of the base
projections, and `d2l.detach_adapters` removes them. The model's forward pass
and the scheduler's four moves are unchanged; the adapter id travels with the
request as one more field of its state, and sampling, positions and the cache
write are untouched. The adapted projections are the seven LoRA-targeted
projections — query, key, value, output, gate, up and down — on each layer.

The adapters themselves live in a **pool** of resident slots, `d2l.AdapterPool`,
managed as a cache. The pool holds $N$ adapter slots in GPU (or pinned host)
memory; a request whose adapter is in the pool runs with it, a request whose
adapter is not waits for a slot — admission waits until a slot is free — and
evicting an adapter to make room is a least-recently-used choice. Running
requests' adapters are **pinned**: an adapter with a running request cannot be
evicted, so the eviction scans only the unlocked adapters and the pool has
room for the running requests' distinct adapters in addition to the prefetched
ones. The hit rate of the pool is the cache hit rate of 13.4 applied to a
uniform-size item with request probability by popularity; Che's approximation
predicts it, and the notebook's pool of 16 slots over 64 adapters under Zipf
popularity is the same curve as 13.4's capacity sweep: the measured hit rate
follows Che within a few points. A pool miss costs the adapter's load from
host memory over the host-to-device link: the 20.2 MB rank-16 adapter of
Qwen3-0.6B loads in $20.2\\,\text{MB} / 25\\,\text{GB/s} = 0.8$ ms at the
notebook's host bandwidth, small against a decode step's few milliseconds, so
the load stalls are negligible for these adapters; the rank-64 adapter on
Qwen3-8B is about 349 MB and loads in 14 ms at 25 GB/s or 70 ms at 5 GB/s,
which is arithmetic in the table and a load stall no longer negligible — the
rank-16 adapters are the notebook's regime and the larger adapters show why
adapter size matters.

**Prefetching** hides the load even for the larger adapters: the scheduler
can look ahead at the waiting queue, and a second stream loads the adapters
of the next $k$ waiting requests before their admission, so a miss's load
overlaps the current step's compute. The lookahead's value depends on the
miss rate and the load time: the exercise prefetches the next $k$ waiting
requests' adapters at a 70% pool hit rate and compares the tail time to first
token against the predicted stall of the misses that were not prefetched. The
pool's slots and the paged cache's blocks can be **paged in one pool** — the
S-LoRA design's unified paging of adapter weights alongside the KV cache
blocks — so the engine's memory budget is one pool where cache blocks and
adapter weights compete for capacity; the notebook's pool is a separate
16-slot array, and the unified paging is named as the production form.

The pool's accounting is small enough to state. A slot holds an adapter's
factors for all seven projections across all layers: 20.2 MB for the rank-16
Qwen3-0.6B adapter, 349 MB for the rank-64 Qwen3-8B adapter. Sixteen slots of
the rank-16 adapter hold 323 MB in host memory, against the 1.19 GB base on
the GPU; the host-side pool is what lets 64 adapters exist where GPU memory
could not hold their copies, and a miss copies one adapter's 20.2 MB over the
host link into a GPU slot. The admission path is: a request arrives with an
adapter id; the scheduler looks it up in the pool; a hit pins the slot and
sets the token's adapter id; a miss takes the least recently used unpinned
slot, loads the adapter into it with `d2l.AdapterPool.load`, and waits or
enqueues the load; if every slot is pinned by a running request, the newly
admitted request waits for a slot before admission, the wait showing up in
its time to first token. Prefetch looks at the waiting queue's next requests
and loads their adapters on a second stream before the scheduler admits them,
so a miss's 0.8 ms load overlaps the current step rather than stalling the
request's admission.

### Cache Correctness <a id="adapt-cache" name="adapt-cache"></a>

A prefix computed under one adapter is worth nothing to another, and this is
the section's closing question. The adapter's low-rank update changes the
projection $y$ at every adapted layer, and every later layer's keys and values
depend on that layer's output: the same token sequence prefilled under adapter
$a$ and under adapter $b$ produces different keys and values from the first
adapted projection onwards. A prefix cache that stores blocks under a key of
the token ids alone would return adapter $a$'s activations to adapter $b$'s
request — **wrong activations, not stale ones** — and the error would appear
at the first decode token as a plausible but wrong continuation. The prefix
cache's key therefore includes the adapter id, exactly as
[When Two Requests May Share](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#prefix-when)
requires: `d2l.RadixCache(key_prefix=...)` takes the adapter id as part of the
key's prefix for the lookup, and `d2l.TieredKV`'s and the host tier's blocks
inherit the same key. Two requests share a cached prefix only when they carry
the same adapter (or both carry none); a base-model request never shares with
an adapted one; and an adapter's own requests share its prefix as 13.4
describes. The notebook's correctness cell caches a prefix under adapter $a$,
shows the hit for $a$, the miss for $b$, and shows once — as a negative
test — that a cache constructed without the adapter in its key returns wrong
tokens for $b$. The correctness test is part of the prefix cache's contract,
not an optimization: an engine that serves many adapters has one cache per
key space, and the shared base weights are the only thing the adapters share.

The key's shape matters for the cache's memory as well as its correctness. A
prefix cached under adapter $a$ is stored once in the GPU pool (or host tier)
and reused by every request under $a$; the adapter's own cache can be shared
across its requests exactly as 13.4's radix tree shares a base model's
prompt, and the per-adapter key prefix is one more field in the hash chain of
13.4's page hashes. A server with 64 adapters and a shared system prompt does
not hold 64 copies of the prompt's blocks when adapters differ — it holds one
copy per adapter that has actually used the prompt, which is the price of the
exact answer: each adapter's keys and values for the prompt are different, so
each adapter's cache entry is distinct. Unified paging makes those per-adapter
entries and the adapter weights compete for the same pool's slots; eviction
must treat a cache block shared by many of an adapter's requests as more
valuable than a private one, and the prefix cache's reference counts from
13.3 decide when a per-adapter block can be freed.

### Routing between Models and Cascades <a id="adapt-routing" name="adapt-routing"></a>

The same serving stack can route between models of different sizes, and the
one-paragraph form of the idea is a **cascade**: a cheap model answers first,
a confidence signal decides whether to escalate to the strong model, and the
strong model answers the escalated queries; a **router** instead picks the
model before generating, from features of the query. The cost of a cascade is
the cheap model's cost on every query plus the strong model's cost on the
escalated fraction; its accuracy is the cheap model's on the non-escalated
queries and the strong model's on the escalated ones. Two reference lines
bound what routing can achieve. The **random-mixing line** is the straight
line between the weak-only and strong-only operating points: a router that
ignores the query and mixes the two models at random lands on it, and any
router that reads the query must lie above it in the accuracy-against-cost
plane to be worth its cost. The **oracle bound** is $p\_S + \min(\delta, q)$:
$p\_S$ is the strong model's accuracy, $\delta$ the fraction of queries the
weak model answers correctly where the strong model is wrong, and $q$ the
fraction of queries the cascade can afford to escalate — an oracle that knows
which queries the weak model gets right improves on the strong model by at
most the smaller of the two. The evaluation of a confidence router and a
learned router against these two lines — accuracy against mean cost per query
for Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B on a verifiable task, with paired
intervals over items — is the open exercise; the committed per-item outputs
`lm-cascade-items` are generated with `d2l.generate(..., return_logprobs=True)`
and scored with `d2l.extract_answer`, so the exercise runs without a live
model. The rest of this section is about serving adapters of one base model;
routing between base models is the same batching stack asked at the model
level.

The accuracy-cost picture is a plane with the cheap model's operating point,
the strong model's operating point and the random-mixing line between them; a
router's curve is a path above that line from one point to the other, and its
quality is the area between its curve and the line — the accuracy it buys per
unit cost. A cascade has two thresholds to tune: the confidence at which to
escalate and the cost budget $q$; a router has one decision per query and no
strong model call on the queries it does not route. The oracle bound
$p_S + \min(\delta, q)$ says the most a cascade can gain over the strong
model is the smaller of the weak model's unique-correct fraction and the
escalation budget, so a task where the weak model is rarely right where the
strong model is wrong has little room for a cascade, and a task where it is
often right in exactly those places has the most. The exercise's per-item
outputs let the reader draw both curves without a live model.

### What the Notebook Measures <a id="adapt-notebook" name="adapt-notebook"></a>

The notebook asks how decode step time grows with the number of distinct
adapters in a batch, and whether the batched engine holds its goodput where
the serial one loses it. The model is Qwen3-0.6B through `RaggedLM` with
`d2l.attach_adapters`; the adapters are rank-16 adapters on all seven
projections — random adapters for timing, and the trained rank-8 adapter
`lm-lora-r1-demo` of 7.4 zero-padded to 16 for correctness; the pool holds 16
slots over 64 adapters in host memory. The correctness cell checks that each
mode equals the merged-weight output for each adapter's tokens (float32,
`atol = rtol = 1e-5`), equals PEFT for one adapter, and equals the base for
tokens with adapter id $-1$; the prefix cache cell checks the hit under
adapter $a$, the miss under adapter $b$, and the cache without the key
returning wrong tokens once. The microbenchmark measures step time at $T =
32$ for $A\_{\text{dist}}$ in $\lbrace 1, 2, 4, 8, 16, 32 \rbrace$ under
grouped, gathered, dense-masked, base-only and serial-merge modes, and fits
the slope against the ideal 0.0229 per adapter. The curves run the 13.2
scheduler with adapters assigned by Zipf popularity over 64 adapters on the
clipped Azure conversation trace, at six loads and with three engines —
base-only, batched, serial merge; the pool's hit rate against slots is plotted
with Che's curve, and the simulator sweeps with the fitted overhead and three
live loads calibrate the curves.

The claims that survive the noise are six. Grouped step time grows about
linearly in $A\_{\text{dist}}$ with a slope near the ideal bytes times a
measured inefficiency. Gathering costs a constant proportional to $T$ even at
one adapter. Dense masking costs a constant in the resident count $N$. Serial
merging scales as $A\_{\text{dist}}$, measured. Under Zipf popularity the
batched engine's goodput stays near the base-only engine's across the load
range while the serial engine's saturation falls with the number of distinct
adapters in flight, measured. And the pool's hit rate follows Che's
approximation within a few points and load stalls are negligible for the
20.2 MB adapters, measured, while the 349 MB rank-64 adapter on the 8B base
is arithmetic in a table. The reused pieces are `d2l.LoRALinear` and
`d2l.add_lora` of 7.4, `d2l.RaggedLM`, `d2l.StepBatch.adapter_ids`,
`d2l.ContinuousScheduler`, `d2l.ServeStepModel` and `d2l.SimExecutor` of
13.2, `d2l.RadixCache(key_prefix=...)` and `d2l.che_hit_rate` of 13.4,
`d2l.replay` and `d2l.latency_report` of 13.1, and the hardware chapter's
host-to-device bandwidth for the load times.

<!-- Figure slot: fig_lm_lora_batch: one step's tokens grouped by adapter, the shared base product and the per-adapter low-rank products. -->
<!-- Figure slot: fig_lm_lora_modes: decode step time relative to base-only against distinct adapters for the four modes with the ideal-bytes line. -->
<!-- Figure slot: fig_lm_lora_goodput: goodput against offered load for the three engines, and pool hit rate against slots with Che's curve. -->

### Bytes of Heterogeneous Batching <a id="adapt-derivation" name="adapt-derivation"></a>

The byte account of a projection with base weight $W$ of shape
$[d\_{\text{out}}, d\_{\text{in}}]$, rank $r$, batch $T$, $A\_{\text{dist}}$
distinct adapters and $N$ resident adapters is four terms against the base's
$W$-read of $2 d\_{\text{in}} d\_{\text{out}}$ bytes. **Grouped** reads the
base weights once and each distinct adapter's $A\_a$ and $B\_a$ once:

$$B\_{\text{grouped}} = 2 d\_{\text{in}} d\_{\text{out}} +
2 A\_{\text{dist}} r (d\_{\text{in}} + d\_{\text{out}}).$$

**Gathered per token** reads the adapter's factors per token, so its adapter
term is $2 T r(d\_{\text{in}} + d\_{\text{out}})$ and its overhead grows with
the batch $T$ rather than the distinct count; **dense masking** reads all $N$
resident adapters' factors via the full dense matrices, $2 N r(d\_{\text{in}} +
d\_{\text{out}})$, growing with the pool $N$ rather than the batch; and
**serial merging** serves one adapter per pass, so with $A\_{\text{dist}}$
adapters in flight it costs about $A\_{\text{dist}}$ weight passes — each pass
reads the base weights again — against grouped's one pass plus the small
adapter terms. Summed over the seven adapted projections, the adapter term's
ratio to the base term is

$$\frac{\text{adapter bytes}}{\text{base bytes}} = 0.0229\\,A\_{\text{dist}}$$

for grouped at Qwen3-0.6B's seven projections and $r = 16$ (the
0.0229 per adapter is $\sum\_{\text{proj}} r(d\_{\text{in}} + d\_{\text{out}})
/(d\_{\text{in}} d\_{\text{out}})$ with BF16's factor two cancelling), and
the same 0.0229 multiplies $N$ for dense and $T$ for gathered. The grouped
overhead doubles the step's weight bytes at $A\_{\text{dist}} = 1/0.0229
\approx 44$ distinct adapters, which is the break-even number the notebook's
slope checks; the dense mode doubles at $N \approx 44$ resident; the gathered
mode doubles at $T \approx 44$ tokens regardless of how few adapters are
present. Serial merging loses for every $A\_{\text{dist}} \ge 2$: at two
adapters it pays two full weight passes against grouped's one pass plus
$2 \times 0.0229 = 4.6\\%$ of a pass, and merging one dominant adapter into a
separate pass never pays at decode for the same reason — the separate pass
adds nearly a full base-weight read (the decoded step reads all the weights,
1.19 GB for Qwen3-0.6B) while the batched low-rank term for even a few
adapters costs 0.0229 of that per adapter, and the arithmetic per token is
unchanged. Merging pays only when an adapter's traffic is so dominant that
its replica serves no other adapter at all — one merged copy per replica,
with the unmerged pool not involved — which is the traffic-statistic regime
the opening cell's serial engine gets wrong.

The formula's terms are worth reading one by one. The base read $2
d_{\text{in}} d_{\text{out}}$ is independent of $T$: the base matrix is read
once for the whole step, and every token's row multiplies it from registers or
cache, so batching lowers the base bytes per token by the batch. The grouped
adapter term $2 A_{\text{dist}} r(d_{\text{in}} + d_{\text{out}})$ is also
independent of $T$: each distinct adapter's factors are read once, and the
tokens of its segment reuse them, so a batch of many tokens from a few
adapters pays the same adapter bytes as one token from each. The gathered
term grows with $T$ because each token's gather reads its adapter's row; the
dense term grows with $N$ because the dense product reads every resident
adapter's factors for every token, masked or not. The derivation's per-adapter
constant 0.0229 is the sum over the seven projections of $r(d_{\text{in}} +
d_{\text{out}})/(d_{\text{in}} d_{\text{out}})$; the numerator is the
adapter's two factors' rows and columns, the denominator the base weight's
rows times columns, and the ratio is small because the base weight is a full
matrix while the adapter factors are low-rank strips. A rank $r$ doubles the
constant; halving the rank halves it; and a target-module set with fewer
projections lowers it proportionally.

### Rank Heterogeneity: Padding against Grouping <a id="adapt-rank" name="adapt-rank"></a>

Adapters need not share a rank, and a batch that carries ranks 8, 16, 32 and
64 together exposes the difference between padding and grouping. A batched
kernel that stacks the adapters' factors into one array must pad every
adapter to the largest rank $r\_{\max}$ of the stack, so every adapter's
bytes are charged at $r\_{\max}$ even when its own rank is smaller: for one
adapter of each rank $\lbrace 8, 16, 32, 64 \rbrace$, padding to
$r\_{\max} = 64$ reads $4 \times 64 = 256$ rank-units against the true
$8 + 16 + 32 + 64 = 120$, a padded overhead of $256/120 = 2.13$ times the
unpadded bytes — 113% extra. **Grouping by rank** instead runs the kernel per
distinct rank (or uses a kernel with per-adapter offsets and ranks, as
Punica's SGMV does), reading each adapter at its own rank and paying the
launch per rank group rather than per adapter. The padding overhead's formula
is $\sum\_i r\_{\max} / \sum\_i r\_i$ for $i$ the adapters in the batch, and
it is the reason a server with mixed-rank adapters should either group by
rank or pad only to the rank buckets it serves (rank-8 and rank-64 buckets
separately). The exercise measures rank heterogeneity by padding against
grouping by rank on the same batch and reports both the bytes and the step
time; the notebook's timing adapters are all rank 16 so that the slope's
0.0229 is the clean ideal, and the rank-8 trained adapter is zero-padded to
16 for correctness only.

A server with a mix of ranks can bucket the pool by rank rather than pad
every adapter to the largest: one bucket of rank-8 and rank-16 adapters,
another of rank-32 and rank-64, each bucket's kernel stack reads its members
at their own ranks or at the bucket's maximum. The extreme is one bucket per
rank, which reads every adapter at exactly its rank and pays the launch per
rank; the grouping-by-rank exercise measures the middle ground. The padded
rank's cost is also paid in the pool's memory: a rank-8 adapter padded to rank
64 occupies four times its unpadded bytes in the stacked matrices, so a pool
of mixed-rank adapters that stores padded copies wastes memory as well as
bandwidth; storing each adapter at its own rank and padding only inside the
kernel's temporary stack avoids both.

### Worked Cases: T = 32, Four Adapters and a Rank-64 Adapter <a id="adapt-worked" name="adapt-worked"></a>

**Ranking the three modes at $T = 32$, $A\_{\text{dist}} = 4$, $N = 16$.**
The adapter bytes relative to the base pass are 0.0229 times the count each
mode multiplies: grouped $0.0229 \times 4 = 0.0916$ (9.2% of the base bytes),
dense $0.0229 \times 16 = 0.366$ (36.6%), gathered $0.0229 \times 32 = 0.733$
(73.3%), and serial merging about $A\_{\text{dist}} = 4$ weight passes
(roughly 4 times the base bytes). Ranked by bytes, grouped is smallest, then
dense, then gathered, then serial. Ranked by launches per projection: gathered
is one launch, dense two dense products, grouped two small products per
adapter segment ($2 \times 4 = 8$ launches, unless a fused kernel runs the
segments in one launch), and serial merging the merge and unmerge work plus a
pass per adapter. The ranking is the trade the mode choice reads: at this
small $T$ and small $A\_{\text{dist}}$, grouped has the fewest bytes but the
most launches, gathered has one launch and the most bytes of the three,
and dense sits between; the reference grouped mode's eight launches can make
it slower than dense masking at this size, and the fused SGMV kernel is the
remedy named rather than a tuned reference.

**The opening cell's memory and serial engine.** Eight full copies of
Qwen3-0.6B's 1.19 GB BF16 weights are 9.52 GB; one base plus eight rank-16
adapters of 20.2 MB is $1.19 + 0.162 = 1.35$ GB, a saving of 8.17 GB and the
difference between fitting on one 16 GB GPU and not. The serial engine's merge
pass reads and writes the adapted blocks' 0.88 GB of weights, 1.76 GB of
traffic at 1 TB/s, about 1.8 ms per merge or unmerge against a decode step of
about 1.5 ms; with eight adapters interleaving the engine pays a merge or
unmerge near every step and its throughput falls, while the batched engine
runs all eight adapters from the single 1.19 GB base and pays the 20.2 MB
adapters' bytes instead. If the trained `lm-lora-r1-demo` adapter is
unavailable, the correctness cell trains three one-epoch adapters of about two
minutes each; the timing adapters are random and the sizes are the same.

**A rank-64 adapter on Qwen3-8B.** Qwen3-8B has 36 layers, hidden width
4,096, intermediate width 12,288, a query/output width of 4,096 and
key/value widths of 1,024; its seven adapted projections' $d\_{\text{in}} +
d\_{\text{out}}$ sum to $8{,}192 + 5{,}120 + 5{,}120 + 8{,}192 + 16{,}384 +
16{,}384 + 16{,}384 = 75{,}776$ per layer, or $75{,}776 \times 36 =
2{,}727{,}936$ over the model. At rank $r = 64$ an adapter on all seven
projections has $64 \times 2{,}727{,}936 = 174{,}587{,}904$ parameters, or
$2 \times 174{,}587{,}904 = 349.2$ MB in BF16. Loading it at the notebook's
25 GB/s host-to-device bandwidth takes $349.2\\,\text{MB}/25\\,\text{GB/s} =
14.0$ ms; at 5 GB/s it takes 69.8 ms. Against the 0.8 ms of a 20.2 MB
rank-16 adapter on Qwen3-0.6B, the rank-64 adapter is the case where a pool
miss is a visible stall and prefetching matters; the sizes also show why a
server with many rank-64 adapters on an 8B base cannot keep many resident —
$349$ MB a slot times $N$ slots against the GPU's memory left after a 16 GB
base model.

**The break-even between serial merging and grouped batching.** Serial
merging serves one adapter at a time by merging it into the base: with
$A\_{\text{dist}}$ adapters in flight a step (or a switch) pays about
$A\_{\text{dist}}$ weight passes, each reading the base weights once.
Grouped batching pays one base pass plus $0.0229 A\_{\text{dist}}$ of a pass.
At $A\_{\text{dist}} = 2$: serial pays about 2 base passes, grouped pays
$1 + 2(0.0229) = 1.046$ base passes, so grouped is cheaper; the gap widens
with $A\_{\text{dist}}$. Merging one dominant adapter into a separate pass
never pays at decode because the separate pass adds a full base-weight read
while keeping the dominant adapter in the shared batch would add only
$0.0229$ of a pass; merging is for the replica that serves that one adapter
and no other, where there is no second pass.

**The pool's hit rate at 16 slots and 64 adapters.** Under Zipf(1)
popularity over 64 adapters, Che's capacity equation at $C = 16$ slots gives
$A(16) = 5.706$ and a request-weighted hit probability of about 0.592; at 16
slots the pool serves just under three fifths of requests from a resident
adapter, and the remaining two fifths pay the adapter load. For the 20.2 MB
rank-16 adapters at 25 GB/s that load is 0.8 ms, small against the step, so
the miss's stall is negligible; the measured hit rate follows Che within a
few points across the slot sweep, and prefetching the next waiting requests'
adapters covers the misses that remain.

### The Evaluation Protocol and Artifacts <a id="adapt-protocol" name="adapt-protocol"></a>

The protocol fixes the model, the adapters and the exactness order. The model
is Qwen3-0.6B through `RaggedLM` with `d2l.attach_adapters`; the timing
adapters are rank-16 adapters on all seven projections drawn at fixed seeds;
the correctness adapter is the trained rank-8 `lm-lora-r1-demo` of 7.4
zero-padded to 16, and if it is unavailable three one-epoch adapters are
trained (about two minutes each) for correctness while the random adapters
serve for timing. The pool holds 16 slots over 64 adapters in host memory;
the host-to-device bandwidth for the load times is the hardware chapter's
measured row. The correctness cells run before timing: each mode equals the
merged-weight output for each adapter's tokens in float32 at `atol = rtol =
1e-5`, equals PEFT for one adapter, and equals the base for adapter id $-1$;
the prefix cache cell checks the hit under adapter $a$, the miss under $b$,
and the wrong tokens from a cache without the key once.

The microbenchmark measures step time at $T = 32$ for $A\_{\text{dist}}$ in
$\lbrace 1, 2, 4, 8, 16, 32 \rbrace$ under grouped, gathered, dense-masked,
base-only and serial-merge modes, with the fitted slope against the ideal
0.0229 per adapter and the launches per mode reported; the rank heterogeneity
measurement (padding against grouping by rank) and the prefetching cell are
exercises. The curves run the 13.2 scheduler with adapters assigned by Zipf
popularity over 64 adapters on the clipped Azure conversation trace at six
loads, three engines (base-only, batched, serial merge), with the simulator
sweeps using the fitted overhead and three live loads calibrating them; every
curve is reported as goodput, tail time to first token and tail time to first
token with intervals over seeds. vLLM's adapter serving
(`--enable-lora`, `--max-loras`, `--max-lora-rank`) is the production
comparison at the pinned version and is read from the committed artifact or
run live. The artifacts are `lm-multilora-timing` (the microbenchmark rows,
the fitted slopes, the launches and the pool hit rates) and `lm-cascade-items`
(the committed per-item outputs of the routing exercise); the figures draw
the batch diagram, the mode curves and the goodput curves from the same rows.

The notebook's statistical protocol is 13.1's: each microbenchmark point is
repeated with warm-up discarded and minimum and maximum reported; the curves'
loads are six from 0.2 to 1.3 of each engine's saturation with three seeds
from three trace windows; the hit-rate sweep of the pool is the simulator's
five seeds; and the live points are three loads compared with the simulator's
band, with a point outside the band widened by 15% flagged. The serial
engine's curve is the reference's behavior with merge and unmerge on every
switch; the vLLM adapter-serving rows at the pinned flags are read from the
committed artifact and marked as the production comparison, not run inside the
reference notebook's timing loop. The artifacts record the adapter seeds, the
ranks, the pool slot count and the host-to-device bandwidth row with every
row.

### Related Methods and Contrasts <a id="adapt-relations" name="adapt-relations"></a>

The section's systems are **S-LoRA**, which introduced unified paging of many
concurrent adapters and heterogeneous batching and named the bytes-per-adapter
cost, and **Punica**, which introduced the segmented gather-matrix-vector
kernel (SGMV) and multi-tenant adapter scheduling; the production kernels —
SGMV, BGMV and an engine's fused form — are fused versions of the grouped and
gathered modes. vLLM's [LoRA Adapters](https://docs.vllm.ai/en/latest/features/lora.html)
is adapter serving in a production engine, with `--enable-lora`,
`--max-loras` and `--max-lora-rank` as the flags the notebook compares
against. **RouteLLM** is the learned-router framework and **FrugalGPT** the
cascade paper behind the routing paragraph and the open exercise; the
evaluation's oracle bound and random-mixing line are the section's own
framing of their accuracy-cost trade. The low-rank layer, its scale, its
merge and unmerge are
[Low-Rank Adaptation](24_chapter_lm-07-finetuning.md#sec_lm_lora)'s — the
`d2l.LoRALinear` and `d2l.add_lora` of 7.4 — and the low-rank update itself
is the SVD low-rank approximation's relative in
[Singular Value Decomposition and Low-Rank Approximation](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank).

The rest of the chapter is the section's neighbourhood. The ragged step, the
`StepBatch` and the scheduler are
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)'s;
the prefix cache keys and Che's approximation are
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching)'s;
the cache blocks that share a pool with adapter weights are
[Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv)'s;
the objectives and goodput curves are 13.1's; the tensor-parallel and
expert-parallel layouts a multi-adapter server runs on are
[Tensor and Expert Parallelism for Serving](24_chapter_lm-13-serving-07-tensor-and-expert-parallelism-for-serving.md#sec_lm_distributed_serving)'s;
the hardware chapter's decode bound is why the bytes per distinct adapter,
not the arithmetic, set the cost at decode
([The Decode Step](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step)),
and its host-to-device bandwidth is the load-time row. The appendix's
[Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
holds the engine landscape; CMU 11-868's LoRA and QLoRA lecture is the course
relative, Thinking Machines' *LoRA Without Regret* is the quality relative
cited from 7.4, and [Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)
describes where adapters enter the production engine loop.

### Limits of the Evidence <a id="adapt-limits" name="adapt-limits"></a>

The evidence is one base model, one host and one benchmark. The model is
Qwen3-0.6B with rank-16 adapters on all seven projections; a larger base, a
different target-module set or a different rank changes the 0.0229 per
adapter — the formula is the derivation, the constant is the notebook's — and
the 8B rank-64 adapter is arithmetic in a table, not a live benchmark. The
timing adapters are random; a trained adapter's factors are the same size, so
the bytes and the time are unaffected, but the correctness adapter is the
trained rank-8 one zero-padded to 16, and the zero-padding makes its rank-8
factors a rank-16 computation whose extra rows are zeros. The host is one
build box; the load times use the hardware chapter's host-to-device
bandwidth, and a machine with a different PCIe link or a different pinned
path moves the 0.8 ms and the 14 ms in proportion.

The reference grouped mode is launch-bound for large $A\_{\text{dist}}$ and
may look worse than dense masking for a small pool; the text says so and
names the fused kernel as the remedy rather than tuning the reference. The
pool's hit rate follows Che's approximation as a model of LRU over adapters
and the load stalls are measured for the 20 MB adapters; the 349 MB rank-64
adapter's load time is arithmetic and its stall is not measured. The pool is a
separate 16-slot array, not the unified paging of adapter weights and cache
blocks that S-LoRA describes; the unified pool is named as the production
form. The serial-merge engine is the book's reference that merges and
unmerges per adapter switch, not a production engine's merged replicas; the
curve shows the wrong regime for a long tail, not the performance of a
merged deployment with one adapter per replica. The routing and cascade
material is one paragraph plus a committed-items exercise; no router is
trained and no cascade is served live in the section's claims, and the
accuracy-cost curves with paired intervals are the exercise. Finally, the
notebook does not test multi-tenant fairness across adapters or the
interaction of adapter pools with preemption and overload (13.5) beyond the
scheduler's pinning rule; those are combinations left to a deployment.

The unified-paging paragraph names S-LoRA's design and the notebook's separate
pool is a simplification; a deployment's unified pool's eviction interacts
with the prefix cache's per-adapter keys in a way the section's separate
arrays do not exercise. The load-time table's larger adapters are arithmetic
from the model configuration and the hardware bandwidth row, not a live stall
measurement; a server with rank-64 adapters on a 16 GB base would find the 14
ms and 70 ms rows matter, and the pool's lookahead is the mitigation. The
exercise's routing and cascade curves are the section's only accuracy-cost
evidence, on committed items rather than a live router; the vLLM flags are
the production comparison, not a full port of the reference modes.

### Open Questions <a id="adapt-open" name="adapt-open"></a>

**Routing and cascades.** The routing paragraph states the random-mixing line
and the oracle bound $p\_S + \min(\delta, q)$ but does not train a router or
serve a cascade; the open exercise draws accuracy against mean cost per query
for a confidence router and a learned router on the committed per-item outputs
of Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B, with paired intervals over items, and
asks when a cascade beats the strong model alone at lower cost. What features
a confidence signal needs, how the threshold moves with the task, and whether
a learned router trained on preference data generalizes to the verified task
are the open questions the data can answer.

**Fused kernels for grouped and gathered adapters.** The reference grouped
mode's launches grow with $A\_{\text{dist}}$ and the gathered mode's bytes grow
with $T$; a fused kernel that reads each adapter's factors once, handles
per-adapter ranks and offsets without padding, and fuses the gather or scatter
into the two small products would move the byte and launch curves together.
SGMV, BGMV and DeepEP-style kernels are the production forms; a Triton kernel
built and measured against the reference modes, and the pool size at which
grouped beats dense, is the open kernel exercise.

**The adapter pool's policy.** Least-recently-used eviction with pinning is the
first policy; a pool that knows the Zipf popularity, prefetches the next
waiting requests' adapters, or reserves slots for a tenant's adapters could
raise the hit rate and hide the larger-rank load stalls. The prefetching
exercise at a 70% hit rate is the first measurement; how the lookahead's
depth, the load time and the miss rate trade against the tail time to first
token under a real popularity mix, and how the pool's memory competes with the
KV cache in a unified pool, are open.

**Unified paging and heterogeneous parallel layouts.** S-LoRA pages adapter
weights and cache blocks in one pool; the section's pool is separate. How a
unified pool's eviction treats an adapter block (shared by many requests)
against a cache block (private or prefix-shared), how adapter-aware tensor
parallelism replicates or shards adapter factors, and how an adapter batch
coexists with the expert-parallel layouts of 13.7 are the resource-management
questions a production multi-adapter server faces.

**Prefixes across adapters.** The section answers the closing question
sharply: a prefix computed under one adapter is not shareable with another
without wrong activations, because the adapter changes every later layer's
keys and values. Whether a base-model prefix computed once can be reused
approximately by adapting only the layers or tokens that matter — the
CacheBlend-style partial recomputation applied to adapters — or whether an
adapter's prefix can be stored as a base prefix plus a delta, is not exact
prefix sharing and its quality cost is open; the exact answer remains the
per-adapter key.

### A Checklist for an Adapter Server <a id="adapt-checklist" name="adapt-checklist"></a>

1. **Decide merged against batched by the traffic**, not by the model: if one
   adapter dominates a replica's traffic, a merged copy per replica removes
   the per-token adapter term; if the traffic is a long tail of adapters,
   the unmerged pool pays bytes per distinct adapter and one base weight
   read. Print the break-even: grouped overhead $0.0229 A\_{\text{dist}}$ of
   the base bytes at Qwen3-0.6B's seven projections and $r = 16$, doubling at
   about 44 distinct adapters, and serial merging losing for every
   $A\_{\text{dist}} \ge 2$.
2. **Carry the adapter id per token** in the `StepBatch` (`adapter_ids`, with
   $-1$ for base tokens) and compute the low-rank term in the mode the step's
   shape favors: grouped for few distinct adapters and large $T$, gathered for
   many tokens and a simple launch, dense for a small resident pool; name the
   fused kernel as the production remedy for the reference grouped mode's
   launches.
3. **Check the three modes' exactness before timing**: each mode equals the
   merged-weight output for each adapter's tokens (float32, `atol = rtol =
   1e-5`), equals PEFT for one adapter, and equals the base for adapter id
   $-1$.
4. **Put the adapter in the prefix cache key**: `RadixCache(key_prefix=...)`
   with the adapter id, and a cache without it returns wrong activations, not
   stale ones; test the hit under adapter $a$, the miss under $b$, and the
   wrong-token negative once.
5. **Size the adapter pool by Che's cache curve**: a pool of $N$ slots under
   Zipf popularity has the hit probability of Che at capacity $N$ (about 0.592
   for 16 slots over 64 adapters), and the miss's load is the adapter's bytes
   over the host-to-device link (20.2 MB rank-16 on Qwen3-0.6B loads in 0.8
   ms at 25 GB/s; 349 MB rank-64 on Qwen3-8B in 14 ms at 25 GB/s or 70 ms at
   5 GB/s).
6. **Pin running requests' adapters** so an eviction never removes an adapter
   in use, admit a request only when a slot is free, and prefetch the next
   $k$ waiting requests' adapters on a second stream to hide the miss's load;
   report the tail time to first token against the miss rate and load time.
7. **Bucket or group by rank** rather than padding every adapter to
   $r\_{\max}$: padding ranks $\lbrace 8, 16, 32, 64 \rbrace$ to 64 reads
   256 rank-units against 120, 2.13 times the bytes; group by rank or use a
   kernel with per-adapter offsets.
8. **Count all three modes' bytes before choosing**: grouped
   $2 A\_{\text{dist}} r(d\_{\text{in}} + d\_{\text{out}})$, gathered
   $2 T r(d\_{\text{in}} + d\_{\text{out}})$, dense
   $2 N r(d\_{\text{in}} + d\_{\text{out}})$ against the base's
   $2 d\_{\text{in}} d\_{\text{out}}$ per projection; at $T = 32$,
   $A\_{\text{dist}} = 4$, $N = 16$, grouped is 9.2% of the base bytes,
   dense 36.6%, gathered 73.3%, serial about four weight passes.
9. **Report the goodput against base-only and serial merge**: under Zipf
   popularity the batched engine's goodput stays near the base-only engine's
   across the loads while the serial engine's saturation falls with the
   adapters in flight; quote the pool hit rate and the load stalls beside the
   curve.
10. **State what the evaluation does not cover**: one base model and one host,
    random rank-16 timing adapters, zero-padded trained adapter for
    correctness, separate pool rather than unified paging, arithmetic rank-64
    load time, and the routing and cascade exercise with its committed items
    rather than a trained router.

### What the Section Establishes <a id="adapt-closing" name="adapt-closing"></a>

An adapter's projection is $y = x W^{\mathsf{T}} + s (x A\_a^{\mathsf{T}})
B\_a^{\mathsf{T}}$: the base term is shared by every token of the step and
only the low-rank term depends on the request, so adapters sharing a base
model can share one batch at the cost of bytes per distinct adapter, not
per-token arithmetic. Merged serving folds one adapter into a replica's
weights and is free per token but serves one adapter; unmerged serving keeps
one base and pays $2 r(d\_{\text{in}} + d\_{\text{out}})$ BF16 bytes per
adapted projection per distinct adapter, and the choice is a traffic
statistic — merging for a dominant adapter, batching for a long tail. The
three modes compute the batched term as grouped (each adapter read once,
$2 A\_{\text{dist}} r(d\_{\text{in}} + d\_{\text{out}})$ bytes), gathered
per token ($2 T r(\cdot)$, growing with the batch) or dense-masked
($2 N r(\cdot)$, growing with the resident pool), with SGMV and BGMV as the
production fused kernels; over Qwen3-0.6B's seven projections at $r = 16$ the
grouped overhead is 0.0229 $A\_{\text{dist}}$ of the base bytes, doubling at
about 44 distinct adapters, while serial merging pays about $A\_{\text{dist}}$
weight passes and loses for every $A\_{\text{dist}} \ge 2$; at $T = 32$,
$A\_{\text{dist}} = 4$, $N = 16$ the byte ranking is grouped (9.2%), dense
(36.6%), gathered (73.3%), serial (about four passes), and the launch ranking
prefers gathered. In the engine the adapter id is a per-token field of the
step batch, adapters live in a pinned LRU pool whose hit rate follows Che's
curve (about 0.592 for 16 slots over 64 Zipf adapters) with prefetching to
hide the load (20.2 MB in 0.8 ms at 25 GB/s; the rank-64 Qwen3-8B adapter,
349 MB, loads in 14 ms at 25 GB/s or 70 ms at 5 GB/s), and mixed ranks are
grouped or bucketed rather than padded to $r\_{\max}$ (padding ranks 8, 16,
32, 64 to 64 reads 2.13 times the bytes). The closing question has a sharp
answer: a prefix computed under one adapter is worth nothing to another,
because the adapter changes every later layer's keys and values, so the prefix
cache's key carries the adapter id and a cache without it returns wrong
activations; routing between models and cascades — the cheap model, the
confidence signal, the random-mixing line and the oracle bound $p\_S +
\min(\delta, q)$ — is the section's one-paragraph relative and its open
exercise.

### Notation for This Section <a id="adapt-notation" name="adapt-notation"></a>

| symbol | meaning |
|---|---|
| $W$, $A\_a$, $B\_a$ | base weight $[d\_{\text{out}}, d\_{\text{in}}]$; adapter factors $[r, d\_{\text{in}}]$ and $[d\_{\text{out}}, r]$ |
| $r$, $s$, $\alpha$ | adapter rank; scaling $s = \alpha/r$ |
| $T$ | tokens in the step |
| $A\_{\text{dist}}$, $N$ | distinct adapters in the step; resident adapters in the pool |
| $d\_{\text{in}}$, $d\_{\text{out}}$ | input and output widths of a projection |
| $r\_{\max}$ | largest rank in a padded batch |
| $p\_S$, $\delta$, $q$ | strong-model accuracy; weak-right-strong-wrong fraction; escalation fraction |
| $N$ slots | adapter pool capacity (16 over 64 adapters in the notebook) |

### Reading the Section's Claims <a id="adapt-reading" name="adapt-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the projection $y = x W^{\mathsf{T}} + s (x A\_a^{\mathsf{T}})
B\_a^{\mathsf{T}}$, the bytes of the three modes
$2 A\_{\text{dist}} r(\cdot)$, $2 T r(\cdot)$ and $2 N r(\cdot)$ against the
base's $2 d\_{\text{in}} d\_{\text{out}}$, the 0.0229 per adapter over
Qwen3-0.6B's seven projections at $r = 16$ and the break-even near 44
adapters, the adapter sizes and load times (20.2 MB and 0.8 ms for rank 16 on
Qwen3-0.6B; 349 MB and 14 ms at 25 GB/s or 70 ms at 5 GB/s for rank 64 on
Qwen3-8B), the padded-rank overhead 2.13 for ranks 8, 16, 32 and 64, and the
routing paragraph's random-mixing line and oracle bound $p\_S + \min(\delta,
q)$ — are derivations, and the worked cases check them on numbers small
enough to recompute. The **implementation checks** — each mode equal to the
merged-weight output for each adapter's tokens at `atol = rtol = 1e-5`,
equal to PEFT for one adapter, equal to the base for adapter id $-1$, the
prefix cache's hit under $a$ and miss under $b$, and the cache without the
key returning wrong tokens — are exact to tolerance and fail loudly. The
**model claims** — grouped step time growing about linearly in
$A\_{\text{dist}}$ with a slope near the ideal bytes times a measured
inefficiency, gathering costing a constant proportional to $T$ even at one
adapter, dense masking a constant in $N$, serial merging scaling as
$A\_{\text{dist}}$, the batched goodput staying near base-only under Zipf
popularity while the serial engine's saturation falls, and the pool's hit
rate following Che within a few points with negligible load stalls for the
20.2 MB adapters — are measured on Qwen3-0.6B with the clipped Azure trace
under the stated protocol, with vLLM's adapter serving read from the committed
artifact or run live and the 349 MB load time arithmetic in a table. The
**directions from the literature** — S-LoRA's unified paging and
heterogeneous batching, Punica's SGMV kernel and multi-tenant scheduling,
RouteLLM's routers and FrugalGPT's cascades, and vLLM's adapter-serving flags
— are stated where the section's measurement agrees; the magnitudes are the
notebook's and the host's.

### Summary <a id="summary-9" name="summary-9"></a>

- An adapter's projection is
  $y = x W^{\mathsf{T}} + s (x A\_a^{\mathsf{T}}) B\_a^{\mathsf{T}}$; the
  base term is shared by every token and the low-rank term is per request, so
  adapters sharing a base can share one batch at the cost of bytes per
  distinct adapter, not per-token arithmetic. Merged serving is free per token
  but one adapter per replica; unmerged serves a long tail from one base.
- Three modes: grouped by adapter ($2 A\_{\text{dist}} r(d\_{\text{in}} +
  d\_{\text{out}})$ bytes, each adapter read once, launches per adapter),
  gathered per token ($2 T r(\cdot)$, one launch, bytes grow with the batch)
  and dense-masked ($2 N r(\cdot)$, bytes grow with the resident pool);
  SGMV and BGMV are the production fused kernels.
- Over Qwen3-0.6B's seven projections at $r = 16$ the grouped overhead is
  0.0229 $A\_{\text{dist}}$ of the base bytes, doubling at about 44 distinct
  adapters; serial merging pays about $A\_{\text{dist}}$ weight passes and
  loses for every $A\_{\text{dist}} \ge 2$; at $T = 32$, $A\_{\text{dist}} =
  4$, $N = 16$ the ranking is grouped (9.2%), dense (36.6%), gathered
  (73.3%), serial (about 4 passes).
- In the engine the adapter id is a per-token `adapter_ids` field; a 16-slot
  pool over 64 Zipf adapters follows Che (about 0.592 hit probability) with
  LRU eviction, pinning of running requests and prefetching. A 20.2 MB
  rank-16 adapter loads in 0.8 ms at 25 GB/s; a 349 MB rank-64 adapter on
  Qwen3-8B loads in 14 ms at 25 GB/s or 70 ms at 5 GB/s. Padding ranks 8, 16,
  32, 64 to 64 reads 2.13 times the bytes; group or bucket by rank.
- A prefix computed under one adapter is worth nothing to another: the adapter
  changes every later layer's keys and values, so the prefix cache's key
  includes the adapter id and a cache without it returns wrong activations.
- Routing between models and cascades is the one-paragraph relative: a cheap
  model answers and escalates on confidence, a router picks the model before
  generating; the random-mixing line and the oracle bound $p\_S +
  \min(\delta, q)$ frame the exercise's accuracy-cost curves.
- The notebook checks the three modes' exactness and the cache key first, then
  measures the microbenchmark over $A\_{\text{dist}}$ 1 to 32 at $T = 32$, the
  Zipf curves over 64 adapters for base-only, batched and serial engines, and
  the pool hit rate against Che's curve.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. **(check) A rank-64 adapter on Qwen3-8B.** Compute the BF16 size of a
   rank-64 adapter on all seven projections of Qwen3-8B (36 layers, hidden
   4,096, intermediate 12,288, key/value width 1,024) and its load time at 25
   and 5 GB/s.
1. **(check) Ranking the three modes.** For $T = 32$, $A\_{\text{dist}} = 4$
   and $N = 16$, rank grouped, gathered, dense-masked, base-only and serial
   merge by bytes and by launches, and say which mode a fused kernel changes.
1. **(derive) The break-even for serial merging.** Derive the break-even
   number of adapters for serial merging against grouped batching, and explain
   why merging one dominant adapter into a separate pass never pays at decode.
1. **(derive) The padded-rank overhead.** Derive the padded-rank overhead when
   ranks $\lbrace 8, 16, 32, 64 \rbrace$ share a batch at $r\_{\max}$, and
   evaluate it against grouping by rank.
1. **(measure) Rank heterogeneity.** Measure rank heterogeneity by padding
   against grouping by rank on the same batch of mixed-rank adapters, and
   report bytes and step time for both.
1. **(measure) Prefetching the next adapters.** Prefetch the next $k$ waiting
   requests' adapters on a second stream and measure the tail time to first
   token at a 70% pool hit rate, predicting the stall from the miss rate and
   the load time first.
1. **(open) Routing between models and cascades.** For Qwen3-0.6B, Qwen3-1.7B
   and Qwen3-4B on a verifiable task, draw accuracy against mean cost per
   query for a confidence router and a learned router against the
   random-mixing line and the oracle bound $p\_S + \min(\delta, q)$, with
   paired intervals over items, and say when a cascade beats the strong model
   alone at lower cost.
1. **(check) The opening cell's memory and pool hit rate.** Compute the memory
   of eight full copies of Qwen3-0.6B against one base plus eight rank-16
   adapters (20.2 MB each), and Che's hit probability for the 16-slot pool
   over 64 Zipf adapters.
