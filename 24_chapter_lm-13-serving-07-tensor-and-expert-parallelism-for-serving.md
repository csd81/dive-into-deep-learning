## Tensor and Expert Parallelism for Serving <a id="sec_lm_distributed_serving" name="sec_lm_distributed_serving"></a>

The reader has a 30-billion-parameter mixture model whose 61 GB of weights do
not fit one 40 GB GPU. The opening cell prints, from the configuration and the
datasheet alone, what one 8-GPU node holds under five layouts — replicas,
tensor-parallel groups of 2, 4 and 8, and data-parallel attention with the
experts spread over 8 — columns of weights per GPU, cache bytes per token per
GPU and total cache tokens. The replica layout does not fit: 61 GB is past a
40 GB card. The others differ by several times in cache capacity, and the
8-way tensor split stores every KV head twice because the model has four
key–value heads and the split's degree is eight. Which layout serves a
workload best, and how can that be known without trying all of them? The
answer is a traffic-and-capacity accounting per layout and a fitted mixture
step model that predicts the crossover. Should prefill and decode share a
layout at all? That is the question
[Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
takes up.

### Why Serving Differs from Training <a id="dist-differs" name="dist-differs"></a>

A training step runs a backward pass, holds an optimizer state three or four
times the weights, and moves layer-sized tensors between GPUs; its
collectives are large enough that their bandwidth dominates and their latency
hides behind long matrix multiplies. A serving decode step has no backward
pass and no optimizer state, its messages are tiny — a decode step of $b$
requests moves $b \times d$ activations of width $d$ per layer, a few
kilobytes where training moves megabytes — and its objective is a latency
percentile, not a throughput average. The **latency** of a collective,
$\alpha$ in the hardware chapter's alpha-beta model, therefore matters as much
as its bandwidth $\beta$: a 48-layer model with two collectives per layer
issues 96 all-reduces or all-to-alls per decode step, and at batch one each
collective's latency is the step's cost while its bytes are negligible.
"More GPUs, lower latency" holds only while the collective latency is small
against the step; at small batch the latency, not the bandwidth, is the cost,
and a layout's 96 collectives can be slower than a single GPU that would have
fit the model.

The hardware chapter's
[The Decode Step](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step)
and [The Throughput-Interactivity Frontier](24_chapter_lm-05-hardware.md#subsec_lm_hw_frontier)
give the single-GPU step-time model, and
[Multi-GPU from First Principles](19_chapter_computational-performance.md#sec_multi_gpu)
gives the alpha-beta model of a collective: a message of $V$ bytes costs
$\alpha + V/\beta$ seconds on the link. The section's fitted mixture step
model combines the two: a layout contributes its per-GPU weight bytes and
cache bytes per token, its collectives' $\alpha$ and $\beta$ rows from the
hardware chapter's `alpha_beta.json`, and the distinct experts a batch reads;
the resulting prediction ranks the layouts before any GPU is used. The
contrast with training is also why the parallel strategies differ: training's
tensor parallelism splits the matmul fuel and hides the all-reduce behind the
long backward, while serving's tensor parallelism splits the weight bytes read
per step and cannot hide 96 small collectives behind a step that is only a
few milliseconds long.

The scale of the difference is two numbers. A training step moves layer
activations of $b n d$ bytes and its collectives are bandwidth-bound; a decode
step at batch $n$ moves $n d$ bytes per layer — for $n = 1$ and $d = 2{,}048$
that is 4 KB per all-reduce against megabytes in training — and at a
per-collective latency of 5 µs the 96 collectives cost 480 µs before any
compute, longer than the roughly 21 µs of arithmetic a single token's
3.3-billion-parameter active path takes on the A100's 312 TFLOP/s. The
step-time model therefore puts the collective's $\alpha$ term beside the
roofline's memory and compute terms, and a layout that multiplies collectives
(a higher tensor degree) pays its latency at every layer while a layout that
keeps attention local (expert parallelism) pays only the dispatch and
combine.

### Tensor Parallelism for Decode <a id="dist-tp" name="dist-tp"></a>

Tensor parallelism splits each layer's weight matrices across $t$ ranks, the
column- and row-parallel structure of
[Tensor and Sequence Parallelism](24_chapter_lm-06-parallelism.md#sec_lm_tensor_parallel)
restated in one sentence per projection: the query/key/value and gate/up
projections are column-parallel (each rank holds a column slice and produces a
slice of the output), the output and down projections are row-parallel (each
rank holds a row slice and produces a partial sum), and each row-parallel
projection's partial sum is reduced across the ranks by an all-reduce. Two
all-reduces per layer — one after the attention's output projection and one
after the feed-forward's down projection — are therefore the collectives of a
tensor-parallel decode step, 96 of them for a 48-layer model. Each all-reduce
runs a ring over $t$ ranks as in
[eq_ring_traffic](19_chapter_computational-performance.md#eq_ring_traffic):
for a vector of $d$ BF16 elements ($2d$ bytes), a ring all-reduce moves
$2(t - 1)/t \times 2d$ bytes per rank per all-reduce, and the two per layer
therefore send

$$\text{TP bytes per rank per token per layer} = \frac{8 d (t - 1)}{t},$$

with the aggregate over the $t$ ranks $8 d (t - 1)$. For $d = 2{,}048$ and
$t = 8$ the per-rank figure is $8 \times 2{,}048 \times 7/8 = 14{,}336$ bytes
per token per layer and the aggregate is 114,688 bytes, the numbers the
worked case checks. The message is small because a decode step has one token
per sequence; its latency $\alpha$ is paid on every layer's all-reduce, which
is why 96 collectives' latency can dominate a step at batch one and why the
tensor degree stays inside the fastest link domain — NVLink inside a node
rather than the network between nodes, as the hardware chapter's
[Scale-Up Domains and Scale-Out Networks](24_chapter_lm-05-hardware.md#subsec_lm_hw_scaleup)
explains.

The cache in a tensor-parallel layout splits along the key–value heads and is
**replicated** when the degree exceeds the number of heads. A model with
$H\_{kv}$ key–value heads splits them over $\min(t, H\_{kv})$ ranks' worth of
heads: each rank holds $H\_{kv} / \min(t, H\_{kv})$ of the heads' cache bytes,
so the cache bytes per token per GPU are

$$k\_{\text{KV}}^{\text{gpu}}(t) = \frac{k\_{\text{KV}}}{\min(t, H\_{kv})},$$

and the cache bytes per token summed over the group are
$t / \min(t, H\_{kv}) \times k\_{\text{KV}}$: equal to the model's own cache
when $t \le H\_{kv}$, and larger by the replication factor $t / H\_{kv}$ when
$t \gt H\_{kv}$. Qwen3-30B-A3B has four key–value heads, so a 4-way tensor
group holds one head per rank and a 8-way group also holds one head per rank —
the 8-way split stores every head twice and its per-GPU cache bytes are the
same 24,576 bytes per token as the 4-way split, while the group's total cache
bytes are twice the model's. A second inefficiency appears on the expert's
tile: splitting an expert's wide matrix eight ways leaves each rank a narrow
tile whose arithmetic per byte is smaller than the card's ridge, so the
expert matrix multiply becomes less efficient as the tensor degree grows. The
degree therefore stays at 2 or 4 on an 8-GPU node in practice, with the
remaining degree made up by replicas.

A second trade is KV-head replication on the memory budget: at $t = 8$ the
8-way group's per-GPU cache bytes are 24,576 per token, the same as at $t =
4$, but the group holds twice the model's cache bytes in aggregate, so its
per-GPU capacity in tokens (about 1.32M) is only 1.3 times the 4-way group's
per-GPU capacity (about 1.01M) while it uses all eight GPUs for one model; per
GPU of the node, two 4-way replicas hold about 2.0M tokens on the eight GPUs
against the 8-way group's 1.3M. The tensor degree is chosen for the
step-time benefit at a given batch, not for capacity, and the capacity table
below shows the trade.

### Expert Parallelism with Data-Parallel Attention <a id="dist-ep" name="dist-ep"></a>

An MoE model has an alternative split: put the routed experts on different
ranks and keep attention **data-parallel**. Each rank owns a set of requests,
their cache and a full copy of the attention and other dense weights, and
every rank holds $E / e$ of the $E$ experts when the expert-parallel degree is
$e$. A decode step at a rank runs the attention with its own requests (the
data-parallel part), then **dispatches** each token to the ranks that hold
the top-$k$ experts the router chose, the destination ranks run those experts
on the tokens that arrived, and **combine** sends the expert outputs back to
the owning ranks — the dispatch and combine of
[Expert Parallelism](24_chapter_lm-06-parallelism.md#sec_lm_expert_parallel)
and the mixture layer of [Mixture of Experts (MoE)](17_chapter_transformers-02-scaling-laws.md#sec_moe)
restated in one sentence each. Dispatch and combine are all-to-alls; the
destination is deduplicated, so a token that sends to several experts on the
same remote rank sends its activation once to that rank, not once per expert.
The **pooled batch** the experts see is the sum of all ranks' tokens: each
expert runs on the tokens routed to it from every rank, so the expert's
arithmetic per byte rises with the pooled batch even though each rank's own
batch is small. The cache stays local to the rank that owns the request and
is the full model's cache bytes per token (all four key–value heads) because
the attention is replicated; that is the expert-parallel layout's capacity
advantage and disadvantage in one sentence.

Data-parallel attention ranks step together even when a rank has no requests.
The step is a collective: the all-to-alls of dispatch and combine synchronize
all ranks, and an idle rank participates with a dummy batch of zero or padded
tokens so the collectives complete. The dummy steps cost the idle rank's
compute and link time without producing tokens, and they are the first term a
cost model of the layout must include; the notebook's open exercise adds them
along with the expert tile efficiency. The traffic of an expert-parallel
layer is set by the expected number of remote destinations, derived in
[Traffic and Distinct Experts Derived](#dist-derivation): with $E$ experts,
top-$k$ and $e$ ranks each holding $E/e$ experts, a token's $k$ chosen experts
land on a given other rank with probability
$p = 1 - \binom{E - E/e}{k}/\binom{E}{k}$, so the token has
$(e - 1)p$ remote destinations on average and moves

$$\text{EP bytes per token per layer} = 2 (e - 1) p \times 2 d = 4 d (e - 1) p$$

bytes per layer across dispatch and combine (two directions, two bytes per
BF16 element, $d$ elements per activation). For $E = 128$, $k = 8$ and $e = 8$
the probability is $p = 0.6674$, the expected remote destinations are 4.67,
and the bytes are about 38 KB per token per layer against the tensor split's
114,688 bytes in aggregate — three times less data per token, which is the
traffic argument for the expert-parallel layout at scale. The dispatch latency
is still paid per layer, and the straggler rank that receives the most tokens
sets the layer's time.

The pooled batch is the layout's point. Each rank's own decode batch might be
four requests, but the expert layer sees the sum over all eight ranks — 32
requests' tokens — so a rank that holds a hot expert computes on far more
than its own share, and the all-to-all's destination deduplication keeps the
network traffic proportional to the number of destination ranks (4.67)
rather than the roughly seven remote expert selections a token makes. An
idle rank still joins every dispatch and combine with dummy tokens, so the
layout's minimum step is a collective round trip even when no request is
routed to it; the dummy steps are why the expert-parallel layout's goodput
per GPU at very low load is worse than its pooled-batch benefit at high load,
and the exercise's cost model adds them.

### The Decode Paradox of Mixtures <a id="dist-paradox" name="dist-paradox"></a>

A mixture model with 30 billion parameters and 3.3 billion active parameters
looks cheap to decode: each token computes only the active experts, so the
arithmetic per token is that of a 3-billion-parameter dense model. The cache
and the weight reads do not follow. Each token's router selects $k = 8$ of the
$E = 128$ experts, so a single token reads 8 experts' weights, and a batch of
$n$ tokens touches almost every expert on the node: the expected number of
distinct experts in a step of $n$ tokens is

$$D(n) = E\left(1 - \left(1 - \frac{k}{E}\right)^{n}\right),$$

which at $n = 16$ is 82 of 128 experts — 64% of the experts' weights read for
16 tokens — and at $n = 64$ approaches every expert. The weight traffic of a
moderate batch therefore approaches the whole model's 61 GB, not the active
3.3 billion parameters' 6.6 GB: the **decode paradox of mixtures** is that
the memory-bound decode step reads nearly every expert because the batch's
tokens collectively route to nearly every expert, while the arithmetic per
byte stays low. The batch at which the expert traffic reaches the card's
ridge point follows from the same roofline: an expert of $N\_{\text{exp}}$
parameters has arithmetic $2 N\_{\text{exp}}$ operations and $2
N\_{\text{exp}}$ bytes per token routed to it (BF16), one operation per
byte, so each expert needs about the ridge point's $\rho = P/\beta$ tokens to
reach the compute roof. Each token routes to $k$ of $E$ experts, so an expert
receives $n k / E$ tokens on average, and the step reaches the ridge at

$$n^\ast \approx \frac{E}{k}\\,\frac{P}{\beta}.$$

On the A100 of the notebook, $P/\beta \approx 200$ FLOP/byte and $E/k = 16$,
so the experts reach the ridge at about 3,210 tokens per step: below that the
experts are memory-bound and every extra distinct expert costs weight bytes;
above it the experts become compute-bound and the arithmetic, not the reads,
sets the step. That is why **wide expert parallelism** exists: an expert
parallel layout with enough ranks gives each rank enough tokens per expert to
reach the ridge, the pooled batch being the whole node's tokens; a tensor
split, by contrast, makes each expert's tile narrower rather than giving it
more tokens. The other half of the paradox is imbalance: a step's tokens do
not distribute evenly over the experts or the ranks, so the busiest rank sets
the step time even when the average is well below the ridge.

The numbers for Qwen3-30B-A3B on the A100 make the paradox concrete. The model
has 128 experts and top-8 routing; each token's active path is 3.3 billion
parameters, 6.6 GB read if the token were alone, but at a batch of 16 tokens
the step touches 82 of 128 experts — about 37 GB of expert weights plus the
dense 2.4 GB — for 16 tokens. The arithmetic is $2 \times 3.3 \times 10^9
\times 16$ operations, about 0.34 ms at the A100's BF16 peak, against 39 GB
of weight reads at 1.55 TB/s, about 25 ms: the step stays memory-bound by a
factor of about 70. Only at the ridge batch of 3,210 tokens does the
expert-layer arithmetic match the weight read; that gap is why the
expert-parallel layout needs enough ranks, or enough batch, to keep each
expert's tile fed.

### Capacity per Layout <a id="dist-capacity" name="dist-capacity"></a>

The five layouts on the 8-GPU node differ in what one GPU holds, and the
opening cell's table is the arithmetic of four quantities. **Weights per
GPU**: a replica holds all $W$ bytes (61 GB, infeasible on a 40 GB card); a
tensor group of degree $t$ holds about $W/t$ (all weights split, ignoring the
small replicated norms and embedding rows); an expert-parallel rank holds the
replicated dense weights — attention, embeddings, norms, about 2.4 GB — plus
$W\_{\text{exp}}/e$ of the expert weights, about $58.6/8 = 7.3$ GB, for about
9.7 GB. **Cache bytes per token per GPU**: the tensor group's
$k\_{\text{KV}}/\min(t, H\_{kv})$ with the replication rule above; the
expert-parallel rank's full $k\_{\text{KV}} = 98{,}304$ bytes because its
attention is replicated and its cache is local to its own requests.
**Cache tokens per GPU**: the spare memory after weights and the runtime's
reserved overhead, divided by the cache bytes per token per GPU.
**Total cache tokens on the node**: the sum over the node's groups or ranks,
with a tensor group counting its per-GPU token capacity once (every token is
stored across all $t$ ranks) and data-parallel expert ranks summing their
own separate caches.

| layout on the 8-GPU node | weights per GPU | cache bytes per token per GPU | cache tokens per GPU | total cache tokens on node |
|---|---|---|---|---|
| replicas (one model per GPU) | 61 GB | 98,304 | does not fit | does not fit |
| 4 replicas of 2-way tensor groups | 30.5 GB | 49,152 | ~193k | ~0.8M |
| 2 replicas of 4-way tensor groups | 15.3 GB | 24,576 | ~1.01M | ~2.0M |
| 1 group of 8-way tensor | 7.6 GB | 24,576 (KV heads replicated twice) | ~1.32M | ~1.3M |
| data-parallel attention + expert parallel 8 | 9.7 GB | 98,304 | ~308k | ~2.5M |

The table reproduces the opening cell's three surprises. The replica does not
fit. The 8-way tensor split's cache bytes per token per GPU are the same as
the 4-way split's, because the four key–value heads force a second
replication each — so the 8-way split does not double the per-GPU cache
capacity, while it does store every head twice in aggregate. And the
expert-parallel layout, though its weights per GPU are larger than the 8-way
tensor split's, has the largest total cache tokens on the node because each
of its eight ranks holds a full local cache for its own requests; the
tensor-split layouts spread every request's cache across all their ranks, so
their cache capacity is smaller and their cache reads are split with the
compute. The layout choice is therefore a trade among weights per GPU, cache
capacity and the collectives' cost, which the mixture step model turns into a
step-time prediction.

A reader can check the table's arithmetic from the configuration: $W = 61$ GB
in BF16, dense weights about 2.4 GB and expert weights 58.6 GB;
$k_{\text{KV}} = 98{,}304$ bytes per token and four key–value heads; usable
memory 40 GB per GPU minus weights and a small runtime reserve. The 2-way
group's 30.5 GB of weights leaves less than a quarter of the card for cache,
while the 8-way split's replication gives it the same per-GPU cache bytes as
the 2-way split's half only by storing every head twice; the expert-parallel
rank's 9.7 GB of weights leaves three quarters of the card for its own
requests' full-headed cache. The engine's reported capacity at start-up is
compared with the table in the analysis; a difference is usually a runtime
reservation — activation buffers, graph pools, the model's embedding — the
table did not count.

### A Mixture Step Model <a id="dist-stepmodel" name="dist-stepmodel"></a>

The fitted mixture step model is the step-time model of
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)
with the layout's weight bytes, cache bytes and collective time put in.
`d2l.MoEServeStepModel` subclasses `d2l.ServeStepModel` and counts the
**distinct experts** a step reads instead of treating the whole expert set as
the weight read:

$$t\_{\text{step}}(n, c) = t\_{\text{ovh}} + \max\left(\frac{W\_{\text{dense}} + D(n)\\,W\_{\text{exp}}/E + n L k\_{\text{KV}}^{\text{gpu}}}{\beta\_{\text{eff}}},\\; \frac{2 N\_{\text{active}}(n)\\, n}{P\_{\text{eff}}}\right) + T\_{\text{coll}}(n, c),$$

where $D(n)$ is the expected distinct experts of the step — or the recorded
routing's distinct count when the routing artifact is available —
$W\_{\text{dense}}$ is the replicated dense weights, $W\_{\text{exp}}$ the
expert weights, $N\_{\text{active}}(n)$ the active parameter arithmetic,
$k\_{\text{KV}}^{\text{gpu}}$ the cache bytes per token per GPU of the layout
and $T\_{\text{coll}}$ the collective time of the layout's per-layer
all-reduces or all-to-alls over the link's fitted $\alpha$ and $\beta$. For a
tensor-parallel layout `ServeStepModel.with_tp(t, link)` sets
$k\_{\text{KV}}^{\text{gpu}} = k\_{\text{KV}}/\min(t, H\_{kv})$ and
$T\_{\text{coll}}$ to the tensor traffic of
[Tensor Parallelism for Decode](#dist-tp) over the link row; for the
expert-parallel layout, $T\_{\text{coll}}$ is the dispatch-and-combine traffic
of [Expert Parallelism with Data-Parallel Attention](#dist-ep) and
$D(n)/E$ is the fraction of expert weights each rank's steps read. The
hardware chapter's `alpha_beta.json` link rows and `d2l.fit_alpha_beta` supply
the $\alpha$ and $\beta$; if a link row is missing, a three-minute
`torch.distributed` microbenchmark refits it, and the notebook records the
measured topology from `nvidia-smi topo -m`. The model is calibrated on the
colocated rows of the layout sweep and predicts the layouts' curves before
the high-load runs; its prediction scoring is reported as right or wrong per
layout with the reason, because the model's simplifications — collectives
partly overlapping compute, the dummy steps of idle ranks, the expert tile
inefficiency — are exactly what the exercise's cost model adds.

The production forms extend the same formula. DeepSeek-V3 runs prefill at
expert-parallel degree 32 and decode at 320 across many nodes, where the
experts' weight read is spread over the ranks and dispatch and combine cross
the network; the wide expert parallelism is the same $(e - 1)p$ traffic with
the network's $\alpha$ and $\beta$, and this node is the single-node
reduction of it. MegaScale-Infer separates attention and experts onto
different GPU groups, so attention's data-parallel cache and the experts'
pooled batch no longer share a rank; that is the one-difference relative the
next section's disaggregation takes up. The fitted model is calibrated on the
colocated rows of the layout sweep, and its predictions for the high-load rows
are scored right or wrong per layout; a wrong prediction is attributed to the
term the model omitted — the dummy steps, the tile inefficiency or the
straggler — rather than hidden in a fitted constant.

### What the Notebook Measures <a id="dist-notebook" name="dist-notebook"></a>

The notebook asks where the crossovers between tensor and expert parallelism
lie for Qwen3-30B-A3B on one node, and whether a fitted step model predicts
them. The T3 run is one 8-GPU A100 40 GB node with vLLM, `--max-model-len
8192`, prefix caching off, chunked prefill at a budget of 2,048, and the link
topology recorded with `nvidia-smi topo -m`; A100 has no FP8 tensor cores, so
the run is BF16 only and the FP8 checkpoint is not used. Before any log is
loaded, the predictions cell is written and committed: the predicted ordering
of the layouts at low and high load from the derivation and the fitted
models. The layouts swept are four replicas of 2-way tensor parallelism, one
8-way tensor group, and 8-way data-parallel attention with expert parallelism;
the 4-way tensor pair is started once for its capacity line and idle probes,
and the one-replica layout is printed as infeasible. The workload is the Azure
conversation trace with outputs clipped to 256 tokens; a closed-loop probe
finds each layout's saturation, then open-loop loads run at 0.3 to 1.3 of it
for 60 seconds plus a drain, with one repeated middle load, and the objectives
are scaled from idle probes.

The routing statistics are recorded once with Transformers across the node,
in the artifact `lm-moe-routing-qwen3-30b-a3b`: the top-8 expert ids per token
and layer on 4,096 book-corpus and 4,096 FineWeb-Edu tokens, from which the
analysis computes the distinct experts per step and the straggler factor with
and without replicating the hottest experts. The analysis on the committed
logs — T0, no live GPU — draws the curves per layout, the goodput per GPU at
three objective scales, the capacity each engine reports against the
prediction, the prediction scoring, and the mixture step model calibrated on
the colocated rows. The T2 pair is two A100s with an NVLink bridge: Qwen3-1.7B
as two replicas against one 2-way tensor group, four loads, with the tensor
penalty predicted from the bridge's all-reduce row; the routing statistics of
Qwen3-30B-A3B are also recorded on the pair (61 GB in BF16, its layers split
over the two cards) for the straggler check at $E = 128$, so the check runs
without the node. The T1 analysis cells run on the committed logs and the
committed routing, with no mixture model loaded.

The claims that survive the noise are three. At low load and small batch the
8-way tensor group has the lowest time per token if the all-reduce latency is
small enough, and replicas the highest — measured, with one repeated run
giving the spread. Past some load the expert-parallel layout overtakes the
tensor group in goodput per GPU because it pools the batch, has the largest
cache and moves less data, unless the straggler factor and the all-to-all
latency erase the gain; the sign at 8 GPUs and 128 experts is genuinely
uncertain and either outcome is reported. And the prediction scoring is
reported as right or wrong per layout with the reason. The reused pieces are
`d2l.a2a_bytes` of 6.6 and the tensor-parallel structure of 6.3 restated,
`d2l.ServingModel` and the hardware chapter's `alpha_beta.json` rows through
`d2l.fit_alpha_beta`, `d2l.launch` of 6.1 for the sweep script,
`d2l.ServeStepModel` of 13.2, `d2l.load_trace`, `d2l.replay` and
`d2l.goodput` of 13.1, and `d2l.config_memory` for the capacity arithmetic.

<!-- Figure slot: fig_lm_dist_layouts: replicas, a tensor group, data-parallel attention with expert parallelism, drawn on one node's links. -->
<!-- Figure slot: fig_lm_dist_curves: tail time per token and goodput per GPU against achieved tokens per second per GPU by layout, with the capacity bars predicted and reported. -->
<!-- Figure slot: fig_lm_dist_straggler: the straggler factor against tokens per step, theory and recorded routing, with and without hot-expert replication. -->

### Traffic and Distinct Experts Derived <a id="dist-derivation" name="dist-derivation"></a>

**Tensor-parallel traffic.** A ring all-reduce of a vector of $V$ bytes over
$t$ ranks moves $2(t - 1)/t \times V$ bytes per rank (it is a reduce-scatter
and an all-gather, each of $(t - 1)/t$ of the vector per rank, as
[eq_ring_traffic](19_chapter_computational-performance.md#eq_ring_traffic)
derives). Two all-reduces per layer of a BF16 vector of $d$ elements ($V =
2d$ bytes) give $2 \times 2(t - 1)/t \times 2d = 8 d (t - 1)/t$ bytes per
rank per token per layer; the aggregate over the $t$ ranks is $t$ times that,
$8 d (t - 1)$. For $d = 2{,}048$ and $t = 8$: $8 \times 2{,}048 \times 7/8 =
14{,}336$ bytes per rank and $8 \times 14{,}336 = 114{,}688$ bytes in
aggregate per token per layer. For $t = 2$ the per-rank bytes are
$8 \times 2{,}048 / 2 = 8{,}192$ and the aggregate the same 16,384 bytes? The
aggregate $8 d (t - 1)$ is $8 \times 2{,}048 = 16{,}384$ for $t = 2$ and
114,688 for $t = 8$: the aggregate traffic grows nearly linearly with the
degree while each rank's share falls as $(t - 1)/t$. The 96 all-reduces of a
48-layer decode step at batch $n$ cost about $96 \times (\alpha +
\text{bytes per rank per layer} \times n / \beta)$ if they serialize, which
is the collective term the step model adds; at batch one the $\alpha$ term is
96 times the per-collective latency.

**Expert-parallel traffic and destinations.** A token's router selects $k$
distinct experts of $E$, held $E/e$ per rank over $e$ ranks. For one other
rank, the probability that none of the token's $k$ experts is on it is
$\binom{E - E/e}{k}/\binom{E}{k}$ — the hypergeometric probability of
choosing all $k$ from the other $E - E/e$ experts — so the probability that
the rank is a destination is

$$p = 1 - \frac{\binom{E - E/e}{k}}{\binom{E}{k}} \approx 1 - \left(1 - \frac{1}{e}\right)^{k},$$

and the expected number of remote destination ranks is $(e - 1)p$ (excluding
the token's own rank, whose experts need no network send). For $E = 128$,
$k = 8$ and $e = 8$: the exact hypergeometric value is $p = 0.6674$ and
$(e - 1)p = 4.67$ remote destinations per token per layer. Deduplication is
what makes the destination count rather than the expert count the traffic:
the token sends its activation once to each remote rank that holds at least
one of its experts, so the layer's bytes per token are

$$2 (e - 1) p \times 2 d = 4 d (e - 1) p$$

for dispatch and combine together (two directions, $2d$ bytes per BF16
activation). With $d = 2{,}048$: $4 \times 2{,}048 \times 4.67 \approx
38{,}300$ bytes, 38 KB, against the tensor split's 114,688 bytes aggregate —
about three times less. Without deduplication the bytes would scale with
$k p$ instead of $(e - 1)p$? The expected number of remote experts is
$k(e - 1)/e \approx 7$, more than the 4.67 remote ranks, which is the saving
the dedup buys.

**Distinct experts.** Each of $n$ tokens picks $k$ of $E$ experts; the
probability that a given expert is not picked by any token is $(1 -
k/E)^n$, so the expected number of distinct experts in the step is

$$D(n) = E\left(1 - \left(1 - \frac{k}{E}\right)^{n}\right).$$

At $E = 128$, $k = 8$ and $n = 16$: $D(16) = 128(1 - (1 - 1/16)^{16}) =
82.4$, the 82 of 128 the text quotes; at $E = 256$ and $n = 16$, $D(16) =
102.0$. The batch at which 95% of the experts are touched solves $D(n) = 0.95
E$, i.e. $(1 - k/E)^n = 0.05$, or $n = \ln 0.05 / \ln(1 - k/E)$: 46.4 tokens
for $E = 128$ and 94.4 for $E = 256$ — wider expert parallelism needs a
larger batch to touch the same fraction, which is why the ridge batch of the
parade grows with $E/k$, $n^\ast \approx (E/k)(P/\beta)$ and equals about
3,210 tokens on the A100.

**The straggler factor.** The tokens' $nk$ expert choices spread over $e$
ranks; the number of tokens a rank receives is roughly a binomial with mean
$nk/e$ and standard deviation $\sqrt{nk/e}$ (each of the $nk$ expert
assignments lands on a given rank with probability $1/e$), so the coefficient
of variation of a rank's load is about $\sqrt{e/(nk)}$. The busiest of $e$
ranks sits above the mean by the expected maximum of $e$ standard normal
deviations, and

$$\text{straggler factor} \approx 1 + z\_e \sqrt{\frac{e - 1}{n k}},$$

with $z\_e$ the expected maximum of $e$ standard normal variables (about 1.42
for $e = 8$) and the $e - 1$ the finite-population correction from
sampling $nk$ assignments without replacement. At $n = 16$, $k = 8$. $e = 8$
the factor is about $1 + 1.42 \sqrt{7/128} = 1.33$: the busiest rank carries
a third more tokens than the mean at a batch of 16, and the factor falls as
the batch grows. The analysis on the recorded routing asks whether the two
text domains behave like this uniform model or worse — the actual routing is
skewed to some experts, so the recorded straggler factor is usually above
the uniform formula — and whether replicating the two hottest experts (the
EPLB idea) lowers the factor.

### The Straggler Factor and Hot-Expert Replication <a id="dist-straggler" name="dist-straggler"></a>

The straggler analysis needs the routing of real text because a uniform
random routing is the best case, not the typical one. The notebook records the
top-8 expert ids per token and layer of Qwen3-30B-A3B on 4,096 tokens of the
book corpus and 4,096 tokens of FineWeb-Edu with Transformers, in the artifact
`lm-moe-routing-qwen3-30b-a3b`; the analysis computes for each step size $n$
the distinct experts touched, the per-rank assignment counts under the
expert-parallel degree $e$, and the straggler factor $\max_r L_r / \bar L$
as a function of $n$, for each layer and pooled across layers. On real text
the factor at small $n$ is above the uniform formula because the router's
hot experts attract more than $k/E$ of the tokens; it approaches one as $n$
grows and every rank receives a large count, and the layer-to-layer spread is
larger than the pooled average, which is why the figure plots the per-layer
points.

**Hot-expert replication** is the fix the deployed load balancers, EPLB among
them, apply: copy the hottest experts to more than one rank and let the
router's tokens for that expert go to any replica, so the busiest rank's
count falls. The notebook's straggler cell replicates the two hottest experts
of each layer — the minimum replication a toy can measure — and re-computes
the straggler factor: the hottest rank's load falls by the copies' share, the
factor at small $n$ moves toward the uniform formula, and the price is the
replicated experts' extra weight bytes on the ranks that hold them. The
trade is a memory-for-balance one: replicating an expert costs its weight
bytes on another rank's memory budget and reduces the straggler's step time;
how many experts to replicate and where to place them is the load balancer's
assignment problem. The recorded routing is the only honest input for this
analysis: the uniform model's conclusion "the straggler factor is
$1 + z\_e\sqrt{(e - 1)/(nk)}$" underestimates the measured factor at the
workload's small batches, and the section states its conclusion for the two
text domains the routing was recorded on, not for every distribution.

### Worked Cases: A 2,048-Wide Layer, 128 Experts and the Layout Crossover <a id="dist-worked" name="dist-worked"></a>

**A 2,048-wide layer in tensor parallel.** With $d = 2{,}048$ and $t = 8$,
each rank sends $8 d (t - 1)/t = 8 \times 2{,}048 \times 7/8 = 14{,}336$
bytes per token per layer and the aggregate is $8 d (t - 1) = 114{,}688$
bytes. For $t = 2$ the per-rank figure is $8 \times 2{,}048 / 2 = 8{,}192$
bytes and the aggregate is $16{,}384$; for $t = 4$ it is $12{,}288$ per rank
and 49,152 aggregate. The per-rank message shrinks only slowly as $t$ grows
($7/8$ of the batch-one vector at $t = 8$), while the number of collectives
per layer stays two and the collective latency $\alpha$ is paid at every
layer; at batch one the aggregate bandwidth per layer is negligible, and the
step is 96 latencies.

**128 experts in expert parallel.** With $E = 128$, $k = 8$ and $e = 8$:
$p = 1 - \binom{112}{8}/\binom{128}{8} = 0.6674$, $(e - 1)p = 4.67$ remote
destinations per token per layer, and the bytes are
$2 \times 4.67 \times 2 \times 2{,}048 \approx 38{,}273$ bytes per token per
layer, about 38 KB — a third of the tensor split's 114,688 aggregate. The
uniform approximation $1 - (1 - 1/8)^8 = 1 - 0.3436 = 0.6564$ gives 4.60
destinations and 37.7 KB, within 2% of the exact hypergeometric value. The
distinct experts at $n = 16$ tokens are
$128(1 - (1 - 8/128)^{16}) = 82.4$ of 128; the batch at which 95% of the
experts are touched is $\ln 0.05 / \ln(1 - 8/128) = 46.4$ tokens, and for
$E = 256$ with the same $k = 8$ it is 94.4 tokens. On the A100 the experts
reach the ridge at $n^\ast \approx (E/k)(P/\beta) \approx 16 \times 200 =
3{,}210$ tokens per step.

**A 16-token batch of experts.** With $n = 16$ tokens per step and $k = 8$ on
$E = 128$ experts, a given expert receives on average $nk/E = 1$ token per
step and the step touches 82 distinct experts; each touched expert reads its
weights once for about one token, so the expert layer is memory-bound. The
ridge batch is $n^\ast = (E/k)(P/\beta) = 16 \times 200 = 3{,}210$ tokens,
where each expert sees $nk/E = 201$ tokens and its arithmetic matches the
weight read. The straggler factor at $n = 16$ from the formula is
$1 + 1.42\sqrt{7/(16 \times 8)} = 1.33$: even at 16 tokens the busiest rank
carries 33% more than the mean, and the expert-parallel layout's step time is
set by that rank rather than by the average.

**The layout crossover.** At batch one the step-time ordering follows the
collectives: the 8-way tensor group has the lowest per-token compute time if
the NVLink all-reduce latency is small enough against the step, because its
weight bytes per GPU are the smallest (7.6 GB); the replicas — four copies of
2-way tensor groups — have the largest per-token time because each GPUs holds
30.5 GB of weights, but no collective crosses a group boundary. The 8-way
group's 96 all-reduces per step at a per-collective $\alpha$ of a few
microseconds cost hundreds of microseconds of latency against a step of tens
of microseconds of compute at batch one, so "small enough" is a real
condition: the 8-way group leads only when its link's $\alpha$ is tiny, as
the T2 pair's NVLink row measures. As batch grows, the tensor group's weight
read is amortized over the batch and its collective bandwidth grows with
$n$; the expert-parallel layout pools the batch at the experts, holds the
largest cache on the node, and moves three times fewer bytes per token, so
past some load its goodput per GPU overtakes the tensor group — unless the
straggler factor and the all-to-all latency erase the gain. The batch at which
the 8-way group stops being fastest, the tensor crossover the exercise
measures over batches 1 to 256 for degrees 2, 4 and 8, is the point where the
collective bandwidth term and the cache capacity of the other layout outweigh
its latency; the prediction is written before the sweep and scored after.

### The Evaluation Protocol and Artifacts <a id="dist-protocol" name="dist-protocol"></a>

The protocol fixes the node, the flags and the prediction order. The T3 run
is on one 8-GPU A100 40 GB node; vLLM is pinned at the version whose
expert-parallel and data-parallel flags are verified, with `--max-model-len
8192`, prefix caching off and chunked prefill at a budget of 2,048. The link
topology is recorded with `nvidia-smi topo -m` and the link rows are the
hardware chapter's `alpha_beta.json`; a missing row is refitted with a
three-minute `torch.distributed` microbenchmark through `d2l.fit_alpha_beta`.
The predictions cell is committed before the logs are loaded; the layouts are
the four replicas of 2-way tensor groups, the one 8-way tensor group and the
8-way data-parallel-attention expert-parallel layout, with the 4-way pair
started once for its capacity line and idle probes and the replica layout
printed as infeasible. The workload is the clipped Azure conversation trace;
a closed-loop probe finds each layout's saturation, the open-loop sweep runs
loads from 0.3 to 1.3 of saturation for 60 seconds plus a drain with one
repeated middle load, and the objectives are scaled from idle probes. A
dry run calibrates the T3 plan at about 85 to 100 minutes and drops one load
per layout if the plan runs over two hours.

The routing artifact `lm-moe-routing-qwen3-30b-a3b` is recorded once with
Transformers on the two 4,096-token text domains; the pair run records
`lm-moe-routing-qwen3-30b-a3b-t2` with the 61 GB model's layers split over
two A100s for the straggler check at $E = 128$. The T2 pair runs Qwen3-1.7B as
two replicas against one 2-way tensor group at four loads, with the tensor
penalty predicted from the bridge's all-reduce row; the T1 analysis cells run
on the committed logs and routing with no mixture model loaded. The artifacts
are `lm-serving-t3-logs` (the layout rows), `lm-serving-t2pair-logs` (the
tensor rows), the two routing artifacts, the calibrated model JSON and the
dry-run calibration. The build box has no usable peer-to-peer link, so no
multi-GPU run happens there and the notebook says so; every multi-GPU number
is the node's or the pair's, and a figure and a row trace to the same
artifact entry.

### Related Methods and Contrasts <a id="dist-relations" name="dist-relations"></a>

**Efficiently Scaling Transformer Inference** is the analytical treatment of
sharded decode that the alpha-beta and traffic accounting restates;
**DeepSeek-V3**'s technical report and the production overview are the case
study where prefill runs at expert-parallel degree 32 and decode at 320 — the
section's formulas extended across many nodes, read as a case study rather
than reproduced; **MegaScale-Infer** is the one-difference relative that puts
attention and experts on separate GPU groups, which is the disaggregation
[Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
takes up. **EPLB** is the deployed expert-parallel load balancer whose hot-expert
replication the straggler cell imitates; **DeepEP** holds the GPU-initiated
dispatch and combine kernels, read only and requiring Hopper or newer; vLLM's
[Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html)
is the data-parallel-attention plus expert-parallel deployment the node run
uses. The LMSYS DeepSeek deployment write-up is the production argument for
wide expert parallelism, and **How To Scale Your Model**'s inference chapter
gives the sharded-decode algebra the derivation restates; CMU 11-868's
mixture-of-experts and serving lectures cover the topic at lecture depth.

The rest of the chapter is the layout's neighbours. The mixture layer, its
router, top-$k$ and balancing losses are
[Mixture of Experts (MoE)](17_chapter_transformers-02-scaling-laws.md#sec_moe)'s
and are not re-taught; the column- and row-parallel structure and the
dispatch and combine are
[Tensor and Sequence Parallelism](24_chapter_lm-06-parallelism.md#sec_lm_tensor_parallel)
and [Expert Parallelism](24_chapter_lm-06-parallelism.md#sec_lm_expert_parallel)'s;
the alpha-beta model and the ring traffic are
[Multi-GPU from First Principles](19_chapter_computational-performance.md#sec_multi_gpu)'s;
the link rows, the rack domains and the hardware constraints are the hardware
chapter's [Link Measurements](24_chapter_lm-05-hardware.md#subsec_lm_hw_measure_links),
[Scale-Up Domains and Scale-Out Networks](24_chapter_lm-05-hardware.md#subsec_lm_hw_scaleup)
and [Workloads on the Roofline](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step);
the fitted step model and the scheduler are
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)'s;
the capacity and the cache are
[Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv)'s
and the prefix cache is
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching)'s;
the per-GPU objective, the queueing and the load-balance metrics are 13.1's;
and `d2l.launch` is 6.1's. The calm statement of the section's place is that
the two layouts are the same alpha-beta model asked at two granularities —
tensor parallelism splits each expert's matrix and pays 96 all-reduces,
expert parallelism pools the experts' batch and pays dispatch and combine —
and the step model ranks them for the node at hand.

### Limits of the Evidence <a id="dist-limits" name="dist-limits"></a>

The evidence is one node, one model family and two text domains. The node is
one 8-GPU A100 40 GB machine with BF16 only — A100 has no FP8 tensor cores,
so the FP8 checkpoint is not run and would change the roofline if it were —
and the link rows are the hardware chapter's `alpha_beta.json` or a
microbenchmark refit; a different node's NVLink topology or a network fabric
changes the collectives' $\alpha$ and $\beta$ and the crossover. Cross-node
expert parallelism is modelled with the hardware chapter's network rows and
not measured; the DeepSeek and LMSYS write-ups at 96 and more GPUs are read
as case studies of the same formulas, not reproduced. The model is
Qwen3-30B-A3B on the node and Qwen3-1.7B on the T2 pair; the pair checks the
tensor penalty of a 2-way group and records the 30B model's routing with its
layers split over the two cards, but the 30B model's full expert-parallel
run is the node's.

The sign of the expert-parallel advantage at 8 GPUs and 128 experts is
genuinely uncertain and either outcome is reported; the straggler factor and
the all-to-all latency can erase the pooling and traffic gains, and one
repeated middle load gives the spread on the measurement. The routing
statistics come from two text domains, 4,096 book-corpus and 4,096
FineWeb-Edu tokens, and the uniform-routing formula underestimates the
imbalance; the conclusion is stated for those two domains, not for every
distribution. The capacity table is configuration and datasheet arithmetic —
weights per GPU, cache bytes per token per GPU, spare memory divided by cache
bytes — not a measurement of each engine's reported capacity; the notebook
compares the engines' reported capacity against the prediction and reports
the prediction scoring per layout. The dummy steps of idle data-parallel
ranks, the expert tile inefficiency and any overlap of collectives with
compute are simplified in the fitted model, which is why the open exercise
adds them and re-ranks; the T3 run's dry-run calibration is a plan, not a
guarantee, and the build box has no usable peer-to-peer link. Finally, the
routing is recorded with Transformers rather than with the served engine's
router, so a version's router changes the recorded distribution; the
artifact records the model and the text domains.

### Open Questions <a id="dist-open" name="dist-open"></a>

**A cost model with dummy steps and tile efficiency.** The fitted mixture step
model prices the weight bytes, the distinct experts and the collective
traffic; it does not price the dummy steps of idle data-parallel ranks, the
expert tile's inefficiency when a tensor split leaves it narrow, or the
overlap of a collective with the next layer's compute. A cost model that adds
the dummy steps and the tile efficiency and is re-ranked against the measured
layouts — the exercise's question — would turn the prediction scoring from
right-or-wrong per layout into a calibrated ranking; the simplifications are
named, the combined form is open.

**The sign of the crossover at scale.** At 8 GPUs and 128 experts the
expert-parallel layout's pooling and traffic gains compete with the straggler
factor and the all-to-all latency, and the sign is uncertain; at more GPUs
the balance moves. How many experts per rank, how large the batch per expert
must be to reach the ridge, how much hot-expert replication is worth its
memory, and whether the crossover should be computed per layer or per workload
are open measurements. The recorded routing and the node's measurements give
two points; the production write-ups at hundreds of GPUs are the case studies
the formulas extend to, not reproduced here.

**Wide expert parallelism across nodes.** The section's expert-parallel
layout is one node's; DeepSeek's decode at expert-parallel degree 320 spans
nodes, and the network's $\alpha$ and $\beta$ then join the dispatch and
combine's cost, with node-limited routing — at most $M$ of the $e$ ranks per
token — as the traffic's other parameter. The exercise derives the
node-limited routing's dispatch volume against the unrestricted case; a
measured cross-node run with DeepEP-style kernels and the network rows, and
the choice of the number of nodes per expert group, are not built here.

**Prefill and decode splitting the layout.** The closing question — whether
prefill and decode should share a layout — is open in this section's
evidence: the tensor group is best at small batch, the expert-parallel layout
pools a large batch, and a prefill-heavy workload may want one layout in its
prefill phase and another in its decode phase. MegaScale-Infer's attention
and expert groups are the one-difference relative, and the next section's
disaggregated pools are the architecture; how to choose each pool's layout
from the trace's prompt-output mix and how the cache hand-off's transfer cost
interacts with the layouts' capacities is the open combination.

**Adaptive layout and elastic serving.** A node serving a trace whose load
moves from 0.3 to 1.3 of saturation has a layout that is best at one end and
another at the other; an elastic engine that reconfigures replicas, tensor
degrees or expert placement between load epochs — or migrates requests
between layouts as 13.5's Llumnix migrates between replicas — would need the
reconfiguration's cost, the cache migration's cost and a model of which
requests move. The section measures fixed layouts; the adaptive policy is
open.

### A Checklist for a Node Layout <a id="dist-checklist" name="dist-checklist"></a>

1. **Compute the capacity table from the configuration first**: weights per
   GPU for each layout, cache bytes per token per GPU with the KV-head
   replication rule $k\_{\text{KV}}/\min(t, H\_{kv})$ and the replication
   factor $t/\min(t, H\_{kv})$, the spare memory after weights and runtime
   overhead, and the cache tokens per GPU and per node. Print the infeasible
   layouts rather than omitting them.
2. **Restate the traffic accounting for the layout**: tensor parallelism's
   $8 d (t - 1)/t$ bytes per rank per token per layer (aggregate $8 d (t -
   1)$); expert parallelism's $(e - 1)p$ remote destinations with
   $p = 1 - \binom{E - E/e}{k}/\binom{E}{k}$ and $4 d (e - 1)p$ bytes per
   token per layer. Compare the aggregates, not the per-rank bytes.
3. **Include the collectives' latency and bandwidth** from the measured link
   rows (`alpha_beta.json`, refit by a microbenchmark if missing) for the two
   all-reduces per layer of tensor parallelism or the two all-to-alls of
   dispatch and combine: 96 collectives per decode step of a 48-layer model.
   At small batch the latency $\alpha$, not the bandwidth, is the cost.
4. **Count distinct experts per step**, not active parameters:
   $D(n) = E(1 - (1 - k/E)^n)$ or the recorded routing's distinct count; the
   ridge batch is $n^\ast \approx (E/k)(P/\beta)$ (about 3,210 tokens for
   $E = 128$, $k = 8$ on an A100). A moderate batch reads nearly every expert.
5. **Write the mixture step model with the layout's terms**: dense and
   distinct-expert weight bytes, cache bytes per token per GPU, active
   arithmetic and the collective time from the fitted link; `MoEServeStepModel`
   for the experts and `ServeStepModel.with_tp(t, link)` for the tensor
   degree.
6. **Record the routing on real text before the straggler analysis** (top-$k$
   expert ids per token and layer on named domains); report the distinct
   experts and the straggler factor per layer, and compare hot-expert
   replication with the uniform formula. Uniform routing underestimates the
   imbalance.
7. **Write the predictions cell before loading any log**: the predicted
   ordering of the layouts at low and high load, committed with the notebook,
   and score the prediction right or wrong per layout with the reason after the
   logs are read.
8. **Compare layouts on the throughput-latency plane or at equal fractions of
   each layout's own saturation**: a closed-loop saturation probe before the
   open-loop sweep, loads bracketing saturation, objectives scaled from idle
   probes, one repeated load for the spread, and goodput per GPU at three
   objective scales.
9. **Print the engine's reported capacity against the configuration
   prediction** and flag a discrepancy; keep the node's BF16-only constraint
   and the pinned engine version's expert-parallel and data-parallel flags in
   the artifact, and record `nvidia-smi topo -m`.
10. **State the limits of the layout claim**: one node, the model family, the
    recorded text domains, the dummy steps and tile inefficiencies the fitted
    model omits; the sign at the node's GPU and expert counts is reported as
    measured, and cross-node layouts and adaptive reconfiguration are named as
    open.

### What the Section Establishes <a id="dist-closing" name="dist-closing"></a>

Serving differs from training in its collectives and its objective: a decode
step has no backward pass or optimizer state, moves $b \times d$ activations,
and is judged on a latency percentile, so the collective's $\alpha$ matters as
much as its bandwidth and a 48-layer model pays 96 all-reduces or all-to-alls
per step. Tensor parallelism splits each layer's weights and pays two
all-reduces per layer — $8 d (t - 1)/t$ bytes per rank per token per layer and
$8 d (t - 1)$ in aggregate (14,336 and 114,688 bytes for $d = 2{,}048$, $t =
8$) — and replicates the cache when its degree exceeds the key–value heads:
$k\_{\text{KV}}/\min(t, H\_{kv})$ per GPU and a replication factor
$t/\min(t, H\_{kv})$, so Qwen3-30B-A3B's four heads make the 8-way split
store every head twice. Expert parallelism keeps each rank's requests and
cache local and shares the experts, with dispatch and combine deduplicating
destinations: $(e - 1)p$ remote destinations with
$p = 1 - \binom{E - E/e}{k}/\binom{E}{k}$ (4.67 for $E = 128$, $k = 8$, $e =
8$) and $4 d (e - 1)p \approx 38$ KB per token per layer, a third of the
tensor split's aggregate. A mixture's decode step is not cheap at moderate
batch: the distinct experts are $D(n) = E(1 - (1 - k/E)^n)$ — 82 of 128 at
$n = 16$ — and the experts reach the ridge at $n^\ast \approx (E/k)(P/\beta)
\approx 3{,}210$ tokens on the A100, which is why wide expert parallelism
exists; the recorded routing shows the straggler factor
$1 + z\_e\sqrt{(e - 1)/(nk)}$ and hot-expert replication lowers it at the
price of replicated memory. The layout capacity table shows the replica
infeasible, the tensor groups trading weights per GPU against cache capacity,
and the expert-parallel layout holding the largest total cache on the node;
`MoEServeStepModel` prices a layout's weight reads, distinct experts, cache
bytes and collective time from the measured link rows, and the notebook
scores its predictions against the node's layouts — the tensor group fastest
at small batch when the all-reduce latency is small, the expert-parallel
layout overtaking past some load unless the straggler and all-to-all latency
erase the gain. Whether prefill and decode should share a layout is the next
section's question.

### Notation for This Section <a id="dist-notation" name="dist-notation"></a>

| symbol | meaning |
|---|---|
| $t$, $e$ | tensor-parallel degree; expert-parallel degree |
| $d$ | hidden width of an activation (2,048 in the worked case) |
| $E$, $k$ | number of routed experts; top-$k$ experts per token |
| $H\_{kv}$ | key–value heads (4 for Qwen3-30B-A3B) |
| $k\_{\text{KV}}$, $k\_{\text{KV}}^{\text{gpu}}(t)$ | cache bytes per token; per GPU, $k\_{\text{KV}}/\min(t, H\_{kv})$ |
| $p$ | probability a given other rank is a remote destination |
| $D(n)$, $n^\ast$ | distinct experts at batch $n$; ridge batch $(E/k)(P/\beta)$ |
| $z\_e$ | expected maximum of $e$ standard normal variables (~1.42 at $e = 8$) |
| $\alpha$, $\beta$ | per-collective latency and bandwidth of the link |
| $W\_{\text{dense}}$, $W\_{\text{exp}}$ | dense weight bytes; total expert weight bytes |

### Reading the Section's Claims <a id="dist-reading" name="dist-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the tensor traffic $8 d (t - 1)/t$ per rank and $8 d (t - 1)$ aggregate, the
KV-head replication $k\_{\text{KV}}/\min(t, H\_{kv})$ with factor
$t/\min(t, H\_{kv})$, the expert-parallel destinations $(e - 1)p$ with
$p = 1 - \binom{E - E/e}{k}/\binom{E}{k}$ and $4 d (e - 1)p$ bytes, the
distinct experts $D(n) = E(1 - (1 - k/E)^n)$ and the 95% batches 46.4 and
94.4 tokens for $E = 128$ and $256$, the ridge batch
$n^\ast \approx (E/k)(P/\beta) = 3{,}210$ on the A100, and the straggler
factor $1 + z\_e\sqrt{(e - 1)/(nk)}$ — are derivations, and the worked cases
check them on numbers small enough to recompute. The **implementation checks**
— the capacity table from the configuration against each engine's reported
capacity, the routing recorded on real text, the fitted link rows refit by a
microbenchmark when missing, the predictions cell committed before the logs —
are exact where they can be and fail loudly. The **model claims** — the 8-way
tensor group's lowest time per token at small batch if the all-reduce latency
is small enough and the replicas' highest, the expert-parallel layout
overtaking in goodput per GPU past some load unless the straggler factor and
all-to-all latency erase the gain, and the prediction scoring right or wrong
per layout — are measured on the 8-GPU A100 node and the T2 pair under the
stated protocol, with the sign at 8 GPUs and 128 experts reported as measured
and the routing conclusions stated for the two text domains. The **directions
from the literature** — Efficiently Scaling Transformer Inference's analytical
sharded decode, DeepSeek-V3's prefill at EP32 and decode at EP320,
MegaScale-Infer's disaggregated expert parallelism, EPLB's hot-expert
replication and DeepEP's dispatch and combine — are stated where the
measurement agrees; the node's magnitudes are the notebook's and the host's.

### Summary <a id="summary-7" name="summary-7"></a>

- Serving differs from training: no backward pass or optimizer state, tiny
  $b \times d$ messages, and a latency-percentile objective, so the
  collective's $\alpha$ matters as much as its bandwidth; a 48-layer model
  issues 96 all-reduces or all-to-alls per decode step.
- Tensor parallelism splits each layer's weights with two all-reduces per
  layer: $8 d (t - 1)/t$ bytes per rank per token per layer and $8 d (t - 1)$
  in aggregate (14,336 and 114,688 bytes for $d = 2{,}048$, $t = 8$). Its
  cache is $k\_{\text{KV}}/\min(t, H\_{kv})$ per GPU with replication factor
  $t/\min(t, H\_{kv})$; Qwen3-30B-A3B's four heads make the 8-way split store
  every head twice.
- Expert parallelism keeps each rank's requests and cache local and shares
  the experts: $(e - 1)p$ remote destinations with
  $p = 1 - \binom{E - E/e}{k}/\binom{E}{k}$ (4.67 for $E = 128$, $k = 8$, $e =
  8$) and $4 d (e - 1)p \approx 38$ KB per token per layer, three times less
  than the tensor split's aggregate; dispatch deduplicates destinations.
- A mixture's decode step reads nearly every expert at moderate batch:
  $D(n) = E(1 - (1 - k/E)^n)$ is 82 of 128 at $n = 16$ and 95% is touched by
  46.4 tokens ($E = 128$) or 94.4 ($E = 256$); the ridge batch is
  $n^\ast \approx (E/k)(P/\beta) \approx 3{,}210$ tokens on the A100, which is
  why wide expert parallelism exists. The straggler factor is
  $1 + z\_e\sqrt{(e - 1)/(nk)}$; recorded routing shows the imbalance and
  hot-expert replication lowers it.
- Capacity per layout: the replica does not fit; 2-, 4- and 8-way tensor
  layouts and the 8-way data-parallel-attention expert-parallel layout differ
  by several times in cache capacity, the expert-parallel layout holding the
  largest total cache and the 8-way tensor split replicating the KV heads.
- `MoEServeStepModel` adds distinct-expert weight reads, per-GPU cache bytes
  and the link's collective time to 13.2's fitted step time;
  `ServeStepModel.with_tp(t, link)` prices a tensor degree; the notebook's
  predictions cell is committed before the logs and scored per layout.
- The notebook sweeps four 2-way tensor replicas, one 8-way tensor group and
  the 8-way expert-parallel layout on an 8-GPU A100 node, with the 4-way pair
  for its capacity line, a T2 pair checking Qwen3-1.7B's 2-way tensor
  penalty, and the recorded routing for the straggler factor; the closing
  question — prefill and decode sharing a layout — is 13.8's.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **(check) Why the per-GPU cache is the same at 4-way and 8-way.** Explain
   why Qwen3-30B-A3B's per-GPU cache bytes per token are the same at 8-way
   and 4-way tensor parallelism, and compute the total cache capacity of each
   of the five layouts on the node.
1. **(derive) Distinct experts and the 95% batch.** Derive the expected
   distinct experts $D(n) = E(1 - (1 - k/E)^n)$ and the batch at which 95% of
   the experts are touched for $E = 128$ and $E = 256$ with $k = 8$.
1. **(derive) Node-limited routing.** Derive the dispatch volume under
   node-limited routing (at most $M$ of the $e$ ranks per token) against the
   unrestricted case, and say how the remote-destination count changes.
1. **(measure) The tensor crossover.** Measure the step time at batches 1 to
   256 for tensor degrees 2, 4 and 8, predict the batch at which the 8-way
   degree stops being fastest before the run, and compare.
1. **(measure) The straggler factor.** Measure the straggler factor per layer
   on the recorded routing and after replicating the two hottest experts, and
   compare with the uniform formula.
1. **(open) A cost model with dummy steps and tile efficiency.** Add the dummy
   steps of idle data-parallel ranks and the expert tile inefficiency to the
   mixture step model, re-rank the layouts against the measurements, and say
   which prediction changes.
1. **(check) Traffic of the two layouts.** For $d = 2{,}048$, $t = 8$ and
   $E = 128$, $k = 8$, $e = 8$, compute the tensor split's bytes per rank and
   aggregate per token per layer and the expert split's expected remote
   destinations and bytes per token per layer; say which is larger and by how
   much.
1. **(derive) The straggler factor.** Derive the straggler factor
   $1 + z\_e\sqrt{(e - 1)/(nk)}$ from the binomial assignment of $nk$ expert
   placements over $e$ ranks, and evaluate it at $n = 16$, $k = 8$, $e = 8$.
