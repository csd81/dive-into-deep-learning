# Serving Systems — Part 3 of 3

Part 3 of 3 of [Serving Systems](14_serving.md).

## Prefill and Decode Disaggregation <a id="sec_lm_disaggregation" name="sec_lm_disaggregation"></a>

The reader has chunked prefill, which bounds the stall a long prompt causes but
still spends decode steps on prompt tokens, and layouts chosen for decode. The
opening cell prints, for the Azure code trace — long prompts, short outputs —
the fraction of each colocated step's time spent on prefill chunks and the tail
time per token at a tight objective, then the same with prefill on two GPUs and
decode on six. The colocated prefill chunks take a large share of every decode
step and the tail TPOT pays for it; the split's decode steps contain no prompt
tokens. What does disaggregation buy and cost? The answer is interference
between the phases and the transfer of the cache between their pools, priced by
the link. Which pool a cached prefix belongs to is the placement question the
section closes on.

### Interference and Resource Coupling <a id="pd-why" name="pd-why"></a>

Two distinct arguments make disaggregation worth its cost. **Interference**:
in a colocated engine every prompt chunk lengthens every decode row's step.
The token budget absorbs prefill tokens in the memory-bound decode step only
up to $c\_\text{free} = P/\beta - n\_\text{dec}$; past it the compute term and
every decode row's inter-token latency grow. Even with the free chunk used, the
remaining prompt tokens of a long prompt occupy decode steps, so tail TPOT at a
tight objective is set by chunks riding with it. The code trace shows this:
long prompts and short outputs make most processed tokens prompt tokens.

**Resource coupling**: prefill processes $n$ tokens in parallel on the compute
roof of the hardware chapter's
[Training, Prefill and Decode Workloads](06_hardware.md#subsec_lm_hw_decode_step)
and wants compute and a high tensor degree; decode generates one token per
step at about one operation per byte on the memory roof and wants cache
capacity and a large batch. One layout serves neither well: a tensor degree
chosen for prefill leaves decode cache replicated and pays collective latency
every step; a decode layout gives prefill's long prompt a batch of one.
Disaggregation gives each phase its own pool and objective — prefill judged by
TTFT, decode by TPOT. **DistServe** made the two-pool argument and
goodput-optimal split; **Splitwise** split phases across machines over a fast
backplane; **Mooncake** is the cache-centric production scheduler. The
section's node is the single-node reduction: four 2-way tensor groups on eight
A100s, colocated against splits into one, two or three prefill groups.

In numbers, a colocated group's step carries $b n\_{\text{in}}/m$ prefill tokens
for every $b$ decode rows; when $n\_{\text{in}}/m$ is large, the chunk compute
$2N(b n\_{\text{in}}/m)/P\_{\text{eff}}$ exceeds decode rows' weight-read time
and tail TPOT carries it. With prefill on two GPUs and decode on six, decode
steps have no chunks and the tail falls below the objective; different layouts
follow from resource coupling.

### The Costs: Moving the Cache <a id="pd-costs" name="pd-costs"></a>

The first cost is transferring a prompt's cache from prefill to decode. A
prompt of $n$ tokens leaves prefill as $n k\_{\text{KV}}$ bytes distributed
over the prefill group's ranks; the decode group must receive its share at the
same logical positions before its first decode step. The transfer costs
$\alpha + n k\_{\text{KV}}/\beta\_{\text{link}}$ per request, where
$\beta\_{\text{link}}$ is the pool-to-pool link. It is **hidden** behind
prefill when pipelined layer by layer: exposed time is
$\tau\_x + \max(0, T\_x - T\_{\text{pre}})$ with $\tau\_x = T\_x/L$; it is
hidden apart from the first layer's latency when
$\beta\_{\text{link}} \ge k\_{\text{KV}} P\_{\text{eff}}/(2N)$, the reload
threshold applied per request.

The second cost is that **weights are stored in both pools**. A prefill pool
holds weights and transient activations; a decode pool holds weights plus
long-lived cache. On the 8-GPU node a 2-way tensor group of Qwen3-30B-A3B holds
30.5 GB of weights per GPU and about 111,000 cache tokens per group (spare
memory divided by 49,152 bytes per token per GPU), so one prefill and three
decode groups have three groups' cache against four colocated replicas: a
quarter of cache capacity spent on prefill weights. If reservations leave too
little decode cache, the notebook moves a pair to 4-way groups and says so.

The third cost is **pool imbalance and integer granularity**: splits are
integer counts over eight GPUs, and a demand ratio between splits pays the
nearest one's imbalance; a ratio changing over the day can make a fixed split
wrong. The fourth is **lost prefix locality**: a prefix cached in a prefill
pool saves prefill compute but still pays hand-off; cached in the decode
replica the router sends it to, it saves both; caching in both pays for two
copies. The section measures the split without a prefix cache and names the
router's restoration as an exercise.

Against four 2-way groups: colocated all four hold cache; in the one/three
split the prefill group's spare memory is transient, so node cache falls from
444,000 to 333,000 tokens, a quarter less, while weights sit on all eight GPUs
either way. A fast-link transfer is hidden; a slow-link transfer is exposed and
added to TTFT. The split pays when interference's tail reduction exceeds lost
cache and exposed transfer.

### The Transfer Path <a id="pd-transfer" name="pd-transfer"></a>

Moving a request's cache between pools is a point-to-point transfer of blocks,
and the path sets $\alpha$ and $\beta\_{\text{link}}$. A **GPU-to-GPU** path
copies over NVLink inside the node or RDMA between nodes through a transfer
library — NIXL, Mooncake's Transfer Engine — with completion events the
connector waits on. A **host-staged** path copies prefill GPU to pinned host
memory to decode GPU, paying the host link twice plus staging latency.
Bandwidths differ by an order of magnitude: NVLink is hundreds of GB/s each
way, 100 Gb/s network 12.5 GB/s, 10 Gb/s 1.25 GB/s, and host-staged through
one PCIe path is slower than either production link. The T2 pair measures
`d2l.handoff_kv(src, dst, seq_id, via='p2p')` over its NVLink bridge and
`via='host'` through pinned memory; the host path is the teaching point.

On the engine side, the prefill pool finishes the prompt and hands its blocks
to a connector, which copies them to the decode pool: `PagedKV.adopt_prefix`
installs them at the same logical positions and the decode scheduler admits
through `d2l.ContinuousScheduler.add(req, prefilled=True)`, so the first step
is a decode row at the prompt's position. A test compares first-token logits
with a colocated run under the deterministic contract; transfer is measured
under load, not idle, because idle transfer hides link queueing during busy
decode steps. A layer-wise transfer needs the prefill pool to expose each
layer's blocks as computed and the decode pool to receive them in order; a
whole-request transfer after the last layer is serialized and its exposed time
is the full $T\_x$, the worst case pipelining improves on.

In production the transfer is a library operation (NIXL, Mooncake Transfer
Engine) with one-sided reads/writes and completion events; the connector
batches transfers admitted in a step and overlaps them on a separate stream,
recording per-request bytes and exposed time. vLLM's disaggregated prefill and
SGLang's PD disaggregation expose the hand-off as a connector over these
backends; host-staged copies are the fallback and slower row.

### A Fluid Model of Capacity <a id="pd-model" name="pd-model"></a>

The fluid model asks what request rate each layout carries at a stated
objective. With mean prompt length $n\_{\text{in}}$ and mean output length $m$,
a **colocated** group with $b$ decode rows carries $b n\_{\text{in}}/m$ prefill
tokens in steady state and step time $t\_s(b, b n\_{\text{in}}/m)$; its
capacity is

$$\lambda\_{\text{col}} = \frac{b^\ast}{m\\, t\_s(b^\ast, b^\ast n\_{\text{in}}/m)},$$

at the largest feasible $b^\ast$ permitted by cache, token budget or TPOT.
**Disaggregated**, the prefill pool of $n\_p$ GPUs serves each prompt in time
$\tau\_p$, giving $n\_p \rho\_{\max}/\tau\_p$; the decode pool of $n\_d$ GPUs,
each with $b\_d$ chunk-free rows and step time $t\_{\text{dec}}(b\_d)$,
completes $n\_d b\_d/(m t\_{\text{dec}}(b\_d))$. The capacity is

$$\lambda\_{\text{dis}} = \min\left(\frac{n\_p \rho\_{\max}}{\tau\_p},\\; \frac{n\_d b\_d}{m\\, t\_{\text{dec}}(b\_d)}\right)$$

over integer splits $n\_p + n\_d = 8$, with goodput per GPU $\lambda/8$; the
balanced split maximizes the minimum.

Two limits tell the story. In the **compute-bound limit**, colocated chunks and
decode rows share the same compute roof and the objective is loose enough that
the colocated step is acceptable: total arithmetic and weight reads are the
same, so disaggregation only adds transfer and cannot beat colocation. In the
**tight TPOT limit**, colocated chunks push inter-token latency past the
objective while a dedicated decode pool meets it; disaggregation wins when the
colocated step's chunk term pushes its tail past what the clean decode step
meets.

A worked split over four 2-way groups: suppose colocated capacity is 5 requests
per second, a prefill-only group serves 13 and a decode-only group 40. One
prefill and three decode gives $\min(13, 120) = 13$; two/two gives
$\min(26, 80) = 26$; three prefill and one decode gives $\min(39, 40) = 39$
against the colocated layout's $4 \times 5 = 20$. The prompt-heavy trace pushes
the split to prefill; a decode-heavy trace moves it to one/three; a loose
objective raises colocated 5 until the split stops winning.

### The Prefill-to-Decode GPU Ratio <a id="pd-ratio" name="pd-ratio"></a>

Equating the two pools' rates gives

$$\frac{n\_p}{n\_d} = \frac{\tau\_p\\, b\_d}{\rho\_{\max}\\, m\\, t\_{\text{dec}}(b\_d)}.$$

The ratio grows with prefill time per request $\tau\_p$ (longer prompts want
more prefill GPUs) and falls with output length $m$ and decode step time
$t\_{\text{dec}}$ (longer outputs want more decode GPUs). The prompt-heavy code
trace has large $\tau\_p$ and small $m$, so prefill wants two or more of four
groups and a one/three split leaves prefill the bottleneck. A conversation
trace with short prompts and longer outputs moves the ratio toward decode
(one/three balanced). Reasoning workloads with long outputs shift it further
toward decode because each request spends many more decode steps than its
prompt's prefill time. Agent workloads with repeated prefixes shift the other
way: a prefix hit shrinks the effective prompt to the uncached suffix, $\tau\_p$
falls, and the prefill pool's share shrinks — which is why cached-prefix
placement matters and why the cache-aware router and prefix cache are
disaggregation's companions.

Quantitatively, if a prefix cache hits $h$ of the $n\_{\text{in}}$ prompt tokens
on every request, $\tau\_p$ falls to about $\tau\_p(1 - h)$ and $n\_p/n\_d$
falls by the same factor; an agent excerpt with hits near the whole prompt can
shrink the prefill share by an order of magnitude. A reasoning workload with
ten times a chat trace's mean output divides the ratio by ten because $m$ in
the denominator grows. These shifts come from the Mooncake trace statistics,
not a new run, and the formula says which pool absorbs them.

### What the Notebook Measures <a id="pd-notebook" name="pd-notebook"></a>

The notebook asks where the crossover between colocated and disaggregated
serving lies in prompt-to-output ratio and objective tightness, and whether the
fluid model predicts it. The T3 run uses the 8-A100 node with vLLM and NIXL
transfer over node links; the colocated layout is four replicas of 2-way tensor
parallelism, and the splits are one/three, two/two and three/one, all 2-way
groups. Workloads are the Azure conversation and code traces; loads run from
0.5 to 1.3 of saturation for 60 seconds plus a drain, objectives scale from idle
probes, and goodput is recomputed offline at three objective scales from
recorded per-request latencies. The predictions cell runs the fluid model and
`d2l.ClusterSim` — each replica a 30.2 scheduler over `SimExecutor` with
`d2l.kv_transfer_time` on the measured link — over a grid of prompt-to-output
ratios and objective scales before logs are loaded, committing the crossover
map.

The T2 pair runs Qwen3-0.6B on `PagedKV` with the 30.2 scheduler: one colocated
GPU against one prefill and one decode GPU, hand-off through
`d2l.handoff_kv(via='p2p')` over the NVLink bridge and `via='host'` through
pinned memory, at four loads on the clipped Azure code trace, measuring exposed
transfer of both paths. T1 analysis replays committed pair rows and link rows
through `ClusterSim`; only the colocated side and host-staged copy run live, and
the notebook states plainly that no live split was measured on this hardware.

Surviving claims are three: disaggregation beats colocation when the TPOT
objective is tight and prompts are long against outputs (code trace) and loses
or ties when the objective is loose or the split unbalanced (conversation
trace), with the crossover where the map puts it within the fluid model's
stated error; NVLink transfer is hidden and exposed cost appears only on the
host-staged path; and gains at eight GPUs may be small or negative — the
crossovers, not peak ratios, are the deliverable.

### Exposed Transfer Time and Pipelining <a id="pd-derivation" name="pd-derivation"></a>

With $L$ layers, let the cache of an $n$-token prompt be
$T\_x = n k\_{\text{KV}}/\beta\_{\text{link}}$ of transfer and the prompt's
prefill time $T\_{\text{pre}}$. If layer $l$'s $T\_x/L$ bytes move while layer
$l + 1$ prefills, the exposed time is

$$T\_{\text{exposed}} = \tau\_x + \max\left(0,\\; T\_x - T\_{\text{pre}}\right),
\qquad \tau\_x = \frac{T\_x}{L}.$$

When $T\_x \le T\_{\text{pre}}$ the transfer is hidden apart from $\tau\_x$;
otherwise exposure is $\tau\_x + T\_x - T\_{\text{pre}}$. Since
$T\_{\text{pre}} \approx 2 N n/P\_{\text{eff}}$, the hidden condition is

$$\frac{n k\_{\text{KV}}}{\beta\_{\text{link}}} \le \frac{2 N n}{P\_{\text{eff}}}
\quad\Longleftrightarrow\quad
\beta\_{\text{link}} \ge \frac{k\_{\text{KV}} P\_{\text{eff}}}{2 N},$$

the reload threshold restated per request, with $n$ cancelling; $\tau\_x$ is
the price the pipelined path still pays on a fast link.

For Qwen3-30B-A3B's 4,096-token prompt, the cache is 402.7 MB and prefill is
about 0.14 s at half A100 peak. Over NVLink the transfer is under a millisecond
— hidden apart from $\tau\_x$ (under 20 µs at 450 GB/s, 48 layers). Over
100 Gb/s (12.5 GB/s) it is 32.2 ms, below 140 ms prefill, hidden. Over 10 Gb/s
(1.25 GB/s) it is 322 ms, above prefill by 182 ms, exposed by about 0.18 s plus
$\tau\_x = 6.7$ ms. The threshold $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}} /(2N)$ sorts them without computing each case.

The fluid model's limits follow: in the compute-bound limit
$\lambda\_{\text{col}} \ge \lambda\_{\text{dis}}$ for every split because total
arithmetic and weight reads are equal and disaggregation adds transfer;
disaggregation wins when the colocated step time exceeds the clean decode step
by the chunk term and the objective lies between the two. Tighter TPOT and
longer prompts enlarge the winning region; looser objectives favor
colocation's shared weight reads.

### The Crossover Map <a id="pd-crossover" name="pd-crossover"></a>

The crossover map has prompt-to-output ratio $n\_{\text{in}}/m$ on one axis and
time-per-token objective tightness on the other; each region is labeled by the
winner. Colocation wins when the objective is loose or the ratio is small;
disaggregation wins when the objective is tight and prompts are long against
outputs. The ratio sets the prefill-to-decode ratio: a large ratio spends much
of a colocated step on chunks, so the interference disaggregation removes is
large; a small ratio is decode-heavy, chunks are minor, and the split's
duplicated weights and transfer cost are paid regardless. Objective tightness
sets whether the chunk term crosses the limit: a loose objective above the
colocated tail lets colocation share weight reads; a tight one below the clean
decode step makes colocation infeasible on the tail. The fluid model gives each
grid point's winner before the run; measured points are colored by the winner
the logs show.

The deliverable is crossovers, not peak ratios. A single headline ratio from
another deployment — "disaggregation gives N times the goodput per GPU" — is
not transferable: it depends on objective and prompt-output ratio, and a
deployment with a loose objective or decode-heavy ratio can lose goodput to
duplicated weights and transfer. The boundary is a curve rather than a line:
a code trace at a loose objective ties or favors colocation, while a
conversation trace at a tight objective can favor disaggregation if prompts are
long enough. A layout decision places the trace's $(n\_{\text{in}}/m$,
objective<span></span>$)$ point on the map and picks its side.

### Worked Cases: A 4,096-Token Prompt over Three Links and the Hand-Off <a id="pd-worked" name="pd-worked"></a>

**A 4,096-token prompt over three links.** Qwen3-30B-A3B's cache is
$4{,}096 \times 98{,}304 = 402.7$ MB and prefill about 0.14 s at half A100
peak. Over NVLink at ~450 GB/s the transfer is 0.89 ms, hidden apart from
$\tau\_x = 0.89/48 = 18.6$ µs. Over 100 Gb/s (12.5 GB/s) it is 32.2 ms, below
140 ms prefill, hidden apart from $\tau\_x = 0.67$ ms. Over 10 Gb/s (1.25
GB/s) it is 322.1 ms, above prefill by 182 ms, exposed by about 0.18 s with
total exposure about 189 ms including $\tau\_x = 6.7$ ms. The threshold
$\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$ puts NVLink and 100 Gb/s
above it and 10 Gb/s below, matching the times.

**The prefill-to-decode ratio of the two traces.** With code trace mean prompt
2,048 and output 32, and conversation trace 256 and 128, and $\tau\_p$ growing
with $n\_{\text{in}}$ while $t\_{\text{dec}}$ is independent of $m$ at the same
$b\_d$ and $\rho\_{\max}$, the ratio scales as $n\_{\text{in}}/m$: 64 for code
against 2 for conversation, a factor of 32 in desired prefill share. On four
groups the code trace sits on the two- or three-prefill-to-one-decode side and
the conversation trace on one/three. The exact integer split maximizes the
minimum of the two pools' capacities.

**The transfer's exposed and hidden costs.** For Qwen3-0.6B's T2 pair with a
512-token code-trace prompt, the cache is 58.7 MB. Over the NVLink bridge the
transfer is a fraction of a millisecond, hidden behind the 5.6 ms prefill. The
host-staged path at about 25 GB/s pays two copies of $58.7/25 = 2.35$ ms —
about 4.7 ms plus staging — against 5.6 ms prefill; the measured exposed
transfer of the two paths is the reported difference.

**Which pool holds a 512-token prefix.** For Qwen3-30B-A3B the prefix is 50.3
MB and about 17.5 ms of prefill. Over 100 Gb/s the hand-off is 4.0 ms; over
10 Gb/s it is 40.3 ms, longer than the prefill. A prefix cached in the prefill
pool skips the prefill but still pays hand-off; cached in the decode replica
the request is routed to, it skips both, and on 10 Gb/s the hand-off saved
exceeds the prefill saved. Put a prefix in the decode pool the router will
send requests to when the link is slow, and in the prefill pool when the link
is fast.

### The Evaluation Protocol and Artifacts <a id="pd-protocol" name="pd-protocol"></a>

The protocol fixes node, engine and prediction order. The T3 run uses the
8-GPU A100 40 GB node of 30.7 with pinned vLLM and NIXL; link rows come from
`alpha_beta.json` and topology from `nvidia-smi topo -m`. Layouts are four
colocated replicas of 2-way tensor parallelism and the three splits of one, two
and three prefill groups, all 2-way groups; if reservations leave too little
decode cache the second pair moves to 4-way groups and the notebook says so.
Workloads are the Azure conversation and code traces with outputs clipped; loads
run 0.5 to 1.3 of saturation for 60 seconds plus a drain, objectives scale from
idle probes, and goodput is recomputed offline at three scales. The predictions
cell (fluid model and `ClusterSim` over the ratio and objective grid) is
committed before logs are loaded, and measured points are colored by the winner
shown. Transfer is measured under load, not idle, because idle transfer hides
link queueing. The T2 pair runs Qwen3-0.6B on `PagedKV` with the 30.2
scheduler: one colocated GPU against one prefill and one decode GPU, hand-off
through `d2l.handoff_kv(via='p2p')` over the NVLink bridge and `via='host'`
through pinned memory, at four loads on the clipped code trace. T1 analysis
replays committed pair and link rows through `ClusterSim`; only the colocated
side and host-staged copy run live, and the notebook states that no live split
was measured on this hardware. Artifacts are the 30.8 rows of
`lm-serving-t3-logs`, hand-off rows of `lm-serving-t2pair-logs`, the committed
crossover map and calibrated model JSON. Predictions are scored right or wrong
per point with the reason; live points outside a 15%-widened simulator band are
flagged. The T3 procedure budgets about 85 to 100 minutes, with a dry run that
drops one load per layout if the run would exceed two hours.

### Related Methods and Contrasts <a id="pd-relations" name="pd-relations"></a>

**DistServe** is the disaggregation paper whose two-pool argument,
goodput-optimal split and independent objectives the section restates;
**Splitwise** splits phases across machines over a fast backplane;
**Mooncake** is the cache-centric production scheduler placing work by cache
locality; **MegaScale-Infer** separates attention and experts inside a mixture
model. Transfer paths are **NIXL**, Mooncake's Transfer Engine, NVIDIA Dynamo's
disaggregated serving, and vLLM's and SGLang's disaggregated-prefill modes,
with Mooncake and NIXL backends. The rest of the chapter supplies the two
phases' roofs, chunked prefill and token budget, the reload bound and tier
ladder, the layouts, blocks, scheduler hook, step model, objectives and prefix
cache; **How To Scale Your Model** gives the sharded-decode algebra.

### Limits of the Evidence <a id="pd-limits" name="pd-limits"></a>

One node, two traces and one pair. The T3 node is eight A100 40 GB GPUs in
BF16-only configuration with 2-way tensor groups and pinned vLLM and NIXL; a
different NVLink topology or connector changes transfer constants and split
capacity. Workloads are Azure conversation and code traces with clipped
outputs; reasoning and agent shifts are predictions from Mooncake statistics,
not new runs. Objectives scale from idle probes and goodput is recomputed at
three scales, so another scaling moves the crossover boundary. The T2 pair is
Qwen3-0.6B on `PagedKV`, not the 30B mixture; hand-off rows are committed and
replayed, no live split was measured on this hardware, and the host-staged path
is slower than production links and is a teaching point. The fluid model is
steady-state, single-class with mean lengths; its error on disaggregated rows
is reported, and the claims are crossovers and their order, not peak
predictors. Gains at eight GPUs may be small or negative; duplicated weights
shrink decode cache, integer splits on four groups are coarse, and a headline
ratio from another deployment is not transferable. Prefix placement across
pools is left as an open exercise.

### Open Questions <a id="pd-open" name="pd-open"></a>

A router for the split system that sends a request to prefill only when its
prefix is not cached in a decode replica; crossovers for more workloads (long
reasoning outputs, repeated-prefix agents, multi-tenant mixes) and larger
clusters; heterogeneous pools with compute-heavy prefill GPUs, memory-heavy
decode GPUs and different tensor degrees; disaggregation inside mixture models
(MegaScale-Infer); and cache ownership and locality across pools — the
ownership rule, duplication budget and eviction policy across two pools'
caches.

### A Checklist for Disaggregated Serving <a id="pd-checklist" name="pd-checklist"></a>

1. **Price interference and coupling first**: prompt-to-output ratio,
   prefill-chunk fraction of a colocated step and tail TPOT at the tight
   objective; disaggregation is a candidate when chunks push the tail past the
   objective with long prompts.
2. **Compute capacities and split**: colocated
   $\lambda\_{\text{col}} = b^\ast/(m t\_s(b^\ast, b^\ast n\_{\text{in}}/m))$,
   disaggregated $\min(n\_p \rho\_{\max}/\tau\_p,\\; n\_d b\_d/(m t\_{\text{dec}}(b\_d)))$ over integer splits, goodput per GPU
   $\lambda/8$; choose the split maximizing the minimum and compute
   $n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$.
3. **Price transfer**: $T\_x = n k\_{\text{KV}}/\beta\_{\text{link}}$ against
   $T\_{\text{pre}} = 2 N n/P\_{\text{eff}}$; hidden when
   $\beta\_{\text{link}} \ge k\_{\text{KV}} P\_{\text{eff}}/(2N)$, with
   exposed time $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$ and
   $\tau\_x = T\_x/L$; measure under load.
4. **Count weights stored twice**: both pools hold model weights, shrinking
   decode cache (a 2-way group holds 30.5 GB per GPU and about 111,000 cache
   tokens); change group degree and say so if needed.
5. **Keep hand-off exact**: `adopt_prefix` installs blocks at the same logical
   positions and `add(req, prefilled=True)` admits as prefilled; test
   first-token logits against a colocated run under the deterministic contract.
6. **Choose path and verify connector**: GPU-to-GPU over NVLink or RDMA through
   NIXL or Mooncake Transfer Engine against host-staged copy; record path and
   pinned versions; fall back to UCX or SGLang's disaggregation mode.
7. **Commit the predictions cell before logs** and score each measured point
   right or wrong with the reason.
8. **Measure crossovers, not peak ratios**: loads 0.5 to 1.3 of saturation,
   60 seconds plus drain, objectives scaled from idle probes, goodput at three
   scales, repeated run for spread.
9. **State the two limits and placement question**: compute-bound favors
   colocation, tight TPOT favors disaggregation; state which pool holds each
   cached prefix, and measure saved prefill and hit rate if a router restores
   locality.
10. **Record artifacts and flags**: `lm-serving-t3-logs`,
    `lm-serving-t2pair-logs`, crossover map, calibrated model JSON, workloads,
    objectives, link rows, topology and the statement where no live split ran.

### What the Section Establishes <a id="pd-closing" name="pd-closing"></a>

Prefill is compute-bound and wants a high tensor degree; decode is bandwidth-
and capacity-bound and wants cache and large batch; in a colocated engine
prompt chunks lengthen decode steps, so disaggregation gives each phase its own
pool and objective. The price is moving the cache: $T\_x = n k\_{\text{KV}}/ \beta\_{\text{link}}$ against $T\_{\text{pre}} = 2 N n/P\_{\text{eff}}$,
hidden by layer-wise pipelining when
$\beta\_{\text{link}} \ge k\_{\text{KV}} P\_{\text{eff}}/(2N)$, with exposed
time $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$ and $\tau\_x = T\_x/L$. For
Qwen3-30B-A3B's 4,096-token prompt (403 MB, 0.14 s prefill), NVLink (0.9 ms)
and 100 Gb/s (32 ms) hide the transfer and 10 Gb/s (322 ms) exposes about
0.18 s. Other costs are weights in both pools (decode cache shrinks: 2-way
group, 30.5 GB per GPU, about 111,000 cache tokens), integer splits and lost
prefix locality. The transfer path is GPU-to-GPU over NVLink or RDMA with NIXL
or Mooncake Transfer Engine against a host-staged copy, with `adopt_prefix` and
`add(req, prefilled=True)` as hooks. The fluid model gives colocated capacity
$b^\ast/(m t\_s(b^\ast, b^\ast n\_{\text{in}}/m))$ and disaggregated capacity
$\min(n\_p \rho\_{\max}/\tau\_p,\\; n\_d b\_d/(m t\_{\text{dec}}(b\_d)))$ over
splits, goodput $\lambda/8$; the compute-bound limit favors colocation and the
tight TPOT limit favors disaggregation. The ratio
$n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$ follows the
prompt-to-output ratio, shifted toward decode by reasoning workloads and toward
cache hits by repeated prefixes. The notebook sweeps colocated four 2-way
replicas and the three splits on two traces, the pair measures NVLink and
host-staged hand-offs, and the crossover map is the deliverable; which pool a
cached prefix belongs to is the open placement question.

### Notation for This Section <a id="pd-notation" name="pd-notation"></a>

| symbol | meaning |
|---|---|
| $n$, $n\_{\text{in}}$, $m$ | prompt length; mean prompt length; mean output length |
| $k\_{\text{KV}}$ | cache bytes per token (98,304 for Qwen3-30B-A3B; 114,688 for Qwen3-0.6B) |
| $T\_x$, $T\_{\text{pre}}$, $\tau\_x$ | transfer time $n k\_{\text{KV}}/\beta\_{\text{link}}$; prefill time $2Nn/P\_{\text{eff}}$; first-layer transfer $T\_x/L$ |
| $\beta\_{\text{link}}$, $\beta^\ast$ | pool-to-pool link bandwidth; hidden-transfer threshold $k\_{\text{KV}} P\_{\text{eff}}/(2N)$ |
| $n\_p$, $n\_d$ | GPUs in the prefill pool and the decode pool |
| $\tau\_p$, $\rho\_{\max}$ | prefill time per request; utilization the objective allows the prefill pool |
| $b$, $b^\ast$, $b\_d$ | decode rows; largest feasible colocated batch; decode batch per GPU |
| $t\_s$, $t\_{\text{dec}}$ | fitted colocated step time; decode step time |
| $\lambda\_{\text{col}}$, $\lambda\_{\text{dis}}$ | colocated and disaggregated capacity in requests per second |
| $T\_{\text{exposed}}$ | $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$ |

### Reading the Section's Claims <a id="pd-reading" name="pd-reading"></a>

**Identities and derivations** — the interference and coupling arguments,
transfer $T\_x$ against $T\_{\text{pre}}$, hidden threshold $\beta^\ast$ and
exposed time, both capacities, the prefill-to-decode ratio, and transfer times
over NVLink (0.89 ms), 100 Gb/s (32 ms) and 10 Gb/s (322 ms) — are checked in
worked cases. **Implementation checks** — blocks adopted at the same logical
positions with first-token logits equal to colocation under the deterministic
contract, transfer measured under load, path and connector versions recorded —
fail loudly. **Model claims** — disaggregation beating colocation at tight TPOT
and long prompts (code trace) while losing or tying at loose objective or
unbalanced split (conversation trace), crossover within stated model error,
NVLink hidden and host-staged exposed, gains at eight GPUs possibly small or
negative — are measured on the node and pair with predictions committed first.
**Literature directions** — DistServe, Splitwise, Mooncake, MegaScale-Infer,
NIXL and engine disaggregated-prefill modes — are stated with the measurement.

### Summary <a id="summary-8" name="summary-8"></a>

- Prefill and decode disagree on the colocated step: prompt chunks lengthen
  decode steps; prefill is compute-bound and wants high tensor degree, decode
  is bandwidth- and capacity-bound and wants cache and batch; disaggregation
  gives each phase its own pool and objective.
- Moving the cache costs $T\_x = n k\_{\text{KV}}/\beta\_{\text{link}}$ against
  $T\_{\text{pre}} = 2 N n/P\_{\text{eff}}$; layer-wise pipelining hides it when
  $\beta\_{\text{link}} \ge k\_{\text{KV}} P\_{\text{eff}}/(2N)$, with exposed
  time $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$, $\tau\_x = T\_x/L$. For
  Qwen3-30B-A3B's 4,096-token prompt (403 MB, 0.14 s): NVLink 0.89 ms and
  100 Gb/s 32 ms hidden; 10 Gb/s 322 ms exposed by about 0.18 s.
- Other costs: weights in both pools (a 2-way group holds 30.5 GB per GPU and
  about 111,000 cache tokens), integer splits and imbalance, and lost prefix
  locality unless a router restores it.
- The transfer path is GPU-to-GPU over NVLink or RDMA with NIXL or Mooncake
  Transfer Engine against host-staged copy; `adopt_prefix` and
  `add(req, prefilled=True)` are hooks; measure under load.
- Fluid model: colocated
  $\lambda\_{\text{col}} = b^\ast/(m t\_s(b^\ast, b^\ast n\_{\text{in}}/m))$;
  disaggregated $\min(n\_p \rho\_{\max}/\tau\_p,\\; n\_d b\_d/(m t\_{\text{dec}}(b\_d)))$ over splits, goodput $\lambda/8$; ratio
  $n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$. The
  compute-bound limit favors colocation; tight TPOT with long prompts favors
  disaggregation.
- The crossover map plots winner against prompt-to-output ratio and objective
  tightness; reasoning outputs shift toward decode, repeated prefixes shrink
  the prefill pool; crossovers, not peak ratios, are the deliverable.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. **(check) The 4,096-token prompt over three links.** For Qwen3-30B-A3B's
   prompt (403 MB cache, 0.14 s prefill, 48 layers), say whether a layer-wise
   transfer is hidden over NVLink, 100 Gb/s and 10 Gb/s, and compute the
   exposed time on each.
1. **(derive) The prefill-to-decode GPU ratio.** Derive
   $n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$ and
   evaluate for mean prompt/output lengths 2,048/32 and 256/128.
1. **(derive) The compute-bound limit.** Derive the limit where colocation
   cannot be beaten and the condition on TPOT under which disaggregation wins.
1. **(measure) Throttle the staging copy.** Emulate 1 to 16 GB/s links on the
   hand-off toy and locate where the split crosses colocation against
   $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$.
1. **(measure) The prefill pool's tensor degree.** Measure TTFT under 2-way
   against 4-way tensor parallelism in the prefill pool at a fixed decode pool,
   and say what exposed transfer does to the comparison.
1. **(open) A router for the split system.** Send a request to prefill only
   when its prefix is not cached in a decode replica; report saved prefill and
   hit rate on the Mooncake agent excerpt.
1. **(check) Cache bytes and the two pools' weights.** Compute cache bytes of
   a 4,096-token Qwen3-30B-A3B prompt and decode cache capacity of a 2-way
   tensor group on a 40 GB A100 after 30.5 GB of weights; explain why
   disaggregation shrinks decode cache.
1. **(check) Hidden or exposed?** For a 5 GB/s link, compute the hidden
   threshold, transfer time and exposed time of the 4,096-token prompt, and
   state which worked-case link it sits between.

## Serving Many Adapters <a id="sec_lm_multi_model_serving" name="sec_lm_multi_model_serving"></a>

The reader has eight adapters from Chapter 24 on one base model. The opening
cell prints the memory of eight full copies of Qwen3-0.6B — eight times 1.19 GB
of BF16 weights, 9.5 GB — against one base plus eight adapters, about 1.35 GB
for a rank-16 adapter on all seven projections at 20.2 MB each, and the decode
throughput of an engine that serves one adapter at a time by merging and
unmerging as requests interleave. The adapters fit with room to spare, and the
serial engine's throughput falls with adapters in flight because every switch
pays a merge pass. How many adapters can one batch carry, and what does it
cost? The answer is bytes per distinct adapter, not arithmetic: the base term
is shared by every token and only the low-rank term depends on the request. Is
a prefix computed under one adapter worth anything to another? The section
answers no — an adapter changes every later layer's keys and values, so the
prefix cache key carries the adapter.

### Why Adapters Share a Batch <a id="adapt-why" name="adapt-why"></a>

A LoRA adapter modifies each adapted projection by a low-rank update. With
input $x$ of width $d\_{\text{in}}$, base weight $W$ of shape
$[d\_{\text{out}}, d\_{\text{in}}]$, factors $A\_a$ of shape
$[r, d\_{\text{in}}]$ and $B\_a$ of shape $[d\_{\text{out}}, r]$, rank $r$ and
scaling $s = \alpha/r$, the adapted projection is

$$y = x W^{\mathsf{T}} + s (x A\_a^{\mathsf{T}}) B\_a^{\mathsf{T}}.$$

The **base term** is the same matrix for every token of every request: $W$ is
read once regardless of adapter. The **low-rank term** is per request: adapter
$a$ selects $A\_a$ and $B\_a$, of $r(d\_{\text{in}} + d\_{\text{out}})$
parameters or $2r(d\_{\text{in}} + d\_{\text{out}})$ BF16 bytes per projection.
A batch of tokens from different adapters shares one base product and pays only
the low-rank products of adapters present. The adapter, scaling, merge and
unmerge are [Low-Rank Adaptation](08_finetuning.md#sec_lm_lora)'s.

**Merged serving** folds the adapter into a copy of the base,
$W' = W + s B\_a A\_a$, giving one matrix product with no extra bytes or
arithmetic per token; it costs a weight copy per adapter, or a merge/unmerge
whenever the adapter changes, and serves one adapter per replica. **Unmerged
serving** keeps one base and the small factors, adding distinct adapters'
factor bytes rather than per-token arithmetic. The choice is a traffic
statistic: merge a dominant adapter into a replica, batch a long tail from one
base. The opening cell's serial engine makes the wrong choice: merging and
unmerging as requests interleave makes throughput fall with adapters in flight.

On the build box, merging a rank-16 adapter touches the seven adapted
projections' 0.88 GB of BF16 matrices, read and written (1.76 GB) at 1 TB/s,
about 1.8 ms, against a 1.5 ms decode step; with different adapters
interleaving every token, a merge or unmerge occurs about every step and
throughput falls by half or more.

### Three Ways to Compute the Batched Term <a id="adapt-modes" name="adapt-modes"></a>

For a step of $T$ tokens with $A\_{\text{dist}}$ distinct adapters and $N$
resident adapters, the low-rank term can be computed three ways. **Grouped by
adapter** sorts tokens by adapter and computes $x\_\text{seg} A\_a^{\mathsf{T}}$
then $(\cdot) B\_a^{\mathsf{T}}$ per segment: each adapter's factors are read
once and the base product is shared, costing
$2 A\_{\text{dist}} r(d\_{\text{in}} + d\_{\text{out}})$ bytes per projection —
the fewest — at two small launches per segment plus gather/scatter. **Gathered
per token** computes each token's two small products with one launch per
projection: it reads factors per token, $2 T r(d\_{\text{in}} + d\_{\text{out}})$
bytes, independent of distinct adapters but growing with $T$, and is
launch-efficient. **Dense masking** stacks the $N$ resident adapters into dense
$[Nr, d\_{\text{in}}]$ and $[d\_{\text{out}}, Nr]$ matrices, masks all but each
token's adapter and runs two dense products:
$2 N r(d\_{\text{in}} + d\_{\text{out}})$ bytes, independent of $T$ and
$A\_{\text{dist}}$ but growing with $N$, with two launches. Production kernels —
Punica's **SGMV** for grouped/per-token forms and **BGMV** for the batched
form — fuse gather/scatter into the small products and remove per-segment
launches.

The byte accounts per projection, with base weight bytes
$2 d\_{\text{in}} d\_{\text{out}}$, are

$$2 A\_{\text{dist}} r (d\_{\text{in}} + d\_{\text{out}})
\quad\text{(grouped)}, \qquad
2 T r (d\_{\text{in}} + d\_{\text{out}})
\quad\text{(gathered)}, \qquad
2 N r (d\_{\text{in}} + d\_{\text{out}})
\quad\text{(dense)}.$$

Over Qwen3-0.6B's seven projections at $r = 16$ the overhead is 0.0229
$A\_{\text{dist}}$ of base bytes, so grouped doubles decode bytes at about 44
distinct adapters; dense is 0.0229 $N$ and gathered 0.0229 $T$ (73% of base
bytes at $T = 32$ for any adapter count). At $T = 32$, $A\_{\text{dist}} = 4$,
$N = 16$, grouped has the fewest bytes and most launches, gathered the fewest
launches and most bytes, dense between; the reference grouped mode is
launch-bound for large $A\_{\text{dist}}$, and fused SGMV is the production
remedy, keeping grouped bytes with one launch per projection. The kernels do
not change the byte account, only the launch term.

### Adapters in the Engine <a id="adapt-engine" name="adapt-engine"></a>

Adding adapters to the ragged step is small in the model and large in the
scheduler. `d2l.StepBatch` gains an `adapter_ids` array, one small integer per
token (`-1` for base-model tokens).
`d2l.multi_lora_linear(x, W, A_stack, B_stack, adapter_ids, scale, mode)` is
the adapted projection; `d2l.attach_adapters` installs adapter-aware
projections and `d2l.detach_adapters` removes them. The forward pass and the
scheduler's four moves are unchanged; adapter id travels with the request, and
sampling, positions and cache writes are untouched. The adapted projections are
the seven LoRA-targeted projections — query, key, value, output, gate, up and
down — per layer.

Adapters live in a **pool** of resident slots, `d2l.AdapterPool`: $N$ slots in
GPU or pinned host memory. A resident adapter runs immediately; a miss waits
for a slot; eviction is LRU among **unpinned** adapters, since running
requests' adapters cannot be evicted. Hit rate follows Che's approximation for
uniform-size items; the 16-slot pool over 64 Zipf adapters follows Che within a
few points. A miss loads the adapter over the host-to-device link: the 20.2 MB
rank-16 adapter of Qwen3-0.6B loads in $20.2\\,\text{MB}/25\\,\text{GB/s} = 0.8$
ms, small against a decode step; the rank-64 adapter on Qwen3-8B is about 349
MB, loading in 14 ms at 25 GB/s or 70 ms at 5 GB/s — a visible stall.

**Prefetching** hides loads: the scheduler looks at the waiting queue and a
second stream loads the next $k$ waiting requests' adapters before admission,
overlapping a miss with current compute. Adapter slots and paged cache blocks
can be **paged in one pool** (S-LoRA's design); the notebook uses a separate
16-slot array and names unified paging as the production form. A request
arriving with an adapter id looks it up; a hit pins the slot and sets the
token's adapter id; a miss takes the LRU unpinned slot, loads the adapter with
`d2l.AdapterPool.load` and waits; if every slot is pinned, admission waits,
showing in TTFT. Sixteen slots of rank-16 adapters hold 323 MB in host memory
against the 1.19 GB base on GPU.

### Cache Correctness <a id="adapt-cache" name="adapt-cache"></a>

A prefix computed under one adapter is worth nothing to another. The low-rank
update changes the projection at every adapted layer, and every later layer's
keys and values depend on it: the same tokens prefilled under adapters $a$ and
$b$ produce different keys and values from the first adapted projection onward.
A cache keyed only by token ids would return $a$'s activations to $b$'s request
— **wrong activations, not stale ones** — giving a plausible but wrong
continuation at the first decode token. The cache key therefore includes the
adapter id, as
[When Two Requests May Share](14_serving-01-workloads-and-service-objectives.md#prefix-when)
requires: `d2l.RadixCache(key_prefix=...)` takes the adapter id as part of the
key prefix, and `d2l.TieredKV` and host-tier blocks inherit it. Two requests
share only with the same adapter (or both none); a base request never shares
with an adapted one. The correctness cell caches a prefix under $a$, shows the
hit for $a$, the miss for $b$, and once — as a negative test — that a cache
without the adapter in its key returns wrong tokens for $b$.

An adapter's prefix is stored once and shared across its requests, with the
per-adapter key prefix one more field in the chained page hash. A server with
64 adapters and a shared system prompt holds one copy per adapter that used it,
because each adapter's keys and values differ — the price of the exact answer.
Under unified paging, per-adapter entries and adapter weights compete for one
pool; eviction should value a block shared by many of an adapter's requests
over a private one.

### Routing between Models and Cascades <a id="adapt-routing" name="adapt-routing"></a>

The same stack can route between models of different sizes. A **cascade** lets
a cheap model answer first, a confidence signal decides escalation, and the
strong model answers escalated queries; a **router** picks the model before
generating. A cascade's cost is the cheap model on every query plus the strong
model on the escalated fraction; its accuracy is the cheap model's on
non-escalated queries and the strong model's on escalated ones. The
**random-mixing line** is the straight line between weak-only and strong-only
operating points; a useful router must lie above it in accuracy against cost.
The **oracle bound** is $p\_S + \min(\delta, q)$: $p\_S$ is strong-model
accuracy, $\delta$ the fraction of queries the weak model answers correctly
where the strong model is wrong, and $q$ the fraction the cascade can afford to
escalate — an oracle improves on the strong model by at most the smaller of the
two. Evaluating a confidence router and a learned router against these lines —
accuracy against mean cost per query for Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B
on a verifiable task, with paired intervals — is the open exercise; committed
per-item outputs `lm-cascade-items` let it run without a live model. A cascade
has two thresholds (confidence and cost budget $q$); a router has one decision
per query and no strong call on queries it does not route.

### What the Notebook Measures <a id="adapt-notebook" name="adapt-notebook"></a>

The notebook asks how decode step time grows with distinct adapters in a batch,
and whether batched serving holds goodput where the serial engine loses it. The
model is Qwen3-0.6B through `RaggedLM` with `d2l.attach_adapters`; adapters are
rank-16 on all seven projections (random for timing, the trained rank-8
`lm-lora-r1-demo` of 24.4 zero-padded to 16 for correctness); the pool holds 16
slots over 64 adapters in host memory. Correctness checks each mode against
merged-weight output (`atol = rtol = 1e-5`), PEFT for one adapter, and the base
for adapter id $-1$; the cache cell checks the hit under $a$, miss under $b$,
and wrong tokens without the key. The microbenchmark measures step time at
$T = 32$ for $A\_{\text{dist}}$ in $\lbrace 1, 2, 4, 8, 16, 32 \rbrace$ under
grouped, gathered, dense-masked, base-only and serial-merge modes, fitting the
slope against 0.0229 per adapter. Curves run the scheduler with Zipf-popular
adapters over 64 adapters on the clipped Azure conversation trace at six loads
with three engines — base-only, batched, serial merge; pool hit rate against
slots is plotted with Che's curve, and three live loads calibrate simulated
curves.

Surviving claims are six: grouped step time grows about linearly in
$A\_{\text{dist}}$ with slope near ideal bytes times measured inefficiency;
gathering costs a constant proportional to $T$ even at one adapter; dense
masking costs a constant in $N$; serial merging scales as $A\_{\text{dist}}$;
under Zipf popularity batched goodput stays near base-only while serial
saturation falls with adapters in flight; and pool hit rate follows Che within
a few points with negligible stalls for the 20.2 MB adapters, while the 349 MB
rank-64 load time is table arithmetic.

### Bytes of Heterogeneous Batching <a id="adapt-derivation" name="adapt-derivation"></a>

For a projection with base weight $W$ of shape $[d\_{\text{out}}, d\_{\text{in}}]$,
rank $r$, batch $T$, $A\_{\text{dist}}$ distinct adapters and $N$ resident
adapters, the base read is $2 d\_{\text{in}} d\_{\text{out}}$ bytes. **Grouped**
reads the base once and each distinct adapter's factors once:

$$B\_{\text{grouped}} = 2 d\_{\text{in}} d\_{\text{out}} +
2 A\_{\text{dist}} r (d\_{\text{in}} + d\_{\text{out}}).$$

**Gathered per token** has adapter term $2 T r(\cdot)$, growing with batch;
**dense masking** has $2 N r(\cdot)$, growing with resident pool; **serial
merging** serves one adapter per pass, costing about $A\_{\text{dist}}$ weight
passes against grouped's one pass plus small adapter terms. Summed over the
seven projections, the adapter-to-base ratio is

$$\frac{\text{adapter bytes}}{\text{base bytes}} = 0.0229\\,A\_{\text{dist}}$$

for grouped at Qwen3-0.6B's seven projections and $r = 16$ (the 0.0229 is
$\sum\_{\text{proj}} r(d\_{\text{in}} + d\_{\text{out}})/(d\_{\text{in}} d\_{\text{out}})$, BF16's factor two cancelling); the same constant multiplies
$N$ for dense and $T$ for gathered. Grouped overhead doubles the step's weight
bytes at $A\_{\text{dist}} = 1/0.0229 \approx 44$; dense doubles at
$N \approx 44$; gathered doubles at $T \approx 44$ tokens regardless of adapter
count. Serial merging loses for every $A\_{\text{dist}} \ge 2$: at two adapters
it pays two full weight passes against grouped's one plus $4.6\\%$ of a pass.
Merging one dominant adapter into a separate pass never pays at decode because
the pass adds nearly a full base-weight read (1.19 GB for Qwen3-0.6B) while the
batched low-rank term costs 0.0229 of that per adapter. Merging pays only when
an adapter's traffic is so dominant that its replica serves no other adapter.

The terms: the base read is independent of $T$; the grouped adapter term is
independent of $T$ because each distinct adapter's factors are reused by its
segment; gathered grows with $T$; dense grows with $N$. The constant 0.0229
scales with rank and the number of targeted projections.

### Rank Heterogeneity: Padding against Grouping <a id="adapt-rank" name="adapt-rank"></a>

Adapters need not share a rank. A kernel that stacks factors into one array
pads every adapter to the largest rank $r\_{\max}$, charging each at
$r\_{\max}$ even when its own rank is smaller: for ranks
$\lbrace 8, 16, 32, 64 \rbrace$, padding to 64 reads $4 \times 64 = 256$
rank-units against $8 + 16 + 32 + 64 = 120$, an overhead of
$256/120 = 2.13$ times, 113% extra. **Grouping by rank** runs the kernel per
distinct rank (or uses per-adapter offsets and ranks, as SGMV does), reading
each adapter at its own rank and paying launches per rank group. The padding
formula is $\sum\_i r\_{\max}/\sum\_i r\_i$; a server with mixed ranks should
group or bucket by rank rather than pad to the largest. The exercise measures
padding against grouping on the same batch; the notebook's timing adapters are
all rank 16 so the 0.0229 slope is clean, and the trained rank-8 adapter is
zero-padded to 16 for correctness only.

Bucketing helps memory too: a rank-8 adapter padded to 64 occupies four times
its unpadded bytes in stacked matrices; store each adapter at its own rank and
pad only inside the kernel's temporary stack.

### Worked Cases: T = 32, Four Adapters and a Rank-64 Adapter <a id="adapt-worked" name="adapt-worked"></a>

**Ranking the three modes at $T = 32$, $A\_{\text{dist}} = 4$, $N = 16$.**
Adapter bytes relative to the base pass: grouped $0.0229 \times 4 = 0.0916$
(9.2%), dense $0.0229 \times 16 = 0.366$ (36.6%), gathered $0.0229 \times 32 = 0.733$ (73.3%), serial merging about four weight passes. Ranked by bytes:
grouped, dense, gathered, serial. Ranked by launches per projection: gathered
one, dense two, grouped two small products per adapter segment (8 launches
unless fused), serial merge/unmerge plus a pass per adapter. Grouped has the
fewest bytes and most launches; its eight launches can make it slower than
dense masking, and fused SGMV is the remedy.

**The opening cell's memory and serial engine.** Eight copies of Qwen3-0.6B's
1.19 GB weights are 9.52 GB; one base plus eight rank-16 adapters of 20.2 MB is
$1.19 + 0.162 = 1.35$ GB, saving 8.17 GB — fitting on one 16 GB GPU or not. The
serial engine's merge pass reads and writes 0.88 GB of adapted weights, 1.76 GB
at 1 TB/s, about 1.8 ms against a 1.5 ms decode step; with eight adapters
interleaving, throughput falls, while the batched engine runs all eight from
the single 1.19 GB base and pays 20.2 MB adapter bytes. If `lm-lora-r1-demo` is
unavailable, three one-epoch adapters (about two minutes each) are trained for
correctness; timing adapters are random with the same sizes.

**A rank-64 adapter on Qwen3-8B.** Qwen3-8B has 36 layers, hidden width 4,096,
intermediate 12,288, query/output width 4,096 and key/value width 1,024; the
seven projections' $d\_{\text{in}} + d\_{\text{out}}$ sum to
$8{,}192 + 5{,}120 + 5{,}120 + 8{,}192 + 16{,}384 + 16{,}384 + 16{,}384 = 75{,}776$ per layer, or $2{,}727{,}936$ over the model. At rank 64 an adapter
has $64 \times 2{,}727{,}936 = 174{,}587{,}904$ parameters, or 349.2 MB in
BF16, loading in 14.0 ms at 25 GB/s or 69.8 ms at 5 GB/s. Against 0.8 ms for a
20.2 MB rank-16 adapter on Qwen3-0.6B, this is where a miss is a visible stall
and prefetching matters.

**The break-even between serial merging and grouped batching.** Serial merging
with $A\_{\text{dist}}$ adapters pays about $A\_{\text{dist}}$ weight passes;
grouped pays $1 + 0.0229 A\_{\text{dist}}$. At $A\_{\text{dist}} = 2$: serial
about 2 passes, grouped 1.046, and the gap widens. Merging one dominant adapter
into a separate pass never pays at decode because the pass adds a full
base-weight read while sharing the batch adds only 0.0229.

**The pool's hit rate at 16 slots and 64 adapters.** Under Zipf(1) popularity,
Che's equation at $C = 16$ gives $A(16) = 5.706$ and a request-weighted hit
probability of about 0.592; just under three fifths of requests hit a resident
adapter and the rest pay the 0.8 ms load, negligible against a decode step.
Measured hit rate follows Che within a few points across the slot sweep, and
prefetching covers remaining misses.

### The Evaluation Protocol and Artifacts <a id="adapt-protocol" name="adapt-protocol"></a>

The protocol fixes model, adapters and exactness order. The model is
Qwen3-0.6B through `RaggedLM` with `d2l.attach_adapters`; timing adapters are
rank-16 on all seven projections at fixed seeds; the correctness adapter is
the trained rank-8 `lm-lora-r1-demo` zero-padded to 16, or three trained
one-epoch adapters if unavailable; the pool holds 16 slots over 64 adapters in
host memory, with host-to-device bandwidth from the hardware chapter's row.
Correctness runs before timing: each mode equals merged-weight output for each
adapter's tokens in float32 (`atol = rtol = 1e-5`), equals PEFT for one
adapter, equals base for adapter id $-1$; the prefix cache cell checks hit under
$a$, miss under $b$, and wrong tokens from a cache without the key once.

The microbenchmark measures step time at $T = 32$ for $A\_{\text{dist}}$ in
$\lbrace 1, 2, 4, 8, 16, 32 \rbrace$ under grouped, gathered, dense-masked,
base-only and serial-merge modes, with fitted slope against 0.0229 and
launches per mode; rank heterogeneity and prefetching are exercises. Curves run
the 30.2 scheduler with Zipf-popular adapters over 64 adapters on the clipped
Azure conversation trace at six loads with three engines (base-only, batched,
serial merge), simulator sweeps using the fitted overhead and three live loads
calibrating; rows report goodput, tail TTFT and tail TPOT with intervals.
vLLM's adapter serving (`--enable-lora`, `--max-loras`, `--max-lora-rank`) is
the production comparison at the pinned version, read from the committed
artifact or run live. Artifacts are `lm-multilora-timing` and
`lm-cascade-items`; the statistical protocol is 30.1's (repeated microbenchmark
points, six loads from 0.2 to 1.3 of saturation with three seeds, five
simulator seeds for the hit-rate sweep, three live loads compared with a
15%-widened band).

### Related Methods and Contrasts <a id="adapt-relations" name="adapt-relations"></a>

**S-LoRA** introduced unified paging of many concurrent adapters and
heterogeneous batching, naming the bytes-per-adapter cost; **Punica**
introduced SGMV and multi-tenant adapter scheduling; SGMV, BGMV and engine
fused kernels are fused versions of grouped and gathered modes. vLLM's LoRA
Adapters page is adapter serving in production with the flags the notebook
compares against. **RouteLLM** is the learned-router framework and
**FrugalGPT** the cascade paper behind the routing paragraph and exercise; the
random-mixing line and oracle bound are the section's own framing. The low-rank
layer, scale and merge are
[Low-Rank Adaptation](08_finetuning.md#sec_lm_lora)'s. The rest of the chapter
supplies the ragged step and scheduler, prefix cache keys and Che, paged cache
blocks, objectives, layouts and the hardware chapter's decode bound and
host-to-device bandwidth. CMU 11-868's LoRA lecture, *LoRA Without Regret* and
Inside vLLM are the course, quality and production relatives.

### Limits of the Evidence <a id="adapt-limits" name="adapt-limits"></a>

One base model, one host and one benchmark. Qwen3-0.6B with rank-16 adapters on
seven projections: a larger base, different target modules or rank change the
0.0229 constant — the formula is the derivation, the constant is the
notebook's — and the 8B rank-64 adapter is table arithmetic, not a live
benchmark. Timing adapters are random (trained factors have the same size),
while the correctness adapter is zero-padded to 16. Host-to-device bandwidth is
the hardware chapter's measured row; another PCIe link moves the 0.8 and 14 ms
in proportion.

The reference grouped mode is launch-bound for large $A\_{\text{dist}}$ and may
look worse than dense masking for a small pool; fused kernels are named as the
remedy. Pool hit rate follows Che as a model of LRU over adapters; stalls are
measured for the 20 MB adapters, while the 349 MB rank-64 load time is
arithmetic. The pool is a separate 16-slot array, not S-LoRA's unified paging,
and the serial-merge engine is a reference that merges/unmerges per switch,
showing the wrong regime for a long tail. The routing and cascade material is
one paragraph plus a committed-items exercise; no router is trained or cascade
served live. Multi-tenant fairness across adapters and interaction with
preemption and overload are not tested.

### Open Questions <a id="adapt-open" name="adapt-open"></a>

Routing and cascades: training routers, choosing confidence features and
thresholds, and whether learned routers generalize; fused kernels that read each
adapter once, handle per-adapter ranks without padding and fuse gather/scatter;
adapter pool policy with popularity-aware prefetching, tenant reservations and
a unified memory budget competing with KV cache; unified paging and
heterogeneous parallel layouts (adapter-aware tensor parallelism, coexistence
with expert parallelism); and approximate prefixes across adapters (base prefix
plus delta or CacheBlend-style partial recomputation) against the exact
per-adapter key.

### A Checklist for an Adapter Server <a id="adapt-checklist" name="adapt-checklist"></a>

1. **Decide merged against batched by traffic**: merge a dominant adapter into
   a replica; for a long tail use the unmerged pool. Print the break-even:
   grouped overhead $0.0229 A\_{\text{dist}}$, doubling near 44 adapters;
   serial merging loses for every $A\_{\text{dist}} \ge 2$.
2. **Carry the adapter id per token** (`adapter_ids`, $-1$ for base) and
   compute the low-rank term in the mode the step favors: grouped for few
   distinct adapters and large $T$, gathered for simple launch, dense for a
   small resident pool; name fused kernels as the remedy for launches.
3. **Check the three modes' exactness before timing**: equal merged-weight
   output at `atol = rtol = 1e-5`, equal PEFT for one adapter, equal base for
   id $-1$.
4. **Put the adapter in the prefix cache key** with
   `RadixCache(key_prefix=...)`; a cache without it returns wrong activations,
   not stale ones; test hit under $a$, miss under $b$, wrong-token negative.
5. **Size the pool by Che's curve**: 16 slots over 64 Zipf adapters give about
   0.592 hit probability; miss load is bytes over host link (20.2 MB in 0.8 ms
   at 25 GB/s; 349 MB rank-64 on Qwen3-8B in 14 ms at 25 GB/s or 70 ms at
   5 GB/s).
6. **Pin running requests' adapters**, admit only when a slot is free, and
   prefetch the next $k$ waiting adapters on a second stream; report tail TTFT
   against miss rate and load time.
7. **Bucket or group by rank** rather than padding to $r\_{\max}$: ranks 8,
   16, 32, 64 padded to 64 read 2.13 times the bytes.
8. **Count all modes' bytes before choosing**: grouped
   $2 A\_{\text{dist}} r(\cdot)$, gathered $2 T r(\cdot)$, dense $2 N r(\cdot)$
   against base $2 d\_{\text{in}} d\_{\text{out}}$; at $T = 32$,
   $A\_{\text{dist}} = 4$, $N = 16$: grouped 9.2%, dense 36.6%, gathered 73.3%,
   serial about four passes.
9. **Report goodput against base-only and serial merge** under Zipf
   popularity, with pool hit rate and load stalls beside the curve.
10. **State what the evaluation does not cover**: one base and host, random
    rank-16 timing adapters, zero-padded correctness adapter, separate pool
    rather than unified paging, arithmetic rank-64 load time, and committed
    items rather than a trained router.

### What the Section Establishes <a id="adapt-closing" name="adapt-closing"></a>

An adapter's projection is $y = x W^{\mathsf{T}} + s (x A\_a^{\mathsf{T}}) B\_a^{\mathsf{T}}$: the base term is shared by every token and only the
low-rank term depends on the request, so adapters sharing a base share one
batch at the cost of bytes per distinct adapter, not per-token arithmetic.
Merged serving folds one adapter into a replica and is free per token but
serves one adapter; unmerged keeps one base and pays
$2r(d\_{\text{in}} + d\_{\text{out}})$ BF16 bytes per adapted projection per
distinct adapter, and traffic decides. The three modes are grouped
($2 A\_{\text{dist}} r(\cdot)$ bytes, each adapter read once), gathered per
token ($2 T r(\cdot)$) and dense-masked ($2 N r(\cdot)$), with SGMV and BGMV as
fused kernels; over Qwen3-0.6B's seven projections at $r = 16$ the grouped
overhead is 0.0229 $A\_{\text{dist}}$, doubling near 44 adapters, while serial
merging pays about $A\_{\text{dist}}$ weight passes and loses for every
$A\_{\text{dist}} \ge 2$; at $T = 32$, $A\_{\text{dist}} = 4$, $N = 16$ the
byte ranking is grouped (9.2%), dense (36.6%), gathered (73.3%), serial (about
four passes), and the launch ranking prefers gathered. The adapter id is a
per-token field; adapters live in a pinned LRU pool whose hit rate follows Che
(about 0.592 for 16 slots over 64 Zipf adapters) with prefetching hiding loads
(20.2 MB in 0.8 ms at 25 GB/s; the 349 MB rank-64 Qwen3-8B adapter loads in
14 ms at 25 GB/s or 70 ms at 5 GB/s), and mixed ranks are grouped or bucketed
rather than padded to $r\_{\max}$ (padding 8, 16, 32, 64 to 64 reads 2.13 times
the bytes). A prefix computed under one adapter is worth nothing to another, so
the prefix cache key carries the adapter id; routing between models and
cascades — cheap model, confidence signal, random-mixing line, oracle bound
$p\_S + \min(\delta, q)$ — is the section's one-paragraph relative.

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

**Identities and derivations** — the projection, the three modes' bytes against
base $2 d\_{\text{in}} d\_{\text{out}}$, the 0.0229 constant and break-even
near 44 adapters, adapter sizes and load times (20.2 MB and 0.8 ms for rank 16
on Qwen3-0.6B; 349 MB and 14 ms or 70 ms for rank 64 on Qwen3-8B), the 2.13
padded-rank overhead, and the random-mixing line and oracle bound — are checked
in worked cases. **Implementation checks** — each mode equal to merged-weight
output at `atol = rtol = 1e-5`, equal PEFT for one adapter, equal base for id
$-1$, hit under $a$, miss under $b$, wrong tokens without the key — fail
loudly. **Model claims** — grouped time growing linearly in $A\_{\text{dist}}$
near ideal bytes times inefficiency, gathering costing a constant in $T$,
dense masking a constant in $N$, serial merging scaling as $A\_{\text{dist}}$,
batched goodput staying near base-only under Zipf while serial saturation
falls, and pool hit rate following Che with negligible stalls for 20.2 MB
adapters — are measured on Qwen3-0.6B with the clipped Azure trace.
**Literature directions** — S-LoRA, Punica, RouteLLM, FrugalGPT, vLLM flags —
are stated with the measurement.

### Summary <a id="summary-9" name="summary-9"></a>

- An adapter's projection is
  $y = x W^{\mathsf{T}} + s(x A\_a^{\mathsf{T}})B\_a^{\mathsf{T}}$; the base
  term is shared by every token and the low-rank term is per request, so
  adapters sharing a base share one batch at the cost of bytes per distinct
  adapter, not per-token arithmetic. Merged serving is free per token but one
  adapter per replica; unmerged serves a long tail from one base.
- Three modes: grouped by adapter ($2 A\_{\text{dist}} r(\cdot)$ bytes, each
  adapter read once, launches per adapter), gathered per token ($2 T r(\cdot)$,
  one launch, bytes grow with batch) and dense-masked ($2 N r(\cdot)$, bytes
  grow with resident pool); SGMV and BGMV are fused kernels.
- Over Qwen3-0.6B's seven projections at $r = 16$, grouped overhead is 0.0229
  $A\_{\text{dist}}$, doubling near 44 distinct adapters; serial merging pays
  about $A\_{\text{dist}}$ weight passes and loses for every
  $A\_{\text{dist}} \ge 2$; at $T = 32$, $A\_{\text{dist}} = 4$, $N = 16$, the
  ranking is grouped (9.2%), dense (36.6%), gathered (73.3%), serial (about
  four passes).
- In the engine, adapter id is a per-token `adapter_ids` field; a 16-slot pool
  over 64 Zipf adapters follows Che (about 0.592 hit probability) with LRU
  eviction, pinning and prefetching. A 20.2 MB rank-16 adapter loads in 0.8 ms
  at 25 GB/s; a 349 MB rank-64 adapter on Qwen3-8B loads in 14 ms at 25 GB/s
  or 70 ms at 5 GB/s. Padding ranks 8, 16, 32, 64 to 64 reads 2.13 times the
  bytes; group or bucket by rank.
- A prefix computed under one adapter is worth nothing to another: the adapter
  changes every later layer's keys and values, so the prefix cache key includes
  the adapter id; a cache without it returns wrong activations.
- Routing between models and cascades is the one-paragraph relative: a cheap
  model answers and escalates on confidence, a router picks the model before
  generating; the random-mixing line and oracle bound $p\_S + \min(\delta, q)$
  frame the accuracy-cost exercise.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. **(check) A rank-64 adapter on Qwen3-8B.** Compute its BF16 size on all
   seven projections (36 layers, hidden 4,096, intermediate 12,288, KV width
   1,024) and load time at 25 and 5 GB/s.
1. **(check) Ranking the three modes.** For $T = 32$, $A\_{\text{dist}} = 4$,
   $N = 16$, rank grouped, gathered, dense-masked, base-only and serial merge
   by bytes and launches; say which mode a fused kernel changes.
1. **(derive) The break-even for serial merging.** Derive the break-even
   adapter count against grouped batching; explain why merging one dominant
   adapter into a separate pass never pays at decode.
1. **(derive) The padded-rank overhead.** Derive the overhead for ranks
   $\lbrace 8, 16, 32, 64 \rbrace$ at $r\_{\max}$ and evaluate it against
   grouping by rank.
1. **(measure) Rank heterogeneity.** Measure padding against grouping by rank
   on the same mixed-rank batch; report bytes and step time for both.
1. **(measure) Prefetching the next adapters.** Prefetch the next $k$ waiting
   requests' adapters on a second stream and measure tail TTFT at a 70% hit
   rate, predicting the stall from miss rate and load time first.
1. **(open) Routing between models and cascades.** For Qwen3-0.6B, Qwen3-1.7B
   and Qwen3-4B on a verifiable task, draw accuracy against mean cost per query
   for a confidence router and a learned router against the random-mixing line
   and oracle bound, with paired intervals over items, and say when a cascade
   beats the strong model alone at lower cost.
1. **(check) The opening cell's memory and pool hit rate.** Compute memory of
   eight full copies of Qwen3-0.6B against one base plus eight rank-16 adapters
   (20.2 MB each), and Che's hit probability for the 16-slot pool over 64 Zipf
   adapters.
