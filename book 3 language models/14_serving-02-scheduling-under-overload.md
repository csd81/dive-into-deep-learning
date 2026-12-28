# Serving Systems — Part 2 of 3

Part 2 of 3 of [Serving Systems](14_serving.md).

## Scheduling under Overload <a id="sec_lm_overload_scheduling" name="sec_lm_overload_scheduling"></a>

The reader offers the chunked engine 1.3 times its saturation rate. The opening
cell prints a queue growing without bound, a tail TTFT growing with the run's
length, and goodput zero while throughput is at maximum: the GPU never idles,
yet no request meets its contract. What should a server do with work it cannot
finish in time? The answer is a set of per-iteration policies — shedding,
preemption, priorities and a fair queue — and the policy, not the hardware,
sets goodput and fairness from there. Where a paused request's cache goes is
the swap-against-recompute question derived here; tiers beyond the host are
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores)'s.

### Goodput and Shedding <a id="overload-shed" name="overload-shed"></a>

Past the knee with nothing intervening, arrivals exceed capacity, the waiting
line grows at the difference, and TTFT grows with the run's length. Under a
goodput objective, a request whose elapsed wait has already exceeded its
`slo_ttft` is doomed: serving it cannot make it good and delays requests behind
it that could still be good. **Admission control** turns this into **shedding**:
`d2l.shed_at_slo` compares each waiting request's elapsed time since intended
send with its `slo_ttft` before admission, drops those past it, and counts them
in the **shed fraction**; shed requests are failed requests in goodput, not
invisible ones.

Shedding is a scheduling feature, not a client timeout: the server has the
queue, elapsed time and objective and can decide at the head each iteration; a
client that gives up would leave work arriving from clients that keep retrying.
What the client sees is a refusal (overload response or closed stream), and
server statistics record shed count beside goodput. **Backpressure** is the
same idea at the admission boundary, refusing new requests so the client's
retry loop holds the excess.

Each iteration, before the scheduler's four moves, the engine walks the waiting
queue in arrival order and removes requests past `slo_ttft`, stopping early
when ordered by arrival if a request is still inside its limit (or continuing
when tight objectives sit behind loose ones). Running requests are not shed by
elapsed time: they have met TTFT and are judged by TPOT and length, with
preemption pausing them if slots or blocks are needed. Shedding keeps goodput
near capacity under overload: requests arriving to a short queue are served
within limits, while requests that would miss are refused at the head and
consume no capacity; shed fraction rises with offered load. A class with no
objective is not shed by an objective it lacks, which the priority policy
handles; the notebook measures shedding, priorities and fairness as separate
arms.

### Preemption: Recompute or Swap <a id="overload-preempt" name="overload-preempt"></a>

Shedding refuses work that has not started; **preemption** pauses work that has
started. When a running request cannot get a block from the paged allocator, or
a higher-priority request arrives at the slot limit, the scheduler pauses a
running request rather than failing. Pausing removes its table entries and
releases its blocks (recompute) or moves them out of the pool (swap); resuming
must restore the same logical positions and values. Three victim policies are
parameterized: **most recent** (least invested), **lowest priority**, or
**largest cache** (most blocks freed). Preemption count reports how often it
fires.

**Recompute** frees blocks and requeues the request with its generated tokens
appended to its prompt. A request with prompt $n\_0$ and $g$ generated tokens
has $n\_0 + g$ cached tokens; on resume it must prefill all $n\_0 + g$ before
generating token $g + 1$. Output text continues from the same place, and the
cost is that prefill, about $n \cdot 2 N / P\_\text{eff}$ seconds. Sampling
must be tied to `(request, position)` with a per-request generator, or resumed
requests draw different tokens.

**Swap** moves blocks to pinned host memory and back. For $n$ cached tokens
holding $n k\_{\text{KV}}$ bytes, the round trip costs
$2 n k\_{\text{KV}} / \beta\_\text{link}$ plus fixed per-transfer latency for
copies and stream synchronizations. `d2l.swap_blocks(paged_kv, seq_id,
direction)` allocates a pinned host buffer, copies blocks out in logical order,
frees GPU blocks and keeps the host-side table; `'in'` allocates the same number
of GPU blocks, copies each to the same logical index and installs the table
through `adopt_prefix` (internally using `truncate` and `adopt_prefix`). Copies
run on a separate stream to overlap the batch; the join is the fixed latency.
A deterministic-mode test checks resumed logits equal an uninterrupted run at
every position. The break-even in
[Recompute against Swap: The Break-Even](#overload-derivation) says swap wins
above $k\_{\text{KV}} P\_\text{eff}/N$; for Qwen3-0.6B that sits near PCIe host
bandwidth, so the two tie within measurement spread.

Metrics include preemption count, swapped-block bytes, recomputation time and
resumed outputs against the uninterrupted arm. Frequent preemption that holds
the cache below its limit is doing its job; pausing and swapping back within a
few steps pays two transfers for nothing. `ContinuousScheduler` gains
`preempt` values `'recompute'` and `'swap'` and the victim choice.

### Priorities and Deadlines <a id="overload-priority" name="overload-priority"></a>

An overloaded server often has an **interactive** class with tight objectives
and a **batch** class willing to wait. Under first come first served, batch
requests occupy slots and cache for long outputs and interactive requests wait
past their limits. The priority tool is deadline order: an interactive
request's deadline is arrival plus its TTFT limit, while a batch request has a
late or no deadline. **Earliest-deadline-first** (EDF) serves the runnable
request with the earliest deadline and preempts a batch request when needed.
EDF is optimal for one preemptive resource with deadlines; it is the notebook's
priority arm.

Continuous interactive arrivals with tight deadlines can starve batch requests
under EDF. **Aging** bounds starvation: a waiting request's effective priority
improves with wait, or its effective deadline is pulled earlier by an aging
term, so after a bounded wait it runs. The knob trades batch maximum wait
against interactive tail TTFT: too little aging starves the batch class, too
much hurts interactive tail as aged batch requests preempt it.

The standard exchange proof says what EDF assumes: with one resource and
preemption, if a feasible schedule has an inversion — a later-deadline request
$A$ running while an earlier-deadline $B$ waits — moving $B$ into $A$'s slot
and $A$ where $B$ would run leaves $B$ no later and $A$ finishing where $B$ did,
before $A$'s later deadline. Repeating removes all inversions, so EDF is
feasible whenever any preemptive schedule is. An engine breaks the assumptions:
several requests run per step, the token budget bounds work per step, and
preemption costs recompute or swap, so the theorem is a guide, not a guarantee.
Aging can be written as
$D^{\text{eff}} = \text{arrival} + \text{slo} - a \cdot \text{wait}$ with
weight $a \ge 0$; the exercise sweeps $a$ against batch maximum wait and
interactive tail.

Frequent preemption can make a batch request's progress collapse even under
aging if interactive arrivals are frequent; preemption count and per-class tail
latencies are read together, and the sampling tie to `(request, position)` keeps
resumed outputs equal while timing changes.

### Fairness across Tenants <a id="overload-fair" name="overload-fair"></a>

Under first come first served, two tenants offering rates $\lambda\_1$ and
$\lambda\_2$ to capacity $\mu$ each get a share proportional to offered demand,
$\lambda\_i/(\lambda\_1 + \lambda\_2)$ of $\mu$: a bursty tenant fills the queue
and a steady tenant gets only the residual. A **weighted fair queue over
tokens** replaces that with shares bounded by tenant weights.

The book's fair queue is the **virtual token counter** (VTC). Each tenant $j$
has counter $V\_j$; the scheduler serves the waiting tenant with smallest
counter and charges served tokens — prompt and output tokens at the notebook's
stated rates, output weighted more because a decode token costs reading the
weights and cache while a prompt token's prefill is compute-bound and shared in
a chunk. The charge normalizes service by entitlement, guaranteeing up to
$w\_j / \sum\_k w\_k \cdot \mu$ requests per second capped by demand, with
unused capacity flowing to others.

With weight $w\_j$, a request consuming $c = w\_{\text{in}} p + w\_{\text{out}} o$
charged units advances $V\_j$ by $c / w\_j$; the scheduler serves the smallest
$V\_j$ (comparing after adding the charge, as virtual finish times). Equal
weights advance equally per token, so less-served tenants go next; weight 3
advances three times slower and receives three times the tokens; weights
$w\_{\text{in}} \lt w\_{\text{out}}$ reflect token costs.

With capacity 6 requests per second and tenants offering 10 and 1: first come
first served gives $6 \times 10/11 = 5.45$ and $0.55$, so the steady tenant
loses 45% despite being well inside capacity. An equal-weight fair queue gives
each up to 3; the steady tenant is served in full and the unused 2 returns to
the heavy tenant, which serves 5. Weights 3:1 give caps 4.5 and 1.5; the steady
tenant still gets 1 and the heavy tenant 5. The fair queue isolates a tenant
inside its share from another's demand; its cost is possible under-utilization
when the smallest-counter tenant's next request does not fit the budget or has
not arrived, so the fairness claim is measured beside the goodput curve.

### Overload across Replicas <a id="overload-migration" name="overload-migration"></a>

At cluster scale, **migration** is preemption across replicas (Llumnix): pause
a running request on an overloaded replica, move its cache to a less loaded
replica and resume there. The transfer cost is the same
$2 n k\_{\text{KV}} / \beta\_\text{link}$ with the inter-replica link, and
resume preserves table positions. The cluster scheduler chooses by request
priority and replica loads; the transfer, prefix-aware routing and
disaggregated pools are
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores) and
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation).

### What the Notebook Measures <a id="overload-notebook" name="overload-notebook"></a>

The notebook asks which admission, preemption and fairness policy keeps goodput
under overload and gives each tenant its share. The model is Qwen3-0.6B on
`PagedKV` with the chunked scheduler; the trace is the clipped Azure
conversation trace split into a bursty tenant (code trace's arrival pattern)
and a steady tenant, at 0.8 to 1.6 times saturation, five simulator seeds and
three live loads. Policies are first come first served, shedding at the
objective, EDF with two classes and batch preemption, and the virtual token
counter, each with recompute or swap. The opening cell is first come first
served at 1.3 times saturation: unbounded queue, tail growing with run length,
goodput zero, throughput maximal.

`ContinuousScheduler` gains `'edf'` and `'vtc'` policies, `preempt` and victim
choice; `d2l.shed_at_slo` is the head-of-queue test and
`d2l.VirtualTokenCounter` holds counters and weights. The swap cell measures
`d2l.swap_blocks` round-trip time for prefix lengths 64 to 4,096 against
recompute time, with the break-even using fitted `P_eff` and the hardware
chapter's measured host and A100 rows printed beside it. Metrics are goodput,
shed fraction, preemption count, per-tenant served-token share, per-class tail
TTFT and maximum wait.

Surviving claims are five: without shedding goodput falls to zero past the knee
while throughput stays high, and with shedding it stays near capacity; EDF keeps
the interactive class within objective at the batch class's expense, and aging
bounds batch maximum wait; the fair queue holds the steady tenant near its
weight while first come first served gives the bursty tenant most of capacity;
recompute and swap tie for Qwen3-0.6B within measurement spread, as the
break-even predicts; and goodput is reported only beside shed fraction and
maximum wait.

### Recompute against Swap: The Break-Even <a id="overload-derivation" name="overload-derivation"></a>

Pausing a request with $n$ cached tokens costs, by swap, the out-and-back
transfer at host link bandwidth $\beta\_\text{link}$:

$$T\_\text{swap} = \frac{2 n k\_{\text{KV}}}{\beta\_\text{link}},$$

and by recompute, prefilling $n$ tokens at fitted rate $P\_\text{eff}$:

$$T\_\text{recompute} = \frac{2 N n}{P\_\text{eff}}.$$

Swap wins when $T\_\text{swap} \lt T\_\text{recompute}$, i.e.

$$\frac{2 n k\_{\text{KV}}}{\beta\_\text{link}} \lt \frac{2 N n}{P\_\text{eff}}
\quad\Longleftrightarrow\quad
\beta\_\text{link} \gt \frac{k\_{\text{KV}} P\_\text{eff}}{N}.$$

The request's $n$ cancels: the break-even
$\beta^\ast = k\_{\text{KV}} P\_\text{eff} / N$ depends on model cache bytes per
token, parameter count and fitted arithmetic rate, not on how far the request
got. Large cache per parameter favors recompute; many parameters per cache byte
favor swap.

Fixed per-transfer latency $\alpha$ shifts short prefixes: swap's cost is
$\alpha + 2 n k\_{\text{KV}}/\beta\_\text{link}$ and recompute's
$\alpha' + 2 N n / P\_\text{eff}$; the lines cross at
$n^\ast = (\alpha' - \alpha)/(2 k\_{\text{KV}}/\beta\_\text{link} - 2 N/P\_\text{eff})$, and small-<span></span>$n$ measurements sit above the bandwidth
asymptote by $\alpha$. The build box's fixed join is tens of microseconds, so
above a few hundred tokens the bandwidth line dominates; the swap cell fits
$\alpha$ and $\beta\_\text{link}$ from the length sweep's ends rather than
assuming nominal bandwidth.

For Qwen3-0.6B, $k\_{\text{KV}} = 112$ KiB, $N \approx 0.44 \times 10^9$ body
parameters and $P\_\text{eff} \approx 80$ TFLOP/s:

$$\beta^\ast = \frac{114{,}688 \times 80 \times 10^{12}}{0.44 \times 10^9}
= 20.9 \times 10^9\ \text{bytes/s} \approx 21\ \text{GB/s}.$$

A PCIe host link delivers about that, so recompute and swap tie for the
smallest model. For Qwen3-30B-A3B the formula gives near 6 GB/s, so swap wins;
for Qwen3-8B about 1.4 GB/s, so swap wins clearly. Larger models, with more
arithmetic per cache byte, prefer moving the cache; small models prefer
recomputing.

### The Fair Queue's Shares <a id="overload-shares" name="overload-shares"></a>

The fair queue implements weighted max-min fairness: tenant $j$ gets
$w\_j/\sum\_k w\_k \cdot \mu$ capped by its demand, and unused capacity is
redistributed in weighted proportion until capacity is exhausted or all demands
met. The virtual token counter implements it online: each counter is cumulative
charged tokens (normalized by weight) minus entitlement; serving the smallest
equalizes counters at weighted-fair shares. The token charge is not a request
count because costs differ; the notebook states prompt and output weights.

With capacity 6 and demands 10 and 1: first come first served gives 5.45 and
0.55; the steady tenant is 45% unserved. Equal-weight fair queue gives each
weighted share 3; tenant 2 is served in full (1) and the unused 2 goes to
tenant 1, which serves 5. Weights 3:1 give caps 4.5 and 1.5; tenant 2 still
gets 1 and tenant 1 gets 5. The realized shares are $(5, 1)$ in both because
tenant 2's demand stayed at 1, but if its demand rose to 2 the 3:1 weights give
it 1.5 and tenant 1 4.5, while equal weights give 3 and 3. The weighted share
matters as the lighter tenant's demand grows.

### Reading the Opening Cell <a id="overload-opening" name="overload-opening"></a>

First come first served at 1.3 times saturation: with capacity $\mu = 10$
requests per second and offered load 13, the excess 3 per second joins the
queue; after 30 seconds the backlog is 90, Little's law gives mean wait
$90/10 = 9$ seconds, the tail is longer, and throughput stays at 10. With a
sub-second TTFT limit, every request past the first second misses: goodput is
zero and the tail grows with run length. Adding shedding at the same load
caps the queue at about $\mu \times \text{slo\\_ttft}$ (10 requests for a
one-second limit); the queue stops growing, goodput is about 10 requests per
second, and the shed fraction is about $3/13 = 23\\%$. Same GPU, trace and load:
a policy changes goodput from zero to capacity at a stated shed fraction.

### Worked Cases: A 40-Request Queue and Swap against Recompute <a id="overload-worked" name="overload-worked"></a>

**A 40-request queue past its objective.** With `slo_ttft = 1` s and 40 waiting
requests that each already waited 1.5 s, all 40 are past the limit before
prefill starts; serving any is doomed. Shedding removes all 40, counted as shed
and failed; the next arrival finds an empty queue and meets its limit. Without
shedding, if serving a waiting request to first token takes about 50 ms, the
new arrival waits behind 40 for about 2 s and misses its own 1 s limit: the
backlog propagates failure. Shed fraction here is 40 of 41; goodput counts the
new arrival good, against zero good under first come first served.

**Swap against recompute for Qwen3-8B.** Qwen3-8B has 36 layers, eight KV heads
of width 128, BF16: $k\_{\text{KV}} = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456$ bytes (144 KiB) per token; with $N \approx 8.2 \times 10^9$ and
$P\_\text{eff} \approx 80$ TFLOP/s,
$\beta^\ast = 147{,}456 \times 80 \times 10^{12}/(8.2 \times 10^9) \approx 1.44$ GB/s. A PCIe host link at tens of GB/s is an order of magnitude above
the break-even, so swap wins.

**The break-evens of the three models.** Qwen3-0.6B about 21 GB/s (tie with
PCIe host link), Qwen3-30B-A3B near 6 GB/s (swap wins), Qwen3-8B about 1.4
GB/s (swap wins clearly). The ordering is $k\_{\text{KV}} P\_\text{eff}/N$; a
server with several model families should set each model's mechanism from the
formula and print the break-even beside its link.

**One long request's round trip.** For Qwen3-0.6B, a 4,096-token request holds
$4{,}096 \times 114{,}688 = 469.8$ MB. At 25 GB/s the swap round trip is
$2 \times 469.8\\,\text{MB}/25\\,\text{GB/s} \approx 37.6$ ms; recompute at 80
TFLOP/s is $2 \times 0.44 \times 10^9 \times 4{,}096/80 \times 10^{12} \approx 45.1$ ms — within 20%, the tie. At 64 tokens the fixed latency dominates and
the measured round trip sits above the bandwidth prediction.

### The Evaluation Protocol and Artifacts <a id="overload-protocol" name="overload-protocol"></a>

Host, GPU, driver, versions, Qwen3-0.6B, `PagedKV` at $B = 16$, the chunked
scheduler, the two-tenant trace (bursty code-trace arrivals and steady
conversation arrivals), loads 0.8 to 1.6 times saturation, five simulator seeds
and three live loads are recorded. Policy arms — first come first served,
shedding, EDF with two classes and batch preemption, virtual token counter —
share scheduler and trace; shedding's `slo_ttft` and class objectives are the
scaled objectives of 30.1. Preempted-then-resumed logits are compared with an
uninterrupted run under `d2l.det_mode`, bitwise or naming the first differing
operation; tied sampling must give equal token ids. The swap cell uses pinned
host memory and the committed A100 host-bandwidth row, both printed beside the
break-even; fixed latency and bandwidth are fitted from the sweep ends. Live
points outside a 15%-widened simulator band are flagged. Artifacts are the 30.5
rows of `lm-serving-curves-t1` and the swap timings with fitted constants.

### Related Methods and Contrasts <a id="overload-relations" name="overload-relations"></a>

The policies adapt classical scheduling and fair queueing: the virtual token
counter fairness paper, **Llumnix** migration across replicas,
**Sarathi-Serve** scheduling under TTFT objectives (this section adds shedding,
preemption and fairness), **PagedAttention** preemption by recompute or swap,
Harchol-Balter's priority-queue background, and the vLLM V1 scheduler and
Inside vLLM as production loops. Queueing from 30.1 is what shedding and
priority answer; blocks and `truncate`/`adopt_prefix` are 30.3's; the link and
tiers are the hardware chapter's; the store, router and disaggregated pools are
30.6 and 30.8; batch invariance is 29.3's; Smola's notes frame
copy-against-recompute.

### Limits of the Evidence <a id="overload-limits" name="overload-limits"></a>

One model, one host, two tenants and a small policy set. Qwen3-0.6B's swap and
recompute tie at host-link bandwidth, so the separation for larger models
rests on the derivation and worked cases rather than a large-model run. Host
memory and the A100 link row are the two link numbers; another machine moves
the tie and fixed latency. Two tenants with two classes are the simplest case;
more tenants, per-request deadlines and heterogeneous objectives are not swept.
The fair queue's goodput cost is measured on one trace; the
isolation-versus-efficiency trade at more tenants is open. Migration and its
cluster scheduling are named, not built; shedding responses and backpressure
are policy-level, not measured as HTTP behavior. Three live loads and five
simulator seeds carry the bands; aging and weight sweeps are exercises.

### Open Questions <a id="overload-open" name="overload-open"></a>

Fairness with many tenants and calibrated prompt/output token weights (and
measuring fairness over tokens, requests or good requests); predicting wait to
shed before the objective is missed and order by predicted slack; policies
choosing which request to pause by remaining tokens, class, cache size and
mechanism cost; choosing among swap, offload and lower tiers for paused
requests; and a cluster scheduler for migration that avoids thrashing.

### A Checklist for Overload <a id="overload-checklist" name="overload-checklist"></a>

1. **Count goodput, not throughput**: report goodput, shed fraction and
   maximum wait beside every policy row.
2. **Shed at the head by elapsed time against the objective**, count shed and
   failed, and state that shedding is the server's scheduling feature.
3. **Keep preemption's state contract**: recompute or swap must restore the
   same logical positions and values; test resumed logits under `det_mode`.
4. **Tie sampling to `(request, position)`** so preemption changes timing, not
   outputs.
5. **Choose victim and mechanism explicitly**: most recent, lowest priority or
   largest cache; recompute or swap by
   $\beta^\ast = k\_{\text{KV}} P\_\text{eff}/N$ against measured link
   bandwidth; print the link rows and fit the fixed latency.
6. **Give each class a deadline and age the batch class**; measure the aging
   parameter against batch maximum wait and interactive tail TTFT.
7. **Implement the fair queue over tokens with stated weights**: virtual token
   counter per tenant, smallest counter served; report per-tenant share beside
   maximum wait and goodput.
8. **Report the share as weighted max-min**: capped by demand, unused capacity
   redistributed; check the two-tenant examples.
9. **Keep swap and recompute costs measured, not assumed**: round-trip time
   from 64 to 4,096 tokens against recompute; separate latency- and
   bandwidth-dominated regimes.
10. **Flag live points outside a 15%-widened band**, report seeds and loads,
    and keep preemption count and swap bytes with the goodput row.

### What the Section Establishes <a id="overload-closing" name="overload-closing"></a>

Past saturation throughput is capacity while goodput is zero because wait grows
with run length; the scheduler decides who is served, paused and refused. A
request past its TTFT objective cannot be good, so shedding at the head keeps
goodput near capacity. Preemption pauses a running request when a block or slot
is needed: recompute costs $2 N n/P\_\text{eff}$, swap costs
$2 n k\_{\text{KV}}/\beta\_\text{link}$, and swap wins above
$\beta^\ast = k\_{\text{KV}} P\_\text{eff}/N$ — 21 GB/s for Qwen3-0.6B (tie),
near 6 GB/s for Qwen3-30B-A3B and 1.4 GB/s for Qwen3-8B. Two classes under EDF
with batch preemption keep the interactive class inside its objective, while
aging bounds batch maximum wait. The virtual token counter isolates a tenant
inside its weighted share where first come first served gives a bursty tenant
most capacity (5.45 against 0.55 at capacity 6, against 5 against 1 under the
fair queue). Migration is the cluster-level form; paused cache beyond the host
is 30.6's problem.

### Notation for This Section <a id="overload-notation" name="overload-notation"></a>

| symbol | meaning |
|---|---|
| `slo_ttft`, `slo_tpot` | the pair of objective limits on time to first token and time per output token |
| goodput | requests per second meeting both limits |
| shed fraction | fraction of requests refused at the head of the queue past their objective |
| $n$ | cached tokens of a paused request |
| $k\_{\text{KV}}$ | cache bytes per token (112 KiB for Qwen3-0.6B) |
| $N$, $P\_\text{eff}$ | active parameters; fitted prefill arithmetic rate (80 TFLOP/s for Qwen3-0.6B) |
| $\beta\_\text{link}$, $\beta^\ast$ | host-link bandwidth; break-even $k\_{\text{KV}} P\_\text{eff}/N$ |
| $T\_{\text{swap}}$, $T\_{\text{recompute}}$ | $2 n k\_{\text{KV}} / \beta\_\text{link}$; $2 N n / P\_\text{eff}$ |
| $\lambda\_j$, $w\_j$, $V\_j$ | tenant demand; weight; virtual token counter |
| $\mu$ | server capacity in requests per second |

### Reading the Section's Claims <a id="overload-reading" name="overload-reading"></a>

**Identities and derivations** — the shedding rule, preemption costs and
break-even $\beta^\ast$ with values 21, 6 and 1.4 GB/s, weighted max-min
shares and the aging bound — are checked in worked cases.
**Implementation checks** — resumed logits under `det_mode`, sampling tied to
`(request, position)`, swap logical-position invariant, preemption and shed
counters — fail loudly. **Model claims** — goodput to zero past the knee
without shedding and near capacity with it; EDF keeping interactive objective at
batch expense with aging bounding batch wait; fair queue holding steady share
near its weight; recompute and swap tying for Qwen3-0.6B — are measured on the
clipped Azure trace. **Literature directions** — the fairness paper, Llumnix,
Sarathi-Serve, PagedAttention preemption — are stated with the measurement.

### Summary <a id="summary-5" name="summary-5"></a>

- Past saturation throughput is capacity while goodput falls to zero as wait
  grows with run length; policy, not hardware, sets goodput and fairness.
- A request whose elapsed wait exceeds `slo_ttft` cannot be good; shedding it
  at the head frees capacity for requests that can still meet objectives.
  Shedding is a scheduling feature, not a client timeout; backpressure is its
  admission-boundary form.
- Preemption pauses a running request when a block or slot is needed: recompute
  costs $2 N n/P\_\text{eff}$, swap costs $2 n k\_{\text{KV}}/\beta\_{\text{link}}$;
  swap wins when $\beta\_\text{link} \gt k\_{\text{KV}} P\_\text{eff}/N$ — 21
  GB/s for Qwen3-0.6B (tie), near 6 GB/s for Qwen3-30B-A3B, 1.4 GB/s for
  Qwen3-8B.
- Two classes under EDF with batch preemption keep the interactive class
  inside objective; aging bounds batch maximum wait; tied sampling keeps
  resumed outputs equal.
- The virtual token counter isolates tenants inside weighted shares, charging
  prompt and output tokens at stated rates: at capacity 6 with demands 10 and
  1, first come first served gives 5.45 and 0.55, the fair queue 5 and 1;
  weights 3:1 keep realized shares 5 and 1 while the guarantee changes as the
  steady demand grows.
- Migration (Llumnix) is cluster-level preemption with the same transfer cost;
  stores, routers and disaggregated pools are 30.6 and 30.8.
- The notebook compares the four policies and two mechanisms on Qwen3-0.6B
  over 0.8 to 1.6 times saturation, five simulator seeds and three live loads,
  with a swap cell over prefix lengths 64 to 4,096.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(check) A 40-request queue.** With `slo_ttft = 1` s and 40 requests
   waiting 1.5 s each, say what shedding removes, what the next arrival sees,
   and compare goodput with and without shedding.
1. **(derive) The break-even for Qwen3-8B.** Derive
   $\beta^\ast = k\_{\text{KV}} P\_\text{eff}/N$ and evaluate it for Qwen3-8B
   (36 layers, eight 128-wide KV heads, BF16, $N \approx 8.2 \times 10^9$,
   $P\_\text{eff} \approx 80$ TFLOP/s); say whether a PCIe host link wins.
1. **(derive) The fair queue's shares.** Derive shares for weights 1:1 and
   3:1 with demands 10 and 1 at capacity 6; compare with first come first
   served.
1. **(measure) The aging parameter.** Measure it against batch maximum wait
   and interactive tail TTFT at fixed overload; find where both are bounded.
1. **(measure) The swap cell's two regimes.** Measure small-<span></span>$n$ (latency) and
   large-<span></span>$n$ (bandwidth) prefixes, fit both constants and locate the crossing.
1. **(open) Migrate a running request.** Migrate between two replicas with
   30.6's transfer and report goodput gain under a bursty tenant.
1. **(check) Preemption's output contract.** Explain why recompute changes
   timing and not outputs only with sampling tied to `(request, position)`,
   and what test under `det_mode` checks it.
1. **(check) One long request's round trip.** For Qwen3-0.6B at 25 GB/s,
   compute swap and recompute times for 4,096 tokens and say which wins and by
   how much.

## KV-Cache Offload, Stores and Prefix-Aware Routing <a id="sec_lm_kv_stores" name="sec_lm_kv_stores"></a>

The reader has the prefix cache, whose hit rate falls as the GPU pool fills,
and swap, which moves blocks to host memory and back. The opening cell prints,
for the Mooncake agent excerpt, the hit rate with a 2 GiB GPU pool, with 8 GiB,
and with 2 GiB backed by 8 GiB of host memory, beside the reload and recompute
time of a 1,024-token prefix. When does reloading beat recomputing, and how far
can a cache be from the GPU? The answer is a tier ladder whose comparison is
reload against recompute at each rung, with a transfer that can hide behind
prefill when the link is fast enough. What happens when four replicas each hold
part of the cache is the routing and global-store half, where the cache stops
being one GPU's table and becomes a store across replicas.

### Tiers of a Cache <a id="kvstore-tiers" name="kvstore-tiers"></a>

A cache block can live in any tier of the hardware chapter's
[Memory and Storage Tiers](06_hardware.md#subsec_lm_hw_tier_ladder), each with
different bandwidth, latency and capacity. **GPU HBM** is the pool paging
manages: fastest, smallest, read directly by decode. **Pinned host memory** is
CPU RAM locked for copy engines and NIC DMA; bandwidth is the host link's (tens
of GB/s on PCIe, more on tightly coupled nodes), capacity hundreds of GB.
**Local NVMe** is the machine's SSD: a few GB/s, ~0.1 ms latency, terabytes.
A **remote store over the network** is another machine's memory or disk reached
through the NIC: 10–800 Gb/s (1.25–100 GB/s) and 0.1–several ms latency, with
capacity set by the store.

| tier | bytes per token | bandwidth | latency | capacity |
|---|---|---|---|---|
| GPU HBM | $k\_{\text{KV}}$ (112 KiB for Qwen3-0.6B) | ~1 TB/s | microseconds | tens of GB |
| pinned host memory | $k\_{\text{KV}}$ | host link, tens of GB/s | tens of µs | hundreds of GB |
| local NVMe | $k\_{\text{KV}}$ | a few GB/s | ~0.1 ms | TB |
| remote store (network) | $k\_{\text{KV}}$ | 10–800 Gb/s (1.25–100 GB/s) | 0.1–several ms | store's |

The deciding question is **reload against recompute**: moving a prefix's cache
from a tier costs its bytes over the link plus fixed latency, while recomputing
costs its tokens' prefill arithmetic. If reload is cheaper the tier is a cache;
otherwise the prefix is cheaper to forget. The comparison is with recompute,
never with HBM bandwidth, since every reload link is slower than the GPU pool's
1 TB/s and comparing with it would reject every offload. **Overlap** adds that a
long reload can be pipelined layer by layer behind prefill: layer $l$'s cache
moves while layer $l+1$'s prefill computes. The transfer is hidden when the
per-layer transfer time is below per-layer prefill time — the same bandwidth
threshold as the reload comparison.

For a 1,024-token prefix of Qwen3-0.6B ($1024 \times 114{,}688 = 117.4$ MB):
at 25 GB/s pinned host link the reload is 4.7 ms plus $\alpha$; from 5 GB/s
NVMe 23.5 ms; over 10 Gb/s (1.25 GB/s) 94 ms; over 25 Gb/s (3.125 GB/s) 37.6
ms; over 100 Gb/s (12.5 GB/s) 9.4 ms. Recompute at $P\_\text{eff} = 80$
TFLOP/s is 11.3 ms. So a PCIe host tier wins, 10 and 25 Gb/s networks lose for
the small model, and 100 Gb/s is just below recompute — why $\beta^\ast$ is
computed per model and tier.

### A Two-Tier Prefix Cache <a id="kvstore-twotier" name="kvstore-twotier"></a>

A **two-tier prefix cache** keeps the GPU pool and a pinned host tier under one
radix tree: the same page-aligned nodes, match/lock/insert/evict rules and
reference counts, with each node's blocks marked by tier. A **GPU hit** matches
blocks in HBM and reads them directly. A **host hit** matches demoted blocks
and promotes them — allocates GPU blocks, copies over the host link, installs
the table through `adopt_prefix` at the same logical positions — then reads
them as a GPU hit. **Demotion** happens when the GPU pool is full and eviction
chooses a leaf with host room: copy it to host and free the GPU block, so the
node survives at a lower tier. **Eviction** from the last tier frees it for
good. `d2l.TieredKV` builds on `d2l.PagedKV` and `d2l.RadixCache`; bytes per
token are unchanged in every tier.

**Promotion on hit** is the default, so the next matching request is a GPU
hit. **Promotion on second hit** promotes only on a node's second hit, trading
first-reuse hit rate for less GPU churn and host traffic. **Demotion on
eviction** is the mirror; the host tier evicts least-recently-used unlocked
leaves. The host tier is a second pool size, so effective capacity is bounded
by the sum.

The two-tier hit rate follows from Che's approximation at two capacities. Let
$H(C)$ be the Che hit probability at capacity $C$. With GPU capacity
$C\_{\text{gpu}}$ and host capacity $C\_{\text{host}}$, the GPU hit probability
is $H(C\_{\text{gpu}})$, and

$$h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}}),$$

with miss probability $1 - H(C\_{\text{gpu}} + C\_{\text{host}})$. The expected
TTFT is a mixture: a GPU hit pays suffix prefill; a host hit pays
$\alpha + n k\_{\text{KV}}/\beta\_{\text{link}}$ plus suffix prefill; a miss
pays full prefill. `d2l.two_tier_hit_rate` computes the probabilities, and the
notebook overlays the prediction on the capacity sweep. Promotion changes which
tier a later request sees, so the measured curve is compared rather than
equated; exact equality remains the oracle at unbounded capacity.

A promoted block must be adopted at the same logical positions with the same
values; a promoted request's logits are checked against an uninterrupted run
under `det_mode`. Pinned memory is required: a pageable buffer is slower and
can block the copy engine while the OS faults pages, so it is shown once as the
slow timing row and never used in a hit-rate arm. Ownership extends allocator
I1–I5 with a tier check: every node's location exists and is referenced, GPU
blocks and host slots in use equal node locations plus running references, and
freeing everything returns every block and slot. Host traffic (bytes up on
promotion, down on demotion) is counted beside hit rate.

### Reload against Recompute <a id="kvstore-reload" name="kvstore-reload"></a>

Reloading $n$ tokens from a tier costs transfer time plus fixed latency:

$$T\_{\text{reload}} = \alpha + \frac{n k\_{\text{KV}}}{\beta\_{\text{link}}}.$$

Recomputing costs prefill arithmetic at the fitted rate:

$$T\_{\text{recompute}} = \frac{2 N n}{P\_{\text{eff}}}.$$

Dropping the fixed latency to first order, reload wins when

$$\frac{n k\_{\text{KV}}}{\beta\_{\text{link}}} \lt \frac{2 N n}{P\_{\text{eff}}}
\quad\Longleftrightarrow\quad
\beta\_{\text{link}} \gt \beta^\ast = \frac{k\_{\text{KV}} P\_{\text{eff}}}{2 N}.$$

The factor 2 in the denominator is half of the swap break-even, because swap
moves the cache out and back while reload moves it once. For Qwen3-0.6B,
$\beta^\ast \approx 10$ GB/s: a PCIe host link (25–50 GB/s) wins, a 10 Gb/s
network (1.25 GB/s) loses. For Qwen3-30B-A3B it is near 3 GB/s, so 25 Gb/s
(3.125 GB/s) is at the threshold and 100 Gb/s wins clearly. Models with many
parameters per cache byte recompute cheaply and prefer the link; models with
large caches per parameter prefer moving bytes.

Fixed latency $\alpha$ matters at small $n$ and produces a **crossing in $n$**.
The cost lines

$$T\_{\text{reload}}(n) = \alpha + \frac{n k\_{\text{KV}}}{\beta\_{\text{link}}},
\qquad
T\_{\text{recompute}}(n) = \alpha' + \frac{2 N n}{P\_{\text{eff}}},$$

cross at $n^\ast = (\alpha' - \alpha)/(k\_{\text{KV}}/\beta\_{\text{link}} - 2N/P\_{\text{eff}})$ when the link beats the threshold; below $n^\ast$, fixed
latency makes recompute cheaper. The calibration cell measures reload from
pinned host memory and from NVMe (page cache dropped) for 64 to 4,096 tokens
against recompute, and the measured crossing is the visible form of $\alpha$.

With $L$ layers, each layer's slice is $n k\_{\text{KV}}/L$ bytes and its
prefill about $2Nn/(LP\_{\text{eff}})$; layer $l$'s transfer hides behind layer
$l+1$'s prefill when the per-layer transfer is no longer than the per-layer
prefill, which cancels $L$ and $n$ and gives the same threshold
$\beta\_{\text{link}} \ge k\_{\text{KV}} P\_{\text{eff}}/(2N)$. With a slower
link the exposed time is about
$\tau\_x + \max(0, T\_x - T\_{\text{pre}})$ with $\tau\_x = T\_x/L$: the first
layer is exposed, the rest overlaps until prefill finishes, and the excess
follows. `d2l.kv_transfer_time` with `layers=L`, `pipelined=True` computes
this, and disaggregation reuses it for its pool-to-pool hand-off.

### Compressing the Cache for Transfer <a id="kvstore-compress" name="kvstore-compress"></a>

**CacheGen** compresses the cache before transfer: it **delta-codes** keys and
values along the token dimension in a layer, quantizes the deltas at a chosen
bit rate, and streams layers so the receiver can start prefill while later
layers arrive. The **quality-aware bit rate** trades transfer size (effective
bandwidth multiplied by compression ratio) against attention accuracy, chosen
per model or layer; quality must be measured on the model's tasks, not inferred
from reconstruction error, because errors compound through attention. It
answers a link below the reload threshold: a link at half the threshold can win
if the cache compresses by two. It is not implemented in the book; the exercise
previews a small delta code.

**CacheBlend** keeps exact storage but changes what is reused: it retrieves
**non-prefix** chunks (e.g. a RAG passage in the middle of a prompt) and
**partially recomputes** a fraction of tokens or layers around spliced chunks
to restore cross-attention. It is approximate reuse with an accuracy
measurement, giving up the exact prefix key and absolute-position conditions of
[When Two Requests May Share](14_serving-01-workloads-and-service-objectives.md#prefix-when).
Its knobs are the token and layer recompute fractions, measured on the RAG
task. Neither changes the reload-versus-recompute structure: CacheGen scales
$\beta\_{\text{link}}$; CacheBlend changes what counts as a hit and adds a
smaller recompute.

### Replicas and Prefix-Aware Routing <a id="kvstore-routing" name="kvstore-routing"></a>

A fleet of $R$ replicas, each with its own pool and radix tree, raises the
routing question. **Round-robin** or random routing sends each request without
regard to prefix, so each replica sees a **thinned** stream with each prefix's
rate $\lambda\_i$ reduced to $\lambda\_i/R$. Under Che's approximation, a
replica of capacity $C/R$ has a lower hit rate than a single cache of capacity
$C$: the characteristic-time equation
$\sum\_i (1 - e^{-\lambda\_i T/R}) = C/R$ has a smaller solution, and
$1 - e^{-\lambda\_i T/R}$ falls with it. This is the **thinning** cost of
splitting the cache even at equal total bytes.

**Prefix-aware routing** restores most of the single-cache hit rate:
**prefix-hash** routing hashes the first page (or system prompt's pages) to a
replica so the same prefix always lands there; a **global index** router looks
up which replica holds matching block hashes and chooses the longest match. The
price is load imbalance: a popular prefix concentrates on one replica. A
**load cap** routes to the least-loaded replica if the preferred replica's load
exceeds a cap, trading hits for balance.

Production routers mix locality and load: SGLang's `sgl-router` cache-aware
policy prefers the engine with the longest cached prefix with a load threshold
fallback; NVIDIA Dynamo's KV-aware router scores cache-aware prefill cost
against decode load; **Preble** is the research form matching requests by
cached prefixes and expected queueing. The notebook's
`d2l.ReplicaRouter` implements `round_robin`, `least_loaded`, `prefix_hash` and
`cache_aware`, and `d2l.ReplicaSim` runs them over committed hash lists with
each replica a `RadixCache` driven by the step model; metrics are hit rate and
load imbalance (busiest replica's load over the mean, or spread).

Imbalance is measured as $\max\_r L\_r / \bar L$ or
$(\max\_r L\_r - \min\_r L\_r)/\bar L$; balanced routing is near one, while
prefix-hash grows with a popular prefix's share. A cache-aware score can be
$s\_r = (1 - h\_r) t\_p(n) + \gamma L\_r$, where $h\_r$ is the matched fraction at
replica $r$, $t\_p(n)$ prompt prefill time and $\gamma$ converts load to
seconds. A simpler **load cap** routes to least-loaded when the preferred
replica's load exceeds $\kappa$ times the mean: $\kappa$ near one approaches
least-loaded routing, large $\kappa$ approaches cache-aware, and the sweep of
$\kappa$ against hit rate and tail latency is the exercise. The router's own
hash cost is small, and stale index entries are re-checked against the engine's
tree.

A small live check runs two vLLM instances of Qwen3-0.6B capped at 6 GiB each
on one 16 GiB GPU behind `d2l.ReplicaRouter`, round-robin against cache-aware,
reading hit counters at one load. Two replicas on one GPU cannot show a
bandwidth-limited fleet but show the direction: cache-aware has higher hits on
the same trace.

### A Global Store <a id="kvstore-global" name="kvstore-global"></a>

A **global store** decouples placement from routing: prefix blocks live in a
shared store — **Mooncake Store** or **LMCache** — and any replica can fetch a
prefix over the network. The router can balance load while the store serves
locality at the network reload cost
$\alpha + n k\_{\text{KV}}/\beta\_{\text{network}}$, cheaper than recompute
above $\beta^\ast$ and expensive below. The pooled store is the fifth arm of
the replica cell: its hit rate is the single-cache oracle at total capacity,
with no thinning or imbalance, but hits pay network transfer; the cell
simulates it with the hardware chapter's network rows.

The store keeps the prefix key and position conditions exact; blocks are
adopted at the same logical positions, and consistency is simple because
cached prefix blocks are immutable. Mooncake's cache-centric architecture keeps
a global pool with an index of which blocks exist where, and a transfer engine
moves them; LMCache is an engine-agnostic multi-tier store; SGLang's HiCache
is the two-tier form inside one engine. The price is the network hop: at 25
Gb/s the 1,024-token prefix reload is 37.6 ms against 11.3 ms recompute for
Qwen3-0.6B, so a pooled store for the small model pays only on a faster network
or for longer prefixes where recompute grows with $n$ while fixed latency is
amortized. The pooled arm's hit rate is the single-cache oracle; its TTFT pays
the simulated network rows.

### What the Notebook Measures <a id="kvstore-notebook" name="kvstore-notebook"></a>

The notebook asks how much hit rate a host tier adds at fixed GPU bytes, and
whether a prefix-aware router recovers what splitting the cache loses. The
model is Qwen3-0.6B on `PagedKV`; the store is `d2l.TieredKV`, a pinned host
tier under the radix tree; workloads are Mooncake conversation and
tool-and-agent excerpts with recorded windows, seeds and downscaling. The
opening cell prints hit rate at 2 GiB GPU, 8 GiB, and 2 GiB plus 8 GiB host,
beside reload and recompute times of a 1,024-token prefix. Calibration measures
reload from pinned host memory and NVMe (page cache dropped) for 64 to 4,096
tokens against recompute, with predicted break-even and link rows beside the
measured crossing.

The capacity sweep runs the GPU pool from 0.5 to 8 GiB with and without an
8 GiB host tier, recording hit rate by tier (GPU, host, miss), prefill tokens
saved and tail TTFT at three loads; the two-tier Che prediction is overlaid,
and promotion-on-first against promotion-on-second is an exercise. The replica
cell runs $R$ in $\lbrace 1, 2, 4, 8 \rbrace$ replicas of equal total capacity
over committed hash lists with all four router policies and the pooled-store
arm, plotting hit rate and load imbalance. A live two-replica check runs two
vLLM instances at 6 GiB each on one GPU, round-robin against cache-aware, at
one load.

Surviving claims are three: a host tier raises hit rate at fixed GPU bytes by
about the two-tier prediction and lowers tail TTFT where host hits replace
misses; reloading beats recomputing above the derived bandwidth and the
measured crossing in $n$ reflects link latency; and splitting the cache across
$R$ replicas under random routing lowers hit rate as thinning predicts, while
prefix-aware routing recovers most of it at a measured imbalance and the pooled
store recovers it without imbalance at transfer cost.

### The Two-Tier Hit Rate as a Mixture <a id="kvstore-derivation" name="kvstore-derivation"></a>

Apply Che's approximation at two capacities. For one cache of capacity $C$,
$\sum\_i (1 - e^{-\lambda\_i T}) = C$; writing $A = \lambda T/H\_K$ for a Zipf
set gives $\sum\_{i=1}^K (1 - e^{-A/i}) = C$ for a scalar $A(C)$, and
request-weighted hit probability $H(C) = \sum\_i p\_i(1 - e^{-A(C)/i})$. With
GPU capacity $C\_{\text{gpu}}$ and host capacity $C\_{\text{host}}$,
$h\_{\text{gpu}} = H(C\_{\text{gpu}})$,

$$h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}}),$$

and $h\_{\text{miss}} = 1 - H(C\_{\text{gpu}} + C\_{\text{host}})$. For a hit
of length $\ell$ in a prompt of length $n$, the first-order TTFT is

$$\mathbb{E}[T\_{\text{TTFT}}] = h\_{\text{gpu}}\\, t\_p(n - \ell) +
h\_{\text{host}}\left(\alpha + \frac{\ell k\_{\text{KV}}}{\beta\_{\text{link}}} + t\_p(n - \ell)\right) + h\_{\text{miss}}\\, t\_p(n).$$

The host tier's saving over a miss is
$h\_{\text{host}}(t\_p(n) - \alpha - \ell k\_{\text{KV}}/\beta\_{\text{link}} - t\_p(n - \ell))$, positive exactly when reload is cheaper than recomputing
the matched length. The mixture assumes a single LRU cache of combined
capacity, while promotion and demotion correlate tier contents, so the
prediction is compared by curve, not exact equality. For the Zipf(1) 64-prompt
set with 8 GPU and 32 host slots: $H(8) = 0.404$, $H(40) = 0.861$, so
$h\_{\text{host}} = 0.456$ and $h\_{\text{miss}} = 0.140$.

### The Thinning Argument for R Replicas <a id="kvstore-thinning" name="kvstore-thinning"></a>

Splitting capacity $C$ across $R$ replicas of $C/R$ with uniform random routing
reduces prefix $i$'s rate to $\lambda\_i/R$ per replica. Che's equation at one
replica is

$$\sum\_i \left(1 - e^{-(\lambda\_i/R) T\_R}\right) = \frac{C}{R}.$$

With $\lambda\_i = \lambda/(i H\_K)$ and $A\_R = \lambda T\_R/(R H\_K)$, this is
$\sum\_{i=1}^K (1 - e^{-A\_R/i}) = C/R$: the single-cache equation at capacity
$C/R$, so $A\_R = A(C/R) \lt A(C)$ and hit probability $H(C/R)$ is strictly
below $H(C)$ and decreasing in $R$. For the Zipf(1) 64-prompt set at total
capacity 8: $H(8) = 0.404$; four replicas of capacity 2 give $H(2) = 0.133$;
eight replicas of capacity 1 give $H(1) = 0.069$. Prefix-hash routing recovers
the single-cache rate by sending each prefix's requests to one replica, at the
cost of concentration; prefix-aware and global-index routers add load
awareness; a pooled store removes placement by letting any replica fetch the
prefix over the network.

### Worked Cases: Break-Even for Qwen3-8B, a Zipf Set and a Router <a id="kvstore-worked" name="kvstore-worked"></a>

**A break-even for Qwen3-8B and a 25 Gb/s network.** Qwen3-8B's
$k\_{\text{KV}} = 147{,}456$ bytes (144 KiB), $N \approx 8.2 \times 10^9$,
$P\_\text{eff} \approx 80$ TFLOP/s give
$\beta^\ast = 147{,}456 \times 80 \times 10^{12}/(2 \times 8.2 \times 10^9) \approx 0.72$ GB/s. A 25 Gb/s network (3.125 GB/s) is well above it, so the
network wins: a 1,024-token prefix of 151 MB reloads in about 48 ms plus
$\alpha$, while recomputing takes 210 ms.

**A Zipf(1) set across two tiers.** 64 prompts with Zipf(1) popularity, 8 GPU
slots and 32 host slots: $A(8) = 2.237$, $H(8) = 0.404$; $A(40) = 27.434$,
$H(40) = 0.861$; $h\_{\text{host}} = 0.456$, miss 0.140. A 512-token prompt
shares 496 tokens on a hit; at 25 GB/s the host reload is about 2.3 ms plus
$\alpha$ against 5.5 ms recompute, so the host hit saves about 3 ms over a
miss and expected TTFT improves by $0.456 \times$ that saving. The 32 host
slots roughly double useful cache: capacity ratio 40/8 is five, and Che's
concave curve turns it into a hit probability 2.1 times the GPU tier's.

**Thinning at capacity 8.** For the same 64-prompt Zipf(1) set with total
capacity 8: $R = 1$ gives $H(8) = 0.404$; $R = 2$ gives $H(4) = 0.243$ (loss
0.161); $R = 4$ gives $H(2) = 0.133$ (loss 0.271); $R = 8$ gives $H(1) = 0.069$
(loss 0.335). Prefix-hash restores single-cache rate per subset at the price of
popular-prefix concentration; the cache-aware load cap bounds that; the pooled
store recovers single-cache rate with no imbalance and pays network reload.

**A 1,024-token prefix across the tiers.** For Qwen3-0.6B, the prefix is 117.4
MB and recompute 11.3 ms. Pinned host memory at 25 GB/s reloads in 4.7 ms plus
$\alpha$ and wins about two times; NVMe at 5 GB/s takes 23.5 ms and loses;
10 Gb/s takes 94 ms and loses badly; 25 Gb/s takes 37.6 ms and loses for this
model; 100 Gb/s takes 9.4 ms and wins narrowly. The ordering is the threshold
$\beta^\ast \approx 10$ GB/s against link bandwidth, with $\alpha$ mattering
only at the smallest prefixes.

### The Evaluation Protocol and Artifacts <a id="kvstore-protocol" name="kvstore-protocol"></a>

The protocol fixes tiers and link numbers: host, GPU, driver, versions,
Qwen3-0.6B on `PagedKV` with `d2l.TieredKV`, Mooncake excerpts with windows,
seeds and downscaling, and the hardware chapter's measured link rows
(`alpha_beta.json`) and tier capacities (`tiers.json`), all recorded. Pinned
memory is required for the host tier; the pageable copy is the slow row only;
NVMe calibration drops the page cache. The reload timing fits $\alpha$ and
$\beta\_{\text{link}}$ from 64 to 4,096 tokens, with predicted break-even
beside the measured crossing. A promoted block is adopted at the same logical
positions and checked under the deterministic contract. The capacity sweep
(0.5 to 8 GiB with and without an 8 GiB host tier, three loads) reports hit
rate by tier, prefill tokens saved and tail TTFT with intervals; two-tier Che
is overlaid. The replica cell runs $R$ in $\lbrace 1, 2, 4, 8 \rbrace$ over
committed hash lists with four router policies and the pooled-store arm; a
two-replica live check runs two vLLM instances at 6 GiB each on one GPU.
Artifacts are tier timings, tiered-cache rows, replica table and fitted link
constants.

### Related Methods and Contrasts <a id="kvstore-relations" name="kvstore-relations"></a>

The store is **Mooncake**'s cache-centric architecture and **LMCache**'s
multi-tier cache: a global pool of KV blocks with a transfer engine and
cache-aware scheduling. **SGLang's HiCache** is the two-tier form inside one
engine; the SGLang router's `cache_aware` policy, NVIDIA Dynamo's KV-aware
router and **Preble** are prefix-aware routing forms; **Llumnix** is migration.
**CacheGen** and **CacheBlend** are the compression-for-transfer and
non-prefix-reuse relatives. The tier ladder and transfer-hides-behind-compute
condition are the hardware chapter's; Che and the two-tier mixture are 30.4's;
the swap break-even is 30.5's; blocks are 30.3's. Disaggregation imports
`d2l.kv_transfer_time` and the same reload threshold.

### Limits of the Evidence <a id="kvstore-limits" name="kvstore-limits"></a>

One model, one host and a simulated fleet. Reload timings are the build box's
pinned memory and NVMe; committed link rows stand in for other machines.
Mooncake excerpts are downscaled; absolute hit rates are the downscaled
trace's. The two-tier hit rate is Che's approximation at two capacities, a
model of combined LRU behavior, compared by curve. The replica cell is
simulated on committed hash lists with network rows; only the two-replica
check is live, and two vLLM instances on one 16 GiB GPU cannot show a
bandwidth-limited fleet. Production routers are named and read, not installed.
The pooled-store arm is simulated; LMCache and Mooncake Store consistency and
replication are not tested. CacheGen and CacheBlend are described with no
implementation or quality measurement; layer-wise overlap is analytic, not
measured on a pipelined engine.

### Open Questions <a id="kvstore-open" name="kvstore-open"></a>

Compressing host-tier blocks with a quality-aware bit rate and measuring quality
on served tasks; promotion and demotion policy by reuse distribution, GPU
pressure and host traffic; locality against load in the router, including load
cap movement with offered load and queueing-aware scores; global-store
contention, replication and placement at fleet scale; and a unified scheduler
treating pool, host tier, network store and disaggregated pool as one tier
ladder.

### A Checklist for a Tiered Cache <a id="kvstore-checklist" name="kvstore-checklist"></a>

1. **Compare reload with recompute, never HBM bandwidth**:
   $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$, independent of length to
   first order; print measured bandwidth and fitted $\alpha$ beside it, noting
   small-<span></span>$n$ reloads lose.
2. **Use pinned memory for the host tier** and show the pageable copy once;
   drop the page cache before NVMe timing and fit bandwidth and latency from
   the length sweep.
3. **Keep one radix tree over both tiers**: blocks carry their tier; host hits
   promote; evictions demote before freeing; adopt at the same logical
   positions and test logits against an uninterrupted run.
4. **Predict the two-tier hit rate as a mixture**:
   $h\_{\text{gpu}} = H(C\_{\text{gpu}})$,
   $h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}})$,
   and the three-case expected TTFT with host reload in its branch.
5. **Check the overlap condition**: layer-wise reload hides when per-layer
   transfer is below per-layer prefill, the same threshold; use
   `d2l.kv_transfer_time` with `pipelined=True`.
6. **State the compression relatives**: CacheGen multiplies effective bandwidth
   at a quality cost; CacheBlend is partial recomputation, not exact prefix
   sharing; measure quality on served tasks.
7. **Count replicas before claiming a cache**: $R$ independent caches under
   random routing give $H(C/R)$; prefix-hash or cache-aware routing recovers
   single-cache rate at measured imbalance; a load cap trades the two.
8. **Report router imbalance beside hit rate** (busiest over mean, or spread),
   state policy and load cap, and run the pooled-store arm with network rows.
9. **Keep the cache key exact across tiers and replicas**: model, adapter,
   positions, dtype and salt travel with a block; a global store adopts at the
   same positions.
10. **Record tiers, links and window** so figures and table rows trace to the
    same entry.

### What the Section Establishes <a id="kvstore-closing" name="kvstore-closing"></a>

A cache that outlives one GPU becomes a store across tiers, each with its
bandwidth and latency. The deciding question is reload against recompute:
reloading $n$ tokens costs $\alpha + n k\_{\text{KV}}/\beta\_{\text{link}}$,
recomputing $2 N n/P\_{\text{eff}}$, and to first order reload wins above
$\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$, independent of $n$ — about
10 GB/s for Qwen3-0.6B, near 3 GB/s for Qwen3-30B-A3B, 0.72 GB/s for Qwen3-8B
— with fixed latency $\alpha$ making small prefixes lose until the crossing in
$n$; layer-wise pipelining hides transfer under the same threshold. A two-tier
prefix cache keeps GPU and host blocks under one radix tree with promotion on
hit and demotion on eviction; its hit rate is the mixture
$h\_{\text{gpu}} = H(C\_{\text{gpu}})$,
$h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}})$
(0.404 and 0.456 for the Zipf set with 8 GPU and 32 host slots), raising hit
rate and lowering tail TTFT where host hits replace misses. CacheGen's delta
coding and CacheBlend's partial recomputation are the two one-difference
relatives. Across $R$ replicas, random routing thins streams and drops hit rate
to $H(C/R)$ (0.404 to 0.133 at four replicas, 0.069 at eight); prefix-aware
routing recovers most of it at measured imbalance, and a global store recovers
it without imbalance at network transfer cost.

### Notation for This Section <a id="kvstore-notation" name="kvstore-notation"></a>

| symbol | meaning |
|---|---|
| $n$ | prefix length in tokens |
| $k\_{\text{KV}}$ | cache bytes per token (112 KiB for Qwen3-0.6B; 96 KiB for Qwen3-30B-A3B; 144 KiB for Qwen3-8B) |
| $\beta\_{\text{link}}$, $\beta^\ast$ | tier or network link bandwidth; reload threshold $k\_{\text{KV}} P\_{\text{eff}} / (2N)$ |
| $\alpha$, $\alpha'$ | fixed transfer latency; fixed recompute-prefill launch cost |
| $T\_{\text{reload}}$, $T\_{\text{recompute}}$ | $\alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$; $2 N n / P\_{\text{eff}}$ |
| $C\_{\text{gpu}}$, $C\_{\text{host}}$ | tier capacities in cached items or slots |
| $H(C)$ | Che hit probability at capacity $C$ |
| $h\_{\text{gpu}}$, $h\_{\text{host}}$, $h\_{\text{miss}}$ | the two-tier mixture probabilities |
| $R$ | number of replicas |
| $\lambda\_i$, $p\_i$ | prefix request rate; request probability |
| $H\_K$ | $K$-th harmonic number |

### Reading the Section's Claims <a id="kvstore-reading" name="kvstore-reading"></a>

**Identities and derivations** — tier ladder bandwidths and latencies, reload
threshold $\beta^\ast$ with values 10.4, 3 and 0.72 GB/s and crossing $n^\ast$,
the two-tier mixture with Zipf numbers 0.404, 0.456 and 0.140, and thinning
$H(C/R)$ (0.243, 0.133, 0.069) — are checked in worked cases.
**Implementation checks** — promoted block adopted at the same logical
positions with logits equal to an uninterrupted run, pinned memory, dropped
NVMe page cache, fitted $\alpha$ and $\beta\_{\text{link}}$ — fail loudly.
**Model claims** — host tier raising hit rate by the two-tier prediction and
lowering tail TTFT; reload beating recompute above the threshold with measured
crossing; random routing thinning and prefix-aware or pooled recovery — are
measured on Qwen3-0.6B with downscaled Mooncake excerpts, simulated replica
cell and live two-replica direction check. **Literature directions** — Mooncake,
LMCache, HiCache, SGLang and Dynamo routers, Preble, CacheGen, CacheBlend — are
stated with the measurement.

### Summary <a id="summary-6" name="summary-6"></a>

- A cache that outlives one GPU is a store across GPU HBM, pinned host memory,
  local NVMe and remote stores, compared by reload against recompute, never
  against HBM bandwidth.
- Reload costs $\alpha + n k\_{\text{KV}}/\beta\_{\text{link}}$; recompute
  costs $2 N n/P\_{\text{eff}}$; reload wins to first order above
  $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$: about 10 GB/s for
  Qwen3-0.6B (PCIe host wins, 10 Gb/s loses), near 3 GB/s for Qwen3-30B-A3B,
  0.72 GB/s for Qwen3-8B (25 Gb/s wins); $\alpha$ makes small prefixes lose
  until the crossing $n^\ast$; layer-wise pipelining hides transfer under the
  same threshold.
- A two-tier prefix cache keeps GPU and host blocks under one radix tree with
  promotion on hit and demotion on eviction; hit rate is the mixture
  $h\_{\text{gpu}} = H(C\_{\text{gpu}})$,
  $h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}})$;
  the Zipf 8-GPU/32-host case gives 0.404, 0.456 and 0.140.
- CacheGen (delta coding at quality-aware bit rate) and CacheBlend (non-prefix
  reuse with partial recompute) are described and not implemented.
- With $R$ independent caches and random routing, each replica's hit rate is
  $H(C/R)$ — for the Zipf set at total 8: 0.404, 0.243, 0.133, 0.069 at
  $R = 1, 2, 4, 8$; prefix-hash and cache-aware routing recover most at
  measured imbalance, with a load cap trading hits for balance.
- A global store (Mooncake Store, LMCache) decouples placement from routing,
  recovering single-cache hit rate without imbalance at network transfer cost.
- The notebook calibrates reload from pinned memory and NVMe, sweeps GPU
  capacity with and without an 8 GiB host tier, runs the simulated replica cell
  and checks two live vLLM replicas behind `ReplicaRouter`.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(check) The break-even for Qwen3-8B.** Compute the reload threshold for
   Qwen3-8B (36 layers, eight 128-wide KV heads, BF16,
   $N \approx 8.2 \times 10^9$, $P\_\text{eff} \approx 80$ TFLOP/s), say
   whether a 25 Gb/s network wins, and compare reload and recompute times for a
   1,024-token prefix.
1. **(derive) The two-tier hit rate as a mixture.** Derive it from Che's
   approximation and the expected TTFT mixture; evaluate the three
   probabilities for the Zipf(1) 64-prompt set with 8 GPU and 32 host slots.
1. **(derive) Thinning across replicas.** Derive thinning for $R$ replicas and
   the hit rate lost at total capacity 8 for the Zipf set at
   $R$ in $\lbrace 1, 2, 4, 8 \rbrace$.
1. **(measure) Promotion on first against second hit.** Measure host promotion
   policy against hit rate and host traffic, and say which wins at a given
   reuse distribution.
1. **(measure) The cache-aware router's load cap.** Measure the load cap
   against hit rate and tail latency on the committed hash lists; locate where
   imbalance falls without giving back the hit-rate gain.
1. **(open) A delta code for the host tier.** Compress host-tier blocks with a
   simple delta code on keys and measure quality on 29.7's tasks at two bit
   rates.
1. **(check) The crossing in $n$.** Using
   $T\_{\text{reload}} = \alpha + n k\_{\text{KV}}/\beta\_{\text{link}}$ and
   $T\_{\text{recompute}} = \alpha' + 2 N n/P\_{\text{eff}}$, compute $n^\ast$
   for Qwen3-0.6B on a 25 GB/s host link and say what the measured crossing
   reflects.

## Tensor and Expert Parallelism for Serving <a id="sec_lm_distributed_serving" name="sec_lm_distributed_serving"></a>

A 30-billion-parameter mixture model's 61 GB of weights do not fit one 40 GB
GPU. The opening cell prints, from configuration and datasheet, what one 8-GPU
node holds under five layouts — replicas, tensor-parallel groups of 2, 4 and 8,
and data-parallel attention with experts spread over 8 — including weights per
GPU, cache bytes per token per GPU and total cache tokens. The replica layout
does not fit; the others differ by several times in cache capacity, and the
8-way tensor split stores every KV head twice because the model has four
key-value heads and the split's degree is eight. Which layout serves a workload
best, and how can that be known without trying all of them? The answer is a
traffic-and-capacity accounting per layout and a fitted mixture step model that
predicts the crossover. Should prefill and decode share a layout at all? That
is the question
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
takes up.

### Why Serving Differs from Training <a id="dist-differs" name="dist-differs"></a>

A training step runs a backward pass, holds optimizer state three or four times
the weights, and moves layer-sized tensors; its collectives are bandwidth-bound
and their latency hides behind long matrix multiplies. A serving decode step
has no backward pass or optimizer state, moves tiny messages — $b \times d$
activations per layer, a few kilobytes against megabytes — and is judged on a
latency percentile. The collective **latency** $\alpha$ in the hardware
chapter's alpha-beta model therefore matters as much as bandwidth $\beta$: a
48-layer model with two collectives per layer issues 96 all-reduces or
all-to-alls per decode step, and at batch one each collective's latency is the
step's cost while its bytes are negligible. "More GPUs, lower latency" holds
only while collective latency is small against the step; 96 collectives can be
slower than the single GPU that would have fit the model.

The hardware chapter's
[The Decode Step](06_hardware.md#subsec_lm_hw_decode_step) and
[The Throughput-Interactivity Frontier](06_hardware.md#subsec_lm_hw_frontier)
give the single-GPU step model, and
[Multi-GPU from First Principles](05_computational-performance.md#sec_multi_gpu)
gives the alpha-beta collective model: a message of $V$ bytes costs
$\alpha + V/\beta$. A decode step at batch $n$ moves $n d$ bytes per layer —
for $n = 1$, $d = 2{,}048$, 4 KB per all-reduce — and at 5 µs per collective,
96 collectives cost 480 µs before compute, longer than the roughly 21 µs of
arithmetic a single token's 3.3-billion-parameter active path takes on an A100
at 312 TFLOP/s. A layout that multiplies collectives pays latency at every
layer; a layout that keeps attention local (expert parallelism) pays only
dispatch and combine.

### Tensor Parallelism for Decode <a id="dist-tp" name="dist-tp"></a>

Tensor parallelism splits each layer's weights across $t$ ranks: query/key/value
and gate/up projections are column-parallel, output and down projections
row-parallel, and each row-parallel partial sum is all-reduced. Two all-reduces
per layer — after attention's output projection and after the feed-forward down
projection — are therefore the collectives of a tensor-parallel decode step, 96
for a 48-layer model. A ring all-reduce for a vector of $d$ BF16 elements
($2d$ bytes) moves $2(t-1)/t \times 2d$ bytes per rank per all-reduce, so two
per layer send

$$\text{TP bytes per rank per token per layer} = \frac{8 d (t - 1)}{t},$$

with aggregate $8 d (t - 1)$. For $d = 2{,}048$, $t = 8$: 14,336 bytes per
rank per token per layer and 114,688 bytes aggregate. Messages are small at
one token per sequence, so $\alpha$ is paid on every layer's all-reduce; the
tensor degree stays inside the fastest link domain (NVLink inside a node, not
the network).

The cache splits along key-value heads and is **replicated** when the degree
exceeds the number of heads:

$$k\_{\text{KV}}^{\text{gpu}}(t) = \frac{k\_{\text{KV}}}{\min(t, H\_{kv})},$$

with group total $t/\min(t, H\_{kv}) \times k\_{\text{KV}}$: the model's own
cache when $t \le H\_{kv}$, larger by replication factor $t/H\_{kv}$ when
$t \gt H\_{kv}$. Qwen3-30B-A3B has four KV heads, so both 4-way and 8-way
groups hold one head per rank and the same 24,576 bytes per token per GPU,
while the 8-way group's total cache is twice the model's. Splitting an expert's
wide matrix eight ways also leaves narrow tiles with lower arithmetic per byte.
The degree therefore stays at 2 or 4 on an 8-GPU node in practice. At $t = 8$
the per-GPU token capacity (about 1.32M) is only 1.3 times the 4-way group's
(about 1.01M) while using all eight GPUs; per node, two 4-way replicas hold
about 2.0M tokens against the 8-way group's 1.3M. Tensor degree is chosen for
step time, not capacity.

### Expert Parallelism with Data-Parallel Attention <a id="dist-ep" name="dist-ep"></a>

An MoE alternative puts routed experts on different ranks and keeps attention
**data-parallel**. Each rank owns a set of requests, their cache and a full
copy of attention and dense weights, and holds $E/e$ of $E$ experts at
expert-parallel degree $e$. A decode step runs attention on the rank's
requests, **dispatches** each token to ranks holding its top-<span></span>$k$ experts,
those ranks run the experts, and **combine** returns outputs — the dispatch and
combine of
[Expert Parallelism](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel).
Destinations are deduplicated, so a token sends once to a remote rank holding
several of its experts. The **pooled batch** is the sum of all ranks' tokens,
so each expert's arithmetic per byte rises with the pooled batch even when
each rank's batch is small. The cache stays local and has the full model's
bytes per token because attention is replicated — the layout's capacity
advantage.

Data-parallel ranks step together even when idle, participating with dummy or
padded tokens so dispatch and combine collectives complete; dummy steps cost
compute and link time without producing tokens. The expected remote
destinations per token follow from the traffic derivation: with $E$ experts,
top-<span></span>$k$ and $e$ ranks each holding $E/e$ experts, a token's chosen experts
land on a given other rank with probability
$p = 1 - \binom{E - E/e}{k}/\binom{E}{k}$, giving $(e - 1)p$ remote
destinations and

$$\text{EP bytes per token per layer} = 2 (e - 1) p \times 2 d = 4 d (e - 1) p$$

bytes across dispatch and combine. For $E = 128$, $k = 8$, $e = 8$:
$p = 0.6674$, 4.67 remote destinations, about 38 KB per token per layer against
the tensor split's 114,688 aggregate — three times less. Dispatch latency is
still paid per layer and the straggler rank receiving the most tokens sets the
layer's time. An idle rank still joins every collective, so the layout's
minimum step is a collective round trip.

### The Decode Paradox of Mixtures <a id="dist-paradox" name="dist-paradox"></a>

A 30-billion-parameter mixture with 3.3 billion active parameters looks cheap
to decode: arithmetic per token is that of a 3-billion dense model. Cache and
weight reads do not follow. Each token selects $k = 8$ of $E = 128$ experts, so
one token reads eight experts' weights, and a batch touches nearly every
expert. The expected distinct experts in a step of $n$ tokens is

$$D(n) = E\left(1 - \left(1 - \frac{k}{E}\right)^{n}\right),$$

which at $n = 16$ is 82 of 128 — 64% of expert weights read for 16 tokens — and
at $n = 64$ approaches all experts. The **decode paradox of mixtures** is that
a memory-bound decode step reads nearly every expert's weights, approaching the
model's 61 GB rather than the active 6.6 GB, while arithmetic per byte stays
low. An expert of $N\_{\text{exp}}$ parameters has $2N\_{\text{exp}}$ operations
and $2N\_{\text{exp}}$ bytes per token routed to it, one operation per byte,
so it needs about $P/\beta$ tokens to reach the ridge. Each token routes to $k$
of $E$ experts, so an expert receives $nk/E$ tokens on average and the step
reaches the ridge at

$$n^\ast \approx \frac{E}{k}\\,\frac{P}{\beta}.$$

On the A100, $P/\beta \approx 200$ FLOP/byte and $E/k = 16$, so
$n^\ast \approx 3{,}210$ tokens per step: below it experts are memory-bound and
each distinct expert costs weight bytes; above it arithmetic sets the step.
This is why **wide expert parallelism** exists: enough ranks give each rank
enough tokens per expert to reach the ridge, the pooled batch being the whole
node's tokens; a tensor split narrows each expert's tile instead. Imbalance is
the other half: tokens do not distribute evenly, so the busiest rank sets the
step time even when the average is below the ridge.

For Qwen3-30B-A3B on the A100, each token's active path is 3.3 billion
parameters (6.6 GB read alone), but at a batch of 16 the step touches 82 of
128 experts — about 37 GB of expert weights plus 2.4 GB dense — for 16 tokens.
Arithmetic is $2 \times 3.3 \times 10^9 \times 16$, about 0.34 ms at peak,
against 39 GB of reads at 1.55 TB/s, about 25 ms: memory-bound by a factor of
about 70.

### Capacity per Layout <a id="dist-capacity" name="dist-capacity"></a>

The five layouts differ in four quantities: **weights per GPU** (a replica
holds all 61 GB, infeasible on a 40 GB card; a tensor group of degree $t$
holds about $W/t$; an expert-parallel rank holds replicated dense weights
about 2.4 GB plus $58.6/8 = 7.3$ GB of experts, about 9.7 GB); **cache bytes
per token per GPU** ($k\_{\text{KV}}/\min(t, H\_{kv})$ for tensor groups; full
98,304 bytes for expert-parallel ranks); **cache tokens per GPU** (spare memory
after weights and runtime overhead divided by cache bytes per token per GPU);
and **total cache tokens on the node** (tensor groups count per-GPU capacity
once because tokens are stored across ranks; expert-parallel ranks sum separate
caches).

| layout on the 8-GPU node | weights per GPU | cache bytes per token per GPU | cache tokens per GPU | total cache tokens on node |
|---|---|---|---|---|
| replicas (one model per GPU) | 61 GB | 98,304 | does not fit | does not fit |
| 4 replicas of 2-way tensor groups | 30.5 GB | 49,152 | ~193k | ~0.8M |
| 2 replicas of 4-way tensor groups | 15.3 GB | 24,576 | ~1.01M | ~2.0M |
| 1 group of 8-way tensor | 7.6 GB | 24,576 (KV heads replicated twice) | ~1.32M | ~1.3M |
| data-parallel attention + expert parallel 8 | 9.7 GB | 98,304 | ~308k | ~2.5M |

The table shows the three surprises: the replica does not fit; the 8-way
tensor split has the same per-GPU cache bytes as 4-way because four KV heads
force a second replication, while storing every head twice in aggregate; and
the expert-parallel layout, though its per-GPU weights are larger than the
8-way split's, has the largest total cache because each of eight ranks holds a
full local cache for its requests, whereas tensor-split layouts spread each
request's cache across all ranks. The arithmetic uses $W = 61$ GB in BF16,
dense weights about 2.4 GB, expert weights 58.6 GB, 98,304 cache bytes per
token, four KV heads and 40 GB usable per GPU minus weights and a small runtime
reserve. An engine's reported capacity compared with the table usually differs
by a runtime reservation — activation buffers, graph pools, embeddings.

### A Mixture Step Model <a id="dist-stepmodel" name="dist-stepmodel"></a>

`d2l.MoEServeStepModel` subclasses `d2l.ServeStepModel` and counts the
**distinct experts** a step reads:

$$t\_{\text{step}}(n, c) = t\_{\text{ovh}} + \max\left(\frac{W\_{\text{dense}} + D(n)\\,W\_{\text{exp}}/E + n L k\_{\text{KV}}^{\text{gpu}}}{\beta\_{\text{eff}}},\\; \frac{2 N\_{\text{active}}(n)\\, n}{P\_{\text{eff}}}\right) + T\_{\text{coll}}(n, c),$$

where $D(n)$ is expected distinct experts (or the recorded routing's count),
$W\_{\text{dense}}$ replicated dense weights, $W\_{\text{exp}}$ total expert
weights, $N\_{\text{active}}(n)$ active parameter arithmetic,
$k\_{\text{KV}}^{\text{gpu}}$ per-GPU cache bytes per token and $T\_{\text{coll}}$
collective time over the link's fitted $\alpha$ and $\beta$. For tensor
parallelism, `ServeStepModel.with_tp(t, link)` sets
$k\_{\text{KV}}^{\text{gpu}} = k\_{\text{KV}}/\min(t, H\_{kv})$ and
$T\_{\text{coll}}$ to the tensor traffic; for expert parallelism,
$T\_{\text{coll}}$ is the dispatch-and-combine traffic and $D(n)/E$ is the
expert-weight fraction each rank reads. Link rows come from the hardware
chapter's `alpha_beta.json` and `d2l.fit_alpha_beta`; a missing row is refitted
with a three-minute `torch.distributed` microbenchmark, and topology is
recorded with `nvidia-smi topo -m`. The model is calibrated on colocated rows
and predicts high-load curves; prediction scoring is reported right or wrong
per layout with the reason, because collectives partly overlap compute, idle
ranks have dummy steps and expert tiles are inefficient.

Production forms extend the formula: DeepSeek-V3 runs prefill at expert-parallel
degree 32 and decode at 320 across nodes, with network $\alpha$ and $\beta$;
this node is the single-node reduction. MegaScale-Infer separates attention and
experts onto different GPU groups, the one-difference relative that
disaggregation takes up.

### What the Notebook Measures <a id="dist-notebook" name="dist-notebook"></a>

The notebook asks where tensor and expert parallelism cross over for
Qwen3-30B-A3B on one node, and whether a fitted step model predicts it. The T3
run is one 8-GPU A100 40 GB node with vLLM, `--max-model-len 8192`, prefix
caching off, chunked prefill budget 2,048, BF16 only (A100 has no FP8 tensor
cores), topology recorded with `nvidia-smi topo -m`. Before logs are loaded,
the predictions cell is written and committed: predicted ordering of layouts at
low and high load. Layouts swept are four replicas of 2-way tensor parallelism,
one 8-way tensor group, and 8-way data-parallel attention with expert
parallelism; the 4-way pair runs once for its capacity line and idle probes,
and the one-replica layout is printed infeasible. The workload is the Azure
conversation trace with outputs clipped to 256 tokens; a closed-loop probe finds
saturation, then open-loop loads run at 0.3 to 1.3 of it for 60 seconds plus a
drain, with one repeated middle load and objectives scaled from idle probes.

Routing statistics are recorded once with Transformers across the node in
`lm-moe-routing-qwen3-30b-a3b`: top-8 expert ids per token and layer on 4,096
book-corpus and 4,096 FineWeb-Edu tokens, from which the analysis computes
distinct experts per step and the straggler factor with and without hot-expert
replication. Analysis on committed logs draws curves per layout, goodput per
GPU at three objective scales, engine-reported capacity against prediction,
prediction scoring and the calibrated mixture model. The T2 pair runs two A100s
with an NVLink bridge: Qwen3-1.7B as two replicas against one 2-way tensor
group at four loads, with the tensor penalty predicted from the bridge's
all-reduce row; the 30B routing is also recorded on the pair for the straggler
check at $E = 128$.

Surviving claims are three: at low load and small batch the 8-way tensor group
has the lowest time per token if all-reduce latency is small enough, and
replicas the highest; past some load the expert-parallel layout overtakes in
goodput per GPU because it pools the batch, has the largest cache and moves
less data, unless the straggler factor and all-to-all latency erase the gain
(the sign at 8 GPUs and 128 experts is uncertain and either outcome is
reported); and prediction scoring is reported right or wrong per layout with
the reason.

### Traffic and Distinct Experts Derived <a id="dist-derivation" name="dist-derivation"></a>

**Tensor-parallel traffic.** A ring all-reduce of $V$ bytes over $t$ ranks moves
$2(t - 1)/t \times V$ bytes per rank (reduce-scatter plus all-gather, each
$(t-1)/t$ of the vector). Two all-reduces per layer of a BF16 vector of $d$
elements ($V = 2d$) give $8 d (t - 1)/t$ bytes per rank per token per layer and
aggregate $8 d (t - 1)$. For $d = 2{,}048$, $t = 8$: 14,336 bytes per rank and
114,688 aggregate; for $t = 2$: 8,192 per rank and 16,384 aggregate; for
$t = 4$: 12,288 per rank and 49,152 aggregate. Aggregate traffic grows nearly
linearly with degree while each rank's share falls as $(t-1)/t$. The 96
all-reduces of a 48-layer decode step at batch $n$ cost about
$96 \times (\alpha + \text{bytes per rank per layer} \times n / \beta)$ if
serialized; at batch one the $\alpha$ term dominates.

**Expert-parallel traffic and destinations.** For one other rank, the
probability none of a token's $k$ experts is on it is
$\binom{E - E/e}{k}/\binom{E}{k}$, so the probability it is a destination is

$$p = 1 - \frac{\binom{E - E/e}{k}}{\binom{E}{k}} \approx 1 - \left(1 - \frac{1}{e}\right)^{k},$$

and the expected remote destination ranks is $(e - 1)p$. For $E = 128$,
$k = 8$, $e = 8$: $p = 0.6674$ and $(e-1)p = 4.67$. Deduplication makes the
destination count, not expert count, the traffic: the token sends its
activation once per remote rank holding at least one expert, so layer bytes per
token are $4 d (e - 1) p$ across dispatch and combine. With $d = 2{,}048$:
about 38,300 bytes, against the tensor split's 114,688 aggregate — three times
less. Without dedup the expected remote experts would be
$k(e-1)/e \approx 7$, more than 4.67 remote ranks.

**Distinct experts.** Each of $n$ tokens picks $k$ of $E$ experts; an expert is
unpicked with probability $(1 - k/E)^n$, so

$$D(n) = E\left(1 - \left(1 - \frac{k}{E}\right)^{n}\right).$$

At $E = 128$, $k = 8$, $n = 16$: $D(16) = 82.4$; at $E = 256$:
$D(16) = 102.0$. The batch touching 95% of experts solves
$(1 - k/E)^n = 0.05$, giving 46.4 tokens for $E = 128$ and 94.4 for $E = 256$ —
wider expert parallelism needs larger batch, and the ridge batch grows with
$E/k$, $n^\ast \approx (E/k)(P/\beta) \approx 3{,}210$ on the A100.

**The straggler factor.** The $nk$ expert choices spread over $e$ ranks; a
rank's load is roughly binomial with mean $nk/e$ and standard deviation
$\sqrt{nk/e}$, so its coefficient of variation is about $\sqrt{e/(nk)}$. The
busiest of $e$ ranks sits above the mean by the expected maximum of $e$ normal
deviations:

$$\text{straggler factor} \approx 1 + z\_e \sqrt{\frac{e - 1}{n k}},$$

with $z\_e \approx 1.42$ at $e = 8$ and $e - 1$ the finite-population
correction. At $n = 16$, $k = 8$, $e = 8$ the factor is about
$1 + 1.42\sqrt{7/128} = 1.33$: the busiest rank carries a third more tokens
than the mean at a batch of 16. Recorded routing is usually worse than the
uniform model because hot experts attract more tokens.

### The Straggler Factor and Hot-Expert Replication <a id="dist-straggler" name="dist-straggler"></a>

The straggler analysis uses real-text routing because uniform random routing is
the best case. The notebook records top-8 expert ids per token and layer of
Qwen3-30B-A3B on two 4,096-token domains; the analysis computes distinct
experts, per-rank assignment counts under degree $e$, and straggler factor
$\max\_r L\_r/\bar L$ versus $n$, per layer and pooled. On real text the factor
at small $n$ exceeds the uniform formula because hot experts attract more than
$k/E$ of tokens; it approaches one as $n$ grows, and per-layer spread is larger
than pooled, so the figure plots per-layer points.

**Hot-expert replication** (EPLB and deployed balancers) copies the hottest
experts to more than one rank so tokens can go to any replica. The notebook
replicates the two hottest experts of each layer and recomputes the straggler
factor: the hottest rank's load falls, the factor at small $n$ moves toward the
uniform formula, and the price is the experts' extra weight bytes. The trade is
memory for balance; how many experts to replicate and where is the load
balancer's assignment problem. The recorded routing is the only honest input;
conclusions are stated for the two recorded text domains.

### Worked Cases: A 2,048-Wide Layer, 128 Experts and the Layout Crossover <a id="dist-worked" name="dist-worked"></a>

**A 2,048-wide layer in tensor parallel.** For $d = 2{,}048$, $t = 8$: 14,336
bytes per rank per token per layer, 114,688 aggregate. For $t = 2$: 8,192 and
16,384; for $t = 4$: 12,288 and 49,152. The per-rank message shrinks only
slowly as $t$ grows ($7/8$ of the batch-one vector at $t = 8$), while two
collectives per layer still pay $\alpha$ at every layer; at batch one the
aggregate bandwidth is negligible and the step is 96 latencies.

**128 experts in expert parallel.** With $E = 128$, $k = 8$, $e = 8$:
$p = 1 - \binom{112}{8}/\binom{128}{8} = 0.6674$, $(e-1)p = 4.67$, and
$2 \times 4.67 \times 2 \times 2{,}048 \approx 38{,}273$ bytes per token per
layer, about 38 KB, a third of the tensor split's 114,688. The uniform
approximation $1 - (1 - 1/8)^8 = 0.6564$ gives 4.60 destinations and 37.7 KB,
within 2%. Distinct experts at $n = 16$: 82.4 of 128; 95% at 46.4 tokens for
$E = 128$ and 94.4 for $E = 256$; ridge batch about $16 \times 200 = 3{,}210$
tokens on the A100.

**A 16-token batch of experts.** With $n = 16$, $k = 8$, $E = 128$, an expert
receives on average $nk/E = 1$ token and the step touches 82 experts, each
reading its weights for about one token: memory-bound. At the ridge batch
3,210, each expert sees 201 tokens and arithmetic matches reads. The straggler
factor is $1 + 1.42\sqrt{7/(16 \times 8)} = 1.33$, so even at 16 tokens the
busiest rank sets the step time.

**The layout crossover.** At batch one, ordering follows collectives: the
8-way tensor group has the lowest per-token time if NVLink all-reduce latency
is small enough against the step (weight bytes 7.6 GB), while replicas — four
2-way groups — have the largest per-token time because each GPU holds 30.5 GB
and no collective crosses a group boundary. The 8-way group's 96 all-reduces
at a few microseconds each cost hundreds of microseconds against tens of
microseconds of compute at batch one, so "small enough" is a real condition.
As batch grows, tensor weight reads amortize and collective bandwidth grows
with $n$; the expert-parallel layout pools the batch at experts, holds the
largest cache and moves three times fewer bytes, so past some load its goodput
per GPU overtakes the tensor group — unless straggler and all-to-all latency
erase the gain. The crossover over batches 1 to 256 for degrees 2, 4 and 8 is
predicted before the sweep and scored after.

### The Evaluation Protocol and Artifacts <a id="dist-protocol" name="dist-protocol"></a>

The protocol fixes the node, flags and prediction order. The T3 run is one
8-GPU A100 40 GB node with pinned vLLM, `--max-model-len 8192`, prefix caching
off, chunked prefill budget 2,048 and BF16 only. Topology is recorded with
`nvidia-smi topo -m`; link rows come from `alpha_beta.json` or a refit
microbenchmark. The predictions cell is committed before logs are loaded;
layouts are four 2-way tensor replicas, one 8-way tensor group and 8-way
data-parallel-attention expert parallelism, with the 4-way pair for its
capacity line and idle probes and the replica layout printed infeasible. The
workload is the clipped Azure conversation trace; closed-loop probes find
saturation, open-loop loads run 0.3 to 1.3 of it for 60 seconds plus a drain
with one repeated middle load, and objectives scale from idle probes. A dry run
calibrates the T3 plan at about 85 to 100 minutes and drops one load per layout
if it would exceed two hours.

Routing artifacts `lm-moe-routing-qwen3-30b-a3b` (two 4,096-token domains) and
`-t2` (the 61 GB model's layers split over two A100s) are recorded once with
Transformers. The T2 pair runs Qwen3-1.7B as two replicas against one 2-way
tensor group at four loads, predicting the tensor penalty from the bridge's
all-reduce row; T1 analysis cells use committed logs with no mixture model
loaded. Artifacts are `lm-serving-t3-logs`, `lm-serving-t2pair-logs`, the
routing artifacts, calibrated model JSON and dry-run calibration. The build box
has no usable peer-to-peer link, so all multi-GPU numbers are the node's or the
pair's.

### Related Methods and Contrasts <a id="dist-relations" name="dist-relations"></a>

**Efficiently Scaling Transformer Inference** is the analytical sharded-decode
treatment the alpha-beta and traffic accounting restates; **DeepSeek-V3**'s
report and production overview are the case study where prefill runs at
expert-parallel degree 32 and decode at 320; **MegaScale-Infer** puts attention
and experts on separate GPU groups, the disaggregation relative; **EPLB** is
the hot-expert load balancer, **DeepEP** holds dispatch/combine kernels, and
vLLM's expert-parallel deployment page is the node run's deployment. LMSYS's
DeepSeek write-up argues wide expert parallelism; **How To Scale Your Model**
gives the sharded-decode algebra. The rest of the chapter supplies MoE basics,
parallel structures, alpha-beta and ring traffic, link rows, the fitted step
model, capacity and prefix caching. The calm statement: tensor parallelism
splits each expert's matrix and pays all-reduces; expert parallelism pools the
experts' batch and pays dispatch and combine; the step model ranks them.

### Limits of the Evidence <a id="dist-limits" name="dist-limits"></a>

One node, one model family and two text domains. The node is 8 A100 40 GB GPUs,
BF16 only; a different NVLink topology or network fabric changes $\alpha$,
$\beta$ and the crossover. Cross-node expert parallelism is modelled with
network rows, not measured; DeepSeek and LMSYS write-ups at many GPUs are case
studies, not reproduced. Qwen3-30B-A3B runs on the node; Qwen3-1.7B checks the
2-way tensor penalty on the pair. The sign of the expert-parallel advantage at
8 GPUs and 128 experts is genuinely uncertain and either outcome is reported;
one repeated middle load gives spread. Routing comes from two 4,096-token
domains and uniform routing underestimates imbalance. The capacity table is
configuration arithmetic, not measured engine capacity. Dummy steps, tile
inefficiency and collective overlap are simplified; the dry-run calibration is a
plan; routing is recorded with Transformers rather than the served engine's
router.

### Open Questions <a id="dist-open" name="dist-open"></a>

A cost model including dummy steps and expert-tile efficiency; the sign of the
crossover at larger scales and how many experts per rank, batch per expert and
hot-expert replication are worth their memory; wide expert parallelism across
nodes with node-limited routing and network $\alpha$ and $\beta$; prefill and
decode splitting the layout (MegaScale-Infer and disaggregation); and adaptive
layout or elastic serving that reconfigures replicas, tensor degrees or expert
placement as load moves.

### A Checklist for a Node Layout <a id="dist-checklist" name="dist-checklist"></a>

1. **Compute the capacity table from configuration first**: weights per GPU,
   cache bytes per token per GPU with replication
   $k\_{\text{KV}}/\min(t, H\_{kv})$ and factor $t/\min(t, H\_{kv})$, spare
   memory, cache tokens per GPU and node; print infeasible layouts.
2. **Restate traffic accounting**: tensor $8 d(t-1)/t$ per rank (aggregate
   $8 d(t-1)$); expert $(e-1)p$ remote destinations with
   $p = 1 - \binom{E-E/e}{k}/\binom{E}{k}$ and $4d(e-1)p$ bytes per token per
   layer; compare aggregates.
3. **Include collective latency and bandwidth** from measured link rows for two
   all-reduces or two all-to-alls per layer (96 collectives per 48-layer decode
   step); at small batch $\alpha$ is the cost.
4. **Count distinct experts per step**, not active parameters:
   $D(n) = E(1 - (1 - k/E)^n)$ or recorded count; ridge batch
   $n^\ast \approx (E/k)(P/\beta)$ (about 3,210 for $E = 128$, $k = 8$ on
   A100).
5. **Write the mixture step model** with dense and distinct-expert weights,
   per-GPU cache bytes, active arithmetic and collective time;
   `MoEServeStepModel` and `ServeStepModel.with_tp(t, link)`.
6. **Record routing on real text before the straggler analysis**; report
   distinct experts and straggler factor per layer; compare hot-expert
   replication with the uniform formula.
7. **Write the predictions cell before loading logs** and score it right or
   wrong per layout with the reason.
8. **Compare layouts at equal fractions of saturation**: closed-loop saturation
   probe, open-loop loads bracketing it, objectives scaled from idle probes,
   repeated load for spread, goodput per GPU at three scales.
9. **Print engine-reported capacity against prediction** and flag
   discrepancies; keep BF16-only constraint, pinned engine flags and topology
   in the artifact.
10. **State the limits**: one node, model family, text domains, omitted dummy
    steps and tile inefficiencies; report the sign at the node's counts as
    measured and name cross-node layouts and adaptive reconfiguration as open.

### What the Section Establishes <a id="dist-closing" name="dist-closing"></a>

Serving differs from training in collectives and objective: a decode step has
no backward pass or optimizer state, moves $b \times d$ activations and is
judged on a latency percentile, so collective $\alpha$ matters as much as
bandwidth, and a 48-layer model pays 96 collectives per step. Tensor
parallelism splits each layer's weights and pays two all-reduces per layer —
$8 d(t-1)/t$ bytes per rank per token per layer and $8 d(t-1)$ aggregate
(14,336 and 114,688 for $d = 2{,}048$, $t = 8$) — and replicates cache when
degree exceeds KV heads: $k\_{\text{KV}}/\min(t, H\_{kv})$ per GPU with factor
$t/\min(t, H\_{kv})$, so Qwen3-30B-A3B's four heads make the 8-way split store
every head twice. Expert parallelism keeps requests and cache local and shares
experts, deduplicating destinations: $(e-1)p$ remote destinations with
$p = 1 - \binom{E-E/e}{k}/\binom{E}{k}$ (4.67 for $E = 128$, $k = 8$, $e = 8$)
and $4d(e-1)p \approx 38$ KB per token per layer, a third of the tensor
aggregate. A mixture's decode step reads nearly every expert at moderate batch:
$D(n) = E(1 - (1 - k/E)^n)$ is 82 of 128 at $n = 16$, and experts reach the
ridge at $n^\ast \approx (E/k)(P/\beta) \approx 3{,}210$ tokens on the A100,
which is why wide expert parallelism exists; recorded routing shows the
straggler factor $1 + z\_e\sqrt{(e-1)/(nk)}$ and hot-expert replication lowers
it at the price of replicated memory. The capacity table shows the replica
infeasible, tensor groups trading weights against cache, and expert-parallel
holding the largest total cache; `MoEServeStepModel` prices a layout's reads,
distinct experts, cache and collective time, and the notebook scores its
predictions — tensor fastest at small batch when all-reduce latency is small,
expert-parallel overtaking past some load unless straggler and all-to-all
latency erase the gain. Whether prefill and decode share a layout is the next
section's question.

### Notation for This Section <a id="dist-notation" name="dist-notation"></a>

| symbol | meaning |
|---|---|
| $t$, $e$ | tensor-parallel degree; expert-parallel degree |
| $d$ | hidden width of an activation (2,048 in the worked case) |
| $E$, $k$ | number of routed experts; top-<span></span>$k$ experts per token |
| $H\_{kv}$ | key–value heads (4 for Qwen3-30B-A3B) |
| $k\_{\text{KV}}$, $k\_{\text{KV}}^{\text{gpu}}(t)$ | cache bytes per token; per GPU, $k\_{\text{KV}}/\min(t, H\_{kv})$ |
| $p$ | probability a given other rank is a remote destination |
| $D(n)$, $n^\ast$ | distinct experts at batch $n$; ridge batch $(E/k)(P/\beta)$ |
| $z\_e$ | expected maximum of $e$ standard normal variables (~1.42 at $e = 8$) |
| $\alpha$, $\beta$ | per-collective latency and bandwidth of the link |
| $W\_{\text{dense}}$, $W\_{\text{exp}}$ | dense weight bytes; total expert weight bytes |

### Reading the Section's Claims <a id="dist-reading" name="dist-reading"></a>

**Identities and derivations** — tensor traffic and aggregate, KV-head
replication, expert-parallel destinations $(e-1)p$ and bytes $4d(e-1)p$,
distinct experts $D(n)$ with 95% batches 46.4 and 94.4, ridge batch 3,210, and
straggler factor — are checked in worked cases. **Implementation checks** —
capacity table against engine-reported capacity, routing recorded on real text,
link rows refitted when missing, predictions cell committed first — fail
loudly. **Model claims** — 8-way tensor group lowest time per token at small
batch if all-reduce latency is small enough and replicas highest;
expert-parallel overtaking in goodput per GPU past some load unless straggler
and all-to-all latency erase the gain; prediction scoring right or wrong — are
measured on the 8-GPU A100 node and T2 pair, with the sign reported as measured
and routing conclusions for the two text domains. **Literature directions** —
Efficiently Scaling Transformer Inference, DeepSeek-V3 EP32/EP320,
MegaScale-Infer, EPLB, DeepEP — are stated with the measurement.

### Summary <a id="summary-7" name="summary-7"></a>

- Serving differs from training: no backward pass or optimizer state, tiny
  $b \times d$ messages, latency-percentile objective, so collective $\alpha$
  matters as much as bandwidth; 48-layer models issue 96 collectives per step.
- Tensor parallelism pays two all-reduces per layer:
  $8d(t-1)/t$ bytes per rank per token per layer and $8d(t-1)$ aggregate
  (14,336 and 114,688 for $d = 2{,}048$, $t = 8$); its cache is
  $k\_{\text{KV}}/\min(t, H\_{kv})$ per GPU with replication factor
  $t/\min(t, H\_{kv})$; four heads make the 8-way split store every head twice.
- Expert parallelism keeps requests and cache local and shares experts:
  $(e-1)p$ remote destinations with
  $p = 1 - \binom{E-E/e}{k}/\binom{E}{k}$ (4.67 for $E = 128$, $k = 8$,
  $e = 8$) and $4d(e-1)p \approx 38$ KB per token per layer, three times less
  than the tensor aggregate; dispatch deduplicates destinations.
- A mixture's decode step reads nearly every expert at moderate batch:
  $D(n) = E(1 - (1 - k/E)^n)$ is 82 of 128 at $n = 16$, 95% is touched by
  46.4 tokens ($E = 128$) or 94.4 ($E = 256$), and ridge batch is
  $n^\ast \approx (E/k)(P/\beta) \approx 3{,}210$ on the A100. Straggler factor
  is $1 + z\_e\sqrt{(e-1)/(nk)}$; recorded routing shows imbalance and
  hot-expert replication lowers it.
- Capacity per layout: replica does not fit; 2-, 4- and 8-way tensor layouts
  and 8-way data-parallel attention with expert parallelism differ by several
  times in cache; expert-parallel holds the largest total cache, and 8-way
  tensor replicates KV heads.
- `MoEServeStepModel` adds distinct-expert weight reads, per-GPU cache bytes
  and collective time to the fitted step time; `ServeStepModel.with_tp(t, link)`
  prices a tensor degree; predictions are committed before logs and scored per
  layout.
- The notebook sweeps four 2-way tensor replicas, one 8-way tensor group and
  the 8-way expert-parallel layout on an 8-GPU A100 node, with the 4-way pair
  for its capacity line, a T2 pair checking Qwen3-1.7B's 2-way tensor penalty,
  and recorded routing for the straggler factor.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **(check) Why per-GPU cache is the same at 4-way and 8-way.** Explain and
   compute total cache capacity of each of the five layouts on the node.
1. **(derive) Distinct experts and the 95% batch.** Derive
   $D(n) = E(1 - (1 - k/E)^n)$ and the 95% batch for $E = 128$ and 256 at
   $k = 8$.
1. **(derive) Node-limited routing.** Derive dispatch volume under
   node-limited routing (at most $M$ of $e$ ranks per token) against
   unrestricted and say how remote destinations change.
1. **(measure) The tensor crossover.** Measure step time at batches 1 to 256
   for tensor degrees 2, 4 and 8, predicting the batch where 8-way stops being
   fastest before the run.
1. **(measure) The straggler factor.** Measure per layer on recorded routing
   and after replicating the two hottest experts; compare with the uniform
   formula.
1. **(open) A cost model with dummy steps and tile efficiency.** Add idle
   dummy steps and tile inefficiency, re-rank layouts against measurements,
   and say which prediction changes.
1. **(check) Traffic of the two layouts.** For $d = 2{,}048$, $t = 8$,
   $E = 128$, $k = 8$, $e = 8$, compute tensor bytes per rank and aggregate
   and expert remote destinations and bytes; say which is larger and by how
   much.
1. **(derive) The straggler factor.** Derive
   $1 + z\_e\sqrt{(e-1)/(nk)}$ from binomial assignment of $nk$ expert
   placements over $e$ ranks and evaluate at $n = 16$, $k = 8$, $e = 8$.
