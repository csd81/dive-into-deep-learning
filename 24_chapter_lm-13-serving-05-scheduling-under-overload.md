## Scheduling under Overload <a id="sec_lm_overload_scheduling" name="sec_lm_overload_scheduling"></a>

The reader offers 13.2's engine 1.3 times its saturation rate. The opening cell
prints a queue that grows without bound, a tail time to first token that grows
with the length of the run, and a goodput of zero, while throughput is at its
maximum. The throughput says the GPU never idles; the goodput says not one of
the requests that count met its contract. What should a server do with work it
cannot finish in time? The answer is a set of policies the scheduler applies at
each iteration — shedding, preemption, priorities and a fair queue — and the
policy, not the hardware, sets goodput and fairness from there. Where should a
paused request's cache go? That is the swap-against-recompute question the
section derives, and the tiers beyond the host are
[KV-Cache Offload, Stores and Prefix-Aware Routing](24_chapter_lm-13-serving-06-kv-cache-offload-stores-and-prefix-aware-routing.md#sec_lm_kv_stores)'s.

### Goodput and Shedding <a id="overload-shed" name="overload-shed"></a>

The queueing curve of
[Workloads and Service Objectives](24_chapter_lm-13-serving-01-workloads-and-service-objectives.md#sec_lm_serving_workloads)
says what happens past the knee when nothing intervenes: the arrival rate
exceeds the server's capacity, the waiting line grows at the difference, and
the time to first token grows with the run's length. In a goodput objective —
a pair of limits on time to first token and time per output token, with a
request counted as good only when it meets both — every request whose waiting
time has already exceeded its time to first token limit is doomed: serving it
now cannot make it good, and the work spent on it delays the requests behind
it that could still be good. **Admission control** turns that observation into
a rule: a request that has already waited longer than its objective cannot be
good, so **shed** it at the head of the queue and free the capacity for the
requests that can still meet their objectives. The implementation is
`d2l.shed_at_slo`: the scheduler compares each waiting request's elapsed time
since its intended send time with its `slo_ttft`, drops the ones past the
limit from the waiting queue before admitting the rest, and counts them in the
**shed fraction**. The dropped requests are failed requests in the goodput
accounting, not invisible ones.

Shedding is a scheduling feature, not a client feature. A client that gave up
or timed out would also stop sending, but the decision would be the client's
and the server would learn of it only when the request never arrives or the
connection closes; the server's queue would still receive work it cannot
complete on time from clients that keep retrying. The scheduler that sheds has
the queue, the request's elapsed time and the objective in front of it and can
make the decision at the head of the queue every iteration; what the client
sees is a refusal (an overload response or a closed stream) that tells it
whether to retry, and the server's statistics record the shed count beside the
goodput. **Backpressure** is the same idea at the admission boundary: a server
past its capacity refuses new requests instead of enqueuing them, so the
client's retry loop, not the server's queue, holds the excess work. The
section measures the server-side shedding; the boundary's refusal policy is a
design choice the section names.

The per-iteration algorithm is small enough to state. At the top of an
iteration, before the scheduler's four moves, the engine walks the waiting
queue in arrival order and compares each request's elapsed time since its
intended send time with its `slo_ttft`; a queued request whose elapsed time
already exceeds the limit is removed from the queue and recorded as shed. The
walk stops once it reaches a request whose elapsed time is still inside its
limit if the queue is ordered by arrival time, or continues if a request with
a tight objective sits behind a loose one — the queue's order and the
shedding test interact, and in the two-class policy below the batch class is
not shed by an objective it does not have. Requests that have already started
(running, in a slot) are not shed by the elapsed-time test: a running request
has met its time to first token and is judged by its per-output-token limit
and its output length, and the preemption rules pause it if its slot or
blocks are needed. The shed requests are counted as failed in the goodput
accounting, never dropped silently, and the shed fraction is the ratio of
shed to offered requests over the run.

The goodput curve with and without shedding is the first claim of the notebook.
Without shedding, past the knee throughput stays at the server's maximum while
goodput falls to zero — a request's time to first token grows with the run's
length, so no request past the knee meets its limit. With shedding at the
objective, goodput stays near the capacity: the requests that arrive when the
queue is short are served within their limits, the ones that would miss are
refused at the head and do not consume capacity, and the measured goodput at
1.3 times saturation is a substantial fraction of the saturation throughput
rather than zero. The shed fraction rises with the offered load, because more
requests arrive than can be served; the goodput and the shed fraction are read
together. One subtlety: a request with no output limit and a generous first
token limit (the batch class of the priority policy below) is never shed by an
objective it does not have; the priority policy must handle it, and the
interaction is why the notebook measures shedding, priorities and fairness as
separate arms.

### Preemption: Recompute or Swap <a id="overload-preempt" name="overload-preempt"></a>

Shedding refuses work that has not started; **preemption** pauses work that has
started. When a running request cannot get a block from the paged allocator —
the cache is full of other requests' blocks and a new prefill chunk or a
decode row needs another block — or when a higher-priority request arrives and
the batch is at its slot limit, the scheduler must pause one running request
rather than fail. The five invariants of
[Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv)
say what pausing may not do: a running request's blocks are referenced by its
table, so pausing it means removing its table entries and releasing its blocks
to the free list (by recompute) or moving the blocks out of the pool (by swap),
and resuming it must put its tokens back at the same logical positions with
the same values. Which request to pause is a policy choice with three named
candidates: the **most recent** request (the last admitted, which has the least
invested work), the **lowest-priority** request (the batch class under the
priority policy below), or the **largest cache** request (freeing the most
blocks per preemption); the notebook's scheduler makes the choice a parameter
and the preemption count reports how often it fires.

**Recompute** pauses a request by freeing its blocks and requeuing it with its
generated tokens appended to its prompt. The request had a prompt of $n\_0$
tokens and has generated $g$ tokens, so its cached state is those $n\_0 + g$
tokens; freeing the blocks loses that state, and when the request is resumed
its prompt is the original prompt followed by the $g$ generated tokens, which
it must prefill again before generating token $g + 1$. The output tokens are
kept, so the request's text continues from the same place; the cost is the
recomputation of the $n\_0 + g$ tokens' prefill, about $n \cdot 2 N / P\_
\text{eff}$ seconds for $n = n\_0 + g$ cached tokens at the fitted prefill
rate. The sampling randomness must be tied to `(request, position)` with a
per-request generator, as
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)
requires, or the resumed request would draw different tokens than an
uninterrupted run; with the tie, preemption changes timing and not outputs.

**Swap** pauses a request by moving its blocks out of the GPU pool to pinned
host memory and moving them back when it resumes. The request's $n$ cached
tokens hold $n k\_{\text{KV}}$ bytes; the move out reads the blocks and writes
the host buffer and the move back reads the host buffer and writes the blocks,
so the round trip costs $2 n k\_{\text{KV}} / \beta\_\text{link}$ seconds at the
host link's bandwidth $\beta\_\text{link}$, plus a fixed per-transfer latency
for the copies and the stream synchronizations. `d2l.swap_blocks(paged_kv,
seq_id, direction)` is the operation: it allocates a pinned host buffer, copies
the sequence's blocks out, frees the GPU blocks and keeps the sequence's table
in a host-side list; on the way back it allocates the same number of GPU
blocks, copies each block to the same logical block index, and rebuilds the
table. The allocator's `truncate` and `adopt_prefix` operations are what the
resumed sequence uses, and a test under 12.3's `det_mode` checks that the
resumed request's logits equal an uninterrupted run's at every position it
regenerates — the same bitwise contract as the ragged step's
[Deterministic and Batch-Invariant Inference](24_chapter_lm-12-inference-03-deterministic-and-batch-invariant-inference.md#sec_lm_deterministic_inference)
claim. The choice between recompute and swap is the break-even derived in
[Recompute against Swap: The Break-Even](#overload-derivation): swap wins when
the link is faster than $k\_{\text{KV}} P\_\text{eff} / N$, recompute wins
below it, and for Qwen3-0.6B the break-even sits near a PCIe host link's
bandwidth so the two tie within the measurement spread.

Preemption is counted and reported as part of the scheduler's behavior. The
notebook's metrics are the preemption count, the swapped-block bytes, the
recomputation time, and the resumed requests' outputs against the uninterrupted
arm. A preemption policy that fires often enough to hold the cache below its
limit is doing its job; a policy that preempts a request and swaps it back
within a few steps has paid two transfers for nothing and the count and the
swap timings show it. The `ContinuousScheduler` gains the `preempt` argument
with values `'recompute'` and `'swap'` and the policy's choice of which request
to pause; the same scheduler steps the three policies below.

The mechanics of a swap through the allocator's interface are worth
spelling out because the invariants are checked at each step. On the way out,
`swap_blocks(paged_kv, seq_id, 'out')` reads the sequence's blocks from the
GPU pool into a pinned host buffer in logical block order, calls the
allocator's `truncate` to drop the sequence's table entries and return the
blocks to the free list, and stores the host buffer with the sequence's
length and position; the request's row leaves the step batch and its slot is
free. On the way back, `'in'` allocates a fresh table of the same length from
the free list, copies each host block into the same logical index of the
pool, installs the table through `adopt_prefix`, and puts the request back in
the waiting queue or directly into the next step's decode rows at its
saved position. `copy_slot` and `adopt_prefix` move no cache bytes on the
GPU, so the only GPU traffic is the host copy in each direction; the copies
run on a separate stream so the rest of the batch can overlap them, and the
synchronization that joins them is the fixed latency of the measured round
trip. A recompute preemption is simpler and more destructive: the table is
truncated to empty, the request's prompt becomes its original prompt plus
its generated tokens, and it waits in the queue for its next chunk under the
same chunked budget, so its recovery cost is paid in prefill tokens across
the steps that admit it rather than as one transfer.

### Priorities and Deadlines <a id="overload-priority" name="overload-priority"></a>

A realistic overloaded server has two kinds of work. An **interactive** class
has a tight objective — a short time to first token and a short time per output
token — and a **batch** class has no tight objective (a long or zero limit) and
is willing to wait. Under first come first served the batch requests occupy
slots and cache for as long as their long outputs take, and the interactive
requests wait behind them past their limits; the scheduler's priority tool is
to order the work by **deadline**: the interactive request's deadline is its
arrival time plus its time to first token limit, while the batch request has no
deadline or a very late one. **Earliest-deadline-first** (EDF) serves the
runnable request with the earliest deadline and, when the batch is full and an
interactive request with an earlier deadline arrives, **preempts** a batch
request to make room — recomputing or swapping its cache by the mechanism
above. EDF is optimal for a single resource with preemption when deadlines are
the objective, which is the theoretical reason the notebook uses it as the
priority arm.

Starvation is the failure mode the objective ordering creates. If interactive
requests arrive continuously with tight deadlines, every batch request has a
later deadline than every new interactive one, so the batch class never runs
— it starves — and the goodput of the batch class is zero. **Aging** bounds
the starvation: a waiting request's effective priority improves with the time
it has waited, or equivalently its effective deadline is pulled earlier by an
aging term proportional to its wait, so after a bounded wait a batch request's
effective deadline precedes the interactive requests' and it runs. The aging
parameter is the knob: too small and the batch class starves, too large and
the interactive class's tail suffers because aged batch requests preempt
interactive ones. The notebook measures the aging parameter against the batch
class's maximum wait and the interactive class's tail time to first token — the
claim is that EDF keeps the interactive class within its objective at the
batch class's expense and that aging bounds the batch class's maximum wait,
both measured — and the exercise sweeps the aging parameter on the same pair
of axes.

The deadline order has a standard exchange proof which is worth one
paragraph because it says what the policy's assumption is. With one resource
and preemption, suppose a schedule meets all deadlines and has an inversion:
a request $A$ with a later deadline runs while a runnable request $B$ with an
earlier deadline waits. Move $B$ into the slot $A$ occupied and $A$ to where
$B$ would have run; $B$ finishes no later than before (its new slot is earlier
or equal), and $A$ finishes where $B$ did, which is before $B$'s deadline and
hence before $A$'s later deadline. Repeating removes all inversions, so
earliest-deadline-first is feasible whenever any preemptive schedule is. The
assumptions are what the engine breaks: several requests run at once in a
step, the token budget bounds the work per step rather than a unit-rate
machine, and preemption carries the recompute or swap cost, so the theorem is
a guide rather than a guarantee. Aging can be written as an effective
deadline $D^{\text{eff}} = \text{arrival} + \text{slo} - a \cdot
\text{wait}$ with aging weight $a \ge 0$ (equivalently a priority boost
proportional to wait); large $a$ makes an old batch request overtake new
interactive ones, small $a$ lets the batch class starve, and the parameter
swept in the exercise is that $a$ against the batch maximum wait and the
interactive tail.

The interaction with preemption is the part that makes the priority policy a
scheduler rather than a sort. Preempting a batch request to admit an
interactive one frees a slot and its blocks; resuming the batch request later
pays the recompute or swap cost; if interactive arrivals are frequent enough,
the batch request is preempted and resumed repeatedly and its progress per
unit of wall time collapses even under aging. The notebook's preemption count
and per-class tail latencies are read together for this reason, and the
sampling tie to `(request, position)` is what keeps the resumed batch request's
outputs equal to the uninterrupted run's while its timing changes.

### Fairness across Tenants <a id="overload-fair" name="overload-fair"></a>

The requests of an overloaded server can also belong to different tenants, and
first come first served is not fair among them in any sense a tenant can plan
against. A tenant whose arrival process is bursty — the code trace's arrival
pattern in the notebook — sends a burst of requests that fills the queue; the
steady tenant's requests arrive behind the burst and wait, and the capacity the
steady tenant gets is the residual after the burst. Formally, under first come
first served and two tenants offering rates $\lambda\_1$ and $\lambda\_2$ to a
capacity $\mu$, each tenant's share of served requests is proportional to its
offered demand, $\lambda\_i / (\lambda\_1 + \lambda\_2)$ of $\mu$, regardless of
which tenant is which or what each was promised. **A weighted fair queue over
tokens** replaces that proportional-to-demand share with a share bounded by
the tenant's weight.

The book's fair queue is the **virtual token counter** (VTC) of the fairness
paper. Each tenant $j$ has a counter $V\_j$, and the scheduler serves the
tenant with the smallest counter among those with waiting work; when the
tenant is served, its counter is charged the tokens of the work served — the
prompt tokens and the output tokens, at the rates the notebook states, with
output tokens charged more heavily than prompt tokens in the paper's weighting.
The counter is the tenant's cumulative service priced by tokens, and serving
the smallest counter is weighted fair queueing's rule: a tenant that has
received less service per unit weight has a smaller counter and is served
next. The charge per prompt token and per output token differ because a
request's cost to the server is not uniform over its tokens — a prompt token's
prefill is compute-bound and shared in a chunk, an output token's decode step
reads the whole weight and cache — and the notebook prints the weights it
charges with the fairness table so the shares can be recomputed. A tenant with
weight $w\_j$ and demand $\lambda\_j$ is guaranteed up to
$w\_j/\sum\_k w\_k \cdot \mu$ requests per second when its demand reaches that
share and its share is capped by its demand; capacity a tenant does not use
flows to the other tenants.

The counter's update rule makes the weighted share a line. Let tenant $j$
have weight $w_j$ and let one of its requests consume $c = w_{\text{in}} p
+ w_{\text{out}} o$ charged units for $p$ prompt and $o$ output tokens, with
the notebook's stated $w_{\text{in}}$ and $w_{\text{out}}$. The virtual
token counter $V_j$ is advanced by $c / w_j$ when the tenant is served, and
the scheduler always serves the waiting tenant with the smallest $V_j$ (the
counters are compared after adding the request's charge, as in weighted fair
queueing's virtual finish time). Two tenants with equal weights and equal
token charges advance equally per token, so the one that has received less
service is served next; a tenant with weight 3 advances three times more
slowly and receives three times the tokens before the counters meet. The
division by $w_j$ is what makes the guarantee $w_j / \sum_k w_k \cdot \mu$
of the capacity: the counter is service normalized by entitlement. The token
rates $w_{\text{in}} \lt w_{\text{out}}$ reflect the different cost of a
prompt token and an output token to the server; the notebook prints the two
weights with its fairness table so a reader can recompute every share.

Two tenants and a capacity make the contrast numeric; the derivation is in
[The Fair Queue's Shares](#overload-shares). With a capacity of 6 requests per
second and tenants offering 10 and 1 requests per second, first come first
served gives the heavy tenant $6 \times 10/11 = 5.45$ and the steady tenant
$6 \times 1/11 = 0.55$, so the steady tenant loses 45% of its requests even
though its demand is well inside the capacity. An equal-weight fair queue
gives each tenant up to half the capacity, 3 requests per second; the steady
tenant's demand of 1 is wholly within its share, and the unused 2 returns to
the heavy tenant, which serves 5 — the steady tenant's 1 request per second is
served in full and the heavy tenant absorbs the rest. The weighted version
with weights 3:1 gives the heavy tenant a cap of 4.5 and the steady tenant 1.5;
the steady tenant still serves its 1 and the heavy tenant takes 5. The
difference between the two congestion-control schemes is the isolation: under
first come first served the steady tenant's share falls as the bursty tenant's
demand rises, while under the fair queue a tenant inside its weighted share is
isolated from the other's demand. The cost is efficiency's: the fair queue's
order may leave the GPU less than full when the smallest-counter tenant's next
request does not fit the token budget or is waiting on its own arrival, and
the section's fairness claim is measured beside the goodput curve so the
isolation is not read without its cost.

### Overload across Replicas <a id="overload-migration" name="overload-migration"></a>

One paragraph places the same problem at the cluster's scale. A fleet of
engine replicas can be unevenly loaded — a bursty tenant's requests land on one
replica while another idles — and the cluster-level form of preemption is
**migration**: a running request on the overloaded replica is paused, its cache
is moved to a less loaded replica, and it resumes there, the Llumnix idea. The
transfer cost is the same $2 n k\_{\text{KV}} / \beta\_\text{link}$ accounting
of the swap break-even with the inter-replica link's bandwidth in place of the
host link, and the request's resume uses the same table-at-the-same-positions
invariant as swap. The migration is a cluster scheduler's preemption decision
with the request's priority and the replicas' loads as inputs; the transfer
itself and the routing of new requests to replicas are the offline store,
prefix-aware router and disaggregated pools of
[KV-Cache Offload, Stores and Prefix-Aware Routing](24_chapter_lm-13-serving-06-kv-cache-offload-stores-and-prefix-aware-routing.md#sec_lm_kv_stores)
and [Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation),
and the exercise asks for the two-replica migration measurement.

### What the Notebook Measures <a id="overload-notebook" name="overload-notebook"></a>

The notebook asks which admission, preemption and fairness policy keeps goodput
under overload and gives each tenant its share. The model is Qwen3-0.6B on
`PagedKV` of [Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv)
with 13.2's chunked scheduler; the trace is the clipped Azure conversation
trace split into two tenants, one bursty using the code trace's arrival
pattern and one steady; the loads run from 0.8 to 1.6 times saturation, with
five simulator seeds and three live loads. The policies are first come first
served; shedding at the objective; earliest deadline first with two classes and
preemption of the batch class; and the virtual token counter across the two
tenants — each with recompute or swap as the preemption mechanism. The
opening cell is the first-come-first-served arm at 1.3 times saturation: the
queue grows without bound, the tail time to first token grows with the run's
length, goodput is zero and throughput is at its maximum.

The policies share the scheduler of
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching):
`d2l.ContinuousScheduler` gains the `policy` values `'edf'` and `'vtc'`, the
`preempt` argument with values `'recompute'` and `'swap'`, and the choice of
which running request to pause; `d2l.shed_at_slo` is the shedding test at the
head of the waiting queue and `d2l.VirtualTokenCounter` holds the per-tenant
counters and weights. The swap cell measures `d2l.swap_blocks` moving a
request's blocks to pinned host memory and back: round-trip time against
prefix length 64 to 4,096 and against the recompute time, with the break-even
from the derivation using 13.2's fitted $P\_\text{eff}$ and the hardware
chapter's measured host bandwidth — pinned memory on the build box and the
committed A100 host-bandwidth row, both printed next to the break-even. The
metrics are goodput, shed fraction, preemption count, per-tenant share of
served tokens, per-class tail time to first token and maximum wait.

The claims that survive the noise are five. Without shedding, goodput falls to
zero past the knee while throughput stays high; with shedding it stays near
capacity — measured, with the direction from 13.1's queueing curve. Earliest
deadline first keeps the interactive class within its objective at the batch
class's expense, and aging bounds the batch class's maximum wait — measured.
The fair queue holds the steady tenant's share near its weight while first
come first served gives the bursty tenant most of the capacity — measured,
with the direction from [The Fair Queue's Shares](#overload-shares). For
Qwen3-0.6B, recompute and swap tie within the measurement spread, and the
derivation says why: its break-even link bandwidth sits at the host link's
bandwidth. The reused pieces are `d2l.ContinuousScheduler` of 13.2,
`d2l.PagedKV` of 13.3, `d2l.SimExecutor` and `d2l.ServeStepModel` of 13.2,
`d2l.goodput` and `d2l.latency_report` of 13.1, and the hardware chapter's
host-link measurement.

<!-- Figure slot: fig_lm_overload_queue: a queue under three policies: who is served, paused, refused, with the tenant and class marked. -->
<!-- Figure slot: fig_lm_overload_goodput: goodput against offered load for the admission policies. -->
<!-- Figure slot: fig_lm_overload_fairness: per-tenant share and per-class tail time to first token against offered load. -->

### Recompute against Swap: The Break-Even <a id="overload-derivation" name="overload-derivation"></a>

The two preemption mechanisms differ only in the cost of restoring a paused
request's state, and the comparison is a per-token comparison that cancels the
request's length. Pausing a request with $n$ cached tokens costs, by **swap**,
the out-and-back transfer of its $n k\_{\text{KV}}$ bytes at the host link's
bandwidth $\beta\_\text{link}$:

$$T\_\text{swap} = \frac{2 n k\_{\text{KV}}}{\beta\_\text{link}},$$

and by **recompute**, the prefill of the $n$ tokens again at the fitted
prefill rate $P\_\text{eff}$:

$$T\_\text{recompute} = \frac{2 N n}{P\_\text{eff}},$$

where the prefill of one token costs $2 N / P\_\text{eff}$ seconds — the same
$2 N$ operations per token the ragged step counts, with the fitted effective
arithmetic rate of 13.2's `ServeStepModel`. Swap wins when
$T\_\text{swap} \lt T\_\text{recompute}$, which is

$$\frac{2 n k\_{\text{KV}}}{\beta\_\text{link}} \lt \frac{2 N n}{P\_\text{eff}}
\quad\Longleftrightarrow\quad
\beta\_\text{link} \gt \frac{k\_{\text{KV}} P\_\text{eff}}{N}.$$

The request's $n$ cancels: the break-even bandwidth
$\beta^\ast = k\_{\text{KV}} P\_\text{eff} / N$ depends on the model's cache
bytes per token, its parameter count and the fitted arithmetic rate, not on
how far a request got before it was paused. A model with a large cache and a
small arithmetic-to-parameter ratio — large $k\_{\text{KV}}$, small $N$ —
favors recompute; a model with many parameters per cache byte favors swap.
The fixed per-transfer latency $\alpha$ of the copy and the stream
synchronizations shifts the comparison for short prefixes: swap's cost is
really $\alpha + 2 n k\_{\text{KV}} / \beta\_\text{link}$ and recompute's is
$\alpha' + 2 N n / P\_\text{eff}$, so for small $n$ the fixed terms dominate
and the measured round-trip time is above the bandwidth prediction; the
exercise locates the crossing between the latency-dominated small-$n$ regime
and the bandwidth-dominated large-$n$ regime.

Writing the fixed terms makes the crossing explicit. Swap's round trip is
$\alpha + 2 n k_{\text{KV}} / \beta_{\text{link}}$ and recompute's is
$\alpha' + 2 N n / P_{\text{eff}}$, where $\alpha$ is the copy launch and
stream join of one swap and $\alpha'$ the launch and scheduling of the
requeued prefill; the two lines cross where
$n^\ast = (\alpha' - \alpha) / (2 k_{\text{KV}}/\beta_{\text{link}} - 2
N/P_{\text{eff}})$, and the measured round trip at small $n$ sits above the
asymptote $2 n k_{\text{KV}} / \beta_{\text{link}}$ by $\alpha$. On the build
box the fixed join is tens of microseconds, so for prefixes above a few
hundred tokens the bandwidth line is the comparison the break-even states;
below it the latency term dominates and the exercise locates the crossing.
The swap cell fits the two constants from the length sweep's ends and reports
the fitted $\alpha$ and $\beta_{\text{link}}$ beside the hard-coded
break-even, rather than assuming the nominal host bandwidth.

For Qwen3-0.6B the numbers are $k\_{\text{KV}} = 112$ KiB per token,
$N \approx 0.44 \times 10^9$ body parameters and $P\_\text{eff} \approx 80$
TFLOP/s from the fitted step model:

$$\beta^\ast = \frac{114{,}688 \times 80 \times 10^{12}}{0.44 \times 10^9}
= 20.9 \times 10^9\ \text{bytes/s} \approx 21\ \text{GB/s}.$$

A PCIe host link delivers about that bandwidth on the build box — the
hardware chapter's pinned-memory path and the committed A100 host-bandwidth row
are printed beside the break-even — so for the smallest model recompute and
swap tie within the measurement spread, which is the notebook's fourth claim
and the reason the model's choice is a tie rather than a verdict. For
Qwen3-30B-A3B the same formula with its cache bytes per token, its active
parameter count and the fitted rate gives a break-even near 6 GB/s: the host
link is several times faster than the break-even, so swap wins there. The
direction is the useful result — bigger models, whose arithmetic per cache
byte is larger, prefer moving the cache; small models, whose prefill is cheap
relative to the bytes, prefer recomputing — and the exact threshold is the
formula above. A Qwen3-8B-scale model's break-even and whether a PCIe link
wins it is the worked case below.

### The Fair Queue's Shares <a id="overload-shares" name="overload-shares"></a>

The fair queue's allocation is weighted max-min fairness over the tenants'
demands. Let tenant $j$ have weight $w\_j$, offered demand $\lambda\_j$ and
the capacity be $\mu$. The fair allocator gives each tenant its weighted share
$w\_j / \sum\_k w\_k \cdot \mu$ capped by its demand; the capacity a
tenant cannot use (its demand below its share) is redistributed to the tenants
that can use it in the same weighted proportion, and the process repeats until
the capacity is exhausted or every demand is met. With two tenants whose
combined demand exceeds the capacity, the allocation is the unique solution of
the two caps; with a tenant whose demand is inside its share, that tenant is
served in full and the other takes the remainder. The **virtual token
counter** implements this online: each tenant's counter is its cumulative
charged tokens minus its weighted entitlement, the scheduler serves the
smallest counter, and charging the served tokens at the tenant's weight makes
the counters equalize at the weighted-fair shares. The token charge is not a
request count because requests' token costs differ; the weights $w\_j$ and the
prompt-versus-output charge rates are the notebook's stated parameters.

Take capacity $\mu = 6$ requests per second, tenants offering $\lambda\_1 =
10$ and $\lambda\_2 = 1$ requests per second. **First come first served**
serves requests in arrival order; the two streams merge in proportion to their
rates, so tenant 1 gets $6 \times 10/11 = 5.45$ and tenant 2 gets $6 \times
1/11 = 0.55$ requests per second — tenant 2's 1 request per second is 45%
unserved even though the system has capacity past tenant 2's demand.
**Equal-weight fair queue** ($w\_1 = w\_2 = 1$): each tenant's weighted share
is $3$; tenant 2's demand of 1 is below its share, so it is served in full;
the unused capacity $3 - 1 = 2$ is redistributed to tenant 1, which gets
$\min(10, 3 + 2) = 5$; tenant 1's other 5 requests per second are refused or
shed, and tenant 2's share is 1 of 1, its whole demand. **Weights 3:1** for
tenant 1 against tenant 2: tenant 1's share is $3/4 \times 6 = 4.5$ and tenant
2's $1/4 \times 6 = 1.5$; tenant 2's demand of 1 is still below its share, so
tenant 2 is served in full and tenant 1 gets $\min(10, 4.5 + 0.5) = 5$; the
realized shares are the same $(5, 1)$ because tenant 2's demand did not rise,
but the guarantee differs — if tenant 2's demand were 2, the 3:1 weights give
it 1.5 and tenant 1 4.5, while equal weights would still give tenant 2 3 and
tenant 1 3. The weighted share matters when the lightweight tenant's demand
grows; the equal-weight case shows the isolation the fair queue buys at the
capacity's full utilization.

### Reading the Opening Cell <a id="overload-opening" name="overload-opening"></a>

The opening cell is the first-come-first-served arm at 1.3 times saturation, and
its three numbers are one queue. Let the server's saturation rate be $\mu = 10$
requests per second and the offered load $1.3\mu = 13$ requests per second;
the excess of 3 requests per second joins the waiting line every second. After
30 seconds of arrivals the backlog is $90$ requests, and Little's law puts the
mean wait at $90/10 = 9$ seconds and the tail at something longer; a request
arriving at the end of the run waits behind almost the whole backlog, while
the server's throughput stays at its maximum 10 requests per second. The
time-to-first-token limit is a fraction of a second at this trace's idle
latency, so every request past the first second is outside its limit: the
goodput is zero and the tail grows with the length of the run, exactly as the
queueing model of 13.1 predicts. Add shedding at the same load: every queue
longer than $\mu \times \text{slo\_ttft}$ — about 10 requests for a one-second
limit — has its oldest members shed, the queue stops growing, the 10 requests
per second that the server can carry arrive to a queue short enough to serve
inside their limits, and the goodput is about 10 requests per second while the
shed fraction is about $3/13 = 23\\%$ of arrivals. That is the section's
picture: the same GPU, the same trace, the same offered load, and a policy
that changes goodput from zero to the capacity at the price of a stated shed
fraction.

### Worked Cases: A 40-Request Queue and Swap against Recompute <a id="overload-worked" name="overload-worked"></a>

**A 40-request queue past its objective.** Take `slo_ttft = 1` s and a queue
of 40 waiting requests, each of which has already waited 1.5 s. A request's
time to first token is measured from its intended send time, so every one of
the 40 has already spent 1.5 s, past the 1 s limit, before its prefill starts:
serving any of them now produces a request that cannot be good, whatever the
server does. Shedding at the head removes all 40 — they are counted as shed
and as failed in goodput — and the next arrival finds an empty waiting queue
and meets its limit. Without shedding, the 40 stay ahead of the new arrival:
if serving a waiting request to its first token takes about 50 ms of step time
(a rough decode-step-plus-prefill-chunk figure at this trace's prompt lengths),
the new arrival waits behind 40 requests for about 2 s and misses its own 1 s
limit as well, so the queue's backlog propagates the failure to every arrival
behind it. The shed fraction here is 40 out of the 41 requests seen; the
goodput counts the new arrival good and the 40 bad, against zero good under
first come first served. The general rule the case shows: a request whose
elapsed wait exceeds `slo_ttft` is already bad, and shedding it at the head
removes the backlog the next arrival would otherwise inherit.

**Swap against recompute for Qwen3-8B.** A Qwen3-8B-class model has 36 layers,
eight key–value heads of width 128 and BF16 entries, so
$k\_{\text{KV}} = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456$ bytes
(144 KiB) per token; take $N \approx 8.2 \times 10^9$ parameters and the
fitted $P\_\text{eff} \approx 80$ TFLOP/s. The break-even bandwidth is
$\beta^\ast = 147{,}456 \times 80 \times 10^{12} / (8.2 \times 10^9) \approx
1.44 \times 10^9$ bytes/s, about 1.4 GB/s. A PCIe host link at the committed
A100 row's tens of GB/s is more than an order of magnitude above the
break-even, so **swap wins** for this model: moving the cache out and back is
far cheaper than recomputing its prefill. The same formula with Qwen3-0.6B's
numbers gave 21 GB/s, right at the host link, so the smallest model is the
tie and the 8B model is firmly in swap's regime — the direction "larger
models prefer swap" is the one the formula predicts.

**The break-evens of the three models.** The same formula placed beside
the host link's bandwidth sorts the models: for Qwen3-0.6B the break-even is
about 21 GB/s, right at the PCIe host link, so recompute and swap tie within
the measurement spread; for Qwen3-30B-A3B, with its cache bytes per token and
active parameter count and the fitted rate, the break-even is near 6 GB/s,
so the host link is several times above it and swap wins; for Qwen3-8B the
break-even is about 1.4 GB/s, well below the link. The ordering is the ratio
$k_{\text{KV}} P_{\text{eff}} / N$: a model with many parameters per cache
byte prefers moving the cache, and the small model's cheap prefill makes
recompute competitive. A server with several model families on one host
would set each model's preemption mechanism from this formula and print the
break-even beside its link, not from a single cluster-wide default.

**One long request's round trip.** For Qwen3-0.6B, a 4,096-token cached
request holds $4{,}096 \times 114{,}688 = 469.8$ MB. At a 25 GB/s host link
the swap round trip is $2 \times 469.8\\,\text{MB} / 25\\,\text{GB/s} \approx
37.6$ ms, while recompute at $P\_\text{eff} = 80$ TFLOP/s is
$2 \times 0.44 \times 10^9 \times 4{,}096 / 80 \times 10^{12} \approx 45.1$
ms. The two are within 20%, the tie the claim states; at 64 tokens the fixed
per-transfer latency dominates and the measured round trip sits above the
bandwidth prediction, which is the exercise's crossing between the latency-
dominated and bandwidth-dominated regimes.

### The Evaluation Protocol and Artifacts <a id="overload-protocol" name="overload-protocol"></a>

Every policy row is produced under one protocol. The host, GPU, driver and
library versions, Qwen3-0.6B, the `PagedKV` store at $B = 16$ and 13.2's
chunked scheduler, the clipped Azure conversation trace split into two tenants
(the bursty tenant's arrivals from the code trace's pattern, the steady
tenant's from the clipped conversation trace), the loads from 0.8 to 1.6 times
saturation, the five simulator seeds and the three live loads are printed at
the top of the notebook and recorded in the artifact. The policy arms —
first come first served, shedding at the objective, earliest deadline first
with the interactive and batch classes and preemption of the batch class, and
the virtual token counter with its stated weights — share the scheduler and
the trace; the shedding arm's `slo_ttft` and the class objectives are the
section's scaled objectives of 13.1, recorded with each row.

The preemption mechanism is a parameter, not an arm's secret. The reconstructed
logits of a preempted-then-resumed request are compared with an uninterrupted
run under `d2l.det_mode` at every generated position, bitwise or with the
first differing operation named; a request whose sampling randomness is tied
to `(request, position)` must produce equal token ids to the uninterrupted
run. The swap cell uses pinned host memory on the build box and the committed
A100 host-bandwidth row; both numbers are printed next to the derived
break-even, and the cell measures round-trip time against prefix length 64 to
4,096 and against the recompute time on the same lengths. The fixed latency
and the bandwidth are fitted from the two ends of that length sweep, so the
latency-dominated point and the bandwidth-dominated point are reported
separately.

The artifacts are the 13.5 rows of `lm-serving-curves-t1` — one row per
policy, load, seed and class or tenant with goodput, shed fraction, preemption
count, per-tenant share, per-class tail time to first token and maximum wait
— and the swap timings with the pinned-memory and A100 host-bandwidth rows
and the fitted latency and bandwidth. The live points are compared with the
simulator's bands at the same loads, with a live point outside the seed band
widened by 15% flagged; the simulator's five seeds per load carry the band and
the three live loads per policy carry the calibration. A policy's goodput is
reported only beside its shed fraction and its maximum wait, so a policy
cannot look good by refusing all its work; a fair-queue share is reported
only beside the maximum wait and the goodput, so isolation is not read without
its efficiency cost.

### Related Methods and Contrasts <a id="overload-relations" name="overload-relations"></a>

The section's policies are the serving adaptations of classical scheduling and
fair-queueing theory. **Virtual token counter** and its fairness claim are the
fairness paper's: fairness measured over tokens served across tenants, with
the counter charged for prompt and output tokens and the weights the notebook
states. **Llumnix** gives the migration and priority across replicas that the
replica paragraph restates as the cluster-level preemption, with the transfer
cost of 13.6. **Sarathi-Serve** gives scheduling under time-to-first-token
objectives — the chunked prefill budget and its stall rate — and this section
adds the shedding, preemption and fairness layers over the same engine;
**PagedAttention** gives preemption by recompute or swap in the original
engine, and the allocator's blocks are the units the swap moves. Harchol-Balter
gives the priority-queue and fairness background — the M/G/1 priority queues,
the head-of-line effect and the work-conserving idea — for the queueing side
of overload; **Inside vLLM** and the
[vLLM V1 scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
give the production loop where preemption and priorities live.

The rest of the chapter is the policies' neighbours. The queueing model of
13.1 — the wait growing as $1/(1 - \rho)$ and the goodput collapsing past the
knee — is what shedding and priority answer; the chunked scheduler and its
token budget are
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)'s;
the blocks a swap moves and the allocator's `truncate` and `adopt_prefix` are
[Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv)'s;
the swap's link and the tiers beyond the host are the hardware chapter's
[Memory and Storage Tiers](24_chapter_lm-05-hardware.md#subsec_lm_hw_tier_ladder)
and [Link Measurements](24_chapter_lm-05-hardware.md#subsec_lm_hw_measure_links);
the store that holds swapped blocks and the router that migrates requests are
[KV-Cache Offload, Stores and Prefix-Aware Routing](24_chapter_lm-13-serving-06-kv-cache-offload-stores-and-prefix-aware-routing.md#sec_lm_kv_stores);
the disaggregated pools and the hand-off of a prefilled request are
[Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation);
the batch-invariance contract behind the resumed request's equal logits is
[Deterministic and Batch-Invariant Inference](24_chapter_lm-12-inference-03-deterministic-and-batch-invariant-inference.md#sec_lm_deterministic_inference);
and Smola's efficiency notes give the copy-against-recompute framing of the
break-even. The appendix's
[Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
is where the client's view of a refusal and the serving landscape belong.

### Limits of the Evidence <a id="overload-limits" name="overload-limits"></a>

The evidence is one model, one host, two tenants and a small set of policies.
The model is Qwen3-0.6B, whose recompute and swap tie at the host link's
bandwidth, so the swap arm's measurement spread covers both mechanisms and the
verdict for larger models rests on the derivation and the Qwen3-8B exercise
rather than on a large-model run; a model in swap's regime would show a wider
separation. The host is one build box whose pinned host memory and committed
A100 host-bandwidth row are the two link numbers; another machine's link moves
the break-even's tie, and the fixed per-transfer latency is the box's. The
trace is the clipped Azure conversation trace split into two tenants with one
bursty and one steady pattern; a fleet of many tenants with heterogeneous
objectives and token mixes is beyond the two-tenant arm, and the weights the
virtual token counter charges are the notebook's stated choice.

The priorities' two classes are the simplest case; more classes, deadlines
per request rather than per class, and the interaction of shedding with the
batch class (a class with no objective is not shed by an objective it does not
have, leaving the priority policy to handle it) are exercised only at the
two-class level. The fairness arm's goodput cost is measured on the same
trace and the same two tenants; the isolation-versus-efficiency trade at more
tenants is not swept. The migration paragraph names Llumnix's mechanism and
leaves the measurement to the open exercise and the cluster to 13.6 and 13.8;
no cluster is built here. The backend's shedding responses and backpressure
are described at the policy level, not measured as HTTP behaviors; the shed
fraction is the server's counter. Finally, the live measurements are three
loads per policy and the simulator's five seeds per load carry the bands; a
live point outside the band widened by 15% is flagged rather than explained,
and the aging and weight sweeps belong to the exercises.

### Open Questions <a id="overload-open" name="overload-open"></a>

**Fairness with many tenants and token weights.** Two tenants and two weights
show the isolation the virtual token counter buys; a production fleet has many
tenants with different prompt and output mixes, different objectives and
different token charges. How the counter's prompt and output weights should be
set so that equal weight means equal resource cost across a mix of prefill-heavy
and decode-heavy tenants, how many tenants a single counter can schedule
without dominating the step's CPU time, and whether fairness should be
measured over tokens, requests or good requests are open; the section states
its weights and leaves the calibration to a multi-tenant trace.

**Predicting the wait for shedding and priorities.** Shedding uses the elapsed
wait against the objective, and earliest-deadline-first uses the deadline; both
would be sharper with a prediction of the remaining wait under the current
batch and token budget. A scheduler that forecasts each waiting request's
time to first token from the fitted step model and the queue ahead could shed
before the objective is missed, not after, and could order by predicted
slack rather than by arrival deadline. The forecast's error under chunked
prefill and preemption, and its cost on the critical path, are not measured.

**Which request to pause and what it costs.** The three candidates — most
recent, lowest priority, largest cache — are named and parameterized, not
compared in the notebook's claims. A policy that chooses by the request's
remaining tokens, its class, its cache size and the swap-versus-recompute cost
of each candidate could reduce preemption's total cost; the interaction of
repeated preemption and aging (a batch request preempted and resumed many
times makes little progress) is the hardness the sooner-measured maximum wait
only bounds.

**Swap, offload and the tiers.** The break-even is a two-mechanism comparison
between recompute and moving blocks to pinned host memory; the store tiers of
13.6 — NVMe, remote memory and the network — add more bandwidth points on the
same line and the possibility of a paused request living in a lower tier for a
long time. How a preempted request's tier should be chosen, whether it should
be promoted back before its resume or recomputed from a cheaper tier, and the
queueing of transfers against decode steps are the next section's questions.

**Migration and cluster-level preemption.** Llumnix's migration is named with
13.6's transfer cost and the open exercise builds the two-replica arm; the
cluster scheduler that decides which request to migrate where, keeps the
migrations from thrashing, and trades migration bandwidth against the
replica's goodput is not implemented. The routing and disaggregation sections
give the movement and the pools; the global scheduling policy over them is
open.

### A Checklist for Overload <a id="overload-checklist" name="overload-checklist"></a>

1. **Count goodput, not throughput**: a request meets both limits or it is
   bad; report the goodput, the shed fraction and the maximum wait beside
   every policy row, so a policy cannot look good by refusing all its work.
2. **Shed at the head of the queue, by elapsed time against the objective**:
   a request already past its `slo_ttft` cannot be good; drop it before
   admitting others, count it as shed and failed, and state that shedding is
   the server's scheduling feature, not the client's timeout.
3. **Keep preemption's state contract**: freeing blocks and requeuing with
   the generated tokens appended (recompute) or moving blocks to pinned host
   memory and back (swap) must restore the same logical positions and values;
   test the resumed request's logits against an uninterrupted run under
   `det_mode`.
4. **Tie sampling to `(request, position)`** with a per-request generator so
   preemption changes timing and not outputs; state the tie with the
   preemption claim.
5. **Choose the pause candidate and the mechanism explicitly**: most recent,
   lowest priority or largest cache for the victim; recompute or swap by the
   break-even $\beta^\ast = k\_{\text{KV}} P\_\text{eff}/N$ against the host
   link's measured bandwidth; print the pinned-memory and A100 rows next to
   the break-even and fit the fixed latency from the small-prefix end.
6. **Give each class a deadline and age the batch class**: earliest deadline
   first with preemption of the batch class for the interactive objective, and
   an aging term so the batch class's maximum wait is bounded; measure the
   aging parameter against both the batch class's maximum wait and the
   interactive class's tail time to first token.
7. **Implement the fair queue over tokens with stated weights**: a virtual
   token counter per tenant, serve the smallest counter, charge prompt and
   output tokens at the stated rates; report the per-tenant share beside the
   maximum wait and the goodput, and compare with first come first served on
   the same trace.
8. **Report the share as weighted max-min**: a tenant gets up to its weighted
   share capped by its demand, unused capacity flows to the others; check the
   two-tenant examples (10 and 1 requests per second at capacity 6) against
   the measured shares.
9. **Keep the swap and recompute costs as measured, not assumed**: round-trip
   time against prefix length 64 to 4,096 and against the recompute time on
   the same lengths; separate the latency-dominated and bandwidth-dominated
   regimes and locate the crossing.
10. **Flag live points outside the simulator's seed band widened by 15%**,
    report the five simulator seeds and three live loads, and keep the
    preemption count and swap bytes with the goodput row.

### What the Section Establishes <a id="overload-closing" name="overload-closing"></a>

Past saturation the throughput is capacity while the goodput is zero, because
the wait grows with the run's length; the scheduler, not the hardware, decides
who is served, who is paused and who is refused. A request already past its
time to first token objective cannot be good, so shedding at the head of the
queue frees capacity for the requests that can still meet theirs, and the
goodput curve with shedding stays near capacity where the curve without it is
zero. Preemption pauses a running request when a block or a slot is needed:
recompute frees the blocks and requeues with the generated tokens appended
(cost $2 N n / P\_\text{eff}$), swap moves the blocks to pinned host memory and
back (cost $2 n k\_{\text{KV}} / \beta\_\text{link}$), and swap wins above the
break-even $\beta^\ast = k\_{\text{KV}} P\_\text{eff}/N$ — 21 GB/s for
Qwen3-0.6B, a tie with the host link; near 6 GB/s for Qwen3-30B-A3B and about
1.4 GB/s for Qwen3-8B, so larger models prefer swap. Two classes under
earliest-deadline-first with preemption of the batch class keep the
interactive class inside its objective, and aging bounds the batch class's
maximum wait; the virtual token counter's weighted fair queue isolates a
tenant inside its share where first come first served gives a bursty tenant
most of the capacity (5.45 against 0.55 at capacity 6, against 5 against 1
under the fair queue). The notebook measures the four policies and the two
preemption mechanisms on Qwen3-0.6B with the clipped Azure trace, the swap
break-even on the build box's pinned memory and the committed A100 host row,
and the resumed requests' logits against uninterrupted runs; the paused
request's cache beyond the host is the store and routing problem of 13.6.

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

The section makes four kinds of statements. The **identities and derivations**
— the shedding rule (a request past its elapsed time to first token cannot be
good), the preemption costs $T\_\text{swap} = 2 n k\_{\text{KV}} / \beta\_
\text{link}$ and $T\_\text{recompute} = 2 N n / P\_\text{eff}$ with the
break-even $\beta^\ast = k\_{\text{KV}} P\_\text{eff}/N$ and its values 21
GB/s, 6 GB/s and 1.4 GB/s, the weighted max-min shares (5.45 against 0.55
under first come first served, 5 against 1 under the fair queue at capacity
6), and the aging bound on the batch class — are derivations, and the worked
cases check them on numbers small enough to recompute. The **implementation
checks** — the resumed request's logits equal to an uninterrupted run's under
`det_mode`, the sampling tie to `(request, position)`, the swap's
same-logical-positions invariant via `truncate` and `adopt_prefix`, and the
scheduler's preemption and shed counters — are exact where they can be and
fail loudly. The **model claims** — goodput falling to zero past the knee
without shedding and staying near capacity with it, earliest-deadline-first
keeping the interactive class within its objective at the batch class's
expense with aging bounding the batch class's maximum wait, the fair queue
holding the steady tenant's share near its weight while first come first served
gives the bursty tenant most of the capacity, and recompute and swap tying
within the measurement spread for Qwen3-0.6B — are measured on Qwen3-0.6B with
the clipped Azure trace under the stated protocol, with the direction from
13.1's curve and the derivation, and with the swap timings and host-bandwidth
rows printed beside the break-even. The **directions from the literature** —
the virtual token counter of the fairness paper, Llumnix's migration, the
priority scheduling of Sarathi-Serve, and PagedAttention's preemption by
recompute or swap — are stated where the section's measurement agrees; the
magnitudes are the notebook's and the host's.

### Summary <a id="summary-5" name="summary-5"></a>

- Past saturation throughput is capacity while goodput falls to zero as the
  wait grows with the run's length; the policy, not the hardware, sets goodput
  and fairness from there.
- A request whose elapsed wait already exceeds its `slo_ttft` cannot be good;
  shedding it at the head of the queue frees capacity for the requests that
  can still meet their objectives, and with shedding goodput stays near
  capacity; shedding is a scheduling feature, not a client timeout, and
  backpressure is its admission-boundary form.
- Preemption pauses a running request when a block or slot is needed:
  recompute frees blocks and requeues with generated tokens appended (cost
  $2 N n / P\_\text{eff}$), swap moves blocks to pinned host memory and back
  (cost $2 n k\_{\text{KV}} / \beta\_\text{link}$); swap wins when
  $\beta\_\text{link} \gt k\_{\text{KV}} P\_\text{eff}/N$ — 21 GB/s for
  Qwen3-0.6B (a tie with the host link), near 6 GB/s for Qwen3-30B-A3B, about
  1.4 GB/s for Qwen3-8B (swap wins).
- Two classes under earliest-deadline-first with preemption of the batch class
  keep the interactive class within its objective at the batch class's
  expense; aging bounds the batch class's maximum wait; sampling tied to
  `(request, position)` keeps resumed outputs equal to uninterrupted runs.
- The virtual token counter's weighted fair queue isolates tenants inside
  their weighted shares, charging prompt and output tokens at stated rates:
  with capacity 6 requests per second and demands 10 and 1, first come first
  served gives 5.45 and 0.55, the fair queue gives 5 and 1 (the steady tenant
  in full); with weights 3:1 the realized shares stay 5 and 1 while the
  guarantee changes if the steady demand grows.
- Migration of a running request's cache to a less loaded replica (Llumnix)
  is the cluster-level form of preemption with the same transfer cost; the
  store, router and disaggregated pools are 13.6 and 13.8.
- The notebook compares first come first served, shedding, earliest-deadline-
  first with two classes and the virtual token counter on Qwen3-0.6B with the
  clipped Azure trace split into bursty and steady tenants over 0.8 to 1.6
  times saturation, five simulator seeds and three live loads, with the swap
  cell over prefix lengths 64 to 4,096.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(check) A 40-request queue.** With `slo_ttft = 1` s and a queue of 40
   requests waiting 1.5 s each, what does shedding remove and what does the
   next arrival see? Compare the goodput with and without shedding.
1. **(derive) The break-even for Qwen3-8B.** Derive the break-even link
   bandwidth for swap against recompute,
   $\beta^\ast = k\_{\text{KV}} P\_\text{eff}/N$, and evaluate it for
   Qwen3-8B (36 layers, eight key–value heads of width 128, BF16, $N \approx
   8.2 \times 10^9$, $P\_\text{eff} \approx 80$ TFLOP/s); say whether a PCIe
   host link wins.
1. **(derive) The fair queue's shares.** Derive the fair-queue shares of two
   tenants with weights 1 and 1 and demands 10 and 1 requests per second at
   capacity 6, and with weights 3 and 1; compare with first come first served.
1. **(measure) The aging parameter.** Measure the aging parameter against the
   batch class's maximum wait and the interactive class's tail time to first
   token at a fixed overload, and find the value where both are bounded.
1. **(measure) The swap cell's two regimes.** Measure the swap cell at prefix
   lengths where latency dominates (small $n$) and where bandwidth does (large
   $n$), fitting the fixed latency and the bandwidth and locating the crossing.
1. **(open) Migrate a running request.** Migrate a running request between two
   engine replicas on one GPU (the Llumnix idea) with 13.6's transfer and report
   the goodput gain under a bursty tenant.
1. **(check) Preemption's output contract.** Explain why preemption by
   recompute changes timing and not outputs only when sampling randomness is
   tied to `(request, position)`, and what test under `det_mode` checks
   it.
1. **(check) One long request's round trip.** For Qwen3-0.6B at a 25 GB/s
   host link, compute the swap round trip and the recompute time for a
   4,096-token cached request ($k\_{\text{KV}} = 114{,}688$ bytes,
   $N \approx 0.44 \times 10^9$, $P\_\text{eff} = 80$ TFLOP/s) and say which
   wins and by how much.
