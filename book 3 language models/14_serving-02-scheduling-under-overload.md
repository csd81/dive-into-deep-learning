# Serving Systems — Part 2 of 3

Part 2 of 3 of [Serving Systems](14_serving.md).

## Scheduling under Overload <a id="sec_lm_overload_scheduling" name="sec_lm_overload_scheduling"></a>

The reader offers 30.2's engine 1.3 times its saturation rate. The opening cell
prints a queue that grows without bound, a tail time to first token that grows
with the length of the run, and a goodput of zero, while throughput is at its
maximum. The throughput says the GPU never idles; the goodput says not one of
the requests that count met its contract. What should a server do with work it
cannot finish in time? The answer is a set of policies the scheduler applies at
each iteration — shedding, preemption, priorities and a fair queue — and the
policy, not the hardware, sets goodput and fairness from there. Where should a
paused request's cache go? That is the swap-against-recompute question the
section derives, and the tiers beyond the host are
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores)'s.

### Goodput and Shedding <a id="overload-shed" name="overload-shed"></a>

The queueing curve of
[Workloads and Service Objectives](14_serving-01-workloads-and-service-objectives.md#sec_lm_serving_workloads)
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
[Paged KV Memory](14_serving-01-workloads-and-service-objectives.md#sec_lm_paged_kv)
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
[Continuous Batching and Chunked Prefill](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching)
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
resumed sequence uses, and a test under 29.3's `det_mode` checks that the
resumed request's logits equal an uninterrupted run's at every position it
regenerates — the same bitwise contract as the ragged step's
[Deterministic and Batch-Invariant Inference](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_deterministic_inference)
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
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores)
and [Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation),
and the exercise asks for the two-replica migration measurement.

### What the Notebook Measures <a id="overload-notebook" name="overload-notebook"></a>

The notebook asks which admission, preemption and fairness policy keeps goodput
under overload and gives each tenant its share. The model is Qwen3-0.6B on
`PagedKV` of [Paged KV Memory](14_serving-01-workloads-and-service-objectives.md#sec_lm_paged_kv)
with 30.2's chunked scheduler; the trace is the clipped Azure conversation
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
[Continuous Batching and Chunked Prefill](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching):
`d2l.ContinuousScheduler` gains the `policy` values `'edf'` and `'vtc'`, the
`preempt` argument with values `'recompute'` and `'swap'`, and the choice of
which running request to pause; `d2l.shed_at_slo` is the shedding test at the
head of the waiting queue and `d2l.VirtualTokenCounter` holds the per-tenant
counters and weights. The swap cell measures `d2l.swap_blocks` moving a
request's blocks to pinned host memory and back: round-trip time against
prefix length 64 to 4,096 and against the recompute time, with the break-even
from the derivation using 30.2's fitted $P\_\text{eff}$ and the hardware
chapter's measured host bandwidth — pinned memory on the build box and the
committed A100 host-bandwidth row, both printed next to the break-even. The
metrics are goodput, shed fraction, preemption count, per-tenant share of
served tokens, per-class tail time to first token and maximum wait.

The claims that survive the noise are five. Without shedding, goodput falls to
zero past the knee while throughput stays high; with shedding it stays near
capacity — measured, with the direction from 30.1's queueing curve. Earliest
deadline first keeps the interactive class within its objective at the batch
class's expense, and aging bounds the batch class's maximum wait — measured.
The fair queue holds the steady tenant's share near its weight while first
come first served gives the bursty tenant most of the capacity — measured,
with the direction from [The Fair Queue's Shares](#overload-shares). For
Qwen3-0.6B, recompute and swap tie within the measurement spread, and the
derivation says why: its break-even link bandwidth sits at the host link's
bandwidth. The reused pieces are `d2l.ContinuousScheduler` of 30.2,
`d2l.PagedKV` of 30.3, `d2l.SimExecutor` and `d2l.ServeStepModel` of 30.2,
`d2l.goodput` and `d2l.latency_report` of 30.1, and the hardware chapter's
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
arithmetic rate of 30.2's `ServeStepModel`. Swap wins when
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
queueing model of 30.1 predicts. Add shedding at the same load: every queue
longer than $\mu \times \text{slo\\_ttft}$ — about 10 requests for a one-second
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
library versions, Qwen3-0.6B, the `PagedKV` store at $B = 16$ and 30.2's
chunked scheduler, the clipped Azure conversation trace split into two tenants
(the bursty tenant's arrivals from the code trace's pattern, the steady
tenant's from the clipped conversation trace), the loads from 0.8 to 1.6 times
saturation, the five simulator seeds and the three live loads are printed at
the top of the notebook and recorded in the artifact. The policy arms —
first come first served, shedding at the objective, earliest deadline first
with the interactive and batch classes and preemption of the batch class, and
the virtual token counter with its stated weights — share the scheduler and
the trace; the shedding arm's `slo_ttft` and the class objectives are the
section's scaled objectives of 30.1, recorded with each row.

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

The artifacts are the 30.5 rows of `lm-serving-curves-t1` — one row per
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
cost of 30.6. **Sarathi-Serve** gives scheduling under time-to-first-token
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
30.1 — the wait growing as $1/(1 - \rho)$ and the goodput collapsing past the
knee — is what shedding and priority answer; the chunked scheduler and its
token budget are
[Continuous Batching and Chunked Prefill](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching)'s;
the blocks a swap moves and the allocator's `truncate` and `adopt_prefix` are
[Paged KV Memory](14_serving-01-workloads-and-service-objectives.md#sec_lm_paged_kv)'s;
the swap's link and the tiers beyond the host are the hardware chapter's
[Memory and Storage Tiers](06_hardware.md#subsec_lm_hw_tier_ladder)
and [Link Measurements](06_hardware.md#subsec_lm_hw_measure_links);
the store that holds swapped blocks and the router that migrates requests are
[KV-Cache Offload, Stores and Prefix-Aware Routing](#sec_lm_kv_stores);
the disaggregated pools and the hand-off of a prefilled request are
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation);
the batch-invariance contract behind the resumed request's equal logits is
[Deterministic and Batch-Invariant Inference](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_deterministic_inference);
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
leaves the measurement to the open exercise and the cluster to 30.6 and 30.8;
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
30.6 — NVMe, remote memory and the network — add more bandwidth points on the
same line and the possibility of a paused request living in a lower tier for a
long time. How a preempted request's tier should be chosen, whether it should
be promoted back before its resume or recomputed from a cheaper tier, and the
queueing of transfers against decode steps are the next section's questions.

**Migration and cluster-level preemption.** Llumnix's migration is named with
30.6's transfer cost and the open exercise builds the two-replica arm; the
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
request's cache beyond the host is the store and routing problem of 30.6.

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
30.1's curve and the derivation, and with the swap timings and host-bandwidth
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
  store, router and disaggregated pools are 30.6 and 30.8.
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
   engine replicas on one GPU (the Llumnix idea) with 30.6's transfer and report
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

## KV-Cache Offload, Stores and Prefix-Aware Routing <a id="sec_lm_kv_stores" name="sec_lm_kv_stores"></a>

The reader has 30.4's prefix cache, whose hit rate falls as the GPU pool fills,
and 30.5's swap, which moves blocks to host memory and back. The opening cell
prints, for the Mooncake agent excerpt, the hit rate with a 2 GiB GPU pool,
with 8 GiB, and with a 2 GiB pool backed by 8 GiB of host memory, beside the
measured reload time and the recompute time of a 1,024-token prefix. The first
two numbers are the capacity pressure of
[Prefix Caching and Shared-Prefix Workloads](14_serving-01-workloads-and-service-objectives.md#sec_lm_prefix_caching)
read at two pool sizes; the third adds a tier the GPU does not hold. When does
reloading beat recomputing, and how far can a cache be from the GPU? The
answer is a tier ladder whose comparison is reload against recompute at each
rung, with a transfer that can hide behind prefill when the link is fast
enough. What happens when there are four replicas and a prefix is on only one
of them? That is the routing and global-store half of the section, where the
cache stops being one GPU's table and becomes a store across replicas.

### Tiers of a Cache <a id="kvstore-tiers" name="kvstore-tiers"></a>

A cache block can live in any of the tiers the hardware chapter's
[Memory and Storage Tiers](06_hardware.md#subsec_lm_hw_tier_ladder)
measures, and each tier differs in bandwidth, latency and capacity. **GPU
HBM** is the pool paging already manages: the fastest and smallest tier, the
one the decode step reads directly. **Pinned host memory** is the CPU's RAM
locked so the GPU's copy engines and the NIC's DMA can read it without a
pageable-memory bounce; its bandwidth is the host link's — tens of GB/s on a
PCIe host, a hundred or more on a tightly coupled node — and its capacity is
the host's hundreds of gigabytes. **Local NVMe** is the machine's SSD: several
GB/s of bandwidth, latency in the hundreds of microseconds, capacity in the
terabytes. A **remote store over the network** is another machine's memory or
disk reached through the NIC and the fabric: bandwidth of a 10 to 800 Gb/s
link, one to many milliseconds of round-trip latency, and capacity set by the
store rather than by the GPU host. The hardware chapter measures the ladder;
the section restates the bandwidth rows and uses them as the link parameters
of every comparison.

| tier | bytes per token | bandwidth | latency | capacity |
|---|---|---|---|---|
| GPU HBM | $k\_{\text{KV}}$ (112 KiB for Qwen3-0.6B) | ~1 TB/s | microseconds | tens of GB |
| pinned host memory | $k\_{\text{KV}}$ | host link, tens of GB/s | tens of µs | hundreds of GB |
| local NVMe | $k\_{\text{KV}}$ | a few GB/s | ~0.1 ms | TB |
| remote store (network) | $k\_{\text{KV}}$ | 10–800 Gb/s (1.25–100 GB/s) | 0.1–several ms | store's |

The question that decides whether a tier is worth reaching is **reload against
recompute**: moving a prefix's cache from the tier to the GPU costs its bytes
over the tier's link plus the fixed latency of the transfer, while recomputing
the prefix costs its tokens' prefill arithmetic. If reloading is cheaper the
tier is a cache; if it is not, the prefix is cheaper to forget and recompute.
The comparison is with the **recompute** cost and never with the HBM
bandwidth: a reload's bandwidth (tens of GB/s) is always slower than the GPU
pool's own 1 TB/s, so comparing reload with reading from HBM would reject
every offload; the question is what the alternative — recomputing the tokens
— costs. [Reload against Recompute](#kvstore-reload) derives the threshold,
and the one subtlety the tiers add is **overlap**: a reload of a long prefix
can be pipelined layer by layer behind the prefill of the request that needs
it, so that the transfer of layer $l$'s cache runs while layer $l + 1$'s
prefill computes. The transfer is hidden behind the prefill when the per-layer
transfer time is below the per-layer prefill time, which is the same
bandwidth threshold as the reload comparison; a transfer that is exposed
when the link is slow is hidden when the link is fast, and the hardware
chapter's condition under which a transfer hides behind compute is the
general form of that overlap.

Numbers on one prefix show the ladder's range. A 1,024-token prefix of
Qwen3-0.6B is $1{,}024 \times 114{,}688 = 117.4$ MB. At a 25 GB/s pinned host
link the reload is $117.4/25 = 4.7$ ms plus $\alpha$; from a 5 GB/s NVMe it is
23.5 ms; over a 10 Gb/s network (1.25 GB/s) it is 94 ms; over a 25 Gb/s network
(3.125 GB/s) it is 37.6 ms; over a 100 Gb/s network (12.5 GB/s) it is 9.4 ms.
Recomputing the same 1,024 tokens at $P_{\text{eff}} = 80$ TFLOP/s is
$2 \times 0.44 \times 10^9 \times 1{,}024 / 80 \times 10^{12} = 11.3$ ms.
So a PCIe host tier wins clearly, a 10 Gb/s network loses, a 25 Gb/s network
loses for the small model, and a 100 Gb/s network is just below recompute —
which is the whole point of computing $\beta^\ast$ per model and per tier
rather than assuming that any offload is faster than recomputation.

### A Two-Tier Prefix Cache <a id="kvstore-twotier" name="kvstore-twotier"></a>

A **two-tier prefix cache** keeps the GPU pool and a pinned host tier under
one radix tree. The tree of 30.4 is unchanged — the same page-aligned nodes,
the same match, lock, insert and evict rules, the same reference counts — and
each node's blocks are marked with the tier they live in. A **GPU hit** matches
a node whose blocks are in HBM; the request reads them directly, the same hit
30.4 measured. A **host hit** matches a node whose blocks have been demoted to
pinned memory: the request needs those blocks in HBM, so the cache promotes
them — allocates GPU blocks, copies the blocks from the host tier into them
over the host link, installs the table through `adopt_prefix` at the same
logical positions — and then reads them as a GPU hit. A **demotion** happens
when the GPU pool is full and the eviction rule chooses a leaf whose host tier
has room: instead of freeing the block to the allocator, the cache copies it
to the host tier and frees the GPU block, so the tree node survives with its
location moved down. **Eviction** from the last tier frees the block for good.
`d2l.TieredKV` is the store built on `d2l.PagedKV` and `d2l.RadixCache`, with
the host tier allocated as pinned memory; the block's data is the same
$k\_{\text{KV}}$ bytes per token in every tier, which is the point of the
tier ladder — the tier moves the bytes, it does not change them.

Promotion and demotion policies are the new choices the second tier adds.
**Promotion on hit** is the default: a host hit promotes the blocks into the
GPU pool so the next request that matches them is a GPU hit. A **promotion on
second hit** policy promotes only on a node's second hit, leaving a one-off
hit to be read from the host tier (or recomputed) without spending GPU pool on
a prefix that is not reused; the trade is a lower hit rate on the first reuse
against less GPU pool churn and less host traffic. Promotion copies bytes
over the host link and therefore counts as host traffic in the metrics; the
notebook's exercise measures the first-hit against second-hit policy's hit
rate and host traffic. **Demotion on eviction** is the mirror: a GPU block
that would be evicted moves to the host tier if it has room and is freed
otherwise; the host tier's own eviction is least-recently-used among unlocked
leaves, the same rule as the GPU tree's. The host tier's capacity is a second
pool size: a 2 GiB GPU pool with an 8 GiB host tier is a cache of two pools
whose blocks move between them, and the tier structure means the effective
capacity is bounded by the sum, not by the GPU pool alone.

The two-tier hit rate follows from Che's approximation on the capacities.
Let $H(C)$ be the Che hit probability of 30.4 at a capacity of $C$ items —
the solution of the characteristic-time equation at that capacity — and let
the GPU tier hold $C\_{\text{gpu}}$ items and the host tier
$C\_{\text{host}}$. The GPU hit probability is $H(C\_{\text{gpu}})$; the
combined cache holds up to $C\_{\text{gpu}} + C\_{\text{host}}$ items, so the
host tier's incremental hit probability is

$$h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}}),$$

and the miss probability is $1 - H(C\_{\text{gpu}} + C\_{\text{host}})$. This is
the **two-tier hit rate as a mixture**: a request's prefix is found in the
GPU tier with probability $h\_{\text{gpu}}$, in the host tier with probability
$h\_{\text{host}}$, and missed with probability $1 - h\_{\text{gpu}} -
h\_{\text{host}}$. The expected time to first token is the mixture of the
three cases: a GPU hit pays the prefill of the unmatched suffix, a host hit
pays the reload $\alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$ plus the
suffix prefill, and a miss pays the full prefill. `d2l.two_tier_hit_rate`
computes the three probabilities from $H$ and the capacities, and the notebook
overlays the predicted hit rate on the measured capacity sweep. The mixture is
a model, not an identity: the GPU and host tiers share one radix tree and a
promotion changes which tier a later request sees, so the measured hit rate is
compared with the prediction by its curve rather than by an exact equality;
the exact equality remains the oracle at unbounded capacity.

A block fetched from the host tier must be adopted at the same logical
positions with the same values, the invariant of 30.3's allocator, and the
notebook's test checks that a request promoted from the host tier produces
logits equal to an uninterrupted run under 29.3's `det_mode` contract; the same
`adopt_prefix` call that 30.4 used for a shared prefix and 30.8 uses for a
disaggregated hand-off is the operation. Pinned memory is required for the
host tier: a pageable host buffer's copy is slower and can block the copy
engine while the OS faults pages, so the notebook allocates the host tier with
pinned memory, shows the pageable copy once as the slow row of the tier
timings, and never uses it in a hit-rate arm.

The tier's ownership stays with the same reference bookkeeping of 30.3 and
30.4. A node's block has one location — a GPU block id or a host buffer
offset — and the tree's reference and every running sequence's reference
count against it exactly as before; promoting a node replaces the host
location with a fresh GPU block id and frees the host slot, demoting replaces
the GPU block id with a host buffer offset and returns the GPU block to the
free list, and neither operation changes the node's page hash or its position
in the tree. A running sequence whose blocks are promoted keeps its own
references; a sequence cannot be demoted while it is running, because its
path is locked. The invariant tests extend the allocator's I1 to I5 with a
tier check — every node's location exists and is referenced, the GPU blocks
and host slots in use equal the nodes' locations plus running references, and
freeing all trees and sequences returns every GPU block and host slot — and a
promoted request's logits equal an uninterrupted run's under the deterministic
contract. Host traffic — bytes copied up on promotion and down on demotion —
is counted beside the hit rate, because a policy that promotes and demotes the
same node repeatedly spends the link without changing the hit rate.

### Reload against Recompute <a id="kvstore-reload" name="kvstore-reload"></a>

Reloading a prefix of $n$ tokens from a tier at link bandwidth
$\beta\_{\text{link}}$ costs the transfer time plus the fixed latency
$\alpha$ of the copy and its synchronization:

$$T\_{\text{reload}} = \alpha + \frac{n k\_{\text{KV}}}{\beta\_{\text{link}}}.$$

Recomputing the same $n$ tokens costs their prefill arithmetic, $2 N n
/ P\_{\text{eff}}$ at the fitted rate of 30.2's step model (the prefill of one
token is $2 N / P\_{\text{eff}}$ seconds, and the attention's $O(n^2)$ term is
left out to first order or carried in the fitted rate):

$$T\_{\text{recompute}} = \frac{2 N n}{P\_{\text{eff}}}.$$

The $n$ cancels in the bandwidth comparison. Setting $T\_{\text{reload}} \lt
T\_{\text{recompute}}$ and dropping the fixed latency for the first-order
threshold,

$$\frac{n k\_{\text{KV}}}{\beta\_{\text{link}}} \lt \frac{2 N n}{P\_{\text{eff}}}
\quad\Longleftrightarrow\quad
\beta\_{\text{link}} \gt \beta^\ast = \frac{k\_{\text{KV}} P\_{\text{eff}}}{2 N}.$$

The factor 2 in the denominator is the two operations per parameter per
prefill token against the cache's $k\_{\text{KV}}$ bytes per token; it is
half of the swap break-even of
[Scheduling under Overload](#overload-derivation),
where a swap moves the cache out **and** back while a reload moves it once.
For Qwen3-0.6B, $k\_{\text{KV}} = 114{,}688$ bytes, $N \approx 0.44 \times
10^9$ and $P\_{\text{eff}} \approx 80$ TFLOP/s give
$\beta^\ast = 114{,}688 \times 80 \times 10^{12} / (2 \times 0.44 \times
10^9) = 10.4 \times 10^9$ bytes/s, about 10 GB/s: a PCIe host link (25–50
GB/s) is above the threshold and wins, while a 10 Gb/s network (1.25 GB/s) is
below it and loses. For Qwen3-30B-A3B the same formula with its cache bytes
and active parameters lands near 3 GB/s: a 25 Gb/s network at 3.125 GB/s is
right at the threshold, and a 100 Gb/s network wins clearly. The ordering is
the ratio $k\_{\text{KV}} P\_{\text{eff}} / (2N)$: models with many parameters
per cache byte recompute cheaply and prefer the link, models with big caches
per parameter prefer to move bytes.

The fixed latency $\alpha$ matters at small $n$ and produces the **crossing
in $n$** the notebook measures. The two cost lines are

$$T\_{\text{reload}}(n) = \alpha + \frac{n k\_{\text{KV}}}{\beta\_{\text{link}}},
\qquad
T\_{\text{recompute}}(n) = \alpha' + \frac{2 N n}{P\_{\text{eff}}},$$

with $\alpha'$ the launch and scheduling of a recomputed prefill; they cross
at $n^\ast = (\alpha' - \alpha) / (k\_{\text{KV}}/\beta\_{\text{link}} -
2N/P\_{\text{eff}})$ when the denominator's sign makes the crossing positive
(that is, when the link is faster than the threshold), and below $n^\ast$ the
fixed latency makes recompute cheaper even on a fast link. The calibration
cell measures reload time from pinned host memory and from an NVMe file (with
the page cache dropped before the run) for prefix lengths 64 to 4,096 and
compares it with recompute on the same lengths; the measured crossing where
reload begins to win is the visible form of $\alpha$. `d2l.kv_transfer_time`
computes the transfer time with the optional per-layer split: with `layers=L`
and `pipelined=True`, the transfer of layer $l$'s slice overlaps the prefill
of layer $l+1$, so the exposed time is about $\alpha + T\_x/L$ plus the
exposed part of a slower link, and the same threshold says when the transfer
hides completely behind the prefill.

Written with $L$ layers, the per-layer slice of a $n$-token prefix is
$n k_{\text{KV}}/L$ bytes and the transfer time of one layer is
$T_x/L = n k_{\text{KV}}/(L \beta_{\text{link}})$; the per-layer prefill of
the same tokens is about $2 N n /(L P_{\text{eff}})$ — the weight arithmetic
divided over the layers. The transfer of layer $l$ hides behind the prefill
of layer $l + 1$ when the per-layer transfer is no longer than the per-layer
prefill, which cancels the $L$ and the $n$ to give the same threshold
$\beta_{\text{link}} \ge k_{\text{KV}} P_{\text{eff}} / (2N)$. With a
slower link the exposed time is about $\tau_x + \max(0, T_x -
T_{\text{pre}})$ with $\tau_x = T_x/L$: the first layer's transfer is exposed
at the start, the rest overlaps until the prefill finishes, and the excess
transfers after it. A fast link makes only the first layer's latency visible;
a medium link hides the transfer behind the prefill; a slow link exposes the
difference, which is the calculation
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
reuses for its pool-to-pool hand-off. [Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
imports the same function for its pool-to-pool hand-off.

### Compressing the Cache for Transfer <a id="kvstore-compress" name="kvstore-compress"></a>

Two one-difference relatives change the bytes or the reuse while keeping the
tier structure. **CacheGen** compresses the cache before transferring it:
instead of moving the BF16 key and value tensors as they sit, it **delta-codes**
them — stores differences along a sequence of tokens in a layer so that
neighbouring keys and values, which change smoothly, become small integers —
and quantizes the deltas at a chosen bit rate, streaming the compressed cache
layer by layer so the receiver can start prefill while later layers arrive.
The **quality-aware bit rate** is the knob: fewer bits per value shorten the
transfer (raising the effective bandwidth by the compression factor) at a cost
in the attention's accuracy, and the bit rate is chosen per model or per layer
to stay within a quality band. CacheGen is not implemented in this book; it is
the relative that answers the case where the link is below the reload
threshold — compression multiplies $\beta\_{\text{link}}$ by the compression
ratio, at a measured quality cost the exercise's small delta code previews on
29.7's tasks. **CacheBlend** keeps the no-compression, exact-storage cache but
changes what can be reused: it retrieves **non-prefix** chunks from other
requests' caches — a RAG passage that sits in the middle of a prompt, not at
position zero — and **partially recomputes** a fraction of the tokens or layers
around the spliced chunks so that the cross-attention between chunks is
restored; it is an approximate reuse with an accuracy measurement, not the
exact prefix reuse of 30.4, and it is named as the one-difference relative
because it shares the store and transfer machinery while giving up the exact
key and position condition of
[When Two Requests May Share](14_serving-01-workloads-and-service-objectives.md#prefix-when).
Both relatives are described in one paragraph each and not built.

The two relatives answer different failures. CacheGen answers a link below the
reload threshold or a host tier whose bandwidth is not enough: compression
multiplies the effective link bandwidth by the number of bytes saved per byte
sent, so a link at half the threshold can win if the cache compresses by two,
at the price of the quality band the bit rate was chosen for. Its quality is
measured on the model's own tasks, not inferred from a reconstruction error,
because a small per-element error can compound through attention over a long
prefix. CacheBlend answers a workload whose reuse is high but not prefix —
retrieved passages placed mid-prompt, where 30.4's key and absolute-position
conditions reject the match — by accepting an approximate reuse and paying
partial recomputation to restore the cross-attention among the spliced
chunks. Its two knobs are the fraction of tokens recomputed and the fraction
of layers recomputed, and its quality is measured on the RAG task rather than
on the cache's reconstruction. Neither changes the reload-versus-recompute
comparison's structure: CacheGen scales $\beta_{\text{link}}$, and CacheBlend
changes what counts as a hit and adds a smaller recompute to it.

### Replicas and Prefix-Aware Routing <a id="kvstore-routing" name="kvstore-routing"></a>

A fleet of $R$ replicas, each with its own GPU pool and its own radix tree of
cached prefixes, faces the routing question: a request arrives at the front
end, and the router chooses the replica that will serve it. The simplest
router is **round-robin** or random: each request goes to the next replica
without regard to its prefix, so each replica sees a **thinned** stream — the
$R$-th of the arrivals whose hash sends them there, with each prefix's request
rate $\lambda\_i$ reduced to $\lambda\_i / R$. Under Che's approximation the
thinned stream at a replica of capacity $C/R$ has a lower hit rate than the
single cache of capacity $C$: the characteristic-time equation
$\sum\_i (1 - e^{-\lambda\_i T/R}) = C/R$ has a smaller solution than at
capacity $C$, and the hit probability $1 - e^{-\lambda\_i T/R}$ falls with it.
The loss is the **thinning** cost of splitting the cache across replicas even
when the total cache bytes are unchanged. **Prefix-aware routing** restores
most of the single-cache hit rate by sending a request to a replica that holds
its prefix: **prefix-hash** routing hashes the request's first page (or its
system prompt's pages) and maps the hash to a replica, so the same prefix
always goes to the same replica; a **global index** router queries a table of
which replica holds which block hashes and picks the replica with the longest
matching cached prefix. The price is load imbalance: a popular prefix's
requests all go to one replica, which becomes the hot spot, and the router's
**load cap** — if the preferred replica's load exceeds a cap, route to the
least-loaded replica instead — trades some hits for balance.

The production routers mix locality and load in the same way. SGLang's
`sgl-router` **cache-aware** policy prefers the engine holding the longest
cached prefix, with a load threshold to fall back to the least loaded;
NVIDIA Dynamo's KV-aware router scores a candidate replica's cache-aware
prefill cost against its decode load; **Preble** is the research form of
prefix-aware scheduling across replicas, matching requests to replicas by
their cached prefixes and the replicas' expected queueing. The notebook's
`d2l.ReplicaRouter(policy)` implements four policies — `round_robin`,
`least_loaded`, `prefix_hash` and `cache_aware` — and `d2l.ReplicaSim` runs
them over the committed hash lists, with each replica a `RadixCache` whose
load counter is driven by 30.2's step model. The metrics are the hit rate and
a load-imbalance measure (the spread of the replicas' loads, or the busiest
replica's load over the mean); the notebook's claim is that prefix-aware
routing recovers most of the single-cache hit rate at a measured imbalance,
and the load cap is the knob the exercise sweeps.

The imbalance the routers trade against hits is a measured statistic of the
replicas' loads. Write $L_r$ for replica $r$'s load — queue depth, active
requests or offered tokens in the simulator — and the imbalance as the busiest
replica's load over the mean, $\max_r L_r / \bar L$, or the spread
$(\max_r L_r - \min_r L_r)/\bar L$; a balanced routing has the ratio near
one, while prefix-hash sends every request of a popular prefix to one replica
and the ratio grows with the prefix's share. The cache-aware router's score
for a candidate replica can be written as a cache-aware prefill cost plus a
load penalty, $s_r = (1 - h_r)\\, t_p(n) + \gamma L_r$, where $h_r$ is the
matched fraction at replica $r$, $t_p(n)$ the prompt's prefill time and
$\gamma$ a weight converting load into seconds — Dynamo's KV-aware router and
SGLang's cache-aware policy are production forms of that score. A **load cap**
is the simpler rule: if the preferred replica's load exceeds $\kappa$ times
the mean, route to the least-loaded replica instead; $\kappa$ near one gives
least-loaded routing, a large $\kappa$ gives cache-aware routing, and the
sweep of $\kappa$ against hit rate and tail latency on the committed lists is
the exercise. The router's own cost — a hash or an index lookup per request —
is small beside the prefill saved, and the index's staleness when caches
evict between the lookup and the arrival is why the router's matched length
is a hint the engine then re-checks against its own tree.

The two-replica live check is the smallest cluster: two vLLM instances of
Qwen3-0.6B capped at 6 GiB each on one 16 GiB GPU, behind the notebook's
`d2l.ReplicaRouter`, round-robin against cache-aware, with the hit counters
read from the engines' metrics at one load. Two replicas on one GPU cannot
show a bandwidth-limited fleet, but they show the direction: the cache-aware
router's hit count is higher than round-robin's on the same trace, and the
engines' memory caps make the eviction real. The production routers named
above are read, not installed on the T1 path; the section's live check uses
the book's own router.

### A Global Store <a id="kvstore-global" name="kvstore-global"></a>

A **global store** decouples placement from routing. Instead of each replica
holding its own cache and the router choosing a replica to match the prefix,
the prefix blocks live in a shared store — **Mooncake Store** or **LMCache**
in the production systems — and any replica can fetch a prefix over the
network when it serves a request that hits. The router is then free to balance
load and the store serves locality at the transfer cost of the first
paragraph: a global hit is a network reload, $\alpha + n k\_{\\text{KV}} /
\beta\_{\\text{network}}$, which is cheaper than recompute above the threshold
$\beta^\ast$ and expensive below it. The pooled store is the fifth arm of the
notebook's replica cell: its hit rate is the single-cache oracle at the total
capacity, with no thinning and no load imbalance to pay, but its hits pay the
network transfer; the cell simulates it with the hardware chapter's network
rows, and LMCache and Mooncake Store are read through rather than installed on
the T1 path. The store must keep the prefix key and position conditions of
30.4 exact — the store's blocks are adopted at the same logical positions —
and its consistency and replication are the store's design, not the radix
tree's. Mooncake's cache-centric architecture is the production exemplar: a
global cache pool with cache-aware scheduling, where the scheduler knows which
blocks are where and the transfer engine moves them; LMCache is the
engine-agnostic store with a multi-tier cache; SGLang's HiCache is the
two-tier form inside one engine.

The global store's mechanics are a block-level index and a transfer engine.
Mooncake Store keeps the blocks in a pool reachable by every scheduler and
records which blocks exist where; a scheduler that needs a prefix queries the
index, finds the store holding the matching block hashes, and asks the
transfer engine to move them over the network into the serving engine's pool
— the same `adopt_prefix` at the same logical positions as a host-tier
promotion, with the network link's $\beta_{\text{network}}$ in place of the
host link's $\beta_{\text{link}}$. LMCache sits between an engine's cache
manager and the tiers; SGLang's HiCache is the two-tier form inside one
engine; Mooncake's cache-centric scheduling is the production exemplar of the
store-plus-scheduler design. The price is the network hop on every pooled
hit: at a 25 Gb/s network the 1,024-token prefix reload is 37.6 ms against
11.3 ms of recompute for Qwen3-0.6B, so a pooled store for the small model is
worth it only on a faster network or for longer prefixes whose recompute cost
grows with $n$ while the transfer's fixed latency is amortized. The pooled
arm's hit rate is the single-cache oracle at total capacity; its time to first
token pays the simulated network rows, and its consistency is simple because
blocks are immutable — a cached prefix block is never written after it is
inserted, so any replica can read it safely without a coherence protocol.

### What the Notebook Measures <a id="kvstore-notebook" name="kvstore-notebook"></a>

The notebook asks how much hit rate a host tier adds at fixed GPU bytes, and
whether a router that knows the prefixes recovers what splitting the cache
across replicas loses. The model is Qwen3-0.6B on `PagedKV`; the store is
`d2l.TieredKV`, a host tier of pinned blocks under 30.4's radix tree; the
workloads are the Mooncake conversation and tool-and-agent excerpts with
their windows, seeds and downscaling statements. The opening cell prints, for
the agent excerpt, the hit rate with a 2 GiB GPU pool, 8 GiB, and 2 GiB plus
8 GiB of host memory, beside the measured reload and recompute times of a
1,024-token prefix. The calibration cell measures the reload time from pinned
host memory and from an NVMe file (with the page cache dropped first) for
prefix lengths 64 to 4,096, against recompute on the same lengths, and prints
the predicted break-even from 30.2's fitted $P\_{\text{eff}}$ and the hardware
chapter's measured link rows beside the measured crossing.

The capacity sweep runs the GPU pool from 0.5 to 8 GiB with and without an
8 GiB host tier and records the hit rate by tier (GPU, host, miss), the
prefill tokens saved, and the tail time to first token at three loads; the
two-tier Che prediction of [The Two-Tier Hit Rate as a Mixture](#kvstore-derivation)
is overlaid, and the promotion-on-first-hit against promotion-on-second-hit
arm is an exercise. The sweep is where the opening cell's three numbers come
from and where the host tier's contribution is read separately from the GPU
tier's: the GPU hit rate rises with GPU capacity, and the host tier's
incremental hit rate is the gap between the combined curve and the GPU-only
curve at the same GPU bytes.

The replica cell runs on the committed hash lists: $R$ in $\lbrace 1, 2, 4,
8 \rbrace$ replicas of equal total capacity with round-robin, least-loaded,
prefix-hash and cache-aware routing in `d2l.ReplicaSim`, each replica a
`RadixCache` with a load counter driven by 30.2's step model; the hit rate
and the load imbalance are plotted per policy, and the pooled store is the
fifth arm. The live two-replica check runs two vLLM instances of Qwen3-0.6B
capped at 6 GiB each on one GPU behind `d2l.ReplicaRouter`, round-robin
against cache-aware, with the hit counters read from the engines' metrics at
one load. The claims that survive the noise are three: a host tier raises the
hit rate at fixed GPU bytes by about the two-tier prediction and lowers the
tail time to first token where host hits replace misses (measured); reloading
beats recomputing above the derived link bandwidth and the measured crossing
in $n$ reflects the link's latency (measured); and splitting the cache across
$R$ replicas under random routing lowers the hit rate as the thinning
predicts, prefix-aware routing recovers most of it at a measured imbalance,
and the pooled store recovers it without the imbalance at the transfer cost
— simulated on the committed lists, with the live two-replica check agreeing
in direction. The reused pieces are `d2l.PagedKV` and `d2l.BlockAllocator` of
30.3, `d2l.RadixCache`, `d2l.che_hit_rate` and `d2l.oracle_hit_rate` of 30.4,
`d2l.swap_blocks` of 30.5, `d2l.ServeStepModel` of 30.2, `d2l.OpenAIServer` and
`d2l.replay` of 30.1, and the hardware chapter's `alpha_beta.json` link rows
and `tiers.json`.

<!-- Figure slot: fig_lm_kvstore_tiers: GPU, host, NVMe and a remote store with their bandwidths, and one request's prefix found in the second tier. -->
<!-- Figure slot: fig_lm_kvstore_routing: four replicas with different cached prefixes, a request routed to the one that holds its prefix against the least loaded. -->
<!-- Figure slot: fig_lm_kvstore_curves: hit rate and tail time to first token against GPU capacity with and without the host tier, and hit rate against load imbalance by routing policy. -->

### The Two-Tier Hit Rate as a Mixture <a id="kvstore-derivation" name="kvstore-derivation"></a>

The two-tier prediction applies Che's approximation of 30.4 at two capacities.
For a single cache of capacity $C$ items, Che's characteristic time solves

$$\sum\_i \left(1 - e^{-\lambda\_i T}\right) = C,$$

and writing $A = \lambda T / H\_K$ for a Zipf set with $H\_K = \sum\_{i=1}^{K}
1/i$ gives $\sum\_{i=1}^{K}(1 - e^{-A/i}) = C$ for the scalar $A(C)$, with the
request-weighted hit probability $H(C) = \sum\_i p\_i (1 - e^{-A(C)/i})$. A
two-tier cache with GPU capacity $C\_{\text{gpu}}$ and host capacity
$C\_{\text{host}}$ has a combined capacity $C\_{\text{gpu}} + C\_{\text{host}}$;
the GPU tier's hit probability is $h\_{\text{gpu}} = H(C\_{\text{gpu}})$, the
incremental host hit probability is

$$h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}}),$$

and the miss probability is $h\_{\text{miss}} = 1 - H(C\_{\text{gpu}} +
C\_{\text{host}})$. The three sum to one. Given a hit of length $\ell$ and a
prompt of length $n$, the first-order time to first token is the mixture over
the three outcomes:

$$\mathbb{E}[T\_{\text{TTFT}}] = h\_{\text{gpu}}\\, t\_p(n - \ell) +
h\_{\text{host}}\\left(\alpha + \frac{\ell k\_{\text{KV}}}{\beta\_{\text{link}}}
+ t\_p(n - \ell)\right) + h\_{\text{miss}}\\, t\_p(n),$$

where $t\_p$ is the ragged prefill time and $\alpha$ the transfer latency;
the host hit pays the reload of its matched length on top of the suffix
prefill, and the GPU hit pays only the suffix prefill. Rearranged, the host
tier's saving over a miss is $h\_{\text{host}}\\,(t\_p(n) - \alpha - \ell
k\_{\text{KV}}/\beta\_{\text{link}} - t\_p(n - \ell))$, positive exactly when
the reload is cheaper than recomputing the matched length — the reload
threshold of [Reload against Recompute](#kvstore-reload) applied per hit. The
mixture is a model of Che's two capacities; it assumes the host tier is a
single LRU cache of the combined capacity, while demotion and promotion make
the real tiers' contents correlated, so the notebook compares its curve with
the measured one by the capacity sweep, not by exact equality. The smallest
case is the exercise's Zipf(1) set of 64 prompts with 8 GPU and 32 host slots:
$H(8) = 0.404$, $H(40) = 0.861$, so $h\_{\text{host}} = 0.456$ and
$h\_{\text{miss}} = 0.140$; the host tier's 32 slots add about as much hit
probability again as the GPU's 8, and the mixture's expected time to first
token is dominated by the 14% miss unless the host reload is near the suffix
prefill.

### The Thinning Argument for R Replicas <a id="kvstore-thinning" name="kvstore-thinning"></a>

Splitting one cache of total capacity $C$ across $R$ replicas of capacity
$C/R$ each, with requests routed uniformly at random, thins each replica's
arrival stream. Let prefix $i$'s total request rate be $\lambda\_i$; under
random routing each replica receives it at rate $\lambda\_i / R$, an
independent Poisson stream. Che's equation on one replica, at its capacity
$C/R$, is

$$\sum\_i \left(1 - e^{-(\lambda\_i/R) T\_R}\right) = \frac{C}{R}.$$

With $\lambda\_i = \lambda / (i H\_K)$ and $A\_R = \lambda T\_R / (R H\_K)$,
this is $\sum\_{i=1}^{K}(1 - e^{-A\_R/i}) = C/R$, the single-cache equation
evaluated at capacity $C/R$: $A\_R = A(C/R) \lt A(C)$. The replica's hit
probability is $H(C/R) = \sum\_i p\_i (1 - e^{-A\_R/i})$, strictly below the
single cache's $H(C)$ and decreasing in $R$. The loss is the price of
splitting the same total bytes into $R$ independent caches without knowing
where a prefix is: each replica sees only a fraction of the prefix's requests
and holds a fraction of the capacity, and its hit probability is the
single-cache hit probability at one-$R$-th the capacity. For the Zipf(1) set
of 64 prompts with total capacity 8 items: one replica gives $H(8) = 0.404$;
four replicas of capacity 2 each give $H(2) = 0.133$; eight replicas of
capacity 1 give $H(1) = 0.069$. The single-cache result is recovered by
sending each prefix's requests to one replica (prefix-hash routing, which is
equivalent to giving each replica the full capacity for the subset of
prefixes it receives and makes the streams assignable rather than thinned) or
by a global store that lets any replica fetch any prefix; the thinning
argument says what those schemes recover and the imbalance or transfer cost
they pay for it. The argument is made for uniform random routing; least-loaded
routing is also oblivious to prefixes and thins by load rather than by hash,
with the same qualitative loss when loads are similar. The prefix-hash router
restores the single-cache hit rate for the prefixes hashed to each replica
but can concentrate a popular prefix's load on one replica; the cache-aware
and global-index routers add load awareness to the placement, and the pooled
store removes the placement question by letting any replica reach the prefix
over the network at the transfer cost of the first paragraph.

### Worked Cases: Break-Even for Qwen3-8B, a Zipf Set and a Router <a id="kvstore-worked" name="kvstore-worked"></a>

**A break-even for Qwen3-8B and a 25 Gb/s network.** Qwen3-8B has 36 layers,
eight key–value heads of width 128 and BF16 entries, so
$k\_{\text{KV}} = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456$ bytes
(144 KiB) per token; with $N \approx 8.2 \times 10^9$ parameters and the
fitted $P\_{\text{eff}} \approx 80$ TFLOP/s the reload threshold is
$\beta^\ast = 147{,}456 \times 80 \times 10^{12} / (2 \times 8.2 \times 10^9)
\approx 0.72 \times 10^9$ bytes/s, about 0.72 GB/s. A 25 Gb/s network is
$25/8 = 3.125$ GB/s, well above the threshold, so **the network wins**: a
1,024-token prefix of 151 MB reloads over 25 Gb/s in about 48 ms plus
$\alpha$, while recomputing it at $P\_{\text{eff}}$ takes
$2 \times 8.2 \times 10^9 \times 1{,}024 / 80 \times 10^{12} = 210$ ms. This
is the same direction as Qwen3-0.6B's 10 GB/s threshold (where a 10 Gb/s
network loses and a PCIe host link wins) and Qwen3-30B-A3B's 3 GB/s
threshold: the larger model's many parameters per cache byte make recompute
expensive and the network a cache tier.

**A Zipf(1) set across two tiers.** Sixty-four prompts with Zipf(1)
popularity, 8 GPU slots and 32 host slots: Che's equation gives
$A(8) = 2.237$ and $H(8) = 0.404$ for the GPU tier, $A(40) = 27.434$ and
$H(40) = 0.861$ for the combined capacity, so the host tier's incremental hit
probability is $0.861 - 0.404 = 0.456$ and the miss probability is 0.140. A
prompt of 512 tokens at $B = 16$ shares 496 tokens on a hit; a host hit pays
the reload of 496 tokens over the host link and the GPU hit pays none. With
Qwen3-0.6B's $k\_{\text{KV}} = 114{,}688$ bytes and a 25 GB/s pinned host
link the reload is $496 \times 114{,}688 / 25 \times 10^9 \approx 2.3$ ms
plus $\alpha$, against the recompute of the 496 matched tokens'
$2 \times 0.44 \times 10^9 \times 496 / 80 \times 10^{12} \approx 5.5$ ms:
the host hit saves about 3 ms over a miss, and the mixture's expected time to
first token improves by $0.456 \times$ that saving. The host tier's 32 slots
thus roughly double the useful cache at this Zipf set — the capacity ratio
40/8 is five, and Che's concave hit-rate curve turns it into a hit
probability 2.1 times the GPU tier's.

**Thinning at capacity 8.** For the same 64-prompt Zipf(1) set with total
capacity 8 split across $R$ replicas under random routing: $R = 1$ gives
$H(8) = 0.404$; $R = 2$ gives each replica capacity 4 and $H(4) = 0.243$, a
loss of 0.161; $R = 4$ gives $H(2) = 0.133$, a loss of 0.271; $R = 8$ gives
$H(1) = 0.069$, a loss of 0.335 — the hit probability falls by more than four
fifths of its single-cache value as the cache is split across eight equal
replicas. The prefix-hash router, by sending all of a prefix's requests to
the replica that holds it, restores the single-cache hit rate for each
subset at the price of the load the popular prefixes concentrate; the
cache-aware router's load cap bounds that concentration; the pooled store
recovers the single-cache hit rate with no imbalance and pays the network
reload on its hits.

**A 1,024-token prefix across the tiers.** For Qwen3-0.6B the prefix is 117.4
MB and recompute is 11.3 ms at $P_{\text{eff}} = 80$ TFLOP/s. Pinned host
memory at 25 GB/s reloads it in 4.7 ms plus $\alpha$ and wins by about two
times; an NVMe at 5 GB/s takes 23.5 ms and loses; a 10 Gb/s network at 1.25
GB/s takes 94 ms and loses badly; a 25 Gb/s network at 3.125 GB/s takes 37.6
ms and loses for this model; a 100 Gb/s network at 12.5 GB/s takes 9.4 ms and
wins narrowly. The ordering is the threshold $\beta^\ast \approx 10$ GB/s
against the link's bandwidth, with the fixed latency $\alpha$ adding a few
tens of microseconds to each reload and mattering only at the smallest
prefixes. The opening cell's reload-versus-recompute comparison of the
1,024-token prefix is this row on the build box's pinned host memory, and the
same row for a 4,096-token prefix is four times longer for both sides,
keeping the comparison's ratio but moving the crossing in $n$ only where the
fixed latency dominates.

### The Evaluation Protocol and Artifacts <a id="kvstore-protocol" name="kvstore-protocol"></a>

The protocol fixes the tiers and the link numbers. The host, GPU, driver and
library versions, Qwen3-0.6B on `PagedKV` with `d2l.TieredKV`, the Mooncake
conversation and tool-and-agent excerpts with windows, seeds and downscaling
statements, and the hardware chapter's measured link rows (`alpha_beta.json`)
and tier capacities (`tiers.json`) are printed at the top of the notebook and
recorded in the artifact. Pinned memory is required for the host tier; the
pageable copy is shown once as the slow row and never used in a hit-rate arm;
the NVMe calibration drops the page cache before the run. The reload timing
fits the fixed latency $\alpha$ and the link bandwidth from the length sweep
64 to 4,096, and the predicted break-even from 30.2's fitted $P\_{\text{eff}}$
is printed beside the measured crossing. A block promoted from the host tier
is adopted at the same logical positions and checked against an uninterrupted
run's logits under the deterministic contract.

The capacity sweep runs the GPU pool from 0.5 to 8 GiB with and without an
8 GiB host tier at three loads and reports hit rate by tier, prefill tokens
saved and tail time to first token with intervals over seeds; the two-tier
Che prediction is overlaid. The replica cell runs on the committed hash
lists — T0, no live GPU — with $R$ in $\lbrace 1, 2, 4, 8 \rbrace$ replicas of
equal total capacity, the four router policies and the pooled-store arm, and
reports hit rate and load imbalance per policy. The live two-replica check
runs two vLLM instances of Qwen3-0.6B capped at 6 GiB each on one GPU behind
`d2l.ReplicaRouter`, round-robin against cache-aware, at one load, reading the
engines' hit counters; the pooled-store arm is simulated with the hardware
chapter's network rows. The artifacts are the tier timings, the tiered-cache
rows and the replica simulation table, with the link rows and fitted $\alpha$
and $\beta\_{\text{link}}$ recorded; the figures draw the tier ladder, the
routing policies and the capacity curves from the same rows.

### Related Methods and Contrasts <a id="kvstore-relations" name="kvstore-relations"></a>

The section's store is **Mooncake**'s cache-centric architecture and
**LMCache**'s multi-tier cache: a global pool of KV blocks with a transfer
engine, cache-aware scheduling, and placement decoupled from routing.
**SGLang's HiCache** is the two-tier form inside one engine, and the
**SGLang router**'s `cache_aware` policy and NVIDIA Dynamo's KV-aware router
are the production forms of prefix-aware routing; **Preble** is the research
form of prefix-aware scheduling across replicas, and **Llumnix** — cited in
30.5 — is the migration relative. **CacheGen** is the compression-for-transfer
relative, delta-coding and quantizing the cache at a quality-aware bit rate,
and **CacheBlend** is the non-prefix reuse relative with partial recomputation;
both are described in one paragraph and not implemented. The tier ladder and
the transfer-hides-behind-compute condition are the hardware chapter's
[Memory and Storage Tiers](06_hardware.md#subsec_lm_hw_tier_ladder)
and [The Offload Condition](06_hardware.md#subsec_lm_hw_offload);
the Che approximation and the two-tier mixture are
[Prefix Caching and Shared-Prefix Workloads](14_serving-01-workloads-and-service-objectives.md#sec_lm_prefix_caching)'s,
the swap break-even is
[Scheduling under Overload](#sec_lm_overload_scheduling)'s,
and the blocks are [Paged KV Memory](14_serving-01-workloads-and-service-objectives.md#sec_lm_paged_kv)'s.

The rest of the chapter is the store's neighbourhood. The ragged step and
scheduler are
[Continuous Batching and Chunked Prefill](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching)'s;
the queueing and load-balance metrics are 30.1's; the prefill-pool hand-off
that imports `d2l.kv_transfer_time` and reuses the same reload threshold is
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation);
the prefix-cache conditions a global store must keep are
[When Two Requests May Share](14_serving-01-workloads-and-service-objectives.md#prefix-when);
the quantized cache that would reduce every tier's bytes is
[KV-Cache Quantization](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization);
and the CacheBlend exercise's tasks are
[KV-Cache Eviction and Selective Reading](13_inference-03-kv-cache-quantization.md#sec_lm_kv_eviction)'s.
The appendix's [Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
holds the engine landscape, CMU 11-868's KV-cache stores lecture and the
Scalable AI course cover CacheGen and CacheBlend, and Smola's efficiency
notes give the copy-against-recompute framing.

### Limits of the Evidence <a id="kvstore-limits" name="kvstore-limits"></a>

The evidence is one model, one host and a simulated fleet. The model is
Qwen3-0.6B and the engine is the book's `TieredKV` on `PagedKV`; the reload
timings are the build box's pinned memory and NVMe, with the NVMe page cache
dropped, and the hardware chapter's committed link rows stand in for a
machine with a different host link or a data-center NIC. The Mooncake
excerpts are downscaled with one 512-token block id per 32-token page and their
statements travel with the rows; the absolute hit rates are the downscaled
trace's. The two-tier hit rate is Che's approximation applied at two
capacities, a model of the tiers' combined LRU behavior rather than an exact
identity; the measured curve is compared with the prediction, and the exact
equality remains the oracle at unbounded capacity. The promotion policy's
first-hit versus second-hit comparison is an exercise, not a notebook claim.

The replica cell is simulated on the committed hash lists with the hardware
chapter's network rows; only the two-replica check is live, and two vLLM
instances on one 16 GiB GPU cannot show a bandwidth-limited fleet. The
production routers — SGLang's `cache_aware`, Dynamo's KV-aware router and
Preble — are named with their policies and read, not installed on the T1
path; the live check uses the book's `ReplicaRouter`. The pooled-store arm is
simulated, not installed; LMCache and Mooncake Store are read through, and
their consistency, replication and failure behavior is not tested. CacheGen
and CacheBlend are described in one paragraph each with no implementation and
no quality measurement; the delta-code exercise is a small preview on 29.7's
tasks, not CacheGen's quality-aware bit-rate study. The overlap of a
layer-wise transfer behind prefill is an analytic condition of the transfer
time function, not measured on a pipelined engine; the calibration measures
the exposed transfer and its fixed latency. Finally, the load-imbalance
measure is the cell's chosen statistic, and the load cap's sweep on the
committed lists is the exercise's.

### Open Questions <a id="kvstore-open" name="kvstore-open"></a>

**Compressing the host tier's blocks.** CacheGen's delta coding and
quality-aware bit rate promise to turn a slow link into a usable tier by
moving fewer bytes, at a quality cost that must be measured on the tasks the
model serves. A small delta code on the keys — differences along the token
dimension, quantized at two bit rates — on the host tier's blocks, scored on
29.7's tasks, is the exercise; a production-quality study would choose the bit
rate per layer and per model, stream the compressed layers behind a prefill,
and check the attention's accuracy against the recompute arm on long
contexts.

**Promotion and demotion policy.** Promotion on first hit spends GPU pool and
host traffic on every reused prefix; promotion on second hit keeps one-off
reuses in the host tier or recomputes them, at the cost of missing the first
reuse's GPU benefit. The optimal policy depends on the reuse distribution,
the GPU pool's pressure and the host link's traffic; a policy that tracks
each node's hit count and promotes by count or by recency, an admission rule
for the host tier, and the interaction with 30.4's longest-prefix-match
admission are not swept in the notebook's claims.

**Locality against load in the router.** The prefix-hash and cache-aware
routers recover the single-cache hit rate at the price of concentrating
load, and the load cap trades hits for balance. How the cap should move with
the offered load, whether the router should consider the prefix's popularity
or the replicas' queueing (Preble's expected-cost form), and how a router
balances a cache-aware decision against a request's objective without a
global lock-step index are open; the notebook's four policies and the
committed lists give the comparison's starting point.

**A global store at fleet scale.** The pooled-store arm assumes any replica
can fetch any prefix over the network at the tier ladder's bandwidth; a real
store — Mooncake Store's transfer engine, LMCache's multi-tier cache — faces
contention on the network, replication and consistency of blocks, and a
placement that must decide which blocks to keep where. The trade between
moving a block and recomputing it under network contention, and the store's
own eviction across its tiers, are the store's scheduling problems the
section leaves to the systems.

**Migration, disaggregation and the store.** A paused request migrated
between replicas (30.5's Llumnix) and a prefix handed from a prefill pool to a
decode pool (30.8) both use the same `kv_transfer_time` and the same
adopt-at-the-same-positions invariant as the host tier's promotion. A unified
scheduler that treats the pool, the host tier, the network store and a
disaggregated pool as one tier ladder with one reload-versus-recompute
comparison and one cache-aware placement is the direction the chapter points
to; the pieces are in the last three sections, and their joint policy is
open.

### A Checklist for a Tiered Cache <a id="kvstore-checklist" name="kvstore-checklist"></a>

1. **Compare reload with recompute, never with HBM bandwidth**: the reload
   threshold is
   $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}} / (2N)$, independent of the
   prefix length to first order; print the tier's measured bandwidth and
   fitted $\alpha$ beside it, and remember the fixed latency makes small-$n$
   reloads lose.
2. **Use pinned memory for the host tier** and show the pageable copy once as
   the slow row; drop the page cache before any NVMe timing, and fit the
   bandwidth and fixed latency from the length sweep.
3. **Keep one radix tree over both tiers**: blocks carry their tier, a GPU
   hit reads HBM, a host hit promotes (or reads the host tier) after copying
   the blocks to GPU blocks, and an eviction demotes to the host tier before
   freeing. Adoption is at the same logical positions, and a promoted
   request's logits must equal an uninterrupted run.
4. **Predict the two-tier hit rate as a mixture**: $h\_{\text{gpu}} =
   H(C\_{\text{gpu}})$, $h\_{\text{host}} = H(C\_{\text{gpu}} +
   C\_{\text{host}}) - H(C\_{\text{gpu}})$, $h\_{\text{miss}}$ the remainder,
   and the expected time to first token is the three-case mixture with the
   host reload in its branch.
5. **Check the overlap condition**: a layer-wise reload hides behind the
   prefill when the per-layer transfer time is below the per-layer prefill
   time, the same threshold as the bandwidth comparison; expose what is not
   hidden and use `d2l.kv_transfer_time` with `pipelined=True` for the
   estimate.
6. **State the compression relatives**: CacheGen's delta coding and
   quality-aware bit rate multiply the link's effective bandwidth at a
   quality cost; CacheBlend's non-prefix reuse is partial recomputation, not
   the exact prefix sharing of 30.4. Measure quality on the served tasks
   before crediting a compressed rate.
7. **Count replicas before claiming a cache**: with $R$ independent caches of
   total capacity $C$ and random routing, each replica's hit rate is
   $H(C/R)$ — the thinning loss; prefix-hash or cache-aware routing recovers
   the single-cache hit rate at a measured load imbalance, and a load cap
   trades the two.
8. **Report the router's imbalance beside its hit rate** (the busiest
   replica's load over the mean, or the spread), state the policy and the load
   cap, and run the pooled-store arm with the network rows so the store's
   transfer cost is not hidden.
9. **Keep the cache key exact across tiers and replicas**: model, adapter,
   token positions from zero, dtype and cache salt travel with a block
   wherever it lives; a global store adopts at the same logical positions and
   never relaxes the prefix condition.
10. **Record the tiers, links and window**: the hardware chapter's link rows
    and tier capacities, the excerpt's downscaling, the router's policies and
    the fitted $\alpha$ and $\beta\_{\text{link}}$, so a figure and a table row
    trace to the same recorded entry.

### What the Section Establishes <a id="kvstore-closing" name="kvstore-closing"></a>

A cache that outlives one GPU's memory becomes a store across tiers: GPU HBM,
pinned host memory, local NVMe and a remote store, each with its link's
bandwidth and latency. The question that decides whether a tier is worth
reaching is reload against recompute, not reload against HBM: reloading $n$
tokens costs $\alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$, recomputing
them costs $2 N n / P\_{\text{eff}}$, and to first order the reload wins above
$\beta^\ast = k\_{\text{KV}} P\_{\text{eff}} / (2N)$, independent of $n$ —
about 10 GB/s for Qwen3-0.6B (a PCIe host link wins, a 10 Gb/s network loses),
near 3 GB/s for Qwen3-30B-A3B, and about 0.72 GB/s for Qwen3-8B (a 25 Gb/s
network wins) — with a fixed latency $\alpha$ that makes small prefixes lose
until the crossing in $n$; layer-wise pipelining hides a transfer behind
prefill under the same threshold. A two-tier prefix cache keeps GPU and host
blocks under one radix tree with promotion on hit and demotion on eviction;
its hit rate is the mixture $h\_{\text{gpu}} = H(C\_{\text{gpu}})$,
$h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}})$
(0.404 and 0.456 for the 64-prompt Zipf set with 8 GPU and 32 host slots), and
the host tier raises the hit rate and lowers the tail time to first token
where host hits replace misses. CacheGen's delta coding and CacheBlend's
partial recomputation are the two one-difference relatives. Across $R$
replicas, random routing thins each replica's stream and drops its hit rate to
$H(C/R)$ (0.404 to 0.133 at four replicas for the Zipf set, 0.069 at eight);
prefix-aware routing — prefix-hash, cache-aware, Dynamo's KV-aware, Preble —
recovers most of the hit rate at a measured load imbalance, and a global
store like Mooncake Store or LMCache recovers it without the imbalance at the
network transfer cost. The notebook calibrates the reload timings, sweeps GPU
capacity with and without the host tier, and runs the replica cell over the
committed hash lists with the live two-replica check; the next section takes
the same transfer between a prefill pool and a decode pool.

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

The section makes four kinds of statements. The **identities and derivations**
— the tier ladder's bandwidths and latencies, the reload threshold
$\beta^\ast = k\_{\text{KV}} P\_{\text{eff}} / (2N)$ with its values 10.4
GB/s, 3 GB/s and 0.72 GB/s and the fixed-latency crossing $n^\ast$, the
two-tier mixture $h\_{\text{gpu}} = H(C\_{\text{gpu}})$ and
$h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}})$
with the Zipf numbers 0.404, 0.456 and 0.140, and the thinning argument
$H(C/R)$ (0.243, 0.133, 0.069 for $R = 2, 4, 8$ at total capacity 8) — are
derivations, and the worked cases check them on numbers small enough to
recompute. The **implementation checks** — a promoted block adopted at the
same logical positions with logits equal to an uninterrupted run, pinned
memory for the host tier, the NVMe page cache dropped, the fitted $\alpha$
and $\beta\_{\text{link}}$ from the length sweep — are exact where they can be
and fail loudly. The **model claims** — a host tier raising the hit rate by
about the two-tier prediction and lowering the tail time to first token where
host hits replace misses, reload beating recompute above the derived link
bandwidth with the measured crossing in $n$ reflecting the latency, and
random routing lowering the hit rate as thinning predicts while prefix-aware
routing recovers most of it at a measured imbalance and the pooled store
recovers it without the imbalance at the transfer cost — are measured on
Qwen3-0.6B with the Mooncake excerpts and the committed hash lists, with the
replica cell simulated and the live two-replica check agreeing in direction.
The **directions from the literature** — Mooncake's global cache pool and its
cache-aware scheduling, LMCache's multi-tier store, SGLang HiCache's two-tier
cache and its router's cache-aware policy, Dynamo's KV-aware router, Preble's
prefix-aware scheduling, CacheGen's delta coding and CacheBlend's partial
recomputation — are stated where the section's measurement agrees; the
magnitudes are the notebook's and the host's.

### Summary <a id="summary-6" name="summary-6"></a>

- A cache that outlives one GPU is a store across tiers — GPU HBM, pinned
  host memory, local NVMe, a remote store — compared by reload against
  recompute, never against HBM bandwidth.
- Reload costs $\alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$;
  recompute costs $2 N n / P\_{\text{eff}}$; reload wins to first order above
  $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}} / (2N)$, independent of $n$:
  about 10 GB/s for Qwen3-0.6B (PCIe host wins, 10 Gb/s network loses), near
  3 GB/s for Qwen3-30B-A3B, about 0.72 GB/s for Qwen3-8B (a 25 Gb/s network
  wins); the fixed latency $\alpha$ makes small prefixes lose until the
  crossing $n^\ast$, and layer-wise pipelining hides a transfer behind prefill
  under the same threshold.
- A two-tier prefix cache keeps GPU and host blocks under one radix tree with
  promotion on hit and demotion on eviction; its hit rate is the mixture
  $h\_{\text{gpu}} = H(C\_{\text{gpu}})$,
  $h\_{\text{host}} = H(C\_{\text{gpu}} + C\_{\text{host}}) - H(C\_{\text{gpu}})$,
  and the expected time to first token is the three-case mixture; the Zipf(1)
  64-prompt 8-GPU/32-host case gives 0.404, 0.456 and 0.140.
- CacheGen (delta coding at a quality-aware bit rate) and CacheBlend
  (non-prefix reuse with partial recompute) are the two one-difference
  relatives, described and not implemented.
- With $R$ independent caches of total capacity $C$ and random routing, each
  replica's hit rate is $H(C/R)$ — the thinning loss (for the Zipf set at
  total 8: 0.404, 0.243, 0.133 and 0.069 at $R = 1, 2, 4, 8$); prefix-hash and
  cache-aware routing recover most of it at a measured load imbalance, with a
  load cap trading hits for balance.
- A global store (Mooncake Store, LMCache) decouples placement from routing:
  any replica can fetch a prefix over the network, recovering the
  single-cache hit rate without the imbalance at the transfer cost.
- The notebook calibrates reload from pinned host memory and NVMe against
  recompute, sweeps GPU capacity with and without an 8 GiB host tier, runs
  the replica cell on the committed hash lists with a pooled-store arm, and
  checks two live vLLM replicas behind `ReplicaRouter`.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(check) The break-even for Qwen3-8B.** Compute the reload link
   bandwidth threshold for Qwen3-8B (36 layers, eight key–value heads of
   width 128, BF16, $N \approx 8.2 \times 10^9$, $P\_{\text{eff}} \approx 80$
   TFLOP/s) and say whether a 25 Gb/s network wins; compare the reload and
   recompute times for a 1,024-token prefix.
1. **(derive) The two-tier hit rate as a mixture.** Derive the two-tier hit
   rate from Che's approximation and the expected time to first token as the
   mixture of GPU hit, host hit and miss; evaluate the three probabilities for
   the Zipf(1) 64-prompt set with 8 GPU and 32 host slots.
1. **(derive) Thinning across replicas.** Derive the thinning argument for
   $R$ replicas under random routing and the hit rate lost at total capacity
   8 for a Zipf(1) set of 64 prompts at $R$ in $\lbrace 1, 2, 4, 8 \rbrace$.
1. **(measure) Promotion on first against second hit.** Measure the host
   tier's promotion policy — promote on first hit against promote on second
   hit — against hit rate and host traffic, and say which wins at a given
   reuse distribution.
1. **(measure) The cache-aware router's load cap.** Measure the cache-aware
   router's load cap against hit rate and tail latency on the committed hash
   lists, and locate the cap where the imbalance falls without giving back the
   hit-rate gain.
1. **(open) A delta code for the host tier.** Compress the host tier's blocks
   with a simple delta code on keys and measure the quality change on 29.7's
   tasks at two bit rates (the CacheGen idea at small scale).
1. **(check) The crossing in $n$.** Using the reload model
   $T\_{\text{reload}} = \alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$
   and the recompute model $T\_{\text{recompute}} = \alpha' + 2 N n /
   P\_{\text{eff}}$, compute the crossing $n^\ast$ for Qwen3-0.6B on a 25 GB/s
   host link and say what the measured crossing in the calibration cell
   reflects.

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
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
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
[The Decode Step](06_hardware.md#subsec_lm_hw_decode_step)
and [The Throughput-Interactivity Frontier](06_hardware.md#subsec_lm_hw_frontier)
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
[Tensor and Sequence Parallelism](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel)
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
[Scale-Up Domains and Scale-Out Networks](06_hardware.md#subsec_lm_hw_scaleup)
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
[Expert Parallelism](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel)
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
[Continuous Batching and Chunked Prefill](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching)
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
`d2l.a2a_bytes` of 23.6 and the tensor-parallel structure of 23.3 restated,
`d2l.ServingModel` and the hardware chapter's `alpha_beta.json` rows through
`d2l.fit_alpha_beta`, `d2l.launch` of 23.1 for the sweep script,
`d2l.ServeStepModel` of 30.2, `d2l.load_trace`, `d2l.replay` and
`d2l.goodput` of 30.1, and `d2l.config_memory` for the capacity arithmetic.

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
[Prefill and Decode Disaggregation](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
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
[Tensor and Sequence Parallelism](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel)
and [Expert Parallelism](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel)'s;
the alpha-beta model and the ring traffic are
[Multi-GPU from First Principles](19_chapter_computational-performance.md#sec_multi_gpu)'s;
the link rows, the rack domains and the hardware constraints are the hardware
chapter's [Link Measurements](06_hardware.md#subsec_lm_hw_measure_links),
[Scale-Up Domains and Scale-Out Networks](06_hardware.md#subsec_lm_hw_scaleup)
and [Workloads on the Roofline](06_hardware.md#subsec_lm_hw_decode_step);
the fitted step model and the scheduler are
[Continuous Batching and Chunked Prefill](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching)'s;
the capacity and the cache are
[Paged KV Memory](14_serving-01-workloads-and-service-objectives.md#sec_lm_paged_kv)'s
and the prefix cache is
[Prefix Caching and Shared-Prefix Workloads](14_serving-01-workloads-and-service-objectives.md#sec_lm_prefix_caching)'s;
the per-GPU objective, the queueing and the load-balance metrics are 30.1's;
and `d2l.launch` is 23.1's. The calm statement of the section's place is that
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
between layouts as 30.5's Llumnix migrates between replicas — would need the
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
  and the link's collective time to 30.2's fitted step time;
  `ServeStepModel.with_tp(t, link)` prices a tensor degree; the notebook's
  predictions cell is committed before the logs and scored per layout.
- The notebook sweeps four 2-way tensor replicas, one 8-way tensor group and
  the 8-way expert-parallel layout on an 8-GPU A100 node, with the 4-way pair
  for its capacity line, a T2 pair checking Qwen3-1.7B's 2-way tensor
  penalty, and the recorded routing for the straggler factor; the closing
  question — prefill and decode sharing a layout — is 30.8's.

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
