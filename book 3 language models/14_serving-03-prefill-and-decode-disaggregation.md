# Serving Systems — Part 3 of 3

Part 3 of 3 of [Serving Systems](14_serving.md).

## Prefill and Decode Disaggregation <a id="sec_lm_disaggregation" name="sec_lm_disaggregation"></a>

The reader has 30.2's chunked prefill, which bounds the stall that a long
prompt causes but still spends decode steps on prompt tokens, and 30.7's
layouts, which were chosen for decode. The opening cell prints, for the Azure
code trace — long prompts, short outputs — the fraction of each colocated
step's time spent on prefill chunks and the tail time per token at a tight
objective, then the same with prefill on two GPUs and decode on six. The
prefill chunks of the colocated run take a large share of every step that
also has to decode, and the tail time per output token pays for it; the split
run's decode steps have no prompt tokens in them. What does disaggregation buy
and cost? The answer is the interference between the two phases and the
transfer of the cache between their pools, priced by the link. Which pool does
a cached prefix belong to? That is the placement and locality question the
section closes on.

### Interference and Resource Coupling <a id="pd-why" name="pd-why"></a>

Two arguments make disaggregation worth its cost, and they are different
arguments that are often conflated. The first is **interference**: in a
colocated engine every prompt chunk scheduled in a step lengthens every decode
row's step. The token budget of
[Continuous Batching and Chunked Prefill](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching)
absorbs prefill tokens in the memory-bound decode step for free only up to the
free chunk $c\_\text{free} = P/\beta - n\_\text{dec}$; past it the step's
compute term grows with the chunk, and every decode row's inter-token latency
grows with it. That is 30.2's stall rate in another form: even with the free
chunk fully used, the remaining prompt tokens of a long prompt occupy decode
steps — the engine spends its decode steps on prefill work — and the tail time
per output token at a tight objective is set by the chunks that ride with it.
The code trace makes the interference visible: its prompts are long and its
outputs are short, so most tokens the colocated engine processes are prompt
tokens and the fraction of each step's time spent on prefill chunks is large.

The second argument is **resource coupling**: prefill and decode want
different resources and different layouts. Prefill processes a prompt of $n$
tokens in parallel, its matrix products have arithmetic intensity that grows
with $n$ up to the layer's width, and it runs on the compute roof of the
hardware chapter's [Training, Prefill and Decode Workloads](06_hardware.md#subsec_lm_hw_decode_step);
it wants compute and, on a node, a high tensor degree that splits the long
matrix products across GPUs. Decode generates one token per step, reads the
weights and the cache at an intensity of about one operation per byte, and
runs on the memory roof; it wants cache capacity and a large batch, and its
step time is dominated by the bytes read, not the arithmetic. One layout
serves neither well: a tensor degree chosen for prefill's compute leaves the
decode pool's cache replicated (30.7's head-replication rule) and its
collectives' latency on every decode step; a layout chosen for decode's cache
capacity gives prefill's long prompt a batch of one. Disaggregation gives each
phase its own pool of GPUs — prefill's pools sized and laid out for compute,
decode's pools for cache and batch — with independent objectives: the prefill
pool is judged by time to first token, the decode pool by time per output
token, and the two no longer set each other's difficulty.

**DistServe** made the two-pool argument and the goodput-optimal split;
**Splitwise** split the phases across machines over a fast backplane;
**Mooncake** is the cache-centric production scheduler where the prefill and
decode pools share a global cache store and a scheduler that knows where the
blocks are. The section's node is the single-node reduction: pools of 2-way
tensor groups on the eight A100s of 30.7, a colocated layout of four replicas
of 2-way groups against the three splits of those four groups into one, two
or three prefill groups and the rest decode. The transfer of a request's
cache from the prefill pool to the decode pool is the price of decoupling,
and the next two subsections price it.

The opening cell's two measurements are the interference argument in numbers.
On the Azure code trace — mean prompt long, mean output short — a colocated
2-way group's step is mostly prefill chunks: at the balanced steady state of
the fluid model the step carries $b n_{\text{in}}/m$ prefill tokens for every
$b$ decode rows, and when $n_{\text{in}}/m$ is large the chunk's compute term
$2 N (b n_{\text{in}}/m)/P_{\text{eff}}$ exceeds the decode rows' weight-read
time, so the fraction of the step spent on prefill chunks is large and every
decode row's inter-token latency carries it. At a tight time-per-token
objective the colocated tail crosses the objective; with the prefill on two
GPUs and the decode on six, the six decode GPUs have no chunks in their steps
and the tail time per token falls below the objective. The resource-coupling
argument explains why the split's layouts can differ: prefill's long matrix
products want the compute roof and a high tensor degree, decode's step reads
weights and cache and wants capacity and a lower degree; a colocated layout
must pick one degree for both, and disaggregation lets each pool pick its
own.

### The Costs: Moving the Cache <a id="pd-costs" name="pd-costs"></a>

The first cost is the transfer of the prompt's cache from the prefill pool to
the decode pool. A prompt of $n$ tokens leaves the prefill pool as $n k\_{\text{KV}}$ bytes of keys and values distributed over the prefill group's
ranks; the decode pool's group must receive its share, at the same logical
positions, before its first decode step can run. The transfer costs the
30.6 reload time $\alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$ per
request's bytes, where $\beta\_{\text{link}}$ is the link between the pools —
NVLink or RDMA inside the node, a network between nodes — and $\alpha$ the
fixed latency of the connector and the copy. The transfer is **hidden** behind
the prefill when it is pipelined layer by layer: the thread of prompt tokens
through the model computes layer $l$ while layer $l - 1$'s cache moves, and
the exposed time is $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$ with $\tau\_x =
T\_x/L$ the first layer's transfer and $T\_{\text{pre}}$ the prompt's prefill
time; it is hidden apart from the first layer's latency when
$\beta\_{\text{link}} \ge k\_{\text{KV}} P\_{\text{eff}} / (2N)$, the same
threshold as 30.6's reload, now applied per request. A link below the
threshold exposes the difference, and the worked case computes it for
Qwen3-30B-A3B's 4,096-token prompt over NVLink, a 100 Gb/s network and a
10 Gb/s network.

The second cost is that the weights are stored in both pools. A prefill pool
and a decode pool each hold the model's weights on their GPUs, so the decode
pool's GPU memory available for cache is what remains after its weights and
runtime reservation; the prefill pool's GPUs hold weights and transient
prefill activations but no long-lived cache. On the notebook's 8-GPU node a
2-way tensor group of Qwen3-30B-A3B holds 30.5 GB of weights per GPU and about
111,000 cache tokens per group — the spare memory after weights and runtime
overheads divided by the 49,152-byte per-token per-GPU cache — so a layout of
one prefill group and three decode groups has three groups' cache tokens where
the colocated four replicas have four, a quarter of the cache capacity spent
on the prefill pool's weights. That is the coupling's memory price: the
colocated layout lets every group serve both phases and share its cache
capacity, while the split gives up the prefill groups' cache capacity (beyond
the transient prompt) in exchange for removing the interference. If the
engine's reservations leave too little cache in a decode group, the notebook
moves its second pair to 4-way tensor groups and says so rather than
reporting a split it could not run.

The third cost is **pool imbalance and integer granularity**. The splits are
integer counts of pools over eight GPUs — one prefill group and three decode
groups, two and two, three and one — and a workload whose demand ratio falls
between two splits pays the nearest one's imbalance: the prefill pool idles
while the decode pool queues, or the decode pool's cache sits empty while
prefill is the bottleneck. The ratio of prompt to output work sets the
optimal split (below), and a trace's ratio moving over the day — or a
workload mixture of code and conversation — can make a fixed split the wrong
one for a pool's entire lifetime. The fourth cost is **lost prefix locality**:
a prefix cached in a prefill pool saves only prefill compute, and the request
still pays the hand-off to its decode pool; a prefix cached in a decode
replica saves the hand-off only if the router sends the request there, which
is 30.6's prefix-aware routing applied to the split system. Which pool a
prefix belongs to is the placement decision the closing question names: cache
it in the prefill pool and every request uses it before hand-off; cache it in
the decode pool where the requests are routed and the prefill is skipped
altogether; cache it in both and pay for two copies. The section measures the
split without a prefix cache and names the router's restoration as the open
exercise.

The costs are easiest to see against the node's four 2-way groups. In the
colocated layout all four groups hold cache; in the one-prefill-three-decode
split the prefill group's spare memory is transient prompt cache freed at
hand-off, so the long-lived cache capacity on the node falls from four
groups' worth to three — 111,000 tokens per group, about 333,000 against
444,000, a quarter less — while the weights are stored on all eight GPUs in
either layout. The two-two split spends half the node's weights on prefill
GPUs whose cache is transient. The transfer cost at a fast link is hidden
behind prefill; at a slow link it is exposed and its per-request time is
added to the time to first token. The split pays when the interference's tail
reduction exceeds the lost cache and the exposed transfer.

### The Transfer Path <a id="pd-transfer" name="pd-transfer"></a>

Moving a request's cache from one pool to another is a point-to-point transfer
of the blocks, and the path it takes decides the $\alpha$ and
$\beta\_{\text{link}}$ of the reload formula. A **GPU-to-GPU** path copies the
blocks directly over NVLink inside the node or over RDMA between nodes through
a transfer library — NIXL, Mooncake's Transfer Engine — with the completion
events the connector waits on; a **host-staged** path copies the blocks from
the prefill GPU to pinned host memory and from there to the decode GPU, paying
the host link twice and the driver's staging latency. The transfer library
abstracts the path, but the bandwidths differ by an order of magnitude: NVLink
inside the node is hundreds of GB/s each way, a 100 Gb/s network is 12.5 GB/s,
a 10 Gb/s network 1.25 GB/s, and a host-staged copy through one PCIe path is
slower than either production link. The section's T2 pair path uses
`d2l.handoff_kv(src, dst, seq_id, via='p2p')` over the NVLink bridge and again
`via='host'` through pinned memory; the host-staged path is the teaching
point of the pair's second measurement, not a statement about NVLink.

The engine's side of the transfer is a connector and a scheduler hook. The
prefill pool's engine finishes the prompt's prefill (or a chunked prefill's
last chunk) and hands the request's cache blocks to the connector, which
copies them to the decode pool: `PagedKV.adopt_prefix` installs the received
blocks at the same logical positions in the decode pool's table, and the
decode pool's scheduler admits the request through
`d2l.ContinuousScheduler.add(req, prefilled=True)` — the hook 30.2 defined for
a request whose prefill is already done — so its first step is a decode row at
the prompt's position. The request's slot in the decode pool is allocated, its
blocks are adopted, and its first token is sampled from the decode pool's
forward pass. The connector must preserve the block positions and the cache
values exactly, and a test compares the decode pool's first-token logits with a
colocated run under the deterministic contract; the transfer is measured under
load rather than at idle, because an idle transfer hides the queueing on the
link that a busy decode step's copies compete with.

The path also decides the pipelining. A layer-wise transfer needs the prefill
pool to expose each layer's blocks as they are computed — a layer-wise
connector or a streaming transfer before the next layer's prefill — and the
decode pool to receive them in the same order; with a whole-request transfer
after the last layer, the transfer is serialized after the prefill and its
exposed time is the full $T\_x$. The section's model prices the pipelined
path, and the T2 pair measures the exposed transfer of the two paths; the
whole-request transfer's exposure is the worst case the pipelined path
improves on.

In production the transfer is a library operation rather than a hand-written
copy loop. NIXL registers the blocks' memory regions with the NIC or NVLink
and posts one-sided reads or writes between the pools, with completion events
the connector waits on; Mooncake's Transfer Engine does the same across RDMA,
NVLink and host memory. The engine's connector batches the transfers of the
requests admitted in a step, overlaps them with the pool's other work on a
separate stream, and records the per-request bytes and exposed time; vLLM's
disaggregated prefill and SGLang's PD disaggregation expose the hand-off as a
connector against these backends. Host-staged copies through pinned memory are
the fallback when no direct path is available and are the slower row the T2
pair measures.

### A Fluid Model of Capacity <a id="pd-model" name="pd-model"></a>

The fluid model asks what request rate each layout can carry at a stated
objective, and the answer decides the split. Consider a workload with mean
prompt length $n\_{\text{in}}$ and mean output length $m$ tokens. A
**colocated** group with $b$ decode rows runs a step whose decode rows are $b$
and whose prefill chunks carry $b n\_{\text{in}}/m$ tokens per step in steady
state — every $m$ decode steps a request completes and a new request's
$n\_{\text{in}}$ prompt tokens must be prefilled, so the prefill tokens per
step are $b n\_{\text{in}}/m$ — and its step time is the fitted
$t\_s(b, b n\_{\text{in}}/m)$ of 30.2's `ServeStepModel`. The colocated
group's capacity in requests per second is

$$\lambda\_{\text{col}} = \frac{b^\ast}{m\\, t\_s(b^\ast, b^\ast n\_{\text{in}}/m)},$$

at the largest feasible $b^\ast$ — the batch where the cache capacity, the
token budget or the per-output-token objective stops the fit. The numerator
$b^\ast$ is the number of requests completing per $b^\ast$ decode steps over
$m$ tokens of each, so the rate is $b^\ast/(m t\_s)$. **Disaggregated**, the
prefill pool of $n\_p$ GPUs serves each request's prompt in time
$\tau\_p$, and with an objective allowing the pool utilization
$\rho\_{\max}$ its capacity is $n\_p \rho\_{\max} / \tau\_p$ requests per
second; the decode pool of $n\_d$ GPUs, each with $b\_d$ rows and step time
$t\_{\text{dec}}(b\_d)$ (no prefill tokens in the step), completes
$b\_d/(m t\_{\text{dec}}(b\_d))$ requests per second per GPU. The
disaggregated capacity is

$$\lambda\_{\text{dis}} = \min\left(\frac{n\_p \rho\_{\max}}{\tau\_p},\\; \frac{n\_d b\_d}{m\\, t\_{\text{dec}}(b\_d)}\right)$$

over integer splits $n\_p + n\_d = 8$, and the objective is goodput per GPU,
$\lambda/8$. The two terms of the minimum are the two pools' capacities: the
prefill pool caps the rate when prompts are long, the decode pool when
outputs are long or the cache is full. The split that maximizes the minimum
is the balanced one, and the optimal ratio of prefill to decode GPUs follows
from equating the two terms.

The model has two limits that tell the story. In the **compute-bound limit**,
the colocated step's prefill chunks and decode rows share the same compute
roof and no chunk is wasted on the decode objective — the objective is loose
enough that the colocated step's time is acceptable — then colocation and
disaggregation have the same total arithmetic and the same total weight reads,
so disaggregation can only add the transfer cost and can never beat
colocation: the fluid model's colocated capacity equals the disaggregated
one at the balanced split when the split's pools each reach the same total
utilization. In the **tight time-per-token limit**, the colocated step's
chunks lengthen the decode rows' inter-token latency past the objective while
a dedicated decode pool has no chunks in its steps and meets it; disaggregation
can bid more decode rows per GPU at that objective, and the condition on the
time-per-token objective under which it wins is exactly that the colocated
step's chunk term pushes its tail past what the decode pool's clean step
meets. The crossover map of [The Crossover Map](#pd-crossover) plots the two
regions against the prompt-to-output ratio and the objective's tightness, and
the notebook's predictions cell runs the fluid model and `d2l.ClusterSim` —
each replica a 30.2 scheduler over `SimExecutor`, with `d2l.kv_transfer_time`
on the measured link — over the map before the logs are loaded.

A worked split makes the minimization concrete. Take four 2-way groups; on a
prompt-heavy trace suppose a colocated group's capacity at the objective is 5
requests per second, a prefill-only group serves 13 requests per second (its
prompts in 0.14 s each at the allowed utilization) and a decode-only group
serves 40 requests per second. Over splits $n_p + n_d = 4$: one prefill and
three decode gives $\min(13, 120) = 13$; two and two gives
$\min(26, 80) = 26$; three prefill and one decode gives
$\min(39, 40) = 39$ requests per second. The balanced split is three prefill
groups and one decode group at 39 requests per second against the colocated
layout's four groups at $4 \times 5 = 20$: the prompt-heavy trace's ratio
pushes the split to the prefill side, and the maximization finds it without
searching every load. On a decode-heavy trace the same arithmetic moves the
balanced split to one prefill and three decode, and on a loose objective the
colocated group's 5 rises toward the disaggregated capacity until the split
stops winning.

### The Prefill-to-Decode GPU Ratio <a id="pd-ratio" name="pd-ratio"></a>

The ratio of prefill to decode GPUs is set by the trace's prompt and output
lengths and the two pools' step times. Equating the prefill pool's rate
$n\_p \rho\_{\max}/\tau\_p$ with the decode pool's
$n\_d b\_d/(m t\_{\text{dec}}(b\_d))$ gives

$$\frac{n\_p}{n\_d} = \frac{\tau\_p\\, b\_d}{\rho\_{\max}\\, m\\, t\_{\text{dec}}(b\_d)}.$$

The ratio grows with the prefill time per request $\tau\_p$ — longer prompts
want more prefill GPUs — and falls with the output length $m$ — longer
outputs want more decode GPUs — and with the decode step time
$t\_{\text{dec}}(b\_d)$. A prompt-heavy trace such as the Azure code trace,
whose mean prompt is long against a short output, has $\tau\_p$ large and $m$
small, so the ratio is large: prefill wants two or more of the four groups,
and the one-prefill-three-decode split leaves the prefill pool the
bottleneck. A conversation trace with short prompts and longer outputs moves
the ratio toward decode: one prefill group and three decode groups is the
balanced split there. Reasoning workloads with long outputs — the
chain-of-thought traces of 30.1's Mooncake excerpt statistics — shift the
ratio further toward the decode pool, because each request spends many more
decode steps than its prompt's prefill time. Agent workloads with repeated
prefixes shift the other way: when the prefix cache hits, the effective
prompt $n\_{\text{in}}$ shrinks to the uncached suffix, $\tau\_p$ falls, and
the prefill pool's share of GPUs shrinks — which is why the cached prefix's
placement matters to the ratio, and why 30.6's cache-aware router and the
prefix cache are the disaggregation's companions. These two shifts are
discussed from the Mooncake trace statistics, not from a new run.

The shift is quantitative in the formula. If a prefix cache hits $h$ of the
$n_{\text{in}}$ prompt tokens on every request, the prefill time $\tau_p$
falls to about $\tau_p(1 - h)$ and the ratio $n_p/n_d$ falls by the same
factor; an agent excerpt's hits near the whole prompt can shrink the prefill
pool's share by an order of magnitude, which is why repeated-prefix workloads
move the balanced split toward decode even though their prompts are long. A
reasoning workload whose mean output is ten times a chat trace's divides the
ratio by ten, because the decode pool's $m$ in the denominator grows; both
shifts are read from the Mooncake trace statistics — the tool-and-agent
excerpt's reuse structure and the reasoning trace's output lengths — and the
formula says which pool absorbs them.

### What the Notebook Measures <a id="pd-notebook" name="pd-notebook"></a>

The notebook asks where the crossover between colocated and disaggregated
serving lies in prompt-to-output ratio and objective tightness, and whether
the fluid model predicts it. The T3 run is the node of 30.7 — eight A100
40 GB GPUs — with vLLM and NIXL transfer over the node's links; the colocated
layout is four replicas of 2-way tensor parallelism, and the splits are one
prefill and three decode groups, two and two, and three and one, all 2-way
groups. The workloads are the Azure conversation trace and the Azure code
trace; loads run from 0.5 to 1.3 of saturation for 60 seconds plus a drain,
the objectives are scaled from idle probes, and goodput is recomputed offline
at three objective scales from the recorded per-request latencies. The
predictions cell runs the fluid model and `d2l.ClusterSim` — the colocated
layout and the three splits, each replica a 30.2 scheduler over `SimExecutor`,
with `d2l.kv_transfer_time` on the measured link — over a grid of
prompt-to-output ratios and objective scales before the logs are loaded, and
the resulting crossover map is committed.

The T2 pair runs Qwen3-0.6B on `PagedKV` with 30.2's scheduler: one colocated
GPU against one prefill GPU and one decode GPU, the hand-off through
`d2l.handoff_kv(via='p2p')` over the NVLink bridge and again `via='host'`
through pinned memory, at four loads on the clipped Azure code trace, with the
exposed transfer of the two paths measured. The T1 analysis replays the
committed pair rows and the hardware chapter's link rows through
`ClusterSim`; only the colocated side and the host-staged copy (both pools on
one device) run live, and the notebook says plainly that no live split was
measured on this hardware. The analysis on the committed logs draws the curves
per configuration and workload, places the measured points on the crossover
map, and calibrates the fluid model's colocated rows to predict the
disaggregated rows with its error reported.

The claims that survive the noise are three. Disaggregation beats the colocated
layout when the time-per-token objective is tight and prompts are long against
outputs — the code trace — and loses or ties when the objective is loose or
the split is unbalanced — the conversation trace — with the crossover where
the map puts it within the fluid model's stated error; one repeated run per
configuration gives the spread. The transfer over NVLink is hidden and its
exposed cost appears only on the host-staged path, measured on the pair. And
gains at eight GPUs may be small or negative — the crossovers, not peak
ratios, are the deliverable. The reused pieces are `d2l.kv_transfer_time` and
`d2l.ReplicaRouter` of 30.6, `d2l.ContinuousScheduler.add(req,
prefilled=True)`, `d2l.ServeStepModel` and `d2l.SimExecutor` of 30.2,
`d2l.PagedKV` of 30.3, `d2l.MoEServeStepModel` and the layout rows of 30.7,
`d2l.launch` of 23.1, and the hardware chapter's link rows.

<!-- Figure slot: fig_lm_pd_pools: one request across the prefill pool, the link and the decode pool, with the layer-wise transfer overlapping the prefill. -->
<!-- Figure slot: fig_lm_pd_curves: tail time to first token, tail time per token and goodput per GPU against offered load for colocated and the three splits on both workloads. -->
<!-- Figure slot: fig_lm_pd_crossover: the crossover map with measured points coloured by the winner. -->

### Exposed Transfer Time and Pipelining <a id="pd-derivation" name="pd-derivation"></a>

With $L$ layers, let the cache of an $n$-token prompt be $T\_x = n
k\_{\text{KV}} / \beta\_{\text{link}}$ seconds of transfer at the link's
bandwidth, and let the prompt's prefill time be $T\_{\text{pre}}$. If the
transfer is pipelined layer by layer — layer $l$'s $T\_x/L$ seconds of bytes
move while layer $l + 1$'s prefill computes — the exposed time of the
hand-off is the first layer's transfer plus whatever of the total transfer
exceeds the prefill that can hide it:

$$T\_{\text{exposed}} = \tau\_x + \max\left(0,\\; T\_x - T\_{\text{pre}}\right),
\qquad \tau\_x = \frac{T\_x}{L}.$$

When $T\_x \le T\_{\text{pre}}$ the transfer is hidden apart from the first
layer's latency $\tau\_x$; when $T\_x \gt T\_{\text{pre}}$ the exposure is
$\tau\_x + T\_x - T\_{\text{pre}}$. The prefill time of the $n$ tokens is
about $2 N n / P\_{\text{eff}}$ at the fitted arithmetic rate (the attention's
$O(n^2)$ term is in the fitted rate or left to first order), so the
hidden condition $T\_x \le T\_{\text{pre}}$ is

$$\frac{n k\_{\text{KV}}}{\beta\_{\text{link}}} \le \frac{2 N n}{P\_{\text{eff}}}
\quad\Longleftrightarrow\quad
\beta\_{\text{link}} \ge \frac{k\_{\text{KV}} P\_{\text{eff}}}{2 N},$$

which is 30.6's reload threshold restated per request, the $n$ cancelling.
The threshold is the same because the comparison is the same — moving bytes
against recomputing (here, against the prefill that can overlap the move) —
and the fixed first-layer latency $\tau\_x$ is the price the pipelined path
still pays when the link is fast.

For the 4,096-token prompt of Qwen3-30B-A3B, the cache is $4{,}096 \times
98{,}304 = 402.7$ MB (about 403 MB) and the prefill takes about 0.14 s at
half the A100's peak arithmetic. Over NVLink at hundreds of GB/s the transfer
is under a millisecond — hidden apart from $\tau\_x$, which at 48 layers is
under 20 µs if the link is 450 GB/s. Over a 100 Gb/s network at 12.5 GB/s the
transfer is $402.7\\,\text{MB}/12.5\\,\text{GB/s} = 32.2$ ms, below the 140 ms
prefill, hidden. Over a 10 Gb/s network at 1.25 GB/s the transfer is 322 ms,
above the prefill by $322 - 140 = 182$ ms, exposed by about 0.18 s plus the
first layer's $\tau\_x = 6.7$ ms. The three links are the worked case's
table, and the threshold $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$
sorts them without computing each: a link above the threshold hides the
transfer behind the prefill, a link below it exposes the difference.

The fluid model's two limits follow from the colocated and disaggregated
capacities. The **compute-bound limit** is the case where the colocated step's
prefill chunks and decode rows together reach the same compute roof as the
disaggregated pools' combined compute, with no objective forcing a smaller
batch in the colocated pool: then the total arithmetic and weight reads are
the same, disaggregation adds only the transfer, and
$\lambda\_{\text{col}} \ge \lambda\_{\text{dis}}$ for every split. The
condition on the time-per-token objective for disaggregation to win is that
the colocated step's chunk term makes its tail exceed the objective while the
decode pool's chunk-free step meets it: the colocated step time
$t\_s(b, b n\_{\text{in}}/m)$ is larger than $t\_{\text{dec}}(b\_d)$ by the
chunk's compute term (or by the chunk that would not fit the free chunk), and
the objective lies between the two. The tighter the time-per-token objective
and the longer the prompts against the outputs, the larger the region where
the decode pool's clean step wins; the looser the objective, the more the
colocated pool's shared weight reads win, because the split pays for the
weights twice. The crossover map measures the boundary and labels the winner
on each side.

### The Crossover Map <a id="pd-crossover" name="pd-crossover"></a>

The crossover map has the prompt-to-output ratio $n\_{\text{in}}/m$ on one
axis and the tightness of the time-per-token objective — the objective's
scale, from loose to tight — on the other. Each region is labelled by the
winner: colocated when the objective is loose or the prompt-to-output ratio is
small, disaggregated when the objective is tight and the prompts are long
against the outputs. The axes are not arbitrary. The prompt-to-output ratio
sets the prefill-to-decode ratio of [The Prefill-to-Decode GPU Ratio](#pd-ratio):
a large ratio wants a large prefill pool and makes the colocated step spend
much of its time on chunks, so the interference term that disaggregation
removes is large; a small ratio is decode-heavy and the colocated step's
chunks are minor while the split's duplicated weights and transfer cost are
paid all the same. The objective's tightness sets whether the colocated
step's chunk term crosses the limit: a loose time-per-token objective higher
than the colocated step's chunk-inflated tail lets colocation keep sharing
the weight reads; a tight one below the clean decode step's time makes the
colocated layout infeasible on the tail while the disaggregated decode pool
meets it. The fluid model's colocated and disaggregated capacities give each
grid point's winner before the run; the measured points are coloured by the
winner the logs show, and the model calibrated on the colocated rows predicts
the disaggregated rows with its error stated.

Reading the map is reading crossovers, not peak ratios. A single headline
ratio from DistServe's or Mooncake's deployment — "disaggregation gives N
times the goodput per GPU" — is not transferable: the result depends on the
objective and the prompt-to-output ratio, and a deployment with a loose
objective or a decode-heavy ratio can lose goodput to the split's duplicated
weights and transfer. The map's deliverable is the boundary and the measured
points on either side of it; a layout decision for a new trace places the
trace's $(n\_{\text{in}}/m$, objective$)$ point on the map and picks the side
it falls on, and the section's claim is that the crossover is where the map
puts it within the model's error.

The boundary is a curve rather than a line, and either axis can move a point
across it. A code trace at a loose objective ties or favors colocation,
because the colocated pools share the weight reads and the objective does not
need the clean decode step; a conversation trace at a tight objective can
still favor disaggregation if its prompts are long enough against its outputs
for the chunk term to exceed the tight limit. The measured points sit in the
ratio range of the two Azure traces; the fluid model fills the grid between
them, and the claim is the boundary's position within the model's stated
error, not a single ratio.

### Worked Cases: A 4,096-Token Prompt over Three Links and the Hand-Off <a id="pd-worked" name="pd-worked"></a>

**A 4,096-token prompt over three links.** The prompt's cache of
Qwen3-30B-A3B is $4{,}096 \times 98{,}304 = 402{,}653{,}184$ bytes, 402.7 MB;
its prefill is about 0.14 s at half the A100's peak. Over NVLink at roughly
450 GB/s the transfer is $402.7\\,\text{MB}/450\\,\text{GB/s} = 0.89$ ms, and the
pipelined first layer's $\tau\_x$ is $0.89/48 = 18.6$ µs: the transfer is
hidden and the hand-off pays only the first layer's latency. Over a 100 Gb/s
network at 12.5 GB/s the transfer is 32.2 ms, below the 140 ms prefill: hidden
apart from $\tau\_x = 0.67$ ms. Over a 10 Gb/s network at 1.25 GB/s the
transfer is 322.1 ms, above the prefill by 182 ms and exposed by about 0.18 s;
the pipelined first layer is $\tau\_x = 6.7$ ms, so the total exposure is
about 189 ms. The threshold $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$
puts NVLink and the 100 Gb/s network above it and the 10 Gb/s network below,
which is the same ordering the times show.

**The prefill-to-decode ratio of the two traces.** Suppose the code trace has
mean prompt $n\_{\text{in}} = 2{,}048$ tokens and mean output $m = 32$ tokens,
and the conversation trace $n\_{\text{in}} = 256$ and $m = 128$. With the
prefill time per request $\tau\_p$ growing with $n\_{\text{in}}$, a decode
step time $t\_{\text{dec}}$ independent of $m$, and the same $b\_d$ and
$\rho\_{\max}$ for both pools, the ratio formula
$n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$ scales as
$n\_{\text{in}}/m$: the code trace's ratio is $2{,}048/32 = 64$, the
conversation trace's $256/128 = 2$, a factor of 32 in the desired prefill
share. On the node's four groups that is the difference between the code
trace's balanced split being two or three prefill groups to one decode
(prefill-heavy, by the formula) and the conversation trace's being one prefill
group to three decode — the code trace wants the P2+D2 or P3+D1 side and the
conversation trace P1+D3. The exact integer split is the one that maximizes
the minimum of the two pools' capacities; the ratio says which side of the
integer grid the trace sits on.

**The transfer's exposed and hidden costs.** For Qwen3-0.6B's T2 pair with a
clipped code-trace prompt of, say, 512 tokens, the cache is
$512 \times 114{,}688 = 58.7$ MB. Over the pair's NVLink bridge at hundreds
of GB/s the transfer is a fraction of a millisecond, hidden behind the
prompt's prefill of $2 \times 0.44 \times 10^9 \times 512 / 80 \times 10^{12}
= 5.6$ ms; the host-staged path through pinned memory at the box's host link
of about 25 GB/s pays two copies of $58.7/25 = 2.35$ ms — about 4.7 ms plus
the staging latency — against the 5.6 ms prefill, and the measured exposed
transfer of the two paths is the difference the notebook reports. The
host-staged path is slower than any production link, which is why the pair's
second path is the teaching point and not a statement about NVLink.

**Which pool holds a 512-token prefix.** For Qwen3-30B-A3B a 512-token prefix
is $512 \times 98{,}304 = 50.3$ MB of cache and, at the 4,096-token prompt's
0.14 s prefill scaling linearly, about 17.5 ms of prefill. Over a 100 Gb/s
network the hand-off of the 50.3 MB is 4.0 ms; over a 10 Gb/s network it is
40.3 ms, longer than the prefill it accompanies. A prefix cached in the
prefill pool skips the 17.5 ms prefill but still pays the hand-off; a prefix
cached in the decode replica the request is routed to skips both the prefill
and the hand-off, and on the 10 Gb/s link the hand-off saved is larger than
the prefill saved. That is the placement rule the closing question asks: a
prefix belongs in the decode pool whose replica the router will send the
request to when the link is slow, and in the prefill pool when the link is
fast and every request benefits from the shared prefill.

### The Evaluation Protocol and Artifacts <a id="pd-protocol" name="pd-protocol"></a>

The protocol fixes the node, the engine and the order of prediction. The T3
run is the 8-GPU A100 40 GB node of 30.7, with vLLM at its pinned version and
NIXL transfer over the node's links; the link rows are the hardware chapter's
`alpha_beta.json` and the topology is recorded with `nvidia-smi topo -m`. The
layouts are the colocated four replicas of 2-way tensor parallelism and the
three splits of one, two and three prefill groups with the rest decode, all
2-way groups; if the engine's reservations leave too little decode cache the
second pair moves to 4-way groups and the notebook says so. The workloads are
the Azure conversation and code traces with outputs clipped, the loads run
from 0.5 to 1.3 of each layout's saturation for 60 seconds plus a drain, the
objectives are scaled from idle probes, and goodput is recomputed offline at
three objective scales. The predictions cell — the fluid model and
`ClusterSim` over the prompt-to-output-ratio and objective-scale grid — is
committed before any log is loaded, and the measured points on the map are
coloured by the winner the logs show.

The transfer is measured under load rather than at idle, because an idle
transfer hides the queueing on the link that a busy step's copies compete
with. The T2 pair runs Qwen3-0.6B on `PagedKV` with 30.2's scheduler, one
colocated GPU against one prefill GPU and one decode GPU, hand-off through
`d2l.handoff_kv(via='p2p')` over the NVLink bridge and `via='host'` through
pinned memory, at four loads on the clipped Azure code trace, with the exposed
transfer of the two paths measured. The T1 analysis replays the committed pair
rows and link rows through `ClusterSim`; only the colocated side and the
host-staged copy (both pools on one device) run live, and the notebook states
that no live split was measured on this hardware. NIXL on NVLink inside the
node and the engine's connector are verified at the pinned versions; the
fallback is UCX over shared memory or SGLang's disaggregation mode, and the
artifact records which path was used.

The artifacts are the disaggregation rows of `lm-serving-t3-logs` (one row
per layout, workload, load and objective scale with time to first token, time
per token, goodput per GPU and the intervals), the hand-off rows of
`lm-serving-t2pair-logs`, the committed crossover map, and the calibrated
model JSON with the fluid model's error on the disaggregated rows. A
prediction is scored right or wrong per point with the reason; a live point
outside the simulator's seed band widened by 15% is flagged; and the
configuration, workloads, objectives and link rows are recorded so a figure
and a table row trace to the same entry.

The T3 procedure budgets about 85 to 100 minutes on the node: the engine
starts and the layouts' idle probes take a few minutes, the closed-loop
saturation probe about a minute and a half per layout, and five open-loop
loads per layout at roughly a minute and a quarter each with one repeated
middle load; a dry run calibrates the plan, and if the run would exceed two
hours the procedure drops one load per layout and says so. The T2 pair's
procedure is the shorter four-load run of the two hand-off paths. The
predictions cell is written and committed before either run; the scoring
after the logs reports, for each point on the map, whether the fluid model's
winner agreed with the measured winner and, when it did not, which model term
— the colocated step's chunk term, the transfer's exposure, the duplicated
weights or the integer split — accounts for the difference.

### Related Methods and Contrasts <a id="pd-relations" name="pd-relations"></a>

**DistServe** is the disaggregation paper whose two-pool argument,
goodput-optimal split and independent objectives the section restates;
**Splitwise** splits prefill and decode across machines over a fast
backplane, with the phase-change machines and the interconnect as the
one-difference relative; **Mooncake** is the cache-centric production
scheduler where the prefill and decode pools share a global cache store and
the scheduler places work by cache locality — the section's placement
question at production scale. **MegaScale-Infer** is the mixture-specific
relative: attention and experts on separate GPU groups, which is
disaggregation inside a mixture model rather than between prefill and decode.
The transfer paths are **NIXL**, **Mooncake's Transfer Engine**, NVIDIA
Dynamo's disaggregated serving and vLLM's disaggregated prefilling and
SGLang's PD disaggregation, with their Mooncake and NIXL backends; the LMSYS
DeepSeek deployment write-up and the CMU 11-868 disaggregated prefill and
decode lecture give the production and lecture forms.

The rest of the chapter is the section's neighbourhood. The hardware
chapter's [Training, Prefill and Decode Workloads](06_hardware.md#subsec_lm_hw_decode_step)
and [The Throughput-Interactivity Frontier](06_hardware.md#subsec_lm_hw_frontier)
give the two phases' roofs and the frontier; the chunked prefill and the
token budget are
[Continuous Batching and Chunked Prefill](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching)'s;
the reload bound, the tier ladder and the prefix-aware router are
[KV-Cache Offload, Stores and Prefix-Aware Routing](14_serving-02-scheduling-under-overload.md#sec_lm_kv_stores)'s;
the layouts the pools are built from are
[Tensor and Expert Parallelism for Serving](14_serving-02-scheduling-under-overload.md#sec_lm_distributed_serving)'s;
the blocks that move are
[Paged KV Memory](14_serving-01-workloads-and-service-objectives.md#sec_lm_paged_kv)'s;
the scheduler hook `add(req, prefilled=True)` and the step model are
30.2's; the objectives and the goodput curves are 30.1's; the cache that a
prefix may belong to either pool is
[Prefix Caching and Shared-Prefix Workloads](14_serving-01-workloads-and-service-objectives.md#sec_lm_prefix_caching)'s;
the overload and migration policies are
[Scheduling under Overload](14_serving-02-scheduling-under-overload.md#sec_lm_overload_scheduling)'s;
and **How To Scale Your Model**'s inference chapter gives the sharded-decode
algebra the fluid model reuses. The appendix's
[Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
is where the engine landscape and the client's view of a disaggregated server
belong.

### Limits of the Evidence <a id="pd-limits" name="pd-limits"></a>

The evidence is one node, two traces and one pair. The T3 node is eight A100
40 GB GPUs in the BF16-only configuration of 30.7, with the 2-way tensor
groups and the pinned vLLM and NIXL versions; another node's NVLink topology,
another engine's connector or larger tensor groups change the transfer's
$\alpha$ and $\beta$ and the split's capacity, and the fluid model's
coefficients are the fitted ones. The workloads are the Azure conversation and
code traces with outputs clipped; reasoning workloads with long outputs and
agent workloads with repeated prefixes are discussed from the Mooncake trace
statistics, not from a new run, so the shifts they cause to the
prefill-to-decode ratio are predictions of the formula rather than
measurements. The objectives are scaled from idle probes and goodput is
recomputed offline at three scales; a different scaling moves the crossover
map's boundary.

The T2 pair is Qwen3-0.6B on `PagedKV` with 30.2's scheduler, not the 30B
mixture on the node; the pair's hand-off rows are committed and replayed by
`ClusterSim`, and the notebook's live cells are the colocated side and the
host-staged copy on one device — no live split was measured on this hardware,
and the notebook says so. The host-staged path is slower than any production
link and is the pair's teaching point, not a statement about NVLink; the
NVLink path's exposed cost is hidden behind prefill in the model and measured
on the pair under load, because an idle transfer hides the link's queueing.
The fluid model is a steady-state model with mean lengths and a single class;
its error on the disaggregated rows is reported against the logs, and the
claims are the crossovers and their order, not peak predictors. Gains at eight
GPUs may be small or negative, and the crossovers are the deliverable; the
weights stored in both pools shrink the decode pool's cache, the integer
splits on four groups are coarse, and a single headline ratio from another
deployment is not transferable. Finally, gains from the cache prefix's
placement across the pools are the open exercise; the notebook measures the
split without a prefix cache and names the router's restoration.

### Open Questions <a id="pd-open" name="pd-open"></a>

**A router for the split system.** A request arriving at a disaggregated
deployment could go to the prefill pool for its prompt's prefill and then to
a decode pool, or go directly to a decode replica that already holds its
prefix and skip the prefill altogether. A router that sends a request to the
prefill pool only when its prefix is not already cached in a decode replica
— with 30.6's cache-aware placement and the decode replicas' hit counters —
would save the prefill and the hand-off on hits; the saved prefill and the
hit rate on the Mooncake agent excerpt are the open exercise, and the
placement question "which pool does a cached prefix belong to" is its design
decision.

**Crossovers for more workloads and scales.** The crossover map is measured
on two Azure traces and a grid of objective scales on one node; reasoning
workloads with long outputs, agent workloads with repeated prefixes,
multi-tenant mixes and larger clusters move both the prompt-to-output ratio
and the split's granularity. A deployment that predicts its own crossover
from a trace's prompt-output distribution and its objective would use the
fluid model with fitted coefficients and a larger split space; the model's
error on the two traces is the section's evidence, and its extrapolation to
other traces is open.

**Heterogeneous pools.** The section's pools are the same A100s with the same
2-way tensor groups; prefill wants compute and decode wants cache capacity, so
a deployment could put prefill on compute-heavy GPUs and decode on
memory-heavy ones, or use different tensor degrees in the two pools — the
measurement of time to first token under 2-way against 4-way tensor
parallelism in the prefill pool at a fixed decode pool is the exercise. How
the split, the tensor degrees and the hardware choices trade against the
transfer and the integer granularity is the heterogeneous-pool design problem
Splitwise and DistServe each address from one side.

**Disaggregation inside the model.** MegaScale-Infer separates attention and
experts onto different GPU groups rather than prefill and decode; the two
disaggregations can compose — a prefill pool of expert-parallel attention and
a decode pool of attention-expert split — and the mixture's distinct-expert
reads and the cache's attention heads then live in different pools. The
section's fluid model is for dense pools; how its two limits and the
prefill-to-decode ratio extend to the mixture's expert groups and the
disaggregated expert parallelism, and what the transfer path moves when the
decode pool holds only experts, is open.

**Cache ownership and locality across pools.** A prefix cached in the prefill
pool saves every request's prefill but not the hand-off; a prefix cached in a
decode replica saves both only for requests routed to it; a global store makes
any pool able to fetch it at the network cost. The ownership rule, the
duplication budget and the eviction policy across the two pools' caches, and
how the router's placement and the scheduler's admission interact when a
prefix is in one pool and the load is in another, are the placement problem
the closing question leaves to a system that combines 30.4, 30.6 and this
section.

### A Checklist for Disaggregated Serving <a id="pd-checklist" name="pd-checklist"></a>

1. **Price the interference and the coupling first**: for each trace, the
   prompt-to-output ratio $n\_{\text{in}}/m$, the fraction of a colocated
   step's time spent on prefill chunks, and the tail time per token at the
   tight objective. Disaggregation is a candidate when the chunk term pushes
   the colocated tail past the objective and the prompts are long against the
   outputs.
2. **Compute the two pools' capacities and the split**: colocated
   $\lambda\_{\text{col}} = b^\ast/(m\\, t\_s(b^\ast, b^\ast n\_{\text{in}}/m))$,
   disaggregated
   $\lambda\_{\text{dis}} = \min(n\_p \rho\_{\max}/\tau\_p,\\; n\_d b\_d/(m
   t\_{\text{dec}}(b\_d)))$ over integer splits, goodput per GPU
   $\lambda/8$; choose the split that maximizes the minimum, and compute the
   prefill-to-decode ratio
   $n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$.
3. **Price the transfer with the reload formula**: $T\_x = n k\_{\text{KV}} /
   \beta\_{\text{link}}$ against $T\_{\text{pre}} = 2 N n / P\_{\text{eff}}$;
   hidden when the link exceeds $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}
   /(2N)$, with exposed time $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$ and
   $\tau\_x = T\_x/L$; measure the transfer under load, not at idle.
4. **Count the weights stored twice**: the prefill and decode pools each hold
   the model's weights, so the decode pool's cache capacity shrinks (a 2-way
   group holds 30.5 GB per GPU and about 111,000 cache tokens); if the
   reservations leave too little, change the group degree and say so.
5. **Keep the hand-off's positions and values exact**:
   `PagedKV.adopt_prefix` installs the received blocks at the same logical
   positions and `add(req, prefilled=True)` admits the request as already
   prefilled; test the first-token logits against a colocated run under the
   deterministic contract.
6. **Choose the path and verify the connector**: GPU-to-GPU over NVLink or
   RDMA through NIXL or Mooncake's Transfer Engine against a host-staged copy;
   the host-staged path is slower than any production link and is a teaching
   point, not a statement about NVLink. Record the path and pin the engine and
   connector versions; fall back to UCX over shared memory or SGLang's
   disaggregation mode.
7. **Commit the predictions cell before the logs**: the fluid model and
   `ClusterSim` — each replica a 30.2 scheduler over `SimExecutor` with
   `kv_transfer_time` on the measured link — over a grid of prompt-to-output
   ratios and objective scales; score each measured point right or wrong with
   the reason.
8. **Measure the crossovers, not peak ratios**: loads from 0.5 to 1.3 of each
   layout's saturation, 60 seconds plus a drain, objectives scaled from idle
   probes, goodput recomputed offline at three objective scales, one repeated
   run per configuration for the spread; a single headline ratio from another
   deployment is not transferable.
9. **State the two limits and the placement question**: compute-bound where
   colocation cannot be beaten, tight time-per-token where disaggregation
   wins; state which pool each prefix cache belongs to and, if a router
   restores prefix locality, measure the saved prefill and hit rate on the
   target excerpt.
10. **Record the artifacts and flags**: the disaggregation rows of
    `lm-serving-t3-logs`, the hand-off rows of `lm-serving-t2pair-logs`, the
    crossover map and the calibrated model JSON; the workloads, clipped
    outputs, objectives, link rows and topology; and the statement that no
    live split ran on the hardware where it did not.

### What the Section Establishes <a id="pd-closing" name="pd-closing"></a>

Prefill and decode want different resources — prefill is compute-bound and
wants a high tensor degree for its long prompt matrices, decode is
bandwidth- and capacity-bound and wants cache and a large batch — and in a
colocated engine the prompt chunks lengthen the decode steps, so disaggregation
gives each phase its own pool with its own objective and decouples their
layouts. The price is moving the cache: $T\_x = n k\_{\text{KV}} /
\beta\_{\text{link}}$ against the prefill $T\_{\text{pre}} = 2 N n /
P\_{\text{eff}}$, hidden by layer-wise pipelining when
$\beta\_{\text{link}} \ge k\_{\text{KV}} P\_{\text{eff}}/(2N)$ with exposed
time $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$, $\tau\_x = T\_x/L$; for
Qwen3-30B-A3B's 4,096-token prompt (403 MB, 0.14 s prefill) NVLink (0.9 ms)
and a 100 Gb/s network (32 ms) hide the transfer and a 10 Gb/s network (322
ms) exposes about 0.18 s. The other costs are the weights stored in both
pools (the decode pool's cache shrinks: 2-way group, 30.5 GB per GPU, about
111,000 cache tokens), the integer pool splits on eight GPUs and the lost
prefix locality unless a router restores it. The transfer path is GPU-to-GPU
over NVLink or RDMA with NIXL or Mooncake's Transfer Engine against a
host-staged copy, with `adopt_prefix` and `add(req, prefilled=True)` as the
engine's hook. The fluid model gives colocated capacity
$\lambda\_{\text{col}} = b^\ast/(m\\, t\_s(b^\ast, b^\ast n\_{\text{in}}/m))$
and disaggregated capacity
$\min(n\_p \rho\_{\max}/\tau\_p,\\; n\_d b\_d/(m t\_{\text{dec}}(b\_d)))$ over
splits, goodput per GPU $\lambda/8$, with the compute-bound limit where
colocation cannot be beaten and the tight time-per-token limit where
disaggregation wins; the prefill-to-decode ratio
$n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$ follows the
trace's prompt-to-output ratio, shifted toward decode by reasoning workloads
and toward cache hits by repeated prefixes. The notebook's T3 run sweeps the
colocated four 2-way replicas and the three splits on the Azure conversation
and code traces, the T2 pair measures the NVLink and host-staged hand-offs of
Qwen3-0.6B, and the crossover map is the deliverable — the crossovers, not
peak ratios, and the placement of a cached prefix between the pools is the
question the next deployment's router must answer.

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

The section makes four kinds of statements. The **identities and derivations**
— the interference and resource-coupling arguments, the transfer cost
$T\_x = n k\_{\text{KV}}/\beta\_{\text{link}}$ against $T\_{\text{pre}}$, the
hidden-transfer threshold $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$
and the exposed time $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$, the
colocated capacity $\lambda\_{\text{col}} = b^\ast/(m\\, t\_s(b^\ast, b^\ast
n\_{\text{in}}/m))$, the disaggregated capacity
$\min(n\_p \rho\_{\max}/\tau\_p,\\; n\_d b\_d/(m t\_{\text{dec}}(b\_d)))$ and
the prefill-to-decode ratio
$n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$, with the
4,096-token prompt's transfer times over NVLink (0.89 ms), 100 Gb/s (32 ms)
and 10 Gb/s (322 ms) — are derivations, and the worked cases check them on
numbers small enough to recompute. The **implementation checks** — the
hand-off's blocks adopted at the same logical positions and the decode pool's
first-token logits equal to a colocated run under the deterministic contract,
the transfer measured under load, the pinned connector versions and the
recorded path, and the T2 pair's two paths' exposed transfer — are exact where
they can be and fail loudly. The **model claims** — disaggregation beating
colocation when the time-per-token objective is tight and prompts are long
against outputs (the code trace) while losing or tying with a loose objective
or an unbalanced split (the conversation trace), the crossover where the map
puts it within the fluid model's stated error, the NVLink transfer hidden and
the host-staged path exposed, and the caveat that gains at eight GPUs may be
small or negative — are measured on the node and the pair under the stated
protocol, with the predictions cell committed before the logs and the
measured points on the crossover map coloured by the winner. The **directions
from the literature** — DistServe's two-pool argument and goodput-optimal
split, Splitwise's machines and backplane, Mooncake's cache-centric scheduler,
MegaScale-Infer's attention-expert split, and NIXL and the engines'
disaggregated-prefill modes — are stated where the measurement agrees; the
node's magnitudes are the notebook's and the host's.

### Summary <a id="summary-8" name="summary-8"></a>

- Prefill and decode disagree on the colocated step: every prompt chunk
  lengthens every decode step (30.2's stall rate in another form), prefill is
  compute-bound and wants a high tensor degree, decode is bandwidth- and
  capacity-bound and wants cache and a large batch; disaggregation gives each
  phase its own pool and objective.
- Moving the cache costs $T\_x = n k\_{\text{KV}}/\beta\_{\text{link}}$
  against the prefill $T\_{\text{pre}} = 2 N n/P\_{\text{eff}}$; layer-wise
  pipelining hides it when $\beta\_{\text{link}} \ge k\_{\text{KV}}
  P\_{\text{eff}}/(2N)$, leaving exposed time $\tau\_x + \max(0, T\_x -
  T\_{\text{pre}})$ with $\tau\_x = T\_x/L$. For Qwen3-30B-A3B's
  4,096-token prompt (403 MB; 0.14 s prefill): NVLink 0.89 ms and 100 Gb/s
  32 ms hidden; 10 Gb/s 322 ms exposed by about 0.18 s.
- Other costs: weights stored in both pools (a 2-way group holds 30.5 GB per
  GPU and about 111,000 cache tokens, so the decode pool's cache shrinks),
  integer pool splits on eight GPUs and pool imbalance, and lost prefix
  locality unless a router restores it.
- The transfer path is GPU-to-GPU over NVLink or RDMA with NIXL or Mooncake's
  Transfer Engine against a host-staged copy; `PagedKV.adopt_prefix` and
  `add(req, prefilled=True)` are the engine's hooks; measure the transfer under
  load, not at idle.
- The fluid model: colocated $\lambda\_{\text{col}} = b^\ast/(m\\, t\_s(b^\ast,
  b^\ast n\_{\text{in}}/m))$; disaggregated $\min(n\_p \rho\_{\max}/\tau\_p,\\;
  n\_d b\_d/(m t\_{\text{dec}}(b\_d)))$ over integer splits, goodput per GPU
  $\lambda/8$; the prefill-to-decode ratio is
  $n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$. The
  compute-bound limit favors colocation; a tight time-per-token objective
  with long prompts favors disaggregation.
- The crossover map plots the winner against prompt-to-output ratio and
  objective tightness; reasoning workloads with long outputs shift toward
  decode, agent workloads with repeated prefixes shrink the prefill pool;
  crossovers, not peak ratios, are the deliverable, and a single headline
  ratio is not transferable.
- The notebook runs the T3 node with colocated four 2-way replicas against
  the three splits on the Azure conversation and code traces, the T2 pair's
  NVLink and host-staged hand-offs on Qwen3-0.6B, and `ClusterSim` on the
  committed logs; which pool a cached prefix belongs to is the open placement
  question.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. **(check) The 4,096-token prompt over three links.** For Qwen3-30B-A3B's
   4,096-token prompt (403 MB of cache, 0.14 s prefill, 48 layers), say
   whether a layer-wise pipelined transfer is hidden over NVLink, a 100 Gb/s
   network and a 10 Gb/s network, and compute the exposed time on each.
1. **(derive) The prefill-to-decode GPU ratio.** Derive the ratio
   $n\_p/n\_d = \tau\_p b\_d/(\rho\_{\max} m t\_{\text{dec}}(b\_d))$ from the
   two pools' capacities, and evaluate it for a trace whose mean prompt and
   output lengths are 2,048 and 32 tokens against one whose are 256 and 128.
1. **(derive) The compute-bound limit.** Derive the compute-bound limit in
   which colocation cannot be beaten, and the condition on the time-per-token
   objective under which disaggregation can win.
1. **(measure) Throttle the staging copy.** Throttle the staging copy to
   emulate links of 1 to 16 GB/s on the hand-off toy and locate the bandwidth
   at which the split crosses colocation, against the derived break-even
   $\beta^\ast = k\_{\text{KV}} P\_{\text{eff}}/(2N)$.
1. **(measure) The prefill pool's tensor degree.** Measure time to first token
   under 2-way against 4-way tensor parallelism in the prefill pool at a fixed
   decode pool, and say what the transfer's exposed time does to the
   comparison.
1. **(open) A router for the split system.** Build a router that sends a
   request to the prefill pool only when its prefix is not already cached in a
   decode replica (30.6), and report the saved prefill and the hit rate on the
   Mooncake agent excerpt.
1. **(check) The cache bytes and the two pools' weights.** Compute the cache
   bytes of a 4,096-token Qwen3-30B-A3B prompt and the decode cache capacity
   a 2-way tensor group has on a 40 GB A100 after its 30.5 GB of weights;
   explain why disaggregation shrinks the decode pool's cache.
1. **(check) Hidden or exposed?** For a link at 5 GB/s, compute the hidden
   threshold, the transfer time and the exposed time of the 4,096-token
   prompt, and state which of the three links of the worked case it sits
   between.

## Serving Many Adapters <a id="sec_lm_multi_model_serving" name="sec_lm_multi_model_serving"></a>

The reader has eight adapters from Chapter 24 on one base model. The opening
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
[Low-Rank Adaptation](08_finetuning.md#sec_lm_lora) and are not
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

Adding adapters to 30.2's ragged step is small in the model and large in the
scheduler. The `d2l.StepBatch` of
[Continuous Batching and Chunked Prefill](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching)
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
ones. The hit rate of the pool is the cache hit rate of 30.4 applied to a
uniform-size item with request probability by popularity; Che's approximation
predicts it, and the notebook's pool of 16 slots over 64 adapters under Zipf
popularity is the same curve as 30.4's capacity sweep: the measured hit rate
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
[When Two Requests May Share](14_serving-01-workloads-and-service-objectives.md#prefix-when)
requires: `d2l.RadixCache(key_prefix=...)` takes the adapter id as part of the
key's prefix for the lookup, and `d2l.TieredKV`'s and the host tier's blocks
inherit the same key. Two requests share a cached prefix only when they carry
the same adapter (or both carry none); a base-model request never shares with
an adapted one; and an adapter's own requests share its prefix as 30.4
describes. The notebook's correctness cell caches a prefix under adapter $a$,
shows the hit for $a$, the miss for $b$, and shows once — as a negative
test — that a cache constructed without the adapter in its key returns wrong
tokens for $b$. The correctness test is part of the prefix cache's contract,
not an optimization: an engine that serves many adapters has one cache per
key space, and the shared base weights are the only thing the adapters share.

The key's shape matters for the cache's memory as well as its correctness. A
prefix cached under adapter $a$ is stored once in the GPU pool (or host tier)
and reused by every request under $a$; the adapter's own cache can be shared
across its requests exactly as 30.4's radix tree shares a base model's
prompt, and the per-adapter key prefix is one more field in the hash chain of
30.4's page hashes. A server with 64 adapters and a shared system prompt does
not hold 64 copies of the prompt's blocks when adapters differ — it holds one
copy per adapter that has actually used the prompt, which is the price of the
exact answer: each adapter's keys and values for the prompt are different, so
each adapter's cache entry is distinct. Unified paging makes those per-adapter
entries and the adapter weights compete for the same pool's slots; eviction
must treat a cache block shared by many of an adapter's requests as more
valuable than a private one, and the prefix cache's reference counts from
30.3 decide when a per-adapter block can be freed.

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
`lm-lora-r1-demo` of 24.4 zero-padded to 16 for correctness; the pool holds 16
slots over 64 adapters in host memory. The correctness cell checks that each
mode equals the merged-weight output for each adapter's tokens (float32,
`atol = rtol = 1e-5`), equals PEFT for one adapter, and equals the base for
tokens with adapter id $-1$; the prefix cache cell checks the hit under
adapter $a$, the miss under adapter $b$, and the cache without the key
returning wrong tokens once. The microbenchmark measures step time at $T =
32$ for $A\_{\text{dist}}$ in $\lbrace 1, 2, 4, 8, 16, 32 \rbrace$ under
grouped, gathered, dense-masked, base-only and serial-merge modes, and fits
the slope against the ideal 0.0229 per adapter. The curves run the 30.2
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
`d2l.add_lora` of 24.4, `d2l.RaggedLM`, `d2l.StepBatch.adapter_ids`,
`d2l.ContinuousScheduler`, `d2l.ServeStepModel` and `d2l.SimExecutor` of
30.2, `d2l.RadixCache(key_prefix=...)` and `d2l.che_hit_rate` of 30.4,
`d2l.replay` and `d2l.latency_report` of 30.1, and the hardware chapter's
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
the correctness adapter is the trained rank-8 `lm-lora-r1-demo` of 24.4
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
exercises. The curves run the 30.2 scheduler with adapters assigned by Zipf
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

The notebook's statistical protocol is 30.1's: each microbenchmark point is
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
[Low-Rank Adaptation](08_finetuning.md#sec_lm_lora)'s — the
`d2l.LoRALinear` and `d2l.add_lora` of 24.4 — and the low-rank update itself
is the SVD low-rank approximation's relative in
[Singular Value Decomposition and Low-Rank Approximation](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank).

The rest of the chapter is the section's neighbourhood. The ragged step, the
`StepBatch` and the scheduler are
[Continuous Batching and Chunked Prefill](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching)'s;
the prefix cache keys and Che's approximation are
[Prefix Caching and Shared-Prefix Workloads](14_serving-01-workloads-and-service-objectives.md#sec_lm_prefix_caching)'s;
the cache blocks that share a pool with adapter weights are
[Paged KV Memory](14_serving-01-workloads-and-service-objectives.md#sec_lm_paged_kv)'s;
the objectives and goodput curves are 30.1's; the tensor-parallel and
expert-parallel layouts a multi-adapter server runs on are
[Tensor and Expert Parallelism for Serving](14_serving-02-scheduling-under-overload.md#sec_lm_distributed_serving)'s;
the hardware chapter's decode bound is why the bytes per distinct adapter,
not the arithmetic, set the cost at decode
([The Decode Step](06_hardware.md#subsec_lm_hw_decode_step)),
and its host-to-device bandwidth is the load-time row. The appendix's
[Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
holds the engine landscape; CMU 11-868's LoRA and QLoRA lecture is the course
relative, Thinking Machines' *LoRA Without Regret* is the quality relative
cited from 24.4, and [Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)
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
interaction of adapter pools with preemption and overload (30.5) beyond the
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
coexists with the expert-parallel layouts of 30.7 are the resource-management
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
