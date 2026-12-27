## Prefill and Decode Disaggregation <a id="sec_lm_disaggregation" name="sec_lm_disaggregation"></a>

The reader has 13.2's chunked prefill, which bounds the stall that a long
prompt causes but still spends decode steps on prompt tokens, and 13.7's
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
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)
absorbs prefill tokens in the memory-bound decode step for free only up to the
free chunk $c\_\text{free} = P/\beta - n\_\text{dec}$; past it the step's
compute term grows with the chunk, and every decode row's inter-token latency
grows with it. That is 13.2's stall rate in another form: even with the free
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
hardware chapter's [Training, Prefill and Decode Workloads](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step);
it wants compute and, on a node, a high tensor degree that splits the long
matrix products across GPUs. Decode generates one token per step, reads the
weights and the cache at an intensity of about one operation per byte, and
runs on the memory roof; it wants cache capacity and a large batch, and its
step time is dominated by the bytes read, not the arithmetic. One layout
serves neither well: a tensor degree chosen for prefill's compute leaves the
decode pool's cache replicated (13.7's head-replication rule) and its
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
tensor groups on the eight A100s of 13.7, a colocated layout of four replicas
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
13.6 reload time $\alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$ per
request's bytes, where $\beta\_{\text{link}}$ is the link between the pools —
NVLink or RDMA inside the node, a network between nodes — and $\alpha$ the
fixed latency of the connector and the copy. The transfer is **hidden** behind
the prefill when it is pipelined layer by layer: the thread of prompt tokens
through the model computes layer $l$ while layer $l - 1$'s cache moves, and
the exposed time is $\tau\_x + \max(0, T\_x - T\_{\text{pre}})$ with $\tau\_x =
T\_x/L$ the first layer's transfer and $T\_{\text{pre}}$ the prompt's prefill
time; it is hidden apart from the first layer's latency when
$\beta\_{\text{link}} \ge k\_{\text{KV}} P\_{\text{eff}} / (2N)$, the same
threshold as 13.6's reload, now applied per request. A link below the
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
is 13.6's prefix-aware routing applied to the split system. Which pool a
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
`d2l.ContinuousScheduler.add(req, prefilled=True)` — the hook 13.2 defined for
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
$t\_s(b, b n\_{\text{in}}/m)$ of 13.2's `ServeStepModel`. The colocated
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
each replica a 13.2 scheduler over `SimExecutor`, with `d2l.kv_transfer_time`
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
chain-of-thought traces of 13.1's Mooncake excerpt statistics — shift the
ratio further toward the decode pool, because each request spends many more
decode steps than its prompt's prefill time. Agent workloads with repeated
prefixes shift the other way: when the prefix cache hits, the effective
prompt $n\_{\text{in}}$ shrinks to the uncached suffix, $\tau\_p$ falls, and
the prefill pool's share of GPUs shrinks — which is why the cached prefix's
placement matters to the ratio, and why 13.6's cache-aware router and the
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
the fluid model predicts it. The T3 run is the node of 13.7 — eight A100
40 GB GPUs — with vLLM and NIXL transfer over the node's links; the colocated
layout is four replicas of 2-way tensor parallelism, and the splits are one
prefill and three decode groups, two and two, and three and one, all 2-way
groups. The workloads are the Azure conversation trace and the Azure code
trace; loads run from 0.5 to 1.3 of saturation for 60 seconds plus a drain,
the objectives are scaled from idle probes, and goodput is recomputed offline
at three objective scales from the recorded per-request latencies. The
predictions cell runs the fluid model and `d2l.ClusterSim` — the colocated
layout and the three splits, each replica a 13.2 scheduler over `SimExecutor`,
with `d2l.kv_transfer_time` on the measured link — over a grid of
prompt-to-output ratios and objective scales before the logs are loaded, and
the resulting crossover map is committed.

The T2 pair runs Qwen3-0.6B on `PagedKV` with 13.2's scheduler: one colocated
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
`d2l.ReplicaRouter` of 13.6, `d2l.ContinuousScheduler.add(req,
prefilled=True)`, `d2l.ServeStepModel` and `d2l.SimExecutor` of 13.2,
`d2l.PagedKV` of 13.3, `d2l.MoEServeStepModel` and the layout rows of 13.7,
`d2l.launch` of 6.1, and the hardware chapter's link rows.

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

which is 13.6's reload threshold restated per request, the $n$ cancelling.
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
run is the 8-GPU A100 40 GB node of 13.7, with vLLM at its pinned version and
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
with. The T2 pair runs Qwen3-0.6B on `PagedKV` with 13.2's scheduler, one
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
chapter's [Training, Prefill and Decode Workloads](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step)
and [The Throughput-Interactivity Frontier](24_chapter_lm-05-hardware.md#subsec_lm_hw_frontier)
give the two phases' roofs and the frontier; the chunked prefill and the
token budget are
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)'s;
the reload bound, the tier ladder and the prefix-aware router are
[KV-Cache Offload, Stores and Prefix-Aware Routing](24_chapter_lm-13-serving-06-kv-cache-offload-stores-and-prefix-aware-routing.md#sec_lm_kv_stores)'s;
the layouts the pools are built from are
[Tensor and Expert Parallelism for Serving](24_chapter_lm-13-serving-07-tensor-and-expert-parallelism-for-serving.md#sec_lm_distributed_serving)'s;
the blocks that move are
[Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv)'s;
the scheduler hook `add(req, prefilled=True)` and the step model are
13.2's; the objectives and the goodput curves are 13.1's; the cache that a
prefix may belong to either pool is
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching)'s;
the overload and migration policies are
[Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#sec_lm_overload_scheduling)'s;
and **How To Scale Your Model**'s inference chapter gives the sharded-decode
algebra the fluid model reuses. The appendix's
[Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
is where the engine landscape and the client's view of a disaggregated server
belong.

### Limits of the Evidence <a id="pd-limits" name="pd-limits"></a>

The evidence is one node, two traces and one pair. The T3 node is eight A100
40 GB GPUs in the BF16-only configuration of 13.7, with the 2-way tensor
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

The T2 pair is Qwen3-0.6B on `PagedKV` with 13.2's scheduler, not the 30B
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
— with 13.6's cache-aware placement and the decode replicas' hit counters —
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
the closing question leaves to a system that combines 13.4, 13.6 and this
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
   `ClusterSim` — each replica a 13.2 scheduler over `SimExecutor` with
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
  lengthens every decode step (13.2's stall rate in another form), prefill is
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
   decode replica (13.6), and report the saved prefill and the hit rate on the
   Mooncake agent excerpt.
1. **(check) The cache bytes and the two pools' weights.** Compute the cache
   bytes of a 4,096-token Qwen3-30B-A3B prompt and the decode cache capacity
   a 2-way tensor group has on a 40 GB A100 after its 30.5 GB of weights;
   explain why disaggregation shrinks the decode pool's cache.
1. **(check) Hidden or exposed?** For a link at 5 GB/s, compute the hidden
   threshold, the transfer time and the exposed time of the 4,096-token
   prompt, and state which of the three links of the worked case it sits
   between.
