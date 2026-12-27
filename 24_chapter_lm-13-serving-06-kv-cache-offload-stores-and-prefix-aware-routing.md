## KV-Cache Offload, Stores and Prefix-Aware Routing <a id="sec_lm_kv_stores" name="sec_lm_kv_stores"></a>

The reader has 13.4's prefix cache, whose hit rate falls as the GPU pool fills,
and 13.5's swap, which moves blocks to host memory and back. The opening cell
prints, for the Mooncake agent excerpt, the hit rate with a 2 GiB GPU pool,
with 8 GiB, and with a 2 GiB pool backed by 8 GiB of host memory, beside the
measured reload time and the recompute time of a 1,024-token prefix. The first
two numbers are the capacity pressure of
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching)
read at two pool sizes; the third adds a tier the GPU does not hold. When does
reloading beat recomputing, and how far can a cache be from the GPU? The
answer is a tier ladder whose comparison is reload against recompute at each
rung, with a transfer that can hide behind prefill when the link is fast
enough. What happens when there are four replicas and a prefix is on only one
of them? That is the routing and global-store half of the section, where the
cache stops being one GPU's table and becomes a store across replicas.

### Tiers of a Cache <a id="kvstore-tiers" name="kvstore-tiers"></a>

A cache block can live in any of the tiers the hardware chapter's
[Memory and Storage Tiers](24_chapter_lm-05-hardware.md#subsec_lm_hw_tier_ladder)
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
one radix tree. The tree of 13.4 is unchanged — the same page-aligned nodes,
the same match, lock, insert and evict rules, the same reference counts — and
each node's blocks are marked with the tier they live in. A **GPU hit** matches
a node whose blocks are in HBM; the request reads them directly, the same hit
13.4 measured. A **host hit** matches a node whose blocks have been demoted to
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
Let $H(C)$ be the Che hit probability of 13.4 at a capacity of $C$ items —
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
positions with the same values, the invariant of 13.3's allocator, and the
notebook's test checks that a request promoted from the host tier produces
logits equal to an uninterrupted run under 12.3's `det_mode` contract; the same
`adopt_prefix` call that 13.4 used for a shared prefix and 13.8 uses for a
disaggregated hand-off is the operation. Pinned memory is required for the
host tier: a pageable host buffer's copy is slower and can block the copy
engine while the OS faults pages, so the notebook allocates the host tier with
pinned memory, shows the pageable copy once as the slow row of the tier
timings, and never uses it in a hit-rate arm.

The tier's ownership stays with the same reference bookkeeping of 13.3 and
13.4. A node's block has one location — a GPU block id or a host buffer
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
/ P\_{\text{eff}}$ at the fitted rate of 13.2's step model (the prefill of one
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
[Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#overload-derivation),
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
[Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
reuses for its pool-to-pool hand-off. [Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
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
12.7's tasks. **CacheBlend** keeps the no-compression, exact-storage cache but
changes what can be reused: it retrieves **non-prefix** chunks from other
requests' caches — a RAG passage that sits in the middle of a prompt, not at
position zero — and **partially recomputes** a fraction of the tokens or layers
around the spliced chunks so that the cross-attention between chunks is
restored; it is an approximate reuse with an accuracy measurement, not the
exact prefix reuse of 13.4, and it is named as the one-difference relative
because it shares the store and transfer machinery while giving up the exact
key and position condition of
[When Two Requests May Share](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#prefix-when).
Both relatives are described in one paragraph each and not built.

The two relatives answer different failures. CacheGen answers a link below the
reload threshold or a host tier whose bandwidth is not enough: compression
multiplies the effective link bandwidth by the number of bytes saved per byte
sent, so a link at half the threshold can win if the cache compresses by two,
at the price of the quality band the bit rate was chosen for. Its quality is
measured on the model's own tasks, not inferred from a reconstruction error,
because a small per-element error can compound through attention over a long
prefix. CacheBlend answers a workload whose reuse is high but not prefix —
retrieved passages placed mid-prompt, where 13.4's key and absolute-position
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
load counter is driven by 13.2's step model. The metrics are the hit rate and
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
13.4 exact — the store's blocks are adopted at the same logical positions —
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
`d2l.TieredKV`, a host tier of pinned blocks under 13.4's radix tree; the
workloads are the Mooncake conversation and tool-and-agent excerpts with
their windows, seeds and downscaling statements. The opening cell prints, for
the agent excerpt, the hit rate with a 2 GiB GPU pool, 8 GiB, and 2 GiB plus
8 GiB of host memory, beside the measured reload and recompute times of a
1,024-token prefix. The calibration cell measures the reload time from pinned
host memory and from an NVMe file (with the page cache dropped first) for
prefix lengths 64 to 4,096, against recompute on the same lengths, and prints
the predicted break-even from 13.2's fitted $P\_{\text{eff}}$ and the hardware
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
`RadixCache` with a load counter driven by 13.2's step model; the hit rate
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
13.3, `d2l.RadixCache`, `d2l.che_hit_rate` and `d2l.oracle_hit_rate` of 13.4,
`d2l.swap_blocks` of 13.5, `d2l.ServeStepModel` of 13.2, `d2l.OpenAIServer` and
`d2l.replay` of 13.1, and the hardware chapter's `alpha_beta.json` link rows
and `tiers.json`.

<!-- Figure slot: fig_lm_kvstore_tiers: GPU, host, NVMe and a remote store with their bandwidths, and one request's prefix found in the second tier. -->
<!-- Figure slot: fig_lm_kvstore_routing: four replicas with different cached prefixes, a request routed to the one that holds its prefix against the least loaded. -->
<!-- Figure slot: fig_lm_kvstore_curves: hit rate and tail time to first token against GPU capacity with and without the host tier, and hit rate against load imbalance by routing policy. -->

### The Two-Tier Hit Rate as a Mixture <a id="kvstore-derivation" name="kvstore-derivation"></a>

The two-tier prediction applies Che's approximation of 13.4 at two capacities.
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
64 to 4,096, and the predicted break-even from 13.2's fitted $P\_{\text{eff}}$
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
13.5 — is the migration relative. **CacheGen** is the compression-for-transfer
relative, delta-coding and quantizing the cache at a quality-aware bit rate,
and **CacheBlend** is the non-prefix reuse relative with partial recomputation;
both are described in one paragraph and not implemented. The tier ladder and
the transfer-hides-behind-compute condition are the hardware chapter's
[Memory and Storage Tiers](24_chapter_lm-05-hardware.md#subsec_lm_hw_tier_ladder)
and [The Offload Condition](24_chapter_lm-05-hardware.md#subsec_lm_hw_offload);
the Che approximation and the two-tier mixture are
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching)'s,
the swap break-even is
[Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#sec_lm_overload_scheduling)'s,
and the blocks are [Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv)'s.

The rest of the chapter is the store's neighbourhood. The ragged step and
scheduler are
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)'s;
the queueing and load-balance metrics are 13.1's; the prefill-pool hand-off
that imports `d2l.kv_transfer_time` and reuses the same reload threshold is
[Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation);
the prefix-cache conditions a global store must keep are
[When Two Requests May Share](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#prefix-when);
the quantized cache that would reduce every tier's bytes is
[KV-Cache Quantization](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization);
and the CacheBlend exercise's tasks are
[KV-Cache Eviction and Selective Reading](24_chapter_lm-12-inference-07-kv-cache-eviction-and-selective-reading.md#sec_lm_kv_eviction)'s.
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
no quality measurement; the delta-code exercise is a small preview on 12.7's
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
12.7's tasks, is the exercise; a production-quality study would choose the bit
rate per layer and per model, stream the compressed layers behind a prefill,
and check the attention's accuracy against the recompute arm on long
contexts.

**Promotion and demotion policy.** Promotion on first hit spends GPU pool and
host traffic on every reused prefix; promotion on second hit keeps one-off
reuses in the host tier or recomputes them, at the cost of missing the first
reuse's GPU benefit. The optimal policy depends on the reuse distribution,
the GPU pool's pressure and the host link's traffic; a policy that tracks
each node's hit count and promotes by count or by recency, an admission rule
for the host tier, and the interaction with 13.4's longest-prefix-match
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
between replicas (13.5's Llumnix) and a prefix handed from a prefill pool to a
decode pool (13.8) both use the same `kv_transfer_time` and the same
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
   the exact prefix sharing of 13.4. Measure quality on the served tasks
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
   with a simple delta code on keys and measure the quality change on 12.7's
   tasks at two bit rates (the CacheGen idea at small scale).
1. **(check) The crossing in $n$.** Using the reload model
   $T\_{\text{reload}} = \alpha + n k\_{\text{KV}} / \beta\_{\text{link}}$
   and the recompute model $T\_{\text{recompute}} = \alpha' + 2 N n /
   P\_{\text{eff}}$, compute the crossing $n^\ast$ for Qwen3-0.6B on a 25 GB/s
   host link and say what the measured crossing in the calibration cell
   reflects.
