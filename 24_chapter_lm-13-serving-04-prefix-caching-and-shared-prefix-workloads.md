## Prefix Caching and Shared-Prefix Workloads <a id="sec_lm_prefix_caching" name="sec_lm_prefix_caching"></a>

The reader runs 13.3's engine on a trace in which every request starts with the
same 512-token system prompt. The opening cell counts the prefill tokens
recomputed: every request pays for the prompt again, 512 tokens each time
against a cache that could hold them for all of them. The question is which
requests may share a prefix and how the shared blocks are found quickly; the
answer is a radix tree over page-aligned token runs whose hits are a property
of the workload, stored as blocks by the allocator of
[Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv).
The closing question — what happens when the shared blocks do not fit on the
GPU — is the store and routing problem of
[KV-Cache Offload, Stores and Prefix-Aware Routing](24_chapter_lm-13-serving-06-kv-cache-offload-stores-and-prefix-aware-routing.md#sec_lm_kv_stores).

### When Two Requests May Share <a id="prefix-when" name="prefix-when"></a>

Two requests may share cached blocks only when the blocks hold the same keys
and values a shared computation would have produced. Five conditions make that
true, and a cache key that omits any of them returns another request's state as
if it were this request's. **Same weights**: two different checkpoints produce
different activations and different caches, so the model's identity and version
are part of the key. **Same adapter**: a low-rank adapter changes every layer's
keys and values, so a request running under adapter $a$ cannot read blocks
computed under the base or under adapter $b$; the adapter's identity is part of
the key, which is the correctness constraint of
[Serving Many Adapters](24_chapter_lm-13-serving-09-serving-many-adapters.md#sec_lm_multi_model_serving).
**Same tokens at the same absolute positions**: the keys of a token depend on
its absolute position through the rotary embedding, as
[Positional Information](16_chapter_attention-02-positional-information.md#sec_positional-information)
derives, so the same token at position 3 and at position 515 produces
different keys. A prefix — two prompts that begin with the same token sequence
from position 0 — satisfies this by construction; a shared *substring* in the
middle of two prompts does not, and reusing it would be approximate rather
than exact (a pointer to the non-prefix reuse literature, not a method of this
section). **Same execution configuration**: the cache's dtype, the cache's
quantization scheme, the attention scheme and any prompt-side modifier (a chat
template version, a reasoning-mode prefix) must match, because they change what
is stored in the block. And **page alignment**: sharing happens in whole pages
of the radix tree below, so the shared prefix must be a whole number of pages.

| key field | why it must match | where it comes from |
|---|---|---|
| model and version | different weights produce different keys and values | the served checkpoint |
| adapter id | LoRA changes keys and values in every layer | the request's adapter (13.9) |
| token ids of the prefix | the prefix is the content being shared | tokenizer and chat template |
| absolute positions from zero | rotary keys depend on absolute position | the prompt's positions |
| cache dtype and quantization | different storage formats hold different bits | the cache configuration (12.6) |
| attention scheme and prompt modifier | sliding window or prefix text changes the keys | the model configuration and system prompt |
| cache salt | namespaces tenants and separates otherwise identical prompts | the server's per-tenant salt |

A concrete position example makes the condition vivid. A request whose system prompt is the first 512 tokens of its prompt has matched the cached system prompt at positions 0 to 511; a second request that prepends a 128-token instruction before the same system prompt puts the same tokens at positions 128 to 639, and its keys are different at every layer. The radix tree would not match the second request at all, because its first page hash differs, and even a token-level cache could not use the system prompt's blocks without recomputing the keys for the shifted positions. The same check rejects a shared substring later in two prompts and a shared suffix; the prefix is the only reuse that keeps absolute positions identical by construction.

The key is not only a correctness device; it is a privacy boundary. Two
tenants sending the same 512-token system prompt would share blocks if the key
did not separate them, which leaks timing information about the other tenant's
requests — a hit is observable in the time to first token — and mixes
organizations' states in one pool. vLLM's `cache_salt` adds an arbitrary string
to the block hash for exactly this reason; the benchmark's engines keep separate
salts per tenant where tenants are distinguished, and the section says what the
key contains because a cache whose key omits the adapter or the salt is a
correctness and privacy bug, not a tuning choice. The hash of a page is chained
from its parent's hash, so the key is over the whole prefix a page sits on
rather than over the page alone, and two pages with the same tokens at
different points of two prompts never collide.

### The Radix Tree over Page-Aligned Runs <a id="prefix-radix" name="prefix-radix"></a>

The prefix cache is a **radix tree** whose nodes are page-aligned token runs.
The root is the empty prefix. A node's key is a sequence of page hashes — one
page is $B$ tokens, 16 in this chapter — and a node stands for the prefix from
the root through its key. A path from the root spells a token prefix that some
request has computed; the node's blocks are the pages holding the keys and
values of that prefix's last page, obtained from the allocator of 13.3. A
**match** walks from the root comparing the request's next page hash with the
children's keys; it returns the deepest node the request matches and the number
of matched tokens, always a multiple of the page size. An **insert** adds the
request's remaining pages as a new path, splitting a node at a page boundary
when the request matches part of an existing node's key and diverges before
its end, so no node ever begins or ends inside a page. A **lock** marks the
path of a running sequence's matched node so eviction cannot take its blocks
while the sequence runs; an **unlock** releases the path when the sequence
retires. **Eviction** removes unlocked leaves in least-recently-used order, and
only leaves: a node cannot be evicted while a child in the tree still holds a
path through it, so a node outlives its descendants or falls with the last of
them.

Three rules of the tree are worth stating because the tests encode them and a
naive implementation gets each wrong. First, a **full-prompt hit is capped at
`len - 1`**: a request's prompt is never allowed to match all of its own
tokens, even when every page of it is in the tree, because the last prompt
token's logits are needed to sample the first output token. The matched length
is the largest multiple of the page size not exceeding $n - 1$ for a prompt of
$n$ tokens, so a fully cached 512-token prompt at $B = 16$ matches $496$ tokens
(31 pages) and recomputes the last 16-token page; the cap costs one page of
recomputation and guarantees a request always runs at least one token's
forward pass to obtain logits. Second, **only full pages are cached**: a
partial page at the tail of a prompt is never inserted, because its keys would
depend on whichever tokens filled the rest of the page and because the page's
hash would not be reproducible; a request whose prompt ends mid-page recomputes
that page. Third, **insertion happens after the step that computed the
tokens**: a prompt's pages enter the tree after the prefill chunk that produced
them has run, so two identical prompts admitted in the same step find nothing
in the tree, compute their pages independently, and insert the same path — the
second insert finds the path and takes a reference rather than duplicating.
The full-prompt cap and the after-the-step rule are the two places where a
request's own page can be recomputed even though the cache is on.

Ownership of a block has two kinds of reference, both counted by the
allocator's reference counts. The tree holds one reference to every block
along every live node's path, and each running sequence holds one reference to
every block of its matched prefix and its own pages. A block shared by the
tree and three running sequences has a reference count of four; when a
sequence retires, its references drop and the block stays alive in the tree;
when eviction removes a leaf, the tree's reference drops and the block stays
alive while any running sequence still holds it. Eviction therefore frees only
blocks with no tree reference and no running reference; `d2l.RadixCache` is
built on `d2l.BlockAllocator` and `d2l.PagedKV`'s `fork` and `adopt_prefix`
operations, and its methods are `match`, `lock`, `unlock`, `insert`, `evict`
and `stats`. The figure `fig_lm_prefix_radix` draws a tree for six prompts
with page-aligned nodes, their locks and reference counts.

A walk makes the rules concrete. Six prompts all begin with the same 512-token system prompt; requests 1 and 2 continue with the same continuation page while request 3 continues with a different one. After request 1 inserts its pages, the tree has a chain of 32 nodes for the system prompt and nodes beyond it for the first continuation page. Request 2's match walks the 32 system-prompt page hashes and then the continuation page that agrees, and stops at its own last page (capped at `len - 1`). Request 3's match walks the 32 system-prompt pages and stops before the differing page; insert splits the path at page 32 and adds a new child for its continuation. A request whose prompt ends at 512 tokens matches 496 tokens and recomputes its last page. Each page's hash is chained from its parent's hash, the page's token ids and the extra keys of the key table, so a match on page $j$ can never reuse a page with the same tokens under a different prefix; the node stores the hash, the block id it resolves to and the reference and lock counters. `stats` reports matches, hits, evictions and the tree's nodes so that the oracle comparison and the capacity sweep read the same counters.

The two production forms of the same tree differ in granularity. vLLM's
**hash-chained blocks** are a hash table keyed by the chained hash of the page
and its parents, with the block size as the page size (16 by default) and the
extra keys — adapter name, cache dtype, cache salt — folded into the hash;
matching a request walks its page hashes through the table one page at a time,
which is the radix tree's match without a tree of nodes. SGLang's **Radix
Attention** is a token-level radix tree whose page size is 1 token: every token
is matchable, so a hit can share any common prefix, at the cost of a node and
hash lookup per token and a larger metadata footprint. Both are the same trie
at different granularity, and both must put the extra keys in the key. A page
size 1 reports higher hit rates on the same trace than a page size 16 — the
gate-level granularity catches partial-page agreement — and the notebook
compares them only at equal page size, since the hit rate's page-size
sensitivity would otherwise be mistaken for a cache-policy difference.

The tree also supplies a second, scheduling-level policy: **cache-aware
admission**. First-come-first-served admission takes the waiting requests in
arrival order, so a request whose prefix is already cached may wait behind a
longer uncached prompt that evicts it; **longest-prefix-match** admission
orders the waiting queue by the matched prefix length each request would get,
served first, with an **aging term** that raises a request's priority the
longer it has waited so that an unlucky short-prefix request cannot starve.
The scheduler of
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)
gains the `'lpm'` ordering as its waiting-queue policy; the trade is a higher
hit rate and lower prefill work against a longer maximum wait for the requests
that lose the ordering, which is why the notebook reports the maximum wait next
to the hit rate and why the aging parameter is the subject of an exercise.

### The Workloads That Share Most <a id="prefix-workloads" name="prefix-workloads"></a>

The gain from a prefix cache is a property of the workload rather than of the
cache: how much of a request's prompt is shared with earlier requests at the
same positions, and whether the shared blocks are still resident when the
request arrives. Three workload families share the most, and the notebook's
three workloads are these. **Multi-turn chat** grows its prefix by one turn:
each turn's prompt is the previous turn's prompt plus the assistant's reply
plus the new user message, so the previous conversation is a shared prefix and
the hit covers it except for the new turn's tokens and the last page. With a
stable chat template, a long conversation's turns share thousands of tokens;
with a template that changes the system prompt or the role markers between
turns, the shared prefix breaks at the change and the hit falls to the stable
part. **Agents** re-send the whole context at every tool call: a tool call's
result is appended to the context and the whole context is sent again, so the
hit approaches the entire previous prompt and the cache must survive the
tool's latency — seconds of wall time during which other requests may evict
the blocks. The Mooncake tool-and-agent excerpt's arrival timestamps carry
those tool-call gaps, and the open exercise measures the delay at which keeping
a request's blocks stops paying against re-prefilling them. **Parallel
samples** draw $n$ outputs from one prompt: the prompt's blocks are computed
once, forked with copy-on-write to the $n$ samples (13.3), and read once for
all $n$ rows by the shared-prefix attention kernel below; the group sampling of
[Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems) and the best-of-$n$
sampling of reasoning models are this workload, and their $n$ suffixes are
where the copies happen.

The traces sort the workload families by how much of a request is shared. On the clipped Azure conversation trace a prompt often begins with a short system message and then a unique user turn, so consecutive requests share little beyond the template; the opening cell's fixed 512-token prompt is the controlled extreme. On the Mooncake tool-and-agent excerpt almost every request repeats the previous context plus a tool result, and the excerpt's hash ids make the reused blocks explicit; its hit rate is far above the conversation trace's — the direction the trace structure dictates and the notebook measures. Parallel samples share the whole prompt for all $n$ outputs and have the highest shared fraction per token of prefill: every sample after the first reads the prompt's blocks and prefills only its own suffix.

| workload | shared part of a request | what breaks the hit | dominant risk |
|---|---|---|---|
| multi-turn chat | all previous turns | template or system-prompt change | turns' growth outgrowing the cache |
| agent loop | the whole context before the tool call | eviction during the tool's latency | tool latency longer than the block's residency |
| parallel samples | the prompt, forked to $n$ outputs | copy-on-write on the first divergent token | prefix read repeated per row without a shared kernel |
| shared system prompt | the fixed prompt (the opening cell's 512 tokens) | a per-request prefix before the prompt | capacity pressure on the shared blocks |

The opening cell's trace is the simplest of these: every request starts with
the same 512-token system prompt and then appends a unique suffix. With the
cache off, every request pays 512 prefill tokens; with the cache on and the
prompt inserted after the first request, every later request matches 496 of
the 512 tokens at $B = 16$ and recomputes the last page. The number the cell
prints is the count of recomputed tokens as a fraction of the 512 the prompt
costs — a fraction that starts at one and falls toward one page over the
measurement — and the closing question is what happens to that fraction when
the shared prompt's blocks are evicted under capacity pressure and the next
request pays the 512 again. The rest of this section answers the first part;
the store and routing tiers of 13.6 answer the second.

### Predicting the Hit Rate <a id="prefix-hitrate" name="prefix-hitrate"></a>

Two predictions bracket a prefix cache's hit rate. The **oracle**,
`d2l.oracle_hit_rate`, is the hit rate a cache of unbounded capacity would get
on the same request stream: it walks the stream in arrival order, inserts every
request's full pages after the request, and scores each request's match as the
length of its prefix that is already in the tree (capped at `len - 1` and
rounded down to pages). The oracle is exact — the measured hit tokens of an
actual cache whose pool holds every block must equal the oracle exactly — and
it is the upper bound any finite cache can reach; its two uses are the
correctness check on the tree's match and insert rules and the denominator of
the capacity sweep's hit-rate curves. When the measured hit count at unbounded
capacity differs from the oracle by any token, the tree has a bug: a missplit
node, a lock that failed, a partial page inserted, or a prompt inserted before
its step ran. The oracle needs no distribution and makes no approximation; it
is the workload's reuse structure read from the trace.

Under least-recently-used eviction with a capacity of $C$ pages, the **Che
approximation** predicts the hit probability of each item from its request
rate. Let items $i = 1, \dots, K$ — pages, or whole system prompts, depending
on the granularity — be requested as independent streams with rates
$\lambda\_i$, sharing a cache of capacity $C$ items under LRU. Che's
approximation asserts that item $i$ is present at a random request with
probability about $1 - e^{-\lambda\_i T\_C}$, where the **characteristic
time** $T\_C$ solves the capacity equation

$$\sum\_i \left(1 - e^{-\lambda\_i T\_C}\right) = C.$$

The left side is the expected occupancy of the cache if every item stays
resident for a time $T\_C$ after its last request; the solution $T\_C$ is the
cache's characteristic residence time — the time on the clock at which the
sum of items seen within $T\_C$ equals the capacity. The hit probability of
item $i$ is then its chance of having been requested within the last $T\_C$,
and the request-weighted hit probability over all requests is
$\sum\_i p\_i (1 - e^{-\lambda\_i T\_C})$ with $p\_i = \lambda\_i/\sum\_j
\lambda\_j$. The expected prefill saved per request is the hit length times
the prefill cost per token, and the first-order time to first token falls by

$$t\_p(n) - t\_p(n - \text{hit}),$$

where $t\_p$ is the prefill time of the ragged step and the hit is the matched
length. [Che's Approximation Derived](#prefix-che) writes the characteristic-
time argument out, and the derivation is checked against the simulator's
hit-rate curve for the Zipf set over capacity; Che's approximation is a model
of LRU, not an identity like the oracle, and it tracks the simulated curve
within its band rather than equalling it.

The first-order saving is the reason the cache is worth its complexity. If a
prompt of $n$ tokens matches $h$ tokens, the request's prefill skips the
compute of $h$ tokens — $2 N h / P$ seconds at the weight-bound rate — and its
time to first token falls by about $t\_p(n) - t\_p(n - h)$, the difference
between the full-prompt prefill time and the remaining-prompt prefill time.
The attention over the $h$ cached keys still reads the cache and still costs
the memory traffic of the shared blocks, so the saving is on the compute term
and not on the cache-read term; at long prompts with a long matched prefix the
compute saving dominates the prefill, and at short prompts the fixed per-step
overhead caps the benefit. The model is first-order and the notebook checks
that the time to first token falls by the predicted difference where hits
occur, with the residual attributed to the chunked step's overhead and the
attention's cache read. On the opening cell's 512-token prompt, a 496-token hit
saves $496/512$ of the prompt's compute; on an agent loop where the hit is the
whole previous context, the saving per turn approaches the whole prompt's
prefill.

The two predictions fail in different directions, and the notebook reports both. The oracle overestimates any real cache because it never evicts; its gap to the measured hit rate at a pool fraction is the eviction loss, and the gap closes to zero as the capacity sweep approaches 100% of the pool, where the oracle is reproduced exactly. Che's approximation can be above or below the simulated LRU curve, because its mean field ignores the stack correlations of LRU, and the Zipf sweep is the check that it stays within the seed band on the traces where the popularity model holds. For the serving claim the relevant quantity is neither hit rate alone but the hit length weighted by the prefill saving: a cache can keep a high page hit rate by keeping short popular prefixes and still leave the long agent prompts missing, which is why the time-to-first-token curve is reported beside the hit-rate curve and why the page-size comparison holds the granularity fixed.

### Shared-Prefix Attention <a id="prefix-kernel" name="prefix-kernel"></a>

When $n$ rows share a prefix — the parallel samples forked from one prompt, or
the batch of requests that matched the same system prompt — the decode
attention of [Decode Attention Kernels](24_chapter_lm-12-inference-02-decode-attention-kernels.md#sec_lm_decode_kernels)
reads the shared prefix's blocks once per row if it runs the kernel once per
row. The **shared-prefix kernel** reads the prefix's blocks once for all $n$
rows: it tiles the $n$ queries of each head into one query block, walks the
prefix's key blocks once accumulating a partial softmax triple for each row
(with the row's query against the shared keys), and then walks each row's own
suffix blocks as the ordinary decode kernel does, merging the prefix's partial
triple with the suffix's. The merge is the online-softmax identity of
[Section 10.5](16_chapter_attention-02-positional-information.md#eq_online-softmax)
applied per row: the attention over the shared prefix and the row's suffix is
the union of the two key sets in any order. `d2l.shared_prefix_decode` is the
book's form of the read, built on 12.2's kernel; Hydragen and FlashInfer's
cascade inference are the production forms the cell names and does not build.

The saving is in cache reads and blocks. With $n$ samples of prompt length $P$
and suffix length $T$ (the prompt is the shared prefix and each sample's
generated tokens are its suffix), the independent rows read
$n (P + T) k\_{\text{KV}}$ bytes per step, while the shared-prefix kernel
reads $P k\_{\text{KV}}$ bytes of prefix once plus $n T k\_{\text{KV}}$ bytes
of suffixes: the prefix's bytes are read once instead of $n$ times, a saving
of $(n - 1) P k\_{\text{KV}}$ bytes per step. In blocks the prefix is
$\lfloor P/B \rfloor$ shared blocks plus $n \lceil T/B \rceil$ suffix blocks
rather than $n \lceil (P + T)/B \rceil$ blocks; the copy-on-write fork of 13.3
uses the same count. At $n = 8$, $P = 512$, $T = 128$ and Qwen3-0.6B's
$k\_{\text{KV}} = 114{,}688$ bytes, the independent rows read
$8 \times 640 \times 114{,}688 = 587$ MB per step and the shared kernel reads
$512 \times 114{,}688 + 8 \times 128 \times 114{,}688 = 58.7 + 117.4 = 176$ MB
— a 70% reduction in cache bytes, and the step time at $n$ in $\lbrace 1, 8,
32 \rbrace$ in the notebook's cell shows the step scaling as one prefix plus
$n$ suffixes rather than $n$ prefixes. The prefix blocks are
$512 \times 114{,}688 = 58.7$ MB, which is why 13.3's figure for a 512-token
shared prompt is the memory target of this kernel; the suffix reads scale with
$n$ and are the batch's own work.

The kernel is not only a decode optimization: a **full-prompt hit** still
recomputes the last prompt token, as the tree's cap requires, so the
shared-prefix kernel's row for a fully cached prompt batches the last token's
query against the prefix's blocks (the prefix is read once for all $n$ rows
even though each row needs its last token's logits) and then the $n$ sampled
suffixes start. The notebook's shared-prefix attention cell measures 12.2's
kernel reading the prefix blocks once for $n$ rows against $n$ independent
reads at $n$ in $\lbrace 1, 8, 32 \rbrace$, and compares the step times with
the byte ledger's prediction: one prefix plus $n$ suffixes, not $n$ prefixes.
The ledger row is the kernel's reading of `blocks_of` for the shared prefix
and the $n$ suffix tables; a row whose measured bytes contradict the ledger is
the same audit as 12.1's stage table.

### What the Notebook Measures <a id="prefix-notebook" name="prefix-notebook"></a>

The notebook asks how much prefill a prefix cache saves on three workloads,
and whether the measured hit count equals the oracle. The model is Qwen3-0.6B;
the engine is `RaggedLM` over `PagedKV` at $B = 16$ with 13.2's chunked
scheduler; the page size is 16 tokens unless a cell says otherwise. The three
workloads are the 16-times-downscaled Mooncake conversation excerpt, the
Mooncake tool-and-agent excerpt, and a synthetic set with $K$ in $\lbrace 1, 8,
64 \rbrace$ system prompts of 512 tokens under Zipf popularity and unique
suffixes from the clipped Azure prompt distribution. The downscaling maps one
512-token block id of the original to one 32-token page, so the compute ratios
differ from the original and the reuse structure is preserved; the statement
travels with every row.

The opening cell runs the shared-system-prompt trace twice, cache off and
cache on, and counts the recomputed prefill tokens. With the cache off every
request pays 512; with the cache on the first request inserts its pages and
every later request matches 496 tokens (31 of 32 pages) and recomputes the
last page — the full-prompt cap and the page rounding in one number. The
workload cells compute the oracle hit rate of each trace with
`d2l.oracle_hit_rate` and print it beside the trace's length and reuse
statistics; the hit count at unbounded capacity is the correctness check that
the tree matches the oracle exactly, with no noise, before any capacity is
imposed.

The arms are cache off, cache on with first-come-first-served admission, and
cache on with longest-prefix-match admission. Each arm runs the capacity sweep
from 10% to 100% of the pool in the simulator and three live capacity points;
the simulator's band is five seeds and the live points three seeds, with a
live point outside the seed band widened by 15% flagged. The capacity sweep's
hit rate is plotted against capacity with Che's approximation overlaid for the
Zipf set, and the tail time to first token is plotted against offered load for
the three arms. The longest-prefix-match arm reports the maximum wait next to
the hit rate: the hit-rate gain is bought with a longer wait for the requests
the ordering postpones, and the aging parameter in the exercise moves that
trade.

Two further cells measure the fork and the kernel. The fork cell forks $n$ in
$\lbrace 2, 4, 8 \rbrace$ samples per prompt with copy-on-write and reports the
blocks and the prefill tokens against the no-sharing arm; the formula
$\lfloor P/B \rfloor + n \lceil (T + r)/B \rceil$ of 13.3 and the prefill
saved by matching the shared prompt are both checked. The shared-prefix
attention cell measures 12.2's kernel reading the prefix blocks once for $n$
rows against $n$ independent reads, at $n$ in $\lbrace 1, 8, 32 \rbrace$, and
compares the step time and the cache bytes with the ledger's one-prefix-plus-
$n$-suffix prediction. The claims that survive the noise are six: the measured
hit tokens equal `d2l.oracle_hit_rate` exactly at unbounded capacity; the agent
trace's hit rate is far above the conversation trace's, measured, with the
direction from the trace structure; time to first token falls by about the
first-order model where hits occur; longest-prefix-match admission raises the
hit rate over first-come-first-served at a measured cost in maximum wait;
Che's approximation tracks the simulated hit rate against capacity for the Zipf
set; and the shared-prefix read scales as one prefix plus $n$ suffixes, not $n$
prefixes, measured against the ledger. The reused pieces are `d2l.PagedKV`
with `fork` and `adopt_prefix` and `d2l.BlockAllocator` of 13.3,
`d2l.paged_decode_attention` of 12.2, `d2l.ContinuousScheduler` with the
`'lpm'` ordering of 13.2, `d2l.load_trace` with the Mooncake hash ids of 13.1,
and 8.5's group sampling restated as the $n$-sample fork.

<!-- Figure slot: fig_lm_prefix_radix: a radix tree for six prompts with page-aligned nodes, locks and reference counts. -->
<!-- Figure slot: fig_lm_prefix_workloads: chat turns, an agent loop re-sending its context, and n forked samples, each drawn as shared and private blocks. -->
<!-- Figure slot: fig_lm_prefix_curves: hit rate against capacity (simulated, Che, live points) and tail time to first token against load for cache off, first come first served, and longest prefix match. -->

### Che's Approximation Derived <a id="prefix-che" name="prefix-che"></a>

Che's approximation is a mean-field model of a least-recently-used cache. Take
$K$ items, each requested as an independent Poisson stream of rate $\lambda\_i$,
sharing a cache that holds $C$ items and evicts the least recently used when
it overflows. Let $T\_C$ be the cache's **characteristic time**: an item is
present in the cache at a random time when it was requested within the last
$T\_C$, and the probability of that for item $i$ is

$$h\_i = 1 - e^{-\lambda\_i T\_C},$$

the complement of no arrival in an interval of length $T\_C$ in a Poisson
stream of rate $\lambda\_i$. The expected number of items present is then
$\sum\_i h\_i$, and the characteristic time is chosen to make that expected
occupancy equal the capacity:

$$\sum\_i \left(1 - e^{-\lambda\_i T\_C}\right) = C.$$

The left side increases continuously from zero to $K$ as $T\_C$ goes from zero
to infinity, so for $C \lt K$ there is a unique solution; the cache's residence
time is $T\_C$, and the expected hit probability of a request for item $i$ is
$h\_i$. The approximation is not exact — LRU's stack structure correlates the
items' presences, and Che's mean field replaces the stack depth by the
characteristic time — but it tracks simulated LRU hit rates well when the
items' request rates are not wildly unequal, which is the range the Zipf set
sweeps. For a Zipf popularity $p\_i \propto 1/i$ with $\lambda\_i = \lambda
p\_i$, the rates are proportional to $1/i$; writing $A = \lambda T\_C / H\_K$
with $H\_K = \sum\_{i=1}^{K} 1/i$, the capacity equation becomes
$\sum\_{i=1}^{K} (1 - e^{-A/i}) = C$, solved once for $A$ and then a scalar
for every capacity. The request-weighted hit probability is $\sum\_i p\_i
h\_i$.

Two sanity limits show the approximation is calibrated. With one item and $C = 1$, the equation gives $1 - e^{-\lambda T_C} = 1$, so $T_C$ is infinite and $h = 1$: a cache that holds the only item always hits. With $K$ items of equal request rate $\lambda_i = \lambda/K$, the equation is $K(1 - e^{-\lambda T_C/K}) = C$, so $T_C = -(K/\lambda)\ln(1 - C/K)$ and every item's hit probability is $h = C/K$, the share of items the cache holds, the mean-field value a symmetric LRU cache also gives in expectation; for $K = 64$ and $C = 8$ that is $T_C = 8.54/\lambda$ and $h = 0.125$. Between these limits, unequal rates lengthen the characteristic time for the hot items and shorten it for the cold: for the Zipf(1) set at $C = 8$, $T_C = 10.61/\lambda$, and the hot items' hit probabilities are far above $C/K$ while the cold items' are far below. The mean-field assumption is that an item's presence is decided by the clock $T_C$ alone rather than by its stack distance to the least recently used item; the approximation is good when the rates vary smoothly and is checked, not assumed, by the simulator overlay.

The effect on a serving request follows from the hit length. If a request of
$n$ tokens matches $h = H\_\text{hit}$ tokens of cached prefix, its prefill
computes the remaining $n - h$ tokens and skips the first $h$; its time to
first token falls from $t\_p(n)$ to about $t\_p(n - h)$, a saving of

$$t\_p(n) - t\_p(n - h),$$

where $t\_p$ is the ragged prefill time of the chunked step. For the smallest
case, two prompts that share 512 of 1,024 tokens: the first prompt computes its
1,024 tokens and inserts its pages; the second matches the 512 shared tokens
(assuming the page boundary falls on 512, which $B = 16$ does) and computes
512 tokens rather than 1,024, saving the first 512 tokens' prefill compute.
The general form of the saving is the hit length's share of the prompt's
compute, and the first-order model is the curve the notebook overlays on the
time-to-first-token measurements where hits occur. The approximation says
nothing about the attention's cache read for the matched prefix, which the
request still pays; the section's claim is about prefill compute saved, and
the residual in the overlay is the cache read plus the step overhead.

### Reading the Opening Cell <a id="prefix-opening" name="prefix-opening"></a>

The opening cell's number is the cost of a cache miss stated as a token count.
The trace has every request begin with the same 512-token system prompt; with
the cache off, every request's prefill includes those 512 tokens, so the
recomputed-token count is the number of requests times 512, and the prefill
time per request has the prompt's $t\_p(512)$ in it. With the cache on, the
first request still computes and inserts its pages, and every later request
matches 496 tokens — the 512 rounded to whole pages and capped at `len - 1` —
so the recomputed prompt tokens per request drop from 512 to 16, one page
recomputed to obtain logits, and the recomputed-token fraction falls from one
to about 3%. The gap between the two runs is the saving the rest of the section
is about; the closing question is why the later requests sometimes recompute
the whole 512 again — because under capacity pressure the shared prompt's
pages were evicted between requests, and the next request is back to a miss.
Read the cell as the workload's reuse (the 512 shared tokens) times the
cache's residency (whether the pages survive to the next request), the product
that the oracle gives exactly and Che's approximation predicts for a finite
capacity.

### Worked Cases: Two Prompts, a Zipf Set, Forked Samples and the Shared-Prefix Kernel <a id="prefix-worked" name="prefix-worked"></a>

**Two prompts sharing 512 of 1,024 tokens.** The first prompt's 1,024 tokens
fill 64 pages at $B = 16$ and insert them; the second prompt shares the first
512 tokens, which are 32 pages, and differs after them. Matching walks the
first 32 page hashes and stops at the divergence; the hit is 512 tokens (the
cap at `len - 1` does not bind because the match is not the whole prompt), and
the second prompt computes its remaining 512 tokens instead of 1,024. The
prefill compute saved is $2 N \times 512 / P$ seconds — for Qwen3-0.6B's $N
\approx 0.596 \times 10^9$ and the RTX 4090's 165 TFLOP/s, $2 \times 0.596
\times 10^9 \times 512 / 165 \times 10^{12} \approx 3.7$ ms — and the time to
first token falls by about that share of the prompt's prefill. The cache read
of the 512 shared keys still happens at attention time; the computation saved
is the projection and feed-forward work of the 512 tokens.

**A Zipf(1) set of 64 prompts at capacity 8.** Let 64 system prompts of 512
tokens each be requested with Zipf(1) popularity, $p\_i \propto 1/i$, and let
the cache hold 8 prompts' pages. With $\lambda\_i = \lambda / (i H\_{64})$ and
$H\_{64} = 4.744$, the capacity equation
$\sum\_{i=1}^{64}(1 - e^{-A/i}) = 8$ has the solution $A = 2.237$, so the
characteristic time is $T\_C = 2.237 H\_{64}/\lambda = 10.61/\lambda$. The
request-weighted hit probability is $\sum\_i (1/(i H\_{64}))(1 - e^{-A/i}) =
0.404$: about 40% of requests find their prompt in the cache, against the
57% of request mass that the top eight prompts carry — the difference is the
turnover of the cache under the Zipf stream, exactly what Che's mean field
captures and the top-eight share does not. The expected prefill saved per
request is the 512-token prompt minus the last page, times the 40.4% hit
probability, and the curve's capacity sweep from 10% to 100% of the pool is
the check of the approximation: the simulated hit rate follows the Che curve
with its band, and the hit rate at unbounded capacity equals the oracle's
one-token-short-of-full match exactly.

**The opening cell's 512-token system prompt.** A 512-token prompt is 32 pages; at 1.75 MiB a 16-token page for Qwen3-0.6B its blocks hold 58.7 MB of cache. Request 1 computes and inserts all 32 pages; request 2 matches the first 31 pages (496 tokens) and recomputes the last 16-token page, so the recomputed prompt tokens per request fall from 512 to 16 and the prefill compute saved per request is 496 tokens' worth — about 3.6 ms at the RTX 4090's rate — while the 31 matched pages are still read by attention and cost the memory time of 496 $\times$ 114,688 = 56.9 MB per step. The 3.1% recomputed share is the cap and the page rounding, not a miss; the closing question's full re-prefill returns when capacity pressure evicts the shared pages before the next request arrives.

**Forked samples and the shared-prefix kernel.** Eight samples of a
512-token prompt, each generating 128 tokens ($T = 128$), occupy
$\lfloor 512/16 \rfloor + 8 \lceil 128/16 \rceil = 32 + 8 \times 8 = 96$
blocks of 16 tokens with copy-on-write, against $8 \times \lceil 640/16
\rceil = 8 \times 40 = 320$ blocks without sharing: 64 of the saved blocks are
the shared prefix and 8 are the one partial-block copy each sample needs only
if it diverges inside the first suffix block. The kernel reads the 32 prefix
blocks once and the 64 suffix blocks, 96 block reads in all, against the 320
independent reads; in bytes, $96 \times 16 \times 114{,}688 = 176$ MB per step
against $320 \times 16 \times 114{,}688 = 587$ MB, the 70% saving of
[Shared-Prefix Attention](#prefix-kernel). The step time's ratio is slightly
better than the byte ratio because the suffix reads are small per row; the
notebook's cell measures it at $n$ in $\lbrace 1, 8, 32 \rbrace$ against the
ledger.

### The Evaluation Protocol and Artifacts <a id="prefix-protocol" name="prefix-protocol"></a>

The protocol fixes the model, the page size and the workload statements. The
model is Qwen3-0.6B, the engine `RaggedLM` over `PagedKV` at $B = 16$ with
13.2's chunked scheduler, and the page size 16 tokens unless a cell compares
page sizes; hit rates are compared only at equal page size, because the
page-size difference is a property of the granularity and not of the policy.
The three workloads — the 16-times-downscaled Mooncake conversation excerpt
with one 512-token block id mapped to one 32-token page, the Mooncake
tool-and-agent excerpt, and the Zipf synthetic set with $K$ in $\lbrace 1, 8,
64 \rbrace$ — are recorded with their windows, seeds and the downscaling
statement; the Mooncake licence is checked before the excerpt is committed,
with a fallback that ships the download script and the derivation code, and the
excerpt's hash ids are `lm-mooncake-down16-blocks`.

The correctness cells run before the capacity sweep: the oracle comparison at
unbounded capacity requires the measured hit tokens to equal
`d2l.oracle_hit_rate` exactly, with no noise band, and the tree's match, lock,
insert and evict rules are also exercised by the property tests inherited from
13.3's allocator. The arms — cache off, cache on with first-come-first-served
admission, and cache on with longest-prefix-match admission — run the capacity
sweep from 10% to 100% of the pool in the simulator (five seeds) and three
live capacity points (three seeds), with a live point outside the seed band
widened by 15% flagged. The longest-prefix-match arm reports the maximum wait
beside the hit rate, and the aging parameter is swept in the exercise. The fork
cell reports the block counts against 13.3's formula exactly and the prefill
saved against the no-sharing arm; the shared-prefix attention cell reports step
time and cache bytes at $n$ in $\lbrace 1, 8, 32 \rbrace$ against the
one-prefix-plus-$n$-suffix ledger. The live capacity points are the simulator's three fractions chosen to bracket the knee of the hit-rate curve — low, middle and high — rather than a full sweep; the simulator's capacity sweep draws the curves and the live points are the calibration that its bands are not a fiction. The longest-prefix-match arm's maximum wait is the maximum over requests and seeds of the time from intended send to admission, reported beside the hit rate and never without it; the aging sweep holds the load and the trace fixed while the aging weight moves.

The artifacts are `lm-prefix-cache-t1` (the
hit-rate and time-to-first-token rows, the capacity sweep, the arms and the
maximum-wait column), `lm-mooncake-down16-blocks` (the downscaled hash ids and
the downscaling statement), and the vLLM prefix-cache counters from the oracle
comparison. The prefixes' keys include the adapter, the cache dtype and the
cache salt as stated in [When Two Requests May Share](#prefix-when); the
engine's prefix cache is on for the cache-on arms and off wherever a earlier
sweep's prompts were not meant to repeat.

### Related Methods and Contrasts <a id="prefix-relations" name="prefix-relations"></a>

The section's tree is **RadixAttention**'s radix tree and vLLM's
hash-chained blocks at two granularities: SGLang's
[RadixAttention](https://arxiv.org/abs/2312.07104) and its
[radix cache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)
give the token-level version and the fork primitive, and vLLM's
[Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)
gives the hash-chained page-level version with the extra keys folded into the
hash. **PagedAttention** supplies the reference-counted blocks and the
copy-on-write fork the tree stands on, and the allocator and store are
[Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv)'s.
**Hydragen** is the shared-prefix attention relative, reading a prefix once
for many suffixes; FlashInfer's cascade inference is its production kernel
form, and the section measures 12.2's kernel rather than building either. The
**Mooncake** paper and the FAST'25 traces give the hash-id workload and the
reuse structure of real traffic; **Large Language Monkeys** gives the repeated-
sampling workload whose $n$ samples are the fork and shared-kernel cell.

The rest of the chapter is the tree's neighbours. The chunked scheduler of
[Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)
supplies the waiting-queue ordering that the `'lpm'` policy replaces, and the
cache keys' adapter field is the serving half of
[Serving Many Adapters](24_chapter_lm-13-serving-09-serving-many-adapters.md#sec_lm_multi_model_serving);
the store that holds shared blocks beyond the GPU's capacity is
[KV-Cache Offload, Stores and Prefix-Aware Routing](24_chapter_lm-13-serving-06-kv-cache-offload-stores-and-prefix-aware-routing.md#sec_lm_kv_stores),
and the router that sends requests to the replica holding their prefix is its
routing half. The disaggregation hand-off of
[Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
uses `adopt_prefix` to install a transferred prefix. The positional condition
is [Positional Information](16_chapter_attention-02-positional-information.md#sec_positional-information)'s;
the non-prefix reuse that this section excludes as approximate is the KV-cache
selection and eviction literature of
[KV-Cache Eviction and Selective Reading](24_chapter_lm-12-inference-07-kv-cache-eviction-and-selective-reading.md#sec_lm_kv_eviction).
The appendix's [Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving)
with its toy prefix cache ([fig_tools_prefix_cache](37_chapter_appendix-tools-for-deep-learning.md#fig_tools_prefix_cache))
is superseded by this section; Smola's efficiency notes give the
copy-against-recompute framing of the capacity question, and
[Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html) describes
prefix caching in the production manager. The workloads' group sampling is
[Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems)'s, and the best-of-$n$
sampling of reasoning models is the parallel-sample relative.

### Limits of the Evidence <a id="prefix-limits" name="prefix-limits"></a>

The evidence is one model, one host, three traces and page-level caching. The
model is Qwen3-0.6B; the engine is the book's `RaggedLM` over `PagedKV` at
$B = 16$, and the shared-prefix kernel is 12.2's kernel called through
`shared_prefix_decode`, not Hydragen or FlashInfer's cascade inference. The
Mooncake excerpts are 16-times downscaled with one original 512-token block id
mapped to one 32-token page; the compute ratios differ from the original and
the reuse structure is preserved, and the absolute hit rates are the
downscaled trace's. The Zipf synthetic set is synthetic: its popularity and
uniform 512-token prompts are a model, and a real deployment's popularity is
neither exactly Zipf nor stationary over the day. Hit rates are compared only
at equal page size; SGLang's page size 1 reports higher hits than vLLM's 16 on
the same trace, which is why the section's policy comparisons hold the page
size fixed and the page-size exercise reports the difference separately.

The oracle comparison is exact at unbounded capacity and is the correctness
claim; the Che approximation is a model of LRU and the capacity sweep checks it
rather than equating it. The longest-prefix-match arm's maximum wait is a
measured cost on the clipped traces and the aging sweep is an exercise; a
production traffic mix with many short-prefix requests may value fairness more
than the hit-rate gain, and the section reports both. The agent trace's
tool-call gaps are the Mooncake tool-and-agent timestamps' gaps; the open
exercise models the delay at which keeping the cache stops paying, but the
notebook does not itself vary the delay. The privacy boundary is stated — the
cache salt and the key fields — and side channels are not measured. The prefix
cache is the GPU pool's; the host tier, the remote store and the routing across
replicas are 13.6's, and the capacity sweep stops at one GPU's pool. Finally,
the first-order time-to-first-token model is a prediction overlay, not a
measured identity; the residual is the cache read of the matched prefix and
the chunked step's overhead.

### Open Questions <a id="prefix-open" name="prefix-open"></a>

**Keeping or evicting through a tool call.** An agent request's tool call takes
a random delay before the next turn re-sends the context; during that delay
the cache may keep the blocks (risking eviction of other requests' blocks) or
evict them (forcing a re-prefill when the turn arrives). The Mooncake
tool-and-agent timestamps carry the gaps, and a model of the delay — a
distribution fit from the trace — would answer the delay at which keeping
stops paying at a given load and warm-prefix fraction. The open exercise asks
for that arm; deciding the policy per request from the trace's gap distribution
and the cache's occupancy is the serving question.

**Cache-aware admission and fairness.** Longest-prefix-match admission raises
the hit rate by serving the requests most likely to hit; with no aging, a
request with a short match can wait behind an endless stream of matching ones.
The aging term trades hit rate against maximum wait, and which term is fair —
age, the request's objective, a tenant's share — is a policy question beyond
the section's sweep. A two-tenant workload with different objectives and shared
system prompts would measure the trade's class split, and the virtual token
counter of
[Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#sec_lm_overload_scheduling)
is the fairness relative the admission ordering would need.

**Keys, salts and side channels.** The key must include the adapter, the cache
dtype, the attention scheme, the prompt modifier and a tenant salt, or a hit
returns another tenant's state. How the salt is managed (per tenant, per
session, per API key), how the timing of hits leaks the presence of another
tenant's prompts, and the cost of the hash chaining with the extra keys on the
critical path are not measured; vLLM's `cache_salt` is the production hook,
and a formal treatment of the side channel is open.

**Granularity between page-level and token-level.** SGLang's token-level
radix catches partial-page agreement and vLLM's page-level hash table catches
aligned prefixes; the difference is the page-size sweep's hit-rate column. A
hierarchical tree — fine granularity for hot short prefixes and coarse pages
for long ones — or a hybrid page-and-token key might keep the hit rate of
page size 1 with the metadata of page size 16; the design and its metadata
cost are not built here, and the comparison at equal page size is the
section's evidence for the trade.

**From one GPU's capacity to the fleet.** The capacity sweep evicts inside one
GPU's pool; a prefix that outlives the pool lives in host memory, NVMe or a
remote store (13.6), and a fleet of replicas has the prefix on one replica and
requests arriving at another. How eviction and promotion across tiers interact
with the radix tree's reference counts, and how a router thins the arrival
stream so each replica's hit rate stays near the oracle, are the next sections'
subject; the tree here is the data structure those tiers share.

### A Checklist for a Prefix Cache <a id="prefix-checklist" name="prefix-checklist"></a>

1. **Write the key down** with every field that changes the stored keys and
   values: model and version, adapter id, tokenizer and chat-template version,
   prompt-side modifier, cache dtype and quantization, attention scheme, and a
   tenant cache salt. A hit with a missing field is a correctness and privacy
   bug.
2. **Share only prefixes**: same tokens at the same absolute positions from
   position zero, aligned to whole pages. A mid-prompt shared substring is not
   a prefix and its reuse is approximate.
3. **Keep the tree page-aligned**: split nodes on page boundaries, match by
   page hashes, insert only full pages, and insert after the step that computed
   the tokens so two identical prompts in one step do not share.
4. **Cap a full-prompt hit at `len - 1`** (rounded down to whole pages) so the
   last prompt token's logits are always computed; on a fully cached 512-token
   prompt with $B = 16$, expect a 496-token hit and one recomputed page.
5. **Count references on both sides**: one from the tree and one per running
   sequence per block; lock a running sequence's path and unlock on retirement;
   evict only unlocked leaves in least-recently-used order so a node outlives
   its descendants. Check the oracle equality at unbounded capacity exactly.
6. **Predict before measuring**: oracle hit rate for the trace's reuse, Che's
   characteristic time $\sum\_i (1 - e^{-\lambda\_i T\_C}) = C$ for the LRU
   capacity sweep, and the first-order time-to-first-token saving
   $t\_p(n) - t\_p(n - \text{hit})$; report the measured curve against both.
7. **Compare hit rates only at equal page size** and state the page size and
   the downscaling of any excerpt; report SGLang's token-level and vLLM's
   page-level as different granularities, not different policies.
8. **Report the maximum wait next to the hit rate** for the
   longest-prefix-match admission, state the aging parameter, and show the
   first-come-first-served and cache-off arms beside it.
9. **Measure the shared-prefix kernel against the ledger**: one prefix read
   plus $n$ suffix reads, not $n$ prefixes; check the blocks against 13.3's
   fork formula and the bytes against $P k\_{\text{KV}} + n T k\_{\text{KV}}$
   at $n$ in $\lbrace 1, 8, 32 \rbrace$.
10. **Keep the cache off where prompts are not meant to repeat**, and state
    the arms' cache state in every row; the production default is on, which is
    why a synthetic benchmark that repeats prompts must switch it off.

### What the Section Establishes <a id="prefix-closing" name="sec_lm_prefix_caching"></a>

Two requests may share blocks only when the weights, the adapter, the tokens at
the same absolute positions, the execution configuration and the page alignment
all agree; the cache key carries every one of them and a tenant salt, which is
a privacy boundary as well as a correctness one. Prefix caching stores those
prefixes in a radix tree of page-aligned token runs: match walks the page
hashes from the root, insert splits at page boundaries, running sequences lock
their path, eviction removes unlocked leaves in least-recently-used order, and
the tree holds one reference to every block while running sequences hold
theirs. Three rules are the tests' core: a full-prompt hit is capped at
`len - 1` (a fully cached 512-token prompt matches 496 tokens at $B = 16$ and
recomputes one page), only full pages are cached, and insertion follows the
step that computed the tokens. vLLM's hash-chained pages and SGLang's
token-level radix tree are the same trie at two granularities; longest-prefix-
match admission raises the hit rate over first-come-first-served at a measured
maximum-wait cost. Multi-turn chat and agent loops are the workloads that share
most, and parallel samples add the copy-on-write fork and the shared-prefix
attention kernel, which reads the prefix's blocks once for all $n$ rows — 176
MB against 587 MB per step at $n = 8$, $P = 512$, $T = 128$ — rather than $n$
times. The oracle hit rate is exact at unbounded capacity and the Che
approximation predicts the LRU capacity curve from the characteristic time
$\sum\_i (1 - e^{-\lambda\_i T\_C}) = C$ (a 0.404 request-weighted hit
probability for the 64-prompt Zipf set at capacity 8), with the first-order
time-to-first-token saving $t\_p(n) - t\_p(n - \text{hit})$. The capacity
question — what happens when the shared blocks do not fit — is the next
section's store and routing.

### Notation for This Section <a id="prefix-notation" name="prefix-notation"></a>

| symbol | meaning |
|---|---|
| $B$ | page or block size in tokens (16 default) |
| $n$, $P$, $T$, $r$, $q$ | prompt length; shared prefix length; suffix length; $P \bmod B$; $\lfloor P/B \rfloor$ |
| $h$, $\text{hit}$ | matched prefix tokens |
| $K$, $C$ | number of cached items/prompts; cache capacity in items |
| $\lambda\_i$, $p\_i$ | request rate of item $i$; request probability $p\_i = \lambda\_i/\sum_j \lambda\_j$ |
| $T\_C$ | Che's characteristic time solving $\sum\_i(1 - e^{-\lambda\_i T\_C}) = C$ |
| $h\_i$ | hit probability of item $i$, $1 - e^{-\lambda\_i T\_C}$ |
| $t\_p(n)$ | prefill time of an $n$-token prompt in the ragged step |
| $k\_{\text{KV}}$ | cache bytes per token (112 KiB for Qwen3-0.6B) |
| $H\_K$ | $K$-th harmonic number, $\sum\_{i=1}^{K} 1/i$ |

### Reading the Section's Claims <a id="prefix-reading" name="prefix-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the five sharing conditions and the key fields, the radix tree's match,
split, lock and eviction rules, the `len - 1` cap and page rounding (496 of
512 at $B = 16$), Che's characteristic-time equation
$\sum\_i (1 - e^{-\lambda\_i T\_C}) = C$ with its Zipf solution $A = 2.237$
and hit probability 0.404, the first-order saving $t\_p(n) - t\_p(n -
\text{hit})$, and the shared-prefix read's blocks
$\lfloor P/B \rfloor + n \lceil T/B \rceil$ and bytes
$P k\_{\text{KV}} + n T k\_{\text{KV}}$ — are derivations, and the worked
cases check them on numbers small enough to recompute. The **implementation
checks** — the measured hit tokens equal to `d2l.oracle_hit_rate` exactly at
unbounded capacity, the allocator invariants inherited from 13.3, the fork
block count against the formula, and the shared-prefix kernel's step time and
bytes against the one-prefix-plus-$n$-suffix ledger — are exact where they can
be and fail loudly. The **model claims** — the agent trace's hit rate far above
the conversation trace's, time to first token falling by the first-order model
where hits occur, longest-prefix-match admission raising the hit rate over
first-come-first-served at a measured maximum-wait cost, Che's approximation
tracking the simulated hit rate against capacity for the Zipf set, and the
shared-prefix read scaling as one prefix plus $n$ suffixes — are measured on
Qwen3-0.6B on this host under the stated protocol, with the downscaled Mooncake
excerpts and their statement travelling with the rows. The **directions from
the literature** — RadixAttention's tree and fork, vLLM's hash-chained blocks
and cache salt, Hydragen's shared-prefix attention and FlashInfer's cascade
inference, Mooncake's hash-id traces, and the parallel-sample workload of
repeated sampling — are stated where the measurement agrees; the magnitudes are
the notebook's and the host's.

### Summary <a id="summary-4" name="summary-4"></a>

- Requests may share blocks only with the same weights, adapter, tokens at the
  same absolute positions, execution configuration (dtype, quantization,
  attention scheme, prompt modifier) and page alignment; the key includes a
  tenant cache salt for correctness and privacy.
- The radix tree matches page hashes from the root, splits nodes at page
  boundaries, locks running sequences' paths, inserts full pages after the
  step that computed them, caps a full-prompt hit at `len - 1` (496 of 512
  tokens at $B = 16$) and evicts unlocked leaves in least-recently-used order;
  the tree holds one reference per block and each running sequence holds one.
- vLLM's hash-chained blocks (page-level) and SGLang's RadixAttention
  (token-level) are the same trie at different granularity; cache-aware
  longest-prefix-match admission with aging raises the hit rate over
  first-come-first-served at a measured cost in maximum wait.
- Multi-turn chat, agent loops and parallel samples share the most; the
  shared-prefix kernel reads the prefix's blocks once for $n$ rows
  ($P k_{\text{KV}} + n T k_{\text{KV}}$ bytes against $n(P + T)
  k_{\text{KV}}$: 176 MB against 587 MB at $n = 8$, $P = 512$, $T = 128$).
- The oracle hit rate is exact at unbounded capacity; Che's approximation gives
  $h_i = 1 - e^{-\lambda_i T_C}$ with $\sum_i(1 - e^{-\lambda_i T_C}) = C$,
  its Zipf(1) 64-prompt capacity-8 case has $A = 2.237$ and request-weighted
  hit probability 0.404, and the first-order time-to-first-token saving is
  $t_p(n) - t_p(n - \text{hit})$.
- The opening cell's 512-token system prompt falls from paying 512 recomputed
  tokens per request to 16 (one page) when the cache holds the prefix; under
  capacity pressure the miss returns, which is 13.6's store and routing
  problem.
- The notebook compares cache-off, first-come-first-served and
  longest-prefix-match arms over a 10%–100% capacity sweep and three live
  points, the fork cell ($n$ in $\lbrace 2, 4, 8 \rbrace$) and the
  shared-prefix attention cell ($n$ in $\lbrace 1, 8, 32 \rbrace$).

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(check) Which requests may share?** Three requests arrive with the same
   first 64 tokens but different adapters, different cache dtypes and
   different first pages. Say which pairs may share blocks and which key field
   separates each pair that may not.
1. **(check) The cap and the partial page.** Explain why the last prompt token
   must be recomputed on a full hit, and what a cache that stored partial
   pages would corrupt or miscompute; compute the matched length for a
   fully cached 512-token prompt at $B = 16$.
1. **(derive) Che's approximation and the Zipf set.** Derive Che's
   approximation from the characteristic time, then compute its request-weighted
   hit probability for a Zipf(1) set of 64 prompts at capacity 8 and compare it
   with the top-eight request mass.
1. **(derive) Shared-prefix blocks and reads.** Derive the blocks and the
   bytes read by the shared-prefix kernel for $n$ samples with a shared prefix
   against $n$ independent rows, and evaluate both at $n = 8$, $P = 512$,
   $T = 128$ and $B = 16$.
1. **(measure) Page sizes on the Mooncake excerpt.** Measure the hit rate at
   page sizes 1, 16 and 64 on the Mooncake excerpt, comparing only at equal
   page size, and explain why SGLang's page size 1 reports higher hits than
   vLLM's 16 on the same trace.
1. **(measure) Maximum wait under longest-prefix-match admission.** Measure
   the maximum wait under longest-prefix-match admission against the aging
   parameter at a fixed load, with the hit rate on the same axes, and find the
   aging value where the maximum wait approaches the first-come-first-served
   arm's.
1. **(open) Through a tool call.** Build a multi-turn agent arm where each
   turn's tool call takes a random delay during which the cache must be kept or
   evicted and re-prefilled, and find the delay at which keeping stops paying
   at a given load.
1. **(check) Forked samples.** For $n = 2$, $P = 512$ and $T = 128$ at
   $B = 16$, compute the blocks with and without copy-on-write sharing and the
   prefill tokens saved by the prefix match.
