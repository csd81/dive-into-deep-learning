## Paged KV Memory <a id="sec_lm_paged_kv" name="sec_lm_paged_kv"></a>

The reader runs 13.2's engine with a fixed 8 GiB pool at a load above the slot
store's saturation. The slot store reserves 2,560 tokens per slot, so an 8 GiB
pool of $114{,}688$ bytes per token holds 29 slots; the opening cell prints
those 29 slots, the mean live length, the fraction of reserved cache that holds
tokens, and the throughput. The fraction is about a fifth: the mean live
length is near 500 tokens, most of every 2,560-token slab is empty, and the
batch is capped by slots rather than by tokens. How can a sequence reserve only
what it holds? The answer replaces slots and fixed slabs by fixed-size blocks
located through a per-sequence table. What should two sequences that start the
same way share? That question is left to
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching);
this section builds the allocation the sharing will stand on.

### Three Kinds of Waste <a id="paged-waste" name="paged-waste"></a>

The slot store's slab is the simplest allocation a serving engine can make: one
contiguous slab of $L\_\text{max}$ tokens per slot, allocated once, used from
the front by the request that owns the slot, freed when the request retires.
Its waste has three names, and only one of them is the slab's emptiness.
**Internal waste** is the unused tail inside a reservation — for a request of
$\ell$ tokens in a slab of $L\_\text{max}$, $L\_\text{max} - \ell$ tokens that
can hold nothing else while the request is alive. **External waste** is free
space outside the reservations that cannot be used although the pool has room:
a new request needs a contiguous reservation and the free gaps are each too
small or in the wrong place. **Duplication waste** is the same tokens stored
more than once — two requests that begin with the same system prompt keep two
copies of it — and it is the waste that sharing removes when the allocator can
share blocks.

`d2l.fragmentation_sim` shows the three on the clipped Azure trace than the
notebook uses. Three allocation policies run on the same arrivals and lengths:
a **reservation** policy that takes one $L\_\text{max}$ slab per request and
frees it on retirement (the slot store); an **oracle** policy that knows each
request's final length and reserves exactly $\ell$ tokens, placed to leave the
largest free gap; and **paging**, which hands out fixed blocks of $B$ tokens on
demand. The reservation and oracle policies differ only in internal waste, and
the oracle still fragments: even with perfect knowledge of every length, a
51-token request arriving to a pool whose free space is two 30-token gaps must
wait, and the simulator's occupancy curve shows the oracle's free fraction
rising while requests wait for a large enough gap. Paging removes both
internal (at most $B - 1$ tokens of tail per sequence, not $L\_\text{max}$
tokens) and external waste (every free block is the same size and serves any
request) and leaves duplication for the prefix cache. The opening cell's
occupancy curve is the reservation arm; the figure `fig_lm_paged_frag` overlays
reservation, oracle and paging on the same trace.

| allocation | internal waste per request | external waste | duplication |
|---|---|---|---|
| slot store (reservation, $L\_\text{max}$) | $L\_\text{max} - \ell$ | none while a free slot exists | yes: repeated prompts stored twice |
| exact-length slabs with an oracle | none | yes: free gaps too small or scattered | yes |
| paged blocks of $B$ | at most $B - 1$ (mean $(B - 1)/2$ for uniform residue) | none: every free block is usable | yes; removed by sharing in 13.4 |

The distinction matters because the fixes are different. Paging does not shrink
the cache; it removes the waste around the cache. The bytes per token of a real
key and value are unchanged by paging, and shrinking those bytes is a different
axis — [KV-Cache Quantization](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization)
reduces the bits stored per entry and
[Latent Attention and Cross-Layer KV Sharing](24_chapter_lm-14-architectures.md#sec_lm_mla)
changes the cache's shape; grouped-query attention and the other architectural
reductions of
[The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)
shrink the values stored before paging gets to them. What paging does is let
the pool hold the tokens requests actually hold rather than the tokens they
might have grown to. On the notebook's trace that turns 29 slots into enough
blocks for about five times as many concurrent sequences at the same 8 GiB, and
the concurrency gain is the section's first quantitative claim.

### Blocks and Block Tables <a id="paged-tables" name="paged-tables"></a>

A **block** is a fixed-size run of $B$ token positions. The pool is one tensor
per layer for keys and one for values, with shape $[\text{num\_blocks}, B,
H\_{kv}, d\_h]$: block $b$'s key for token offset $o$ is the slice
`pool[b, o]`, and there is no requirement that block $b$ and block $b + 1$
belong to the same sequence. A sequence's tokens are placed in any physical
blocks, tracked by its **block table** — one integer per logical block of the
sequence. Logical position $t$ of a sequence is stored at physical block

$$\text{physical} = \text{table}[\lfloor t / B \rfloor], \qquad
\text{offset} = t \bmod B,$$

and the key written there occupies `pool[physical, offset]`. The table has
$\lceil \ell / B \rceil$ entries for a sequence of $\ell$ tokens, the last
entry pointing at the partial block that holds the tail; the logical order is
recovered on read by the table, so attention over a set of blocks in any
physical order gives the same softmax over the same keys. That is the
online-softmax identity of [Section 10.5](16_chapter_attention-02-positional-information.md#eq_online-softmax)
restated for blocks: a block is one tile of keys, and the attention accumulates
their partial softmaxes in table order rather than physical order.

The cache's bytes are unchanged by the layout. For Qwen3-0.6B the key–value
bytes per token are $k\_{\text{KV}} = 2 L H\_{kv} d\_h e = 2 \times 28 \times 8
\times 128 \times 2 = 114{,}688$ bytes (112 KiB), from
[eq_kv-cache-bytes](17_chapter_transformers-01-the-transformer-block.md#eq_kv-cache-bytes);
a block of $B = 16$ tokens is therefore $16 \times 114{,}688 = 1{,}835{,}008$
bytes, 1.75 MiB across all 28 layers, or 64 KiB per layer (keys and values
together, $2 \times 16 \times 8 \times 128 \times 2 = 65{,}536$ bytes). For
Qwen3-30B-A3B, whose 48 layers have four key–value heads of width 128 in
BF16, $k\_{\text{KV}} = 2 \times 48 \times 4 \times 128 \times 2 = 98{,}304$
bytes (96 KiB) per token and a $B = 16$ block is 1.5 MiB. The pool is the only
place cache bytes live; the block table's four bytes per block per sequence are
the metadata that the allocator adds, and they are tiny beside 1.5 MiB a block
([Expected Waste and the Concurrency Gain](#paged-derivation) carries the
accounting).

Allocation is **on demand**, one block at a time as tokens arrive. A request
admitted with an empty table asks the allocator for block 0 when its first
token is written, block 1 when position $B$ arrives, and so on; a block is
allocated when $\ell \bmod B = 0$ on an append, and a sequence's table grows by
one entry at a time. The allocator's state is therefore a **free list** of
block ids and a **reference count** per block, and nothing else: there is no
compaction, no moving of blocks, and no reservation of tokens a sequence has
not produced. `d2l.BlockAllocator` holds the free list and the counts;
`d2l.PagedKV` is the store built on it. `PagedKV` implements the `KVCache`
protocol of [A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#fast-invariants)
(`append`, `view`, `copy_slot`, `copy_cols`, `reset`, `nbytes`) and the
`KVManager` methods that 13.2's scheduler and ragged forward need, plus the
operations of this section: `fork`, `truncate`, `blocks_of`, `adopt_prefix`
and `copy_block`. `copy_slot` on a paged store swaps two block tables and moves
no cache bytes, which is what `d2l.FastGenerator.free`'s compaction would cost
here; `nbytes` counts the pool's blocks in use times $B k\_{\text{KV}}$ plus
the four-byte table entries; and `adopt_prefix` installs blocks already holding
a prefix into a sequence's table, the hook the prefix cache and the
disaggregation hand-off use.

### The Allocator and Its Invariants <a id="paged-allocator" name="paged-allocator"></a>

The allocator is a free list and a reference-count array, and every operation
is checked against five invariants. Call them **I1** to **I5**. **I1:** a
block is either free or referenced, never both — its reference count is zero
exactly when it is in the free list, and positive exactly when it is not.
**I2:** a block's reference count equals the number of table entries that point
at it — every sequence's table that maps a logical block to physical block $b$
contributes one, and no other reference exists. **I3:** every sequence's table
has length $\lceil \ell / B \rceil$ for its current length $\ell$, and every
logical block except the last is full of tokens; the last holds $\ell \bmod B$
tokens, or $B$ if the length is a multiple of $B$. **I4:** a shared block —
one whose reference count is at least two — is never written in place; any
write into a shared block first copies the block with `copy_block`, updates the
writing sequence's table and decrements the old block's reference count, so the
other sharers see their tokens unchanged. **I5:** freeing everything returns
every block to the free list exactly once — the free-list length plus the
number of referenced blocks equals the pool's block count, and no block is
listed twice.

The operations generate the invariants' coverage. `allocate` pops a block from
the free list and sets its reference count to one; `free` decrements a
block's count and pushes it back on the list when the count reaches zero;
`inc_ref` and `dec_ref` are the sharing operations a `fork` or an `adopt_prefix`
performs; `append` writes a token at the sequence's next position, allocating a
new block and adding a table entry when the position is a multiple of $B$, and
performing the copy-on-write of I4 when the position falls inside a block whose
reference count is above one. `truncate` drops table entries past a new length
and decrements their blocks' references (the rollback operation a speculative
decoder needs), and `fork` copies a sequence's table, increments every block's
reference count, and returns the new sequence's table; the two tables now share
all of their blocks until the first write diverges. `d2l.BlockAllocator` exposes
these operations and a `check_invariants` method that walks the tables, the
free list and the reference counts and returns a dict of violations, one entry
per invariant.

The notebook runs the property test before any timing: 20,000 random
operations — allocate, append, fork, free and evict, drawn at two seeds — with
the invariants checked after every operation; a failing invariant stops the
notebook. The generator includes the operation that breaks the most common
implementation: two sequences forked from a shared partial last block, with one
of them appending into that block. If the allocator writes in place, the other
sequence's tail is corrupted, and the failure appears only when the two
sequences diverge inside a shared block and only when the last block is
partial — which is why the property test weights forks of prompts whose length
is not a multiple of $B$ heavily. The API's `blocks_of(seq)` returns a
sequence's table for the kernel and for the fork check; `copy_block(src)` returns
a fresh block with the same content and reference count one, and `evict` (the
prefix cache's operation, previewed here) frees a block only when its count has
fallen to zero. With I1 to I5 holding, the pool is a conservative allocator:
every referenced block belongs to at least one sequence's table, no block is
lost, and no live token is overwritten.

### The Paged Read <a id="paged-kernel" name="paged-kernel"></a>

Reading the cache of a paged sequence is the decode attention kernel of
[Decode Attention Kernels](24_chapter_lm-12-inference-02-decode-attention-kernels.md#sec_lm_decode_kernels)
with one indirection. The contiguous kernel walks a slab from column zero to
`kv_len`; the paged kernel walks logical positions $t = 0, \dots,
\text{kv\_len} - 1$, computes `physical = table[row, t // B]` and `offset = t
% B` inside the key loop, and loads the key and value at `pool[physical,
offset]`. It loads one physical block of $B$ tokens at a time rather than a
contiguous run, and the block table is the only new input. `d2l.paged_decode_attention`
is that variant, with the block size a parameter and 16 as its default, and it
is the kernel behind `PagedKV`'s `view`; the reference gather
`d2l.paged_attention_ref` stays owned by this section as the oracle. The
online-softmax accumulation makes the physical order irrelevant: the kernel
processes blocks in logical order and accumulates their partial triples as the
contiguous kernel accumulates key tiles, so a chunk's attention over the cached
prefix plus the chunk is the same computation and the same exactness argument
as 13.2's ragged forward.

The reference gather is the straightforward version a reader can check by
hand. For each layer it allocates a contiguous buffer of $\ell$ key columns and
$\ell$ value columns, copies each block's tokens from its physical position
into logical positions $jB, \dots$, then runs an explicit attention over the
buffer. It is exact to a float tolerance and deliberately slow: the copy reads
and writes the whole cache once per layer per attention call, so on a long
context the gather can dominate the step time and hide the kernel's cost. The
notebook therefore reports the gather time separately from the kernel time and
uses 12.2's `paged_decode_attention` as the fast path inside `RaggedLM`; the
exactness cells compare the reference gather, the paged kernel and the
contiguous attention against each other at $B$ in $\lbrace 1, 4, 16 \rbrace$
with float32 and `atol = 1e-5`, and the end-to-end logits of `RaggedLM` on
`PagedKV` against the full-sequence forward at `atol = rtol = 1e-4`.

The cost of the indirection is a few percent and depends on the block size.
On the notebook's host and at 32,768 tokens, 12.2's kernel reads a paged cache
3.2% slower than a contiguous one at $B = 16$, 19% slower at $B = 1$ (one table
lookup per key and no coalescing across a block), and about 1.5% slower at
$B = 256$ (a few table lookups against long contiguous runs); the same sweep
appears as the exercise of this section at $B$ in $\lbrace 1, 16, 256 \rbrace$
and three contexts. The table's lookup and the multiply that computes the
physical address happen once per logical block, and the loss is the memory
system's loss of coalescing when consecutive logical blocks sit in
nonadjacent physical pages. The table itself is small — four bytes per block,
a few kilobytes for a sequence at a long context — and stays in cache; on a
batch of sequences the table is indexed by row and logical block, so the
kernel's address arithmetic is a row offset plus a table read.

The one-difference relative is **vAttention**. Instead of an application-level
block table and a kernel that reads it, a virtual-memory allocator reserves a
contiguous virtual address range for the cache and maps physical pages behind
it with the operating system's page tables; the cache appears contiguous to
every kernel, so an ordinary contiguous kernel works unchanged. The difference
is where the indirection lives: a table the kernel reads once per block at
$B = 16$ tokens, or a hardware page table whose entries are at the granularity
of a page — kilobytes, not sixteen tokens — with the translation done by the
memory-management unit on every access. The coarse page granularity makes the
last-page waste larger than paging's $(B - 1)/2$ tokens and makes prefix
sharing coarser; in exchange the kernel keeps its contiguous fast path and any
existing attention implementation can read the cache. The section's paging is
the kernel-side alternative; both remove the reservation waste, and the
comparison is the same design choice at two levels.

### Copy-on-Write and Forking <a id="paged-fork" name="paged-fork"></a>

Two operations ask for two sequences to start from one table: parallel
sampling of $n$ outputs from one prompt and beam search. `PagedKV.fork`
returns a second sequence whose table is a copy of the first's and increments
the reference count of every block in the table; no cache bytes move. The two
sequences share all of their prompt's blocks, including the partial last block
that holds $r = P \bmod B$ tokens, and the sharing is safe only under the
allocator's I4: when either sequence appends a token into the shared partial
block, the allocator copies that block, installs the copy in the appending
sequence's table and decrements the old block's count. The first divergent
write costs one block copy; after it the sequences have separate last blocks
and share only the full prompt blocks, which neither will write again.

The block count after a fork has a closed form. A prompt of $P = qB + r$ tokens
occupies $q = \lfloor P/B \rfloor$ full blocks and the partial block with $r$
tokens; $n$ samples that each generate $T$ tokens first append inside the
partial block and then allocate the blocks their outputs need. Each sample's
numerator after the prompt is $r + T$ tokens inside blocks, $\lceil (T +
r)/B \rceil$ blocks including the shared partial one, so the $n$ samples hold

$$\lfloor P/B \rfloor + n \lceil (T + r)/B \rceil$$

blocks together, with $n - 1$ partial copies — the first sample to write keeps
the original partial block, and the other $n - 1$ each copy it once. Without
sharing, each sample would hold $\lceil (P + T)/B \rceil$ blocks and the total
would be $n \lceil (P + T)/B \rceil$. For the parsed case $P = 70$, $B = 16$,
$r = 6$, $q = 4$, $T = 20$ and $n = 3$: the formula gives $4 + 3 \times
\lceil 26/16 \rceil = 4 + 6 = 10$ blocks with two partial copies, against
$3 \times \lceil 90/16 \rceil = 3 \times 6 = 18$ blocks without sharing; the
notebook's fork cell checks the block count against the formula exactly and
prints the two counts. For Qwen3-0.6B's 1.75 MiB blocks the difference is 17.5
MiB against 31.5 MiB for the three samples.

Beam search is the same fork repeated per step with a different fan-out. A beam
of width $w$ at a step expands $p$ distinct parent sequences into $w$ children
(where $p \le w$ is the number of parents that produced at least one surviving
child); each parent can give one child its partial block in place — the child
keeps the parent's last block and appends into it — and every other child of
that parent needs its own copy of the partial block. At most $w - p$ copies
occur in the step, because each of the $p$ parents saves one copy by the
in-place continuation; the exercise derives the bound and checks it on a
width-4 beam with two parents. The same reference counting serves rollback:
`PagedKV.truncate` drops the table entries past a length and decrements their
blocks, so a speculative verifier that rejects a suffix keeps the accepted
prefix's blocks and returns the rejected blocks to the free list, and a
`fork`ed speculative branch that is abandoned is freed by the same path. The
prefix cache of 13.4 extends the same table with blocks that are shared across
requests rather than within one request's samples; `adopt_prefix` is the
operation that installs such blocks in a new sequence's table.

### What the Notebook Measures <a id="paged-notebook" name="paged-notebook"></a>

The notebook asks how much concurrency paging buys for the same pool and what
the block size costs. The model is Qwen3-0.6B; the engine is `RaggedLM` with
13.2's chunked scheduler at a budget of 256 and `max_num_seqs = 128`; both
stores are given an 8 GiB pool, and the equality is asserted after tables and
scratch to within 1%. The opening cell runs 13.2's engine on the slot store at
a load above its saturation and prints the 29 slots, the mean live length, the
useful fraction of the reserved cache and the throughput. The trace is the
clipped Azure conversation trace of
[Workloads and Service Objectives](24_chapter_lm-13-serving-01-workloads-and-service-objectives.md#sec_lm_serving_workloads)
with its window and seed recorded.

Property tests come first. The allocator's five invariants are checked after
every one of 20,000 random operations — allocate, append, fork, free and evict
— at two seeds; a failing invariant stops the notebook before any timing cell
runs. The random generator includes forks of prompts with partial last blocks
and appends by one child into the shared block, which is the I4 case, and its
final state is checked with `check_invariants` for leaked and double-listed
blocks. The exactness cell follows allocation: `d2l.paged_attention_ref`
against contiguous attention in float32 at `atol = 1e-5` for $B$ in
$\lbrace 1, 4, 16 \rbrace$; 12.2's paged kernel against the reference at the
same block sizes; the end-to-end logits of `RaggedLM` on `PagedKV` against the
full-sequence forward at `atol = rtol = 1e-4`; and `FastGenerator.generate(...,
sampling=None)` with a `PagedKV` installed against the slot store in float32,
requiring equal token ids. The gather time of the reference is measured and
reported separately from the kernel time, so no timing row mixes the two.

The sweep gives `SlotKV` at 2,560 tokens per slot and `PagedKV` at $B = 16$ the
same 8 GiB and the same trace at six loads, three live seeds and five simulated
seeds; it records concurrency over time, the useful fraction of the pool,
throughput, goodput and the tail latencies, with vLLM's curve read from the
committed artifact. Concurrency over time is the curve the opening cell
promises: the slot store's concurrency is a flat line at 29 slots while the
paged store's concurrency rises with the load until the token pool, the decode
step or the batch limit binds. The block-size sweep runs $B$ in $\lbrace 1, 4,
8, 16, 32, 64, 128 \rbrace$: measured waste per sequence against
$(B - 1)/2$ with its band, gather time per layer for a 32-sequence batch, and
the prefix hit rate on the Mooncake excerpt as a preview of 13.4 (hits only on
full blocks; the excerpt is downscaled, one 512-token block id to one 32-token
page, and the downscaling is stated). The fork cell runs $n$ in $\lbrace 1, 2,
4, 8 \rbrace$ samples from one prompt with copy-on-write and compares the
blocks used with the formula and with no sharing. The claims that survive the
noise are four: with equal pool bytes the paged store raises the
concurrent-sequence count by the factor derived from the clipped length
distribution before the run and then measured, raising saturation throughput up
to where decode turns compute- or cache-read-bound; below saturation the
latencies are unchanged within noise; measured waste matches $(B - 1)/2$ with
its band, and the counterexample of equal-length sequences breaks the
uniform-residue assumption; and block counts after a fork equal the formula
exactly. The reused pieces are `d2l.KVCache` and `KVPolicy.make_cache` of 12.1,
`d2l.paged_decode_attention` of 12.2, `d2l.KVManager`, `d2l.SlotKV`,
`d2l.RaggedLM`, `d2l.ContinuousScheduler`, `d2l.ServeStepModel` and
`d2l.SimExecutor` of 13.2, `d2l.config_memory` for the hybrid-state table, and
`d2l.load_trace`, `d2l.replay` and `d2l.latency_report` of 13.1.

<!-- Figure slot: fig_lm_paged_tables: three sequences, their block tables, one shared block with reference count 2, the free list; drawn from live allocator state. -->
<!-- Figure slot: fig_lm_paged_frag: occupancy over time under reservation, the length oracle, and paging. -->
<!-- Figure slot: fig_lm_paged_curves: tokens per second, goodput, tail time to first token and concurrent sequences against offered load for the two stores and vLLM. -->

### Expected Waste and the Concurrency Gain <a id="paged-derivation" name="paged-derivation"></a>

The waste of a paged sequence is the unused tail of its last block. A sequence
of $\ell$ tokens occupies $\lceil \ell / B \rceil$ blocks and therefore
$\lceil \ell / B \rceil B - \ell$ unused token positions, which lies in
$\lbrace 0, 1, \dots, B - 1 \rbrace$ and equals the complement of the residue
$\ell \bmod B$ in that range. If the residues of the trace's lengths modulo $B$
are uniform on $\lbrace 0, \dots, B - 1 \rbrace$ — the natural model for lengths
on the scale of many blocks — the waste is uniform on the same set, with mean
$(B - 1)/2$ and variance $(B^2 - 1)/12$. For $B = 16$ that is 7.5 tokens of
waste per sequence and a standard deviation of $\sqrt{21.25} \approx 4.6$
tokens; for $B = 1$ the waste is zero. The uniform-residue assumption is the
one the equal-length counterexample breaks: if every request's length is a
multiple of $B$, every residue is zero and the waste is zero (better than the
mean); if every length is $1 \bmod B$, every sequence wastes $B - 1$ tokens
(worse than the mean). The notebook's band around $(B - 1)/2$ is drawn from the
clipped trace's actual residues and the counterexample is printed beside it.

The concurrency gain compares two stores given the same pool. Let the pool
hold $C$ token positions and let the trace's mean live length be $\bar\ell$.
A **reservation** store with maximum length $L\_\text{max}$ holds
$\lfloor C / L\_\text{max} \rfloor$ slots, independent of the lengths it is
actually given: its capacity is set by the longest possible request. The
**paged** store spends, per live sequence, $\bar\ell$ tokens of content plus
$(B - 1)/2$ tokens of expected waste, so it holds about
$C/(\bar\ell + (B - 1)/2)$ sequences. The ratio is the concurrency factor

$$G(B) = \frac{L\_\text{max}}{\bar\ell + (B - 1)/2},$$

the number of concurrent sequences paging carries per sequence the slot store
carries at the same pool bytes. For the notebook's 64-request pool with
$L\_\text{max} = 4{,}096$ tokens, mean length $\bar\ell = 500$ and $B = 16$,
$G(16) = 4{,}096 / (500 + 7.5) = 8.07 \approx 8.1$: one reservation slot buys
the tokens of about eight paged sequences. For the opening cell's 8 GiB pool
with $L\_\text{max} = 2{,}560$ and the same mean, $G = 2{,}560 / 507.5 = 5.04$,
about five times the 29 slots. The ratio is computed from the trace's clipped
length distribution before the run and then measured from the concurrency-over-
time curve; the measured ratio sits inside the seed band around the predicted
one, and the saturation throughput rises by the same factor until the decode
step turns compute- or cache-read-bound.

Two smaller accounting terms enter the equal-bytes comparison. The block
table's four bytes per block per sequence add $4 \lceil \ell/B \rceil
\approx 4\ell/B$ bytes per sequence — for $\ell = 500$ and $B = 16$ about 128
bytes against the 57 MB of cache tokens, a few parts per million — and the
allocator's free list and reference counts are a few bytes per block of the
pool. The notebook asserts that both stores are given equal bytes after tables
and scratch within 1%, and the ratio $G$ is reported against the paged store's
actual usable token count rather than its nominal pool. The block-table
overhead also enters the choice of $B$ below: it is the term that shrinks with
block size, while the waste grows with it.

### Choosing the Block Size <a id="paged-blocksize" name="paged-blocksize"></a>

The block size is a design variable with three opposing terms. **Waste** grows
with $B$: the expected $(B - 1)/2$ tokens of tail per sequence cost
$(B - 1) k\_{\text{KV}}/2$ bytes. **Bookkeeping** shrinks with $B$: a block
table's $4 \lceil \ell/B \rceil$ bytes per sequence, and the allocator's
per-block metadata, cost less as blocks get larger. **Kernel overhead** also
shrinks with $B$: the paged read does one table lookup, one multiply and one
block load per $B$ tokens, so the per-token address cost and the lost
coalescing at block boundaries fall as $B$ grows. Written as an expected cost
per sequence in bytes, with $g$ the per-block kernel and gather cost expressed
in bytes — measured from the gather time per layer for a 32-sequence batch —
the three terms are

$$\text{cost}(B) \approx \frac{B - 1}{2} k\_{\text{KV}} + \frac{(4 + g)\\,\ell}{B},$$

whose derivative gives the optimum $B^\ast = \sqrt{2(4 + g)\ell / k\_{\text{KV}}}$.
The formula shows the movement the exercise asks for: $B^\ast$ grows as the
square root of the mean length, so a longer-length trace prefers larger blocks.
It also shows why the pure byte terms alone cannot set the block size: with
$k\_{\text{KV}} = 114{,}688$ bytes per token, the waste term already costs
more than 57 kB per token of block size while four bytes of table entry is
tiny, and the optimum of the byte terms alone would be $B = 1$; the kernel's
per-block cost $g$ and the memory system's preference for loading a block at a
time are what push $B$ up, and the measured gather-time curve sets $g$. The
notebook's block-size sweep measures each term over $B$ in $\lbrace 1, 4, 8,
16, 32, 64, 128 \rbrace$: measured waste per sequence against $(B - 1)/2$,
gather time per layer for a 32-sequence batch, and the prefix hit rate on the
Mooncake excerpt.

The fourth term is not in the byte formula and is the reason the block size is
capped from above: **prefix-cache granularity**. A prefix cache matches and
stores whole blocks (13.4), so a match can share at most the blocks on which two
requests agree; a coarser block rounds a partial agreement down to the whole
block and loses the hits inside it. The block-size sweep's hit-rate column is
the preview: at $B = 1$ everyone can share every token, at $B = 16$ a match
must agree in 16-token pages, and at $B = 128$ the hit rate falls further on
the Mooncake excerpt's block-hash structure (downscaled to 32-token pages for
the preview, as stated). The exercise asks the reader to predict the fitted
byte optimum before looking at the hit-rate loss and then to see where the
sweep's combined curve turns. Production engines settle at $B = 16$ on NVIDIA
hardware — a compromise among waste, kernel loads and prefix granularity —
with larger blocks on some accelerators. The hybrid models' layer types add a
second granularity (below).

**Hybrid and recurrent layers.** Not every layer's state is a growing cache.
A full-attention layer keeps $k\_{\text{KV}}$ bytes per token for every token it
holds; a sliding-window layer keeps at most the window's tokens and frees the
blocks outside it; a recurrent or state-space layer keeps a fixed state per
sequence, independent of length — for Qwen3.5-2B the configuration's recurrent
state is about 18 MiB per sequence, an arithmetic figure read from the
configuration and not asserted by a run, since no engine is built for it here.
A recurrent layer's state is not a sequence of tokens to page: its whole value
at a prefix boundary is one fixed-size vector per layer, so a prefix is
cacheable only at saved snapshot boundaries, not at every block; a sliding
window's allocator frees a block as soon as the window passes it, which needs a
reference-counted view of positions rather than a linear table. `d2l.config_memory`
computes the per-sequence state bytes from the configuration, and the table
below records the three types' differences; the `Hybrid KV Cache Manager` of
vLLM is the production allocator that keeps full, sliding-window and recurrent
layers in one pool with their different granularities.

| layer type | state per sequence | grows with length? | freeable / cacheable unit |
|---|---|---|---|
| full attention | $2 L H\_{kv} d\_h e$ bytes per token | yes | block of $B$ tokens |
| sliding window | at most the window's tokens | up to the window | blocks outside the window are freed |
| recurrent / SSM | fixed state per layer (about 18 MiB per sequence for Qwen3.5-2B, from config) | no | snapshot at saved prefix boundaries only |

### Worked Cases: A 10 GiB Pool, a Fork and the Concurrency Factor <a id="paged-worked" name="paged-worked"></a>

**A 10 GiB pool of Qwen3-30B-A3B.** Qwen3-30B-A3B has 48 layers, four
key–value heads of width 128 and two-byte BF16 entries, so
$k\_{\text{KV}} = 2 \times 48 \times 4 \times 128 \times 2 = 98{,}304$ bytes
(96 KiB) per token. At $B = 16$ a block holds $16 \times 98{,}304 =
1{,}572{,}864$ bytes, 1.5 MiB. A 10 GiB pool has $10 \times 2^{30} =
10{,}737{,}418{,}240$ bytes, which is
$\lfloor 10{,}737{,}418{,}240 / 1{,}572{,}864 \rfloor = 6{,}826$ blocks, or
$6{,}826 \times 16 = 109{,}216$ token positions. The expected waste is
$(B - 1)/2 = 7.5$ tokens per sequence, so at a mean live length of 500 tokens
the pool holds about $109{,}216 / (500 + 7.5) = 215$ concurrent sequences. The
reservation store at the same 10 GiB with $L\_\text{max} = 4{,}096$ tokens per
slot holds $\lfloor 10{,}737{,}418{,}240 / (4{,}096 \times 98{,}304) \rfloor =
26$ slots, and the concurrency factor is $215/26 \approx 8.1$, matching
$G(16) = 4{,}096 / 507.5 = 8.07$. The block table adds 4 bytes per block per
sequence: 500 tokens need 32 entries, 128 bytes per sequence against the 500
$\times$ 98,304 = 49.2 MB of its cache tokens, five parts per million.

**A 70-token prompt forked three ways.** A prompt of $P = 70$ tokens at
$B = 16$ has $q = \lfloor 70/16 \rfloor = 4$ full blocks and a partial block
with $r = 70 \bmod 16 = 6$ tokens. Three samples each generate $T = 20$ tokens
with copy-on-write: the formula
$\lfloor P/B \rfloor + n \lceil (T + r)/B \rceil = 4 + 3 \times \lceil 26/16
\rceil = 4 + 3 \times 2 = 10$ blocks, with $n - 1 = 2$ partial copies — the
first sample to write keeps the original partial block and the other two copy
it once each. Without sharing the three samples need $3 \times \lceil (70 +
20)/16 \rceil = 3 \times \lceil 90/16 \rceil = 3 \times 6 = 18$ blocks. In
Qwen3-0.6B bytes (1.75 MiB a block) the saving is 17.5 MiB against 31.5 MiB;
the fork cell checks the two block counts against the formula exactly.

**The concurrency factor for 64 requests.** With 64 requests, maximum length
4,096 tokens and mean length 500, the reservation store's slot count is 64 by
construction; the paged store at $B = 16$ holds about
$64 \times 4{,}096/(500 + 7.5) = 8.07$ times as many, $G = 8.1$ per slot. The
opening cell's 8 GiB pool with 2,560-token slots is the same arithmetic with
$L\_\text{max} = 2{,}560$: 29 slots and $G = 2{,}560/507.5 = 5.04$. If the
trace's mean live length were 250 instead of 500, $G$ would be
$2{,}560/(250 + 7.5) = 9.94$ — the gain is largest at short mean lengths
against the maximum, which is exactly the slot store's inefficiency. The
counterexample: lengths all equal to 500 with residues $500 \bmod 16 = 4$ have
waste $16 - 4 = 12$ tokens, not the uniform mean 7.5, so the measured waste on
that trace sits above the band and the text reports the residue distribution
that explains it.

### The Paged Kernel in Detail <a id="paged-kernel-detail" name="paged-kernel-detail"></a>

The paged kernel adds two instructions to the contiguous kernel's inner loop
for every logical block of $B$ tokens: a load of the block-table entry and an
integer multiply and add to form the physical address, then a load of the
block's $B$ keys and values at that address. The table load is one 4-byte read
per block of 16 tokens and is cached after its first use; the coalescing loss
is the real cost, because two consecutive logical blocks need not be adjacent
in physical memory and the kernel must issue a block load and a block address
separately for each. On the notebook's host the measured slowdowns at 32,768
tokens are 19% at $B = 1$ (a table lookup and a multiply for every single key,
with no coalesced run longer than one token), 3.2% at $B = 16$ (one lookup per
16 tokens, a few nonadjacent transitions per 128-token tile), and about 1.5% at
$B = 256$ (long runs and negligible table cost). Those three points are the
exercise's sweep with 12.2's kernel inside the engine, and they are the
kernel-side half of the block-size choice: $B$ large enough that the address
cost is negligible, small enough that waste and prefix granularity stay small.

The reference gather's cost is different and is reported separately. For a
batch of 32 sequences at 32,768 tokens, one layer's contiguous buffer holds
$32 \times 32{,}768 \times 4{,}096$ bytes (keys and values, eight key–value
heads of width 128 at two bytes) = 4.29 GB, copied from the pool and copied
back out by attention; the gather reads and writes the cache at least once
before attention reads it, so its time grows with the batch times the context
and can dominate the layer's decode time at long contexts. The notebook's
step-time sweep reports the gather arm beside the 12.2 kernel arm so the gap
is attributed to the copy rather than to paging; `PagedKV`'s `view` returns the
block table and the pool to the kernel, and the kernel walks them without
materializing a contiguous buffer. The `d2l.paged_attention_online` helper is
the online-softmax check only: it iterates over the blocks in table order,
applies the merge identity of [eq_online-softmax](16_chapter_attention-02-positional-information.md#eq_online-softmax)
block by block, and matches the gather's output, which is the identity the
kernel relies on. The paged kernel is also where the block size meets 12.2's
split-KV: the split over the key axis walks logical blocks rather than the
contiguous columns, and the split count follows `kv_len` as in 12.3's
deterministic mode.

### The Evaluation Protocol and Artifacts <a id="paged-protocol" name="paged-protocol"></a>

The protocol fixes the pool, the trace, the seeds and the equal-bytes
comparison. The host, GPU, driver and library versions, Qwen3-0.6B, the
clipped Azure conversation trace's window, the chunked scheduler's budget 256
and `max_num_seqs = 128`, and the seeds are printed at the top of the notebook
and recorded in the artifact. The allocator property test runs before every
other cell at two seeds with 20,000 operations each and stops the notebook on a
violated invariant; the exactness cells — the reference gather against
contiguous attention at `atol = 1e-5` for $B$ in $\lbrace 1, 4, 16 \rbrace$,
12.2's kernel against the reference, `RaggedLM`'s logits on `PagedKV` against
the full forward at `atol = rtol = 1e-4`, and `FastGenerator.generate` against
the slot store with equal token ids — run before any timing. The two stores are
given equal bytes after tables and scratch, asserted within 1%, and the
assertion is recorded with the sweep.

The sweep runs six loads for each store, with three live seeds and five
simulated seeds at each load, and reports concurrency over time, useful
fraction, throughput, goodput and tail latencies as percentiles with intervals;
vLLM's rows are read from the committed artifact. The block-size sweep runs $B$
in $\lbrace 1, 4, 8, 16, 32, 64, 128 \rbrace$ and records measured waste per
sequence with its band, gather time per layer for a 32-sequence batch, and the
Mooncake excerpt's prefix hit rate with the downscaling stated (one 512-token
block id to one 32-token page). The fork cell's block counts are exact against
the formula and reported with the no-sharing count. The artifacts are
`lm-paged-block-sweep` (the block-size rows, the waste bands, gather times and
hit rates), the 13.3 rows of the curves file with one row per store, load and
seed, and the property-test and exactness-check logs; the figures draw the
tables, occupancy and curves from those rows. The host and the seed are
recorded so a reader can regenerate a row with the same trace window and
tokenizer.

### Related Methods and Contrasts <a id="paged-relations" name="paged-relations"></a>

The section's allocation model is the **PagedAttention** memory-management
model: the waste breakdown of reservation, oracle and paging, the block pool
with per-sequence block tables, the reference-counted sharing and the
copy-on-write fork are restated here in the book's own allocator and store.
The one-difference relative is **vAttention**, whose virtual-memory mapping
keeps the cache contiguous to the kernel and puts the indirection in hardware
page tables; the comparison is stated in [The Paged Read](#paged-kernel) and
the trade is granularity against kernel fast path. **FlashInfer** and the
production kernels carry paged layouts in their APIs; vLLM's
[Paged Attention](https://docs.vllm.ai/en/latest/design/paged_attention.html)
and [KV cache manager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py)
are the block pool and manager to read after the notebook, and the
[Hybrid KV Cache Manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html)
is the one-allocator relative for full, sliding-window and recurrent layers.
The compact [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) is a short
block manager, and the [Inside vLLM](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html)
anatomy describes the same pool in a production engine.

The rest of the chapter is the path paging opens. The ragged forward and the
scheduler of [Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)
supply the `KVManager` interface and the admission test that this section's
store implements; the static cache and its protocol are
[A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)'s;
the decode kernel the paged variant modifies is
[Decode Attention Kernels](24_chapter_lm-12-inference-02-decode-attention-kernels.md#sec_lm_decode_kernels)'s.
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching)
builds the radix tree on the same blocks and extends reference counting across
requests; block-size waste and the allocation's prefix granularity are its
concern as much as this section's.
[Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#sec_lm_overload_scheduling)
frees a preempted request's blocks through the allocator and recomputes;
[KV-Cache Offload, Stores and Prefix-Aware Routing](24_chapter_lm-13-serving-06-kv-cache-offload-stores-and-prefix-aware-routing.md#sec_lm_kv_stores)
moves blocks between tiers and
[Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
hands transferred blocks in through `adopt_prefix`. The architectural relatives
shrink the values rather than the waste: grouped-query attention and the
reductions of [The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache),
cache quantization in [KV-Cache Quantization](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization),
and latent attention in
[Latent Attention and Cross-Layer KV Sharing](24_chapter_lm-14-architectures.md#sec_lm_mla).
The hardware chapter's [The Memory Hierarchy](19_chapter_computational-performance.md#subsec_hw-bytes)
is the bandwidth ladder behind the gather cost, and the hybrid architectures
of [Hybrid Architectures](18_chapter_recurrent-modern-03-hybrid-architectures.md#sec_hybrids)
are the recurrent-state relative of the hybrid-state table.

### Limits of the Evidence <a id="paged-limits" name="paged-limits"></a>

The evidence is one model, one host, one trace and one reference store. The
model is Qwen3-0.6B and the engine is the book's `RaggedLM` with a reference
`PagedKV`; a larger model's bytes per token move the block counts and the
concurrency factor, while the allocator's identities and the waste formula
carry unchanged. The host is one RTX 4090 of the build box; the paged kernel's
slowdown percentages are the host's and the kernel's, and the gather's copy
cost depends on the host's memory bandwidth. The trace is the clipped Azure
conversation trace with outputs capped at 128 and its window fixed; a different
length mix changes the concurrency factor and the residue distribution, and the
equal-length counterexample is explicitly outside the uniform-residue band.
The slot-store baseline is the fixed 2,560-token slab, not a production
engine's cache manager; vLLM's rows are read from the committed artifact, so
the comparison with vLLM is a comparison of one reference implementation with
the committed production numbers rather than a live head-to-head on this host.

The block-size sweep's hit-rate preview is a preview of 13.4 on a downscaled
Mooncake excerpt and not a prefix-cache measurement; the downscaling (one
512-token block id to one 32-token page) changes the absolute hit rate and is
stated with the rows. The recurrent-state figures for Qwen3.5-2B are arithmetic
from the configuration, not measured by an engine; the hybrid allocator itself
is the production relative named, not implemented in the notebook, and the
sliding-window and recurrent operations of the assignment's Part B are the
toy that tests their invariants. The reference gather's cost is reported
separately and is not a claim about production kernels; 12.2's paged kernel is
the fast path, and its 3.2% slowdown at $B = 16$ is the number the timing rows
use. The assignment's reference numbers are measured once on the build box
with the instructor's solution and committed with the trace; they are grading
references, not general performance claims. Finally, the sweep's six loads and
three live seeds bound the intervals; the concurrency-over-time curve is the
quantity with the clearest signal, and the throughput and latency rows inherit
the seed noise stated in the artifact.

### Open Questions <a id="paged-open" name="paged-open"></a>

**The block size on a real length distribution and a real kernel.** The byte
argument's optimum depends on the per-block kernel cost $g$ and the prefix
granularity's loss, both measured only on one host and one excerpt. A trace
with a different length distribution and residue structure moves the waste
band; a different GPU's memory system moves $g$; and the prefix hit rate's
sensitivity to $B$ on a production trace with block hashes is the measurement
the preview only approximates. A joint fit of waste, gather time and hit-rate
loss over traces and cards would turn the section's design-variable paragraph
into a chosen default per hardware.

**Sharing at the granularity requests actually share.** The prefix cache of
13.4 matches whole blocks; a pair of requests that agree on 20 tokens share
only the first 16-token block and recompute the four beyond it, and the block
size decides how much of that partial agreement is wasted. Whether a hybrid
allocator should keep fine-grained hashes for short shared spans, store
partial blocks in a side structure, or accept the coarse block for the
kernel's sake is open; the prefix cache's two-level relatives and SGLang's
token-level radix are the literature's options, and the block-size sweep's
hit-rate column is the local evidence.

**Recurrent and sliding-window state in one pool.** The hybrid-state table's
recurrent layer keeps a fixed state per sequence and can be cached only at
saved snapshot boundaries; the snapshot interval $K$ trades the recompute cost
of a prefix hit against the state bytes stored. How a single allocator should
charge the full-attention blocks, the sliding window's live blocks and the
recurrent snapshots against one byte budget, and where the snapshot boundaries
should fall for a given trace's shared-prefix reuse, is the open problem the
exercise's toy allocator starts.

**Virtual memory against block tables at production page sizes.** vAttention's
hardware-page indirection removes the kernel's table lookup and keeps
contiguous kernels, at the cost of page-granular waste and coarser sharing.
The crossover between the two designs in waste, sharing and kernel speed on
long contexts is a calculation the section states qualitatively; a measured
comparison of the same pool, trace and model under both allocators, with the
page size varying, is not in the notebook.

**Allocation under overload and priority.** The allocator here frees blocks on
retirement and copies them on a divergent write; a server past saturation
preempts requests, recomputes or swaps them (13.5), and a priority class may
want to evict another class's shared blocks. An allocator that makes eviction
and recompute decisions with the block's reference count, its tier and its
tenant's objective as inputs, and the fragmentation that results under
overload, is the next section's and 13.6's territory.

### A Checklist for a Paged Allocator <a id="paged-checklist" name="paged-checklist"></a>

1. **Write the five invariants down and test them by property**: free or
   referenced but never both; reference count equals table entries; table
   length equals $\lceil \ell/B \rceil$; a shared block is never written in
   place; freeing everything returns every block exactly once. Run 20,000
   random operations at two seeds and stop on a violation.
2. **Test the divergence inside a shared partial block.** Fork sequences
   whose prompt length is not a multiple of $B$, append from each child into
   the shared last block, and check the other children's tokens are unchanged;
   a write in place passes full-block tests and fails this one.
3. **Keep the table and pool separate from the kernel.** Let `view` return the
   block table and the pool, and check attention over blocks in table order
   against a gather-then-attention reference in float32 (`atol = 1e-5`) at
   $B$ in $\lbrace 1, 4, 16 \rbrace$ before any timing.
4. **Report gather and kernel time separately.** The reference gather copies
   the cache per layer and can dominate a long-context step; the timing row
   that uses 12.2's paged kernel is the one that measures the indirection, and
   the gather's time is printed as the oracle's cost.
5. **Give the two stores equal bytes after tables and scratch**, asserted within
   1%, and report concurrency against the paged store's usable tokens, not its
   nominal pool.
6. **Compute the waste and concurrency factor before the run.** Expected waste
   $(B - 1)/2$ tokens under uniform residues, concurrency factor
   $G(B) = L\_\text{max}/(\bar\ell + (B - 1)/2)$, and the block-table bytes
   $4\lceil \ell/B \rceil$; print the residue distribution and the
   equal-length counterexample beside the measured band.
7. **Choose the block size from all four terms** — waste growing with $B$,
   metadata shrinking with $B$, kernel and gather cost per block, and
   prefix-cache granularity — with the byte optimum
   $B^\ast = \sqrt{2(4 + g)\ell/k\_{\text{KV}}}$ moving as the square root of
   the mean length; predict the sweep's turn before reading the hit-rate loss.
8. **Use the block size the kernel expects.** 16 tokens is the default of
   `d2l.paged_decode_attention` and the production compromise on this stack;
   state the block size in every timing row and every table.
9. **Keep rollback and fork cheap.** `truncate` drops suffix entries and
   decrements references; `fork` copies a table and increments references and
   moves no cache bytes; `copy_slot` swaps tables and moves no bytes. Check
   that a rejected speculative suffix returns its blocks to the free list.
10. **Handle hybrid layers explicitly.** A sliding-window layer frees blocks
    outside its window; a recurrent layer snapshots its fixed state at named
    boundaries and is cacheable only there. Do not pretend a recurrent state is
    a token sequence to page, and compute its per-sequence bytes from the
    configuration.

### What the Section Establishes <a id="paged-closing" name="paged-closing"></a>

A fixed slab per slot wastes three ways — internal tail inside the
reservation, external gaps even an exact-length oracle cannot use, and
duplicated prefixes — and paging removes the first two: a pool of fixed-size
blocks addressed through a per-sequence block table
($\text{physical} = \text{table}[\lfloor t/B \rfloor]$, offset $t \bmod B$)
allocates on demand, holds no reservation larger than a request's tokens, and
has no external fragmentation. The allocator is a free list and a reference
count, governed by five invariants (free or referenced never both; references
equal table entries; table length $\lceil \ell/B \rceil$; a shared block is
never written in place; freeing everything returns every block) that 20,000
random operations check before any timing. The paged read is 12.2's decode
kernel with the table lookup inside the key loop, 3.2% slower than a
contiguous read at $B = 16$ and 19% slower at $B = 1$, with the gather-then-
attention reference kept as the oracle and its copy reported separately;
vAttention is the virtual-memory alternative. Copy-on-write forks use
$\lfloor P/B \rfloor + n\lceil (T + r)/B \rceil$ blocks with $n - 1$ partial
copies (10 against 18 for the 70-token three-sample case), and a width-$w$ beam
needs at most $w - p$ copies per step. Uniform residues give expected waste
$(B - 1)/2$ tokens and variance $(B^2 - 1)/12$, the concurrency factor
$G(B) = L\_\text{max}/(\bar\ell + (B - 1)/2)$ is 8.1 for the 64-request example
and 5.04 for the opening cell's 8 GiB pool, and the block size balances waste,
metadata, kernel cost and prefix granularity. On the notebook's 8 GiB pool the
paged store lifts 29 slots to about five times the concurrency at equal bytes,
with waste measured against the predicted band and fork block counts exact; the
slot store's static slabs give way to blocks that
[Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching)
will share across requests.

### Notation for This Section <a id="paged-notation" name="paged-notation"></a>

| symbol | meaning |
|---|---|
| $\ell$, $L\_\text{max}$ | live sequence length; slot-store reservation length |
| $B$, $q$, $r$ | block size; $\lfloor P/B \rfloor$ full prompt blocks; $P \bmod B$ partial-block tokens |
| $k\_{\text{KV}}$ | cache bytes per token (112 KiB for Qwen3-0.6B; 96 KiB for Qwen3-30B-A3B) |
| $\text{table}[\cdot]$ | per-sequence block table: logical block to physical block |
| $C$ | pool token capacity |
| $\bar\ell$ | mean live length of the trace |
| $G(B)$ | concurrency factor $L\_\text{max}/(\bar\ell + (B - 1)/2)$ |
| $g$ | per-block kernel and gather cost in bytes |
| $n$, $T$, $P$ | forked samples; generated tokens per sample; prompt length |
| $w$, $p$ | beam width; distinct parent beams in a step |
| $I1$–$I5$ | the allocator's five invariants |

### Reading the Section's Claims <a id="paged-reading" name="paged-reading"></a>

The section makes four kinds of statements. The **identities and derivations**
— the block address $\text{physical} = \text{table}[\lfloor t/B \rfloor]$ with
offset $t \bmod B$, the waste mean $(B - 1)/2$ and variance $(B^2 - 1)/12$,
the concurrency factor $G(B) = L\_\text{max}/(\bar\ell + (B - 1)/2)$, the
block-table overhead $4\lceil \ell/B \rceil$, the fork count
$\lfloor P/B \rfloor + n\lceil (T + r)/B \rceil$ with $n - 1$ partial copies,
the block-size optimum $B^\ast = \sqrt{2(4 + g)\ell/k\_{\text{KV}}}$ and the
beam bound $w - p$ — are derivations, and the worked cases check them on
numbers small enough to recompute. The **implementation checks** — the five
allocator invariants under 20,000 random operations at two seeds, the partial-
block divergence test, the reference gather and paged kernel against contiguous
attention at `atol = 1e-5` for $B$ in $\lbrace 1, 4, 16 \rbrace$, `RaggedLM`
logits on `PagedKV` against the full forward at `atol = rtol = 1e-4`, and
`FastGenerator.generate` equal token ids against the slot store — are exact to
tolerance and fail loudly. The **model claims** — equal pool bytes raising the
concurrent-sequence count by the predicted factor (computed from the clipped
length distribution before the run and then measured) and saturation throughput
with it until decode turns compute- or cache-read-bound, latencies unchanged
below saturation within noise, measured waste matching $(B - 1)/2$ with its
band and the equal-length counterexample breaking the residue assumption, and
fork block counts equal to the formula exactly — are measured on Qwen3-0.6B on
this host under the stated protocol, with vLLM read from the committed
artifact. The **directions from the literature** — PagedAttention's memory
model and copy-on-write, vAttention's virtual-memory alternative, FlashInfer's
paged layouts, vLLM's block manager and its hybrid relative, and the
block-size practice of 16 tokens — are stated where the section's measurement
agrees; the magnitudes are the notebook's and the host's.

### Summary <a id="summary-3" name="summary-3"></a>

- A slot store wastes internal space ($L\_\text{max} - \ell$ per request),
  external gaps even an exact-length oracle cannot avoid, and duplicated
  prefixes. Paging removes the first two: fixed blocks of $B$ tokens in a
  pool, mapped by a per-sequence block table
  ($\text{physical} = \text{table}[t // B]$, offset $t \bmod B$), allocated on
  demand; waste per sequence is at most $B - 1$ tokens.
- The allocator is a free list and reference count with five invariants: a
  block is free or referenced never both; references equal table entries;
  table length $\lceil \ell/B \rceil$; a shared block is never written in
  place; freeing everything returns every block. Property tests under 20,000
  random operations at two seeds, including divergence inside shared partial
  blocks, check them before timing.
- The paged read is 12.2's decode kernel with the block-table indirection
  inside the key loop: 3.2% slower than a contiguous read at $B = 16$, 19% at
  $B = 1$ and about 1.5% at $B = 256$ at 32,768 tokens. The reference gather
  copies the cache per layer and is reported separately; vAttention keeps the
  cache contiguous with hardware page tables instead.
- Copy-on-write forks from a $P = qB + r$ prompt into $n$ samples of $T$
  tokens use $\lfloor P/B \rfloor + n\lceil (T + r)/B \rceil$ blocks with
  $n - 1$ partial copies (10 against 18 for $P = 70$, $T = 20$, $n = 3$,
  $B = 16$); a width-$w$ beam needs at most $w - p$ copies per step; `truncate`
  rolls back a suffix and `copy_slot` swaps tables without moving bytes.
- Uniform residues give expected waste $(B - 1)/2$ tokens (variance
  $(B^2 - 1)/12$; 7.5 tokens at $B = 16$) and concurrency factor
  $G(B) = L\_\text{max}/(\bar\ell + (B - 1)/2)$: 8.1 for the 64-request example
  and 5.04 for the opening cell's 8 GiB pool; block-table overhead is 4 bytes
  per block.
- The block size balances waste growing with $B$, metadata and kernel cost
  shrinking with $B$ ($B^\ast = \sqrt{2(4 + g)\ell/k\_{\text{KV}}}$, moving as
  the square root of the mean length), and prefix-cache granularity coarsening
  with $B$; 16 tokens is the production compromise.
- Qwen3-30B-A3B: 98,304 bytes per token, 1.5 MiB per 16-token block, 6,826
  blocks (109,216 tokens) in 10 GiB, 215 sequences at mean 500 tokens against
  26 reservation slots. Hybrid layers: full-attention blocks grow, sliding
  windows free old blocks, recurrent states are fixed per sequence (about 18
  MiB for Qwen3.5-2B from config) and cacheable only at snapshot boundaries.
- The notebook checks allocator invariants and exactness first, then sweeps
  `SlotKV` against `PagedKV` at equal 8 GiB over six loads and the block size
  over 1 to 128 with waste, gather time and prefix hit rate.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(check) Bytes and blocks of Qwen3-30B-A3B.** Compute its cache bytes per
   token, bytes per block at $B = 16$, the blocks in a 10 GiB pool and the
   expected waste per sequence; then the number of concurrent sequences at a
   mean length of 500 tokens and the concurrency factor against 4,096-token
   slots.
1. **(check) A three-sample fork.** From a 70-token prompt at $B = 16$, three
   samples each generating 20 tokens with copy-on-write, compute the blocks
   used and the partial copies; compare with no sharing and in bytes for
   Qwen3-0.6B.
1. **(derive) The optimal block size.** Derive the block size that minimizes
   waste plus per-block overhead, $B^\ast = \sqrt{2(4 + g)\ell/k\_{\text{KV}}}$,
   and explain how it moves with the mean length; say why pure byte terms
   alone would pick $B = 1$ and what $g$ represents.
1. **(derive) Beam search copies.** Show that a beam search of width $w$ over
   $p$ distinct parents needs at most $w - p$ block copies per step, and give a
   step that attains the bound.
1. **(measure) The block-size sweep.** Run the sweep over $B$ in $\lbrace 1,
   4, 8, 16, 32, 64, 128 \rbrace$, predict the byte optimum from the fitted
   formula before reading the hit-rate loss, and report where the combined
   curve turns on the Mooncake excerpt.
1. **(measure) Paged kernel against the gather.** Time the paged kernel against
   the gather-then-attention reference at $B$ in $\lbrace 1, 16, 256 \rbrace$
   and three contexts with 12.2's kernel inside the engine, and attribute the
   difference to the indirection and the copy.
1. **(open) A two-layer-type allocator.** Extend the allocator to a toy with
   sliding-window layers (blocks freed outside the window) and a recurrent
   layer snapshotted every $K$ tokens, and find the $K$ that equalizes state
   and cache bytes on the Mooncake excerpt.
1. **(check) The concurrency factor.** For 64 requests with maximum length
   4,096 and mean 500 tokens, compute $G(16)$ and the opening cell's
   $G(16)$ for the 8 GiB pool with 2,560-token slots; say what happens to the
   factor if the mean length halves.

<a id="sec_lm_a10" name="sec_lm_a10"></a>The chapter's assignment A10 lives at
the end of this section: starting from the given `a10_engine/` files
(`requests.py`, `ragged_lm.py`, `kv_manager.py`, `harness.py`), write the
`scheduler.py` of Part A (13.2's three policies, token budget, admission and
preemption by recomputation per 13.5), `block_alloc.py` and `paged_kv.py` of
Part B (this section's allocator and store with invariants I1 to I5),
`radix.py` of Part C (13.4's prefix cache), and optionally the Part D
speculator of 12.4 with `PagedKV.truncate` as rollback. The checks are the
allocator invariants under 20,000 random operations at two seeds, paged
attention against contiguous attention at `atol = rtol = 1e-5`, engine logits
against the full forward at chunk sizes 1, 7, 64 and 512 at `1e-4`, batch
invariance under 12.3's `det_mode`, prefix hit counts equal to
`d2l.oracle_hit_rate` at unbounded capacity, throughput and tail latencies
within the committed reference's bands, and an optional speculation arm with
greedy equality and a chi-square test of the first sampled token; the
references are committed as `lm-a10-trace` and `lm-a10-reference`. The written
analysis asks five questions — fit the step model, locate each policy's knee,
choose the block size with this section's formula, attribute the gap to vLLM
from a profile, and measure the cost of deterministic mode and the first
operation that breaks invariance — each at most 250 words with a plot.
