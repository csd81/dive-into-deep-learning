# Parallelism Beyond One Node — Part 3 of 4

Part 3 of 4 of [Parallelism Beyond One Node](07_parallelism.md).

## Expert Parallelism <a id="sec_lm_expert_parallel" name="sec_lm_expert_parallel"></a>

The axes so far split a dense model: data parallelism repeats it, tensor parallelism cuts its matrices, pipeline parallelism cuts its layers, context parallelism cuts the sequence. A mixture-of-experts model adds an axis of its own: a sparse feed-forward layer holds $E$ experts and sends each token to the top $k$, so weights split by expert and each token needs only its chosen experts. On different devices the routes become an all-to-all, and the layer's time is set by the busiest rank's traffic rather than the average.

The reader built the mixture layer of [Section 11.7](03_transformers-02-scaling-laws.md#sec_moe) with capacity-buffer dispatch and met routing collapse. Qwen3-30B-A3B has 128 experts, eight chosen per token, placed over eight GPUs at sixteen per device; each token's top-eight choice names several devices, so every layer sends most tokens to another GPU and brings results back. This section answers how many bytes a layer moves, which rank sets the layer's time under a skewed router, and what changes when experts span nodes.

Qwen3-30B-A3B's shape makes the arithmetic concrete: $E = 128$ experts of hidden width $d = 2{,}048$ and expert width $f = 768$, each SwiGLU expert ($W\_g$, $W\_1$, $W\_2$) holding $3 d f = 4.72$ million parameters; 128 experts give 604 million parameters per layer and 48 layers about 29 billion — the 30B of the name. A token activates 8 of 128 experts ($k/E = 6.25$ percent), so active expert parameters per layer are $8 \times 4.72 = 37.7$ million and a token's path uses roughly three billion active parameters against thirty total. The training state of 30.5 billion parameters at 16 bytes is 488 GB; over eight expert ranks that is 61 GB per rank, above a 40 GB card, so the expert shard's state must also be FSDP-sharded or spread over more ranks. Hence the eight-GPU training runs use a smaller mixture and Qwen3-30B-A3B appears only in router profiling, and the composed-layout section places expert parallelism on the same mesh as data and tensor parallelism.

### Dispatch and Combine <a id="ep-dispatch" name="ep-dispatch"></a>

Put $e$ ranks on the expert axis, with $E/e$ experts each. Every rank still holds attention, router and norms and processes its local tokens; only the expert matrices are split. A layer's feed-forward forward pass is two all-to-alls around local expert compute:

1. **Dispatch.** Each rank computes the router's top-<span></span>$k$ expert ids and gate weights for its $n$ local tokens. For every (token, expert) pair whose expert is remote, it packs one copy of the hidden vector (width $d$, $e\_b$ bytes per element) and sends it to that rank; local pairs stay.
1. **Expert compute.** Each rank multiplies received copies, together with local ones, by the experts it owns.
1. **Combine.** Each rank returns every expert's output to the token's rank, where the $k$ outputs are gate-weighted and summed into the token's feed-forward output.

The backward is the adjoint: expert-output gradients are dispatched to their experts, expert gradients are computed locally, and token gradients are combined back. A token's copy and its gradient each cross the wire once in each direction, so backward doubles dispatch-and-combine traffic.

Grouping copies is a deterministic permutation of token copies, kept as a pure CPU-testable function of the routing. `d2l.dispatch_plan(topk_ids, num_ranks, experts_per_rank)` assigns each copy a destination rank, sorts copies by destination, and returns the permutation, per-rank receive counts, and inverse permutation restoring token order:

```python
def dispatch_plan(topk_ids, num_ranks, experts_per_rank):
    """Group token copies by destination rank (pure, CPU-testable)."""
    dest = topk_ids // experts_per_rank
    order = torch.argsort(dest.flatten(), stable=True)
    counts = torch.bincount(dest.flatten(), minlength=num_ranks)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel())
    return order, counts, inverse
```

Across ranks, a tiny all-to-all announces `counts`, and `all_to_all_single` passes the sorted copies with those split sizes; the inverse permutation restores outputs. The counts exchange and sort are part of the cost even though they carry almost no bytes.

Under uniform routing a fraction $(e - 1)/e$ of the $n k$ copies leaves each rank. Each copy is $d e\_b$ bytes, sent once and returned once in forward, repeated in backward, so wire bytes per rank per layer per step are

$$B\_{\text{EP}} = 4 n k d e\_b \frac{e - 1}{e}.$$

For $d = 1{,}024$, $k = 2$, $e = 8$, bf16 $e\_b = 2$, this is $4 \cdot 2 \cdot 1{,}024 \cdot 2 \cdot 7/8 = 14{,}336$ bytes per token per layer. SwiGLU expert compute is $18 k d f$ FLOPs per token over forward and backward, so the communication-to-compute ratio at achieved rate $\eta F$ and link rate $\beta$ is

$$\rho\_{\text{EP}} = \frac{B\_{\text{EP}} / \beta}{18 n k d f / (\eta F)}
= \frac{2 e\_b}{9} \frac{e - 1}{e} \frac{\eta F}{f \beta}.$$

The width $d$ and top-<span></span>$k$ cancel; what remains is the chip's ridge $\eta F/\beta$ over the expert width. Fine-grained experts (small $f$) raise the ratio, the pressure behind placing experts on fast node links and behind latent-width dispatch. Qwen3-30B-A3B ($d = 2{,}048$, $k = 8$, $e = 8$, bf16) moves $4 \cdot 2{,}048 \cdot 8 \cdot 2 \cdot 7/8 = 114{,}688$ bytes per token per layer, about 112 KiB. The copy is the hidden vector after the norm; the gate multiplies the expert output at combine, and top-<span></span>$k$ weights may be renormalized.

Deduplication changes the byte formula: since a token's $k$ chosen experts may share a destination rank, the expected number of distinct ranks visited is

$$R = e\left(1 - \frac{\binom{E - E/e}{k}}{\binom{E}{k}}\right),$$

the complement-of-a-hypergeometric expression also appearing in node-limited routing. For $E = 128$, $e = 8$, $k = 8$, the product is about $0.333$, so $R = 8 \times 0.667 = 5.34$ ranks, one home about $0.667$ of the time, leaving 4.67 remote destinations against seven remote copies. One copy per remote destination cuts wire bytes by $4.67/7 = 0.667$, from 112 KiB to about 74.7 KiB per token per layer, at the price of sending a mask for which of the rank's experts each token chose and picking rows from the larger receive buffer.

Latent-width dispatch attacks from the other side: a compressed latent of width $d\_l \lt d$, produced by a down-projection before dispatch and restored by an up-projection after combine, multiplies every copy by $d\_l/d$. The expert matrices take the latent ($W\_g, W\_1 \in \mathbb{R}^{d\_l \times f}$, $W\_2 \in \mathbb{R}^{f \times d\_l}$), so parameters fall with $d\_l$ too. The communication-to-compute ratio is unchanged because both sides scale with width; compression buys wire time and memory at the price of hidden capacity. The levers multiply: deduplicated latent dispatch moves $0.667 \times d\_l/d$ of the reference bytes.

### The Backward of Dispatch and Combine <a id="ep-backward" name="ep-backward"></a>

The backward reverses every arrow, and writing it down catches bugs byte counts do not. In the combine's backward, the upstream gradient of the combined output is scattered by the inverse permutation to each expert's returned row and multiplied by the gate $g\_{t,i}$ to form the gradient with respect to the expert's output; the gate gradient is $\langle dY\_t, o\_{t,i}\rangle$ per selected expert. The expert-output gradient is dispatched by the same all-to-all with the same split counts (routing unchanged); the expert backward differentiates its matrices from carried token inputs; the hidden-state gradient is combined back by the adjoint dispatch (another all-to-all with the transposed permutation). The gate gradient sums over top-<span></span>$k$ slots and flows into the softmax and router matrix locally.

Two easy mistakes: first, inverse and transpose permutations differ when a token has several copies; reusing the forward `order` in backward without transposing moves gradients between wrong rows of the same destination and passes shape checks. Second, the gate must be applied on the correct side: the expert-output gradient carries the gate, the gate gradient uses the unweighted expert output, and a duplicated gate multiplies the token gradient by $g^2$ invisibly in the loss. The float64 oracle compares gate, router and each expert-matrix gradient separately. Reusing saved send indices and split counts from forward saves the backward counts all-to-all — one integer per copy, one collective latency per layer; recomputing routing from saved logits is cheap but needs a tie-breaking determinism check.

### Routing, Gating and Grouped Kernels <a id="ep-routing" name="ep-routing"></a>

The router is a $d \times E$ matrix producing $E$ logits per local token; softmax gives gate probabilities and top-<span></span>$k$ selects the largest. The selection is discrete and non-differentiable, so router gradients flow only through selected gate probabilities; unselected experts get gradient only from a load-balancing term. Tie-breaking by the `topk` kernel must match between reference and parallel run, or ties diverge. Top-<span></span>$k$ probabilities are often renormalized to sum to one; a capacity-dropped token has zero feed-forward contribution, and unnormalized gates would silently shrink its residual.

The grouped matrix product is the expert-side kernel: after dispatch, copies are sorted by expert, and a grouped product applies each expert's matrices to its contiguous segment in one launch instead of $E/e$. Three options: a per-expert loop (the reference, $E/e$ launches per matrix); a padded batched product (pads each segment to the largest count, adding padding fraction $M\_{\max}/\mu - 1$ arithmetic); and `torch._grouped_mm`, the private grouped kernel, which skips padding but whose availability varies by build. The grouped product needs the offsets array on device — the counts already produced by dispatch. The per-expert loop needs host counts to slice tensors, a `.tolist()` stall; grouped kernels read offsets on device. DeepEP's GPU-initiated dispatch and combine poll the network and write directly into expert buffers without the CPU knowing counts, but requires Hopper or newer and is described rather than run on the A100 node; the notebook times all three kernels and reports measured host-sync time.

### Capacity Buffers and Dropless Execution <a id="ep-capacity" name="ep-capacity"></a>

The all-to-all must know how many copies each rank receives before allocating buffers, and that number is data-dependent. **Static capacity** gives every expert a fixed buffer of capacity factor times expected load and drops copies beyond it: the schedule is fixed, shapes never change, nothing synchronizes with the host, but the function silently changes whenever a rank overflows, and the drop fraction rises with skew. **Dropless** execution exchanges per-destination counts, pads each rank's receive batch to the largest count, and runs the experts with a grouped product that skips padding. The counts all-to-all is tiny, but reading counts on the host (`.tolist()` or `.item()`) is one device-to-host synchronization per layer, a stall on the timeline; DeepEP hides it with GPU-initiated dispatch. The trade is explicit: static capacity removes synchronization and may drop tokens; dropless keeps every token and pays a host sync unless that kernel hides it.

Static capacity is $C = \lceil \text{factor} \cdot n k / E \rceil$ per expert. Under uniform routing a rank's load is binomial with $n k$ choices and probability $1/E$: mean $\mu = n k/E$, standard deviation $\sqrt{n k (1 - 1/E)/E}$. With $n = 4{,}096$, $k = 8$, $E = 128$: $\mu = 256$, standard deviation 15.9, and factor 1.25 gives $C = 320$, four sigmas above mean. A normal tail at four sigma is $3 \times 10^{-5}$ per expert, so any of 128 experts overflowing is about 0.4 percent and uniform drops are negligible. A trained router is not uniform: the skew subsection's Zipf(1) puts $p\_1 = 1/H\_{128} = 0.184$ on the top expert, so with $k = 8$ independent draws a token chooses it with probability $1 - (1 - p\_1)^8 = 0.80$; its capacity at factor 1.25 is 7.8 percent of tokens, so roughly 90 percent of copies to it are dropped and the function changes materially. Hence the skew sweep and capacity cell run together, and production trains a load-balancing loss first.

### Gradients, Replication and Loss Scaling <a id="ep-gradients" name="ep-gradients"></a>

Two kinds of parameter live in an expert-parallel layer and reduce over different groups. The router, attention weights and norms are replicated on every rank of the expert group; each rank's tokens contribute a partial gradient, so their complete gradient is one all-reduce over the expert-parallel group. The experts are not replicated: each rank owns a shard and sees copies of tokens from every rank, so its expert gradient is already the sum over tokens routed to that expert. Only when data parallelism replicates the same expert shard does the expert gradient reduce, and then only over that shard's replica group.

The two groups scale alike only if the loss is normalized by the global token count. Dividing each rank's local loss by its own $n$ makes a replicated parameter's gradient off by the factor $e$ relative to the single-process gradient, and an expert's gradient is summed over copies from every rank and needs the same global denominator: with $n$ local tokens on each of $e$ ranks, the correct gradient is $\frac{1}{e n}\sum\_r\sum\_{t \in r} \nabla \ell\_{rt}$, while local normalization gives $\frac{1}{n}\sum\_{r,t}\nabla \ell\_{rt}$, exactly $e$ times too large. The float64 oracle runs this wrong-scaling variant on purpose and asserts it fails by exactly $e$ on every parameter, replicated or sharded, the same way the counter-example of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) isolated the missing adjoint all-reduce. In a larger mesh where tensor parallelism also splits expert shards, the expert gradient reduces over the expert and tensor-parallel groups; the rule of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) still applies: a replicated parameter reduces iff each rank's loss depends on it through a different part of the computation.

The replicated set is not only the router: attention, norms and embeddings are on every rank too. Qwen3-30B-A3B's attention of one layer ($d = 2{,}048$, 32 query heads, 4 key-value heads, head dimension 128) holds $d(32 \cdot 128) + 2d(4 \cdot 128) + (32 \cdot 128)d = 18.9$ million parameters, 0.91 billion over 48 layers; the ring all-reduce of their bf16 gradients over $e = 8$ ranks moves $2(e-1)/e \cdot 2 \times 0.91 \times 10^9 = 3.2$ GB per rank per step. That is small against dispatch (about 15 GB per step with deduplication, 22.5 GB without, at 4,096 tokens per rank) but not negligible — the reduction is once per step, dispatch per layer, a ratio of about one to seven for this model. With a data-parallel replica, the expert gradient reduces over the replica group while replicated attention still reduces over the full mesh.

### Skew and Node-Limited Routing <a id="ep-skew" name="ep-skew"></a>

An all-to-all is synchronous: every rank waits for the last byte, so the layer's cost is set by the busiest destination, not the mean. Uniform multinomial routing has rank-load ratio near one at realistic token counts (spread falls as the inverse square root of load); the problem is the trained router, whose top choices concentrate on favourites. The skew sweep replaces the router with `d2l.sample_routing(n, E, k, skew)`, a Zipf law $p\_i \propto i^{-\text{skew}}$ over the $E$ experts ($0$ to $2$), draws each token's $k$ distinct experts without replacement, measures the rank-load ratio, and checks that each dispatch variant's time grows linearly with it. At skew 1 over 128 experts, $p\_1 = 1/H\_{128} = 0.184$ and $p\_{128} = 0.0014$; at skew 2 the first expert is chosen by essentially every token. The top expert's expected share is $n[1 - (1 - p\_1)^k]$: at skew 1, $0.80n$ against a uniform $0.0625n$, a factor of 13. The rank-load ratio moves from near one at skew 0 to several at skew 1.

Across nodes the same problem has a structural fix. Let $E$ experts sit over $N$ nodes and suppose a token's $k$ chosen experts are distinct. The expected number of distinct nodes a token visits is

$$N \left(1 - \frac{\binom{E - E/N}{k}}{\binom{E}{k}}\right).$$

With $E = 256$, $k = 8$, $N = 8$, this is $5.29$ of eight nodes against seven remote copies without deduplication. Node-limited routing goes further: it groups experts into nodes and lets a token choose experts from at most a few groups (DeepSeek-V3 chooses four of eight), capping destination nodes rather than merely deduplicating; each destination receives one copy per token and reads the experts it needs.

| $E$ | $N$ | $k$ | $P(\text{one node empty})$ | expected distinct nodes | node cap |
|---|---|---|---|---|---|
| 256 | 8 | 8 | 0.338 | 5.29 | 4 (DeepSeek-V3) |
| 128 | 8 | 8 | 0.333 | 5.34 | none |
| 64 | 4 | 8 | 0.085 | 3.66 | 4 |
| 64 | 4 | 4 | 0.306 | 2.78 | 4 |

For $E = 256$ over eight nodes, deduplication reduces seven copies to 5.29 distinct nodes and a node limit of four caps that at four, funnelling tokens whose choices spanned more nodes into the allowed four and raising those nodes' loads; for $E = 64$ over four nodes a cap of four equals the node count and does nothing (3.66 is the deduplicated count). With $d = 2{,}048$, bf16, $4 d e\_b = 16{,}384$ bytes per distinct destination node: 86.7 KB at 5.29 nodes, 65.5 KB under the cap of four, 60.0 KB at 3.66, 45.5 KB at 2.78.

| dispatch variant | host synchronization | dropped tokens | note |
|---|---|---|---|
| per-expert loop | one per layer | none | reference, slow |
| grouped matrix product | one per layer | none | padding skipped by the kernel |
| static capacity, factor 1.25 | none | overflow only | silently changes the function |

### Routing Through the Tensor Axis <a id="ep-tensor" name="ep-tensor"></a>

Tensor parallelism can split each expert's three matrices across $t$ ranks: $W\_g$ and $W\_1$ column-parallel over $f$, $W\_2$ row-parallel, with the token's copy replicated so every rank in the group multiplies its slice. Dispatch then addresses a group of $t$ ranks: send a copy to each rank ($t$ copies of $d e\_b$ per destination group) or send one to the group's first rank and all-gather it inside the NVLink domain. The expert's output is $W\_2$'s partial sum, all-reduced inside the tensor group before combine returns one vector per token, so combine bytes over the expert axis are unchanged while dispatch bytes multiply by $t$ when group ranks count as separate destinations. The tensor group also pays its own activation all-reduces inside each expert (the column-row pair of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) with expert width $f$). Since dispatch dominates on a slow link, production mixtures usually set expert tensor-parallel degree to one, put tensor parallelism on attention and dense parts, or shard experts with FSDP.

Reduction groups follow the axes: an expert matrix split by tensor parallelism all-reduces its partial gradient over the tensor group; replicated over $k$ data-parallel replicas, over the replica group; the local expert shard is the intersection of the $e$ expert, $t$ tensor and $k$ replica axes of the mesh. Unreplicated attention and router reduce over the expert group and any replication axes — a parameter reduces exactly over the axes along which it is replicated, each with its own collective sequence.

### What Sets the Layer's Time <a id="ep-limits" name="ep-limits"></a>

Layer time is the larger of expert compute and the busiest rank's transfer. An all-to-all takes approximately $\alpha\_{\text{alltoall}} + \text{bytes}/\beta$: microseconds within a node, milliseconds across nodes; at small batches the constant dominates. Per-rank traffic depends on tokens per rank $n$ and $(e - 1)/e$ ($7/8$ at $e = 8$, $15/16$ at $e = 16$): doubling the expert degree doubles capacity per rank but barely changes the wire fraction, so the all-to-all spans more links rather than moving much more per rank.

The latency floor has a number. With four collectives per layer (dispatch and combine forward, their adjoints backward),

$$\rho\_{\text{EP,lat}} = \frac{2 e\_b}{9}\frac{e - 1}{e}\frac{\eta F}{f \beta} + \frac{2 \alpha \eta F}{9 n k d f}.$$

The second term falls as $1/n$. At $\eta F = 200$ TFLOP/s, $\alpha = 10\\,\mu\text{s}$, $k = 8$, $d = 2{,}048$, $f = 768$, it is $35.3/n$: 0.55 at 64 tokens per rank, 0.14 at 256, 0.009 at 4,096, against a bandwidth term of 0.34 on a 300 GB/s NVSwitch link:

| tokens per rank $n$ | latency term | total on 300 GB/s | total on 15 GB/s |
|---|---|---|---|
| 64 | 0.55 | 0.89 | 7.30 |
| 256 | 0.14 | 0.48 | 6.89 |
| 1,024 | 0.03 | 0.37 | 6.78 |
| 4,096 | 0.01 | 0.35 | 6.76 |

On the fast link the layer is compute-bound above about a hundred tokens per rank; on a 15 GB/s card the bandwidth ratio is 6.75 and the layer is exposed at every batch — the quantitative case for keeping the all-to-all inside NVLink. Across nodes, $\alpha$ of a millisecond per collective adds $4 L \alpha = 192$ ms over 48 layers against 223 ms of compute at 4,096 tokens per rank — half a step — which is why node-limited routing and large per-rank batches are required. A dispatch ratio that follows $1/n$ at small $n$ and flattens at the bandwidth ratio is the fingerprint of this alpha-beta model.

### A Layer of Qwen3-30B-A3B in Numbers <a id="ep-worked" name="ep-worked"></a>

One layer holds 128 experts of $3 d f = 4.72$ million parameters each, 604 million expert parameters, plus 18.9 million attention parameters and a 262-thousand-parameter router, 623 million in all; at 16 bytes per parameter its state is 9.97 GB, and 48 layers about 478 GB (488 GB with embeddings and final norm). On $e = 8$ expert ranks the expert state is 58 GB per rank before FSDP, so the real model's training plan shards each expert's state over replicas or uses more expert ranks.

Compute per token per layer is $6 \times 18.9$ million $= 113$ million FLOPs for attention's linear layers plus $6 k d f = 6 \times 8 \times 2{,}048 \times 768 = 226$ million FLOPs for the eight selected experts (three matrices, $3 d f$ parameters, six FLOPs per parameter over forward and backward), 340 million per layer and 16.3 GFLOPs over 48 layers; the vocabulary head adds $6 V d = 1.9$ GFLOPs per supervised token, giving about 18 GFLOPs per token. At 200 TFLOP/s and $n = 4{,}096$ tokens per rank, a step costs $4{,}096 \times 1.8 \times 10^{10}/(2 \times 10^{14}) = 0.37$ s per rank: 11,000 tokens per second per GPU and 88,000 for the eight-GPU node.

Communication is comparable on NVLink and dominant across nodes. Deduplicated dispatch and combine is 74.7 KiB per token per layer, so 4,096 tokens per rank over 48 layers move 15.0 GB per rank per step: 50 ms at 300 GB/s and 1.0 s at 15 GB/s; the attention gradient all-reduce adds 3.2 GB per step (11 ms fast, 0.21 s slow). On NVSwitch the ~60 ms of communication is a sixth of the 0.37 s compute and can overlap backward where layer $l$'s dispatch hides behind layer $l-1$'s compute; on the 15 GB/s card 1.2 s is three times compute and wire-bound.

Activation memory: at 34 bytes per element, $34 \times 4{,}096 \times 2{,}048 = 285$ MB per layer, 13.7 GB over 48 layers without checkpointing, and 0.8 GB with checkpointed inputs ($2 d$ bytes per token per layer). A 40 GB card cannot hold 58 GB of expert state beside 13.7 GB of activations; FSDP of degree 2 cuts state to 29 GB and checkpointing activations to 0.8 GB.

### Expert Parallelism on the Composed Mesh <a id="ep-mesh" name="ep-mesh"></a>

Expert parallelism is one axis of a grid with expert degree $e$, data-parallel/FSDP replicas $k$ and tensor degree $t$, giving $e k t$ ranks. Each rank holds $1/e$ of the experts, $1/t$ of each expert's matrices if tensor parallelism splits them, and $1/k$ of its state if FSDP shards over replicas: expert state is $16 P\_{\text{expert}}/(e k t)$ per rank and replicated attention state $16 P\_{\text{attn}}/(t k)$. For Qwen3-30B-A3B's 29 billion expert parameters with $e = 8$, $t = 1$, $k = 2$, expert state is $16 \times 29 \times 10^9/16 = 29$ GB per rank (488 GB over 16 ranks); $e = 8$, $k = 2$, $t = 2$ halves it to 14.5 GB at the cost of tensor-parallel all-reduces inside experts and attention. The $k$ replicas ring all-reduce the expert shard's gradient once per step; the $e$ ranks run dispatch/combine all-to-alls per layer; the $t$ ranks run per-layer all-reduces inside the matmuls. The three frequencies — per step, per layer, twice per layer — sum to the cost the cost model of [Section 23.7](#sec_lm_composing_parallelism) minimizes.

### What the Notebook Measures <a id="ep-notebook" name="ep-notebook"></a>

The notebook asks whether a small mixture with $e = 8$ matches one GPU's loss and whether layer time grows linearly with rank-load ratio. The oracle `d2l.EPMoE.from_reference` shards a mixture layer's experts on four gloo ranks in float64 and compares every parameter gradient, with the two reduction groups, against the single-process layer on concatenated tokens; the wrong-scaling variant fails by exactly $e$, and `CommCounter` bytes equal $B\_{\text{EP}}$ under balanced routing. The node part trains the 1.7B-parameter mixture (16 layers, 64 experts, top-4) with $e = 8$ for 200 steps against one GPU: loss within the paired noise band, `comm_events` bytes per layer within 2% of the formula. The skew sweep runs `d2l.sample_routing` at Zipf skew 0 to 2 through the three dispatch variants and plots per-layer time against rank-load ratio, expecting a line through the ratio-one point within 15%. Qwen3-30B-A3B's real routers are hooked over a 64k-token sample, frequencies committed as `lm-qwen3-30b-a3b-expert-load`, and load ratio computed under contiguous and permuted placement. T1 runs two to four gloo float64 ranks with eight experts, top-2, hidden size 64 and two layers. Claims: loss matches one GPU within the band, dispatch time tracks the busiest rank linearly, and dropless execution pays a visible host synchronization per layer.

<!-- Figure slot: fig_lm_par_ep_dispatch: tokens leaving and returning to one rank through the two all-to-alls, the permutation and its inverse. -->
<!-- Figure slot: fig_lm_par_ep_skew: layer time against rank-load ratio for the three dispatch variants. -->
<!-- Figure slot: fig_lm_par_ep_nodes: node-limited routing: experts across nodes, deduplicated sends. -->

<!-- Figure slot: fig_lm_par_mesh_links: the five axes on two nodes' links, with the group of one GPU highlighted. -->
<!-- Figure slot: fig_lm_par_layout_rank: predicted against measured step time for the layouts run. -->
<!-- Figure slot: fig_lm_par_mfu_waterfall: MFU factors as bars per run. -->

### Summary <a id="summary-6" name="summary-6"></a>

- Expert parallelism places $E$ experts on $e$ ranks and turns routes into two all-to-alls, dispatch and combine, with adjoints in backward. Dispatch groups copies by destination through a pure permutation; under uniform routing $(e-1)/e$ of copies leave each rank.
- Wire bytes per rank per layer per step are $B\_{\text{EP}} = 4 n k d e\_b (e - 1)/e$; the communication-to-compute ratio is $\rho\_{\text{EP}} = \frac{2 e\_b}{9}\frac{e-1}{e}\frac{\eta F}{f\beta}$, independent of $d$ and $k$ and rising for fine-grained experts.
- Replicated parameters (router, attention, norms) reduce over all ranks; expert parameters over replicas of the same shard only; the loss divides by the global token count — local normalization is wrong by $e$.
- The busiest rank sets layer time, driven by a trained router's skew; node-limited routing caps destination nodes with expected count $N(1 - \binom{E-E/N}{k}/\binom{E}{k})$, and rank deduplication visits $R = e(1 - \binom{E-E/e}{k}/\binom{E}{k})$ ranks (5.34 for Qwen3-30B-A3B), cutting bytes to 0.667; latent width multiplies copy size by $d\_l/d$.
- Static capacity needs no host synchronization and drops overflow; dropless keeps every token but pays one device-to-host sync per layer. Capacity overflow is a binomial tail: at $\mu = 256$, factor 1.25 is four sigma; Zipf(1) sends 80 percent of tokens to the top expert, overflowing its 7.8 percent capacity.
- The router's top-<span></span>$k$ is discrete, so gradients reach only selected experts' gate weights; a grouped product avoids the per-expert loop's host copy, and dropless padding costs $(M\_{\max}/\mu - 1)$ extra rows.
- The alpha-beta ratio adds $2\alpha\eta F/(9 n k d f)$, $35.3/n$ for Qwen3-30B-A3B: compute-bound above about a hundred tokens per rank on NVLink, wire-bound on a 15 GB/s card. On the composed mesh, expert state per rank is $16P\_{\text{expert}}/(e k t)$ and attention state $16P\_{\text{attn}}/(t k)$; the all-to-all's bisection demand is the least tolerant of a slow link.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(derive) Node-limited routing bytes.** For $E = 64$ experts over four nodes with node limit $M = 4$ and top-<span></span>$k$ routing, derive expected inter-node bytes per token per layer and compare with no limit.
1. **(derive) Drop fraction at capacity one.** With Zipf skew 1 and capacity factor 1, derive the dropped copy fraction and check against `d2l.sample_routing`.
1. **(measure) Grouped against padded product.** Measure grouped matrix product against padded batched product across expert count and find the crossover.
1. **(measure) The hidden host synchronization.** Time a dropless layer with and without the counts `.tolist()` on a trace; report the stall and its share of layer time.
1. **(check) Upcycling must renormalize.** Show upcycling a dense FFN with raw-probability gates is not function-preserving, while renormalized gates over selected experts are.
1. **(derive) Deduplication and latent width.** For $E = 128$, $e = 8$, $k = 8$, compute $R$ and deduplicated wire bytes per token per layer; repeat with $d\_l = d/2$; at what $k$ does deduplication stop saving bytes?
1. **(derive) Exact tail against the bound.** For $n = 4{,}096$, $k = 8$, $E = 128$, factor 1.25, compute the exact binomial overflow probability per expert and compare with $\exp(-\mu\delta^2/3)$.
1. **(derive) The latency table.** From $\rho\_{\text{EP,lat}}$, reproduce the four-row table for NVSwitch and the 15 GB/s card; find where the latency term is 10 percent of bandwidth cost.
1. **(check) Router drift without a reduction.** Remove the router's all-reduce, run ten steps, and show divergence in router parameters and loss; restore it and show agreement across ranks.

## Composed Parallelism and Topology <a id="sec_lm_composing_parallelism" name="sec_lm_composing_parallelism"></a>

Each preceding section gave one axis, one memory formula and one byte count; a real configuration uses several at once — a mesh over data, tensor, pipeline, context and expert axes mapped onto the links of a cluster. Running every feasible configuration to find the fastest is not an option: on sixteen GPUs the world size 16 has 35 ordered factorizations over four axes, most do not fit 40 GB per GPU, and among those that fit some are three times slower. A cost model built from the preceding formulas can rank feasible configurations before any runs; this section asks whether its ranking agrees with measurement, and where it is wrong.

Composition is not a sum of independent choices: axes couple through the product $N = k t p c e$, the state division (context parallelism divides no weights), the batch (a pipeline needs microbatches, a data-parallel replica needs tokens), and the links (all axes share NVLink and network bandwidth). The table summarizes what the chapter established:

| axis | what it divides | dominant traffic | frequency | preferred link | key constraint |
|---|---|---|---|---|---|
| data (FSDP, $k$) | state, $16P/k$ | gradient reduce-scatter and gather | once per block per step | network; tolerates bisection | tokens per GPU above $T\_f^\ast$ |
| tensor ($t$) | weights and per-layer activations, $1/t$ | four all-reduces of $b s d$ per layer | per layer, twice per pass | NVLink, low latency | $t$ divides heads and features |
| pipeline ($p$) | layers, state by $p$ | activation and gradient point-to-point | per microbatch per boundary | latency-tolerant | microbatch count and bubble |
| context ($c$) | sequence, attention work and KV, $1/c$ | KV blocks around a ring or all-to-all | per layer, $c - 1$ hops | ring: any; Ulysses: NVLink | Ulysses needs $c$ dividing heads |
| expert ($e$) | expert weights, $1/e$ | dispatch and combine all-to-all | per layer, twice per pass | NVLink, full bisection | experts divide $e$; skew |

"The preferred link" is the arrangement the rearrangement inequality produces; "frequency" explains why two axes with equal bytes cost differently (a per-layer all-reduce is waited on each layer, a per-step reduction hides in the backward); "what it divides" is why axes are not interchangeable for memory — only data, tensor, pipeline and expert parallelism divide training state, while context parallelism divides KV cache and attention work but leaves every weight and optimizer moment replicated.

### The Coupling Between Axes <a id="par-coupling" name="par-coupling"></a>

Three examples make the arithmetic less arbitrary. State with all five axes: $P$ splits into $P\_{\text{expert}}$ over the expert axis and $P\_{\text{attn}}$ over tensor and data axes; context parallelism replicates both, and pipeline parallelism splits layers across stages. The persistent state per rank is

$$M\_{\text{state}} = \frac{16 P\_{\text{expert}}}{k t p e} + \frac{16 P\_{\text{attn}}}{k t p},$$

the formula of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) with $P$ replaced by axis-relevant parts; a dense model is $P\_{\text{expert}} = 0$, $P\_{\text{attn}} = P$. Batch: with global batch $B$, $k$ replicas, $m$ microbatches and $a$ accumulation steps, tokens per microbatch are $B/(k m a)$, and both the pipeline bubble and the FSDP gather threshold are functions of it. Link: an axis's traffic shares the switch with the others, so the cost model's $\beta$ is calibrated with the other axes active; the first-order ranking survives because the largest volumes are placed on the fastest links first.

### The Mesh and the Five Axes <a id="par-mesh" name="par-mesh"></a>

A configuration is a mesh with named axes: tensor degree $t$, pipeline stages $p$, context degree $c$, expert degree $e$, data-parallel degree $k$, world size $N = k t p c e$. `d2l.ParallelConfig` holds the five degrees and model shape; `d2l.make_mesh` lays the world out row-major with those dimensions. Everything reads parameters from this object: sharded state and gather threshold on $k$, $\rho\_{\text{TP}}$ on $t$, the bubble on $p$, the ring threshold on $c$, dispatch volume on $e$.

The mesh is also a statement about links. An axis's traffic runs over the links its groups span: tensor all-reduces stay inside the NVLink domain, data-parallel rings cross the network, pipeline transfers are small and latency-bound, context rings want bandwidth, expert all-to-alls need full bisection. Placement first-order is the rearrangement inequality: exposed volumes $U\_1 \ge U\_2$ on links $\beta\_1 \ge \beta\_2$ cost $U\_1/\beta\_1 + U\_2/\beta\_2$ sorted against $U\_1/\beta\_2 + U\_2/\beta\_1$ swapped, a difference of

$$(U\_1 - U\_2)\left(\frac{1}{\beta\_2} - \frac{1}{\beta\_1}\right) \ge 0.$$

Adjacent exchanges sort any number of axes, so placement follows volumes and link rates, not axis names. The common released order — tensor innermost, then context, pipeline, data outermost — is what the rule produces when the all-reduce volume dominates and NVLink is fastest; it flips when volumes say so: a long-sequence context ring may belong on the fastest link, and tensor parallelism across a NIC is the misplacement $\rho\_{\text{TP}}$ warns against.

The configuration space is a stars-and-bars count: ordered factorizations of $2^a$ into four factors number $\binom{a + 3}{3}$ — 35 at $a = 4$ (sixteen GPUs), 56 at $a = 5$; a fifth axis replaces 3 by 4 and gives $\binom{a + 4}{4}$ (35 and 70 at $a = 4$). `d2l.enumerate_configs` generates them, then removes those the divisibility and memory checks forbid. In the order data, tensor, pipeline, context, expert, coordinate $(i\_k, i\_t, i\_p, i\_c, i\_e)$ has row-major rank $(((i\_k t + i\_t) p + i\_p) c + i\_c) e + i\_e$; strides are $s\_e = 1$, $s\_c = e$, $s\_p = c e$, $s\_t = p c e$, $s\_k = t p c e$. The order fixes which ranks are neighbours and therefore which link each group spans.

On two nodes of eight GPUs, take $k = 2$, $t = 4$, $p = 2$ (world size 16): rank of $(i\_k, i\_t, i\_p, 0, 0)$ is $(4 i\_k + i\_t) 2 + i\_p$:

| axis | size | stride | group at coordinate $(0,0,0)$ | spans |
|---|---|---|---|---|
| tensor | 4 | 2 | ranks 0, 2, 4, 6 | node 0 only |
| pipeline | 2 | 1 | ranks 0, 1 | node 0 only |
| data | 2 | 8 | ranks 0, 8 | crosses from node 0 to node 1 |

### Feasibility <a id="par-feasible" name="par-feasible"></a>

A configuration is feasible when every GPU fits its share of state and activations, the work divides, and microbatches exist. Each section's cost function returns memory and bytes; `d2l.enumerate_configs` returns feasible configurations, rejected ones, and the reason for each rejection.

| constraint | condition | source |
|---|---|---|
| memory per GPU | state shards plus stage activations, KV block and dispatch buffers fit the card | [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) to [Section 23.6](#sec_lm_expert_parallel) |
| pipeline depth | $p$ divides the layer count, or flexible grouping balances the stages | [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel) |
| tensor degree | $t$ divides the query heads and the feed-forward width, and the key-value heads or their replicas | [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) |
| Ulysses degree | $c$ divides the query heads left after the tensor split | [Section 23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel) |
| expert degree | $e$ divides the expert count | [Section 23.6](#sec_lm_expert_parallel) |
| context degree | $c$ divides the sequence length and leaves $n/c$ above the ring threshold | [Section 23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel) |
| microbatches | at least one per pipeline, and $m \ge p - 1$ for a small bubble | [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel) |

For example, data parallel 2, tensor parallel 4 and pipeline parallel 2 on sixteen GPUs divides Qwen3-8B's 128 GB of training state by $k t p = 16$ to 8 GB per GPU before activations, gathered weights and logits, which fit with room. Putting the same four tensor ranks across two nodes moves tensor all-reduces onto the slow link and is rejected by the time model, not the memory check.

Enumeration on sixteen GPUs for Qwen3-8B (36 layers, 32 query heads, 8 key-value heads, sequence 4,096, global batch 2,097,152) is a short list of rejections. Of 35 ordered factorizations of 16 into $(k, t, p, c)$ with $e = 1$: pipeline depth 8 or 16 is rejected because neither divides 36 layers (flexible grouping would allow it with uneven stages), leaving $p \in \\{1, 2, 4\\}$; tensor degree 16 requires replicated key-value heads ($H\_{kv} = 8$); Ulysses context degree must divide the query heads left after the tensor split, $H/t$ ($t = 4$ leaves 8 and allows $c \le 8$; $t = 8$ leaves 4 and allows $c \le 4$), while ring context parallelism only needs $c$ to divide the sequence, which 4,096 does for all $c \le 16$. Because context parallelism replicates weights, state per rank is $16P/(k t p)$: $(2, 4, 2, 1)$ gives 8.2 GB, while $(1, 2, 2, 4)$ has the same $k t p = 4$ as $(1, 2, 4, 1)$ but spends the factor on context degree — 32.8 GB state plus activations does not fit 40 GB and is rejected. In all, pipeline divisibility removes four factorizations ($p = 8, 16$), the Ulysses head condition rejects some, and memory removes the ten with $k t p < 8$ ($c \ge 4$).

| layout $(k, t, p, c)$ | $k t p$ | state per rank (GB) | divisibility note | memory verdict |
|---|---|---|---|---|
| (2, 4, 2, 1) | 16 | 8.2 | all divide | fits |
| (4, 2, 2, 1) | 16 | 8.2 | all divide | fits |
| (1, 8, 2, 1) | 16 | 8.2 | $t = 8$ divides $H$ and $H\_{kv}$ | fits, TP across nodes |
| (1, 2, 2, 4) | 4 | 32.8 | $c = 4$ divides $H/t = 16$ | state alone leaves 7 GB |
| (2, 1, 4, 2) | 8 | 16.4 | $p = 4$ divides 36; $c = 2$ ring | fits with checkpointing |
| (16, 1, 1, 1) | 16 | 8.2 | $k = 16$ FSDP across two nodes | fits, gather threshold |

The last row is data-parallel-only: all state sharded, nothing else, so the FSDP gather threshold decides whether tokens per GPU hide the all-gather. The $(1, 8, 2, 1)$ row passes every feasibility check and is still the slow control: its tensor group spans the node boundary at stride 2, so its per-layer all-reduces run on the 15 GB/s card at $\rho\_{\text{TP}} = 5.3$, and the time model rejects it where feasibility cannot. That is the first lesson: feasibility is a set of necessary conditions, ranking is a separate computation on the survivors, and a layout that fits can still be the slowest.

### Placement and the MFU Waterfall <a id="par-mfu" name="par-mfu"></a>

The step-time model composes the five axes' formulas through one identity. Let $\Phi$ be the nominal FLOPs of one step (six per parameter per token of the global batch), $\rho\_r$ the recomputation inflation ($\rho\_r = 4/3$ under full activation recomputation), $\eta$ the mean GEMM efficiency, $b$ the pipeline bubble fraction, $N$ the GPU count and $F$ peak FLOP/s per GPU. Compute time is $\rho\_r \Phi / (N F \eta (1 - b))$; adding total exposed communication $T\_{\text{exp}}$ gives

$$T\_{\text{step}} = \frac{\rho\_r \Phi}{N F \eta (1 - b)} + T\_{\text{exp}},
\qquad
\text{MFU} = \frac{\eta (1 - b) / \rho\_r}{1 + T\_{\text{exp}} / T\_{\text{compute}}}.$$

The second form is the waterfall: MFU is the product of achieved GEMM efficiency $\eta$, the non-bubble fraction $1 - b$, the recomputation factor $1/\rho\_r$, and the communication factor $1/(1 + T\_{\text{exp}}/T\_{\text{compute}})$. A gap between predicted and measured MFU is attributed to a named bar.

Conventions must be printed beside every MFU number: whether causal attention FLOPs count, whether recomputation is in $\Phi$, whether embedding and head are in the parameter count. TorchTitan's convention differs, so the notebook prints both in `lm-mfu-table` and never compares across conventions. Two mistakes: tuning the cost model's parameters on the layouts it is judged on (hence calibration on one node, pre-registered before two-node runs); and assuming the best layout at one scale is best at another, since tokens per GPU move the gather threshold and critical batch.

The exposed time is a sum over axes:

$$T\_{\text{exp}} = T\_{\text{compute}}\left(\rho\_{\text{DP}} + \rho\_{\text{TP}} + \rho\_{\text{CP}} + \rho\_{\text{EP}}\right) + T\_{\text{PP,lat}},$$

where $\rho\_{\text{DP}}$ is the exposed part of FSDP gathers and the gradient reduce-scatter, $\rho\_{\text{TP}}$ the ratio of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) reduced by overlap, $\rho\_{\text{CP}}$ the ring's exposed hop per layer, $\rho\_{\text{EP}}$ the dispatch ratio, and the pipeline bubble is in $(1 - b)$ with per-message latency in $T\_{\text{PP,lat}}$. The decomposition is a checklist, not an exact identity: intervals can coincide or overlap, links share bandwidth, and a collective can be exposed for one rank and hidden for another. The notebook measures each axis's term by reducing that degree to one and differencing step times.

Strong scaling (fixed batch) grows $N$ by growing $k$, $t$ or $c$: $k$ lowers tokens per GPU until the FSDP gather threshold turns on $\rho\_{\text{DP}}$; $t$ raises $\rho\_{\text{TP}}$ linearly in $t - 1$ until the group spills across the node; $c$ shrinks $n/c$ until the ring latency floor turns on and adds the parameter-gradient reduction. Each axis has a knee, and the best layout moves to another axis past the first knee. Weak scaling (fixed tokens per GPU) keeps ratios constant and grows the batch with $N$, bounded by the critical batch of [Section 9.8](01_optimization-03-batch-size.md#sec_batch_size). The model reports both regimes.

### A 16-GPU Ranking by Hand <a id="par-worked" name="par-worked"></a>

Four Qwen3-8B layouts on sixteen GPUs in two nodes of eight: global batch 2,097,152 tokens, $m = 8$ microbatches, $a = 2$ accumulation steps, $\eta F = 200$ TFLOP/s, with the NVSwitch and 15 GB/s link rows. The compute term is identical at fixed $N$ and batch, so ranking is by overhead: $(4/3)/(1 - b) \times (1 + \rho\_{\text{TP}} + \rho\_{\text{DP}})$ with $b = (p - 1)/(m + p - 1)$.

| layout $(k, t, p, c)$ | state per rank (GB) | tensor group | $\rho\_{\text{TP}}$ | bubble $b$ | $\rho\_{\text{DP}}$ | relative step time |
|---|---|---|---|---|---|---|
| A: (2, 4, 2, 1) | 8.2 | intra-node | 0.11 | 0.111 | 0.03 | 1.71 |
| B: (4, 2, 2, 1) | 8.2 | intra-node | 0.04 | 0.111 | 0.04 | 1.62 |
| C: (1, 8, 2, 1) | 8.2 | across nodes | 5.3 | 0.111 | 0.00 | 9.45 |
| D: (2, 2, 2, 2) | 16.4 | intra-node | 0.04 | 0.111 | 0.02 | 1.59 |

The context ratio is omitted from D because its ring hops (2,048 tokens per rank, inside the node) are above threshold and hidden. C passes every feasibility check and is five times slower: its tensor group of eight spans both nodes at stride 2, so per-layer all-reduces run at $\rho\_{\text{TP}} = 5.3$. A and B spend the same $k t p = 16$: B moves a factor from tensor to data parallelism, halving tensor degree and lowering $\rho\_{\text{TP}}$ from 0.11 to 0.04, while the larger data-parallel group raises the exposed gradient reduction only slightly. D wins by 0.03, within calibration noise — not because context parallelism divides state (its state is twice A's and B's) but because it achieves $t = 2$ with the factor spent on context sharding that keeps its ring inside the node; the notebook's pre-registered calibration decides whether D and B reproduce, and D needs activation checkpointing where B does not. A third link class (say a 5 GB/s remote rack) sorts the three axes' volumes over three rates by the same adjacent-exchange argument.

### Tools and a Recipe <a id="par-tools" name="par-tools"></a>

A library configuration is this mesh written as a recipe ([Section 39.6](08_appendix-tools-for-deep-learning.md#sec_training_systems), `tab_training_tools`). TorchTitan's recipe names degrees, model shape, batch, wrapping policy and pipeline schedule; the notebook pins a commit and prints its `ModelShape` (Qwen3-8B if supported, else the verified Llama-3-8B shape, whose gated tokenizer is an authoring risk), and replaces a failing recipe with a short script using the same degrees. The fields fall into four groups: model shape, degrees as mesh axes, batch in tokens and accumulation steps, and schedule with wrapping policy. The recipe also records MFU conventions (head/embedding counted, attention FLOPs, recomputation). Megatron-LM arguments, DeepSpeed configuration and `d2l.ParallelConfig` express the same five degrees under other names:

| concept | `d2l.ParallelConfig` | TorchTitan recipe | Megatron-LM argument | DeepSpeed config |
|---|---|---|---|---|
| FSDP shard degree | $k$ | `data_parallel_shard_degree` | distributed optimizer and sharding flags | `zero_optimization.stage` 3 |
| tensor degree | $t$ | `tensor_parallel_degree` | `--tensor-model-parallel-size` | tensor parallel size |
| pipeline depth | $p$ | `pipeline_parallel_degree` | `--pipeline-model-parallel-size` | pipeline configuration |
| context degree | $c$ | `context_parallel_degree` | `--context-parallel-size` | sequence parallel configuration |
| expert degree | $e$ | `expert_parallel_degree` | `--expert-model-parallel-size` | MoE expert parallel configuration |
| microbatch tokens | $b\_m$ | `microbatch_size` | `--micro-batch-size` | train micro batch size |
| pipeline schedule | `policy` | `pipeline_schedule` | `--pipeline-schedule` | schedule name |

Reading a recipe back: multiply the degrees and check the product equals the world size; check divisibility against the model shape; derive microbatch tokens $B/(k m a)$ and tokens per GPU; evaluate axis costs on the request's link rows. Batch arithmetic most often disagrees: a recipe naming a per-device batch of 16 sequences of 4,096 tokens, $k = 4$, $m = 8$, $a = 2$ implicitly sets $B = 16 \times 4{,}096 \times 4 \times 8 \times 2 = 4{,}194{,}304$ tokens, twice the reference batch. `d2l.validate_config(cfg)` checks:

```python
def validate_config(cfg):
    assert cfg.k * cfg.t * cfg.p * cfg.c * cfg.e == cfg.world_size
    assert cfg.layers % cfg.p == 0 or cfg.flexible_grouping
    assert cfg.heads % cfg.t == 0
    if cfg.context_method == "ulysses":
        assert (cfg.heads // cfg.t) % cfg.c == 0
    assert cfg.experts % cfg.e == 0
    tokens_mb = cfg.global_batch // (cfg.k * cfg.m * cfg.accum)
    assert tokens_mb >= 1 and cfg.m >= cfg.p - 1
    return cfg.cost_model.memory_per_gpu(cfg) <= cfg.card_bytes
```

It is a necessary-condition checker: the returned boolean is the enumeration's feasibility verdict, and the asserts name the failing constraint.

### Hierarchical Collectives on Multi-Node Topologies <a id="par-hierarchy" name="par-hierarchy"></a>

On a multi-node cluster an all-reduce spanning nodes uses two rates at once. A hierarchical all-reduce replaces one flat ring over $N = n g$ ranks ($n$ nodes of $g$ GPUs) by a reduce-scatter within each node, an all-reduce of the $g$ shards across nodes, and an all-gather within each node. For $M$ bytes, the intra-node reduce-scatter and all-gather each move $(g - 1)M/g$ per rank on NVLink and the inter-node all-reduce moves $2(n - 1)M/(n g)$ across the network, totaling

$$B\_{\text{hier}} = 2\frac{g - 1}{g} M + \frac{2(n - 1)}{n g} M,$$

which for $g = 8$, $n = 2$ is $1.75 M + 0.125 M = 1.875 M$, equal to the flat ring's $2(N - 1)M/N$. Totals are equal; distributions are not. In a flat ring ordered node by node, boundary-adjacent ranks carry $1.875 M$ each over the slow link and become stragglers; the hierarchical form gives every rank the same inter-node share $M/g = 0.125 M$ spread over all $g$ NICs. The cost model charges inter-node at the NIC rate and intra-node at NVLink — the alpha-beta composition the step-time model's $T\_{\text{exp}}$ refers to.

### How the Choice Shifts with Model, Sequence and Cluster <a id="par-regimes" name="par-regimes"></a>

| regime | binding constraint | axis to grow first | check on the choice |
|---|---|---|---|
| dense model, short sequence, memory-bound | state per rank | data (FSDP) and tensor | tokens per GPU above $T\_f^\ast$; tensor group inside the node |
| dense model, long sequence | KV and attention work | context (ring across nodes, Ulysses inside) | $n/c$ above the ring threshold; parameter-gradient all-reduce over $c$ |
| mixture of experts, large total state | expert shards plus attention state | expert (inside the node), then FSDP or data | dispatch ratio on the link row; skew and capacity; node-limited routing across nodes |
| large cluster, weak scaling | critical batch and communication ratio | the axis whose knee is farthest away | critical batch of [Section 9.8](01_optimization-03-batch-size.md#sec_batch_size); critical token count of the gather and ring; MFU waterfall |

Two shifts cut across the table. A small global batch (fine-tuning, late decay) limits pipeline microbatches and raises the bubble, shortens the ring's local block and exposes hops, and raises the tensor latency floor; such jobs prefer the batch-scaling axes (data parallelism's once-per-step reduction) and avoid per-layer axes. A slow interconnect pushes every per-layer axis inside the node, accepts the pipeline bubble across nodes, and uses hierarchical data-parallel reduction across the boundary.

### Calibrating the Terms and Reading the Ranking's Ties <a id="par-calibration" name="par-calibration"></a>

The cost model's inputs are measured with protocols: $\eta$ per shape from compute-only microbenchmarks of the model's matrix sizes; $\beta$ and $\alpha$ from alpha-beta fits per message size ([Chapter 22](06_hardware.md#chap_lm_hardware)); the overlap fraction by running a collective inside a compute loop and comparing with the sequential sum; pipeline costs $F\_r$, $B\_{i,r}$, $W\_r$ calibrated per stage; the bubble read from the simulator. Each input carries its measured spread in the calibration artifact. The prediction is an interval obtained by Monte Carlo propagation; a layout's interval marks overlapping layouts as ties. The hand table's D and B differ by 0.03 in relative time, about two percent, smaller than the calibration's spread on the data-parallel overlap term, so it is reported as a tie broken by the measured run.

| axis | state contribution | bytes per rank per step | ratio or threshold | crossover |
|---|---|---|---|---|
| data (FSDP) | $16P/k$ | $\frac{k-1}{k}(b\_p P(1 + r) + b\_r P)$ | gather hidden above $T\_f^\ast$ | tokens per GPU $T\_f^\ast$ |
| tensor | $1/t$ of weights, activations | $8\frac{t-1}{t} b s d e$ per layer | $\rho\_{\text{TP}} = \frac{4}{3}(t-1)\frac{d e \eta F}{P\_L \beta}$ | $t$ from the link row |
| pipeline | $1/p$ of layers | $2 m b s d e$ per interior stage | bubble $(p-1)/(m+p-1)$ | microbatches $m$ and $F/\alpha$ |
| context | weights replicated; KV $/c$ | $2\frac{c-1}{c} n d\_{kv} e$ per layer (ring) | $n/c \ge \kappa \eta F e d\_{kv}/(2\beta d\_q)$ | local block $n/c$ |
| expert | $1/e$ of expert state | $4 n k d e\_b (e-1)/e$ per layer | $\rho\_{\text{EP}} = \frac{2 e\_b}{9}\frac{e-1}{e}\frac{\eta F}{f \beta}$ | dispersion and link row |

Substituting the five degrees and the link row into this reference reproduces the notebook's ranking without running a kernel.

### What the Notebook Measures <a id="par-notebook" name="par-notebook"></a>

The notebook asks whether the cost model's ranking of Qwen3-8B's layouts on two nodes agrees with measurement and whether measured MFU decomposes into the predicted factors. It calibrates on one node and pre-registers before any two-node run: GEMM-efficiency table per shape (`lm-matmul-eff`), overlap parameter from the [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) sweep, stage times from `lm-pp-calibration`; no parameter is tuned on the layouts it judges. T0 runs `d2l.enumerate_configs` for sixteen GPUs at the global batch $512 \times 4{,}096$ and ranks layouts with `d2l.ParallelCostModel.rank` on the NVSwitch and PCIe-pair rows, selecting the top three, one predicted-slow layout, and one cross-node tensor control. The two-node bundle runs them with TorchTitan in eight-minute windows, recording step time, MFU in both conventions, `exposed_comm` and timelines; the waterfall must match MFU within 5%. An optional four-node pass adds one $e = 16$ run of the 1.7B mixture; T1 runs mesh and cost-model cells on CPU. Claims: measured order of the top three matches prediction, the predicted-slow layout is slower by the predicted factor, step times fall within 15%, and the cross-node tensor layout is slower by the link ratio. The calibration commit is tagged before the allocation and the 35-factorization ranking is written before any timing exists.

### Summary <a id="summary-7" name="summary-7"></a>

- A configuration is a mesh over data, tensor, pipeline, context and expert axes with world size $N = k t p c e$; a library recipe is that mesh written as a file.
- Placement by exposed volume follows the rearrangement inequality: the larger volume goes on the faster link, so the usual order (tensor innermost, then context, pipeline, data outermost) is an outcome and flips when volumes say so. Ordered factorizations of $2^a$ into four factors number $\binom{a + 3}{3}$: 35 for sixteen GPUs, 56 for thirty-two.
- Feasibility checks memory per GPU from the five cost functions, divisibility (layers by $p$, heads by $t$ and Ulysses's $c$, experts by $e$, sequence by $c$) and microbatch count; the comparison fixes the global batch at $512 \times 4{,}096$ tokens.
- The step-time model is $T\_{\text{step}} = \rho\_r \Phi / (N F \eta (1 - b)) + T\_{\text{exp}}$, with MFU the product of GEMM, pipeline, recomputation and communication factors; conventions are printed with every number. Axes couple through mesh strides, state $16P\_{\text{expert}}/(k t p e) + 16P\_{\text{attn}}/(k t p)$, microbatch tokens $B/(k m a)$, and shared bandwidth.
- On sixteen GPUs the 35 factorizations reduce by pipeline, Ulysses-head and memory checks to a small table; the hand ranking $(2,2,2,2)$, $(4,2,2,1)$, $(2,4,2,1)$ and the cross-node control $(1,8,2,1)$ shows the double-ring layout winning within calibration noise and the cross-node tensor layout losing by the link ratio.
- The exposed time sums four per-axis ratios plus pipeline latency; the hierarchical all-reduce moves the same bytes as the flat ring, $2(g-1)M/g + 2(n-1)M/(ng) = 2(N-1)M/N$, but spreads the inter-node share over $g$ links so boundary ranks are not stragglers.
- The notebook pre-registers a one-node calibration, predicts the layout order before two-node runs, and checks the MFU waterfall within 5% and step times within 15%; `d2l.validate_config` asserts the necessary conditions by name.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **(derive) Memory of a composed layout.** Derive memory per GPU for DP 2, TP 4, PP 2 of Qwen3-8B term by term from Sections 23.2–23.4.
1. **(derive) Largest useful GPU count.** At a fixed global batch of two million tokens, derive the largest GPU count keeping the FSDP gather overlapped for three choices of $(t, p, c)$ using the threshold of 6.2.
1. **(measure) Strong scaling.** Measure step time from eight to sixteen GPUs at fixed global batch; mark where the best layout's MFU falls and which axis accounts for it.
1. **(measure) Hierarchical against flat sharding.** Measure bytes per rank per step for hierarchical and flat sharding across two nodes; compare with the collective formulas.
1. **(check) A fifth axis in the count.** Derive ordered factorizations of $2^a$ into five factors and check with `enumerate_configs`.
1. **(derive) Strides and node blocks.** For $(k,t,p,c,e) = (2,2,2,2,1)$ on two nodes of eight in the book's order, compute strides, spans and which groups cross nodes; repeat with tensor and context swapped.
1. **(derive) The hierarchical all-reduce.** Derive $B\_{\text{hier}}$ for $n = 2$, $g = 8$; compute per-rank inter-node share for node-ordered and interleaved flat rings; which suits a rail-optimized cluster?
1. **(derive) Batch arithmetic.** Device batch 16 sequences of 4,096 tokens, $k = 4$, $m = 8$, $a = 2$: compute global batch, microbatch tokens and tokens per GPU; which degree restores the reference batch?
1. **(measure) The waterfall's sum.** Difference step times across two $t$ and two $c$ to estimate each axis's exposed ratio; sum and compare with measured total exposure; attribute the residual.
1. **(open) The knee under strong scaling.** At two million tokens, predict with the cost model where the best layout's MFU begins to fall, run configurations on either side, and report whether the knee moves with the link row.
