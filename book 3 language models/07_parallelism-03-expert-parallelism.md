# Parallelism Beyond One Node — Part 3 of 4

Part 3 of 4 of [Parallelism Beyond One Node](07_parallelism.md).

## Expert Parallelism <a id="sec_lm_expert_parallel" name="sec_lm_expert_parallel"></a>

The axes so far split a dense model: data parallelism repeats it, tensor
parallelism cuts its matrices, pipeline parallelism cuts its layers, and context
parallelism cuts the sequence. A mixture-of-experts model adds an axis of its
own. A sparse feed-forward layer holds $E$ experts and sends each token to the
top $k$ of them, so the weights of the layer are split by expert and each token
needs only the experts it chose. When those experts live on different devices,
the routes between them become an all-to-all, and the time of a layer is set by
the busiest rank's traffic rather than by the average.

The reader built the mixture layer of [Section 11.7](17_chapter_transformers-02-scaling-laws.md#sec_moe)
with its capacity-buffer dispatch and saw routing collapse and its remedies.
Qwen3-30B-A3B is a released mixture with 128 experts, eight of them chosen per
token, placed over eight GPUs at sixteen per device. Each token's top-eight
choice names on average several devices, so every layer sends most of its tokens
to another GPU and brings the results back. The section answers three questions:
how many bytes a layer moves, which rank sets the layer's time when the trained
router is skewed, and what changes when the experts live on different nodes.

The shape of Qwen3-30B-A3B makes the arithmetic concrete. Its feed-forward layers hold $E = 128$ experts of hidden width $d = 2{,}048$ and expert width $f = 768$, with a SwiGLU expert's three matrices ($W\_g$, $W\_1$, $W\_2$) holding $3 d f = 4.72$ million parameters each; 128 experts make 604 million parameters per layer, and 48 layers about 29 billion, which is where the 30B of the name comes from. A token activates 8 of the 128 experts, $k/E = 6.25$ percent, so each layer's active expert parameters are $8 \times 4.72 = 37.7$ million and a token's whole path uses roughly three billion active parameters against thirty total -- the sparsity that makes the model cheap to serve and expensive to hold. The training state of 30.5 billion parameters at 16 bytes is 488 GB; over 8 expert ranks it is 61 GB per rank, more than a 40 GB card holds, so the expert shard's state must also be sharded by FSDP or spread over more ranks. That is why the eight-GPU runs of this section are a smaller mixture in training and Qwen3-30B-A3B only in the router profiling, and why the composed-layout section at the end of the chapter puts expert parallelism on the same mesh as data and tensor parallelism.

### Dispatch and Combine <a id="ep-dispatch" name="ep-dispatch"></a>

Put $e$ ranks on the expert axis, with $E/e$ experts on each. Every rank still
holds the attention, the router and the norms, and processes its own local tokens;
what is split is the set of expert matrices. For a layer's feed-forward block the
forward pass is two all-to-alls around the local expert computation:

1. **Dispatch.** Each rank computes the router's top-$k$ expert ids and gate
   weights for its $n$ local tokens. For every (token, expert) pair whose expert
   is on another rank it packs one copy of the token's hidden vector, of width
   $d$ and $e\_b$ bytes per element, and sends it to that rank. Pairs whose expert
   is local stay where they are.
1. **Expert compute.** Each rank multiplies the copies it received, together
   with its local ones, by the experts it owns: $k$ choices per token, one copy
   per choice.
1. **Combine.** Each rank sends every expert's output back to the rank that owns
   the token, where the $k$ outputs are weighted by the gate probabilities and
   summed into the token's feed-forward output.

The backward pass is the adjoint of the same picture: the gradient with respect
to each expert output is dispatched to its expert, the expert's gradients are
computed locally, and the gradient with respect to each token is combined back.
A token's copy and its gradient each cross the wire once in each direction, so
the dispatch and combine traffic doubles in the backward pass.

Grouping the copies is a deterministic permutation of the token copies, and the
book keeps it as a pure function of the routing that can be tested on a CPU with
no communication at all. `d2l.dispatch_plan(topk_ids, num_ranks,
experts_per_rank)` takes the chosen expert ids, assigns each copy a destination
rank, sorts the copies by destination, and returns the permutation, the count
that each rank must receive and the inverse permutation that restores token
order when the outputs return:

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

Across ranks the dispatch announces `counts` with a tiny all-to-all and passes
the sorted copies with `all_to_all_single` using those split sizes; the inverse
permutation puts the returned outputs back under their tokens. The counts
exchange and the sort are part of the layer's cost even though they carry almost
no bytes, and a benchmark that counts only the second all-to-all misses them.

Under uniform routing a fraction $(e - 1)/e$ of the $n k$ copies leaves each
rank. Each copy is $d e\_b$ bytes, and the forward pass sends it to its expert
once and brings one output back, which the backward pass repeats. The wire bytes
per rank per layer per step are therefore

$$B\_{\text{EP}} = 4 n k d e\_b \frac{e - 1}{e}.$$

For $d = 1{,}024$, $k = 2$, $e = 8$ and bf16's $e\_b = 2$, this is
$4 \cdot 2 \cdot 1{,}024 \cdot 2 \cdot 7/8 = 14{,}336$ bytes per token per layer.
Expert compute for SwiGLU experts of width $f$ is $18 k d f$ FLOPs per token
over forward and backward, three matrix products forward and their adjoints, so
the communication-to-compute ratio at an achieved rate $\eta F$ and link rate
$\beta$ is

$$\rho\_{\text{EP}} = \frac{B\_{\text{EP}} / \beta}{18 n k d f / (\eta F)}
= \frac{2 e\_b}{9} \frac{e - 1}{e} \frac{\eta F}{f \beta}.$$

The width $d$ and the top-$k$ cancel. What remains is the chip's ridge
$\eta F / \beta$ over the expert width: fine-grained experts, with small $f$,
raise the ratio and make wider expert parallelism more exposed to the link, which
is the pressure behind placing experts on the fast links of a node and behind
latent-width dispatch in later architectures. The same formula with
Qwen3-30B-A3B's $f = 768$ and $d = 2{,}048$ sits beside the link ratio of
[Section 22.6](06_hardware.md#sec_lm_networks).

For Qwen3-30B-A3B, with $d = 2{,}048$, $k = 8$, $e = 8$ and bf16, the wire bytes are $4 \cdot 2{,}048 \cdot 8 \cdot 2 \cdot 7/8 = 114{,}688$ bytes
per token per layer over forward and backward, about 112 KiB. The copy is the
hidden vector after the norm, of width $d$; the gate probability multiplies
the expert's output at combine, and top-$k$ weights may be renormalized to sum
to one. Copies that share a destination rank are the same vector, so a
deduplicating prototype sends one copy per destination rather than one per
expert, which cuts the bytes at the price of a permutation of the larger
receive buffer; the formula above is the no-deduplication case, which is what
the reference sends and what the counter measures.

The all-to-all behind the plan is a `dist.all_to_all_single` with explicit split sizes: rank $r$ sends `counts[s]` copies to destination $s$, so the input split array is `counts` and the output split array is the counts that every rank sent to $r$, which the small counts all-to-all has gathered. The receive buffer length is the sum of the incoming counts, a data-dependent number; the plan's sort places the copies in destination order so that the buffer is contiguous, and the inverse permutation scatters the returned rows back to their original (token, slot) positions. Three details make the permutation correct. The sort is stable, so that two copies of the same token to the same destination keep their top-$k$ slot order. The gate weight is carried in a parallel vector across the permutation, so that the combine multiplies each returned row by its gate before summing. And the split arrays of the two sides must agree: `all_to_all_single` pairs each rank's split for destination $s$ with rank $s$'s split from source $r$, so a rank that builds its send buffer from a different sort order than its receiver expects produces a wrong permutation that still transfers the right number of bytes -- the class of bug that the plan's inverse-permutation check catches on the CPU oracle before any collective is involved.

The deduplicating variant changes the byte formula. A token's $k$ chosen experts may share a destination rank: with $E$ experts spread evenly over $e$ ranks and a choice of $k$ distinct experts, the expected number of distinct ranks a token visits is

$$R = e\left(1 - \frac{\binom{E - E/e}{k}}{\binom{E}{k}}\right),$$

the same complement-of-a-hypergeometric expression as the node count of the skew subsection, with nodes replaced by ranks. For Qwen3-30B-A3B's $E = 128$, $e = 8$ and $k = 8$, the product is about $0.333$, so $R = 8 \times 0.667 = 5.34$ ranks, of which one is the home rank about $0.667$ of the time, leaving 4.67 remote destinations against the 7 remote copies of the no-deduplication plan. Sending one copy per remote destination reduces the wire bytes by the factor $4.67/7 = 0.667$, from 112 KiB to about 74.7 KiB per token per layer. The price is that the destination rank's experts now receive a shared copy along with a mask saying which of its experts each token chose, and the expert loop must pick the right rows from the larger receive buffer -- the permutation of the larger buffer the body named. On an NVLink node the saving is real but modest; across nodes the same deduplication is what makes the node count of the skew subsection smaller than $k$.

Latent-width dispatch attacks the bytes from the other side. The copy that crosses the wire is the hidden vector of width $d$, and a compressed latent of width $d\_l \lt d$ -- produced by a small down-projection before dispatch and restored by an up-projection after combine, or shared with the attention's own low-rank path -- multiplies every copy's size by $d\_l/d$. The expert matrices then take the latent as input, $W\_g, W\_1 \in \mathbb{R}^{d\_l \times f}$ and $W\_2 \in \mathbb{R}^{f \times d\_l}$, so the per-expert parameters fall with $d\_l$ as well. The communication-to-compute ratio is unchanged because both sides scale with the width, while the absolute bytes and the model's width are not: the compression buys wire time and memory at the price of the hidden state's capacity, and the choice of $d\_l$ is a trade the routing statistics cannot make. The two levers, deduplication and latent width, multiply: a deduplicated latent dispatch moves $0.667 \times d\_l/d$ of the reference's bytes.

### The Backward of Dispatch and Combine <a id="ep-backward" name="ep-backward"></a>

The backward pass is the forward pass with every arrow reversed, and writing it down catches a class of bugs the byte counts do not. In the combine's backward, the upstream gradient of the combined output is scattered by the inverse permutation to each expert's returned row and multiplied by the gate probability $g\_{t,i}$ to form the gradient with respect to the expert's output; the gradient with respect to the gate is the dot product $\langle dY\_t, o\_{t,i}\rangle$ for each selected expert. The gradient with respect to the expert output is then dispatched to the expert's rank by the same all-to-all as the forward dispatch, with the same split counts because the routing is unchanged; the expert's own backward differentiates its matrices from the token inputs carried forward; and the resulting gradient with respect to the token's hidden state is combined back to the token's rank by the adjoint of the dispatch, which is another all-to-all with the transpose of the same permutation. The gate weights' gradient is summed over the top-$k$ slots and flows into the softmax and the router matrix locally on the token's rank.

Two details are easy to get wrong. First, the inverse permutation and the transpose permutation differ when the same token has several copies: the forward dispatch's permutation sorts copy rows by destination, the combine's inverse restores token order, and the backward's two permutations are their transposes; a library that reuses the forward `order` array in the backward without transposing it moves gradients between the wrong rows of the same destination and passes every shape check. Second, the gate must be applied on the correct side of the permutation: the gradient of the expert's output carries the gate, the gradient of the gate is computed against the unweighted expert output, and the weight is not applied twice -- a duplicated gate multiplies the token's gradient by $g^2$ and is invisible in the loss. The float64 oracle compares the gate's gradient, the router's gradient and each expert matrix's gradient separately; a bug in the gate appears in the first two while the matrix gradients look nearly right, which is why the per-tensor comparison is worth the extra test code.

The backward's all-to-alls are the adjoints of the forward's, so a layer issues four all-to-alls in a step: the forward dispatch and combine, the backward dispatch of the expert-output gradient and the backward combine of the hidden-state gradient. In an implementation that reuses the forward buffers, the backward reuses the forward's send indices and split counts saved from the forward, saving the counts all-to-all in the backward; the memory for the saved permutation and counts is small, one integer per copy, and the saving is one collective latency per layer. A recompute-style implementation that discards them recomputes the routing from the saved router logits, which is cheap for a mixture whose router is a single matrix but adds a comparison against the forward's routing to catch any nondeterminism in the top-$k$ tie-breaking.

### Routing, Gating and Grouped Kernels <a id="ep-routing" name="ep-routing"></a>

The router is a small matrix of shape $d \times E$ applied to each local token, producing $E$ logits; a softmax over the logits gives the gate probabilities, and the top-$k$ selection keeps the $k$ largest with their probabilities. Three properties of the selection shape the parallel implementation. The selection is discrete and not differentiable, so the gradient of the router weights flows only through the gate probabilities of the experts that were selected, scaled by the upstream output; a non-zero gradient for an unselected expert exists only if a load-balancing term puts it there. The tie-breaking order is fixed by the `topk` kernel and must be the same in the reference and the parallel run, because two experts with identical logits are otherwise chosen differently by different implementations and the loss diverges on ties. And the top-$k$ probabilities are often renormalized to sum to one over the selected experts before they multiply the expert outputs, a change of the function that the upcycling exercise covers and that a capacity-dropped token must handle: if all its selected experts overflow their buffers, the token's feed-forward contribution is zero, and with renormalized gates the remaining experts' weights do not change, while an unnormalized gate would silently shrink the token's residual.

The grouped matrix product is the expert-side kernel. After dispatch, the received copies are sorted by expert; a grouped product applies each expert's three matrices to its contiguous segment of rows in one kernel launch, so the $E/e$ experts of a rank cost one launch rather than $E/e$. The three options for the kernel are a per-expert loop, which is the reference and launches $E/e$ times per matrix per layer; a padded batched product, which pads every expert's segment to the largest count and multiplies a dense batch, doing $E/e$ times the padding rows of arithmetic; and `torch._grouped_mm`, the private grouped kernel, which skips the padding at the price of a kernel whose availability changes with the build. The padded product's arithmetic overhead is the padding fraction, $(M\_{\max}/\mu - 1)$ when every expert is padded to the largest count $M\_{\max}$ against the mean $\mu = n k / E$; a received batch whose busiest expert holds twice the mean pays 100 percent extra matrix FLOPs in exchange for one dense launch. The grouped product has no overhead but needs the offsets array on the device, which is the counts the dispatch already produced; the only penalty is its launch and load balance.

The grouped-kernel choice interacts with the synchronization that dropless execution pays. The offsets are a device tensor produced by the counts all-to-all; a grouped kernel can read them on the device without a host copy, while the per-expert loop needs the count of each segment on the host to slice the tensors, which is the `.tolist()` stall. The `torch._grouped_mm` kernel and the padded product take the offsets as a device tensor and avoid the stall; a Triton grouped kernel written for the chapter's oracle does the same. The production answer to the stall is the GPU-initiated dispatch and combine of DeepEP, where the receiving rank's kernels poll the network and write directly into the expert buffers without the CPU's knowing the counts at all; it requires Hopper or newer hardware and is described here rather than run on the A100 node. The notebook times all three kernels at the expert counts of the mixture and reports both the kernel time and the stall that the host read adds, so that the table's "host synchronization" column is a measured number and not a property of the API alone.

### Capacity Buffers and Dropless Execution <a id="ep-capacity" name="ep-capacity"></a>

The all-to-all needs to know how many copies each rank will receive before it can
allocate receive buffers, and that number depends on the data. Two designs answer
differently. With **static capacity**, every expert's buffer holds a fixed number
of copies, the capacity factor times the expected load, and copies beyond it are
dropped. Nothing is synchronized with the host, so the layer's schedule is fixed
and shapes never change; but the function silently changes whenever a rank
receives more than its capacity, and the drop fraction rises with routing skew.
The capacity-factor exercise of [Section 11.7](17_chapter_transformers-02-scaling-laws.md#sec_moe)
gave the expectation; here the drop is a correctness question, so the notebook
compares the outputs of a capacity-one arm with the dense layer before it
reports any throughput.

**Dropless** execution instead exchanges the per-destination counts, pads each
rank's received batch to the largest count, and runs the experts over the padded
batch with a grouped matrix product that skips the padding. The counts all-to-all
itself is tiny, but reading the counts on the host to size the receive buffer, a
`.tolist()` or `.item()` in the middle of the layer, is one device-to-host
synchronization per layer and appears as a stall on the timeline. Grouped matrix
products hide the padding at the price of a kernel; the book's fallback is the
per-expert loop, and `torch._grouped_mm` is a private name whose availability is
checked at authoring, with a padded batched product as the second option. The
trade is therefore explicit: static capacity removes the synchronization and may
drop tokens; dropless execution keeps every token and pays a host synchronization
unless a GPU-initiated dispatch kernel hides it. DeepEP is the production answer
to that synchronization, but it requires Hopper or newer and is described here
rather than run on an A100.

Static capacity is one number per expert, $C = \lceil \text{factor} \cdot n k / E \rceil$ copies with the factor in the
tens of percent (1.25 in the table). Under uniform routing a rank's load is
binomial with $n k$ choices and probability $1/E$ per copy, mean $n k / E$ and standard
deviation $\sqrt{n k (1 - 1/E)/E}$; the factor places $C$ several standard deviations above the
mean. Copies past $C$ are dropped, so the drop fraction is the upper tail of
that binomial, and a trained router's skew moves the tail. Dropless execution
pads every receive buffer to the largest count and the grouped product skips
the padding; the padding fraction is the padded over the real copy count, and
it is the quantity that rises when one expert carries most of a layer's
tokens.

The numbers for the chapter's mixture make the capacity choice concrete. With $n = 4{,}096$ tokens per rank, $k = 8$ choices and $E = 128$ experts, the expected load of one expert is $n k / E = 256$ copies and the standard deviation is $\sqrt{n k (1/E)(1 - 1/E)} = 15.9$. A capacity factor of 1.25 gives $C = 320$, four standard deviations above the mean; a normal tail at four sigma is $3 \times 10^{-5}$ per expert, so the chance that any of the 128 experts overflows in a layer is about 0.4 percent, and the dropped fraction under uniform routing is negligible. The trained router is not uniform: the skew subsection's Zipf(1) distribution puts $p\_1 = 1/H\_{128} = 0.184$ on the top expert, and with $k = 8$ independent draws the chance that one token chooses that expert is $1 - (1 - p\_1)^8 = 0.80$: about 80 percent of the tokens choose the single top expert, whose capacity at factor 1.25 is 7.8 percent of the tokens, so roughly 90 percent of the copies to that expert are dropped and the function changes materially. That contrast is why the skew sweep and the capacity cell run together, and why production mixtures train with an auxiliary load-balancing loss before any capacity factor is chosen.

The tail is bounded without the normal approximation. For $X \sim \mathrm{Binomial}(n k, 1/E)$ and capacity $(1 + \delta)\mu$ with $\mu = n k / E$, Chernoff's bound gives $P(X \ge (1 + \delta)\mu) \le \exp(-\mu \delta^2 / 3)$ for $\delta \le 1$. At $\mu = 256$ and $\delta = 0.25$ the bound is $\exp(-5.3) = 0.005$ per expert -- loose compared with the normal tail but independent of any assumption beyond independent choices -- and a union bound over 128 experts gives 55 percent, the pessimistic price of a factor argued from a bound rather than from a measurement. The exact binomial is the number the notebook computes; the bound is what a capacity can be argued from before data exists; the skew sweep replaces both with the router's measured loads. The padded array of dropless execution has the same tail in its size: the largest count $M\_{\max}$ over experts sets every buffer, and the padding fraction $(M\_{\max}/\mu - 1)$ is the excess arithmetic that the grouped kernel skips and the memory it still reserves.

### Gradients, Replication and Loss Scaling <a id="ep-gradients" name="ep-gradients"></a>

Two kinds of parameter live in an expert-parallel layer, and they reduce over
different groups. The router, the attention weights and the norms are replicated
on every rank of the expert group; rank $r$'s tokens contribute a partial gradient
for each of them, and the complete gradient is the sum over all ranks, one
all-reduce over the expert-parallel group. The experts are not replicated; each
rank owns a shard of them and sees copies of tokens from every rank, so its
expert gradient is already the sum over the tokens routed to that expert. Only
when data parallelism replicates the same expert shard on several replicas does
the expert gradient reduce, and then only over the replica group of that shard,
not over all ranks.

The two groups scale alike only if the loss is normalized by the global token
count. If each rank divides its local loss by its own $n$, a replicated
parameter's gradient sums $e$ differently normalized pieces and is off by the
factor $e$ relative to the single-process gradient, while an expert's gradient
is summed over token copies from every rank and needs the same global
denominator. The loss of the global batch is the sum over all tokens divided by
their total count, and each rank's backward pass starts from its share of that
sum. The float64 oracle runs this wrong-scaling variant on purpose and shows it
failing by exactly the factor $e$, the same way the counter-example of
[Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) isolated the missing
adjoint all-reduce. In a larger mesh the expert shards are themselves sharded by
tensor parallelism, so the expert gradient reduces over the expert group and the
tensor-parallel group in the order their replicas imply; the rule from [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) still
applies: a replicated parameter reduces if and only if each rank's loss depends
on it through a different part of the computation.

With $n$ local tokens on each of $e$ ranks, the correct gradient of a
replicated parameter is $\frac{1}{e n}\sum\_r\sum\_{t \in r} \nabla \ell\_{rt}$. A rank that divides by its local $n$ contributes
$\frac{1}{n}\sum\_{t \in r} \nabla \ell\_{rt}$, and the all-reduce sums these to $\frac{1}{n}\sum\_{r,t}\nabla \ell\_{rt}$, exactly $e$ times the correct
value. An expert's gradient has the same factor: its copies come from all $e$
ranks and each rank's loss was divided by its own $n$. The wrong-scaling cell
therefore fails by the factor $e$ on every parameter, replicated or sharded,
which is what makes it a clean unit test.

The replicated set is not only the router: the attention, the norms and the embeddings are on every rank too, and their gradients all-reduce over the expert group while the experts' do not. The attention's parameter gradient all-reduce for Qwen3-30B-A3B is a useful scale check. The attention of one layer with $d = 2{,}048$, 32 query heads, 4 key-value heads and head dimension 128 holds $d \cdot (32 \cdot 128) + 2 d (4 \cdot 128) + (32 \cdot 128) \cdot d = 18.9$ million parameters; over 48 layers that is 0.91 billion, and the ring all-reduce of their bf16 gradients over $e = 8$ ranks moves $2(e-1)/e \cdot 2 \times 0.91 \times 10^9 = 3.2$ GB per rank per step. That is small against the expert dispatch of the next paragraph (about 15 GB per step with deduplication, 22.5 GB without, at 4,096 tokens per rank) but not negligible: the reduction is once per step while the dispatch is per layer, and the ratio of the two is the ratio of $P\_{\text{attn}}$ to the active expert parameters times the layer count, about one to seven for this model. A data-parallel replica of the expert shard, the mesh of the composed section, changes the expert side: the expert gradient then reduces over the replica group of its shard, one ring all-reduce of the expert's bf16 gradient per replica, while the replicated attention still reduces over the full mesh.

The router's own gradient is the smallest of the three and the most delicate. Its logits are produced by one $d \times E$ matrix, 262 thousand parameters for Qwen3-30B-A3B, and the backward through the top-$k$ gate is the gradient of the softmax weights of the selected experts weighted by the upstream output of each; unselected experts receive no gradient from the token's main path. Its all-reduce is therefore negligible in bytes, but its correctness is not: a router that is updated differently on different ranks breaks the assumption that every rank computes the same top-$k$ for a token, and since each rank routes its own tokens, two ranks' routers can drift apart without any collective failing -- a silent divergence that the float64 oracle catches because it compares the router parameters across ranks after a step. The loss-scaling test and the parameter comparison together check both the shared denominator and the shared router.

### Skew and Node-Limited Routing <a id="ep-skew" name="ep-skew"></a>

An all-to-all is synchronous: every rank waits for the last byte to arrive, so
the layer's cost is set by the busiest destination, not by the mean traffic. With
uniform multinomial routing the rank-load ratio is close to one at realistic
token counts; the spread of a multinomial with $n k$ choices over $e$ ranks falls
like the inverse square root of the load, and sampling noise is not the problem.
The problem is the trained router, whose top choices concentrate on a few
favourites. The skew sweep of the notebook replaces the router with
`d2l.sample_routing(n, E, k, skew)`, a Zipf over experts with skew from $0$ to
$2$, measures the rank-load ratio, and checks that the time of each dispatch
variant grows linearly with it, with the slope calibrated at ratio one.

Across nodes the same problem has a structural fix. Let $E$ experts sit over $N$
nodes, and suppose a token's $k$ chosen experts are distinct. The expected number
of distinct nodes a token must visit is

$$N \left(1 - \frac{\binom{E - E/N}{k}}{\binom{E}{k}}\right).$$

With $E = 256$, $k = 8$ and $N = 8$, this is $5.29$ of the eight nodes, against
seven remote copies if the token were sent once per expert with no
deduplication. Node-limited routing goes further: it groups the experts into
nodes and lets a token choose experts from at most a few groups, as DeepSeek-V3
chooses four of eight groups, so the set of destination nodes is capped rather
than merely deduplicated. Each destination receives one copy per token, and its
local experts read the copy they need. The exercise asks for the inter-node
bytes under a node limit of four groups for $E = 64$ over four nodes; the answer
is a product of the cap and the per-node copy size, and it is why expert
parallelism wants a switch with full bisection budget ([Section 22.6](06_hardware.md#sec_lm_networks)).

The skew sweep's family of distributions is worth specifying because the numbers depend on it. `d2l.sample_routing(n, E, k, skew)` draws expert preferences from a Zipf law $p\_i \propto i^{-\text{skew}}$ normalized over the $E$ experts and draws each token's $k$ distinct experts without replacement from that distribution; at skew 0 the law is uniform, at skew 1 the harmonic distribution over 128 experts puts $p\_1 = 1/H\_{128} = 0.184$ on the first expert and $p\_{128} = p\_1/128 = 0.0014$ on the last, and at skew 2 the first expert is chosen by essentially every token that has eight draws. The top-$k$ without replacement makes the load of expert $i$ a sum of correlated choices, but for the busiest expert the leading term is enough: its expected share of the $n k$ copies is $n[1 - (1 - p\_1)^k]$, which for skew 1 is $0.80 n$ against a uniform share of $n k / E = 0.0625 n$, a factor of 13. The rank-load ratio -- the busiest rank's copy count over the mean -- moves from near one at skew 0 to several at skew 1 and to the ratio of the busiest expert's rank's load at skew 2, and the notebook's linear time-against-ratio fit is the statement that an all-to-all's time is set by its busiest destination even when the mean traffic is small.

Expert placement is the execution-side response to skew. A rank holds $E/e$ experts, and the load of a rank is the sum of its experts' loads; placing the hot experts on different ranks spreads them, while contiguity of expert id puts hot ids on the same shard. The notebook's real-router cell measures the per-layer expert frequencies of Qwen3-30B-A3B on a 64k-token sample and compares the rank-load ratio under the contiguous placement with the ratio under a permutation that deals the experts round-robin across the $e$ ranks; the reduction is the part of the skew that placement can remove without changing the routing, and the remaining spread is the part that needs the auxiliary loss or the capacity. Placement also interacts with the all-to-all's topology: a token's copies go to the ranks of its chosen experts, so a placement that keeps the hot experts on every rank's neighbour set lowers the fraction of copies that cross a slower link, which is the node-limited routing idea at the rank level.

| dispatch variant | host synchronization | dropped tokens | note |
|---|---|---|---|
| per-expert loop | one per layer | none | reference, slow |
| grouped matrix product | one per layer | none | padding skipped by the kernel |
| static capacity, factor 1.25 | none | overflow only | silently changes the function |

The expected-node count is the complement of a hypergeometric draw. Fix one
node; the chance that all $k$ of a token's distinct experts fall among the $E(1 - 1/N)$
experts outside it is $\binom{E - E/N}{k} / \binom{E}{k} = \prod\_{j=0}^{k-1}(E - E/N - j)/(E - j)$, about $0.338$ for $E = 256$, $k = 8$ and $N = 8$, so the expected
number of distinct nodes visited is $8(1 - 0.338) = 5.29$. Deduplicated, each destination node
receives one copy per token and returns one, forward and backward, so the
inter-node bytes per token per layer are $4 d e\_b$ times the number of distinct
nodes, and a node limit of $M$ groups replaces that number by its cap: with
$M = 4$, at most $4 d e\_b M$ bytes per token per layer leave the node. A lower cap saves
bytes and funnels more tokens through the fewer nodes, which concentrates load
on those all-to-alls, the trade the exercise makes quantitative.

The expression tabulates for the configurations the chapter meets.

| $E$ | $N$ | $k$ | $P(\text{one node empty})$ | expected distinct nodes | node cap |
|---|---|---|---|---|---|
| 256 | 8 | 8 | 0.338 | 5.29 | 4 (DeepSeek-V3) |
| 128 | 8 | 8 | 0.333 | 5.34 | none |
| 64 | 4 | 8 | 0.085 | 3.66 | 4 |
| 64 | 4 | 4 | 0.306 | 2.78 | 4 |

Two readings matter. For $E = 256$ over eight nodes, a token touches 5.29 distinct nodes on average with deduplication and seven without; the node limit of four caps the first number at four, at the cost of funneling the tokens whose choices would have touched more nodes into the four allowed nodes and raising those nodes' loads. For $E = 64$ over four nodes a node cap of four equals the node count and does nothing; the formula's 3.66 is the deduplicated count, and only a cap below it changes the traffic. The inter-node bytes per token per layer at $d = 2{,}048$ and bf16 follow the book's convention of $4 d e\_b$ per distinct destination node, $16{,}384$ bytes per node: 86.7 KB at 5.29 nodes for the first row, 65.5 KB under the cap of four, 60.0 KB for 3.66 nodes and 45.5 KB for 2.78. The last row's saving is the clearest trade: the tokens whose choices would have crossed to a node outside their four are not dropped but rerouted inside the allowed set, which is what raises the top-all-to-all loads the skew subsection measures.

### Routing Through the Tensor Axis <a id="ep-tensor" name="ep-tensor"></a>

Tensor parallelism can split each expert's three matrices across the $t$ ranks of a tensor group: $W\_g$ and $W\_1$ are column-parallel over $f$, $W\_2$ is row-parallel, and the token's copy arrives replicated so that every rank in the group multiplies its slice. The dispatch all-to-all then addresses a group of $t$ ranks rather than one rank: a token whose expert lives on a remote group must have its hidden vector reach every rank of that group, either by the dispatch sending it to each of the $t$ ranks, $t$ copies of $d e\_b$ bytes per destination group, or by sending one copy to the group's first rank and all-gathering it inside the group's NVLink domain, which moves the same data over a faster link. The expert's output is the row-parallel $W\_2$'s partial sum, all-reduced inside the tensor group before the combine returns one vector per token, so the combine's bytes over the expert axis are unchanged while the dispatch's bytes multiply by $t$ whenever the group's ranks are counted as separate destinations. The tensor group also pays its own activation all-reduces inside each expert: the same column-row pair of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel), now with the expert width $f$ in place of the dense feed-forward width and one pair per token copy. Because the dispatch's bytes already dominate on a slow link, production mixtures usually set the expert tensor-parallel degree to one and put tensor parallelism on attention and the dense parts, or shard the experts with FSDP over replicas rather than splitting them by tensor parallelism; the choice is one row of the composed-layout table of [Section 23.7](#sec_lm_composing_parallelism).

The composed axis also changes the reduction groups of the gradients. An expert's matrix split by tensor parallelism has a gradient that is a partial sum over the tensor group and must be all-reduced over that group; the same expert replicated over $k$ data-parallel replicas reduces over the replica group; the rank's local expert shard is therefore the intersection of the $e$ expert ranks, the $t$ tensor ranks and the $k$ replicas, and the groups form the three axes of the mesh whose submeshes `init_device_mesh` names, as in [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs). The unreplicated attention and router reduce over the expert group and over any axis they are replicated along, which is the rule of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) applied once per parameter: a parameter reduces exactly over the axes along which it is replicated, and each axis has its own collective sequence to match.

Expert parallelism appears in serving with the same geometry and a different balance. There is no backward pass, so only the dispatch and combine run, halving the bytes; but a decode step's token count per rank is tens rather than thousands, and the latency term $2\alpha\eta F/(9nkdf)$ is evaluated at that small $n$. A decode layer is therefore latency-bound on the mixture's all-to-all, which is why [Tensor and Expert Parallelism for Serving](14_serving-02-scheduling-under-overload.md#sec_lm_distributed_serving) places experts inside the NVLink domain, replicates the hot experts and uses a GPU-initiated low-latency dispatch on Hopper-class hardware, while the training plans here accept the larger batch that makes the ratio bandwidth-bound. The busiest-rank rule and the two all-to-alls are the same in both regimes; only the balance of bytes, latency and weights differs.

### What Sets the Layer's Time <a id="ep-limits" name="ep-limits"></a>

The formulas so far count bytes; the time of the layer is the larger of the
expert compute and the busiest rank's transfer, and transfer has a latency
floor. An all-to-all over $e$ ranks takes approximately $\alpha\_{\text{alltoall}} + \text{bytes}/\beta$ in the alpha-beta
model, with a few microseconds of $\alpha$ for a node-sized group and milliseconds
across nodes; at small batches the constant dominates and the layer is
latency-bound. The per-rank traffic depends on the tokens per rank $n$ and on
the factor $(e - 1)/e$, which is $7/8$ at $e = 8$ and $15/16$ at $e = 16$: doubling the
expert-parallel degree doubles the expert capacity per rank but barely changes
the fraction of a copy's bytes that crosses the wire, so the all-to-all spans
more links rather than moving much more per rank.

Two limits follow. At small tokens per rank the experts are under-used: a rank
receives $n k / e$ copies on average and the grouped product loses efficiency when
that count is small against the matrix width, which is why expert-parallel
training wants global batches of millions of tokens and why serving, with a
batch of tens of requests, rarely gains from expert parallelism alone. And the
busiest rank sets the time, so the router's skew, the placement of experts and
the capacity factor are all levers on the same quantity; the auxiliary
load-balancing loss of [Section 11.7](17_chapter_transformers-02-scaling-laws.md#sec_moe) is the training-side lever, placement and capacity
are the execution-side ones. The two ways a layer can be slow, bytes on the
wire and idle experts, are reported together in the notebook's table.

The latency floor has a number for the chapter's mixture. The communication-to-compute ratio of a layer with an all-to-all latency $\alpha$ per collective and four collectives per layer (dispatch and combine in the forward, their adjoints in the backward) is

$$\rho\_{\text{EP,lat}} = \frac{2 e\_b}{9}\frac{e - 1}{e}\frac{\eta F}{f \beta} + \frac{2 \alpha \eta F}{9 n k d f}.$$

The second term falls as $1/n$; the first is the bandwidth ratio of the dispatch subsection, independent of $n$. At $\eta F = 200$ TFLOP/s, $\alpha = 10\\,\mu\text{s}$, $k = 8$, $d = 2{,}048$ and $f = 768$, the latency term is $35.3/n$: it adds 0.55 to the ratio at 64 tokens per rank, 0.14 at 256, and 0.009 at 4,096, against a bandwidth term of 0.34 on a 300 GB/s NVSwitch link. The table evaluates the two terms.

| tokens per rank $n$ | latency term | total on 300 GB/s | total on 15 GB/s |
|---|---|---|---|
| 64 | 0.55 | 0.89 | 7.30 |
| 256 | 0.14 | 0.48 | 6.89 |
| 1,024 | 0.03 | 0.37 | 6.78 |
| 4,096 | 0.01 | 0.35 | 6.76 |

On the fast link the layer is compute-bound above about a hundred tokens per rank; on a 15 GB/s network card the bandwidth ratio is 6.75 and the layer is exposed at every batch size, which is the quantitative case for keeping the expert all-to-all inside the NVLink domain. The per-collective latency matters separately across nodes: an $\alpha$ of a millisecond per collective, the upper end of the range quoted above, would add $4L\alpha = 192$ ms over 48 layers against the 223 ms of compute at 4,096 tokens per rank -- half a step -- which is why node-limited routing and large per-rank batches are required across nodes, and why the cross-node measurement uses the largest batch the memory allows. The latency term is also the reason a mixture's dispatch is measured at several token counts: a ratio that follows $1/n$ at small $n$ and flattens at the bandwidth ratio is the fingerprint of the alpha-beta model with a fixed per-collective cost.

### A Layer of Qwen3-30B-A3B in Numbers <a id="ep-worked" name="ep-worked"></a>

A single mixture layer and a step of the real model draw the section's formulas together. One layer of Qwen3-30B-A3B holds 128 experts of $3 d f = 4.72$ million parameters each, 604 million expert parameters, plus 18.9 million attention parameters and a 262-thousand-parameter router, 623 million in all; at 16 bytes per parameter its training state is 9.97 GB and the 48 layers about 478 GB, the 488 GB of the introduction with the embeddings and the final norm. On $e = 8$ expert ranks the expert state is 58 GB per rank before any FSDP sharding, so the real model's training plan shards each expert's state over replicas or uses more expert ranks.

The compute of one token through one layer is $6 \times 18.9$ million $= 113$ million FLOPs for the attention's linear layers plus $6 k d f = 6 \times 8 \times 2{,}048 \times 768 = 226$ million FLOPs for the eight selected experts (a SwiGLU expert's three matrices, $3 d f$ parameters, at six FLOPs per parameter over forward and backward), 340 million per layer and 16.3 GFLOPs over 48 layers. The vocabulary head adds $6 V d = 1.9$ GFLOPs per supervised token, giving about 18 GFLOPs per token against the advertised 3.3 billion active parameters at six FLOPs each -- the difference is the attention's quadratic term and the norms. At 200 TFLOP/s and $n = 4{,}096$ tokens per rank, a step costs $4{,}096 \times 1.8 \times 10^{10} / (2 \times 10^{14}) = 0.37$ s per rank: 11,000 tokens per second per GPU and 88,000 for the eight-GPU node.

The communication is comparable on the NVLink node and dominant across nodes. The dispatch and combine with deduplication is 74.7 KiB per token per layer, so 4,096 tokens per rank over 48 layers move 15.0 GB per rank per step, 50 ms at 300 GB/s and 1.0 s at 15 GB/s; the attention gradient all-reduce adds 3.2 GB per step, 11 ms on the fast link and 0.21 s on the slow one. On NVSwitch the whole communication, about 60 ms, is a sixth of the 0.37 s compute and can overlap the layers' backward pass where the dispatch of layer $l$ hides behind the compute of layer $l - 1$; on the 15 GB/s card the 1.2 s is three times the compute and the layer is wire-bound, which is why cross-node mixtures combine larger per-rank batches, deduplication, latent width and node-limited routing.

The memory of a layer's activations is the other half of the ledger. With $n = 4{,}096$ tokens per rank and width $d = 2{,}048$, the saved activations per layer at the 34 bytes per element convention of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) are $34 \times 4{,}096 \times 2{,}048 = 285$ MB per layer, 13.7 GB over 48 layers without checkpointing and 0.8 GB with checkpointing's stored inputs ($2 d$ bytes per token per layer: $2 \times 4{,}096 \times 2{,}048 \times 48 = 0.8$ GB). A 40 GB card cannot hold the 58 GB of expert state and the 13.7 GB of activations together; FSDP of degree 2 over a data-parallel axis cuts the state to 29 GB and checkpointing the activations to 0.8 GB, which is the composition the next subsection lays out.

### Expert Parallelism on the Composed Mesh <a id="ep-mesh" name="ep-mesh"></a>

Expert parallelism is one axis of a grid like the pipeline and tensor axes of the previous sections. A training job with expert degree $e$, data-parallel or FSDP replicas $k$ and tensor-parallel degree $t$ has $e k t$ ranks; each rank holds 1/$e$ of the experts, 1/$t$ of each expert's matrices if tensor parallelism splits them, and 1/$k$ of the state of whatever it holds if FSDP shards over the replicas. The state per rank for the expert side is $16 P\_{	ext{expert}} / (e k t)$, and the attention's replicated state is sharded by $t$ and $k$ only: $16 P\_{	ext{attn}} / (t k)$ per rank. For Qwen3-30B-A3B's 29 billion expert parameters, $e = 8$, $t = 1$ and $k = 2$ gives $16 	imes 29 	imes 10^9 / 16 = 29$ GB of expert state per rank, matching the 488 GB total over the 16 ranks (8 expert ranks times 2 replicas); $e = 8$, $k = 2$ and $t = 2$ halves it again to 14.5 GB at the cost of the tensor-parallel all-reduces inside the experts and the attention. The k replicas of an expert shard exchange its gradient with a ring all-reduce over the replica group, one per step; the e ranks of the expert group exchange the dispatch and combine all-to-alls per layer; the t ranks of a tensor group exchange the per-layer all-reduces of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) inside the matmuls they split. The three communication terms have different frequencies -- per step, per layer, per layer twice -- and their sum, not any one of them, is what the cost model of [Section 23.7](#sec_lm_composing_parallelism) minimizes.

Placement follows the traffic. Expert parallelism's all-to-all wants the full bisection bandwidth of the NVLink switch, so the expert group stays inside a node when the model fits; data-parallel replicas cross nodes, because their gradient reduction is once per step and tolerates a slower link, and the FSDP variant shards state and communication across the same slower links. Node-limited routing then reduces the inter-node expert traffic only for the jobs whose expert group does cross nodes, and DeepEP-style GPU-initiated dispatch is what makes that cross-node case affordable on Hopper-class hardware. The reader can now see where each axis of the composed layout section comes from: the axes of the chapter exist to divide one of state, activations or arithmetic, and each has a communication pattern with its own frequency and its own tolerance for a slow link -- the all-to-all's bisection of expert parallelism is the most demanding, the per-layer all-reduces of tensor parallelism the next, and the once-per-step all-reduce of data parallelism the most forgiving.

### What the Notebook Measures <a id="ep-notebook" name="ep-notebook"></a>

The notebook asks two questions: does a small mixture trained with $e = 8$ match
one GPU's loss, and does the time per layer grow linearly with the rank-load
ratio as the busiest-rank rule predicts? The oracle is
`d2l.EPMoE.from_reference(layer, group)`, which shards a mixture layer's experts
on four gloo ranks in float64 and compares every parameter's gradient, with the
two reduction groups, against the single-process layer on the concatenated
tokens. The wrong-scaling variant fails by exactly the factor $e$, and
`CommCounter` bytes equal $B\_{\text{EP}}$ under balanced routing.

The node part trains the 1.7B-parameter mixture of the Qwen3 family, the book's
own configuration of 16 layers, 64 experts and top-4, with $e = 8$ for 200 steps
against one GPU; the loss must stay within the paired noise band and
`comm_events` bytes per layer within 2% of the formula. The skew sweep then runs
`d2l.sample_routing(n, E, k, skew)` at Zipf skew 0, 0.5, 1, 1.5 and 2 through the
three dispatch variants of the table and plots per-layer time against the
rank-load ratio, expecting a line through the ratio-one point within 15%. A pair
of smaller machines records the real router: Qwen3-30B-A3B's routers are hooked
over a fixed 64k-token sample, per-layer expert frequencies are committed as
`lm-qwen3-30b-a3b-expert-load`, and the load ratio is computed under contiguous
and permuted expert placement to show how much of the imbalance placement can
remove. The reduced T1 configuration is two to four gloo ranks in float64 with
eight experts, top-2, hidden size 64 and two layers, with no timing cells.

The claims that survive the noise are three: the expert-parallel run's loss
matches one GPU within the band; dispatch time tracks the busiest rank linearly;
and dropless execution pays a visible host synchronization per layer that static
capacity removes at the price of dropped tokens, which the function-comparison
cell shows. The no-multi-node check is a prediction backed by the
node-limited-routing count and by a Monte Carlo, not by a run; the optional run of [Section 23.7](#sec_lm_composing_parallelism)
expert-parallel run across nodes supplies one measured point.

Three protocol details keep the claims comparable. The oracle fixes a single seed for the router and compares the sharded layer's loss and every parameter gradient against the concatenated-token reference, parameter by parameter on both sides of the two reduction groups; the wrong-scaling arm multiplies each rank's loss by $n$ instead of the global count and is asserted to fail by exactly $e$ on every parameter. The 1.7B run's loss band is taken from the paired dense run's seed-to-seed spread at the same step, and the byte comparison reads the profiler's all-to-all events rather than the model's count, so that the deduplication and no-deduplication arms are separated by measurement. The skew sweep runs each skew and dispatch variant at the same token count with three repeats, fits the line through the ratio-one measurement with the slope free, and reports both the slope and the intercept; a slope near one and an intercept equal to the latency term of the limits subsection are the two numbers the claim checks. The real-router load file is committed as a per-layer frequency vector so that the placement comparison is reproducible without the checkpoint, and the node-limited-routing count is the Monte Carlo of the same routing sample as well as the analytic hypergeometric; the two agree within the sample's standard error.

<!-- Figure slot: fig_lm_par_ep_dispatch: tokens leaving and returning to one rank through the two all-to-alls, the permutation and its inverse. -->
<!-- Figure slot: fig_lm_par_ep_skew: layer time against rank-load ratio for the three dispatch variants. -->
<!-- Figure slot: fig_lm_par_ep_nodes: node-limited routing: experts across nodes, deduplicated sends. -->

### Summary <a id="summary-6" name="summary-6"></a>

- Expert parallelism places the $E$ experts of a sparse layer on $e$ ranks and
  turns the routes between them into two all-to-alls, dispatch and combine, with
  their adjoints in the backward pass.
- Dispatch groups copies by destination through a pure permutation with per-rank
  counts and an inverse; under uniform routing a fraction $(e - 1)/e$ of the
  copies leaves each rank.
- Wire bytes per rank per layer per step are
  $B\_{\text{EP}} = 4 n k d e\_b (e - 1)/e$, and the communication-to-compute
  ratio is $\rho\_{\text{EP}} = \frac{2 e\_b}{9}\frac{e - 1}{e}\frac{\eta F}{f \beta}$,
  independent of $d$ and $k$ and rising for fine-grained experts (small $f$).
- Static capacity buffers need no host synchronization and drop overflow;
  dropless execution keeps every token but exchanges counts and pays one
  device-to-host synchronization per layer unless a GPU-initiated dispatch hides
  it.
- Replicated parameters (router, attention, norms) reduce over all ranks; expert
  parameters reduce only over the replicas of the same shard; the loss divides
  by the global token count so both groups scale alike. A local normalization is
  wrong by the factor $e$.
- The busiest rank sets the layer's time, and a trained router's skew, not
  sampling noise, causes it. Node-limited routing caps a token's destination
  nodes, whose expected count is
  $N(1 - \binom{E - E/N}{k} / \binom{E}{k})$.
- The notebook's oracle matches single-process gradients in float64, the 1.7B
  mixture matches one GPU's loss, and dispatch time grows linearly with the
  rank-load ratio.
- Deduplicating by destination rank visits $R = e(1 - \binom{E-E/e}{k}/\binom{E}{k})$ ranks, 5.34 for Qwen3-30B-A3B's $E=128$, $e=8$, $k=8$, and cuts the wire bytes to 0.667 of the reference; latent-width dispatch multiplies the copy size by $d\_l/d$ without changing the ratio.
- The router's top-$k$ is discrete, so its gradient reaches only the selected experts' gate weights; the grouped matrix product avoids the host copy that the per-expert loop pays, and dropless padding costs $(M\_{\max}/\mu - 1)$ extra matrix rows.
- Capacity overflow is a binomial tail: at $\mu = 256$ a 1.25 factor is four sigma (negligible under uniform routing) and the Chernoff bound gives 0.005 per expert; Zipf(1) routing sends 80 percent of tokens to the top expert and overflows its 7.8 percent capacity heavily.
- The alpha-beta ratio adds $2\alpha\eta F/(9nkdf)$ to the bandwidth ratio, $35.3/n$ for Qwen3-30B-A3B: compute-bound above about a hundred tokens per rank on NVLink, wire-bound on a 15 GB/s card at every batch.
- On the composed mesh the state per rank is $16P\_{\text{expert}}/(ekt)$ for experts and $16P\_{\text{attn}}/(tk)$ for attention; $e=8$, $k=2$ brings Qwen3-30B-A3B's 29 billion expert parameters to 29 GB per rank, and the all-to-all's bisection demand is the least tolerant of a slow link.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(derive) Node-limited routing bytes.** For $E = 64$ experts over four nodes
   with a node limit of $M = 4$ groups and top-$k$ routing, derive the expected
   inter-node bytes per token per layer and compare with no node limit.
1. **(derive) Drop fraction at capacity one.** With Zipf skew 1 over the experts
   and capacity factor 1, derive the fraction of copies dropped and check it
   against `d2l.sample_routing`.
1. **(measure) Grouped product against a padded product.** Measure the grouped
   matrix product against the padded batched product across the expert count,
   and find the crossover at which grouping stops paying.
1. **(measure) The hidden host synchronization.** Time a dropless layer with
   and without the counts `.tolist()` on a trace, and report the stall's
   duration and the fraction of layer time it accounts for.
1. **(check) Upcycling must renormalize.** Show that upcycling a dense FFN into
   experts with raw-probability gates is not function-preserving, and that
   renormalized gates over the selected experts are, on a small layer.
1. **(open) Upcycle and continue.** Upcycle Qwen3-0.6B's feed-forward layers
   into eight experts with renormalized gates, continue pretraining for 100
   steps against the dense model, and report loss, load imbalance and bytes.
1. **(derive) Deduplication and latent width.** For $E = 128$, $e = 8$ and $k = 8$, compute $R$ and the deduplicated wire bytes per token per layer, compare with the no-deduplication formula, and repeat with $d\_l = d/2$. At what $k$ does deduplication stop saving bytes?
1. **(derive) Exact tail against the bound.** For $n = 4{,}096$, $k = 8$, $E = 128$ and capacity factor 1.25, compute the exact binomial overflow probability per expert and compare it with $\exp(-\mu\delta^2/3)$. Recompute for factor 1.1 and explain which factor you would choose from the bound alone.
1. **(derive) The latency table.** From $\rho\_{\text{EP,lat}}$, reproduce the four-row table for NVSwitch and the 15 GB/s card at $n = 64, 256, 1{,}024, 4{,}096$, and find the token count at which the latency term is 10 percent of the bandwidth term on each link.
1. **(measure) Deduplication on the oracle.** Add the deduplicating dispatch to `d2l.EPMoE`, verify that its losses and gradients equal the reference within $10^{-9}$, and measure the counter's bytes against the deduplicated formula and the reference formula.
1. **(check) Router drift without a reduction.** Remove the router's all-reduce from the oracle so that each rank updates its own copy, run ten steps, and show the divergence in the router parameters and the loss. Then restore the reduction and show the parameters agree across ranks again.

## Composed Parallelism and Topology <a id="sec_lm_composing_parallelism" name="sec_lm_composing_parallelism"></a>

Each of the five preceding sections gave one axis of parallelism, one memory
formula and one byte count. A real training configuration uses several at once.
A configuration is a mesh over the data, tensor, pipeline, context and expert
axes, mapped onto the links of a cluster, and running every feasible
configuration to find the fastest is not an option: on sixteen GPUs the world
size $16$ already has $35$ ordered factorizations over four axes, most of them
do not fit 40 GB per GPU, and among those that fit, some are three times slower
than others. A cost model built from the formulas of the preceding sections can
rank the feasible configurations before any of them runs. The question of this
section is whether its ranking agrees with measurement, and where it is wrong.

A composition is not a sum of independent choices: the axes couple through the product $N = k t p c e$, through the state division (context parallelism does not divide the weights), through the batch (a pipeline needs microbatches and a data-parallel replica needs tokens), and through the links (every axis competes for the same NVLink and network bandwidth). The five axes are different in kind, and the table is the single-page summary of what the chapter has established.

| axis | what it divides | dominant traffic | frequency | preferred link | key constraint |
|---|---|---|---|---|---|
| data (FSDP, $k$) | state, $16P/k$ | gradient reduce-scatter and gather | once per block per step | network; tolerates bisection | tokens per GPU above $T\_f^\ast$ |
| tensor ($t$) | weights and per-layer activations, $1/t$ | four all-reduces of $b s d$ per layer | per layer, twice per pass | NVLink, low latency | $t$ divides heads and features |
| pipeline ($p$) | layers, state by $p$ | activation and gradient point-to-point | per microbatch per boundary | latency-tolerant | microbatch count and bubble |
| context ($c$) | sequence, attention work and KV, $1/c$ | KV blocks around a ring or all-to-all | per layer, $c - 1$ hops | ring: any; Ulysses: NVLink | Ulysses needs $c$ dividing heads |
| expert ($e$) | expert weights, $1/e$ | dispatch and combine all-to-all | per layer, twice per pass | NVLink, full bisection | experts divide $e$; skew |

The table's "preferred link" is the arrangement the rearrangement inequality produces when the volumes are the ones of this chapter; the feasibility checks and the MFU waterfall make it quantitative. The "frequency" column is the reason two axes with the same total bytes can cost different amounts: a per-layer all-reduce has to be waited on at every layer, while a per-step reduction has the whole backward pass to hide in, and an all-to-all has to synchronize every rank at every layer. The "what it divides" column is the reason the axes are not interchangeable for memory either: only data, tensor, pipeline and expert parallelism divide the training state, while context parallelism divides the key-value cache and the attention work but leaves every weight and optimizer moment replicated. A layout that needs more memory and a longer sequence must therefore grow two different axes, and the product $N$ is spent on both.

### The Coupling Between Axes <a id="par-coupling" name="par-coupling"></a>

Two examples of coupling make the rest of the section's arithmetic look less arbitrary. The first is the state division with all five axes present. Parameter count $P$ splits as $P\_{\text{expert}}$ over the expert axis and $P\_{\text{attn}}$ over the tensor and data axes; context parallelism replicates both, and pipeline parallelism splits the layers across stages rather than each layer's parameters. The persistent state per rank is therefore

$$M\_{\text{state}} = \frac{16 P\_{\text{expert}}}{k t p e} + \frac{16 P\_{\text{attn}}}{k t p},$$

which is the formula [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) used with $P$ replaced by the model's axis-relevant parts; a dense model is the special case $P\_{\text{expert}} = 0$, $P\_{\text{attn}} = P$. The second example is the batch. With a global batch of $B$ tokens, $k$ data-parallel replicas, $m$ pipeline microbatches and $a$ gradient-accumulation steps, the tokens per microbatch are $B / (k m a)$; the pipeline's bubble and the FSDP gather threshold are both functions of that number, so spending a factor on $k$ or $m$ reduces the tokens each hidden-gather and each layer sees. The product of all axes is fixed by the hardware, and each term of the cost model is a function of one of the factors and of the products of the others.

The third coupling is the link. An axis's traffic uses the same NVLink switch as the other axes' traffic when both are placed inside the node, and the bandwidth $\beta$ in each ratio is the bandwidth left after the others have taken their share rather than the raw link rate. The practical form is that the cost model's $\beta$ for tensor and expert parallelism is calibrated on a run where the other axes are active, not on an empty node: a node running TP=4, EP=2 and FSDP at once has three streams of traffic on one switch, and the sum of their exposed times can exceed the maximum the rearranged formula suggests because each term's $\beta$ was assumed alone. The notebook's residual table is where the sum is checked; the model's first-order ranking survives the sharing because the axes with the largest volumes are placed on the fastest links first.

### The Mesh and the Five Axes <a id="par-mesh" name="par-mesh"></a>

Write a configuration as a mesh with named axes: the tensor-parallel degree $t$,
pipeline stages $p$, context-parallel degree $c$, expert-parallel degree $e$ and
data-parallel degree $k$, with world size $N = k t p c e$. `d2l.ParallelConfig`
holds the five degrees and the model's shape, and `d2l.make_mesh` lays the world
out as a row-major array with those name dimensions. Everything in the rest of
the section reads its parameters from this object: the sharded state and the
gather threshold of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) depend on
$k$, the ratio $\rho\_{\text{TP}}$ of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel)
on $t$, the bubble of [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel) on $p$,
the ring threshold of [Section 23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel) on $c$, and
the dispatch volume of [Section 23.6](#sec_lm_expert_parallel) on $e$.

The mesh is also a statement about links. An axis's traffic runs over the links
its groups span: the tensor-parallel all-reduces stay inside the NVLink domain
of [Section 22.6](06_hardware.md#sec_lm_networks),
data-parallel rings cross the network, pipeline transfers are small and latency-
bound, context-parallel rings want bandwidth, and expert all-to-alls need a
switch with full bisection. The placement problem is to assign axes to links.
The first-order answer is the rearrangement inequality: if two axes have exposed
volumes $U\_1 \ge U\_2$ and two links have rates $\beta\_1 \ge \beta\_2$, putting
the larger volume on the faster link costs $U\_1/\beta\_1 + U\_2/\beta\_2$ while
the swapped assignment costs $U\_1/\beta\_2 + U\_2/\beta\_1$, a difference of

$$(U\_1 - U\_2)\left(\frac{1}{\beta\_2} - \frac{1}{\beta\_1}\right) \ge 0.$$

An adjacent exchange sorts any number of axes, so the placement rule is the
outcome of the volumes and the link rates, not a law about axis names. The
common order seen in released runs — tensor parallelism innermost, then context,
pipeline, and data parallelism outermost — is what this rule produces when the
all-reduce volume is the largest exposed term and NVLink the fastest link. It
flips when the volumes say so: a context-parallel ring whose sequence is long
enough for attention bytes to exceed the tensor all-reduces belongs on the
fastest link instead, and tensor parallelism taken across a NIC is the classic
misplacement the ratio $\rho\_{\text{TP}}$ warns against.

The size of the configuration space is a stars-and-bars count. The number of
ordered factorizations of $2^a$ into four factors is

$$\binom{a + 3}{3},$$

which is $35$ for $a = 4$, the sixteen-GPU case, and $56$ for $a = 5$.
`d2l.enumerate_configs` generates them without additional constraints, then
removes the ones the divisibility and memory checks of the next subsection
forbid.

Stars and bars gives the count: writing the four degrees as powers of two,
$k = 2^{a\_k}$, $t = 2^{a\_t}$ and so on, an ordered factorization is a non-negative solution of
$a\_k + a\_t + a\_p + a\_c = a$, of which there are $\binom{a + 3}{3}$; a fifth axis replaces the 3 by 4 and gives $\binom{a + 4}{4}$,
35 and 70 at $a = 4$. For the order data, tensor, pipeline, context, expert, a
coordinate tuple $(i\_k, i\_t, i\_p, i\_c, i\_e)$ has the row-major rank $(((i\_k t + i\_t) p + i\_p) c + i\_c) e + i\_e$; the order fixes which ranks
are neighbours and therefore which link each axis group spans, while the
counts are unchanged.

The coordinate formula is easiest to use through an example. On two nodes of eight GPUs, take tensor degree 4, pipeline depth 2 and data-parallel degree 2, world size $k t p c e = 2 \cdot 4 \cdot 2 \cdot 1 \cdot 1 = 16$, in the order data, tensor, pipeline, context, expert. The rank of coordinate $(i\_k, i\_t, i\_p, 0, 0)$ is $(4 i\_k + i\_t) 2 + i\_p$, so the axis strides are: expert 1, context 1, pipeline 1, tensor 2, data 8 -- in general $s\_e = 1$, $s\_c = e$, $s\_p = c e$, $s\_t = p c e$ and $s\_k = t p c e$. The groups and their node placement follow directly.

| axis | size | stride | group at coordinate $(0,0,0)$ | spans |
|---|---|---|---|---|
| tensor | 4 | 2 | ranks 0, 2, 4, 6 | node 0 only |
| pipeline | 2 | 1 | ranks 0, 1 | node 0 only |
| data | 2 | 8 | ranks 0, 8 | crosses from node 0 to node 1 |

The tensor group's four ranks are the even ranks of the first node; the pipeline pairs are adjacent ranks; the data-parallel pair is two ranks eight apart, on different nodes. Every group is the set of ranks that share the other coordinates and vary the axis, which is the same membership rule as the device mesh of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs); the row-major order is what makes the innermost axis's groups contiguous and the outer axes' groups strided, so putting an axis innermost is also what puts its group inside the node's rank block. A layout's node placement is therefore read off the strides with the exact test of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs): the group along axis $a$ has span $(d\_a - 1) s\_a$, and it fits in one node only if the block of `gpus_per_node` ranks that contains its first member also contains its last; the span test is necessary and the block check is the one that decides. In the table the tensor group's span is 6 and the node block is 0 to 7, so it fits; the data group's span is 8 and crosses the block boundary at 7 and 8, so it does not.

The rearrangement argument has numbers too. Two axes with exposed volumes $U\_1 = 100$ MB per step and $U\_2 = 10$ MB per step, on an NVLink at 300 GB/s and a network card at 15 GB/s, cost the sorted placement $100/300 + 10/15 = 1.0$ ms per step and the swapped placement $100/15 + 10/300 = 6.7$ ms; the difference, 5.7 ms, is the formula's $(U\_1 - U\_2)(1/\beta\_2 - 1/\beta\_1) = 90 \times (1/15 - 1/300) = 5.7$ ms. The exercise of the next subsection puts a third link and a third axis into the same exchange and sorts them; the rule is the same adjacent-swap argument, and the cost model's ranking is the global minimum of the sum over the assignments the constraints allow.

### Feasibility <a id="par-feasible" name="par-feasible"></a>

A configuration is feasible when every GPU fits its share of the state and of
the activations, the work divides, and the microbatches exist to fill the
pipeline. Each of the five sections' cost functions returns a memory entry and a
bytes entry; `d2l.enumerate_configs` evaluates them and returns the feasible
configurations together with the rejected ones and the reason for each rejection,
so that an infeasible layout is a named constraint rather than a missing line in
a table. The constraints are concrete: the layer count must divide by the
pipeline depth or the stages must be balanced by flexible grouping; each
tensor-parallel degree must divide the head and feature counts and a Ulysses
context degree must divide the heads; the expert count must be divisible by the
expert-parallel degree; and the sequence length must divide by the
context-parallel degree. Memory per GPU is the maximum over the axes: the
sharded state and gather transients of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp), the shards and logits of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel), the
stage activations of [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel), the KV block of [Section 23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel) and the experts and dispatch
buffers of [Section 23.6](#sec_lm_expert_parallel) must all fit at once.

The batch is the other constraint. The global batch is the device batch times
the number of data-parallel ranks times the accumulation steps
([eq_global_batch](37_chapter_appendix-tools-for-deep-learning.md#eq_global_batch)),
and a pipeline needs at least enough microbatches to fill its stages. The
reference run of this section fixes a global batch of $512 \times 4{,}096 = 2{,}097{,}152$ tokens, four times the reference pretraining step, and holds it
fixed across layouts so that the comparison is like for like. That is a
convention of the experiment, not a claim about any model's critical batch: the
critical batch of
[Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size) caps the
useful global batch, and the largest useful GPU count at a fixed batch follows
from it. Weak scaling grows the batch with the GPU count and keeps tokens per
GPU constant; strong scaling keeps the total batch fixed and shrinks each
device's share until the data-parallel gather threshold of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) no longer hides
the communication. The cost model reports both regimes rather than assuming
that more GPUs always help.

The constraints are worth listing as conditions before the enumeration.

| constraint | condition | source |
|---|---|---|
| memory per GPU | state shards plus stage activations, KV block and dispatch buffers fit the card | [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) to [Section 23.6](#sec_lm_expert_parallel) |
| pipeline depth | $p$ divides the layer count, or flexible grouping balances the stages | [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel) |
| tensor degree | $t$ divides the query heads and the feed-forward width, and the key-value heads or their replicas | [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) |
| Ulysses degree | $c$ divides the query heads left after the tensor split | [Section 23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel) |
| expert degree | $e$ divides the expert count | [Section 23.6](#sec_lm_expert_parallel) |
| context degree | $c$ divides the sequence length and leaves $n/c$ above the ring threshold | [Section 23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel) |
| microbatches | at least one per pipeline, and $m \ge p - 1$ for a small bubble | [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel) |

The arithmetic of one feasible layout shows the terms. Data parallel 2, tensor
parallel 4 and pipeline parallel 2 on sixteen GPUs divides the 128 GB of
training state of Qwen3-8B by $k t p = 16$ to 8 GB per GPU for the sharded state alone;
the stage activations, the gathered weights during a forward and the logits
are added on top, and the card fits with room. A layout that puts the same
four tensor ranks across the two nodes moves the all-reduces of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) onto the
slow link and is rejected by the time model rather than by the memory check.

The enumeration on sixteen GPUs can be read as a short list of rejections. The model is Qwen3-8B with 36 layers, 32 query heads, 8 key-value heads and a sequence of 4,096 tokens; the global batch is 2,097,152 tokens. For each of the 35 ordered four-factor factorizations of 16 into $(k, t, p, c)$ with $e = 1$, the divisibility checks run first. Pipeline depth 8 or 16 is rejected because 8 and 16 do not divide 36 layers (flexible grouping would allow them, at the cost of uneven stages); $p \in \\{1, 2, 4\\}$ is the divisible set. Tensor degree 16 is allowed only with replicated key-value heads, since $H\_{kv} = 8$ does not divide by 16; tensor degree 32 never appears at 16 GPUs, and tensor degree 1 with context parallelism needs the Ulysses head divisibility. A Ulysses context degree must divide the query heads left after the tensor split, $H / t$: $t = 4$ leaves 8 query heads and allows $c \in \\{1, 2, 4, 8\\}$; $t = 8$ leaves 4 and leaves $c \le 4$. Ring context parallelism imposes only that the sequence divide by $c$, which 4,096 does for every $c \le 16$.

The memory check then removes the layouts the product does not save. Because context parallelism replicates the weights, the state per rank is $16 P / (k t p)$ with $e = 1$: $(k, t, p, c) = (2, 4, 2, 1)$ gives 8.2 GB, while $(1, 2, 2, 4)$ gives the same $16/4 = 4$-fold division as $(1, 2, 4, 1)$ but spends the factor on a context degree that leaves the 32.8 GB state per rank untouched -- the configuration with $k t p = 4$ and $c = 4$ has the same state as one with $k t p = 4$ and no context parallelism, and four times the attention shard. It is feasible only if 32.8 GB of state plus the activations fits the card, which is the check that rejects it on a 40 GB node. Of the 35 factorizations, pipeline divisibility removes the four with $p = 8$ or $16$, the Ulysses head condition rejects the context layouts whose degree does not divide $H / t$, and the memory check removes the ten whose $k t p$ product is below 8 (those with $c \ge 4$), leaving a small table the notebook ranks by predicted step time.

| layout $(k, t, p, c)$ | $k t p$ | state per rank (GB) | divisibility note | memory verdict |
|---|---|---|---|---|
| (2, 4, 2, 1) | 16 | 8.2 | all divide | fits |
| (4, 2, 2, 1) | 16 | 8.2 | all divide | fits |
| (1, 8, 2, 1) | 16 | 8.2 | $t = 8$ divides $H$ and $H\_{kv}$ | fits, TP across nodes |
| (1, 2, 2, 4) | 4 | 32.8 | $c = 4$ divides $H/t = 16$ | state alone leaves 7 GB |
| (2, 1, 4, 2) | 8 | 16.4 | $p = 4$ divides 36; $c = 2$ ring | fits with checkpointing |
| (16, 1, 1, 1) | 16 | 8.2 | $k = 16$ FSDP across two nodes | fits, gather threshold |

The last row is the data-parallel-only layout at sixteen GPUs: all state is sharded, no activation or KV is, and the FSDP gather threshold of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) is the constraint that decides whether the tokens per GPU hide it. The table's (1, 8, 2, 1) row passes every feasibility check and is still the slow control: its tensor group spans the node boundary at stride 2, so its per-layer all-reduces run on the 15 GB/s card at $\rho\_{\text{TP}} = 5.3$, and the time model rejects it where the feasibility checks cannot. The distinction is the section's first lesson: feasibility is a set of necessary conditions, the ranking is a separate computation on the survivors, and a layout that fits can still be the slowest of the list.

### Placement and the MFU Waterfall <a id="par-mfu" name="par-mfu"></a>

The step-time model is the five axes' formulas composed through one identity.
Let $\Phi$ be the nominal FLOPs of one step (six per parameter per token of the
global batch), $\rho\_r$ the factor by which recomputation inflates them
($\rho\_r = 4/3$ under full activation recomputation: one extra forward for
each forward-backward pair), $\eta$ the mean GEMM efficiency measured for the
shapes in use, $b$ the pipeline bubble fraction from the simulator of [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel), $N$
the GPU count and $F$ the peak FLOP/s of a GPU. The compute time is
$\rho\_r \Phi / (N F \eta (1 - b))$; adding the total exposed communication
$T\_{\text{exp}}$, one term per axis from the alpha-beta fits and the
hierarchical all-reduce of the hardware chapter, gives

$$T\_{\text{step}} = \frac{\rho\_r \Phi}{N F \eta (1 - b)} + T\_{\text{exp}},
\qquad
\text{MFU} = \frac{\eta (1 - b) / \rho\_r}{1 + T\_{\text{exp}} / T\_{\text{compute}}}.$$

The second form is the waterfall the notebook plots. The model's FLOP/s
utilization is the product of four factors: the achieved GEMM efficiency
$\eta$, the fraction $1 - b$ of the step not spent in the pipeline bubble, the
recomputation factor $1/\rho\_r$, and the exposed-communication factor
$1/(1 + T\_{\text{exp}}/T\_{\text{compute}})$. Before any communication is
counted, MFU is bounded by $\eta (1 - b)/\rho\_r$, and each axis can only lower
the bound. Written this way, a gap between predicted and measured MFU is
attributed to a named bar rather than to the model as a whole.

The conventions must be printed next to every MFU number. Whether causal
attention's FLOPs are counted, whether recomputation is included in $\Phi$ and
whether the embedding and output head are in the parameter count change the
reported figure without changing the run. TorchTitan's convention differs from
the book's, so the notebook prints both beside each other in the artifact
`lm-mfu-table`, which [Section 22.8](06_hardware.md#sec_lm_energy_cost) consumes, and never compares two runs across
conventions. Two mistakes are worth naming: tuning the cost model's parameters
on the layouts it is then judged on, which is why the calibration is done on one
node and pre-registered before the two-node runs exist; and believing that the
best layout at one scale is the best at another, since the token count per GPU
moves the gather threshold and the critical batch.

A worked row makes the waterfall concrete. With $\eta = 0.55$, $b = 0.08$, $\rho\_r = 4/3$ and $T\_{\text{exp}} / T\_{\text{compute}} = 0.15$, the
GEMM factor is 0.55, the pipeline factor 0.92, the recomputation factor 0.75
and the communication factor 0.87, and their product is 0.33: a run at 33% of
peak is the four bars multiplied, and the largest bar names the cheapest
improvement. The numbers are illustrative; the measured values come from the
calibration tables and the notebook prints the bars per run.

Where the model fails is instructive. The terms it omits can be named: host
launch overhead, collective algorithms that change with message size,
allocator transients that change the memory check, and $\eta$ measured on square
shapes while the layers are rectangles. The notebook's residual table lists
the runs whose step time is off by more than 15% and attributes each to one of
these; a model retuned until the residual vanished on those runs would be
overfit, and the pre-registration is what prevents the retune.

The exposed time $T\_{\text{exp}}$ is a sum over axes, and the sum's terms have the alpha-beta shapes the preceding sections derived. Writing each axis's exposed time as a ratio to the compute time $T\_{\text{compute}}$:

$$T\_{\text{exp}} = T\_{\text{compute}}\left(\rho\_{\text{DP}} + \rho\_{\text{TP}} + \rho\_{\text{CP}} + \rho\_{\text{EP}}\right) + T\_{\text{PP,lat}},$$

where the data-parallel term $\rho\_{\text{DP}}$ is the exposed part of the FSDP gathers and the gradient reduce-scatter (the fraction of the gather threshold left below $T\_f^\ast$, and the part of the all-reduce not overlapped), $\rho\_{\text{TP}}$ is the ratio of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) reduced by the overlap the schedule achieves, $\rho\_{\text{CP}}$ is the ring's exposed hop time per layer, $\rho\_{\text{EP}}$ is the dispatch ratio of the expert layer, and the pipeline's bubble is already in the $(1 - b)$ factor rather than in $T\_{\text{exp}}$, with the per-message pipeline latency entering as $T\_{\text{PP,lat}}$. The decomposition is a checklist rather than an exact identity: two axes' exposed intervals can coincide or overlap, the same link's bandwidth is shared as the coupling subsection noted, and a collective can be exposed for one rank and hidden for another. The notebook measures each axis's term separately by running the layout with that axis's degree reduced to one and differencing the step times, then sums the measured terms and compares the sum with the measured total; the exercise asks for the residual of that comparison.

Two limits of the layout choice follow from the decomposition. Strong scaling, with the global batch fixed, grows $N$ by growing $k$, $t$ or $c$: growing $k$ lowers the tokens per GPU until the FSDP gather threshold is crossed and $\rho\_{\text{DP}}$ turns on; growing $t$ raises $\rho\_{\text{TP}}$ linearly in $t - 1$ until the tensor group spills across the node; growing $c$ shrinks $n/c$ until the ring's latency floor turns on and adds the parameter-gradient reduction of [Section 23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel). Each axis has a knee, and the best layout at a fixed batch moves to a different axis once the first knee is reached. Weak scaling, with the tokens per GPU fixed, keeps every ratio constant and grows the batch with $N$, but the batch is then bounded by the critical batch of [Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size); beyond it additional GPUs add no useful samples, and the MFU waterfall's compute term is no longer the right denominator for the training progress. The model reports both regimes because a cluster's job can be at either knee, and the ranking of layouts differs between them.

### A 16-GPU Ranking by Hand <a id="par-worked" name="par-worked"></a>

Four layouts of Qwen3-8B on sixteen GPUs in two nodes of eight make the ranking exercise concrete. Fix the global batch at 2,097,152 tokens with $m = 8$ pipeline microbatches and $a = 2$ accumulation steps, taken-link achieved rate $\eta F = 200$ TFLOP/s, and the NVSwitch and 15 GB/s rows of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) for the tensor all-reduces. The compute term is the same for every layout at fixed $N$ and batch, so the ranking is by the overhead factor: the recomputation factor $4/3$, the pipeline factor $1/(1 - b)$ with $b = (p - 1)/(m + p - 1)$, and one plus the exposed ratios.

| layout $(k, t, p, c)$ | state per rank (GB) | tensor group | $\rho\_{\text{TP}}$ | bubble $b$ | $\rho\_{\text{DP}}$ | relative step time |
|---|---|---|---|---|---|---|
| A: (2, 4, 2, 1) | 8.2 | intra-node | 0.11 | 0.111 | 0.03 | 1.71 |
| B: (4, 2, 2, 1) | 8.2 | intra-node | 0.04 | 0.111 | 0.04 | 1.62 |
| C: (1, 8, 2, 1) | 8.2 | across nodes | 5.3 | 0.111 | 0.00 | 9.45 |
| D: (2, 2, 2, 2) | 16.4 | intra-node | 0.04 | 0.111 | 0.02 | 1.59 |

The relative step time is $(4/3)/(1 - b) \times (1 + \rho\_{\text{TP}} + \rho\_{\text{DP}})$, with the context ratio left out of D because its ring hops (2,048 tokens per rank, adjacent ranks inside the node) are above the threshold and hidden. The rows tell three stories. C passes every feasibility check and is five times slower than the others: its tensor group of eight ranks spans both nodes at stride 2, so every layer's all-reduces run at the 15 GB/s row's $\rho\_{\text{TP}} = 5.3$, which is why the time model rejects what memory and divisibility accepted. A and B spend the same $k t p = 16$ factor on the state and differ in where the tensor degree sits: A's tensor degree 4 is still intra-node and its ratio is 0.11; B moves a factor from tensor to data parallelism, halves the tensor degree to 2, and its ratio falls to 0.04, while the larger data-parallel group raises the exposed gradient reduction only slightly. And D wins by a small margin not because context parallelism divides state -- it does not, D's state is twice A's and B's -- but because it achieves $t = 2$ with the factor spent on context sharding that keeps its ring inside the node and its hidden gathers above threshold. D's margin over B is 0.03, within the calibration's noise; the notebook's pre-registered calibration decides whether the rank of D and B reproduces, and the memory verdict is why D needs activation checkpointing where B does not.

The exercise's third link changes the ranking again. Add a third class of link, for instance a slower remote rack at 5 GB/s, and the adjacent-exchange argument sorts the three axes' volumes over the three rates; the layout whose largest ratio is on the middle link is the one that moves the space of feasible placements the most. The hand table's purpose is not to replace the enumeration but to show why the enumeration's output can differ between the pre-registration and the measured order by one adjacent pair, and which pair is at risk.

### Tools and a Recipe <a id="par-tools" name="par-tools"></a>

The library landscape is surveyed in [Section 39.6](37_chapter_appendix-tools-for-deep-learning.md#sec_training_systems)
and its table `tab_training_tools`; the relevant fact here is that a library
configuration is exactly this mesh written as a recipe. TorchTitan's recipe file
names the parallel degrees, the model shape, the batch, the wrapping policy and
the pipeline schedule, and its launcher starts the job; running that recipe is
therefore the executable form of a configuration in the cost model. The notebook
pins a TorchTitan commit and prints its `ModelShape`: Qwen3-8B if the pinned
recipe set supports tensor, pipeline and context parallelism for it, and
otherwise the verified Llama-3-8B shape, which is why the gated Llama tokenizer
is a risk to check at authoring. TorchTitan's API and recipes drift between
releases, so a recipe that fails is replaced by a short committed script that
uses the same degrees, and the cost model takes whichever shape was run.

In the recipe file the fields fall into four groups: the model shape, the
parallelism degrees named as the mesh axes, the batch in tokens and
accumulation steps, and the pipeline schedule with the wrapping policy. Its
launcher reads the recipe and the mesh, builds the process groups and runs the
step; changing a degree changes only the file, which is why the cost model can
be compared with it a term at a time. The recipe also records the conventions
that move an MFU number: whether the head and embedding are counted, whether
attention FLOPs are included, and whether recomputation is charged to the
nominal FLOPs. Megatron-LM's arguments, DeepSpeed's configuration file and the
book's `d2l.ParallelConfig` express the same five degrees under other names; the notebook
prints the field mapping of whoever is run.

The field mapping is field-specific because the same idea has a different name in each library, and the differences are where a recipe is misread. The following table gives the mapping the notebook prints; the names drift between releases, which is why the notebook resolves them from the installed library rather than hard-coding a version's spelling.

| concept | `d2l.ParallelConfig` | TorchTitan recipe | Megatron-LM argument | DeepSpeed config |
|---|---|---|---|---|
| FSDP shard degree | $k$ | `data_parallel_shard_degree` | distributed optimizer and sharding flags | `zero_optimization.stage` 3 |
| tensor degree | $t$ | `tensor_parallel_degree` | `--tensor-model-parallel-size` | tensor parallel size |
| pipeline depth | $p$ | `pipeline_parallel_degree` | `--pipeline-model-parallel-size` | pipeline configuration |
| context degree | $c$ | `context_parallel_degree` | `--context-parallel-size` | sequence parallel configuration |
| expert degree | $e$ | `expert_parallel_degree` | `--expert-model-parallel-size` | MoE expert parallel configuration |
| microbatch tokens | $b\_m$ | `microbatch_size` | `--micro-batch-size` | train micro batch size |
| pipeline schedule | `policy` | `pipeline_schedule` | `--pipeline-schedule` | schedule name |

Reading a recipe back into the cost model is four steps: multiply the five degrees and check the product equals the world size; check the divisibility conditions of the feasibility table against the model shape; derive the microbatch tokens from the global batch as $B / (k m a)$ and the tokens per GPU from the shape; and evaluate the axis cost functions with the request's link rows. The batch arithmetic is the step that most often disagrees with a recipe: a recipe that names a per-device batch of 16 sequences of 4,096 tokens, $k = 4$, $m = 8$ and $a = 2$ implicitly sets $B = 16 \times 4{,}096 \times 4 \times 8 \times 2 = 4{,}194{,}304$ tokens, twice the section's reference batch, and the comparison to another layout is only like for like after the global batch is pinned. `d2l.validate_config(cfg)` is the check in code:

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

The function is a necessary-condition checker, not a predictor: the memory line is the cost model's memory entry of the composition of the five sections, and the returned boolean is the feasibility verdict that the enumeration filters on. The lines are deliberately argument-free asserts with the constraint's name in the error, so that a rejected configuration reports which condition failed -- the named constraint the feasibility subsection requires.

The library landscape beyond these four is surveyed in [Section 39.6](37_chapter_appendix-tools-for-deep-learning.md#sec_training_systems); what matters for this section is that every library's launcher eventually builds the same named mesh, creates the groups on the matching axes, and passes the same five degrees to its parallelization plans. The recipe is a serialization of the mesh; a library that accepts a recipe and a library that accepts five command-line arguments are running the same grid, and the byte and memory entries of the model are functions of the grid, not of the spelling.

### Hierarchical Collectives on Multi-Node Topologies <a id="par-hierarchy" name="par-hierarchy"></a>

The sum over axes assumed that a collective's $\beta$ is the rate of one link, and on a multi-node cluster the all-reduce of an axis that spans nodes uses two rates at once. A hierarchical all-reduce replaces one flat ring over all $N = n g$ ranks -- $n$ nodes of $g$ GPUs -- by a reduce-scatter within each node, an all-reduce of the $g$ shards across the $n$ nodes, and an all-gather within each node. For a gradient of $M$ bytes the intra-node reduce-scatter moves $(g - 1)M/g$ bytes per rank on NVLink and the all-gather moves the same, while the inter-node all-reduce works on the $M/g$ shard and moves $2(n - 1)M/(n g)$ bytes per rank across the network; the total is

$$B\_{\text{hier}} = 2\frac{g - 1}{g} M + \frac{2(n - 1)}{n g} M,$$

which for $g = 8$, $n = 2$ is $1.75 M + 0.125 M = 1.875 M$, the same total as the flat ring's $2(N - 1)M / N = 1.875 M$. The totals are equal and the distributions are not. In a flat ring ordered node by node, the two edges that cross the node boundary carry every rank's chunk at some point in the 30 steps, so the ranks adjacent to those edges send $1.875 M$ each over the slow link and are the stragglers, while every other rank's traffic stays on NVLink; the hierarchical form gives every rank the same inter-node share $M/g = 0.125 M$ and spreads it over all $g$ network adapters, so the slow link carries a sixteenth of the tensor per rank instead of the whole thing twice. The cost model therefore charges the inter-node part at the NIC rate and the intra-node part at the NVLink rate: an axis that must cross nodes is not priced at one $\beta$ but at the alpha-beta composition of the two levels, which is the "hierarchical all-reduce of the hardware chapter" that the step-time model's $T\_{\text{exp}}$ refers to.

The same two-level reasoning applies to the other collectives. An all-to-all that spans nodes -- expert dispatch with a node-spanning expert group, or Ulysses with a node-spanning head group -- first exchanges within the node and then across the network, and its bisection demand is set by the fraction of the exchange that crosses; the node-limited routing of [Section 23.6](#sec_lm_expert_parallel) is precisely an attempt to lower that fraction before the exchange. Pipeline point-to-point messages are so small that they cross nodes at the latency rate with little bandwidth cost, which is why the pipeline axis is the one placed across the slowest boundary in the layouts of the previous section. Context-parallel rings have a neighbour pattern that can be mapped along a chain of nodes with one boundary hop, and their hierarchical form puts the ring's hops inside the node and the stage boundary crossing at the network. A fat-tree switch gives all-to-all axes a bisection bandwidth, while a rail-optimized topology gives the same bandwidth between corresponding GPUs of different nodes but not between arbitrary pairs, so a placement that puts the tensor or expert group across nodes on a rail-optimized cluster must either use the rail's matching rank pairs or pay the oversubscribed cross-rail path. The cost model's link rows are named after these link classes for that reason, and a placement is ranked only against the row of the topology that was actually allocated.

The hierarchical formula also bounds what a "flat" collective can be worth. Since the total bytes of the flat and hierarchical all-reduces are equal, the gain of the hierarchy is a bottleneck-relief effect, not a byte reduction: it moves the same volume off the slow link by using all the fast links in parallel. A cluster whose network has enough bisection bandwidth for the flat ring sees little difference; a cluster with a single slow link between two nodes sees the flat ring's boundary ranks dominate and the hierarchical form lift the limit. The notebook measures both on the committed two-node bundle and reports the per-rank exposed time, not only the step time, so that the bottleneck is identified as the boundary edge rather than as "the network".

### How the Choice Shifts with Model, Sequence and Cluster <a id="par-regimes" name="par-regimes"></a>

The layouts the chapter has examined are a few points in a space, and the ranking rule is more useful as a guide to how the best layout moves. Four regimes cover most training runs.

| regime | binding constraint | axis to grow first | check on the choice |
|---|---|---|---|
| dense model, short sequence, memory-bound | state per rank | data (FSDP) and tensor | tokens per GPU above $T\_f^\ast$; tensor group inside the node |
| dense model, long sequence | KV and attention work | context (ring across nodes, Ulysses inside) | $n/c$ above the ring threshold; parameter-gradient all-reduce over $c$ |
| mixture of experts, large total state | expert shards plus attention state | expert (inside the node), then FSDP or data | dispatch ratio on the link row; skew and capacity; node-limited routing across nodes |
| large cluster, weak scaling | critical batch and communication ratio | the axis whose knee is farthest away | critical batch of [Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size); critical token count of the gather and ring; MFU waterfall |

Two shifts cut across the table. When the global batch is small -- a fine-tuning run or a late stage of decay -- the pipeline's microbatch count is limited and its bubble is large, the ring's local block is short and its hops are exposed, and the tensor latency floor of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) is high; the small-batch job prefers the axes that scale with the batch (data parallelism's gradient reduction is once per step and overlapped) and avoids the per-layer axes whose latency does not shrink with tokens. When the cluster's interconnect is slow relative to the node's NVLink -- the usual case across nodes -- the ranking pushes every per-layer axis inside the node, accepts the bubble of the pipeline across nodes, and uses the hierarchical data-parallel reduction across the node boundary. The model's ranking at the two link rows already encodes this; the table says which row is likely to bind when the measured layout differs from the predicted one.

A worked shift makes the point. The recommended layout for Qwen3-8B on sixteen GPUs in the previous worked example had $t = 2$, $k = 4$, $p = 2$ and no context parallelism, with the tensor group inside the node. Raise the sequence from 4,096 to 65,536 tokens at the same batch and the key-value cache and the per-layer activations of the short-sequence layout grow sixteen-fold, past what the card holds; the context axis becomes the one to grow. Because the tensor group fits inside a node only while $t p c \le 8$ for a block of eight ranks, the same sixteen GPUs must take the factor for $c$ from the data-parallel degree: $(k, t, p, c) = (2, 2, 2, 2)$ keeps $t p c = 8$ with every tensor group inside a node, halves the key-value block per rank and leaves $n/c = 32{,}768$ tokens in the ring's local block, well above the threshold; its state rises from 8.2 to 16.4 GB per rank and the parameter-gradient reduction over the context group of two replaces the data-parallel reduction of four, at a similar order of bytes. Pushing further to $c = 4$ inside the node requires $t = 1$ or $p = 1$: $(2, 1, 2, 4)$ has no tensor all-reduce at all, state 32.8 GB per rank and a context-gradient reduction over four, so it fits only with activation checkpointing. The same sixteen GPUs therefore move from $(4, 2, 2, 1)$ to $(2, 2, 2, 2)$ and possibly to $(2, 1, 2, 4)$ as the sequence grows, and the crossover is where the context ring's exposed hops and gradient reduction drop below the data-parallel all-reduce and gather the short-sequence layout pays -- a calculation the cost model makes before the long run starts.

### Calibrating the Terms and Reading the Ranking's Ties <a id="par-calibration" name="par-calibration"></a>

The cost model's inputs are measured, not assumed, and each has a protocol. The GEMM efficiency $\eta$ is a table per shape from compute-only microbenchmarks of the model's matrix sizes, not a single number from a square matrix; the link rates $\beta$ and latencies $\alpha$ come from the alpha-beta fits of [Chapter 22](06_hardware.md#chap_lm_hardware) per message size; the overlap fraction is measured by running one collective inside a compute loop and comparing with the sequential sum, as in the sweep of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp); the pipeline costs $F\_r$, $B\_{i,r}$ and $W\_r$ are calibrated per stage on one node as [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel) describes; and the transparent bubble $b$ is read from the simulator on those costs. Each input carries a measured spread over repeats, and the spread is kept with the value in the calibration artifact. The model's step-time prediction is not a single number but an interval obtained by propagating the spreads: $\eta$, $\beta$ and the overlap fraction vary by their measured standard errors, and the terms they enter are perturbed together in a Monte Carlo of the formula. The predicted ranking reports the interval of each layout's step time and marks two layouts whose intervals overlap as a tie. That marking is the honest form of the ranking: the hand table's D and B differ by 0.03 in relative time, about two percent, which is smaller than the calibration's spread on the data-parallel overlap term and is reported as a tie to be broken by the measured run rather than by the model.

The Monte Carlo also explains which calibration errors matter for the ranking. A layout's step time is most sensitive to the inputs that enter its largest bar of the waterfall: for a tensor-heavy layout it is $\eta$ and the tensor link's $\beta$; for a data-heavy layout it is the overlap fraction and the FSDP gather threshold's $\beta$; for a pipeline-heavy layout it is the stage times and the bubble. Two layouts that differ in the axis whose input is uncertain are hard to separate; two that differ in an axis whose input is well measured are ranked with confidence. This is why the notebook's prediction table prints the sensitivity of each top layout's prediction to each calibration entry, and why the pre-registration records the calibration's spread before the two-node runs: a layout whose predicted score wins by less than the propagated spread is a tie, not a prediction, and the measured run resolves it. The distinction between a model disagreement and a measurement noise is then a named bar of the waterfall rather than a retuned coefficient.

A compact reference of the five sections' terms is useful when reading a new configuration. Each axis has one state formula, one byte formula, one ratio or threshold and one crossover; the composed model evaluates them on the shared degrees.

| axis | state contribution | bytes per rank per step | ratio or threshold | crossover |
|---|---|---|---|---|
| data (FSDP) | $16P/k$ | $\frac{k-1}{k}(b\_p P(1 + r) + b\_r P)$ | gather hidden above $T\_f^\ast$ | tokens per GPU $T\_f^\ast$ |
| tensor | $1/t$ of weights, activations | $8\frac{t-1}{t} b s d e$ per layer | $\rho\_{\text{TP}} = \frac{4}{3}(t-1)\frac{d e \eta F}{P\_L \beta}$ | $t$ from the link row |
| pipeline | $1/p$ of layers | $2 m b s d e$ per interior stage | bubble $(p-1)/(m+p-1)$ | microbatches $m$ and $F/\alpha$ |
| context | weights replicated; KV $/c$ | $2\frac{c-1}{c} n d\_{kv} e$ per layer (ring) | $n/c \ge \kappa \eta F e d\_{kv}/(2\beta d\_q)$ | local block $n/c$ |
| expert | $1/e$ of expert state | $4 n k d e\_b (e-1)/e$ per layer | $\rho\_{\text{EP}} = \frac{2 e\_b}{9}\frac{e-1}{e}\frac{\eta F}{f \beta}$ | dispersion and link row |

The table's second and fourth columns are the ones the composed ranking evaluates with the shared degrees substituted; the third column is where the links enter, and the last column names the quantity whose value decides whether the axis is hidden or exposed. A layout's total is the compute term plus the sum of the exposed parts of the ratios, multiplied by the recomputation factor and divided by the pipeline's $(1 - b)$; a reader who substitutes the five degrees and the link row can reproduce the notebook's ranking without running a single kernel.

### What the Notebook Measures <a id="par-notebook" name="par-notebook"></a>

The notebook asks two questions: does the cost model's ranking of Qwen3-8B's
layouts on two nodes agree with measurement, and does the measured MFU decompose
into the predicted factors? It calibrates on one node first and pre-registers
the calibration before the two-node runs exist: the GEMM-efficiency table per
shape (`lm-matmul-eff`), the overlap parameter from the sweep of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) and the
stage times from `lm-pp-calibration`. No parameter is tuned on the layouts it
judges.

The T0 part runs `d2l.enumerate_configs` for sixteen GPUs at the global batch of
$512 \times 4{,}096$ tokens and ranks the feasible layouts with
`d2l.ParallelCostModel.rank`, once with the NVSwitch link row and once with the
PCIe-pair row; it selects the top three, one layout predicted to be slow and one
layout that puts tensor parallelism across the node boundary as a control. The
committed two-node bundle (about one hour of allocation) runs the chosen layouts
with TorchTitan for eight-minute windows and records measured step time, MFU in
both conventions, `exposed_comm` and per-rank timelines. For each run the
waterfall takes $\eta$ from compute-only kernels, $b$ from the pipeline timeline
and $T\_{\text{exp}}$ from `exposed_comm`; the product must match the reported
MFU within 5%, and a larger gap is attributed to the unmodelled remainder by
name. An optional pass adds a four-node allocation and one $e = 16$ run of the
1.7B mixture, the one measured inter-node all-to-all point of 6.6. The reduced
T1 configuration runs the mesh and cost-model cells on CPU, a two-rank gloo mesh
test for group membership, and the GEMM-efficiency calibration on the build
box's single GPU as a method demonstration whose numbers are not used for A100
predictions.

The claims that survive the noise are four: the measured order of the top three
layouts is the predicted order; the predicted-slow layout is slower by at least
the predicted factor; step times fall within 15% of prediction; and the
cross-node tensor-parallel layout is slower by the factor the link ratio of
[Section 22.6](06_hardware.md#sec_lm_networks)
predicts. The residuals are published; a model that fits the cluster it was
measured on and nothing else is reported as overfit rather than as a result.

The protocol's order is what makes the claims falsifiable. The calibration commit is tagged before the two-node allocation starts and records the GEMM-efficiency table, the overlap parameter, the stage times and the link rows; the ranking of the 35 factorizations is written to a file by the T0 cells before any measured time exists; only then does the bundle run. The measured run reads its layout from the ranked file rather than choosing interactively, so a decision made after seeing a timing cannot leak into the prediction. Each run's waterfall uses the calibration's $\eta$ and the timeline's $b$ and `exposed_comm`, and the attribution of a residual above 5 percent to an unmodelled term is by the name list of the model's omissions, not by refitting a coefficient; the residual file is committed beside the prediction. The strong- and weak-scaling cells reuse the same calibration and vary only the batch or the GPU count, so the knee's location is predicted by the fitted thresholds rather than read off the measured curve; a disagreement of the knee's location by more than one configuration is reported as a model failure alongside the numerical residuals.

<!-- Figure slot: fig_lm_par_mesh_links: the five axes on two nodes' links, with the group of one GPU highlighted. -->
<!-- Figure slot: fig_lm_par_layout_rank: predicted against measured step time for the layouts run. -->
<!-- Figure slot: fig_lm_par_mfu_waterfall: MFU factors as bars per run. -->

### Summary <a id="summary-7" name="summary-7"></a>

- A configuration is a mesh over the data, tensor, pipeline, context and expert
  axes with world size $N = k t p c e$; a library recipe is that mesh written as
  a file.
- Placement by exposed volume follows the rearrangement inequality: the larger
  volume goes on the faster link, so the usual order (tensor innermost, then
  context, pipeline, data outermost) is an outcome and flips when the volumes
  say so.
- The count of ordered factorizations of $2^a$ into four factors is
  $\binom{a + 3}{3}$: $35$ for sixteen GPUs and $56$ for thirty-two.
- Feasibility checks memory per GPU from the five cost functions, the
  divisibility constraints (layers by $p$, heads by $t$ and Ulysses's $c$,
  experts by $e$, sequence by $c$) and the microbatch count; the global batch is
  fixed at $512 \times 4{,}096$ tokens for the comparison.
- The step-time model is
  $T\_{\text{step}} = \rho\_r \Phi / (N F \eta (1 - b)) + T\_{\text{exp}}$, with
  MFU the product of the GEMM, pipeline, recomputation and communication
  factors; conventions must be printed with every number.
- Strong scaling shrinks each device's share until the gather threshold is
  crossed; weak scaling grows the batch; the largest useful GPU count follows
  from the critical batch.
- The notebook pre-registers a one-node calibration, predicts the order of the
  layouts before the two-node runs, and checks the MFU waterfall within 5% and
  step times within 15%.
- The axes couple through the mesh strides (a group fits a node when its stride times its size stays inside the block), through the state division $16P\_{\text{expert}}/(ktpe) + 16P\_{\text{attn}}/(ktp)$ with context parallelism excluded from the state, through the microbatch tokens $B/(k m a)$ and through the shared link bandwidth.
- On sixteen GPUs the 35 factorizations reduce by pipeline, Ulysses-head and memory checks to a small table; the hand ranking $(4,2,2,1)$, $(2,4,2,1)$, $(2,2,2,2)$ and the cross-node control $(1,8,2,1)$ shows the double-ring layout winning by a margin within calibration noise and the cross-node tensor layout losing by the link ratio.
- The exposed time is a sum of the four per-axis ratios plus the pipeline latency, checked by differencing runs with each axis at degree one; strong scaling hits a knee on each axis, weak scaling is bounded by the critical batch.
- The hierarchical all-reduce moves the same bytes as the flat ring, $2(g-1)M/g + 2(n-1)M/(ng) = 2(N-1)M/N$, but spreads the inter-node share over $g$ links so the boundary ranks are not stragglers.
- The recipe's fields map one-to-one to the five degrees and the batch arithmetic $B/(k m a)$; `d2l.validate_config` checks the necessary conditions with named assertions.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **(derive) Memory of a composed layout.** Derive the memory per GPU for the
   layout data parallel 2, tensor parallel 4, pipeline parallel 2 of Qwen3-8B,
   term by term from the formulas of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp), [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) and [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel).
1. **(derive) Largest useful GPU count.** At a fixed global batch of two
   million tokens, derive the largest GPU count that keeps the FSDP gather
   overlapped for three choices of $(t, p, c)$, using the threshold of 6.2.
1. **(measure) Strong scaling.** Measure step time from eight to sixteen GPUs at
   the fixed global batch, and mark where the best layout's MFU falls and which
   axis accounts for the fall.
1. **(measure) Hierarchical against flat sharding.** Measure bytes per rank per
   step for hierarchical sharding across two nodes against flat sharding, and
   compare with the collectives' formulas.
1. **(check) A fifth axis in the count.** Derive the number of ordered
   factorizations of $2^a$ into five factors and check it with
   `d2l.enumerate_configs` without constraints.
1. **(open) Expert parallelism in the ranking.** Add an $e = 16$ run of the
   1.7B mixture and re-rank the layouts; say which term of the model moves.
1. **(open) A TorchTitan recipe.** Write the TorchTitan recipe for the top
   layout and compare its MFU convention with the book's on the same tokens.
1. **(derive) Strides and node blocks.** For a mesh of shape $(k, t, p, c, e) = (2, 2, 2, 2, 1)$ on two nodes of eight GPUs in the book's order, compute every axis's stride and group span, and decide which groups cross the node boundary. Repeat with the tensor and context axes swapped and say which placement the rearrangement inequality prefers for the volumes of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) and [Section 23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel) at 64k tokens.
1. **(derive) The hierarchical all-reduce.** Derive $B\_{\text{hier}} = 2(g-1)M/g + 2(n-1)M/(ng)$ for $n = 2$ nodes of $g = 8$ GPUs, and compute the per-rank inter-node share for the flat ring ordered node by node and for a flat ring that interleaves the nodes. Which ordering is better on a rail-optimized cluster and why?
1. **(derive) Batch arithmetic.** A recipe gives device batch 16 sequences of 4,096 tokens, $k = 4$, $m = 8$, $a = 2$. Compute the global batch in tokens, the microbatch tokens per replica and the tokens per GPU, and compare with the section's reference batch. Which degree would you change to restore the reference batch without changing the GPU count?
1. **(measure) The waterfall's sum.** Run one layout at two degrees of $t$ and at two degrees of $c$, difference the step times to estimate each axis's exposed ratio, sum the measured ratios, and compare with the measured total exposure. Attribute the residual to overlapping intervals or shared link bandwidth.
1. **(check) A rejected layout.** Pick one of the 35 factorizations rejected by the memory check on the 40 GB card and compute its per-term memory from the five sections. Then show which single-block change -- checkpointing, FSDP degree or context degree -- brings it under the limit.
1. **(open) The knee under strong scaling.** At the fixed global batch of two million tokens, predict by the cost model the GPU count at which the best layout's MFU begins to fall, run the two configurations on either side of the predicted knee, and report whether the knee moves by more than one configuration when the link row changes from NVLink to the PCIe pair.
