# Parallelism Beyond One Node — Part 2 of 4

Part 2 of 4 of [Parallelism Beyond One Node](07_parallelism.md).

## Pipeline Parallelism <a id="sec_lm_pipeline_parallel" name="sec_lm_pipeline_parallel"></a>

[Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise) cut a
small model in two, left one half on each of two GPUs, and counted the bytes that
crossed the cut: one microbatch's activations going forward and its gradient coming
back. [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) cut in the other
direction, splitting every weight matrix so that each rank still runs every layer.
Pipeline parallelism keeps the layers whole, as the exercise did, and orders them
into $p$ stages, one stage per device. No weight is shared and no collective runs
inside a layer; the only traffic is each microbatch's activations between adjacent
stages and its gradients on the way back.

Take four stages and one batch. Stage 0 runs, then stage 1, then stage 2, then
stage 3, and three of the four GPUs idle at every moment; the step is four
forward passes and four backward passes in a row. Cut the batch into eight
microbatches, and the picture changes. As soon as stage 0 finishes microbatch 0
and sends it to stage 1, stage 0 starts microbatch 1 while stage 1 works on
microbatch 0. The pipeline fills, runs with every stage busy for a while, and
drains. Even then a device waits at the start while the work arrives and at the
end while the last backward passes finish, and the amount of that waiting is the
quantity every schedule in this section rearranges.

A pipeline's cost is its bubble: the time a device spends waiting for work that
its neighbours carry. Cutting a model into stages buys memory: each stage holds
$1/p$ of the weights, gradients and optimizer state, so a model that fits no
single card can fit a node. What it costs is idle time and the activations held
between a forward pass and its backward. The sections below give the schedules
in order of increasing machinery, keep track of what each holds in memory while
it waits, and end with a simulator and a point-to-point executor that a reader
can run on CPU ranks.

### Stages, Microbatches and the Bubble <a id="pp-bubble" name="pp-bubble"></a>

Write $p$ for the number of stages, $m$ for the number of microbatches, and $r$
for a stage's index from 0 to $p - 1$. Each stage owns a slice of the model's
blocks; at its boundaries it receives an activation tensor and returns one, and a
microbatch is a slice of the global batch: $b$ sequences of $s$ tokens each over a
residual stream of width $d$, in $e$ bytes per element, so one boundary message is
$b s d e$ bytes. Let $F$ be the time one microbatch's forward pass takes on one
stage and $B$ its backward pass, first with every stage equal. A device's useful
work is then $m(F + B)$ per step. Everything it spends beyond that is waiting: at
the start of the step for the first microbatch to arrive from the stage before it
(the fill), at the end for the last gradients to travel back (the drain), and in
any gap its schedule cannot fill.

GPipe is the simplest schedule: every stage runs all $m$ forward passes before any
stage runs a backward pass. Stage 0 sends each microbatch to stage 1 as it
finishes; each stage does the same, so the last forward on the last stage ends at
time $(m + p - 1)F$. The backward pass then starts at the last stage and travels
back stage by stage, so the last backward on the first stage ends $(m + p - 1)B$
later. The step therefore takes

$$T\_{\text{pipe}} = (m + p - 1)(F + B),$$

each device is idle for $(p - 1)(F + B)$, and the fraction of the step that is
bubble is

$$\text{bubble} = \frac{p - 1}{m + p - 1}.$$

Two checks make the formula concrete. With $p = 4$ and $m = 1$ the fraction is
$3/4$, which is the opening picture: one stage computes and three wait. With
$p = 4$ and $m = 8$ it is $3/11$; and with $F = 1$ and $B = 2$, the simulator's
makespans are 33, 57 and 69 time units for $(p, m)$ equal to $(4, 8)$,
$(4, 16)$ and $(8, 16)$, each the closed form. Two regimes are visible from the
formula. When $m < p$, some stages have no microbatch to work on for part of the
step and the bubble stays at least one half. When $m$ is large the fraction falls like
$(p - 1)/m$ but never reaches zero, and every microbatch adds its own boundary
hand-off and kernel launches. The hand-off also carries the link's fixed latency
$\alpha$ ([Section 22.5](06_hardware.md#sec_lm_server_paths)); when $F$
is not much larger than $\alpha$, the latency and not $F$ sets the pace, and the
simulator takes a fixed-latency term $\alpha$ per message. A pipeline combined with the sharded
state of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) pays one more
per-microbatch cost: each microbatch's forward re-gathers the stage's weights.

The same number read the other way is the pipeline's efficiency: of the step,
the fraction $m/(m + p - 1)$ is useful work on each device. It is $1/2$ at $m = p - 1$, approaches
$2/3$ at $m = 2p$ and $10/11$ at $m = 10p$; spending an extra microbatch buys a percent of
bubble for a while, then less and less, so the schedule is drawn for the
microbatches the batch can supply.

At a fixed batch the microbatch count has a cost the bubble formula does not
show. Split a stage's forward time into a fixed part $c\_0$ (kernel launches, the
hand-off latency) and a part proportional to the microbatch's tokens: $F(b) = c\_0 + f b$ with
$b = B/m$, and take the backward alike. The step time is then $(m + p - 1)(c + c'/m)$ for constants $c$
and $c'$, and its derivative vanishes at

$$m^\ast = \sqrt{\frac{(p - 1) c'}{c}},$$

so the best microbatch count grows with the square root of the fixed cost
relative to the per-token cost, provided $m \ge p$. The sweep over $m$ at fixed
batch in the simulator is the measured version of this rule.

The formulas above are special cases of a longest-path calculation on the dependency graph. For each microbatch $j \in \\{0, \ldots, m-1\\}$ and stage $r \in \\{0, \ldots, p-1\\}$ the forward pass is a node $F(j, r)$ of duration $F\_r$, and it can start when two predecessors finish: the forward of microbatch $j-1$ on the same stage, because the stage runs its forwards in order, and the forward of microbatch $j$ on stage $r-1$, because the activation arrives from the previous stage. The completion time of the node is the maximum of its predecessors' completion times plus its own duration,

$$C\_F(j, r) = \max\left(C\_F(j-1, r),\ C\_F(j, r-1)\right) + F\_r + \alpha,$$

with $C\_F(-1, \cdot) = C\_F(\cdot, -1) = 0$ and the hand-off latency $\alpha$ charged per stage boundary. For equal stages the recurrence has the closed solution $C\_F(j, r) = (j + r + 1) F$ when $\alpha = 0$, so the last forward finishes at $(m + p - 1) F$; the backward pass is the mirror recurrence starting from $C\_F(m-1, p-1)$ and gives $(m + p - 1)(F + B)$ for both GPipe and 1F1B. The recurrence is also the right way to think about unequal stages, where no closed form exists but the same two-predecessor rule gives an exact makespan in $O(mp)$ time; the simulator is that loop with the backward nodes added, and the critical path it traces is the chain of actions that sets the step time.

The latency term $\alpha$ enters twice in the equal-stage formula: once on the fill, along the $p-1$ boundaries that the first microbatch's forward crosses, and once on the drain, along the $p-1$ boundaries its backward crosses, so the makespan with per-message latency is approximately

$$T\_{\text{pipe}} \approx (m + p - 1)(F + B) + 2(p - 1)\alpha.$$

For large $m$ the latency is a fixed cost independent of the microbatch count and disappears in the bubble fraction; for $m$ small or $F$ close to $\alpha$ it is a visible part of the step. The ratio $F/\alpha$ is the pipeline's own analogue of the message-size crossover in the latency floor of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel): below it, no schedule can hide the hand-off, because a stage's work is shorter than the time its neighbours need to hand it the next activation. The recurrence makes the point precisely: at every boundary the successor starts at the maximum of a compute completion and a send completion, and when the send completion is the later one the boundary adds $\alpha$ to the critical path regardless of how the schedule orders the microbatches.

At a fixed global batch, the memory and the bubble pull in opposite directions. GPipe holds the activations of all $m$ microbatches, a total proportional to $m \cdot (N/m) = N$ tokens, independent of the split; 1F1B holds at most $p - r$ microbatches, so its peak on stage $r$ is proportional to $(p - r) \cdot N/m$ tokens and falls as $m$ grows. A larger microbatch count at fixed batch therefore improves the bubble fraction and shrinks 1F1B's peak activation memory, and its costs are the fixed per-microbatch overhead and the latency of more boundary messages, which produce the optimum $m^\ast$ above. The memory limit of a card usually sets the largest $m$ that fits, and the calibrated fixed cost sets the smallest that is fast.

### GPipe and 1F1B <a id="pp-schedules" name="pp-schedules"></a>

GPipe's difficulty is memory. Its all-forwards-then-all-backwards order keeps the
saved activations of all $m$ microbatches on every stage until the backward pass
reaches them. The 1F1B schedule (one forward, one backward) begins the backward as
soon as a microbatch's gradient can arrive. Its restriction is that a stage does
not run a backward before its warm-up is over: stage $r$ runs
$\min(m, p - r - 1)$ forwards first, then alternates one forward and one backward
in each slot, and finishes the backwards still owed. The last stage has no
warm-up; the first has the longest. The opening of $m = 8$ microbatches on four
stages fills stage $r$'s warm-up with 3, 2, 1 and 0 forwards respectively.

The two schedules share the bubble. A backward for microbatch $j$ on stage $r$
cannot start before the backward of microbatch $j$ on stage $r + 1$, which cannot
start before the last forward on stage $p - 1$, and the last forward on stage
$p - 1$ cannot start before the first stage has finished all $m$ forwards. The
same chain bounds both schedules, so for equal per-stage $F$ and $B$ both have the
makespan $(m + p - 1)(F + B)$, the idle time $(p - 1)(F + B)$ per device, and the
bubble fraction $(p - 1)/(m + p - 1)$. What 1F1B changes is activation residency.
GPipe holds $m$ microbatches' saved activations on each stage; stage $r$ of 1F1B
holds at most $p - r$ microbatches' worth (its warm-up forwards plus the one in
steady state). With $a$ bytes of saved activations per microbatch per stage, the
peak falls from $m a$ to $p - r$ times $a$, and on the first stage at $p = 4$,
$m = 8$ from $8a$ to $4a$. So the frequently repeated claim that 1F1B has a
smaller bubble than GPipe is false; it has a smaller memory, at the same step
time. [Activation Checkpointing](19_chapter_computational-performance.md#subsec_mp-checkpointing)
composes with both: recomputation lowers $a$ at the price of one extra forward
pass per stage and does not change the bubble.

| schedule | bubble (equal stages) | saved activations on stage $r$ | cost beyond compute |
|---|---|---|---|
| GPipe | $(p - 1)(F + B)$ | $m$ microbatches | none |
| 1F1B | $(p - 1)(F + B)$ | at most $p - r$ microbatches | none |
| interleaved, $v$ chunks | about $(p - 1)(F + B)/v$ | about $v$ times 1F1B | $v$ times the boundary messages |
| zero bubble | $(p - 1)(F + B\_i - W)$ as an envelope | at most $p - r$ | split backward, weight versions |

The warm-up count also gives the activation bound without a picture. Before
its first backward, stage $r$ has run $w\_r = \min(m, p - r - 1)$ forwards and holds their saved
activations; each backward releases one microbatch's activations and the next
forward adds one, so in steady state the count is $w\_r + 1 = p - r$ when $m \ge p - r - 1$. At $p = 4$ and $m = 8$
the warm-up counts are 3, 2, 1 and 0 and the peaks are 4, 3, 2 and 1
microbatches: the first stage holds four times the last, and it is the first
stage's peak, not the average, that sizes the memory plan. GPipe's count is
$m$ on every stage because no backward runs before all forwards are done.
Recomputing activations lowers both peaks by the fraction kept and changes
neither the schedule nor the bubble.

The action lists of the two schedules on four stages and eight microbatches show the difference directly. GPipe's first stage is eight forward actions followed by eight backward actions; 1F1B's is three forwards, then the alternating pairs $(F\_3, B\_0), (F\_4, B\_1), \ldots, (F\_7, B\_4)$, then the three owed backwards $B\_5, B\_6, B\_7$. The second stage is two forwards of warm-up, the pairs from $F\_2$ on, and two backwards at the end; the third has one forward of warm-up and one backward at the end; the last has no warm-up and begins its backward as soon as the first gradient reaches it. The counts of actions are the same in both schedules -- the same $m$ forwards and $m$ backwards per stage -- and only the ordering differs, which is why the makespan and the bubble are identical and the activation residency is not. A useful check when reading a library's schedule name is to count stage $r$'s warm-up forwards in its action list: the difference $\min(m, p - r - 1)$ identifies 1F1B, and a schedule with a different count is either interleaved or warm-up-heavy and carries the bubble of the longer one.

The memory difference has a number. Using the activation count of $34 b s d$ bytes per layer without sequence parallelism from [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel), a stage of nine Qwen3-8B blocks holds $9 \times 34 b s d$ bytes of saved activations per microbatch: at $b s = 256$ tokens and $d = 4{,}096$ that is $9 \times 34 \times 256 \times 4{,}096 = 321$ MB per microbatch. GPipe with $m = 8$ holds 2.57 GB of saved activations on every stage; with $m = 16$ it holds 5.13 GB. 1F1B holds four microbatches on the first stage, three on the second, two on the third and one on the last, 1.28 GB at the peak, and the sum over stages is smaller than GPipe's peak on one stage. Sequence parallelism divides the per-microbatch term by $t$ where tensor parallelism is present, and activation checkpointing divides it by the number of recomputed layers; both compose with 1F1B and with GPipe in the same way, and neither changes the schedules. The activation count is the number to watch when $m$ is chosen: `PipelineSim` returns the per-stage peak in microbatches, and the memory in bytes is that count times $a$.

### Pipelines in a Data-Parallel Job <a id="pp-data-parallel" name="pp-data-parallel"></a>

A pipeline of $p$ stages is one replica of the model, and a training job usually has more than one replica. Data parallelism is the outer axis: the world is laid out as a grid of $p$ stages by $k$ replicas, rank $(r, c)$ runs stage $r$ of replica $c$, and the pipeline group of replica $c$ is the ranks $\\{(0, c), \ldots, (p-1, c)\\}$ while the data-parallel group of stage $r$ is the ranks $\\{(r, 0), \ldots, (r, k-1)\\}$. The placement follows the mesh of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs): the pipeline axis is the one whose groups want point-to-point traffic across a slower link, and the data-parallel axis the one whose groups exchange a gradient-sized tensor once per step.

Each replica has its own $m$ microbatches of $N/k$ tokens, so the global batch is $m$ times the per-replica microbatch times $k$, and every replica runs the same schedule. In the backward pass, the gradients of a stage are reduced across the $k$ replicas before the optimizer steps, which is an all-reduce of the stage's gradient summed over its microbatches. Two orderings of that reduction are common. In the first, each replica accumulates gradients over its microbatches and performs one all-reduce of the stage's gradients at the end of the step, overlapped with the last backwards where the schedule allows; the volume is the ring all-reduce of [Ring Allreduce](19_chapter_computational-performance.md#subsec_mg-ring) of the stage's bf16 or fp32 gradients, once per step. In the second, the accumulation is sharded across the replicas with FSDP so that the reduce-scatter happens as each stage's last microbatch completes; the volume is the same and the persistent state falls by $1/k$ per rank, which is the composition with [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) that makes a large stage fit. The second ordering must keep the FSDP all-gathers of the weights in the same collective order on every replica, since each microbatch's forward re-gathers the stage's weights, and a replica that runs a different number of microbatches shifts the sequence on its process groups.

The grid has two degrees of freedom that the cost model of [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) compares: $p$ trades bubble and stage memory for stages, $k$ trades per-rank state for once-per-step all-reduce volume, and $t$ trades per-rank weights and activations for per-layer all-reduces inside the stage. A pipeline without data parallelism has no gradient collective at all and every rank holds $1/p$ of the model; a pipeline with $k$ replicas holds the same $1/p$ of the model per rank unless FSDP is applied, and pays the data-parallel all-reduce per stage per step. The total state per rank is $16P/(p k t)$ when all three axes shard the state, and the communication per rank per step is the sum of the pipeline's point-to-point messages, the data-parallel stage gradient reduction and the tensor-parallel all-reduces inside a layer. The product that fits the state is not free: each axis has its own bubble or ratio, and choosing which axis to grow is the subject of the composed-layout section.

### Interleaved Stages <a id="pp-interleaved" name="pp-interleaved"></a>

A device can own $v$ chunks of layers instead of one contiguous block. Chunk 0 of
every device forms one virtual pipeline, chunk 1 forms another, and so on. A
device runs the forward of chunk 0 for a microbatch, sends it to the next device's
chunk 0, and while that is in flight runs chunk 1 of another microbatch. The
pipeline now has $p v$ virtual stages on $p$ physical devices, and its bubble is
the bubble of a longer pipeline divided by the number of chunks that share each
device. For $m$ microbatches the bubble fraction falls from $(p - 1)/(m + p - 1)$
to about $(p - 1)/(v m + p - 1)$: with $p = 4$, $v = 2$ and $m = 8$ the closed
forms are $3/11$ and $3/19$, roughly half, and the ideal saving is a factor $v$.

The price is paid in two currencies. Every stage boundary is crossed once per
chunk per microbatch, so the messages multiply by $v$ and each one carries the
link's latency $\alpha$; and each chunk has activations in flight in its own virtual
pipeline, so the saved activations multiply, up to $v$ times the 1F1B figure.
Interleaving also appears to require the model's blocks to divide evenly among
chunks and stages. Megatron-LM's interleaved schedule assumes that even split;
Llama 3's flexible grouping drops the divisibility requirement by letting a stage
hold an uneven number of blocks and balancing the pipeline against measured
per-stage times instead.

The bubble formula follows from the same makespan argument with a smaller
stage. A chunk costs $(F + B)/v$ per microbatch on its device, and chunk $i$ of every
device forms a $p$-stage virtual pipeline with $m$ microbatches, whose bubble
is $(p - 1)(F + B)/v$. The device's total work is $v \cdot m (F + B)/v = m(F + B)$, so its time is that work plus one
virtual pipeline's bubble and the fraction is

$$\frac{(p - 1)(F + B)/v}{m(F + B) + (p - 1)(F + B)/v} = \frac{p - 1}{v m + p - 1},$$

the plain fraction with $m$ replaced by $v m$. The correspondence is exact only
if every chunk costs the same and every microbatch is present in every virtual
pipeline; a library that interleaves unequal chunks, or flushes one virtual
pipeline before the next leaves it, departs from the formula, and the Gantt
chart shows where.

In the Megatron-LM layout device $r$ owns chunks $r, r + p, \ldots, r + (v - 1)p$ of the $p v$ chunks,
numbered in layer order, so virtual pipeline $i$ is the chain of chunks $i p, \ldots, i p + p - 1$
with one chunk per device. The assignment is balanced as long as the chunks
are equal; for 36 blocks with $p = 4$ and $v = 2$ the eight chunks do not divide
evenly (4.5 blocks each), so the interleaved schedule needs either a shape
whose blocks divide or the uneven-chunk balancing of flexible grouping.
Changing the assignment moves layers between devices but does not change the
bubble, which depends only on $p$, $v$ and $m$.

The messages and the activation memory can be counted from the same correspondence. Each microbatch crosses every stage boundary once per chunk in the forward pass and once in the backward pass, so an interior device exchanges $2 v m b s d e$ bytes per step against $2 m b s d e$ for the single-chunk schedule; at $b s = 256$, $d = 4{,}096$, $e = 2$ and $v = 2$, $m = 8$, that is 67 MB per interior stage per step against 34 MB. The activation residency multiplies because each virtual pipeline holds its own in-flight microbatches: a natural bound is $v$ times the 1F1B figure, so on the first device with $p = 4$, $v = 2$ the peak can reach the equivalent of a longer warm-up rather than the four microbatches of plain 1F1B. The library's interleaved schedule keeps the peak close to 1F1B by interleaving the chunks within the physical device's action list rather than allowing all $v$ virtual pipelines to fill at once, which is why the measured peak in the notebook is compared with both the 1F1B count and its $v$-multiple. The closed-form bubble and the double-counted messages are exact for equal chunks; a library that flushes one virtual pipeline before starting another pays the plain bubble for each pipeline and loses the division by $v$.

The Gantt chart shows where an uneven split departs from the formula. With 36 blocks, $p = 4$ and $v = 2$ the eight chunks cannot be equal; a natural assignment gives 5 blocks to four chunks and 4 to the other four, and the virtual pipelines with 5-block chunks run $25\\%$ slower than those with 4-block chunks. The device whose chunk is slow waits on its neighbour's slow chunk in the same virtual pipeline, so the makespan is set by the slowest chunk and the bubble formula with equal $F/v$ underestimates it. Llama 3's flexible grouping solves the same problem on the layer axis by assigning whole blocks to stages until the calibrated time is balanced rather than insisting on a block count that divides by $p$; the interleaved schedule solves it on the chunk axis when the number of blocks has enough divisors or when chunks are allowed different sizes.

### Zero-Bubble and Bidirectional Schedules <a id="pp-zero-bubble" name="pp-zero-bubble"></a>

A layer's backward pass is two products with different destinations. The gradient
with respect to the input, of time $B\_i$, must be sent to the previous stage; the
gradient with respect to the weights, of time $W$, stays on the stage and feeds
the optimizer. A schedule that treats them as one block of length $B = B\_i + W$
makes the previous stage wait for the weight-gradient work it does not need. The
zero-bubble schedule splits the backward and runs the weight-gradient half in the
slots that would otherwise be idle, sending only the input-gradient half back.

When the idle slots are long enough to hold the weight-gradient work (the
motivating case is $F = B\_i = W = 1$, so $B = 2$), the idle time per device falls
from $(p - 1)(F + B)$ to

$$(p - 1)(F + B\_i - W),$$

which at unit costs is $p - 1$ against $3(p - 1)$ without the split: for $p = 4$
and $m = 8$, a makespan of 27 against 33. That expression is a lower envelope,
not a law. When the slots and the weight-gradient work do not line up, the
schedule cannot pack them and the simulator is authoritative; at
$(F, B\_i, W) = (1, 1.2, 0.8)$, the exercise shows the expression and the
simulator disagreeing and reads the simulator's schedule to see why. The saving
has a bookkeeping price: a weight gradient computed several slots late belongs to
an older version of the weights than the activations in flight, so the schedule
must track weight versions (PipeDream's contribution), and the optimizer step
waits for the last $W$. PyTorch's `torch.distributed.pipelining` ships the split
backward as `ScheduleZBVZeroBubble` and its interleaved form as
`ScheduleInterleavedZeroBubble`, not as a literal ZB-H1 policy; the notebook maps
each library name to the policy it implements in a table.

A bidirectional schedule goes further with the same observation that a device can
work while its neighbour waits. DualPipe keeps two streams of microbatches moving
in opposite directions through the stage chain: the forward pass of one stream
fills the backward slot of the other, and the two streams meet in the middle.
DeepSeek-V3 uses it with a chunked pipeline at scale and reports a smaller bubble
and overlap of communication with computation. It needs the stage's weights and
two directions of activation buffers alive at once, and like the zero-bubble
schedule it buys its overlap with weight-version bookkeeping. This section
describes it and does not simulate it; the bidirectional variant is an exercise.

The split is worth what an idle slot can hold. If the weight-gradient work $W$
fits in the gaps, the saved idle work per device is $(p - 1)(F + B) - (p - 1)(F + B\_i - W) = 2(p - 1)W$, a fixed amount while
the stage's work $m(F + B)$ grows with $m$; so the split pays at small $m$, where the
bubble is large, and stops paying once $m$ is large enough that the idle slots
are too short to hold $W$. If $W$ is larger than the gaps, the excess follows
the last backward and the envelope is only a lower bound on what a
dependency-respecting schedule reaches.

The bookkeeping of the envelope is worth separating from its arithmetic. The schedule that attains $(p - 1)(F + B\_i - W)$ has to keep the fill and the drain short by sending each input gradient immediately, which means the backward of a microbatch is cut into a $B\_i$ part that travels and a $W$ part that waits; a stage therefore holds saved activations for the microbatches whose weight gradient is still owed, as well as for those in flight, and its peak residency is larger than 1F1B's even though its bubble is smaller. The weight-gradient work that is deferred belongs to the weights that the microbatch's forward used; in a synchronous schedule the weights do not change during a step and the association is automatic, while an asynchronous variant that steps the optimizer before all deferred work finishes needs a version tag on every saved activation, the PipeDream mechanism the introduction to this subsection named. The notebook's table of library schedule names, the simulator's action list and the measured peak together make the trade visible: the zero-bubble schedule wins when $m$ is small and $W$ is a sizeable fraction of $B$, and its memory and version tag cost is the price of that win.

A necessary condition for the split to pay is that the deferred weight work fit in the idle time the unsplit schedule would spend: the whole device owes $m W$ of weight-gradient work per step, and the unsplit idle time is $(p - 1)(F + B)$, so $m W \le (p - 1)(F + B)$ is needed, or $m \le (p - 1)(F + B)/W$. At $F = B\_i = W = 1$ and $p = 4$ the bound is $m \le 9$, and the motivating $m = 8$ sits just inside it. The bound is necessary and not sufficient: the idle slots are not a contiguous pool, and whether the deferred work can be packed into them depends on which slots are free, which is what the exercise at $(F, B\_i, W) = (1, 1.2, 0.8)$ shows the envelope missing.

### Weighing the Stages <a id="pp-balance" name="pp-balance"></a>

Until now every stage has had the same $F$ and $B$. A real model's stages do not.
The first stage holds the embedding table, whose lookup costs memory traffic but no
matrix product; the last stage holds the output head and the loss. The head's
matrix product over a vocabulary of $V$ entries and width $d$ costs $2 V d$ FLOPs
per token. For Qwen3-8B, $V = 151{,}936$, $d = 4{,}096$ and one transformer block
holds $P\_L = 193$ million parameters, so the head's forward product alone is
$V d / P\_L = 3.2$ times the $2 P\_L$ forward FLOPs of a block, and its backward
doubles that. A split into four equal stages of nine blocks therefore leaves the
last stage about three blocks' worth of compute heavier than the others; equal
block counts make the head stage the bottleneck, not the balanced choice. The embedding adds
its own memory and lookup time on the first stage, though little arithmetic.

`d2l.pp_costs` and `d2l.balance_stages` replace the equal-count rule. The notebook
calibrates each stage's $F\_r$, $B\_{i,r}$ and $W\_r$ once on the node and commits
them to `lm-pp-calibration`; `balance_stages` uses those costs to choose how many
blocks each stage takes so that the slowest stage's time is as small as it can be.
It can move a block from the head stage to an interior one, and, like Llama 3's
flexible grouping, it does not need the layer count divisible by $p$. The notebook
compares the resulting partition against the naive 9/9/9/9 split for the head
stage. Pipeline parallelism sits beside tensor parallelism as the other axis that
cuts a model: the ratio $\rho\_{\text{TP}}$ of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel)
is fixed by width, degree and link and does not depend on tokens, whereas the
bubble here depends on the microbatch count and disappears only as $m$ grows. A
stage boundary carries activations, not weights, so pipeline parallelism is the
cheaper axis to take across a slow link; composing the axes and placing them on a
topology is the subject of [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism).

The block count reads as a partition. A block's forward is $2 P\_L$ FLOPs per token
and its forward plus backward $4 P\_L$; the head's are $2 V d$ and $4 V d$, so the head
adds $V d / P\_L$ block-equivalents to the stage that carries it, 3.22 for Qwen3-8B. An
equal 9/9/9/9 split therefore loads the last stage with $9 + 3.22 = 12.22$ block-equivalents
against nine on the others, a third of the step lost at the pipeline's end.
Moving one block from the last stage to the first gives 10, 9, 9 and
$8 + 3.22 = 11.22$; moving another to the next-lightest stage gives 10, 10, 9 and
$7 + 3.22 = 10.22$, within 4 percent of the continuous lower bound $39.22/4 = 9.81$.
The balanced integer partition is found by moving blocks from the heaviest stage to the
lightest until no move lowers the maximum, the discrete form of
`d2l.balance_stages`; the embedding on the first stage adds memory and lookup time
rather than FLOPs and joins the same loop once its cost is included.

Memory puts a second weight on the same partition, and it is not proportional to FLOPs. Each parameter costs 16 bytes of training state in the convention of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp), so a stage's state is 16 bytes times its parameters: an interior stage of nine Qwen3-8B blocks holds $9 \times 193 = 1.74$ billion parameters, 27.8 GB of state, while the last stage of the equal split holds the same nine blocks plus the $151{,}936 \times 4{,}096 = 622$ million head parameters, 37.7 GB, and the first holds the embedding of the same 622 million, another 37.7 GB. On a 40 GB card the equal split does not leave room for activations on either end stage. Moving blocks off the end stages balances memory as well as time: 10, 10, 9 and $7 + \text{head}$ gives the first stage 1.93 billion parameters (30.9 GB), each interior nine blocks (27.8 GB) and the last 1.97 billion (31.6 GB), all of which leave headroom. A partition that balances time but ignores the head and embedding parameters is not a usable pipeline, and `d2l.balance_stages` takes both the FLOP cost and the parameter count because the two can disagree.

The two ends also differ in what they compute. The embedding is a lookup: its FLOPs are negligible, its arithmetic is the memory read of the rows it gathers, and on a first stage with a vocabulary-parallel or sharded embedding its memory can be divided. The head's matrix product is the $3.22$ block-equivalents and it is sensitive to how the logits are computed: a chunked cross-entropy bounds the saved logits, and a vocabulary-parallel head of degree $t$ divides the head's parameters and FLOPs by $t$ and puts its all-reduce inside the last stage rather than at the pipeline boundary. With tensor parallelism of degree $t$ inside every stage, the per-stage FLOPs and states divide by $t$ and the block-equivalent ratio $V d / P\_L$ is unchanged, because both the head's and the block's arithmetic divide by the same $t$: the imbalance is a property of the model's shape, and only moving blocks or splitting the head moves it.

### A Worked Step: Four Stages at Batch 4,096 <a id="pp-worked" name="pp-worked"></a>

A single numerical example draws the terms together. Take Qwen3-8B on $p = 4$ stages with a per-replica batch of 4,096 tokens split into $m = 8$ microbatches of 512 tokens, an achieved rate $\eta F = 200$ TFLOP/s, and the balanced 10/10/9/7 partition that puts the embedding on the first stage and the head on the last. A block's forward pass on a microbatch is $2 P\_L T\_{\text{mb}} = 2 \times 193 \times 10^6 \times 512 = 1.98 \times 10^{11}$ FLOPs, so at 200 TFLOP/s one block costs 0.99 ms; a stage of $n$ block-equivalents has $F = 0.99 n$ ms and, with the backward twice the forward, $B = 1.98 n$ ms.

| stage | block-equivalents $n$ | $F$ (ms) | $B$ (ms) | state (GB) | saved activations per microbatch (MB) |
|---|---|---|---|---|---|
| 0 (embedding + 10 blocks) | 10 | 9.9 | 19.8 | 30.9 | 713 |
| 1 (10 blocks) | 10 | 9.9 | 19.8 | 30.9 | 713 |
| 2 (9 blocks) | 9 | 8.9 | 17.8 | 27.8 | 642 |
| 3 (7 blocks + head) | 10.22 | 10.1 | 20.2 | 31.6 | $7 \times 642 / 9 = 499$ |

The four stages now cost within about 5 percent of one another. Taking the average $F = 9.7$ ms and $B = 19.4$ ms, the equal-stage formula gives a step time $T\_{\text{step}} = (m + p - 1)(F + B) = 11 \times 29.1 = 320$ ms; the useful work is $m(F + B) = 233$ ms per device and the bubble is the remaining 87 ms, the fraction $3/11 = 27$ percent. The simulator with the per-stage calibration returns a slightly different number, because the stage times are not quite equal and the head stage sets the end of the chain; the closed form is the estimate, and the simulator is the predictor the notebook checks. The throughput is $4{,}096 / 0.320 = 12{,}800$ tokens per second for the pipeline; one GPU at the same achieved rate could run the whole model at $2 \times 10^{14}/(6 \times 7.57 \times 10^9) = 4{,}400$ tokens per second (the 7.57 billion count excludes the embedding lookup, which has no matrix product), so four GPUs bubble-free would give 17,600 tokens per second and the pipeline keeps 12,800 of them, the 73 percent the $m/(m + p - 1)$ factor predicts.

The memory column subtracts from the time column in importance. Using the $34 b s d$ activation count per layer from [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel), one microbatch on a ten-block stage holds $10 \times 34 \times 512 \times 4{,}096 = 713$ MB, so GPipe with $m = 8$ holds 5.7 GB of saved activations on the first stage and 1F1B holds four microbatches there, 2.85 GB, falling to one microbatch or less on the last stage. The state column is 30.9 GB on the first two stages and 31.6 GB on the head stage; adding 1F1B's activation peak gives about 34 GB on a 40 GB card, so the partition fits with little room for the logits, which the chunked loss keeps at a few hundred megabytes (the 10 bytes per logit entry of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) over a 512-token microbatch is 0.78 GB unchunked). Activation checkpointing lowers the 2.85 GB to the 160 MB peak of four in-flight microbatches of ten saved block inputs ($2 T\_{\text{mb}} d = 4$ MiB per block, 40 MB per microbatch), and the run has the room to use a larger $m$ or a larger microbatch.

The bytes are the smallest term of the three. One boundary message is $T\_{\text{mb}} d e = 512 \times 4{,}096 \times 2 = 4$ MiB, and an interior stage exchanges $2 m$ of them per step, 64 MiB in 320 ms, about 0.2 GB/s. On the node's NVLink that is a thousandth of the link; even on a network card of 15 GB/s it is under two percent of the link, which is the quantitative form of the claim that pipeline parallelism is the axis to take across a slow link. Compare with tensor parallelism of degree 8 on the same batch: its four all-reduces per layer move $8(t-1)/t \cdot T d e$ bytes per rank per layer, and over 36 layers that is 8.4 GB per step per rank against the pipeline's 64 MiB per interior stage, a ratio of more than a hundred. Tensor parallelism pays per layer and per rank; pipeline parallelism pays per stage boundary and per microbatch.

The latency term is smaller still on this configuration: $2(p - 1)\alpha$ with $\alpha = 10\\,\mu\text{s}$ is 60 microseconds against 320 milliseconds. The picture changes when $F$ falls with the microbatch size: at a microbatch of one token the per-block forward is 2 microseconds, and a stage's $F$ of about 20 microseconds is comparable to the hand-off latency; the same 4,096-token batch split into 4,096 microbatches would be latency-bound, exactly as the $F/\alpha$ ratio of the bubble subsection predicts. The simulator's parameter sweep over $m$ crosses that regime, and the notebook's measured bubble versus $m$ is the check.

### A Schedule Simulator and an Executor <a id="pp-simulator" name="pp-simulator"></a>

The schedules above are discrete-event objects, and the book writes them in a few
lines of code. `d2l.pipeline_schedule(policy, p, m, v)` takes a policy in
{`gpipe`, `1f1b`, `interleaved`, `zero_bubble`}, the stage count, the microbatch
count and the chunk count, and returns each stage's ordered list of actions
`("F", j)` and `("B", j)`; `d2l.PipelineSim` takes the same policy with per-stage
costs from `d2l.pp_costs` and returns the makespan, the bubble fraction and the
per-stage peak activation count, and `d2l.plot_gantt` draws the timeline with the
bubble shaded. With equal costs $F = 1$ and $B = 2$, the simulator's makespans
are exactly the closed forms above; with stored calibration it is the predictor
the notebook compares measurements against.

`d2l.PipelineRunner` executes the same action lists on $p$ ranks over gloo or
NCCL. Each rank posts a non-blocking receive for the activation of the next
microbatch it will run, runs the stage's forward or backward for the action,
and posts a non-blocking send to the adjacent stage; the action plan is the
simulator's, so a golden-schedule test can compare the batch composition in every
slot of the live run with the simulator's. The scalar that matters is the loss
weight: microbatch $j$ carries $n\_j$ target tokens and its loss is multiplied by
$n\_j / \sum\_k n\_k$ before backward, so the sum of the microbatches' gradients is the
gradient of the full batch, including the unequal last microbatch.

```python
def send_recv_pair(src, dst, tensor):
    """Hand an activation forward or a gradient back along the stage chain."""
    if dist.get_rank() == src:
        dist.isend(tensor.contiguous(), dst=dst)
    elif dist.get_rank() == dst:
        buf = torch.empty_like(tensor)
        dist.irecv(buf, src=src)
        return buf

# microbatch j's loss stands for its share of the batch's tokens
weights = torch.tensor(n_tokens, dtype=torch.float64)
weights = weights / weights.sum()
```

On four gloo ranks in float64, `PipelineRunner` with GPipe and with 1F1B matches a
single-process full-batch reference in loss and in every parameter gradient within
$10^{-9}$, including an unequal last microbatch; `CommCounter` from
[Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) counts $2 m b s d e$
bytes per interior stage per step, one activation and one gradient of $b s d e$
bytes for each microbatch. Because `d2l.GPT` ties its embedding and head, the
oracle builds an untied four-layer stack from `d2l.TransformerBlock` and its
embedding and head modules.

The action lists are also the test oracle. The runner records, for each slot,
which microbatch each device ran; that record must equal the simulator's plan
before any loss is compared, so a reordered send or a missing backward shows
as a mismatch in the plan rather than as a wrong number at the end. The
invariants the generator enforces are: a microbatch's forwards visit the
stages in order 0 to $p - 1$; its backwards visit them in reverse order; a stage
runs a microbatch's forward before its backward; and no two actions of one
stage share a slot. GPipe's and 1F1B's plans differ only in the order of their
backward slots, so one golden-schedule test checks both against the same
rules.

### Point-to-Point Mechanics and Deadlock Freedom <a id="pp-p2p" name="pp-p2p"></a>

A point-to-point pipeline is a set of non-blocking sends and receives on the same process group, and three rules keep it deadlock-free. First, every rank posts the receive for a message before or concurrently with the peer's send: a blocking send can wait for the matching receive, and the executor posts `irecv` for the next activation before running the action that produces the message, waiting on the work only when the tensor is needed. Second, every message carries a tag that identifies the microbatch and the direction, because two microbatches of the same shape are indistinguishable to the transport; `isend` and `irecv` match by source, destination and tag, as [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) established, so a receive for microbatch $j$ cannot consume the activation of microbatch $j+1$. Third, a buffer is owned by the action that fills it until its send has completed: the executor keeps a `Work` handle per send and waits on it before reusing the buffer for the next microbatch, or allocates a separate buffer for each microbatch in flight. Reusing a buffer while the previous send is still reading it is the data race the completion wait prevents, and its symptom is a loss that drifts between runs rather than an error.

`dist.batch_isend_irecv` packages a list of `P2POp` objects into one call, which lets the runtime order opposite-direction pairs without the user having to reason about whether a send and a receive on the same pair of ranks deadlock when issued separately on one stream. The pattern for a stage that sends its activation forward and receives the next one from the previous stage is a list holding one `P2POp(dist.isend, act, tag=...)` and one `P2POp(dist.irecv, buf, tag=...)`; the returned works are waited on in the order the schedule needs. NCCL implements the point-to-point operations as copies on the same communicator, and the executor's numbers in the notebook come from a four-rank gloo run and from the T3 NCCL run; the two share the same action list and differ only in the transport.

The executor's volume follows from the action list. An interior stage sends $m$ forward messages of $b s d e$ bytes to the next stage and $m$ backward messages of the same size to the previous stage, $2 m b s d e$ bytes per step in each direction of its send; the first and last stages have one neighbour and exchange half of that. The latency of the messages adds to the critical path on the fill and the drain, about $2(p - 1)\alpha$ for equal stages, and the exposed time of a stage whose bytes match the formula but whose step time exceeds it by about that amount is latency-bound rather than bandwidth-bound -- the same diagnosis as the latency floor of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel). The sends can overlap with the stage's compute because they are posted before the next action; the profiler trace shows whether they do, because an overlapped send's event lies beside a compute event in the same interval and an exposed one lies in a gap.

The action plan and the live run are compared by the runner's slot record, not by the loss alone. A wrong tag or a buffer reuse shows first as a slot record in which a stage ran a different microbatch than the plan, and only later as a wrong loss; a missing wait on a send shows as a corrupted activation and a loss that changes between two runs with the same seed. The notebook records, for each slot, the microbatch index and the action kind from both the simulator and the runner, asserts equality before comparing any gradient, and asserts that the loss of two runs of the same configuration is bitwise equal under the same seed. Those two checks separate the schedule bugs from the numerical noise that the all-reduce order of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) introduces.

### What the Notebook Measures <a id="pp-notebook" name="pp-notebook"></a>

The notebook asks two questions: does the schedule simulator predict the step time
and the peak activation memory of a four-stage run of Qwen3-8B under the four
schedules within 10%, and do the point-to-point runs compute the same gradient as
one process? It has three parts.

The simulator part is T0 and runs on CPU: `d2l.pipeline_schedule(policy, p, m, v)`
for the four policies, the makespan, bubble and per-stage peak compared with the
closed forms exactly for equal unit costs (33, 57 and 69 for $F = 1$,
$B = 2$), and the Gantt charts. The oracle part runs `PipelineRunner` with GPipe
and 1F1B on four gloo ranks in float64 against the full-batch reference, on a
four-layer stack built from `d2l.TransformerBlock`, and compares loss and every
gradient within $10^{-9}$, with an unequal last microbatch included; the byte counter
is checked against $2 m b s d e$ per interior stage exactly.

The calibration and node part measures Qwen3-8B split into four stages of nine
blocks, records per-stage $F$, $B\_i$ and $W$ to `lm-pp-calibration`, and compares
`d2l.balance_stages` with the naive 9/9/9/9 split on the head stage. It then runs
`torch.distributed.pipelining` with `ScheduleGPipe`, `Schedule1F1B`,
`ScheduleInterleaved1F1B` and the zero-bubble schedule at $m$ in {4, 8, 16},
reads per-rank timelines from `rank_log`, and compares measured bubble and peak
memory with the simulator. Stage memory on a 40 GB card is tight, and the
fallback is sequence length 2,048; CUDA-event hooks add microseconds per action
and the calibration subtracts a measured constant for them. The reduced T1
configuration is four gloo ranks with sleep-calibrated stage costs ($F = 20$ ms,
$B = 40$ ms) for the timing check and the four-layer float64 stack for the
numerical check; the T0 cells run as they are.

The claims that survive the noise are three: the measured bubble is within 10% of
the simulator at each $m$; GPipe's peak activation memory exceeds 1F1B's by the
predicted factor; and the trimmed partition lowers the slowest stage's time by the
amount the calibration predicts. Everything else the notebook prints is a
diagnostic, shown so that a mismatch can be attributed to the schedule, the
calibration or the library.

Three protocol choices keep those claims comparable. The calibration runs each stage's forward and backward on synthetic activations before any schedule is timed, saves the per-stage $F_r$, $B\_{i,r}$ and $W_r$ with the message size they were measured at, and reuses them for all $m$ so that the simulator is not refitted per configuration. The memory column is read from `torch.cuda.max_memory_allocated()` after a warmup step and a reset, and it is the saved-activation part of the peak (the measured peak minus the same model's peak with an $m = 1$ step) that is compared with the $(p - r) a$ and $m a$ predictions, because the constant state and framework terms cancel in the difference and not in the peak. The bubble is computed from the per-rank timelines as the step time minus the longest stage's busy time, divided by the step time, rather than from the makespan of the first and last events, so that a stage that finishes early does not shrink the measured bubble. The reduced configuration replaces the CUDA-event calibration with sleep-calibrated stage costs of $F = 20$ ms and $B = 40$ ms on four CPU ranks; the ratios of those numbers are the same as the node's $F = 1$, $B = 2$ convention, so the same simulator comparisons hold at a different time scale.

<!-- Figure slot: fig_lm_par_pp_gantt: three schedules on four stages, the bubble shaded. -->
<!-- Figure slot: fig_lm_par_pp_memory: activations in flight per stage for GPipe and 1F1B. -->
<!-- Figure slot: fig_lm_par_pp_bubble: bubble against m for the four schedules, predicted and measured. -->

### Summary <a id="summary-4" name="summary-4"></a>

- Pipeline parallelism puts $p$ consecutive stages of a model on $p$ devices and
  cuts the batch into $m$ microbatches; its cost is the bubble, the time a device
  waits for work.
- With equal per-stage forward time $F$ and backward time $B$, GPipe's and 1F1B's
  makespan is $(m + p - 1)(F + B)$, the idle time per device is $(p - 1)(F + B)$,
  and the bubble fraction is $(p - 1)/(m + p - 1)$: $3/4$ for one microbatch on
  four stages and $3/11$ for eight.
- GPipe runs all forwards before all backwards; 1F1B warms up
  $\min(m, p - r - 1)$ forwards on stage $r$, then alternates. 1F1B has the same
  bubble as GPipe and holds at most $p - r$ microbatches of activations instead of
  $m$.
- Interleaving $v$ chunks per device forms $p v$ virtual stages and cuts the
  bubble by about $v$, at $v$ times the boundary messages and more activations in
  flight; Llama 3's flexible grouping removes the divisibility requirement.
- Splitting the backward into input-gradient and weight-gradient halves and running
  the weight half in the idle slots gives an ideal bubble of
  $(p - 1)(F + B\_i - W)$, a lower envelope with weight-version bookkeeping;
  DualPipe's bidirectional streams are described, not simulated.
- The embedding and output head sit on the end stages; the head's forward product
  costs $V d / P\_L$, about 3.2 blocks for Qwen3-8B, so equal block counts make the
  last stage the bottleneck and `d2l.balance_stages` balances calibrated costs.
- `d2l.pipeline_schedule` and `d2l.PipelineSim` simulate the four policies and
  match the closed forms; `d2l.PipelineRunner` executes them with `isend` and
  `irecv`, weights each microbatch's loss by its share of the batch's tokens, and
  matches the full-batch gradient within $10^{-9}$ on four float64 ranks.
- The makespan of any policy is the longest path through the $(j, r)$ forward and backward nodes, computed by a two-predecessor recurrence; per-boundary latency adds about $2(p-1)\alpha$, and at fixed batch GPipe's activation total is independent of $m$ while 1F1B's peak falls as $(p-r)N/m$.
- A pipeline sits inside a grid of $k$ data-parallel replicas: the pipeline group exchanges activations point-to-point and the data-parallel group all-reduces each stage's gradient once per step; state per rank is $16P/(p k t)$ when all three axes shard it.
- Interleaving $v$ chunks multiplies boundary messages and activation residency by about $v$ and divides the bubble by $v$; the zero-bubble envelope is $2(p-1)W$ below the unsplit idle time and needs $mW \le (p-1)(F+B)$ as a necessary condition for the deferred weight work to fit.
- Unequal stage costs are balanced against both FLOP-equivalents ($V d/P_L = 3.22$ for the head) and parameter state (16 bytes per parameter): the equal split leaves 37.7 GB of state on each end stage; the greedy move gives 10/10/9/7+head at 10.22 block-equivalents.
- The executor posts receives before sends, tags messages by microbatch and direction, and waits on each send before reusing its buffer; `batch_isend_irecv` issues opposite-direction pairs together, and slot records compare the live schedule with the simulator before any gradient is compared.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(check) The same bubble.** Show from the dependency chain that GPipe and
   1F1B have the same makespan $(m + p - 1)(F + B)$ for equal stages, and count
   the microbatches whose activations stage $r$ holds at the peak of each
   schedule. Then explain why a claim that 1F1B has a smaller bubble is false.
1. **(derive) Stage balance with embedding and head.** For 36 blocks on 4 stages
   with $P\_L = 193$ million and a head over $V = 151{,}936$ by $d = 4{,}096$, compute
   the effective block count of the last stage under an equal 9/9/9/9 split, and
   a partition in which the last stage carries the head and the first the
   embedding. State what the first stage's embedding adds that is not FLOPs.
1. **(derive) Interleaved bubble and messages.** Derive the bubble fraction
   $(p - 1)/(v m + p - 1)$ of the interleaved schedule for $p = 4$, $v = 2$,
   $m = 8$ against the plain schedule, and count the stage-boundary messages per
   step per device.
1. **(measure) Activation memory under 1F1B.** Measure the saved activations per
   stage over one step for GPipe and 1F1B at $p = 4$, $m = 8$, and compare the
   peaks with $m a$ and $(p - r) a$. Report how activation checkpointing changes
   both.
1. **(measure) Timeline hook overhead.** Measure the cost of the timeline hooks on
   a step with the same schedule and subtract it from the calibration of $F$,
   $B\_i$ and $W$. State whether the corrected costs move the bubble.
1. **(check) When the zero-bubble formula fails.** Run the simulator at
   $(F, B\_i, W) = (1, 1.2, 0.8)$ and compare its bubble with
   $(p - 1)(F + B\_i - W)$. Read the simulator's schedule to say which idle slot
   the weight-gradient half cannot fill.
1. **(open) A bidirectional schedule.** Add a DualPipe-style bidirectional policy
   to `d2l.pipeline_schedule`, two streams moving in opposite directions, and
   report its bubble and its activation memory against 1F1B on the same
   calibration.
1. **(derive) Longest path with latency.** Evaluate the completion recurrence
   by hand for $p = 3$, $m = 2$, $F = 1$, $B = 2$ and $\alpha = 0.5$ on equal
   stages, and compare the makespan with $(m + p - 1)(F + B) + 2(p - 1)\alpha$.
   Which boundary's hand-off is on the critical path and which is hidden?
1. **(derive) Microbatch count at fixed batch.** Using $F(b) = c\_0 + f b$ with
   $b = N/m$ and $B = 2F$, derive $m^\ast$ and the corresponding bubble
   fraction for $c\_0 = 0.1$, $f N = 1$ and $p = 8$. Then compute the 1F1B peak
   activation memory at $m^\ast$ against $m = p$.
1. **(derive) Stage state with head and embedding.** Using 16 bytes per
   parameter, tabulate the training state of the four stages of Qwen3-8B for the
   equal 9/9/9/9 split and the 10/10/9/7 split, including the 622-million-parameter
   embedding on the first stage and head on the last. Find the smallest number of
   blocks the last stage can carry while fitting a 40 GB card with 8 GB of
   activations.
1. **(check) Tag mismatch and buffer reuse.** In the four-rank executor, remove
   the microbatch tag from the forward sends and run GPipe with $m = 4$. Show
   whether the loss changes, explain why the slot record or the loss detects the
   bug, and then reuse a send buffer without waiting on its work handle with
   two microbatches in flight.
1. **(measure) Zero-bubble at a failing point.** Run the simulator at
   $(F, B\_i, W) = (1, 0.5, 0.5)$, $p = 4$ and $m \in \\{4, 8, 12\\}$. Compare the
   makespan with the envelope $(m + p - 1)(F + B) - 2(p - 1)W$ and with the
   necessary bound $mW \le (p - 1)(F + B)$; identify the first $m$ at which the
   deferred weight work no longer fits and say which slot first cannot hold it.
1. **(derive) Pipeline plus data-parallel rank arithmetic.** For 64 GPUs laid
   out as $p = 4$ stages, $t = 2$ tensor-parallel ranks per stage and $k = 8$
   data-parallel replicas ($p t k = 64$), give the rank of the member $(r, t', c)$
   for a row-major mesh and the process groups of the stage's tensor axis and the
   data-parallel axis. Then write the state per rank for 8.19 billion parameters
   under FSDP over the $k$ replicas and compare it with the 40 GB card.

## Context Parallelism <a id="sec_lm_context_parallel" name="sec_lm_context_parallel"></a>

[Section 23.4](#sec_lm_pipeline_parallel) cut the model into stages and
[Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) cut its matrices;
neither shortens a single sequence. At long context the activation of one
sequence outgrows a card: for Qwen3-8B at $n = 65{,}536$ tokens, one attention
layer's keys and values take $2 H\_{kv} d\_h e = 2 \cdot 8 \cdot 128 \cdot 2 = 4{,}096$ bytes
per token, which is $147{,}456$ bytes per token over the 36
layers, or $9.66$ GB for the sequence and $256$ MiB per layer. That is more
than a 40 GB card's share of activations allows beside the training state, and
the attention's $n^2$ work does not fit one GPU in time either. Context
parallelism splits the sequence itself across $c$ ranks: each rank holds $n/c$
query tokens and the keys and values of $n/c$ tokens, with every weight
replicated. Every query still has to attend to every key, so the blocks must
meet somewhere.

The arithmetic of the sequence is worth stating in full before the sharding. Attention of $n$ queries on $n$ keys on an average causal half costs $2 n^2 d\_q$ FLOPs in the forward pass per layer: the full square is $4 n^2 d\_q$ -- two for $Q K^{\mathsf{T}}$ and two for the weighted sum of values, each $2 n^2 d\_q$ with $d\_q = H d\_h = 4{,}096$ -- and the causal mask halves it. At 65,536 tokens that is $2 \times 4.295 \times 10^9 \times 4{,}096 = 3.52 \times 10^{13}$ FLOPs per layer, 176 ms at the chapter's 200 TFLOP/s and 6.3 s for the 36 layers of a forward pass on one GPU, before the backward pass adds its twice. The $n^2$ term is what separates the long-context problem from the sharded-state problem: FSDP and tensor parallelism divide weights and per-token activations by a factor, but a full attention matrix -- or even the recomputed scores of a fused kernel -- leaves one rank with work proportional to $n^2$, and the coefficient is not divided by $c$ unless the queries and the keys are split together. Context parallelism is the axis that does the division: the sequence, its attention work and its key-value cache are cut into $c$ pieces. The key-value term of the previous paragraph is linear in $n$ and is the memory problem; the attention term is quadratic and is the time problem; a long-context plan must address both, and the sections below alternate between the two.

The section takes the meeting in three steps. [Partial Results and Their
Merge](#cp-merge) derives the exact merge of attention over disjoint key sets
from outputs and log-sum-exps; [Ring Attention](#cp-ring) sends the keys and
values around a ring of $c$ ranks and prices one step against the local block's
compute; [Causal Load Balance](#cp-zigzag) fixes the imbalance a causal mask
gives to contiguous shards, and [Variants and Their Bytes](#cp-variants)
compares the ring with an all-gather and an all-to-all form. [What Travels with
a Shard](#cp-shards) lists the positions, labels, masks and gradients that must
follow the split, and the notebook checks outputs, gradients and byte counts on
two to eight GPUs.

### Partial Results and Their Merge <a id="cp-merge" name="cp-merge"></a>

Consider one query and a key set $S$ with scores $a\_j$. Write the attention over
$S$ as a log-sum-exp and a normalized output,

$$L\_S = \log \sum\_{j \in S} \exp(a\_j), \qquad O\_S = \sum\_{j \in S} \exp(a\_j - L\_S) v\_j.$$

The weights $\exp(a\_j - L\_S)$ are the softmax over $S$. For two disjoint sets
$A$ and $B$, the union's statistics are

$$L = \log\left(e^{L\_A} + e^{L\_B}\right), \qquad O = e^{L\_A - L} O\_A + e^{L\_B - L} O\_B,$$

and the two weights sum to one because $(e^{L\_A} + e^{L\_B}) / e^L = 1$. The
merge is exact: it is the softmax over the union rewritten around the two
normalizers. It is associative and commutative, since $L$ is the log-sum-exp of
the union and $O$ is the weighted mean of the values, so blocks may be merged in
any order; the empty set is the identity, with $L = -\infty$ and $O = 0$. The
book's running statistics $(m, s, o)$ of [Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale)
are the same object in another basis: $L = m + \log s$ and $O = o / s$ for a
running maximum $m$, $s = \sum\_j \exp(a\_j - m)$ and unnormalized $o$. The merge
is the two-block form of the online-softmax recurrence, restated here and not
derived again.

The guard for fully masked rows is part of the merge. A padding row, or a query
block wholly above the diagonal under a causal mask, may have no allowed key at
all; then $L\_A = L\_B = -\infty$ and the unguarded weight
$\exp(L\_A - L) = \exp(-\infty - (-\infty))$ is a NaN. One line of `where` makes
the empty side contribute zero:

```python
def merge_partial_attention(o_a, lse_a, o_b, lse_b):
    lse = torch.logaddexp(lse_a, lse_b)
    w_a = torch.where(lse == -float("inf"), 0.0, torch.exp(lse_a - lse))
    w_b = torch.where(lse == -float("inf"), 0.0, torch.exp(lse_b - lse))
    return w_a[..., None] * o_a + w_b[..., None] * o_b, lse
```

Keeping the log-sum-exp also keeps the numbers in range. With logits 900 and
901, the two-rank check of one query and two keys in float64, a direct
$\exp(901)$ overflows both float32 and float64, while the log-sum-exp merge in
either order matches the dense softmax and gives the weights $0.731$ and
$0.269$. The merge
is what every variant below has in common: splitting attention is exact as long
as the partial outputs are merged with their log-sum-exps.

The merge's backward uses the same two weights. With an upstream gradient $dO$
on the output and $dL$ on the log-sum-exp, the gradient on $O\_A$ is $w\_A dO$, and the
gradient on $L\_A$ is $w\_A\left(dL + \langle dO, O\_A - O \rangle\right)$, with the pair for $B$ formed the same way from $w\_B$ and
$O\_B$; this follows from $\partial O / \partial L\_A = w\_A (O\_A - O)$. The term $O\_A - O$ is the distance of the block's
partial output from the merged one, so a block whose output agrees with the
merged answer receives a log-sum-exp gradient close to $w\_A dL$ and one that
disagrees receives a correction that would have moved it toward the merge. A
from-scratch ring backward carries $(dO, dL)$ back along the same path as $(O, L)$, and
the cell compares all three gradients against dense attention.

The merge's backward is worth deriving past the two weights because it produces the same score gradient dense softmax would. Inside block $A$, with scores $a\_j$, weights $p\_{A,j} = \exp(a\_j - L\_A)$, unnormalized output $O\_A = \sum\_j p\_{A,j} v\_j$, and upstream gradients $\bar O\_A = w\_A \bar O$ and $\bar L\_A = w\_A\left(\bar L + \langle \bar O, O\_A - O \rangle\right)$, the gradient of a score is

$$\frac{\partial \mathcal{L}}{\partial a\_j} = \left\langle \bar O\_A, \frac{\partial O\_A}{\partial a\_j}\right\rangle + \bar L\_A \frac{\partial L\_A}{\partial a\_j} = p\_{A,j}\left(\langle \bar O\_A, v\_j - O\_A\rangle + \bar L\_A\right),$$

because $\partial O\_A / \partial a\_j = p\_{A,j}(v\_j - O\_A)$ and $\partial L\_A / \partial a\_j = p\_{A,j}$. Substituting the two weights gives $w\_A p\_{A,j} = \exp(a\_j - L) = p\_j$, the global softmax weight, and

$$\frac{\partial \mathcal{L}}{\partial a\_j} = p\_j\left(\langle \bar O, v\_j - O\rangle + \bar L\right),$$

which is the dense softmax backward: a block does not need to know how many other keys exist, only the merged $O$ and its own global weights. That identity is why the ring's manual backward and autograd through the merge function agree to the last bit; they are the same two lines of algebra. It also gives the memory-efficient backward the ring uses: every rank stores $O$, $L$ and its queries, and recomputes its scores in the backward pass against the visiting key-value blocks, where the dense backward would store an $n \times n$ score matrix per head -- tens of gigabytes at 64k tokens.

The numerics of the merge deserve the same care. The log-sum-exp form is invariant to adding a constant to every logit, which the running-maximum basis exploits: $L = m + \log s$ with $m = \max(m\_A, m\_B)$ keeps the exponentials at most one, and the merge in the running basis is the `logaddexp` of the two $L$ values with the corresponding rescaling of the outputs. The book's `merge_partial_attention` takes the log-sum-exp form and is the cleaner implementation when the partials already carry log-sum-exp; a block whose scores are all $-\infty$ has $L\_A = -\infty$, and the guard returns weight zero and $O = 0$ for it. One numerical pitfall is worth naming: a partial with $L\_A = -\infty$ and another with finite $L\_B$ has $w\_A = 0$, and multiplying $0 \cdot O\_A$ is safe only if $O\_A$ is finite; the guarded code sets the weight before the multiply and relies on the block returning zeros rather than NaNs, which is why a fully masked block must return $O\_A = 0$ from its attention kernel as well as $L\_A = -\infty$. The merge is associative, so the simulator can also check that merging the four blocks in every order gives the same three-decimal answer at the logit-900 scale; the ring itself uses one fixed order, the order in which the blocks arrive.

### Ring Attention <a id="cp-ring" name="cp-ring"></a>

Put $c$ ranks on a ring. Rank $r$ owns query block $r$, of $n/c$ tokens, and
initially the key-value block of the same tokens. In one step every rank sends
its current key-value block to its neighbour in one direction and receives the
block from its other neighbour; it computes the attention of its local queries
against the visiting block, merges the partial $(O, L)$ into the running one,
and passes the block on. After $c - 1$ steps each rank has merged all $c$ blocks
and holds the exact attention output for its query block. At $c = 8$ there are
seven steps, and the blocks visit the eight ranks in cyclic order.

One block of keys and values is $2 (n/c) d\_{kv} e$ bytes, for the keys and the
values together, where $d\_{kv}$ is the key-value width across all key-value
heads. Each step moves one such block per rank, so the forward pass moves
$2 \frac{c-1}{c} n d\_{kv} e$ bytes per rank per layer, the same total as an
all-gather of all blocks, but in $c - 1$ steps that can overlap compute. The
memory per rank per layer is one block, $2 (n/c) d\_{kv} e$ bytes, plus a
buffer for the arriving block, instead of the full $2 n d\_{kv} e$.

The backward pass needs the output $O$ and the log-sum-exp $L$ of each query,
which the forward pass has already produced, and recomputes the scores from
those, the local queries, and the visiting keys and values. The ring runs in
reverse; as a visiting key-value block reaches a rank, the rank computes that
block's contribution to $dK$ and $dV$ and accumulates it into buffers that
travel with the block. After the last hop each block returns to its owner
carrying the summed gradient over every query block, while $dQ$ accumulates
locally. The gradient block has the same size as the key-value block, so the
backward moves about twice the forward bytes and takes one extra hop to return
each block's gradient to its owner; the exercise counts both.

Whether a ring step hides behind the local attention is a comparison of two
times. Attention of $(n/c)$ queries against $(n/c)$ keys costs
$4 (n/c)^2 d\_q$ FLOPs when every pair is attended, for the two matrix products
$Q K^\top$ and $P V$ with $d\_q$ the query width over all query heads; a causal
block averages half that, which is the factor $\kappa = 2$ below. Sending one
key-value block of $2 (n/c) d\_{kv} e$ bytes over a link of rate $\beta$, at an
achieved compute rate $\eta F$ and $e$ bytes per element, overlaps when

$$\frac{4 (n/c)^2 d\_q}{\kappa \eta F} \ge \frac{2 (n/c) d\_{kv} e}{\beta}
\quad\Longleftrightarrow\quad
\frac{n}{c} \ge \frac{\kappa \eta F e d\_{kv}}{2 \beta d\_q}.$$

The threshold depends only on the local block length $n/c$, not on $n$ and $c$
separately, and on the ratio $d\_{kv} / d\_q$. Qwen3-8B has 32 query heads and
8 key-value heads of the same width, so $d\_q / d\_{kv} = 4$ and its threshold
is four times lower than an MHA model's. With $\eta F = 200$ TFLOP/s,
$\kappa = 2$, $e = 2$ and that ratio, the threshold is about $6{,}700$ tokens
per rank on a 15 GB/s link and about $330$ on a 300 GB/s NVSwitch link: a ring
on a fast link hides its messages almost at once, and across a slow link the
messages are exposed until the local block is long.

For Qwen3-8B at $n = 65{,}536$ and $c = 8$ the key-value width is $d\_{kv} = 8 \cdot 128 = 1{,}024$, so one block is $2 \cdot 8{,}192 \cdot 1{,}024 \cdot 2 = 33.6$
MB, the forward moves $7/8$ of the sequence's keys and values around the ring,
$235$ MB per rank per layer and $8.4$ GB over the 36 layers, and the backward
roughly doubles it. The block held per rank per layer is $33.6$ MB against the
unsharded layer's $256$ MiB, the factor $c$ saved and no more. Each step also
pays the link's fixed latency $\alpha$, so the alpha-beta form of the overlap
condition is

$$\frac{4 (n/c)^2 d\_q}{\kappa \eta F} \ge \alpha + \frac{2 (n/c) d\_{kv} e}{\beta},$$

a quadratic in $n/c$: at small blocks the constant $\alpha$ dominates and the hop is
exposed, which is why a ring across nodes wants the largest local blocks
memory allows.

Three details turn the description into a schedule. The first is the visit order: with rank $r$ sending to $r+1$ and receiving from $r-1$ at every step, at step $t$ the block that arrives at rank $r$ is block $(r - t) \bmod c$, so for $c = 4$ the table of query block against visiting key-value block is

| rank | step 0 | step 1 | step 2 | step 3 |
|---|---|---|---|---|
| 0 | 0 | 3 | 2 | 1 |
| 1 | 1 | 0 | 3 | 2 |
| 2 | 2 | 1 | 0 | 3 |
| 3 | 3 | 2 | 1 | 0 |

Every row is a permutation of the four blocks, and the diagonal of the table -- the local block -- is the only block the rank already owns. The schedule is symmetric: each rank sends and receives in the same step, so the ring is deadlock-free if every rank posts its receive before its send, or issues the pair with `batch_isend_irecv` as in [Section 23.4](#sec_lm_pipeline_parallel). The second is double buffering: the send of the block just processed can be in flight while the next block is being computed, so a rank needs two block-sized buffers, the one being computed and the one arriving, $2 \cdot 2(n/c)d\_{kv}e$ bytes against the one block of the simplest accounting. The kernel issues the sends and receives for step $t+1$ before computing step $t$, waits for step $t$'s receive before using it, and waits for step $t$'s send before reusing its buffer. The third is the causal skip: a query in block $r$ attends only key blocks with index at most $r$, and the lower triangle of its own block. When a block $k \gt r$ arrives, every score in the block is masked to $-\infty$, and an implementation that tests the block index before the kernel skips the score computation for that visit. The block still has to be passed on, because it circulates to ranks that do need it; the skip saves compute, not bytes. Under contiguous shards the skipped visits are the visits with $k \gt r$, and the total work per rank is the $r + 1/2$ chunk-units of the next subsection -- the same imbalance, visible now as the number of unskipped visits in each row of the table.

Ring attention's backward pass is the same circulation with two more blocks in flight. Each rank stores the forward's local queries, the merged output $O$ and log-sum-exp $L$ for its query block, and the key-value blocks it owns; it does not store the score matrices. In the backward, the key-value blocks circulate again, and this time each block carries its accumulated gradient buffers $dK$ and $dV$ along with $K$ and $V$. A hop therefore carries two blocks' worth of data, $4 (n/c) d\_{kv} e$ bytes, which is twice the forward's $2 (n/c) d\_{kv} e$ per hop; the $c - 1$ hops move $2 B\_f$ bytes. After the last hop the accumulated gradient of a block sits one rank short of its owner, and one extra hop of $2(n/c)d\_{kv}e$ bytes returns it. The backward traffic per rank per layer is therefore

$$B\_b = \frac{4(c-1)+2}{c} n d\_{kv} e = \frac{2c-1}{c-1} B\_f = \left(2 + \frac{1}{c-1}\right) B\_f.$$

At $c = 8$ the factor is $15/7 = 2.14$; for Qwen3-8B at $n = 65{,}536$ the forward's 235 MB per rank per layer becomes 503 MB in the backward, and the sum over 36 layers is 18.1 GB per step. The gradient of the queries stays local and costs no hop; the gradient of a key-value block rides with the block; and the replicated projections' parameter gradients are the other reduction, discussed under what travels with a shard. The extra hop is the reason the backward is not simply twice the forward: at small $c$ the correction is visible ($c = 2$ gives a factor of 3), and a library that returns the gradient block to its owner inside the last step instead of an extra hop saves one block's worth of bytes at the price of a rank holding another rank's gradient buffer.

### Running Inside a FlashAttention Kernel <a id="cp-flash" name="cp-flash"></a>

The merge is a statement about partial results, and the partial results a fused attention kernel produces are not a probability matrix but a triple: an output, a log-sum-exp, and the running statistics of the tile loop. A FlashAttention-2 kernel called on a query block of $B\_q$ tokens and a key-value block of $B\_k$ tokens returns $O\_r$ and $L\_r$ for each query row and head; calling it once per visiting block in the ring and merging the returned $(O\_r, L\_r)$ into the running state with the two-line merge is the implementation the notebook uses. Three details of the kernel interface matter.

First, the kernel's output is normalized per call and its log-sum-exp is the one over that call's key set, so the merge is exactly the two-block formula; a kernel that returned unnormalized accumulators would need the running-maximum form instead, and both are the same object in two bases. Second, the backward pass of the kernel needs the log-sum-exp of the block it differentiates and the output of the merged attention; the ring stores the merged $L$ and $O$ for each query row (the $O$ it already has, and the $L$ is a vector of $(n/c) \times H$ values, a few megabytes) and passes them with the upstream gradients to the block recomputation inside the backward. The recomputation inside the kernel is why the scores are not stored; the recomputation across blocks is the ring's; together they make the attention backward's memory independent of $n$ except for the per-row statistics. Third, the causal skip and the zigzag shard are masks passed to the kernel or tested around the call: a block whose key positions are entirely in the future is skipped before the call, and a block that straddles the diagonal gets a mask built from global positions, which a position-based mask function like FlexAttention's `mask_mod` can express without materializing an $n \times n$ mask. The notebook's fallback to FlexAttention is exactly for the straddling blocks, where a library's causal mask offsets and the ring's block partition disagree.

A subtlety of the merged backward is that the gradient through the merge must reach both the per-block output and the per-block log-sum-exp, as the derivation above shows; a kernel called under `torch.no_grad`, or with a detached log-sum-exp, would produce the forward answer and a wrong backward. The from-scratch implementation therefore wraps the merge in an autograd function that returns both tensors, or computes the two backward quantities explicitly; the float64 gradcheck covers the path, and the dense-reference comparison of $dQ$, $dK$ and $dV$ catches a detached log-sum-exp at the first step.

### Causal Load Balance <a id="cp-zigzag" name="cp-zigzag"></a>

Under a causal mask the blocks do not carry equal work. Number the $c$ query
chunks of $n/c$ tokens from $0$ to $c - 1$. A query in chunk $r$ attends every
key in chunks $0, \ldots, r - 1$ and the lower triangle of its own chunk, so in
units of chunk-pairs its work is $r + \frac{1}{2}$. With contiguous shards, rank
$r$ holds chunk $r$; the mean work is $\frac{1}{c}\sum\_{r=0}^{c-1}(r + \frac{1}{2}) = \frac{c}{2}$,
the largest is at the last rank,
$c - \frac{1}{2}$, and their ratio is

$$\frac{\text{work of last rank}}{\text{mean work}} = \frac{2c - 1}{c}.$$

At $c = 8$ the last rank does $15/8 = 1.875$ times the mean; the slowest rank
sets the step time, so the whole ring runs at that pace while the early ranks
wait.

The zigzag partition removes the imbalance. Split the sequence into $2c$ chunks
and give rank $r$ chunks $r$ and $2c - 1 - r$; at $c = 8$ rank $0$ holds chunks
$0$ and $15$, rank $7$ holds $7$ and $8$. The work of chunk $k$ is
$k + \frac{1}{2}$, so rank $r$'s two chunks total

$$\left(r + \frac{1}{2}\right) + \left(2c - 1 - r + \frac{1}{2}\right) = 2c,$$

the same for every rank, and the partition leaves each rank holding the same
$n/c$ tokens as before, so the ring's message sizes do not change. Striped
Attention reaches the same balance by a different chunking, dealing the chunks
round-robin rather than in mirrored pairs; the reason and the work count are the
same.

The total work anchors the ratio. Causal attention does $n^2/2$ key-value pairs,
split over $c$ ranks at a balanced share of $n^2/(2c)$ each. The contiguous partition
gives its last rank $(c - 1/2)(n/c)^2 = (c - 1/2) n^2 / c^2$ pairs, which is $(2c - 1)/c$ times the balanced share and tends
to two as $c$ grows: the diagonal's tail sits on one rank, and adding ranks
does not shrink its factor. Zigzag's two chunks of $n/(2c)$ tokens give every rank
$2c (n/(2c))^2 = n^2/(2c)$ pairs exactly, so the same $n/c$ tokens per rank finish in the time of the
balanced share.

The efficiency of the contiguous partition is the reciprocal of that ratio, $c/(2c-1)$, and the table shows how slowly it decays.

| $c$ | last rank's excess $(2c-1)/c$ | contiguous efficiency | zigzag efficiency |
|---|---|---|---|
| 2 | 1.50 | 0.67 | 1 |
| 4 | 1.75 | 0.57 | 1 |
| 8 | 1.875 | 0.53 | 1 |
| 16 | 1.94 | 0.52 | 1 |

At $c = 8$ the contiguous partition wastes 47 percent of the ring's aggregate attention capacity on the diagonal's tail, and adding ranks beyond eight does not recover it: the limit of the efficiency is one half. The zigzag partition recovers all of it because the two chunks it pairs -- an early chunk with a late one -- have work counts that sum to the constant $2c$ for every rank. The pairing also has two implementation consequences. The two query chunks of a rank are at unrelated global positions, so the rank holds two separate running $(O, L)$ states, one per chunk, and a visiting key-value block may be useful to one chunk and fully masked for the other; the skip test is per query chunk. And the mask of each chunk is built from its global positions, since the local triangle of the first chunk (at positions $0 \ldots n/(2c)-1$) coincides with the global causal mask, while the local triangle of the second chunk (at positions near the end) is not the global mask at all -- its queries attend keys in every intervening chunk. The packed-document case adds a third: with documents shorter than a chunk, the number of causal pairs under the document mask depends on where the documents fall, not only on the chunk's index, so the exact balance of the position-based count becomes approximate and the measured per-rank times of the notebook show a residual spread that the model does not predict and the kernel's document mask explains.

Striped Attention's round-robin deal and zigzag's mirrored pairs differ in the layout they leave for the attention kernel: the mirrored pair gives each rank two contiguous blocks, while the stripe gives each rank $2c$ stripes of $n/(2c)$ tokens. But the two have the same work count and the same token count per rank, and both keep the ring's message sizes unchanged because the ring circulates blocks of the shuffled tokens rather than the original sequence. The choice between them is a kernel-layout question: contiguous blocks have cleaner memory access and FlashAttention tile alignment, stripes must rebuild each tile from multiple blocks, and the notebook measures both at 64k tokens rather than asserting that one is faster.

The contiguous-versus-zigzag imbalance stretches the whole ring, not only the slowest rank. The ring is a chain of dependencies: rank $r$ cannot merge block $k$ until rank $r-1$ has finished it and passed it on, so the circulation advances at the pace of the slowest rank's hop, and a rank whose attention is shorter simply waits for its next block. The effective step time is set by the last rank's work, and the wasted capacity is the same $1 - c/(2c-1)$ as in the table. This is the load-balance reason zigzag is the default for causal long-context training rather than a refinement.

### What Travels with a Shard <a id="cp-shards" name="cp-shards"></a>

Three things besides the tokens must follow the shards, and each fails quietly
if it does not. Position ids must be global: a shard numbered from $0$ gives its
tokens the rotary angles of the first tokens rather than of their own positions,
so the query and key rotations disagree ([Section 10.4](16_chapter_attention-02-positional-information.md#sec_positional-information)).
The labels of the next-token objective must be shifted before the sequence is
split: if each shard shifts its own copy of the labels, the last token of every
shard has no target and the first token of the next shard is paired with the
wrong input. Packed sequences and their document masks travel with the shards
too, because a document that crosses a shard boundary keeps its reset position
and its mask only if both are computed from global indices. Finally the
parameters are replicated across the context-parallel ranks; the gradients of
each parameter are summed over the context-parallel group, so a job combining
context parallelism with data or sharded data parallelism reduces over the
combined mesh rather than over either axis alone.

The loss is normalised by the global token count for the reason the expert
layer gives in [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel): each rank sums its shard's supervised tokens, and dividing
by the shard's count rather than the sequence's makes the replicated
parameters' gradient $c$ times too large. Dropout masks must also match what a
single-GPU run would draw: the same seed, advanced by global token position
rather than reseeded from the rank or the local index, or the two runs compare
different functions. The attention layer needs the block's allowed-key mask in
global positions; a query at global index $t$ attends keys with index at most
$t$, and on a zigzag shard the local triangle is not the global mask, so the
mask is built from each token's global index.

The largest of the replicated reductions deserves a number, because it is not small. Every parameter of the model is replicated over the $c$ context ranks, and each rank's local queries give a partial gradient of every weight through the projections that produced them: rank $r$'s partial is the contribution of its $n/c$ query tokens to the loss, and the sum over the $c$ ranks of the partials is the gradient of the full sequence. The all-reduce over the context group moves $2(c-1)/c$ times the size of the bf16 gradient per rank, $2(c-1)/c \cdot 2P$ bytes: for Qwen3-8B at $c = 8$ that is $2 \times 7/8 \times 16.4 = 28.7$ GB per rank per step, larger than the 26.5 GB of the ring's forward and backward key-value traffic together. The reduction is what makes context parallelism cheap to add and expensive to forget: it is a once-per-step term independent of $n$, while the attention traffic grows with $n$; at 64k they are comparable, and at 16k the parameter reduction is the larger of the two. Combining context parallelism with FSDP over the same or an adjacent axis shares the reduction with the data-parallel one -- the mesh all-reduce over the combined group shards the gradient rather than replicating it -- which is the composition the cost model of [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) ranks.

The boundary mistakes are easiest to see on a four-token example. Let the sequence be tokens $t_0 t_1 t_2 t_3$ on $c = 2$ ranks, rank 0 holding $t_0 t_1$ and rank 1 holding $t_2 t_3$. The next-token objective pairs the input $t_0 t_1 t_2$ with the labels $t_1 t_2 t_3$; rank 0's pair for its last input $t_1$ needs the label $t_2$, which lives on rank 1. Computing the labels from the global sequence before splitting gives rank 0 labels $t_1 t_2$ and rank 1 labels $t_3$ (with the final token masked or its label fetched from the next sequence), while shifting each shard locally gives rank 0 $t_1 t_?$ with a missing last target and rank 1 a wrong first pair. The loss normalisation follows: rank 0 counts two supervised tokens and rank 1 counts one, and only the sum over ranks divided by the global count of supervised tokens gives the full sequence's mean. The position ids have the same boundary: rank 1's tokens are positions 2 and 3, not 0 and 1; with local positions the rotary angles of $t_2$ and $t_3$ would be those of the first two tokens, the query-key dot products of the attention would be evaluated at the wrong relative offsets, and the loss would rise even though all shapes and masks are correct. The cell that shards the position ids keeps the loss close to the reference; the cell that resets them shows the divergence within a few steps.

### Variants and Their Bytes <a id="cp-variants" name="cp-variants"></a>

The ring is one of three ways to let every query see every key. The all-gather
is the simplest: every rank gathers the key-value blocks of all ranks in one
collective, then runs ordinary attention for its own queries over the full
sequence. The bytes per rank per layer are the same as the ring's,
$2\frac{c-1}{c} n d\_{kv} e$, but they move in one collective and every rank
holds the whole sequence's keys and values, $2 n d\_{kv} e$ bytes per layer,
which is $c$ times the ring's one block. The ring spreads the same bytes over
$c - 1$ steps and keeps only one block per rank; what it adds is the merge and
the overlap condition. Llama 3 uses the all-gather in production for its
long-context stage.

The all-to-all form, DeepSpeed's Ulysses, trades sequence sharding for head
sharding. Before attention each rank holds $n/c$ tokens with every head; one
all-to-all gives every rank the full $n$ tokens for its share, $1/c$, of the
heads. Each rank runs attention over the full sequence for those heads, and a
second all-to-all restores the sequence-sharded layout for the output. The two
collectives per forward move on each rank exactly $\frac{1 + d\_q / d\_{kv}}{c}$
times the ring's wire bytes. For MHA this is $2/c$; for Qwen3-8B's
four-to-one grouping it is $5/c$. The price is a
divisibility constraint: $c$ must divide the head count in the straightforward
layout (both query and key-value heads, unless the key-value heads are
replicated), whereas the ring imposes none.

| variant | bytes per rank per layer, forward | KV memory per rank per layer | constraint |
|---|---|---|---|
| all-gather | $2\frac{c-1}{c} n d\_{kv} e$ | $2 n d\_{kv} e$ | none |
| ring | $2\frac{c-1}{c} n d\_{kv} e$, in $c - 1$ steps | $2\frac{n}{c} d\_{kv} e$ | none |
| Ulysses | $\frac{1 + d\_q / d\_{kv}}{c}$ times the ring's | full sequence, $1/c$ of the heads | $c$ divides the heads |

Context parallelism composes with the tensor parallelism of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel). Tensor parallelism splits the heads and
the features inside each layer; context parallelism splits the sequence outside
them, and the two can sit on the two axes of one mesh, for instance tensor
parallelism of degree 2 and context parallelism of degree 4 on eight GPUs. Under
Ulysses the head count remaining after the tensor split must still be divisible
by the context degree; under the ring the two axes do not constrain each other.
The replicated parameters' reduction over the context group is the one new term
in the memory and byte ledger, and `d2l.cp_costs` returns it with the
communication, memory and FLOPs entries each section of this chapter uses. How
the axes are ranked and placed on a topology is the subject of [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism).

The Ulysses count comes from the same ledger. Before the first all-to-all a
rank holds its $n/c$ tokens with every head; after it, all $n$ tokens with its
$1/c$ share of the heads. Its input has $n(d_q + 2d_{kv})e/c$ bytes, but the
portion for the rank itself stays local. The $c - 1$ remote destinations each
receive a $1/c$ share, so the first all-to-all sends
$n(c - 1)(d_q + 2d_{kv})e/c^2$ bytes over the wire per rank. The second
all-to-all sends the remote portions of the output, another
$n(c - 1)d_q e/c^2$ bytes. The forward total is therefore
$2n(c - 1)(d_q + d_{kv})e/c^2$. Against the ring's
$2(c - 1)n d_{kv}e/c$ wire bytes, the ratio is exactly
$(1 + d_q/d_{kv})/c$: $2/c$ for MHA and $5/c$ for Qwen3-8B's four-to-one
grouping. The two variants hold the same key-value memory,
$2 n d_{kv} e / c$, in different layouts, sequence-sharded for the ring and
head-sharded for Ulysses; the all-gather is the one that holds $c$ times the
sequence.

The variants' backward passes complete the ledger, and they do not order the three the same way as the forward. The all-gather's backward reduces the key-value gradients with a reduce-scatter of the same $2(c-1)/c\\, n d_{kv} e$ bytes, because every rank held the full keys and values and computed a full-length $dK$ and $dV$ from its own queries; its forward and backward are equal. Ulysses's backward runs the two all-to-alls in reverse with gradients instead of activations -- one all-to-all of $dO$ before the attention's backward, one of $dQ$, $dK$, $dV$ after it -- and moves the same bytes as its forward. The ring's backward is the expensive one, $2.14$ times its forward at $c = 8$, because the key-value blocks and their gradients both circulate. Summing the two directions and the 36 layers of Qwen3-8B at $n = 65{,}536$, $c = 8$ gives the table:

| variant | forward per rank per layer | backward per rank per layer | total per step | KV memory per rank per layer |
|---|---|---|---|---|
| all-gather | 235 MB | 235 MB | 16.9 GB | 256 MiB |
| ring | 235 MB | 503 MB | 26.6 GB | 33.6 MB |
| Ulysses | 147 MB | 147 MB | 10.6 GB | 33.6 MB |

The ranking is the reverse of the naive guess that the ring is cheapest because it keeps the least memory. Ulysses is the cheapest in bytes because it exchanges the sequence once for a head shard and then runs dense attention over the full sequence per head; the all-gather is next because it gathers once and reduces once; the ring pays for carrying the key-value blocks and the gradients around $c - 1$ hops. The ring's advantage is not its bytes but its memory and its placement: one block per rank, neighbor-to-neighbor messages, and no collective over the full group. A job on a slow link with little memory uses the ring; a job inside a fast scale-up domain with the heads divisible uses Ulysses; the all-gather is the middle ground that Llama 3's long-context training chose, holding the full sequence's keys and values per rank in exchange for one collective and a simple kernel.

Ulysses's divisibility condition is worth stating for the grouped-query models of the chapter. The first all-to-all rewrites the head axis as a sequence-by-head layout: with $c$ ranks and $H$ query heads, each rank ends with $H/c$ heads over the full sequence. That requires $c$ to divide $H$ (Qwen3-8B's $H = 32$ allows $c$ up to 32) and, for the un-replicated key-value path, $c$ to divide $H_{kv} = 8$ as well. At $c = 16$ the query heads divide ($32/16 = 2$ per rank) but the key-value heads do not ($8/16$), so the key-value heads are replicated over the replica groups of the ranks that share them, exactly as in the tensor-parallel attention of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel), and the all-to-all for keys and values has to account for the copies; the simplest implementation pads or replicates at the cost of extra bytes, and the library's constraint is why the notebook checks the head counts before choosing Ulysses at high degree. The ring has no such condition: its blocks are sequence blocks, and any $c$ that divides the sequence length (or that pads the sequence) works.

Placement follows the same difference. The ring's traffic is between neighbours in a cycle: rank $r$ talks only to $r-1$ and $r+1$, so the ring can be laid along a chain of nodes with one or two links between adjacent nodes, and its bandwidth demand per rank is one block per step at the link's own rate. Ulysses's all-to-all has every rank exchanging with every other rank at the same time, a bisection-heavy pattern that wants the full NVLink switch and degrades sharply across nodes; and the head-sharded layout after the first all-to-all means every rank performs attention over the full sequence, so the per-rank compute does not fall with $c$ in the same way as the ring's -- Ulysses divides heads, not queries, and each rank's local attention is over $n$ queries and $n$ keys with $H/c$ heads, the same total work divided by $c$ through the heads. The hybrid that production long-context stacks use puts Ulysses inside the node, where the all-to-all is on the switch, and the ring across nodes, where the traffic is neighbour-to-neighbour; the cost model of [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) has both entries, and the notebook's all-gather and all-to-all fallbacks are the two ends of the same layout choice.

### Choosing the Degree, the Split and the Padding <a id="cp-degree" name="cp-degree"></a>

The degree $c$ is chosen by four constraints that can be checked before a run. The memory constraint is $2(n/c)d\_{kv}e$ per layer per rank against the card's allowance. The compute constraint is $n/c$ large enough for the ring's overlap threshold $\kappa \eta F e d\_{kv}/(2\beta d\_q)$ on the chosen link row; below it the ring's messages are exposed and the all-gather or Ulysses is the better variant. The sequence constraint is that $n/c$ be a multiple of the kernel's tile size -- and for zigzag, that the two chunks of $n/(2c)$ tokens each be -- with padding to the next multiple if it is not. And the divisibility constraint is Ulysses's $c \mid H$ and $c \mid H\_{kv}$ (or the replicated key-value path) against the ring's no constraint. The parameter-gradient reduction grows as $(c-1)/c$, approaching one, so the first ranks halve the reduction volume and the last ones add little; the attention work and the key-value memory fall as $1/c$ throughout, which is why the memory constraint pushes $c$ up while the gradient reduction pushes it toward the smallest value that fits.

Padding is where the sequence constraint is paid. A sequence length not divisible by $c$ is padded to $c \lceil n/c \rceil$ for the contiguous split and to $2c \lceil n/(2c) \rceil$ for zigzag; the padded tokens attend nothing and are masked out of the loss. For a single long sequence the padding is at most $2c - 1$ tokens; for a packed batch of variable-length documents the padding can be the larger cost, and the packed document masks travel with the shards as the previous subsection described. A data loader that yields variable lengths and pads each sequence to the context-parallel multiple wastes at most $2c - 1$ tokens per sequence on the position axis, which is negligible at 64k and visible at a few hundred tokens; a loader that packs several documents into one $n$-token row avoids it and pays the document-mask imbalance.

The mesh placement composes the axis with the others. Within a node, the $c$ context ranks form a group whose ring or all-to-all runs on the NVLink switch; across nodes, the group runs the same code on the network. Because the ring's traffic is neighbour-to-neighbour and the all-to-all's is bisection-heavy, a hybrid splits the two: Ulysses over the intra-node axis of degree $c\_1$ and the ring over the inter-node axis of degree $c\_2$, so the head count is divided by $c\_1$ only and the sequence by $c\_1 c\_2$ through the two layouts. The cost model of [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) multiplies the two axes' bytes and adds the parameter-gradient reduction over the combined group; the notebook's composed-layout table carries the entry.

### What the Notebook Measures <a id="cp-notebook" name="cp-notebook"></a>

The notebook asks two questions: does a from-scratch ring attention match dense
attention in its output and all three gradients, and do the ring, all-gather and
all-to-all variants on eight GPUs scale with the sequence as their byte counts
and the overlap condition predict? It has three parts.

The oracle part runs `d2l.ring_attention(q, k, v, group, causal=True,
zigzag=True)` on two to four gloo ranks in float64 against dense attention.
Outputs and $dQ$, $dK$ and $dV$ match within $10^{-9}$; the merge is checked in
random orders at logit scale 900 and on fully masked rows, where the guarded
merge returns zeros rather than NaN; and `CommCounter` bytes of the ring, the
all-gather and the all-to-all variants equal the formulas exactly at $c = 4$.
The balance part counts the mask's work per rank for the contiguous and zigzag
partitions at $c = 8$ as exact sums, then measures per-rank attention time on
the node at 64k tokens, where the zigzag partition should remove the ratio
$15/8$.

The node part runs Qwen3-8B with the library's `context_parallel` (rotate
methods all-gather and all-to-all) and with the from-scratch ring at 16k, 32k
and 64k tokens on eight GPUs with FSDP over the combined mesh; the loss is
chunked in every run because the unchunked logits do not fit beside the state.
`comm_events` bytes per layer are compared with the formulas, and the exposed
fraction of the step is plotted against $n/c$ and the predicted threshold; 128k
tokens is a prediction only, since it does not fit 40 GB at $c = 8$. The
library's offset causal masks differ between SDPA backends, and the fallback is
FlexAttention with a position-based `mask_mod`; on A100 the local block uses
FlashAttention-2. The library's context-parallel API is experimental and
`set_rotate_method` lives in a private module, so the fallback is the
notebook's own all-gather and all-to-all code, with the ring through the library
only if the pin exposes it; the from-scratch ring still verifies correctness.
The reduced T1 configuration is two to four gloo ranks in float64 with sequence
512, hidden size 64, and 8 query and 4 key-value heads, with the timing cells
skipped.

The claims that survive the noise are four: the from-scratch ring matches dense
attention at the stated tolerance; the zigzag partition removes the per-rank
imbalance; exposed communication appears when $n/c$ falls below the predicted
threshold, within a factor of 1.5; and the all-to-all variant moves fewer bytes
than the ring by the predicted factor and needs the head count divisible. A
ring at a moderate sequence length can be slower than FSDP plus tensor
parallelism even though it uses less memory, so a comparison reports both time
and memory, not memory alone.

Two protocol choices keep the claims comparable. The oracle fixes the dense reference's softmax to float64, passes the same logits to both implementations, and compares each gradient tensor separately, since a $dK$ error can hide in the loss while $dQ$ is right; the fully masked row is compared as exact zeros and the logit-900 case is compared in both merge orders and both dtypes. The timing cells run each variant with the same token batch, the same number of warmup steps and a reset peak statistic, and the exposed fraction comes from the timeline of the collective events minus their overlap with compute, not from a step-time difference between two variants; the plotted points carry one standard deviation over five runs, and the predicted threshold is drawn from the committed fits rather than fitted to the timing points. The 64k cells compare `max_memory_allocated` against the key-value and statistics terms plus the linear layers' saved activations, and print the counterfactual of the parameter-gradient reduction beside it: a run that skips that reduction produces a wrong loss after one step, which shows why the 28.7 GB is not optional.

A worked 64k step on the eight-GPU node turns the formulas into times. With $n = 65{,}536$, $c = 8$, $d\_q = 4{,}096$, $d\_{kv} = 1{,}024$ and $\eta F = 200$ TFLOP/s, one rank owns 8,192 query tokens and attends them to 65,536 keys under a causal mask, $n^2/(2c) = 2.68 \times 10^8$ key-value pairs and $4 d\_q = 16{,}384$ FLOPs per pair, so $4.4 \times 10^{12}$ FLOPs per layer, 22 ms of forward compute per layer and 66 ms with the backward, 2.4 s over 36 layers. The block-linear layers on the rank's 8,192 tokens cost $6 P (n/c)/(\eta F) = 2.0$ s per step, so the step is about 4.4 s of compute, and the ring's messages fit inside it. In the ring, each of the seven hops computes one block against the local queries: $4 (n/c)^2 d\_q/2 = 5.5 \times 10^{11}$ FLOPs, 2.75 ms against a 33.6 MB hop, 0.11 ms on a 300 GB/s switch and 2.2 ms on a 15 GB/s network card. The overlap condition $n/c \ge 6{,}700$ is satisfied at 8,192, so even the network card hides the messages -- with a 20 percent margin, which is why a run at 32k tokens with $c = 8$, a local block of 4,096 below the threshold, exposes its hops on the same card. The KV memory per rank is $36 \times 33.6$ MB $= 1.21$ GB, plus the staging buffer and the running log-sum-exps (8,192 queries $\times$ 32 heads $\times$ 4 bytes $\approx 1$ MB per layer), against 9.66 GB for the unsharded sequence; the parameter gradients' all-reduce of 28.7 GB per step is the largest single communication term, and it is overlapped with the backward pass of the linear layers where the schedule allows. Context parallelism at this size is therefore memory and compute balanced; it is not the byte-lightest axis, and the 28.7 GB reduction is the term to remember when composing it with data parallelism.

<!-- Figure slot: fig_lm_par_cp_ring: eight ranks passing key-value blocks around a ring while merging; dK and dV riding with the block in backward. -->
<!-- Figure slot: fig_lm_par_cp_zigzag: the causal mask under contiguous and zigzag partitions, work per rank shaded. -->
<!-- Figure slot: fig_lm_par_cp_scaling: step time and exposed fraction against sequence length for the three variants. -->

### Summary <a id="summary-5" name="summary-5"></a>

- Context parallelism splits one sequence across $c$ ranks, each holding $n/c$
  query tokens and $n/c$ key-value tokens, with every weight replicated.
- Attention over disjoint key sets merges exactly from each set's normalized
  output $O$ and log-sum-exp $L$: the union's output is
  $e^{L\_A - L} O\_A + e^{L\_B - L} O\_B$ with $L = \log(e^{L\_A} + e^{L\_B})$. The merge is associative, commutative, has the empty set as
  identity, and needs a guard for fully masked rows, where a bare ratio of
  exponentials is NaN. It is the two-block form of the online softmax, with
  $L = m + \log s$ and $O = o/s$.
- Ring attention passes each key-value block around $c$ ranks in $c - 1$ steps,
  merging as blocks arrive. Forward moves $2\frac{c-1}{c} n d\_{kv} e$ bytes per
  rank per layer and holds one block of
  $2 (n/c) d\_{kv} e$ bytes; the backward recomputes scores from $O$, $L$, $Q$,
  $K$ and $V$, carries $dK$ and $dV$ with the visiting block, and takes about
  twice the forward bytes and one extra hop.
- A ring step overlaps the local attention when
  $\frac{n}{c} \ge \frac{\kappa \eta F e d\_{kv}}{2 \beta d\_q}$, with
  $\kappa = 2$ under a causal mask; the threshold depends on the local block
  length and the query-to-key-value width ratio, four times lower for Qwen3-8B
  than for MHA.
- Contiguous causal shards give the last rank $(2c - 1)/c$ times the mean work
  ($1.875$ at $c = 8$). The zigzag partition, giving rank $r$ chunks $r$ and
  $2c - 1 - r$, makes every rank's work $2c$ chunk-units; Striped Attention
  balances by round-robin stripes instead.
- Positions must be global, labels must be shifted before sharding, document
  masks and position resets must travel with the shards, and the replicated
  parameters' gradients reduce over the context-parallel group.
- The all-gather moves the ring's bytes in one collective with $c$ times the
  transient KV memory; Ulysses moves $\frac{1 + d\_q/d\_{kv}}{c}$ times the
  ring's bytes in two all-to-alls and requires $c$ to divide the head count.
  Context and tensor parallelism compose on separate mesh axes.
- The merge backward reproduces the dense softmax score gradient $p\_j(\langle \bar O, v\_j - O\rangle + \bar L)$, the same algebra the ring recomputes from stored $O$ and $L$ instead of storing scores.
- The ring's backward moves $(2 + 1/(c-1))$ times its forward bytes, $(2c-1)/(c-1)$: the key-value blocks and their gradients ride together and one extra hop returns each gradient to its owner. At $c = 8$ and 64k tokens on Qwen3-8B the three variants rank Ulysses (10.6 GB) below all-gather (16.9 GB) below ring (26.6 GB) per step.
- Causal efficiency of contiguous shards is $c/(2c-1)$ (0.53 at $c = 8$) and zigzag is 1; the slowest rank paces the whole ring, and packed documents leave a residual imbalance the position-based count misses.
- The replicated parameters' gradient all-reduce over the context group moves $2(c-1)/c \cdot 2P$ bytes, 28.7 GB per step for Qwen3-8B at $c = 8$: larger than the ring's KV traffic at 16k tokens and comparable at 64k.
- Ulysses needs $c$ to divide the head counts (query 32, key-value 8 for Qwen3-8B) and a bisection-rich link; the ring's neighbour traffic crosses slower links and composes with Ulysses in a node-in/ring-across hybrid.
- A ring runs inside a fused FlashAttention kernel by calling it once per visiting block and merging the returned output and log-sum-exp; the backward must differentiate both, the causal skip tests blocks by global position, and straddling blocks use a position-based mask.
- The degree $c$ is set by KV memory ($n/c$), the ring overlap threshold, kernel tile alignment with padding ($2c-1$ tokens at most), and Ulysses's head divisibility; the parameter-gradient reduction grows as $(c-1)/c$, so the smallest $c$ that fits is often best.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(check) The merge on masked rows.** Implement
   `merge_partial_attention` without the `where` guard and show that two fully
   masked sets return NaN. Reproduce the logit-900-and-901 check in both merge
   orders and in float32 and float64, and state which intermediate overflows.
1. **(derive) The ring backward's bytes and hop.** Derive the bytes per rank
   per layer of the backward pass, including the travelling $K$, $V$, $dK$ and
   $dV$ buffers, and explain why it needs one extra hop compared with the
   forward pass.
1. **(derive) Ulysses against the ring.** Derive the factor
   $\frac{1 + d\_q/d\_{kv}}{c}$ for the two forward all-to-alls and evaluate it
   for MHA and for a 4:1 grouping like Qwen3-8B's.
1. **(measure) Transient KV memory.** Measure the peak KV memory per rank of
   the all-gather variant and the ring at 32k tokens and $c = 8$, and compare
   with $2 n d\_{kv} e$ and $2(n/c) d\_{kv} e$.
1. **(measure) Per-rank time under a document mask.** Measure per-rank
   attention time at $c = 8$ with packed sequences and a document mask for
   contiguous and zigzag shards; explain any residual imbalance.
1. **(check) Labels and positions at shard boundaries.** Shift labels after
   sharding instead of before and show the wrong targets at shard boundaries;
   shard the position ids with the tokens and show the effect on the rotary
   angles and the loss.
1. **(open) Context and tensor parallelism on one block.** Combine tensor
   parallelism of degree 2 with context parallelism of degree 4 on the
   transformer block of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel):
   derive the bytes and memory per GPU of the ring and Ulysses forms, and check
   the head-divisibility condition for both.
1. **(derive) The merge gradient identity.** Starting from the two-block merge, derive $\bar O\_A$, $\bar L\_A$ and the score gradient, and verify algebraically that it equals the dense softmax gradient. Check the identity numerically on one query with two keys split across two ranks.
1. **(derive) Backward bytes and the extra hop.** Derive $B\_b = (2 + 1/(c-1)) B\_f$ per rank per layer of the ring, and compute the backward bytes at $c = 2, 4, 8$ for Qwen3-8B at 64k tokens. Compare the ring's forward plus backward with the all-gather's in the variant table.
1. **(derive) Contiguous and zigzag work tables.** For $c = 8$ and $n = 65{,}536$, tabulate each rank's causal work in chunk-units for the contiguous and zigzag partitions, compute the mean and the slowest rank, and convert the slowest rank's work to milliseconds at the chapter's achieved rate.
1. **(measure) Parameter-gradient reduction against KV traffic.** Instrument the 64k run's collectives and compare the measured parameter all-reduce bytes with $2(c-1)/c \cdot 2P$ and with the ring's forward and backward KV bytes. At which sequence length do the two curves cross?
1. **(check) Recorded position ids and labels at 64k.** Run the 64k step with local position ids and with locally shifted labels, separately, and record the loss and the first divergence from the reference. Then restore both and report the tolerance of the matched run.
1. **(measure) Ring and Ulysses on a slower row.** Measure the exposed fraction of the ring and Ulysses at 32k and 64k tokens on the PCIe-pair row and on the NVLink row, and compare with the overlap threshold and with the all-to-all placement argument. Which variant degrades first as the link slows?
1. **(derive) Degree from four constraints.** For Qwen3-8B at $n = 65{,}536$ on a 15 GB/s inter-node link and a 300 GB/s intra-node link, list the feasible degrees $c$ for the ring and for Ulysses under the memory, threshold, tile and divisibility constraints. Choose one degree for a ring across nodes and one for Ulysses inside a node, and justify each.
1. **(check) A detached log-sum-exp.** Wrap the merged log-sum-exp in `.detach()` and compare $dQ$, $dK$ and $dV$ against dense attention at $c = 2$. Report which gradient is wrong, by how much, and whether the loss is affected.
