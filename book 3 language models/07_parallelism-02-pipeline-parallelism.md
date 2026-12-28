# Parallelism Beyond One Node — Part 2 of 4

Part 2 of 4 of [Parallelism Beyond One Node](07_parallelism.md).

## Pipeline Parallelism <a id="sec_lm_pipeline_parallel" name="sec_lm_pipeline_parallel"></a>

[Section 13.6](05_computational-performance.md#sec_multi_gpu_concise) cut a small model in two, one half per GPU, and counted the activation bytes crossing the cut; [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) split every weight matrix so each rank still runs every layer. Pipeline parallelism keeps the layers whole and orders them into $p$ stages, one per device. No weight is shared and no collective runs inside a layer; the only traffic is each microbatch's activations between adjacent stages and its gradients returning.

With four stages and one batch, stage 0 runs, then 1, 2, 3, and three GPUs idle at every moment. Cut the batch into eight microbatches and stage 0 starts microbatch 1 as soon as microbatch 0 moves to stage 1; the pipeline fills, runs with every stage busy, and drains. Devices still wait at the start for work and at the end for the last backward passes, and that waiting is the quantity every schedule here rearranges.

A pipeline's cost is its bubble: the time a device spends waiting for neighbours. Cutting a model into stages buys memory: each stage holds $1/p$ of weights, gradients and optimizer state, so a model that fits no card can fit a node. It costs idle time and activations held between forward and backward. The sections give schedules in order of increasing machinery, track memory, and end with a simulator and point-to-point executor runnable on CPU ranks.

### Stages, Microbatches and the Bubble <a id="pp-bubble" name="pp-bubble"></a>

Write $p$ for stages, $m$ for microbatches, $r$ for a stage's index. Each stage owns a slice of blocks; a microbatch is $b$ sequences of $s$ tokens over a residual stream of width $d$ in $e$ bytes per element, so a boundary message is $b s d e$ bytes. Let $F$ and $B$ be one microbatch's forward and backward time on a stage, first with equal stages. A device's useful work is $m(F + B)$ per step; everything beyond is waiting — the fill at the start, the drain at the end, and any gap the schedule cannot fill.

GPipe is the simplest schedule: every stage runs all $m$ forwards before any backward. Stage 0 sends each microbatch on as it finishes, so the last forward on the last stage ends at $(m + p - 1)F$; the backward travels back stage by stage, ending $(m + p - 1)B$ later. Thus

$$T\_{\text{pipe}} = (m + p - 1)(F + B),$$

each device idles for $(p - 1)(F + B)$, and the bubble fraction is

$$\text{bubble} = \frac{p - 1}{m + p - 1}.$$

Checks: $p = 4$, $m = 1$ gives $3/4$ (one stage computes, three wait); $p = 4$, $m = 8$ gives $3/11$. With $F = 1$, $B = 2$, the simulator's makespans for $(p, m) = (4, 8), (4, 16), (8, 16)$ are 33, 57 and 69, each the closed form. When $m < p$, some stages have no work for part of the step and the bubble stays at least one half; for large $m$ the fraction falls like $(p - 1)/m$ but never reaches zero, and each microbatch adds hand-off and kernel-launch overhead. A hand-off also carries the link's fixed latency $\alpha$ ([Section 22.5](06_hardware.md#sec_lm_server_paths)); when $F$ is not much larger than $\alpha$, latency sets the pace, and the simulator charges $\alpha$ per message. A pipeline combined with sharded state ([Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)) pays one more per-microbatch cost: each forward re-gathers the stage's weights.

The useful fraction is $m/(m + p - 1)$ per device: $1/2$ at $m = p - 1$, $2/3$ at $m = 2p$, $10/11$ at $m = 10p$; each extra microbatch buys less and less bubble.

At fixed batch, microbatch count has a cost the bubble formula hides. Split a stage's forward time into a fixed part $c\_0$ (launches, hand-off) and a per-token part: $F(b) = c\_0 + f b$ with $b = B/m$, and take backward alike. Step time is then $(m + p - 1)(c + c'/m)$, whose derivative vanishes at

$$m^\ast = \sqrt{\frac{(p - 1) c'}{c}},$$

so the best count grows as the square root of fixed over per-token cost, provided $m \ge p$. The simulator's sweep over $m$ at fixed batch is the measured version of this rule.

The formulas are special cases of a longest-path calculation. For microbatch $j \in \\{0, \ldots, m-1\\}$ and stage $r \in \\{0, \ldots, p-1\\}$, the forward node $F(j, r)$ of duration $F\_r$ can start when two predecessors finish: microbatch $j-1$ on the same stage (forwards run in order) and microbatch $j$ on stage $r-1$ (the activation arrives). Its completion time is

$$C\_F(j, r) = \max\left(C\_F(j-1, r),\ C\_F(j, r-1)\right) + F\_r + \alpha,$$

with $C\_F(-1, \cdot) = C\_F(\cdot, -1) = 0$ and $\alpha$ charged per boundary. For equal stages and $\alpha = 0$, $C\_F(j, r) = (j + r + 1) F$, so the last forward finishes at $(m + p - 1)F$; the mirror backward recurrence from $C\_F(m-1, p-1)$ gives $(m + p - 1)(F + B)$ for both GPipe and 1F1B. The same two-predecessor rule handles unequal stages exactly in $O(mp)$; the simulator is that loop with backward nodes added, and its critical path sets the step time.

Latency enters twice — along the $p-1$ forward boundaries of the fill and the $p-1$ backward boundaries of the drain — so

$$T\_{\text{pipe}} \approx (m + p - 1)(F + B) + 2(p - 1)\alpha.$$

For large $m$ this is a fixed cost disappearing in the bubble fraction; for small $m$ or $F$ close to $\alpha$ it is visible. $F/\alpha$ is the pipeline's analogue of the message-size crossover of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel): below it no schedule hides the hand-off, because a stage's work is shorter than the time its neighbours need to send the next activation.

### GPipe and 1F1B <a id="pp-schedules" name="pp-schedules"></a>

GPipe keeps all $m$ microbatches' saved activations on every stage until backward. The 1F1B schedule (one forward, one backward) begins backward as soon as a microbatch's gradient can arrive. Its restriction: stage $r$ runs $\min(m, p - r - 1)$ warm-up forwards, alternates one forward and one backward, then finishes the owed backwards. The last stage has no warm-up; the first has the longest. For $m = 8$ on four stages, the warm-up counts are 3, 2, 1, 0.

Both schedules share the bubble: a backward of microbatch $j$ on stage $r$ waits for microbatch $j$'s backward on stage $r+1$, which waits for the last forward on stage $p-1$, which waits for stage 0's $m$ forwards. The same chain bounds both, so with equal stages both have makespan $(m + p - 1)(F + B)$, idle time $(p - 1)(F + B)$ per device, and bubble $(p - 1)/(m + p - 1)$. 1F1B changes activation residency: GPipe holds $m$ microbatches on each stage; 1F1B's stage $r$ holds at most $p - r$ (warm-up plus one in steady state). With $a$ bytes per microbatch per stage, the peak falls from $m a$ to $(p - r)a$ — on the first stage at $p = 4$, $m = 8$, from $8a$ to $4a$. The frequent claim that 1F1B has a smaller bubble than GPipe is false; it has smaller memory at the same step time. Activation checkpointing composes with both, lowering $a$ at one extra forward per stage without changing the bubble.

| schedule | bubble (equal stages) | saved activations on stage $r$ | cost beyond compute |
|---|---|---|---|
| GPipe | $(p - 1)(F + B)$ | $m$ microbatches | none |
| 1F1B | $(p - 1)(F + B)$ | at most $p - r$ microbatches | none |
| interleaved, $v$ chunks | about $(p - 1)(F + B)/v$ | about $v$ times 1F1B | $v$ times the boundary messages |
| zero bubble | $(p - 1)(F + B\_i - W)$ as an envelope | at most $p - r$ | split backward, weight versions |

Stage $r$ holds $w\_r = \min(m, p - r - 1)$ saved activations before its first backward; in steady state the count is $w\_r + 1 = p - r$ when $m \ge p - r - 1$. At $p = 4$, $m = 8$, peaks are 4, 3, 2, 1 microbatches — the first stage's peak sizes the memory plan. GPipe's count is $m$ on every stage; recomputation lowers both peaks without changing bubble.

Numbers: at $34 b s d$ saved activation bytes per layer ([Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel)), a nine-block Qwen3-8B stage holds $9 \times 34 \times 256 \times 4{,}096 = 321$ MB per microbatch at $b s = 256$. GPipe at $m = 8$ holds 2.57 GB per stage (5.13 GB at $m = 16$); 1F1B holds 4, 3, 2, 1 microbatches on stages 0–3, 1.28 GB peak. Sequence parallelism divides the term by $t$; checkpointing divides by recomputed layers. `PipelineSim` returns per-stage peak microbatches.

### Pipelines in a Data-Parallel Job <a id="pp-data-parallel" name="pp-data-parallel"></a>

A pipeline of $p$ stages is one model replica; data parallelism is the outer axis. Lay the world out as a grid of $p$ stages by $k$ replicas: rank $(r, c)$ runs stage $r$ of replica $c$, the pipeline group of replica $c$ is $\\{(0, c), \ldots, (p-1, c)\\}$, and the data-parallel group of stage $r$ is $\\{(r, 0), \ldots, (r, k-1)\\}$. Placement follows the mesh of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs): the pipeline axis wants point-to-point traffic across a slower link, the data-parallel axis a gradient-sized exchange once per step.

Each replica has $m$ microbatches of $N/k$ tokens, so the global batch is $m \times$ per-replica microbatch $\times k$, and every replica runs the same schedule. In backward, stage gradients reduce across the $k$ replicas before the optimizer steps: one all-reduce of the stage's gradient summed over its microbatches. In the first common ordering, each replica accumulates over its microbatches and all-reduces once at step end, overlapped with the last backwards where possible, at the ring volume once per step. In the second, accumulation is sharded with FSDP so reduce-scatter happens as each stage's last microbatch completes; the volume is the same and persistent state falls by $1/k$ per rank — the composition with [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) that fits a large stage. That ordering must keep FSDP all-gathers in the same collective order on every replica (each microbatch's forward re-gathers the weights), and a replica running a different number of microbatches shifts its process groups' sequence.

### Interleaved Stages <a id="pp-interleaved" name="pp-interleaved"></a>

A device can own $v$ chunks of layers instead of one block. Chunk 0 of every device forms one virtual pipeline, chunk 1 another, and so on; a device runs chunk 0's forward for a microbatch, sends it on, and while it is in flight runs chunk 1 for another microbatch. There are now $p v$ virtual stages on $p$ devices, and the bubble is that of a longer pipeline divided by the chunks sharing a device: for $m$ microbatches the fraction falls from $(p - 1)/(m + p - 1)$ to about $(p - 1)/(v m + p - 1)$. With $p = 4$, $v = 2$, $m = 8$ these are $3/11$ and $3/19$, roughly half; the ideal saving is $v$.

The price: every stage boundary is crossed once per chunk per microbatch, so messages multiply by $v$ (each paying latency $\alpha$), and each chunk has activations in flight in its own virtual pipeline, so saved activations multiply up to $v$ times the 1F1B figure. Interleaving also appears to require blocks to divide evenly; Megatron-LM assumes an even split, while Llama 3's flexible grouping allows uneven blocks and balances against measured per-stage times.

The formula follows from a smaller stage: a chunk costs $(F + B)/v$ per microbatch, and chunk $i$ of every device forms a $p$-stage virtual pipeline with bubble $(p - 1)(F + B)/v$. Device work is $v \cdot m (F + B)/v = m(F + B)$, so its time is work plus one virtual bubble and the fraction is

$$\frac{(p - 1)(F + B)/v}{m(F + B) + (p - 1)(F + B)/v} = \frac{p - 1}{v m + p - 1},$$

the plain fraction with $m$ replaced by $v m$. The correspondence is exact only if every chunk costs the same and every microbatch is in every virtual pipeline; interleaving unequal chunks or flushing one pipeline before the next departs from it.

In the Megatron-LM layout device $r$ owns chunks $r, r + p, \ldots, r + (v - 1)p$ of the $p v$ layer-ordered chunks; virtual pipeline $i$ is $i p, \ldots, i p + p - 1$, one chunk per device. Assignment does not change the bubble, only $p$, $v$ and $m$ do. For 36 blocks, $p = 4$, $v = 2$, the eight chunks do not divide evenly (4.5 blocks each), needing divisible blocks or uneven-chunk balancing.

Each microbatch crosses every stage boundary once per chunk forward and once backward, so an interior device exchanges $2 v m b s d e$ bytes per step against $2 m b s d e$ for one chunk — at $b s = 256$, $d = 4{,}096$, $e = 2$, $v = 2$, $m = 8$, 67 MB against 34 MB. Activation residency can reach $v$ times 1F1B; libraries keep the peak near 1F1B by interleaving chunks within the device's action list, and the notebook compares against both bounds.

### Zero-Bubble and Bidirectional Schedules <a id="pp-zero-bubble" name="pp-zero-bubble"></a>

A layer's backward is two products with different destinations: the input gradient $B\_i$ must be sent to the previous stage, while the weight gradient $W$ stays and feeds the optimizer. Treating them as one block of length $B = B\_i + W$ makes the previous stage wait for work it does not need. The zero-bubble schedule sends only $B\_i$ back and runs $W$ in slots that would otherwise idle. When idle slots hold the weight-gradient work (motivating case $F = B\_i = W = 1$, $B = 2$), idle time per device falls from $(p - 1)(F + B)$ to

$$(p - 1)(F + B\_i - W),$$

which at unit costs is $p - 1$ against $3(p - 1)$: for $p = 4$, $m = 8$, a makespan of 27 against 33. That is a lower envelope, not a law: when slots and weight work do not line up the schedule cannot pack them, and the simulator is authoritative (at $(F, B\_i, W) = (1, 1.2, 0.8)$ the two disagree). The price is bookkeeping: a weight gradient computed slots late belongs to older weights, requiring weight-version tracking (PipeDream), and the optimizer waits for the last $W$. PyTorch ships the split backward as `ScheduleZBVZeroBubble` and `ScheduleInterleavedZeroBubble`. A bidirectional schedule — DualPipe, used by DeepSeek-V3 — keeps two streams of microbatches moving in opposite directions, so one stream's forward fills the other's backward slots; it needs the stage's weights and two directions of activation buffers alive at once, plus weight-version bookkeeping. This section describes it and does not simulate it.

### Weighing the Stages <a id="pp-balance" name="pp-balance"></a>

Real stages have unequal $F$ and $B$: the first holds the embedding (lookup costs memory traffic, no matrix product), the last holds the output head and loss. The head's product over vocabulary $V$ and width $d$ costs $2 V d$ FLOPs per token. For Qwen3-8B, $V = 151{,}936$, $d = 4{,}096$, $P\_L = 193$ million, so the head's forward is $V d / P\_L = 3.2$ times a block's forward $2 P\_L$ FLOPs, and backward doubles it; an equal four-stage split leaves the last stage about three blocks heavier.

`d2l.pp_costs` and `d2l.balance_stages` replace equal-count splitting: the notebook calibrates each stage's $F\_r$, $B\_{i,r}$ and $W\_r$ once on the node and commits them to `lm-pp-calibration`; `balance_stages` chooses block counts minimizing the slowest stage, moving a block off the head stage, with no divisibility requirement (like Llama 3's flexible grouping). Pipeline parallelism sits beside tensor parallelism as the other axis that cuts a model: $\rho\_{\text{TP}}$ is fixed by width, degree and link and independent of tokens, whereas the bubble depends on $m$ and vanishes only as $m$ grows; a stage boundary carries activations, not weights, making pipeline parallelism cheaper across a slow link.

In block-equivalents, the head adds $V d / P\_L = 3.22$; an equal 9/9/9/9 split loads the last stage with 12.22 against nine, losing a third of the step at the pipeline's end. Moving one block gives 10, 9, 9, 11.22; moving another gives 10, 10, 9, 10.22, within 4 percent of the continuous lower bound $39.22/4 = 9.81$. The balanced integer partition is found by moving blocks from heaviest to lightest until no move lowers the maximum, the discrete form of `d2l.balance_stages`; the embedding adds memory and lookup time rather than FLOPs.

Memory adds a second weight. At 16 bytes of state per parameter, an interior stage of nine Qwen3-8B blocks holds $9 \times 193 = 1.74$ billion parameters, 27.8 GB, while the last stage of the equal split holds those nine blocks plus the $151{,}936 \times 4{,}096 = 622$ million head parameters, 37.7 GB, and the first holds the same 622 million embedding parameters, another 37.7 GB — no room for activations on a 40 GB card. The 10/10/9/7+head partition gives the first stage 1.93 billion parameters (30.9 GB), nine-block interiors 27.8 GB, and the last 1.97 billion (31.6 GB), all with headroom. `d2l.balance_stages` takes both FLOP cost and parameter count because they can disagree.

### A Worked Step: Four Stages at Batch 4,096 <a id="pp-worked" name="pp-worked"></a>

Take Qwen3-8B on $p = 4$ stages, per-replica batch 4,096 split into $m = 8$ microbatches of 512, $\eta F = 200$ TFLOP/s, and the balanced 10/10/9/7 partition with embedding on stage 0 and head on stage 3. A block's forward on a microbatch is $2 P\_L T\_{\text{mb}} = 2 \times 193 \times 10^6 \times 512 = 1.98 \times 10^{11}$ FLOPs, so 0.99 ms at 200 TFLOP/s; a stage of $n$ block-equivalents has $F = 0.99 n$ ms and $B = 1.98 n$ ms.

| stage | block-equivalents $n$ | $F$ (ms) | $B$ (ms) | state (GB) | saved activations per microbatch (MB) |
|---|---|---|---|---|---|
| 0 (embedding + 10 blocks) | 10 | 9.9 | 19.8 | 30.9 | 713 |
| 1 (10 blocks) | 10 | 9.9 | 19.8 | 30.9 | 713 |
| 2 (9 blocks) | 9 | 8.9 | 17.8 | 27.8 | 642 |
| 3 (7 blocks + head) | 10.22 | 10.1 | 20.2 | 31.6 | $7 \times 642 / 9 = 499$ |

With average $F = 9.7$ ms and $B = 19.4$ ms, $T\_{\text{step}} = (m + p - 1)(F + B) = 11 \times 29.1 = 320$ ms; useful work is $m(F + B) = 233$ ms and the 87 ms bubble is $3/11 = 27$ percent. The calibrated simulator differs slightly because the head stage ends the chain. Throughput is $4{,}096 / 0.320 = 12{,}800$ tokens per second; one GPU could run the whole model at $2 \times 10^{14}/(6 \times 7.57 \times 10^9) = 4{,}400$ tokens per second (7.57 billion excludes the embedding lookup), so bubble-free four GPUs would give 17,600 and the pipeline keeps 73 percent, as $m/(m + p - 1)$ predicts.

Memory: at $34 b s d$ per layer ([Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel)), a ten-block stage holds $10 \times 34 \times 512 \times 4{,}096 = 713$ MB per microbatch, so GPipe at $m = 8$ holds 5.7 GB on the first stage; 1F1B holds four microbatches there (2.85 GB) and at most one on the last. State is 30.9 GB on stages 0–1 and 31.6 GB on the head stage, giving about 34 GB of a 40 GB card with chunked loss (unchunked logits over 512 tokens would be 0.78 GB). Checkpointing lowers 2.85 GB to 160 MB.

Bytes are the smallest term: a boundary message is $T\_{\text{mb}} d e = 512 \times 4{,}096 \times 2 = 4$ MiB, and an interior stage exchanges $2 m$, 64 MiB in 320 ms, about 0.2 GB/s — a thousandth of NVLink and under two percent of a 15 GB/s NIC. Tensor parallelism of degree 8 on the same batch moves 8.4 GB per step per rank over 36 layers, more than a hundred times as much: TP pays per layer per rank, pipeline parallelism per boundary per microbatch.

### A Schedule Simulator and an Executor <a id="pp-simulator" name="pp-simulator"></a>

`d2l.pipeline_schedule(policy, p, m, v)` takes a policy in {`gpipe`, `1f1b`, `interleaved`, `zero_bubble`} and returns each stage's ordered `("F", j)` and `("B", j)` actions; `d2l.PipelineSim` with per-stage costs from `d2l.pp_costs` returns makespan, bubble fraction and per-stage peak activation count; `d2l.plot_gantt` draws the timeline. With $F = 1$, $B = 2$ the makespans are exactly the closed forms; with calibration it is the predictor the notebook checks.

`d2l.PipelineRunner` executes the same action lists on $p$ ranks over gloo or NCCL: each rank posts a non-blocking receive for the next microbatch's activation, runs the action, and posts a non-blocking send; the action plan is the simulator's, so a golden-schedule test compares slot composition in the live run with the plan. The scalar that matters is the loss weight: microbatch $j$ with $n\_j$ target tokens is scaled by $n\_j / \sum\_k n\_k$ before backward, so gradients sum to the full batch's gradient including the unequal last microbatch.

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

On four gloo ranks in float64, `PipelineRunner` with GPipe and 1F1B matches a single-process full-batch reference within $10^{-9}$ in loss and every parameter gradient, including an unequal last microbatch; `CommCounter` counts $2 m b s d e$ bytes per interior stage per step. Because `d2l.GPT` ties embedding and head, the oracle builds an untied four-layer stack from `d2l.TransformerBlock`.

The action lists are also the test oracle: slot records in the live run must equal the simulator's plan before any loss is compared. Invariants: forwards visit stages in order, backwards reverse order, each stage runs a microbatch's forward before its backward, and no two actions of one stage share a slot; one golden-schedule test checks both GPipe and 1F1B.

### Point-to-Point Mechanics and Deadlock Freedom <a id="pp-p2p" name="pp-p2p"></a>

Three rules keep a point-to-point pipeline deadlock-free. First, every rank posts the receive before or concurrently with the peer's send: the executor posts `irecv` for the next activation before the action that produces a message, waiting only when the tensor is needed. Second, each message carries a tag identifying microbatch and direction, because same-shaped microbatches are indistinguishable; `isend` and `irecv` match by source, destination and tag ([Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs)), so a receive for microbatch $j$ cannot consume $j+1$'s activation. Third, a buffer stays owned by the filling action until its send completes: keep a `Work` handle per send and wait before reuse, or allocate per microbatch; reuse causes a data race whose symptom is a drifting loss, not an error.

`dist.batch_isend_irecv` packages a list of `P2POp` objects into one call, letting the runtime order opposite-direction pairs without reasoning about whether a send and receive on one stream deadlock; a stage pairs one `P2POp(dist.isend, act, tag=...)` with one `P2POp(dist.irecv, buf, tag=...)`, and works are waited in schedule order. NCCL implements point-to-point as copies on the same communicator; the notebook runs four-rank gloo and T3 NCCL with the same action list.

An interior stage sends $m$ forward and $m$ backward messages of $b s d e$ bytes, $2 m b s d e$ per step; end stages exchange half. Message latency adds about $2(p - 1)\alpha$ on fill and drain; excess step time over the byte formula of that size is latency-bound. Sends overlap compute because they are posted before the next action; the profiler shows them beside or between compute events. Slot records catch wrong tags or buffer reuse; bitwise-equal losses across two same-seed runs catch a missing wait.

### What the Notebook Measures <a id="pp-notebook" name="pp-notebook"></a>

The notebook asks whether the simulator predicts step time and peak activation memory of a four-stage Qwen3-8B run under the four schedules within 10%, and whether point-to-point runs match a one-process gradient. T0 checks `pipeline_schedule` makespans, bubble and per-stage peaks against the closed forms (33, 57, 69 for $F = 1$, $B = 2$). The oracle runs `PipelineRunner` with GPipe and 1F1B on four gloo float64 ranks against the full-batch reference on a four-layer `TransformerBlock` stack, matching loss and gradients within $10^{-9}$ with an unequal last microbatch; the byte counter equals $2 m b s d e$ per interior stage. The calibration and node part measures Qwen3-8B on four stages of nine blocks, records $F$, $B\_i$, $W$ to `lm-pp-calibration`, compares `balance_stages` with 9/9/9/9, and runs `torch.distributed.pipelining` with GPipe, 1F1B, interleaved and zero-bubble at $m \in \\{4, 8, 16\\}$; stage memory on 40 GB is tight, so the fallback is sequence length 2,048. The reduced T1 configuration is four gloo ranks with sleep-calibrated costs ($F = 20$ ms, $B = 40$ ms). Claims: measured bubble within 10% of the simulator at each $m$, GPipe's peak activating memory exceeding 1F1B's by the predicted factor, and the trimmed partition lowering the slowest stage as predicted.

<!-- Figure slot: fig_lm_par_pp_gantt: three schedules on four stages, the bubble shaded. -->
<!-- Figure slot: fig_lm_par_pp_memory: activations in flight per stage for GPipe and 1F1B. -->
<!-- Figure slot: fig_lm_par_pp_bubble: bubble against m for the four schedules, predicted and measured. -->

<!-- Figure slot: fig_lm_par_cp_ring: eight ranks passing key-value blocks around a ring while merging; dK and dV riding with the block in backward. -->
<!-- Figure slot: fig_lm_par_cp_zigzag: the causal mask under contiguous and zigzag partitions, work per rank shaded. -->
<!-- Figure slot: fig_lm_par_cp_scaling: step time and exposed fraction against sequence length for the three variants. -->

### Summary <a id="summary-4" name="summary-4"></a>

- Pipeline parallelism puts $p$ stages on $p$ devices and cuts the batch into $m$ microbatches; its cost is the bubble.
- Equal stages give both GPipe and 1F1B makespan $(m + p - 1)(F + B)$, idle time $(p - 1)(F + B)$ and bubble $(p - 1)/(m + p - 1)$ ($3/4$ at $m = 1$, $3/11$ at $m = 8$). 1F1B warms up $\min(m, p - r - 1)$ forwards then alternates, and holds at most $p - r$ microbatches of activations instead of $m$.
- Interleaving $v$ chunks forms $p v$ virtual stages, cutting the bubble by about $v$ at $v$ times the boundary messages and activations.
- Splitting backward into $B\_i$ and $W$ gives the zero-bubble envelope $(p - 1)(F + B\_i - W)$ with weight-version bookkeeping and necessary condition $m W \le (p - 1)(F + B)$.
- The head adds $V d / P\_L \approx 3.2$ block-equivalents, so equal splits make the last stage the bottleneck; `d2l.balance_stages` balances calibrated time and state. The makespan is the longest path through the $(j, r)$ nodes; latency adds $2(p - 1)\alpha$; fixed-batch GPipe activations are independent of $m$ while 1F1B's peak falls as $(p - r)N/m$.
- A pipeline sits in a grid of $k$ data-parallel replicas that all-reduce each stage's gradient once per step, giving state $16P/(p k t)$. `pipeline_schedule`, `PipelineSim` and `PipelineRunner` match the closed forms and the full-batch gradient within $10^{-9}$; the executor posts receives before sends, tags messages, and waits on sends before buffer reuse.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(check) The same bubble.** Show GPipe and 1F1B share makespan $(m + p - 1)(F + B)$, count peak resident microbatches on stage $r$, and refute the smaller-bubble claim.
1. **(derive) Stage balance.** For 36 blocks on 4 stages with head $V = 151{,}936$ by $d = 4{,}096$, compute the last stage's block-equivalents under 9/9/9/9 and correct it.
1. **(derive) Interleaved bubble and messages.** Derive $(p - 1)/(v m + p - 1)$ for $p = 4$, $v = 2$, $m = 8$ and count boundary messages per stage.
1. **(measure) Activation memory.** Measure GPipe and 1F1B saved activations at $p = 4$, $m = 8$; compare with $m a$ and $(p - r)a$ and the effect of checkpointing.
1. **(check) Zero-bubble failure.** Simulate $(F, B\_i, W) = (1, 1.2, 0.8)$, compare with $(p - 1)(F + B\_i - W)$, and name the slot the weight work cannot fill.
1. **(derive) Longest path with latency.** Evaluate the recurrence for $p = 3$, $m = 2$, $F = 1$, $B = 2$, $\alpha = 0.5$ and compare with $(m + p - 1)(F + B) + 2(p - 1)\alpha$.
1. **(derive) Microbatch count.** With $F(b) = c\_0 + f b$, $B = 2F$, derive $m^\ast$ for $c\_0 = 0.1$, $f N = 1$, $p = 8$ and the 1F1B peak at $m^\ast$.
1. **(derive) Stage state.** Tabulate state for 9/9/9/9 and 10/10/9/7 with the 622-million-parameter embedding and head; find the fewest blocks fitting 40 GB with 8 GB of activations.
1. **(check) Tag and buffer misuse.** Remove the microbatch tag and run GPipe with $m = 4$; what catches the bug? Then reuse a send buffer without waiting.
1. **(open) Bidirectional schedule.** Add a DualPipe-style policy and report its bubble and memory against 1F1B.

## Context Parallelism <a id="sec_lm_context_parallel" name="sec_lm_context_parallel"></a>

[Section 23.4](#sec_lm_pipeline_parallel) cut the model into stages and [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) cut its matrices; neither shortens a sequence. At long context one sequence's activations outgrow a card: for Qwen3-8B at $n = 65{,}536$, one attention layer's keys and values take $2 H\_{kv} d\_h e = 2 \cdot 8 \cdot 128 \cdot 2 = 4{,}096$ bytes per token, or $147{,}456$ bytes per token over 36 layers — 9.66 GB for the sequence and 256 MiB per layer — more than a 40 GB card's activation share allows beside the training state, and the attention's $n^2$ work does not fit one GPU in time either. Context parallelism splits the sequence across $c$ ranks: each holds $n/c$ query tokens and the keys and values of $n/c$ tokens, with every weight replicated. Every query still attends to every key, so the blocks must meet.

Attention of $n$ queries on $n$ keys with an average causal half costs $2 n^2 d\_q$ FLOPs forward per layer: the full square is $4 n^2 d\_q$ — two for $Q K^{\mathsf{T}}$ and two for the weighted sum of values, each $2 n^2 d\_q$ with $d\_q = H d\_h = 4{,}096$ — and the causal mask halves it. At 65,536 tokens that is $2 \times 4.295 \times 10^9 \times 4{,}096 = 3.52 \times 10^{13}$ FLOPs per layer, 176 ms at 200 TFLOP/s and 6.3 s for the 36-layer forward on one GPU, before backward adds twice. FSDP and tensor parallelism divide weights and per-token activations, but a full attention matrix (or even recomputed fused scores) leaves one rank work proportional to $n^2$, not divided by $c$ unless queries and keys split together. Context parallelism divides the sequence, its attention work and its key-value cache into $c$ pieces: the key-value term is linear in $n$ (the memory problem) and the attention term quadratic (the time problem), and a long-context plan must address both.

The section proceeds: [Partial Results and Their Merge](#cp-merge) derives the exact merge over disjoint key sets; [Ring Attention](#cp-ring) passes keys and values around a ring; [Causal Load Balance](#cp-zigzag) fixes causal imbalance; [Variants and Their Bytes](#cp-variants) compares ring, all-gather and all-to-all; [What Travels with a Shard](#cp-shards) lists the positions, labels, masks and gradients that follow the split. The notebook checks outputs, gradients and byte counts on two to eight GPUs.

### Partial Results and Their Merge <a id="cp-merge" name="cp-merge"></a>

For one query and a key set $S$ with scores $a\_j$, write attention as a log-sum-exp and normalized output,

$$L\_S = \log \sum\_{j \in S} \exp(a\_j), \qquad O\_S = \sum\_{j \in S} \exp(a\_j - L\_S) v\_j.$$

The weights $\exp(a\_j - L\_S)$ are the softmax over $S$. For two disjoint sets $A$ and $B$, the union's statistics are

$$L = \log\left(e^{L\_A} + e^{L\_B}\right), \qquad O = e^{L\_A - L} O\_A + e^{L\_B - L} O\_B,$$

and the weights sum to one since $(e^{L\_A} + e^{L\_B})/e^L = 1$. The merge is exact: the softmax over the union rewritten around the two normalizers. It is associative and commutative — $L$ is the log-sum-exp of the union, $O$ the weighted mean of values — so blocks merge in any order; the empty set is the identity with $L = -\infty$ and $O = 0$. The running statistics $(m, s, o)$ of [Section 10.5](02_attention-02-positional-information.md#sec_attention-at-scale) are the same object: $L = m + \log s$ and $O = o/s$. This is the two-block online-softmax recurrence.

Fully masked rows (padding, or a query block wholly above the causal diagonal) make $L\_A = L\_B = -\infty$, where $\exp(L\_A - L)$ is NaN. One `where` makes the empty side contribute zero:

```python
def merge_partial_attention(o_a, lse_a, o_b, lse_b):
    lse = torch.logaddexp(lse_a, lse_b)
    w_a = torch.where(lse == -float("inf"), 0.0, torch.exp(lse_a - lse))
    w_b = torch.where(lse == -float("inf"), 0.0, torch.exp(lse_b - lse))
    return w_a[..., None] * o_a + w_b[..., None] * o_b, lse
```

Keeping the log-sum-exp keeps numbers in range: with logits 900 and 901, a direct $\exp(901)$ overflows float32 and float64, while the merge matches dense softmax and gives weights $0.731$ and $0.269$.

The backward uses the same weights: with upstream gradients $dO$ on output and $dL$ on log-sum-exp, $\bar O\_A = w\_A dO$ and $\bar L\_A = w\_A\left(dL + \langle dO, O\_A - O\rangle\right)$ from $\partial O/\partial L\_A = w\_A(O\_A - O)$, and symmetrically for $B$. Inside block $A$, with $p\_{A,j} = \exp(a\_j - L\_A)$, $\partial O\_A/\partial a\_j = p\_{A,j}(v\_j - O\_A)$ and $\partial L\_A/\partial a\_j = p\_{A,j}$,

$$\frac{\partial \mathcal{L}}{\partial a\_j} = p\_{A,j}\left(\langle \bar O\_A, v\_j - O\_A\rangle + \bar L\_A\right).$$

Substituting the weights gives $w\_A p\_{A,j} = \exp(a\_j - L) = p\_j$, the global softmax weight, and

$$\frac{\partial \mathcal{L}}{\partial a\_j} = p\_j\left(\langle \bar O, v\_j - O\rangle + \bar L\right),$$

the dense softmax backward: a block need not know how many other keys exist, only the merged $O$ and its own global weights. This is why the ring's manual backward and autograd through the merge agree to the last bit, and why the memory-efficient backward stores only $O$, $L$ and the queries, recomputing scores against visiting blocks instead of storing an $n \times n$ matrix per head.

### Ring Attention <a id="cp-ring" name="cp-ring"></a>

Put $c$ ranks on a ring. Rank $r$ owns query block $r$ (of $n/c$ tokens) and initially the key-value block of the same tokens. In each step, every rank sends its current key-value block to its neighbour in one direction and receives from the other, computes attention of its local queries against the visiting block, merges the partial $(O, L)$ into the running state, and passes the block on. After $c - 1$ steps each rank has merged all $c$ blocks and holds the exact output for its queries. At $c = 8$ there are seven steps, the blocks visiting the eight ranks in cyclic order.

One key-value block is $2 (n/c) d\_{kv} e$ bytes (keys and values together, $d\_{kv}$ the key-value width over all key-value heads). The forward moves $2 \frac{c-1}{c} n d\_{kv} e$ bytes per rank per layer — the same total as an all-gather of all blocks, but in $c - 1$ overlapping steps — and holds one block plus an arriving buffer, instead of the full $2 n d\_{kv} e$.

The backward stores the merged $O$, $L$ and local queries from forward, recomputes scores, runs the ring in reverse, and carries $dK$ and $dV$ accumulations with each visiting block; after the last hop each block returns to its owner with the summed gradient, while $dQ$ accumulates locally. A hop carries $4 (n/c) d\_{kv} e$, $c - 1$ hops move $2 B\_f$, and one extra hop returns each gradient block, so the backward traffic per rank per layer is

$$B\_b = \frac{4(c-1)+2}{c} n d\_{kv} e = \left(2 + \frac{1}{c-1}\right) B\_f.$$

At $c = 8$ the factor is $15/7 = 2.14$; Qwen3-8B at $n = 65{,}536$ has $d\_{kv} = 8 \cdot 128 = 1{,}024$ and a block of $2 \cdot 8{,}192 \cdot 1{,}024 \cdot 2 = 33.6$ MB, so the forward moves $7/8$ of the sequence's keys and values: 235 MB per rank per layer, 8.4 GB over 36 layers, roughly doubling to 503 MB per layer (18.1 GB per step) in backward. The block held per rank per layer is 33.6 MB against the unsharded layer's 256 MiB — the factor $c$ saved.

Whether a hop hides behind local attention compares two times: attention of $n/c$ queries against $n/c$ keys costs $4 (n/c)^2 d\_q$ FLOPs with every pair attended ($d\_q$ the query width over all heads), or half causally ($\kappa = 2$). The $2(n/c)d\_{kv}e$ send at rate $\beta$ overlaps when

$$\frac{4 (n/c)^2 d\_q}{\kappa \eta F} \ge \frac{2 (n/c) d\_{kv} e}{\beta}
\quad\Longleftrightarrow\quad
\frac{n}{c} \ge \frac{\kappa \eta F e d\_{kv}}{2 \beta d\_q}.$$

The threshold depends only on local block length $n/c$ and the ratio $d\_{kv}/d\_q$. Qwen3-8B has $d\_q/d\_{kv} = 4$, so its threshold is four times lower than an MHA model's: at $\eta F = 200$ TFLOP/s, $\kappa = 2$, $e = 2$, about 6,700 tokens per rank on a 15 GB/s link and about 330 on a 300 GB/s NVSwitch link. With the link's latency $\alpha$, the condition becomes

$$\frac{4 (n/c)^2 d\_q}{\kappa \eta F} \ge \alpha + \frac{2 (n/c) d\_{kv} e}{\beta},$$

a quadratic in $n/c$: small blocks are latency-exposed, so a cross-node ring wants the largest local blocks memory allows.

Three schedule details. Visit order: with rank $r$ sending to $r + 1$ and receiving from $r - 1$, the block arriving at rank $r$ at step $t$ is $(r - t) \bmod c$; for $c = 4$:

| rank | step 0 | step 1 | step 2 | step 3 |
|---|---|---|---|---|
| 0 | 0 | 3 | 2 | 1 |
| 1 | 1 | 0 | 3 | 2 |
| 2 | 2 | 1 | 0 | 3 |
| 3 | 3 | 2 | 1 | 0 |

Only the diagonal block is already local. The symmetric schedule is deadlock-free if receives precede sends or are issued with `batch_isend_irecv` ([Section 23.4](#sec_lm_pipeline_parallel)). Double buffering overlaps the processed block's send with the next block's compute, needing two buffers, $4(n/c)d\_{kv}e$ bytes; step $t+1$'s sends/receives are posted before computing step $t$. The causal skip: a query in block $r$ attends only key blocks $\le r$ and its own lower triangle, so block $k > r$ is skipped by the kernel — saving compute, not bytes, since it still circulates. Under contiguous shards this gives the $r + 1/2$ imbalance below.

### Running Inside a FlashAttention Kernel <a id="cp-flash" name="cp-flash"></a>

A fused attention kernel returns partial results as a triple: an output, a log-sum-exp, and running tile statistics. A FlashAttention-2 kernel called on a query block of $B\_q$ tokens and a key-value block of $B\_k$ tokens returns $O\_r$ and $L\_r$ per query row and head; calling it once per visiting block in the ring and merging returned $(O\_r, L\_r)$ with the two-line merge is the implementation the notebook uses. Three interface details matter. First, the kernel's output is normalized per call and its log-sum-exp is over that call's key set, so the two-block merge applies exactly; unnormalized accumulators would need the running-maximum form, the same object in another basis. Second, the kernel's backward needs its block's log-sum-exp and the merged output; the ring stores merged $L$ and $O$ per query row ($L$ is $(n/c) \times H$ values, a few megabytes) and passes them with upstream gradients to recomputation inside the backward — recomputation inside the kernel plus across blocks makes attention backward memory independent of $n$ except for per-row statistics. Third, the causal skip and zigzag shard are masks passed to or tested around the kernel: a block entirely in the future is skipped before the call, and a block straddling the diagonal gets a mask built from global positions, which a position-based mask such as FlexAttention's `mask_mod` expresses without materializing an $n \times n$ mask. The notebook's FlexAttention fallback covers straddling blocks where library causal-mask offsets and the ring's partition disagree.

### Causal Load Balance <a id="cp-zigzag" name="cp-zigzag"></a>

Under a causal mask the blocks do not carry equal work. Number the $c$ query chunks of $n/c$ tokens from $0$ to $c - 1$. A query in chunk $r$ attends key chunks $0, \ldots, r - 1$ and the lower triangle of its own chunk, so in chunk-pair units its work is $r + \frac{1}{2}$. With contiguous shards rank $r$ holds chunk $r$; the mean work is $\frac{1}{c}\sum\_{r=0}^{c-1}(r + \frac{1}{2}) = \frac{c}{2}$, the largest is $c - \frac{1}{2}$ at the last rank, and

$$\frac{\text{work of last rank}}{\text{mean work}} = \frac{2c - 1}{c}.$$

At $c = 8$ the last rank does $15/8 = 1.875$ times the mean; the slowest rank sets the step time.

The zigzag partition removes the imbalance: split the sequence into $2c$ chunks and give rank $r$ chunks $r$ and $2c - 1 - r$ (at $c = 8$, rank 0 holds chunks 0 and 15, rank 7 holds 7 and 8). The two chunks' work totals

$$\left(r + \frac{1}{2}\right) + \left(2c - 1 - r + \frac{1}{2}\right) = 2c,$$

the same for every rank, with the same $n/c$ tokens per rank and unchanged message sizes. Striped Attention reaches the same balance by dealing chunks round-robin rather than in mirrored pairs.

| $c$ | last rank's excess $(2c-1)/c$ | contiguous efficiency | zigzag efficiency |
|---|---|---|---|
| 2 | 1.50 | 0.67 | 1 |
| 4 | 1.75 | 0.57 | 1 |
| 8 | 1.875 | 0.53 | 1 |
| 16 | 1.94 | 0.52 | 1 |

At $c = 8$ contiguous shards waste 47 percent of aggregate capacity, with efficiency limit one half; zigzag recovers all of it. Consequences: a rank holds two separate $(O, L)$ states (its chunks are at unrelated positions) and the skip test is per chunk; each mask uses global positions, since the second chunk's local triangle is not the global causal mask; with packed documents shorter than a chunk, pair counts depend on document placement, making the positional balance approximate. Striped Attention deals chunks round-robin instead of mirrored pairs, with the same work and token count but a different kernel layout (contiguous blocks align with FlashAttention tiles; stripes must rebuild tiles from multiple blocks); the notebook measures both at 64k tokens.

The contiguous imbalance stretches the whole ring, not only the slowest rank: the ring is a chain of dependencies, so circulation advances at the slowest rank's hop pace and shorter ranks wait. This is why zigzag is the default for causal long-context training.

### What Travels with a Shard <a id="cp-shards" name="cp-shards"></a>

Three things besides tokens must follow the shards, each failing quietly if not. Position ids must be global: numbering a shard from $0$ gives its tokens the rotary angles of the first tokens, so query and key rotations disagree ([Section 10.4](02_attention-02-positional-information.md#sec_positional-information)). Labels must be shifted before splitting: shifting each shard locally leaves the last token of every shard without a target and pairs the first token of the next shard with the wrong input. Packed sequences and document masks travel with the shards, computed from global indices. Parameter gradients must be summed over the context-parallel group: parameters are replicated across the $c$ ranks, so a job combining context parallelism with data or sharded data parallelism reduces over the combined mesh. The loss is normalized by the global token count — dividing by a shard's count makes the replicated parameters' gradient $c$ times too large — and dropout uses the same seed advanced by global token position, not reseeded by rank or local index.

The replicated parameter reduction deserves a number. Every rank's local queries give a partial gradient of every weight; the all-reduce over the context group moves $2(c-1)/c$ times the bf16 gradient per rank, $2(c-1)/c \cdot 2P$ bytes: for Qwen3-8B at $c = 8$ that is $2 \times 7/8 \times 16.4 = 28.7$ GB per rank per step, larger than the 26.5 GB of the ring's forward and backward key-value traffic together. It is a once-per-step term independent of $n$, while attention traffic grows with $n$: at 16k the parameter reduction is larger, at 64k they are comparable. Combining context parallelism with FSDP shares this reduction with the data-parallel one instead of replicating it — the composition ranked in [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism).

### Variants and Their Bytes <a id="cp-variants" name="cp-variants"></a>

The ring is one of three ways for every query to see every key. The all-gather is simplest: every rank gathers all key-value blocks in one collective, then runs ordinary attention over the full sequence for its queries. Bytes per rank per layer equal the ring's, $2\frac{c-1}{c} n d\_{kv} e$, but in one collective, and every rank holds the whole sequence's keys and values ($2 n d\_{kv} e$ per layer, $c$ times the ring's one block). The ring spreads the same bytes over $c - 1$ steps and keeps one block, adding the merge and the overlap condition. Llama 3 uses the all-gather in production for its long-context stage.

The all-to-all form, DeepSpeed's Ulysses, trades sequence sharding for head sharding: before attention each rank holds $n/c$ tokens with every head; one all-to-all gives every rank the full $n$ tokens for its $1/c$ share of heads; attention runs over the full sequence for those heads; a second all-to-all restores the sequence-sharded layout. Before the first all-to-all a rank's input has $n(d\_q + 2d\_{kv})e/c$ bytes, of which the rank's own $1/c$ stays local; the $c - 1$ remote destinations each receive a $1/c$ share, so the first all-to-all sends $n(c - 1)(d\_q + 2d\_{kv})e/c^2$ wire bytes, and the second sends $n(c - 1)d\_q e/c^2$. The forward total is $2n(c-1)(d\_q+d\_{kv})e/c^2$, which against the ring's $2(c-1)n d\_{kv}e/c$ is exactly $\frac{1 + d\_q/d\_{kv}}{c}$ times: $2/c$ for MHA and $5/c$ for Qwen3-8B's four-to-one grouping. Ulysses holds the same KV memory, $2 n d\_{kv} e/c$, in a head-sharded layout. Its price is divisibility: $c$ must divide the head count (query 32 and key-value 8 for Qwen3-8B unless KV heads are replicated), whereas the ring has no constraint.

| variant | bytes per rank per layer, forward | KV memory per rank per layer | constraint |
|---|---|---|---|
| all-gather | $2\frac{c-1}{c} n d\_{kv} e$ | $2 n d\_{kv} e$ | none |
| ring | $2\frac{c-1}{c} n d\_{kv} e$, in $c - 1$ steps | $2\frac{n}{c} d\_{kv} e$ | none |
| Ulysses | $\frac{1 + d\_q / d\_{kv}}{c}$ times the ring's | full sequence, $1/c$ of the heads | $c$ divides the heads |

Backward: all-gather reduce-scatters key-value gradients over the same $2(c-1)/c\\, n d\_{kv} e$ bytes; Ulysses reverses its all-to-alls with gradients at equal bytes; the ring costs $2.14$ times forward at $c = 8$ because blocks and gradients both circulate. Over 36 layers at $n = 65{,}536$, $c = 8$:

| variant | forward per rank per layer | backward per rank per layer | total per step | KV memory per rank per layer |
|---|---|---|---|---|
| all-gather | 235 MB | 235 MB | 16.9 GB | 256 MiB |
| ring | 235 MB | 503 MB | 26.6 GB | 33.6 MB |
| Ulysses | 147 MB | 147 MB | 10.6 GB | 33.6 MB |

Ulysses moves the fewest bytes by exchanging the sequence once for a head shard and running dense attention per head; all-gather gathers once and reduces once; the ring pays for carrying blocks and gradients around $c - 1$ hops. The ring's advantage is memory and placement — one block per rank, neighbour-to-neighbour messages, no full-group collective: a slow link with little memory uses the ring, a fast scale-up domain with divisible heads uses Ulysses, and all-gather is the middle ground Llama 3 chose. The ring fits a chain of nodes; Ulysses's all-to-all is bisection-heavy and wants the full NVLink switch, so the production hybrid puts Ulysses inside the node and the ring across nodes. Context and tensor parallelism compose on separate mesh axes (e.g., TP 2 and CP 4 on eight GPUs); under Ulysses the heads remaining after the tensor split must still divide by the context degree. `d2l.cp_costs` returns the communication, memory and FLOPs entries including the parameter-gradient reduction.

### Choosing the Degree, the Split and the Padding <a id="cp-degree" name="cp-degree"></a>

Degree $c$ is chosen by four constraints checkable before a run: memory $2(n/c)d\_{kv}e$ per layer per rank; compute $n/c$ above the ring's overlap threshold $\kappa \eta F e d\_{kv}/(2\beta d\_q)$ on the chosen row (below it, all-gather or Ulysses is better); sequence tile alignment of $n/c$ — and $n/(2c)$ per zigzag chunk — with padding; and Ulysses's head divisibility. The parameter-gradient reduction grows as $(c-1)/c$ toward one, so early ranks halve it and later ones add little, while attention work and KV memory fall as $1/c$ throughout; the memory constraint pushes $c$ up, the parameter reduction toward the smallest value that fits.

Padding: a sequence not divisible by $c$ pads to $c \lceil n/c \rceil$ (contiguous) or $2c \lceil n/(2c) \rceil$ (zigzag), padded tokens masked from the loss — at most $2c - 1$ tokens per sequence, negligible at 64k but visible at a few hundred; packing documents into one $n$-token row avoids it and pays the document-mask imbalance. A hybrid splits Ulysses over the intra-node axis $c\_1$ and the ring over the inter-node axis $c\_2$, so heads divide by $c\_1$ only and the sequence by $c\_1 c\_2$.

### What the Notebook Measures <a id="cp-notebook" name="cp-notebook"></a>

The notebook asks whether a from-scratch ring matches dense attention in output and all three gradients, and whether ring, all-gather and all-to-all scale with sequence as bytes and the overlap condition predict. The oracle runs `d2l.ring_attention` on two to four gloo ranks in float64 against dense attention: outputs and $dQ$, $dK$, $dV$ match within $10^{-9}$; the merge is checked in random orders at logit scale 900 and on fully masked rows; `CommCounter` bytes equal the formulas at $c = 4$. The balance part counts per-rank work for contiguous and zigzag at $c = 8$ and measures per-rank attention time at 64k, where zigzag removes the $15/8$ ratio. The node part runs Qwen3-8B with the library's `context_parallel` and the from-scratch ring at 16k, 32k and 64k on eight GPUs with FSDP; `comm_events` match the formulas and exposed fraction is plotted against $n/c$ and the threshold; 128k is prediction only. Straddling blocks fall back to FlexAttention with a position-based `mask_mod`; the experimental library API means the notebook's own all-gather and all-to-all code is the fallback. T1 runs two to four gloo float64 ranks with sequence 512, hidden size 64 and 8 query/4 key-value heads. Claims: the ring matches dense attention, zigzag removes the imbalance, exposed communication appears below the predicted threshold within a factor of 1.5, and all-to-all moves fewer bytes by the predicted factor.

### Summary <a id="summary-5" name="summary-5"></a>

- Context parallelism splits a sequence across $c$ ranks, each holding $n/c$ query and $n/c$ key-value tokens, with weights replicated.
- Attention over disjoint key sets merges exactly from normalized $(O, L)$: $O = e^{L\_A - L} O\_A + e^{L\_B - L} O\_B$, $L = \log(e^{L\_A} + e^{L\_B})$, with a guard for fully masked rows; the backward reproduces the dense softmax score gradient.
- Ring attention passes key-value blocks around $c$ ranks in $c - 1$ steps: forward moves $2\frac{c-1}{c} n d\_{kv} e$ bytes per rank per layer and holds one block; backward recomputes scores and moves $(2 + 1/(c-1))$ times forward.
- A ring step overlaps local attention when $\frac{n}{c} \ge \frac{\kappa \eta F e d\_{kv}}{2 \beta d\_q}$ ($\kappa = 2$ causally); Qwen3-8B's four-to-one width ratio lowers the threshold fourfold.
- Contiguous causal shards give the last rank $(2c - 1)/c$ times mean work (1.875 at $c = 8$); zigzag pairs chunks $r$ and $2c - 1 - r$ for work $2c$ per rank.
- Positions, shifted labels and document masks use global indices; replicated parameter gradients reduce over the context group at $2(c-1)/c \cdot 2P$ bytes (28.7 GB at $c = 8$).
- All-gather moves the ring's bytes with $c$ times the KV memory; Ulysses moves $\frac{1 + d\_q/d\_{kv}}{c}$ times the ring's bytes and requires divisible head counts. At 64k the variants rank Ulysses (10.6 GB) < all-gather (16.9 GB) < ring (26.6 GB) per step. Degree $c$ follows from KV memory, overlap threshold, tile alignment (padding at most $2c - 1$ tokens) and head divisibility.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(check) Masked merge.** Remove the guard and show two fully masked sets return NaN; repeat the logit-900/901 check in both orders and dtypes.
1. **(derive) Ring backward bytes.** Derive backward bytes per rank per layer including travelling $K, V, dK, dV$ and explain the extra hop.
1. **(derive) Ulysses ratio.** Derive $\frac{1 + d\_q/d\_{kv}}{c}$ and evaluate it for MHA and a 4:1 grouping.
1. **(measure) KV memory.** Measure peak KV memory for all-gather and ring at 32k, $c = 8$; compare with $2 n d\_{kv} e$ and $2(n/c) d\_{kv} e$.
1. **(check) Boundary labels and positions.** Shift labels after sharding and show wrong targets; shard position ids locally and show the loss effect.
1. **(derive) Merge identity.** Derive $\bar O\_A$, $\bar L\_A$ and the score gradient and verify it equals the dense softmax gradient.
1. **(derive) Work tables.** For $c = 8$, $n = 65{,}536$, tabulate each rank's causal work for contiguous and zigzag partitions and convert the slowest to milliseconds.
1. **(measure) Parameter reduction vs. KV traffic.** Compare parameter all-reduce bytes with $2(c-1)/c \cdot 2P$ and ring KV bytes; where do the curves cross?
1. **(measure) Slower link.** Measure exposed fraction at 32k and 64k on PCIe-pair and NVLink rows; which variant degrades first?
1. **(check) Detached log-sum-exp.** Detach the merged log-sum-exp and compare $dQ, dK, dV$ with dense attention at $c = 2$; which gradient is wrong?
