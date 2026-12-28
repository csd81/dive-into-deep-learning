# Parallelism Beyond One Node — Part 4 of 4

Part 4 of 4 of [Parallelism Beyond One Node](07_parallelism.md).

## Profiling and Performance Debugging of Distributed Runs <a id="sec_lm_distributed_profiling" name="sec_lm_distributed_profiling"></a>

[Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) left a residual: the cost model predicts the order of layouts and most step times, yet a layout runs a few MFU points below prediction. In a distributed step the GPU whose timeline one reads is rarely the one that lost time: rank 0 runs on time while seven ranks wait at a collective, and rank 0's trace shows an idle gap naming no cause. An extra `.item()` per step on the loss, for instance, stalls the host for every rank while the other seven simply wait longer. This section reads all ranks' timelines together and asks how to find which rank, stream and call site lost the time without reading eight traces by hand.

### The Multi-Rank Trace <a id="prof-trace" name="prof-trace"></a>

A trace records, per rank, a compute stream of kernels, a communication stream of collective kernels, the copy engines, the CUDA API and the host thread that launches work. `torch.profiler` collects them with CUDA activities and `record_shapes=True`; collective events also need communication recording. The result is a Chrome trace file (JSON or gzipped) drawn one row per stream by Perfetto. `profile_memory` stays off at scale because memory events roughly double trace size.

Two conventions make a multi-rank trace readable. Clock alignment: each rank stamps events with its own device and host clocks, which disagree by milliseconds; the synchronization events of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) give offsets, and `d2l.trace_breakdown` shifts each rank into the reference rank's frame. Across nodes, even aligned sub-millisecond charts may be too coarse. Scale: eight ranks for five steps produce hundreds of megabytes, so the notebook downsamples to three steps, commits them gzipped as `lm-par-traces`, and profiles few ranks when asking about kernel mix rather than a straggler; profiler overhead is itself an injection, so timing claims are checked against an unprofiled step.

An event has a name, start time, duration, issuing process/thread and an argument bag: kernels carry grid and block shapes, collectives the group and algorithm, copies a byte count. Compute, NCCL and copy engines appear as separate threads of one process, so a collective is a band on the NCCL row while compute continues on its own row; exposed communication is precise — no compute kernel overlaps the collective's interval on that rank. A long gap between a kernel's launch on the host thread and its start on the device is a host-side cause.

The schedule collects a few steps without profiling the whole run: `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=torch.profiler.schedule(wait=5, warmup=2, active=3, repeat=1), on_trace_ready=...)` waits five steps (avoiding lazy initialization), warms two (settling CUPTI buffers and NCCL algorithms) and records three. Schedule parameters are identical on every rank and the step counter is checked against the rank logs of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs). With `ProfilerActivity.CUDA` and `record_shapes=True`, the backend's record function supplies the collective's group name, element counts and group size, letting the breakdown attribute a collective band to an axis. Nsight Systems (`nsys profile --trace=cuda,nvtx,osrt`) gives CPU stacks and OS scheduling; it is named in the notebook and may be absent from build hosts.

Clocks are subtler inside one machine than across machines: device and host clocks run on different oscillators related by CUPTI's timestamp calibration, which can drift over a long profile. Across machines, synchronization events give host offsets applied to the host rows, and GPU rows inherit the alignment; a cross-node kernel-start comparison is accurate only to a few hundred microseconds, so the section's claims concern categories and critical-path ranks, not exact cross-node start times.

### The Breakdown and Its Idle Classes <a id="prof-breakdown" name="prof-breakdown"></a>

Each rank's step wall time partitions into compute kernels, communication kernels and idle time. Idle is not one thing, and its classification is what makes a trace diagnose rather than describe. **Host wait** is a gap with an empty launch queue: the host thread is busy or blocked, and the trace shows a host-side synchronization (`.item()`, a dynamic shape, a Python loop between kernels, or launch overhead). **Kernel wait** is a gap in which work exists but cannot run: a kernel waiting on another stream or another rank, shown by a collective or event dependency. **Other** is the residue, including step-boundary gaps.

`d2l.trace_breakdown(traces)` returns a DataFrame with one row per rank and seconds per category. It reimplements in about forty lines what Holistic Trace Analysis does in production and agrees with HTA's output within 5% per category on a committed trace. The classifier walks a rank's events in time order with fixed priority: a gap on the compute stream is idle; if a host-side synchronize sits in it or the launch queue is empty it is host wait; if a collective or event dependency is pending it is kernel wait; the rest is other. Overlapping kernels on different streams are attributed once to the stream that owns the interval.

As an interval union, with $K\_r$ the compute-kernel intervals and $G\_r$ the communication intervals, compute time is $|K\_r|$, exposed communication is $|G\_r \setminus K\_r|$, and wall time is $T\_r = |K\_r \cup G\_r| + |\text{idle}|$. The overlap $|G\_r \cap K\_r|$ counts as compute — a collective running while a kernel runs is not exposed, even if it stretches the kernel — exactly the "communication slowing compute" row of the catalogue. A rank with a 100 ms step, 80 ms compute union, 12 ms exposed collective and 8 ms idle reads compute 80, exposed 12, idle 8. An unfused optimizer adding 3,000 small kernels keeps the compute stream busy and moves time from idle into compute, so its signature is "many tiny kernels at the step's end" while compute rises; kernel-count signature and breakdown category are read together.

| rank | step (ms) | compute (ms) | exposed comm (ms) | host wait (ms) | kernel wait (ms) | other (ms) |
|---|---|---|---|---|---|---|
| 0 | 100.2 | 80.1 | 12.0 | 0.8 | 5.1 | 2.2 |
| 1 | 99.8 | 79.7 | 12.1 | 0.7 | 5.2 | 2.1 |
| 2 | 100.5 | 80.4 | 12.0 | 0.8 | 5.0 | 2.3 |
| 3 | 101.0 | 80.0 | 12.2 | 0.9 | 5.6 | 2.3 |

The sub-millisecond host wait is the profiler's own record cost; the injected `.item()` adds tens of milliseconds to the host-wait column on every rank, and the diagnostic is the difference between baseline and injection. HTA's categories differ slightly; agreement within 5% per category calibrates the reimplementation.

### The Critical Path and Stragglers <a id="prof-stragglers" name="prof-stragglers"></a>

Collectives synchronize a group, so a rank's compute between collectives is what others wait for. `d2l.critical_path(traces)` returns each rank's compute time between collectives and, for each collective, the last-arriving rank. Two effects explain the asymmetry. **Jitter** is per-step independent noise around a common mean: one rank is slow this step, another the next, and a synchronous step waits for the maximum. For independent per-rank times of mean $\mu$ and standard deviation $\sigma$ over $n$ ranks,

$$\mathbb{E}\left[\max\_r t\_r\right] \approx \mu + \sigma \sqrt{2 \ln n}.$$

At $n = 64$, $\sigma = 2\\%$ of the mean, jitter adds $2\\% \cdot \sqrt{2 \ln 64} = 5.8\\%$; at $16{,}384$ ranks, $8.8\\%$. **A persistent straggler** is systematically slower by an excess $s$ every step, so every rank pays $s$ every step. MegaScale and FALCON are the large-scale references; the what-if paper removes a straggler from a recorded trace and predicts the gain — the same calculation backwards.

`d2l.StragglerDetector(window=50, k=5.0, consecutive=5)` standardises each rank's compute time against its own recent window using a median and a median absolute deviation and flags a rank whose z-score exceeds $k$ for several consecutive steps. If the standardized scores were independent standard normals, the one-step false-positive probability would be $1 - \Phi(k)$ and $c$ consecutive flags $(1 - \Phi(k))^c$; rolling estimates make adjacent scores dependent and the robust score is not exactly normal, so these are idealized rates to calibrate on healthy traces. [Section 23.10](#sec_lm_long_runs) treats a persistent straggler as a reliability problem; a temporary straggler is a performance question.

The maximum formula is the extreme-value approximation: $u$ solves $n(1 - \Phi(u)) = 1$, the maximum sits near $\mu + \sigma u$, and $u \approx \sqrt{2 \ln n}$; at $n = 8$, $\sigma = 1\\%$ gives 2.0%, checked by a 10,000-draw simulation. The leading term overestimates at moderate $n$; the Cramér refinement is $u + \gamma/u$ with Euler's constant $\gamma = 0.577$:

| $n$ | $\sqrt{2 \ln n}$ | exact $u$ | $u + \gamma/u$ | jitter tax at $\sigma = 2\\%$ |
|---|---|---|---|---|
| 8 | 2.04 | 1.150 | 1.65 | 3.3% |
| 64 | 2.88 | 2.154 | 2.42 | 4.8% |
| 1,024 | 3.72 | 3.097 | 3.28 | 6.6% |
| 16,384 | 4.40 | 3.842 | 3.99 | 8.0% |

The formula assumes noise independent across ranks and common across synchronized segments; distributed schedules often violate the second assumption. With $K$ synchronized segments (a tensor-parallel all-reduce after every layer makes $K$ of order the layer count) and per-segment noise of standard deviation $\sigma/\sqrt{K}$, each segment waits the maximum of its $n$ ranks and the step's jitter cost is $K \cdot (\sigma/\sqrt{K}) u = \sigma u \sqrt{K}$ — synchronization amplifies independent per-segment jitter by $\sqrt{K}$. At $K = 36$, $\sigma = 2\\%$ of the step, the tax grows from 4.8 percent to $4.8 \times 6 = 29$ percent, which is why fine-grained collectives cost more than their bytes account for. A rank slow by a fraction $\delta$ for the whole step instead pays the unamplified $\delta \mu$. The trace distinguishes them: independent jitter changes the slowest rank from one collective to the next, while a systematic rank is last at every collective, and the notebook prints the change of last-arrival rank as the classification statistic.

The critical path is a longest-path computation on the timeline graph: each rank's stream is a chain of intervals in program order, cross-stream dependencies attach kernels to releasing events, and a collective adds a dependency from its last rank's arrival to its start on every rank. Every interval on the longest path has zero slack. `d2l.critical_path` returns each interval's slack and owning rank, enabling what-if surgery — replacing a rank's excess compute with its median, or removing one exposed collective, recomputes the longest path and predicts the step-time gain before a rerun. A positive-slack segment is not on the critical path and removing it changes nothing, however large it looks alone; the notebook's injection of rank 3's extra matrix product raises the longest path by the calibrated 10 percent because it sits on the critical path of every following collective.

A persistent straggler's cost is its excess per synchronization times the number of synchronizations if the excess is fixed slack, or the fraction of synchronized work if proportional. A rank whose NIC delivers a collective 1 ms late at each of 144 collectives per step (36 layers of four all-reduces) adds 144 ms even though a single delay looks small. Constant slack per collective points at the link, rank binding or slow tensor path; proportional excess points at kernels, clock or memory. NVML clock and power samples separate a throttled rank (slower kernels) from a slow-link rank (normal kernels, longer collective tails).

### The Catalogue of Distributed Performance Bugs <a id="prof-bugs" name="prof-bugs"></a>

The catalogue maps each distributed bug to its trace signature and implicated component; read it before opening a trace.

| bug | trace signature | where it lives |
|---|---|---|
| host synchronization | compute-stream gap with a host-side synchronize | `.item()`, `.tolist()`, `nonzero`, dynamic shapes |
| launch-bound small kernels | busy host thread, idle GPU, many tiny kernels | the loop itself, not the GPU |
| data-loading stall | gap before the step with loader-worker events | the loader, CPU tokenization, zero workers |
| unfused optimizer | thousands of tiny kernels at the step's end | optimizer step |
| exposed communication | collective kernel with no concurrent compute | wrapping or prefetch |
| uneven work | one rank's compute longer than the rest | pipeline stage, skewed expert, contiguous context shard |
| communication slowing compute | compute kernels stretched while collectives run | channels occupying SMs |
| allocator thrash | `cudaMalloc` and `cudaFree` during steps | allocator, dynamic sizes |
| thermal or power throttling | falling clocks in NVML samples | power limit or cooling |
| profiling overhead | profiled step slower than the unprofiled one | the profiler |
| mismatched collective order | a collective waits forever at a sequence number another rank never reaches | a rank that skipped or reordered a collective ([Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs)) |
| message-size cliff | collective time jumps at one size | algorithm or channel count of the library |
| host memory paging | host wait grows over the step, pinned allocations fail | pinned buffers, host offload |
| NCCL algorithm switch | collective time jumps at one size, bandwidth formula changes slope | algorithm choice, channel count |
| serialized collective stream | exposed time grows with layers; collectives queue behind each other | one NCCL stream for several groups |
| CPU oversubscription | host waits at step start, loader events on the same cores | thread and affinity settings |
| NUMA mismatch | host waits and slow copies on one node only | process on the far socket |
| tensor-core padding | kernels at non-multiple sequence or width run slower at the same FLOPs | shape divisibility |
| recompile storm | host waits at step start with graph breaks or guard re-evaluation | compiler or dynamic shapes |
| graph-capture failure | extra host launches and syncs where one graph launch was expected | an unsupported op or scalar read |
| checkpoint write stall | gap at the save step on every rank, disk time on host | synchronous save or shared file system |
| cross-node link error | one collective slow only across the boundary, NIC retransmits | network card or switch port |

Two pairs are told apart by which stream is busy: exposed communication has an empty compute stream during the collective, while communication slowing compute has compute kernels present but stretched as channels share SMs. Uneven work and a straggler both show one slow rank; the difference is whether the same rank is slow every step (persistent) or another each step (jitter), which `d2l.StragglerDetector` measures across a window. The rows are read with counters: NVML clock and power, NIC retransmits and link errors, host page faults and allocator events. A slow step with normal kernels and one slow cross-boundary collective is a network row; stretched kernels beside a collective is the shared-SM row; first kernels starting milliseconds after launch is a host row. The notebook's injection tests calibrate each row's signature on one baseline.

### Host Overhead, Graphs and the Launch Queue <a id="prof-host" name="prof-host"></a>

The host row explains slow steps no device counter sees. Each Python operation in a step (module call, autograd node, shape query, optimizer update) costs microseconds, and each kernel launch several more; a 36-layer model on eight ranks issues thousands of launches per rank per step, and when the CPU cannot keep the queue deeper than the GPU consumes, the GPU waits on the host between kernels. The diagnostic is the gap between `cudaLaunchKernel` and the kernel's device start: a healthy step launches far ahead (gap = queue depth); a host-bound step has kernels starting immediately after launch, and the compute stream's idle intervals fall in the host-wait class. The two levers are fewer launches per unit work (fusion, `torch.compile`, fused or foreach optimizer) and fewer host interventions per step (`pin_memory`, non-blocking transfers, loader workers, no `.item()` or `.tolist()` on the critical path).

CUDA graphs compress launches: capture a kernel sequence once and replay it as one launch, cutting host cost to one graph launch. Capture fails on anything the host must read — `.item()`, data-dependent shapes, synchronize, or a collective not made capture-safe; the notebook's exercise shows the `.item()` failing capture. A working graph's trace signature is one `cudaGraphLaunch` with child kernels and no host gaps; a broken capture shows eager host launches and syncs beside the graph. A device-bound step gains little from graphs; a host-bound step gains the gap.

NVTX ranges make the host row legible: wrapping each phase (forward per block, loss, backward, optimizer, loader wait) lets the breakdown be summed per phase rather than per step. The notebook annotates injection steps with the same six range names so an injected bug's cost is read on its phase.

### From Signature to Fix <a id="prof-recipe" name="prof-recipe"></a>

Read a trace in six steps: pick a step and check it is not the profiler's own overhead (compare with the unprofiled step); build the breakdown per rank and find the rank with the largest idle time, not the most kernels; align clocks and mark each collective's last-arriving rank (last every step = straggler, last once = jitter); read that rank's idle class (host wait → `.item()`, dynamic shapes, loader, Python; kernel wait → the collective or event waited on); check communication against the alpha-beta bound and whether channels overlap or stretch compute; change one thing, rerun, and require the breakdown to move in the predicted category by the predicted amount.

The order matters because the first cause found is rarely the largest: a host synchronization delays every rank and appears elsewhere as opaque gaps; removing it exposes the communication beneath. The notebook injects host bug, loader, straggler, then wrapping.

Worked walk: baseline 100 ms per rank (80 compute, 12 exposed communication from the one-group FSDP wrap, 8 idle). Injection 1, `.item()` on loss: every rank's host thread blocks to copy the scalar, the device queue drains, host wait rises from 0.8 to 14 ms with kernel wait beside it (launched-but-not-started collectives classify as kernel wait first); fix moves the read to a checkpoint-synchronized accumulator. Injection 2, zero-worker loader: the pre-step gap grows with tokenization, host wait class; fix adds workers and pinned prefetch. Injection 3, rank 3's dummy matrix product at 10 percent of a step: its compute rises by 10 ms, every later collective makes the other seven ranks' kernel wait rise by the same amount, rank 3 is last-arrival at every collective, and the detector flags it for five consecutive steps. Injection 4, whole-model FSDP wrap: exposed communication grows per the [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) threshold, host waits and compute stay flat; fix is per-block wrap with prefetch. Verification requires the targeted category to move; a fix that exposes the next bug is a success.

### The NCCL and Network View <a id="prof-nccl" name="prof-nccl"></a>

The trace gives the collective's duration; the network view explains it. NCCL kernel names encode operation and algorithm (`ncclDevKernel_AllReduce_Sum_f32_RING_LL` and tree or network-assisted variants), so grouping by kernel name reveals the algorithm chosen per message size. Compare bus bandwidth, not algorithm bandwidth: for an all-reduce of $M$ bytes over $n$ ranks, `algbw` is $M/t$ while

$$\text{busbw} = \frac{2(n - 1)}{n}\frac{M}{t},$$

because every rank sends and receives $(n - 1)/n$ of the message; comparing `algbw` with the link rate understates achieved bandwidth by $2(n-1)/n$. The trace's `comm_events` counts the same $(n-1)/n$ fraction, and the notebook compares measured collective time with $\alpha + \text{bytes}/\beta$ from the committed fit; a time above the bound by more than the fit's spread sends the reader to the header and counters.

`NCCL_DEBUG=INFO` prints per-channel paths; with kernel names, the two show whether a slow collective uses the assumed link. `NCCL_ALGO` (ring, tree, collnet, nvls), `NCCL_PROTO` (simple, ll, ll128) and the channel count change the choice; pinning them removes a cliff from the sweep. NIC counters (dropped and retransmitted packets, speed and duplex mismatches, growing error counters) and the header's selected NIC per communicator distinguish hardware or configuration faults; a rank whose header names a different NIC from its peers is misconfigured, not slow. The flight recorder answers hang questions; header, counters and trace answer slow-collective questions; the notebook collects all three in one bundle.

### Between Traces and Rank Logs: Measuring Long Runs <a id="prof-longruns" name="prof-longruns"></a>

A three-step trace cannot see longer-timescale failures: a checkpoint every thousand steps, periodic evaluation, garbage collection, allocator growth after a new shape, or a persistent straggler that is only a two percent excess. Rank logs ([Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs)) cost almost nothing per step and cover the whole run, so the long-run protocol is two-level: each rank logs step time, phase times, peak memory and the last-arriving rank of the largest collective; the notebook reduces the run to a step-time histogram, median, p95 and p99, and ranks ranks by median step time. A long right tail with periodic slow steps points at checkpoint or evaluation; a tail on one rank at a straggler; an upward median drift over hours at memory growth, throttling or retransmissions. The trace is then taken at a slow step selected from the log, not a random one.

The low-overhead alternative is CUPTI activity sampling or Nsight Systems `--sample=cpu`, which records host stacks at a fixed rate; its signature is statistical and its overhead small enough for a hundred steps. The full profiler answers "which kernel and call site"; sampled profiles or rank logs answer "how often and since when"; combine by taking the trace inside the log interval where the anomaly appeared. The notebook prints the step-time histogram beside the trace breakdown so a one-off slow step is distinguished from a periodic one.

### A Worked Before-and-After <a id="prof-beforeafter" name="prof-beforeafter"></a>

On the twelve-layer model, a deliberately unoptimized starting recipe — per-step `.item()`, zero-worker loading, a dummy matrix product on rank 3, whole model in one FSDP group — costs 126 ms per rank: 78 ms compute, 20 ms exposed communication, 28 ms idle (12 host wait, 14 kernel wait, 2 other). Each fix moves its category and leaves the others:

| stage | step (ms) | compute (ms) | exposed comm (ms) | host wait (ms) | kernel wait (ms) | other (ms) |
|---|---|---|---|---|---|---|
| starting recipe | 126 | 78 | 20 | 12 | 14 | 2 |
| `.item()` moved off the step | 116 | 78 | 20 | 2 | 14 | 2 |
| loader workers and pinned prefetch | 112 | 78 | 20 | 0.8 | 11.2 | 2 |
| rank 3's dummy product removed | 102 | 78 | 20 | 0.8 | 1.2 | 2 |
| per-block wrap with prefetch | 82 | 78 | 0 | 0.8 | 0.2 | 3 |

The first fix removes 10 ms of host wait (2 ms remaining is the profiler's record calls); the second removes the loader stall's 4 ms; the third removes the 10 ms rank 3's product added to every other rank's kernel wait (1.2 ms left is jitter); the fourth removes 20 ms of exposed communication by moving below the [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) threshold, with "other" rising to 3 ms as the step-boundary gap and profiler flush become visible. The final 82 ms is the 78 ms compute union plus 4 ms unavoidable overhead — the floor the recipe's compute allows.

### Reading Events with Code <a id="prof-code" name="prof-code"></a>

The exported trace is a JSON object with a `traceEvents` list; kernel events carry category, timestamp and duration in microseconds, and process and thread ids. Exposed communication of one rank is the union of its communication intervals minus the union of its compute intervals:

```python
import json

def union_len(intervals):
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_s is None or s > cur_e:
            if cur_s is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_s is not None:
        total += cur_e - cur_s
    return total

def exposed_comm(events, rank):
    kernels = [e for e in events
               if e.get("cat") == "kernel" and e.get("pid") == rank]
    compute = [(e["ts"], e["ts"] + e["dur"]) for e in kernels
               if not e["name"].startswith("nccl")]
    comm = [(e["ts"], e["ts"] + e["dur"]) for e in kernels
            if e["name"].startswith("nccl")]
    return (union_len(compute + comm) - union_len(compute)) / 1e6
```

The two union lengths implement the interval arithmetic of the breakdown. The `pid` field is the exported process id, mapped from process-name metadata rather than assumed equal to global rank; the `nccl` prefix is the installed profiler's kernel-name convention, and committed traces carry the mapping. The host-wait classifier is the same code over host events (a host synchronize inside a compute-stream gap with zero queue depth). The fixed priority rules exist because the interval sets are not disjoint: an ordered classifier assigns each moment to one category, and the union arithmetic gives a partition summing to step time.

### Measurement Hygiene and Common Misreadings <a id="prof-hygiene" name="prof-hygiene"></a>

Six misreadings account for most wrong diagnoses: reading rank 0's trace (a collective wait there names no cause until the last-arrival rank is computed); trusting the profiled step as baseline (overhead moves host wait and sometimes kernel times — every cost is a difference against an unprofiled step); reading unaligned raw timestamps across ranks (a "straggler" is usually a clock); summing overlapping streams (the union, not the sum, is busy time); confusing a stalled kernel with its dependency (a deep launch queue is not host-bound, and a kernel wait on a slow peer is not a device problem); comparing category names across tools (HTA, Nsight and the book use different boundaries, so compare only within one classifier's baseline).

The rules follow: profile all ranks for stragglers and one rank for kernel mix; align clocks before comparing ranks; compare categories as differences from the same run's baseline; read the per-phase NVTX range; check the profiled step against the unprofiled median (if the profiler more than doubles it, the shares describe the profiler); keep the trace and rank logs of the same step; record trace configuration in bundle metadata. Clock and profiler effects are a few percent of the step — the same size as the section's claims — so claims are stated on category sums and directional changes rather than single-rank differences.

### What the Notebook Measures <a id="prof-notebook" name="prof-notebook"></a>

The notebook asks whether the breakdown finds four injected bugs in an eight-GPU FSDP step, attributes each one's cost, and whether removing them recovers the baseline within noise. It uses the FSDP recipe of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) on the twelve-layer Qwen3-8B-width shape with synthetic tokens and profiles five steps on all eight ranks after warm-up; three downsampled steps are committed as `lm-par-traces`. Four injections follow, one at a time: a per-step `.item()` on the loss; a zero-worker loader with CPU tokenization; a dummy matrix product on rank 3 calibrated to 10% of a step; and the whole model in one FSDP group. Each prints its breakdown, the category the bug should land in, and the detector's flags; the removal cell shows the baseline recovered within three median absolute deviations of step time, and a table compares predicted and measured time lost per bug. T1 injects the two single-GPU bugs into the reference model on one GPU and reads the two multi-rank bugs from committed traces; Nsight Systems is named and not run since it may be absent. Claims: each bug's lost time lands in its predicted category within 20%, the detector flags rank 3 only, and the one-group wrap raises the exposed fraction as [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)'s threshold predicts.

<!-- Figure slot: fig_lm_par_multirank_trace: eight ranks, compute and communication streams, a collective waiting for the last rank. -->
<!-- Figure slot: fig_lm_par_bug_signatures: the four signatures side by side on one rank's timeline. -->
<!-- Figure slot: fig_lm_par_breakdown: time per category per injected bug, predicted and measured. -->

<!-- Figure slot: fig_lm_par_ckpt_layout: chunks with offsets written by eight ranks and read by four, the overlaps shaded. -->
<!-- Figure slot: fig_lm_par_ckpt_timeline: synchronous and asynchronous saves on the step timeline: staging, persistence, backpressure. -->
<!-- Figure slot: fig_lm_par_yd: waste against interval for the two measured deltas, with tau* marked. -->

<!-- Figure slot: fig_lm_par_failure_ladder: time between failures against GPU count for the three rates, with the published points. -->
<!-- Figure slot: fig_lm_par_recovery_schemes: restart, replica healing and elastic resizing on one timeline. -->
<!-- Figure slot: fig_lm_par_goodput_ledger: where a cluster-hour went, for the committed runs. -->

### Summary <a id="summary-8" name="summary-8"></a>

- A distributed step is read from all ranks' traces together: compute stream, communication stream, copy engines, CUDA API and host thread, aligned by the synchronization events of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) and profiled on a few ranks for a few steps.
- The breakdown splits each rank's step into compute, exposed communication and idle; idle splits into host wait (empty launch queue with host synchronize), kernel wait (work waiting on another stream or rank) and other. `d2l.trace_breakdown` matches Holistic Trace Analysis within 5% per category, and the partition is $|K\_r|$ compute, $|G\_r \setminus K\_r|$ exposed communication and idle, with overlap counted as compute.
- Ranks wait at collectives for the last arrival, so `d2l.critical_path` names the straggler; jitter costs the expected maximum $\mu + \sigma\sqrt{2\ln n}$ (5.8% at 64 ranks and 2% noise, 8.8% at 16,384), while a persistent straggler costs every rank its excess every step. $K$ synchronized segments amplify independent per-segment jitter by $\sqrt{K}$.
- `d2l.StragglerDetector` flags a rank on a robust z-score over a window; normal-tail rates are idealized references needing empirical calibration.
- The catalogue maps each bug (host synchronization, launch-bound kernels, data stall, unfused optimizer, exposed communication, uneven work, communication on SMs, allocator thrash, throttling, profiling overhead, cliffs, graph failures) to its signature.
- The notebook injects four bugs into an eight-GPU FSDP step, attributes each lost time to its predicted category within 20%, flags the straggler rank alone, and recovers the baseline within $3\times\mathrm{MAD}$.
- Common misreadings: rank-0 traces, the profiled step as baseline, unaligned clocks, summed overlapping streams, a stalled kernel confused with its dependency, and category names compared across tools. Host row (launch queue depth, CUDA graphs, NVTX), message-size cliffs, NCCL bus bandwidth and rank logs for long runs complete the toolkit.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. **(derive) The jitter tax.** Derive the expected maximum approximation and evaluate the added fraction for $n = 8$, $1{,}024$, $16{,}384$ at $\sigma = 1\\%$ of the mean.
1. **(derive) Detector false positives.** Derive the hourly false-positive rate for one rank at one step per second with $k = 4$, $c = 3$, and state what window makes the flag worth reading.
1. **(measure) Profiling overhead.** Measure profiled vs. unprofiled step time for one- and eight-GPU runs; what fraction of an injected bug's cost is hidden by the profiler?
1. **(check) A host synchronization inside a graph.** Show `.item()` cannot be captured in a CUDA graph and say what the graph executes instead of the scalar.
1. **(measure) A fifth injection.** Inject an unfused optimizer into the eight-GPU step and predict its signature from the catalogue before reading the trace.
1. **(derive) Jitter amplification.** For $K = 36$ synchronized segments with per-segment noise $\sigma/\sqrt{K}$, $\sigma = 1\\%$ of the step, compute the tax for $n = 8$ and $1{,}024$ and compare with the unamplified tax.
1. **(derive) Two straggler shapes.** A rank's NIC delivers 144 collectives 0.5 ms late; another's kernels are 8% slower on the whole step. Compute both costs on a 100 ms baseline and name the separating trace signature.
1. **(measure) Slack on a non-critical path.** Add a 5 ms dummy kernel between two already-overlapped collectives; show with `d2l.critical_path` that its slack is positive and step time unchanged, then move it onto the critical path.
1. **(measure) The message-size cliff.** Sweep one all-reduce from 1 MB to 1 GB in factors of two, locate the slope change, and compare with the alpha-beta fit.
1. **(check) Misreading by misalignment.** Remove clock alignment from the committed eight-rank trace and run the detector; which rank is flagged?

## Checkpoints at Scale <a id="sec_lm_checkpoints" name="sec_lm_checkpoints"></a>

A checkpoint is a sharded copy of the training state, small enough in bytes to move and large enough that writing it can stall a step. The reader saved a state dict in [Section 5.6](10_builders-guide.md#sec_read_write) and learned atomic rename and resume parity in [Fault Tolerance in Long Runs](08_appendix-tools-for-deep-learning.md#subsec_training_long_run). For Qwen3-8B the saved state is about $98$ GB — twelve bytes per parameter for fp32 master weights and Adam's two moments. Written synchronously to a shared file system at 2 GB/s it stalls training for about 50 seconds; saving every half hour is three percent of the run before any failure. Long runs meet failures every few hours, so the questions are how often to save, how to make a save cost almost nothing, and how to load onto four GPUs a checkpoint written by eight.

### What a Checkpoint Holds <a id="ckpt-contents" name="ckpt-contents"></a>

A checkpoint holds the fp32 master parameters and two Adam moments, twelve bytes per parameter against the sixteen bytes of a training step that also holds fp32 gradients ([Memory of a Training Step](05_computational-performance.md#subsec_mp-anatomy)); it holds no gradients or activations. It also holds what makes a resumed run the same run: optimizer and scheduler state, RNG states, an EMA if kept, the loss scaler, and the data stream position — one global integer rather than one per rank, supplied by `d2l.PackedStream.state_dict()`, with which a resumed job at any world size replays the same samples.

A sharded save lets every rank write its own shard instead of gathering the model onto one rank. The write produces a metadata file recording each chunk's offset, shape and dtype and commits with an atomic marker: shards are written under temporary names, the manifest last, and a rename makes the directory visible as one step. Replicas of the same shard are written once, not once per replica. Before any rank loads, the directory is validated: commit marker exists, every shard has expected size, manifest checksums agree; a truncated shard or missing marker is rejected rather than loaded as latest.

| item | size | needed for |
|---|---|---|
| fp32 master weight | 4 bytes per parameter | the optimizer's copy |
| Adam first moment | 4 bytes per parameter | optimizer state |
| Adam second moment | 4 bytes per parameter | optimizer state |
| bf16 weight, if kept | 2 bytes per parameter | the compute copy; otherwise cast from the master |
| optimizer scalars | step, learning rate, loss scale | the schedule and the scaler |
| RNG states | python, torch and cuda generators per rank | dropout and sampling masks |
| scheduler | its own state | the learning-rate schedule |
| data cursor | one integer | the sample stream |

Twelve bytes per parameter is the minimum. Variants follow from the table: keeping bf16 compute weights adds 2 bytes (14 bytes or 114.7 GB); keeping an fp32 EMA adds 4 bytes (16 bytes or 131.1 GB); MoE adds no per-parameter overhead beyond its experts. Gradients are never stored (another 4 bytes, recomputed on resume). Metadata is small but forgettable: optimizer hyperparameters and step, scheduler state, gradient scaler, RNG states of the Python/CPU/CUDA generators per rank (a few kilobytes), global data cursor, architecture configuration, tokenizer vocabulary hash, and a schema version. Without the architecture hash a checkpoint can load into a model of different width and fail at a shape; without RNG state the loss is reproduced only in expectation; without the cursor samples replay or skip. The loader should refuse mismatched schema, configuration or tokenizer hash.

The manifest's entries are the contract between writer and reader:

```json
{
  "schema": 3,
  "step": 150000,
  "config_hash": "9f2c...",
  "tokenizer_hash": "41ab...",
  "tensors": {
    "blocks.0.attn.w_q": {"file": "shard3-0007.bin", "offset": 0,
                           "shape": [4096, 4096], "dtype": "fp32"},
    "blocks.0.attn.w_q.inv_freq": {"file": "shard3-0007.bin",
                                    "offset": 67108864,
                                    "shape": [64], "dtype": "fp32"}
  },
  "commit": "sha256:..."
}
```

`schema` lets a future loader read an old checkpoint; `commit` is the checksum of the manifest body, recorded in the marker file. `torch.distributed.checkpoint`'s metadata carries the same information in its own serialization, and `d2l.validate_checkpoint` reads both through one interface.

The atomic commit is a sequence, not a rename. Each rank writes shards under temporary names, `fsync`s each, and reports completion; the coordinator writes the manifest under a temporary name, `fsync`s it and the directory, renames it to its final name, and `fsync`s the directory again. A reader looks for the final manifest name and reads nothing if absent; a crash before the rename leaves temporaries the next save cleans up, a crash after leaves a complete checkpoint. POSIX rename is atomic within a directory; an object store's equivalent is a put-if-absent of the marker after all parts are uploaded, and an eventually consistent store needs the marker written last with its own checksum. `fsync` on a shared file system is per-file metadata traffic, so many small chunk files can spend more time in metadata than bandwidth; a consolidated file per rank has one `fsync` per rank.

Validation is ordered to be cheap and fail-closed: first manifest and commit marker (presence, schema, config and tokenizer hashes, manifest checksum — first few kilobytes); then shard names and sizes against the manifest (metadata-only); last content checksums, which cost as much as the write (the notebook runs full checksums on the committed bundle and offers sampled mode checking every Nth chunk plus sizes for routine loads). A checkpoint failing any check is quarantined and the loader moves to the previous one. The checks catch accidents a checksum alone misses: a config or vocabulary change leaving shapes intact, and a partial upload with a manifest referencing a missing file.

### The Cost of a Save <a id="ckpt-cost" name="ckpt-cost"></a>

Let $S$ be checkpoint bytes and $g$ the writing ranks. A synchronous save stalls for the write time with aggregate bandwidth $\beta\_w$ shared among ranks:

$$\delta\_{\text{sync}} = \frac{S}{g \beta\_w}.$$

For $S = 98$ GB, $g = 8$, aggregate 2 GB/s, each rank gets 0.25 GB/s and the stall is 49 seconds. An asynchronous save stages each rank's shard into pinned host memory, so the stall is only the device-to-host copy,

$$\delta\_{\text{async}} = \frac{S}{g \beta\_{\text{d2h}}},$$

and the file-system write proceeds in the background. With pinned copies at 25 GB/s per GPU, staging a 12.25 GB shard takes about half a second. The asynchronous save is not free: the background write competes with the next checkpoint for bandwidth, and if it outlasts the interval the next save waits (backpressure); it also needs pinned staging memory of about $S/g$ bytes per rank. The measured slowdown while persisting matches the formula within 30% because I/O stacks are noisy. The page cache decides whether a save is real: a write returns when bytes enter the kernel cache, so timing without `fsync` reports a save finished before it is durable; the notebook times `fsync`.

A background write of $S/g$ bytes takes $P = S/(g \beta\_w)$ seconds: if $P < \tau$ the next save finds it done, while if $P > \tau$ the next save waits $P - \tau$. Two staging buffers, not one, are the minimum for a background write spanning a save. The staging copy can also hide behind the step: launched after the optimizer step, the device-to-host copy only has to finish before the next optimizer step overwrites the master weights; with the copy engine running concurrently with the following forward and backward,

$$\delta\_{\text{exposed}} = \max\left(0,\ \frac{S}{g \beta\_{\text{d2h}}} - T\_{\text{step}}\right).$$

A 12.25 GB shard at 25 GB/s (0.49 s) is fully hidden by a step longer than 0.49 s and exposed by about 0.39 s on a 100 ms step. The copy engine shares PCIe with gradient transfers and the loader; on an NVLink node gradients cross NVLink and the copy is relatively undisturbed, while on a PCIe-pair node contention raises exposed time beyond the formula. Remedies for short steps: stage in chunks as the step proceeds, increase the number of writers, or accept the exposed copy in the interval calculation.

### The Interval: Young, Daly and the Flat Optimum <a id="ckpt-interval" name="ckpt-interval"></a>

How often to save trades two wastes: a save costs $\delta$ seconds of stall, and losing work since the previous save costs rework after a failure. With checkpoints every $\tau$ seconds of compute, restart cost $R$, exponential failures of mean time between failures $M$, and $T\_s$ seconds of useful work, expected wall time is

$$W = \frac{T\_s}{\tau} M e^{R/M} \left(e^{(\tau + \delta)/M} - 1\right),$$

whose minimizer satisfies

$$e^{(\tau + \delta)/M}\left(1 - \frac{\tau}{M}\right) = 1,$$

giving to first order Young's rule $\tau^\ast = \sqrt{2 \delta M}$, with Daly's higher-order terms for $\delta < 2M$; waste at the optimum is about $\sqrt{2\delta/M}$. At $\delta = 60$ s and $M = 8$ h, Young gives 1,859 s and the exact root 1,819 s — a 31-minute interval with 6.5% waste; $\delta = 10$ s gives 759 s and 2.6%. The optimum is flat, so halving $\delta$ helps waste only by $1/\sqrt{2}$, and "every 1,000 steps" is a choice from neither $\delta$ nor $M$. [Section 23.10](#sec_lm_long_runs) measures $1/M$ from cluster traces.

| mean time to failure $M$ | $\delta = 10$ s: interval / waste | $\delta = 60$ s: interval / waste |
|---|---|---|
| 8 h | 752 s / 2.6% | 1,819 s / 6.5% |
| 1 h | 262 s / 7.5% | 618 s / 18.3% |
| 15 min | 128 s / 14.9% | 290 s / 36.8% |
| 6 min | 78 s / 23.6% | 170 s / 58.9% |

The interval converts to steps only through step time: at 0.4 s per step, 1,819 s is 4,548 steps; at 2 s per step, 910 steps. Saves must fall after the optimizer and scheduler update at a boundary that does not split a gradient-accumulation window or data epoch, with the data cursor at that boundary. At 98 GB every 1,819 s the storage rate is 54 MB/s average, and four retained checkpoints need 392 GB.

### Resharding and Validation <a id="ckpt-reshard" name="ckpt-reshard"></a>

A checkpoint written by eight ranks must load on four, six or three, because replacement allocations rarely match the failed job's world size. Saving each tensor as chunks with manifest offsets makes this overlap arithmetic: every new rank's slice overlaps some saved chunks, and the load reads only the overlapping pieces. The data cursor is one global integer so any world size replays the same sample multiset; a per-rank cursor duplicates or skips samples, the quietest resharding bug. Validation before loading checks commit marker, shard sizes and manifest checksums, and a failing checkpoint is never chosen as latest.

Equality after resharding is not bitwise: the reloaded run is compared against an uninterrupted reference over the next 20 steps, loss within three times the reference's own spread, and the first ten global batches' sample ids equal. The notebook kills rank 3 at step 150 and restarts on four ranks from the last checkpoint (`lm-ckpt-reshard`); scheduler and optimizer state must be present or the learning rate after resume is wrong.

A tensor of length $L$ written as $C$ chunks and read by $k$ new ranks, each owning $L/k$, is covered by overlapping chunks; at most $k - 1$ interval boundaries are crossed, so the planner reads at most $C + k - 1$ chunk pieces (11 for 8 to 4, 13 for 8 to 6) if the manifest keeps chunks ordered. A naive planner reading whole chunks and discarding overlap reads $C$ chunks per new rank, $k C$ in all.

Loading is a parallel I/O job and part of restart cost $R$. Reading $S$ bytes takes the same time as writing (49 s for 98 GB at 2 GB/s, 10 s at 10 GB/s); memory must be allocated before the read, casts cost time and bandwidth, and optimizer moments are twice the master's bytes. The notebook reports load time separately from the first step's time. A loader validating full checksums before reading doubles read time; per-chunk checksums verified as each range read completes pay one pass.

Two validation subtleties remain. RNG: per-rank generator states assigned to different token ranges at a new world size give different dropout masks even with identical weights, optimizer state and samples (hence the loss-band validation); a stateless or counter-based RNG seeded from global token position, step and layer makes masks a function of sample identity and enables bitwise equality across world sizes — the oracle uses the stateless form for deterministic checks and per-rank otherwise. Layout: tensor-parallel and pipeline degrees change the parameter-to-rank map, stage boundary and per-rank RNG streams; the load maps each shard to its new owner from the manifest, `torch.distributed.checkpoint` with DTensor metadata does this through its planner, and the from-scratch planner mirrors it. Time dimension: scheduler step count, loss scaler and EMA decay all restore scalars or kilobytes that are silent when wrong; the notebook's append-one-field checklist resumes with and without each field and reports the step at which trajectories separate.

### Failure Modes and Retention <a id="ckpt-failures" name="ckpt-failures"></a>

| failure | detection | protection |
|---|---|---|
| torn shard (writer dies mid-file) | checksum or size mismatch | temporary names, manifest last, checksum |
| manifest lost after shards written | missing commit marker | marker last, checksum in marker, orphan cleanup |
| stale temporary files fill the tier | directory listing; quota alarm | cleanup of directories older than the retention window |
| disk full during write | short write or `ENOSPC` | fail before promoting; keep previous checkpoint; quota headroom |
| corrupt storage (bit rot, bad sector) | full or sampled checksum at load | replicated copies, checksum on read |
| wrong config or tokenizer | config and vocabulary hashes | loader refuses the mismatch |
| silent model breakage (NaN, loss spike) | finite check and evaluation loss before promotion | keep last known-good and best-by-evaluation |
| concurrent saves in one directory | lock file or manifest checksum | per-job directory, rename discipline |
| metadata storm on the shared file system | save time against bytes; metadata operations counter | consolidated files, fewer chunks |
| stale local cache after a save | local and shared copies compared by commit id | cache keyed by commit id, verified on load |
| a rank's shard late | barrier stall; per-rank timing | staging failure policy; straggler diagnosis |

The NaN row is not an I/O failure: a NaN step produces a complete, checksummed checkpoint of a broken model, and resuming restarts into the defect. Promotion is therefore two-stage: the save commits the directory as a candidate, a validator checks saved parameters and optimizer moments are finite (cheap scan of the manifest's shards or sampled read) and, when available, folds in evaluation loss; only a passing candidate becomes latest. The previous latest is kept until promotion, and the retention window of a few checkpoints is the price.

Retention: keeping the last $K$ checkpoints at 98 GB costs $98K$ GB; keeping all grows at 54 MB/s average (4.7 TB per day). Keep the latest few plus a best-by-evaluation checkpoint, delete the rest in age order after promotion; orphaned temporary directories are cleaned by the same collector. The retention file lists checkpoint id, commit checksum, step, data cursor and evaluation score.

### A Worked Checkpoint Plan <a id="ckpt-plan" name="ckpt-plan"></a>

Qwen3-8B on a 64-GPU job (eight nodes of eight), fully FSDP-sharded ($k = 64$), global batch 2,097,152 tokens: state per rank is $98/64 = 1.53$ GB; one step costs $6 P T\_{\text{global}}/(N \eta F) = 6 \times 8.19 \times 10^9 \times 2{,}097{,}152/(64 \times 2 \times 10^{14}) = 8.05$ s at the achieved rate. Failure mean: eight nodes at one node failure per thousand node-hours give $M = 1000/8 = 125$ h. The shared file system delivers 10 GB/s aggregate, so each rank's 1.53 GB shard at 0.156 GB/s takes 9.8 s synchronously, while pinned staging at 25 GB/s per GPU takes 61 ms and hides inside the 8.05 s step.

Synchronous $\delta = 9.8$ s, $M = 4.5 \times 10^5$ s: Young gives $\tau^\ast = \sqrt{2 \times 9.8 \times 4.5 \times 10^5} = 2{,}970$ s, about 50 minutes or 369 steps, waste 0.66%. With asynchronous staging the exposed $\delta$ is zero and the background write ($P = 98/10 = 9.8$ s) is far below any sensible interval; using the small remaining staging exposure gives $\tau^\ast = \sqrt{2 \times 0.061 \times 4.5 \times 10^5} = 234$ s, 29 steps, waste 0.05%. Saving every 234 s writes 98 GB at 0.42 GB/s sustained against the 10 GB/s tier, with each 9.8 s write in the background; four retained checkpoints cost 392 GB. If failure rate doubles ($M = 62.5$ h), the async interval falls to 166 s (waste 0.07%) and the synchronous to about 2,100 s (0.93%). The practical message: asynchronous staging hidden behind the step turns checkpointing from a percent-level tax into a rounding error, at the cost of $2 \times 1.53 = 3.1$ GB of pinned host memory per rank and a background writer. If staging were exposed (a 0.1 s step), the 0.39 s would restore a synchronous-like interval and the plan would stage in chunks, spool to local NVMe, or use more writers.

The plan fixes save points after the optimizer and scheduler update of every 29th step, cursor at that boundary, directory named by step and commit, metadata validation on the writer and sampled checksum by one validator, promotion, cleanup. On resume, each of 64 ranks reads its 1.53 GB shard through range plans; 98 GB at 10 GB/s aggregate takes 9.8 s plus latency and cast — a restart cost $R$ of tens of seconds that $e^{R/M}$ accommodates. The background write appears as a 9.8 s band on the file-system row with no gap in the compute stream.

### Incremental, Layerwise and Memory-Pressure Checkpoints <a id="ckpt-incremental" name="ckpt-incremental"></a>

A delta checkpoint writes only tensors changed since the previous save: for a dense model that is everything, but for a frozen-backbone adapter job the changed set is the adapters plus unfrozen optimizer state, a few percent of $S$. The manifest references the previous checkpoint's chunks for unchanged tensors and new chunks for changed ones; the loader walks the chain, and retention must keep the base until every delta on it is deleted. The chain is the cost, so the standard schedule writes full checkpoints periodically with deltas between.

Layerwise checkpointing writes the shards of a subset of layers per save and cycles through the model: $S/n$ bytes per save, each layer every $n$ saves, with recovery combining chunks saved at different steps. Recovery is valid because optimizer moments are per-parameter and the step is one scalar; the resumed run is validated within the reference's spread as for a resharded load. Benefit: smaller per-save stall and smoother file-system load; cost: a more complex validator.

Memory pressure changes the save's target. A model whose optimizer state spills to host memory writes the host-resident shard without a device-to-host copy, removing staging; `CPUOffloadPolicy` already keeps moments on the host. A model larger than total host memory stages in windows, copying and writing one window at a time. A local NVMe spool receives the async write first (fast, per-node, no shared metadata) and a background uploader streams it to the shared tier; a node failure loses only the spool while earlier shared checkpoints remain. The spool adds a local tier to retention and a checksum check at upload; it suits large clusters because shared-tier burst bandwidth is the scarce resource.

A peer-memory checkpoint sends each rank's shard to a neighbour's host memory instead of the file system; on failure a survivor restores the lost rank's shard from the neighbour, taking a network copy rather than a file read and avoiding the shared tier for frequent saves. It is only as durable as the replica count, so periodic file-system checkpoints are still required for multi-node failures.

### Checkpointing Mixtures and Very Large States <a id="ckpt-large" name="ckpt-large"></a>

Qwen3-30B-A3B's 30.5 billion parameters at 12 bytes are 366 GB of state: on a 64-rank expert-parallel job that is 5.7 GB per rank and a 36.6 s synchronous write at 10 GB/s, small against a large-batch step; on the eight-GPU node of [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel) it would be 45.8 GB per rank and not fit. The manifest and shard structure are the same as dense: each expert's matrices are named by expert index, the manifest records which rank wrote which chunk, and a resume with a different expert degree maps chunks to new owners as tensor-parallel resharding does. Attention and router parameters are stored once per shard across data-parallel replicas; expert shards once per expert group; cursor and RNG per rank. Per-expert chunk layout reads expert reassignment as ordinary resharding, where a monolithic flat expert tensor would need shuffling.

A trillion-parameter dense model has a 12 TB state; at 10 GB/s a synchronous write is 1,200 s, and with $\delta \approx 1200$ s and $M$ of hours, $\tau^\ast \approx \sqrt{2 \times 1200 \times 4.5 \times 10^5} = 3.3 \times 10^4$ s — about nine hours — with 7.3% waste. The same three levers apply: async staging hidden behind the step with backpressure only if the write outlasts the interval, a local spool or object-store multipart upload using many writers, and fewer bytes (no compute copy or EMA unless needed). A 12 TB state every nine hours still moves 370 MB/s average and 12 TB per checkpoint; four retained checkpoints need 48 TB, and storage economics dominates the design.

Sparsity does not reduce the checkpoint — every expert is a parameter even though each token sees eight — so a sparse model is cheap per-token to compute and expensive per-parameter to save, forcing a shorter interval or more ranks. Dense and sparse models choose different operating points of the same curves, with $S$ the parameter that changes.

### Measuring Saves: Instrumentation and the Save Timeline <a id="ckpt-measure" name="ckpt-measure"></a>

The formulas are only as good as measured $\delta$ and persist time. A write returns when data reaches the page cache, so timing the `write` call alone reports tens of GB/s and calls a 98 GB save a few seconds. The honest measurement times `fsync` (or synchronous `O_DIRECT`/`sync`), dropping the page cache for a cold measurement and reporting both cold and warm numbers. On a shared file system `fsync` may return when the server has the data in cache; the client "persist" number is that `fsync`, and a write-back storage server can lose the last seconds on power failure — what replication across servers is for. `ckpt_records.jsonl` carries bytes, rank count, staging and upload start/end, `fsync` time and file count, and every derived notebook number comes from the record.

The asynchronous save's two completion handles make the timeline measurable: `AsyncSaveResponse` returns `staging_completion` (device-to-host copy done) and `upload_completion` (uploader done). The stall is the wait on the first, persistence the wait on the second minus the first, and backpressure the wait on the second before the next save can stage. Recording all three timestamps per rank gives the staging bars, upload bars, gaps and waits of the interval model. The notebook prints the slowest rank's bar alongside the average because the save barrier waits for it; an average that looks comfortable with a slowest shard 30 percent longer indicates a writer straggler.

### What the Notebook Measures <a id="ckpt-notebook" name="ckpt-notebook"></a>

The notebook asks how much training time a checkpoint costs synchronously and asynchronously, and whether a run killed on eight GPUs resumes on four with the same losses and samples. The model is the twelve-layer Qwen3-8B-width shape under the FSDP recipe of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) (training state 42.7 GB; 5.3 GB per GPU at $k = 8$, 10.7 GB at $k = 4$). The node part runs `torch.distributed.checkpoint` saves to local NVMe and the shared file system, synchronously and asynchronously with `async_save` and staging, comparing stall, persistence time and slowdown against the formulas; records are committed as `ckpt_records.jsonl`. T0 checks `d2l.young_daly` and `d2l.expected_waste` against the exact root and a 10,000-run Monte Carlo within 1%, and builds the worked table over 64 to 131,072 GPUs. The kill test resumes as described above, and an incomplete checkpoint must be rejected by `d2l.validate_checkpoint`. T1 runs two gloo ranks with the reference model's 2.2 GB state, kills one, restarts on one, and measures synchronous against asynchronous stall. Claims: asynchronous stall smaller than synchronous by the write-to-staging bandwidth ratio; resuming at a different world size reproduces sample order exactly and loss within the band; Monte Carlo matches the closed form within 1%.

### Summary <a id="summary-9" name="summary-9"></a>

- A checkpoint holds fp32 master weights and two Adam moments (12 bytes per parameter against 16 in memory), plus scheduler, RNG, EMA, loss scaler and the single global data cursor; never gradients or activations.
- A sharded save writes each rank's shard once, records chunk offsets in a manifest, and commits with an atomic marker; validation checks marker, sizes and checksums, and promotion keeps the last known-good checkpoint until a candidate passes finite checks.
- A synchronous save stalls for $\delta\_{\text{sync}} = S/(g \beta\_w)$; an asynchronous save stalls only for staging $\delta\_{\text{async}} = S/(g \beta\_{\text{d2h}})$, keeps about $S/g$ pinned host memory per rank, and pays backpressure when the write outlasts the interval. The staging copy hides behind the step when $S/(g\beta\_{\text{d2h}}) \le T\_{\text{step}}$.
- The interval satisfies $e^{(\tau+\delta)/M}(1 - \tau/M) = 1$, with Young's rule $\tau^\ast = \sqrt{2\delta M}$, Daly's correction $\sqrt{2\delta M} - (2/3)\delta$, and waste $\sqrt{2\delta/M}$: for $\delta = 60$ s, $M = 8$ h, 1,859 s by Young and 1,819 s exact, about 6.5% waste. The restart cost $R$ does not move the interval under exponential failures.
- Resharding reads overlapping chunks into the new layout (at most $C + k - 1$ chunk pieces and exactly $L$ bytes); the global data cursor preserves the sample multiset; equality is within the reference's spread, not bitwise, because per-rank RNG states do not survive a world-size change — bitwise needs a stateless RNG.
- Variants of the saved state cost 12 bytes per parameter (98 GB for Qwen3-8B), 14 with bf16 weights, 16 with an EMA; delta, layerwise, spooled and peer-memory schemes trade bytes and durability differently. A mixture's checkpoint covers every expert (366 GB for Qwen3-30B-A3B), and a 12 TB dense state gives a nine-hour interval at 10 GB/s.
- The notebook measures both stalls against the formulas, verifies Young-Daly against a Monte Carlo within 1%, and kills rank 3 on eight GPUs to resume on four with matching samples and loss.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. **(derive) Daly's correction.** Derive the next-order term at $\delta/M = 0.05$ and the error of Young's rule there; compare the exact minimizer with $\sqrt{2\delta M}$.
1. **(derive) Pinned staging memory.** Derive pinned host memory per rank to stage a 98 GB state at $g = 8$, and the rank count that exceeds a host's memory.
1. **(measure) Writer threads.** Measure persistence time against writer-thread count; where does the shared file system's bandwidth or metadata service bind?
1. **(measure) The planner's reads.** Measure the planner's read count for 8 to 6 as world size changes and compare with the overlap bound.
1. **(check) A forgotten scheduler.** Forget scheduler state on resume and show the wrong learning-rate schedule; restore it and show the trajectory rejoins.
1. **(open) A peer in-memory checkpoint.** Keep each rank's neighbour shard in host memory, measure recovery time against the file path, and say when it wins.
1. **(derive) Exposed staging against step time.** For 98 GB over 64 ranks at 25 GB/s per GPU, compute exposed staging for step times 0.1, 0.4 and 1 s, and the interval and waste each implies at $M = 125$ h.
1. **(derive) Chunk count against metadata time.** 98 GB as 64, 6,400 or 640,000 files: estimate metadata cost at 0.5 ms per file against bandwidth time at 10 GB/s, and choose granularity.
1. **(measure) Resharded RNG and dropout.** Resume eight ranks on four with per-rank RNG states and with a stateless RNG seeded by global token position; which comparison is bitwise?
1. **(derive) The 131,072-GPU projection.** Reproduce interval, waste, rework GPU-hours and storage rate for $\delta = 10$ s and 60 s; which term must halve to bring wall-time checkpoint waste under five percent?

## Failures, Elasticity and Goodput <a id="sec_lm_long_runs" name="sec_lm_long_runs"></a>

[Section 23.9](#sec_lm_checkpoints) left the time between failures as a parameter $M$; on a real cluster it is small. A published 54-day run on 16,384 GPUs logged 419 unexpected interruptions — about one every three hours, most GPU-related — and each stopped all 16,384 GPUs until restart. A run that size cannot avoid failures; it can only decide what a failure costs. This section asks what the failure rate is, whether every failure must stop everything, and what fraction of a cluster-hour becomes training progress.

### Failure Statistics <a id="fail-rates" name="fail-rates"></a>

With $c$ interruptions over exposure $T$ node-days, the Poisson rate is $\hat{\lambda} = c/T$ per node-day, with 95% Garwood interval

$$\left[\frac{\chi^2\_{2c, 0.025}}{2T},\ \frac{\chi^2\_{2(c+1), 0.975}}{2T}\right].$$

The 419 interruptions on 16,384 GPUs (2,048 nodes) over 54 days give $419/(2{,}048 \times 54) = 3.79$ per thousand node-days for eight-GPU nodes, the default of `d2l.failure_rate(gpus, source)`, with research-cluster alternatives `'rsc1'` and `'rsc2'`; transplanting a rate across hardware generations is a projection, labelled as one. The paper's cause table sums to 419 only with Faulty GPU $= 148$ (35.3%, while the printed table says 30.1%); the cell uses the counts.

If each node fails independently at rate $r\_{\text{node}}$ per hour and the job spans $N$ nodes, the job rate is $N r\_{\text{node}}$ and

$$\mathbb{E}[t\_{\text{failure}}] = \frac{1}{N r\_{\text{node}}}.$$

At 16,384 GPUs the rate is 7.76 failures per day and the expected interval 3.09 hours — the $M$ [Section 23.9](#sec_lm_checkpoints) used. Doubling nodes halves the interval. GPU and HBM failures dominate, then NICs, hosts and software; silent data corruption is rare but hardest to see. The two rates are one number in different units: $0.00379$ per node-day divided by eight GPUs is $4.74 \times 10^{-4}$ per GPU-day, one per 2,110 GPU-days. Independence fails for correlated causes such as a rack power shelf or switch, making the job fail faster than the product; the notebook plots the empirical distribution of the 419 gaps beside the Poisson fit.

| GPUs | nodes | failures per day | mean time to failure | $P(\text{no failure in 30 days})$ |
|---|---|---|---|---|
| 64 | 8 | 0.030 | 792 h | 0.40 |
| 256 | 32 | 0.121 | 198 h | 0.026 |
| 1,024 | 128 | 0.485 | 49.5 h | $4.8 \times 10^{-7}$ |
| 4,096 | 512 | 1.94 | 12.4 h | $5 \times 10^{-26}$ |
| 16,384 | 2,048 | 7.76 | 3.09 h | $7 \times 10^{-102}$ |
| 131,072 | 16,384 | 62.1 | 23 min | essentially zero |

At 64 GPUs a 30-day run has even odds of no interruption; at 1,024 GPUs the probability is five in a million; beyond a few thousand GPUs an uninterrupted run does not happen. The table bridges to the checkpoint interval: $M$ falls linearly with $N$ while $\delta$ and $S$ grow with the model, and the last row's 23 minutes is shorter than a large checkpoint's load time — where asynchronous saves and distributed spools are not optional.

Two caveats qualify the Poisson model. Cluster events are neither independent nor memoryless: nodes that failed once have higher hazard (persistent defects), rack power shelves and switches take several nodes together, and software or configuration bugs cluster in time. The 419 gaps are overdispersed relative to Poisson; a two-class hazard (healthy $r\_h$, degraded $r\_d \gg r\_h$) and a negative-binomial mixture widen the gap distribution, and the notebook fits its dispersion beside the Poisson mean. Failure causes also differ in kind: fail-stop failures are caught by the collective timeout, fail-slow by the straggler detector, silent data corruption only by checksums and gradient-norm monitors, and wear-in and wear-out follow a Weibull hazard $h(t) = (k/\lambda)(t/\lambda)^{k-1}$ (survival $\exp(-(t/\lambda)^k)$, mean $\lambda\Gamma(1+1/k)$), with $k < 1$ wear-in, $k = 1$ exponential and $k > 1$ wear-out. For correlated failures, a job spanning $R$ racks of $R\_n$ nodes fails at $N r\_{\text{ind}} + R r\_{\text{rack}}$, not $N(r\_{\text{ind}} + r\_{\text{rack}} R\_n)$, because rack events are shared; the notebook separates events by size and reports both models.

### Detection <a id="fail-detection" name="fail-detection"></a>

Detection sets how much work is lost before recovery starts. A collective timeout or abort ([Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs)) catches a dead or hung rank at the next collective; launch health checks keep known-bad nodes out; the straggler detector of [Section 23.8](#sec_lm_distributed_profiling) catches a slow rank, treatable as a failure once its excess exceeds the checkpoint interval. Silent corruption needs its own instrument: each replica checksums its stored state at each checkpoint, and `d2l.replica_checksum` compares checksums next time, healing a mismatched replica from a peer. A corrupted gradient before the all-reduce is invisible to checksums — every replica averages the same wrong gradient — and shows only as a gradient-norm outlier on the offending rank.

| mechanism | catches | detection delay | cost |
|---|---|---|---|
| collective timeout | a dead or hung rank | the next collective that waits on it | one timeout per hang |
| launch health check | a known-bad node | before the job starts | a probe per node |
| host heartbeat | a lost host or NIC | seconds to minutes | a background thread |
| straggler detector | a slow rank | window times steps (default 50 by 5) | one statistic per rank |
| replica checksum | corrupted stored state | the next checkpoint | a checksum pass |
| gradient-norm monitor | a pre-reduce corruption | the step it enters | one norm per step |

The timeout is a trade: too short declares a slow healthy rank dead and costs a restart; too long makes the whole job wait on a hang. Set it at two to four times the slowest healthy step measured from the run's own trace, not at fixed minutes, and record the reason string to distinguish hang from dead rank. With timeout $T\_t$, false-kill cost $c\_{\text{fp}}$ (restart plus rework), and per-step hang probability $p\_{\text{hang}}$, expected cost per step is

$$N T\_t p\_{\text{hang}} + c\_{\text{fp}}\\, P(t\_{\text{step}} \gt T\_t),$$

falling linearly in $T\_t$ against the step-time tail above it; the optimum is the smallest timeout keeping the false-kill rate below the hang rate per day. With two percent relative spread the tail above three times the median is practically zero; straggler tails need a larger multiple or a robust quantile.

The gradient-norm monitor is a small statistical exercise. A healthy global norm is concentrated within a few percent; a high-bit flip in one rank changes that rank's contribution by $O(1)$, moving the global norm by that fraction over $\sqrt{N}$ — small at 16,384 ranks. A per-rank monitor compares the local norm with its own window and flags spikes, the right instrument for a single-rank flip; global monitors catch only large or simultaneous corruptions. A low-order mantissa flip may not move the norm at all and escapes every norm monitor, which is why stored-state checksums and redundant replica computation exist; corruption passing every monitor is caught, if at all, by validation loss or cross-replica comparison at a checkpoint.

### Recovery Designs <a id="fail-recovery" name="fail-recovery"></a>

Restart from the last checkpoint is the baseline: every GPU stops for the restart and rework since the last save, costing $\tau/2 + R$ per GPU on average; with stall $\delta$ every $\tau$, the training fraction is

$$1 - \frac{\delta}{\tau} - \frac{\tau/2 + R}{M}.$$

At $M = 3.09$ hours, $\delta = 60$ s and $R = 10$ minutes, the optimum of [Section 23.9](#sec_lm_checkpoints) gives $\tau^\ast = 1{,}155$ s, 10.4% waste from checkpoints and rework plus 5.4% from restarts — about 84% of wall time trains (replicating the derivative $\tau^\ast = \sqrt{2\delta M}$). Hot spares and automatic rescheduling shorten $R$; elastic world size lets the job continue on fewer GPUs while a replacement is found, with `torchrun`'s node range and the global `CursorSampler` restarting a healthy subset on the same sample stream. Pipeline-template reconfiguration and preemptible-instance training are the pipeline and queue versions of the same idea.

Replica-group fault tolerance attacks the other term: split data-parallel ranks into $G$ replica groups, each holding a full model copy (FSDP-sharded internally if needed) and processing disjoint data, with gradients reduced across all $G$ groups by a fault-tolerant communicator. When a rank fails, only its group pauses; the other $G - 1$ continue at $(1 - 1/G)$ capacity with the failed group's gradient contribution absent — producing $G - 1$ replicas' worth of tokens, so the learning-rate schedule counts tokens rather than steps. A replacement joins, heals $S\_{\text{rg}}$ bytes at link rate $\beta$, taking $T\_{\text{heal}} = S\_{\text{rg}}/\beta$, and rejoins. A failure costs $T\_{\text{heal}}/(G M)$ of job time rather than global rework: with $G = 8$, a 16 GB shard at 25 GB/s heals in 0.64 s, within a percent of one. The job needs a quorum of healthy replicas; the overlay's price is the constant extra reduction across groups (same volume as the data-parallel reduction it replaces) and memory and network for $G$ full copies.

Elastic resizing makes this explicit at the launcher. A 16-GPU job in two nodes of eight with layout $(4, 2, 2, 1)$ loses a node, leaving eight GPUs: rendezvous forms an eight-rank world, and the largest feasible layout — e.g. $(2, 2, 2, 1)$ with tensor groups inside the node — doubles state per rank from 8.2 to 16.4 GB and doubles each rank's pipeline tokens; the checkpoint is resharded into the eight-rank mesh, process groups rebuilt, CUDA graphs recaptured, and the first steps charged to recovery. The global data cursor keeps the sample stream. Weak scaling halves the global batch and throughput; fixed batch doubles tokens per GPU and step time does not fall proportionally. With remaining useful work $W$ tokens, full throughput $R$, half-size $R/2$, and wait $w$ for a replacement, waiting gives $w + W/R$ against $W/(R/2)$ for proceeding; the job proceeds if $w \gt W/R$. The elastic run integrates goodput over time spent at each world size.

### Goodput and the Cluster <a id="fail-goodput" name="fail-goodput"></a>

Goodput is productive step time divided by wall time. A cluster-hour ledger has five lines: checkpoint stalls $\delta/\tau$, rework and restart after failures, jitter and stragglers of [Section 23.8](#sec_lm_distributed_profiling), queueing and allocation delay, and productive steps. First-order

$$g = \left(1 - \frac{\delta}{\tau}\right)\left(1 - \lambda\left(R + \frac{\tau}{2}\right)\right),$$

with $\lambda = 1/M$. The notebook closes the ledger of the two-node bundles of [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) and the kill run of [Section 23.9](#sec_lm_checkpoints): wall time equals steps times step time plus stalls, restart and rework, with residual under 5%; goodput is written to `lm-par-goodput` and consumed by [Section 22.8](06_hardware.md#sec_lm_energy_cost) as the factor $g$.

At cluster level a job of thousands of GPUs is scheduled gang-style — all nodes at once — so queueing delay falls on the whole job; the published cluster trace ([Characterization of Large Language Model Development in the Datacenter](https://arxiv.org/abs/2403.07648)) shows delay by job size and GPU-hours by job type, and Pollux multiplies throughput by a statistical efficiency accounting for job shape and cluster contention. The notebook runs a FIFO-against-priority gang-scheduling simulation on a trace sample. Queueing multiplies goodput by $T\_{\text{run}}/(T\_{\text{run}} + T\_{\text{queue}})$, which dominates for large gang jobs; the product form's cross term is small when each waste is a few percent.

The ledger is an identity the notebook checks:

$$T\_{\text{wall}} = T\_{\text{queue}} + T\_{\text{run}}, \qquad
T\_{\text{run}} = T\_{\text{productive}} + T\_{\text{stall}} + T\_{\text{rework}} + T\_{\text{restart}} + T\_{\text{detect}} + T\_{\text{jitter}} + T\_{\text{other}},$$

with $T\_{\text{stall}} = T\_{\text{run}} \delta/\tau$ and $|T\_{\text{other}}|/T\_{\text{wall}} \lt 5\\%$ (cross terms, profiler overhead, evaluation, logging, measurement uncertainty). A worked ledger for the 16,384-GPU job at $M = 3.09$ h, $R = 10$ min, one percent jitter and 15 percent queueing compares the save costs:

| term | asynchronous, $\delta = 10$ s | synchronous, $\delta = 60$ s |
|---|---|---|
| interval $\tau^\ast$ | 472 s | 1,155 s |
| checkpoint stall $\delta/\tau^\ast$ | 2.1% | 5.2% |
| rework $\tau^\ast/(2M)$ | 2.1% | 5.2% |
| restart $R/M$ | 5.4% | 5.4% |
| jitter and stragglers | 1.0% | 1.0% |
| other | 0.5% | 0.5% |
| productive, of run time | 88.9% | 82.7% |
| goodput, of wall time (queue included) | 75% | 70% |

The product form gives 88.5 and 84.8 percent of run time, within a point of the ledger's sums; queueing multiplies both. The asynchronous save's five-point goodput gain exceeds the jitter term, for the price of pinned staging memory and a background writer. At cluster level aggregate goodput is productive GPU-hours over allocated GPU-hours, so large jobs' queueing hours and small jobs' idle hours both enter the denominator; backfilling small jobs into gaps raises the cluster sum without changing a single large job's goodput.

### Failure Injection and Reliability Testing <a id="fail-injection" name="fail-injection"></a>

The recovery machinery is tested with injected faults, one per failure class:

| injection | class | expected detection | expected recovery |
|---|---|---|---|
| `kill -9` of one worker | fail-stop | collective timeout or heartbeat | restart or replica heal |
| `SIGSTOP` of one worker | hang | collective timeout | abort and restart |
| network drop on one node (`iptables`) | partition | timeout on the boundary collectives | elastic resize or replica heal |
| a calibrated sleep on one rank | fail-slow | straggler detector | exclude rank or wait |
| a flipped bit in an optimizer shard | stored corruption | replica checksum at the next check | heal from a peer copy |
| a flipped bit in a local gradient | silent corruption | gradient-norm monitor, maybe | loss monitoring or nothing |
| a full disk or a quota hit | storage failure | failed save, previous checkpoint kept | restore the previous checkpoint |
| `SIGTERM` with a grace period | preemption | signal handler | checkpoint in the grace period |

Each injection runs against a baseline of the same job and records four numbers: injection-to-detection time, detection-to-recovery time, lost GPU-seconds, and the ledger category moved. Its value is the gap between the injected class and the monitor's claimed coverage: the flipped local gradient is missed by the checksum and may or may not be caught by the norm monitor. CI loopback injections run on gloo CPU ranks with the reference model; node-level injections (partition, node kill, preemption) run on the committed GPU bundle; nothing is injected on a shared production allocation without a blast-radius bound. The four earlier injections of [Section 23.8](#sec_lm_distributed_profiling) are the performance-side counterparts.

### Throughput, Scale and the Learning-Rate Clock <a id="fail-clock" name="fail-clock"></a>

Elastic and replica-tolerant jobs change the number of optimizer steps per unit of progress, so the schedule must key to a clock resizing does not change: the token count. Learning rate is a function of tokens seen, the data cursor advances by tokens, evaluation cadence is in tokens, and the optimizer step count is kept only for bookkeeping. When the world halves, token throughput halves; optimizer steps per token stay the same (fixed global batch) or double (batch shrinks with the world), and the model sees the same learning-rate curve against tokens in both, differing only in gradient noise. A step-keyed schedule would advance the learning rate at a different pace per token after every resize, and the trajectory would leave the reference.

During a replica heal, with one group down the step's tokens are $(G - 1)/G$ of the full batch; averaging gradients over surviving tokens is unbiased for the surviving batch and keeps the same token clock, with slightly larger variance per step. Per-replica normalization would change the gradient scale and violate the token-weighting rule of [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel); the global-token denominator is what makes the survivors' average right. Adam's moments are batch-independent; the critical-batch condition of [Section 9.8](01_optimization-03-batch-size.md#sec_batch_size) bounds what survivors should accumulate, and a fixed global batch at half the world doubles tokens per GPU and may exceed the critical batch. The elastic ledger reports tokens per second at each world size.

### Elasticity in Practice <a id="fail-elastic" name="fail-elastic"></a>

An elastic job treats world size as a variable: `torchrun` with a node range runs a rendezvous service; on join or leave a new rendezvous forms a new world, every process rebuilds its process groups, reads the last checkpoint into the new mesh, and continues from the global data cursor. Three costs follow: the checkpoint is resharded into the new layout (a 16-to-12 resize leaves one axis, usually data parallelism, to absorb the remainder, and the loader picks the largest feasible configuration); process groups and collective plans are rebuilt and captured CUDA graphs recaptured, with the first step slower and charged to recovery; and throughput per step changes, so the goodput ledger integrates time at each world size rather than multiplying by one step time.

Elasticity pays when failures are frequent enough that waiting for a full allocation costs more than running slower on survivors. It does not change per-step efficiency, and repeated resizes pay reconfiguration each time; the optimal policy compares one more resize with the expected wait for a replacement.

A worked ledger: a 16-GPU job with global batch 2,097,152 at 200 TFLOP/s spends $6 P T/(N \eta F) = 32.2$ s per step; at eight GPUs the same batch takes 64.4 s (tokens per GPU double), while a weak-scaling batch of 1,048,576 takes 32.2 s — either policy halves token throughput. With $W = 10^{10}$ tokens left, the full-size remaining time is $1.54 \times 10^5$ s (42.7 h); waiting gives up to $w + 42.7$ h against 85.4 h for proceeding immediately. Wait whenever $w \lt W(1/R\_8 - 1/R\_{16})$, i.e. $w \lt 42.7$ h for half throughput: resize only when the scheduler cannot say when a node will free or preemption forces it. The smaller world's throughput is not exactly half (fewer pipeline stages reduce bubble, smaller tensor degree may lower the ratio); the ledger uses measured throughputs. For a long remaining run, waiting for the replacement is usually worth more than half throughput — elasticity's value concentrates in open-ended waits and forced preemptions.

### Reliability at 100,000 GPUs: A Projection <a id="fail-projection" name="fail-projection"></a>

Pushing the rates to a 131,072-GPU job as a projection: at the published rate the job sees 62.1 failures per day, one every 23.2 minutes, and the median gap is $M \ln 2 = 16.1$ minutes. With hidden asynchronous staging ($\delta = 10$ s), $\tau^\ast = \sqrt{2 \times 10 \times 1392} = 167$ s and waste $\sqrt{2 \times 10/1392} = 12.0$ percent; with a synchronous save ($\delta = 60$ s), $\tau^\ast = 409$ s and waste 29 percent. Checkpointing alone costs twelve to thirty percent of wall time before restart, detection or rework — the checkpoint's cost, not the machine learning, sets cluster efficiency, and replica recovery, non-stop state and incremental saves are no longer optional.

Rework in GPU-hours: a failure at a random time loses $\tau/2$ on every GPU, $131{,}072 \times 83.5 = 1.09 \times 10^7$ GPU-seconds $= 3{,}041$ GPU-hours per failure for the 167 s interval; 62 failures per day is $1.89 \times 10^5$ GPU-hours per day against $3.1 \times 10^6$ capacity, 6.1 percent. Storage: 98 GB every 167 s is 0.587 GB/s and 50.7 TB per day, so a month of retained checkpoints at four copies is hundreds of terabytes and sustained tier bandwidth becomes the budget. The numbers are projections: a real job would not use FSDP over all ranks (the gather threshold forbids single-digit tokens per GPU), and future hardware failure rates are unknown; rows are marked measured or projected.

The projection shows which term changes first: rework is linear in $M$ and $N$ and falls with a shorter interval, replica recovery or peer-memory state; stall falls only with $\delta$ (async save, spool, host-resident optimizer); detection falls with heartbeats and side channels. Halving the failure rate and halving $\delta$ improve goodput by the same first-order amount.

### A Long-Run Checklist <a id="fail-checklist" name="fail-checklist"></a>

| check | what it verifies | where it is taught |
|---|---|---|
| ranks and hostnames | world size, rank-to-host map, no duplicate local ranks | [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) |
| device mesh locality | every group fits the node block it was meant to | [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) |
| clock alignment | rank offsets fresh; wall-clock differences recorded | [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) |
| collective ordering | same group creation and collective sequence on every rank | [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) |
| feasibility and ranking | product, divisibility, memory and predicted step time | [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) |
| baseline trace | breakdown per rank, straggler detector, exposed fraction | [Section 23.8](#sec_lm_distributed_profiling) |
| checkpoint round trip | save, validate, reshard, resume, sample ids match | [Section 23.9](#sec_lm_checkpoints) |
| restart rehearsal | kill a rank, measure detection, load and re-warmup | [Section 23.10](#sec_lm_long_runs) |
| failure budget | interval, spares, checksums, goodput target | [Section 23.10](#sec_lm_long_runs) |
| monitoring and alerts | timeout, gradient norm, heartbeat, quota, ledger | [Section 23.8](#sec_lm_distributed_profiling) and this section |

The first four checks run in the job's first minute and catch mistakes that would waste an allocation; the middle three calibrate the cost model and trace baseline; the last three turn formulas into an operating point. A run that passes has a measured baseline, a tested restart and a declared goodput target; a run that skips a row bets on failure not happening, which the scaling table shows is a poor bet above a few thousand GPUs. Assignment A6b rehearses the checkpoint, simulator and kill-and-resume rows.

### Queueing, Gang Scheduling and the Cluster Ledger <a id="fail-queue" name="fail-queue"></a>

Queueing is measured, not derived, because gang scheduling's wait depends on the job mix. The public cluster trace gives each job's GPU count, arrival, start and end; queue delay is start minus arrival; the cluster-hour ledger sums wall time times GPUs over jobs, partitioned by job size. Two regularities: mean wait rises sharply with job size, because a gang job waits for a moment when thousands of GPUs are free simultaneously; and the GPUs a waiting job is not using are free capacity, so the scheduler may backfill small jobs into them — a large job's queue delay is not cluster idle time, and the two must be reported separately. A cluster can be fully busy with small jobs while its large jobs wait for days.

The aggregate ledger can be computed two ways that should agree: productive GPU-hours over total capacity-hours, or allocation-weighted job goodput plus idle capacity between jobs. Their difference is stranded capacity, reported as the ledger's last column. Priority and backfill scheduling raise the aggregate by filling small jobs into a large job's wait without delaying its start; the FIFO-versus-priority simulation quantifies it on a trace sample. Preemption enters from the other side: progress counts as rework while the scheduler gains capacity, the discount priced against the rework. The ledger connects to [Section 22.8](06_hardware.md#sec_lm_energy_cost), where cost per token divides GPU-hour price by goodput; omitting queue time or stranded capacity understates real cost.

### Measuring a Failure's Cost from the Traces <a id="fail-cost-trace" name="fail-cost-trace"></a>

From rank logs and checkpoint records: with $s\_c$ the last committed checkpoint step, $s\_f$ the failure step, $t\_{\text{det}}$ detection delay, $R$ restart time and $T\_{\text{step}}$ step time, lost GPU-seconds are approximately

$$\text{lost} = N\left[T\_{\text{step}}(s\_f - s\_c) + t\_{\text{det}} + R\right],$$

the three terms being rework, detection and restart. A worked event: 16,384 GPUs, 0.5 s steps, failure 500 s after the last save (1,000 steps reworked), 30 s detection and 600 s restart give $16{,}384 \times (500 + 30 + 600) = 1.85 \times 10^7$ GPU-seconds, 5,145 GPU-hours; at $M = 3.09$ h, 7.76 events per day cost about 40,000 GPU-hours per day, 10.1 percent of the job's 393,216 GPU-hours per day. The decomposition shows which term a change affects: a faster heartbeat changes only detection; a shorter interval changes rework; a hot spare changes restart. The parser keeps the three columns separate and prints median and worst event.

### What the Notebook Measures <a id="fail-notebook" name="fail-notebook"></a>

The notebook asks how much of a run survives failures under checkpoint restart and replica recovery, and whether the ledger accounts for committed multi-node wall time. T0 fits rates and Garwood intervals from transcribed tables (`lm-failure-tables`: the Llama 3 interruption table, the two research-cluster rates, OPT-175B counts) and reproduces the published projections at 16,384 and 131,072 GPUs. A 30-day Monte Carlo at 64 to 131,072 GPUs compares restart (the two deltas of [Section 23.9](#sec_lm_checkpoints)) against replica recovery (heal time from hardware bandwidths) and plots waste against GPU count. T3 demonstrates replica recovery with torchft: two replica groups of four GPUs on the twelve-layer shape, one rank killed at step 100, survivors continuing while the replacement heals, with lost GPU-seconds compared with the restart run of [Section 23.9](#sec_lm_checkpoints); a second injection flips a bit in one replica's stored optimizer moment (caught by `d2l.replica_checksum`) and in a local gradient before the all-reduce (which the checksum misses and only a gradient-norm outlier shows). Ledger and cluster-trace cells run at T0; the trace cell samples the public trace and simulates FIFO against priority gang scheduling. T1 runs torchft on $2 \times 2$ gloo CPU ranks with the reference model. Claims: the Monte Carlo matches the closed form within 1% at small $\lambda\tau$; replica recovery turns a failure's cost from every GPU's rework into one group's heal; the ledger residual is under 5% of wall time; the checksum catches stored-state corruption and misses the pre-reduce corruption.

<a id="sec_lm_a6b" name="sec_lm_a6b"></a>The chapter's assignment A6b lives at the end of this section: assemble the tensor-parallel and pipeline-parallel blocks of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) and [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel) and verify them against a single GPU, build a schedule simulator within ten percent of a measured bubble, and kill and resume a run across a change of world size as in 6.9.

### Summary <a id="summary-10" name="summary-10"></a>

- Failures are Poisson events over an exposure: rate $c/T$ per node-day with a Garwood interval; the published Llama 3 rate is 3.79 per thousand node-days, and job time between failures is $1/(N r\_{\text{node}})$ — 3.09 hours at 16,384 GPUs.
- Detection uses collective timeouts, launch health checks and straggler monitors; replica checksums catch corrupted stored state at the next check but not a pre-all-reduce corrupted gradient, which is averaged into every replica and shows only as a gradient-norm outlier. The timeout optimum balances $N T\_t p\_{\text{hang}}$ against the false-kill tail $c\_{\text{fp}} P(t \gt T\_t)$.
- Restart from checkpoint costs $\tau/2 + R$ per GPU and gives training fraction $1 - \delta/\tau - (\tau/2 + R)/M$; hot spares, elastic world size with a global cursor, pipeline templates and preemptible training shorten the restart. Replica-group tolerance lets surviving groups continue while one heals from a peer at cost $T\_{\text{heal}}/(GM)$, $T\_{\text{heal}} = S\_{\text{rg}}/\beta$.
- Goodput is productive step time over wall time, a ledger of checkpoint stalls, rework and restart, jitter, queueing and productive steps: $g = (1 - \delta/\tau)(1 - \lambda(R + \tau/2))$; the worked 16,384-GPU rows give 75% wall-time goodput for asynchronous saves against 70% synchronous.
- The 3.79 rate gives mean times to failure of 792 h at 64 GPUs, 49.5 h at 1,024 and 3.09 h at 16,384; Poisson assumptions fail on persistent defects and rack common causes, captured by the two-class hazard and rack-rate formula $N r\_{\text{ind}} + R r\_{\text{rack}}$. Queueing is not cluster idle time: the ledger reports queue time and stranded capacity separately.
- A failure's lost time decomposes as $N[T\_{\text{step}}(s\_f - s\_c) + t\_{\text{det}} + R]$; at 16,384 GPUs, a 500 s rework, 30 s detection and 600 s restart cost 5,145 GPU-hours, and 7.76 failures per day are about 10 percent of daily GPU-hours.
- At 131,072 GPUs the projected failure mean is 23 minutes and the median gap 16 minutes; the asynchronous interval is 167 s with 12 percent waste and the synchronous 409 s with 29 percent, before rework, detection and storage costs.
- The notebook fits rates and Garwood intervals, runs a 30-day Monte Carlo, demonstrates replica recovery with torchft, and closes the ledger within 5% of wall time.

### Exercises <a id="exercises-10" name="exercises-10"></a>

1. **(derive) The Garwood interval.** Compute the 95% Garwood interval for 419 events in 110,592 node-days and compare with the point rate 3.79 per thousand node-days; how does it widen when exposure halves?
1. **(derive) Where replica recovery stops winning.** Derive the heal time at which replica recovery stops beating restart for $G = 8$, and the shard size where a 25 GB/s link reaches it.
1. **(measure) Queueing by job size.** Measure queueing delay by job size in the public trace; compare large and small jobs.
1. **(check) Launch probability at scale.** Check that launching 4,096 nodes with $q = 0.1\\%$ succeeds with $(1-q)^N$; how many retries or exclusions make first launch likely?
1. **(open) A failure budget.** For a 100,000-GPU run, choose checkpoint interval, spares and checksum period reaching 90% goodput and defend each number.
1. **(derive) The scaling table.** From 3.79 per thousand node-days, reproduce the six-row table, compute the Garwood interval for 419 events, and find the GPU count where mean time to failure falls below a 10-minute restart.
1. **(derive) Correlated rack failures.** A job spans 512 racks of 32 nodes; nodes fail at one per thousand node-hours, racks at one per $10^5$ rack-hours. Compute failure rate under independent and common-cause models and the fraction of multi-node failures.
1. **(measure) Timeout optimization.** From a committed run's step-time distribution, evaluate $N T\_t p\_{\text{hang}} + c\_{\text{fp}} P(t \gt T\_t)$ for several timeouts; compare the optimum with the two-to-four-times rule.
1. **(derive) Elastic sizing threshold.** 10,000 tokens left, 400 tokens/s at full size or half that after resizing; replacement wait $w \sim U[0, 600]$ s. Derive the threshold wait below which waiting is better, and its probability.
1. **(measure) The ledger's residual.** Close the ledger for a committed run from wall time, checkpoint records, rank logs and failure times; if residual exceeds 5%, name the unlogged category.
1. **(derive) Queueing and stranded capacity.** For 1,000 jobs, 100,000 capacity GPU-hours, 82,000 GPU-hours of jobs and 71,000 goodput-weighted allocation, compute allocated goodput, stranded capacity and the cluster aggregate; what scheduling change moves each?
