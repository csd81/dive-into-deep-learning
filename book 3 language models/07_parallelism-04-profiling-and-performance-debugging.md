# Parallelism Beyond One Node — Part 4 of 4

Part 4 of 4 of [Parallelism Beyond One Node](07_parallelism.md).

## Profiling and Performance Debugging of Distributed Runs <a id="sec_lm_distributed_profiling" name="sec_lm_distributed_profiling"></a>

[Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) left a
residual: the cost model predicts the order of the layouts and most of their
step times, and a layout still runs a few MFU points below its prediction. The
reader has read one GPU's profile in the optimization chapter and climbed its
ladder of host overhead and fusion; in a distributed step the GPU whose timeline
one reads is rarely the one that lost the time. Rank 0 runs on time while seven
other ranks wait at a collective for the last arrival, and rank 0's trace alone
shows an idle gap that names no cause. An extra `.item()` per step on the loss,
for instance, stalls the host for every rank, and the other seven ranks simply
wait longer. This section reads all ranks' timelines together and asks how to
find which rank, which stream and which call site lost the time without reading
eight traces by hand.

### The Multi-Rank Trace <a id="prof-trace" name="prof-trace"></a>

A trace records, for each rank, five things that matter: a compute stream of
kernels, a communication stream of collective kernels, the copy engines, the
CUDA API and the host thread that launches work. `torch.profiler` collects them
with CUDA activities and `record_shapes=True`; collective events need the
profiler's communication recording as well as the CUDA activity. The result is a
Chrome trace file (JSON or gzipped JSON) that a viewer such as Perfetto draws as
one row per stream across time. `profile_memory` stays off at scale: the memory
events roughly double the trace size, and the test here asks about time.

Two conventions make a multi-rank trace readable. The first is clock alignment.
Each rank stamps its events with its own device and host clocks, and two ranks
disagree by milliseconds at least; the synchronization events of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) give the offsets, and
`d2l.trace_breakdown` shifts each rank's timestamps into the reference rank's
frame before drawing a chart or taking a maximum. Across nodes, even aligned
sub-millisecond Gantt charts may be too coarse, and the notebook says so. The
second is scale. Eight ranks for five steps after warm-up already produce traces
of hundreds of megabytes; the notebook downsamples to three steps, commits them
gzipped as `lm-par-traces`, and profiles only a few ranks and a few steps when
the question is about the kernel mix rather than about a straggler. The
profiler's own overhead is an injection in its own right, so every timing claim
is checked against an unprofiled step.

A trace event is a record with a name, a start time, a duration, the process
and thread that issued it, and an argument bag: kernels carry grid and block
shapes, collectives carry the group and the algorithm, copies carry the number
of bytes. The default compute stream, the NCCL stream and the copy engines
appear as separate threads of one process, so a collective shows as a band on
the NCCL row while compute kernels continue on their own row; an exposed
communication is then precise: no compute kernel overlaps the collective's
interval on that rank. A long gap between a kernel's launch on the host thread
and the kernel's start on the device is a host-side cause, not a device one.

The profiler's schedule is how a trace of a few steps is collected without profiling the whole run. `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=torch.profiler.schedule(wait=5, warmup=2, active=3, repeat=1), on_trace_ready=...)` waits five steps, warms two and records three; the wait avoids the first step's lazy initialization, the warmup lets the CUPTI buffers and the NCCL algorithms settle, and the active window is the only part exported. Each rank exports its own Chrome trace with `export_chrome_trace(path)`; a rank that exports a trace of a different window makes the multi-rank Gantt chart misleading, so the schedule parameters are identical on every rank and the step counter is the rank's own step index, checked against the rank logs of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs). `torch.profiler` takes the collective metadata from the distributed backend when `ProfilerActivity.CUDA` is on and `record_shapes=True` is set; the process-group name, the collective's in and out element counts and its group size come from the backend's record function and are what lets the breakdown attribute a collective band to an axis. For a whole-process profile with CPU stacks and OS scheduling, Nsight Systems (`nsys profile --trace=cuda,nvtx,osrt`) is the tool; it is named in the notebook and not run because it may be absent from the build hosts.

The size arithmetic decides how many ranks and steps to keep. A twelve-layer model on eight ranks issues on the order of 3,000 kernels and a few hundred host calls per step per rank, each trace event a few hundred bytes of JSON with shapes attached; eight ranks times five steps is a few tens of megabytes, and a 36-layer model's twenty thousand kernels per step times eight times five becomes hundreds of megabytes, while `profile_memory=True` roughly doubles it with an event per allocation and free. The committed `lm-par-traces` bundle is the downsampled three steps of the schedule's active window; a cell that needs the kernel mix takes a single rank, and a cell that needs the straggler takes all eight ranks for one step. The gzip is what makes the bundle shippable rather than the export.

The event anatomy links the host and device rows. A kernel event has a name (the mangled C++ kernel symbol), grid and block dimensions in its `args`, a `stream` id and a correlation id that matches it to the `cudaLaunchKernel` event on the host thread; a collective event on the NCCL stream carries the group and collective name, the element counts and the peer rank; an NVTX range (the `nvtx` category) wraps a named region the code annotated and is the cheapest way to put a phase boundary -- "forward block 3", "gradient clip", "optimizer step" -- on the timeline. Reading a trace by eye means following the correlation from a long host launch to the kernel that started microseconds or milliseconds later: the gap between the launch call and the kernel's start is the device's queue depth; a deep queue is healthy, and a launch whose kernel starts immediately after the call is a queue that has drained -- the signature of host-bound execution that the idle classes formalize.

The clock question is subtler inside one machine than across machines. The device clock of each GPU and the host clock of its process run on different oscillators and are related by CUPTI's timestamp calibration; a trace exported by one rank has its device events on the GPU's clock and its host events on the host's, and Perfetto aligns them by a calibration constant that can drift over a long profile. Across machines the synchronization events of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) give the host offsets, and the notebook applies those offsets to the host rows before comparing ranks; the GPU rows inherit the host alignment of their rank. The practical consequence is that a sub-millisecond comparison between two nodes' kernel starts is not more accurate than a few hundred microseconds even after alignment, which is why the multi-rank claims of the section are about categories and critical-path ranks, not about the exact start time of a kernel across nodes.

### The Breakdown and Its Idle Classes <a id="prof-breakdown" name="prof-breakdown"></a>

For each rank the step's wall time partitions into three parts: time in compute
kernels, time in communication kernels, and idle time. Idle time is not one
thing, and the classification is what makes a trace diagnose rather than
describe. The book separates three idle classes. **Host wait** is a gap with an
empty launch queue: the GPU has nothing queued because the host thread is busy
or blocked, and the trace contains a host-side synchronization (`.item()`, a
dynamic shape, a Python loop between kernels, or the launch overhead itself).
**Kernel wait** is a gap in which work exists but cannot run: a kernel is waiting
on another stream or on another rank, which is what a collective or an event
dependency shows. **Other** is the remainder, including the gaps at the start
and end of a step that are not attributable to either.

`d2l.trace_breakdown(traces)` returns a DataFrame with one row per rank and the
seconds in each category. It reimplements in about forty lines what Holistic
Trace Analysis does in production and is tested against HTA's output on a
committed trace, agreeing within 5% per category. The notebook's baseline reads
as a flat table: compute and exposed communication most of the step, idle
small, and no host waits away from the boundaries. A different signature in the
table is the first clue; the catalogue below maps signatures to causes.

The classifier walks a rank's events in time order and applies three rules in
a fixed priority: an interval of the compute stream with no kernel is idle; if
a host-side synchronize sits in it or the launch queue is empty it is host
wait; if a collective or event dependency is pending it is kernel wait; the
remainder is other. The priority matters where a host gap and a collective
wait coincide, and the notebook fixes it so that two implementations classify
the same trace alike. Kernels overlapping on different streams are attributed
once, to the stream that owns the interval; the table is per rank and per
step, never a sum over overlapping streams.

The partition can be written as an interval union. Let $K\_r$ be the set of time intervals during which rank $r$ has a compute kernel running and $G\_r$ the intervals of its communication kernels; the compute time is $|K\_r|$, the exposed communication is $|G\_r \setminus K\_r|$, and the wall time is $T\_r = |K\_r \cup G\_r| + |\text{idle}|$. The overlapping part $|G\_r \cap K\_r|$ belongs to compute in the count -- a collective running while a kernel runs is not exposed, even if it stretches the kernel -- and it is exactly the term that the "communication slowing compute" row of the catalogue flags. A rank whose step is 100 ms with 80 ms of compute union, 12 ms of exposed collective and 8 ms idle reads compute 80, exposed 12, idle 8. An unfused optimizer that adds 3,000 small kernels at the end keeps the compute stream busy and moves time from the idle "other" class into compute, which is why the optimizer row's signature is "many tiny kernels at the step's end" while the breakdown shows compute rising; the trace's kernel-count signature and the breakdown's category are read together.

The idle classes are defined by what the rank was waiting for, not by how long the gap is. Host wait requires evidence on the host row: the launch queue is empty at the start of the gap (the number of launched kernels not yet completed is zero), and a host-side synchronization -- `cudaStreamSynchronize`, `cudaDeviceSynchronize`, a blocking copy or the scalar extraction of `.item()` -- sits inside the gap on the host thread. Kernel wait requires evidence of pending work: a kernel or collective on another stream whose dependency event has not been signalled, or a collective on the NCCL stream that has been launched but not started because a peer has not arrived. "Other" is the residue, and its largest parts are the step-boundary gap between the last backward and the optimizer's first kernel, the profiler's own flush at the end of the active window and the context switch of the process itself. The three classes can coincide in one interval; the classifier's priority picks host wait over kernel wait over other, because the host wait is the cause that empties the queue, and the priority is documented in `d2l.trace_breakdown`'s docstring so that two implementations classify the same trace alike.

A worked baseline table for four of the eight ranks shows the format the notebook prints. The columns are the step time, the compute union, the exposed communication, the three idle classes.

| rank | step (ms) | compute (ms) | exposed comm (ms) | host wait (ms) | kernel wait (ms) | other (ms) |
|---|---|---|---|---|---|---|
| 0 | 100.2 | 80.1 | 12.0 | 0.8 | 5.1 | 2.2 |
| 1 | 99.8 | 79.7 | 12.1 | 0.7 | 5.2 | 2.1 |
| 2 | 100.5 | 80.4 | 12.0 | 0.8 | 5.0 | 2.3 |
| 3 | 101.0 | 80.0 | 12.2 | 0.9 | 5.6 | 2.3 |

The table's host wait of under a millisecond per rank is the cost of the profiler's own record calls, not a bug; the injected `.item()` adds tens of milliseconds to the host-wait column on every rank, and the diagnostic is the difference between the baseline and the injection, not the absolute number. Holistic Trace Analysis uses its own category names and slightly different boundaries; `d2l.trace_breakdown` agreeing within 5% per category on the committed trace is the calibration of the reimplementation, and the differences are reported per category rather than as a single sum.

### The Critical Path and Stragglers <a id="prof-stragglers" name="prof-stragglers"></a>

Collectives synchronize a group, so a rank's compute time between collectives is
what the others wait for. `d2l.critical_path(traces)` returns, for each rank, the
compute time between its collectives and, for each collective, the rank that
arrived last; the last-arrival rank names the straggler of that collective. The
asymmetry is worth separating into two effects. **Jitter** is per-step,
independent noise around a common mean: one rank is slow this step and another
the next, and a synchronous step must wait for the maximum, so jitter alone costs
the step the expected maximum over ranks. With independent per-rank times $t\_r$
of mean $\mu$ and standard deviation $\sigma$ over $n$ ranks, the expected
maximum is approximately

$$\mathbb{E}\left[\max\_r t\_r\right] \approx \mu + \sigma \sqrt{2 \ln n}.$$

At $n = 64$ ranks and $\sigma = 2\\%$ of the mean, jitter adds
$2\\% \cdot \sqrt{2 \ln 64} = 5.8\\%$ to the step; at $16{,}384$ ranks it adds
$8.8\\%$. **A persistent straggler** is different: one rank is systematically
slower by an excess $s$ every step, and every other rank pays $s$ on every step,
not an occasional maximum. MegaScale's production report and FALCON's diagnosis
are the large-scale references; the what-if paper removes a straggler from the
recorded trace and predicts the step-time gain, which is the same calculation
run backwards.

`d2l.StragglerDetector(window=50, k=5.0, consecutive=5)` is the robust
statistic. It standardises each rank's compute time against its own recent
window with a median and a median absolute deviation and flags a rank whose
z-score exceeds $k$ for `consecutive` steps. If those standardized scores were
independent standard-normal draws, the one-step false-positive probability
would be $1 - \Phi(k)$ and the probability of $c$ consecutive flags would be
$(1 - \Phi(k))^c$. In this detector the rolling estimates make adjacent scores
dependent, and the finite-window robust score is not exactly standard normal,
so these expressions are only idealized reference rates; calibrate the actual
rate with the detector on representative healthy traces. [Section 23.10](#sec_lm_long_runs) imports the detector and treats a
persistent straggler as a reliability problem; a temporary straggler is a
performance question.

The maximum formula is the extreme-value approximation for the expected
largest of $n$ independent Gaussians: $u$ solves $n(1 - \Phi(u)) = 1$, the maximum sits near
$\mu + \sigma u$, and $u \approx \sqrt{2 \ln n}$ for large $n$; at $n = 8$ and $\sigma = 1$% of the mean the formula gives
2.0%, and a 10,000-draw simulation is the check in the notebook.

The leading term $\sqrt{2 \ln n}$ overestimates the maximum at moderate $n$ because it drops the second-order correction; the Cramér refinement is $u + \gamma / u$ with Euler's constant $\gamma = 0.577$, and a simulation of 10,000 draws checks it. The table gives both for the sizes the chapter meets, with the tax at $\sigma = 2$ percent of the mean.

| $n$ | $\sqrt{2 \ln n}$ | exact $u$ | $u + \gamma/u$ | jitter tax at $\sigma = 2\\%$ |
|---|---|---|---|---|
| 8 | 2.04 | 1.150 | 1.65 | 3.3% |
| 64 | 2.88 | 2.154 | 2.42 | 4.8% |
| 1,024 | 3.72 | 3.097 | 3.28 | 6.6% |
| 16,384 | 4.40 | 3.842 | 3.99 | 8.0% |

The existing percentages in the paragraph above use the leading term; the refined column is the one the notebook's simulation is compared against, and the difference matters when a layout changes $n$ by a factor of four: the leading term's 2.88 to 4.40 is a 53 percent increase while the refined 2.42 to 3.99 is a 65 percent increase, and both are smaller than the step-to-step spread the trace shows because the trace's compute times are not exactly Gaussian.

The extreme-value formula assumes that the noise is independent across ranks and common across the synchronized segments. The second assumption is the one that a distributed schedule violates most often. If a step contains $K$ synchronized segments -- a tensor-parallel all-reduce after every layer makes $K$ of the order of the layer count -- and each rank's per-segment time has independent noise of standard deviation $\sigma / \sqrt{K}$ about a per-segment mean $\mu / K$, then each segment waits the expected maximum of its $n$ ranks and the step's jitter cost is $K \cdot (\sigma / \sqrt{K}) u = \sigma u \sqrt{K}$: the synchronization amplifies independent per-segment jitter by the square root of the number of synchronization points. At $K = 36$ and $\sigma = 2$ percent of the step, the tax grows from 4.8 percent of the step to 4.8 × 6 = 29 percent, which is why fine-grained collectives cost more than their bytes account for. If instead a rank is slow by a fraction $\delta$ for the whole step (not independent per segment), each segment's excess is $\delta \mu / K$, the segment waits its excess, and the total is $\delta \mu$ -- the unamplified tax. The two cases are distinguishable in the trace: independent per-segment jitter makes the slowest rank change from one collective to the next, while a systematic rank is the last arrival at every collective. The critical-path function reports both the last-arrival rank per collective and the per-rank compute time between collectives, and the notebook prints the change of last-arrival rank per collective as the classification statistic.

The critical path itself is a longest-path computation on the timeline graph. Each rank's stream is a chain of intervals in program order; a cross-stream dependency attaches a kernel to the event that releases it; and a collective adds a dependency from the arrival of its last rank to its start on every other rank. The length of the longest path to the end of the step is the step's critical path, and every interval on it has zero slack -- it cannot start earlier without delaying the step. `d2l.critical_path` computes the longest path and returns, per interval, its slack and its owning rank, which is what the "what-if" surgery of the next subsection uses: replacing a rank's excess compute with its median, or removing one exposed collective, recomputes the longest path and predicts the step-time gain before a single rerun. A segment with positive slack is not on the critical path and removing it changes nothing, however large its own duration looks on a single rank's timeline. The exercise asks for the slack of a deliberately overlapped collective, and the notebook's injection of rank 3's extra matrix product raises the longest path by the calibrated 10 percent because the product sits on the critical path of every collective that follows it.

A persistent straggler's cost is the number of synchronizations it delays times its excess per synchronization if the excess is a fixed slack (a slower link adds $s$ to each collective), and the fraction of the synchronized work if the excess is proportional to its compute. A rank whose NIC delivers a collective $1$ ms late at each of 144 collectives per step (36 layers of four all-reduces) adds $144$ ms to the step even though a single 1 ms delay looks small on one collective's row; the trace shows the same rank as the last arrival at every collective, and the detector's persistent flag is the right signal. The distinction between the two kinds of excess is the first question to ask of a straggler: a constant slack per collective points at the link, the rank's binding or a slow tensor path; a proportional excess points at the rank's kernels, its clock or its memory. The server's NVML samples of clock and power, which the notebook records alongside the trace, separate the throttled rank from the slow-link rank: the throttled rank's kernels are slower, the slow-link rank's kernels are normal and its collective's tail is longer.

### The Catalogue of Distributed Performance Bugs <a id="prof-bugs" name="prof-bugs"></a>

The catalogue maps each bug a distributed run meets to its signature on the
trace and the component it implicates. It is meant to be read before a trace is
opened, not after.

| bug | trace signature | where it lives |
|---|---|---|
| host synchronization | gap on the compute stream with a host-side synchronize | `.item()`, `.tolist()`, `nonzero`, dynamic shapes |
| launch-bound small kernels | busy host thread, idle GPU, many tiny kernels | the loop itself, not the GPU |
| data-loading stall | gap before the step with loader-worker events | the loader, CPU tokenization, zero workers |
| unfused optimizer | thousands of tiny kernels at the step's end | optimizer step |
| exposed communication | collective kernel with no concurrent compute | wrapping or prefetch |
| uneven work | one rank's compute longer than the rest | pipeline stage, skewed expert, contiguous context shard |
| communication slowing compute | compute kernels stretched while collectives run | channels occupying SMs |
| allocator thrash | `cudaMalloc` and `cudaFree` during steps | allocator, dynamic sizes |
| thermal or power throttling | falling clocks in the NVML samples | power limit or cooling |
| profiling overhead | the profiled step slower than the unprofiled one | the profiler |
| mismatched collective order | a collective waits forever at a sequence number another rank never reaches | rank that skipped or reordered a collective ([Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs)) |
| message-size cliff | collective time jumps at one size | algorithm or channel count of the library |
| host memory paging | host wait grows over the step, pinned allocations fail | pinned buffers, host offload |

Two pairs of rows look alike and are told apart by which stream is busy.
Exposed communication and communication that slows compute both show the
collective; in the first the compute stream is empty during it, in the second
compute kernels are present but stretched because the collective's channels
share the SMs. Uneven work and a straggler agree that one rank is slow; the
difference is whether the same rank is slow every step (persistent) or another
each step (jitter), which `d2l.StragglerDetector` measures across a window.

Six further entries complete the catalogue for the failures that appear on a real cluster.

| bug | trace signature | where it lives |
|---|---|---|
| NCCL algorithm switch | collective time jumps at one message size, bandwidth formula changes slope | library's algorithm choice, channel count |
| collective serialized on one stream | exposed time grows with layers; collectives queue behind each other on NCCL stream | one NCCL stream for several groups |
| CPU oversubscription | host waits at step start, loader events on the same cores as the main threads | thread and affinity settings |
| NUMA mismatch | host waits and slow copies on one node only | process pinned to the far socket |
| tensor-core padding | kernels at sequence or width not a multiple of the tile run slower at the same FLOPs | shape divisibility |
| recompile storm | host waits at the step start in a loop with graph breaks or guard re-evaluation | compiler or dynamic shapes |
| graph-capture failure | extra host launches and host syncs where a single graph launch was expected | an unsupported op or a scalar read |
| checkpoint write stall | gap at the save step on every rank, disk time on the host | synchronous save or shared file system |
| ECC or clock throttle | SM clock falls in the NVML samples; kernels slow everywhere on that GPU | hardware or power cap |
| cross-node link error | one collective is slow only across the boundary, retransmits in the NIC counters | network card or switch port |

The rows are read together with the counters: clock and power from NVML, retransmits and link errors from the network interface's counters, page faults from the host, and allocator events from the trace. A slow step whose compute kernels are normal and whose one collective is slower across the boundary is a network row; a slow step whose kernels are stretched while a collective runs is the shared-SM row; a step whose first kernels start milliseconds after their launch is a host row. The catalogue's purpose is to send the reader to the right row before the trace is opened, and the notebook's injection tests calibrate each row's signature on the same baseline trace.

Message-size cliffs deserve a paragraph because they look like stragglers. NCCL chooses an algorithm (ring, tree, or a network-assisted variant) and a number of channels by message size; at the size where the choice changes, a collective's time can jump by tens of percent, and a sweep of token counts shows a step function rather than the smooth alpha-beta curve. The trace signature is a single collective whose time rises discontinuously as the message grows while the alpha-beta fit predicts a smooth increase, and the fix is either to keep the message off the cliff or to pin the algorithm through the library's environment variables for the run. The alpha-beta fit of [Chapter 22](06_hardware.md#chap_lm_hardware) is measured on the message sizes the model actually sends for this reason; a fit from a different message size can hide a cliff under an average bandwidth and make the cost model wrong at exactly the batch the layout sits on.

### Host Overhead, Graphs and the Launch Queue <a id="prof-host" name="prof-host"></a>

The host row explains a class of slow steps that no device counter sees. Each Python-level operation in a training step -- a module call, an autograd node, a tensor shape query, an optimizer's per-parameter update -- costs a few microseconds on the host, and each kernel launch adds its own several microseconds; a model with 36 layers and 8 ranks issues thousands of launches per rank per step, and when the CPU cannot keep the queue deeper than the GPU's consumption the GPU waits on the host between kernels. The trace's diagnostic is the gap between the `cudaLaunchKernel` event's timestamp and the kernel's start on the device: a healthy step launches far ahead of the device and the gap is the queue's depth; a host-bound step has gaps whose kernel starts immediately after the launch, and the compute stream's idle intervals fall in the host-wait class of the breakdown. The two levers the optimization chapters built are the only ones that move it: fewer launches per unit work (fusion, `torch.compile`, a fused or foreach optimizer) and fewer host interventions per step (`pin_memory`, non-blocking transfers, loader workers, no `.item()` or `.tolist()` on the critical path).

CUDA graphs compress the launches themselves. A graph captures a sequence of kernels and their dependencies once, and replay submits the whole sequence as one launch; the host cost per step falls to one graph launch and the device sees the same kernels with less inter-kernel gap. Capture fails on anything the host must read: `.item()`, a data-dependent shape, a synchronize, or a collective that has not been made capture-safe; the notebook's graph exercise shows the `.item()` failing capture and the graph replaying with the scalar undefined instead. The trace signature of a working graph is a single `cudaGraphLaunch` event on the host row with its child kernels on the device row and no host gaps between them; the signature of a broken capture is the extra host launches and syncs of the eager path reappearing beside the graph. The cost model's host-launch term is the small-kernel overhead that graph replay removes; a step that is already device-bound gains little from a graph, and a step that is host-bound gains the gap.

NVTX ranges are the cheap annotation that makes the host row legible. Wrapping each phase -- the forward pass per block, the loss, the backward, the optimizer step, the data loader's wait -- in a named range puts the phase on the timeline above the kernels and lets the breakdown's categories be summed per phase rather than per step. A phase's compute time is the measure of its kernels' union, its exposed communication is its collective bands minus compute, and its host wait is the gaps in its range. The notebook annotates the injection steps with the same six range names so that the injected bug's cost can be read on the phase it was injected into and not only on the step total; that per-phase attribution is what the "change one thing" rule of the next subsection asks for.

### From Signature to Fix <a id="prof-recipe" name="prof-recipe"></a>

A trace is read in six steps. First, pick the step to read and check that it
is not the profiled step's own overhead: compare the unprofiled step time with
the trace's. Second, build the breakdown per rank and find the rank with the
largest idle time, not the rank with the most kernels; the critical path
starts where the idle sits. Third, align the ranks' clocks and mark, for each
collective, which rank arrived last; a rank that is last every step is the
straggler, a rank that is last once is jitter. Fourth, read the idle class on
that rank: host wait sends the search to `.item()`, dynamic shapes, the data loader
and Python between the launches; kernel wait sends it to the collective or
event that the interval is waiting on. Fifth, check the communication: compare
the exposed time with the alpha-beta bound of the hardware chapter, and check
whether the collective's channels overlap compute kernels or stretch them.
Sixth, change one thing, rerun the same step, and require the breakdown to
move in the predicted category by the predicted amount; a fix that lowers the
step time without moving the category it was aimed at has found something
else.

The order matters because the first cause found is rarely the largest. A host
synchronization inside the step delays every rank, so its pause appears on
rank 0's trace as opaque gaps that look like kernel waits; removing it
first exposes the real communication cost beneath it. The notebook's
injections are ordered for this reason: the host bug first, then the loader,
then the straggler, then the wrapping, each removal showing the next.

A worked walk through the four injections shows the order in numbers. The baseline step is 100 ms per rank: compute union 80 ms, exposed communication 12 ms from the one-group FSDP wrap's forward and backward gathers, idle 8 ms. Injection 1, the per-step `.item()` on the loss: every rank's host thread blocks after the loss kernel to copy the scalar; the device queue drains while the host waits, the next iteration's compute starts late, and the host-wait column rises from 0.8 ms to 14 ms with the kernel-wait column rising beside it, because the ranks waiting on their own previous collective see the launched-but-not-started collective classified as kernel wait first. The fix moves the scalar read to a logged accumulator synchronized once at the checkpoint; the breakdown returns to baseline and the next injection becomes visible. Injection 2, a loader with zero workers: the gap before the step grows with the tokenization time, the host row shows the loader's CPU work inside the step's first range, and the idle class is host wait; the fix adds workers and a prefetched pinned buffer, and the step's first kernel resumes at the previous iteration's end. Injection 3, rank 3's dummy matrix product at 10 percent of a step: rank 3's compute union rises by 10 ms, every collective after it makes the other seven ranks' kernel wait rise by the same amount, the critical path's last-arrival rank is 3 at every collective, and the detector flags rank 3 for five consecutive steps. The per-rank breakdown distinguishes a persistent straggler from jitter by the persistence of the last-arrival rank. Injection 4, the whole-model FSDP wrap: the exposed communication grows from 12 ms to the exposed excess the [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) threshold predicts for the giant gather, the host waits stay at baseline, the compute union stays flat while the step time grows, so the class is exposed communication; the fix is the per-block wrap with prefetch.

The order in which the injections are removed is the order in which a real diagnosis proceeds: host bugs first because they mask everything downstream; loader stalls next because they sit before the first kernel; stragglers third because they inflate every collective's wait; wrapping last because its fix changes the communication pattern the earlier breakdowns were measuring. Each fix is verified by re-reading the same phase's category and requiring the predicted movement; a fix that removes one bug and leaves the next visible is the protocol's success, not a failure to remove everything at once.

### The NCCL and Network View <a id="prof-nccl" name="prof-nccl"></a>

The trace shows the collective's duration on the NCCL stream; the network view explains it. NCCL's collective kernels appear under names that encode the operation and the algorithm (`ncclDevKernel_AllReduce_Sum_f32_RING_LL` and its tree or network-assisted variants), so a trace grouped by kernel name reveals which algorithm the library chose for each message size. The bandwidth to compare against is the bus bandwidth, not the algorithm bandwidth: for an all-reduce of $M$ bytes over $n$ ranks, the algorithm bandwidth that `nccl-tests` reports as `algbw` is $M / t$, while the bus bandwidth is

$$\text{busbw} = \frac{2(n - 1)}{n}\frac{M}{t},$$

because every rank sends and receives $(n - 1)/n$ of the message through the ring. Comparing `algbw` with the link rate understates the achieved bandwidth by the factor $2(n - 1)/n$ and makes a ring look twice as slow as it is; comparing `busbw` with the per-rank $\beta$ of [Chapter 22](06_hardware.md#chap_lm_hardware) is the right check. The trace's `comm_events` counts bytes the same way, the $(n - 1)/n$ fraction per rank per collective of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) and [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp), and the notebook compares the measured collective time with $\alpha + \text{bytes}/\beta$ from the committed fit; a measured time above the bound by more than the fit's spread sends the reader to the header and the counters rather than to the model.

The header is the transport view of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs): `NCCL_DEBUG=INFO` prints per-channel paths, and the trace's NCCL kernel names carry the algorithm; the two together answer whether a slow collective is using the link the design assumed. The environment variables that change the choice are `NCCL_ALGO` (ring, tree, collnet, nvls), `NCCL_PROTO` (simple, ll, ll128) and the channel count, and the cliff of the previous section is the boundary where the library switches between them; pinning them for the run makes the cliff disappear from the sweep and lets the alpha-beta fit describe the chosen path. On the network side the interface counters tell whether the slow collective is a hardware or configuration problem: dropped and retransmitted packets, link speed and duplex mismatches, and error counters that grow during the run point at the cable or port; the per-rank `NCCL_DEBUG=INFO` header prints the NIC that was selected for each communicator, and a rank whose header names a different NIC from its peers is a misconfigured host, not a slow algorithm. The flight recorder of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) answers the hang questions, and the header, counters and trace answer the slow-collective questions; the notebook's diagnostic cells collect all three in one bundle so that a sparkline of collective time can be read against the transport row and the counters that produced it.

### Between Traces and Rank Logs: Measuring Long Runs <a id="prof-longruns" name="prof-longruns"></a>

A trace of three steps cannot see the failures that live on a longer timescale: a checkpoint save every thousand steps, a periodic evaluation, Python's garbage collector, an allocator that grows after a new shape appears, or a persistent straggler that is only a two percent excess. The rank logs of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) cost almost nothing per step and cover the whole run, so the long-run protocol is two-level. The rank log records each step's time, the time in each phase, the peak memory and the last-arrival rank of the largest collective; the notebook reduces the run's steps to a histogram and to the median, p95 and p99 of step time, and ranks the ranks by their median step time. A step-time distribution with a long right tail whose slow steps are periodic points at the checkpoint or evaluation; a tail whose slow steps appear on one rank points at a straggler; a median that drifts upward over hours points at memory growth, throttling or an increasing number of retransmissions. The three-step trace is then taken *at* a slow step selected from the log, not at a random step, and the trace's injection tests are calibrated against a log interval that includes the same phase.

The low-overhead sampling alternative is CUPTI's activity sampling or Nsight Systems' periodic sampling with `--sample=cpu`, which records host stacks at a fixed rate rather than every kernel event; its signature is statistical (a stack appears in a fraction of samples) and its overhead is small enough for a hundred steps. The full `torch.profiler` trace is the tool for the question "which kernel and which call site", the sampled profile or rank log for "how often and since when", and the two are combined by taking the trace inside the log interval where the anomaly was identified. The notebook prints the run's step-time histogram beside the trace's breakdown so that the reader sees the anomaly's frequency as well as its anatomy; a one-off slow step that never repeats is a different diagnosis from a periodic one even when the two traces look alike.

### A Worked Before-and-After <a id="prof-beforeafter" name="prof-beforeafter"></a>

One sequence of fixes on the twelve-layer model shows the accounting. The starting recipe is deliberately unoptimized: a per-step `.item()` on the loss, zero-worker data loading, a dummy matrix product on rank 3, and the whole model in one FSDP group. Its step-time breakdown is 126 ms per rank, made of 78 ms of compute union, 20 ms of exposed communication, and 28 ms of idle (12 ms host wait, 14 ms kernel wait, 2 ms other). Each fix moves the category it targets and leaves the others.

| stage | step (ms) | compute (ms) | exposed comm (ms) | host wait (ms) | kernel wait (ms) | other (ms) |
|---|---|---|---|---|---|---|
| starting recipe | 126 | 78 | 20 | 12 | 14 | 2 |
| `.item()` moved off the step | 116 | 78 | 20 | 2 | 14 | 2 |
| loader workers and pinned prefetch | 112 | 78 | 20 | 0.8 | 11.2 | 2 |
| rank 3's dummy product removed | 102 | 78 | 20 | 0.8 | 1.2 | 2 |
| per-block wrap with prefetch | 82 | 78 | 0 | 0.8 | 0.2 | 3 |

The first fix removes 10 ms of host wait -- the scalar read's synchronization and the queue drain it causes -- and the remaining 2 ms of host wait is the profiler's own record calls. The second removes 4 ms: the data loader's stall had been classified as host wait on the ranks whose loader finished late, and after the workers and the pinned prefetch the first kernel starts before the previous iteration ends. The third removes the 10 ms that rank 3's product added to every other rank's kernel wait; the 1.2 ms left is the jitter of the rest of the step. The fourth removes the 20 ms of exposed communication by moving from the whole-model wrap to per-block wrapping with prefetch, at which point the exposed gather falls below the threshold of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) and disappears into the compute; the other column's rise to 3 ms is the step-boundary gap and the profiler's flush, visible now that nothing else hides it. The final step of 82 ms is the 78 ms of compute plus the 4 ms of unavoidable overhead, and it is the floor the recipe's compute allows: another fix must reduce the compute union itself.

### Reading Events with Code <a id="prof-code" name="prof-code"></a>

The breakdown's arithmetic is short enough to write in the notebook, and writing it makes the definitions concrete. The exported trace is a JSON object with a `traceEvents` list; kernel events have a category and a timestamp and duration in microseconds, and the process and thread identifiers of the rank and stream that issued them. The exposed communication of one rank is the length of the union of its communication intervals minus the length of the union of its compute intervals once the two are taken together:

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

The function's two union lengths are the same interval arithmetic as the formula: the union of compute and communication minus the union of compute is the part of communication with no compute over it, in seconds after the microsecond conversion. The `pid` field is the exported process identifier of the rank, which the notebook maps from the trace's process-name metadata rather than assuming it equals the global rank; the `nccl` prefix is the kernel name convention of the installed profiler, and a release that renames its collective kernels changes the filter, which is why the notebook's committed traces carry the mapping. The host-wait classifier is the same code over host events with a different filter: a host-side synchronize whose timestamp falls inside a compute-stream gap whose queue depth is zero. Reading a trace with these two functions reproduces the notebook's table to the microsecond, and the table's numbers can be checked against the trace by hand.

The same structure explains why the classifier's priority rules are stated as a fixed order rather than as a scoring function: the sets of intervals are not disjoint, and an interval that is both a host wait and a kernel wait would be counted twice by a parallel classifier; the ordered rules assign each moment to one category, and the union arithmetic gives a partition whose sum equals the step time within the trace's rounding.

### Measurement Hygiene and Common Misreadings <a id="prof-hygiene" name="prof-hygiene"></a>

Six misreadings account for most wrong diagnoses. The first is reading rank 0's trace: the rank whose timeline looks complete is rarely the one that lost the time, and a gap on rank 0 caused by waiting at a collective names no cause until the collective's last-arrival rank is computed. The second is trusting the profiled step as the baseline: the profiler's overhead moves the host-wait row and sometimes the compute kernel times themselves, so every claimed cost is a difference against an unprofiled step, and every category's share is computed on the difference. The third is reading raw timestamps across ranks before alignment: the clock offsets of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) make a rank look early or late by tens of milliseconds, and a "straggler" found without alignment is usually a clock. The fourth is summing overlapping streams: a kernel on a side stream and a collective on the NCCL stream running at the same time do not add their durations to the step's busy time; the union, not the sum, is the busy time, and a table that adds durations overcounts by the overlap. The fifth is confusing a stalled kernel with its stalled dependency: a long host wait with a deep launch queue is not host-bound, and a kernel wait whose predecessor is a slow peer is not a device problem. The sixth is comparing category names across tools: Holistic Trace Analysis, Nsight Systems and the book's classifier use different boundaries for idle and communication, so a number is compared only with the same classifier's baseline, which is why the notebook's implementation is validated once against HTA and then used consistently.

The hygiene rules follow from those misreadings. Profile all ranks for the straggler questions and one rank for the kernel-mix questions. Align clocks before comparing any two ranks' timestamps. Compare categories as differences from the same run's baseline, not as absolute shares. Read the per-phase NVTX range where the code has one, and add the range before running the profiling step rather than guessing the phase from kernel names. Check the profiled step's total against the unprofiled median; if the profiler more than doubles it, the category shares describe the profiler as much as the program. Keep the trace and the rank logs of the same step so that a category can be cross-checked against the log's step-time histogram. And record the trace's configuration -- which ranks, which steps, which activities, which schedule parameters -- in the bundle's metadata, because a trace without its conditions cannot be compared with the next one.

The misreadings have a cost model of their own: the clock and profiler effects are the largest, a few percent of the step, which is exactly the size of the differences the section's claims test, and that is why the claims are stated on category sums and directional changes rather than on single-rank differences. The notebook's claims table lists each claim's measured quantity, its baseline and its tolerance, so a reader can check that the quantity is not one of the misreadings' victims; the exercise asks the reader to reproduce a misclassified trace by removing the clock alignment and watch the straggler detector fire on the wrong rank.

### What the Notebook Measures <a id="prof-notebook" name="prof-notebook"></a>

The notebook asks whether the trace breakdown can find four injected
performance bugs in an eight-GPU FSDP step, attribute to each the time it costs,
and whether removing them recovers the baseline within noise. It uses the FSDP recipe of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)
on the twelve-layer Qwen3-8B-width shape of [Section 23.9](#sec_lm_checkpoints), with synthetic
tokens, and profiles five steps on all eight ranks after warm-up; the downsampled
three-step traces are committed as `lm-par-traces`. The baseline cell prints the
breakdown per rank, compute and exposed communication with idle by class, the
per-rank compute times between collectives, and the detector's output, which
should flag no rank.

Four injections follow, one at a time: a per-step `.item()` on the loss for a
host synchronization; a loader with zero workers and CPU tokenization for a data
stall; a dummy matrix product on rank 3 calibrated to 10% of a step for a
straggler; and the whole model in one FSDP group for exposed communication. Each
prints its breakdown, the category that the bug should land in, and the
detector's flags. The removal cell shows the baseline recovered within three
median absolute deviations of the step time, and a table compares the predicted
and measured time lost per bug. The reduced T1 configuration injects the two
single-GPU bugs, the host synchronization and the data stall, into the reference
model's step on one GPU with the same breakdown, and reads the two multi-rank
bugs from the committed eight-rank traces; Nsight Systems is named as the
whole-process profiler and not run, since it may be absent from the host.

The claims that survive the noise are three: each bug's lost time lands in its
predicted category within 20%; the detector flags rank 3 and no other rank; and
the one-group wrap raises the exposed fraction by the amount the threshold of
[Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) predicts. A fifth injection, an unfused optimizer, is an exercise.

Two protocol points keep the category comparisons honest. The breakdown's baseline is the same window's un-injected step on the same ranks, not a separately profiled run; the profiler's overhead (the 0.8 ms host-wait row per rank) cancels in the difference, and the claims are stated on the differences. The straggler's calibration is measured by doubling the dummy kernel's size once and fitting the slope of the critical-path time to the extra compute, so the 10 percent injection's measured cost has its own measurement and is not read from the wall clock alone; the detector's flags are checked against the recorded step of the injection with the window cleared of pre-injection and post-injection steps. The reduced T1 configuration reads the same committed traces for the multi-rank bugs and keeps the two single-GPU injections live; the claims table marks which rows came from a live run and which from the committed trace.

<!-- Figure slot: fig_lm_par_multirank_trace: eight ranks, compute and communication streams, a collective waiting for the last rank. -->
<!-- Figure slot: fig_lm_par_bug_signatures: the four signatures side by side on one rank's timeline. -->
<!-- Figure slot: fig_lm_par_breakdown: time per category per injected bug, predicted and measured. -->

### Summary <a id="summary-8" name="summary-8"></a>

- A distributed step is read from all ranks' traces together: per rank a compute
  stream, a communication stream, copy engines, the CUDA API and the host
  thread, aligned by the synchronization events of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) and profiled on a few
  ranks for a few steps.
- The breakdown splits each rank's step into compute, exposed communication and
  idle, and the idle into host wait (empty launch queue with a host-side
  synchronize), kernel wait (work waiting on another stream or rank) and other;
  `d2l.trace_breakdown` matches Holistic Trace Analysis within 5% per category.
- Ranks wait at collectives for the last arrival, so `d2l.critical_path` names
  the straggler from per-rank compute times between collectives.
- Jitter costs a synchronous step the expected maximum, about
  $\mu + \sigma\sqrt{2\ln n}$: 5.8% at 64 ranks and 2% noise, 8.8% at 16,384
  ranks. A persistent straggler costs every rank its excess every step.
- `d2l.StragglerDetector` flags a rank on a robust z-score over a window. The
  normal-tail rate $1 - \Phi(k)$ per step, and its $c$-th power for consecutive
  flags, are idealized independent-normal references; rolling robust scores
  need empirical false-positive calibration.
- The catalogue maps each bug (host synchronization, launch-bound kernels, data
  stall, unfused optimizer, exposed communication, uneven work, communication on
  SMs, allocator thrash, throttling, profiling overhead) to its signature.
- The notebook injects four bugs into an eight-GPU FSDP step, attributes each
  lost time to its predicted category within 20%, flags the straggler rank
  alone, and recovers the baseline within $3\times\mathrm{MAD}$.
- The profiler schedule waits, warms and records a few active steps; a kernel event's correlation id links it to the host launch, NVTX ranges name phases, and device and host clocks inside one rank are aligned by CUPTI with a sub-millisecond caveat across nodes.
- The step partitions as $|K\_r|$ compute, $|G\_r \setminus K\_r|$ exposed communication and idle, with the overlap $|G\_r \cap K\_r|$ counted as compute; host wait needs an empty queue plus a host synchronize, kernel wait needs pending work, and other is the residue.
- The Cramér-refined expected maximum $u + \gamma/u$ (1.65 at $n = 8$, 3.99 at 16,384) replaces the leading $\sqrt{2 \ln n}$; $K$ synchronized segments amplify independent per-segment jitter by $\sqrt{K}$, while a per-collective fixed slack $s$ costs $K s$ per step and a proportional slowdown costs its fraction once.
- The critical path is the longest path on the timeline graph and its zero-slack intervals are the only ones whose removal helps; the host row (launch queue depth, CUDA graphs, NVTX) and message-size cliffs complete the catalogue's signatures.
- The common misreadings are rank-0 traces, the profiled step as baseline, unaligned clocks, summed overlapping streams, a stalled kernel confused with its dependency, and category names compared across tools; the hygiene rules compare differences from the same run's baseline after alignment.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. **(derive) The jitter tax.** Derive the expected maximum approximation and
   evaluate the added fraction for $n = 8$, $1{,}024$ and $16{,}384$ ranks at
   $\sigma = 1\\%$ of the mean.
1. **(derive) Detector false positives.** Derive the false-positive rate per
   hour for one rank at one step per second with $k = 4$ and $c = 3$, and state
   what window length makes the flag worth reading.
1. **(measure) Profiling overhead.** Measure profiled against unprofiled step
   time for the one-GPU and eight-GPU runs, and report what fraction of the
   injected bug's cost is hidden by the profiler.
1. **(measure) Allocator events.** Measure `cudaMalloc` and `cudaFree` during
   steps with and without `expandable_segments`, and attribute the change to
   the allocator rather than to the kernels.
1. **(check) A host synchronization inside a graph.** Show that a `.item()`
   cannot be captured in a CUDA graph, and say what the graph executes instead
   of the scalar.
1. **(measure) A fifth injection.** Inject an unfused optimizer into the
   eight-GPU step and predict its trace signature from the catalogue before
   reading the trace.
1. **(open) An idle-time classifier.** Write an idle-time classifier for a
   Chrome trace of your own and compare its categories with Holistic Trace
   Analysis on the same step.
1. **(derive) Jitter amplification.** A step of $K = 36$ synchronized segments has independent per-segment rank noise of standard deviation $\sigma / \sqrt{K}$ and $\sigma = 1$ percent of the step. Compute the jitter tax for $n = 8$ and $n = 1{,}024$ ranks with the refined constant, and compare with the unamplified tax.
1. **(derive) Two straggler shapes.** A rank's network adapter delivers each of a step's 144 collectives 0.5 ms late; another rank's kernels are 8 percent slower on the whole step. Compute both step-time costs on a 100 ms baseline, and state the trace signature that separates them.
1. **(measure) Slack on a non-critical path.** Add a 5 ms dummy kernel to a rank's stream between two collectives that are already overlapped, and show with `d2l.critical_path` that its slack is positive and the step time does not move. Then move the same kernel onto the critical path and measure the increase.
1. **(measure) The message-size cliff.** Sweep one all-reduce from 1 MB to 1 GB in factors of two on the node, plot time and the implied bandwidth, and locate the size at which the algorithm's slope changes. Compare with the alpha-beta fit used by the recipe.
1. **(check) A graph with a scalar read.** Capture a step containing `.item()` into a CUDA graph and record the failure; replace the read with a device-side scalar and show the single `cudaGraphLaunch` and the disappearance of the host gaps.
1. **(open) Per-phase attribution.** Annotate the notebook's step with NVTX ranges for forward, loss, backward, clip and optimizer and report the breakdown per phase for the baseline and the four injections. Which injection moves more than one phase's category, and why?
1. **(check) Misreading by misalignment.** Take the committed eight-rank trace, remove the clock alignment, and run the straggler detector. Which rank does it flag, and how does the flag move when the alignment is restored?

## Checkpoints at Scale <a id="sec_lm_checkpoints" name="sec_lm_checkpoints"></a>

A checkpoint is a sharded copy of the training state, small enough in bytes to
move and large enough that writing it can stall a step. The reader saved a
state dict in [Section 5.6](10_chapter_builders-guide.md#sec_read_write)
and learned there the atomic rename and the resume-parity check of
[Fault Tolerance in Long Runs](37_chapter_appendix-tools-for-deep-learning.md#subsec_training_long_run).
For Qwen3-8B the saved state is about $98$ GB, twelve bytes per parameter for
the fp32 master weights and Adam's two moments. Written synchronously to a
shared file system at 2 GB/s it stalls training for about 50 seconds; at one
save every half hour that is three percent of the run before a single failure
has happened. Long runs meet failures every few hours, so the questions are how
often to save, how to make a save cost almost nothing, and how to load the
result onto four GPUs when it was written by eight.

### What a Checkpoint Holds <a id="ckpt-contents" name="ckpt-contents"></a>

A checkpoint holds the fp32 master parameters and the two Adam moments, twelve
bytes per parameter against the sixteen bytes per parameter of a training step
that also holds the fp32 gradients ([Memory of a Training Step](19_chapter_computational-performance.md#subsec_mp-anatomy)).
It holds no gradients and no activations. It also holds the things that make a
resumed run the same run: the optimizer and scheduler state, the random number
generator states, an exponential moving average if one is kept, the loss scaler,
and the position of the data stream. The last is one global integer rather than
one per rank; 21.1's `d2l.PackedStream.state_dict()` supplies it, and with it a
resumed job at any world size replays the same sequence of samples.

A sharded save lets every rank write its own shard instead of gathering the
whole model on one rank. The write produces a metadata file that records each
chunk's offset, shape and dtype, and it commits with an atomic marker: the
shards are written under a temporary name, the manifest is written last, and a
rename makes the whole directory visible as one step. Replicas of the same shard
are written once, not once per replica. The directory is validated before any
rank loads it, checking that the commit marker exists, that every shard has the
expected size and that the manifest's checksums agree; a truncated shard or a
missing marker is rejected rather than loaded as the latest checkpoint.

The fields are worth listing with their sizes, per parameter except for the
scalars:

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

The 12 bytes per parameter of the first three rows are the $98$ GB of the
opening example, and gradients and activations are recomputed, not stored. The
manifest is the other half: `torch.distributed.checkpoint` writes a metadata file whose entries give each
parameter's chunks, offsets, shapes and data types, and the loader reads it to
find which chunks cover its slice.

Two storage choices sit behind the manifest. A consolidated format writes one
file per rank with a fixed header, easy to stream and to ship; a sharded
directory writes one file per chunk with names the manifest maps, easy to
write in parallel and to read partially. Tied weights are stored once, since
the head and the embedding are the same tensor, and the manifest records the
alias; a loader that writes both aliases into the state dict and then loads
them into one tied parameter sees the same values twice, harmless, while a
saver that writes the tensor twice doubles its share of the bytes. The state
is redundant across data-parallel replicas, which is why replicas of the same
shard are written by one rank: a checkpoint records the model, not the replica
count.

The 12 bytes per parameter is the minimum and not the whole of a production checkpoint. Its variants follow directly from the field table: keeping the bf16 compute weights adds 2 bytes per parameter and saves the cast at load, 14 bytes or 114.7 GB for Qwen3-8B; keeping an fp32 exponential moving average of the weights adds 4 bytes per parameter, 16 bytes or 131.1 GB; a mixture of experts adds no per-parameter overhead beyond its experts' parameters, which are stored like any other, but its router and its per-expert shards follow the same manifest rules. Gradients are never stored -- they would add another 4 bytes per parameter and are recomputed by the first backward pass after the resume, a wasted save if stored. The metadata that makes a resume the same run is small and can be forgotten: the optimizer's hyperparameters and step count, the scheduler's state, the gradient scaler, the RNG states of the Python, CPU and CUDA generators per rank (a few kilobytes per rank), the global data cursor, the model's architecture configuration and a hash of the tokenizer's vocabulary, and a schema version for the manifest itself. A checkpoint that lacks the architecture hash can be loaded into a model of a different width and fail at the first tensor's shape; one that lacks the RNG state reproduces the loss only in expectation; one that lacks the data cursor replays or skips samples. The fields are cheap and the loader should refuse a checkpoint whose schema, configuration or tokenizer hash does not match the job's.

The manifest's entries are the contract between writer and reader. A sharded checkpoint's metadata file names each tensor by its fully qualified parameter name and records, for every chunk, the file that holds it, the offset, the shape and the data type:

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

The example's `schema` is what lets a future loader read an old checkpoint without guessing; the `commit` is the checksum of the manifest body, recorded in the marker file. `torch.distributed.checkpoint`'s metadata file carries the same information in its own serialization -- the parameter name, its chunks' placements and the storage file -- and the book's `d2l.validate_checkpoint` reads both forms through one interface. The metadata's size is negligible against the tensors; its correctness is not, and the validation checks of the resharding subsection are checks of this file as much as of the shards.

The atomic commit is a sequence, not a rename. Each rank writes its shard files under a temporary name in the checkpoint's directory, calls `fsync` on each file to push the bytes out of the page cache, and reports completion; the coordinator writes the manifest under a temporary name, `fsync`s it and the directory, renames the manifest to its final name, and `fsync`s the directory again. A reader looks for the manifest's final name and reads nothing if it is absent; a crash before the rename leaves a directory of temporary files that the next save's cleanup removes, and a crash after the rename leaves a complete checkpoint. A shared file system's rename is atomic within a directory by POSIX semantics, and an object store's equivalent is a put-if-absent of the marker after all parts are uploaded; a file system that does not give either -- an object store configured for eventual listing, or a rename across two exports -- needs the marker file written last with its own checksum, and the loader reads the marker first. The cost of `fsync` on a shared file system is per-file metadata traffic, which is why a sharded save with many small chunk files can spend more time in metadata than in bandwidth; a consolidated single file per rank has one `fsync` per rank and is the cheaper pattern when many ranks write concurrently.

Validation has an order that makes it cheap and fail-closed. First the manifest and commit marker: presence, schema version, configuration and tokenizer hashes, and the manifest's own checksum -- all in the first few kilobytes of I/O. Then the shard files' sizes and names against the manifest, a metadata-only operation on most file systems. Last the content checksums of the shards, which requires reading the data and costs as much as the save's write time; the notebook runs the full checksum on the committed bundle for the test and offers a sampled mode that checks every $N$-th chunk plus the sizes of the rest for routine loads. A checkpoint that fails any check is quarantined and the loader moves to the previous one; loading a corrupt shard silently is the failure mode the whole protocol exists to prevent, and a checkpoint is not "the latest" until it has passed the checks. The three checks also catch the common accidents that a checksum alone misses: a configuration change between save and load, a vocabulary change that leaves shapes intact, and a partial upload that left a manifest referencing a missing file.

The storage format trade is the last choice in this subsection. PyTorch's `torch.save` files are convenient for a single-process state dict and carry Python pickles, which are not safe to load from an untrusted source and do not stream well; a consolidated per-rank file with fixed offsets streams and is easy to copy to object storage; a sharded directory with one file per chunk parallelizes both write and partial read at the price of more metadata operations; and SafeTensors or a similar tensor-only format trades the pickle for a plain header and memory-mappable tensor data. The book's from-scratch writer uses the sharded directory form because its per-chunk offsets make the resharding arithmetic concrete, and the library cross-check reads the same state through `torch.distributed.checkpoint`; the choice of format does not change the bytes on disk, only how many files they occupy and how the reader finds them.

### The Cost of a Save <a id="ckpt-cost" name="ckpt-cost"></a>

Let $S$ be the bytes of the checkpoint and $g$ the ranks that write it. A
synchronous save stalls the step for the time to write it, with the shared file
system's aggregate bandwidth $\beta\_w$ divided among the ranks:

$$\delta\_{\text{sync}} = \frac{S}{g \beta\_w}.$$

For $S = 98$ GB, $g = 8$ and an aggregate 2 GB/s, each rank gets 0.25 GB/s and
the stall is 49 seconds. An asynchronous save copies each rank's shard into
pinned host memory, so the stall is only that device-to-host staging copy,

$$\delta\_{\text{async}} = \frac{S}{g \beta\_{\text{d2h}}},$$

and the write to the file system proceeds in the background. With pinned copies
at 25 GB/s per GPU the staging of a 12.25 GB shard is about half a second, and
the rest of the write overlaps the following steps. What the asynchronous save
is not is free. The background write competes with the next checkpoint for the
file system's bandwidth, and if the write outlasts the interval to the next
save the next save waits, backpressure that shows as a rising stall; it also
needs pinned staging memory of about $S/g$ bytes on every rank. The slowdown
while persisting is measured against the formula within 30% because I/O stacks
are noisy, and the cell prints the ratio rather than hiding it.

One I/O detail decides whether a save is real: the page cache. A write returns
when the bytes enter the kernel's cache, not when they reach the storage, so a
test that clocks the write without `fsync` reports a save "finished" before it
is durable. The notebook times `fsync`, and the same distinction is why a
checkpoint may look cheap until the first failure finds the last one incomplete.

The staging stall and the background write have a condition to stay free. A
background write of $S/g$ bytes at the file system's share of bandwidth takes
$P = S/(g \beta\_w)$ seconds; if $P < \tau$ the next save finds the previous one done and stages at
the pinned-copy rate, while if $P > \tau$ the next save waits $P - \tau$ and the measured
stall rises toward the write time. Two staging buffers, not one, are the
minimum for a background write that spans a save; with one buffer the staging
of the second save waits for the first write to finish.

The staging stall can also hide behind the step, and the condition is worth stating because it turns a half-second copy into a zero if the step is long enough. The asynchronous save is launched after the optimizer step, and the weights are not modified again until the next optimizer step; the device-to-host copy of the shard only has to finish before that next optimizer step overwrites the master weights (the copy reads the master shard, not the bf16 compute weights). If the copy runs on the copy engine concurrently with the following step's forward and backward, the exposed part of the staging is

$$\delta\_{\text{exposed}} = \max\left(0,\ \frac{S}{g \beta\_{\text{d2h}}} - T\_{\text{step}}\right),$$

so a 12.25 GB shard at 25 GB/s, 0.49 s of copy, is fully hidden by a step longer than 0.49 s and exposed by about 0.39 s on a 100 ms step. The copy engine shares PCIe with the gradient transfers of a PCIe-based collective and with the data loader's host transfers; on an NVLink node the gradient characters cross NVLink and the copy is comparatively undisturbed, while on a PCIe-pair node the staging copy competes with the all-reduces and the exposed time grows beyond the formula by the contention. The notebook measures the exposed time on both rows of the node and reports the contention as the difference between the measured and the formula's value; the remedy when the step is short is to stage in chunks as the step proceeds, or to reduce the per-rank shard by increasing the number of writers, or to accept the exposed copy as part of the save cost in the interval calculation.

The file system's bandwidth is the other half. A local NVMe device delivers a few GB/s per GPU and no shared contention; a shared file system's aggregate bandwidth is shared among the writers, and its metadata service is shared too, so the save's time is the larger of the bandwidth time and the metadata time, and a checkpoint directory with thousands of small chunk files can be metadata-bound at a bandwidth far below the link. The instruments the notebook records per save -- `stall`, `persist time`, `metadata ops`, `bytes written` -- separate the two: a metadata-bound save has a wide gap between the bytes and the file count's operations, and the fix is coarser chunks or a consolidated file per rank; a bandwidth-bound save has the persist time equal to bytes over the aggregate rate and the fix is a faster tier, more writers or smaller checkpoints. The storage tier ladder of the hardware chapter -- NVMe on the node, the shared file system, object storage -- is ordered by both latency and aggregate throughput, and the async save's background write can target a slower tier only if its persist time stays below the interval to the next save, the backpressure condition the previous paragraph stated.

A save also has a synchronization cost independent of bytes. All ranks start the save together at a step boundary, the slowest rank's staging or its share of the file system sets the barrier, and a rank that is itself behind in the step delays every other rank's checkpoint progress; the checkpoint's stagger is the step's jitter seen at the save. The pinned staging memory is the other budget: the host needs two buffers of $S/g$ bytes per rank for a background write that spans a save, 24.5 GB per rank for a 98 GB checkpoint over eight ranks and much more for a larger state over fewer ranks, and the pinned memory cannot be swapped. A rank whose host memory cannot afford the double buffer falls back to a single buffer and the write blocks the staging of the next save; the notebook's pinned-staging exercise derives the rank count at which the buffer would exceed a host's memory. The bandwidth and memory costs together are why the async save is a system component with its own configuration rather than a flag on the checkpoint call.

### The Interval: Young, Daly and the Flat Optimum <a id="ckpt-interval" name="ckpt-interval"></a>

How often to save is an optimization between two wastes. Saving costs $\delta$
seconds of stall and losing the work since the previous save costs the rework
after a failure; saving too rarely leaves more to redo, saving too often spends
the run in stalls. With checkpoints every $\tau$ seconds of compute at cost
$\delta$, restart cost $R$, exponential failures of mean time between failures
$M$, and $T\_s$ seconds of useful work to do, the expected wall time is

$$W = \frac{T\_s}{\tau} M e^{R/M} \left(e^{(\tau + \delta)/M} - 1\right).$$

Its minimizer satisfies

$$e^{(\tau + \delta)/M}\left(1 - \frac{\tau}{M}\right) = 1,$$

and to first order gives Young's rule $\tau^\ast = \sqrt{2 \delta M}$, with
Daly's higher-order terms for $\delta < 2M$. The waste fraction at the optimum
is about $\sqrt{2\delta / M}$. The numbers are easy to read from the formula:
with $\delta = 60$ s and $M = 8$ hours, Young gives
$\sqrt{2 \cdot 60 \cdot 28{,}800} \approx 1{,}859$ s and the exact root is
$1{,}819$ s, a 31-minute interval with about 6.5% waste; halving the stall to
$\delta = 10$ s gives $\tau^\ast \approx 759$ s and about 2.6% waste. The
optimum is flat, so halving $\delta$ helps the waste only by
$1/\sqrt{2}$, and an interval chosen by habit ("every 1,000 steps") is a
choice from neither $\delta$ nor $M$. Here the failure rate is a parameter;
[Section 23.10](#sec_lm_long_runs) measures the rate $1/M$ on cluster traces and turns it into the expected
time to first failure for a given GPU count.

Young's rule is the second-order expansion of the exact condition. For $\tau \ll M$,
$e^{(\tau + \delta)/M} \approx 1 + (\tau + \delta)/M + (\tau + \delta)^2/(2M^2)$ and $1/(1 - \tau/M) \approx 1 + \tau/M + \tau^2/M^2$; matching the two cancels the constant and linear terms and leaves
$\delta/M \approx \tau^2/(2M^2)$, so $\tau^\ast = \sqrt{2\delta M}$; the next term is Daly's correction, of relative order $\delta/M$,
irrelevant when $\delta$ is a minute and $M$ is hours. The same expansion gives the
waste at the optimum: $\delta/\tau^\ast = \sqrt{\delta/(2M)}$ and the expected rework $\tau^\ast/(2M) = \sqrt{\delta/(2M)}$ add to $\sqrt{2\delta/M}$, which is
6.5% for the worked numbers.

The next-order term is Daly's correction. Expanding the condition $\ln(1 - \tau/M) = -(\tau + \delta)/M$ to third order gives $\delta/M = \tau^2/(2M^2) + \tau^3/(3M^3) + \ldots$; substituting $\tau = M(a\sqrt{d} + b d)$ with $d = \delta/M$ gives $a = \sqrt{2}$ and $b = -2/3$, so

$$\tau^\ast \approx \sqrt{2\delta M} - \frac{2}{3}\delta.$$

At $\delta = 60$ s and $M = 8$ h the Young interval is 1,859 s, the correction is 40 s, and the corrected value 1,819 s is within a second of the exact root: the next-order term is not small in seconds when $\delta$ is a minute, but it moves the interval by two percent and the waste barely at all. The table evaluates the exact roots and the waste for failure rates from a small cluster to a large one, with the two deltas measured for the synchronous and asynchronous saves.

| mean time to failure $M$ | $\delta = 10$ s: interval / waste | $\delta = 60$ s: interval / waste |
|---|---|---|
| 8 h | 752 s / 2.6% | 1,819 s / 6.5% |
| 1 h | 262 s / 7.5% | 618 s / 18.3% |
| 15 min | 128 s / 14.9% | 290 s / 36.8% |
| 6 min | 78 s / 23.6% | 170 s / 58.9% |

At $M = 6$ min and $\delta = 60$ s the optimum saves every 170 s and still wastes 59 percent of the wall time: the job spends most of its time on stalls and rework, and the only knob that helps is reducing $\delta$. Halving $\delta$ helps the waste only by $1/\sqrt{2}$, so the asynchronous save's 10 s is worth roughly a factor of six in waste at this $M$, and the synchronous save is not viable once failures arrive every few minutes. The condition for a save to be worth doing at all is $\delta < M$ roughly: a synchronous save that stalls longer than the mean time between failures makes the job go backwards, while the asynchronous staging removes the constraint by making $\delta$ small. The restart cost $R$ enters the expected wall time as a multiplicative $e^{R/M}$ and does not move the optimal interval under exponential failures -- a counterintuitive fact worth stating: a larger restart cost scales every policy's expected time by the same factor, so it argues for avoiding failures with redundancy and health checks rather than for saving more often. A failure distribution that is not exponential breaks the invariance: a wear-out distribution whose failure rate rises with time since restart prefers an interval that restarts the clock, and the trace-fitted models of [Section 23.10](#sec_lm_long_runs) are where the shape is measured. The Monte Carlo `d2l.simulate_run` checks both: the minimizer of a simulation with $R = 0$ and $R = 10$ min is the same interval, and a Weibull trace's optimum moves earlier.

The interval in seconds converts to an interval in steps only through the step time, and the conversion is where a habit like "every 1,000 steps" is caught. At 0.4 s per step, 1,819 s is 4,548 steps; at 2 s per step it is 910 steps; the same number of steps means two very different intervals as the batch or the model changes, and the expected rework and the storage rate move with it. The save also has to fall on a step boundary that does not split a gradient accumulation window or a data epoch: the data cursor is a single integer at the save point, and a save in the middle of an accumulation window would store a half-accumulated optimizer step whose gradients are not in the checkpoint; the protocol saves after the optimizer step and the scheduler update, with the cursor at the boundary. The storage rate follows: 98 GB every 1,819 s is 54 MB/s average, and with a retention of four checkpoints the model needs 392 GB of the tier; the next subsection's worked plan puts the pieces together.

### Resharding and Validation <a id="ckpt-reshard" name="ckpt-reshard"></a>

A checkpoint written by eight ranks must load on four, six or three, because
the replacement allocation rarely has the world size of the failed job. Saving
each tensor as chunks with offsets in the manifest makes this a matter of
overlap arithmetic: every new rank's slice of a tensor overlaps some saved
chunks, and the load reads only the overlapping pieces. The planner's read count
is the number of chunks it touches, and the notebook measures it for 8 to 4, 8
to 6 and 8 to 3 against the overlap bound. The data cursor is one global
integer, not a per-rank position, so that any world size replays the same
sample multiset; a per-rank cursor on resume duplicates or skips samples, which
is the quietest resharding bug. Validation before loading checks the commit
marker, shard sizes and manifest checksums, and a checkpoint that fails any
check is never chosen as latest.

Equality after resharding is not bitwise. The reloaded run is compared against
an uninterrupted reference over the next 20 steps, with the loss trajectory
inside three times the reference's own spread and the first ten global batches'
sample ids equal to the reference's. The notebook kills rank 3 at step 150 and
restarts on four ranks from the last checkpoint, committed as
`lm-ckpt-reshard`; the restarted run must carry the same samples and the same
loss within the band, and the scheduler and optimizer state must be present or
the learning rate after the resume is the wrong schedule.

The read count has a bound. A tensor of length $L$ written as $C$ chunks and
read by $k$ new ranks, each owning an interval of length $L/k$, is covered by
the chunks that overlap its interval; a chunk inside one interval is read
once, and only the chunks crossing an interval boundary are read by two ranks.
There are at most $k - 1$ boundaries, so the planner reads at most $C + k - 1$ chunk
pieces, 11 for 8 to 4 and 13 for 8 to 6, provided the manifest keeps the
chunks ordered. A shuffling planner that reads whole chunks and discards the
overlap reads $C$ chunks per new rank, $k C$ in all, which is the naive
comparison arm of the notebook.

A checkpoint is usually resharded across the parallel axes and not only the
world size: a run saved with tensor parallelism 4 and pipeline parallelism 2
may resume with tensor parallelism 2 and pipeline parallelism 4 on the same
sixteen GPUs. The chunk arithmetic is the same for every axis, since the
manifest names tensors rather than ranks; what changes is which ranks read
which chunks and in what order the pieces are gathered for a parameter. `torch.distributed.checkpoint`
with `DTensor` states reads the stored shards into the new mesh through its own
planner, and the notebook's from-scratch planner mirrors it for the flat
layout so that the overlap count can be checked.

The overlap planner is a merge of two sorted lists. A tensor's chunks in the manifest are sorted by offset; a new rank's slice is an interval $[a, b)$; a binary search finds the first chunk whose end exceeds $a$, and a walk emits the intersection of each chunk's $[s, e)$ with $[a, b)$ while the chunk's start is below $b$. Each entry of the plan is a (file, file offset, length, destination offset) tuple, and the read count is the plan's length: $O(\log C + \text{overlaps})$ per rank and at most $C + k - 1$ in all by the boundary argument. The bytes read are exactly $L$ because each rank reads only the intersection's range from the file, so the chunks crossing a boundary are opened by two ranks but the duplicated piece is only the tiny boundary overlap; a planner that reads whole chunks and discards the overlap reads $k C$ chunks, the naive arm. The plan is computed from metadata alone, before any tensor byte is read, which is what lets the loader issue all the range reads in parallel and overlap them with the first optimizer work; the metadata file is read once by each rank and the plans are independent.

Loading is a parallel I/O job of its own, and its time is part of the restart cost $R$ of the interval calculation. Reading S bytes at the aggregate bandwidth takes the same time as writing them -- 49 s for 98 GB at 2 GB/s, 10 s at 10 GB/s -- and the planner's range reads can saturate the tier as well as the writer did, so a resume is not free even with a perfect checkpoint. The memory state must be allocated before the read, the casts to the compute dtype cost time and memory bandwidth, and the optimizer state's two moments are twice the master's bytes; the notebook's kill-and-restart test reports load time separately from the first step's time so that the interval model's $R$ has a measured component. A loader that validates full checksums before reading the tensors doubles the read time; storing per-chunk checksums and verifying them as each range read completes pays only one pass, which is the pattern the manifest's chunk entries enable.

Validation across the parallel axes has two subtleties that the cursor does not cover. The first is the RNG. If dropout masks are drawn from per-rank generator states, a resumed job on a different world size assigns the generator states to different token ranges, and the masks after the resume differ from the reference's even though the weights, optimizer state and samples are identical; the loss trajectory then follows the reference only within its spread, which is the validation the notebook uses. A stateless or counter-based RNG seeded from the global token position, the step and the layer makes the masks a function of the sample's identity rather than of the rank assignment, and only then can the resumed run be bitwise equal across world sizes; the book's oracle uses the stateless form for its deterministic checks and the per-rank form where the test is the loss band. The second is the tensor-parallel and pipeline layout: a checkpoint saved with tensor parallelism 4 and pipeline depth 2 and loaded with tensor parallelism 2 and pipeline depth 4 has the same logical tensors and the same optimizer moments, but the parameter-to-rank map, the pipeline's stage boundary and the per-rank RNG streams all change, so the load maps each parameter shard to its new owner from the manifest and the first step's collectives follow the new mesh. `torch.distributed.checkpoint` with DTensor metadata does the mapping through its planner; the from-scratch planner mirrors it for the flat layout, and the test that compares the two planners' read counts is what makes the mirror trustworthy.

A checkpoint can be resharded in the time dimension as well: a save during a learning-rate schedule, a restart later, and the schedule resumes from its step count. The scheduler's state is one of the fields the table lists, and the exercise that forgets it shows the learning rate restarting from its initial value and the trajectory leaving the reference immediately. The same care applies to the loss scaler: the scale in force at the save is restored, or the resumed run's first backward underflows or overflows differently from the reference's, and to the EMA: its decay depends on the step count, so the restored step is part of its state. All of these are scalars or kilobytes in the checkpoint and all of them are silent when wrong; the notebook's append-one-field checklist tests each by resuming once with it and once without it and reporting the first step at which the two trajectories separate.

### Failure Modes and Retention <a id="ckpt-failures" name="ckpt-failures"></a>

A checkpoint protocol fails in more ways than a crash during the write, and each failure has a detection and a protection.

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

The NaN row is the one that is not an I/O failure and is the reason a checkpoint is not simply promoted on completion. A step whose loss has become NaN produces a complete, checksummed checkpoint of a broken model; if the loader resumes from it, the run restarts into the same defect. The promotion rule is therefore two-stage: the save writes and commits the directory as a candidate, the writer or a validator rank checks that the saved parameters and optimizer moments are finite (a cheap scan of the manifest's shards or a sampled read), and, when an evaluation is available, the evaluation's loss folds into the decision; only a candidate that passes is promoted to latest. The previous latest is kept until the new one is promoted, so a failed candidate leaves the run with its last good state, and the retention window of a few checkpoints is the cost of the protection. The model-release workflow of the appendix applies the same rule to a final artifact: checksums, a validation record and a lineage record of the run and the data version travel with the weights.

Retention is a small optimization on its own. Keeping the last $K$ checkpoints at 98 GB each costs $98K$ GB; keeping all of them grows at the save rate without bound, 54 MB/s average at the 1,819 s interval -- 4.7 TB per day. A practical policy keeps the latest few for recovery and a best-by-evaluation checkpoint for model selection, and deletes the rest in age order; deletion is safe only after the new checkpoint is promoted, and the cleanup of orphaned temporary directories is the same garbage collector. The retention file lists the checkpoint id, its commit checksum, the step, the data cursor and the evaluation score, which makes the latest-versus-best choice a query rather than a directory listing.

### A Worked Checkpoint Plan <a id="ckpt-plan" name="ckpt-plan"></a>

Put the numbers together for Qwen3-8B on a 64-GPU job of eight nodes of eight, fully sharded by FSDP ($k = 64$), with a global batch of 2,097,152 tokens and the chapter's conventions. The state per rank is $98 / 64 = 1.53$ GB; one step's compute on the rank's share of the batch is $6 P T\_{\text{global}} / (N \eta F) = 6 \times 8.19 \times 10^9 \times 2{,}097{,}152 / (64 \times 2 \times 10^{14}) = 8.05$ s at the achieved rate (six FLOPs per parameter over the batch, divided by the 64 ranks; the pipeline and tensor overheads of the layout are set aside for this arithmetic). The failure mean: eight nodes at one node failure per thousand node-hours give $M = 1000/8 = 125$ h. The shared file system delivers 10 GB/s aggregate to the job, so each rank's 1.53 GB shard written at its 0.156 GB/s share takes 9.8 s synchronously, while the pinned staging copy at 25 GB/s per GPU takes 61 ms and is hidden inside the 8.05 s step.

The interval follows from the table: with a synchronous save $\delta = 9.8$ s and $M = 125$ h $= 4.5 \times 10^5$ s, Young gives $\tau^\ast \approx \sqrt{2 \times 9.8 \times 4.5 \times 10^5} = 2{,}970$ s, about 50 minutes or 369 steps, and the waste is $\sqrt{2 \times 9.8 / (4.5 \times 10^5)} = 0.66$ percent. With the asynchronous staging the exposed $\delta$ is zero (the step hides the 61 ms copy), and the interval is then governed by the background write: the write itself takes $P = 98 / 10 = 9.8$ s, far below any sensible interval, so with an effective $\delta$ of the small unstaged remainder the interval is $\tau^\ast = \sqrt{2 \times 0.061 \times 4.5 \times 10^5} = 234$ s, 29 steps, with waste 0.05 percent. Saving every 234 s writes 98 GB at a sustained 0.42 GB/s against the 10 GB/s tier -- comfortable -- and each write occupies 9.8 s of the 234 s in the background. Four retained checkpoints cost 392 GB. If the failure rate doubles, $M = 62.5$ h, the asynchronous interval falls to 166 s with waste 0.07 percent, and the synchronous interval falls to about 2,100 s with waste 0.93 percent. The comparison is the section's practical message: the asynchronous save whose staging hides behind the step turns checkpointing from a percent-level tax into a rounding error, at the cost of $2 \times 1.53 = 3.1$ GB of pinned host memory per rank and a background writer. If the staging were exposed instead -- a 0.1 s step, say -- the exposed 0.39 s would restore a synchronous-like interval, and the plan would stage in chunks, write to local NVMe first or reduce the shard with more writers.

The plan also fixes the save points: after the optimizer and scheduler update of every 29th step, the data cursor at that boundary, a directory named by step and commit, metadata validation on the writer and a sampled checksum by one validator rank, promotion, and cleanup of the oldest retained checkpoint. The load path on resume reads its 1.53 GB shard in parallel from the 64 range plans, restoring the state of the 8.05 s step; the 98 GB of reads at 10 GB/s aggregate take 9.8 s plus latency and cast, a restart cost $R$ of tens of seconds that the interval's $e^{R/M}$ factor accommodates. The per-step overhead of the scheme is the background write's contention with the following steps' I/O and the small staging share; the notebook's timeline shows the 9.8 s write as a band on the file system row with no gap in the compute stream.

### Incremental, Layerwise and Memory-Pressure Checkpoints <a id="ckpt-incremental" name="ckpt-incremental"></a>

The interval analysis treats every checkpoint as $S$ bytes, but several schemes write fewer. A delta checkpoint writes only the tensors that changed since the previous save; for a dense model that is everything -- every weight and moment changes -- so the saving is nil, while for a parameter-efficient job that freezes most of the model and trains adapters the changed set is the adapters plus the optimizer state of the unfrozen parameters, a few percent of $S$. The manifest's per-tensor entries make a delta checkpoint a manifest that references the previous checkpoint's chunks for unchanged tensors and new chunks for changed ones; the loader walks the chain of manifests, and the retention policy must keep the base until every delta built on it is deleted. The chain is the cost: a long chain makes a load read many manifests and many files, and a lost base invalidates its deltas, so the standard schedule writes a full checkpoint periodically and deltas between them.

Layerwise checkpointing trades the same bytes for a different failure profile. Writing the shards of a subset of the layers per save and cycling through the model writes $S/n$ bytes per save and saves each layer every $n$ saves; the model is recoverable from the union of recent saves at the price of a recovery that combines chunks saved at different steps. That recovery is valid only because the optimizer's moments are per-parameter and the schedule's step is one scalar: the mixed-step moments differ from a single-checkpoint restore slightly, and the validation compares the resumed run within the reference's spread as it does for a resharded load. The scheme's benefit is a smaller per-save stall and a smoother file-system load, and its cost is a more complex validator; for a run whose failures are more frequent than the full-save interval allows, layerwise saves give an answer that is close enough. The notebook's from-scratch layerwise writer is a short extension of the manifest writer.

Memory pressure changes the target of the save. A model whose optimizer state spills to host memory can write the host-resident shard directly from host memory without a device-to-host copy, which removes the staging stall entirely and leaves only the background file-system write; a model offloaded with `CPUOffloadPolicy` already has its moments on the host. A model larger than the sum of the host memories of the job cannot keep pinned buffers for a full asynchronous save and stages in windows: copy a window of the shard, write it, reuse the buffer, with the step waiting only for each window's copy if the copy does not overlap. The intermediate directory is a spool on the local NVMe: the asynchronous write goes to the node's NVMe first -- fast, per-node, no shared metadata -- and a background uploader streams the spool to the shared tier; a failure during upload is recovered from the spool if the node survives, and a node failure loses only the spool while the shared tier still holds earlier checkpoints. The spool adds a local tier to the retention policy and a checksum check at upload; it is the pattern large clusters use because the shared file system's burst bandwidth is the scarce resource while the local device's is not.

The peer-memory checkpoint is the other direction: each rank sends its shard to a neighbour's host memory instead of the file system, and on a failure a survivor restores the lost rank's shard from its neighbour's memory or a file. Its recovery time is a network copy rather than a file read, and it avoids the shared tier entirely for the frequent saves; it is only as durable as the replica count, so the periodic file-system checkpoint is still required for a failure that takes several nodes together. The exercise asks for its recovery time against the file path; the trade is the same one the interval formula prices, with a much smaller $\delta$ and an $M$ limited by the replica count.

### Checkpointing Mixtures and Very Large States <a id="ckpt-large" name="ckpt-large"></a>

The arithmetic scales differently for a mixture and for a very large dense model. Qwen3-30B-A3B's 30.5 billion parameters at 12 bytes are 366 GB of state; on a 64-rank expert-parallel job that is 5.7 GB per rank and a synchronous write of 36.6 s at the 10 GB/s tier, still small against the step of a large batch, while on the eight-GPU node of [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel) it would be 45.8 GB per rank and not fit. The expert-parallel checkpoint has the same manifest and shard structure as a dense one: each expert's matrices are named by their expert index, the manifest records which rank wrote which chunk, and a resume with a different expert degree maps the chunks to the new owners exactly as the tensor-parallel resharding does. The replicated attention and router parameters are stored once per shard across the data-parallel replicas, the expert shards are stored once per expert group, and the router's tiny tensors travel with the manifest; the data cursor and RNG state travel per rank as before. The layout change that a mixture makes visible is the expert placement: a resume with a different expert-to-rank assignment moves whole experts between ranks, which a per-expert chunk layout reads as ordinary resharding and a monolithic flat expert tensor would have to shuffle.

At the other extreme a trillion-parameter dense model has a 12 TB state; at 10 GB/s that is 1,200 s of synchronous write per checkpoint, and the interval formula with $\delta \approx 1200$ s and $M$ of hours gives $\tau^\ast \approx \sqrt{2 \times 1200 \times 4.5 \times 10^5} = 3.3 \times 10^4$ s, about nine hours, and a waste of $\sqrt{2 \times 1200 / 4.5 \times 10^5} = 7.3$ percent -- the write is no longer a small perturbation of the run. The schedule's answer is the same three levers at larger scale: asynchronous staging that hides the copy and pays backpressure only if the write outlasts the interval, a local spool or object-store multipart upload so the tier's aggregate bandwidth is used by many writers, and a reduction of the bytes saved by not keeping the compute copy or the EMA unless they are needed. A 12 TB state written every nine hours still moves 370 MB/s on average and 12 TB per checkpoint, so the storage retention and the tier's sustained rate become the binding constraints; the storage capacity at four retained checkpoints is 48 TB, and the model's release artifact is one of those checkpoints. The checkpoint cost is one of the few places where the training system's design is dominated by storage economics rather than by the accelerators, and the formulas of the interval section are what convert a storage tier's price into an interval.

The mixture's sparsity does not reduce its checkpoint -- every expert is a parameter even though each token sees eight of them -- and this asymmetry between compute and state is the checkpoint's version of the expert-parallelism argument: a sparse model is cheap to compute per token and expensive to save per parameter, so its checkpoint interval is shorter at the same storage bandwidth or its state must be spread over more ranks. Dense and sparse models therefore choose different operating points of the same curves, and the plan's parameter that changes is $S$, not the form of the model.

### Measuring Saves: Instrumentation and the Save Timeline <a id="ckpt-measure" name="ckpt-measure"></a>

The formulas are only as good as the measured $\delta$ and persist time, and the measurement has its own traps. A file write returns when the data reaches the page cache; timing the `write` call alone reports a memory copy at tens of GB/s and calls a 98 GB save a few seconds. The honest measurement times `fsync` (or a synchronous write with `O_DIRECT` or a call to `sync`) on the file, and the notebook's cell drops the page cache where the host allows it before a cold measurement, reporting both the cold and the warm numbers because production checkpoints see a warm cache that the file system may still have to evict. On a shared file system the client's `fsync` may return when the server has the data in its cache rather than on the final media; the notebook's "persist" number is the time to `fsync` at the client, and the panel notes that a storage server with write-back caching can still lose the last seconds on a power failure, which is what replication across servers is for. The instrumented record `ckpt_records.jsonl` carries the fields the formulas need -- bytes, rank count, start and end of staging, start and end of upload, `fsync` time, file count -- and every derived number in the notebook is computed from the record rather than timed by the cell's own clock.

The asynchronous save's two completion handles make the timeline measurable. `AsyncSaveResponse` returns a `staging_completion` that signals when the device-to-host copy is done and an `upload_completion` that signals when the uploader is done; the stall is the wait on the first, the persistence is the wait on the second minus the first, and the backpressure is the wait on the second before the next save can stage. Recording all three timestamps per save on every rank gives the timeline the interval model assumes: the staging bars, the upload bars, the gaps to the next save, and the wait when an upload overlaps the next save's window. The notebook averages the per-rank bars into the job's bar but also prints the slowest rank's bar, because the save's barrier waits for it; a checkpoint whose average looks comfortable and whose slowest shard is 30 percent longer has a straggler in its writers, and the next diagnosis step is the per-rank I/O timing that the same record already holds.

### What the Notebook Measures <a id="ckpt-notebook" name="ckpt-notebook"></a>

The notebook asks how much training time a checkpoint costs synchronously and
asynchronously, and whether a run killed on eight GPUs resumes on four with the
same losses and the same samples. The model is the twelve-layer Qwen3-8B-width
shape under the FSDP recipe of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp); its training state is about 42.7 GB, 5.3 GB per
GPU at $k = 8$ and 10.7 GB at $k = 4$, so the four-rank resume fits a 40 GB
card. Tokens are synthetic, drawn through `d2l.CursorSampler` or 21.1's stream.

The node part runs `torch.distributed.checkpoint` saves to local NVMe and to
the shared file system, synchronously and asynchronously with `async_save` and
staging, and compares stall per save, persistence time and slowdown while
persisting against the formulas with the tier bandwidths of the hardware
chapter; the records are committed as `ckpt_records.jsonl` in `lm-par-ckpt`. The
T0 part checks `d2l.young_daly` and `d2l.expected_waste` against the exact root
and a 10,000-run Monte Carlo (`d2l.simulate_run`) within 1%, and builds the
worked table over 64 to 131,072 GPUs with a stated $M$ per size from the rates of [Section 23.10](#sec_lm_long_runs)
and the two measured deltas. The kill test and the guard run as described
above; an incomplete checkpoint, with one shard truncated and no commit marker,
must be rejected by `d2l.validate_checkpoint`. The reduced T1 configuration
runs two gloo ranks with the reference model's 2.2 GB state, kills one, restarts
on one, and measures the synchronous against the asynchronous stall on the build
box's NVMe.

The claims that survive the noise are three: the asynchronous stall is smaller
than the synchronous one by the ratio of write to staging bandwidth, an order of
magnitude with the measured numbers printed; resuming on a different world size
reproduces the sample order exactly and the loss within the band; and the Monte
Carlo matches the closed form within 1%. API names drift between releases at the
pin — `save`, `load`, `async_save` returning an `AsyncSaveResponse` with
`staging_completion` and `upload_completion`, `FileSystemWriter`,
`DefaultStager`, `Stateful` — so a fallback thread-based writer with the same
stall measurement is kept, and killing a rank on SLURM can leave zombies that
`d2l.launch` cleans before the fresh restart.

The claims' intervals come from the records, not from single cells. Each save is repeated five times on the tier and the interval of the stall and persist columns is reported as the median and the full range, because a file system's first write after a cache drop is slower than the rest and a single prized number would be optimistic. The kill test records the exact step and rank of the kill, the checkpoint it resumed from, and compares the resumed run's global sample ids exactly and its loss within three times the uninterrupted reference's spread; the bitwise test is run separately only with the stateless RNG, because with per-rank generator states the resumed run is not expected to be bitwise equal. The resharding planner's read count is verified from the committed plans rather than from the timing of the range reads, and a mismatch with the bound $C + k - 1$ fails the cell before the load time is reported. The Monte Carlo and the closed form are compared at the same $M$ and $\delta$, and the cell that uses the rates of [Section 23.10](#sec_lm_long_runs) marks which $M$ values are measured and which are illustrative projections.

<!-- Figure slot: fig_lm_par_ckpt_layout: chunks with offsets written by eight ranks and read by four, the overlaps shaded. -->
<!-- Figure slot: fig_lm_par_ckpt_timeline: synchronous and asynchronous saves on the step timeline: staging, persistence, backpressure. -->
<!-- Figure slot: fig_lm_par_yd: waste against interval for the two measured deltas, with tau* marked. -->

### Summary <a id="summary-9" name="summary-9"></a>

- A checkpoint holds the fp32 master weights and the two Adam moments, 12 bytes
  per parameter against 16 in memory, plus scheduler, RNG, EMA, loss scaler and
  the single global data cursor; never gradients or activations.
- A sharded save writes each rank's shard once, records chunk offsets in a
  manifest, and commits with an atomic marker; validation checks the marker,
  sizes and checksums before loading.
- A synchronous save stalls for $\delta\_{\text{sync}} = S / (g \beta\_w)$; an
  asynchronous save stalls only for staging
  $\delta\_{\text{async}} = S / (g \beta\_{\text{d2h}})$, keeps $\sim S/g$ bytes
  of pinned host memory per rank, and pays backpressure when the write
  outlasts the interval.
- The checkpoint interval satisfies
  $e^{(\tau + \delta)/M}(1 - \tau/M) = 1$, with Young's first-order rule
  $\tau^\ast = \sqrt{2\delta M}$ and waste $\sqrt{2\delta/M}$: for
  $\delta = 60$ s and $M = 8$ h, 1,859 s by Young and 1,819 s exact, about 6.5%
  waste; halving $\delta$ helps only by $1/\sqrt{2}$.
- Resharding reads the overlapping chunks into the new layout; the data cursor
  as one global integer keeps the sample multiset for any world size; equality
  after resharding is within the reference's spread, not bitwise.
- The notebook measures both stalls against the formulas, verifies the
  Young-Daly rule against a Monte Carlo within 1%, and kills rank 3 on eight
  GPUs to resume on four with matching samples and loss.
- Variants of the saved state cost 12 bytes per parameter (98 GB for Qwen3-8B), 14 with bf16 weights and 16 with an EMA; config and tokenizer hashes, scheduler, scaler, EMA, RNG states and the schema version travel with the tensors, and the loader refuses a mismatch.
- A manifest names every chunk by file, offset, shape and dtype; temporary files, `fsync`, the manifest rename and directory `fsync` commit it atomically, and validation runs manifest hashes, sizes and then checksums before a candidate is promoted past a last-known-good checkpoint.
- The staging copy hides behind the step when $S/(g\beta\_{\text{d2h}}) \le T\_{\text{step}}$; the exposed rest is $\max(0, S/(g\beta\_{\text{d2h}}) - T\_{\text{step}})$, and a background write longer than the interval causes backpressure.
- Daly's correction is $\tau^\ast \approx \sqrt{2\delta M} - (2/3)\delta$; waste rises to 24% at $M = 6$ min with $\delta = 10$ s and to 59% with $\delta = 60$ s, and the restart cost $R$ does not move the interval under exponential failures.
- The overlap planner reads at most $C + k - 1$ chunk pieces and exactly $L$ bytes; per-rank RNG states do not survive a change of world size, so bitwise resharding needs a stateless or counter-based RNG, and layerwise, delta, spooled and peer-memory schemes trade the same bytes and durability differently.
- A mixture's checkpoint covers every expert (366 GB for Qwen3-30B-A3B) and a trillion-parameter dense state of 12 TB gives a nine-hour interval at 10 GB/s; `fsync` and the staging/upload completion handles are what turn the formulas into measured numbers.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. **(derive) Daly's correction.** Derive the next-order term of the interval
   condition at $\delta / M = 0.05$ and the error of Young's rule there, and
   compare the exact minimizer with $\sqrt{2\delta M}$.
1. **(derive) Pinned staging memory.** Derive the pinned host memory per rank
   needed to stage a 98 GB state at $g = 8$, and the rank count at which it
   would exceed a host's memory.
1. **(measure) Writer threads.** Measure persistence time against the number of
   writer threads, and say where the shared file system's bandwidth or its
   metadata service becomes the limit.
1. **(measure) The planner's reads.** Measure the planner's read count for
   8 to 6 as the world size changes and compare with the overlap bound.
1. **(check) A forgotten scheduler.** Forget the scheduler's state on resume
   and show that the learning rate after the restart follows the wrong
   schedule; restore it and show the trajectory rejoin the reference.
1. **(check) The flat optimum.** Halve the stall of the save and measure the
   change in waste; compare with the $1/\sqrt{2}$ factor of Young's rule.
1. **(open) A peer in-memory checkpoint.** Have each rank keep its neighbour's
   shard in host memory as a checkpoint, measure its recovery time against the
   file-system path, and say when it wins.
1. **(derive) Exposed staging against step time.** For a 98 GB state over 64 ranks and a pinned copy at 25 GB/s per GPU, compute the exposed staging time for step times of 0.1 s, 0.4 s and 1 s, and the interval and waste each implies at $M = 125$ h.
1. **(derive) Backpressure at a small interval.** A model's state is 400 GB, the tier delivers 10 GB/s and the interval is 60 s. Compute the background write time, decide whether the next save waits, and derive the effective save cycle under backpressure.
1. **(derive) Chunk count against metadata time.** A 98 GB checkpoint written as 64, 6,400 or 640,000 files: estimate the metadata cost at 0.5 ms per file creation and compare with the bandwidth time at 10 GB/s, and choose the file granularity for the shared tier.
1. **(measure) Resharded RNG and dropout.** Resume an eight-rank run on four ranks with per-rank RNG states and again with a stateless RNG seeded by global token position; compare the dropout masks and losses against the uninterrupted reference, and state which comparison can be made bitwise.
1. **(open) A delta checkpoint for adapters.** For a frozen base with rank-16 adapters on seven projections, compute the bytes a delta checkpoint saves against a full one, and design the manifest chain with a base plus deltas and the retention rule that keeps the base alive.

## Failures, Elasticity and Goodput <a id="sec_lm_long_runs" name="sec_lm_long_runs"></a>

[Section 23.9](#sec_lm_checkpoints) left the time between failures as a
parameter $M$. On a real cluster that parameter is small. A published 54-day
run on 16,384 GPUs logged 419 unexpected interruptions, about one every three
hours, most of them GPU-related, and every one of them stopped all 16,384 GPUs
until a restart. A run that size cannot avoid failures; it can only decide what
a failure costs. The questions of this section are what the failure rate is on
a real cluster, whether every failure must stop everything, and what fraction of
a cluster-hour actually becomes training progress.

### Failure Statistics <a id="fail-rates" name="fail-rates"></a>

A cluster's failures are counted as events over an exposure. With $c$
interruptions over an exposure of $T$ node-days, the Poisson rate is
$\hat{\lambda} = c/T$ per node-day, and its exact interval is the Garwood
interval

$$\left[\frac{\chi^2\_{2c, 0.025}}{2T},\ \frac{\chi^2\_{2(c+1), 0.975}}{2T}\right]$$

for 95% confidence; the statistics chapter states the interval and does not
derive it here. The published 54-day run's $419$ interruptions on $16{,}384$
GPUs is $419 / (2{,}048 \times 54) = 3.79$ per thousand node-days for nodes of
eight GPUs, which is the default rate of `d2l.failure_rate(gpus, source)`; two
research-cluster rates are the alternatives `'rsc1'` and `'rsc2'`, and the
notebook prints a table of all three. Transplanting a rate measured on one
hardware generation to another is a projection, not a measurement, and is
labelled as one. The paper's own table needs a note: its 18 cause counts sum to
419 only with Faulty GPU $= 148$, whose share is 35.3% while the printed table
says 30.1%; the text gives both readings and the cell uses the counts.

The job's time between failures follows from the node rate. If each node is
unhealthy independently with rate $r\_{\text{node}}$ per hour and the job spans
$N$ nodes, the job fails with rate $N r\_{\text{node}}$ and its expected time to
first failure is

$$\mathbb{E}[t\_{\text{failure}}] = \frac{1}{N r\_{\text{node}}}.$$

At 16,384 GPUs the rate is $7.76$ failures per day and the expected interval is
3.09 hours, which is the $M$ that [Section 23.9](#sec_lm_checkpoints) used. Doubling the node count halves the
interval; a job that spans the whole cluster meets a failure long before it
finishes. The causes are not all alike: GPU and HBM failures dominate, then
NICs, hosts and software, with silent data corruption rare but the hardest to
see.

The two rates are one number in different units: dividing $0.00379$ per node-day by
a node's eight GPUs gives $4.74 \times 10^{-4}$ per GPU-day, one interruption per 2,110
GPU-days, and multiplying by the job's GPU count returns the job rate. The
independence behind $N r\_{\text{node}}$ holds for a single node's failure taking its eight
GPUs at once; a correlated cause such as a rack's power shelf or a switch
breaks it and makes the job fail faster than the product predicts, which is
why the notebook plots the empirical distribution of the 419 gaps beside the
Poisson fit and not only the mean.

The scaling table is the section's first tool. With the published node rate of 3.79 events per thousand node-days and eight GPUs per node, a job of $N$ nodes fails at rate $3.79 \times 10^{-3} N$ per day; the expected time to first failure and the probability that a 30-day run is never interrupted follow directly.

| GPUs | nodes | failures per day | mean time to failure | $P(\text{no failure in 30 days})$ |
|---|---|---|---|---|
| 64 | 8 | 0.030 | 792 h | 0.40 |
| 256 | 32 | 0.121 | 198 h | 0.026 |
| 1,024 | 128 | 0.485 | 49.5 h | $4.8 \times 10^{-7}$ |
| 4,096 | 512 | 1.94 | 12.4 h | $5 \times 10^{-26}$ |
| 16,384 | 2,048 | 7.76 | 3.09 h | $7 \times 10^{-102}$ |
| 131,072 | 16,384 | 62.1 | 23 min | essentially zero |

At 64 GPUs a 30-day run has even odds of no interruption; at 1,024 GPUs the probability is five in a million; beyond a few thousand GPUs an uninterrupted run is not a thing that happens. The table is also the bridge to the checkpoint interval: $M$ is the input Young's rule needs, and it falls linearly with $N$ while the checkpoint's $\delta$ and the model's $S$ grow with the model, so the optimal interval moves as the cluster grows. The last row's 23 minutes is shorter than the load time of a large checkpoint, which is the regime where the asynchronous save and the distributed spool of [Section 23.9](#sec_lm_checkpoints) are not optional.

The Poisson model's assumptions are worth naming because the trace rejects some of them. The rate estimate assumes independent, memoryless events; a cluster's failures are neither. A node that has failed once has a higher hazard than a fresh one -- the persistent-defect class of [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) -- rack power shelves and switches take several nodes together, and software or configuration bugs cluster in time. The observed gaps of the 419-event run are wider than a Poisson's, the signature of overdispersion from heterogeneity and clustering. A two-class hazard model -- healthy nodes at rate $r\_h$ and a small population of degraded nodes at $r\_d \gg r\_h$ -- already widens the gap distribution and predicts more short gaps than the single-rate Poisson; the negative-binomial mixture is the standard descriptive fix, and the notebook fits its dispersion parameter from the transcribed gaps beside the Poisson mean. The mean rate is robust to the dispatch, the distribution is not, and the rework term of the interval formula depends on the shape: a heavy tail of short gaps hurts more than the mean predicts.

The failure taxonomy separates causes by their cost and their measurability. Fail-stop failures -- a GPU that drops off the bus, a node that powers down, a NIC that goes link-down -- are the easy majority and the ones the collective timeout catches. Fail-slow is a GPU whose clocks or HBM degrade, caught by the straggler detector; the line between fail-slow and the straggler tax of [Section 23.8](#sec_lm_distributed_profiling) is the threshold at which the job treats it as a failure. Silent data corruption -- a wrong bit in a computation or in a stored value that escapes its checks -- is rare and the hardest to detect; it has no timeout, and the replica checksum and the gradient-norm monitor are the instruments whose limits the next subsection states. Preemption and maintenance are not hardware failures but have the same cost model and a scheduled rate, which the elasticity and scheduling subsections price. Wear-in (infant mortality in a node's first days) and wear-out (rising hazard after years) are captured by a Weibull hazard $h(t) = (k/\lambda)(t/\lambda)^{k-1}$: $k \lt 1$ for wear-in, $k = 1$ the exponential case, $k \gt 1$ wear-out; a fleet mixing ages has a time-varying hazard that the single-rate $M$ hides. For a Weibull lifetime the survival is $\exp(-(t/\lambda)^k)$ and the mean is $\lambda\Gamma(1 + 1/k)$, so a wear-out fleet's expected first failure is not the reciprocal of the initial hazard. The notebook's fit reports the shape as well as the rate and marks when the exponential assumption is not supported.

Correlated failures change the job rate's arithmetic. Split the nodes into racks of $R\_n$ nodes; if each node fails independently at rate $r\_{\text{ind}}$ and each rack fails as a unit at rate $r\_{\text{rack}}$, a job spanning $R$ racks fails at $N r\_{\text{ind}} + R r\_{\text{rack}}$, not at $N(r\_{\text{ind}} + r\_{\text{rack}} R\_n)$: the rack events are shared. A rack failure's cost is therefore $R\_n$ times a node failure's while its rate is not divided by $R\_n$, and the product can dominate at scale. This is the arithmetic behind spreading a job's nodes across racks and behind excluding a rack with a recent power event; the same model with the switch in place of the rack explains why the 419 gaps include multi-node events that a per-node fit attributes to noise. The notebook separates the events by size, fits the independent and common-cause rates, and reports the job rate under both the independent and correlated models.

### Detection <a id="fail-detection" name="fail-detection"></a>

Detection sets how much work is lost before recovery starts. A collective
timeout or abort ([Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs))
catches a rank that has died or hung at the next collective; health checks
before launch keep a known-bad node out of the job; the straggler detector of
[Section 23.8](#sec_lm_distributed_profiling) catches a rank that is slow rather than dead and can be treated as a
failure once its excess exceeds the checkpoint interval. Silent corruption
needs its own instrument. Each replica computes a checksum over its stored
state at each checkpoint, and `d2l.replica_checksum` compares the checksums at
the next check: a flipped bit in one replica's stored optimizer moment shows as
a mismatch and triggers a heal from a peer's copy. What the checksum cannot
catch is a corrupted gradient before the all-reduce: every replica averages the
same wrong gradient into its state, so all checksums agree and the corruption
is invisible to them. That failure shows only as a gradient-norm outlier on the
offending rank, and only a norm monitor sees it.

| mechanism | catches | detection delay | cost |
|---|---|---|---|
| collective timeout | a dead or hung rank | the next collective that waits on it | one timeout per hang |
| launch health check | a known-bad node | before the job starts | a probe per node |
| host heartbeat | a lost host or NIC | seconds to minutes | a background thread |
| straggler detector | a slow rank | window times steps (default 50 by 5) | one statistic per rank |
| replica checksum | corrupted stored state | the next checkpoint | a checksum pass |
| gradient-norm monitor | a pre-reduce corruption | the step it enters | one norm per step |

The timeout is a trade. Too short and a slow healthy step's rank is declared
dead, which costs a restart; too long and the whole job waits on a hang. The
rule is to set it at two to four times the slowest healthy step measured from
the run's own trace, not at a fixed number of minutes, and to record the
reason string so that a hang and a dead rank can be told apart in the log.

The timeout is worth an optimization of its own. Let $T\_t$ be the timeout, $c\_{\text{fp}}$ the cost of a false kill (a restart plus the rework since the last checkpoint), and $p\_{\text{hang}}$ the probability per step that some rank is hung; a hang costs every GPU $T\_t$ of wasted time before the abort, while a healthy step whose time exceeds $T\_t$ triggers a false restart. The expected cost per step is

$$N T\_t p\_{\text{hang}} + c\_{\text{fp}}\\, P(t\_{\text{step}} \gt T\_t),$$

with the first term falling linearly in $T\_t$ and the second the step-time tail above it; the minimum moves the timeout down until the false-kill tail costs less than the hang time it saves. The notebook measures the step-time distribution from the rank logs and evaluates the expression at several timeouts; for a step distribution with two percent relative spread the tail above three times the median is practically zero and the optimum sits at the smallest timeout that keeps the false-kill rate below the hang rate per day. A distribution with straggler tails needs a larger multiple or a robust quantile, because one slow healthy step can exceed a timeout derived from the median. The rule of thumb above is this optimization with a conservative false-kill cost, and the recorded reason string is what lets the notebook separate true timeouts from false kills in the logs.

Heartbeats and side-channel monitors shorten the detection delay when a machine vanishes without causing a collective to hang. A host heartbeat between the job's hosts every few seconds detects a lost host or NIC in seconds rather than at the next collective timeout; its cost is a background thread and a small network message, and its false-positive rate is set by the missed-reply window that declares a host lost. Low-rate NVML sampling catches a GPU falling off the bus or an Xid error in the kernel log faster than a timeout, and the shared file system's health signal catches a storage stall that would otherwise look like a very slow step. Each monitor's detection delay is the product of its sampling interval and its decision window, not a single number, and the detection table's delays are those products.

The gradient-norm monitor's threshold is a small statistical exercise. The global gradient norm of a healthy step is concentrated around its median with a relative spread of a few percent; a corruption that flips a high bit of one rank's gradient changes that rank's contribution by an $O(1)$ fraction, which moves the global norm by that fraction divided by the square root of the number of ranks -- small at 16,384 ranks. A per-rank monitor compares the rank's local norm with its own recent window and flags a spike; the global monitor catches only large or simultaneous corruptions. The per-rank monitor is the right instrument for a single-rank silent bit flip, and the notebook's injection runs it on every rank with a robust z-score like the straggler detector's. A flipped bit in a low-order mantissa position may not move the norm at all and escapes every norm monitor, which is why the stored-state checksum and redundant replica computation exist for the corruption that matters; corruption that passes every monitor is caught, if at all, by a validation-loss anomaly or by a cross-replica comparison at a checkpoint, and the section reports the gaps as properties of the monitors rather than hiding them.

The detection mechanisms also have a placement cost. A collective timeout costs nothing until it fires; a heartbeat thread costs a time slice and a port; NVML sampling wakes the driver at its poll interval; the checksum pass reads the stored state and competes with the checkpoint's I/O. The notebook's detection budget sums these small costs with the expected wasted time, and the failure-budget exercise asks the reader to allocate across them for a stated goodput target.

### Recovery Designs <a id="fail-recovery" name="fail-recovery"></a>

Restart from the last checkpoint is the baseline. Every GPU stops for the
restart and for the rework since the last save, so a failure costs
$\tau/2 + R$ per GPU on average, and with the checkpoint stall $\delta$ every
$\tau$ seconds, the fraction of time that trains is

$$1 - \frac{\delta}{\tau} - \frac{\tau/2 + R}{M}.$$

At $M = 3.09$ hours, $\delta = 60$ s and $R = 10$ minutes, the optimum of [Section 23.9](#sec_lm_checkpoints)
gives $\tau^\ast = 1{,}155$ s, a waste of 10.4% from checkpoints and rework plus
5.4% from restarts, so about 84% of the wall time trains. Hot spares and
automatic rescheduling shorten $R$ by having a replacement ready, and an
elastic world size lets the job continue on fewer GPUs while a replacement is
found: `torchrun` with a node range and the global `CursorSampler` of [Section 23.9](#sec_lm_checkpoints) restart a
healthy subset on the same sample stream. Pipeline-template reconfiguration and
training on preemptible instances are the same idea for the pipeline and the
queue.

Replica-group fault tolerance attacks the other term. Split the data-parallel
ranks into $G$ replica groups. When one rank fails, only its group pauses; the
other $G - 1$ groups continue at $(1 - 1/G)$ capacity, and the replacement
heals its weights from a peer. A heal takes $T\_{\text{heal}} = S\_{\text{rg}} / \beta$ seconds for a
replica shard of $S\_{\text{rg}}$ bytes over a link of rate $\beta$, so a failure costs the job roughly $T\_{\text{heal}} / (G M)$ of its
time rather than the rework of every GPU. With $G = 8$ replica groups and a
16 GB shard over a 25 GB/s link, the heal takes 0.64 seconds per failure and
the time ratio stays within a percent of one, at the price of the failed
group's share of throughput while it heals.

The training fraction is one minus two wastes, and its optimum is the
checkpoint interval again. With $\delta/\tau$ of stalls and $(\tau/2 + R)/M$ of rework and restart,
the derivative in $\tau$ gives $\tau^\ast = \sqrt{2\delta M}$, independent of $R$; the worked case follows:
$\sqrt{2 \cdot 60 \cdot 11{,}124} = 1{,}155$ s, $\delta/\tau^\ast = 5.2$%, $\tau^\ast/(2M) = 5.2$% and $R/M = 5.4$%, so about 84% of the wall time trains. For replica
recovery, when one group fails the job loses $1/G$ of its capacity for $T\_{\text{heal}}$, a
cost of $T\_{\text{heal}}/G$ of GPU-time per failure; multiplied by the failure rate $1/M$ that
is the fraction $T\_{\text{heal}}/(G M)$ of the job's time, a few parts per million for the
0.64-second heal and $G = 8$.

The $R$ of the training-fraction formula is a sum of measured parts: the detection delay from the subsection above, the abort and cleanup, the allocation or replacement delay (queueing for a hot spare or waiting for a fresh gang allocation), process-group initialization, the checkpoint load, and the re-warmup -- CUDA context creation, kernel autotuning, allocator warmup, graph recapture, and the first hundred or so steps that run below steady-state efficiency. A restart that looks like "ten minutes" is usually several of these; each is a column in the notebook's restart table, and the component a cluster can shrink is rarely the one guessed first. For the $M = 3.09$ hours of the 16,384-GPU job, a ten-minute $R$ is 5.4 percent of the failure interval; a two-minute checkpoint load and a five-minute allocation make the allocation the largest column, which is why hot spares and elastic resizing are the levers named next. The detection delay is a column of its own: each minute a dead rank goes unnoticed costs the job $N/60$ GPU-hours, 273 GPU-hours for the 16,384-GPU job, which is why a heartbeat shortens the restart even though it changes no step time.

Replica-group fault tolerance is a runtime overlay on the data-parallel communicator rather than a different training algorithm. Each of the $G$ replica groups holds a full copy of the model, sharded internally by FSDP if needed; the groups process disjoint data, and each step's gradients are reduced across all $G$ groups by the fault-tolerant communicator, so the job's data-parallel degree is $G$ times each group's own degree. When a rank fails, only its group stops; the surviving $G - 1$ groups continue the step with the failed group's gradient contribution absent, and the step's produced tokens are $G - 1$ replicas' worth rather than a rescaling of a fixed batch -- the learning-rate schedule counts tokens rather than steps for this reason, so the change in batch per step does not change the rate at which the model sees data. A replacement rank starts, joins the group, receives the model, optimizer and step state from a peer's synchronized state or latest checkpoint, and rejoins the reduction; the heal copy is $S\_{\text{rg}}$ bytes at the link's rate, the $T\_{\text{heal}}$ above. The job needs a quorum of healthy replicas to make progress: losing more than the quorum's slack loses the job, so $G$ with a minority failure is safe while a correlated failure that takes several groups at once is not. The overlay's price beyond the heal is the extra gradient reduction across the groups all the time, which is the same volume as the data-parallel reduction it replaces -- the total degree is unchanged -- and the memory and network of holding full copies as the $G$ groups' redundant state.

Elastic resizing is the same idea made explicit at the launcher. A worked case: a 16-GPU job in two nodes of eight with the layout $(k, t, p, c) = (4, 2, 2, 1)$ of [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) loses one node, leaving eight GPUs. The rendezvous forms a new world of eight, and the largest feasible layout at that size -- for example $(2, 2, 2, 1)$, with the tensor group still inside the node -- doubles the state per rank from 8.2 to 16.4 GB and doubles the per-rank share of the tokens in the pipeline microbatches; the checkpoint of 16 ranks is resharded into the eight-rank mesh by the planner of [Section 23.9](#sec_lm_checkpoints), the process groups are rebuilt, CUDA graphs are recaptured and the first steps after the resize are charged to recovery. The global data cursor keeps the stream of samples; if the job holds tokens per GPU constant (weak scaling), the global batch halves with the world size and the token-throughput halves, while if it holds the global batch fixed, the tokens per GPU double and the step time does not fall proportionally -- the gather threshold is still met, but the per-rank work is twice. The choice is whether to resume at half capacity now or wait for a replacement node. With remaining useful work $W$ tokens, full-size throughput $R$ and half-size $R/2$, waiting $w$ gives $w + W/R$ against $W/(R/2)$ for proceeding immediately; the job proceeds if $w \gt W/R$, that is, if the wait for the replacement exceeds the remaining run time at full size, and otherwise it waits. The elastic run integrates its goodput over the time it spent at each world size rather than multiplying by one step time, which is what the ledger's per-size productive time records.

Preemption is the scheduled cousin of failure. On preemptible or spot capacity the provider asks the job to leave with a grace period (tens of seconds to minutes) and a notice; a handler that checkpoints on the notice loses the grace period's worth of work only if the save fits in it, and a job whose save takes longer than the grace period falls back to its last checkpoint exactly as after a failure. The preemption rate adds to the failure rate in the goodput formula, and the capacity's price discount is weighed against the extra rework; the same elasticity that shrinks a failed job lets a preempted one drain its nodes and resume smaller elsewhere, and pipeline-template schemes such as Oobleck and the preemptible-training work of Bamboo are the pipeline-axis versions of the same trade. The notebook adds a preemption term $\lambda\_{\text{pre}}$ to the ledger and sweeps the grace period; the exercise that allocates a failure budget includes the spot discount as the benefit side of the trade.

### Goodput and the Cluster <a id="fail-goodput" name="fail-goodput"></a>

Goodput turns these pieces into one number: productive step time divided by wall
time. A cluster-hour ledger has five lines: the checkpoint stalls $\delta/\tau$,
the rework and restart time after failures, the jitter tax and stragglers of
[Section 23.8](#sec_lm_distributed_profiling), queueing and allocation delay before the job starts, and the productive
steps that remain. The first-order goodput is

$$g = \left(1 - \frac{\delta}{\tau}\right)\left(1 - \lambda\left(R + \frac{\tau}{2}\right)\right),$$

with $\lambda = 1/M$ the job's failure rate. The notebook closes the ledger of
the two-node bundles of [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) and the kill run of [Section 23.9](#sec_lm_checkpoints): wall time equals steps times step
time plus stalls, restart and rework, with a residual that must stay under 5% of
wall time; the goodput is written to `lm-par-goodput` and consumed by [Section 22.8](06_hardware.md#sec_lm_energy_cost),
where goodput enters the cost per token as the factor $g$.

At the cluster level one more term appears. A job of thousands of GPUs is
scheduled gang-style, all of its nodes at once, because it cannot start on a
part of the allocation and cannot be preempted cheaply — a preempted run must
either keep its state on disk or lose its place in the schedule. Queueing
delay therefore falls on the whole job, and the published cluster trace
([Characterization of Large Language Model Development in the Datacenter](https://arxiv.org/abs/2403.07648))
shows the delay by job size and the GPU-hours by job type. Pollux gives the
term its origin, multiplying throughput by a statistical efficiency that
accounts for the shape of the job and the contention for the cluster; the
notebook runs a FIFO-against-priority gang-scheduling simulation on a sample of
the trace as the bridge to the exercise.

The product form is exact for independent fractions and first order in time:
expanding $(1 - \delta/\tau)(1 - \lambda(R + \tau/2))$ gives $1 - \delta/\tau - \lambda(R + \tau/2) + (\delta/\tau)\lambda(R+\tau/2)$, where the cross term is the product of the two wastes
and is small when each is a few percent. Queueing multiplies the whole by the
fraction of wall time the job is running rather than waiting, so $g\_{\text{total}} = g \cdot T\_{\text{run}} / (T\_{\text{run}} + T\_{\text{queue}})$; this is
the term that dominates for large jobs, because a gang allocation of thousands
of GPUs waits for them to free at once.

The ledger is an identity, and the notebook checks its residual. The wall time of a job is

$$T\_{\text{wall}} = T\_{\text{queue}} + T\_{\text{run}}, \qquad
T\_{\text{run}} = T\_{\text{productive}} + T\_{\text{stall}} + T\_{\text{rework}} + T\_{\text{restart}} + T\_{\text{detect}} + T\_{\text{jitter}} + T\_{\text{other}},$$

where $T\_{\text{productive}}$ is the step time times the number of productive steps, $T\_{\text{stall}} = T\_{\text{run}} \delta / \tau$, and the failure terms are the rework, restart, detection and straggler taxes of the previous subsections. The product formula is the first-order form of the same ledger; the notebook requires $|T\_{\text{other}}|/T\_{\text{wall}} \lt 5\\%$, with $T\_{\text{other}}$ holding the cross terms, profiler overhead, evaluation and logging time and the measurement's own uncertainty. A worked ledger for the 16,384-GPU job at $M = 3.09$ h, $R = 10$ min, one percent of jitter and 15 percent of the wall time spent queueing compares the two save costs.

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

The product form gives 88.5 and 84.8 percent of run time for the two rows, within a percentage point of the ledger's sums, and the queueing fraction multiplies both. The table's two rows make the case for the asynchronous save quantitative: the five-percent difference in goodput is larger than the jitter term and comparable to the restart term, and the only cost is the pinned staging memory and the background writer. At the cluster level the ledger sums over jobs: a cluster's aggregate goodput is the sum of productive GPU-hours over the sum of allocated GPU-hours, so the queueing hours of large jobs and the idle hours of small jobs between allocations both appear in the denominator. The published cluster trace is what turns the single-job queue term into a distribution by job size: large gang jobs wait longest, and a scheduler that backfills small jobs into the gaps raises the cluster's sum without changing any single large job's goodput.

### Failure Injection and Reliability Testing <a id="fail-injection" name="fail-injection"></a>

The recovery machinery is tested with injected faults rather than with real failures, and the injections map one-to-one onto the failure classes of the taxonomy.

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

Each injection runs against a baseline of the same job and records four numbers: the time from the injection to the detection, the time from detection to full recovery, the lost GPU-seconds, and the category the ledger moves in. The test's value is the gap between the injected class and the monitor's claimed coverage: the flipped local gradient is the injection that the checksum misses and the norm monitor may or may not catch, and the recorded outcome is the evidence for the section's statement about silent corruption. The injections on a CI loopback run on gloo CPU ranks with the reference model; the node-level injections (partition, node kill, preemption) run on the committed GPU bundle; and no injection is run on a shared production allocation without a blast-radius bound. The notebook's four earlier injections of [Section 23.8](#sec_lm_distributed_profiling) are the performance-side counterparts of the same method.

### Throughput, Scale and the Learning-Rate Clock <a id="fail-clock" name="fail-clock"></a>

Elastic and replica-tolerant jobs change the number of optimizer steps per unit of training progress, and the schedule has to be keyed to a clock that the resizing does not change. The stable choice is the token count: the learning rate is a function of tokens seen, the data cursor advances by tokens, the evaluation cadence is counted in tokens, and the optimizer's step count is recorded in the checkpoint only for bookkeeping and schedules that genuinely depend on it. When the world size shrinks by half, the token throughput halves; the number of optimizer steps per token may stay the same (if the global batch stays fixed) or double (if the batch shrinks with the world and tokens per GPU stay constant). In both cases the model sees the same learning-rate curve against tokens, and the two policies differ only in the noise of their gradient estimates. A schedule keyed to optimizer steps instead would see the learning rate advance at a different pace per token after every resize, and the resumed run's trajectory would leave the reference's -- the scalar is small, the effect is not.

The batch arithmetic during a replica heal is the same question in miniature. With one group down, the step's tokens are $(G - 1)/G$ of the full batch; if gradients are averaged over the surviving tokens, the mean gradient is unbiased for the surviving batch and the model continues on the same token clock, with slightly larger variance per step. If the loss were normalized per replica rather than per token, the missing group would change the gradient's scale and the token-weighting rule of [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel) would be violated; the global-token denominator is what makes the surviving groups' average the right one. The optimizer's state is independent of the batch size, and Adam's per-parameter moments update from the averaged gradient as before; the critical-batch condition of [Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size) is what bounds the batch the survivors should accumulate, and a job that keeps the global batch fixed while halving the world runs at twice the tokens per GPU and may exceed the critical batch at the larger end. The notebook's elastic ledger reports tokens/second at each world size so that the timing and the learning-rate clock can be checked against the same token count.

### Elasticity in Practice <a id="fail-elastic" name="fail-elastic"></a>

An elastic job treats the world size as a variable. The launcher (`torchrun` with a
node range) runs a rendezvous service; when a node joins or leaves, a new
rendezvous forms a new world, and every process rebuilds its process groups,
reads the last checkpoint into the new mesh, and continues from the global
data cursor. Three costs follow. First, the checkpoint is resharded into the
new layout: a job resized from 16 GPUs to 12 reads the same manifest into a
mesh whose degrees no longer divide evenly, so one axis, usually the
data-parallel degree, absorbs the remainder, and the loader picks the largest
feasible configuration at the new size. Second, the process groups and the
plan of every collective are rebuilt and any captured CUDA graphs are
recaptured; the first step after a resize is slower than steady state by the
recapture and re-warm-up, and that time is charged to recovery. Third, the
throughput per step changes with the size, so the goodput ledger integrates
the time spent at each world size rather than multiplying by one step time;
the elastic run records the size at each step and sums the productive time per
size.

Elasticity pays when failures are frequent enough that waiting for a full
allocation costs more than running slower on the survivors. It does not change
the per-step efficiency of the smaller world, and a job resized many times in
a day pays the reconfiguration each time: the optimal policy compares the cost
of one more resize with the expected wait for a replacement, the same trade as
the hot-spare choice above.

A worked ledger for the resize makes the trade numeric. A 16-GPU job with the global batch of 2,097,152 tokens at the chapter's 200 TFLOP/s spends $6 P T / (N \eta F) = 32.2$ s per step at full size; at eight GPUs the same global batch takes 64.4 s (tokens per GPU double), while a weak-scaling batch of 1,048,576 tokens takes 32.2 s at the same tokens per GPU, so either policy halves the job's token throughput. With $W = 10^{10}$ tokens left, the full-size remaining time is $W / (2{,}097{,}152 / 32.2) = 1.54 \times 10^5$ s, 42.7 hours. Waiting for the replacement takes up to $w + 42.7$ h; proceeding immediately takes $85.4$ h if the smaller world really delivers half the throughput. The job should wait whenever $w \lt W(1/R\_8 - 1/R\_{16})$, which for a half-throughput resize is $w \lt 42.7$ h: it resizes only when the scheduler cannot say when a node will free or when a preemption notice forces it off its nodes. The threshold's size surprises readers who think of resizing as an emergency measure -- for a long remaining run, waiting for the replacement is almost always worth more than half throughput, and elasticity's value is concentrated in open-ended waits and forced preemptions. The smaller world's throughput is not always exactly half: fewer pipeline stages reduce the bubble and a smaller tensor degree may reduce the link ratio, so the measured $R\_8$ can be better than half of $R\_{16}$, which lowers the threshold; the ledger uses the measured throughputs at each size rather than the ideal half. The elastic run's ledger records the time at each world size and the tokens completed there, and the tokens per GPU-hour is the quantity the goodput formula divides the cluster's price by.

### Reliability at 100,000 GPUs: A Projection <a id="fail-projection" name="fail-projection"></a>

The scaling of the first subsection and the periodic terms of the last can be pushed to a 131,072-GPU job, the largest point the notebook prints, as a projection rather than a measurement. At the published rate the job sees $62.1$ failures per day, one every $23.2$ minutes; the median interval between failures is $M \ln 2 = 16.1$ minutes, so half of the gaps are shorter than a typical checkpoint interval. With an asynchronous save whose staging is hidden, $\delta = 10$ s gives $\tau^\ast = \sqrt{2 \times 10 \times 1392} = 167$ s and waste $\sqrt{2 \times 10/1392} = 12.0$ percent; with a synchronous save at $\delta = 60$ s the interval is $\sqrt{2 \times 60 \times 1392} = 409$ s and the waste is 29 percent. Checkpointing alone therefore costs twelve to thirty percent of the wall time at this scale before any restart, detection or rework is counted -- the regime where the checkpoint's own cost, not the machine learning, sets the cluster's efficiency, and where replica-level recovery, non-stop state and incremental saves are no longer optional.

The rework arithmetic puts the per-failure number in GPU-hours: a failure at a random time in the interval loses on average $\tau/2$ seconds of progress on every GPU, $131{,}072 \times 83.5 = 1.09 \times 10^7$ GPU-seconds $= 3{,}041$ GPU-hours per failure for the 167 s interval, and 62 failures per day is $1.89 \times 10^5$ GPU-hours per day against a capacity of $3.1 \times 10^6$ GPU-hours per day, 6.1 percent of the cluster before anything else. The storage side is the other projection: saving 98 GB every 167 s is 0.587 GB/s and 50.7 TB per day for this job, so a month of retained checkpoints at four copies is hundreds of terabytes and the tier's sustained bandwidth, not its latency, becomes the budget. The numbers are projections because a real 131,072-GPU job would not use FSDP over all ranks -- the gather threshold of [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) forbids tokens per GPU in the single digits -- and because the failure rate of a future hardware generation is not the published one; the section prints the table to show the direction of the terms, with each row marked as measured or projected.

The projection also shows which term a future system changes first. The rework term is linear in $M$ and in $N$ and quadratic in nothing: it falls with any scheme that shrinks the lost progress, whether a shorter interval (paid in stalls), replica recovery, or a peer-memory state kept on the survivors. The stall term falls only with $\delta$ -- the asynchronous save, the spool, the host-resident optimizer state -- and the detection term falls with heartbeats and side-channel monitors. A system that halved the failure rate and a system that halved the checkpoint stall each improve the goodput by the same first-order amount at this scale, and the cost of the two levers is where the cluster's design decision lies.

### A Long-Run Checklist <a id="fail-checklist" name="fail-checklist"></a>

The section's mechanisms are many small ones, and a long run's pre-flight gate is their checklist.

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

The first four checks run in the job's first minute and catch the mistakes that would otherwise waste an allocation; the middle three calibrate the cost model and the trace baseline against which later anomalies are read; the last three are rehearsals and budgets that turn the formulas into an operating point. A run that passes the gate has a measured baseline, a tested restart and a declared goodput target; a run that skips a row is relying on the failure not happening, which the scaling table says is a poor bet above a few thousand GPUs. The assignment A6b at the end of this section rehearses the checkpoint, simulator and kill-and-resume rows, and the exercises below add the failure-rate and ledger rows.

### Queueing, Gang Scheduling and the Cluster Ledger <a id="fail-queue" name="fail-queue"></a>

Queueing is measured rather than derived from a formula, because gang scheduling's wait depends on the whole job mix. The public cluster trace gives each job's GPU count, arrival time, start time and end time; the queue delay is start minus arrival; the cluster-hour ledger sums each job's wall time times its GPUs over all jobs and partitions the sum by job size. Two regularities the notebook checks are the ones the scheduling policy turns on. The mean wait rises sharply with job size, because a gang job of thousands of GPUs waits for a moment at which thousands are free simultaneously. And the GPUs a waiting job is not using are not idle capacity in the cluster's sense: they are free, and the scheduler may backfill small jobs into them while the large job waits. The queue delay of a large job is therefore not the cluster's idle time, and the two quantities must be reported separately; a cluster can be fully busy with small jobs while its large jobs wait for days.

The aggregate ledger can be computed two ways that should agree: the sum of the jobs' productive GPU-hours divided by the total capacity-hours of the period, or the sum over jobs of their allocated goodput weighted by allocation size, added to the idle capacity between jobs. The difference between the two is the stranded capacity -- the free GPUs that no job used during the period -- and the notebook reports it as the last column of the cluster ledger. Priority and backfill scheduling raise the aggregate by filling small jobs into a large job's wait without delaying the large job's start; the FIFO-versus-priority simulation on the trace sample quantifies the effect for the sampled jobs, and the general statement is a scheduling-policy question rather than a reliability formula. Preemption enters the same ledger from the other side: a preempted job's progress is counted as rework, and the scheduler gains capacity that would otherwise be allocated to the preempted job; the exchange is the price discount of the preemptible tier against the rework the preemption causes. The cluster ledger's purpose in the book is the connection to [Section 22.8](06_hardware.md#sec_lm_energy_cost), where the cost per token divides the GPU-hour price by the goodput; a cluster-hour ledger that omits the queue term or the stranded capacity understates the real cost by the terms that dominate at scale.

### Measuring a Failure's Cost from the Traces <a id="fail-cost-trace" name="fail-cost-trace"></a>

A failure's cost is measured from the rank logs' timestamps and the checkpoint records. Let $s\_c$ be the step index of the last committed checkpoint before the failure, $s\_f$ the step at which the failure occurred, $t\_{\text{det}}$ the detection delay, $R$ the restart time from the earlier subsection and $T\_{\text{step}}$ the step time; the lost GPU-seconds of the event are approximately

$$\text{lost} = N\left[T\_{\text{step}}(s\_f - s\_c) + t\_{\text{det}} + R\right],$$

where the first term is the rework of the steps since the last checkpoint, the second the detection delay, and the third the restart. A worked event: 16,384 GPUs, a step of 0.5 s, a failure 500 s after the last save (1,000 steps reworked), a 30 s detection and a 600 s restart give $16{,}384 \times (500 + 30 + 600) = 1.85 \times 10^7$ GPU-seconds, 5,145 GPU-hours for one event; at $M = 3.09$ h, 7.76 events per day cost about 40,000 GPU-hours per day, 10.1 percent of the job's 16,384 × 24 = 393,216 GPU-hours per day. The numbers are the ledger's failure terms in GPU-hours, and the trace decomposition shows which of the three terms a change affects: a faster heartbeat changes only the 30 s term; a shorter interval changes the 500 s term; a hot spare changes the 600 s term. A failure cost measured only as "one failure took three hours" cannot tell these apart, which is why the notebook's event parser keeps the three columns separate and prints the median and worst event of the run.

### What the Notebook Measures <a id="fail-notebook" name="fail-notebook"></a>

The notebook asks how much of a run survives failures under restart from a
checkpoint and under replica-level recovery, and whether the ledger of the
book's committed multi-node runs accounts for their wall time. The T0 part fits
rates and Garwood intervals from the transcribed tables (`lm-failure-tables`:
the Llama 3 interruption table with its percentage discrepancy noted, the two
research-cluster rates and the OPT-175B counts) and reproduces the published
projections at 16,384 and 131,072 GPUs. A 30-day Monte Carlo at 64 to 131,072
GPUs then compares restart from a checkpoint, with the two deltas of [Section 23.9](#sec_lm_checkpoints), against
replica recovery with the heal time from the hardware chapter's bandwidths, and
plots the waste curves against GPU count.

The T3 part is the replica demonstration with torchft: two replica groups of
four GPUs on the twelve-layer shape, one rank killed at step 100, the survivors
continuing in the rank logs while the replacement heals. Its lost GPU-seconds
are compared with the restart run of [Section 23.9](#sec_lm_checkpoints); the demonstration is optional and is
kept as a committed timeline if torchft cannot be installed. A second
injection flips a bit in one replica's stored optimizer moment, which
`d2l.replica_checksum` catches at the next check, and flips a bit in a local
gradient before the all-reduce, which the checksum does not catch and which
shows only as a gradient-norm outlier on the offending rank. The ledger and
cluster-trace cells run at T0; the trace cell samples the public trace with a
committed extraction script and simulates FIFO against priority gang
scheduling on that sample. The reduced T1 configuration runs torchft on
$2 \times 2$ gloo CPU ranks with the reference model, with the committed
timeline as its fallback, and every T0 cell as it is.

The claims that survive the noise are four: the Monte Carlo matches the closed
form within 1% at small $\lambda \tau$; replica recovery turns a failure's cost
from the rework of every GPU into the heal of one group, orders of magnitude
apart at scale with the number printed; the ledger's residual is under 5% of
wall time; and the checksum catches the stored-state corruption and misses the
pre-reduce one, as the gradient argument says it must.

The interval estimates and the ledger's inputs are computed from the transcribed tables rather than typed as constants: the rate cell reads the counts, computes the point rate and the Garwood interval with the chi-square quantiles, and prints the six-row scaling table at the rates named; the gap cell fits the Weibull shape and the negative-binomial dispersion beside the Poisson fit and marks where the exponential assumption is unsupported. The 30-day Monte Carlo runs each policy at the two deltas with the same seed set, and the closed form is compared at small $\lambda \tau$ where the first-order expansion is valid, with the large-$\lambda\tau$ rows labelled as Monte Carlo only. The kill and fault-injection cells follow the injection table: the wall time from the injection to the recovery is split into detection and recovery columns from the rank log's timestamps, and the lost GPU-seconds are compared with the failure-class formula. The ledger's residual is computed from the committed run's own wall time and not from the model's prediction; the evaluation and logging lines are in $T\_{\text{other}}$ and reported separately so that a residual near the 5 percent limit can be read against them.

<a id="sec_lm_a6b" name="sec_lm_a6b"></a>The chapter's assignment A6b lives at
the end of this section: assemble the tensor-parallel and pipeline-parallel
blocks of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) and [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel) and verify them against a single GPU, build a schedule
simulator within ten percent of a measured bubble, and kill and resume a run
across a change of world size as in 6.9.

<!-- Figure slot: fig_lm_par_failure_ladder: time between failures against GPU count for the three rates, with the published points. -->
<!-- Figure slot: fig_lm_par_recovery_schemes: restart, replica healing and elastic resizing on one timeline. -->
<!-- Figure slot: fig_lm_par_goodput_ledger: where a cluster-hour went, for the committed runs. -->

### Summary <a id="summary-10" name="summary-10"></a>

- Failures are Poisson events over an exposure: with $c$ events in $T$
  node-days the rate is $c/T$ with a Garwood interval, and the published
  Llama 3 rate is 3.79 per thousand node-days; a job's time between failures is
  $1/(N r\_{\text{node}})$, 3.09 hours at 16,384 GPUs.
- Detection uses collective timeouts, launch health checks and straggler
  monitors; replica checksums catch corrupted stored state at the next check
  but not a corrupted pre-all-reduce gradient, which is averaged into every
  replica and shows only as a gradient-norm outlier.
- Restart from checkpoint costs $\tau/2 + R$ per GPU and gives training-time
  fraction $1 - \delta/\tau - (\tau/2 + R)/M$; hot spares, elastic world size
  with a global cursor, pipeline templates and preemptible training shorten
  the restart.
- Replica-group tolerance lets the other groups continue while one heals from a
  peer, at a cost of $T\_{\text{heal}}/(G M)$ with
  $T\_{\text{heal}} = S\_{\text{rg}}/\beta$; $G = 8$ and a 16 GB shard over
  25 GB/s heal in under a second.
- Goodput is productive step time over wall time, a ledger of checkpoint
  stalls, rework and restart, jitter and stragglers, and queueing; the
  first-order form is
  $g = (1 - \delta/\tau)(1 - \lambda(R + \tau/2))$.
- The notebook fits the rates and Garwood intervals, runs a 30-day Monte Carlo
  from 64 to 131,072 GPUs, demonstrates replica recovery with torchft, and
  closes the ledger within 5% of wall time.
- The 3.79-per-thousand-node-day rate gives mean times to failure of 792 h at 64 GPUs, 49.5 h at 1,024 and 3.09 h at 16,384; the Poisson assumptions fail on persistent defects and rack-level common causes, which the two-class hazard and the rack-rate formula $N r\_{\text{ind}} + R r\_{\text{rack}}$ capture, and Weibull shape distinguishes wear-in from wear-out.
- The timeout optimum balances $N T\_t p\_{\text{hang}}$ against the false-kill tail $c\_{\text{fp}} P(t \gt T\_t)$; heartbeats, NVML/Xid monitors, per-rank gradient-norm z-scores and checkpoint checksums each cover a named failure class, with a low-order bit flip in a local gradient escaping every one of them.
- The restart cost $R$ sums detection, allocation, process-group setup, load and re-warmup; replica recovery is a quorum overlay whose gradient reduction keeps token-weighted normalization and whose heal copy costs $S\_{\text{rg}}/\beta$; elastic resizing trades a smaller world for waiting, resharding the checkpoint and recapturing graphs, with token-counted schedules keeping the learning rate stable.
- The ledger's worked 16,384-GPU rows give 75 percent wall-time goodput for the asynchronous save against 70 percent for the synchronous one; the injection table maps each fault class to its detection and recovery test.
- Queueing is not cluster idle time: the GPUs a waiting gang job is not using may be backfilled, so the cluster ledger reports the queue term and the stranded capacity separately; the aggregate is productive GPU-hours over capacity-hours.
- A failure's lost time decomposes from the logs as $N[T\_{\text{step}}(s\_f - s\_c) + t\_{\text{det}} + R]$; at 16,384 GPUs and a 0.5 s step a 500 s rework, 30 s detection and 600 s restart cost 5,145 GPU-hours, and 7.76 failures per day are about 10 percent of the job's GPU-hours.
- At 131,072 GPUs the projected failure mean is 23 minutes and the median gap 16 minutes; the asynchronous interval is 167 s with 12 percent waste and the synchronous 409 s with 29 percent, before rework, detection and storage costs.

### Exercises <a id="exercises-10" name="exercises-10"></a>

1. **(derive) The Garwood interval.** Compute the 95% Garwood interval for 419
   events in 110,592 node-days and compare it with the point rate 3.79 per
   thousand node-days; state how the interval widens when the exposure halves.
1. **(derive) Where replica recovery stops winning.** Derive the heal time at
   which replica recovery stops beating restart for $G = 8$, and the shard size
   at which a 25 GB/s link reaches it.
1. **(measure) Checksum detection delay.** Measure the detection delay of
   `d2l.replica_checksum` for a flipped bit at different significance levels
   and checkpoint periods.
1. **(measure) Queueing by job size.** Measure the queueing delay by job size
   in the public cluster trace and compare the delay of large jobs with the
   small ones.
1. **(check) The launch probability at scale.** Check that launching 4,096
   nodes when each node is unhealthy with probability $q = 0.1\\%$ succeeds
   with probability $(1 - q)^N$ from [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs), and state how many retries or
   exclusions make the first launch likely.
1. **(open) A failure budget.** For a 100,000-GPU run, choose the checkpoint
   interval, the number of spares and the checksum period that reach 90%
   goodput, and defend each number from the formulas above.
1. **(derive) The failure-rate scaling table.** From the rate 3.79 per thousand node-days, reproduce the six-row table of failures per day and mean time to failure, compute the 95% Garwood interval for the 419-event count, and state the GPU count at which the mean time to failure falls below a 10-minute restart.
1. **(derive) Correlated rack failures.** A job spans 512 racks of 32 nodes each; nodes fail independently at one per thousand node-hours and racks at one per $10^5$ rack-hours. Compute the job's failure rate under independent and common-cause models and the fraction of failures that take more than one node.
1. **(measure) Timeout optimization.** From the rank logs' step-time distribution of a committed run, evaluate $N T\_t p\_{\text{hang}} + c\_{\text{fp}} P(t \gt T\_t)$ for several timeouts, choose the optimum, and compare it with the two-to-four-times rule.
1. **(derive) Elastic sizing threshold.** A job has 10,000 tokens of work left, runs at 400 tokens per second at full size and can continue at half that rate if it resizes now; a replacement node arrives after a wait $w$ that is uniform on [0, 600] s. Derive the threshold wait below which waiting is better, and its probability under the uniform wait.
1. **(measure) The ledger's residual.** Close the ledger for a committed run of your choice from its wall time, checkpoint records, rank logs and failure times, and attribute $T\_{\text{other}}$; if the residual exceeds 5%, name the unlogged category.
1. **(open) A replica quorum failure.** Take the torchft replica demonstration and kill two replica groups at once; record whether the quorum survives, the job's behaviour, and how many groups the configuration could lose before progress stops.
1. **(derive) Queueing and stranded capacity.** For a trace period with 1,000 jobs, total capacity 100,000 GPU-hours, sum of job GPU-times 82,000 GPU-hours and sum of productive goodput-weighted allocation 71,000 GPU-hours, compute the allocated goodput, the stranded capacity and the cluster aggregate, and say which scheduling change moves each term.
1. **(derive) A failure event's columns.** A 4,096-GPU job at 0.2 s steps fails 300 s after its last save with a 20 s detection, a 240 s restart and a 120 s re-warmup. Compute the lost GPU-hours decomposed by column and the fraction of the day's capacity if $M = 12$ hours.
1. **(derive) The 131,072-GPU projection.** Reproduce the projection's interval, waste, rework GPU-hours and storage rate for $\delta = 10$ s and $\delta = 60$ s, and state which term would have to halve to bring the wall-time checkpoint waste under five percent.
