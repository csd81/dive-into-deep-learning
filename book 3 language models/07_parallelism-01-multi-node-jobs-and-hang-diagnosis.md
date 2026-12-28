# Parallelism Beyond One Node — Part 1 of 4

Part 1 of 4 of [Parallelism Beyond One Node](07_parallelism.md).

## Multi-Node Jobs and Hang Diagnosis <a id="sec_lm_multinode_jobs" name="sec_lm_multinode_jobs"></a>

The recipe of [Section 13.6](05_computational-performance.md#sec_multi_gpu_concise) began with `torchrun --standalone --nproc_per_node=4 train.py` on one machine. Run it on two machines, four GPUs each, and both terminals show a healthy loss: each process sees a four-rank world, every collective has four participants, and the eight GPUs are busy, yet no gradient, parameter or byte crossed between the machines — two independent experiments share a name.

A second failure is subtler: one worker issues the all-reduce of the last block before that of the first. If both buffers have the same count and dtype, the job finishes silently with gradients averaged with the wrong partners; if the counts differ, every rank blocks in its second collective until the process-group timeout. A job across machines is a set of processes that must agree on ranks, groups and collective order, and a disagreement hangs rather than fails. This section builds rendezvous, device meshes and rank-tagged logs, then derives how agreement fails and reads the tools that name the culprit: the NCCL flight recorder and the transport header printed by `NCCL_DEBUG=INFO`. DDP, bucketing and the ring all-reduce were taught in [Section 13.6](05_computational-performance.md#sec_multi_gpu_concise) and [Section 13.5](05_computational-performance.md#sec_multi_gpu) and are not repeated.

### Two Nodes, Two Jobs <a id="two-nodes-two-jobs" name="two-nodes-two-jobs"></a>

`torchrun --standalone --nproc_per_node=4` starts a local rendezvous server, launches four workers, and assigns global ranks among four and local ranks among the four GPUs. `--standalone` is shorthand for `--nnodes=1` with a `localhost` endpoint: a promise that this node is the whole job. On a second node the promise is made twice; node 0's rendezvous serves ranks 0–3 and node 1's a separate rendezvous also for ranks 0–3. Step time, loss curve, memory and utilization all look like the four-GPU run; the discrepancies are `dist.get_world_size()` printing 4 while eight GPUs are in use, and one distinct hostname instead of two.

A collective is matched by its position in the sequence issued on a communicator, not by call site. If rank 0 all-reduces block 0 then block 1 while rank 1 issues the opposite order with identical shapes, both first collectives match and both second collectives match; the job completes with wrong sums and no error. Change one buffer's count and the swap hangs, each rank waiting for a partner that reaches the collective only later. A launch bug and an order bug are two ends of one requirement: every rank holds the same picture of the job.

Three things must agree: identity and membership (world size, rank, machine, process group), structure (which ranks share a mesh axis and which collectives they issue), and history (the ordered sequence of collectives per communicator). Rendezvous makes membership true by construction; device meshes make structure explicit; rank logs make history visible; the flight recorder and transport header diagnose breaks.

### Rendezvous: Launching One Job on Several Machines <a id="rendezvous" name="rendezvous"></a>

Every worker must contact the same rendezvous endpoint, and every node must be told which node it is. With `torchrun`, on node 0:

```bash
torchrun --nnodes 2 --node_rank 0 --nproc_per_node 4 \
    --rdzv_backend c10d --rdzv_endpoint 10.0.0.10:29500 \
    train.py --steps 50
```

Node 1 runs the same command with `--node_rank 1` and the same endpoint. `--nnodes` is the machine count, `--node_rank` this machine's index, `--nproc_per_node` the workers per machine, and `--rdzv_endpoint` the store's address and port, reachable from every node and free on the host that owns it. A wrong `--nnodes` waits for a worker that never comes; a duplicate `--node_rank` registers colliding workers; both yield a launcher error or a hang in the first collective, never a wrong answer.

The fixed form starts only when exactly that many nodes have appeared. The elastic form `--nnodes 2:4 --rdzv_id job42` admits 2–4 nodes, starts at two, admits later joiners as a larger world, and lets a restarted node rejoin under the same id; `--rdzv_conf timeout=60` bounds the rendezvous wait, and `--max_restarts` bounds local worker restarts. Two jobs sharing a store need different `rdzv_id` values or they merge into one world. An elastic world size is a fact of each launch: workers read `WORLD_SIZE` and `RANK` and derive every mesh from them, which is what lets [Section 23.10](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_long_runs) resume at a different world size.

The c10d backend keeps a small key-value store named by the endpoint. Each node's agent registers with `--node_rank`, reads the registered set to compute the launch's world size and rank offsets, starts `--nproc_per_node` workers, and writes `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `LOCAL_WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT` into their environments. The store is a coordination point, not a data path: its host need not be fast.

| launch form | who assigns ranks | world-size change | typical use |
|---|---|---|---|
| `torchrun --standalone` | local launcher, one node | none | notebook, single node |
| `torchrun --nnodes N --node_rank i --rdzv_endpoint` | rendezvous store | fixed | batch job, fixed allocation |
| `torchrun --nnodes N --rdzv_id ... --rdzv_endpoint` (elastic range) | rendezvous store, per launch | between restarts | preemptible or elastic jobs |
| SLURM `srun` with `SLURM_PROCID` | scheduler | fixed within allocation | cluster batch script |

`LOCAL_RANK` is also the device ordinal. A worker must call `torch.cuda.set_device(local_rank)` before any collective, or every rank may bind GPU 0 and fail with a device conflict or exhaust memory. `WORLD_SIZE` and `RANK` are consumed by `init_process_group` and by every mesh, so a mismatch fails at the first collective. On SLURM, `SLURM_LOCALID` numbers tasks within a node in placement order, which matches GPU numbering on a homogeneous node but is not guaranteed; the robust script checks that the visible device count equals `SLURM_NTASKS_PER_NODE` rather than trusting the ordinal. The static form instead sets `MASTER_ADDR` and `MASTER_PORT` on every node and calls `dist.init_process_group("nccl")`, which reads `env://` by default.

Workers receive five variables:

| variable | meaning |
|---|---|
| `RANK` | global rank in $0 \ldots \text{world\\_size} - 1$ |
| `LOCAL_RANK` | index among the workers on this node, also the GPU index to select |
| `WORLD_SIZE` | total number of workers in the job |
| `LOCAL_WORLD_SIZE` | number of workers on this node |
| `MASTER_ADDR`, `MASTER_PORT` | address of the rendezvous or the static master |

The script chooses the backend: `nccl` for GPU collectives, `gloo` for CPU collectives and loopback tests. The smallest complete worker is:

```python
import os
import torch
import torch.distributed as dist

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl")
print(f"rank {dist.get_rank()} of {dist.get_world_size()} "
      f"(local {local_rank}) on {os.uname().nodename}", flush=True)
dist.destroy_process_group()
```

Launched as above it prints ranks 0–3 on node 0 and 4–7 on node 1, with local ranks 0–3 on both — a first diagnostic that maps rank to host.

SLURM starts the same job in one of two ways. One `torchrun` per node inside a batch script uses `srun torchrun --nnodes="$SLURM_NNODES" --node_rank="$SLURM_NODEID" --nproc_per_node=4 --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" train.py`, with the master from `scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1`. Or SLURM starts one process per GPU with `--ntasks-per-node=4 --gpus-per-task=1`, and the script sets `RANK="$SLURM_PROCID"`, `LOCAL_RANK="$SLURM_LOCALID"`, `WORLD_SIZE="$SLURM_NTASKS"` before `init_process_group("nccl")`. Mixing the two — four SLURM tasks per node each running `torchrun --nproc_per_node=4` — starts sixteen workers in four worlds, the `--standalone` mistake in scheduler clothing.

The book wraps the local, `ssh`, `slurm` and `loopback` forms in one launcher:

```python
res = d2l.launch(TRAIN_SCRIPT, nodes=2, gpus_per_node=4,
                 env={"NCCL_DEBUG": "INFO"}, tag="two-node")
res.raise_for_status()                 # raise if any rank exited nonzero
print(res.rank0_stdout())              # node 0, rank 0
logs = res.logs(align=True)            # parsed rank-tagged records, clocks aligned
info = res.nccl_info()                 # transport summary from the NCCL header
```

### Device Meshes and Node Locality <a id="device-meshes" name="device-meshes"></a>

Rendezvous gives every worker a global rank; the strategies want finer groups: data parallelism groups ranks sharing a replica, tensor parallelism groups holding pieces of one matrix, pipeline parallelism groups ordered by stage. A device mesh names these groups on axes of a shaped grid.

`init_device_mesh(device_type, mesh_shape, mesh_dim_names=...)` lays global ranks over a row-major array. With sixteen ranks on two nodes of eight GPUs, the call

```python
mesh = init_device_mesh("cuda", (2, 8), mesh_dim_names=("dp", "tp"))
```

assigns rank $r$ the coordinates $(\lfloor r/8 \rfloor, r \bmod 8)$: `dp` has size 2 and stride 8, `tp` size 8 and stride 1. The group along `tp` at dp=0 is ranks 0–7, at dp=1 ranks 8–15; along `dp` at tp=j it is ranks $\\{j, 8 + j\\}$. `mesh["dp"]` is the submesh, `mesh.get_group("dp")` the process group, `dist.get_process_group_ranks(group)` lists its ranks. Later sections pass these submeshes to `fully_shard`, `parallelize_module` and the pipeline schedule.

Whether a group stays inside one node decides its links. Ranks run over nodes first, so a group is intra-node when all ranks fall in one block of `gpus_per_node` consecutive ranks. In a row-major mesh of shape $(d\_1, \ldots, d\_k)$, axis $a$ has stride $s\_a = d\_{a+1} \cdots d\_k$ and its members differ by multiples of $s\_a$; the span is at most $d\_a s\_a - 1$, so $d\_a s\_a \le \text{gpus\\_per\\_node}$ is necessary but not sufficient, since a group can start near the end of a node's block and cross the boundary. The exact test checks whether all member ranks share a host. On three nodes of eight GPUs, a $(4, 3, 2)$ mesh has middle-axis size 3 and stride 2, product 6 ≤ 8, yet the group at outer coordinate 1, inner 0 is ranks 6, 8, 10, crossing between 7 and 8. On two nodes of eight GPUs, a $(2, 8)$ mesh has `dp` groups crossing hosts and `tp` groups inside one host; a $(4, 4)$ mesh keeps contiguous `tp` groups inside a node while `dp` crosses; swapping to $(8, 2)$ makes the first-axis groups cross too.

The layout rule gives each strategy the axis whose locality its traffic needs: tensor parallelism exchanges activation-sized tensors each layer, so its groups stay on the NVLink switch; data parallelism exchanges one gradient-sized tensor per step and can cross nodes; context parallelism exchanges key/value blocks around a ring, so it stays inside a node when the sequence fits and crosses nodes when not; pipeline stages are point-to-point and prefer adjacent nodes. [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) turns these preferences into a cost model.

The mesh and gathered hostnames check each other at startup:

```python
import socket
import torch.distributed as dist

hosts = [None] * dist.get_world_size()
dist.all_gather_object(hosts, socket.gethostname())
for name in ("dp", "tp"):
    ranks = dist.get_process_group_ranks(mesh.get_group(name))
    inside = len({hosts[r] for r in ranks}) == 1
    print(name, ranks[:4], "intra-node:", inside)
```

For $(2, 8)$ the first four ranks of a `dp` group span two hostnames and the `tp` group has one. The check catches the most common configuration mistake: a mesh designed for a different GPUs-per-node count than the scheduler assigned. A group crossing hosts still works but uses the network, at the link-time ratio of [Chapter 22](06_hardware.md#chap_lm_hardware).

### Rank-Tagged Logs and Clock Alignment <a id="rank-logs" name="rank-logs"></a>

Reading eight terminals in arrival order loses an hour; the book's workers and launcher share one log format. `d2l.rank_log(event, **fields)` appends a JSON object per line to the calling rank's file. Each record contains rank, local rank, node rank, hostname, event, step, `t_wall` (`time.time()`) and `t_mono` (`time.perf_counter()`), plus event fields such as `dur_ms`, `bytes`, sequence number or shape. One writer per file keeps appends atomic; `d2l.read_rank_logs` discards a partial last line.

`LaunchResult.logs(align=True)` parses and checks the logs before any timing is believed: (1) distinct ranks equal the requested world size, forming $0 \ldots \text{world\\_size}-1$ with no duplicates or gaps; (2) hosts match the allocation and rank $r$ lives on node $\lfloor r / \text{gpus\\_per\\_node} \rfloor$ with local rank $r \bmod \text{gpus\\_per\\_node}$; (3) gathered hostnames match the allocation and each `LOCAL_RANK` appears once per host; (4) every rank reported the same world size and group membership. A job failing any check has produced meaningless timings.

The two clocks answer different questions. A `t_mono` duration is trustworthy — it cannot jump with wall-clock adjustments and runs at the crystal's rate — but comparing `t_mono` across nodes is meaningless because origins differ. Wall clocks are comparable but disciplined by slews and steps, so nodes can disagree by milliseconds. Raw timestamps therefore produce fake stragglers: an origin 40 ms later makes a rank look 40 ms ahead at every line.

Alignment ties the clocks with a synchronization event: at startup and every few minutes, all ranks barrier on a small side communicator and record both timestamps. Let $M\_r, W\_r$ be rank $r$'s monotonic and wall times at the event, with rank 0 as reference:

$$\hat{o}\_r = \mathrm{median}\_{\text{sync}} \left( M\_r - M\_0 \right), \qquad \hat{o}\_0 = 0,$$

and later timestamps are reported as $t\_{\text{mono}} - \hat{o}\_r$ in rank 0's frame. The median over events ignores one slow barrier; the error is the spread of arrival times, microseconds to milliseconds. Since crystals drift, long runs re-synchronize; $W\_r - W\_0$ is reported beside the offset to expose stepped wall clocks.

Drift makes the interval computable. With frequency errors $\rho\_r, \rho\_0$ in ppm, clocks drift apart at at most $(\rho\_r + \rho\_0)$ microseconds per second: 50 ppm parts drift $100\\,\mu\text{s}$ per second, 6 ms per minute and 360 ms per hour. After an interval $\Delta t$,

$$|\text{error}(t)| \le \epsilon\_{\text{sync}} + (\rho\_r + \rho\_0)\Delta t,$$

so 10 ms accuracy with 50 ppm crystals requires re-synchronizing every $10\\,\text{ms} / 100\\,\mu\text{s\\,s}^{-1} = 100$ s. Five-minute synchronization drifts 30 ms; ten seconds drifts 1 ms but pays a barrier thirteen times a minute. Synchronize at startup and at an interval from the bound, logging the residual $W\_r - W\_0$.

Three logging rules make the table usable: every record carries rank and event; a duration lives in one record's `dur_ms`; raw wall and monotonic timestamps are stored and `t_aligned` is derived, so better estimates never require rerunning the job. A record:

```json
{"rank": 5, "local_rank": 1, "node_rank": 0, "host": "node-a",
 "event": "all_gather", "step": 17, "group": "dp",
 "t_wall": 1798734712.418, "t_mono": 80412.117,
 "t_aligned": 80412.097, "dur_ms": 1.34, "bytes": 402653184}
```

Fields are additive; `t_aligned` is computed at read time and is the only timestamp for cross-rank comparison. Reading `t_wall` directly in a query is the most common source of a fake straggler. Alignment does not remove a straggler; it makes it visible. The next question — slow rank or stuck collective — belongs to the collective.

### Collectives Match by Sequence Number <a id="collective-order" name="collective-order"></a>

A collective call names a tensor, an operation and a process group, not a call site or the peer's tensor. On one process group each rank numbers its collectives as issued, and NCCL matches the $i$-th collective of one rank with the $i$-th of every other rank in the group. This one rule explains silent corruption, hangs, and how the flight recorder names a culprit.

Let rank $r$ issue sequence $S\_r = [(\text{op}\_i, \text{count}\_i, \text{dtype}\_i)]$ on one communicator. Three cases: if all sequences have the same length and matching triples at every index but buffers mean different things, every collective completes with the matched buffers' values — silently wrong, with no rank able to tell. If sequences have equal length but differ at some index in `op` or `count`, that collective waits for a partner issuing something else, ending in an error or a hang until timeout. If lengths differ, some rank enters a collective with no partner, or reaches group teardown, and hangs or errors at the first unmatched index.

The smallest case: rank 0 all-reduces $A=1$ then $B=10$; rank 1 all-reduces $B=10$ then $A=1$, all float32 scalars. Both triples agree at both indices. The first collective returns 11 on both ranks; the second returns 11 again. Rank 0's $A$ should be 2 and its $B$ 20, yet both ranks hold a perfect pair of wrong numbers.

| index | rank 0 buffer | rank 1 buffer | result on both ranks |
|---|---|---|---|
| 0 | $A = 1$ | $B = 10$ | matched pair sums to 11 |
| 1 | $B = 10$ | $A = 1$ | matched pair sums to 11 |

Two consequences: a conditional that adds one collective on some ranks shifts the sequence for every later collective there, even if the branch is not about communication; and process groups have separate counters, so creating groups in different orders creates mismatches no single sequence shows. Defense is structural: create every group in the same order on every rank, keep one communicating thread per group or separate groups per stream, and make collective sequence depend only on shapes and configuration, never on data-dependent branches. The notebook reproduces both versions: equal counts print 11, unequal counts hang until timeout.

Two further cases: (1) Membership. A communicator's membership is fixed at group creation; ranks creating a group over different lists create communicators that never hear each other. `dist.new_group` must be called by every rank in the default group with the same `ranks` list in the same order, even non-members, whose participation keeps the creation handshake consistent. Creation order matters like collective order. `use_local_synchronization=True` and `device_id` relax parts of the handshake but not agreement on group identity. (2) Barriers. `dist.barrier()` is a collective (an all-reduce on a small tensor) and consumes a sequence slot; skipping one in a branch, or calling it on the default group where peers call it on `dp`, shifts later collectives. The same holds for collectives inside `torch.distributed.checkpoint`, sharded-optimizer `all_gather_into_tensor`, and library helpers. Treat every distributed-library call as a collective for ordering: same count, communicator and order on every rank.

Async collectives enqueue at the call, in sequence; `wait()` waits for the device operation, so the sequence position is the call's, not the wait's. Enqueue on one stream per process group, or give streams distinct process groups. Point-to-point is the exception: `isend`/`irecv` match by source, destination and tag within the group, not sequence number.

### Hang Diagnosis: Timeouts, the Flight Recorder and the Transport Header <a id="hang-diagnosis" name="hang-diagnosis"></a>

A hang is the default failure of a mismatched collective, so decide how long to wait. `dist.init_process_group` takes a timeout, defaulting to ten minutes for NCCL; hang tests set it to sixty seconds. The watchdog raises when a collective has been outstanding too long, and with `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` aborts the process instead of only logging. Set the process-group timeout shorter than the cluster's own kill limit.

The watchdog's error does not name the wrong rank; the flight recorder does. Each process keeps a ring buffer of recent collectives and dumps it on timeout to a shared directory:

```python
import os
os.environ["TORCH_NCCL_TRACE_BUFFER_SIZE"] = "1048576"   # entries in the ring
os.environ["TORCH_NCCL_DUMP_ON_TIMEOUT"] = "1"
os.environ["TORCH_FR_DUMP_TEMP_FILE"] = f"{run_dir}/fr_%h_%p.dump"
os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
```

Names have changed between releases (older versions used `TORCH_NCCL_DEBUG_INFO_TEMP_FILE`); `d2l.launch` sets whichever spelling the installed version reads. The recorder is also available on demand through `torch.distributed.flight_recorder`.

Each entry describes one collective: process group, sequence number, op, count, dtype, input/output shapes, peer ranks, state (completed, pending or in progress), and, when collected, Python and C++ stack traces with file and line. Reading a dump is the sequence rule applied to data: group entries by process group and sequence number and compare $(\text{op}, \text{count}, \text{dtype})$ across ranks; the first index where they disagree names the offending ranks, and the stack names the call site. A missing rank skipped the collective; a differing count issued a different shape.

| rank | seq | op | count | dtype | state |
|---|---|---|---|---|---|
| 0 | 142 | all_reduce | 8192 | bf16 | pending |
| 1 | 142 | all_reduce | 8192 | bf16 | pending |
| 2 | 142 | all_reduce | 4096 | bf16 | pending |
| 3 | 142 | all_reduce | 8192 | bf16 | pending |

Rank 2 is the one to read first: its 142nd collective carries half the elements. If every rank agrees at the highest sequence number, look at the previous index or at ranks that already died; the recorder sees only issued collectives.

The transport header from `NCCL_DEBUG=INFO` answers whether collectives use the intended links. Among initialization text NCCL prints each communicator's header, including one line per channel naming the path between consecutive ranks: `P2P/IPC` or `NVLink` inside a node, `NET/IB/...` over InfiniBand, `NET/Socket` when traffic falls back to TCP. `d2l.launch` captures the header and `result.nccl_info()` summarizes intra-node, InfiniBand and socket paths plus ring and tree sizes. A tensor-parallel group showing sockets has been placed across nodes or lacks peer-to-peer access; a data-parallel group showing sockets instead of InfiniBand runs over Ethernet without RDMA and will be slow but not hang. Leave `NCCL_DEBUG=INFO` off in production; capture it on reference runs and surprising ones.

The tools answer distinct questions in diagnostic order: launch logs — who is in the job and on which host; rank logs — how far each rank got; flight recorder — which ranks disagree about a collective; transport header — whether matching collectives use the assumed links; stack traces — where a rank waits. Starting from stack traces of thirty processes sees every rank in `recv` or `cudaDeviceSynchronize` and learns nothing; starting from launch logs finds the rank whose step counter is one behind in seconds.

`TORCH_DISTRIBUTED_DEBUG=DETAIL` prints each collective with sequence number and group on every rank, a textual flight recorder for cheap reruns. NCCL logging is controlled by `NCCL_DEBUG` (`WARN`, `INFO`, `TRACE`) and narrowed by `NCCL_DEBUG_SUBSYS` (`INIT`, `NET`, `COLL`, `P2P`, `SHM`, `ENV`, `ALL`); transport is steered by `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA` and `NCCL_P2P_DISABLE=1`. Mis-set values are a common cause of a header full of `NET/Socket` on an InfiniBand cluster.

| symptom | first tool | what it shows |
|---|---|---|
| job exits with a collective timeout | flight recorder dump | first sequence index where ranks disagree |
| job hangs with no timeout | rank logs, then `py-spy` | last step reached per rank; stack of the slowest |
| job runs but slower than predicted | `NCCL_DEBUG=INFO` header | sockets where NVLink or InfiniBand was expected |
| wrong gradients, no error | debug log sequence numbers | equal-sequence mismatch of buffers |
| launch never starts | launcher output and store | missing node rank or world-size mismatch |

A scheduler that kills after an hour makes a ten-minute timeout redundant; sixty seconds on a job whose slowest collective legitimately takes two minutes false-alarms. Choose a small multiple of the slowest expected collective (a few seconds here); a job that exceeds it has a straggler or a hang, and the dump distinguishes them by showing whether the slow rank is progressing.

### How Often Does a Launch Fail? <a id="launch-reliability" name="launch-reliability"></a>

Long runs are dominated not by bugs but by a bad GPU, a link, or a power supply. A launch spanning $N$ nodes succeeds only if all are healthy; if each node is unhealthy independently with probability $q$,

$$P(\text{launch succeeds}) = (1 - q)^N,$$

which for small $q$ is close to $e^{-qN}$. At $q = 0.1\\%$, two nodes succeed with probability 0.998, sixty-four with 0.938, and 2,048 with 0.129 — the whole cluster fails to launch seven times out of eight without retry or exclusion. During a run, if a node fails with rate $r\_{\text{node}}$ per hour, $N$ nodes fail with rate $N r\_{\text{node}}$ and

$$\mathbb{E}[t\_{\text{failure}}] = \frac{1}{N r\_{\text{node}}}.$$

Doubling nodes halves the expected time to failure; at 2,048 nodes and one failure per thousand node-hours, the first failure arrives after about half an hour on average. [Section 23.10](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_long_runs) refits these rates from cluster traces and [Section 23.9](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_checkpoints) turns mean time to failure into a checkpoint interval; fault tolerance is what separates a job that finishes from one that keeps restarting.

Retrying turns the probability into a geometric trial: $r$ attempts succeed with probability $1 - (1 - (1 - q)^N)^r$, so at $q = 0.1\\%$ and 2,048 nodes three attempts raise the chance from 0.129 to 0.339 and ten to 0.748. With $p = (1-q)^N$, the number of attempts has mean $1/p$; at $p = 0.129$ the expected failed attempts is 6.75, so a two-minute launch on 2,048 nodes wastes $2048 \times 2 \text{ min} \times 6.75 \approx 2.8 \times 10^4$ node-minutes (about 460 node-hours) before training a step. That argues for a parallel health check before rendezvous rather than a serial retry loop. Excluding a bad node lowers $q$ for later jobs: halving $q$ to 0.05% raises 2,048-node launch probability to $(1 - 0.0005)^{2048} = 0.359$ and lowers expected attempts from 7.75 to 2.79 while doubling the next job's mean time to failure. Failed nodes are more likely to fail again (persistent defects), so independence is optimistic; trace-fitted models keep a per-node hazard separating persistent bad nodes from transient errors, and the exclusion list is that hazard made operational.

### What the Notebook Measures <a id="notebook-61" name="notebook-61"></a>

The notebook runs one data-parallel job on one node and on two, checks mesh and log invariants, and breaks collective order on purpose to observe both failure modes and the diagnosis. The model is the [Section 21.2](05_pretraining.md#sec_lm_reference_model) reference model under DDP with synthetic tokens (16,000 per GPU); the two-node step time should equal the one-node time plus the exposed inter-node all-reduce term within fifteen percent from the alpha-beta fits. Mesh cells build the $(2, 8)$ and $(4, 4)$ meshes and check every group; hang cells run the equal-count mismatch (returns the hand-computed 11 exactly) and the unequal-count mismatch (blocks to the sixty-second timeout; its flight-recorder dump names the offending rank and source line). These need NCCL on the two-GPU pair; the reduced T1 configuration uses `mode="loopback"` with two nodes of two CPU ranks over gloo in float64 and replays committed T3 dumps. Surviving claims: two-node time matches the prediction within 15%, the recorder names the culprit in both scripted cases, and the silently corrupted value equals the hand computation.

<!-- Figure slot: fig_lm_par_tp_scaling: plot of step time and exposed communication fraction against tensor-parallel degree t = 1, 2, 4, 8 for Qwen3-8B, the predicted curve from the ratio against the measured points at the two token counts. -->

### Summary <a id="summary" name="summary"></a>

- A multi-node job must agree on ranks, groups and collective order; disagreement hangs, or corrupts silently when shapes match.
- `torchrun --nnodes --node_rank --nproc_per_node --rdzv_backend --rdzv_endpoint` with one shared endpoint launches one job; elastic `--nnodes min:max` derives world size at each launch. `d2l.launch` wraps the launch modes and bundles per-rank outputs, NCCL headers and flight-recorder dumps.
- A device mesh names axes; $d\_a s\_a \le \text{gpus\\_per\\_node}$ is necessary but not sufficient for locality — check that each group's ranks share a hostname. Clock alignment makes `t_aligned` the only cross-rank timestamp; 50 ppm crystals drift $100\\,\mu\text{s}$ per second, so the synchronization interval follows from the accuracy needed.
- The $i$-th collective on a communicator matches every other rank's $i$-th; barriers, group creation and library helpers consume sequence numbers, while point-to-point matches by peer and tag. The flight recorder names the offending rank and call site; `NCCL_DEBUG=INFO` names each channel's transport.
- A launch over $N$ nodes succeeds with probability $(1-q)^N$, and expected time to first failure is $1/(N r\_{\text{node}})$: at scale, fault tolerance is part of the training system.

### Exercises <a id="exercises" name="exercises"></a>

1. **(derive) A three-axis mesh.** For shape $(2, 2, 4)$ on two nodes of eight GPUs, compute the stride-times-size bound per axis, check groups against node blocks, and choose axes for tensor and data parallelism.
1. **(derive) Launch probability at scale.** At $q = 0.1\\%$, compute $(1-q)^N$ for $N = 2, 64, 2048$, compare with $e^{-qN}$, and say how many nodes must be excluded or retried before a 2,048-node first attempt is likely.
1. **(measure) Launch overhead and clock drift.** Measure launch-to-first-collective time for one and two nodes; from synchronization events measure the wall-clock offset and its drift over an hour against crystal tolerance.
1. **(check) A shared file system that is not shared.** Write the worker script from rank 0 and read it on other ranks; run on a shared and a local directory and explain each failure.
1. **(predict) Three sequence pairs.** Predict correct, wrong or hang, then check with two gloo ranks: same shapes and order; counts differ at the second collective; rank 1 uses float32 where rank 0 uses bfloat16.
1. **(measure) Header reading.** From an `NCCL_DEBUG=INFO` bundle, count intra-node, InfiniBand and socket paths and find the first group using network transport although its ranks share a host.
1. **(check) A barrier in a branch.** Rank 0 runs `dist.barrier()` then two all-reduces of four float32 elements; rank 1 runs the pair without the barrier. Predict the matching and final buffers, rerun with different counts.
1. **(derive) Synchronization interval and wasted allocation.** With 30 ppm and 20 ppm crystals, compute the longest interval keeping timestamps within 2 ms; with $q = 0.1\\%$ and a 90 s launch, compute expected node-hours wasted before a 512-node job starts.

## Sharded Data Parallelism at Scale <a id="sec_lm_fsdp" name="sec_lm_fsdp"></a>

[Section 13.7](05_computational-performance.md#sec_sharding) sharded the training state on two GPUs: each parameter, gradient and optimizer moment lived on exactly one rank, at the price of two all-gathers and one reduce-scatter per step. At Qwen3-8B scale (8.19 billion parameters), the training state is 16 bytes per parameter, 131 GB — fp32 master weights, fp32 gradients, Adam's two moments. Over eight ranks that is 16.4 GB per rank, leaving room on a 40 GB accelerator for activations and layers in flight. Each transformer block holds about 193 million parameters, 386 MB of bf16 weights, gathered onto every rank before it runs. Whether the next block's gather hides behind current compute or sits exposed depends on two numbers this section derives: tokens per GPU and link bandwidth.

Figure [The life of one block's weights under FSDP on one GPU](05_computational-performance.md#fig_fsdp_lifecycle) and Table [Training state per GPU at the end of the backward pass, with Adam in fp32](05_computational-performance.md#tab_mgp-zero) are the starting point; [Section 13.7](05_computational-performance.md#sec_sharding) ran the mechanism on one node. New here: dozens of blocks, transient layers, a root group treated differently, logits over a 151,936-token vocabulary, and allocator reservations. The section builds the term-by-term memory model, the bytes per step and the token threshold above which communication disappears behind compute, checking them against a from-scratch float64 implementation and an eight-GPU node.

### The Life Cycle of a Sharded Block <a id="fsdp-lifecycle" name="fsdp-lifecycle"></a>

In ZeRO stage 3 / PyTorch FSDP2 (`fully_shard`), the persistent state of a wrapped group is a shard of each parameter on each rank of the data-parallel group: $1/k$ of parameters, gradients and optimizer state. Everything a layer needs is materialized before it runs and released after.

For one block: parameters start in fp32, each rank holding a shard. Before forward, an all-gather assembles the full parameter tensor on every rank in bf16 (the shards stay fp32). After forward, unsharded weights are released (`reshard_after_forward=True`, the default for non-root modules) while the block's output activation stays for backward. Backward reaches the block, a second all-gather reassembles the weights, gradients are computed, and the unsharded copy is freed again. The full fp32 gradient is reduce-scattered so each rank receives the slice matching its parameter shard. The optimizer updates the fp32 shard with its sharded moments, and the next step starts from the same state.

| phase | block's weights on each rank | block's gradients on each rank |
|---|---|---|
| before the step | fp32 shard, $P\_L/k$ | fp32 shard, $P\_L/k$ |
| forward all-gather and compute | full bf16 $P\_L$ (gathered) | none yet |
| after forward (`reshard_after_forward=True`) | fp32 shard, $P\_L/k$ | none yet |
| backward all-gather and compute | full bf16 $P\_L$ (gathered) | full fp32 $P\_L$ (local) |
| after reduce-scatter | fp32 shard, $P\_L/k$ | fp32 shard, $P\_L/k$ |
| optimizer step | fp32 shard updated in place | released |

Three details are commonly missed. The root group: `fully_shard` is called bottom-up, and the top-level call wraps unclaimed parameters — embedding, final norm, output head. Its gathered weights are not resharded after forward by default, because the head runs last in forward and first in backward and its gradients arrive before any block's backward could hide a gather; the root's bf16 weights plus reduction buffer sit in peak memory for the whole step. Wrapping the head separately with `reshard_after_forward=True` trades a third gather for that memory. Mixed precision: shards live in fp32 and are cast to bf16 at the gather; gradients reduce in fp32 because summing bf16 over a large group loses small terms. `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)` states that; reducing in bf16 measures a different model. Finally, shards persist in fp32 while gathers are bf16, so persistent state is $16P/k$ while the transient cost of a running block uses bf16 weights and fp32 gradients — the basis of the peak-memory formula.

In PyTorch 2.15, wrap each block then the model bottom-up:

```python
import torch
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16,
                              reduce_dtype=torch.float32)
for block in model.blocks:
    fully_shard(block, mp_policy=policy)
fully_shard(model, mp_policy=policy)   # the root group: embedding, norm, head
```

`model.blocks[0]` becomes an `FSDPModule` whose parameters are DTensor shards on dimension 0; FSDP all-gathers before each forward and backward and frees after. A forward/backward loop computes the same step as the unsharded model, and `torch.optim.AdamW(model.parameters(), lr=...)` updates the shards unchanged; `forward` is untouched, which is the point of sharding at module boundaries.

### The Dependency Graph of a Step <a id="fsdp-dependencies" name="fsdp-dependencies"></a>

Autograd makes overlap explicit. The forward all-gather is an autograd function whose backward is the reduce-scatter, so the full gradient exists only inside that backward. The backward all-gather is a second instance wrapped around parameters used in backward; its backward reduces parameter gradients again. FSDP follows autograd order: the last block's backward runs first, its gradient is reduce-scattered, then the previous block, toward the embedding. The optimizer runs after the last reduce-scatter, since an update needs the sum of all ranks' contributions; an early update would mix two steps in the next all-gather.

Three ordering consequences are correctness requirements, not optimizations. First, forward and backward gathers are separate collectives at separate sequence positions, and every rank must reach them in the same order (collectives match by position, as above); a skipped block, different wrap or branch hangs the group. Second, the reduce-scatter is part of the all-gather's backward, not a separate hook; a custom autograd function or `torch.autograd.grad` that cuts the graph returns local unsharded gradients and yields a different update. Third, `no_grad` evaluation must not skip the forward all-gather: evaluation under FSDP keeps `eval()` and disables gradients, and still goes through the wrapper.

Gradient accumulation interacts subtly. With `set_requires_gradient_sync(False)` on all but the last microbatch, the backward of the all-gather does not reduce-scatter; it stores the full gradient chunk on the computing rank, so accumulated gradients are unsharded on every rank. On the last microbatch, synchronization is restored and the reduce-scatter sums the accumulated local gradients with the last. Pending full gradients stay alive between microbatches — 4 bytes per parameter times the blocks not yet synchronized, per rank — trading communication for memory. At the memory limit, keep synchronization on or reduce each microbatch immediately into a sharded accumulation buffer ($1/k$ of full); the two designs move the same bytes, differing in whether the accumulation buffer is full or sharded.

The optimizer step communicates nothing in steady state: each rank updates its fp32 shard with its own moments (8 bytes per parameter persistent), applying weight decay and the schedule per shard. With clipping, the gradient norm needs one all-reduce of a scalar per step (negligible bytes, latency independent of $P$). A step's cost is four lines — forward gathers, backward gathers, reduce-scatters and compute — priced next.

### Wrapping, Prefetch and the Other Dials <a id="fsdp-dials" name="fsdp-dials"></a>

`fully_shard` decides which parameters form a group; each group gets its own forward all-gather, backward all-gather and reduce-scatter, so wrapping granularity is the first dial. One whole-model call means one group: the gather assembles all weights before the first layer, the unsharded copy is model-sized on every rank, and no compute overlaps. On Qwen3-8B with $k=8$, that gathers 16.4 GB of bf16 weights on every rank in one collective atop the 16.4 GB persistent state. Wrapping each of 36 blocks separately gives 36 groups of 386 MB each, overlapping the previous block's compute with only one block unsharded at a time. Two or four blocks per group gives larger messages closer to peak bandwidth but more transient memory and coarser overlap. The notebook sweeps the four choices.

Prefetch is the second dial. By default FSDP all-gathers when execution reaches the group, so the block first waits for a collective. `block.set_modules_to_forward_prefetch([next_block])` makes a block prefetch the next block's forward gather while computing; `set_modules_to_backward_prefetch([prev_block])` does the same for the backward re-gather. Prefetch hides communication only when the message is smaller than the overlapped work; prefetching two or more modules hides more latency at the cost of more reserved memory. The default per-block prefetch costs no extra memory and is what hides gathers above the token threshold derived below.

Other dials: `reshard_after_forward=False` keeps gathered weights from forward to backward, removing the backward gather and its bytes at the cost of a full block of bf16 weights in peak memory all step (the root-group default). `CPUOffloadPolicy(pin_memory=True)` moves a group's parameters and optimizer state to host memory between uses, at the PCIe cost quantified by the offload condition of [Section 13.4](05_computational-performance.md#sec_memory_precision). `model.set_requires_gradient_sync(False)` (recurse=True) on non-final microbatches suppresses reduce-scatter, saving communication at the cost of full-sized unsharded gradients. Global-norm clipping must not gather full gradients: each rank computes the squared norm of its fp32 shard, one all-reduce sums the squares, the square root is the global norm, and each rank scales its shard by the clipping factor.

The book packages the choices as `d2l.fsdp_wrap(model, mesh, policy=...)`, wrapping bottom-up with the mixed-precision policy and prefetch pattern; `d2l.fsdp_costs(shape, par, ...)` returns the `comm`, `mem` and `flops` entries of one step per GPU.

### A Flat-Parameter Sharded Layer <a id="fsdplite" name="fsdplite"></a>

A sharded layer all-gathers a parameter shard and makes that gather's backward reduce-scatter gradients. `d2l.FSDPLite` flattens a module's parameters into one vector, pads it to a multiple of world size $k$ with $P\_{\text{pad}} = (k - P \bmod k) \bmod k$ zeros, cuts $k$ equal contiguous shards, and registers one fp32 `nn.Parameter` shard per rank. Each shard has $(P + P\_{\text{pad}})/k$ entries; a gather concatenates and slices the first $P$ back out, using saved shapes to restore parameters. Padding costs at most $k-1$ entries.

The gather is an autograd function:

```python
class _AllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, shard):
        ctx.rank = dist.get_rank()
        ctx.world = dist.get_world_size()
        parts = [torch.empty_like(shard) for _ in range(ctx.world)]
        dist.all_gather(parts, shard.contiguous())
        return torch.cat(parts)

    @staticmethod
    def backward(ctx, grad):
        chunks = [c.contiguous() for c in grad.chunk(ctx.world)]
        out = torch.empty_like(chunks[ctx.rank])
        dist.reduce_scatter_tensor(out, torch.cat(chunks))
        return out
```

In backward, each rank computed a full gradient from its own batch; its chunk is that batch's contribution to the slice it owns. Reduce-scatter sums chunks position by position and leaves rank $r$ the summed chunk $r$, exactly the derivative with respect to its shard, without storing the full gradient on more than one rank transiently. The forward method gathers with `_AllGather.apply`, unpads and splits into saved shapes, and runs the module via `torch.func.functional_call` so no parameter storage is overwritten. On CPU in float64 with two to four gloo ranks, `FSDPLite` matches a single-process reference to machine precision in parameters, gradients and updates; only addition order differs. `CommCounter` reports the gather and reduce-scatter bytes, which the notebook asserts equal the next subsection's prediction.

Two warnings: a flat parameter mixes weight-decay classes (matrices vs. norm scales and biases), so production shards each parameter as a DTensor to keep optimizer parameter groups; the flat version is an oracle. And `flat[rank::k]` (strided) differs from `flat.chunk(k)[rank]` (contiguous); use chunked shards, which transfer faster and map ranks to indices predictably.

The oracle matches to machine precision by linearity. Let $\theta = (\theta\_0, \ldots, \theta\_{k-1})$ be the shards and $L\_r(\theta)$ the loss on rank $r$'s tokens. The required derivative is that of $L(\theta) = \frac{1}{T\_{\text{glob}}} \sum\_r T\_r L\_r(\theta)$ with respect to each shard. The chain rule through the all-gather gives $\partial L / \partial \theta = \sum\_r \partial L / \partial \theta^{(r)}$, where $\theta^{(r)}$ is the gathered copy on rank $r$; the reduce-scatter computes the $r$-th block of that sum, $\sum\_{r'} (\partial L / \partial \theta^{(r')})\_r$. Every addition uses the same numbers in a different order, so results are exact up to floating-point summation round-off; float64 puts that orders below test tolerances, while in float32 a test needs a tolerance and a bitwise bf16 assertion fails for correct code.

Loss normalization is hidden by the local rows. Averaging per-rank means is not the global mean when token counts differ: a short rank's tokens are weighted too heavily. Scale each local loss by $T\_r / T\_{\text{glob}}$ (or divide per-token loss by the global token count); the reduce-scatter then sums scaled gradients to the gradient of the global mean. Equal token counts hide the mistake; it appears when the last microbatch is short or sequence packing leaves padding. Across microbatches, scale each loss by its token count, not by one over the number of microbatches. The notebook tests two ranks with a 2:1 token split and confirms the oracle agrees with the reference only when the loss is scaled.

### Memory and Bytes per Step <a id="fsdp-memory-bytes" name="fsdp-memory-bytes"></a>

The persistent state of a model with $P$ parameters sharded over $k$ data-parallel ranks is

$$M\_{\text{state}} = \frac{16P}{k}\ \text{bytes},$$

16 bytes being fp32 master weight (4), fp32 gradient (4) and Adam's two moments (8) per parameter, as in [Memory of a Training Step](05_computational-performance.md#subsec_mp-anatomy). For Qwen3-8B ($P = 8.19 \times 10^9$) at $k = 8$ this is 16.4 GB per rank — the quoted number that undercounts a real step, which also holds gathered weights and gradients, the root group's unsharded weights, activations and logits.

Write $P\_L$ for the parameters of one wrapped group (193 million for a Qwen3-8B block) and $u\_f, u\_b$ for transient bytes per parameter in forward and backward. Then peak memory is

$$M\_{\text{peak}} \approx \frac{16P}{k} + (u\_f + u\_b)\\,P\_L + M\_{\text{root}} + M\_{\text{act}} + M\_{\text{logits}} + M\_{\text{other}}.$$

The transient coefficients count simultaneous buffers. In forward with prefetch, $u\_f = 4$: two bytes for bf16 gathered weights and two for casting and prefetch buffers. In backward, $u\_b$ is at most 14: two bytes of bf16 weights, four of fp32 parameter gradient, plus the prefetched group's weights and gradient buffer and cast staging. A group retained with `reshard_after_forward=False` instead pays $2P\_L$ bytes through the whole step. A whole-model wrap has $P\_L = P$, making the transient the largest term — the state saving is then the only saving.

| buffer alive at the peak moment | bytes per parameter | counted in |
|---|---|---|
| forward: current group's bf16 gathered weights | 2 | $u\_f$ |
| forward: next group's gather in flight (prefetch) | 2 | $u\_f$ |
| backward: current group's bf16 weights | 2 | $u\_b$ |
| backward: current group's fp32 parameter gradient | 4 | $u\_b$ |
| backward: prefetched group's bf16 weights | 2 | $u\_b$ |
| backward: prefetched group's gradient buffer | 4 | $u\_b$ |
| backward: cast and reshape staging | 2 | $u\_b$ |
| **total** | $u\_f = 4$, $u\_b = 14$ | |

Prefetch distance $d$ changes $u\_f = 2(1+d)$; $d = 1$ is the default and $d = 2$ doubles the forward transient while halving the token threshold below. Wrapping $w$ blocks changes $P\_L$ to $w P\_{\text{block}}$ with the same coefficients. The backward figure is an upper bound: fused casts or schedules that allocate the gradient buffer after the prefetched gather measure less. A memory snapshot prints the buffers alive at the peak and identifies the schedule the library actually chose.

$M\_{\text{root}}$: the embedding, final norm and output head of Qwen3-8B hold about 1.24 billion parameters, so the root group's bf16 weights alone are about 2.5 GB per rank; retaining them trades that memory for removing a gather from the critical path. $M\_{\text{act}}$ grows linearly with tokens per GPU and saved groups; activation checkpointing recomputes a block's activations in backward (see [Section 13.4](05_computational-performance.md#sec_memory_precision)). $M\_{\text{logits}}$: with $V = 151,936$, the head maps $T$ rows of width $d$ to $VT$ entries; at $T = 8,192$ an unchunked run holds three copies (bf16 logits, fp32 upcast for softmax/cross-entropy, fp32 gradient) = $(2 + 4 + 4)VT = 12.4$ GB, which does not fit beside the state on a 40 GB card. Chunking the loss into $C$ token chunks divides the term by $C$: at $C = 8$ it is 1.55 GB (the notebook's 1,024-token chunks). The math is unchanged: per-chunk gradients concatenate and losses sum token-weighted under the normalization rule. $M\_{\text{other}}$ covers NCCL buffers, the CUDA context and allocator fragmentation — the term that makes a prediction wrong by ten percent when all else is right.

A worked table for Qwen3-8B at $k = 8$, one-block wrapping, prefetch:

| term | formula | value at $P = 8.19 \times 10^9$, $P\_L = 193 \times 10^6$, $k = 8$ |
|---|---|---|
| persistent state | $16 P / k$ | 16.4 GB |
| forward transient | $u\_f P\_L$, $u\_f = 4$ | 0.8 GB |
| backward transient | $u\_b P\_L$, $u\_b \le 14$ | up to 2.7 GB |
| root group | bf16 weights + reduction buffer | about 2.5 GB + buffer |
| activations and logits | proportional to tokens per GPU | measured at the chosen token count |
| outside the allocator | NCCL, context, fragmentation | from the snapshot |

The first four rows sum to about 22.4 GB before activations and the root buffer; the whole-model wrap would make the transient 14 × 8.19 billion bytes, larger than the node.

Activation memory with checkpointing saves only each block's input: $2d$ bytes per token for a bf16 hidden state of width $d = 4,096$, i.e., 8 KB per token per block, $36 \times 8 = 288$ KB per token across the model, or 2.4 GB at 8,192 tokens — the floor the snapshot shows. Without checkpointing a block saves attention and feed-forward intermediates, roughly three to five times the floor. The sweep stops at 16,384 tokens because the 40 GB card's memory is exhausted by state, transients and activations before FLOPs become the limit: the token count that hides communication is only useful if it fits.

Communication bytes follow from the life cycle. Each group's weights are all-gathered twice when resharded after forward, once when retained; each rank receives $(k-1)/k$ of the gathered bytes because its shard is local. Gradients are reduce-scattered once in fp32, each rank sending $(k-1)/k$ of the fp32 gradient bytes. With $b\_p$ bytes per gathered parameter, $b\_r$ per reduced parameter, and $r = 1$ when resharded ($r = 0$ otherwise), bytes per rank per step are

$$B\_{\text{FSDP}} = \frac{k-1}{k}\left(b\_p P (1 + r) + b\_r P\right).$$

For bf16 gathers and fp32 reductions ($b\_p = 2$, $b\_r = 4$) with resharding, this is $8P(k-1)/k$: at $k = 8$, 57.3 GB per rank per step, with 338 MB received per block gather ($2 \times 193 \times 10^6 \times 7/8$). The ring all-reduce of fp32 DDP moves $2 \times 4P \times 7/8 = 57.3$ GB too: mixed-precision FSDP moves about the same bytes as fp32 DDP while keeping $1/k$ of the state. With fp32 gathers the total is 1.5 times DDP's, the $1.5\times$ of [Section 13.7](05_computational-performance.md#sec_sharding). What changes is not wire volume but that it is spread over 36 smaller gathers that can hide behind compute, plus the memory.

| stage | persistent bytes per rank | bytes per rank per step |
|---|---|---|
| DDP (ZeRO stage 0) | $16P + 2P$ | $8P(k-1)/k$ |
| ZeRO stage 1 | $12P/k + 4P + 2P$ | $6P(k-1)/k$ |
| ZeRO stage 2 | $16P/k + 2P$ | $6P(k-1)/k$ |
| ZeRO stage 3 / FSDP | $16P/k$ (plus transients) | $8P(k-1)/k$ |
| FSDP, `reshard_after_forward=False` | $16P/k$ per rank plus $2P\_L$ per retained group | $6P(k-1)/k$ |

Stage 1 shards optimizer state, stage 2 also gradients, both leaving bf16 parameters replicated; stage 3 shards everything and adds the backward gather. Stage 3 is chosen for the largest models because its persistent state is smallest and the extra gather is what the token threshold hides. `reshard_after_forward=False` removes the second gather at two bytes per parameter kept alive, returning to stage 2's bytes. Choosing a stage is a constrained optimization: fit the state first, then minimize exposed bytes.

### The Critical Token Count <a id="critical-tokens" name="critical-tokens"></a>

Whether gathers hide is a comparison of two times. The next block's forward all-gather can overlap the current block's forward compute; the exposed part is the difference. One block on $T$ tokens per GPU costs $2(1 + \varepsilon\_a) P\_L T$ FLOPs (two per parameter per token, $\varepsilon\_a$ the attention share), executed at achieved $\eta F$ FLOP/s ($F$ peak, $\eta$ achieved fraction). Gathering the next block's weights over bandwidth $\beta$ takes $b\_p P\_L (k-1)/(\beta k)$. Setting the two equal gives the forward threshold

$$T\_f^\ast = \frac{\eta F\\, b\_p (k-1)}{2 (1 + \varepsilon\_a)\\, \beta\\, k}.$$

$P\_L$, the number of blocks $L$ and total $P$ all cancel: the threshold depends only on achieved GPU throughput, link bandwidth and group size. Larger models are harder to fit, not harder to hide; faster links lower the threshold, faster GPUs and larger $k$ raise it. The backward has the same shape with about twice the FLOPs per gathered byte, so forward is binding. Offload gathers over PCIe at a smaller $\beta$ and is exposed unless tokens are large; two-block prefetch paired with the formula changes constants, which is why the notebook prints $T\_f^\ast$ for both topology rows.

For Qwen3-8B's $k = 8$, $b\_p = 2$, $\eta F = 200$ TFLOP/s, the numerator is $200 \times 10^{12} \times 2 \times 7 = 2.8 \times 10^{15}$, giving $T\_f^\ast = 1.75 \times 10^{14} / ((1 + \varepsilon\_a)\beta)$ tokens for $\beta$ in bytes per second. Below the threshold, a per-block prefetched run increasingly waits for gathers and at small token counts is communication-bound; above it, the exposed fraction falls as $1/T$ and further tokens buy FLOPs at the GPU's rate. Because $T\_f^\ast$ is independent of $P$, a small model hides gathers at the same point as Qwen3-8B; $P$ decides only whether state fits.

### Prologue, Epilogue and the Step-Time Model <a id="fsdp-step-time" name="fsdp-step-time"></a>

$T\_f^\ast$ covers middle gathers, not the two collectives with no compute to hide behind. With per-block wrapping and prefetch, the all-gather of block 0 starts the step fully exposed at time $\alpha + b\_p P\_L (k-1)/(\beta k)$; while block $i$ computes, block $i+1$'s gather is in flight; after the last block's backward the last reduce-scatter is exposed. Every other collective is hidden when $T \ge T\_f^\ast$. With $C(T) = 2(1 + \varepsilon\_a) P T /(\eta F)$ the whole-model forward compute time (backward about twice the forward),

$$t\_{\text{step}}(T) \approx 3 C(T) + 2\alpha + \frac{(b\_p + b\_r)(k-1) P\_L}{\beta k} + 2L \max\left(0,\ \alpha + \frac{b\_p P\_L (k-1)}{\beta k} - \frac{C(T)}{L}\right),$$

The two fixed terms are the price of a pipeline starting and ending with a collective. Their byte part is $(b\_p + b\_r) P\_L (k-1)/(\beta k)$: for Qwen3-8B at $k = 8$ with $b\_p = 2$, $b\_r = 4$, $6 \times 193 \times 10^6 \times 7/8 = 1.01$ GB, about 10 ms at $\beta = 100$ GB/s plus two collective latencies. That is a few percent of a step lasting hundreds of milliseconds, but a floor no prefetch removes at small token counts. At $T \to 0$, all middle gathers are exposed and the step is communication-bound; just above $T\_f^\ast$, the fixed term dominates the exposed time and the fraction falls as $1/T$.

With the chapter's convention ($\eta F = 200$ TFLOP/s, $b\_p = 2$, $k = 8$, $\varepsilon\_a = 0.25$), $T\_f^\ast = 1.4 \times 10^{14}/\beta$ tokens for $\beta$ in bytes per second:

| effective gather bandwidth $\beta$ | $T\_f^\ast$ tokens per GPU | exposed fraction at $T = 2,048$ |
|---|---|---|
| 70 GB/s (NVSwitch, loaded) | 2,000 | 0 |
| 35 GB/s (two-way PCIe pair) | 4,000 | 0.41 |
| 25 GB/s (PCIe pair of this node) | 5,600 | 0.55 |
| 10 GB/s (host memory via PCIe) | 14,000 | 0.80 |

The last row is CPU offload. At 2,048 tokens a block computes for 4.9 ms and its gather takes 4.8 ms at 70 GB/s, 9.6 ms at 35, 13.5 ms at 25 and 33.8 ms at 10; the exposed fractions follow from the step-time formula with $\alpha$ ignored and $L = 36$.

Useful work per step is $6PT$ FLOPs, so

$$\text{MFU}(T) = \frac{6 P T}{t\_{\text{step}}(T) F}.$$

As $T \to \infty$, $t\_{\text{step}} \to 6(1 + \varepsilon\_a) P T/(\eta F)$ and MFU tends to $\eta/(1 + \varepsilon\_a)$; below the threshold MFU falls roughly linearly in $T$. A run with MFU well below the asymptote often has tokens per GPU below its row's threshold. Prologue and epilogue bytes scale with one block, so more, smaller blocks pay a smaller fixed term at the same threshold — another reason per-block wrapping is the default.

Three assumptions bound the model: middle collectives overlap compute only if the gather is issued on a communication stream with FSDP's event ordering (a wrapper that gathers and waits turns every gather into a prologue); the link delivers $\beta$ while compute runs, failing when tensor parallelism shares the link; and backward compute of block $i$ overlaps the reduce-scatter of block $i+1$ only in the reverse-order schedule.

### What the Notebook Measures <a id="notebook-62" name="notebook-62"></a>

The notebook tests the memory formula term by term, the bytes formula, and the threshold as a step function of tokens per GPU. Qwen3-8B is random-initialized on the meta device (moved with `to_empty`, then `reset_parameters()`), wrapped block by block under the mixed-precision policy, with synthetic tokens and one 200-step FineWeb-Edu sanity run through `d2l.PackedStream`; the loss is chunked because unchunked 8,192-token logits need about 12.4 GB. The oracle runs `FSDPLite` in float64 on two to four gloo CPU ranks against a single-process copy: parameters, gradients, updates and `CommCounter` bytes match exactly. The node sweep varies wrapping, prefetch, `reshard_after_forward`, and tokens per GPU at $1/4$ to $4$ times $T\_f^\ast$; each configuration runs in a fresh process, with three warmup steps, `reset_peak_memory_stats()`, and median of five synchronized steps. Claims: peak memory within 10% of the term sum; per-block wrapping with prefetch hides gathers above $T\_f^\ast$ while whole-model wrapping does not; profiler collective bytes within 2% of the formula.

### Summary <a id="summary-2" name="summary-2"></a>

- FSDP (ZeRO stage 3) keeps $1/k$ of parameters, gradients and optimizer state per rank, with a forward all-gather, a backward all-gather and a reduce-scatter per group; fp32 shards persist, and the root group is not resharded after forward by default.
- Per-block wrapping with prefetch hides gathers; `reshard_after_forward`, CPU offload, unsynchronized accumulation and sharded norm clipping are the other dials. `FSDPLite` implements the flat version and agrees with a single-process model in float64 and with the library's byte counts.
- Peak memory is $16P/k + (u\_f + u\_b)P\_L + M\_{\text{root}} + M\_{\text{act}} + M\_{\text{logits}} + M\_{\text{other}}$, with $u\_f = 4$ ($2(1+d)$ for prefetch distance $d$) and $u\_b \le 14$; logits and the root group often decide whether the model fits.
- Bytes per rank per step are $((k-1)/k)(b\_p P(1+r) + b\_r P)$, i.e. $8P(k-1)/k$ for bf16 gathers and fp32 reductions with resharding — equal to fp32 DDP's ring all-reduce volume.
- The next block's gather hides when $T \ge T\_f^\ast = \eta F b\_p (k-1)/(2(1 + \varepsilon\_a)\beta k)$, independent of model size and depth. The backward of the all-gather is the reduce-scatter; local losses scale by local over global token counts. Step time adds a prologue gather and epilogue reduce-scatter to compute plus exposed middle gathers; MFU tends to $\eta/(1 + \varepsilon\_a)$.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) ZeRO-2 against ZeRO-3.** Compute persistent bytes per rank for Qwen3-8B under ZeRO-2 and ZeRO-3 at $k = 64$; find when stage 2 stops fitting a 40 GB card.
1. **(derive) Thresholds for other links.** Evaluate $T\_f^\ast$ for the PCIe-pair row and an inter-node link; what bandwidth brings it below 1,024 tokens?
1. **(measure) All-gather bandwidth by message size.** Measure bandwidth at each wrapping's message size and find where it reaches 90% of the fitted $\beta$.
1. **(measure) Unsynchronized accumulation.** Measure peak memory and step time over four microbatches with and without `set_requires_gradient_sync(False)`; explain with the formula.
1. **(check) The root group stays gathered.** Identify the root group's gathered weights in a memory snapshot; wrap the head with `reshard_after_forward=True` and measure returned memory and extra gather time.
1. **(code) Padding and divisibility.** Change `FSDPLite` to uneven shard lengths; where do reduce-scatter and all-gather require equal counts? Compare on a prime parameter count.
1. **(derive) Exposed fraction at two token counts.** With $\alpha$ ignored, $\beta = 35$ GB/s, $L = 36$, $P\_L = 193 \times 10^6$, $\eta F = 200$ TFLOP/s, compute the exposed fraction at $T = 1,024$ and $4,096$.
1. **(measure) Allocated against reserved.** For two wrapping choices, record `max_memory_allocated` and `max_memory_reserved` with and without `expandable_segments`; attribute the gap to snapshot blocks.

## Tensor and Sequence Parallelism <a id="sec_lm_tensor_parallel" name="sec_lm_tensor_parallel"></a>

In [Tensor versus data parallelism](05_computational-performance.md#ex_mgp-tensor) the reader split the MLP $Y = \phi(X W\_1) W\_2$ by columns and rows across $t$ devices: each device computed $\phi(X W\_{1,i}) W\_{2,i}$, one all-reduce summed partial outputs, and tensor parallelism sends fewer bytes only at small token counts. Take Qwen3-8B on eight GPUs: 36 layers, $d = 4{,}096$, 32 query and 8 key-value heads of dimension 128, 42 million attention and 151 million MLP parameters (193 million per layer). A layer performs four all-reduces of a $b s d$ activation (two forward, two backward), while each GPU's arithmetic is divided by eight. At 4,096 tokens an activation is 32 MiB; four ring all-reduces send 224 MiB per GPU per layer against 593 GFLOP: about 0.8 ms of bytes against 3 ms of compute on a 300 GB/s NVSwitch link, and 15 ms of bytes on a network card twenty times slower. Whether the layer speeds up depends on the link, not the memory saved. Three questions remain: which operator pairs make gradients correct, which parameters need their own reduction, and where the split stops.

Notation: $b$ microbatch, $s$ sequence length, $d$ model width, $e$ bytes per element, $t$ tensor-parallel degree, $P\_L$ parameters of one layer. `d2l.tp_costs(shape, par, ...)` returns the `comm`, `mem` and `flops` entries per GPU per step; `CommCounter` counts collective bytes; `d2l.TPBlock` is the from-scratch block. Ring volumes follow [Ring Allreduce](05_computational-performance.md#subsec_mg-ring), and the ratio is compared with `axis_ratio` of [Placement of the Parallel Axes](06_hardware.md#subsec_lm_hw_layout).

### The Column and Row Sides of a Linear Layer <a id="tp-column-row" name="tp-column-row"></a>

For $Y = XW + b$ with $X \in \mathbb{R}^{b s \times d}$, $W \in \mathbb{R}^{d \times d\_{\text{out}}}$, bias $b \in \mathbb{R}^{d\_{\text{out}}}$. In a *column-parallel* layer the columns are cut into $W\_i \in \mathbb{R}^{d \times d\_{\text{out}}/t}$ and the bias into matching $b\_i$; rank $i$ computes $Y\_i = X W\_i + b\_i$. The input $X$ is replicated, the output is sharded along features, and the forward pass issues no collective; weight, bias and their gradients are local, and only $\bar X$ sums over ranks. In a *row-parallel* layer rows are cut into $W\_i \in \mathbb{R}^{d/t \times d\_{\text{out}}}$ and the input into $X\_i \in \mathbb{R}^{b s \times d/t}$; rank $i$ computes the partial $Z\_i = X\_i W\_i$, and one all-reduce forms the replicated $Z = \sum\_i Z\_i$. The bias is added once after the all-reduce; adding it on every rank before would sum $t$ copies.

The pair that matters is column-parallel followed by row-parallel. For the MLP $Z = \phi(XA)B$, rank $i$ owns columns $A\_i$ and rows $B\_i$, computes $U\_i = \phi(X A\_i)$ and $Z\_i = U\_i B\_i$, and one all-reduce gives $Z = \sum\_i Z\_i$. For SwiGLU, $U\_i = \mathrm{silu}(X W\_{g,i}) \odot (X W\_{1,i})$ and $Z\_i = U\_i W\_{2,i}$; $W\_g$ and $W\_1$ are cut in the same order because their outputs multiply elementwise. Biases follow the two rules above.

### Gradients of the Two Placements <a id="tp-gradients" name="tp-gradients"></a>

Write $\bar Y = \partial L / \partial Y$ and $N = b s$. For column-parallel, the output and its gradient are feature-sharded, and rank $i$ computes

$$\bar W\_i = X^{\mathsf{T}} \bar Y\_i, \qquad \bar b\_i = \sum\_{\text{tokens}} \bar Y\_i,$$

with no collective. The gradient with respect to the replicated input is $\bar X^{(i)} = \bar Y\_i W\_i^{\mathsf{T}}$ per rank, summed by the all-reduce of $f$'s backward: $\bar X = \sum\_i \bar X^{(i)}$. Budget: no forward collective, one backward all-reduce.

For row-parallel, $\bar Z$ is replicated, $g$'s backward is the identity, and rank $i$ computes

$$\bar X\_i = \bar Z W\_i^{\mathsf{T}}, \qquad \bar W\_i = X\_i^{\mathsf{T}} \bar Z,$$

again with no collective; the bias gradient $\bar b = \sum\_{\text{tokens}} \bar Z$ is complete on every rank. Mirror: one forward all-reduce, none backward. The asymmetry is about which tensor is shared: column-parallel weights are sharded so the weight gradient is local and the shared input's gradient sums; row-parallel input is sharded so the input gradient is local and the shared output sums.

The residual stream completes the picture: $X\_{\ell+1} = X\_\ell + \mathrm{Sublayer}(X\_\ell)$. $g$'s forward all-reduce returns a replicated sublayer output that adds to the replicated residual; in backward both branches produce a replicated $\bar X\_\ell$. Every block's input and input gradient share a layout, so blocks compose without redistribution.

### The Conjugate Operators f and g <a id="tp-conjugate" name="tp-conjugate"></a>

$g$ sums rank-local partial outputs: its forward is one all-reduce and its backward is the identity, since each $Z\_i$ enters with coefficient one and receives the upstream gradient $dZ$ unchanged. $f$ is the identity in forward (every rank feeds the same replicated input) and an all-reduce in backward: the gradient of the shared input is $dX = \sum\_i dX\_i$. One all-reduce lies on $g$'s forward path and one on $f$'s backward path; the pair is conjugate, and a branch starting with $f$, column-parallel weights, nonlinearity, row-parallel weights and $g$ computes the same function and gradients as one unsharded branch.

| operator | forward | backward |
|---|---|---|
| $f$ | identity (input replicated) | all-reduce (sum of rank-local input gradients) |
| $g$ | all-reduce (sum of rank-local partial outputs) | identity (every partial receives $dZ$) |

`torch.autograd.Function` holds each operator in about a dozen lines; the process group is a submesh argument, and `torch.autograd.gradcheck` checks the adjoints against an unsharded copy.

```python
class _Replicated(torch.autograd.Function):   # f
    """Identity forward; the gradient of a shared input is a sum."""
    @staticmethod
    def forward(ctx, X, group):
        ctx.group = group
        return X.view_as(X)
    @staticmethod
    def backward(ctx, dX):
        total = dX.clone()
        dist.all_reduce(total, group=ctx.group)
        return total, None

class _Reduced(torch.autograd.Function):      # g
    """All-reduce forward; each partial output receives the gradient."""
    @staticmethod
    def forward(ctx, Z, group):
        total = Z.clone()
        dist.all_reduce(total, group=group)
        return total
    @staticmethod
    def backward(ctx, dZ):
        return dZ, None
```

`ColumnParallelLinear` holds a $d\_{\text{in}} \times d\_{\text{out}}/t$ weight slice and a $d\_{\text{out}}/t$ bias slice and issues no collective; `RowParallelLinear` holds a $d\_{\text{in}}/t \times d\_{\text{out}}$ slice, calls `_Reduced` on its partial product, and adds its replicated bias after the reduction. `d2l.copy_to_tp` draws the full matrix once from one seed and slices it, so degrees 2 and 4 start from the same weights. The book exports `d2l.ColumnParallelLinear`, `d2l.RowParallelLinear`, `d2l.copy_to_tp` and `d2l.reduce_from_tp` (an oracle-only gather for comparison).

Counter-example: replacing `_Replicated.backward` by the identity leaves rank $i$ with $dX\_i$ instead of $\sum\_j dX\_j$, wrong by exactly $\sum\_{j \ne i} dX\_j$. The notebook runs this in float64 and asserts equality with the off-rank sum rather than a tolerance.

Conjugate means adjoint. With the replicated space on each rank carrying the Euclidean inner product and the sharded space the sum of rank inner products, $\langle (u\_i), (v\_i) \rangle = \sum\_i \langle u\_i, v\_i \rangle$, the column-row pair factors as $A = g \circ B \circ f$. The adjoint of $g$ replicates $\bar Z$ across the sharded tuple; the adjoint of $f$ sums local input gradients. Autograd's backward is the adjoint of the forward map, so $(f, g)$ reversed is exactly the transpose, not an approximation.

A stack fixes an order: per block, $f\_{\text{attn}}$, column projections, row output, $g\_{\text{attn}}$, then $f\_{\text{mlp}}$, gates, row output, $g\_{\text{mlp}}$, with backward reversing it. Across $L$ layers there are $L$ $f$- and $L$ $g$-all-reduces in each direction on the same group, matched by position. A pipeline stage fixes a subsequence that every rank in the tensor-parallel group must hold; skipping a block on one rank shifts its stream by two collectives and hangs the group.

<!-- Figure slot: fig_lm_par_tp_fg: the conjugate operators f and g around a column-row pair: forward arrows run through f (identity), the column-parallel block, the elementwise nonlinearity and the row-parallel block out of g (all-reduce); backward arrows reverse through g's identity, the blocks and f's all-reduce. -->

### Attention by Heads <a id="tp-attention" name="tp-attention"></a>

Multi-head attention with $H$ query heads, $H\_{kv} \le H$ key-value heads, head dimension $d\_h$ and $d = H d\_h$ has $W\_Q \in \mathbb{R}^{d \times H d\_h}$, $W\_K, W\_V \in \mathbb{R}^{d \times H\_{kv} d\_h}$ and $W\_O \in \mathbb{R}^{H d\_h \times d}$. For Qwen3-8B ($H = 32$, $H\_{kv} = 8$, $d\_h = 128$, $d = 4{,}096$), $W\_Q$ and $W\_O$ hold 16.8 million entries each, $W\_K$ and $W\_V$ 4.2 million each, totaling 42 million. Split $W\_Q$ by columns into $H/t$ query heads per rank: rank $i$ computes queries and scores for its heads on every token. When $t$ divides $H\_{kv}$, split $W\_K$ and $W\_V$ into $H\_{kv}/t$ heads per rank; otherwise replicate KV heads, giving each rank the KV heads its query heads read, with each KV head living on a replica group of ranks that share it. For Qwen3-8B at $t = 8$, each rank owns four query heads and one KV head, with no communication inside attention; at $t = 16$, two query heads and one KV head replicated on the two ranks sharing its group (each KV head serves four query heads).

Each rank computes attention on its local heads, multiplies by its rows of $W\_O$, and produces a partial $Z\_i = O\_i W\_{O,i}$ that $g$ sums with one all-reduce: one forward and one backward all-reduce of $b s d$ elements per attention sublayer, four all-reduces per layer with the MLP.

A replicated KV head over replica group $R \subseteq \\{0, \ldots, t-1\\}$ has its gradient summed over $R$ (not the full tensor-parallel group unless $R$ is all of it); each rank in $R$ computes from its own queries and tokens. Query projections are never replicated when $t$ divides $H$. Per-head QK-norm follows the placement: a split head's norm weights are local, while a replicated KV head's QK-norm weights reduce over the same replica group. Shared norms follow the next subsection.

Attention arithmetic per rank: the scores of one head are an $s \times s$ matrix per batch element; a fused kernel never materializes them, but the arithmetic is $4 b s^2 d / t$ FLOPs per rank (two for $Q K^{\mathsf{T}}$, two for the weighted sum of values), the $\varepsilon\_a$ term below — at $s = 4{,}096$, about 7 percent of the linear layers' $6 b s P\_L / t$. There is no collective: all tensor-parallel communication is the row-parallel output's $g$ and the backward $f$. A non-fused implementation stores $b (H/t) s^2 e$ bytes, which at $s = 32{,}768$, $H/t = 4$ and two bytes per element is 8.6 GB for one layer; a fused kernel removes the tensor and its write traffic.

<!-- Figure slot: fig_lm_par_tp_attention: query heads assigned to ranks with key-value heads split across ranks when t divides H_kv, and key-value heads replicated over replica groups when it does not; the head-to-KV groups and the ranks holding them shaded. -->

### Replicated Parameters <a id="tp-replicated" name="tp-replicated"></a>

The unsharded weights are the shared norms (width $d$), row-parallel biases, and projections bound to a replicated KV head. The rule: **a replicated parameter needs an all-reduce of its gradient if and only if each rank's loss depends on the parameter through a different part of the computation; when each rank computes the same complete gradient, an all-reduce multiplies it by $t$.**

Without sequence parallelism every rank holds the full sequence; the norms see the same replicated input and the same full $dX$ after $f$'s backward, so the norm gradient is complete and identical — no reduction, and adding one makes it $t$ times too large. With sequence parallelism the norm sees only the rank's token shard, so its gradient is partial and needs an all-reduce over the tensor-parallel group; forgetting it leaves the $t$ copies diverging after an update. A row-parallel bias added after the all-reduce is complete and identical; added before on every rank, both value and gradient are multiplied by $t$. A replicated KV projection reduces over its replica group. Replicated parameters are small, so the pitfall is correctness, not cost.

| parameter | each rank's gradient | reduction |
|---|---|---|
| norm weight, no sequence parallelism | complete and identical | none; adding one multiplies by $t$ |
| norm weight, with sequence parallelism | partial over the token shards | all-reduce over the tensor group |
| row-parallel bias added after the all-reduce | complete and identical | none |
| bias added before the all-reduce on every rank | value and gradient both multiplied by $t$ | the placement is the bug |
| query-key projection replicated under grouped queries | partial over the replica group | all-reduce over the replica group |

The float64 oracle runs each row with the reduction on and off; rows needing none fail by exactly the factor $t$ when it is switched on.

### Sequence Parallelism <a id="tp-sequence" name="tp-sequence"></a>

Tensor parallelism shrinks GEMM features and heads but not the residual stream: after each $g$ all-reduce every rank holds the full $(b, s, d)$ output and saves norms, residual adds and dropout for backward. *Sequence parallelism* (Korthikanti et al., 2022) shards those activations along tokens, so between GEMMs rank $i$ holds only $b \times s/t$ tokens. Norms and residual adds act per token and commute with the split; dropout uses each rank's own random stream (a shared seed would apply the same mask to different tokens), with the from-scratch block offsetting its generator by rank.

Collectives change shape but not volume: forward all-gathers the token shard into $(b, s, d)$, computes, and a reduce-scatter sums row-parallel partials back into a token shard; backward swaps the adjoints (reduce-scatter for the all-gather, all-gather for the reduce-scatter). Each sublayer has one all-gather and one reduce-scatter in each direction — four per sublayer, eight per layer; each moves $(t-1)/t$ of $b s d e$ where a ring all-reduce moves $2(t-1)/t$, so

$$B\_{\text{SP}} = 8\frac{t-1}{t}\\, b s d e,$$

the same bytes, with activation memory reduced between GEMMs. Megatron-LM's count is $34 b s d$ bytes per layer without sequence parallelism and $(10 + 24/t) b s d$ with it; for Qwen3-8B at $d = 4{,}096$, $t = 8$, that is 139 KB against 53 KB per token per layer (the gated MLP adds gate activations at the same $t$ dependence). Full activation recomputation composes, storing only each layer's input ($2d$ bytes per token in bf16) at one extra forward pass of compute. Attention still computes $s \times s$ scores over the full sequence, so sequence parallelism does not shorten the attention term ([Section 23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel)).

PyTorch DTensor states the same placements: `SequenceParallel()` shards norm or dropout activations along sequence while replicating weights; `ColwiseParallel()` and `RowwiseParallel()` shard linear weights and choose input/output layouts, redistributing where the all-gather and reduce-scatter stand; `PrepareModuleInput` and `PrepareModuleOutput` insert redistributions; `loss_parallel()` computes cross-entropy from vocabulary-sharded logits. For `d2l.TransformerBlock` with sequence-sharded input:

```python
from torch.distributed.tensor import Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel, RowwiseParallel, SequenceParallel,
    PrepareModuleInput, parallelize_module)

plan = {
    "attention.W_q": ColwiseParallel(input_layouts=Shard(1)),
    "attention.W_k": ColwiseParallel(input_layouts=Shard(1)),
    "attention.W_v": ColwiseParallel(input_layouts=Shard(1)),
    "attention.W_o": RowwiseParallel(output_layouts=Shard(1)),
    "ffn.W_g": ColwiseParallel(input_layouts=Shard(1)),
    "ffn.W_1": ColwiseParallel(input_layouts=Shard(1)),
    "ffn.W_2": RowwiseParallel(output_layouts=Shard(1)),
    "norm1": SequenceParallel(),
    "norm2": SequenceParallel(),
}
parallelize_module(block, tp_mesh, plan)
```

A `ColwiseParallel` with `Shard(1)` input redistributes the sequence shard to the replicated GEMM input (the all-gather before the column-parallel block); a `RowwiseParallel` with `Shard(1)` output redistributes the partial output to the sequence shard (the reduce-scatter after); `SequenceParallel` norms keep weights replicated with token-sharded activations. `parallelize_module` wraps the styles around `forward` so no line of the block changes.

### The Memory Ledger of a Tensor-Parallel Layer <a id="tp-memory" name="tp-memory"></a>

| quantity | per rank | Qwen3-8B at $t = 8$ |
|---|---|---|
| one layer's weights, bf16 | $2 P\_L / t$ | 48 MB |
| whole model's weights, bf16 | $2 P / t$ | 2.05 GB |
| fp32 training state, if nobody shards it | $16 P / t$ | 16.4 GB |
| fp32 training state with FSDP of degree $k$ | $16 P / (t k)$ | $k = 1$: 16.4 GB; $k = 8/t$: 16.4 GB |
| saved activations per layer with sequence parallelism | $(10 + 24/t)\\, T d$ | 53 KB per token |
| saved activations per layer without sequence parallelism | $34\\, T d$ | 139 KB per token |
| unchunked logits and gradient, vocabulary-parallel head | $10 V T / t$ | 1.55 GB at $T = 8{,}192$ |
| communication per layer per step | $8(t-1) T d e / t$ | 235 MB at $T = 4{,}096$ |

Rows 3 and 4 explain why tensor parallelism and sharded data parallelism are composed: a tensor-parallel rank holds $1/t$ of the parameters and optimizer state, and an FSDP shard over $k$ ranks cuts the remainder by $1/k$, so $t k$ must cover Qwen3-8B's 131 GB (on the eight-GPU node, $t k = 8$ in either ordering). FSDP cannot shard the activations inside a layer; sequence parallelism divides the between-GEMM portion by $t$, leaving attention scores and MLP intermediates. Checkpointing stores $2 T d$ bytes per layer, sharded by $t$ to $2 T d / t$: at $T = 8{,}192$, $d = 4{,}096$, $t = 8$, that is 8 MB per layer and 288 MB for the model, against 2.4 GB with replicated tokens. The checkpointed tensor-parallel block is the layout that fits a long-sequence step on the node: $t$ covers weights and between-GEMM activations, $k = 8/t$ the rest of the state, and a vocabulary-parallel chunked head keeps logits at $1/t$.

### Bytes, FLOPs and the Ratio <a id="tp-ratio" name="tp-ratio"></a>

The bytes of one layer follow from its four all-reduces. A ring all-reduce of $M$ bytes moves $2(t-1)M/t$ bytes per rank; with $M = b s d e$ and four collectives (sequence parallelism splits each into two halves of the same total), the bytes per rank per layer per microbatch are

$$B\_{\text{TP}} = 4 \cdot 2\frac{t-1}{t}\\, b s d e = 8\frac{t-1}{t}\\, b s d e.$$

The arithmetic per rank is $6 b s P\_L / t$ FLOPs — six per parameter per token over forward and backward ([Section 11.6](03_transformers-02-scaling-laws.md#sec_scaling-laws)) — since each rank holds $1/t$ of the layer. On a link of bandwidth $\beta$ and achieved rate $\eta F$, communication takes $B\_{\text{TP}}/\beta$, compute takes $6 b s P\_L/(t \eta F)$, and their ratio is

$$\rho\_{\text{TP}} = \frac{8\frac{t-1}{t}\\, b s d e / \beta}{6 b s P\_L / (t\\, \eta F)} = \frac{4}{3}(t-1)\frac{d e\\, \eta F}{P\_L\\, \beta}.$$

The token count cancels: neither $b$ nor $s$ remains. The ratio grows with $t-1$ (each added rank shrinks arithmetic while the message stays $b s d e$) and with $\eta F$, falls with $P\_L$ (roughly $1/d$) and $\beta$. Attention's own FLOPs lower it by $1/(1+\varepsilon\_a)$ (about 7 percent at 4,096 tokens), and overlapping communication multiplies by $1-f$, which is 0 for tensor parallelism because the next matrix product waits for the sum.

For Qwen3-8B ($P\_L = 193$ million, $d = 4{,}096$, $e = 2$, $\eta F = 200$ TFLOP/s, $\beta = 300$ GB/s per direction on the NVSwitch node):

$$\rho\_{\text{TP}} = \frac{4}{3} \cdot 7 \cdot \frac{4{,}096 \cdot 2}{1.93 \cdot 10^8} \cdot \frac{200 \cdot 10^{12}}{300 \cdot 10^9} \approx 0.26.$$

`axis_ratio` of [Placement of the Parallel Axes](06_hardware.md#subsec_lm_hw_layout) returns the same number for the same $P\_{\text{eff}} = \eta F$ and $\beta$ (its A100 table at 125 TFLOP/s printed 0.16). Across degrees and a NIC twenty times slower (15 GB/s):

| $t$ | $\rho\_{\text{TP}}$ at 300 GB/s | $\rho\_{\text{TP}}$ at 15 GB/s |
|---|---|---|
| 2 | 0.04 | 0.75 |
| 4 | 0.11 | 2.3 |
| 8 | 0.26 | 5.3 |

At $t = 8$ the layer spends a quarter as long sending as computing on NVSwitch, five times as long across the slower link. That is why tensor parallelism stays inside the scale-up domain (Narayanan et al., 2021): crossing a network card turns a fraction of the step into a multiple, and no batch or sequence length changes the number.

### The Latency Floor and Small Messages <a id="tp-latency" name="tp-latency"></a>

The ratio treats an all-reduce as pure bandwidth. With latency $\alpha$, a collective of $M$ bytes takes $\alpha + 2(t-1)M/(t\beta)$, so a layer's four collectives take $4\alpha + B\_{\text{TP}}/\beta$ and

$$\rho\_{\text{TP}} = \frac{4\alpha + 8(t-1) b s d e/(t\beta)}{6 b s P\_L/(t\eta F)} = \frac{4}{3}(t-1)\frac{d e\\, \eta F}{P\_L \beta} + \frac{2 t\eta F \alpha}{3 b s P\_L}.$$

The second term falls as $1/(bs)$ and restores the $b, s$ dependence the bandwidth term cancelled. The two terms are equal at message size

$$M\_{\text{lat}} = b s d e = \frac{t\\, \alpha \beta}{2(t-1)},$$

independent of the model. For $t = 8$, $\alpha = 10\\,\mu\text{s}$ and $\beta = 300$ GB/s, that is 1.7 MB, about a 256-token sequence at width 4,096; a 4,096-token microbatch is 32 MiB, nineteen times larger, and its latency term is 5 percent of the bandwidth term:

| tokens $b s$ | message $b s d e$ | bandwidth term | latency term | total $\rho\_{\text{TP}}$ |
|---|---|---|---|---|
| 64 | 0.5 MB | 0.26 | 0.86 | 1.12 |
| 128 | 1.0 MB | 0.26 | 0.43 | 0.69 |
| 512 | 4.0 MB | 0.26 | 0.11 | 0.37 |
| 4,096 | 32 MiB | 0.26 | 0.013 | 0.27 |

Below roughly a thousand tokens per GPU on this node, the fixed latency of four collectives is a large fraction of the reduced compute: the ratio's independence of $b, s$ holds only in the bandwidth regime. The notebook's two token counts (2,048 and 8,192 per GPU) sit above the floor so a disagreement tests the formula, not the batch. The floor is why tensor parallelism is expensive in the decode tail: a single-token request cannot fill the message, and a layer costing 0.27 of its compute at 4,096 tokens costs more than its compute at 64.

Tensor parallelism is bought for memory first: each rank holds $1/t$ of weights, gradients and optimizer state, and with sequence parallelism also $1/t$ of saved activations and norms. Three further gains follow. The output head can be column-parallel over the vocabulary, so each rank computes $V/t$ logits and `loss_parallel` computes cross-entropy without gathering the $b s V$ tensor, dividing the 12.4 GB logits term of [Section 23.2](#sec_lm_fsdp) by $t$ (Qwen3-8B's 151,936 divides by 2, 4 and 8; otherwise pad and mask). Each rank reads $1/t$ of the layer's weights per token, which matters when the batch is small and weight reads bound the step. And because $\rho\_{\text{TP}}$ does not depend on tokens, tensor parallelism has no critical token count: on a fast link communication is a fixed small fraction at any batch, so a smaller global batch hides communication than the data-parallel ratio allows. In a combined TP-DP layout the data-parallel all-reduce volume per GPU also falls with $t$, so the minimum global batch for an overlapped step falls as $t$ rises.

The vocabulary-parallel head replaces an activation all-reduce with scalar ones. A column-parallel head gives rank $i$ the $V/t$ columns $W\_{\text{head},i}$ and logits $L\_i = X W\_{\text{head},i}$ with no collective. The cross-entropy needs $\log \sum\_v e^{L\_{\text{row},v}}$, a sum over ranks: every rank takes its slice maximum, the group does an all-reduce max, each rank sums shifted exponentials of its slice, and a second all-reduce sums the partials. This is the exact log-sum-exp at the cost of two scalar all-reduces per row ($2bs$ values instead of $bsV$) and no logit gather. The loss is the mean of $\log \sum\_v e^{L\_{\text{row},v}} - L\_{\text{row},y}$; the rank owning target column $y$ subtracts its logit, and each rank gets $\bar L\_i = (\mathrm{softmax}(L)\_{:,i} - \mathbf{1}[y \in i])/N$. The head's backward is the ordinary column-parallel backward: $\bar W\_{\text{head},i} = X^{\mathsf{T}} \bar L\_i$ is local, and the input gradient $\sum\_i \bar L\_i W\_{\text{head},i}^{\mathsf{T}}$ is summed by one $f$ all-reduce. When $V$ is not divisible by $t$, slices are padded and padded columns masked to $-\infty$ before the maximum and zeroed after the exponential, contributing nothing to loss or gradient. This is the machinery behind `loss_parallel()`.

The split stops where its ratio stops fitting the link. [Placement of the Parallel Axes](06_hardware.md#subsec_lm_hw_layout) takes a threshold $\varepsilon = 0.15$ after overlap; on the 300 GB/s NVSwitch row, $t = 2$ and $t = 4$ sit below it and $t = 8$ above, while on a 15 GB/s link even $t = 2$ is exposed. The degree is capped by granularity: attention splits by whole query heads ($H = 32$), a row-parallel matrix by whole features, the output head by whole vocabulary entries, with padding otherwise; narrower shards lower GEMM efficiency $\eta$, raising the ratio again. Splitting tensor parallelism across nodes "because memory is needed" is the mistake this ratio names: FSDP, pipeline stages or data-parallel replicas could supply memory without a per-layer all-reduce on the network. Composed layouts are the subject of [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism).

### Numerics: Summation Order and Bitwise Agreement <a id="tp-numerics" name="tp-numerics"></a>

Tensor parallelism changes the last bits even when the math is exact. Every all-reduce sums $t$ partials in a ring order that differs from a single process's and from other degrees; floating-point addition is not associative, so $\sum\_{i=0}^{t-1} z\_i$ can differ by one ulp between degrees and between runs whose ring start rotated. In bf16 the ulp is large enough to be visible; in float64 the relative difference is about $10^{-16}$, which is why the oracle's tolerance is $10^{-9}$. Gradients differ twice over: inputs are summed by $f$'s all-reduce, and parameter gradients are computed from the summed activations, so a one-ulp forward difference propagates.

Consequences: a correctness test uses a tolerance scaling with degree and dtype, not bitwise equality (which passes at $t = 1$ and fails at larger degrees for correct code). Bitwise reproducibility across restarts requires fixing the reduction order — ring start, tree shape, rank-to-device mapping — since collectives are deterministic for a given algorithm and rank order but not across world-size or rank-assignment changes. A benchmark comparing implementations at the same degree compares reduction order as well as speed; a one percent loss difference on a short run is within noise, while that difference against a float64 oracle is a bug. The notebook prints the maximum absolute difference between degrees, shows it grows with $t$ and in bf16, and runs `torch.autograd.gradcheck` on $f$ and $g$ in float64.

### What the Notebook Measures <a id="notebook-63" name="notebook-63"></a>

The notebook asks whether a two-way tensor-parallel block matches one process in output and every gradient, and whether step times at TP degrees 2, 4 and 8 of Qwen3-8B follow the ratio. The oracle `d2l.TPBlock.from_reference` runs on two- and four-rank gloo float64 groups against the single-process `d2l.TransformerBlock`; outputs and every parameter gradient agree within $10^{-9}$ relative, the four-rank case exercises replicated key-value heads, `torch.autograd.gradcheck` passes on $f$ and $g$, the counter-example equals the hand-computed off-rank sum, and `CommCounter` bytes equal the formula. With `sequence_parallel=True`, outputs match the reference, saved bytes match $(10 + 24/t) b s d$ up to gate activations, and a same-seed cell shows dropout masks repeating across shards where the rank-offset generator does not. T3 runs measure step time and exposed fraction at degrees 1, 2, 4, 8 with FSDP over the remaining ranks, at two token counts per GPU; profiler bytes match within 1%, and a DTensor `parallelize_module` run cross-checks the block. T1 runs the float64 gloo cases and skips timing. Claims: the block matches the reference, bytes equal the formula, and the exposed fraction agrees across token counts as the cancellation of $b$ and $s$ predicts.

### Summary <a id="summary-3" name="summary-3"></a>

- Column-parallel linears shard output features (no forward collective); row-parallel shards input features (one all-reduce). Conjugate operators $f$ (identity forward, all-reduce backward) and $g$ (all-reduce forward, identity backward) make the pair exact; each layer has four all-reduces of $b s d$ elements. Deleting $f$'s backward leaves rank $i$'s input gradient wrong by exactly the off-rank terms.
- Attention splits query heads; key-value heads split when $t \mid H\_{kv}$ and replicate otherwise, with gradients summed over the replica group. A replicated parameter needs an all-reduce iff each rank's loss depends on it through a different part of the computation; otherwise an extra all-reduce multiplies by $t$.
- Sequence parallelism replaces each all-reduce by a reduce-scatter and all-gather over the sequence, token-shards norms, residual adds and dropout, and leaves bytes unchanged; saved activations fall from $34 b s d$ to $(10 + 24/t) b s d$ bytes per layer.
- $\rho\_{\text{TP}} = (4/3)(t-1) d e \eta F/(P\_L \beta)$ is independent of $b$ and $s$, rising with degree and GPU rate and falling with bandwidth and layer width; Qwen3-8B at $t = 8$, 200 TFLOP/s gives 0.26 on a 300 GB/s link and 5.3 at 15 GB/s. The latency floor adds $2 t \eta F \alpha/(3 b s P\_L)$, and $4L\alpha$ is fixed per step.
- The memory ledger divides weights, FSDP state ($16P/(tk)$), sequence-parallel activations and vocabulary-parallel logits by $t$; tensor parallelism stays inside the scale-up domain. Numerics change in the last bits: tests carry a degree- and dtype-scaled tolerance, and bitwise reproducibility needs a fixed reduction order.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(derive) Bytes with and without sequence parallelism.** Derive $B\_{\text{TP}}$ for the four all-reduces, show sequence parallelism leaves bytes unchanged, and add full activation recomputation's extra FLOPs and saved bytes at $t = 8$.
1. **(derive) Minimum global batch.** A 512-GPU job uses TP degree $t = 1, 2, 4, 8$ and DP over $512/t$; derive the minimum global batch hiding the gradient all-reduce and explain why it falls with $t$.
1. **(measure) Where the exposed fraction crosses 15 percent.** Sweep TP degree, find the crossing, compare with the NVSwitch and PCIe-pair predictions, and choose a degree per row.
1. **(measure) Activation bytes with and without sequence parallelism.** Measure `saved_bytes` per layer at $t = 2, 4, 8$ and compare with $34 b s d$ and $(10 + 24/t) b s d$.
1. **(check) Replicated norm weight gradient.** Add an all-reduce to `norm1.weight`'s gradient without sequence parallelism, show it is $t$ times the reference, then enable sequence parallelism, remove it, and show weights diverge across ranks.
1. **(code) Replicated key-value heads.** With four query heads, two KV heads and $t = 4$, implement the replica-group all-reduce and verify gradients against the single-process block.
1. **(code) A vocabulary-parallel head.** With $V = 151,936$ and $t = 24$, derive padding waste, implement the head with `loss_parallel`, and show masked padded logits leave loss and gradients unchanged.
1. **(measure) Degree difference in bf16 and float64.** Run `TPBlock` at degrees 1, 2, 4, 8 in both dtypes and tabulate maximum output differences; state the tolerance each dtype needs.
