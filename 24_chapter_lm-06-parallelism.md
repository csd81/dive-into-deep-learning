# Parallelism Beyond One Node <a id="chap_lm_parallelism" name="chap_lm_parallelism"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Multi-Node Jobs and Hang Diagnosis](#sec_lm_multinode_jobs)
- [Sharded Data Parallelism at Scale](#sec_lm_fsdp)
- [Tensor and Sequence Parallelism](#sec_lm_tensor_parallel)
- [Pipeline Parallelism](#sec_lm_pipeline_parallel)
- [Context Parallelism](#sec_lm_context_parallel)
- [Expert Parallelism](#sec_lm_expert_parallel)
- [Composed Parallelism and Topology](#sec_lm_composing_parallelism)
- [Profiling and Performance Debugging of Distributed Runs](#sec_lm_distributed_profiling)
- [Checkpoints at Scale](#sec_lm_checkpoints)
- [Failures, Elasticity and Goodput](#sec_lm_long_runs)

The reader ran DDP on four GPUs in [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise) and FSDP once, on two GPUs, in [Section 13.7](19_chapter_computational-performance.md#sec_sharding); an 8B model's 128 GB of training state fits no card, so the state is cut up and the pieces must talk, across machines, for weeks, while the hardware fails under them.

A cluster changes the arithmetic in three ways at once. The first is memory. A training step for an 8-billion-parameter model holds 16 bytes per parameter: two bytes for each bf16 weight, two for its gradient, eight for Adam's two fp32 moment estimates, and four for the fp32 master weight. That is 128 GB before any activations, and no accelerator has room for it. The state must be cut into pieces, one per rank, and the pieces have to meet again whenever a layer needs a weight its rank does not own. The second is coordination. Processes on different machines have no shared memory and no common view of the world: they must agree on their names, their groups, and the order of every collective they perform, and a disagreement does not slow them down, it stops all of them at once. The third is failure. A run long enough to train a language model spends days using hundreds or thousands of accelerators, and when single nodes fail at even a modest rate, a job's time to first failure falls in proportion to the number of nodes it uses. A design that ignores this produces a fast step that never finishes a training run.

The sections that follow take these three problems in the order in which a reader building a distributed trainer meets them. [Section 23.1](#sec_lm_multinode_jobs) shows how one job is started on two machines and how to read the state of a frozen one. [Section 23.2](#sec_lm_fsdp) extends the sharded training state of [Section 13.7](19_chapter_computational-performance.md#sec_sharding) across nodes and hides the gathers behind compute. [Section 23.3](#sec_lm_tensor_parallel) splits individual weight matrices and the sequences that pass through them. [Section 23.4](#sec_lm_pipeline_parallel) cuts the model into stages and asks how much of a pipeline idles. [Section 23.5](#sec_lm_context_parallel) divides one long sequence's attention across GPUs without changing its answer. [Section 23.6](#sec_lm_expert_parallel) places mixture-of-experts weights on separate ranks and prices skewed routing. [Section 23.7](#sec_lm_composing_parallelism) combines the axes on sixteen GPUs and asks whether a cost model can rank layouts before they run. [Section 23.8](#sec_lm_distributed_profiling) looks for the time that a prediction did not account for. [Section 23.9](#sec_lm_checkpoints) asks how often to save, how cheaply, and how to resume on different hardware. [Section 23.10](#sec_lm_long_runs) closes with what fails at thousands of GPUs and what fraction of a cluster-hour becomes training. The chapter ends with assignment A6b, which assembles tensor- and pipeline-parallel blocks verified against a single GPU, a schedule simulator within ten percent of a measured bubble, and a kill-and-resume across a change of world size.

The sections assume that the reader has met data parallelism on one node ([Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise)), sharded training state on one node ([Section 13.7](19_chapter_computational-performance.md#sec_sharding)), and the alpha-beta performance model and roofline of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model). Hardware numbers and the vocabulary of links and switches come from [Chapter 22](24_chapter_lm-05-hardware.md#chap_lm_hardware). Where a section refers to a collective's volume or a data-parallel cost, the formulas are those of [Ring Allreduce](19_chapter_computational-performance.md#subsec_mg-ring) and Table: The collective operations behind data-parallel and sharded training; neither the ring nor DDP is re-taught here.

Two conventions run through the chapter. Every section's cost function `*_costs(shape, par, ...)` returns a dictionary with the keys `comm`, `mem` and `flops`, per GPU per step, and every section prints a table of prediction against measurement. The interconnect of the node a run lands on is unknown until its `topo.txt` is read, so predictions usually carry two rows, one for a node with an NVLink switch and one for a node whose GPUs are joined in PCIe pairs; the committed topology decides which row is reported as the measurement's explanation. Every section also has a reduced path that runs on one machine: loopback CPU ranks with gloo in float64, a single GPU, or the two-GPU reference pair. The experiments that need NCCL or several nodes replay committed bundles, and the notebook says so where it does. All code is checked against `torch==2.15.0`; the APIs named in this chapter -- `init_device_mesh`, `fully_shard`, `parallelize_module`, `context_parallel`, `torch.distributed.pipelining`, `torch.distributed.checkpoint` and the flight recorder -- follow that version's documentation.

Running examples use the shape of Qwen3-8B (36 layers, width 4,096, 32 query heads and 8 key-value heads of dimension 128, feed-forward width 12,288, untied output head) for derivations and for the multi-GPU runs, with random weights where a checkpoint is not the point; the expert-parallel profiles use Qwen3-30B-A3B, and correctness is checked against a float64 stack of `d2l.TransformerBlock` on the CPU. The T1 reductions train the reference model of [Section 21.2](24_chapter_lm-04-pretraining.md#sec_lm_reference_model).

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read the *Ultra-Scale Playbook*, the NCCL user guide and the Holistic
Trace Analysis documentation. Between them they cover how a large run is laid
out across the axes, what the collective library does on the wire, and how to
read a distributed trace. The chapter has no notebook of further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) gives its [second assignment](https://github.com/stanford-cs336/assignment2-systems) to systems: students profile a model, write FlashAttention-2 in Triton and reason about multi-GPU communication. It is the closest companion to [Section 23.8](#sec_lm_distributed_profiling) and [Section 23.3](#sec_lm_tensor_parallel).
- [CMU 11-868: Large Language Model Systems](https://llmsystem.github.io/llmsystem2026spring/) teaches GPU programming, GPU acceleration and distributed training in the order of this chapter, with lectures on MoE, serving and attention sinks.
- The syllabus of [Scalable AI at Berkeley](https://scalable-ai.eecs.berkeley.edu/assets/syllabus.pdf) covers hardware constraints and interconnect topology, and gives each group of students one server with eight GPUs, the kind of machine whose layout [Section 23.7](#sec_lm_composing_parallelism) ranks.

**Parallel strategies**

- The [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) walks through data, tensor, pipeline and context parallelism, ZeRO and the measurements behind each choice; read it beside [Section 23.2](#sec_lm_fsdp) to [Section 23.5](#sec_lm_context_parallel) and [Section 23.6](#sec_lm_expert_parallel).
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) derives the arithmetic of sharded training in its [sharding](https://jax-ml.github.io/scaling-book/sharding/) chapter, the counterpart of [Section 23.3](#sec_lm_tensor_parallel) and [Section 23.5](#sec_lm_context_parallel).
- The [Megatron Core developer guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html) documents the choices of the production implementation, and [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) derives them; both accompany [Section 23.3](#sec_lm_tensor_parallel) and [Section 23.4](#sec_lm_pipeline_parallel).
- [TorchTitan](https://github.com/pytorch/torchtitan) is PyTorch's platform for pretraining at scale: its recipes are the executable form of the configurations of [Section 23.7](#sec_lm_composing_parallelism), and its [debugging notes](https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md) accompany [Section 23.8](#sec_lm_distributed_profiling).
- [DeepEP](https://github.com/deepseek-ai/DeepEP) holds the GPU-initiated dispatch and combine kernels for expert parallelism; it requires Hopper or newer, so it is described rather than run in [Section 23.6](#sec_lm_expert_parallel).

**Collectives, jobs and debugging**

- The [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) documents the environment variables and transport choices that [Section 23.1](#sec_lm_multinode_jobs) reads, and [nccl-tests](https://github.com/NVIDIA/nccl-tests) measures the two bandwidths the chapter uses.
- [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html) documents `all_to_all_single`, the [DeviceMesh tutorial](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html) lays out named axes, and the `torchrun` [elastic run](https://docs.pytorch.org/docs/stable/elastic/run.html) page covers the world-size changes of [Section 23.10](#sec_lm_long_runs).
- [Holistic Trace Analysis](https://github.com/facebookresearch/HolisticTraceAnalysis) and its [documentation](https://hta.readthedocs.io/) give the breakdown that [Section 23.8](#sec_lm_distributed_profiling) reimplements, with [Perfetto](https://ui.perfetto.dev/) as the viewer and the [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html) as the collector.
- The [Machine Learning Engineering Open Book](https://github.com/stas00/ml-engineering) of Stas Bekman has practical chapters on benchmarking, debugging and fault tolerance that accompany [Section 23.1](#sec_lm_multinode_jobs) through [Section 23.10](#sec_lm_long_runs).

**Checkpoints and reliability**

- [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) and its [recipe](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html) document `save`, `load`, `async_save` and resharding, the interfaces of [Section 23.9](#sec_lm_checkpoints).
- [torchft](https://github.com/pytorch/torchft) implements replica-group fault tolerance, the demonstration of [Section 23.10](#sec_lm_long_runs).
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) reports the 419-interruption table, [Revisiting Reliability in Large-Scale Machine Learning Research Clusters](https://arxiv.org/abs/2410.21680) fits rates and projections, and [MegaScale](https://arxiv.org/abs/2402.15627) describes health checks and hot spares; read them with [Section 23.10](#sec_lm_long_runs).
- [Pollux](https://arxiv.org/abs/2008.12260) gives the origin of goodput, and [Oobleck](https://arxiv.org/abs/2309.08125) and [Bamboo](https://arxiv.org/abs/2204.12013) the pipeline-template and preemptible-instance recoveries named in [Section 23.10](#sec_lm_long_runs).

## Multi-Node Jobs and Hang Diagnosis <a id="sec_lm_multinode_jobs" name="sec_lm_multinode_jobs"></a>

The recipe of [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise) began with a single command on a single machine, `torchrun --standalone --nproc_per_node=4 train.py`, and ended with a printed loss. Put the same command in a script and submit it to two machines, four GPUs each, and the terminal shows the same kind of loss on both machines. Nothing raises an error. Each process has a consistent view of a four-rank world, every collective it issues has four participants, and every step time is the step time of four GPUs. The eight GPUs are busy, and yet the job is two independent experiments that happen to share a name: no gradient, no parameter and no byte has crossed between the machines.

The people who notice the mistake fix the launch. A second run is less lucky. In the new run one worker, deep inside the step, takes a branch that issues the all-reduce for the last transformer block before the all-reduce for the first block. Every rank still issues the same number of collectives of the same kind on the same device. If the two buffers happen to have the same count and dtype, the job finishes without a warning, two layers' gradients are averaged with the wrong partners, and the loss still falls. If the counts differ, all eight ranks block in their second collective and the job sits silent until the process-group timeout expires. Neither failure announces itself with a message that names the mistake; both are consequences of facts about a distributed job that no single process can see on its own.

This section is about those facts. A job across machines is a set of processes that must agree on their ranks, their groups and the order of every collective, and when they disagree the job hangs rather than fails. The first half builds the machinery that makes agreement possible and testable: rendezvous, device meshes and rank-tagged logs. The second half derives what happens when agreement fails, and reads the two tools that name the culprit: the NCCL flight recorder and the transport header that `NCCL_DEBUG=INFO` prints. DDP itself, bucketing and the ring all-reduce were taught in [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise) and [Section 13.5](19_chapter_computational-performance.md#sec_multi_gpu) and are not taught again here.

### Two Nodes, Two Jobs <a id="two-nodes-two-jobs" name="two-nodes-two-jobs"></a>

Start with the failure in slow motion. On one node the command `torchrun --standalone --nproc_per_node=4 train.py` does three things: it starts a local rendezvous server, it launches four worker processes, and it tells each worker its global rank among four and its local rank among the four GPUs. `--standalone` is shorthand for `--nnodes=1` and a rendezvous endpoint on `localhost`; it is a promise to torchrun that this node is the whole job. Run the same command on a second node and the promise is made twice, independently. Node 0 hosts a rendezvous for ranks 0 to 3; node 1 hosts a different rendezvous, also for ranks 0 to 3. Both jobs initialize their process groups, both compute a loss, both run the backward pass and both all-reduce gradients among their own four workers. A process on node 0 and a process with the same rank on node 1 never meet: they query different rendezvous servers, so they never learn about each other, and each of them is right about the world it sees.

What makes this failure instructive is how well it hides. The step time is the step time of the four-GPU case measured in [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise); the loss curve is the loss curve of the same four-GPU run; memory, GPU utilization and log output all look healthy. The only numbers that disagree are the ones a reader has to look for: `dist.get_world_size()` prints 4 on every rank although eight GPUs are in use, and the hostnames gathered from the ranks contain one distinct name instead of two. A job that ignores its environment fails silently in the same way any other silent numerical bug does: the result looks reasonable and is wrong.

The second failure is the one that shapes the rest of this section. A collective is matched to the collective of another rank by its position in the sequence issued on a communicator, not by its call site. Two call sites that issue the same kind of collective with the same count and dtype are interchangeable from the point of view of the communication library. Suppose rank 0 issues an all-reduce on a buffer holding the gradient of the first block and then an all-reduce on the gradient of the last block, while rank 1 issues the same two collectives in the opposite order, and suppose both buffers have the same shape (the two blocks of a transformer are usually identical). Both ranks' first collectives match each other and both second collectives match each other. The job completes and produces gradients that are sums of the wrong pair of tensors; no process reports an error, and the loss may even decrease, because the averaged gradient still points roughly downhill. Change one buffer's count and the same swap turns into a hang: rank 0 waits in its first collective for a partner that rank 1 will only reach after its own first collective completes, and neither can proceed. The next section states the rule precisely; here it is enough to see that a launch bug and a collective-order bug are the two ends of a single requirement, that every rank holds the same picture of the job.

There are three things a rank must agree on with every other rank. It must agree on identity and membership: how many ranks there are, which rank it is, which machine it is on, and which process group it belongs to. It must agree on structure: which ranks share an axis of a mesh and which collectives those groups perform. And it must agree on history: the sequence of collectives issued on each communicator, in order. The rest of the section builds one tool for each agreement. Rendezvous and the launcher make identity and membership true by construction; device meshes make structure explicit and checkable; rank logs make history visible; and the flight recorder and the transport header diagnose the cases where one of the three was broken.

### Rendezvous: Launching One Job on Several Machines <a id="rendezvous" name="rendezvous"></a>

For two nodes to run one job, every worker must contact the same rendezvous endpoint, and every node must be told which node it is. The first pattern with `torchrun` passes both on the command line. On node 0:

```bash
torchrun --nnodes 2 --node_rank 0 --nproc_per_node 4 \
    --rdzv_backend c10d --rdzv_endpoint 10.0.0.10:29500 \
    train.py --steps 50
```

and on node 1 the same command with `--node_rank 1` and the same endpoint.

```bash
torchrun --nnodes 2 --node_rank 1 --nproc_per_node 4 \
    --rdzv_backend c10d --rdzv_endpoint 10.0.0.10:29500 \
    train.py --steps 50
```

`--nnodes` is the total number of machines in the job, `--node_rank` is this machine's index among them, `--nproc_per_node` is the number of workers this machine starts, and `--rdzv_endpoint` is the address and port of the rendezvous store. `--rdzv_backend c10d` names the store implementation that PyTorch ships (an etcd store is the alternative for a persistent cluster service). The endpoint must be reachable from every node and must be the same string everywhere; the port must be free on the host that owns the address. A node that starts with the wrong `--nnodes` waits for a worker that never comes; a node that starts with a duplicate `--node_rank` announces workers that collide with another node's workers in the store. Both show up as an error in the launcher or a hang in the first collective, never as a wrong answer.

The fixed `--nnodes` form is the simplest contract, and it is also the strictest: the job starts when exactly that many nodes have appeared, and a node that dies before all have appeared is replaced only by starting the launcher again. PyTorch's `torchrun` also accepts an elastic form. `--nnodes 2:4`, `--rdzv_id job42` and the same endpoint let the rendezvous handler admit between two and four nodes: the job starts as soon as two nodes have joined, further nodes that arrive before or during the job are admitted as a larger world, and a node that restarts rejoins the same rendezvous under the same `rdzv_id`. `--rdzv_conf timeout=60` bounds how long a joining node waits at the rendezvous barrier, and `--max_restarts` bounds how many times the agent restarts local workers after a failure. Two jobs that share a store must use different `rdzv_id` values; with the same id they see each other's agents as peers and the two jobs merge into one world, which is the `--standalone` mistake at a larger scale.

An elastic job's world size is a fact of each launch, not a constant of the configuration: a worker must read `WORLD_SIZE` and `RANK` at startup and derive the shape of every mesh from them rather than from a hard-coded number. One of the essential checks of [Section 23.10](#sec_lm_long_runs) is resuming a checkpoint at a different world size, and that is only possible when no layer's code has assumed the size of the previous launch.

Under the hood, the `c10d` rendezvous backend keeps a small key-value store named by the endpoint. Each node's agent registers itself with `--node_rank` and reads the set of registered nodes to compute this launch's world size and each node's rank offset; it then starts `--nproc_per_node` workers and writes `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `LOCAL_WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT` into their environment. The store is a coordination point, not a data path: once the workers have read their assignments and initialized their process groups, the store is consulted again only at the next rendezvous. That is why the endpoint can live on an ordinary management node and why its port must be reachable, but need not be fast.

| launch form | who assigns ranks | world-size change | typical use |
|---|---|---|---|
| `torchrun --standalone` | local launcher, one node | none | notebook, single node |
| `torchrun --nnodes N --node_rank i --rdzv_endpoint` | rendezvous store | fixed | batch job, fixed allocation |
| `torchrun --nnodes N --rdzv_id ... --rdzv_endpoint` (elastic range) | rendezvous store, per launch | between restarts | preemptible or elastic jobs |
| SLURM `srun` with `SLURM_PROCID` | scheduler | fixed within allocation | cluster batch script |

Three of the five worker variables have a second, implicit meaning that is easy to miss. `LOCAL_RANK` is not merely an index for logging; it is the device ordinal. A framework that reads `LOCAL_RANK` and calls `torch.cuda.set_device(local_rank)` binds the process to GPU `local_rank`, and the collective backend uses that binding for its first communicator. A worker that calls `torch.cuda.current_device()` before setting it may get device 0 on every rank; every rank then initializes NCCL on GPU 0, and on a node with four workers either the second initialization fails with a device conflict or four processes share one GPU and run out of memory. `WORLD_SIZE` and `RANK`, in contrast, are consumed by `init_process_group` and by every mesh, so a mismatch between the launcher's values and the mesh's expected product fails at the first collective rather than at the first memory allocation.

On SLURM, the second launch form has its own convention for the local rank: `SLURM_LOCALID` numbers the tasks within a node in the order the scheduler places them, which matches the GPU ordering on a homogeneous node but is not guaranteed on a node with a different GPU numbering. The robust script selects the device from `CUDA_VISIBLE_DEVICES` or from the scheduler's device mapping only after checking that the visible count equals `SLURM_NTASKS_PER_NODE`, rather than trusting the ordinal.

The older static form passes the same information through environment variables and has no rendezvous store: set `MASTER_ADDR` and `MASTER_PORT` on every node, start `torchrun` or the workers with a fixed `--nnodes` and `--node_rank`, and call `dist.init_process_group("nccl")`, which reads `env://` by default. The elastic launcher also sets these variables for its workers, so a script that uses `init_process_group` without arguments works with both patterns. What it cannot do without the launcher's help is discover the world: rank, local rank and world size are assigned, not computed from the hardware.

The assignment is the contract every later line of code relies on. Each worker receives five variables:

| variable | meaning |
|---|---|
| `RANK` | global rank in $0 \ldots \text{world\\_size} - 1$ |
| `LOCAL_RANK` | index among the workers on this node, also the GPU index to select |
| `WORLD_SIZE` | total number of workers in the job |
| `LOCAL_WORLD_SIZE` | number of workers on this node |
| `MASTER_ADDR`, `MASTER_PORT` | address of the rendezvous or the static master |

The process-group backend is chosen by the script, not by the launcher: `nccl` for GPU collectives, `gloo` for CPU collectives and for the loopback tests in this chapter. A worker selects its device before any collective, because NCCL binds a process to the device it has initialized, and a process that touches GPU 0 before selecting GPU 3 will use the wrong one. The smallest complete worker is therefore five lines:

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

The same script launched with the two commands above prints ranks 0 to 3 on node 0 and ranks 4 to 7 on node 1, with local ranks 0 to 3 on both hosts. Printed in one merged log, those eight lines are already a first diagnostic: they contain the world size and the mapping from rank to host that every later check uses.

A SLURM cluster starts the same job in one of two ways. The first keeps one `torchrun` per node, which is the pattern above inside a batch script: allocate nodes with `#SBATCH --nodes=2`, `#SBATCH --ntasks-per-node=1` and `#SBATCH --gpus-per-node=4`, compute the master address from the allocation with `scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1`, and run `srun torchrun --nnodes="$SLURM_NNODES" --node_rank="$SLURM_NODEID" --nproc_per_node=4 --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" train.py`. The second lets SLURM start one process per GPU and has no `torchrun` at all: allocate `--ntasks-per-node=4 --gpus-per-task=1` and let the script set `RANK="$SLURM_PROCID"`, `LOCAL_RANK="$SLURM_LOCALID"`, `WORLD_SIZE="$SLURM_NTASKS"` and the master variables before `init_process_group("nccl")`. The second form is shorter but moves the rank arithmetic into the script; mixing the two, for example SLURM starting four tasks per node while each task also runs `torchrun --nproc_per_node=4`, starts sixteen workers per node in four independent worlds and is the `--standalone` mistake wearing a scheduler's clothes.

The book wraps both forms, and the local and `ssh` forms, in one launcher:

```python
res = d2l.launch(TRAIN_SCRIPT, nodes=2, gpus_per_node=4,
                 env={"NCCL_DEBUG": "INFO"}, tag="two-node")
res.raise_for_status()                 # raise if any rank exited nonzero
print(res.rank0_stdout())              # node 0, rank 0
logs = res.logs(align=True)            # parsed rank-tagged records, clocks aligned
info = res.nccl_info()                 # transport summary from the NCCL header
```

`d2l.launch(script, nodes, gpus_per_node, **env)` writes the script into the run directory and starts it in one of four modes: `torchrun` on the local machine, `slurm` through a generated `sbatch` script, `ssh` to a list of hosts, or `loopback` with gloo on CPU ranks for tests. It sets the environment variables the mode needs, including both spellings of the flight-recorder dump path when the installed PyTorch uses a different one, and it returns a `LaunchResult`. The result carries the per-rank standard output and standard error, the rank logs, the captured NCCL header, the flight-recorder dumps and a `meta.json` with the command, the hostnames and the world size; the four methods used above read those files and raise or parse as their names say. Before starting anything the launcher checks that the GPUs it is about to use are idle and not held by a leftover process from the last failed run, and after a failure or a timeout it kills the local process group rather than leaving zombie ranks that will poison the next attempt on a shared node. A production cluster does the same job with an epilog that cleans the allocation; the launcher's version is what makes a notebook cell repeatable.

Two conditions of the launcher are worth stating because they are not checked by software. The run directory must be shared by every node: the worker script is written there by rank 0 and read there by every other rank, and a node whose view of the directory is a local copy fails with a missing-file error or, worse, with a stale copy of the previous script. The launcher's hostname list must match the hosts that the scheduler actually allocated: an `ssh` launch with a wrong name starts a job on a machine that is not in the allocation while the intended node sits idle.

### Device Meshes and Node Locality <a id="device-meshes" name="device-meshes"></a>

Rendezvous gives every worker a single integer, its global rank, and a process group that contains all of them. Every parallel strategy in the rest of the chapter wants something finer: data parallelism wants groups of ranks that share a replica's shard, tensor parallelism wants groups that hold the pieces of one weight matrix, pipeline parallelism wants a group ordered by stage. A device mesh is the object that names these groups on axes of a shaped grid of ranks.

`init_device_mesh(device_type, mesh_shape, mesh_dim_names=...)` lays the global ranks over a row-major array of the given shape. With sixteen ranks on two nodes of eight GPUs, the call

```python
mesh = init_device_mesh("cuda", (2, 8), mesh_dim_names=("dp", "tp"))
```

assigns rank $r$ the coordinates $(\lfloor r/8 \rfloor, r \bmod 8)$: the `dp` axis has size 2 and stride 8, the `tp` axis has size 8 and stride 1. The group along `tp` at coordinate $\text{dp} = 0$ is ranks 0 to 7; the group along `tp` at $\text{dp} = 1$ is ranks 8 to 15; the group along `dp` at $\text{tp} = j$ is ranks $\\{j, 8 + j\\}$. `mesh["dp"]` is the submesh for one axis, `mesh.get_group("dp")` is the process group of that axis, and `dist.get_process_group_ranks(group)` prints the ranks in it. Later sections pass these submeshes to `fully_shard`, `parallelize_module` and the pipeline schedule; the mesh is the one object through which the layout of a run is described.

Whether a group stays inside one node decides which links its collectives use: ranks in one node talk over NVLink or PCIe, ranks in different nodes talk over the network. Rank numbers assigned by the launcher run over the nodes first, so a group is intra-node when all its ranks fall in the same block of `gpus_per_node` consecutive ranks. For a mesh of shape $(d\_1, \ldots, d\_k)$, row-major order gives axis $a$ the stride $s\_a = d\_{a+1} \cdots d\_k$: the members of a group along axis $a$ differ from one another by multiples of $s\_a$. The span of those ranks is at most $d\_a s\_a - 1$, so $d\_a s\_a \le \text{gpus\_per\_node}$ is necessary for every group to fit, but it is not sufficient: a group can start near the end of a node's rank block and cross the boundary. The exact test is to check, for every group, whether all member ranks map to the same host (or equivalently the same block of `gpus_per_node` ranks). The hostname check below does that at runtime.

For example, on three nodes of eight GPUs, a row-major mesh of shape $(4, 3, 2)$ has middle-axis size 3 and stride 2, so the product is 6, at most 8. Yet the group with outer coordinate 1 and inner coordinate 0 contains ranks 6, 8 and 10; it crosses the node boundary between ranks 7 and 8. Product alone cannot establish locality.

Two examples on two nodes of eight GPUs make the test concrete. For the $(2, 8)$ mesh above, `dp` groups span the two hosts and `tp` groups are each inside one host. For a $(4, 4)$ mesh on the same two nodes, the contiguous `tp` groups are each inside a node, while `dp` groups cross nodes. Swapping the axes to $(8, 2)$ makes the first-axis groups cross nodes as well. In every case the hostname check, rather than the product bound, decides locality.

A mesh is more than a lookup table from an axis to a rank list: it is the object through which the strategies of the rest of the chapter refer to groups, and its shape fixes both the group membership and the order inside a group. For a mesh of shape $(d\_1, \ldots, d\_k)$, the coordinate of rank $r$ is $(\lfloor r / s\_1 \rfloor, \ldots, r \bmod d\_k)$ with the row-major strides $s\_a = \prod\_{b \gt a} d\_b$, and the group along axis $a$ at coordinates of the other axes is the set of ranks that share those coordinates and vary the $a$-th. Two consequences follow. First, changing the order of the axes changes the groups without changing the shapes: a $(2, 8)$ mesh and an $(8, 2)$ mesh both have sixteen ranks, but the eight-rank groups of the first are contiguous and those of the second are strided. Second, a submesh keeps the parent's rank order: `mesh["tp"]` on the $(2, 8)$ mesh is a mesh of shape $(8,)$ whose group at the first coordinate is `[0, ..., 7]` and whose group at the second is `[8, ..., 15]`, and its `get_group(0)` and `get_group(1)` are two distinct process groups. `mesh["dp", "tp"]` slices two axes at once and returns the submesh of ranks that share the remaining coordinates; `mesh._flatten()` collapses all axes into a single group whose members keep the row-major order, which is what a data-parallel group of all ranks should be.

The layout rule for the chapter is to give each strategy the axis whose groups have the locality its traffic needs. Tensor parallelism exchanges an activation-sized tensor at every layer, so its groups stay inside one node on the NVLink switch; data parallelism exchanges one gradient-sized tensor per step, which is smaller in frequency and can cross nodes; context parallelism exchanges keys and values block by block around a ring, so its group should stay inside a node when the sequence is short enough to fit one, and crosses nodes when it is not. Pipeline parallelism's groups are point-to-point between consecutive stages and prefer a path that matches the stage split: a stage on one node, adjacent stages on adjacent nodes. Those preferences are qualitative; [Section 23.7](#sec_lm_composing_parallelism) turns them into a cost model that ranks layouts quantitatively.

The mesh also settles a question that a process group alone leaves open: which ranks are responsible for what. A rank does not need the mesh to call a collective on a group, but it does need the mesh to know the index of its own coordinate on each axis, which selects its shard, its head range and its stage. `mesh.get_coordinate()` returns that tuple and `mesh.get_local_rank()` the rank inside the group of the last axis, and the strategies of [Section 23.2](#sec_lm_fsdp) and [Section 23.3](#sec_lm_tensor_parallel) read them to partition parameters and heads. A mesh that has been described once and passed to every strategy is a single source of truth for the layout; a rank that recomputes its shard from `dist.get_rank()` with an ad-hoc modulo formula is a second source of truth that will disagree with the first on the next change of shapes.

The mesh and the gathered hostnames check each other. At startup every rank broadcasts its hostname, and for each named axis the ranks of one group are compared:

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

For the $(2, 8)$ mesh the first four ranks of a `dp` group span two hostnames and the `tp` group has one. This check is cheap enough to run at the start of every job, and it catches the most common configuration mistake in distributed training: a mesh whose layout was designed for a different number of GPUs per node than the node the scheduler happened to assign. When a group crosses hosts, its collectives still work but use the network instead of only the NVLink switch, and the first-order effect is the ratio of the two link times quoted in [Chapter 22](24_chapter_lm-05-hardware.md#chap_lm_hardware). The ranking of layouts that follows from that ratio is the subject of [Section 23.7](#sec_lm_composing_parallelism).

### Rank-Tagged Logs and Clock Alignment <a id="rank-logs" name="rank-logs"></a>

A distributed job prints from eight terminals at once, and the fastest way to lose an hour is to read those lines in the order they arrived. The book's workers and its launcher share one log format. `d2l.rank_log(event, **fields)` appends one JSON object per line to the calling rank's own file in the run directory. Each record contains the rank, the local rank, the node rank, the hostname, the event name, the step and two timestamps: `t_wall` from `time.time()`, which is the wall clock of the node, and `t_mono` from a monotonic counter such as `time.perf_counter()`, which advances with the hardware clock of the node and has an arbitrary origin. Event-specific fields follow: a duration in milliseconds, a byte count, a sequence number, a tensor shape. One writer per file keeps appends atomic; a rank that dies leaves at most one partial line, and `d2l.read_rank_logs` discards it and reads the rest.

`LaunchResult.logs(align=True)` collects those files, parses them, checks them and returns a table sorted by time. The checks run before any timing is believed, because they test whether the job is the job the launcher described:

1. The number of distinct ranks in the logs equals the world size the launch requested, and the ranks form the range $0 \ldots \text{world\\_size} - 1$ with no duplicates and no gaps.
2. The hosts seen in the logs equal the hosts of the allocation, and the rank-to-host map matches the layout: rank $r$ must live on node $\lfloor r / \text{gpus\\_per\\_node} \rfloor$, and its local rank must be $r \bmod \text{gpus\\_per\\_node}$.
3. The hostnames gathered from the workers match the hostnames in the allocation, and each recorded `LOCAL_RANK` appears once per host.
4. Every rank reported the same world size and, where it logged a group, the same group membership for the same group name.

A job that fails any of these checks has already produced timings that mean nothing: a rank with a duplicate local rank or a missing node makes every aggregate over ranks an aggregate over the wrong set. The check is the distributed version of printing `x.shape` before a matrix multiply.

The two clocks answer different questions. A duration measured with `t_mono` is trustworthy: it cannot jump when the network time service adjusts the wall clock, and its rate is the crystal's. A comparison between two ranks' `t_mono` values is meaningless across nodes, because the origins were set when each node booted and differ by arbitrary amounts. Wall clocks are comparable by construction, since the time service keeps them close to real time, but they are not exact: they are disciplined by small slew adjustments and occasionally stepped, and two nodes can disagree by milliseconds even when both are healthy. Reading raw timestamps in either clock therefore produces fake stragglers: a rank whose monotonic origin is 40 ms later than another's looks 40 ms ahead at every line, and a node whose wall clock is corrected backwards by a step makes its work look instantaneous.

Alignment uses a synchronization event to tie the clocks together. At the start of the job and again every few minutes, all ranks execute a barrier on a small side communicator and record both timestamps as a log line. Let $M\_r$ be rank $r$'s monotonic time and $W\_r$ its wall time at the same event, and let rank 0's monotonic clock be the reference. The offset of rank $r$'s monotonic clock is estimated by

$$\hat{o}\_r = \mathrm{median}\_{\text{sync}} \left( M\_r - M\_0 \right), \qquad \hat{o}\_0 = 0,$$

and every later monotonic timestamp of rank $r$ is reported as $t\_{\text{mono}} - \hat{o}\_r$, a time in rank 0's frame. The median runs over the synchronization events seen so far, so one slow barrier does not move the estimate. The error in $\hat{o}\_r$ is the spread of the barrier's arrival times across ranks, microseconds on a fast fabric and a few milliseconds on a slow one, which is smaller than the step times this chapter measures. Between synchronization events the two clocks' crystals drift relative to each other, so a long run re-synchronizes rather than trusting one estimate for an hour; the wall-clock difference $W\_r - W\_0$ at the same events is reported beside the monotonic offset as a check, because it is what shows a stepped wall clock and what grows when the time service is not keeping the nodes together.

The arithmetic of drift makes the re-synchronization interval a choice that can be computed rather than guessed. A crystal oscillator's frequency error is quoted in parts per million; two nodes whose clocks are off by $\rho\_r$ and $\rho\_0$ relative to nominal drift apart at a rate of at most $(\rho\_r + \rho\_0)$ microseconds per second. With the common 50 ppm parts, a pair drifts by at most $100\\,\mu\text{s}$ per second, $6$ ms per minute and $360$ ms per hour. The offset estimate at the last synchronization is exact up to the barrier's spread; after an interval $\Delta t$ the error is bounded by

$$|\text{error}(t)| \le \epsilon_{\text{sync}} + (\rho_r + \rho_0)\Delta t,$$

so a run that needs 10 ms of clock accuracy across nodes with 50 ppm crystals must re-synchronize at least every $10\\,\text{ms} / 100\\,\mu\text{s\\,s}^{-1} = 100$ s. Synchronize every five minutes and the drift term is 30 ms, larger than many of the straggler gaps the trace is meant to find; synchronize every ten seconds and the drift is 1 ms but the job pays a barrier thirteen times a minute. The useful compromise in this chapter is to synchronize at startup and then at an interval chosen from the bound above, and to record the residual wall-clock difference $W\_r - W\_0$ at each event so that a reader of the log can see whether the estimate is still fresh. The bound assumes the crystals' errors do not cancel; two nodes from the same batch often drift in the same direction, in which case the measured spread is smaller than the bound, and the table of observed offsets is a better guide than the worst case.

Three logging rules make the table usable. First, every record carries the rank and the event name, so a filter needs no context from neighbouring lines. Second, a duration is logged in one record with its start and end represented by the same record's `dur_ms`, not by two records that a reader has to match; a record whose duration was cut short by a crash is the one with a start and no end, and the reader can see it. Third, the wall and monotonic timestamps are both stored as raw values and the aligned timestamp is a derived column, so re-running the alignment with a better estimate never requires re-running the job. A record looks like this:

```json
{"rank": 5, "local_rank": 1, "node_rank": 0, "host": "node-a",
 "event": "all_gather", "step": 17, "group": "dp",
 "t_wall": 1798734712.418, "t_mono": 80412.117,
 "t_aligned": 80412.097, "dur_ms": 1.34, "bytes": 402653184}
```

The fields are additive: a consumer that does not know `bytes` ignores it, and a new diagnostic field needs no change to the parser. The one field that is not optional is `t_aligned`: it is computed at read time from `t_mono` and the current offset estimate, and every cross-rank comparison uses it. Reading `t_wall` directly in a query is the most common way a correct log produces a fake straggler, because the wall clock of a node is a shared, disciplined resource whose adjustments are invisible in a single record.

Aligning clocks does not make a straggler disappear; it makes the straggler visible. Once timestamps share a frame, the spread of a duration across ranks is real, and the largest ranks in the sorted table are the ones to read first. The next question, once an anomaly is visible, is whether the rank is slow or the job is stuck, and that question belongs to the collective.

### Collectives Match by Sequence Number <a id="collective-order" name="collective-order"></a>

A collective call names a tensor, an operation and a process group; it does not name the call site, the function, or the peer's tensor. On one process group, each rank numbers the collectives it issues as they are issued, and NCCL matches the $i$-th collective of one rank with the $i$-th collective of every other rank in the group. This is the whole rule. It explains the silent corruption of the opening example, the hang of the second version, and why the flight recorder can name a culprit from a dump of sequence numbers.

Make the rule a statement about sequences. Let rank $r$ issue the sequence $S\_r = [(\text{op}\_i, \text{count}\_i, \text{dtype}\_i)]$ on one communicator, where $\text{op}\_i$ is the operation, $\text{count}\_i$ the number of elements and $\text{dtype}\_i$ the element type of its $i$-th collective. The library carries the payload between ranks $i$ by $i$, whatever the call sites were. Three cases follow:

- If every rank's sequence has the same length and the same $(\text{op}, \text{count}, \text{dtype})$ at every index, but the buffers at some index mean different things on different ranks, every collective completes and the values combined are the values of the matched buffers. The result is silently wrong: no rank can tell from the collective that its partner's buffer was a different layer's gradient.
- If the sequences have the same length but differ at some index in `op` or `count`, the collective at that index waits for a partner that is issuing something else. Depending on the mismatch and the library version this ends in an error or in a hang until the process-group timeout.
- If the sequences have different lengths, some rank enters a collective for which no partner arrives, or reaches a point after which the group is torn down, and the job hangs or errors at the first unmatched index.

The smallest numeric case fits in a paragraph. Rank 0 issues `all_reduce` on $A = 1$ and then `all_reduce` on $B = 10$; rank 1 issues `all_reduce` on $B = 10$ and then `all_reduce` on $A = 1$. All four buffers are float32 scalars, so the $(\text{op}, \text{count}, \text{dtype})$ triples agree at both indices. The first collective sums rank 0's $A$ with rank 1's $B$: both come back as 11. The second sums rank 0's $B$ with rank 1's $A$: both come back as 11 again. Rank 0's $A$ should have been 2 and its $B$ should have been 20, and both ranks instead hold a perfect pair of wrong numbers.

| index | rank 0 buffer | rank 1 buffer | result on both ranks |
|---|---|---|---|
| 0 | $A = 1$ | $B = 10$ | matched pair sums to 11 |
| 1 | $B = 10$ | $A = 1$ | matched pair sums to 11 |

Two consequences are easy to miss. First, the same code path can produce different outcomes on different ranks: a conditional that adds one collective only on ranks with odd local rank shifts the sequence by one for every later collective on those ranks, whether or not the branch was about communication. Second, process groups have separate counters: collectives on the data-parallel group and on the tensor-parallel group are matched within their own group, so creating groups in different orders on different ranks, or adding a rank to one group and not another, creates mismatches that no single group's sequence shows. The defense is structural: create every group in the same order on every rank, keep communication calls on a single thread per group or on separate groups for separate streams, and make the sequence of collectives depend only on the shapes and the configuration, never on data-dependent branches. The notebook of this section reproduces both versions of the two-rank example; the equal-count version prints 11 and the unequal-count version hangs until the timeout.

Two further cases extend the rule beyond the two-rank example. The first is a membership mismatch. The sequence rule is stated per communicator, and a communicator's membership is fixed when the process group is created. Two ranks that create a group over different member lists create two communicators that never hear each other; the collectives on them proceed among their own members and either complete on a subset of the job or, if some rank is in both, wait for a counterpart that the other side never sends. `dist.new_group` must therefore be called by every rank in the default group with the same `ranks` list, in the same order, even by ranks that are not members of the new group; the non-member ranks receive a group object on which they make no calls, but their participation in the group-creation handshake is what keeps the sequence of group creations consistent. Creation order matters for the same reason as collective order: the handshake of the tenth group is matched with the handshake of the tenth group, and a rank that creates a group one place earlier than its peers matches its own group creation with a peer's unrelated one. `use_local_synchronization=True` and the `device_id` argument of `new_group` relax parts of that handshake for groups that exclude most ranks, but they do not remove the requirement that the members agree on the group's identity.

The second is the barrier. `dist.barrier()` is a collective: it is implemented with an all-reduce on a small tensor on the communicator it names, and it consumes a place in that communicator's sequence. A rank that skips a barrier in a conditional branch, or that calls a barrier on the default group where its peers call it on the data-parallel group, shifts every later collective on the affected communicator by one. The same is true of the communication inside `torch.distributed.checkpoint`, of the `all_gather_into_tensor` that a sharded optimizer issues, and of any library helper that hides a collective behind an ordinary-looking call. A useful discipline is to treat every call into a distributed library as a collective for the purpose of ordering: it must occur the same number of times, on the same communicator, in the same order on every rank that shares that communicator.

Asynchronous collectives add a level of ordering without changing the rule. `dist.all_reduce(tensor, async_op=True)` returns a work handle and lets the CPU continue; the collective is enqueued at the call, in sequence, and the work handle's `wait()` waits for the device operation. The sequence position is the call's, not the wait's, so enqueueing on two streams can still match correctly if both ranks enqueue in the same order, and can deadlock if one rank waits on the first work before enqueueing the second while its peer does the reverse. The safe pattern is to enqueue a sequence of collectives on one stream per process group, or to give the two streams two distinct process groups so that each has its own counter; the unsafe pattern passes every smoke test until the day the timing changes. Point-to-point operations are the exception that proves the rule: `isend` and `irecv` are matched by source, destination and tag within the group rather than by sequence number, so a send pair with an agreed tag survives other collectives being reordered around it, while a receive with the wrong tag waits forever.

### Hang Diagnosis: Timeouts, the Flight Recorder and the Transport Header <a id="hang-diagnosis" name="hang-diagnosis"></a>

A hang is the default failure mode of a mismatched collective, so the first decision is how long to wait before calling it a hang. `dist.init_process_group` takes a timeout, defaulting to ten minutes for NCCL; a test or a notebook that reproduces a hang sets it to sixty seconds and says so. The timeout is enforced by a watchdog that raises an error when a collective has been outstanding too long and, with `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` set in the environment, aborts the process instead of only logging. A job that raises on timeout is much easier to examine than a job that sits quietly for hours, and a cluster that kills a stalled job after its own limit wastes the limit unless the process-group timeout is shorter than it.

What the watchdog raises does not say which rank was wrong. The flight recorder is the tool that does. When enabled, each process keeps a ring buffer of its recent collectives and, on a timeout, dumps that buffer into a per-rank file in a directory shared by all nodes. The buffer is enabled and sized with an environment variable, the dump-on-timeout is switched on by another, and the dump path is a third:

```python
import os
os.environ["TORCH_NCCL_TRACE_BUFFER_SIZE"] = "1048576"   # entries in the ring
os.environ["TORCH_NCCL_DUMP_ON_TIMEOUT"] = "1"
os.environ["TORCH_FR_DUMP_TEMP_FILE"] = f"{run_dir}/fr_%h_%p.dump"
os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
```

The names of these variables have changed between PyTorch releases (older versions use `TORCH_NCCL_DEBUG_INFO_TEMP_FILE` for the dump path), which is why `d2l.launch` sets whichever spelling the installed version reads and why the reader should not copy these five lines into production without checking the version. The recorder is also available on demand, without a timeout, through the `torch.distributed.flight_recorder` utilities; the dump format is the same.

Each entry in a dump describes one collective: the process group, the sequence number, the operation, the count, the dtype, the shapes of the input and output, the peer ranks, the state (completed, pending or in progress) and, when the build collected them, a Python and a C++ stack trace with the source file and line of the call. Reading a dump is the rule of the previous subsection applied to data. Parse every rank's file, group the entries by process group and sequence number, and compare the $(\text{op}, \text{count}, \text{dtype})$ tuples across ranks at each index; the first index where they disagree names the ranks that issued different collectives, and the stack trace of the offending rank names the call site. A rank that is missing from a sequence has skipped it; a rank whose count differs has issued a different shape at the same place.

| rank | seq | op | count | dtype | state |
|---|---|---|---|---|---|
| 0 | 142 | all_reduce | 8192 | bf16 | pending |
| 1 | 142 | all_reduce | 8192 | bf16 | pending |
| 2 | 142 | all_reduce | 4096 | bf16 | pending |
| 3 | 142 | all_reduce | 8192 | bf16 | pending |

In a dump read like this table, rank 2 is the rank to read first: its 142nd collective carries half the elements of everyone else's. The stack attached to rank 2's entry names the line; the other ranks are correct and waiting. When every rank's entry agrees at the highest sequence number, the dump has not caught the mismatch in the collective that is running, and the next place to look is the previous index or the ranks that have already died; the recorder sees only collectives that were issued, not a rank that failed before issuing one.

The transport header from `NCCL_DEBUG=INFO` answers a different question: not which rank is stuck, but whether the collectives are using the links the design assumed. Setting the variable makes NCCL print, among a great deal of initialization text, the header of each communicator it builds, including one line per channel that names the path between consecutive ranks: `P2P/IPC` or `NVLink` for a path inside the node, `NET/IB/...` for a path over InfiniBand, and `NET/Socket` when the traffic falls back to TCP. `d2l.launch` captures the header into the bundle, and `result.nccl_info()` parses it into a summary per host and per communicator: how many channel paths are intra-node, how many are InfiniBand, how many are sockets, and the ring and tree sizes. The reading is direct. A tensor-parallel group whose channels show sockets instead of NVLink has been placed across nodes or is missing peer-to-peer access; a data-parallel group whose channels show sockets instead of InfiniBand is running over Ethernet without RDMA and will be slow, though it will not hang. The build box used for the figures of this chapter has no peer-to-peer link between its GPUs, and its header is the contrast the section shows beside the cluster's.

The header is verbose, is printed once per communicator, and costs startup time; leaving `NCCL_DEBUG=INFO` on in production adds megabytes per run and hides the one line that mattered. Capture it on the reference run and on any run whose timing is surprising, and leave it off otherwise. When the header and the flight recorder agree that the links and the sequences are right and a job is still slower than predicted, the problem is performance rather than a hang, and the tools for it are the traces of [Section 23.8](#sec_lm_distributed_profiling).

The tools answer three distinct questions, and the order in which they are applied shortens a diagnosis. The launch logs answer who is in the job and on which host. The rank logs answer how far each rank got, in step numbers and event names. The flight recorder answers which ranks disagree about a collective. The transport header answers whether the matching collectives travel on the links the design assumed. The stack traces answer where a rank is spending its wait. A diagnosis that starts from the last question -- reading a Python stack trace of thirty processes -- sees every rank inside `recv` or `cudaDeviceSynchronize` and learns nothing; one that starts from the first finds the rank whose step counter is one behind in seconds.

The last of the five has two cheap forms. Every rank can enable Python's `faulthandler` to dump its stack on a signal: `faulthandler.register(signal.SIGUSR1)` in the worker, then `kill -USR1 <pid>` on each host during a hang writes one traceback per process to its stderr file in the run bundle, with the Python line, the frame above it and the C call below it. `py-spy dump --pid <pid>` attaches to a running process from outside and does the same without preparation, which is the only option for a job that started without the handler; in a container it needs the same process namespace as the worker. Both show a rank waiting inside the collective's `wait()` or inside `cudaStreamSynchronize`; the useful distinction is between a rank whose stack shows a collective and a rank whose stack shows something else. The second rank has not reached the rendezvous and is the one to inspect: a slow data loader, a checkpoint write on the critical path, a validation loop entered on one rank only, or an exception that has been caught and logged while the other ranks wait.

`TORCH_DISTRIBUTED_DEBUG=DETAIL` prints a line for each collective with its sequence number and group on every rank, which is the textual version of the flight recorder and is useful when a rerun is cheap. NCCL's own logging is controlled by `NCCL_DEBUG` (levels `WARN`, `INFO`, `TRACE`) and narrowed by `NCCL_DEBUG_SUBSYS` (`INIT`, `NET`, `COLL`, `P2P`, `SHM`, `ENV`, `ALL`), and the transport choices are also steered by variables the header reflects: `NCCL_SOCKET_IFNAME` selects the network interface for socket traffic, `NCCL_IB_HCA` selects which InfiniBand adapters NCCL may use, and `NCCL_P2P_DISABLE=1` turns off direct GPU-to-GPU copies for a test of the PCIe path. Mis-set values of the last group are a common cause of a header full of `NET/Socket` on a cluster with InfiniBand: the job runs, slowly, and nothing except the header says why.

| symptom | first tool | what it shows |
|---|---|---|
| job exits with a collective timeout | flight recorder dump | first sequence index where ranks disagree |
| job hangs with no timeout | rank logs, then `py-spy` | last step reached per rank; stack of the slowest |
| job runs but slower than predicted | `NCCL_DEBUG=INFO` header | sockets where NVLink or InfiniBand was expected |
| wrong gradients, no error | debug log sequence numbers | equal-sequence mismatch of buffers |
| launch never starts | launcher output and store | missing node rank or world-size mismatch |

The timeout value controls how much of the job is lost before one of these tools runs. A cluster scheduler that kills a job after one hour of no output makes a ten-minute process-group timeout redundant, and a sixty-second timeout on a job whose slowest collective legitimately takes two minutes produces false alarms. The right value is a small multiple of the slowest collective the design expects -- for the model of this chapter, a few seconds -- and a job that exceeds it has either a straggler or a hang, and the same dump distinguishes the two by showing whether the slow rank is progressing.

### How Often Does a Launch Fail? <a id="launch-reliability" name="launch-reliability"></a>

The failures that matter in this section so far are bugs. The failures that dominate a long run are not: a node with a bad GPU, a link that trains itself out of service, a power supply that fails under load. A launch or a step that spans $N$ nodes succeeds only if every node involved is healthy at the same time. If each of the $N$ nodes is unhealthy independently with probability $q$, the probability that a job starts on all of them is

$$P(\text{launch succeeds}) = (1 - q)^N,$$

and for small $q$ this is close to $e^{-qN}$. At $q = 0.1\\%$ (one node in a thousand), two nodes succeed with probability 0.998, sixty-four nodes with probability 0.938, and 2,048 nodes with probability 0.129: a job that spans the whole cluster fails to launch seven times out of eight if nothing is retried or excluded. The same arithmetic governs the time to the first failure during a run. If a node fails with rate $r\_{\text{node}}$ per hour, $N$ nodes fail with rate $N r\_{\text{node}}$, and the expected time to the first failure is

$$\mathbb{E}[t\_{\text{failure}}] = \frac{1}{N r\_{\text{node}}}.$$

Doubling the number of nodes halves the expected time to failure. At 2,048 nodes and one node failure per thousand node-hours, the first failure arrives after about half an hour on average, long before a language model finishes training. The rates in this paragraph are illustrative; [Section 23.10](#sec_lm_long_runs) refits $r\_{\text{node}}$ and $q$ from cluster traces, and [Section 23.9](#sec_lm_checkpoints) turns the mean time to failure into the checkpoint interval. The point of doing the arithmetic here is that fault tolerance is not an optimization for large jobs: it is the difference between a job that finishes and a job that keeps restarting.

Retrying the launch turns the probability into a geometric trial. If each
attempt draws a fresh set of nodes and costs a fixed launch time, $r$ attempts
succeed with probability $1 - (1 - (1 - q)^N)^r$: at $q = 0.1$% and 2,048 nodes, three attempts raise
the chance from 0.129 to 0.339 and ten to 0.748. A health check that names and
drains a bad node before the job asks reduces $q$ for every later job, which
is why cluster operators exclude a failed node for a few hours rather than
merely restarting the job that met it; the probability arithmetic is what says
how much a smaller $q$ is worth. The expression also assumes the attempts are
independent; a node that fails its launch check twice is not a fresh draw, and
a rack-level fault moves several nodes together.

The retry arithmetic is worth writing out because it separates two quantities that cluster users often conflate: the probability a launch starts, and the expected number of attempts. With independent attempts and success probability $p = (1 - q)^N$, the number of attempts until the first success is geometric with mean $1/p$; the expected number of failed attempts is $(1-p)/p$, and at $p = 0.129$ that is 6.75 attempts, each holding the allocation for the launch time. If a job's launch takes two minutes and its allocation is 2,048 nodes, the expected wasted node-time before the job starts is $2048 \times 2 \text{ min} \times 6.75 \approx 2.8 \times 10^4$ node-minutes, about 460 node-hours for a job that has not trained a step. That is the number the cluster operator optimizes when excluding nodes, and it is also the number that argues for a short, parallel health check before the rendezvous rather than a serial retry loop.

Excluding a known-bad node lowers $q$ for every job that is scheduled later. With $q = 0.1\\%$ and 2,048 nodes, the launch probability is $0.129$; halving $q$ to $0.05\\%$ raises it to $(1 - 0.0005)^{2048} = 0.359$ and cuts the expected number of attempts from 7.75 to 2.79. The same halving applies to the in-run failure rate $N r\_{\text{node}}$ and doubles the mean time to first failure of the next job. A node that has failed once is far more likely to fail again than a fresh node: failing GPUs, bad power supplies and flaky links are persistent defects, and the independence assumption behind the geometric formula is optimistic on a cluster with a shared rack fault. The trace-fitted models of [Section 23.10](#sec_lm_long_runs) keep a per-node hazard that separates persistent bad nodes from transient errors, and a scheduler's exclusion list is that hazard made operational.

A final property of the launch probability is that it is dominated by the weakest node, not the average one. Node failures on a homogeneous cluster are roughly independent, but the same calculation with two classes of node -- healthy nodes at $q\_h$ and a small population of degraded nodes at $q\_d \gg q\_h$ -- gives $P \approx \exp(-N(q\_h + \pi\_d q\_d))$, where $\pi\_d$ is the fraction of degraded nodes in the allocation. A scheduler that drains known-degraded nodes from the pool for a day, or routes jobs away from a rack with a history of link errors, changes $\pi\_d$ and with it the launch probability far more than it changes $q\_h$. This is why the exclusion is worth a few idle nodes: the arithmetic of the product is set by its largest factor.

### What the Notebook Measures <a id="notebook-61" name="notebook-61"></a>

The notebook does the three things this section taught: it runs one data-parallel job on one node and on two, checks the mesh and log invariants on the result, and breaks the collective order on purpose to watch the two failure modes and read the diagnosis.

The model is the small reference model of [Section 21.2](24_chapter_lm-04-pretraining.md#sec_lm_reference_model), placed under DDP with synthetic tokens and 16,000 tokens per GPU, so that a step fits comfortably in 20 GB on the T3 machines. The prediction for the step time uses the alpha-beta fits of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model) and the inter-node link term measured in [Chapter 22](24_chapter_lm-05-hardware.md#chap_lm_hardware): the measured two-node step time should equal the one-node step time plus the exposed inter-node all-reduce term, within fifteen percent. If the inter-node link class is missing from the committed fits, the notebook measures a six-point sweep, fits it with `d2l.fit_alpha_beta`, and keeps the fit inside its bundle rather than registering a new key; the prediction table then carries the source of each coefficient.

The mesh cells build the $(2, 8)$ and the $(4, 4)$ meshes of the section, gather the hostnames, and check every group directly. A synthetic three-node case illustrates the limit of the stride-times-size bound: with shape $(4, 3, 2)$, the middle-axis group at outer coordinate 1 and inner coordinate 0 spans ranks 6, 8 and 10 despite the bound being at most 8.

The hang cells run two scripted order mismatches on two ranks. The equal-count mismatch returns the hand-computed value 11 on both ranks, and the notebook compares against the value computed by hand rather than against a tolerance. The unequal-count mismatch blocks; the process-group timeout is set to sixty seconds so the cell finishes, and the flight-recorder dump it produces is parsed by the same function the launcher uses. Both cells assert that the parser names the offending rank and the source line of the call. These two cells need NCCL and run on the two-GPU pair; in the reduced T1 configuration the notebook runs `mode="loopback"` with two nodes of two CPU ranks over gloo in float64, and the NCCL-only cells replay committed dumps from the T3 run and say so in their output. The reduced cells are the ones a reader without a cluster can run to completion.

The claims that survive the noise of a shared machine are therefore: the two-node step time equals the one-node time plus the predicted exposed inter-node term within 15%; the flight recorder names the offending rank and call site in both scripted cases; and the silently corrupted value equals the hand computation exactly. Everything else the notebook prints is a diagnostic, shown so that the reader can recognize it on a real run.

### Summary <a id="summary" name="summary"></a>

- A job across machines is a set of processes that must agree on their ranks, their groups and the order of every collective; the default failure mode of disagreement is a hang, or a silently wrong numerical result when the shapes match.
- `torchrun --nnodes --node_rank --nproc_per_node --rdzv_backend --rdzv_endpoint` with the same endpoint and distinct node ranks starts one job on several nodes; `--standalone` on each node starts several jobs. SLURM starts the same job from `srun`/`sbatch`, either one `torchrun` per node or one process per GPU.
- `d2l.launch` wraps the four launch modes, writes the worker script to a shared directory, captures per-rank outputs, the NCCL header and flight-recorder dumps into a bundle, and cleans up after failures.
- A device mesh reshapes ranks into named axes. The axis's stride times its size must be at most the GPUs per node, but that bound alone does not ensure locality; checking that every group's ranks share a hostname is the exact runtime test.
- `d2l.rank_log` writes JSON lines with wall and monotonic timestamps. Durations come from the monotonic clock; cross-node comparison needs alignment from synchronization events; the rank-to-host map is the first check that the job is the job the launcher described.
- On one communicator the $i$-th collective of each rank matches the $i$-th of every other rank. Equal $(\text{op}, \text{count}, \text{dtype})$ sequences with different buffers corrupt values silently; different sequences hang or error.
- The flight recorder dumps in-flight collectives on timeout and, with stack traces, names the rank and the call site; `NCCL_DEBUG=INFO` names the transport of each channel. The first is for a frozen job, the second for a job that runs on the wrong links.
- A launch over $N$ nodes succeeds with probability $(1 - q)^N$, and the expected time to first failure scales as $1/(N r\_{\text{node}})$: at scale, fault tolerance is part of the training system, and the next section builds the sharded state that most of it protects.
- An elastic `torchrun --nnodes min:max` job derives its world size from the rendezvous at each launch, and its worker must read `WORLD_SIZE` and `RANK` rather than hard-code a mesh shape.
- Clock drift between two 50 ppm crystals is up to $100\\,\mu\text{s}$ per second, so the synchronization interval follows from the accuracy a trace needs; the aligned timestamp is a derived column and is the only one that should be compared across ranks.
- `dist.barrier()`, group creation and library helpers consume collective sequence numbers, and `new_group` must be called by every rank in the default group in the same order; point-to-point sends are matched by peer and tag instead.

### Exercises <a id="exercises" name="exercises"></a>

1. **(derive) A three-axis mesh.** For a mesh of shape $(2, 2, 4)$ on two nodes of eight GPUs, compute the stride-times-size bound for each axis, then check every axis group against the node rank blocks. Which axis would you assign to tensor parallelism, and which to data parallelism, and why?
1. **(derive) Launch probability at scale.** At $q = 0.1\\%$, compute $(1 - q)^N$ for $N = 2, 64, 2048$, compare each with $e^{-qN}$, and state how many nodes have to be excluded or retried before a 2,048-node launch is likely to start on the first attempt.
1. **(measure) Launch overhead.** Measure the time from the launch command to the first collective for one node and for two nodes. Attribute the difference to rendezvous, NCCL initialization and the first all-reduce, and say which of the three dominates on your cluster.
1. **(measure) Clock offset and drift.** Using the synchronization events of the rank logs, measure the wall-clock offset between two nodes and the change in the offset over an hour. Compare the observed drift with the tolerance of the crystal oscillators on the two hosts.
1. **(check) A shared file system that is not shared.** Write the worker script from rank 0 only, then read it on every other rank before the script starts. Run the experiment once on a directory that all nodes share and once on a local directory, and explain the failure message of each.
1. **(open) Resume across a change of world size.** Without reading [Section 23.9](#sec_lm_checkpoints) first, describe how you would resume a 16-rank job from a checkpoint written by an 8-rank job. Compare your recipe with the section's when you reach it.
1. **(predict) Three sequence pairs.** For each pair of two-rank sequences below, predict whether the job completes with a correct result, completes with a wrong result, or hangs, and check with two gloo ranks: (i) both ranks issue `all_reduce` on identical shapes and dtypes in the same order; (ii) the counts differ at the second collective; (iii) rank 1 issues `all_reduce` with dtype float32 where rank 0 issues bfloat16.
1. **(measure) Header reading.** From a bundle captured with `NCCL_DEBUG=INFO` on your machine, count the channel paths that are intra-node, InfiniBand and sockets, and identify the first group whose collective uses a network transport although all its ranks share a host.
1. **(derive) Synchronization interval.** Two nodes carry 30 ppm and 20 ppm crystals. Using the error bound of the clock-alignment subsection, compute the longest synchronization interval that keeps the aligned timestamps within 2 ms, and compare it with the interval needed at 50 ppm on both hosts.
1. **(check) A barrier in a branch.** Write a two-rank script in which rank 0 executes `dist.barrier()`, an all-reduce of four float32 elements and a second all-reduce of four float32 elements, while rank 1 executes the same all-reduce pair without the barrier. Predict from the sequence rule which collective pairs are matched on each rank and what each buffer holds at the end; rerun with different element counts and explain the new outcome.
1. **(derive) Wasted allocation.** With $q = 0.1\\%$ and a launch time of 90 seconds, compute the expected node-hours wasted before a 512-node job starts its first step, both with retries and with a health check that lowers $q$ to $0.04\\%$ on the first attempt.
1. **(open) Timeout policy.** For a job of your choice, list its slowest legitimate collective and its expected straggler spread, and argue for a process-group timeout, a flight-recorder buffer size and a flight-recorder dump path. Explain what the cluster scheduler's own kill limit adds to the three choices.

## Sharded Data Parallelism at Scale <a id="sec_lm_fsdp" name="sec_lm_fsdp"></a>

[Section 13.7](19_chapter_computational-performance.md#sec_sharding) sharded the training state of a model on two GPUs and ended with an observation that looked like a bargain: every parameter, every gradient and every optimizer moment lived on exactly one rank at a time, and each rank held one over the world size of the state. The price was two all-gathers and one reduce-scatter per step, and the section left both sides of the ledger as a promise. This section keeps the promise at scale. Take the shape of Qwen3-8B, 8.19 billion parameters. Its training state is 16 bytes per parameter, 131 GB in all: fp32 master weights, fp32 gradients and Adam's two moments. Spread over eight ranks it is 16.4 GB per rank, which leaves room on a 40 GB accelerator for activations and for the layers currently in flight. Each transformer block of the model holds about 193 million parameters, 386 MB of bf16 weights, and before that block can run, its weights must be gathered onto every rank. Eight ranks each hold an eighth of the state and gather one block's 386 MB before computing it. Whether the gather for the next block hides behind the compute of the current one, or sits exposed on every step, depends on two numbers that this section derives: the tokens per GPU and the bandwidth of the link. Nothing else decides it.

The picture in Figure [The life of one block's weights under FSDP on one GPU](19_chapter_computational-performance.md#fig_fsdp_lifecycle) and the stage accounting in Table [Training state per GPU at the end of the backward pass, with Adam in fp32](19_chapter_computational-performance.md#tab_mgp-zero) are the starting point, and [Section 13.7](19_chapter_computational-performance.md#sec_sharding) already ran the mechanism on one node. What is new here is that a real model has dozens of blocks and a real run has memory outside the formula: transient layers, a root group that is treated differently, logits over a 151,936-token vocabulary, and the allocator's own reservations. The section builds the term-by-term memory model, derives the byte count per step, derives the token count above which communication disappears behind computation, and then checks all three against a from-scratch implementation in float64 and against measurements on an eight-GPU node.

### The Life Cycle of a Sharded Block <a id="fsdp-lifecycle" name="fsdp-lifecycle"></a>

In the sharded data parallelism of this section -- ZeRO stage 3, and PyTorch's FSDP2, invoked through `fully_shard` -- the persistent state of a wrapped group of layers is a shard of each parameter on each rank of the data-parallel group. A rank holds $1/k$ of the group's parameters, $1/k$ of its gradients and $1/k$ of its optimizer state, where $k$ is the size of the group. Nothing else about the group persists between its uses. Everything a layer needs in order to run is materialized just before the layer runs and released just after.

For one block inside a step the sequence is fixed. It begins with the block's parameters in fp32, each rank holding its shard. Before the block's forward pass, an all-gather over the data-parallel group assembles the full parameter tensor on every rank; the gathered copy is bf16 under the mixed-precision policy, and the shards remain in fp32. The block computes its forward pass on the local tokens. After the forward pass its unsharded weights are released again -- this is `reshard_after_forward=True`, the default for every module that is not the root -- and the activation for the block's output stays alive for the backward pass. When the backward pass reaches the block, a second all-gather assembles the full weights again, the block computes gradients with respect to its inputs and its parameters, and the unsharded copy is freed again. The gradient, still full-sized and in fp32, is then reduce-scattered across the group: the sums of the parameter gradients are distributed so that each rank receives the slice of the gradient that corresponds to its own parameter shard. The optimizer then updates that fp32 shard on each rank using the sharded optimizer state, and the next step starts from the same state it started from before, with the parameters still sharded.

The order is worth holding onto as a table because every memory term of the next section is one row of it.

| phase | block's weights on each rank | block's gradients on each rank |
|---|---|---|
| before the step | fp32 shard, $P\_L/k$ | fp32 shard, $P\_L/k$ |
| forward all-gather and compute | full bf16 $P\_L$ (gathered) | none yet |
| after forward (`reshard_after_forward=True`) | fp32 shard, $P\_L/k$ | none yet |
| backward all-gather and compute | full bf16 $P\_L$ (gathered) | full fp32 $P\_L$ (local) |
| after reduce-scatter | fp32 shard, $P\_L/k$ | fp32 shard, $P\_L/k$ |
| optimizer step | fp32 shard updated in place | released |

Three details of the table are the ones readers get wrong.

The first is the root group. `fully_shard` is called bottom-up, and the call on the top-level model wraps the parameters that no earlier call claimed -- typically the embedding, the final norm and the output head. That last group is the root group, and its gathered weights are not resharded after the forward pass by default. The reason is locality: the output head runs last in the forward pass and first in the backward pass, and its gradients arrive before any other block's backward has had time to hide a gather, so the policy keeps its bf16 weights alive from forward to backward. The exception costs memory for the whole step, on every rank: the root group's bf16 weights plus the buffer its reduction uses sit in the peak whether or not any block is computing. A model whose head is unusually large, or whose vocabulary is, pays for it in every memory snapshot; wrapping the head as its own module with `reshard_after_forward=True` trades a third gather for that memory back.

The second is the mixed-precision policy. The parameters live in fp32 as shards and are cast to bf16 at the gather, so that compute sees bf16 weights while the optimizer's copy keeps fp32 precision; the gradients are reduced in fp32 regardless, because summing bf16 gradients over a large group loses the small terms that the optimizer needs. `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)` states exactly that policy, and a run that leaves the reduction in bf16 is measuring a different model. The output dtype also matters when the loss is chunked: the logits of the last linear layer are computed in the output dtype and released chunk by chunk.

The third is that the shards persist in fp32 while the gathers are bf16. A rank's memory is therefore not a single number times $1/k$; the persistent state is $16P/k$, but the transient cost of running one block is measured in bf16 weights and fp32 gradients, and the two have different sizes per parameter. The distinction becomes the formula for peak memory.

In PyTorch 2.15 the life cycle is requested by wrapping each block and then the model, bottom-up:

```python
import torch
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16,
                              reduce_dtype=torch.float32)
for block in model.blocks:
    fully_shard(block, mp_policy=policy)
fully_shard(model, mp_policy=policy)   # the root group: embedding, norm, head
```

After these calls `model.blocks[0]` is an `FSDPModule`. Its parameters are DTensor shards on dimension 0; before each forward and each backward FSDP all-gathers them into ordinary tensors, and after each use it frees them. A loop of forward and backward on such a model computes the same step as the unsharded model, and `torch.optim.AdamW(model.parameters(), lr=...)` updates sharded parameters through the optimizer with the same code as before. Nothing in the model's `forward` changes, which is the point of placing sharding at module boundaries.

### The Dependency Graph of a Step <a id="fsdp-dependencies" name="fsdp-dependencies"></a>

The table hides a second structure: which operations may overlap, and which must wait. Autograd makes the dependency explicit. The forward all-gather is an autograd function whose backward is the reduce-scatter, so the full gradient of a group exists on every rank only inside the backward pass of that function, and the reduce-scatter consumes it there. The backward all-gather is a second instance of the same function wrapped around the parameters as they are used in backward; its output is the bf16 weight that the backward of the block's linear layers differentiates, and its backward reduces the parameter gradients as the forward one did. FSDP schedules these calls in the order the autograd engine visits the saved tensors: the backward of the last block runs first, its gradient is reduce-scattered, the backward of the previous block follows, and so on toward the embedding. The optimizer step runs after the last reduce-scatter has completed, because the optimizer's update for a shard depends on the sum of all ranks' contributions to that shard; a rank that stepped early would update its shard with a partial gradient, and the next step's all-gather would broadcast a mixture of two different updates to every rank.

Three ordering consequences follow, and each is a correctness requirement rather than an optimization. First, the forward all-gather of a group and the backward all-gather of the same group are separate collectives at separate points in the sequence, and every rank must reach them in the same order: the collectives match by position within the data-parallel group, as [Section 23.1](#sec_lm_multinode_jobs) established, and a rank that skipped a block, ran a different wrap or took a different branch would hang the group. Second, the reduce-scatter is part of the backward of the all-gather, not a separate hook after it; a custom autograd function or a `torch.autograd.grad` call that cuts the graph before the reduce-scatter returns unsharded gradients that are local to one rank, and an optimizer applied to them computes a different update. Third, no collective may be skipped by a `no_grad` region that the forward pass uses for evaluation, because the forward all-gather of the parameters is as much a part of the forward pass as the matrix multiply; evaluation under FSDP keeps the model in `eval()` mode and disables gradients, and does not bypass the wrapper.

Gradient accumulation interacts with the graph in a way that a naive implementation gets wrong. With `set_requires_gradient_sync(False)` on all but the last microbatch, the backward of the all-gather does not issue the reduce-scatter; it stores the chunk of the full gradient on the rank that computed it, which is why the accumulated gradient is unsharded on every rank. At the last microbatch the synchronization is restored and the reduce-scatter sums the accumulated local gradients together with the last one. The pending full gradients of a group are alive between microbatches, so the memory that unsynchronized accumulation saves in communication it spends in state: for a block of $P\_L$ parameters, 4 bytes per parameter times the blocks whose gradients have not yet been synchronized, per rank. A run at the memory limit therefore keeps synchronization on every microbatch, or reduces each microbatch's gradient into the sharded accumulation buffer immediately -- the reduce-scatter of each microbatch is small and the sharded sum is $1/k$ of the full buffer -- and updates the moments once per step. The two designs move the same bytes over a step; the choice is whether the accumulation buffer is full-sized or sharded.

The optimizer step is the one part of the step that does not communicate in the steady state. Each rank updates its fp32 shard with the fp32 moments it owns, so AdamW's state is the 8 bytes per parameter of the persistent term and nothing crosses the network. Weight decay and the learning-rate schedule are applied per shard; the learning rate is a scalar every rank knows, and no rank needs another's weights. What does cross the network is the gradient norm when clipping is enabled, as the wrapping subsection explains: one all-reduce of a scalar per step, whose latency is independent of $P$ and whose bytes are negligible. The cost of a step is therefore the sum of four lines -- the forward gathers, the backward gathers, the reduce-scatters and the compute -- and the next subsections price each.

### Wrapping, Prefetch and the Other Dials <a id="fsdp-dials" name="fsdp-dials"></a>

`fully_shard` decides which parameters form a group. Everything about the communication pattern follows from that choice: each group gets its own all-gather in forward, its own all-gather in backward, and its own reduce-scatter after backward. The granularity of the wrapping is therefore the first dial, and it moves both memory and overlap.

Wrap the whole model in one call and there is one group: the all-gather assembles all of the model's weights before the first layer runs, the unsharded copy is the size of the model on every rank, and no compute runs while the gather is in flight. On Qwen3-8B with $k = 8$, a whole-model wrap gathers 16.4 GB of bf16 weights onto every rank in one collective, on top of the 16.4 GB of persistent state; the memory saving of sharding is still there between steps, and the overlap saving is gone during them. Wrap each transformer block separately and there are 36 groups, each the size of one block: the gather is 386 MB rather than 16.4 GB, it can overlap the previous block's compute, and only one block's unsharded weights are alive at a time. Wrap two or four blocks together and the groups fall in between: larger messages, which run closer to the link's peak bandwidth, at the cost of more transient memory and less overlap granularity. The best choice on a given machine is a measured question, and the notebook sweeps the four choices.

Prefetch is the second dial. By default FSDP issues a group's all-gather when execution reaches that group, so the first thing a block does is wait for a collective that may take as long as the block's compute. The module API lets a wrapped module ask for the gather of a later module to be issued early: `block.set_modules_to_forward_prefetch([next_block])` makes `block` prefetch the next block's forward all-gather while `block` computes, and `block.set_modules_to_backward_prefetch([prev_block])` does the same for the re-gather in backward, overriding the default reverse-order behavior. Prefetch hides communication only when the prefetched message is smaller than the work it overlaps; when the compute is shorter than the gather, the prefetch simply starts earlier and the job still waits. A prefetch over two or more modules hides more latency at the price of more reserved memory, because two unsharded groups are alive at once. The default prefetch costs nothing extra in memory and is what makes the per-block wrap hide the gathers above the token threshold derived below.

The remaining dials change which work is done at all. `reshard_after_forward=False` on a block keeps its gathered weights alive from forward until backward, which removes the backward all-gather and its bytes and adds a full block of bf16 weights to peak memory for the whole step; the root group's exception is this setting applied by default. `CPUOffloadPolicy(pin_memory=True)` moves a group's parameters and optimizer state to host memory between uses; it is how a model too large for the GPUs still fits, and its cost is the PCIe transfer of every gather and every reduction, quantified by the offload condition of [Section 13.4](19_chapter_computational-performance.md#sec_memory_precision). Gradient accumulation changes the dial of synchronization: on all but the last microbatch of an accumulation window, `model.set_requires_gradient_sync(False)` (called with the usual `recurse=True`) suppresses the reduce-scatter so that gradients accumulate locally; the accumulated gradients are then full-sized and unsharded on every rank, so the trick saves communication at the cost of memory and is the wrong choice when memory is the constraint. Global-norm gradient clipping must not gather the full gradients to compute the norm: each rank computes the squared norm of its own fp32 shard, one all-reduce sums the squares, the square root is the global norm, and each rank scales its shard by the clipping factor. The gradient norm is the same number every rank computes from the same sum, so the update remains consistent without materializing a full gradient.

The book packages the production choices as one call, `d2l.fsdp_wrap(model, mesh, policy=...)`, which wraps blocks bottom-up, applies the mixed-precision policy, sets the prefetch pattern and returns the root module; the notebook uses the call and the individual dials interchangeably, and the cost function below is `d2l.fsdp_costs(shape, par, ...)`, which returns the `comm`, `mem` and `flops` entries of one step per GPU.

### A Flat-Parameter Sharded Layer <a id="fsdplite" name="fsdplite"></a>

A library's sharded layer does two things: it all-gathers a parameter shard, and it makes the backward pass of that all-gather reduce-scatter the gradients. Neither is long, and writing both in the book's own code makes the equality between the library's bytes and the formula concrete.

`d2l.FSDPLite` flattens all parameters of a module into one vector, pads the vector to a multiple of the world size $k$, cuts it into $k$ equal contiguous shards and registers one fp32 `nn.Parameter` shard on each rank. The padding is awkward bookkeeping and no more: the flat vector has $P$ real entries and $P\_{\text{pad}} = (k - P \bmod k) \bmod k$ zeros; each rank's shard has $(P + P\_{\text{pad}})/k$ entries, and a gather concatenates the shards and slices the first $P$ entries back out. The original shapes are saved so that the gathered vector can be split and viewed back into parameters. The shard's storage is the same $P/k$ as the library's; the padding costs at most $k - 1$ entries, invisible in any real model.

The gather is an autograd function of about a dozen lines. Its forward concatenates the shards; its backward chunks the incoming full gradient by rank and reduce-scatters the chunks, so that each rank receives the sum over ranks of the gradient slice that belongs to its own shard:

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

Read the backward pass carefully, because it is where FSDP differs from a plain all-gather layer. Each rank computed a full gradient with respect to the gathered parameter from its own local batch. Rank $r$'s chunk of that gradient is the contribution of rank $r$'s batch to the gradient of the parameter slice that rank $r$ owns. The reduce-scatter sums the $k$ chunks position by position and leaves rank $r$ with the summed chunk $r$: exactly the derivative of the loss with respect to rank $r$'s shard. The forward and backward together therefore implement the derivative of the sharded parameter without ever storing the full gradient on more than one rank transiently.

The forward method gathers the flat vector with `_AllGather.apply`, unpads and splits it into the saved shapes, and runs the wrapped module on those tensors; the book uses `torch.func.functional_call` so that no parameter storage is overwritten. On CPU in float64 with two to four gloo ranks, `FSDPLite` matches a single-process reference in parameters, gradients and optimizer update to machine precision after every step; the sums in the reduce-scatter are exact in float64, and the only difference from the reference is the order of additions. `CommCounter`, a wrapper that counts bytes on the collectives used by this implementation, reports the all-gather traffic of the forward and backward gather and the reduce-scatter traffic of the backward; those counts are the bytes that the next subsection predicts, and the notebook asserts equality rather than approximate agreement.

Two practical warnings come from the flat view. First, a flat parameter mixes parameters that should be treated differently: weight decay belongs on matrices and not on norm scales or biases, and an optimizer that applies one weight decay to a flat tensor applies it to all of them. The production wrapper keeps the original parameters sharded separately -- FSDP2 shards each parameter as a DTensor on dimension 0 -- so that the optimizer can keep its parameter groups; the flat version is for the oracle, not for training. Second, `flat[rank::k]` and `flat.chunk(k)[rank]` are different shards: the first is strided and keeps the layout of the original vector, the second is contiguous. Use chunked shards; the strided form is slow to transfer and can disagree with the reference about the mapping between ranks and indices only if a later view assumes the wrong one.

The reason the oracle can agree to machine precision is a statement about linearity. Let the full parameter vector be $\theta = (\theta\_0, \ldots, \theta\_{k-1})$ split into the shards, and let $L\_r(\theta)$ be the loss on rank $r$'s local tokens. The quantity every rank's update must use is the derivative of the global objective $L(\theta) = \frac{1}{T\_{\text{glob}}} \sum\_{r} T\_r L\_r(\theta)$ with respect to each shard. The chain rule through the all-gather gives $\partial L / \partial \theta = \sum\_r \partial L / \partial \theta^{(r)}$, where $\theta^{(r)}$ is the gathered copy on rank $r$; the reduce-scatter computes exactly the $r$-th block of that sum, $\sum\_{r'} (\partial L / \partial \theta^{(r')})\_r$. Every addition is over the same numbers in a different order, so the result is exact up to the round-off of floating-point summation; float64 makes that round-off several orders below the differences any test checks, and two ranks' gradients differ only in the order of the summed terms. In float32 the same test needs a tolerance, because a sum over $k$ ranks reorders the bits of every element, and a test that asserts bitwise equality in bf16 fails for a correct implementation.

Loss normalization is the part of that formula the local rows hide. If each rank computes the mean of its own loss over its local tokens and the ranks have different token counts, the average of the local means is not the mean over all tokens, and the gradient of the average of means weights a short rank's tokens more heavily than a long rank's. The correct local loss is $L\_r$ scaled by $T\_r / T\_{\text{glob}}$, or equivalently the per-token loss divided by the global token count; the reduce-scatter then sums the scaled gradients and produces the gradient of the global mean. With equal token counts per rank the two coincide, which is why the mistake survives every synthetic benchmark and appears only when a real microbatch runs out of tokens on the last step or when sequence packing leaves one rank with padding. The same rule applies to gradient accumulation across microbatches: the loss of each microbatch is scaled by the number of tokens it contributes, not by one over the number of microbatches, or the last short microbatch is over-weighted by exactly the ratio of its length to the average. The notebook tests the unequal-length case explicitly with two ranks, one of which holds half the tokens of the other, and checks that the oracle and the reference agree only when the loss is scaled.

### Memory and Bytes per Step <a id="fsdp-memory-bytes" name="fsdp-memory-bytes"></a>

The persistent state of a model with $P$ parameters sharded over $k$ data-parallel ranks is

$$M\_{\text{state}} = \frac{16P}{k}\ \text{bytes},$$

the 16 bytes being the fp32 master weight (4), the fp32 gradient (4) and Adam's two moments (8) for each parameter, as counted in [Memory of a Training Step](19_chapter_computational-performance.md#subsec_mp-anatomy). For Qwen3-8B ($P = 8.19$ billion) at $k = 8$ this is $16 \times 8.19 \times 10^9 / 8 = 16.4$ GB per rank. That number alone is the one people quote, and it is the one that undercounts a real step. A rank also holds, at some moment during the step, the gathered weights and gradients of the groups it is running, the root group's unsharded weights, the activations it produced and the logits its head produced.

Write $P\_L$ for the number of parameters in one wrapped group (193 million for a block of Qwen3-8B) and let $u\_f$ and $u\_b$ be the bytes per parameter of transient state a group needs during its forward and backward pass. Then the peak memory of a rank is

$$M\_{\text{peak}} \approx \frac{16P}{k} + (u\_f + u\_b)\\,P\_L + M\_{\text{root}} + M\_{\text{act}} + M\_{\text{logits}} + M\_{\text{other}}.$$

The transient coefficients are small integers with concrete meanings. In the forward pass with prefetch, $u\_f = 4$: two bytes for the bf16 gathered weights and two for the buffers that the casting and the prefetch keep beside them. In the backward pass, $u\_b$ is at most 14: two bytes of bf16 weights, four bytes of fp32 gradient for the group being differentiated, and the gathered weights and gradients of the next group being prefetched. A group whose weights are retained with `reshard_after_forward=False` moves its forward cost into the persistent row: it does not pay the second gather, and it pays $2P\_L$ bytes of bf16 weights through the whole step. A whole-model wrap has $P\_L = P$, so $(u\_f + u\_b) P\_L$ is the largest term in the sum and the state saving is the only saving.

The coefficients are an inventory of simultaneous buffers, not a list of every tensor that exists at some time in the step.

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

A prefetch distance of $d$ blocks replaces the two forward bytes of the next group by $2d$ bytes of gathers in flight, so $u\_f = 2(1 + d)$; $d = 1$ is the default and $d = 2$ doubles the forward transient while halving the token threshold of the next subsection. Wrapping $w$ consecutive blocks into one group changes $P\_L$ to $w P\_{\text{block}}$ and leaves the coefficients alone, which is why the whole-model wrap multiplies the transient row by the number of blocks. The backward bound is an upper bound rather than an identity: a schedule that waits for the prefetched gather before allocating its gradient buffer, or a build that fuses the cast so that no staging tensor is materialized, measures less; a schedule that prefetches two groups measures more. The memory snapshot of the notebook prints the buffers alive at the peak and checks that the counted coefficient is the one that matches the wrapping, which is the only way to tell which schedule the library actually chose.

$M\_{\text{root}}$ is the root group's contribution: its bf16 weights stay gathered after the forward pass, and its reduction keeps a buffer alive for the gradient of the same parameters. The embedding, the final norm and the output head of Qwen3-8B are about 1.24 billion parameters, so the root group's bf16 weights alone are about 2.5 GB per rank; with $k = 8$ the same parameters as a transient group would cost a fraction of that in a gather, and the default policy deliberately trades the difference for removing a gather from the critical path. $M\_{\text{act}}$ is the activation memory of the local tokens, which grows linearly with the tokens per GPU and with the number of groups whose activations are saved for backward; activation checkpointing, which recomputes a group's activations in backward instead of saving them, belongs to [Section 13.4](19_chapter_computational-performance.md#sec_memory_precision) and is not repeated here. $M\_{\text{logits}}$ is the output of the head: with a vocabulary of 151,936 tokens the logits of a few thousand tokens are gigabytes, and at 8,192 tokens the unchunked logits and their gradient need about 12.4 GB, which does not fit beside the state on a 40 GB card. Every run in the notebook therefore computes the loss chunk by chunk, and the "chunked cross-entropy" in its configuration is not an optimization but a condition for the model to fit. $M\_{\text{other}}$ is everything outside the allocator's tensor accounting: NCCL's buffers, the CUDA context and the allocator's fragmentation. It is the term that makes a prediction wrong by ten percent when all the others are right, and the one that requires a memory snapshot rather than arithmetic.

A worked table for Qwen3-8B at $k = 8$, with one-block wrapping and prefetch, fills the terms as follows.

| term | formula | value at $P = 8.19 \times 10^9$, $P\_L = 193 \times 10^6$, $k = 8$ |
|---|---|---|
| persistent state | $16 P / k$ | 16.4 GB |
| forward transient | $u\_f P\_L$, $u\_f = 4$ | 0.8 GB |
| backward transient | $u\_b P\_L$, $u\_b \le 14$ | up to 2.7 GB |
| root group | bf16 weights + reduction buffer | about 2.5 GB + buffer |
| activations and logits | proportional to tokens per GPU | measured at the chosen token count |
| outside the allocator | NCCL, context, fragmentation | from the snapshot |

The sum of the first four rows is about 22.4 GB before activations and the root buffer; that is the headroom left for tokens. It is also the reason the whole-model wrap is not a memory strategy: with $P\_L = P$ the transient row would be 14 × 8.19 billion bytes, larger than the node.

The two terms the table leaves to the token count, activations and logits, can each be written as a formula with a chunk parameter. For the logits, the head maps $T$ token rows of width $d$ to a matrix of $V T$ entries with $V = 151,936$. A run that computes all $T = 8,192$ logits at once holds three copies of that matrix: the bf16 logits the matmul returns, the fp32 upcast on which the softmax and cross-entropy operate, and the fp32 gradient that the backward pass writes. Their total is $(2 + 4 + 4) V T = 10 \times 151,936 \times 8,192 = 12.4$ GB, matching the number quoted above. Chunking the loss into $C$ token chunks divides the logits term by $C$: at $C = 8$ the term is 1.55 GB, and the notebook's chunk of 1,024 tokens is exactly $8,192 / 8$. Chunking does not change the arithmetic: the gradient with respect to the head's input is the concatenation of the per-chunk gradients, and the loss is the token-weighted sum of the per-chunk losses under the same normalization rule as the oracle's. A run whose tokens per GPU are smaller than 1,024 pays for one chunk regardless of $C$.

Activation memory is the term that grows with the model depth as well as with the tokens. A block with activation checkpointing saves only its input for backward: $2d$ bytes per token for a bf16 hidden state of width $d = 4,096$, so $8$ KB per token per block and $36 \times 8 = 288$ KB per token across the model; at 8,192 tokens that is 2.4 GB, the floor of the activation term that the snapshot shows. Without checkpointing a block saves the intermediate tensors of its attention and feed-forward layers as well, roughly three to five times the floor on this model, and the term then competes with the transient row for the headroom. The sweep's tokens-per-GPU values therefore stop at 16,384 not because the computer cannot run a larger batch but because the memory budget of a 40 GB card is exhausted by the state, the transients and the activations before the FLOPs become the limit. This is the sense in which the memory model and the threshold of the next section are one argument: the token count that hides communication is only useful if the token count fits.

The last term, $M\_{\text{other}}$, is where the allocator lives. PyTorch's caching allocator keeps freed blocks in a pool and reuses them when a request of the same size arrives; `max_memory_allocated` counts the live tensors and is the number to compare with the formula, while `max_memory_reserved` counts what the pool has asked the driver for and can exceed it by the largest fragmented hole. The gap opens when the step allocates a block, frees it and later asks for a slightly larger block that cannot reuse the hole; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` lets the allocator split and grow segments rather than reserving fixed-size ones, and it narrows the gap on models with many shapes. Reset the peak statistics before the measured step, run a warmup step so that the pool reaches its steady state, and read both numbers with `torch.cuda.max_memory_allocated()` and `torch.cuda.max_memory_reserved()` after a synchronize; a measurement taken on the first step includes the pool's initial growth, and a measurement without the reset includes the largest step of the warmup. NCCL's internal buffers, the CUDA context's several hundred megabytes and, when offload is on, the pinned host buffers are the rest of the term, and a snapshot that names the largest allocator blocks is the way to assign them.

The communication bytes follow from the same life cycle. In one step each group's weights are all-gathered twice when `reshard_after_forward=True`, once when it is retained; each rank receives $(k - 1)/k$ of the gathered parameter bytes because its own shard is already local. The group's gradients are reduce-scattered once in fp32; each rank sends $(k - 1)/k$ of the fp32 gradient bytes and keeps its own shard. With $b\_p$ bytes per gathered parameter and $b\_r$ bytes per reduced parameter, and with $r = 1$ when the group is resharded after forward and $r = 0$ otherwise, the bytes one rank receives or sends per parameter per step are

$$B\_{\text{FSDP}} = \frac{k-1}{k}\left(b\_p P (1 + r) + b\_r P\right).$$

For bf16 gathers and fp32 reductions ($b\_p = 2$, $b\_r = 4$) with resharding ($r = 1$) this is $8P (k-1)/k$ bytes per rank per step: for Qwen3-8B at $k = 8$, $8 \times 8.19 \times 10^9 \times 7/8 = 57.3$ GB per rank per step, some 338 MB of received weights for the forward gather of each block alone. The all-gather of one block is $b\_p P\_L (k-1)/k = 2 \times 193 \times 10^6 \times 7/8 = 338$ MB received per rank, on top of the 386 MB the block would occupy as a full bf16 tensor. Compare this with the ring all-reduce of data parallelism, which moves $2(k-1)/k$ times the size of the fp32 gradient per rank: $2 \times 4P \times 7/8 = 57.3$ GB as well. Mixed-precision FSDP with fp32 reductions therefore moves about the same number of bytes per step as fp32 DDP while keeping only $1/k$ of the state; with fp32 gathers both its gathers double and the total is $1.5$ times DDP's, the $1.5\times$ noted in [Section 13.7](19_chapter_computational-performance.md#sec_sharding). The equality of the first two numbers is the fact that makes FSDP affordable: what changes is not the wire volume per step but the fact that the volume is spread over 36 smaller gathers that can hide behind compute, and the memory.

The comparison with the other data-parallel stages is one table. The state column counts what persists between steps at $k$ ranks, using the same 16-byte accounting and adding the bf16 parameter copy where a stage replicates the parameters; the bytes column counts what one rank sends or receives per step under the convention of bf16 gathers and fp32 reductions.

| stage | persistent bytes per rank | bytes per rank per step |
|---|---|---|
| DDP (ZeRO stage 0) | $16P + 2P$ | $8P(k-1)/k$ |
| ZeRO stage 1 | $12P/k + 4P + 2P$ | $6P(k-1)/k$ |
| ZeRO stage 2 | $16P/k + 2P$ | $6P(k-1)/k$ |
| ZeRO stage 3 / FSDP | $16P/k$ (plus transients) | $8P(k-1)/k$ |
| FSDP, `reshard_after_forward=False` | $16P/k$ per rank plus $2P\_L$ per retained group | $6P(k-1)/k$ |

Stage 1 shards the optimizer state and leaves the gradients and the bf16 parameters replicated, so it pays a reduce-scatter and an all-gather per step; stage 2 also shards the gradients and pays the same two collectives; stage 3 shards everything and adds the second gather of the backward pass. The table explains why stage 3 is chosen for the largest models despite moving the most bytes: its persistent state is the smallest, and the extra gather is exactly the one the token threshold lets it hide. It also shows what `reshard_after_forward=False` buys: two bytes per parameter of gathered weights kept alive across the step removes the second gather and drops the step back to stage 2's bytes. The choice between stages is therefore a constrained optimization -- fit the state in the card first, then choose the stage with the fewest exposed bytes among those that fit -- and the next subsection prices the exposed part.

### The Critical Token Count <a id="critical-tokens" name="critical-tokens"></a>

Whether the gathers hide is a comparison of two times. The forward all-gather of the next block can overlap the forward compute of the current block; if the gather finishes before the compute it is invisible, and if it does not, the difference is exposed on every step. Write the compute of one block on $T$ tokens per GPU as $2(1 + \varepsilon\_a) P\_L T$ FLOPs, where the factor two counts a multiply and an add per parameter per token, $\varepsilon\_a$ is the extra share of attention relative to the linear layers, and the achieved throughput is $\eta F$ FLOP/s ($F$ the peak of the GPU and $\eta$ the fraction the run achieves). The time to gather the next block's weights over a link of bandwidth $\beta$ bytes per second is $b\_p P\_L (k - 1)/(\beta k)$. Setting the two equal gives the forward threshold

$$T\_f^\ast = \frac{\eta F\\, b\_p (k-1)}{2 (1 + \varepsilon\_a)\\, \beta\\, k}.$$

The block size $P\_L$ has cancelled. So has the number of blocks $L$ and the total model size $P$: both compute and gather scale with the parameters of one block, so the token count above which the gather hides does not depend on how big the model is, only on the GPU's achieved throughput, the link's bandwidth and the size of the data-parallel group. This is the most useful single fact in the section. Larger models are harder to fit, not harder to hide; faster links and faster GPUs move the threshold in opposite directions, and $k$ moves it in the numerator.

The backward pass has the same shape with more compute per gathered byte -- a block's backward does roughly twice the forward's FLOPs and gathers the same bytes -- so the forward threshold is the binding one. Offload and prefetch shift the coefficients: the CPU-offload arm gathers over PCIe at a $\beta$ an order of magnitude smaller and is exposed unless tokens are large; prefetching two blocks ahead raises $u\_f$ and buys the time of two blocks' compute to hide one gather. All of them reduce to the formula with different constants, which is why the notebook prints $T\_f^\ast$ for both topology rows of the node and sweeps tokens around it.

Substitute Qwen3-8B's $k = 8$, $b\_p = 2$ and $\eta F = 200$ TFLOP/s: the numerator is $200 \times 10^{12} \times 2 \times 7 = 2.8 \times 10^{15}$, and the formula becomes $T\_f^\ast = 1.75 \times 10^{14} / ((1 + \varepsilon\_a) \beta)$ tokens for $\beta$ in bytes per second. The NVSwitch row's $\beta$ puts the threshold at a few thousand tokens per GPU; the PCIe-pair row's smaller effective bandwidth puts it several times higher. Two consequences follow that the sweep shows. Below the threshold, a run wrapped per block and prefetched spends a growing fraction of its step waiting for gathers, and at very small token counts its step time is dominated by communication rather than by FLOPs. Above the threshold the exposed fraction falls toward zero as $1/T$, and beyond it further tokens buy FLOPs at the GPU's rate rather than hiding more communication. And because $T\_f^\ast$ does not depend on $P$, a small model at the same token count and the same $k$ hides its gathers at the same point as Qwen3-8B; what changes with $P$ is only whether the persistent state fits.

### Prologue, Epilogue and the Step-Time Model <a id="fsdp-step-time" name="fsdp-step-time"></a>

The threshold $T\_f^\ast$ is the condition for a gather in the middle of the schedule to be hidden, and it says nothing about the two collectives that have no compute to hide behind. With per-block wrapping and prefetch, the schedule of a step is a chain. The all-gather of block 0 starts the step, and no compute is available before it, so its time $\alpha + b\_p P\_L (k-1)/(\beta k)$ is fully exposed. While block $i$ computes, the gather of block $i+1$ is in flight. After the last block's forward the backward runs with the same pattern of prefetched gathers, and the reduce-scatter of the last block, issued after its backward has produced the gradient, has no earlier block's backward left to overlap, so it too is exposed. Every other collective is hidden when $T \ge T\_f^\ast$. Writing $C(T) = 2(1 + \varepsilon\_a) P T /(\eta F)$ for the forward compute time of the whole model, and noting that the backward costs about twice the forward in FLOPs, the step time is

$$t\_{\text{step}}(T) \approx 3 C(T) + 2\alpha + \frac{(b\_p + b\_r)(k-1) P\_L}{\beta k} + 2L \max\left(0,\ \alpha + \frac{b\_p P\_L (k-1)}{\beta k} - \frac{C(T)}{L}\right),$$

where $L$ is the number of blocks and the last term sums the exposed excess of the $2L$ middle gathers over one block's compute time. The reduce-scatter of each middle block does not appear separately because its time equals the gather's in the same units: the backward of a block does twice the forward FLOPs and the reduce-scatter moves twice the bytes of the gather ($b\_r = 2 b\_p$), so the two inequalities are the same and one threshold covers both. This equality is a property of the byte and FLOP convention rather than a coincidence of the hardware; a run with bf16 reductions has $b\_r = b\_p = 2$ and its reduce-scatter hides at half the token count of its gathers.

The two fixed terms are the price of a pipeline that starts and ends with a collective. Their byte part is $(b\_p + b\_r) P\_L (k-1)/(\beta k)$: for Qwen3-8B at $k = 8$ with $b\_p = 2$, $b\_r = 4$, the numerator is $6 \times 193 \times 10^6 \times 7/8 = 1.01$ GB of traffic, which at $\beta = 100$ GB/s is about 10 ms plus two collective latencies. At a large token count that is a few percent of a step that lasts hundreds of milliseconds; at a small token count it is a floor that no amount of prefetch removes. The floor is the reason the exposed fraction behaves as $1/T$ above the threshold and as a constant near one below it: at $T \to 0$, $C(T) \to 0$, the middle gathers are all exposed, and the step is communication-bound; just above $T\_f^\ast$, the middle gathers are hidden and the fixed term dominates the exposed time, so the fraction is approximately $[2\alpha + (b\_p + b\_r) P\_L (k-1)/(\beta k)] / [3C(T)]$, falling as $1/T$.

Concrete values of $T\_f^\ast$ for the chapter's convention ($\eta F = 200$ TFLOP/s, $b\_p = 2$, $k = 8$, $\varepsilon\_a = 0.25$) follow from $T\_f^\ast = 1.4 \times 10^{14} / \beta$ tokens for $\beta$ in bytes per second.

| effective gather bandwidth $\beta$ | $T\_f^\ast$ tokens per GPU | exposed fraction at $T = 2,048$ |
|---|---|---|
| 70 GB/s (NVSwitch, loaded) | 2,000 | 0 |
| 35 GB/s (two-way PCIe pair) | 4,000 | 0.41 |
| 25 GB/s (PCIe pair of this node) | 5,600 | 0.55 |
| 10 GB/s (host memory via PCIe) | 14,000 | 0.80 |

The last row is the CPU-offload regime: the gather crosses PCIe to host memory and back, the effective bandwidth is the smaller number, and the threshold moves out of reach of a 40 GB card's memory budget. The table is why the notebook prints both topology rows of the node with the same formula: the prediction of where the sweep turns from communication-bound to compute-bound is the prediction of the row's $\beta$. The exposed fractions follow from the same step-time formula with $\alpha$ ignored and $L = 36$: at 2,048 tokens a block computes for 4.9 ms, the gather takes 4.8 ms at 70 GB/s, 9.6 ms at 35 GB/s, 13.5 ms at 25 GB/s and 33.8 ms at 10 GB/s.

Model FLOPs utilization follows from the same step time. The useful work of a step is $6 P T$ FLOPs (two per parameter per token in the forward and four in the backward, ignoring the attention term $\varepsilon\_a$), so

$$\text{MFU}(T) = \frac{6 P T}{t\_{\text{step}}(T) F}.$$

As $T \to \infty$, $t\_{\text{step}} \to 6(1 + \varepsilon\_a) P T/(\eta F)$ and MFU tends to $\eta/(1 + \varepsilon\_a)$, the achievable fraction of peak after the attention overhead. Below the threshold, MFU falls roughly linearly in $T$ because the step time approaches a constant while the useful work shrinks. A run that measures an MFU well below the asymptote and blames the GPU is usually a run whose tokens per GPU sit below the threshold of its row; the table above says by how much. The threshold is independent of how many blocks the model has, but the prologue and epilogue bytes are proportional to one block, so a model with more, smaller blocks pays a smaller fixed term and hides at the same token count -- another reason the per-block wrap is the default.

Three assumptions bound the model. It assumes every middle collective can overlap compute, which requires the gather to be issued on a communication stream and the compute on the default stream with the event ordering that FSDP's prefetch inserts; a wrapper that issues the gather and waits before the block's compute turns every gather into a prologue. It assumes the link delivers $\beta$ while compute runs, which holds for one data-parallel group on a dedicated NVLink or InfiniBand fabric and fails when tensor parallelism shares the same link. And it assumes the backward compute of block $i$ overlaps the reduce-scatter of block $i+1$, which holds in the reverse-order schedule; a schedule that finishes all backward passes before reducing the last gradient exposes that gradient's reduction at the end of the step, the epilogue term above.

### What the Notebook Measures <a id="notebook-62" name="notebook-62"></a>

The notebook tests three things at once: the memory formula term by term, the bytes formula for communication, and the threshold as a step function of tokens per GPU.

The model is Qwen3-8B, random-initialised on the meta device -- created without allocating storage, moved to the GPU with `to_empty`, and re-initialised with `reset_parameters()`; `to_empty` without the re-initialisation is one of the pitfalls, because it leaves the weights as whatever the allocator returned -- and then wrapped block by block with `fully_shard` under the mixed-precision policy of the section. The sweeps use synthetic tokens; one sanity run of 200 steps on a FineWeb-Edu slice through `d2l.PackedStream` checks that the loss decreases. The loss is chunked in every run, because the unchunked logits at 8,192 tokens need about 12.4 GB and do not fit the 40 GB card beside the rest of the step.

The oracle runs `FSDPLite` on two to four gloo ranks in float64 on the CPU against a single-process copy of the same model: parameters, gradients and the optimizer update agree after every step, and `CommCounter`'s byte counts equal the formula exactly, both for the gather of each block and for the reduce-scatter of the backward pass. This is the part that runs on a laptop; the `fully_shard` cell that uses gloo on two to four CPU ranks with a four-block `d2l.GPT` of hidden size 64 runs where the build image supports it, and the two-GPU `fully_shard` check runs on the reference pair.

The sweep on the node varies four things: the wrapping (one block, two blocks, four blocks, the whole model), prefetch on and off, `reshard_after_forward` on and off, and the tokens per GPU at $1/4, 1/2, 1, 2, 4$ times the predicted $T\_f^\ast$, rounded to multiples of 1,024 and capped at 16,384. Each configuration records `max_memory_allocated` and `max_memory_reserved`, the step time and the exposed fraction from `d2l.exposed_comm` run on a profiler trace; `d2l.comm_events` reads the profiler's collective events and compares their bytes with the formula. Allocated memory is the number compared to the formula; reserved memory is reported beside it because fragmentation moves the reserved number and not the allocated one, and a table that compares only reserved will blame the formula for the allocator. The prediction table puts each term of the peak memory beside the snapshot: the sum of terms is checked to lie within ten percent of the measured peak, and a larger miss is decomposed with `torch.cuda.memory._dump_snapshot` and its largest unaccounted block named -- usually the root group's buffer, the logits or an NCCL buffer.

The claims that survive noise are three. Peak memory is within 10% of the sum of the terms. The whole-model wrap exposes the gathers on every token count, and the per-block wrap with prefetch hides them above $T\_f^\ast$, with the exposed fraction following the predicted step. And the profiler's collective bytes are within 2% of the bytes formula. The sweep is also where the dials stop being abstract: a run at fixed tokens that changes only the wrapping shows memory fall and exposed time rise, and a run at fixed tokens that enables prefetch shows the exposed time drop while the reserved memory rises.

Two protocol details make the sweep reproducible. Each configuration runs in a fresh process or with `torch.cuda.empty_cache()` and a freshly wrapped model, because prefetch and wrapping are fixed at wrapping time, and a cached allocator pool from one configuration makes the next configuration's reserved memory depend on the previous one's shapes. Every measured step is preceded by at least three warmup steps and a `torch.cuda.reset_peak_memory_stats()`, and the reported time is the median of five steps taken after a synchronize; the sweep prints the per-step times beside the median so that a cell can be judged noisy from its own spread. The bytes column is read from the profiler's collective events rather than from a model of them, and the profiler is enabled only for the measured steps because the trace itself adds overhead and memory. The prediction table lists every coefficient with its source: $\eta$ from the kernel benchmark of the node, $\beta$ from the committed alpha-beta fit for the message size, $\varepsilon\_a$ from the FLOPs count of the block, and the transient coefficients from the snapshot's buffer inventory. When a measured cell misses the prediction by more than the tolerance, the notebook names the largest unaccounted allocation rather than fitting a coefficient to the miss.

### Summary <a id="summary-2" name="summary-2"></a>

- FSDP (ZeRO stage 3) keeps only $1/k$ of the parameters, gradients and optimizer state on each rank of a $k$-way data-parallel group, and materializes a group's weights by means of a forward all-gather, a backward all-gather and a reduce-scatter of the gradient.
- The life cycle is per wrapped group: fp32 shards persist, bf16 weights are gathered and released, gradients are reduce-scattered into fp32 shards, and the optimizer steps on shards. The root group is not resharded after forward by default.
- Wrapping granularity sets the size of the gathered message and the overlap; per-block wrapping with prefetch is what lets the gathers hide. `reshard_after_forward`, CPU offload, unsynchronized gradient accumulation and sharded norm clipping are the other dials, each with a memory or byte cost.
- `FSDPLite` implements the flat-parameter version in about a hundred lines: an all-gather in forward, a reduce-scatter in the backward of that all-gather, and an fp32 optimizer step on the local shard. It agrees with a single-process model in float64 and with the library in bytes.
- Peak memory is $16P/k + (u\_f + u\_b) P\_L + M\_{\text{root}} + M\_{\text{act}} + M\_{\text{logits}} + M\_{\text{other}}$, with $u\_f = 4$, $u\_b \le 14$, and the logits and the root group often the terms that decide whether the model fits.
- Bytes per rank per step are $((k-1)/k)(b\_p P (1 + r) + b\_r P)$, $8P(k-1)/k$ for bf16 gathers and fp32 reductions with resharding; for mixed-precision FSDP this equals fp32 DDP's ring all-reduce volume.
- The forward gather of the next block hides behind the current block's compute when $T \ge T\_f^\ast = \eta F b\_p (k-1)/(2(1 + \varepsilon\_a) \beta k)$. The threshold is independent of the model size and depth; it falls with faster links and rises with $k$.
- The backward of the all-gather is the reduce-scatter, so the optimizer must wait for the last reduce-scatter; under unsynchronized accumulation the pending full gradients cost 4 bytes per parameter per block, and local losses must be scaled by local over global token counts.
- The transient coefficients are a buffer inventory: $u\_f = 2(1 + d)$ for prefetch distance $d$, and $u\_b \le 14$ for current weights and gradient, the prefetched group's weights and gradient buffer, and cast staging. Unchunked logits hold $10 V T$ bytes; the caching allocator's allocated and reserved peaks differ by fragmentation.
- The step time is the forward and backward compute plus a prologue gather, an epilogue reduce-scatter, and the exposed excess of the middle gathers; MFU tends to $\eta/(1 + \varepsilon\_a)$ at large $T$ and falls roughly linearly below $T\_f^\ast$. The bytes table across ZeRO stages makes the stage-3 extra gather the only byte difference from stage 2.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) ZeRO-2 against ZeRO-3 at scale.** Using the table of training state per GPU at the end of the backward pass, with Adam in fp32, compute the persistent bytes per rank for Qwen3-8B under ZeRO stage 2 and ZeRO stage 3 at $k = 64$. Which state term dominates each, and at what $k$ does stage 2 stop fitting a 40 GB card?
1. **(derive) Thresholds for other links.** Evaluate $T\_f^\ast$ for the PCIe-pair row of the node and for an inter-node link. By what factor does the threshold move, and what would the gather bandwidth have to be to bring it below 1,024 tokens per GPU?
1. **(measure) All-gather bandwidth by message size.** Measure the all-gather bandwidth at the per-group byte count of each wrapping in the notebook (one, two, four blocks, whole model) and compare with the bandwidth implied by the alpha-beta fit for that message size. At which message size does the measured bandwidth reach 90% of the fitted $\beta$, and does that size justify the two-block wrap?
1. **(measure) Unsynchronized accumulation.** Measure peak memory and step time with gradient accumulation over four microbatches, with and without `set_requires_gradient_sync(False)` on the first three. Explain the memory difference with the formula, and state when the trick is worth its cost.
1. **(check) The root group stays gathered.** Read a memory snapshot around the forward pass of a wrapped model and identify the storage that belongs to the root group's gathered weights and reduction buffer. Then wrap the head with `reshard_after_forward=True`, and measure the memory returned and the extra gather time.
1. **(open) Hierarchical sharding.** Shard within each node and replicate the shards across nodes, and derive the bytes per rank per step for this layout against flat sharding across two nodes. When does the hierarchy save more bytes than it costs in a second collective?
1. **(code) Padding and divisibility.** Change `FSDPLite` to shard without padding by giving each rank a different shard length. Where does the reduce-scatter require equal counts, and what does the all-gather need to reconstruct the flat vector? Compare the alternating-length shard with the padded design on a parameter count that is prime.
1. **(derive) Retaining the weights.** For a model of $L$ identical blocks with $P\_L$ parameters each, compute the bytes per rank per step and the persistent plus transient memory with `reshard_after_forward=True` for every block and with it `False` for every block. At what $T$ does the retained variant hide more communication than it costs in memory?
1. **(derive) Exposed fraction at two token counts.** Using the step-time model with $\alpha$ ignored, $\beta = 35$ GB/s, $L = 36$, $P\_L = 193 \times 10^6$ and $\eta F = 200$ TFLOP/s, compute the exposed fraction at $T = 1,024$ and $T = 4,096$ and compare with the table's value at $2,048$.
1. **(derive) Prefetch distance two.** With a prefetch distance of two blocks, rewrite $u\_f$, $u\_b$ and the token threshold. At the fixed 40 GB memory budget, what token count remains for activations and logits after the larger transient, and is the deeper prefetch worth it on the PCIe-pair row?
1. **(check) Unequal token normalization.** Run the two-rank oracle with one rank holding twice the tokens of the other, first with the mean of local means as the loss and then with each local loss scaled by $T\_r / T\_{\text{glob}}$. Compare both against the single-process reference and state which rank's parameters drift and in which direction.
1. **(measure) Allocated against reserved.** For two wrapping choices, record `max_memory_allocated` and `max_memory_reserved` with and without `expandable_segments`. Attribute the gap to the largest blocks in a memory snapshot and say which number your peak-memory formula predicts.
1. **(open) The stage to fit a card.** At $k = 64$ and a 40 GB card, use the ZeRO table to choose between stages 2 and 3 for Qwen3-8B, then check whether the extra step-3 gather is hidden at the token count the card allows. State the smallest $k$ at which stage 2 stops fitting the state alone.

## Tensor and Sequence Parallelism <a id="sec_lm_tensor_parallel" name="sec_lm_tensor_parallel"></a>

In [Tensor versus data parallelism](19_chapter_computational-performance.md#ex_mgp-tensor) of [Section 13.7](19_chapter_computational-performance.md#sec_sharding), the reader split the MLP $Y = \phi(X W\_1) W\_2$, with $W\_1 \in \mathbb{R}^{d \times 4d}$ and $W\_2 \in \mathbb{R}^{4d \times d}$, by columns and by rows across $t$ devices: each device computed $\phi(X W\_{1,i}) W\_{2,i}$, one all-reduce summed the partial outputs, and a count of bytes against data parallelism showed that tensor parallelism sends fewer bytes only while the token count is small. Take the same split to Qwen3-8B on eight GPUs. Each of its 36 layers has $d = 4{,}096$, 32 query heads and 8 key-value heads of dimension 128, 42 million attention parameters and 151 million in the MLP, 193 million in all. A layer performs four all-reduces of an activation of $b s d$ elements, two in the forward pass and two in the backward, while the arithmetic each GPU performs for the layer is divided by eight. At 4,096 tokens one activation is 32 MiB, the four ring all-reduces send 224 MiB per GPU and layer against 593 GFLOP of arithmetic: about 0.8 ms of bytes against 3 ms of compute on an NVSwitch link of 300 GB/s, and 15 ms of bytes against the same 3 ms across a network card twenty times slower. Whether the layer becomes faster depends on the link, not on the memory saved. Three questions are left open by the exercise: which pairs of operators make the gradients correct, which parameters need a reduction of their own, and where the split should stop.

The section answers them in turn. The subsection on [the column and row sides of a linear layer](#tp-column-row) derives the two placements, and [the conjugate operators](#tp-conjugate) $f$ and $g$ show why the forward and backward collectives come in pairs, with the counter-example in which deleting one backward all-reduce leaves the input gradient wrong by exactly the off-rank terms. [Attention by heads](#tp-attention) splits query heads, splits or replicates key-value heads, and states in one sentence when a replicated parameter needs an all-reduce. [Sequence parallelism](#tp-sequence) trades each all-reduce for a reduce-scatter and an all-gather, keeps the bytes unchanged, and divides the saved activations of the norms and dropout by $t$. [Bytes, FLOPs and the ratio](#tp-ratio) derives the communication-to-compute ratio of tensor parallelism, shows that it is independent of batch and sequence length, evaluates it for Qwen3-8B beside [Placement of the Parallel Axes](24_chapter_lm-05-hardware.md#subsec_lm_hw_layout), and says what tensor parallelism buys besides memory and where it stops.

Throughout, $b$ is the microbatch, $s$ the sequence length, $d$ the model width, $e$ the bytes per element (two for bf16), $t$ the degree of tensor parallelism and $P\_L$ the parameters of one transformer layer. `d2l.tp_costs(shape, par, ...)` returns the `comm`, `mem` and `flops` entries of one step per GPU, `CommCounter` counts the bytes of the collectives a block issues, and `d2l.TPBlock` is the from-scratch block of this section. The ring volumes are those of [Ring Allreduce](19_chapter_computational-performance.md#subsec_mg-ring), and the ratio is compared with `axis_ratio` of [Placement of the Parallel Axes](24_chapter_lm-05-hardware.md#subsec_lm_hw_layout).

### The Column and Row Sides of a Linear Layer <a id="tp-column-row" name="tp-column-row"></a>

Consider a linear layer $Y = X W + b$ with $X \in \mathbb{R}^{b s \times d}$, $W \in \mathbb{R}^{d \times d\_{\text{out}}}$ and bias $b \in \mathbb{R}^{d\_{\text{out}}}$, whose weight is cut in one of the two ways that keep a matrix product local. In a *column-parallel* layer the columns of $W$ are cut into $t$ blocks $W\_i \in \mathbb{R}^{d \times d\_{\text{out}}/t}$, and the bias is cut into matching blocks $b\_i \in \mathbb{R}^{d\_{\text{out}}/t}$. Rank $i$ computes $Y\_i = X W\_i + b\_i$: the input $X$ is replicated on every rank, the output is sharded along its feature dimension, and the forward pass issues no collective. The weight slice, the bias slice and their gradients belong to one rank, so none of them needs a reduction; only the gradient with respect to the replicated input $X$ is a sum over the ranks, which is the subject of the next subsection. In a *row-parallel* layer the rows of $W$ are cut into $W\_i \in \mathbb{R}^{d/t \times d\_{\text{out}}}$ and the input is cut into feature slices $X\_i \in \mathbb{R}^{b s \times d/t}$. Rank $i$ computes the partial output $Z\_i = X\_i W\_i$ and one all-reduce sums the partials into $Z = \sum\_i Z\_i$, which is replicated on every rank. The bias is added once: after the all-reduce, on every rank, where it is the same replicated value; adding it on every rank *before* the all-reduce would sum $t$ copies.

The pair that matters is a column-parallel layer followed by a row-parallel one. For the MLP of [Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block), write $Z = \phi(X A) B$ with $A \in \mathbb{R}^{d \times d\_{\text{ff}}}$, $B \in \mathbb{R}^{d\_{\text{ff}} \times d}$ and $\phi$ elementwise. Rank $i$ owns the columns $A\_i \in \mathbb{R}^{d \times d\_{\text{ff}}/t}$ and the rows $B\_i \in \mathbb{R}^{d\_{\text{ff}}/t \times d}$, computes $U\_i = \phi(X A\_i)$ and $Z\_i = U\_i B\_i$, and the layer's output is the sum $Z = \sum\_i Z\_i$ obtained by one all-reduce. For the SwiGLU MLP of Qwen3-8B, which has $W\_g$, $W\_1$ of shape $d \times 12{,}288$ and $W\_2$ of shape $12{,}288 \times d$, the pair is applied to $U\_i = \mathrm{silu}(X W\_{g,i}) \odot (X W\_{1,i})$ and $Z\_i = U\_i W\_{2,i}$; $W\_g$ and $W\_1$ must be cut along their columns in the same order, since their outputs are multiplied element by element. The biases follow the two rules above: those of $W\_g$, $W\_1$ and $W\_2$ are cut with the columns and cost nothing, while the bias of $W\_2$ is replicated and added once after the sum.

### Gradients of the Two Placements <a id="tp-gradients" name="tp-gradients"></a>

The forward rules of the two placements are short; their backward rules are where the sharding shows. Write $\bar Y = \partial L / \partial Y$ for the upstream gradient of a tensor and treat a batch of $N = b s$ tokens as the rows of $X$.

For the column-parallel layer $Y\_i = X W\_i + b\_i$, the output $Y\_i$ is sharded along features and so is its gradient $\bar Y\_i$. Rank $i$ holds everything needed for the parameter gradients:

$$\bar W\_i = X^{\mathsf{T}} \bar Y\_i, \qquad \bar b\_i = \sum\_{\text{tokens}} \bar Y\_i,$$

which are the ordinary linear-layer gradients computed on the local slice, with no collective. The gradient with respect to the replicated input is the sum of the per-rank contributions $\bar X^{(i)} = \bar Y\_i W\_i^{\mathsf{T}}$; rank $i$ computes only its own term, and the all-reduce of $f$'s backward forms $\bar X = \sum\_i \bar X^{(i)}$. This is the entire communication budget of the column-parallel layer: none in the forward pass, one all-reduce in the backward pass.

For the row-parallel layer $Z\_i = X\_i W\_i$ with the sum $Z = \sum\_i Z\_i + b$, the upstream gradient $\bar Z$ is replicated on every rank because $Z$ is. The backward of $g$ passes it through unchanged, and rank $i$ computes

$$\bar X\_i = \bar Z W\_i^{\mathsf{T}}, \qquad \bar W\_i = X\_i^{\mathsf{T}} \bar Z,$$

again with no collective: $\bar X\_i$ is the feature slice of the input that rank $i$ owned, and $\bar W\_i$ is the slice of the weight. The gradient of the replicated bias is $\bar b = \sum\_{\text{tokens}} \bar Z$, the complete sum, and every rank computes the same value, so no reduction is needed. The communication budget is mirrored: one all-reduce in the forward pass, inside $g$, and none in the backward.

The two layers therefore pay one all-reduce each per direction of the step, and the asymmetry is a statement about which tensor is shared. The column-parallel weight is sharded, so its gradient is local and the shared input's gradient is summed; the row-parallel input is sharded, so its gradient is local and the shared output is summed. A layer that mixed the placements differently -- for instance a row-parallel layer fed by a replicated input -- would have a local input gradient that its producer could not use unless the producer were also replicated.

The residual stream completes the picture. A transformer block is $X\_{\ell+1} = X\_\ell + \mathrm{Sublayer}(X\_\ell)$: the sublayer contains the column-parallel and row-parallel pair with its $f$ at the input and its $g$ at the output, and the residual connection adds the identity. In the forward pass, $g$'s all-reduce returns the replicated sublayer output, which adds to the replicated residual $X\_\ell$ without further communication. In the backward pass the upstream gradient of $X\_{\ell+1}$ arrives replicated; the identity branch passes it to $X\_\ell$ unchanged, and the sublayer branch passes it through the reverse of $g$ (identity) and the reverse of $f$ (all-reduce) before the sum. Both contributions to $\bar X\_\ell$ are replicated, so $\bar X\_\ell$ is replicated and the block boundary is a tensor-parallel-invariant point: every block's input and input gradient have the same layout, which is what lets a stack of blocks compose without redistribution between them and lets sequence parallelism start the next block's norms from the token shard of the same replicated gradient.

### The Conjugate Operators f and g <a id="tp-conjugate" name="tp-conjugate"></a>

The collectives of the column-row pair are not two all-reduces of the same kind; each is one half of an adjoint pair. Define two operators that act at the interfaces of a branch. $g$ is the sum of the rank-local partial outputs: its forward pass runs one all-reduce over the tensor-parallel group and returns the replicated sum, and its backward pass is the identity, because in $Z = \sum\_i Z\_i$ every partial output $Z\_i$ enters with coefficient one and receives the upstream gradient $dZ$ unchanged. $f$ is the identity in the forward pass, because every rank feeds the same replicated input $X$ into its branch, and its backward pass runs one all-reduce: rank $i$'s branch contributed a term $dX\_i$ to the gradient of $X$, and the gradient of the shared input is the sum $dX = \sum\_i dX\_i$. One all-reduce lies on the forward path of $g$ and on the backward path of $f$; the other direction of each operator is the identity. The pair is therefore conjugate, and a branch that starts with $f$, multiplies by column-parallel weights, applies its nonlinearity, multiplies by row-parallel weights and ends with $g$ computes the same function and the same gradients as one unsharded branch.

| operator | forward | backward |
|---|---|---|
| $f$ | identity (input replicated) | all-reduce (sum of rank-local input gradients) |
| $g$ | all-reduce (sum of rank-local partial outputs) | identity (every partial receives $dZ$) |

<!-- Figure slot: fig_lm_par_tp_fg: the conjugate operators f and g around a column-row pair: forward arrows run through f (identity), the column-parallel block, the elementwise nonlinearity and the row-parallel block out of g (all-reduce); backward arrows reverse through g's identity, the blocks and f's all-reduce. -->

`torch.autograd.Function`, the tool of [Section 5.4](10_chapter_builders-guide.md#sec_custom_layer), holds each of the two operators in a dozen lines. The process group is an argument because a tensor-parallel group is a submesh, and the check of the two adjoints is `torch.autograd.gradcheck` on a small matrix together with the comparison of the block against an unsharded copy.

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

The two linear modules wrap those operators. `ColumnParallelLinear` holds a $d\_{\text{in}} \times d\_{\text{out}}/t$ weight slice and a $d\_{\text{out}}/t$ bias slice and issues no collective; `RowParallelLinear` holds a $d\_{\text{in}}/t \times d\_{\text{out}}$ slice, calls `_Reduced` on its partial product, and adds its replicated bias after the reduction. The initialization remark matters for the oracle: drawing each shard with `normal_(0, 1/sqrt(d_in))` gives the right distribution on every degree, but different matrices at different $t$; `d2l.copy_to_tp` draws the full matrix once from one seed and slices it, so degree 2 and degree 4 start from the same weights. The book exports `d2l.ColumnParallelLinear`, `d2l.RowParallelLinear`, `d2l.copy_to_tp` and `d2l.reduce_from_tp`; the last gathers sharded outputs and gradients for comparison with a reference and is not used in training.

The counter-example is a one-line change. Replace `_Replicated.backward` by the identity, as a straight-through estimator would, and rank $i$ keeps $dX\_i$ instead of $\sum\_j dX\_j$; its gradient is wrong by exactly $\sum\_{j \ne i} dX\_j$, the terms from the off-rank branches. For $t = 2$ and a two-layer MLP the two ranks' gradients differ by the two branch terms, and across a stack of blocks the residual stream carries the error forward. The notebook runs this cell in float64, prints the residual against the direct sum, and asserts that it equals the off-rank sum rather than a small tolerance.

The word conjugate is meant in the sense of adjoint operators. Equip the replicated space on each rank with the Euclidean inner product and the sharded space with the sum of the ranks' inner products, so that $\langle (u\_i), (v\_i) \rangle = \sum\_i \langle u\_i, v\_i \rangle$. A column-row pair is a linear map $A$ from the replicated input space to the replicated output space that factors through the sharded intermediate $U$: $A = g \circ B \circ f$, where $f$ replicates the input (locally the identity) and $g$ sums the partial outputs. The adjoint of $g$ in this inner product sends the replicated output gradient $\bar Z$ to the tuple $(\bar Z, \ldots, \bar Z)$ of sharded gradients, which is the identity map on a replicated input; the adjoint of $f$ sends the tuple of local input gradients $(\bar X^{(i)})$ to its sum, which is an all-reduce. The backward pass of autograd is the adjoint of the forward map, so the pair $(f, g)$ with their reversed directions is not an approximation of the gradient of the sharded layer: it is exactly the transpose of its forward map, and the float64 check is testing that the implementation has not slipped by a rank or a factor of $t$.

A stack places the operators in a fixed order. A block with attention and MLP has the forward sequence $f\_{\text{attn}}$, the column-parallel projections, the row-parallel output and $g\_{\text{attn}}$, then $f\_{\text{mlp}}$, the two column-parallel gates, the row-parallel output and $g\_{\text{mlp}}$. The backward pass traverses the same sequence in reverse, which means the two forward all-reduces (one per $g$) and the two backward all-reduces (one per $f$) alternate in the collective stream of the tensor-parallel communicator. Across $L$ layers that is $L$ $f$-all-reduces and $L$ $g$-all-reduces in the forward pass and the same count in the backward, every one of them on the same process group and therefore matched by position, as [Section 23.1](#sec_lm_multinode_jobs) requires. A pipeline stage that is a subset of the layers fixes a subsequence of this stream, and every rank inside the tensor-parallel group must hold the same subset; a stage that skips a block on one rank only shifts that rank's stream by two collectives and hangs the group at the next matched pair. The operators are also the right place to attach the sequence-parallel redistribution: the all-gather and reduce-scatter of the next subsection are the same two adjoint maps between the token-sharded and replicated layouts, written on a different axis.

### Attention by Heads <a id="tp-attention" name="tp-attention"></a>

In attention, the matrix that is naturally split is the head. A multi-head attention with $H$ query heads, $H\_{kv} \le H$ key-value heads (the grouped-query form of [Shared Keys and Values](16_chapter_attention-01-queries-keys-and-values.md#subsec_kv-head-sharing)), head dimension $d\_h$ and $d = H d\_h$ has four projections: $W\_Q \in \mathbb{R}^{d \times H d\_h}$, $W\_K, W\_V \in \mathbb{R}^{d \times H\_{kv} d\_h}$ and $W\_O \in \mathbb{R}^{H d\_h \times d}$. In Qwen3-8B, $H = 32$, $H\_{kv} = 8$, $d\_h = 128$, $d = 4{,}096$: $W\_Q$ and $W\_O$ each hold 16.8 million entries, $W\_K$ and $W\_V$ 4.2 million each, and the four together make the 42 million attention parameters of a layer. Split $W\_Q$ by columns into blocks of $H/t$ query heads: rank $i$ computes the queries and the attention scores of its $H/t$ heads for every token. The keys and values follow a condition. When $t$ divides $H\_{kv}$, split $W\_K$ and $W\_V$ by columns into $H\_{kv}/t$ heads per rank as well; when it does not, replicate the key-value heads: assign query heads to their KV group and give each rank a copy of the KV heads its query heads read, which makes each KV head live on a replica group of the ranks that share it. For Qwen3-8B at $t = 8$ each rank owns four query heads and one key-value head, and no communication is needed inside attention; at $t = 16$ each rank would own two query heads and one key-value head replicated on the two ranks that share its group, since a key-value head serves four query heads.

Each rank computes attention for its local query heads with its local keys and values, multiplies the local head outputs by its rows of $W\_O$ ($H/t$ heads' columns of $W\_O$), and produces a partial output $Z\_i = O\_i W\_{O,i}$ that $g$ sums with one all-reduce. Attention is therefore one column-row pair: one all-reduce in the forward pass and one in the backward, both of $b s d$ elements. With the MLP of the previous subsections the layer pays four all-reduces in all, two per sublayer on the forward and backward paths.

A replicated key-value head changes the gradient rule. When a KV head is replicated over a replica group $R \subseteq \\{0, \ldots, t-1\\}$, each rank in $R$ computes the gradient of that head's rows of $W\_K$ and $W\_V$ from its own query heads and tokens; the complete gradient is the sum over $R$, which one all-reduce over the replica group produces (not over the whole tensor-parallel group unless $R$ is the whole group). Query projections are never replicated when $t$ divides $H$, and their weights and gradients belong to one rank. The per-head QK-norm of Qwen3 follows the same placement: a split head's norm weights live on one rank and need no reduction, while a replicated KV head's QK-norm weights are replicated and are summed over the same replica group as the head. Shared norms are governed by the rule of the next subsection.

The shapes inside the split attention say how much of the arithmetic each rank does. On rank $i$ the queries are $(b, s, H/t, d\_h)$, the keys and values $(b, s, H\_{kv}/t, d\_h)$ when $H\_{kv}$ divides by $t$; each of the $H/t$ query heads is paired with its key-value group, and the attention scores of one head are an $s \times s$ matrix per batch element. The scores are never materialized by a fused kernel, but the arithmetic they stand for is $4 b s^2 d / t$ FLOPs per rank (two for $Q K^{\mathsf{T}}$ and two for the weighted sum of values), which is the $\varepsilon\_a$ term of the ratio below; for $s = 4{,}096$ it is about 7 percent of the linear layers' $6 b s P\_L / t$. The attention computation on rank $i$ reads only rank $i$'s heads, so it issues no collective: the entire tensor-parallel communication of attention is the row-parallel output projection's $g$ and the corresponding $f$ in the backward pass. A non-fused implementation that stores the scores would hold $b (H/t) s^2 e$ bytes per rank for them, which at $s = 32{,}768$, $H/t = 4$ and two bytes per element is 8.6 GB for one layer; the fused kernel removes both that tensor and the $s \times s$ write traffic, and its absence is a memory failure rather than a communication one. When $t$ exceeds $H\_{kv}$, the replicated path applies: each rank still computes its $H/t$ query heads against its copy of the key-value heads, the copies are identical, and the head-to-rank map is many-to-one as the replica-group rule requires.

<!-- Figure slot: fig_lm_par_tp_attention: query heads assigned to ranks with key-value heads split across ranks when t divides H_kv, and key-value heads replicated over replica groups when it does not; the head-to-KV groups and the ranks holding them shaded. -->

### Replicated Parameters <a id="tp-replicated" name="tp-replicated"></a>

The weights that are not sharded are the shared norms (width $d$), the biases of row-parallel layers and any query-key projection bound to a replicated KV head. The rule for all of them fits in one sentence: **a replicated parameter needs an all-reduce of its gradient if and only if each rank's loss depends on the parameter through a different part of the computation; when each rank computes the same complete gradient, an all-reduce multiplies it by $t$.**

Without sequence parallelism every rank holds the full sequence. The pre-attention and pre-FFN RMSNorm act on the same replicated input, and after the backward of the following $f$ every rank holds the same full $dX$; the norm weight's gradient is therefore complete and identical on every rank. No reduction is issued, and adding one makes the gradient $t$ times too large. Under sequence parallelism the norm sees only the rank's token shard, so each rank's loss depends on the norm weight through different tokens and the gradient is partial; the all-reduce over the tensor-parallel group is required, and forgetting it leaves the $t$ copies of the norm weight with different values after the optimizer step. A row-parallel layer's bias, added after the all-reduce, is the same complete gradient on every rank and needs no reduction; a bias added before the all-reduce on every rank would have both its value and its gradient multiplied by $t$. A replicated KV projection is the other case in which ranks see different parts of the computation, and its gradient is summed over its replica group as described above. Replicated parameters are small (a vector of width $d$ against $P\_L$ parameters per layer), so the pitfall is not the cost of a reduction but the correctness of omitting or adding one.

The cases collect in one table, and each row is a choice between an
unnecessary reduction and a missing one.

| parameter | each rank's gradient | reduction |
|---|---|---|
| norm weight, no sequence parallelism | complete and identical | none; adding one multiplies by $t$ |
| norm weight, with sequence parallelism | partial over the token shards | all-reduce over the tensor group |
| row-parallel bias added after the all-reduce | complete and identical | none |
| bias added before the all-reduce on every rank | value and gradient both multiplied by $t$ | the placement is the bug |
| query-key projection replicated under grouped queries | partial over the replica group | all-reduce over the replica group |

The table is also the test the float64 oracle runs: for each row it compares
the backward with the single-process gradient with the reduction on and off,
and the rows that need no reduction fail by exactly the factor $t$ when it is
switched on.

### Sequence Parallelism <a id="tp-sequence" name="tp-sequence"></a>

Tensor parallelism as described so far shrinks the feature and head dimensions inside the GEMMs but not the residual stream. After every $g$ all-reduce, each rank holds the full $(b, s, d)$ output and saves it for the backward pass; the pre-norms, the residual adds and the dropout operate on and store the full sequence on every rank, so part of the activation memory does not fall with $t$. *Sequence parallelism* (Korthikanti et al., 2022) shards those activations along the token dimension, so that between the tensor-parallel GEMMs rank $i$ holds only $b \times s/t$ tokens. Norms and residual adds act per token and commute with the split; dropout acts per token once each rank draws from its own random stream (a shared seed would apply the same mask pattern to different tokens), and the from-scratch block offsets its generator by rank.

The collectives change shape but not volume. In the forward pass of a sublayer, a token shard is all-gathered along the sequence dimension into the full $(b, s, d)$ tensor that the column-parallel GEMMs expect; the rank computes its heads or features on the full sequence, the row-parallel output is a partial $(b, s, d)$ tensor, and a reduce-scatter over the sequence dimension sums the partials across ranks and returns each rank's token shard. The forward all-reduce $g$ therefore becomes a reduce-scatter after the row-parallel output and an all-gather before the next column-parallel input, each moving half its volume. In the backward pass the adjoint of the forward all-gather is a reduce-scatter and the adjoint of the reduce-scatter is an all-gather, so the input-gradient $f$ all-reduce splits the same way. Each sublayer has one all-gather and one reduce-scatter in each direction, four per sublayer and eight per layer; each moves $(t-1)/t$ of the $b s d e$ message where a ring all-reduce moves $2(t-1)/t$, so the per-layer bytes are

$$B\_{\text{SP}} = 8\frac{t-1}{t}\\, b s d e,$$

The bytes are unchanged and the activation memory falls in the regions between the GEMMs. Megatron-LM's itemized count is $34 b s d$ bytes per layer without sequence parallelism and $(10 + 24/t) b s d$ bytes per layer with it (Korthikanti et al., 2022); for Qwen3-8B at $d = 4{,}096$ and $t = 8$, that is 139 KB against 53 KB per token per layer, with the gated MLP of [Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block) adding the gate activations on top of the GPT-3 count at the same dependence on $t$. The degree $t$ divides the 24 term and leaves the 10 term fixed. Full activation recomputation composes with the split: it stores only each layer's input ($2d$ bytes per token in bf16, or $4d$ in fp32) and recomputes the layer in the backward pass, at one extra forward pass of compute as [Activation Checkpointing](19_chapter_computational-performance.md#subsec_mp-checkpointing) counts it. Attention still computes its $s \times s$ scores for each local head over the full sequence, so sequence parallelism does not shorten the attention term; that term belongs to [Section 23.5](#sec_lm_context_parallel).

PyTorch's DTensor form states the same placements. `SequenceParallel()` shards a norm's or dropout's activations along the sequence dimension while replicating its weights; `ColwiseParallel()` and `RowwiseParallel()` shard a linear layer's weight and choose the input and output layouts, redistributing between a sequence shard and a replicated activation exactly where the all-gather and reduce-scatter stand; `PrepareModuleInput` and `PrepareModuleOutput` insert a redistribution at a module boundary; and `loss_parallel()` computes the cross-entropy from logits sharded on the vocabulary dimension. For the configurable block of [Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block), with its input a sequence-sharded tensor, the plan names the modules of `d2l.TransformerBlock` directly:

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

A `ColwiseParallel` entry given `Shard(1)` input redistributes the sequence shard to the replicated input its GEMM wants (the all-gather before the column-parallel block); a `RowwiseParallel` entry with `Shard(1)` output redistributes the partial output to the sequence shard (the reduce-scatter after the row-parallel block); and the `SequenceParallel` norms keep their weights replicated while their activations stay token-sharded. `parallelize_module` wraps the styles around the module's `forward` so that no line of the block changes.

### The Memory Ledger of a Tensor-Parallel Layer <a id="tp-memory" name="tp-memory"></a>

The ratio of the next subsection prices communication; a second table prices memory, because that is what tensor parallelism is bought for. Every row scales the per-rank number of a full model by $1/t$ or leaves it independent of $t$, and the rows are the ones a memory prediction sums.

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

The third and fourth rows are the reason tensor parallelism and sharded data parallelism are composed rather than chosen. A tensor-parallel rank holds $1/t$ of the parameters and of their optimizer state, and an FSDP shard over a data-parallel group of $k$ ranks cuts that remaining state by $1/k$, so the product $t k$ is what must cover the 131 GB of Qwen3-8B's state -- at the size of the eight-GPU node, $t k = 8$ in either ordering of the two. What FSDP cannot shard is the activation term of the forward pass inside a layer; sequence parallelism divides the portion of it that lies between the GEMMs by $t$, and the attention scores and MLP intermediates inside the GEMMs are the remainder. The paper's count of $34 b s d$ bytes per layer without sequence parallelism is the number this ledger enters in the fifth row; its attention term is proportional to $s^2$ only if scores are materialized, and a fused kernel removes it, which is why the activation table of the notebook counts what the autograd graph actually saves rather than a formula with an attention term.

The activation row also shows how the two parallelisms interact with activation checkpointing. Checkpointing stores a layer's input, $2 T d$ bytes, and recomputes the rest; sequence parallelism shards that input by $t$ as well, so the stored floor becomes $2 T d / t$. At $T = 8{,}192$, $d = 4{,}096$, $t = 8$ it is 8 MB per layer, 288 MB for the model, against 2.4 GB when all tokens are replicated on every rank. The checkpointed tensor-parallel block of the chapter assignment is therefore the layout that fits a long-sequence step on the eight-GPU node: $t$ covers the weights and the activations between the GEMMs, $k = 8/t$ covers the rest of the state, and the remaining memory is the logits, which the vocabulary-parallel head and its chunking keep at $1/t$ of the unsharded size.

### Bytes, FLOPs and the Ratio <a id="tp-ratio" name="tp-ratio"></a>

The bytes of one layer follow from its four all-reduces. A ring all-reduce of a message of $M$ bytes moves $2(t-1)M/t$ bytes per rank ([Ring Allreduce](19_chapter_computational-performance.md#subsec_mg-ring)); with $M = b s d e$ and four collectives, and with sequence parallelism splitting each into two halves of the same total, the bytes per rank per layer per microbatch are

$$B\_{\text{TP}} = 4 \cdot 2\frac{t-1}{t}\\, b s d e = 8\frac{t-1}{t}\\, b s d e.$$

The arithmetic of one layer per rank is $6 b s P\_L / t$ FLOPs, six for each parameter and token over the forward and backward passes ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)), with each rank holding and computing $1/t$ of the layer's parameters. On a link of $\beta$ bytes per second in one direction and an achieved rate $\eta F$, the communication time is $B\_{\text{TP}} / \beta$, the compute time is $6 b s P\_L / (t \eta F)$, and their ratio is

$$\rho\_{\text{TP}} = \frac{8\frac{t-1}{t}\\, b s d e / \beta}{6 b s P\_L / (t\\, \eta F)} = \frac{4}{3}(t-1)\frac{d e\\, \eta F}{P\_L\\, \beta}.$$

The token count cancels: neither $b$ nor $s$ remains. The ratio grows with $t - 1$, because every added rank shrinks the per-rank arithmetic while the activation message stays $b s d e$; it falls with $P\_L$, hence roughly as $1/d$, so a wide model is easier to split than a narrow one; it rises with the chip's achieved rate and falls with the link's bandwidth. Attention's own FLOPs add to the arithmetic and lower the ratio by $1/(1 + \varepsilon\_a)$ (about 7 percent at 4,096 tokens in [Placement of the Parallel Axes](24_chapter_lm-05-hardware.md#subsec_lm_hw_layout)), and communication that overlaps with compute counts only for its exposed part, a factor $1 - f$, which the same section sets to $0$ for tensor parallelism because the next matrix product waits for the sum.

Evaluate the ratio for Qwen3-8B with $P\_L = 193$ million, $d = 4{,}096$, $e = 2$, $\eta F = 200$ TFLOP/s and the NVSwitch row's $\beta = 300$ GB/s per direction, the A100 node of [Chapter 22](24_chapter_lm-05-hardware.md#chap_lm_hardware):

$$\rho\_{\text{TP}} = \frac{4}{3} \cdot 7 \cdot \frac{4,096 \cdot 2}{1.93 \cdot 10^8} \cdot \frac{200 \cdot 10^{12}}{300 \cdot 10^9} \approx 0.26.$$

The `axis_ratio` function of [Placement of the Parallel Axes](24_chapter_lm-05-hardware.md#subsec_lm_hw_layout) returns the same number for the same $P\_{\text{eff}} = \eta F$ and $\beta$; its table used an A100 at 125 TFLOP/s and printed 0.16, which is this value with the achieved rate lowered by that factor. The same formula across the degrees and across a NIC twenty times slower (15 GB/s) gives the rows below.

| $t$ | $\rho\_{\text{TP}}$ at 300 GB/s | $\rho\_{\text{TP}}$ at 15 GB/s |
|---|---|---|
| 2 | 0.04 | 0.75 |
| 4 | 0.11 | 2.3 |
| 8 | 0.26 | 5.3 |

At $t = 8$ the layer spends about a quarter as long sending as computing on NVSwitch; across the slower link it spends five times as long sending as computing, and crossing the link multiplies every row by the same ratio of bandwidths. That is why tensor parallelism stays inside the scale-up domain (Narayanan et al., 2021): moving it across a network card turns a fraction of the step into a multiple of it, and no batch size or sequence length changes the number.

### The Latency Floor and Small Messages <a id="tp-latency" name="tp-latency"></a>

The ratio above treats an all-reduce as a pure bandwidth cost and ignores its latency $\alpha$. In the alpha-beta model of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model) a collective of $M$ bytes takes $\alpha + 2(t-1)M/(t\beta)$; the four collectives of a layer therefore take $4\alpha + B\_{\text{TP}}/\beta$, and the ratio becomes

$$\rho\_{\text{TP}} = \frac{4\alpha + 8(t-1) b s d e/(t\beta)}{6 b s P\_L/(t\eta F)} = \frac{4}{3}(t-1)\frac{d e\\, \eta F}{P\_L \beta} + \frac{2 t\eta F \alpha}{3 b s P\_L}.$$

The second term falls as $1/(bs)$: it is invisible at a large token count, dominates at a small one, and restores the dependence on $b$ and $s$ that the bandwidth term cancelled. Setting the two terms equal gives the message size at which latency and bandwidth cost the same,

$$M\_{\text{lat}} = b s d e = \frac{t\\, \alpha \beta}{2(t-1)},$$

which is independent of the model. For $t = 8$, $\alpha = 10\\,\mu\text{s}$ and $\beta = 300$ GB/s it is 1.7 MB, about the activation of a single 256-token sequence at width 4,096; for a 4,096-token microbatch the message is 32 MiB, nineteen times larger, and the latency term is 5 percent of the bandwidth term. The table below evaluates both terms at $t = 8$ on NVSwitch for four token counts.

| tokens $b s$ | message $b s d e$ | bandwidth term | latency term | total $\rho\_{\text{TP}}$ |
|---|---|---|---|---|
| 64 | 0.5 MB | 0.26 | 0.86 | 1.12 |
| 128 | 1.0 MB | 0.26 | 0.43 | 0.69 |
| 512 | 4.0 MB | 0.26 | 0.11 | 0.37 |
| 4,096 | 32 MiB | 0.26 | 0.013 | 0.27 |

The table explains why the ratio's independence of $b$ and $s$ is a claim about the bandwidth regime rather than about every batch. Below roughly a thousand tokens per GPU on this node, the layer's four collectives have a fixed latency that is a large fraction of its reduced compute, and a run at a small global batch would see exposed communication grow as the token count falls, exactly the qualitative behavior the data-parallel ratio has. The notebook's two token counts are 2,048 and 8,192 per GPU, both above the floor, so that a disagreement between them is evidence against the formula rather than against the batch size. The floor is also what makes tensor parallelism expensive in the decode tail of a mixed workload: a single-token request cannot fill the message, and a layer that costs 0.27 times its compute at 4,096 tokens costs more than its compute at 64 tokens.

The latency term is also the reason the number of collectives matters as well as their bytes. Each of the $L$ layers contributes four collectives on the critical path -- two forward and two backward, interleaved in the order the stack places them -- so the fixed part of the step is roughly $4L\alpha$: with $L = 36$ and $\alpha = 10\\,\mu\text{s}$ that is 1.4 ms per step regardless of tokens. For a 4,096-token step on the node, whose compute is around 110 ms, 1.4 ms is a rounding error; for a 64-token step whose compute is under 2 ms per rank it is comparable to the whole step. The remedy when a small-batch job must use tensor parallelism is to reduce the number of sequential collectives per layer -- sequence-parallel redistribution changes their form but not their count, and only fusing adjacent collectives moves it -- or to accept the latency and place the small-batch work on the data-parallel axis instead.

Tensor parallelism is bought for memory first: each rank holds $1/t$ of every weight, gradient and optimizer state, and with sequence parallelism also $1/t$ of the saved activations and norms. Three further gains follow from the split and are not available to data or pipeline parallelism at the same batch. The output head can be column-parallel over the vocabulary, so each rank computes $V/t$ logits instead of $V$; with `loss_parallel` the cross-entropy is computed from the sharded logits without gathering the $b s V$ tensor, and the 12.4 GB logits term of [Section 23.2](#sec_lm_fsdp) falls by $t$. The vocabulary of Qwen3-8B, 151,936, divides by 2, 4 and 8; a vocabulary not divisible by $t$ is padded and the padded logits masked. Each rank reads $1/t$ of the layer's weights from memory per token, which matters when the batch is small and the weight read is the bandwidth bound of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model). And because $\rho\_{\text{TP}}$ does not depend on tokens, tensor parallelism has no critical token count: on a fast enough link its communication is a fixed small fraction of the step at any batch, so a job can keep communication hidden with a smaller global batch than the data-parallel ratio of [Placement of the Parallel Axes](24_chapter_lm-05-hardware.md#subsec_lm_hw_layout), which falls with tokens per replica, allows. In a combined TP-DP layout the data-parallel all-reduce volume per GPU also falls with $t$, because each GPU holds $1/t$ of the parameters, so the minimum global batch for an overlapped step falls as $t$ rises.

The vocabulary-parallel head deserves the details because its collectives are not all-reduces of an activation. The head maps $X \in \mathbb{R}^{b s \times d}$ to logits $L \in \mathbb{R}^{b s \times V}$; a column-parallel head gives rank $i$ the $V/t$ columns $W\_{\text{head},i}$ and the logits $L\_i = X W\_{\text{head},i}$ of its vocabulary slice, with no collective, as for any column-parallel layer. The cross-entropy of a row needs $\log \sum\_{v=1}^{V} e^{L\_{\text{row},v}}$, a sum over the vocabulary and therefore over ranks. Two passes keep it numerically stable: every rank computes the maximum of its slice, the group takes an all-reduce max, and every rank computes the sum of exponentials of its slice shifted by that maximum; a second all-reduce sums the per-rank partial sums. The result is the exact log-sum-exp of the full vocabulary on every rank, at a cost of two scalar all-reduces per row -- $2 b s$ values rather than $b s V$ -- and no gather of the logits. The loss is the mean over rows of $\log \sum\_v e^{L\_{\text{row},v}} - L\_{\text{row},y}$: the rank that owns the target token's column subtracts its logit, and every rank obtains the same scalar loss and the same gradient with respect to its own logits slice, $\bar L\_i = (\mathrm{softmax}(L)\_{:,i} - \mathbf{1}[y \in i])/N$. The backward of the head is then the ordinary column-parallel backward: $\bar W\_{\text{head},i} = X^{\mathsf{T}} \bar L\_i$ is local, and the gradient of the input is $\sum\_i \bar L\_i W\_{\text{head},i}^{\mathsf{T}}$, which the $f$ of the head sums with one all-reduce. The vocabulary-parallel head therefore replaces a $b s V$ activation and its gathering with a $b s V/t$ local tensor, two scalar reductions and one all-reduce of the hidden state in the backward pass. When $V$ is not divisible by $t$ the slices are padded to a common length; the padded columns are masked to $-\infty$ before the maximum and set to zero after the exponential, so they contribute nothing to either sum and nothing to the gradient. This is the machinery behind `loss_parallel()`: the DTensor style keeps the logits sharded on the vocabulary dimension and places the cross-entropy inside the sharded context, and the two scalar reductions are the collectives the style inserts.

The split stops where its ratio stops fitting the link. [Placement of the Parallel Axes](24_chapter_lm-05-hardware.md#subsec_lm_hw_layout) takes a threshold of $\varepsilon = 0.15$ after overlap; on the 300 GB/s NVSwitch row the Qwen3-8B values above place $t = 2$ and $t = 4$ below the threshold and $t = 8$ above it, while on the 15 GB/s link even $t = 2$ is exposed. The split therefore stops at the largest degree whose ratio after overlap fits inside the scale-up domain. A job that needs more room for the model pays for it with FSDP over the remaining ranks, pipeline stages or data-parallel replicas, whose collectives run once per block or step rather than twice per layer; splitting tensor parallelism across nodes "because the memory is needed" is the mistake this ratio names, since sharded state could have supplied the memory without putting a per-layer all-reduce on the network. The degree is also capped by the granularity of the layer: attention splits by whole query heads ($H = 32$ for Qwen3-8B), a row-parallel matrix by whole features, and the output head by whole vocabulary entries, with padding when a count is not divisible; narrower shards lower the achieved GEMM efficiency $\eta$, which raises the ratio again. Composed layouts and the cost model that ranks them are the subject of [Section 23.7](#sec_lm_composing_parallelism).

### Numerics: Summation Order and Bitwise Agreement <a id="tp-numerics" name="tp-numerics"></a>

Tensor parallelism changes the answer in the last bits even when the math is exact. Every all-reduce sums $t$ partials, and the ring order of the additions differs from the order a single process would use and from the order at another degree; floating-point addition is not associative, so the rounded result of $\sum\_{i=0}^{t-1} z\_i$ can differ by one unit in the last place between degree 2 and degree 4, and between two runs at the same degree whose ring start rotated. In bf16 the unit is large enough that two ranks' outputs can disagree visibly, and in float64 the disagreement is at $10^{-16}$ relative, which is why the oracle's tolerance is $10^{-9}$ rather than exact equality. The gradient sums have the same property twice over: the inputs are summed by $f$'s all-reduce, and the parameter gradients are computed from the summed activations, so a one-ulp difference in the forward activation propagates into gradients that differ slightly more.

The practical consequences are three. A correctness test compares against the reference with a tolerance that scales with the degree and the dtype, not bitwise; a test that demands exact equality passes at $t = 1$ and fails at every larger degree for a correct implementation. A training run that needs bitwise reproducibility across restarts must fix the reduction order -- the ring's starting rank, the tree's shape and the rank-to-device mapping -- because PyTorch's collectives are deterministic for a given algorithm and rank order but not invariant to a change of world size or of rank assignment. And a benchmark that compares two library implementations at the same degree compares their reduction order as well as their speed; a one percent loss difference on a short run is within the noise the order introduces, while a one percent difference in a float64 oracle is a bug. The notebook prints the maximum absolute difference between degrees for the same input, shows that it grows with $t$ and with bf16, and uses `torch.autograd.gradcheck` on the $f$ and $g$ functions in float64, where the comparison is against finite differences rather than against another reduction order.

### What the Notebook Measures <a id="notebook-63" name="notebook-63"></a>

The notebook asks two questions: does a two-way tensor-parallel copy of a transformer block match one process in its output and in every gradient, and do the step times at TP degrees 2, 4 and 8 of Qwen3-8B follow the ratio?

The oracle is `d2l.TPBlock.from_reference(block, group, sequence_parallel=False)`, built from the operators above on two- and four-rank gloo groups in float64 on CPU. Against the single-process `d2l.TransformerBlock` with hidden size 64, four heads, two key-value heads and sequence length 32, outputs and every parameter gradient agree within $10^{-9}$ relative at every degree; `d2l.reduce_from_tp` gathers the shards for the comparison, and the four-rank case has more ranks than key-value heads, so it exercises the replicated-KV path and asserts the replicated gradient after its replica-group reduction. `torch.autograd.gradcheck` passes on $f$ and $g$; the counter-example cell replaces $f$'s backward by the identity, prints the residual against the off-rank sum, and asserts that it equals the hand-computed $\sum\_{j \ne i} dX\_j$; and `CommCounter` bytes equal the formula exactly at every degree.

The same block with `sequence_parallel=True` runs the reduce-scatter and all-gather form with the norms and dropout on token shards. Its outputs and gradients match the non-sequence-parallel block and the reference to the same tolerance; its `saved_bytes` per layer are itemized against the activation table, matching $(10 + 24/t) b s d$ against $34 b s d$ up to the gate activations that the GPT-3 count omits; and a cell with the same seed on every rank shows the dropout masks repeating across token shards where the rank-offset generator does not.

The T3 runs measure step time and exposed fraction at TP degrees 1, 2, 4 and 8 of Qwen3-8B on the eight-GPU node, with FSDP over the remaining ranks ($k = 8/t$ shards of the state) and a chunked loss, at two token counts per GPU so that the independence of $b$ and $s$ is tested as a claim rather than assumed. The profiler's `d2l.comm_events` sums the collective bytes per layer and matches $8(t-1)/t\\, b s d e$ within 1 percent; step time and exposed fraction are plotted against the ratio, and the DTensor run that applies `parallelize_module` with `ColwiseParallel`, `RowwiseParallel` and `SequenceParallel` styles, and `loss_parallel` for the head, is the library cross-check of the same block. The T3 BF16 tolerance is set from its first run; the float64 tolerance of the oracle is fixed at $10^{-9}$. The reduced T1 configuration runs the two- and four-way float64 gloo cases described above and skips the timing cells; where NCCL or eight GPUs are absent the T3 cells replay committed bundles and say so in their output.

<!-- Figure slot: fig_lm_par_tp_scaling: plot of step time and exposed communication fraction against tensor-parallel degree t = 1, 2, 4, 8 for Qwen3-8B, the predicted curve from the ratio against the measured points at the two token counts. -->

The claims that survive the noise are three: the from-scratch block matches the reference to the stated tolerance at every degree; the measured bytes per layer equal the formula; and the exposed fraction at the two token counts agrees within the repeat spread, as the independence of $b$ and $s$ predicts, while exposed communication grows with the degree. Everything else the notebook prints is a diagnostic: the per-degree ratios, the DTensor comparison and the sequence-parallel activation table, shown so that a mismatch can be attributed to the formula, the link or the library.

Two details of the protocol carry the claims. The float64 oracle compares outputs and gradients at every degree against the reference with relative tolerance $10^{-9}$, and the reference and the block share their initial weights through `d2l.copy_to_tp` from one seed, since drawing independent shards is the most common way a correct implementation fails a small-degree test. The exposed-fraction claim is computed from a profiler trace with `d2l.exposed_comm`, which sums the duration of collective events not overlapped by any compute event and divides by the step time; the two token counts, 2,048 and 8,192 per GPU, both sit above the latency floor so that the bandwidth ratio is the quantity being tested, and the latency table is printed from the formula rather than measured. The `sequence_parallel=True` saved-bytes check reads the autograd-saved tensors through the memory snapshot, itemizes the norms, the GEMM inputs and the attention outputs, and matches the $(10 + 24/t) b s d$ count within the gate activations; the dropout cell fixes the seed so that masks are comparable between layouts and asserts that the rank-offset generator produces different masks on different token shards. The DTensor cross-check runs `parallelize_module` on the same block and compares both outputs and gradients to the from-scratch `TPBlock` before any timing cell is read; a disagreement there means the plan, not the formula, is the thing to fix.

### Summary <a id="summary-3" name="summary-3"></a>

- Tensor parallelism splits each weight matrix across $t$ ranks: a column-parallel linear shards the output features (replicated input, sharded output, no forward collective) and a row-parallel linear shards the input features (partial outputs summed by one all-reduce). A column-parallel bias is sharded with its output features; a row-parallel bias is added once after the reduction.
- A column-parallel layer followed by a row-parallel one, $Z = \phi(X A) B$, is exact with the conjugate operators $f$ (identity forward, all-reduce backward) and $g$ (all-reduce forward, identity backward). Per transformer layer there are four all-reduces of $b s d$ elements, forward and backward for attention and for the MLP. Deleting $f$'s backward leaves rank $i$'s input gradient wrong by exactly the off-rank terms.
- Attention splits query heads; key-value heads are split when $t$ divides $H\_{kv}$ and replicated otherwise, with gradients summed over the replica group. A replicated parameter needs an all-reduce iff each rank's loss depends on it through a different part of the computation; when each rank computes the same complete gradient, an extra all-reduce multiplies it by $t$.
- Sequence parallelism replaces each all-reduce by a reduce-scatter and an all-gather over the sequence dimension, token-shards norms, residual adds and dropout, and leaves the bytes unchanged. Saved activations fall from $34 b s d$ to $(10 + 24/t) b s d$ bytes per layer, which for Qwen3-8B's width is 139 KB to 53 KB per token per layer at $t = 8$.
- PyTorch's DTensor form is `parallelize_module` with `ColwiseParallel`, `RowwiseParallel`, `SequenceParallel` and `loss_parallel`; the from-scratch `d2l.TPBlock` is the oracle.
- $\rho\_{\text{TP}} = (4/3)(t-1) d e \eta F / (P\_L \beta)$ is independent of $b$ and $s$, so no token count hides tensor parallelism. It rises with degree and GPU rate, and falls with link bandwidth and layer width; Qwen3-8B at $t = 8$ and 200 TFLOP/s gives 0.26 on a 300 GB/s NVSwitch link and 20 times that across a link twenty times slower.
- Tensor parallelism stays inside the scale-up domain. Besides memory it shrinks the logits through a vocabulary-parallel head and `loss_parallel`, cuts per-rank weight reads, and lowers the global batch needed for an overlapped step; the split stops at the largest degree allowed by the ratio, the head, feature and vocabulary granularities, and GEMM efficiency.
- The backward rules mirror the forward placements: a column-parallel layer's weight and bias gradients are local and its input gradient is summed by $f$; a row-parallel layer's input and weight gradients are local and its replicated bias needs no reduction. The residual connection keeps every block boundary replicated in both directions.
- The ratio has a latency floor: $\rho\_{\text{TP}} = \frac{4}{3}(t-1) d e \eta F/(P\_L \beta) + 2 t \eta F \alpha/(3 b s P\_L)$, with the two terms equal at message size $t \alpha \beta/(2(t-1))$, so small token counts reintroduce a dependence on $b s$ and $4L\alpha$ is the fixed cost of a step's collectives.
- The per-rank memory ledger multiplies by $1/t$ for layer and model weights, state with FSDP ($16P/(tk)$), sequence-parallel activations and vocabulary-parallel logits; the vocabulary-parallel head replaces the logit gather with two scalar log-sum-exp all-reduces and masks padded columns.
- Tensor parallelism changes the last bits: $t$-way all-reduces sum in an order that differs from the reference and from other degrees, so correctness tests carry a degree- and dtype-scaled tolerance, and bitwise reproducibility additionally requires a fixed reduction order and rank assignment.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(derive) Bytes with and without sequence parallelism and recomputation.** Derive $B\_{\text{TP}}$ per layer for the four all-reduces, and show that replacing each by a reduce-scatter and an all-gather with sequence parallelism leaves the bytes unchanged. Then add full activation recomputation (store only a layer's input and recompute the layer in the backward pass): compute the extra FLOPs and the saved activation bytes per layer for Qwen3-8B at $t = 8$, and state how the ratio changes.
1. **(derive) Minimum global batch for an overlapped step.** A job of 512 GPUs uses tensor parallelism of degree $t = 1, 2, 4, 8$ and data parallelism over the remaining $k = 512/t$ ranks for Qwen3-8B on NVSwitch. Using the data-parallel ratio of [Placement of the Parallel Axes](24_chapter_lm-05-hardware.md#subsec_lm_hw_layout), an overlap fraction of 0.9 and its threshold, derive the minimum global batch in tokens per step at which the gradient all-reduce hides inside the step, and explain why it falls as $t$ grows.
1. **(measure) Where the exposed fraction crosses 15 percent.** On the from-scratch block or the T3 bundles, sweep the TP degree and measure the exposed communication fraction. Find the degree at which it crosses 15 percent, compare with the ratio prediction on the NVSwitch and PCIe-pair rows of the node, and state which degree you would choose for Qwen3-8B on each row.
1. **(measure) Activation bytes of TP and TP-plus-SP blocks.** Measure `saved_bytes` per layer of the TP block without and with sequence parallelism at $t = 2, 4, 8$, compare each with $34 b s d$ and $(10 + 24/t) b s d$, and identify the tensors that the itemized count misses for Qwen3's gated MLP.
1. **(check) Replicated norm weight gradient.** On a TP block without sequence parallelism, add an all-reduce to the gradient of `norm1.weight` and show that the result is $t$ times the reference and that an optimizer step diverges from it. Then enable sequence parallelism, remove the all-reduce, and show that the norm weights differ across ranks after a step.
1. **(code) Replicated key-value heads.** Configure four query heads, two key-value heads and $t = 4$, so every key-value head is replicated on a replica group of two ranks. Implement the replica-group all-reduce for $W\_K$, $W\_V$ and their QK-norm weights, verify outputs and gradients against the single-process block, and compare the communication bytes with $t = 2$ where the two key-value heads split.
1. **(code) A vocabulary-parallel head and padding.** Choose a vocabulary of 151,936 and a degree $t = 24$. Derive the padded vocabulary size and the fraction wasted, implement the column-parallel output head with `loss_parallel`, and show that masking the padded logits leaves the loss and every gradient equal to the single-process head. Compare the logit bytes per rank with the unchunked head at 8,192 tokens.
1. **(open) Context parallelism on the same block.** Combine tensor parallelism with the context parallelism of [Section 23.5](#sec_lm_context_parallel) on one block: sequence parallelism shards tokens between sublayers while context parallelism shards the attention sequence. Describe how the attention scores, the ring exchange and the token all-gathers interact, and compare the memory and bytes per layer of the combined block against tensor parallelism alone at a 32k-token sequence. (The attention half is supplied by [Section 23.5](#sec_lm_context_parallel).)
1. **(derive) Gradients of a mixed placement.** For a row-parallel layer whose input is replicated instead of sharded, write the forward and backward formulas and state which collective is missing, which gradient is wrong, and by what factor when the producer is replicated. Compare with the column-parallel layer's formulas and construct a two-layer example in which the two errors cancel.
1. **(derive) The latency crossover.** Using the latency-floored ratio with $t = 8$, $\alpha = 5\\,\mu\text{s}$ and $\beta = 300$ GB/s, compute $M\_{\text{lat}}$ and the token count below which the latency term exceeds 10 percent of the bandwidth term. Repeat for $t = 4$ and explain why the crossover scales with $t/(t-1)$.
1. **(derive) Padded vocabulary and log-sum-exp bytes.** For $V = 151,936$, $t = 24$ and $b s = 2,048$, compute the padded vocabulary size, the number of wasted logit columns, the bytes of the two scalar all-reduces and the bytes of the hidden-state all-reduce in the head's backward pass. Compare their sum with the bytes of gathering the full logits.
1. **(measure) Tokens below the floor.** On the from-scratch block or the T3 bundles, measure the exposed fraction at 64, 128, 512 and 4,096 tokens on the same row and compare with the two-term ratio. State the token count at which the measured curve leaves the bandwidth-only prediction and whether it is the token count the formula predicted.
1. **(code) A loss-parallel head.** Implement the vocabulary-parallel head with two scalar all-reduces per row and the masked padded columns, compare its loss and every gradient with a single-process head for a vocabulary not divisible by $t$, and show that removing the masking changes the loss by the contribution of the padded logits.
1. **(measure) Degree difference in bf16 and float64.** Run the same `TPBlock` at degrees 1, 2, 4 and 8 with one input in float64 and once in bf16, and tabulate the maximum absolute output difference from the degree-1 result. Explain the scaling with $t$ and with precision, and state the tolerance a test at each dtype should use.

## Pipeline Parallelism <a id="sec_lm_pipeline_parallel" name="sec_lm_pipeline_parallel"></a>

[Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise) cut a
small model in two, left one half on each of two GPUs, and counted the bytes that
crossed the cut: one microbatch's activations going forward and its gradient coming
back. [Section 23.3](#sec_lm_tensor_parallel) cut in the other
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
$\alpha$ ([Section 22.5](24_chapter_lm-05-hardware.md#sec_lm_server_paths)); when $F$
is not much larger than $\alpha$, the latency and not $F$ sets the pace, and the
simulator takes a fixed-latency term $\alpha$ per message. A pipeline combined with the sharded
state of [Section 23.2](#sec_lm_fsdp) pays one more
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

For large $m$ the latency is a fixed cost independent of the microbatch count and disappears in the bubble fraction; for $m$ small or $F$ close to $\alpha$ it is a visible part of the step. The ratio $F/\alpha$ is the pipeline's own analogue of the message-size crossover in the latency floor of [Section 23.3](#sec_lm_tensor_parallel): below it, no schedule can hide the hand-off, because a stage's work is shorter than the time its neighbours need to hand it the next activation. The recurrence makes the point precisely: at every boundary the successor starts at the maximum of a compute completion and a send completion, and when the send completion is the later one the boundary adds $\alpha$ to the critical path regardless of how the schedule orders the microbatches.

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

The memory difference has a number. Using the activation count of $34 b s d$ bytes per layer without sequence parallelism from [Section 23.3](#sec_lm_tensor_parallel), a stage of nine Qwen3-8B blocks holds $9 \times 34 b s d$ bytes of saved activations per microbatch: at $b s = 256$ tokens and $d = 4{,}096$ that is $9 \times 34 \times 256 \times 4{,}096 = 321$ MB per microbatch. GPipe with $m = 8$ holds 2.57 GB of saved activations on every stage; with $m = 16$ it holds 5.13 GB. 1F1B holds four microbatches on the first stage, three on the second, two on the third and one on the last, 1.28 GB at the peak, and the sum over stages is smaller than GPipe's peak on one stage. Sequence parallelism divides the per-microbatch term by $t$ where tensor parallelism is present, and activation checkpointing divides it by the number of recomputed layers; both compose with 1F1B and with GPipe in the same way, and neither changes the schedules. The activation count is the number to watch when $m$ is chosen: `PipelineSim` returns the per-stage peak in microbatches, and the memory in bytes is that count times $a$.

### Pipelines in a Data-Parallel Job <a id="pp-data-parallel" name="pp-data-parallel"></a>

A pipeline of $p$ stages is one replica of the model, and a training job usually has more than one replica. Data parallelism is the outer axis: the world is laid out as a grid of $p$ stages by $k$ replicas, rank $(r, c)$ runs stage $r$ of replica $c$, and the pipeline group of replica $c$ is the ranks $\\{(0, c), \ldots, (p-1, c)\\}$ while the data-parallel group of stage $r$ is the ranks $\\{(r, 0), \ldots, (r, k-1)\\}$. The placement follows the mesh of [Section 23.1](#sec_lm_multinode_jobs): the pipeline axis is the one whose groups want point-to-point traffic across a slower link, and the data-parallel axis the one whose groups exchange a gradient-sized tensor once per step.

Each replica has its own $m$ microbatches of $N/k$ tokens, so the global batch is $m$ times the per-replica microbatch times $k$, and every replica runs the same schedule. In the backward pass, the gradients of a stage are reduced across the $k$ replicas before the optimizer steps, which is an all-reduce of the stage's gradient summed over its microbatches. Two orderings of that reduction are common. In the first, each replica accumulates gradients over its microbatches and performs one all-reduce of the stage's gradients at the end of the step, overlapped with the last backwards where the schedule allows; the volume is the ring all-reduce of [Ring Allreduce](19_chapter_computational-performance.md#subsec_mg-ring) of the stage's bf16 or fp32 gradients, once per step. In the second, the accumulation is sharded across the replicas with FSDP so that the reduce-scatter happens as each stage's last microbatch completes; the volume is the same and the persistent state falls by $1/k$ per rank, which is the composition with [Section 23.2](#sec_lm_fsdp) that makes a large stage fit. The second ordering must keep the FSDP all-gathers of the weights in the same collective order on every replica, since each microbatch's forward re-gathers the stage's weights, and a replica that runs a different number of microbatches shifts the sequence on its process groups.

The grid has two degrees of freedom that the cost model of [Section 23.7](#sec_lm_composing_parallelism) compares: $p$ trades bubble and stage memory for stages, $k$ trades per-rank state for once-per-step all-reduce volume, and $t$ trades per-rank weights and activations for per-layer all-reduces inside the stage. A pipeline without data parallelism has no gradient collective at all and every rank holds $1/p$ of the model; a pipeline with $k$ replicas holds the same $1/p$ of the model per rank unless FSDP is applied, and pays the data-parallel all-reduce per stage per step. The total state per rank is $16P/(p k t)$ when all three axes shard the state, and the communication per rank per step is the sum of the pipeline's point-to-point messages, the data-parallel stage gradient reduction and the tensor-parallel all-reduces inside a layer. The product that fits the state is not free: each axis has its own bubble or ratio, and choosing which axis to grow is the subject of the composed-layout section.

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
cuts a model: the ratio $\rho\_{\text{TP}}$ of [Section 23.3](#sec_lm_tensor_parallel)
is fixed by width, degree and link and does not depend on tokens, whereas the
bubble here depends on the microbatch count and disappears only as $m$ grows. A
stage boundary carries activations, not weights, so pipeline parallelism is the
cheaper axis to take across a slow link; composing the axes and placing them on a
topology is the subject of [Section 23.7](#sec_lm_composing_parallelism).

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

Memory puts a second weight on the same partition, and it is not proportional to FLOPs. Each parameter costs 16 bytes of training state in the convention of [Section 23.2](#sec_lm_fsdp), so a stage's state is 16 bytes times its parameters: an interior stage of nine Qwen3-8B blocks holds $9 \times 193 = 1.74$ billion parameters, 27.8 GB of state, while the last stage of the equal split holds the same nine blocks plus the $151{,}936 \times 4{,}096 = 622$ million head parameters, 37.7 GB, and the first holds the embedding of the same 622 million, another 37.7 GB. On a 40 GB card the equal split does not leave room for activations on either end stage. Moving blocks off the end stages balances memory as well as time: 10, 10, 9 and $7 + \text{head}$ gives the first stage 1.93 billion parameters (30.9 GB), each interior nine blocks (27.8 GB) and the last 1.97 billion (31.6 GB), all of which leave headroom. A partition that balances time but ignores the head and embedding parameters is not a usable pipeline, and `d2l.balance_stages` takes both the FLOP cost and the parameter count because the two can disagree.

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

The memory column subtracts from the time column in importance. Using the $34 b s d$ activation count per layer from [Section 23.3](#sec_lm_tensor_parallel), one microbatch on a ten-block stage holds $10 \times 34 \times 512 \times 4{,}096 = 713$ MB, so GPipe with $m = 8$ holds 5.7 GB of saved activations on the first stage and 1F1B holds four microbatches there, 2.85 GB, falling to one microbatch or less on the last stage. The state column is 30.9 GB on the first two stages and 31.6 GB on the head stage; adding 1F1B's activation peak gives about 34 GB on a 40 GB card, so the partition fits with little room for the logits, which the chunked loss keeps at a few hundred megabytes (the 10 bytes per logit entry of [Section 23.2](#sec_lm_fsdp) over a 512-token microbatch is 0.78 GB unchunked). Activation checkpointing lowers the 2.85 GB to the 160 MB peak of four in-flight microbatches of ten saved block inputs ($2 T\_{\text{mb}} d = 4$ MiB per block, 40 MB per microbatch), and the run has the room to use a larger $m$ or a larger microbatch.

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
[Section 23.3](#sec_lm_tensor_parallel) counts $2 m b s d e$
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

A point-to-point pipeline is a set of non-blocking sends and receives on the same process group, and three rules keep it deadlock-free. First, every rank posts the receive for a message before or concurrently with the peer's send: a blocking send can wait for the matching receive, and the executor posts `irecv` for the next activation before running the action that produces the message, waiting on the work only when the tensor is needed. Second, every message carries a tag that identifies the microbatch and the direction, because two microbatches of the same shape are indistinguishable to the transport; `isend` and `irecv` match by source, destination and tag, as [Section 23.1](#sec_lm_multinode_jobs) established, so a receive for microbatch $j$ cannot consume the activation of microbatch $j+1$. Third, a buffer is owned by the action that fills it until its send has completed: the executor keeps a `Work` handle per send and waits on it before reusing the buffer for the next microbatch, or allocates a separate buffer for each microbatch in flight. Reusing a buffer while the previous send is still reading it is the data race the completion wait prevents, and its symptom is a loss that drifts between runs rather than an error.

`dist.batch_isend_irecv` packages a list of `P2POp` objects into one call, which lets the runtime order opposite-direction pairs without the user having to reason about whether a send and a receive on the same pair of ranks deadlock when issued separately on one stream. The pattern for a stage that sends its activation forward and receives the next one from the previous stage is a list holding one `P2POp(dist.isend, act, tag=...)` and one `P2POp(dist.irecv, buf, tag=...)`; the returned works are waited on in the order the schedule needs. NCCL implements the point-to-point operations as copies on the same communicator, and the executor's numbers in the notebook come from a four-rank gloo run and from the T3 NCCL run; the two share the same action list and differ only in the transport.

The executor's volume follows from the action list. An interior stage sends $m$ forward messages of $b s d e$ bytes to the next stage and $m$ backward messages of the same size to the previous stage, $2 m b s d e$ bytes per step in each direction of its send; the first and last stages have one neighbour and exchange half of that. The latency of the messages adds to the critical path on the fill and the drain, about $2(p - 1)\alpha$ for equal stages, and the exposed time of a stage whose bytes match the formula but whose step time exceeds it by about that amount is latency-bound rather than bandwidth-bound -- the same diagnosis as the latency floor of [Section 23.3](#sec_lm_tensor_parallel). The sends can overlap with the stage's compute because they are posted before the next action; the profiler trace shows whether they do, because an overlapped send's event lies beside a compute event in the same interval and an exposed one lies in a gap.

The action plan and the live run are compared by the runner's slot record, not by the loss alone. A wrong tag or a buffer reuse shows first as a slot record in which a stage ran a different microbatch than the plan, and only later as a wrong loss; a missing wait on a send shows as a corrupted activation and a loss that changes between two runs with the same seed. The notebook records, for each slot, the microbatch index and the action kind from both the simulator and the runner, asserts equality before comparing any gradient, and asserts that the loss of two runs of the same configuration is bitwise equal under the same seed. Those two checks separate the schedule bugs from the numerical noise that the all-reduce order of [Section 23.3](#sec_lm_tensor_parallel) introduces.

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
[Section 23.3](#sec_lm_tensor_parallel) cut its matrices;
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
layer gives in [Section 23.6](#sec_lm_expert_parallel): each rank sums its shard's supervised tokens, and dividing
by the shard's count rather than the sequence's makes the replicated
parameters' gradient $c$ times too large. Dropout masks must also match what a
single-GPU run would draw: the same seed, advanced by global token position
rather than reseeded from the rank or the local index, or the two runs compare
different functions. The attention layer needs the block's allowed-key mask in
global positions; a query at global index $t$ attends keys with index at most
$t$, and on a zigzag shard the local triangle is not the global mask, so the
mask is built from each token's global index.

The largest of the replicated reductions deserves a number, because it is not small. Every parameter of the model is replicated over the $c$ context ranks, and each rank's local queries give a partial gradient of every weight through the projections that produced them: rank $r$'s partial is the contribution of its $n/c$ query tokens to the loss, and the sum over the $c$ ranks of the partials is the gradient of the full sequence. The all-reduce over the context group moves $2(c-1)/c$ times the size of the bf16 gradient per rank, $2(c-1)/c \cdot 2P$ bytes: for Qwen3-8B at $c = 8$ that is $2 \times 7/8 \times 16.4 = 28.7$ GB per rank per step, larger than the 26.5 GB of the ring's forward and backward key-value traffic together. The reduction is what makes context parallelism cheap to add and expensive to forget: it is a once-per-step term independent of $n$, while the attention traffic grows with $n$; at 64k they are comparable, and at 16k the parameter reduction is the larger of the two. Combining context parallelism with FSDP over the same or an adjacent axis shares the reduction with the data-parallel one -- the mesh all-reduce over the combined group shards the gradient rather than replicating it -- which is the composition the cost model of [Section 23.7](#sec_lm_composing_parallelism) ranks.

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

Context parallelism composes with the tensor parallelism of [Section 23.3](#sec_lm_tensor_parallel). Tensor parallelism splits the heads and
the features inside each layer; context parallelism splits the sequence outside
them, and the two can sit on the two axes of one mesh, for instance tensor
parallelism of degree 2 and context parallelism of degree 4 on eight GPUs. Under
Ulysses the head count remaining after the tensor split must still be divisible
by the context degree; under the ring the two axes do not constrain each other.
The replicated parameters' reduction over the context group is the one new term
in the memory and byte ledger, and `d2l.cp_costs` returns it with the
communication, memory and FLOPs entries each section of this chapter uses. How
the axes are ranked and placed on a topology is the subject of [Section 23.7](#sec_lm_composing_parallelism).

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

Ulysses's divisibility condition is worth stating for the grouped-query models of the chapter. The first all-to-all rewrites the head axis as a sequence-by-head layout: with $c$ ranks and $H$ query heads, each rank ends with $H/c$ heads over the full sequence. That requires $c$ to divide $H$ (Qwen3-8B's $H = 32$ allows $c$ up to 32) and, for the un-replicated key-value path, $c$ to divide $H_{kv} = 8$ as well. At $c = 16$ the query heads divide ($32/16 = 2$ per rank) but the key-value heads do not ($8/16$), so the key-value heads are replicated over the replica groups of the ranks that share them, exactly as in the tensor-parallel attention of [Section 23.3](#sec_lm_tensor_parallel), and the all-to-all for keys and values has to account for the copies; the simplest implementation pads or replicates at the cost of extra bytes, and the library's constraint is why the notebook checks the head counts before choosing Ulysses at high degree. The ring has no such condition: its blocks are sequence blocks, and any $c$ that divides the sequence length (or that pads the sequence) works.

Placement follows the same difference. The ring's traffic is between neighbours in a cycle: rank $r$ talks only to $r-1$ and $r+1$, so the ring can be laid along a chain of nodes with one or two links between adjacent nodes, and its bandwidth demand per rank is one block per step at the link's own rate. Ulysses's all-to-all has every rank exchanging with every other rank at the same time, a bisection-heavy pattern that wants the full NVLink switch and degrades sharply across nodes; and the head-sharded layout after the first all-to-all means every rank performs attention over the full sequence, so the per-rank compute does not fall with $c$ in the same way as the ring's -- Ulysses divides heads, not queries, and each rank's local attention is over $n$ queries and $n$ keys with $H/c$ heads, the same total work divided by $c$ through the heads. The hybrid that production long-context stacks use puts Ulysses inside the node, where the all-to-all is on the switch, and the ring across nodes, where the traffic is neighbour-to-neighbour; the cost model of [Section 23.7](#sec_lm_composing_parallelism) has both entries, and the notebook's all-gather and all-to-all fallbacks are the two ends of the same layout choice.

### Choosing the Degree, the Split and the Padding <a id="cp-degree" name="cp-degree"></a>

The degree $c$ is chosen by four constraints that can be checked before a run. The memory constraint is $2(n/c)d\_{kv}e$ per layer per rank against the card's allowance. The compute constraint is $n/c$ large enough for the ring's overlap threshold $\kappa \eta F e d\_{kv}/(2\beta d\_q)$ on the chosen link row; below it the ring's messages are exposed and the all-gather or Ulysses is the better variant. The sequence constraint is that $n/c$ be a multiple of the kernel's tile size -- and for zigzag, that the two chunks of $n/(2c)$ tokens each be -- with padding to the next multiple if it is not. And the divisibility constraint is Ulysses's $c \mid H$ and $c \mid H\_{kv}$ (or the replicated key-value path) against the ring's no constraint. The parameter-gradient reduction grows as $(c-1)/c$, approaching one, so the first ranks halve the reduction volume and the last ones add little; the attention work and the key-value memory fall as $1/c$ throughout, which is why the memory constraint pushes $c$ up while the gradient reduction pushes it toward the smallest value that fits.

Padding is where the sequence constraint is paid. A sequence length not divisible by $c$ is padded to $c \lceil n/c \rceil$ for the contiguous split and to $2c \lceil n/(2c) \rceil$ for zigzag; the padded tokens attend nothing and are masked out of the loss. For a single long sequence the padding is at most $2c - 1$ tokens; for a packed batch of variable-length documents the padding can be the larger cost, and the packed document masks travel with the shards as the previous subsection described. A data loader that yields variable lengths and pads each sequence to the context-parallel multiple wastes at most $2c - 1$ tokens per sequence on the position axis, which is negligible at 64k and visible at a few hundred tokens; a loader that packs several documents into one $n$-token row avoids it and pays the document-mask imbalance.

The mesh placement composes the axis with the others. Within a node, the $c$ context ranks form a group whose ring or all-to-all runs on the NVLink switch; across nodes, the group runs the same code on the network. Because the ring's traffic is neighbour-to-neighbour and the all-to-all's is bisection-heavy, a hybrid splits the two: Ulysses over the intra-node axis of degree $c\_1$ and the ring over the inter-node axis of degree $c\_2$, so the head count is divided by $c\_1$ only and the sequence by $c\_1 c\_2$ through the two layouts. The cost model of [Section 23.7](#sec_lm_composing_parallelism) multiplies the two axes' bytes and adds the parameter-gradient reduction over the combined group; the notebook's composed-layout table carries the entry.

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
   transformer block of [Section 23.3](#sec_lm_tensor_parallel):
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
[Section 22.6](24_chapter_lm-05-hardware.md#sec_lm_networks).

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
[Section 23.3](#sec_lm_tensor_parallel) isolated the missing
adjoint all-reduce. In a larger mesh the expert shards are themselves sharded by
tensor parallelism, so the expert gradient reduces over the expert group and the
tensor-parallel group in the order their replicas imply; the rule from [Section 23.3](#sec_lm_tensor_parallel) still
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
parallelism wants a switch with full bisection budget ([Section 22.6](24_chapter_lm-05-hardware.md#sec_lm_networks)).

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

Tensor parallelism can split each expert's three matrices across the $t$ ranks of a tensor group: $W\_g$ and $W\_1$ are column-parallel over $f$, $W\_2$ is row-parallel, and the token's copy arrives replicated so that every rank in the group multiplies its slice. The dispatch all-to-all then addresses a group of $t$ ranks rather than one rank: a token whose expert lives on a remote group must have its hidden vector reach every rank of that group, either by the dispatch sending it to each of the $t$ ranks, $t$ copies of $d e\_b$ bytes per destination group, or by sending one copy to the group's first rank and all-gathering it inside the group's NVLink domain, which moves the same data over a faster link. The expert's output is the row-parallel $W\_2$'s partial sum, all-reduced inside the tensor group before the combine returns one vector per token, so the combine's bytes over the expert axis are unchanged while the dispatch's bytes multiply by $t$ whenever the group's ranks are counted as separate destinations. The tensor group also pays its own activation all-reduces inside each expert: the same column-row pair of [Section 23.3](#sec_lm_tensor_parallel), now with the expert width $f$ in place of the dense feed-forward width and one pair per token copy. Because the dispatch's bytes already dominate on a slow link, production mixtures usually set the expert tensor-parallel degree to one and put tensor parallelism on attention and the dense parts, or shard the experts with FSDP over replicas rather than splitting them by tensor parallelism; the choice is one row of the composed-layout table of [Section 23.7](#sec_lm_composing_parallelism).

The composed axis also changes the reduction groups of the gradients. An expert's matrix split by tensor parallelism has a gradient that is a partial sum over the tensor group and must be all-reduced over that group; the same expert replicated over $k$ data-parallel replicas reduces over the replica group; the rank's local expert shard is therefore the intersection of the $e$ expert ranks, the $t$ tensor ranks and the $k$ replicas, and the groups form the three axes of the mesh whose submeshes `init_device_mesh` names, as in [Section 23.1](#sec_lm_multinode_jobs). The unreplicated attention and router reduce over the expert group and over any axis they are replicated along, which is the rule of [Section 23.3](#sec_lm_tensor_parallel) applied once per parameter: a parameter reduces exactly over the axes along which it is replicated, and each axis has its own collective sequence to match.

Expert parallelism appears in serving with the same geometry and a different balance. There is no backward pass, so only the dispatch and combine run, halving the bytes; but a decode step's token count per rank is tens rather than thousands, and the latency term $2\alpha\eta F/(9nkdf)$ is evaluated at that small $n$. A decode layer is therefore latency-bound on the mixture's all-to-all, which is why [Tensor and Expert Parallelism for Serving](24_chapter_lm-13-serving-07-tensor-and-expert-parallelism-for-serving.md#sec_lm_distributed_serving) places experts inside the NVLink domain, replicates the hot experts and uses a GPU-initiated low-latency dispatch on Hopper-class hardware, while the training plans here accept the larger batch that makes the ratio bandwidth-bound. The busiest-rank rule and the two all-to-alls are the same in both regimes; only the balance of bytes, latency and weights differs.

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

The second term falls as $1/n$; the first is the bandwidth ratio of the dispatch subsection, independent of $n$. At $\eta F = 200$ TFLOP/s, $\alpha = 10\,\mu\text{s}$, $k = 8$, $d = 2{,}048$ and $f = 768$, the latency term is $35.3/n$: it adds 0.55 to the ratio at 64 tokens per rank, 0.14 at 256, and 0.009 at 4,096, against a bandwidth term of 0.34 on a 300 GB/s NVSwitch link. The table evaluates the two terms.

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

The memory of a layer's activations is the other half of the ledger. With $n = 4{,}096$ tokens per rank and width $d = 2{,}048$, the saved activations per layer at the 34 bytes per element convention of [Section 23.3](#sec_lm_tensor_parallel) are $34 \times 4{,}096 \times 2{,}048 = 285$ MB per layer, 13.7 GB over 48 layers without checkpointing and 0.8 GB with checkpointing's stored inputs ($2 d$ bytes per token per layer: $2 \times 4{,}096 \times 2{,}048 \times 48 = 0.8$ GB). A 40 GB card cannot hold the 58 GB of expert state and the 13.7 GB of activations together; FSDP of degree 2 over a data-parallel axis cuts the state to 29 GB and checkpointing the activations to 0.8 GB, which is the composition the next subsection lays out.

### Expert Parallelism on the Composed Mesh <a id="ep-mesh" name="ep-mesh"></a>

Expert parallelism is one axis of a grid like the pipeline and tensor axes of the previous sections. A training job with expert degree $e$, data-parallel or FSDP replicas $k$ and tensor-parallel degree $t$ has $e k t$ ranks; each rank holds 1/$e$ of the experts, 1/$t$ of each expert's matrices if tensor parallelism splits them, and 1/$k$ of the state of whatever it holds if FSDP shards over the replicas. The state per rank for the expert side is $16 P\_{	ext{expert}} / (e k t)$, and the attention's replicated state is sharded by $t$ and $k$ only: $16 P\_{	ext{attn}} / (t k)$ per rank. For Qwen3-30B-A3B's 29 billion expert parameters, $e = 8$, $t = 1$ and $k = 2$ gives $16 	imes 29 	imes 10^9 / 16 = 29$ GB of expert state per rank, matching the 488 GB total over the 16 ranks (8 expert ranks times 2 replicas); $e = 8$, $k = 2$ and $t = 2$ halves it again to 14.5 GB at the cost of the tensor-parallel all-reduces inside the experts and the attention. The k replicas of an expert shard exchange its gradient with a ring all-reduce over the replica group, one per step; the e ranks of the expert group exchange the dispatch and combine all-to-alls per layer; the t ranks of a tensor group exchange the per-layer all-reduces of [Section 23.3](#sec_lm_tensor_parallel) inside the matmuls they split. The three communication terms have different frequencies -- per step, per layer, per layer twice -- and their sum, not any one of them, is what the cost model of [Section 23.7](#sec_lm_composing_parallelism) minimizes.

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

which is the formula [Section 23.2](#sec_lm_fsdp) used with $P$ replaced by the model's axis-relevant parts; a dense model is the special case $P\_{\text{expert}} = 0$, $P\_{\text{attn}} = P$. The second example is the batch. With a global batch of $B$ tokens, $k$ data-parallel replicas, $m$ pipeline microbatches and $a$ gradient-accumulation steps, the tokens per microbatch are $B / (k m a)$; the pipeline's bubble and the FSDP gather threshold are both functions of that number, so spending a factor on $k$ or $m$ reduces the tokens each hidden-gather and each layer sees. The product of all axes is fixed by the hardware, and each term of the cost model is a function of one of the factors and of the products of the others.

The third coupling is the link. An axis's traffic uses the same NVLink switch as the other axes' traffic when both are placed inside the node, and the bandwidth $\beta$ in each ratio is the bandwidth left after the others have taken their share rather than the raw link rate. The practical form is that the cost model's $\beta$ for tensor and expert parallelism is calibrated on a run where the other axes are active, not on an empty node: a node running TP=4, EP=2 and FSDP at once has three streams of traffic on one switch, and the sum of their exposed times can exceed the maximum the rearranged formula suggests because each term's $\beta$ was assumed alone. The notebook's residual table is where the sum is checked; the model's first-order ranking survives the sharing because the axes with the largest volumes are placed on the fastest links first.

### The Mesh and the Five Axes <a id="par-mesh" name="par-mesh"></a>

Write a configuration as a mesh with named axes: the tensor-parallel degree $t$,
pipeline stages $p$, context-parallel degree $c$, expert-parallel degree $e$ and
data-parallel degree $k$, with world size $N = k t p c e$. `d2l.ParallelConfig`
holds the five degrees and the model's shape, and `d2l.make_mesh` lays the world
out as a row-major array with those name dimensions. Everything in the rest of
the section reads its parameters from this object: the sharded state and the
gather threshold of [Section 23.2](#sec_lm_fsdp) depend on
$k$, the ratio $\rho\_{\text{TP}}$ of [Section 23.3](#sec_lm_tensor_parallel)
on $t$, the bubble of [Section 23.4](#sec_lm_pipeline_parallel) on $p$,
the ring threshold of [Section 23.5](#sec_lm_context_parallel) on $c$, and
the dispatch volume of [Section 23.6](#sec_lm_expert_parallel) on $e$.

The mesh is also a statement about links. An axis's traffic runs over the links
its groups span: the tensor-parallel all-reduces stay inside the NVLink domain
of [Section 22.6](24_chapter_lm-05-hardware.md#sec_lm_networks),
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

The tensor group's four ranks are the even ranks of the first node; the pipeline pairs are adjacent ranks; the data-parallel pair is two ranks eight apart, on different nodes. Every group is the set of ranks that share the other coordinates and vary the axis, which is the same membership rule as the device mesh of [Section 23.1](#sec_lm_multinode_jobs); the row-major order is what makes the innermost axis's groups contiguous and the outer axes' groups strided, so putting an axis innermost is also what puts its group inside the node's rank block. A layout's node placement is therefore read off the strides with the exact test of [Section 23.1](#sec_lm_multinode_jobs): the group along axis $a$ has span $(d\_a - 1) s\_a$, and it fits in one node only if the block of `gpus_per_node` ranks that contains its first member also contains its last; the span test is necessary and the block check is the one that decides. In the table the tensor group's span is 6 and the node block is 0 to 7, so it fits; the data group's span is 8 and crosses the block boundary at 7 and 8, so it does not.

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
sharded state and gather transients of [Section 23.2](#sec_lm_fsdp), the shards and logits of [Section 23.3](#sec_lm_tensor_parallel), the
stage activations of [Section 23.4](#sec_lm_pipeline_parallel), the KV block of [Section 23.5](#sec_lm_context_parallel) and the experts and dispatch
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
device's share until the data-parallel gather threshold of [Section 23.2](#sec_lm_fsdp) no longer hides
the communication. The cost model reports both regimes rather than assuming
that more GPUs always help.

The constraints are worth listing as conditions before the enumeration.

| constraint | condition | source |
|---|---|---|
| memory per GPU | state shards plus stage activations, KV block and dispatch buffers fit the card | [Section 23.2](#sec_lm_fsdp) to [Section 23.6](#sec_lm_expert_parallel) |
| pipeline depth | $p$ divides the layer count, or flexible grouping balances the stages | [Section 23.4](#sec_lm_pipeline_parallel) |
| tensor degree | $t$ divides the query heads and the feed-forward width, and the key-value heads or their replicas | [Section 23.3](#sec_lm_tensor_parallel) |
| Ulysses degree | $c$ divides the query heads left after the tensor split | [Section 23.5](#sec_lm_context_parallel) |
| expert degree | $e$ divides the expert count | [Section 23.6](#sec_lm_expert_parallel) |
| context degree | $c$ divides the sequence length and leaves $n/c$ above the ring threshold | [Section 23.5](#sec_lm_context_parallel) |
| microbatches | at least one per pipeline, and $m \ge p - 1$ for a small bubble | [Section 23.4](#sec_lm_pipeline_parallel) |

The arithmetic of one feasible layout shows the terms. Data parallel 2, tensor
parallel 4 and pipeline parallel 2 on sixteen GPUs divides the 128 GB of
training state of Qwen3-8B by $k t p = 16$ to 8 GB per GPU for the sharded state alone;
the stage activations, the gathered weights during a forward and the logits
are added on top, and the card fits with room. A layout that puts the same
four tensor ranks across the two nodes moves the all-reduces of [Section 23.3](#sec_lm_tensor_parallel) onto the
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

The last row is the data-parallel-only layout at sixteen GPUs: all state is sharded, no activation or KV is, and the FSDP gather threshold of [Section 23.2](#sec_lm_fsdp) is the constraint that decides whether the tokens per GPU hide it. The table's (1, 8, 2, 1) row passes every feasibility check and is still the slow control: its tensor group spans the node boundary at stride 2, so its per-layer all-reduces run on the 15 GB/s card at $\rho\_{\text{TP}} = 5.3$, and the time model rejects it where the feasibility checks cannot. The distinction is the section's first lesson: feasibility is a set of necessary conditions, the ranking is a separate computation on the survivors, and a layout that fits can still be the slowest of the list.

### Placement and the MFU Waterfall <a id="par-mfu" name="par-mfu"></a>

The step-time model is the five axes' formulas composed through one identity.
Let $\Phi$ be the nominal FLOPs of one step (six per parameter per token of the
global batch), $\rho\_r$ the factor by which recomputation inflates them
($\rho\_r = 4/3$ under full activation recomputation: one extra forward for
each forward-backward pair), $\eta$ the mean GEMM efficiency measured for the
shapes in use, $b$ the pipeline bubble fraction from the simulator of [Section 23.4](#sec_lm_pipeline_parallel), $N$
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
`lm-mfu-table`, which [Section 22.8](24_chapter_lm-05-hardware.md#sec_lm_energy_cost) consumes, and never compares two runs across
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

where the data-parallel term $\rho\_{\text{DP}}$ is the exposed part of the FSDP gathers and the gradient reduce-scatter (the fraction of the gather threshold left below $T\_f^\ast$, and the part of the all-reduce not overlapped), $\rho\_{\text{TP}}$ is the ratio of [Section 23.3](#sec_lm_tensor_parallel) reduced by the overlap the schedule achieves, $\rho\_{\text{CP}}$ is the ring's exposed hop time per layer, $\rho\_{\text{EP}}$ is the dispatch ratio of the expert layer, and the pipeline's bubble is already in the $(1 - b)$ factor rather than in $T\_{\text{exp}}$, with the per-message pipeline latency entering as $T\_{\text{PP,lat}}$. The decomposition is a checklist rather than an exact identity: two axes' exposed intervals can coincide or overlap, the same link's bandwidth is shared as the coupling subsection noted, and a collective can be exposed for one rank and hidden for another. The notebook measures each axis's term separately by running the layout with that axis's degree reduced to one and differencing the step times, then sums the measured terms and compares the sum with the measured total; the exercise asks for the residual of that comparison.

Two limits of the layout choice follow from the decomposition. Strong scaling, with the global batch fixed, grows $N$ by growing $k$, $t$ or $c$: growing $k$ lowers the tokens per GPU until the FSDP gather threshold is crossed and $\rho\_{\text{DP}}$ turns on; growing $t$ raises $\rho\_{\text{TP}}$ linearly in $t - 1$ until the tensor group spills across the node; growing $c$ shrinks $n/c$ until the ring's latency floor turns on and adds the parameter-gradient reduction of [Section 23.5](#sec_lm_context_parallel). Each axis has a knee, and the best layout at a fixed batch moves to a different axis once the first knee is reached. Weak scaling, with the tokens per GPU fixed, keeps every ratio constant and grows the batch with $N$, but the batch is then bounded by the critical batch of [Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size); beyond it additional GPUs add no useful samples, and the MFU waterfall's compute term is no longer the right denominator for the training progress. The model reports both regimes because a cluster's job can be at either knee, and the ranking of layouts differs between them.

### A 16-GPU Ranking by Hand <a id="par-worked" name="par-worked"></a>

Four layouts of Qwen3-8B on sixteen GPUs in two nodes of eight make the ranking exercise concrete. Fix the global batch at 2,097,152 tokens with $m = 8$ pipeline microbatches and $a = 2$ accumulation steps, taken-link achieved rate $\eta F = 200$ TFLOP/s, and the NVSwitch and 15 GB/s rows of [Section 23.3](#sec_lm_tensor_parallel) for the tensor all-reduces. The compute term is the same for every layout at fixed $N$ and batch, so the ranking is by the overhead factor: the recomputation factor $4/3$, the pipeline factor $1/(1 - b)$ with $b = (p - 1)/(m + p - 1)$, and one plus the exposed ratios.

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

Two shifts cut across the table. When the global batch is small -- a fine-tuning run or a late stage of decay -- the pipeline's microbatch count is limited and its bubble is large, the ring's local block is short and its hops are exposed, and the tensor latency floor of [Section 23.3](#sec_lm_tensor_parallel) is high; the small-batch job prefers the axes that scale with the batch (data parallelism's gradient reduction is once per step and overlapped) and avoids the per-layer axes whose latency does not shrink with tokens. When the cluster's interconnect is slow relative to the node's NVLink -- the usual case across nodes -- the ranking pushes every per-layer axis inside the node, accepts the bubble of the pipeline across nodes, and uses the hierarchical data-parallel reduction across the node boundary. The model's ranking at the two link rows already encodes this; the table says which row is likely to bind when the measured layout differs from the predicted one.

A worked shift makes the point. The recommended layout for Qwen3-8B on sixteen GPUs in the previous worked example had $t = 2$, $k = 4$, $p = 2$ and no context parallelism, with the tensor group inside the node. Raise the sequence from 4,096 to 65,536 tokens at the same batch and the key-value cache and the per-layer activations of the short-sequence layout grow sixteen-fold, past what the card holds; the context axis becomes the one to grow. Because the tensor group fits inside a node only while $t p c \le 8$ for a block of eight ranks, the same sixteen GPUs must take the factor for $c$ from the data-parallel degree: $(k, t, p, c) = (2, 2, 2, 2)$ keeps $t p c = 8$ with every tensor group inside a node, halves the key-value block per rank and leaves $n/c = 32{,}768$ tokens in the ring's local block, well above the threshold; its state rises from 8.2 to 16.4 GB per rank and the parameter-gradient reduction over the context group of two replaces the data-parallel reduction of four, at a similar order of bytes. Pushing further to $c = 4$ inside the node requires $t = 1$ or $p = 1$: $(2, 1, 2, 4)$ has no tensor all-reduce at all, state 32.8 GB per rank and a context-gradient reduction over four, so it fits only with activation checkpointing. The same sixteen GPUs therefore move from $(4, 2, 2, 1)$ to $(2, 2, 2, 2)$ and possibly to $(2, 1, 2, 4)$ as the sequence grows, and the crossover is where the context ring's exposed hops and gradient reduction drop below the data-parallel all-reduce and gather the short-sequence layout pays -- a calculation the cost model makes before the long run starts.

### Calibrating the Terms and Reading the Ranking's Ties <a id="par-calibration" name="par-calibration"></a>

The cost model's inputs are measured, not assumed, and each has a protocol. The GEMM efficiency $\eta$ is a table per shape from compute-only microbenchmarks of the model's matrix sizes, not a single number from a square matrix; the link rates $\beta$ and latencies $\alpha$ come from the alpha-beta fits of [Chapter 22](24_chapter_lm-05-hardware.md#chap_lm_hardware) per message size; the overlap fraction is measured by running one collective inside a compute loop and comparing with the sequential sum, as in the sweep of [Section 23.2](#sec_lm_fsdp); the pipeline costs $F\_r$, $B\_{i,r}$ and $W\_r$ are calibrated per stage on one node as [Section 23.4](#sec_lm_pipeline_parallel) describes; and the transparent bubble $b$ is read from the simulator on those costs. Each input carries a measured spread over repeats, and the spread is kept with the value in the calibration artifact. The model's step-time prediction is not a single number but an interval obtained by propagating the spreads: $\eta$, $\beta$ and the overlap fraction vary by their measured standard errors, and the terms they enter are perturbed together in a Monte Carlo of the formula. The predicted ranking reports the interval of each layout's step time and marks two layouts whose intervals overlap as a tie. That marking is the honest form of the ranking: the hand table's D and B differ by 0.03 in relative time, about two percent, which is smaller than the calibration's spread on the data-parallel overlap term and is reported as a tie to be broken by the measured run rather than by the model.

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
shape (`lm-matmul-eff`), the overlap parameter from the sweep of [Section 23.2](#sec_lm_fsdp) and the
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
[Section 22.6](24_chapter_lm-05-hardware.md#sec_lm_networks)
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
   term by term from the formulas of [Section 23.2](#sec_lm_fsdp), [Section 23.3](#sec_lm_tensor_parallel) and [Section 23.4](#sec_lm_pipeline_parallel).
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
1. **(derive) Strides and node blocks.** For a mesh of shape $(k, t, p, c, e) = (2, 2, 2, 2, 1)$ on two nodes of eight GPUs in the book's order, compute every axis's stride and group span, and decide which groups cross the node boundary. Repeat with the tensor and context axes swapped and say which placement the rearrangement inequality prefers for the volumes of [Section 23.3](#sec_lm_tensor_parallel) and [Section 23.5](#sec_lm_context_parallel) at 64k tokens.
1. **(derive) The hierarchical all-reduce.** Derive $B\_{\text{hier}} = 2(g-1)M/g + 2(n-1)M/(ng)$ for $n = 2$ nodes of $g = 8$ GPUs, and compute the per-rank inter-node share for the flat ring ordered node by node and for a flat ring that interleaves the nodes. Which ordering is better on a rail-optimized cluster and why?
1. **(derive) Batch arithmetic.** A recipe gives device batch 16 sequences of 4,096 tokens, $k = 4$, $m = 8$, $a = 2$. Compute the global batch in tokens, the microbatch tokens per replica and the tokens per GPU, and compare with the section's reference batch. Which degree would you change to restore the reference batch without changing the GPU count?
1. **(measure) The waterfall's sum.** Run one layout at two degrees of $t$ and at two degrees of $c$, difference the step times to estimate each axis's exposed ratio, sum the measured ratios, and compare with the measured total exposure. Attribute the residual to overlapping intervals or shared link bandwidth.
1. **(check) A rejected layout.** Pick one of the 35 factorizations rejected by the memory check on the 40 GB card and compute its per-term memory from the five sections. Then show which single-block change -- checkpointing, FSDP degree or context degree -- brings it under the limit.
1. **(open) The knee under strong scaling.** At the fixed global batch of two million tokens, predict by the cost model the GPU count at which the best layout's MFU begins to fall, run the two configurations on either side of the predicted knee, and report whether the knee moves by more than one configuration when the link row changes from NVLink to the PCIe pair.

## Profiling and Performance Debugging of Distributed Runs <a id="sec_lm_distributed_profiling" name="sec_lm_distributed_profiling"></a>

[Section 23.7](#sec_lm_composing_parallelism) left a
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
disagree by milliseconds at least; the synchronization events of [Section 23.1](#sec_lm_multinode_jobs) give the offsets, and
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

The profiler's schedule is how a trace of a few steps is collected without profiling the whole run. `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=torch.profiler.schedule(wait=5, warmup=2, active=3, repeat=1), on_trace_ready=...)` waits five steps, warms two and records three; the wait avoids the first step's lazy initialization, the warmup lets the CUPTI buffers and the NCCL algorithms settle, and the active window is the only part exported. Each rank exports its own Chrome trace with `export_chrome_trace(path)`; a rank that exports a trace of a different window makes the multi-rank Gantt chart misleading, so the schedule parameters are identical on every rank and the step counter is the rank's own step index, checked against the rank logs of [Section 23.1](#sec_lm_multinode_jobs). `torch.profiler` takes the collective metadata from the distributed backend when `ProfilerActivity.CUDA` is on and `record_shapes=True` is set; the process-group name, the collective's in and out element counts and its group size come from the backend's record function and are what lets the breakdown attribute a collective band to an axis. For a whole-process profile with CPU stacks and OS scheduling, Nsight Systems (`nsys profile --trace=cuda,nvtx,osrt`) is the tool; it is named in the notebook and not run because it may be absent from the build hosts.

The size arithmetic decides how many ranks and steps to keep. A twelve-layer model on eight ranks issues on the order of 3,000 kernels and a few hundred host calls per step per rank, each trace event a few hundred bytes of JSON with shapes attached; eight ranks times five steps is a few tens of megabytes, and a 36-layer model's twenty thousand kernels per step times eight times five becomes hundreds of megabytes, while `profile_memory=True` roughly doubles it with an event per allocation and free. The committed `lm-par-traces` bundle is the downsampled three steps of the schedule's active window; a cell that needs the kernel mix takes a single rank, and a cell that needs the straggler takes all eight ranks for one step. The gzip is what makes the bundle shippable rather than the export.

The event anatomy links the host and device rows. A kernel event has a name (the mangled C++ kernel symbol), grid and block dimensions in its `args`, a `stream` id and a correlation id that matches it to the `cudaLaunchKernel` event on the host thread; a collective event on the NCCL stream carries the group and collective name, the element counts and the peer rank; an NVTX range (the `nvtx` category) wraps a named region the code annotated and is the cheapest way to put a phase boundary -- "forward block 3", "gradient clip", "optimizer step" -- on the timeline. Reading a trace by eye means following the correlation from a long host launch to the kernel that started microseconds or milliseconds later: the gap between the launch call and the kernel's start is the device's queue depth; a deep queue is healthy, and a launch whose kernel starts immediately after the call is a queue that has drained -- the signature of host-bound execution that the idle classes formalize.

The clock question is subtler inside one machine than across machines. The device clock of each GPU and the host clock of its process run on different oscillators and are related by CUPTI's timestamp calibration; a trace exported by one rank has its device events on the GPU's clock and its host events on the host's, and Perfetto aligns them by a calibration constant that can drift over a long profile. Across machines the synchronization events of [Section 23.1](#sec_lm_multinode_jobs) give the host offsets, and the notebook applies those offsets to the host rows before comparing ranks; the GPU rows inherit the host alignment of their rank. The practical consequence is that a sub-millisecond comparison between two nodes' kernel starts is not more accurate than a few hundred microseconds even after alignment, which is why the multi-rank claims of the section are about categories and critical-path ranks, not about the exact start time of a kernel across nodes.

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
| mismatched collective order | a collective waits forever at a sequence number another rank never reaches | rank that skipped or reordered a collective ([Section 23.1](#sec_lm_multinode_jobs)) |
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

Message-size cliffs deserve a paragraph because they look like stragglers. NCCL chooses an algorithm (ring, tree, or a network-assisted variant) and a number of channels by message size; at the size where the choice changes, a collective's time can jump by tens of percent, and a sweep of token counts shows a step function rather than the smooth alpha-beta curve. The trace signature is a single collective whose time rises discontinuously as the message grows while the alpha-beta fit predicts a smooth increase, and the fix is either to keep the message off the cliff or to pin the algorithm through the library's environment variables for the run. The alpha-beta fit of [Chapter 22](24_chapter_lm-05-hardware.md#chap_lm_hardware) is measured on the message sizes the model actually sends for this reason; a fit from a different message size can hide a cliff under an average bandwidth and make the cost model wrong at exactly the batch the layout sits on.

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

A worked walk through the four injections shows the order in numbers. The baseline step is 100 ms per rank: compute union 80 ms, exposed communication 12 ms from the one-group FSDP wrap's forward and backward gathers, idle 8 ms. Injection 1, the per-step `.item()` on the loss: every rank's host thread blocks after the loss kernel to copy the scalar; the device queue drains while the host waits, the next iteration's compute starts late, and the host-wait column rises from 0.8 ms to 14 ms with the kernel-wait column rising beside it, because the ranks waiting on their own previous collective see the launched-but-not-started collective classified as kernel wait first. The fix moves the scalar read to a logged accumulator synchronized once at the checkpoint; the breakdown returns to baseline and the next injection becomes visible. Injection 2, a loader with zero workers: the gap before the step grows with the tokenization time, the host row shows the loader's CPU work inside the step's first range, and the idle class is host wait; the fix adds workers and a prefetched pinned buffer, and the step's first kernel resumes at the previous iteration's end. Injection 3, rank 3's dummy matrix product at 10 percent of a step: rank 3's compute union rises by 10 ms, every collective after it makes the other seven ranks' kernel wait rise by the same amount, the critical path's last-arrival rank is 3 at every collective, and the detector flags rank 3 for five consecutive steps. The per-rank breakdown distinguishes a persistent straggler from jitter by the persistence of the last-arrival rank. Injection 4, the whole-model FSDP wrap: the exposed communication grows from 12 ms to the exposed excess the [Section 23.2](#sec_lm_fsdp) threshold predicts for the giant gather, the host waits stay at baseline, the compute union stays flat while the step time grows, so the class is exposed communication; the fix is the per-block wrap with prefetch.

The order in which the injections are removed is the order in which a real diagnosis proceeds: host bugs first because they mask everything downstream; loader stalls next because they sit before the first kernel; stragglers third because they inflate every collective's wait; wrapping last because its fix changes the communication pattern the earlier breakdowns were measuring. Each fix is verified by re-reading the same phase's category and requiring the predicted movement; a fix that removes one bug and leaves the next visible is the protocol's success, not a failure to remove everything at once.

### The NCCL and Network View <a id="prof-nccl" name="prof-nccl"></a>

The trace shows the collective's duration on the NCCL stream; the network view explains it. NCCL's collective kernels appear under names that encode the operation and the algorithm (`ncclDevKernel_AllReduce_Sum_f32_RING_LL` and its tree or network-assisted variants), so a trace grouped by kernel name reveals which algorithm the library chose for each message size. The bandwidth to compare against is the bus bandwidth, not the algorithm bandwidth: for an all-reduce of $M$ bytes over $n$ ranks, the algorithm bandwidth that `nccl-tests` reports as `algbw` is $M / t$, while the bus bandwidth is

$$\text{busbw} = \frac{2(n - 1)}{n}\frac{M}{t},$$

because every rank sends and receives $(n - 1)/n$ of the message through the ring. Comparing `algbw` with the link rate understates the achieved bandwidth by the factor $2(n - 1)/n$ and makes a ring look twice as slow as it is; comparing `busbw` with the per-rank $\beta$ of [Chapter 22](24_chapter_lm-05-hardware.md#chap_lm_hardware) is the right check. The trace's `comm_events` counts bytes the same way, the $(n - 1)/n$ fraction per rank per collective of [Section 23.3](#sec_lm_tensor_parallel) and [Section 23.2](#sec_lm_fsdp), and the notebook compares the measured collective time with $\alpha + \text{bytes}/\beta$ from the committed fit; a measured time above the bound by more than the fit's spread sends the reader to the header and the counters rather than to the model.

The header is the transport view of [Section 23.1](#sec_lm_multinode_jobs): `NCCL_DEBUG=INFO` prints per-channel paths, and the trace's NCCL kernel names carry the algorithm; the two together answer whether a slow collective is using the link the design assumed. The environment variables that change the choice are `NCCL_ALGO` (ring, tree, collnet, nvls), `NCCL_PROTO` (simple, ll, ll128) and the channel count, and the cliff of the previous section is the boundary where the library switches between them; pinning them for the run makes the cliff disappear from the sweep and lets the alpha-beta fit describe the chosen path. On the network side the interface counters tell whether the slow collective is a hardware or configuration problem: dropped and retransmitted packets, link speed and duplex mismatches, and error counters that grow during the run point at the cable or port; the per-rank `NCCL_DEBUG=INFO` header prints the NIC that was selected for each communicator, and a rank whose header names a different NIC from its peers is a misconfigured host, not a slow algorithm. The flight recorder of [Section 23.1](#sec_lm_multinode_jobs) answers the hang questions, and the header, counters and trace answer the slow-collective questions; the notebook's diagnostic cells collect all three in one bundle so that a sparkline of collective time can be read against the transport row and the counters that produced it.

### Between Traces and Rank Logs: Measuring Long Runs <a id="prof-longruns" name="prof-longruns"></a>

A trace of three steps cannot see the failures that live on a longer timescale: a checkpoint save every thousand steps, a periodic evaluation, Python's garbage collector, an allocator that grows after a new shape appears, or a persistent straggler that is only a two percent excess. The rank logs of [Section 23.1](#sec_lm_multinode_jobs) cost almost nothing per step and cover the whole run, so the long-run protocol is two-level. The rank log records each step's time, the time in each phase, the peak memory and the last-arrival rank of the largest collective; the notebook reduces the run's steps to a histogram and to the median, p95 and p99 of step time, and ranks the ranks by their median step time. A step-time distribution with a long right tail whose slow steps are periodic points at the checkpoint or evaluation; a tail whose slow steps appear on one rank points at a straggler; a median that drifts upward over hours points at memory growth, throttling or an increasing number of retransmissions. The three-step trace is then taken *at* a slow step selected from the log, not at a random step, and the trace's injection tests are calibrated against a log interval that includes the same phase.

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

The first fix removes 10 ms of host wait -- the scalar read's synchronization and the queue drain it causes -- and the remaining 2 ms of host wait is the profiler's own record calls. The second removes 4 ms: the data loader's stall had been classified as host wait on the ranks whose loader finished late, and after the workers and the pinned prefetch the first kernel starts before the previous iteration ends. The third removes the 10 ms that rank 3's product added to every other rank's kernel wait; the 1.2 ms left is the jitter of the rest of the step. The fourth removes the 20 ms of exposed communication by moving from the whole-model wrap to per-block wrapping with prefetch, at which point the exposed gather falls below the threshold of [Section 23.2](#sec_lm_fsdp) and disappears into the compute; the other column's rise to 3 ms is the step-boundary gap and the profiler's flush, visible now that nothing else hides it. The final step of 82 ms is the 78 ms of compute plus the 4 ms of unavoidable overhead, and it is the floor the recipe's compute allows: another fix must reduce the compute union itself.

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

Six misreadings account for most wrong diagnoses. The first is reading rank 0's trace: the rank whose timeline looks complete is rarely the one that lost the time, and a gap on rank 0 caused by waiting at a collective names no cause until the collective's last-arrival rank is computed. The second is trusting the profiled step as the baseline: the profiler's overhead moves the host-wait row and sometimes the compute kernel times themselves, so every claimed cost is a difference against an unprofiled step, and every category's share is computed on the difference. The third is reading raw timestamps across ranks before alignment: the clock offsets of [Section 23.1](#sec_lm_multinode_jobs) make a rank look early or late by tens of milliseconds, and a "straggler" found without alignment is usually a clock. The fourth is summing overlapping streams: a kernel on a side stream and a collective on the NCCL stream running at the same time do not add their durations to the step's busy time; the union, not the sum, is the busy time, and a table that adds durations overcounts by the overlap. The fifth is confusing a stalled kernel with its stalled dependency: a long host wait with a deep launch queue is not host-bound, and a kernel wait whose predecessor is a slow peer is not a device problem. The sixth is comparing category names across tools: Holistic Trace Analysis, Nsight Systems and the book's classifier use different boundaries for idle and communication, so a number is compared only with the same classifier's baseline, which is why the notebook's implementation is validated once against HTA and then used consistently.

The hygiene rules follow from those misreadings. Profile all ranks for the straggler questions and one rank for the kernel-mix questions. Align clocks before comparing any two ranks' timestamps. Compare categories as differences from the same run's baseline, not as absolute shares. Read the per-phase NVTX range where the code has one, and add the range before running the profiling step rather than guessing the phase from kernel names. Check the profiled step's total against the unprofiled median; if the profiler more than doubles it, the category shares describe the profiler as much as the program. Keep the trace and the rank logs of the same step so that a category can be cross-checked against the log's step-time histogram. And record the trace's configuration -- which ranks, which steps, which activities, which schedule parameters -- in the bundle's metadata, because a trace without its conditions cannot be compared with the next one.

The misreadings have a cost model of their own: the clock and profiler effects are the largest, a few percent of the step, which is exactly the size of the differences the section's claims test, and that is why the claims are stated on category sums and directional changes rather than on single-rank differences. The notebook's claims table lists each claim's measured quantity, its baseline and its tolerance, so a reader can check that the quantity is not one of the misreadings' victims; the exercise asks the reader to reproduce a misclassified trace by removing the clock alignment and watch the straggler detector fire on the wrong rank.

### What the Notebook Measures <a id="prof-notebook" name="prof-notebook"></a>

The notebook asks whether the trace breakdown can find four injected
performance bugs in an eight-GPU FSDP step, attribute to each the time it costs,
and whether removing them recovers the baseline within noise. It uses the FSDP recipe of [Section 23.2](#sec_lm_fsdp)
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
[Section 23.2](#sec_lm_fsdp) predicts. A fifth injection, an unfused optimizer, is an exercise.

Two protocol points keep the category comparisons honest. The breakdown's baseline is the same window's un-injected step on the same ranks, not a separately profiled run; the profiler's overhead (the 0.8 ms host-wait row per rank) cancels in the difference, and the claims are stated on the differences. The straggler's calibration is measured by doubling the dummy kernel's size once and fitting the slope of the critical-path time to the extra compute, so the 10 percent injection's measured cost has its own measurement and is not read from the wall clock alone; the detector's flags are checked against the recorded step of the injection with the window cleared of pre-injection and post-injection steps. The reduced T1 configuration reads the same committed traces for the multi-rank bugs and keeps the two single-GPU injections live; the claims table marks which rows came from a live run and which from the committed trace.

<!-- Figure slot: fig_lm_par_multirank_trace: eight ranks, compute and communication streams, a collective waiting for the last rank. -->
<!-- Figure slot: fig_lm_par_bug_signatures: the four signatures side by side on one rank's timeline. -->
<!-- Figure slot: fig_lm_par_breakdown: time per category per injected bug, predicted and measured. -->

### Summary <a id="summary-8" name="summary-8"></a>

- A distributed step is read from all ranks' traces together: per rank a compute
  stream, a communication stream, copy engines, the CUDA API and the host
  thread, aligned by the synchronization events of [Section 23.1](#sec_lm_multinode_jobs) and profiled on a few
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
one per rank; 4.1's `d2l.PackedStream.state_dict()` supplies it, and with it a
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

The arithmetic scales differently for a mixture and for a very large dense model. Qwen3-30B-A3B's 30.5 billion parameters at 12 bytes are 366 GB of state; on a 64-rank expert-parallel job that is 5.7 GB per rank and a synchronous write of 36.6 s at the 10 GB/s tier, still small against the step of a large batch, while on the eight-GPU node of [Section 23.6](#sec_lm_expert_parallel) it would be 45.8 GB per rank and not fit. The expert-parallel checkpoint has the same manifest and shard structure as a dense one: each expert's matrices are named by their expert index, the manifest records which rank wrote which chunk, and a resume with a different expert degree maps the chunks to the new owners exactly as the tensor-parallel resharding does. The replicated attention and router parameters are stored once per shard across the data-parallel replicas, the expert shards are stored once per expert group, and the router's tiny tensors travel with the manifest; the data cursor and RNG state travel per rank as before. The layout change that a mixture makes visible is the expert placement: a resume with a different expert-to-rank assignment moves whole experts between ranks, which a per-expert chunk layout reads as ordinary resharding and a monolithic flat expert tensor would have to shuffle.

At the other extreme a trillion-parameter dense model has a 12 TB state; at 10 GB/s that is 1,200 s of synchronous write per checkpoint, and the interval formula with $\delta \approx 1200$ s and $M$ of hours gives $\tau^\ast \approx \sqrt{2 \times 1200 \times 4.5 \times 10^5} = 3.3 \times 10^4$ s, about nine hours, and a waste of $\sqrt{2 \times 1200 / 4.5 \times 10^5} = 7.3$ percent -- the write is no longer a small perturbation of the run. The schedule's answer is the same three levers at larger scale: asynchronous staging that hides the copy and pays backpressure only if the write outlasts the interval, a local spool or object-store multipart upload so the tier's aggregate bandwidth is used by many writers, and a reduction of the bytes saved by not keeping the compute copy or the EMA unless they are needed. A 12 TB state written every nine hours still moves 370 MB/s on average and 12 TB per checkpoint, so the storage retention and the tier's sustained rate become the binding constraints; the storage capacity at four retained checkpoints is 48 TB, and the model's release artifact is one of those checkpoints. The checkpoint cost is one of the few places where the training system's design is dominated by storage economics rather than by the accelerators, and the formulas of the interval section are what convert a storage tier's price into an interval.

The mixture's sparsity does not reduce its checkpoint -- every expert is a parameter even though each token sees eight of them -- and this asymmetry between compute and state is the checkpoint's version of the expert-parallelism argument: a sparse model is cheap to compute per token and expensive to save per parameter, so its checkpoint interval is shorter at the same storage bandwidth or its state must be spread over more ranks. Dense and sparse models therefore choose different operating points of the same curves, and the plan's parameter that changes is $S$, not the form of the model.

### Measuring Saves: Instrumentation and the Save Timeline <a id="ckpt-measure" name="ckpt-measure"></a>

The formulas are only as good as the measured $\delta$ and persist time, and the measurement has its own traps. A file write returns when the data reaches the page cache; timing the `write` call alone reports a memory copy at tens of GB/s and calls a 98 GB save a few seconds. The honest measurement times `fsync` (or a synchronous write with `O_DIRECT` or a call to `sync`) on the file, and the notebook's cell drops the page cache where the host allows it before a cold measurement, reporting both the cold and the warm numbers because production checkpoints see a warm cache that the file system may still have to evict. On a shared file system the client's `fsync` may return when the server has the data in its cache rather than on the final media; the notebook's "persist" number is the time to `fsync` at the client, and the panel notes that a storage server with write-back caching can still lose the last seconds on a power failure, which is what replication across servers is for. The instrumented record `ckpt_records.jsonl` carries the fields the formulas need -- bytes, rank count, start and end of staging, start and end of upload, `fsync` time, file count -- and every derived number in the notebook is computed from the record rather than timed by the cell's own clock.

The asynchronous save's two completion handles make the timeline measurable. `AsyncSaveResponse` returns a `staging_completion` that signals when the device-to-host copy is done and an `upload_completion` that signals when the uploader is done; the stall is the wait on the first, the persistence is the wait on the second minus the first, and the backpressure is the wait on the second before the next save can stage. Recording all three timestamps per save on every rank gives the timeline the interval model assumes: the staging bars, the upload bars, the gaps to the next save, and the wait when an upload overlaps the next save's window. The notebook averages the per-rank bars into the job's bar but also prints the slowest rank's bar, because the save's barrier waits for it; a checkpoint whose average looks comfortable and whose slowest shard is 30 percent longer has a straggler in its writers, and the next diagnosis step is the per-rank I/O timing that the same record already holds.

### What the Notebook Measures <a id="ckpt-notebook" name="ckpt-notebook"></a>

The notebook asks how much training time a checkpoint costs synchronously and
asynchronously, and whether a run killed on eight GPUs resumes on four with the
same losses and the same samples. The model is the twelve-layer Qwen3-8B-width
shape under the FSDP recipe of [Section 23.2](#sec_lm_fsdp); its training state is about 42.7 GB, 5.3 GB per
GPU at $k = 8$ and 10.7 GB at $k = 4$, so the four-rank resume fits a 40 GB
card. Tokens are synthetic, drawn through `d2l.CursorSampler` or 4.1's stream.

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

The Poisson model's assumptions are worth naming because the trace rejects some of them. The rate estimate assumes independent, memoryless events; a cluster's failures are neither. A node that has failed once has a higher hazard than a fresh one -- the persistent-defect class of [Section 23.1](#sec_lm_multinode_jobs) -- rack power shelves and switches take several nodes together, and software or configuration bugs cluster in time. The observed gaps of the 419-event run are wider than a Poisson's, the signature of overdispersion from heterogeneity and clustering. A two-class hazard model -- healthy nodes at rate $r\_h$ and a small population of degraded nodes at $r\_d \gg r\_h$ -- already widens the gap distribution and predicts more short gaps than the single-rate Poisson; the negative-binomial mixture is the standard descriptive fix, and the notebook fits its dispersion parameter from the transcribed gaps beside the Poisson mean. The mean rate is robust to the dispatch, the distribution is not, and the rework term of the interval formula depends on the shape: a heavy tail of short gaps hurts more than the mean predicts.

The failure taxonomy separates causes by their cost and their measurability. Fail-stop failures -- a GPU that drops off the bus, a node that powers down, a NIC that goes link-down -- are the easy majority and the ones the collective timeout catches. Fail-slow is a GPU whose clocks or HBM degrade, caught by the straggler detector; the line between fail-slow and the straggler tax of [Section 23.8](#sec_lm_distributed_profiling) is the threshold at which the job treats it as a failure. Silent data corruption -- a wrong bit in a computation or in a stored value that escapes its checks -- is rare and the hardest to detect; it has no timeout, and the replica checksum and the gradient-norm monitor are the instruments whose limits the next subsection states. Preemption and maintenance are not hardware failures but have the same cost model and a scheduled rate, which the elasticity and scheduling subsections price. Wear-in (infant mortality in a node's first days) and wear-out (rising hazard after years) are captured by a Weibull hazard $h(t) = (k/\lambda)(t/\lambda)^{k-1}$: $k \lt 1$ for wear-in, $k = 1$ the exponential case, $k \gt 1$ wear-out; a fleet mixing ages has a time-varying hazard that the single-rate $M$ hides. For a Weibull lifetime the survival is $\exp(-(t/\lambda)^k)$ and the mean is $\lambda\Gamma(1 + 1/k)$, so a wear-out fleet's expected first failure is not the reciprocal of the initial hazard. The notebook's fit reports the shape as well as the rate and marks when the exponential assumption is not supported.

Correlated failures change the job rate's arithmetic. Split the nodes into racks of $R\_n$ nodes; if each node fails independently at rate $r\_{\text{ind}}$ and each rack fails as a unit at rate $r\_{\text{rack}}$, a job spanning $R$ racks fails at $N r\_{\text{ind}} + R r\_{\text{rack}}$, not at $N(r\_{\text{ind}} + r\_{\text{rack}} R\_n)$: the rack events are shared. A rack failure's cost is therefore $R\_n$ times a node failure's while its rate is not divided by $R\_n$, and the product can dominate at scale. This is the arithmetic behind spreading a job's nodes across racks and behind excluding a rack with a recent power event; the same model with the switch in place of the rack explains why the 419 gaps include multi-node events that a per-node fit attributes to noise. The notebook separates the events by size, fits the independent and common-cause rates, and reports the job rate under both the independent and correlated models.

### Detection <a id="fail-detection" name="fail-detection"></a>

Detection sets how much work is lost before recovery starts. A collective
timeout or abort ([Section 23.1](#sec_lm_multinode_jobs))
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

$$N T\_t p\_{\text{hang}} + c\_{\text{fp}}\, P(t\_{\text{step}} \gt T\_t),$$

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

Elastic resizing is the same idea made explicit at the launcher. A worked case: a 16-GPU job in two nodes of eight with the layout $(k, t, p, c) = (4, 2, 2, 1)$ of [Section 23.7](#sec_lm_composing_parallelism) loses one node, leaving eight GPUs. The rendezvous forms a new world of eight, and the largest feasible layout at that size -- for example $(2, 2, 2, 1)$, with the tensor group still inside the node -- doubles the state per rank from 8.2 to 16.4 GB and doubles the per-rank share of the tokens in the pipeline microbatches; the checkpoint of 16 ranks is resharded into the eight-rank mesh by the planner of [Section 23.9](#sec_lm_checkpoints), the process groups are rebuilt, CUDA graphs are recaptured and the first steps after the resize are charged to recovery. The global data cursor keeps the stream of samples; if the job holds tokens per GPU constant (weak scaling), the global batch halves with the world size and the token-throughput halves, while if it holds the global batch fixed, the tokens per GPU double and the step time does not fall proportionally -- the gather threshold is still met, but the per-rank work is twice. The choice is whether to resume at half capacity now or wait for a replacement node. With remaining useful work $W$ tokens, full-size throughput $R$ and half-size $R/2$, waiting $w$ gives $w + W/R$ against $W/(R/2)$ for proceeding immediately; the job proceeds if $w \gt W/R$, that is, if the wait for the replacement exceeds the remaining run time at full size, and otherwise it waits. The elastic run integrates its goodput over the time it spent at each world size rather than multiplying by one step time, which is what the ledger's per-size productive time records.

Preemption is the scheduled cousin of failure. On preemptible or spot capacity the provider asks the job to leave with a grace period (tens of seconds to minutes) and a notice; a handler that checkpoints on the notice loses the grace period's worth of work only if the save fits in it, and a job whose save takes longer than the grace period falls back to its last checkpoint exactly as after a failure. The preemption rate adds to the failure rate in the goodput formula, and the capacity's price discount is weighed against the extra rework; the same elasticity that shrinks a failed job lets a preempted one drain its nodes and resume smaller elsewhere, and pipeline-template schemes such as Oobleck and the preemptible-training work of Bamboo are the pipeline-axis versions of the same trade. The notebook adds a preemption term $\lambda\_{\text{pre}}$ to the ledger and sweeps the grace period; the exercise that allocates a failure budget includes the spot discount as the benefit side of the trade.

### Goodput and the Cluster <a id="fail-goodput" name="fail-goodput"></a>

Goodput turns these pieces into one number: productive step time divided by wall
time. A cluster-hour ledger has five lines: the checkpoint stalls $\delta/\tau$,
the rework and restart time after failures, the jitter tax and stragglers of
[Section 23.8](#sec_lm_distributed_profiling), queueing and allocation delay before the job starts, and the productive
steps that remain. The first-order goodput is

$$g = \left(1 - \frac{\delta}{\tau}\right)\left(1 - \lambda\left(R + \frac{\tau}{2}\right)\right),$$

with $\lambda = 1/M$ the job's failure rate. The notebook closes the ledger of
the two-node bundles of [Section 23.7](#sec_lm_composing_parallelism) and the kill run of [Section 23.9](#sec_lm_checkpoints): wall time equals steps times step
time plus stalls, restart and rework, with a residual that must stay under 5% of
wall time; the goodput is written to `lm-par-goodput` and consumed by [Section 22.8](24_chapter_lm-05-hardware.md#sec_lm_energy_cost),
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

The batch arithmetic during a replica heal is the same question in miniature. With one group down, the step's tokens are $(G - 1)/G$ of the full batch; if gradients are averaged over the surviving tokens, the mean gradient is unbiased for the surviving batch and the model continues on the same token clock, with slightly larger variance per step. If the loss were normalized per replica rather than per token, the missing group would change the gradient's scale and the token-weighting rule of [Section 23.6](#sec_lm_expert_parallel) would be violated; the global-token denominator is what makes the surviving groups' average the right one. The optimizer's state is independent of the batch size, and Adam's per-parameter moments update from the averaged gradient as before; the critical-batch condition of [Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size) is what bounds the batch the survivors should accumulate, and a job that keeps the global batch fixed while halving the world runs at twice the tokens per GPU and may exceed the critical batch at the larger end. The notebook's elastic ledger reports tokens/second at each world size so that the timing and the learning-rate clock can be checked against the same token count.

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

The rework arithmetic puts the per-failure number in GPU-hours: a failure at a random time in the interval loses on average $\tau/2$ seconds of progress on every GPU, $131{,}072 \times 83.5 = 1.09 \times 10^7$ GPU-seconds $= 3{,}041$ GPU-hours per failure for the 167 s interval, and 62 failures per day is $1.89 \times 10^5$ GPU-hours per day against a capacity of $3.1 \times 10^6$ GPU-hours per day, 6.1 percent of the cluster before anything else. The storage side is the other projection: saving 98 GB every 167 s is 0.587 GB/s and 50.7 TB per day for this job, so a month of retained checkpoints at four copies is hundreds of terabytes and the tier's sustained bandwidth, not its latency, becomes the budget. The numbers are projections because a real 131,072-GPU job would not use FSDP over all ranks -- the gather threshold of [Section 23.2](#sec_lm_fsdp) forbids tokens per GPU in the single digits -- and because the failure rate of a future hardware generation is not the published one; the section prints the table to show the direction of the terms, with each row marked as measured or projected.

The projection also shows which term a future system changes first. The rework term is linear in $M$ and in $N$ and quadratic in nothing: it falls with any scheme that shrinks the lost progress, whether a shorter interval (paid in stalls), replica recovery, or a peer-memory state kept on the survivors. The stall term falls only with $\delta$ -- the asynchronous save, the spool, the host-resident optimizer state -- and the detection term falls with heartbeats and side-channel monitors. A system that halved the failure rate and a system that halved the checkpoint stall each improve the goodput by the same first-order amount at this scale, and the cost of the two levers is where the cluster's design decision lies.

### A Long-Run Checklist <a id="fail-checklist" name="fail-checklist"></a>

The section's mechanisms are many small ones, and a long run's pre-flight gate is their checklist.

| check | what it verifies | where it is taught |
|---|---|---|
| ranks and hostnames | world size, rank-to-host map, no duplicate local ranks | [Section 23.1](#sec_lm_multinode_jobs) |
| device mesh locality | every group fits the node block it was meant to | [Section 23.1](#sec_lm_multinode_jobs) |
| clock alignment | rank offsets fresh; wall-clock differences recorded | [Section 23.1](#sec_lm_multinode_jobs) |
| collective ordering | same group creation and collective sequence on every rank | [Section 23.1](#sec_lm_multinode_jobs) |
| feasibility and ranking | product, divisibility, memory and predicted step time | [Section 23.7](#sec_lm_composing_parallelism) |
| baseline trace | breakdown per rank, straggler detector, exposed fraction | [Section 23.8](#sec_lm_distributed_profiling) |
| checkpoint round trip | save, validate, reshard, resume, sample ids match | [Section 23.9](#sec_lm_checkpoints) |
| restart rehearsal | kill a rank, measure detection, load and re-warmup | [Section 23.10](#sec_lm_long_runs) |
| failure budget | interval, spares, checksums, goodput target | [Section 23.10](#sec_lm_long_runs) |
| monitoring and alerts | timeout, gradient norm, heartbeat, quota, ledger | [Section 23.8](#sec_lm_distributed_profiling) and this section |

The first four checks run in the job's first minute and catch the mistakes that would otherwise waste an allocation; the middle three calibrate the cost model and the trace baseline against which later anomalies are read; the last three are rehearsals and budgets that turn the formulas into an operating point. A run that passes the gate has a measured baseline, a tested restart and a declared goodput target; a run that skips a row is relying on the failure not happening, which the scaling table says is a poor bet above a few thousand GPUs. The assignment A6b at the end of this section rehearses the checkpoint, simulator and kill-and-resume rows, and the exercises below add the failure-rate and ledger rows.

### Queueing, Gang Scheduling and the Cluster Ledger <a id="fail-queue" name="fail-queue"></a>

Queueing is measured rather than derived from a formula, because gang scheduling's wait depends on the whole job mix. The public cluster trace gives each job's GPU count, arrival time, start time and end time; the queue delay is start minus arrival; the cluster-hour ledger sums each job's wall time times its GPUs over all jobs and partitions the sum by job size. Two regularities the notebook checks are the ones the scheduling policy turns on. The mean wait rises sharply with job size, because a gang job of thousands of GPUs waits for a moment at which thousands are free simultaneously. And the GPUs a waiting job is not using are not idle capacity in the cluster's sense: they are free, and the scheduler may backfill small jobs into them while the large job waits. The queue delay of a large job is therefore not the cluster's idle time, and the two quantities must be reported separately; a cluster can be fully busy with small jobs while its large jobs wait for days.

The aggregate ledger can be computed two ways that should agree: the sum of the jobs' productive GPU-hours divided by the total capacity-hours of the period, or the sum over jobs of their allocated goodput weighted by allocation size, added to the idle capacity between jobs. The difference between the two is the stranded capacity -- the free GPUs that no job used during the period -- and the notebook reports it as the last column of the cluster ledger. Priority and backfill scheduling raise the aggregate by filling small jobs into a large job's wait without delaying the large job's start; the FIFO-versus-priority simulation on the trace sample quantifies the effect for the sampled jobs, and the general statement is a scheduling-policy question rather than a reliability formula. Preemption enters the same ledger from the other side: a preempted job's progress is counted as rework, and the scheduler gains capacity that would otherwise be allocated to the preempted job; the exchange is the price discount of the preemptible tier against the rework the preemption causes. The cluster ledger's purpose in the book is the connection to [Section 22.8](24_chapter_lm-05-hardware.md#sec_lm_energy_cost), where the cost per token divides the GPU-hour price by the goodput; a cluster-hour ledger that omits the queue term or the stranded capacity understates the real cost by the terms that dominate at scale.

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
blocks of [Section 23.3](#sec_lm_tensor_parallel) and [Section 23.4](#sec_lm_pipeline_parallel) and verify them against a single GPU, build a schedule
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
   with probability $(1 - q)^N$ from [Section 23.1](#sec_lm_multinode_jobs), and state how many retries or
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

