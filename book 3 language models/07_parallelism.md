# Parallelism Beyond One Node <a id="chap_lm_parallelism" name="chap_lm_parallelism"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Multi-Node Jobs and Hang Diagnosis](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs)
  - [Two Nodes, Two Jobs](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#two-nodes-two-jobs)
  - [Rendezvous: Launching One Job on Several Machines](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#rendezvous)
  - [Device Meshes and Node Locality](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#device-meshes)
  - [Rank-Tagged Logs and Clock Alignment](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#rank-logs)
  - [Collectives Match by Sequence Number](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#collective-order)
  - [Hang Diagnosis: Timeouts, the Flight Recorder and the Transport Header](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#hang-diagnosis)
  - [How Often Does a Launch Fail?](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#launch-reliability)
  - [What the Notebook Measures](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#notebook-61)
  - [Summary](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#summary)
  - [Exercises](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#exercises)
- [Sharded Data Parallelism at Scale](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)
  - [The Life Cycle of a Sharded Block](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#fsdp-lifecycle)
  - [The Dependency Graph of a Step](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#fsdp-dependencies)
  - [Wrapping, Prefetch and the Other Dials](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#fsdp-dials)
  - [A Flat-Parameter Sharded Layer](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#fsdplite)
  - [Memory and Bytes per Step](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#fsdp-memory-bytes)
  - [The Critical Token Count](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#critical-tokens)
  - [Prologue, Epilogue and the Step-Time Model](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#fsdp-step-time)
  - [What the Notebook Measures](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#notebook-62)
  - [Summary](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#summary-2)
  - [Exercises](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#exercises-2)
- [Tensor and Sequence Parallelism](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel)
  - [The Column and Row Sides of a Linear Layer](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#tp-column-row)
  - [Gradients of the Two Placements](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#tp-gradients)
  - [The Conjugate Operators f and g](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#tp-conjugate)
  - [Attention by Heads](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#tp-attention)
  - [Replicated Parameters](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#tp-replicated)
  - [Sequence Parallelism](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#tp-sequence)
  - [The Memory Ledger of a Tensor-Parallel Layer](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#tp-memory)
  - [Bytes, FLOPs and the Ratio](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#tp-ratio)
  - [The Latency Floor and Small Messages](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#tp-latency)
  - [Numerics: Summation Order and Bitwise Agreement](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#tp-numerics)
  - [What the Notebook Measures](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#notebook-63)
  - [Summary](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#summary-3)
  - [Exercises](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#exercises-3)
- [Pipeline Parallelism](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel)
  - [Stages, Microbatches and the Bubble](07_parallelism-02-pipeline-parallelism.md#pp-bubble)
  - [GPipe and 1F1B](07_parallelism-02-pipeline-parallelism.md#pp-schedules)
  - [Pipelines in a Data-Parallel Job](07_parallelism-02-pipeline-parallelism.md#pp-data-parallel)
  - [Interleaved Stages](07_parallelism-02-pipeline-parallelism.md#pp-interleaved)
  - [Zero-Bubble and Bidirectional Schedules](07_parallelism-02-pipeline-parallelism.md#pp-zero-bubble)
  - [Weighing the Stages](07_parallelism-02-pipeline-parallelism.md#pp-balance)
  - [A Worked Step: Four Stages at Batch 4,096](07_parallelism-02-pipeline-parallelism.md#pp-worked)
  - [A Schedule Simulator and an Executor](07_parallelism-02-pipeline-parallelism.md#pp-simulator)
  - [Point-to-Point Mechanics and Deadlock Freedom](07_parallelism-02-pipeline-parallelism.md#pp-p2p)
  - [What the Notebook Measures](07_parallelism-02-pipeline-parallelism.md#pp-notebook)
  - [Summary](07_parallelism-02-pipeline-parallelism.md#summary-4)
  - [Exercises](07_parallelism-02-pipeline-parallelism.md#exercises-4)
- [Context Parallelism](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel)
  - [Partial Results and Their Merge](07_parallelism-02-pipeline-parallelism.md#cp-merge)
  - [Ring Attention](07_parallelism-02-pipeline-parallelism.md#cp-ring)
  - [Running Inside a FlashAttention Kernel](07_parallelism-02-pipeline-parallelism.md#cp-flash)
  - [Causal Load Balance](07_parallelism-02-pipeline-parallelism.md#cp-zigzag)
  - [What Travels with a Shard](07_parallelism-02-pipeline-parallelism.md#cp-shards)
  - [Variants and Their Bytes](07_parallelism-02-pipeline-parallelism.md#cp-variants)
  - [Choosing the Degree, the Split and the Padding](07_parallelism-02-pipeline-parallelism.md#cp-degree)
  - [What the Notebook Measures](07_parallelism-02-pipeline-parallelism.md#cp-notebook)
  - [Summary](07_parallelism-02-pipeline-parallelism.md#summary-5)
  - [Exercises](07_parallelism-02-pipeline-parallelism.md#exercises-5)
- [Expert Parallelism](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel)
  - [Dispatch and Combine](07_parallelism-03-expert-parallelism.md#ep-dispatch)
  - [The Backward of Dispatch and Combine](07_parallelism-03-expert-parallelism.md#ep-backward)
  - [Routing, Gating and Grouped Kernels](07_parallelism-03-expert-parallelism.md#ep-routing)
  - [Capacity Buffers and Dropless Execution](07_parallelism-03-expert-parallelism.md#ep-capacity)
  - [Gradients, Replication and Loss Scaling](07_parallelism-03-expert-parallelism.md#ep-gradients)
  - [Skew and Node-Limited Routing](07_parallelism-03-expert-parallelism.md#ep-skew)
  - [Routing Through the Tensor Axis](07_parallelism-03-expert-parallelism.md#ep-tensor)
  - [What Sets the Layer's Time](07_parallelism-03-expert-parallelism.md#ep-limits)
  - [A Layer of Qwen3-30B-A3B in Numbers](07_parallelism-03-expert-parallelism.md#ep-worked)
  - [Expert Parallelism on the Composed Mesh](07_parallelism-03-expert-parallelism.md#ep-mesh)
  - [What the Notebook Measures](07_parallelism-03-expert-parallelism.md#ep-notebook)
  - [Summary](07_parallelism-03-expert-parallelism.md#summary-6)
  - [Exercises](07_parallelism-03-expert-parallelism.md#exercises-6)
- [Composed Parallelism and Topology](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism)
  - [The Coupling Between Axes](07_parallelism-03-expert-parallelism.md#par-coupling)
  - [The Mesh and the Five Axes](07_parallelism-03-expert-parallelism.md#par-mesh)
  - [Feasibility](07_parallelism-03-expert-parallelism.md#par-feasible)
  - [Placement and the MFU Waterfall](07_parallelism-03-expert-parallelism.md#par-mfu)
  - [A 16-GPU Ranking by Hand](07_parallelism-03-expert-parallelism.md#par-worked)
  - [Tools and a Recipe](07_parallelism-03-expert-parallelism.md#par-tools)
  - [Hierarchical Collectives on Multi-Node Topologies](07_parallelism-03-expert-parallelism.md#par-hierarchy)
  - [How the Choice Shifts with Model, Sequence and Cluster](07_parallelism-03-expert-parallelism.md#par-regimes)
  - [Calibrating the Terms and Reading the Ranking's Ties](07_parallelism-03-expert-parallelism.md#par-calibration)
  - [What the Notebook Measures](07_parallelism-03-expert-parallelism.md#par-notebook)
  - [Summary](07_parallelism-03-expert-parallelism.md#summary-7)
  - [Exercises](07_parallelism-03-expert-parallelism.md#exercises-7)
- [Profiling and Performance Debugging of Distributed Runs](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_distributed_profiling)
  - [The Multi-Rank Trace](07_parallelism-04-profiling-and-performance-debugging.md#prof-trace)
  - [The Breakdown and Its Idle Classes](07_parallelism-04-profiling-and-performance-debugging.md#prof-breakdown)
  - [The Critical Path and Stragglers](07_parallelism-04-profiling-and-performance-debugging.md#prof-stragglers)
  - [The Catalogue of Distributed Performance Bugs](07_parallelism-04-profiling-and-performance-debugging.md#prof-bugs)
  - [Host Overhead, Graphs and the Launch Queue](07_parallelism-04-profiling-and-performance-debugging.md#prof-host)
  - [From Signature to Fix](07_parallelism-04-profiling-and-performance-debugging.md#prof-recipe)
  - [The NCCL and Network View](07_parallelism-04-profiling-and-performance-debugging.md#prof-nccl)
  - [Between Traces and Rank Logs: Measuring Long Runs](07_parallelism-04-profiling-and-performance-debugging.md#prof-longruns)
  - [A Worked Before-and-After](07_parallelism-04-profiling-and-performance-debugging.md#prof-beforeafter)
  - [Reading Events with Code](07_parallelism-04-profiling-and-performance-debugging.md#prof-code)
  - [Measurement Hygiene and Common Misreadings](07_parallelism-04-profiling-and-performance-debugging.md#prof-hygiene)
  - [What the Notebook Measures](07_parallelism-04-profiling-and-performance-debugging.md#prof-notebook)
  - [Summary](07_parallelism-04-profiling-and-performance-debugging.md#summary-8)
  - [Exercises](07_parallelism-04-profiling-and-performance-debugging.md#exercises-8)
- [Checkpoints at Scale](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_checkpoints)
  - [What a Checkpoint Holds](07_parallelism-04-profiling-and-performance-debugging.md#ckpt-contents)
  - [The Cost of a Save](07_parallelism-04-profiling-and-performance-debugging.md#ckpt-cost)
  - [The Interval: Young, Daly and the Flat Optimum](07_parallelism-04-profiling-and-performance-debugging.md#ckpt-interval)
  - [Resharding and Validation](07_parallelism-04-profiling-and-performance-debugging.md#ckpt-reshard)
  - [Failure Modes and Retention](07_parallelism-04-profiling-and-performance-debugging.md#ckpt-failures)
  - [A Worked Checkpoint Plan](07_parallelism-04-profiling-and-performance-debugging.md#ckpt-plan)
  - [Incremental, Layerwise and Memory-Pressure Checkpoints](07_parallelism-04-profiling-and-performance-debugging.md#ckpt-incremental)
  - [Checkpointing Mixtures and Very Large States](07_parallelism-04-profiling-and-performance-debugging.md#ckpt-large)
  - [Measuring Saves: Instrumentation and the Save Timeline](07_parallelism-04-profiling-and-performance-debugging.md#ckpt-measure)
  - [What the Notebook Measures](07_parallelism-04-profiling-and-performance-debugging.md#ckpt-notebook)
  - [Summary](07_parallelism-04-profiling-and-performance-debugging.md#summary-9)
  - [Exercises](07_parallelism-04-profiling-and-performance-debugging.md#exercises-9)
- [Failures, Elasticity and Goodput](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_long_runs)
  - [Failure Statistics](07_parallelism-04-profiling-and-performance-debugging.md#fail-rates)
  - [Detection](07_parallelism-04-profiling-and-performance-debugging.md#fail-detection)
  - [Recovery Designs](07_parallelism-04-profiling-and-performance-debugging.md#fail-recovery)
  - [Goodput and the Cluster](07_parallelism-04-profiling-and-performance-debugging.md#fail-goodput)
  - [Failure Injection and Reliability Testing](07_parallelism-04-profiling-and-performance-debugging.md#fail-injection)
  - [Throughput, Scale and the Learning-Rate Clock](07_parallelism-04-profiling-and-performance-debugging.md#fail-clock)
  - [Elasticity in Practice](07_parallelism-04-profiling-and-performance-debugging.md#fail-elastic)
  - [Reliability at 100,000 GPUs: A Projection](07_parallelism-04-profiling-and-performance-debugging.md#fail-projection)
  - [A Long-Run Checklist](07_parallelism-04-profiling-and-performance-debugging.md#fail-checklist)
  - [Queueing, Gang Scheduling and the Cluster Ledger](07_parallelism-04-profiling-and-performance-debugging.md#fail-queue)
  - [Measuring a Failure's Cost from the Traces](07_parallelism-04-profiling-and-performance-debugging.md#fail-cost-trace)
  - [What the Notebook Measures](07_parallelism-04-profiling-and-performance-debugging.md#fail-notebook)
  - [Summary](07_parallelism-04-profiling-and-performance-debugging.md#summary-10)
  - [Exercises](07_parallelism-04-profiling-and-performance-debugging.md#exercises-10)

The reader ran DDP on four GPUs in [Section 13.6](05_computational-performance.md#sec_multi_gpu_concise) and FSDP once, on two GPUs, in [Section 13.7](05_computational-performance.md#sec_sharding); an 8B model's 128 GB of training state fits no card, so the state is cut up and the pieces must talk, across machines, for weeks, while the hardware fails under them.

A cluster changes the arithmetic in three ways. Memory: an 8-billion-parameter training step holds 16 bytes per parameter (two bf16 weight, two gradient, eight for Adam's two fp32 moments, four fp32 master), 128 GB before activations, so the state is cut per rank and the pieces must meet whenever a layer needs an absent weight. Coordination: processes on different machines share no memory, so they must agree on names, groups and the order of every collective; a disagreement stops them all. Failure: a job's time to first failure falls in proportion to its node count, and a design that ignores this produces a fast step that never finishes a run.

[Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) launches a job on two machines and reads a frozen one; [23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) extends sharded state across nodes; [23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) splits matrices and sequences; [23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel) cuts the model into stages; [23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel) divides long-sequence attention; [23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel) places expert weights and prices skewed routing; [23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) combines the axes and ranks layouts by cost model; [23.8](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_distributed_profiling) traces unaccounted time; [23.9](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_checkpoints) covers saving and resharding; [23.10](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_long_runs) covers failures, elasticity and goodput. Assignment A6b assembles tensor- and pipeline-parallel blocks verified against one GPU, a schedule simulator within ten percent of a measured bubble, and a kill-and-resume across a world-size change.

The sections assume the reader has met one-node data parallelism ([13.6](05_computational-performance.md#sec_multi_gpu_concise)), sharded state ([13.7](05_computational-performance.md#sec_sharding)), the alpha-beta model ([13.1](05_computational-performance.md#sec_perf_model)) and the hardware vocabulary of [Chapter 22](06_hardware.md#chap_lm_hardware); collective volumes follow [Ring Allreduce](05_computational-performance.md#subsec_mg-ring). Every section's `*_costs(shape, par, ...)` returns `comm`, `mem` and `flops` per GPU per step and prints prediction against measurement, usually in two rows (NVLink-switch vs. PCIe-pair node) chosen by the run's `topo.txt`. Each section has a one-machine reduced path (loopback CPU ranks with gloo in float64, one GPU, or the two-GPU pair); NCCL or multi-node experiments replay committed bundles. Code is checked against `torch==2.15.0`, whose APIs (`init_device_mesh`, `fully_shard`, `parallelize_module`, `context_parallel`, `torch.distributed.pipelining`, `torch.distributed.checkpoint`, the flight recorder) are followed.

Running examples use Qwen3-8B (36 layers, width 4,096, 32 query and 8 key-value heads of dimension 128, feed-forward width 12,288, untied head) with random weights where a checkpoint is not the point; expert-parallel profiles use Qwen3-30B-A3B, and correctness is checked against a float64 CPU stack of `d2l.TransformerBlock`. T1 reductions train the [Section 21.2](05_pretraining.md#sec_lm_reference_model) reference model.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read the *Ultra-Scale Playbook*, the NCCL user guide and the Holistic
Trace Analysis documentation. Between them they cover how a large run is laid
out across the axes, what the collective library does on the wire, and how to
read a distributed trace. The chapter has no notebook of further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) gives its [second assignment](https://github.com/stanford-cs336/assignment2-systems) to systems: students profile a model, write FlashAttention-2 in Triton and reason about multi-GPU communication. It is the closest companion to [Section 23.8](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_distributed_profiling) and [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel).
- [CMU 11-868: Large Language Model Systems](https://llmsystem.github.io/llmsystem2026spring/) teaches GPU programming, GPU acceleration and distributed training in the order of this chapter, with lectures on MoE, serving and attention sinks.
- The syllabus of [Scalable AI at Berkeley](https://scalable-ai.eecs.berkeley.edu/assets/syllabus.pdf) covers hardware constraints and interconnect topology, and gives each group of students one server with eight GPUs, the kind of machine whose layout [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism) ranks.

**Parallel strategies**

- The [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) walks through data, tensor, pipeline and context parallelism, ZeRO and the measurements behind each choice; read it beside [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) to [Section 23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel) and [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel).
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) derives the arithmetic of sharded training in its [sharding](https://jax-ml.github.io/scaling-book/sharding/) chapter, the counterpart of [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) and [Section 23.5](07_parallelism-02-pipeline-parallelism.md#sec_lm_context_parallel).
- The [Megatron Core developer guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html) documents the choices of the production implementation, and [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) derives them; both accompany [Section 23.3](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_tensor_parallel) and [Section 23.4](07_parallelism-02-pipeline-parallelism.md#sec_lm_pipeline_parallel).
- [TorchTitan](https://github.com/pytorch/torchtitan) is PyTorch's platform for pretraining at scale: its recipes are the executable form of the configurations of [Section 23.7](07_parallelism-03-expert-parallelism.md#sec_lm_composing_parallelism), and its [debugging notes](https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md) accompany [Section 23.8](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_distributed_profiling).
- [DeepEP](https://github.com/deepseek-ai/DeepEP) holds the GPU-initiated dispatch and combine kernels for expert parallelism; it requires Hopper or newer, so it is described rather than run in [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel).

**Collectives, jobs and debugging**

- The [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) documents the environment variables and transport choices that [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) reads, and [nccl-tests](https://github.com/NVIDIA/nccl-tests) measures the two bandwidths the chapter uses.
- [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html) documents `all_to_all_single`, the [DeviceMesh tutorial](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html) lays out named axes, and the `torchrun` [elastic run](https://docs.pytorch.org/docs/stable/elastic/run.html) page covers the world-size changes of [Section 23.10](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_long_runs).
- [Holistic Trace Analysis](https://github.com/facebookresearch/HolisticTraceAnalysis) and its [documentation](https://hta.readthedocs.io/) give the breakdown that [Section 23.8](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_distributed_profiling) reimplements, with [Perfetto](https://ui.perfetto.dev/) as the viewer and the [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html) as the collector.
- The [Machine Learning Engineering Open Book](https://github.com/stas00/ml-engineering) of Stas Bekman has practical chapters on benchmarking, debugging and fault tolerance that accompany [Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs) through [Section 23.10](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_long_runs).

**Checkpoints and reliability**

- [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) and its [recipe](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html) document `save`, `load`, `async_save` and resharding, the interfaces of [Section 23.9](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_checkpoints).
- [torchft](https://github.com/pytorch/torchft) implements replica-group fault tolerance, the demonstration of [Section 23.10](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_long_runs).
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) reports the 419-interruption table, [Revisiting Reliability in Large-Scale Machine Learning Research Clusters](https://arxiv.org/abs/2410.21680) fits rates and projections, and [MegaScale](https://arxiv.org/abs/2402.15627) describes health checks and hot spares; read them with [Section 23.10](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_long_runs).
- [Pollux](https://arxiv.org/abs/2008.12260) gives the origin of goodput, and [Oobleck](https://arxiv.org/abs/2309.08125) and [Bamboo](https://arxiv.org/abs/2204.12013) the pipeline-template and preemptible-instance recoveries named in [Section 23.10](07_parallelism-04-profiling-and-performance-debugging.md#sec_lm_long_runs).
