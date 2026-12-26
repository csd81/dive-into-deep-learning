# Hardware for Training and Inference <a id="chap_lm_hardware" name="chap_lm_hardware"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Accelerator Design](#sec_lm_accelerator_design)
  - [The Budget of a Chip](#subsec_lm_hw_budget)
    - [HBM, GDDR, LPDDR and SRAM](#subsec_lm_hw_memmenu)
  - [Five Numbers and Three Ratios](#subsec_lm_hw_ratios)
    - [The Design Plane](#subsec_lm_hw_plane)
    - [The Sweep-Time Floor](#subsec_lm_hw_sweep_floor)
  - [Measurements of One Chip](#subsec_lm_hw_measure)
    - [Memory Bandwidth](#memory-bandwidth)
    - [Arithmetic Rate by Number Format](#arithmetic-rate-by-number-format)
    - [On-Chip Memory and Latency](#on-chip-memory-and-latency)
    - [Datasheet and Measurement](#datasheet-and-measurement)
    - [The Same Measurements on an A100](#subsec_lm_hw_a100_twin)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Kernels, Tiles and Fusion](#sec_lm_kernels)
  - [Three Versions of Attention](#subsec_lm_hw_three_ways)
  - [Tiles and Reuse](#subsec_lm_hw_tiles)
    - [The Roof Condition for a Tile](#subsec_lm_hw_tile_roof)
    - [The Shapes a Transformer Multiplies](#subsec_lm_hw_gemm_shapes)
    - [Wave Quantization](#subsec_lm_hw_waves)
  - [Kernels in Triton](#subsec_lm_hw_triton)
    - [An RMSNorm Kernel](#subsec_lm_hw_rmsnorm)
    - [A Fused Attention Kernel](#subsec_lm_hw_flash_kernel)
    - [Tile Size, Warps and the Library Kernel](#subsec_lm_hw_kernel_sweep)
  - [Limits of the Compiler](#subsec_lm_hw_compiler_limits)
  - [The Same Kernels on an A100](#subsec_lm_hw_kernels_a100)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Training, Prefill and Decode Workloads](#sec_lm_workload_hardware)
  - [Requirements of the Three Workloads](#subsec_lm_hw_cards)
    - [Parameters and Bytes](#parameters-and-bytes)
    - [Prefill](#prefill)
    - [Training](#training)
    - [Qwen3-8B on Two Chips](#qwen3-8b-on-two-chips)
  - [The Decode Step](#subsec_lm_hw_decode_step)
    - [Batch and Context Limits](#batch-and-context-limits)
    - [Mixtures of Experts](#subsec_lm_hw_moe_bytes)
  - [Calibration and Measurement](#subsec_lm_hw_calibrate)
    - [Three Benchmarks](#three-benchmarks)
    - [The Grid and a Control](#the-grid-and-a-control)
    - [Four Models of a Step](#subsec_lm_hw_model_ladder)
  - [The Throughput-Interactivity Frontier](#subsec_lm_hw_frontier)
    - [Cost along the Line](#cost-along-the-line)
  - [Predictions for Other Chips](#predictions-for-other-chips)
    - [A Datasheet Bound and a Public Benchmark](#subsec_lm_hw_other_chips)
    - [The Grid on an A100](#subsec_lm_hw_workloads_a100)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Memory and Storage Tiers](#sec_lm_memory_tiers)
  - [A Ladder of Tiers](#subsec_lm_hw_tier_ladder)
    - [The Host Link](#subsec_lm_hw_host_link)
    - [Drives and Object Stores](#subsec_lm_hw_storage)
  - [Placement of State](#subsec_lm_hw_placement)
  - [The Offload Condition](#subsec_lm_hw_offload)
    - [Optimizer State in Host Memory](#subsec_lm_hw_offload_optimizer)
    - [The Offloaded Run](#subsec_lm_hw_offload_run)
    - [Weights, Active Caches and Activations](#subsec_lm_hw_offload_weights)
    - [Cached Prefixes](#subsec_lm_hw_kv_reuse)
  - [Data Loading](#subsec_lm_hw_dataloading)
  - [The Same Measurements on a Data-Center Server](#subsec_lm_hw_tiers_node)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Data Paths inside a Server](#sec_lm_server_paths)
  - [The Server as a Graph](#subsec_lm_hw_server_graph)
    - [Peer-to-Peer, Copy Engines and NUMA](#subsec_lm_hw_p2p)
  - [Link Measurements](#subsec_lm_hw_measure_links)
    - [Collectives on the Box](#subsec_lm_hw_box_collectives)
  - [Bisection and the All-to-All](#subsec_lm_hw_bisection)
  - [Placement and Faster Servers](#subsec_lm_hw_paths_placement)
    - [Parallel Axes inside a Server](#subsec_lm_hw_axes_in_node)
    - [The Same Measurements on an NVLink Server](#subsec_lm_hw_paths_node)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Scale-Up Domains and Scale-Out Networks](#sec_lm_networks)
  - [Scale-Up Domains](#subsec_lm_hw_scaleup)
  - [Scale-Out Networks](#subsec_lm_hw_scaleout)
    - [Fat Trees](#subsec_lm_hw_fat_tree)
    - [The Software Floor](#subsec_lm_hw_software_floor)
  - [Placement of the Parallel Axes](#subsec_lm_hw_layout)
    - [Tensor Parallelism on a Link](#tensor-parallelism-on-a-link)
    - [The Other Three Axes](#the-other-three-axes)
    - [The Layout Calculator](#the-layout-calculator)
    - [The Threshold](#the-threshold)
    - [Training across Data Centers](#training-across-data-centers)
  - [RDMA between Two Nodes](#subsec_lm_hw_two_nodes)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Collective Communication at Scale](#sec_lm_collectives)
  - [Algorithms](#subsec_lm_hw_coll_algos)
    - [Ring against Tree](#subsec_lm_hw_ring_tree)
    - [Hierarchical and In-Network Reduction](#subsec_lm_hw_coll_hier)
    - [Simulation of the Closed Forms](#subsec_lm_hw_coll_sim)
  - [Protocols](#subsec_lm_hw_protocols)
  - [Channels and SMs](#subsec_lm_hw_channels)
  - [The Tuner](#subsec_lm_hw_tuner)
    - [Forced Pairs](#subsec_lm_hw_forced_pairs)
  - [The Hierarchical All-Reduce by Hand](#subsec_lm_hw_hier_by_hand)
    - [Predictions for Two Nodes](#subsec_lm_hw_coll_two_nodes)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Energy, Power and Cost](#sec_lm_energy_cost)
  - [The Power of a Chip](#subsec_lm_hw_power)
    - [The Energy-Optimal Clock](#subsec_lm_hw_dvfs)
    - [Clock Locks and Power Caps](#subsec_lm_hw_caps)
  - [Energy per Token](#subsec_lm_hw_energy_token)
    - [Energy of a Decoded Token](#energy-of-a-decoded-token)
    - [Energy of a Training Token](#energy-of-a-training-token)
    - [Power beyond the Chip](#power-beyond-the-chip)
  - [Cost per Token](#subsec_lm_hw_cost)
    - [Cost of Training](#cost-of-training)
    - [Cost of Serving](#cost-of-serving)
    - [Owning and Renting](#owning-and-renting)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "Chapter 5
Hardware for Training and Inference"; blueprint
docs/llm/blueprints/ch05_hardware.md. The plan's Further Reading entry for
this chapter is "none", so the chapter has no further-reading notebook.
Assignment A6a of the plan is deferred and is not referenced. -->

We have trained a language model on four GPUs and put a price on the tokens
that it will generate ([Chapter 21](24_chapter_lm-04-pretraining.md#chap_lm_pretraining)). Both numbers belonged
to one machine: the reference model trained on the four consumer cards of
our own server, and [Section 21.6](24_chapter_lm-04-pretraining.md#sec_lm_budgets) timed a generated token on one
of them. Suppose that a colleague offers us a week on a server with eight
data-center GPUs. Would the run finish sooner? Would a token cost less?
Would a model ten times the size run there at all? Nothing that we have
measured answers such questions. We timed a card, and we did not ask why it
gave the numbers that it gave.

The answers come from an idea that we have used once already.
[Section 13.1](19_chapter_computational-performance.md#sec_perf_model) described a GPU by its ridge point, the arithmetic
that the chip can do in the time it reads one byte from its memory. An
operation that does less with each byte waits for bytes, and faster
arithmetic does not help it. The argument holds whatever the bytes
cross. They also travel from the host to a card, from one card to the next
and from one server to another, each time over a link with a rate of its
own, and each time we can ask how much arithmetic the work does for every
byte that has to cross. Short messages add one term, a fixed delay before
the first byte arrives. One ratio and one delay are a crude account of such
machines. They turn out to be enough to read a datasheet, to lay out a model
on a cluster and to price a token, and we report the steps at which they
fail.

The chapter works outward from the chip.
[Section 22.1](#sec_lm_accelerator_design) reads a datasheet as the record of how a
designer spent die area, power and package edge, and
[Section 22.2](#sec_lm_kernels) writes an attention kernel to see what software
must do before a chip delivers what its datasheet states. Then comes the
work. Training, reading a prompt and writing tokens are each limited by a
different number of the same chip ([Section 22.3](#sec_lm_workload_hardware)), and
of the bytes that do not fit a GPU, some can live in host memory or on a
drive without stalling it ([Section 22.4](#sec_lm_memory_tiers)). Three sections
follow the bytes that leave a chip: over the links inside a server, over the
two networks of a cluster, and through the library that decides how GPUs
exchange a message ([Section 22.5](#sec_lm_server_paths) to
[Section 22.7](#sec_lm_collectives)). All of these sections end in a time, and
[Section 22.8](#sec_lm_energy_cost) converts the times into joules and dollars.

The roofline, number formats, compilation and the ring all-reduce belong to
[Chapter 13](19_chapter_computational-performance.md#chap_performance), which we assume together with the key–value
cache ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)); we restate what we need in a sentence and do
not teach it again. The algorithms that divide a model among chips, and what
becomes of utilization and of failures on a large cluster, are the subject
of [Parallelism Beyond One Node](24_chapter_lm-06-parallelism.md#chap_lm_parallelism). Kernels for decoding and serving systems
follow in [Efficient Inference](24_chapter_lm-12-inference.md#chap_lm_inference) and [Serving Systems](24_chapter_lm-13-serving.md#chap_lm_serving), and for
buying and renting we point to the Tools appendix
([Section 39.4](37_chapter_appendix-tools-for-deep-learning.md#sec_hardware_buyers), [Section 39.3](37_chapter_appendix-tools-for-deep-learning.md#sec_cloud_instances)).

A chapter on hardware has an awkward property: its subject does not fit into
a notebook. We measure the machine that we own, a server with four RTX 4090
cards of 24 GB each, and say of every number which of four kinds it is:
*measured* on that server, *quoted* from a datasheet or a publication,
*computed* from the configuration of a model, or *pending*. The experiments
were also designed for one A100 card, for a server with eight of them joined
by NVLink, and for two such servers on an RDMA network, and those runs have
not been made yet. Where one is missing, the text states a prediction, the
result that would refute it and the machine that will settle it. No number
of a consumer card stands in for a data-center chip.

The tables and plots are recorded runs on our server. Each cell repeats a
few of its points on your GPU and prints the result. One GPU with 24 GB
serves for most pages. The pages on servers, networks and collectives use
two or four cards and show the recorded run alone where they are missing, as
every page does without a GPU. Models enter as configurations with random
weights, so hardly any weights are downloaded. No notebook calls a paid
service.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. If you read only three, read the chapters on GPUs
and on inference of *How to Scale Your Model*, the fused-attention tutorial
of Triton and *The Datacenter as a Computer*. Between them they cover the
arithmetic of a chip and its links, the writing of a tiled kernel, and what
a building full of such chips costs to run. The chapter has no notebook of
further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) gives its [second assignment](https://github.com/stanford-cs336/assignment2-systems) to systems: students profile a model and write FlashAttention-2 in Triton. It is the closest companion to [Section 22.2](#sec_lm_kernels).
- [CMU 11-868: Large Language Model Systems](https://llmsystem.github.io/llmsystem2026spring/) teaches GPU programming and GPU acceleration before distributed training, which is the order of this chapter and the next.
- The syllabus of [Scalable AI at Berkeley](https://scalable-ai.eecs.berkeley.edu/assets/syllabus.pdf) covers hardware constraints and interconnect topology, and gives each group of students one server with eight GPUs, the kind of machine whose graph [Section 22.5](#sec_lm_server_paths) draws.

**Chips, kernels and workloads**

- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) derives the performance of a transformer from the numbers of its chips. Read [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/) with [Section 22.1](#sec_lm_accelerator_design) and [Section 22.6](#sec_lm_networks), [All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) with the decode step of [Section 22.3](#sec_lm_workload_hardware), and the chapter on [sharding](https://jax-ml.github.io/scaling-book/sharding/) with the collectives of [Section 22.5](#sec_lm_server_paths) and [Section 22.7](#sec_lm_collectives).
- The [Modal GPU Glossary](https://modal.com/gpu-glossary) defines the vocabulary of [Section 22.1](#sec_lm_accelerator_design) and [Section 22.2](#sec_lm_kernels), from streaming multiprocessors and warps to tensor cores, with every entry linked to its neighbors.
- The [GPU MODE lectures](https://github.com/gpu-mode/lectures) are talks by practitioners on profiling, microbenchmarks and Triton, a second voice on the methods of [Section 22.2](#sec_lm_kernels).
- The [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) begin about where our RMSNorm kernel begins, and the one on [fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) contains the backward pass that [Section 22.2](#sec_lm_kernels) leaves to an exercise.
- [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/), a summer-school tutorial by one of the authors, tells in slides what [Section 22.3](#sec_lm_workload_hardware) puts into formulas: why prefill and decode ask for different accelerators.
- The [MLCommons inference benchmarks](https://mlcommons.org/benchmarks/inference-datacenter/) define the scenarios under which published serving rates are measured. Read their rules before you set any such rate beside the frontier of [Section 22.3](#sec_lm_workload_hardware).

**Servers, networks and collectives**

- The [Machine Learning Engineering Open Book](https://github.com/stas00/ml-engineering) of Stas Bekman has practical chapters on storage, networks and benchmarking that accompany [Section 22.4](#sec_lm_memory_tiers) to [Section 22.7](#sec_lm_collectives), and its all-reduce benchmark is an independent check of the one that we use.
- The [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) documents the environment variables that [Section 22.7](#sec_lm_collectives) sets, and [nccl-tests](https://github.com/NVIDIA/nccl-tests) is the benchmark whose two bandwidths [Section 22.5](#sec_lm_server_paths) defines.

**Storage, power and cost**

- [The Datacenter as a Computer](https://link.springer.com/book/10.1007/978-3-031-01761-2) by Barroso, Hölzle and Ranganathan (third edition) is the standard account of a warehouse full of servers: its storage for [Section 22.4](#sec_lm_memory_tiers), its networks for [Section 22.6](#sec_lm_networks), and its power, cooling and total cost of ownership for [Section 22.8](#sec_lm_energy_cost).
- [Latency Numbers Every Programmer Should Know](https://gist.github.com/jboner/2841832) is a famous list and an old one. Read it beside the tiers that [Section 22.4](#sec_lm_memory_tiers) measures, as a record of how far the numbers have moved, and never as a source for current ones.

## Accelerator Design <a id="sec_lm_accelerator_design" name="sec_lm_accelerator_design"></a>

Sooner or later every practitioner is handed two datasheets and asked which
chip to rent. [Section 13.2](19_chapter_computational-performance.md#sec_hardware) prepared us for one kind of answer. It
described a GPU by its peak arithmetic rate $P$, its memory bandwidth $\beta$
and its memory capacity $C$. It also explained why the first has outrun the
second: arithmetic units fill the area of a die, while the wires that carry
bytes must leave through its edge. Its table, [Table: Four widely deployed GPUs](19_chapter_computational-performance.md#tab_gpu_specs), held
four GPUs. The parts on offer today are more varied than that. There are
data-center GPUs with stacked memory, consumer cards, chips that cloud
providers design for their own racks, chips with no external memory at all,
and one processor the size of a whole wafer. Every datasheet prints its
largest number in the largest type, and it is rarely the same number twice.

Let us make the question concrete. We want Qwen3-8B, an open model with 8
billion parameters, to write text for one user, one token at a time. Three
parts are on the table: a data-center GPU, a consumer graphics card, and a
chip that keeps all of its memory on the die. The first has nearly five times
the FLOP/s of the second, and the page that describes the third states no
FLOP/s figure at all. Which one writes fastest?

This section's answer is that a chip is a budget. Its designer has a
fixed die area, a fixed number of watts and a fixed length of package edge,
and each number on the datasheet records how much of the budget went where.
Three ratios of datasheet numbers summarize the spending, and they say what
a part is good for before anyone runs a program on it. We compute them for
eighteen parts and draw them in one plane. Then we do what no datasheet can
do for us: we take one chip and measure whether it delivers what its
datasheet says.

<a id="accelerator-design-imports" name="accelerator-design-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="accelerator-design-extras" name="accelerator-design-extras"></a>

```python
%%tab pytorch
import pandas as pd
```

The table behind this section is a data file with one row per chip. Every
row carries the page it was transcribed from and the date we read it, because
datasheets change and announced parts ship with other numbers. Where a
vendor states nothing, the cell is empty. We do not estimate.

<a id="accelerator-design-chip-specs" name="accelerator-design-chip-specs"></a>

```python
%%tab pytorch
def chip_specs():  #@save
    """The accelerator table, one row per chip (indexed by name): memory
    (GB, TB/s), on-chip SRAM (MB), dense peaks (TFLOP/s) in 16, 8 and 4
    bits, power (W), scale-up and scale-out bandwidth (GB/s), each row with
    its source and retrieval date. NaN where the vendor states nothing."""
    df = d2l._hw_static('hw-chip-specs').set_index('chip')
    d2l._check_specs(df)  # sources, dates, and the book's four rows
    return df
```

The next cell takes three rows. The H100 is a data-center GPU with stacks of
*high-bandwidth memory* (HBM) inside its package. The RTX 5090 is a consumer
card whose GDDR memory is soldered to the circuit board around the GPU. The
third is the LPU of Groq (the vendor's "language processing unit"), which
has 230 MB of SRAM on the die and no external memory.

Decoding for one user reads every weight once per token, so by the
single-stream bound of [Workloads on the Roofline](19_chapter_computational-performance.md#subsec_hw-two-workloads) a token takes at
least $W / \beta$, where $W$ is the size of the weights in bytes.
`hw_config` fetches the model's configuration without its weights, and
`config_memory` of [Memory and Speed](24_chapter_lm-01-pretrained.md#subsec_lm_hf_memory) turns it into bytes. The
column "chips, at least" is the smallest number of chips whose memory holds
the weights. Ignore the "sweep" column for now. It gets a subsection of its
own.

<a id="accelerator-design-three-chips" name="accelerator-design-three-chips"></a>

```python
%%tab pytorch
specs = d2l.chip_specs()
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
W_8b = d2l.config_memory(cfg_8b, 1, 1)['weights']  # bytes in bf16
three = specs.loc[['H100 SXM', 'RTX 5090', 'Groq LPU'],
                  ['mem_type', 'mem_gb', 'mem_bw_tbs', 'p16_tflops']].copy()
three['step_ms'] = W_8b / 1e9 / three.mem_bw_tbs  # GB / (TB/s) = ms
three['sweep_ms'] = three.mem_gb / three.mem_bw_tbs
three['chips'] = np.ceil(W_8b / (three.mem_gb * 1e9)).astype(int)
print(f'Qwen3-8B weights in bf16: W = {W_8b / 1e9:.1f} GB')
d2l.show_table(three, headers={
    'mem_type': 'memory', 'mem_gb': 'GB', 'mem_bw_tbs': 'TB/s',
    'p16_tflops': 'TFLOP/s', 'step_ms': 'W/beta (ms)',
    'sweep_ms': 'sweep (ms)', 'chips': 'chips, at least'})
```

In bf16 the weights of Qwen3-8B occupy 16.4 GB. The H100 needs at least 4.9
ms per token and the RTX 5090 at least 9.1 ms. Nearly five times the
arithmetic gives less than twice the decoding rate, because the rate follows
the bandwidth column, 3.35 against 1.79 TB/s, and the FLOP/s column never
enters. The third row has nothing under TFLOP/s and by far the shortest
time, 0.2 ms. It comes with a condition. One chip holds 230 MB, so the
weights need at least 72 chips, and a token passes through all of them in
turn: each chip reads its share in about 3 microseconds, and 72 such stages
take 0.2 ms. All of these are bounds computed from quoted datasheet values,
and nobody measured them. They are enough to show that three designers spent
their budgets in three ways, and that one column of a datasheet will not
tell us how.

### The Budget of a Chip <a id="subsec_lm_hw_budget" name="subsec_lm_hw_budget"></a>

[Compute and Memory Bandwidth](19_chapter_computational-performance.md#subsec_hw-shoreline) argued that arithmetic units fill the area of a
die while wires leave through its perimeter, the *shoreline*, so doubling
the side of a die quadruples its compute and only doubles its bandwidth.
That argument treats the die as a square with two properties. Its designer
sees three budgets, and each of them is spent on several things.

The first budget is area. Lithography exposes one field of about 858
$\textrm{mm}^2$ at a time, the reticle limit, and a die made the usual way
is no larger. (The one exception in our table is the Cerebras wafer, which
joins many exposed fields by wires across their borders.) Inside the field
the designer places four kinds of circuit: the matrix units that
produce the FLOP/s, which on a GPU are the tensor cores; on-chip memory
built from SRAM, which holds the registers and the caches; the memory
controllers and the *PHYs*, the analog circuits that drive wires off the
chip; and control logic. Their areas add up to at most one reticle:

$$
A_\textrm{matrix} + A_\textrm{SRAM} + A_\textrm{PHY} + A_\textrm{control}
\\;\le\\; A_\textrm{reticle} \approx 858\ \textrm{mm}^2.
$$

<p align="right">(22.1.1)</p>

<a id="eq_lm_hw_areabudget" name="eq_lm_hw_areabudget"></a>

The inequality is trivial and its consequence is not: every square
millimeter of cache is one that computes nothing. Vendors do not publish how
they divide the area, so the datasheet shows only the outcome. GPU designers
keep the SRAM small. The RTX 4090 has 88 MB of cache, a 72 MB L2 cache plus
128 KB in each of its 128 *streaming multiprocessors* (SMs, the blocks of
arithmetic units of [The GPU](19_chapter_computational-performance.md#subsec_hw-gpu)), next to 24 GB of memory. The
H100 has 83 MB next to 80 GB, about a thousandth. The measurements of this
section show what those few megabytes are worth. A chip at the other extreme
spends most of its area on SRAM and has no other memory.

The second budget is power. A datasheet states the watts a chip may draw,
from 250 W for the A100 card in our table to 1,400 W for the B300, and a
rack can deliver and cool only so many of them. The watts are spent on the
same four kinds of circuit, and not evenly: by the figures of
[Energy per Operation](19_chapter_computational-performance.md#subsec_hw-energy), reading 64 bits from off-chip memory takes about
as much energy as 500 multiplications. How many bytes a design moves per
FLOP therefore decides where its watts go. A chip that reaches its limit has
one remedy, which is to lower its clock. We shall catch our own card doing
so.

The third budget is the edge. Memory and links attach along the perimeter of
the package. Each stack of HBM needs its stretch of edge next to the die,
and so does each group of *SerDes* lanes, the fast serial transmitters
behind NVLink, PCIe and Ethernet. The edge caps the number of memory stacks
and of lanes, and with them the bandwidth to memory and to other chips. Of
the three budgets it is the one that improves most slowly, because the
solder bumps that join a die to its package shrink far more slowly than
transistors do. Designers enlarge it by putting several dies into one
package: the B200 joins two reticle-sized dies, and its eight HBM stacks sit
along the doubled edge.

<!-- Figure slot: fig_lm_hw_chip_budget: a stylized floorplan with the three
budgets annotated (area split among matrix units, SRAM, PHYs and control;
power; package edge with HBM stacks and SerDes lanes); fractions
illustrative. -->

#### HBM, GDDR, LPDDR and SRAM <a id="subsec_lm_hw_memmenu" name="subsec_lm_hw_memmenu"></a>

What to attach to the edge is a choice among a few kinds of memory.
[Table: Kinds of memory an accelerator can use, with the values of the chips…](#tab_lm_hw_memmenu) lists them, with the DDR memory of a host for
comparison. None of them is best at everything. Each exists because it is
best at one thing.

Kinds of memory an accelerator can use, with the values of the chips in our table (retrieved November 2026) and of [The Memory Hierarchy](19_chapter_computational-performance.md#subsec_hw-bytes). A dash means that the page we read states no figure. Cost per GB is a rank, 1 the most expensive.

<a id="tab_lm_hw_memmenu" name="tab_lm_hw_memmenu"></a>

| memory | interface | bandwidth | capacity | cost per GB | what it is best at |
|---|---|---|---|---|---|
| SRAM on the die | no package wires | 80 TB/s per chip (Groq LPU) | 0.23 GB per chip; 44 GB on a wafer | 1 | bandwidth without an edge |
| HBM | 1,024 wires per stack up to HBM3e, 2,048 in HBM4 | 0.7–1 TB/s per stack (H100, B200); 1.6–23 TB/s per chip | 40–432 GB per chip | 2 | bandwidth per millimeter of edge |
| GDDR | 384 wires at 21 Gb/s (RTX 4090) | 1.0–1.8 TB/s per card | 24–32 GB per card; 128 GB announced | 3 | bandwidth from ordinary packages on a circuit board |
| LPDDR | — | up to 1 TB/s for a pair of server CPUs | — | 4 | capacity and bandwidth per watt |
| DDR | — | about 0.5 TB/s per CPU socket | hundreds of GB per socket | 5 | capacity per dollar, in replaceable modules |

HBM is the expensive way to turn edge into bandwidth, and the number of
stacks that fit along the edge caps both its bandwidth and its capacity.
GDDR reaches 1 TB/s from memory chips in ordinary packages, which is how a
consumer card affords it. The two cards in our table carry 24 and 32 GB.
The one GDDR part announced with more, Rubin CPX with 128 GB, states no
bandwidth yet. LPDDR, the low-power memory of phones that has moved into
servers, holds and moves bytes on fewer watts than DDR, which suits a part
that must hold much and move little. SRAM on the die has no wires to count:
its bandwidth is whatever the logic around it can absorb, and its capacity
is whatever area is left.

The HBM row can be checked with the rule of [The Memory Hierarchy](19_chapter_computational-performance.md#subsec_hw-bytes), that
bandwidth is the number of wires times the rate per wire. In the generations
up to HBM3e, a stack talks to the processor over 1,024 data wires, and HBM4
doubles that number. Dividing a chip's memory bandwidth by its number of
stacks and by 1,024 therefore gives the rate of one wire. The H100 uses
five stacks of HBM3 and the B200 eight of HBM3e.

<a id="accelerator-design-hbm-stack" name="accelerator-design-hbm-stack"></a>

```python
%%tab pytorch
stack_bits = 1024  # HBM interface width per stack (JEDEC)
stacks = {'H100 SXM': 5, 'B200': 8}
for chip, n_stacks in stacks.items():
    beta = specs.loc[chip, 'mem_bw_tbs']  # TB/s
    rate = beta * 1e12 * 8 / (n_stacks * stack_bits) / 1e9  # Gb/s per pin
    print(f'{chip} ({specs.loc[chip, "mem_type"]}): {beta:.2f} TB/s over '
          f'{n_stacks} stacks x {stack_bits:,} pins = {rate:.1f} Gb/s per pin')
```

A wire of the H100's memory (a pin, in the output) carries 5.2 Gb/s and a
wire of the B200's 7.8 Gb/s. Compare the 21 Gb/s on each wire of the RTX
4090's GDDR: HBM does not win by fast wires. Its wires are a quarter as fast
as those of a graphics card, and there are thirteen times as many of them,
5,120 against 384. From the H100 to the B200 the bandwidth grew 2.4 times, a
factor of 1.6 from the number of stacks and 1.5 from the rate per wire. The
first factor needed the edge of a second die. This is the shoreline argument
in numbers.

### Five Numbers and Three Ratios <a id="subsec_lm_hw_ratios" name="subsec_lm_hw_ratios"></a>

With the budgets in mind, a datasheet shrinks to five numbers. Three we
know: the peak rate $P$ (there is one per number format, and we use the
dense 16-bit rate unless we say otherwise), the memory bandwidth $\beta$ and
the capacity $C$. The other two describe links. The *scale-up* bandwidth is
the rate at which a chip exchanges bytes with the chips it is wired to
directly, over NVLink for example. The *scale-out* bandwidth is the chip's
share of the network interface that connects its server to the rest of a
cluster. The numbers themselves grow with every generation and say little
about a design. Their ratios say what the design favors, and three of them
matter.

The *ridge point* $R = P / \beta$, in FLOP per byte, is the arithmetic a
chip can do in the time it reads one byte ([Section 13.1](19_chapter_computational-performance.md#sec_perf_model) wrote it
$I^\ast$). An operation must do at least $R$ FLOPs with every byte it moves, or
the arithmetic units wait for memory. The ridge point is 164 FLOP/byte on
the RTX 4090 and 295 on the H100.

The *sweep time* $C / \beta$ is the time to read all of memory once.
Gigabytes divided by terabytes per second are milliseconds: 24 GB at 1.008
TB/s give 23.8 ms on the RTX 4090. (A vendor's gigabyte is usually a binary
one, which makes such a time a few percent short. No conclusion below
depends on it.)

The *link bytes per FLOP*, a link's bandwidth divided by $P$, say how much a
chip can tell its neighbors about what it has computed. There is one such
ratio for each kind of link. Take the scale-up link of the H100. Its NVLink
moves 450 GB/s in each direction against 989 TFLOP/s, one byte sent for
every 2,200 FLOPs, while the chip reads a byte of its own memory for every
295. An H100 reads seven bytes of its own memory in the time it sends one to
a neighbor. The ratio returns when this chapter splits a model across chips.

Three habits of datasheets need care when these ratios are computed. The
first concerns $P$. Several vendors print a rate "with sparsity" that is
twice the dense rate and assumes that half of the weights have been pruned
to zero. Our table holds *dense* rates only, and mixing the two is the
commonest error in reading a datasheet. The second concerns links. Vendors
state a link as the sum of both directions, so the 900 GB/s printed for the
H100 is 450 GB/s each way. Our table stores what the vendor prints, while
[Table: Four widely deployed GPUs](19_chapter_computational-performance.md#tab_gpu_specs) counts one direction. The third concerns $\beta$.
The memory bandwidth of a part with several dies is the sum over the dies:
each die reads its own stacks at its share of that rate, and its neighbor's
only through the link between the dies.

`derive_ratios` adds the ratios to the table, together with the on-chip SRAM
as a fraction of memory, which we used above. It divides the link figures as
the vendor prints them, so for the H100 its scale-up ratio is twice the one
we just computed by hand.

<a id="accelerator-design-derive-ratios" name="accelerator-design-derive-ratios"></a>

```python
%%tab pytorch
def derive_ratios(df):  #@save
    """Add the design ratios to a chip table: the ridge point (FLOP/byte,
    dense 16-bit), the sweep time C / beta (ms), the scale-out and
    scale-up bytes per FLOP, and on-chip SRAM as a fraction of memory."""
    out = df.copy()
    out['ridge16'] = df.p16_tflops / df.mem_bw_tbs  # TFLOP/s over TB/s
    out['sweep_ms'] = df.mem_gb / df.mem_bw_tbs
    flops = df.p16_tflops * 1e12
    out['net_bytes_per_flop'] = df.scaleout_gbs * 1e9 / flops
    out['scaleup_bytes_per_flop'] = df.scaleup_gbs * 1e9 / flops
    out['hbm_fraction_sram'] = df.sram_mb / (1000 * df.mem_gb)
    return out
```

#### The Design Plane <a id="subsec_lm_hw_plane" name="subsec_lm_hw_plane"></a>

Two of the ratios make a map. The next cell places every chip by its sweep
time (horizontal) and its ridge point (vertical); the area of a marker is the
chip's memory capacity. A chip whose vendor states no dense 16-bit rate has
no ridge point and goes to the strip below the plane, by sweep time alone.

<a id="accelerator-design-ratios-plane" name="accelerator-design-ratios-plane"></a>

```python
%%tab pytorch
ratios = d2l.derive_ratios(specs)
d2l.plot_chip_plane(ratios)
```

Start with the main panel. Height says how much arithmetic a chip has for
each byte it can read. Parts near the top are built for work that does
hundreds of FLOPs with every byte: the H100 sits at 295 FLOP/byte, the TPU
v7 and the MI355X at 313. Lowest are the RTX 5090 at 117, the A100 with 80
GB at 153 and the RTX 4090 at 164. Left means a short sweep. Training wants
the top of the plane and a large marker, since each weight meets thousands
of tokens and the optimizer's state must fit. Prefill wants the top and
cares less about the marker. Decoding wants the left edge, for a reason that
the next subsection derives.

Now look at the scale of the horizontal axis. Every part with off-chip
memory lies between 15 and 39 ms, although the capacities differ by more
than a factor of ten. [Workloads on the Roofline](19_chapter_computational-performance.md#subsec_hw-two-workloads) found sweep times
near 20 ms for four GPUs. Across four vendors and six years of parts the
sweep time stays within a factor of three. Then look at the strip. It holds
two HBM parts whose vendors state no 16-bit rate, the MI455X and Trainium3,
and beside them the two SRAM-only parts, which sweep their memory in two to
three microseconds. On the strip's logarithmic axis these two sit four
orders of magnitude to the left of everything else, and no part with
off-chip memory comes anywhere near them. One part is missing altogether:
Rubin CPX states neither a bandwidth nor a 16-bit rate yet, so it has
neither coordinate.

Nothing in this plot was measured. Where a chip sits is a fact about its
datasheet, and it would be the same if the chip had never been powered on.

#### The Sweep-Time Floor <a id="subsec_lm_hw_sweep_floor" name="subsec_lm_hw_sweep_floor"></a>

Why should decoding care about the sweep time?
[Workloads on the Roofline](19_chapter_computational-performance.md#subsec_hw-two-workloads) answered for one stream: if the weights
fill the card, each token reads $C$ bytes and takes $C / \beta$. One stream
on a full card is a rare way to run a GPU, though. A server batches many
users, each with a cache of its own. Does batching escape the bound?

Let us count the bytes of one decode step that serves $b$ sequences of $L$
tokens each. The step reads the weights once, $W$ bytes, whatever the batch.
For each sequence it also reads that sequence's key–value cache of
$L k_\textrm{KV}$ bytes, where $k_\textrm{KV}$ is the cache that one token
leaves behind. Qwen3-8B stores a key and a value for 8 heads of width 128 in
each of its 36 layers, so in bf16 it leaves
$k_\textrm{KV} = 2 \cdot 36 \cdot 8 \cdot 128 \cdot 2$ bytes, or 144 KiB. The
step cannot finish before these bytes have been read, so it takes at least

$$
t_\textrm{step} \\;\ge\\; \frac{W + b L k_\textrm{KV}}{\beta}.
$$

The numerator is also what the step keeps in memory, so it cannot exceed
$C$. Now an operator adds sequences for as long as they fit, because every
added sequence yields tokens. When the card is full,
$W + b L k_\textrm{KV} = C$ and

$$
t_\textrm{step} \\;\ge\\; \frac{C}{\beta}.
$$

<p align="right">(22.1.2)</p>

<a id="eq_lm_hw_sweep_floor" name="eq_lm_hw_sweep_floor"></a>

The model, the batch and the context length have all dropped out. A full
card completes at most one step per sweep, whatever it is full of. In plain
decoding a step yields one token for each sequence, so a full card gives
each user at most one token per sweep. Batching is how a card gets full, so
it leads to the bound and not around it.

Take the A100 PCIe card with 40 GB at 1.555 TB/s. Its sweep takes
$40 / 1.555 = 25.7$ ms, so no model that fills this card and decodes one
token per step gives a user more than 39 tokens per second.

The bound has a consequence that surprises at first. Compressing the weights
does not lower the floor of a full card. Weights of half the size leave room
for more sequences, the operator adds them, and the step reads $C$ bytes as
before. Compression serves more users. It serves each of them faster only
while memory is left empty.

Can more cards help? Under *tensor parallelism*, $c$ chips each hold one
slice of every weight matrix and work on the same token at once. Together
they hold $cC$ bytes and read them at $c\beta$, and
$cC / (c\beta) = C / \beta$. Eight A100s sweep eight times the memory at
eight times the bandwidth and arrive at the same 26 ms. More chips serve more
users or a larger model. Once they are full, they serve no user faster. The
floor belongs to the design of the chip, and only three things lower it: a
chip with a shorter sweep, memory that is left empty, or a model that does
not read all of its weights in every step, such as the mixture of experts
of exercise [The floor of a mixture of experts](#ex_lm_hw_accel-moe-floor). A fourth remedy leaves the
floor where it is and gets more out of each step: a step that checks several
drafted tokens at once can hand a user several tokens per sweep. This is the
idea of speculative decoding ([Speculative Decoding](24_chapter_lm-12-inference.md#sec_lm_speculative)).

`sweep_floor` computes the bound for a table of chips. A server leaves
headroom for activations and for the allocator, so the function fills only a
fraction $\mu = 0.9$ of memory. It finds the largest batch $b_\textrm{max}$
of $L$-token sequences that fits beside the weights, the step time at that
batch, and the token rate per user that the step time allows.

<a id="accelerator-design-sweep-floor-def" name="accelerator-design-sweep-floor-def"></a>

```python
%%tab pytorch
def sweep_floor(specs, cfg, L, mem_util=0.9):  #@save
    """The decode floor of a model that fills each chip: the largest batch
    b_max of sequences of L tokens whose weights W and KV cache fit
    mem_util of memory, the step time (W + b_max L k_KV) / beta that every
    step at that batch needs (ms), and the per-user token rate it allows."""
    mem = d2l.config_memory(cfg, L, 1)
    W, kv = mem['weights'], mem['kv_cache']  # bytes; KV of one sequence
    C, beta = specs.mem_gb * 1e9, specs.mem_bw_tbs * 1e12
    b_max = np.floor((mem_util * C - W) / kv)
    b_max = b_max.where(b_max >= 1)  # NaN: the weights alone do not fit
    floor_ms = (W + b_max * kv) / beta * 1e3
    return pd.DataFrame({'sweep_ms': C / beta * 1e3, 'b_max': b_max,
                         'floor_ms': floor_ms, 'user_tps_max': 1e3 / floor_ms})
```

We run it for Qwen3-8B with 8,192 tokens of context on the fifteen chips
that have off-chip memory and state a bandwidth. One such sequence has 1.2
GB of cache, five times the memory of a Groq chip, so the SRAM-only parts
need a different calculation, which follows the table. With $\mu = 0.9$ the
printed floor is about nine tenths of the sweep time: expect 23 ms for the
A100 PCIe card where the full card gave 25.7.

<a id="accelerator-design-sweep-floor" name="accelerator-design-sweep-floor"></a>

```python
%%tab pytorch
L = 8192  # tokens per sequence
off_chip = specs[specs.mem_type != 'SRAM']
floor = d2l.sweep_floor(off_chip, cfg_8b, L).dropna()
d2l.show_table(floor.sort_values('floor_ms'), digits={'b_max': 0}, headers={
    'sweep_ms': 'sweep (ms)', 'b_max': 'b_max', 'floor_ms': 'floor (ms)',
    'user_tps_max': 'tokens/s per user'})
```

The chips differ by a factor of almost eighty in how many users they serve
and by less than three in how fast they serve each of them. The batch that
fits runs from 4 sequences on the RTX 4090 to 308 on the MI455X. The floors
run from 13.5 to 35 ms, which is 28 to 74 tokens per second for each user.
The reason is in the table itself. From the A100 of 2020 to the Rubin GPU of
2026, designers added bandwidth roughly in step with capacity, so the
quotient of the two stayed where it was. Where they did not, the floor
moved. The two A100 rows share a die. The 80 GB card has twice the memory
and 1.3 times the bandwidth of the 40 GB card, and its floor is half again
as high: by this bound, the larger card is the slower one for each user.

Forty tokens per second is faster than anyone reads. It is slow for a model
that reasons for 10,000 tokens before it answers, whose user waits four
minutes.

An SRAM-only chip makes the opposite choice. Its sweep takes microseconds
and its difficulty is capacity: the model has to be cut into pieces the size
of a chip. Let a chip have $S_c$ bytes of SRAM, of which a fraction $\eta$
can hold weights while the rest holds activations and buffers. A model of
$W$ bytes then occupies $N_c = \lceil W / (\eta S_c) \rceil$ chips. A token
passes through them in turn, and if it spends a time $t_\textrm{stage}$ in
each, it costs $N_c\\, t_\textrm{stage}$ chip-seconds, which a rental price
turns into dollars. We take $\eta = 0.8$. It is our assumption and not a
vendor's figure, and the cell prints it.

<a id="accelerator-design-sram-chips-def" name="accelerator-design-sram-chips-def"></a>

```python
%%tab pytorch
def sram_chips_needed(model_bytes, sram_bytes, eta=0.8):  #@save
    """Chips of sram_bytes each that hold model_bytes when a fraction eta
    of every chip is usable (the rest holds activations and buffers)."""
    return math.ceil(model_bytes / (eta * sram_bytes))
```

We count chips for Qwen3-8B and for a dense 70B configuration: layers of
Qwen3's design with the dimensions of Llama 3 70B (80 layers of width
8,192), 70.6 billion parameters in all.

<a id="accelerator-design-sram-chips" name="accelerator-design-sram-chips"></a>

```python
%%tab pytorch
eta = 0.8  # usable fraction of each chip's SRAM
W_70b = d2l.config_memory(d2l.HW_SHAPES['dense-70b'], 1, 1)['weights']
for chip in ('Groq LPU', 'Cerebras WSE-3'):
    S_c = specs.loc[chip, 'mem_gb'] * 1e9
    for model, W in (('Qwen3-8B', W_8b), ('dense 70B', W_70b)):
        N_c = d2l.sram_chips_needed(W, S_c, eta)
        print(f'{model} ({W / 1e9:.0f} GB) on {chip} ({S_c / 1e9:g} GB '
              f'each, eta {eta}): {N_c} chip{"s" if N_c > 1 else ""}')
```

Qwen3-8B occupies 90 chips of the Groq kind and the 70B configuration 767.
The 90 exceed the 72 of the opening because only $\eta = 0.8$ of each chip
holds weights. The wafer holds the first model on one chip and the second on
five. So the microsecond sweep comes with a long parts list: 767 chips, and
the links between them, for a model whose weights fit the memory of one
B200. The design gives up capacity per chip, of which GPUs have most, to get
bandwidth, of which they have least. GPU vendors have noticed. In December
2025 NVIDIA took a non-exclusive license to Groq's inference technology.
And He et al. (2025) show what it takes to lay out a language
model on a wafer.

### Measurements of One Chip <a id="subsec_lm_hw_measure" name="subsec_lm_hw_measure"></a>

Everything so far came from datasheets. A datasheet is the vendor's
statement of the best case, and a chip in a server runs at whatever clock,
temperature and power limit it finds there. So we measure. The object is one
card of *the box*, as this chapter calls the machine this book is built on:
four RTX 4090 cards in one PCIe server ([Figure: Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in…](19_chapter_computational-performance.md#fig_pcie_topology)). We
climb the memory hierarchy of [The Memory Hierarchy](19_chapter_computational-performance.md#subsec_hw-bytes) level by level, then
the number formats, and compare each result with its datasheet figure.
Microbenchmarks of this kind are an established way to dissect a GPU
(Abdelkhalik et al., 2022; Luo et al., 2024). Ours are small
enough to run in a notebook.

A measurement is as good as its protocol, and ours is the same in every
section of this chapter, so we state it once. A kernel is warmed up and then
timed on the GPU at least five times, and we keep the median. Each series of
measurements runs in three separate processes. The number we report is the
median of the three medians, and the spread between the processes is the
noise that a difference between two rows must exceed before we call it one.

The tables and plots below show such a *recorded run* on the box. When you
execute a cell, it measures a few points again on your GPU and prints them
in one line, the *live check*: on an RTX 4090 as the largest difference from
the recorded run, on any other GPU as your values. We rest no claim about
the hardware on that line, but it teaches caution. In this section it reads
up to 8% on the very card of the recorded run, on another day, and another
RTX 4090 in the box answers about 10% more slowly from its L2 cache at the
same clocks. Cards of one model are not copies of each other, and a card is
not a copy of itself from one day to the next. The spread between processes
tells us which rows of one run differ. It does not promise the second digit
to a reader who repeats the run.

Finally, we do not fix the card's clock. The card chooses its own under each
load, so every rate is recorded together with the clock and the power at
which it was measured.

First the object itself. `env_fingerprint` collects what identifies the card
and its software. Every measured point is written to a log together with
this record.

<a id="accelerator-design-fingerprint" name="accelerator-design-fingerprint"></a>

```python
%%tab pytorch
env = d2l.env_fingerprint()
d2l.show_env(env)
```

Two lines matter later. The power limit of 450 W is a setting: it can be
moved between 150 and 510 W. And the highest clock the card may choose, 3.12
GHz, lies well above the 2.52 GHz at which [The GPU](19_chapter_computational-performance.md#subsec_hw-gpu) computed
the datasheet peaks. Which clock the card does choose depends on the load,
as we shall see. The PCIe line shows the link to the host idling at its
slowest generation. Nothing in this section uses that link.

#### Memory Bandwidth <a id="memory-bandwidth" name="memory-bandwidth"></a>

We begin with memory. Two kernels stream an array of fp32 numbers: a read
sums it, and a copy writes it to a second array. The copy moves every byte
twice, once in and once out, and we count both. Quoted bandwidths differ by
a factor of two when this is left unsaid. We vary the *working set*, the
size of the array, from 256 KiB to 4 GiB, because [Section 13.1](19_chapter_computational-performance.md#sec_perf_model)
warned that operands small enough for the L2 cache can exceed $\beta$. On
this card the L2 cache has 72 MB (72 MiB, by the card's own report). By how
much such operands exceed $\beta$ is the question. The curve of rate against
working set has one step for each level of the memory hierarchy, and we call
it the *bandwidth ladder*.

Small working sets need one precaution. Launching a kernel takes a few
microseconds, in which this card could have read megabytes, so a single pass
over 256 KiB would time the launch. The read kernel therefore passes over a
small array many times within one launch, at least 256 MiB in all. The copy
is replayed from a *CUDA graph*, a recorded sequence of kernels that runs
without returning to Python between them.

<a id="accelerator-design-copy-bench" name="accelerator-design-copy-bench"></a>

```python
%%tab pytorch
def hw_copy_bench(nbytes, kind='copy', repeats=20, graph=True):  #@save
    """Bandwidth (GB/s) of streaming nbytes of fp32 on the GPU: 'read'
    reads them `passes` times in one kernel (passes x nbytes moved), 'copy'
    copies them once (2 nbytes: read + write). Returns gbs, ms per call
    (median of repeats) and its MAD."""
    x = torch.empty(nbytes // 4, device='cuda').uniform_()
    if kind == 'read':
        passes = max(1, 2**28 // nbytes)  # at least 256 MiB per kernel
        fn, moved = (lambda: d2l.read_passes(x, passes)), passes * nbytes
    else:
        y = torch.empty_like(x)
        fn, moved = (lambda: y.copy_(x)), 2 * nbytes
    ms, mad = d2l._hw_stats(d2l._hw_time(fn, repeats, graph))
    return dict(gbs=moved / ms / 1e6, ms=ms, mad=mad)
```

`hw_bandwidth_ladder` runs this function over the working sets, and
`plot_ladder` draws the rates with the datasheet line. Expect a plateau just
below 1,008 GB/s on the right and something faster on the left.

<a id="accelerator-design-ladder" name="accelerator-design-ladder"></a>

```python
%%tab pytorch
ladder = d2l.hw_bandwidth_ladder(sizes=2**np.arange(18, 33),
                                 kinds=('read', 'copy'))
d2l.plot_ladder(ladder, specs,
                reference=d2l.hw_campaign_log('a100-microbench'))
```

Above 1 GiB the read delivers 950 GB/s, 94% of the 1,008 GB/s on the
datasheet, and the copy 920 GB/s with reads and writes both counted. For
streaming, the datasheet is right to within a few percent.

The left half of the plot is what the datasheet does not mention. For
working sets from 4 to 64 MiB the read runs at 5,000 GB/s, five times the
rate of DRAM: after the first pass the array lives in the L2 cache, and the
wires to memory are idle. (The printed line averages over 4 to 36 MiB, the
sizes that fit into half of the cache.) The cliff comes where the array
stops fitting, between 64 and 128 MiB for the read. The copy falls one step
earlier, because it needs its source and its destination in the cache
together.

Below 4 MiB both curves fall again, for different reasons. Every copy is a
kernel of its own with a fixed cost, which a small copy cannot hide. The
read pays for its launch once, but to keep all SMs busy on a small array our
kernel gives each of them a smaller block, and fewer loads are then underway
at any moment. When we measure latency below, we shall see that the loads
underway are what bandwidth is made of. The left end of the read curve says
more about our kernel than about the cache.

A kernel that keeps its working set below a few tens of MiB sees a card with
five times the bandwidth of its datasheet. Remember this number. The next
section is built on it.

The last line of the output says that the same measurements have not yet
been run on an A100; C-T2 is the code of that planned run. We return to it
at the end of the section.
<!-- campaign: lm-hw-a100-microbench-v1 -->

#### Arithmetic Rate by Number Format <a id="arithmetic-rate-by-number-format" name="arithmetic-rate-by-number-format"></a>

Now the arithmetic. One product of two matrices of 8,192 rows and columns is
about a trillion FLOPs and lies far above the ridge point, so its speed is
the compute roof of the format it runs in. We time it in five formats. fp32
runs on the ordinary arithmetic units. tf32 runs on the tensor cores, with
fp32 numbers in memory and a 10-bit mantissa in the multiplier. bf16 and
fp16 are the two 16-bit formats, and fp8 stores one byte per number.
[The GPU](19_chapter_computational-performance.md#subsec_hw-gpu) derived the datasheet peaks of this card from its
clock: 82.6 TFLOP/s for fp32 and tf32, 165 for the 16-bit formats and 330
for fp8. It called the last figure nominal, because nothing in that chapter
exercised it. Here we exercise it.

fp8 needs one extra step. Its E4M3 format has a sign, 4 exponent bits and 3
mantissa bits, and its largest value is 448. Each matrix is therefore
divided by a scale that puts its largest entry near 448 before it is
rounded, and the product is multiplied by both scales afterwards. We take
the quantizer from [Section 21.3](24_chapter_lm-04-pretraining.md#sec_lm_low_precision) and let `torch._scaled_mm`
apply the scales. Tensor cores for fp8 exist on this card's generation and
on later ones. On an older GPU `hw_matmul_op` refuses the format, and
`hw_dtype_ladder` skips it and records why.

<a id="accelerator-design-matmul-bench" name="accelerator-design-matmul-bench"></a>

```python
%%tab pytorch
def hw_matmul_op(m, n, k, dtype, device='cuda'):  #@save
    """A zero-argument (m x k) @ (k x n) product in a format: 'fp32',
    'tf32' (both FP32 storage), 'bf16', 'fp16', or 'fp8' (E4M3 with
    per-tensor scales through torch._scaled_mm, bf16 output; only on a GPU
    with fp8 tensor cores)."""
    if dtype == 'fp8' and not d2l.has_fp8_cores(device):
        raise ValueError(f'fp8 needs fp8 tensor cores (sm_89 or newer); '
                         f'{d2l.device_name(device)} has none')
    A = torch.randn(m, k, device=device)
    B = torch.randn(n, k, device=device)  # B.T is (k, n), column-major
    if dtype == 'fp8':
        (A8, s_A), (B8, s_B) = (d2l.fp8_quant(X, granularity='tensor')
                                for X in (A, B))
        return lambda: torch._scaled_mm(A8, B8.T, scale_a=s_A, scale_b=s_B,
                                        out_dtype=torch.bfloat16)
    store = {'fp32': torch.float32, 'tf32': torch.float32,
             'bf16': torch.bfloat16, 'fp16': torch.float16}[dtype]
    A, Bt = A.to(store), B.to(store).T
    return lambda: A @ Bt

def hw_matmul_bench(m, n, k, dtype, repeats=20, graph=True):  #@save
    """TFLOP/s of hw_matmul_op (2 m n k FLOPs per product): tflops, ms per
    product (median of repeats) and its MAD."""
    fn = hw_matmul_op(m, n, k, dtype)
    with d2l._hw_tf32(dtype == 'tf32'):
        ms, mad = d2l._hw_stats(d2l._hw_time(fn, repeats, graph))
    return dict(tflops=2 * m * n * k / ms / 1e9, ms=ms, mad=mad)
```

`hw_dtype_ladder` warms the card for a second in each format, times the
product, and records the SM clock and the board power while it runs. Expect
the 16-bit rates near 165 TFLOP/s and fp8 near twice that.

<a id="accelerator-design-dtype-ladder" name="accelerator-design-dtype-ladder"></a>

```python
%%tab pytorch
dtypes = d2l.hw_dtype_ladder(n=8192,
                             formats=('fp32', 'tf32', 'bf16', 'fp16', 'fp8'))
```

bf16 reaches 160 TFLOP/s, 97% of the datasheet, and fp8 reaches 330, 99% of
its figure and twice the bf16 rate. The nominal fp8 number is real. Together
with the read at 94%, these are the results of the section that matter: on
one large operation, this card delivers its datasheet, give or take a few
percent. The spread column says how far to trust a row within this run. The
three processes agree within 1.4% at worst, so a difference of several
percent between two rows is not noise.

Two rows look wrong, tf32 above its datasheet at 106% and fp32 far below at
55%. The clock column explains the first and less than half of the second. A
datasheet peak is a rate at one clock, here 2.52 GHz. The card ran tf32 at
2.73 GHz, a clock at which the datasheet's peak scales to 108%, and it
reached 106%. It ran fp32 at 2.07 GHz, where the peak scales to 82%, and it
reached 55%. The low clock is the power budget at work. In this row the
board drew 464 W, more than in any other and a little above its limit of
450 W, and a card at its limit lowers its clock. A third of what the clock
allows is still missing. The table does not say where it goes, and an
exercise takes up the question. The details can be forgotten. The habit
cannot: a rate without its clock and its power is half a measurement.

The third oddity is only half explained. bf16 and fp16 share one datasheet
peak, yet fp16 is 8 points behind, at 150 against 160 TFLOP/s. A profile
shows that the library chooses a different kernel for fp16 than for bf16 at
this size. In a separate run that alternated the two formats, this kernel
did a little less work per clock cycle and drew more power at the same
clock, and with the clock left free the card held a lower clock for fp16.
Our table shows the same gap, 2.49 against 2.58 GHz, although one pair of
clock readings would not prove it. Together these effects account for about
five of the eight points. We have not measured where the rest goes.

One format is missing from the table. Blackwell cards have tensor cores for
4-bit formats. This card has none, and [Section 21.3](24_chapter_lm-04-pretraining.md#sec_lm_low_precision)
simulates those formats on it. The next cell times a native 4-bit product
where the hardware exists, on a branch that we have not been able to run on
such a card ourselves. On the box it measures nothing and prints two lines
that say so (`sm_89` is the architecture name of this card, `sm_100` and
`sm_120` are those of Blackwell cards).

<a id="accelerator-design-the-format-ladder-1" name="accelerator-design-the-format-ladder-1"></a>

```python
%%tab pytorch
fp4 = d2l.hw_fp4_matmul(n=8192, formats=('nvfp4', 'mxfp4'))
```

#### On-Chip Memory and Latency <a id="on-chip-memory-and-latency" name="on-chip-memory-and-latency"></a>

Two levels of the hierarchy remain, and both are on the chip. The first is
the memory closest to the arithmetic. On this card the L1 cache and the
*shared memory* that a kernel may use as scratch space are one SRAM of 128
KB per SM, which delivers 128 bytes per clock cycle. With 128 SMs and a
clock of 2.6 GHz the card can therefore load at most
$128 \cdot 128 \cdot 2.6 \times 10^9$ bytes per second, or 43 TB/s. We test
the bound with a kernel in which every SM reads a small block over and over.
It is a plain loop and not a tuned kernel.

The second is latency, the time until the first byte arrives. Bandwidth
kernels hide it, because thousands of their loads are in flight at once. To
see it, one thread follows a chain of pointers laid out as a random cycle
through the working set. The address of each load is the result of the one
before, so no two loads overlap, and the time per load is the latency of
whichever level the working set fits in.

<a id="accelerator-design-smem-latency" name="accelerator-design-smem-latency"></a>

```python
%%tab pytorch
smem = d2l.hw_smem_bench()
lat = d2l.hw_latency_bench(sizes=2**np.arange(12, 31))
d2l.plot_latency(lat)
```

L1 delivers 36 TB/s, 86% of the bound and nearly forty times the rate of
DRAM. The latency curve has three levels, with steps near the sizes of the
two caches: 17 ns per load while the chain fits in the L1 cache of one SM,
98 ns while it fits the L2 cache, and 220 ns from DRAM.

Put bandwidth and latency side by side. L2 answers only about twice as fast
as DRAM and delivers five times the bytes. And one thread that waits for each
load before it issues the next receives four bytes every 220 ns from DRAM,
which is 18 megabytes per second, on a card that streams 950 gigabytes per
second. The factor of fifty thousand between the two rates is the loads that
a streaming kernel keeps in flight: 950 GB/s times 220 ns is about 210 KB
underway at any moment, the quantity that [The GPU](19_chapter_computational-performance.md#subsec_hw-gpu) estimated
with Little's law. It is also the likely reason for the left end of the
read curve: a kernel with few loads underway is bound by latency and not by
bandwidth. On a GPU, bandwidth is a property of the card, and latency is
what a program suffers when it cannot issue its loads in advance.

#### Datasheet and Measurement <a id="datasheet-and-measurement" name="datasheet-and-measurement"></a>

The last cell of the recorded run puts every level next to its reference.

<a id="accelerator-design-datasheet-vs-measured" name="accelerator-design-datasheet-vs-measured"></a>

```python
%%tab pytorch
d2l.datasheet_vs_measured(specs.loc['RTX 4090'], ladder, dtypes, smem, fp4)
```

The L2 row has no reference because no vendor publishes one, and the
reference of the L1 row is the bound we computed, as the footnote of the
table says. The datasheet is the design, and the measurement is the
calibration. Where the datasheet has a number, the calibration of this card
came out within a few percent for the stream and for bf16 and fp8, the
formats this part trains and serves in. Where the datasheet is silent, the
measurement found the most: the caches are worth a factor of five and a
factor of forty in bandwidth.

#### The Same Measurements on an A100 <a id="subsec_lm_hw_a100_twin" name="subsec_lm_hw_a100_twin"></a>

The larger experiments of this part are designed for a data-center chip, the
A100 PCIe card with 40 GB, whose row has appeared in the plane and in the
floor table. It differs from the RTX 4090 in each budget: HBM in place of
GDDR, at 1,555 GB/s; 108 SMs; an L2 cache of 40 MB; a limit of 250 W; and no
tensor cores for fp8. We have not yet run this section's measurements on it.
Until we have, the cell below prints the datasheet column alone.
<!-- campaign: lm-hw-a100-microbench-v1 -->

<a id="accelerator-design-a100-twin" name="accelerator-design-a100-twin"></a>

```python
%%tab pytorch
d2l.datasheet_vs_measured(specs.loc['A100 PCIe 40 GB'],
                          d2l.hw_campaign_log('a100-microbench'))
```

Here is what we predict, stated so that the run can prove us wrong. The
streaming read reaches at least 85% of the datasheet, about 1,320 GB/s or
more; the RTX 4090 reached 94% of its own figure. Small working sets are
read at a multiple of that rate, and the plateau ends earlier than on the
RTX 4090, whose read held it up to 64 MiB. Where it ends we predict only
loosely. The A100's L2 cache is divided into two partitions, each serving
the SMs wired to it. If both partitions come to hold the whole array, the
plateau ends near 20 MB, and if each holds its half, near 40. The format
table has no fp8 row and records that the card has no fp8 tensor cores. One
run of this section's microbenchmarks on one A100 PCIe card with 40 GB
settles all three. A read below 85% would send us to the card's clock and to
other processes on the card before we believed it. Until the run exists, no
number of the RTX 4090 stands in for one of the A100.
<!-- campaign: lm-hw-a100-microbench-v1 -->

Whatever the A100 returns, both tables describe the kindest case there is:
one operation on one large array, in a format the hardware likes. One matrix
product reached 97% of the datasheet. Attention is two products with a
softmax between them, and a library that runs them one after the other
writes every score to memory and reads it back. What must a kernel do to
keep the 97%? [Section 22.2](#sec_lm_kernels) takes up the question.

### Summary <a id="summary" name="summary"></a>

A chip is a budget of die area, power and package edge, and its datasheet
records how the budget was spent: area on arithmetic and on-chip SRAM, edge
on memory stacks and link lanes. Three ratios of datasheet numbers place a
part before any program runs on it: the ridge point $P / \beta$, the sweep
time $C / \beta$ and the link bytes per FLOP. The sweep time is a floor on
the time of one decode step of any model that fills the chip, at every batch
size and on any number of chips in tensor parallelism. Across fifteen
chips with off-chip memory this floor stays between 13.5 and 35 ms at 90% of
memory, whereas SRAM-only chips sweep in microseconds and need tens to
hundreds of chips for one model. On one large operation an RTX 4090 delivers
its datasheet to within a few percent: 94% of the bandwidth and 97 to 99% of
the bf16 and fp8 peaks in our recorded run. Its L2 cache serves working sets
of a few tens of MiB at five times the rate of DRAM. The same measurements
on an A100 are a prediction that one run will settle.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_lm_hw_accel-moe-floor" name="ex_lm_hw_accel-moe-floor"></a>**The floor of a mixture of experts.** A mixture-of-experts model has
   shared weights of $W_s$ bytes and $E$ experts of $W_e$ bytes each, of
   which every token uses $K$.
    1. Write the lower bound on the step time of one sequence of $L$ tokens,
       and compare it with $C / \beta$ when $W_s + E W_e$ fills the card.
    1. A batch of $b$ tokens routes each token to $K$ experts uniformly at
       random. Show that the expected number of experts that the step reads
       is $E \bigl(1 - (1 - K/E)^b\bigr)$, and write the step-time bound for
       the batch.
    1. For $E = 128$ and $K = 8$, at which batch size does a step read half
       of the experts? What does this say about the floor of a full card
       that serves many users?

1. <a id="ex_lm_hw_accel-wafer" name="ex_lm_hw_accel-wafer"></a>**A wafer for a large model.** Qwen3-235B-A22B has 235 billion
   parameters, of which a token uses 22 billion.
    1. How many wafers of 44 GB hold it in bf16 at $\eta = 0.8$? How many
       chips of 0.23 GB?
    1. Suppose the time a token spends on a chip is proportional to the
       bytes it reads there. Compare the chip-seconds per token of this
       model with those of a dense model of the same total size.
    1. How many GPUs of 80 GB hold the same weights at $\mu = 0.9$? By the
       previous exercise, why can they serve one user faster than their
       sweep time suggests?

1. <a id="ex_lm_hw_accel-floor-by-hand" name="ex_lm_hw_accel-floor-by-hand"></a>**The floor by hand.** Use $W = 16.4$ GB and $k_\textrm{KV} = 144$ KiB
   for Qwen3-8B.
    1. Find $b_\textrm{max}$ of the RTX 4090 at $L = 8{,}192$ and
       $\mu = 0.9$. Its row prints a floor of 21.0 ms although
       $0.9 \cdot 23.8 = 21.4$ ms. Where do the missing 0.4 ms come from,
       and for which chips of the table is this gap largest?
    1. What is the longest context of a single sequence that an RTX 4090
       holds at $\mu = 0.9$, and what is its step-time bound there?
    1. Quantize the weights to 4 bits. Does the floor of a full RTX 4090
       change? What does change, and what does a user gain who has the card
       to herself?

1. <a id="ex_lm_hw_accel-half-peak" name="ex_lm_hw_accel-half-peak"></a>[code] **The half-peak working set.** [The Memory Hierarchy](19_chapter_computational-performance.md#subsec_hw-bytes) modeled a
   transfer of $n$ bytes as $t(n) = \alpha + n / \beta$, which reaches half
   of the peak bandwidth at $n_{1/2} = \alpha \beta$.
    1. Time `d2l.hw_copy_bench(n, 'copy', graph=False)` for $n$ from 4 KiB
       to 256 MiB on your GPU and fit $\alpha$ and $\beta$ to the sizes
       below the L2 edge. What is $n_{1/2}$?
    1. Repeat with `graph=True`. Which of the two parameters changes, and
       why?
    1. Below which tensor size does an elementwise operation in a framework
       spend more time on its launch than on its bytes?

1. <a id="ex_lm_hw_accel-directions" name="ex_lm_hw_accel-directions"></a>[code] **Both directions.** The column `scaleup_gbs` of
   `d2l.chip_specs()` stores the link bandwidth as the vendor prints it.
    1. Check against [Table: Four widely deployed GPUs](19_chapter_computational-performance.md#tab_gpu_specs) that the figures of the H100
       and B200 rows are sums over both directions, and compute the link
       bytes per FLOP of both chips for one direction.
    1. Under tensor parallelism the chips add their partial results at least
       once in every layer. For each sequence in a decode step, a chip then
       sends a vector of the model's width, 4,096 numbers in bf16 for
       Qwen3-8B. Estimate the bytes that one chip sends in one step for one
       sequence, and compare them with the bytes it reads from memory. Is
       such a step limited by the bandwidth of the link? What else about a
       link could limit it?
    1. For which rows of the table can you not decide from the source page
       whether the figure is a sum over both directions?

1. <a id="ex_lm_hw_accel-clock" name="ex_lm_hw_accel-clock"></a>**Rates at the datasheet's clock.** The format table prints the SM clock
   at which each product ran, and the datasheet peaks assume 2.52 GHz.
    1. The text scaled the datasheet peaks of tf32 and fp32 to the clocks
       of their rows. Do the same for bf16, fp16 and fp8 and recompute the
       fractions. Which gaps shrink and which grow, and what happens to the
       gap between bf16 and fp16?
    1. For fp32, a third of what the clock allows is still missing. Propose
       a measurement that tells a kernel that leaves arithmetic units idle
       from one that waits for memory.
    1. Why is it wrong to scale the measured rates to 2.52 GHz and quote
       those instead?

1. <a id="ex_lm_hw_accel-cache" name="ex_lm_hw_accel-cache"></a>[code] **The cache in numbers.**
    1. From the measured rates and latencies, compute the bytes in flight
       that keep DRAM and L2 at their bandwidth, and express both as 4-byte
       loads per SM.
    1. Predict the working set at which a copy leaves the L2 cache of your
       GPU (the `notes` column of the chip table gives the cache sizes of
       the chips it covers), and check the prediction with
       `d2l.hw_copy_bench` at a few sizes on each side.
    1. If your driver lets you read performance counters (ours needs
       administrator rights), run one read pass under Nsight Compute at a
       working set on each side of the edge, and compare the L2 hit rates it
       reports with the two plateaus.

1. <a id="ex_lm_hw_accel-new-chip" name="ex_lm_hw_accel-new-chip"></a>**A chip from after this edition.** Choose an accelerator released after
   November 2026 and add a row for it from its datasheet alone.
    1. Which of the five numbers does the datasheet state, which are dense,
       and which are sums over directions or dies?
    1. Place the chip in the plane and compute its row of the floor table
       for Qwen3-8B.
    1. Which budget did its designers spend differently from the part it
       replaces, and for which workload?

## Kernels, Tiles and Fusion <a id="sec_lm_kernels" name="sec_lm_kernels"></a>

The fastest code in this book so far was written by somebody else. In
[Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale) we derived the blockwise online softmax,
wrote it as a Python loop over chunks of keys, and then timed the
framework's fused FlashAttention kernel against our loop without opening it.
In [Section 13.3](19_chapter_computational-performance.md#sec_compilation) we watched a compiler merge a chain of
elementwise operations into one kernel, and read that tiled kernels such as
FlashAttention are still written by hand. The previous section gave us a
reason to look inside at last. One large matrix product, it found, runs at
97% of the rate on the card's datasheet. Attention is two matrix products
with a softmax between them. Does it keep the 97%? And what does code that
keeps it look like?

Let us take one attention layer of the reference model of
[Section 21.2](24_chapter_lm-04-pretraining.md#sec_lm_reference_model), a decoder with 138 million parameters, on
sequences of 4,096 tokens, and compute it three ways: with our loop, with
the same loop handed to `torch.compile`, and with the library's fused
kernel. All three perform the same arithmetic and return the same numbers up
to rounding. They do not take the same time. The slowest takes about 75
times as long as the fastest. The fastest chip in the chip table of the
previous section, NVIDIA's Rubin GPU, is 24 times faster than our consumer
card in 16-bit arithmetic. Three programs on one card differ by three times
as much as those two chips.

The idea that explains the difference is the *tile*. A fast kernel cuts its
operands into tiles small enough to sit in the chip's own memory, and its
speed is set by how much arithmetic each byte takes part in between entering
that memory and leaving it. We compute this quantity for a tile of a matrix
product, where it takes two lines. Then we write two kernels in Triton
(Tillet et al., 2019), a language for kernels embedded in Python:
a normalization layer to learn the language, and the attention kernel
itself, which we race against the library's. At the end we ask how much of
this a compiler does for us.

<a id="kernels-imports" name="kernels-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="kernels-extras" name="kernels-extras"></a>

```python
%%tab pytorch
import pandas as pd
import triton
import triton.language as tl
```

### Three Versions of Attention <a id="subsec_lm_hw_three_ways" name="subsec_lm_hw_three_ways"></a>

We need two attention shapes. The reference model has 18 layers of width
768. Each layer has 12 query heads of dimension 64, and every three of them
share one of 4 key–value heads. This is the grouped-query attention of
[Shrinking the KV Cache](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache-reduction), and we give the model a batch of 8
sequences.

Qwen3-8B, the open model of the previous section, has 32 query heads and 8
key–value heads of dimension 128, and one sequence of it is enough to keep a
card busy. Both shapes run at 4,096 tokens. `attention_shapes` prints them.
Its last two columns count the keys and values of one key–value head, in
bytes and as a fraction of the L2 cache of the GPU the cell runs on.

<a id="kernels-shapes" name="kernels-shapes"></a>

```python
%%tab pytorch
specs = d2l.chip_specs()
R = d2l.r2_config('r2').arch  # the reference model's architecture
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
shapes = {'reference': (R, 8), 'Qwen3-8B': (cfg_8b, 1)}  # (config, batch)
seq = 4096  # tokens per sequence
d2l.attention_shapes(shapes, seq,
                     l2_bytes=torch.cuda.get_device_properties(0).L2_cache_size)
```

One head's keys and values occupy 1 MiB for the reference model and 2 MiB
for Qwen3-8B, a few percent of the 72 MiB cache.

Now recall the online softmax of [Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale). For each
query it keeps three running statistics: the largest score seen so far, $m$,
the sum $s$ of the exponentials $e^{a_j - m}$ of the scores, and the sum
$\mathbf{o}$ of the values weighted by them. When a new block of scores
$a_j$ arrives with its values $\mathbf{v}_j$, the maximum may rise, and what
has been accumulated is rescaled:

$$
\begin{aligned}
m' &= \max\big(m, \max\nolimits_j a_j\big), \\
s' &= s\\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}, \\
\mathbf{o}' &= \mathbf{o}\\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}\\, \mathbf{v}_j.
\end{aligned}
$$

After the last block, $\mathbf{o} / s$ is the output of attention for this
query, and no row of the score matrix was ever needed whole. Every version
of attention in this section runs this recurrence. They differ only in where
the scores live while it runs.

Our first version is the `chunked_attention` of [A Chunked Implementation](16_chapter_attention-02-positional-information.md#subsec_attn-chunked),
extended to a batch and to grouped heads. It walks through the keys in
chunks of 512. The query heads that share a key–value head are stacked as
rows against it, so no key is copied. The two products of each chunk run in
bf16 on the tensor cores, and the scores and the three statistics are kept
in fp32.

<a id="kernels-chunked-attention" name="kernels-chunked-attention"></a>

```python
%%tab pytorch
def chunked_causal_attention(q, k, v, chunk=512):  #@save
    """Exact causal attention of q (B, H, N, d) against k and v
    (B, H_kv, N, d), one chunk of keys at a time with the online softmax;
    the H // H_kv query heads sharing a key-value head are stacked as rows
    against it (GQA without copying k and v)."""
    B, H, N, d = q.shape
    H_kv = k.shape[1]
    Q = q.reshape(B, H_kv, H // H_kv * N, d)  # a group's queries as rows
    pos_q = torch.arange(N, device=q.device).repeat(H // H_kv)[:, None]
    lowest = torch.finfo(torch.float32).min
    m = torch.full((B, H_kv, Q.shape[2], 1), lowest, device=q.device)
    s = torch.zeros_like(m)
    O = torch.zeros(Q.shape, device=q.device)
    for start in range(0, N, chunk):
        Kc, Vc = k[:, :, start:start + chunk], v[:, :, start:start + chunk]
        pos_k = torch.arange(start, start + Kc.shape[2], device=q.device)
        a = (Q @ Kc.transpose(-2, -1)).float() / math.sqrt(d)
        a.masked_fill_(pos_k > pos_q, lowest)
        m_new = torch.maximum(m, a.amax(-1, keepdim=True))
        scale = torch.exp(m - m_new)  # rescale the past
        P = torch.exp(a - m_new)
        s = s * scale + P.sum(-1, keepdim=True)
        O = O * scale + (P.to(Vc.dtype) @ Vc).float()
        m = m_new
    return (O / s).to(q.dtype).view(B, H, N, d)
```

Now the race. `time_attention` times each version on the reference shape and
counts the kernels that one call launches. The library's kernel is reached
through `F.scaled_dot_product_attention`, which the tables abbreviate as
SDPA, and `sdpa_causal` makes sure that it is the FlashAttention kernel that
answers and not a fallback.

The rate counts *useful* FLOPs. For a sequence of $L$ tokens and heads of
dimension $d_h$, the two products of a full score matrix cost $4 L^2 d_h$
FLOPs per head, and a causal query needs only the half below the diagonal,
so we credit $2 L^2 d_h$ per head and sequence (the footnote of the table
writes $N$ for $L$). A version that computes masked scores and throws them
away gets no credit for them. For 8 sequences and 12 heads of dimension 64,
one call does $2 \cdot 8 \cdot 12 \cdot 4{,}096^2 \cdot 64$ FLOPs of useful
work, about 206 GFLOP, so a call that took 1 ms would run at 206 TFLOP/s.
Every rate in this section can be checked in this way.

As everywhere in this chapter, the table is a recorded run on one RTX 4090
of the machine this book is built on, and the last line repeats two of the
timings on your GPU as a live check ([Measurements of One Chip](#subsec_lm_hw_measure)
describes the protocol).

<a id="kernels-three-ways" name="kernels-three-ways"></a>

```python
%%tab pytorch
q, k, v = d2l.attention_inputs(R, batch=8, seq=seq)
ways = d2l.time_attention({
    'chunked': d2l.chunked_causal_attention,
    'compiled': torch.compile(d2l.chunked_causal_attention),
    'SDPA': d2l.sdpa_causal}, q, k, v)
```

The loop takes about 105 ms, the compiled loop 18 ms and the library's
kernel 1.4 ms: a factor of about 75 between the first and the last, for the
same arithmetic on the same card. In useful FLOPs the three run at about 2,
11 and 146 TFLOP/s, where the datasheet says 165. The last column shows what
changed. The loop launches 167 kernels per call, the compiled loop 19, and
the library one.

It is tempting to blame the launches. They are the smaller part: at the 10
to 100 µs of host time that [The Memory Hierarchy](19_chapter_computational-performance.md#subsec_hw-bytes) reported for an eager
operation, 167 launches account for at most a sixth of the 105 ms. The
larger part is what each of those kernels does with memory. One chunk of
scores for this batch has $8 \cdot 4 \cdot 12{,}288 \cdot 512$ entries,
which is 0.8 GB in fp32, and nearly every kernel of the loop body reads such
an array from the card's memory, writes one, or does both. Counting the
passes (exercise [The traffic of the loop](#ex_lm_hw_kernels-traffic)) gives about 11 GB per
chunk and 90 GB per call. At the 950 GB/s that the previous section measured
for this card, moving 90 GB takes 95 ms. The loop is, in effect, a program
for moving scores that does some arithmetic on the side.

This was the diagnosis of [Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale): chunking bounds
the memory that the loop allocates and leaves its traffic unchanged. The
fused kernel computes the same scores and sends none of them to memory. How
does it arrange that? Can we write such a kernel ourselves? And if we can,
what keeps it at 146 TFLOP/s on a card whose datasheet says 165?

### Tiles and Reuse <a id="subsec_lm_hw_tiles" name="subsec_lm_hw_tiles"></a>

A GPU kernel is one function that many independent *programs* execute at the
same time. (CUDA calls them thread blocks.) Recall from
[The GPU](19_chapter_computational-performance.md#subsec_hw-gpu) that the RTX 4090 has 128 SMs, that an SM runs
threads in warps of 32, and that its tensor cores multiply small tiles of
numbers in one instruction. A program is a handful of warps on one SM. It
owns one piece of the output, a tile, and it does three things. It loads the
operands that its tile needs from memory into the registers of the SM,
often by way of *shared memory*, the scratch space of an SM that a kernel
manages itself. It computes. And it stores the tile. Between the load and
the store the numbers are on the chip, and arithmetic on them moves no
bytes. This makes the tile the unit of reuse: the more arithmetic a program
does with each number it has loaded, the less the kernel depends on the
bandwidth of memory.

How many programs an SM can hold at once is called its *occupancy*, and the
limit is on-chip memory. An SM has a register file of 256 KiB, which is
65,536 registers of 32 bits, and a thread may use at most 255 of them. A
program of eight warps whose threads use all they may takes
$8 \cdot 32 \cdot 255 = 65{,}280$ registers and has the SM to itself. A
program of four warps that needs half as many registers per thread leaves
room for three more. Shared memory is a second limit of the same kind. The
previous section met it as part of the 128 KB of SRAM that an SM of this
card divides between shared memory and its L1 cache, and the programs on an
SM have to split it. Small programs keep an SM busy while some of them wait
for memory. Large programs hold large tiles.

A kernel usually has more tiles than the chip can run at once. The programs
are then dealt to the SMs in rounds, which are called *waves*. If the last
wave is nearly empty, most of the chip idles while it runs, and a kernel
with one tile too many takes as long as a kernel with a whole wave more.

The launch, finally, has a fixed cost: a few microseconds on the device and
tens of microseconds of host time in an eager framework. A fused kernel
incurs it once. We have just seen that for large tensors this is the lesser
saving, and that the greater one is the traffic between kernels, which
fusion removes.

#### The Roof Condition for a Tile <a id="subsec_lm_hw_tile_roof" name="subsec_lm_hw_tile_roof"></a>

How large must a tile be? General kernels are difficult to reason about, so
let us start from the simplest one, the product
$\mathbf{C} = \mathbf{A}\mathbf{B}$ of an $M \times K$ matrix with a
$K \times N$ matrix. Attention will need one change to it.

A program owns a $T_m \times T_n$ tile of $\mathbf{C}$. The tile depends on
$T_m$ rows of $\mathbf{A}$ and $T_n$ columns of $\mathbf{B}$, each of length
$K$, and the program does not load them whole. It walks along $K$ in slabs
of depth $T_k$: it loads a $T_m \times T_k$ piece of $\mathbf{A}$ and a
$T_k \times T_n$ piece of $\mathbf{B}$, multiplies them on the tensor cores,
and adds the result to $T_m T_n$ accumulators that never leave the
registers. Let $b_\textrm{el}$ be the bytes per element of the operands, 2
for bf16 (the code calls it `b`). One slab loads
$b_\textrm{el} T_k (T_m + T_n)$ bytes and performs $2 T_m T_n T_k$ FLOPs, so
the intensity of the tile, in FLOPs per byte loaded, is

$$
I(T_m, T_n) \\;=\\; \frac{2\\, T_m T_n}{b_\textrm{el}\\,(T_m + T_n)},
$$

and for a square tile of side $T$ it is $T / b_\textrm{el}$. The depth of
the slab has cancelled, so how finely a kernel slices $K$ does not enter.
The formula has a familiar shape. [Section 13.1](19_chapter_computational-performance.md#sec_perf_model) found that the
intensity of a whole matrix product is governed by the smallest of its
dimensions. A tile is a small matrix product, and it obeys the same rule
with the sides of the tile in place of those of the matrix: every number
that enters the registers meets $T$ partners there.

The tensor cores stay busy only if the bytes arrive fast enough. The measure
is the *ridge point* of the chip ([Five Numbers and Three Ratios](#subsec_lm_hw_ratios)), the
arithmetic that it can do in the time it reads one byte: $R = P / \beta$ for
a peak rate $P$ and a memory bandwidth $\beta$. A tile that is fed from DRAM
keeps the tensor cores busy if its intensity reaches $R$, which for a square
tile requires

$$
T \\;\ge\\; b_\textrm{el} R.
$$

<p align="right">(22.2.1)</p>

<a id="eq_lm_hw_tile_roof" name="eq_lm_hw_tile_roof"></a>

The $T^2$ accumulators of the tile are kept in fp32, at 4 bytes each, so
they occupy $4 T^2 \ge 4\\, b_\textrm{el}^2 R^2$ bytes. This second
inequality is the one to remember. The on-chip memory that a tile needs
grows with the *square* of the ridge point. A chip generation that adds
arithmetic faster than bandwidth asks its kernels for quadratically more
room.

`tile_intensity` and `tile_roof` evaluate the two formulas, the second for
rows of the chip table of the previous section.

<a id="kernels-tile-roof-def" name="kernels-tile-roof-def"></a>

```python
%%tab pytorch
def tile_intensity(Tm, Tn, b=2):  #@save
    """FLOPs per byte loaded of a Tm x Tn output tile: each K-slab of depth
    T_k brings b T_k (Tm + Tn) bytes for 2 Tm Tn T_k FLOPs."""
    return 2 * Tm * Tn / (b * (Tm + Tn))

def tile_roof(rows, b=2, rf_kib=256):  #@save
    """For each chip (a chip_specs row): the ridge R = P / beta (FLOP per
    byte, dense 16-bit), the smallest square tile T = ceil(b R) that
    reaches it from DRAM, its FP32 accumulators 4 T^2 (KiB), and the
    register file of one SM (KiB)."""
    R = rows.p16_tflops / rows.mem_bw_tbs  # TFLOP/s over TB/s
    T = np.ceil(b * R).astype(int)
    return pd.DataFrame({'ridge': R, 'T': T, 'acc_kib': 4 * T**2 / 2**10,
                         'rf_kib': rf_kib})
```

We print the intensity of four square bf16 tiles, and then the tile that
[Eq. 22.2.1](#eq_lm_hw_tile_roof) demands on two chips: the RTX 4090 that we
measure, and the A100 whose datasheet we have quoted. (The table heads this
column "T >= bR", with $b$ for $b_\textrm{el}$.)

<a id="kernels-tile-roof" name="kernels-tile-roof"></a>

```python
%%tab pytorch
for T in (64, 128, 256, 512):
    print(f'{T} x {T} tile: {d2l.tile_intensity(T, T):.0f} FLOP per byte')
d2l.show_table(d2l.tile_roof(specs.loc[['RTX 4090', 'A100 PCIe 40 GB']]),
               digits={'ridge': 0}, headers={
                   'ridge': 'ridge FLOP/B', 'T': 'T >= bR',
                   'acc_kib': 'accumulator KiB',
                   'rf_kib': 'register KiB/SM'})
```

A 128 × 128 tile does 64 FLOPs with every byte it loads. By its datasheet
the ridge of the RTX 4090 is at 164 FLOP/byte, so a tile that the card's
memory could keep busy would need a side of 328, and its accumulators would
occupy 420 KiB. An SM has 256 KiB of registers for everything. On the A100
the tile would be 402 wide with 631 KiB of accumulators. On neither chip
does a single tile reach the roof from DRAM.

And yet products do run at the roof: the previous section measured one at
97% of it. Something faster than DRAM must be feeding the tiles, and the
previous section found that too. The L2 cache serves working sets of a few
tens of MiB about five times as fast as DRAM. Against that rate the ridge
sits at a fifth of 164, about 33 FLOP/byte, and a tile of 128 clears it with
room to spare.

The cache can do this because tiles share their operands. Two tiles side by
side in a row of $\mathbf{C}$ need the same rows of $\mathbf{A}$, and two
tiles in a column need the same columns of $\mathbf{B}$. If the cache holds
a slab from its first use to its last, DRAM supplies every operand byte
once, which is the count behind the intensity of the whole product, and the
reads of the individual tiles are served by the cache.

There is a condition hidden in this "if". A cache keeps what was used
recently. The tiles that share a slab must therefore run at about the same
time, and what the programs of one wave read must fit into the cache
together. Kernels arrange this by the order in which they number their
programs: the matrix product in Triton's own tutorial renumbers its
programs in groups for no other reason.

A fast kernel therefore lives on two levels of reuse. The registers must
hold a tile that is large enough for the rate of the L2, and the L2 must
hold what the tiles that run together share. On this chip the first
condition is easy to meet. The second depends on the sizes of the operands
and on the order of the programs, and it is the one to check for every new
kernel. Below we test the argument with a kernel whose tile we control. At
128 × 128, DRAM alone could feed it at 64 FLOP/byte times the 0.95 TB/s that
the previous section measured for this card's memory, which is 61 TFLOP/s.

<!-- Figure slot: fig_lm_hw_tile_reuse: one output tile of a matrix
product, the two operand slabs it loads at each step along K, and the bytes
loaded against the FLOPs performed. -->

#### The Shapes a Transformer Multiplies <a id="subsec_lm_hw_gemm_shapes" name="subsec_lm_hw_gemm_shapes"></a>

Which products does a language model ask a kernel library for? A decoder
layer multiplies its activations with four weight matrices: the projection
to queries, keys and values, which implementations fuse into one product;
the output projection of attention; the two input matrices of the gated
feed-forward layer, also fused and called gate-up below; and its output
matrix, called down. The model ends with the product by the output
embedding, the head. In the notation of the outputs, each of them multiplies
an $M \times K$ matrix of activations with a $K \times N$ weight matrix,
where $M$ is the number of tokens in the step. The attention scores are
products too, though not with weights, and we treat them later.
`gemm_shapes` lists the five products of a model with their FLOPs. (GEMM is
the traditional name of the library routine for a general matrix product.)

<a id="kernels-gemm-shapes-def" name="kernels-gemm-shapes-def"></a>

```python
%%tab pytorch
def gemm_shapes(cfg, tokens):  #@save
    """The weight products of one forward pass over `tokens` tokens of a
    decoder (an Arch or a Transformers config): per product, the shape
    M x N x K of one layer's matmul and the GFLOP over all layers (the head
    once). The attention scores are not weight products."""
    L, d, H, H_kv, d_h, f, V, _ = d2l.arch_dims(cfg)  # _: tied or not
    products = [('QKV', (H + 2 * H_kv) * d_h, d, L), ('out', d, H * d_h, L),
                ('gate-up', 2 * f, d, L), ('down', d, f, L), ('head', V, d, 1)]
    return pd.DataFrame([
        dict(name=name, M=tokens, N=n, K=k, gflop=2 * tokens * n * k * c / 1e9)
        for name, n, k, c in products])
```

The next cell prints the products of both models together with the intensity
of the whole product, $2MNK / (b_\textrm{el}(MK + KN + MN))$, at two values
of $M$. One row is the decoding of one token for one user. With 4,096 rows
the model trains on a sequence of that length, or reads a prompt.

<a id="kernels-gemm-shapes" name="kernels-gemm-shapes"></a>

```python
%%tab pytorch
b = 2  # bytes per bf16 element
table = pd.concat({name: d2l.gemm_shapes(cfg, seq).set_index('name')
                   for name, (cfg, _) in shapes.items()})
for M in (1, seq):
    table[M] = 2 * M * table.N * table.K / (
        b * (M * table.K + table.K * table.N + M * table.N))
d2l.show_table(table[['N', 'K', 'gflop', 1, seq]], digits={1: 1, seq: 0},
               headers={'gflop': 'GFLOP*', 1: 'FLOP/B, M=1',
                        seq: f'FLOP/B, M={seq:,}'})
print(f'* all layers (the head once), M = {seq:,} tokens')
```

At 4,096 rows every product lies far above the ridge of 164: from 350 to 630
FLOP/byte for the reference model, and from about 1,400 to 2,000 for
Qwen3-8B, whose matrices are wider. At one row every product stands at 1.0.
No kernel can change that. A tile cannot have more rows than the product, so
with $M = 1$ each weight that is loaded takes part in one multiplication and
one addition, and is gone. This column is the reason why decoding and
training behave like two different machines. The FLOP column says where the
weight products do their arithmetic: the two products of the feed-forward
layer carry about 60% of it in the reference model and about 70% in
Qwen3-8B. (The attention scores, which the table leaves out, are not small
at this length. In useful FLOPs they cost the reference model as much as its
gate-up product.)

Do the products above the ridge run at the roof? The previous section timed
one cubic product. `hw_shape_sweep` times each of the five products of
Qwen3-8B for $M$ between 512 and 16,384 rows, with the benchmark of
[Section 22.1](#sec_lm_accelerator_design), and the plot draws the achieved rate
against $M$ with the datasheet peak as a dashed line.

<a id="kernels-shape-sweep" name="kernels-shape-sweep"></a>

```python
%%tab pytorch
sweep = d2l.hw_shape_sweep(cfg_8b, M=2**np.arange(9, 15))
d2l.plot_shape_sweep(sweep, specs,
                     reference=d2l.hw_campaign_log('a100-microbench'))
```

The median of the sweep is 166 TFLOP/s against the 165 of the datasheet:
the typical product of a real model runs at the roof. Points above the
dashed line are no error. The datasheet assumes a clock of 2.52 GHz, and
during the sweep the card chose clocks between 2.49 and 2.79 GHz, as the
last line but one reports.

One point is far off. The head product at 4,096 rows runs at 109 TFLOP/s, a
third below the median. This is not noise, since it repeats, and the kernel
names in the output point to the cause. The products are executed by cuBLAS,
NVIDIA's library of matrix routines, which chooses one of many precompiled
kernels for every shape. At 2,048 rows it picks a 128 × 128 tile in a
variant whose name carries `stages_32x1`. At 4,096 rows it picks the same
tile in a variant whose name lacks that part. The library is closed, so the
names are all we have, and we could not run the other variant at this shape
to see whether it would have been faster. What the names and the rates do
say is that the library picks a kernel for each shape, and that at this
shape its pick runs a third slower than its picks at the neighboring sizes.
The advice that follows is short: measure the shapes your model runs, at the
token counts at which it runs them, and do not conclude from a cubic
product. The last line of the output says that the same sweep has not been
run on an A100 (C-T2 is the code of that planned run). The end of the
section says what we expect of that chip.
<!-- campaign: lm-hw-a100-microbench-v1 -->

#### Wave Quantization <a id="subsec_lm_hw_waves" name="subsec_lm_hw_waves"></a>

A library hides a second effect, the wave. Take a product with
$M = K = 4{,}096$ and let the number of columns $N$ grow in steps of 64. A
kernel with one fixed 128 × 128 tile has $32 \lceil N / 128 \rceil$ tiles.
If each of the 128 SMs runs one tile at a time, a wave is 128 tiles, which
is four columns of tiles, or 512 columns of the matrix. In general a wave
covers $n_\textrm{SM} T_m T_n / M$ columns. Just past each multiple of 512 a
new wave begins with a quarter of the SMs at work and the others idle, so
the rate should drop there and then climb back: a saw-tooth with a period of
512 columns, deepest where the waves are few.

We test this with two kernels. One is cuBLAS. The other is
`d2l.tile_matmul`, a matrix product with one fixed 128 × 128 tile on eight
warps, which the library of this book writes in a dozen lines of Triton, the
language that we take up below. It is also the kernel that we promised to
hold against the 61 TFLOP/s that DRAM could feed. That an SM runs one of its
programs at a time is an assumption, though not a bold one. A program of
this kernel keeps up to three pairs of operand slabs in shared memory, each
pair 32 KiB in bf16, and an SM has 128 KB of SRAM for shared memory and L1
cache together. A second program would find no room.

<a id="kernels-sawtooth" name="kernels-sawtooth"></a>

```python
%%tab pytorch
wave = d2l.hw_wave_sweep(M=4096, K=4096, N=range(1024, 8193, 64))
d2l.plot_wave(wave)
```

The fixed tile produces the saw-tooth, between 115 and 163 TFLOP/s, and the
measured period is 512 columns, as predicted, which confirms one program per
SM. The teeth are deepest at the left of the plot, where two or three waves
make up the product, and shallow at the right, where there are sixteen.
cuBLAS stays between 159 and 178 TFLOP/s over the whole range, and its
kernel names show three tiles across it: 128 × 128, 128 × 64 and 64 × 128. A
choice of tile for each shape is how a library can avoid a nearly empty last
wave. Wave quantization is real, then, and a kernel written by hand feels
all of it, because it has one tile unless its author provides more.

The top of each tooth settles the argument about the two levels of reuse.
There the kernel runs at 163 TFLOP/s with a tile that DRAM could feed at 61.
The other bytes come from the L2, and we can say which. Suppose that the
chip works through the launch grid in order, which CUDA does not promise. A
wave of this kernel is then four columns of tiles. Its programs read all of
$\mathbf{A}$, which is 32 MiB, and 4 MiB of $\mathbf{B}$, and together that
fits into the cache of 72 MiB. $\mathbf{A}$ stays there from wave to wave,
and each slab of $\mathbf{B}$ comes from DRAM once.

### Kernels in Triton <a id="subsec_lm_hw_triton" name="subsec_lm_hw_triton"></a>

We now write kernels ourselves. In Triton the tile is the unit of
programming. We write the code of one program; its variables are tiles of
numbers that live in registers; the compiler distributes every tile over the
threads of the program and emits the instructions for the tensor cores.
Triton ships with PyTorch, whose own compiler generates Triton code for the
kernels it fuses ([Section 13.3](19_chapter_computational-performance.md#sec_compilation)). Six notions are enough to read
every kernel in this chapter.

- **Program.** A kernel is launched on a grid of programs,
  `kernel[grid](...)`. `tl.program_id` tells a program its place in the
  grid, and with it which tile is its own.
- **Tile.** `tl.load` reads a whole tile from memory into registers, and
  `tl.store` writes one back. The shape of a tile is fixed when the kernel
  is compiled, which is why sizes are declared as `tl.constexpr`. A mask
  covers the elements that would lie beyond the end of an array.
- **Block pointer.** The addresses of a tile can be written as pointer
  arithmetic, a base plus a tile of offsets. For two-dimensional arrays
  there is a shorter form: `tl.make_block_ptr` describes a window of fixed
  shape into the array, and `tl.advance` slides the window.
- **Product.** `tl.dot` multiplies two tiles on the tensor cores.
- **Warp.** `num_warps` sets how many warps, and hence how many threads,
  share the tiles of one program.
- **Stage.** `num_stages` sets how many tiles of a loop the compiler keeps
  in flight, so that the next tiles are on their way from memory while the
  current ones are multiplied.

The last two are not part of a kernel's code. They are passed when the
kernel is launched, and one kernel can be compiled for any combination of
them. Triton can also choose for us: the decorator `triton.autotune` takes a
list of configurations, times each of them at the first call and keeps the
fastest. We shall search by hand instead, because the configurations that
lose are the instructive ones.

#### An RMSNorm Kernel <a id="subsec_lm_hw_rmsnorm" name="subsec_lm_hw_rmsnorm"></a>

Our first kernel is RMSNorm, the normalization of
[Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block): every row $\mathbf{x}$ of $d$ numbers is
divided by the root of its mean square and multiplied by a vector of gains,
$\mathbf{y} = \boldsymbol{\gamma} \odot \mathbf{x} / \sqrt{\mathrm{mean}(\mathbf{x}^2) + \epsilon}$.
It is the simplest kernel that still has something to fuse, a reduction over
the row followed by an elementwise operation that uses its result. One
program takes one row.

<a id="kernels-rmsnorm-kernel" name="kernels-rmsnorm-kernel"></a>

```python
%%tab pytorch
@triton.jit  #@save
def _rmsnorm_kernel(X, W, Y, d, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)  # one program per row
    cols = tl.arange(0, BLOCK)
    mask = cols < d
    x = tl.load(X + row * d + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / d + eps)
    tl.store(Y + row * d + cols, (x * r * w).to(Y.dtype.element_ty),
             mask=mask)

def triton_rmsnorm(x, weight, eps=1e-6):  #@save
    """RMSNorm over the last dimension of x in one Triton kernel (one
    program per row, FP32 accumulation)."""
    X = x.reshape(-1, x.shape[-1]).contiguous()
    Y = torch.empty_like(X)
    _rmsnorm_kernel[(X.shape[0],)](X, weight, Y, X.shape[1], eps,
                                   BLOCK=triton.next_power_of_2(X.shape[1]))
    return Y.view_as(x)
```

Read the kernel from the top. The program asks which row is its own.
`X + row * d + cols` is a tile of addresses, one for each element of the
row, and `tl.load` fetches them all. `BLOCK` is the length of the row
rounded up to a power of two, and the mask blanks the surplus. From there to
the `tl.store`, the row is in registers: the sum of squares, the reciprocal
root and the scaling touch no memory. The kernel reads $\mathbf{x}$ once and
writes $\mathbf{y}$ once, and the computation cannot be done with fewer
bytes. The launcher below the kernel starts one program per row.

For comparison we need the same computation as one writes it in PyTorch,
where every operation is a kernel of its own that reads an array and writes
one.

<a id="kernels-rmsnorm-formula" name="kernels-rmsnorm-formula"></a>

```python
%%tab pytorch
def rms_norm_formula(x, weight, eps=1e-6):  #@save
    """RMSNorm as written: x / sqrt(mean(x^2) + eps) * weight."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight
```

We check the kernel against PyTorch's `F.rms_norm` on the activations of 8
sequences of 4,096 tokens at width 4,096, an array of 512 MiB in fp32. Then
we time four versions: our kernel, the formula, the formula under
`torch.compile`, and `F.rms_norm` itself, which is a fused kernel written by
the developers of PyTorch. The rate divides the bytes that have to move, one
read and one write of the array, by the time, and the table compares it with
the 950 GB/s at which the previous section read this card's memory. Before
looking, count the passes of the formula over an array of this size: the
square reads and writes one, the mean reads one, and each of the two
multiplications reads and writes one. That makes seven passes where two are
needed, so the formula should take about 3.5 times as long as a fused
kernel.

<a id="kernels-rmsnorm-check" name="kernels-rmsnorm-check"></a>

```python
%%tab pytorch
d = 4096
x = torch.randn(8 * 4096, d, device='cuda')  # 8 sequences of 4,096 tokens
w = torch.randn(d, device='cuda')
d2l.check_close(d2l.triton_rmsnorm(x, w), F.rms_norm(x, (d,), w, eps=1e-6),
                atol=1e-5)
norms = d2l.time_fns({
    'Triton': d2l.triton_rmsnorm, 'formula': d2l.rms_norm_formula,
    'formula, compiled': torch.compile(d2l.rms_norm_formula),
    'F.rms_norm': lambda x, w: F.rms_norm(x, (d,), w, eps=1e-6)},
    x, w, nbytes=2 * x.nbytes)
```

The kernel agrees with PyTorch's to $2 \cdot 10^{-6}$. It moves 906 GB/s,
95% of what the card's memory delivers. For a kernel that has to read and
write every byte, this is the roof. The formula launches six kernels and
takes 3.4 times as long, close to the 3.5 that we counted. Now look at the
third row. The compiled formula is one kernel and runs at 902 GB/s, the same
rate as ours within noise. For a chain of elementwise operations around one
reduction, the compiler writes the kernel that we wrote. We wrote ours to
learn the language, and nobody should write this one again. The last row is
a surprise. PyTorch's own fused kernel reaches 660 GB/s, about 70% of the
read rate, well below both. We have not measured why. The first thing to
check would be whether it passes over the array a third time.

#### A Fused Attention Kernel <a id="subsec_lm_hw_flash_kernel" name="subsec_lm_hw_flash_kernel"></a>

For attention the compiler will not write the kernel, as the last part of
this section shows, so here the work is worth doing. The design is that of
FlashAttention-2 (Dao, 2024), and it needs one change to the tiled
matrix product. There, the accumulators of a program stayed in registers
while slabs of both operands passed through. Here, a program owns a tile of
queries, `block_q` consecutive rows of one head. It keeps in registers the
queries themselves and the three running statistics of the online softmax
for its rows, and tiles of `block_k` keys and values pass through. For each
of them the program computes a tile of scores with `tl.dot`, updates the
maximum and the sum, turns the scores into weights, and adds the weights
times the tile of values to the accumulator with a second `tl.dot`. A score
exists only in a register, and only until the next tile of keys arrives.
When the keys are exhausted, the program divides the accumulator by the sum,
stores its tile of the output, and ends.

The order of the two loops is what this design changed. The first
FlashAttention (Dao et al., 2022) put the loop over the tiles of
keys outside and the loop over the tiles of queries inside, so the partial
output and the statistics of a query tile went to memory and came back once
for every tile of keys. Dao (2024) exchanged the two loops. A query
tile then belongs to one program from start to finish, its statistics stay
in registers, and the query tiles of one head run in parallel on different
SMs with nothing to tell each other. The division by $s$ is also postponed
to the end. By its author's measurement, the result reaches 50 to 73% of the
peak rate of an A100.

Four details complete the kernel. First, the grid has two axes, the query
tiles along the sequence and the pairs of sequence and head. Programs never
talk to each other, since every query row is finished by the program that
owns it. Second, causal masking sorts the tiles of keys into three kinds.
Tiles that end before the first query of the program need no mask. Tiles
that cross the diagonal are masked element by element. Tiles that begin
after the last query of the program are never loaded, and this *causal
skip* saves half of the work. The kernel has one loop for each of the first
two kinds. Both call the same helper, `_attend`, and a compile-time constant
switches the mask, so that the loop without a mask contains no trace of one.
Third, grouped heads cost one line: query head $h$ reads the keys and values
of head $\lfloor h / g \rfloor$ when $g$ query heads share a key–value head.
Fourth, the exponentials are computed as powers of two, with the factor
$\log_2 e$ folded into the scale of the scores. The exponential of the
hardware computes powers of two, so this saves one multiplication per score.

The next cell is long. A kernel is read as a whole, the way one reads a
proof, and cutting it into three cells would hide the two loops that are its
point. Read `_attend` against the recurrence at the start of the section:
`m`, `s` and `acc` are $m$, $s$ and $\mathbf{o}$.

<!-- Figure slot: fig_lm_hw_flash_tiles: a query tile sweeping the tiles of
keys and values with the running maximum, sum and accumulator in registers;
the tiles beyond the diagonal, which the causal skip never loads, shaded. -->

<a id="kernels-flash-kernel" name="kernels-flash-kernel"></a>

```python
%%tab pytorch
@triton.jit  #@save
def _attend(q, K_tile, V_tile, m, s, acc, start, rows, N, scale,
            MASK: tl.constexpr, CAUSAL: tl.constexpr, BLOCK_K: tl.constexpr):
    """One key-value tile of the online softmax of a query tile."""
    k = tl.load(K_tile, boundary_check=(0,))
    a = tl.dot(q, tl.trans(k)) * scale  # scores in log2 units
    if MASK:  # a tile on the diagonal, or past the last key
        cols = start + tl.arange(0, BLOCK_K)
        keep = cols[None, :] < N
        if CAUSAL:
            keep = keep & (rows[:, None] >= cols[None, :])
        a = tl.where(keep, a, float('-inf'))
    m_new = tl.maximum(m, tl.max(a, axis=1))
    alpha = tl.exp2(m - m_new)  # rescale the past
    p = tl.exp2(a - m_new[:, None])
    v = tl.load(V_tile, boundary_check=(0,))
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, s * alpha + tl.sum(p, axis=1), acc

@triton.jit  #@save
def _flash_fwd_kernel(Q, K, V, O, sm_scale, N, H, GROUP: tl.constexpr,
                      D: tl.constexpr, BLOCK_Q: tl.constexpr,
                      BLOCK_K: tl.constexpr, CAUSAL: tl.constexpr):
    i, bh = tl.program_id(0), tl.program_id(1)  # query tile, (batch, head)
    b, h = bh // H, bh % H
    q_base = bh * N * D
    kv_base = (b * (H // GROUP) + h // GROUP) * N * D  # the shared KV head
    Q_tile = tl.make_block_ptr(Q + q_base, (N, D), (D, 1), (i * BLOCK_Q, 0),
                               (BLOCK_Q, D), (1, 0))
    K_tile = tl.make_block_ptr(K + kv_base, (N, D), (D, 1), (0, 0),
                               (BLOCK_K, D), (1, 0))
    V_tile = tl.make_block_ptr(V + kv_base, (N, D), (D, 1), (0, 0),
                               (BLOCK_K, D), (1, 0))
    q = tl.load(Q_tile, boundary_check=(0,))
    m = tl.full([BLOCK_Q], float('-inf'), tl.float32)
    s = tl.zeros([BLOCK_Q], tl.float32)
    acc = tl.zeros([BLOCK_Q, D], tl.float32)
    scale = sm_scale * 1.4426950408889634  # e^x = 2^(x log2 e)
    rows = i * BLOCK_Q + tl.arange(0, BLOCK_Q)
    if CAUSAL:  # full tiles below the diagonal, then the diagonal tiles
        lo = i * BLOCK_Q // BLOCK_K * BLOCK_K
        hi = tl.minimum((i + 1) * BLOCK_Q, N)  # later keys: skipped
    else:
        lo, hi = N // BLOCK_K * BLOCK_K, N
    for start in range(0, lo, BLOCK_K):
        m, s, acc = _attend(q, K_tile, V_tile, m, s, acc, start, rows, N,
                            scale, False, CAUSAL, BLOCK_K)
        K_tile = tl.advance(K_tile, (BLOCK_K, 0))
        V_tile = tl.advance(V_tile, (BLOCK_K, 0))
    for start in range(lo, hi, BLOCK_K):
        m, s, acc = _attend(q, K_tile, V_tile, m, s, acc, start, rows, N,
                            scale, True, CAUSAL, BLOCK_K)
        K_tile = tl.advance(K_tile, (BLOCK_K, 0))
        V_tile = tl.advance(V_tile, (BLOCK_K, 0))
    O_tile = tl.make_block_ptr(O + q_base, (N, D), (D, 1), (i * BLOCK_Q, 0),
                               (BLOCK_Q, D), (1, 0))
    tl.store(O_tile, (acc / s[:, None]).to(O.dtype.element_ty),
             boundary_check=(0,))

def flash_attention_triton(q, k, v, causal=True, block_q=128,  #@save
                           block_k=64, num_warps=4, num_stages=2):
    """Attention forward of q (B, H, N, d) against k and v (B, H_kv, N, d)
    in one Triton kernel: one program per query tile and head, the online
    softmax over key-value tiles; no dropout, no backward. Offsets are
    32-bit: each tensor holds fewer than 2^31 elements."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    B, H, N, D = q.shape
    o = torch.empty_like(q)
    grid = (triton.cdiv(N, block_q), B * H)
    _flash_fwd_kernel[grid](q, k, v, o, 1 / math.sqrt(D), N, H,
                            GROUP=H // k.shape[1], D=D, BLOCK_Q=block_q,
                            BLOCK_K=block_k, CAUSAL=causal,
                            num_warps=num_warps, num_stages=num_stages)
    return o
```

The launcher at the end sets up the grid and passes the tile sizes together
with `num_warps` and `num_stages`. The kernel has no dropout and no backward
pass; exercise [The backward pass](#ex_lm_hw_kernels-backward) takes up the latter.

Is the kernel right? We compare it with attention computed in fp32 from the
full score matrix. A bitwise comparison with the library's kernel would be
the wrong test, because both multiply in bf16 and add in different orders,
and our own order changes with the tile size. `attention_error` reports the
largest error relative to the largest output, and we accept 2%.

<a id="kernels-flash-check" name="kernels-flash-check"></a>

```python
%%tab pytorch
for name, shape in shapes.items():
    d2l.attention_error(d2l.flash_attention_triton, shape, seq, name=name)
```

At both shapes the error is about $2 \cdot 10^{-3}$ of the largest output, a
tenth of what we allowed, and the size one expects of products in a format
with eight significant bits.

Before we time the kernel, let us predict where it stands against the roof.
Take a sequence of $L$ tokens and query tiles of $T_q$ rows. Every query
tile reads all the keys and values of its head once, so the kernel reads
them $L / T_q$ times over. That is $(L / T_q) \cdot 2 L d_h b_\textrm{el}$
bytes for the $4 L^2 d_h$ FLOPs of the two products, and the intensity
against DRAM is

$$
\frac{4 L^2 d_h}{(L / T_q)\\; 2 L d_h\\, b_\textrm{el}}
\\;=\\; \frac{2\\, T_q}{b_\textrm{el}}.
$$

The sequence length, the head dimension and the size of the key tile have
all dropped out, and the causal skip halves the FLOPs and the bytes alike.
This is the one change to the tile formula that we announced. In a matrix
product both operands stream past the accumulators, and a square tile of
side $T$ reaches $T / b_\textrm{el}$. Here the queries are loaded once and
stay. Only keys and values stream, and every byte of them meets all $T_q$
rows of the tile, which gives twice the intensity for the same side.

For 128-row tiles in bf16 that is 128 FLOP/byte, still below the ridge of
164. If every re-read came from DRAM, the roofline would hold the kernel to
$128 \times 0.95$ TB/s, about 122 TFLOP/s, and with 64-row tiles to 61. Now
recall the first table of the section. One head's keys and values are 1 or 2
MiB. They enter the cache from DRAM once, and every query tile that attends
to this head reads them from there: 32 tiles of 128 rows for each of the
three or four query heads that share it. The condition that we met for the
matrix product, that the L2 holds what the tiles that run together share,
is satisfied whatever the order of the programs. All the keys and values of
one call, 32 MiB for the reference batch and 16 MiB for Qwen3-8B, are
smaller than the cache. (Exercise [Keys and values at a long context](#ex_lm_hw_kernels-long-context)
takes up a case where they are not.) The kernel should therefore run near
the compute roof, and the height of its tile should matter little.

#### Tile Size, Warps and the Library Kernel <a id="subsec_lm_hw_kernel_sweep" name="subsec_lm_hw_kernel_sweep"></a>

`flash_sweep` times the kernel for query tiles of 64 and 128 rows, key tiles
of 32, 64 and 128 rows and 4 or 8 warps, twelve configurations at each
shape, against the library's kernel and the compiled loop of the opening.
The table keeps the three fastest configurations and the slowest one for
each shape.

<a id="kernels-flash-sweep" name="kernels-flash-sweep"></a>

```python
%%tab pytorch
flash = d2l.flash_sweep(shapes, seq, block_q=(64, 128), block_k=(32, 64, 128),
                        num_warps=(4, 8))
```

This is the result of the section. At the reference shape our best
configuration runs at 148 TFLOP/s and the library's kernel at 146: fewer
than sixty lines of Triton match the kernel that ships with PyTorch. The two
percentage points between them are no victory. They are within the noise of
the sweep, and the best of twelve timings is flattered by its selection when
it is held against a single one. At the shape of Qwen3-8B the best
configuration reaches 133 against 144, a little over nine tenths. The
compiled loop is seven to thirteen times slower than the library's kernel.
And the prediction held: with 64-row tiles, which DRAM could feed at 61
TFLOP/s, the kernel runs at 146. The keys and values are coming from the L2.

So does attention keep the 97%? It does not. In useful FLOPs the library's
kernel runs a little under nine tenths of the datasheet rate at both shapes,
at 146 and 144 of 165 TFLOP/s, and ours does the same at the reference
shape, while plain products came within a few percent of that rate. Where
does the tenth go? One part we can compute. The tiles on the diagonal
produce scores that the mask then discards, and the useful count gives no
credit for them; for 128-row tiles at this length they are 3% of the
arithmetic. The rest we have not taken apart. The likeliest part is the
softmax: between the two products of every pair of tiles a program takes
maxima, exponentials and sums on the ordinary arithmetic units, and within
one warp these instructions do not overlap with its products. The causal
skip and the recurrence add two costs of their own. The programs differ
greatly in length, since the first query tile reads 128 keys and the last
all 4,096, and every step rescales the whole accumulator.

The table also carries a warning. The slowest configurations run at less
than half the speed of the fastest, and they are not exotic: a 64-row tile
on 8 warps. So the sizes need to be understood, and the compiler gives us
the means. For every compiled configuration Triton records how many
registers a thread uses, and how many 32-bit words it had to *spill*. A
spilled value is one for which no register was left; the thread keeps it in
memory and loads it back when it is needed. `triton_spills` prints both
numbers next to the measured rates, with "ref" for the reference shape, "8B"
for Qwen3-8B and "w4" for 4 warps.

<a id="kernels-spill" name="kernels-spill"></a>

```python
%%tab pytorch
d2l.triton_spills(d2l.flash_attention_triton, flash)
```

A tile has to fit its threads, as it has to fit its SM. Where the register
count stands at 255, a thread has used all that it may have, and the
arithmetic of [Eq. 22.2.1](#eq_lm_hw_tile_roof) returns in miniature. At head
dimension 128, the accumulator of a 128-row query tile holds 16,384 fp32
numbers and the scores of a 128 × 128 tile as many again. Together they take
128 KiB, half of the register file of an SM, before any operand is counted.
Four warps are 128 threads, so each thread would have to hold 256 of these
numbers in its 255 registers. The compiler spills 248 words per thread, and
the configuration runs at 75 TFLOP/s. On 8 warps the same tile is spread
over twice as many threads, spills 22 words, and is the fastest
configuration of its column at 133.

A few spilled words are harmless and a hundred are not, as far as this table
can tell. Among the configurations with 128-row query tiles, those that
spill between 1 and 99 words run at 98 to 100% of the best one at both
shapes, and the best ones themselves spill 10 and 22 words. Those that spill
100 words or more run at 84% of the best at the reference shape and at 57 to
80% for Qwen3-8B. The rule runs in one direction only. A configuration
without a spill is not thereby fast: at the reference shape the 128-row
tiles on 8 warps spill nothing and run at 84 and 87% of the best. The
configurations also differ in tile and warps as well as in spills, so the
percentages do not isolate the effect of a spill. They are a rule of thumb
for reading the compiler's report.

The height of the query tile matters little at the reference shape, as the
byte count said it would once the keys and values sit in the L2. Five of the
six configurations on 4 warps lie within 3% of each other, from 64 × 32 to
128 × 64. A reader who expects a taller query tile to be faster until the
registers run out will not find that here.

The table also holds results that we cannot explain, and we list them in one
place so that nobody takes them for understood. The strongest effect of the
whole table is among them: at the reference shape a 64-row tile on 8 warps
runs at about half the speed of the same tile on 4, without a single spill,
and for Qwen3-8B only the smallest tile is halved. The spill-free 128-row
tiles on 8 warps that we have just met lose an eighth to a sixth at the
reference shape, and the compiler's report shows no reason. At head
dimension 128 the taller tile is the better one wherever it does not spill
heavily, for example 132 against 116 TFLOP/s for a key tile of 32 on 4
warps, although the byte count gives it no advantage. And the kernel that
matches the library's at the reference shape stops at nine tenths of it at
head dimension 128, where every 128-row configuration has its threads at 255
registers. Registers and spills are not the whole account of a kernel's
speed. What the table supports as advice is modest: give a 64-row tile 4
warps, give a 128-row tile at head dimension 128 its 8, and run the sweep
before trusting either rule on another chip.

### Limits of the Compiler <a id="subsec_lm_hw_compiler_limits" name="subsec_lm_hw_compiler_limits"></a>

We began with a compiled loop that was nearly six times faster than the
eager one and thirteen times slower than a fused kernel. What did the
compiler do, and why did it stop there? `inductor_kernels` runs the compiled
loop under the profiler and lists the kernels that one call launches.
Inductor, the part of `torch.compile` that generates kernels
(Ansel et al., 2024), names each of its kernels after the
operations it fused, so the names are a record of its decisions.

<a id="kernels-inductor-kernels" name="kernels-inductor-kernels"></a>

```python
%%tab pytorch
d2l.inductor_kernels(torch.compile(d2l.chunked_causal_attention), q, k, v)
```

Of 167 launches, 19 remain. Sixteen are matrix products from the library,
one for the scores and one for the weighted values of each of the eight
chunks. The other three are kernels that Inductor generated, and between
them they hold the softmax arithmetic of all eight chunks: the mask, the
maxima, the exponentials, the sums and the rescaling. This is fusion as
[Section 13.3](19_chapter_computational-performance.md#sec_compilation) described it, and it removes most of the traffic
of the eager loop. But look at what it implies. A reduction kernel that
serves eight chunks needs the scores of all eight at once. The compiled
program therefore computes all the scores first, 3.2 GB of them in bf16 at
this shape, then the softmax, then the eight products with the values. The
compiler has undone the chunking. The score matrix that the online softmax
was invented to avoid is back in memory, whole.

The reason lies in what a compiler of this kind can see. It fuses operations
that are elementwise or reductions, because for those one pass over the data
is known to suffice. A matrix product it hands to the library, as a closed
box with tiles of its own. To arrive at our kernel, it would have to open
two such boxes and tile them anew around the softmax between them, so that a
tile of scores is produced, consumed and forgotten inside one program. That
is a different algorithm, and it took its inventors a paper to find
(Dao et al., 2022). The option `mode='max-autotune'` does not
change this. It tries several tiles for each single product and leaves the
chain of products as it is (exercise [Autotuning the compiled loop](#ex_lm_hw_kernels-autotune)).

The division of labor is therefore clear. Chains of elementwise operations
and reductions belong to the compiler, which matched our RMSNorm kernel. A
kernel is worth writing by hand where a large intermediate result lies
between two matrix products and the algorithm allows it to be consumed tile
by tile.

Our kernel is a forward pass for a chip of 2022, and two lines of work go
beyond it. FlashAttention-3 (Shah et al., 2024) adapts the
same schedule to a faster chip. The ridge of the H100 lies at 295 FLOP/byte,
nearly twice ours, and by its authors' measurement FlashAttention-2 uses
only about 35% of that chip. The H100 has a unit that copies tiles from
memory into shared memory on its own, the Tensor Memory Accelerator. The new
kernel specializes its warps: some only issue such copies and the others
only compute, so that loading and arithmetic overlap, and the softmax of one
tile runs while the tensor cores multiply the next. The softmax, the
likeliest cause of the gap that we could not close, is hidden behind the
products. The paper reports up to 75% of the peak rate of the H100. Neither
the RTX 4090 nor the A100 has the copy unit, so this kernel stays prose
here.

The other line carries the idea to the rest of a training step, and the
clearest case is the loss. The head product writes one logit for every token
and every entry of the vocabulary. For 4,096 tokens of Qwen3-8B that is
$4{,}096 \times 151{,}936$ numbers, 2.5 GB in fp32, which the cross-entropy
then reads back several times. A fused implementation computes the logits
for a chunk of tokens, takes from them the loss and the gradient, and
discards them, so that the matrix of logits never exists as a whole. Liger
Kernel (Hsu et al., 2024) is a collection of Triton kernels
for training that contains this cross-entropy and fused versions of RMSNorm
and of the rotary position encoding. In each of them a large intermediate
result is consumed where it is produced.

### The Same Kernels on an A100 <a id="subsec_lm_hw_kernels_a100" name="subsec_lm_hw_kernels_a100"></a>

Everything measured in this section was measured on one RTX 4090. The A100
PCIe 40 GB of the previous section has 108 SMs instead of 128, an L2 cache
of 40 MB, a little more than half of ours, a higher ridge point of 201
FLOP/byte, and the same 256 KiB of registers in each SM. The measurements of
this section have not been repeated on it, and the cell below prints one
status line in place of a table. One thing we know about that chip without a
run. Its roof tile of 402, with 631 KiB of accumulators, fits the registers
even less than ours does, so its kernels depend on its L2 as ours do. That
is arithmetic on a datasheet, and it has three consequences that a run can
contradict.

The fixed 128 × 128 tile, which DRAM alone could feed at $64 \times 1.555$
TB/s, about 100 TFLOP/s, should run well above that rate. If it does not,
the L2 of the A100 is not doing for this kernel what ours does. The
saw-tooth of the same kernel should have teeth 384 or 512 columns apart and
432 columns apart on average, which is $108 \cdot 128 \cdot 128 / 4{,}096$.
The spacing is uneven because the tiles come 32 at a time, one column of
tiles for every 128 columns of the matrix, while a wave takes 108 of them,
so that a new wave begins after three or four columns of tiles. On our card
a wave is four columns of tiles, and the period is a clean 512. An average
of 864 columns would mean that an SM of the A100 holds two of these
programs. Finally, one head's keys and values, 1 or 2 MiB, are about 5% of
that L2 at most, so we expect our attention kernel near the library's
again. The bar that we set before any run is wider: within a factor of two
of the library's kernel at both shapes, and at least ten times faster than
the eager loop. A ratio outside these bounds would send us back to the
kernel. We make no prediction for the dip of the head product at 4,096 rows.
It belongs to one library's choice for one shape on one chip.

The measurements of this section, repeated on one A100 PCIe 40 GB, settle
all three. Until then the numbers of this section are those of an RTX 4090
and of no other chip.
<!-- campaign: lm-hw-a100-microbench-v1 -->

<a id="kernels-a100-twin" name="kernels-a100-twin"></a>

```python
%%tab pytorch
d2l.flash_sweep_table(d2l.hw_campaign_log('a100-microbench'))
```

An A100 will change the numbers of this section. It will not change what
they rest on: every product here had thousands of rows, and with thousands
of rows the roof is within reach, for a library's matrix routines on most
shapes and for sixty lines of Triton on attention, which no matrix routine
covers. Take the rows away and all of it is gone. A decode step multiplies
every weight matrix with one row for each user. For one user that is 1 FLOP
per byte, and for 64 users it is about 64: the only reuse in a decode step
is the reuse across users, and no tile, cache or compiler can add reuse that
the workload does not contain. What sets the speed then is the subject of
the next section, and the kernels that serve decoding, which
[Decode Attention Kernels](24_chapter_lm-12-inference.md#sec_lm_decode_kernels) writes in the vocabulary of this section,
start from that fact.

### Summary <a id="summary-2" name="summary-2"></a>

A kernel is a schedule of tiles through the memory hierarchy, and its speed
is set by how many FLOPs each byte takes part in while it is on the chip:
$T / b_\textrm{el}$ for a square tile of a matrix product. A tile that DRAM
alone could keep busy needs a side of $b_\textrm{el} R$ and accumulators
that grow with the square of the ridge point, more than the registers of an
SM hold on the RTX 4090 and on the A100. Kernels reach the roof because the
L2 cache keeps what the tiles that run together share: a fixed 128 × 128
tile runs at up to 163 TFLOP/s where DRAM could feed it at 61, and at 115
when its last wave is nearly empty. In Triton, fewer than sixty lines that
keep a tile of queries and the statistics of the online softmax in registers
match PyTorch's FlashAttention kernel at the reference shape and reach nine
tenths of it at the shape of Qwen3-8B. Attention does not keep the 97% of a
plain product: the library's kernel runs a little under nine tenths of the
datasheet rate, which at the reference shape is still about 75 times faster
than the same algorithm as a loop of framework operations. A compiler fuses
elementwise chains and reductions as well as we do by hand, it does not tile
a chain of matrix products across a softmax, and neither we nor the compiler
can help a product with one row.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_lm_hw_kernels-traffic" name="ex_lm_hw_kernels-traffic"></a>**The traffic of the loop.** Take the reference shape of this section,
   with 8 sequences, 4 key–value heads, 12,288 stacked query rows and chunks
   of 512 keys.
    1. List the operations in the loop body of `chunked_causal_attention`
       that read or write an array with one entry per score of a chunk, and
       the bytes each of them moves (such an array has 0.4 GB in bf16 and
       0.8 GB in fp32). Confirm the 11 GB per chunk quoted in the text.
    1. Predict the time of one call at 950 GB/s and compare it with the
       measured 105 ms. Which operations did your count leave out, and are
       they large enough to explain the difference?
    1. Repeat the count for the compiled loop, using the list of kernels
       that `inductor_kernels` printed: each array of scores or weights is
       now written once and read once or twice. Compare your prediction
       with the measured 18 ms.

1. <a id="ex_lm_hw_kernels-tile-shapes" name="ex_lm_hw_kernels-tile-shapes"></a>**Shapes of a tile.**
    1. Show that among all tiles with a given number of accumulators
       $T_m T_n$, the square one has the largest intensity.
    1. The compiled loop ran one of its products with a library tile of
       256 × 128. What is its intensity in bf16, and at which rate could
       DRAM feed it on the RTX 4090?
    1. Operands of 8 bits have $b_\textrm{el} = 1$, and the previous
       section measured the 8-bit peak rate at twice the bf16 rate. Show
       that the tile demanded by [Eq. 22.2.1](#eq_lm_hw_tile_roof) has the same
       side and the same accumulators as for bf16. Explain in one sentence
       why a narrower format does not make the roof easier to reach.

1. <a id="ex_lm_hw_kernels-long-context" name="ex_lm_hw_kernels-long-context"></a>**Keys and values at a long context.** Consider Qwen3-8B on one sequence
   of 32,768 tokens with the kernel of this section and 128-row query tiles.
    1. How often does the kernel read the keys and values of a head, and
       what is its intensity against DRAM?
    1. How many bytes are the keys and values of one head, and those of all
       8 key–value heads? Compare both with the 72 MiB of the L2.
    1. [code] Suppose that programs start in the order of the launch grid,
       so that the query tiles of one head come before those of the next.
       Explain why this order matters for the conclusion you draw from the
       previous part. Then time the kernel at 4,096 and at
       32,768 tokens with `d2l.attention_inputs` and `d2l.Benchmark`, and
       compare the two rates in useful FLOPs.

1. <a id="ex_lm_hw_kernels-wave" name="ex_lm_hw_kernels-wave"></a>[code] **One tile too many.** Let $n_\textrm{SM}$ be the number of SMs of
   your GPU (128 on an RTX 4090, 108 on an A100).
    1. `d2l.tile_matmul` uses a tile of 128 × 128. For $K = 4{,}096$ and
       $N = 128$, how many tiles and how many waves does a product with
       $M = 128\\, n_\textrm{SM}$ rows have? And one with 128 rows more?
    1. Predict the ratio of the two times, then measure it with
       `d2l.Benchmark`.
    1. Run the larger product with `tile=(128, 64)`. How many tiles are
       there now, and what do you measure? State what a kernel with a
       choice of tiles should do at this shape.
    1. In the wave experiment of this section, every 128 columns of
       $\mathbf{B}$ add 32 tiles. For a chip with 108 SMs that holds one
       program per SM, at which numbers of columns does a new wave begin?
       Show that the teeth of the saw-tooth are 384 or 512 columns apart
       and 432 apart on average. Which of the first five is the deepest?

1. <a id="ex_lm_hw_kernels-occupancy" name="ex_lm_hw_kernels-occupancy"></a>**Occupancy of the attention kernel.** Use the register counts of the
   spill table at the reference shape.
    1. How many programs of the configuration 64 × 32 on 4 warps fit into
       the 65,536 registers of an SM? How many of the configuration
       128 × 128 on 8 warps?
    1. How many programs does the launch grid have for each of the two
       configurations at the reference shape, and how many waves do they
       make?
    1. With the causal skip, the program of query tile $i$ (counted from
       zero) reads the keys of the first $i + 1$ query tiles. What is the
       ratio of the longest program to the average one? Explain why wave
       quantization matters less for this kernel than for the fixed tile of
       a matrix product.

1. <a id="ex_lm_hw_kernels-backward" name="ex_lm_hw_kernels-backward"></a>**The backward pass.** [Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale) noted that
   FlashAttention stores only the log-normalizer $m + \log s$ of every query
   and recomputes the scores during backpropagation.
    1. Given the gradient with respect to the output, write the gradients
       with respect to $\mathbf{V}$, the scores, $\mathbf{Q}$ and
       $\mathbf{K}$ for one pair of a query tile and a key tile. Count the
       matrix products, including the one that recomputes the scores, and
       predict the ratio of backward to forward time.
    1. Which of these gradients are accumulated over query tiles, and which
       over key tiles? What does this mean for the rule that every program
       finishes its own tile, and how many kernels does a backward pass
       need?
    1. [code] The fused-attention tutorial of the Triton documentation
       contains a backward pass. Its kernels expect as many key–value
       heads as query heads, so expand the keys and values of the
       reference shape first (`repeat_interleave(3, dim=1)`). Time the
       forward and the backward kernel and compare the ratio with your
       prediction.

1. <a id="ex_lm_hw_kernels-autotune" name="ex_lm_hw_kernels-autotune"></a>[code] **Autotuning the compiled loop.** Compile
   `d2l.chunked_causal_attention` with `mode='max-autotune'`.
    1. Time it at the reference shape and list its kernels with
       `d2l.inductor_kernels`. Which lines of the list have changed, and
       which have not?
    1. Explain why no choice of tiles for a single matrix product can
       remove the 3.2 GB of scores that the compiled loop keeps in memory.
    1. Reduce the chunk to 64 keys and measure the time and the peak
       memory (`d2l.peak_memory`) of the eager and of the compiled loop.
       What changes for each of them, and why?

1. <a id="ex_lm_hw_kernels-fused-norm" name="ex_lm_hw_kernels-fused-norm"></a>**A norm fused into a projection.** A decoder layer applies RMSNorm and
   then the projection to queries, keys and values. Fusing the two saves one
   write of the normalized activations and one read.
    1. For 4,096 tokens of Qwen3-8B in bf16, compute the bytes that fusion
       saves and the time they take at 950 GB/s. Compare with the time of
       the projection at 160 TFLOP/s. How large can the gain be?
    1. Repeat the computation for one token. Which bytes dominate the step
       now?
    1. The norm of a row is a sum over all $K$ columns, while a tile of the
       product walks along $K$ in slabs. Describe a fused kernel that is
       correct. Must a program compute the norms of its rows before its
       first slab, or can it gather them during the walk and apply them at
       the end? (The gains multiply columns and the norms divide rows.) In
       either design, how often is the norm of one row computed across the
       tiles of that row, and from which level of memory are its bytes
       served?
    1. [code] Write the kernel, starting from the kernel behind
       `d2l.tile_matmul`, and measure it against the two separate kernels.

## Training, Prefill and Decode Workloads <a id="sec_lm_workload_hardware" name="sec_lm_workload_hardware"></a>

A language model meets a GPU in three ways. It is trained on it, it reads a
prompt on it, and it writes on it, one token at a time. We know something
about each. Training is large matrix products, and so is reading a prompt,
which [Workloads on the Roofline](19_chapter_computational-performance.md#subsec_hw-two-workloads) called *prefill*: both run on the
compute roof, at the peak arithmetic rate of the chip. Writing, or *decode*,
for one user is limited by memory bandwidth, because every token reads every
weight. Batching helps. A chip has a *ridge point*, the number of FLOPs that
it can perform in the time it reads one byte, which is 164 for an RTX 4090.
[Section 13.1](19_chapter_computational-performance.md#sec_perf_model) applied one weight matrix to a batch of tokens and
found that the product turns compute-bound between a batch of 128 and one
of 256, as the ridge point predicts. And [Section 22.2](#sec_lm_kernels) has just
shown how much care a kernel needs to reach the compute roof, and that all
of the care is in vain for a product with a single row.

A decoder multiplies one row per user. Is it enough, then, to collect 164
users and let the card run at its roof? Let us try the plan on Qwen3-8B and
one RTX 4090 of the box, the server with four such cards on which this
chapter measures ([Figure: Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in…](19_chapter_computational-performance.md#fig_pcie_topology)). The problem is real: with
one user the arithmetic units have nothing to do for more than 99% of a
step. The cure fails all the same. With many users the card runs out of
memory long before the batch reaches the ridge, because every user brings a
cache that nobody else can share.

The idea of this section is that training, prefill and decode sit on
different sides of the ridge and fill memory in different ways, so each is
bound by a different number of the same datasheet. We first write down what
each workload asks of a chip. Decode then gets most of our attention,
because it is where the peak rate, the bandwidth and the capacity of a chip
interact. One formula for the time of a decode step yields the batch at
which decode would turn compute-bound, the context length beyond which it
never does, and a straight line that relates what a user sees to what a GPU
produces. Finally we do for whole workloads what the previous two sections
did for single operations: we measure them on the box and ask how far a
model built from a datasheet can be trusted.

<a id="workload-hardware-imports" name="workload-hardware-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="workload-hardware-extras" name="workload-hardware-extras"></a>

```python
%%tab pytorch
import pandas as pd
```

The first cell takes the configuration of Qwen3-8B from the Hub, without its
weights, and two rows of the chip table of
[Section 22.1](#sec_lm_accelerator_design): the RTX 4090 that we measure, and the
A100 PCIe card with 40 GB that stands beside it as a datasheet. It uses the
class `ServingModel`, which this section builds step by step. We call it
once ahead of its derivation, to see where we are heading.

<a id="workload-hardware-opening" name="workload-hardware-opening"></a>

```python
%%tab pytorch
specs = d2l.chip_specs()
chip, a100 = specs.loc['RTX 4090'], specs.loc['A100 PCIe 40 GB']
cfg_8b, cfg_06b, cfg_moe = (d2l.hw_config(name) for name in (
    'Qwen/Qwen3-8B', 'Qwen/Qwen3-0.6B', 'Qwen/Qwen3-30B-A3B'))
m = d2l.ServingModel(cfg_8b, chip)
t_compute, t_memory, _ = m.decode_terms(b=1, L=2048)  # seconds
t_step = m.decode_step(b=1, L=2048)
print(f'Qwen3-8B weights in bf16: {m.weight_bytes() / 1e9:.1f} GB')
print(f'decode at b = 1, L = 2,048, datasheet bound: {t_step * 1e3:.1f} ms '
      f'per token ({1 / t_step:.0f} tokens/s)')
print(f'matrix units busy for {t_compute / t_step:.1%} of that step')
print(f'largest batch at L = 8,192 in 90% of {chip.mem_gb:.0f} GB: '
      f'b_max = {m.max_batch(8192)}')
```

In bf16 the weights occupy 16.4 GB of the card's 24 GB. By the datasheet, a
decode step for one user with 2,048 tokens of context takes at least 15.3
ms, which is 65 tokens per second, and the matrix units are busy for 0.6% of
it. With 8,192 tokens of context the largest batch that fits is four. The
chip is nearly idle at batch one and full long before batch 164. Which
number of the datasheet binds each workload, then?

### Requirements of the Three Workloads <a id="subsec_lm_hw_cards" name="subsec_lm_hw_cards"></a>

Of each workload we ask three things: how many FLOPs a step needs, how many
bytes it moves, and how many bytes the chip must hold. Whichever of the
three meets a limit of the chip first is the number that binds the workload.
All three are counted from a model's configuration. Parameters follow from
the shapes of the matrices, and bytes follow from the parameters. This
subsection does the counting and answers the three questions for prefill and
training. Decode has the next subsection to itself.

<!-- Figure slot: fig_lm_hw_three_workloads: the requirements of the three workloads (FLOPs per step, bytes moved, bytes held) placed against the ridge -->

#### Parameters and Bytes <a id="parameters-and-bytes" name="parameters-and-bytes"></a>

We collect the counts in the class `ServingModel` and add methods to it as
we need them. An instance holds a configuration and one row of the chip
table. From the row it takes the peak rate $P$ in FLOP/s, the memory
bandwidth $\beta$ in bytes per second and the capacity $C$. Of the capacity
it uses the fraction $\mu = 0.9$, as [The Sweep-Time Floor](#subsec_lm_hw_sweep_floor) did,
which leaves headroom for activations and for the allocator. The argument
`calib` will later replace the datasheet's rates by measured ones. The
remaining arguments are needed only at the very end.

<a id="workload-hardware-serving-model" name="workload-hardware-serving-model"></a>

```python
%%tab pytorch
class ServingModel:  #@save
    """Time and memory of serving a dense Qwen3 or Qwen3-MoE configuration
    (or DeepSeek-V3's, with MLA and a shared expert) on n_chips identical
    chips (a chip_specs row): weights of dtype_bytes, KV entries of
    kv_bytes (or kv_bytes_override bytes per token), held kv_copies times
    (MLA's latent split over heads by tensor parallelism: on every chip),
    the fraction mem_util of memory usable. A calibration (hw_calibrate)
    replaces the datasheet's FLOP/s and bandwidth by measured ones."""
    def __init__(self, cfg, chip, calib=None, dtype_bytes=2, kv_bytes=2,
                 mem_util=0.9, kv_bytes_override=None, n_chips=1,
                 kv_copies=1):
        self.cfg, self.calib = d2l._hw_cfg(cfg), dict(calib or {})
        self.n_chips, self.kv_copies = n_chips, kv_copies
        self.dtype_bytes, self.kv_bytes = dtype_bytes, kv_bytes
        self.kv_override = kv_bytes_override
        P, beta = d2l.hw_rates(chip, calib, dtype_bytes)  # FLOP/s, byte/s
        self.P, self.beta = n_chips * P, n_chips * beta
        self.C = n_chips * chip.mem_gb * 1e9 * mem_util  # usable bytes
```

First the parameters. Each layer has four attention projections and a gated
MLP of three matrices. With grouped-query attention the keys and values have
fewer heads than the queries, 8 against 32 in Qwen3-8B. A mixture of experts
([Section 11.7](17_chapter_transformers-02-scaling-laws.md#sec_moe)) replaces the MLP by $E$ smaller ones and a router that
sends each token to $K$ of them. `n_params` therefore returns two counts:
every parameter that the model holds, and the parameters that one token
uses. For a dense model the two agree. The branches for latent attention and
for shared experts serve an architecture that appears only in the last
comparison of this section.

<a id="workload-hardware-n-params" name="workload-hardware-n-params"></a>

```python
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def experts(self):
    """(E, K, d_ff of an expert, MoE layers); (1, 1, d_ff, 0) when dense."""
    c = self.cfg
    E = getattr(c, 'num_experts', 0) or 0
    if E <= 1:
        return 1, 1, c.intermediate_size, 0
    dense = set(getattr(c, 'mlp_only_layers', None) or [])
    n_moe = sum(1 for i in range(c.num_hidden_layers)
                if i not in dense and (i + 1) % c.decoder_sparse_step == 0)
    return E, c.num_experts_per_tok, c.moe_intermediate_size, n_moe

@d2l.add_to_class(ServingModel)  #@save
def n_params(self):
    """(total, active): every expert, or the K experts a token uses (and
    the shared experts every token uses)."""
    c, (E, K, f, n_moe) = self.cfg, self.experts()
    d, n_layers, d_h = c.hidden_size, c.num_hidden_layers, c.head_dim
    attn = 2 * d * d_h * (c.num_attention_heads + c.num_key_value_heads)
    norms = 2 * d_h + 2 * d  # query and key norms, two layer norms
    if d2l._hw_mla(c):  # MLA: queries, keys and values from latents
        attn, norms = d2l._hw_mla_params(c)
    S = getattr(c, 'n_shared_experts', 0) or 0  # used by every token
    embed = c.vocab_size * d * (1 if c.tie_word_embeddings else 2) + d
    base = (embed + n_layers * (attn + norms)
            + (n_layers - n_moe) * 3 * d * c.intermediate_size)
    return (base + n_moe * ((E + S) * 3 * d * f + d * E),
            base + n_moe * ((K + S) * 3 * d * f + d * E))
```

Next the bytes. Three numbers of a model matter here, and they are easily
confused: the bytes that the card must hold, the parameters that a token is
multiplied with, and the bytes that a step reads.

The card must hold every weight, `weight_bytes`. Qwen3-8B has 8.2 billion
parameters, which are 16.4 GB in bf16. A token is multiplied with fewer. The
input embedding is a table lookup, so `n_matmul` subtracts its 0.6 billion
parameters, and we write $N_\textrm{act}$ for the 7.6 billion that remain.
`n_body` also leaves out the output head, which a prefill needs for its last
position only. We write $N_\textrm{body}$ for this count, 6.95 billion for
Qwen3-8B. The bytes read have the cell after this one to themselves.

A fourth kind of byte belongs to the context and not to the model. The
key–value cache holds a key and a value for every layer, key–value head and
token ([Memory Capacity and the Hardware Roofline](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-memory)):
$k_\textrm{KV} = 2\\, n_\textrm{layers} H_\textrm{kv}\\, d_h\\, b_\textrm{el}$
bytes per token for $H_\textrm{kv}$ heads of width $d_h$ at $b_\textrm{el}$
bytes per number. (That section wrote $L$ for the number of layers. In this
chapter $L$ is the context length in tokens.) Qwen3-8B has 36 layers and 8
key–value heads of width 128, so in bf16 one token occupies
$2 \cdot 36 \cdot 8 \cdot 128 \cdot 2 = 147{,}456$ bytes. This is the 144
KiB per token of [The Sweep-Time Floor](#subsec_lm_hw_sweep_floor).

<a id="workload-hardware-bytes" name="workload-hardware-bytes"></a>

```python
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def weight_bytes(self):
    return self.n_params()[0] * self.dtype_bytes

@d2l.add_to_class(ServingModel)  #@save
def kv_bytes_per_token(self):
    c, k = self.cfg, self.kv_override
    if k is None and d2l._hw_mla(c):  # a latent and a rotary key per layer
        k = (c.num_hidden_layers * (c.kv_lora_rank + c.qk_rope_head_dim)
             * self.kv_bytes)
    elif k is None:
        k = (2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim
             * self.kv_bytes)
    return k * self.kv_copies

@d2l.add_to_class(ServingModel)  #@save
def n_matmul(self):
    """N_act: active parameters less a separate input embedding table."""
    c = self.cfg
    lookup = 0 if c.tie_word_embeddings else c.vocab_size * c.hidden_size
    return self.n_params()[1] - lookup

@d2l.add_to_class(ServingModel)  #@save
def n_body(self):
    """N_act less the LM head: the matrix parameters of the layers."""
    return self.n_matmul() - self.cfg.vocab_size * self.cfg.hidden_size
```

The third number is the weight bytes that one decode step reads: every
weight except the embedding table for a dense model, which is 15.1 GB for
Qwen3-8B, and fewer for a mixture of experts, by an amount that depends on
the batch. We return to the `coverage` argument when we need it.

<a id="workload-hardware-three-workloads-three-requirement-cards-1" name="workload-hardware-three-workloads-three-requirement-cards-1"></a>

```python
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def read_bytes(self, b, coverage=None):
    """Weight bytes one step of b tokens reads; coverage: the fraction of
    experts they touch (a number, a function of b, or None for uniform
    routing)."""
    c, (E, K, f, n_moe) = self.cfg, self.experts()
    lookup = 0 if c.tie_word_embeddings else c.vocab_size * c.hidden_size
    W = self.weight_bytes() - lookup * self.dtype_bytes
    if n_moe == 0:
        return W
    frac = coverage(b) if callable(coverage) else coverage
    if frac is None:
        frac = d2l.moe_expert_coverage(E, K, b) / E
    expert_bytes = 3 * c.hidden_size * f * self.dtype_bytes
    return W - n_moe * E * expert_bytes * (1 - frac)
```

#### Prefill <a id="prefill" name="prefill"></a>

Prefill runs a prompt of $n$ tokens through the model once and leaves behind
a cache and the logits of the last position. Each token is multiplied with
the matrices of every layer, the head runs once, and attention compares
every token with all earlier ones. For a model of width $d$ with a
vocabulary of $V$ tokens and $H$ query heads of width $d_h$, the FLOPs of a
prefill are

$$
F_\textrm{prefill}(n) \\;=\\; 2 N_\textrm{body}\\, n
\\;+\\; 2\\, n_\textrm{layers} H d_h\\, n^2 \\;+\\; 2 V d.
$$

The first term is the matrix products of the layers. The second is
attention: the scores and the weighted sums of the values cost
$4 n^2 d_h$ FLOPs per head without a mask, and half of that when a causal
mask lets a kernel skip the masked half. The third term is the head.
Dividing by $P$ gives the time, since prefill sits on the compute roof: its
products have $n$ rows, so they perform about $n$ FLOPs per byte of weights,
far above the ridge for any prompt beyond a few hundred tokens.

The quadratic term is the famous one. When does it matter? The two terms
that depend on $n$ are equal at the *crossover prompt length*

$$
n_\times \\;=\\; \frac{N_\textrm{body}}{n_\textrm{layers} H d_h}.
$$

A wide model has many matrix parameters for each attention dimension, so its
crossover comes late. Qwen3-8B has 36 layers and 32 query heads of width
128, and $6.95 \cdot 10^9 / (36 \cdot 32 \cdot 128)$ is about 47,000 tokens.
Far below the crossover the time of a prefill grows nearly in proportion to
the prompt, and what a chip needs for it is FLOP/s. Bandwidth hardly enters.
This is the reasoning behind accelerators that pair their arithmetic with
GDDR memory in place of HBM for the compute-bound part of inference.
NVIDIA's announced Rubin CPX is such a part.

`prefill_time` takes the larger of the time of the FLOPs and the time to
read the weights once and write the cache. The second wins only for prompts
shorter than about the ridge point, where the products have too few rows.

<a id="workload-hardware-prefill" name="workload-hardware-prefill"></a>

```python
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def prefill_time(self, n, b=1):
    """Seconds to prefill b prompts of n tokens up to the last position's
    logits: the larger of the FLOP time and the time to read the weights
    and write the cache."""
    c = self.cfg
    head = self.n_matmul() - self.n_body()  # V d, run on the last position
    attn = 2 * c.num_hidden_layers * c.num_attention_heads * c.head_dim * n**2
    flops = b * (2 * self.n_body() * n + 2 * head + attn)
    nbytes = self.read_bytes(b * n) + b * n * self.kv_bytes_per_token()
    return max(flops / self.P, nbytes / self.beta) + self.launch()

@d2l.add_to_class(ServingModel)  #@save
def prefill_crossover(self):
    """Prompt length at which attention FLOPs equal the FLOPs of the
    layers' matrix products."""
    c = self.cfg
    return self.n_body() / (c.num_hidden_layers * c.num_attention_heads
                            * c.head_dim)
```

#### Training <a id="training" name="training"></a>

Training needs every number of the chip at once, and one that is not on the
chip.

The FLOPs are familiar: about $6N$ per token for $N$ matrix parameters,
$2N$ in the forward and $4N$ in the backward pass
([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)), plus attention. We take the count from
`flops_per_token` of [Section 21.2](24_chapter_lm-04-pretraining.md#sec_lm_reference_model), with causal attention
counted at half, and correct it in two places for what our benchmark runs:
an untied input embedding is a lookup, and the chunked loss computes the
forward pass of the head twice.

The state is counted per parameter. Weights, gradients and both moments of
AdamW in bf16 take 8 bytes. The mixed recipe keeps the weights and gradients
in bf16 and adds master weights and both moments in fp32, which makes
$2 + 2 + 4 + 4 + 4 = 16$ bytes per parameter
(Rajbhandari et al., 2020). ([Memory of a Training Step](19_chapter_computational-performance.md#subsec_mp-anatomy)
counted 18, because its recipe keeps the gradients in fp32 as well.) The two
are different algorithms. A bf16 weight cannot absorb an update much smaller
than a hundredth of its own size, and the master copy exists to keep such
updates ([Section 5.5](10_chapter_builders-guide.md#sec_numerics)). On top of the state come the activations
that the forward pass keeps for the backward pass.

The memory traffic is the part that a count of FLOPs misses. After the
backward pass the optimizer of the pure recipe reads every weight, gradient
and moment and writes three of the four back, 14 bytes per parameter. The
mixed recipe moves 28. The update is elementwise, so it runs at the
bandwidth $\beta$ and gains nothing from the tensor cores. Our benchmark
below times the pure recipe, the cheaper of the two.

A second stream of bytes is easy to overlook. The loss works on logits in
fp32, of which Qwen3 has $V = 151{,}936$ per token. The head computes them,
the backward pass computes them a second time, and the softmax and its
gradient pass over them again. By our count each logit is read or written
about ten times. That is some 40 bytes per logit, 6 MB per token and 12 GB
for a step of 2,048 tokens, three quarters of what the weights of the whole
model occupy. This is a count and not a measurement. When we timed the loss
by itself during the build, it moved more bytes than the count says, and the
fits below change little when the constant is raised. The model keeps the
count.

The number that is not on the chip is the network. Once the state is spread
over several chips, every step also exchanges the gradients, $2N$ bytes in
bf16, which an all-reduce moves about twice for every replica, over the
links that the second half of this chapter examines.

`TrainStepModel` adds up the times of a step on one chip: the FLOPs at $P$,
the traffic of the optimizer and of the loss at $\beta$, and the launches,
to which we come below.

<a id="workload-hardware-train-model" name="workload-hardware-train-model"></a>

```python
%%tab pytorch
class TrainStepModel:  #@save
    """Seconds per training step on one chip: forward and backward at its
    FLOP/s, then one AdamW pass over the state at its bandwidth. Recipe
    'bf16_pure' keeps weights, gradients and both moments in bf16;
    'mixed16' adds fp32 master weights and fp32 moments."""
    state = {'bf16_pure': 8, 'mixed16': 16}  # bytes held per parameter
    traffic = {'bf16_pure': 14, 'mixed16': 28}  # bytes AdamW moves per one
    loss_bytes = 40  # per logit: about ten fp32 passes over the logits

    def __init__(self, cfg, chip, calib=None, recipe='bf16_pure'):
        self.cfg, self.chip, self.recipe = d2l._hw_cfg(cfg), chip, recipe
        self.serving = d2l.ServingModel(cfg, chip, calib)  # counts, rates
        self.N = self.serving.n_params()[0]

    def flops_per_token(self, s):
        """Chapter 21's count, less an untied input embedding (a lookup)
        plus the head's forward again (chunked_lm_loss recomputes it)."""
        c = self.cfg
        head = c.vocab_size * c.hidden_size
        lookup = 0 if c.tie_word_embeddings else head
        return (d2l.flops_per_token(c, T=s, causal_half=True)
                - 6 * lookup + 2 * head)
```

The method `mfu` reports *model FLOPs utilization* (MFU): the FLOPs that the
count assigns to the tokens processed in a second, divided by the peak rate
of the chip. Two conventions hide in that sentence. Our numerator counts
causal attention at half, where the previous chapter's printed MFU counts it
in full. Our denominator is the bf16 peak of the datasheet, not the rate
that the card was measured to reach. Whoever quotes an MFU should name both.

<a id="workload-hardware-train-step" name="workload-hardware-train-step"></a>

```python
%%tab pytorch
@d2l.add_to_class(TrainStepModel)  #@save
def step_time(self, b, s, ckpt=False):
    """b sequences of s tokens; ckpt recomputes the forward pass."""
    m = self.serving
    flops = self.flops_per_token(s) * b * s * (4 / 3 if ckpt else 1)
    logits = self.cfg.vocab_size * b * s  # each one moved in fp32 by the loss
    return (flops / m.P + (self.traffic[self.recipe] * self.N
                           + self.loss_bytes * logits) / m.beta
            + m.launch(passes=3))  # forward, and backward twice its kernels

@d2l.add_to_class(TrainStepModel)  #@save
def mfu(self, tokens_per_s, s):
    """Model FLOPs utilization against the datasheet's bf16 peak."""
    return d2l.mfu(tokens_per_s, self.cfg, self.chip.p16_tflops * 1e12,
                   T=s, causal_half=True)
```

#### Qwen3-8B on Two Chips <a id="qwen3-8b-on-two-chips" name="qwen3-8b-on-two-chips"></a>

We can now answer the three questions for Qwen3-8B on the two chips. The
A100 column, like every number for the A100 in this section, is computed
from a quoted datasheet. Nothing in it was measured.

<a id="workload-hardware-cards" name="workload-hardware-cards"></a>

```python
%%tab pytorch
s, n, L = 4096, 2048, 2048  # training sequence, prompt, decode context
cards = {}
for name, c in (('RTX 4090, datasheet', chip),
                ('A100 PCIe, datasheet', a100)):
    train, serve = d2l.TrainStepModel(cfg_8b, c), d2l.ServingModel(cfg_8b, c)
    state = {r: k * train.N / 1e9 for r, k in train.state.items()}  # GB
    cards[name] = {
        'train: GFLOP per token': train.flops_per_token(s) / 1e9,
        'train: state, pure bf16 (GB)': state['bf16_pure'],
        'train: state, mixed (GB)': state['mixed16'],
        'memory of the chip (GB)': c.mem_gb,
        'prefill: crossover n': serve.prefill_crossover(),
        f'prefill: {n:,} tokens (ms)': serve.prefill_time(n) * 1e3,
        'decode: k_KV (KiB per token)': serve.kv_bytes_per_token() / 2**10,
        f'decode: b = 1, L = {L:,} (ms)': serve.decode_step(1, L) * 1e3}
d2l.show_table(pd.DataFrame(cards))
```

Let us read the table one workload at a time. A training token costs 50
GFLOP at sequences of 4,096 tokens, and the state is 65.5 GB in pure bf16
and 131 GB in the mixed recipe. It fits neither card, by a factor of 1.6 at
best and more than 5 at worst. For training a model of this size, capacity
is the first number to check, and no amount of FLOP/s makes up for it. This
is also why our training measurements below keep the full width of the model
and only a few of its 36 layers.

Prefill holds little beyond the weights and reads them once, and what it
needs is $P$. The crossover prompt length is the 47,000 tokens that we
computed by hand, so for a prompt of a few thousand tokens attention adds a
few percent and the time is nearly proportional to the prompt. A prompt of
2,048 tokens takes at least 180 ms on the RTX 4090 and 95 ms on the A100, in
the ratio of their bf16 peaks, 165 and 312 TFLOP/s.

Decode at batch one does almost no arithmetic. It holds the weights and 144
KiB for every token of context, and it reads all of that at every step, so
its number is $\beta$: at least 15.3 ms against 9.9 ms, in the ratio of the
two bandwidths. One chip has three datasheet numbers, and each workload
reads a different one.

### The Decode Step <a id="subsec_lm_hw_decode_step" name="subsec_lm_hw_decode_step"></a>

Decode has two regimes and a wall, and one formula contains all three. Let
us derive it from the simplest assumption that could be right: a step takes
as long as the slower of its arithmetic and its memory traffic.

A step serves $b$ sequences, each with $L$ tokens of context, and produces
one new token for each of them. (We write $b$ for the batch, which
[Section 13.1](19_chapter_computational-performance.md#sec_perf_model) called $B$.) The arithmetic is $b$ tokens times the
matrix parameters, $2 N_\textrm{act}\\, b$ FLOPs. The memory traffic is what
[The Sweep-Time Floor](#subsec_lm_hw_sweep_floor) counted: the weights once, $W$ bytes
whatever the batch, and for each sequence its own cache of
$L k_\textrm{KV}$ bytes. And the bytes that are read must also fit, in the
usable part $\mu C$ of memory:

$$
t(b, L) \\;=\\; \max\left(\frac{2 N_\textrm{act}\\, b}{P},\\;
\frac{W + b L k_\textrm{KV}}{\beta}\right)
\quad\textrm{subject to}\quad W + b L k_\textrm{KV} \\;\le\\; \mu C.
$$

<p align="right">(22.3.1)</p>

<a id="eq_lm_hw_decode_step" name="eq_lm_hw_decode_step"></a>

The first argument of the maximum is the compute regime, the second is the
bandwidth regime, and the constraint is the wall. One simplification hides
in the notation. The formula writes $W$ twice, although a step of Qwen3-8B
reads 15.1 GB and the card holds 16.4 GB. The difference is the embedding
table of 1.2 GB, and the code keeps the two apart. At $b = 1$ the arithmetic
is negligible and the formula reduces to the single-stream bound of
[Workloads on the Roofline](19_chapter_computational-performance.md#subsec_hw-two-workloads), the bytes per token divided by $\beta$.
The formula is worth remembering, since later chapters build on it.
Yuan et al. (2024) survey the same roofline view of inference
across many models and chips.

The formula leaves out the arithmetic of attention itself, and it may. Let
$g$ be the number of query heads that share one key–value head. Each cached
number meets each of these $g$ heads in one multiplication and one addition,
so attention performs $2g$ FLOPs for every cached number and
$2g / b_\textrm{el}$ for every byte of cache that the step reads. For
Qwen3-8B, with $g = 4$ and two bytes per number, this is 4 FLOPs per byte,
against a ridge of 164. Attention's time is the time of its reads, which the
second term already counts.

The formula also takes a common phrase apart. "Decode is memory-bound" is
true, and it means two different things. At a small batch the memory in
question is the weights, and batching shares them, since one read serves
every sequence. At a long context it is the caches, and batching shares
nothing ([Batched Decoding](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-batching)). The first kind of memory-bound
decode gets cheaper per token with every user who joins. The second does
not.

The names `eta_kv` and `launch` in the next cell belong to the calibration
further down. Until then they are one and zero.

<a id="workload-hardware-decode-step" name="workload-hardware-decode-step"></a>

```python
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def decode_terms(self, b, L, coverage=None):
    """Seconds of one decode step of b sequences at context L: matrix
    products, memory reads (weights, then every sequence's cache), and the
    launch term of a calibrated chip."""
    t_compute = 2 * self.n_matmul() * b / self.P
    eta_kv = self.calib.get('eta_kv', 1.0)  # fitted cache-read efficiency
    t_memory = (self.read_bytes(b, coverage) / self.beta
                + b * L * self.kv_bytes_per_token() / (eta_kv * self.beta))
    return t_compute, t_memory, self.launch()

@d2l.add_to_class(ServingModel)  #@save
def decode_step(self, b, L, coverage=None):
    t_compute, t_memory, t_launch = self.decode_terms(b, L, coverage)
    return float(np.maximum(t_compute, t_memory)) + t_launch  # NaN stays

@d2l.add_to_class(ServingModel)  #@save
def max_batch(self, L):
    """Largest b whose weights and caches fit (derivation D2)."""
    free = self.C - self.weight_bytes()
    return max(0, int(free // (L * self.kv_bytes_per_token())))
```

#### Batch and Context Limits <a id="batch-and-context-limits" name="batch-and-context-limits"></a>

At which batch does a step turn compute-bound? We set the two arguments of
the maximum equal and solve for $b$. With the ridge point $R = P / \beta$
this gives

$$
b^\ast \\;=\\; \frac{W}{2 N_\textrm{act} / R \\;-\\; L k_\textrm{KV}}.
$$

<p align="right">(22.3.2)</p>

<a id="eq_lm_hw_b_star" name="eq_lm_hw_b_star"></a>

It is instructive to read the denominator as a budget. $2 N_\textrm{act} / R$
is the number of bytes that memory delivers in the time that the matrix
units spend on one token. Every sequence in the batch contributes this many
bytes of reading time and uses $L k_\textrm{KV}$ of them on its own cache.
What is left over goes toward the weights, and $b^\ast$ is the number of
sequences whose leftovers add up to $W$.

Take no context at all, $L = 0$, and bf16 weights. The step reads two bytes
for each of the $N_\textrm{act}$ parameters, so $W = 2 N_\textrm{act}$ and
$b^\ast = R$. The batch at which decode turns compute-bound is the ridge point,
counted in sequences. [Section 13.1](19_chapter_computational-performance.md#sec_perf_model) found this turn for one
matrix, between a batch of 128 and one of 256, and it now holds for a whole
model. With enough context, on the other hand, nothing is left over. Beyond
the critical context

$$
L_\textrm{crit} \\;=\\; \frac{2 N_\textrm{act}}{R\\, k_\textrm{KV}}
$$

<p align="right">(22.3.3)</p>

<a id="eq_lm_hw_l_crit" name="eq_lm_hw_l_crit"></a>

every sequence brings more cache than its arithmetic covers, and no batch,
however large, makes the step compute-bound.

For Qwen3-8B on the RTX 4090 the case is small enough to compute by hand. A
step reads 15.1 GB of weights, so the budget is 15.1 GB divided by 164,
which is 92 MB per sequence, and one token of context uses 144 KiB of it.
The budget is spent after about 630 tokens.

`L_crit` and `b_star` compute the two quantities, and `max_batch` above gave
the wall. Since $L_\textrm{crit}$ is inversely proportional to
$k_\textrm{KV}$, a cache a tenth the size moves it tenfold, which is one of
the reasons for the cache compression of [Shrinking the KV Cache](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache-reduction).

<a id="workload-hardware-b-star" name="workload-hardware-b-star"></a>

```python
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def L_crit(self):
    """Context beyond which no batch makes decode compute-bound."""
    k = self.kv_bytes_per_token() / self.calib.get('eta_kv', 1.0)
    return 2 * self.n_matmul() / (self.P / self.beta * k)

@d2l.add_to_class(ServingModel)  #@save
def b_star(self, L):
    """Batch at which decode turns compute-bound (inf beyond L_crit)."""
    k = self.kv_bytes_per_token() / self.calib.get('eta_kv', 1.0)
    slack = 2 * self.n_matmul() / (self.P / self.beta) - L * k
    return self.read_bytes(1) / slack if slack > 0 else math.inf
```

The next cell evaluates the limits for Qwen3-8B on both chips and for
Qwen3-0.6B, a model with 1.2 GB of weights, on the RTX 4090.

<a id="workload-hardware-decode-limits" name="workload-hardware-decode-limits"></a>

```python
%%tab pytorch
contexts = (512, 2048, 8192)
models = {'8B, RTX 4090': (cfg_8b, chip), '8B, A100 PCIe': (cfg_8b, a100),
          '0.6B, RTX 4090': (cfg_06b, chip)}
limits = {}
for name, (cfg, c) in models.items():
    sm = d2l.ServingModel(cfg, c)
    limits[name] = {'ridge R (FLOP/byte)': sm.P / sm.beta,
                    'L_crit (tokens)': sm.L_crit(),
                    'L_crit, embedding counted':
                        sm.L_crit() * sm.n_params()[1] / sm.n_matmul(),
                    'b* at L = 0': sm.b_star(0),
                    'b* at L = 512': sm.b_star(512)}
    for L in contexts:
        limits[name][f'b_max at L = {L:,}'] = sm.max_batch(L)
    assert all(sm.max_batch(L) < sm.b_star(L) for L in contexts)  # W3
print('from the datasheets (b* infinite: none)')
d2l.show_table(pd.DataFrame(limits).replace(math.inf, 'none'), digits=0)
```

The first row is the ridge point of each chip, and the fourth row repeats
it: at $L = 0$, $b^\ast$ equals $R$, as derived. $L_\textrm{crit}$ is 626
tokens for Qwen3-8B on the RTX 4090 and 512 tokens by the datasheet of the
A100. The row below counts the embedding table among the multiplied
parameters, as one does when the parameter count comes from a model card;
the answer moves by less than a tenth. For Qwen3-0.6B the critical context
is 63 tokens. The small model has a fourteenth of the weights and more than
three quarters of the cache per token, 112 KiB, so its budget is spent after
one paragraph of text.

Now compare $b^\ast$ with the wall. At 512 tokens of context the RTX 4090 would
turn compute-bound at a batch of 898, and it holds 69. At 2,048 tokens no
such batch exists and the card holds 17. At 8,192 tokens it holds 4. The
cell asserts that the wall comes first at every context of the table, on
both chips and for both models. If one result of this section is to be
remembered, it is this one. At the context lengths that a conversation or a
document produces, decode never reaches the compute roof. It is bound by
bandwidth until it is stopped by capacity.

The result has two conditions, and each is a way out. The formula assumes
one new token for each sequence in a step. A step that verifies several
drafted tokens at once does more arithmetic for the same bytes, which a
later chapter exploits. And it assumes a cache of this size: a smaller cache
per token moves both $L_\textrm{crit}$ and the wall.

#### Mixtures of Experts <a id="subsec_lm_hw_moe_bytes" name="subsec_lm_hw_moe_bytes"></a>

The three numbers that we kept apart in the first subsection were nearly
one number for a dense model: 8.2 billion parameters held, 7.6 billion
multiplied, and two bytes read for each of the latter. A mixture of experts
pulls them apart, and that is its purpose. All experts must be held, so the
total parameters set the capacity. A token is multiplied with $K$ experts
only, so the active parameters set the FLOPs ([Section 11.7](17_chapter_transformers-02-scaling-laws.md#sec_moe)). The bytes
of a step fall between the two, at a place that depends on the batch,
because different tokens choose different experts.

Let us start from a particularly simple router and check it against a real
one afterwards. Suppose each of $b$ tokens picks its $K$ experts out of $E$
uniformly at random and independently of the others. One token misses a
given expert with probability $1 - K/E$, and all of them miss it with
probability $(1 - K/E)^b$. The expected number of experts that the step
reads in a layer is therefore

$$
E \left(1 - (1 - K/E)^b\right).
$$

Qwen3-30B-A3B has $E = 128$ and $K = 8$. One token touches 8 experts, 11
tokens touch half of them, and 64 tokens touch all but two. The sparsity
that makes a single stream fast is used up by a modest batch.

<a id="workload-hardware-moe-coverage" name="workload-hardware-moe-coverage"></a>

```python
%%tab pytorch
def moe_expert_coverage(E, K, b):  #@save
    """Expected number of distinct experts that b tokens touch when each
    picks K of E uniformly (and independently of the others)."""
    return E * (1 - (1 - K / E)**b)
```

Real routers are not uniform, so we recorded one. The router of
Qwen3-30B-A3B, a model of 48 layers, read 1,536 documents from the
validation split of FineWeb-Edu, the corpus of [Chapter 20](24_chapter_lm-03-data.md#chap_lm_data), and
64 windows of the source code among the held-out texts of
[Section 18.4](24_chapter_lm-01-pretrained.md#sec_lm_scoring), each cut to 256 tokens. For every sequence and
layer we keep the eight experts chosen at the last position, the position
that a decode step computes. The coverage at batch $b$ is the number of
distinct experts in the union of $b$ sequences drawn at random, averaged
over the layers; the band in the plot spans 5 to 95% of 200 draws. The model
has 61 GB of weights and ran split layer by layer over the four cards of the
box, so the cell loads the recorded result and runs nothing.

<a id="workload-hardware-moe" name="workload-hardware-moe"></a>

```python
%%tab pytorch
cov = d2l.hw_moe_coverage('box')
d2l.plot_coverage(cov, d2l.moe_expert_coverage)
```

The measured router touches fewer experts than the formula at every batch
above one. A batch of 8 prose sequences touches 0.8 of the uniform count and
a batch of 8 code sequences 0.65; at 64 the ratios are about 0.7 and 0.6.
Sequences of one kind of text share experts, code more than prose, and the
gap does not close at the largest batches that we drew.

How many bytes is that? The next cell evaluates `read_bytes` and the step
time for Qwen3-30B-A3B at 2,048 tokens of context, with the uniform formula
and with the measured coverage of prose. The times are not measurements.
They apply the datasheet bandwidth of one RTX 4090 to the bytes read, as if
the card had room for 61 GB, which it has not.

<a id="workload-hardware-moe-bytes" name="workload-hardware-moe-bytes"></a>

```python
%%tab pytorch
moe = d2l.ServingModel(cfg_moe, chip)
L = 2048
rows = {}
for b in (1, 8, 64):
    rows[b] = dict(uniform_gb=moe.read_bytes(b) / 1e9,
                   measured_gb=moe.read_bytes(b, cov.coverage) / 1e9,
                   uniform_ms=moe.decode_step(b, L) * 1e3,
                   measured_ms=moe.decode_step(b, L, cov.coverage) * 1e3)
table = pd.DataFrame(rows).T.dropna(axis=1)  # measured: NaN while pending
d2l.show_table(table.rename_axis('b'), headers={
    'uniform_gb': 'GB, uniform', 'measured_gb': 'GB, measured',
    'uniform_ms': 'ms, uniform', 'measured_ms': 'ms, measured'})
```

One stream reads 6.1 GB of the 61 GB. That is less than half of what the
dense Qwen3-8B reads per token, in a model nearly four times its size, and
the predicted step is 6.2 ms where the dense model needed 15.3. At a batch
of 8 the step reads 21 GB where uniform routing would read 26, and at 64 it
reads 42 GB where the formula says 60, which is nearly everything. There the
real router saves about a quarter of the step, 55 against 72 ms. A mixture
of experts thus needs three numbers where a dense model needs one:
its total parameters for capacity, its active parameters for FLOPs, and its
coverage at the batch in question for bytes. Exercise
[The decode limits of a mixture of experts](#ex_lm_hw_work-moe-limits) derives the limits that follow.

### Calibration and Measurement <a id="subsec_lm_hw_calibrate" name="subsec_lm_hw_calibrate"></a>

So far every number came from a datasheet and a configuration. Is any of it
right? We now measure the three workloads on one card of the box and
compare. The protocol is that of [Measurements of One Chip](#subsec_lm_hw_measure): medians of
repeated timings taken on the GPU, tables from a recorded run, and under
each table a live check that repeats a few points on your GPU and from which
we draw no conclusion.

The first step replaces the datasheet's $P$ and $\beta$ by what this card
delivers. `hw_calibrate` reads three numbers from the microbenchmarks of the
previous two sections. $P_\textrm{eff}$ is the fastest bf16 product in the
shape sweep of [The Shapes a Transformer Multiplies](#subsec_lm_hw_gemm_shapes). $\beta_\textrm{eff}$ is
the rate of the largest copy among the bandwidth measurements of
[Measurements of One Chip](#subsec_lm_hw_measure), with read and write both counted.
$\alpha_k$ is the fixed cost of one kernel inside a CUDA graph: the
intercept of the line $t(s) = \alpha + s / \beta$ of
[The Memory Hierarchy](19_chapter_computational-performance.md#subsec_hw-bytes), fitted by least squares to the copy times against
their sizes.

<a id="workload-hardware-hw-calibrate" name="workload-hardware-hw-calibrate"></a>

```python
%%tab pytorch
def hw_calibrate(device=None, log=None):  #@save
    """The chip as measured: P_eff_bf16 (FLOP/s), beta_eff (byte/s),
    alpha_k (seconds per kernel in a CUDA graph), the GPU, and the
    all-reduce's alpha_ar and beta_ar (None until 22.5's fit is committed).
    From log, the box-microbench tables, or measured now on device (about
    half a minute); None without a GPU or a committed log."""
    tables = d2l._calib_tables(log, device)  # copies by size, bf16 products
    if tables is None:
        return None
    copy, bf16_tflops, gpu = tables
    alpha_k, _, _ = d2l.fit_alpha_beta(2 * copy.bytes, copy.ms / 1e3)
    return dict(P_eff_bf16=bf16_tflops.max() * 1e12,  # the best product
                beta_eff=copy.gbs.iloc[-1] * 1e9,  # the largest copy
                alpha_k=alpha_k,  # the intercept: one kernel's fixed cost
                gpu=gpu, **d2l._calib_allreduce())  # None before 22.5
```

<a id="workload-hardware-calibrate" name="workload-hardware-calibrate"></a>

```python
%%tab pytorch
calib = d2l.hw_calibrate(log=d2l.hw_box_log('box-microbench'))
d2l.show_calib(calib, chip, live=d2l.hw_calibrate())
```

The best product runs at 172 TFLOP/s, 4% above the datasheet. This is no
error of measurement. A datasheet peak is a rate at one clock, and during
the shape sweep the card chose clocks above the datasheet's 2.52 GHz. The
160 TFLOP/s of [Section 22.1](#sec_lm_accelerator_design) belong to another
product, the one with 8,192 rows and columns. A large copy moves about 920
GB/s, 91% of the datasheet, and a kernel in a CUDA graph costs 0.8 µs before
it has moved a byte. (The line about the all-reduce is for the second half
of the chapter.)

#### Three Benchmarks <a id="three-benchmarks" name="three-benchmarks"></a>

Each workload gets a benchmark of a dozen lines. All three build the model
from its configuration with random weights, so nothing is downloaded, and
all three return a median and a median absolute deviation in milliseconds.

The decode benchmark times one step, in which each of $b$ sequences attends
with one new token over a cache of $L$ tokens. The cache is preallocated and
full, so the step reads every cached byte once, and the step is replayed
from a CUDA graph, so no Python runs between its kernels. One detail
deserves a warning if you measure your own machine. Given a mask, the
default attention path of the Transformers library copies each cached key
and value once for every query head of its group, four times for Qwen3-8B.
No serving kernel does that, and the harness avoids the path.

<a id="workload-hardware-decode-bench" name="workload-hardware-decode-bench"></a>

```python
%%tab pytorch
def hw_decode_bench(model, b, L, steps=64):  #@save
    """Milliseconds per decode step of b sequences at context L: median
    and MAD over steps replays of one CUDA graph."""
    token = torch.randint(model.config.vocab_size, (b, 1), device='cuda')
    with torch.inference_mode():
        cache, refill = d2l.hw_static_cache(model, b, L)
        position = torch.tensor([L], device='cuda')

        def step():  # the cache holds L tokens again: every replay is alike
            refill()
            model(token, past_key_values=cache, cache_position=position,
                  logits_to_keep=1)
        times = d2l._hw_time(step, steps, max_inner=1)  # events, graph
    ms, mad = d2l._hw_stats(times)  # median and MAD
    return dict(ms=ms, mad=mad)
```

The prefill benchmark runs one prompt of random tokens through the forward
pass and keeps the logits of the last position only, with `hf_prefill` of
[Section 18.1](24_chapter_lm-01-pretrained.md#sec_lm_hf_models). The interval ends when those logits exist. We
call this quantity the *prefill time*. The time to first token of a service
is longer, by tokenization and by the time that a request waits in a queue.

<a id="workload-hardware-prefill-bench" name="workload-hardware-prefill-bench"></a>

```python
%%tab pytorch
def hw_prefill_bench(model, n, b=1, repeats=5):  #@save
    """Milliseconds to prefill b random prompts of n tokens: median and MAD
    after one warm-up."""
    ids = torch.randint(model.config.vocab_size, (b, n), device='cuda')
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for _ in range(1 + repeats):
        start.record()
        out = d2l.hf_prefill(model, ids, n, keep=1)[0]
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop))
        del out
    ms, mad = d2l._hw_stats(times[1:])  # median and MAD
    return dict(ms=ms, mad=mad)
```

The training benchmark runs a forward pass, a backward pass and a fused
AdamW step in pure bf16 on random tokens. The loss is computed chunk by
chunk with `chunked_lm_loss` of [Section 21.1](24_chapter_lm-04-pretraining.md#sec_lm_data_path), because the
logits of 4,096 tokens alone would occupy 1.2 GB in bf16 and twice that in
fp32. Since the full training state does not fit the card, the Qwen3-8B
series keeps the full width and one, two or three of the 36 layers. The time
of a step should then be linear in the number of layers, and we check that
it is before we extrapolate.

<a id="workload-hardware-train-bench" name="workload-hardware-train-bench"></a>

```python
%%tab pytorch
def hw_train_bench(model, b, s, repeats=10, warmup=3, chunk=2048):  #@save
    """Milliseconds per training step on b random sequences of s tokens:
    median and MAD."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    ids = torch.randint(model.config.vocab_size, (b, s + 1), device='cuda')

    def step():
        hidden = model.model(input_ids=ids[:, :-1]).last_hidden_state
        loss, n = d2l.chunked_lm_loss(hidden, model.lm_head.weight,
                                      ids[:, 1:], chunk=chunk)
        (loss / n).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    times = d2l._hw_time(step, repeats, graph=False, max_inner=1,
                         warmup=warmup)  # CUDA events around eager steps
    ms, mad = d2l._hw_stats(times)  # median and MAD
    return dict(ms=ms, mad=mad)
```

#### The Grid and a Control <a id="the-grid-and-a-control" name="the-grid-and-a-control"></a>

The recorded run covers a grid of points: decode of Qwen3-8B at batches from
1 to 64 and contexts of 512, 2,048 and 8,192 tokens, and decode of
Qwen3-0.6B; prefill of both models for prompts from 256 to 16,384 tokens;
training of the truncated Qwen3-8B on one and two sequences of 2,048 tokens,
and of the whole Qwen3-0.6B. A point whose weights and caches exceed 90% of
the card, by `max_batch`, is cut and listed.

<a id="workload-hardware-grid" name="workload-hardware-grid"></a>

```python
%%tab pytorch
grid = d2l.hw_workload_grid('box')
```

The run has 51 points. Six points of the Qwen3-8B grid and one of Qwen3-0.6B
do not exist because the card is full: this is the wall of the previous
subsection, met by a benchmark.

The output then turns to launches. In PyTorch's default *eager* execution,
Python launches every kernel. An eager decode step takes twice as long as
the replayed graph for Qwen3-8B and seven times as long for Qwen3-0.6B. An
eager step of a small model measures the CPU.

Prefill and training we nevertheless run eagerly, as they are run in
practice. Each of their kernels works on hundreds or thousands of rows, so
for a large model the launches are a small share of the step. For a small
model they are not, and the line about the launch floor says how much. A
copy of each model with the same layers and kernels but a width of 256,
which the output calls a narrow twin, leaves the GPU almost nothing to do,
so its time is the time that the CPU needs to launch the kernels. This
*launch floor* is about 35 ms for a prefill of Qwen3-8B and about 100 ms
for a training step of Qwen3-0.6B. No prompt, however short, is prefilled
faster than its floor.

Do random weights behave like trained ones? The control times Qwen3-8B at
$b = 1$ and $L = 2{,}048$ three times in a row: with random weights, with
the released weights from the Hub, and with random weights again. The two
random arms measure the noise between runs.

<a id="workload-hardware-real-weights" name="workload-hardware-real-weights"></a>

```python
%%tab pytorch
control = d2l.hw_weight_control('Qwen/Qwen3-8B', b=1, L=2048)
```

All three arms take 19.3 ms and run the same 2,189 kernels. The released
weights differ from the random ones by a few microseconds, less than the
noise. For a dense model the GPU does not know whether the weights mean
anything, and this is what permits the chapter to work from configurations.
A router is the exception, since its choices are what it has learned, which
is why we recorded a trained one above.

The control has also produced our first comparison with the datasheet: 19.3
ms measured, where the opening cell computed a bound of 15.3. Four
milliseconds, a fifth of the measured step, are unaccounted for. Which
assumption of the model is responsible?

#### Four Models of a Step <a id="subsec_lm_hw_model_ladder" name="subsec_lm_hw_model_ladder"></a>

We answer with four models, each of which adds one term to the one before,
and we score every model on points that it has not seen.

- **M0** is the datasheet roofline: the formulas above with the rates of the
  chip table.
- **M1** replaces $P$ and $\beta$ by the measured $P_\textrm{eff}$ and
  $\beta_\textrm{eff}$.
- **M2** adds the launches, which are measured and not fitted. A decode step
  in a CUDA graph costs its number of kernels times $\alpha_k$, and an eager
  step takes at least its launch floor.
- **M3** adds three fitted factors: $\eta_\textrm{compute}$ scales
  $P_\textrm{eff}$ for the kernels that a model really runs,
  $\eta_\textrm{kv}$ scales the rate at which the attention kernel reads the
  cache, and $\kappa$ scales $\alpha_k$.

The three parameters of M3 are fitted on every third point of the grid, 17
of the 51. All errors below are errors on the other 34. The method `launch`
is the term that M2 adds to a step, and `fit_workload_models` then fits and
scores the four models.

<a id="workload-hardware-launch" name="workload-hardware-launch"></a>

```python
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def launch(self, passes=1):
    """Kernel cost of passes forward passes on a calibrated chip (M2):
    kernels per forward times alpha_k (times a fitted kappa in M3)."""
    k = self.calib
    return (passes * k.get('kernels_per_step', 0) * k.get('alpha_k', 0.0)
            * k.get('kappa', 1.0))
```

<a id="workload-hardware-ladder" name="workload-hardware-ladder"></a>

```python
%%tab pytorch
fits = d2l.fit_workload_models(grid, calib, chip)
```

Each entry of the table is the median and the largest relative error on the
held-out points. The datasheet roofline misses by a quarter to a third in
the median and by up to 95%. Now look at the second row. Replacing the
datasheet's rates by measured ones sounds like the most scientific of the
three improvements, and it helps one workload of the three. The median error
of decode falls from 27 to 20%, because decode waits for memory and the card
copies at 91% of its datasheet. Training does not change, and prefill gets
slightly worse, since the best product of the card is faster than its
datasheet and a real prefill is slower. The predictions of a datasheet are
bounds and err on the fast side, so a measured rate helps only where it is
lower than the datasheet's.

The roofline counts FLOPs and bytes. It does not count kernels, and the
third row shows what the omission costs. With the measured launches the
largest error falls from between 60 and 95% to between 30 and 40%, and the
median error of decode falls again, from 20 to 12%. Our batch-one step is a
good example. Reading 15.1 GB at the measured 920 GB/s takes 1.4 ms longer
than at the datasheet rate, which is the contribution of M1. The 2,189
kernels of the step at 0.8 µs each come to 1.8 ms, the contribution of M2.
Three of the four missing milliseconds are found without fitting anything.

M3 brings the median error to 3% for training and decode and 9% for prefill.
It predicts all 18 held-out points of Qwen3-8B within 15%, and 10 of 11 for
Qwen3-0.6B. The datasheet model manages none of them. Five more held-out
points are eager steps of Qwen3-0.6B for which the model's prediction is the
launch floor itself, as we measured it on the narrow copy. These points test
the floor and not the model, so the cell counts them separately: four of the
five are within 15%.

The two largest errors that remain both belong to Qwen3-0.6B, and at both
the model predicts too short a time. The output does not name the points.
The record of the run does. One is the prefill of 8,192 tokens, predicted
16% too short. That prompt lies beyond the small model's own crossover
length, where attention does more arithmetic than the matrix products. The
other is a training step, one of the five that the model can only bound by
the launch floor, and the floor is 30% below the measured step. The model
has no term for traffic that is neither weights nor cache: the activations
that every layer writes, the elementwise work between the products, and in
training the activations that are kept and read back. A small model, with
little arithmetic in each product, is where such an omission shows. We take
it to be the cause of both misses, although we have not added the term to
see.

What did the three parameters absorb? The products of a real model, and the
elementwise work around them, run at about 0.7 of the rate of the best
product. The attention kernel reads the cache at 0.95 of the copy rate. A
kernel in a real decode graph costs about twice the 0.8 µs of a bare copy.
These are properties of this card, this library and these shapes. A model
with three fitted numbers is a calibration, and we should expect to repeat
it on another chip and not to carry its numbers there.

The last lines of the output check the truncated training series. The time
of a step is a straight line in the number of layers to within 0.4 ms: 22.9
ms per layer plus 118 ms, for one sequence of 2,048 tokens. The intercept is
the part of the step that does not depend on the depth, mostly the head and
the loss, together with the optimizer's pass over the embedding and the
head, and it is as large as five layers. Extended to 36 layers the line
gives 0.94 s per step for the full Qwen3-8B. This is an extrapolation from
three measured depths to a step that no card with 24 GB can run, and M3
predicts 0.95 s for it. The step would process about 2,200 tokens per
second. At nearly 50 GFLOP per token this is an MFU of about two thirds, in
the two conventions named above. With two sequences the step takes about 1.8
s, a little less than twice as long.

### The Throughput-Interactivity Frontier <a id="subsec_lm_hw_frontier" name="subsec_lm_hw_frontier"></a>

The operator of a decode server controls one number, the batch. Each user
sees tokens arrive at the rate $u = 1/t$, the *interactivity*, and the GPU
produces $T_\textrm{gpu} = b/t$ tokens per second, its *throughput*. A
larger batch raises the second and lowers the first. At what rate is one
exchanged for the other?

In the bandwidth regime, the only one that we found to matter, a step takes
$t = (W + b L k_\textrm{KV}) / \beta$. Solving $u = 1/t$ for the batch gives
$b L k_\textrm{KV} = \beta / u - W$, and multiplying by $u$ we obtain

$$
T_\textrm{gpu} \\;=\\; \frac{\beta - W u}{L k_\textrm{KV}}.
$$

<p align="right">(22.3.4)</p>

<a id="eq_lm_hw_frontier" name="eq_lm_hw_frontier"></a>

The frontier is a straight line. It reaches $T_\textrm{gpu} = 0$ at
$u = \beta / W$, the single-stream bound, which no batch exceeds. Its slope
is $-W / (L k_\textrm{KV})$. For Qwen3-8B at 2,048 tokens of context the
slope is 50 in magnitude, so a user who accepts one token per second less
lets the card produce 50 more. The height of the line is proportional to
$1 / L$: a context four times as long gives a quarter of the throughput at
the same interactivity. Two things end the line. The compute roof caps it at
$T_\textrm{gpu} \le P / (2 N_\textrm{act})$, and capacity cuts it at
$b_\textrm{max}$. The cost of a token is read along the line, since a
million tokens take $10^6 / T_\textrm{gpu}$ GPU-seconds.
Pope et al. (2023) analyzed the trade between latency
and cost per token of large models in these terms.

<a id="workload-hardware-frontier-def" name="workload-hardware-frontier-def"></a>

```python
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def frontier(self, L, batches):
    """Per-user and per-GPU tokens/s at each context in L and batch in
    batches and at the capacity limit max_batch(L); regime 'bw', 'compute'
    or 'infeasible' (beyond max_batch)."""
    rows = []
    for L_i in np.atleast_1d(L):
        b_max = self.max_batch(int(L_i))
        for b in sorted(set(np.atleast_1d(batches)) | {max(b_max, 1)}):
            t_c, t_m, t_l = self.decode_terms(int(b), int(L_i))
            t = max(t_c, t_m) + t_l
            regime = ('infeasible' if b > self.max_batch(L_i) else
                      'compute' if t_c > t_m else 'bw')
            rows.append(dict(b=int(b), L=int(L_i), user_tps=1 / t,
                             gpu_tps=b / t / self.n_chips, regime=regime))
    return pd.DataFrame(rows)

@d2l.add_to_class(ServingModel)  #@save
def gpu_s_per_mtok(self, b, L):
    """GPU-seconds per million generated tokens at batch b, context L."""
    return 1e6 * self.decode_step(b, L) * self.n_chips / b
```

The next cell draws the line for Qwen3-8B on the RTX 4090 under M3 at three
contexts, each up to its $b_\textrm{max}$, with the interactivity on the
horizontal axis and the throughput on the vertical one. The measured decode
points of the grid are the dots. A launch time that is the same at every
batch acts like additional weight bytes, so the frontier of M3 is still a
straight line.

<a id="workload-hardware-frontier" name="workload-hardware-frontier"></a>

```python
%%tab pytorch
m_fit = d2l.ServingModel(cfg_8b, chip, calib=fits['calib']['Qwen/Qwen3-8B'])
front = m_fit.frontier(L=(512, 2048, 8192), batches=2**np.arange(8))
measured = d2l.plot_frontier(front, m_fit, measured=grid, fits=fits)
for L, p in measured.groupby('L'):  # W2: along b, per GPU up, per user down
    assert p.gpu_tps.is_monotonic_increasing, L
    assert p.user_tps.is_monotonic_decreasing, L
```

Along each series the throughput rises and the interactivity falls with the
batch, as the cell asserts. The compute roof lies at 8,200 tokens per second
with the fitted rate, about three times the throughput of the best point
that the card can hold at 512 tokens, so it caps nothing here. On the ten
held-out points the step time of the model lies between 7% below and 4%
above the measurement. That is close. It is not on the line, and the output
shows where the points leave it.

The step from one sequence to two adds between one and a little over two
milliseconds, about a millisecond more than the cache of the second sequence
explains. A kernel trace that we took during the build, and that this page
does not show, gives the cause. At $b = 1$ the library multiplies each
weight matrix with a vector, in a kernel that reads the weights at the copy
rate. From $b = 2$ on it switches to a matrix kernel for the tensor cores,
which splits each product into parts and adds them up afterwards, and which
reads the same bytes somewhat more slowly. The roofline counts bytes. Which
kernel reads them is decided by the library.

Each further sequence then costs more than the read of its cache: 0.12 ms
against the model's 0.09 at 512 tokens of context, 0.39 against 0.35 at
2,048 and 1.49 against 1.39 at 8,192. The excess is largest in relative
terms at the short context, about 40%, where the measured series bends to
the left of the line at large batches. We have not measured where it goes.

#### Cost along the Line <a id="cost-along-the-line" name="cost-along-the-line"></a>

What does batching do to the cost of a token? The cell evaluates three
points of the frontier under M3.

<a id="workload-hardware-gpu-seconds" name="workload-hardware-gpu-seconds"></a>

```python
%%tab pytorch
L = 2048
b_cap = m_fit.max_batch(L)
points = {f'interactive, b = 1, L = {L:,}': (1, L),
          f'capacity limit, b = {b_cap}, L = {L:,}': (b_cap, L),
          'short context, b = 64, L = 512': (64, 512)}
for label, (b, context) in points.items():
    cost = m_fit.gpu_s_per_mtok(b, context)
    print(f'{label}: {round(cost, -2):,.0f} GPU-seconds per million tokens')
```

One interactive user alone on the card costs 20,100 GPU-seconds per million
tokens, which is five and a half GPU-hours. At the capacity limit of 17
sequences the same context costs 1,500, a factor of 13, and each stream is
about a fifth slower. At 512 tokens of context and 64 sequences the cost is
400. The last section of this chapter turns GPU-seconds into joules and
dollars.

### Predictions for Other Chips <a id="predictions-for-other-chips" name="predictions-for-other-chips"></a>

The model was fitted to one card, but its formulas take any row of the chip
table, and they say which number of a chip each workload presses against.
Prefill needs $P$ and keeps the arithmetic units busy, while decode leaves
them idle and needs $\beta$ and $C$. A fleet can therefore give each phase
its own pool of chips
(Patel et al., 2023; Zhong et al., 2024), an idea to which
the chapter on serving systems returns.

The frontier adds two statements about decode. The point $u = \beta / W$
limits what one user can get. On the hardware side only a chip that reads
its weights faster moves it, which is the case for the SRAM-only parts of
[Section 22.1](#sec_lm_accelerator_design) wherever latency matters more than the
number of chips. (In software, a step that verifies several drafted tokens
moves it as well.) At long contexts the line is short, because
$b_\textrm{max}$ is a handful of sequences. More capacity lengthens it,
which is the case for parts with very large memory, and so does a smaller
cache per token ([Shrinking the KV Cache](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache-reduction)).

A chip chosen for training, finally, is chosen for its FLOP/s and its
network links. A dense model that fits one node leaves both largely unused
in decode. A large mixture of experts served over many nodes does not, since
its experts exchange tokens over the network at every step
(Liu et al., 2024).

#### A Datasheet Bound and a Public Benchmark <a id="subsec_lm_hw_other_chips" name="subsec_lm_hw_other_chips"></a>

For a chip that we do not own, `ServingModel` returns a bound from its
datasheet, with no launches and no fitted factor. How far below such a bound
does a real serving system run? A public benchmark lets us look.
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX) of SemiAnalysis
publishes decode throughput per GPU against interactivity for open models on
current accelerators. We use a snapshot of its results for DeepSeek-R1-0528,
a model with the architecture of DeepSeek-V3 (Liu et al., 2024),
with 8-bit weights and cache on eight chips, at 45 tokens per second per
user and a context of about 8,700 tokens. That architecture is a mixture of
experts with a shared expert and with multi-head latent attention, the
compressed cache of [Shrinking the KV Cache](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache-reduction), and the extra branches
of `n_params` and `kv_bytes_per_token` exist for it.

<a id="workload-hardware-other-chips" name="workload-hardware-other-chips"></a>

```python
%%tab pytorch
snap = d2l.inferencex_snapshot()
ranks = d2l.rank_against(snap, specs)
```

The snapshot contains two chips of our table at this setting, the H200 and
the MI355X. Their bounds are 514 and 1,744 tokens per second per GPU, and
the benchmark measured 85 and 166. The real systems run 6 and 11 times below
the bound, and we cannot divide the factor between its two sources. The
bound takes the largest batch that still gives every user 45 tokens per
second, while the benchmark ran 16 and 32 concurrent requests. And the bound
knows none of the overheads of a serving system, of which the launches that
we measured above are only the first.

The model does rank the two chips as the benchmark does. That is one pair,
and the datasheet decides it without any model, since the MI355X leads in
bandwidth, in capacity and in 8-bit arithmetic alike. A datasheet bound,
then, is no estimate of a rate, and whether it gives an order we cannot say
from one pair. Of the other rows, the B200 has a bound and no rank, because
the snapshot does not contain it at this setting, and the H100 and the RTX
4090 cannot hold the model on eight chips. The Groq row is weaker than the
others: it counts the SRAM bandwidth of 3,647 chips and neither their
arithmetic nor the links between them.

#### The Grid on an A100 <a id="subsec_lm_hw_workloads_a100" name="subsec_lm_hw_workloads_a100"></a>

Everything measured in this section was measured on an RTX 4090. The
experiments were designed for a data-center card, the A100 PCIe with 40 GB,
and the cell below is ready to fit the four models to the Qwen3-8B part of
the grid there, with a training series of two, four and six layers, since
that card holds more. Its status line says that the run does not exist yet
(C-T2 is the code of that planned run). Until it does, the A100 column of
this section remains a datasheet.
<!-- campaign: lm-hw-a100-workloads-v1 -->

<a id="workload-hardware-a100-twin" name="workload-hardware-a100-twin"></a>

```python
%%tab pytorch
fits_a100 = d2l.fit_workload_models(d2l.hw_campaign_log('a100-workloads'),
                                    chip=a100)
```

Here is what we expect, stated so that the run can contradict it. From the
datasheet: a critical context near 510 tokens; 64 sequences at 2,048 tokens
of context, so that the two grid points at batches of 32 and 64 that the RTX
4090 had to cut are measured; a batch-one step of at least 9.9 ms and a
prefill of 2,048 tokens of at least 95 ms. From the method: a calibrated
model, with its three factors fitted anew on a third of the A100's points,
that lands within 15% on the held-out ones, and a datasheet roofline that
misses by more, because launches do not shrink when a chip gets faster. One
run of that grid on one A100 PCIe card with 40 GB settles all of it. If the
calibrated model fails there in the way M0 fails here, the three factors
were an accident of one card, and calibrating in these four steps is not a
method.
<!-- campaign: lm-hw-a100-workloads-v1 -->

Twice in this section the bytes did not fit. Capacity stopped the decode
batch long before compute could, and the training state of an 8B model
exceeded the card several times over. A server has far more memory than its
GPUs, only slower and farther away. Which bytes may live there without
stalling the chip is the question of [Section 22.4](#sec_lm_memory_tiers).

### Summary <a id="summary-3" name="summary-3"></a>

Training, prefill and decode use the same chip and are bound by different
numbers of its datasheet: training by capacity and FLOP/s, prefill by
FLOP/s, and decode by bandwidth until capacity stops it. The time of a
decode step is the larger of an arithmetic term and a memory term under a
capacity constraint, [Eq. 22.3.1](#eq_lm_hw_decode_step). From it follow the batch
at which decode would turn compute-bound, which at zero context is the ridge
point, and the critical context, a few hundred tokens for Qwen3-8B, beyond
which it never does. A mixture of experts separates the bytes held, the
bytes read and the parameters multiplied, and its bytes per step grow with
the batch, more slowly for a real router than for uniform routing. Against
measurements on one RTX 4090 a datasheet roofline misses by a quarter to a
third in the median; measured rates help only decode, measured launch costs
help every workload, and three fitted factors bring the median error on
held-out points to 3% for training and decode and 9% for prefill. In the
bandwidth regime the throughput per GPU against the tokens per second per
user is a straight line, along which batching lowers the cost of a token by
an order of magnitude, and the measured points lie within a few percent of
it.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_lm_hw_work-moe-limits" name="ex_lm_hw_work-moe-limits"></a>**The decode limits of a mixture of experts.** In
   [Eq. 22.3.1](#eq_lm_hw_decode_step), let the weight bytes that a step reads
   depend on the batch, $W(b)$.
    1. Write $W(b)$ under uniform routing for a model with $W_s$ bytes
       outside its experts and $n_\textrm{moe}$ layers of $E$ experts of
       $W_e$ bytes each, of which a token uses $K$. What are its values at
       $b = 1$ and for $b \to \infty$?
    1. Show that $L_\textrm{crit}$ keeps the form of
       [Eq. 22.3.3](#eq_lm_hw_l_crit) with the active parameters in the
       numerator. Compute it for Qwen3-30B-A3B on the RTX 4090 with
       `d2l.ServingModel(cfg_moe, chip)`, compare it with the 626 tokens of
       Qwen3-8B, and explain the difference from the two models' counts.
    1. The method `b_star` uses the bytes read at $b = 1$. For a context
       below $L_\textrm{crit}$, find the batch at which the two terms of
       [Eq. 22.3.1](#eq_lm_hw_decode_step) are equal numerically, once with
       uniform coverage and once with `cov.coverage`. By what factor is the
       value of `b_star` too small, and why does the measured router give
       the smaller $b^\ast$ of the two? (`cov.coverage` holds its value beyond
       the largest batch that was drawn, 256 sequences of prose. Say what
       that assumes about the router.)

1. <a id="ex_lm_hw_work-crossover" name="ex_lm_hw_work-crossover"></a>**The crossover prompt length.**
    1. How does $n_\times$ change when the width of a model doubles while
       its depth and its attention heads stay the same? Compute
       $n_\times$ for Qwen3-0.6B with
       `d2l.ServingModel(cfg_06b, chip).prefill_crossover()`. Which prompt
       lengths of this section's grid lie beyond it?
    1. What share of the FLOPs of a prompt of 16,384 tokens is attention,
       for Qwen3-8B and for Qwen3-0.6B? The fitted factor
       $\eta_\textrm{compute}$ is one number for both kinds of arithmetic.
       What do you expect of its predictions for the long prompts of the
       small model, and what did the text report?
    1. Below which prompt length is a prefill of Qwen3-8B on the RTX 4090
       bound by bandwidth in `prefill_time`? Express the answer through
       the ridge point.

1. <a id="ex_lm_hw_work-frontier" name="ex_lm_hw_work-frontier"></a>**The frontier by hand.** Use the datasheet of the RTX 4090
   ($\beta = 1{,}008$ GB/s, $\mu C = 21.6$ GB) and, for Qwen3-8B, 16.4 GB
   of weights held, 15.1 GB read and $k_\textrm{KV} = 144$ KiB.
    1. At $L = 2{,}048$, compute the point where the line reaches
       $T_\textrm{gpu} = 0$, its slope, $b_\textrm{max}$, and the
       interactivity and throughput at $b_\textrm{max}$.
    1. Compute the GPU-seconds per million tokens at $b = 1$ and at
       $b_\textrm{max}$. The fitted model printed 20,100 and 1,500. Which
       terms of M1 to M3 account for the difference?
    1. Show that a launch time $t_\ell$ that does not depend on the batch
       leaves the frontier a straight line, and give its new slope and the
       point where it reaches zero.
    1. A service promises every user at least $u_0$ tokens per second. Show
       that the promise and the capacity both limit the bytes of cache,
       $b L k_\textrm{KV}$, by amounts that do not depend on $L$, so that
       the same one of them binds at every context. At which $u_0$ do they
       switch? Give the cheapest operating point at 2,048 and at 8,192
       tokens of context for $u_0 = 40$ and for $u_0 = 60$.

1. <a id="ex_lm_hw_work-train-step" name="ex_lm_hw_work-train-step"></a>**The full-depth training step.** The truncated series gave 22.9 ms per
   layer plus 118 ms for one sequence of 2,048 tokens.
    1. The text estimated the MFU of the extrapolated 36-layer step as
       about two thirds. Compute it with
       `d2l.TrainStepModel(cfg_8b, chip).mfu`. Recompute it against
       $P_\textrm{eff}$, and with causal attention counted in full
       (`d2l.mfu` takes the convention as an argument). Which of the three
       would you report, and what would you write next to it?
    1. The model has 8.2 billion parameters. At the measured copy rate,
       how long does AdamW's traffic of 14 bytes per parameter take, and
       how long the loss's 40 bytes per logit? Which share of the 0.94 s
       is each? Propose one change to the training step that shrinks the
       larger of the two.
    1. Repeat the estimate of the step for the mixed recipe, whose
       optimizer moves 28 bytes per parameter. How many cards of 40 GB
       would have to share its state at $\mu = 0.9$, before any
       activations, and which traffic does the step then gain that one
       card did not have?

1. <a id="ex_lm_hw_work-cache-growth" name="ex_lm_hw_work-cache-growth"></a>[code] **The growth of the cache.** Build
   `d2l.hw_random_model('Qwen/Qwen3-0.6B')` and, for a fixed batch,
   allocate `d2l.hw_static_cache(model, b, L)` for several $L$ between 512
   and 8,192.
    1. Record `torch.cuda.memory_allocated()` after each allocation, fit a
       line in $L$, and compare its slope with $b\\, k_\textrm{KV}$ from
       `kv_bytes_per_token`.
    1. Run `d2l.hw_decode_bench` at each $L$ and fit the step time against
       $L$. What bandwidth does the slope correspond to, and how does it
       compare with the copy rate of your card?
    1. What is in the intercept of each of the two fits?

1. <a id="ex_lm_hw_work-eager" name="ex_lm_hw_work-eager"></a>[code] **Eager decode and the launch gap.** For Qwen3-0.6B with random
   weights at $L = 2{,}048$, time `d2l.hw_eager_decode` and
   `d2l.hw_decode_bench` at batches of 1, 8 and 32.
    1. Is the difference between the two constant in the batch? What does
       your answer say about where the time goes?
    1. Divide the difference by the number of kernels of a step
       (`d2l.hf_step_kernels` counts them) and compare the result with the
       host time per call of [Table: Rules of thumb: characteristic magnitudes across the widely deployed…](19_chapter_computational-performance.md#tab_rules_of_thumb) and with
       $\alpha_k$.
    1. From the 2,189 kernels of Qwen3-8B and your host time per call,
       predict the eager step of Qwen3-8B at batch one, and compare it with
       the factor of two that the grid printed.

1. <a id="ex_lm_hw_work-flop-conventions" name="ex_lm_hw_work-flop-conventions"></a>[code] **Conventions of a FLOP count.** Run a forward pass of a small
   causal model under `torch.utils.flop_counter.FlopCounterMode`, once with
   a short sequence and once with one that is eight times as long.
    1. Does the counter include the attention scores? Does it halve them
       for a causal mask? Decide both from how the count grows with the
       sequence length.
    1. Compare the count with `d2l.flops_per_token(cfg, T=s)` with and
       without `causal_half=True`, and with $2N$.
    1. By how much do the conventions differ for Qwen3-8B at sequences of
       4,096 and of 32,768 tokens? Write one sentence that would make an
       MFU you publish reproducible.

1. <a id="ex_lm_hw_work-small-cache" name="ex_lm_hw_work-small-cache"></a>**A cache a tenth the size.** Build
   `d2l.ServingModel(cfg_8b, chip, kv_bytes_override=k // 10)` with $k$ the
   bytes per token of Qwen3-8B.
    1. Recompute $L_\textrm{crit}$, $b_\textrm{max}$ and the frontier at
       the three contexts of this section. Which of the three features of
       the line move: the point where it reaches zero, its slope, or its
       end?
    1. At which contexts does $b^\ast$ now come before $b_\textrm{max}$ on the
       RTX 4090, so that the compute roof caps the line? What does the cost
       per million tokens become there?
    1. A compressed cache has to be expanded before attention can use it,
       which raises attention's FLOPs per byte read. Extend `decode_terms`
       by an attention term with an intensity that you choose, and find the
       intensity at which the term changes your answers to the first two
       parts.

## Memory and Storage Tiers <a id="sec_lm_memory_tiers" name="sec_lm_memory_tiers"></a>

Every model that we have run in this book lived in GPU memory. A call to
`.to(device)` moved its weights there, and from then on everything that a
step touched was in the same place: the weights, the gradients, the state
of the optimizer, the activations and, in serving, the key–value cache. We
never had to defend this arrangement, because everything fit. At the end of
[Section 22.3](#sec_lm_workload_hardware) it stopped fitting. The training state
of Qwen3-8B, an open model with 8.2 billion parameters, came to several
times the memory of the card that was to hold it.

A computer has other places for bytes. The host has more memory than its
GPUs, its drives hold several times more again, and behind the network lies
storage without a practical limit. Each of these places is larger and
cheaper than the one before it, and slower and farther away. We call them
*tiers*. Programmers moved data between tiers by hand until the early
1960s. Then the Atlas machine in Manchester began to shuffle pages between
its core memory and a magnetic drum on its own, and let its programs
believe that all of it was memory. Your laptop still plays that trick. It
works because most programs touch most of their bytes rarely.

A training step is not such a program. It reads every weight and rewrites
the whole state of the optimizer, step after step, and a GPU that waits for
bytes computes nothing. Which bytes of a workload may live one tier down
without stalling the GPU, and which may not? The idea of this section is the
roofline of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model), used once more: a byte may live across
a link if the GPU has enough arithmetic to do while the byte is on its way.
This one comparison will decide three cases for us: whether the state of an
optimizer may live in host memory, whether the weights of a chat server
may, and where a conversation that waits for its user may park its cache. A
second and simpler rule will say how large the files of a dataset should
be.

To make the comparison we need the rate and the latency of every tier,
and a datasheet gives only ceilings. Most of this section therefore
measures: the link between a GPU and host memory, host memory itself, the
drives, and an object store on the far side of the internet. Then we
place each kind of state and test the most interesting placement, an
optimizer that lives in host memory, on a training run.

<a id="memory-tiers-imports" name="memory-tiers-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="memory-tiers-extras" name="memory-tiers-extras"></a>

```python
%%tab pytorch
import pandas as pd
```

Let us first put numbers on the problem. The cell computes the training
state of Qwen3-8B in the mixed-precision recipe of
[Requirements of the Three Workloads](#subsec_lm_hw_cards), which holds 16 bytes per parameter: weights
and gradients in bf16, and master weights and the two moments of AdamW in
fp32. It sets the result beside the memory of the GPUs and of the host. The
first line is arithmetic on a configuration. The other two count the cards
and the memory of the machine that runs the cell. For the outputs printed
in this book that machine is *the box*, as this chapter calls the server on
which the book is built: four RTX 4090 cards in PCIe slots
([Figure: Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in…](19_chapter_computational-performance.md#fig_pcie_topology)).

<a id="memory-tiers-opening" name="memory-tiers-opening"></a>

```python
%%tab pytorch
specs = d2l.chip_specs()
chip = specs.loc['RTX 4090']
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
train = d2l.TrainStepModel(cfg_8b, chip, recipe='mixed16')
state = train.state['mixed16'] * train.N  # bytes held per parameter x N
n_cards, host = d2l.host_gpu_count(), d2l.host_memory_bytes()
print(f'Qwen3-8B training state, mixed precision: {state / 1e9:.0f} GB')
print(f'GPU memory: {chip.mem_gb:.0f} GB per card, '
      f'{n_cards * chip.mem_gb:.0f} GB on this machine\'s {n_cards} cards')
print(f'host memory: {host / 2**30:.0f} GiB, {host / state:.1f} times the '
      f'state')
```

The state is 131 GB. A card holds 24 GB and the four together 96, so the
state fits neither one card nor all four. Host memory would hold it twice.
Whether host memory is a place where an optimizer can live depends on how
fast its bytes reach the GPU, and to judge that we have to know the tiers.

The measurements that follow are many, and it helps to know in advance
which of their numbers will do the work. There are three. The rate of the
link between a GPU and host memory comes first, since every byte that lives
outside a card has to cross that link. The rate of host memory itself sets
the pace of a CPU that works on such bytes. And the latencies and rates of
drives and object stores decide what may be parked or stored there.

### A Ladder of Tiers <a id="subsec_lm_hw_tier_ladder" name="subsec_lm_hw_tier_ladder"></a>

[The Memory Hierarchy](19_chapter_computational-performance.md#subsec_hw-bytes) ranked the data paths of one GPU on two ladders,
one for bandwidth ([Figure: Bandwidth of the data paths that a training job uses, late 2026](19_chapter_computational-performance.md#fig_bandwidth_ladder)) and one for latency
([Figure: Latencies on a logarithmic scale](19_chapter_computational-performance.md#fig_latency_ladder)), and explained their steps by one rule: each
step away from the chip leaves fewer wires. We take the ladders as given
and lengthen them. Downward they continue past the drive to the file
systems that a cluster shares, to object stores and to hard disks. Sideways
they gain two kinds of memory that take the place of host memory in other
machines: the LPDDR5X memory of NVIDIA's Grace processors, and memory
attached over CXL, a protocol that carries memory traffic on the wires of
PCIe. `tier_table` loads one row per tier. Every row was transcribed from a
datasheet or a publication, and the table's file keeps the source and the
date of retrieval beside it.

<a id="memory-tiers-tier-table" name="memory-tiers-tier-table"></a>

```python
%%tab pytorch
tiers = d2l.tier_table()
```

Read the first column downward. From the memory of a data-center GPU to
host memory, from there to the PCIe link, to a drive and to a hard disk,
each step costs a factor of 6 to 15 in bandwidth. The capacity column runs
the other way: 96 GB in the four cards of the box, 256 GB in its host
memory, 2 TB on its drives and 44 PB in the largest file system of the
table. (The opening cell printed 252 for host memory, which is what the
operating system leaves to programs.) The last column ranks the cost of a
byte from 9, the most expensive, down to 1. It is a rank and not a price.

Now the second column. Latency grows much faster than bandwidth falls. Host
memory answers in 90 ns and a drive in 50 µs, a factor of more than 500,
where their bandwidths differ by 50. An object store answers after 60 ms,
the round trip of a wide-area network, and that is more than half a million
times the latency of host memory. The lower a tier, the more of a transfer
is fixed cost, and the larger a transfer has to be before the bandwidth
column means anything. We shall turn this remark into a rule once we have
measured the tiers.

A few things should be said about the table. Its rows do not describe one
machine: the first three belong to a server with eight A100 cards, and the
rows for GDDR memory, host memory, the host link and the drive belong to the
box. Its latencies are typical values for each kind of device and not
measurements of ours. A dash means that no vendor states the number. The
parallel file system is 3FS, the file system of the Fire-Flyer cluster
(An et al., 2024), in the read benchmark that was published with
its code (DeepSeek-AI, 2025b): the read rate of 180 storage servers
divided by the roughly 500 machines that read from them. This is how a
shared file system comes to deliver more to each machine than a local drive
does.

Three rows are there for orientation only. The LPDDR5X row is a board with
two Grace processors, and the CXL and hard-disk rows come from
specifications. We own none of these devices, and no argument below rests
on them.

#### The Host Link <a id="subsec_lm_hw_host_link" name="subsec_lm_hw_host_link"></a>

The step of the ladder that matters most to us lies between the GPU and
host memory. On the box it is a PCIe link of the fourth generation with 16
lanes. A lane carries 16 gigabits per second in each direction, and 128 of
every 130 bits on the wire are data, which makes
$16 \times 16 \times 128/130 / 8 = 31.5$ GB/s per direction. That is the
table's row, and it is a ceiling.

How much of it a copy gets depends first on the host buffer. As
[The Host](19_chapter_computational-performance.md#subsec_hw-cpu) explained, the copy engines of a GPU read host
memory directly only if its pages are *pinned*, that is, locked in place by
the operating system. A copy from ordinary *pageable* memory makes a
detour: the driver first copies the bytes into a pinned buffer of its own.
`hw_h2d_bench` times one such case. It allocates a host buffer, pinned or
pageable, and a buffer on the GPU, and runs copies back to back between two
CUDA events, enough of them to last a few milliseconds. A pinned copy is
queued and the call returns at once, while a pageable copy blocks its
caller. The direction is `h2d`, from host to device, or `d2h`.

<a id="memory-tiers-h2d-bench" name="memory-tiers-h2d-bench"></a>

```python
%%tab pytorch
def hw_h2d_bench(nbytes, pinned=True, direction='h2d', numa=None,  #@save
                 device=None, repeats=10, huge_pages=False):
    """Milliseconds per copy (median and MAD over repeats) and GB/s of
    nbytes between host memory, pinned or pageable, and GPU memory: host to
    device ('h2d') or back ('d2h'). CUDA events bracket enough back-to-back
    copies for a few milliseconds; a pageable copy blocks the host, a
    pinned one is queued. The host buffer lives on NUMA node numa if given,
    in 2 MiB pages if huge_pages."""
    host, gpu = d2l._copy_buffers(nbytes, pinned, numa, device, huge_pages)
    src, dst = (host, gpu) if direction == 'h2d' else (gpu, host)
    copies = d2l._copies_per_timing(nbytes)
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    ms = []
    with torch.cuda.device(gpu.device):
        for _ in range(repeats + 1):  # the first round warms up
            start.record()
            for _ in range(copies):
                dst.copy_(src, non_blocking=pinned)
            stop.record()
            stop.synchronize()
            ms.append(start.elapsed_time(stop) / copies)
    med, mad = d2l._hw_stats(ms[1:])
    return dict(ms=med, mad=mad, gbs=nbytes / med / 1e6)
```

A copy also has a fixed cost: a call into the driver, a command for the
copy engine, an event that signals the end. [The Memory Hierarchy](19_chapter_computational-performance.md#subsec_hw-bytes) gave
the model for this. A transfer of $s$ bytes takes

$$
t(s) = \alpha + \frac{s}{\beta},
$$

a latency $\alpha$ plus the bytes divided by a bandwidth $\beta$. The model
is linear in $\alpha$ and in $1/\beta$, so least squares fits it in closed
form. `fit_alpha_beta` does this with weights $1/t^2$, which turn the
squared errors into relative ones. Our copies will range from 4 KiB to 1
GiB and their times over four orders of magnitude, and without the weights
the few largest copies would decide the fit alone. The function also
returns the covariance of the two parameters. Every section of this chapter
that fits a latency and a bandwidth uses this one function, and
[Calibration and Measurement](#subsec_lm_hw_calibrate) already did. For the host link itself we
shall ask less of it than of the drives and the object store. It will give
us the latency $\alpha$. The large copies turn out not to lie on one line,
and their rate is better read off the plot.

<a id="memory-tiers-fit-alpha-beta" name="memory-tiers-fit-alpha-beta"></a>

```python
%%tab pytorch
def fit_alpha_beta(sizes, times, weights=None):  #@save
    """Fit t = alpha + s / beta to transfer times (seconds) at sizes
    (bytes) by weighted least squares, weights 1 / t^2 by default (each
    point's relative error counts alike). Returns (alpha, beta, cov) with
    alpha in seconds, beta in bytes per second and cov the 2 x 2
    covariance of (alpha, beta)."""
    s = np.asarray(sizes, dtype=float)
    t = np.asarray(times, dtype=float)
    w = 1 / t**2 if weights is None else np.asarray(weights, dtype=float)
    X = np.stack([np.ones_like(s), s], axis=1)  # columns: alpha, 1 / beta
    XtW = X.T * w
    A = np.linalg.inv(XtW @ X)
    alpha, g = A @ (XtW @ t)
    r = t - X @ np.array([alpha, g])
    dof = max(len(t) - 2, 1)
    cov_ag = A * (w @ r**2) / dof
    J = np.array([[1.0, 0.0], [0.0, -1 / g**2]])  # d(alpha, beta)/d(alpha, g)
    return float(alpha), float(1 / g), J @ cov_ag @ J.T
```

Now the sweep: copies of 4 KiB to 1 GiB in factors of two, in both
directions, for three kinds of host buffer. Besides pinned and pageable
memory there is a pinned buffer made of pages of 2 MiB. An ordinary buffer
consists of pages of 4 KiB, and Linux can back a buffer with *huge pages*
that are five hundred times larger. Why we tried this will become clear
from the result. The plot and the printed lines show a recorded run on the
box, as everywhere in this chapter, and the first line is the live check: a
few points measured again on your GPU. They show how far your machine is
from ours, and we conclude nothing else from them
([Measurements of One Chip](#subsec_lm_hw_measure)).

Three precautions went into the recorded run. Whoever measures another
machine will need each of them.

The copies must be large. A small copy costs its latency and tells us
nothing about the wires, so a sweep that stops at a few megabytes reports
too low a rate. `fit_h2d` takes $\alpha$ from the copies of up to 1 MiB,
and as $\beta$ it reports the median rate of the copies of 256 MiB and
more, together with the range over those copies.

The link must be awake. An idle PCIe link saves power by falling back to
the rate of the first generation, so the sweep reads the state of the link
once at rest and once under load.

And the host buffer must be at rest in memory. This one surprised us. A
buffer that the CPU has just filled copies to the GPU more slowly than the
same buffer a moment later: at 16 MiB we measured 18 GB/s against 26. The
bytes that the cores have just written are still in their caches, most of
them in the large cache that each group of four cores shares, and they are
marked there as modified. The copy engine's reads have to be answered from
these caches, which takes longer than an answer from memory. The sweep
therefore writes a large scratch array after it has filled a buffer, which
pushes the buffer out of the caches, and what it reports is the rate for
data at rest. A data loader that fills a pinned buffer and ships it at once
works in the slower case.

<a id="memory-tiers-host-link" name="memory-tiers-host-link"></a>

```python
%%tab pytorch
h2d = d2l.hw_h2d_sweep(sizes=2**np.arange(12, 31),
                       modes=('pinned', 'pinned-2M', 'pageable'),
                       directions=('h2d', 'd2h'))
links = d2l.fit_h2d(h2d, alpha_below=2**20, plateau_from=2**28)
beta_pinned = links.loc[('pinned', 'h2d'), 'beta']  # bytes/s, the plateau
d2l.plot_h2d(h2d, links, pcie_gen=4, lanes=16)
assert links.loc[('pageable', 'h2d'), 'beta'] < beta_pinned  # staging costs
```

Begin with the shape of the curves. Each starts near zero and climbs in
proportion to the size of the copy. A small copy costs its fixed time and
little else, which the fit puts at about 5 µs for a pinned buffer and 9 µs
for a pageable one. From about a megabyte on the pinned curves are flat,
or nearly so: the blue ones have steps at their right end, to which we
shall come in a moment. For the ordinary pinned buffer `fit_h2d` reports a
plateau of 25 GB/s from host to device, with a range of 24 to 26 over the
largest copies. That is 79% of what the wires carry, and it is the rate
with which the rest of this section computes. The last line confirms that
the link ran at its full rate while we measured. At rest it had fallen back
to the first generation, whose lanes are slower by a factor of eight. A
tool that inspects an idle link describes a machine that seems to be
broken.

Where is the missing fifth? It is the protocol, as a short estimate shows.
PCIe moves data in packets, and the payload of a packet is limited to a
size that the two ends negotiate, commonly 128 or 256 bytes. (The setting
of the box cannot be read without administrator rights, so the payload is
an assumption here.) When a GPU reads host memory, the data come back in
packets that carry 20 bytes besides their payload: a header of 12 bytes and
8 bytes of framing, sequence number and checksum. Packets that write to
host memory have a longer header and carry 24. With 20 bytes of overhead,
payloads of 256 bytes leave $256/276 = 93\\%$ of the line rate for data, and
payloads of 128 bytes leave 86%.

Acknowledgments and flow-control packets travel on the same wires. A study
that modeled and measured PCIe for network cards puts their share at 8 to
10% of the link (Neugebauer et al., 2018). If we take a
tenth, the estimate allows 26 GB/s with payloads of 256 bytes and a little
under 25 with payloads of 128. The buffer in 2 MiB pages reaches 26 GB/s in
both directions, 84% of the line rate. The link delivers what its protocol
allows, as far as an estimate with an assumed payload can tell. The missing
fifth was never ours to have.

The size of the pages matters where one would not look for it. Up to 32 MiB
the ordinary pinned buffer, in pages of 4 KiB, copies as fast as the buffer
in huge pages. Above that its rate depends on the buffer: it sits on one of
several levels between 23 and 26 GB/s, and for the largest copies from
device to host it falls to 20 GB/s, 65% of the line rate. A level belongs
to an allocation and not to a size. The same buffer copies at the same rate
every time, and another buffer of the same size may get another level. With
pages of 2 MiB both directions hold 26 GB/s at every size above a megabyte.

What is the cause? It cannot be the number of pages alone, since a copy of
32 MiB spans eight thousand small pages and still runs at the full rate. A
plausible cause is the way in which the pages of an allocation lie in
physical memory. On this machine every address that a device uses passes
through a translation unit of the CPU, the IOMMU, and the work of
translating may well depend on that layout. We could not confirm this
without administrator rights, so it remains a conjecture. What is measured
is that a buffer in huge pages copies at a steady rate, the highest that we
saw. The levels are also why `fit_h2d` does not put one line through all
the points: such a line would pass between the levels and report a rate
that belongs to none of them.

Pageable memory, finally, reaches 15 GB/s from host to device, 48% of the
line rate and three fifths of the pinned rate, and less in the other
direction. That is the cost of the driver's extra copy, which also occupies
a CPU core while it runs. The assertion in the cell records the order. A
plain `.to(device)` on an ordinary tensor is the solid orange curve, and a
benchmark that uses only pinned buffers flatters every program that does
not. The single copy that we timed in [The Host](19_chapter_computational-performance.md#subsec_hw-cpu) read about 23
GB/s for pinned memory, from a buffer that had just been written.

One card is not the machine. A server trains with all of its GPUs at once,
and if each keeps state in host memory, all of their links carry traffic at
the same time. Do four cards get four times the rate of one? The processor
of the box, an EPYC 7502, has 128 PCIe lanes, enough for eight such links,
so the wires are there. But the four links do not end in four independent
places. [Figure: Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in…](19_chapter_computational-performance.md#fig_pcie_topology) showed two *host bridges*, the points at
which PCIe attaches to the CPU, with two cards behind each, and every byte
comes out of the same host memory. The next cell reports copies of 256 MiB
on one card, on two cards behind one bridge, on two cards behind different
bridges, and on all four, each as a total rate. The measurement needs every
card of the machine, so the cell shows the recorded run and repeats only the
single card. As a cross-check it adds `nvbandwidth`, a tool of NVIDIA's that
drives the copy engines of each card without PyTorch.

The second call of the cell measures host memory itself, with three
operations on arrays of 2 GiB, far larger than the caches of the CPU: a sum
that reads one array, a copy, and the *triad* $a = b + 3c$, which reads two
arrays and writes a third. These are the operations of STREAM, the program
by which memory bandwidth has been reported for three decades
(McCalpin, 1995). Our version runs them as tensor operations, and the
output calls it the torch bench, since the name STREAM belongs to the
original program. We count bytes as STREAM does: for each operation, the
bytes of the arrays that it reads and writes.

<a id="memory-tiers-four-cards" name="memory-tiers-four-cards"></a>

```python
%%tab pytorch
agg = d2l.hw_h2d_concurrent('box')
dram = d2l.hw_host_mem_bench(threads=(8, 16, 32))  # read, copy, triad
```

The answer is no. Four cards together receive 71 GB/s, 68% of four times
the 26 GB/s that one card receives when this cell times it alone. The two
lines in between say where the rest is lost. Two cards behind different
bridges receive 50 GB/s, 96% of twice one card, so they hardly notice each
other. Two cards behind the same bridge receive 36 GB/s, 69%. The loss
occurs between cards that share a bridge, and all four cards receive twice
the rate of such a pair, to within 2%. Something that the cards behind a
host bridge have in common limits them to about 36 GB/s together. We cannot
look inside a bridge, so we name the limit by its place, as the output
does. From the cards to the host the totals are lower still: 27 GB/s for
the pair behind one bridge and 52 for all four.

Host memory is not what holds the copies back. A sum over one array reads
it at 124 GB/s, far more than the 71 that four cards draw. So the question
has a definite answer on this machine. The host bridges bind, and neither
the links nor the memory do. The number to keep is that a second card
behind the same bridge adds 10 GB/s and not 26.

`nvbandwidth` reports 25 GB/s from host to device and 21 back for a card on
its own, in agreement with the plateaus of our sweep, 25 and 20. The
benchmark in PyTorch thus measures the hardware and not itself. The single
card of this cell copies back to the host at 25 GB/s, where the sweep found
20: another buffer, another level. The rate of a copy from an ordinary
pinned buffer is good to about a fifth, on this machine at least.

The last lines concern host memory as a tier of its own. Eight channels of
DDR4 memory at 3,200 megatransfers per second could carry $8 \times 25.6 =
204.8$ GB/s. The sum reaches 124 GB/s, 60% of that. The triad reaches 90
GB/s and the copy 82, and both numbers leave out bytes that move.

Before a core writes into a cache line, it first reads the line from
memory, although every byte of it is about to be overwritten. With this
*write-allocate* read the triad moves 16 bytes per element where STREAM
counts 12, which makes 120 GB/s, and the copy moves 12 where STREAM counts
8, which again makes about 120. Three operations give one answer: this
memory moves about 120 GB/s, three fifths of what its channels could carry.
The original STREAM program, compiled and run on the box, agrees: its triad
reaches about 90 GB/s, and its copy, which the compiler turns into stores
that skip the write-allocate read, about 120. Why two fifths of the
channels' rate are missing we have not measured. We shall meet the rate of
the triad again. It is the pace at which a CPU works through arrays that do
not fit its caches, and an optimizer that runs on a CPU does little else.

One practical remark: the threads of such a benchmark have to be bound to
cores, one thread per core. Left to the scheduler, ours gave two different
rates on different launches, depending on where the threads had landed.

#### Drives and Object Stores <a id="subsec_lm_hw_storage" name="subsec_lm_hw_storage"></a>

Below host memory the tiers stop being memory. They matter to us twice
over, as places where a cache may wait for its conversation and as the home
of datasets. A drive is asked for a block and answers after a while, and
what it delivers depends on how it is asked. The tool for asking is `fio`,
the customary benchmark for storage, and three rules make its numbers mean
something.

First, the reads have to bypass the *page cache*. Linux keeps the contents
of recently read files in spare host memory, so a second read of the same
file measures memory and not the drive. All our reads use the flag
`O_DIRECT`, which goes around the cache and needs no administrator rights.
Second, the file must have been written before it is read, because a drive
answers reads of blocks that were never written without touching its flash
cells. Third, one number is not enough. A read has a *block size*, and
there may be one request outstanding or many. The number of outstanding
requests is the *queue depth*.

The recorded sweep reads a file of 16 GiB in blocks of 4 KiB to 4 MiB, in
order and at random offsets, once with a single request outstanding and
once with four jobs that each keep 64 requests outstanding. Every point is
the median of three runs. The box has two NVMe drives of 2 TB that mirror
each other (RAID 1), and the datasheet of a drive promises 4.12 GB/s for
sequential reads. The live check reads a scratch file of 2 GiB at two of
the points. It is skipped when `fio` is not installed or when the disk is
nearly full.

<a id="memory-tiers-nvme" name="memory-tiers-nvme"></a>

```python
%%tab pytorch
fio = d2l.hw_fio_sweep('box')
```

The two solid curves, with many requests outstanding, lie on top of each
other: at depth it makes no difference to these drives whether blocks are
read in order or at random. Both rise in proportion to the block size and
then turn flat. On the rising part the drives are limited by the number of
reads that they complete, 333,000 per second for blocks of 4 KiB. On the
flat part they are limited by bytes, 7.3 GB/s. The two limits meet where
the block size equals the bandwidth divided by the reads per second, at
about 22 KB, which the dotted line marks. Larger blocks get the bandwidth.
Smaller ones get a share of it in proportion to their size.

The dashed curves are the same drives asked one question at a time. They
lie an order of magnitude lower for small blocks, and even with blocks of 4
MiB they stay below half of the rate at depth. A flash drive serves many
requests in parallel, and a drive that is asked one question at a time
answers one question at a time. "NVMe is fast" is a statement about large
reads at depth. Without those two conditions it says very little.

One number is particular to the box. Its best rate, 7.3 GB/s, is more than
a single drive delivers by its datasheet. The two drives are mirrors, so
both hold every byte and the system reads from both: `fio` reports that the
less busy drive served 47% of the bytes. Against two drives the measured
rate is 88% of the datasheet. A mirror doubles reads and nothing else,
since every write goes to both drives.

The lowest tier that we can measure is an object store. An object store
serves a file, or a range of its bytes, in answer to an HTTP request. Ours
is the bucket from which this book's datasets are downloaded, reached over
the public internet as any reader reaches it. The probe asks for ranges of
64 KiB to 64 MiB of one file, one request at a time and each on a
connection of its own, as a loader does that opens every shard afresh. Then
it asks for eight ranges at the same time.

<a id="memory-tiers-object-store" name="memory-tiers-object-store"></a>

```python
%%tab pytorch
obj = d2l.hw_object_store('box')
```

The first byte arrives after 81 ms, and the fit puts the fixed cost
$\alpha$ at 97 ms. Before any data can flow, a name has to be resolved, a
connection opened and encrypted, and a request answered. These are three
round trips or more, so a single round trip to the nearest server of the
bucket is shorter than the 60 ms of the tier table, which is a typical
figure for a wide-area path. After that a single stream delivers 83 MB/s.
These numbers belong to one hour on one path through the network. The live
check on the same machine differed from the recorded run by tens of
percent, and a tenth of a second and somewhat under 100 MB/s is all that
they support.

Eight streams together delivered 95 MB/s, hardly more than one. That is not
what one expects. Loaders that read from object stores keep many requests
in flight on the understanding that the streams add up, and here they do
not. The simplest account is that one stream already fills most of our
connection to the internet, which leaves little for seven more. We have not
tested it. What parallel requests should gain in any case is the waiting:
eight first bytes that are awaited together cost one latency, not eight.

We can now put the box on the ladders. `tier_measurements` collects one
bandwidth and one latency per tier from the results above and adds the
GPU's own tiers from the recorded run of
[Section 22.1](#sec_lm_accelerator_design). `plot_tiers` draws them as dots over
the bars of the tier table. It returns the rows for which a datasheet
states the very quantity that we measured.

<a id="memory-tiers-tiers-measured" name="memory-tiers-tiers-measured"></a>

```python
%%tab pytorch
measured = d2l.tier_measurements(links, agg, dram, fio, obj)
compare = d2l.plot_tiers(tiers, measured)  # datasheet bars, measured dots
d2l.show_table(compare, digits={'datasheet': 1, 'measured': 1,
                                'fraction': 2})
within = compare.fraction >= 0.8  # M8: within 20% of the datasheet
assert within.tolist() == [True, False, False, True]  # GDDR, DRAM, link, NVMe
```

The left panel is [Figure: Bandwidth of the data paths that a training job uses, late 2026](19_chapter_computational-performance.md#fig_bandwidth_ladder) with the lower steps added
and one machine marked on it, over more than five orders of magnitude from
the shared memory of the GPU to a stream from the object store. The right
panel does the same for latency, from nanoseconds to a tenth of a second.
There every dot lies to the right of its bar: a bar is the typical latency
of one access, and a dot includes whatever our way of asking adds to it. A
bar without a dot is a device that we do not own. The four host links
together are drawn against four times the ceiling of one.

Now compare each dot with its datasheet in the table. GPU memory reaches
0.94 and the mirrored drives reach 0.88. The host link reaches 0.79 and
host memory 0.60. The assertion in the cell fixes this outcome: two tiers
within a fifth of their datasheets, and two farther off. We can explain the
link's shortfall and not the memory's. The consequence is the one that
[Measurements of One Chip](#subsec_lm_hw_measure) drew for the chip: a datasheet bandwidth is
a ceiling, and the share of it that a machine delivers has to be measured
tier by tier. From here on we compute with the measured rates.

One question about the lower tiers is still open: how large must a read be
before it sees the bandwidth? The model answers in one line. A read of $s$
bytes takes $\alpha + s/\beta$, so its average rate is
$s / (\alpha + s/\beta)$, and as a fraction of $\beta$ this is

$$
\eta(s) = \frac{s}{\alpha\beta + s}.
$$

<p align="right">(22.4.1)</p>

<a id="eq_lm_hw_shard_eff" name="eq_lm_hw_shard_eff"></a>

The product $\alpha\beta$ is a size, the number of bytes that the tier
could have delivered during its own latency. A read of that size gets half
of the bandwidth; it is the $n_{1/2}$ of [The Memory Hierarchy](19_chapter_computational-performance.md#subsec_hw-bytes). Half is
a poor target. Solving $\eta(s) = 0.9$ gives

$$
s_{90} = 9\\,\alpha\beta,
$$

so a read has to be nine times the half-bandwidth size to get nine tenths
of the rate. Take the object store in round numbers. With $\alpha = 0.1$ s
and $\beta = 80$ MB/s the product is 8 MB. An object of 8 MB then arrives
at 40 MB/s, and only objects of 72 MB and more arrive at 72 MB/s or better.
`shard_rule` evaluates $s_{90}$ with the fitted values of three tiers. For
the drives it takes a single reader with one request outstanding, the
patient reader of the dashed curves in the plot of the drives.

<a id="memory-tiers-shard-rule" name="memory-tiers-shard-rule"></a>

```python
%%tab pytorch
rule = d2l.shard_rule(links, fio, obj)
```

The host link and the drive want reads of about a megabyte, and the object
store wants 73 MB. Compare the first two rows. Their bandwidths differ by a
factor of ten, their latencies by a factor of eight in the other direction,
and the products nearly agree. The object store has by far the lowest
bandwidth and still wants by far the largest reads, because its latency is
nearly twenty thousand times that of the host link. Slow storage wants
large files because it is far away. Its slowness, if anything, makes them
smaller. This is why datasets are stored in *shards*, files of many
megabytes that each hold many examples, and why
[The Reference Tokenizer and Its Shards](24_chapter_lm-03-data.md#subsec_lm_tok_reference) wrote our corpus as large files of token
ids and not as one file per document.

### Placement of State <a id="subsec_lm_hw_placement" name="subsec_lm_hw_placement"></a>

So much for the tiers. What has to live on them? A training job and a
serving job keep a handful of kinds of bytes, and these differ in two
respects that matter here: how many bytes there are, and how often the GPU
needs each of them. [Table: The state of a training job and of a serving job, for Qwen3-8B ($N$ =…](#tab_lm_hw_placement) lists them for Qwen3-8B,
for which the number of parameters $N$ is 8.2 billion.

The state of a training job and of a serving job, for Qwen3-8B ($N$ = 8.2 billion parameters, mixed precision): its size, and how often the GPU needs every byte of it.

<a id="tab_lm_hw_placement" name="tab_lm_hw_placement"></a>

| state | bytes | for Qwen3-8B | the GPU needs every byte |
|---|---|---|---|
| weights, bf16 | $2N$ | 16.4 GB | at least once in every step |
| gradients, bf16 | $2N$ | 16.4 GB | within every training step |
| master weights and two moments, fp32 | $12N$ | 98 GB | once per training step |
| activations | grows with the tokens per step | | twice: written in the forward pass, read once in the backward pass |
| key–value cache | $k_\textrm{KV}$ per token of context | 144 KiB per token | at every decode step of its sequence, and not at all while the sequence waits |
| dataset, as token ids | 2 bytes per token | 2 TB per trillion tokens | once per pass over the data, in order |
| checkpoint | the fp32 state, at least | 98 GB | never: written now and then, read after a failure |

The second and third columns were the problem of the opening: the first
three rows add up to the 131 GB that no card holds. The last column decides
what can be done about it. Bytes that the GPU needs again every few
milliseconds, as a decoder needs all of its weights for every token, will
have to stay next to it. Bytes that it needs once per training step may be
farther away, if a step is long. Bytes that it needs once per hour may be
anywhere. Activations do not fit this order, since a longer step has more
of them, and we shall treat them separately. The default placement ignores
all of these differences and puts everything except the dataset and the
checkpoints into GPU memory.

In serving the same thought leads to tiers for the key–value cache. A
conversation that waits for its user needs none of its cache until the next
turn arrives. Meanwhile the cache occupies GPU memory that an active
sequence could use, and capacity was what bound the decode batch in
[Section 22.3](#sec_lm_workload_hardware). Serving systems therefore move waiting
caches down, to host memory first and then to drives that several servers
share, and fetch them back when the conversation continues
(Qin et al., 2024). Datasets and checkpoints live on drives and in
object stores already. For a checkpoint the question is how long its write
stalls training. It is a question about the bandwidths of this section, and
[Checkpoints at Scale](24_chapter_lm-06-parallelism.md#sec_lm_checkpoints) will answer it.

"Once per step" and "if a step is long" are not yet a rule. The next part of
the section makes them one.

<!-- Figure slot: fig_lm_hw_state_placement: each kind of state of the table (weights, gradients, optimizer state, activations, KV cache, dataset, checkpoints) drawn on the tier where it lives by default and on the lowest tier that the offload condition allows. -->

### The Offload Condition <a id="subsec_lm_hw_offload" name="subsec_lm_hw_offload"></a>

Let a step of the GPU consist of $F$ FLOPs, and suppose that during the
step $S$ bytes have to cross a link of bandwidth $\beta_\textrm{link}$.
They may be state that lives on the far side and is needed here, or results
that are needed there. The GPU achieves $P_\textrm{eff}$ FLOP/s. If the
transfer runs while the GPU computes, the step takes the longer of the two
times, and the GPU never waits for the link provided that

$$
\frac{F}{P_\textrm{eff}} \\;\geq\\; \frac{S}{\beta_\textrm{link}},
\qquad\textrm{that is,}\qquad
\frac{F}{S} \\;\geq\\; R_\textrm{link} = \frac{P_\textrm{eff}}{\beta_\textrm{link}}.
$$

<p align="right">(22.4.2)</p>

<a id="eq_lm_hw_offload_overlap" name="eq_lm_hw_offload_overlap"></a>

We call this the *offload condition*. Its right-hand side is the ridge
point of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model) with the link in the place of the chip's
memory: the number of FLOPs that the GPU can perform while one byte crosses
the link. Its left-hand side is a property of the workload, the FLOPs that
it performs for each byte it moves. State may live across a link when the
work done per byte that crosses exceeds the ridge of the link. An exercise
of [Section 13.2](19_chapter_computational-performance.md#sec_hardware) asked for the ridge of a link. Here the ridge
decides something.

For the box the ridge is quickly computed. In
[Calibration and Measurement](#subsec_lm_hw_calibrate) the best bf16 matrix product of the card
ran at $P_\textrm{eff} = 172$ TFLOP/s, and the pinned link delivers 25
GB/s, so $R_\textrm{link}$ is about 7,000 FLOPs per byte. Against its own
memory, which we measured at 0.95 TB/s, the same card has a ridge of about
180 (the 164 of [Section 22.3](#sec_lm_workload_hardware) came from its
datasheet). Host memory is forty times farther away than GPU memory, in the
one sense of distance that matters to a computation.

The word "provided" hides three assumptions. The transfer overlaps the
computation completely, which takes an implementation that never makes the
GPU wait for a byte before it is due. The link carries nothing else. And
whoever sits at the far end keeps up. The last of the three is the one that
will fail us.

#### Optimizer State in Host Memory <a id="subsec_lm_hw_offload_optimizer" name="subsec_lm_hw_offload_optimizer"></a>

The smallest case worth computing is also the most useful one. Keep the
bf16 weights and gradients on the GPU, and move the fp32 master weights and
both moments, 12 of the 16 bytes per parameter, to pinned host memory,
where the CPU runs the optimizer. This is ZeRO-Offload
(Ren et al., 2021). In every step the gradients
travel down, $2N$ bytes in bf16. The CPU updates the master weights, and
the new weights travel up in bf16, another $2N$ bytes. A PCIe link has
wires of its own for each direction. Let us assume, for now, that each
direction gets its full rate while the other is busy. Then each has $2N$
bytes to move in the time of one step. A step over $T$ tokens costs about
$6N$ FLOPs per token ([Section 22.3](#sec_lm_workload_hardware)), so $F = 6NT$.
The offload condition reads
$6NT / P_\textrm{eff} \geq 2N / \beta_\textrm{link}$, or

$$
T \\;\geq\\; T_\textrm{link} = \frac{P_\textrm{eff}}{3\\,\beta_\textrm{link}}
= \frac{R_\textrm{link}}{3}.
$$

<p align="right">(22.4.3)</p>

<a id="eq_lm_hw_offload_tlink" name="eq_lm_hw_offload_tlink"></a>

The number of parameters has dropped out. A model of twice the size has
twice the bytes to move and twice the work per token behind which to hide
them. The condition therefore concerns the size of a step and not the size
of a model: an offloaded optimizer costs no time as long as each GPU
processes enough tokens per step, and the threshold is the same for one
billion parameters and for a hundred billion. Of the results of this
section, this is the one to remember. As a round case, a GPU that sustains
250 TFLOP/s behind a link of 25 GB/s needs
$250 \cdot 10^{12} / (3 \cdot 25 \cdot 10^{9})$, about 3,300 tokens per
step. One sequence of 4,096 tokens is enough. `offload_breakeven` is the
formula as a function. The bytes per parameter and direction are an
argument, since other number formats move other amounts.

<a id="memory-tiers-offload-breakeven" name="memory-tiers-offload-breakeven"></a>

```python
%%tab pytorch
def offload_breakeven(p_eff, link_bw, bytes_per_param_per_dir=2):  #@save
    """T_link, the tokens per GPU and step above which the transfers of an
    offloaded optimizer (bytes_per_param_per_dir down and as many up per
    parameter, full duplex) hide behind the step's 6 N T FLOPs:
    6 N T / p_eff >= b N / link_bw, so T >= p_eff b / (6 link_bw)."""
    return p_eff * bytes_per_param_per_dir / (6 * link_bw)
```

Is the link the only thing that has to keep up? It is not, and it turns out
not even to be the slowest. At the far end a CPU has to run AdamW over $N$
parameters in every step. Let $s_\textrm{adam}$ be the time that it needs
per parameter. Its update hides behind the step if $6NT / P_\textrm{eff}
\geq N s_\textrm{adam}$, which gives a second threshold of the same kind,

$$
T \\;\geq\\; T_\textrm{cpu} = \frac{P_\textrm{eff}\\, s_\textrm{adam}}{6},
$$

again without $N$. What sets $s_\textrm{adam}$? The arithmetic of AdamW
costs a modern processor almost nothing. What takes time is the memory
traffic. For each parameter the update moves three groups of operands:

- it reads the bf16 gradient and writes it as fp32, 2 + 4 bytes;
- it reads the master weight, the gradient and both moments and writes the
  weight and the moments, 16 + 12 bytes;
- it reads the new weight and writes it as bf16, 4 + 2 bytes.

That makes $q = 40$ bytes of operands. If all of them traveled between the
cores and memory at the 90 GB/s of the triad, a parameter would take 0.45
ns. The triad's 90 GB/s is the rate that goes with this count, since both
leave out the write-allocate reads.

The next cell measures $s_\textrm{adam}$ on eight threads. It prints both
thresholds for the fastest that the GPU could go, the $P_\textrm{eff}$ of
its best matrix product, which `hw_calibrate` reads from the recorded
microbenchmarks. (In the output, `beta_l` is our $\beta_\textrm{link}$ and
`B_triad` the rate of the triad.)

<a id="memory-tiers-offload-threshold" name="memory-tiers-offload-threshold"></a>

```python
%%tab pytorch
calib = d2l.hw_calibrate(log=d2l.hw_box_log('box-microbench'))
P_eff = calib['P_eff_bf16']  # FLOP/s, the GPU's best bf16 product
s_adam = d2l.hw_cpu_adam_bench(threads=8)  # seconds per parameter
q = 2 + 4 + 16 + 12 + 4 + 2  # bytes of operands per parameter
B_triad = dram['triad']  # GB/s, so q / B_triad is in ns
T_link = d2l.offload_breakeven(P_eff, beta_pinned)
T_cpu = P_eff * s_adam / 6
print(f'CPU update: {s_adam * 1e9:.2f} ns per parameter; q / B_triad = '
      f'{q} B / {B_triad:.0f} GB/s = {q / B_triad:.2f} ns')
print(f'at P_eff = {P_eff / 1e12:.0f} TFLOP/s: T_link = P_eff / (3 beta_l) '
      f'= {round(T_link, -2):,.0f} tokens per GPU')
print(f'T_cpu = P_eff s_adam / 6 = {round(T_cpu, -2):,.0f} tokens per GPU: '
      f'the {"CPU" if T_cpu > T_link else "link"} binds')
```

The update takes 0.34 ns per parameter. This is less than the 0.45 ns of
our count, which was therefore no lower bound. Part of the traffic never
leaves the caches: the fp32 gradient of a tensor, for one, is written and
read again at once. The count is right to within a third, and we ask no
more of it.

The thresholds are 2,300 tokens for the link and 9,700 for the CPU. The
link, on which the derivation spent all its care, is not the limit. By
these numbers the processor that runs Adam is four times slower than the
wire that feeds it. More memory channels would lower the threshold of the
box, and a faster link would not (exercise
[Eight GPUs and one host](#ex_lm_hw_tiers-eight-gpus) asks what happens when eight GPUs share
one host). Note also that $N$ has dropped out of the thresholds and not out
of the step: 8.2 billion parameters at 0.34 ns each are almost 3 s of
update, so an offloaded Qwen3-8B wants steps that last at least as long.

We should also say what offloading does not do for the box. It removes 12
of the 16 bytes per parameter. The remaining four, weights and gradients in
bf16, come to 33 GB for Qwen3-8B, and a card of the box has 24. Offloading
alone does not bring this model onto one of our cards, and the run that
tests the condition uses a smaller one.

#### The Offloaded Run <a id="subsec_lm_hw_offload_run" name="subsec_lm_hw_offload_run"></a>

Now the experiment. The model is a transformer in the style of Qwen3 with
0.82 billion parameters: 16 layers of width 2,048 and a vocabulary of
32,768 tokens, with one embedding matrix for input and output. Its bf16
weights and gradients are on one GPU. Its master weights and moments, 12
bytes per parameter or about 10 GB, are in pinned host memory. A step of
$T$ tokens runs as micro-batches of 4,096 tokens with gradient
accumulation, so the memory for activations does not grow with $T$. (Below
4,096 tokens a step is one shorter sequence.)

One detail of ZeRO-Offload makes the overlap possible, and it has a cost.
If a step waited for its own update, the gradients that appear last, those
of the first layer, would have to go down, be processed and come back
before the next forward pass could start, and the GPU would stand idle
meanwhile. The *delayed parameter update* removes the wait. While the
gradients of step $k$ are sent down and processed, the GPU already computes
step $k+1$ with the weights that it has. The update of step $k$ has the
whole of step $k+1$ in which to arrive, and it is installed before step
$k+2$. The weights that a step uses are thus one update stale. In our run
each gradient tensor leaves on a side stream as soon as the backward pass
has finished it, a thread on the CPU updates each tensor as it lands, and
the new weights return on a second side stream.

With a whole step as the window, the predicted time of a step is the largest
of three times: for computing, for transferring and for updating. The run
measures each of the three on its own, and the offloaded step at eight sizes
from 1,024 to 131,072 tokens. One correction is needed before we compare.
This model does not train at $P_\textrm{eff}$, and no training step does,
since a step is more than one ideal matrix product. The thresholds of the
previous cell are therefore upper bounds for this run, and `plot_offload`
computes the run's own threshold from its own times: the step size at which
computing takes as long as the slower of transferring and updating.

<a id="memory-tiers-offload-run" name="memory-tiers-offload-run"></a>

```python
%%tab pytorch
run = d2l.hw_offload_run('box')
d2l.plot_offload(run)  # predicted from the run's own rate and times
```

The run trains at 88 TFLOP/s, about half of $P_\textrm{eff}$. Its transfers
alone take 0.09 s per step, and its update takes 0.38 s while the GPU is
busy beside it (0.31 s when it runs alone). The CPU binds here as well, and
the threshold of the run is the size of a step that takes 0.38 s to
compute, 6,700 tokens.

The plot shows the two regimes. Up to 4,096 tokens the offloaded step, in
orange, takes the same time whatever its size, the time of the CPU's
update: the GPU has finished and waits. From 8,192 tokens on it follows
the blue line of a step that only computes. The corner between the two, as
fitted to the measured points, lies at 6,600 tokens, against the 6,700
predicted. The two agree to within a tenth, which is as much as one may ask
of a formula that takes the largest of three times. Above twice that size
the offloaded step is 0.02 s longer than the step that only computes and
runs no optimizer at all, less than 3% of a step of that length. An
optimizer that lives forty times farther from the GPU than its own memory
costs two hundredths of a second per step, once the steps are long enough.

The red curve is the same run with 32 threads for the optimizer in place of
8, and it is slower everywhere. The last line says why. At 8,192 tokens the
GPU's own work takes 0.45 s when it runs alone and 0.46 s beside eight
optimizer threads, but 0.65 s beside 32. Memory limits the update, so the
additional threads hardly speed it up, and they compete with the one thread
that matters most, the thread that launches the kernels of the GPU. A CPU
optimizer should use few threads, bound to cores, and leave the launching
thread a core of its own.

Two limits of the experiment should be stated. It measures time and
nothing else. That training with weights one update stale reaches the same
loss is a finding of the authors of ZeRO-Offload, who switch the delay on
after the early steps of training, and we have not repeated it.

And the link term of our formula was too generous. It granted each
direction the 25 GB/s of the plateau, at which the $2N$ bytes of this model
would cross in under 0.07 s. Sent in both directions at once, the gradients
and the weights needed 0.09 s. That is about 36 GB/s for the two directions
together, or 18 each way. It is also the rate that two cards behind one
host bridge received together, which suggests that the two directions of
one card share a bridge much as two cards do. At 18 GB/s each way and the
full $P_\textrm{eff}$ the threshold of the link is a little over 3,000
tokens and not 2,300. The wire is three times faster than the processor,
then, and not four. The slower CPU hid the difference here. Behind a faster
processor it would show.

#### Weights, Active Caches and Activations <a id="subsec_lm_hw_offload_weights" name="subsec_lm_hw_offload_weights"></a>

The same condition says which bytes have to stay. Take the weights of a
decoder. A decode step for a batch of $b$ sequences performs about $2N$
FLOPs per sequence and reads all $2N$ bytes of the bf16 weights. If the
weights lived in host memory, every step would pull $2N$ bytes across the
link for $2Nb$ FLOPs of work, that is, $b$ FLOPs per byte. The offload
condition then demands $b \geq R_\textrm{link}$, a batch of about 7,000
sequences on the box. No interactive service has such a batch on one GPU;
capacity stopped ours at 17 sequences of 2,048 tokens
([Section 22.3](#sec_lm_workload_hardware)). Weights can be streamed from host
memory or from a drive only when nobody is waiting for the tokens. FlexGen
(Sheng et al., 2023) does this for offline jobs, and
ZeRO-Infinity (Rajbhandari et al., 2021) extends the
offloading of training state to drives under the same accounting. The
key–value cache of an active sequence is in the position of the weights: a
decode step reads all of it and performs far too little arithmetic per byte
(exercise [An active cache across the link](#ex_lm_hw_tiers-active-kv)).

Activations lie between the optimizer's state and the weights. A layer
writes them in the forward pass and reads them once, in the backward pass
of the same step, so every byte that is kept in host memory crosses the
link twice. A block keeps about $20d$ values per token for the backward
pass, where $d$ is the width of the model ([Memory of a Training Step](19_chapter_computational-performance.md#subsec_mp-anatomy)),
and in bf16 each value has two bytes. The bytes and the FLOPs of a step
thus grow together with its tokens, and no step is long enough to help.
What decides is the model: the FLOPs per byte grow with its width. For
Qwen3-8B they come to about 7,000, which happens to be the ridge of the
box's link (exercise [Activations across the link](#ex_lm_hw_tiers-activations)). On paper this
case is too close to call, and the paper was generous, since it gave the
link its full rate in both directions. Activations may leave a GPU that has
wide layers and a fast link. On the box they are better left where they
are.

#### Cached Prefixes <a id="subsec_lm_hw_kv_reuse" name="subsec_lm_hw_kv_reuse"></a>

A cache that is not in use is another matter. Suppose that a prefix of $n$
tokens has been computed before: a system prompt that every request shares,
a long document, the earlier turns of a conversation. Its cache occupies
$n\\,k_\textrm{KV}$ bytes, at 144 KiB per token for Qwen3-8B. When a request
arrives that begins with this prefix, the server can load the cache from
the tier on which it was parked, or it can run the prefill again.

Which is faster? Loading takes $\alpha + n\\,k_\textrm{KV} / \beta$, with
the latency and the bandwidth of the tier. Recomputing takes a prefill,
whose FLOPs [Requirements of the Three Workloads](#subsec_lm_hw_cards) counted in two terms. The matrices
of the layers contribute $2 N_\textrm{body}\\, n$. Here $N_\textrm{body}$
counts the parameters of the layers alone, 6.95 billion of the 8.2 for
Qwen3-8B, because the embedding is a lookup and the output head runs for
the last token only. Attention adds a term that grows with $n^2$ and equals
the first at the crossover length $n_\times$, about 47,000 tokens for this
model. If we set the latency aside, loading is the faster of the two when

$$
\frac{n\\,k_\textrm{KV}}{\beta} \\;\lt \\;
\frac{2 N_\textrm{body}\\, n\\,(1 + n / n_\times)}{P_\textrm{eff}}.
$$

The length $n$ cancels except in the correction for attention, and what
remains is a condition on the bandwidth of the tier:

$$
\beta \\;\gt \\; \frac{k_\textrm{KV}\\, P_\textrm{eff}}
{2 N_\textrm{body}\\,(1 + n / n_\times)}.
$$

<p align="right">(22.4.4)</p>

<a id="eq_lm_hw_kv_breakeven" name="eq_lm_hw_kv_breakeven"></a>

To first order the length of the prefix does not matter: a tier is fast
enough to hold caches or it is not. For Qwen3-8B and the $P_\textrm{eff}$
of the box, the threshold is 1.8 GB/s for short prefixes and falls to about
1 GB/s at the full context of 40,960 tokens. It is the offload condition
once more. A prefill performs $2 N_\textrm{body} / k_\textrm{KV}$, about
94,000, FLOPs for every byte of cache that it leaves behind, and a tier may
hold caches if its ridge $P_\textrm{eff} / \beta$ lies below that number.
`kv_load_vs_recompute` evaluates both times, with the latency and with the
full prefill model, and searches for the shortest prefix from which loading
is at least as fast.

<a id="memory-tiers-kv-def" name="memory-tiers-kv-def"></a>

```python
%%tab pytorch
def kv_load_vs_recompute(cfg, n, link_bw, p_eff, chip=None,  #@save
                         alpha=0.0, n_max=None, beta_eff=None):
    """Seconds to load the KV cache of prefixes of n tokens over a link
    (alpha + n k_KV / link_bw) and to recompute them (ServingModel's
    prefill_time at p_eff and the memory rate beta_eff, by default the
    chip's datasheet; chip None: FLOPs alone), and the crossover: the
    shortest prefix up to n_max (the model's context) from which loading
    is at least as fast (inf if none)."""
    chip = d2l._flops_only_chip(p_eff) if chip is None else chip
    m = d2l.ServingModel(cfg, chip, calib=dict(
        P_eff_bf16=p_eff, beta_eff=beta_eff or chip.mem_bw_tbs * 1e12))
    k = m.kv_bytes_per_token()  # bytes of K and V per token, all layers
    n_max = n_max or cfg.max_position_embeddings

    def times(x):
        return alpha + x * k / link_bw, np.array([m.prefill_time(int(v))
                                                  for v in x])
    grid = np.unique(np.geomspace(1, n_max, 400).astype(int))
    load, recompute = times(grid)
    loses = np.flatnonzero(load > recompute)  # the last prefix it loses at
    first = 0 if len(loses) == 0 else loses[-1] + 1
    load_n, recompute_n = times(np.asarray(n))
    return dict(n=np.asarray(n), load_s=load_n, recompute_s=recompute_n,
                k_kv=k, n_max=n_max,
                crossover=grid[first] if first < len(grid) else np.inf)
```

We apply it to a prefix of 8,192 tokens, whose cache is 1.2 GB, and to the
three tiers of the shard table with their fitted $\alpha$ and $\beta$.

<a id="memory-tiers-kv-recompute" name="memory-tiers-kv-recompute"></a>

```python
%%tab pytorch
prefix = 8192  # tokens of a cached prompt
kv = {tier: d2l.kv_load_vs_recompute(cfg_8b, [prefix], r.beta, P_eff, chip,
                                     alpha=r.alpha,
                                     beta_eff=calib['beta_eff'])
      for tier, r in rule.iterrows()}  # fitted alpha, beta; NVMe: one reader
d2l.show_table(pd.DataFrame({
    'load 8K (ms)': [x['load_s'][0] * 1e3 for x in kv.values()],
    'recompute 8K (ms)': [x['recompute_s'][0] * 1e3 for x in kv.values()],
    'load wins from': [d2l.prefix_words(x['crossover'], x['n_max'])
                       for x in kv.values()]}, index=kv))
```

Recomputing the prefix takes about 0.8 s. Loading its cache from host
memory takes 49 ms, sixteen times less, and loading wins for a prefix of
any length, because recomputing even a short prefix has to read every
weight once. From the drive, read by a single reader with one request
outstanding, loading takes about half a second. It still wins at every
length, by a factor of 1.6, and a reader that kept many requests
outstanding would do about three times better. From the object store
loading takes 15 s and never wins within the context of the model. The
bandwidths of the three tiers, 25, 2.5 and 0.08 GB/s, lie far above the
threshold, just above it and far below it, as the three outcomes require.

The tiers of a key–value cache are therefore GPU memory, host memory and
fast drives, in this order, and there they end. The table leaves two things
out. A cache that is loaded from a drive still has to cross the host link,
and a tier that many servers share divides its bandwidth among them. Both
move the numbers, and neither changes the order.

### Data Loading <a id="subsec_lm_hw_dataloading" name="subsec_lm_hw_dataloading"></a>

We have not yet asked the oldest question about storage in machine
learning: can the drives feed the GPUs? For images the answer is often no,
unless one takes care. For a language model one multiplication settles it.
Our corpus is stored as token ids of two bytes each
([The Reference Tokenizer and Its Shards](24_chapter_lm-03-data.md#subsec_lm_tok_reference)). A server that trains at a million
tokens per second, a generous rate for one machine, reads two megabytes per
second. The cell measures what the drives deliver for such a file, read
once with `O_DIRECT`, and how fast `PackedStream`, the loader of
[Section 21.1](24_chapter_lm-04-pretraining.md#sec_lm_data_path), turns it into batches on a single core.

<a id="memory-tiers-data-rate" name="memory-tiers-data-rate"></a>

```python
%%tab pytorch
shards = d2l.fwedu_shards('100m')
read = d2l.hw_shard_read(shards, tokens=2**26)
tokens_per_s = 1e6  # a node training at a million tokens per second
need = tokens_per_s * shards.dtype.itemsize  # bytes/s of text
print(f'needed at 1M tokens/s: {need / 1e6:.0f} MB/s, '
      f'{round(read["drive_bps"] / need, -2):,.0f}x below the drive')
assert read['drive_bps'] > 1000 * need  # three orders of magnitude
```

The drives deliver 2.7 GB/s to a single reader of this file, and one core
of the loader produces more than fifty million tokens per second. The
demand is 2 MB/s, lower by three orders of magnitude, and the assertion at
the end of the cell holds it to that. Text pretraining is never bound by
storage. A corpus of a trillion tokens is 2 TB, the size of the drive in
the box.

What is bound by storage lies around the training loop. The preparation of
a corpus reads and writes the raw text many times over
([Chapter 20](24_chapter_lm-03-data.md#chap_lm_data)). Images, audio and video bring megabytes per
example where text brings bytes per token. And a checkpoint writes the
whole state at once.

For the token stream itself, bandwidth is the wrong thing to optimize.
Three other things matter. The shards have to be large enough for the tier
on which they live, by the rule above. The position in the stream has to be
a small piece of state that a restarted run can restore, as the cursor of
`PackedStream` is. And opening a shard should cost one latency and not one
latency per example. The libraries that stream datasets from object stores
are built around this list: shards of a fixed size, an index, and a
position from which a run can resume in the middle of an epoch.

### The Same Measurements on a Data-Center Server <a id="subsec_lm_hw_tiers_node" name="subsec_lm_hw_tiers_node"></a>

Everything above was measured on one machine with consumer cards, one CPU
socket and two drives. A second run is planned on a data-center server:
eight A100 cards of 40 GB, two CPU sockets, a shared file system and
GPUDirect Storage, a path on which a drive delivers its bytes into GPU
memory without a stop in host memory. That run does not exist yet. The cell
is ready for its log, and today it prints one line, which says that the run
has not been made.
<!-- campaign: lm-hw-node-storage-v1 -->
<!-- When the log is registered: its entry `node` holds the per-NUMA host-copy sums, GPUDirect Storage against the bounce buffer, the shared file system and the skips; the cell then also calls `d2l.show_node_storage(log)`, and the predictions below are replaced by its lines. -->

<a id="memory-tiers-node-twin" name="memory-tiers-node-twin"></a>

```python
%%tab pytorch
node = d2l.tier_table(d2l.hw_campaign_log('node-storage'))
```

Here is what the log should show, and what would contradict us.

The host links come first. Each A100 of such a server, whether it is a card
in a slot or a module on a board, reaches the host over the same kind of
link, PCIe of the fourth generation with 16 lanes. Its pinned copies should
therefore settle between 24 and 27 GB/s, the range of our measurements and
of the packet estimate. A rate of 27 to 28 would mean larger payloads than
we assumed, a rate above 28 an error of measurement, and a rate below 20 an
idle link or a buffer in the wrong place. Where two cards sit behind one
PCIe switch, we expect the pair to share a limit as the pairs of the box
do.

A buffer can be in the wrong place on that server in a way that the box
does not know. With two sockets, a buffer in the memory of one socket that
is copied to a GPU of the other has to cross the connection between the
sockets. We expect such copies to be slower and cannot say by how much.
Equal rates from both sockets would mean that the connection has bandwidth
to spare.

Then GPUDirect Storage. One drive delivers a few GB/s, and the host link
delivers 25. With or without the stop in host memory, the drive should bind,
and from a single drive the two paths should deliver about the same number
of bytes per second. What the direct path saves is the CPU's copy and the
traffic in host memory. A direct path several times faster than the staged
one from a single drive would contradict this reasoning. One trap is known
in advance. If the kernel module of GPUDirect Storage is not loaded,
NVIDIA's benchmark `gdsio` runs in a *compatibility mode*, which stages
through host memory under the name of the direct path. The log has to say
which mode ran.

Last, the shared file system. Its latency per file should lie between the
tens of microseconds of a local drive and the tenth of a second of the
object store, and [Eq. 22.4.1](#eq_lm_hw_shard_eff) then gives its shard size. We
expect many small files to read far more slowly than the same bytes in a few
large ones. If they do not, the rule about shards is weaker than we have
made it sound.

State that moves down a tier is still the state of one GPU, and the link
that carries it ends at one card. The 33 GB of Qwen3-8B that have to stay
in GPU memory did not fit a card of the box even after the optimizer had
left. Such a model has to be divided among several GPUs. Then bytes travel
from card to card in every step, through the very host bridges that
limited our copies to four cards and our traffic in two directions. How
they get from one GPU to another, and how fast, is the subject of
[Section 22.5](#sec_lm_server_paths).

### Summary <a id="summary-4" name="summary-4"></a>

State may live on a slower and larger tier when the GPU performs more FLOPs
for each byte that crosses the link than the ridge of the link,
$P_\textrm{eff} / \beta_\textrm{link}$, about 7,000 for the host link of
the box. For an optimizer in host memory this becomes a minimum number of
tokens per GPU and step that does not depend on the size of the model. On
the box the CPU's pass of AdamW sets that number and the link does not, and
a training run went from waiting to full overlap at the predicted step
size. The same condition keeps weights and active caches in GPU memory, and
it lets a waiting cache be parked on any tier that delivers more than one
to two GB/s: host memory or a fast drive. The rates have to be measured,
because a datasheet gives ceilings: a pinned copy gets four fifths of the
line rate of PCIe, and the missing fifth belongs to the protocol. A read
gets nine tenths of the bandwidth of a tier only above $9\alpha\beta$
bytes, which is why datasets are kept in large shards, and at two bytes per
token text pretraining is never bound by storage.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_lm_hw_tiers-active-kv" name="ex_lm_hw_tiers-active-kv"></a>**An active cache across the link.** Suppose that the key–value cache of
   every active sequence lived in pinned host memory and that each decode
   step fetched it over the host link. A step for $b$ sequences with a
   context of $L$ tokens then moves $b L k_\textrm{KV}$ bytes.
    1. A decode step performs about $2 N_\textrm{act}$ FLOPs per sequence.
       Here $N_\textrm{act}$ = 7.6 billion counts the parameters of
       Qwen3-8B with which a token is multiplied, that is, the layers and
       the output head. Show that the offload condition
       [Eq. 22.4.2](#eq_lm_hw_offload_overlap) bounds the context $L$ and that
       the batch cancels. Evaluate the bound for $k_\textrm{KV}$ = 144 KiB
       and the ridge of the box's host link.
    1. Decode is bound by memory bandwidth and not by FLOPs: the step takes
       $(W + b L k_\textrm{KV}) / \beta_\textrm{eff}$, with $W$ = 15.1 GB
       of weights and $\beta_\textrm{eff}$ = 920 GB/s
       ([Section 22.3](#sec_lm_workload_hardware)). Require that the link, at 25
       GB/s, needs no longer than the step. Show that this bounds the total
       cache $b L$, and compute the bound in tokens.
    1. What do the two bounds say about which caches a server may keep in
       host memory?

1. <a id="ex_lm_hw_tiers-activations" name="ex_lm_hw_tiers-activations"></a>**Activations across the link.** A transformer block keeps about $20d$
   values per token for the backward pass, where $d$ is the width of the
   model. Suppose that they are stored in bf16, sent to pinned host memory
   during the forward pass and fetched again during the backward pass.
    1. Qwen3-8B has $d$ = 4,096 and 36 layers, which hold $N_\textrm{body}$
       = 6.95 billion parameters. Compute the bytes of activations per
       token and layer, the FLOPs of a training step per token and layer,
       and the FLOPs per byte that crosses the link in one direction.
       Compare the result with the ridge of the box's host link.
    1. Show that the FLOPs per byte depend neither on the number of tokens
       in a step nor on the number of layers, and that they grow in
       proportion to $d$. Which models can offload their activations over
       a given link?
    1. The forward pass performs a third of the FLOPs of a step and has to
       send every byte. The backward pass performs two thirds and has to
       fetch every byte. By what factor does each pass miss the condition
       on the box? The activations of which layers could still be on their
       way down after the backward pass has begun, and what does it cost
       to let them?

1. <a id="ex_lm_hw_tiers-eight-gpus" name="ex_lm_hw_tiers-eight-gpus"></a>**Eight GPUs and one host.** Eight GPUs of one server offload their
   optimizers to the same host memory, and each processes $T$ tokens per
   step.
    1. The update of one GPU's state moves $qN$ bytes of host memory per
       step. Show that, averaged over a step, one GPU asks the host for
       $q P_\textrm{eff} / (6T)$ bytes per second, whatever the size of the
       model.
    1. Take $q$ = 40 bytes, GPUs that sustain 250 TFLOP/s and host memory
       whose triad runs at 90 GB/s, the rate that goes with this way of
       counting bytes. How many tokens per step must each GPU process so
       that the eight updates fit into the host's bandwidth? Compare with
       the threshold of the link.
    1. On the box, two cards behind one host bridge receive about 36 GB/s
       together, and the two directions of one card shared about as much.
       Suppose that a bridge passes 36 GB/s in all, for both of its cards
       and both directions. Recompute $T_\textrm{link}$ with the
       $P_\textrm{eff}$ of the box for the case that all four cards
       offload at once.
    1. Some servers join their processors to their GPUs by a link that is
       about twenty times faster than PCIe. What becomes of
       $T_\textrm{link}$ and of $T_\textrm{cpu}$ on such a machine, and
       which of the three assumptions behind the offload condition decides
       there?
    1. Name two changes to the server and one change to the optimizer that
       would lower the threshold of part 2.

1. <a id="ex_lm_hw_tiers-packets" name="ex_lm_hw_tiers-packets"></a>**PCIe packets.** The text estimated the rate of a host link from 20
   bytes of overhead per packet on the way from host to device, 24 on the
   way back, and a tenth of the link for acknowledgments and flow control.
    1. For payloads of 128, 256 and 512 bytes, compute the rate that this
       estimate allows in each direction on a link of 31.5 GB/s. Which
       payload agrees best with the 26 GB/s that we measured in huge pages
       in both directions?
    1. The two directions differ by four bytes per packet. By how much
       should their rates differ at the payload of part 1? Could
       measurements that move by a fifth from one buffer to the next show
       such a difference, and which buffers would you use to look for it?
    1. On a machine where you have administrator rights, `lspci -vv`
       prints the payload size in force as `MaxPayload` in the `DevCtl`
       line of a device. (The `DevCap` line states what the device could
       accept.) Read it for your GPU and repeat part 1 with your own
       plateau.

1. <a id="ex_lm_hw_tiers-page-cache" name="ex_lm_hw_tiers-page-cache"></a>**The page cache, measured.** Write a file of 2 GiB of random bytes to a
   local drive. Read it three times and time each read: twice with
   `dd if=FILE of=/dev/null bs=1M`, then once with `iflag=direct` added.
    1. Explain the three rates. Which of them is the drive? Why is the
       first read not a clean measurement either, on a machine that has
       just written the file?
    1. Which of the plots of this section would have shown host memory in
       place of the drives if `fio` had run without `O_DIRECT`, and at
       about what rate?
    1. The page cache is not only a trap. Under which conditions does it
       make the second epoch of a training run faster than the first, and
       how large may the dataset be for that on the box?

1. <a id="ex_lm_hw_tiers-queue-depth" name="ex_lm_hw_tiers-queue-depth"></a>**Queue depth.** With `fio`, read 4 KiB blocks at random offsets of a
   file of a few GiB with `O_DIRECT` (`--rw=randread --bs=4k --direct=1`),
   at queue depths of 1, 8 and 32 (`--iodepth`, with an asynchronous engine
   such as `io_uring`), for ten seconds each.
    1. Before you run depths 8 and 32, predict their reads per second from
       the result at depth 1, on the assumption that the drive serves
       outstanding requests in parallel.
    1. Where does the prediction fail on your drive? Relate the failure to
       the limit of 333,000 reads per second that we found on the box at a
       total depth of 256.
    1. A loader draws documents of a few kilobytes at random from a corpus
       on such a drive. What do your numbers say about the number of
       reading threads it should use?

1. <a id="ex_lm_hw_tiers-shard-check" name="ex_lm_hw_tiers-shard-check"></a>**The shard rule, checked.** The frame `obj` of the object-store cell
   holds the size and the time of every range request, and `rule` holds the
   fitted $\alpha$ and $\beta$.
    1. For each size of the single stream, divide the measured rate by the
       fitted $\beta$ and compare the result with the $\eta(s)$ of
       equation [Eq. 22.4.1](#eq_lm_hw_shard_eff). Where is the model worst?
    1. With $\alpha$ = 0.1 s and $\beta$ = 80 MB/s, which share of the
       bandwidth does a range of 16 MiB get? How large would a shard have
       to be for 99%?
    1. A loader reads one training window of 2,048 tokens, 4 KB, per
       request from the local drive, as the patient reader of the shard
       table. Compute $\eta$ and the tokens per second that it delivers.
       Is that a problem for a server that trains at a million tokens per
       second? What does your answer say about when the rule matters?

1. <a id="ex_lm_hw_tiers-exposed-tail" name="ex_lm_hw_tiers-exposed-tail"></a>**Without the delay.** Consider the offloaded run without the delayed
   parameter update: the update of a step has to be installed before the
   next step begins. Use the run's numbers: 0.09 s for the transfers, 0.31
   s for the update on its own, and 56 µs of computing per token.
    1. If nothing overlapped, a step would take the sum of the three times.
       From which step size on would the overhead be below 10%?
    1. The gradient of a tensor exists once the backward pass has reached
       it, so its trip down and its update can begin while the backward
       pass continues. With which part of the step can the update overlap
       at most? Which tensor's update is exposed whatever one does, and why
       is that tensor an unlucky one in a model with a tied embedding of 67
       million parameters? Estimate its exposed time from 0.34 ns per
       parameter and the rate of the link.
    1. Set the time that the delay saves against the staleness that it
       introduces. For which step sizes would you train without the delay?

1. <a id="ex_lm_hw_tiers-kv-store" name="ex_lm_hw_tiers-kv-store"></a>**A cache store with two tiers.** This problem is open. A server keeps
   waiting key–value caches in host memory and, when that is full, on a
   local drive. A cache of $n$ tokens that is needed again saves the time
   of recomputing it less the time of loading it.
    1. Express the saving per hit and per byte of cache for each tier with
       [Eq. 22.4.4](#eq_lm_hw_kv_breakeven) and the numbers of the table. Why
       does the length of the prefix hardly matter, and what matters in its
       place?
    1. Host memory is full. Propose a rule that decides which caches stay
       there, which move to the drive and which are dropped, from the
       probability that a cache is needed again and from its size.
    1. The drive is shared by $r$ servers that read at the same time. How
       does the rule of part 2 change, and at which $r$ does the drive of
       the box stop being worth using for Qwen3-8B?

## Data Paths inside a Server <a id="sec_lm_server_paths" name="sec_lm_server_paths"></a>

When we trained on four GPUs in [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise), the cards
exchanged their gradients at about 2.4 GB/s. The same cards sit in PCIe
slots whose wires carry more than 30 GB/s in each direction, and
[The Host Link](#subsec_lm_hw_host_link) has just measured a copy between pinned
host memory and one card at about 25 GB/s. One set of wires gives us three
rates, with a factor of ten between the last two. When we first met the gap,
we explained it in two steps. The cards of our machine cannot address each
other, so every byte makes a detour through host memory, and a copy between
two cards can then be no faster than a copy to one. The remaining factor of
ten we traced to the library that runs the exchange, which carries the
bytes along the detour with kernels of its own. Both statements were true.
They rested on one benchmark, on one pair of cards, in one machine, and we
shall see that even the choice of the pair was not innocent.

The next server you use will be wired differently. It may be a rented
machine with eight data-center GPUs, of which you know the hourly price and
little else. Which of its GPUs can exchange data quickly, and which only by
way of the CPU? How much faster is quickly? And does the difference matter
for the job you want to run? A training job does not copy bytes between two
cards for its own sake. It runs operations in which all cards send and
receive at once, and some of these load the wiring of a server far more
than others.

The idea of this section is to draw the server as a graph. Its nodes are
GPUs, switches, bridges and CPU sockets. Its edges are links, and every edge
has two numbers: a latency, the fixed time of any transfer, and a bandwidth.
With the graph in hand we can ask of any two cards which path their bytes
take, and of any operation how many bytes it pushes through the busiest
edge. We need not guess the graph. Every machine with NVIDIA GPUs prints it
on request, as a matrix.

In [Section 22.4](#sec_lm_memory_tiers) bytes left a GPU for host memory and for
storage, over the first link outside the chip. Here they travel from GPU to
GPU inside one server. The network between servers follows in
[Section 22.6](#sec_lm_networks).

<a id="server-paths-imports" name="server-paths-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

The machine we ask first is *the box*, as this chapter calls the machine
this book is built on: four RTX 4090 cards in one PCIe server
([Figure: Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in…](19_chapter_computational-performance.md#fig_pcie_topology)). The command `nvidia-smi topo -m` prints, for
every pair of devices, a code for what lies between them, and
`nvidia-smi topo -p2p r` prints whether the driver lets one GPU read the
memory of another. `hw_capture` runs such a command and returns its text, so
on your machine this cell describes your machine, and the reading below
describes ours. `show_topo` prints the two matrices side by side. For
contrast it adds a line each for two machines that we did not measure. Their
matrices were posted by users in public GitHub issues, and the cell counts
the codes in them.

<a id="server-paths-topology" name="server-paths-topology"></a>

```python
%%tab pytorch
topo = d2l.parse_topo_matrix(d2l.hw_capture('topo'))  # nvidia-smi topo -m
p2p = d2l.parse_topo_matrix(d2l.hw_capture('topo-p2p'))  # topo -p2p r
d2l.show_topo(topo, p2p, samples=('nvswitch-node', 'bridged-workstation'))
```

Read the left matrix first. `PHB` joins GPU 0 with GPU 1 and GPU 2 with
GPU 3: the path between such cards passes one *host bridge*, the point at
which PCIe devices attach to the CPU. `NODE` joins every other pair, whose
path passes two host bridges of the same CPU. So the four cards form two
pairs. The right matrix has the same entry for every pair, and it is not
good news: `CNS` stands for "chipset not supported", which is the driver's
way of saying that no card here may read another's memory. The line below
the matrices says that all four cards are attached to the same 64 CPU cores
and to one memory node.

The two sample machines look different. In the first, all 28 pairs of its
eight GPUs carry the code `NV12`: twelve NVLinks, direct links from GPU to
GPU of a kind that our cards do not have. In the second, a workstation with
five GPUs, two pairs carry that code, and the other eight pairs are related
only through PCIe switches (`PXB`) or across two memory nodes (`SYS`).

Three machines and five codes, then. The rest of this section turns the
codes into a graph and puts a rate on every edge. It measures the edges of
the one machine we own, and it counts what the operations of parallel
training ask of a graph. Two of the three machines have links that the box
lacks, and what we can say about those today is derivation and prediction.
We mark it as such.

### The Server as a Graph <a id="subsec_lm_hw_server_graph" name="subsec_lm_hw_server_graph"></a>

A server contains more than GPUs, and bytes that leave a GPU pass through
some of the rest. Let us list the parts, from the GPU outwards.

Every GPU has a PCIe link to the host. The link ends in a host bridge, and
a tree of PCIe devices is rooted there. A CPU has several host bridges, and
each serves a few slots: on the box, GPUs 0 and 1 hang below one and GPUs 2
and 3 below another. Between a slot and its host bridge there may be a
*PCIe switch*, a chip that fans one link out into several. This is how
eight GPUs and their network cards (NICs) all find a place on two CPUs.

A server with two CPU sockets has two such forests, joined by the CPU
vendor's own interconnect between the sockets. The cores of a socket and
the memory attached to them form one or more *NUMA nodes*, for non-uniform
memory access: from a given core, memory on another node is farther away
than its own. The box has one socket, and its matrix reported one node.

Data-center GPUs have a second set of links that bypasses all of this.
*NVLink* runs from GPU to GPU. It comes in two forms, which correspond to
the two forms in which such a GPU is sold. A PCIe card plugs into a slot,
and two cards can be joined by an *NVLink bridge*, a connector across their
top edges. An SXM module has no slot. On the eight-GPU baseboard of a
training server it sits with seven others, and its NVLinks run through the
board to *NVSwitch* chips that connect every module to every other. In the
first form a GPU has one fast partner. In the second it has seven.

The topology matrix names what the path between two devices has to
traverse in this structure. [Table: Relation codes of `nvidia-smi topo -m`: what the path between two…](#tab_lm_hw_topo_codes) lists the codes,
from near to far, in the words of the tool's own legend. A warning about
one word is in order. The word bridge does three jobs in this section, and
only one of the three is a connector that you can hold in your hand. A host
bridge is part of a CPU, an NVLink bridge joins two cards, and the plain
"PCIe bridges" of the legend are the ports of a PCIe switch.

Relation codes of `nvidia-smi topo -m`: what the path between two devices of a server traverses, from near to far.

<a id="tab_lm_hw_topo_codes" name="tab_lm_hw_topo_codes"></a>

| code | the path between the two devices traverses |
|---|---|
| `NV#` | a bonded set of # NVLinks |
| `PIX` | at most a single PCIe bridge |
| `PXB` | several PCIe bridges, but no host bridge |
| `PHB` | a PCIe host bridge, typically in the CPU |
| `NODE` | the interconnect between two host bridges of one NUMA node |
| `SYS` | the interconnect between two NUMA nodes |

An edge of the graph needs a rate. For PCIe we can compute it. A link has up
to 16 *lanes*, and a lane is one differential pair of wires in each
direction. In the fourth generation of PCIe a lane carries 16 gigabits per
second, and of every 130 bits on the wire 128 are data. A link of 16 lanes
therefore moves

$$
16 \times 16\ \textrm{Gb/s} \times \frac{128}{130} \times \frac{1}{8}
= 31.5\ \textrm{GB/s}
$$

in each direction, and each generation doubles the rate of a lane. For
NVLink and its relatives there is nothing to compute from, so we transcribe
the vendors' pages, with the care that [Five Numbers and Three Ratios](#subsec_lm_hw_ratios) asked
for: a vendor adds both directions. The 600 GB/s of an A100's NVLink are 300
GB/s each way, over twelve links. The "64 GB/s" that the same datasheet
prints for PCIe is both directions at the raw rate of the wires,
$2 \times 16 \times 16 / 8$, before the 128-of-130 coding. A transfer
travels in one direction and sees half of the headline. `links_table` loads
the sourced rows and computes the PCIe rows.

<a id="server-paths-links-table" name="server-paths-links-table"></a>

```python
%%tab pytorch
links = d2l.links_table()
```

The first column is the one to use. Within a single card the two kinds of
link lie an order of magnitude apart: an A100 reaches its host at 31.5 GB/s
and its NVLink partners at 300. The Gen 6 row is the raw rate of the wire,
before coding overhead. NVLink-C2C is a link of another kind. It joins a CPU
to its GPU in place of PCIe, at seven times the rate of a fifth-generation
PCIe link.

The last row shows why even the first column needs a second look. By AMD's
datasheet an MI300X has seven Infinity Fabric links of 64 GB/s per
direction, one to each of the seven other chips on its board. The 448 GB/s
of the table is their sum. A chip reaches it only while it talks to all
seven partners at once, and any one pair has 64. Behind an NVSwitch the
opposite holds: a GPU may spend all twelve of its links on one partner, and
has to divide them when it talks to several. The sum over a chip's links is
a property of the chip. How much of it a pair of chips sees is a property of
the graph.

Now the matrix can become a graph. Devices related by `PIX` or `PXB` hang
below a common PCIe switch, devices related by `PHB` below a common host
bridge, and devices related by `NODE` on a common NUMA node, while `SYS`
joins two NUMA nodes, which may be two sockets or two parts of one. A pair
marked `NV12` is joined by twelve NVLinks. When every pair of eight GPUs is
marked so, the twelve links cannot belong to one pair, since a GPU has
twelve in all and seven partners: the GPUs hang off a switch. `topo_graph`
applies these rules and labels each edge with its rate from the table, and
`show_edges` lists the edges.

<a id="server-paths-graph" name="server-paths-graph"></a>

```python
%%tab pytorch
g = d2l.topo_graph(topo, links)
d2l.show_edges(g)
```

Four GPUs, two host bridges and one CPU: the box is a small tree, the one
that [Figure: Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in…](19_chapter_computational-performance.md#fig_pcie_topology) draws. Two of its six edges have no rate.
They lie inside the processor, and no datasheet states how fast a CPU moves
bytes between two of its own host bridges. We shall have to measure them.

The two sample machines give other graphs. In the eight-GPU server every GPU
has one edge of 300 GB/s per direction to the switch, and the graph of its
GPUs is a star. The switch at the center is built so that traffic between
one pair does not slow another, which makes this the simplest machine to
reason about, and not the cheapest to build. The workstation has two edges
of that rate, one inside each bridged pair. Every other pair of its GPUs
communicates through PCIe switches, and its fifth GPU sits on the far NUMA
node, `SYS` away from the other four. A server that is sold with eight PCIe
cards in four bridged pairs carries the same idea through; the workstation
is a smaller and less regular instance of it.

<!-- Figure slot: fig_lm_hw_server_graph: an eight-GPU A100 server drawn
both ways, side by side: SXM modules as a star around NVSwitch, and PCIe
cards in four NVLink-bridged pairs below PCIe switches and two sockets;
edges labeled with the per-direction rates of the links table (drawn from
the datasheets, not from the five-GPU workstation sample). -->

#### Peer-to-Peer, Copy Engines and NUMA <a id="subsec_lm_hw_p2p" name="subsec_lm_hw_p2p"></a>

An edge in the graph is a possibility. Whether bytes take it is decided by
software, and three decisions matter.

The first is *peer-to-peer access*: one GPU reads or writes the memory of
another directly, across PCIe or NVLink, and the bytes never touch host
memory. NVIDIA's name for it is GPUDirect peer-to-peer. The driver grants it
pair by pair, and the second matrix of our opening cell is its answer. On
the box the answer is no for every pair. The driver then *stages* a copy
from one card to another: the source card writes the bytes into a buffer in
host memory over its own PCIe link, and the target card reads them from
there over its link. This is the highlighted path of
[Figure: Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in…](19_chapter_computational-performance.md#fig_pcie_topology), up one link, through host memory and down
another. Remember the word. Every transfer that we measure on the box is
staged.

The same permission exists for network cards. With GPUDirect RDMA, for
remote direct memory access, a NIC reads GPU memory directly and sends it to
another server, again without a stop in host memory. The path is short only
if the NIC sits below the same PCIe switch as its GPU, `PIX` or `PXB` in the
matrix. The eight-GPU sample shows what happens otherwise: its two NICs are
`PXB` to two of the GPUs and `SYS` to the other six.

The second decision is where a process runs. On a server with several NUMA
nodes, a process on one node that feeds a GPU attached to another stages its
data in memory on the wrong side, and every byte crosses the interconnect
between them. Pinning the process to the cores next to its GPU avoids this,
and the topology matrix lists those cores for every GPU. On the box every
GPU lists all 64 cores of the one node, and there is nothing to get wrong.

The third decision is who moves the bytes. A GPU has *copy engines*, small
units that transfer blocks of memory across PCIe or NVLink without occupying
a single SM, and a plain copy between devices is their work. A library may
instead move data with a kernel, whose threads on the SMs load bytes on one
side of a link and store them on the other. NCCL, the library behind every
all-reduce of [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise), does so, as we saw there
(Hu et al., 2025): a kernel can add the arriving numbers to
its own while it moves them, which is what a reduction needs. Nothing
guarantees that the two ways are equally fast. On the box the difference
between them will turn out to be the largest effect we measure.

Whoever moves the bytes, a transfer has a fixed cost that does not depend on
its size: a call into the driver, a kernel to launch, two devices to
synchronize. For a small message the fixed cost is all there is. So one
number per edge will not do, and we need two.

### Link Measurements <a id="subsec_lm_hw_measure_links" name="subsec_lm_hw_measure_links"></a>

The simplest model with two numbers is a straight line, and we have used it
once already. A transfer of $n$ bytes takes

$$
t(n) = \alpha + \frac{n}{\beta},
$$

<p align="right">(22.5.1)</p>

<a id="eq_lm_hw_alpha_beta" name="eq_lm_hw_alpha_beta"></a>

a latency $\alpha$ in seconds plus the bytes divided by a bandwidth $\beta$
in bytes per second. [The Host Link](#subsec_lm_hw_host_link) fitted this line to
the host link, to a drive and to an object store. It is the
latency–bandwidth model (Hockney, 1994), which
[Communication Cost and Scaling](19_chapter_computational-performance.md#subsec_mg-accounting) applied to one all-reduce. That section
wrote $\beta_\textrm{link}$ for the time per byte, and our $\beta$ is its
inverse. The product of the two parameters is a size. A message of
$n_{1/2} = \alpha\beta$ bytes spends half of its time on the fixed cost
and travels at half of $\beta$. A message much smaller than $n_{1/2}$
costs $\alpha$ whatever its size, and only a message much larger sees the
bandwidth.

Two measurements at the two ends of the line give its parameters without
any fitting, and we begin with those, on the edges themselves, before any
collective operation. Every ordered pair of cards copies a buffer of 256
MiB with `copy_` from one device to the other, which is far above any
plausible $n_{1/2}$ and gives the bandwidth. For the latency the pair copies
4 bytes a hundred times in a row, and we divide the time by a hundred.
Li et al. (2020) measured every class of link on six servers in
this manner, and found that it matters which GPUs of a server a job is
given.

As everywhere in this chapter, the cell shows a recorded run on the box and
repeats a few points on your machine as a live check
([Measurements of One Chip](#subsec_lm_hw_measure)). The heat map has one cell per ordered
pair, labeled with its rate and its relation code. Three of the printed
lines belong to runs in which two copies go on at the same time, and we
come to them in a moment. A copy over one PCIe link cannot exceed the 31.5
GB/s of the table, and the cell asserts that none does.

<a id="server-paths-gpu-matrix" name="server-paths-gpu-matrix"></a>

```python
%%tab pytorch
mat = d2l.hw_gpu_matrix(nbytes=2**28)
d2l.plot_gpu_matrix(mat)  # GB/s per ordered pair, labelled by relation
host = links.loc['PCIe Gen 4 x16', 'gbs_per_dir']  # one host link, GB/s
assert not mat['peer'].any()  # S1: the driver refuses peer access
assert np.nanmax(mat['gbs']) < host  # every copy crosses two host links
```

Peer access is refused, so every one of these copies was staged. A pair
across the two bridges copies at 22 GB/s and a pair behind one bridge at
19.5. Compare both with the 25 GB/s of a pinned copy between host memory and
a single card ([The Host Link](#subsec_lm_hw_host_link)): a copy between two cards
runs at 0.8 to 0.9 of the rate of a copy to one. That is better than one
might fear. The bytes cross two links, and a copy that went all the way up
before it started down would manage half the rate. The two legs must
therefore overlap in time, with the driver passing the buffer along in
pieces. NVIDIA's own test program, run with peer access disabled, reports
the same 19 to 22 GB/s.

Four bytes take 18 to 19 µs on every pair, as an average over a run of
copies that follow one another without a pause. A latency that is the same
wherever the bytes go is the cost of software and not of distance. With
$\alpha$ near 19 µs and $\beta$ near 22 GB/s, the half-bandwidth size
$\alpha\beta$ is about 400 kB: on this path a message of 400 kB costs twice
as much as a message of 4 bytes, and no more.

Now look at which pairs are slow. The matrix calls GPUs 0 and 1 closer to
each other than GPUs 0 and 2, with one host bridge between the former and
two between the latter. With peer access the closer pair would have the
shorter path. With staging it has the more crowded one. Both legs of its
copy pass through the same host bridge, one upward and one downward, while a
copy across the bridges uses each bridge for one leg only. The pair behind
one bridge is a tenth slower. On a staged machine, near in the matrix does
not mean fast.

What do two copies share when they run at the same time? Three runs ask
this, each with two copies of 256 MiB at once. Two copies that each stay
behind their own bridge move 35 GB/s together, nine tenths of twice 19.5,
so they hardly disturb each other. Two copies that both go from the first
bridge to the second move 28 GB/s together, which is less than two thirds
of twice 22. And one card that sends to two partners delivers 25 GB/s in
all, hardly more than the 22 it delivers to one: both copies leave through
the card's own link.

The second of these numbers puts a rate on the path that the datasheets
left empty. Staged traffic from one bridge to the other moves at about 28
GB/s in one direction. Which part of the path sets this rate, the
experiment does not say: the bytes climb through one bridge, cross the CPU
and descend through the other bridge, and the two copies load all three
alike. We write 28 GB/s on both empty edges for now, which amounts to
assuming that a bridge passes this much in each direction, whatever the
other direction is doing. The assumption will be tested before the section
ends, and it will not survive.

#### Collectives on the Box <a id="subsec_lm_hw_box_collectives" name="subsec_lm_hw_box_collectives"></a>

So much for pairs. Training runs *collectives*, operations in which every
GPU of a group sends and receives at once. [Table: The collective operations behind data-parallel and sharded training](19_chapter_computational-performance.md#tab_collectives) listed
the four that matter: the all-reduce, after which every GPU holds the sum
of what all of them had; reduce-scatter and all-gather, which are its two
halves; and the all-to-all, in which every GPU sends a different slice of
its data to every other GPU. NCCL implements them, and its companion
benchmark, nccl-tests, times them.

The benchmark reports two rates, and we need both. For a message of $S$
bytes per GPU that takes a time $t$, the *algorithm bandwidth* is $S / t$.
It falls as GPUs are added even when no link slows down, because each GPU
then exchanges a larger part of its message with others. The *bus
bandwidth* corrects for that. We used it for two cards in
[Communication Cost and Scaling](19_chapter_computational-performance.md#subsec_mg-accounting), and here is where its factor comes from. It
multiplies the algorithm bandwidth by the number of bytes that the link of
each GPU carries per byte of the message. For $k$ GPUs,

$$
\textrm{bus bandwidth} \\;=\\; \phi\\, \frac{S}{t},
\qquad
\phi =
\begin{cases}
2(k-1)/k & \textrm{for an all-reduce,} \\
(k-1)/k & \textrm{for the other three.}
\end{cases}
$$

<p align="right">(22.5.2)</p>

<a id="eq_lm_hw_busbw" name="eq_lm_hw_busbw"></a>

The first factor is the traffic of the ring all-reduce of
[Ring Allreduce](19_chapter_computational-performance.md#subsec_mg-ring), in which every GPU sends $2(k-1)S/k$ bytes. In the
other three collectives a GPU sends or receives $(k-1)S/k$ bytes. The
definition is chosen so that a collective whose time is set by the GPUs' own
links reads as the rate of one link, for every operation and every $k$. Keep
the condition in mind. Bus bandwidth is a statement about links only when
every link carries the same load.

The same counting gives the time of a collective in the form of
[Eq. 22.5.1](#eq_lm_hw_alpha_beta). A ring all-reduce takes $2(k-1)$ steps, and in
each step every GPU passes $S/k$ bytes to its neighbor. With a latency
$\alpha$ per step it takes $2(k-1)\bigl(\alpha + S/(k\beta)\bigr)$: the
fixed cost grows with the number of steps, and the slope is $\phi / \beta$.
All-gather, reduce-scatter and an all-to-all through a switch take $k - 1$
such steps. A binary tree reaches all GPUs in $\lceil \log_2 k \rceil$
levels, up and down, and sends the whole message over every hop: fewer
steps and more bytes, which suits a message so small that its cost is
mostly $\alpha$. In the next cell `nccl_busbw_factor` is $\phi$, and
`coll_time` holds the three formulas. Which of them a library should pick
for a given message is the subject of [Section 22.7](#sec_lm_collectives).

<a id="server-paths-busbw-def" name="server-paths-busbw-def"></a>

```python
%%tab pytorch
def nccl_busbw_factor(op, k):  #@save
    """Bus bandwidth over algorithm bandwidth (nccl-tests' convention): the
    bytes each GPU's link carries per byte of the message."""
    op = op.replace('_', '')
    if op == 'allreduce':
        return 2 * (k - 1) / k  # reduce-scatter, then all-gather
    if op in ('allgather', 'reducescatter', 'alltoall'):
        return (k - 1) / k
    if op in ('broadcast', 'reduce'):
        return 1.0
    raise ValueError(f'unknown collective {op!r}')

def coll_time(op, S, k, alpha, beta, algo='ring'):  #@save
    """Seconds for a collective of S bytes per GPU on k GPUs, alpha (s)
    per step, beta (bytes/s) per link and direction: a ring (direct for
    all-to-all on a crossbar), or algo='tree' for the binary-tree
    all-reduce (reduce up, broadcast down, the whole message per hop)."""
    op = op.replace('_', '')
    if op not in ('allreduce', 'allgather', 'reducescatter', 'alltoall'):
        raise ValueError(f'coll_time does not model {op!r}')
    if algo == 'tree' and op == 'allreduce':
        return 2 * math.ceil(math.log2(k)) * (alpha + S / beta)
    if algo != 'ring':
        raise ValueError(f'no {algo} {op} in this model')
    steps = 2 * (k - 1) if op == 'allreduce' else k - 1
    return steps * (alpha + S / (k * beta))  # S / k bytes per step
```

We sweep the message from 8 bytes to 256 MiB in three placements: the pair
of cards behind one host bridge, a pair across the two bridges, and all four
cards. Every placement runs the all-reduce and the all-to-all, and the four
cards run all-gather and reduce-scatter as well. The first calls of a run
include the setup of NCCL's connections, so each size is timed after
warm-up calls that are discarded. NCCL also reports how it connects the
cards when asked to log, and the first line of the output quotes its
answer. The plot shows the bus bandwidth of NCCL's default algorithm
against the message size, with a dashed line at the rate of one pinned host
copy.

<a id="server-paths-nccl-sweeps" name="server-paths-nccl-sweeps"></a>

```python
%%tab pytorch
nccl = d2l.nccl_sweeps('box')
d2l.plot_nccl(nccl, host_link=d2l.hw_box_log('box-storage'))
```

The transport between the cards is `SHM`, shared memory: since peer access
is refused, NCCL lets the cards meet in a buffer in host memory. On the left
of the plot every curve rises in proportion to the message size, which is
what a fixed time per message looks like. On the right every curve is flat,
at 2 to 4 GB/s. The dashed line marks one pinned copy between host memory
and a card, the 25 GB/s of [The Host Link](#subsec_lm_hw_host_link), and the staged
copies of the heat map ran below it. On the same wires, between the same
cards, a collective moves bytes six to ten times more slowly than a plain
copy. This is the 2.4 GB/s of [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise) again, now
for every placement and operation, and the plot adds what one number could
not say: the wire is not what limits NCCL on this machine.

Before we ask what does, let us put numbers on the curves, one $\alpha$ and
one $\beta$ for each collective and placement. This time we have a whole
sweep of sizes for each of them, and we fit. The tool is `fit_alpha_beta` of
[The Host Link](#subsec_lm_hw_host_link), a weighted least-squares fit of
[Eq. 22.5.1](#eq_lm_hw_alpha_beta) in which a point with time $t$ has the weight
$1 / t^2$. The weights matter. Our messages run from 8 bytes to 256 MiB and
their times from microseconds to a tenth of a second, so an unweighted fit
would attend to the few largest messages and return noise for $\alpha$.
With these weights the relative error of every point counts alike (exercise
[The weighted fit](#ex_lm_hw_paths-fit)).

Two parameters are a bold summary of a path that contains a driver, page
tables, staging buffers and caches. We should expect the line to fail
somewhere, and it fails here. The curves are not the straight lines of
[Eq. 22.5.1](#eq_lm_hw_alpha_beta). The bus bandwidth rises to a peak at messages
of about a megabyte and then settles on a lower plateau, so that one line
through all sizes would report a rate that the large messages do not reach.
The large copies of [The Host Link](#subsec_lm_hw_host_link) did not lie on one
line either, and we do here what we did there: we fit in two pieces. The
latency $\alpha$ comes from `fit_alpha_beta` on the messages of up to 64
KiB, and $\beta$ is the median rate of the messages of 4 MiB and more,
stated in the convention of bus bandwidth so that it reads as the rate of a
link. The intervals in the table are 95% intervals over three separate
processes. They say how well a run repeats, and nothing about how well a
line fits.

<a id="server-paths-fits" name="server-paths-fits"></a>

```python
%%tab pytorch
ab = d2l.fit_collectives(nccl, alpha_below=2**16, plateau_from=2**22)
d2l.show_fits(ab)
pairs = ab.loc[('all_reduce', 2)].beta / 1e9  # GB/s: PHB and NODE pairs
assert ((pairs > 1) & (pairs < 5)).all()  # S2: a few GB/s on either pair
assert ((ab.alpha > 1e-6) & (ab.alpha < 1e-3)).all()  # S5: microseconds
```

Read the columns in turn. The latencies are tens of microseconds, between 13
and 37 µs, of the same order as the 19 µs of a 4-byte copy. Each is the
fixed cost of a whole collective. The formulas above want a latency per
step, which is this $\alpha$ divided by the number of steps of a ring,
$2(k-1)$ for an all-reduce; the fits carry it as `alpha_step`. The
half-bandwidth sizes count bytes of the message, so they are $\alpha$ times
the algorithm bandwidth $\beta / \phi$. They lie between 30 and 110 KiB. A
message of a few kilobytes costs a collective on this machine its latency
and little else, and at 30 to 110 KiB the latency and the bytes cost the
same.

The plateaus fall into two groups. Everything that runs on four cards, and
everything on the pair behind one bridge, settles between 2.2 and 2.4 GB/s.
The pair across the bridges reaches 3.5 GB/s for the all-reduce and 3.1 for
the all-to-all. The pair that the matrix calls closer is the slower one
again, now by a factor of 1.5 for the all-reduce, and the intervals of the
two pairs are far apart. Three experiments agree on the order: the staged
copies above, these collectives, and the runs of the next cell. A host
bridge that both directions of a pair's traffic have to share is consistent
with all three.

What holds the plateau down? In [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise) we met a
suspect and a way to question it. The suspect is the way NCCL moves the
bytes: its kernels load and store through the shared buffer with threads on
the SMs, whereas the plain copy was done by the copy engines. The way to
question it is an undocumented setting, `NCCL_SHM_USE_CUDA_MEMCPY=1`, which
makes the shared-memory transport use the copy engines as well, and which
made a bare all-reduce four to five times faster there. We repeat that
experiment on one pair of each kind, with a message of 256 MiB, because two
pairs can tell us something that one could not: whether the gap between
them belongs to NCCL or to the path.

<a id="server-paths-copy-engine" name="server-paths-copy-engine"></a>

```python
%%tab pytorch
ce = d2l.copy_engine_effect(nbytes=2**28)  # one pair per relation class
assert (ce.knob / ce.default > 2).all()  # S3: copy engines, not the link
```

The setting multiplies the bus bandwidth by about five on both pairs: from
2.4 to 11.5 GB/s behind one bridge, and from 3.7 to 19.8 GB/s across the
bridges. (The 3.5 GB/s of the table is the median over the sizes from 4
MiB, and the plateau is not quite flat: at 256 MiB alone this pair reads
3.7.) With the copy engines at work, the all-reduce across the bridges
comes within a tenth of the 22 GB/s of a plain copy. This is the one
experiment of the section that changes a cause and watches the effect, and
its result is clear. The plateau of the default path is set by the
SM-driven copy through shared memory, and the PCIe links had most of their
capacity to spare.

The second pair is what this section adds to the experiment. The gap
between the two pairs does not close when NCCL's kernels are taken out of
the way. It widens to a factor of 1.7. The slowness of the pair behind one
bridge therefore belongs to the path and not to NCCL.

It would be pleasant to end by recommending the setting. We cannot. With the
version of PyTorch that this book uses, it deadlocks distributed training
when an all-reduce overlaps with the backward pass
([Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise)). Treat it as an instrument that shows
where the time goes, and never as a setting for a training job. The fits
of the table are stored with the recorded run, and later sections of this
chapter read them with `d2l.box_alpha_beta` wherever a formula needs the
link of the box.

### Bisection and the All-to-All <a id="subsec_lm_hw_bisection" name="subsec_lm_hw_bisection"></a>

So far we loaded one pair at a time, or let NCCL load all cards without
asking which edge suffered. A collective loads many edges at once, and its
time is set by the busiest of them. Which edge that is depends on the
collective and on the graph, and for one collective, the all-to-all, it
depends on the graph very much. General graphs are awkward to study. Let us
therefore start with the simplest one, and then spoil it in the simplest
way.

The simplest graph is a *crossbar*: $k$ GPUs, each with one link of rate
$\beta$ per direction into an ideal switch, which connects any sender to any
receiver without interference from the others. A server with NVSwitch is
built to be one. In an all-to-all of $S$ bytes per GPU, every GPU sends
$S/k$ bytes to each of the $k-1$ others. Its link carries $(k-1)S/k$ bytes
out and as many in, and the operation takes $(k-1)S/(k\beta)$. The ring
all-reduce moves twice as many bytes over each link and takes twice as
long. Both have the bus bandwidth $\beta$, as the definition intended.

Now split the GPUs into two groups of $k/2$. Each group hangs below a switch
of its own, and each switch has a single *uplink* of rate $\beta_u$ per
direction, through which all traffic to and from the other group must pass.
This two-level tree is the box, if we read its host bridges as the switches.
It is also a server whose GPUs sit below two PCIe switches and, one level
up, a pair of servers joined by a network.

What does each collective send over an uplink? Take the ring first, and let
the GPUs of a group be neighbors in it. Then only two of its $k$ edges join
the groups, one in each direction, and an uplink carries what one edge of
the ring carries: $2(k-1)S/k$ bytes each way, the load that every GPU's own
link has anyway. As long as $\beta_u \geq \beta$, the ring does not notice
that the tree is there.

The all-to-all is another matter. Each of the $k/2$ GPUs of a group has
$S/k$ bytes for each of the $k/2$ GPUs of the other group, and all of them
leave through one uplink:

$$
\frac{k}{2} \cdot \frac{k}{2} \cdot \frac{S}{k} \\;=\\; \frac{kS}{4}
\quad \textrm{bytes per direction.}
$$

The uplink needs at least $kS/(4\beta_u)$ for these bytes. Dividing by the
time on the crossbar gives

$$
\frac{t_\textrm{tree}}{t_\textrm{crossbar}} \\;\geq\\;
\frac{k^2}{4(k-1)} \cdot \frac{\beta}{\beta_u}.
$$

<p align="right">(22.5.3)</p>

<a id="eq_lm_hw_bisection" name="eq_lm_hw_bisection"></a>

For eight GPUs and an uplink as fast as the link of a GPU the factor is
$64/28$, about 2.3. For large $k$ it approaches $k/4$. The uplink's load
under a ring stays below $2S$ however many GPUs join, and its load under an
all-to-all grows in proportion to their number.

The quantity behind this result has a name. Cut a network into two halves
with equally many GPUs, in the way that severs the least capacity. The total
rate of the severed links is the *bisection bandwidth*. A crossbar has
$(k/2)\beta$, since every GPU of one half can send across at its full rate.
Our tree has $\beta_u$. An all-to-all sends half of every message across
such a cut, so the bisection bounds its time, whereas a well-ordered ring
crosses the cut on two edges however large the halves are. Of all
collectives the ring asks least of a topology, and the all-to-all asks
most.

`tree_link_loads` routes either pattern through such a tree, flow by flow,
and returns the bytes on every link in its busier direction. `pattern_time`
divides the bytes of each link by its rate and takes the largest quotient,
and `a2a_busbw_ratio` turns two such times into the ratio of bus bandwidths
that nccl-tests would report. The option `staged` describes a machine like
ours, in which even two GPUs of one group exchange bytes by way of host
memory, above the uplinks.

<a id="server-paths-tree-loads-def" name="server-paths-tree-loads-def"></a>

```python
%%tab pytorch
def tree_link_loads(k, groups, pattern, S=1.0, staged=False):  #@save
    """Bytes on each link of a two-level tree, its busier direction, when
    k GPUs (groups: the GPUs below each uplink) run pattern on S bytes per
    GPU: 'alltoall' (S / k to every other GPU) or 'allreduce' (a ring in
    the groups' order, 2 (k - 1) / k S over each ring edge). Keys 'GPU i'
    and 'uplink g'. staged: every byte passes through host memory above
    the uplinks, even between two GPUs of one group."""
    group = {i: gi for gi, grp in enumerate(groups) for i in grp}
    assert len(group) == k, 'groups must hold the k GPUs once each'
    if pattern == 'alltoall':
        flows = [(i, j, S / k) for i in group for j in group if i != j]
    elif pattern == 'allreduce':
        ring = [i for grp in groups for i in grp]
        flows = [(i, j, 2 * (k - 1) / k * S)
                 for i, j in zip(ring, ring[1:] + ring[:1])]
    else:
        raise ValueError(f'unknown pattern {pattern!r}')
    load = {}  # (link, direction): bytes
    for i, j, b in flows:
        hops = [(f'GPU {i}', 'up'), (f'GPU {j}', 'down')]
        if staged or group[i] != group[j]:
            hops += [(f'uplink {group[i]}', 'up'),
                     (f'uplink {group[j]}', 'down')]
        for hop in hops:
            load[hop] = load.get(hop, 0) + b
    out = {}
    for (link, _), b in load.items():
        out[link] = max(out.get(link, 0), b)
    return out

def pattern_time(k, groups, p, beta, beta_u, S=1.0, staged=False):  #@save
    """Seconds of pattern p on the two-level tree: the busiest link's
    bytes over that link's rate (bytes/s: beta for a GPU's link, beta_u
    for an uplink)."""
    loads = tree_link_loads(k, groups, p, S, staged)
    return max(b / (beta_u if link.startswith('uplink') else beta)
               for link, b in loads.items())

def a2a_busbw_ratio(k, groups, beta, beta_u, staged=False):  #@save
    """Predicted bus bandwidth of the all-to-all over the ring
    all-reduce's on a two-level tree (busbw = factor x S / time)."""
    busbw = {p: nccl_busbw_factor(p, k)
             / pattern_time(k, groups, p, beta, beta_u, staged=staged)
             for p in ('alltoall', 'allreduce')}
    return busbw['alltoall'] / busbw['allreduce']
```

We check the derivation for four and for eight GPUs, with an uplink as fast
as the link of a GPU. Expect an uplink load of $kS/4$ for the all-to-all and
of $2(k-1)S/k$ for the ring.

<a id="server-paths-d2" name="server-paths-d2"></a>

```python
%%tab pytorch
for k in (4, 8):  # two groups of k / 2, one uplink each
    halves = [tuple(range(k // 2)), tuple(range(k // 2, k))]
    a2a = tree_link_loads(k, halves, 'alltoall')['uplink 0']
    ring = tree_link_loads(k, halves, 'allreduce')['uplink 0']
    print(f'k = {k}: uplink load {a2a:.2f} S (all-to-all), {ring:.2f} S '
          f'(ring); busbw ratio {a2a_busbw_ratio(k, halves, 1, 1):.3f}')
```

At eight GPUs the all-to-all puts $2S$ on the uplink and the ring $1.75S$,
as derived. The last number of each line needs a moment of thought. At
$k = 4$ the ring loads the uplink more than the all-to-all does, $1.5S$
against $S$, and yet the all-to-all is the one whose bus bandwidth drops, to
0.75 of the ring's. The reason is that bus bandwidth compares a collective
with its own load on the link of a GPU. The ring puts $1.5S$ on that link
and $1.5S$ on the uplink, so the uplink is no worse off than any other link.
The all-to-all puts $0.75S$ on the link of a GPU and $S$ on the uplink,
which is now the busiest link by a third. At $k = 8$ the uplink carries 2.3
times the load of a GPU's link, and the all-to-all reports 0.44 of the
ring's bus bandwidth although no link is slower than on the crossbar. This
is what the normalization hides. A bus bandwidth below the rate of the
links can mean a slow link, or a fast link that carries more than its
share.

Does the box behave like this tree? Its uplinks are the host bridges, on
which we wrote 28 GB/s in each direction, and the link of a GPU moves a
staged copy at 22 GB/s. There is a second candidate, however. Every byte is
staged through host memory, so even the two GPUs behind one bridge talk by
way of the bridge above them. Host memory is then the hub of a star, and
every flow climbs through one bridge and descends through one. And there is
a third. If neither the bridges nor the hub hold anything up, the box is a
crossbar. That makes three graphs, and we would like a measurement to
choose among them.

NCCL cannot choose. At 256 MiB its all-to-all reaches 0.94 of the bus
bandwidth of its all-reduce. The tree predicts 0.96, as the next cell
prints. The crossbar predicts 1.00 by construction, and so does the star,
in which the ring puts twice the bytes of the all-to-all on every link,
the factor of two that $\phi$ assumes. All three agree with the measurement,
which is to say that the measurement tests none of them. NCCL runs at a
tenth of the rate of these links and loads them alike under both patterns.

The staged copies do run at the rate of the links, so we let them stand in
for the collectives. `hw_staged_patterns` issues each pattern as simultaneous
copies of the right sizes: the all-to-all as twelve flows of $S/4$ bytes,
the ring as four flows of $1.5S$. The next cell prints, for $S$ of 256 MiB,
the time that the tree and the star predict beside the time measured, and
then NCCL's ratio.

<a id="server-paths-bisection" name="server-paths-bisection"></a>

```python
%%tab pytorch
groups = mat['groups']  # the GPUs behind each host bridge
k = sum(len(grp) for grp in groups)
beta = np.nanmedian(mat['gbs']) * 1e9  # one staged copy, bytes/s
conc = mat['concurrent'].set_index('pattern').gbs
beta_u = conc['two pairs across the bridges'] * 1e9  # a bridge, one way
S = 2**28  # bytes per GPU
flows = d2l.hw_staged_patterns(S=S)  # each pattern as concurrent copies
for p, name in (('alltoall', 'all-to-all'), ('allreduce', 'ring')):
    tree = pattern_time(k, groups, p, beta, beta_u, S)
    star = pattern_time(k, groups, p, beta, beta_u, S, staged=True)
    print(f'{name:>10}: tree {tree * 1e3:.0f} ms, star {star * 1e3:.0f} '
          f'ms, measured {flows.seconds[p] * 1e3:.0f} ms '
          f'({flows.gbs[p]:.0f} GB/s in all)')
    assert flows.seconds[p] > star  # S4: a shared resource, not a bridge
ratio = (d2l.busbw_at(nccl, 'alltoall', 'all', S)
         / d2l.busbw_at(nccl, 'all_reduce', 'all', S))
print(f'NCCL all-to-all / all-reduce busbw at {S / 2**20:.0f} MiB: '
      f'{ratio:.2f} (tree {a2a_busbw_ratio(k, groups, beta, beta_u):.2f})')
```

Both patterns take longer than either graph allows: 24 ms for the
all-to-all, where the tree predicts 10 and the star 14, and 39 ms for the
ring, against 18 and 29. The star was the pessimistic graph, and the box is
slower still. This is where the assumption of the edge list fails. A bridge
that passes 28 GB/s in each direction, whatever its other direction is
doing, cannot explain these times.

Look at the totals in the last column instead. The twelve flows of the
all-to-all move 33 GB/s in all and the four flows of the ring 42, and the
concurrent pairs earlier moved 25, 28 and 35. Whatever the pattern, the box
moves a few tens of gigabytes per second of staged copies in total, which
is what a budget shared by all of them would look like.

One observation narrows the search for that budget. Every staged byte
climbs through one bridge and descends through one. Let us therefore count,
for each bridge, the bytes of both directions together. In a symmetric
pattern each bridge then passes the total rate: 33 GB/s under the
all-to-all, 42 under the ring, and 35 for the two pairs that each stayed
behind their own bridge. A single copy behind one bridge uses its bridge
twice at 19.5 GB/s, which makes 39. The card that sent to two partners
loaded its bridge with about 37, if its two copies shared the 25 GB/s
evenly. That is five patterns between 33 and 42. A host bridge with one
capacity of 35 to 40 GB/s for its two directions together would produce all
five to within a tenth, and the slowness of the pair behind one bridge with
them. We have seen this capacity before. In
[The Host Link](#subsec_lm_hw_host_link) two cards behind one bridge received 36
GB/s from host memory together, and in [The Offloaded Run](#subsec_lm_hw_offload_run)
the gradients and the weights of one card, which travel in opposite
directions, shared about as much.

It would not produce the sixth. The two copies across the bridges pass each
bridge in one direction only, and under this account they should reach 35
to 40 GB/s together. They reach 28. A second limit must therefore act on
them, at about 28 GB/s. Where does it sit? The copies of
[The Host Link](#subsec_lm_hw_host_link) give a hint. Two cards behind one bridge
sent 27 GB/s to host memory together, where two cards behind different
bridges sent 45. Those copies ended in host memory and never descended
through a second bridge, so the limit seems to act on what two cards send
upward through the bridge that they share, and not on the crossing from one
bridge to the other. An account that needs two limits for six numbers is not
one to be proud of. It is the simplest that we have, and we have not tested
it against the other candidates, host memory and the driver's staging code
(exercise [Where the budget sits](#ex_lm_hw_paths-budget)).

Whatever the budget turns out to be, the flows of a pattern behave as if
they all drew on it, wherever they start and end. A pattern then costs
roughly its total bytes divided by one shared rate, and the ring, which
moves $6S$ in all where the all-to-all moves $3S$, is the slower of the
two. On the box the all-to-all is limited by everything at once, since
there is no cut that some flows cross and others avoid. A machine like that
has no bisection to speak of, and it cannot test
[Eq. 22.5.3](#eq_lm_hw_bisection). The counting behind the equation is exact, as
the check for four and eight GPUs showed. A measurement of it needs fast
links below a slower uplink, and we come to such a machine at the end of
the section.

The derivation also says which kind of training needs which kind of
machine. Data parallelism runs one all-reduce of the gradients per step. A
ring can serve it, and a ring crosses any cut twice, so data parallelism
tolerates a tree, a pair of bridges, even a network card. Under *expert
parallelism* the experts of a mixture of experts live on different GPUs,
and the activations of every token travel to the GPU that holds its expert
and back: two all-to-alls in every such layer, one out and one back
([Table: The collective operations behind data-parallel and sharded training](19_chapter_computational-performance.md#tab_collectives)). Their traffic across the middle of the machine
grows with the number of GPUs, and only a switch with full bisection
bandwidth carries it at the rate of the links.

<!-- Figure slot: fig_lm_hw_bisection: a crossbar next to a two-level tree
of two groups, with the load of the uplink under a ring all-reduce and
under an all-to-all written on it (2(k-1)S/k against kS/4, at k = 8). -->

### Placement and Faster Servers <a id="subsec_lm_hw_paths_placement" name="subsec_lm_hw_paths_placement"></a>

Two things remain. We have a graph with rates on its edges, and we have not
yet used it for the purpose it was drawn for, which is to decide what to
run where. And we have yet to meet a machine with a fast link.

#### Parallel Axes inside a Server <a id="subsec_lm_hw_axes_in_node" name="subsec_lm_hw_axes_in_node"></a>

The ways of dividing a model among GPUs are its *parallel axes*, which
[Parallelism Beyond One Node](24_chapter_lm-06-parallelism.md#chap_lm_parallelism) develops, and the wiring of a server decides
which of them it can carry. Take the most demanding one first. Under tensor
parallelism every GPU holds a slice of each weight matrix
([The Sweep-Time Floor](#subsec_lm_hw_sweep_floor)), and the partial results of the slices
have to be added in every layer, by an all-reduce of the activations. For
4,096 tokens of Qwen3-8B, whose hidden vectors have 4,096 entries of two
bytes each in bf16, this is a message of 32 MiB per GPU. The next cell
computes the time of one such all-reduce from the fitted $\alpha$ and
$\beta$ of each placement on the box. Beside it stands the time of the
bytes alone at the per-direction rate of NVLink 3, a datasheet value that
we quote and have not measured, with no latency added.

<a id="server-paths-tp-cost" name="server-paths-tp-cost"></a>

```python
%%tab pytorch
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
S = 4096 * cfg_8b.hidden_size * 2  # 4,096 tokens of activations in bf16
nv = links.loc['NVLink 3 (A100 SXM)', 'gbs_per_dir'] * 1e9
print(f'one all-reduce of {S / 2**20:.0f} MiB per GPU:')
for (op, k, path), fit in ab.loc[['all_reduce']].iterrows():
    box = coll_time(op, S, k, fit.alpha_step, fit.beta)
    print(f'  g = {k}, {path}: {box * 1e3:.1f} ms on the box, '
          f'{coll_time(op, S, k, 0, nv) * 1e3:.2f} ms at NVLink 3 rates')
```

One all-reduce takes 9.6 ms on the better pair of the box, 14 ms on the
other, and 21 ms on four cards. At the rate of NVLink it would take 0.11 to
0.17 ms, about a hundredth. One all-reduce is not the whole cost. Qwen3-8B
has 36 layers, and in the usual scheme of tensor parallelism every layer
runs two such all-reduces in its forward pass, one after the attention
block and one after the MLP (Shoeybi et al., 2019). A single
forward pass therefore waits about two thirds of a second for the links of
the box at its best placement, and about 8 ms at the rate of NVLink.

Is two thirds of a second much? Compare it with the arithmetic of the same
pass. A forward pass costs about two FLOPs per parameter and token
([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)), which for the 8.2 billion parameters of this
model and 4,096 tokens is about 65 TFLOP. One card multiplies at no more
than about 160 TFLOP/s in bf16 ([Section 22.1](#sec_lm_accelerator_design)), so two
cards that shared the work would need at least 0.2 s each. The count is
rough, and it need not be fine. Two cards of the box under tensor
parallelism would spend at least as long waiting for their link as
computing, and up to three times as long. At the rate of NVLink the wait
would be a few percent of the computation.

The rule that follows is short. The axis whose collectives are the most
frequent and the largest goes on the fastest links. Tensor parallelism, with
two all-reduces in every layer, belongs inside a group of GPUs that NVLink
joins. Expert parallelism needs more than fast links, namely the bisection
of a switch. Data parallelism exchanges gradients once per step, and the
exchange can overlap with the backward pass, so it is the axis to send from
server to server. On the box no axis has a fast link. Even data
parallelism, the most tolerant of them, lost about a fifth of the
throughput of four cards to communication in
[Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise).

We can now answer the questions of the opening for a server that we have
never seen. Which of its GPUs exchange data quickly? Those that
`nvidia-smi topo -m` joins by `NV#`, provided that `nvidia-smi topo -p2p r`
grants peer access and that the transport in NCCL's log begins with `P2P`
where ours began with `SHM`. Read these three outputs before any benchmark,
and on a server with several NUMA nodes bind each process to the cores that
the matrix lists for its GPU. How much faster is quickly? By the datasheets
NVLink is an order of magnitude above the PCIe link of the same card, and
on the box the staged path of NCCL lay another order of magnitude below
PCIe. Does it matter for the job? For tensor and expert parallelism it
decides whether the job is worth running on that server at all. For data
parallelism it decides only how much is lost.

#### The Same Measurements on an NVLink Server <a id="subsec_lm_hw_paths_node" name="subsec_lm_hw_paths_node"></a>

Everything measured in this section was measured on a machine without a fast
link. The derivations concern machines that have one, and two of them are
planned: a server with eight A100 GPUs, and a pair of A100 PCIe cards joined
by an NVLink bridge. We have run neither yet. The cell below is ready for
their logs, and today it prints one status line for each, under the name
that the planned run has in our records.
<!-- campaign: lm-hw-node-p2p-v1 -->
<!-- campaign: lm-hw-t2pair-p2p-v1 -->

<a id="server-paths-node-twin" name="server-paths-node-twin"></a>

```python
%%tab pytorch
for log in ('node-p2p', 't2pair-p2p'):
    d2l.show_fits(d2l.fit_collectives(d2l.hw_campaign_log(log)))
```

Before the logs exist we write down what they should show, and which result
would contradict each expectation. First, wherever peer access over NVLink
is in use, the fitted $\beta$ of a large all-reduce lies between 240 and
300 GB/s, that is, at 80% or more of the 300 GB/s per direction of
NVLink 3. The band has no upper half. A value
above 300 would point to an error in the measurement, since the links
cannot carry it. A value near the 2 to 4 GB/s of the box would mean that
peer access was off, and the capability matrix and NCCL's transport line
would show that before any wire is suspected. Second, if the recorded
topology of the eight-GPU server shows an NVSwitch, the server is a
crossbar, and the bus bandwidth of its all-to-all is close to that of its
all-reduce: a ratio near 1.

The third run is the interesting one, because we cannot say which way it
will go. Setting `NCCL_P2P_DISABLE=1` on that server makes NCCL stage
through host memory, as it does on the box, and two outcomes are possible.
If the path between the groups of GPUs is the bottleneck, and no faster
than the link of a GPU, the count of this section applies. For two sockets
with four GPUs each, [Eq. 22.5.3](#eq_lm_hw_bisection) gives the all-to-all 0.44
of the bus bandwidth of the all-reduce. Should the recorded topology show
four NUMA nodes with two GPUs each, as the published sample does, the count
of exercise [Uplinks for an all-to-all](#ex_lm_hw_paths-uplinks) gives 0.58. A ratio near 1
would mean what it meant on the box: NCCL's own copy, or a budget that all
staged copies share, limits both patterns alike. The copy-engine setting
tells these last two apart, since it takes NCCL's kernels out of the path.

On the bridged pair, finally, the same all-reduce runs once over the bridge
and once with peer access disabled. If the host path of that machine
resembles ours, the two runs differ by about two orders of magnitude, as
the cell on tensor parallelism computed. Until the runs exist, no number of
the box stands in for one of an A100 server.

Whichever graph the eight-GPU server turns out to have, the graph ends at
the sheet metal. The training state of a large model does not fit eight
cards, and then some collective has to leave the server through a network
card, over a link far slower than NVLink. Which collective can afford
that, and how the network beyond the NIC is built, is the subject of
[Section 22.6](#sec_lm_networks).

### Summary <a id="summary-5" name="summary-5"></a>

A server is a graph of GPUs, switches, host bridges and CPU sockets, and
three outputs describe it before any benchmark runs: `nvidia-smi topo -m`
prints the graph as a matrix of relation codes, `nvidia-smi topo -p2p r`
says which pairs may address each other, and NCCL's log names the transport
that a collective uses. Every edge has a latency $\alpha$ and a bandwidth
$\beta$ per direction; PCIe rates follow from lanes and coding (31.5 GB/s
for 16 lanes of the fourth generation), whereas vendors quote NVLink with
both directions added, an order of magnitude above PCIe. On the box, whose
driver refuses peer access, a copy between two cards is staged through host
memory at 19.5 to 22 GB/s, and NCCL's collectives settle at 2 to 4 GB/s. A
setting that hands NCCL's copies to the copy engines multiplies a bare
all-reduce by about five, so the default path is limited by its SM-driven
copy and not by the link. Between two groups of GPUs a ring all-reduce puts
$2(k-1)S/k$ bytes on an uplink and an all-to-all $kS/4$, which is why
expert parallelism needs a switch with full bisection bandwidth, tensor
parallelism the fastest links, and data parallelism only a tree. The box
cannot test this count, because its staged copies behave as if they drew on
one budget of a few tens of GB/s whatever the pattern; what an NVLink
server will show is stated as predictions that two runs will settle.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_lm_hw_paths-fit" name="ex_lm_hw_paths-fit"></a>**The weighted fit.** We fit $t = \alpha + \gamma n$ with
   $\gamma = 1/\beta$ to measured points $(n_i, t_i)$ by minimizing
   $\sum_i w_i (t_i - \alpha - \gamma n_i)^2$.
    1. Derive $\alpha$ and $\gamma$ in closed form, in terms of the weighted
       means of $n$, $t$, $n^2$ and $nt$.
    1. Show that the weights $w_i = 1/t_i^2$ make the objective the sum of
       the squared relative errors. If the noise of a timing is
       proportional to the time itself, why are these the right weights?
    1. With a few lines of NumPy, generate exact times for $n_i = 2^i$
       bytes, $i = 3, \ldots, 28$, with $\alpha = 20$ µs and $\beta = 2$
       GB/s, multiply each by a random factor within 1% of one, and fit
       with unit weights and with $1/t_i^2$. Compare the errors of the two
       estimates of $\alpha$, and explain the difference from the closed
       form.

1. <a id="ex_lm_hw_paths-ring-order" name="ex_lm_hw_paths-ring-order"></a>**A ring in the wrong order.** Four GPUs form the groups $\\{0, 1\\}$ and
   $\\{2, 3\\}$ of a two-level tree, and a ring all-reduce visits them in the
   order 0, 2, 1, 3.
    1. How many edges of the ring join the groups, and how many bytes per
       direction does an uplink carry? Compare with the $1.5S$ of the ring
       in the order of the groups.
    1. Generalize to $k$ GPUs in a ring that alternates between the two
       groups. How fast must the uplink be, in units of $\beta$, for this
       ring to run as fast as the well-ordered one?
    1. `tree_link_loads` takes the ring's order from `groups`. Change it to
       accept an order of its own and confirm both results. What does a
       library have to know about a machine in order to choose the order
       itself?

1. <a id="ex_lm_hw_paths-uplinks" name="ex_lm_hw_paths-uplinks"></a>**Uplinks for an all-to-all.** Let $k$ GPUs be divided into $g$ groups of
   equal size, each below one uplink of rate $\beta_u$, and let all uplinks
   meet in an ideal switch.
    1. Show that an all-to-all of $S$ bytes per GPU puts
       $(k/g)(1 - 1/g)\\,S$ bytes per direction on an uplink. Check the
       cases $g = 2$ and $g = k$ against the text.
    1. How large must $\beta_u / \beta$ be for the all-to-all to run as on a
       crossbar? Evaluate it for $k = 8$, $g = 2$ and for $k = 64$, $g = 8$.
    1. Let $\beta_u = \beta$. Which fraction of the bus bandwidth of a ring
       in the order of the groups does the all-to-all report for $k = 8$
       and $g = 4$? Compare with the 0.44 of two groups.
    1. Which uplink rate does a ring in the order of the groups need? What
       does the difference say about where a machine built for data
       parallelism alone can save money?

1. <a id="ex_lm_hw_paths-mesh" name="ex_lm_hw_paths-mesh"></a>**A mesh in place of a switch.** By AMD's datasheet, each of the eight
   MI300X chips on a board has seven links of 64 GB/s per direction, one to
   each of the other chips.
    1. Compute the time of an all-to-all of $S$ bytes per chip over the
       direct links, and compare it with a crossbar that gives every chip
       one link of 448 GB/s.
    1. A ring all-reduce uses one outgoing link per chip. Compute its time
       and the bus bandwidth that a benchmark would report for it.
    1. Describe an all-reduce in two steps that uses all seven links of
       every chip at once, and compute its time and its bus bandwidth. Which
       of the two algorithms reports the 448 GB/s of the links table?

1. <a id="ex_lm_hw_paths-pinning" name="ex_lm_hw_paths-pinning"></a>[code] **Pinning.** Write a function that times `dst.copy_(src)` for 256
   MiB between two GPUs, synchronizing both devices before each reading of
   the clock.
    1. On a machine with several NUMA nodes, which pairs do you expect to
       slow down when `numactl --cpunodebind` and `--membind` bind the
       process to the node farthest from them? Read the answer off the CPU
       Affinity and NUMA Affinity columns of `nvidia-smi topo -m` before
       you measure.
    1. On a machine with one NUMA node, such as the box, the same binding
       should change no rate. Say why, and say what it would tell you if
       one changed all the same.

1. <a id="ex_lm_hw_paths-budget" name="ex_lm_hw_paths-budget"></a>[code] **Where the budget sits.** The text offers three places for the
   budget that the staged copies seem to share: a host bridge whose two
   directions share one capacity, host memory, and the driver's staging
   code.
    1. Two GPUs behind one host bridge copy to each other at the same time,
       0 to 1 and 1 to 0. Use the numbers of this section to predict the
       total rate if a bridge has one capacity for both directions
       together. Predict it again if the two directions are independent
       and each passes at least the 28 GB/s that we measured from one
       bridge to the other. If you have such a machine without peer access,
       measure.
    1. `hw_staged_patterns` issues all flows of a pattern from one Python
       process, with one thread and one stream per flow. Time the
       all-to-all pattern in that way and again with one process per source
       GPU, started together. Does the total rate change?
    1. What would each outcome of the two experiments tell you about the
       three candidates?

1. <a id="ex_lm_hw_paths-check-first" name="ex_lm_hw_paths-check-first"></a>**Before blaming the wire.** A colleague reports that an all-reduce
   between two data-center GPUs joined by an NVLink bridge runs at 3 GB/s of
   bus bandwidth.
    1. The three outputs that the text reads before any benchmark all look
       right: the matrix shows `NV#` for the pair, peer access is granted,
       and NCCL's transport begins with `P2P`. Name two properties of the
       benchmark itself that still produce 3 GB/s on a healthy link, and
       say how you would rule each out. (Compute $n_{1/2}$ for a latency
       of 20 µs and the rate of the bridge.)
    1. Peer access over PCIe can also be prevented outside the GPU driver,
       by the IOMMU or by the access control services (ACS) of a PCIe
       switch, which redirect traffic between two devices upstream, to the
       root of the PCIe tree. Find out how your system reports each, and
       explain why either makes a healthy link look like a slow one.
    1. Name two properties of a shared or rented host that change such a
       measurement although nothing is wrong with any link.

1. <a id="ex_lm_hw_paths-bridged-ring" name="ex_lm_hw_paths-bridged-ring"></a>**A ring for bridged pairs.** A server holds eight PCIe cards in four
   pairs. NVLink bridges give 300 GB/s per direction inside a pair, and
   every other path runs at about 20 GB/s.
    1. Show that a ring through all eight GPUs contains at least four slow
       edges, and that they set its time. What does the ring gain from the
       bridges?
    1. Design an all-reduce in three stages: within the pairs over the
       bridges, among one GPU of each pair over the slow paths, and back
       over the bridges. Count its steps and the bytes on a slow path, and
       compare both with the single ring.
    1. This part is open, and it needs such a server. Compare your design
       with what NCCL chooses there; its log prints the order of its rings
       and the shape of its trees.

## Scale-Up Domains and Scale-Out Networks <a id="sec_lm_networks" name="sec_lm_networks"></a>

Every measurement that we have taken in this chapter was taken inside one
machine: the box, as this chapter calls the four RTX 4090 cards in one PCIe
server on which this book is built ([Figure: Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in…](19_chapter_computational-performance.md#fig_pcie_topology)). The
previous section drew such a machine as a graph and closed with a rule of
thumb: the way of splitting a model that talks most should get the fastest
links. A large model outgrows any single server, however, and the links that
leave a server are of another kind than the links within it. How much slower
are they? And how much does each way of splitting a model talk?

Let us see how quickly a model outgrows a server. Take a dense model with 70
billion parameters and ask only where its training state would live.
Mixed-precision training holds 16 bytes per
parameter ([Section 22.3](#sec_lm_workload_hardware)): weights and gradients in
bf16, a master copy of the weights in fp32, and the two moments of Adam in
fp32. A common training server of the A100 generation has eight cards with
40 GB each. As part of a cluster such a server is called a *node*. The cell
below counts the nodes that the state needs, and compares what one card can
send to its neighbors inside the node with what it can send to the world
outside.

<a id="networks-imports" name="networks-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="networks-extras" name="networks-extras"></a>

```python
%%tab pytorch
import pandas as pd
```

<a id="networks-opening" name="networks-opening"></a>

```python
%%tab pytorch
systems = d2l.systems_table()
a100 = d2l.chip_specs().loc['A100 SXM 80 GB']  # bf16 312 TFLOP/s, as 40 GB
cfg_70b = d2l.HW_SHAPES['dense-70b']
n_params = d2l.ServingModel(cfg_70b, a100).n_params()[0]
state = d2l.TrainStepModel.state['mixed16'] * n_params  # bytes
node = systems.loc['8 x A100 SXM 40 GB']
node_bytes = node.chips * node.hbm_gb_per_chip * 1e9
print(f'training state of the 70B model: {state / 1e12:.2f} TB')
print(f'8 x A100 40 GB nodes to hold it: {math.ceil(state / node_bytes)} '
      f'({node_bytes / 1e9:.0f} GB each)')
print(f'NVLink / NIC per direction: {node.up_gbs_dir:.0f} / '
      f'{node.scaleout_gbs_per_chip:.0f} GB/s = '
      f'{node.up_gbs_dir / node.scaleout_gbs_per_chip:.0f}x')
```

The state alone comes to 1.13 TB. Three nodes cannot hold it, so the job
occupies four before it has stored a single activation. Inside a node the
cards exchange data over NVLink at 300 GB/s in each direction. The way out
of the node is one network card per GPU that carries 25 GB/s, a twelfth of
that. However we split the model, some of its traffic has to leave the node.

A cluster, then, has two networks. One moves hundreds of gigabytes per
second between the chips of a small group, the other tens of gigabytes per
second between the groups. The idea of this section is that the border
between the two decides the layout of a training job. Each way of splitting
a model over chips ([Three Ways to Split](19_chapter_computational-performance.md#subsec_mg-splitting)) exchanges a countable
number of bytes for every FLOP it computes, and that number says on which
side of the border the split can live. We describe each network by the few
numbers that matter, ask what a single machine can measure of one, and then
count what each way of splitting a model sends.

### Scale-Up Domains <a id="subsec_lm_hw_scaleup" name="subsec_lm_hw_scaleup"></a>

A *scale-up domain* is a set of chips in which every chip reaches every
other over dedicated links of hundreds of gigabytes per second, without
passing through a network card. The name records how such a system grows:
up, by making one machine larger. For years the machine was the node of the
opening, eight GPUs on one board joined by NVLink
switches ([Links between GPUs](19_chapter_computational-performance.md#subsec_hw-interconnects) quoted NVLink's rates). Recent
systems extend the domain from a board to a rack and beyond.

For the purposes of this section three numbers describe a domain: how many
chips it joins, how many bytes per second one chip can send to the others,
and how much memory the chips hold together. The first says how many chips
of a split can sit on fast links. The second is the link rate in every
formula below. The third says which models fit without leaving the domain.
Everything else on a vendor's page can be forgotten for now.

The second number needs care. Vendors add both directions of a
link ([Section 22.5](#sec_lm_server_paths)), as if the capacity of a road were its
northbound and its southbound traffic combined, while a chip that sends a
gradient to its neighbor uses one direction. All rates in this section are
therefore per direction, and where a source gives the sum we halve it.

`systems_table` loads a table with one row per system, transcribed in
November 2026 from the vendor's page that the row names. Every row is quoted
except the last, the box, which is measured. The first three columns are our
three numbers. The fourth, the rate of the network cards of one chip,
belongs to the next subsection, and the power of a node or rack to the last
section of this chapter.

<a id="networks-systems" name="networks-systems"></a>

```python
%%tab pytorch
d2l.show_table(systems[list(d2l.SYSTEMS_SHORT)], headers=d2l.SYSTEMS_SHORT)
```

Read the table for two trends and not row by row. The first is in the nodes
of eight chips. From the A100 node of the opening to the HGX H100 and the
HGX B200 the rate per direction went from 300 to 450 to 900 GB/s and the
memory of a domain from 0.32 to 0.64 to 1.44 TB, while the domain stayed at
eight chips. (A server can hold eight cards and still be a smaller domain:
the A100 cards with PCIe connectors in the second row are joined in pairs by
NVLink bridges, which makes domains of two.)

The second trend is the rack. The two NVL72 racks put 72 GPUs on one fabric
of NVLink switches, at the rate of the node or above it. AMD's Helios joins
72 accelerators by UALink, an open standard for such links, carried over
Ethernet switches, and the Trn3 UltraServer of AWS joins up to 144 chips
through a switch of its own. The domain grew ninefold and its links did not
get slower. The 1.13 TB of training state that needed four A100 nodes would
occupy less than a tenth of the 13.4 TB of a GB200 NVL72, and no byte of
that job would have to cross a network card.

A blank cell means that the source does not state the number, and we did not
guess one. The page of the Trn3 UltraServer gives no rate for its
interconnect. AMD states a single figure for a whole Helios rack, 260 TB/s,
which we divided by its 72 chips and halved like the NVLink figures. The row
of UALink 1.0 is the specification itself, which allows 1,024 accelerators
in a domain, and not a machine.

The TPU pod is built differently. No packet switch stands between its
chips. Every chip has six links to its neighbors in a three-dimensional
torus, which is assembled from cubes of $4 \times 4 \times 4$ chips. Optical
circuit switches, which connect whole fibers and route no packets, join the
cubes into a pod (Jouppi et al., 2023). The generation in the
table reaches 9,216 chips. A torus makes a very large domain out of short
links, but most pairs of chips are not neighbors, and a message between
distant chips passes through the chips in between.

What, then, is the rate of a chip in a torus? A group of chips that lies
along one axis reaches its neighbors over the two links of that axis, and
this is the 200 GB/s of the table. A group that spans two or three axes uses
their links at once. The number in the table is thus a convention, and a
cautious one. We shall meet its consequences.

The box closes the table with about 2.4 GB/s, which is the rate of a
software path and not of a wire. It is the bus bandwidth of NCCL's
all-reduce on all four cards, the rate per card at which the collective
moves its bytes, measured in [Section 22.5](#sec_lm_server_paths), where every byte
between two cards is staged through host memory. It lies two orders of
magnitude below the slowest NVLink of the table, and the calculator at the
end of this section treats it like any other row.

### Scale-Out Networks <a id="subsec_lm_hw_scaleout" name="subsec_lm_hw_scaleout"></a>

Past the edge of a domain a system grows *out*: more nodes of the same kind,
joined by network cards (NICs), cables and switches. This is the *scale-out
network*. Training nodes carry one NIC per GPU. On the A100 node each is a
port of 200 Gb/s, the 25 GB/s of the table. The H100 and B200 generation
doubled the port to 400 Gb/s, and the newest racks carry several times that
per chip. Compare the scale-out column of the table with the scale-up
column. In every row that states both, a chip sends between 6 and 18 times
faster into its domain than out of it.

A fast port is of little use if every message has to pass through the
operating system. The technique that avoids this is *remote direct memory
access* (RDMA), which [Peer-to-Peer, Copy Engines and NUMA](#subsec_lm_hw_p2p) met as a permission for a
network card to read the memory of a GPU. The card of the sender places the
bytes directly into the memory of the receiving process, and the kernel of
neither machine handles them. RDMA is defined by what it removes, and what
it removes can be measured on a single machine, as we shall see shortly.

Two kinds of network offer RDMA. InfiniBand was built for supercomputers. A
sender on an InfiniBand link transmits only when the receiver has announced
free buffer space, so the network never drops a packet for lack of room.
InfiniBand gives its generations letters: HDR is the port of 200 Gb/s on the
A100 node and NDR the one of 400 Gb/s, and both names appear in the outputs
below. RoCE, RDMA over Converged Ethernet, runs the same transport over
Ethernet, which does drop packets when a buffer overflows and has to be
configured so that it does not. For the practitioner the difference shows
up there: a first bandwidth test on RoCE that fails or crawls is more often
a matter of settings than of a broken cable.

What does one message between two nodes cost? Follow $S$ bytes from a GPU in
one node to a GPU in another. They pass through software and a NIC at each
end, through every switch on the path and along the cables, and the bytes
themselves need $S / \beta$ to pass a port of bandwidth $\beta$. The cable
is the term to forget: light in a fiber needs 5 ns per meter, so thirty
meters of cable cost 150 ns. The term $S / \beta$ is the one to remember for
large messages. A mebibyte at 25 GB/s takes 42 µs, and a gradient is many
thousands of mebibytes. Software, NICs and switches add up to a fixed cost
that decides small messages. This is the line $\alpha + S / \beta$
that [Section 22.5](#sec_lm_server_paths) fitted to the links of a server, with the
latency $\alpha$ taken apart into its sources.

#### Fat Trees <a id="subsec_lm_hw_fat_tree" name="subsec_lm_hw_fat_tree"></a>

How are thousands of NICs wired together? A switch has a fixed number of
ports, its *radix*, and one switch of radix $r$ joins $r$ endpoints. To join
more we need several switches, and we want two things from their
arrangement: a short path between any two endpoints, and enough parallel
paths that the upper part of the network is no narrower than the lower. Let
us build the smallest arrangement that has both.

Take two kinds of switch, all of radix $r$. *Leaf* switches hold the
endpoints, and *spine* switches join the leaves. A leaf divides its ports
into $r_\downarrow$ that face down to endpoints and $r_\uparrow$ that face
up, one to each spine. There are thus $r_\uparrow$ spines. Every spine
spends one port on each leaf, so there are $r$ leaves and $r\\, r_\downarrow$
endpoints. If a leaf has as many ports up as down,
$r_\uparrow = r_\downarrow = r/2$, then every byte that enters it from below
can leave it above, and the network joins $r^2/2$ endpoints with
$r + r/2 = 3r/2$ switches. For $r = 64$ these are 2,048 endpoints on 96
switches. Two endpoints on the same leaf are one switch apart. Two on
different leaves are three switches apart and have $r/2$ paths to choose
from, one through each spine.

This is a *fat tree* (Leiserson, 1985): a tree whose branches grow
thicker toward the root, as those of a real tree do, so that the top is no
bottleneck. Built from identical
switches (Al-Fares et al., 2008), it gets its thick branches
from many thin uplinks in parallel. A third tier of switches repeats the
step and reaches $r^3/4$ endpoints with $5r^2/4$ switches, which is 65,536
and 5,120 at radix 64.

Uplinks are the expensive part, since each one occupies a port of a spine
and a long cable. A designer who wants more endpoints per switch gives a
leaf more ports down than up. The ratio $o = r_\downarrow / r_\uparrow$ is
the *oversubscription* of the leaf. The saving has a cost that is easy to
state. When all $r_\downarrow$ endpoints of one leaf send to other leaves at
once, they share $r_\uparrow$ uplinks, and each endpoint gets
$\beta\\, r_\uparrow / r_\downarrow = \beta / o$ of its port's $\beta$.
Traffic between two endpoints of the same leaf never touches an uplink and
keeps the full rate. Oversubscription is therefore invisible to a job whose
nodes share a leaf, and it takes effect the moment a job spans two. It is
worth asking the scheduler where one's nodes are.

Oversubscription is the designed way of losing bandwidth between leaves.
There is an undesigned one as well, and one paragraph has to do here for a
topic that fills conferences. The traffic of a training job consists of few
flows, each of them large, and all of them start at the same moment, when a
step reaches its collective. A leaf that assigns each flow to one of its
uplinks by a hash balances well the thousands of small flows that Ethernet
networks were tuned for. With a handful of large ones, two may land on the
same uplink while the uplink beside it idles. The published accounts of
large training
clusters (Gangidi et al., 2024; Qian et al., 2024; Jiang et al., 2024; Grattafiori et al., 2024)
are in good part about this: how to route few large flows over many paths,
and what to do when queues build up all the same. For our purposes their
subject shows up as a $\beta$ between leaves that falls below the rate of
the port, and varies from run to run, whenever a job shares uplinks with its
neighbors.

Training clusters add one idea to the construction, and it comes from the
node having eight NICs. The eight are not plugged into the same leaf. Nodes
are wired in *groups* that share a set of eight leaves, and NIC $i$ of every
node in a group goes to leaf $i$ of the group. All NICs with the same index,
together with their switches, form a *rail*. GPU 3 of one node then reaches
GPU 3 of every other node of its group through a single switch, and a
collective that pairs GPUs of equal index inside a group never touches an
uplink. Neither oversubscription nor a collision of flows can reach it.
Rails change none of the counts above: the endpoints are NICs, and the
number of nodes is the number of endpoints divided by eight.

One can go a step further and leave out the connections between different
rails altogether. A message from GPU 3 of one node to GPU 5 of another then
first moves to GPU 5 of its own node over NVLink and travels on rail 5 from
there. Such a *rail-only* network lets the scale-up domain do part of its
switching and saves a large part of the
switches (Wang et al., 2023). Here the two networks are
designed as one.

<!-- Figure slot: fig_lm_hw_two_networks: a rack of scale-up domains whose NICs join, rail by rail, the leaf switches of a leaf-spine network -->

<!-- Figure slot: fig_lm_hw_fat_tree: a two-tier fat tree without and with oversubscription, and a rail-only variant without links between rails -->

`fat_tree` builds such a network as a graph, with endpoints and switches as
vertices and cables as edges, and counts what it has built. Its branch for
three tiers is used in an exercise.

<a id="networks-fat-tree-def" name="networks-fat-tree-def"></a>

```python
%%tab pytorch
def fat_tree(radix, tiers, oversub=1.0, rails=1):  #@save
    """A two-tier (leaf-spine) or three-tier fat tree of radix-port
    switches whose edge switches have `down` endpoint ports and
    up = down / oversub uplinks; rails > 1 wires NIC i of each host to
    rail i's edge switch of its group. Counts and the graph (networkx)."""
    import networkx as nx
    r, G = radix, nx.Graph()
    up = int(r // (1 + oversub))
    down = int(round(oversub * up))
    if tiers == 2:  # every leaf has one link to each spine
        edge = [f'leaf{i}' for i in range(r)]
        G.add_edges_from((l, f'spine{j}') for l in edge for j in range(up))
    else:  # r pods: r/2 edge and `up` aggregation switches, r/2 cores each
        edge = [f'edge{p}.{i}' for p in range(r) for i in range(r // 2)]
        G.add_edges_from((e, f'agg{e[4:].split(".")[0]}.{j}')
                         for e in edge for j in range(up))
        G.add_edges_from((f'agg{p}.{j}', f'core{j}.{c}') for p in range(r)
                         for j in range(up) for c in range(r // 2))
    attach = {}  # endpoint -> its edge switch
    for g in range(len(edge) // rails):
        for h in range(down):
            for nic in range(rails):
                attach[f'host{g}.{h}/{nic}'] = edge[g * rails + nic]
    G.add_edges_from(attach.items())
    return dict(endpoints=len(attach), hosts=len(attach) // rails,
                switches=G.number_of_nodes() - len(attach),
                links=G.number_of_edges(), down=down, up=up, graph=G,
                edge_switches=edge, attach=attach)
```

The next cell checks the two counts and the bandwidth across leaves. The
check of the bandwidth does not use the formula. `cross_leaf_flow` computes
the maximum flow from the endpoints of one leaf to all the others when every
cable carries $\beta$ in each direction. We take $r = 64$, ports of 400 Gb/s
and eight rails, and expect 2,048 endpoints with a full $\beta$ each, and
half of $\beta$ at $o = 2$.

<a id="networks-fat-tree" name="networks-fat-tree"></a>

```python
%%tab pytorch
r, beta = 64, 400e9 / 8  # switch radix; one 400 Gb/s port, bytes/s per dir
for o in (1.0, 2.0):
    ft = fat_tree(radix=r, tiers=2, oversub=o, rails=8)
    flow = d2l.cross_leaf_flow(ft, beta) / (ft['down'] * beta)
    print(f"o = {o:g}: {ft['endpoints']:,} endpoints on {ft['hosts']} hosts, "
          f"{ft['switches']} switches, {ft['links']:,} links")
    print(f"  cross-leaf max-flow: {flow:.3f} beta per endpoint "
          f"(1 / o = {1 / o:.3f}, u/d = {ft['up']}/{ft['down']})")
    assert math.isclose(flow, ft['up'] / ft['down'])  # N1, exact
    if o == 1:
        assert (ft['endpoints'], ft['switches']) == (r**2 // 2, 3 * r // 2)
```

Without oversubscription the cell counts 2,048 endpoints, which are 256
nodes with eight NICs each, on 96 switches, and the maximum flow gives every
endpoint its full $\beta$ across leaves. At $o = 2$ a leaf has 42 ports down
and 21 up; the output prints $r_\uparrow / r_\downarrow$ as `u/d`. The
network then joins 2,688 endpoints with 85 switches, a third more endpoints
on eleven switches fewer, and each endpoint gets half of $\beta$ when its
whole leaf sends across. Both agreements are exact, and they had to be: the
cell checks our counting, not nature. The topology of a network can be
verified on paper. The latency of a message cannot.

#### The Software Floor <a id="subsec_lm_hw_software_floor" name="subsec_lm_hw_software_floor"></a>

A measurement of a scale-out link needs two nodes, and the box is one. What
a single machine can measure is the software through which a message passes
before it reaches a wire. This is worth doing for two reasons. The cost of
that software is a floor under the latency $\alpha$ that no cable and no
switch can lower. And it shows what RDMA is for. Nothing in this subsection
is a measurement of a data-center network.

We time three things, each on top of the one before. The first is the
operating system's path with no library on top: two Python processes pass a
message back and forth over a TCP socket on the loopback interface, which is
the kernel's network path with no card behind it. The second is gloo, the
collective library that PyTorch uses for tensors on CPUs, running an
all-reduce among two and among four processes, its *ranks*, over the same
loopback path. The third is NCCL on two cards of the box. Left alone, NCCL
uses shared memory there ([Section 22.5](#sec_lm_server_paths)). The four
environment variables in the call further below switch off its peer-to-peer,
shared-memory and InfiniBand transports and bind its sockets to the loopback
interface.

Every sweep runs over message sizes and is fitted as
in [Section 22.5](#sec_lm_server_paths): the latency $\alpha$ from the messages of
up to 64 KiB, the bandwidth $\beta$ from those of 4 MiB and more. As
everywhere in this chapter, a cell shows a recorded run on the box and
repeats a few points on your machine as a live check, which tells you
whether your machine resembles ours ([Measurements of One Chip](#subsec_lm_hw_measure)). The
brackets are 95% intervals over the three processes of the recorded run. For
a round trip through the kernel without a wire, tens of microseconds would
be a fair guess. What the libraries add is the open question.

<a id="networks-gloo-floor" name="networks-gloo-floor"></a>

```python
%%tab pytorch
tcp = d2l.loopback_sweep(backend='tcp', ranks=(2,), max_bytes=2**24)
floor = d2l.loopback_sweep(backend='gloo', ranks=(2, 4), max_bytes=2**24)
```

The kernel's path, driven from Python, takes about 40 µs for a round trip,
20 µs for each direction. The gloo all-reduce takes 340 µs on two ranks and
1.1 ms on four. A ring all-reduce on $k$ ranks runs $2(k-1)$ steps one after
the other ([Ring Allreduce](19_chapter_computational-performance.md#subsec_mg-ring)), two steps on two ranks and six on
four, so gloo spends 170 to 190 µs per step. Its latency grows with the
number of steps, and each step costs eight to nine times what the kernel
needs to pass a message one way. The larger part of gloo's latency is gloo.

One warning for readers who repeat this on their own machine. Our harness
pins every gloo rank to a physical core of its own. Left to the placement of
the operating system, the same sweep on the box gave about twice these
latencies. Pin first, then measure.

<a id="networks-nccl-socket" name="networks-nccl-socket"></a>

```python
%%tab pytorch
sock = d2l.loopback_sweep(
    backend='nccl', ranks=(2,), max_bytes=2**28,
    env='NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 '
        'NCCL_SOCKET_IFNAME=lo')
```

NCCL needs about 120 µs for an all-reduce over sockets on two cards, 60 µs
per step. Its $\beta$ of 1.6 GB/s is that of NCCL's default socket settings,
which we did not tune, since the subject here is $\alpha$.

Let us put the transports side by side. `transport_ladder` adds the box's
shared-memory path from [Section 22.5](#sec_lm_server_paths) and two quoted rows:
the round trip of an RDMA write on an InfiniBand port of 400 Gb/s, and one
hop over NVLink. The latencies of the first column are not all of one kind,
and the column `alpha of` says what each one is: a whole all-reduce, a round
trip, or a single hop. The column `per msg` puts them on one scale, the time
of one message in one direction, which is an all-reduce's $\alpha$ divided
by its ring steps, or half a round trip.

<a id="networks-floor-compare" name="networks-floor-compare"></a>

```python
%%tab pytorch
quoted = d2l.quoted_latencies()
ladder = d2l.transport_ladder(tcp, floor, sock, d2l.box_alpha_beta(),
                              quoted=quoted)
rdma = quoted.set_index('transport').alpha_us['RDMA, one NDR port']
assert (ladder[ladder.source == 'measured'].alpha_us > rdma).all()  # N2
```

The column `per msg` has three entries that we have not met. One NVLink hop
is quoted at 1.5 µs and one RDMA message at 2.5 µs, and NCCL's shared-memory
path on the box needs 5.5 µs per step, about 30 µs for an all-reduce on four
cards. The other rows are the ones that we have just read. Every transport
that we measured is slower than the quoted RDMA figure, although none of
them had a wire to cross.

The kernel's path costs about eight times as much as an RDMA message. This
is the case for RDMA in two rows of a table: its gain is the software that
it removes. A collective library, for its part, adds a cost per step of its
own, which can exceed that of the transport several times over. The latency
of a bare RDMA write, which is what a network test reports, is therefore not
the latency of a collective. The measured bandwidths, between 1.4 and 5.2
GB/s, are rates of copying within one machine and say nothing about a wire.
The quoted rows show what a wire carries. As for the latencies, a hundred
microseconds are nothing to a gradient of gigabytes and a great deal to the
activations of a single token.

### Placement of the Parallel Axes <a id="subsec_lm_hw_layout" name="subsec_lm_hw_layout"></a>

We can now return to the question of the opening. A model is split over
chips along several *axes*, and a large job uses several at once. Data
parallelism copies the model to $k$ groups of chips, gives each a share of
the batch and sums the gradients once per step. Pipeline parallelism cuts
the stack of layers into $p$ stages on different chips. Tensor parallelism
splits every weight matrix over $t$ chips ([Three Ways to Split](19_chapter_computational-performance.md#subsec_mg-splitting)).
Expert parallelism, for a mixture of experts ([Section 11.7](17_chapter_transformers-02-scaling-laws.md#sec_moe)), places the
experts on $e$ chips and sends every token to the chips that hold its
experts. The numbers $t$, $e$, $p$ and $k$ are the *degrees* of the axes.

Every axis exchanges bytes, and every axis could in principle use either
network. To decide, we compute one number for each axis and link,
the *communication-to-compute ratio* $\rho$: the time that a chip spends
sending, divided by the time that it spends on arithmetic. At $\rho = 0.1$,
a step in which nothing overlaps takes 10% longer than its arithmetic.

#### Tensor Parallelism on a Link <a id="tensor-parallelism-on-a-link" name="tensor-parallelism-on-a-link"></a>

We start with tensor parallelism. It is the easiest axis to count, and one
of the two that talk inside every layer.

Under tensor parallelism of degree $t$, each of $t$ chips holds a slice of
every weight matrix of a layer and computes its part of the layer's output
for every token. The parts must be added before the next layer can use them.
This takes one all-reduce after the attention block and one after the MLP in
the forward pass, and two more in the backward
pass (Shoeybi et al., 2019). The count has five steps.

1. *The message.* For one token, the output of a layer has $d$ elements,
   where $d$ is the width of the model, of $b_\textrm{el}$ bytes each.
1. *The bytes sent.* In a ring all-reduce every chip sends $2(t-1)/t$ times
   the message ([Ring Allreduce](19_chapter_computational-performance.md#subsec_mg-ring)). Four all-reduces send
   $8\\,\frac{t-1}{t}\\, d\\, b_\textrm{el}$ bytes per chip, token and layer.
1. *The time to send them.* A link that carries $\beta$ bytes per second in
   one direction needs these bytes divided by $\beta$.
1. *The arithmetic.* Training costs 6 FLOPs per token for every parameter of
   a weight matrix ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)). A layer with
   $N_\textrm{layer}$ such parameters costs $6 N_\textrm{layer}$ FLOPs per
   token. Each chip does $1/t$ of them, at the rate $P_\textrm{eff}$ that it
   achieves in training.
1. *The ratio.* We divide the time of step 3 by the time of step 4:

$$
\rho_\textrm{tp} \\;=\\; \frac{8\\,\frac{t-1}{t}\\, d\\, b_\textrm{el} \\,/\\, \beta}{6 N_\textrm{layer} \\,/\\, (t\\, P_\textrm{eff})}
\\;=\\; \frac{4}{3}\\,(t-1)\\,\frac{d\\, b_\textrm{el}}{N_\textrm{layer}}\\, R_\textrm{link},
\qquad R_\textrm{link} = \frac{P_\textrm{eff}}{\beta}.
$$

<p align="right">(22.6.1)</p>

<a id="eq_lm_hw_rho_tp" name="eq_lm_hw_rho_tp"></a>

The number of tokens has cancelled: no batch size makes tensor parallelism
cheaper. Three factors are left. The first, $t - 1$, grows with the degree,
because every added chip shrinks each chip's share of the arithmetic while
the bytes that it sends stay nearly the same. The second compares the bytes
of an activation with the parameters of a layer. Since $N_\textrm{layer}$
grows as $d^2$, this factor falls as $1/d$: a wide model is easier to split
than a narrow one. The third, $R_\textrm{link}$, is the ridge point
$P / \beta$ of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model), there written $I^\ast$, with a link in
the place of the memory. It counts the FLOPs that the chip could have done
while the link moved one byte. [The Offload Condition](#subsec_lm_hw_offload) computed it
for the link between a GPU and host memory, where it decided which state
may leave the card. Here it decides which chips may share a matrix.

Before we put in numbers, a word on $P_\textrm{eff}$. It is the rate that
the chip achieves over a training step and not the peak of its datasheet,
because a chip that computes more slowly leaves its links more time.
([Calibration and Measurement](#subsec_lm_hw_calibrate) used the same letter for the best single
product of a measured card. The average over a step is lower.) For a
cluster that we have not run we do not know it. We assume 0.4 of the dense
bf16 peak throughout. Such a fraction is a model FLOPs utilization (MFU),
and 0.4 is about what the report on Llama 3 gives for its largest
runs (Grattafiori et al., 2024). At the peak itself every
ratio of this section would be 2.5 times higher.

Now the smallest case. One layer of Qwen3-8B has $d = 4{,}096$ and
$N_\textrm{layer} = 193$ million parameters, 42 million in its attention
projections and 151 million in its MLP, and its activations are in bf16, so
$b_\textrm{el} = 2$. An A100 at 0.4 of its 312 TFLOP/s delivers just under
125 TFLOP/s, and NVLink carries 300 GB/s per direction, so
$R_\textrm{link} = 416$ FLOP per byte. For $t = 8$,

$$
\rho_\textrm{tp} \\;=\\; \frac{4}{3} \cdot 7 \cdot \frac{4{,}096 \cdot 2}{1.93 \cdot 10^{8}} \cdot 416 \\;\approx\\; 0.16.
$$

Eight A100s that share every matrix over NVLink spend a sixth as much time
sending as computing. The same eight chips in eight different nodes would
talk through NICs that are 12 times slower, and the ratio would be 2: two
seconds of waiting for every second of arithmetic.

One term is missing from this count: the latency $\alpha$ that we took such
trouble to measure on the box. In training it may be dropped. The
message of an all-reduce is the activation of every token that the chips
have in hand, and a single sequence of 4,096 tokens of this model already
makes 32 MiB. A port of 25 GB/s needs more than a millisecond to pass them
and NVLink a twelfth of that, against quoted latencies of a few microseconds
per message. In decoding it is the other way round. A step sends the
activations of a few tokens, some kilobytes. The term $S / \beta$ vanishes,
and the software floor is all that is left. That no batch size makes tensor
parallelism cheaper is thus a statement about bytes: once the latency
counts, a small batch makes it more expensive.

#### The Other Three Axes <a id="the-other-three-axes" name="the-other-three-axes"></a>

The other three ratios follow in the same way, and a sentence or two each
will do here; an exercise asks for the details.

Expert parallelism of degree $e$ sends each token to its experts and
collects the results, forward and backward. These are four all-to-all
exchanges per layer, in which every chip sends a different piece to every
other ([Table: The collective operations behind data-parallel and sharded training](19_chapter_computational-performance.md#tab_collectives)). A token travels as $d\\, b_\textrm{el}$
bytes to each of its $K$ experts, and a fraction $1 - 1/e$ of the experts
sit on another chip. The arithmetic to set against these bytes is that of
the experts. An expert of inner width $d_\textrm{ff}$ has
$3\\, d\\, d_\textrm{ff}$ parameters, and at six FLOPs for each parameter of
each of the $K$ experts a token costs $18\\, K d\\, d_\textrm{ff}$ FLOPs. The
count gives every chip the full rate of its link during an all-to-all, which
is true of a switch and not of a tree or a torus
([Section 22.5](#sec_lm_server_paths)).

Pipeline parallelism sends a token's activation to the next stage in the
forward pass and a gradient of the same size to the previous stage in the
backward pass, $2 d\\, b_\textrm{el}$ bytes against the $6 N_\textrm{stage}$
FLOPs of the parameters of one stage. Data parallelism sends the gradient of
all $N$ parameters around a ring once per step, $2\\,\frac{k-1}{k}\\, N b_g$
bytes at $b_g$ bytes per element, against $6 N n_\textrm{tok}$ FLOPs for the
$n_\textrm{tok}$ tokens that one replica processes in a step. Dividing as
before,

$$
\begin{aligned}
\rho_\textrm{ep} &= \frac{2\\, b_\textrm{el}}{9\\, d_\textrm{ff}} \left(1 - \frac{1}{e}\right) R_\textrm{link}, \\
\rho_\textrm{pp} &= \frac{d\\, b_\textrm{el}}{3\\, N_\textrm{stage}}\\, R_\textrm{link}, \\
\rho_\textrm{dp} &= \frac{b_g}{3\\, n_\textrm{tok}}\\, \frac{k-1}{k}\\, R_\textrm{link}.
\end{aligned}
$$

<p align="right">(22.6.2)</p>

<a id="eq_lm_hw_rho_axes" name="eq_lm_hw_rho_axes"></a>

The formulas differ in what divides the bytes. Tensor and expert parallelism
exchange activations inside every layer, and the bytes of a token stand
against the arithmetic of one layer, or of one expert. Pipeline parallelism
exchanges the same activation once per stage, against all the layers of the
stage. Data parallelism speaks once per step, and its bytes stand against
every token of the step, so it is the only axis that a larger batch makes
cheaper. In the ratio of expert parallelism the width $d$ and the number $K$
of experts per token have cancelled. What remains is the inner width of an
expert: a narrow expert does little arithmetic for each byte that it
receives.

`layer_params` counts $N_\textrm{layer}$ from a configuration: the attention
projections and the MLP or, for a mixture of experts, the $K$ experts that a
token uses. `axis_ratio` holds the four formulas. In the code, `b` is
$b_\textrm{el}$ and `T` is $n_\textrm{tok}$.

<a id="networks-axis-ratio-def" name="networks-axis-ratio-def"></a>

```python
%%tab pytorch
def layer_params(cfg):  #@save
    """Matmul parameters of one transformer layer that a token uses: the
    attention projections plus the MLP (K experts of width d_ff for a
    mixture of experts)."""
    d, d_h = cfg.hidden_size, cfg.head_dim
    attn = 2 * d * d_h * (cfg.num_attention_heads + cfg.num_key_value_heads)
    K = getattr(cfg, 'num_experts_per_tok', 0) or 1
    d_ff = (cfg.moe_intermediate_size if K > 1 else cfg.intermediate_size)
    return attn + K * 3 * d * d_ff

def axis_ratio(axis, cfg, link_ridge, b, t, e, n_stage, b_g, T, k):  #@save
    """D1: communication over compute time of one parallel axis ('tp',
    'ep', 'pp', 'dp') on a link of ridge R = P_eff / beta (FLOP per byte),
    with no overlap and attention FLOPs ignored; NaN for 'ep' of a dense
    model."""
    d, R, N_layer = cfg.hidden_size, link_ridge, layer_params(cfg)
    d_ff = getattr(cfg, 'moe_intermediate_size', None) or math.nan
    N_stage = cfg.num_hidden_layers * N_layer / n_stage
    rho = {'tp': lambda: 4 / 3 * (t - 1) * d * b / N_layer * R,
           'ep': lambda: 2 * b * (1 - 1 / e) / (9 * d_ff) * R,
           'pp': lambda: d * b / (3 * N_stage) * R,
           'dp': lambda: b_g / (3 * T) * R * (k - 1) / k}
    return rho[axis]()
```

We evaluate the ratios for a job that one can picture. Qwen3-8B trains on a
global batch of 1,024 sequences of 4,096 tokens, split over $k = 8$
replicas, with $p = 4$ pipeline stages and tensor parallelism of degree 8
or 2. The expert row belongs to Qwen3-30B-A3B, whose experts have an inner
width of 768, at $e = 8$. Activations and gradients are in bf16. The three
columns are three links: NVLink inside an A100 node, a NIC of that node, and
the path between the cards of the box. All three columns use the same chip,
an A100 at 125 TFLOP/s, so that they differ in the link alone.

<a id="networks-axis-ratios" name="networks-axis-ratios"></a>

```python
%%tab pytorch
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
cfg_moe = d2l.hw_config('Qwen/Qwen3-30B-A3B')
s, tokens_per_step, k = 4096, 1024 * 4096, 8  # sequence, tokens, replicas
par = dict(b=2, b_g=2, t=8, e=8, n_stage=4, T=tokens_per_step // k, k=k)
mfu = 0.4  # achieved share of the peak (an assumption)
P_eff = mfu * a100.p16_tflops * 1e12  # FLOP/s
ridges = {link: P_eff / beta for link, beta in
          d2l.link_betas(systems, d2l.box_alpha_beta()).items()}
cases = {'tp8 (8B)': ('tp', cfg_8b, {}), 'tp2 (8B)': ('tp', cfg_8b, {'t': 2}),
         'pp4 (8B)': ('pp', cfg_8b, {}), 'dp8 (8B)': ('dp', cfg_8b, {}),
         'ep8 (30B-A3B)': ('ep', cfg_moe, {})}
rho = pd.DataFrame({link: {row: axis_ratio(axis, cfg, R, **(par | deg))
                           for row, (axis, cfg, deg) in cases.items()}
                    for link, R in ridges.items()})
d2l.show_ratios(rho)
attn = d2l.flops_per_token(cfg_8b, T=s, causal_half=True) / \
    d2l.flops_per_token(cfg_8b) - 1
print(f'every column: one A100 at MFU {mfu:g}, {P_eff / 1e12:.0f} TFLOP/s')
print(f'ignored, both lower the ratios: attention adds {attn:.0%} to the '
      f'FLOPs at s = {s:,};')
print('overlap f multiplies a ratio by 1 - f')
assert (rho.loc['pp4 (8B)'] < rho.loc['tp8 (8B)']).all()  # D1's ordering
```

The top left entry is the 0.16 that we computed by hand. The first column as
a whole shows two classes of axis. Tensor parallelism of degree 8 and expert
parallelism stand near 0.2 even on NVLink. Pipeline and data parallelism
stay below a thousandth. The axes do not differ by a little, and that is
what makes it possible to place them at all.

Each step to the right multiplies a row by the ratio of two bandwidths.
Across the NIC, tensor parallelism of degree 8 stands at 2.0 and expert
parallelism at 2.5, and even the smallest degree of tensor parallelism, two
chips, costs 0.28. There is no cheap way to run tensor parallelism across
this NIC. Pipeline and data parallelism remain below one percent. On the
link of the box nothing is cheap. Tensor parallelism at 21 is out of the
question, and even pipeline and data parallelism would cost 8% and 6% behind
a chip as fast as an A100.

The last lines of the output name what the formulas ignore. Attention's own
arithmetic adds 7% to the FLOPs at this sequence length, and communication
that overlaps with arithmetic counts only for the part that does not. Both
corrections lower the ratios, so with respect to them the table errs on the
high side.

The expert row needs a comment. An expert of width 768 does so little
arithmetic per token that expert parallelism of degree 8 is chattier than
tensor parallelism of the same degree. By the formula, experts twice as wide
would halve its ratio, and so would activations that travel in a format of
one byte.

#### The Layout Calculator <a id="the-layout-calculator" name="the-layout-calculator"></a>

[Section 22.5](#sec_lm_server_paths) reached a rule from how often each collective
runs: tensor parallelism inside a node, data parallelism across nodes.
Practitioners have long followed it (Narayanan et al., 2021),
and the table has now put numbers on it. What the rule does not say is which
degree, and on which system. A domain may hold 8 chips, or 72, or 9,216, and
the chips behind the links differ in speed several times over. A calculator
turns the ratios into verdicts for whole systems.

A *layout* gives each axis a degree. The axes nest: $t$ chips share the
matrices, $e$ such groups share the experts, and $p$ such groups form a
pipeline. The $k$ replicas of data parallelism are counted differently. Each
of the $e$ groups that share the experts works on its own part of the batch.
It is a replica of everything but the experts, and it is counted among the
$k$. A job therefore holds $t\\,p\\,k$ chips, and the `ep8 pp4 dp256` that we
shall meet below describes 1,024 of them, not 8,192.

An axis runs on the scale-up link if all the chips that it spans fit in one
domain, and on the scale-out network otherwise. It *fits* if its ratio,
after overlap, is at most a threshold $\epsilon$, for which we take 0.15.

Overlap is the fraction $f$ of an axis's communication that proceeds while
the chip computes, and the ratio that counts is $\rho\\,(1 - f)$. The
calculator assumes $f = 0$ for tensor parallelism, whose next matrix product
has to wait for the sum, 0.5 for expert parallelism, and 0.9 for pipeline
and data parallelism, whose messages can travel while other layers or other
batches are computed. These four values are assumptions in a dictionary, not
measurements, and they are the boldest assumptions of this section: two of
the verdicts below turn on them. A later chapter replaces them, and the
first-order ratios with them, by a cost model that is composed from measured
parts.

The calculator refines the data-parallel ratio in one place. The formula
cancelled $N$ on the understanding that the gradient which a chip sends is
as large as the parameters which its tokens use. That is not quite so. A
chip also holds the embeddings, and in a mixture of experts it holds every
expert while a token uses a few. The calculator therefore multiplies
$\rho_\textrm{dp}$ by the parameters that a chip holds, divided by the
parameters that a token uses. From the configurations this quotient is about
1.2 for Qwen3-8B and about 11 for Qwen3-30B-A3B, or about 1.9 when expert
parallelism of degree 8 spreads the experts over eight chips.

Besides the ratios, the calculator reports the memory that a layout needs
per chip: the 16 bytes of training state per parameter, divided among the
chips of the tensor, pipeline and expert axes. Activations are not counted.

<a id="networks-layout-def" name="networks-layout-def"></a>

```python
%%tab pytorch
AXIS_OVERLAP = {'tp': 0.0, 'ep': 0.5, 'pp': 0.9, 'dp': 0.9}  #@save

def layout_fit(cfg, system, layout, tokens_per_step, p_eff=None, eps=0.15,
               overlap=AXIS_OVERLAP, b=2, b_g=2, mfu=1.0):  #@save
    """Per axis of a layout (degrees t, e, p, k) on a systems-table row:
    the link it lands on (scale-up when the ranks it spans fit in one
    domain), that link's ridge, GB per chip and step, the ratio after
    overlap and whether it fits; attrs: the training state per chip.
    P_eff is p_eff, else mfu times the chip's dense bf16 peak."""
    P = p_eff or mfu * system.p16_tflops * 1e12
    t, e, p, k = (layout[a] for a in 'tepk')
    degree = {'tp': t, 'ep': e, 'pp': p, 'dp': k}
    span = {'tp': t, 'ep': t * e, 'pp': t * e * p, 'dp': t * p * k}
    par = dict(b=b, b_g=b_g, t=t, e=e, n_stage=p, T=tokens_per_step / k, k=k)
    mem = d2l.state_per_chip(cfg, system, layout)
    t_c = (6 * cfg.num_hidden_layers * layer_params(cfg) * tokens_per_step
           / (t * p * k * P))  # compute seconds per chip and step
    t_axis = {'ep': t_c * d2l.expert_flop_share(cfg)}  # ep: expert FLOPs
    held = mem['n_held'] * t * p / (cfg.num_hidden_layers * layer_params(cfg))
    rows = {}
    for axis in (a for a in degree if degree[a] > 1):
        up = span[axis] <= system.domain_chips
        beta = 1e9 * (system.up_gbs_dir if up
                      else system.scaleout_gbs_per_chip)
        rho = axis_ratio(axis, cfg, P / beta, **par) * (
            held if axis == 'dp' else 1)
        rows[axis] = dict(degree=degree[axis], ridge=P / beta,
                          link='scale-up' if up else 'scale-out',
                          gb_per_step=rho * t_axis.get(axis, t_c) * beta / 1e9,
                          ratio=rho * (1 - overlap[axis]))
    fit = pd.DataFrame.from_dict(rows, orient='index')
    fit['fit'] = fit.ratio <= eps
    fit.attrs.update(mem, eps=eps)
    return fit
```

`layout_for` proposes the layout that we then test. Inside a domain it takes
tensor parallelism for the dense model and expert parallelism for the
mixture of experts, each at the largest power of two, up to 8, whose ratio
fits. It adds four pipeline stages and gives the rest of a job of 1,024
chips to data parallelism. A system without a scale-out network, which here
is the box, runs the job on the chips it has.

<a id="networks-layout-for" name="networks-layout-for"></a>

```python
%%tab pytorch
def layout_for(cfg, system, degrees, job_chips, tokens_per_step, **kw):  #@save
    """The usual placement of a job of job_chips chips (all the system's
    chips when it has no scale-out network): the largest power-of-two t,
    then e, up to degrees and one domain, whose ratio fits (layout_fit
    with the keywords kw); p pipeline stages; data parallelism over the
    rest."""
    n = job_chips if system.has_scaleout else int(system.chips)
    D = int(min(system.domain_chips, n))

    def place(t, e):
        p = min(degrees['p'], n // (t * e))
        return dict(t=t, e=e, p=p, k=n // (t * p))

    def fits(axis, t, e):
        return layout_fit(cfg, system, place(t, e), tokens_per_step,
                          **kw).fit[axis]

    powers = lambda cap: [2**i for i in range(int(math.log2(cap)), 0, -1)]
    t = next((t for t in powers(min(degrees['t'], D)) if fits('tp', t, 1)), 1)
    e = next((e for e in powers(min(degrees['e'], D // t))
              if fits('ep', t, e)), 1)
    return place(t, e)
```

We ask for seven systems and the two models. The first line of the output
names the systems that the calculator leaves out, and why: neither Helios
nor the Trn3 UltraServer states a bf16 rate, and the second states no link
rates either. In the table, a cell lists the axes that land on the scale-up
link (`up`) or on the scale-out network (`out`) with their degrees, so `tp4`
is tensor parallelism over four chips, and an axis in parentheses exceeds
$\epsilon$. The columns headed `GB` give the training state per chip. Below
the table the cell draws a plot, to which we come once the table is read.

<a id="networks-layout-fit" name="networks-layout-fit"></a>

```python
%%tab pytorch
job_chips = 1024
degrees = {'8B': (cfg_8b, dict(t=8, e=1, p=4)),
           '30B-A3B': (cfg_moe, dict(t=1, e=8, p=4))}
chosen = d2l.stated_rates(systems.loc[[
    '8 x A100 SXM 40 GB', 'HGX B200', 'GB200 NVL72', 'Helios (72 x MI455X)',
    'Trn3 UltraServer', 'TPU v7 pod', 'this box (4 x RTX 4090)']])
fits = []
for _, system in chosen.iterrows():
    for cfg, deg in degrees.values():
        layout = layout_for(cfg, system, deg, job_chips, tokens_per_step,
                            mfu=mfu)
        fits.append(layout_fit(cfg, system, layout, tokens_per_step, mfu=mfu))
d2l.plot_layout_fit(fits)
d2l.show_layout_fit(fits)
```

Start with Qwen3-8B. On every system with switched scale-up links, tensor
parallelism lands inside the domain, at degree 4 on the A100 node and at
degree 2 on the two B200 systems, and data parallelism goes across the NICs,
over 64 or 128 replicas. Degree 8 on the A100 node is the 0.16 of our hand
count, which misses $\epsilon$ by a hair. Pipeline parallelism goes wherever
there is room. Two chips times four stages are eight chips, the whole of an
HGX B200 and a ninth of an NVL72, so on the B200 systems the pipeline stays
inside the domain. Four chips times four stages exceed the eight chips of
the A100 node, and its pipeline crosses the NICs, where it costs next to
nothing.

The degrees hold a surprise. The links of the B200 are three times as fast
as those of the A100, and yet the B200 is granted the smaller degree. The
reason is the ridge. The B200 is faster than the A100 by more than its links
are, so its link ridge is higher, about 1,000 FLOP per byte against 416, and
every ratio grows with the ridge. A faster chip makes its own links look
slower.

The NVL72 gets the same layout as the node of eight B200s. Its domain is
nine times as large, and no verdict for this model has changed, because the
degree of tensor parallelism is limited by the ridge of the link and not by
the size of the domain. What the larger domain provides is room for the
larger groups of a larger model, which an exercise explores.

The TPU pod holds the whole job in one domain, and nothing has to cross a
NIC. But the calculator grants it no tensor parallelism at all. One axis of
the torus carries 200 GB/s behind a fast chip, which makes a ridge more than
ten times that of the A100 node, and degree 2 comes to about a quarter where
0.15 was allowed.

This verdict says less about pods than about our conventions, and practice
shows it. PaLM was trained inside TPU pods with its weight matrices split
twelve ways (Chowdhery, 2022). Three things separate such a run from
our count. Qwen3-8B is a narrow model, and the factor $1/d$ penalizes it. A
group of chips that spans two axes of the torus has twice the links that our
table grants it. And the compiler for these machines cuts a collective and
the matrix product that depends on it into pieces, so that the traffic
travels while the product is under way (Wang et al., 2022), where
we assumed that none of it does. The ratio is a count and it stands. The
verdict rests on two conventions of ours, and on a torus both are too
cautious.

For the mixture of experts, expert parallelism takes the place of tensor
parallelism inside the domain: degree 8 on the A100 node, degree 2 on the
node of B200s, and none on the NVL72. The last two differ by very little.
The vendor rates the GPUs of the rack about a tenth above those of the node,
behind the same links, so the 0.14 of degree 2 on the node becomes 0.16 on
the rack, on the other side of $\epsilon$. This is the faster chip that
makes its links look slower once more, at the margin, and nobody should plan
a rack by it.

A rack of 72 GPUs on one fabric is built to spread experts widely. Whether
it can do so depends on the overlap, for which we assumed one half, and a
schedule can be built for more. The team behind DeepSeek-V3 spread its
experts over eight nodes, across the NICs (Liu et al., 2024). Its
report puts the ratio of communication to computation there at about one,
the same order as the 2.5 that our table of ratios shows across a NIC, and
describes a schedule that was designed to hide all of this traffic behind
arithmetic. So the count is of the right order, and the overlap is whatever
a schedule achieves. We assumed a half and did not measure it.

The less expected result is in the parentheses. Data parallelism, the quiet
axis of the dense model, exceeds $\epsilon$ for the mixture of experts on
both B200 systems and on the TPU pod. One cause is that the gradient of a
mixture of experts covers all of its parameters, while the arithmetic of a
token covers the few experts that it uses, which is the factor of up to 11
above. The other is that 256 replicas leave each of them four sequences per
step. The remedy can be read off $\rho_\textrm{dp}$: more tokens per replica
and step, from a larger batch or from fewer replicas. Data parallelism is
the quiet axis only as long as each replica has enough to compute between
two exchanges.

The box is the last row. The calculator makes a pipeline of its four cards,
since tensor parallelism is out of the question on its link. The line below
the table says why this does not help: the 131 GB of training state of
Qwen3-8B come to 33 GB per card on four cards of 24 GB. A layout has to pass
two tests, and the ratios are only one of them.

In the plot the same verdicts appear as geometry. Every axis of every layout
is a point. Its horizontal position is the ridge of the link that it lands
on, and its height is the ratio after overlap. The color names the axis and
the marker the system. A filled marker lies on the scale-up link, an open
one on the scale-out network. The points of tensor and expert parallelism
lie within a factor of three below the dashed line, as they must wherever
`layout_for` tried the next degree and it failed. The points of the
pipelines lie far below it, and those of data parallelism climb with the
ridge until, for the mixture of experts, they cross the line. For a fixed
layout a ratio is proportional to the ridge of its link, so a faster chip
behind the same link moves each of its points to the right and upward by the
same factor.

#### The Threshold <a id="the-threshold" name="the-threshold"></a>

How much do these verdicts owe to the threshold? An $\epsilon$ of 0.15 says
that we accept a step up to 15% longer than its arithmetic, and nothing
forces that number on us. The next cell reads the axes of the same layouts
against a stricter and a looser threshold and lists every verdict that
changes.

<a id="networks-epsilon" name="networks-epsilon"></a>

```python
%%tab pytorch
d2l.show_epsilon(fits, eps_values=(0.05, 0.3))
flips = [x for f in fits for x in f.ratio.dropna()
         if (x <= 0.05) != (x <= 0.3)]
assert flips  # N4: the boundary moves with epsilon
```

At $\epsilon = 0.05$ five verdicts change, and they are the five placements
of tensor and expert parallelism, whose ratios lie between 0.057 and 0.14.
At $\epsilon = 0.3$ one changes: data parallelism for the mixture of experts
on the TPU pod, at 0.21, now passes. No verdict on a pipeline moves, and
none on data parallelism for the dense model.

Look once more at the verdict that the looser threshold changed. Its 0.21 is
what an overlap of 0.9 leaves of a ratio of 2.1, and here the rule
$\rho\\,(1 - f)$ overreaches. A chip that sends for two seconds and computes
for one does not finish its step in less than two, whatever the schedule. A
fixed overlap is a fair model of small ratios only. A ratio above one can
shed at most the one second of arithmetic that there is to hide behind.

The cell also has a blind spot. It re-reads the axes that the layouts
contain, and a degree that `layout_for` refused is in no layout. Three
refusals lay close to the line: tensor parallelism of degree 8 on the A100
node at 0.16, expert parallelism of degree 2 on the NVL72 at 0.16, and
tensor parallelism of degree 2 on the TPU pod at about a quarter. A
calculator with $\epsilon = 0.3$ would have granted all three.

So the calculator speaks with two degrees of confidence. It is firm at the
two ends. A pipeline passes everywhere, by more than an order of magnitude.
Tensor parallelism of degree 8 across a NIC stands at 2.0, and we have just
seen that no schedule hides a ratio of two. Between the ends, the degree of
tensor or expert parallelism inside a domain is a decision at the margin. It
moves with $\epsilon$, with the assumed overlap, with the assumed MFU of 0.4
and, as the NVL72 showed, with a tenth in a datasheet. The ratios are
counts, and we stand by them. How far to push an axis whose count lies near
the line is a question for a measurement.

#### Training across Data Centers <a id="training-across-data-centers" name="training-across-data-centers"></a>

One link is slower still than a NIC: the line between two buildings, or two
cities. Data parallelism survived the NIC because it speaks once per step.
Training across data centers, sometimes called *scale-across*, survives a
long-distance line by speaking less often than that. In DiLoCo each site
trains on its own for $H$ steps. Then the sites exchange how far their
parameters have moved, a pseudo-gradient, which an outer optimizer averages
and applies (Douillard et al., 2023). Streaming DiLoCo
synchronizes the parameters a part at a time and lets the exchange overlap
with the inner steps that follow (Douillard et al., 2025).
Whether the exchange stays hidden is a matter of counting: the line must
carry the $N b_g$ bytes of one synchronization within the time of $H$ steps.
The cell evaluates this for the 8.2 billion parameters of Qwen3-8B in bf16,
a synchronization every 100 steps, and steps of two seconds, which is our
assumption for such a run.

<a id="networks-diloco" name="networks-diloco"></a>

```python
%%tab pytorch
def diloco_wan_bandwidth(n_params, bytes_per_param, h_steps, t_step_s):  #@save
    """Bytes/s a WAN must carry to hide one synchronization of the
    parameters every h_steps steps of t_step_s seconds."""
    return n_params * bytes_per_param / (h_steps * t_step_s)

t_step_s = 2.0  # seconds per optimizer step of an 8B run (an assumption)
n_8b = d2l.ServingModel(cfg_8b, a100).n_params()[0]
wan = diloco_wan_bandwidth(n_8b, bytes_per_param=2, h_steps=100,
                           t_step_s=t_step_s)
print(f'WAN rate that hides a bf16 sync every 100 steps: '
      f'{wan * 8 / 1e9:.2f} Gb/s ({wan / 1e6:.0f} MB/s)')
```

The line has to carry 0.66 Gb/s, about a three-hundredth of one NIC port of
the A100 node. An exchange at every step would need a hundred times as much,
66 Gb/s, day and night, over a line between two cities. With a hundred steps
between two exchanges, bandwidth is not what stands in the way of training
across sites. Whether a model that takes a hundred solitary steps between
two exchanges learns as well as one trained in step is a question about
optimization, and the two papers are the place to look for the answer.

### RDMA between Two Nodes <a id="subsec_lm_hw_two_nodes" name="subsec_lm_hw_two_nodes"></a>

Two numbers of this section are still quotations: the bandwidth of one rail
and the latency of an RDMA write. To measure them takes two nodes, and the
box is one. The experiment is designed and waits for two nodes of eight A100
cards each, with one RDMA NIC per GPU. On each of the eight rails in turn,
the standard tools `ib_write_bw` and `ib_write_lat` time RDMA writes of 2
bytes to 8 MiB from one node to the other, and `fit_perftest` then fits
$\alpha$ and $\beta$ for each rail. Today the cell prints one status line
(C-T4 is the code of that planned run).
<!-- campaign: lm-hw-cluster-nccl-v1 -->

<a id="networks-cluster-twin" name="networks-cluster-twin"></a>

```python
%%tab pytorch
d2l.show_fits(d2l.fit_perftest(d2l.hw_campaign_log('cluster-nccl')))
```

What do we expect of the run? Two things, and each of them can be refuted.
The bandwidth of a rail lies within 20% of the rate of its port, so at least
20 GB/s on a port of 200 Gb/s. A bandwidth well below that would send us
first to the configuration of the NICs and to the neighbors on the
switches, and we would repeat the run at another time of day before we
believed it. The latency of a small write, which `ib_write_lat` reports for
one direction, lies an order of magnitude below the 20 µs that one direction
of the kernel's path took on the box with no wire at all, near the quoted
2.5 µs. A latency of tens of microseconds would mean that the kernel is
still in the path. Until the log exists, the 25 GB/s and the 5 µs of a round
trip are quotations.

One question this test cannot answer, since it runs the rails one after
another: do eight rails at once deliver eight times what one rail does? The
same two nodes will answer it with an all-reduce on all rails and on one,
and that comparison belongs to the next section.
<!-- campaign: lm-hw-cluster-nccl-v1 -->

Even with both parameters measured, one assumption of this section would
remain. Every ratio took for granted that a collective moves its bytes
around a ring at the rate of the link, and that its latency does not matter.
The hardware promises neither. A library chooses an algorithm and a protocol
for every message, by the size of the message and by a table of what it
believes the links can do. Whether it chooses well is the subject
of [Section 22.7](#sec_lm_collectives).

### Summary <a id="summary-6" name="summary-6"></a>

A cluster has two networks: inside a scale-up domain a chip sends hundreds
of gigabytes per second to the other chips, and out of the domain it sends
through a network card, 6 to 18 times more slowly in the systems of our
table. A domain is described by its number of chips, its rate per chip and
direction, for which vendors' figures must be halved, and its memory. The
scale-out network is a fat tree of identical switches, which joins $r^2/2$
endpoints in two tiers and leaves each endpoint $\beta / o$ across leaves
under an oversubscription of $o$. Software sets a floor under its latency:
on one machine a message costs about 20 µs through the kernel and up to 190
µs through a collective library, against a quoted 2.5 µs for RDMA. Every
parallel axis has a communication-to-compute ratio that is proportional to
the ridge $P_\textrm{eff} / \beta$ of its link: tensor and expert
parallelism, near 0.2 on NVLink in our examples, belong inside a domain,
while pipeline and data parallelism, below a thousandth there, can cross the
NICs. The ratios are counts. The degree that fits inside a domain depends in
addition on an assumed threshold, overlap and utilization, and a faster chip
behind the same link is granted a smaller one.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_lm_hw_net-ratios" name="ex_lm_hw_net-ratios"></a>**The other three ratios.**
    1. Derive $\rho_\textrm{ep}$, $\rho_\textrm{pp}$ and $\rho_\textrm{dp}$
       of [Eq. 22.6.2](#eq_lm_hw_rho_axes) from the bytes and FLOPs that the text
       names. Where do $K$ and $d$ cancel in $\rho_\textrm{ep}$?
    1. Write $N_\textrm{layer} = c\\, d^2$, compute $c$ for Qwen3-8B, and
       express $\rho_\textrm{tp}$ through $c$ and $d$. A model with the same
       $c$ is twice as wide. Which degree of tensor parallelism gives it the
       ratio that Qwen3-8B has at degree 8?
    1. Sharded training ([Section 13.7](19_chapter_computational-performance.md#sec_sharding)) runs two all-gathers and
       one reduce-scatter over the parameters in every step, 1.5 times the
       bytes of data parallelism. Write its ratio. To which of the two
       classes of axis in the table does it belong, and does it stay there
       when a replica processes a single sequence of 4,096 tokens per step?

1. <a id="ex_lm_hw_net-directions" name="ex_lm_hw_net-directions"></a>**Both directions.** `d2l.systems_table()` keeps the rate as quoted
   (`scaleup_gbs_per_chip`), a flag that says whether it adds both
   directions (`scaleup_dir`), and the page it came from (`source_url`).
    1. For three rows of your choice, open the page and decide whether the
       stated rate adds both directions. Do you agree with the flag?
    1. Recompute $\rho_\textrm{tp}$ of Qwen3-8B at $t = 8$ on NVLink with
       600 GB/s in place of 300 GB/s. Which degree would `layout_for` then
       choose on the A100 node, and how much training state per chip would
       the table print?
    1. On the torus row the loader takes the two links of one axis. Which
       rate would you use for an all-reduce among four chips in a line along
       one axis, and which for an all-to-all among the 64 chips of a cube?
       Give your reasoning; there is more than one defensible answer.

1. <a id="ex_lm_hw_net-three-tiers" name="ex_lm_hw_net-three-tiers"></a>**Fat trees of three tiers.**
    1. Derive the $r^3/4$ endpoints and $5r^2/4$ switches of a three-tier
       fat tree without oversubscription, and check both with
       `fat_tree(radix=8, tiers=3)`.
    1. A cluster has 384 nodes with eight NICs each. Why can two tiers of
       switches of radix 64 not join them without oversubscription? What is
       the smallest oversubscription at which two tiers suffice, and what
       bandwidth does it leave an endpoint across leaves?
    1. In a two-tier network of radix 64 with eight rails and no
       oversubscription, how many nodes share a group? Which pairs of GPUs
       in a group are one switch apart, and which path does a rail-only
       network give the other pairs?

1. <a id="ex_lm_hw_net-two-leaves" name="ex_lm_hw_net-two-leaves"></a>**A job on two leaves.** A data-parallel job occupies every down port of
   two leaves with oversubscription $o$, and no other job uses their
   uplinks.
    1. The ring of its all-reduce visits all endpoints of one leaf and then
       all of the other. How many of its hops use an uplink? At which $o$
       does the job lose bandwidth?
    1. The ring alternates between the two leaves instead. What rate does
       each hop get, and at which $o$ has the job lost half of its
       bandwidth?
    1. The job runs an all-to-all in place of the ring. Which fraction of
       its traffic crosses the leaves, and at which $o$ has it lost half of
       its bandwidth?
    1. Which two questions would you ask a scheduler before you blame the
       network for a slow job?

1. <a id="ex_lm_hw_net-nvl72" name="ex_lm_hw_net-nvl72"></a>[code] **One rack for a large mixture of experts.** Load the
   configuration of Qwen3-235B-A22B with
   `d2l.hw_config('Qwen/Qwen3-235B-A22B')`; no weights are needed.
    1. Compute its training state at 16 bytes per parameter. Does it fit the
       memory of one GB200 NVL72?
    1. Call `layout_fit` on the row `systems.loc['GB200 NVL72']` with
       `mfu=0.4` for every layout of powers of two with $t\\, e\\, p \le 72$
       and $k = 1$, at a number of tokens per step that you choose. List the
       layouts in which every axis fits, with their memory per chip.
    1. Which of the two tests fails first as the degrees shrink, the ratio
       or the memory of a chip (`hbm_gb_per_chip`)? How do your answers
       change at $\epsilon = 0.3$?

1. <a id="ex_lm_hw_net-overlap" name="ex_lm_hw_net-overlap"></a>**Overlap and its limit.** A chip computes for one second per step, and
   one of its axes sends for $\rho$ seconds.
    1. How long is the step under the best possible schedule? Which overlap
       $f$ in $\rho\\,(1 - f)$ does this schedule correspond to, as a
       function of $\rho$?
    1. Which entries of the table of ratios can no schedule bring under
       $\epsilon = 0.15$?
    1. The report on DeepSeek-V3 gives a ratio of about one for its expert
       parallelism across nodes. What does the first part say about a
       schedule that hides all of it, and what happens to that schedule when
       the experts become half as wide?

1. <a id="ex_lm_hw_net-wan" name="ex_lm_hw_net-wan"></a>**A line between two sites.** Steps take two seconds, as in the text.
    1. Two sites are joined by a line of 1 Gb/s. How often can they
       synchronize Qwen3-8B in bf16 without waiting for the line, and how
       often the 70-billion-parameter model of the opening?
    1. Streaming DiLoCo sends its pseudo-gradients in 4 bits per parameter.
       What does this change in the previous part? Which term of our count
       changes when the exchange overlaps with the inner steps that follow?
    1. The two sites are 3,000 km of fiber apart. What does the cable add
       to one exchange, at the 5 ns per meter of this section? For which of
       the four axes would the cable no longer be the term to forget?

1. <a id="ex_lm_hw_net-floor" name="ex_lm_hw_net-floor"></a>[code] **The software floor of your machine.** Write a ping-pong between
   two processes over a TCP socket on the loopback interface, with
   `TCP_NODELAY` set, for message sizes from 64 bytes to 16 MiB.
    1. Fit $\alpha$ from the messages of up to 64 KiB and $\beta$ from those
       of 4 MiB and more, and compare both with the first row of the
       transport table.
    1. Repeat the measurement with both processes pinned to one logical CPU,
       to the two logical CPUs of one physical core, and to two physical
       cores. Which of the two parameters moves, and why?
    1. Send every message as two writes, a header of 4 bytes and then the
       payload, once with and once without `TCP_NODELAY`. Explain what you
       see for small messages.

1. <a id="ex_lm_hw_net-missing-rate" name="ex_lm_hw_net-missing-rate"></a>**A system with a missing rate.** Helios states a scale-up rate, 1,810
   GB/s per chip and direction in our table, and no bf16 rate.
    1. For Qwen3-8B with no overlap and $\epsilon = 0.15$, compute the
       largest $P_\textrm{eff}$ at which tensor parallelism of degree 8, 4
       and 2 fits on these links.
    1. The HGX B200 was granted degree 2 at a link ridge of about 1,000 FLOP
       per byte. At which $P_\textrm{eff}$ would Helios have this ridge?
    1. The row of UALink 1.0 has 1,024 chips per domain and no rates. Choose
       a rate per chip and direction and a chip, add the row to a copy of
       the table, and run the calculator on it. Which of your two choices
       decides the verdicts?

1. <a id="ex_lm_hw_net-rails" name="ex_lm_hw_net-rails"></a>**All rails against one rail.** A node has eight NICs of 25 GB/s. A
   bandwidth test between two such nodes reaches 23 GB/s on one rail.
    1. Name three resources that eight rails running at once share and that
       one rail has to itself, inside the node and outside it.
    1. For each of them, describe a measurement that would show whether it
       limits the eight rails.
    1. [needs two nodes with RDMA] Run `ib_write_bw --report_gbits` on one
       rail and on all rails at once, at 64 KiB and at 8 MiB, read the logs
       with `d2l.parse_perftest`, and attribute the difference.

## Collective Communication at Scale <a id="sec_lm_collectives" name="sec_lm_collectives"></a>

Whenever our four GPUs exchanged gradients, we called one function,
`all_reduce`, and imagined one algorithm behind it, the ring of
[Ring Allreduce](19_chapter_computational-performance.md#subsec_mg-ring). In [Section 22.5](#sec_lm_server_paths) we went a step
further and summarized the whole call by two fitted numbers, a latency and a
bandwidth: a fixed time for small messages and a rate for large ones. The
two numbers served us well. A good fit makes it easy to forget that
somebody decided what was being fitted.

That somebody is the library. NCCL, which carries out the all-reduces of
PyTorch on GPUs, knows several algorithms for the operation and several ways
of handing a block of bytes from one GPU to the next. It chooses among them
anew for every call, by the size of the message and the wiring of the
machine. A postal service treats a postcard and a shipping container
differently for the same reason: what is dispatched quickest is seldom what
moves the most per hour. We never saw the choice, because it was always made
for us. Which alternatives does the library have, and does it choose well?
On four GPUs not much depends on the answer. On a thousand, as we shall
compute, the choice decides whether a small all-reduce takes a fraction of a
millisecond or twenty milliseconds, and a training step may issue such a
call for every layer.

We need no cluster to see that the question is a real one. Two observations
come from *the box*, as this chapter calls the machine this book is built
on, four RTX 4090 cards in one PCIe server ([Figure: Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in…](19_chapter_computational-performance.md#fig_pcie_topology)).
The next cell prints them from a recorded run that we take apart later in
this section.

<a id="collectives-imports" name="collectives-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="collectives-extras" name="collectives-extras"></a>

```python
%%tab pytorch
import collections
import heapq
import itertools
import pandas as pd
from torch import distributed as dist
```

<a id="collectives-opening" name="collectives-opening"></a>

```python
%%tab pytorch
n = torch.cuda.device_count()  # sizes the live checks below
ab = d2l.box_alpha_beta()  # sec_lm_server_paths' all-reduce on all cards
d2l.coll_symptoms(d2l.hw_box_log('box-coll'), ab)
```

The first line concerns a message of 128 KiB. Left to itself, NCCL ran it
with a combination that we write Ring/LL, and needed 99 µs. Forced to use
another combination, Ring/Simple, it needed 82. (LL stands for low latency;
we meet both protocols below.) The second line gives two bus bandwidths for
Ring/Simple, in the convention of [Collectives on the Box](#subsec_lm_hw_box_collectives)
under which a ring all-reduce reads as the rate of one link. NCCL assumes 24
GB/s when it decides. The line that [Section 22.5](#sec_lm_server_paths) fitted to
large messages, for which NCCL runs Ring/Simple, has 2.4. So the library
chooses, its choice is not always the fastest, and it decides from a
description of our machine that is wrong by a factor of ten. Whether the
choice was really the slower one will need more care than one pair of
timings, as we shall see. The question stands in any case.

Our tool is a count. The time of a collective is a number of steps times
the latency of one step, plus the bytes that its busiest link has to carry
divided by the rate of that link. An *algorithm* fixes the steps and the
bytes. A *protocol*, the convention by which one GPU learns that the bytes
of another have arrived, fixes the latency of a step and takes a share of
the rate. The library keeps a table of both and picks the pair with the
smallest predicted time. We count steps and bytes for four algorithms, look
at the protocols and at what a collective occupies on a GPU, and then test
NCCL's choice on the box. [Section 22.6](#sec_lm_networks) computed its ratios of
communication to computation for a ring that runs at the rate of its links.
Here we find out what a library runs instead.

### Algorithms <a id="subsec_lm_hw_coll_algos" name="subsec_lm_hw_coll_algos"></a>

To compare algorithms we need a few letters. A *rank* is one participant of
a collective, for us one GPU together with the process that drives it. We
write $G$ for the number of ranks. It is the $k$ of
[Section 22.5](#sec_lm_server_paths), renamed because a cluster needs two more
counts: $n$ *nodes*, as its servers are called, with $g$ GPUs each, so that
$G = ng$. As before, every rank contributes a message of $S$ bytes, and a
link carries $\beta$ bytes per second in each direction. The latency
$\alpha$ needs a word of care. From here on it is the latency of a single
step from one rank to the next. The latency that a fit reports for a whole
call, as in [Section 22.5](#sec_lm_server_paths), contains one such $\alpha$ for
every step of the algorithm.

The method is the same for every algorithm. We count the steps that have to
follow one another, because each of them costs one $\alpha$. And we count
the bytes that the busiest rank sends, because they all pass through one
link of rate $\beta$. The rest of this subsection is this count, done four
times.

The ring we counted in [Ring Allreduce](19_chapter_computational-performance.md#subsec_mg-ring), and with a latency in
[Collectives on the Box](#subsec_lm_hw_box_collectives). It runs a reduce-scatter and an
all-gather of $G - 1$ steps each, and in every step each rank passes $S/G$
bytes to its neighbor. Hence

$$
T_\textrm{ring} = 2(G-1)\Bigl(\alpha + \frac{S}{G\beta}\Bigr)
= 2(G-1)\\,\alpha + \frac{2(G-1)}{G}\\,\frac{S}{\beta}.
$$

<p align="right">(22.7.1)</p>

<a id="eq_lm_hw_ring_time" name="eq_lm_hw_ring_time"></a>

The second term is as small as it can be when the GPUs do the adding
themselves (Patarasuk & Yuan, 2009): no rank sends more than $2S$ bytes,
however many ranks there are. The first term is the trouble. On four GPUs
the ring has six steps. On 1,024 GPUs it has 2,046, and at 10 µs per step
the first 20 ms pass whatever the size of the message.

A tree has fewer steps. Arrange the ranks as a binary tree. The leaves send
their data to their parents, every parent adds what it receives to its own
data and sends the result upward, and the root ends up with the sum, which
then travels down the same edges. If a leaf is $d$ hops from the root, the
round trip takes $2d$ steps, and $d$ is about $\log_2 G$: 20 steps for 1,024
ranks, where the ring had 2,046. The bytes are another matter. If every rank
waits for a whole message before it sends anything, each hop carries all $S$
bytes, one hop after the other, and the transfer takes $2d\\,S/\beta$. This
was the tree of [Collectives on the Box](#subsec_lm_hw_box_collectives). Two refinements
repair it (Sanders et al., 2009), and NCCL has used both since its
version 2.4.

The first is *pipelining*. The message is cut into small chunks, and a rank
forwards a chunk as soon as it has added it. All levels of the tree are then
at work at the same time, and the transfer is as long as the busiest rank
needs, whatever the depth. Which rank is the busiest? A rank with two
children. On the way up it receives $S$ bytes from each child and sends $S$
to its parent. On the way down it receives $S$ and sends $S$ to each child.
That makes $3S$ bytes in each direction of its link. A leaf sends $S$ and
receives $S$. About half of the ranks of a binary tree are leaves, and their
links stand idle two thirds of the time.

The second refinement puts the idle links to work. Build a second tree in
which the roles are exchanged, so that every leaf of the first tree is an
inner rank of the second, and send one half of the message through each. A
rank then moves $\tfrac{3}{2}S$ bytes as an inner rank of one tree and
$\tfrac{1}{2}S$ as a leaf of the other, $2S$ in each direction, and

$$
T_\textrm{tree} = 2d\\,\alpha + \frac{2S}{\beta}.
$$

<p align="right">(22.7.2)</p>

<a id="eq_lm_hw_tree_time" name="eq_lm_hw_tree_time"></a>

This is the *double binary tree*. Compare the two formulas. Per byte the
tree is slightly worse than the ring, by the factor $G/(G-1)$. In latency it
is better by the factor $(G-1)/d$, and that factor is large.

One detail of NCCL's trees matters for $d$. Inside a node NCCL does not
branch. The $g$ GPUs of a node form a chain, and only the ends of the chains
are joined into a binary tree across the nodes. A leaf is then
$d = (g - 1) + \lceil \log_2 n \rceil$ hops from the root.
`tree_allreduce_time` computes $d$ in this way, with one latency for the
hops inside a node and another for the hops between nodes.

<!-- Figure slot: fig_lm_hw_ring_tree: a ring of 8 ranks next to NCCL's two
binary trees on 8 ranks; each tree carries one half of the message, and
every rank is a leaf in one tree and an inner rank in the other. -->

<a id="collectives-closed-forms-def" name="collectives-closed-forms-def"></a>

```python
%%tab pytorch
def ring_allreduce_time(S, G, alpha, beta):  #@save
    """Seconds of a ring all-reduce of S bytes on G ranks: 2 (G - 1)
    steps, each sending S / G bytes over a link of beta bytes/s and paying
    alpha seconds of latency."""
    return 2 * (G - 1) * (alpha + S / (G * beta))

def tree_allreduce_time(S, n, g, a_in, a_out, beta, pipelined=True):  #@save
    """Seconds of a double-binary-tree all-reduce of S bytes across n
    nodes whose g GPUs form a chain: a leaf is g - 1 hops (latency a_in)
    plus ceil(log2 n) hops (a_out) from its root, paid up and down.
    Pipelined in small chunks, every rank sends 2 S bytes in all;
    unpipelined (one tree), every hop carries the whole message."""
    up = math.ceil(math.log2(n))
    latency = (g - 1) * a_in + up * a_out
    if pipelined:
        return 2 * latency + 2 * S / beta
    return 2 * (latency + (g - 1 + up) * S / beta)
```

#### Ring against Tree <a id="subsec_lm_hw_ring_tree" name="subsec_lm_hw_ring_tree"></a>

Which of the two is faster depends on the size of the message, and we can
say where they change places. Subtract [Eq. 22.7.2](#eq_lm_hw_tree_time) from
[Eq. 22.7.1](#eq_lm_hw_ring_time):

$$
T_\textrm{ring} - T_\textrm{tree}
= 2\alpha\\,(G - 1 - d) - \frac{2S}{G\beta}.
$$

The tree saves $2(G - 1 - d)$ steps, and the ring saves one part in $G$ of
the bytes. The difference vanishes at

$$
S^\ast = G\\,\alpha\beta\\,(G - 1 - d),
$$

<p align="right">(22.7.3)</p>

<a id="eq_lm_hw_ring_tree" name="eq_lm_hw_ring_tree"></a>

and the tree is the faster algorithm for every message smaller than $S^\ast$.
It is instructive to read the three factors one by one. The product
$\alpha\beta$ is the half-bandwidth size of
[Link Measurements](#subsec_lm_hw_measure_links), the size of a message that spends as
long on a link as the latency of a step. The factor $G - 1 - d$ counts the
steps saved. The factor $G$ appears because the ring saves only one part in
$G$ of the bytes, so that a message has to be $G$ times larger before this
saving makes up for the extra steps. Together the factors grow about as
$G^2$: a cluster of twice the size has its crossover at four times the
message.

Let us put in numbers for 16 ranks behind NICs of 200 Gb/s, that is,
$\beta = 25$ GB/s, with $\alpha = 10$ µs, so that $\alpha\beta$ is 250 kB.
If every rank sits in a node of its own, the tree is binary with $d = 4$,
and $S^\ast = 16 \times 250\ \textrm{kB} \times 11 = 44$ MB. On two nodes of
eight GPUs NCCL's tree has $d = 7 + 1 = 8$, and $S^\ast$ falls to
$16 \times 250\ \textrm{kB} \times 7 = 28$ MB. In both cases we give every
hop the same rate and the same latency, inside a node and between nodes.
For the rate this does little harm, since both algorithms have to wait for
their slowest hops, which are the NICs. For the latency it is an
idealization, to which the exercises return. The cell computes both sizes
and asserts that the two time functions agree there.

<a id="collectives-closed-forms" name="collectives-closed-forms"></a>

```python
%%tab pytorch
G, alpha, beta = 16, 10e-6, 25e9  # ranks, s, bytes/s (a 200 Gb/s NIC)
for n_nodes, g in ((16, 1), (2, 8)):  # one rank per node; two nodes of 8
    d = (g - 1) + math.ceil(math.log2(n_nodes))  # hops, leaf to root
    S_star = G * alpha * beta * (G - 1 - d)  # D1
    t = ring_allreduce_time(S_star, G, alpha, beta)
    assert math.isclose(
        t, tree_allreduce_time(S_star, n_nodes, g, alpha, alpha, beta))
    print(f'{n_nodes} x {g}: d = {d}, S* = {S_star / 1e6:.0f} MB (ring = '
          f'tree = {t * 1e3:.2f} ms there)')
```

On 16 ranks the two algorithms change places at a few tens of megabytes,
where either of them takes two to four milliseconds. Below that size the
tree is faster, above it the ring. Since $S^\ast$ grows with the square of the
number of ranks, the territory of the ring shrinks quickly as a cluster
grows (exercise [The crossover on larger clusters](#ex_lm_hw_coll-crossover)). For 1,024 ranks in nodes
of eight the same count gives $d = 14$ and an $S^\ast$ of about 260 GB, and
hardly any call of a training step sends a message of that size. It was for
such clusters that NCCL acquired its trees. The ring is an algorithm for few
ranks and large messages.

#### Hierarchical and In-Network Reduction <a id="subsec_lm_hw_coll_hier" name="subsec_lm_hw_coll_hier"></a>

Both formulas contain a single $\beta$. A cluster has two
([Section 22.6](#sec_lm_networks)): the links inside a node, NVLink where there is
one, and the NICs between the nodes, which are an order of magnitude slower.
What does a ring do with two kinds of link? A ring is a convoy. In every
step all ranks pass a segment to their neighbors at once, and the step is
over when the slowest of them has finished. In a ring through two nodes of
eight GPUs, fourteen of the sixteen edges stay inside a node and two cross
from one node to the other. The two set the pace for all sixteen, and the
fast links wait.

The *hierarchical all-reduce* avoids this by doing in three stages what the
ring does in one. First, the GPUs of each node run a reduce-scatter among
themselves, over the fast links. Afterwards GPU $i$ of a node holds the
node's sum for slice $i$ of the message, which is $S/g$ bytes. Second, the
GPUs with the number $i$ in all nodes all-reduce their slices with one
another. On a server built for training every GPU has a NIC of its own, and
NIC $i$ of every node is attached to the same switches, which together are
called rail $i$ ([Fat Trees](#subsec_lm_hw_fat_tree)). The $g$ all-reduces of
the second stage therefore run side by side, each on its own rail. Third, an
all-gather inside each node distributes the finished slices. If the middle
stage is a ring over the $n$ nodes, the three stages take

$$
T_\textrm{hier} =
2(g-1)\Bigl(\alpha_\textrm{in} + \frac{S}{g\\,\beta_\textrm{in}}\Bigr)
+ 2(n-1)\Bigl(\alpha_\textrm{out} + \frac{S}{g\\,n\\,\beta_\textrm{out}}\Bigr),
$$

<p align="right">(22.7.4)</p>

<a id="eq_lm_hw_hier_time" name="eq_lm_hw_hier_time"></a>

with one latency and one rate for the links inside a node and another pair
for the NICs. The slow network now carries a message of $S/g$ per NIC, where
the ring pushed segments of the whole message through a single one. Each
node adds up before it sends.

How much is gained? Take the case that flatters the idea most: no latency,
and links inside the node so fast that the first term vanishes. A ring that
leaves every node through one NIC takes $2(G-1)S/(G\beta_\textrm{out})$, and
the ratio of the two times is

$$
\frac{T_\textrm{ring}}{T_\textrm{hier}}
= \frac{2(G-1)/G}{2(n-1)/(g\\,n)} = \frac{G-1}{n-1}.
$$

For two nodes of eight this is 15, and as the number of nodes grows it falls
toward $g$. Two effects are multiplied in it. The $g$ NICs of a node work in
parallel, which accounts for a factor of $g$. And fewer bytes cross, because
a node sends its sum once, where the ring passes partial sums back and
forth. On two nodes the eight NICs together carry $S$ bytes in each
direction, against $\tfrac{15}{8}S$ through the one NIC of the ring. If a
node has a single NIC, its $g$ slices have to queue for it, and the first
effect is lost. `hier_allreduce_time` has an argument `rails` for this
case.

A fair objection: can a ring not use all eight NICs as well? It can. A
library may run $g$ copies of the ring side by side, each on one $g$-th of
the message and each in another order of the ranks, so that every copy
crosses between the nodes on a NIC of its own. NCCL does this, and we meet
the copies below under the name of channels. The first effect then belongs
to the ring as well. What the hierarchical all-reduce keeps is the second
effect, the $\tfrac{15}{8}$ of our two nodes, which tends to 1 as nodes are
added, and its smaller number of steps. The ratio $(G-1)/(n-1)$ is the gain
over a ring that is held to one NIC per node, and no more than that.

The last algorithm changes the rules. The bandwidth term of the ring is
optimal as long as only GPUs can add. A switch that adds does better. Every
GPU sends its $S$ bytes to the switch once, the switches add the streams as
they pass through and return the sum, and the whole operation takes

$$
T_\textrm{net} = \alpha + \frac{S}{\beta}.
$$

InfiniBand switches offer this under the name SHARP
(Graham et al., 2016), and recent generations of NVSwitch offer
it inside a server or a rack, where NCCL calls the algorithm NVLS. The bytes
on the link of a GPU fall from $2(G-1)S/G$ to $S$, almost by half. This has
an amusing consequence for benchmarks. Bus bandwidth multiplies $S/t$ by
$2(G-1)/G$, so that a ring reads as the rate of its links
([Collectives on the Box](#subsec_lm_hw_box_collectives)). Applied to a reduction in the
network, the same factor reports nearly twice the rate of the links. Nothing
is wrong with such a number except the belief that it measures a link.

<a id="collectives-hier-forms-def" name="collectives-hier-forms-def"></a>

```python
%%tab pytorch
def hier_allreduce_time(S, n, g, a_in, b_in, a_out, b_out, rails=1):  #@save
    """Seconds of a hierarchical all-reduce on n nodes of g GPUs:
    reduce-scatter in the node, a ring all-reduce of each GPU's shard of
    S / g across the nodes, all-gather in the node. The g shards leave a
    node on its `rails` NICs (rails = g: one per GPU), each at b_out
    min(rails, g) / g."""
    intra = 2 * (g - 1) * (a_in + S / (g * b_in))  # both intra stages
    b_shard = b_out * min(rails, g) / g
    return intra + ring_allreduce_time(S / g, n, a_out, b_shard)

def sharp_allreduce_time(S, alpha, beta):  #@save
    """Seconds of an in-network all-reduce (SHARP, NVLS): each GPU sends S
    once to the switches and receives the reduced S once."""
    return alpha + S / beta
```

The next cell evaluates the three formulas for one all-reduce of 1 GB on two
nodes of eight GPUs. The NIC and the latency are those of the previous
example. Inside a node we assume the 300 GB/s per direction of NVLink 3,
quoted from the links table of [Section 22.5](#sec_lm_server_paths). All of the
numbers below are computed, and none of them is measured.

<a id="collectives-hier-forms" name="collectives-hier-forms"></a>

```python
%%tab pytorch
n_nodes, g, S = 2, 8, 1e9  # two nodes of eight GPUs, one 1 GB all-reduce
b_in = d2l.links_table(show=False).loc['NVLink 3 (A100 SXM)',
                                       'gbs_per_dir'] * 1e9
flat = ring_allreduce_time(S, n_nodes * g, alpha, beta)  # through one NIC
hier = {rails: hier_allreduce_time(S, n_nodes, g, alpha, b_in, alpha, beta,
                                   rails) for rails in (g, 1)}
print(f'1 GB on {n_nodes} x {g}: flat ring through one NIC per node '
      f'{flat * 1e3:.0f} ms')
print(f'hierarchical: {hier[g] * 1e3:.0f} ms on {g} NICs per node '
      f'({flat / hier[g]:.1f}x), {hier[1] * 1e3:.0f} ms on one '
      f'({flat / hier[1]:.1f}x)')
limit = {n: ring_allreduce_time(S, n * g, 0, beta) / hier_allreduce_time(
    S, n, g, 0, math.inf, 0, beta, rails=g) for n in (2, 8, 64)}
print(f"alpha = 0, b_in = inf, on {', '.join(map(str, limit))} nodes: "
      + ', '.join(f'{x:.1f}x' for x in limit.values()) + f' (g = {g})')
t_net = sharp_allreduce_time(S, alpha, beta)
busbw = d2l.nccl_busbw_factor('all_reduce', n_nodes * g) * S / t_net
print(f'in-network: {t_net * 1e3:.0f} ms (flat ring {flat * 1e3:.0f} ms), '
      f'busbw {busbw / 1e9:.0f} GB/s on {beta / 1e9:.0f} GB/s links')
```

The ring through one NIC per node needs 75 ms. The hierarchical all-reduce
needs 11 ms when every GPU has its own NIC, which is 6.8 times less, and 46
ms when the node has a single one, 1.6 times less. The 6.8 falls short of
the ideal 15 because the stages inside the nodes are not instantaneous:
they take about half of the 11 ms. The cell also prints the ideal ratio
$(G-1)/(n-1)$ for 2, 8 and 64 nodes, on its way from 15 to $g = 8$. And the
ring in eight copies, one per NIC, of our objection? The cell does not print
it. By the same count it needs about 10 ms, no more than the hierarchical
all-reduce. On two nodes, what the hierarchical all-reduce saves on the NICs
it loses again in its stages inside the nodes.

The reduction in the network takes 40 ms, at a bus bandwidth of 47 GB/s on
links of 25. Look at the 40 ms once more. It is nearly four times the 11 ms
of the hierarchical all-reduce. Has the algorithm that needs special
switches lost to one that needs none? In this comparison it has, and the
reason is instructive. Our formula lets every GPU push its whole message
through its NIC. A switch that adds halves the bytes on a NIC. Adding
inside the node first divides them by $g$. Clusters therefore do both: the
GPUs of a node add first, and the switches add what the nodes send. NCCL's
algorithms for SHARP, which it calls CollNet, work in this way.

One collective remains, the all-to-all of expert parallelism
([Bisection and the All-to-All](#subsec_lm_hw_bisection)), and between nodes it meets the rails in
an awkward way. A fraction $g/G$ of what a GPU sends stays in its own node.
The rest leaves through its NIC. But GPU $i$ of one node and GPU $j$ of
another are attached to different rails, so a message between them has to
change rails somewhere. It can do so in the upper level of the network,
where the rails meet. Since version 2.12 NCCL prefers the route that
[Fat Trees](#subsec_lm_hw_fat_tree) described for rail-only networks, and calls
it PXN: the sender first hands the bytes over NVLink to GPU $j$ of its own
node, whose NIC is on the right rail, and the message then stays on one
rail. The detour through a neighbor is the shorter way. On either route a
NIC carries $(1 - g/G)\\,S$ bytes in each direction, which on a large cluster
is nearly the whole message, and `d2l.a2a_inter_node_time` turns this count
into a time. With the ring and the hierarchical forms above, it is what
[Parallelism Beyond One Node](24_chapter_lm-06-parallelism.md#chap_lm_parallelism) uses to compute the communication time of
each parallel axis.

#### Simulation of the Closed Forms <a id="subsec_lm_hw_coll_sim" name="subsec_lm_hw_coll_sim"></a>

The formulas rest on counting, and counting assumes things: that latency and
transfer simply add, that the busiest rank is never kept waiting, that the
chunks of two trees do not get in each other's way. Before we let the
formulas decide anything, we check them against a simulation that assumes
none of this and moves every message individually. The check concerns our
arithmetic. It says nothing about any hardware.

The simulation needs the trees themselves. NCCL derives its first tree from
the binary digits of the rank. On eight ranks, rank 0 is the root, rank 4 is
its only child, ranks 2 and 6 are the children of rank 4, and the odd ranks
are the leaves, three hops from the root. The second tree is the mirror
image, with rank $7 - r$ in the place of rank $r$, so that the even ranks
become the leaves. For an odd number of ranks the second tree is shifted by
one rank instead. `double_binary_tree` returns both trees as maps from a
rank to its parent.

<a id="collectives-trees-def" name="collectives-trees-def"></a>

```python
%%tab pytorch
def double_binary_tree(G):  #@save
    """NCCL's two trees over G ranks as {rank: parent} dicts (None at the
    root). In the first, the odd ranks are leaves; the second mirrors it
    (even G) or shifts it by one (odd G), so that every leaf of one tree
    is interior in the other."""
    def tree(rank_at):  # rank_at(position) -> rank
        parent = {}
        for p in range(G):
            bit = p & -p  # the lowest set bit: p's level in the tree
            up = None if p == 0 else (p ^ bit) | (bit << 1)
            if up is not None and up >= G:
                up = p ^ bit
            parent[rank_at(p)] = None if up is None else rank_at(up)
        return parent
    second = (lambda p: G - 1 - p) if G % 2 == 0 else (lambda p: (p + 1) % G)
    return tree(lambda p: p), tree(second)
```

The rules of the simulator are few. All ranks hang off one ideal switch.
Every rank has one port for sending and one for receiving, each of rate
$\beta$. A message occupies the port of its sender and the port of its
receiver for the same time, its bytes divided by $\beta$, and arrives
$\alpha$ later. A port serves one message at a time, the lowest chunk first.
The ring moves one segment of $S/G$ bytes per rank and step, as the formula
counts it. The tree cuts each half of the message into chunks and sends
every chunk from the leaves up one of the two trees and from the root down
again.

<a id="collectives-simulator-def" name="collectives-simulator-def"></a>

```python
%%tab pytorch
def sim_collective(topo, algo, S, chunks):  #@save
    """Seconds of an all-reduce of S bytes, simulated message by message.
    Every rank has a sending and a receiving port of topo['beta'] bytes/s;
    a port serves its waiting messages lowest chunk first, a message
    passes both ports at once and arrives topo['alpha'] s later. 'ring':
    2 (G - 1) steps of one S / G segment; 'tree': each half of S, cut into
    chunks, is reduced up one of the two trees and broadcast down it."""
    import heapq, itertools  # not in the d2l library preamble
    G, alpha, beta = topo['G'], topo['alpha'], topo['beta']
    Msg = collections.namedtuple('Msg', 'src dst nbytes chunk tag')
    tick, events, free, waiting = itertools.count(), [], {}, {}
    def at(t, *event):
        heapq.heappush(events, (t, next(tick), event))
    def serve(t, port):  # start the next waiting message if the port is idle
        if waiting.get(port) and free.get(port, 0.0) <= t:
            msg = heapq.heappop(waiting[port])[2]
            free[port] = t + msg.nbytes / beta
            at(free[port], 'port free', port, msg)
            if port[0] == 'out':  # cut-through: the receiver starts too
                offer(t, ('in', msg.dst), msg)
    def offer(t, port, msg):  # queue msg at port, ordered by its chunk
        heapq.heappush(waiting.setdefault(port, []),
                       (msg.chunk, next(tick), msg))
        serve(t, port)
    def send(t, *fields):  # fields: src, dst, nbytes, chunk, tag
        msg = Msg(*fields)
        offer(t, ('out', msg.src), msg)
    trees = double_binary_tree(G)
    kids = [{r: [c for c in tr if tr[c] == r] for r in tr} for tr in trees]
    def reduced(t, k, r, j):  # chunk j of tree k is summed at rank r
        for dst in kids[k][r] if trees[k][r] is None else [trees[k][r]]:
            send(t, r, dst, S / 2 / chunks, j,
                 (k, 'down' if trees[k][r] is None else 'up'))
    if algo == 'ring':
        for r in range(G):
            send(0.0, r, (r + 1) % G, S / G, 0, 0)  # tag: the step
    else:
        for j, k in itertools.product(range(chunks), range(2)):
            for r in trees[k]:
                if not kids[k][r]:  # a leaf starts chunk j up its tree
                    reduced(0.0, k, r, j)
    got, end = collections.Counter(), 0.0
    while events:
        t, _, (kind, port, msg) = heapq.heappop(events)
        if kind == 'port free':
            serve(t, port)
            if port[0] == 'in':
                end = max(end, t + alpha)
                at(t + alpha, 'arrived', None, msg)
            continue
        if algo == 'ring':  # tag: the step
            if msg.tag + 1 < 2 * (G - 1):
                send(t, msg.dst, (msg.dst + 1) % G, msg.nbytes, msg.chunk,
                     msg.tag + 1)
            continue
        k, way = msg.tag  # tree k, 'up' or 'down'
        if way == 'down':
            for c in kids[k][msg.dst]:
                send(t, msg.dst, c, msg.nbytes, msg.chunk, msg.tag)
        else:
            got[k, msg.dst, msg.chunk] += 1
            if got[k, msg.dst, msg.chunk] == len(kids[k][msg.dst]):
                reduced(t, k, msg.dst, msg.chunk)
    return end
```

A formula of two terms is most likely to fail where the terms are equal, so
we test there and far away on either side. We take 4 to 32 ranks, each in a
node of its own, so that the trees are binary and $d = \lceil \log_2 G
\rceil$. For the tree the two terms are equal at the *balance size*
$S_b = d\\,\alpha\beta$, which lies between 0.5 and 1.25 MB here. The cell
simulates ring and tree at $0.01\\,S_b$, at $S_b$ and at $100\\,S_b$, with
1,000 chunks per half, and tabulates by how many percent the simulated time
deviates from the formula.

<a id="collectives-simulator" name="collectives-simulator"></a>

```python
%%tab pytorch
factors = (0.01, 1, 100)  # S / S_b: far below, at and far above balance
closed_form = {
    'ring': lambda S, G: ring_allreduce_time(S, G, alpha, beta),
    'tree': lambda S, G: tree_allreduce_time(S, G, 1, alpha, alpha, beta)}
cols = [f'{f:g} S_b (%)' for f in factors]
rows = []
for G in (4, 8, 16, 32):
    d = math.ceil(math.log2(G))  # depth of NCCL's binary tree
    S_b, topo = d * alpha * beta, d2l.sim_topology(G, alpha, beta)
    for algo, model in closed_form.items():
        rows.append([G, algo] + [100 * (sim_collective(
            topo, algo, f * S_b, chunks=1000) / model(f * S_b, G) - 1)
            for f in factors])
err = pd.DataFrame(rows, columns=['G', 'algo'] + cols)
err[cols] = err[cols].round(1) + 0.0  # + 0.0: no '-0.0' in the table
d2l.show_table(err, digits=dict.fromkeys(cols, 1), width=79)
d2l.sim_summary(err)  # claim C1, read from the table
assert (err[err.algo == 'ring'][cols].abs() < 1e-6).all().all()  # exact
assert (err[[cols[0], cols[-1]]].abs() < 1).all().all()  # C1: far from S_b
assert (err[cols] < 1).all().all()  # C1: less than 1% above the closed form
```

The ring agrees with [Eq. 22.7.1](#eq_lm_hw_ring_time) to the last digit, as it
must: the simulator performs the very steps that the formula counts. The
tree agrees to within half a percent wherever one of its two terms
dominates. At the balance size it does not agree. There the simulated tree
is faster than [Eq. 22.7.2](#eq_lm_hw_tree_time), by a quarter on 4 ranks and by
8, 12 and 5 percent on 8, 16 and 32. It is never slower by more than 0.3%.

We can at least say between which limits the time has to lie. No
all-reduce on these trees is faster than the larger of the two terms: the
busiest port has $2S$ bytes to move, and some chunk has to climb $d$ hops
and come down again. The formula charges the sum of the two terms, as if
none of the latency could pass while the busiest port is still at work. The
larger term and the sum differ by a factor of two when the terms are equal
and by next to nothing when one of them dominates, and this is the pattern
of the table. Where between the two limits the simulated
time falls does not change in any regular way with the number of ranks, and
this part we have not worked out. For the use we make of the formula the
result is reassuring: it is accurate where one term dominates, and in
between it errs on the pessimistic side. The number of chunks matters as
well, and exercise [Chunks](#ex_lm_hw_coll-chunks) takes it up.

### Protocols <a id="subsec_lm_hw_protocols" name="subsec_lm_hw_protocols"></a>

An algorithm says which rank sends what to whom. It does not say how the
receiving rank learns that the bytes have come, and this is less trivial
than it sounds. Two GPUs communicate through a buffer that one of them
writes and the other reads, and nothing interrupts the reader when the
writer is done. The reader's threads have to keep looking. If they read too
early, they add stale bytes to the sum, and no error message will say so. A
protocol is the convention that tells the reader when the buffer is safe to
read. NCCL has three (Hu et al., 2025).

*Simple* sends the data and the signal separately. The sender writes a large
block and afterwards advances a counter, which the receiver watches. In
between it has to make sure that the block is visible before the counter is,
by a memory fence, an instruction that waits until all earlier writes have
completed. Nothing but data crosses the link, so Simple runs at the full
rate of the path. The fence and the size of the blocks make it the protocol
with the highest latency per step.

*LL*, for low latency, sends the data and the signal together. The buffer is
divided into lines of 8 bytes, of which 4 hold data and 4 hold a flag, and a
line is written by a single store. The receiver reads a line and sees from
the flag whether it is the line it has been waiting for. LL needs no fence
and no counter, and its latency is the lowest of the three. But half of
everything that crosses the link is flags, so LL reaches half of the rate at
best.

*LL128* does the same with lines of 128 bytes, 120 of data and 8 of flag.
This promises a low latency at fifteen sixteenths of the full rate, and one
may wonder why the other two protocols exist. The catch is the single store.
A line of 128 bytes has to arrive whole and in order, which NVLink
guarantees and PCIe does not. NCCL therefore enables LL128 only where the
GPUs are joined by NVLink. [Table: NCCL's three protocols: what crosses the link, how much of it is…](#tab_lm_hw_protocols) puts the three side
by side.

NCCL's three protocols: what crosses the link, how much of it is data, and where NCCL enables the protocol.

<a id="tab_lm_hw_protocols" name="tab_lm_hw_protocols"></a>

| protocol | unit on the link | data in a unit | latency of a step | enabled |
|---|---|---|---|---|
| Simple | a block, then a counter | all of it | highest | everywhere |
| LL | a line of 8 bytes | 4 bytes, one half | lowest | everywhere |
| LL128 | a line of 128 bytes | 120 bytes, 15/16 | low | where the links are NVLink |

Small messages should therefore travel by LL and large ones by Simple, with
LL128 between them where it is allowed. The latency of a step, moreover,
belongs to the protocol as much as to the link, so that an $\alpha$ is the
property of a pair of algorithm and protocol. We write such a pair as
Ring/LL or Tree/Simple. The single latency that
[Section 22.5](#sec_lm_server_paths) fitted to each collective described whichever
pairs the library happened to choose along the sweep.

A warning is in order. The environment variable `NCCL_PROTO` forces a
protocol on any machine, LL128 included, and NCCL's documentation states
that enabling LL128 where the hardware does not support it can corrupt data.
Further below we force it on the box all the same, because a measurement may
take risks that a training job may not. We mark its curves as disabled, and
we never count it as a choice. An all-reduce that is fast and sometimes
wrong is of no use to anybody.

<!-- Figure slot: fig_lm_hw_protocols: the bytes on the link under Simple (a
block of data, a fence, a counter), LL (8-byte lines of 4 data and 4 flag
bytes) and LL128 (128-byte lines of 120 data and 8 flag bytes). -->

### Channels and SMs <a id="subsec_lm_hw_channels" name="subsec_lm_hw_channels"></a>

So far a collective was traffic on links. On the GPU it is a program. When
PyTorch calls `all_reduce`, NCCL launches a kernel on every GPU, and the
kernel runs on the SMs, the streaming multiprocessors that also run every
matrix product ([The GPU](19_chapter_computational-performance.md#subsec_hw-gpu)). Its threads load numbers from the
tensor and from the buffer of the incoming link, add them, and store the
result into the buffer of the outgoing link. We have met this kernel
already. On the box, its copies through a shared buffer in host memory, and
not the PCIe links, hold NCCL to a few GB/s
([Collectives on the Box](#subsec_lm_hw_box_collectives)).

One ring or one pair of trees does not keep a fast link busy, and it cannot
make use of several NICs. NCCL therefore runs several copies of an algorithm
side by side. Each copy is a *channel*. A channel has its own order of the
ring or its own trees, its own slice of the message, its own buffers, and
its own block of threads on the GPU. These are the copies of the ring that
we held against the hierarchical all-reduce. More channels move more bytes
per second. They also take SMs and memory bandwidth away from whatever else
the GPU is doing, which during training is the backward pass. We saw the
effect in [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise), where the computation slowed down
while an all-reduce ran beside it, and it is the reason why
[Parallelism Beyond One Node](24_chapter_lm-06-parallelism.md#chap_lm_parallelism) cannot treat communication that overlaps with
computation as free. NCCL is accordingly sparing with channels: a small
message gets few of them, and only a large one gets them all.

How many channels are there, in which order do they visit the ranks, and
over which transport? NCCL says so itself when the environment variable
`NCCL_DEBUG=INFO` is set. Its log is long. `nccl_info` runs a short sweep of
all-reduces with the variable set and condenses the log to a few lines. The
cell runs on your machine and describes your machine. The output below is
that of the box.

<a id="collectives-debug-header" name="collectives-debug-header"></a>

```python
%%tab pytorch
info = d2l.nccl_info(gpus=tuple(range(min(n, 4))))  # NCCL_DEBUG=INFO, digested
```

Take the lines in turn. The transport between the ranks is `SHM`, a shared
buffer in host memory, as [Section 22.5](#sec_lm_server_paths) found. There are
four channels, and each runs its ring in the order 0, 1, 2, 3. The tree of
the first channel is the chain 3, 2, 1, 0: inside one node, as we said,
NCCL's tree does not branch. This limits what the box can show. With
$d = G - 1 = 3$ the tree has as many steps as the ring,
[Eq. 22.7.3](#eq_lm_hw_ring_tree) gives $S^\ast = 0$, and the crossover of ring and
tree cannot appear on a single node.

Then comes NCCL's own model of the machine, a latency and a bandwidth for
every pair that it is prepared to use. The output calls it the tuner's
model, a name that we explain in a moment. `nccl_info` converts the
bandwidths to bus bandwidths, so that they compare with our fits. Read the
model against what we know. The LL128 pairs are disabled, as they should be
on a machine without NVLink. Ring/LL is credited with half the bandwidth of
Ring/Simple, 12 against 24 GB/s, and with less than a third of its latency,
which is the account of the two protocols that we have just given. And the
tree pairs are credited with far less bandwidth than the ring pairs, 4.3
against 12 GB/s under LL and 16.5 against 24 under Simple, at latencies of
the same order. If one works through the table, no message size remains at
which a tree comes out first. Accordingly NCCL ran rings throughout the
sweep: Ring/LL up to 128 KiB and Ring/Simple from 512 KiB. The sizes of this
sweep are a factor of four apart, so the change lies somewhere between the
two.

### The Tuner <a id="subsec_lm_hw_tuner" name="subsec_lm_hw_tuner"></a>

We can now say how NCCL chooses. When a process group is created, NCCL
explores the machine: the PCIe tree, the NVLinks and the NICs of
[Section 22.5](#sec_lm_server_paths). It searches for the rings and trees with the
best links, and from what it finds it fills in the table that we have just
read, for the all-reduce and for every other collective. Then, at every
call, it computes

$$
t = \textrm{latency} + \frac{\textrm{size}}{\textrm{bandwidth}}
$$

for each enabled pair and takes the pair with the smallest $t$. This part of
NCCL is called the *tuner*. Its formula is the line of
[Link Measurements](#subsec_lm_hw_measure_links) once more, used this time to decide and
not to describe.

Let us redo one of its decisions by hand. The formula wants bandwidths in
bytes of message per second, which are the bus bandwidths of the log divided
by $2(G-1)/G = 1.5$: 8 GB/s for Ring/LL and 16 GB/s for Ring/Simple. The two
predicted times are equal at

$$
S = \frac{(43 - 13)\ \mu\textrm{s}}
{1/(8\ \textrm{GB/s}) - 1/(16\ \textrm{GB/s})} = 480\ \textrm{kB},
$$

or about 470 KiB, between the 128 and the 512 KiB at which we saw the choice
change.

Where do the entries of the table come from? NCCL times nothing when it
starts. It computes every entry from constants that describe classes of
links and the three protocols. The table is a model of the machine, and our
opening cell showed how far a model can be from a machine: 24 GB/s assumed,
2.4 delivered. Does the choice suffer?

#### Forced Pairs <a id="subsec_lm_hw_forced_pairs" name="subsec_lm_hw_forced_pairs"></a>

There is a direct way to find out. The environment variables `NCCL_ALGO` and
`NCCL_PROTO` take the decision away from the tuner and force one pair for
all sizes. We run the all-reduce on the four cards of the box from 8 bytes
to 256 MiB in factors of two, once as NCCL chooses and once for each of the
six pairs of Ring or Tree with LL, LL128 or Simple. If the tuner is right,
the default is nowhere slower than the best forced pair.

Forcing can go wrong in ways that a timing does not show. NCCL may refuse a
pair, hang, return wrong sums, or silently run another pair than the one
requested. Every pair is therefore first run once with the log switched on
and with a check of its results, and a pair that fails is dropped and named
in the output. On the box all six pass. For the two LL128 pairs this proves
little, given the warning above, and the plot draws them dashed and labels
them "off".

As everywhere in this chapter, the cell shows a recorded run, the median of
three separate processes, and repeats a few points on your machine as a live
check ([Measurements of One Chip](#subsec_lm_hw_measure)). The plot shows the time of every
forced pair divided by the time of the default. The default is thus the bold
line at 1, and a curve below 1 is a pair that was faster. The dotted
vertical line marks the size at which forced Ring/Simple overtakes forced
Ring/LL.

<a id="collectives-forced-pairs" name="collectives-forced-pairs"></a>

```python
%%tab pytorch
pairs = d2l.nccl_algo_proto_sweeps('box')  # every NCCL_ALGO x NCCL_PROTO
d2l.plot_algo_crossover(pairs)
units = d2l.protocol_order(pairs)  # Ring/LL at 8 B, Ring/Simple at 256 MiB
assert (units > -3).all()  # C2: neither size clearly the other way round
```

The plot has three regions. On the left, below a few kilobytes, no forced
pair comes near the default. All of them take 1.3 to 1.6 times as long,
including Ring/LL, the very pair that the default uses there. This should
not happen: a Ring/LL that was forced and a Ring/LL that was chosen ought to
be the same program. Either forcing changes more than the pair, or small
messages on this machine take one of two times from one process to the next
and the default drew the shorter one. We have not traced which, and until it
is traced, a curve away from 1 is no verdict on the tuner. On the right,
from a few tens of megabytes, all pairs lie within a tenth of the default:
for large messages on this machine neither the algorithm nor the protocol
matters. The differences are in the middle, between a few kilobytes and a
few megabytes. There the curves step up and down, and one pair, Tree/Simple,
needs more than three times as long as the default near 1 MiB.

The live check, the first line of the output, does not reassure. One of its
nine points differs from the recorded run by 42%. This is a difference
between two runs of the same configuration, and it is as large as the gap
on the left of the plot. Timings of this kind move from one session to the
next. Every comparison below is therefore made within the recorded session
and in units of that session's own noise.

The other two lines test what the protocols led us to expect, LL ahead for
the smallest message and Simple for the largest. A gap between two pairs is
measured in *noise units*. One unit is the larger of the two pairs' median
absolute deviations over the three processes, and at least 2% of the faster
time. A gap of fewer than three units we call noise. (For the verdict on
the tuner we shall have to enlarge the unit.) At 8 bytes Ring/LL needs 36 µs
and Ring/Simple 38. At 256 MiB Ring/Simple needs 169 ms and Ring/LL 174.
Both gaps have the expected sign, and both are within noise. On the box the
two protocols differ in the middle of the plot and hardly at all at its
ends.

To put numbers on the pairs, we fit each of them as
[Collectives on the Box](#subsec_lm_hw_box_collectives) did: a latency $\alpha$ of the whole
call from the messages of up to 64 KiB, and $\beta$, as a bus bandwidth,
from those of 4 MiB and more, with 95% intervals over the three processes.
Two fits predict where two pairs change places, in the same way as the two
rows of the tuner's table did. Ring/Simple should overtake Ring/LL at

$$
S_\times = \frac{\alpha_\textrm{Simple} - \alpha_\textrm{LL}}
{\phi\\,\bigl(1/\beta_\textrm{LL} - 1/\beta_\textrm{Simple}\bigr)},
\qquad \phi = \frac{2(G-1)}{G}.
$$

The numerator is the latency that Simple loses on every call, and the
denominator is the time per byte that it gains. The cell prints the fits,
this prediction, and the measured crossover that the dotted line marks.

<a id="collectives-fit-pairs" name="collectives-fit-pairs"></a>

```python
%%tab pytorch
fits = d2l.fit_pairs(pairs)
d2l.show_pair_fits(fits)
```

Look at the bandwidths first. Every pair, whatever its algorithm and its
protocol, settles between 2.1 and 2.5 GB/s. NCCL's table gave LL half the
bandwidth of Simple. Measured, the two ring pairs have 2.31 and 2.34 GB/s,
and their intervals overlap. This is the finding of
[Section 22.5](#sec_lm_server_paths) once more. There the kernel's copies through
the shared buffer in host memory set the rate of the default. The equal
plateaus suggest that the same copies set the rate of every pair, and that
the overhead of a protocol disappears behind them. The latencies are closer
together than the table's as well. The forced pairs have 31 to 39 µs, and
Ring/LL is about 5 µs ahead of Ring/Simple where the table promised 30. The
default has a lower latency than any forced pair, which is the left region
of the plot in one number.

Now the crossover. Measured, Ring/Simple overtakes Ring/LL at 87 KiB. The
fits predict 600 KiB, seven times too much. The reason is in the formula.
Its numerator is a difference of 5 µs between two latencies, and its
denominator is the difference between two inverse bandwidths that agree to
about one percent. Worse, the interval of Ring/LL's bandwidth, 2.21 to 2.42
GB/s, contains that of Ring/Simple, so the data do not even determine the
sign of the denominator. By these fits the two lines might cross almost
anywhere, or nowhere (exercise [A crossover from two fits](#ex_lm_hw_coll-fits)). The last line
of the output shows the same weakness from another side. Between 16 KiB and
1 MiB each fit misses its own measurements by tens of percent, by up to 78%
for Ring/LL, while the two fitted lines differ from each other by 11% at
most. The fits err by more than they differ.

The fitted line of one pair is a good summary of that pair: it gives its
latency and its plateau. The difference of two nearly equal lines is not a
good summary of anything. A model can describe each of two pairs well at
both ends of the sweep and still be unable to say where one overtakes the
other. Where the two pairs change places on the box is settled by the steps
of the curves in the middle of the plot, and a straight line has no steps.

We return to the question: is the default right? The left region of the plot
told us how the test has to be set up. We compare forced runs with forced
runs. At every size the forced copy of the pair that NCCL chose there meets
the best other forced pair among those that the tuner enables. The noise
unit grows accordingly. It is now the largest of three quantities: the
median absolute deviations of the two times, 2% of the time, and the *cost
of forcing* at that size, by which we mean the difference between the
default and the forced copy of its own choice. The name claims more than we
know, since the difference may belong to the process and not to the
forcing. As a yardstick it serves in either case.

<a id="collectives-tuner-verdict" name="collectives-tuner-verdict"></a>

```python
%%tab pytorch
regret = d2l.tuner_regret(pairs)
```

Forcing NCCL's own choice costs 7% in the median and 49% at 64 bytes, which
is the left region of the plot once more. With the unit enlarged by this
cost, no enabled pair beats NCCL's choice by more than three noise units at
24 of the 26 sizes. Of the two exceptions the output names the one with the
largest gap, and it is the size of our opening cell. At 128 KiB, with both
pairs forced, Ring/Simple is 15% faster than Ring/LL, about seven noise
units. The last line of the output explains the miss. NCCL's table changes
from Ring/LL to Ring/Simple at 470 KiB, as we computed by hand. The forced
pairs change places at 87 KiB. Between the two sizes the tuner stays with LL
although Simple has already overtaken it, and 128 KiB lies in between.

How should we judge the tuner? It is a table, the table is a model, and for
a machine that stages every byte through host memory the model is poor: its
bandwidths are too high by factors of two to ten. And yet the largest miss
that our test can resolve is 15%, at a size between the true crossover and
the assumed one. The reason is that a decision needs less than a
prediction. The tuner only has to rank the pairs, and a wrong table ranks
them wrongly only between the true crossover and the assumed one. This is
what the fits taught us, seen from the other side. Near a crossover two
times are nearly equal, and no model ranks them reliably: the fits, which
describe each pair well, misplaced the crossover by a factor of seven. Far
from a crossover a ranking survives large errors. On the box there is a
second, less flattering reason: the pairs differ so little that few wrong
choices could do much harm. The tuner was wrong about every bandwidth in its
table and right about 24 of 26 decisions.

What follows for practice? Leave the choice to NCCL. `NCCL_ALGO` and
`NCCL_PROTO` are instruments for experiments like this one: a pair that is
forced for all sizes is the wrong pair for some of them, and on the box the
forced runs of small messages were slower for a reason that we could not
trace. A sweep like ours is worth its time in one situation, when a job
sends messages of one size over and over, as tensor parallelism does with
its activations, on a machine that is not of the kind the table was written
for. The sweep shows whether that size falls between an assumed crossover
and a true one. And before you blame NCCL for a slow collective, read its
log. The transport, the channels and the table say what NCCL believes about
the machine, and a wrong belief is easier to find there than in a timing.

### The Hierarchical All-Reduce by Hand <a id="subsec_lm_hw_hier_by_hand" name="subsec_lm_hw_hier_by_hand"></a>

The hierarchical all-reduce in the form in which we derived it, with a ring
on every rail between the nodes, is not among the values of `NCCL_ALGO`.
(CollNet is, but it needs switches that add.) Our form can be written in a
dozen lines, because `torch.distributed` offers its three stages as
functions. We need two kinds of process group: one for the ranks of a node,
`intra_group`, and one for the ranks that share a rail, `inter_group`.
`reduce_scatter_tensor` leaves each rank with its slice of the node's sum,
`all_reduce` on the second group adds the slices across the nodes, and
`all_gather_into_tensor` puts the message together again. The two groups
need not use the same library. If the second one uses gloo, the library that
PyTorch uses for collectives on CPU tensors, the slice crosses through a
copy in pinned host memory.

<a id="collectives-hier-code" name="collectives-hier-code"></a>

```python
%%tab pytorch
def hier_allreduce(tensor, intra_group, inter_group):  #@save
    """All-reduce tensor in place over every rank in three stages:
    reduce-scatter among the ranks of intra_group, all-reduce of each
    rank's shard across inter_group, all-gather in intra_group. The groups
    may use different backends: a CUDA tensor crosses a gloo group through
    a pinned host copy. tensor.numel() must be a multiple of the size of
    intra_group."""
    from torch import distributed as dist  # not in the d2l preamble
    flat = tensor.view(-1)
    shard = flat.new_empty(flat.numel() // dist.get_world_size(intra_group))
    dist.reduce_scatter_tensor(shard, flat, group=intra_group)
    if shard.is_cuda and dist.get_backend(inter_group) == 'gloo':
        host = torch.empty(shard.shape, dtype=shard.dtype, pin_memory=True)
        host.copy_(shard)
        dist.all_reduce(host, group=inter_group)
        shard.copy_(host)
    else:
        dist.all_reduce(shard, group=inter_group)
    dist.all_gather_into_tensor(flat, shard, group=intra_group)
    return tensor
```

The box has no second node, so we pretend. GPUs 0 and 1 form one "node" and
GPUs 2 and 3 another, each pair behind its own host bridge, with NCCL inside
the pairs. Between the pairs, from GPU 0 to GPU 2 and from GPU 1 to GPU 3,
the slices travel by gloo over the loopback interface, the network path of
the operating system that has no card behind it, one "rail" per GPU. These
are the gloo groups that [The Software Floor](#subsec_lm_hw_software_floor) timed, and
what was said there holds here: this emulates a slow network, and it is not
a data-center network. The table has five rows at two sizes. Two of them are
baselines: a flat all-reduce over gloo on all four ranks, in which every
link is slow, and a flat all-reduce over NCCL. The third is our three-stage
function. The last two, for orientation, are an all-reduce inside the pairs
and one between the pairs, each alone. The model columns are
[Eq. 22.7.1](#eq_lm_hw_ring_time) and [Eq. 22.7.4](#eq_lm_hw_hier_time), with the fits
of NCCL from [Collectives on the Box](#subsec_lm_hw_box_collectives) and those of gloo from
[The Software Floor](#subsec_lm_hw_software_floor).

<a id="collectives-hier-run" name="collectives-hier-run"></a>

```python
%%tab pytorch
hier = d2l.hier_vs_flat('box')  # 2 x 2: NCCL pairs, gloo across them
at = hier[hier['size'] == 2**28].set_index('variant')  # 256 MiB
gain = at.us['flat gloo'] / at.us['hierarchical']
predicted = at.model_us['flat gloo'] / at.model_us['hierarchical']
if not np.isnan(predicted):  # NaN without the two earlier sections' fits
    assert abs(gain / predicted - 1) < 0.2  # C4: the closed form predicts it
```

Three calls give the right sums. The last line of the output compares the
result with the sum of all ranks' inputs, computed on the CPU, and the two
agree up to rounding. And adding inside the pairs before crossing the slow
path helps about as much as the count says: at 256 MiB our function is 1.4
times faster than the flat all-reduce over gloo, where the formulas predict
1.6. It is slower than the flat all-reduce over NCCL. This is no surprise,
since that one never takes the slow path at all.

Two limits of the experiment should be stated. Our slow network is slow in
the wrong way. The output compares the two transports: NCCL's path through
host memory has 1.7 times the bandwidth of gloo and one thirty-fourth of
its latency, whereas a NIC differs from NVLink chiefly in bandwidth, by a
factor of twelve in our example. What we timed is therefore not the effect
of rails. And the model misses one row badly, the stage between the pairs,
which takes 122 ms where the formula says 66. The formula leaves out the
copies between the GPU and pinned host memory that our gloo stage makes.
Whether they account for the gap we have not measured.

#### Predictions for Two Nodes <a id="subsec_lm_hw_coll_two_nodes" name="subsec_lm_hw_coll_two_nodes"></a>

Three things in this section are beyond the box. A tree deeper than a chain
needs several nodes. The effect of rails needs a NIC for every GPU.
Reduction in the network needs switches that reduce. The run that
[RDMA between Two Nodes](#subsec_lm_hw_two_nodes) waits for, on two nodes of eight A100 GPUs
each, with one NIC per GPU that reads and writes GPU memory directly (RDMA),
will also serve this section. It repeats the forced pairs on 16 ranks, and
it compares our `hier_allreduce` with NCCL's default, once with all NICs and
once with NCCL restricted to one NIC per node by the variable `NCCL_IB_HCA`.
The cell below is ready for the log, and until then it prints one status
line.
<!-- campaign: lm-hw-cluster-nccl-v1 -->

<a id="collectives-cluster-twin" name="collectives-cluster-twin"></a>

```python
%%tab pytorch
d2l.show_pair_fits(d2l.fit_pairs(d2l.hw_campaign_log('cluster-nccl')))
```

We commit to three predictions now, so that the run can contradict us.

First, forced Ring and forced Tree change places within a factor of two of
the $S^\ast$ of [Eq. 22.7.3](#eq_lm_hw_ring_tree) with $G = 16$ and $d = 8$. The
formula wants the latency of one step and the rate of one link, and a fit
of a whole call delivers neither. For $\alpha$ we shall take the fitted
latency of forced Ring divided by its $2(G-1) = 30$ steps, and for $\beta$
the rate of one rail, which [RDMA between Two Nodes](#subsec_lm_hw_two_nodes) measures in the
same run. With the values of our example $S^\ast$ is 28 MB. If a hop inside a
node costs much less than a hop between nodes, it rises toward 56 MB
(exercise [The crossover on larger clusters](#ex_lm_hw_coll-crossover)). A crossover between 14 and 56
MB therefore confirms the count. No crossover at all, or one at a few
hundred kilobytes, would mean that the steps or the bytes are not what we
assumed. NCCL's log, which prints its trees, would then be the place to
look.

Second, with all eight NICs of a node in use, our three calls take about as
long as NCCL's default at large sizes. NCCL's channels already spread over
the NICs, and by our count a ring in eight copies is then as fast as the
hierarchical all-reduce. Little is left for us to gain.

Third, with one NIC per node the advantage of the hierarchical all-reduce
over a flat ring shrinks from the factor of about 7 of our example to less
than 2. If NCCL's default on one NIC is such a ring, our function beats it
by about that margin. If it does not, the log will show which algorithm the
default ran in the ring's place. A word of caution goes with this third
experiment. A node that is restricted to one NIC is also a common accident,
caused by a wrong value of `NCCL_IB_HCA` or by a NIC that is down, and it
looks like a slow network. Read the transport lines of the log before you
believe a slow result.

Until that run exists, the crossover of ring and tree and the effect of
rails remain counts. With the collective across nodes we have reached the
last operation that this chapter had to time, and like every operation
before it we measured it in seconds. Electricity and hardware are paid for
in other units. [Section 22.8](#sec_lm_energy_cost) converts the seconds into
joules and into money.

### Summary <a id="summary-7" name="summary-7"></a>

The time of a collective is the number of its sequential steps times the
latency of a step, plus the bytes on its busiest link divided by the rate of
that link. A ring sends the fewest bytes, $2(G-1)S/G$ per rank, but needs
$2(G-1)$ steps. A double binary tree sends $2S$ in $2d$ steps, with $d$
about $\log_2 G$, and is the faster of the two below
$S^\ast = G\alpha\beta(G-1-d)$. In our example this is 28 to 44 MB for 16
ranks, and for a thousand ranks it exceeds nearly every message that a
training step sends. Between nodes a hierarchical all-reduce adds up inside
each node first and then all-reduces a slice of $S/g$ on each NIC. Against
a ring that has one NIC per node it is up to $(G-1)/(n-1)$ times faster.
Against a ring that runs in $g$ copies on all NICs it keeps only its
smaller count of bytes and steps. A switch that adds brings the bandwidth
term down to $S/\beta$. A
protocol sets the latency of a step and the share of the rate that carries
data, and a collective is a kernel whose channels occupy SMs. NCCL picks
algorithm and protocol from a table that models the machine. On the box the
bandwidths of the table are too high by factors of two to ten, and the
choice is nevertheless within noise of the best forced pair at 24 of 26
sizes; the largest miss is 15%, at 128 KiB. Far from a crossover a ranking
survives large errors, and near one it survives none. The crossover of ring
and tree and the effect of rails are predictions that a run on two nodes
will settle.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_lm_hw_coll-two-trees" name="ex_lm_hw_coll-two-trees"></a>**Two trees.** A pipelined binary tree carries a message of $S$ bytes
   from the leaves to the root and back.
    1. How many bytes does a rank with two children send, and how many does
       it receive? Answer the same for a leaf, and for the root of NCCL's
       tree, which has a single child.
    1. Two trees carry $S/2$ each, and every leaf of one is an inner rank of
       the other. Show that no rank sends more than $2S$ bytes. In the two
       trees that `double_binary_tree(8)` returns, which ranks send less?
    1. No algorithm in which the GPUs do the adding themselves can send
       fewer than $2(G-1)S/G$ bytes per rank
       (Patarasuk & Yuan, 2009). How much could a third refinement of
       the tree still gain on 8 ranks, and on 1,024?

1. <a id="ex_lm_hw_coll-crossover" name="ex_lm_hw_coll-crossover"></a>**The crossover on larger clusters.** Take nodes of eight GPUs with
   $\alpha = 10$ µs and $\beta = 25$ GB/s, as in the text.
    1. Compute $S^\ast$ of [Eq. 22.7.3](#eq_lm_hw_ring_tree) for 2, 4 and 16 nodes,
       with NCCL's $d = (g-1) + \lceil \log_2 n \rceil$.
    1. The gradient of a model with $N$ parameters has $4N$ bytes in fp32.
       On each of the three clusters, from which $N$ on is the ring the
       faster algorithm for an all-reduce of the whole gradient?
    1. The text used one $\alpha$ for all hops. Let a hop inside a node
       cost $\alpha_\textrm{in}$ and a hop between nodes
       $\alpha_\textrm{out} \gt  \alpha_\textrm{in}$. Every step of a ring
       waits for its slowest hop. Rederive $S^\ast$. Does a small
       $\alpha_\textrm{in}$ favor the ring or the tree?

1. <a id="ex_lm_hw_coll-in-network" name="ex_lm_hw_coll-in-network"></a>**Reduction in the network.** Every GPU has one link of rate $\beta$ per
   direction to a network of switches.
    1. Argue that no all-reduce can take less than $S/\beta$, whatever the
       switches do.
    1. What bus bandwidth does a benchmark report for an all-reduce that
       reaches this bound on $G$ ranks, and what is its limit for large $G$?
    1. A cluster of 16 ranks with links of 25 GB/s reports a bus bandwidth
       of 47 GB/s for the all-reduce and of 24 GB/s for the all-gather.
       Which algorithm ran the all-reduce? Why can a switch that adds not
       help an all-gather?

1. <a id="ex_lm_hw_coll-rails" name="ex_lm_hw_coll-rails"></a>**Rails.** Consider the hierarchical all-reduce on $n$ nodes of $g$ GPUs
   with no latency and with links inside a node that are much faster than
   the NICs.
    1. Show that each NIC carries $2(n-1)S/(ng)$ bytes per direction, and
       derive the ratio $(G-1)/(n-1)$ to a ring through one NIC per node.
    1. Suppose that a node has a single NIC. Derive the ratio for this
       case and evaluate it for two nodes of eight. The cell of the text
       printed 1.6 for this configuration. What accounts for the
       difference?
    1. Now give every GPU its NIC back, and let the ring use all of them
       too, in $g$ copies of $S/g$ bytes that cross between the nodes on
       different NICs. Show that the ratio is the same as in the previous
       part, and find its limit for many nodes. What remains of the
       advantage of the hierarchical all-reduce on a large cluster?
    1. Now put the latency back. Count the sequential steps of the ring,
       of NCCL's tree and of the hierarchical all-reduce with a ring as its
       middle stage, on 2 nodes of 8 and on 16 nodes of 8. How would you
       change the middle stage for the larger cluster?

1. <a id="ex_lm_hw_coll-fits" name="ex_lm_hw_coll-fits"></a>**A crossover from two fits.** Use the table of fits of the text: for
   Ring/LL, $\alpha = 33$ µs and $\beta = 2.31$ GB/s with the interval 2.21
   to 2.42; for Ring/Simple, $\alpha = 38$ µs and $\beta = 2.34$ GB/s.
    1. Reproduce the predicted crossover of about 600 KiB from the formula
       for $S_\times$, with $\phi = 1.5$.
    1. Evaluate the prediction with Ring/LL's $\beta$ at either end of its
       interval. What can the fits say about the crossover?
    1. Propose a way of locating the crossover that does not pass through
       $\alpha$ and $\beta$, and say which noise limits it. How would you
       arrange the runs so that slow drifts of the machine cancel?

1. <a id="ex_lm_hw_coll-chunks" name="ex_lm_hw_coll-chunks"></a>[code] **Chunks.** Run `sim_collective` for the tree on 16 ranks at
   $S = 100\\,S_b$, with 10, 100 and 1,000 chunks per half.
    1. How does the deviation from [Eq. 22.7.2](#eq_lm_hw_tree_time) depend on the
       number of chunks?
    1. A chunk can be forwarded only after it has arrived completely.
       Estimate the time this adds on a path of $d$ hops with $C$ chunks per
       half, and compare the estimate with your three runs.
    1. In a real library a chunk is not free: each needs its own flag or its
       own update of a counter. Which of NCCL's protocols has the smallest
       unit, and what does your estimate suggest about why that protocol
       suits small messages?

1. <a id="ex_lm_hw_coll-channels" name="ex_lm_hw_coll-channels"></a>[code] **Channels.** The variables `NCCL_MIN_CTAS` and `NCCL_MAX_CTAS`
   bound the number of channels. Each channel runs as one block of threads,
   which CUDA calls a CTA, and versions of NCCL before 2.17 called the two
   variables `NCCL_MIN_NCHANNELS` and `NCCL_MAX_NCHANNELS`. They are read
   when a process group is created.
    1. On a machine whose bandwidth is limited by the copies of NCCL's
       kernels, as on the box, should more channels speed up an all-reduce
       of 256 MiB? Should they speed up one of 4 KiB? Write down your
       predictions and your reasons.
    1. Time both all-reduces on all of your GPUs with the number of
       channels fixed at 1, 2, 4 and 8, and compare with your predictions.
    1. Run `d2l.nccl_info` and compute from its table the size at which the
       tuner changes from its pair for small messages to its pair for large
       ones. Does the choice that the log reports change there?

1. <a id="ex_lm_hw_coll-overlap" name="ex_lm_hw_coll-overlap"></a>[code] **A collective beside a computation.** On two GPUs, let one
   process group run all-reduces of 64 MiB in a loop, started with
   `async_op=True`, while the same processes multiply two matrices of
   $4{,}096 \times 4{,}096$ numbers in bf16 in a second loop.
    1. Measure the rate of each loop alone and of both together. Which of
       the two slows down more?
    1. Repeat with the number of channels fixed at 1 and at 4 (see the
       previous exercise). What does a channel take from the matrix
       product?
    1. What does the result imply for a training step that hides its
       all-reduces behind the backward pass?

1. <a id="ex_lm_hw_coll-one-nic" name="ex_lm_hw_coll-one-nic"></a>**An all-reduce for a single NIC.** This exercise is open. A cluster has
   nodes of eight GPUs with fast links inside a node and one NIC per node.
    1. With `hier_allreduce` the eight slices of a node queue for the NIC.
       Design an all-reduce in which the node first reduces to as few bytes
       as possible, count its steps and the bytes through the NIC, and
       compare both with a flat ring and with `hier_allreduce` on one
       rail.
    1. Write your design with `torch.distributed` and check it against a
       sum on the CPU, as the text did. On a single machine you can test
       its correctness with gloo groups. What can such a test say about
       its speed, and what can it not say?
    1. This part needs such a cluster. Compare your design with NCCL's
       default there, and read in NCCL's log which algorithm the default
       ran.

## Energy, Power and Cost <a id="sec_lm_energy_cost" name="sec_lm_energy_cost"></a>

Every section of this chapter has ended in a time: the milliseconds of a
decode step, the microseconds of a message, the seconds of an all-reduce.
Nobody is billed in milliseconds. A training run ends with an invoice or
with an electricity meter that has turned, and whoever serves a model has to
know what a million tokens cost before deciding what to charge for them. So
what does a token cost, in joules and in dollars, and what on a chip decides
either number?

The conversion is a division, and it is the same division twice. A chip
draws a certain number of joules per second and costs a certain number of
dollars per hour, and it does both whether or not it has anything useful to
do. In the same second or hour it produces some number of tokens. The energy
of a token is therefore the power of the chip divided by its token rate, and
the price of a token is the price of a chip-hour divided by the tokens of
that hour. A chip is paid for by the hour and used by the token.

Consider a card that answers a single user. In
[Section 22.3](#sec_lm_workload_hardware) such a card read all of its weights for
every token and left its arithmetic units nearly idle. Sixteen users could
have shared each of those reads. Nothing about the chip would have changed,
and every token would have cost a fraction of what it did. How busy a chip
is therefore decides the cost of a token before the choice of chip, its
clock or its price does.

The two numerators need study as well. [Energy per Operation](19_chapter_computational-performance.md#subsec_hw-energy) counted
picojoules per operation and per byte. Here we measure the watts of a whole
card, find that they depend on its clock, and ask what a power cap and a
lower clock do to training and to decode. We then measure the joules of a
token, and at the end we compute its price and the utilization above which
owning a chip is cheaper than renting one.

<a id="energy-cost-imports" name="energy-cost-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="energy-cost-extras" name="energy-cost-extras"></a>

```python
%%tab pytorch
import collections
import pandas as pd
```

### The Power of a Chip <a id="subsec_lm_hw_power" name="subsec_lm_hw_power"></a>

What does a chip spend its watts on? One part is drawn whether or not
anything is computed: transistors leak, memory holds its contents and fans
turn. This is the *static* power $P_s$. We shall treat it as a constant,
which is a simplification, since leakage itself falls with the voltage. The
other part is *dynamic*. Every time a gate switches, a charge proportional
to the supply voltage $V$ moves through that voltage, which takes an energy
proportional to $V^2$, and gates switch at the rate of the clock $f$.
Dynamic power is therefore proportional to $V^2 f$. (The voltage regulators
of a board lose a share of whatever passes through them, which adds to both
parts.)

Voltage and clock are not independent. A circuit switches faster at a higher
voltage, and to a first approximation the highest clock that it sustains is
proportional to its voltage. A chip that lowers its clock may thus lower its
voltage too, which is called *dynamic voltage and frequency scaling*. If the
voltage follows the clock, the dynamic power grows as the cube of the clock,
and the power of the chip is

$$
P(f) \\;=\\; P_s + k f^3
$$

<p align="right">(22.8.1)</p>

<a id="eq_lm_hw_power_model" name="eq_lm_hw_power_model"></a>

with a constant $k$ in watts per GHz cubed. The cube is the reason why the
last few hundred megahertz of a chip cost so many watts. A word on the
letter: in this section $P$ is a power in watts, as physics and our outputs
write it, and the peak FLOP rate, which the rest of the chapter calls $P$,
is written $P_\textrm{peak}$.
<!-- Figure slot: fig_lm_hw_power_model: static plus cubic dynamic power against the clock, the power limit as a horizontal line, and the work per joule with its maximum at f* -->

A datasheet does not state what a chip draws. It states a *thermal design
power* (TDP), the heat that the cooling must be able to carry away, and the
board enforces a limit with a power limiter that lowers clock and voltage
when a load would exceed it. Our measurements run on the box, as this
chapter calls the PCIe server with four RTX 4090 cards on which this book is
built ([Figure: Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in…](19_chapter_computational-performance.md#fig_pcie_topology)). On its cards the limit is a setting:
450 W by default, movable between 150 and 510 W
([Measurements of One Chip](#subsec_lm_hw_measure)). What a card draws under a given load is a
question for a measurement.

The card reports its own power through NVML, the library behind
`nvidia-smi`. On this generation of cards the reading `power.draw` is an
average over the last second, so we let each workload run for two seconds
before a window starts, and then sample ten times per second for ten
seconds. With the power we record the clock of the streaming multiprocessors
(SMs), the units that execute a kernel ([The GPU](19_chapter_computational-performance.md#subsec_hw-gpu)), and the
reason, if any, for which the card reduced it. As in the earlier sections,
the table shows a recorded run on the box, and the last line of the output
is a live check on your GPU, from which we conclude nothing.

We look at three loads. In the first, a process has opened a CUDA context
and computes nothing. In the second, Qwen3-0.6B decodes for one user over a
cache of 512 tokens. The third is the product of two bf16 matrices with
8,192 rows and columns, the one large operation that reached 97% of the
datasheet peak in [Section 22.1](#sec_lm_accelerator_design). Before you read the
output, make a guess: how far below its limit does a card sit while it
serves one user?

<a id="energy-cost-idle-and-peak" name="energy-cost-idle-and-peak"></a>

```python
%%tab pytorch
prof = d2l.power_profile(workloads=('idle', 'decode-b1', 'matmul-8192'),
                         seconds=10)
w = prof.set_index('workload')  # mean board power (W), median SM clock
peak, light = w.loc['matmul-8192'], w.loc['decode-b1']
assert peak.power_w > 0.9 * prof.attrs['power_limit_w']  # E1: at the limit
assert peak.thr_SW_power_cap >= 0.5  # E1: the power limiter acted
assert peak.sm_mhz < light.sm_mhz  # E1: clocked below the light load
assert light.power_w < 0.6 * peak.power_w  # E1: decode draws far less
```

With a context open and nothing to do, the card draws 64 W. Decoding for one
user it draws 193 W, less than half of its limit. Only the matrix product
reaches the limit, at 448 W of 450, seven times the idle draw. A TDP is a
limit and says little about the draw, and an energy bill computed from it is
too high for every load but the heaviest.

The last two columns show the limiter at work. During the product the card
reports "SW power cap", the driver's name for the reason its clock was
reduced, and it runs at 2,505 MHz. Under the light decode load it held 2,760
MHz. The limiter thus took 255 MHz from the one load that could have used
them. [Section 22.1](#sec_lm_accelerator_design) warned that a rate without its
clock and its power is half a measurement. The reason is that under a heavy
load the power limit chooses the clock.

#### The Energy-Optimal Clock <a id="subsec_lm_hw_dvfs" name="subsec_lm_hw_dvfs"></a>

The limiter lowers the clock to keep the card within a limit. We may ask a
question that it does not ask: at which clock does a chip do the most work
per joule?

Let us start with the simplest case, a kernel that is compute-bound, so that
its rate is proportional to the clock. The energy that it spends per unit of
work is then proportional to

$$
\frac{P(f)}{f} \\;=\\; \frac{P_s}{f} + k f^2 .
$$

The two terms pull in opposite directions. Static power is drawn for as long
as the work takes, so its share of each operation shrinks as the clock
rises, which is an argument for hurrying. The dynamic energy of each
operation grows as the square of the clock, which is an argument for
patience. Setting the derivative $-P_s / f^2 + 2 k f$ to zero gives the
clock of least energy,

$$
f^\ast \\;=\\; \left(\frac{P_s}{2k}\right)^{1/3},
\qquad P(f^\ast) \\;=\\; \tfrac{3}{2}\\, P_s .
$$

<p align="right">(22.8.2)</p>

<a id="eq_lm_hw_f_star" name="eq_lm_hw_f_star"></a>

At the energy-optimal clock the dynamic power is half of the static power. A
chip with a large static draw should run fast, and a chip that leaked
nothing should crawl.

A numerical case shows the sizes involved. Its numbers are invented for the
purpose and are those of no card. Suppose that a chip draws 80 W of static
power and 300 W in total at its top clock of 1.4 GHz. Then
$k = 220 / 1.4^3 = 80$ W/GHz$^3$ and $f^\ast = (80 / 160)^{1/3} = 0.79$ GHz,
where the chip draws 120 W. It works at 57% of its top rate on 40% of the
power, which is 1.4 times the work per joule. A job that can wait saves
almost 30% of its energy.

A step that is not compute-bound changes the argument. If memory bandwidth
alone bounded a step, its duration would not depend on the clock of the SMs
at all, and every reduction of that clock would save energy at no cost in
time, until the clock itself became the bottleneck. Real steps lie between
the two extremes, and below we shall see where two of ours lie.

To test [Eq. 22.8.1](#eq_lm_hw_power_model) we need the power of one kernel at
several clocks. `dvfs_fit` takes such a sweep. The model is linear in its
two unknowns $P_s$ and $k$, with regressors 1 and $f^3$, so the fit is
ordinary least squares. The function also returns what the fit will be
judged against: the clock with the least measured energy per FLOP and the
clock, if any, at which the measured power curve steepens.

<a id="energy-cost-dvfs-fit-def" name="energy-cost-dvfs-fit-def"></a>

```python
%%tab pytorch
#@save
DVFSFit = collections.namedtuple('DVFSFit', [
    'P_s', 'k', 'f_star', 'f_min', 'f_knee', 'knee_x', 'step', 'edge',
    'locks', 'clocks', 'power', 'rate', 'left_out', 'spread', 'source',
    'a100'])

def dvfs_fit(log):  #@save
    """Fit P(f) = P_s + k f^3 (f in GHz: the clock each window ran at, one
    point per clock) by least squares to the locked-clock windows of the
    compute-bound workload; f* = (P_s / (2k))^(1/3) maximizes the work
    per joule. Locks whose rate says they ran at another clock than the
    one reported are left out (left_out: lock -> clock as run). f_min is
    the lock of least energy per unit of work, f_knee where the power
    curve steepens (knee_x: by how much), step the sweep's largest step,
    edge whether f_min is the lowest lock, spread the largest relative
    spread of a window's power across processes (NaN: one run)."""
    s = log[(log.kind == 'clock') & log.workload.str.startswith('matmul')]
    s = s.sort_values('setting')
    lock = s.setting.to_numpy() / 1e3
    i = int(np.argmin(s.power_w.to_numpy() / s.rate.to_numpy()))  # J/FLOP
    left_out = d2l._misreported_locks(s)  # {lock: clock its rate implies}
    s = s[~np.isin(s.setting.to_numpy() / 1e3, list(left_out))]
    f, P = d2l._clock_points(s)  # one point per clock as run: GHz, W
    A = np.stack([np.ones_like(f), f**3], axis=1)  # P is linear in 1, f^3
    (P_s, k), *_ = np.linalg.lstsq(A, P, rcond=None)
    spread = (log.attrs.get('spread') or {}).get('power_w')
    spread = (np.nanmax(np.asarray(spread, float)[s.index]) if spread
              else 0.0 if log.attrs.get('n_proc', 1) > 1 else math.nan)
    return DVFSFit(P_s, k, (P_s / (2 * k)) ** (1 / 3), lock[i],
                   *d2l._power_knee(f, P),
                   np.diff(lock).max() if len(lock) > 1 else math.nan,
                   i == 0, s.setting.to_numpy() / 1e3,
                   s.sm_mhz.to_numpy() / 1e3, s.power_w.to_numpy(),
                   s.rate.to_numpy(), left_out, spread,
                   log.attrs.get('source', ''), log.attrs.get('a100'))
```

Holding a clock fixed means locking it: `nvidia-smi -lgc f,f` sets the
lowest and the highest clock that the card may choose to the same value. The
command needs administrator rights, and a locked clock stays locked until
somebody resets it, so no cell of this book locks one. The cell below reads
a recorded sweep of one card of the box. It has nine locks from 600 to 3,000
MHz in steps of 300 MHz, and at each lock a 10-second window of the matrix
product, repeated in three processes. Expect a single minimum of the energy
per FLOP, as derived, and look for how far below the card's usual clock it
lies.

<a id="energy-cost-dvfs" name="energy-cost-dvfs"></a>

```python
%%tab pytorch
sweep = d2l.hw_clock_sweep_log()  # committed: a notebook never locks clocks
fit = d2l.dvfs_fit(sweep)
d2l.plot_dvfs(fit)
near = abs(fit.f_star - fit.f_min) <= fit.step  # within one sweep step
knee = abs(fit.f_knee - fit.f_min) < fit.step / 2  # least energy at the knee
assert near or knee or (fit.edge and fit.f_star <= fit.f_min + fit.step)  # E4
```

The fit returns a static power of 168 W and $k = 16.2$ W/GHz$^3$, hence
$f^\ast = 1.73$ GHz, where the model draws 252 W. The measurement disagrees.
The least energy per FLOP is at the 2.10 GHz lock, more than one step of the
sweep above $f^\ast$. The model misses, and the plot shows how. Up to 2.1 GHz
the measured power (circles) rises along a straight line. Above that clock
it rises 1.8 times as steeply, and we call this bend the *knee* of the power
curve. The cubic, which has to pass through both parts, lies above the
lowest point and below those in the middle, and it puts its optimum (the
dotted line) where the data are still straight.

The cubic law rests on a bold assumption: that the voltage follows the clock
all the way down. No circuit permits that. Below some voltage a circuit
stops working, and a chip whose voltage has reached this floor can lower
only its clock. Its dynamic power is then proportional to $f$, its total
power is $P_0 + a f$ with two constants $P_0$ and $a$, and its energy per
unit of work, proportional to $P_0 / f + a$, falls with every increase of
the clock. On a voltage floor, faster is more efficient. This holds up to
the clock at which the voltage has to rise, where the cube sets in and the
energy per unit of work turns upward. The minimum sits at the knee between
the two regimes. Our power curve has this shape, and its least energy is at
its knee, as the third line of the output says. We did not measure the
voltage, however. The voltage floor is a reading that is consistent with the
power curve, and no more than that.

The same shape accounts for a number that should have made us uneasy. The
fit puts the static power at 168 W, and the idle card drew 64 W. This 168 W
is the value of the cubic at a clock of zero, where nothing was measured. A
cubic is nearly flat at low clocks, so it arrives there at about the power
of the lowest locks, whereas a straight line through the lower points keeps
falling and ends far below. The $P_s$ of the fit is a parameter of the
loaded card: it holds whatever the card draws under the product that does
not grow as the cube of the clock. It is no measurement of a card at rest.

Two lines of the output concern the instrument. The locks at 2.70 and 3.00
GHz both ran at 2.56 GHz, because the product reaches the power limit before
it reaches either clock. A lock is an upper bound, and a power limit can
undercut it. And at the lowest lock the card reported 600 MHz while the rate
of the product was that of about 0.74 GHz, so the fit leaves this lock out.
A reported clock is a measurement as well, and where it disagreed with the
arithmetic we believed the arithmetic.

How much is at stake? The squares in the plot give the measured work per
joule. At the 2.10 GHz lock the card does nearly a fifth more work per joule
than at the top of the sweep, at about four fifths of the rate, and from 1.5
to 2.4 GHz the curve is almost flat. The invented chip above gained 40%.
This card is run much closer to its optimum, and its optimum is broad. The
exact clock matters little. What matters is to know on which side of the
knee a load runs.

The last line of the output says that this sweep has not been run on a
data-center card (C-T2 is the code of that planned run, on one A100 PCIe
card with 40 GB). Our reading of the curve says what to look for there, and
it can fail. If a voltage floor lies within the sweep of the A100, its power
curve will bend as ours did, and its least energy per FLOP will lie at the
bend, wherever a cubic fit puts $f^\ast$. If its voltage follows the clock
throughout, the curve will show no knee, and $f^\ast$ will lie within one step
of the measured minimum. A knee with the minimum elsewhere would refute the
reading, and so would a smooth curve whose minimum the cubic misses by more
than a step. The sweep on that card has eight locks from 360 to 1,410 MHz,
150 MHz apart. Until it has been run, nothing in this section is a statement
about an A100.
<!-- campaign: lm-hw-a100-clocksweep-v1 -->

The sweep itself is a short function, and we show it because the order of
its steps is the method: lock, measure, and restore the default clocks in a
`finally` clause, whatever happened in between. A clock left locked by a
script that crashed is a poor present for the next user of the machine. The
helper `hw_smi_card` wraps `nvidia-smi` for one card and checks, before it
locks, that no other user's process runs there. The helpers behind
`_sweep_rows`, which take the windows, keep watching: if such a process
appears while the clock is locked, the clock is reset at once and the window
is measured again later. Where the driver refuses the lock, the function
raises a `PermissionError` and changes nothing.

<a id="energy-cost-clock-sweep-def" name="energy-cost-clock-sweep-def"></a>

```python
%%tab pytorch
def hw_clock_sweep(clocks, workloads, device=0):  #@save
    """Board power, clocks and work rate of each named workload with the SM
    clock locked at each of clocks (MHz) on visible GPU `device`; needs
    permission to lock clocks (sudo -n inside the regeneration)."""
    smi = d2l.hw_smi_card(device)  # nvidia-smi on that card, guarded
    if smi('-lgc', f'{clocks[0]},{clocks[0]}').refused:
        raise PermissionError('the driver refused to lock the SM clock')
    rows = []
    try:
        for f in clocks:
            smi('-lgc', f'{f},{f}')  # minimum = maximum: the clock is pinned
            rows += d2l._sweep_rows('clock', f, workloads, smi)
    finally:
        smi.restore('-rgc')  # back to the default clocks, or say it failed
    return pd.DataFrame(rows)
```

#### Clock Locks and Power Caps <a id="subsec_lm_hw_caps" name="subsec_lm_hw_caps"></a>

There are two ways to make a card draw less. A *clock lock* fixes the clock,
as in the sweep. A *power cap* lowers the power limit, with
`nvidia-smi -pl`, and leaves the choice of clock to the limiter. Do the two
cost the same? The sweep ran two more workloads to find out. One is a
training step of 8,192 tokens on the reference model of
[Section 21.2](24_chapter_lm-04-pretraining.md#sec_lm_reference_model), a decoder with 138 million parameters. The
other is the decode step of Qwen3-0.6B for a single user that we met in the
first table.

What should a lock do to them? The derivation said that a step that memory
bandwidth alone bounds would not notice the clock, and the decode step is
our candidate. It is not a pure read of weights, however. Reading the 1.2 GB
of weights of Qwen3-0.6B takes about 1.3 ms at the copy rate of this card,
about 920 GB/s ([Section 22.3](#sec_lm_workload_hardware)), and the steps of so
small a model consist largely of many small kernels besides. We should
therefore not expect the decode step to ignore the clock. At most it may
mind the clock less than training does.

The first table lists the locks from the top down. For each workload it
gives the time of a step and its ratio "x" to the time at the default
clocks, together with a noise level. A ratio that differs from one by less
than the noise means nothing.

<a id="energy-cost-clock-effect" name="energy-cost-clock-effect"></a>

```python
%%tab pytorch
effect = d2l.clock_effect(sweep, caps=False)  # against the default clocks
```

Every lowered lock slows both workloads, and by nearly the same factor: 1.02
and 1.03 at 2,700 MHz, 1.17 and 1.19 at 2,100 MHz, 2.1 and 2.0 at 900 MHz.
(The last row of the table, the 600 MHz lock, is the one that the card
misreported. It ran at about 740 MHz.)

Neither step follows the clock all the way. At 900 MHz, a third of the clock
that either load runs at by default, both take about twice as long and not
three times as long. A good part of each step waits for something other than
the SMs.

The decode step, for its part, slows as much as the training step, and not
less. It takes 3.4 ms at the default clocks, so the read of its weights is
less than two fifths of it, and that share does not set it apart: the two
steps evidently contain about the same share of work that follows the
clock. The sweep thus has no step that memory bandwidth alone bounds, and
that half of the derivation is not tested by it. Qwen3-8B at batch one would
be a fair test, since reading its weights is most of its step. We expect a
moderate lock to slow it much less than it slows training, down to the clock
below which the SMs can no longer keep the memory busy, and an exercise
invites readers who may lock clocks to check.

The second table repeats the comparison under power caps, with the clocks
left to the card. If a cap is only a limit, a load that draws less than the
cap should not notice it. The ratios are taken against the table's own first
row, the default limit of 450 W as measured together with the caps, because
between two sessions of the sweep the step time of one setting drifted by a
few tenths of a percent, which is more than the noise of the decode step.

<a id="energy-cost-cap-effect" name="energy-cost-cap-effect"></a>

```python
%%tab pytorch
caps = d2l.cap_effect(sweep)  # against the 450 W cap, run with the caps
floor = caps.attrs['decode_floor']  # lowest cap: decode within its noise
row = caps.set_index('cap W').loc[floor] if floor else None
assert floor is None or row['train x'] - 1 > row['train noise']  # E5
```

Down to a cap of 225 W the decode step does not change. It draws about 190
W, and a limit above the draw has nothing to limit. At 150 W it slows by 6%.
The training step, which draws 357 W without a cap, is untouched at 375 W,
takes 4% longer at 300 W and 21% longer at 225 W, and twice as long at 150
W. A cap is a limit and a lock is a setting. A cap slows only the workloads
that reach it, while a lock slowed both of ours. Consider a machine that
trains at night and serves by day. A lock at 2,100 MHz and a cap of 225 W
cost its training step about the same, a sixth to a fifth more time. The
lock makes the decode step of the day a fifth longer as well, and the cap
leaves it as it was.

The table also contains the energy of a training step, if we multiply the
power by the time. At the default limit a step draws 357 W for 160 ms, which
is 57 J. At 300 W it takes 49 J, a seventh less, for 4% more time. At 225 W
it draws 223 W for 194 ms, 43 J: a quarter less energy for a fifth more
time. The limiter holds the card near 1.9 GHz there, close to the knee that
the matrix product found. At 150 W a step takes 48 J, more than at 225 W,
since the clock has fallen far below the knee and the static power is drawn
for twice as long. The energy of a real training step has its minimum in the
middle, as that of the matrix product did. Zeus
(You et al., 2023) measures this trade of energy against time
for whole training jobs and tunes the power limit, together with the batch
size, automatically.

So what should one do? If the constraint is a power budget, cap the card. A
cap touches only the loads that reach it: our card kept its speed for a
single user down to half the default limit, and its training step gave up 4%
of its speed for the first 150 W. A serving card is not always so light a
load, though. Prefill is compute-bound and a large batch draws more than a
single user does, so both may meet a cap that one user never feels.

For energy the answer is less tidy. A cap saves energy on the loads that
reach it and on no others, since a load that draws less than the cap keeps
its full draw. A lock lowers the draw of every load, the light ones
included, and whether it lowers their energy depends on whether the draw
falls faster than the step slows. For the training step it does, as the
table of locks shows once power and time are multiplied. For the decode step
the table cannot say, since it does not print the power of that step, and we
leave the question to the reader who may lock clocks.

### Energy per Token <a id="subsec_lm_hw_energy_token" name="subsec_lm_hw_energy_token"></a>

We now divide. The energy of a token is the mean power $\bar P$ of a card
over a window, divided by its token rate $T_\textrm{gpu}$, the tokens per
second that the card produces:

$$
E_\textrm{tok} \\;=\\; \frac{\bar P}{T_\textrm{gpu}} .
$$

<p align="right">(22.8.3)</p>

<a id="eq_lm_hw_energy_token" name="eq_lm_hw_energy_token"></a>

In practice we integrate the trace of the power over the window and divide
by the tokens produced in it, which is what the following function does with
the trapezoid rule.

<a id="energy-cost-energy-per-token-def" name="energy-cost-energy-per-token-def"></a>

```python
%%tab pytorch
def energy_per_token(power_trace, tokens):  #@save
    """Joules per token of a traced window: the trapezoid integral of the
    samples' power (W) over their times (s), divided by the tokens
    produced over the trace's span."""
    t = np.array([s['t'] for s in power_trace])
    P = np.array([s['power_w'] for s in power_trace])
    return float(np.sum((P[1:] + P[:-1]) / 2 * np.diff(t))) / tokens
```

A trace of ten samples per second, each of them an average over one second,
invites some doubt. The card offers a second opinion. It keeps a counter of
all the energy that it has drawn, in millijoules, and we read this counter
at both ends of every window. The cells below assert that the two
measurements agree.

#### Energy of a Decoded Token <a id="energy-of-a-decoded-token" name="energy-of-a-decoded-token"></a>

We begin with decode, where the division has most to say. Recall the step
model of [Section 22.3](#sec_lm_workload_hardware). A step serves $b$ sequences
with $L$ tokens of context each. It reads the $W$ bytes of the weights once,
and for every sequence a cache of $L k_\textrm{KV}$ bytes, where
$k_\textrm{KV}$ is the size of the cache per token. When the memory
bandwidth $\beta$ bounds the step, it lasts
$(W + b L k_\textrm{KV}) / \beta$ and yields $b$ tokens, so that

$$
E_\textrm{tok} \\;=\\; \frac{\bar P}{\beta}
\left(\frac{W}{b} + L k_\textrm{KV}\right).
$$

<p align="right">(22.8.4)</p>

<a id="eq_lm_hw_decode_energy" name="eq_lm_hw_decode_energy"></a>

The sequences of a batch share one read of the weights, and the first term
falls as $1/b$. Each sequence reads its own cache, and the second term is a
floor that no batch lowers. The two are equal at
$b = W / (L k_\textrm{KV})$, which we call the *crossover batch*. (The
output prints it as a knee. We keep that word for the bend of the power
curve.) For Qwen3-0.6B, with 1.19 GB of weights and 114,688 bytes of cache
per token, the crossover batch lies near 20 sequences at 512 tokens of
context and near 5 at 2,048.

The cell measures the curve. It runs Qwen3-0.6B with random weights, which
take a GPU as long as trained ones ([Section 22.3](#sec_lm_workload_hardware)), at
batches from 1 to 128 and at both contexts. Each point is a five-second
window of steps replayed from a CUDA graph, so that no Python runs between
the kernels. One point is missing: 128 sequences of 2,048 tokens would need
30 GB of cache on a card with 24 GB. What should the curve look like on the
logarithmic axes of the plot? The formula is a sum, so its slope lies
between $-1$ and 0 everywhere: expect it steep to the left of each crossover
batch and shallow to its right. Expect also that the power changes far less
than the rate.

<a id="energy-cost-decode-energy" name="energy-cost-decode-energy"></a>

```python
%%tab pytorch
specs = d2l.chip_specs()
chip = specs.loc['RTX 4090']
cfg_06b = d2l.hw_config('Qwen/Qwen3-0.6B')
e = d2l.decode_energy(cfg_06b, batches=2**np.arange(0, 8), L=(512, 2048))
sm = d2l.ServingModel(cfg_06b, chip)
for L in (512, 2048):
    knee = sm.weight_bytes() / (L * sm.kv_bytes_per_token())  # W = b L k_KV
    s = d2l.decode_slopes(e[e.L == L], knee)
    print(f'L = {L:,}: knee at b = {knee:.0f}; d log(J/token) / d log b '
          f'{s.below:.2f} below, {s.above:.2f} above')
    assert s.below < s.above  # E2: the curve flattens past the knee
g = e[e.L == 512].set_index('b')
assert g.power_w[64] / g.power_w[1] < 2  # E2: power less than doubles
assert g.tokens_per_s[64] / g.tokens_per_s[1] > 10  # E2: tokens/s x10+
assert np.allclose(e.j_per_token_counter, e.j_per_token, rtol=0.05)
```

At 512 tokens of context a token takes 0.67 J for a single user and 0.036 J
in a batch of 64, a nineteenth. The token rate rose 27-fold while the power
rose from 190 to 270 W, a factor of 1.4. Of all results in this section this
one matters most, and it has nothing to do with the choice of chip. The same
card, the same model and the same settings differ by more than an order of
magnitude in joules per token, depending only on how many users share a
step. For a sense of scale, a million tokens at batch one take 0.67 MJ,
enough to bring two liters of water from 20 °C to the boil. In a batch of 64
the same million tokens warm the water by four degrees.

The slopes are close to those of the formula. Averaged over the measured
batches on either side of a crossover batch, [Eq. 22.8.4](#eq_lm_hw_decode_energy)
gives exponents of $-0.7$ to $-0.8$ to the left and of about $-0.2$ to the
right. We measure $-0.84$ at 512 tokens and $-0.82$ at 2,048 to the left,
and $-0.32$ and $-0.22$ to the right. In the plot the dotted lines mark the
two crossover batches and the dashed curves the power. The longer context
flattens earlier and at a higher level, since each of its sequences reads
four times the cache.

The level is another matter. At batch one the formula accounts for about two
fifths of the measured 0.67 J, because the step of this small model is more
than a read of its weights, as we saw under the locks. A fixed cost per
step, whatever its origin, is shared among the batch as the weights are, and
so the shape survives. Note also what did not happen. The curve does not
flatten because the arithmetic units fill up. For this small model that
could occur only below about 60 tokens of context (the critical context of
[Section 22.3](#sec_lm_workload_hardware)), so at our contexts its decode never
becomes bound by arithmetic, at any batch.

#### Energy of a Training Token <a id="energy-of-a-training-token" name="energy-of-a-training-token"></a>

Training has no batch-one problem. A training step is made as large as
memory allows, and the question is which part of the chip's peak rate it
uses. Let a model need $F_\textrm{tok}$ FLOPs per token, about $6N$ for $N$
matrix parameters plus a term for attention ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)). A
card that achieves the fraction MFU of its peak rate $P_\textrm{peak}$, the
*model FLOPs utilization* of [Section 22.3](#sec_lm_workload_hardware), trains
$\textrm{MFU} \cdot P_\textrm{peak} / F_\textrm{tok}$ tokens per second, and
by [Eq. 22.8.3](#eq_lm_hw_energy_token)

$$
E_\textrm{tok} \\;=\\; \frac{\bar P\\, F_\textrm{tok}}
{\textrm{MFU} \cdot P_\textrm{peak}} .
$$

For a given model and chip, the mean power and the MFU are all that a job
can change.

Does a real training step reach the power limit, as the matrix product did,
and does the size of a step change the energy of a token? The cell trains
the reference model, with random weights, on one card. It computes in bf16
and runs its step eagerly, on micro-batches of two sequences of 4,096
tokens: once with a single micro-batch per step, which is 8,192 tokens, and
once with four, which is 32,768. The MFU in the table counts causal
attention at half and refers to the datasheet peak of 165 TFLOP/s. The
previous chapter prints its MFU with the full attention term, so the two
must not be compared without conversion.

<a id="energy-cost-train-energy" name="energy-cost-train-energy"></a>

```python
%%tab pytorch
R = d2l.r2_config('r2').arch
tr = d2l.train_energy(R, tokens_per_step=(8192, 32768), micro_batch=2)
assert np.allclose(tr.j_per_token_counter, tr.power_w / tr.tokens_per_s,
                   rtol=0.05)  # E3: the counter's J/token is W / (tokens/s)
```

The answer to both questions is no. The card trains about 51,000 tokens per
second at about 365 W, which is 7 mJ per token, however the step is
accumulated, at an MFU of 0.36. A million training tokens of this model take
7 kJ, about two watt-hours. The draw is well below the limit of 450 W. A
real training step is not one large matrix product, and this one never meets
the limiter, which is why a cap of 375 W changed nothing in the table of
caps. The energy counter agrees with the trace to within 0.1%, so the
one-second averaging of the reading does no harm over a steady window.

It is instructive to convert these numbers into joules per FLOP. At 365 W
and 0.36 of 165 TFLOP/s, the whole board, memory and fans included, spends
about 6 pJ on each useful FLOP. The matrix product at the limit, 448 W for
roughly the 160 TFLOP/s measured in [Section 22.1](#sec_lm_accelerator_design),
comes to about 3 pJ. The energy ladder of [Figure: Energy per operation in a 45 nm process](19_chapter_computational-performance.md#fig_energy_ladder) listed
3.7 pJ for a single fp32 multiplication in a 45 nm process. A whole board
now spends on a FLOP about what one bare multiplier spent then. The training
step spends twice that, because it draws four fifths of the power and
delivers little more than a third of the FLOPs.

#### Power beyond the Chip <a id="power-beyond-the-chip" name="power-beyond-the-chip"></a>

A watt delivered to a chip is more than a watt at the meter. Cooling and
power conversion take their share, and the ratio of the total power of a
facility to the power of its computing equipment is called its *power usage
effectiveness* (PUE) (Barroso et al., 2019). Our price
table below assumes 1.54, the average of an industry survey, so an energy
bill is the energy of the computing equipment times about one and a half.

A second effect exists only at scale. Synchronous training makes every chip
of a job do the same thing at the same time. All compute, then all wait for
a collective ([Section 22.7](#sec_lm_collectives)), and now and then all stop for a
checkpoint. A waiting chip draws far less than a computing one: our card
moved between 64 and 448 W. When tens of thousands of chips move together,
the draw of a whole site swings in the rhythm of the training step. The
report on Llama 3 names this among the operational difficulties of its
training (Grattafiori et al., 2024). A utility likes it even
less, because the rhythm can fall on a frequency to which the equipment of
the grid is sensitive, and damage it
(Choukse et al., 2025). Each remedy gives something up.
Software can keep waiting chips busy with filler work, which wastes energy.
A GPU can be told to hold a floor under its draw and to change its draw only
gradually, which wastes energy as well. Storage in the rack can absorb the
swing, which takes hardware.

A related waste goes by the name of *energy bloat*
(Chung et al., 2024). A step lasts as long as its slowest chain of
computations, which is called its critical path. A stage of a pipeline that
finishes early does nothing but wait, and so do the
other chips of a job while one of them straggles. Such a computation could
have run at a lower clock and arrived just in time, with less energy and no
loss of time. The clock lock that served so poorly as one setting for a
whole machine has its use here, applied to the computations that have slack.

Emissions, finally, are energy times the carbon intensity of the electricity
that supplied it. This intensity differs by a factor of five to ten between
places, even within one country
(Patterson et al., 2021), and it changes with the hour as well.
Where and when a job runs can therefore matter more for its emissions than
how efficiently it runs.

### Cost per Token <a id="subsec_lm_hw_cost" name="subsec_lm_hw_cost"></a>

The price of a token is the same division with dollars in the numerator, and
the numerator needs prices. Prices are the most perishable numbers in this
book. We therefore keep every dollar figure out of the text and in a table,
in which each row is either a *quote*, read from a page on a given day, or
an *assumption*, and the cell prints the age of each row in days. By the
time you read this the quotes will be stale. Replace them and run the
section again, since the formulas will not have aged. How the rental market
works is described in [Section 39.3](37_chapter_appendix-tools-for-deep-learning.md#sec_cloud_instances), with a snapshot of
prices by provider in [Table: GPU rental snapshot, on-demand, per GPU (November 2026)](37_chapter_appendix-tools-for-deep-learning.md#tab_cloud_prices), and what to consider when
buying a machine in [Section 39.4](37_chapter_appendix-tools-for-deep-learning.md#sec_hardware_buyers).

<a id="energy-cost-prices" name="energy-cost-prices"></a>

```python
%%tab pytorch
prices = d2l.hw_prices()
```

A rent is the median over the providers whose number stands in parentheses.
The rent of the RTX 4090 is that of a marketplace, on which owners of
consumer cards offer them by the hour. Five rows are assumptions: the price
of a four-card server like the box, the cost of operating a chip in such a
box and in a data center, the PUE, and the life over which a purchase is
written off, 35,040 hours or four years. Whatever we conclude from an
assumption is conditional on it, and we say so each time.

Now the division. A GPU-second costs $c_s$ dollars, the price of a GPU-hour
divided by 3,600. In that second a chip trains
$\textrm{MFU} \cdot P_\textrm{peak} / F_\textrm{tok}$ tokens, provided that
every second advances the model. On a large cluster not every second does.
Checkpoints, restarts and work that is repeated after a failure take their
share, and the fraction of the paid wall time that advances the model is
called the *goodput* $g$. A million tokens therefore cost

$$
c_\textrm{train} \\;=\\; 10^6\\, \frac{c_s\\, F_\textrm{tok}}
{\textrm{MFU} \cdot g \cdot P_\textrm{peak}} .
$$

<p align="right">(22.8.5)</p>

<a id="eq_lm_hw_cost_train" name="eq_lm_hw_cost_train"></a>

Serving needs no count of FLOPs, since [Section 22.3](#sec_lm_workload_hardware)
measured token rates directly. Let a GPU produce $T_\textrm{gpu}$ tokens per
second at its operating point, and let it serve during a fraction $u$ of the
hours that are paid for, its *utilization*. Note the change of meaning: in
[The Throughput-Interactivity Frontier](#subsec_lm_hw_frontier) $u$ was the rate at which one user sees
tokens, and from here on it is the utilization, as the code and the outputs
of this section write it. Then

$$
c_\textrm{serve} \\;=\\; 10^6\\, \frac{c_s}{T_\textrm{gpu}\\, u} .
$$

<p align="right">(22.8.6)</p>

<a id="eq_lm_hw_cost_serve" name="eq_lm_hw_cost_serve"></a>

MFU, $g$ and $u$ each measure a share of what was paid for that did useful
work: of the arithmetic, of the wall time and of the hours. The price of a
token is inversely proportional to each of them.

<a id="energy-cost-cost-defs" name="energy-cost-cost-defs"></a>

```python
%%tab pytorch
#@save
def cost_per_mtok_train(price_gpu_h, flops_per_token, p_peak, mfu,
                        goodput=1.0):
    """Dollars per million training tokens: a GPU-second costs
    price_gpu_h / 3600 and trains mfu * goodput * p_peak / flops_per_token
    tokens."""
    return 1e6 * price_gpu_h / 3600 * flops_per_token / (
        mfu * goodput * p_peak)

def cost_per_mtok_serve(price_gpu_h, tps_per_gpu, utilization=1.0):  #@save
    """Dollars per million served tokens at tps_per_gpu tokens/s while the
    GPU serves a fraction utilization of the hours it is paid for."""
    return 1e6 * price_gpu_h / 3600 / (tps_per_gpu * utilization)
```

#### Cost of Training <a id="cost-of-training" name="cost-of-training"></a>

Let us check [Eq. 22.8.5](#eq_lm_hw_cost_train) against arithmetic that we know.
[Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws) estimated a training run at $6ND$ FLOPs for a
model with $N$ parameters and $D$ tokens. With $F_\textrm{tok} = 6N$, a
goodput of one and a price of one unit per GPU-hour, the formula counts
GPU-hours.

<a id="energy-cost-six-nd" name="energy-cost-six-nd"></a>

```python
%%tab pytorch
N, D, P_h100 = 1e9, 1e12, specs.loc['H100 SXM'].p16_tflops * 1e12
gpu_h = d2l.cost_per_mtok_train(1.0, 6 * N, P_h100, 0.4) * D / 1e6  # $1/h
print(f'6 N D at N = 1e9, D = 1e12, MFU 0.4, H100: {gpu_h:,.0f} GPU-hours')
```

A model with a billion parameters, trained on a trillion tokens at an MFU of
0.4, takes about 4,200 hours of an H100, whose quoted bf16 peak is 989
TFLOP/s. That is one card for half a year, or a hundred cards for less than
two days. It is a good habit to compute the GPU-hours first and the dollars
second. The hours follow from the model and the chip, and the dollars from a
price that changes every month.

The next table applies the formula to two models. Each chip enters at the
median of its rents and each MFU with its source, and the goodput is a
stated 0.9. Read the source column before the dollar column.
<!-- campaign: lm-mfu-table-v1 -->

<a id="energy-cost-train-cost" name="energy-cost-train-cost"></a>

```python
%%tab pytorch
g, g_source = d2l.training_goodput(stated=0.9)
mfu = d2l.training_mfu()
cfgs = {'reference': R, 'Qwen3-8B': d2l.hw_config('Qwen/Qwen3-8B')}
mfu['$/M tok'] = [d2l.cost_per_mtok_train(
    d2l.rent_per_hour(prices, r.chip),
    d2l.flops_per_token(cfgs[r.model], T=r.T, causal_half=True),
    specs.loc[r.chip].p16_tflops * 1e12, r.mfu, goodput=g)
    for r in mfu.itertuples()]
d2l.show_table(mfu.drop(columns='T'), digits={'mfu': 2}, width=79)
print(f'goodput g = {g:.2f} ({g_source})')
```

The five rows are of three kinds, and they do not merit the same trust. The
first row is measured: the reference model on the four cards of the box,
with the MFU of the previous chapter's run converted to the convention of
this section. Its 0.43 is higher than the 0.36 of the single card above.
This does not mean that four cards are more efficient than one, since more
cards add communication and nothing that speeds a card up. The two runs
differ in their step: the single card ran it eagerly on micro-batches of
two, whereas the previous chapter's run compiles its step and uses
micro-batches of four, the largest that fit a card. We did not separate the
two effects. What the pair of numbers does show is that an MFU belongs to a
step configuration as much as to a model and a chip.

The second row cannot be had at any price, because the training state of
Qwen3-8B does not fit a card with 24 GB. Its MFU of 0.71 comes from the
truncated models of [Section 22.3](#sec_lm_workload_hardware), extended to the full
depth for a step of two sequences. (For a step of one sequence that section
estimated about two thirds. The larger step takes a little less time per
token.) The 0.71 is an upper bound, since a single card spends nothing on
communication. The row shows what the arithmetic of a consumer card would
cost if memory were no object: about a quarter of what the row of the H100
shows. The row is no offer, since the run cannot happen. It tells us what
one rents with a data-center chip, namely the memory that holds the training
state and the links that divide it among chips. Its arithmetic alone could
be had for less.

The last three rows are conditional. No data-center chip was measured for
this book, and the MFU of these rows is a stated 0.4, about what the report
on Llama 3 gives for its training on H100s
(Grattafiori et al., 2024). Under this assumption, and
everything in these rows depends on it, the chip with the highest rent has
the lowest cost per token. From the A100 to the B200 the rent grows about
threefold and the peak rate sevenfold, and the cost of a token falls to less
than half. Chips should be compared by the price of the FLOPs that they
deliver, and not by their price per hour. Whether a B200 reaches the MFU of
an A100 on the same model is another matter, and [Section 22.6](#sec_lm_networks)
gave a reason for doubt: a faster chip makes its own links look slower.

#### Cost of Serving <a id="cost-of-serving" name="cost-of-serving"></a>

For serving we take three points of the frontier that
[The Throughput-Interactivity Frontier](#subsec_lm_hw_frontier) measured for Qwen3-8B on one card of the box
at 2,048 tokens of context: batches of 1, 4 and 16. There the cost of a
million tokens was a number of GPU-seconds, and a rent turns it into
dollars. The card enters at its marketplace rent and at a utilization of one
half, which is our assumption. Prefill is billed separately, per token of
prompt, from the measured time to prefill a prompt of 2,048 tokens. Expect
the batch to act on the price as it acted on the energy.

<a id="energy-cost-serve-cost" name="energy-cost-serve-cost"></a>

```python
%%tab pytorch
grid = d2l.hw_box_log('box-workloads', 'grid-box')
price, u = d2l.rent_per_hour(prices, 'RTX 4090'), 0.5  # u: busy half the time
points = d2l.frontier_points(grid, 'Qwen/Qwen3-8B', L=2048, batches=(1, 4, 16))
points['$/M tok'] = [d2l.cost_per_mtok_serve(price, T_gpu, u)
                     for T_gpu in points.gpu_tps]
d2l.show_table(points, digits={'user_tps': 0, 'gpu_tps': 0, '$/M tok': 2},
               headers={'user_tps': 'tok/s per user',
                        'gpu_tps': 'tok/s per GPU'}, width=79)
n, h = 2048, 0.5  # prompt tokens, prefix-cache hit rate
t_prefill = d2l.prefill_seconds(grid, 'Qwen/Qwen3-8B', n)
C_prefill = d2l.cost_per_mtok_serve(price, n / t_prefill, u)
print(f'prefill of {n:,}-token prompts: ${C_prefill:.3f} per M tokens, '
      f'${(1 - h) * C_prefill:.3f} at {h:.0%} cache hits')
```

From batch 1 to batch 16 the price of a generated token falls to about a
twelfth, while each user's stream slows from 52 to 38 tokens per second, by
about a quarter. (These are measured points. The fitted line of
[The Throughput-Interactivity Frontier](#subsec_lm_hw_frontier), which lies a few percent off them at either
end, put the slowdown at a fifth.) This is the energy result again, now in
dollars, and the advice is the same: fill the batch as far as the promised
latency allows. On this card memory ends the descent before latency does,
since 17 such sequences fill its 24 GB
([Section 22.3](#sec_lm_workload_hardware)). The sixteen users of our opening were
nearly all that it could hold.

The utilization enters as bluntly as the batch does. A GPU that serves
during half of its paid hours doubles the price of every token, and a fleet
that is sized for the peak of the day stands idle for much of the night.

The last line prices the prompt. A token of prompt costs less than a
hundredth of a generated token at batch one and about a fifteenth of one at
batch 16, because prefill is compute-bound and takes its 2,048 tokens
through the weights in a single pass. This asymmetry is one reason why
providers list separate prices for input and for output tokens. A prefix
that is found in a cache need not be prefilled at all, so a cache that holds
the prefix of every second prompt, the hit rate `h` of the cell, removes
half of the prefill cost. We count the loading of a cached prefix as costing
nothing here. That is nearly true of a cache that waits in host memory:
[Cached Prefixes](#subsec_lm_hw_kv_reuse) found that it loads more than ten times
faster than the prefill runs.

The same division prices any design. [Section 22.1](#sec_lm_accelerator_design)
described chips that hold the weights of a model in their own SRAM, spread
over $N_c$ chips through which a token passes in turn, and counted
$N_c\\, t_\textrm{stage}$ chip-seconds per token for them. Multiplied by the
price of a chip-second this is the cost of a token, provided that every one
of the $N_c$ chips always has a token to work on. An exercise works out what
an idle pipeline costs.

#### Owning and Renting <a id="owning-and-renting" name="owning-and-renting"></a>

Should one buy the chip? An owned chip costs money in every hour of its
life, used or not: its purchase price spread over its life, its electricity
at the meter, and its operation. Per hour this is

$$
h_\textrm{own} \\;=\\; \frac{\textrm{purchase price}}{\textrm{life}}
\\;+\\; \textrm{power} \times \textrm{PUE} \times \textrm{electricity price}
\\;+\\; \textrm{operations} .
$$

A rented chip costs its rent $r$ in every hour in which it is used, and
nothing otherwise. If the owned chip is used during a fraction $u$ of its
hours, an hour of work on it costs $h_\textrm{own} / u$. Owning is the
cheaper choice when this is less than $r$, which is the case above the
*break-even utilization*

$$
u^\ast \\;=\\; \frac{h_\textrm{own}}{r} .
$$

<p align="right">(22.8.7)</p>

<a id="eq_lm_hw_break_even" name="eq_lm_hw_break_even"></a>

<a id="energy-cost-owned-def" name="energy-cost-owned-def"></a>

```python
%%tab pytorch
#@save
def owned_vs_rented(capex, life_h, power_kw, pue, elec_per_kwh, ops_per_h,
                    rent_per_h):
    """Owning costs h_own per hour, used or not (capex over its life, power
    at the wall, operations); renting costs rent_per_h per used hour. Owning
    is cheaper above the utilization u* = h_own / rent_per_h.
    owned_per_used_h is h_own, the cost of an owned hour of work at full
    use (h_own / u at utilization u)."""
    h_own = capex / life_h + power_kw * pue * elec_per_kwh + ops_per_h
    return dict(owned_per_used_h=h_own, u_star=h_own / rent_per_h)
```

The cell evaluates $u^\ast$ for two chips. One is a card of the box, at a
quarter of the assumed price of a four-card server, against its marketplace
rent. The other is an H100, at a quoted purchase price per GPU, which is the
midpoint of a wide range, against the median of its on-demand rents. The
calculation is deliberately simple, and three of its simplifications should
be named. It charges the rated power in every hour, used or not, although an
idle card draws a fraction of it, as our first table showed. It leaves out
the power of the host, whose processors, memory and fans draw a good part of
that of a server, and for the H100 the price of the host as well. And it
knows neither a resale value nor a cost of capital.

To see how far the answer can be trusted, the cell moves the inputs by up to
30%. The interval comes from 10,000 draws in which all seven inputs vary
independently and uniformly. The plot, called a tornado plot for its shape,
moves one input at a time, and its hatched bars are assumptions.

<a id="energy-cost-owned-rented" name="energy-cost-owned-rented"></a>

```python
%%tab pytorch
inputs = d2l.owned_inputs(prices, specs)  # the seven inputs per chip
for name, x in inputs.items():
    u_star = d2l.owned_vs_rented(**x)['u_star']
    lo, hi = d2l.u_star_interval(x, rel=0.3, draws=10_000, seed=0)
    print(f'{name}: u* = {u_star:.2f}, 90% of draws in {lo:.2f}-{hi:.2f}')
d2l.plot_tornado(inputs, rel=0.3)
```

An H100 bought at the table's price breaks even at a utilization of 0.24,
with 90% of the draws between 0.17 and 0.37. A card of the box breaks even
at 0.69, and its interval runs from 0.48 to 1.05. A value above one means
that owning never pays, however busy the card is. The two results have one
cause. By our rows the marketplace rents out an RTX 4090 at about one and a
half times what an owned hour of it costs, and on-demand providers rent out
an H100 at about four times. At marketplace rents a consumer card may not be
worth owning for its arithmetic alone, whereas a data-center card that is
busy for more than two fifths of its hours is cheaper to own than to rent on
demand, if the assumptions hold.

In both plots the rent leads. This is a property of the formula and tells us
nothing about the data: $u^\ast$ is inversely proportional to $r$, whereas each
of the other inputs moves only its own share of $h_\textrm{own}$. The order
of the remaining bars is data. For the card of the box the three inputs of
the electricity bill come next, ahead of the purchase. For the H100 the life
and the purchase price come next, and the electricity comes last. A consumer
card is cheap to buy and costly to feed, and for a data-center card it is
the other way round.

Several of the wide bars are hatched. The life of four years and, for the
box, the price of the server and a PUE that was surveyed in data centers are
assumptions, and a reader who knows better values should use them. One input
is missing from the plot because it is yours: the utilization itself.
Estimate how many hours of a week your chip would work before you buy it,
and then distrust the estimate. Most of us are optimists about our own
utilization.

A cost calculator can go wrong in two ways. It can divide the wrong
quantities, dollars per hour by FLOPs, say, where FLOPs per second were
meant. Or it can be off by a factor that carries no unit, and calculators of
this kind tend to fail by a factor of 3,600 or of a million, in the
conversion of hours or of tokens. A check of units catches the first kind of
mistake and not the second. The library runs the three functions once on
arguments that carry their units and prints what comes out.

<a id="energy-cost-units" name="energy-cost-units"></a>

```python
%%tab pytorch
d2l.check_cost_units()
```

The units are those that the formulas claim: dollars per token, which the
functions multiply by a million, dollars per hour, and a pure number for
$u^\ast$. For the factors without a unit the better test is a number that can
be checked by hand, such as the count of GPU-hours above.

Every dollar figure for a data-center chip in this section stands on two
numbers that we did not measure: the MFU that a model reaches when its work
is divided among many chips, and the fraction of the wall time that advances
it. On a single card the first is measured in a minute and the second is
close to one. What becomes of both when thousands of chips must agree on
every step is the subject of [Parallelism Beyond One Node](24_chapter_lm-06-parallelism.md#chap_lm_parallelism).

### Summary <a id="summary-8" name="summary-8"></a>

The energy of a token is the power of a chip divided by its token rate, and
its price is the price of a chip-hour divided by the tokens of that hour, so
how busy a chip is sets both before the choice of chip does. What a card
draws depends on its load, and under a heavy load the power limit chooses
the clock. On our card the least energy per FLOP lay at the knee of the
power curve and not where a cubic model put it. A power cap slows only the
loads that reach it and saves energy only on those, whereas a clock lock
slowed both of our loads, decode included. Batching matters most: between
batches of 1 and 64 the energy of a decoded token fell to a nineteenth.
Owning is cheaper than renting above the utilization $h_\textrm{own} / r$,
which by our dated rows is low for an H100 at on-demand rents and high and
uncertain for a consumer card. Every dollar figure for a data-center chip
rests on an assumed MFU and an assumed goodput.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. <a id="ex_lm_hw_energy-sram" name="ex_lm_hw_energy-sram"></a>**A pipeline of SRAM chips.** [Section 22.1](#sec_lm_accelerator_design) laid a
   model out on $N_c$ SRAM-only chips, through which a token passes in turn
   and spends a time $t_\textrm{stage}$ in each. Let every chip draw $p$
   watts whether or not it holds a token, and let a chip-second cost $c$
   dollars.
    1. With a single user, one token is in the pipeline at any time. Derive
       the energy and the price of a token.
    1. With a full pipeline every chip holds a token. Derive both again. By
       which factor do the two cases differ?
    1. Qwen3-8B occupied 90 such chips. How many concurrent streams does the
       design need to come within a factor of two of its best energy per
       token? Compare this with the 17 sequences of Qwen3-8B that fill an
       RTX 4090 at 2,048 tokens of context. Which of the two designs depends
       more on being busy?

1. <a id="ex_lm_hw_energy-lifetime" name="ex_lm_hw_energy-lifetime"></a>**Electricity against purchase.**
    1. Derive the price of electricity at which the energy that a chip draws
       at its rated power over its life costs as much as the chip itself.
       Count the energy at the meter, that is, multiplied by the PUE.
    1. Evaluate this price for the two chips of the tornado plot from the
       inputs that `d2l.owned_inputs(prices, specs)` returns. For which of
       them does the electricity row of the price table lie above it? Relate
       your answer to the order of the bars in the two plots.
    1. The calculation charges the rated power in every hour. Repeat it for
       a card of the box that decodes for one user all its life, with the
       power from the first table of this section. How does its break-even
       utilization change?

1. <a id="ex_lm_hw_energy-linear-term" name="ex_lm_hw_energy-linear-term"></a>**Power laws with a linear term.**
    1. Let $P(f) = P_s + a f + k f^3$. Show that the clock of least energy
       per unit of compute-bound work is still that of
       [Eq. 22.8.2](#eq_lm_hw_f_star), and say in words why the linear term cannot
       move it.
    1. Let the voltage be constant below a clock $f_v$, so that
       $P(f) = P_0 + a f$ there, and let the power follow $P_s + k f^3$
       above $f_v$. Under which condition on $P_s$, $k$ and $f_v$ is the
       least energy per unit of work at $f_v$?
    1. A step spends a time $t_m$ that does not depend on the clock and a
       time $w / f$ that does. Write its energy under
       [Eq. 22.8.1](#eq_lm_hw_power_model) and show that its energy-optimal clock
       lies below $f^\ast$. Where does the optimum go as $w \to 0$, and what
       stops a real chip from following it there?

1. <a id="ex_lm_hw_energy-own-card" name="ex_lm_hw_energy-own-card"></a>[code] **Your card at rest and at its limit.** Sample the power, the SM
   clock and the clock-event reasons of your GPU ten times per second with
   `nvidia-smi --query-gpu=power.draw,clocks.sm,clocks_event_reasons.active --format=csv -lms 100`,
   first while a process holds an open CUDA context and then while it
   multiplies two bf16 matrices with 8,192 rows and columns in a loop.
    1. Compare both draws with the power limit that `nvidia-smi -q -d POWER`
       reports. Does the product reach the limit, and which reason does the
       card give?
    1. Does your card report an average or an instantaneous power? Query
       `power.draw.instant` beside `power.draw` during the first second of
       the product to find out.
    1. Turn your samples into the list that `d2l.energy_per_token` expects,
       compute the energy per FLOP of the product, and compare it with the 3
       pJ of our card.

1. <a id="ex_lm_hw_energy-tables" name="ex_lm_hw_energy-tables"></a>**Energy from the two tables.** For every row of the table of locks and
   of the table of caps, multiply the power of the training step by its
   time.
    1. At which lock and at which cap is the energy of a step least? Do the
       two minima agree in their clock and in their energy?
    1. A job rents the card by the hour and pays for its electricity in
       addition. Write the cost of a training step as a function of the
       rent, the price of electricity, the PUE, the power and the time. With
       the rows of the price table, does a cap of 225 W lower or raise the
       cost of a step? At which ratio of the hourly electricity cost to the
       rent does the answer change?
    1. Answer the previous part for the owner of the card, for whom the
       hour is paid whether the card works or not.

1. <a id="ex_lm_hw_energy-swing" name="ex_lm_hw_energy-swing"></a>[code] **The power swing of a synchronous loop.** Write a loop that
   alternates 100 ms of training steps with 100 ms of sleep, the sleep
   standing in for the wait on a collective, and sample the power 100 times
   per second with `-lms 10`. The sensor may update less often than you
   sample it; report the rate that you observe.
    1. What is the amplitude of the swing in `power.draw.instant`, and how
       much of it does the one-second average `power.draw` show?
    1. Fill the sleep with a matrix product whose result is thrown away.
       Which share of the sleep must the filler work occupy to keep the
       swing below 50 W, and by how much does it raise the energy per
       training token?
    1. A site runs 10,000 such cards in step. State the swing of the site
       for your loop with and without the filler work. What would storage in
       the rack have to know about the job in order to absorb the swing
       instead?

1. <a id="ex_lm_hw_energy-conventions" name="ex_lm_hw_energy-conventions"></a>**MFU, FLOPs and conventions.**
    1. Show that $c_\textrm{train}$ depends on the model only through its
       measured token rate when the MFU and $F_\textrm{tok}$ are computed
       with the same count of FLOPs. Why does
       [Eq. 22.8.5](#eq_lm_hw_cost_train) go through the MFU at all?
    1. An MFU that was computed with the full attention term is inserted
       into [Eq. 22.8.5](#eq_lm_hw_cost_train) together with an $F_\textrm{tok}$
       that counts causal attention at half. For the reference model `R` of
       this section, compute `d2l.flops_per_token(R, T=R.T)` with and
       without `causal_half=True` and state the factor by which the cost
       comes out wrong.
    1. Check the units of both cost formulas by hand. Then name a mistake in
       a cost calculator that a check of units such as
       `d2l.check_cost_units()` cannot catch.

1. <a id="ex_lm_hw_energy-request" name="ex_lm_hw_energy-request"></a>**The price of a request.** A request has $n$ tokens of prompt, of which
   a fraction $q$ is found in a prefix cache, and generates $m$ tokens.
    1. Write its price at batch $b$ from the serving table and the prefill
       line of this section.
    1. At batch 16 and without a cache, at which ratio $n / m$ does the
       prompt cost as much as the answer? What does a hit rate of 0.9 do to
       this ratio?
    1. An agent sends 50 requests in one session, each with the whole
       history as its prompt and a short answer. Which of the two prices
       dominates its bill, and which measure of this section lowers the bill
       most?

1. <a id="ex_lm_hw_energy-sweep" name="ex_lm_hw_energy-sweep"></a>[code] **A sweep of your own.** This exercise needs the right to lock
   clocks on a card that nobody else uses.
    1. Run `d2l.hw_clock_sweep` with the workload `'matmul-8192'` over the
       clocks that your card supports, fit the result with `d2l.dvfs_fit`
       and plot it with `d2l.plot_dvfs`. Does the power curve of your card
       have a knee, and is the least energy per FLOP at the knee or at
       $f^\ast$?
    1. At three of the locks, time a decode step for one user of the largest
       model whose weights fit your card, and record its power. By how much
       does it slow, compared with the matrix product? Does the result agree
       with our expectation for a step that is mostly a read of the weights?
       Does the lock lower the energy of a decoded token, which no cap above
       the draw of this step can do?
    1. From your measurements, choose a power cap for a card that trains at
       night and serves single users by day, and justify it.
