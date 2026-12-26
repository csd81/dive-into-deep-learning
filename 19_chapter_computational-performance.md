# Computational Performance <a id="chap_performance" name="chap_performance"></a>

## Table of Contents

- [The Performance Model](#sec_perf_model)
  - [Arithmetic Intensity and the Roofline](#subsec_perf-counting)
    - [Counting FLOPs and Bytes](#counting-flops-and-bytes)
    - [The Roofline Model](#the-roofline-model)
    - [The Ridge Point](#the-ridge-point)
  - [Timing GPU Code](#subsec_perf-measuring)
    - [Synchronization Points](#synchronization-points)
    - [A Benchmark Helper](#a-benchmark-helper)
  - [Three Regimes](#subsec_perf-regimes)
    - [The Bandwidth Roof and the Compute Roof](#subsec_perf-roofline-test)
    - [Elementwise Operations](#elementwise-operations)
    - [Matrix Products across Sizes](#subsec_perf-sweep)
    - [Diagnosis and Fixes](#diagnosis-and-fixes)
  - [Profiling a Training Step](#subsec_perf-profiler)
    - [Predicting the Step](#predicting-the-step)
    - [Reading the Profile](#reading-the-profile)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Hardware](#sec_hardware)
  - [The Memory Hierarchy](#subsec_hw-bytes)
    - [Bandwidth and Latency](#bandwidth-and-latency)
  - [Compute and Memory Bandwidth](#subsec_hw-shoreline)
    - [Area and Perimeter](#area-and-perimeter)
    - [Generational Trends](#generational-trends)
    - [Energy per Operation](#subsec_hw-energy)
  - [The GPU](#subsec_hw-gpu)
    - [Streaming Multiprocessors](#streaming-multiprocessors)
    - [Tensor Cores and Number Formats](#tensor-cores-and-number-formats)
    - [Accelerator Specifications](#accelerator-specifications)
  - [Data Paths outside the GPU](#data-paths-outside-the-gpu)
    - [The Host](#subsec_hw-cpu)
    - [Links between GPUs](#subsec_hw-interconnects)
  - [Workloads on the Roofline](#subsec_hw-two-workloads)
    - [Single-Stream and Batched Decoding](#single-stream-and-batched-decoding)
    - [Rules of Thumb](#rules-of-thumb)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Computation Graphs and Compilation](#sec_compilation)
  - [Graph Capture](#subsec_comp-capture)
    - [Computation Graphs](#subsec_comp-graph)
    - [Tracing](#tracing)
    - [Branches on Values](#branches-on-values)
    - [Shapes and Recompilation](#shapes-and-recompilation)
  - [Operation Fusion](#subsec_comp-fusion)
    - [Counting Memory Traffic](#counting-memory-traffic)
    - [Fusion Patterns](#fusion-patterns)
  - [Compiling a Training Step](#subsec_comp-wholestep)
  - [Kernel Replay](#subsec_comp-overhead)
  - [Limits of Compilation](#subsec_comp-hurts)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Memory and Precision](#sec_memory_precision)
  - [Memory of a Training Step](#subsec_mp-anatomy)
    - [Memory per Parameter](#memory-per-parameter)
    - [Memory per Token](#memory-per-token)
    - [The Memory Budget](#the-memory-budget)
    - [Measured Peak Memory](#subsec_mp-measuring)
  - [Mixed Precision](#subsec_mp-mixed)
  - [Activation Checkpointing](#subsec_mp-checkpointing)
  - [Gradient Accumulation](#subsec_mp-accumulation)
  - [Choosing a Memory Technique](#subsec_mp-ladder)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Multi-GPU from First Principles](#sec_multi_gpu)
  - [Three Ways to Split](#subsec_mg-splitting)
  - [Data Parallelism by Hand](#subsec_mg-byhand)
    - [The Model and the Data](#the-model-and-the-data)
    - [Broadcast and Allreduce](#broadcast-and-allreduce)
    - [The Data-Parallel Step](#the-data-parallel-step)
    - [A One-Step Check](#a-one-step-check)
  - [Ring Allreduce](#subsec_mg-ring)
  - [Communication Cost and Scaling](#subsec_mg-accounting)
    - [A Cost Model for One Step](#a-cost-model-for-one-step)
    - [Latency and Bandwidth of the Allreduce](#latency-and-bandwidth-of-the-allreduce)
    - [LeNet on One and Two GPUs](#lenet-on-one-and-two-gpus)
    - [Strong and Weak Scaling, and Larger Minibatches](#strong-and-weak-scaling-and-larger-minibatches)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Data Parallelism in Practice](#sec_multi_gpu_concise)
  - [Production Data Parallelism](#subsec_mgp-production)
    - [The Execution Model](#the-execution-model)
    - [Overlapping Communication with the Backward Pass](#overlapping-communication-with-the-backward-pass)
    - [The Training Step](#the-training-step)
    - [A One-Step Check](#a-one-step-check-2)
  - [Scaling on Four GPUs](#subsec_mgp-scaling)
    - [Assumptions of the Bucket Model](#assumptions-of-the-bucket-model)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Sharding the Training State](#sec_sharding)
  - [Partitioning the Optimizer State, Gradients, and Weights](#subsec_mgp-fsdp)
  - [Memory and Communication](#memory-and-communication)
  - [Sharded Training on Two GPUs](#sharded-training-on-two-gpus)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Case Study: Optimizing a Transformer](#sec_fast_transformer)
  - [Experimental Setup](#subsec_ft-subject)
    - [Model and Data](#model-and-data)
    - [Throughput Measurement](#throughput-measurement)
  - [A Single GPU](#subsec_ft-rungs)
    - [Baseline](#subsec_ft-baseline)
    - [Host Overhead and Small Kernels](#host-overhead-and-small-kernels)
    - [Reduced Precision](#subsec_ft-precision)
    - [Larger Minibatches](#larger-minibatches)
    - [Activation Checkpointing](#activation-checkpointing)
  - [Data Parallelism](#subsec_ft-dp)
    - [Predicted Speedup](#predicted-speedup)
    - [Measured Speedup](#measured-speedup)
  - [Results](#subsec_ft-waterfall)
    - [Cumulative Comparison](#cumulative-comparison)
    - [Training Check](#training-check)
    - [Account of the Final Step](#subsec_ft-account)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)
- [Further Reading](#sec_performance-further-reading)
  - [Measuring and Modeling](#measuring-and-modeling)
    - [Finer Performance Models](#finer-performance-models)
    - [Device Timers and System Profilers](#device-timers-and-system-profilers)
    - [The Input Pipeline](#the-input-pipeline)
    - [Utilization and Time to a Target Loss](#utilization-and-time-to-a-target-loss)
  - [Hardware and Number Formats](#hardware-and-number-formats)
    - [Other Accelerators](#other-accelerators)
    - [Unified Memory](#unified-memory)
    - [Block-Scaled Formats in Detail](#block-scaled-formats-in-detail)
  - [Compilers and Kernels](#compilers-and-kernels)
    - [Writing Fused Kernels](#writing-fused-kernels)
    - [Compile Time at Scale](#compile-time-at-scale)
    - [Kernel Replay in Training](#kernel-replay-in-training)
    - [Exporting and Earlier Graph Designs](#exporting-and-earlier-graph-designs)
  - [Memory](#memory)
    - [Smaller Optimizer State](#smaller-optimizer-state)
    - [Offloading to Host Memory and Disk](#offloading-to-host-memory-and-disk)
    - [Choosing What to Recompute](#choosing-what-to-recompute)
    - [Fragmentation and Preallocation](#fragmentation-and-preallocation)
  - [Communication and Scale](#communication-and-scale)
    - [Collective Algorithms beyond the Ring](#collective-algorithms-beyond-the-ring)
    - [Parameter Servers and Asynchronous Updates](#parameter-servers-and-asynchronous-updates)
    - [Parallelism Interfaces and Beyond One Machine](#parallelism-interfaces-and-beyond-one-machine)

Until now we have trained every model by writing the network, starting the
training loop, and waiting, taking step time and memory as given. That stops
working when a run takes days, a model does not fit on the card, or a second
GPU makes training slower. Consider the GPT of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt), made twice
as wide to give the GPU more work. Dividing the arithmetic of one training
step by the GPU's peak rate gives the shortest time the step could take, yet
the measured step takes several times longer. Where does the rest of the time
go?

Computer architects met this question long before deep learning did. By the
1990s processors had outpaced their memory so far that many programs spent
most of their time waiting for data. In 2009 Williams, Waterman, and
Patterson summarized the consequence in the *roofline* model
(Williams et al., 2009): a program runs no faster than its
arithmetic units allow, and no faster than memory can deliver the bytes it
needs. A GPU driven from Python adds a third limit, the host cost of issuing
each operation. Which of the three holds a step back decides which change
speeds it up. This view explains choices made in earlier chapters, such as
large minibatches and 16-bit numbers ([Section 5.5](10_chapter_builders-guide.md#sec_numerics)), and gives a
method: count the arithmetic and the bytes of a step, predict its time,
measure it, and explain the difference.

Everything rests on [Section 13.1](#sec_perf_model), which introduces *arithmetic
intensity* (the FLOPs an operation performs per byte it moves) and puts the
method to work. Hardware ([Section 13.2](#sec_hardware)) explains where peak
arithmetic and bandwidth come from. Compilation ([Section 13.3](#sec_compilation))
and the memory techniques of [Section 13.4](#sec_memory_precision) are the single-GPU
tools most practitioners use every day. Three sections then add GPUs: data
parallelism from first principles ([Section 13.5](#sec_multi_gpu)) and in practice
([Section 13.6](#sec_multi_gpu_concise)), followed by sharding the weights,
gradients, and optimizer state across cards ([Section 13.7](#sec_sharding)) so that
models larger than any single GPU can train. Finally, the case study
([Section 13.8](#sec_fast_transformer)) returns to the GPT above on one and four
GPUs and accounts for its step in milliseconds.

We assume you can time GPU code and read its peak memory
([Section 5.7](10_chapter_builders-guide.md#sec_use_gpu)), know bf16 and tf32 ([Section 5.5](10_chapter_builders-guide.md#sec_numerics)), and
have met the GPT and its key–value cache ([Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt),
[Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)). Every measurement comes from one host with four
RTX 4090 cards, PyTorch 2.11, and JAX 0.12. On your machine the times will
differ; the counts of FLOPs and bytes will not, nor will the method that
turns them into predictions.

## The Performance Model <a id="sec_perf_model" name="sec_perf_model"></a>

Every network we have trained so far spends most of its arithmetic in
matrix products, and we have implicitly assumed that a GPU computes them near
its peak rate. That assumption is often wrong. On the RTX 4090 that runs this
book's notebooks, a bf16 product of two $8192 \times 8192$ matrices runs
within a few percent of the 165 TFLOP/s hardware peak, whereas a
$256 \times 256$ product reaches less than two percent of it—same operation,
same chip, timed properly. A training step is a sequence of many operations,
some of them small. When most of them run at a fraction of peak, a faster GPU
or a second card changes little because the time goes to waiting rather than
computing.

Every operation on a GPU is limited by one of three resources: the arithmetic
units, the memory bandwidth that feeds them, or the fixed host cost of issuing
the operation from Python. Two paper counts—the FLOPs an operation performs
and the bytes it moves—decide between the first two. Adding one measured
constant, the host time $h$ to issue a call, lets us predict the third as
well. Our method throughout the chapter is to count FLOPs and bytes, predict
the time, measure it, and explain the difference.

<a id="performance-model-the-performance-model" name="performance-model-the-performance-model"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="performance-model-the-performance-model-1" name="performance-model-the-performance-model-1"></a>

```python
import os
import re
import time
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

In PyTorch, we also set the float32 matrix-multiplication precision to `'high'`
so that fp32 matrix products use the tf32 tensor cores:

<a id="performance-model-the-performance-model-2" name="performance-model-the-performance-model-2"></a>

```python
# Run fp32 matrix products on the tf32 tensor cores (PyTorch's default is
# full fp32). The bf16 products below are unaffected.
torch.set_float32_matmul_precision('high')
```

### Arithmetic Intensity and the Roofline <a id="subsec_perf-counting" name="subsec_perf-counting"></a>

Before timing anything, we can predict from an operation's shapes which
resource limits it. We used this idea briefly in
[Prefill vs. Decode on the Roofline](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-prefill-decode) to explain why prefill processes
tokens much faster than autoregressive decoding; here we develop it in full.

#### Counting FLOPs and Bytes <a id="counting-flops-and-bytes" name="counting-flops-and-bytes"></a>

Every tensor operation makes two demands on a GPU: it performs arithmetic,
counted in *floating-point operations* (FLOPs, one addition or multiplication
each), and it moves bytes between the GPU's main memory and its on-chip
processors.

The GPU has a separate budget for each. The main memory of the RTX 4090
delivers at most $\beta = 1.008 \times 10^{12}$ bytes/s (~1 TB/s). Its peak
arithmetic rate $P$ depends on the number format and unit: bf16 matrix
products on the tensor cores reach $P = 165 \times 10^{12}$ FLOP/s, while tf32
matrix products and standard fp32 arithmetic run at half that rate (82.6
TFLOP/s) at the rated 2.52 GHz boost clock. The rated clock is a nominal
value: a card runs a few percent faster or slower depending on its
temperature and power draw. We therefore treat a measured rate within about
5% of $P$, on either side, as being at the roof.

Which budget runs out first depends on their ratio, the *arithmetic intensity*

$$
I \\;=\\; \frac{\textrm{FLOPs performed}}{\textrm{bytes moved}}.
$$

Consider the matrix product $\mathbf{X}\mathbf{W}$ with
$\mathbf{X} \in \mathbb{R}^{B \times D}$ and
$\mathbf{W} \in \mathbb{R}^{D \times F}$, a linear layer applied to a batch
of $B$ rows. It performs $2BDF$ FLOPs (one multiply and one add per inner-product
term) and at best reads $\mathbf{X}$ and $\mathbf{W}$ once and writes the
output once ($BD + DF + BF$ numbers). With $b$ bytes per number, its
intensity is

$$
\begin{aligned}
\frac{2BDF}{b\\,(BD + DF + BF)}
&\\;=\\; \frac{2}{b}\left(\frac{1}{F} + \frac{1}{B} + \frac{1}{D}\right)^{-1} \\
&\\;\approx\\; \frac{2B}{b} \quad \textrm{for } B \ll D, F.
\end{aligned}
$$

<p align="right">(13.1.1)</p>

<a id="eq_matmul_intensity" name="eq_matmul_intensity"></a>

The middle expression shows that the smallest of $(B, D, F)$ governs the
intensity. When the batch size $B$ is much smaller than the layer dimensions,
intensity grows linearly with $B$ because every weight fetched from memory is
reused across all $B$ rows.

For a 1B-parameter GPT with width $D = F = 2048$ in bf16 ($b = 2$), a training
minibatch of 8 sequences of 1,024 tokens has $B = 8192$ rows, giving
$I \approx 910$ FLOP/byte by [Eq. 13.1.1](#eq_matmul_intensity) (limited by the
width $D$). During single-sequence autoregressive generation, $B = 1$ and
$I \approx 1$ FLOP/byte. The same layer spans nearly three orders of
magnitude in intensity between training and decoding. At the bottom end lies
an elementwise operation such as $y_i = x_i + 1$, which performs 1 FLOP per
$2b$ bytes moved ($I = 0.25$ FLOP/byte in bf16), regardless of tensor size.

#### The Roofline Model <a id="the-roofline-model" name="the-roofline-model"></a>

The *roofline model* (Williams et al., 2009) turns intensity
into an upper bound on throughput: an operation runs no faster than the
compute roof $P$ and no faster than memory supplies data at rate $I\beta$:

$$
\textrm{performance} \\;\leq\\; \min(P,\\; I \beta).
$$

<p align="right">(13.1.2)</p>

<a id="eq_roofline" name="eq_roofline"></a>

On log–log axes, the bound is a sloped bandwidth line meeting a flat compute
roof at the *ridge point* $I^\ast = P/\beta$ ([Figure: The roofline of the RTX 4090](#fig_roofline)). Below
$I^\ast$ an operation is *bandwidth-bound*: memory cannot keep the arithmetic
units fed, so extra arithmetic on data already on chip is free. Above $I^\ast$ it
is *compute-bound*: the arithmetic units are saturated, and moving fewer bytes
does not speed it up. Throughout this chapter, $\beta$ denotes main-memory
(DRAM) bandwidth; operands small enough to reside in the 72 MB on-chip L2
cache can exceed this roof.

![The roofline of the RTX 4090. Attainable throughput is the smaller of the compute roof $P$ and the arithmetic intensity times the memory bandwidth $\beta$. The points mark the examples of the text: $x + 1$ in bf16, a linear layer of width 2048 applied to one token, and the same layer applied to a minibatch of 8,192 tokens. The ridge point lies near 164 FLOP/byte.](img/mdl-perf-roofline.svg)

<a id="fig_roofline" name="fig_roofline"></a>

#### The Ridge Point <a id="the-ridge-point" name="the-ridge-point"></a>

For bf16 tensor-core products on the RTX 4090, the ridge point is
$I^\ast = 165.2 / 1.008 \approx 164$ FLOP/byte; for tf32 products ($P = 82.6$
TFLOP/s), it is $I^\ast \approx 82$ FLOP/byte. Modern data-center GPUs have even
higher ridge points (around 280–300 FLOP/byte) because tensor-core FLOP/s has
grown faster than HBM bandwidth. Only large matrix products clear these
thresholds; elementwise ops, normalizations, and single-token decoding all sit
far below the ridge.

For a square bf16 matrix product ($B = D = F = n$), $I = n / 3$, so the
roofline predicts that every product with $n \gtrsim 500$ is compute-bound.
Testing that prediction requires accurate GPU timing.

### Timing GPU Code <a id="subsec_perf-measuring" name="subsec_perf-measuring"></a>

Because GPU dispatch is asynchronous ([The Execution Queue](10_chapter_builders-guide.md#subsec_async_dispatch)), Python
queues kernels and moves on immediately. Reading a wall clock around a kernel
call without synchronization measures how long Python took to enqueue the
work, not how long the GPU took to execute it. Accurate timing warms up the
device, synchronizes before starting and stopping the clock, and averages over
many repeats, as `d2l.Benchmark` does.

#### Synchronization Points <a id="synchronization-points" name="synchronization-points"></a>

Python blocks on the GPU only when it requests a value residing on the device:
converting a tensor to a Python scalar or NumPy array, printing it, branching
on it (`if loss < 0.1:`), or running an operation whose output shape depends
on tensor values (such as boolean masking `x[x > 0]`).

If the host takes time $h$ to issue a step and the GPU takes $t_\textrm{dev}$
to execute it, an unsynchronized loop overlaps host dispatch with device
execution, whereas reading a scalar every step serializes them and adds a
device-to-host round-trip latency $\sigma$:

$$
t_\textrm{once} \\;\approx\\; \max(h,\\, t_\textrm{dev}),
\qquad
t_\textrm{every} \\;\lesssim\\; h + t_\textrm{dev} + \sigma.
$$

We compare two 1,000-step loops that multiply a $1024 \times 1024$ matrix by
itself and accumulate the sum on the GPU: one converts the running total to a
Python `float` every step, and the other reads it once at the end.

<a id="performance-model-measuring-without-lying-2" name="performance-model-measuring-without-lying-2"></a>

```python
x = torch.ones(1024, 1024, device=d2l.try_gpu())
s = torch.zeros((), device=x.device)
s += (x @ x).sum()
float(s)                          # Warm up: load the kernels

torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(1000):
    s += (x @ x).sum()
    total = float(s)              # Reads the value: a barrier every step
read_every = time.perf_counter() - t0

torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(1000):
    s += (x @ x).sum()            # Stays on the device: no barrier
total = float(s)                  # One read at the end
read_once = time.perf_counter() - t0
print(f'read every step: {read_every:.3f} s   read once: {read_once:.3f} s')
```

Without per-step reads, the three calls per step take ~40 µs of host dispatch
time (longer than the ~26 µs of tf32 device work), so the GPU runs behind the
host. Reading `float(s)` every step forces host and device to take turns,
slowing the loop by ~1.6×.

Training loops should therefore accumulate metrics on the device and read them
only at logging intervals.

#### A Benchmark Helper <a id="a-benchmark-helper" name="a-benchmark-helper"></a>

From here on we time operations with `d2l.Benchmark`, which runs warm-up calls
to absorb compilation and kernel-loading overhead, then times `repeats` calls
between two device barriers. As a first check, a $4096 \times 4096$ bf16
product has intensity $I \approx 1365$ FLOP/byte, well above the ridge, so the
roofline predicts $2 \cdot 4096^3 / P \approx 0.83$ ms.

<a id="performance-model-measuring-without-lying-4" name="performance-model-measuring-without-lying-4"></a>

```python
a = torch.randn(4096, 4096, device=d2l.try_gpu(), dtype=torch.bfloat16)
d2l.Benchmark(lambda: torch.mm(a, a), desc='4096 x 4096 product')
```

The measured time is within about 10% of the 0.83 ms prediction.

### Three Regimes <a id="subsec_perf-regimes" name="subsec_perf-regimes"></a>

The wall-clock time of a GPU program divides into compute-bound kernels,
bandwidth-bound kernels, and idle gaps where the device waits for the host
(He, 2022). Three experiments isolate each regime.

#### The Bandwidth Roof and the Compute Roof <a id="subsec_perf-roofline-test" name="subsec_perf-roofline-test"></a>

First, we multiply an activation matrix of $B$ rows by a $d \times d$ bf16
weight matrix with $d = 16{,}384$ (512 MiB). By [Eq. 13.1.1](#eq_matmul_intensity),
its intensity is approximately $B$, crossing the ridge near $B = 164$. Below
the ridge, every call must stream 512 MiB of weights (~0.53 ms at
1.008 TB/s) regardless of $B$; above the ridge, the $2Bd^2$ FLOPs govern the
time, scaling linearly with $B$ (0.83 ms at $B = 256$, 3.32 ms at
$B = 1024$).

<a id="hardware-batched-decoding" name="hardware-batched-decoding"></a>

```python
peak_tflops = 165.2    # RTX 4090: dense bf16 on the tensor cores
bandwidth_tbs = 1.008  # RTX 4090: GDDR6X memory
print(f'{torch.cuda.get_device_name()}: ridge point '
      f'{peak_tflops / bandwidth_tbs:.0f} FLOP/byte')
d, b = 16384, 2  # Width and bytes per bf16 number
W = torch.randn(d, d, dtype=torch.bfloat16, device=d2l.try_gpu())  # 0.54 GB
for B in (1, 4, 16, 64, 128, 256, 1024):
    X = torch.randn(B, d, dtype=torch.bfloat16, device=W.device)
    t = d2l.Benchmark(lambda: X @ W).time
    flops, nbytes = 2 * B * d * d, b * (B * d + d * d + B * d)
    t_mem, t_comp = nbytes / bandwidth_tbs / 1e12, flops / peak_tflops / 1e12
    roof = 'memory' if t_mem > t_comp else 'compute'
    print(f'B = {B:4d}: bound {1e3 * max(t_mem, t_comp):4.2f} ms ({roof:7s}), '
          f'measured {1e3 * t:4.2f} ms, {flops / t / 1e12:5.1f} TFLOP/s')
```

One weight matrix reaches both roofs: from $B = 1$ to $B = 128$ the time stays
flat near 0.6 ms despite $128\times$ more arithmetic, and from $B = 256$
upward it grows linearly with $B$ near the compute roof. Serving 1,024 tokens
at once performs $1{,}024\times$ the arithmetic of serving one token in less
than $6\times$ the time.

#### Elementwise Operations <a id="elementwise-operations" name="elementwise-operations"></a>

Next, we stay far below the ridge and vary the arithmetic per element on an
$8192 \times 8192$ fp32 tensor (256 MiB): addition, multiplication, sine, and
sigmoid. Each reads 256 MiB and writes 256 MiB (512 MiB total, or 0.53 ms at
1.008 TB/s).

<a id="performance-model-three-regimes-1" name="performance-model-three-regimes-1"></a>

```python
x = torch.randn(8192, 8192, device=d2l.try_gpu())  # 256 MiB in fp32
for desc, f in [('add', lambda x: x + 1), ('mul', lambda x: x * 1.5),
                ('sin', torch.sin), ('sigmoid', torch.sigmoid)]:
    print(d2l.Benchmark(lambda: f(x), desc=desc))
```

All four take ~0.6 ms, achieving ~0.9 TB/s of effective memory bandwidth:
because memory traffic sets the time, transcendental arithmetic (`sin`,
`sigmoid`) costs no more time than `x + 1`.

In eager execution, chaining elementwise operations compounds this memory
traffic. The tanh approximation to GELU below (`gelu_ish`) chains 8
elementwise operations. Six unary operations each read and write one tensor
(12 tensors), and two binary operations (`x + 0.04 * x**3` and the final
multiplication by `0.5 * x`) each read two tensors and write one (6 tensors), moving 18
tensors of 256 MiB in total—$9\times$ the bytes of a single addition.

<a id="performance-model-three-regimes-2" name="performance-model-three-regimes-2"></a>

```python
def gelu_ish(x):  #@save
    """The tanh approximation of GELU with rounded constants: a chain of
    eight elementwise operations."""
    return 0.5 * x * (1 + torch.tanh(0.8 * (x + 0.04 * x**3)))

print(d2l.Benchmark(lambda: x + 1, desc='1 op'))
print(d2l.Benchmark(lambda: gelu_ish(x), desc='chain'))  # Eager: 8 kernels
```

As predicted, the unfused chain takes $8\times$ to $9\times$ as long as `x + 1`.
*Kernel fusion* ([Section 13.3](#sec_compilation)) merges the chain into a single
kernel that reads `x` once and writes the output once.

#### Matrix Products across Sizes <a id="subsec_perf-sweep" name="subsec_perf-sweep"></a>

Does a square bf16 product reach the compute roof as soon as $I = n / 3$
crosses 164 near $n = 500$? Let us sweep $n$ from 256 to 8,192.

<a id="performance-model-the-sweep-mapping-our-gpu" name="performance-model-the-sweep-mapping-our-gpu"></a>

```python
sizes = [256, 512, 1024, 2048, 4096, 8192]
times = []
for n in sizes:
    a = torch.randn(n, n, device=d2l.try_gpu(), dtype=torch.bfloat16)
    times.append(d2l.Benchmark(lambda: torch.mm(a, a), repeats=100).time)
```

We plot the achieved TFLOP/s against the arithmetic intensity $n / 3$
alongside the roofline bound [Eq. 13.1.2](#eq_roofline).

<a id="performance-model-matrix-products-across-sizes-1" name="performance-model-matrix-products-across-sizes-1"></a>

```python
measured = [2 * n**3 / t / 1e12 for n, t in zip(sizes, times)]
intensity = [n / 3 for n in sizes]  # FLOP/byte of a square bf16 product
ridge = peak_tflops / bandwidth_tbs
roof_x = [intensity[0], ridge, intensity[-1]]
roof_y = [min(peak_tflops, bandwidth_tbs * i) for i in roof_x]
d2l.plot([roof_x, intensity], [roof_y, measured],
         'arithmetic intensity (FLOP/byte)', 'TFLOP/s',
         legend=['roofline bound', 'measured'],
         xscale='log', yscale='log', fmts=('-', 'o'))
```

Printing the exact per-call latency `t` (in microseconds) and throughput `tf`
for each matrix size `n` makes the flat-time floor at small $n$ explicit:

<a id="performance-model-matrix-products-across-sizes-2" name="performance-model-matrix-products-across-sizes-2"></a>

```python
for n, t, tf in zip(sizes, times, measured):
    print(f'n = {n:4d}: {1e6 * t:7.1f} us per call, {tf:5.1f} TFLOP/s')
```

At $n = 4096$ and $8192$ the product runs at the 165 TFLOP/s roof, to within
the 5% by which the clock varies. At small
sizes, however, the points lie far below the roofline and climb with a log–log
slope of 3—the signature of a constant time per call while work scales as
$n^3$. From $n = 256$ to $1024$ the work grows $64\times$, yet the time per
call changes by less than $2\times$.

To see whether that constant time is spent on the host or the device, we time
a $256 \times 256$ product alongside `x + 1` of the same shape, and use the
profiler helper `d2l.kernel_times` (which we construct below in [Profiling a Training Step](#subsec_perf-profiler)) to measure how
long the GPU itself is busy per call.

<a id="performance-model-matrix-products-across-sizes-3" name="performance-model-matrix-products-across-sizes-3"></a>

```python
a = torch.randn(256, 256, device=d2l.try_gpu(), dtype=torch.bfloat16)
for desc, f in [('256 x 256 product', lambda: torch.mm(a, a)),
                ('x + 1 on 256 x 256', lambda: a + 1)]:
    wall = d2l.Benchmark(f, repeats=100).time
    busy = sum(d2l.kernel_times(f, steps=100).values()) / 1e3  # Seconds
    print(f'{desc:18s}: {1e6 * wall:5.1f} us per call, '
          f'device busy {1e6 * busy:4.1f} us')
```

In both cases the GPU works for only a few microseconds; the rest is the host
dispatch time $h$ (Python, framework, and driver). For a $256 \times 256$
matrix multiplication, the most expensive part of the operation is the line
of Python that asks for it. When calls are queued back-to-back, host and
device overlap and each call takes $\max(h, 2n^3/P)$. For small $n$, the
device finishes before the host issues the next call, placing the program in
the *overhead-bound* regime. The knee where compute overtakes dispatch lies
at $n \approx (hP/2)^{1/3}$.

With $h \approx 13$ µs, the knee lies near $n = 1{,}000$.

Combining all three floors gives our fundamental time bound for a single
dispatched operation:

$$
t \\;\gtrsim\\; \max\left(h,\\; \frac{\textrm{FLOPs}}{P},\\;
\frac{\textrm{bytes}}{\beta}\right).
$$

<p align="right">(13.1.3)</p>

<a id="eq_perf-time" name="eq_perf-time"></a>

With $h = 10$ µs, any operation with fewer than $hP \approx 1.6 \times 10^9$
FLOPs and fewer than $h\beta \approx 10$ MB moved takes the time of its launch
alone. Moreover, the knee $n \approx (hP/2)^{1/3}$ grows with $P$: faster GPUs
require larger operations to avoid becoming overhead-bound.

#### Diagnosis and Fixes <a id="diagnosis-and-fixes" name="diagnosis-and-fixes"></a>

In a full training step the three regimes mix, and the dominant share names
the step's regime ([Figure: The three regimes, schematically](#fig_regimes)). [Table: Symptoms and standard fixes of the three regimes](#tab_perf_regimes)
summarizes the symptom and standard remedies for each regime.

![The three regimes, schematically. Where the time of a step goes, among
compute-bound kernels, bandwidth-bound kernels, and idle gaps, determines
which fix applies; each bar names one typical
fix.](img/mdl-perf-regimes.svg)

<a id="fig_regimes" name="fig_regimes"></a>

Symptoms and standard fixes of the three regimes.

<a id="tab_perf_regimes" name="tab_perf_regimes"></a>

| regime | symptom | standard fix |
|---|---|---|
| compute-bound | device busy; intensity above the ridge; time grows with the FLOPs | less arithmetic; a format with faster tensor cores; more devices |
| bandwidth-bound | device busy; intensity below the ridge; time grows with the bytes moved | a larger batch, which raises the intensity of the products; a narrower format; fusion; recomputation instead of storage; algorithms that reuse data on the chip |
| overhead-bound | device idle between kernels; time per call independent of size | a larger batch, which means fewer calls per example; capturing the whole program and replaying it without Python |

### Profiling a Training Step <a id="subsec_perf-profiler" name="subsec_perf-profiler"></a>

A *profiler* records the duration of every GPU kernel so we can compare busy
device time against wall-clock time and break down device time by kernel type.
Before profiling, let us predict the time of one SGD step of an MLP
($4096 \to 4096 \to 4096 \to 10$) on a minibatch of 1,024 examples in fp32
with tf32 matrix products ($P = 82.6$ TFLOP/s).

#### Predicting the Step <a id="predicting-the-step" name="predicting-the-step"></a>

Each of the two $4096 \times 4096$ layers performs
$2 \cdot 1024 \cdot 4096^2 \approx 3.44 \times 10^{10}$ FLOPs per forward
product. A training step runs five such products (two forward, two weight-gradient,
and one input-gradient for the second hidden layer). At $I \approx 340$
FLOP/byte (above the tf32 ridge of 82), each product takes
$3.44 \times 10^{10} / (82.6 \times 10^{12}) \approx 0.42$ ms. The SGD update
reads each of the 33.6M fp32 weights and its gradient and writes the new
weight ($12 \times 33.6 \times 10^6 \approx 0.40$ GB), taking ~0.40 ms at
1 TB/s. Neglecting the small final layer and ReLUs, the step should take

$$
5 \times 0.42 \textrm{ ms} + 0.40 \textrm{ ms} \\;\approx\\; 2.5 \textrm{ ms}.
$$

<a id="performance-model-profiling-a-training-step-1" name="performance-model-profiling-a-training-step-1"></a>

```python
net = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(),
                    nn.Linear(4096, 4096), nn.ReLU(),
                    nn.Linear(4096, 10)).to(d2l.try_gpu())
X = torch.randn(1024, 4096, device=d2l.try_gpu())
opt = torch.optim.SGD(net.parameters(), lr=0.01)

def step():
    opt.zero_grad()
    net(X).mean().backward()
    opt.step()

wall = d2l.Benchmark(step).time
```

`kernel_times` runs a function `steps` times under the framework profiler and
returns the average device milliseconds per call for every kernel launched.

<a id="performance-model-the-profiler" name="performance-model-the-profiler"></a>

```python
def kernel_times(f, steps=10):  #@save
    """Device milliseconds per call of f, for every kernel that f runs."""
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            acc_events=True) as prof:
        for _ in range(steps):
            f()
        torch.cuda.synchronize()
    return {e.key: e.device_time_total / 1e3 / steps
            for e in prof.key_averages()
            if e.device_type == torch.autograd.DeviceType.CUDA}
```

The framework profiler can also export a timeline trace, viewable at
<https://ui.perfetto.dev>.

`prof.export_chrome_trace` writes the trace of the profile in `kernel_times`.

#### Reading the Profile <a id="reading-the-profile" name="reading-the-profile"></a>

`show_profile` compares busy device time against wall-clock step time, computes
the share spent in matrix-product kernels, and lists the top kernels.

<a id="performance-model-reading-the-profile-1" name="performance-model-reading-the-profile-1"></a>

```python
PRODUCT_KERNELS = 'gemm|xmma|cutlass|matmul|sdpa'  #@save
# Kernel names that mark a matrix product: cuBLAS and CUTLASS kernels (gemm,
# xmma, cutlass, which also names PyTorch's fused attention), XLA's fused
# products (gemm_fusion_dot), and matmul or sdpa kernels

def show_profile(kernels, step_ms, rows=6):  #@save
    """Busy device time against the wall-clock time step_ms of a step, the
    share of the matrix products, and the kernels with the most time."""
    busy = sum(kernels.values())
    products = sum(ms for name, ms in kernels.items()
                   if re.search(PRODUCT_KERNELS, name, re.I))
    print(f'wall clock {step_ms:.2f} ms per step, device busy {busy:.2f} ms '
          f'({busy / step_ms:.0%}), matrix products {products / busy:.0%}')
    for name, ms in sorted(kernels.items(), key=lambda kv: -kv[1])[:rows]:
        name = re.sub(r'^void |\(anonymous namespace\)::|\w+::|\(.*', '', name)
        print(f'{ms:6.2f} ms {ms / busy:4.0%}  {name[:52]}')
```

We now apply `show_profile` to the kernel timings of our three-layer MLP step
(`kernel_times(step)`) and compare busy device time against the measured
wall-clock duration `1000 * wall`:

<a id="performance-model-profiling-a-training-step-2" name="performance-model-profiling-a-training-step-2"></a>

```python
show_profile(kernel_times(step), 1000 * wall)
```

The measured step comes within ~10% of the predicted 2.5 ms, with the GPU busy
for nearly the entire step. Matrix products (*gemm* kernels) account for over
three quarters of the device time.

The three `gemm` lines aggregate the five large matrix products, and
`multi_tensor_apply_kernel` is the batched SGD update at the predicted 0.4 ms.

Notice that an unfused optimizer update takes a fixed time independent of
batch size: at batch size 128, the five products shrink to ~0.07 ms
each (they turn bandwidth-bound), leaving the 0.4 ms update larger than all five products combined.

### Summary <a id="summary" name="summary"></a>

A GPU operation is bounded by
$t \gtrsim \max(h,\\, \textrm{FLOPs}/P,\\, \textrm{bytes}/\beta)$, where $h$ is
host dispatch overhead, $P$ is peak arithmetic throughput, and $\beta$ is
memory bandwidth. Arithmetic intensity $I = \textrm{FLOPs}/\textrm{bytes}$
compares the last two: below the ridge point $I^\ast = P/\beta$ (~164 FLOP/byte
for bf16 on the RTX 4090), an operation is bandwidth-bound; above it,
compute-bound. For a linear layer, intensity scales with batch size from ~1
FLOP/byte during single-token decoding to hundreds of FLOP/byte during
training. Accurate benchmarking requires device synchronization outside loops
and warm-up runs (`d2l.Benchmark`), while `d2l.kernel_times` and
`d2l.show_profile` verify paper predictions kernel by kernel.

### Exercises <a id="exercises" name="exercises"></a>

1. **The smallest dimension.** The exact expression for the intensity of
   the product $\mathbf{X}\mathbf{W}$ in [Eq. 13.1.1](#eq_matmul_intensity), before
   the $B \ll D, F$ approximation, holds for all shapes. Let
   $m = \min(B, D, F)$.
    1. Show that the intensity lies between $2m/(3b)$ and $2m/b$. Conclude
       that in bf16, on a GPU with ridge point 164 FLOP/byte, every matrix
       product with a dimension below 164 is bandwidth-bound in the roofline
       model.
    1. Apply the bound to three bf16 products: the final layer of the MLP
       of [Profiling a Training Step](#subsec_perf-profiler) ($4096 \to 10$ on a batch of 4,096);
       the attention scores $\mathbf{Q}\mathbf{K}^\top$ of one head with
       $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{T \times 64}$; and a
       $1 \times 1$ convolution ([The $1\times 1$ Convolution](11_chapter_convolutional-neural-networks.md#subsec_1x1)) from 64 to 64 channels
       on a batch of 128 images of $32 \times 32$ pixels. Which dimensions
       would have to grow for each to reach the ridge point?
    1. A multi-head attention layer computes the scores of all its heads in
       one batched kernel. Does batching the heads change the intensity of
       the scores?

2. [code] **Batch size and the ridge.** Consider the product
   $\mathbf{X}\mathbf{W}$ with $\mathbf{X} \in \mathbb{R}^{B \times 8192}$
   and $\mathbf{W} \in \mathbb{R}^{8192 \times 8192}$ in bf16.
    1. Using the exact expression in [Eq. 13.1.1](#eq_matmul_intensity), find the
       batch size at which the product reaches the ridge point of your GPU,
       and compare it with the small-$B$ approximation.
    1. Predict from [Eq. 13.1.3](#eq_perf-time) the time of the product for $B = 1$
       and $B = 64$ concurrent decoding sequences, measure both with
       `d2l.Benchmark`, and determine up to what batch size serving more
       sequences costs almost no extra time per step.

3. [code] **Hidden barriers.** Each of the following lines runs once per
    step of a training loop, where `x` and `g` are GPU tensors and `c` is a
    Python float: `x[x > 0].sum()`, `print(x.shape)`, `x.argmax()`,
    `if g.norm() > c: g *= c / g.norm()`, and
    `x * torch.tensor(0.5, device=x.device)`.
    1. Decide which lines make the host wait for the device, and justify each.
    1. Rewrite every synchronizing line so that it computes the same result
       without a host barrier.
    1. Check your answers with `torch.cuda.set_sync_debug_mode('warn')`.

4. **Diagnosis from timings.** Suppose `d2l.Benchmark` reports the following
   times per call for four bf16 operations on the RTX 4090 ($P = 165$ TFLOP/s,
   $\beta = 1.008$ TB/s): Operation A multiplies two $8192 \times 8192$
   matrices in 7.4 ms; Operation B applies row-wise softmax to an
   $8192 \times 8192$ matrix in 0.30 ms (~5 FLOPs/element, one read and one
   write); Operation C multiplies two $256 \times 256$ matrices in 10 µs;
   Operation D multiplies two $1536 \times 1536$ matrices in 0.10 ms.
    1. For each operation, compute its arithmetic intensity and the fractions
       of $P$ and $\beta$ it achieves. Classify each operation by its
       intensity relative to the ridge point and by the roof it approaches.
       Where do the two classifications disagree?
    1. For each operation close to neither roof, distinguish between host
       dispatch latency $h$ and insufficient thread-block tiles to occupy all
       streaming multiprocessors, and state what a profiler timeline would show
       for each.

5. [code] **A pipeline model of dispatch.** ● Model one GPU call by three
   durations: host enqueue time $h$, device execution time $t_\textrm{dev}$,
   and final barrier latency $\sigma$.
    1. Show that $R$ calls enqueued back-to-back followed by one barrier take
       $R \max(h, t_\textrm{dev}) + \min(h, t_\textrm{dev}) + \sigma$. What
       does `d2l.Benchmark` report when $t_\textrm{dev} \lt  h$?
    1. For the loops of [Timing GPU Code](#subsec_perf-measuring), derive the ratio of
       the per-step-read loop time to the single-read loop time in terms of
       $h$, $t_\textrm{dev}$, and $\sigma$.
    1. Run both loops for matrix sides $256, 512, 1024, 2048, 4096$, estimate
       $h$, $\sigma$, and $t_\textrm{dev}$, and determine above what device
       time per step reading a scalar every step costs less than 10%.

6. [code] **Tiles and waves.** ● A GPU consists of $n_\textrm{SM}$ streaming
   multiprocessors ($n_\textrm{SM} = 128$ on the RTX 4090). Suppose a matrix-product
   kernel partitions an $n \times n$ output into $128 \times 128$ tiles, each
   SM computes one tile at a time at rate $P / n_\textrm{SM}$, and tiles run
   in waves of at most $n_\textrm{SM}$.
    1. Derive the fraction of peak throughput this model allows as a function
       of $n$ and $n_\textrm{SM}$, and compare it with your sweep measurements
       in [Matrix Products across Sizes](#subsec_perf-sweep).
    1. Predict and measure the fraction of peak for $n = 2048, 2176, 2304,
       2432, 2560$ (consecutive multiples of 128), and explain where the
       measurements depart from the simple wave model.
    1. Describe two ways a kernel can split an $n = 512$ product into more work
       items so all SMs participate, and state the overhead each adds.

[Discussions](https://d2l.discourse.group/t/36787)

## Hardware <a id="sec_hardware" name="sec_hardware"></a>

The previous section characterized a GPU by two constants—its peak arithmetic
rate $P$ and its memory bandwidth $\beta$—and showed that an operation
performing $I$ FLOPs per byte runs at most at $\min(P, I\beta)$. On the
RTX 4090, $P = 165$ TFLOP/s for bf16 matrix products and $\beta \approx 1$
TB/s: in the time the card reads one byte from memory, it can execute 165
floating-point operations. Where do these two numbers come from, and why does
moving a byte take so much longer than a FLOP?

Consider generating text one token at a time with a 1B-parameter GPT
([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)). In bf16 its weights occupy 2 GB, and every generated
token reads all of them. The arithmetic for one token ($2 \times 10^9$ FLOPs)
takes the tensor cores 12 µs, while reading 2 GB of weights at the achieved
0.9 TB/s takes 2.2 ms. A single stream therefore decodes at most ~450
tokens/s, leaving the arithmetic units idle over 99% of the time.

Three physical facts explain this gap: data must cross boundaries between
chips; off-chip wires scale more slowly than on-chip transistors; and moving
a byte consumes orders of magnitude more energy than computing with it.
Together they explain why the ridge point $P/\beta$ is in the hundreds and has
risen over hardware generations. Our worked example is the workstation that
runs this book's notebooks (four RTX 4090 GPUs, late 2026);
Hennessy & Patterson (2011) treat computer architecture in depth, and
[Section 39.4](37_chapter_appendix-tools-for-deep-learning.md#sec_hardware_buyers) discusses hardware selection.

<a id="hardware" name="hardware"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Memory Hierarchy <a id="subsec_hw-bytes" name="subsec_hw-bytes"></a>

Every byte a program touches resides in a hierarchy of memories that trade
capacity for speed ([Figure: The memory hierarchy in late 2026](#fig_memory_hierarchy)). On-die registers and
SRAM caches hold ~0.1 GB and deliver tens of TB/s. The GPU's off-die DRAM—*high-bandwidth
memory* (HBM) on data-center cards or GDDR on consumer cards—holds tens to
hundreds of GB at 1–8 TB/s. Host DRAM holds hundreds of GB at ~0.5 TB/s per
CPU socket, NVMe flash holds terabytes at ~14 GB/s, and network storage sits
further out still.

![The memory hierarchy in late 2026. Each level downward holds orders of
magnitude more bytes and delivers orders of magnitude fewer of them per
second.](img/mdl-perf-memory-hierarchy.svg)

<a id="fig_memory_hierarchy" name="fig_memory_hierarchy"></a>

#### Bandwidth and Latency <a id="bandwidth-and-latency" name="bandwidth-and-latency"></a>

[Figure: Bandwidth of the data paths that a training job uses, late 2026](#fig_bandwidth_ladder) ranks the data paths of a training job across
nearly three orders of magnitude, from 14 GB/s (NVMe) to 8 TB/s (NVIDIA B200
HBM). One rule explains every step: **bandwidth equals the number of data
wires times the bit rate per wire**. The RTX 4090 accesses its GDDR6X memory
over 384 wires at 21 Gb/s each (~1 TB/s), whereas its PCIe 4.0 ×16 slot has
16 lanes per direction at 16 Gb/s each (32 GB/s)—roughly the same speed per
wire, but $24\times$ fewer wires.

Distance sets the wire count. HBM stacks sit inside the GPU package
millimeters from the die, connected by thousands of short wires; board traces
support hundreds of wires, and slots or cables a few dozen lanes. **Each step
away from the die cuts the wire count, and with it the bandwidth, by roughly an
order of magnitude.** A B200 reads HBM at 8 TB/s, reaches peer GPUs over
NVLink 5 at 0.9 TB/s (using ~36 lanes at 200 Gb/s each), and reaches the host
over PCIe 5.0 at 64 GB/s.

![Bandwidth of the data paths that a training job uses, late 2026. Links
count one direction. The memory and host link of our machine are shown in
orange.](img/mdl-perf-bandwidth-ladder.svg)

<a id="fig_bandwidth_ladder" name="fig_bandwidth_ladder"></a>

Bandwidth governs steady-state flow; *latency* is the time for the first byte
to arrive ([Figure: Latencies on a logarithmic scale](#fig_latency_ladder), with RTX 4090 microbenchmarks from
Luo et al. (2024)). One eager operation dispatched from Python takes
10–100 µs of host time (of which the hardware kernel launch is 1–5 µs). In
10 µs the RTX 4090 can stream 10 MB, which is why small operations are
dominated by dispatch overhead rather than memory or compute.

![Latencies on a logarithmic scale. The highlighted entry is the host time
of one framework operation dispatched from Python, of which the kernel
launch is a part.](img/mdl-perf-latency-ladder.svg)

<a id="fig_latency_ladder" name="fig_latency_ladder"></a>

Latency and bandwidth interact through the *access pattern*. DRAM achieves its
rated bandwidth only on sequential addresses. Let us gather a 1 GiB fp32
vector `x[idx]` once with `idx` equal to the identity permutation and once
with a random permutation. GPU memory transfers data in 32-byte *sectors*, so
each random 4-byte read fetches an entire 32-byte sector while the index and
output vectors still stream sequentially (~$3\times$ more bytes moved in all).

<a id="hardware-bandwidth-and-latency" name="hardware-bandwidth-and-latency"></a>

```python
n = 256 * 1024 * 1024
x = torch.randn(n, device=d2l.try_gpu())  # 1 GiB fp32
times = {}
for desc in ('identity', 'random'):
    idx = (torch.arange(n, device=x.device) if desc == 'identity' else
           torch.randperm(n, device=x.device))
    # Bytes per element: the index and the output stream; x is read as
    # 4 bytes in order, or as a whole 32-byte sector at a random address
    nbytes = idx.dtype.itemsize + 4 + (4 if desc == 'identity' else 32)
    times[desc] = d2l.Benchmark(lambda: x[idx]).time
    print(f'{desc:8s}: {1e3 * times[desc]:5.1f} ms, '
          f'{nbytes * n / times[desc] / 1e12:.2f} TB/s at {nbytes} B/element')
    del idx  # Free the 2 GiB index before making the next one
print(f'random / identity: {times["random"] / times["identity"]:.1f}x')
```

The identity gather streams at ~0.9 TB/s, whereas the random gather takes
~37 ms ($8\text{--}11\times$ slower) and achieves only a third of peak
bandwidth even when credited with a full 32-byte sector per read. Beyond
32-byte sectors, DRAM serves data from open *rows* of a few kilobytes;
consecutive addresses share an open row, whereas random addresses repeatedly
pay the latency of opening a new row (and miss address-translation caches).

Dense matrix products and embedding lookups (which read contiguous rows of
thousands of bytes per token) stream efficiently. In contrast, fine-grained
random accesses (sparse matrices, graph traversals, hash tables) run at a
fraction of $\beta$. More generally, transferring a contiguous block of $n$
bytes with start-up latency $\alpha$ takes $t(n) = \alpha + n/\beta$ and
reaches half of peak bandwidth at $n_{1/2} = \alpha\beta$ (Hockney, 1994).
For an NVMe drive ($\alpha \approx 50\text{--}100$ µs, $\beta = 14$ GB/s),
$n_{1/2} \approx 1$ MB, which is why datasets on disk are shuffled in
megabyte-scale shards rather than individual examples.

### Compute and Memory Bandwidth <a id="subsec_hw-shoreline" name="subsec_hw-shoreline"></a>

#### Area and Perimeter <a id="area-and-perimeter" name="area-and-perimeter"></a>

Arithmetic units fill the interior of a silicon die (scaling with area,
$O(n^2)$), whereas I/O pads sit along the perimeter, or *shoreline* (scaling
with edge length, $O(n)$, [Figure: Compute is area, I/O is perimeter](#fig_shoreline)). Shrinking transistors has
the same effect: logic density quadruples when feature size halves, while
solder-bump pitch at the die edge shrinks much more slowly.

![Compute is area, I/O is perimeter. Doubling the side of a die quadruples
its compute but only doubles the room for
I/O.](img/mdl-perf-shoreline.svg)

<a id="fig_shoreline" name="fig_shoreline"></a>

Architects mitigate the shoreline bottleneck in two ways:

1. **HBM on a silicon interposer:** Stacking DRAM dies vertically next to the
   GPU die replaces a few hundred board traces with thousands of short, dense
   interposer wires (giving a B200 8 TB/s versus ~0.5 TB/s for a CPU socket).
2. **Multi-die packages:** Because lithography caps single-die area at the
   *reticle limit* (~$858\\,\textrm{mm}^2$), flagship accelerators such as the
   B200 join two reticle-limit dies on one package, doubling the perimeter to
   accommodate eight HBM stacks.

#### Generational Trends <a id="generational-trends" name="generational-trends"></a>

Across NVIDIA's data-center generations from V100 (2017) through A100 and H100
to B200 (2024), dense 16-bit FLOP/s grew by ~$2.6\times$ per generation, memory
bandwidth by ~$2.0\times$, and capacity by ~$1.8\times$
(Gholami et al., 2024). Consequently, the ridge point doubled from
139 FLOP/byte on the V100 to 295 on the H100 (281 on the B200): an operation
with intensity 200 FLOP/byte was compute-bound on a V100 but is
bandwidth-bound on an H100 or B200.

#### Energy per Operation <a id="subsec_hw-energy" name="subsec_hw-energy"></a>

Power sets a second hard cap on bandwidth. In a 45 nm CMOS process
([Figure: Energy per operation in a 45 nm process](#fig_energy_ladder), Horowitz (2014)), an fp32 multiply costs
3.7 pJ and an 8-bit integer add 0.03 pJ, whereas reading 64 bits from off-chip
DRAM costs 1.3–2.6 nJ—roughly the energy of **500 fp32 multiplications**.
On-chip SRAM reads lie in between (10–100 pJ depending on distance). While
modern process nodes scale all numbers down, the hierarchy remains unchanged:
moving data costs far more energy than computing on it. Kernel fusion,
narrower number formats, and activation recomputation save power for the exact
same reason they save time.

![Energy per operation in a 45 nm process. One 64-bit DRAM read costs
about as much as 500 fp32
multiplications.](img/mdl-perf-energy-ladder.svg)

<a id="fig_energy_ladder" name="fig_energy_ladder"></a>

### The GPU <a id="subsec_hw-gpu" name="subsec_hw-gpu"></a>

#### Streaming Multiprocessors <a id="streaming-multiprocessors" name="streaming-multiprocessors"></a>

A GPU dedicates its die area to thousands of arithmetic units organized into
*streaming multiprocessors* (SMs; 128 on the RTX 4090). Each SM executes
threads in lockstep groups of 32 called *warps*. Instead of relying on massive
caches to hide DRAM latency, an SM switches warps on every cycle so other
warps compute while stalled warps wait for memory.

By Little's law (Little, 1961), keeping a memory pipe of bandwidth
$\beta = 1.0$ TB/s full across a latency of 250 ns requires
$1.0\\,\textrm{TB/s} \times 250\\,\textrm{ns} \approx 250$ KB in flight at all
times (~2 KB per SM, or 16 warps per SM each waiting on a 4-byte load per
thread). Kernels that expose too little parallelism to keep 250 KB in flight
become latency-bound rather than bandwidth-bound.

#### Tensor Cores and Number Formats <a id="tensor-cores-and-number-formats" name="tensor-cores-and-number-formats"></a>

*Tensor cores* multiply and accumulate small matrix tiles in a single
instruction, amortizing instruction fetch and decode over an entire tile, much
like a TPU systolic array (Kung, 1988; Jouppi et al., 2017). On an
H100, bf16 tensor cores deliver 989 TFLOP/s versus 67 TFLOP/s for scalar fp32
($15\times$); on the consumer RTX 4090, the ratio is $2\times$.

We can derive the RTX 4090's peak throughput directly from its specification:
128 SMs $\times$ 128 fp32 units $= 16{,}384$ units, each executing one fused
multiply-add (2 FLOPs) per cycle at the 2.52 GHz boost clock:

$$
P_\textrm{fp32} = 16{,}384 \times 2 \times 2.52 \times 10^{9}\ \textrm{s}^{-1}
\approx 82.6\ \textrm{TFLOP/s}.
$$

Its tensor cores run tf32 at the same 82.6 TFLOP/s, bf16 (with fp32
accumulation) at $2\times = 165.2$ TFLOP/s, and fp8 nominally at
$4\times = 330.4$ TFLOP/s. We measure the tf32 and bf16 rates in this
chapter; the fp8 rate is a nominal figure that none of our code exercises.

![Floating-point formats drawn bit for bit. fp32, tf32, and bf16 share an
8-bit exponent and hence a range. tf32 is a compute mode of the tensor
cores whose values are stored in 32 bits; every other step down halves the
bytes per value.](img/mdl-perf-float-formats.svg)

<a id="fig_float_formats" name="fig_float_formats"></a>

As [Figure: Floating-point formats drawn bit for bit. fp32, tf32, and bf16 share…](#fig_float_formats) illustrates, narrowing the format has two
roofline effects:

1. **Halving the width halves the bytes moved** (speeding up bandwidth-bound
   kernels up to $2\times$ and halving weight storage), except for tf32, which
   computes on 19-bit values (a 10-bit mantissa) inside the tensor cores but
   still stores 32-bit floats in memory.
2. **Halving the width usually doubles the tensor-core compute roof $P$.**

Formats of 8 bits or fewer require explicit scale factors. fp8 uses E4M3 for
forward activations/weights and E5M2 for gradients with per-tensor or per-block
scales (Micikevicius et al., 2022). At 4 bits (fp4 / E2M1,
encoding only 15 values from $-6$ to $6$), per-tensor scaling fails on
outliers, so hardware applies *microscaling*—one shared scale per block of 16
(NVFP4) or 32 (OCP MX) elements (Rouhani et al., 2023).

#### Accelerator Specifications <a id="accelerator-specifications" name="accelerator-specifications"></a>

[Table: Four widely deployed GPUs](#tab_gpu_specs) compares two data-center GPUs and two consumer cards.

Four widely deployed GPUs. Dense tensor-core throughput with fp32 accumulation at boost clock, in TFLOP/s (TF). The fp8 and fp4 entries of the two consumer cards are nominal: fp8 is twice the bf16 rate, and the RTX 5090's fp4 entry follows the vendor's headline figure, not a measurement. Links count one direction.

<a id="tab_gpu_specs" name="tab_gpu_specs"></a>

| | H100 SXM | B200 | RTX 4090 (ours) | RTX 5090 |
|---|---|---|---|---|
| memory $C$ | 80 GB HBM3 | 180 GB HBM3e | 24 GB GDDR6X | 32 GB GDDR7 |
| memory bandwidth $\beta$ | 3.35 TB/s | 8 TB/s | 1.0 TB/s | 1.8 TB/s |
| bf16 | 989 TF | 2,250 TF | 165 TF | 210 TF |
| fp8 | 1,979 TF | 4,500 TF | 330 TF | 419 TF |
| fp4 | — | 9,000 TF | — | 1,676 TF |
| ridge point (bf16) | 295 FLOP/B | 281 FLOP/B | 164 FLOP/B | 117 FLOP/B |
| link to other GPUs | NVLink 4, 450 GB/s | NVLink 5, 900 GB/s | PCIe 4.0 ×16 via host, $\le 32$ GB/s | PCIe 5.0 ×16 via host, $\le 64$ GB/s |
| power | 700 W | 1,000 W | 450 W | 575 W |

### Data Paths outside the GPU <a id="data-paths-outside-the-gpu" name="data-paths-outside-the-gpu"></a>

#### The Host <a id="subsec_hw-cpu" name="subsec_hw-cpu"></a>

While the GPU performs the arithmetic, the host CPU still performs three tasks
that can bottleneck training: dispatching kernels ($h$ per call), running the
data-loading and preprocessing pipeline, and staging host-to-device transfers
over PCIe.

The GPU's DMA *copy engine* can transfer data over PCIe concurrently with SM
computation only from page-locked (*pinned*) host memory. Transfers from
ordinary *pageable* memory must first be copied by the CPU into an internal
pinned staging buffer. Let us compare pageable and pinned transfer rates for
a 256 MiB array.

<a id="hardware-the-cpu-s-role" name="hardware-the-cpu-s-role"></a>

```python
x_pageable = torch.randn(64 * 1024 * 1024)  # 256 MiB on the host
x_pinned = x_pageable.pin_memory()
gpu = d2l.try_gpu()
for desc, src in [('pageable', x_pageable), ('pinned', x_pinned)]:
    t = d2l.Benchmark(lambda: src.to(gpu, non_blocking=True)).time
    print(f'{desc}: {src.nbytes / t / 1e9:.1f} GB/s')
```

The pinned transfer reaches ~23 GB/s—about three quarters of PCIe 4.0 ×16's
32 GB/s theoretical ceiling, and $40\times$ slower than GPU memory—while the
pageable transfer is slower due to the extra host-memory copy. Datasets that
fit in GPU memory should stay on the device; minibatches streamed from the
host should use pinned host memory overlapped with compute.

A `DataLoader` with `pin_memory=True` stages its minibatches in pinned memory.

#### Links between GPUs <a id="subsec_hw-interconnects" name="subsec_hw-interconnects"></a>

Data-center GPUs communicate over dedicated NVLink fabrics (450 GB/s per
direction on H100, 900 GB/s on B200). Consumer RTX 4090 cards lack both NVLink
and PCIe peer-to-peer (P2P) access: as [Figure: Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in…](#fig_pcie_topology) shows,
every inter-GPU byte on our four-GPU workstation must travel up one PCIe 4.0
link, through host DRAM, and down another, capping GPU-to-GPU transfers at the
~23 GB/s pinned-copy rate ($40\times$ slower than NVLink 5).

![Our machine, as reported by `nvidia-smi topo`: four RTX 4090s in pairs
behind two PCIe host bridges, with neither peer-to-peer access nor NVLink.
The highlighted path is the route of every byte from one GPU to
another.](img/mdl-perf-pcie-topology.svg)

<a id="fig_pcie_topology" name="fig_pcie_topology"></a>

For our 1B-parameter GPT ($S = 4$ GB of fp32 gradients), moving the gradients
once at 23 GB/s takes at least 0.17 s on our workstation versus < 5 ms over
NVLink 5—more than half of the 0.3 s compute time of an 8,192-token step at
peak bf16 throughput.

### Workloads on the Roofline <a id="subsec_hw-two-workloads" name="subsec_hw-two-workloads"></a>

Language model inference spans two regimes
([Prefill vs. Decode on the Roofline](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-prefill-decode)). *Prefill* processes a prompt of
$n$ tokens in parallel, achieving intensity $I \approx n$ (up to the layer
width) and running on the compute roof. *Decode* generates one token per step,
reading all $2N$ bytes of bf16 weights plus the KV cache for an intensity of
$I \approx 1$ FLOP/byte.

#### Single-Stream and Batched Decoding <a id="single-stream-and-batched-decoding" name="single-stream-and-batched-decoding"></a>

Because single-stream decoding is bandwidth-bound, its token rate is bounded
by

$$
\textrm{tokens/s} \\;\lesssim\\;
\frac{\beta}{\textrm{bytes per token}} \\;=\\;
\frac{\beta}{2N + \textrm{KV bytes}}.
$$

<p align="right">(13.2.1)</p>

<a id="eq_hw_decode_bound" name="eq_hw_decode_bound"></a>

When a model's weights fill a card's memory capacity $C$, the maximum
single-stream decode rate is the inverse of the *memory sweep time* $C/\beta$:
the time required to read every byte of GPU DRAM once. Across all four GPUs in
[Table: Four widely deployed GPUs](#tab_gpu_specs), capacity and bandwidth vary by $7\text{--}8\times$,
yet $C/\beta$ stays near **20 ms** (24 ms on H100 and RTX 4090, 22.5 ms on
B200, 18 ms on RTX 5090). Any dense model that fills its GPU therefore decodes
a single stream at roughly 40–55 tokens/s, whether on a consumer card or a
flagship data-center GPU. The bound assumes that every token reads every
weight. A mixture-of-experts model ([Section 11.7](17_chapter_transformers-02-scaling-laws.md#sec_moe)) reads only the experts
that its router selects for a token, so it decodes faster than $C/\beta$
suggests.

Batching $B$ concurrent sequences amortizes weight reads across $B$ tokens,
raising weight intensity to $I \approx B$ FLOP/byte until $B$ reaches the
ridge point (as measured in [The Bandwidth Roof and the Compute Roof](#subsec_perf-roofline-test)), though each
sequence still reads its own KV cache ([Batched Decoding](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-batching)).

#### Rules of Thumb <a id="rules-of-thumb" name="rules-of-thumb"></a>

[Table: Rules of thumb: characteristic magnitudes across the widely deployed…](#tab_rules_of_thumb) summarizes the key hardware constants used
throughout the rest of this chapter.

Rules of thumb: characteristic magnitudes across the widely deployed GPUs of [Table: Four widely deployed GPUs](#tab_gpu_specs) (the newest data-center parts exceed the upper ends), their values on our machine (four RTX 4090s without peer-to-peer access), and why each matters.

<a id="tab_rules_of_thumb" name="tab_rules_of_thumb"></a>

| quantity | typical magnitude | our machine | why it matters |
|---|---|---|---|
| host time per call, $h$ | 10 µs to 0.1 ms | 13–100 µs ([Section 13.1](#sec_perf_model)) | small operations cannot keep the GPU busy |
| peak bf16 rate, $P$ | 0.17–2.3 PFLOP/s | 165 TFLOP/s | speed limit of large matrix products |
| GPU memory bandwidth, $\beta$ | 1–8 TB/s | ~0.9 TB/s (1.0 rated) | speed limit of elementwise ops and decoding |
| ridge point, $P/\beta$ | 120–300 FLOP/byte | 164 FLOP/byte | below it, memory bandwidth sets the time |
| sweep time, $C/\beta$ | ~20 ms | 24 ms | largest dense model that fits decodes 1 stream at ~40–55 tok/s |
| host to device, pinned | 32–64 GB/s (PCIe 4/5) | ~23 GB/s | keep training data on device or in pinned memory |
| GPU to GPU | 450–900 GB/s (NVLink) | $\le 23$ GB/s via host ([Section 13.5](#sec_multi_gpu)) | sets the time of every gradient exchange |
| bytes per parameter (Adam) | 16 (fp32), 18 (mixed) | 16–18 | determines what model size fits ([Section 13.4](#sec_memory_precision)) |
| bytes per token, decode | $2N$ + KV cache (bf16) | | tokens/s $\lesssim \beta / \textrm{bytes per token}$ |

### Summary <a id="summary-2" name="summary-2"></a>

Bandwidth is wire count times rate per wire. Because wires exit a die along
its perimeter while arithmetic units fill its area—and because off-chip data
movement costs hundreds of times more energy than arithmetic—the ridge point
$P/\beta$ lies in the hundreds of FLOP/byte and has risen across hardware
generations. Memory transfers 32-byte sectors from open DRAM rows, so fine-grained
random reads achieve only a fraction of $\beta$, and saturating $\beta$
requires $\beta \times \textrm{latency}$ bytes in flight across warps.
Narrower number formats halve memory traffic and usually double $P$. Finally,
single-stream decoding is bounded by $\beta / (2N + \textrm{KV bytes})$, and
because the memory sweep time $C/\beta$ is ~20 ms across modern GPUs, the
largest dense model that fits on any card decodes a single stream at ~40–55
tokens/s.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. [code] **Latency and bandwidth, measured.** ● The block transfer model $t(n) = \alpha + n/\beta$ with $n_{1/2} = \alpha\beta$ ([The Memory Hierarchy](#subsec_hw-bytes)) describes a single synchronous call.
    1. Predict $n_{1/2}$ for the elementwise multiplication `x * 1.5` of [Three Regimes](#subsec_perf-regimes), taking $\alpha = h$ and $\beta$ from your measurements in [Section 13.1](#sec_perf_model).
    1. Time `x * 1.5` for tensor sizes from 1 MB to 2 GB, plot achieved bandwidth against size on log–log axes, and relate the regime transitions to [Figure: Latencies on a logarithmic scale](#fig_latency_ladder) and the on-die L2 cache capacity in [Figure: The memory hierarchy in late 2026](#fig_memory_hierarchy).
    1. Repeat the host-to-device measurement of [The Host](#subsec_hw-cpu) for transfers from 4 KB to 256 MB, and fit $\alpha$ and the asymptotic bandwidth.

2. **Wires and rates.** [The Memory Hierarchy](#subsec_hw-bytes) writes bandwidth as the number of wires times the rate per wire.
    1. A DDR5-6400 DIMM has 64 data wires at 6.4 Gb/s each. An HBM3e stack has 1,024 data wires, and a B200 carries eight stacks. Compute the bandwidth of one DIMM, the number of DIMMs needed for a 0.5 TB/s CPU socket, and the per-wire data rate implied by the B200's 8 TB/s in [Table: Four widely deployed GPUs](#tab_gpu_specs). Which factor accounts for the gap between the CPU socket and the B200?
    1. Each of the two dies of a B200 sits next to four of the eight HBM stacks. If the SMs on each die read both halves of memory equally often at a combined 8 TB/s, what bandwidth must the on-package bridge carry in each direction?

3. **Starved input pipeline.** Suppose the GPU compute of a training job can
   process 2 GB/s of decoded images. Each CPU worker runs two sequential
   stages: reading compressed JPEGs from NVMe at 1 GB/s (compressed) and
   decoding them on one CPU core at 0.3 GB/s (decoded output, an $8\times$
   size expansion). The training loop then copies each decoded batch synchronously
   from pageable host memory to the GPU at 12 GB/s before computing.
    1. At what rate (in decoded bytes/s) does one worker deliver batches, and
       which stage binds?
    1. How many parallel worker processes are needed to keep the GPU fed?
    1. By what fraction does the synchronous pageable copy lengthen each step,
       and how does switching to asynchronous pinned-memory copies at 24 GB/s
       change this?

4. **Ridge point of a link.** The ridge point $P/\beta$ applies to any data
   path of bandwidth $\beta$, counting the FLOPs a device can execute while
   one byte crosses the path.
    1. Compute $P/\beta$ in bf16 for an RTX 4090 against its own DRAM and
       against the 23 GB/s host-staged GPU-to-GPU path, and for a B200 against
       its HBM and against one direction of NVLink 5 (900 GB/s).
    1. In data-parallel training ([Section 13.5](#sec_multi_gpu)), each GPU holds a
       model with $N$ parameters, processes $T$ tokens per step at ~$6N$ FLOPs
       per token, and sums bf16 gradients via an allreduce that sends ~$4N$
       bytes per GPU. Without overlap, show that communication takes no longer
       than compute if and only if $T$ exceeds a threshold proportional to the
       link's ridge point, independent of $N$.
    1. Evaluate this token threshold for NVLink 5, for the 23 GB/s pinned-copy
       rate, and for the 2.4 GB/s achieved by default host-staged NCCL on our
       workstation ([Section 13.6](#sec_multi_gpu_concise)).

5. **Launch-bound decode.** In eager single-stream decoding, the CPU launches
   every kernel of every block while the GPU reads the block's weights. Suppose
   each of $L$ blocks of width $d$ holds $12d^2$ bf16 weights and launches
   $K = 12$ kernels per token at $h = 8$ µs of host time per kernel.
    1. Show that whether host launch time or weight-read time binds is
       independent of $L$, and find the crossover width $d^\ast$ on the RTX 4090
       and on the B200.
    1. Evaluate both bounds for GPT-2 Small ($d = 768$, $L = 12$) on the
       RTX 4090. Which bound binds?
    1. What does the shift in $d^\ast$ from the RTX 4090 to the B200 imply for
       the importance of CUDA graph capture-and-replay ([Section 13.3](#sec_compilation))
       on faster GPUs?

6. [code] **Block-shuffled gather.** ● Repeat the gather benchmark of
   [The Memory Hierarchy](#subsec_hw-bytes), but permute contiguous blocks of $k$ elements
   for $k \in \\{1, 2, 4, \ldots, 1024\\}$ instead of individual elements. Plot
   the achieved bandwidth against block size in bytes, and compare the
   crossover size with the 32-byte sector size and the kilobyte scale of a
   DRAM row.

7. **Latency hiding.** ● Apply Little's law ([The GPU](#subsec_hw-gpu)) to
   memory latency hiding:
    1. Compute the bytes in flight needed to saturate the B200's 8 TB/s HBM at
       250 ns latency, and compare with the 250 KB of the RTX 4090. What does
       the ~$2\times$ generational growth of bandwidth at nearly constant DRAM
       latency imply for the parallelism kernels must expose?
    1. In pointer chasing, each load's address depends on the previous load,
       allowing only one request in flight per chain. On a CPU with 90 ns DDR5
       latency and 64-byte cache lines, compute the bandwidth of a single
       chain and the number of independent chains required to saturate a
       0.5 TB/s socket.

[Discussions](https://d2l.discourse.group/t/36788)

## Computation Graphs and Compilation <a id="sec_compilation" name="sec_compilation"></a>

In [Section 13.1](#sec_perf_model), the eight-operation activation chain `gelu_ish`
took eight to nine times as long as a single addition on the same tensor: each
operation ran as a separate GPU kernel that read its inputs from DRAM and
wrote its output back (18 array transfers instead of 2). On a small tensor,
the same chain is slow for a second reason: every operation is dispatched from
Python, and the host takes longer to launch each kernel than the GPU takes to
run it.

Both costs stem from *eager execution*, which runs operations one at a time as
Python reaches them. Handing the whole program to a compiler before execution
addresses both: *operation fusion* merges elementwise chains into a single
kernel that reads the input once and writes the output once (curing the
bandwidth-bound cost), and *kernel replay* records a sequence of kernel
launches and replays them with a single host call (curing the overhead-bound
cost). A large compute-bound matrix product gains from neither on its own,
though compiling the elementwise operations around it still pays off.

<a id="compilation-compute-graphs-and-compilation" name="compilation-compute-graphs-and-compilation"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="compilation-compute-graphs-and-compilation-1" name="compilation-compute-graphs-and-compilation-1"></a>

```python
import os
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

### Graph Capture <a id="subsec_comp-capture" name="subsec_comp-capture"></a>

#### Computation Graphs <a id="subsec_comp-graph" name="subsec_comp-graph"></a>

The operations of a neural network form a directed *computation graph* whose
nodes are primitive operations and whose edges carry tensors
([Figure: The computation graph of a two-layer network with a loss](#fig_compute_graph)). While eager autograd ([Section 1.5](06_chapter_preliminaries-02-calculus.md#sec_autograd))
records a backward tape during the forward pass, that record arrives too late
to optimize the forward pass itself: by the time the tape exists, every
operation has already paid host dispatch time $h$ and made its own round trip
through GPU memory. Optimizing the program requires *graph capture*—obtaining
the computation graph before the operations execute.

![The computation graph of a two-layer network with a loss. Automatic
differentiation walks it backward; a compiler that has the whole graph
before the forward pass can rewrite it.](img/mdl-perf-compute-graph.svg)

<a id="fig_compute_graph" name="fig_compute_graph"></a>

#### Tracing <a id="tracing" name="tracing"></a>

Modern frameworks capture graphs by *tracing*: running the Python function
once on symbolic *placeholders* that carry shape and dtype but no concrete
numerical values ([Figure: Graph capture](#fig_compile_pipelines)). Every tensor operation on
a placeholder is recorded as a node in the graph, while ordinary Python control
flow that depends only on static shapes or loop bounds unrolls during tracing.
A compiler then lowers the captured graph into fused GPU kernels and caches
them for future calls with matching input shapes and dtypes.

![Graph capture. The first call traces the function on placeholders; a
compiler turns the recorded graph into kernels, which later calls with the
same shapes and dtypes reuse. A branch on a tensor's value cannot be
recorded, and a new shape or dtype may start a new
capture.](img/mdl-perf-compile-pipelines.svg)

<a id="fig_compile_pipelines" name="fig_compile_pipelines"></a>

In PyTorch, `torch.compile` intercepts Python bytecode via TorchDynamo
(Ansel et al., 2024), traces tensor operations into a graph, uses
AOTAutograd to capture the backward graph ahead of time, and compiles both
into fused Triton and C++ kernels via Inductor. Dynamo attaches *guards* on
input shapes and dtypes so subsequent calls jump straight to the compiled
kernels when guards pass.

#### Branches on Values <a id="branches-on-values" name="branches-on-values"></a>

Because placeholders carry no numerical values, a tracer cannot evaluate a
data-dependent Python branch such as `if x.sum() > 0:`. A capture system has
three possible responses:

1. **Freeze** the branch taken by a concrete example input—fast, and silently wrong when future inputs should take the other
   branch.
2. **Refuse** with an error, requiring the programmer to express the branch as
   a graph primitive: either a *select* (which evaluates both branches and
   picks one) or a *conditional op*.
3. **Fall back** to Python by inserting a *graph break*: end the first graph
   at the condition, let Python evaluate the branch on the materialized value,
   and resume in a second compiled graph.

Branches on static tensor shapes (`if x.shape[0] > 4:`) are known at trace
time and require no special handling. Let us see how our framework handles a
data-dependent branch.

<a id="compilation-capture-two-philosophies-1" name="compilation-capture-two-philosophies-1"></a>

```python
def f(x):
    x = x * 2
    if x.sum() > 0:        # Python needs the value of this comparison
        return x + 1
    return x - 1

explanation = torch._dynamo.explain(f)(torch.randn(8, device=d2l.try_gpu()))
print(f'graphs: {explanation.graph_count}, '
      f'breaks: {explanation.graph_break_count}')
for graph in explanation.graphs:
    print(graph.code.strip())
```

By default, `torch.compile` inserts a graph break: Graph 1 computes `x * 2`
and `x.sum() > 0`, returns control to Python to evaluate the `if`, and
dispatches Graph 2 for the chosen branch. Passing `fullgraph=True` (or using
`torch.export`) refuses graph breaks instead, while rewriting the branch with
`torch.where(x.sum() > 0, x + 1, x - 1)` captures a single graph.
The older `torch.jit.trace` freezes the branch of its example input.

#### Shapes and Recompilation <a id="shapes-and-recompilation" name="shapes-and-recompilation"></a>

Because compilers specialize kernels to tensor shapes (tile sizes, loop
bounds, memory layouts), changing input shapes—such as a short final minibatch
of an epoch or variable sequence lengths—triggers recompilation unless the
compiler generalizes to symbolic dimensions. In practice, we either pad inputs
to a small set of bucketed shapes or mark varying axes as dynamic.

<a id="compilation-capture-two-philosophies-2" name="compilation-capture-two-philosophies-2"></a>

```python
compilations = []
def recording_backend(gm, example_inputs):  # Called once per compilation
    compilations.append(gm)
    return gm.forward                       # Run the captured graph as is

g = torch.compile(lambda x: torch.sin(x) + 1, backend=recording_backend)
for n in (8, 8, 16, 32):
    g(torch.ones(n, device=d2l.try_gpu()))
print(f'compilations: {len(compilations)}')
print(compilations[-1].code.strip())
```

Dynamo compiles on the first call ($n = 8$), reuses that graph on the second
call ($n = 8$), and upon seeing $n = 16$ recompiles with a symbolic dimension
(`SymInt` `s77`), which then handles $n = 32$ without further compilation.

### Operation Fusion <a id="subsec_comp-fusion" name="subsec_comp-fusion"></a>

#### Counting Memory Traffic <a id="counting-memory-traffic" name="counting-memory-traffic"></a>

In eager execution, `gelu_ish(x)` runs eight elementwise kernels (six unary
ops that each read one array and write one, plus two binary ops that each read
two arrays and write one), moving $10 + 8 = 18$ arrays of size $nb$ bytes. A
fused kernel reads `x` once, holds all seven intermediate values in registers,
and writes the output once ([Figure: Memory traffic of `gelu_ish`](#fig_fusion)), cutting memory traffic by

$$
\frac{\textrm{bytes moved, eager}}{\textrm{bytes moved, fused}} =
\frac{(10 + 8)\\, n b}{(1 + 1)\\, n b} = 9.
$$

Because even the fused kernel performs only ~12 FLOPs per 8 bytes in fp32
($I \approx 1.5 \ll 82$ FLOP/byte), both versions are bandwidth-bound and
fusion should speed up `gelu_ish` by roughly $9\times$.

![Memory traffic of `gelu_ish`. Eager execution runs eight kernels that
read ten arrays and write eight; the fused kernel reads the input once,
keeps the seven intermediate results in registers, and writes the result
once.](img/mdl-perf-fusion.svg)

<a id="fig_fusion" name="fig_fusion"></a>

<a id="compilation-what-the-compiler-does-fusion" name="compilation-what-the-compiler-does-fusion"></a>

```python
x = torch.randn(4000, 4000, device=d2l.try_gpu())
compiled = torch.compile(d2l.gelu_ish)
assert torch.allclose(d2l.gelu_ish(x), compiled(x), atol=1e-6)  # Same answer
arrays_moved = {'eager': 18, 'compiled': 2}  # In units of x.nbytes
for desc, fn in (('eager', d2l.gelu_ish), ('compiled', compiled)):
    b = d2l.Benchmark(lambda: fn(x), desc=desc)
    print(f'{b}, {arrays_moved[desc] * x.nbytes / b.time / 1e9:.0f} GB/s')
```

Both versions stream through memory at 0.6–0.9 TB/s, and the compiled version
runs $8\times$ to $11\times$ faster—right around the $9\times$ byte-count
prediction—simply by eliminating 16 of the 18 DRAM transfers.

How much does activation fusion matter inside a Transformer block? In a
1B-parameter GPT of width $d = 2048$ and FFN hidden width $4d = 8192$ in bf16,
an unfused 8-op activation on $M$ tokens moves $18 \cdot 4dM \cdot 2 = 144\\,dM$
bytes, while the two surrounding FFN matrix products perform
$2 \cdot 2 \cdot M \cdot d \cdot 4d = 16\\,d^2M$ FLOPs. Their time ratio is
independent of the token count $M$:

$$
\frac{t_\textrm{activation}}{t_\textrm{products}} =
\frac{144\\, dM/\beta}{16\\, d^2 M/P} = \frac{9 I^\ast}{d} \approx 0.72
$$

for $I^\ast = 164$ FLOP/byte and $d = 2048$. Unfused, the activation takes nearly
three quarters as long as the two matrix products; fused, under a tenth.

#### Fusion Patterns <a id="fusion-patterns" name="fusion-patterns"></a>

Compilers routinely fuse two patterns:

* **Elementwise chains** (activations, residual adds, dropout masks, optimizer
  updates), where each thread computes element $i$ of the output in registers.
* **Row reductions** (softmax, LayerNorm, RMSNorm), where each row fits in
  on-chip SRAM so the kernel reads the row once, computes the reduction and
  normalization on chip, and writes the output once.

Compilers do not invent new algorithms: they cannot speed up a compute-bound
matrix product, nor can they discover tiled algorithms like FlashAttention
([Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale), (Dao et al., 2022)), which avoids
materializing the $T \times T$ attention matrix via online softmax rescaling
(written by hand in CUDA or Triton (Tillet et al., 2019)).

### Compiling a Training Step <a id="subsec_comp-wholestep" name="subsec_comp-wholestep"></a>

Now let us compile a complete training step—forward pass, squared loss,
backward pass, and SGD update—for a 4-layer MLP of width 1,024 with `gelu_ish`
activations on a batch of 512 examples.

<a id="compilation-compiling-a-training-step-1" name="compilation-compiling-a-training-step-1"></a>

```python
class MLP(nn.Module):
    """Linear layers with the gelu_ish chain between them."""
    def __init__(self, width=1024, depth=4):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(width, width)
                                    for _ in range(depth))

    def forward(self, X):
        for layer in self.layers[:-1]:
            X = d2l.gelu_ish(layer(X))
        return self.layers[-1](X)

def train_step(net, X, Y, lr=0.1):  # Forward, backward, SGD update
    loss = ((net(X) - Y) ** 2).mean()
    grads = torch.autograd.grad(loss, list(net.parameters()))
    with torch.no_grad():
        for p, g in zip(net.parameters(), grads):
            p -= lr * g
    return loss
```

Let us predict the step time. The four forward products and seven backward
products (the first layer needs no input gradient) perform ~$11 \times 2
\cdot 512 \cdot 1024^2 \approx 1.2 \times 10^{10}$ FLOPs (0.14 ms at 82.6
TFLOP/s in tf32), while reading and
updating the 16 MiB of parameters moves ~96 MiB (0.10 ms at 1 TB/s), for
**~0.25 ms** of actual device work. Eager execution, however, issues over 100
individual operations at $h \ge 10$ µs each (> 1 ms of host launch overhead),
making the eager step overhead-bound.

Because compilation costs $t_\textrm{compile}$ on the first call and saves
$t_\textrm{eager} - t_\textrm{compiled}$ per step, it breaks even after

$$
n^\ast = \frac{t_\textrm{compile}}{t_\textrm{eager} - t_\textrm{compiled}}
$$

<p align="right">(13.3.1)</p>

<a id="eq_compile_break_even" name="eq_compile_break_even"></a>

steps.

<a id="compilation-whole-step-compilation-measured" name="compilation-whole-step-compilation-measured"></a>

```python
net = MLP().to(d2l.try_gpu())
X, Y = (torch.randn(512, 1024, device=d2l.try_gpu()) for _ in range(2))
compiled_step = torch.compile(train_step)
t_first = d2l.Benchmark(lambda: compiled_step(net, X, Y),
                        warmup=0, repeats=1).time  # Includes compilation
t_eager = d2l.Benchmark(lambda: train_step(net, X, Y)).time
t_compiled = d2l.Benchmark(lambda: compiled_step(net, X, Y)).time
saved = t_eager - t_compiled  # Per step; a difference of two short times
print(f'first call: {t_first:.1f} s\n'
      f'eager: {1000 * t_eager:.2f} ms, compiled: {1000 * t_compiled:.2f} ms\n'
      'break-even: ' + (f'about {float(f"{t_first / saved:.1g}"):,.0f} steps'
                        if saved > 0 else 'never, compiled is not faster'))
# explain is internal to torch; it clears the compile cache and recompiles
print('graphs:', torch._dynamo.explain(train_step)(net, X, Y).graph_count)
```

Default `torch.compile` speeds up the step by less than $2\times$, remaining
5–10× above the 0.25 ms of device work: `torch.autograd.grad` causes a graph
break between the forward/backward pass and the parameter update, and
Inductor's generated wrapper still launches each kernel individually from
Python.

### Kernel Replay <a id="subsec_comp-overhead" name="subsec_comp-overhead"></a>

Fusion cannot merge matrix multiplications, and when the remaining kernels are
short, per-kernel host launches dominate step time. Consider a stack of 60
bias-free linear layers of width 256 with $\tanh$ activations on a batch of 64
examples (120 operations per call). Each layer performs only $8.4 \times 10^6$
FLOPs and moves 384 KiB (< 0.5 µs on the roofline, and ~4–5 µs of actual
device execution, at ~1–3 µs per kernel above the hardware kernel-start floor), whereas eager
execution pays $h$ per operation ($120\\,h$ in total).

To eliminate per-kernel host dispatch, NVIDIA GPUs support *CUDA graphs*: the
runtime records the sequence of kernel launches and their fixed buffer
addresses once, then replays the entire sequence with a single host launch.
Because buffer addresses and shapes are baked into the recording, inputs are
copied into fixed buffers before replay and outputs are overwritten on the
next replay.

![Host and device timelines for a stack of short kernels. With one launch
per kernel, the GPU waits for the host before every kernel and idles in
between. A CUDA graph replays the whole sequence after a single launch, so
the kernels run back to back.](img/mdl-perf-kernel-replay.svg)

<a id="fig_kernel_replay" name="fig_kernel_replay"></a>

[Figure: Host and device timelines for a stack of short kernels](#fig_kernel_replay) compares the two timelines. The kernels
themselves take the same time in both; what the replay removes is the idle
time between them.

<a id="compilation-the-overhead-regime-capture-and-replay" name="compilation-the-overhead-regime-capture-and-replay"></a>

```python
deep = nn.Sequential(*[m for _ in range(60)  # 120 operations per call
                       for m in (nn.Linear(256, 256, bias=False), nn.Tanh())])
deep = deep.to(d2l.try_gpu())
x = torch.randn(64, 256, device=d2l.try_gpu())

fused = torch.compile(deep)  # Inductor kernels, launched one at a time
replayed = torch.compile(deep, mode='reduce-overhead')  # As a CUDA graph
with torch.no_grad():  # Inference: every call is a complete step
    fused(x)
    replayed(x)  # Compiles and warms up; the next call records
    times = {}
    for desc, f in (('eager', deep), ('compiled', fused),
                    ('reduce-overhead', replayed)):
        t = times[desc] = d2l.Benchmark(lambda: f(x), repeats=100).time
        print(f'{desc}: {1000 * t:.2f} ms/call, '
              f'{1e6 * t / 120:.1f} µs per operation')
    # The kernels of the compiled stack, against the time of a call
    d2l.show_profile(d2l.kernel_times(lambda: fused(x)),
                     1000 * times['compiled'], rows=3)
```

Default `torch.compile` (`fused`) is barely faster than eager execution:
because Inductor delegates the matrix products to cuBLAS, it cannot fuse the
$\tanh$ into them, and it still launches all kernels one by one from Python
(leaving the GPU busy for only ~15% of the call). Enabling CUDA graphs via
`mode='reduce-overhead'` replays the entire sequence in one launch, cutting
the call time by ~$7\times$ down to the ~0.3 ms of actual GPU execution.

Applying `mode='reduce-overhead'` to the MLP training step of
[Compiling a Training Step](#subsec_comp-wholestep) similarly cuts the step time to under a
millisecond, with the GPU busy for the predicted 0.25 ms and the remainder
spent in Python at the `autograd.grad` graph break.

<a id="compilation-replaying-the-training-step" name="compilation-replaying-the-training-step"></a>

```python
replayed_step = torch.compile(train_step, mode='reduce-overhead')
t = d2l.Benchmark(lambda: replayed_step(net, X, Y)).time
busy = sum(d2l.kernel_times(lambda: replayed_step(net, X, Y)).values())
print(f'training step, reduce-overhead: {1000 * t:.2f} ms/call, '
      f'GPU busy {busy:.2f} ms')
```

### Limits of Compilation <a id="subsec_comp-hurts" name="subsec_comp-hurts"></a>

Compilation pays off only when a program runs for more than $n^\ast$ steps and
spends significant time in bandwidth-bound chains or host-launch overhead.
Keep three practical caveats in mind:

* **Branches on tensor values:** Logging a scalar loss, testing
  `if loss < 0.1:`, or data-dependent indexing (`x[x > 0]`) forces graph
  breaks or errors. Keep host reads outside compiled functions and express
  in-graph branches with `where` / `select` or `cond`.
* **Changing shapes:** Variable sequence lengths or a short final minibatch in
  an epoch can trigger repeated recompilations. Drop or pad the final
  minibatch, and bucket variable-length sequences.
* **Debugging:** Compiled kernels do not execute line-by-line in Python.
  Verify and debug in eager mode first, then compile.

### Summary <a id="summary-3" name="summary-3"></a>

Eager execution runs one operation at a time, paying host dispatch latency $h$
per kernel and a DRAM round trip per elementwise operation. Tracing captures a
computation graph on symbolic placeholders ahead of execution; data-dependent
branches must be rewritten with select/conditional primitives or incur graph
breaks, and shape changes trigger recompilation unless dimensions are
symbolic. Operation fusion merges elementwise chains and on-chip row
reductions into single kernels—cutting `gelu_ish` memory traffic and run time
ninefold—while CUDA graph replay eliminates per-kernel host launch overhead
for small models and batches.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. [code] **Value-dependent branches.** The function `f` of
   [Graph Capture](#subsec_comp-capture) breaks the graph at its `if`.
    1. Compile `f` with `fullgraph=True` and read the error. Rewrite the
       branch with `torch.cond`, verify with `torch._dynamo.explain` that it
       captures one graph, and compare `torch.cond` with `torch.where`.
    1. Time the compiled original and the compiled `torch.where` version with
       `d2l.Benchmark` on an 8-element input and on a $4000 \times 4000$
       input, and explain the difference at each size.
    1. Describe a pair of branches where `torch.where` (which evaluates both
       branches) costs more than a graph break.

2. [code] **Shape changes.** `torch.compile` guards on input shapes and
   recompiles when a guard fails ([Graph Capture](#subsec_comp-capture)).
    1. Compile `torch.tanh(x) * 2 + 1` with `recording_backend` and call it on
       vectors of lengths $8, 16, 32, \ldots, 8192$. Count the compilations and
       inspect the reasons with `torch._logging.set_logs(recompiles=True)`.
    1. Repeat with `dynamic=False` and with
       `torch._dynamo.mark_dynamic(x, 0)` before the first call. How many
       compilations occur in each case, and when is `mark_dynamic` preferable?

3. [code] **Fusion behind a matrix product.** ● Compilation leaves a large
   matrix product unchanged but fuses the elementwise chain following it.
   Consider `gelu_ish(a @ a)` for an $n \times n$ bf16 matrix `a` on a GPU
   with peak $P$, bandwidth $\beta$, and ridge point $I^\ast = P/\beta$. Model
   the product as compute-bound ($2n^3/P$ seconds) and the chain as
   bandwidth-bound ($m = 18$ arrays of $n^2$ elements of $b = 2$ bytes in
   eager mode versus 2 arrays when fused).
    1. Derive the speedup bound $S(n)$ of compiled over eager execution in
       terms of $n, m, b, I^\ast$, evaluate it on the RTX 4090 ($I^\ast \approx 164$)
       at $n = 1024, 4096, 16384$, and find the $n$ at which $S(n) = 1.1$.
    1. Measure the eager and compiled times of `gelu_ish(a @ a)` for
       $n = 256, 512, \ldots, 8192$, plot the measured speedup against $S(n)$,
       and explain where they differ.

4. **Fusing a reduction.** ● A numerically stable row-wise softmax over an
   $R \times d$ fp32 matrix can be written as five eager operations: row max,
   subtraction, exponential, row sum, and division.
    1. Count the DRAM reads and writes (keeping terms proportional to $Rd$)
       for five eager kernels versus a single fused kernel that holds each row
       in SRAM, and state the bandwidth-bound speedup factor.
    1. When a row exceeds SRAM capacity, find the minimum number of passes for
       a fused kernel that computes the max and sum in separate passes versus
       an online single-pass reduction maintaining $m_j = \max(m_{j-1}, x_j)$
       and $s_j = s_{j-1} e^{m_{j-1} - m_j} + e^{x_j - m_j}$. Verify that
       $s_d = \sum_{j=1}^d e^{x_j - m_d}$.

5. [code] **Compiling the optimizer.** ● Rewrite the step of
    [Compiling a Training Step](#subsec_comp-wholestep) using `torch.optim.Adam` (`zero_grad`,
    `backward`, `step`).
    1. Inspect the step with `torch._dynamo.explain`: how many graphs does it
       capture, and where does it break?
    1. Count the minimum parameter-sized arrays read and written by one SGD
       update versus one Adam update ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)), time eager and
       compiled steps for both optimizers, and explain why compiling the
       update gains more for one than the other.

6. [code] **Overhead crossover.** ● Using the 60-layer stack of
   [Kernel Replay](#subsec_comp-overhead), investigate where kernel replay ceases to
   matter:
    1. Time eager and replayed execution for depths $L \in [10, 200]$ at width
       256, fit $t(L) = c + sL$, and compare the slopes.
    1. Predict from $\max(\textrm{FLOPs}/P, \textrm{bytes}/\beta) = h$ the
       width at which one layer's matrix product takes as long to execute as
       to launch. Then measure eager and replayed times at depth 60 for widths
       from 64 to 4,096 and compare the crossover width with your prediction.
    1. Profile the eager stack with `d2l.kernel_times` and `d2l.show_profile`,
       and compare its busy device share and per-launch wall time against the
       compiled profile.

[Discussions](https://d2l.discourse.group/t/36789)

## Memory and Precision <a id="sec_memory_precision" name="sec_memory_precision"></a>

The previous sections asked how fast a training step runs; a step that does not
fit in GPU memory does not run at all. Our 1B-parameter GPT trained with Adam
in fp32 stores four fp32 values per parameter—the weight, its gradient, and
Adam's two moment estimates—consuming $16N \approx 15.1$ GiB of a 24 GiB
RTX 4090 before reading a single token. The remaining ~9 GiB must hold the
*activations* saved by the forward pass for backpropagation, which take
several megabytes per token. As a result, only two or three sequences of 1,024
tokens fit on the card, whereas large language models train on global batches
of half a million to several million tokens (Brown, 2020).

The memory of a training step consists of a fixed parameter term proportional
to $N$ and an activation term proportional to the number of tokens $n$. In
this section we count both for our GPT, verify the count against measured peak
memory, and study three techniques that act on the activation term or the
micro-batch size: *mixed precision* (computing in 16 bits), *activation
checkpointing* (recomputing activations during the backward pass instead of
storing them), and *gradient accumulation* (splitting a large global batch
into sequential micro-batches). None of the three shrinks the $16N$ bytes of
parameter state; dividing that state across GPUs is the subject of
[Section 13.7](#sec_sharding).

<a id="memory-precision-memory-and-precision" name="memory-precision-memory-and-precision"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="memory-precision-memory-and-precision-1" name="memory-precision-memory-and-precision-1"></a>

```python
import os
import re
from torch.utils.checkpoint import checkpoint
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

### Memory of a Training Step <a id="subsec_mp-anatomy" name="subsec_mp-anatomy"></a>

#### Memory per Parameter <a id="memory-per-parameter" name="memory-per-parameter"></a>

Parameter memory depends on the optimizer: plain fp32 SGD stores a weight and
gradient (8 bytes/parameter), SGD with momentum adds a velocity (12 bytes),
and Adam stores two moment estimates (**16 bytes/parameter**,
[Memory During Training](10_chapter_builders-guide.md#subsec_memory_during_training)). Mixed-precision training keeps all
four in fp32 and holds a 16-bit weight copy during the step (**18
bytes/parameter**).

Our reference model is `d2l.GPT` ([Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt)) with width $d = 2048$, 16
heads, $L = 18$ pre-norm SwiGLU blocks, vocabulary $V = 50{,}257$, and learned
positional embeddings. Each block holds ~$12d^2 \approx 50$M parameters
(~0.9B across 18 blocks, plus ~0.1B in the tied token embedding). Inspecting
the model on a meta/shape-only device confirms $N$ without allocating 4 GB of
weights ([Counting Without Allocating](10_chapter_builders-guide.md#subsec_count_without_alloc)):

<a id="memory-precision-memory-per-parameter" name="memory-precision-memory-per-parameter"></a>

```python
config = dict(vocab_size=50257, num_hiddens=2048, num_heads=16,
              num_blks=18, pos='learned')
with torch.device('meta'):  # Shapes and dtypes only, no data
    model = d2l.GPT(**config)
N = d2l.num_params(model)
print(f'{N / 1e9:.2f} billion parameters, 16N = {16 * N / 2**30:.1f} GiB')
```

#### Memory per Token <a id="memory-per-token" name="memory-per-token"></a>

During the forward pass, layers save intermediate activations needed by the
backward pass; during the backward pass, these activations are freed layer by
layer as parameter gradients are produced ([Figure: The memory of a training step with Adam, in units of $4N$ bytes](#fig_memory_anatomy)).
Memory therefore peaks at the start of the backward pass.

![The memory of a training step with Adam, in units of $4N$ bytes. The
weights ($4N$) and Adam's moment estimates ($8N$) stay for the whole step.
Activations accumulate during the forward pass and are released during the
backward pass, while the gradients ($4N$) appear. Memory peaks at the start
of the backward pass.](img/mdl-perf-memory-anatomy.svg)

<a id="fig_memory_anatomy" name="fig_memory_anatomy"></a>

Three rules determine what a Transformer block saves for backpropagation:

1. A linear layer $\mathbf{y} = \mathbf{W}\mathbf{x}$ saves its input
   $\mathbf{x}$ (since $\nabla_{\mathbf{W}} = (\nabla_{\mathbf{y}})\mathbf{x}^\top$).
2. An elementwise nonlinearity $f$ saves its input or output.
3. An elementwise product $\mathbf{p} \odot \mathbf{q}$ saves both factors.

Counting per token in units of width $d = 2048$:

* **Attention sublayer:** Pre-attention RMSNorm saves its input ($d$); the QKV
  projection saves the normalized output ($d$); fused causal attention saves
  $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ ($3d$) and its output ($d$, plus only a
  scalar log-normalizer per head and token instead of the $T \times T$ score
  matrix); the output projection saves the attention output ($0$ if aliased, or
  $d$ if copied when merging heads). Total: $6d\text{--}7d$.
* **SwiGLU FFN sublayer:** Pre-FFN RMSNorm saves its input ($d$); the gate and
  up-projections share the normalized output ($d$); $\textrm{SiLU}(\mathbf{g})
  \odot \mathbf{u}$ and the down-projection save the gate $\mathbf{g}$, the
  activated gate $\textrm{SiLU}(\mathbf{g})$, the up-projection $\mathbf{u}$,
  and their product—four vectors of width $\tfrac{8}{3}d \approx 10.7d$.
  Total: ~$12.7d$.

In total, one fused block saves $18.7d\text{--}19.7d \approx \mathbf{20d}$
values per token (**160 KiB** in fp32 at $d = 2048$; compare the $16d$ count
for un-gated GPT-3 blocks in Korthikanti et al. (2022)). Because
fused attention recomputes its $T \times T$ weights on chip during the
backward pass, nothing in this count grows with sequence length $T$. Finally,
the cross-entropy loss saves $V = 50{,}257$ fp32 log-probabilities per token
(**196 KiB**)—more than an entire Transformer block.

To verify this tally empirically, we first define `saved_bytes` to total the
tensor bytes retained for the backward pass of `gpt_loss`:

<a id="memory-precision-memory-per-token-1" name="memory-precision-memory-per-token-1"></a>

```python
def saved_bytes(f, *args):
    """Bytes of the tensors that autograd keeps for the backward pass of f."""
    storages = {}
    def pack(t):  # Called on every tensor saved for the backward pass
        storages[t.untyped_storage().data_ptr()] = (
            t.untyped_storage().nbytes())
        # A detached alias shares the storage. Returning t itself would form
        # a reference cycle between a saved output and the graph that made
        # it, and the graph, with all its tensors, would never be freed
        return t.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        f(*args)
    return sum(storages.values())

def gpt_loss(model, X, bf16=False):
    """Cross-entropy of a GPT's predictions, with the inputs as targets."""
    with torch.autocast(X.device.type, torch.bfloat16, enabled=bf16):
        return F.cross_entropy(model(X).flatten(0, 1), X.flatten())
```

By evaluating `saved_bytes` on 1-block and 2-block GPT models across batch
sizes $b \in \\{1, 2\\}$, `bytes_per_token` isolates the marginal activation
memory per token of a single Transformer block (`block`) from that of the
embeddings, output head, and loss (`head`):

<a id="memory-precision-memory-per-token-2" name="memory-precision-memory-per-token-2"></a>

```python
def bytes_per_token(config, bf16=False, num_steps=1024):
    """Bytes stored per token by one block, and by the rest of a GPT."""
    gpu, per_token = d2l.try_gpu(), []
    for L in (1, 2):  # GPTs with one and with two blocks
        model = d2l.GPT(**{**config, 'num_blks': L}).to(gpu)
        X1, X2 = (torch.randint(0, config['vocab_size'], (b, num_steps),
                                device=gpu) for b in (1, 2))
        per_token.append((saved_bytes(gpt_loss, model, X2, bf16)
                          - saved_bytes(gpt_loss, model, X1, bf16))
                         / num_steps)
    return per_token[1] - per_token[0], 2 * per_token[0] - per_token[1]

block, head = bytes_per_token(config)
print(f'one block: {block / 2**10:.0f} KiB per token '
      f'({block / (4 * config["num_hiddens"]):.1f} fp32 values of width d)')
print(f'embedding, output layer, and loss: {head / 2**10:.0f} KiB per token')
```

Because `scaled_dot_product_attention`, RMSNorm, and SiLU run as single fused
kernels, PyTorch stores exactly the theoretical minimum: $18.7d$ values (149
KiB) per block and 212 KiB for the embedding, output projection, and loss.

#### The Memory Budget <a id="the-memory-budget" name="the-memory-budget"></a>

Combining parameter state ($16N$ bytes when gradients persist across
micro-batches) with $a$ bytes per token per block and $a_\textrm{out}$ bytes
per token for the embedding, output head, and loss yields the step memory
budget for $n$ tokens:

$$
M(n) \approx 16N + n \\, (L a + a_\textrm{out}) \\;\leq\\; M_\textrm{GPU}.
$$

<p align="right">(13.4.1)</p>

<a id="eq_mp-budget" name="eq_mp-budget"></a>

For our 18-block GPT on a 24 GiB card ($16N = 15.1$ GiB, leaving 8.9 GiB for
activations), the raw count predicts:

$La + a_\textrm{out} \approx 2.8$ MiB/token (~3,200 tokens, or 3 sequences of
1,024).

#### Measured Peak Memory <a id="subsec_mp-measuring" name="subsec_mp-measuring"></a>

To see what the backward pass temporarily allocates on top of saved
activations, we measure peak memory above the weights on a 2-block version of
our GPT across 1,024 to 8,192 tokens.

<a id="memory-precision-measuring-memory-1" name="memory-precision-measuring-memory-1"></a>

```python
gpu, V = d2l.try_gpu(), config['vocab_size']
model = d2l.GPT(**{**config, 'num_blks': 2}).to(gpu)
gpt_loss(model, torch.randint(0, V, (1, 1024), device=gpu)).backward()
peaks = {}  # The step above was a warm-up
for n in (1024, 2048, 4096, 8192):  # Tokens per step, in sequences of 1,024
    X = torch.randint(0, V, (n // 1024, 1024), device=gpu)
    model.zero_grad(set_to_none=True)
    peaks[n] = d2l.peak_memory(lambda: gpt_loss(model, X).backward())
    print(f'{n:5d} tokens: peak {peaks[n] / 2**30:.2f} GiB above the weights')
for n in (2048, 4096):  # Growth per token from n to 2n tokens
    slope = (peaks[2 * n] - peaks[n]) / n
    print(f'{n:5d} to {2 * n:5d} tokens: measured {slope / 2**10:.0f} KiB '
          f'per token; counted {(2 * block + head) / 2**10:.0f} KiB')
```

At small sizes fixed overheads still show. Once they are negligible, the peak
grows in proportion to the number of tokens, and the growth per token is the
number to compare with our count.

The measured peak grows by about 905 KiB per token, 393 KiB more than the
511 KiB we counted. The excess arises at the start of the backward pass,
while all forward activations are still live: the cross-entropy backward pass
materializes the gradient with respect to the log-probabilities and the
gradient with respect to the logits—two temporaries of $V = 50{,}257$ fp32
values per token ($8V \approx 393$ KiB/token above the saved-tensor count).

We can visualize the entire allocation timeline of an Adam step on 4,096
tokens using PyTorch's allocator history API:

<a id="memory-precision-measured-peak-memory-1" name="memory-precision-measured-peak-memory-1"></a>

```python
X = torch.randint(0, V, (4, 1024), device=gpu)
opt = torch.optim.Adam(model.parameters())
gpt_loss(model, X).backward()  # A first step creates the moment estimates
opt.step()
opt.zero_grad(set_to_none=True)

# _snapshot, _record_memory_history and the keys of their records are a
# private API of PyTorch 2.11 and may change between versions
events = lambda: torch.cuda.memory._snapshot()['device_traces'][0]
start = torch.cuda.memory_allocated()
torch.cuda.memory._record_memory_history()  # Record from here on
loss = gpt_loss(model, X)
forward_end = len(events())
loss.backward()
backward_end = len(events())
opt.step()
opt.zero_grad(set_to_none=True)
trace = events()
torch.cuda.memory._record_memory_history(enabled=None)
```

Accumulating the signed byte changes (`alloc` minus `free_completed`) across
`trace` and segmenting by `forward_end` and `backward_end` plots the live
memory trajectory across the three phases of the step:

<a id="memory-precision-measuring-memory-2" name="memory-precision-measuring-memory-2"></a>

```python
sign = {'alloc': 1, 'free_completed': -1}  # Other actions change nothing
sizes = torch.tensor([sign.get(e['action'], 0) * e['size'] for e in trace])
series = ((start + sizes.cumsum(0)) / 2**30).tolist()
bounds = [0, forward_end, backward_end, len(trace)]
phases = list(zip(bounds[:-1], bounds[1:]))
d2l.plot([list(range(a, b)) for a, b in phases],
         [series[a:b] for a, b in phases], 'allocation event',
         'allocated (GiB)', legend=['forward', 'backward', 'optimizer step'])
```

The trace starts at $12N$ (weights and two Adam moments), climbs linearly
across the blocks during the forward pass, spikes at the logits and the start
of the backward pass, and steps down as activations are freed and gradients
are allocated.

### Mixed Precision <a id="subsec_mp-mixed" name="subsec_mp-mixed"></a>

Mixed-precision training ([Section 5.5](10_chapter_builders-guide.md#sec_numerics)) keeps master weights,
gradients, optimizer moments, normalizations, the residual stream, and the
loss in fp32 while running matrix multiplications and intermediate activations
in 16-bit floating point (bf16, which shares fp32's 8-bit exponent range and
needs no loss scaling, or fp16 with loss scaling, [Loss Scaling for fp16](10_chapter_builders-guide.md#subsec_loss_scaling)).

Because the two residual-stream inputs to a block's normalizations stay in
fp32 (4 bytes) while the remaining 18 of the ~$20d$ saved values per block
drop to bf16 (2 bytes), a block's saved activations shrink to roughly
$(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$ of their fp32 size:

<a id="memory-precision-mixed-precision-1" name="memory-precision-mixed-precision-1"></a>

```python
block16, head16 = bytes_per_token(config, bf16=True)
print(f'one block: {block16 / 2**10:.0f} KiB per token in bf16, '
      f'{block16 / block:.2f} of fp32')
print(f'embedding, output layer, and loss: {head16 / 2**10:.0f} KiB per token')
```

One block drops to $0.58\text{--}0.60$ of its fp32 activation bytes. However,
holding bf16 copies of the weights during the step increases fixed parameter
memory from $16N = 15.1$ GiB to $18N = 17.0$ GiB, leaving only 7.0 GiB for
activations. The activation savings and extra weight copies largely offset
each other, expanding the maximum token capacity on a 24 GiB card by only
15–27%.

The primary benefit of bf16 mixed precision is speed rather than capacity: on
the RTX 4090, bf16 tensor cores run at 165 TFLOP/s, twice the 82.6 TFLOP/s of
tf32 and fp32. To separate the effect of tensor cores (tf32 vs. scalar fp32)
from the effect of 16-bit operands (bf16 vs. tf32), we benchmark one SGD step
of a compute-bound three-layer MLP of width 8,192 on a batch of 2,048 examples
($1.1 \times 10^{12}$ FLOPs/step: roofline floor 13.3 ms at 82.6 TFLOP/s and
6.7 ms at 165 TFLOP/s, plus ~1.3 ms for the bandwidth-bound SGD update).

<a id="memory-precision-mixed-precision-2" name="memory-precision-mixed-precision-2"></a>

```python
sizes = [(64 * 64, 8192), (8192, 8192), (8192, 10)]  # (inputs, outputs)
mlp = nn.Sequential(nn.Linear(*sizes[0], bias=False), nn.ReLU(),
                    nn.Linear(*sizes[1], bias=False), nn.ReLU(),
                    nn.Linear(*sizes[2], bias=False)).to(gpu)
for layer in mlp[::2]:  # Weights drawn from N(0, 0.02^2)
    nn.init.normal_(layer.weight, std=0.02)
X_mlp = torch.randn(2048, 64 * 64, device=gpu)
y_mlp = torch.randint(0, 10, (2048,), device=gpu)
opt = torch.optim.SGD(mlp.parameters(), lr=0.01)

def step(bf16):
    with torch.autocast(X_mlp.device.type, torch.bfloat16, enabled=bf16):
        l = F.cross_entropy(mlp(X_mlp), y_mlp)
    l.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
```

Next, we count the exact multiply-accumulate operations (`macs`) and total
`flops` for the forward and backward matrix products of the MLP and define
`report` to benchmark each precision format in milliseconds and TFLOP/s:

<a id="memory-precision-mixed-precision-3" name="memory-precision-mixed-precision-3"></a>

```python
# Two FLOPs per multiply-add, in the forward pass, the weight gradients, and
# the input gradients of every layer but the first
macs = sum(i * o for i, o in sizes)  # Per example and pass
flops = 2 * len(X_mlp) * (3 * macs - sizes[0][0] * sizes[0][1])
print(f'{flops:.2e} FLOPs per step')

def report(desc, f):
    """Print the time per call of f and the arithmetic rate it achieves."""
    t = d2l.Benchmark(f).time
    print(f'{desc}: {1000 * t:5.2f} ms, {flops / t / 1e12:3.0f} TFLOP/s')
```

We now run `report` across strict scalar `'fp32'`, tensor-core `'tf32'`, and
mixed-precision `'bf16'`:

<a id="memory-precision-mixed-precision" name="memory-precision-mixed-precision"></a>

```python
torch.set_float32_matmul_precision('highest')  # True fp32
report('fp32', lambda: step(False))
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32
report('tf32', lambda: step(False))
report('bf16', lambda: step(True))
```

True fp32 on scalar units reaches ~60% of its 82.6 TFLOP/s peak because every
multiply-add and address calculation competes for instruction issue slots;
tf32 on the tensor cores reaches ~90% of the same peak, cutting step time by
a third without changing stored types. Moving from tf32 to bf16 speeds up the
step by another $1.5\text{--}1.75\times$ (close to the $6.7 + 1.3 = 8.0$ ms
floor plus update, since the fp32 SGD update and weight casts do not shrink).

### Activation Checkpointing <a id="subsec_mp-checkpointing" name="subsec_mp-checkpointing"></a>

To multiply the number of tokens that fit on a card, a step must store fewer
activations. *Activation checkpointing* ([Activation Checkpointing](10_chapter_builders-guide.md#subsec_activation_checkpointing),
(Chen et al., 2016)) saves only the input of each Transformer block
($d$ fp32 values, or $4d$ bytes per token) during the forward pass and
recomputes the block's internal activations one block at a time during the
backward pass. This trades one extra forward pass (~33% more compute, or $8N$
FLOPs/token instead of $6N$) for reducing peak per-token memory across $L$
blocks from $L a + a_\textrm{out} + \Delta$ to at most

$$
L \cdot 4d + a + a_\textrm{out} + \Delta,
$$

where $a$ is the single block currently being recomputed and $\Delta$ is the
excess of the measured peak over the count ([Measured Peak Memory](#subsec_mp-measuring)).

<a id="memory-precision-activation-checkpointing-1" name="memory-precision-activation-checkpointing-1"></a>

```python
M_gpu, d, L = 24 * 2**30, config['num_hiddens'], config['num_blks']
slope = (peaks[8192] - peaks[4096]) / 4096  # Growth per token, measured
excess = slope - (2 * block + head)  # Measured peak above the count
budgets = {  # Configuration: (fixed bytes, bytes per token at the peak)
    'fp32, count': (16 * N, L * block + head),
    'fp32, measured': (16 * N, L * block + head + excess),
    'bf16, measured': (18 * N, L * block16 + head16 + excess),
    'fp32, checkpointing': (16 * N, L * 4 * d + block + head + excess),
    'bf16, checkpointing': (18 * N, L * 4 * d + block16 + head16 + excess)}
for name, (fixed, per_token) in budgets.items():  # M(n) <= M_gpu
    print(f'{name:19s}: {per_token / 2**20:.2f} MiB per token, room for '
          f'{(M_gpu - fixed) / per_token:6,.0f} tokens')
```

With per-block checkpointing, the 18 blocks together store only
$18 \times 8 = 144$ KiB/token (less than the output layer and loss alone), raising
the token budget more than threefold (to 10,000–15,000 tokens). Notice that under checkpointing, bf16 actually fits *fewer*
tokens than fp32: the extra $2N$ bytes of bf16 weight copies, together with
(in PyTorch) a larger bf16 output layer and loss, outweigh the activation
savings on the single recomputed block. At that point, the
output logits and cross-entropy loss dominate per-token memory; computing the
output projection and loss in token chunks inside a checkpoint of its own
eliminates that bottleneck for only $2dV / (6N) \approx 3\\%$ extra FLOPs
(Exercise [The loss in chunks](#ex_mp-chunked-loss)).

Let us measure per-block checkpointing on a 4-block stack with two 1,024-token
sequences (which should store $5 \times 4d = 40$ KiB/token across the four
block inputs and final output):

<a id="memory-precision-activation-checkpointing" name="memory-precision-activation-checkpointing"></a>

```python
blocks = d2l.GPT(**{**config, 'num_blks': 4}).to(gpu).blks
def stack(H, remat):
    for blk in blocks:
        H = checkpoint(blk, H, use_reentrant=False) if remat else blk(H)
    return H.square().mean()

d = config['num_hiddens']
H1, H2 = (torch.randn(b, 1024, d, device=gpu, requires_grad=True)
          for b in (1, 2))
for remat in (False, True):
    stored = (saved_bytes(stack, H2, remat)
              - saved_bytes(stack, H1, remat)) / 1024
    stack(H2, remat).backward()  # Warm-up; allocates the gradients
    peak = d2l.peak_memory(lambda: stack(H2, remat).backward())
    t = d2l.Benchmark(lambda: stack(H2, remat).backward()).time
    print(f'checkpointing={remat!s:5}: stores {stored / 2**10:4.0f} KiB per '
          f'token, peak {peak / 2**30:.2f} GiB, {1000 * t:.0f} ms per step')
```

Checkpointing reduces the saved tensors to the exact 40 KiB/token predicted,
cuts peak activation memory substantially, and lengthens step time by ~25%
(within the 33% bound of one extra forward pass). Instead of recomputing an
entire block, *selective recomputation* (Korthikanti et al., 2022)
saves the expensive matrix-multiplication outputs and recomputes only cheap
elementwise activations such as the SwiGLU gate product (Exercise
[Selective recomputation](#ex_mp-selective)).

### Gradient Accumulation <a id="subsec_mp-accumulation" name="subsec_mp-accumulation"></a>

To reach a global batch $B_\textrm{global} = m \\, B_\textrm{micro}$ of
hundreds of thousands of tokens without storing more activations, *gradient
accumulation* splits the global batch into $m$ sequential micro-batches,
accumulates their gradients (dividing each micro-batch mean loss by $m$), and
runs the optimizer once at the end.

While gradient accumulation performs the same arithmetic as a single large
batch, each micro-batch after the first reads the running gradient accumulator
and the new gradient and writes their sum ($12N$ bytes of memory traffic),
while the micro-batch itself performs $6Nn$ FLOPs on $n$ tokens. Relative to
peak compute time, this accumulator traffic costs

$$
\frac{12N / \beta}{6Nn / P} = \frac{2 I^\ast}{n},
$$

where $I^\ast = P/\beta$ is the ridge point ([Section 13.1](#sec_perf_model)). For tf32
($I^\ast = 82$) and micro-batches of $n = 1{,}024$ tokens, that overhead is ~16%
on each of the $m - 1$ accumulating micro-batches; at $n = 4{,}096$ tokens, it
drops to 4%.

We verify both numerical equivalence and memory/time overhead on our 2-block
GPT for 4,096 tokens processed as 1 batch versus $m = 4$ micro-batches of
1,024 tokens:

<a id="memory-precision-accumulated-step" name="memory-precision-accumulated-step"></a>

```python
X = torch.randint(0, V, (4, 1024), device=gpu)  # 4,096 tokens per step

def accumulate(model, X, m):
    """Gradient of the loss on X in .grad, accumulated over m micro-batches."""
    model.zero_grad(set_to_none=True)
    for Xb in X.chunk(m):
        (gpt_loss(model, Xb) / m).backward()  # / m: the loss averages

accumulate(model, X, 1)
full = [p.grad.clone() for p in model.parameters()]  # One-batch gradient
for m in (1, 4):
    model.zero_grad(set_to_none=True)
    peak = d2l.peak_memory(accumulate, model, X, m)
    assert max((p.grad - g).norm() / g.norm()
               for p, g in zip(model.parameters(), full)) < 1e-2
    f = lambda: accumulate(model, X, m)
    times = 1000 * np.array([d2l.Benchmark(f).time for _ in range(5)])  # ms
    kernels = d2l.kernel_times(f)        # Device ms per step, per kernel
    busy = sum(kernels.values())
    products = sum(ms for name, ms in kernels.items()
                   if re.search(d2l.PRODUCT_KERNELS, name, re.I))
    print(f'{m} x {4096 // m:4d} tokens: peak {peak / 2**30:.2f} GiB above '
          f'the weights, {np.median(times):.0f} ms per step '
          f'({times.min():.0f} to {times.max():.0f}), device busy '
          f'{busy:.0f} ms\n{"":16s}matrix products {products:.0f} ms, '
          f'other kernels {busy - products:.0f} ms')
```

Peak memory above the weights drops by roughly half (since the $4N = 0.77$ GiB
of persistent gradients remain allocated across micro-batches while activation
memory drops fourfold), and step time increases by 10–20% due to accumulator
additions and slightly lower tensor-core efficiency on smaller micro-batches.
The optimal micro-batch is therefore always the largest one that fits in
memory.

### Choosing a Memory Technique <a id="subsec_mp-ladder" name="subsec_mp-ladder"></a>

[Table: Memory techniques by symptom, with their effect on Eq. 13.4.1 and…](#tab_mp-techniques) summarizes the memory techniques by the symptom
that calls for each.

Memory techniques by symptom, with their effect on [Eq. 13.4.1](#eq_mp-budget) and their cost.

<a id="tab_mp-techniques" name="tab_mp-techniques"></a>

| symptom | technique | effect on memory | cost |
|---|---|---|---|
| matrix products dominate step time | bf16 mixed precision | activations $\times 0.6$, fixed state $+2N$ for weight copies | 8-bit significand rounding (fp16 also needs loss scaling) |
| a useful micro-batch does not fit | activation checkpointing | stored activations per block from $a$ to $4d$ bytes/token | one extra forward pass (~25–33% more time) |
| output layer and loss dominate | chunked cross-entropy loss | $a_\textrm{out}$ and $\Delta$ for one token chunk at a time | one extra pass through the output projection (~3% FLOPs) |
| global batch exceeds micro-batch capacity | gradient accumulation | none; global batch grows $m$-fold | accumulator traffic $2I^\ast/n$; repeated weight reads per micro-batch |
| $16N$ parameter state alone fills the card | sharding weights, gradients, and optimizer state ([Section 13.7](#sec_sharding)) | $16N/k$ on each of $k$ GPUs | inter-GPU collective communication |

For our 1B-parameter GPT on a single RTX 4090, bf16 mixed precision fits two
or three sequences of 1,024 tokens without checkpointing, and accumulating 256
micro-batches reaches a global batch of 524,288 tokens. At $6N$ FLOPs/token,
however, one global step requires $3.2 \times 10^{15}$ FLOPs—at least 19 s per
step on one card, or more than three weeks for 100,000 steps (52B tokens). A
single GPU can hold a step of our GPT, but finishing the run requires multiple
GPUs ([Section 13.5](#sec_multi_gpu)).

### Summary <a id="summary-4" name="summary-4"></a>

Training step memory splits into a fixed parameter term ($16N$ bytes for fp32
Adam, $18N$ with bf16 weight copies) and a per-token activation term. By three
differentiation rules (linear layers keep inputs, elementwise functions keep
inputs or outputs, products keep both factors), a fused SwiGLU Transformer
block stores ~$20d$ values per token, and the cross-entropy loss stores $V$
log-probabilities; the peak can exceed this count by backward temporaries at
the loss, which is why we measure it. Mixed precision accelerates
matrix products on tensor cores while leaving total memory capacity nearly
unchanged; activation checkpointing stores only block inputs ($4d$ bytes/token)
at the cost of ~25% extra time; and gradient accumulation builds large global
batches from micro-batches that fit, adding an accumulator traffic fraction of
$2I^\ast/n$.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_mp-peak" name="ex_mp-peak"></a>**Where the peak lands.** [Figure: The memory of a training step with Adam, in units of $4N$ bytes](#fig_memory_anatomy) places the peak
   of a training step at the start of the backward pass. Consider a stack of
   $n$ identical layers where each layer's parameters occupy $w$ bytes and
   its forward pass stores $a$ bytes of activations. Assume no gradients
   exist when the backward pass starts, and each layer's backward pass frees
   its $a$ bytes of activations and allocates $w$ bytes of parameter
   gradients.
    1. Write the bytes held by activations and gradients after the backward
       pass has processed $j$ of the $n$ layers. Show that the peak lies at
       the start of the backward pass when $a \gt  w$ and at its end when
       $a \lt  w$.
    1. A block of our GPT holds ~$12d^2$ parameters and stores ~$20d$ fp32
       values per token. Above what token count per step does the peak lie at
       the start of the backward pass?
    1. Under gradient accumulation over $m$ micro-batches, the gradients of
       the first micro-batch remain allocated while later micro-batches run.
       Find the peak with accumulation and the values of $m$ for which
       accumulation lowers the peak below a single full-batch step.

2. [code] **Optimizer-step memory.** Build the two-block GPT of
   [Measured Peak Memory](#subsec_mp-measuring) with three `torch.optim.Adam` configurations:
   `foreach=False`, the default, and `fused=True`.
    1. Run two steps with each optimizer. On the second step, measure the
       peak extra bytes allocated during `opt.step()` in units of the gradient
       size $4N$.
    1. Explain the three measurements from how each implementation updates
       parameter tensors (one tensor at a time, batched multi-tensor
       elementwise ops, or a single fused kernel). When can the optimizer step
       set the overall peak of a training step?

3. **Clipping under accumulation.** Gradient clipping to norm $\tau$
   replaces $\mathbf{g}$ by $\mathbf{g} \min(1, \tau / \\|\mathbf{g}\\|)$. Let
   $\mathbf{g}_1, \ldots, \mathbf{g}_m$ be micro-batch gradients scaled by
   $1/m$ so their sum $\mathbf{g}$ is the global-batch gradient.
    1. If a loop clips each $\mathbf{g}_i$ before adding it to the
       accumulator, what is the maximum norm the accumulated gradient can
       reach, and when does per-micro-batch clipping match global clipping?
    1. Under fp16 loss scaling with factor $S$, the accumulator holds
       $S \mathbf{g}$ after the final micro-batch. In what order must the loop
       unscale by $S$, clip, and step? What goes wrong if $S$ changes between
       micro-batches?

4. [code] **fp16 gradient window.** ● The 5-bit exponent of fp16 gives it
   normal numbers from $2^{-14}$ to 65,504 and subnormals down to $2^{-24}$.
   Loss scaling (Micikevicius et al., 2018) multiplies the loss
   by $S$ before `backward()` and divides gradients by $S$ afterward. Using
   `mlp`, `X_mlp`, and `y_mlp` from [Mixed Precision](#subsec_mp-mixed) with true fp32
   reference gradients:
    1. Plot a histogram of $\log_2 |g|$ over all nonzero reference gradient
       entries and find the scale factors $S$ that place 99.9% of scaled
       entries $Sg$ inside the normal range of fp16.
    1. For $S = 2^0, 2^2, \ldots, 2^{24}$, compute gradients under
       `torch.autocast('cuda', dtype=torch.float16)`, unscale by $S$, and plot
       the relative error $\\|\hat{\mathbf{g}} - \mathbf{g}\\| / \\|\mathbf{g}\\|$.
       Repeat with `torch.bfloat16`. In which window of $S$ is fp16 more
       accurate than bf16, and why?
    1. How does the valid window of $S$ shift if the batch size grows from
       2,048 to 32,768?

5. <a id="ex_mp-selective" name="ex_mp-selective"></a>[code] **Selective recomputation.** ● Per-block checkpointing stores only
   each block's input. Passing
   `torch.utils.checkpoint.create_selective_checkpoint_contexts` via the
   `context_fn` argument of `checkpoint` caches the outputs of selected ops
   (such as `torch.ops.aten.mm.default`) and recomputes the rest.
    1. For one block of our GPT, list the saved tensors and the recomputed
       matrix products under three policies: full per-block checkpointing,
       caching every `mm` output, and caching all `mm` outputs except the FFN
       gate and up-projection.
    1. Implement the latter two policies on the 4-block stack of
       [Activation Checkpointing](#subsec_mp-checkpointing) and compare saved bytes/token, peak
       memory, and step time.

6. <a id="ex_mp-chunked-loss" name="ex_mp-chunked-loss"></a>[extended] **The loss in chunks.** ●● Under per-block checkpointing, the
   output layer and cross-entropy loss of our GPT store more memory per token
   than all 18 blocks combined because the loss materializes $V = 50{,}257$
   log-probabilities and their gradients per token.
    1. Write the output projection and cross-entropy loss to process tokens in
       chunks of size $n_c = 1024$, wrapping each chunk in a checkpoint so
       that logits and log-probabilities exist for only one chunk at a time.
       Verify that the loss and gradients match the unchunked version.
    1. Predict the maximum micro-batch size of our 18-block GPT on a 24 GiB
       card with per-block checkpointing and the chunked loss, and measure the
       per-token memory slope and step time on the 2-block GPT.

[Discussions](https://d2l.discourse.group/t/36790)

## Multi-GPU from First Principles <a id="sec_multi_gpu" name="sec_multi_gpu"></a>

Every training run so far has used one GPU, even though our build workstation
holds four. The simplest way to use all $k$ GPUs is *data parallelism*: give
every GPU a full replica of the model and $1/k$ of each minibatch, sum the
resulting gradients across GPUs with an *allreduce*, and apply the same
parameter update on every card.

On our workstation, inter-GPU communication travels over PCIe 4.0 staged
through host DRAM ([Links between GPUs](#subsec_hw-interconnects)), capping each link at a
nominal 32 GB/s—roughly $30\times$ slower than a card's 1 TB/s on-board
memory. A second GPU can shorten a step only if the computation it takes over
lasts longer than the gradient exchange (and host dispatch overhead) it adds.
In this section we build data parallelism by hand, derive the *ring allreduce*
algorithm used by collective communication libraries, and construct a cost
model that predicts multi-GPU step times from individually measured constants.
We test our model on LeNet on Fashion-MNIST, whose tiny steps expose fixed
host and communication overheads starkly.

<a id="multiple-gpus-multi-gpu-from-first-principles" name="multiple-gpus-multi-gpu-from-first-principles"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="multiple-gpus-multi-gpu-from-first-principles-1" name="multiple-gpus-multi-gpu-from-first-principles-1"></a>

```python
import os
import time
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

In PyTorch, we also enable tf32 matrix multiplications and cuDNN convolution
autotuning so that fixed-shape kernels run at their steady-state speed:

<a id="multiple-gpus-multi-gpu-from-first-principles-2" name="multiple-gpus-multi-gpu-from-first-principles-2"></a>

```python
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True  # Time convolution algorithms per shape
```

### Three Ways to Split <a id="subsec_mg-splitting" name="subsec_mg-splitting"></a>

A model and its minibatch can be partitioned across devices in three basic ways
([Figure: Three ways to split a model across two devices, with the cells of…](#fig_splitting)):

* **Data parallelism** replicates the model on every device, splits the
  minibatch across devices, and sums gradients once per step. It works for any
  model that fits on a single GPU, though every device still holds all $16N$
  bytes of fp32 Adam training state ([Section 13.4](#sec_memory_precision)).
* **Pipeline parallelism** splits the layer stack across devices, passing
  activations forward and gradients backward at stage boundaries
  (Exercise [Data versus pipeline parallelism](#ex_mg-pipeline)).
* **Tensor parallelism** splits individual weight matrices across devices
  (like AlexNet across two 3 GB GPUs in 2012
  (Krizhevsky et al., 2012)), communicating several times per
  layer (Exercise [Tensor versus data parallelism](#ex_mgp-tensor) in [Section 13.7](#sec_sharding)).

![Three ways to split a model across two devices, with the cells of each
device in its own color: replicate the model and split the batch (data
parallel); split the layer stack (pipeline parallel); split every layer's
width (tensor parallel).](img/mdl-perf-splitting.svg)

<a id="fig_splitting" name="fig_splitting"></a>

### Data Parallelism by Hand <a id="subsec_mg-byhand" name="subsec_mg-byhand"></a>

One data-parallel step on $k$ devices has four stages
([Figure: One data-parallel step on two GPUs](#fig_data_parallel)): split the minibatch into $k$ equal shards;
compute each shard's gradient on its own device; sum the $k$ gradients via an
allreduce so every device holds the sum; and apply the identical parameter
update on every device. Because all replicas start from identical parameters
and apply identical updates, they remain synchronized without ever re-copying
weights.

![One data-parallel step on two GPUs. Split the minibatch, run identical
forward and backward passes on each replica, sum the gradients with an
allreduce, then apply the identical update
everywhere.](img/mdl-perf-data-parallel.svg)

<a id="fig_data_parallel" name="fig_data_parallel"></a>

#### The Model and the Data <a id="the-model-and-the-data" name="the-model-and-the-data"></a>

We write LeNet ([Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet), with ReLU activations and He
initialization) as a function of an explicit list of parameter tensors so
every cross-device copy is visible. Its 61,706 fp32 parameters occupy 247 KB,
and the 60,000 Fashion-MNIST training images occupy 188 MB—small enough to
keep a copy of the dataset on each GPU so host data loading never enters our
timings.

<a id="multiple-gpus-data-parallelism-by-hand-1" name="multiple-gpus-data-parallelism-by-hand-1"></a>

```python
def new_params():
    """LeNet's parameters on the CPU: He-initialized weights, zero biases."""
    params = []
    for shape in [(6, 1, 5, 5), (16, 6, 5, 5), (120, 400), (84, 120),
                  (10, 84)]:
        fan_in = math.prod(shape[1:])
        params += [torch.randn(shape) * math.sqrt(2 / fan_in),
                   torch.zeros(shape[0])]
    return params

def lenet(params, X):
    W1, b1, W2, b2, W3, b3, W4, b4, W5, b5 = params
    H = F.avg_pool2d(F.relu(F.conv2d(X, W1, b1, padding=2)), 2)
    H = F.avg_pool2d(F.relu(F.conv2d(H, W2, b2)), 2).flatten(1)
    H = F.relu(F.linear(H, W3, b3))
    H = F.relu(F.linear(H, W4, b4))
    return F.linear(H, W5, b5)

def to_device(split, device):
    """A whole Fashion-MNIST split on `device`: images in [0, 1], labels."""
    return split.data.to(device).unsqueeze(1) / 255, split.targets.to(device)
```

We verify that at least two GPUs are available, replicate the Fashion-MNIST
training split onto both devices (`train_data`), and draw a single shared
parameter initialization `base` for all experiments below:

<a id="multiple-gpus-the-model-and-the-data-1" name="multiple-gpus-the-model-and-the-data-1"></a>

```python
assert d2l.num_gpus() >= 2, 'This section needs two GPUs'
data = d2l.FashionMNIST()
devices = [d2l.try_gpu(i) for i in range(2)]
train_data = [to_device(data.train, d) for d in devices]  # A copy each
test_data = to_device(data.val, devices[0])
base = new_params()          # One initialization for every run below
print(f'{sum(p.numel() for p in base)} parameters in {len(base)} tensors; '
      f'images {tuple(train_data[0][0].shape)} on each of 2 devices')
```

#### Broadcast and Allreduce <a id="broadcast-and-allreduce" name="broadcast-and-allreduce"></a>

*Broadcast* copies initial parameters to every device once; *allreduce* sums
one tensor per device and leaves the total on every device.

We write a simple *star* allreduce (device 0 gathers and sums all tensors,
then copies the sum back).

<a id="multiple-gpus-data-parallelism-by-hand-2" name="multiple-gpus-data-parallelism-by-hand-2"></a>

```python
def broadcast(params, device):
    """A copy of every tensor in `params` on `device`, ready for autograd."""
    return [p.to(device, copy=True).requires_grad_() for p in params]

def allreduce(data):
    """Sum the tensors in `data`, one per device, onto every device."""
    for i in range(1, len(data)):    # Star: collect and add on device 0 ...
        data[0] += data[i].to(data[0].device)
    for i in range(1, len(data)):    # ... then copy the sum back
        data[i].copy_(data[0])
```

We can test `allreduce` by placing `[1.0, 1.0]` on device 0 and `[2.0, 2.0]` on
device 1 and checking that both devices receive the elementwise sum
`[3.0, 3.0]`:

<a id="multiple-gpus-data-parallelism-by-hand-3" name="multiple-gpus-data-parallelism-by-hand-3"></a>

```python
x = [torch.full((1, 2), i + 1.0, device=d) for i, d in enumerate(devices)]
print('before:', [x_j.tolist() for x_j in x])
allreduce(x)
print('after: ', [x_j.tolist() for x_j in x])
```

#### The Data-Parallel Step <a id="the-data-parallel-step" name="the-data-parallel-step"></a>

With $k$ equal-sized shards, the average of the $k$ per-shard mean-loss
gradients equals the full-minibatch gradient (Exercise
[Gradient normalization](#ex_mg-normalization)). Because every allreduce call incurs a fixed
latency regardless of message size, we concatenate LeNet's 10 gradient tensors
into a single flat vector and perform one allreduce per step. Passing
`communicate=False` skips the allreduce so we can time pure device computation.

<a id="multiple-gpus-data-parallelism-by-hand-4" name="multiple-gpus-data-parallelism-by-hand-4"></a>

```python
def shard_grads(params, data, idx):
    """Gradient of the mean loss on each device's share of the minibatch
    `idx` (example indices), as one flat vector per device."""
    grads = []
    for ps, (X, y), i in zip(params, data, idx.chunk(len(params))):
        i = i.to(X.device, non_blocking=True)  # Don't wait for the device
        F.cross_entropy(lenet(ps, X[i]), y[i]).backward()
        grads.append(torch.cat([p.grad.flatten() for p in ps]))
        for p in ps:
            p.grad = None              # The next backward starts from zero
    return grads

def train_step(params, data, idx, lr, communicate=True):
    """One data-parallel SGD step on the minibatch `idx`; without
    communication, every device steps on its own shard's gradient."""
    grads = shard_grads(params, data, idx)
    if communicate:
        allreduce(grads)               # One message per device and step
    with torch.no_grad():
        for ps, g in zip(params, grads):
            for p, g_p in zip(ps, g.split([p.numel() for p in ps])):
                p -= lr / len(params) * g_p.view_as(p)  # Mean of k grads
```

#### A One-Step Check <a id="a-one-step-check" name="a-one-step-check"></a>

Before timing anything, we verify that one data-parallel step on two GPUs
produces the same parameter update as one step on a single GPU over the same
256 examples (using strict fp32 arithmetic so convolution algorithm differences
under tf32 do not mask bugs such as forgetting to divide by $k$).

<a id="multiple-gpus-data-parallelism-by-hand-7" name="multiple-gpus-data-parallelism-by-hand-7"></a>

```python
idx = torch.randperm(len(data.train))[:256]
updates = []
torch.set_float32_matmul_precision('highest')  # True fp32 in matmuls ...
with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):  # ... convs
    for k in (1, 2):
        params = [broadcast(base, d) for d in devices[:k]]
        train_step(params, train_data[:k], idx, lr=0.2)
        updates.append([p.detach().cpu() - b
                        for p, b in zip(params[0], base)])
torch.set_float32_matmul_precision('high')
largest = max(u.abs().max() for u in updates[0])
diff = max((u1 - u2).abs().max() for u1, u2 in zip(*updates))
print(f'largest update {largest:.1e}, largest difference {diff:.1e}')
```

The single-GPU and two-GPU updates agree to fp32 rounding error (~$10^{-7}$).

### Ring Allreduce <a id="subsec_mg-ring" name="subsec_mg-ring"></a>

A star allreduce routes all traffic through device 0, forcing the hub to send
and receive $(k-1)S$ bytes for a gradient of size $S$. The hub's load grows
with every device we add, while each of the other devices handles only $S$
bytes in each direction ([Figure: Traffic of a star and of a ring allreduce for $k = 4$](#fig_star_vs_ring), left).

![Traffic of a star and of a ring allreduce for $k = 4$. The star's hub
sends and receives $(k-1)S$ bytes; in a ring every device sends and receives
$2(k-1)S/k$ bytes, less than $2S$ for any
$k$.](img/mdl-perf-star-vs-ring.svg)

<a id="fig_star_vs_ring" name="fig_star_vs_ring"></a>

*Ring allreduce* (Patarasuk & Yuan, 2009; Sergeev & Del-Balso, 2018) removes
the hub. It arranges the $k$ devices in a logical ring and distributes the
traffic evenly among them, splitting each device's $S$-byte gradient into $k$
chunks of $S/k$ bytes and running two phases of $k - 1$ steps each
([Figure: Ring allreduce on four GPUs, computed step by step](#fig_ring_allreduce)):

1. **Reduce-scatter:** In each of $k - 1$ steps, every device sends one chunk
   to its successor and adds the chunk received from its predecessor into its
   local copy. After $k - 1$ steps, each device holds the complete sum for one
   distinct chunk.
2. **All-gather:** Over another $k - 1$ steps, the finished chunks circulate
   around the ring until every device holds all $k$ summed chunks.

Each device sends $(k-1)S/k$ bytes per phase, or in total

$$
\frac{2(k-1)}{k}\\, S \quad\textrm{bytes per device.}
$$

<p align="right">(13.5.1)</p>

<a id="eq_ring_traffic" name="eq_ring_traffic"></a>

Per-device traffic is $S$ at $k = 2$ and stays strictly below $2S$ no matter
how many devices join the ring. Moreover, the two phases are useful
independently: sharded training ([Section 13.7](#sec_sharding)) uses reduce-scatter
to partition summed gradients and all-gather to assemble sharded weights.

![Ring allreduce on four GPUs, computed step by step. Reduce-scatter
accumulates one chunk per device around the ring; all-gather then
distributes the finished chunks. Each cell counts how many of the four
contributions a chunk holds, so a chunk holding 4 is complete. An
outlined cell is the chunk that a GPU received in that step, and the ring
in the last panel shows which GPU sends to which.](img/mdl-perf-ring-allreduce.svg)

<a id="fig_ring_allreduce" name="fig_ring_allreduce"></a>

We implement the two-phase ring in NumPy, tracking both the accumulated chunks
on each device and the total bytes `sent` per device:

<a id="multiple-gpus-ring-allreduce-1" name="multiple-gpus-ring-allreduce-1"></a>

```python
def ring_allreduce(xs):
    """Ring allreduce of the vectors xs, one per device; returns every
    device's result and the bytes that each device sent."""
    k = len(xs)
    chunks = [np.array_split(x.copy(), k) for x in xs]  # chunks[j][c]
    sent = 0
    for s in range(k - 1):  # Reduce-scatter: add the received chunk
        msgs = [chunks[j][(j - s) % k].copy() for j in range(k)]
        for j, msg in enumerate(msgs):
            chunks[(j + 1) % k][(j - s) % k] += msg
        sent += msgs[0].nbytes
    for s in range(k - 1):  # All-gather: replace by the received chunk
        msgs = [chunks[j][(j + 1 - s) % k].copy() for j in range(k)]
        for j, msg in enumerate(msgs):
            chunks[(j + 1) % k][(j + 1 - s) % k] = msg
        sent += msgs[0].nbytes
    return [np.concatenate(c) for c in chunks], sent
```

Testing `ring_allreduce` on random 1,024-float vectors across
$k \in \\{2, 4, 8, 16\\}$ devices confirms that every device receives the exact
sum while sending $2(k-1)S/k$ bytes:

<a id="multiple-gpus-ring-allreduce-2" name="multiple-gpus-ring-allreduce-2"></a>

```python
rng = np.random.default_rng()
for k in (2, 4, 8, 16):
    xs = [rng.standard_normal(1024, dtype=np.float32) for _ in range(k)]
    results, sent = ring_allreduce(xs)
    correct = all(np.allclose(r, sum(xs), atol=1e-5) for r in results)
    print(f'k = {k:2d}: every device holds the sum: {correct}; '
          f'sent per device: {sent / xs[0].nbytes:.2f} S')
```

While per-device bytes stay bounded by $2S$, a ring executes $2(k-1)$
sequential hops, each paying per-hop start-up latency. For small messages on
many GPUs, collective libraries switch to $\log_2 k$-depth tree algorithms
(Exercise [Latency in the allreduce](#ex_mg-latency)).

### Communication Cost and Scaling <a id="subsec_mg-accounting" name="subsec_mg-accounting"></a>

#### A Cost Model for One Step <a id="a-cost-model-for-one-step" name="a-cost-model-for-one-step"></a>

Using the latency–bandwidth model (Hockney, 1994; Thakur et al., 2005),
each allreduce call pays a fixed start-up latency $\alpha$ plus a time
$\beta_{\textrm{link}}$ per byte sent by each device (the inverse of the
allreduce *bus bandwidth*). Without overlap, a step on $k$ devices with global
batch $B$ and $c$ allreduce calls takes

$$
t_{\textrm{step}}(k) \approx t_{\textrm{compute}}(B/k) + c\\,\alpha +
\frac{2(k-1)}{k}\\,S\\,\beta_{\textrm{link}},
$$

<p align="right">(13.5.2)</p>

<a id="eq_dp_cost" name="eq_dp_cost"></a>

where $c = 0$ at $k = 1$. A second device shortens the step only if
$t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) \gt  c\alpha + S\\,\beta_{\textrm{link}}$.

#### Latency and Bandwidth of the Allreduce <a id="latency-and-bandwidth-of-the-allreduce" name="latency-and-bandwidth-of-the-allreduce"></a>

We measure $\alpha$ with a 1-float allreduce and $\beta_{\textrm{link}}$ with
a $2^{26}$-float (268 MB) allreduce on two GPUs:

<a id="multiple-gpus-the-accounting" name="multiple-gpus-the-accounting"></a>

```python
def allreduce_time(n, devices, calls):
    """Seconds per allreduce of n floats per device."""
    x = [torch.zeros(n, device=d) for d in devices]
    return d2l.Benchmark(lambda: allreduce(x), warmup=10 * calls,
                         repeats=3 * calls, devices=devices).time

alpha = allreduce_time(1, devices, calls=100)  # Our star: two copies in turn
n = 2**26                                # 64M floats ...
S = 4 * n                                # ... 268 MB (256 MiB) per device
beta_link = (allreduce_time(n, devices, calls=3) - alpha) / S  # s per byte
print(f'alpha = {1e6 * alpha:.0f} us, beta_link = {1e9 * beta_link:.2f} '
      f'ns/byte (bus bandwidth {1e-9 / beta_link:.1f} GB/s)')
```

To test whether [Eq. 13.5.2](#eq_dp_cost) predicts the benefit of gradient fusion, we
allreduce LeNet's 10 gradient tensors ($S = 247$ KB total) separately
($c = 10$) versus concatenated into a single flat vector ($c = 1$), which
should differ by $9\alpha$:

<a id="multiple-gpus-latency-and-bandwidth-of-the-allreduce-1" name="multiple-gpus-latency-and-bandwidth-of-the-allreduce-1"></a>

```python
grads = [[torch.zeros_like(p, device=d) for p in base] for d in devices]
flat = [torch.cat([g.flatten() for g in G]) for G in grads]
def separately():
    for g in zip(*grads):              # One allreduce per tensor
        allreduce(list(g))
n_bytes, c = flat[0].nbytes, len(base)
for name, f, calls in (('separately', separately, c),
                       ('at once', lambda: allreduce(flat), 1)):
    t = d2l.Benchmark(f, warmup=1000, repeats=300, devices=devices).time
    print(f'{name:10s}: {1e6 * t:4.0f} us measured, '
          f'{1e6 * (calls * alpha + n_bytes * beta_link):4.0f} us predicted')
```

For a 247 KB gradient, nine extra message envelopes ($9\alpha$) cost more than
all the bytes inside them—which is why production data-parallel libraries pack
small gradients into large buckets before communicating
([Section 13.6](#sec_multi_gpu_concise)).

#### LeNet on One and Two GPUs <a id="lenet-on-one-and-two-gpus" name="lenet-on-one-and-two-gpus"></a>

Before running LeNet on two GPUs, let us profile its local work on one GPU for
a minibatch of 256 examples:

<a id="multiple-gpus-lenet-on-one-and-two-gpus-2" name="multiple-gpus-lenet-on-one-and-two-gpus-2"></a>

```python
params = [broadcast(base, devices[0])]
step = lambda: train_step(params, train_data[:1], idx, 0.2, communicate=False)
t = d2l.Benchmark(step, warmup=500, repeats=150, devices=devices[:1]).time
d2l.show_profile(d2l.kernel_times(step, steps=100), 1e3 * t, rows=4)
```

The GPU is idle for most of the step: LeNet at batch size 256 is
overhead-bound, so its step time equals the host dispatch time
$h_{\textrm{step}}$. Consequently, halving the batch from 256 to 128 on one
GPU barely changes the step time, whereas driving two GPUs from one host thread
takes roughly $2 h_{\textrm{step}}$ ([Figure: A host-bound step on two GPUs, drawn as one host that issues the work…](#fig_one_launcher)):

<a id="multiple-gpus-lenet-on-one-and-two-gpus-1" name="multiple-gpus-lenet-on-one-and-two-gpus-1"></a>

```python
params, t_local = [broadcast(base, d) for d in devices], {}
for k, b in ((1, 256), (1, 128), (2, 128)):
    t_local[k, b] = d2l.Benchmark(
        lambda: train_step(params[:k], train_data[:k], idx[:k * b], 0.2,
                           communicate=False),
        warmup=500, repeats=150, devices=devices[:k]).time
    print(f'{k} GPU(s), {b} examples each: {1e3 * t_local[k, b]:.2f} ms')
```

Incorporating the single-host dispatch floor $k\\,h_{\textrm{step}}$ alongside
the device compute time $t_{\textrm{dev}}(B/k)$ refines [Eq. 13.5.2](#eq_dp_cost) to

$$
t_{\textrm{step}}(k) \approx \max\bigl(k\\,h_{\textrm{step}},\\;
t_{\textrm{dev}}(B/k)\bigr) + c\\,\alpha +
\frac{2(k-1)}{k}\\,S\\,\beta_{\textrm{link}}.
$$

<p align="right">(13.5.3)</p>

<a id="eq_dp_one-launcher" name="eq_dp_one-launcher"></a>

![A host-bound step on two GPUs, drawn as one host that issues the work of
GPU 0 and then that of GPU 1. Each GPU idles while the host serves the
other, so a step whose kernels are short takes about $2h_{\textrm{step}}$
of host time plus the exchange.](img/mdl-perf-one-launcher.svg)

<a id="fig_one_launcher" name="fig_one_launcher"></a>

To test both predictions end to end, we write a training loop `train` that runs
one epoch per pre-generated example permutation in `orders` and returns the
average step time (excluding the first epoch) and validation accuracy:

<a id="multiple-gpus-data-parallelism-by-hand-5" name="multiple-gpus-data-parallelism-by-hand-5"></a>

```python
def train(params, train_data, test_data, orders, batch_size=256, lr=0.2):
    """Data-parallel SGD on the devices that hold `params` and `train_data`,
    one epoch per example order; returns seconds per step, test accuracy."""
    devices = [X.device for X, _ in train_data]
    times = []
    for order in orders:
        t0 = time.perf_counter()
        for idx in order.split(batch_size):
            train_step(params, train_data, idx, lr)
        for d in devices:  # Wait until every device has finished
            torch.cuda.synchronize(d)
        times.append((time.perf_counter() - t0)
                     / math.ceil(len(order) / batch_size))
    X, y = test_data
    with torch.no_grad():
        acc = (lenet(params[0], X).argmax(1) == y).float().mean().item()
    return sum(times[1:]) / (len(times) - 1), acc
```

We now run `train` for five epochs at global batch size 256 on $k \in \\{1, 2\\}$
GPUs and compare the measured two-GPU step time `t_step[2]` against both the
naive prediction [Eq. 13.5.2](#eq_dp_cost) and the single-launcher model
[Eq. 13.5.3](#eq_dp_one-launcher):

<a id="multiple-gpus-data-parallelism-by-hand-6" name="multiple-gpus-data-parallelism-by-hand-6"></a>

```python
orders, t_step = [torch.randperm(len(data.train)) for _ in range(5)], {}
for k in (1, 2):
    params = [broadcast(base, d) for d in devices[:k]]
    t_step[k], acc = train(params, train_data[:k], test_data, orders)
    print(f'{k} GPU(s): {1e3 * t_step[k]:.2f} ms per step, '
          f'test accuracy {acc:.2f}')
exchange = alpha + n_bytes * beta_link    # One allreduce of the gradient
print(f'2 GPUs predicted: {1e3 * (t_local[1, 128] + exchange):.2f} ms per '
      f'step by eq_dp_cost, {1e3 * (2 * t_step[1] + exchange):.2f} ms with '
      f'one launcher')
```

Both runs reach the same test accuracy, and [Eq. 13.5.3](#eq_dp_one-launcher)
accurately predicts the two-GPU slowdown: at batch 256, LeNet's gradient
exchange is tiny (~0.1 ms), and the bottleneck is feeding two GPUs from a
single host launcher.

#### Strong and Weak Scaling, and Larger Minibatches <a id="strong-and-weak-scaling-and-larger-minibatches" name="strong-and-weak-scaling-and-larger-minibatches"></a>

Multi-GPU benchmarks follow one of two conventions: *strong scaling* holds the
global batch $B$ fixed as $k$ grows (aiming to finish the same step faster),
whereas *weak scaling* holds the per-GPU batch $b$ fixed so the global batch
grows as $kb$ (aiming for $k\times$ throughput in examples/s, though larger
global batches alter optimization dynamics, [Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size)).
Strong scaling is the regime of *Amdahl's law* (Amdahl, 1967): the part
of the step that does not parallelize, here the host launcher and the
gradient exchange, caps the speedup however many GPUs we add. Weak scaling is
the regime of *Gustafson's law* (Gustafson, 1988): when the work grows
with the number of processors, the serial part shrinks relative to it, and
throughput can keep growing.

By [Eq. 13.5.3](#eq_dp_one-launcher), a second GPU improves weak-scaling throughput
($2\\,t(1)/t(2) \gt  1$) when

$$
\max\bigl(2h_{\textrm{step}},\\; t_{\textrm{dev}}(b)\bigr) + \alpha +
S\\,\beta_{\textrm{link}} \\;\lt \\;
2\max\bigl(h_{\textrm{step}},\\; t_{\textrm{dev}}(b)\bigr).
$$

A second GPU never helps when $t_{\textrm{dev}}(b) \le h_{\textrm{step}}$; once
$t_{\textrm{dev}}(b)$ outgrows $2h_{\textrm{step}}$ and the exchange time, the
speedup approaches 2. We test this across $b \in \\{256, 4096, 32768\\}$
examples per GPU:

<a id="multiple-gpus-larger-minibatches" name="multiple-gpus-larger-minibatches"></a>

```python
for b in (256, 4096, 32768):                # Examples per GPU
    batch = torch.randint(len(data.train), (2 * b,))  # With replacement
    steps = [lambda k=k: train_step(params[:k], train_data[:k],
                                    batch[:k * b], 0.2) for k in (1, 2)]
    times = [[], []]                        # Three timed windows per k,
    for w in range(3):                      # taken in turn for k = 1 and 2
        for k in (1, 2):
            params = [broadcast(base, d) for d in devices]  # Equal replicas
            times[k - 1].append(d2l.Benchmark(
                steps[k - 1], warmup=10 if w == 0 else 0,
                repeats=max(20, 2**18 // b), devices=devices[:k]).time)
    t = np.median(times, axis=1)
    t_dev = sum(d2l.kernel_times(steps[0]).values()) / 1e3
    if b == 256:              # The host sets this step's time (profile above)
        h_step = t[0]
    predicted = 2 * t[0] / (max(2 * h_step, t_dev) + exchange)
    speedups = 2 * np.array(times[0]) / np.array(times[1])
    print(f'b = {b:5d}: 1 GPU {1e3 * t[0]:6.2f} ms (device busy '
          f'{1e3 * t_dev:5.2f} ms), 2 GPUs {1e3 * t[1]:6.2f} ms\n'
          f'           speedup {predicted:.2f} predicted, '
          f'{2 * t[0] / t[1]:.2f} measured '
          f'(windows {speedups.min():.2f} to {speedups.max():.2f})')
```

At $b = 256$ the second GPU gives no speedup; at $b = 32{,}768$ device work
far exceeds $2h_{\textrm{step}}$ and the 247 KB gradient exchange, nearly
doubling throughput as predicted.

### Summary <a id="summary-5" name="summary-5"></a>

Data parallelism replicates the model on $k$ devices, computes gradients on
$1/k$ of the minibatch per device, and sums gradients via an allreduce before
updating. Ring allreduce decomposes the sum into a reduce-scatter followed by
an all-gather, sending $2(k-1)S/k \lt  2S$ bytes per device across $2(k-1)$ hops.
Our step cost model [Eq. 13.5.3](#eq_dp_one-launcher) combines device compute time,
single-host dispatch overhead $k\\,h_{\textrm{step}}$, per-call latency
$c\alpha$, and bandwidth cost $2(k-1)S\beta_{\textrm{link}}/k$, explaining why
concatenating small gradient tensors saves $9\alpha$ and why a second GPU only
speeds up training once per-GPU device compute outlasts both host dispatch and
communication.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_mg-pipeline" name="ex_mg-pipeline"></a>**Data versus pipeline parallelism.** Consider a stack of $L$ bias-free
   linear layers of width $d$ in fp32 trained on two GPUs with batch size $B$.
   Data parallelism allreduces all weight gradients; two-stage pipeline
   parallelism ([Figure: Three ways to split a model across two devices, with the cells of…](#fig_splitting)) places $L/2$ layers on each GPU and
   sends $B \times d$ activations forward and gradients backward across the
   cut.
    1. Count the bytes transferred per step in each scheme, evaluate both for
       $L = 32, d = 4096, B = 256$, and find the condition on $(B, L, d)$ for
       data parallelism to move fewer bytes.
    1. When the batch is split into $m$ pipeline micro-batches
       (Huang et al., 2019), derive the bubble (idle) fraction of
       each GPU in a two-stage pipeline and evaluate it for $m = 1$ and
       $m = 8$.

2. <a id="ex_mg-normalization" name="ex_mg-normalization"></a>**Gradient normalization.** Compare two data-parallel gradient recipes over
   $k$ shards of a batch of $B$ examples: Recipe A sums per-example losses on
   each device, sums gradients across devices, and divides by $B$; Recipe B
   averages per-example losses on each device and averages the $k$ device
   gradients.
    1. Show that both yield the exact full-batch mean gradient when all shards
       hold $B/k$ examples.
    1. For a language model averaging loss over tokens, suppose two shards hold
       3,000 and 1,000 tokens. Find the relative weight Recipe B assigns to a
       token in each shard, and modify Recipe B so it is exact for unequal
       token counts.

3. **Strong-scaling speedup.** Model shard compute time as
   $t_{\textrm{compute}}(s) = t_0 + s\\,t_1$ and neglect $\alpha$, so by
   [Eq. 13.5.2](#eq_dp_cost) at fixed global batch $B$:
   $$t_{\textrm{step}}(k) = t_0 + \frac{B\\,t_1}{k} + \frac{2(k-1)}{k}\\,S\\,\beta_{\textrm{link}}.$$
    1. Show that the strong-scaling speedup $R(k) = t_{\textrm{step}}(1) /
       t_{\textrm{step}}(k) \gt  1$ holds for one $k \gt  1$ if and only if it holds
       for all $k \gt  1$, and find $\lim_{k \to \infty} R(k)$.
    1. For $N = 11.2$M fp32 parameters, $t_0 = 2$ ms, $t_1 = 0.2$ ms/example,
       and $B = 256$, evaluate $R(2)$, $R(4)$, and $\lim_{k \to \infty} R(k)$
       at bus bandwidths of 20 GB/s and 5 GB/s, and find the minimum bus
       bandwidth for any speedup.
    1. Recompute $R(4)$ and $\lim_{k \to \infty} R(k)$ at 5 GB/s when gradients
       are communicated in bf16 ($S$ halved).

4. [code] **Ring allreduce by hand.** ●
    1. For $k$ devices holding $S$ bytes each, compare the total bytes moved
       and the bytes sent/received by the busiest device for star versus ring
       allreduce. Predict the ratio of their times when all $k$ bidirectional
       links operate concurrently versus when all transfers share one single
       bus sequentially.
    1. Implement `ring_allreduce(data)` in PyTorch using `chunk` and explicit
       `.to()` copies, verify it against `allreduce` for $k \in \\{2, 3, 4\\}$,
       and benchmark both on 64M floats per device at $k = 2$ and $k = 4$.

5. <a id="ex_mg-latency" name="ex_mg-latency"></a>**Latency in the allreduce.** ● If one hop of $n$ bytes takes
   $\alpha_{\textrm{hop}} + n\\,\beta_{\textrm{link}}$, a $2(k-1)$-step ring
   allreduce takes
   $$t_{\textrm{ring}} = 2(k-1)\left(\alpha_{\textrm{hop}} + \frac{S}{k}\\,\beta_{\textrm{link}}\right),$$
   whereas a binary-tree allreduce (sum up, broadcast down in $2\log_2 k$
   steps of $S$ bytes) takes
   $$t_{\textrm{tree}} = 2\log_2 k \left(\alpha_{\textrm{hop}} + S\\,\beta_{\textrm{link}}\right).$$
    1. Compare how the latency and bandwidth terms of each algorithm scale with
       $k$. For $k = 8$, $\alpha_{\textrm{hop}} = 10$ µs, and bus bandwidth
       20 GB/s, find the crossover message size $S$ below which the tree is
       faster.
    1. At $k = 2$, express the half-performance message size $S_{1/2}$ (where
       fixed latency equals transfer time) in terms of $\alpha$ and
       $\beta_{\textrm{link}}$, evaluate it from your measurements in
       [Communication Cost and Scaling](#subsec_mg-accounting), and compare it with the gradient-bucket
       sizes of [Section 13.6](#sec_multi_gpu_concise).

[Discussions](https://d2l.discourse.group/t/36791)

## Data Parallelism in Practice <a id="sec_multi_gpu_concise" name="sec_multi_gpu_concise"></a>

In [Section 13.5](#sec_multi_gpu), our hand-written data-parallel loop slowed LeNet
down on two GPUs for two reasons: a single Python thread dispatched kernels to
both GPUs sequentially, and the allreduce waited until the entire backward pass
had finished even though the last layers' gradients were ready much earlier.

Production data-parallel tools eliminate both bottlenecks: they either run one
host process per GPU or
compile a single sharded program across all GPUs, and they group gradients into *buckets* whose allreduces start as
soon as each bucket fills during the backward pass. To test how much of the
gradient exchange can be hidden behind backward compute, we move from LeNet to
ResNet-18 on $64 \times 64$ Fashion-MNIST images (2.2G multiply-adds per
image, ~300 training FLOPs per byte of its 45 MB gradient, keeping one RTX 4090 busy for
~100 ms per 256-image step). We verify what the parallel step computes via a
one-step check and measure weak and strong scaling across one, two, and four
GPUs against our cost model.

<a id="multi-gpu-practice-multi-gpu-in-practice" name="multi-gpu-practice-multi-gpu-in-practice"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="multi-gpu-practice-multi-gpu-in-practice-1" name="multi-gpu-practice-multi-gpu-in-practice-1"></a>

```python
import json
import os
import random
import sys
```

### Production Data Parallelism <a id="subsec_mgp-production" name="subsec_mgp-production"></a>

#### The Execution Model <a id="the-execution-model" name="the-execution-model"></a>

Every modern framework drives $k$ GPUs using one of two *single program,
multiple data* (SPMD) designs:

1. **Multi-process ($k$ copies + collective library):** A launcher starts $k$
   independent Python processes—one per GPU, each with its own *rank* in
   $\\{0, \ldots, k-1\\}$ and its own CPU thread—that synchronize gradients
   through NCCL. Any Python code can run inside each process.
2. **Compiler-partitioned single program:** The user writes a single-device
   step and annotates the sharding of its inputs on a device mesh; the
   compiler partitions the computation and inserts and schedules the collective
   operations automatically (Xu et al., 2021).

PyTorch uses the multi-process design: `torchrun` launches $k$ processes and
`DistributedDataParallel` (DDP) wraps the model. Because a notebook is a
single process, our helper `torchrun` writes a self-contained script to a
temporary file, runs `torchrun --standalone --nproc-per-node=k`, and parses
the JSON output of each rank.

<a id="multi-gpu-practice-one-program-per-gpu" name="multi-gpu-practice-one-program-per-gpu"></a>

```python
#@save
import glob
import subprocess
import tempfile

def torchrun(script, nproc, *args, env=None):  #@save
    """Run Python source in nproc processes; return their JSON lines."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'script.py')
        with open(path, 'w') as f:
            f.write(script)
        launcher = os.path.join(os.path.dirname(sys.executable), 'torchrun')
        # Each process prints to a file of its own (--redirects 1), so that
        # the lines of different processes cannot interleave
        run = subprocess.run(
            [launcher, '--standalone', f'--nproc-per-node={nproc}',
             '--log-dir', tmp, '--redirects', '1', path, *map(str, args)],
            capture_output=True, text=True, env={**os.environ, **(env or {})})
        if run.returncode != 0:
            raise RuntimeError(run.stderr[-3000:])
        logs = sorted(glob.glob(f'{tmp}/*/attempt_0/*/stdout.log'),
                      key=lambda log: int(log.split(os.sep)[-2]))  # By rank
        return [json.loads(line) for log in logs for line in open(log)
                if line.startswith('{')]

def init_distributed():  #@save
    """Join the process group of torchrun; return the rank, the number of
    processes, and the GPU of this process."""
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.distributed.init_process_group('nccl', device_id=device)
    return (torch.distributed.get_rank(), torch.distributed.get_world_size(),
            device)
```

#### Overlapping Communication with the Backward Pass <a id="overlapping-communication-with-the-backward-pass" name="overlapping-communication-with-the-backward-pass"></a>

Production frameworks pack gradients into *buckets* of a few tens of megabytes
in reverse layer order (the order in which backpropagation produces them) and
launch each bucket's asynchronous allreduce as soon as its last gradient is
ready (Li et al., 2020) ([Figure: Top: the allreduce waits for the whole backward pass](#fig_ddp_overlap)).

![Top: the allreduce waits for the whole backward pass. Bottom: the
gradients are grouped into buckets, and each bucket's allreduce starts as
soon as the backward pass has produced it. Only the last bucket runs after
the backward pass has ended, and the earlier ones are hidden only if each
allreduce finishes while the backward pass is still
running.](img/mdl-perf-ddp-overlap.svg)

<a id="fig_ddp_overlap" name="fig_ddp_overlap"></a>

Bucket size trades off per-call latency $\alpha$ against overlap: tiny buckets
pay $\alpha$ many times, while a single giant bucket cannot start until the
backward pass finishes. Under the ideal *bucket model* of overlap—assuming
inter-GPU links are fast enough to finish each bucket before the next fills
and that communication does not slow down concurrent backward kernels—every
bucket except the last is hidden behind the backward pass.

DDP closes the first bucket at 1 MiB and subsequent buckets at 25 MiB
(`bucket_cap_mb`). For ResNet-18's 45 MB of gradients, DDP forms three buckets
of ~9, 26, and 9 MB (the final 9 MB bucket holds the early layers, computed
last).

#### The Training Step <a id="the-training-step" name="the-training-step"></a>

We define the small-image ResNet-18 of [Section 7.4](12_chapter_convolutional-modern.md#sec_resnet) (`#@save`d for
[Computer Vision](28_chapter_computer-vision.md#chap_cv)) and count its gradient bytes $S$ (45 MB in fp32):

<a id="multi-gpu-practice-ddp-really-run-1" name="multi-gpu-practice-ddp-really-run-1"></a>

```python
def resnet18(num_classes, in_channels=1):  #@save
    """ResNet-18 for small images: a 3x3 stem without max-pooling, He
    initialization."""
    def stage(num_channels, first=False):
        return [d2l.Residual(num_channels, use_1x1conv=not first,
                             strides=1 if first else 2),
                d2l.Residual(num_channels)]
    net = nn.Sequential(
        # No stem bias: the batch normalization after the conv removes it
        nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64), nn.ReLU(),
        *stage(64, first=True), *stage(128), *stage(256), *stage(512),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, num_classes))
    with torch.no_grad():  # Create the lazy parameters of the blocks
        net.eval()(torch.zeros(1, in_channels, 32, 32))
    for m in net.modules():  # He initialization, zero biases
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return net.train()
```

Next, we load Fashion-MNIST and compute ResNet-18's parameter count
`num_params` and fp32 gradient volume `S`:

We also compute the reverse-order 1 MiB and 25 MiB gradient `buckets` that DDP
packs before launching allreduces.

<a id="multi-gpu-practice-the-training-step-1" name="multi-gpu-practice-the-training-step-1"></a>

```python
d2l.FashionMNIST()                   # Download once, before any process runs
net = resnet18(10)
num_params = d2l.num_params(net)
S = 4 * num_params                   # Gradient bytes in fp32
# DDP's buckets: the gradients in the order in which the backward pass
# produces them, the reverse of the parameters', the first bucket closed
# at 1 MiB and every later one at 25 MiB
buckets, size = [], 0
for p in reversed(list(net.parameters())):
    size += 4 * p.numel()
    if size >= (25 if buckets else 1) * 2**20:
        buckets, size = buckets + [size], 0
buckets += [size] if size else []
last_bucket = buckets[-1]            # Bytes of the bucket sent last
print(f'{num_params / 1e6:.1f}M parameters, S = {S / 1e6:.0f} MB in buckets '
      f'of {", ".join(f"{b / 1e6:.1f}" for b in buckets)} MB')
```

We now define the data-parallel training step on $64 \times 64$ Fashion-MNIST
images:

`TRAIN_DDP` wraps `resnet18` in `DDP` and times `train_step` across processes
(with optional `model.no_sync()` and kernel profiling).

<a id="multi-gpu-practice-ddp-really-run-2" name="multi-gpu-practice-ddp-really-run-2"></a>

```python
TRAIN_DDP = r'''
import contextlib, json, sys, torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from d2l import torch as d2l

rank, k, device = d2l.init_distributed()
torch.backends.cudnn.benchmark = True  # Tune convolutions for fixed shapes
# b examples per GPU and step; sync=0 skips the gradient allreduce, and
# profile=1 also reports the device time per step of NCCL and other kernels
b, num_steps, seed, sync, profile = map(int, sys.argv[1:])
torch.manual_seed(seed)                # The same permutations everywhere

data = d2l.FashionMNIST().train        # A copy on every GPU, at 64 x 64
X = F.interpolate(data.data.to(device)[:, None] / 255, 64, mode='bilinear')
y = data.targets.to(device)
model = DDP(d2l.resnet18(10).to(device), device_ids=[device])
opt = torch.optim.SGD(model.parameters(), lr=0.1)

def minibatches():
    """This process's b examples of every global minibatch of k * b."""
    while True:
        perm = torch.randperm(len(y), device=device)
        for s in range(len(y) // (k * b)):
            yield perm[(s * k + rank) * b:][:b]

def train_step(i):
    opt.zero_grad(set_to_none=True)
    # Under no_sync, which must enclose the forward pass as well, each GPU
    # keeps its own gradient
    with model.no_sync() if not sync else contextlib.nullcontext():
        F.cross_entropy(model(X[i]), y[i]).backward()
    opt.step()

batches = minibatches()
t = d2l.Benchmark(lambda: train_step(next(batches)), warmup=10,
                  repeats=num_steps).time
result = {'rank': rank, 'step_time': t}
if profile:
    kernels = d2l.kernel_times(lambda: train_step(next(batches)))
    result['comm'] = sum(ms for name, ms in kernels.items() if 'nccl' in name)
    result['compute'] = sum(kernels.values()) - result['comm']
print(json.dumps(result))
dist.destroy_process_group()
'''
```

#### A One-Step Check <a id="a-one-step-check-2" name="a-one-step-check-2"></a>

Unlike LeNet, ResNet-18 contains batch normalization ([Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm)),
which normalizes each channel by its minibatch mean and variance. When a
minibatch of 256 examples is split across two GPUs, does each GPU normalize by
its own 128-example shard statistics (matching gradient accumulation over two
128-example micro-batches on one GPU), or do the GPUs synchronize global
256-example statistics across cards? Let us test the two-GPU update against
both single-GPU references.

<a id="multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-5" name="multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-5"></a>

```python
CHECK_DDP = r'''
import copy, json, sys, torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from d2l import torch as d2l

rank, k, device = d2l.init_distributed()
torch.backends.cudnn.allow_tf32 = False  # Full fp32 convolutions
torch.manual_seed(int(sys.argv[1]))      # The same model and data everywhere
X = torch.rand(256, 1, 64, 64, device=device)
y = torch.randint(0, 10, (256,), device=device)
model = d2l.resnet18(10).to(device)
ref = copy.deepcopy(model)               # An unwrapped copy for one GPU

def update(net, shards):
    """Parameter change of one SGD step on the mean loss over the shards."""
    before = [p.detach().clone() for p in net.parameters()]
    for X_j, y_j in shards:
        (F.cross_entropy(net(X_j), y_j) / len(shards)).backward()
    with torch.no_grad():
        for p, b in zip(net.parameters(), before):
            p -= 0.1 * p.grad
    return [p.detach() - b for p, b in zip(net.parameters(), before)]

ddp = update(DDP(model, device_ids=[device]),
             [(X.chunk(k)[rank], y.chunk(k)[rank])])
if rank == 0:
    gap = lambda u: max((a - b).abs().max().item() for a, b in zip(ddp, u))
    halves = update(copy.deepcopy(ref), list(zip(X.chunk(k), y.chunk(k))))
    print(json.dumps({'largest': max(u.abs().max().item() for u in ddp),
                      'full': gap(update(ref, [(X, y)])),
                      'halves': gap(halves)}))
dist.destroy_process_group()
'''
if d2l.num_gpus() >= 2:
    r = d2l.torchrun(CHECK_DDP, 2, random.getrandbits(32))[0]
    print(f"largest update {r['largest']:.1e}\n"
          f"largest difference from one GPU on all 256: {r['full']:.1e}\n"
          f"largest difference from one GPU on two accumulated halves: "
          f"{r['halves']:.1e}")
```

By default, PyTorch DDP normalizes each GPU's shard with local per-shard
statistics—matching the two accumulated halves to ~$10^{-7}$ while differing
from full-batch statistics by several percent (converting to
`nn.SyncBatchNorm` synchronizes global statistics at the cost of extra
collectives; Exercise [Synchronized batch normalization](#ex_mgp-syncbn)).

### Scaling on Four GPUs <a id="subsec_mgp-scaling" name="subsec_mgp-scaling"></a>

We now measure weak scaling (256 examples per GPU) and strong scaling (512
examples globally) across $k \in \\{1, 2, 4\\}$ GPUs.

<a id="multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-4" name="multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-4"></a>

```python
def step_time(k, b, num_steps=50):
    """Seconds per DDP step on k GPUs with b examples per GPU."""
    ranks = d2l.torchrun(TRAIN_DDP, k, b, num_steps, random.getrandbits(32),
                         1, 0)          # Allreduce the gradients, no profile
    return max(r['step_time'] for r in ranks)
```

First we measure $\beta_\textrm{link}$ on a bare 256 MB allreduce through NCCL
and compare two predictions for the exposed communication time
$t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ under weak scaling:

1. **No overlap:** the entire ring allreduce of $S = 45$ MB is exposed
   ($\frac{2(k-1)}{k} S \beta_\textrm{link}$).
2. **Full bucket overlap:** only the final bucket/buffer ($last\\_bucket$) is
   exposed after the backward pass ends.

<a id="multi-gpu-practice-communication-predicted-and-measured-1" name="multi-gpu-practice-communication-predicted-and-measured-1"></a>

```python
ALLREDUCE = r'''
import json, torch
import torch.distributed as dist
from d2l import torch as d2l

_, _, device = d2l.init_distributed()
x = torch.zeros(2**26, device=device)   # 64M floats: 256 MB
t = d2l.Benchmark(lambda: dist.all_reduce(x), repeats=10).time
print(json.dumps({'beta_link': t / x.nbytes}))  # Each GPU sends S at k = 2
dist.destroy_process_group()
'''
def allreduce_beta(env=None):
    """beta_link of a bare 256 MB allreduce on two GPUs: the seconds
    per byte that each GPU sends."""
    return max(r['beta_link'] for r in d2l.torchrun(ALLREDUCE, 2, env=env))
```

Calling `allreduce_beta()` yields the measured link cost `beta_link`, from
which we compute `exposed[k]` for $k \in \\{2, 4\\}$ GPUs under both the
un-overlapped ($2(k-1)S\beta_\textrm{link}/k$) and full-overlap (`last_bucket`)
models:

<a id="multi-gpu-practice-ddp-really-run-5" name="multi-gpu-practice-ddp-really-run-5"></a>

```python
if d2l.num_gpus() >= 2:
    beta_link = allreduce_beta()
    print(f'bus bandwidth = {1e-9 / beta_link:.2f} GB/s '
          f'(beta_link = {1e9 * beta_link:.2f} ns/byte)')
    exposed = {}                   # Predicted exposed seconds per step
    for k in (2, 4):
        ring = 2 * (k - 1) / k     # Bytes that each GPU sends, per byte of S
        exposed[k] = (ring * S * beta_link, ring * last_bucket * beta_link)
        print(f'k={k}: exposed {1e3 * exposed[k][0]:.0f} ms without overlap '
              f'({ring:.1f} S beta_link), {1e3 * exposed[k][1]:.0f} ms with '
              f'full overlap (last bucket)')
```

We now benchmark weak scaling at 256 examples per GPU (`step_time(k, 256)`)
across $k \in \\{1, 2, 4\\}$ GPUs and compare the measured throughput, scaling
efficiency, and exposed overhead `weak[k] - weak[1]` against both predictions:

<a id="multi-gpu-practice-ddp-really-run-3" name="multi-gpu-practice-ddp-really-run-3"></a>

```python
ks = [k for k in (1, 2, 4) if k <= d2l.num_gpus()]
weak = {k: step_time(k, 256) for k in ks}
for k in ks:
    print(f'{k} GPU(s): {k * 256 / weak[k]:5.0f} examples/s, speedup '
          f'{k * weak[1] / weak[k]:.2f}, efficiency {weak[1] / weak[k]:.0%}')
    if k > 1:  # Predicted: the one-GPU step plus the exposed communication
        none, full = (weak[1] / (weak[1] + e) for e in exposed[k])
        print(f'{"":10s}predicted {none:.0%} without overlap, {full:.0%} '
              f'with full overlap; exposed {1e3 * (weak[k] - weak[1]):.0f} ms')
```

At ~2.4 GB/s bus bandwidth, an un-overlapped allreduce of 45 MB takes ~18 ms
on two GPUs and ~28 ms on four. In our weak-scaling measurements, four GPUs
achieve $3.1\text{--}3.3\times$ the throughput of one GPU (77–83% scaling
efficiency)—matching the *no-overlap* prediction closely and falling well
short of the full-overlap bucket prediction.

Under strong scaling (fixed global batch of 512 examples, so each of the $k$
GPUs processes $512/k$ examples while communication volume stays fixed),
efficiency drops further at $k = 4$:

<a id="multi-gpu-practice-ddp-really-run-4" name="multi-gpu-practice-ddp-really-run-4"></a>

```python
strong = {k: step_time(k, 512 // k) for k in ks}
for k in ks:
    print(f'{k} GPU(s), {512 // k} examples each: speedup '
          f'{strong[1] / strong[k]:.2f}, efficiency '
          f'{strong[1] / strong[k] / k:.0%}')
d2l.plot(ks, [ks, [k * weak[1] / weak[k] for k in ks],
              [strong[1] / strong[k] for k in ks]], 'GPUs', 'speedup',
         legend=['linear', 'weak (256 per GPU)', 'strong (512 in all)'],
         fmts=('k:', '-o', '--s'))
```

#### Assumptions of the Bucket Model <a id="assumptions-of-the-bucket-model" name="assumptions-of-the-bucket-model"></a>

Why did overlap hide so little of the communication? The bucket model assumes
that (1) each bucket's allreduce starts during the backward pass, (2) NCCL
runs at its bare benchmark rate, and (3) backward compute kernels do not slow
down when NCCL runs alongside them. Profiling GPU 0 across three configurations—1
GPU, 2 GPUs without communication, and 2 GPUs with communication—tests all
three assumptions:

<a id="multi-gpu-practice-predicted-and-measured-communication-2" name="multi-gpu-practice-predicted-and-measured-communication-2"></a>

```python
def profile_step(k, b, communicate=True):
    """Seconds per DDP step on k GPUs with b examples per GPU, and device
    milliseconds per step on GPU 0 of computation and of NCCL's kernels;
    without communication, every GPU steps on its own shard's gradient."""
    ranks = d2l.torchrun(TRAIN_DDP, k, b, 50, random.getrandbits(32),
                         int(communicate), 1)
    return (max(r['step_time'] for r in ranks), ranks[0]['compute'],
            ranks[0]['comm'])
```

Running `profile_step` at $b = 256$ examples per GPU across the three
configurations—one GPU, two GPUs without gradient synchronization, and two GPUs
with allreduce—separates wall-clock step time into device compute and NCCL
kernel time:

<a id="multi-gpu-practice-predicted-and-measured-communication-1" name="multi-gpu-practice-predicted-and-measured-communication-1"></a>

```python
if d2l.num_gpus() >= 2:
    for k, communicate in ((1, True), (2, False), (2, True)):
        t, compute, comm = profile_step(k, 256, communicate)
        name = f'{k} GPU' + ('s' if k > 1 else '') + (
            '' if communicate else ' without communication')
        print(f'{name + ":":30s}{1e3 * t:6.1f} ms per step; GPU 0 computes '
              f'{compute:6.1f} ms, communicates {comm:5.1f} ms')
```

Two GPUs without communication step at the exact same speed as one GPU, and
NCCL's kernels run for 20–22 ms (matching the 18 ms bare benchmark). What
fails is the third assumption: **when NCCL runs concurrently with the backward
pass, the compute kernels themselves slow down by 8–13 ms**. On GPUs without
peer-to-peer access, NCCL copies data through host memory using its own GPU
SM kernels, which occupy streaming multiprocessors and memory bandwidth that
the backward pass would otherwise use.

An undocumented NCCL flag (`NCCL_SHM_USE_CUDA_MEMCPY=1`, present in
NCCL 2.28–2.30) can offload those host-memory copies to the GPU's DMA copy
engines in bare microbenchmarks:

The same flag deadlocks DDP when its allreduces overlap with backward compute.

<a id="multi-gpu-practice-ddp-really-run-6" name="multi-gpu-practice-ddp-really-run-6"></a>

```python
if d2l.num_gpus() >= 2:
    # An undocumented parameter of NCCL's transport through host memory. It
    # exists in NCCL 2.28.9 (bundled with PyTorch 2.11) and 2.30.4 (with
    # jaxlib 0.12); the library of NCCL 2.31.2 no longer contains it
    beta_ce = allreduce_beta({'NCCL_SHM_USE_CUDA_MEMCPY': '1'})
    print(f'bus bandwidth {1e-9 / beta_link:.2f} GB/s by default, '
          f'{1e-9 / beta_ce:.2f} GB/s with the copy engines '
          f'({beta_link / beta_ce:.1f}x)')
```

On data-center GPUs connected by NVLink (450–900 GB/s per direction,
[Links between GPUs](#subsec_hw-interconnects)), ResNet-18's 45 MB allreduce takes well
under a millisecond and achieves near-linear scaling. Even with ideal scaling,
however, data parallelism still replicates all $16N$ bytes of parameter and
optimizer state on every card; [Section 13.7](#sec_sharding) partitions that state
across GPUs.

### Summary <a id="summary-6" name="summary-6"></a>

Production data parallelism drives $k$ GPUs either via $k$ independent
processes synchronized through NCCL or via a single
compiler-partitioned program, grouping gradients
into buckets of 25–30 MiB to overlap allreduces with the backward pass. A
one-step check against single-GPU references reveals whether batch
normalization uses per-shard statistics or global
statistics via extra collectives. On our four RTX 4090s (communicating through host memory at
2.4 GB/s bus bandwidth), four GPUs deliver $3.1\text{--}3.3\times$ single-GPU
throughput under weak scaling, and kernel profiling shows that SM contention
from host-staged NCCL kernels claws back most of the time saved by overlapping
communication with backward computation.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. [code] **Splitting the data.** In `TRAIN_DDP`, rank $r$ takes the slice
   starting at $(sk + r)b$ in step $s$ from a shared random permutation.
    1. Remove `rank` from this offset so every process takes the same $b$
       examples. Predict how `step_time` at $k = 2$ and the averaged gradient
       behave, and verify by printing a minibatch checksum on each rank.
    1. Restore the offset but give each rank a different random seed. Which
       property of the minibatch split is lost?
    1. Propose a lightweight runtime assertion that catches identical data
       shards across ranks on the first step.

2. **Weak-scaling extrapolation.** Suppose a step on $k$ GPUs takes single-GPU time $t_1$ plus exposed communication proportional to the ring traffic $2(k-1)S/k$.
    1. Express the weak-scaling efficiency $E(k) = t_1 / t_{\textrm{step}}(k)$ in terms of a single constant, calibrate it on the measured $E(2)$, and compare its prediction for $E(4)$ with the measured value in [Scaling on Four GPUs](#subsec_mgp-scaling).
    1. With gradient accumulation over $a$ micro-batches of 256 examples per GPU (communicating only on the last micro-batch), find the smallest $a$ that raises $E(4)$ to 95%, and state how the global batch size changes.

3. <a id="ex_mgp-buckets" name="ex_mgp-buckets"></a>[code] **Bucket size.** ● Model bucket overlap ([Figure: Top: the allreduce waits for the whole backward pass](#fig_ddp_overlap))
   by assuming a backward pass of duration $t_b$ releases $n$ equal buckets at
   times $i\\,t_b/n$ ($i = 1, \ldots, n$), and each bucket's allreduce takes
   $\alpha + \tau/n$ sequentially, where $\tau = S\\,\beta_\textrm{link}$.
    1. Show that the exposed communication after the backward pass finishes is
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\\;
       n\alpha + \tau - \frac{n-1}{n}\\,t_b\Bigr),$$
       and find the optimal $n$ when $\tau \lt  t_b$ versus $\tau \gt  t_b$.
    1. Sweep `bucket_cap_mb` in `DDP` from 1 MB to 100 MB at $k = 2$ and
       compare the measured exposed communication against the model.

4. <a id="ex_mgp-syncbn" name="ex_mgp-syncbn"></a>[code] **Synchronized batch normalization.** ● The one-step check of
   [Production Data Parallelism](#subsec_mgp-production) showed that DDP normalizes each shard with
   local statistics by default.
    1. Convert `model` in `CHECK_DDP` with
       `nn.SyncBatchNorm.convert_sync_batchnorm` before wrapping in `DDP` and
       repeat the check. Which single-GPU reference does it match now?
    1. Count the extra collectives per step added by `SyncBatchNorm`, measure
       `step_time` at $k = 2$ and $k = 4$, and explain why their time exceeds
       their byte volume times $\beta_\textrm{link}$.

[Discussions](https://d2l.discourse.group/t/36792)

## Sharding the Training State <a id="sec_sharding" name="sec_sharding"></a>

In [Section 13.4](#sec_memory_precision), we saw that training with Adam in fp32
stores 16 bytes per parameter—four bytes each for the weight, its gradient,
and Adam's two moment estimates. For our 18-block, 1B-parameter GPT, that
fixed state fills 15.1 GiB of a 24 GiB card before reading a single token, and
data parallelism ([Section 13.5](#sec_multi_gpu), [Section 13.6](#sec_multi_gpu_concise))
replicates all 16 bytes on every GPU. If we double the depth of our GPT to 36
blocks (1.92B parameters, 28.6 GiB of state), data parallelism on four 24 GiB
GPUs cannot train it any more than one GPU can.

Can $k$ GPUs train a model that no single card can hold? They can, because a
GPU needs the full weights of a block only while computing that block's
forward or backward pass, and it never needs the full gradient or full
optimizer state at all. Each of the $k$ GPUs can therefore store $1/k$ of the
weights, gradients, and optimizer moments, gather each block's weights on the
fly just before the block runs, and reduce-scatter each block's gradients as
soon as they are produced.

<a id="sharding-sharding-the-training-state" name="sharding-sharding-the-training-state"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="sharding-sharding-the-training-state-1" name="sharding-sharding-the-training-state-1"></a>

```python
import json
```

We first verify on a meta/shape-only device that the 36-block GPT's $16N$
bytes of training state exceed the 24 GiB capacity of a single RTX 4090:

<a id="sharding-sharding-the-training-state-2" name="sharding-sharding-the-training-state-2"></a>

```python
config = dict(vocab_size=50257, num_hiddens=2048, num_heads=16,
              num_blks=36, pos='learned')
k = 2                       # GPUs, from the all-gather below on
with torch.device('meta'):  # Shapes and dtypes only, no data
    N = d2l.num_params(d2l.GPT(**config))
print(f'{N / 1e9:.2f} billion parameters, 16N = {16 * N / 2**30:.1f} GiB')
if d2l.num_gpus():
    total = torch.cuda.mem_get_info()[1]
    print(f'one GPU holds {total / 2**30:.1f} GiB')
```

### Partitioning the Optimizer State, Gradients, and Weights <a id="subsec_mgp-fsdp" name="subsec_mgp-fsdp"></a>

In standard data parallelism, all $k$ GPUs hold identical copies of Adam's
moment estimates and perform identical optimizer updates. The *ZeRO*
(*Zero Redundancy Optimizer*) family (Rajbhandari et al., 2020)
eliminates this redundancy in three cumulative stages ([Table: Training state per GPU at the end of the backward pass, with Adam in…](#tab_mgp-zero)):

* **ZeRO Stage 1** partitions only the optimizer state: each GPU holds Adam's
  two moments for $1/k$ of the parameters ($8 + 8/k$ bytes/parameter). Instead
  of an allreduce ($=\text{reduce-scatter} + \text{all-gather}$,
  [Ring Allreduce](#subsec_mg-ring)), the GPUs reduce-scatter the gradients so each GPU
  receives the summed gradient for its $1/k$ shard, updates its own parameters,
  and all-gathers the updated weights—moving the exact same bytes as data
  parallelism.
* **ZeRO Stage 2** also partitions the gradients ($4 + 12/k$ bytes/parameter):
  as each gradient bucket fills during the backward pass, it is immediately
  reduce-scattered and the non-owned $1 - 1/k$ gradient shards are freed,
  again at zero extra byte cost over data parallelism.
* **ZeRO Stage 3**, or *Fully Sharded Data Parallelism* (FSDP)
  (Zhao et al., 2023), shards the weights as well ($16/k$
  bytes/parameter). Before a block runs in the forward or backward pass, an
  all-gather assembles its full weights; immediately after the block finishes,
  the non-owned weight shards are freed, and the block's gradients are
  reduce-scattered ([Figure: The life of one block's weights under FSDP on one GPU](#fig_fsdp_lifecycle)).

Training state per GPU at the end of the backward pass, with Adam in fp32 on $k$ GPUs, and for the GPT with 36 blocks and 1.92 billion parameters on $k = 2$.

<a id="tab_mgp-zero" name="tab_mgp-zero"></a>

| each GPU holds | weights | gradients | Adam state | bytes per parameter | GPT, $k = 2$ |
|---|---|---|---|---|---|
| data parallelism | all | all | all | 16 | 28.6 GiB |
| ZeRO stage 1 | all | all | $1/k$ | $8 + 8/k$ | 21.4 GiB |
| ZeRO stage 2 | all | $1/k$ | $1/k$ | $4 + 12/k$ | 17.9 GiB |
| ZeRO stage 3 (FSDP) | $1/k$ | $1/k$ | $1/k$ | $16/k$ | 14.3 GiB |

![The life of one block's weights under FSDP on one GPU. Between uses the
block is sharded, and each GPU holds $1/k$ of it; the other blocks stay
sharded throughout. An all-gather assembles the whole block for its forward
pass, after which it is released. A second all-gather assembles it for the
backward pass, after which it is released again, and a reduce-scatter
leaves each GPU with its share of the
gradients.](img/mdl-perf-fsdp-lifecycle.svg)

<a id="fig_fsdp_lifecycle" name="fig_fsdp_lifecycle"></a>

Because FSDP performs two all-gathers (forward and backward) and one
reduce-scatter of $S = 4N$ bytes per step—three collective phases where a ring
allreduce performs two—it moves **$1.5\times$ the communication volume of data
parallelism**. [Table: The collective operations behind data-parallel and sharded training](#tab_collectives) summarizes the four primary
collectives used across parallel training, and [Figure: The four collectives as data movement between two GPUs, before and…](#fig_collectives)
shows what each one moves between two GPUs.

![The four collectives as data movement between two GPUs, before and after.
GPU 0 starts with the chunks $a_0, a_1$ and GPU 1 with $b_0, b_1$; for
all-gather, GPU $g$ starts with only its own shard, chunk $g$. Raw chunks are
blue and sums are green.](img/mdl-perf-collectives.svg)

<a id="fig_collectives" name="fig_collectives"></a>

The collective operations behind data-parallel and sharded training.

<a id="tab_collectives" name="tab_collectives"></a>

| collective | what every GPU ends with | where it appears |
|---|---|---|
| allreduce | the full sum | gradients in data parallelism |
| reduce-scatter | one $1/k$ shard of the sum | gradients in ZeRO and FSDP |
| all-gather | every shard, concatenated | weights in ZeRO and FSDP |
| all-to-all | a distinct slice from each GPU | token routing in mixtures of experts ([Section 11.7](17_chapter_transformers-02-scaling-laws.md#sec_moe)) |

### Memory and Communication <a id="memory-and-communication" name="memory-and-communication"></a>

Let us predict the peak memory and step time of our 36-block GPT under FSDP on
$k = 2$ GPUs, with 2 sequences of 1,024 tokens per GPU and per-block activation
checkpointing ([Activation Checkpointing](#subsec_mp-checkpointing)).

* **Memory:** The sharded training state takes $16N/2 = 14.3$ GiB per GPU.
  Checkpointed activations take ~1 MiB/token (~2 GiB for 2,048 tokens), and one
  or two currently gathered blocks (~0.2 GB each) bring peak memory to at most
  **~17 GiB** per GPU—comfortably below 24 GiB.
* **Communication:** Each of the three collective phases sends $(k-1)S/k$
  bytes per GPU, giving a total communication time of

  $$
  t_\textrm{comm} = \frac{3(k-1)}{k}\\,S\\,\beta_\textrm{link}.
  $$

  <p align="right">(13.7.1)</p>

<a id="eq_fsdp_comm" name="eq_fsdp_comm"></a>

  Notice the key scaling property of FSDP: **adding more GPUs divides the
  state memory per GPU by $k$, but the bytes each GPU sends per step grow from
  $1.5S$ (at $k = 2$) toward $3S$ (at large $k$)**. Only processing more tokens
  per GPU or using a faster interconnect reduces the communication share of a
  step.

We first measure $\beta_\textrm{link}$ for an all-gather of 256 MiB across
$k = 2$ GPUs:

<a id="sharding-memory-and-communication-1" name="sharding-memory-and-communication-1"></a>

```python
GATHER = r'''
import json, torch
import torch.distributed as dist
from d2l import torch as d2l

_, k, device = d2l.init_distributed()
x = torch.zeros(2**26 // k, device=device)  # This GPU's part
y = torch.empty(2**26, device=device)       # 256 MiB, gathered
t = d2l.Benchmark(lambda: dist.all_gather_into_tensor(y, x), repeats=10).time
print(json.dumps({'beta_link': t / ((k - 1) / k * y.nbytes)}))  # Per byte sent
dist.destroy_process_group()
'''
assert d2l.num_gpus() >= k, 'The cells from here on need two GPUs'
beta_link = max(r['beta_link'] for r in d2l.torchrun(GATHER, k))
print(f'bus bandwidth = {1e-9 / beta_link:.1f} GB/s in an all-gather on {k} '
      f'GPUs (beta_link = {1e9 * beta_link:.2f} ns/byte)')
```

Using the measured $\beta_\textrm{link}$ and the RTX 4090's 82.6 TFLOP/s tf32
peak (`peak_flops`), we can evaluate our paper predictions for per-GPU state
memory ($16N/k$), communication time ($3(k-1)S\beta_\textrm{link}/k$), and
checkpointed compute time ($8NbT/P$):

<a id="sharding-memory-and-communication-2" name="sharding-memory-and-communication-2"></a>

```python
b, T = 2, 1024        # Sequences of T tokens per GPU and step
S = 4 * N             # Bytes of the fp32 weights, and of the gradients
peak_flops = 82.6e12  # tf32 FLOP/s of the RTX 4090
print(f'state per GPU, 16N/k: {16 * N / k / 2**30:.1f} GiB')
print(f'communication, 3(k-1)S beta_link/k: '
      f'{3 * (k - 1) / k * S * beta_link:.1f} s per step')
print(f'arithmetic at the peak, 8N bT/P: '
      f'{8 * N * b * T / peak_flops:.2f} s per step')
```

At ~2.2 GB/s bus bandwidth over host memory, moving $1.5S = 11.5$ GB per step
takes ~5 s, whereas the 2,048 tokens of arithmetic take only ~0.4 s. Because
0.4 s of compute cannot hide 5 s of communication, the step should take ~5 s.

### Sharded Training on Two GPUs <a id="sharded-training-on-two-gpus" name="sharded-training-on-two-gpus"></a>

Now we run the sharded 36-block GPT step on two GPUs, constructing the model
so that no single GPU ever materializes the full 28.6 GiB state at once.

In PyTorch, we construct the model on the `'meta'` device, wrap each
checkpointed block and the top-level model with `fully_shard` from
`torch.distributed.fsdp`, materialize only this rank's shards via
`model.to_empty(device=device)`, and initialize them in place.

<a id="sharding-memory-and-communication-3" name="sharding-memory-and-communication-3"></a>

```python
TRAIN_FSDP = r'''
import json, sys, torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.distributed.fsdp import fully_shard
from torch.utils.checkpoint import checkpoint
from d2l import torch as d2l

class Checkpointed(nn.Module):
    """A block whose activations the backward pass recomputes."""
    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    def forward(self, X, **kwargs):
        return checkpoint(self.blk, X, use_reentrant=False, **kwargs)

config, b, T = json.loads(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
_, k, device = d2l.init_distributed()
torch.set_float32_matmul_precision('high')  # fp32 products on tf32 cores
torch.manual_seed(0)        # The same seed in every process
with torch.device('meta'):  # Shapes only: no GPU holds the whole model
    model = d2l.GPT(**config)
model.blks = nn.ModuleList(Checkpointed(blk) for blk in model.blks)
for blk in model.blks:      # Each block is gathered and released on its own
    fully_shard(blk)
fully_shard(model)          # The rest: the embeddings and the final norm
model.to_empty(device=device)  # This GPU's shards, not yet initialized
with torch.no_grad():       # Initialize the shards as d2l.GPT does
    for m in model.modules():
        if isinstance(m, nn.RMSNorm):
            m.reset_parameters()
    for emb in (model.token_emb, model.pos_emb):
        nn.init.normal_(emb.weight, std=0.02)
    model.init_weights()
opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=True)
# The same tokens on every GPU: they only set the shapes of the step
X = torch.randint(0, config['vocab_size'], (b, T), device=device)

def step():
    loss = F.cross_entropy(model(X).flatten(0, 1), X.flatten())
    loss.backward()
    opt.step()
    opt.zero_grad()

step()                      # Warm-up; creates Adam's moment estimates
times = [d2l.Benchmark(step, warmup=0, repeats=1).time for _ in range(3)]
kernels = d2l.kernel_times(step, steps=1)
comm = sum(ms for name, ms in kernels.items() if 'nccl' in name.lower())
print(json.dumps({'peak': torch.cuda.max_memory_allocated(), 'times': times,
                  'comm': comm / 1e3}))
dist.destroy_process_group()
'''
```

We now launch `TRAIN_FSDP` across $k$ processes with `d2l.torchrun` and collect
the peak allocated memory (`peak_bytes`), step durations (`times`), and NCCL
communication time (`comm`) from rank 0:

<a id="sharding-memory-and-communication-4" name="sharding-memory-and-communication-4"></a>

```python
ranks = d2l.torchrun(TRAIN_FSDP, k, json.dumps(config), b, T)
peak_bytes = max(r['peak'] for r in ranks)
times, comm = ranks[0]['times'], ranks[0]['comm']  # GPU 0
```

Finally, we report the measured per-GPU peak memory, median step duration, and
time spent in NCCL communication kernels on GPU 0:

<a id="sharding-memory-and-communication-11" name="sharding-memory-and-communication-11"></a>

```python
print(f'per GPU: peak memory {peak_bytes / 2**30:.1f} GiB; '
      f'{np.median(times):.2f} s per step ({min(times):.2f} to '
      f'{max(times):.2f})\nof each step, GPU 0 spends {comm:.2f} s in '
      f'communication kernels')
```

Both GPUs hold the 36-block model at a peak of ~16 GiB per card (under our 17
GiB bound), and each step takes ~5.5 s, with GPU 0 spending over 90% of the
step in NCCL communication kernels—within a sixth of our 5 s paper prediction.
Over NVLink 5 (900 GB/s per direction), the same 11.5 GB of collectives takes
only ~13 ms, less than a thirtieth of the 0.4 s compute time.

This comparison also shows *when* to shard: a model whose training state fits
on a single GPU alongside a reasonable micro-batch (such as our 18-block GPT)
trains much faster with data parallelism and gradient accumulation (which
communicates once per global step) than with FSDP over PCIe (which re-gathers
the weights twice on every micro-batch).

### Summary <a id="summary-7" name="summary-7"></a>

Data parallelism replicates all $16N$ bytes of fp32 Adam state on every GPU.
ZeRO partitions this state across $k$ GPUs: Stage 1 shards the optimizer
moments ($8 + 8/k$ bytes/parameter) and Stage 2 also shards the gradients
($4 + 12/k$ bytes/parameter), both moving the exact same $2(k-1)S/k$ bytes per
step as a ring allreduce. Stage 3 (FSDP) shards the weights as well ($16/k$
bytes/parameter), gathering each block's weights for the forward and backward
pass and reduce-scattering gradients at $1.5\times$ the communication volume
of data parallelism ($3(k-1)S/k$ bytes per GPU). Sharding enables two 24 GiB
GPUs to train a 36-block GPT whose 28.6 GiB state fits on neither card alone.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **Cost of sharding.** ● Count communication per GPU and step in units
   of $S = 4N$, the bytes of one full set of fp32 weights or gradients.
    1. A variant of ZeRO Stage 3 keeps every gathered block in memory from its
       forward pass until its backward pass finishes. Which collective does
       this eliminate, and how much memory saving from [Table: Training state per GPU at the end of the backward pass, with Adam in…](#tab_mgp-zero)
       does it give up?
    1. Mixed-precision FSDP all-gathers weights in bf16 and reduce-scatters gradients in bf16 while keeping each GPU's master weight and Adam shards in fp32. Compare its bytes transferred per step with fp32 data parallelism, and its memory per parameter with the last row of [Table: Training state per GPU at the end of the backward pass, with Adam in…](#tab_mgp-zero).
    1. For the 36-block GPT on $k = 2$ GPUs at the measured
       $\beta_\textrm{link}$, how many tokens per GPU would a step need for
       checkpointed compute ($8N$ FLOPs/token at 83 TFLOP/s) to match the
       communication time [Eq. 13.7.1](#eq_fsdp_comm)? Do those activations fit on
       the card, and why does gradient accumulation not help when FSDP
       re-gathers weights on every micro-batch?

2. [extended] **Sharded optimizer state.** ● Implement ZeRO Stage 1
    (Rajbhandari et al., 2020) by hand starting from
    `TRAIN_DDP` ([Section 13.6](#sec_multi_gpu_concise)) with `torch.optim.Adam`.
    1. Partition the parameter tensors across ranks so each rank owns roughly
       $1/k$ of the parameters and runs Adam only on its owned tensors, then
       broadcast each updated tensor from its owner with `dist.broadcast`.
       Verify that the parameters match full DDP Adam after several steps, and
       compare with `torch.distributed.optim.ZeroRedundancyOptimizer`.
    1. Measure allocated and peak GPU memory at $k = 2$ and $k = 4$ with and
       without sharding, and compare the total bytes sent by DDP allreduce plus
       owner broadcasts against Stage 1's reduce-scatter plus all-gather.

3. <a id="ex_mgp-tensor" name="ex_mgp-tensor"></a>[code] **Tensor versus data parallelism.** ● Consider the MLP block
    $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$ with
    $\mathbf{X} \in \mathbb{R}^{n \times d}$,
    $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$, and
    $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$ across $k$ devices. Tensor
    parallelism ([Figure: Three ways to split a model across two devices, with the cells of…](#fig_splitting), (Shoeybi, 2019)) splits
    $\mathbf{W}_1$ column-wise and $\mathbf{W}_2$ row-wise.
    1. Show that each device can compute a partial $n \times d$ output without
       communication and that summing the $k$ partial outputs gives
       $\mathbf{Y}$. Which collective does the forward pass need, and which
       does the backward pass need for $\nabla_{\mathbf{X}}$?
    1. Compare the values sent per device and step under tensor parallelism
       versus data parallelism, and find the token count $n$ below which
       tensor parallelism sends less data. Why is tensor parallelism
       nevertheless restricted to fast intra-node NVLink domains?
    1. Using `parallelize_module` with `ColwiseParallel()` and
       `RowwiseParallel()` on a 1D `DeviceMesh`, count the forward and
       backward collectives with `CommDebugMode`.

4. **Prefetching the next block.** In the forward pass under FSDP, let $g$ be
   the all-gather time of one block and $c$ its compute time. Without overlap,
   $L$ blocks take $L(g + c)$; prefetching issues the all-gather of block
   $l + 1$ while block $l$ computes.
    1. Show that prefetching reduces the forward pass time to
       $g + (L-1)\max(g, c) + c$, and explain why no schedule can do better
       than $L\max(g, c)$.
    1. Evaluate $g$ and $c$ for one block of the 36-block GPT ($50$M
       parameters, 2,048 tokens/GPU, 83 TFLOP/s) on our PCIe link versus
       NVLink 5 (900 GB/s), and state how much prefetching saves on each
       interconnect.

[Discussions](https://d2l.discourse.group/t/36886)

## Case Study: Optimizing a Transformer <a id="sec_fast_transformer" name="sec_fast_transformer"></a>

Each section of this chapter has isolated one cause of a slow training step and the change that removes it: host dispatch overhead, memory traffic from small kernels, wide number formats, and single-GPU boundaries. A real training step suffers from several at once, and removing one shifts the bottleneck to the others. Here we take a single model, as a practitioner would, and ask how much faster its training step can become—and in what order the changes should be applied.

The model is the GPT of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt) with its width doubled to 512 (19 million parameters). One training step on 64 windows of 128 bytes ($8{,}192$ tokens) performs about $6 \times 1.9 \times 10^{7} \times 8{,}192 \approx 9 \times 10^{11}$ FLOPs: two per parameter and token in the forward pass and four in the backward pass. On an RTX 4090 ($165\text{ TFLOP/s}$ in bf16), the arithmetic needs less than $6\text{ ms}$. A plain fp32 step with AdamW takes about $25\text{ ms}$. The number format alone accounts for about $6\text{ ms}$ of that $19\text{ ms}$ gap (tf32 tensor cores run at half the bf16 rate, requiring $11\text{ ms}$); the remaining $13\text{ ms}$ or so is time in which the tensor cores run below peak or sit idle.

We follow the method of [Section 13.1](#sec_perf_model): count, predict, measure, and explain the difference. Before each change, the profile of the previous step bounds what the change can gain; after it, we compare. Each change is measured cumulatively on top of the previous ones. The section concludes by checking that the fastest step still trains the model and accounting for where its remaining time goes.

<a id="fast-transformer-case-study-making-a-transformer-fast" name="fast-transformer-case-study-making-a-transformer-fast"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="fast-transformer-case-study-optimizing-a-transformer-1" name="fast-transformer-case-study-optimizing-a-transformer-1"></a>

```python
import os
import re
from torch.utils.checkpoint import checkpoint
```

<a id="fast-transformer-case-study-optimizing-a-transformer-2" name="fast-transformer-case-study-optimizing-a-transformer-2"></a>

```python
torch.set_float32_matmul_precision('high')  # fp32 products on tf32 cores
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

### Experimental Setup <a id="subsec_ft-subject" name="subsec_ft-subject"></a>

Every change in this section is judged by the same measurement, so the model, data, and throughput benchmark stay fixed throughout.

#### Model and Data <a id="model-and-data" name="model-and-data"></a>

We train `d2l.GPT` ([Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt)): six pre-norm blocks with eight attention heads each, rotary position embeddings, RMSNorm, SwiGLU, and an input embedding tied to the output layer. The data are 128-byte windows of WikiText-103 drawn at random offsets over the 256-byte vocabulary (`d2l.WikiText103`, [Section 9.3](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_test_models)).

We double the width from 256 to 512 so the matrix products sit comfortably in the compute-bound regime ([Section 13.1](#sec_perf_model)). Multiplying an $n \times d$ activation matrix by a $d \times d'$ weight matrix performs $2ndd'$ FLOPs and moves $b(nd + dd' + nd')$ bytes ($b$ bytes per element). For $n = 8{,}192$ tokens at width $d = 512$, the block projections reach $125\text{--}185\text{ FLOP/byte}$ in tf32 ($b = 4$) and $250\text{--}370\text{ FLOP/byte}$ in bf16 ($b = 2$), well above the RTX 4090 ridge points ($82\text{ FLOP/byte}$ for tf32 and $164\text{ FLOP/byte}$ for bf16). A faster number format therefore shortens these products directly. At width 256 they straddle the ridge point (Exercise [Width 256](#ex_ft-width)).

The 270 MB training corpus fits in GPU memory as a flat byte array. The next cell places it on the GPU, defines `windows` to sample minibatches directly on the device without host transfers, and builds the model.

<a id="fast-transformer-the-subject-1" name="fast-transformer-the-subject-1"></a>

```python
device = d2l.try_gpu()
data = d2l.WikiText103(batch_size=64, num_steps=128)
corpus = torch.tensor(data.train, device=device)  # One byte per token

def windows(corpus, batch_size, num_steps=128):  #@save
    """Endless minibatches of windows at random offsets, each position with
    the next byte as its target."""
    offsets = torch.arange(num_steps + 1, device=corpus.device)
    while True:
        starts = torch.randint(len(corpus) - num_steps, (batch_size, 1),
                               device=corpus.device)
        W = corpus[starts + offsets].long()
        yield W[:, :-1], W[:, 1:]

model = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
num_params = d2l.num_params(model)
print(f'{num_params / 1e6:.1f}M parameters, '
      f'{len(corpus) / 1e6:.0f}M training bytes on the GPU')
```

At 16 bytes per parameter (weight, gradient, and two Adam moments), the 19M-parameter training state occupies only $0.3\text{ GiB}$, requiring neither gradient accumulation nor sharding ([Section 13.4](#sec_memory_precision), [Section 13.7](#sec_sharding)). Keeping the corpus on the GPU also isolates the training step from the input pipeline ([Section 13.2](#sec_hardware)).

#### Throughput Measurement <a id="throughput-measurement" name="throughput-measurement"></a>

We measure end-to-end training throughput in tokens per second, including minibatch sampling, forward and backward passes, and the optimizer update:

| setting | value |
|:--|:--|
| hardware | 1 of 4 RTX 4090 GPUs (2 and 4 for data parallelism) |
| model | `d2l.GPT`: 6 blocks, width 512, 8 heads, byte vocabulary, context 128 |
| data | random 128-byte windows of WikiText-103 drawn on the GPU every step |
| optimizer | AdamW ($\text{lr} = 10^{-3}$, weight decay $0.01$) |
| precision | fp32 with tf32 matrix products until bf16 is introduced |
| timing | `d2l.Benchmark`: 20 warm-up steps, then 3 windows of 50 steps between device syncs |
| result | median tokens/s across the 3 windows, ratio to previous kept config, and relative window spread |

`tokens_per_second` applies these rules via `d2l.Benchmark` ([Section 13.1](#sec_perf_model)). `record` stores each result and prints its speedup over the previous kept configuration along with the relative spread across the three measurement windows ($\text{range} / \text{median}$). Configurations passed with `kept=False` are stored as branches that subsequent configurations do not build upon.

<a id="fast-transformer-the-subject-2" name="fast-transformer-the-subject-2"></a>

```python
def tokens_per_second(step, batches, warmup=20, repeats=50, num_windows=3):
    """Median training throughput of `step` on minibatches drawn from
    `batches`, over `num_windows` timed windows of `repeats` steps each, and
    the spread of the windows (largest minus smallest) relative to it."""
    X, _ = next(batches)
    speeds = [math.prod(X.shape) / d2l.Benchmark(
                  lambda: step(*next(batches)), warmup if i == 0 else 0,
                  repeats).time for i in range(num_windows)]
    return np.median(speeds), np.ptp(speeds) / np.median(speeds)

results, branches = {}, {}
def record(name, measured, kept=True):
    """Store a measured throughput and print it with its ratio to the last
    kept configuration and the spread of its windows; a configuration that
    is not kept is stored in `branches`."""
    speed, spread = measured
    previous = list(results.values())[-1] if results else speed
    (results if kept else branches)[name] = speed
    print(f'{name}: {speed:,.0f} tokens/s ({speed / previous:.2f}x), '
          f'windows within {spread:.1%}')
```

Steps that perform substantial host work are sensitive to background host activity and show a wider window spread than compiled or graph-captured steps. Because day-to-day host load varies more than consecutive windows in a single run, we read speedup ratios to one decimal place and trust small gains of a few percent only when the profile predicts them.

### A Single GPU <a id="subsec_ft-rungs" name="subsec_ft-rungs"></a>

We first optimize the training step on a single GPU, one change at a time, starting from the baseline implementation of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt).

#### Baseline <a id="subsec_ft-baseline" name="subsec_ft-baseline"></a>

The baseline is the standard training step of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt) with AdamW: forward pass, cross-entropy loss, backward pass, and parameter update.

The step runs eagerly: Python and autograd dispatch each forward and backward operation as individual kernel launches, while AdamW (`fused=True`) updates all parameters and moments in a few fused kernels. `make_step` packages the training step; its `forward` and `bf16` arguments support the modifications in the subsections ahead.

<a id="fast-transformer-rung-0-baseline-profiled" name="fast-transformer-rung-0-baseline-profiled"></a>

```python
def make_step(model, forward=None, bf16=False, warmup=0):  #@save
    """An AdamW training step of `model` on a minibatch (X, Y); `forward`
    replaces the model's forward pass, `bf16` turns on autocast, and a
    `warmup` > 0 raises the learning rate linearly to 1e-3 over as many
    steps."""
    forward = model if forward is None else forward
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                  weight_decay=0.01, fused=True)
    if warmup:
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda i: min(1, (i + 1) / warmup))
    def step(X, Y):
        with torch.autocast('cuda', torch.bfloat16, enabled=bf16):
            loss = F.cross_entropy(forward(X).flatten(0, 1), Y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if warmup:
            schedule.step()
        return loss
    return step

step = make_step(model)
record('baseline', tokens_per_second(step, windows(corpus, 64)))
```

As expected, the baseline windows spread roughly ten times more widely than later configurations because of per-step host work. To see where the step spends its time, `profile` records five steps with `d2l.kernel_times`, displays the breakdown with `d2l.show_profile` ([Profiling a Training Step](#subsec_perf-profiler)) (total device kernel time versus wall-clock step time, the share taken by matrix products including fused attention kernels, and the top kernels), and saves the profile for our final accounting.

<a id="fast-transformer-the-baseline-2" name="fast-transformer-the-baseline-2"></a>

```python
profiles = {}
def profile(step, batches):
    """Kernel profile of `step`, the configuration recorded last, on
    minibatches drawn from `batches`: printed against the throughput that
    `record` measured, and stored in `profiles` under the same name."""
    name, speed = list(results.items())[-1]
    X, _ = next(batches)
    kernels = d2l.kernel_times(lambda: step(*next(batches)), steps=5)
    d2l.show_profile(kernels, 1e3 * math.prod(X.shape) / speed, rows=4)
    profiles[name] = kernels

profile(step, windows(corpus, 64))
```

The device runs kernels for nearly the entire step, with matrix products taking about two-thirds of the time. Because the host mostly keeps up, the step is bottlenecked by device work.

The remaining third outside the matrix products is fragmented across many short kernels (SwiGLU, rotary embeddings, residual additions, and RMSNorm), each reading and writing device memory and thus limited by memory bandwidth ([Operation Fusion](#subsec_comp-fusion)).

#### Host Overhead and Small Kernels <a id="host-overhead-and-small-kernels" name="host-overhead-and-small-kernels"></a>

Two remedies target the time spent outside matrix products, and the profile bounds what each can gain. The bound is *Amdahl's law* (Amdahl, 1967): if a change speeds up a fraction $f$ of the step by a factor $s$, the step as a whole speeds up by $1/(1 - f + f/s)$, which stays below $1/(1 - f)$ however large $s$ becomes. Applied to the two remedies:

1. *Reducing host overhead* targets idle gaps where the device waits for the host ([Section 13.1](#sec_perf_model)); its speedup is bounded by the idle fraction of the step.
2. *Kernel fusion* merges chains of bandwidth-bound elementwise kernels so intermediate arrays stay on chip; its speedup is bounded by the non-matmul device time.

Our baseline is in the second regime: the GPU is idle for only a few percent of the step, while non-matmul kernels consume $8.8\text{ ms}$ out of $24.5\text{ ms}$ of device time. Even if compilation eliminated all non-matmul kernels and idle gaps, the step would shrink to the $15.6\text{ ms}$ of matrix products—at most a $1.6\times$ speedup. `torch.compile` ([Section 13.3](#sec_compilation)) fuses elementwise operations across the forward and backward passes while leaving matrix products and the fused optimizer update intact. Passing `mode='reduce-overhead'` and `dynamic=False` also captures static-shape CUDA graphs ([Kernel Replay](#subsec_comp-overhead)), eliminating the few percent of host idle time now and preventing host dispatch from becoming a bottleneck as device execution shrinks later. First, we verify that the compiled model matches the eager logits.

<a id="fast-transformer-rungs-each-one-measured-1" name="fast-transformer-rungs-each-one-measured-1"></a>

```python
compiled = torch.compile(model, dynamic=False, mode='reduce-overhead')
X, _ = next(windows(corpus, 64))
high = model(X)
error = ((compiled(X) - high).norm() / high.norm()).item()
print(f'relative difference of the compiled logits: {error:.1e}')
assert error < 1e-4
step = make_step(model, compiled)
record('+ compile', tokens_per_second(step, windows(corpus, 64)))
```

The compiled logits match to four significant digits (minor differences arise from reordered fp32 rounding inside fused kernels amplified by tf32 matrix products). Throughput rises by over 10%, well within the $1.6\times$ upper bound.

A second profile shows how the step changed:

<a id="fast-transformer-rungs-each-one-measured-5" name="fast-transformer-rungs-each-one-measured-5"></a>

```python
profile(step, windows(corpus, 64))
```

The device remains busy for nearly the entire step, and matrix products now account for roughly two-thirds or more of device time.

Device time per step dropped from $24.5\text{ ms}$ to $22.3\text{ ms}$ and inter-kernel gaps vanished: Inductor fusion shaved $2.2\text{ ms}$ (a quarter of non-matmul time), while CUDA graph replay closed about $1\text{ ms}$ of host launch gaps.

#### Reduced Precision <a id="subsec_ft-precision" name="subsec_ft-precision"></a>

With the GPU busy and matrix products dominating device time, the next step is to speed up the matrix products. Switching from tf32 to bf16 doubles RTX 4090 tensor-core peak throughput to $165\text{ TFLOP/s}$ and halves the memory footprint of bf16 activations ([Section 13.4](#sec_memory_precision)). If matrix products take a fraction $f \in [2/3, 0.7]$ of the step and only they double in speed, the step shrinks to $1 - f/2$ of its time—a speedup of about $1.5\times$ (rising toward $2\times$ if non-matmul kernels also move half as many bytes).

We apply the mixed-precision recipe of [Mixed Precision](#subsec_mp-mixed): matrix products (including attention) and intermediate elementwise operations run in bf16, while master weights, gradients, Adam moments, normalizations, the loss, and the residual stream remain in fp32 (keeping the residual stream in fp32 prevents small block updates from rounding away in bf16's 8-bit significand). Because bf16 matches fp32's exponent range, no loss scaling is needed. Before timing, we verify that the bf16 forward pass matches fp32 logits to within bf16 precision (~1%).

`torch.autocast` applies mixed precision per operation ([Section 5.5](10_chapter_builders-guide.md#sec_numerics)), casting matrix products and attention inputs to bf16 while keeping embeddings, normalizations, the residual stream, and the loss softmax in fp32.

<a id="fast-transformer-rungs-each-one-measured-2" name="fast-transformer-rungs-each-one-measured-2"></a>

```python
X, _ = next(windows(corpus, 64))
with torch.autocast('cuda', torch.bfloat16):
    low = compiled(X).float()
high = compiled(X)
error = ((low - high).norm() / high.norm()).item()
print(f'relative difference of the bf16 logits: {error:.1e}')
assert error < 0.01
step = make_step(model, compiled, bf16=True)
record('+ bf16', tokens_per_second(step, windows(corpus, 64)))
```

The bf16 logits agree with fp32 to within 1%.

Throughput rises by about $1.75\times$—exceeding the $1.55\times$ predicted from halving the 71% matrix-product share alone because bf16 GEMMs run at higher utilization than tf32 and intermediate fused kernels move 2-byte bf16 activations instead of 4-byte floats. Note that `F.scaled_dot_product_attention` has already been using a fused FlashAttention kernel since the baseline.

#### Larger Minibatches <a id="larger-minibatches" name="larger-minibatches"></a>

Increasing the minibatch size amortizes fixed per-step costs over more tokens. Because the device is already busy throughout the step, only device work that scales with parameter count rather than token count can be amortized:

- AdamW reads weights, gradients, and two moments, and writes weights and two moments ($28\text{ bytes/param}$ in fp32).
- Mixed precision casts fp32 master weights to bf16 in the forward pass and bf16 weight gradients back to fp32 in the backward pass ($12\text{ bytes/param}$).

Together, these move $40\text{ bytes/param}$, or $0.76\text{ GB/step}$. At $1.0\text{ TB/s}$ of memory bandwidth, this fixed work takes about $0.75\text{ ms}$—roughly $1/16$ of a $12\text{--}13\text{ ms}$ bf16 step at batch size 64. Growing the minibatch $8\times$ from 64 to 512 windows ($65{,}536$ tokens) amortizes $7/8$ of this fixed cost, predicting around a 5% throughput gain.

Even a modest single-GPU gain is worthwhile because data parallelism scales well only when the per-GPU step time is much longer than the gradient allreduce ([Data Parallelism](#subsec_ft-dp)). Keep in mind, however, that larger batches reduce sample efficiency once the batch size exceeds the critical batch size ([Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size), Exercise [Throughput versus time to target](#ex_ft-target)). Because activation memory grows linearly with batch size, we also record peak memory beyond weights and optimizer state ([Measured Peak Memory](#subsec_mp-measuring)).

<a id="fast-transformer-rungs-each-one-measured-3" name="fast-transformer-rungs-each-one-measured-3"></a>

```python
torch.cuda.reset_peak_memory_stats()
start = torch.cuda.memory_allocated()
record('+ batch 512', tokens_per_second(step, windows(corpus, 512)))
memory = (torch.cuda.max_memory_allocated() - start) / 2**30
print(f'memory beyond weights and optimizer state: {memory:.1f} GiB')
```

At batch size 512, activation memory uses about a third of the GPU's $24\text{ GiB}$, and throughput increases by a few percent (Exercise [Fixed cost of a step](#ex_ft-fixed) separates the fixed per-step cost from the per-token cost across batch sizes). A third profile shows the breakdown at batch size 512:

<a id="fast-transformer-larger-minibatches-1" name="fast-transformer-larger-minibatches-1"></a>

```python
profile(step, windows(corpus, 512))
```

The device is busy for the entire step: matrix products (including fused attention) take just under 60% of the time, while fused bandwidth-bound kernels for RMSNorm, SwiGLU, rotary embeddings, and fp32/bf16 casts take the rest.

#### Activation Checkpointing <a id="activation-checkpointing" name="activation-checkpointing"></a>

Activation checkpointing ([Activation Checkpointing](#subsec_mp-checkpointing)) saves memory by storing only each block's input during the forward pass and recomputing its internal activations during the backward pass. Because batch size 512 uses only a third of GPU memory, checkpointing is unnecessary here and can only slow the step down. We can predict the slowdown in two ways:

1. *By FLOP count*: recomputing the forward pass raises per-token block arithmetic from $6$ to $8\text{ FLOPs/param}$, predicting $6/8 = 0.75$ of the uncheckpointed throughput.
2. *By timing the forward pass*: below, we time a standalone forward pass $t_{\text{fwd}}$ at batch size 512 and compute $1 / (1 + t_{\text{fwd}} / t_{\text{step}})$.

<a id="fast-transformer-activation-checkpointing-1" name="fast-transformer-activation-checkpointing-1"></a>

```python
X512, _ = next(windows(corpus, 512))  # One minibatch of the last step
with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
    t_forward = d2l.Benchmark(lambda: compiled(X512)).time
```

Comparing `t_forward` against the full step duration `t_step` at batch size 512
predicts the fraction of throughput `1 / (1 + t_forward / t_step)` retained
when every block's forward pass is repeated:

<a id="fast-transformer-activation-checkpointing-2" name="fast-transformer-activation-checkpointing-2"></a>

```python
t_step = 512 * 128 / results['+ batch 512']  # Seconds per step
print(f'forward pass {1e3 * t_forward:.1f} ms of a {1e3 * t_step:.1f} ms '
      f'step: repeating it keeps at least {1 / (1 + t_forward / t_step):.2f} '
      f'of the throughput')
```

Both estimates agree: the forward pass takes about a third of the step, so repeating it should retain at least three-quarters of the throughput (slightly more because embeddings and the output projection are not checkpointed). We now wrap each block in `Checkpointed`, verify logit equality, and measure both throughput (`kept=False`) and activation memory.

`Checkpointed` calls `torch.utils.checkpoint.checkpoint`.

<a id="fast-transformer-rungs-each-one-measured-4" name="fast-transformer-rungs-each-one-measured-4"></a>

```python
class Checkpointed(nn.Module):
    """A module that keeps only its input for the backward pass."""
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, X, **kwargs):
        return checkpoint(self.module, X, use_reentrant=False, **kwargs)

remat = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
remat.load_state_dict(model.state_dict())
remat.blks = nn.ModuleList(Checkpointed(blk) for blk in remat.blks)
assert torch.allclose(remat(X), model(X), atol=1e-6)
step = make_step(remat, torch.compile(remat, dynamic=False,
                                      mode='reduce-overhead'), bf16=True)
with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
    forward = d2l.kernel_times(lambda: compiled(X512), steps=5)  # Alone
torch.cuda.reset_peak_memory_stats()
start = torch.cuda.memory_allocated()
batches = windows(corpus, 512)
record('+ checkpointing', tokens_per_second(step, batches), kept=False)
memory = (torch.cuda.max_memory_allocated() - start) / 2**30
print(f'memory beyond weights and optimizer state: {memory:.1f} GiB')

def split(kernels):
    """Device ms per step of the matrix products and of all other kernels."""
    products = sum(ms for name, ms in kernels.items()
                   if re.search(d2l.PRODUCT_KERNELS, name, re.I))
    return np.array([products, sum(kernels.values()) - products])

alone = split(forward)
added = (split(d2l.kernel_times(lambda: step(*next(batches)), steps=5))
         - split(profiles['+ batch 512']))
print(f'forward pass alone:  products {alone[0]:4.1f} ms, other kernels '
      f'{alone[1]:4.1f} ms\nadded to the step:   products {added[0]:4.1f} ms, '
      f'other kernels {added[1]:4.1f} ms')
```

Checkpointing cuts activation memory by roughly two-thirds while retaining more throughput than the standalone forward-pass time predicted.

Throughput drops to $0.85\times$ (above the $0.77\times$ bound). As the kernel split reveals, recomputing the block matrix products adds $14\text{ ms}$ (close to the $17\text{ ms}$ of all forward products including the output projection), whereas recomputing the non-matmul kernels adds only $3\text{ ms}$ instead of $13\text{ ms}$: Inductor fuses the recomputed elementwise operations directly into the backward kernels that consume them, making their recomputation nearly free in memory traffic.

Checkpointing is essential when a model or batch size would otherwise exceed device memory, but here memory is plentiful, so we leave it out of the configurations that follow.

### Data Parallelism <a id="subsec_ft-dp" name="subsec_ft-dp"></a>

Our fastest single-GPU step leaves three of the machine's four RTX 4090s idle. Before running on multiple GPUs, we use the cost model of [Communication Cost and Scaling](#subsec_mg-accounting) to predict the data-parallel speedup.

#### Predicted Speedup <a id="predicted-speedup" name="predicted-speedup"></a>

In data parallelism ([Section 13.5](#sec_multi_gpu)), each of $k$ GPUs holds a replica of the model, computes gradients on its own minibatch, and sums gradients via an allreduce of size $S$ bytes in $c$ buckets:

$$
t_{\textrm{compute}}(B/k) + c\\,\alpha +
\frac{2(k-1)}{k}\\,S\\,\beta_{\textrm{link}}.
$$

On our PCIe machine without peer-to-peer access, GPU transfers stage through host memory at a bus bandwidth of roughly $2.4\text{ GB/s}$ ([Section 13.6](#sec_multi_gpu_concise)), or $\beta_{\textrm{link}} \approx 0.42\text{ ns/byte}$. Under weak scaling (fixed per-GPU batch size), per-bucket latency $c\\,\alpha$ is under a millisecond and negligible next to tens of milliseconds of step time, simplifying the step time without overlap to:

$$t_{\textrm{step}}(k) \approx t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k),$$

<p align="right">(13.8.1)</p>

<a id="eq_ft-dp" name="eq_ft-dp"></a>

for a throughput multiplier of $k\\, t_{\textrm{step}}(1) / (t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k))$. Adding a second GPU increases throughput only if $t_{\textrm{allreduce}}(2) \lt  t_{\textrm{step}}(1)$.

For our 19M-parameter GPT, fp32 gradients occupy $S = 76\text{ MB}$, giving $t_{\textrm{allreduce}}(2) \approx S\beta_{\textrm{link}} \approx 31\text{ ms}$ on two GPUs and $t_{\textrm{allreduce}}(4) \approx 1.5\\,S\beta_{\textrm{link}} \approx 47\text{ ms}$ on four:

- *Compiled fp32 at batch 64 per GPU* ($t_{\textrm{step}}(1) \approx 22\text{ ms}$): the allreduce takes longer than the step itself. Equation [Eq. 13.8.1](#eq_ft-dp) predicts a *slowdown* on 2 GPUs ($\sim 0.85\times$) and only $\sim 1.3\times$ on 4 GPUs.
- *Compiled bf16 at batch 512 per GPU* ($t_{\textrm{step}}(1) \approx 90\text{--}100\text{ ms}$): the step is much longer than the allreduce, predicting $\sim 1.5\times$ on 2 GPUs and $2.6\text{--}2.7\times$ on 4 GPUs.

Because frameworks overlap gradient allreduce buckets with the backward pass ([Figure: Top: the allreduce waits for the whole backward pass](#fig_ddp_overlap)), [Eq. 13.8.1](#eq_ft-dp) is usually a lower bound on speedup, and the margin above it measures how much communication was hidden behind backward computation. It is not a guaranteed one: NCCL's copy kernels compete with the backward pass for the same GPU ([Scaling on Four GPUs](#subsec_mgp-scaling)), and this contention can eat the margin.

#### Measured Speedup <a id="measured-speedup" name="measured-speedup"></a>

`data_parallel(k, bf16, batch_size)` measures training throughput on $k$ GPUs alongside the standalone allreduce time for a $76\text{ MB}$ gradient buffer on the same GPUs.

`DistributedDataParallel` runs one process per GPU via `d2l.torchrun` ([Section 13.6](#sec_multi_gpu_concise)), overlapping bucketed allreduces with the backward pass. It compiles without CUDA graphs (device execution is long enough to hide host dispatch) and benchmarks $k = 1$ under identical conditions.

<a id="fast-transformer-rungs-each-one-measured-7" name="fast-transformer-rungs-each-one-measured-7"></a>

```python
DDP_GPT = r'''
import json, sys, torch
from torch.nn.parallel import DistributedDataParallel as DDP
from d2l import torch as d2l

rank, k, device = d2l.init_distributed()
bf16, batch_size = sys.argv[1] == 'bf16', int(sys.argv[2])
torch.set_float32_matmul_precision('high')
torch._inductor.config.compile_threads = 1  # k processes compile at once
data = d2l.WikiText103(batch_size, 128)
corpus = torch.tensor(data.train, device=device)
model = DDP(d2l.GPT(len(data.vocab), num_hiddens=512).to(device))
step = d2l.make_step(model, torch.compile(model, dynamic=False), bf16)
batches = d2l.windows(corpus, batch_size)
seconds = d2l.Benchmark(lambda: step(*next(batches)), 20, 50).time
grads = torch.zeros(d2l.num_params(model), device=device)
allreduce = d2l.Benchmark(lambda: torch.distributed.all_reduce(grads),
                          repeats=10).time
if rank == 0:
    print(json.dumps({'speed': k * batch_size * 128 / seconds,
                      'allreduce': allreduce}))
torch.distributed.destroy_process_group()
'''

# The CUDA graphs of the compiled steps above hold memory on GPU 0, which
# the process of rank 0 needs: reset the compiler and return the memory
torch.compiler.reset()
torch.cuda.empty_cache()

def data_parallel(k, bf16, batch_size):
    """Tokens per second on k GPUs, and seconds per allreduce of all
    gradients."""
    r = d2l.torchrun(DDP_GPT, k, 'bf16' if bf16 else 'fp32', batch_size)[0]
    return r['speed'], r['allreduce']
```

We now run `data_parallel` for both the short fp32 step (`batch_size=64`) and
the long bf16 step (`batch_size=512`) across $k \in \\{1, 2, 4\\}$ GPUs,
comparing the no-overlap prediction [Eq. 13.8.1](#eq_ft-dp) against the measured
speedup:

<a id="fast-transformer-rungs-each-one-measured-8" name="fast-transformer-rungs-each-one-measured-8"></a>

```python
for bf16, batch_size in ((False, 64), (True, 512)):
    tokens = batch_size * 128  # Per GPU and step
    one, _ = data_parallel(1, bf16, batch_size)
    print(f'{"bf16" if bf16 else "fp32"}, batch {batch_size} per GPU: '
          f'{one:,.0f} tokens/s on one GPU')
    for k in (2, 4):
        if k <= d2l.num_gpus():
            speed, allreduce = data_parallel(k, bf16, batch_size)
            predicted = k * tokens / (tokens / one + allreduce)
            print(f'  {k} GPUs: allreduce {1e3 * allreduce:3.0f} ms, '
                  f'speedup predicted {predicted / one:.2f}x, '
                  f'measured {speed / one:.2f}x')
```

The standalone allreduce takes $31\text{ ms}$ on 2 GPUs and $48\text{ ms}$ on 4 GPUs, matching our link-rate estimate within a millisecond. Both predictions of opposite sign hold: at batch 64, 2 GPUs are slower than 1 GPU and 4 GPUs gain less than $1.5\times$; at batch 512 in bf16, 4 GPUs reach roughly $3\times$ single-GPU throughput (the largest speedup of any single change in this section), with communication overlap pushing the measured speedup above the no-overlap floor [Eq. 13.8.1](#eq_ft-dp). (On an NVLink machine with $900\text{ GB/s}$ per direction, a $76\text{ MB}$ allreduce takes a fraction of a millisecond and scales nearly linearly even at batch 64.)

### Results <a id="subsec_ft-waterfall" name="subsec_ft-waterfall"></a>

We now summarize all single-GPU optimizations side by side, verify that the final step still trains the model properly, and account for where its remaining time goes.

#### Cumulative Comparison <a id="cumulative-comparison" name="cumulative-comparison"></a>

The table below lists the single-GPU configurations in order. Each `step` ratio is measured relative to the row above it, `total` is the cumulative speedup over the baseline, and checkpointing appears below the line as an unkept branch. `TFLOP/s` converts throughput to arithmetic rate at $6\text{ FLOPs}$ per parameter and token, and `MFU` divides by the RTX 4090's $165.2\text{ TFLOP/s}$ bf16 peak (*model FLOPs utilization*, Chowdhery (2022); Exercise [Model FLOPs utilization](#ex_ft-mfu) adds the attention-score FLOPs).

<a id="fast-transformer-the-waterfall" name="fast-transformer-the-waterfall"></a>

```python
flops = 6 * num_params  # Per token, without the attention scores
peak = {'tf32': 82.6e12, 'bf16': 165.2e12}  # FLOP/s of the RTX 4090
print(f'{"configuration":18}{"tokens/s":>10}{"step":>7}{"total":>7}'
      f'{"TFLOP/s":>9}{"MFU":>6}')
first = previous = next(iter(results.values()))
for name, speed in results.items():
    print(f'{name:18}{speed:10,.0f}{speed / previous:6.2f}x'
          f'{speed / first:6.2f}x{speed * flops / 1e12:9.1f}'
          f'{speed * flops / peak["bf16"]:6.0%}')
    previous = speed
print('-' * 57)
for name, speed in branches.items():  # Measured on top of the last row
    print(f'{name:18}{speed:10,.0f}{speed / previous:6.2f}x{"":7}'
          f'{speed * flops / 1e12:9.1f}{speed * flops / peak["bf16"]:6.0%}'
          '  (not kept)')
```

Cumulatively, the single-GPU optimizations double training throughput, reaching roughly 50% of the RTX 4090's bf16 peak. Nearly all of the gain comes from speeding up the matrix products (bf16) and reducing memory traffic around them (kernel fusion), whereas removing host overhead and enlarging the minibatch contribute a few percent each, just as the profiles predicted.

Note that each speedup ratio depends on its position in the sequence (Exercise [Order of the changes](#ex_ft-order)) and on the hardware balance: on a faster GPU (or with a smaller model), device execution is shorter, making host dispatch removal much more impactful.

#### Training Check <a id="training-check" name="training-check"></a>

Higher throughput is useless if an optimization silently breaks training. We verify correctness by training two identically initialized models (one with the baseline step and one with the final compiled bf16 step) on the same 200 minibatches of 512 windows ($\sim 13\text{M}$ tokens), using a 50-step linear learning-rate warm-up to prevent late AdamW loss spikes ([Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt)). We check that both models agree within $0.15\text{ nats/byte}$ on the mean loss of the last 20 steps and on the validation loss (`d2l.lm_perplexity`, [Section 9.3](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_test_models)), and that both beat the $2.45\text{ nats/byte}$ bigram baseline of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt).

<a id="fast-transformer-the-waterfall-1" name="fast-transformer-the-waterfall-1"></a>

```python
learner = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
reference = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
reference.load_state_dict(learner.state_dict())  # One initialization
steps = {'baseline': make_step(reference, warmup=50),
         'final': make_step(learner, torch.compile(
             learner, dynamic=False, mode='reduce-overhead'), bf16=True,
             warmup=50)}
batches = windows(corpus, 512)
minibatches = [next(batches) for _ in range(200)]  # The same for both
losses = {name: torch.stack([step(X, Y).detach()
                             for X, Y in minibatches]).tolist()
          for name, step in steps.items()}
validation = {name: math.log(d2l.lm_perplexity(net, data.val_dataloader()))
              for name, net in (('baseline', reference), ('final', learner))}
```

We now compare the training loss trajectories at steps 1, 50, 100, and 200
alongside the final 20-step mean (`late`) and validation log-perplexity
(`validation`), asserting that both runs beat the $2.45\text{ nats/byte}$
bigram threshold and agree within $0.15\text{ nats/byte}$:

<a id="fast-transformer-training-check" name="fast-transformer-training-check"></a>

```python
checkpoints = (1, 50, 100, 200)
late = {name: np.mean(curve[-20:]) for name, curve in losses.items()}
print(f'{"loss at step":14}' + ''.join(f'{i:>7}' for i in checkpoints)
      + f'{"mean of last 20":>17}{"validation":>12}')
for name, curve in losses.items():
    print(f'{name:14}' + ''.join(f'{curve[i - 1]:7.2f}' for i in checkpoints)
          + f'{late[name]:17.2f}{validation[name]:12.2f}')
    assert validation[name] < 2.45  # Better than the bigram model
for values in (late, validation):  # The final step trains like the baseline
    assert abs(values['baseline'] - values['final']) < 0.15
```

Both curves start at $\log 256 \approx 5.55$, track each other closely across all 200 steps, and reach nearly identical validation losses well below the bigram threshold. Notice, however, that 200 steps at batch size 512 ($13\text{M}$ tokens) end at a higher loss than 1,000 cosine-decayed steps at batch size 64 ($8\text{M}$ tokens) in [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt): raw token throughput is not identical to time-to-target-loss (Exercise [Throughput versus time to target](#ex_ft-target)).

#### Account of the Final Step <a id="subsec_ft-account" name="subsec_ft-account"></a>

Finally, `account` normalizes the baseline and final profiles to milliseconds per $8{,}192$ tokens, comparing total wall-clock time against ideal peak arithmetic time, actual matrix-product kernel time, and non-matmul kernel time.

<a id="fast-transformer-account" name="fast-transformer-account"></a>

```python
def account(kernels, tokens, speed):
    """Milliseconds per 8,192 tokens of a step of `tokens` tokens that runs
    at `speed` tokens/s: the step, its matrix products, and all its other
    kernels."""
    per_step = 8192 / tokens  # Steps per 8,192 tokens
    products = per_step * sum(  # Kernel names as in d2l.show_profile
        ms for name, ms in kernels.items()
        if re.search(d2l.PRODUCT_KERNELS, name, re.I))
    other = per_step * sum(kernels.values()) - products
    return 1e3 * 8192 / speed, products, other

print(f'{"ms per 8,192 tokens":24}{"step":>6}{"at peak":>9}'
      f'{"products":>10}{"other":>7}')
for name, tokens, fmt in (('baseline', 64 * 128, 'tf32'),
                          ('+ batch 512', 512 * 128, 'bf16')):
    wall, products, other = account(profiles[name], tokens, results[name])
    arithmetic = 1e3 * 8192 * flops / peak[fmt]  # At the peak of the format
    print(f'{name + " (" + fmt + ")":24}{wall:6.1f}{arithmetic:9.1f}'
          f'{products:10.1f}{other:7.1f}')
```

Per $8{,}192$ tokens, the final step spends about $7\text{ ms}$ in matrix products (running at over 80% of the $5.7\text{ ms}$ bf16 ideal) and $5\text{ ms}$ in bandwidth-bound kernels between them—a classic roofline split where contractions perform over 99% of the FLOPs but take roughly 60% of the time (Ivanov et al., 2021). Because neither faster arithmetic alone (e.g., fp8) nor eliminating non-matmul memory traffic alone can halve a step split $7\text{ ms}$ to $5\text{ ms}$, another $2\times$ speedup would require both.

### Summary <a id="summary-8" name="summary-8"></a>

A kernel profile classifies a training step's bottleneck and bounds the gain of each candidate optimization before it is applied: reducing host dispatch saves at most the device idle time, kernel fusion saves at most the non-matmul device time, and doubling tensor-core precision throughput gives a speedup between $1/(1 - f/2)$ and $2$ when matrix products occupy a fraction $f$ of the step. Because removing one bottleneck shifts the remaining shares of the step, optimizations must be verified for numerical equivalence and measured cumulatively. On a single RTX 4090, our 19M-parameter GPT step doubled in speed to reach 45–50% MFU, driven almost entirely by bf16 matrix products and kernel fusion, leaving a final step split roughly 60/40 between near-peak matrix contractions and bandwidth-bound kernels. Finally, the data-parallel cost model $t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k)$ predicted both the slowdown on two GPUs for the short fp32 step ($22\text{ ms}$ step versus a $31\text{ ms}$ PCIe allreduce) and the roughly $3\times$ speedup on four GPUs for the batch-512 bf16 step ($90\text{--}100\text{ ms}$ step versus a $48\text{ ms}$ allreduce).

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. <a id="ex_ft-mfu" name="ex_ft-mfu"></a>[code] **Model FLOPs utilization.** The GPT of [Experimental Setup](#subsec_ft-subject) has $L = 6$ blocks of width $d = 512$ and context length $T = 128$. Up to SwiGLU rounding, each block holds $12d^2$ weights in its matrix products, and training costs about $6\text{ FLOPs}$ per weight and token.
    1. The attention score product $\mathbf{Q}\mathbf{K}^\top$ and value aggregation are weightless matrix products. Count their training FLOPs per token and block (taking the backward pass as twice the forward pass and including masked entries). Show that their ratio to the weight FLOPs is $T/(6d)$, and evaluate this ratio for $T = 128$ and $T = 1{,}024$.
    1. Recompute the `TFLOP/s` and `MFU` columns of the cumulative table with attention FLOPs included, along with the fraction of each configuration's native format peak ($165\text{ TFLOP/s}$ in bf16, $83\text{ TFLOP/s}$ in tf32).
    1. Name two configurations or kernels in [A Single GPU](#subsec_ft-rungs) where theoretical model FLOPs differ from hardware-executed FLOPs, and state the direction of each difference.

1. <a id="ex_ft-fixed" name="ex_ft-fixed"></a>[code] **Fixed cost of a step.** Model the bf16 step time at batch size $B$ windows as $t(B) = a + bB$, with fixed per-step cost $a$ and per-window cost $b$.
    1. Measure the step time at $B = 32, 64, 128, 256, 512$, fit $a$ and $b$ by least squares, and report the fraction of the $B = 64$ step accounted for by $a$.
    1. The text estimated AdamW updates and fp32/bf16 weight casts at $\sim 0.75\text{ ms/step}$. What fraction of $a$ does this explain? Identify other $B$-independent work and check against a profile at $B = 32$.
    1. Use your linear fit to predict throughput at $B = 1{,}024$ and $B = 2{,}048$, check whether they fit in $24\text{ GiB}$ of GPU memory, and measure those that do.

1. <a id="ex_ft-remat" name="ex_ft-remat"></a>[code] **Cost of recomputation.** Activation checkpointing in [A Single GPU](#subsec_ft-rungs) beat both the FLOP-count estimate and the standalone forward-pass timing estimate.
    1. Profile the standalone forward pass and the checkpointed step with `d2l.kernel_times`. Match the kernels added by checkpointing against the standalone forward kernels: which reappear unchanged, and which are fused into backward kernels?
    1. Time the forward pass of the six blocks alone (excluding embeddings and the output layer) and recompute the throughput lower bound.
    1. Checkpoint only every second block: predict the throughput and memory from your measurements before running, then measure and compare.

1. [code] **Causality gate.** Suppose a defective attention kernel silently ignores the causal mask.
    1. Explain why the training loss, validation window loss, and the $2.45\text{ nats/byte}$ bigram threshold in [Results](#subsec_ft-waterfall) would all fail to flag this defect if both baseline and learner used the defective kernel.
    1. Write a test that perturbs the final input token of every sequence in a minibatch and verifies that logits at all earlier positions remain unchanged within numerical tolerance. Run it on `learner` and on a copy whose attention omits the causal mask.

1. <a id="ex_ft-target" name="ex_ft-target"></a>**Throughput versus time to target.** The model of [Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size) estimates that training at batch size $b$ requires $E(b) = E_{\min}(1 + b / b_{\textrm{noise}})$ training examples to reach a target loss, where $b_{\textrm{noise}}$ is the gradient noise scale.
    1. Let $\rho \gt  1$ be the throughput ratio of batch 512 to batch 64. Show that batch 512 reaches the target loss in less wall-clock time if and only if
       $$b_{\textrm{noise}} \gt  \frac{512 - 64\rho}{\rho - 1},$$
       and evaluate this threshold for $\rho = 1.2$, $\rho = 1.7$, and the measured $\rho$ from [Results](#subsec_ft-waterfall).
    1. Classify each change in [A Single GPU](#subsec_ft-rungs), weak-scaling data parallelism, and switching to Muon ([Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)) by whether it alters $E(b)$, token throughput, or both.

1. <a id="ex_ft-width" name="ex_ft-width"></a>[code] **Width 256.** At `num_hiddens=256`, `d2l.GPT` matches the architecture trained in [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt).
    1. For the $8{,}192 \times 256$ by $256 \times 256$ output projection $\mathbf{W}_o$, compute the arithmetic intensity in 4-byte tf32 and 2-byte bf16, place both on the RTX 4090 roofline ([Figure: The roofline of the RTX 4090](#fig_roofline)), and predict the bf16 speedup for this product.
    1. Run the baseline and the first two optimizations of [A Single GPU](#subsec_ft-rungs) at `num_hiddens=256`, profile them with `profile` and `account`, and compare the measured matrix-product speedup with your roofline prediction.

1. <a id="ex_ft-order" name="ex_ft-order"></a>[code] **Order of the changes.** Each speedup ratio in the cumulative table depends on the optimizations applied before it.
    1. Using the baseline profile and the bound in [Reduced Precision](#subsec_ft-precision), predict the speedup of applying bf16 directly to the uncompiled baseline.
    1. Measure that speedup and compare it with your prediction and with the `+ bf16` row in the cumulative table. Then apply compilation (the table's second row) on top of bf16 and explain how both ratios shifted using the kernel profiles.

[Discussions](https://d2l.discourse.group/t/36793)

## Further Reading <a id="sec_performance-further-reading" name="sec_performance-further-reading"></a>

The sections of this chapter teach one representative of each idea: one
roofline with one memory bandwidth, one GPU and its links, one compiler per
framework, three ways to save memory on one card, one collective algorithm,
one way to divide a model's state among GPUs, and one transformer made fast
on one machine. Two open-access books make natural companions to the whole
chapter: [How to Scale Your Model](https://jax-ml.github.io/scaling-book/)
(Austin et al., 2025) works out rooflines, sharding notation, and collective
costs for TPUs and GPUs, and [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
(Hugging Face, 2025) surveys memory budgets, data parallelism, ZeRO, and
multi-node parallelism with empirical measurements. For a quick introduction
to the three regimes of [Section 13.1](#sec_perf_model), see Horace He's essay
(He, 2022).

### Measuring and Modeling <a id="measuring-and-modeling" name="measuring-and-modeling"></a>

#### Finer Performance Models <a id="finer-performance-models" name="finer-performance-models"></a>

The roofline of [Section 13.1](#sec_perf_model) (Williams et al., 2009)
errs in both directions. Some kernels run above its bandwidth roof because
tensors that fit in the 72 MB L2 cache or shared memory arrive faster than
$\beta$. The cache-aware roofline (Ilic et al., 2014) draws one
bandwidth roof per level of the memory hierarchy, and
Yang et al. (2020) read these per-level bytes from hardware
counters for deep learning kernels. Other kernels stay below the roof because
they keep too few bytes in flight (Little's law, [The GPU](#subsec_hw-gpu)).
Volkov (2016) shows that independent instructions within one thread can
stand in for extra warps, and that earlier GPU performance models mispredict
throughput by up to 1.7 times by misapplying Little's law.

#### Device Timers and System Profilers <a id="device-timers-and-system-profilers" name="device-timers-and-system-profilers"></a>

`d2l.Benchmark` ([Section 13.1](#sec_perf_model)) drains the queue before reading the
clock, which would slow a live training loop. CUDA events
(`torch.cuda.Event`) take timestamps on the GPU's stream without draining it,
though their interval includes any gaps in which the GPU waited for the host.
The profiler of [Profiling a Training Step](#subsec_perf-profiler) separates busy from idle time
for one process and exports traces for Perfetto. NVIDIA's Nsight Systems
places OS threads, memory copies, and NCCL calls across all processes on one
timeline, while Nsight Compute measures a single kernel against both roofs.

#### The Input Pipeline <a id="the-input-pipeline" name="the-input-pipeline"></a>

Readers who train on images or audio often meet a starved data loader before
they meet Python overhead: the GPU waits while the CPU decodes and augments
the next minibatch. When the host has fewer free cores than the GPU needs
([The Host](#subsec_hw-cpu)), decoding can move to the GPU (e.g., via NVIDIA
DALI). Mohan et al. (2021) analyze data stalls across
training jobs and remove much of the stall time with a training-aware cache
and shared preprocessing across hyperparameter sweeps.

#### Utilization and Time to a Target Loss <a id="utilization-and-time-to-a-target-loss" name="utilization-and-time-to-a-target-loss"></a>

The kernel breakdown that ends the case study ([Account of the Final Step](#subsec_ft-account))
was carried out for BERT by Ivanov et al. (2021), who fused
the bandwidth-bound kernels between matrix products to speed up an encoder
layer by $1.3\times$. The case study's `MFU` column is the standard metric
reported for large training runs (Chowdhery, 2022). *Hardware FLOPs
utilization* (HFU) also counts recomputed FLOPs, so under activation
checkpointing it exceeds MFU (Korthikanti et al., 2022); only MFU
compares systems fairly because it credits only the work the model requires.

Throughput in tokens per second rewards any change that shortens a step, even
one that requires more steps to converge. The modded-nanoGPT speedrun
(Jordan, 2024) therefore ranks changes by wall-clock time to train a GPT
to a fixed validation loss on eight GPUs, pairing compiled kernels and
low-precision formats with the Muon optimizer ([Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)).

### Hardware and Number Formats <a id="hardware-and-number-formats" name="hardware-and-number-formats"></a>

#### Other Accelerators <a id="other-accelerators" name="other-accelerators"></a>

The roofline analysis applies unchanged to accelerators beyond
[Table: Four widely deployed GPUs](#tab_gpu_specs). AMD's Instinct MI355X, Google's TPU7x, Intel's
Gaudi 3, and AWS's Trainium2 all pair stacked HBM with matrix units. Their
bf16 ridge points range from about 230 FLOP/byte (Trainium2) to over 450
(Gaudi 3), $1.4\times$ to $3\times$ the 164 FLOP/byte of our RTX 4090, making
fusion and narrow formats even more important.

#### Unified Memory <a id="unified-memory" name="unified-memory"></a>

Single-stream decoding runs no faster than memory bandwidth divided by the
weight bytes ([Workloads on the Roofline](#subsec_hw-two-workloads)), provided the weights fit.
Apple's M3 Ultra shares up to 512 GB of memory between CPU and GPU at
819 GB/s. A 70B model in 8 bits (~70 GB) does not fit on a 24 GB card, whereas
on the M3 Ultra the bandwidth bound allows roughly a dozen tokens per second.
Such unified-memory machines trade a lower compute roof for high capacity,
suiting single-stream inference rather than training.

#### Block-Scaled Formats in Detail <a id="block-scaled-formats-in-detail" name="block-scaled-formats-in-detail"></a>

The block scales of [The GPU](#subsec_hw-gpu) add a small bit overhead. In the
OCP microscaling formats (Rouhani et al., 2023), an 8-bit
power-of-two scale shared by 32 values adds 0.25 bits per value. NVIDIA's
NVFP4 shares an fp8 scale among 16 values (0.5 bits per value) plus one fp32
scale per tensor, allowing each block's largest value to map near 6 (the top
of the fp4 range) rather than only within a factor of two. Either way, a
4-bit weight or activation costs at most 4.5 bits.

### Compilers and Kernels <a id="compilers-and-kernels" name="compilers-and-kernels"></a>

#### Writing Fused Kernels <a id="writing-fused-kernels" name="writing-fused-kernels"></a>

The compilers of [Section 13.3](#sec_compilation) fuse elementwise chains and
reductions (Ansel et al., 2024 for PyTorch 2), but they do not
discover tiled algorithmic rewrites such as FlashAttention. Triton
(Tillet et al., 2019) (and JAX's Pallas) makes a tensor tile the unit
of programming: the author specifies the tiling and on-chip buffering while
the compiler manages threads, vector instructions, and shared memory.
FlashAttention-2 (Dao, 2024) parallelizes across query tiles, and
FlashAttention-3 (Shah et al., 2024) overlaps data movement
with tensor-core products and exponentials on Hopper GPUs while adding fp8
support.

#### Compile Time at Scale <a id="compile-time-at-scale" name="compile-time-at-scale"></a>

Compiling a small step ([Compiling a Training Step](#subsec_comp-wholestep)) takes seconds,
whereas compiling a large model can take minutes per process and shape.
Regional compilation compiles a repeated block (such as a Transformer layer)
once for all its copies (`torch.compiler.nested_compile_region`), and
persistent caches share compiled artifacts across processes
(`torch.compiler.save_cache_artifacts`, `jax_compilation_cache_dir`).
Autotuning (`mode='max-autotune'` in PyTorch; built into XLA) benchmarks
multiple matrix-product tilings at compile time, trading a longer initial
compilation for faster steps ([Compiling a Training Step](#subsec_comp-wholestep)).

#### Kernel Replay in Training <a id="kernel-replay-in-training" name="kernel-replay-in-training"></a>

A recorded CUDA graph fixes shapes and memory addresses
([Kernel Replay](#subsec_comp-overhead)). The CUDA graph trees behind
`mode='reduce-overhead'` record forward and backward passes once per shape in
a shared memory pool. Tensors retained across steps (such as a logged loss)
are overwritten on the next replay unless cloned, and when the runtime cannot
detect a step boundary automatically, `torch.compiler.cudagraph_mark_step_begin`
marks it explicitly.

#### Exporting and Earlier Graph Designs <a id="exporting-and-earlier-graph-designs" name="exporting-and-earlier-graph-designs"></a>

A captured graph can also run outside Python: `torch.export` captures a full
graph strictly without graph breaks, and a jitted JAX function lowers to
StableHLO for deployment on mobile, web, and serving runtimes. Earlier
frameworks such as Theano (Bergstra et al., 2010) and
TensorFlow 1 (Abadi et al., 2016) required users to construct
static symbolic graphs explicitly; tracing compilers recover the same whole-program
graph from ordinary eager code (Frostig et al., 2018).

### Memory <a id="memory" name="memory"></a>

#### Smaller Optimizer State <a id="smaller-optimizer-state" name="smaller-optimizer-state"></a>

Adam's two moment estimates occupy 8 of the 16 bytes per parameter in
[Memory of a Training Step](#subsec_mp-anatomy). Rather than sharding them across GPUs
([Section 13.7](#sec_sharding)), 8-bit Adam (Dettmers et al., 2022)
quantizes both moments block-by-block to 2 bytes per parameter without losing
accuracy, while Adafactor (Shazeer & Stern, 2018) omits the first moment
and factors the second moment into row and column sums.

#### Offloading to Host Memory and Disk <a id="offloading-to-host-memory-and-disk" name="offloading-to-host-memory-and-disk"></a>

Host DRAM is an order of magnitude larger and cheaper than GPU memory.
ZeRO-Offload (Ren et al., 2021) keeps fp32 master
weights and Adam moments in host memory and runs the optimizer update on the
CPU, leaving only 16-bit weights and gradients on the GPU; ZeRO-Infinity
(Rajbhandari et al., 2021) extends offloading to NVMe drives.

#### Choosing What to Recompute <a id="choosing-what-to-recompute" name="choosing-what-to-recompute"></a>

Storing only block inputs ([Activation Checkpointing](#subsec_mp-checkpointing),
(Chen et al., 2016)) is one point on a trade-off curve. Binomial
checkpointing (Griewank & Walther, 2008) minimizes recomputation for a
fixed number of stored states in a chain, and Checkmate
(Jain et al., 2020) solves general computation graphs via
integer linear programming. Modern compilers also apply selective
recomputation automatically (AOTAutograd's min-cut partitioner in PyTorch) or
via explicit policies (`jax.checkpoint_policies` in JAX).

#### Fragmentation and Preallocation <a id="fragmentation-and-preallocation" name="fragmentation-and-preallocation"></a>

When tensor shapes vary across steps, PyTorch's caching allocator can split
free memory into non-contiguous fragments ("reserved but unallocated");
setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` allows segments to
grow in place. In JAX, the default allocator preallocates 75% of GPU memory on
startup (`XLA_PYTHON_CLIENT_PREALLOCATE=false` disables preallocation, and
`XLA_PYTHON_CLIENT_ALLOCATOR=vmm` uses CUDA virtual memory management).

### Communication and Scale <a id="communication-and-scale" name="communication-and-scale"></a>

#### Collective Algorithms beyond the Ring <a id="collective-algorithms-beyond-the-ring" name="collective-algorithms-beyond-the-ring"></a>

The ring allreduce ([Ring Allreduce](#subsec_mg-ring)) minimizes total bytes moved but
takes $2(k-1)$ sequential hops. Tree algorithms scale their hop count as
$\log_2 k$, and NCCL pairs two complementary binary trees so that every device
is a leaf in one and an internal node in the other. When $k$ is a power of
two, recursive halving and doubling achieves the ring's byte volume in
$2\log_2 k$ steps (Thakur et al., 2005).

#### Parameter Servers and Asynchronous Updates <a id="parameter-servers-and-asynchronous-updates" name="parameter-servers-and-asynchronous-updates"></a>

Before collective libraries became standard, distributed training aggregated
gradients on parameter servers (Dean et al., 2012; Li et al., 2014),
supporting asynchronous updates and local SGD (Stich, 2019). Because
stale gradients alter optimization dynamics, synchronous allreduce/ZeRO
(Li et al., 2020; Rajbhandari et al., 2020) is now
standard for dense models, while parameter servers remain common for massive
sparse recommender tables ([Recommender Systems](41_chapter_recommender-systems.md#chap_recsys)).

#### Parallelism Interfaces and Beyond One Machine <a id="parallelism-interfaces-and-beyond-one-machine" name="parallelism-interfaces-and-beyond-one-machine"></a>

PyTorch exposes each parallelism strategy through a composable API
(`DistributedDataParallel`, `fully_shard`, `torch.distributed.tensor.parallel`,
`torch.distributed.pipelining`) on a device mesh, whereas JAX expresses all of
them declaratively via array placements on a named mesh compiled with GSPMD
/ Shardy (Xu et al., 2021). Multi-node tensor, pipeline, and expert
parallelism
 (Shoeybi, 2019; Narayanan et al., 2021; Lepikhin et al., 2021), fp8 training

(Micikevicius et al., 2022; Liu et al., 2024), continuous batching and PagedAttention

(Yu et al., 2022; Kwon et al., 2023), and weight quantization
 are the subject of the Language Models
part, now in preparation.

[Discussions](https://d2l.discourse.group/t/36854)
