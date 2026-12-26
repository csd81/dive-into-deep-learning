# Computation <a id="chap_computation" name="chap_computation"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Modules and Model Construction](#sec_model_construction)
  - [The Module Abstraction](#the-module-abstraction)
    - [Sequential Containers and the Registry](#sequential-containers-and-the-registry)
    - [Subclasses of the Module Class](#subclasses-of-the-module-class)
  - [Module Containers](#subsec_model-construction-sequential)
    - [Writing a Container](#writing-a-container)
    - [Layers in a Plain List](#layers-in-a-plain-list)
  - [Forward Computation](#forward-computation)
    - [Residual Connections](#residual-connections)
    - [Eager and Compiled Execution](#eager-and-compiled-execution)
  - [Lazy Initialization](#sec_lazy_init)
    - [Shapes from Data](#shapes-from-data)
    - [Initialization after a Dry Run](#initialization-after-a-dry-run)
  - [Models from a Config](#models-from-a-config)
    - [Configs and Builders](#configs-and-builders)
    - [Counting Parameters](#counting-parameters)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Parameters, State, and Memory](#sec_parameters)
  - [The State Tree](#the-state-tree)
    - [Access by Path](#subsec_param-access)
    - [Parameters and Buffers](#subsec_params_buffers)
  - [Training Memory](#training-memory)
    - [Bytes per Parameter](#bytes-per-parameter)
    - [Counting Without Allocating](#subsec_count_without_alloc)
  - [Shared and Frozen Parameters](#shared-and-frozen-parameters)
    - [Tied Parameters](#tied-parameters)
    - [Frozen Parameters](#subsec_freezing)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Initialization](#sec_init_param)
  - [Applying Initializers](#applying-initializers)
    - [Truncated Normals](#subsec_truncated_normals)
  - [Custom Initializers and Direct Edits](#custom-initializers-and-direct-edits)
    - [A Rule with a Gain of Our Choice](#a-rule-with-a-gain-of-our-choice)
    - [Direct Edits](#direct-edits)
  - [Initialization of Residual Networks](#initialization-of-residual-networks)
    - [Variance Growth across Blocks](#variance-growth-across-blocks)
    - [Scaling Down the Output Projection](#scaling-down-the-output-projection)
    - [Zero Output Projections](#zero-output-projections)
    - [Measuring Variance across Depth](#subsec_variance_across_depth)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Custom Layers and Functions](#sec_custom_layer)
  - [Layers without Parameters](#layers-without-parameters)
  - [Layers with Parameters](#layers-with-parameters)
    - [RMSNorm](#rmsnorm)
    - [Registration](#registration)
    - [Comparison with Framework Implementations](#comparison-with-framework-implementations)
  - [Layers with Fixed State](#layers-with-fixed-state)
  - [Functions with Custom Gradients](#functions-with-custom-gradients)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Numerical Formats](#sec_numerics)
  - [Floating-Point Formats](#floating-point-formats)
    - [Range and Precision](#range-and-precision)
    - [Rounding of Small Updates](#rounding-of-small-updates)
  - [Dtype Promotion and Model Casting](#dtype-promotion-and-model-casting)
    - [Promotion](#promotion)
    - [Casting a Model](#casting-a-model)
  - [Mixed-Precision Training](#mixed-precision-training)
    - [Master Weights and 16-Bit Compute](#master-weights-and-16-bit-compute)
    - [Training in fp32 and in 16 Bits](#training-in-fp32-and-in-16-bits)
    - [Loss Scaling for fp16](#subsec_loss_scaling)
  - [Numerical Failure Modes](#numerical-failure-modes)
    - [From Overflow to NaN](#from-overflow-to-nan)
    - [Log-Sum-Exp](#log-sum-exp)
    - [Accumulation in fp32](#accumulation-in-fp32)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Saving, Loading, and Pretrained Weights](#sec_read_write)
  - [Model State](#model-state)
  - [Pickle and safetensors](#pickle-and-safetensors)
    - [Code Execution on Load](#code-execution-on-load)
    - [The safetensors Format](#the-safetensors-format)
  - [Training Checkpoints](#training-checkpoints)
  - [Pretrained Weights](#pretrained-weights)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [GPUs, Devices, and Memory](#sec_use_gpu)
  - [Devices and Placement](#devices-and-placement)
    - [Device Objects](#device-objects)
    - [Arrays on Devices](#arrays-on-devices)
    - [Copying Between Devices](#copying-between-devices)
    - [Models on a Device](#models-on-a-device)
  - [Asynchronous Execution](#asynchronous-execution)
    - [The Execution Queue](#subsec_async_dispatch)
  - [GPU Memory](#gpu-memory)
    - [Three Views of Memory](#three-views-of-memory)
    - [Memory During Training](#subsec_memory_during_training)
    - [Activation Checkpointing](#subsec_activation_checkpointing)
  - [Device-Aware Trainer](#subsec_device_aware_trainer)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Reproducibility and Inspection](#sec_repro)
  - [Seeds and Random Number Generators](#subsec_seeds_randomness)
    - [Global Seeds](#global-seeds)
    - [Generator Objects](#generator-objects)
    - [Data Loader Workers](#data-loader-workers)
    - [Randomness as a Value](#randomness-as-a-value)
    - [The Spread across Seeds](#subsec_seed_spread)
  - [Deterministic Arithmetic](#subsec_deterministic_arithmetic)
  - [Model Inspection with Hooks](#model-inspection-with-hooks)
    - [Activation Statistics](#subsec_activation_stats)
    - [A NaN Finder](#subsec_nan_finder)
    - [Gradient Inspection](#gradient-inspection)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)

Up to now we have relied on frameworks to manage model construction, parameters,
initialization, and device execution behind the scenes. Moving from textbook
prototypes to production-scale systems requires opening that black box. Training
an 8-billion-parameter language model in 32-bit floating point with Adam
demands 128 GB of parameter, gradient, and optimizer state before storing a
single activation, and runs across thousands of GPUs where hardware failures
interrupt training every few hours. At that scale, understanding how frameworks
represent, initialize, compute with, and persist models is essential.

Everything in this chapter builds on one central data structure: a neural
network is a *tree of modules* whose leaves hold its *state* (trainable
parameters and fixed buffers alike), each addressed by its path from the root.
The first half of the chapter develops that structural abstraction and shows how
framework operations traverse it. We begin with module hierarchies, container
registration, residual skip connections, lazy shape inference, and config-driven
builders ([Section 5.1](#sec_model_construction)), then open the state tree to separate
trainable parameters from non-trainable buffers, derive the 16-byte-per-parameter
memory floor of fp32 Adam training, count parameters without allocating storage,
and share or freeze weights ([Section 5.2](#sec_parameters)). Next, we move from
per-layer variance rules to whole-tree and residual initialization, showing why
unscaled residual branches amplify activation variance as $(1 + g^2)^N$ and how
$1/\sqrt{N}$ or zero output-projection scaling stabilizes deep stacks
([Section 5.3](#sec_init_param)), before extending the framework with stateless layers,
parameterized layers (`RMSNorm`), fixed-buffer layers (`RandomFeatures`), and
custom backward rules via the straight-through estimator
([Section 5.4](#sec_custom_layer)).

The second half turns from model structure to numerical representation,
persistence, hardware execution, and diagnostics. We compare fp32, fp16, and
bf16, explaining why 16-bit weights round away small updates and how
mixed-precision training pairs fp32 master weights with 16-bit compute and fp16
loss scaling ([Section 5.5](#sec_numerics)). We then contrast unsafe `pickle` archives
with code-free `safetensors` files, construct atomic five-part training
checkpoints that resume bit for bit, and audit missing or unexpected keys when
loading pretrained backbones ([Section 5.6](#sec_read_write)). Finally, we place
tensors and models on GPUs, time asynchronous command queues accurately, dissect
GPU memory alongside $O(\sqrt{K})$ activation checkpointing
([Section 5.7](#sec_use_gpu)), and combine pseudorandom seed control and GPU
determinism with non-invasive forward and backward hooks ([Section 5.8](#sec_repro)).

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter; each names the
section it goes with. All are freely accessible online except where noted.

**Books**

- [Deep Learning with PyTorch (Stevens, Antiga & Viehmann)](https://web.archive.org/web/20211012030609/https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf): free PDF from the PyTorch team (archived copy); Part 1 covers tensors, storage, autograd, and `nn.Module` at the same level as [Section 5.1](#sec_model_construction) and [Section 5.2](#sec_parameters).
- [Machine Learning Systems (Vijay Janapa Reddi)](https://mlsysbook.ai/): free online; the systems view around this chapter, covering frameworks, data pipelines, training infrastructure, and efficient deployment ([Section 5.7](#sec_use_gpu), [Section 5.8](#sec_repro)).

**Courses and video lectures**

- [CMU 10-414/714: Deep Learning Systems (Chen & Kolter)](https://dlsyscourse.org/): free lectures and assignments in which students build "needle", a miniature framework with autograd, modules, initialization, and GPU support ([Section 5.1](#sec_model_construction), [Section 5.3](#sec_init_param), [Section 5.7](#sec_use_gpu)).
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html): free video series building autograd, modules, and training loops from scratch in plain Python ([Section 5.1](#sec_model_construction), [Section 5.4](#sec_custom_layer)).
- [fast.ai Part 2: Deep Learning Foundations (Howard et al.)](https://course.fast.ai/Lessons/part2.html): free course rebuilding a training framework from tensor operations upward, including modules, initialization, and mixed precision ([Section 5.1](#sec_model_construction), [Section 5.3](#sec_init_param), [Section 5.5](#sec_numerics)).

**Tutorials, notes, and interactive**

- [PyTorch internals (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/): a guided tour of tensors, strides, dispatch, and autograd inside PyTorch, one level below [Section 5.1](#sec_model_construction).
- [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html): pure functions, explicit PRNG keys, and JIT constraints, distilling the functional design behind JAX as a list of practical gotchas ([Section 5.2](#sec_parameters), [Section 5.8](#sec_repro)).
- [Train With Mixed Precision (NVIDIA)](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html): the vendor guide to fp16/bf16 arithmetic and loss scaling that [Section 5.5](#sec_numerics) distills.
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (David Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): the standard reference beneath every rounding and overflow issue in [Section 5.5](#sec_numerics).
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html): a first-principles account of compute, memory bandwidth, and framework overhead ([Section 5.7](#sec_use_gpu)).
- [safetensors (Hugging Face)](https://huggingface.co/docs/safetensors/index): the file format for sharing weights without executing code on load, and why it replaced pickle-based checkpoints ([Section 5.6](#sec_read_write)).
- [Reproducibility (PyTorch notes)](https://pytorch.org/docs/stable/notes/randomness.html): determinism flags, their performance costs, and their limits, complementing [Section 5.8](#sec_repro).

**Foundational papers**

- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul & Siskind, 2018, *JMLR*)](https://jmlr.org/papers/v18/17-468.html): the definitive survey of forward- and reverse-mode autodiff, the algorithm behind every custom gradient in [Section 5.4](#sec_custom_layer).
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740): the origin of the fp16 + master-weights + loss-scaling recipe in [Section 5.5](#sec_numerics).
- [PyTorch: An Imperative Style, High-Performance Deep Learning Library (Paszke et al., 2019)](https://arxiv.org/abs/1912.01703): the design rationale (eager execution, autograd, caching allocator) for the imperative style of [Section 5.1](#sec_model_construction) and [Section 5.7](#sec_use_gpu).

## Modules and Model Construction <a id="sec_model_construction" name="sec_model_construction"></a>

The multilayer perceptron in [Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation) had just four
parameter arrays, small enough to manage by hand. Real-world architectures are
far more intricate. A modern residual network for computer vision stacks dozens
or hundreds of layers, and a language model such as Llama 3 8B
(Grattafiori et al., 2024), holding 8 billion parameters across 32
identical transformer blocks, spreads its weights over 291 separate arrays. Every
single one of those arrays must reach the optimizer, be written into
checkpoints, and move onto the GPU. Worse, omitting an array raises no syntax
error: it simply sits silently untrained or unsaved.

Deep learning frameworks solve this bookkeeping problem with a single recursive
abstraction: the *module*. A module can represent an individual layer, a group
of layers, or an entire model. It owns parameters, owns child modules, and
defines a forward computation mapping inputs to outputs. Because modules nest
inside other modules, any architecture forms a tree of modules
([Figure: The module tree of the residual MLP that we build at the end of this…](#fig_blocks)). Every framework discovers all parameters by traversing
this tree, provided each child is properly *registered* with its parent.

This section is hands-on, and readers who have already built custom modules can
skim the basics. Do not skip how registration works and how it fails silently,
however, because that bug is notoriously easy to hit. We also show how to write
custom forward computations (such as residual connections), how lazy
initialization infers shapes on the fly, and how to separate architectural
hyperparameters into a compact configuration object. Later sections reuse the
same tree traversal for counting parameters ([Section 5.2](#sec_parameters)),
initializing weights ([Section 5.3](#sec_init_param)), saving checkpoints
([Section 5.6](#sec_read_write)), and placing models on GPUs ([Section 5.7](#sec_use_gpu)).

![The module tree of the residual MLP that we build at the end of this section. Each edge carries the name under which the parent registered the child, and the path of names from the root to a parameter is the name of that parameter, here `1.body.0.weight`. Blocks 2 to 4 repeat block 1.](img/bg-module-names.svg)

<a id="fig_blocks" name="fig_blocks"></a>

<a id="model-construction-modules-and-model-construction" name="model-construction-modules-and-model-construction"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="model-construction-modules-and-model-construction-1" name="model-construction-modules-and-model-construction-1"></a>

```python
from dataclasses import dataclass
```

### The Module Abstraction <a id="the-module-abstraction" name="the-module-abstraction"></a>

#### Sequential Containers and the Registry <a id="sequential-containers-and-the-registry" name="sequential-containers-and-the-registry"></a>

Every model we have written since [Section 2.4](07_chapter_linear-regression-01-linear-regression.md#sec_oo-design) has been a module:
`d2l.Module` subclasses each framework's base module class. The fastest way to
assemble a pipeline of layers is a *sequential container*, which chains its
children together one after another. Below we construct an MLP with one hidden
layer of 256 ReLU units and 10 outputs, matching [Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation), and
pass in a minibatch of two examples with 20 features each.

In PyTorch the base class is `nn.Module` and `nn.Sequential` chains layers passed as arguments.
<a id="model-construction-the-module-abstraction-1" name="model-construction-the-module-abstraction-1"></a>

```python
net = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))

X = torch.rand(2, 20)
net(X).shape
```

Under the hood, the container stores its children in an ordered *registry*
mapping names to child modules, and its forward pass iterates through that table
in insertion order.

`named_children` yields `(name, module)` pairs (`'0'`, `'1'`, `'2'`).
<a id="model-construction-the-module-abstraction-2" name="model-construction-the-module-abstraction-2"></a>

```python
dict(net.named_children())
```

Every tree traversal over the model begins at this registry. Gathering
parameters for the optimizer, serializing weights to disk, and moving tensors to
a GPU all recurse through registered children down to every leaf parameter. As
far as those operations are concerned, an unregistered layer might as well not
exist.

#### Subclasses of the Module Class <a id="subclasses-of-the-module-class" name="subclasses-of-the-module-class"></a>

A sequential container handles linear chains neatly, but many architectures
branch, merge, or reuse components. For anything beyond a straight chain, we
subclass the framework's base module and implement two methods: a constructor
that creates child modules and a forward method that specifies how data flows
through them.

In PyTorch the forward method is `forward`.

Here is the same MLP once more:

<a id="model-construction-the-module-abstraction-3" name="model-construction-the-module-abstraction-3"></a>

```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.out = nn.Linear(256, 10)

    def forward(self, X):
        return self.out(F.relu(self.hidden(X)))
```

Instantiating `MLP` and invoking `net(X)` dispatches to our custom forward method and maps the $2 \times 20$ input batch `X` to an output tensor of shape `(2, 10)`:

<a id="model-construction-the-module-abstraction-4" name="model-construction-the-module-abstraction-4"></a>

```python
net = MLP()
net(X).shape
```

Two mechanisms do the heavy lifting behind the scenes. First, assigning
`self.hidden = ...` is not plain Python attribute storage: the base module
intercepts assignment via `__setattr__`, notices that the value is a module, and
registers it under the attribute name (`hidden` and `out`). That automatic
registration is all it takes for both layers' parameters to reach the optimizer.
Second, we never have to write a backward method: automatic differentiation
([Section 1.5](06_chapter_preliminaries-02-calculus.md#sec_autograd)) derives the gradients directly from the operations
performed during the forward pass.

Always invoke a module as `net(X)`.

Calling `forward` directly skips the hooks that `__call__` runs ([Section 5.8](#sec_repro)).

### Module Containers <a id="subsec_model-construction-sequential" name="subsec_model-construction-sequential"></a>

#### Writing a Container <a id="writing-a-container" name="writing-a-container"></a>

A sequential container has just two responsibilities: register each child module
as it is added, and pass the input through them in order. Implementing a minimal
version ourselves clarifies exactly how registration works—and where it can go
wrong.

<a id="model-construction-sequential-and-friends-containers-1" name="model-construction-sequential-and-friends-containers-1"></a>

```python
class MySequential(nn.Module):
    def __init__(self, *args):
        super().__init__()
        for idx, module in enumerate(args):
            self.add_module(str(idx), module)

    def forward(self, X):
        for module in self.children():
            X = module(X)
        return X
```

`add_module` registers each child by string index, and `children()` iterates over the registry in insertion order.
Our custom `MySequential` behaves just like the built-in container:

<a id="model-construction-sequential-and-friends-containers-2" name="model-construction-sequential-and-friends-containers-2"></a>

```python
net = MySequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
net(X).shape
```

#### Layers in a Plain List <a id="layers-in-a-plain-list" name="layers-in-a-plain-list"></a>

What happens if we store layers in an ordinary Python `list`, as anyone
unfamiliar with module registration naturally would? The forward pass can still
loop over the list, but a plain `list` is not a module. Does the framework still
discover the layers inside it?

<a id="model-construction-sequential-and-friends-containers-3" name="model-construction-sequential-and-friends-containers-3"></a>

```python
class PlainListMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10)]

    def forward(self, X):
        for layer in self.layers:
            X = layer(X)
        return X

net = PlainListMLP()
net(X).shape, sum(p.numel() for p in net.parameters())
```

The forward pass succeeds, yet `net.parameters()` is empty because `__setattr__` treats a plain Python `list` as an ordinary attribute rather than a module container. Worse than a completely empty model (which `torch.optim.SGD` rejects) is a *partly* registered model whose outer layers are attributes and inner layers sit in a plain list. We take one SGD step and check which weights move:
<a id="model-construction-layers-in-a-plain-list-1" name="model-construction-layers-in-a-plain-list-1"></a>

```python
class PartlyRegisteredMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(20, 256)
        self.blocks = [nn.Linear(256, 256), nn.Linear(256, 256)]  # Plain list
        self.last = nn.Linear(256, 10)

    def forward(self, X):
        X = F.relu(self.first(X))
        for block in self.blocks:
            X = F.relu(block(X))
        return self.last(X)
```

To see which layers actually move during training, we snapshot all four weight matrices of `PartlyRegisteredMLP` in `before`, run a single backward pass on `net(X).sum()` followed by one SGD step, and compare each layer's weights against `before`:

<a id="model-construction-layers-in-a-plain-list-2" name="model-construction-layers-in-a-plain-list-2"></a>

```python
net = PartlyRegisteredMLP()
layers = [net.first, *net.blocks, net.last]
before = [layer.weight.clone() for layer in layers]
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
net(X).sum().backward()
optimizer.step()
[not torch.equal(b, layer.weight) for b, layer in zip(before, layers)]
```

Only the outer weights updated, without a single warning or error. Backpropagation flowed through `self.blocks` to reach `self.first`, but the optimizer never saw the middle layers. Wrapping the list in `nn.ModuleList` (or `nn.ModuleDict` for dictionaries) registers every child properly:
<a id="model-construction-sequential-and-friends-containers-4" name="model-construction-sequential-and-friends-containers-4"></a>

```python
class ModuleListMLP(PlainListMLP):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(self.layers)

net = ModuleListMLP()
net(X).shape, sum(p.numel() for p in net.parameters())
```

All 7,946 parameters are now registered. Use `nn.Sequential` for straight chains, and `nn.ModuleList` or `nn.ModuleDict` whenever your `forward` method loops or indexes over children manually.
### Forward Computation <a id="forward-computation" name="forward-computation"></a>

Because a module's forward method is just Python, it can invoke arbitrary tensor
operations, loops, conditionals, and skip paths. We use this flexibility to
implement a residual connection, and then see what constraints arise when a
framework compiles the training step.

#### Residual Connections <a id="residual-connections" name="residual-connections"></a>

The simplest widely used architecture that is not a straight chain is a
*residual connection*, which adds a block's input directly to its output
(He et al., 2016). Writing $f$ for the block's *body* (here two
fully connected layers with a ReLU between them), the block computes

$$\mathbf{y} = \mathbf{x} + f(\mathbf{x}).$$

Whenever $f(\mathbf{x}) = \mathbf{0}$, the block reduces to the identity map,
allowing signals to pass cleanly through deep stacks while each block learns
only a refinement $f(\mathbf{x})$ rather than rebuilding the representation from
scratch. The ResNet architectures of [Section 7.4](12_chapter_convolutional-modern.md#sec_resnet) rely on this pattern.
No framework needs a special built-in layer for residual connections: in a
custom module, it is simply one line, `X + self.body(X)`:

<a id="model-construction-forward-is-just-python-1" name="model-construction-forward-is-just-python-1"></a>

```python
class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(num_hiddens, num_hiddens), nn.ReLU(),
            nn.Linear(num_hiddens, num_hiddens))

    def forward(self, X):
        return X + self.body(X)
```

![A residual block. The input splits into the body, Linear, ReLU, Linear, and an identity path, and the two rejoin by addition.](img/bg-residual-block.svg)

<a id="fig_bg_residual-block" name="fig_bg_residual-block"></a>

[Figure: A residual block](#fig_bg_residual-block) depicts the wiring. Adding $\mathbf{x}$ and
$f(\mathbf{x})$ requires their shapes to match, so a residual block takes a
single hidden width `num_hiddens`.

<a id="model-construction-forward-is-just-python-2" name="model-construction-forward-is-just-python-2"></a>

```python
block = ResidualBlock(24)
block(torch.randn(2, 24)).shape
```

A forward method can also depend on values that are neither inputs nor trainable
parameters. A scalar constant can live as an ordinary Python attribute, whereas
a tensor tracked from data (such as running input statistics) must be saved in
checkpoints and moved across devices alongside the model without being updated
by the optimizer. We cover how to register such non-trainable *buffers* in
[Parameters and Buffers](#subsec_params_buffers).

#### Eager and Compiled Execution <a id="eager-and-compiled-execution" name="eager-and-compiled-execution"></a>

So far our forward passes have executed like regular Python, running one
operation at a time. To eliminate Python overhead and fuse operations, however,
frameworks can trace a computation once and replay the compiled graph on future
calls. That speedup comes with a trade-off: compiled execution restricts
data-dependent Python control flow inside the forward pass.

Both Gluon `Block` and PyTorch `nn.Module` run *eagerly* by default, executing Python statement by statement, so data-dependent control flow works just like NumPy (we cover graph compilation in [Chapter 13](19_chapter_computational-performance.md#chap_performance)).

### Lazy Initialization <a id="sec_lazy_init" name="sec_lazy_init"></a>

#### Shapes from Data <a id="shapes-from-data" name="shapes-from-data"></a>

Many layer libraries let a layer specify only its output dimension at
construction and infer its input width from the first minibatch.

Before the first forward pass, `nn.LazyLinear(256)` holds an `UninitializedParameter` without a shape:
<a id="model-construction-lazy-initialization-shapes-from-data-1" name="model-construction-lazy-initialization-shapes-from-data-1"></a>

```python
net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))
net[0].weight
```

Passing the first minibatch `X` through the network cascades shapes from layer to layer and materializes every weight tensor:
<a id="model-construction-lazy-initialization-shapes-from-data-2" name="model-construction-lazy-initialization-shapes-from-data-2"></a>

```python
net(X)
net[0].weight.shape
```

#### Initialization after a Dry Run <a id="initialization-after-a-dry-run" name="initialization-after-a-dry-run"></a>

Lazy layers free us from manually propagating input dimensions from layer to
layer, which quickly becomes error-prone in deep models. The trade-off is that
parameters do not exist until data flows through the network: before that first
pass, we cannot inspect parameter counts or run shape-dependent initializers
such as Xavier initialization ([Xavier Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_xavier)). A lazy model therefore needs its initializer either recorded up front or
applied after a *dry run* (a single forward pass on a dummy minibatch whose
output is discarded) that materializes every shape.

`d2l.Module.apply_init` runs one forward pass without tracking gradients to materialize lazy shapes, then applies an initializer callback across the module tree via `self.apply`:
<a id="model-construction-lazy-initialization-shapes-from-data-3" name="model-construction-lazy-initialization-shapes-from-data-3"></a>

```python
@d2l.add_to_class(d2l.Module)  #@save
def apply_init(self, inputs, init=None):
    """Run a dry pass to fix lazy shapes, then apply `init`."""
    with torch.no_grad():
        self(*inputs)
    if init is not None:
        self.apply(init)
```

`nn.Module.apply(fn)` calls `fn` on every module of the tree, children
before their parents: one more task that is a walk over the tree. Here is
`apply_init` with Xavier's uniform initializer:

<a id="model-construction-lazy-initialization-shapes-from-data-4" name="model-construction-lazy-initialization-shapes-from-data-4"></a>

```python
class TinyMLP(d2l.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(),
                                 nn.LazyLinear(10))

def init_xavier(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)

model = TinyMLP()
model.apply_init([X], init_xavier)
model.net[0].weight.shape
```

When should we use lazy layers versus explicit dimensions? For rapid prototyping
on unfamiliar datasets, lazy layers are handy. For production models whose
parameters we want to count, initialize programmatically, or instantiate from a
configuration file without dummy data, declaring explicit input and output
widths is cleaner, and that is the convention we adopt for the rest of this
chapter.

### Models from a Config <a id="models-from-a-config" name="models-from-a-config"></a>

#### Configs and Builders <a id="configs-and-builders" name="configs-and-builders"></a>

Can we reconstruct a trained model from its saved weight tensors alone? Not
entirely. A trained model consists of both numerical arrays and the code that
interprets them. Every width and depth we wrote earlier was hardcoded directly
into constructor calls; a weights file reflects those choices only indirectly
(tensor shapes reveal layer widths, but nothing in the arrays reveals a
parameter-free choice such as ReLU vs. tanh).

Architectural hyperparameters that vary across experiments therefore belong in a
dedicated *configuration* object (*config*) that can be logged alongside metrics
and saved next to checkpoints, while the topology itself (what each block
computes and how blocks wire together) lives in code. Below, a Python `dataclass`
captures four architectural fields, and a `build` factory function turns any
config into a complete module tree:

<a id="model-construction-building-from-a-config-1" name="model-construction-building-from-a-config-1"></a>

```python
@dataclass
class MLPConfig:
    num_inputs: int = 784
    num_hiddens: int = 256
    num_blocks: int = 4
    num_outputs: int = 10

def build(cfg: MLPConfig) -> nn.Module:
    blocks = [ResidualBlock(cfg.num_hiddens) for _ in range(cfg.num_blocks)]
    return nn.Sequential(nn.Linear(cfg.num_inputs, cfg.num_hiddens),
                         *blocks, nn.Linear(cfg.num_hiddens, cfg.num_outputs))
```

A single config completely specifies an instance of the architecture: an input
projection from `num_inputs` to `num_hiddens`, `num_blocks` residual blocks, and
an output head. Notice that `blocks` starts as a temporary Python list, which is
completely safe here because unpacking it into the sequential container
registers every block immediately. Because every layer specifies both its input
and output widths, we can inspect and count parameters right away without a dry
run.

<a id="model-construction-building-from-a-config-2" name="model-construction-building-from-a-config-2"></a>

```python
net = build(MLPConfig())
[(name, tuple(p.shape)) for name, p in net.named_parameters()][:4]
```

The resulting model maps a minibatch of 784-dimensional vectors (such as
flattened Fashion-MNIST images) to 10 output logits:

<a id="model-construction-building-from-a-config-3" name="model-construction-building-from-a-config-3"></a>

```python
net(torch.rand(2, 784)).shape
```

#### Counting Parameters <a id="counting-parameters" name="counting-parameters"></a>

A config also lets us calculate a model's exact parameter count on paper before
allocating any memory. The input projection has $784 \cdot 256 + 256 = 200{,}960$
parameters, each residual block contains two dense layers totaling
$2 \cdot (256 \cdot 256 + 256) = 131{,}584$ parameters, and the output layer
adds $256 \cdot 10 + 10 = 2{,}570$, giving

$$200{,}960 + 4 \cdot 131{,}584 + 2{,}570 = 729{,}866$$

parameters in all—dominated by the residual blocks. Scaling the model up now
takes changing two config fields rather than editing model code, and walking the
parameter tree verifies our calculation:

<a id="model-construction-building-from-a-config-4" name="model-construction-building-from-a-config-4"></a>

```python
for cfg in (MLPConfig(), MLPConfig(num_hiddens=512, num_blocks=8)):
    n = sum(p.numel() for p in build(cfg).parameters())
    print(f'num_hiddens={cfg.num_hiddens}, num_blocks={cfg.num_blocks}: '
          f'{n:,} parameters')
```

Doubling the hidden width quadruples the parameter count inside each block, and
doubling the number of blocks doubles that total, so the larger config contains
more than six times as many parameters. Real-world foundation models follow the
exact same pattern: our 8B language model is specified by a compact config
(e.g., 32 blocks, hidden width 4,096) paired with builder code that materializes
the module tree.

Keep in mind that a config stores hyperparameters, not implementation code.
Restoring a model from a checkpoint requires all three pieces: the weights, the
config, and the matching `build` function and block definitions. In
[Section 5.6](#sec_read_write), we save the weights and config together, while version
control takes care of the code.

So far we have only located and counted parameters without inspecting what lives
inside them. In [Section 5.2](#sec_parameters), we open up the tensors a model owns,
account for how much memory training consumes, and see how to share or freeze
weights.

### Summary <a id="summary" name="summary"></a>

Three core ideas anchor model construction. First, every neural network is a
tree of modules, with each parameter uniquely addressed by its path from the
root. Second, optimizers, checkpoints, and device transfers all operate by
walking registered children, so hiding layers inside an unregistered container
silently excludes them from training and saving. Third, factoring variable
dimensions into a lightweight config paired with a `build` function makes
architectures easy to log, scale, and reproduce. On top of these fundamentals,
custom forward methods give us full Python flexibility (subject to tracing
constraints under compiled execution), while lazy layers offer convenience for
quick experiments at the cost of deferring shape creation until a dry run.

### Exercises <a id="exercises" name="exercises"></a>

1. [code] **Unregistered modules.** The plain list in `PlainListMLP` keeps
   its layers out of `net.parameters()`, `net.to(device)`, and
   `net.state_dict()`. Predict, then verify, what three further operations
   do to the model.
    1. Call `net.apply(init_xavier)` and check whether the weight of
       `net.layers[0]` changes.
    1. Add `nn.Dropout(0.5)` after the `nn.ReLU()` in the list, call
       `net.eval()`, and pass the same input through the model twice.
    1. The method `load_state_dict` is the inverse of `state_dict`: it
       copies a dictionary of saved tensors into a model. Call
       `net.load_state_dict(ModuleListMLP().state_dict())`.
    1. Which of these failures are silent and which raise an error? Explain
       all three from the same missing registration.

2. **Widening a residual block.** `ResidualBlock` requires its input and
   output widths to agree. Suppose a block maps width $d$ to a larger width
   $d'$, so its body ends in a $d'$-wide layer and the skip path must also
   produce width $d'$. Give one way to build that skip path with
   parameters and one without. For each, count the extra parameters and
   state which output coordinates still receive the identity path.

3. [code] **A module from scratch.** ● In plain Python and NumPy, without any
   framework base class, write a `Parameter` class that wraps an array and
   a minimal `Module` class whose `__setattr__` registers every assigned
   `Parameter` or `Module`. Give `Module` a `parameters()` method that
   recurses into the registered children. Write a `Linear` subclass of
   `Module` that holds a weight and a bias, build a two-layer MLP from two
   instances of it, and verify that `parameters()` returns all four arrays.
   Then store the two layers in a plain list, check what `parameters()`
   returns, and extend `Module` so that the list version finds all four
   arrays as well.

    *Adapted from CMU 10-714,
    [Homework 2](https://github.com/dlsyscourse/hw2), Question 2.*

4. [code] **Lazy input width.** Build
   `net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))`
   and pass a batch with 20 features through it, then a batch with 30
   features. Explain the outcome from what the first forward pass did to
   each layer. Then describe a model that accepts inputs of either width
   while sharing every layer after the first.

[Discussions](https://d2l.discourse.group/t/36752)

## Parameters, State, and Memory <a id="sec_parameters" name="sec_parameters"></a>

In the previous section, we organized models as trees of modules so frameworks
can find every parameter automatically. Until now we could let the framework
manage those tensors behind the scenes without asking what else a model holds or
how much memory training requires. At small scale, those details rarely bite. At
large scale, they dominate every engineering decision. Consider an
8-billion-parameter model such as the Llama 3 model from
[Section 5.1](#sec_model_construction). Storing its weights in 32-bit floating point
takes 32 GB, yet *training* it requires four times as much (128 GB) before
processing a single example: every parameter needs a matching gradient, and the
Adam optimizer ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)) maintains two additional tensors of the same
size for running averages of the gradients and squared gradients. That already
exceeds the memory of an 80 GB GPU.

Computing such budgets accurately requires knowing every tensor a model owns and
the role each one plays. Everyday workflows depend on the exact same inventory:
checkpoints must capture every persistent tensor the forward pass depends on,
GPU transfers must move them all together, and fine-tuning must specify cleanly
which tensors the optimizer may update.

Frameworks unify all of these operations through *registration*
([Section 5.1](#sec_model_construction)): each layer registers its tensors into the
module tree under structured names, allowing optimizers, checkpoint savers, and
device-transfer routines to walk that single tree. This section surveys that
state tree in three parts. First, we distinguish trainable *parameters* from
non-trainable *buffers*. Second, we account for training memory in bytes per
parameter and show how to count parameters without allocating their storage.
Third, we cover two recurring parameter patterns, weight tying and parameter
freezing, used throughout language modeling and transfer learning.

<a id="parameters-state-memory-parameters-state-and-memory" name="parameters-state-memory-parameters-state-and-memory"></a>

```python
import torch
from torch import nn
```

### The State Tree <a id="the-state-tree" name="the-state-tree"></a>

#### Access by Path <a id="subsec_param-access" name="subsec_param-access"></a>

Our running example is a compact residual MLP: an input layer projecting 20
features to 64 hidden units, two 64-wide residual blocks, and a 10-unit output
layer. We redefine `ResidualBlock` from [Section 5.1](#sec_model_construction) here so
the notebook stands on its own: each block adds the output of a two-layer *body*
directly to its input.

<a id="parameters-state-memory-accessing-parameters-1" name="parameters-state-memory-accessing-parameters-1"></a>

```python
class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(num_hiddens, num_hiddens), nn.ReLU(),
            nn.Linear(num_hiddens, num_hiddens))

    def forward(self, X):
        return X + self.body(X)

net = nn.Sequential(nn.Linear(20, 64), ResidualBlock(64),
                    ResidualBlock(64), nn.Linear(64, 10))
X = torch.randn(2, 20)
net(X).shape
```

Parameters sit at the leaves of the module tree. The dotted path to any leaf
([Figure: The module tree of the residual MLP that we build at the end of this…](#fig_blocks)) mirrors how we index into it in Python, which is handy
for inspecting a single layer during debugging. Optimizers and checkpoint
writers, however, need *every* leaf at once, so each framework provides a
full-tree traversal yielding all parameters alongside their paths.

In PyTorch it is `named_parameters()`. Each parameter is an `nn.Parameter`,
a tensor that registers itself with the module system as trainable, and
its gradient `.grad` stays `None` until backpropagation fills it.

This residual MLP contains 12 parameter tensors in total. Below we inspect the
total count along with the four tensors belonging to the first residual block:

<a id="parameters-state-memory-accessing-parameters-5" name="parameters-state-memory-accessing-parameters-5"></a>

```python
named = list(net.named_parameters())
len(named), [(name, p.shape) for name, p in named[2:6]]
```

A name like `1.body.0.weight` traces the path from child `1` of `net` (the first residual block) through `body` and its first layer `0` to `weight` (`net[1].body[0].weight`). In Gluon, `grad_req == 'write'` marks trainable parameters; in PyTorch, `state_dict()` keys match `named_parameters()` whenever the model has no buffers:
<a id="parameters-state-memory-accessing-parameters-6" name="parameters-state-memory-accessing-parameters-6"></a>

```python
list(net.state_dict()) == [name for name, _ in net.named_parameters()]
```

Every framework utility traverses this same state tree under these paths. The
equality above holds only because every tensor in our residual MLP happens to be
trainable, which is not true of all layers.

#### Parameters and Buffers <a id="subsec_params_buffers" name="subsec_params_buffers"></a>

Suppose a model standardizes its inputs using a feature-wise mean and standard
deviation computed once from the training set. Those statistics must be saved
inside checkpoints (without them, predictions at inference time would be wrong)
and moved onto the GPU alongside the weights, yet the optimizer must *never*
update them via gradient descent, because they are data statistics rather than
learned weights. Storing them as plain Python attributes fails, since module
traversals ignore plain attributes ([Section 5.1](#sec_model_construction)). Batch
normalization ([Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm), (Ioffe & Szegedy, 2015)) relies on
the exact same category of state: running means and variances updated during
training forward passes and applied during inference.

Such persistent, non-trainable tensors are commonly called *buffers*, and every
framework lets us register them so checkpoints and device moves include them
while optimizers skip them. This yields a simple three-way rule for every tensor
inside a layer: register it as a *parameter* if the optimizer should update it,
register it as a *buffer* if checkpoints and device transfers need it without
gradients, and keep it as an ordinary local variable if it lives only for one
forward/backward pass (such as intermediate activations cached by
backpropagation in [Section 4.3](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_backprop)). Architectural constants like layer
widths remain plain Python attributes. [Table: The four kinds of value in a layer, and what the optimizer, a…](#tab_bg_tensor_kinds) collects
these rules for later reference.

The four kinds of value in a layer, and what the optimizer, a checkpoint and a device move do with each.

<a id="tab_bg_tensor_kinds" name="tab_bg_tensor_kinds"></a>

| Kind | Example | Updated by the optimizer | Saved in checkpoints | Moved with the model |
|---|---|---|---|---|
| parameter | weights, biases | yes | yes | yes |
| buffer | input statistics, BatchNorm running means | no | yes | yes |
| plain attribute | layer widths | no | no | no |
| local variable | intermediate activations | no | no | no |

To illustrate, we build a `Standardizer` module that normalizes its inputs with
a precomputed per-feature mean and standard deviation before applying a linear
layer.

`self.register_buffer(name, tensor)` registers a non-trainable buffer.
<a id="parameters-state-memory-parameters-and-buffers-1" name="parameters-state-memory-parameters-and-buffers-1"></a>

```python
class Standardizer(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)
        self.out = nn.Linear(4, 2)

    def forward(self, X):
        return self.out((X - self.mean) / self.std)

sample = torch.randn(100, 4) * torch.arange(1., 5.)
standardizer = Standardizer(sample.mean(0), sample.std(0, correction=0))
list(standardizer.state_dict())
```

Inspecting the trainable vs. non-trainable state confirms that checkpoints see
all four tensors while optimizers see only the linear layer's weight and bias:
<a id="parameters-state-memory-parameters-and-buffers-2" name="parameters-state-memory-parameters-and-buffers-2"></a>

```python
[name for name, _ in standardizer.named_parameters()]
```

Registration governs more than checkpointing and optimization: whole-model operations such as dtype casting ([Section 5.5](#sec_numerics)) and GPU transfers ([Section 5.7](#sec_use_gpu)) traverse the exact same state tree, moving parameters and buffers alike while leaving unregistered plain attributes behind.

### Training Memory <a id="training-memory" name="training-memory"></a>

#### Bytes per Parameter <a id="bytes-per-parameter" name="bytes-per-parameter"></a>

How much memory does it take to train our residual MLP? Focusing on model and
optimizer state alone, memory scales with three per-parameter components: the
parameter itself, its gradient, and any per-parameter optimizer state. Plain
minibatch SGD keeps no state, so in 32-bit floating point (fp32, 4 bytes per
number) it consumes 8 bytes per parameter. Adam adds two fp32 tensors per
parameter: exponential moving averages of the gradient and of the squared
gradient. Because nearly all large-scale training runs use Adam or a close
variant, that 16-byte figure is the practical baseline:

| Training state                       | Precision | Bytes per parameter |
|--------------------------------------|-----------|---------------------|
| Weights                              | fp32      | 4                   |
| Gradients                            | fp32      | 4                   |
| Adam's average of the gradients      | fp32      | 4                   |
| Adam's average of their squares      | fp32      | 4                   |
| Total                                |           | 16                  |

These 16 bytes per parameter represent a strict lower bound. They exclude
intermediate *activations* saved during the forward pass for backpropagation
(which grow with batch size and sequence length), temporary kernel workspaces,
and allocator fragmentation, all of which we measure directly on a GPU in
[Section 5.7](#sec_use_gpu). For our residual MLP, that baseline comes out to:

<a id="parameters-state-memory-counting-parameters-counting-bytes-1" name="parameters-state-memory-counting-parameters-counting-bytes-1"></a>

```python
n = sum(p.numel() for p in net.parameters())
weights, grads, adam_state = 4 * n, 4 * n, 8 * n   # bytes, all fp32
print(f'{n} parameters: {(weights + grads + adam_state) / 2**20:.2f} MiB '
      'for weights + gradients + Adam state')
```

We can double-check that count by hand: the input layer contributes
$20 \times 64 + 64 = 1344$ parameters, each residual block contributes
$2 \times (64 \times 64 + 64) = 8320$, and the output layer adds
$64 \times 10 + 10 = 650$, totaling 18,634 parameters. Adam's optimizer state is
not just a theoretical entry in a table: it is real memory allocated tensor by
tensor, adding two full copies of the model:

<a id="parameters-state-memory-counting-parameters-counting-bytes-2" name="parameters-state-memory-counting-parameters-counting-bytes-2"></a>

```python
adam = torch.optim.Adam(net.parameters())
net(X).sum().backward()
adam.step()
moments = sum(t.numel() for state in adam.state.values()
              for t in state.values() if t.ndim > 0)
moments == 2 * n
```

`Adam` allocates the two moments of each parameter on its first `step()`.

For our tiny MLP, that baseline is a negligible 0.28 MiB, which is why memory
barely crossed our minds in earlier chapters. Scale the exact same arithmetic to
an 8-billion-parameter model, however, and you immediately hit 128 GB regardless
of batch size. You might hope that 16-bit *mixed-precision* training
([Section 5.5](#sec_numerics)) cuts this static floor in half. Surprisingly, it does
not: mixed precision keeps fp32 master copies of the weights and fp32 Adam
moments so tiny updates do not vanish under rounding
(Micikevicius et al., 2018), and the 16-bit values that the
forward pass uses are cast from them.

#### Counting Without Allocating <a id="subsec_count_without_alloc" name="subsec_count_without_alloc"></a>

Every parameter count above inspected tensors that had already been allocated.
For an 8B model, that gets the order backwards: checking whether 32 GB of
weights fit in RAM should not require allocating 32 GB first. Fortunately,
counting parameters requires only shapes and dtypes, both of which are
determined purely by constructor arguments. Consider the output projection of
Llama 3 8B, mapping a 4,096-dimensional hidden state to logits over 128,256
vocabulary *tokens*. Its weight matrix has
$4096 \times 128{,}256 = 525{,}336{,}576$ entries (2.1 GB in fp32). Below, we
instantiate and count this layer without allocating its storage.

Constructing a module inside `with torch.device('meta'):` creates *meta* tensors that carry shapes and dtypes without allocating storage:
<a id="parameters-state-memory-counting-without-allocating-1" name="parameters-state-memory-counting-without-allocating-1"></a>

```python
with torch.device('meta'):
    head = nn.Linear(4096, 128256, bias=False)   # shapes, no data
n_head = sum(p.numel() for p in head.parameters())
print(head.weight.device, f'{n_head:,} parameters, '
      f'{4 * n_head / 1e9:.1f} GB in fp32')
```

To materialize a meta-device model without wasting time on random initialization before loading a checkpoint, call `to_empty(device=...)` and then `load_state_dict`:
<a id="parameters-state-memory-counting-without-allocating-2" name="parameters-state-memory-counting-without-allocating-2"></a>

```python
with torch.device('meta'):
    clone = nn.Sequential(nn.Linear(20, 64), ResidualBlock(64),
                          ResidualBlock(64), nn.Linear(64, 10))
clone = clone.to_empty(device='cpu')   # memory, no values yet
clone.load_state_dict(net.state_dict())
torch.equal(clone(X), net(X))
```

Running the same abstract inspection across every layer of an 8B model yields
its exact 8-billion parameter count, along with the 128 GB training floor, without
allocating a single byte of tensor memory.

### Shared and Frozen Parameters <a id="shared-and-frozen-parameters" name="shared-and-frozen-parameters"></a>

#### Tied Parameters <a id="tied-parameters" name="tied-parameters"></a>

A single parameter tensor can play multiple roles inside a network. The classic
example comes from language modeling ([Section 8.3](13_chapter_recurrent-neural-networks.md#sec_language-model)), where a
model reads tokens from a vocabulary $V$ and predicts the next token. Its input
*embedding* is a $|V| \times d$ lookup table whose $v^\textrm{th}$ row is the
$d$-dimensional representation of token $v$, while its output head projects a
$d$-dimensional hidden state back to $|V|$ token logits: another $|V| \times d$
table with the exact same geometry and semantic meaning. *Tying* both layers to
one shared weight matrix eliminates $|V| \times d$ parameters and often improves
generalization (Press & Wolf, 2017; Inan et al., 2017): tokens that
behave interchangeably as inputs naturally deserve similar scores as outputs,
and weight tying enforces a single unified token geometry. The memory savings
can be dramatic: in GPT-2 small (Radford et al., 2019), the tied
$50257 \times 768$ table accounts for roughly 38.6 million of the model's 124
million parameters, nearly a third of the entire network.

![One weight matrix W, two call sites: the embedding looks up a row by token id, the output head multiplies by its transpose to produce logits. Tying means both point at the same tensor, so gradients from both uses sum into one place.](img/bg-weight-tying.svg)

<a id="fig_bg_weight-tying" name="fig_bg_weight-tying"></a>

[Figure: One weight matrix W, two call sites: the embedding looks up a row by…](#fig_bg_weight-tying) illustrates the two call sites. We verify the
mechanics on a miniature language model, `ToyLM`, with a 100-token vocabulary
and hidden width $d = 16$.

Assigning `self.head.weight = self.emb.weight` aliases both layers to the same `nn.Parameter` tensor:
<a id="parameters-state-memory-tied-parameters-1" name="parameters-state-memory-tied-parameters-1"></a>

```python
class ToyLM(nn.Module):
    def __init__(self, vocab_size, d, tied=True):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.body = nn.Linear(d, d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        if tied:
            self.head.weight = self.emb.weight   # one tensor, two roles

    def forward(self, tokens):
        return self.head(torch.relu(self.body(self.emb(tokens))))

lm = ToyLM(vocab_size=100, d=16)
lm.head.weight is lm.emb.weight
```

Does the shared matrix get counted once or twice? We compare the tied model
against an untied counterpart.

<a id="parameters-state-memory-tied-parameters-2" name="parameters-state-memory-tied-parameters-2"></a>

```python
untied = ToyLM(vocab_size=100, d=16, tied=False)
(sum(p.numel() for p in lm.parameters()),
 sum(p.numel() for p in untied.parameters()))
```

The tied model contains $1600 + 272 = 1872$ parameters (one embedding table plus
the body layer), whereas the untied version adds a second $100 \times 16$ table
for 3472 parameters in all.

Both `collect_params()` and `state_dict()` retain both keys (`emb.weight` and `head.weight`) pointing to the shared storage (PyTorch's `named_parameters()`, printed below, lists the shared tensor only once):
<a id="parameters-state-memory-tied-parameters-3" name="parameters-state-memory-tied-parameters-3"></a>

```python
sd = lm.state_dict()
(sd['emb.weight'].data_ptr() == sd['head.weight'].data_ptr(),
 [name for name, _ in lm.named_parameters()])
```

What happens during backpropagation when a tensor is used twice? By the
multivariable chain rule, each call site contributes its own gradient term, and
both contributions sum into the gradient of the shared tensor. Writing
$\mathbf{W}_\textrm{emb}$ and $\mathbf{W}_\textrm{head}$ for the two tables of
the untied model initialized to the same values as the tied matrix $\mathbf{W}$,
the two models compute the exact same function and satisfy

$$\frac{\partial L}{\partial \mathbf{W}} =
\frac{\partial L}{\partial \mathbf{W}_\textrm{emb}} +
\frac{\partial L}{\partial \mathbf{W}_\textrm{head}}.$$

We verify this identity numerically by copying the tied weights into the
untied model and comparing gradients on the same batch:

<a id="parameters-state-memory-tied-parameters-4" name="parameters-state-memory-tied-parameters-4"></a>

```python
untied.load_state_dict(lm.state_dict())   # same values, separate tensors
tokens = torch.randint(0, 100, (2, 8))
lm(tokens).sum().backward()
untied(tokens).sum().backward()
torch.allclose(lm.emb.weight.grad,
               untied.emb.weight.grad + untied.head.weight.grad)
```

#### Frozen Parameters <a id="subsec_freezing" name="subsec_freezing"></a>

When fine-tuning a pretrained network on a new task ([Fine-Tuning](28_chapter_computer-vision.md#sec_fine_tuning)),
a common strategy is to keep the pretrained backbone fixed and train only a
fresh output head, dramatically cutting both data requirements and optimizer
memory. Locking parameters against gradient updates is called *freezing*. Below we
freeze every layer except the output head of a fresh residual MLP, leaving just
650 of its 18,634 parameters trainable.

Setting `p.requires_grad = False` on backbone parameters excludes them from gradient accumulation:
<a id="parameters-state-memory-freezing-parameters-1" name="parameters-state-memory-freezing-parameters-1"></a>

```python
finetune = nn.Sequential(nn.Linear(20, 64), ResidualBlock(64),
                         ResidualBlock(64), nn.Linear(64, 10))
for p in finetune[:-1].parameters():
    p.requires_grad = False

(sum(p.numel() for p in finetune.parameters() if p.requires_grad),
 sum(p.numel() for p in finetune.parameters()))
```

Taking one Adam step should now update only the output head while leaving all
earlier layers untouched. We check every parameter before and after the step.

<a id="parameters-state-memory-freezing-parameters-2" name="parameters-state-memory-freezing-parameters-2"></a>

```python
head_opt = torch.optim.Adam(
    (p for p in finetune.parameters() if p.requires_grad), lr=0.1)
before = [p.clone() for p in finetune.parameters()]
finetune(X).sum().backward()
head_opt.step()
[not torch.equal(b, p) for b, p in zip(before, finetune.parameters())]
```

Only the output head's weight and bias changed, and the optimizer allocated
Adam moments for just those 650 trainable parameters.
Freezing comes with two subtle pitfalls, neither of which raises an error.
First, freezing a parameter does *not* reclaim optimizer state that has already
been allocated. If an Adam optimizer was constructed over all parameters and has
already stepped, it continues holding 8 bytes per parameter of running moments
even for layers frozen later: harmless for 18,634 parameters, but costly at
8-billion-parameter scale (as explored in the exercises).

The second pitfall is even easier to overlook: freezing blocks gradients, yet
some layer state mutates *without* gradients. In particular, batch normalization
([Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm)) updates its running mean and variance during the
*forward pass* whenever the layer runs in training mode, completely bypassing
the optimizer. Whether freezing a BatchNorm layer's trainable weights also locks its running
statistics therefore depends on the framework. Below we pass a shifted batch
through a frozen BatchNorm layer in training mode, with no optimizer step at
all, and check whether its running mean drifts.

<a id="parameters-state-memory-freezing-parameters-4" name="parameters-state-memory-freezing-parameters-4"></a>

```python
bn = nn.BatchNorm1d(4)
for p in bn.parameters():
    p.requires_grad = False
before = bn.running_mean.clone()
bn(torch.randn(8, 4) + 3)          # training mode: the statistics update
torch.allclose(bn.running_mean, before)
```

The running mean moved. Freezing parameter gradients (`requires_grad=False`) is separate from switching the layer to evaluation mode (`bn.eval()`). Locking a BatchNorm layer during fine-tuning requires setting both.
Every parameter we inspected in this section (tied, frozen, or averaged) began
from initial values supplied by the framework. In the next section, we examine
how those initial values are chosen and how to control initialization across the
entire module tree.

### Summary <a id="summary-2" name="summary-2"></a>

A model's persistent state forms a tree of named tensors, and registration
determines which framework operations see each tensor: optimizers update
*parameters*, whereas checkpoints and device transfers also include *buffers*
(persistent tensors without gradients, such as running statistics), and
unregistered attributes are silently skipped. Training in fp32 with Adam
requires a baseline of 16 bytes per parameter before accounting for activations
(weights, gradients, and two Adam moments, or 128 GB for an 8B model), and abstract
shape inspection lets us compute such budgets without allocating memory. Weight
tying aliases one tensor across multiple roles so it is counted once and
receives the sum of gradients from all call sites; freezing halts gradient
updates but does not release existing optimizer state, and need not stop
forward-pass updates to BatchNorm running statistics.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. [code] **Running statistics.** This problem needs only one fact about
   the batch normalization layer of [Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm), the update
   below. In training mode the layer normalizes with the minibatch mean
   $\hat{\boldsymbol{\mu}}_\mathcal{B}$ and variance, and each training
   step updates the running mean $\bar{\boldsymbol{\mu}}$ by

   $$\bar{\boldsymbol{\mu}} \leftarrow \rho\\, \bar{\boldsymbol{\mu}} + (1 - \rho)\\, \hat{\boldsymbol{\mu}}_\mathcal{B}.$$

    1. A fresh layer starts from $\bar{\boldsymbol{\mu}} = \mathbf{0}$.
       Predict $\bar{\boldsymbol{\mu}}$ after the layer has processed $k$
       batches in training mode, each with minibatch mean 3 in every
       feature. Check the prediction for $k = 1, 5, 20$ on a fresh layer
       over 4 features, without any optimizer step, and read off the value
       of $\rho$ the layer uses by default.
    1. Suppose you registered $\bar{\boldsymbol{\mu}}$ as a trainable
       parameter and removed the update above. What gradient does the
       training loss send to $\bar{\boldsymbol{\mu}}$? How do the training
       loss and the evaluation accuracy then compare with those of an
       unmodified model?
    1. Find a loss in $\bar{\boldsymbol{\mu}}$ alone whose gradient step
       with learning rate $\eta$ on each minibatch reproduces the removed
       update, and state the $\eta$ that matches $\rho$.

2. [code] **Memory footprint.** Write a helper that reports, for each
   top-level block of `net`, its number of state entries and its bytes
   under fp32 Adam training with every parameter trained.
    1. Which block dominates? At what output width would the output layer
       overtake one residual block?
    1. Insert a batch normalization layer over the 64 hidden features
       between the two residual blocks. Extend the helper so that it costs
       the layer's running statistics correctly, and report each block's
       bytes per entry. For which blocks is the share of the total bytes
       larger than the share of the total entries, and for which is it
       smaller? Explain both directions.

3. [code] **Tying and freezing.** Consider the tied `ToyLM` of this
   section.
    1. Freeze `lm.emb.weight` but leave `lm.head` alone. How many trainable
       parameters remain, and what does this show about the interaction
       between tying and freezing?
    1. Starting from the values of `lm`, build a model whose embedding stays
       fixed while its head adapts, and verify both properties after one
       optimizer step. How many parameters does it store and how many does
       it train, compared with a fully trainable `lm`?

4. **Fine-tuning memory.** A language model has 8 billion parameters. Its
   output layer is a $4096 \times 128{,}256$ matrix, not tied to the
   embedding. All state is fp32, and the optimizer is Adam.
    1. How many bytes do weights, gradients, and Adam's running averages take when
       every parameter is trained? How many 80 GB GPUs does that state
       alone fill?
    1. Freeze everything except the output layer, and build the optimizer
       over the output layer only. How many bytes does the persistent state
       take now, and does it fit on one 80 GB GPU?
    1. Suppose instead that an optimizer built over all parameters took
       one step before the freeze and is kept afterwards. How many bytes
       remain allocated, and does the state still fit?

[Discussions](https://d2l.discourse.group/t/36753)

## Initialization <a id="sec_init_param" name="sec_init_param"></a>

Every neural network we have trained so far started from random weights, usually
drawn by the framework's default initializer. Yet [Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability)
showed just how unforgiving that starting point can be: if each layer slightly
amplifies or attenuates activations, a deep stack compounds the factor
exponentially, stalling training before it even begins.

That section also derived the remedy for a single layer: draw weights with
standard deviation $g/\sqrt{n_\textrm{in}}$, where $n_\textrm{in}$ is the
layer's input width and the *gain* $g$ compensates for the activation function
that follows: $g = \sqrt{2}$ before a ReLU (He initialization,
[He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init)) and $g = 1$ for a linear output. Under that rule, each
layer preserves the mean square of its input.

You might expect that applying this rule to every layer settles initialization
once and for all. Surprisingly, it does not. In a residual network, activations
still explode with depth even when every individual layer obeys He
initialization. Each residual block adds the output of its body $f$
([Section 5.1](#sec_model_construction)) to its input. If the body preserves the input
mean square and produces an output uncorrelated with the input, their sum has
*double* the mean square. Across 32 residual blocks, the activation standard
deviation balloons by $2^{16} \approx 65{,}000$ before a single gradient step is
taken.

Sound initialization therefore depends on the *architecture's wiring*, not just
individual layer types, and we need clean mechanisms for applying custom rules
across a module tree. The first half of this section covers the mechanics: applying initializers
across an entire module tree, bounding extreme draws with truncated normals,
writing custom initializers, and editing weights in place. Slow down for the second half, where
we analyze variance growth across residual blocks and fix it by scaling down or
zeroing each block's output projection.

<a id="init-initialization" name="init-initialization"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Applying Initializers <a id="applying-initializers" name="applying-initializers"></a>

As we saw in [Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability), default linear-layer
initializers do not apply He initialization ([He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init)). To
apply He initialization (or the depth-dependent residual scaling we derive
shortly) across an entire model, we walk the module tree
([Section 5.1](#sec_model_construction)). Below we compare default versus He
initialization on a 10-layer ReLU stack of width 256 (without biases) fed 1,024
standard-normal inputs.

PyTorch's default draws from $U(-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}})$ (one-sixth of He's variance). `net.apply(init_he)` invokes `init_he` on every submodule, using the in-place `nn.init.kaiming_normal_` (trailing underscore) so existing `nn.Parameter` references remain intact:
<a id="init-applying-initializers-1" name="init-applying-initializers-1"></a>

```python
net = nn.Sequential(*[module for _ in range(10) for module in
                      (nn.Linear(256, 256, bias=False), nn.ReLU())])
X = torch.randn(1024, 256)
print(f'default: mean square of the output {net(X).pow(2).mean():.2g}')

def init_he(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')

net.apply(init_he)
print(f'He:      mean square of the output {net(X).pow(2).mean():.2g}')
```

Under the default initializer, the output mean square collapses by orders of
magnitude because every layer multiplies variance by a factor strictly less than
one. Switching to He initialization brings the output mean square right back to
within roughly a factor of two of 1 (the input mean square), with the remaining spread
coming simply from random finite-width fluctuations compounding across ten
layers.

This pattern is the whole interface. Later chapters package it as helper
functions, such as `init_cnn` for convolutional networks, but each is a
function like `init_he` handed to `apply`.

#### Truncated Normals <a id="subsec_truncated_normals" name="subsec_truncated_normals"></a>

A standard Gaussian gets the variance right, but its tails extend to infinity.
For a tiny layer that rarely matters; across the $10^8$ weights of a large
model, however, dozens of entries are virtually guaranteed to land beyond five
standard deviations. To avoid extreme initial outliers, modern language and
vision models such as BERT and the Vision Transformer draw from a *truncated
normal* that rejects and redraws samples outside a fixed multiple of $\sigma$
(Devlin et al., 2018; Dosovitskiy et al., 2021). Clipping
the tails also trims the variance slightly, which some framework implementations
compensate for by rescaling and others leave as is.

`nn.init.trunc_normal_` takes *absolute* cutoffs `a` and `b` (defaulting to $\pm 2$), so truncating at $\pm 2\sigma$ for `std=0.02` requires passing `a=-0.04, b=0.04`:
<a id="init-truncated-normals" name="init-truncated-normals"></a>

```python
w = torch.empty(1000, 1000)
nn.init.normal_(w, std=0.02)
print(f'normal:    std {w.std():.4f}, max weight {w.abs().max():.4f}')
nn.init.trunc_normal_(w, std=0.02, a=-0.04, b=0.04)
print(f'truncated: std {w.std():.4f}, max weight {w.abs().max():.4f}')
```

Out of one million standard normal draws with $\sigma = 0.02$, extreme weights
approach $5\sigma = 0.1$, whereas the truncated normal guarantees
$|w| \leq 0.04$. Clipping the tails lowers the empirical standard deviation from
$0.02$ to roughly $0.0176$. Fixed-$\sigma$ recipes like BERT simply accept that
slight reduction, while variance-preserving schemes rescale after truncation to
hit the exact target variance.

### Custom Initializers and Direct Edits <a id="custom-initializers-and-direct-edits" name="custom-initializers-and-direct-edits"></a>

Whenever built-in initializers do not match what a paper or architecture calls
for, we can write our own initializer or edit parameter tensors directly. Both
build on each framework's initializer interface:

In PyTorch, an initializer is a function that overwrites a parameter in place.

#### A Rule with a Gain of Our Choice <a id="a-rule-with-a-gain-of-our-choice" name="a-rule-with-a-gain-of-our-choice"></a>

We now implement the gain-parameterized normal rule from the introduction: draw
weights with standard deviation $g/\sqrt{n_\textrm{in}}$ for any chosen gain
$g$. He initialization corresponds to $g = \sqrt{2}$, and our residual-network
experiments below will also test $g = 1$, $g = 1/\sqrt{N}$ (for $N$ blocks), and
$g = 0$ on each block's output projection. Writing one reusable initializer
handles all four cases cleanly.

The function follows the convention of `torch.nn.init`: it overwrites the
tensor it is given, and its name ends in an underscore. A PyTorch weight has
shape $(n_\textrm{out}, n_\textrm{in})$:

<a id="init-custom-initializers-1" name="init-custom-initializers-1"></a>

```python
def scaled_normal_(weight, gain):
    nn.init.normal_(weight, std=gain / math.sqrt(weight.shape[1]))
```

#### Direct Edits <a id="direct-edits" name="direct-edits"></a>

Occasionally we want to modify parameter values directly, either right after
initialization or after loading weights. Because ReLU is positively homogeneous,
halving the final layer's weights in our ten-layer stack halves every output
activation and should therefore reduce the output mean square by a factor of
four.

Wrap in-place edits on leaf `nn.Parameter` tensors in `with torch.no_grad():` so autograd does not reject them.
<a id="init-custom-initializers-2" name="init-custom-initializers-2"></a>

```python
before = net(X).pow(2).mean()
with torch.no_grad():
    net[-2].weight *= 0.5
print(f'{before:.2g} before, {net(X).pow(2).mean():.2g} after')
```

Sure enough, the output mean square drops to exactly one-quarter of its prior
value.

### Initialization of Residual Networks <a id="initialization-of-residual-networks" name="initialization-of-residual-networks"></a>

#### Variance Growth across Blocks <a id="variance-growth-across-blocks" name="variance-growth-across-blocks"></a>

Earlier we claimed that a deep residual stack explodes at initialization even
when every individual layer follows He's rule. To prove it, note that a residual block
computes $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$. Take the
two-layer body from [Section 5.1](#sec_model_construction), expanded fourfold in the
middle as in many modern residual blocks and transformers: a linear layer from
width $d$ to $4d$, a ReLU, and a linear *output projection* from $4d$ back to
$d$. All biases start at zero. The first layer uses He initialization
($g = \sqrt{2}$) because a ReLU follows it, while the output projection uses
standard deviation $g/\sqrt{4d}$ for a gain $g$ that we leave free ($g = 1$
being the standard linear-layer rule from [Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability)).

![The mean square of the signal at each point of one residual block. The He layer doubles $m_k$, the ReLU halves it again, and the output projection multiplies it by $g^2$. The identity path carries $m_k$ around the body, and the two mean squares add at the sum.](img/bg-res-variance.svg)

<a id="fig_bg_res-variance" name="fig_bg_res-variance"></a>

Let $m_k$ denote the mean square of the entries of $\mathbf{x}_k$;
[Figure: The mean square of the signal at each point of one residual block](#fig_bg_res-variance) follows it through the block. Passing
through the first linear layer doubles $m_k$, and the ReLU halves it back to
$m_k$ ([He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init)). The output projection then scales the mean
square by $4d \cdot g^2/(4d) = g^2$, so the body output $f_k(\mathbf{x}_k)$ has
mean square $g^2 m_k$. Now comes the crucial step: because the output
projection's weights are zero-mean and independent of $\mathbf{x}_k$, the body
output $f_k(\mathbf{x}_k)$ is uncorrelated with the skip signal $\mathbf{x}_k$.
Their mean squares therefore add:

$$m_{k+1} = m_k + g^2 m_k = (1 + g^2)\\, m_k.$$

Every block inflates the activation mean square by $1 + g^2 \gt  1$ whenever
$g \neq 0$. At $g = 1$, each block doubles the variance, so across $N$ blocks
the activation standard deviation grows by $2^{N/2}$: $2\times$ after 2 blocks,
$16\times$ after 8 blocks, and $65{,}536\times$ after 32 blocks. Every single
layer respected the single-layer variance rule, yet the network as a whole
blew up because that local rule is blind to the skip connection adding the input
back at every block.

#### Scaling Down the Output Projection <a id="scaling-down-the-output-projection" name="scaling-down-the-output-projection"></a>

Across $N$ blocks, the per-block factor compounds to $(1 + g^2)^N$. Keeping
activations well scaled at arbitrary depth therefore requires shrinking $g$ as
$N$ grows. Choosing $g^2 = 1/N$, scaling every body's output projection by
$1/\sqrt{N}$, bounds the compounding cleanly:

$$m_N = \left(1 + \frac{1}{N}\right)^N m_0 \leq e\\, m_0,$$

because $(1 + 1/N)^N$ increases monotonically to $e$. The activation standard
deviation now grows by at most $\sqrt{e} \approx 1.65$ regardless of depth
($1.5$ after 2 blocks, $1.60$ after 8, and $1.64$ after 32). The same
$1/\sqrt{N}$ scaling is widely used in practice: GPT-2
(Radford et al., 2019), for example, shrinks the initial standard
deviation of the output projection of every residual *branch* by $1/\sqrt{N}$,
where $N$ is the total number of residual branches in the network. Its blocks
normalize their inputs, so the growth is additive rather than multiplicative
(see the exercises), and the same scaling keeps the sum bounded. Fixup
(Zhang et al., 2019) derives a depth-dependent scaling of this kind
for residual networks that have no normalization layers at all.

#### Zero Output Projections <a id="zero-output-projections" name="zero-output-projections"></a>

What if we push this idea to its limit and set $g = 0$? At first glance, zero
initialization sounds dangerous: zeroing *every* weight traps all hidden units
in identical symmetry forever ([Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability)). Zeroing *only*
the output projection of each residual body is completely different. At step
zero, every body outputs zero, so every block acts as an exact identity map and
the entire network starts out cleanly behaved while depth engages gradually
during training. Symmetry never freezes learning because the body's first layer
retains its random weights: on the first backward pass, the output projection
receives a nonzero gradient (since its ReLU inputs are nonzero), moving away
from zero immediately, and from the second step onward gradients flow freely
into the first layer as well. [Figure: Zeroing only the output projection $W_{\mathrm{out}}$ of a residual…](#fig_bg_zero-out-proj) lays out the three
stages and contrasts them with the all-zeros trap.

![Zeroing only the output projection $W_{\mathrm{out}}$ of a residual body. In the first forward pass the body outputs $f = 0$, so the block is the identity, but the hidden activations $\mathbf{h}$ are nonzero. The first backward pass therefore gives $W_{\mathrm{out}}$ the nonzero gradient $\boldsymbol{\delta}\mathbf{h}^\top$, where $\boldsymbol{\delta}$ is the gradient arriving at the body output, while $W_{\mathrm{in}}$ receives none. From the next step on both layers train. Bottom row: with both layers zeroed, $\mathbf{h} = 0$ and neither layer ever receives a gradient.](img/bg-zero-out-proj.svg)

<a id="fig_bg_zero-out-proj" name="fig_bg_zero-out-proj"></a>

Zero-initialized branches have a clear lineage.
Goyal et al. (2017) zeroed the final scale factor of each
residual block to train ResNets with large minibatches. Fixup combines zero
output projections with its depth-dependent scaling. Later work replaces the
zero matrix with a single learnable scalar per branch that starts at zero
(De & Smith, 2020; Bachlechner et al., 2021).

#### Measuring Variance across Depth <a id="subsec_variance_across_depth" name="subsec_variance_across_depth"></a>

We now test all three predictions empirically. `WideResidualBlock` implements our
$d \to 4d \to d$ residual block using our custom gain-scaled normal initializer, with gain
$\sqrt{2}$ on the expansion layer and a configurable `out_gain` on the output
projection:

<a id="init-watching-the-variance-compound-1" name="init-watching-the-variance-compound-1"></a>

```python
class WideResidualBlock(nn.Module):
    def __init__(self, d, out_gain):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(),
                                  nn.Linear(4 * d, d))
        for layer, gain in ((self.body[0], math.sqrt(2)),
                            (self.body[2], out_gain)):
            scaled_normal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)

    def forward(self, X):
        return X + self.body(X)
```

Next, `std_across_depth` builds a stack of `num_blocks` blocks of width 64,
feeds in 256 $\mathcal{N}(0, 1)$ inputs, and tracks the activation standard
deviation at the input and after every block:

<a id="init-watching-the-variance-compound-2" name="init-watching-the-variance-compound-2"></a>

```python
def std_across_depth(num_blocks, out_gain):
    net = nn.Sequential(*[WideResidualBlock(64, out_gain)
                          for _ in range(num_blocks)])
    X = torch.randn(256, 64)
    stds = [X.std().item()]
    with torch.no_grad():
        for block in net:
            X = block(X)
            stds.append(X.std().item())
    return stds
```

We compare all three gain schedules: unscaled ($g = 1$), scaled
($g = 1/\sqrt{N}$), and zero ($g = 0$), printing final standard deviations for
$N = 2, 8, 32$ and plotting the full depth profile at $N = 32$:

<a id="init-watching-the-variance-compound-3" name="init-watching-the-variance-compound-3"></a>

```python
gains = {'unscaled': lambda n: 1.0, 'scaled': lambda n: n ** -0.5,
         'zero': lambda n: 0.0}
profiles = {n: [std_across_depth(n, gain(n)) for gain in gains.values()]
            for n in (2, 8, 32)}
print(f'{"N":>3}' + ''.join(f'{name:>10}' for name in gains))
for n, stds in profiles.items():
    print(f'{n:>3}' + ''.join(f'{s[-1]:>10.3g}' for s in stds))
d2l.plot(list(range(33)), profiles[32], 'blocks', 'std of activations',
         legend=list(gains), yscale='log', figsize=(4.5, 3))
```

The empirical curves confirm our analysis. The unscaled stack grows by roughly
$\sqrt{2}$ per block (a straight line on the log scale), reaching anywhere
from about 20,000 to 200,000 after 32 blocks (most individual runs sit slightly
below the theoretical $\sqrt{\mathbb{E}[m_{32}]} = 65{,}536$ because multiplying
random positive factors produces a right-skewed distribution whose median falls
below the square root of its mean). With initial activations already in the tens
of thousands, there is little point even attempting to train the unscaled stack.
By contrast, the $1/\sqrt{N}$-scaled stack stays comfortably between 1.4 and 1.9
at every depth, matching our 1.5–1.65 prediction, while zeroing the output
projections holds the standard deviation flat at 1 across all 32 blocks.

Running a quick forward-pass diagnostic like this catches broken initializations
immediately before wasting GPU time on training. Notice, though, that it cannot
tell you whether $1/\sqrt{N}$ scaling or zero initialization will optimize
faster once training begins: both preserve signal scale at step zero, differing
only in whether the residual branches start active or wake up over the first few
updates.

Finally, remember that initialization controls only step zero. As gradient steps
update the weights, nothing in initialization alone guarantees that activations
stay well scaled, which is where normalization layers ([Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm))
step in.

### Summary <a id="summary-3" name="summary-3"></a>

Framework default initializers do not use He initialization, so deep networks
without normalization layers require explicit initialization (applied via
constructor arguments, tree-wide callbacks, or direct in-place edits), and
truncated normals prevent rare extreme outliers in large models. Crucially,
per-layer variance rules ([Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability)) are not enough for
residual architectures: adding each block's body back to its input multiplies
the activation mean square by $1 + g^2$, causing $g = 1$ to blow up by
$\sqrt{2}$ per block. Scaling each block's output projection by $1/\sqrt{N}$
caps activation growth at $\sqrt{e}$ for any depth $N$, while zeroing the output
projection starts every block as the identity without trapping the network in
symmetry.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **Truncated normal.** For a normal distribution truncated at
   $\pm 2\sigma$: what fraction of draws does the cut discard, and by how
   much does it shrink the standard deviation? Neither quantity has an
   elementary closed form; express both in terms of the standard normal
   density and distribution function and evaluate them using tabulated
   values. Verify the standard deviation against the printed output of the
   demonstration in [Truncated Normals](#subsec_truncated_normals), and the discarded
   fraction by counting the entries of its plain normal draw that lie
   beyond $\pm 2\sigma$.

2. [code] **Normalized inputs.** Many residual networks normalize the
   input of each body: the body reads $\mathbf{x}_k / r_k$, where $r_k$
   is the root mean square of the entries of $\mathbf{x}_k$ for each
   example, instead of $\mathbf{x}_k$.
    1. Show that the body output then has mean square $g^2$, whatever the
       scale of $\mathbf{x}_k$, and that with $m_0 = 1$ the mean square
       after $N$ blocks is $1 + N g^2$. How does the growth with depth
       compare with the unnormalized blocks of this section?
    1. Which gain keeps the mean square at the end of the stack equal to 2
       for every $N$? Compare it with the scaling of GPT-2.
    1. Add the normalization to `WideResidualBlock`, measure the standard
       deviation across depth for $g = 1$ and $g = 1/\sqrt{N}$ at $N = 32$,
       and compare with your predictions and with the
       measured plot in [Measuring Variance across Depth](#subsec_variance_across_depth).

3. [code] **Kaiming initialization.** Implement the Kaiming (He)
   initializers of [He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init), uniform and normal, with an
   explicit `nonlinearity` argument that switches the gain between `'relu'`
   and `'linear'`.
    1. Check both on the weight of a layer with 512 inputs and 256
       outputs by mean, standard deviation, and range: the normal
       initializer against the scaled normal initializer of this
       section, and the uniform initializer against its
       predicted bound and standard deviation. Explain any difference in
       range.
    1. Apply your normal initializer to the stack of
       [Measuring Variance across Depth](#subsec_variance_across_depth) with the `'relu'` gain on
       both layers of every block. Predict the factor by which each block
       multiplies the mean square, and check it against a measured curve
       added to the plot of [Measuring Variance across Depth](#subsec_variance_across_depth).

    *Adapted from CMU 10-714, [Homework 2](https://github.com/dlsyscourse/hw2)
    and [Homework 4](https://github.com/dlsyscourse/hw4).*

4. [code] **Gradients across depth.** ● The backward pass through a block
   multiplies the gradient by the transposed Jacobian of
   $\mathbf{x} \mapsto \mathbf{x} + f(\mathbf{x})$.
    1. Repeat the argument of this section for the backward pass. Show that
       the body multiplies the mean square of the gradient by $g^2$,
       although the backward pass sums over the outputs of each layer
       rather than its inputs, so that each block again multiplies it by
       $1 + g^2$.
    1. Verify the prediction for the three choices of gain at $N = 32$:
       compute the gradient of the sum of the outputs of the stack with
       respect to its input, and compare its mean square with that of the
       gradient at the output.

5. [code] **Data-driven calibration.** ● Initialize the stack of
   [Measuring Variance across Depth](#subsec_variance_across_depth) with the unscaled choice of
   gain, then calibrate it block by block on one minibatch of
   unit-variance inputs.
   For each block in turn, run the minibatch forward to that block,
   measure the standard deviation of its body output
   $f_k(\mathbf{x}_k)$, and rescale the block's output projection so that
   this standard deviation becomes $1/\sqrt{N}$. This adapts the
   layer-sequential unit-variance initialization of
   Mishkin & Matas (2016) to a residual stack.
    1. Explain why the blocks must be calibrated in order rather than all
       at once from a single forward pass.
    1. Explain why the calibration targets the body output rather than
       the block output $\mathbf{x}_k + f_k(\mathbf{x}_k)$.
    1. Predict the standard deviation at the end of the calibrated stack.
       Plot the calibrated depth-versus-standard-deviation curve next to
       that of the scaled choice of gain, and explain the difference.

[Discussions](https://d2l.discourse.group/t/36754)

## Custom Layers and Functions <a id="sec_custom_layer" name="sec_custom_layer"></a>

A deep learning framework's built-in library covers the standard layers everyone
needed yesterday: linear projections, activation functions, dropout. Research
moves faster than release cycles, however, and a newly proposed layer can take
years to appear in official libraries. *RMSNorm*, a normalization layer that
rescales each activation vector to unit root-mean-square magnitude, is a case in
point: published in 2019 (Zhang & Sennrich, 2019), it took years to reach
the standard layer libraries. Until then, every codebase that wanted
RMSNorm either implemented it by hand or imported a third-party version. To
behave like a first-class built-in layer, any custom layer we write must plug
seamlessly into the framework: its parameters must reach the optimizer, its
state must serialize into checkpoints and migrate onto GPUs, and it must slot
into sequential and custom containers alongside built-in layers.

Sometimes the obstacle is not the forward operation at all, but its derivative.
To squeeze an 8-billion-parameter model ([Section 5.1](#sec_model_construction)) into
tight memory, practitioners often quantize weights down to 4-bit integers,
cutting storage to just 4 GB (a quarter of 16-bit floating point). Quantizing a
finished model needs no gradients. *Training* with quantized weights in the
forward pass does, and there the rounding is in the way: it has derivative zero
almost everywhere, so any weight quantized inside the forward pass receives zero
gradient and stops learning.

In this section, we build both kinds of extensions. Because every framework
operation (optimization, checkpointing, and device movement) walks registered
state in the module tree ([Section 5.1](#sec_model_construction)), subclassing the
base module and registering our tensors is all it takes for a custom layer to
participate automatically. We progress through four concrete examples: a
stateless layer, `RMSNorm` with a learned parameter, a random-features layer
holding fixed non-trainable buffers, and a custom backward pass (the
*straight-through estimator*) that lets gradients flow through rounding.

<a id="custom-layers-custom-layers-and-functions" name="custom-layers-custom-layers-and-functions"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Layers without Parameters <a id="layers-without-parameters" name="layers-without-parameters"></a>

We start with the simplest possible custom layer: one that holds no state at
all. `CenteredLayer` subtracts the global mean from its input tensor. To build it,
we subclass the framework's base module and implement only the forward pass.

<a id="custom-layers-layers-without-parameters-1" name="custom-layers-layers-without-parameters-1"></a>

```python
class CenteredLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        return X - X.mean()
```

The vector `[1, 2, 3, 4, 5]` has mean 3, so `CenteredLayer` shifts it to run
from $-2$ to $2$:

<a id="custom-layers-layers-without-parameters-2" name="custom-layers-layers-without-parameters-2"></a>

```python
layer = CenteredLayer()
layer(torch.tensor([1.0, 2, 3, 4, 5]))
```

Because `CenteredLayer` shares the exact same module interface as built-in
layers, we can drop it directly into a sequential container after a linear layer
to center its outputs. The resulting mean should vanish; in floating-point
arithmetic, seeing a tiny residual around $10^{-8}$ or smaller is ordinary
rounding error rather than a bug.

<a id="custom-layers-layers-without-parameters-3" name="custom-layers-layers-without-parameters-3"></a>

```python
net = nn.Sequential(nn.Linear(8, 128), CenteredLayer())
Y = net(torch.rand(4, 8))
Y.mean()
```

### Layers with Parameters <a id="layers-with-parameters" name="layers-with-parameters"></a>

In [Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability), we saw how activation scales can drift
across depth depending on layer weights. A *normalization layer* removes that
sensitivity by rescaling each activation vector to a controlled magnitude and
giving the network a learned scale parameter to adjust it instead. We explore
this family in depth starting in [Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm); here, we implement
its cleanest member, *RMSNorm*.

#### RMSNorm <a id="rmsnorm" name="rmsnorm"></a>

Given an input vector $\mathbf{x} \in \mathbb{R}^d$ with root mean square
$\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$, RMSNorm divides $\mathbf{x}$ by its
RMS and scales the result elementwise by a learned *gain* vector
$\mathbf{g} \in \mathbb{R}^d$:

$$
\textrm{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \mathbf{g}.
$$

A small constant $\epsilon$ (such as $10^{-6}$) guards against division by
zero. With $\mathbf{g}$ initialized to $\mathbf{1}$, the output always has root
mean square close to 1 regardless of the input's scale. For example, for
$\mathbf{x} = (3, 4)$, the mean square is $(9 + 16)/2 = 12.5$ and the RMS is
$3.536$, yielding $(0.849, 1.131)$, and rescaling the input to $(300, 400)$
produces the exact same output. Geometrically ([Figure: RMSNorm in two dimensions](#fig_bg_rmsnorm)),
RMSNorm preserves the direction of $\mathbf{x}$ while projecting it onto the
sphere of radius $\sqrt{d}$, after which $\mathbf{g}$ stretches each coordinate
axis.

![RMSNorm in two dimensions. Left: with gain 1, every input (blue) moves along its ray from the origin onto the circle of radius $\sqrt{2}$ (orange); two inputs on the same ray, at lengths 0.6 and 2.9, land on the same point. Right: the gain $\mathbf{g} = (1.5, 0.5)$ stretches the circle into an ellipse with semi-axes $1.5\sqrt{2}$ and $0.5\sqrt{2}$.](img/bg-rmsnorm.svg)

<a id="fig_bg_rmsnorm" name="fig_bg_rmsnorm"></a>

RMSNorm streamlines *layer normalization* (Ba et al., 2016), which
additionally subtracts each example's mean (like a per-row `CenteredLayer`) and
adds a learned bias after rescaling. Zhang and Sennrich showed that dropping
mean-centering rarely hurts performance while cutting computation, which is why
many modern language models, including Llama 3 8B
(Grattafiori et al., 2024) ([Section 5.1](#sec_model_construction)), adopt
RMSNorm throughout.

Because $\mathbf{g}$ must be trained, the layer registers it as a parameter
([Section 5.2](#sec_parameters)); the rest of the implementation mirrors the formula
directly.

In PyTorch, assigning a tensor wrapped in `nn.Parameter` to an attribute
registers it.

<a id="custom-layers-layers-with-parameters-rmsnorm-1" name="custom-layers-layers-with-parameters-rmsnorm-1"></a>

```python
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, X):
        rms = X.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return self.gain * X / rms
```

We test `RMSNorm` on $(3, 4)$ and on the 100-fold rescaled vector
$(300, 400)$; both rows should map to $(0.849, 1.131)$:

<a id="custom-layers-layers-with-parameters-rmsnorm-2" name="custom-layers-layers-with-parameters-rmsnorm-2"></a>

```python
norm = RMSNorm(2)
norm(torch.tensor([[3.0, 4.0], [300.0, 400.0]]))
```

#### Registration <a id="registration" name="registration"></a>

Why wrap RMSNorm inside a module subclass rather than calling a plain function
with a standalone gain tensor? Because module registration automatically grants
our custom layer all four capabilities of built-in layers: parameter discovery
by optimizers, composability inside containers, checkpoint serialization, and
device migration ([Section 5.1](#sec_model_construction), [Section 5.2](#sec_parameters)).
We verify this end to end by sandwiching `RMSNorm` between two linear layers,
taking one gradient step so the gain moves off ones, and copying the full state
into a freshly initialized clone, after which both models should produce
identical outputs ([Section 5.6](#sec_read_write) extends this to disk checkpoints).

<a id="custom-layers-the-composability-guarantee-3" name="custom-layers-the-composability-guarantee-3"></a>

```python
net = nn.Sequential(nn.Linear(20, 8), RMSNorm(8), nn.Linear(8, 2))
X = torch.randn(4, 20)
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
net(X).pow(2).sum().backward()
optimizer.step()
clone = nn.Sequential(nn.Linear(20, 8), RMSNorm(8), nn.Linear(8, 2))
clone.load_state_dict(net.state_dict())
net[1].gain.data, torch.equal(net(X), clone(X))
```

Sure enough, the gain updates away from ones and the clone matches the trained
model bit for bit, with zero boilerplate inside `RMSNorm` beyond registering
`self.gain`.

#### Comparison with Framework Implementations <a id="comparison-with-framework-implementations" name="comparison-with-framework-implementations"></a>

Passing the integration checks proves our layer plugs into the framework
properly, not that its math is bug-free. Whenever a library offers a native
equivalent, testing our custom implementation against it with non-trivial
weights provides an immediate numerical sanity check.

We set a non-trivial gain (`linspace(0.5, 1.5, 8)`) on both our custom `RMSNorm` and the native `nn.RMSNorm` and verify that their outputs match:
<a id="custom-layers-checking-against-the-built-in" name="custom-layers-checking-against-the-built-in"></a>

```python
ours, native = RMSNorm(8), nn.RMSNorm(8, eps=1e-6)
with torch.no_grad():
    ours.gain.copy_(torch.linspace(0.5, 1.5, 8))
    native.weight.copy_(ours.gain)
X = torch.randn(16, 8)
torch.allclose(ours(X), native(X))
```

Whenever a built-in library layer matches your specification, prefer it in
production for maintenance and fused-kernel speed; write custom layers for
novel operations or modifications the library lacks.

### Layers with Fixed State <a id="layers-with-fixed-state" name="layers-with-fixed-state"></a>

Some layers depend on arrays that are neither learned by gradient descent nor
recomputed from scratch on every call: they are generated once at construction
and must remain fixed for the lifetime of the model. A classic example is a
*random features* layer (Rahimi & Recht, 2007), which projects a minibatch
$\mathbf{X}$ through a fixed standard-normal matrix
$\mathbf{W} \in \mathbb{R}^{d \times D}$, shifts by random phases
$\mathbf{b} \in \mathbb{R}^D$ drawn uniformly from $[0, 2\pi]$, and applies
cosine elementwise:

$$\mathbf{Z} = \sqrt{2/D}\\, \cos(\mathbf{X}\mathbf{W} + \mathbf{b}).$$

Each row of $\mathbf{Z}$ provides $D$ fixed nonlinear features—remarkably, even
without ever updating $\mathbf{W}$ or $\mathbf{b}$, a single trainable linear
layer placed on top can approximate rich nonlinear functions.

Just like the running statistics in `Standardizer` ([Parameters and Buffers](#subsec_params_buffers)),
$\mathbf{W}$ and $\mathbf{b}$ must stay fixed during optimization yet travel
with the model in checkpoints and across devices. We therefore register them as
buffers:
<a id="custom-layers-precomputed-state-buffers-1" name="custom-layers-precomputed-state-buffers-1"></a>

```python
class RandomFeatures(nn.Module):
    def __init__(self, d, num_features):
        super().__init__()
        self.register_buffer('W', torch.randn(d, num_features))
        self.register_buffer('b', 2 * torch.pi * torch.rand(num_features))

    def forward(self, X):
        return (2 / self.b.numel()) ** 0.5 * torch.cos(X @ self.W + self.b)
```

We now put `RandomFeatures` to work by fitting $y = \sin(3x)$ across 100 evenly
spaced points in $[-2, 2]$ using 500 random features feeding a single linear
layer trained with Adam. Because $\mathbf{W}$ and $\mathbf{b}$ are registered as
buffers rather than parameters, handing the whole model to the optimizer updates
only the linear head:

<a id="custom-layers-layers-with-fixed-state-1" name="custom-layers-layers-with-fixed-state-1"></a>

```python
x = torch.linspace(-2, 2, 100)
X, y = x.reshape(-1, 1), torch.sin(3 * x)

def mse(net, X, y):
    return ((net(X)[:, 0] - y) ** 2).mean()

net = nn.Sequential(RandomFeatures(1, 500), nn.Linear(500, 1))
optimizer = torch.optim.Adam(net.parameters(), lr=0.05)
for _ in range(500):
    optimizer.zero_grad()
    mse(net, X, y).backward()
    optimizer.step()
print(f'mean squared error {mse(net, X, y):.2g}')
d2l.plot(x, [y, net(X)[:, 0].detach()], 'x', 'y',
         legend=['sin(3x)', 'fit'], figsize=(4.5, 2.5))
```

The learned combination tracks $\sin(3x)$ closely, driving the mean squared
error below 0.01 (compared with 0.5 for a constant zero baseline).

Now watch what happens if a checkpoint saves only the trained linear head: a
freshly instantiated model draws a completely different $\mathbf{W}$ and
$\mathbf{b}$, feeding the linear layer features it has never seen. Below we
compare restoring just the linear head against restoring the full state,
buffers included:

<a id="custom-layers-precomputed-state-buffers-2" name="custom-layers-precomputed-state-buffers-2"></a>

```python
fresh = nn.Sequential(RandomFeatures(1, 500), nn.Linear(500, 1))
fresh[1].load_state_dict(net[1].state_dict())
print(f'linear layer only: mean squared error {mse(fresh, X, y):.2g}')
fresh.load_state_dict(net.state_dict())
print(f'full state:        mean squared error {mse(fresh, X, y):.2g}')
```

Loading only the linear weights causes the MSE to explode by more than two
orders of magnitude (no better than predicting zero), whereas restoring the full
state including the buffers recovers the trained fit exactly.

This exact same buffer mechanism stores non-trainable tables and running
statistics across later chapters, such as the running mean and variance of batch
normalization ([Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm)).

### Functions with Custom Gradients <a id="functions-with-custom-gradients" name="functions-with-custom-gradients"></a>

Up to now we have written forward passes and trusted automatic differentiation
to supply the backward pass. Autograd differentiates every operation faithfully,
which is occasionally the very thing that gets in our way. Return to the 4-bit
quantization example from the opening: rounding weights to integers in the
forward pass is piecewise constant, so its true derivative is zero almost
everywhere—leaving every weight behind a rounding step with zero gradient:

<a id="custom-layers-custom-gradients-1" name="custom-layers-custom-gradients-1"></a>

```python
w = torch.tensor([0.9, 1.4, 2.6], requires_grad=True)
w.round().sum().backward()
w.grad
```

Mathematically, a zero gradient is exact; practically, it halts learning dead in
its tracks. The *straight-through estimator* (STE)
(Bengio et al., 2013) sidesteps this by decoupling the two
directions: the forward pass still rounds to integers, while the backward pass
pretends rounding were the identity function and passes the upstream gradient
through unchanged (derivative 1). Although deliberately *not* the true
derivative, it works well in practice because the staircase $\textrm{round}(x)$
never deviates by more than $1/2$ from the identity ([Figure: The straight-through estimator](#fig_bg_ste)).
Since autograd cannot invent a surrogate derivative that differs from the
forward function, we supply the backward rule explicitly.

![The straight-through estimator. Forward: the staircase round(x) stays close to the identity (dashed). Backward: the true derivative of rounding is zero almost everywhere; the estimator uses the derivative of the identity, 1, instead.](img/bg-ste.svg)

<a id="fig_bg_ste" name="fig_bg_ste"></a>

In PyTorch the tool is a subclass of `torch.autograd.Function` with the two
directions as static methods:

<a id="custom-layers-custom-gradients-2" name="custom-layers-custom-gradients-2"></a>

```python
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X):
        return X.round()

    @staticmethod
    def backward(ctx, grad_output):
        # Treat the forward pass as the identity: pass the gradient on
        return grad_output
```

Always invoke `RoundSTE.apply(X)` (calling `forward` directly bypasses autograd registration); if `backward` needs forward tensors, save them via `ctx.save_for_backward`.
We verify our custom backward rule by multiplying the rounded weights by
$(1, 2, 3)$ and summing: the straight-through estimator should deliver
$(1, 2, 3)$ directly as the gradient with respect to $\mathbf{w}$:

<a id="custom-layers-custom-gradients-3" name="custom-layers-custom-gradients-3"></a>

```python
w.grad = None
y = (RoundSTE.apply(w) * torch.tensor([1.0, 2.0, 3.0])).sum()
y.backward()
w.grad
```

The gradient passes straight back to $\mathbf{w}$ as if rounding were the
identity, while the forward pass still operates on integer-rounded weights. Can
gradient descent actually learn through this surrogate? Below we fit an eight-weight
linear model whose weights are rounded to integers during the forward pass on
synthetic data generated by weights drawn uniformly from $[-7, 7]$ (the
symmetric part of the 4-bit signed range $[-8, 7]$). Starting from $\mathbf{w} = \mathbf{0}$, we compare plain
rounding against the straight-through estimator, alongside the initial loss and
the loss of the rounded true weights, a reference point (rounding each weight
separately is not the best integer fit):

<a id="custom-layers-custom-gradients-5" name="custom-layers-custom-gradients-5"></a>

```python
X = torch.randn(256, 8)
w_true = torch.empty(8).uniform_(-7, 7)
y = X @ w_true

def fit(rnd, X, y, num_steps=100, lr=0.05):
    w = torch.zeros(8, requires_grad=True)
    optimizer = torch.optim.SGD([w], lr=lr)
    for _ in range(num_steps):
        loss = ((X @ rnd(w) - y) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()

print(f'start {(y ** 2).mean():.3g}, '
      f'rounding {fit(torch.round, X, y):.3g}, '
      f'straight-through {fit(RoundSTE.apply, X, y):.3g}, '
      f'rounded target {((X @ w_true.round() - y) ** 2).mean():.3g}')
```

With plain rounding, every gradient is zero and the loss never budges from its
starting value. With the straight-through estimator, the loss plunges from tens
or hundreds down to 1 or 2, within a small factor of the loss of the rounded
ground-truth weights. A deliberately approximate surrogate gradient successfully
trains a quantized model.

The identity is just one possible surrogate. A full 4-bit quantizer also clamps
its inputs to $[-8, 7]$, so practical implementations often pass gradients only
inside the representable range and zero them out in the saturated exterior (see
the exercises). Choosing the right surrogate is a modeling decision tailored to
the operation it approximates.

When the surrogate *is* the identity, there is an elegant one-line trick that
avoids writing a custom autograd function altogether, and it is what you will most
often encounter in production code. Using a *stop-gradient* operator (which acts
as the identity in the forward pass and has zero derivative in the backward
pass), writing $X + \textrm{stop}(\textrm{round}(X) - X)$ evaluates to
$\textrm{round}(X)$ forward while differentiating solely through the leading
$X$ backward. We still need the full custom-backward mechanism for non-identity
surrogates like clipped quantizers, but for plain straight-through rounding,
both definitions match identically in values and gradients:

In PyTorch the stop-gradient operation is the method `detach()`, which
returns a tensor with the same values that autograd treats as a constant.

<a id="custom-layers-custom-gradients-4" name="custom-layers-custom-gradients-4"></a>

```python
def round_ste2(X):
    return X + (X.round() - X).detach()

def grad_of(f):
    w.grad = None
    (f(w) * torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    return w.grad

(torch.allclose(RoundSTE.apply(w), round_ste2(w)),
 torch.allclose(grad_of(RoundSTE.apply), grad_of(round_ste2)))
```

A backward rule written by hand can be wrong, and nothing in the forward pass
will show it. The standard test is a *gradient check*: perturb each input by a
small amount, measure how much the output changes, and compare this
finite-difference slope with the gradient that the rule returns. Below we check a
smooth built-in function and our straight-through rule:

<a id="custom-layers-functions-with-custom-gradients-1" name="custom-layers-functions-with-custom-gradients-1"></a>

```python
def check(f):
    x = torch.tensor([0.9, 1.4, 2.6], dtype=torch.float64, requires_grad=True)
    return torch.autograd.gradcheck(f, (x,), raise_exception=False)

check(torch.tanh), check(RoundSTE.apply)
```

The built-in function passes and the straight-through estimator fails. This
failure is by design. The forward pass is a staircase, whose slope is zero
wherever a finite difference can measure it, while our backward rule reports a
slope of one. A gradient check therefore tells us whether a rule is the
derivative of its forward pass, not whether the rule is useful. Run it on every
rule that is meant to be exact, such as the clamp in the exercises.

Keep in mind that a custom gradient overrides the derivative of an expression
built from existing tensor primitives; writing custom GPU kernels from scratch
is a separate systems discipline outside our scope, though
[Chapter 13](19_chapter_computational-performance.md#chap_performance) covers how to maximize speed using the primitives
frameworks already supply.

One vital question remains about layers like `RMSNorm`: is their floating-point
arithmetic actually safe? Squaring activations and summing them can easily
overflow in 16-bit formats. In [Section 5.5](#sec_numerics), we examine numerical
formats and mixed-precision training directly.

### Summary <a id="summary-4" name="summary-4"></a>

A custom layer is simply a subclass of the framework's base module implementing
a forward pass; registering its tensors handles optimization, containers,
checkpointing, and device placement automatically. Learned weights are
registered as parameters (as with the gain of `RMSNorm`), while fixed
non-trainable tensors (such as the random projections in `RandomFeatures`) are
registered as buffers so checkpoints preserve them without exposing them to the
optimizer. When an operation's true derivative is uninformative—such as
rounding—a custom backward rule like the straight-through estimator (or its
stop-gradient shortcut) lets training proceed. Whenever a built-in library layer
matches your specification, prefer it for maintenance and fused-kernel speed.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. [code] **Scale invariance of RMSNorm.** ● Set $\epsilon = 0$.
    1. Show that $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$
       for every $c \gt  0$.
    1. Differentiate both sides with respect to $c$ at $c = 1$ and conclude
       that the Jacobian $\mathbf{J}$ of RMSNorm at $\mathbf{x}$ satisfies
       $\mathbf{J}\mathbf{x} = \mathbf{0}$.
    1. Conclude that the gradient of any loss with respect to the input
       $\mathbf{x}$ of RMSNorm is orthogonal to $\mathbf{x}$, and check
       this with automatic differentiation for a random $\mathbf{x}$ and a
       random linear loss. What does a small gradient step do to the
       length of $\mathbf{x}$?

2. [code] **RMSNorm bias.** Add an optional learned bias $\mathbf{b}$ to
   `RMSNorm` (a shift applied after the gain, restoring part of what layer
   normalization had), and verify that the state dict of a model containing
   it grows by the expected entry. Then place the layer directly before a
   linear layer with weight $\mathbf{W}$ and bias $\mathbf{c}$, and show
   that $\mathbf{b}$ can be folded into $\mathbf{c}$ without changing the
   outputs. What is the folded bias?

3. [code] **Random features approximate a kernel.** Let $\mathbf{w}$ have
   independent standard normal entries and $b$ be uniform on $[0, 2\pi]$.
    1. Using
       $\cos\alpha\cos\beta = \frac{1}{2}(\cos(\alpha - \beta) + \cos(\alpha + \beta))$
       and $\mathbb{E}[\cos(\mathbf{w}^\top\mathbf{u})] = \exp(-\\|\mathbf{u}\\|^2/2)$,
       show that the features $\mathbf{z}(\mathbf{x})$ of `RandomFeatures`
       satisfy
       $\mathbb{E}[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')] = \exp(-\\|\mathbf{x} - \mathbf{x}'\\|^2/2)$
       for every number $D$ of features.
    1. Check this numerically for two inputs at distance 1, with $D = 10$,
       100, 1,000, and 10,000, averaging the error over several layers for
       each $D$. How does the error shrink as $D$ grows?
    1. Repeat the fit of $\sin(3x)$ from this section with $D = 5$ and
       $D = 50$ features, and with a linear model on $x$ alone in place of
       the random features. What error does each reach, and why?

    *Adapted from (Rahimi & Recht, 2007).*

4. [code] **A clamp with a custom gradient.** Implement an
   `autograd.Function` whose forward is `X.clamp(lo, hi)` and whose backward
   passes the gradient only where the input lay strictly inside the clamp
   range. Compare its gradients with those of the native `torch.clamp` for
   inputs inside, outside, and exactly on the boundary. Which convention
   does the native operation use at the boundary?

    *Adapted from the PyTorch tutorial
    [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    and the JAX notebook
    [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

[Discussions](https://d2l.discourse.group/t/36755)

## Numerical Formats <a id="sec_numerics" name="sec_numerics"></a>

Every tensor in our models so far has used 32-bit floating point (fp32), without
questioning whether neural networks actually need that many bits. Cutting the
bit width in half pays off immediately in both memory and throughput: the
8-billion-parameter model running through this chapter takes 32 GB for its
weights in 32-bit precision but only 16 GB in 16-bit, and modern GPUs execute
16-bit matrix multiplications at least twice as fast as 32-bit ones. Can we
train in 16 bits and still recover the same model?

Not naively. Sixteen-bit formats are noticeably coarser, opening the door to two
silent failure modes that raise no runtime error. In fp16, $300^2$ already
overflows to `inf`, flooding training with `inf` and NaN values. In bf16, adding
$0.001$ to a weight of $1$ rounds right back to $1$, silently stalling learning
even while gradients look healthy.

This section shows how to train reliably in 16 bits while avoiding both traps.
Every tensor carries a *dtype* (its numerical format), and every format trades off
*dynamic range* (how large or small representable numbers can be) against
*precision* (how finely adjacent numbers are spaced). *Mixed-precision training*
keeps an fp32 master copy of the weights so tiny gradient updates accumulate
faithfully, while executing expensive matrix multiplications and storing
activations in 16 bits, paired with *loss scaling* when using fp16 so small
gradients do not underflow to zero. Whereas [Section 5.2](#sec_parameters) counted
bytes per parameter, here we control bytes per number. The second subsection
(dtype promotion and model casting) is practical reference material you can skim
quickly. All examples run on CPU or GPU; actual 16-bit speedups require GPU
matrix units, which we measure in [Section 5.7](#sec_use_gpu).

<a id="numerics-numerics-dtypes-and-mixed-precision" name="numerics-numerics-dtypes-and-mixed-precision"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="numerics-numerical-formats-1" name="numerics-numerical-formats-1"></a>

```python
import random
```

### Floating-Point Formats <a id="floating-point-formats" name="floating-point-formats"></a>

#### Range and Precision <a id="range-and-precision" name="range-and-precision"></a>

Simply squaring 300 in both 16-bit formats reveals the two distinct ways low
precision can bite (300 is hardly exotic inside a neural network, where an
unnormalized logit or intermediate variance sum can easily reach that size):

<a id="numerics-the-dtype-zoo-1" name="numerics-the-dtype-zoo-1"></a>

```python
x = torch.tensor(300.0)
x.to(torch.float16)**2, x.to(torch.bfloat16)**2
```

In fp16 (*half precision*), $300^2$ overflows straight to `inf` because its
largest finite value is just 65504. In bf16 (*brain floating point*), the result
stays finite (90112 instead of 90000), yet already incurs rounding error in the
third significant digit. Both formats fit in 16 bits; they simply partition
those bits differently. Any normal floating-point number stores a sign bit $s$,
an exponent $e$, and a $t$-bit mantissa encoding a fraction $f \in [0, 1)$,
representing

$$x = (-1)^s \cdot 2^{e} \cdot (1 + f).$$

Exponent bits govern dynamic range (the largest and smallest magnitudes $|x|$ the
format can represent), while mantissa bits govern relative precision: adjacent
numbers between $1$ and $2$ sit $2^{-t}$ apart, and between $2^e$ and $2^{e+1}$
they sit $2^{e-t}$ apart, maintaining uniform relative spacing across scales.
The three formats we work with allocate their bits as follows:

| format | sign | exponent | mantissa |
|:-------|-----:|---------:|---------:|
| fp32   | 1    | 8        | 23       |
| bf16   | 1    | 8        | 7        |
| fp16   | 1    | 5        | 10       |

Notice the trade-off immediately. bf16 preserves all 8 exponent bits of fp32
while trimming the mantissa down to 7 bits, delivering fp32's full dynamic range
at coarser resolution. fp16 does the opposite, retaining 10 mantissa bits but
only 5 exponent bits: finer local steps, far narrower range. We can check both
outputs above by hand: with 5 exponent bits, $e$ spans $[-14, 15]$, capping fp16
at $2^{15}(2 - 2^{-10}) = 65504$. With 7 mantissa bits, bf16 values between
$2^{16}$ and $2^{17}$ are spaced by $2^9 = 512$, so 90000 falls between
$175 \cdot 512 = 89600$ and $176 \cdot 512 = 90112$ and rounds to the closer
value, 90112.

[Figure: Bit layouts of the formats in the table, aligned at the sign bit, so…](#fig_bg_float-formats) visualizes these bit budgets side by side (see
[Section 35.8](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#sec_mdl-numerical-stability-conditioning) for a deeper treatment of
IEEE floating-point arithmetic).

![Bit layouts of the formats in the table, aligned at the sign bit, so that a longer bar means more bits: bf16 keeps the 8-bit exponent of fp32, and fp16 and bf16 split the same 16 bits in opposite ways.](img/bg-float-formats.svg)

<a id="fig_bg_float-formats" name="fig_bg_float-formats"></a>

We can query each format's exact numerical limits via `finfo`, focusing on three
fields: `max` (largest finite value), `tiny` (smallest positive *normal* value),
and `eps` (the gap $2^{-t}$ just above 1). Below `tiny`, where the exponent
hits its floor, the format degrades gracefully through evenly spaced *subnormal*
numbers down to zero: in fp16 these are multiples of $2^{-24}$, so a value near
$3 \times 10^{-5}$ still preserves 9 significant bits, whereas one near
$10^{-7}$ retains only a single bit.

<a id="numerics-the-dtype-zoo-2" name="numerics-the-dtype-zoo-2"></a>

```python
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    fi = torch.finfo(dtype)
    print(f'{str(dtype):15} max {fi.max:10.3e}  tiny {fi.tiny:9.3e}'
          f'  eps {fi.eps:8.3e}')
```

Because bf16 shares fp32's 8-bit exponent, it matches fp32's `tiny` and nearly
matches its `max`, while its `eps` of $0.0078$ gives two to three decimal digits
of precision. fp16 resolves three to four decimal digits, but overflows above
65504, slips into subnormals below $6.1 \times 10^{-5}$, and cannot represent
any positive value below $2^{-24} \approx 6.0 \times 10^{-8}$. Which shortage
hurts deep learning more? Activations and gradients routinely span many orders
of magnitude; running out of range catastrophically turns numbers into `inf` or
zero, whereas slightly coarser precision merely introduces mild rounding noise.
That is why bf16 has become the default 16-bit training format on modern
hardware, leaving fp16 primarily for older GPUs and inference.

#### Rounding of Small Updates <a id="rounding-of-small-updates" name="rounding-of-small-updates"></a>

Where bf16's coarse spacing *does* hurt is during parameter updates. A single
gradient descent step shifts a weight by $\eta g$, often $10^{-3}$ or less of
the weight's magnitude. Under round-to-nearest, any step smaller than half the
local spacing vanishes completely. Below we add $10^{-3}$ and $10^{-4}$ to a weight
of $1$ in each format:

<a id="numerics-rounding-of-small-updates" name="numerics-rounding-of-small-updates"></a>

```python
w = torch.tensor(1.0)
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    print(f'{str(dtype):14}: {float(w.to(dtype) + 1e-3):.7f}, '
          f'{float(w.to(dtype) + 1e-4):.7f}')
```

In fp32, both increments register cleanly. In bf16, whose spacing near 1 is
$2^{-7} \approx 0.0078$, both round right back to 1, leaving the weight
completely frozen. In fp16 (spacing $2^{-10} \approx 0.00098$), the $10^{-3}$
step survives (rounded to one grid step) while $10^{-4}$ disappears.
[Figure: The bf16 grid (top) and the fp16 grid (bottom) near a weight of 1…](#fig_bg_update-swamping) draws both grids to one scale: an update
registers only if it carries the weight more than half a grid spacing away.
Storing weights directly in 16 bits can therefore stall optimization even when
every gradient is accurate, which is why training keeps master weights in fp32.

![The bf16 grid (top) and the fp16 grid (bottom) near a weight of 1, drawn to one scale. A shaded interval holds the values that round back to 1; it reaches half a grid spacing to each side, and the spacing below 1 is half the spacing above it. In bf16 the update $1 + 10^{-3}$ lies inside the interval and is lost. In fp16 it lies outside and rounds to the next grid point, $1 + 2^{-10}$.](img/bg-update-swamping.svg)

<a id="fig_bg_update-swamping" name="fig_bg_update-swamping"></a>

### Dtype Promotion and Model Casting <a id="dtype-promotion-and-model-casting" name="dtype-promotion-and-model-casting"></a>

#### Promotion <a id="promotion" name="promotion"></a>

What dtype results when an expression combines mismatched operands? We test
adding an fp16 tensor to an fp32 tensor, a Python float, and an integer tensor:

<a id="numerics-dtype-rules-promotion-parameters-and-casts-1" name="numerics-dtype-rules-promotion-parameters-and-casts-1"></a>

```python
x16 = torch.ones(3, dtype=torch.float16)
x32 = torch.ones(3, dtype=torch.float32)
(x16 + x32).dtype, (x16 + 1.0).dtype, (x16 + torch.arange(3)).dtype
```

Combining two float tensors promotes to the wider format (and fp16 + bf16 promotes to fp32), so a single stray fp32 tensor silently promotes an entire downstream 16-bit computation to fp32. Python float literals and integer tensors do not promote float tensors.
#### Casting a Model <a id="casting-a-model" name="casting-a-model"></a>

Since parameters are just tensors, we can cast an entire model to 16 bits.
Throughout this section we use our Fashion-MNIST MLP from
[Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation): 784 inputs, a 256-unit ReLU hidden layer, and
10 outputs, with $\mathcal{N}(0, 0.01^2)$ weights and zero biases (203,530
parameters occupying 814,120 bytes in fp32).

<a id="numerics-dtype-rules-promotion-parameters-and-casts-2" name="numerics-dtype-rules-promotion-parameters-and-casts-2"></a>

```python
def mlp():
    net = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
                        nn.Linear(256, 10))
    for layer in net[1], net[3]:
        nn.init.normal_(layer.weight, std=0.01)
        nn.init.zeros_(layer.bias)
    return net

def param_bytes(net):
    return sum(p.numel() * p.element_size() for p in net.parameters())

net = mlp()
param_bytes(net)
```

`net.to(dtype)` (or `net.bfloat16()`) casts all parameters and buffers; layers reject inputs whose dtype does not match their weights.
<a id="numerics-dtype-rules-promotion-parameters-and-casts-3" name="numerics-dtype-rules-promotion-parameters-and-casts-3"></a>

```python
net = net.bfloat16()
X = torch.randn(8, 1, 28, 28)
try:
    net(X)
except RuntimeError as e:
    print(e)
print(net(X.bfloat16()).dtype, param_bytes(net))
```

Casting halves parameter memory immediately, though frameworks differ in whether
a 16-bit model casts an fp32 input automatically or rejects the dtype mismatch.

For *inference*, casting a trained model to 16 bits immediately halves its
weight footprint (subject to verifying that task accuracy holds up). For
*training*, however, pure 16-bit weights run straight into the small-update
rounding trap we just saw, as we confirm empirically below.

### Mixed-Precision Training <a id="mixed-precision-training" name="mixed-precision-training"></a>

#### Master Weights and 16-Bit Compute <a id="master-weights-and-16-bit-compute" name="master-weights-and-16-bit-compute"></a>

We appear to face a dilemma: reliable weight updates demand 32-bit storage, yet
hardware speedups live in 16-bit arithmetic. *Mixed-precision training*
(Micikevicius et al., 2018) resolves this tension by decoupling
parameter storage from computation. We keep fp32 *master weights* so every small
update accumulates cleanly, cast them to 16 bits for the compute-heavy matrix
multiplications and activations of the forward and backward passes, and keep
sensitive reductions such as the loss in fp32. [Figure: One step of mixed-precision training: the fp32 master weights are…](#fig_bg_amp-loop)
summarizes a single training step.

![One step of mixed-precision training: the fp32 master weights are cast to bf16 for the forward pass, which produces bf16 activations; the loss is computed in fp32; the backward pass produces gradients, and the optimizer applies them to the fp32 master weights. With fp16, the loss is also scaled up before the backward pass and the gradients are scaled back down before the update.](img/bg-amp-loop.svg)

<a id="fig_bg_amp-loop" name="fig_bg_amp-loop"></a>

`torch.autocast` leaves parameters in fp32 and automatically casts eligible ops (matrix multiplies, convolutions) to 16 bits while keeping reductions and losses in fp32.
<a id="numerics-mixed-precision-training-1" name="numerics-mixed-precision-training-1"></a>

```python
net = mlp()
with torch.autocast('cpu', dtype=torch.bfloat16):
    Y = net(X)
Y.dtype, net[1].weight.dtype
```

#### Training in fp32 and in 16 Bits <a id="training-in-fp32-and-in-16-bits" name="training-in-fp32-and-in-16-bits"></a>

How much does 16-bit arithmetic affect optimization, and what goes wrong when we
drop the fp32 master copy? Below we train our MLP three times with plain SGD on
Fashion-MNIST minibatches of 256 images: full fp32, pure bf16 weights (with no
fp32 master copy), and mixed precision. All three runs start from identical
random weights and consume the exact same minibatches in the same order.

Notice the learning rate: we set $\eta = 0.01$ (one-tenth the rate used in
[Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation)) and run for 1000 steps (about four epochs). Our
rounding analysis explains why $\eta$ matters so dramatically: an update
$\eta g$ disappears whenever it falls below half the local bf16 grid spacing, so
a smaller learning rate loses more updates. A small rate is no artificial
setting. Every real training run reaches one once its learning rate has decayed.
Just before training, we will measure how much is lost at each of the two rates.

<a id="numerics-mixed-precision-training-2" name="numerics-mixed-precision-training-2"></a>

```python
data = d2l.FashionMNIST(batch_size=256)
batches = list(torch.utils.data.DataLoader(data.train, batch_size=256,
                                           drop_last=True))  # One epoch
val_batch = next(iter(torch.utils.data.DataLoader(data.val, batch_size=1024)))
```

With the training minibatches and a 1,024-image validation slice preloaded in memory, `train` runs $1{,}000$ SGD steps at $\eta = 0.01$ and returns the per-step losses alongside final validation accuracy:

<a id="numerics-mixed-precision-training-3" name="numerics-mixed-precision-training-3"></a>

```python
def train(net, mixed=False, num_steps=1000):
    dtype = next(net.parameters()).dtype  # The inputs follow the weights
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    losses = []
    for step in range(num_steps):
        X, y = batches[step % len(batches)]
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=mixed):
            loss = F.cross_entropy(net(X.to(dtype)).float(), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    Xv, yv = val_batch
    with torch.no_grad():
        accuracy = (net(Xv.to(dtype)).argmax(1) == yv).float().mean().item()
    return torch.stack(losses).tolist(), accuracy
```

One implementation detail in `train` is a good systems habit independent of
precision: we keep per-step loss tensors on-device during the loop and convert
them to Python floats once at the end, avoiding a CPU–GPU synchronization stall
on every single step ([Section 5.7](#sec_use_gpu)).

Before training, we check the rounding argument on the first minibatch. Of
the nonzero first-layer updates $\eta g$ at initialization, what fraction would
bf16 storage round away at $\eta = 0.01$ and at $\eta = 0.1$, and what share of
the total update magnitude do the lost updates carry?

<a id="numerics-training-in-fp32-and-in-16-bits-1" name="numerics-training-in-fp32-and-in-16-bits-1"></a>

```python
net = mlp()
X, y = batches[0]
F.cross_entropy(net(X), y).backward()
w, g = net[1].weight.detach(), net[1].weight.grad
w16, moved = w.bfloat16(), g != 0  # Count only the nonzero updates
for lr in (0.01, 0.1):
    lost = ((w16.float() - lr * g).bfloat16() == w16) & moved
    share = lost.sum() / moved.sum()
    mass = g[lost].abs().sum() / g.abs().sum()
    print(f'lr {lr}: {share:.0%} of updates rounded away, '
          f'{mass:.0%} of the update mass')
```

At $\eta = 0.01$ about nine in ten updates are rounded away, and they carry
about four-fifths of the total update magnitude (the "mass" in the printout):
most of the gradient step never reaches the weights. At $\eta = 0.1$ about half
of the updates are still lost, but they are the small ones and carry only about
15% of the magnitude. Most of the step then lands, and the failure stays
hidden until the learning rate decays. Now we train all three variants at
$\eta = 0.01$.

<a id="numerics-mixed-precision-training-4" name="numerics-mixed-precision-training-4"></a>

```python
def seeded_mlp(seed):
    torch.manual_seed(seed)  # The same seed gives the same initial weights
    return mlp()

seed = random.randrange(2**31)  # One random draw, shared by all runs
loss32, acc32 = train(seeded_mlp(seed))
loss_bf16, acc_bf16 = train(seeded_mlp(seed).bfloat16())
loss_mixed, acc_mixed = train(seeded_mlp(seed), mixed=True)
print(f'validation accuracy: fp32 {acc32:.3f}, bf16 weights {acc_bf16:.3f}, '
      f'mixed {acc_mixed:.3f}')
d2l.plot(list(range(1, 1001)), [loss32, loss_bf16, loss_mixed], 'step',
         'loss', legend=['fp32', 'bf16 weights', 'mixed precision'])
```

The fp32 and mixed-precision loss curves sit virtually on top of each other,
with validation accuracies matching within about one percentage point. Pure bf16
weights, by contrast, lag behind within the first hundred steps: after 1000
steps, its loss has only reached about 1.15 versus 0.85, and validation accuracy trails at
about 64% versus 68%. Just as our scalar experiment predicted, storing weights
directly in bf16 rounds away most first-layer updates, whereas mixed precision
applies them cleanly to fp32 master weights. None of the three runs is trained
to convergence; what matters is the apples-to-apples comparison on identical data
and step counts.

Notice two important caveats about what mixed precision does and does not buy
us. First, we do not see a wall-clock speedup on a tiny CPU MLP; 16-bit speedups
come from dedicated GPU tensor cores working on large matrix multiplications,
which we benchmark in [The Execution Queue](#subsec_async_dispatch). Second, mixed precision
does *not* shrink the static per-parameter memory floor from
[Section 5.2](#sec_parameters), because master weights and optimizer moments remain in
fp32. That 16 GB footprint from the opening applies to an 8B model cast for
*inference*; during *training*, mixed precision saves activation memory (halving
stored 16-bit activations) and matrix-multiplication time.

#### Loss Scaling for fp16 <a id="subsec_loss_scaling" name="subsec_loss_scaling"></a>

With bf16, master weights complete the recipe. With fp16, however, its narrow
exponent range creates a second hazard at the bottom end: small gradients
*underflow*. Magnitudes below $2^{-14} \approx 6.1 \times 10^{-5}$ drop into
subnormals and shed significant bits, and anything below half the smallest
subnormal ($\approx 3 \times 10^{-8}$) rounds straight to zero. A gradient of
$10^{-8}$ vanishes in fp16, yet multiplying it by $2^{16}$ lifts it safely into
normal range:

<a id="numerics-loss-scaling-for-fp16-1" name="numerics-loss-scaling-for-fp16-1"></a>

```python
g = torch.tensor(1e-8)
g.half(), (g * 2**16).half()
```

How common are tiny gradients in practice? Below we compute first-layer fp32
gradients for our MLP on the first minibatch and measure what fraction of
nonzero entries fall into fp16's subnormal or zero regimes, both unscaled and
scaled by $2^{16}$:

<a id="numerics-loss-scaling-for-fp16-3" name="numerics-loss-scaling-for-fp16-3"></a>

```python
net = mlp()
X, y = batches[0]
F.cross_entropy(net(X), y).backward()
g = net[1].weight.grad.flatten()
g = g[g != 0]
for scale in (1, 2**16):
    print(f'scale {scale:5}: '
          f'{((g * scale).abs() < 2**-14).float().mean():.1%} subnormal, '
          f'{((g * scale).half() == 0).float().mean():.2%} zero')
```

Roughly a third of the nonzero first-layer gradients land in fp16's subnormal
range, and about two in a thousand underflow all the way to zero. On this small
MLP the impact is mild because only the tiniest entries vanish; in fact, it is
hard to construct a toy model where fp16 fails outright and loss scaling saves
it. Severe underflow hits large, deep models where losses average over many
tokens or pixels and gradients attenuate across dozens of layers:
Micikevicius et al. (2018) found that while several ImageNet
classifiers trained fine in unscaled fp16, an object detector diverged and a
large recurrent language model matched fp32 accuracy only once loss scaling was
enabled.

Multiplying the gradients by $2^{16}$ eliminates every subnormal entry while
staying comfortably below fp16's overflow ceiling of 65504. That is the essence
of *loss scaling*: before the backward pass, multiply the scalar loss by a
large constant $S$. By linearity of differentiation, every intermediate gradient
shifts up by $S$ during backpropagation. Before stepping the optimizer, divide
the gradients back down by $S$ in fp32, where tiny values are represented
faithfully, leaving the mathematical parameter update completely unchanged while
keeping intermediate fp16 gradients out of the underflow zone.

Choosing $S$ statically is brittle: too small and gradients underflow, too large
and big gradients overflow to `inf`. *Dynamic loss scaling* automates the choice:
start with a large $S$, inspect the gradients on every step, and whenever an
`inf` or NaN appears, skip the optimizer update and halve $S$; after a streak of
clean steps, double $S$ to stay close to the top of fp16's range.
[Figure: One step of dynamic loss scaling](#fig_bg_loss-scaling) shows one step of this loop.

![One step of dynamic loss scaling. The loss is multiplied by $S$, the backward pass runs in fp16, and the gradients are divided by $S$ in fp32. If all of them are finite, the optimizer takes its step, and $S$ doubles after a streak of such steps. If any is `inf` or NaN, the step is skipped and $S$ is halved.](img/bg-loss-scaling.svg)

<a id="fig_bg_loss-scaling" name="fig_bg_loss-scaling"></a>

`torch.amp.GradScaler` automates dynamic loss scaling with fp16 `autocast`:
<a id="numerics-loss-scaling-for-fp16-2" name="numerics-loss-scaling-for-fp16-2"></a>

```python
net = mlp()
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
scaler = torch.amp.GradScaler('cpu')
for X, y in batches[:20]:
    with torch.autocast('cpu', dtype=torch.float16):
        loss = F.cross_entropy(net(X), y)
    optimizer.zero_grad()
    scaler.scale(loss).backward()  # Gradients of S * loss
    scaler.step(optimizer)         # Divide by S, skip the step on inf/NaN
    scaler.update()                # Adjust S
print(f'loss {loss.item():.3f}, loss scale {scaler.get_scale():.0f}')
```

Consequently, on modern hardware with native bf16 support (recent GPUs, TPUs,
and server CPUs), bf16 mixed precision without loss scaling is the standard
recipe; fp16 with dynamic loss scaling remains essential on older GPUs.

One final hardware feature accelerates fp32 models without changing any tensor
dtypes at all. Starting with NVIDIA's Ampere architecture, fp32 matrix
multiplications can run on tensor cores in *tf32* mode: inputs are truncated to
fp16's 10-bit mantissa while keeping fp32's 8-bit exponent, and inner products
accumulate in full fp32, delivering substantial speedups while matching strict
fp32 to three or four significant digits.

PyTorch defaults to strict fp32 matmuls; `torch.set_float32_matmul_precision('high')` ([Section 5.7](#sec_use_gpu)) enables tf32.
### Numerical Failure Modes <a id="numerical-failure-modes" name="numerical-failure-modes"></a>

Three concrete hazards explain the vast majority of numerical bugs in 16-bit
code: an upstream overflow that surfaces downstream as NaN, an unshifted
exponential that blows up before the final logarithm can shrink it, and a long
reduction that stops growing once individual terms fall below the accumulator's
rounding threshold.

#### From Overflow to NaN <a id="from-overflow-to-nan" name="from-overflow-to-nan"></a>

A NaN loss is rarely the root cause: it is usually the aftermath of an earlier
overflow to `inf`, because indeterminate arithmetic like `inf - inf` or
`inf / inf` produces NaN:

<a id="numerics-when-numerics-bite-1" name="numerics-when-numerics-bite-1"></a>

```python
s = torch.tensor(60000., dtype=torch.float16) * 2  # Overflows
s, s - s
```

That initial overflow may occur layers upstream before NaN ever reaches the
loss, and once a single parameter update carries a NaN, every subsequent step is
poisoned. Whenever a loss turns NaN, check value ranges first (is any operation
running in fp16 near its 65504 ceiling?) before blaming the learning rate or
architecture.

#### Log-Sum-Exp <a id="log-sum-exp" name="log-sum-exp"></a>

Softmax cross-entropy requires computing $\log \sum_i \exp(x_i)$. Evaluating
that expression literally overflows in fp16 even when the final answer is small:

<a id="numerics-when-numerics-bite-2" name="numerics-when-numerics-bite-2"></a>

```python
x = torch.tensor([12.0, 11.0, 10.0], dtype=torch.float16)
x.exp().sum().log(), torch.logsumexp(x, dim=0)
```

Although the true answer is a modest 12.4, the intermediate term
$e^{12} \approx 163{,}000$ easily blows past fp16's 65504 limit. The fix is the
exact shift we introduced in [A Stable Cross-Entropy Loss](08_chapter_linear-classification-01-softmax-regression.md#subsec_softmax-implementation-revisited):
subtract the maximum entry $m = \max_i x_i$ before exponentiating and add $m$
back afterward,

$$\log \sum_i \exp(x_i) = m + \log \sum_i \exp(x_i - m).$$

Every exponent on the right is nonpositive, making overflow impossible, and the
largest term is exactly $e^0 = 1$, preventing underflow to $\log 0$. In
practice you rarely need to code this shift yourself: built-in log-softmax and
cross-entropy routines apply it automatically.

#### Accumulation in fp32 <a id="accumulation-in-fp32" name="accumulation-in-fp32"></a>

Long sums accumulated in 16 bits stall silently: once the running total grows
large enough, each small summand falls below half the local grid spacing and
rounds to zero. Below we add $2^{-10}$ (represented *exactly* in fp16) 4096 times
into an fp16 accumulator versus an fp32 accumulator:

<a id="numerics-when-numerics-bite-3" name="numerics-when-numerics-bite-3"></a>

```python
total16, total32 = np.float16(0), np.float32(0)
term = np.float16(2**-10)
for _ in range(4096):
    total16 += term  # fp16 accumulator
    total32 += term  # fp32 accumulator, same fp16 terms
total16, total32
```

The exact total is 4, which the fp32 accumulator hits on the nose. The fp16
accumulator freezes at 2 after 2048 steps: between 2 and 4, adjacent fp16
values lie $2^{-9}$ apart, so $2 + 2^{-10}$ lands right on the midpoint and
round-to-nearest-even snaps it back to 2 forever. Batch averages, epoch loss
totals, and variance calculations in normalization layers all share this hazard,
which is why mixed-precision policies keep reductions and normalizations in
fp32, and why any custom reduction over 16-bit tensors should accumulate in fp32.

All three failure modes trace back to the same root: an intermediate quantity
outstripping the range or precision of a 16-bit format even when the final
answer fits comfortably. Remember also that mixed precision and tf32 alter the
lowest bits of arithmetic by design, so they will never match pure fp32 bit for
bit. When runs *can* be made bit-for-bit repeatable, and how to achieve it, is
the focus of [Section 5.8](#sec_repro).

### Summary <a id="summary-5" name="summary-5"></a>

Floating-point formats trade dynamic range (exponent bits) against precision
(mantissa bits): fp16 gives finer local steps but a narrow range (overflowing
past 65504 and underflowing tiny gradients), whereas bf16 keeps fp32's full
8-bit exponent at just two to three decimal digits of precision. Storing weights
directly in 16 bits rounds away small gradient updates and stalls training, so
mixed-precision training keeps fp32 master weights while running matrix
multiplications and storing activations in 16 bits, matching fp32 accuracy on our
Fashion-MNIST MLP where pure bf16 weights fall behind. With fp16, dynamic loss
scaling lifts gradients out of the subnormal/underflow zone during
backpropagation; bf16 avoids this step altogether. Finally, guard low-precision
code against overflow-induced NaNs by using shifted log-sum-exp operations and
fp32 accumulators for long reductions and normalizations.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **Mixed-precision memory.** Training with Adam in fp32 stores 16 bytes per
   parameter ([Section 5.2](#sec_parameters)). Suppose that `train` used Adam
   instead of SGD.
    1. In which dtype does the mixed-precision recipe of your framework store
       the weights, the gradients, and Adam's running averages between
       steps? Does mixed precision reduce the bytes per parameter?
    1. Count as stored activations the input of each linear layer and the
       logits. For the MLP of `train`, convert the per-example count to
       bytes in fp32 and in the 16-bit format `train` uses. At which batch
       size does the activation saving equal the persistent training state
       of this MLP?

2. **Loss scaling on overflow.** Under dynamic loss
   scaling ([Loss Scaling for fp16](#subsec_loss_scaling)), a step whose unscaled gradients contain
   an `inf` or NaN is skipped and the scale is halved. After $N$
   consecutive clean steps, the scale is doubled.
    1. A skipped step must leave Adam's running averages untouched. Explain
       what would go wrong if the step instead updated them with the
       non-finite gradient, and what would go wrong if it updated them with
       the non-finite entries replaced by zeros.
    1. Explain why the scale must grow again after a run of clean steps
       instead of only shrinking.
    1. Suppose that every step overflows when the scale is above a fixed
       threshold and that no step overflows below it. Once the scale has
       settled, what fraction of steps is skipped as a function of $N$?
       Without the assumption of a fixed threshold, what does a larger $N$
       cost?

3. [code] **Normalization in fp16.** Mixed-precision recipes run
   normalization layers in fp32. To see why, consider RMSNorm with its
   gain set to one ([Section 5.4](#sec_custom_layer) implements it as a
   module). It rescales an input row $\mathbf{x}$ of width $d$ by its root
   mean square,

   $$\frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}},$$

   where the small constant $\epsilon$ guards against division by zero.
   Compute it entirely in fp16 for a batch of 64 rows of width $d = 1024$
   whose entries have a standard deviation of about 100.
    1. Which intermediate quantity is the first to become `inf`, and what
       does the layer return for the affected rows?
    1. Take the squares as exact. At what input standard deviation does
       their mean exceed the fp16 maximum, and at what standard deviation
       does their sum over the $d$ entries exceed it?

4. [code] **The e4m3fn format.** ● Print `torch.finfo(torch.float8_e4m3fn)`
   and compare its `max`, `tiny` and `eps` with those of fp16 and bf16.
   Explain the name `e4m3fn`. A format with a 4-bit exponent and a 3-bit
   mantissa that followed the IEEE convention would reserve the all-ones
   exponent for `inf` and NaN. Compute that format's largest finite value,
   and explain how `e4m3fn` reaches a `max` of 448 instead.

[Discussions](https://d2l.discourse.group/t/36756)

## Saving, Loading, and Pretrained Weights <a id="sec_read_write" name="sec_read_write"></a>

A trained neural network is surprisingly fragile: it exists only in the memory
of the process that trained it. The moment that process terminates (whether
because your script finished, hit an error, tripped over a server's power cord,
or ran on a preemptible cloud instance), every learned weight vanishes unless
saved to disk. For the toy models of earlier chapters, losing progress costs
minutes. At modern scale, it can erase weeks of compute, and hardware failures
are not rare exceptions: they are routine. Over a 54-day window of pre-training
Llama 3 405B on up to 16,384 GPUs, Meta recorded 419 unexpected interruptions,
roughly one every three hours (Grattafiori et al., 2024). Without
reliable checkpointing and resumption, a run of that scale could never complete.

Saving weights serves a second, equally ubiquitous purpose: sharing trained
models so others can run inference or fine-tune them without training from
scratch ([Fine-Tuning](28_chapter_computer-vision.md#sec_fine_tuning)). Both workflows raise the same practical
questions: what exactly belongs on disk, which file formats are safe to load,
and how should we verify that weights match our architecture?

The answer to *what* to save follows directly from [Section 5.2](#sec_parameters). A
model consists of code plus state: the code defines the architecture and forward
pass, while the *state* is the collection of named tensors (parameters and
buffers alike) produced by training. We serialize only the state, mapping names
to tensors, and reconstruct the model by instantiating the architecture in code
and loading those tensors back in. Resuming an interrupted training run demands
still more: besides model weights, we must save optimizer state (such as Adam's
running moments), random-number generator states, the step counter, and the
architecture configuration, making a training checkpoint several times larger
than an inference weight file.

In this hands-on section, we first inspect and serialize model state, then
contrast unsafe pickle files with the safe `safetensors` format, build an atomic
training checkpoint capable of bit-for-bit resumption, and finish by loading
pretrained ResNet-50 weights into a modified architecture while verifying
missing and unexpected keys.

<a id="saving-loading-saving-loading-and-pretrained-weights" name="saving-loading-saving-loading-and-pretrained-weights"></a>

```python
import json
import os
import struct
from collections import Counter
from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50, ResNet50_Weights
from safetensors.torch import load_file, save_file
```

### Model State <a id="model-state" name="model-state"></a>

Because a model contains dozens or hundreds of tensors, saving it requires
storing a mapping from names to tensors. Each framework generates this mapping
automatically by traversing the module tree ([Section 5.1](#sec_model_construction)),
keying every tensor by its path from the root. Below we inspect the state of a
simple single-hidden-layer MLP with 256 hidden units.

`collect_params()` and `state_dict()` map dotted paths (`hidden.weight`, `output.bias`) to parameters and buffers:
<a id="saving-loading-state-not-code-2" name="saving-loading-state-not-code-2"></a>

```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.output = nn.Linear(256, 10)

    def forward(self, x):
        return self.output(F.relu(self.hidden(x)))

net = MLP()
X = torch.randn(2, 20)
Y = net(X)
{name: tuple(t.shape) for name, t in net.state_dict().items()}
```

Notice that this state dictionary records names, shapes, and numerical values, and
nothing else. It contains no trace of the `MLP` class, its forward logic, or its
activation function. Restoring the model therefore requires Python code that
recreates the exact matching names and shapes: even renaming an attribute from
`output` to `head` breaks the mapping despite computing the identical function.
We show how to catch and diagnose such mismatches later in this section.

### Pickle and safetensors <a id="pickle-and-safetensors" name="pickle-and-safetensors"></a>

When checkpoint files never leave your own disk, almost any serialization format
suffices. The moment you download pretrained weights from a public hub or accept
a checkpoint from someone else, however, a security question arises:
can loading that file execute arbitrary code on your machine? Unfortunately,
with Python's default serialization format, the answer is yes.

#### Code Execution on Load <a id="code-execution-on-load" name="code-execution-on-load"></a>

Python's built-in `pickle` module does not store passive data: it stores a
bytecode program that reconstructs Python objects, and unpickling *executes*
that program, allowing it to call any importable function. Any class can
customize what pickle executes via `__reduce__`, returning a callable and its
arguments. Our `Tripwire` example below benignly invokes `print`; a malicious
checkpoint could just as easily invoke `os.system`.

<a id="saving-loading-code-execution-on-load-1" name="saving-loading-code-execution-on-load-1"></a>

```python
class Tripwire:
    def __reduce__(self):  # pickle calls print(...) to rebuild the object
        return (print, ('*** payload executed while loading ***',))
```

`torch.save` writes a pickle archive; loading with `weights_only=False` (the default prior to PyTorch 2.6) executes the payload immediately:
<a id="saving-loading-safetensors-the-interchange-format-1" name="saving-loading-safetensors-the-interchange-format-1"></a>

```python
torch.save(Tripwire(), 'tripwire.pt')
_ = torch.load('tripwire.pt', weights_only=False)  # the payload runs here
```

By default, the loaders reject arbitrary Python objects:

`torch.load` defaults to `weights_only=True` since PyTorch 2.6.

<a id="saving-loading-safetensors-the-interchange-format-2" name="saving-loading-safetensors-the-interchange-format-2"></a>

```python
try:
    torch.load('tripwire.pt')  # weights_only=True, the default
except Exception as e:
    print(type(e).__name__, str(e).split('.')[0])
```

Restricted unpicklers only protect you insofar as their allowlists have no
bugs, and historical vulnerabilities have bypassed even hardened restricted loaders.
A file format that simply *cannot* encode
executable instructions eliminates the entire attack surface by design.

PyTorch's `weights_only` mode is such a restricted loader.

#### The safetensors Format <a id="the-safetensors-format" name="the-safetensors-format"></a>

The *safetensors* format stores strictly raw tensor data and metadata—never
code. Its binary layout has just three contiguous segments
([Figure: The safetensors file of the MLP below as one strip of bytes: an…](#fig_bg_safetensors_layout)): an 8-byte little-endian integer giving
the header length, a UTF-8 JSON header mapping each tensor name to its dtype,
shape, and byte offsets, and the raw tensor buffers packed back to back. Loading
executes zero code; the reader merely validates the JSON header and checks that
every byte range stays within the file. As an added systems bonus, knowing exact
byte offsets upfront enables memory-mapping (`mmap`) and random access to
individual tensors without reading the entire file. Framework-agnostic and fast,
safetensors has become the standard weight distribution format on the Hugging
Face Hub.

![The safetensors file of the MLP below as one strip of bytes: an 8-byte length, the JSON header with each tensor's dtype, shape, and byte range, and the raw bytes of the four tensors back to back, in the order of their names. The offsets under the data are the ranges that the header records.](img/bg-safetensors-layout.svg)

<a id="fig_bg_safetensors_layout" name="fig_bg_safetensors_layout"></a>

We save our MLP's state to `mlp.safetensors`, load it into a fresh clone, and
verify that both instances produce identical outputs.

<a id="saving-loading-safetensors-the-interchange-format-3" name="saving-loading-safetensors-the-interchange-format-3"></a>

```python
save_file(net.state_dict(), 'mlp.safetensors')
clone = MLP()
clone.load_state_dict(load_file('mlp.safetensors'))
torch.equal(clone(X), Y)
```

The round trip is bit-for-bit exact. Even better, because the header is plain
JSON at a fixed offset, we can inspect the file's contents using nothing beyond
Python's standard library:

<a id="saving-loading-safetensors-the-interchange-format-4" name="saving-loading-safetensors-the-interchange-format-4"></a>

```python
with open('mlp.safetensors', 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]  # header length, little-endian
    header = json.loads(f.read(n))
print('header length:', n, 'bytes')
for name, entry in sorted(header.items(), key=lambda e: e[1]['data_offsets']):
    print(f"{name:18s} {entry['dtype']} {str(entry['shape']):10s} "
          f"bytes {entry['data_offsets']}")
```

Every byte interval equals the tensor's element count times 4 bytes (`F32` =
float32): the 256-entry hidden bias occupies the first 1,024 bytes, the
$256 \times 20 = 5{,}120$-entry hidden weight occupies the next 20,480 bytes,
and each block begins immediately where the previous one ends—pure tensor data
with zero hidden code.

For private scratch checkpoints on your own machine, native framework formats
are perfectly fine. Whenever weights cross a trust boundary—published to users
or downloaded from the web—use a code-free format like safetensors paired with a
cryptographic checksum so recipients can verify integrity.

### Training Checkpoints <a id="training-checkpoints" name="training-checkpoints"></a>

A bare weights file suffices for inference, but *not* for resuming training. The
reason is stateful optimization. Most modern deep learning runs use *Adam*
([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)), which tracks two per-parameter running averages
([Section 5.2](#sec_parameters)): $\mathbf{m}$ for the gradient $\mathbf{g}$ and
$\mathbf{v}$ for its elementwise square $\mathbf{g} \odot \mathbf{g}$, updating
each parameter opposite its smoothed gradient scaled down where recent gradients
have been large:

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta\\,
\frac{\hat{\mathbf{m}}}{\sqrt{\hat{\mathbf{v}}} + \epsilon}.
$$

<p align="right">(5.6.1)</p>

<a id="eq_saving_adam" name="eq_saving_adam"></a>

Here $\eta$ is the learning rate, $\epsilon$ is a small constant (typically
$10^{-8}$), division and square root act elementwise, and the hats indicate
bias-correction factors compensating for zero initialization (derived in
[Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)). Crucially, $\mathbf{m}$ and $\mathbf{v}$ encode the
optimization history: discard them, and Adam behaves as if training had just
started from scratch.

A truly resumable training checkpoint therefore packs five distinct components
([Figure: A checkpoint file's five compartments, each paired by an arrow with…](#fig_bg_checkpoint_contents)): (1) model state (parameters and
buffers), (2) optimizer state ($\mathbf{m}$ and $\mathbf{v}$), (3) random-number
generator states so minibatch shuffling and dropout continue seamlessly, (4) the
step counter governing Adam's bias correction and any learning-rate schedule,
and (5) the model configuration needed to rebuild the architecture. Gradients
are omitted because the next step recomputes them immediately. That leaves 12 of
the 16 bytes per parameter held during fp32 Adam training
([Section 5.2](#sec_parameters)), namely weights plus two moments, so a resumable
checkpoint for an 8-billion-parameter model weighs in at 96 GB: three times its
32 GB fp32 weights and six times its 16 GB bf16 inference file
([Section 5.5](#sec_numerics)).

![A checkpoint file's five compartments, each paired by an arrow with what it restores on resume: model state with the weights, optimizer state with Adam's two running averages, RNG state with the data order and dropout, step with the position in the schedule, and config with the architecture.](img/bg-checkpoint-contents.svg)

<a id="fig_bg_checkpoint_contents" name="fig_bg_checkpoint_contents"></a>

Checkpointing must also be *crash-safe*: overwriting an existing checkpoint in
place risks losing both old and new versions if the job dies mid-write. Instead,
we write to a temporary file and atomically rename it over the destination once
finished, guaranteeing that any reader sees either the complete previous
checkpoint or the complete new one. The rename protects against a crash of the
process. Surviving a power loss also takes an `os.fsync` on the file and on its
directory, which the exercises work out.

We pack model state, optimizer state, step, `asdict(cfg)`, and CPU/CUDA/`torch.Generator` RNG states into a pure-tensor/primitive dict compatible with `weights_only=True`, saving via a `.tmp` file and `os.replace`:
<a id="saving-loading-checkpointing-a-training-run-1" name="saving-loading-checkpointing-a-training-run-1"></a>

```python
def save_checkpoint(path, model, optimizer, step, cfg=None, rng=None):  #@save
    """Atomically write a resumable training checkpoint."""
    ckpt = {'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'step': step,
            'cpu_rng': torch.get_rng_state()}
    if cfg is not None:
        ckpt['cfg'] = asdict(cfg)
    if rng is not None:                        # a torch.Generator
        ckpt['rng'] = rng.get_state()
    if torch.cuda.is_available():
        ckpt['cuda_rng'] = torch.cuda.get_rng_state_all()
    tmp = path + '.tmp'
    torch.save(ckpt, tmp)
    os.replace(tmp, path)

def load_checkpoint(path, model, optimizer=None, rng=None):  #@save
    """Restore the state written by save_checkpoint; return the raw dict."""
    ckpt = torch.load(path, weights_only=True)
    model.load_state_dict(ckpt['model'])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt['optimizer'])
    if rng is not None:
        rng.set_state(ckpt['rng'])
    torch.set_rng_state(ckpt['cpu_rng'])
    if torch.cuda.is_available() and 'cuda_rng' in ckpt:
        torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
    return ckpt
```

To test checkpoint resumption, we train a small 64-hidden-unit MLP regressor
with Adam ($\eta = 0.05$) on 256 noisy linear examples in 20 dimensions, drawing
minibatches of 64 examples using a dedicated random generator seeded at 0 so
that minibatch ordering becomes part of the checkpointed state. As in
[Section 5.1](#sec_model_construction), a `Config` dataclass captures all
architectural and training hyperparameters so they travel directly inside the
checkpoint.

<a id="saving-loading-training-checkpoints-1" name="saving-loading-training-checkpoints-1"></a>

```python
@dataclass
class Config:
    num_inputs: int = 20
    num_hiddens: int = 64
    num_outputs: int = 1
    batch_size: int = 64
    lr: float = 0.05
```

We train for 200 steps, write a checkpoint, and immediately continue the same
run for 5 more steps to create our uninterrupted 205-step ground truth. Each
call to `train` records the minibatch loss before each update step.

<a id="saving-loading-checkpointing-a-training-run-2" name="saving-loading-checkpointing-a-training-run-2"></a>

```python
def build(cfg):
    net = nn.Sequential(nn.Linear(cfg.num_inputs, cfg.num_hiddens),
                        nn.ReLU(),
                        nn.Linear(cfg.num_hiddens, cfg.num_outputs))
    for layer in (net[0], net[2]):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    return net

cfg = Config()
data = torch.randn(256, cfg.num_inputs)
target = data @ torch.randn(cfg.num_inputs, 1) + 0.1 * torch.randn(256, 1)
loss = nn.MSELoss()

def train(model, opt, rng, num_steps):
    losses = []
    for _ in range(num_steps):
        idx = torch.randint(len(data), (cfg.batch_size,), generator=rng)
        opt.zero_grad()
        l = loss(model(data[idx]), target[idx])
        l.backward()
        opt.step()
        losses.append(l.detach())
    return [l.item() for l in losses]

net = build(cfg)
opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
rng = torch.Generator().manual_seed(0)      # draws the minibatches
train(net, opt, rng, 200)
path = 'run.pt'
save_checkpoint(path, net, opt, step=200, cfg=cfg, rng=rng)
uninterrupted = train(net, opt, rng, 5)
```

Now we simulate restarting in a fresh process: `resume` rebuilds the model and optimizer from the saved config, optionally restores the optimizer and RNG states alongside the weights, and runs the remaining steps up to `num_steps`, while `max_diff` reports the largest elementwise weight discrepancy between two models:

<a id="saving-loading-checkpointing-a-training-run-3" name="saving-loading-checkpointing-a-training-run-3"></a>

```python
def resume(path, num_steps, restore_optimizer=True, restore_rng=True):
    cfg = Config(**torch.load(path, weights_only=True)['cfg'])  # saved config
    model = build(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    rng = torch.Generator().manual_seed(0)  # seeded as at the start
    ckpt = load_checkpoint(path, model, opt if restore_optimizer else None,
                           rng=rng if restore_rng else None)
    return model, train(model, opt, rng, num_steps - ckpt['step'])

def max_diff(a, b):
    return max((p - q).abs().max().item()
               for p, q in zip(a.parameters(), b.parameters()))
```

We compare restoring the full checkpoint against omitting only the random generator (`restore_rng=False`, as if a script simply re-seeded from `0`) and measure the maximum weight discrepancy against the uninterrupted 205-step `net`:

<a id="saving-loading-checkpointing-a-training-run-5" name="saving-loading-checkpointing-a-training-run-5"></a>

```python
for name, kwargs in (('full checkpoint', {}),
                     ('without the generator', {'restore_rng': False})):
    resumed, _ = resume(path, 205, **kwargs)
    print(f'{name:22s} max |difference| {max_diff(resumed, net):.3g}')
```

Restoring the full checkpoint reproduces the uninterrupted weights with zero
error (bit for bit). Omitting the RNG state causes the resumed loop to replay the
very first minibatches instead of drawing the next ones, introducing weight
differences of roughly 0.004 to 0.02 (note that bit-for-bit equality also
assumes deterministic operations, which we examine in [Section 5.8](#sec_repro)).

Dropping the *optimizer* state is far more destructive. Below we resume with the
saved weights and RNG state intact, but with a freshly constructed Adam
optimizer, and compare the five post-resume minibatch losses side by side:

<a id="saving-loading-checkpointing-a-training-run-4" name="saving-loading-checkpointing-a-training-run-4"></a>

```python
_, full = resume(path, 205)
_, fresh = resume(path, 205, restore_optimizer=False)
print('saved optimizer:', [round(l, 4) for l in full])
print('fresh optimizer:', [round(l, 4) for l in fresh])
```

With the saved optimizer state, training picks up smoothly with losses hovering
near 0.01 or below. With a fresh Adam optimizer, a *single* step blows the loss
up roughly a thousandfold, and even four steps later it remains over a hundred
times higher than before.

Why does one step of a fresh Adam wreck a nearly converged model? Equation
[Eq. 5.6.1](#eq_saving_adam) tells the whole story. Starting from
$\mathbf{m} = \mathbf{0}$ and $\mathbf{v} = \mathbf{0}$, Adam's bias correction
on step 1 divides out the exact initialization factor, leaving
$\hat{\mathbf{m}} = \mathbf{g}$ and
$\hat{\mathbf{v}} = \mathbf{g} \odot \mathbf{g}$. Every parameter with any
nonzero gradient therefore steps by
$\eta\\, |g_i| / (|g_i| + \epsilon) \approx \eta = 0.05$: the full learning rate,
no matter how tiny its gradient. By contrast, the saved $\mathbf{v}$ remembers
the much larger squared gradients from earlier in training, keeping
$\sqrt{\hat{\mathbf{v}}}$ large relative to the tiny late-stage gradients so
updates remain gentle. The closer a model is to convergence, the more violent
an uninitialized Adam restart becomes. Weights alone are never enough to resume
training.

### Pretrained Weights <a id="pretrained-weights" name="pretrained-weights"></a>

We now turn to the second major use of saved state: initializing from weights
trained by someone else. A backbone trained on ImageNet (1.2 million images
across 1,000 categories) learns rich visual representations that transfer cleanly
to new tasks. Adapting it to a 10-class problem is simple: load every layer
except the final classifier *head*, and swap in a fresh 10-output linear layer.
Below we demonstrate this with ResNet-50 (~25 million parameters, or 23.5
million excluding its 1,000-class head). We will study convolutional networks in
[Chapter 6](11_chapter_convolutional-neural-networks.md#chap_cnn) and [Chapter 7](12_chapter_convolutional-modern.md#chap_modern_cnn); for weight loading, ResNet-50
is simply a state dictionary of a few hundred named tensors.

<a id="saving-loading-loading-weights-you-did-not-train-1" name="saving-loading-loading-weights-you-did-not-train-1"></a>

```python
net = resnet50(weights=ResNet50_Weights.DEFAULT)  # ~100 MB once
net.fc = nn.Linear(net.fc.in_features, 10)        # new 10-class head
net.fc
```

External weight files rarely match a custom target model one-to-one, and
silently ignoring mismatches is a notorious source of bugs. To see how a careful
loader audits partial transfers, we strip two groups of tensors from our
pretrained ResNet-50 state: the classification head (which we *intend* to
replace) and the entire final stage of the backbone (simulating a corrupted or
mismatched checkpoint). Loading the remaining tensors into a fresh 10-class
ResNet-50 lets us inspect two diagnostic sets: *missing* keys (model parameters
absent from the file, left randomly initialized) and *unexpected* keys (file
entries unused by the model).

`load_state_dict(..., strict=False)` loads matching keys and returns `(missing_keys, unexpected_keys)` directly:
<a id="saving-loading-loading-weights-you-did-not-train-2" name="saving-loading-loading-weights-you-did-not-train-2"></a>

```python
damaged = {k: v for k, v in net.state_dict().items()
           if not k.startswith(('fc.', 'layer4.'))}
target = resnet50(weights=None)
target.fc = nn.Linear(target.fc.in_features, 10)
report = target.load_state_dict(damaged, strict=False)
print('missing by block:', dict(Counter(
    k.split('.')[0] for k in report.missing_keys)))
print('unexpected:', report.unexpected_keys)
```

Missing keys for the new 10-class head's weight and bias are expected, since
that head starts from random initialization. The missing keys from the final
backbone stage are a red flag: had we loaded blindly with partial matching, a
huge chunk of our "pretrained" ResNet-50 would silently remain random noise.
Here the unexpected set is empty; a nonempty unexpected set typically signals a
renamed module whose weights were never loaded. In production code, always
assert explicitly that the missing and unexpected sets match *only* the layers
you intended to replace or drop, raising an error on anything else.

Once verified, transfer learning typically begins by *freezing* the pretrained
backbone ([Frozen Parameters](#subsec_freezing)) so initial updates train only the new head,
before selectively unfreezing deeper layers ([Fine-Tuning](28_chapter_computer-vision.md#sec_fine_tuning)).

Everything in this chapter so far has lived in host CPU memory. In
[Section 5.7](#sec_use_gpu), we move both state and computation onto GPUs.

### Summary <a id="summary-6" name="summary-6"></a>

Persisting a model saves its *state* (a dictionary mapping module-tree paths to
parameter and buffer tensors), while the architecture itself lives in code.
Because Python's `pickle` executes arbitrary code on load, weights shared across
trust boundaries should use a code-free format such as `safetensors` (an 8-byte
length prefix, a JSON header, and packed tensor bytes). Crash-safe training
checkpoints write atomically via temporary files and capture five components:
model state, optimizer state, RNG state, step counter, and config. Restoring all
five resumes training bit for bit; dropping RNG state drifts the data stream,
and dropping Adam's moments causes the first resumed step to move every
parameter by the full learning rate, spiking the loss by orders of magnitude.
When loading pretrained weights into a modified architecture, always audit the
missing and unexpected key sets against your expectations rather than ignoring
mismatches silently.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. [code] **Safetensors header.** The header length of the MLP's
   safetensors file is the 8-byte little-endian integer at the start of the
   file ([Figure: The safetensors file of the MLP below as one strip of bytes: an…](#fig_bg_safetensors_layout)).
    1. Predict, then measure, how that length changes when the hidden width
       is doubled and when a third layer is added. Explain which parts of
       the header depend on tensor sizes at all.
    1. Read the hidden layer's bias from the file using only the header and
       file seeks, without the safetensors library. Decode the bytes with
       the dtype and shape that the header records, and check that the
       result equals the tensor that `load_file` returns.
    1. Explain why a pickle-based checkpoint cannot offer the same
       single-tensor read without deserializing the whole object graph.

2. [code] **Partial loading.** Define `MLP2`, a copy of `MLP` that inserts
   a second hidden layer `hidden2` of width 256 before the output layer and
   renames the attribute `output` to `head`.
    1. Load `mlp.safetensors` into `MLP2` with
       `load_state_dict(..., strict=False)`. Read the returned report and
       explain each missing and each unexpected key.
    1. Rename the file's keys to the names that `MLP2` uses before loading.
       Confirm that only `hidden2` keeps its fresh initialization, and make
       the load raise on any unexpected key and on any missing key outside
       `hidden2`.

    *Adapted from Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), "Warmstarting Model Using Parameters from a Different Model".*

3. [code] **Dtype round trip.** ● A `float16` number stores 5 exponent bits
   and 10 mantissa bits, against 8 and 23 in `float32`
   ([Section 5.5](#sec_numerics)). Cast the parameters of an `MLP` to `float16`,
   save them, and load them back into a `float32` `MLP`.
    1. Predict the largest relative error of a restored parameter from the
       mantissa width. Measure the maximum absolute difference and, over
       the nonzero parameters, the maximum relative difference between the
       restored and the original values. Explain any parameter whose
       relative error exceeds the prediction.
    1. Compare the outputs of the original and the restored `MLP` on `X`,
       and decide whether the round trip is acceptable for inference.
    1. Adam keeps a running average of squared gradients.
       Compute what `float16` stores for the square of a gradient entry of
       $10^{-4}$, and explain why a resumable checkpoint keeps the
       optimizer state in `float32`.
4. [extended] **Crash-safe manifest.** ●
    1. Build a utility that writes model state, optimizer state, and a JSON
       metadata file under a fresh step-numbered prefix, then publishes the
       three by renaming into place one manifest that records each file's
       name, size, and checksum.
    1. Simulate two failures: a crash after the three files are written but
       before the manifest rename, and the truncation of one file of a
       published checkpoint. Show that reloading resumes from the previous
       complete checkpoint in the first case and rejects the corrupt
       checkpoint in the second.
    1. A rename is atomic, so a reader sees either the old manifest or the
       new one. POSIX does not require the data of the renamed files to
       reach the disk before the rename does. `os.fsync` forces the
       buffered writes of a file, or of a directory's entries, to disk.
       State where the utility must call `os.fsync` so that a power loss
       leaves either the previous checkpoint or the new one intact, and
       explain each call.

[Discussions](https://d2l.discourse.group/t/36757)

## GPUs, Devices, and Memory <a id="sec_use_gpu" name="sec_use_gpu"></a>

Since [Section 2.4](07_chapter_linear-regression-01-linear-regression.md#sec_oo-design), our `Trainer` has accepted a `num_gpus` argument
and politely ignored it. For the tiny models of earlier chapters that hardly
mattered, since CPU training finished in seconds. Once models scale up,
however, device placement makes the difference between seconds and hours: a
modern desktop GPU multiplies two $4096 \times 4096$ matrices in under 2
milliseconds, whereas a CPU needs a tenth of a second or more (as we benchmark
in [The Execution Queue](#subsec_async_dispatch)). That raw speed comes with a strict hardware
constraint: the GPU has its own dedicated memory (say 24 GB on a desktop card), and
every tensor it operates on must reside there.

Will a target model even fit? Our running 8-billion-parameter model needs 16 GB
for its weights in bf16, which fits easily for inference. Training it with Adam
in fp32, however, requires 128 GB of static state ([Section 5.2](#sec_parameters))
before storing a single activation, far more than any single 24 GB or 80 GB card.
Whether a model fits on a device, and whether the GPU stays busy computing or
stalls waiting for data, comes down to where every tensor lives and how many
bytes it consumes.

In this section, we answer three core questions: how tensors and models are
placed on and copied between CPUs and GPUs; how asynchronous GPU execution
works (and how to benchmark GPU kernels accurately); and what actually fills GPU
memory during training, including how *activation checkpointing* trades extra
compute for dramatic memory savings. We then wire everything into the
device-aware `Trainer` used throughout the rest of the book. Whereas
[Section 5.2](#sec_parameters) and [Section 5.5](#sec_numerics) accounted for bytes per
parameter and per number, here we put those bytes onto real hardware (deferring
multi-GPU training to [Chapter 13](19_chapter_computational-performance.md#chap_performance)). Every code cell degrades
gracefully to CPU if no GPU is available, confirming correctness even if timings
require a GPU.

<a id="gpus-devices-memory-gpus-devices-and-memory" name="gpus-devices-memory-gpus-devices-and-memory"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="gpus-devices-memory-gpus-devices-and-memory-1" name="gpus-devices-memory-gpus-devices-and-memory-1"></a>

```python
import time
from torch.utils.checkpoint import checkpoint
```

<a id="gpus-devices-memory-gpus-devices-and-memory-2" name="gpus-devices-memory-gpus-devices-and-memory-2"></a>

```python
torch.set_float32_matmul_precision('high')  # allow tf32 in fp32 matmuls
```

### Devices and Placement <a id="devices-and-placement" name="devices-and-placement"></a>

#### Device Objects <a id="device-objects" name="device-objects"></a>

Every tensor lives on a specific *device*: either the CPU paired with host RAM,
or an individual GPU paired with its onboard memory. Running `nvidia-smi` in a
terminal lists every NVIDIA GPU on your machine, its total and occupied memory,
and active processes. While each framework names devices slightly differently,
all four follow one governing principle: an operation executes on a single
device, so all of its operands must live on that device.

`torch.device('cpu')` and `torch.device(f'cuda:{i}')` denote the CPU and GPU $i$.
We wrap device lookup in three small helpers that the rest of the book imports:
one for CPU, one for GPU $i$, and one that counts available GPUs.

<a id="gpus-devices-memory-devices-1" name="gpus-devices-memory-devices-1"></a>

```python
def cpu():  #@save
    """Get the CPU device."""
    return torch.device('cpu')

def gpu(i=0):  #@save
    """Get a GPU device."""
    return torch.device(f'cuda:{i}')

def num_gpus():  #@save
    """Get the number of available GPUs."""
    return torch.cuda.device_count()
```

Constructing a device object always succeeds; hardware existence is checked only when a tensor is placed on it.
Building on `num_gpus`, we define two fallback helpers that select a GPU when
present and fall back to CPU otherwise, allowing identical notebook code to run
unchanged on both laptops and GPU servers.

<a id="gpus-devices-memory-devices-3" name="gpus-devices-memory-devices-3"></a>

```python
def try_gpu(i=0):  #@save
    """Return gpu(i) if exists, otherwise return cpu()."""
    if num_gpus() >= i + 1:
        return gpu(i)
    return cpu()

def try_all_gpus():  #@save
    """Return all available GPUs, or [cpu(),] if no GPU exists."""
    devices = [gpu(i) for i in range(num_gpus())]
    return devices if devices else [cpu()]

try_gpu(), try_gpu(10), try_all_gpus()
```

Other accelerators, such as Apple-silicon GPUs (`mps`) and Google TPUs, use their
own device identifiers, though the placement principles below apply equally to
all of them. Throughout this book we focus on CPUs and CUDA GPUs.

#### Arrays on Devices <a id="arrays-on-devices" name="arrays-on-devices"></a>

Every tensor exposes its location via its `device` attribute:

PyTorch tensors default to the CPU unless `device=` is passed.

Allocating directly on the target device avoids an extra CPU-to-GPU copy.
Below we place `X` on the first GPU and `Y` on the second GPU (falling back to CPU
when fewer than two GPUs are present) and try adding them:

<a id="gpus-devices-memory-copying-between-devices-4" name="gpus-devices-memory-copying-between-devices-4"></a>

```python
X = torch.ones(2, 3, device=try_gpu())
Y = torch.rand(2, 3, device=try_gpu(1))
try:
    print(X + Y)
except RuntimeError as e:
    print(str(e).split(', but')[0])
```

Adding tensors on different devices raises an error immediately, preventing accidental cross-device transfers.
#### Copying Between Devices <a id="copying-between-devices" name="copying-between-devices"></a>

Moving tensors across devices is vastly slower than computing on them
([The Execution Queue](#subsec_async_dispatch) measures the gap), so silently copying
mismatched operands would hide severe performance bugs. Instead, we copy `X`
explicitly onto `Y`'s device ([Figure: X lives on GPU 0 and Y on GPU 1](#fig_copyto)) before adding them.

![X lives on GPU 0 and Y on GPU 1. The copy Z of X on GPU 1 (dashed) lets Y + Z run entirely on GPU 1.](img/bg-copyto.svg)

<a id="fig_copyto" name="fig_copyto"></a>

<a id="gpus-devices-memory-copying-between-devices-1" name="gpus-devices-memory-copying-between-devices-1"></a>

```python
Z = X.to(try_gpu(1))
(Y + Z).device
```

Now the sum runs and lands on the second GPU alongside both operands. The
practical rule is simple: transfer data once at the boundary of your computation
(moving a tensor to a device it already occupies is essentially a no-op) and
keep every inner-loop operation on that single device.

#### Models on a Device <a id="models-on-a-device" name="models-on-a-device"></a>

Because a forward pass combines inputs with model parameters, the entire model
must live on the same device as its minibatches. Thanks to the module tree from
[Section 5.1](#sec_model_construction), every framework moves or initializes all
parameters in one call.

<a id="gpus-devices-memory-models-on-a-device-1" name="gpus-devices-memory-models-on-a-device-1"></a>

```python
net = nn.Sequential(nn.Linear(3, 1))
net = net.to(device=try_gpu())
net(X)
```

With inputs and parameters colocated on the same device, the forward pass runs
there and returns its output on that device as well.

Keep two placement rules in mind: move or initialize the model on its target
device *before* constructing the optimizer (so optimizer moments are allocated
on the same device), and allocate any new tensors created inside `forward` on
`X.device` rather than defaulting to the CPU.

### Asynchronous Execution <a id="asynchronous-execution" name="asynchronous-execution"></a>

#### The Execution Queue <a id="subsec_async_dispatch" name="subsec_async_dispatch"></a>

A GPU does not execute operations synchronously when Python invokes them.
Instead, Python enqueues each kernel launch onto the device's command queue and
returns immediately, letting the CPU prepare subsequent work while the GPU
crunches through its queue in order. This pipelining hides Python overhead, but
it comes with a crucial timing catch: measuring how long a Python loop takes
measures *enqueueing*, not *execution*. Below we enqueue 32 products of
$4096 \times 4096$ matrices and check the wall clock twice: right after Python
finishes queuing them, and again once the device finishes computing them.

<a id="gpus-devices-memory-don-t-break-the-pipeline-1" name="gpus-devices-memory-don-t-break-the-pipeline-1"></a>

```python
if torch.cuda.is_available():
    A = torch.randn(4096, 4096, device=gpu())
    A @ A
    torch.cuda.synchronize()  # Warm up and wait
    t = time.perf_counter()
    for _ in range(32):
        B = A @ A
    print(f'time to queue 32 matrix products: {time.perf_counter() - t:.4f} sec')
    torch.cuda.synchronize()
    print(f'time until they all finished:     {time.perf_counter() - t:.4f} sec')
else:
    print('No CUDA device: operations on the CPU run synchronously.')
```

GPU kernels run asynchronously while CPU operations run synchronously; `torch.cuda.synchronize()` waits for all queued GPU work to finish.
Python finishes enqueuing all 32 matrix multiplications in a tiny fraction of
the actual compute time. When does the CPU actually block and wait? Only when
Python needs a concrete value back on the host—printing a tensor, converting
a scalar to a Python float, converting to NumPy, or branching on a tensor in an `if` statement.
Every such *synchronization point* stalls Python until the GPU drains its queue
up to that value, leaving the GPU idle while Python catches up
([Figure: Python queues operations op1 through op4 and continues while the GPU…](#fig_bg_async_queue)). Logging the loss as a Python number after every minibatch
inserts a synchronization bubble on every step, which is why our `Trainer` keeps
losses on-device inside a `d2l.Averager` and converts them to Python floats only
once per epoch ([Section 2.4](07_chapter_linear-regression-01-linear-regression.md#sec_oo-design)).

![Python queues operations op1 through op4 and continues while the GPU runs them in order. Reading the loss as a Python number is a synchronization point: the CPU blocks until the GPU has drained its queue; Python then resumes, and the GPU idles until it receives more work.](img/bg-async-queue.svg)

<a id="fig_bg_async_queue" name="fig_bg_async_queue"></a>

Asynchronous dispatch also dictates four rules for trustworthy GPU benchmarks:
(1) run warm-up calls first to exclude one-time allocation, library setup, and
JIT compilation; (2) synchronize the device both immediately *before* starting
the timer and immediately *before* stopping it; (3) average over multiple
repetitions; and (4) use `time.perf_counter` for sub-millisecond resolution.
(The demonstration cell above warmed up and synchronized but reported the
32-product total; our `Benchmark` helper below automates all four rules for this
and later chapters.)

<a id="gpus-devices-memory-the-execution-queue-1" name="gpus-devices-memory-the-execution-queue-1"></a>

```python
class Benchmark:  #@save
    """Time a callable: warmup, then device-synchronized average seconds.
    `devices` lists the GPUs to wait for, by default the current one."""
    def __init__(self, f, warmup=3, repeats=10, desc='time', devices=None):
        def wait():  # CUDA runs asynchronously; the CPU does not
            if torch.cuda.is_available():
                for device in devices or [None]:
                    torch.cuda.synchronize(device)
        self.desc = desc
        for _ in range(warmup):
            f()
        wait()
        t0 = time.perf_counter()
        for _ in range(repeats):
            f()
        wait()
        self.time = (time.perf_counter() - t0) / repeats

    def __repr__(self):
        return f'{self.desc}: {1000 * self.time:.2f} ms/call'
```

We put `Benchmark` to work immediately on two claims from earlier: how much
faster a GPU is than a CPU on large matrix multiplications, and how expensive
host-to-device transfers are relative to compute. Below we time a
$4096 \times 4096$ product on CPU (fp32), on GPU in tf32 ([Section 5.5](#sec_numerics))
and 16-bit precision, alongside copying a single $4096 \times 4096$ matrix from
CPU RAM to the GPU.

<a id="gpus-devices-memory-the-execution-queue-2" name="gpus-devices-memory-the-execution-queue-2"></a>

```python
if torch.cuda.is_available():
    A_cpu = A.cpu()  # The same matrix in main memory
    A16 = A.bfloat16()
    print(Benchmark(lambda: A_cpu @ A_cpu, warmup=1, repeats=3,
                    desc='product on the CPU, fp32'))
    print(Benchmark(lambda: A @ A, desc='product on the GPU, tf32'))
    print(Benchmark(lambda: A16 @ A16, desc='product on the GPU, bf16'))
    print(Benchmark(lambda: A_cpu.to(gpu()),
                    desc='copy from CPU to the GPU'))
else:
    print('No CUDA device: there is nothing to compare the CPU with.')
```

On a modern GPU, the $4096 \times 4096$ product finishes in under 2 ms, whereas
the CPU requires about 100 ms to 2 s (roughly a $100\times$ to $1000\times$ speedup depending
on CPU core count). Dropping to 16-bit precision cuts GPU time roughly in half
again, delivering the tensor-core speedup promised in [Section 5.5](#sec_numerics).

Pay special attention to the final line: merely *copying* the matrix from CPU
memory to the GPU takes three to six times *longer* than multiplying it once it
arrives, even though the multiplication executes 4096 multiply-adds per copied
element. Standard host copies first stage data through *pinned* (page-locked)
host memory so the GPU's DMA engine can pull it directly; pre-pinning batches
eliminates that extra copy and allows transfers to overlap with compute
([Section 13.2](19_chapter_computational-performance.md#sec_hardware)).

### GPU Memory <a id="gpu-memory" name="gpu-memory"></a>

#### Three Views of Memory <a id="three-views-of-memory" name="three-views-of-memory"></a>

Ask how much GPU memory a training script uses and you can get three different
numbers, depending on which layer of the stack you query. Requesting memory
directly from the CUDA driver is slow, so frameworks run an internal *caching
allocator* that grabs large slabs from the driver and sub-allocates them to
tensors, retaining freed slabs for reuse rather than releasing them immediately.
This creates three nested memory views ([Figure: The three memory views nest: the driver's allocation to the process…](#fig_bg_allocator)): the bytes
currently occupied by live tensors, the larger pool reserved by the framework's
allocator, and the total memory assigned by the CUDA driver to the process (the
figure displayed by `nvidia-smi`).

![The three memory views nest: the driver's allocation to the process, which nvidia-smi reports, contains the allocator's reserved blocks, which contain the live arrays.](img/bg-allocator.svg)

<a id="fig_bg_allocator" name="fig_bg_allocator"></a>

`torch.cuda.memory_allocated()` reports live tensor bytes, while `torch.cuda.memory_reserved()` reports the caching allocator's pool.
We allocate a 1 GiB float32 tensor and immediately delete it to watch these
counters respond:

<a id="gpus-devices-memory-gpu-memory" name="gpus-devices-memory-gpu-memory"></a>

```python
if torch.cuda.is_available():
    def report(tag):
        print(f'{tag}: {torch.cuda.memory_allocated() / 2**20:7.1f} MiB '
              f'allocated, {torch.cuda.memory_reserved() / 2**20:7.1f} MiB '
              'reserved')
    big = torch.zeros(256, 1024, 1024, device=gpu())  # 1 GiB of float32
    report('after creating big')
    del big
    report('after deleting it ')
else:
    print('No CUDA device: both counters read 0 on the CPU.')
```

Deleting `big` frees 1 GiB of live tensors, yet the framework's caching
allocator retains the freed 1 GiB slab in its reserved pool so `nvidia-smi`
does not budge. (Never force slabs back to the CUDA driver inside a training
loop, as this adds slow driver allocations on every step.)
The outermost driver view sets the hard out-of-memory ceiling, since the driver
cannot hand out more RAM than the card physically holds. To diagnose *where*
memory goes inside our code, we inspect live-byte counters, especially the *peak*
memory reached during a call, which determines whether a step succeeds or
crashes with out-of-memory (OOM).

`torch.cuda.reset_peak_memory_stats()` and `torch.cuda.max_memory_allocated()` measure the exact peak live memory delta of any call:
<a id="gpus-devices-memory-three-views-of-memory-1" name="gpus-devices-memory-three-views-of-memory-1"></a>

```python
def peak_memory(f, *args):  #@save
    """Extra peak GPU memory allocated by f(*args), in bytes."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    f(*args)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base
```

#### Memory During Training <a id="subsec_memory_during_training" name="subsec_memory_during_training"></a>

In [Section 5.2](#sec_parameters), we established the static memory floor for fp32
Adam training: $16N$ bytes for $N$ parameters ($4N$ weights, $4N$ gradients, and
$8N$ Adam moments). During an actual training step, a fourth term joins them:
*activations*. Backpropagation must retain intermediate forward-pass outputs
until the backward pass consumes them, and unlike the static $16N$, activation
memory scales linearly with minibatch size and layer width. We can calculate it
before measuring: consider a three-hidden-layer MLP of width 4096 taking
1024-dimensional inputs ($N \approx 3.8 \times 10^7$ parameters, so
$4N \approx 144$ MiB) at minibatch size 4096. The three hidden-layer outputs are
each $4096 \times 4096$ fp32 tensors of 64 MiB (192 MiB in total), already a third
larger than the weights themselves.

<a id="gpus-devices-memory-what-fills-memory-during-training" name="gpus-devices-memory-what-fills-memory-during-training"></a>

```python
if torch.cuda.is_available():
    start = torch.cuda.memory_allocated()
    def allocated():  # Memory in use beyond that at the start of the cell
        return f'{(torch.cuda.memory_allocated() - start) / 2**20:7.1f} MiB'
    net = nn.Sequential(nn.Linear(1024, 4096), nn.ReLU(),
                        nn.Linear(4096, 4096), nn.ReLU(),
                        nn.Linear(4096, 4096), nn.ReLU(),
                        nn.Linear(4096, 10)).to(gpu())
    optimizer = torch.optim.Adam(net.parameters())
    X = torch.randn(4096, 1024, device=gpu())
    y = torch.randint(0, 10, (4096,), device=gpu())
    print('weights           ', allocated())
    loss = F.cross_entropy(net(X), y)
    print('+ activations     ', allocated())
    loss.backward()
    print('+ gradients       ', allocated())
    optimizer.step()
    print('+ optimizer state ', allocated())
else:
    print('No CUDA device: run this cell on a GPU to see the four readings.')
```

The readings trace the exact lifecycle of a training step: weights ($4N$ bytes)
plus inputs sit in memory first; the forward pass adds the stored activations
(~192 MiB, exceeding the weights); the backward pass consumes and frees those
activations while materializing gradients ($4N$); and the first optimizer step
allocates Adam's two moments ($8N$). [Figure: Memory in use after each stage of the first training step, for the…](#fig_bg_step-memory) draws the
four stages without the 16 MiB input batch. From step two onward, memory rises
and falls within every step: the forward pass stores the activations on top of
the weights and Adam's moments, and the backward pass replaces them with
gradients. The peak is at most the static $16N$ plus the activations. It is
lower, by up to $4N$, when the loop frees the old gradients before the next
forward pass.
Shrinking the minibatch size is the quickest lever when activations push memory
over the edge, since it cuts activation footprint without altering the
architecture. By contrast, if memory climbs steadily *from step to step*, look
for a leak keeping old computation graphs alive, the classic culprit being
appending raw loss tensors to a Python list without detaching them first.

`optimizer.zero_grad()` frees the gradients by default (`set_to_none=True`), so a loop that calls it before the forward pass holds $12N$ bytes, not $16N$, while the activations are stored.

![Memory in use after each stage of the first training step, for the MLP of width 4096 at minibatch size 4096. The input batch is not counted. The forward pass adds the three stored activations to the weights ($4N$). The backward pass frees the activations and leaves the gradients ($4N$). The optimizer step adds Adam's two moments ($8N$).](img/bg-step-memory.svg)

<a id="fig_bg_step-memory" name="fig_bg_step-memory"></a>

#### Activation Checkpointing <a id="subsec_activation_checkpointing" name="subsec_activation_checkpointing"></a>

There is a second, architectural lever for activation memory. Standard
backpropagation stores every layer's intermediate output only to read it once on
the backward sweep. *Activation checkpointing* (also called *gradient
checkpointing* or *rematerialization*, (Chen et al., 2016)) discards
most intermediate activations during the forward pass, retaining only the inputs
at the boundaries of chosen segments, and recomputes each segment's internal
activations on the fly during the backward pass. (Despite the shared word, this
in-memory technique is unrelated to the disk checkpoints of
[Section 5.6](#sec_read_write).)

Partitioning $K$ uniform layers into segments of $s$ layers stores only $K/s$
segment boundaries plus $s$ live activations inside the active segment (about
$K/s + s$ tensors instead of $K$). Choosing $s = \sqrt{K}$ drops peak activation
memory from $O(K)$ down to $O(\sqrt{K})$. The trade-off is one extra forward
pass per segment during backpropagation ([Figure: (a) Standard backpropagation stores the activations of every layer](#fig_bg_activation_checkpoint)).
Since a linear layer's backward pass computes two matrix products (input
gradient and weight gradient) while its forward pass computes one, adding an
extra forward pass increases total step compute from roughly 3 forward-pass
equivalents to 4: about a 33% rough upper bound, depending on hardware and layer
mix.

![(a) Standard backpropagation stores the activations of every layer. (b) Checkpointing stores only the inputs of the segments (filled) and recomputes the activations inside each segment (open) during the backward pass. With $K$ layers in segments of $\sqrt{K}$ layers, stored activations fall from $O(K)$ to $O(\sqrt{K})$ at the cost of one extra forward pass.](img/bg-activation-checkpoint.svg)

<a id="fig_bg_activation_checkpoint" name="fig_bg_activation_checkpoint"></a>

Activation checkpointing shines on deep stacks of identical blocks, such as our
residual MLP ([Section 5.1](#sec_model_construction)) and modern transformers. Below
we define `ResidualBlock` with $\mathcal{N}(0, 0.01^2)$ weights and zero biases,
along with a `run_stack` helper that groups blocks into
segments with optional checkpointing.

<a id="gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-1" name="gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-1"></a>

```python
class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(num_hiddens, num_hiddens), nn.ReLU(),
            nn.Linear(num_hiddens, num_hiddens))
        for layer in self.body[0], self.body[2]:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, X):
        return X + self.body(X)

def run_stack(blocks, X, use_checkpoint=False, segment_size=4):
    for start in range(0, len(blocks), segment_size):
        stop = min(start + segment_size, len(blocks))
        # Bind this segment's range now: the backward pass calls segment
        # again after the loop has moved on
        def segment(X, start=start, stop=stop):
            for i in range(start, stop):
                X = blocks[i](X)
            return X
        X = checkpoint(segment, X, use_reentrant=False) \
            if use_checkpoint else segment(X)
    return X
```

`torch.utils.checkpoint.checkpoint(segment, X, use_reentrant=False)` discards intermediate activations inside `segment`, saves and restores RNG state (keeping dropout consistent), and reruns `segment` during `backward()`.
First, a sanity check: recomputing activations must never alter the math. We
verify on an eight-block stack split into two checkpointed segments that all
gradients match standard backpropagation.

<a id="gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-2" name="gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-2"></a>

```python
blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(8)])
X = torch.randn(32, 64)

def stack_grads(use_checkpoint):
    blocks.zero_grad(set_to_none=True)
    run_stack(blocks, X, use_checkpoint).sum().backward()
    return [p.grad.clone() for p in blocks.parameters()]

for g, g_ckpt in zip(stack_grads(False), stack_grads(True)):
    assert torch.allclose(g, g_ckpt)
print('checkpointed gradients match the ordinary ones')
```

That correctness check runs anywhere; to measure the memory–compute trade-off,
we move to a GPU with a deeper stack of 16 blocks (width 1024, batch size 8192)
grouped into four-block segments, reporting both *step memory* (peak memory
beyond parameters and inputs) and wall-clock time via `Benchmark`.

<a id="gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-3" name="gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-3"></a>

```python
if torch.cuda.is_available():
    blocks = nn.Sequential(*[ResidualBlock(1024) for _ in range(16)]).to(gpu())
    X = torch.randn(8192, 1024, device=gpu())
    def step(use_checkpoint):
        blocks.zero_grad(set_to_none=True)
        run_stack(blocks, X, use_checkpoint).sum().backward()
    for use_checkpoint in (False, True):
        timing = Benchmark(lambda: step(use_checkpoint))
        blocks.zero_grad(set_to_none=True)  # Gradients count as step memory
        peak = peak_memory(step, use_checkpoint)
        print(f'checkpointing={use_checkpoint!s:5}  step memory '
              f'{peak / 2**20:5.0f} MiB, {timing.time * 1e3:5.1f} ms per step')
else:
    print('No CUDA device: the peak-memory comparison needs a GPU.')
```

Without checkpointing, the backward pass holds activations for all 16 blocks at
once; grouping into four-block segments keeps only four segment boundaries plus
one active segment, cutting step memory from roughly 1.1 GiB down to 0.4–0.5 GiB
for roughly a quarter more compute time (within our back-of-the-envelope
33% bound). That favorable exchange makes activation checkpointing standard
practice when training large transformers and deep vision models.

### Device-Aware Trainer <a id="subsec_device_aware_trainer" name="subsec_device_aware_trainer"></a>

Now we can finally wire `num_gpus` into `d2l.Trainer`. Putting our rules into
practice takes just two steps: place the model parameters on the target device
before training begins, and move each minibatch to that device at the start of
every step.

<a id="gpus-devices-memory-the-trainer-now-with-devices-1" name="gpus-devices-memory-the-trainer-now-with-devices-1"></a>

```python
@d2l.add_to_class(d2l.Trainer)  #@save
def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
    self.save_hyperparameters()
    self.gpus = [d2l.gpu(i) for i in range(min(num_gpus, d2l.num_gpus()))]
    self.board = d2l.ProgressBoard(xlabel='epoch', ylabel='loss')

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    if self.gpus:
        batch = [d2l.to(a, self.gpus[0]) for a in batch]
    return batch

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_model(self, model):
    self.model = model
    if self.gpus:
        model.to(self.gpus[0])
        # Pick convolution algorithms by timing, unless determinism is wanted
        torch.backends.cudnn.benchmark = not (
            torch.are_deterministic_algorithms_enabled()
            or torch.backends.cudnn.deterministic)
    # Lazy parameters get their shapes from a dry pass on the device, then
    # the model's weight_init, if it has one, before the optimizer exists
    if any(isinstance(p, nn.parameter.UninitializedParameter)
           for p in model.parameters()):
        loader = (self.train_dataloader if self.train_dataloader is not None
                  else self.val_dataloader)  # `evaluate` has no training data
        batch = self.prepare_batch(next(iter(loader)))
        model.apply_init(batch[:-1], getattr(model, 'weight_init', None))
```

Using `min(num_gpus, d2l.num_gpus())` treats `num_gpus` as an upper bound rather
than a hard requirement: on CPU-only machines, `self.gpus` is empty and training
runs seamlessly on the CPU, the exact fallback behind every `Trainer(num_gpus=1)`
call throughout the rest of the book.

How much faster does a GPU actually train a small model? While our
$4096 \times 4096$ matrix product sped up by roughly $100\times$ or more, an end-to-end
training loop includes data loading, Python dispatch, and smaller layers. Below we
measure a Fashion-MNIST classifier built from two 256-wide residual blocks
([Activation Checkpointing](#subsec_activation_checkpointing)) with $\mathcal{N}(0, 0.01^2)$
weights and zero biases.

<a id="gpus-devices-memory-the-trainer-now-with-devices-2" name="gpus-devices-memory-the-trainer-now-with-devices-2"></a>

```python
class ResMLPClassifier(d2l.Classifier):
    def __init__(self, num_hiddens=256, num_blocks=2, lr=0.1):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, num_hiddens), nn.ReLU(),
            *[ResidualBlock(num_hiddens) for _ in range(num_blocks)],
            nn.Linear(num_hiddens, 10))
        for layer in self.net[1], self.net[-1]:  # The blocks set their own
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
```

We compare one post-warmup epoch on Fashion-MNIST with `num_gpus=0` versus
`num_gpus=1`:

<a id="gpus-devices-memory-the-trainer-now-with-devices-4" name="gpus-devices-memory-the-trainer-now-with-devices-4"></a>

```python
data = d2l.FashionMNIST(batch_size=256)

def epoch_time(num_gpus):
    model = ResMLPClassifier()
    trainer = d2l.Trainer(max_epochs=1, num_gpus=num_gpus)
    trainer.board.display = False
    trainer.fit(model, data)  # The first epoch warms up
    return Benchmark(trainer.fit_epoch, warmup=0, repeats=1).time

for gpus in (0, 1):
    print(f'num_gpus={gpus}: {epoch_time(num_gpus=gpus):.1f} sec per epoch')
```

The speedup is a useful reality check: on this tiny Fashion-MNIST network, a GPU
epoch runs at most a few times faster than CPU, nowhere near the $100\times$ gain
on $4096 \times 4096$ matrix multiplies. Here the largest matrix is only
$784 \times 256$, leaving the GPU vastly underutilized while data loading and
kernel-launch overhead dominate the clock. GPUs pay off once large
convolutions, attention heads, and wide linear layers dominate the workload, as
they do starting in the next chapter.

From a memory perspective, this small SGD model fits comfortably with gigabytes
to spare. Return to our 8-billion-parameter model, however: shrinking batch size
and enabling activation checkpointing tame activation memory, yet the 128 GB
static floor of fp32 weights, gradients, and Adam moments remains untouched, and
remember that `Trainer` cannot warn you ahead of time before hitting OOM.
Back-of-the-envelope memory budgeting remains essential, and scaling past a
single device's memory brings us to multi-GPU parallelism in
[Chapter 13](19_chapter_computational-performance.md#chap_performance).

### Summary <a id="summary-7" name="summary-7"></a>

Every tensor and model parameter resides on a specific device, and every
operation requires its operands on the same device. Because host–device
transfers are far slower than GPU compute, place models once upfront, transfer
batches at step boundaries, and keep inner loops on-device. GPUs execute
asynchronously from a command queue, meaning Python stalls only at
synchronization points (such as converting a scalar to a Python float, or NumPy
conversions) and reliable
benchmarks require warm-up, explicit synchronization, and repeated trials.
Training memory consists of static model/optimizer state plus batch-dependent
activations; activation checkpointing cuts activation memory from $O(K)$ to
$O(\sqrt{K})$ at the cost of roughly one extra forward pass. Finally, our
device-aware `Trainer` automates single-GPU placement while falling back cleanly
to CPU when no GPU is present.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. [code] **Peak memory.** Take a four-layer MLP with widths 1024, 4096,
   4096, 4096 and 10 outputs, trained with Adam, as
   in [Memory During Training](#subsec_memory_during_training). Using the accounting of that
   subsection, predict the peak memory of one training step at batch sizes
   64, 256, and 1024, counting weights, gradients, optimizer state, and the
   activations the backward pass keeps. Then measure the peak on a GPU.
   Where does the prediction break down, and what did it omit?

2. **Checkpointing arithmetic.** Work out the schedule of
   [Figure: (a) Standard backpropagation stores the activations of every layer](#fig_bg_activation_checkpoint) on paper for a stack of sixteen
   `ResidualBlock`s of width 1024 at batch size 8192.
    1. Name the arrays inside one block that the backward pass must keep,
       and count their entries.
    1. Compute the activation memory held at the peak of the backward pass
       without checkpointing and with segments of one, two, four, and eight
       blocks. State how much forward computation each schedule repeats.
    1. Which segment size would you choose here, and how does it relate to
       the rule of segments of about $\sqrt{K}$ layers in
       [Activation Checkpointing](#subsec_activation_checkpointing)?

3. [code] **Asynchronous dispatch.** ● Use the timing rules of
   [The Execution Queue](#subsec_async_dispatch) for both parts.
    1. For $n$ from 256 to 8192, time a round trip of an $n \times n$
       matrix from CPU to GPU and back, and time one $n \times n$ matrix
       product on the device. Find the $n$ at which the two times are
       equal, extrapolating from how each time grows with $n$ if they do
       not cross in this range. Predict this crossover from your GPU's
       published host-to-device bandwidth and matrix-product throughput,
       and explain any gap between prediction and measurement.
    1. If you have two GPUs, time 1000 matrix products of two
       $4096 \times 4096$ matrices executed on one GPU, then 500 on each of
       two GPUs issued from the same loop. Measure the scaling, explain how
       asynchronous dispatch lets Python issue work to both devices, and
       identify sources of deviation from linear scaling. Guard the
       experiment with `num_gpus() >= 2`.

4. [code] **Synchronization points.** ● Consider the training run of
   `ResMLPClassifier` in [Device-Aware Trainer](#subsec_device_aware_trainer) on a GPU.
    1. List every synchronization point in one training step, reading
       `Trainer.fit_epoch`, `Trainer.prepare_batch`, and `Averager` as
       well as the model code. Classify each as unavoidable for a correct
       loop or as an avoidable instrumentation artifact, and justify each
       classification.
    1. Suppose the loop reads the loss into a Python float after every
       step. Predict from your list how much this readout slows down the
       default `ResMLPClassifier` and
       `ResMLPClassifier(num_hiddens=2048, num_blocks=8)`. Then time one
       epoch of each model with and without the readout, and explain the
       four timings.

    *Adapted from the PyTorch documentation
    [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html).*

[Discussions](https://d2l.discourse.group/t/36758)

## Reproducibility and Inspection <a id="sec_repro" name="sec_repro"></a>

Suppose you tweak a single line in a training script and validation accuracy on
Fashion-MNIST edges up by 0.3 percentage points. Before celebrating, you need to
know how much two runs of the *unchanged* script vary on their own. In
[The Spread across Seeds](#subsec_seed_spread), we run softmax regression five times differing only
in their random seed and watch final accuracies span one to four percentage
points simply from different initial weights and batch shuffling, swamping a 0.3
point gain completely.

Debugging a crashing training run presents the mirror-image problem: if the loss
explodes to NaN after hours of training, we want to reproduce the exact sequence
of steps leading up to the crash and then peer inside the running network to
pinpoint which layer emitted the first non-finite value.

This section addresses both halves together. First, we make runs repeatable by
controlling pseudorandom number generators—global seeds, private generator
objects, and multi-worker data loaders—and then tackle the trickier GPU wrinkle:
floating-point non-associativity under parallel atomic reductions. Second, we
inspect live models without modifying their code using *hooks* (and their
framework equivalents) to log activation scales, catch the first NaN layer, and
monitor gradient norms. Both halves reinforce each other: internal diagnostics
are only comparable across two code versions when nothing else changes between
runs. On a first pass, feel free to skim the subsections on generator objects
and data-loader workers, revisiting them once your data pipelines perform random
augmentations.

<a id="reproducibility-inspection-reproducibility-and-inspection" name="reproducibility-inspection-reproducibility-and-inspection"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="reproducibility-inspection-reproducibility-and-inspection-1" name="reproducibility-inspection-reproducibility-and-inspection-1"></a>

```python
from torch.utils.data import DataLoader, Dataset
```

### Seeds and Random Number Generators <a id="subsec_seeds_randomness" name="subsec_seeds_randomness"></a>

Randomness sneaks into a training pipeline from far more places than most
practitioners realize: weight initialization ([Section 5.3](#sec_init_param)), dropout
masks at every step, epoch-by-epoch minibatch shuffling, random data
augmentations (crops, flips, color jitter), and parallel data-loader worker
processes. Every random number comes from a *pseudorandom number generator*
(PRNG), a deterministic algorithm whose entire sequence is determined by its
initial *seed*. Seeding every generator the pipeline touches therefore locks
down every random draw.

#### Global Seeds <a id="global-seeds" name="global-seeds"></a>

Deep learning frameworks either pull random numbers from a shared global
generator or require passing generator state explicitly as an argument. Below we
demonstrate seeding on a small five-step training loop where weights and
synthetic inputs all come from one seeded source.

`torch.manual_seed(k)` seeds the framework's global CPU and GPU generators (note that Python's `random` and NumPy's `np.random` must be seeded separately if used).
<a id="reproducibility-inspection-seeds-and-randomness" name="reproducibility-inspection-seeds-and-randomness"></a>

```python
def train_once(seed):
    torch.manual_seed(seed)  # seeds the CPU and every GPU
    net = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    X, y = torch.randn(128, 20), torch.randn(128, 1)
    for _ in range(5):
        opt.zero_grad()
        loss = ((net(X) - y) ** 2).mean()
        loss.backward()
        opt.step()
    return loss.item(), net[0].weight.detach().clone()

loss_a, w_a = train_once(seed=0)
loss_b, w_b = train_once(seed=0)
loss_c, _ = train_once(seed=1)
print('same seed, identical loss and weights:',
      loss_a == loss_b, torch.equal(w_a, w_b))
print('different seed:', loss_a, 'vs', loss_c)
```

Both runs with `seed=0` match *bit for bit* (every weight and the final loss are
identical) because identical initial weights, data, and deterministic arithmetic
produce identical gradients (we examine operation order in
[Deterministic Arithmetic](#subsec_deterministic_arithmetic)). Changing the seed to `1` yields a
distinct trajectory and loss.

#### Generator Objects <a id="generator-objects" name="generator-objects"></a>

Relying on a single global PRNG couples every piece of code that draws from it:
adding a single extra layer or a temporary random print during debugging shifts
the entire downstream stream, silently altering train/validation splits, weight
initializations, and dropout masks all at once. A private *generator object*
isolates a stream behind its own seed so unrelated draws elsewhere can never
perturb it.

`torch.Generator().manual_seed(42)` creates an isolated PRNG stream unaffected by global draws:
<a id="reproducibility-inspection-generator-objects" name="reproducibility-inspection-generator-objects"></a>

```python
g = torch.Generator().manual_seed(42)
split = torch.randperm(10, generator=g)
_ = torch.randn(1000)  # unrelated draws from the global generator
split_again = torch.randperm(10, generator=g.manual_seed(42))
print(torch.equal(split, split_again), split)
```

#### Data Loader Workers <a id="data-loader-workers" name="data-loader-workers"></a>

When data loaders prepare minibatches in parallel *worker* processes, random
data augmentation introduces two silent failure modes. If workers are spawned via
OS `fork` as clones of the main process without re-seeding, every worker
inherits the exact same generator state and generates identical "random"
augmentations. Conversely, if each worker initializes from OS entropy, no two
runs will ever match.

`DataLoader` seeds each worker's PyTorch, `random`, and global NumPy RNGs from `base_seed + worker_id`, but a private `np.random.default_rng()` attribute on the `Dataset` is cloned identically across forked workers unless re-seeded via `worker_init_fn` using `torch.utils.data.get_worker_info().seed`:
<a id="reproducibility-inspection-dataloader-workers-2" name="reproducibility-inspection-dataloader-workers-2"></a>

```python
class NoisyData(Dataset):
    """Eight examples whose values are random draws, as in augmentation."""
    def __init__(self):
        self.rng = np.random.default_rng()  # the dataset's own generator

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return self.rng.random()

def seed_worker(worker_id):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed)  # this worker's seed

for init_fn in (None, seed_worker):
    loader = DataLoader(NoisyData(), batch_size=4, num_workers=2,
                        worker_init_fn=init_fn,
                        multiprocessing_context='fork',  # copies of this one
                        generator=torch.Generator().manual_seed(0))
    print([[round(x, 3) for x in batch.tolist()] for batch in loader])
```

Without per-worker or per-example re-seeding, both workers output identical "random" numbers in the first line; proper seeding gives distinct, reproducible draws in the second line.
#### Randomness as a Value <a id="randomness-as-a-value" name="randomness-as-a-value"></a>

Every worker bug above stems from hidden mutable generator state being copied or
shared implicitly behind the scenes. Functional random APIs eliminate hidden
state by treating randomness as an explicit value: every random call takes a key, calling it twice
with the same key returns identical numbers, and independent streams come from
explicitly splitting keys. While you can still reuse a key accidentally, the
reuse is right there in the code. The price is plumbing keys through every
stochastic function. A global seed is simply the implicit shorthand for that
same contract, and private generator objects recover explicit isolation wherever
needed.

#### The Spread across Seeds <a id="subsec_seed_spread" name="subsec_seed_spread"></a>

Now we measure the seed-to-seed variance mentioned at the start of the
section. Below we train softmax regression ([Concise Implementation](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax_concise)) on
Fashion-MNIST for three epochs on a GPU across five seeds (0 through 4), seeding
every generator involved and returning each run's final validation accuracy and
weights.

<a id="reproducibility-inspection-seed-spread-1" name="reproducibility-inspection-seed-spread-1"></a>

```python
def train_classifier(seed, data):
    torch.manual_seed(seed)  # initialization and shuffle order
    model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
    trainer = d2l.Trainer(max_epochs=3, num_gpus=1)
    trainer.board.display = False
    trainer.fit(model, data)
    return trainer.history['val_acc'][-1], model.net[1].weight.detach().cpu()

data = d2l.FashionMNIST(batch_size=256)
runs = [train_classifier(seed, data) for seed in range(5)]
accs = 100 * np.array([acc for acc, _ in runs])
print('validation accuracy (%):', ' '.join(f'{a:.1f}' for a in accs))
print(f'mean {accs.mean():.1f}, max - min {np.ptp(accs):.1f} points')
```

Even though all five runs execute identical code and hyperparameters, their
final accuracies spread by one to four percentage points around 81%, confirming
that a 0.3-point jump from a single run is pure noise. Sound empirical
comparisons always report the mean and spread across multiple seeds.

To verify that seed choice alone drove those differences, we rerun `seed=0`
and compare both accuracy and every weight against the first run:

<a id="reproducibility-inspection-seed-spread-2" name="reproducibility-inspection-seed-spread-2"></a>

```python
acc, w = train_classifier(0, data)
print('same accuracy:', acc == runs[0][0],
      '| same weights:', torch.equal(w, runs[0][1]),
      f'| largest difference {(w - runs[0][1]).abs().max().item():.2g}')
```

The rerun matches the first run's validation accuracy identically. Whether every
single weight matches down to the last bit depends on whether the GPU sums
floating-point numbers in a fixed order, something seeds alone do not control
([Deterministic Arithmetic](#subsec_deterministic_arithmetic)).

### Deterministic Arithmetic <a id="subsec_deterministic_arithmetic" name="subsec_deterministic_arithmetic"></a>

Seeding fixes *which* random numbers a run draws, not *how* floating-point
arithmetic combines them. Because every floating-point addition rounds to the
nearest representable value, floating-point addition is *not* associative:
changing summation order can change the result.

Three float32 numbers make the effect unmistakable. Near $10^8$, adjacent
float32 numbers lie 8 apart ([Section 5.5](#sec_numerics)), so $-10^8 + 1$ rounds
right back to $-10^8$:

<a id="reproducibility-inspection-determinism-and-its-price-1" name="reproducibility-inspection-determinism-and-its-price-1"></a>

```python
a, b, c = [torch.tensor(v, dtype=torch.float32) for v in (1e8, -1e8, 1.0)]
print(float((a + b) + c), float(a + (b + c)))  # same numbers, regrouped
```

Simply shifting parentheses changes the answer from `1.0` to `0.0`. In long
reductions the discrepancy is subtler but pervasive: summing a million floats
forward versus backward routinely differs in the lowest bits.

On a CPU with a fixed thread count, reduction order usually stays constant, so
seeded runs repeat cleanly. On a GPU, thousands of threads race in parallel, and
several fast kernels (including embedding gradients, scatter-adds, certain
convolution backward passes, and reductions) accumulate partial results via
*atomic additions* that land in whatever order threads finish. Two identically
seeded runs on the same GPU can therefore diverge in their lowest bits, which
chaotic gradient steps eventually amplify into visibly distinct loss curves.
Every framework provides a determinism mode (or alternative kernel) that forces
a fixed summation order, typically at some speed cost. Below we observe this directly
on a GPU *scatter-add* summing one million random numbers into ten bins twice in
a row.

`torch.use_deterministic_algorithms(True)` switches operations like `index_add_` to deterministic kernels (or raises a `RuntimeError` if none exists):
<a id="reproducibility-inspection-determinism-and-its-price-2" name="reproducibility-inspection-determinism-and-its-price-2"></a>

```python
if torch.cuda.is_available():
    src = torch.randn(2**20, device='cuda')  # a million numbers
    idx = torch.randint(0, 10, (2**20,), device='cuda')  # their bins
    for deterministic in (False, True):
        torch.use_deterministic_algorithms(deterministic)
        a, b = [torch.zeros(10, device='cuda').index_add_(0, idx, src)
                for _ in range(2)]
        print(f'deterministic {deterministic!s:5}: bitwise equal '
              f'{torch.equal(a, b)}, largest difference '
              f'{(a - b).abs().max().item():.2g}')
    torch.use_deterministic_algorithms(False)
else:
    print('no GPU: on a CPU this sum adds in a fixed order')
```

Without determinism enabled, two consecutive scatter-adds on the exact same GPU
data differ by a few thousandths on sums of a few hundred; with a deterministic
kernel, both calls match bit for bit.

Remember the proper scope of bitwise reproducibility: it holds only on a single
machine, software stack, and hardware configuration; no framework promises
identical bits across library upgrades, different GPU architectures, or CPU vs.
GPU. Bitwise determinism is an invaluable *debugging* tool for bisecting the
exact step where two runs diverge. Scientific reproducibility is both looser and
stronger: any genuine improvement ("this architectural change improves
accuracy") must hold robustly across multiple seeds, reported as mean and spread
just as in [The Spread across Seeds](#subsec_seed_spread) (~81%, spanning 1–4 points). As with
16-bit formats ([Section 5.5](#sec_numerics)), any claim that flips under a new seed
or last-bit rounding needs stronger evidence.

### Model Inspection with Hooks <a id="model-inspection-with-hooks" name="model-inspection-with-hooks"></a>

Repeating a bug reliably proves it is real, not *where* inside the network it
originates. Inserting print statements into every layer's `forward` method is
clumsy, and impractical for third-party library models whose source code you do
not want to fork. A *hook* solves this cleanly: it is a callback registered from
outside the model that the framework invokes automatically before or after a
layer executes.

`module.register_forward_hook(f)` runs `f(module, inputs, output)` inside `__call__` after `forward` (and returning a new tensor replaces the output).
![The `__call__` wrapper as a pipeline: input flows through pre-hooks, then forward, then hooks, to the output, with the two hook stages dashed and orange against forward's solid blue, and a side arrow from the hooks stage to an observer that can capture, check, or modify.](img/bg-hooks.svg)

<a id="fig_bg_hooks" name="fig_bg_hooks"></a>

For our inspection examples, we build an eight-block residual stack of width 64
between a 20-input layer and a 10-output head ([Section 5.1](#sec_model_construction)),
each block computing $\mathbf{h} = \mathbf{x} + \textrm{body}(\mathbf{x})$ with
Xavier-initialized weights ([Xavier Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_xavier)) and zero biases. We
deliberately leave this network unseeded so each run draws fresh random weights,
which is why the diagnostic measurements below are cited as typical ranges.

The seeded runs above left PyTorch's global generator at a fixed state,
which would fix this model's weights too, so the cell first reseeds the
generator from the operating system's entropy with `torch.seed()`.

<a id="reproducibility-inspection-hooks-looking-inside" name="reproducibility-inspection-hooks-looking-inside"></a>

```python
torch.seed()  # a fresh seed from the operating system

class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(num_hiddens, num_hiddens),
                                  nn.ReLU(),
                                  nn.Linear(num_hiddens, num_hiddens))

    def forward(self, X):
        return X + self.body(X)

net = nn.Sequential(nn.Linear(20, 64),
                    *[ResidualBlock(64) for _ in range(8)],
                    nn.Linear(64, 10))
for m in net.modules():
    if isinstance(m, nn.Linear):  # Xavier weights, zero biases
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)
```

#### Activation Statistics <a id="subsec_activation_stats" name="subsec_activation_stats"></a>

In [Section 5.3](#sec_init_param), we manually looped through blocks to measure
activation standard deviations across depth. With hooks, we can collect the
exact same profile from an unmodified model in just a few lines on a minibatch
of 256 standard normal inputs:

<a id="reproducibility-inspection-capturing-activation-statistics" name="reproducibility-inspection-capturing-activation-statistics"></a>

```python
stats, handles = [], []

def record(module, inputs, output):
    stats.append((type(module).__name__, output.detach().std().item()))

for m in net:
    handles.append(m.register_forward_hook(record))
net(torch.randn(256, 20))
for h in handles:
    h.remove()
for name, std in stats:
    print(f'{name:15s} std {std:.2f}')
```

Activation standard deviations climb steadily with depth, from roughly 0.7 right
after the input layer to around 3–4.5 after the eighth block, matching theory
closely. Xavier initialization gives the $20 \to 64$ input layer weight variance
$2/84$, yielding output variance $20 \cdot 2/84 \approx 0.48$ (standard
deviation 0.69). Each residual block then adds an approximately uncorrelated
body output whose variance is half its input variance (the first linear layer
preserves variance, ReLU halves the mean square, and the second linear layer
preserves it), multiplying total variance by $1.5$ (and standard deviation by
$\sqrt{1.5} \approx 1.22$) at every block. Across eight blocks,
$0.69 \times 1.5^4 \approx 3.5$, right in the middle of our measurements. This
is the exact variance-growth analysis of [Section 5.3](#sec_init_param) (with factor
$1.5$ here instead of $2$ under He initialization), underscoring why deep
residual branches benefit from scaled-down output projections.

Two rules keep hooks leak-free: always `.detach()` any tensor stored inside a hook (otherwise the entire autograd graph stays alive in memory across steps), and always remove the hook handle (`h.remove()`) once inspection is done.
#### A NaN Finder <a id="subsec_nan_finder" name="subsec_nan_finder"></a>

When a training loss suddenly turns NaN at step 40,000, your first diagnostic
question is *which layer emitted the first non-finite value?* Attaching a
finiteness hook to every leaf layer pinpoints the culprit in a single forward
pass, because hooks execute in forward execution order. To test our detector, we
deliberately inject a NaN into one weight of the third residual block (index 3):

<a id="reproducibility-inspection-a-nan-finder" name="reproducibility-inspection-a-nan-finder"></a>

```python
def make_finite_check(name):
    def check(module, inputs, output):
        if not torch.isfinite(output).all():
            raise RuntimeError(f'first non-finite output in {name}')
    return check

handles = [m.register_forward_hook(make_finite_check(name))
           for name, m in net.named_modules()
           if len(list(m.children())) == 0]  # leaf modules only
saved = net[3].body[0].weight[0, 0].item()
with torch.no_grad():
    net[3].body[0].weight[0, 0] = float('nan')  # break one layer
try:
    net(torch.randn(2, 20))
except RuntimeError as e:
    print(e)
for h in handles:
    h.remove()
with torch.no_grad():
    net[3].body[0].weight[0, 0] = saved  # restore the weight
```

The hook immediately identifies the corrupted layer in block 3 without adding a
single print statement inside the layer classes.
Of course, catching a planted NaN is the clean demo case; in a real training
crash, the finder points you to the first *symptom*, while the underlying cause
(such as runaway activation growth culminating in overflow) may begin several
layers earlier.

#### Gradient Inspection <a id="gradient-inspection" name="gradient-inspection"></a>

We can monitor the backward pass with the same precision. Since forward
activations grew across our eight residual blocks, do gradients grow in reverse?
Using the mean squared output on 256 standard normal inputs as our loss, we log
the gradient norm at each residual block's output alongside the weight and bias
gradient norms of the first linear layer in block 3.

`module.register_full_backward_hook(f)` invokes `f(module, grad_input, grad_output)` during `backward()` (firing in reverse topological order, from last block to first):
<a id="reproducibility-inspection-backward-hooks-and-beyond" name="reproducibility-inspection-backward-hooks-and-beyond"></a>

```python
X = torch.randn(256, 20)
grad_norms, handles = [], []
def record(module, grad_input, grad_output):
    grad_norms.append(grad_output[0].norm().item())  # store a number
for block in net[1:-1]:
    handles.append(block.register_full_backward_hook(record))
net.zero_grad()
(net(X) ** 2).mean().backward()
for h in handles:
    h.remove()
# The hooks fire in backward order, last block first
print('block output gradients:',
      ' '.join(f'{g:.3g}' for g in reversed(grad_norms)))
layer = net[3].body[0]  # block 3, first layer
print(f'weight {layer.weight.grad.norm().item():.3g}, '
      f'bias {layer.bias.grad.norm().item():.3g}')
```

Reading backward from the eighth block to the first, the output gradient norm
grows by roughly $1.2\times$ to $1.4\times$ per block (five- to sixfold across
the stack), mirroring the forward $1.22\times$ growth for the exact same reason:
on the backward pass, each residual block adds the branch gradient back onto the
skip-connection gradient. Isolated parameter gradient norms mean little on their
own, but comparing them across depth or tracking them across training steps
reveals vanishing or exploding dynamics immediately (see the exercises).

Remember what these debugging tools do and do not solve: they cannot force two
different machines to match bit for bit, nor can a single run settle whether an
experimental gain is real (for that, compare distributions across multiple seeds).
Yet combined with resumable checkpoints ([Section 5.6](#sec_read_write)), you now have
every piece needed to replay a failing job right up to the crash and attach a
diagnostic hook to isolate the exact layer at fault.

The 8-billion-parameter language model that opened this chapter has not shrunk
(it still weighs 32 GB in fp32), but nothing about how frameworks handle it is a black
box anymore. Constructing architectures from configs, auditing parameters and
buffers, initializing deep stacks, building custom layers and gradients, training
in mixed precision, saving crash-safe checkpoints, managing GPU memory, and
inspecting live runs all operate over the exact same tree of modules. Equipped
with this engineering toolkit, we are ready to move on to architectures built
around the structure of real-world data, starting with convolutional neural
networks in [Chapter 6](11_chapter_convolutional-neural-networks.md#chap_cnn).

### Summary <a id="summary-8" name="summary-8"></a>

Every random choice in training (initialization, shuffling, dropout, and data
augmentation) traces back to pseudorandom number generators controlled by seeds,
with private generator objects or explicit keys preventing unrelated code from
perturbing a stream. Because floating-point addition is non-associative and
parallel GPU atomic operations sum in arbitrary thread order, bit-for-bit
repeatability also requires deterministic kernels and holds only on one machine
and software stack, making bitwise determinism a debugging tool while scientific
conclusions must hold across multiple seeds. Finally, forward and backward
hooks (and their framework equivalents) let us inspect activation scales,
gradient norms, and first-occurrence NaNs inside unmodified models.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. [code] **Residual variance budget.** Let $\mathbf{x}_k$,
   $\mathbf{b}_k$ and $\mathbf{h}_k$ denote the input, body output and
   output of block $k$, with each variance taken over all entries. On one
   batch, record for every `ResidualBlock` the variance of $\mathbf{x}_k$
   with `register_forward_pre_hook` (the pre-hook receives the argument
   tuple, so unpack it), of $\mathbf{h}_k$ with a forward hook on the
   block, and of $\mathbf{b}_k$ with a forward hook on its `body`. The
   standard deviations in the table of [Activation Statistics](#subsec_activation_stats)
   grow because each block adds its body's output to the stream. Measure
   how closely

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   holds for every block, and name the term this equation omits.
2. [code] **Seeds and data loading.** ● Extend `train_once` to load its
   data through a `DataLoader` with `shuffle=True` and `num_workers=4`,
   keeping the single `torch.manual_seed(seed)` call at its top. The
   dataset adds noise to each example inside `__getitem__`, drawn from an
   `np.random.default_rng()` object created in the dataset's constructor.
   Run the code as a standalone script, because worker processes started
   with `spawn`, the default on macOS and Windows, cannot import a dataset
   class defined in a notebook.
    1. Predict whether two runs with the same seed agree on the shuffle
       order and on the noise, and whether the four workers draw the same
       noise. Justify each prediction from where that randomness is drawn,
       then verify all three.
    1. Add the `seed_worker` of this section and a seeded `generator` to
       the loader, and verify that two runs now agree and that the workers
       draw different noise. Does an example receive the same noise in
       the second epoch as in the first? Explain the answer from when the
       loader draws its base seed and calls the initializer.

    *Adapted from the PyTorch documentation
    [Multi-process data loading](https://docs.pytorch.org/docs/stable/data.html#randomness-in-multi-process-data-loading).*
3. [code] **Divergence monitor.** ● Turn the finiteness check of
   [A NaN Finder](#subsec_nan_finder) into a per-step training monitor. Rebuild
   `net` and train it with SGD at learning rate 1 on the mean squared
   error between its output and standard normal targets, using one fixed
   batch of 256 standard normal inputs. Report the first step at which a
   layer's output is non-finite, and the first such layer by depth. Check
   the loss at every step as well, and report whether it becomes
   non-finite before any layer output does.
4. <a id="ex_reproducibility-inspection-gradient-norms" name="ex_reproducibility-inspection-gradient-norms"></a>[code] **Gradient norms.** ● Rebuild `net`, multiply the weight of
   every linear layer inside its residual blocks by 3, and use the mean
   squared output on a fixed batch as the loss.
    1. Record the norm of each block's output gradient as in this
       section. After the backward pass, compute each block's
       parameter-gradient norm, and plot both families against depth.
    1. Express the gradient of a linear layer's weight through the layer's
       input and its output gradient. Use this expression to explain why
       the two depth profiles differ, and state which family to monitor for
       an exploding backward signal.

[Discussions](https://d2l.discourse.group/t/36759)
