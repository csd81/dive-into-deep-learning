# Tools for Deep Learning <a id="chap_appendix_tools" name="chap_appendix_tools"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Notebooks](#sec_interactive_development)
  - [The Notebook Execution Model](#the-notebook-execution-model)
    - [The Document and the Kernel](#the-document-and-the-kernel)
    - [Restart and Run All](#restart-and-run-all)
  - [Running the Book Locally](#running-the-book-locally)
    - [Setting Up](#setting-up)
    - [A Quick Sanity Check](#a-quick-sanity-check)
  - [Working in an Editor](#working-in-an-editor)
    - [JupyterLab](#jupyterlab)
    - [VS Code](#vs-code)
    - [Debugging and Timing](#debugging-and-timing)
  - [Remote Machines](#remote-machines)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Colab and Kaggle](#sec_hosted_notebooks)
  - [Launching a Book Notebook](#launching-a-book-notebook)
  - [Colab](#colab)
    - [Free-Tier Resources](#free-tier-resources)
    - [Runtime Versions and the Command Line](#runtime-versions-and-the-command-line)
    - [Saving Work](#saving-work)
  - [Kaggle](#kaggle)
    - [Inputs, Outputs, and Versions](#inputs-outputs-and-versions)
    - [Quotas and Hardware](#quotas-and-hardware)
  - [Portable Notebooks](#portable-notebooks)
    - [Choosing a Provider](#choosing-a-provider)
    - [Setup Cells](#setup-cells)
    - [Paths and Secrets](#paths-and-secrets)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Cloud Computing](#sec_cloud_instances)
  - [The Rental Market](#the-rental-market)
    - [Three Tiers of Provider](#three-tiers-of-provider)
    - [A Dated Price Snapshot](#a-dated-price-snapshot)
    - [Cost per Completed Result](#cost-per-completed-result)
  - [Working on a Rented Machine](#working-on-a-rented-machine)
    - [Instance Setup and Checks](#instance-setup-and-checks)
    - [Disposable Instances, Durable Results](#disposable-instances-durable-results)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Hardware](#sec_hardware_buyers)
  - [Workload Requirements](#workload-requirements)
  - [Discrete GPUs for Training](#subsec_hardware-buyers-training)
    - [The RTX 5070 Ti and the Used RTX 3090](#the-rtx-5070-ti-and-the-used-rtx-3090)
    - [The RTX 5090 Workstation](#the-rtx-5090-workstation)
  - [Unified-Memory Machines for Inference](#subsec_hardware-buyers-unified)
  - [Workstation GPUs](#subsec_hardware-buyers-top-end)
  - [Sources for Current Numbers](#subsec_hardware-buyers-current)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Ecosystem](#sec_software_ecosystem)
  - [Sources of Models, Data, and Papers](#sources-of-models-data-and-papers)
    - [Models](#models)
    - [Datasets](#datasets)
    - [Papers and Code](#papers-and-code)
  - [Benchmarks and Leaderboards](#benchmarks-and-leaderboards)
  - [Information Sources](#information-sources)
  - [Managing External Artifacts](#managing-external-artifacts)
    - [Pinned Revisions](#pinned-revisions)
    - [Security and Licenses](#security-and-licenses)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Distributed Model Training](#sec_training_systems)
  - [Forms of Parallelism](#forms-of-parallelism)
    - [The Scaling Ladder](#the-scaling-ladder)
    - [Training Memory](#training-memory)
  - [Software Libraries](#software-libraries)
    - [Tools by Scale](#tools-by-scale)
  - [Fault Tolerance in Long Runs](#subsec_training_long_run)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Model Serving](#sec_model_serving)
  - [Workloads and Latency Metrics](#workloads-and-latency-metrics)
  - [Local Serving](#subsec_model-serving-local)
  - [Server Engines](#server-engines)
    - [Open-Source and NVIDIA Engines](#open-source-and-nvidia-engines)
    - [A Common Client API](#subsec_model-serving-contract)
  - [Engine Techniques](#engine-techniques)
  - [Operations](#operations)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Contributor Guide](#sec_developers_guide)
  - [The Build](#the-build)
    - [One Source, Many Artifacts](#one-source-many-artifacts)
    - [Repository Layout](#repository-layout)
  - [Git Basics](#git-basics)
  - [Coding Agents](#coding-agents)
  - [Submitting Changes](#sec_how_to_contribute)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)
- [Utility Functions and Classes](#sec_utils)
  - [Hyperparameter Utilities](#hyperparameter-utilities)
  - [Progress and Plotting](#progress-and-plotting)
  - [Reinforcement Learning Utilities](#reinforcement-learning-utilities)
  - [Feature Networks for Image Scores](#subsec_utils_feature_cnn)
  - [Training Utilities](#training-utilities)
  - [Sequence and Attention Utilities](#sequence-and-attention-utilities)
    - [Embedding Gradients for Small Vocabularies](#subsec_utils_embed)
  - [A Note on Framework Coverage](#a-note-on-framework-coverage)
- [The `d2l` API Reference](#sec_d2l)
  - [Classes](#classes)
  - [Functions](#functions)

Most readers first run this book's code on a laptop or in a browser
tab: open a notebook, run the cells, change the learning rate, and run them
again. Sooner or later something no longer fits. A model needs more memory
than the laptop has, a training run would take a week, or an open language
model downloaded for a weekend project writes three words per second. Each
of these looks like a question about which product to use. Underneath, the
same few questions recur: does the job fit in memory, what limits its speed,
and what will a finished result cost?

Products change within months, but the answers rest on a few rules that
last longer. Memory decides what can run at all, so we check that a job
fits before we make it faster. When a language model generates text, it
reads every weight it uses from memory once for each new token, so memory
bandwidth sets the speed of generation. The cheapest machine per hour does
not give the cheapest experiment if it runs the job more slowly or the job
fails partway, so we compare the cost of a completed result. And
a result that cannot be rerun from what was recorded cannot be checked or
built on, so reproducibility belongs to the workflow from the first cell.
In [Chapter 13](19_chapter_computational-performance.md#chap_performance) a program was limited by its arithmetic, by
its memory bandwidth, or by the overhead of issuing operations. These rules
apply that model to the decisions of what to run, rent, buy, and deploy.

The chapter moves from a single interactive notebook to multi-machine training and production serving. We begin with where code runs day to day: managing Jupyter kernel state and local `uv` environments so results do not depend on hidden execution history ([Section 39.1](#sec_interactive_development)), running notebooks with zero local setup on Colab and Kaggle ([Section 39.2](#sec_hosted_notebooks)), and pricing rented cloud accelerators by the total cost of a completed result ([Section 39.3](#sec_cloud_instances)). Next, we turn to hardware and external artifacts: choosing what to buy from memory capacity, bandwidth, and compute bounds ([Section 39.4](#sec_hardware_buyers)), and discovering, evaluating, pinning, and licensing pretrained models and datasets from public hubs ([Section 39.5](#sec_software_ecosystem)). Finally, we scale across machines and contributors, partitioning training across multiple accelerators ([Section 39.6](#sec_training_systems)), serving concurrent users under latency targets ([Section 39.7](#sec_model_serving)), and seeing how this book itself is built and maintained from single-source Markdown files ([Section 39.8](#sec_developers_guide)).

Prices, product names, quotas, and library versions change quickly. The
sections that quote them give the date of each quote; check them before use.

The generated utility and `d2l` API documents remain searchable HTML
reference pages. They are not part of the teaching sequence or the PDF
edition.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, from working on
one machine to training and serving at scale. All are freely accessible
online.

**Systems and scaling**

- [How to Scale Your Model — Austin et al., Google DeepMind (2025)](https://jax-ml.github.io/scaling-book/): an online book on predicting performance before measuring it, covering rooflines, TPU and GPU anatomy, parallelism, and inference arithmetic worked out with numbers for [Section 39.4](#sec_hardware_buyers), [Section 39.6](#sec_training_systems), and [Section 39.7](#sec_model_serving).
- [The Ultra-Scale Playbook — Hugging Face (2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook): a guide to training on GPU clusters, based on more than 4,000 measured runs on up to 512 GPUs; it extends [Section 39.6](#sec_training_systems) with detailed memory budgets and parallelism trade-offs.
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/): lectures on YouTube and assignments on GitHub that build a language model end to end, from tokenization through distributed training and inference; a course companion to [Section 39.6](#sec_training_systems) and [Section 39.7](#sec_model_serving).
- [GPU MODE lectures](https://github.com/gpu-mode/lectures): videos, slides, and notebooks from CUDA fundamentals through FlashAttention and quantization, for readers who want to write the kernels whose limits [Section 39.4](#sec_hardware_buyers) estimates.

**Performance thinking**

- [Making Deep Learning Go Brrrr From First Principles — Horace He (2022)](https://horace.io/brrr_intro.html): a short essay that divides a program's time into compute, memory bandwidth, and overhead, the division behind [Section 39.4](#sec_hardware_buyers).
- [Transformer Inference Arithmetic — kipply (2022)](https://kipp.ly/p/transformer-inference-arithmetic): KV-cache sizes and the bandwidth limit of decoding worked out by hand, the estimates behind [Section 39.4](#sec_hardware_buyers) and [Section 39.7](#sec_model_serving).
- [Accelerating Generative AI with PyTorch II: GPT, Fast — PyTorch team (2023)](https://pytorch.org/blog/accelerating-generative-ai-2/): accompanied by the [gpt-fast](https://github.com/meta-pytorch/gpt-fast) code; an inference speedup of almost 10× built step by step in under 1,000 lines of PyTorch, using compilation, quantization, speculative decoding, and tensor parallelism.
- [Which GPU for Deep Learning? — Tim Dettmers (2023)](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/): last updated in January 2023, so its hardware examples are dated, but its method for choosing a GPU from the workload complements [Section 39.4](#sec_hardware_buyers).

**Surveys**

- [A Survey on Efficient Inference for Large Language Models — Zhou et al. (2024)](https://arxiv.org/abs/2404.14294): a taxonomy of data-, model-, and system-level inference optimizations, with comparative experiments on representative methods; background for [Section 39.7](#sec_model_serving).
- [A Survey on Large Language Model Acceleration Based on KV Cache Management — Li et al. (2024)](https://arxiv.org/abs/2412.19442): methods for storing, compressing, and evicting the KV cache that [Section 39.7](#sec_model_serving) introduces, with a curated paper list.

**Staying current**

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) and the [llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions): release reports, quantization results, hardware measurements, and reproduction attempts; [Section 39.5](#sec_software_ecosystem) describes how to weigh such sources.
- [Pro Git — Chacon and Straub](https://git-scm.com/book/en/v2): a free book whose chapters 1–3 and 6 cover the Git and pull-request workflow that [Section 39.8](#sec_developers_guide) assumes.

## Notebooks <a id="sec_interactive_development" name="sec_interactive_development"></a>

Every section you have read so far placed code next to its prose, with the
output of each code cell printed below it. While reading, you may have wanted
to change one of those cells: try a smaller learning rate, a wider layer, or
half of the training data, and see what happens. The book is written for
this. Each section is a Jupyter notebook, a single document that holds prose,
mathematics, code, and results, and that you can edit and run one cell at a
time.

Running cells one at a time raises a question that a script never raises:
which code produced the result on the screen? A notebook remembers everything you
have run, in the order you ran it, and that order need not match the page. A
notebook can therefore show a result that nobody, its author included, can
reproduce after a restart. The remedy is to restart the notebook and run it
from the top before trusting or sharing a result.

Below we explain where a notebook keeps its state and how to check it, set up
the book's notebooks on your own machine, and work with them from an editor
and on a remote GPU. If you would rather not install anything,
[Section 39.2](#sec_hosted_notebooks) runs the same notebooks free of charge on
Colab or Kaggle. If you need more hardware than your laptop offers, see
[Section 39.3](#sec_cloud_instances).

### The Notebook Execution Model <a id="the-notebook-execution-model" name="the-notebook-execution-model"></a>

A plain Python script re-runs from the top every time, so a slow step, such as
loading and preprocessing a dataset, repeats on every experiment. A notebook
keeps a live Python process (the *kernel*) between executions: load the data
once, then iterate on the model as often as you like while the data stays in
memory. Inline plots and interleaved explanations make this execution model useful
for both teaching and research.

The same memory also outlives the code that filled it: a variable keeps its
value after you edit or delete the cell that assigned it. We therefore need to
know where this *state* lives and how long it lasts.

#### The Document and the Kernel <a id="the-document-and-the-kernel" name="the-document-and-the-kernel"></a>

A notebook has two parts. The *document* stores cells and saved
outputs: it is what you read, share, and commit. The *kernel* holds the live
state: imported modules, variables, random-number generators, open files,
compiled programs, and accelerator memory. The document orders cells top to
bottom; the kernel only knows the order in which you *executed* them.
Confusing these two orders causes many notebook bugs.

![The document orders cells top to bottom; the kernel accumulates state in execution order. Restart and run all replays document order (the only order a reader can reproduce) and exposes the mismatch.](img/tools-kernel-state.svg)

<a id="fig_tools_kernel_state" name="fig_tools_kernel_state"></a>

[Figure: The document orders cells top to bottom; the kernel accumulates state…](#fig_tools_kernel_state) shows the classic failure. During an
editing session you executed a data-loading cell first, then wrote a
model-definition cell *above* it, and everything worked because the kernel
already held `data`. The document now tells a story that never happened. A
reader who runs the cells in the order shown, or you tomorrow after a
restart, hits a `NameError`.

The execution counters (`In [3]`, `In [1]`, …) number the cell executions
since the kernel started; they are historical clues, not a dependency
graph. The following pair of cells demonstrates benign, document-ordered
state: the second cell works only because the first ran.

<a id="interactive-development-hidden-state-a" name="interactive-development-hidden-state-a"></a>

```python
import numpy as np

rng = np.random.default_rng(7)
samples = rng.normal(size=5)
```

<a id="interactive-development-hidden-state-b" name="interactive-development-hidden-state-b"></a>

```python
float(samples.mean())
```

That dependency is fine, because it follows the reading order. A cell that
depends on an assignment *below* it, or on a cell you have since deleted, is
not. Keep cells small, keep function definitions separate from experiments,
and pass data explicitly rather than mutating globals across many cells.

#### Restart and Run All <a id="restart-and-run-all" name="restart-and-run-all"></a>

**Restart kernel and run all cells** discards the kernel's accumulated state
and replays the document from a blank slate, in reading order. It catches
hidden kernel state and order dependencies before a notebook is
shared. Run it before saving, sharing, or committing a notebook.
The book's build applies the same test: it executes every notebook from top
to bottom in a fresh kernel, and the outputs on the website come from those
runs.

### Running the Book Locally <a id="running-the-book-locally" name="running-the-book-locally"></a>

#### Setting Up <a id="setting-up" name="setting-up"></a>

Numerical results and even APIs change between package versions, so the
book pins its environments. The notebook archive for each framework, described
in [Installation](02_chapter_installation.md#chap_installation), contains the notebooks, the `d2l` package, and
`uv` lock files for a CPU and a GPU environment. From the extracted directory,
create the environment once and launch JupyterLab in it:

```bash
uv venv --python 3.12
uv pip sync pylock.cpu.toml
uv run --no-sync jupyter lab
```

On Linux with an NVIDIA GPU, synchronize `pylock.gpu.toml` instead. The
`--no-sync` option keeps uv from altering the environment that the lock
selected. A clone of the [GitHub repository](https://github.com/smolix/d2l-neu)
builds its environments with `make` instead (as we will set up in
[Section 39.8](#sec_developers_guide)).

The *kernel* selected inside a notebook must belong to the environment where
the packages were installed. A Jupyter server can see many kernels; its own
Python process does not determine which one executes your notebook.

#### A Quick Sanity Check <a id="a-quick-sanity-check" name="a-quick-sanity-check"></a>

Before changing code, record a compact identity check:

<a id="interactive-development-identity" name="interactive-development-identity"></a>

```python
import os
import platform
import sys

{
    "python": sys.executable.replace(os.path.expanduser("~"), "~"),
    "version": platform.python_version(),
    "working_directory": os.path.basename(os.getcwd()),
}
```

This catches two common setup mistakes in one cell: a kernel from
the wrong environment (`sys.executable` points somewhere unexpected) and a
notebook opened from a directory where relative data paths no longer resolve.
The cell abbreviates the home directory to `~` and prints only the last
component of the working directory, so that its saved output reveals no
personal path.

### Working in an Editor <a id="working-in-an-editor" name="working-in-an-editor"></a>

#### JupyterLab <a id="jupyterlab" name="jupyterlab"></a>

[JupyterLab](https://jupyterlab.readthedocs.io/) combines a file browser,
notebook editor, terminals, a text editor, debugger support, and a view of
running kernels. The essentials are stable even as the interface evolves:

* Run a cell with `Shift+Enter`; use a terminal tab for `uv`, Git, and
  inspecting files.
* Select the kernel by environment name, then verify `sys.executable`.
* Interrupt a long computation before restarting. Restarting releases Python
  state and, normally, the accelerator memory owned by that process.
* Use **Restart Kernel and Run All Cells** before saving a result for others.
* Inspect the **Running** panel and stop kernels you no longer use: closing
  a browser tab does not stop its kernel, and an orphaned kernel
  can hold gigabytes of GPU memory.

#### VS Code <a id="vs-code" name="vs-code"></a>

[Visual Studio Code](https://code.visualstudio.com/docs/datascience/jupyter-notebooks)
edits and runs `.ipynb` files with kernel selection, a variable inspector,
cell-level debugging, and notebook-aware diffs. Open the extracted directory
as a folder, choose the interpreter of the environment created above, and
select that interpreter as the notebook kernel.

When a notebook grows into a project, VS Code can navigate definitions, run
tests, format code, and review Git diffs. Keep testable logic in `.py` modules
and use the notebook for explanation and experiment records. This
repository also includes a VS Code extension for the book's
authoring workflow (switching framework views, previewing slides, and syncing
edits back to the source), described in [Section 39.8](#sec_developers_guide).

#### Debugging and Timing <a id="debugging-and-timing" name="debugging-and-timing"></a>

An exception ends the cell but not the kernel, which keeps the traceback
along with every variable. Running `%debug` in the next cell therefore opens a
debugger in the frame where the exception was raised. Use the notebook debugger when the
kernel supports it, or move a small failing call into a module and debug it
in a terminal. Resist broad `try/except` blocks that print "failed": they
discard the exception type and location that diagnosis needs. For quick
measurements, IPython's magics are built in:

<a id="interactive-development-timing" name="interactive-development-timing"></a>

```python
values = np.arange(100_000, dtype=np.float64)
%timeit values @ values
```

One caveat when timing accelerators: GPU operations are asynchronous, so a
host-side timer may measure only the dispatch of work, not its completion.
Synchronize explicitly (or use the framework's benchmarking utilities), warm
up compiled kernels first, and record the shapes, precision, device, and
library versions alongside the number.

### Remote Machines <a id="remote-machines" name="remote-machines"></a>

Your editor, the notebook server, the kernel, and the accelerator need not
be on the same machine. A common setup runs JupyterLab next to the GPU while
you edit from a laptop.

![A local editor reaches a remote Jupyter server and kernel through an SSH tunnel; the accelerator stays attached to the remote kernel.](img/tools-remote-layers.svg)

<a id="fig_tools_remote_layers" name="fig_tools_remote_layers"></a>

Bind the remote server to loopback and forward it over SSH:

```bash
# Remote machine
uv run --no-sync jupyter lab --no-browser --ip 127.0.0.1 --port 8888
```

```bash
# Local machine
ssh -N -L 8888:127.0.0.1:8888 myserver
```

Then open the tokenized `http://127.0.0.1:8888/...` URL locally. Never bind
an unauthenticated Jupyter server to all network interfaces: anyone who can
reach the port can execute code as you. The SSH tunnel provides encryption
and access control; Jupyter's token remains a useful second boundary.

VS Code's Remote SSH installs a small server-side
component so the editor UI runs locally while terminals, extensions, files,
and kernels all live on the remote machine. Confirm the status bar shows
**SSH** before selecting the Python environment, since a local kernel cannot use
the remote GPU. In either setup, treat remote compute as disposable: commit code and copy
checkpoints to durable storage before
it is rebooted, preempted, or deleted ([Section 39.3](#sec_cloud_instances)).

Before sharing or committing a notebook, perform a final reproducibility and
privacy check:
restart and run all; check that setup does not rely on personal paths or
unrecorded downloads; remove secrets and private data from outputs; keep the
outputs that teach or verify something and delete noisy progress logs; and
note the environment and hardware needed to interpret any measurement.

### Summary <a id="summary" name="summary"></a>

Notebooks interleave prose, code, and results while keeping expensive state in memory across experiments, so they reward active editing rather than passive reading. Because the saved document and the live kernel record state in different orders, restarting the kernel and running all cells from the top is the essential check that they agree. To keep local runs reproducible, launch JupyterLab inside the environment synchronized from the book's `uv` lock files and verify the active kernel via `sys.executable`. JupyterLab brings notebooks, terminals, and kernel management into one browser workspace, while VS Code adds module navigation, testing, diffs, and remote development as a project grows. When working on a remote accelerator, connect through an SSH tunnel or VS Code Remote SSH rather than exposing an unauthenticated notebook server to the network.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_interactive-development-out-of-order" name="ex_interactive-development-out-of-order"></a>[code] **Out-of-order execution.** Reproduce the failure of
   [Figure: The document orders cells top to bottom; the kernel accumulates state…](#fig_tools_kernel_state) in a new notebook: run a cell that
   defines `data`, insert a cell above it that uses `data`, and run the new
   cell. Restart and run all then stops with a `NameError`.
    1. Construct a pair of cells whose out-of-order execution changes a value
       instead of raising an error, for example a learning rate that a cell
       further down sets again before you rerun the training cell. What does
       restart and run all report for this notebook? Which of the two
       failures is more dangerous, and why?
    1. A saved notebook shows the execution counters $1, 2, \ldots, n$ on its
       $n$ code cells in document order. What does this guarantee about how
       its outputs were produced? Pimentel et al. (2019)
       distinguish three kinds of hidden state: a re-executed cell, a cell
       edited after it ran, and a removed cell. Which of them can such a
       notebook still contain? A kernel restart resets the counter to $1$;
       take restarts into account.
    1. Another notebook shows the counters $3, 8, 9$ on its three code
       cells. What do the gaps tell you about executions that the document
       no longer shows? Do they prove that the outputs depend on hidden
       state?

1. **Limits of a clean run.** Restart and run all replays the
   document in a fresh kernel, but on the same machine. Consider five
   notebooks that pass this test on their author's machine:
   (i) a cell loads `features.npy` if the file exists and otherwise
   computes it, the computing branch contains a bug, and `features.npy` is
   not in the repository;
   (ii) a package was installed from a cell that has since been deleted;
   (iii) a cell reads `/home/alice/data/train.csv`;
   (iv) a cell reads an environment variable that is set in the shell that
   launched JupyterLab;
   (v) a paragraph quotes an accuracy that a cell computes with an unseeded
   random generator.
    1. For each notebook, describe what a reader who downloads it
       experiences.
    1. Suppose the notebook is instead executed top to bottom on a fresh
       machine, in a new environment built from the lock file, from a fresh
       clone of the repository. Which of the five failures does this
       catch? For the failures that remain, name a check that catches them.

1. <a id="ex_interactive-development-use-before-define" name="ex_interactive-development-use-before-define"></a>[code] **Use-before-define detector.** ● Restart and run all finds an
   out-of-order dependency only by executing the notebook. A static check
   reads the document without running it.
    1. Write a function that reads a `.ipynb` file and reports every name
       that a code cell reads, that no earlier cell and no built-in binds,
       but that a later cell binds. Convert magics such as `%timeit` into
       Python with `IPython.core.inputtransformer2.TransformerManager`
       before you parse a cell with `ast`. Test the function on the notebook
       of exercise [Out-of-order execution](#ex_interactive-development-out-of-order).
    1. The body of a function runs when the function is called, not when it
       is defined. Construct a notebook on which your detector raises a
       false alarm for this reason, and one on which it misses a real
       failure. Fix the false alarm.
    1. Add two warnings: a name that a cell binds again after an earlier
       cell has read it, and a cell that reads and rebinds the same name
       (such as `pixels = pixels / 255`). Which failure of exercise
       [Out-of-order execution](#ex_interactive-development-out-of-order)a and of repeated
       in-place cell execution does each warning target?
       Can either warning tell a harmless case from a harmful one?

1. [code] **Worker processes.** ● Python's `multiprocessing` starts workers
   by one of three methods: `fork` copies the parent process, `spawn` starts
   each worker in a fresh interpreter, and `forkserver` forks each worker
   from a server process that was itself started fresh. Under every method,
   a pool sends each task, including the function to call, to its workers
   with `pickle`. Data loaders with worker processes rely on the same
   mechanism.
    1. Define `square(i)` returning `i * i` in a notebook cell. In another
       cell, run `p.map(square, range(4))` inside
       `with multiprocessing.get_context(method).Pool(2) as p:` for every
       method that your system offers. If a cell does not return, interrupt
       the kernel. What happens for each method, and where do the error
       messages appear?
    1. Explain the behavior from what `pickle` stores for a function and
       from the module in which a notebook defines its functions.
    1. Python 3.12, which the book's environments use, starts workers with
       `fork` on Linux and with `spawn` on macOS and Windows. Python 3.14
       changed the default on Linux to `forkserver`. Restructure the notebook
       so that the pool works under every start method.

1. [code] **Asynchronous accelerator timing.** ● Consider the product of two
   $8192 \times 8192$ matrices in a 16-bit format on a GPU: bf16 where the
   GPU supports it, and fp16 on the T4 and P100 of the free Colab and Kaggle
   tiers (as we will set up in [Section 39.2](#sec_hosted_notebooks)), which have no
   bf16 units. Use one
   of these free GPUs if your machine has none.
    1. Compute the time the product needs at the dense throughput that your
       GPU's datasheet lists for this format, or, for an RTX 4090, at its
       entry of [Table: Four widely deployed GPUs](19_chapter_computational-performance.md#tab_gpu_specs).
    1. Time one call with `time.perf_counter()`, once with and once without
       a device synchronization before the timer stops. In both
       measurements, synchronize before the timer starts and exclude the
       first call. Which measurement is consistent with (a)? What throughput
       would the other imply?
    1. Time the first call on its own and explain why it differs from later
       calls.
    1. Time the unsynchronized product with `%timeit`, which runs it many
       times in a row. Where does the result fall relative to the two
       measurements of (b), and why?

1. **A shared GPU server.** ● Several users of one remote server each
   start JupyterLab with
   `uv run --no-sync jupyter lab --no-browser --ip 127.0.0.1 --port 8888` and connect
   from their laptops with `ssh -N -L 8888:127.0.0.1:8888 myserver`.
    1. Who can connect to a server that listens on `127.0.0.1` of that
       machine? What protects your kernel from them? Find where your
       running server records its token on disk, and which users can read
       that file.
    1. Your server holds port 8888 when a second user runs the same
       command. Jupyter then tries up to 50 other ports nearby by
       default. Where does the second user's tunnel lead, and what does that
       user see in the browser? How does the second user find the port on
       which their own server listens?
    1. On your laptop, a local JupyterLab that you use already listens on
       port 8888 when you open the tunnel. By default `ssh` only warns when
       it cannot bind the local port, and keeps running. What does the
       browser at `http://127.0.0.1:8888` reach? The cell
       `#interactive-development-identity` prints `~` for the home directory
       on the laptop and on the server alike. Which check tells the two
       machines apart?
    1. Write a connection procedure that turns each collision of (b) and (c)
       into an error you notice.

[Discussions](https://d2l.discourse.group/t/36841)

## Colab and Kaggle <a id="sec_hosted_notebooks" name="sec_hosted_notebooks"></a>

The previous section set up the book's notebooks on your own machine. Many
readers do not have a suitable one at hand: a laptop without a GPU, a school
computer that forbids installations, or a tablet.
[Google Colab](https://colab.research.google.com/) and
[Kaggle](https://www.kaggle.com/code) serve these readers. Each opens a
notebook in the browser on a virtual machine lent for the session, with
Python and the main frameworks preinstalled and, within usage limits, a free
GPU when one is available.

A borrowed machine raises a question that a local one does not: what is still
there tomorrow? Suppose that you install a package, download Fashion-MNIST,
and train a classifier for an hour. The provider created the machine when you
connected, and it deletes the machine when the session ends, after an idle
period or at a usage limit. The next morning the notebook is still there,
together with any file you saved to durable storage. The package, the
dataset, and the checkpoints written to the local disk are gone.

The remedy is to treat the runtime as replaceable. A notebook that records how
to rebuild its environment, and that saves what it must keep, runs on Colab,
on Kaggle, and on a local kernel alike, even after the provider updates its
software image. Below we see how the book's launch buttons reach the two
providers, how the providers differ, and how to write setup cells that
survive a new machine.

![A hosted runtime is temporary; notebooks, data, and checkpoints become durable only when we save them explicitly.](img/tools-hosted-lifecycle.svg)

<a id="fig_tools_hosted_lifecycle" name="fig_tools_hosted_lifecycle"></a>

[Figure: A hosted runtime is temporary; notebooks, data, and checkpoints…](#fig_tools_hosted_lifecycle) shows the lifecycle. A runtime may stop
after inactivity, hit a session limit, or come back with a different software
image. Rerunning a setup cell costs little when the notebook records
everything needed to reconstruct the runtime, and the book's notebooks are
written that way.

### Launching a Book Notebook <a id="launching-a-book-notebook" name="launching-a-book-notebook"></a>

Every page of the book that contains code shows a **Run notebook** control
with three actions: **Colab**, **Kaggle**, and **Download**. The control
follows the active framework tab and offers that tab's PyTorch, TensorFlow, or
JAX notebook. When the tab has no hosted notebook, as for MXNet, the control
reads *Notebook unavailable*. Pages whose code uses no framework offer a
single NumPy notebook instead. The notebooks live at stable paths on a
public GitHub branch and record the source revision they were built from. A
notebook that imports `d2l` starts with a generated setup cell. It keeps the
provider's preinstalled packages where they are compatible, installs the
versions the book was tested with where they are not, and downloads the
`d2l` helper modules of that revision from GitHub.

![The source page, the generated notebook branch, and the provider launch are separate stages with a stable page-to-notebook mapping.](img/tools-notebook-pipeline.svg)

<a id="fig_tools_notebook_pipeline" name="fig_tools_notebook_pipeline"></a>

The two launch actions keep your work in different places:

* **Colab opens a pointer to GitHub.** The URL has the form
  `colab.research.google.com/github/<org>/<repo>/blob/<branch>/<path>.ipynb`,
  and Colab fetches the notebook from GitHub each time it is opened. You
  always see the current published version, but your edits are not written
  back. To keep changes, use **File → Save a copy in Drive**, or download the
  `.ipynb`.
* **Kaggle imports a copy.** The book passes the notebook's raw URL to
  Kaggle's importer (`kaggle.com/kernels/welcome?src=...`), which creates a
  new private notebook in your Kaggle account, so you need an account to use
  it. Your copy is independent of the book: it does not update when the
  book does, and you keep your changes by saving a version on Kaggle.

In both cases the launch refers to a readable notebook at a public path,
which you can inspect before running it. Do the same for any "Open in Colab"
badge on the internet: check the repository it comes from and read the setup
cell before executing someone else's code with your account's permissions.

### Colab <a id="colab" name="colab"></a>

#### Free-Tier Resources <a id="free-tier-resources" name="free-tier-resources"></a>

Colab's free tier provides GPUs and TPUs, but its
[FAQ](https://research.google.com/colaboratory/faq.html) guarantees neither
the hardware nor the limits: as of November 2026 it states that the types of
accelerators vary over time and that usage limits fluctuate. A notebook runs
for at most 12 hours, depending on availability and on your usage, and an idle
runtime times out. A T4 with
16 GB of memory is the GPU that free users commonly receive, but this is not a
service guarantee.

The menu shows what you asked for, not what you received, so we check the
runtime in code:

<a id="hosted-notebooks-resource-check" name="hosted-notebooks-resource-check"></a>

```python
import os
import sys
from pathlib import Path

resource = {
    "cpu_count_visible": os.cpu_count(),
    "colab": "google.colab" in sys.modules,
    "kaggle": Path("/kaggle/working").exists(),
}
resource
```

The cell recognizes Colab by its `google.colab` module, which Colab loads at startup, and
Kaggle by its working directory. For the accelerator, PyTorch reports
`torch.cuda.is_available()` and `torch.cuda.get_device_properties(0)`,
TensorFlow `tf.config.list_physical_devices("GPU")`, and JAX `jax.devices()`.
A reported accelerator is still no guarantee that your workload fits in its
memory.

Beyond the free tier, Colab sells *compute units* through Pay As You Go and
the Pro and Pro+ subscriptions. A balance increases access to accelerators
but guarantees none in particular. Unit prices and consumption rates change,
so read the purchase page before estimating a cost.

#### Runtime Versions and the Command Line <a id="runtime-versions-and-the-command-line" name="runtime-versions-and-the-command-line"></a>

Colab updates its software image regularly, which can break a notebook that
worked last month. Since September 2025 a notebook can pin a dated *runtime
version* in **Runtime → Change runtime type**. As of November 2026 past
versions remain available for one year after their release, and connecting to
one takes two to three minutes. Google recommends the
latest runtime with pinned library versions for most work, and a pinned
runtime for notebooks shared with many people, such as the material of a
course.

The [Colab CLI](https://github.com/googlecolab/google-colab-cli), released in
June 2026 for Linux and macOS, drives the same runtimes from a terminal or a
coding agent: `colab new` allocates a runtime, `colab exec` runs a script or
notebook on it, and `colab stop` releases it.

#### Saving Work <a id="saving-work" name="saving-work"></a>

Colab keeps work in Google Drive. **Save a copy in Drive** stores the
notebook, and mounting Drive (`drive.mount`) is the usual way to keep
datasets and checkpoints across sessions. A notebook opened from GitHub is
never saved back automatically. Colab can also attach to a *local runtime*,
in which the browser page controls a Jupyter server on your own machine.
This moves the security boundary: the notebook then executes with the
permissions of your local Jupyter process, and Drive mounting no longer
works. Connect only notebooks you trust.

### Kaggle <a id="kaggle" name="kaggle"></a>

#### Inputs, Outputs, and Versions <a id="inputs-outputs-and-versions" name="inputs-outputs-and-versions"></a>

Kaggle is built around datasets and competitions, and its notebooks follow
from that. Three kinds of directory define how a Kaggle notebook handles
files:

* `/kaggle/input/` holds attached datasets, models, and the outputs of other
  notebooks, mounted **read-only** and versioned. An attached dataset needs no
  download inside the notebook.
* `/kaggle/working/` is your writable output directory, with 20 GB of space
  as of November 2026. Its contents persist only into *saved versions* of the
  notebook.
* Everything else is scratch space that disappears with the session.

The second defining feature is versioning. **Save & Run All** executes the
whole notebook from top to bottom in a fresh session and stores the result as
an immutable version with its inputs, code, outputs, and logs. This is the
habit of restarting and running all cells
([Section 39.1](#sec_interactive_development)) built into the platform.

#### Quotas and Hardware <a id="quotas-and-hardware" name="quotas-and-hardware"></a>

As of November 2026 an account receives a weekly GPU quota of 30
hours, sometimes more when demand allows, on either one P100 or two T4 GPUs,
and a separate weekly TPU quota. A session runs for at most 12 hours on CPU or
GPU and 9 hours on TPU. The notebook interface shows the current values for
your account; check them before planning a run. Kaggle may require phone
verification before it enables accelerators or internet access.

Internet access is a per-notebook setting and is disabled in some
competitions, so a well-behaved notebook attaches its data as inputs rather
than downloading it mid-run. The
[Kaggle CLI](https://github.com/Kaggle/kaggle-cli) can push, run, and pull
notebooks and datasets from your terminal. Keep its token in the provider's
secret store, never in a cell.

### Portable Notebooks <a id="portable-notebooks" name="portable-notebooks"></a>

#### Choosing a Provider <a id="choosing-a-provider" name="choosing-a-provider"></a>

Either provider runs the book's notebooks. They differ in where your files
and results live, and in how predictable their limits are, as
[Table: Hosted notebook trade-offs (as of November 2026)](#tab_hosted_notebook_tradeoffs) summarizes.

Hosted notebook trade-offs (as of November 2026)

<a id="tab_hosted_notebook_tradeoffs" name="tab_hosted_notebook_tradeoffs"></a>

| Need | Colab | Kaggle |
|---|---|---|
| Open a GitHub notebook directly | Yes, fetched on each open | Import creates your own copy |
| Free GPU | Usually a T4; limits unpublished | P100 or 2×T4; 30 h/week published |
| Predictable quota | No | Yes |
| Persistent files | Google Drive | Versioned datasets and outputs |
| Reproducible runs | Manual restart and run all; pinned runtime versions | Save & Run All versions |
| Competition workflow | External | Native |
| Paid upgrade | Compute units (Pay As You Go, Pro, Pro+) | Not needed for the published quota |

For running a section of the book, Colab's direct opening from GitHub is the
shortest path. For an experiment built around a dataset that you want to share or rerun, Kaggle's
versioned inputs and outputs fit better.

#### Setup Cells <a id="setup-cells" name="setup-cells"></a>

Because the runtime is replaceable, the notebook must carry its own setup.
A good setup cell is short, idempotent, and explicit: it pins versions,
installs only what is missing, and contains no secrets.

<a id="hosted-notebooks-portable-setup" name="hosted-notebooks-portable-setup"></a>

```python
import importlib.util
import platform

required = ["numpy", "matplotlib"]
missing = [name for name in required
           if importlib.util.find_spec(name) is None]
{
    "python": platform.python_version(),
    "missing": missing,
    "reconstructible": not missing,
}
```

Avoid an unconditional `pip install --upgrade ...` at the top of a notebook.
It discards a tested provider environment, slows every start, and makes
yesterday's notebook resolve different packages today. Install the specific
missing package at a pinned version instead. Since a provider image can
change under an unmodified notebook, printing a small environment
fingerprint makes results interpretable and bug reports useful:

<a id="hosted-notebooks-environment-fingerprint" name="hosted-notebooks-environment-fingerprint"></a>

```python
import json
import numpy as np

fingerprint = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "machine": platform.machine(),
}
print(json.dumps(fingerprint, indent=2))
```

#### Paths and Secrets <a id="paths-and-secrets" name="paths-and-secrets"></a>

Portable notebooks also avoid hard-coding provider paths. A small adapter
chooses the working directory, and `pathlib` handles the remaining file
operations:

<a id="hosted-notebooks-work-directory" name="hosted-notebooks-work-directory"></a>

```python
from pathlib import Path

if Path("/kaggle/working").exists():
    work = Path("/kaggle/working")
elif Path("/content").exists():
    work = Path("/content")
else:
    work = Path.cwd()
work
```

Both providers offer a secret manager for API tokens, and a notebook should
read its tokens from there. Never print a token, store it in an output, or
commit it in a saved copy. A public notebook is an executable publication,
and its outputs are part of what you publish.

These habits make a notebook independent of the machine it runs on. They do
not lengthen a session or guarantee an accelerator. For long runs and
guaranteed hardware, [Section 39.3](#sec_cloud_instances) rents a machine you
control.

### Summary <a id="summary-2" name="summary-2"></a>

Colab and Kaggle lend free, temporary notebook runtimes with bounded access to GPUs and TPUs, though hardware availability is never guaranteed and should always be verified in code. The book's two launch buttons store your work differently: Colab opens a live pointer to GitHub without saving edits back unless you copy the notebook to Drive, whereas Kaggle imports an independent snapshot into your account. Colab's free limits vary with demand, with paid compute units for priority access and optional pinned runtime versions to freeze the container image, while Kaggle publishes a weekly quota and records every Save & Run All execution as an immutable version. Because any hosted machine can disappear at an idle timeout or session limit, idempotent setup cells, explicit checkpointing to durable storage, and keeping credentials in the provider's secret manager make a notebook portable across providers and over time.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **Setup cell audit.** A notebook reached through an "Open in Colab"
   badge starts with a setup cell of four lines. It runs
   `!pip install git+https://github.com/someone/helpers`, then
   `!curl -fsSL https://example.org/setup.sh | bash`, then
   `from google.colab import drive`, and finally
   `drive.mount("/content/drive")`.
    1. For each line, state what code it runs or which of your data it
       makes readable to the notebook. Which of that code is open to
       inspection before the cell runs?
    1. Rewrite the first two lines so that the code they run is fixed at
       the moment you read it.
    1. You now connect the same notebook to a local runtime, so that the
       browser controls a Jupyter server on your own machine. Which line
       changes its consequences most, and why?

1. <a id="ex_hosted-notebooks-restart-after-install" name="ex_hosted-notebooks-restart-after-install"></a>[code] **Restart after install.** Run the following experiment in a
   hosted notebook or in a Jupyter kernel of a fresh local virtual
   environment. Check first that `"tabulate" in sys.modules` is `False`.
   Install version 0.8.10 of the small package `tabulate` and import it.
   In a later cell of the same kernel session, install version 0.9.0
   without restarting.
    1. Print `tabulate.__version__` and
       `importlib.metadata.version("tabulate")` after the second install.
       Why do the two values differ? Which of them describes the code that
       runs?
    1. The cell of this section that computes `missing` relies on
       `importlib.util.find_spec`. Why does this check miss the mismatch
       that you just observed?
    1. Write a function `ensure(dist, module, version)` that installs
       `dist==version` only when the installed distribution has a
       different version, and that returns whether the kernel must
       restart because `module` was imported before the install. Call it
       twice in a row from a setup cell and confirm that the second call
       installs nothing.

1. <a id="ex_hosted-notebooks-fingerprint-extension" name="ex_hosted-notebooks-fingerprint-extension"></a>[code] **Fingerprint extension.** The cell that builds `fingerprint`
   records the Python version, the NumPy version, and the machine
   architecture.
    1. The cell should also record the version of every installed deep
       learning framework that this book uses. Why is importing every
       framework a poor way to learn its version in this cell?
    1. Extend the cell with these framework versions, the name and memory
       of each visible NVIDIA GPU as reported by `nvidia-smi`, and the
       provider's own environment variables, those whose names begin with
       `COLAB_` or `KAGGLE_`. The cell must run on a CPU-only runtime and
       must read the framework versions from the package metadata. When a
       framework is already imported, also record its `__version__`;
       exercise [Restart after install](#ex_hosted-notebooks-restart-after-install) shows
       why the two values can differ. Run the cell on one provider. Which of
       the recorded variables would reveal that the provider changed its
       software image?
    1. A notebook whose first cell runs
       `pip install --upgrade transformers` worked on Monday and fails
       on Friday with an import error inside `transformers`. In a first
       hypothetical case, Friday's fingerprint shows the same provider
       image and NumPy version as Monday's, and `transformers` moved from
       4.56.1 to 4.57.0. In a second case, the provider image changed,
       NumPy moved from 2.0.2 to 2.3.1, and `transformers` stayed at
       4.56.1. Which change caused the failure in each case? Which edit to
       the notebook prevents a recurrence in each case?

1. <a id="ex_hosted-notebooks-durable-paths" name="ex_hosted-notebooks-durable-paths"></a>[code] **Durable and scratch paths.** The cell that sets `work`
   chooses `/kaggle/working` on Kaggle, `/content` on Colab, and the
   current directory elsewhere.
    1. On which of the three runtimes does a checkpoint written to `work`
       survive the end of the session, and in what form?
    1. Replace the cell with a function `locations(root)` that returns a
       dictionary with three entries: `inputs`, the read-only input
       directory; `durable`, a directory for checkpoints that outlives the
       session; and `scratch`, space that may disappear with it. The
       argument `root` stands for the root of the file system: a hosted
       notebook calls `locations(Path("/"))`, and the function tests
       `root / "kaggle" / "working"` rather than `/kaggle/working`. Return
       `None` for every location that the runtime does not have, such as
       the inputs on Colab. On Colab, a durable directory exists only when
       Google Drive is mounted at `/content/drive`, and returning `None`
       otherwise lets a checkpoint writer refuse to save into a directory
       that disappears with the session.
    1. Test the function on your own machine with four temporary
       directories as `root`: one that contains `kaggle/input` and
       `kaggle/working`, one that contains `content` alone, one that
       contains `content/drive`, and an empty one.

1. **Pretraining on a free quota.** ● BERT-base has about 110 million
   parameters. Devlin et al. (2018) pretrained it for
   1,000,000 steps on batches of 256 sequences, with sequences of 128
   tokens for 90% of the steps and of 512 tokens for the rest. NVIDIA
   lists a peak of 65 TFLOP/s in FP16 for the T4. Assume that training
   sustains 30% of this peak on one T4.
    1. Training a model with $N$ parameters on $D$ tokens costs about
       $C \approx 6ND$ floating-point operations: two per parameter and
       token in the forward pass and four in the backward pass
       ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)). Estimate the training cost of
       BERT-base this way. How many T4 hours does it take? How many
       12-hour sessions and how many weeks of a 30-hour weekly quota does
       that amount to?
    1. Which costs of BERT pretraining does $6ND$ leave out, and which
       does it overcount? Consider the attention scores at both sequence
       lengths ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws) gives the correction), the
       masked language model head, which predicts only 15% of the
       positions, and the embedding table. For each, does correcting it
       raise or lower the estimate, and by roughly how much?
    1. Hoffmann (2022) found a compute-optimal allocation of
       about twenty training tokens per parameter. Which model size and
       token count would a single 12-hour T4 session train under this
       allocation? Compare the tokens per parameter of BERT-base with it.

1. <a id="ex_hosted-notebooks-checkpoint-interval" name="ex_hosted-notebooks-checkpoint-interval"></a>[code] **Checkpoint interval.** ●● Model the interruptions of a hosted
   session, such as idle disconnects and reclaimed machines, as a Poisson
   process with mean time $M$ between interruptions. Training writes a
   checkpoint after every $\tau$ seconds of computation, and writing it
   takes $\delta$ seconds. After an interruption, reconnecting and
   restoring the newest checkpoint takes $R$ seconds, and the computation
   since that checkpoint is lost. Interruptions can also strike during a
   restore.
    1. Assume $\delta \ll \tau \ll M$. Show that, to first order, the
       expected share of wall time spent on checkpoints and lost
       computation is smallest at

       $$\tau^\ast = \sqrt{2 \delta M},$$

       the interval of Young (1974).
    1. Show that the expected wall time to complete one segment, $\tau$
       seconds of computation followed by its checkpoint, is

       $$\mathbb{E}[T] = M e^{R/M} \left(e^{(\tau + \delta)/M} - 1\right).$$

       Minimize $\mathbb{E}[T]/\tau$ numerically for
       $\delta/M \in \\{0.01, 0.05, 0.1, 0.25, 0.5\\}$. By how much does
       $\tau^\ast$ miss the exact optimum? By how much does the expected wall
       time at $\tau^\ast$ exceed the minimum? Explain why the two
       discrepancies differ so much in size.
    1. Write a Monte Carlo simulation of the process and check the
       formula for $\mathbb{E}[T]$ at one setting of $\delta/M$ and $R/M$.
    1. A Kaggle session ends at a fixed 12-hour limit rather than at a
       random time. How should the checkpoint schedule change when the
       time of an interruption is known in advance? Which part of the
       analysis still applies when random idle disconnects occur as well?

[Discussions](https://d2l.discourse.group/t/36842)

## Cloud Computing <a id="sec_cloud_instances" name="sec_cloud_instances"></a>

Most readers run the notebooks of this book on a laptop, a desktop GPU, or
a hosted service such as Colab ([Section 39.2](#sec_hosted_notebooks)). Sooner or
later a project outgrows all three: preprocessing runs longer than a hosted session lasts, a model
needs 80 GB of accelerator memory, or an experiment needs several GPUs at
once. The usual answer is to rent a machine by the hour, which raises two
questions. Which machine should we rent, and what will a finished result cost?
And how do we work on a machine that can disappear at any moment?

Prices change monthly, so the numbers below are dated examples, not a
catalog. Two ideas outlast them. A machine is chosen by its cost per
completed result rather than its hourly price, and a rented instance is
treated as disposable, with everything that matters copied to durable
storage before the instance is deleted. The book's own notebooks need modest
hardware: they are executed on 24 GB RTX 4090 cards and most use less than
8 GB, so a 24 GB rental runs every single-GPU notebook. Only the multi-GPU
sections of [Chapter 13](19_chapter_computational-performance.md#chap_performance) need more than one card.

### The Rental Market <a id="the-rental-market" name="the-rental-market"></a>

#### Three Tiers of Provider <a id="three-tiers-of-provider" name="three-tiers-of-provider"></a>

GPU rental is sold by three kinds of company, which differ less in the
hardware than in what surrounds it and who operates it
([Figure: Cloud options trade managed integration and governance for price…](#fig_tools_cloud_spectrum)).

![Cloud options trade managed integration and governance for price dispersion and operational responsibility.](img/tools-cloud-spectrum.svg)

<a id="fig_tools_cloud_spectrum" name="fig_tools_cloud_spectrum"></a>

* **Hyperscalers** such as AWS, Google Cloud and Microsoft Azure sell GPUs
  inside a full cloud: identity management, virtual networks, managed
  storage, and every adjacent service. Their on-demand GPU prices are the
  highest, and the largest instances often require a quota request or sales
  contact. They suit work whose data already lives in that cloud, work under
  compliance requirements, and training that is part of a larger managed
  system. Google also rents TPUs, which run the JAX code of this book; a v5e
  chip costs \$1.20 per hour as of November 2026.
* **GPU specialists** such as Lambda, Nebius, Voltage Park and CoreWeave rent
  accelerators with fast interconnect and machine-learning images, and little
  else. As of November 2026 an H100 costs about \$2–6 per GPU-hour in this
  tier, and Lambda, Nebius and Voltage Park let a new account launch one
  without contacting sales. This tier suits substantial training runs that
  do not need a hyperscaler's other services.
* **Marketplaces** such as Vast.ai and RunPod aggregate machines from many
  independent operators, including consumer GPUs that the large clouds do not
  carry. They list the lowest hourly prices: as of November 2026 an RTX 4090
  for \$0.30–0.50 per hour and an H100 from about \$1.80. Quality varies
  with the listing. Host reliability, disk speed and network quality differ
  from host to host, and the code runs on a stranger's machine. That is fine for
  coursework and public data, and inappropriate for anything sensitive unless
  the job runs on a vetted datacenter tier such as RunPod's Secure Cloud.

#### A Dated Price Snapshot <a id="a-dated-price-snapshot" name="a-dated-price-snapshot"></a>

Prices vary by region, availability, commitment and host.
[Table: GPU rental snapshot, on-demand, per GPU (November 2026)](#tab_cloud_prices) illustrates the spread between tiers; check
current quotes before buying.

GPU rental snapshot, on-demand, per GPU (November 2026)

<a id="tab_cloud_prices" name="tab_cloud_prices"></a>

| Provider (tier) | Cheap GPU option | ≈ \$/hr | 1× H100 80 GB ≈ \$/hr |
|---|---|---|---|
| Vast.ai (marketplace) | RTX 4090 24 GB | 0.30–0.50 | 1.80–2.40 |
| RunPod (marketplace) | RTX 4090 24 GB | 0.34–0.89 | 1.99–3.99 |
| Lambda (specialist) | A100 40 GB | 1.99 | 3.29–4.29 |
| Nebius (specialist) | RTX PRO 6000 96 GB | 1.80 | 4.50 |
| Voltage Park (specialist) | H100 80 GB (only listed price) | 1.99 | 1.99 |
| AWS (hyperscaler) | L4 24 GB (g6.xlarge) | 0.80 | 6.88 (p5) |
| Azure (hyperscaler) | T4 16 GB (NC4as T4 v3) | 0.53 | 6.98 (NC40ads H100 v5, 94 GB) |
| Google Cloud (hyperscaler) | L4 24 GB (g2-standard-4) | 0.71 | ≈ 11 (8-GPU A3) |

RunPod's ranges run from community hosts to its datacenter tier. Azure's
single-GPU H100 instance carries the 94 GB H100 NVL. Google Cloud sells the
H100 on demand only as an 8-GPU machine, quoted per GPU.

Two qualifications matter. First, multi-GPU nodes are priced roughly
linearly per GPU, but the interconnect is not: an 8×H100 machine with NVLink is a different tool from
eight PCIe cards, and communication-heavy training
([Section 39.6](#sec_training_systems)) shows the difference. Second, newer is not
always cheaper per unit of work. B200 instances cost about \$7–14 per
GPU-hour as of November 2026, and they pay off only when a job uses their
larger memory and FP8/FP4 throughput.

#### Cost per Completed Result <a id="cost-per-completed-result" name="cost-per-completed-result"></a>

The hourly price is the most visible term of a larger sum that also includes
setup time, idle time while you debug, storage that keeps billing after the
run, data egress, and engineering time. A faster, more expensive GPU can
therefore reduce the cost of a *completed* experiment. The model below asks
which of three marketplace GPUs completes a job most cheaply when the job
takes eight hours on the slowest. Rerun it with your own assumptions:

<a id="cloud-instances-cost-model" name="cloud-instances-cost-model"></a>

```python
import numpy as np

gpu = ["RTX 4090", "A100 80GB", "H100"]
gpu_per_hour = np.array([0.40, 1.20, 2.50])   # marketplace, November 2026
relative_speed = np.array([1.0, 1.6, 3.0])    # measure for your workload!
setup_hours = np.array([0.5, 0.5, 0.5])
storage_and_egress = np.array([2.0, 2.0, 2.0])
engineer_per_hour = 60.0

wall_hours = 8.0 / relative_speed
invoice = (wall_hours + setup_hours) * gpu_per_hour + storage_and_egress
complete = invoice + setup_hours * engineer_per_hour
for row in zip(gpu, np.round(wall_hours, 1), np.round(invoice, 2),
               np.round(complete, 2)):
    print(row)
```

The invoices come to \$5.40, \$8.60 and \$9.92, so the invoice favors the
inexpensive card. Half an hour of the engineer's time brings the totals to
\$35.40, \$38.60 and \$39.92, much closer but in the same order. If the
slow card needs one more half-hour debugging round than the fast one, its
total rises above \$65 and the order reverses, so the number of rounds
belongs in the cost model as much as the hourly price. The size of the
workload matters more still: a LoRA fine-tune of a 7B model may take hours on one
consumer GPU, whereas pretraining a small language model can take thousands
of GPU-hours. Estimate the workload before comparing small differences in
hourly price.

Two costs are easy to overlook:

* **Spot and interruptible capacity** is often discounted by half or more
  and suits jobs that checkpoint and resume cleanly
  ([Section 39.6](#sec_training_systems)), not interactive sessions or
  uncheckpointed runs. AWS warns two minutes ahead, Google Cloud by
  default allows a shutdown period of at most 30 seconds, and a Vast.ai
  interruptible instance stops, killing its processes, as soon as it is
  outbid. Test recovery before the long run, not during it.
* **Egress fees.** As of November 2026 AWS and Azure charge about \$0.09 per
  GB for data sent to the internet beyond the first 100 GB a month.
  Downloading a 140 GB checkpoint daily for a month costs about \$370, more
  than running a marketplace RTX 4090 around the clock (720 hours at \$0.44,
  about \$320). Keep data and compute in the same region, and prefer
  providers that do not charge for egress, RunPod among them, when a
  workflow moves large artifacts around.

### Working on a Rented Machine <a id="working-on-a-rented-machine" name="working-on-a-rented-machine"></a>

#### Instance Setup and Checks <a id="instance-setup-and-checks" name="instance-setup-and-checks"></a>

A new instance is an unknown machine, and the first minutes on it decide
whether a long run can be trusted. Start from the provider's current
deep-learning image, with drivers, CUDA and the container runtime
preinstalled; a bare OS image needs setup that must also be reproduced
later. Connect with the SSH tunnel of [Section 39.1](#sec_interactive_development),
which works the same way on every provider, or with VS Code Remote SSH. Run
long jobs under `tmux` so that an SSH disconnect does not kill training, and
check the machine first:

```bash
nvidia-smi                 # driver ok? expected GPU? memory free?
df -h                      # scratch disk has room for data + checkpoints?
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

A short smoke test, one batch through the model and one checkpoint written
and read back, detects problems that the provider's health indicators miss:
broken drivers, full disks, read-only mounts, and datasets that stream too
slowly to keep the GPU busy.

#### Disposable Instances, Durable Results <a id="disposable-instances-durable-results" name="disposable-instances-durable-results"></a>

A rented instance can be preempted, crash, or be deleted by mistake, and the
work on it must survive all three.

![Provision compute, connect securely, checkpoint to durable storage, and delete the VM; resume from that storage on a replacement machine.](img/tools-cloud-lifecycle.svg)

<a id="fig_tools_cloud_lifecycle" name="fig_tools_cloud_lifecycle"></a>

The workflow in [Figure: Provision compute, connect securely, checkpoint to durable storage…](#fig_tools_cloud_lifecycle) separates the lifetime
of the machine from the lifetime of the work. Code is stored in Git and
cloned onto the instance. Data and checkpoints are copied to durable object
storage (S3, GCS, or the provider's volume product) on a schedule the job
controls. Losing the instance then costs at most the work since the last
checkpoint, and a replacement machine resumes from storage.

When the experiment ends, delete everything that bills: the instance, its
disks and snapshots, reserved IP addresses, and stale buckets. Set a billing
alert on the first day. An idle GPU bills at the same rate as a busy one.
Alerts lag behind usage, so the account's GPU quota is what bounds the loss
from a leaked credential.

We can now choose a rented machine by the cost of a completed result and
keep the work safe when the machine fails. A GPU that is busy on most days
of the year eventually costs more to rent than to buy, and
[Section 39.4](#sec_hardware_buyers) asks which hardware to buy.

### Summary <a id="summary-3" name="summary-3"></a>

Most of the book's notebooks require less than 8 GB of GPU memory and every single-GPU notebook fits on a 24 GB card, so substantial rental bills arise primarily at language-model scale. The cloud GPU market spans hyperscalers, GPU specialists, and marketplaces, offering a several-fold price spread for identical silicon alongside very different levels of managed integration, reliability, and operational trust. Always compare machines by the total cost per completed result rather than the hourly sticker price, accounting for setup, debugging rounds, persistent storage, data egress, and engineering time. Spot capacity cuts compute invoices for checkpointed, restartable jobs while remaining unsuitable for interactive or uncheckpointed work, and cross-cloud egress fees quickly penalize repeated transfers of large checkpoints. Treat every rented instance as disposable: boot from a prebuilt image, connect over an SSH tunnel under `tmux`, stream checkpoints to durable storage, and delete every billable resource as soon as the run finishes.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_cloud-instances-peak-memory" name="ex_cloud-instances-peak-memory"></a>[code] **Peak memory and batch size.** Most of the book's notebooks stay
   below 8 GB of GPU memory, so a 24 GB card in [Table: GPU rental snapshot, on-demand, per GPU (November 2026)](#tab_cloud_prices)
   leaves room for a larger batch. Run the encoder fine-tuning of
   [Natural Language Inference: Fine-Tuning BERT](26_chapter_natural-language-processing-applications.md#sec_natural-language-inference-bert) on a GPU, for example in a hosted
   notebook ([Section 39.2](#sec_hosted_notebooks)), once with its batch size and
   once with half of it. Record the peak of
   each of the three views of GPU memory in [Figure: The three memory views nest: the driver's allocation to the process…](10_chapter_builders-guide.md#fig_bg_allocator) for
   both runs.
    1. Which of the three views decides whether a run fits on a card, and
       why?
    1. Fit the peak of that view as a linear function of the batch size, and
       predict the largest batch that fits on a 24 GB card and on an 80 GB
       card. Which part of the memory does the intercept represent?
    1. Run a batch size between your two runs, or the 24 GB prediction if
       such a card is available, and compare the measured peak with the
       linear prediction.

1. **Trust boundary.** A fine-tuning job reads its training data from
   object storage with an access key stored on the instance, and writes
   checkpoints to the instance's local disk.
    1. The data is a public dataset, and the job runs on a marketplace host.
       Besides the dataset, what can the host operator read or change while
       the job runs? Which of these items matters although the data is
       public? Why does encrypting the instance's disk not protect them from
       the host operator?
    1. The data is a hospital's medical records, and the job moves to a
       hyperscaler. Which parties can still read the data and the
       checkpoints while the job runs? Besides technical controls, what has
       to be in place before the records may be uploaded?

1. <a id="ex_cloud-instances-engineering-time" name="ex_cloud-instances-engineering-time"></a>[code] **Engineering time in the cost model.** In
   `#cloud-instances-cost-model`, the column `complete` adds
   `setup_hours * engineer_per_hour` to the invoice.
    1. Explain why this term cannot change which GPU is cheapest, whatever
       the value of `engineer_per_hour`, as long as `setup_hours` is the same
       for all three GPUs.
    1. An engineer who waits for results or checks on the run spends a
       fraction $f$ of `wall_hours` on it. Add this time at
       `engineer_per_hour` to `complete`, and find the value of $f$ at which
       the H100 and the RTX 4090 cost the same. How many minutes of attention
       during the 8-hour run on the RTX 4090 does this value correspond to?
    1. Leave out both engineering terms. Which `relative_speed` would the H100
       need to match the RTX 4090 on the invoice alone?
    1. Obtain today's on-demand prices for the three GPUs from one
       marketplace of [Table: GPU rental snapshot, on-demand, per GPU (November 2026)](#tab_cloud_prices), note the date, and compute
       the break-even fraction $f$ again. Does it move by more than a factor
       of two?

1. <a id="ex_cloud-instances-smoke-test" name="ex_cloud-instances-smoke-test"></a>[code] **Smoke test script.** Write a script that a rented machine must
   pass before a long run. It trains a small model of your choice on
   `d2l.FashionMNIST` and exits with a clear message at the first failed
   check.
    1. Implement four checks: the accelerator named on the command line is
       visible; the checkpoint directory has a given number of free bytes;
       one training step runs on the accelerator; and a checkpoint written
       with `d2l.save_checkpoint` and read back with `d2l.load_checkpoint`
       reproduces every parameter and optimizer tensor exactly.
    1. Add a fifth check that compares the batches per second the data
       iterator delivers with the training steps per second the model
       sustains on a batch that is already on the device. Why must the two
       rates be measured separately?
    1. Provoke each failure on your own machine. Request more free space than
       the disk has, make the checkpoint directory read-only, and slow the
       iterator with a `time.sleep` per batch. Run the read-only test as a
       non-root user, because root ignores directory permissions. Without
       the script, when would each failure have surfaced in an 8-hour run
       that writes a checkpoint every hour? Which of them would never stop
       the run?

1. **NVLink or PCIe.** ● Two providers offer eight H100s at the same price
   per GPU-hour. One node connects the GPUs with NVLink, the other only over
   PCIe 5.0. A data-parallel job trains a transformer with $N$ parameters
   and BF16 gradients, so that $S = 2N$ bytes enter the communication time
   ([Section 13.5](19_chapter_computational-performance.md#sec_multi_gpu)). Each GPU processes $b$ tokens per step, which
   costs $6Nb$ FLOPs ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)). Take the bus bandwidth
   $1/\beta_\textrm{link}$ as the nominal per-direction rate, 450 GB/s for
   NVLink and 64 GB/s for PCIe, and let both nodes sustain 40% of the
   H100's 989 TFLOPS of dense BF16 compute. Assume that communication does
   not overlap with computation.
    1. For $N = 1.3 \times 10^9$, compute the step time on each node at
       $b = 16{,}384$ and at $b = 4{,}096$. By what fraction must the PCIe
       price drop to match the NVLink node in cost per token?
    1. The ratio of communication time to compute time does not depend on
       $N$, because both times grow in proportion to
       it ([Section 13.2](19_chapter_computational-performance.md#sec_hardware)). On each node, find the number of tokens per
       GPU and step at which communication takes as long as computation.
    1. Gradient accumulation ([Gradient Accumulation](19_chapter_computational-performance.md#subsec_mp-accumulation)) communicates
       once every $N_{\textrm{accumulation}}$ microbatches. How does it
       change the threshold you found, and what does it change about
       training?

1. <a id="ex_cloud-instances-spot-restart" name="ex_cloud-instances-spot-restart"></a>**Restarts on spot capacity.** ● A job needs $T$ hours of compute. On
   spot capacity, interruptions arrive as a Poisson process with mean time
   $M$ between them. After each interruption, a replacement instance takes
   $R$ hours to start, and the job begins again from scratch. Spot capacity
   costs a fraction $q$ of the on-demand price, and the restart time is
   billed too. Interruptions do not strike while a replacement starts, and
   the expected wall-clock time to finish is

   $$\mathbb{E}[T_{\textrm{wall}}] = \left(e^{T/M} - 1\right)(M + R).$$

   Problem [Checkpoint interval](#ex_hosted-notebooks-checkpoint-interval)b of
   [Section 39.2](#sec_hosted_notebooks) derives the corresponding formula for a
   restore that interruptions can also strike. There the factor $M + R$
   becomes $M e^{R/M}$.
    1. For $T = 8$ h, $R = 0.25$ h and $q = 0.5$, compute the expected spot
       cost as a fraction of the on-demand cost for $M = 24$, $8$ and $4$ h.
    1. Let $R \ll M$ and $q = 0.5$. Show that spot capacity is cheaper in
       expectation exactly when $T$ is below a fixed multiple of $M$, and
       compute the multiple.
    1. Now let the job write a checkpoint after every $\tau = \sqrt{2 \delta
       M}$ hours of compute, the interval of Young (1974) from
       problem [Checkpoint interval](#ex_hosted-notebooks-checkpoint-interval)a, where each
       write takes $\delta$ hours. An interruption loses only the work since
       the last checkpoint. Apply the formula for
       $\mathbb{E}[T_{\textrm{wall}}]$ to one segment of length
       $\tau + \delta$, and find the largest $q$ at which
       spot capacity is cheaper in expectation for $\delta = 2$ min,
       $R = 0.25$ h and $M = 24$, $8$, $4$, $2$ and $1$ h.

[Discussions](https://d2l.discourse.group/t/36843)

## Hardware <a id="sec_hardware_buyers" name="sec_hardware_buyers"></a>

Most readers run the notebooks of this book on whatever GPU is at hand: a
laptop, a hosted notebook, a rented card. Sooner or later they ask whether
to buy a machine, and which one. Suppose you want to fine-tune an
8-billion-parameter language model on your own documents. A spec sheet lists
dozens of numbers, and the card that looks fastest is not always one that
can run your model at all.

Three quantities decide almost every such choice: memory capacity, memory
bandwidth, and compute throughput. [Section 13.2](19_chapter_computational-performance.md#sec_hardware) explained how they
shape the behavior of a machine; this section asks what to buy. The method
is to find the quantity that limits your workload and to buy more of it. The
machines and prices below are a snapshot as of November 2026 and will
change; the method will not.

**Capacity decides what runs at all.** Training keeps the weights, their
gradients, and the optimizer state in memory, several times the size of the
model—either replicated across GPUs under Distributed Data Parallel (DDP) or
sharded across GPUs under Fully Sharded Data Parallel (FSDP) and the Zero
Redundancy Optimizer (ZeRO), as we will see in [Section 39.6](#sec_training_systems).
A model that does not fit cannot run, however fast the card. **Bandwidth
decides how fast a model generates text.** Each new token requires reading
every weight that the token uses, plus the key–value (KV) cache, the keys and
values that attention keeps for all earlier tokens ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache), and
at serving scale in [Section 39.7](#sec_model_serving)). Hence

$$
\textrm{decode tokens/s} \lesssim
\frac{\textrm{memory bandwidth}}{\textrm{bytes of active weights and KV cache}}.
$$

<p align="right">(39.4.1)</p>

<a id="eq_hardware-buyers-decode" name="eq_hardware-buyers-decode"></a>

Once the 8B model is fine-tuned and its weights are quantized to 4 bits,
it reads about 4.5 GB per token at a short context, so a card that streams
900 GB/s generates at most about 200 tokens per second. Processing the
prompt (*prefill*) and training work on many tokens at once and reuse each
weight they read, so compute limits them instead. Machines differ by an order of magnitude on each axis, often in
opposite directions, so the best machine depends on the workload.

### Workload Requirements <a id="workload-requirements" name="workload-requirements"></a>

A purchase starts from the workload rather than from the card. For training,
the question is whether peak memory ([Figure: Peak training memory, roughly to scale for a 7B model trained in BF16…](#fig_tools_memory_fit)) fits:

![Peak training memory, roughly to scale for a 7B model trained in BF16 with Adam: gradients, optimizer state, and activations come on top of the parameters, and the total must fit in accelerator memory with headroom to spare.](img/tools-memory-fit.svg)

<a id="fig_tools_memory_fit" name="fig_tools_memory_fit"></a>

<a id="hardware-memory-estimate" name="hardware-memory-estimate"></a>

```python
def training_memory_gib(parameters_billion, weight_bytes=2,
                        gradient_bytes=2, optimizer_bytes=8,
                        activation_gib=6, workspace_gib=2):
    parameters = parameters_billion * 1e9
    state = parameters * (weight_bytes + gradient_bytes + optimizer_bytes)
    return state / 2**30 + activation_gib + workspace_gib

for b in [0.1, 1, 7]:
    print(f"{b:>4}B params: {training_memory_gib(b):6.1f} GiB")
```

A full fine-tune of a 7B model needs about 86 GiB, more than any consumer
card holds. QLoRA (Dettmers et al., 2023) freezes the
weights, stores them in 4 bits, and trains small adapter matrices beside
them. It reduces the training state of the same job from 78 GiB to about
4 GiB, so some 7B adapter fine-tunes fit on a 16 GB card. For inference, we
apply the decode bound to each machine of this section:

<a id="hardware-decode-bound" name="hardware-decode-bound"></a>

```python
bandwidth_gbs = {"RTX 5070 Ti": 896, "RTX 3090 (used)": 936,
                 "RTX 5090": 1792, "RTX PRO 6000": 1792,
                 "DGX Spark": 273, "Strix Halo": 256,
                 "M5 Max": 614, "M5 Ultra": 1200, "H100 SXM": 3350}
active_gb = 4.5   # 8B model at 4-bit, including cache traffic
for device, bw in sorted(bandwidth_gbs.items(), key=lambda kv: -kv[1]):
    print(f"{device:>16s}: <= {bw / active_gb:5.0f} tok/s")
```

Realized speed depends on kernels, but the bound often predicts the
ordering. The DGX Spark and a Strix Halo box have nearly the same bandwidth
and decode at similar rates ([Unified-Memory Machines for Inference](#subsec_hardware-buyers-unified)),
although the Spark costs about twice as much and has far more compute.

![Discrete GPUs pair modest capacity with very high bandwidth; unified-memory machines invert the trade. A rented datacenter GPU (H100) tops the bandwidth axis; nothing on the menu reaches the upper right, where capacity and bandwidth are both high.](img/tools-hardware-menu.svg)

<a id="fig_tools_hardware_menu" name="fig_tools_hardware_menu"></a>

[Figure: Discrete GPUs pair modest capacity with very high bandwidth…](#fig_tools_hardware_menu) places representative machines on these
two axes. They form two families: discrete GPUs, fast but small, and
unified-memory systems, large but slow. The workstation-class RTX PRO 6000
bridges the two at a high price.

### Discrete GPUs for Training <a id="subsec_hardware-buyers-training" name="subsec_hardware-buyers-training"></a>

For many training and fine-tuning workloads, a discrete NVIDIA GPU offers
high memory bandwidth and broad software support, including the frameworks
in this book, FlashAttention, quantization kernels, and the CUDA stack common
on rented machines.

#### The RTX 5070 Ti and the Used RTX 3090 <a id="the-rtx-5070-ti-and-the-used-rtx-3090" name="the-rtx-5070-ti-and-the-used-rtx-3090"></a>

For a first training machine, memory capacity sets the floor. The RTX 5070 Ti
(16 GB GDDR7 at 896 GB/s, 300 W) listed at \$749 at launch and sold for
about \$1,100–1,300 as of November 2026. Sixteen gigabytes runs every
single-GPU notebook in this book, the largest of which peak near 13 GiB, and
holds QLoRA fine-tunes of 7–8B models; a 12 GB card excludes many more
configurations. Memory prices shape the rest of the desktop: 64 GB of DDR5
cost about \$1,000–1,200, about as much as the card. The used RTX 3090
(24 GB at 936 GB/s, about \$1,250–1,450) has more memory and similar
bandwidth, but it draws 350 W, lacks FP8 and FP4 tensor cores, comes without
a warranty, and its used price rose through 2026.

#### The RTX 5090 Workstation <a id="the-rtx-5090-workstation" name="the-rtx-5090-workstation"></a>

When 16 or 24 GB is too little, the next step on a desktop is 32 GB. The
RTX 5090 (32 GB GDDR7 at 1.79 TB/s, 575 W) listed at \$1,999 but sold for
about \$6,000–8,000 new as of November 2026, when supply was scarce. It is the
fastest consumer card: about half the bandwidth of an H100, FP8 and FP4
tensor cores, and enough memory for full fine-tunes up to about 2B
parameters and QLoRA fine-tunes up to about 30B. NVIDIA specifies 1000 W of
system power for it, the chassis must remove 575 W of heat, and the circuit
must carry the whole system. A balanced build ([Figure: A balanced workstation feeds the GPU, stores data and checkpoints…](#fig_tools_workstation))
adds a 16-core CPU, 64–128 GB of RAM, and fast NVMe storage, for roughly
\$8,500–12,500 in all.

![A balanced workstation feeds the GPU, stores data and checkpoints, and sustains power and cooling under load.](img/tools-workstation.svg)

<a id="fig_tools_workstation" name="fig_tools_workstation"></a>

Multi-GPU consumer systems, often built from two to four used 3090s, add up
memory capacity. Data parallelism works over PCIe, but consumer boards offer
one full-bandwidth slot, so builders use Threadripper or EPYC platforms for
their PCIe lanes, and dual power supplies are common. No consumer card since
the 3090 has NVLink, so communication-heavy tensor parallelism scales poorly.
A short rental of a multi-GPU node ([Section 39.3](#sec_cloud_instances)) shows
whether interconnect bandwidth limits the workload before you buy.

### Unified-Memory Machines for Inference <a id="subsec_hardware-buyers-unified" name="subsec_hardware-buyers-unified"></a>

![Discrete GPUs copy between system RAM and VRAM; unified-memory systems share one address space, but capacity and bandwidth remain distinct constraints.](img/tools-memory-path.svg)

<a id="fig_tools_memory_path" name="fig_tools_memory_path"></a>

A second family of machines answers a different question: not how fast you
can train, but how large a model you can *run* at home. These systems give
the GPU direct access to a large pool of LPDDR5X, the memory of laptops and
phones, which offers capacity at a fraction of the bandwidth of GDDR7 or HBM
([Figure: Discrete GPUs copy between system RAM and VRAM; unified-memory…](#fig_tools_memory_path)). The decode bound predicts the trade-off:
large models fit but decode slowly. A mixture-of-experts (MoE) model runs
only a few of its expert networks for each token, so it reads only its
active parameters and decodes faster than a dense model of similar total
size.

Unified-memory machines for local inference (as of November 2026)

<a id="tab_unified_memory" name="tab_unified_memory"></a>

| Machine | Memory | Bandwidth | ≈ Price | Notes |
|---|---|---|---|---|
| AMD Strix Halo mini-PC (Ryzen AI Max+ 395) | 128 GB | 256 GB/s | \$3,400–4,400 | Framework, GMKtec, Minisforum, Beelink, and others; ROCm or Vulkan on Linux |
| NVIDIA DGX Spark (GB10) | 64 or 128 GB | 273 GB/s | \$5,000 (64 GB, from OEM partners), \$6,950 (128 GB) | CUDA-native Blackwell; strong prefill; up to four units cluster over ConnectX-7 |
| Mac Studio M5 Max | up to 128 GB | 614 GB/s | from \$2,500 | MLX ecosystem; base model has 36 GB at 460 GB/s |
| Mac Studio M5 Ultra | 96–512 GB | 1.2 TB/s | from \$5,500 | the most memory and bandwidth in this class |
| MacBook Pro M5 Max | up to 128 GB | 614 GB/s | from \$3,600 | the M5 Max in a laptop; base model has 36 GB at 460 GB/s |

Community measurements roughly follow the bandwidth ordering. The MoE model
gpt-oss-120b has 117B parameters but uses about 5B of them per token. In llama.cpp
benchmarks it generates about 60 tokens/s on a DGX Spark and about 50 on
Strix Halo, and reviewers of the M5 Ultra report about 115–120 with Ollama
and MLX. A dense
70B model at 4 bits reads about 40 GB per token, so the bound alone keeps it
below 7 tokens/s on the Spark and Strix Halo and below 30 on the M5 Ultra.
The machines differ more in prefill: in the same llama.cpp benchmarks the
Spark's tensor cores process a 2,048-token prompt about two and a half times
faster than Strix Halo. The software stack matters too (CUDA on the Spark,
ROCm or Vulkan on Strix Halo, MLX on Apple machines), so measure the models
you care about.

### Workstation GPUs <a id="subsec_hardware-buyers-top-end" name="subsec_hardware-buyers-top-end"></a>

A buyer who needs both capacity and bandwidth, for example to fine-tune a 70B
model at home, reaches the workstation class. The RTX PRO 6000 Blackwell
packs 96 GB of GDDR7 at the 5090's 1.79 TB/s. It launched in 2025 at
\$8,565, and NVIDIA's store listed it at \$16,000 as of November 2026. A
300 W Max-Q variant with the same memory lets four cards share one chassis.
Two cards hold 192 GB, enough for unquantized 70B inference and 70B LoRA
fine-tunes; four hold 384 GB, enough for MoE models of several hundred
billion parameters at 4 bits. Workstation cards lost NVLink after the Ampere
generation, so traffic between cards travels over PCIe 5.0 at about 64 GB/s
per direction, nearly thirty times slower than each card's own memory.
Data-parallel and pipeline-parallel workloads tolerate this; tensor
parallelism slows down.

Against such a budget, price the alternative. The \$64,000 of four cards
rents about 32,000 H100-hours at a marketplace rate of \$2 per hour
([Table: GPU rental snapshot, on-demand, per GPU (November 2026)](#tab_cloud_prices)). A purchase breaks even after the number of
productive hours whose rental would cost the purchase price:

<a id="hardware-break-even" name="hardware-break-even"></a>

```python
purchase = 10500.0                  # an RTX 5090 workstation, Nov. 2026
rental_per_productive_hour = 2.00   # H100 marketplace rate
print(f"{purchase / rental_per_productive_hour:.0f} "
      "productive hours to break even")
```

At eight productive hours a day, 5,250 hours take about 1.8 years,
and a machine at home idles more than its owner expects. Electricity, resale
value, and the speed difference between the machines change the count
([Exercise: Break-even with operating costs](#ex_hardware-break-even)). On the other side are privacy, no queue,
and the value of hardware you can take apart.

### Sources for Current Numbers <a id="subsec_hardware-buyers-current" name="subsec_hardware-buyers-current"></a>

The prices above will change, and newer measurements still need
cross-checking. For build advice and street prices, see
[r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) (hardware megathreads)
and the [Level1Techs forum](https://forum.level1techs.com/) (multi-GPU build
logs, Strix Halo notes); for reviews of Strix Halo boxes, the DGX Spark, and
used servers, [ServeTheHome](https://www.servethehome.com/); for comparable
numbers, the benchmark threads in the
[llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions),
which run `llama-bench` on the same model files across many machines. Tim
Dettmers' [guide](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/),
last updated in 2023, offers a workload-based method rather
than current part recommendations. Many search results for GPU questions are
machine-generated pages that quote estimated or invented benchmarks. Trust
datasheets, named reviewers, and numbers that pass the decode-bound check.

### Summary <a id="summary-4" name="summary-4"></a>

Hardware selection starts from the binding physical constraint: memory capacity decides what runs at all, memory bandwidth sets autoregressive decode speed (predicting token generation to within a factor of two), and compute throughput sets training and prompt-prefill speed. As of November 2026, a 16 GB RTX 5070 Ti (about \$1,100–1,300) serves as an entry discrete training card, a 32 GB RTX 5090 (about \$6,000–8,000) anchors a high-end desktop with substantial power and cooling demands, and used RTX 3090s trade warranty and newer tensor formats for 24 GB of capacity. Unified-memory systems (Strix Halo, DGX Spark, and Apple silicon) invert that trade-off by offering large capacity at lower bandwidth, making sparse mixture-of-experts models especially attractive while prompt prefill separates machines of similar bandwidth. Workstation cards in the 96 GB RTX PRO 6000 class bridge both families at five-figure prices, which should always be weighed against equivalent rented cloud hours. Date every price you rely on, and cross-check empirical numbers against datasheets and primary community benchmarks rather than synthetic search pages.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_hardware-training-memory" name="ex_hardware-training-memory"></a>[code] **Training memory.** `training_memory_gib` charges every
   parameter 2 bytes of weights, 2 bytes of gradients, and 8 bytes of
   optimizer state, and it adds fixed amounts for activations and
   workspace.
    1. Mixed-precision training with Adam, as counted by
       Rajbhandari et al. (2020), keeps 16 bytes per
       parameter. Which tensor do the defaults of `training_memory_gib`
       leave out, and how does adding it change the estimate for the 7B
       model? Under both counts, find the largest model whose full
       fine-tune fits on cards with 16, 24, 32, and 96 GB, treating a
       card's GB as GiB.
    1. LoRA (Hu et al., 2021) freezes the pretrained weights
       and trains small adapter matrices beside them. QLoRA
       (Dettmers et al., 2023) also stores the frozen
       weights in 4 bits, plus 0.127 bits per parameter of quantization
       constants. Give `training_memory_gib` an argument for the trainable
       fraction of the parameters: a frozen parameter costs only its
       stored bytes, and a trainable one costs weights, gradients, and
       optimizer state as before. Evaluate the function for an 8B model
       with 1% trainable parameters and the default activation and
       workspace terms, once for LoRA with frozen bf16 weights and once for
       QLoRA. Which of the two fine-tunes fits on a 16 GB card? Which term
       is the largest in the one that fits?
    1. The activation term is not a constant: it grows with the number of
       tokens per step. With per-block activation
       checkpointing ([Activation Checkpointing](19_chapter_computational-performance.md#subsec_mp-checkpointing)), a model keeps
       only the input of each block, $d$ bf16 values per token, plus the
       activations of one
       block during its recomputation, which this sub-problem ignores. Give
       the QLoRA fine-tune of the second sub-problem the shape of Llama 3.1
       8B (Grattafiori et al., 2024): 32 blocks of width
       $d = 4096$ and a vocabulary of 128,256 tokens. How many tokens per
       step fit into the memory that the 16 GB card leaves for activations?
    1. The output layer also keeps one bf16 logit per vocabulary entry and
       token for the loss. How many tokens per step fit once the logits
       count as well? Compare the logit bytes per token with the bytes of
       the block inputs per token.

1. <a id="ex_hardware-context-decode" name="ex_hardware-context-decode"></a>**Context length and decode.** Every decode step reads the KV cache of
   all earlier tokens as well as the weights, which is why the code that
   defines `bandwidth_gbs` charges an 8B model at 4 bits
   `active_gb = 4.5` GB per token. A model with $L$ layers and
   $H_\textrm{kv}$ key-value heads of dimension $d_h$ stores
   $2 L H_\textrm{kv} d_h$ values per token of context, one key and one
   value per head and layer ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)). Llama 3.1 8B
   (Grattafiori et al., 2024) has 32 layers and 8
   key-value heads of dimension 128, and it keeps its cache in bf16.
    1. Compute the cache bytes per token. Which context length does the
       0.5 GB of cache traffic in `active_gb` correspond to?
    1. Bound the decode rate on the RTX 5070 Ti and on the M5 Ultra at
       contexts of 4K, 32K, and 128K tokens, and give the share of the
       cache in the bytes read per token. At which of these contexts do
       the weights and the cache still fit on the 16 GB card?
    1. Quantizing the weights from bf16 to 4 bits divides their bytes
       by 4. By what factor does it raise the decode bound at 4K tokens, and
       by what factor at 128K tokens? What does this imply for a buyer
       whose workload uses long contexts?

1. <a id="ex_hardware-moe-decode" name="ex_hardware-moe-decode"></a>**Mixture-of-experts decode.** A mixture-of-experts (MoE) model stores
   many expert networks but runs only a few of them for each token, so a
   decode step reads only the *active* parameters. Take a 30B-A3B model,
   with 30 billion parameters of which 3 billion are active per token, and
   a dense 30B model, both with 4-bit weights. Ignore the KV cache.
    1. Use [Eq. 39.4.1](#eq_hardware-buyers-decode) to bound the decode rate of
       both models on every machine in [Table: Unified-memory machines for local inference (as of November 2026)](#tab_unified_memory). Which
       machines decode each model faster than 20 tokens/s, a common
       threshold for interactive use?
    1. A dense 3B model at 4 bits reads as many bytes per token as the
       MoE. What does the MoE cost a buyer that the dense 3B model does
       not? Which cards in `bandwidth_gbs` can run the MoE?
    1. The model card of gpt-oss-120b (OpenAI, 2025) counts 114.71B
       parameters in the experts of its 36 MoE layers, 0.96B attention
       parameters, and 1.16B parameters in its untied embedding and output
       matrices, which have equal size. Each layer has 128 experts, of which
       a token uses 4. The experts are stored in MXFP4 at 4.25 bits per
       parameter, and all other weights in bf16. Compute the bytes that a
       decode step reads, given that the embedding lookup reads a single
       row. Bound the decode rate on the DGX Spark and on Strix Halo, and
       compare the bounds with the llama.cpp rates that
       [Unified-Memory Machines for Inference](#subsec_hardware-buyers-unified) reports.
    1. The measured rate on the DGX Spark exceeds your bound. The llama.cpp
       model file behind it takes 59.02 GiB for 116.83B parameters. What
       does its size imply about the format of the weights outside the
       experts? Recompute the bytes per decode step and the fraction of
       each bound that the measured rates achieve. What does the comparison
       between the DGX Spark and Strix Halo say about bandwidth as a
       predictor of decode speed?

1. <a id="ex_hardware-break-even" name="ex_hardware-break-even"></a>[code] **Break-even with operating costs.** The code that computes the
   break-even divides `purchase` by
   `rental_per_productive_hour`, the rental price of the work that the
   owned machine does in one productive hour.
    1. An owned machine also draws electricity in every productive hour,
       and it can be resold afterwards. Write the break-even condition for
       a purchase price $C$, a resale value $R$, a wall power $p$ under
       load, an electricity price $e$ per kWh, and a rental price $r$ per
       productive hour, and solve it for the number of productive hours
       $H$.
    1. Evaluate $H$ for the RTX 5070 Ti desktop of
       [Discrete GPUs for Training](#subsec_hardware-buyers-training) at \$3,000, with a resale
       value of \$800 after three years and 450 W at the wall, against a
       marketplace RTX 4090 of [Table: GPU rental snapshot, on-demand, per GPU (November 2026)](#tab_cloud_prices) at \$0.35 per
       hour, with electricity at \$0.20 per kWh. Assume that the 5070 Ti
       completes 70% of the work of a 4090 per hour. How many years of
       eight productive hours per day does $H$ take?
    1. The code compares a 5090 box with an H100-class rental price, which
       counts an hour on either machine as the same amount of work. Use
       [Table: Four widely deployed GPUs](19_chapter_computational-performance.md#tab_gpu_specs) to estimate how much more work an H100 does
       per hour in compute-bound training and in bandwidth-bound decode.
       Recompute $H$ for both workloads with the 5090 build of
       [Discrete GPUs for Training](#subsec_hardware-buyers-training) at the midpoint of its
       price range, without resale, and with 900 W at the wall.

1. **Prefill versus decode.** ● A request first processes its prompt
   (prefill) and then generates its answer token by token (decode).
   [Unified-Memory Machines for Inference](#subsec_hardware-buyers-unified) reports that gpt-oss-120b
   decodes at about 60 tokens/s on the DGX Spark and at about 50 tokens/s
   on Strix Halo. Assume that prefill runs at 2,400 prompt tokens/s on the
   DGX Spark and at 1,000 prompt tokens/s on Strix Halo, and that every
   answer has 500 tokens.
    1. Compute the time to the first token and the total time of a chat
       request with a 500-token prompt and of a coding-agent request with a
       30,000-token prompt on both machines. By what factor is the DGX
       Spark faster for each request? The 128 GB Spark costs about twice as
       much as a Strix Halo box ([Table: Unified-memory machines for local inference (as of November 2026)](#tab_unified_memory)). For which
       workload is the higher price easier to justify?
    1. Count 2 FLOPs per active parameter and token, for the 5.13B active
       parameters of gpt-oss-120b (OpenAI, 2025), and ignore the
       FLOPs of the attention scores. Convert both prefill rates into
       sustained FLOP/s.
    1. A prefill that processes its prompt in chunks of 512 tokens reads
       every weight that some token of the chunk uses, once per chunk.
       Assume that every token picks its 4 experts of a layer uniformly at
       random from the 128, independently of the other tokens. How many
       distinct experts of a layer does a chunk read on average? Use the
       accounting of problem [Mixture-of-experts decode](#ex_hardware-moe-decode)c to compute
       the bytes that one chunk reads, and bound the prefill rate of each
       machine by its bandwidth. Which machine could reach its assumed
       prefill rate with chunks of 512 tokens? What does this imply about
       the chunk size of the DGX Spark measurement?
    1. How does the bandwidth bound on prefill of the DGX Spark change with
       chunks of 2,048 tokens? Why does an MoE model need longer chunks
       than a dense model with the same active parameters before its
       prefill becomes compute-bound?

1. [extended] **Calibrating the decode bound.** ●● The summary states that
   [Eq. 39.4.1](#eq_hardware-buyers-decode) predicts generation speed to within
   a factor of two. Test this claim on hardware that you can access, and
   replace the bound by a calibrated model. A laptop CPU suffices, because
   llama.cpp runs on CPUs.
    1. Measure the bandwidth that your machine sustains on a large
       streaming copy, and compare it with the bandwidth of its datasheet.
    1. Use `llama-bench` from llama.cpp to measure the decode rate of at
       least six configurations that span model size and weight format,
       for example dense models with 1B, 3B, and 8B parameters at 4 and
       8 bits, and one MoE model. Compute the bytes that each
       configuration reads per token from its parameter counts and format,
       and plot the measured rates against the bound.
    1. Fit the model
       $1/\textrm{rate} = t_0 + \textrm{bytes}/(\eta \beta)$, with $\beta$
       the bandwidth of the first sub-problem, to estimate the fraction
       $\eta$ of the bandwidth that decoding achieves and a fixed time
       $t_0$ per token. Which configurations deviate most from the fit,
       and why?
    1. Predict the decode rate of one configuration that the fit did not
       use, and of one configuration at a context of 16K tokens, adding
       the cache bytes of problem [Context length and decode](#ex_hardware-context-decode). Measure both, and
       compare your prediction errors with the factor of two of the
       summary and with a published number for your hardware from the
       sources of [Sources for Current Numbers](#subsec_hardware-buyers-current).

[Discussions](https://d2l.discourse.group/t/36844)

## Ecosystem <a id="sec_software_ecosystem" name="sec_software_ecosystem"></a>

Most models in this book were trained from scratch, on Fashion-MNIST or on
*The Time Machine*, so that every step stayed visible. A real project rarely
starts that way. It starts from someone else's work: a pretrained checkpoint,
a public dataset, the code released with a paper. Suppose you want a model
that sorts the support tickets of a small company. A search of the Hugging
Face Hub for text classifiers returns more than a hundred thousand
candidates, each with a download count and many with a model card and a
benchmark score. Which one should you try first? Will its reported score
hold on your tickets? And will the model you load next year be the one you
evaluated today?

These are questions about evidence and identity rather than about training.
Answering them means treating external artifacts the way a software engineer
treats dependencies: find them where the community keeps them, judge them by
measurements on your own task and not by rankings alone, and record which
version you used and under which license. Without that record a result
cannot be reproduced. A checkpoint downloaded in good faith can also run
code on your machine unless its file format is checked first. This section
follows the hardware sections because the choice of a model and the choice
of a machine constrain each other. We look first at where models, datasets
and papers are found, then at how to read benchmarks and leaderboards, at a
few sources that keep a practitioner informed, and finally at how to pin, check and license what we download.

### Sources of Models, Data, and Papers <a id="sources-of-models-data-and-papers" name="sources-of-models-data-and-papers"></a>

#### Models <a id="models" name="models"></a>

The [Hugging Face Hub](https://huggingface.co/models) listed more than three
million public models as of November 2026. Each model lives in a Git
repository, with a model card and integrations with the libraries used in
this book. Popularity does not establish suitability, so search by task,
check recency and download counts, and read the model card. Several other sources complement the Hub:

* [ModelScope](https://modelscope.cn/), Alibaba's hub, hosts a large part of
  the Chinese open-model ecosystem, with more than 280,000 models as of
  November 2026.
* [Kaggle Models](https://www.kaggle.com/models) hosts curated weights wired
  into Kaggle's competition and notebook infrastructure
  ([Section 39.2](#sec_hosted_notebooks)).
* The [Ollama library](https://ollama.com/library) is a short, curated list
  of models packaged for a local runtime ([Section 39.7](#sec_model_serving)).
* [`timm`](https://huggingface.co/timm) provides a broad collection of
  vision backbones, and [Civitai](https://civitai.com/) hosts community
  image-generation checkpoints and LoRA adapters.

#### Datasets <a id="datasets" name="datasets"></a>

[Hugging Face Datasets](https://huggingface.co/datasets) (more than a
million public datasets as of November 2026) and
[Kaggle](https://www.kaggle.com/datasets) cover most supervised needs. For
pretraining-scale text, the lineage runs from raw
[Common Crawl](https://commoncrawl.org/) through filtered derivatives.
[FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) held 15
trillion tokens at its 2024 release and more than 18.5 trillion after later
versions added newer crawls, and the multilingual FineWeb2 applies the
same pipeline to more than 1,000 languages. FineWeb is now a common open
baseline for pretraining, the role that C4 played after its release with T5
in 2019. For image–text pairs,
[DataComp](https://www.datacomp.ai/) provides an alternative to LAION with
an emphasis on controlled dataset construction and evaluation. Older and
very large corpora are sometimes available only through
[Academic Torrents](https://academictorrents.com/). Whatever the source,
datasets have versions, licenses and documented failure modes, just as
models do. Read a dataset's documentation before adopting it.

#### Papers and Code <a id="papers-and-code" name="papers-and-code"></a>

New work appears first on [arXiv](https://arxiv.org/list/cs.LG/recent).
[Hugging Face Papers](https://huggingface.co/papers) curates a daily front
page and links papers to their code. It took over that role when Papers with
Code, for years the index from papers to code and benchmarks, closed in July
2025; its address now redirects there, and its historical data survives
as a frozen [archive](https://github.com/paperswithcode/paperswithcode-data).
The episode is a reason not to make a project depend on one external index.
[Semantic Scholar](https://www.semanticscholar.org/) and
[alphaXiv](https://www.alphaxiv.org/) help with search and discussion.
Released code usually lives on GitHub, where issue history, recent commits
and reported reproductions are evidence beyond the paper itself.

### Benchmarks and Leaderboards <a id="benchmarks-and-leaderboards" name="benchmarks-and-leaderboards"></a>

A leaderboard ranks models by one measurement, and a project needs a model
that does well on another, its own task. A static benchmark also ages:
models saturate it, or its questions leak into training data. Two
retirements show both. The Open LLM Leaderboard, which ran fixed benchmarks
on more than ten thousand open models, replaced its benchmarks in 2024 after
models saturated them and was retired in 2025.
In February 2026 OpenAI stopped reporting SWE-bench Verified, a set of real
GitHub issues for coding agents, citing contamination and tests that reject
correct fixes, and recommended the harder
[SWE-bench Pro](https://labs.scale.com/leaderboard/swe_bench_pro) instead. Model
selection therefore combines several kinds of evidence:

* [Arena](https://arena.ai/), formerly LMArena and Chatbot Arena, ranks
  models by blind pairwise human preference. It measures what users of the
  site prefer on average, which may differ from what the target task needs.
* [LiveBench](https://livebench.ai/) limits contamination by releasing new
  questions regularly and withholding the newest ones.
* Capability benchmarks such as [SWE-bench](https://www.swebench.com/) for
  coding agents follow a benchmark-per-capability pattern; mathematics, long
  context and safety have their own.
* [Artificial Analysis](https://artificialanalysis.ai/) measures quality,
  price and latency across models and providers.
* [OpenRouter rankings](https://openrouter.ai/rankings) order models by the
  number of tokens customers send them, a revealed preference that is most
  instructive where it disagrees with the quality leaderboards.

After forming a shortlist, build a small evaluation set from the target task
and run each candidate on it. On the target task, models that sit next to
each other on a leaderboard often differ by much more than their leaderboard
scores do, and not always in the same order. The evaluation discipline used throughout this book
(held-out data, meaningful baselines, error analysis) applies to *choosing*
models just as it does to training them.

### Information Sources <a id="information-sources" name="information-sources"></a>

New models, papers and tools appear daily, and nobody can read every
announcement. A small, deliberate set of sources is easier to judge than a
continuous stream. One workable set, as of November 2026:

* [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/), a community that
  reports open-weight releases, quantizations, hardware measurements and
  reproduction attempts.
* The daily selection of Hugging Face Papers instead of the hundreds of
  papers that arXiv receives each day.
* One newsletter, such as Andrew Ng's
  [*The Batch*](https://www.deeplearning.ai/the-batch/), Jack Clark's
  [*Import AI*](https://importai.substack.com/), or Sebastian Raschka's
  [*Ahead of AI*](https://magazine.sebastianraschka.com/).
* The [GPU MODE](https://github.com/gpu-mode/lectures) lectures and
  community for systems, and the
  [EleutherAI community](https://www.eleuther.ai/community) for open research.

Social media is where labs announce results. Use it to discover them, and
cite the paper or the model card instead. The introduction of this chapter ([Chapter 39](#chap_appendix_tools))
lists long-form references.

### Managing External Artifacts <a id="managing-external-artifacts" name="managing-external-artifacts"></a>

#### Pinned Revisions <a id="pinned-revisions" name="pinned-revisions"></a>

A model is more than its weights. The tokenizer, preprocessing,
configuration, license and revision all determine whether a result can be
reproduced ([Figure: A reusable model artifact combines configuration, weights…](#fig_tools_model_artifact)).

![A reusable model artifact combines configuration, weights, preprocessing, documentation, and an immutable revision.](img/tools-ecosystem-artifact.svg)

<a id="fig_tools_model_artifact" name="fig_tools_model_artifact"></a>

Hub repositories are Git repositories, and the branch `main` moves when the
owner pushes a commit. To load the same files tomorrow, download a specific
commit:

```text
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="organization/model-name",
    revision="0123456789abcdef",          # an immutable commit, not main
    allow_patterns=["*.json", "*.safetensors"],
)
```

A small manifest records the model identity explicitly. In production, add
file hashes, library versions and an evaluation record:

<a id="software-ecosystem-manifest" name="software-ecosystem-manifest"></a>

```python
from dataclasses import asdict, dataclass
import json

@dataclass(frozen=True)
class Artifact:
    repository: str
    revision: str
    task: str
    license: str
    parent: str | None = None

artifact = Artifact(repository="organization/model-name",
                    revision="0123456789abcdef",
                    task="text-generation", license="apache-2.0")
print(json.dumps(asdict(artifact), indent=2))
```

The same pinning applies to *derived* artifacts. A LoRA adapter without the
revision of its base model is incomplete, and a quantized conversion (GGUF
or AWQ, see [Section 39.7](#sec_model_serving)) is a new artifact whose numerical
fidelity to the source must be checked. The field `parent`
of `Artifact` records the artifact that a derived one was made from.

#### Security and Licenses <a id="security-and-licenses" name="security-and-licenses"></a>

A downloaded model is an input to your software supply chain, with the same
security and licensing questions as any third-party library:

* Prefer **safetensors**, a container that holds only tensors. Legacy
  pickle-based checkpoints can execute arbitrary code when loaded. The Hub
  scans such files for known malicious patterns, which reduces the risk but
  does not remove it.
* `trust_remote_code=True` runs Python from the repository on your machine.
  Read and pin that code, and use the flag only when the architecture
  requires it.
* "Open" spans a wide range of licenses: permissive Apache or MIT weights,
  acceptable-use licenses with commercial thresholds, research-only releases,
  and gated models whose terms you accept per account. Record the license of
  the pinned revision, since a repository can change its license between
  revisions.
* Hub clients cache every file they download, and tens to hundreds of
  gigabytes in `~/.cache/huggingface` are common. `hf cache ls` lists the
  cache, `hf cache rm` deletes a repository or revision, and `hf cache prune`
  removes revisions that no branch or tag points to any longer, along with
  incomplete downloads.

With these habits, a model found on a hub becomes a dependency you can
justify, reproduce and audit. What they do not settle is whether the model
is good enough for your task; only an evaluation on your own data answers
that, and the exercises below show how large such an evaluation must be to
separate two models.

### Summary <a id="summary-5" name="summary-5"></a>

Pretrained models, datasets and papers are found mostly on the Hugging Face
Hub and its complements, and on arXiv. Preference rankings,
contamination-resistant benchmarks, capability benchmarks and
price-and-latency data each measure something different, and benchmarks are
retired as models saturate or memorize them, so no single leaderboard
settles a choice. The choice of a
model rests on a small evaluation built from your own task, with error bars.
Every external artifact is a supply-chain dependency: pin its revision,
prefer safetensors, review remote code, and record its license and parent.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_software-ecosystem-rating-gaps" name="ex_software-ecosystem-rating-gaps"></a>**Rating gaps on the Arena.** Arena (formerly LMArena) fits the Bradley–Terry model
   of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) to pairwise votes
   (Chiang et al., 2024) and reports the scores on the Elo
   scale. Ignoring ties, model A then beats model B with probability
   $$P(A \succ B) = \frac{1}{1 + 10^{-(R_A - R_B)/400}},$$
   where $R_A$ and $R_B$ are the reported scores.
    1. Compute this probability for score gaps $R_A - R_B$ of 10, 20, 50,
       and 100 points.
    1. Linearize $P(A \succ B)$ around $R_A = R_B$, and show that a gap
       $R_A - R_B$ estimated from $v$ independent votes between two models
       of similar strength has a standard error of about $347/\sqrt{v}$
       points. How many votes are needed before a 20-point gap lies two
       standard errors from zero?
    1. Model A leads model B by 20 points over all votes. On the 10% of the
       votes cast on prompts that resemble your task, B wins 60%. What is
       A's win rate on the remaining votes? What does the result imply for
       choosing between A and B?

1. **What a revision pins.** A Hugging Face repository can be addressed
   by the branch `main`, by a tag such as `v1.0`, by a pull-request ref
   such as `refs/pr/3`, or by a 40-character commit hash.
    1. Which of these identifiers always refer to the same files, and
       which can refer to different files tomorrow? Who can move each of
       them? Dataset repositories are addressed the same way, and
       `HuggingFaceFW/fineweb` keeps each earlier version in a branch named
       after it, such as `v1.3.0`. Which identifier of that dataset should a
       training manifest record?
    1. A pinned commit of a repository contains a `config.json` whose
       `auto_map` entry reads
       `"AutoModelForCausalLM": "other-org/shared-code--modeling.MyModel"`.
       With `trust_remote_code=True`, `transformers` then imports
       `modeling.py` from the repository `other-org/shared-code`. Read
       `get_class_from_dynamic_module` in
       `transformers/dynamic_module_utils.py`. Which revision of
       `modeling.py` runs when you pass only `revision` with your commit,
       and what must the manifest therefore record?
    1. Name three inputs that lie outside all the repositories involved
       and still change the outputs of the loaded model when every
       repository is pinned to a commit.

1. [code] **Code on load.** Python's `pickle` rebuilds an object by
   calling whatever callable the object's `__reduce__` method returns,
   with the arguments it returns.
    1. Write a class whose `__reduce__` returns
       `(print, ("code ran during load",))`. Save an instance with
       `torch.save` inside a dictionary that also holds a tensor, and load
       the file with `torch.load` twice: with the default arguments and
       with `weights_only=False`. What happens in each case? Which file of
       the repository `openai-community/gpt2`, which also holds
       `model.safetensors`, `tf_model.h5`, and `flax_model.msgpack`, is read
       by the same unpickling machinery?
    1. With `weights_only=True`, `torch.load` still interprets the pickle
       opcode stream but admits only an allowlist of classes and
       functions. In PyTorch 2.5.1 and earlier this restriction could be
       bypassed, so that loading a crafted file ran arbitrary code
       (CVE-2025-32434). Why does a safetensors loader need no such
       allowlist? Which risks remain when you load a safetensors model
       from a repository you do not trust?

1. <a id="ex_software-ecosystem-pick-task-you-care" name="ex_software-ecosystem-pick-task-you-care"></a>[extended] **Task-specific model selection.** ● Choose a task you know
   well, such as answering support questions in your field or extracting
   fields from documents you handle.
    1. Shortlist three models using Arena or LiveBench, one benchmark
       for the capability your task needs, and Artificial Analysis. Where
       do the rankings disagree? Explain each disagreement by what the
       disagreeing leaderboards measure.
    1. Build an evaluation set from your task. Choose its size with the
       paired-comparison standard-error analysis of
       [Paired Comparisons](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-paired-comparisons) for
       the smallest difference in accuracy that would change your choice.
       Add a random baseline and a simple heuristic baseline, such as the
       most frequent answer or keyword matching.
    1. Run the shortlist and the baselines on the set. Report each score
       with its standard error and each difference between two models
       with its paired standard error. Which differences are resolved, and
       does your ranking agree with the leaderboards?

    *Adapted from Chip Huyen,
    [Machine Learning Systems Design](https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html),
    "Model selection".*

1. [code] **A tensor container from scratch.** ● A safetensors file
   consists of an 8-byte unsigned little-endian integer $N$, an $N$-byte
   UTF-8 JSON header, and a byte buffer. The header maps each tensor
   name to its `dtype` (such as `"F32"` or `"I64"`), its `shape`, and its
   `data_offsets`, a pair `[begin, end)` of byte positions relative to
   the start of the buffer. An optional key `__metadata__` maps strings
   to strings. Tensors are stored in little-endian byte order and
   row-major layout.
    1. Write `save_tensors(path, tensors, metadata)` and
       `load_tensors(path)` for dictionaries of NumPy arrays, using only
       `json`, `struct`, and `numpy`. Check that a round trip reproduces
       the arrays. If the `safetensors` package is installed, also check
       that `safetensors.numpy.load_file` reads your files.
    1. Add an argument to `load_tensors` that loads one named tensor
       through `np.memmap` without reading the rest of the buffer.
    1. Read only the header of `model.safetensors` from revision
       `607a30d783dfa663caf39e06633721c8d4cfcd7e` of `openai-community/gpt2`,
       using two HTTP range requests, and count the stored values from the
       shapes.
       Why does the count exceed the 124 million parameters of GPT-2
       small?
    1. List the checks that a loader must perform before it trusts a
       header from an unknown source. Build one malformed file that
       violates each check, and confirm that your loader rejects all of
       them.

[Discussions](https://d2l.discourse.group/t/36845)

## Distributed Model Training <a id="sec_training_systems" name="sec_training_systems"></a>

The multi-GPU sections of [Chapter 13](19_chapter_computational-performance.md#chap_performance) trained a ResNet and a
GPT on the four GPUs of one machine by giving every GPU a copy of the
model, and worked out how splitting the training state among the GPUs
makes room for a model that no single GPU holds. Models that people
fine-tune for real work are often larger still. A language model with 7
billion parameters, trained with Adam, needs about 112 GB for its weights,
gradients, and optimizer state before it stores a single activation. That
is more than the 80 GB of an H100, and training such a model from scratch
on one GPU would take years.

How do we spread the state and the work of one training run over many
accelerators, possibly in many machines, so that it computes the same
result in less time? Every answer partitions something: the batch, the
training state, the layers, or the sequence. Each partition adds
communication, and every added worker is one more place where the run can
fail. We therefore start from a measured single-device baseline and add
the simplest technique that removes an observed memory or throughput
limit. We order the techniques by the limit each removes, map them to the
libraries that implement them as of November 2026, and end with the
practices that keep a run of several weeks alive.

### Forms of Parallelism <a id="forms-of-parallelism" name="forms-of-parallelism"></a>

#### The Scaling Ladder <a id="the-scaling-ladder" name="the-scaling-ladder"></a>

Each technique below removes a limit of the one before it and adds
communication, so we adopt them in order, the rungs of a *scaling ladder*
([Figure: A practical scaling ladder progresses from one accelerator to…](#fig_tools_training_ladder)).

![A practical scaling ladder progresses from one accelerator to replication, sharding, and composed parallelism.](img/tools-training-ladder.svg)

<a id="fig_tools_training_ladder" name="fig_tools_training_ladder"></a>

1. **One accelerator** establishes the reference: loss curve, tokens or
   examples per second, peak memory, and a checkpoint you can trust.
1. **Data parallelism (DDP)** replicates the model on every GPU, feeds each
   a different slice of the batch, and averages gradients after every
   backward pass. It is the right choice whenever model, gradients, and
   optimizer state fit on one device.
1. **Fully sharded data parallelism (FSDP)**, stage 3 of the ZeRO family,
   shards parameters, gradients, and optimizer state across GPUs and
   gathers each layer only while it is being used
   ([Partitioning the Optimizer State, Gradients, and Weights](19_chapter_computational-performance.md#subsec_mgp-fsdp)). It divides the per-device state memory by
   the number of GPUs and communicates about 1.5 times as much as DDP.
1. **Tensor, pipeline, context, and expert parallelism** split individual
   layers, groups of consecutive layers, the sequence dimension, and the
   experts of a mixture of experts ([Section 11.7](17_chapter_transformers-02-scaling-laws.md#sec_moe)), respectively.
   Large systems compose several of these, because no single axis scales
   far enough on its own.

In PyTorch, DDP and FSDP need a launcher and a wrapper:

```bash
torchrun --standalone --nproc-per-node=4 train.py
```

Inside `train.py`, `DistributedDataParallel(model)` applies DDP and
`fully_shard(model)` from `torch.distributed.fsdp` applies FSDP. This
API, known as FSDP2, stores each sharded parameter as a `DTensor`, and
PyTorch recommends it over the older `FullyShardedDataParallel` wrapper.
In JAX, arrays
carry a `NamedSharding` over a mesh of devices, and `jax.jit` compiles the
collectives that these placements imply
([Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise)).

Tensor parallelism exchanges activations inside every layer, while
pipeline parallelism sends activations only at stage boundaries. In the
Hugging Face *Ultra-Scale Playbook*, based on more than 4,000 runs on up
to 512 GPUs, stretching tensor parallelism from one 8-GPU node to two
typically cost about 43% of throughput, while stretching pipeline
parallelism the same way cost 14% when each step had few microbatches. Keep tensor parallelism inside a node,
where NVLink carries its traffic, and map the highest-volume collectives
to the fastest links.

One identity holds on every rung. The batch size that the optimizer sees is

$$
B_{\textrm{global}} = B_{\textrm{device}} \cdot N_{\textrm{ranks}} \cdot N_{\textrm{accumulation}},
$$

<p align="right">(39.6.1)</p>

<a id="eq_global_batch" name="eq_global_batch"></a>

the per-device batch times the number of data-parallel ranks times the
number of microbatches accumulated per optimizer step. Changing the number
of GPUs without adjusting the per-device batch size or the learning rate
therefore changes the optimization problem. Two further rules concern the
data: distributed samplers must not duplicate examples, and evaluation must
aggregate metrics with the right denominators. Violating either is the
usual reason a multi-GPU run reports a different accuracy.

#### Training Memory <a id="training-memory" name="training-memory"></a>

Most jobs outgrow one GPU because the training state does not fit, so the
first calculation is a memory budget ([Figure: Sharding, checkpointing, accumulation, and offload reduce different…](#fig_tools_training_memory)).

![Sharding, checkpointing, accumulation, and offload reduce different memory terms and introduce different costs.](img/tools-training-memory.svg)

<a id="fig_tools_training_memory" name="fig_tools_training_memory"></a>

Peak training memory is the sum of parameters, gradients, optimizer state,
activations, communication buffers, and allocator overhead. For a model
with 7 billion parameters trained in BF16 with Adam, the parameters and
gradients take 14 GB each and Adam's two FP32 moments take 56 GB. The FP32
master copy of the parameters that mixed-precision training keeps adds
28 GB, for a total of 112 GB, or 16 bytes per parameter. The toy model
below omits that 28 GB master copy (leaving $14 + 14 + 56 = 84\text{ GiB}$ of model state when reusing the GB figures as GiB) and adds
18 GiB of activations and 5 GiB of temporary buffers ($107\text{ GiB}$ in total). It is crude, but it
ranks the strategies correctly, and it needs no GPU to run:

<a id="training-systems-memory-model" name="training-systems-memory-model"></a>

```python
terms_gib = {"parameters": 14.0, "gradients": 14.0, "optimizer": 56.0,
             "activations": 18.0, "temporary": 5.0}

def per_device_gib(world_size=1, shard_state=False, ckpt_activations=False):
    divisor = world_size if shard_state else 1
    state = sum(terms_gib[k] / divisor
                for k in ("parameters", "gradients", "optimizer"))
    activations = terms_gib["activations"] * (0.35 if ckpt_activations else 1)
    return state + activations + terms_gib["temporary"]

for label, cfg in [("1 GPU, plain", (1, False, False)),
                   ("8 GPU DDP + ckpt", (8, False, True)),
                   ("8 GPU FSDP + ckpt", (8, True, True))]:
    print(f"{label:>20s}: {per_device_gib(*cfg):6.1f} GiB/device")
```

Plain training needs 107 GiB, more than an 80 GB H100 holds. DDP with
activation checkpointing still needs 95 GiB on every GPU: it replicates
the 84 GiB of state, and only the activations shrink. FSDP with
checkpointing on eight GPUs divides the state by eight and needs 22 GiB
per device.

Each standard memory technique changes a different term of the sum at a
different cost. **Mixed precision** reduces the bytes used by
selected tensors and operations. **Gradient accumulation** runs a smaller
microbatch per step while keeping the global batch of
[Eq. 39.6.1](#eq_global_batch), which reduces activation memory but not model
state. **Activation checkpointing** recomputes selected activations during
backpropagation; its memory savings and compute overhead depend on which
activations it keeps. **CPU or NVMe offload**, such as DeepSpeed's
ZeRO-Offload, moves state out of device memory and adds host-device
transfers to every step.
**LoRA and QLoRA** train small low-rank adapters instead of all weights,
which removes most gradients and optimizer state; QLoRA also stores the
frozen weights in 4 bits, so a 7B model can be fine-tuned on one 16 GB
card. Combine techniques deliberately: individually sensible optimizations
can interfere with compilation, overlap, or numerics.

### Software Libraries <a id="software-libraries" name="software-libraries"></a>

Beyond one node, few people write these techniques by hand. Libraries
implement them, and the choice among them follows mostly from the scale of
the job. The projects below were maintained and widely used as of November
2026; this layer changes quickly, so check a project's recent releases
before adopting it.

**PyTorch built-ins.** Besides DDP and FSDP2, PyTorch has tensor- and
context-parallel APIs built on `DTensor` and a pipeline-parallel API,
`torch.distributed.pipelining`. Its documentation still marks them as
experimental or alpha. Most higher-level
tools below generate calls to these primitives.

**Hugging Face stack.** `accelerate` launches the same script on DDP,
FSDP2, or DeepSpeed, selected by a configuration file rather than by code
changes; `transformers.Trainer` sits on top of it; `peft` implements LoRA
and QLoRA; and `trl` provides trainers for supervised fine-tuning, DPO, and
GRPO-style reinforcement learning. This stack covers most fine-tuning jobs
on one node or a small cluster.

**DeepSpeed.** ZeRO stages 1–3 (sharding the optimizer state, then the
gradients, then the parameters) plus CPU and NVMe offload. ZeRO introduced
the sharding that FSDP2 now provides natively, and FSDP2 can also offload
state to CPU memory. DeepSpeed remains the usual choice when a job offloads
to NVMe or when another framework builds on it.

**Megatron Core and TorchTitan.** Libraries for large-scale pretraining.
NVIDIA's Megatron Core implements tensor, pipeline, context, and expert
parallelism with FP8 and FP4 training; Megatron-LM is its reference
training stack. TorchTitan is the PyTorch-native counterpart: a compact
reference stack that composes FSDP2 with tensor, pipeline, context, and
expert parallelism, with model definitions that include Llama 3 405B and
DeepSeek-V3 and published measurements on up to 512 GPUs. Both suit
models that need several forms of parallelism at once.

**Fine-tuning front ends.** Unsloth began with fast single-GPU LoRA and
QLoRA through fused kernels and now also covers full fine-tuning, GRPO,
and multiple GPUs; its gains depend on model, sequence length, and
hardware. Axolotl drives full and parameter-efficient fine-tunes on one or
several nodes from one YAML file, with FSDP2 and DeepSpeed backends.
LLaMA-Factory covers a similar range with a web interface. The PyTorch
team's `torchtune` stopped active development in 2025.

**JAX.** MaxText is the reference stack for pretraining and post-training
on TPUs and GPUs. Marin, which trains with Levanter, records its training
runs from raw data to the final model, failed experiments included, and
publishes the code, data pipelines, and logs so that others can reproduce
them.

**Reinforcement-learning post-training.** veRL combines FSDP, FSDP2, or
Megatron training with vLLM or SGLang for generating rollouts. OpenRLHF
builds on Ray, DeepSpeed, and vLLM.

#### Tools by Scale <a id="tools-by-scale" name="tools-by-scale"></a>

Training tools by scale (as of November 2026)

<a id="tab_training_tools" name="tab_training_tools"></a>

| Scale | Typical job | Reach for |
|---|---|---|
| 1 GPU, ≥ 8 GB | LoRA/QLoRA fine-tune ≤ 8B | Unsloth, or PEFT + Trainer |
| 1 node, 2–8 GPUs | full fine-tune up to ~30B, DDP/FSDP2 | Accelerate or Axolotl |
| few nodes | large fine-tune, small pretrain | FSDP2 + torchrun, DeepSpeed |
| many nodes | large-scale pretraining, MoE | Megatron Core, TorchTitan, MaxText |
| RL post-training | GRPO/DPO pipelines | TRL (small), veRL/OpenRLHF (large) |

The model sizes follow from the 16 bytes per parameter of a full
fine-tune: eight 80 GB GPUs hold the state of about 30B parameters with
room for activations. Use the simplest row that meets the measured
constraints, since rows lower in the table need more configuration.

### Fault Tolerance in Long Runs <a id="subsec_training_long_run" name="subsec_training_long_run"></a>

A run that crashes on day ten and cannot resume has produced nothing. As
the number of workers and the duration of a job grow, failures of
hardware, network, and software become routine, so recovery has to be
designed and tested like the rest of training.

* **Checkpoint completely and atomically.** A resumable checkpoint holds
  model and optimizer state, the learning-rate schedule and step count,
  data-loader position, and RNG state. Write to a temporary path and
  rename on completion, so that a crash of the training process mid-write
  cannot destroy the previous checkpoint; keep more than one until
  restore has been tested. Sharded (per-rank) checkpoints avoid
  gathering a model larger than any single host's memory.
* **Drill the recovery.** Kill the job deliberately, restore on fresh
  workers, and check that loss, step count, and data position continue as
  if nothing happened. Test recovery before relying on spot-priced
  instances ([Section 39.3](#sec_cloud_instances)), whose savings depend on
  resuming after every interruption.
* **Keep the accelerators supplied with data.** Profile data loading
  separately from compute: storage reads, decoding and augmentation,
  tokenization, and host-to-device transfer. A GPU that waits for input
  delivers low throughput, and adding GPUs to a data-bound job increases
  contention without increasing speed.
* **Monitor convergence as well as speed.** A high token rate says nothing
  about the loss. Log both, plus the time spent in collectives and in
  checkpointing. Debug distributed failures by
  reproducing them on one process, then on one node, then on many, with
  rank and host on every log line.

These practices make a run restartable, but every checkpoint and restart
still costs time; the exercises work out how that cost sets the best
checkpoint interval for a given failure rate.

### Summary <a id="summary-6" name="summary-6"></a>

Distributed training partitions the batch, the training state, the layers, or the sequence across workers. Starting from a measured single-GPU baseline, use DDP while model state fits in memory, move to FSDP or ZeRO when it does not, and add tensor, pipeline, context, or expert parallelism only when model scale requires them, keeping communication-heavy tensor parallelism inside an NVLink node. Because peak memory is a sum of distinct terms, sharding, activation checkpointing, gradient accumulation, host offload, and LoRA each shrink a specific term at a predictable cost in communication, recomputation, or transfer time. As of November 2026, common choices are Unsloth or PEFT on a single GPU, Accelerate or Axolotl with FSDP2 on a single node, Megatron Core, TorchTitan, or MaxText for multi-node pretraining, and TRL or veRL for reinforcement-learning post-training. Multi-week runs finish reliably when checkpoints are complete and written atomically, recovery is drilled ahead of time, data pipelines keep pace with compute, and convergence is logged alongside throughput.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_training-systems-global-batch" name="ex_training-systems-global-batch"></a>**Global batch size.** A pretraining job uses sequences of 4,096
   tokens and a global batch of $2^{22} \approx 4.2$ million tokens, that
   is, 1,024 sequences per optimizer step. Each GPU holds at most 4
   sequences per microbatch.
    1. For $N_{\textrm{ranks}} \in \\{32, 64, 128, 256\\}$, choose
       $B_{\textrm{device}}$ and $N_{\textrm{accumulation}}$ in
       [Eq. 39.6.1](#eq_global_batch) so that the global batch stays at 1,024
       sequences with as few accumulation steps as possible. What is the
       largest world size that can train with this global batch under data
       parallelism alone?
    1. Let a microbatch of 4 sequences take time $t_{\textrm{mb}}$, and let
       the gradient all-reduce at the end of each optimizer step take time
       $t_{\textrm{ar}}$, without overlap. Write the time per optimizer step
       and the tokens per second per GPU as functions of
       $N_{\textrm{ranks}}$. For $t_{\textrm{ar}} = 2t_{\textrm{mb}}$, by
       what factor does the time to train on a fixed number of tokens
       shrink when the world size doubles from 32 to 64, and from 128 to
       256? What limits the speedup as the world size grows?
    1. A colleague moves the job from 64 to 128 GPUs and keeps
       $B_{\textrm{device}}$ and $N_{\textrm{accumulation}}$. How do the
       global batch and the number of optimizer steps for a fixed number of
       tokens change? For adaptive methods such as Adam,
       [Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size) scales the learning rate with the square
       root of the batch, $\eta(b) = \sqrt{b/b_0}\\,\eta_0$, where $\eta_0$
       is tuned at batch size $b_0$. Which learning rate does this rule
       suggest if the larger batch is kept, and what happens to a warmup
       that is specified in steps?

1. <a id="ex_training-systems-padded-evaluation" name="ex_training-systems-padded-evaluation"></a>[code] **Padded evaluation shards.** An evaluation set of 10,001
   examples is evaluated on 8 ranks, and rank $r$ iterates over
   `DistributedSampler(dataset, num_replicas=8, rank=r, shuffle=False)`.
   Because `num_replicas` and `rank` are passed explicitly, one process can
   construct the samplers of all ranks without starting a process group.
    1. Collect the indices of all 8 samplers for
       `dataset = list(range(10001))`. How many indices are there, which
       examples occur twice, and by how many percentage points can the
       duplicates shift the measured accuracy at most?
    1. Repeat with `drop_last=True`. Which examples are never evaluated?
    1. Write an exact evaluation in which the ranks partition the 10,001
       examples without padding, each rank counts its correct predictions
       and its examples, and the ranks combine the counts with
       `torch.distributed.all_reduce`. Test the reduction in one process by
       simulating the 8 ranks with random predictions and replacing the
       all-reduce by a sum over the ranks. Why is the mean of the 8
       per-rank accuracies not exact for these shards?

1. <a id="ex_training-systems-resume-parity" name="ex_training-systems-resume-parity"></a>[code] **Resume parity.** A resumed run is correct when it computes the
   same parameters as an uninterrupted one. Build a small experiment on the
   CPU: a two-layer MLP with dropout, trained on 1,024 random examples with
   20 features by Adam with a `LambdaLR` warmup schedule. The examples come
   from a `DataLoader` with batch size 32 and `shuffle=True`, whose
   shuffling is seeded per epoch by its own `torch.Generator`.
    1. Train for 64 steps without interruption. In a second run, train for
       40 steps, save a checkpoint, rebuild the model, optimizer,
       scheduler, and data loader from a different seed, restore the
       checkpoint, and train for the remaining 24 steps. Make the final
       parameters of both runs bitwise identical. Which object of this
       experiment holds each piece of state that
       [Fault Tolerance in Long Runs](#subsec_training_long_run) lists, and how does the restore
       resume the data loader in the middle of an epoch?
    1. Omit each piece of state from the restore in turn, and report the
       largest parameter difference after the 64 steps. Which omissions
       would show in a loss curve, and which would go unnoticed?
    1. Simulate a crash during `torch.save` by writing only the first half
       of a checkpoint's bytes to its final path, and load the file. Then
       write each checkpoint to a temporary file in the same directory and
       move it into place with `os.replace`. Why does the final path hold a
       complete checkpoint, the previous one or the new one, whenever the
       training process crashes during the second procedure? A power loss
       can leave the rename on disk before the file's contents. Which calls
       does the procedure need so that it also survives a power loss?

1. <a id="ex_training-systems-optimizer-offload" name="ex_training-systems-optimizer-offload"></a>**Optimizer offload.** ● ZeRO-Offload
   (Ren et al., 2021) keeps 16-bit parameters on
   the GPU for the forward and backward passes, and keeps FP32 master
   parameters and Adam's two moments in host memory, where the CPU performs
   the update. Each step sends the 16-bit gradients to the host and the
   updated 16-bit parameters back. The paper uses FP16, which has the same
   size as BF16. Consider a 7B model on one GPU that
   sustains 400 TFLOP/s, connected over PCIe at 50 GB/s in each direction
   to a host whose memory delivers 200 GB/s.
    1. Compute the time per step of the two transfers, run one after the
       other.
    1. The update on the CPU is limited by memory traffic. Count the bytes
       per parameter that an Adam update reads and writes in this layout,
       and estimate the time of the update.
    1. A forward and backward pass costs about $6N$ FLOPs per token for a
       model with $N$ parameters ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)). How many
       tokens must a step contain so that the transfers and the update
       take less than 20% of the step time when nothing overlaps?
    1. The one-step delayed parameter update of ZeRO-Offload computes the
       update from the gradients of step $k$ on the CPU while the GPU runs
       the forward and backward passes of step $k + 1$ with the parameters
       that the gradients of step $k - 1$ produced. Under which condition
       does the update then cost no time? What does the delay change about
       the optimization?

1. <a id="ex_training-systems-elastic-resume" name="ex_training-systems-elastic-resume"></a>**Resumption on fewer workers.** ● A job trains with FSDP on 64 ranks with
   $B_{\textrm{device}} = 4$ sequences and $N_{\textrm{accumulation}} = 4$,
   writes sharded checkpoints, and must resume on 48 ranks after losing two
   nodes.
    1. Sort the contents of a resumable checkpoint, as listed in
       [Fault Tolerance in Long Runs](#subsec_training_long_run), into state that is the same on
       every rank and state that differs between ranks. For each per-rank
       item, state what the restore must do when the number of ranks
       changes.
    1. Show that no choice of $B_{\textrm{device}}$ and
       $N_{\textrm{accumulation}}$ on 48 ranks reproduces the global batch
       of 1,024 sequences. Compare two remedies, a different global batch
       and unequal microbatches across the ranks, by what each changes
       about the optimization and what each requires of the loss
       normalization.
    1. Design a data order for which the resumed run sees every remaining
       example of the epoch exactly once, for any number of ranks. Why is it
       insufficient to store each rank's position in its own shard?

1. <a id="ex_training-systems-pipeline-schedules" name="ex_training-systems-pipeline-schedules"></a>[extended] **Pipeline schedules.** ●● A pipeline of $p$ stages trains on
   $m$ microbatches per optimizer step. The forward pass of one microbatch
   through one stage takes time $t_f$, and its backward pass takes
   $t_b = 2t_f$. A stage can run the forward pass of microbatch $j$ once the
   previous stage has finished it, and the backward pass of $j$ once the
   next stage has finished its backward pass of $j$. A stage holds the
   activations of $j$ from its forward pass until its backward pass. GPipe
   (Huang et al., 2019) runs all forward passes before all
   backward passes, while the 1F1B schedule of
   Narayanan et al. (2021) runs a few warm-up forward
   passes and then alternates one forward and one backward pass. The
   bubble fraction of a schedule is its step time minus the ideal time
   $m(t_f + t_b)$, divided by the ideal time.
    1. Write a simulator that takes the order of the operations on each
       stage, runs each operation as soon as its stage is free and its
       inputs are ready, and returns the step time and, for each stage, the
       largest number of microbatches whose activations it holds at once.
    1. Generate GPipe and 1F1B orders for any $p$ and $m$, deriving the
       number of warm-up forward passes that each stage of 1F1B needs. Run
       them for $p \in \\{2, 4, 8\\}$ and $m \in \\{1, 4, 8, 32\\}$. From the
       results, derive the bubble fraction and the activation memory of
       each schedule as functions of $p$ and $m$.
    1. In the interleaved assignment of
       Narayanan et al. (2021), each device holds $v$
       nonconsecutive chunks of layers. A microbatch then passes through
       $pv$ stages and visits every device $v$ times, each at $1/v$ of the
       cost. Simulate it for $v \in \\{1, 2, 4\\}$ with all forward passes
       first. How do the bubble fraction and the number of point-to-point
       transfers per step depend on $v$?
    1. With data parallelism of degree $d$ around the pipeline and
       microbatches of $b$ sequences, the global batch of 1,024 sequences of
       exercise [Global batch size](#ex_training-systems-global-batch) gives
       $m = 1024/(db)$. For $p = 8$ and $b = 1$, compute the bubble
       fraction of 1F1B at $d = 8$, 16, and 64. What limits the
       data-parallel degree of a pipelined job at a fixed global batch?

[Discussions](https://d2l.discourse.group/t/36846)

## Model Serving <a id="sec_model_serving" name="sec_model_serving"></a>

The language models in this book generated text in a notebook, one prompt
at a time, for the person who ran the cell. Suppose instead that a hundred
colleagues send requests to the same language model whenever they like. If
the GPU answers them one after another at two seconds each, the last
colleague waits more than three minutes. What has to change between calling
a model and serving it?

Serving makes one accelerator work on many requests at once. Generating a
token reads the weights and the key--value cache from memory
([Section 39.4](#sec_hardware_buyers)). All requests share the weights, so an
engine that advances many requests in the same step reads the weights once
for all of them, provided memory holds the cache of every active request. We
start with the latency numbers that users notice, survey local and server
engines as of November 2026, and explain the techniques that make the
engines fast.

### Workloads and Latency Metrics <a id="workloads-and-latency-metrics" name="workloads-and-latency-metrics"></a>

A user of a chat assistant notices two delays: the wait before the first
word appears, and the pace of the words that follow. The first is the
**time to first token** (TTFT), counted from the arrival of the request. On
an idle server it is dominated by *prefill*, which processes all prompt
tokens in parallel and is bound by compute. The second is the **time per
output token** (TPOT), dominated by *decode*, which produces one token per
sequence and step and is bound by memory bandwidth. Throughput, the tokens
per second summed over all users, trades against both.

![Prompt prefill is parallel and often compute-heavy; autoregressive decode advances one token per sequence and stresses memory movement.](img/tools-prefill-decode.svg)

<a id="fig_tools_prefill_decode" name="fig_tools_prefill_decode"></a>

Which numbers matter depends on the workload, and the workload picks the
tool:

Serving workloads and example starting points (as of November 2026)

<a id="tab_serving_workloads" name="tab_serving_workloads"></a>

| Workload | Optimize for | Start with |
|---|---|---|
| Personal assistant on your machine | simplicity, privacy | Ollama / LM Studio (llama.cpp), MLX on Macs |
| Offline batch scoring | throughput per dollar | vLLM offline mode |
| One application's API | operability | vLLM behind a small authenticated proxy |
| Multi-user / agentic service | goodput under an SLO | vLLM or SGLang, then NVIDIA Dynamo at scale |
| Max throughput on fixed NVIDIA fleet | throughput per GPU | TensorRT-LLM |

A service level objective (SLO) sets a latency target, such as a TTFT below
1 s. *Goodput*, the rate of completed requests that also met their target,
is the production metric. Overload can raise raw throughput while goodput
collapses, because requests queue until they miss their targets.

### Local Serving <a id="subsec_model-serving-local" name="subsec_model-serving-local"></a>

On a laptop or a workstation with one user, the questions are whether a
model fits and how fast it answers. Many local inference tools use
**llama.cpp** and its **GGUF** file format, and community repositories
commonly publish GGUF conversions of open-weight models. Users often reach
llama.cpp through a wrapper:

* **Ollama** builds on llama.cpp and, on Apple silicon, also on MLX.
  `ollama run qwen3:8b` downloads, caches, and serves a model, with an
  OpenAI-compatible API at `http://localhost:11434/v1`.
* **LM Studio** offers the same engines behind a graphical interface, with
  control over how much of the model is offloaded to the GPU.
* **MLX** is Apple's array framework. Its package `mlx-lm` runs and
  fine-tunes models on Apple silicon, and the `mlx-community` organization
  on Hugging Face publishes thousands of converted models.

Common GGUF quantizations include `Q4_K_M` (about 4.9 bits per weight),
`Q5_K_M` (about 5.7), and `Q8_0` (about 8.5). For the 8.2 billion
parameters of Qwen3-8B, `Q4_K_M` gives $8.2 \times 10^9 \times 4.9 / 8
\approx 5.0$ GB, close to the 5.2 GB of Ollama's `qwen3:8b` download. The
4.9 bits were measured on Llama 3.1 8B, and `Q4_K_M` keeps a
model-dependent share of tensors at higher precision. The cache of a full
32,768-token context in bf16 adds almost as much again. Higher-bit formats
usually retain quality better; measure the effect on your own task. Decode
speed is at most the memory bandwidth divided by the bytes read per token,
so every extra bit costs speed as well as memory. A common rule is to pick
the largest model whose quantized weights fit in memory with room for the
cache, then the highest-bit format that still fits.

### Server Engines <a id="server-engines" name="server-engines"></a>

#### Open-Source and NVIDIA Engines <a id="open-source-and-nvidia-engines" name="open-source-and-nvidia-engines"></a>

A shared server needs an engine that schedules requests together. For an
open-source GPU server, **vLLM** provides continuous batching, paged
KV-cache management, prefix caching, tensor parallelism, quantized-model
support, and an OpenAI-compatible server in one command:

```bash
vllm serve Qwen/Qwen3-8B --max-model-len 32768
```

**SGLang** is its closest peer. Its *RadixAttention*
(Zheng et al., 2024) keeps cached keys and values in a radix tree
shared across requests, which helps when many requests share long prefixes:
chat with a system prompt, retrieval over the same documents, or trees of
agent calls. Both projects evolve quickly and support several accelerator
backends; benchmark both on your distributions of prompt length and
concurrency before selecting one.

NVIDIA's tools trade portability for hardware-specific optimization.
**TensorRT-LLM** runs models on PyTorch with NVIDIA-tuned kernels, which can
improve steady-state throughput at the cost of more setup. **Dynamo**
coordinates many GPUs and nodes, with vLLM, SGLang, or TensorRT-LLM as
backends. It runs prefill and decode on separate pools of GPUs and routes
each request by worker load and by how much of its prefix a worker already
caches. These tools matter at datacenter scale; on a few GPUs, vLLM or
SGLang alone is simpler.

#### A Common Client API <a id="subsec_model-serving-contract" name="subsec_model-serving-contract"></a>

An application should not need rewriting when it moves from a laptop to a
server. Many of these tools implement the OpenAI chat-completions API, so
the same client code targets a local Ollama, your vLLM server, or a
commercial provider after a change of the base URL and the model name:

```text
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
response = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Explain KV caching briefly."}],
    temperature=0,
)
print(response.choices[0].message.content)
```

Servers that accept the same requests can still answer them differently:
tokenization, sampling defaults, structured-output support, streaming
behavior, and token accounting all vary. Keep a small conformance test and
rerun it before swapping engines.

### Engine Techniques <a id="engine-techniques" name="engine-techniques"></a>

Four composable techniques explain much of the speed of these engines.

**Continuous batching.** A static batch waits for its slowest member.
Continuous batching admits new requests and retires finished ones between
decode steps, keeping the batch nearly full:

![Two batch slots serving requests of 5, 2, 7, and 3 output tokens, as in the toy scheduler below. Static batching pads each batch to its longest member; continuous batching refills a finished slot at the next step and finishes in 9 steps instead of 12.](img/tools-continuous-batching.svg)

<a id="fig_tools_continuous_batching" name="fig_tools_continuous_batching"></a>

The toy scheduler below captures the idea in a few lines.
Exercise [Arrivals and a memory budget](#ex_model-serving-arrivals) extends it with arrival times and
a memory budget:

<a id="model-serving-scheduler" name="model-serving-scheduler"></a>

```python
from collections import deque

requests = deque([5, 2, 7, 3])  # output tokens requested
capacity = 2
active, timeline = [], []
while requests or active:
    while requests and len(active) < capacity:
        active.append(requests.popleft())
    timeline.append(tuple(active))
    active = [remaining - 1 for remaining in active if remaining > 1]

timeline
```

**Paged KV cache.** Each active sequence's key--value cache grows with its
length. vLLM's PagedAttention (Kwon et al., 2023) allocates it in
fixed-size blocks, like virtual memory, and so nearly eliminates the
fragmentation that once capped batch sizes. Capacity planning follows: GPU
memory must hold the weights *plus* the cache of every concurrent sequence.
A model that fits for one request may therefore exceed memory under high
concurrency.

**Prefix caching.** When two requests share a tokenized prefix (the same
system prompt, the same document), its cached keys and values can be
computed once and reused:

![A prefix cache reuses KV state only when tokenized prefixes match, then computes each request's unique suffix.](img/tools-prefix-cache.svg)

<a id="fig_tools_prefix_cache" name="fig_tools_prefix_cache"></a>

Some commercial APIs charge less for cached input tokens, under rules that
differ by provider. Placing shared, stable content before the variable part
of a prompt then saves money as well as prefill time.

**Speculative decoding and quantization.** A small draft model proposes
several tokens, and the target model verifies them in one parallel pass.
This speeds up decoding when most proposals are accepted and preserves the
target distribution. Quantization reduces the bytes read during decode:
fewer bytes per weight give more tokens per second, until quality degrades
at the lowest bit widths. Recent NVIDIA tensor cores support FP8 (from the
Hopper and Ada generations on) and NVFP4 (from Blackwell on), and vLLM and
SGLang also load 4-bit AWQ weights. GGUF formats play the same role
locally.

### Operations <a id="operations" name="operations"></a>

An engine listening on a port still lacks the controls that a shared
service needs. Put authentication, TLS, and rate limits in a proxy in front
of the engine, and do not expose the engine's own port. Admission control should reject or queue
requests *before* memory runs out, not after an out-of-memory error.
Propagate client cancellations so that abandoned generations stop consuming
compute. Measure TTFT, TPOT, and end-to-end latency as p50 and p95 under
realistic arrival patterns, not as averages under a closed loop of clients.
Avoid logging raw prompts by default. Pin the model, tokenizer,
quantization, and engine versions together: a faster server that answers
differently is a different system, so gate rollouts on task quality as well
as on latency.

You can now estimate whether a model and the caches of its users fit on a
card, and which engine to try first. How a server should admit and order
requests under load remains open; the simulators of the exercises explore
it.

### Summary <a id="summary-7" name="summary-7"></a>

Serving latency splits into compute-bound prefill, which sets the time to first token (TTFT), and bandwidth-bound decode, which sets the time per output token (TPOT); choose engines to match the workload, from Ollama, LM Studio, or MLX locally to vLLM or SGLang for shared services and TensorRT-LLM with Dynamo across large NVIDIA fleets. Quantization in GGUF formats locally and AWQ, FP8, or NVFP4 on servers turns saved weight bytes directly into faster token generation until quality degrades at the lowest bit widths. Modern engines combine continuous batching, paged KV caches, prefix caching, and speculative decoding, while client prompt ordering determines how much prefix state can be reused. Although the OpenAI-compatible chat-completions API keeps client code portable across local and cloud servers, subtle behavioral differences still warrant a small conformance test before switching engines. Finally, memory capacity must hold the model weights alongside every concurrent user's KV cache, and production deployments require admission control, client cancellation propagation, tail-latency monitoring, and co-pinned model and engine versions.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_model-serving-batch-limits" name="ex_model-serving-batch-limits"></a>**Batch size limits.** The command `vllm serve Qwen/Qwen3-8B` serves a
   model with $L = 36$ layers and $H_\textrm{kv} = 8$ key--value heads of
   dimension $d_h = 128$, whose bf16 weights occupy $B_w = 16.4$ GB. Its
   cache is stored in bf16 as well. Serve it on an H100 SXM, whose memory bandwidth is $\beta = 3.35$ TB/s and whose dense
   bf16 rate is 989 TFLOP/s ([Table: Four widely deployed GPUs](19_chapter_computational-performance.md#tab_gpu_specs)).
   A decode step reads the weights once for the whole batch and the cache
   of every active sequence. For $b$ sequences that each hold $n$ cached
   tokens, the step, and hence the time per output token of every
   sequence, takes about

   $$t(b) = \frac{B_w + b\\, n\\, B_\textrm{kv}}{\beta},$$

   where $B_\textrm{kv}$ is the cache size per token.
    1. Every layer stores one key and one value vector per key--value head
       and token, so $B_\textrm{kv} = 2 \cdot L \cdot H_\textrm{kv} \cdot
       d_h \cdot (\textrm{bytes per element})$ ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)).
       Compute $B_\textrm{kv}$. Evaluate the TPOT and the throughput
       $b / t(b)$ at $n = 2048$ for
       $b \in \\{1, 8, 64, 256\\}$. Which value does the throughput approach
       as $b$ grows, and which term of $t(b)$ sets it? Count 2 FLOPs per
       parameter and token for the 8.2 billion parameters, and check with
       the bf16 rate that the step at $b = 256$ is still bound by memory
       traffic.
    1. An interactive service promises a TPOT of at most 20 ms. What is
       the largest batch it can run? Which batch would an offline scoring
       job of [Table: Serving workloads and example starting points (as of November 2026)](#tab_serving_workloads) choose instead, and why?
    1. Let the engine use 72 GB of the card for weights and cache, and let
       the sequences hold 2,048 tokens on average. Before paged caches,
       servers reserved one contiguous region per request for its maximum
       length. How many sequences fit when each one reserves the
       `--max-model-len` of 32,768 tokens? What fraction of the reserved
       cache then holds token states? Kwon et al. (2023)
       measured 20.4% to 38.2% in such systems. Why is your fraction lower?
       How many sequences fit when the cache is allocated in blocks of 16
       tokens? Bound the memory that partly filled blocks waste.
    1. Which limit sets the batch of the interactive service under each of
       the two allocation schemes: memory or the TPOT target?

1. [code] **Conformance test.** [A Common Client API](#subsec_model-serving-contract)
   recommends a small conformance test before swapping engines.
    1. Write a function `conformance(base_url, model)` with the `openai`
       client of [A Common Client API](#subsec_model-serving-contract) that runs four
       checks and reports which of them pass. Every check also requires a
       nonempty `content`. First, two identical requests
       at temperature 0 return the same text. Second, a request with
       `max_tokens=8` ends with `finish_reason` equal to `"length"` and
       reports at most 8 completion tokens in `usage`. Third, a request that
       asks the model to count from 1 to 20 with `stop=["7"]` returns text
       without the digit 7. Fourth, a streamed request at temperature 0 with
       `stream_options={"include_usage": True}` yields chunks whose
       concatenated content and final `usage` equal those of the same
       request without streaming. Run the test against Ollama with a small
       model such as `qwen3:0.6b`, which runs on a CPU, and against a second
       OpenAI-compatible server of your choice. Which checks fail, and why?
    1. On a vLLM server, the first check passes while the server is idle
       and fails occasionally while other clients send requests to it. No
       sampling takes place at temperature 0. Explain the failure.
    1. Both servers load the same model with the same tokenizer and
       receive the same messages, yet they report values of
       `usage.prompt_tokens` that differ by a few tokens. Name two possible
       causes. Why does such a difference matter to a client beyond
       billing?

1. [code] **Prefix cache for an agent.** A coding agent calls a model 30
   times. The first prompt holds a system prompt and repository context of
   20,000 tokens. Every later prompt repeats the previous prompt and
   appends 1,000 tokens: the model's previous answer and a tool result.
    1. How many prompt tokens must the engine prefill over the 30 calls
       without prefix caching, and how many with a cache that keeps every
       earlier prompt? A provider charges a tenth of its input price for
       cached tokens. What fraction of the uncached input bill remains?
    1. vLLM caches only full blocks, and it keys each block by a hash of
       the key of the preceding block and of the block's own token ids.
       Implement this scheme with blocks of 16 tokens as a function
       `prefill_tokens(cache, tokens)` that returns the number of tokens to
       compute and adds the new full blocks to the set `cache`. Simulate the
       agent with random token ids, and compare the result with your count
       from the first sub-problem. Why does the key of a block include the
       key of the preceding block?
    1. The agent framework writes the current time, to the second, into
       the first line of the system prompt. Rerun the simulation. Where
       should the timestamp go instead?
    1. A retrieval application places three of 50 documents after a shared
       system prompt, in order of relevance. Two requests retrieve the same
       three documents in different orders. Which blocks does the second
       request reuse? Propose an ordering that raises reuse, and state what
       it gives up.

1. <a id="ex_model-serving-arrivals" name="ex_model-serving-arrivals"></a>[code] **Arrivals and a memory budget.** ● Extend the cell that builds
   `timeline` into a simulator in which time advances in decode steps.
   Request $i$ arrives at step $a_i$, has a prompt of $P_i$ tokens, and
   generates $T_i$ tokens, one per step from the step of its admission on.
   The server runs at most 64 sequences and holds at most 32,768 tokens of
   cache, and a sequence holds its prompt plus the tokens generated so far.
   Draw the arrivals from a Poisson process with $\lambda$ requests per
   step, draw $P_i$ uniformly from 100 to 1,000, and let $T_i$ be one plus
   an exponential variable with mean 200, rounded down and capped at
   `max_tokens = 1024`. Measure the time to first token in steps, from the
   arrival to the first generated token.
    1. Admit requests first come, first served when the cache can hold the
       prompt plus `max_tokens`, the most that a request can ever need.
       Reject an arriving request when 50 requests already wait. For
       $\lambda \in \\{0.05, 0.1, 0.15, 0.2\\}$, report the tokens generated
       per step, the p50 and p95 TTFT, and the rejected fraction.
    1. Admit a request instead whenever the cache can hold its prompt plus
       one token. When the active sequences outgrow the cache, preempt the
       most recently admitted one, free its cache, and put it back at the
       head of the queue, so that it recomputes its cache on readmission.
       Repeat the measurements. The simulator charges no time for prefill.
       Which resource does recomputation spend on a real server, and which
       would swapping the cache to CPU memory spend instead? How would
       charging for prefill change your comparison with the first
       sub-problem?
    1. Order the queue by the number of remaining tokens, shortest first,
       and run both admission rules at $\lambda = 0.2$. Compare this order
       with first come, first served on the p95 TTFT of all requests and on
       that of the 5% of requests with the longest outputs.
    1. A server knows `max_tokens` but not $T_i$. What could it order the
       queue by instead, and how much of the gain of the third sub-problem
       would you expect it to keep?

1. **Speculative sampling.** ● In the speculative decoding of
   Leviathan et al. (2023), a draft model with next-token
   distribution $q$ proposes a token $x \sim q$, and the target model,
   with next-token distribution $p$, accepts it with probability
   $\min(1, p(x) / q(x))$. After a rejection, the token is drawn instead
   from the residual distribution

   $$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x'} \max(0, p(x') - q(x'))}.$$

    1. Show that the emitted token is distributed according to $p$, and
       that the probability of acceptance is
       $\beta = \sum_x \min(p(x), q(x))$.
    1. In every round, the draft proposes $\gamma$ tokens one after
       another, and one pass of the target scores all of them. The target
       emits the accepted tokens up to the first rejection and then one
       token of its own, drawn from $p'$ after a rejection or from $p$ when
       all $\gamma$ tokens were accepted. Let $\alpha$ be the mean of the
       acceptance probability $\beta$ of the first sub-problem over the
       positions of a sequence, and assume that every draft token is
       accepted independently with probability $\alpha$. Show that a round
       emits $(1 - \alpha^{\gamma + 1}) / (1 - \alpha)$ tokens in
       expectation. A draft step takes a fraction $c$ of the time of a
       target step, and the scoring pass takes one target step. Derive the
       expected speedup over plain decoding, and find the best $\gamma$ for
       $c = 0.05$ and $\alpha \in \\{0.6, 0.8, 0.9\\}$.
    1. The scoring pass takes one target step only while it is bound by
       memory traffic. A server decodes $b$ sequences together, and each
       sequence scores $\gamma + 1$ positions per round. Ignore the cache,
       store the weights in bf16, and count 2 FLOPs per parameter and token.
       Above which $b$ does the pass become compute-bound on the H100 of
       exercise [Batch size limits](#ex_model-serving-batch-limits) for $\gamma = 4$? What does this imply for
       speculative decoding on a busy server compared with a single user?

1. [extended] **Goodput under load.** ●● Turn your simulator of exercise
   [Arrivals and a memory budget](#ex_model-serving-arrivals) into one whose clock runs in seconds
   instead of decode steps, for
   Qwen3-8B on the H100 of exercise [Batch size limits](#ex_model-serving-batch-limits)
   with 72 GB for weights and a paged cache. A step processes $p$ prompt
   tokens and one token for each of $b$ decoding sequences, which together
   hold $K$ cached tokens. With $N$ parameters, the dense bf16 rate $F$,
   and the notation of exercise [Batch size limits](#ex_model-serving-batch-limits),
   the step takes

   $$t_\textrm{step} = \max\left(\frac{2N(p + b)}{F}, \frac{B_w + K B_\textrm{kv}}{\beta}\right),$$

   which ignores the FLOPs of the attention scores. Requests arrive as a
   Poisson process at $\lambda$ requests per second, with prompts uniform
   between 500 and 4,000 tokens, and output lengths of one plus an
   exponential variable with mean 250, rounded down and capped at 2,048. A
   request counts toward goodput when its TTFT is at most 1 s and its
   TPOT, the mean time between its output tokens, is at most 50 ms.
    1. Prefill every admitted prompt in full within one step. Estimate the
       saturation rate from $t_\textrm{step}$ before you simulate. Then
       sweep $\lambda$ from light load to well beyond saturation, and plot
       the throughput and the goodput in requests per second. At which rate
       does goodput peak, and how does it compare with your estimate?
    1. A full prefill of a long prompt delays the next token of every
       decoding sequence. Implement chunked prefill
       (Agrawal et al., 2024), which caps the tokens of a
       step, decode tokens included, at a budget and spreads a prompt over
       several steps. Repeat the sweep for budgets of 512, 2,048, and 8,192
       tokens. Which budget maximizes goodput? How does the answer depend
       on the two SLOs?
    1. Add admission control that rejects a request as soon as its TTFT
       target can no longer be met. How does it change goodput beyond
       saturation? Explain why goodput collapses without it while
       throughput stays high.
    1. Let every client abandon its request after 10 s and send it once
       more. Compare goodput when the server keeps generating abandoned
       requests and when it cancels them.
    1. State the largest request rate at which at least 90% of all
       arriving requests meet both SLOs, counting rejected requests as
       misses, and the configuration that achieves it.

[Discussions](https://d2l.discourse.group/t/36847)

## Contributor Guide <a id="sec_developers_guide" name="sec_developers_guide"></a>

By now you have run many of this book's notebooks, and you may have found a
sentence that confused you, a transposed subscript in an equation, or a cell
that fails with a newer library. A fix should appear wherever that text or
code appears: on the website, in the PDF, in the notebook of every
framework, and on the slide that quotes the same cell. How does a one-line
correction reach all of these places, and how do we know that it broke
nothing?

The book is maintained the way open-source software is. Every page comes
from one Markdown file under version control, a build system derives
everything else from these files, and a change is ready for review once
the notebooks it touches execute and the site renders. We describe the build,
the Git workflow for proposing a change, the optional use of coding agents,
and the checks a change must pass. The same concerns arise in any machine
learning repository whose documents must run.

### The Build <a id="the-build" name="the-build"></a>

#### One Source, Many Artifacts <a id="one-source-many-artifacts" name="one-source-many-artifacts"></a>

Each section is stored in a single Markdown file; this one is
`37_chapter_appendix-tools-for-deep-learning/262_developers-guide.md`. The build
derives everything else from these sources:

```text
chapter_*/*.md              source of truth (edit these)
├── chapter_*/*.qmd         generated Quarto input → HTML site and PDFs
├── _notebooks/<fw>/...     generated Jupyter notebooks, one set per framework
├── _slides/<fw>/...        generated lecture slides
└── d2l/*.py                generated d2l library, from the #@save blocks
outputs/<fw>/...            executed outputs, captured from _notebooks/, committed
```

This design has three practical consequences:

* **Never edit generated files.** A `.qmd` or `.ipynb` edit is destroyed
  by the next build. Edit the `.md` source and regenerate.
* **Framework tabs live in one file.** A code block tagged `%%tab pytorch`
  appears only in the PyTorch view; an untagged Python block appears in
  every notebook of the file. The file yields one notebook for each
  framework that at least one of its blocks is tagged for, and a file
  without tagged blocks yields a PyTorch notebook only. One source file
  thus yields up to four notebooks that must all execute. Chapters of the
  Basics, Image Models, Mathematics for Deep Learning, and Tools for Deep
  Learning parts carry all four frameworks; chapters of the Advanced part
  carry PyTorch and JAX (with [Chapter 14](20_chapter_reinforcement-learning.md#chap_reinforcement_learning) in
  PyTorch), and the Language Models part carries PyTorch.
* **Cell identity is stable.** Every Python block carries a permanent ID
  (assigned by `tools/add_cell_ids.py`) so that slides, executed outputs,
  and framework views can refer to a cell across renames and moves.

The sources are Markdown rather than notebooks because of version control.
A `.ipynb` file is JSON that mixes code, outputs, execution counts, and
editor metadata, so a one-word edit followed by a re-run changes many
lines besides that word; a Markdown diff shows only the changed prose and
code. Executed outputs are stored
separately and are re-captured only when the code that produced them, the
library code it uses, or the framework version changes.

The `d2l` library you have imported throughout the book is generated the
same way. `make lib` extracts every block marked `#@save` into the
per-framework modules `d2l/torch.py`, `d2l/tensorflow.py`, `d2l/jax.py`,
and `d2l/mxnet.py`. A fix made where a function is taught reaches every
later chapter after a rebuild, which is why those files carry a banner
that says not to edit them directly. The Colab and Kaggle notebooks of
[Section 39.2](#sec_hosted_notebooks) are generated too, onto a separate branch,
`notebooks`, that is rebuilt from the sources and never edited by hand.

#### Repository Layout <a id="repository-layout" name="repository-layout"></a>

The top level of the repository holds the sources, the build entry
points, and the documentation that explains them:

```text
d2l-neu/
├── chapter_*/            source Markdown, one directory per chapter
├── img/                  figures; illustrative SVGs come from tools/gen_*_figures.py
├── d2l/                  the generated d2l library
├── outputs/              committed store of executed notebook outputs
├── tools/                build scripts (preprocessing, notebooks, slides, audits)
├── docs/                 build-system documentation, writing and code guides
├── Makefile, make/       entry point: make html, make lib, make capture-outputs ...
├── bootstrap.sh          one-time setup of a fresh clone
└── CLAUDE.md             build summary, written for coding agents
```

On a fresh clone, `./bootstrap.sh` installs Git LFS, which stores the
images of the committed outputs, fetches those images, and creates
`.venv-build`, the environment that holds Quarto. After that, `make html`
renders the whole site from the committed outputs on a laptop without a
GPU; executing notebooks is a separate step. The Makefile needs GNU Make
4.3 or newer, which macOS provides only as an extra install (`gmake` from
MacPorts, for example). `make help` lists the targets, and
`docs/build-system.md` explains them.

### Git Basics <a id="git-basics" name="git-basics"></a>

Every change to the book travels as a Git commit on a branch of your own
copy of the repository. If you already use Git daily, skip ahead. First,
make that copy: click **Fork** on the
[repository page](https://github.com/smolix/d2l-neu), then clone your fork and create a branch for your change:

```bash
git clone https://github.com/<your-username>/d2l-neu.git
cd d2l-neu
git switch -c fix-typo-in-attention    # a branch per change
```

Edit the source `.md` file, then record and publish the change:

```bash
git status                  # what changed?
git diff                    # show the exact edits
git add 16_chapter_attention/083_attention-scoring.md
git commit -m "Fix transposed subscript in attention equation"
git push -u origin fix-typo-in-attention
```

GitHub will offer to open a *pull request*: your branch, proposed for
merging, with a diff the maintainers can review and comment on. (The
[`gh` command-line tool](https://cli.github.com/) does the same with
`gh pr create`.) Small, focused pull requests are easier to review than
changes spanning several chapters.

### Coding Agents <a id="coding-agents" name="coding-agents"></a>

A coding agent is a language model that reads the repository, edits
files, and runs commands. It helps with bounded tasks: finding where a
function is defined, propagating a mechanical change across framework
variants, or running the checks and reading their failures. Its use is
optional, and its edits need the same review as anyone else's. Three
properties of this repository make such help practical:

* **The build is documented.** `CLAUDE.md` and `docs/` tell an agent how
  to regenerate, execute, and render the artifacts. The same instructions
  serve human contributors.
* **Verification is executable.** An edit works when the notebook executes
  top to bottom in every framework it has, the audit of the committed
  outputs passes, and the page renders. An agent can run the loop of
  editing, regenerating, executing, and inspecting failures, but the
  contributor reviews both the final diff and the evidence from the checks.
* **The tedious parts are mechanical.** Keeping framework implementations
  in sync, checking that every `:numref:` resolves, and regenerating
  figures are multi-file tasks that an agent can carry out and a person can
  review.

A useful request states the change and how to verify it, for example: "the
contour plot of the momentum section mislabels its axes; correct the source
and rerun the affected notebooks." Review for two failure modes. An agent
may edit a generated file, as newcomers do, unless the project
documentation warns against it (ours does). And an agent asked to make a
failing check pass may weaken the check or the code instead of fixing the
cause: a notebook that runs again may no longer teach the right thing.

### Submitting Changes <a id="sec_how_to_contribute" name="sec_how_to_contribute"></a>

Contributions range from one-line corrections to new code, and the checks
grow with the change. A one-line fix does not even need a local checkout:
open the source file on GitHub and press the edit (pencil) button. GitHub
offers to fork the repository, and after the edit it leads you through the
commit to a pull request, all in the browser.

For code and content changes, clone, branch, and edit the source `.md`.
Check the edited file with `tools/lint_source.py`, which catches
unbalanced tab and slide markers, duplicate cell IDs, and equation labels
that would not attach; with `--corpus` it also checks that every
cross-reference points to an existing label. Then
re-execute every notebook that the edit touches, copy its outputs into the
committed store, and render the site:

```bash
make venv-pytorch                                     # once per framework
make -B _notebooks/pytorch/<chapter>/<file>.executed  # repeat per framework
make capture-outputs FILES=<chapter>/<file>.md
make html
```

If you edit code that carries `#@save`, rebuild the library with `make lib`
before you execute any notebook. Notebooks of other sections that use the edited symbol then become
stale too, and `make audit-outputs` lists them. A laptop without a GPU
cannot re-execute GPU notebooks; `make html` warns about such a notebook
instead of stopping, and the pull request should name the notebooks that
still need a GPU run. New prose follows `docs/writing-guide.md`, and new
code follows `docs/code-guide.md`.

If you prefer editing notebooks to raw Markdown, the VS Code extension in
`.vscode-extension/` (its README explains how to build and install it)
opens the generated notebook of the current section with the right kernel
preselected, switches between its framework views, previews the slide
deck live, and re-executes and captures a notebook with one command. It
writes edits made in the notebook back into the Markdown source, so a
generated file never becomes the thing you edited. `make kernels`
registers the Jupyter kernels it uses.

Whatever the route, a change is ready when it executes cleanly from a
fresh state in every framework it touches, and when the source, never a
generated file, is what changed.

### Summary <a id="summary-8" name="summary-8"></a>

A single Markdown source per section generates the website, PDFs, per-framework notebooks, slides, and the `d2l` package, while executed outputs live separately under version control and generated files are never edited by hand. Keeping prose and code in plain Markdown yields clean, line-level Git diffs so a book of more than 600 notebooks remains straightforward to review and maintain. Every contribution follows the same loop: fork the repository, create a focused branch, edit the `.md` source, verify by linting, re-executing touched notebooks, capturing outputs, and rendering, and open a small pull request. Because the build rules are documented and verification is executable, coding agents can automate much of the mechanical multi-framework work while human contributors review and take responsibility for the resulting changes.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. <a id="ex_developers-guide-framework-tabs" name="ex_developers-guide-framework-tabs"></a>**Framework tabs.** A source file contains exactly five code blocks, in
   this order: (1) a block tagged `%%tab pytorch` that runs `import torch`
   and `x = torch.arange(6.0)`; (2) a block tagged `%%tab jax` that runs
   `import jax.numpy as jnp` and `x = jnp.arange(6.0)`; (3) an untagged
   block `y = x * 2`; (4) a block tagged `%%tab pytorch` that runs
   `x[0] = 10.0`; (5) an untagged block `print(y.sum(), x.sum())`.
    1. Which notebooks does the build generate from this file, which
       blocks does each of them contain, and what does each print?
    1. A contributor deletes the tag of block (4) so that every framework
       runs it. Which notebook now fails, and with which error? Replace
       block (4) by tagged blocks so that both notebooks print the same
       values.
    1. You edit block (3) in the generated PyTorch notebook, and the VS
       Code extension writes the edit back into the source file. Which
       notebooks does the edit change, and which of them must you run
       before you submit it?

1. <a id="ex_developers-guide-stale-outputs" name="ex_developers-guide-stale-outputs"></a>**Stale outputs.** The committed store keeps the outputs of a notebook
   in `outputs/<fw>/<chapter>/<stem>.json`, filed under the ID of the cell
   that produced them. With each output it stores a fingerprint: a hash of
   the code of that cell and of every earlier code cell of the notebook,
   with trailing whitespace stripped from every line. For the whole
   notebook it also stores the installed framework version without its
   local build tag (`torch==2.11.0`, not `torch==2.11.0+cu128`) and a hash
   of the library blocks of every symbol `d2l.X` that the code of the
   section mentions, together with the blocks that those symbols use in
   turn. An output is stale when one of these values no longer
   matches the current source and environment. The audit
   `tools/audit_outputs.py`, which `make html` runs before it renders the
   site, reports a stale image as a warning and stops the build at a stale
   text output, unless the notebook needs more GPUs than the host has.
    1. A section has ten code cells, and every framework variant of it
       calls `d2l.Trainer`. Which outputs, in which frameworks, become
       stale after each of the following edits: (i) a typo fixed in a
       paragraph; (ii) a typo fixed in a comment of the third code cell,
       which has no tab; (iii) trailing spaces removed from every line;
       (iv) the fifth and the sixth code cell swapped; (v) the docstring of
       a `Trainer` method changed in an untagged `#@save` cell of another
       section; (vi) PyTorch upgraded from 2.11.0 to 2.12.0; (vii) PyTorch
       2.11.0 installed from the CPU build for macOS instead of the CUDA
       build for Linux?
    1. Which of the stale marks of (a) flag outputs that cannot have
       changed? Which real change of an output does (vii) let pass? Why do
       the rules accept both kinds of error?
    1. Why does the build not declare an output stale when a fresh run
       prints something different from the stored output?

1. <a id="ex_developers-guide-duplicate-definitions" name="ex_developers-guide-duplicate-definitions"></a>[code] **Duplicate definitions.** `make lib` collects the `#@save`
   blocks of all sections in book order. When several blocks define the
   same function or method, the library keeps only one of them. The method
   `Trainer.prepare_batch` is defined in the untagged cell
   `#linear-regression-scratch-training-1` of [Section 2.4](07_chapter_linear-regression-01-linear-regression.md#sec_oo-design),
   which every framework runs, and again, with device support, in the
   framework variants of the cell
   `#gpus-devices-memory-the-trainer-now-with-devices-1`
   of [Section 5.7](10_chapter_builders-guide.md#sec_use_gpu).
    1. Add a comment line to the body of the untagged definition and of
       the PyTorch variant of the device-aware one, run `make lib`, and
       search `d2l/torch.py` for both comments. Which comment arrives,
       and which rule does this reveal?
    1. Which definition does `d2l.Trainer.prepare_batch` hold when the
       PyTorch notebook of [Section 2.4](07_chapter_linear-regression-01-linear-regression.md#sec_oo-design) starts, and which
       one after its cell `#linear-regression-scratch-training-1` has run?
    1. Why does the build keep the last definition rather than the first?
    1. A contributor changes the device-aware PyTorch `prepare_batch` so
       that it also converts every batch to 16-bit floats. The PyTorch
       notebooks of which sections can print different results: those
       before [Section 5.7](10_chapter_builders-guide.md#sec_use_gpu) in book order, those after it, or both?

1. <a id="ex_developers-guide-dataflow-staleness" name="ex_developers-guide-dataflow-staleness"></a>[extended] **Dataflow staleness.** ●● The fingerprint of exercise
   [Stale outputs](#ex_developers-guide-stale-outputs) marks every cell from the
   first edited cell on as stale. A dataflow rule marks only the cells
   that read, directly or through other cells, a name that the edited cell
   binds. The detector of exercise
   [Use-before-define detector](#ex_interactive-development-use-before-define) of
   [Section 39.1](#sec_interactive_development) already extracts the names that
   each cell binds and reads.
    1. Generate the PyTorch notebooks with `make notebooks-pytorch` and
       extract, for every code cell, the names that it binds and reads.
       For every edit of a single cell, compute the cells that the dataflow
       rule marks stale and the cells that must run to recompute them,
       which include every earlier cell that a stale cell depends on.
       Report per chapter the mean fraction of cells marked stale and the
       mean fraction that must run, under both rules.
    1. Find cells in the book through which an edit changes later outputs
       without binding a name that the later cells read, for instance
       through the state of a random number generator. Which other
       channels of this kind do the notebooks of the book use?
    1. Macke et al. (2021) record such dependencies while the
       notebook runs instead of reading them from the source. Which of the
       channels of (b) can a run-time tracer observe, and which stay
       invisible to it?
    1. Would you replace the prefix rule of the build by your rule? Base
       the answer on the savings of (a) and the failures of (b).

1. <a id="ex_developers-guide-noisy-bisection" name="ex_developers-guide-noisy-bisection"></a>[code] **Noisy bisection.** ●● `git bisect` finds the commit that
   introduced a fault by binary search: it checks out a commit halfway
   between a known good and a known bad commit, and a test of that commit
   halves the range. A test that trains a model is noisy. Suppose that a
   notebook's check "validation accuracy at least 0.9" passes with
   probability $p = 0.9$ on every commit before the first bad commit $k$
   and with probability $q = 0.3$ on $k$ and every later commit,
   independently across runs. Commit 0 is known good, commit 64 is known
   bad, and $k$ is uniform on $\\{1, \ldots, 64\\}$.
    1. With one run per test, what is the probability that `git bisect`
       names $k$?
    1. Repeat each test $m$ times and call the commit good when the number
       of passes reaches a threshold. Find the smallest $m$, with its
       threshold, for which the probability of naming a wrong commit is at
       most 5%. How many runs does the search take?
    1. The probabilistic bisection algorithm keeps a posterior distribution
       over the location of the fault, tests at its median, and updates the
       posterior with Bayes' rule after every run
       (Frazier et al., 2019). Simulate it with a posterior
       over $k$ and the likelihoods given by $p$ and $q$, until the
       posterior puts 0.95 on one commit. Why can testing at the median
       stop making progress on a discrete set of commits? Change the choice
       of the test commit to fix this, and compare the mean number of runs
       and the error rate with (b).
    1. Treat one run as a channel from $\\{\text{good}, \text{bad}\\}$ to
       $\\{\text{pass}, \text{fail}\\}$ and compute its capacity
       $C = \max_{p(x)} I(X; Y)$, the largest mutual information between
       input and output over all input distributions
       ([Section 37.6](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mutual-information)). Each run reveals at most
       $C$ bits about $k$, even when the tests are chosen adaptively.
       Fano's inequality states that an estimate $\hat k$ computed from the
       runs, with error probability $P_e = P(\hat k \neq k)$, satisfies
       $H_b(P_e) + P_e \log_2 63 \geq H(k \mid \text{runs})$, where $H_b$ is
       the binary entropy. Use it to bound from below the mean number of
       runs of any strategy that names $k$ with probability at least 0.95.
       How close does (c) come?

[Discussions](https://d2l.discourse.group/t/36848)

## Utility Functions and Classes <a id="sec_utils" name="sec_utils"></a>

This section contains the implementations of utility functions and classes
used in this book. A cell marked `#@save` is copied into the `d2l` package,
so that any section can call its functions as `d2l.plot`, `d2l.set_figsize`,
and so on.

<a id="utils-utility-functions-and-classes-1" name="utils-utility-functions-and-classes-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="utils-utility-functions-and-classes-4" name="utils-utility-functions-and-classes-4"></a>

```python
import collections
import inspect
from IPython import display
from matplotlib import ticker
from matplotlib_inline import backend_inline
```

### Hyperparameter Utilities <a id="hyperparameter-utilities" name="hyperparameter-utilities"></a>

<a id="utils-utility-functions-and-classes-2" name="utils-utility-functions-and-classes-2"></a>

```python
@d2l.add_to_class(d2l.HyperParameters)  #@save
def save_hyperparameters(self, ignore=None):
    """Save function arguments into instance attributes."""
    ignore = [] if ignore is None else ignore
    frame = inspect.currentframe().f_back
    _, _, _, local_vars = inspect.getargvalues(frame)
    self.hparams = {k:v for k, v in local_vars.items()
                    if k not in set(ignore+['self']) and not k.startswith('_')}
    for k, v in self.hparams.items():
        setattr(self, k, v)
```

### Progress and Plotting <a id="progress-and-plotting" name="progress-and-plotting"></a>

Most plots in this book come from `d2l.plot`, which draws one or more curves
in one set of axes. The first cell sets the format and size of a figure
(`use_svg_display`, `set_figsize`) and the labels, ranges, and scales of its
axes (`set_axes`). On a logarithmic axis, `set_log_ticks` labels all major
ticks in one format.

<a id="calculus-visualization-utilities-1" name="calculus-visualization-utilities-1"></a>

```python
def use_svg_display():  #@save
    """Use the svg format to display a plot in Jupyter."""
    backend_inline.set_matplotlib_formats('svg')

def set_figsize(figsize=(3.5, 2.5)):  #@save
    """Set the figure size for matplotlib."""
    use_svg_display()
    d2l.plt.rcParams['figure.figsize'] = figsize

def set_log_ticks(axis):  #@save
    """Label all major ticks of a log axis in one format."""
    lo, hi = axis.get_view_interval()
    if 0 < lo and hi < 100 * lo:  # Under two decades: ticks at 1, 2, 5
        axis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
    ticks = axis.get_major_locator().tick_values(lo, hi)
    plain = all(1e-4 <= t < 1e5 for t in ticks if lo <= t <= hi)

    def label(v, _):
        if plain:  # 0.001, 0.01, ..., 10000
            return f'{v:g}'
        m, k = f'{v:.3e}'.split('e')  # 2.500e-05 -> '2.500', '-05'
        m, power = f'{float(m):g}', f'10^{{{int(k)}}}'  # '2.5', '10^{-5}'
        return f'${power}$' if m == '1' else f'${m}\\times{power}$'

    axis.set_major_formatter(ticker.FuncFormatter(label))
    axis.set_minor_formatter(ticker.NullFormatter())

#@save
def set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend,
             legend_loc=None):
    """Set the axes for matplotlib. legend_loc is a matplotlib legend
    location, or 'outside' for beside the axes, clear of the curves."""
    axes.set_xlabel(xlabel), axes.set_ylabel(ylabel)
    axes.set_xscale(xscale), axes.set_yscale(yscale)
    axes.set_xlim(xlim),     axes.set_ylim(ylim)
    for axis, scale in ((axes.xaxis, xscale), (axes.yaxis, yscale)):
        if scale == 'log':
            set_log_ticks(axis)
    if legend and legend_loc == 'outside':
        axes.legend(legend, loc='center left', bbox_to_anchor=(1, 0.5))
    elif legend:
        axes.legend(legend, loc=legend_loc)  # None: matplotlib's best spot
    axes.grid()
```

Most of the code of `plot` brings its inputs into the form of a list of
curves.

<a id="calculus-visualization-utilities-4" name="calculus-visualization-utilities-4"></a>

```python
#@save
def plot(X, Y=None, xlabel=None, ylabel=None, legend=None, xlim=None,
         ylim=None, xscale='linear', yscale='linear',
         fmts=('-', 'm--', 'g-.', 'r:'), figsize=(3.5, 2.5), axes=None,
         legend_loc=None):
    """Plot data points."""
    legend = [] if legend is None else legend

    def has_one_axis(X):  # True if X (tensor or list) has 1 axis
        return (hasattr(X, "ndim") and X.ndim == 1 or isinstance(X, list)
                and not hasattr(X[0], "__len__"))
    
    if has_one_axis(X): X = [X]
    if Y is None:
        X, Y = [[]] * len(X), X
    elif has_one_axis(Y):
        Y = [Y]
    if len(X) != len(Y):
        X = X * len(Y)
        
    set_figsize(figsize)
    if axes is None:
        axes = d2l.plt.gca()
    axes.cla()
    # Extend the formats with new colors so that no curve is dropped
    fmts = list(fmts) + [f'C{i % 10}' + ('-', '--', '-.', ':')[i % 4]
                         for i in range(len(fmts), len(Y))]
    for x, y, fmt in zip(X, Y, fmts):
        axes.plot(x, y, fmt) if len(x) else axes.plot(y, fmt)
    set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend,
             legend_loc)
```

The `ProgressBoard` of [Section 2.4](07_chapter_linear-regression-01-linear-regression.md#sec_oo-design) draws on the calling thread.
`show` renders all curves into a new figure and replaces the previous frame
of the same board in the notebook output. In the headless book build only the
final call renders, so an executed notebook records one figure per board.
Losses go on the left axis and accuracies on a second axis on the right, in
which case the legend moves above the plot so that it covers neither set of
curves. Validation points, and any curve that has a single point, are marked
with dots, so that a one-epoch run is still visible.

<a id="utils-utility-functions-and-classes-3" name="utils-utility-functions-and-classes-3"></a>

```python
#@save
import os
from matplotlib.figure import Figure

@d2l.add_to_class(d2l.ProgressBoard)  #@save
def show(self, final=True):
    """Redraw all curves; the book build renders only the final call."""
    if not self.display or (
            not final and os.environ.get('D2L_NB_CAPTURE') == '1'):
        return
    d2l.use_svg_display()
    fig = Figure(figsize=self.figsize)
    self._plot(fig.add_subplot())
    if self.handle is None:
        self.handle = display.display(fig, display_id=True)
    else:
        self.handle.update(fig)

@d2l.add_to_class(d2l.ProgressBoard)  #@save
def _plot(self, ax):
    """Losses on the left axis, accuracies on a right one."""
    acc_ax = None
    for i, (label, (xs, ys)) in enumerate(self.data.items()):
        target = ax
        if label.endswith('acc'):
            acc_ax = acc_ax or ax.twinx()
            target = acc_ax
        # Mark validation points, and any curve that has a single point
        marked = label.startswith('val') or len(xs) == 1
        target.plot(xs, ys, ('-', '--', '-.', ':')[i % 4], color=f'C{i % 10}',
                    marker='o' if marked else None, markersize=3,
                    clip_on=not marked, label=label)
    ax.set_xlabel(self.xlabel), ax.set_ylabel(self.ylabel)
    ax.set_xscale(self.xscale), ax.set_yscale(self.yscale)
    if self.xlim: ax.set_xlim(self.xlim)
    if self.ylim: ax.set_ylim(self.ylim)
    if self.yscale == 'log': d2l.set_log_ticks(ax.yaxis)
    if acc_ax is not None: acc_ax.set_ylabel('accuracy')
    lines = list(ax.get_lines()) + list(acc_ax.get_lines() if acc_ax else [])
    labels = [line.get_label() for line in lines]
    if acc_ax is not None:  # Above the axes: no curve of either axis is hidden
        ax.legend(lines, labels, loc='lower center', ncol=len(lines),
                  bbox_to_anchor=(0.5, 1), frameon=False)
    elif lines:
        ax.legend(lines, labels)
    ax.grid()
```

`show_trace_2d` draws the iterates of a two-dimensional update rule, as
`d2l.train_2d` of [Section 9.1](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_gd) returns them, over the contour lines of
the objective `f`. The window covers the start $(-5, -2)$ and the minimum
at the origin, and widens to fit the trace. Both axes share one scale
unless the trace has diverged along one of them.

<a id="utils-progress-and-plotting-1" name="utils-progress-and-plotting-1"></a>

```python
def show_trace_2d(f, results):  #@save
    """Show the trace of 2D variables over the contours of f."""
    x1s, x2s = zip(*[(float(a), float(b)) for a, b in results])
    grids = []  # A window around start and minimum, widened to fit the trace
    for (lo, hi), xs in zip([(-5.5, 1.0), (-3.0, 3.0)], (x1s, x2s)):
        lo, hi = min(lo, min(xs) - 0.5), max(hi, max(xs) + 0.5)
        grids.append(d2l.arange(lo, hi, (hi - lo) / 100))
    x1, x2 = d2l.meshgrid(*grids, indexing='ij')
    width, height = (float(g[-1] - g[0]) for g in grids)
    equal = 0.25 < height / width < 4  # Equal scales unless the trace diverged
    d2l.set_figsize((3, 2.8) if equal else (3.5, 2.5))
    d2l.plt.contour(x1, x2, f(x1, x2), colors='0.6', linewidths=0.8)
    d2l.plt.plot(x1s, x2s, '-o', color='C1', markersize=4)
    d2l.plt.xlabel('$x_1$')
    d2l.plt.ylabel('$x_2$')
    if equal:
        d2l.plt.gca().set_aspect('equal')
```

`plot_intervals` draws estimates with their intervals, such as accuracies
with bootstrap bars. `series` maps a label to three sequences as long as `x`:
the estimates and the lower and upper ends of their intervals; a `nan` leaves
a point out. With `kind='errorbar'` each estimate is a marker with a bar,
and the series sit side by side at each `x` so that no bar hides another;
with `kind='band'` each series is a line with a shaded band. `x` holds
numbers or category names. `reference` draws a dashed horizontal line, such
as chance accuracy or zero, and `xscale` takes `'linear'`, `'log'` or
`'log2'`. Series $i$ is drawn in color `Ci`, and the function returns the
axes, so that a caller can add matching lines. `marks` adds more points to
the series, such as a second estimator: it maps a name to a matplotlib
format (`'--'`, `'D'`) and, per series label, the points `(xs, ys)`, drawn
in the series' color and listed once in the legend, in black.

<a id="utils-plot-intervals" name="utils-plot-intervals"></a>

```python
#@save
def plot_intervals(x, series, xlabel, ylabel, *, kind='errorbar',
                   reference=None, xscale='linear', axes=None, marks=None):
    """Estimates with intervals: `series` maps a label to (mean, lo, hi);
    `marks` maps a name to (fmt, {label: (xs, ys)})."""
    if kind not in ('errorbar', 'band') or xscale not in ('linear', 'log',
                                                          'log2'):
        raise ValueError(f'unknown kind {kind!r} or xscale {xscale!r}')
    x = np.asarray(x)
    categorical = not np.issubdtype(x.dtype, np.number)
    pos = np.arange(len(x), dtype=float) if categorical else x.astype(float)
    logx = xscale != 'linear' and not categorical
    # Side-by-side offsets, in the units in which the x-axis is even
    to_axis, from_axis = (np.log, np.exp) if logx else (np.asarray,) * 2
    gaps = np.diff(np.unique(to_axis(pos)))
    width = 0.6 * (gaps.min() if len(gaps) else 1.0) / len(series)
    if axes is None:
        d2l.set_figsize()
        axes = d2l.plt.gca()
    for i, (label, (mean, lo, hi)) in enumerate(series.items()):
        mean, lo, hi = (np.asarray(v, dtype=float) for v in (mean, lo, hi))
        if not mean.shape == lo.shape == hi.shape == pos.shape:
            raise ValueError(f'{label}: mean, lo and hi need {len(pos)} '
                             'values each')
        err = np.stack([mean - lo, hi - mean])
        if np.any(err < -1e-9):  # nan (a missing point) passes
            raise ValueError(f'{label}: an interval misses its estimate')
        color = f'C{i % 10}'
        if kind == 'band':
            axes.plot(pos, mean, '-', color=color, label=label)
            axes.fill_between(pos, lo, hi, color=color, alpha=0.2,
                              linewidth=0)
        else:
            at = from_axis(to_axis(pos) + (i - (len(series) - 1) / 2) * width)
            axes.errorbar(at, mean, yerr=np.clip(err, 0, None), fmt='o',
                          color=color, markersize=4, capsize=3, label=label)
    for name, (fmt, points) in (marks or {}).items():
        for i, label in enumerate(series):
            if label in points:
                axes.plot(*points[label], fmt, color=f'C{i % 10}')
        axes.plot([], [], fmt, color='black', label=name)  # legend only
    if reference is not None:
        axes.axhline(reference, linestyle='--', color='black', linewidth=0.8)
    if logx:
        axes.set_xscale('log', base=2 if xscale == 'log2' else 10)
    if categorical or logx:  # One tick per x value
        axes.set_xticks(pos, [str(v) if categorical else f'{v:g}' for v in x])
        axes.xaxis.set_minor_locator(ticker.NullLocator())
    if categorical and len(x) > 3:  # Slanted names do not collide
        axes.set_xticklabels(axes.get_xticklabels(), rotation=30, ha='right')
    axes.set_xlabel(xlabel), axes.set_ylabel(ylabel)
    if len(series) > 1 or marks:
        axes.legend()
    axes.grid(axis='y' if categorical else 'both')  # No line through a bar
    return axes
```

### Reinforcement Learning Utilities <a id="reinforcement-learning-utilities" name="reinforcement-learning-utilities"></a>

<a id="utils-utility-functions-and-classes-18" name="utils-utility-functions-and-classes-18"></a>

```python

def plot_curves(curves, xlabel, ylabel, smooth=1, reference=None,  #@save
                ylim=None, x=None, xscale='linear', yscale='linear',
                band='range'):
    """One panel per call. `curves` maps a label to an array of shape
    [seed, step] (or [step] for a single seed); plots the seed median and a
    shaded band over the seeds: min to max (`band='range'`) or the
    interquartile range (`band='iqr'`, the better summary from five seeds
    on). `smooth`, if greater than 1, replaces each point by the mean of the
    `smooth` steps that end there, before the seed statistics; the first
    `smooth - 1` steps lack a full window and are dropped. `x` gives the
    position of each step (default 0, 1, 2, ...). `reference`, if given,
    draws a dashed horizontal line; `ylim` fixes the y-axis range; `xscale`
    and `yscale` take matplotlib's scale names, e.g. 'log'."""
    set_figsize((6, 4))
    for name, values in curves.items():
        values = np.atleast_2d(values)
        xs = np.arange(values.shape[1]) if x is None else np.asarray(x)
        if smooth > 1:
            kernel = np.ones(smooth) / smooth
            values = np.stack([np.convolve(v, kernel, 'valid')
                               for v in values])
            xs = xs[smooth - 1:]      # each window sits at its last step
        line, = plt.plot(xs, np.median(values, axis=0), label=name)
        if values.shape[0] > 1:
            lo, hi = ((values.min(axis=0), values.max(axis=0))
                      if band == 'range' else
                      np.percentile(values, [25, 75], axis=0))
            plt.fill_between(xs, lo, hi, alpha=0.2, color=line.get_color())
    if reference is not None:
        plt.axhline(reference, linestyle='--', color='gray')
    if ylim is not None:
        plt.ylim(ylim)
    plt.xscale(xscale)
    plt.yscale(yscale)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()

def plot_hist(samples, xlabel, ylabel, bins=60, vlines=()):  #@save
    """Overlaid histograms of `samples` (label -> values), dashed at `vlines`."""
    set_figsize((6, 4))
    for name, x in samples.items():
        plt.hist(x, bins=bins, alpha=0.5, label=name)
    for v in vlines:
        plt.axvline(v, linestyle='--', color='black')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()

def show_grid(desc, values, policy=None, titles=None,  #@save
              diverging=False, fmt='{:.2f}'):
    """A gridworld in the style of the chapter's figures. Each cell is
    shaded by `values` (white to blue, or with `diverging=True` red to blue
    around zero, for differences) and shows its state index (top left), its
    value (bottom left) and an arrow for the action of `policy`, if given.
    Holes are grey and the goal green; S, H and G sit at the bottom right.
    The grid shape is read from `desc` (e.g. `env.unwrapped.desc`).
    `values` and `policy` may each be a single frame, shape (num_states,),
    or a sequence of frames, shape (num_frames, num_states); `titles`, if
    given, labels each frame."""
    h, w = desc.shape
    values = np.atleast_2d(values).reshape(-1, h * w)
    if policy is not None:
        policy = np.atleast_2d(policy).reshape(-1, h * w)
    if diverging:
        top = max(np.abs(values).max(), 1e-12)
        cmap, norm = plt.get_cmap('RdBu'), plt.Normalize(-top, top)
    else:
        cmap = plt.get_cmap('Blues')
        norm = plt.Normalize(min(0.0, values.min()),
                             max(values.max(), 1e-12))
    move = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}   # (dx, dy)
    fig, axes = plt.subplots(1, len(values), squeeze=False,
                             figsize=(3.6 * len(values), 3.6))
    for k, ax in enumerate(axes[0]):
        for s in range(h * w):
            y, x = divmod(s, w)
            cell, v = desc[y, x].decode(), values[k, s]
            fill = {'H': ('#565D66', 0.55), 'G': ('#2CA02C', 0.35)}.get(
                cell, (cmap(norm(v)), 1.0))
            ax.add_patch(plt.Rectangle((x, y), 1, 1, fc=fill[0],
                                       alpha=fill[1], ec='black', lw=1.0))
            shade = np.abs(norm(v) - 0.5) * 2 if diverging else norm(v)
            ink = 'white' if cell == 'H' or (cell != 'G' and shade > 0.6) \
                else 'black'
            ax.text(x + 0.07, y + 0.07, str(s), ha='left', va='top',
                    fontsize=9, color=ink)
            if cell not in 'HG' or np.abs(v) > 1e-9:   # terminal: 0
                ax.text(x + 0.07, y + 0.93, fmt.format(v), ha='left',
                        va='bottom', fontsize=10, color=ink)
            if cell in 'SHG':
                ax.text(x + 0.82, y + 0.80, cell, ha='center', va='center',
                        fontsize=13, fontweight='bold', color=ink)
            if policy is not None and cell not in 'HG':
                dx, dy = move[int(policy[k, s])]
                ax.annotate('', xy=(x + 0.5 + 0.22 * dx, y + 0.45 + 0.22 * dy),
                            xytext=(x + 0.5 - 0.22 * dx,
                                    y + 0.45 - 0.22 * dy),
                            arrowprops=dict(arrowstyle='-|>', color=ink,
                                            lw=1.6, mutation_scale=14))
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_aspect('equal')
        ax.axis('off')
        if titles is not None:
            ax.set_title(titles[k])
    fig.tight_layout()

def run_seeds(train, num_seeds, **kwargs):  #@save
    """Run train(seed, **kwargs), a generator of curve points, per seed."""
    return np.array([list(train(seed, **kwargs)) for seed in range(num_seeds)])

def on_grid(runs, grid, col, smooth=1):  #@save
    """Resample per-episode rows (env step, value, ...) onto an env-step
    grid. For each run, drop the rows whose column `col` is NaN, average
    the column over the last `smooth` episodes, and interpolate linearly at
    the grid points; returns [run, grid point], the input of plot_curves."""
    out = []
    for r in runs:
        r = np.asarray(r, dtype=float)
        r = r[~np.isnan(r[:, col])]
        v = np.convolve(r[:, col], np.ones(smooth) / smooth, 'valid')
        out.append(np.interp(grid, r[smooth - 1:, 0], v))
    return np.stack(out)
```

`run_seeds` runs a training generator once per seed and stacks the curves it yields into one array of shape (seed, step, ...), the input `plot_curves` expects. Off-policy agents report once per episode, and seeds finish different numbers of episodes; `on_grid` puts such per-episode records on a common grid of environment steps, so that they too can be stacked and plotted.

<a id="utils-reinforcement-learning-utilities-1" name="utils-reinforcement-learning-utilities-1"></a>

```python
def plain_sgd(net, lr):  #@save
    """A plain SGD optimizer over the parameters of `net`."""
    return torch.optim.SGD(net.parameters(), lr=lr)
```

### Feature Networks for Image Scores <a id="subsec_utils_feature_cnn" name="subsec_utils_feature_cnn"></a>

The generative chapters score images in the features of a small CIFAR-10 classifier ([Section 16.5](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_dcgan)). `load_cifar10_arrays` returns the CIFAR-10 training and test images, scaled to $[-1, 1]$, with their labels. `FeatureCNN` is a classifier of three convolution blocks, each with batch normalization, ReLU and $2 \times 2$ max pooling, followed by global average pooling and a linear head; its `features` method returns the pooled features, and its `resolution` argument sets the size to which it first resizes its inputs, low-pass filtering them when it shrinks them. `train_feature_cnn` trains it with Adam under a one-cycle learning-rate schedule on random horizontal flips and, optionally, random shifts.

<a id="utils-feature-networks-for-image-scores" name="utils-feature-networks-for-image-scores"></a>

```python
#@save
def load_cifar10_arrays():
    """CIFAR-10 on the GPU if there is one, pixel values scaled to [-1, 1].
    Returns train_X, train_y, test_X, test_y."""
    import pickle, warnings  # not in the d2l library preamble
    d2l.DATA_HUB['cifar10'] = (
        'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz',
        '874905e36347c8536514d0a26261acf3bff89bc7')
    cifar_dir = d2l.download_extract('cifar10', 'cifar-10-batches-py')
    def load_batch(name):
        with open(f'{cifar_dir}/{name}', 'rb') as f, warnings.catch_warnings():
            warnings.simplefilter('ignore')   # legacy NumPy pickle format
            batch = pickle.load(f, encoding='bytes')
        X = torch.tensor(batch[b'data'], dtype=torch.float32)
        return X.reshape(-1, 3, 32, 32) / 127.5 - 1, torch.tensor(
            batch[b'labels'])
    Xs, ys = zip(*[load_batch(f'data_batch_{i}') for i in range(1, 6)])
    test_X, test_y = load_batch('test_batch')
    device = d2l.try_gpu()
    return (torch.cat(Xs).to(device), torch.cat(ys).to(device),
            test_X.to(device), test_y.to(device))

#@save
class FeatureCNN(nn.Module):
    """Three conv blocks, global average pooling, and a linear head. Inputs
    are first resized bilinearly to resolution x resolution."""
    def __init__(self, feature_dim=128, resolution=32):
        super().__init__()
        self.resolution = resolution
        widths = [3, 32, 64, feature_dim]
        self.blocks = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1),
                           nn.BatchNorm2d(c_out), nn.ReLU(),
                           nn.MaxPool2d(2))
             for c_in, c_out in zip(widths[:-1], widths[1:])])
        self.head = nn.Linear(feature_dim, 10)

    def features(self, x):
        if x.shape[-1] != self.resolution:
            x = F.interpolate(x, size=(self.resolution, self.resolution),
                              mode='bilinear', antialias=True)
        for block in self.blocks:
            x = block(x)
        return x.mean(dim=(2, 3))

    def forward(self, x):
        return self.head(self.features(x))

#@save
def train_feature_cnn(cnn, X, y, num_epochs=15, max_lr=0.003,
                      batch_size=256, shift=0, seed=0):
    """Train on random horizontal flips, plus random shifts of up to `shift`
    pixels, with a one-cycle learning rate; end in evaluation mode."""
    gen = torch.Generator(X.device).manual_seed(seed)  # local random streams
    gen_shift = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(cnn.parameters())
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr, total_steps=num_epochs * (len(X) // batch_size),
        cycle_momentum=False)
    h, w = X.shape[2:]
    cnn.train()
    for epoch in range(num_epochs):
        order = torch.randperm(len(X), device=X.device, generator=gen)
        for i in range(0, len(order) - batch_size + 1, batch_size):
            Xb, yb = X[order[i:i + batch_size]], y[order[i:i + batch_size]]
            flip = torch.rand(len(Xb), 1, 1, 1, device=X.device,
                              generator=gen) < 0.5
            Xb = torch.where(flip, Xb.flip(-1), Xb)
            a, b = torch.randint(0, 2 * shift + 1, (2,),
                                 generator=gen_shift).tolist()
            Xb = F.pad(Xb, (shift,) * 4, mode='reflect')[..., a:a + h, b:b + w]
            loss = F.cross_entropy(cnn(Xb), yb)
            opt.zero_grad(), loss.backward(), opt.step(), sched.step()
    cnn.eval()
```

### Training Utilities <a id="training-utilities" name="training-utilities"></a>

The following legacy helper functions are retained for backward compatibility:

<a id="utils-utility-functions-and-classes-8" name="utils-utility-functions-and-classes-8"></a>

```python

def load_array(data_arrays, batch_size, is_train=True):  #@save
    """Construct a PyTorch data iterator."""
    dataset = torch.utils.data.TensorDataset(*data_arrays)
    return torch.utils.data.DataLoader(dataset, batch_size, shuffle=is_train)

def sgd(params, lr, batch_size): #@save
    """Minibatch stochastic gradient descent."""
    with torch.no_grad():
        for param in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()

def get_dataloader_workers():  #@save
    """Use 4 processes to read the data."""
    return 4

def load_data_fashion_mnist(batch_size, resize=None):  #@save
    """Download the Fashion-MNIST dataset and then load it into memory."""
    trans = [transforms.ToTensor()]
    if resize:
        trans.insert(0, transforms.Resize(resize))
    trans = transforms.Compose(trans)
    mnist_train = torchvision.datasets.FashionMNIST(
        root="../data", train=True, transform=trans, download=True)
    mnist_test = torchvision.datasets.FashionMNIST(
        root="../data", train=False, transform=trans, download=True)
    return (torch.utils.data.DataLoader(mnist_train, batch_size, shuffle=True,
                                        num_workers=get_dataloader_workers()),
            torch.utils.data.DataLoader(mnist_test, batch_size, shuffle=False,
                                        num_workers=get_dataloader_workers()))

def evaluate_accuracy_gpu(net, data_iter, device=None): #@save
    """Compute the accuracy for a model on a dataset using a GPU."""
    if isinstance(net, nn.Module):
        net.eval()  # Set the model to evaluation mode
        if not device:
            device = next(iter(net.parameters())).device
    # No. of correct predictions, no. of predictions
    metric = d2l.Accumulator(2)

    with torch.no_grad():
        for X, y in data_iter:
            if isinstance(X, list):
                # Required for BERT Fine-tuning (to be covered later)
                X = [x.to(device) for x in X]
            else:
                X = X.to(device)
            y = y.to(device)
            metric.add(d2l.accuracy(net(X), y), d2l.size(y))
    return metric[0] / metric[1]

#@save
def train_ch6(net, train_iter, test_iter, num_epochs, lr, device):
    """Train a model with a GPU (defined in Chapter 6)."""
    def init_weights(m):
        if type(m) == nn.Linear or type(m) == nn.Conv2d:
            nn.init.xavier_uniform_(m.weight)
    net.apply(init_weights)
    print('training on', device)
    net.to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    loss = nn.CrossEntropyLoss()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=['train loss', 'train acc', 'test acc'])
    timer, num_batches = d2l.Timer(), len(train_iter)
    for epoch in range(num_epochs):
        # Sum of training loss, sum of training accuracy, no. of examples
        metric = d2l.Accumulator(3)
        net.train()
        for i, (X, y) in enumerate(train_iter):
            timer.start()
            optimizer.zero_grad()
            X, y = X.to(device), y.to(device)
            y_hat = net(X)
            l = loss(y_hat, y)
            l.backward()
            optimizer.step()
            with torch.no_grad():
                metric.add(l * X.shape[0], d2l.accuracy(y_hat, y), X.shape[0])
            timer.stop()
            train_l = metric[0] / metric[2]
            train_acc = metric[1] / metric[2]
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (train_l, train_acc, None))
        test_acc = evaluate_accuracy_gpu(net, test_iter)
        animator.add(epoch + 1, (None, None, test_acc))
    print(f'loss {train_l:.3f}, train acc {train_acc:.3f}, '
          f'test acc {test_acc:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(device)}')
```

<a id="utils-utility-functions-and-classes-10" name="utils-utility-functions-and-classes-10"></a>

```python
def show_images(imgs, num_rows, num_cols, titles=None, scale=1.5,  #@save
                cmap=None, vmin=None, vmax=None):
    """Plot a list of images (cmap colors single-channel images, on the
    color scale from vmin to vmax if given)."""
    figsize = (num_cols * scale, num_rows * scale)
    _, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize)
    axes = axes.flatten()
    for i, (ax, img) in enumerate(zip(axes, imgs)):
        try:
            img = d2l.numpy(img)
        except:
            pass
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.axes.get_xaxis().set_visible(False)
        ax.axes.get_yaxis().set_visible(False)
        if titles:
            ax.set_title(titles[i])
    return axes
```

`show_heatmaps` draws matrices as grids of colored cells, one panel per
matrix. Its argument has the shape (rows of panels, columns of panels,
height, width). By default all panels share one color scale and one
colorbar; `cbar='each'` gives every panel its own scale and colorbar, and
`cbar=False` draws none. Ticks mark integer rows and columns, and
`xticklabels` and `yticklabels` name them, e.g., by token. It displays the
confusion matrix of [Section 3.3](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax_scratch) and the attention weights
of [Chapter 10](16_chapter_attention.md#chap_attention).

<a id="utils-training-utilities-1" name="utils-training-utilities-1"></a>

```python
def show_heatmaps(matrices, xlabel, ylabel, titles=None,  #@save
                  figsize=(2.5, 2.5), cmap='Reds', cbar=True,
                  xticklabels=None, yticklabels=None):
    """Show heatmaps of matrices; cbar is True (shared), 'each' or False."""
    d2l.use_svg_display()
    matrices = d2l.numpy(matrices)
    num_rows, num_cols, height, width = matrices.shape
    fig, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize,
                                 sharex=True, sharey=True, squeeze=False)
    # All panels share one color scale (one norm) unless each gets its own
    lims = {} if cbar == 'each' else dict(norm=d2l.plt.Normalize(
        matrices.min(), matrices.max()))
    for i, (row_axes, row_matrices) in enumerate(zip(axes, matrices)):
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matrices)):
            pcm = ax.imshow(matrix, cmap=cmap, **lims)
            if cbar == 'each':
                fig.colorbar(pcm, ax=ax, shrink=0.6)
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            if titles:
                ax.set_title(titles[j])
    # Shared axes: setting the ticks of one panel sets them for all
    for axis, n, labels in ((ax.xaxis, width, xticklabels),
                            (ax.yaxis, height, yticklabels)):
        if labels is None:
            axis.set_major_locator(d2l.plt.MaxNLocator(
                'auto', integer=True, steps=[1, 2, 2.5, 5, 10]))
        else:  # Named ticks; names along the x-axis read vertically
            axis.set_ticks(range(n), labels,
                           rotation=90 if axis is ax.xaxis else 0)
    if cbar is True:
        fig.colorbar(pcm, ax=axes, shrink=0.6);
```

<a id="utils-utility-functions-and-classes-11" name="utils-utility-functions-and-classes-11"></a>

```python

def linreg(X, w, b):  #@save
    """The linear regression model."""
    return d2l.matmul(X, w) + b

def squared_loss(y_hat, y):  #@save
    """Squared loss."""
    return (y_hat - d2l.reshape(y, y_hat.shape)) ** 2 / 2

def get_fashion_mnist_labels(labels):  #@save
    """Return text labels for the Fashion-MNIST dataset."""
    text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat',
                   'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
    return [text_labels[int(i)] for i in labels]

class Animator:  #@save
    """For plotting data in animation."""
    def __init__(self, xlabel=None, ylabel=None, legend=None, xlim=None,
                 ylim=None, xscale='linear', yscale='linear',
                 fmts=('-', 'm--', 'g-.', 'r:'), nrows=1, ncols=1,
                 figsize=(3.5, 2.5)):
        # Incrementally plot multiple lines
        if legend is None:
            legend = []
        d2l.use_svg_display()
        self.fig, self.axes = d2l.plt.subplots(nrows, ncols, figsize=figsize)
        if nrows * ncols == 1:
            self.axes = [self.axes, ]
        # Use a lambda function to capture arguments
        self.config_axes = lambda: d2l.set_axes(
            self.axes[0], xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
        self.X, self.Y, self.fmts = None, None, fmts

    def add(self, x, y):
        # Add multiple data points into the figure
        if not hasattr(y, "__len__"):
            y = [y]
        n = len(y)
        if not hasattr(x, "__len__"):
            x = [x] * n
        if not self.X:
            self.X = [[] for _ in range(n)]
        if not self.Y:
            self.Y = [[] for _ in range(n)]
        for i, (a, b) in enumerate(zip(x, y)):
            if a is not None and b is not None:
                self.X[i].append(a)
                self.Y[i].append(b)
        self.axes[0].cla()
        for x, y, fmt in zip(self.X, self.Y, self.fmts):
            self.axes[0].plot(x, y, fmt)
        self.config_axes()
        display.display(self.fig)
        display.clear_output(wait=True)

class Accumulator:  #@save
    """For accumulating sums over `n` variables."""
    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self):
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def accuracy(y_hat, y):  #@save
    """Compute the number of correct predictions."""
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = d2l.argmax(y_hat, axis=1)
    elif (len(y_hat.shape) > 1 and y_hat.shape[-1] == 1) or y_hat.dtype != y.dtype:
        # Binary classification with float scores (logits or probabilities):
        # threshold at 0 (logits) to get class labels, then reshape to match y.
        y_hat = d2l.astype(y_hat > 0, y.dtype).reshape(y.shape)
    cmp = d2l.astype(y_hat, y.dtype) == y
    return float(d2l.reduce_sum(d2l.astype(cmp, y.dtype)))
```

<a id="utils-utility-functions-and-classes-12" name="utils-utility-functions-and-classes-12"></a>

```python

import os
import requests
import zipfile
import tarfile
import hashlib

def download(url, folder='../data', sha1_hash=None):  #@save
    """Download a file to folder and return the local filepath."""
    if not url.startswith('http'):
        # For back compatibility
        url, sha1_hash = DATA_HUB[url]
    os.makedirs(folder, exist_ok=True)
    fname = os.path.join(folder, url.split('/')[-1])
    # Check if hit cache
    if os.path.exists(fname) and sha1_hash:
        sha1 = hashlib.sha1()
        with open(fname, 'rb') as f:
            while True:
                data = f.read(1048576)
                if not data:
                    break
                sha1.update(data)
        if sha1.hexdigest() == sha1_hash:
            return fname
    # Download
    import tempfile
    print(f'Downloading {fname} from {url}...')
    r = requests.get(url, stream=True, verify=True)
    fd, tmp = tempfile.mkstemp(dir=folder)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(r.content)
        os.replace(tmp, fname)
    except BaseException:
        os.unlink(tmp)
        raise
    return fname

def extract(filename, folder=None):  #@save
    """Extract a zip/tar file into folder."""
    import tempfile, shutil
    base_dir = os.path.dirname(filename)
    _, ext = os.path.splitext(filename)
    assert ext in ('.zip', '.tar', '.gz'), 'Only support zip/tar files.'
    opener = zipfile.ZipFile if ext == '.zip' else tarfile.open
    if folder is None:
        folder = base_dir
    tmp = tempfile.mkdtemp(dir=folder)
    try:
        with opener(filename, 'r') as fp:
            fp.extractall(tmp)
        for name in os.listdir(tmp):
            src = os.path.join(tmp, name)
            dst = os.path.join(folder, name)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            os.rename(src, dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
```

<a id="utils-utility-functions-and-classes-13" name="utils-utility-functions-and-classes-13"></a>

```python

def download_extract(name, folder=None):  #@save
    """Download and extract a zip/tar file."""
    fname = download(name)
    base_dir = os.path.dirname(fname)
    data_dir, ext = os.path.splitext(fname)
    target = os.path.join(base_dir, folder) if folder else data_dir
    # Skip re-extraction if a completion marker exists (extracting many small
    # files is slow and unnecessary when the archive is already unpacked).
    marker = fname + '.extracted'
    if os.path.exists(marker):
        return target
    if ext == '.zip':
        fp = zipfile.ZipFile(fname, 'r')
    elif ext in ('.tar', '.gz'):
        fp = tarfile.open(fname, 'r')
    else:
        assert False, 'Only zip/tar files can be extracted.'
    fp.extractall(base_dir)
    open(marker, 'w').close()
    return target

def tokenize(lines, token='word'):  #@save
    """Split text lines into word or character tokens."""
    assert token in ('word', 'char'), 'Unknown token type: ' + token
    return [line.split() if token == 'word' else list(line) for line in lines]

```

<a id="utils-utility-functions-and-classes-14" name="utils-utility-functions-and-classes-14"></a>

```python

def evaluate_loss(net, data_iter, loss):  #@save
    """Evaluate the loss of a model on the given dataset."""
    metric = d2l.Accumulator(2)  # Sum of losses, no. of examples
    for X, y in data_iter:
        out = net(X)
        y = d2l.reshape(y, out.shape)
        l = loss(out, y)
        metric.add(d2l.reduce_sum(l), d2l.size(l))
    return metric[0] / metric[1]
```

<a id="utils-utility-functions-and-classes-15" name="utils-utility-functions-and-classes-15"></a>

```python
def grad_clipping(net, theta):  #@save
    """Clip the gradient."""
    if isinstance(net, nn.Module):
        params = [p for p in net.parameters() if p.requires_grad]
    else:
        params = net.params
    norm = torch.sqrt(sum(torch.sum((p.grad ** 2)) for p in params))
    if norm > theta:
        for param in params:
            param.grad[:] *= theta / norm
```

### Sequence and Attention Utilities <a id="sequence-and-attention-utilities" name="sequence-and-attention-utilities"></a>

<a id="utils-utility-functions-and-classes-16" name="utils-utility-functions-and-classes-16"></a>

```python
#@save
d2l.DATA_HUB['fra-eng'] = (d2l.DATA_URL + 'fra-eng.zip',
                           '94646ad1522d915e7b0f9296181140edcf86a4f5')

#@save
def read_data_nmt():
    """Load the English-French dataset."""
    data_dir = d2l.download_extract('fra-eng')
    with open(os.path.join(data_dir, 'fra.txt'), 'r', encoding='utf-8') as f:
        return f.read()

#@save
def preprocess_nmt(text):
    """Preprocess the English-French dataset."""
    def no_space(char, prev_char):
        return char in set(',.!?') and prev_char != ' '

    # Replace non-breaking space with space, and convert uppercase letters to
    # lowercase ones
    text = text.replace('\u202f', ' ').replace('\xa0', ' ').lower()
    # Insert space between words and punctuation marks
    out = [' ' + char if i > 0 and no_space(char, text[i - 1]) else char
           for i, char in enumerate(text)]
    return ''.join(out)

#@save
def tokenize_nmt(text, num_examples=None):
    """Tokenize the English-French dataset."""
    source, target = [], []
    for i, line in enumerate(text.split('\n')):
        if num_examples and i > num_examples:
            break
        parts = line.split('\t')
        if len(parts) == 2:
            source.append(parts[0].split(' '))
            target.append(parts[1].split(' '))
    return source, target

    
#@save
def truncate_pad(line, num_steps, padding_token):
    """Truncate or pad sequences."""
    if len(line) > num_steps:
        return line[:num_steps]  # Truncate
    return line + [padding_token] * (num_steps - len(line))  # Pad

#@save
def build_array_nmt(lines, vocab, num_steps):
    """Transform text sequences of machine translation into minibatches."""
    lines = [vocab[l] for l in lines]
    lines = [l + [vocab['<eos>']] for l in lines]
    array = d2l.tensor([truncate_pad(
        l, num_steps, vocab['<pad>']) for l in lines])
    valid_len = d2l.reduce_sum(
        d2l.astype(array != vocab['<pad>'], d2l.int32), 1)
    return array, valid_len

#@save
def load_data_nmt(batch_size, num_steps, num_examples=600):
    """Return the iterator and the vocabularies of the translation dataset."""
    text = preprocess_nmt(read_data_nmt())
    source, target = tokenize_nmt(text, num_examples)
    src_vocab = d2l.Vocab(source, min_freq=2,
                          reserved_tokens=['<pad>', '<bos>', '<eos>'])
    tgt_vocab = d2l.Vocab(target, min_freq=2,
                          reserved_tokens=['<pad>', '<bos>', '<eos>'])
    src_array, src_valid_len = build_array_nmt(source, src_vocab, num_steps)
    tgt_array, tgt_valid_len = build_array_nmt(target, tgt_vocab, num_steps)
    data_arrays = (src_array, src_valid_len, tgt_array, tgt_valid_len)
    data_iter = d2l.load_array(data_arrays, batch_size)
    return data_iter, src_vocab, tgt_vocab
```

<a id="utils-utility-functions-and-classes-17" name="utils-utility-functions-and-classes-17"></a>

```python
#@save
def sequence_mask(X, valid_len, value=0):
    """Mask irrelevant entries in sequences."""
    maxlen = X.size(1)
    mask = torch.arange((maxlen), dtype=torch.float32,
                        device=X.device)[None, :] < valid_len[:, None]
    X[~mask] = value
    return X

    
#@save
class MaskedSoftmaxCELoss(nn.CrossEntropyLoss):
    """The softmax cross-entropy loss with masks."""
    # `pred` shape: (`batch_size`, `num_steps`, `vocab_size`)
    # `label` shape: (`batch_size`, `num_steps`)
    # `valid_len` shape: (`batch_size`,)
    def __init__(self):
        super().__init__(reduction='none')

    def forward(self, pred, label, valid_len):
        weights = torch.ones_like(label)
        weights = sequence_mask(weights, valid_len)
        unweighted_loss = super().forward(pred.permute(0, 2, 1), label)
        weighted_loss = (unweighted_loss * weights).mean(dim=1)
        return weighted_loss
    
#@save
def train_seq2seq(net, data_iter, lr, num_epochs, tgt_vocab, device):
    """Train a model for sequence to sequence."""
    def xavier_init_weights(m):
        if type(m) == nn.Linear:
            nn.init.xavier_uniform_(m.weight)
        if type(m) == nn.GRU:
            for param in m._flat_weights_names:
                if "weight" in param:
                    nn.init.xavier_uniform_(m._parameters[param])
    net.apply(xavier_init_weights)
    net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    loss = MaskedSoftmaxCELoss()
    net.train()
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs])
    for epoch in range(num_epochs):
        timer = d2l.Timer()
        metric = d2l.Accumulator(2)  # Sum of training loss, no. of tokens
        for batch in data_iter:
            optimizer.zero_grad()
            X, X_valid_len, Y, Y_valid_len = [x.to(device) for x in batch]
            bos = torch.tensor([tgt_vocab['<bos>']] * Y.shape[0],
                               device=device).reshape(-1, 1)
            dec_input = d2l.concat([bos, Y[:, :-1]], 1)  # Teacher forcing
            Y_hat, _ = net(X, dec_input, X_valid_len)
            l = loss(Y_hat, Y, Y_valid_len)
            l.sum().backward()  # Make the loss scalar for `backward`
            d2l.grad_clipping(net, 1)
            num_tokens = Y_valid_len.sum()
            optimizer.step()
            with torch.no_grad():
                metric.add(l.sum(), num_tokens)
        if (epoch + 1) % 10 == 0:
            animator.add(epoch + 1, (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, {metric[1] / timer.stop():.1f} '
          f'tokens/sec on {str(device)}')
    

#@save
def predict_seq2seq(net, src_sentence, src_vocab, tgt_vocab, num_steps,
                    device, save_attention_weights=False):
    """Predict for sequence to sequence."""
    # Set `net` to eval mode for inference
    net.eval()
    src_tokens = src_vocab[src_sentence.lower().split(' ')] + [
        src_vocab['<eos>']]
    enc_valid_len = torch.tensor([len(src_tokens)], device=device)
    src_tokens = d2l.truncate_pad(src_tokens, num_steps, src_vocab['<pad>'])
    # Add the batch axis
    enc_X = torch.unsqueeze(
        torch.tensor(src_tokens, dtype=torch.long, device=device), dim=0)
    enc_outputs = net.encoder(enc_X, enc_valid_len)
    dec_state = net.decoder.init_state(enc_outputs, enc_valid_len)
    # Add the batch axis
    dec_X = torch.unsqueeze(torch.tensor(
        [tgt_vocab['<bos>']], dtype=torch.long, device=device), dim=0)
    output_seq, attention_weight_seq = [], []
    for _ in range(num_steps):
        Y, dec_state = net.decoder(dec_X, dec_state)
        # We use the token with the highest prediction likelihood as input
        # of the decoder at the next time step
        dec_X = Y.argmax(dim=2)
        pred = dec_X.squeeze(dim=0).type(torch.int32).item()
        # Save attention weights (to be covered later)
        if save_attention_weights:
            attention_weight_seq.append(net.decoder.attention_weights)
        # Once the end-of-sequence token is predicted, the generation of the
        # output sequence is complete
        if pred == tgt_vocab['<eos>']:
            break
        output_seq.append(pred)
    return ' '.join(tgt_vocab.to_tokens(output_seq)), attention_weight_seq
```

#### Embedding Gradients for Small Vocabularies <a id="subsec_utils_embed" name="subsec_utils_embed"></a>

### A Note on Framework Coverage <a id="a-note-on-framework-coverage" name="a-note-on-framework-coverage"></a>

The legacy helpers in this section (`train_ch6`,
`train_seq2seq`, `predict_seq2seq`, `MaskedSoftmaxCELoss`) are kept for
parity with the original D2L implementation, which predates the unified
`d2l.Trainer` class introduced in this edition. They are not provided for
JAX. If you are reading the JAX tab,
the corresponding chapters use `d2l.Trainer.fit(model, data)` end-to-end;
the corresponding per-batch logic is implemented in
`Trainer.fit_epoch` and the `@d2l.add_to_class` extensions defined
alongside it. `evaluate_accuracy` exists in all four frameworks: PyTorch
and JAX define `evaluate_accuracy(model, batches)` in
[Section 9.3](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_test_models), and the MXNet and TensorFlow tabs retain the
legacy `evaluate_accuracy(net, data_iter)` above.

[Discussions](https://d2l.discourse.group/t/36849)

## The `d2l` API Reference <a id="sec_d2l" name="sec_d2l"></a>

This section lists the classes and functions in the `d2l` package
alphabetically and links each entry to its definition and explanation in the
book.
The generated modules are also available in this book's
[GitHub repository](https://github.com/smolix/d2l-neu/tree/main/d2l).

### Classes <a id="classes" name="classes"></a>

### Functions <a id="functions" name="functions"></a>

[Discussions](https://d2l.discourse.group/t/36850)
