# Attention <a id="chap_attention" name="chap_attention"></a>

## Table of Contents

- [Queries, Keys, and Values](#sec_queries-keys-values)
  - [Attention as Differentiable Lookup](#attention-as-differentiable-lookup)
  - [Attention Pooling with Fixed Kernels](#sec_attention-pooling)
    - [Kernels and the Nadaraya--Watson Estimator](#kernels-and-the-nadaraya-watson-estimator)
    - [The Bandwidth](#the-bandwidth)
  - [Attention Weights as a Diagnostic](#attention-weights-as-a-diagnostic)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Attention Scoring and Masking](#sec_attention-scoring-functions)
  - [Dot-Product Attention](#dot-product-attention)
    - [A Worked Example](#subsec_attention-worked-example)
    - [Score Variance and the $1/\sqrt{d}$ Factor](#score-variance-and-the-1-d-factor)
  - [Masking](#masking)
    - [The Masked Softmax Operation](#the-masked-softmax-operation)
    - [Causal Masking](#causal-masking)
    - [Composing Masks](#subsec_composing-masks)
  - [Attention for a Minibatch](#attention-for-a-minibatch)
    - [The DotProductAttention Class](#subsec_dot-product-attention-class)
    - [Matching the Letters of Two Words](#subsec_cross-attention-alignment)
  - [Attention as Learned Alignment](#subsec_learned-alignment)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Self-Attention and Multiple Heads](#sec_multihead-attention)
  - [Self-Attention](#self-attention)
    - [One Head on One Sentence](#one-head-on-one-sentence)
    - [Separate Maps for Queries and Keys](#separate-maps-for-queries-and-keys)
  - [Limits of a Single Head](#subsec_one-mixture-bottleneck)
  - [Multi-Head Attention](#multi-head-attention)
    - [Projected Heads](#projected-heads)
    - [Parameter and FLOP Counts](#parameter-and-flop-counts)
    - [Comparison with Convolution and Recurrence](#comparison-with-convolution-and-recurrence)
    - [Implementation](#implementation)
    - [Learned Heads on the Copy-Both Task](#subsec_copy-both-learned)
    - [Shared Keys and Values](#subsec_kv-head-sharing)
  - [Cross-Attention](#cross-attention)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Positional Information](#sec_positional-information)
  - [Permutation Equivariance](#subsec_pos-ignores-order)
  - [Absolute Position Embeddings](#absolute-position-embeddings)
    - [Learned Positions](#learned-positions)
    - [Sinusoidal Encodings](#subsec_pos-sinusoidal)
    - [Sinusoidal Encodings as Rotations](#sinusoidal-encodings-as-rotations)
  - [Rotary Position Embeddings](#subsec_pos-rope)
  - [Distance Penalties and No Encoding](#distance-penalties-and-no-encoding)
  - [Extrapolation Beyond the Training Length](#extrapolation-beyond-the-training-length)
    - [The Language Model TinyCharLM](#subsec_tinycharlm)
    - [The Experiment](#subsec_pos-experiment)
    - [Extending a Trained Model's Context](#subsec_pos-context-extension)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [The Cost of Attention](#sec_attention-at-scale)
  - [Quadratic Time and Memory](#quadratic-time-and-memory)
    - [Counting FLOPs](#counting-flops)
    - [Counting Memory](#subsec_attn-counting-memory)
    - [Measuring Time](#measuring-time)
  - [Exact Attention Without the Matrix](#exact-attention-without-the-matrix)
    - [Blockwise Online Softmax](#blockwise-online-softmax)
    - [A Chunked Implementation](#subsec_attn-chunked)
    - [Memory Traffic and Fused Kernels](#memory-traffic-and-fused-kernels)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Windowed and Linear Attention](#sec_windowed-linear-attention)
  - [Sliding-Window Attention](#sliding-window-attention)
    - [The Band Mask](#the-band-mask)
    - [Receptive Field Growth with Depth](#subsec_attn-receptive-field)
    - [Global Layers](#global-layers)
    - [Tiles in a Fused Kernel](#tiles-in-a-fused-kernel)
    - [Windowed and Dense Kernels Compared](#windowed-and-dense-kernels-compared)
  - [Linear Attention](#linear-attention)
    - [Kernelizing the Score](#kernelizing-the-score)
    - [Chunked Computation](#chunked-computation)
    - [Capacity and Sharpness](#capacity-and-sharpness)
    - [Recall Under Each Mechanism](#recall-under-each-mechanism)
  - [Choosing a Mechanism](#choosing-a-mechanism)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Attention Circuits](#sec_what-attention-computes)
  - [Circuits and the Residual Stream](#circuits-and-the-residual-stream)
    - [QK and OV Circuits](#qk-and-ov-circuits)
    - [Residual Representations Across Layers](#residual-representations-across-layers)
    - [Bigrams, Skip-Trigrams, and the Limits of One Layer](#bigrams-skip-trigrams-and-the-limits-of-one-layer)
  - [Copying and Induction](#copying-and-induction)
    - [A Repeated-Sequence Task](#a-repeated-sequence-task)
    - [A Fixed-Offset Solution](#subsec_fixed-offset-shortcut)
    - [A Two-Block Induction Circuit](#subsec_two-block-induction)
  - [Evidence for the Circuit](#evidence-for-the-circuit)
    - [Attention Patterns of the Learned Heads](#attention-patterns-of-the-learned-heads)
    - [The Copy Matrix](#the-copy-matrix)
    - [Head Ablation](#subsec_head-ablation)
  - [In-Context Learning](#in-context-learning)
    - [Generalization to Unseen Patterns](#subsec_unseen-patterns)
    - [Induction Heads in Larger Models](#subsec_induction-larger-models)
  - [Attention Weights as Explanations](#attention-weights-as-explanations)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Further Reading](#sec_attention-further-reading)
  - [The Lookup and Its Normalization](#the-lookup-and-its-normalization)
    - [Attention as Associative Memory](#attention-as-associative-memory)
    - [Monotone Alignment](#monotone-alignment)
    - [Weights That Need Not Sum to One](#subsec_attention-fr-sinks)
  - [Self-Attention and Heads](#self-attention-and-heads)
    - [Origins and Head Redundancy](#origins-and-head-redundancy)
  - [Positions](#positions)
    - [Learned Relative Positions](#learned-relative-positions)
    - [RoPE in Trained Models](#subsec_attention-fr-rope)
    - [Length Generalization and Long-Context Utilization](#length-generalization-and-long-context-utilization)
  - [Cost](#cost)
    - [Early Linear-Complexity Approximations](#early-linear-complexity-approximations)
    - [Windows and Content-Adaptive Sparsity in Released Models](#windows-and-content-adaptive-sparsity-in-released-models)
    - [FlashAttention-2, FlashAttention-3, and FlexAttention](#flashattention-2-flashattention-3-and-flexattention)
    - [Gated Recurrences and Hybrids](#subsec_attention-fr-gated)
  - [Circuits in Large Models](#circuits-in-large-models)
    - [Activation Patching, Superposition, and Explanation](#activation-patching-superposition-and-explanation)
    - [In-Context Learning as an Algorithm](#in-context-learning-as-an-algorithm)
  - [Recommended Resources](#recommended-resources)

The recurrent models of [Chapter 8](13_chapter_recurrent-neural-networks.md#chap_rnn) read a sequence one token at a
time and compress everything they have seen into a hidden state of fixed
size. If a prediction near the end of a long document depends on a detail
from the first paragraph, the recurrent network must have written that detail
into its hidden state long before knowing it would be needed. Rather than
compressing history into a single vector, can a network retain a
representation at every position and retrieve only what the current
prediction requires?

*Attention* does exactly this. At each lookup, a *query* vector representing
what the current position seeks is scored against a *key* vector at every
candidate position. A softmax converts those scores into nonnegative weights
that sum to one, and the layer returns the weighted average of the *value*
vectors stored at those positions. Because a weighted average is smooth,
gradient descent can train the projections that produce queries, keys, and
values end to end. Running several such lookups in parallel gives *multi-head
attention*. Introduced for neural machine translation so a decoder could
consult every source word directly (Bahdanau et al., 2014),
attention became the sole position-mixing operation in the Transformer
(Vaswani et al., 2017).

Replacing recurrence with all-pairs lookup introduces three new challenges:

1. **Order blindness:** A weighted sum is invariant to permutations of its
   inputs, so positional information must be injected explicitly.
2. **Quadratic scaling:** Scoring all pairs of $n$ tokens requires $O(n^2)$
   operations and memory, motivating both IO-aware exact kernels and sub-quadratic
   approximations.
3. **Mechanistic interpretation:** Attention weights show *where* a head
   reads, not *what* function it computes across layers.

The first three sections construct the layer: differentiable key--value
lookup ([Section 10.1](#sec_queries-keys-values)), scaled dot-product scoring and
boolean masking ([Section 10.2](#sec_attention-scoring-functions)), and multi-head
self-attention ([Section 10.3](#sec_multihead-attention)).
[Section 10.4](#sec_positional-information) addresses sequence order through
absolute, rotary (RoPE), and relative (ALiBi) positional encodings. The next
two sections address computational scale: [Section 10.5](#sec_attention-at-scale)
derives tiled online-softmax kernels (FlashAttention) that avoid
materializing the $n \times n$ score matrix, and
[Section 10.6](#sec_windowed-linear-attention) examines sliding-window and linear
attention variants. Finally, [Section 10.7](#sec_what-attention-computes) analyzes
trained attention circuits through the residual stream, QK/OV decompositions,
and two-layer induction heads, and [Further Reading](#sec_attention-further-reading)
surveys extensions and primary literature.

Readers heading directly to [Chapter 11](17_chapter_transformers.md#chap_transformers) need only the first
four sections and the residual-stream formulation at the start of
[Section 10.7](#sec_what-attention-computes); the sections on computational cost can
be read alongside [Section 11.3](17_chapter_transformers.md#sec_kv-cache) and [Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn).

## Queries, Keys, and Values <a id="sec_queries-keys-values" name="sec_queries-keys-values"></a>

A recurrent neural network ([Section 8.4](13_chapter_recurrent-neural-networks.md#sec_rnn)) compresses everything it has
read into a fixed-size state vector before knowing which details a later
prediction will require. For example, a recurrent model with hidden dimension
768 reading 1,024 tokens must summarize all 1,024 positions in 768 numbers.

A database avoids premature compression by storing records verbatim and
deciding what to retrieve only when a query arrives. However, an exact
database lookup is discontinuous: given key--value pairs
$\mathcal{D}=\{(2,10),(5,20)\}$, the exact query $q=5$ returns $20$, whereas
$q=4$ matches no key. To train with gradient descent, we replace hard lookup
with a *soft* lookup that scores every key—say, by negative squared distance
$a(q,k)=-(q-k)^2$—and converts the scores into convex weights via a softmax.
At $q=4$, the scores for keys $2$ and $5$ are $-4$ and $-1$, giving weights
$e^{-4}/(e^{-4}+e^{-1}) \approx 0.05$ and $0.95$, and a weighted value
$0.05 \cdot 10 + 0.95 \cdot 20 \approx 19.5$. The output varies smoothly
with the query, scales to any number of stored records, and requires no
fixed-size bottleneck prior to querying.

This differentiable key--value lookup is the *attention mechanism*
(Bahdanau et al., 2014). We first formulate attention pooling for
vector queries, keys, and values, and then examine its classical
nonparametric precursor, Nadaraya--Watson kernel regression, where a single
bandwidth parameter controls the sharpness of the lookup.

<a id="queries-keys-values-queries-keys-and-values" name="queries-keys-values-queries-keys-and-values"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Attention as Differentiable Lookup <a id="attention-as-differentiable-lookup" name="attention-as-differentiable-lookup"></a>

Let $\mathcal{D} \stackrel{\textrm{def}}{=} \{(\mathbf{k}_1, \mathbf{v}_1),
\ldots, (\mathbf{k}_m, \mathbf{v}_m)\}$ be a database of $m$ key--value pairs
with keys $\mathbf{k}_i \in \mathbb{R}^{d}$ and values $\mathbf{v}_i \in
\mathbb{R}^{d_v}$. Given a query $\mathbf{q} \in \mathbb{R}^{d}$, *attention
pooling* returns a weighted sum of the values:

$$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i) \mathbf{v}_i,$$

<p align="right">(10.1.1)</p>

<a id="eq_attention_pooling" name="eq_attention_pooling"></a>

where $\alpha(\mathbf{q},\mathbf{k}_i) \ge 0$ and $\sum_{i=1}^m
\alpha(\mathbf{q},\mathbf{k}_i) = 1$. The output is therefore a convex
combination of the values, interpolating between exact lookup (a one-hot
weight vector) and average pooling (uniform weights $1/m$).

To map arbitrary real-valued compatibility scores $a(\mathbf{q},
\mathbf{k}_i)$ to convex weights, we apply the softmax function
([Section 3.1](08_chapter_linear-classification.md#sec_softmax)):

$$\alpha(\mathbf{q}, \mathbf{k}_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}_i))}{\sum_j \exp(a(\mathbf{q}, \mathbf{k}_j))}.$$

<p align="right">(10.1.2)</p>

<a id="eq_softmax_attention" name="eq_softmax_attention"></a>

Because $\alpha_i = 1 / \big(1 + \sum_{j \neq i} e^{a_j - a_i}\big)$, the
weights depend only on score differences $a_j - a_i$ and are invariant to
adding a constant across all keys. Both the softmax and the linear
combination are differentiable with respect to $\mathbf{q}$, $\mathbf{k}_i$,
and $\mathbf{v}_i$.

As a concrete vector example, take $a(\mathbf{q}, \mathbf{k}) = -\|\mathbf{q}
- \mathbf{k}\|^2$ with query $\mathbf{q} = (1, 1)$, keys $\mathbf{k}_1 = (1,
1)$, $\mathbf{k}_2 = (2, 1)$, $\mathbf{k}_3 = (0, 0)$, and values
$\mathbf{v}_1 = (1, 3)$, $\mathbf{v}_2 = (0, 0)$, $\mathbf{v}_3 = (4, 1)$.
The scores are $0$, $-1$, and $-2$, yielding softmax weights
$(1, e^{-1}, e^{-2}) / (1 + e^{-1} + e^{-2}) \approx (0.67, 0.24, 0.09)$ and
output

$$\mathbf{o} = 0.67\,(1, 3) + 0.24\,(0, 0) + 0.09\,(4, 1) \approx (1.0, 2.1).$$

Notice two properties illustrated in [Figure: Soft lookup of the query $\mathbf{q} = (1, 1)$ in three key--value…](#fig_qkv). First, even though
$\mathbf{k}_1$ matches $\mathbf{q}$ exactly, it receives only two-thirds of
the weight; scaling the scores by a factor of $10$ (to $0, -10, -20$)
concentrates $99.995\%$ of the weight on $\mathbf{k}_1$. Thus the magnitude
of the scores governs how sharply the softmax commits. Second, although
$\mathbf{v}_2 = (0, 0)$ adds zero to the sum, its $0.24$ weight still pulls
the output toward the origin by diluting the other values.

![Soft lookup of the query $\mathbf{q} = (1, 1)$ in three key--value pairs, with keys $(1, 1)$, $(2, 1)$, $(0, 0)$ and values $(1, 3)$, $(0, 0)$, $(4, 1)$. The scores $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ become softmax weights $\alpha_i$ that sum to one (left), and the output $\mathbf{o} \approx (1.0, 2.1)$ is the weighted sum of the values, a point inside the triangle whose corners are the values (right).](img/mdl-attention-soft-lookup.svg)

<a id="fig_qkv" name="fig_qkv"></a>

The attention rule [Eq. 10.1.1](#eq_attention_pooling) applies unchanged to any
number of records $m$, allowing a single layer to process sequences of
arbitrary length without compressing them into a fixed-size state. The cost
shifts to memory: whereas a recurrent layer of width 768 keeps 768 numbers,
one 12-head attention layer of GPT-2 small ($d = 64$ per head) over 1,024
tokens stores $2 \times 1{,}024 \times 64 = 131{,}072$ key and value entries
per head, or roughly $1.6 \times 10^6$ numbers across all 12 heads.

### Attention Pooling with Fixed Kernels <a id="sec_attention-pooling" name="sec_attention-pooling"></a>

Long before deep learning, *Nadaraya--Watson kernel regression*
(Nadaraya, 1964; Watson, 1964) used [Eq. 10.1.1](#eq_attention_pooling) for
nonparametric regression, treating training inputs as keys, training labels
as values, and a fixed similarity kernel as the scoring rule.

#### Kernels and the Nadaraya--Watson Estimator <a id="kernels-and-the-nadaraya-watson-estimator" name="kernels-and-the-nadaraya-watson-estimator"></a>

Given a nonnegative similarity kernel $K(\mathbf{q}, \mathbf{k})$, such as
the Gaussian kernel with *bandwidth* $\sigma > 0$,

$$K(\mathbf{q}, \mathbf{k}) = \exp\left(-\frac{\|\mathbf{q} - \mathbf{k}\|^2}{2\sigma^2}\right),$$

normalizing across keys yields the *Nadaraya--Watson estimator*:

$$f(\mathbf{q}) = \sum_i \mathbf{v}_i \frac{K(\mathbf{q}, \mathbf{k}_i)}{\sum_j K(\mathbf{q}, \mathbf{k}_j)}.$$

<p align="right">(10.1.3)</p>

<a id="eq_nadaraya-watson" name="eq_nadaraya-watson"></a>

For any strictly positive kernel, [Eq. 10.1.3](#eq_nadaraya-watson) is softmax
attention [Eq. 10.1.2](#eq_softmax_attention) with score $a(\mathbf{q}, \mathbf{k})
= \log K(\mathbf{q}, \mathbf{k})$. For the Gaussian kernel, $a(\mathbf{q},
\mathbf{k}) = -\|\mathbf{q} - \mathbf{k}\|^2 / (2\sigma^2)$, which recovers
our opening example when $2\sigma^2 = 1$. Under regularity conditions on the
density and target function, as $m \to \infty$ and $\sigma \to 0$ at an
appropriate rate, $f(\mathbf{q})$ converges to the conditional expectation
$\mathbb{E}[y \mid \mathbf{q}]$ (Mack, 1982).

#### The Bandwidth <a id="the-bandwidth" name="the-bandwidth"></a>

To see how the bandwidth $\sigma$ controls the estimator, we draw $n = 40$
noisy training observations from $y = 2\sin(x) + x + \epsilon$ with $\epsilon
\sim \mathcal{N}(0, 1)$ on $[0, 5)$ and evaluate predictions on a dense grid.

<a id="queries-keys-values-nadaraya-watson-regression-in-action-1" name="queries-keys-values-nadaraya-watson-regression-in-action-1"></a>

```python
n = 40
x_train, _ = torch.sort(torch.rand(n) * 5)
y_train = 2 * torch.sin(x_train) + x_train + torch.randn(n)
x_val = torch.arange(0, 5, 0.1)
y_val = 2 * torch.sin(x_val) + x_val
```

The implementation computes all pairwise query--key distances, evaluates the
Gaussian kernel, normalizes each query row, and multiplies by `y_train`.

<a id="queries-keys-values-nadaraya-watson-regression-in-action-2" name="queries-keys-values-nadaraya-watson-regression-in-action-2"></a>

```python
def nadaraya_watson(x_train, y_train, x_val, sigma):
    dists = x_val[:, None] - x_train[None, :]  # (queries, keys)
    k = d2l.exp(-dists**2 / (2 * sigma**2))
    attention_w = k / k.sum(1, keepdims=True)  # Normalize over the keys
    return attention_w @ y_train, attention_w
```

As $\sigma \to 0$, all weight concentrates on the nearest training point
(1-nearest-neighbor interpolation); as $\sigma \to \infty$, all weights
approach $1/n$ (the global sample mean). We plot $\sigma \in \{0.1, 0.5,
2.0\}$ below.

<a id="queries-keys-values-nadaraya-watson-regression-1" name="queries-keys-values-nadaraya-watson-regression-1"></a>

```python
sigmas = (0.1, 0.5, 2.0)
estimates = [nadaraya_watson(x_train, y_train, x_val, s)[0] for s in sigmas]
d2l.plot([x_val] * 4 + [x_train], estimates + [y_val, y_train], 'x', 'y',
         legend=[rf'$\sigma$ = {s:g}' for s in sigmas] + ['truth'],
         fmts=('-', 'm--', 'g-.', 'k:', 'C7o'), ylim=(-2.5, 9),
         figsize=(5, 3), legend_loc='upper left')
```

A narrow bandwidth ($\sigma = 0.1$) overfits individual noisy labels, while a
wide bandwidth ($\sigma = 2.0$) oversmooths toward a horizontal line. The
intermediate value $\sigma = 0.5$ tracks the true curve closely except near
the boundaries, where all neighbors lie on one side. In practice $\sigma$ can
be chosen by leave-one-out cross-validation, which requires only zeroing the
diagonal of the weight matrix and renormalizing its rows (Exercise
[A learned metric](#ex_queries-keys-values-learned-metric)).

More broadly, $1/\sigma^2$ acts as an inverse temperature multiplying the
raw scores $-\tfrac{1}{2}(q - k)^2$ before the softmax. Scaling scores up
stretches pairwise gaps and drives the softmax toward a one-hot lookup;
scaling scores down compresses gaps and drives the softmax toward uniform
averaging. We will see this same temperature scaling in dot-product attention
([Section 10.2](#sec_attention-scoring-functions)).

### Attention Weights as a Diagnostic <a id="attention-weights-as-a-diagnostic" name="attention-weights-as-a-diagnostic"></a>

Because each row of the attention matrix $\mathbf{A}$ is a probability
distribution over keys, plotting $\mathbf{A}$ as a heatmap shows which keys
each query consults.

<a id="queries-keys-values-nadaraya-watson-regression-in-action-3" name="queries-keys-values-nadaraya-watson-regression-in-action-3"></a>

```python
w_narrow, w_wide = (nadaraya_watson(x_train, y_train, x_val, s)[1]
                    for s in (0.1, 2.0))
# show_heatmaps takes (rows of panels, columns of panels, queries, keys)
d2l.show_heatmaps(d2l.stack([w_narrow, w_wide])[None],
                  xlabel='training inputs (keys)',
                  ylabel='test inputs (queries)',
                  titles=[r'$\sigma$ = 0.1', r'$\sigma$ = 2'],
                  figsize=(7, 3), cbar='each')
```

At $\sigma = 0.1$, weight concentrates in a narrow diagonal band around the
nearest training inputs; at $\sigma = 2.0$, weight spreads broadly across the
dataset: no weight exceeds about twice the uniform value $1/40 = 0.025$; the
largest, about $0.05$, belong to queries at the edges, whose far keys still get
only about $0.002$.

Two caveats apply when inspecting attention heatmaps in deep networks:

1. **Weights show where a layer looks, not what it transmits:** A key can
   receive a large attention weight even if its value vector is zero (as with
   $\mathbf{v}_2 = (0, 0)$ in our vector example) or lies in the null space
   of downstream projections. Verifying a head's causal role requires
   interventional experiments ([Section 10.7](#sec_what-attention-computes)).
2. **Fixed kernels enforce a static similarity metric:** In
   [Eq. 10.1.3](#eq_nadaraya-watson), every query uses the same Euclidean distance
   in input space. In sequence modeling, however, relevance is context- and
   task-dependent—a verb may need its syntactic subject several tokens away.
   Learned attention layers therefore project inputs into trainable query,
   key, and value spaces before scoring.

### Summary <a id="summary" name="summary"></a>

Attention pooling computes a convex combination of value vectors $\sum_i \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$, whose softmax weights $\alpha(\mathbf{q}, \mathbf{k}_i)$ interpolate smoothly between exact dictionary lookup and uniform average pooling. Unlike a fixed-size recurrent state, attention accesses all stored key–value pairs directly using a rule independent of the number of pairs $m$, while working memory grows linearly with $m$. Nadaraya–Watson kernel regression corresponds to attention pooling with a fixed Euclidean similarity kernel whose bandwidth $\sigma$ acts as a softmax temperature governing the bias–variance trade-off. Although attention heatmaps visualize query–key alignments, moving beyond fixed input-space distance requires trainable projections and learned scoring functions.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_queries-keys-values-average-two-values" name="ex_queries-keys-values-average-two-values"></a>**An average of two values.** Let the keys $\mathbf{k}_1, \ldots,
   \mathbf{k}_m$ be orthonormal and let the score be $a(\mathbf{q},
   \mathbf{k}) = \mathbf{q}^\top \mathbf{k}$ with the weights
   of [Eq. 10.1.2](#eq_softmax_attention).
    1. For the query $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ with
       $c > 0$, compute all $m$ weights and show that the output tends to
       $\tfrac{1}{2}(\mathbf{v}_a + \mathbf{v}_b)$ as $c \to \infty$.
    1. How large must $c$ be for the two selected keys to receive at least
       99% of the total weight when $m = 10$?
    1. Now let the keys be orthogonal with $\|\mathbf{k}_b\| =
       2\,\|\mathbf{k}_a\|$. Find a query that again averages
       $\mathbf{v}_a$ and $\mathbf{v}_b$, and state what
       $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ returns instead as
       $c \to \infty$.

    *Adapted from Stanford CS224N,
    [Assignment 4](https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf),
    Problems 1(b) and 1(c).*

1. [code] **Effective number of keys.** For the weights $\alpha_i(q)$ of
   one query, define the effective number of keys
   $n_{\textrm{eff}}(q) = 1 / \sum_i \alpha_i(q)^2$.
    1. Let the values be $y_i = g(x_i) + \epsilon_i$ with independent noise
       of variance $s^2$, and hold the keys fixed. Show that the variance of
       the estimate [Eq. 10.1.3](#eq_nadaraya-watson) at $q$ is
       $s^2 / n_{\textrm{eff}}(q)$.
    1. Compute $n_{\textrm{eff}}$ at every query in `x_val` from the weights
       that `nadaraya_watson` returns, for each bandwidth in `sigmas`, and
       plot the three curves. Then redraw the noise in `y_train` 200 times
       with `x_train` fixed, and compare the standard deviation of the
       estimate at each query with $1 / \sqrt{n_{\textrm{eff}}(q)}$.

1. [code] **The gradient of attention.** ● Suppose that $a(\mathbf{q},
   \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$ and that $\mathbf{k}_i =
   \mathbf{v}_i$ for $i = 1, \ldots, m$. Denote by $p(\mathbf{k}_i;
   \mathbf{q})$ the distribution over keys defined by the softmax
   normalization [Eq. 10.1.2](#eq_softmax_attention).
    1. Prove that
       $$\nabla_{\mathbf{q}} \mathop{\textrm{Attention}}(\mathbf{q}, \mathcal{D}) = \textrm{Cov}_{p(\mathbf{k}_i; \mathbf{q})}[\mathbf{k}_i].$$
    1. Conclude that this Jacobian is positive semidefinite, and determine
       for which databases it is the zero matrix.
    1. Let $\mathbf{q} = c\,\mathbf{u}$ for a fixed direction $\mathbf{u}$
       for which exactly one key attains the largest score
       $\mathbf{u}^\top \mathbf{k}_i$. Find the limit of the Jacobian as
       $c \to \infty$, and state what it implies for training the query by
       gradient descent.
    1. Verify the identity and the limit with automatic differentiation on
       a random database with $m = 8$ and $d = 4$.

1. [code] **Soft lookup as retrieval.** ● Build a database of $m$ keys
   drawn uniformly from the unit sphere in $\mathbb{R}^{16}$, with value
   $\mathbf{v}_i$ the one-hot indicator of index $i$, and weight them with
   the Gaussian kernel of bandwidth $\sigma$ normalized as
   in [Eq. 10.1.3](#eq_nadaraya-watson), so that the output is the vector of
   weights. Query with a noisy copy $\mathbf{q} = \mathbf{k}_i +
   \boldsymbol{\epsilon}$ of a stored key, with $\boldsymbol{\epsilon} \sim
   \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$.
    1. Show that the largest weight goes to the key nearest the query for
       every $\sigma > 0$, so the bandwidth does not affect which index
       wins. It does affect how much of the weight the winner takes.
    1. Without noise, the weight on the correct key is
       $$\alpha_i = \frac{1}{1 + \sum_{j \neq i} \exp\big(-\|\mathbf{k}_i - \mathbf{k}_j\|^2 / 2\sigma^2\big)}.$$
       Approximate $\mathbf{k}_i^\top \mathbf{k}_j \approx 0$ for random
       unit vectors, so that $\|\mathbf{k}_i - \mathbf{k}_j\|^2 \approx 2$,
       and derive the bandwidth at which $\alpha_i$ falls to $0.9$ for
       $m = 20$ and for $m = 200$. How must $\sigma$ shrink as $m$ grows?
    1. A lookup whose output the next layer can use needs most of the
       weight on one key, not merely the largest share. Call the query
       retrieved when $\alpha_i \geq 0.5$. Sweep $\tau$ from $0$ to $1$ at
       $m = 20$ and $m = 200$, with the bandwidth from (b) for each $m$,
       and plot the retrieval accuracy against $\tau$. Compute the weights as the softmax
       [Eq. 10.1.2](#eq_softmax_attention) of the scores
       $-\|\mathbf{q} - \mathbf{k}_j\|^2 / 2\sigma^2$. Explain why a larger
       $m$ lowers the accuracy at fixed $\tau$ although the distance from
       the query to the correct key is unchanged.

1. <a id="ex_queries-keys-values-learned-metric" name="ex_queries-keys-values-learned-metric"></a>[extended] **A learned metric.** ● Kernel regression with a learned
   distance (Weinberger & Tesauro, 2007) replaces the fixed similarity
   of [Eq. 10.1.3](#eq_nadaraya-watson) by a learned one. Draw $n = 200$ inputs
   $\mathbf{x}_i$ uniformly from $[0, 5]^5$ and labels $y_i =
   2\sin(x_{i1}) + x_{i1} + \epsilon_i$ with standard Gaussian noise, so
   that only the first coordinate matters. Score a query against a key by
   $$a(\mathbf{q}, \mathbf{k}) = -\tfrac{1}{2} \|\mathbf{W}(\mathbf{q} - \mathbf{k})\|^2, \qquad \mathbf{W} = \textrm{diag}(w_1, \ldots, w_5),$$
   normalize as in [Eq. 10.1.2](#eq_softmax_attention), and fit $\mathbf{W}$ to
   the leave-one-out error, in which the estimate at $\mathbf{x}_i$
   excludes the pair $(\mathbf{x}_i, y_i)$. Measure the test error on
   $1000$ fresh inputs against the noise-free function.
    1. Fit the isotropic kernel $w_1 = \cdots = w_5 = 1/\sigma$ by a grid
       search over $\sigma$.
    1. Starting from the isotropic solution, fit the five scales by gradient
       descent. Compare the learned scales with the relevance of each
       coordinate, and the test error with that of the isotropic kernel and
       of an oracle that uses only the first coordinate at its best
       bandwidth.
    1. Compare the leave-one-out errors of the learned and the oracle
       metrics with their test errors, and repeat the comparison at
       $n = 1000$. What does the result say about learning a similarity from
       a finite sample?
    1. A full matrix $\mathbf{W} \in \mathbb{R}^{5 \times 5}$ maps queries
       and keys by the same linear map, whereas learned attention maps them
       by separate matrices $\mathbf{W}_q$ and $\mathbf{W}_k$. State two
       properties of the score $a$ that the shared map guarantees and
       separate maps lose.

[Discussions](https://d2l.discourse.group/t/36768)

## Attention Scoring and Masking <a id="sec_attention-scoring-functions" name="sec_attention-scoring-functions"></a>

In [Attention Pooling with Fixed Kernels](#sec_attention-pooling), attention weights were determined by a
fixed Gaussian kernel over Euclidean distance in input space. In a sequence
model, however, similarity must be learned—a verb seeking its subject needs
the word playing that syntactic role, not the closest raw embedding. Turning
soft lookup into a trainable network layer raises two questions: which
scoring function $a(\mathbf{q}, \mathbf{k})$ should the layer compute, and
which query--key pairs should be excluded from the lookup?

Because a head reading $n = 1{,}024$ tokens evaluates $n^2 = 1{,}048{,}576$
query--key pairs per sequence, the score must be inexpensive and map cleanly
onto matrix multiplication hardware. Furthermore, invalid pairs—such as
padding tokens in a variable-length minibatch or future tokens in an
autoregressive language model—must be zeroed out before normalization.

This section derives *scaled dot-product attention*
($\mathbf{q}^\top\mathbf{k}/\sqrt{d}$), explains how the $1/\sqrt{d}$ factor
prevents softmax saturation at initialization, implements boolean masking and
mask composition, and demonstrates how learned attention recovers sequence
alignments from output supervision alone.

<a id="attention-scoring-attention-scoring-and-masking" name="attention-scoring-attention-scoring-and-masking"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Dot-Product Attention <a id="dot-product-attention" name="dot-product-attention"></a>

Expanding the negative squared distance of the unit-bandwidth Gaussian kernel
from [Attention Pooling with Fixed Kernels](#sec_attention-pooling) reveals an inner product plus two squared
norms:

$$
a(\mathbf{q}, \mathbf{k}_i) = -\frac{1}{2} \|\mathbf{q} - \mathbf{k}_i\|^2 = \mathbf{q}^\top \mathbf{k}_i -\frac{1}{2} \|\mathbf{k}_i\|^2 -\frac{1}{2} \|\mathbf{q}\|^2.
$$

<p align="right">(10.2.1)</p>

<a id="eq_gaussian-expansion" name="eq_gaussian-expansion"></a>

Because $-\tfrac{1}{2}\|\mathbf{q}\|^2$ is constant across all keys $i$, the
softmax normalization cancels it out. If all keys have equal norm,
$-\tfrac{1}{2}\|\mathbf{k}_i\|^2$ cancels as well. Dropping both norm terms
even when key norms vary yields the *dot-product score* $\mathbf{q}^\top
\mathbf{k}_i$. Unlike the Gaussian kernel, which penalizes large
$\|\mathbf{k}_i\|$, the dot product allows a key's norm to act as a multiplicative
prior: a longer key attracts larger weight from every query aligned with it
(Exercise [An average of two values](#ex_queries-keys-values-average-two-values)c).

Early neural machine translation models instead used a one-hidden-layer MLP
known as *additive attention* (Bahdanau et al., 2014):

$$a(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k}) \in \mathbb{R},$$

<p align="right">(10.2.2)</p>

<a id="eq_additive-attn" name="eq_additive-attn"></a>

with learned matrices $\mathbf{W}_q \in \mathbb{R}^{r \times d_q}$,
$\mathbf{W}_k \in \mathbb{R}^{r \times d_k}$, and weight vector
$\mathbf{w}_v \in \mathbb{R}^{r}$. Although additive and dot-product scoring
have similar asymptotic operation counts ($O(nmr)$ versus $O(nmd)$ for $n$
queries and $m$ keys), additive attention must materialize an $n \times m
\times r$ tensor of hidden activations and apply $\tanh$ elementwise.
Dot-product attention computes all $n \times m$ scores in a single matrix
multiplication $\mathbf{Q}\mathbf{K}^\top$. A bilinear score is less general
than an MLP, but the loss is of no practical consequence when queries and keys
are themselves produced by learned projections
$(\mathbf{W}_q \mathbf{q})^\top (\mathbf{W}_k \mathbf{k})$ (see also Exercise
[Additive scores near zero](#ex_attention-scoring-additive-near-zero)).

One crucial scaling factor remains. Suppose the coordinates of $\mathbf{q},
\mathbf{k} \in \mathbb{R}^d$ are independent random variables with mean $0$
and variance $1$. Then each term $q_j k_j$ has mean $0$ and variance $1$, so
the sum $\mathbf{q}^\top \mathbf{k}$ has mean $0$ and variance $d$ (standard
deviation $8$ at $d = 64$). To prevent large dot products from pushing the
softmax into regions of vanishing gradients at large $d$,
Vaswani et al. (2017) divide by $\sqrt{d}$ to restore unit
variance, giving the *scaled dot-product* score:

$$a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i / \sqrt{d}.$$

<p align="right">(10.2.3)</p>

<a id="eq_dot_product_attention" name="eq_dot_product_attention"></a>

Here $1/\sqrt{d}$ plays the role of the inverse temperature $1/\sigma^2$ in
[Attention Pooling with Fixed Kernels](#sec_attention-pooling), calibrated automatically to the vector width
$d$. Softmax normalization then yields the attention weights

$$\alpha(\mathbf{q}, \mathbf{k}_i) = \mathrm{softmax}(a(\mathbf{q}, \mathbf{k}_i)) = \frac{\exp(\mathbf{q}^\top \mathbf{k}_i / \sqrt{d})}{\sum_{j=1}^m \exp(\mathbf{q}^\top \mathbf{k}_j / \sqrt{d})},$$

<p align="right">(10.2.4)</p>

<a id="eq_attn-scoring-alpha" name="eq_attn-scoring-alpha"></a>

and the output $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\, \mathbf{v}_i$.

#### A Worked Example <a id="subsec_attention-worked-example" name="subsec_attention-worked-example"></a>

Let $d = 4$ (so $1/\sqrt{d} = 1/2$) with two queries and three key--value
pairs:

$$
\begin{aligned}
\mathbf{q}_1 &= (2, 2, 0, 0), & \mathbf{k}_1 &= (1, 1, 0, 0), & \mathbf{v}_1 &= (1, 0),\\
\mathbf{q}_2 &= (0, 0, 2, 0), & \mathbf{k}_2 &= (0, 0, 1, 1), & \mathbf{v}_2 &= (0, 1),\\
& & \mathbf{k}_3 &= (0, 0, 1, -1), & \mathbf{v}_3 &= (1, 1).
\end{aligned}
$$

1. *Scores:* $\mathbf{q}_1$ has raw dot products $(4, 0, 0)$ with the three
   keys; $\mathbf{q}_2$ has $(0, 2, 2)$.
2. *Scaling:* Dividing by $\sqrt{4} = 2$ gives $(2, 0, 0)$ and $(0, 1, 1)$.
3. *Softmax:* $\mathbf{q}_1$ assigns weights
   $\big(e^2/(e^2 + 2),\, 1/(e^2 + 2),\, 1/(e^2 + 2)\big) \approx
   (0.787, 0.107, 0.107)$; $\mathbf{q}_2$ assigns
   $\big(1/(1 + 2e),\, e/(1 + 2e),\, e/(1 + 2e)\big) \approx
   (0.155, 0.422, 0.422)$.
4. *Weighted sum:* $\mathbf{o}_1 = 0.787\,\mathbf{v}_1 + 0.107\,\mathbf{v}_2
   + 0.107\,\mathbf{v}_3 \approx (0.893, 0.213)$ and $\mathbf{o}_2 \approx
   (0.578, 0.845)$.

Even an orthogonal key receives nonzero softmax weight ($0.107$), and keys
that tie on the active coordinates of a query ($\mathbf{k}_2$ and
$\mathbf{k}_3$ under $\mathbf{q}_2$) split the remaining weight equally.
Omitting the $1/2$ scaling factor would sharpen $\mathbf{q}_1$'s weight on
$\mathbf{k}_1$ from $0.787$ to $e^4/(e^4 + 2) \approx 0.96$.

#### Score Variance and the $1/\sqrt{d}$ Factor <a id="score-variance-and-the-1-d-factor" name="score-variance-and-the-1-d-factor"></a>

When one score exceeds all others by a wide margin, the weight vector
$\boldsymbol{\alpha}$ approaches a one-hot vector and the softmax *saturates*.
The Jacobian of $\boldsymbol{\alpha} = \mathrm{softmax}(\mathbf{a})$,

$$
\frac{\partial \boldsymbol{\alpha}}{\partial \mathbf{a}} = \mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha} \boldsymbol{\alpha}^\top,
$$

<p align="right">(10.2.5)</p>

<a id="eq_softmax-jacobian" name="eq_softmax-jacobian"></a>

converges to the zero matrix as $\boldsymbol{\alpha}$ becomes one-hot
(Exercise [The softmax Jacobian](#ex_attention-scoring-softmax-jacobian)). In a saturated
row, backpropagated gradients with respect to the scores vanish, making it
difficult for unselected keys to gain weight during training.

We can measure this effect on random standard normal queries ($2{,}048$
queries, each attending over $64$ random keys) across dimensions $d \in
\{4, \ldots, 512\}$, comparing unscaled scores against scores scaled by
$1/\sqrt{d}$. Uniform weights over $64$ keys have entropy $\log 64 \approx
4.16$ nats, whereas a one-hot distribution has entropy $0$.

<a id="attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-1" name="attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-1"></a>

```python
def softmax_weights(d, scale, num_keys=64, num_queries=2048):
    """Log-weights of random queries over random keys, scores scaled."""
    q = torch.randn(num_queries, d)
    keys = torch.randn(num_queries, num_keys, d)
    scores = (keys @ q[..., None]).squeeze(-1) * scale
    return F.log_softmax(scores, dim=-1)

def entropy(log_alpha):
    return -(log_alpha.exp() * log_alpha).sum(-1).mean().item()

def largest_weight(log_alpha):
    return log_alpha.exp().max(-1).values.mean().item()

def jacobian_norm(log_alpha):
    """Mean Frobenius norm of the Jacobian diag(alpha) - alpha alpha^T."""
    alpha = log_alpha.exp()
    J = torch.diag_embed(alpha) - alpha[..., :, None] * alpha[..., None, :]
    return torch.linalg.matrix_norm(J).mean().item()
```

Sweeping head width $d$ from $4$ to $512$ on a logarithmic axis shows that unscaled dot-product attention suffers rapid entropy collapse as $d$ grows, whereas scaling by $1/\sqrt{d}$ holds the attention entropy flat across all widths:

<a id="attention-scoring-score-variance-and-the-1-sqrt-d-factor-1" name="attention-scoring-score-variance-and-the-1-sqrt-d-factor-1"></a>

```python
ds = [2**k for k in range(2, 10)]
entropies = [[entropy(softmax_weights(d, 1.0)) for d in ds],
             [entropy(softmax_weights(d, 1 / math.sqrt(d))) for d in ds]]
d2l.plot(ds, entropies, 'width d', 'entropy (nats)',
         legend=['unscaled', 'scaled by 1/sqrt(d)'], xscale='log')
```

The table below reports the entropy, mean maximum weight, and mean Frobenius
norm of the softmax Jacobian at five widths.

<a id="attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-2" name="attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-2"></a>

```python
print('      entropy (nats)    largest weight     Jacobian norm')
print('  d' + '   unscaled scaled' * 3)
for d in (4, 16, 64, 128, 512):
    stats = [(entropy(la), largest_weight(la), jacobian_norm(la))
             for la in (softmax_weights(d, 1.0),
                        softmax_weights(d, 1 / math.sqrt(d)))]
    print(f'{d:3d}' + ''.join(f'   {u:8.3f} {s:6.3f}'
                              for u, s in zip(*stats)))
```

With $1/\sqrt{d}$ scaling, the entropy stays near $\log 64 - \tfrac{1}{2}
\approx 3.66$ nats across all widths (Exercise
[Entropy of random scores](#ex_attention-scoring-entropy-of-random-scores)), with maximum weight
$\approx 0.11$ and Jacobian norm $\approx 0.18$. Without scaling, score
standard deviation grows as $\sqrt{d}$: by $d = 512$, entropy collapses to
$\approx 0.2$ nats, the top key takes over $90\%$ of the weight at random
initialization, and the Jacobian norm falls by half. Scaling by $1/\sqrt{d}$
decouples initial softmax sharpness from head width while leaving learned
projections free to sharpen weights during training (once queries and keys
align, dot products grow as $O(d)$, motivating the $1/d$ scaling in maximal
update parametrization, [Section 9.9](15_chapter_optimization.md#sec_scaling)). Many recent models do not
leave the temperature to the projections at all: they normalize queries and
keys to unit length and learn the score scale as a separate parameter, a
design called *QK-norm* that we meet in [Section 11.1](17_chapter_transformers.md#sec_transformer-block).

The scaling fixes the sharpness against the width $d$ but not against the
number of keys $m$. With unit-variance scores the entropy is about $\log m -
\tfrac{1}{2}$, so the weights spread over roughly $0.6\,m$ keys: a fixed
fraction of the context, however long it is. A lookup is diluted in the same
way. If the matching key leads each of the other $m - 1$ keys by a score gap
$g$, it receives weight $1/(1 + (m-1)e^{-g})$. A gap of $g = 9$ gives about
$0.9$ among $1{,}000$ keys and less than $0.1$ among $100{,}000$. To stay
sharp, the gap must grow like $\log m$. A model trained at one context length
therefore attends more diffusely at a longer one, which is why some models
raise the score scale with the length of the context
([Further Reading](#sec_attention-further-reading)).

### Masking <a id="masking" name="masking"></a>

Two standard conditions exclude specific query--key pairs from attention:

1. **Padding:** When sequences of unequal lengths are padded with `<blank>`
   tokens to form a minibatch, no query should attend to padding positions.
2. **Causality:** In autoregressive language modeling, the query at position
   $t$ may attend only to keys at positions $j \le t$.

Both constraints are represented by a boolean *mask* tensor that is `True`
where query $i$ is permitted to attend to key $j$.

#### The Masked Softmax Operation <a id="the-masked-softmax-operation" name="the-masked-softmax-operation"></a>

To preserve dense tensor shapes, *masked softmax* replaces excluded scores
(`~mask`) with a large negative number before calling `softmax`. The choice of
fill value requires care across floating-point formats:

* A hardcoded constant such as $-10^6$ overflows float16 (whose maximum finite
  magnitude is $65{,}504$).
* Literal $-\infty$ produces `NaN` whenever an entire query row is masked out,
  because the numerically stable softmax subtracts the row maximum $-\infty$
  to form $-\infty - (-\infty) = \mathrm{NaN}$.
* Using the most negative *finite* value of the tensor's data type
  (`finfo(dtype).min`) underflows excluded exponentials to exact zero in
  float16, bfloat16, and float32 without producing `NaN`. For any query row
  where all keys are masked out (`~mask.any(-1)`), `masked_softmax` explicitly
  zeroes the resulting weights.

<a id="attention-scoring-the-masked-softmax-operation-1" name="attention-scoring-the-masked-softmax-operation-1"></a>

```python
def masked_softmax(X, mask=None):  #@save
    """Softmax over the last axis with zero weight where mask is False."""
    if mask is None:
        return F.softmax(X, dim=-1)
    # Most negative finite value: zero weight at any precision, no NaN
    X = X.masked_fill(~mask, torch.finfo(X.dtype).min)
    weights = F.softmax(X, dim=-1)
    # A query without any valid key gets zero weights, not a uniform row
    return torch.where(mask.any(-1, keepdim=True), weights, 0.0)
```

Because `mask` only needs to broadcast against `X`, a padding mask shared
across all queries in a sequence can be stored with shape `(batch, 1, keys)`.

<a id="attention-scoring-the-masked-softmax-operation-4" name="attention-scoring-the-masked-softmax-operation-4"></a>

```python
def padding_mask(valid_lens, num_keys):  #@save
    """Boolean mask that is True for the first valid_lens keys."""
    # valid_lens of shape (batch,) gives (batch, 1, keys); per-query
    # lengths of shape (batch, queries) give (batch, queries, keys)
    if valid_lens.dim() == 1:
        valid_lens = valid_lens[:, None]
    keys = torch.arange(num_keys, device=valid_lens.device)
    return keys < valid_lens[..., None]
```

On a batch of two zero-score sequences of length $4$ with valid lengths $2$
and $3$, `masked_softmax` distributes weight uniformly over the valid prefix
of each row:

<a id="attention-scoring-the-masked-softmax-operation-2" name="attention-scoring-the-masked-softmax-operation-2"></a>

```python
masked_softmax(torch.zeros(2, 2, 4), padding_mask(torch.tensor([2, 3]), 4))
```

#### Causal Masking <a id="causal-masking" name="causal-masking"></a>

A causal mask allows query $i$ to attend to key $j$ only if $j \le i$,
forming a lower-triangular matrix that excludes $n(n-1)/2$ of the $n^2$ pairs
($523{,}776$ pairs at $n = 1{,}024$). When `num_queries < num_keys` (as during
cached generation), `causal_mask` aligns the queries with the final positions
of the sequence.

<a id="attention-scoring-causal-masking" name="attention-scoring-causal-masking"></a>

```python
def causal_mask(num_queries, num_keys=None, device=None):  #@save
    """Boolean (queries, keys) mask, True where a query may see a key."""
    # Queries are the last positions, as when new tokens attend to a
    # cache: query i sees key j if j <= i + num_keys - num_queries
    num_keys = num_queries if num_keys is None else num_keys
    i = torch.arange(num_queries, device=device)[:, None]
    j = torch.arange(num_keys, device=device)[None, :]
    return j <= i + (num_keys - num_queries)
```

#### Composing Masks <a id="subsec_composing-masks" name="subsec_composing-masks"></a>

When multiple constraints apply simultaneously, a pair is valid only if every
constraint permits it, so boolean masks compose via logical AND (`&`) under
broadcasting ([Figure: Masks compose by logical AND](#fig_mask-algebra)).

![Masks compose by logical AND. For a sequence of length 6 with valid length 3, the padding mask stores one row of keys, which broadcasting repeats for every query (faint); the causal mask is a lower triangle; their AND allows a pair only if both do. Rows are queries, columns are keys, and filled entries are allowed.](img/mdl-attention-mask-algebra.svg)

<a id="fig_mask-algebra" name="fig_mask-algebra"></a>

Combining a padding mask (valid lengths $6$ and $3$) with a causal mask on
equal scores produces a full causal triangle for the first sequence and
truncates all rows of the second sequence at key $3$:

<a id="attention-scoring-composing-masks" name="attention-scoring-composing-masks"></a>

```python
n = 6
padding = padding_mask(torch.tensor([6, 3]), n)  # (batch, 1, key)
causal = causal_mask(n)                          # (query, key)
mask = padding & causal                          # (batch, query, key)
weights = masked_softmax(torch.zeros(2, n, n), mask)  # Equal scores
d2l.show_heatmaps(weights[None], xlabel='keys', ylabel='queries',
                  titles=['valid length 6', 'valid length 3'],
                  figsize=(5, 2.5))
```

In the shorter sequence, queries $4$ to $6$ are padding themselves, yet each
still has valid keys, because a causal triangle always reaches back to key
$1$. This is a property of the shape, not of AND. Had we combined the padding
mask with a *sliding window*, which lets each query see only its few most
recent keys, a query whose window lies entirely inside the padding would keep
no valid key at all. Masks that are harmless alone can leave a row empty
together, and this is the case that `masked_softmax` zeroes.

The same boolean algebra handles *packed sequences*, where multiple short
documents are concatenated into a single row to avoid padding overhead.
ANDing a same-document indicator `doc[:, None] == doc[None, :]` with
`causal_mask` produces a block-diagonal causal mask:

<a id="attention-scoring-composing-masks-1" name="attention-scoring-composing-masks-1"></a>

```python
doc = torch.tensor([0, 0, 0, 1, 1, 2])  # Document of each position
same_doc = doc[:, None] == doc[None, :]
packed = same_doc & causal_mask(6)
d2l.show_heatmaps(packed.float()[None, None], xlabel='keys',
                  ylabel='queries', cbar=False)
```

### Attention for a Minibatch <a id="attention-for-a-minibatch" name="attention-for-a-minibatch"></a>

Stacking $n$ queries into $\mathbf{Q} \in \mathbb{R}^{n \times d}$, $m$ keys
into $\mathbf{K} \in \mathbb{R}^{m \times d}$, and $m$ values into
$\mathbf{V} \in \mathbb{R}^{m \times d_v}$ expresses scaled dot-product
attention as two matrix multiplications and a row-wise softmax
([Figure: Shapes in scaled dot-product attention](#fig_attention-shapes)):

$$\mathrm{softmax}\left(\frac{\mathbf{Q} \mathbf{K}^\top}{\sqrt{d}}\right) \mathbf{V} \in \mathbb{R}^{n \times d_v}.$$

<p align="right">(10.2.6)</p>

<a id="eq_softmax_QK_V" name="eq_softmax_QK_V"></a>

![Shapes in scaled dot-product attention. $\mathbf{Q}\mathbf{K}^\top/\sqrt{d}$ holds the scores of all $n \times m$ query--key pairs; masking and a softmax over each row turn them into the weights $\mathbf{A}$ (here with a causal mask, which leaves the upper triangle empty); multiplying by $\mathbf{V}$ gives one weighted sum of values per query.](img/mdl-attention-shapes.svg)

<a id="fig_attention-shapes" name="fig_attention-shapes"></a>

For batched inputs with leading batch (and head) axes, the batched matrix
product `@` operates over the last two dimensions and broadcasts leading axes
automatically. For one head of GPT-2 small ($n = m = 1{,}024$, $d = d_v =
64$), the score matrix holds $1{,}048{,}576$ floats (4 MiB in fp32) and the
two products require $4n^2 d \approx 0.27$ GFLOPs—both quadratic in $n$.

#### The DotProductAttention Class <a id="subsec_dot-product-attention-class" name="subsec_dot-product-attention-class"></a>

`DotProductAttention` implements [Eq. 10.2.6](#eq_softmax_QK_V) with optional
masking and attention-weight dropout (default $0.0$), storing the most recent
attention weights in `attention_weights` for inspection.

<a id="attention-scoring-the-dotproductattention-class-1" name="attention-scoring-the-dotproductattention-class-1"></a>

```python
class DotProductAttention(nn.Module):  #@save
    """Scaled dot-product attention over the last two axes."""
    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.attention_weights = None

    # Leading axes (batch, and heads if present) are carried along.
    # Shape of queries: (..., no. of queries, d)
    # Shape of keys: (..., no. of key-value pairs, d)
    # Shape of values: (..., no. of key-value pairs, value dimension)
    # mask: boolean, broadcastable to (..., no. of queries, no. of keys),
    # True where a query may attend to a key
    def forward(self, queries, keys, values, mask=None):
        d = queries.shape[-1]
        scores = queries @ keys.transpose(-2, -1) / math.sqrt(d)
        self.attention_weights = masked_softmax(scores, mask)
        return self.dropout(self.attention_weights) @ values
```

Evaluating `DotProductAttention` on the vectors from
[A Worked Example](#subsec_attention-worked-example) reproduces our hand calculation:

<a id="attention-scoring-the-dotproductattention-class-2" name="attention-scoring-the-dotproductattention-class-2"></a>

```python
queries = d2l.tensor([[[2.0, 2, 0, 0], [0, 0, 2, 0]]])           # (1, 2, 4)
keys = d2l.tensor([[[1.0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, -1]]])  # (1, 3, 4)
values = d2l.tensor([[[1.0, 0], [0, 1], [1, 1]]])                   # (1, 3, 2)
attention = DotProductAttention()
output = attention(queries, keys, values)
print('weights:', np.asarray(attention.attention_weights[0]).round(3))
print('output: ', np.asarray(output[0]).round(3))
```

#### Matching the Letters of Two Words <a id="subsec_cross-attention-alignment" name="subsec_cross-attention-alignment"></a>

To see what unprojected content matching can and cannot distinguish, assign
each distinct letter in `"attention"` and `"translation"` a random standard
normal embedding $\mathbf{e} \in \mathbb{R}^{32}$ and let the letters of
`"attention"` query the letters of `"translation"`. Identical letters have
expected scaled score $\mathbb{E}[\|\mathbf{e}\|^2]/\sqrt{32} = \sqrt{32}
\approx 5.7$, whereas distinct letters have expected score $0$ and unit
variance.

<a id="multihead-attention-an-alignment-you-can-read" name="multihead-attention-an-alignment-you-can-read"></a>

```python
words = 'attention', 'translation'
letters = sorted(set(''.join(words)))
emb = torch.randn(len(letters), 32)
queries, keys = (emb[[letters.index(c) for c in w]][None] for w in words)
attention = DotProductAttention()
attention(queries, keys, keys)
d2l.show_heatmaps(attention.attention_weights[None], xlabel='keys',
                  ylabel='queries', figsize=(4, 3.5), cmap='Blues',
                  xticklabels=words[1], yticklabels=words[0])
```

Three behaviors stand out:

1. Unique matches (`i`, `o`) concentrate nearly all weight on their partner.
2. Repeated matches (`a`, `t`, `n`) split their weight equally across every
   occurrence of the letter in `"translation"`, because content-only keys
   carry no positional identity.
3. Unmatched queries (`e`) spread their probability mass across random keys,
   because softmax weights must sum to one even when no relevant key exists
   (in trained language models, the initial token often absorbs such unused
   mass as an *attention sink*, (Xiao et al., 2024)).

### Attention as Learned Alignment <a id="subsec_learned-alignment" name="subsec_learned-alignment"></a>

Learned attention originated in neural machine translation
(Bahdanau et al., 2014) to relieve the fixed-vector bottleneck of
sequence-to-sequence RNNs ([Section 12.2](18_chapter_recurrent-modern.md#sec_seq2seq)). At each decoding step, the
decoder queried all encoder states, and the learned attention weights
spontaneously recovered word alignments between source and target languages—a
monotonic diagonal with off-diagonal crossings where word order differed
(e.g., English *"black cat"* versus French *"chat noir"*).

We can observe alignment emergence in a minimal model `ToyAligner`. Source
sequences consist of $8$ tokens drawn from a vocabulary of size $16$, and the
target sequence applies a fixed permutation $\pi$ that swaps positions $3$
and $4$. Each output position $j$ has a learned query vector; each source
key is a linear projection of the concatenated one-hot token and one-hot
source position; and values are the one-hot source tokens.

<a id="attention-scoring-attention-as-learned-alignment-1" name="attention-scoring-attention-as-learned-alignment-1"></a>

```python
class ToyAligner(nn.Module):
    """One learned query per output position; keys from token and position."""
    def __init__(self, seq_len=8, vocab_size=16, d=16):
        super().__init__()
        self.vocab_size, n_in = vocab_size, vocab_size + seq_len
        self.queries = nn.Parameter(torch.randn(seq_len, d))
        self.W_k = nn.Parameter(torch.randn(n_in, d) / math.sqrt(n_in))
        self.attention = DotProductAttention()

    def forward(self, X):
        # X: (batch, seq_len) token ids; the values are their one-hot vectors
        tokens = F.one_hot(X, self.vocab_size).float()
        eye = torch.eye(X.shape[1], device=X.device)
        positions = eye.expand(len(X), -1, -1)
        keys = torch.cat((tokens, positions), -1) @ self.W_k
        # The queries broadcast over the batch: (batch, seq_len, vocab_size)
        return self.attention(self.queries, keys, tokens)
```

We train `ToyAligner` with Adam for 100 steps by minimizing the negative
log-likelihood of the permuted target tokens.

<a id="attention-scoring-attention-as-learned-alignment-2" name="attention-scoring-attention-as-learned-alignment-2"></a>

```python
perm = torch.tensor([0, 1, 2, 4, 3, 5, 6, 7])  # Output j copies source perm[j]

def align_data(n, seq_len=8, vocab_size=16):
    X = torch.randint(0, vocab_size, (n, seq_len))
    return X, X[:, perm]

def train_aligner(num_steps=100):
    model = ToyAligner()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(num_steps):
        X, Y = align_data(128)
        loss = -model(X).gather(-1, Y[..., None]).log().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model
```

Comparing an untrained model against three independent training runs on
$1{,}000$ test sequences shows that gradient descent reliably converges to
$100\%$ accuracy, placing more than $99\%$ of the weight on $\pi(j)$, on
average over output positions:

<a id="attention-scoring-attention-as-learned-alignment-3" name="attention-scoring-attention-as-learned-alignment-3"></a>

```python
X, Y = align_data(1000)

def evaluate_aligner(model, X, Y, name):
    with torch.inference_mode():
        accuracy = (model(X).argmax(-1) == Y).float().mean()
    weights = model.attention.attention_weights  # (1000, 8, 8)
    largest = (weights.argmax(-1) == perm).float().mean()
    on_perm = weights[:, torch.arange(8), perm].mean()
    print(f'{name:>9}: accuracy {accuracy:.3f}, largest weight on pi(j) '
          f'{largest:.3f}, mean weight on pi(j) {on_perm:.3f}')

untrained = ToyAligner()
evaluate_aligner(untrained, X, Y, 'untrained')
for run in range(1, 4):
    model = train_aligner()
    evaluate_aligner(model, X, Y, f'run {run}')
```

Visualizing the attention weight matrix on the first test sequence before and after training confirms that `ToyAligner` turns an unstructured initial distribution into the exact permutation matrix of $\pi$ (with the off-diagonal swap at positions $3$ and $4$):

<a id="attention-scoring-attention-as-learned-alignment-4" name="attention-scoring-attention-as-learned-alignment-4"></a>

```python
letters = 'abcdefghijklmnop'  # One letter per token id
maps = d2l.stack([untrained.attention.attention_weights[0],
                  model.attention.attention_weights[0]])
d2l.show_heatmaps(maps[None], xlabel='source', ylabel='target',
                  titles=['untrained', 'trained'], figsize=(5.5, 3),
                  cmap='Blues', xticklabels=[letters[int(i)] for i in X[0]],
                  yticklabels=[letters[int(i)] for i in Y[0]])
```

The trained attention heatmap recovers the exact permutation matrix of $\pi$,
even when tokens repeat in the source sequence, because the keys encode
position alongside token identity. In general sequence modeling, however,
queries must be derived from the sequence itself, a single position may need
to retrieve multiple distinct values simultaneously
([Section 10.3](#sec_multihead-attention)), and positional encodings must generalize
across sequence lengths ([Section 10.4](#sec_positional-information)).

### Summary <a id="summary-2" name="summary-2"></a>

Scaled dot-product scoring $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k} / \sqrt{d}$ drops the quadratic norm penalties of the Gaussian kernel and evaluates all pairwise scores in a single matrix multiplication $\mathbf{Q}\mathbf{K}^\top$. Dividing by $\sqrt{d}$ preserves unit score variance for unit-variance inputs, preventing softmax saturation and vanishing score gradients as head width $d$ grows. Structural constraints such as sequence padding and causal decoding are enforced via boolean masks that compose under logical AND, using `finfo(dtype).min` alongside explicit empty-row zeroing to avoid `float16` overflow and `NaN` propagation. Finally, content-only keys split attention equally across duplicate tokens, whereas position-aware keys allow sequence alignments to be learned end to end.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **Invariances of the score.** The Gaussian score
   [Eq. 10.2.1](#eq_gaussian-expansion) and the scaled dot product
   [Eq. 10.2.3](#eq_dot_product_attention) both define attention weights through
   the softmax [Eq. 10.2.4](#eq_attn-scoring-alpha).
    1. For each of the two scores, determine which of the following
       transformations leaves the weights unchanged: adding one vector
       $\mathbf{c}$ to every key; adding $\mathbf{c}$ to the query and to
       every key; multiplying the query and every key by one orthogonal
       matrix.
    1. Queries and keys are usually computed from inputs by affine maps,
       $\mathbf{q} = \mathbf{W}_q \mathbf{x} + \mathbf{b}_q$ and
       $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$. Expand
       $\mathbf{q}^\top \mathbf{k}_i$ into four terms and show that the
       weights do not depend on $\mathbf{b}_k$. What is the gradient of the
       loss with respect to $\mathbf{b}_k$?
    1. Through which of the four terms does $\mathbf{b}_q$ affect the
       weights, and what preference over the keys can it express that the
       bias-free score cannot?

1. <a id="ex_attention-scoring-softmax-jacobian" name="ex_attention-scoring-softmax-jacobian"></a>[code] **The softmax Jacobian.** `jacobian_norm` measures the
   Frobenius norm of the Jacobian [Eq. 10.2.5](#eq_softmax-jacobian).
    1. Derive [Eq. 10.2.5](#eq_softmax-jacobian) from
       [Eq. 10.2.4](#eq_attn-scoring-alpha), show that for finite scores its null
       space is spanned by the all-ones vector, and check the formula
       against automatic differentiation on a random score vector.
    1. Compute the norm for weights spread uniformly over $k$ of the $m$
       keys, find the $k$ that maximizes it, and confirm by sampling random
       weight vectors that none exceeds this maximum. Use the result to
       explain why the unscaled norm in the table rises from $d = 4$ to
       $d = 16$ and then falls.

1. **Fully masked rows.** `masked_softmax` overwrites excluded scores with
   the most negative finite value of the dtype and then zeroes the rows of
   queries that have no valid key.
    1. Build a row of four scores in which every key is excluded. Fill it
       with $-10^6$ in float16, with $-\infty$ in float32, and with
       `finfo(dtype).min` in float32, and apply the framework's softmax to
       each, without the final zeroing of `masked_softmax`. Report what you
       get and trace each result through the subtraction of the row
       maximum.
    1. In a self-attention layer, whose queries, keys, and values all come
       from the same sequence, let a query at a padding position have no
       valid key, as the composite masks of [Composing Masks](#subsec_composing-masks)
       can arrange, and let the excluded scores be overwritten with
       $-\infty$, so that the output at that position is NaN. That output
       is discarded, and in the next attention layer every valid query
       excludes the padding position as a key. Explain why the NaN
       nevertheless corrupts the outputs of all valid positions of that
       sequence in the next layer.

1. <a id="ex_attention-scoring-composite-masks" name="ex_attention-scoring-composite-masks"></a>**Composite masks.** [Composing Masks](#subsec_composing-masks) combines masks by
   logical AND and warns that masks that are harmless alone can leave a
   query with no valid key. A causal sliding window of width $w$ lets the
   query at position $t$ attend to the keys at positions $t - w + 1, \ldots,
   t$.
    1. For a sequence of length $6$ with valid length $3$, write the padding
       mask and the causal sliding window of width $2$ as $6 \times 6$
       boolean matrices. Check that each leaves every query at least one
       key, and find the queries whose row of the AND is empty.
    1. Show that an AND of masks has no empty row if every mask allows each
       query to attend to its own position. Which of the padding, causal,
       sliding-window, and packed-sequence masks satisfy this condition, and
       what does the answer say about the empty rows you found?
    1. Some implementations add a bias matrix with entries $0$ for allowed
       pairs and $c < 0$ for excluded pairs, and compose masks by adding
       their biases. Take for $c$ the most negative finite single-precision
       value, about $-3.4 \times 10^{38}$. Compute the sum of two such
       biases in single precision, and determine what the softmax returns
       for a row in which every key is excluded by both masks and for a row
       in which every key is excluded but some keys by only one mask.

1. <a id="ex_attention-scoring-entropy-of-random-scores" name="ex_attention-scoring-entropy-of-random-scores"></a>**Entropy of random scores.** ● The scaled entropy curve above
   stays near $3.7$ nats, below the uniform value $\log 64 \approx 4.16$.
   Fix one query $\mathbf{q} \in \mathbb{R}^d$ and draw $m$ keys with
   independent standard normal coordinates, as `softmax_weights` does.
    1. Show that the scaled scores $a_i = \mathbf{q}^\top \mathbf{k}_i /
       \sqrt{d}$ are independent normal variables with mean $0$ and variance
       $s^2 = \|\mathbf{q}\|^2 / d$, and compute the expected value of $s^2$
       when $\mathbf{q}$ is drawn as in `softmax_weights`.
    1. The entropy of the weights is $H = \log Z - \sum_i \alpha_i a_i$ with
       $Z = \sum_j \exp(a_j)$. For large $m$, replace $Z/m$ and
       $\sum_i \exp(a_i)\, a_i / m$ by their expected values and derive
       $$H \approx \log m - \frac{s^2}{2}.$$
       Evaluate the approximation for $m = 64$ and $s = 1$.
    1. The approximation needs $Z$ to concentrate around its mean. Compute
       the relative standard deviation of $Z$ as a function of $s$ and $m$,
       and derive from it a condition on $s^2$ under which the approximation
       holds. Unscaled scores have $s^2 = \|\mathbf{q}\|^2$, whose expected
       value is $d$. Evaluate the relative standard deviation for $m = 64$
       at $s^2 = 4$ and $s^2 = 8$, and compare the approximation with the
       unscaled entropies plotted above for $d = 4$ and
       $d = 8$.

1. <a id="ex_attention-scoring-additive-near-zero" name="ex_attention-scoring-additive-near-zero"></a>[code] **Additive scores near zero.** ● The additive score
   [Eq. 10.2.2](#eq_additive-attn) adds the projected query and the projected key
   inside a $\tanh$.
    1. Replace $\tanh$ by the identity and show that the attention weights
       then do not depend on the query.
    1. Expand $\tanh$ to third order around zero, identify the lowest-order
       terms through which the weights depend on the query, and state how
       this dependence scales when $\mathbf{W}_q$ and $\mathbf{W}_k$ are
       both multiplied by a small factor $\epsilon$.
    1. Implement the additive score for $3$ queries and $6$ keys in
       $\mathbb{R}^8$ with standard normal entries and a hidden width
       $r = 16$, drawing $\mathbf{W}_q$, $\mathbf{W}_k$, and $\mathbf{w}_v$
       with standard normal entries divided by the square root of their
       input width. Multiply $\mathbf{W}_q$ and $\mathbf{W}_k$ by
       $\epsilon \in \{1, 0.3, 0.1, 0.03\}$, measure the largest difference
       between the weight rows of the three queries, averaged over many
       draws, and check the scaling you derived. For which of these scales
       do the weights depend appreciably on the query?

1. [code] **Alignment variants.** ● `ToyAligner` in
   [Attention as Learned Alignment](#subsec_learned-alignment) learns the permutation $\pi$ from one
   learned query per output position and keys that carry the token and the
   position.
    1. Remove the one-hot position from the keys, so that they depend on
       the token alone. Predict, before training, whether output position
       $j$ can still put its weight on $\pi(j)$ and roughly what accuracy
       the model can reach; then train it and compare. Relate the result to
       the letters of [Matching the Letters of Two Words](#subsec_cross-attention-alignment).
    1. Replace the score by the additive rule [Eq. 10.2.2](#eq_additive-attn) and
       compare the number of steps that each model needs to reach $99\%$
       accuracy. Before training, use Exercise
       [Additive scores near zero](#ex_attention-scoring-additive-near-zero) to predict how the
       additive model starts when its projections are initialized small,
       and test the prediction.
    1. Give queries and keys the width $d \in \{16, 256, 1024\}$ with
       standard normal initialization, and train with and without the
       factor $1/\sqrt{d}$. Relate the training curves to the entropy of the
       weights at initialization.
    1. Show that `ToyAligner` cannot learn a reordering that depends on
       the tokens, such as swapping two neighbors only when the first
       belongs to a designated subset of the vocabulary. (Hint: its score
       is a token term shared by all positions plus a position term;
       compare the scores of the two neighbors.) State what the query, or
       the keys, would have to depend on.

[Discussions](https://d2l.discourse.group/t/36769)

## Self-Attention and Multiple Heads <a id="sec_multihead-attention" name="sec_multihead-attention"></a>

In the examples of [Section 10.2](#sec_attention-scoring-functions), queries came
from one sequence and keys and values from another. A decoder-only language
model has only a single sequence: to contextualize each token, queries, keys,
and values must all be derived from that sequence itself.

Consider the sentence *"Alice gave Bob the book"*. Interpreting *gave*
requires identifying the giver (*Alice*), the recipient (*Bob*), and the
object (*book*). In *self-attention*
(Cheng et al., 2016; Lin et al., 2017; Vaswani et al., 2017),
every token projects its representation into a query, a key, and a value,
allowing *gave* to query the other words in the sentence and aggregate their
values.

However, a single attention lookup produces only *one* probability
distribution per query and returns a single blended vector. How can a token
retrieve several distinct arguments without collapsing them into one average?
We first trace a single head of self-attention on our five-word sentence,
then prove an information-theoretic lower bound showing why one head cannot
recover two independent values, and finally construct *multi-head attention*
and *grouped-query attention* (GQA).

<a id="multihead-attention-multi-head-and-cross-attention" name="multihead-attention-multi-head-and-cross-attention"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Self-Attention <a id="self-attention" name="self-attention"></a>

In self-attention, each token representation $\mathbf{x}_i \in \mathbb{R}^d$
(row $i$ of $\mathbf{X} \in \mathbb{R}^{n \times d}$) plays three distinct
roles via learned linear projections $\mathbf{W}_q, \mathbf{W}_k \in
\mathbb{R}^{d \times d_h}$ and $\mathbf{W}_v \in \mathbb{R}^{d \times d_v}$:
the *query* $\mathbf{x}_i\mathbf{W}_q$ specifies what the token seeks, the
*key* $\mathbf{x}_i\mathbf{W}_k$ specifies what it offers to other queries,
and the *value* $\mathbf{x}_i\mathbf{W}_v$ specifies the content returned
when selected. Applying scaled dot-product attention yields one attention
*head* of width $d_h$:

$$
\mathrm{softmax}\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v \in \mathbb{R}^{n \times d_v}.
$$

<p align="right">(10.3.1)</p>

<a id="eq_self-attention" name="eq_self-attention"></a>

#### One Head on One Sentence <a id="one-head-on-one-sentence" name="one-head-on-one-sentence"></a>

To trace [Eq. 10.3.1](#eq_self-attention) concretely, represent each word of
*"Alice gave Bob the book"* by a 9-dimensional vector concatenating a 4D
one-hot grammatical role (person, action, thing, or function word) and a 5D
one-hot word identity. Set $\mathbf{W}_q$ and $\mathbf{W}_k$ to read only the
4D role into $d_h = 2$ dimensions, and $\mathbf{W}_v$ to extract the 5D word
indicator:

| role | query | key |
|:--|:--|:--|
| person (Alice, Bob) | $(1, -1)$ | $(1, 1)$ |
| action (*gave*) | $(1, 1)$ | $(1, -1)$ |
| thing (book) | $(1, -1)$ | $(1, 1)$ |
| function word ("the") | $(0, 0)$ | $(0, 0)$ |

<a id="multihead-attention-self-attention" name="multihead-attention-self-attention"></a>

```python
tokens = ['Alice', 'gave', 'Bob', 'the', 'book']
# Role of each token: person, action, thing, function word
roles = d2l.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0],
                    [0, 0, 0, 1], [0, 0, 1, 0]])
X = d2l.concat((roles, d2l.eye(5)), 1)  # (5, 9): the role, then the word
# Queries and keys read the role part (rows: person, action, thing,
# function word), values the word part
W_q = d2l.concat((d2l.tensor([[1.0, -1], [1, 1], [1, -1], [0, 0]]),
                  d2l.zeros((5, 2))))
W_k = d2l.concat((d2l.tensor([[1.0, 1], [1, -1], [1, 1], [0, 0]]),
                  d2l.zeros((5, 2))))
W_v = d2l.concat((d2l.zeros((4, 5)), d2l.eye(5)))
Q, K, V = X @ W_q, X @ W_k, X @ W_v  # (5, 2), (5, 2), (5, 5)
```

For *gave*, the query $(1, 1)$ has dot product $2$ with each noun's key
$(1, 1)$ and $0$ with *gave* and *"the"*. Dividing by $\sqrt{2}$ gives scaled
scores $1.41$ on each noun and $0$ elsewhere, which softmax converts into
weights $e^{1.41}/(3e^{1.41} + 2) \approx 0.29$ per noun and $0.07$ on *gave*
and *"the"* ([Figure: One head of self-attention on "Alice gave Bob the book", with the…](#fig_self-attention)).

![One head of self-attention on "Alice gave Bob the book", with the hand-set maps of the code above ($d_h = 2$). Every token emits a query, a key, and a value. The query of *gave*, $(1, 1)$, is scored against every key by $\mathbf{q} \cdot \mathbf{k}/\sqrt{2}$; the softmax turns the scores $1.41$ and $0$ into weights $0.29$ and $0.07$; the output of *gave* is the weighted sum of the values, which mark the five words.](img/mdl-attention-self-attention.svg)

<a id="fig_self-attention" name="fig_self-attention"></a>

<a id="multihead-attention-self-attention-1" name="multihead-attention-self-attention-1"></a>

```python
attention = d2l.DotProductAttention()
Y = attention(Q[None], K[None], V[None])  # A minibatch of one sentence
weights = attention.attention_weights[0]
scores = Q[1] @ K.T / math.sqrt(Q.shape[-1])  # Scaled by sqrt(d_h)
print('scores of gave: ', np.asarray(scores).round(2))
print('weights of gave:', np.asarray(weights[1]).round(2))
print('weights of the: ', np.asarray(weights[3]).round(2))
print('output of gave: ', np.asarray(Y[0, 1]).round(2))
attention(Q[None], K[None], V[None], d2l.causal_mask(5))
print('causal weights of gave:',
      np.asarray(attention.attention_weights[0, 1]).round(2))
d2l.show_heatmaps(weights[None, None], xlabel='keys', ylabel='queries',
                  figsize=(3.2, 3.2), cmap='Blues',
                  xticklabels=tokens, yticklabels=tokens)
```

Conversely, each noun's query $(1, -1)$ scores $1.41$ on *gave* (weight
$0.51$) and $0$ elsewhere, while *"the"* has a zero query and attends
uniformly ($0.20$ across all five words). Applying a causal mask restricts
*gave* to *Alice* and itself, renormalizing their scores $(1.41, 0)$ to
$(0.80, 0.20)$.

#### Separate Maps for Queries and Keys <a id="separate-maps-for-queries-and-keys" name="separate-maps-for-queries-and-keys"></a>

Why use separate matrices $\mathbf{W}_q$ and $\mathbf{W}_k$? If a single
projection $\mathbf{u}_i = \mathbf{x}_i\mathbf{W}$ served as both query and
key, the score matrix $s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$
would be symmetric and positive semidefinite, satisfying $s_{ij} \le
\sqrt{s_{ii}\, s_{jj}} \le \max(s_{ii}, s_{jj})$ by Cauchy--Schwarz. Two
things are then impossible. A verb could not seek a noun more strongly than
the noun seeks the verb, since $s_{ij} = s_{ji}$. And two tokens could never
each score the other above themselves: a verb can prefer nouns to itself only
if nouns have the larger norm, and then nouns prefer themselves to the verb.
Separate query, key,
and value projections decouple *who looks*, *who is found*, and *what content
is passed on*.

### Limits of a Single Head <a id="subsec_one-mixture-bottleneck" name="subsec_one-mixture-bottleneck"></a>

In our five-word sentence, *gave* blended *Alice*, *Bob*, and *book* into a
single weighted average. To quantify the bottleneck of having only one
attention distribution per query, consider the *copy-both task*: two source
positions hold independent standard Gaussian value vectors $\mathbf{v}_1,
\mathbf{v}_2 \in \mathbb{R}^{d_v}$ with fixed position-only keys, and a
single query must output their concatenation $\mathbf{t} = [\mathbf{v}_1;
\mathbf{v}_2] \in \mathbb{R}^{2d_v}$ via a linear readout.

Because the keys depend only on position, a single head assigns fixed softmax
weights $(\alpha_1, \alpha_2)$ with $\alpha_1 + \alpha_2 = 1$ and passes a
single mixture $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2
\in \mathbb{R}^{d_v}$ to the linear readout.

**Proposition.** For one attention head with two fixed position-only keys,
independent standard Gaussian values $\mathbf{v}_1, \mathbf{v}_2 \in
\mathbb{R}^{d_v}$, and a linear readout, the minimum achievable relative
squared error on the copy-both task is $1/2$ for every softmax pair
$(\alpha_1, \alpha_2)$.

**Proof.** Given $\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$,
the minimum mean-squared error estimator of $\mathbf{v}_1$ is the conditional
expectation $\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] =
\tfrac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\, \mathbf{m}$, which is linear in
$\mathbf{m}$ and leaves residual variance $1 - \tfrac{\alpha_1^2}{\alpha_1^2
+ \alpha_2^2} = \tfrac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$ per coordinate.
By symmetry, estimating $\mathbf{v}_2$ leaves residual variance
$\tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$ per coordinate. Their sum is
$1$ per coordinate out of a total target variance of $2$ per coordinate,
giving a relative squared error of $1/2$ regardless of $(\alpha_1, \alpha_2)$.
$\blacksquare$

Solving the copy-both task requires two ingredients: (1) at least two
linearly independent *weightings* over the keys, and (2) sufficient *output
dimension* (room) to hold all $2d_v$ retrieved coordinates (Exercise
[What the bound counts](#ex_multihead-what-the-bound-counts)). We verify the $\sqrt{1/2}
\approx 0.707$ root-mean-square relative error bound for one head, and show
that two heads with distinct weightings—even soft ones such as $(0.88, 0.12)$
and $(0.12, 0.88)$—allow a linear readout to invert the $2 \times 2$ mixing
matrix up to floating-point precision ([Figure: One weighting per query against two](#fig_one-head-averages)).

<a id="multihead-attention-one-head-must-average-1" name="multihead-attention-one-head-must-average-1"></a>

```python
N, d_v = 10000, 8
V1, V2 = torch.randn(N, d_v), torch.randn(N, d_v)
target = torch.cat([V1, V2], dim=1)

def readout_error(M, target):
    """Best linear readout of target from M, relative error."""
    W = torch.linalg.lstsq(M, target).solution
    return ((M @ W - target).norm() / target.norm()).item()

M = 0.7 * V1 + 0.3 * V2
print(f'one head, weights (0.70, 0.30): relative error '
      f'{readout_error(M, target):.3f}; sqrt(1/2) = {0.5 ** 0.5:.3f}')
for a in (1.0, 0.88):
    M2 = torch.cat([a * V1 + (1 - a) * V2, (1 - a) * V1 + a * V2], dim=1)
    print(f'two heads, weights ({a:.2f}, {1 - a:.2f}) and '
          f'({1 - a:.2f}, {a:.2f}): '
          f'relative error {readout_error(M2, target):.1e}')
```

![One weighting per query against two. A single head serves the copy-both task with one softmax weighting, so its output blends the two requested values. Two heads with different weightings supply two mixtures, from which a linear readout recovers both values.](img/mdl-attention-one-head-averages.svg)

<a id="fig_one-head-averages" name="fig_one-head-averages"></a>

### Multi-Head Attention <a id="multi-head-attention" name="multi-head-attention"></a>

#### Projected Heads <a id="projected-heads" name="projected-heads"></a>

*Multi-head attention* (Vaswani et al., 2017) runs $H$
independent attention heads in parallel, each with its own query, key, and
value projections $\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)}
\in \mathbb{R}^{d \times d_h}$:

$$
\mathbf{Z}_i = \mathrm{softmax}\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)} \in \mathbb{R}^{n \times d_h}, \qquad i = 1, \ldots, H,
$$

<p align="right">(10.3.2)</p>

<a id="eq_multihead-head" name="eq_multihead-head"></a>

and concatenates their outputs before applying a final linear projection
$\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$ ([Figure: Multi-head attention](#fig_multi-head-attention)):

$$
[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\, \mathbf{W}_o \in \mathbb{R}^{n \times d}.
$$

<p align="right">(10.3.3)</p>

<a id="eq_multihead-output" name="eq_multihead-output"></a>

![Multi-head attention. Every head reads the same queries, keys, and values, projects them into its own subspace, and attends there; the head outputs are concatenated and recombined by one output projection.](img/mdl-attention-multi-head.svg)

<a id="fig_multi-head-attention" name="fig_multi-head-attention"></a>

#### Parameter and FLOP Counts <a id="parameter-and-flop-counts" name="parameter-and-flop-counts"></a>

Setting the head width to $d_h = d/H$ keeps the total dimension across all
heads equal to $H d_h = d$. Stacked side by side, the $H$ query projections
form a single $d \times d$ matrix, as do the key, value, and output
projections. Counting one multiply--add as $2$ FLOPs, a multi-head
self-attention layer over $n$ tokens requires

$$
\underbrace{8nd^2}_{\textrm{projections}} \;+\; \underbrace{4n^2 d}_{\textrm{scores and mixing}} \quad \textrm{FLOPs,} \qquad 4d^2 \ \textrm{parameters.}
$$

<p align="right">(10.3.4)</p>

<a id="eq_multihead-flops" name="eq_multihead-flops"></a>

For one layer of GPT-2 small ($d = 768$, $n = 1{,}024$), this amounts to
$4.8$ GFLOPs for projections, $3.2$ GFLOPs for scores and value mixing, and
$2.4 \times 10^6$ parameters. Remarkably, neither the parameter count nor the
leading FLOP count depends on the number of heads $H$: splitting $d$ into
$H$ heads shrinks each head's inner product by $1/H$ while running $H$ of
them (only the $O(Hn^2)$ softmax overhead scales with $H$). Conversely, $d_h$
cannot be made arbitrarily small: at $d_h = 1$, scalar scores $q k_j$ are
monotone in $k_j$, so a query can focus only on the extremal keys (Exercise
[Narrow heads](#ex_multihead-narrow-heads)). In practice, $d_h \in \{64, 128\}$ is
standard.

#### Comparison with Convolution and Recurrence <a id="comparison-with-convolution-and-recurrence" name="comparison-with-convolution-and-recurrence"></a>

[Figure: Sequence-layer connectivity for five tokens](#fig_cnn-rnn-self-attention) and [Table: Per-layer cost of mapping $n$ tokens of dimension $d$ to $n$ tokens…](#tab_cnn-rnn-attn) compare
1D convolution ([Chapter 6](11_chapter_convolutional-neural-networks.md#chap_cnn)), recurrence ([Section 8.4](13_chapter_recurrent-neural-networks.md#sec_rnn)), and
self-attention as sequence-to-sequence layers over $n$ tokens of width $d$.

![Sequence-layer connectivity for five tokens. Highlighted edges show how the inputs reach the third output in one layer: a convolution with kernel size $k = 3$ sees its neighbors, a recurrence passes information step by step along the chain, and self-attention connects every position directly. Below each panel are the path length between distant tokens and whether the outputs are computed in parallel.](img/mdl-attention-cnn-rnn-self-attention.svg)

<a id="fig_cnn-rnn-self-attention" name="fig_cnn-rnn-self-attention"></a>

Per-layer cost of mapping $n$ tokens of dimension $d$ to $n$ tokens of dimension $d$.

<a id="tab_cnn-rnn-attn" name="tab_cnn-rnn-attn"></a>

| layer type | complexity | sequential operations | maximum path length |
|:--|:--|:--|:--|
| convolution (kernel $k$) | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |
| recurrence | $O(nd^2)$ | $O(n)$ | $O(n)$ |
| self-attention | $O(nd^2+n^2d)$ | $O(1)$ | $O(1)$ |

Self-attention combines $O(1)$ sequential steps (full training parallelism)
with $O(1)$ maximum path length between any pair of tokens, eliminating the
$O(n)$-step recurrent gradient chain ([Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt)). The price is the
quadratic $4n^2 d$ score-and-mix term, which exceeds the $8nd^2$ projection
cost once $n > 2d$ ($n > 1{,}536$ for GPT-2 small).

#### Implementation <a id="implementation" name="implementation"></a>

In `MultiHeadAttention`, a single linear layer computes all $H$ head
projections at once, and `split_heads` reshapes `(batch, length, H * d_h)`
into `(batch, H, length, d_h)` so that `DotProductAttention` executes all
heads in one batched operation ([Figure: Heads as slices of one projection](#fig_head-split)). Projections omit
additive biases by default (`bias=False`), following modern transformer
conventions. The parameter `num_kv_heads` supports key--value head sharing
([Shared Keys and Values](#subsec_kv-head-sharing)).

<a id="multihead-attention-implementation-1" name="multihead-attention-implementation-1"></a>

```python
class MultiHeadAttention(nn.Module):  #@save
    """Multi-head attention with heads as an explicit axis; num_kv_heads <
    num_heads shares each key-value head across a group of query heads."""
    def __init__(self, num_hiddens, num_heads, dropout=0.0, bias=False,
                 num_kv_heads=None):
        super().__init__()
        assert num_hiddens % num_heads == 0, 'heads must divide num_hiddens'
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        assert num_heads % self.num_kv_heads == 0
        kv_hiddens = self.num_kv_heads * (num_hiddens // num_heads)
        self.attention = d2l.DotProductAttention(dropout)
        self.W_q = nn.Linear(num_hiddens, num_hiddens, bias=bias)
        self.W_k = nn.Linear(num_hiddens, kv_hiddens, bias=bias)
        self.W_v = nn.Linear(num_hiddens, kv_hiddens, bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    def forward(self, queries, keys, values, mask=None):
        # queries: (batch, no. of queries, num_hiddens); keys and values:
        # (batch, no. of key-value pairs, num_hiddens). mask: boolean,
        # broadcastable to (batch, no. of queries, no. of keys), shared by
        # all heads, or to (batch, num_heads, no. of queries, no. of keys)
        q = self.split_heads(self.W_q(queries), self.num_heads)
        k = self.split_heads(self.W_k(keys), self.num_kv_heads)
        v = self.split_heads(self.W_v(values), self.num_kv_heads)
        group = self.num_heads // self.num_kv_heads
        k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
        if mask is not None and mask.dim() == 3:
            mask = mask[:, None]           # The same mask for every head
        # Shape of Y: (batch, num_heads, no. of queries, head width)
        Y = self.attention(q, k, v, mask)
        return self.W_o(self.merge_heads(Y))

    @property
    def attention_weights(self):
        """Weights of the last call: (batch, num_heads, queries, keys)."""
        return self.attention.attention_weights
```

![Heads as slices of one projection. The projected queries of $n$ tokens are cut into $H$ column slices of width $d_h = d/H$, which become a separate head axis; each head attends on its own, and the head outputs are placed side by side again before the output projection $\mathbf{W}_o$. Keys and values are split in the same way.](img/mdl-attention-head-split.svg)

<a id="fig_head-split" name="fig_head-split"></a>

The two reshape-and-transpose helpers `split_heads` and `merge_heads` ([Figure: Heads as slices of one projection](#fig_head-split)) fold the last dimension $H d_h$ into an explicit head axis `(batch, num_heads, length, width)` before attention and re-concatenate the $H$ head outputs afterward:

<a id="multihead-attention-implementation-2" name="multihead-attention-implementation-2"></a>

```python
@d2l.add_to_class(MultiHeadAttention)  #@save
def split_heads(self, X, num_heads):
    """(batch, length, num_heads * width) -> (batch, num_heads, length,
    width)."""
    return X.reshape(X.shape[0], X.shape[1], num_heads, -1).transpose(1, 2)

@d2l.add_to_class(MultiHeadAttention)  #@save
def merge_heads(self, X):
    """Reverse split_heads: (batch, num_heads, length, width) -> (batch,
    length, num_heads * width)."""
    return X.transpose(1, 2).reshape(X.shape[0], X.shape[2], -1)
```

#### Learned Heads on the Copy-Both Task <a id="subsec_copy-both-learned" name="subsec_copy-both-learned"></a>

We now test `MultiHeadAttention` of width $d = 16$ on the copy-both task
($d_v = 8$, padded with zeros to width $16$; keys $\mathbf{e}_1,
\mathbf{e}_2$ and query $\mathbf{e}_3$).

<a id="multihead-attention-learned-heads-on-the-copy-both-task-1" name="multihead-attention-learned-heads-on-the-copy-both-task-1"></a>

```python
def copy_both_data(n, d=16, d_v=8):
    """One query, two position-only keys, values of width d_v padded to d."""
    V = torch.randn(n, 2, d_v)
    keys = torch.eye(d)[:2].expand(n, 2, d)    # e_1, e_2 mark the positions
    query = torch.eye(d)[2].expand(n, 1, d)    # e_3 asks for both values
    values = F.pad(V, (0, d - d_v))
    return query, keys, values, V.reshape(n, 1, 2 * d_v)

def train_copy_both(num_heads, num_kv_heads=None, num_steps=2000):
    model = MultiHeadAttention(16, num_heads, num_kv_heads=num_kv_heads)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(num_steps):
        query, keys, values, target = copy_both_data(256)
        loss = ((model(query, keys, values) - target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model

def evaluate_copy_both(model, n=10000):
    """Relative error on fresh examples; each head's weight on v_1."""
    query, keys, values, target = copy_both_data(n)
    with torch.inference_mode():
        err = (model(query, keys, values) - target).norm() / target.norm()
    return err.item(), model.attention_weights[0, :, 0, 0].tolist()
```

Training two seeds at each head count $H \in \{1, 2, 4\}$ (all sharing the same total width $d = 16$ and parameter count $1{,}024$) compares their relative reconstruction error and the attention weight $\alpha_1$ that each head places on the first value vector $\mathbf{v}_1$:

<a id="multihead-attention-learned-heads-on-the-copy-both-task-2" name="multihead-attention-learned-heads-on-the-copy-both-task-2"></a>

```python
print('H  run  parameters  error    weight on v_1, per head')
for num_heads in (1, 2, 4):
    for run in (1, 2):
        model = train_copy_both(num_heads)
        err, alpha_1 = evaluate_copy_both(model)
        print(f'{num_heads}  {run:3d}  {d2l.num_params(model):10d}  '
              f'{err:<#8.2g} ' + ' '.join(f'{a:.2f}' for a in alpha_1))
```

All configurations have $4 \times 16^2 = 1{,}024$ parameters. As predicted by
our proposition, $H = 1$ stalls at the $\sqrt{1/2} \approx 0.71$ bound,
whereas $H \in \{2, 4\}$ learns distinct head weightings and reduces the
error to $\sim 10^{-7}$.

#### Shared Keys and Values <a id="subsec_kv-head-sharing" name="subsec_kv-head-sharing"></a>

During autoregressive generation, past keys and values are cached in memory,
so that each new token can attend to all previous positions without
recomputing their projections ([Section 11.3](17_chapter_transformers.md#sec_kv-cache)). *Grouped-query
attention* (GQA)
(Ainslie et al., 2023) reduces this cache by a factor of
$H / H_\textrm{kv}$ by sharing each key--value head across a group of $H /
H_\textrm{kv}$ query heads; setting $H_\textrm{kv} = 1$ gives *multi-query
attention* (MQA) (Shazeer, 2019).

On the copy-both task, the shared value heads span at most $H_\textrm{kv}
d_h$ coordinates per value, so recovering a $d_v$-dimensional value requires
$H_\textrm{kv} d_h \ge d_v$ (Exercise
[Sharing keys and values on the copy-both task](#ex_multihead-sharing-keys-and-values)). With $d = 16$ and $d_v = 8$,
layouts $(H, H_\textrm{kv}) = (2, 1)$ and $(4, 2)$ have $H_\textrm{kv} d_h =
8$ and solve the task to fp32 precision, whereas $(4, 1)$ has $H_\textrm{kv}
d_h = 4$ and returns to the $0.71$ bottleneck despite learning distinct
weightings across its four query heads:

<a id="multihead-attention-sharing-keys-and-values" name="multihead-attention-sharing-keys-and-values"></a>

```python
print('H  H_kv  run  parameters  error    weight on v_1, per head')
for num_heads, num_kv_heads in ((2, 1), (4, 2), (4, 1)):
    for run in (1, 2):
        model = train_copy_both(num_heads, num_kv_heads)
        err, alpha_1 = evaluate_copy_both(model)
        print(f'{num_heads}  {num_kv_heads:4d}  {run:3d}  '
              f'{d2l.num_params(model):10d}  {err:<#8.2g} '
              + ' '.join(f'{a:.2f}' for a in alpha_1))
```

### Cross-Attention <a id="cross-attention" name="cross-attention"></a>

While self-attention passes the same sequence $\mathbf{X}$ as queries, keys,
and values (`attention(X, X, X)`), *cross-attention* draws queries from a
target sequence $\mathbf{A}$ and keys and values from a source sequence
$\mathbf{B}$ (`attention(A, B, B)`), producing one output row per token of
$\mathbf{A}$. Encoder--decoder transformers use cross-attention to read an
encoded source sentence during translation, and multimodal models use it to
let text tokens query visual features (Alayrac, 2022).

Even with multiple heads, however, self-attention remains blind to word
order: swapping *Alice* and *Bob* in *"Alice gave Bob the book"* leaves the
output at *gave* unchanged. Injecting sequence order is the subject of
[Section 10.4](#sec_positional-information).

### Summary <a id="summary-3" name="summary-3"></a>

Self-attention projects each token of a sequence into a query, a key, and a value, connecting all pairs of positions in $O(1)$ sequential steps and $O(1)$ path length at $O(nd^2 + n^2d)$ FLOPs. Because a single head forms only one convex mixture of values per query, any single head incurs a relative squared error of at least $1/2$ when tasked with retrieving two independent values simultaneously. Multi-head attention overcomes this bottleneck by running $H$ subspace heads of width $d_h = d/H$ in parallel and combining their outputs through $\mathbf{W}_o$, requiring $4d^2$ parameters and $8nd^2 + 4n^2d$ FLOPs independent of $H$. Grouped-query and multi-query attention share $H_\textrm{kv} < H$ key–value heads across query groups to shrink generation caches by a factor of $H/H_\textrm{kv}$, preserving retrieval capacity whenever the shared value width $H_\textrm{kv} d_h$ can accommodate the retrieved features.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_multihead-narrow-heads" name="ex_multihead-narrow-heads"></a>[code] **Narrow heads.** With $d_h = d/H$, the leading count of
   [Eq. 10.3.4](#eq_multihead-flops) does not depend on $H$, so the number of heads
   looks free up to $H = d$. Consider one head with scores
   $\mathbf{q}^\top \mathbf{k}_j / \sqrt{d_h}$ over keys $\mathbf{k}_1,
   \ldots, \mathbf{k}_m \in \mathbb{R}^{d_h}$ and no mask. Call a query sharp
   on key $j$ when its weights concentrate on $\mathbf{k}_j$ as the query
   is scaled by a factor that grows without bound.
    1. For $d_h = 1$ and distinct scalar keys, show that every query's weights
       are monotone in $k_j$. Conclude that the queries of such a head can
       be sharp only on the largest or the smallest key.
    1. Show that for $d_h = 2$ the keys and queries can be chosen so that
       each of $n$ queries is sharp on a key of its own choosing, for every
       assignment of queries to keys.
    1. Use these two results to state which attention patterns a layer
       gives up as $H$ approaches $d$.
    1. Time the forward pass of `MultiHeadAttention` with dropout 0 for
       self-attention with $d = 256$ and $n = 512$ on a minibatch of $8$
       sequences for $H \in \{1, 2, 4, 8, 16, 32, 64\}$. Make a warm-up
       call first and wait for the result before stopping the clock.
       Report the ratio of the slowest to the fastest configuration.
       Identify the cost that grows with $H$ and that
       [Eq. 10.3.4](#eq_multihead-flops) leaves out, and check that it accounts
       for the trend.

1. [code] **Heads as slices.** `MultiHeadAttention` computes one projection
   of width $d$ for each of the queries, keys, and values and splits it
   into heads with `split_heads`.
    1. Head $i$ owns a slice of the output features of `W_q`, `W_k`, and
       `W_v`. Determine which input features of `W_o` receive that head's
       output. Write a forward pass that loops over the heads, applies the
       sliced projections, and calls `d2l.DotProductAttention` once per
       head. Verify on random inputs with a padding mask that it matches
       `MultiHeadAttention` with dropout 0, and extend your loop to
       `num_kv_heads < num_heads`.
    1. Replace the body of `split_heads` by
       `X.reshape(X.shape[0], num_heads, X.shape[1], -1)`, which returns a
       tensor of the same shape. Describe which numbers each "head" now
       holds, show on random inputs that the output changes, and explain why
       no shape check can detect the mistake. Which input lengths and widths,
       if any, make the two versions agree?

1. <a id="ex_multihead-permuting-the-source" name="ex_multihead-permuting-the-source"></a>**Permuting the source.** In cross-attention, the queries come from
   $\mathbf{A} \in \mathbb{R}^{n \times d}$ and the keys and values from
   $\mathbf{B} \in \mathbb{R}^{m \times d}$, neither carrying positional
   information. Let $\boldsymbol{\Pi}$ be an $m \times m$ permutation
   matrix.
    1. Show that replacing $\mathbf{B}$ by $\boldsymbol{\Pi}\mathbf{B}$ in
       both the key and the value argument leaves the output of
       `MultiHeadAttention` unchanged when no mask is applied, and that
       replacing it in the key argument alone changes the output in general.
    1. Now let a padding mask mark only the first $\ell$ rows of
       $\mathbf{B}$ as valid. Which permutations leave the output unchanged
       when the mask stays fixed?

1. <a id="ex_multihead-nearly-identical-heads" name="ex_multihead-nearly-identical-heads"></a>[code] **Nearly identical heads.** ● Two heads with weights
   $(0.5 + \epsilon, 0.5 - \epsilon)$ and $(0.5 - \epsilon, 0.5 +
   \epsilon)$ supply two distinct mixtures, so the linear readout inverts
   them exactly for every $\epsilon > 0$.
    1. Write the $2 \times 2$ mixing matrix, compute its eigenvalues and
       eigenvectors, and express its condition number as a function of
       $\epsilon$.
    1. Add independent Gaussian noise of standard deviation $\sigma = 0.01$
       to both mixtures and measure the error with `readout_error` for
       $\epsilon \in \{0.4, 0.1, 0.03, 0.01, 0.003, 0.001\}$. Plot the
       error against $\epsilon$ on logarithmic axes, read off the slope
       where the curve is straight, and explain it with the condition
       number from (a).
    1. Every head of a freshly initialized layer weights the two positions
       of the copy-both task close to $(0.5, 0.5)$. Modify
       `train_copy_both` to record the relative error and the weights of
       each head every 20 steps, and plot both for $H = 2$. Use the
       conditioning of the mixing matrix to explain the shape of the error
       curve in the first few hundred steps. Repeat for $H = 8$ and sort the
       final heads into those that are nearly one-hot, those that are soft
       but distinct, and those that nearly duplicate another head.

1. <a id="ex_multihead-what-the-bound-counts" name="ex_multihead-what-the-bound-counts"></a>**What the bound counts.** ● The proposition of
   [Limits of a Single Head](#subsec_one-mixture-bottleneck) fixes the softmax weights, but
   its error bound rests on a weaker fact: the readout receives a single
   vector $\mathbf{m} \in \mathbb{R}^{d_v}$ and must produce the target
   $\mathbf{t} \in \mathbb{R}^{2d_v}$.
    1. Let $\mathbf{m} \in \mathbb{R}^{d_v}$ be any function of
       $\mathbf{v}_1$ and $\mathbf{v}_2$, including a mixture whose weights
       depend on the values, and let $\mathbf{W}_o \in \mathbb{R}^{d_v
       \times 2d_v}$ be any matrix. Show that
       $$\mathbb{E}\,\|\mathbf{m}\mathbf{W}_o - \mathbf{t}\|^2 \geq \tfrac{1}{2}\, \mathbb{E}\,\|\mathbf{t}\|^2.$$
       Conclude that content-dependent keys, more layers, or a residual
       connection leave the bound in place as long as the readout is linear
       and receives $d_v$ numbers.
    1. A layer of width $d$ with two heads of width $d_h = d/2$ receives the
       values $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d/2}$ padded with
       zeros to width $d$. Give the attention weights of each head, value
       projections $\mathbf{W}_i^{(v)}$, and an output projection
       $\mathbf{W}_o$ that solve the task exactly. Compare your weights with
       those printed in [Learned Heads on the Copy-Both Task](#subsec_copy-both-learned).
    1. Generalize the proposition to $k$ source positions with independent
       standard Gaussian values $\mathbf{v}_1, \ldots, \mathbf{v}_k \in
       \mathbb{R}^{d_v}$ and the target $[\mathbf{v}_1; \ldots;
       \mathbf{v}_k]$. Each of $H$ heads applies fixed weights to the
       values, the weights of head $i$ form row $i$ of a matrix
       $\mathbf{A} \in \mathbb{R}^{H \times k}$, and a linear readout sees
       all $H$ mixtures. Show that the best relative squared error is
       $$1 - \frac{\operatorname{rank}(\mathbf{A})}{k},$$
       and that softmax weights, whose entries are all positive, can attain
       $\operatorname{rank}(\mathbf{A}) = \min(H, k)$.

1. <a id="ex_multihead-sharing-keys-and-values" name="ex_multihead-sharing-keys-and-values"></a>[code] **Sharing keys and values on the copy-both task.** ● Let a layer
   of width $d$ have $H$ query heads of width $d_h = d/H$ and
   $H_\textrm{kv} < H$ key--value heads.
    1. Use the counting of Exercise
       [What the bound counts](#ex_multihead-what-the-bound-counts) to show that it can solve
       the task only if $H_\textrm{kv} d_h \ge d_v$, and that this condition
       suffices.
    1. Train a layer with `train_copy_both(2, 1)`, in which two query heads
       share one key--value head. Find the parameters that differ between
       the two heads and those they share, and explain from the copy-both
       task why the difference must lie where you found it.

[Discussions](https://d2l.discourse.group/t/36770)

## Positional Information <a id="sec_positional-information" name="sec_positional-information"></a>

The sentences *"dog bites man"* and *"man bites dog"* contain the same three
words. Passed through the unmasked self-attention layer of
[Section 10.3](#sec_multihead-attention), they produce the exact same output vectors
in permuted order, because attention weights depend solely on token content.
To distinguish word order, positional information must be injected into the
representation or the scoring rule.

Positional schemes fall into three main families: adding a position vector
$\mathbf{p}_i$ to each token embedding, rotating queries and keys by
position-dependent angles (*rotary position embeddings*, RoPE), or
subtracting a distance penalty from the attention scores (*ALiBi*). While all
three distinguish positions within the training context length, they behave
very differently when asked to extrapolate to longer sequences. We first
formalize the permutation symmetry of self-attention, then construct and
compare five positional schemes on a two-layer attention-only byte language
model (`TinyCharLM`) trained at length $128$ and evaluated up to length $512$.

<a id="positional-information" name="positional-information"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Permutation Equivariance <a id="subsec_pos-ignores-order" name="subsec_pos-ignores-order"></a>

Let $\mathbf{X} \in \mathbb{R}^{n \times d}$ hold $n$ token vectors and let
$f(\mathbf{X}) = \mathrm{softmax}(\mathbf{S})\,\mathbf{X}\mathbf{W}_v$ with
$\mathbf{S} = \mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top/\sqrt{d_h}$
denote unmasked self-attention ([Section 10.3](#sec_multihead-attention)) with dropout
disabled. Reordering the $n$ tokens corresponds to multiplying $\mathbf{X}$
from the left by an $n \times n$ permutation matrix $\boldsymbol{\Pi}$.

**Proposition (Permutation Equivariance).** For every permutation matrix
$\boldsymbol{\Pi}$, $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi}
f(\mathbf{X})$.

**Proof.** Because linear projections act row-wise,
$(\boldsymbol{\Pi}\mathbf{X})\mathbf{W} = \boldsymbol{\Pi}(\mathbf{X}\mathbf{W})$
for $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$. The score matrix becomes
$\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top$. Because row-wise softmax
commutes with row and column permutations,
$\mathrm{softmax}(\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top) =
\boldsymbol{\Pi}\, \mathrm{softmax}(\mathbf{S})\, \boldsymbol{\Pi}^\top$.
Multiplying by the permuted values $\boldsymbol{\Pi}\mathbf{X}\mathbf{W}_v$
and using $\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$ yields
$\boldsymbol{\Pi} f(\mathbf{X})$. Concatenating heads and applying
$\mathbf{W}_o$ row-wise preserves equivariance. $\blacksquare$

We verify permutation equivariance numerically on a four-head
`MultiHeadAttention` layer:

<a id="positional-information-attention-ignores-order" name="positional-information-attention-ignores-order"></a>

```python
attention = d2l.MultiHeadAttention(num_hiddens=64, num_heads=4)
X = torch.randn(1, 8, 64)
perm = torch.randperm(8)
Y = attention(X, X, X)
Y_perm = attention(X[:, perm], X[:, perm], X[:, perm])
print(f'max |Y[perm] - Y_perm|: {(Y[:, perm] - Y_perm).abs().max():.2e}')
```

Stacking equivariant layers or token-wise MLPs preserves equivariance. Note,
however, that a *causal mask* breaks permutation symmetry because position
$i$ attends over $i+1$ predecessors—an asymmetry exploited by *NoPE* below.

### Absolute Position Embeddings <a id="absolute-position-embeddings" name="absolute-position-embeddings"></a>

The original Transformer (Vaswani et al., 2017) breaks
permutation symmetry at the input by adding a position vector $\mathbf{p}_i
\in \mathbb{R}^d$ (row $i$ of $\mathbf{P}$) to each token embedding
$\mathbf{x}_i$: shuffling tokens maps $\mathbf{X} + \mathbf{P}$ to
$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq
\boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$.

#### Learned Positions <a id="learned-positions" name="learned-positions"></a>

Models such as BERT (Devlin et al., 2018) and GPT-2
(Radford et al., 2019) treat $\mathbf{P} \in \mathbb{R}^{L_{\max}
\times d}$ as a trainable embedding table with one parameter row per position
up to a fixed maximum length $L_{\max}$. Because rows beyond the training
context length never receive gradients, a learned table cannot extrapolate to
unseen positions.

#### Sinusoidal Encodings <a id="subsec_pos-sinusoidal" name="subsec_pos-sinusoidal"></a>

To define position vectors for arbitrary lengths without learned parameters,
Vaswani et al. (2017) populate row $i$ of $\mathbf{P}$ with
sines and cosines at $d/2$ geometrically spaced frequencies $\omega_m =
10000^{-2m/d}$:

$$
p_{i, 2m} = \sin\left(\frac{i}{10000^{2m/d}}\right), \qquad p_{i, 2m+1} = \cos\left(\frac{i}{10000^{2m/d}}\right).
$$

<p align="right">(10.4.1)</p>

<a id="eq_sinusoidal-def" name="eq_sinusoidal-def"></a>

As $\omega_m$ decreases from $1$ radian per token ($m = 0$) toward $10^{-4}$
($m = d/2 - 1$), the column pairs act as a continuous analog of a binary
counter: low-index columns oscillate rapidly to separate neighboring
positions, while high-index columns vary slowly across broad regions.

<a id="positional-information-sinusoidal-encodings-1" name="positional-information-sinusoidal-encodings-1"></a>

```python
def sinusoidal_encoding(max_len, num_hiddens):  #@save
    """The (max_len, num_hiddens) table of sinusoidal position codes."""
    theta = torch.arange(max_len)[:, None] / 10000 ** (
        torch.arange(0, num_hiddens, 2) / num_hiddens)
    return torch.stack([torch.sin(theta), torch.cos(theta)],
                       -1).reshape(max_len, num_hiddens)

P = sinusoidal_encoding(60, 32)
d2l.plot(torch.arange(60), P[:, 6:10].T, xlabel='position',
         figsize=(6, 2.5), legend=[f'column {d}' for d in range(6, 10)])
```

Displaying the full $60 \times 32$ encoding matrix `P` as a heatmap shows how rapidly oscillating high-frequency pairs on the left transition to slowly varying low-frequency pairs on the right, much like the binary digits of an integer counter:

<a id="positional-information-sinusoidal-encodings-3" name="positional-information-sinusoidal-encodings-3"></a>

```python
d2l.show_heatmaps(P[None, None], xlabel='column (encoding dimension)',
                  ylabel='row (position)', figsize=(3.5, 4), cmap='Blues')
```

#### Sinusoidal Encodings as Rotations <a id="sinusoidal-encodings-as-rotations" name="sinusoidal-encodings-as-rotations"></a>

By the trigonometric angle-addition identities, shifting position $i$ by an
offset $\delta$ applies a $2 \times 2$ rotation depending only on $\delta$ to
each frequency pair $(2m, 2m+1)$:

$$
\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix}
\begin{bmatrix} p_{i, 2m} \\ p_{i, 2m+1} \end{bmatrix}
= \begin{bmatrix} \sin\left((i+\delta) \omega_m\right) \\ \cos\left((i+\delta) \omega_m\right) \end{bmatrix}
= \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}.
$$

<p align="right">(10.4.2)</p>

<a id="eq_sinusoidal-rotation" name="eq_sinusoidal-rotation"></a>

However, because $\mathbf{p}_i$ is *added* to $\mathbf{x}_i$, the bilinear
attention score with $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top /
\sqrt{d_h}$ expands into four terms:

$$
\begin{aligned}
(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\, (\mathbf{x}_j + \mathbf{p}_j)
&= \underbrace{\mathbf{x}_i^\top \mathbf{A}\, \mathbf{x}_j}_{\textrm{content--content}}
+ \underbrace{\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j}_{\textrm{content--position}} \\
&\quad + \underbrace{\mathbf{p}_i^\top \mathbf{A}\, \mathbf{x}_j}_{\textrm{position--content}}
+ \underbrace{\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j}_{\textrm{position--position}}.
\end{aligned}
$$

<p align="right">(10.4.3)</p>

<a id="eq_pos-four-terms" name="eq_pos-four-terms"></a>

The two cross terms couple content with *absolute* position (varying when $i$
and $j$ shift together), and even $\mathbf{p}_i^\top \mathbf{A}\,
\mathbf{p}_j$ depends purely on $j - i$ only if $\mathbf{A}$ is block-diagonal
with $2 \times 2$ scaled-rotation blocks (Exercise
[Additive codes in the score](#ex_positional-information-additive-codes)).

### Rotary Position Embeddings <a id="subsec_pos-rope" name="subsec_pos-rope"></a>

*Rotary position embeddings* (RoPE) (Su et al., 2021) apply position
transformations *multiplicatively* to queries and keys so that every score
depends only on the relative offset $j - i$:

$$
(\mathbf{R}_i \mathbf{q})^\top (\mathbf{R}_j \mathbf{k}) = \mathbf{q}^\top \mathbf{R}_i^\top \mathbf{R}_j \mathbf{k} = \mathbf{q}^\top \mathbf{R}_{j-i} \mathbf{k} \quad \textrm{for all } i, j.
$$

<p align="right">(10.4.4)</p>

<a id="eq_rope-goal" name="eq_rope-goal"></a>

Requiring $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ with full-rank
$\mathbf{R}_0$ implies: (1) $\mathbf{R}_0 = \mathbf{I}$ (from $\mathbf{R}_0^\top
\mathbf{R}_0 = \mathbf{R}_0$); (2) $\mathbf{R}_i^\top \mathbf{R}_i =
\mathbf{I}$, so every $\mathbf{R}_i$ is orthogonal and norm-preserving; and
(3) $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$, so $\mathbf{R}_i =
\mathbf{R}_1^i$. In an appropriate orthonormal basis (absorbable into
$\mathbf{W}_q, \mathbf{W}_k$), any orthogonal matrix $\mathbf{R}_1$ decomposes
into $2 \times 2$ planar rotations. RoPE partitions the $d_h$ coordinates of
each query and key into $d_h/2$ pairs and rotates pair $m$ at position $i$ by
$i\omega_m$ with $\omega_m = 10000^{-2m/d_h}$ ([Figure: Rotary embeddings rotate each two-dimensional feature pair of the…](#fig_rope-rotation)):

$$
\begin{aligned}
\mathbf{R}_i &= \begin{bmatrix} R(i\omega_0) & & \\ & \ddots & \\ & & R(i\omega_{d_h/2-1}) \end{bmatrix}, \\
R(\alpha) &= \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix}.
\end{aligned}
$$

<p align="right">(10.4.5)</p>

<a id="eq_rope-def" name="eq_rope-def"></a>

Values are not rotated, ensuring that the layer's output remains invariant to
global position shifts. RoPE is the standard positional encoding in modern
open-weights language models.

![Rotary embeddings rotate each two-dimensional feature pair of the query and the key by an angle proportional to position. Shifting both positions by the same amount, here by 3, rotates both vectors together and leaves the angle between them ($2\theta + \varphi$ in both panels), and hence the attention score, unchanged. Here $\theta = \omega_m$ is the angle by which pair $m$ turns per position, and $\varphi$ is the angle between the unrotated query and key.](img/mdl-attention-rope-rotation.svg)

<a id="fig_rope-rotation" name="fig_rope-rotation"></a>

<a id="positional-information-rotary-position-embeddings-1" name="positional-information-rotary-position-embeddings-1"></a>

```python
def rope_tables(n, d, offset=0, base=10000.0, scale=None,  #@save
                device=None):
    """Cosines and sines, each (n, d/2), of the angles of the positions
    offset, ..., offset + n - 1."""
    pos = torch.arange(n, dtype=torch.float32, device=device) + offset
    omega = base ** (-torch.arange(0, d, 2, device=device) / d)
    if scale is not None:  # One angle factor per pair, shape (d/2,)
        omega = omega * scale
    theta = pos[:, None] * omega[None, :]
    return torch.cos(theta), torch.sin(theta)

def rope(x, offset=0, base=10000.0, scale=None, tables=None):  #@save
    """Rotate feature pairs of x (..., num_steps, d) by position angles;
    tables from rope_tables take the place of offset, base, and scale."""
    if tables is None:
        tables = rope_tables(*x.shape[-2:], offset, base, scale, x.device)
    # Angles in fp32, tables in the dtype of x: bf16 queries stay bf16
    cos, sin = (u.to(x.dtype) for u in tables)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin,
                        x1 * sin + x2 * cos], -1).flatten(-2)
```

Shifting all positions by an arbitrary offset leaves RoPE scores identical up
to float32 rounding, whereas additive sinusoidal scores change by $O(1)$ due
to the content--position cross terms of [Eq. 10.4.3](#eq_pos-four-terms):

<a id="positional-information-rotary-position-embeddings-2" name="positional-information-rotary-position-embeddings-2"></a>

```python
T, d = 32, 64
q, k = torch.randn(T, d), torch.randn(T, d)

scores = lambda off: rope(q, off) @ rope(k, off).T / math.sqrt(d)
for off in (1, 17, 480):
    print(f'RoPE, all positions shifted by {off:>3}: max score change '
          f'{(scores(off) - scores(0)).abs().max():.1e}')

P = sinusoidal_encoding(600, d)
added = lambda off: (q + P[off:off+T]) @ (k + P[off:off+T]).T / math.sqrt(d)
print(f'additive sinusoidal, shifted by  17: max score change '
      f'{(added(17) - added(0)).abs().max():.1e}')
```

### Distance Penalties and No Encoding <a id="distance-penalties-and-no-encoding" name="distance-penalties-and-no-encoding"></a>

Two additional schemes leave token, query, and key vectors untouched:

* **ALiBi** (*Attention with Linear Biases*, (Press et al., 2022))
  subtracts a linear distance penalty directly from the causal attention
  scores in head $h \in \{1, \ldots, H\}$:

  $$
  \mathrm{score}_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}.
  $$

  <p align="right">(10.4.6)</p>

<a id="eq_alibi-def" name="eq_alibi-def"></a>

  The geometric slopes $m_h$ (e.g., $1/4, 1/16, 1/64, 1/256$ for $H = 4$)
  equip different heads with different recency horizons and require no fixed
  table size.
* **NoPE** (*No Positional Encoding*,
  (Kazemnejad et al., 2023)) adds no positional signal at
  all, relying solely on the causal mask (which exposes $i + 1$ keys at
  position $i$) to break permutation symmetry.

### Extrapolation Beyond the Training Length <a id="extrapolation-beyond-the-training-length" name="extrapolation-beyond-the-training-length"></a>

To compare how these five schemes perform in-distribution and when
extrapolating to longer contexts, we train at length $L = 128$ bytes and
evaluate perplexity at lengths $128$, $256$, and $512$.

#### The Language Model TinyCharLM <a id="subsec_tinycharlm" name="subsec_tinycharlm"></a>

`TinyCharLM` embeds 256 byte values into width $d = 128$, applies two causal
self-attention blocks ($H = 4$ heads of width $d_h = 32$, with no MLP or
normalization layers so position enters exclusively through `pos`), and
projects back to byte logits via tied embedding weights
(Press & Wolf, 2017).

<a id="positional-information-an-attention-only-language-model" name="positional-information-an-attention-only-language-model"></a>

```python
class TinyCharLM(nn.Module):  #@save
    """Attention-only language model."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=2,
                 pos='rope', max_len=512, bias=False):
        super().__init__()
        assert pos in ('learned', 'sinusoidal', 'rope', 'alibi', 'none')
        self.num_heads, self.pos = num_heads, pos
        self.token_emb = nn.Embedding(vocab_size, num_hiddens)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        if pos == 'learned':
            self.pos_emb = nn.Embedding(max_len, num_hiddens)
            nn.init.normal_(self.pos_emb.weight, std=0.02)
        if pos == 'sinusoidal':
            self.register_buffer('P', sinusoidal_encoding(max_len,
                                                          num_hiddens))
        if pos == 'rope':  # Base and per-pair angle factors of the rotation
            self.rope_base = 10000.0
            self.register_buffer('rope_scale',
                                 torch.ones(num_hiddens // num_heads // 2))
        self.blks = nn.ModuleList([nn.ModuleDict(dict(
            qkv=nn.Linear(num_hiddens, 3 * num_hiddens, bias=bias),
            proj=nn.Linear(num_hiddens, num_hiddens, bias=bias)))
            for _ in range(num_blks)])

    def stream(self, X, num_blks=None):
        """Residual stream after the first num_blks blocks (default: all),
        and the attention weights of those blocks."""
        H, maps = self.embed(X), []
        for blk in self.blks[:num_blks]:
            out, weights = self.attend(blk, H)
            H, maps = H + out, maps + [weights]
        return H, maps

    def forward(self, X):
        return F.linear(self.stream(X)[0], self.token_emb.weight)  # Tied

    def attention_weights(self, X):
        """Per-block attention maps, each (batch, num_heads, T, T)."""
        return self.stream(X)[1]
```

In `embed`, the sinusoidal table is scaled by $1/\sqrt{d}$ so its entries
match the scale of the $\mathcal{N}(0, 0.02^2)$ token embeddings without
altering the tied output logits:

<a id="positional-information-an-attention-only-language-model-1" name="positional-information-an-attention-only-language-model-1"></a>

```python
@d2l.add_to_class(TinyCharLM)  #@save
def embed(self, X):
    """Token embeddings plus the absolute position code, if any."""
    H = self.token_emb(X)
    if self.pos == 'learned':
        H = H + self.pos_emb(torch.arange(X.shape[1], device=X.device))
    if self.pos == 'sinusoidal':  # Table scaled to the token embeddings
        H = H + self.P[:X.shape[1]] / math.sqrt(H.shape[-1])
    return H
```

In `attend`, RoPE rotates queries and keys, whereas ALiBi adds the distance
bias $-m_h(i - j)$ to the pre-softmax scores:

<a id="positional-information-an-attention-only-language-model-2" name="positional-information-an-attention-only-language-model-2"></a>

```python
@d2l.add_to_class(TinyCharLM)  #@save
def alibi(self, T, device):
    """ALiBi bias -m_h (i - j) of every head, (num_heads, T, T)."""
    h = torch.arange(1, self.num_heads + 1, device=device)
    slopes = 2.0 ** (-8.0 * h / self.num_heads)
    pos = torch.arange(T, device=device, dtype=torch.float32)
    return slopes[:, None, None] * (pos[None, :] - pos[:, None])

@d2l.add_to_class(TinyCharLM)  #@save
def attend(self, blk, H):
    """Output of attention block blk on the stream H, and its weights."""
    B, T, D = H.shape
    q, k, v = blk['qkv'](H).chunk(3, -1)
    q, k, v = (u.reshape(B, T, self.num_heads, -1).transpose(1, 2)
               for u in (q, k, v))
    if self.pos == 'rope':
        q = rope(q, base=self.rope_base, scale=self.rope_scale)
        k = rope(k, base=self.rope_base, scale=self.rope_scale)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if self.pos == 'alibi':
        scores = scores + self.alibi(T, H.device)
    weights = d2l.masked_softmax(scores, d2l.causal_mask(T, device=H.device))
    out = (weights @ v).transpose(1, 2).reshape(B, T, D)
    return blk['proj'](out), weights
```

#### The Experiment <a id="subsec_pos-experiment" name="subsec_pos-experiment"></a>

We train three seeds of each scheme for $3{,}000$ AdamW steps on 128-byte
windows of `d2l.WikiText103` ([The Language Model TinyLM](15_chapter_optimization.md#subsec_tinylm)).

<a id="positional-information-the-experiment-1" name="positional-information-the-experiment-1"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=128)
schemes = ('learned', 'sinusoidal', 'rope', 'alibi', 'none')

def train_tiny(**kwargs):
    """A TinyCharLM after 3000 steps, and its final training loss."""
    model = TinyCharLM(len(data.vocab), **kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                  weight_decay=0.0)
    return model, d2l.final_loss(d2l.train_steps(model, data, optimizer,
                                                 3000))

runs = {}  # Three independently initialized models per scheme
for pos in schemes:
    trained = [train_tiny(pos=pos) for _ in range(3)]
    runs[pos] = [model for model, _ in trained]
    print(f'{pos:>10}: final training loss '
          + ', '.join(f'{loss:.2f}' for _, loss in trained))
models = {pos: ms[0] for pos, ms in runs.items()}  # The first run of each
```

We evaluate validation perplexity on identical validation bytes regrouped
into windows of $n \in \{128, 256, 512\}$, alongside a closed-form byte-bigram
baseline.

<a id="positional-information-the-experiment-3" name="positional-information-the-experiment-3"></a>

```python
train_len, batch = data.num_steps, 16
contexts = (train_len, 2 * train_len, 4 * train_len)
block = batch * max(contexts)  # Whole minibatches at every context
num_bytes = (len(data.val) - 1) // block * block
X, Y = data.windows(data.val, range(0, num_bytes, train_len))
eval_sets = {}
for n in contexts:  # The same bytes, regrouped into windows of n
    Xn, Yn = X.reshape(-1, n), Y.reshape(-1, n)
    eval_sets[n] = [(Xn[i:i + batch], Yn[i:i + batch])
                    for i in range(0, len(Xn), batch)]

def perplexities(model):
    return [d2l.lm_perplexity(model, eval_sets[n]) for n in contexts]

def mean_range(values):
    """Mean and (min-max) of the runs, one column of the table."""
    return f'{np.mean(values):5.1f} ({min(values):.1f}-{max(values):.1f})'

ppls = {pos: [perplexities(model) for model in ms] for pos, ms in runs.items()}
print(f'{num_bytes:,} validation bytes, mean (min-max) of three runs')
print(f'{"context":>10}: ' + ''.join(f'{n:>18}' for n in contexts))
for pos in schemes:  # zip(*...) turns runs x contexts into contexts x runs
    print(f'{pos:>10}: '
          + ''.join(f'{mean_range(col):>18}' for col in zip(*ppls[pos])))
```

To anchor these numbers, we compute the exact byte-level bigram perplexity on the same validation windows from Laplace-smoothed empirical transition counts over the training corpus:

<a id="positional-information-byte-bigram-baseline" name="positional-information-byte-bigram-baseline"></a>

```python
V = len(data.vocab)
counts = np.ones((V, V))  # Byte pair counts, plus one for unseen pairs
for s in range(0, len(data.train) - 1, 10**7):  # Chunks of 10^7 bytes
    a = data.train[s:s + 10**7 + 1].astype(np.int64)
    counts += np.bincount(a[:-1] * V + a[1:], minlength=V * V).reshape(V, V)
bigram = counts / counts.sum(1, keepdims=True)  # P(next byte | this byte)
x, y = np.asarray(X).reshape(-1), np.asarray(Y).reshape(-1)
print(f'byte bigram: perplexity {np.exp(-np.log(bigram[x, y]).mean()):.1f}')
```

At the training length ($n = 128$), RoPE achieves the lowest perplexity
($7.3$), ahead of learned ($9.6$), sinusoidal ($9.7$--$9.8$), and ALiBi ($9.9$--$10.0$), all
of which improve on the byte-bigram baseline ($11.6$); NoPE remains at the
bigram level in this small two-block model.

At $n = 512$, the three schemes whose representations encounter out-of-range
values degrade sharply: learned embeddings hit untrained rows ($128$--$511$),
sinusoidal slow columns take unseen values, and RoPE's low-frequency pairs
rotate to angles never seen during training. ALiBi's perplexity remains flat
at $9.9$. To see why, we measure the fraction of attention weight that ALiBi's
four heads place on keys at distance $\ge 128$, and compare against
masking out all keys at distance $\ge 128$:

<a id="positional-information-alibi-weight-beyond-the-window" name="positional-information-alibi-weight-beyond-the-window"></a>

```python
alibi_model, T = models['alibi'], max(contexts)
device = next(alibi_model.parameters()).device
X_eval = eval_sets[T][0][0].to(device)  # 16 windows of 512 bytes
i = torch.arange(T, device=device)
far = i[:, None] - i[None, :] >= train_len  # Offsets never trained on

def far_weight(weights):
    """Per head: mean weight on far keys, over queries from train_len on."""
    return (weights * far).sum(-1)[..., train_len:].mean((0, -1)).tolist()

with torch.inference_mode():
    maps = alibi_model.attention_weights(X_eval)
    bias_only = d2l.masked_softmax(alibi_model.alibi(T, device)[None],
                                   d2l.causal_mask(T, device=device))
print(f'{"head":>10}: ' + ''.join(f'{h:>9}' for h in range(1, 5)))
for name, weights in [('bias alone', bias_only)] + [
        (f'block {b}', w) for b, w in enumerate(maps, 1)]:
    print(f'{name:>10}: ' + ''.join(f'{w:9.3f}' for w in far_weight(weights)))
```

We confirm this directly with `WindowedALiBi`, which copies the trained ALiBi weights and hard-masks all keys at distance $\ge 128$ (`window=train_len`) when evaluating at length $T = 512$:

<a id="positional-information-alibi-without-far-keys" name="positional-information-alibi-without-far-keys"></a>

```python
class WindowedALiBi(TinyCharLM):
    """ALiBi whose queries see only the window most recent keys."""
    def __init__(self, *args, window, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = window

    def alibi(self, T, device):
        i = torch.arange(T, device=device)
        return super().alibi(T, device).masked_fill(
            i[:, None] - i[None, :] >= self.window, -math.inf)

full, windowed = [], []
for model in runs['alibi']:
    model_w = WindowedALiBi(len(data.vocab), pos='alibi',
                            window=train_len).to(device)
    model_w.load_state_dict(model.state_dict())  # Same trained weights
    full.append(d2l.lm_perplexity(model, eval_sets[T]))
    windowed.append(d2l.lm_perplexity(model_w, eval_sets[T]))
for name, ppl in ('all keys', full), (f'keys < {train_len} back', windowed):
    print(f'{name:>16}: perplexity at {T} {mean_range(ppl)}')
```

Removing all keys at distance $\ge 128$ leaves ALiBi's perplexity unchanged:
its steep heads already ignore distant keys, and its gentle heads compute a
broad recency-weighted average that gains nothing from bytes beyond 128. Thus
a flat extrapolation curve indicates that a scheme avoids breaking on distant
keys, not necessarily that it extracts long-range information from them.

#### Extending a Trained Model's Context <a id="subsec_pos-context-extension" name="subsec_pos-context-extension"></a>

Why does RoPE break beyond the training length $L = 128$, and how can we
repair it? For head width $d_h = 32$, the $16$ coordinate pairs have periods
$2\pi / \omega_m = 2\pi \cdot 10000^{m/16}$. The first $6$ *fast* pairs have
periods $\le 112 < 128$ and already complete full rotations within the
training window; the remaining $10$ *slow* pairs have periods from $199$ to
$35{,}000$ and rotate into unseen angular regions at $n = 512$.

*Position interpolation* (Chen et al., 2023) scales all angles by
$128 / 512 = 1/4$ to map the new context range back into the trained interval
$[0, 128)$. However, scaling the fast pairs without fine-tuning destroys the
local phase differences used to distinguish neighboring bytes. Leaving the
fast pairs untouched and scaling *only* the slow pairs—the core idea behind
*YaRN* (Peng et al., 2024) and *NTK-aware scaling* (which
increases the base $b \mapsto b\, s^{d_h/(d_h - 2)}$)—recovers most of the
extrapolation perplexity at zero training cost:

<a id="positional-information-extending-a-trained-model-s-context" name="positional-information-extending-a-trained-model-s-context"></a>

```python
rope_model = models['rope']
d_head = 2 * rope_model.rope_scale.numel()
periods = (2 * math.pi
           * rope_model.rope_base ** (torch.arange(0, d_head, 2) / d_head))
slow = periods > train_len
print(f'{int(slow.sum())} of {d_head // 2} pairs have periods above '
      f'{train_len}')
ones = torch.ones(d_head // 2)
shrink = train_len / max(contexts)  # Longest context into the trained one
factors = {'unscaled': ones, 'all pairs': ones * shrink,
           'slow pairs': torch.where(slow, ones * shrink, ones)}
print(f'{"context":>10}: ' + ''.join(f'{n:>18}' for n in contexts))
for name, factor in factors.items():  # Each of the three trained RoPE runs
    ppl = []
    for rope_model in runs['rope']:
        rope_model.rope_scale.copy_(factor)
        ppl.append(perplexities(rope_model))
        rope_model.rope_scale.copy_(ones)
    print(f'{name:>10}: ' + ''.join(f'{mean_range(col):>18}'
                                    for col in zip(*ppl)))
```

Rescaling only the slow pairs cuts length-512 perplexity from about $27$ down to
about $9$ without updating a single weight, and a brief fine-tune at the target
length eliminates the remaining gap (Exercise
[Position interpolation](#ex_positional-information-position-interpolation)).

### Summary <a id="summary-4" name="summary-4"></a>

Unmasked self-attention is permutation equivariant, satisfying $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$ for every token permutation $\boldsymbol{\Pi}$. Additive position embeddings (learned or sinusoidal) break this symmetry at the input, but introduce content–position cross terms tied to absolute indices and degrade beyond the training length. Requiring attention scores to depend solely on the relative offset $j - i$ forces orthogonal planar rotations on queries and keys (*RoPE*), whereas *ALiBi* subtracts a per-head linear distance penalty $-m_h(i - j)$. Beyond the training window, RoPE degrades specifically in low-frequency coordinate pairs whose wavelengths exceed the training length, and selectively interpolating those slow pairs while leaving high-frequency pairs intact restores long-context performance.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_positional-information-distinct-positions-distinct-codes" name="ex_positional-information-distinct-positions-distinct-codes"></a>**Distinct positions, distinct codes.** Let $\mathbf{p}_i$ be row $i$ of
   the sinusoidal table [Eq. 10.4.1](#eq_sinusoidal-def) of width $d$, with the
   frequencies $\omega_m = 1/10000^{2m/d}$.
    1. Show that
       $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m),$$
       derive $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|^2$ from it, and
       conclude that both quantities depend on the offset $\delta$ alone.
    1. Conclude that $\mathbf{p}_i = \mathbf{p}_{i'}$ only if
       $(i - i')\,\omega_m$ is a multiple of $2\pi$ for every $m$, and that
       no two distinct integer positions share a row, whatever the value of
       `max_len`.
    1. The fastest pair has period $2\pi$, so it nearly repeats at integer
       offsets close to multiples of $2\pi$. Find the offset $\delta < 512$
       at which its angle comes closest to a multiple of $2\pi$, and give
       the residual angle. For $d = 32$, compare
       $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|$ at this offset with its
       value at $\delta = 1$, say which pairs keep the two positions of the
       near repeat apart, and relate the answer to the binary counting
       of [Sinusoidal Encodings](#subsec_pos-sinusoidal).

1. <a id="ex_positional-information-additive-codes" name="ex_positional-information-additive-codes"></a>**Additive codes in the score.** With the additive encoding of
   [Sinusoidal Encodings](#subsec_pos-sinusoidal), a first-layer head scores the inputs at
   positions $i$ and $j$ by the four terms of [Eq. 10.4.3](#eq_pos-four-terms),
   with $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$.
    1. Let $\mathbf{J}$ be the rotation of the plane by $\pi/2$. Using
       [Eq. 10.4.2](#eq_sinusoidal-rotation), show that the position--position
       term $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ depends only on
       $j - i$ when $\mathbf{A}$ is block diagonal with $2 \times 2$ blocks
       $a_m \mathbf{I} + b_m \mathbf{J}$, one per frequency pair. Exercise [Distinct positions, distinct codes](#ex_positional-information-distinct-positions-distinct-codes)
       treats $\mathbf{A} = \mathbf{I}$. Then show that a single nonzero
       entry of $\mathbf{A}$ that couples two different frequency pairs
       destroys this property.
    1. Determine when the content--position term
       $\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j$ is unchanged for every
       shift of $j$. Use the answer to explain the score change of the
       additive encoding in the shift test of [Rotary Position Embeddings](#subsec_pos-rope),
       and why RoPE has no content--position term.

1. <a id="ex_positional-information-where-extrapolation-fails" name="ex_positional-information-where-extrapolation-fails"></a>[code] **Where extrapolation fails.** The perplexities of
   [The Experiment](#subsec_pos-experiment) at context 512 average the loss over all
   positions of each sequence.
    1. Check numerically that in each of the five models the logits at
       positions 0 to 127 of a length-512 sequence agree, up to
       floating-point round-off, with those computed from its first 128
       tokens alone. Which two properties of `TinyCharLM` guarantee this
       for every scheme?
    1. Compute the validation loss at every position of the length-512
       sequences for the five models, average it over windows of 16
       positions, and plot it against position. For each scheme, where does
       the curve leave the level it holds below position 128, and does the
       loss jump at position 128 or grow gradually?
    1. Restrict every query of `models['rope']` to the 128 most recent
       keys, itself included, by adding a band constraint to the causal
       mask in a subclass that overrides `attend`, copy the trained
       weights into it, and repeat the measurement. Compare the windowed
       curve beyond position 128 with the unwindowed curve below it. Do
       offsets beyond 127 account for the degradation of RoPE at context
       512?

1. **Biases that keep the symmetry.** ● Suppose that a fixed matrix
   $\mathbf{B} \in \mathbb{R}^{n \times n}$ is added to the score matrix
   $\mathbf{S}$ of the proof before the softmax, so that the self-attention
   layer ([Section 10.3](#sec_multihead-attention)) computes
   $\mathrm{softmax}(\mathbf{S} + \mathbf{B})\, \mathbf{X}\mathbf{W}_v$.
    1. Show that the proposition still holds for every permutation matrix
       $\boldsymbol{\Pi}$ with $\boldsymbol{\Pi}^\top \mathbf{B}
       \boldsymbol{\Pi} = \mathbf{B}$.
    1. Find all matrices $\mathbf{B}$ that satisfy this condition for every
       permutation, and describe how each of them changes the attention
       weights.
    1. Without the causal mask, the ALiBi bias of [Eq. 10.4.6](#eq_alibi-def)
       extends symmetrically to $B_{ij} = -m_h\,|i - j|$. Determine the
       permutations that preserve this matrix, and state what the result
       implies for an unmasked layer that receives this bias and no other
       positional signal. Explain why the causal ALiBi of
       [Eq. 10.4.6](#eq_alibi-def) does not share this symmetry.

1. <a id="ex_positional-information-offset-preference-rope" name="ex_positional-information-offset-preference-rope"></a>**Offset preference in RoPE.** ● Split a query $\mathbf{q}$ and a key
   $\mathbf{k}$ into the $d_h/2$ two-dimensional pairs $\mathbf{q}^{(m)},
   \mathbf{k}^{(m)} \in \mathbb{R}^2$ on which [Eq. 10.4.5](#eq_rope-def) acts,
   and let $\delta = j - i$ be the offset of the key position $j$ from the
   query position $i$.
    1. Show that the RoPE score [Eq. 10.4.4](#eq_rope-goal) equals
       $$\sum_{m=0}^{d_h/2-1} \|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\| \cos(\delta\,\omega_m - \psi_m),$$
       where $\psi_m$ is the angle from $\mathbf{k}^{(m)}$ to
       $\mathbf{q}^{(m)}$ (the $\varphi$ of [Figure: Rotary embeddings rotate each two-dimensional feature pair of the…](#fig_rope-rotation)
       with the opposite sign).
    1. Choose the angles $\psi_m$ so that every pair contributes its
       maximum at the offset $\delta = -1$, the previous token. With all
       products $\|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\|$ equal to $c$,
       show that the score, as a function of $\delta$, is $c$ times a
       shifted copy of the dot product $\mathbf{p}_i^\top
       \mathbf{p}_{i+\delta}$ of Exercise [Distinct positions, distinct codes](#ex_positional-information-distinct-positions-distinct-codes) for a sinusoidal table of width
       $d_h$.
    1. Take $d_h = 32$ and the query at position 127, which attends to the
       offsets $\delta = -127, \ldots, 0$. Let the attention logits equal
       these scores, with the factor $1/\sqrt{d_h}$ absorbed into $c$. Find
       the $c$ at which the offset $-1$ receives half of the softmax
       weight, and identify the offsets that compete most with it. Which
       pairs set the gap between the score at $-1$ and the scores at its
       neighbors?

1. <a id="ex_positional-information-position-interpolation" name="ex_positional-information-position-interpolation"></a>[extended] **Position interpolation.** ● The last cell of
   [Extending a Trained Model's Context](#subsec_pos-context-extension) rescales the angles of the
   trained RoPE models without any training. This problem explains its
   result, adds the base change of NTK-aware scaling, and completes the
   recipe with a fine-tune.
    1. Show that a pair that completes a full rotation within the training
       offsets 0 to 127 has already met, to within $\omega_m/2$ modulo
       $2\pi$, every angle that a longer offset produces. Compute the gap
       of Exercise [Offset preference in RoPE](#ex_positional-information-offset-preference-rope)
       between the score at offset $-1$ and the scores at its neighbors for
       $d_h = 32$, before the rescaling, after the uniform rescaling by
       $128/512$, and after the rescaling of only the pairs whose period
       exceeds 128 positions. Relate the result to the perplexities at
       context 128 in the cell.
    1. Show that the base $b' = b\, s^{d_h/(d_h-2)}$ leaves $\omega_0$
       unchanged and divides $\omega_{d_h/2-1}$ by $s$. Set `rope_base` of
       `models['rope']` to this base for $s = 4$, evaluate at 128, 256,
       and 512 without training, and compare with the two rescalings of
       the cell.
    1. Fine-tune for a few hundred steps at context 512, on
       `d2l.WikiText103(batch_size=16, num_steps=512)`, with each of the two
       rescalings of the cell, each starting from a copy of the trained
       `models['rope']`. Re-evaluate at 128, 256, and 512, and compare with
       the unscaled model and with the ALiBi model of the experiment in
       [The Experiment](#subsec_pos-experiment) at the same lengths.

[Discussions](https://d2l.discourse.group/t/36771)

## The Cost of Attention <a id="sec_attention-at-scale" name="sec_attention-at-scale"></a>

Long-context language models process tens or hundreds of thousands of tokens
in a single pass. Because dense self-attention evaluates a score for every
pair of positions, both its arithmetic and its naive memory footprint grow
quadratically with sequence length $n$. At $n = 8{,}192$, a single head
evaluates $6.7 \times 10^7$ query--key pairs (256 MiB in float32).

For several years, $O(n^2)$ memory was widely assumed to be an unavoidable
cost of exact attention. Then Rabe & Staats (2021) demonstrated—building
on the *online softmax* algorithm of Milakov & Gimelshein (2018)—that
exact attention never requires materializing the $n \times n$ score matrix,
and *FlashAttention* (Dao et al., 2022) turned tiled online softmax
into an IO-aware GPU kernel that is both faster than naive attention and
linear in memory.

This section counts the FLOPs and memory of dense attention, benchmarks them
on a GPU, derives blockwise online softmax, and compares a chunked
implementation and fused FlashAttention kernels against naive matrix
materialization.

<a id="attention-at-scale-the-cost-of-attention" name="attention-at-scale-the-cost-of-attention"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="attention-at-scale-the-cost-of-attention-1" name="attention-at-scale-the-cost-of-attention-1"></a>

```python
from torch.nn.attention import SDPBackend, sdpa_kernel
```

### Quadratic Time and Memory <a id="quadratic-time-and-memory" name="quadratic-time-and-memory"></a>

#### Counting FLOPs <a id="counting-flops" name="counting-flops"></a>

For a multi-head self-attention layer of width $d$ with $H$ heads of width
$d_h = d/H$ over $n$ tokens, the multi-head complexity count
([Section 10.3](#sec_multihead-attention)) together with the
row-wise softmax gives

$$
\underbrace{8 n d^2}_{\textrm{projections}} \;+\;
\underbrace{4 n^2 d}_{\textrm{scores and mixing}} \;+\; O(Hn^2)
\quad \textrm{FLOPs}.
$$

<p align="right">(10.5.1)</p>

<a id="eq_attn-layer-flops" name="eq_attn-layer-flops"></a>

The quadratic $4n^2 d$ term ($2n^2 d_h$ for $\mathbf{Q}\mathbf{K}^\top$ and
$2n^2 d_h$ for $\mathbf{A}\mathbf{V}$ across $H$ heads) overtakes the linear
$8nd^2$ projection term once $n > 2d$. For GPT-2 small ($d = 768$, $n =
1{,}024$), projections still dominate; for a model with $d = 4{,}096$ at
$n = 131{,}072$, $n / (2d) = 16$, so scoring and mixing require $16\times$ as
many FLOPs as the attention projections (and roughly $5\times$ as many as the
entire transformer block once the feed-forward network of
[Chapter 11](17_chapter_transformers.md#chap_transformers) is included, which moves the block crossover to
$n \approx 6d$).

#### Counting Memory <a id="subsec_attn-counting-memory" name="subsec_attn-counting-memory"></a>

At long contexts, memory often becomes the bottleneck before arithmetic. A
naive implementation materializes both the $n \times n$ score matrix and its
$n \times n$ softmax weight matrix, consuming $8n^2$ bytes per head and
sequence in float32 (versus $O(nd)$ for projections). For one head of width
$d_h = 64$ at $n = 8{,}192$, $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ occupy just
6 MiB together while the two $n \times n$ buffers consume 512 MiB; at $n =
131{,}072$, a single float32 attention matrix would require 64 GiB. During
training, saving attention weights across all 12 layers and 12 heads of GPT-2
small at $n = 8{,}192$ would require $144 \times 256\textrm{ MiB} = 36\textrm{
GiB}$ per sequence.

We verify the $8n^2$-byte scratch footprint on one float32 head ($d_h = 64$)
using `d2l.peak_memory` ([Section 5.7](10_chapter_builders-guide.md#sec_use_gpu)):

<a id="attention-at-scale-counting-memory-1" name="attention-at-scale-counting-memory-1"></a>

```python
def attention(Q, K, V):
    """softmax(Q K^T / sqrt(d_h)) V through the full score matrix."""
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1])
    return torch.softmax(scores, dim=-1) @ V
```

Evaluating `d2l.peak_memory(attention, Q, Q, Q)` across sequence lengths $n \in \{2048, 4096, 8192, 16384\}$ confirms that each doubling of $n$ quadruples the temporary memory allocation right in line with $8n^2$ bytes:

<a id="attention-at-scale-counting-memory-3" name="attention-at-scale-counting-memory-3"></a>

```python
d_h = 64
for n in [2048, 4096, 8192, 16384]:
    Q = torch.randn(n, d_h, device=d2l.try_gpu())
    mem = d2l.peak_memory(attention, Q, Q, Q)  # Allocator high-water mark
    print(f'n = {n:5d}: measured {mem/2**20:7.1f}'
          f' MiB, predicted 8n^2 B = {8*n*n/2**20:7.1f} MiB')
```

#### Measuring Time <a id="measuring-time" name="measuring-time"></a>

Timing the same forward pass with `d2l.Benchmark` ([Section 5.7](10_chapter_builders-guide.md#sec_use_gpu))
confirms the quadratic runtime growth once $n$ is large enough to amortize
kernel launch latency ($n \ge 8{,}192$):

<a id="attention-at-scale-counting-memory-2" name="attention-at-scale-counting-memory-2"></a>

```python
for n in [2048, 4096, 8192, 16384]:
    Q = torch.randn(n, d_h, device=d2l.try_gpu())
    print(d2l.Benchmark(lambda: attention(Q, Q, Q), desc=f'n = {n:5d}'))
```

### Exact Attention Without the Matrix <a id="exact-attention-without-the-matrix" name="exact-attention-without-the-matrix"></a>

#### Blockwise Online Softmax <a id="blockwise-online-softmax" name="blockwise-online-softmax"></a>

At first glance, the softmax denominator $\sum_{j'} \exp(a_{j'})$ and the
numerical-stability row maximum $\max_{j'} a_{j'}$
([A Stable Cross-Entropy Loss](08_chapter_linear-classification.md#subsec_softmax-implementation-revisited)) appear to require all $n$
scores before any value can be weighted. *Online softmax*
(Milakov & Gimelshein, 2018) avoids this two-pass requirement by
processing keys in blocks of size $c$ and maintaining three running statistics
per query: the running maximum score $m$, the running denominator sum $s =
\sum_j e^{a_j - m}$, and the unnormalized output accumulator $\mathbf{o} =
\sum_j e^{a_j - m} \mathbf{v}_j$.

When a new block of scores $\{a_j\}$ and values $\{\mathbf{v}_j\}$ arrives,
updating the running maximum to $m' = \max(m, \max_j a_j)$ requires rescaling
the previously accumulated sum $s$ and output $\mathbf{o}$ by $e^{m - m'}$:

$$
\begin{aligned}
m' &= \max\big(m, \max_j a_j\big), \\
s' &= s\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}, \\
\mathbf{o}' &= \mathbf{o}\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}\, \mathbf{v}_j.
\end{aligned}
$$

<p align="right">(10.5.2)</p>

<a id="eq_online-softmax" name="eq_online-softmax"></a>

For example, if block 1 has scores $(1, 3)$, then $m = 3$ and $s = e^{-2} +
e^0 \approx 1.135$. If block 2 has scores $(5, 2)$, the new maximum is $m' =
5$, so the block-1 sum is rescaled by $e^{3 - 5} = e^{-2}$ and incremented by
$e^{5 - 5} + e^{2 - 5}$, yielding $s' = e^{-4} + e^{-2} + e^0 + e^{-3}
\approx 1.203$—identical to the standard softmax denominator computed with
the global maximum $5$ known in advance. After the final block,
$\mathbf{o} / s$ equals $\mathrm{softmax}(\mathbf{a})\mathbf{V}$ up to
floating-point round-off, while holding only one $n \times c$ score stripe in
memory at a time ([Figure: Online softmax processes the score matrix one key block at a time](#fig_online-softmax), (Rabe & Staats, 2021)).

![Online softmax processes the score matrix one key block at a time. Of the scores, only the current $n \times c$ stripe is in memory, next to the running maxima, sums and outputs $\mathbf{m}, \mathbf{s}, \mathbf{O}$ of all queries; the full $n \times n$ matrix is never stored.](img/mdl-attention-online-softmax.svg)

<a id="fig_online-softmax" name="fig_online-softmax"></a>

#### A Chunked Implementation <a id="subsec_attn-chunked" name="subsec_attn-chunked"></a>

We compare full-matrix `causal_attention` against `chunked_attention`, which
steps through key--value blocks of width `chunk_size=512` using
[Eq. 10.5.2](#eq_online-softmax) (initializing $m$ and masking future positions with
`finfo(dtype).min` to avoid $-\infty - (-\infty) = \mathrm{NaN}$ when an
entire block is causally masked; see Exercise
[The running maximum](#ex_attention-at-scale-running-maximum)d).

<a id="attention-at-scale-a-chunked-implementation-1" name="attention-at-scale-a-chunked-implementation-1"></a>

```python
def causal_attention(Q, K, V):
    """Reference: causal attention with the full score matrix."""
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1])
    mask = d2l.causal_mask(Q.shape[-2], device=Q.device)
    scores.masked_fill_(~mask, torch.finfo(Q.dtype).min)
    return torch.softmax(scores, dim=-1) @ V

def chunked_attention(Q, K, V, chunk_size=512):
    """Exact causal attention, one n-by-chunk_size block at a time."""
    n, d_h = Q.shape
    m = torch.full((n, 1), torch.finfo(Q.dtype).min, device=Q.device)
    s = torch.zeros(n, 1, device=Q.device)
    O = torch.zeros(n, V.shape[-1], device=Q.device)
    pos_q = torch.arange(n, device=Q.device)[:, None]
    for start in range(0, n, chunk_size):
        Kc, Vc = K[start:start + chunk_size], V[start:start + chunk_size]
        pos_k = torch.arange(start, start + Kc.shape[0], device=Q.device)
        scores = Q @ Kc.T / math.sqrt(d_h)
        scores.masked_fill_(pos_k[None, :] > pos_q, torch.finfo(Q.dtype).min)
        m_new = torch.maximum(m, scores.max(dim=-1, keepdim=True).values)
        scale = torch.exp(m - m_new)                  # Rescale the past
        P = torch.exp(scores - m_new)
        s = s * scale + P.sum(dim=-1, keepdim=True)
        O = O * scale + P @ Vc
        m = m_new
    return O / s
```

`chunked_attention` matches `causal_attention` to float32 precision ($\sim
10^{-6}$) while reducing peak memory from $O(n^2)$ to $O(nc)$:

<a id="attention-at-scale-a-chunked-implementation-2" name="attention-at-scale-a-chunked-implementation-2"></a>

```python
n, d_h = 2048, 64
Q, K, V = (torch.randn(n, d_h, device=d2l.try_gpu()) for _ in range(3))
err = (chunked_attention(Q, K, V) - causal_attention(Q, K, V)).abs().max()
print(f'maximum deviation: {float(err):.2e}')
```

Comparing `d2l.peak_memory` across $n \in \{2048, 4096, 8192, 16384\}$ verifies that `chunked_attention` replaces the quadratic $O(n^2)$ memory curve of `causal_attention` with linear $O(nc)$ scaling:

<a id="attention-at-scale-a-chunked-implementation-3" name="attention-at-scale-a-chunked-implementation-3"></a>

```python
lengths, mems = [2048, 4096, 8192, 16384], [[], []]
for n in lengths:
    Q = torch.randn(n, d_h, device=d2l.try_gpu())
    mems[0].append(d2l.peak_memory(causal_attention, Q, Q, Q) / 2**20)
    mems[1].append(d2l.peak_memory(chunked_attention, Q, Q, Q) / 2**20)
print(f'n = {n:,}: full matrix {mems[0][-1]:6.1f} MiB, '
      f'chunked {mems[1][-1]:6.1f} MiB')
d2l.plot(lengths, mems, 'sequence length n', 'peak memory (MiB)',
         legend=['full matrix', 'chunked'], xscale='log', yscale='log')
```

#### Memory Traffic and Fused Kernels <a id="memory-traffic-and-fused-kernels" name="memory-traffic-and-fused-kernels"></a>

A GPU's compute units execute matrix arithmetic orders of magnitude faster
than its off-chip device memory can transfer data (e.g., on an RTX 4090,
$\sim 165$ TFLOP/s in float16 versus $\sim 1$ TB/s of memory bandwidth; see
[Chapter 13](19_chapter_computational-performance.md#chap_performance)). Data-center cards build this memory from
high-bandwidth memory (HBM) and the RTX 4090 from GDDR6X. We follow the
FlashAttention paper and write HBM for the device memory of either kind.
Naive attention is *memory-bandwidth bound*:
it writes the $n \times n$ score matrix to HBM, reads it back for softmax,
writes the $n \times n$ weights to HBM, and reads them again to multiply by
$\mathbf{V}$—moving $4n^2$ floats across HBM with low arithmetic intensity
(Exercises [Arithmetic intensity of attention](#ex_attention-at-scale-arithmetic-intensity) and
[Exercise: Traffic of a tiled schedule](#ex_attention-at-scale-tiled-traffic)). Because a Python loop like
`chunked_attention` still launches separate GPU kernels that read and write
every $n \times c$ stripe to HBM, it reduces peak memory allocation without
reducing total HBM traffic.

*FlashAttention* (Dao et al., 2022) tiles both queries and keys so
that each score block and its running statistics $(m, s, \mathbf{o})$ reside
entirely in fast on-chip SRAM throughout the loop, never touching HBM. For
the backward pass, instead of saving $n \times n$ attention weights, the
forward pass stores only the scalar log-normalizer $\ell = m + \log s$ per
query ($O(n)$ memory) and recomputes the score tiles on chip during
backpropagation.

We benchmark the framework-provided fused FlashAttention kernel
against `causal_attention` on $B = 2$
sequences, $H = 8$ heads, $d_h = 64$, and $n = 8{,}192$ in float16. Including
an unmasked fused run separates the $O(n^2)$ HBM-traffic speedup from the
$\sim 1.5\times$ speedup of skipping upper-triangular causal tiles:

The fused kernel is `F.scaled_dot_product_attention`.

<a id="attention-at-scale-the-bottleneck-is-memory-traffic" name="attention-at-scale-the-bottleneck-is-memory-traffic"></a>

```python
def fused_attention(Q, K, V, is_causal=True):
    """Attention in PyTorch's fused FlashAttention kernel."""
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(Q, K, V, is_causal=is_causal)

B, H, n = 2, 8, 8192
X = torch.randn(B, H, n, d_h, device=d2l.try_gpu(), dtype=torch.float16)
# The unmasked kernel computes every tile: it shows what skipping saves
for name, f in [('naive', causal_attention), ('fused', fused_attention),
                ('fused, no mask',
                 lambda Q, K, V: fused_attention(Q, K, V, is_causal=False))]:
    t = d2l.Benchmark(lambda: f(X, X, X)).time
    mem = d2l.peak_memory(f, X, X, X)
    print(f'{name:>14}: {t*1e3:6.2f} ms, peak memory {mem/2**20:7.1f} MiB')
```

The fused kernel reduces temporary memory from $\sim 4$ GiB ($16 \cdot 4n^2$
bytes) to a small multiple of the 16 MiB output and runs several times faster
close to the GPU's peak matrix throughput. Even with fused kernels, however,
exact attention still performs $\Theta(n^2 d)$ arithmetic operations;
achieving linear time complexity requires changing the attention mechanism
itself ([Section 10.6](#sec_windowed-linear-attention)).

### Summary <a id="summary-5" name="summary-5"></a>

Dense self-attention requires $8nd^2 + 4n^2d$ FLOPs per layer, so its quadratic score-and-mix work overtakes the linear projections once $n > 2d$. Worse still, materializing the $n \times n$ score and weight matrices allocates $8n^2$ bytes per head in float32 and renders naive attention memory-bandwidth bound on modern GPUs. Online softmax eliminates both $n \times n$ buffers without approximation by processing keys in blocks and maintaining a running maximum $m$, normalizer $s$, and value accumulator $\mathbf{o}$ whose partial sums rescale by $e^{m - m'}$ whenever $m$ increases. FlashAttention fuses this tiled recurrence inside fast on-chip SRAM, reducing off-chip memory to $O(n)$ and achieving multi-fold wall-clock speedups while preserving exact attention and its $\Theta(n^2 d)$ arithmetic count.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **Online softmax by hand.** One query meets four keys in two blocks of
   two. Its scores are $(0, 2)$ in the first block and $(1, 3)$ in the
   second, and the values are the numbers $1, 2$ in the first block and
   $3, 4$ in the second.
    1. Apply [Eq. 10.5.2](#eq_online-softmax) block by block, starting from
       $m = -\infty$, $s = 0$ and $o = 0$. Record $m$, $s$ and $o$ after
       each block, and divide to obtain the output.
    1. Compute the four softmax weights directly, and check that they give
       the same output.
    1. After the last block, form $\ell = m + \log s$ and recompute each of
       the four weights as $e^{a_j - \ell}$ from its score alone. Check that
       they agree with the weights of the previous part and sum to one, and
       explain why a fused kernel's backward pass can keep $\ell$ instead of
       $m$ and $s$.

1. <a id="ex_attention-at-scale-running-maximum" name="ex_attention-at-scale-running-maximum"></a>[code] **The running maximum.** Remove the running maximum from
   `chunked_attention`, so that the state accumulates plain sums of
   $e^{a_j}$. Run the result with $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$
   and the state $s$, $\mathbf{O}$ in float16, on queries scaled up by a
   factor of $10$.
    1. Before running, compute the largest exponent $x$ for which $e^x$ is
       finite in float16, and estimate the fraction of scaled scores that
       exceed it when queries and keys of width $64$ have independent
       standard normal entries.
    1. Run the modified function, and report at which operation the first
       infinite or undefined value appears.
    1. Explain why carrying $m$ bounds every exponent by zero. A term
       $e^{a_j - m'}$ that is smaller than the smallest positive float16
       number rounds to zero. Bound the total contribution of such terms to
       $s$, relative to the term of the largest score, for a row of $n$
       keys.
    1. `chunked_attention` initializes $m$ with the most negative finite
       value of the dtype and masks scores with the same value. Take
       $n = 2c$ for blocks of $c$ keys, and let the loop visit the two key
       blocks in reverse order, so that every score of the first visited
       block is masked for a query in the first block. Trace $m$, $s$, and
       $\mathbf{O}$ for that query through both iterations, and show that
       the final output is still exact.

1. **Merging partial states.** Fix one query with scores $a_j$ and values
   $\mathbf{v}_j$. For a set $B$ of keys, call the triple $(m_B, s_B,
   \mathbf{o}_B)$ that [Eq. 10.5.2](#eq_online-softmax) produces from the keys in
   $B$ alone the partial state of $B$, so that $\mathbf{o}_B / s_B$ is the
   attention output restricted to $B$.
    1. Derive the partial state of $B \cup B'$ for disjoint sets $B$ and
       $B'$ from the two partial states, and show that
       [Eq. 10.5.2](#eq_online-softmax) is the special case in which $B'$ is a
       single block.
    1. Show that this merge is associative and commutative. Conclude that
       the key blocks can be processed in any order, or in parallel and
       merged in a tree of depth $\lceil \log_2 (n/c) \rceil$ for blocks of
       $c$ keys, and explain why this matters when a single query attends
       to a long cache during generation.
    1. Replace the pair $(m_B, s_B)$ by the single number $\ell_B = m_B +
       \log s_B$ and the triple by $(\ell_B, \bar{\mathbf{o}}_B)$ with
       $\bar{\mathbf{o}}_B = \mathbf{o}_B / s_B$. Express the merged
       $\ell$ and $\bar{\mathbf{o}}$ in these terms, and show that
       $\bar{\mathbf{o}}$ is a convex combination of
       $\bar{\mathbf{o}}_B$ and $\bar{\mathbf{o}}_{B'}$ whose weights
       depend only on $\ell_B$ and $\ell_{B'}$.

1. <a id="ex_attention-at-scale-arithmetic-intensity" name="ex_attention-at-scale-arithmetic-intensity"></a>**Arithmetic intensity of attention.** Consider one head with $n$
   queries and keys of width $d_h$ and values of width $d_v$. Its two matrix
   products, $\mathbf{Q}\mathbf{K}^\top$ and the product of the weights with
   $\mathbf{V}$, cost $2n^2 d_h$ and $2n^2 d_v$ floating-point operations,
   and the softmax costs a few operations per score.
    1. Suppose that the score matrix is written to memory once and read
       once by the softmax, whose output is written once and read once by
       the value product, all in single precision. Count the bytes moved by
       these four passes, and by reading $\mathbf{Q}$, $\mathbf{K}$,
       $\mathbf{V}$ and writing the output.
    1. Neglecting the softmax arithmetic, form the ratio of operations to
       bytes and let $n \to \infty$ at fixed $d_h$ and $d_v$. Show that the
       limit is $(d_h + d_v)/8$, and state how the softmax arithmetic
       changes it.
    1. Redo the limit for inputs and scores in a 16-bit format. Take the
       16-bit throughput and the memory bandwidth of an H100 or a B200 from
       [Table: Four widely deployed GPUs](19_chapter_computational-performance.md#tab_gpu_specs), compute the ratio of operations per byte,
       and decide whether attention with $d_h = d_v = 64$ is limited by
       arithmetic or by memory traffic on it.

1. <a id="ex_attention-at-scale-tiled-traffic" name="ex_attention-at-scale-tiled-traffic"></a>**Traffic of a tiled schedule.** ● By Exercise
   [Arithmetic intensity of attention](#ex_attention-at-scale-arithmetic-intensity)a,
   the naive layer moves $4n^2$ floats to and from main memory beyond
   the terms linear in $n$, since the score matrix and the weight matrix
   are each written once and read once. Ignore all traffic that is linear
   in $n$.
    1. Suppose that `chunked_attention` runs one operation at a time, each
       reading its inputs from main memory and writing its output back.
       Count, as functions of $n$, $c$, and $d_h$, the floats moved for the
       score stripes, the floats moved for $\mathbf{Q}$ and the accumulator
       $\mathbf{O}$, and the number of operations launched. Which of these
       quantities does chunking reduce relative to the naive layer?
    1. A fused kernel instead holds a tile of $b$ queries, their output
       accumulator, and one tile each of $b$ keys and $b$ values in a fast
       memory of $M$ floats, so that $4bd_h \leq M$; the scores of a tile
       and the running $m$ and $s$ stay in fast memory as well. It loads
       each query tile once, streams
       all key and value tiles past it, and writes each output tile once.
       Show that its traffic beyond the linear terms is $2n^2 d_h / b$
       floats and that the largest admissible tile gives
       $\Theta(n^2 d_h^2 / M)$, the bound that
       Dao et al. (2022) prove for FlashAttention.
    1. Compute the ratio of the fused traffic to the naive traffic for
       $d_h \in \{64, 128, 256\}$ with $M = 2^{16}$, and state how the head
       width limits the benefit of tiling.

[Discussions](https://d2l.discourse.group/t/36772)

## Windowed and Linear Attention <a id="sec_windowed-linear-attention" name="sec_windowed-linear-attention"></a>

Fused kernels ([Section 10.5](#sec_attention-at-scale)) eliminate the $O(n^2)$
intermediate score matrix, yet both their $\Theta(n^2 d)$ FLOP count and
their key--value cache still grow with sequence length $n$. When processing a
100,000-token document, however, most tokens depend primarily on local
context, while only occasional lookups require long-range retrieval.

Two primary architectural strategies reduce attention's computational cost to
$O(n)$:

1. **Sliding-window attention** (Child, 2019; Beltagy, 2020)
   restricts each query to its $w$ most recent keys, reducing per-layer work
   to $O(nw)$ and bounding the key--value cache at $w$ tokens.
2. **Linear attention** (Katharopoulos et al., 2020) replaces
   the softmax kernel $\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ with a
   factorized kernel $\phi(\mathbf{q})^\top \phi(\mathbf{k})$, allowing keys
   and values to be accumulated into a fixed-size $d_h \times d_v$ recurrent
   state matrix.

Both approaches compute a different function from dense softmax attention.
This section analyzes how sliding windows trade single-hop reach for tile
sparsity, derives the parallel, recurrent, and chunked forms of linear
attention, and demonstrates why factorized feature maps lack the sharpening
temperature of softmax.

<a id="windowed-linear-attention-windowed-and-linear-attention-1" name="windowed-linear-attention-windowed-and-linear-attention-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="windowed-linear-attention-windowed-and-linear-attention-2" name="windowed-linear-attention-windowed-and-linear-attention-2"></a>

```python
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
```

### Sliding-Window Attention <a id="sliding-window-attention" name="sliding-window-attention"></a>

#### The Band Mask <a id="the-band-mask" name="the-band-mask"></a>

In causal *sliding-window attention* of width $w$, query $i$ attends to key
$j$ only if $j \le i$ and $i - j < w$. This conjunction of causality and
locality replaces the lower triangle of $n(n+1)/2$ active pairs with a
diagonal band of at most $nw$ pairs:

<a id="attention-at-scale-attention-through-a-window" name="attention-at-scale-attention-through-a-window"></a>

```python
def window_mask(n, w, device=None):
    """Causal band: query i may attend to keys i - w + 1, ..., i."""
    i = torch.arange(n, device=device)
    return d2l.causal_mask(n, device=device) & (i[:, None] - i[None, :] < w)
```

#### Receptive Field Growth with Depth <a id="subsec_attn-receptive-field" name="subsec_attn-receptive-field"></a>

Just as stacked convolutions expand their receptive field with depth
([Chapter 6](11_chapter_convolutional-neural-networks.md#chap_cnn)), stacking $L$ sliding-window layers of width $w$ allows
information to propagate $w - 1$ steps backward per layer, yielding a
theoretical receptive field of

$$1 + L(w - 1)$$

tokens. For example, Mistral 7B v0.1
(Jiang et al., 2023) used $w = 4{,}096$ across $L = 32$
layers, spanning up to $131{,}041$ tokens. However, theoretical reach differs from direct retrieval: whereas
full self-attention connects any two tokens in a single hop, a stack of
windows requires $\lceil \Delta / (w - 1) \rceil$ sequential hops across
layers to relay a fact across distance $\Delta$. A relayed fact is also
diluted at every hop. [Figure: Stacked windows against one global layer](#fig_window-receptive-field) shows the smallest
case: under uniform window averaging ($w = 4$, $L = 4$), a token at the
boundary $\Delta = 12$ arrives along a single four-hop path with weight
$(1/4)^4 = 1/256$, compared to $1/13$ in a single global layer.

![Stacked windows against one global layer. Left: with four windowed layers of width $w = 4$, the output at the top right depends on a cone of earlier positions, and the input $\Delta = 12$ positions back reaches it along a single path of four hops (blue), with weight $(1/4)^4 = 1/256$ under uniform attention weights. Right: one global layer connects the same two positions in one hop, with weight $1/13$.](img/mdl-attention-window-receptive-field.svg)

<a id="fig_window-receptive-field" name="fig_window-receptive-field"></a>

#### Global Layers <a id="global-layers" name="global-layers"></a>

To preserve one-hop long-range retrieval while retaining most of the memory
and compute savings of local windows, modern long-context architectures
interleave $r$ windowed layers with one full (*global*) attention layer—for
example, Gemma 3 uses $r = 5$ windowed layers ($w = 1{,}024$) per global
layer (Gemma & Team, 2025). Because a windowed layer caches only the last
$\min(n, w)$ keys and values during generation ([Section 11.3](17_chapter_transformers.md#sec_kv-cache)),
interleaving reduces the total KV cache to the fraction

$$
\frac{r \min(n, w) + n}{(r + 1)\, n} \;\xrightarrow{n \gg w}\; \frac{1}{r + 1}
$$

of an all-global stack ($\approx 27\%$ at $n = 8{,}192$ and $1/6$
asymptotically for $r = 5, w = 1{,}024$).

#### Tiles in a Fused Kernel <a id="tiles-in-a-fused-kernel" name="tiles-in-a-fused-kernel"></a>

Applying `window_mask` inside a dense $n \times n$ matrix multiplication
still computes all $n^2$ scores. To realize $O(nw)$ time and memory, an
implementation must evaluate only the active band—for instance, by grouping
queries into blocks of size $w$ and attending only to the current and
immediately preceding key blocks ($2nw$ scores total):

<a id="attention-at-scale-a-linear-cost-implementation-1" name="attention-at-scale-a-linear-cost-implementation-1"></a>

```python
def windowed_attention(Q, K, V, w):
    """Causal sliding-window attention in O(nw) time and memory."""
    n, d_h = Q.shape
    assert n % w == 0, 'blocks must tile the sequence exactly'
    Qb, Kb, Vb = (X.reshape(n // w, w, -1) for X in (Q, K, V))
    # Each query block attends to its own key block and the one before it
    prev = lambda X: torch.cat([torch.zeros_like(X[:1]), X[:-1]])
    Kb, Vb = torch.cat([prev(Kb), Kb], 1), torch.cat([prev(Vb), Vb], 1)
    i = torch.arange(w, device=Q.device)[:, None]      # Query in its block
    j = torch.arange(-w, w, device=Q.device)[None, :]  # Key offset from it
    first = torch.arange(n // w, device=Q.device)[:, None, None] == 0
    mask = (j <= i) & (i - j < w) & ~(first & (j < 0))  # No keys before 0
    scores = Qb @ Kb.transpose(-1, -2) / math.sqrt(d_h)
    return (d2l.masked_softmax(scores, mask) @ Vb).reshape(n, -1)
```

In a tiled GPU kernel such as FlashAttention or FlexAttention
(Dong et al., 2025), computation proceeds in $b \times b$
tiles ($b = 128$ by default in FlexAttention), and a tile is skipped only
when *all* $b^2$ of its entries are masked out. At $n = 2{,}048$ and $b = w = 128$, the causal
mask visits $T(T+1)/2$ of the $T^2$ tiles ($53.1\%$ for $T = n/b = 16$),
whereas the sliding window visits only the diagonal tile and its left
neighbor in each tile row ($2T - 1 = 31$ tiles, or $12.1\%$;
[Figure: Tiles visited by a fused kernel, for $T = 16$ tile rows](#fig_window-tiles)):

<a id="attention-at-scale-a-linear-cost-implementation-3" name="attention-at-scale-a-linear-cost-implementation-3"></a>

```python
def tiles_visited(mask, b):
    """Fraction of b-by-b tiles of a mask that hold at least one True."""
    T = mask.shape[0] // b
    return mask.reshape(T, b, T, b).any(dim=(1, 3)).float().mean().item()

n, b, w = 2048, 128, 128
print(f'causal:  {tiles_visited(d2l.causal_mask(n), b):.1%} of tiles')
print(f'window:  {tiles_visited(window_mask(n, w), b):.1%} of tiles')
```

![Tiles visited by a fused kernel, for $T = 16$ tile rows. Solid entries are allowed scores, and the faint remainder of a square marks a tile that the mask cuts but the kernel must still visit. The causal mask (left) visits $T(T+1)/2 = 136$ tiles and cuts only the $16$ on the diagonal. The window of width $w = b$ (right) visits the diagonal tile and its left neighbor in each row, $2T - 1 = 31$ tiles, and cuts every one of them.](img/mdl-attention-window-tiles.svg)

<a id="fig_window-tiles" name="fig_window-tiles"></a>

Both `windowed_attention` and the framework's fused sliding-window kernel
match the
dense masked definition up to float32 round-off:

The fused kernel is `flex_attention` with `create_block_mask`.

<a id="attention-at-scale-a-linear-cost-implementation-2" name="attention-at-scale-a-linear-cost-implementation-2"></a>

```python
n, w, d_h = 2048, 128, 64
Q, K, V = (torch.randn(n, d_h, device=d2l.try_gpu()) for _ in range(3))
reference = d2l.masked_softmax(Q @ K.T / math.sqrt(d_h),
                               window_mask(n, w, Q.device)) @ V
# create_block_mask evaluates the band at every position and records which
# tiles are empty, full or cut by it; compiled, the kernel skips the empty ones
band = lambda batch, head, q, k: (k <= q) & (q - k < w)
block_mask = create_block_mask(band, None, None, n, n, device=Q.device)
fused = torch.compile(flex_attention)(Q[None, None], K[None, None],
                                      V[None, None], block_mask=block_mask)
for name, O in (('blocked', windowed_attention(Q, K, V, w)),
                ('fused kernel', fused[0, 0])):
    print(f'{name:>12}: maximum deviation '
          f'{float((O - reference).abs().max()):.2e}')
```

#### Windowed and Dense Kernels Compared <a id="windowed-and-dense-kernels-compared" name="windowed-and-dense-kernels-compared"></a>

With $T = n / 128$ tile rows, the ratio of active causal tiles to active
windowed tiles ($w = b = 128$) is $T(T + 1) / (2(2T - 1)) \approx T/4$,
predicting a $64\times$ theoretical tile reduction at $n = 32{,}768$ ($T =
256$). We benchmark both masks inside the same fused bfloat16 kernel across
$n \in [512, 32{,}768]$ ($H = 32$ heads, $d_h = 64$):

<a id="attention-at-scale-the-price-of-attention-measured" name="attention-at-scale-the-price-of-attention-measured"></a>

```python
flex = torch.compile(flex_attention)
w = b = 128  # Window width; tile size of the kernel
masks = {'dense causal': lambda batch, head, q, k: k <= q,
         f'window (w={w})': lambda batch, head, q, k: (k <= q) & (q - k < w)}
H, lengths = 32, [512, 1024, 2048, 4096, 8192, 16384, 32768]
times = {name: [] for name in masks}
for n in lengths:
    X = torch.randn(1, H, n, d_h, device=d2l.try_gpu(), dtype=torch.bfloat16)
    for name, rule in masks.items():
        block_mask = create_block_mask(rule, None, None, n, n, device=X.device)
        times[name].append(d2l.Benchmark(
            lambda: flex(X, X, X, block_mask=block_mask)).time * 1e3)
    T = n // b  # Rows of b x b tiles; causal T(T+1)/2, window 2T - 1
    dense, window = (t[-1] for t in times.values())
    print(f'n = {n:6,}: window {dense / window:4.1f}x faster, '
          f'tile count predicts {T * (T + 1) / 2 / (2 * T - 1):4.1f}x')
d2l.plot(lengths, list(times.values()), 'sequence length n', 'time (ms)',
         legend=list(times), xscale='log', yscale='log', figsize=(4.5, 3))
```

Beyond $n \approx 2{,}048$, dense causal runtime scales quadratically while
windowed runtime scales linearly, reaching a $> 30\times$ speedup at $n =
32{,}768$. This is between one half and three quarters of the $64\times$ that
the tile count predicts. The count treats every visited tile as the same
amount of work, so it is an upper bound on the gain and not an estimate of it.

In FlexAttention every visited tile of a width-$b$ band is cut by the mask
boundary ([Figure: Tiles visited by a fused kernel, for $T = 16$ tile rows](#fig_window-tiles)) and pays for elementwise masking,
whereas the interior tiles of the causal triangle run unmasked.

### Linear Attention <a id="linear-attention" name="linear-attention"></a>

#### Kernelizing the Score <a id="kernelizing-the-score" name="kernelizing-the-score"></a>

Rather than restricting which pairs are scored, *linear attention*
(Katharopoulos et al., 2020) replaces the exponential similarity
$\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$ with a factorized kernel
$K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$ using a
nonnegative elementwise feature map $\phi: \mathbb{R}^{d_h} \to
\mathbb{R}_+^{d_h}$. By the associativity of matrix multiplication,

$$
\bigl(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\bigr)\,\mathbf{V}
= \phi(\mathbf{Q})\,\bigl(\phi(\mathbf{K})^\top \mathbf{V}\bigr),
$$

avoiding the $n \times n$ matrix $\phi(\mathbf{Q})\phi(\mathbf{K})^\top$ in
favor of a $d_h \times d_v$ summary matrix. Under a causal mask ($s \le t$),
factoring $\phi(\mathbf{q}_t)^\top$ out of the numerator and denominator sums
yields

$$
\begin{aligned}
\mathbf{o}_t^\top
&= \frac{\sum_{s \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)\,
        \mathbf{v}_s^\top}
       {\sum_{s \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}
= \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}
       {\phi(\mathbf{q}_t)^\top \mathbf{z}_t}, \\
\mathbf{S}_t &= \sum_{s \leq t} \phi(\mathbf{k}_s) \mathbf{v}_s^\top,
\qquad
\mathbf{z}_t = \sum_{s \leq t} \phi(\mathbf{k}_s).
\end{aligned}
$$

<p align="right">(10.6.1)</p>

<a id="eq_linear-attn" name="eq_linear-attn"></a>

Following Katharopoulos et al. (2020), we choose $\phi(x) =
\mathrm{elu}(x) + 1 > 0$ elementwise (with a small $\epsilon = 10^{-6}$ in
the denominator against float32 underflow). The prefix sums $(\mathbf{S}_t,
\mathbf{z}_t)$ satisfy the linear recurrence

$$
\begin{aligned}
\mathbf{S}_t &= \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\, \mathbf{v}_t^\top, \\
\mathbf{z}_t &= \mathbf{z}_{t-1} + \phi(\mathbf{k}_t),
\end{aligned}
$$

<p align="right">(10.6.2)</p>

<a id="eq_linear-attn-recurrence" name="eq_linear-attn-recurrence"></a>

turning causal attention into an RNN whose hidden state is a $d_h \times d_v$
associative memory matrix updated by outer products (a *fast weight
programmer*, (Schlag et al., 2021)). We can evaluate
[Eq. 10.6.1](#eq_linear-attn) either in parallel via cumulative sums (`cumsum`) or
recurrently step by step in $O(d_h d_v)$ memory:

<a id="attention-at-scale-kernelizing-the-score-1" name="attention-at-scale-kernelizing-the-score-1"></a>

```python
def phi(X):
    return F.elu(X) + 1

def linear_attention_parallel(Q, K, V, eps=1e-6):
    """Training form: all outputs at once via cumulative sums."""
    Qp, Kp = phi(Q), phi(K)
    S = torch.cumsum(Kp[:, :, None] * V[:, None, :], dim=0)  # (n, d_h, d_v)
    z = torch.cumsum(Kp, dim=0)                              # (n, d_h)
    den = (Qp * z).sum(-1, keepdim=True) + eps
    return (Qp[:, :, None] * S).sum(1) / den

def linear_attention_recurrent(Q, K, V, eps=1e-6):
    """Generation form: a (d_h, d_v) state, updated token by token."""
    Qp, Kp = phi(Q), phi(K)
    S = torch.zeros(Q.shape[-1], V.shape[-1], device=Q.device)
    z = torch.zeros(Q.shape[-1], device=Q.device)
    outputs = []
    for t in range(Q.shape[0]):
        S = S + Kp[t][:, None] * V[t][None, :]   # Outer-product write
        z = z + Kp[t]
        outputs.append(Qp[t] @ S / (Qp[t] @ z + eps))  # Query the memory
    return torch.stack(outputs)
```

#### Chunked Computation <a id="chunked-computation" name="chunked-computation"></a>

During training on GPUs, materializing all $n$ intermediate matrices
$\mathbf{S}_t \in \mathbb{R}^{d_h \times d_v}$ in `linear_attention_parallel`
consumes $O(n d_h d_v)$ memory (256 MiB per head at $n = 16{,}384, d_h = d_v
= 64$), whereas `linear_attention_recurrent` executes $n$ sequential vector
steps that underutilize GPU matrix cores. Partitioning the sequence into
chunks of length $c$ (Yang et al., 2024) combines both: for a
chunk starting at $t_0$ with pre-chunk state $(\mathbf{S}, \mathbf{z})$,

$$
\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}
  + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)\,
    \mathbf{v}_s^\top}
  {\phi(\mathbf{q}_t)^\top \mathbf{z}
  + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)},
$$

<p align="right">(10.6.3)</p>

<a id="eq_linear-attn-chunked" name="eq_linear-attn-chunked"></a>

so both intra-chunk attention ($c \times c$) and inter-chunk state propagation
use dense matrix multiplications in $O(nc(d_h + d_v) + n d_h d_v)$ FLOPs and
store only $n/c$ chunk states:

<a id="attention-at-scale-chunked-computation-1" name="attention-at-scale-chunked-computation-1"></a>

```python
def linear_attention_chunked(Q, K, V, c=64, eps=1e-6):
    """Training form in chunks: quadratic within, recurrent across."""
    n, d_h = Q.shape
    assert n % c == 0, 'chunks must tile the sequence exactly'
    Qp, Kp = phi(Q).reshape(n // c, c, d_h), phi(K).reshape(n // c, c, d_h)
    Vc = V.reshape(n // c, c, -1)
    # The state each chunk starts from: sums over all earlier chunks
    S = torch.cumsum(Kp.transpose(-1, -2) @ Vc, dim=0)   # (n/c, d_h, d_v)
    z = torch.cumsum(Kp.sum(1), dim=0)                   # (n/c, d_h)
    S = torch.cat([torch.zeros_like(S[:1]), S[:-1]])
    z = torch.cat([torch.zeros_like(z[:1]), z[:-1]])
    A = torch.tril(Qp @ Kp.transpose(-1, -2))            # (n/c, c, c)
    num = Qp @ S + A @ Vc                                # Past + this chunk
    den = Qp @ z[..., None] + A.sum(-1, keepdim=True) + eps
    return (num / den).reshape(n, -1)
```

All three forms compute the exact same outputs up to float32 rounding, and
the recurrent state occupies a constant 16 KiB per head ($64 \times 64 + 64$
floats) regardless of sequence length:

<a id="attention-at-scale-kernelizing-the-score-2" name="attention-at-scale-kernelizing-the-score-2"></a>

```python
n = 512
Q, K, V = (torch.randn(n, d_h, device=d2l.try_gpu()) for _ in range(3))
recurrent = linear_attention_recurrent(Q, K, V)
for name, f in (('parallel', linear_attention_parallel),
                ('chunked', linear_attention_chunked)):
    err = (f(Q, K, V) - recurrent).abs().max()
    print(f'{name:>8}: maximum deviation {float(err):.2e}')
print(f'recurrent state: {d_h}x{d_h} + {d_h} floats '
      f'= {(d_h * d_h + d_h) * 4 / 1024:.0f} KiB at any sequence length')
```

#### Capacity and Sharpness <a id="capacity-and-sharpness" name="capacity-and-sharpness"></a>

Compressing an arbitrary number of key--value pairs into a $d_h \times d_v$
state matrix incurs two fundamental costs:

1. **Finite associative capacity:** Because $\phi(\mathbf{k}_s) \in
   \mathbb{R}_+^{d_h}$ is nonnegative, a query can isolate a single stored
   value without cross-talk only if key feature vectors are nearly orthogonal
   (nearly disjoint supports), limiting exact retrieval to at most $d_h$
   keys.
2. **Lack of temperature sharpening:** In softmax attention, scaling a query
   by $\beta > 1$ exponentiates score differences ($e^{\beta \Delta}$),
   driving the distribution toward a one-hot lookup as $\beta \to \infty$. In
   linear attention with $\phi(x) = \mathrm{elu}(x) + 1$, scaling $\mathbf{q}$
   by large $\beta$ yields $\phi(\beta \mathbf{q}) \approx \beta\,
   \mathrm{relu}(\mathbf{q})$, so the scale factor $\beta$ cancels out between
   numerator and denominator (Exercise
   [The feature map](#ex_attention-at-scale-feature-map)):

<a id="windowed-linear-attention-sharpening" name="windowed-linear-attention-sharpening"></a>

```python
Q = torch.randn(1000, d_h, device=d2l.try_gpu())
K = torch.randn(8, d_h, device=d2l.try_gpu())
for beta in (1, 4, 16):  # Scale the queries up; 8 keys: uniform is 0.125
    soft = torch.softmax(beta * Q @ K.T / math.sqrt(d_h), dim=-1)
    lin = phi(beta * Q) @ phi(K).T
    lin = lin / lin.sum(-1, keepdim=True)
    print(f'queries x{beta:<2}: mean largest weight, softmax '
          f'{soft.amax(-1).mean():.2f}, elu+1 {lin.amax(-1).mean():.2f}')
```

#### Recall Under Each Mechanism <a id="recall-under-each-mechanism" name="recall-under-each-mechanism"></a>

Both limits, and the limit of a window, appear in the simplest lookup we can
pose. We store $N$ random key--value pairs of width $d_h = 64$, query with one
of the stored keys, and count a hit when the output has a larger inner product
with the right value than with any other stored value. Four mechanisms answer
the query: dense softmax attention; a window that sees only the last $w = 16$
pairs; linear attention with the elu+1 feature map; and the *outer-product
state* $\mathbf{q}^\top \sum_i \mathbf{k}_i \mathbf{v}_i^\top$, which is
linear attention with the identity feature map and no normalizer. The last
one sets the feature map aside, so that it shows the capacity of a $d_h
\times d_v$ state by itself:

<a id="windowed-linear-attention-recall-under-each-mechanism" name="windowed-linear-attention-recall-under-each-mechanism"></a>

```python
def recall(N, w=16, trials=1000):
    """Look up one of N stored pairs by its key; fraction of hits per rule."""
    K, V = (torch.randn(trials, N, d_h, device=d2l.try_gpu())
            for _ in range(2))
    target = torch.randint(0, N, (trials,), device=K.device)
    rows = torch.arange(trials, device=K.device)
    q = K[rows, target][:, None]                       # (trials, 1, d_h)
    scores = q @ K.transpose(1, 2) / math.sqrt(d_h)    # (trials, 1, N)
    recent = torch.arange(N, device=K.device) >= N - w  # The last w pairs
    lin = phi(q) @ phi(K).transpose(1, 2)
    outputs = {'softmax': torch.softmax(scores, -1) @ V,
               f'window (w={w})': d2l.masked_softmax(scores, recent) @ V,
               'elu+1': lin / lin.sum(-1, keepdim=True) @ V,
               'outer-product state': q @ (K.transpose(1, 2) @ V)}
    # A hit: of the N stored values, the target is nearest to the output
    return {name: float(((O @ V.transpose(1, 2)).argmax(-1)[:, 0] == target)
                        .float().mean()) for name, O in outputs.items()}

for N in (16, 64, 256, 1024):
    print(f'N = {N:4}: ' + ', '.join(f'{name} {hit:.2f}'
                                     for name, hit in recall(N).items()))
```

Softmax attention finds the pair at every $N$. The window finds it only when
the pair lies among the last $w$, so its recall is about $w/N$: perfect at
$N = 16$, a quarter at $N = 64$, and a few percent at $N = 1{,}024$. More
striking is elu+1 linear attention, which fails even at $N = 16$, where the
state has four times as many rows as there are pairs to store. Its weights
cannot sharpen, so the output is close to the average of all stored values,
and the right one barely stands out.

The outer-product state does much better, and it shows the capacity limit
cleanly. For the query $\mathbf{q} = \mathbf{k}_j$ its output is
$\|\mathbf{k}_j\|^2\, \mathbf{v}_j \approx d_h \mathbf{v}_j$ plus crosstalk
$\sum_{i \ne j} (\mathbf{k}_j^\top \mathbf{k}_i)\, \mathbf{v}_i$ from the
other pairs. Each crosstalk coefficient has size about $\sqrt{d_h}$, so the
noise relative to the signal is about $\sqrt{(N - 1)/d_h}$. Recall is nearly
perfect up to $N \approx d_h$, drops to about two thirds at $N = 4 d_h$, and
has collapsed at $N = 16 d_h$. Softmax attention keeps all $N$ pairs and
recalls at every $N$; a state of fixed size recalls only while $N$ stays near
its width.

### Choosing a Mechanism <a id="choosing-a-mechanism" name="choosing-a-mechanism"></a>

* **Exact fused attention** is the default for short-to-medium contexts,
  providing exact one-hop retrieval in $O(n)$ working memory.
* **Interleaved sliding-window and global layers** are the standard for
  long-context transformers (e.g., Gemma 3), cutting KV-cache memory and tile
  FLOPs on local layers while preserving one-hop global routing on periodic
  global layers.
* **Linear attention** requires data-dependent decay gates (so old entries
  can be forgotten; see Exercise [A decaying state](#ex_attention-at-scale-decaying-state)
  and [Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn)) and hybrid interleaving with full softmax
  layers (e.g., MiniMax-01, (MiniMax, 2025)) to handle exact associative
  recall (Arora et al., 2024; Yang et al., 2024).

### Summary <a id="summary-6" name="summary-6"></a>

Sliding-window attention restricts each query to the $w$ most recent keys, reducing arithmetic to $O(nw)$ and cache memory to $O(w)$ while expanding its effective receptive field to $1 + L(w - 1)$ tokens across $L$ layers; modern long-context models interleave these local layers with periodic global attention layers to preserve single-hop retrieval. On GPUs, tiled kernels realize this speedup by skipping completely masked $b \times b$ score tiles, up to boundary masking overhead. Linear attention takes an algebraic route instead, replacing the exponential score with a factorized similarity kernel $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ that collapses causal attention into an $O(n)$ recurrence over a fixed $d_h \times d_v$ matrix state trainable in parallel chunks. Because a fixed-size state with nonnegative features cannot sharpen weights via query scaling or store more than $O(d_h)$ orthogonal keys without cross-talk, practical linear-attention architectures incorporate data-dependent decay gates and hybrid softmax layers.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. [code] **Tiles of a fused kernel.** A fused kernel works on tiles of
   $b \times b$ scores and skips a tile only if the mask excludes all of it.
   Let $T = n/b$.
    1. Show that a causal mask leaves $T(T+1)/2$ of the $T^2$ tiles, and
       that a window of width $w = kb$, for a whole number $k < T$, leaves
       $T(k + 1) - k(k + 1)/2$. Check both counts with `tiles_visited`.
       How does the count change when $w$ is not a multiple of $b$?
    1. Several documents are packed into one sequence of $n = 2048$ tokens,
       and the mask combines causality with "same document" as in the
       masks of [Section 10.2](#sec_attention-scoring-functions). Using
       `tiles_visited` with $b = 128$, compare four documents of 512 tokens
       with documents of 1,000, 600, 300, and 148 tokens. Explain why
       documents whose boundaries do not fall on tile boundaries cost more
       tiles.

1. <a id="ex_attention-at-scale-feature-map" name="ex_attention-at-scale-feature-map"></a>[code] **The feature map.** The feature map $\phi(x) =
   \mathrm{elu}(x) + 1$ in `phi` is one choice among many. Compare it with
   $\phi(x) = \mathrm{relu}(x)$ and $\phi(x) = \exp(x)$, both applied
   elementwise, on $n = 512$ random queries and keys of width `d_h`.
    1. For each map, compute the causal linear-attention weight matrix
       with entries
       $$\frac{\phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}{\sum_{s' \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_{s'})}, \qquad s \leq t,$$
       and measure its maximum absolute difference from the causal softmax
       weight matrix `d2l.masked_softmax(Q @ K.T / math.sqrt(d_h),
       d2l.causal_mask(n))`, and the mean entropy of its rows.
    1. Under which condition on $\mathbf{q}_t$ and the keys
       $\mathbf{k}_1, \ldots, \mathbf{k}_t$ does the ReLU map produce an
       undefined row? Derive the probability of this event for row $t$
       when all entries are independent standard normal, and evaluate it
       for $t = 1$ at width $64$ and at width $4$.
    1. The section scaled the queries by $\beta \in \{1, 4, 16\}$ and
       watched the largest weight. Do the same for the ReLU and exponential
       maps, measuring the mean row entropy instead. Derive, for each of
       the three maps, the limit of the normalized weights as
       $\beta \to \infty$, and explain why none of them becomes one-hot
       where softmax does.

1. **An exact feature map.** ● The softmax kernel $K(\mathbf{q},
   \mathbf{k}) = \exp(\mathbf{q}^\top \mathbf{k} / \sqrt{d_h})$ also
   factorizes, but only with infinitely many features.
    1. Expand $K$ in its Taylor series, and show that the degree-$p$
       term equals $\phi_p(\mathbf{q})^\top \phi_p(\mathbf{k})$ for a
       feature map $\phi_p$ of dimension $d_h^p$ built from the $p$-fold
       tensor product of its argument.
    1. Truncate the series after degree $2$. Show that the truncated kernel
       is positive for every pair of $\mathbf{q}$ and $\mathbf{k}$, so the
       normalizer of [Eq. 10.6.1](#eq_linear-attn) cannot vanish, and give the
       dimension of the feature map that concatenates $\phi_0$, $\phi_1$,
       and $\phi_2$. For $d_h = 64$ and values of width $64$, compute the
       size of the state $(\mathbf{S}, \mathbf{z})$ in single precision and
       the length $n$ at which the key--value cache of a softmax head
       reaches the same size. A truncation of this kind is the feature map
       of Based (Arora et al., 2024).
    1. Take as given that the $n \times n$ matrix with entries
       $K(\mathbf{x}_i, \mathbf{x}_j)$ is positive definite for
       distinct $\mathbf{x}_1, \ldots, \mathbf{x}_n$. Show that no feature
       map of dimension $D < n$ reproduces $K$ exactly on these points
       when queries and keys coincide.

1. <a id="ex_attention-at-scale-decaying-state" name="ex_attention-at-scale-decaying-state"></a>[code] **A decaying state.** ● Give the state of
   [Eq. 10.6.2](#eq_linear-attn-recurrence) a scalar decay $\gamma \in (0, 1)$,
   $$\mathbf{S}_t = \gamma\, \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top, \qquad \mathbf{z}_t = \gamma\, \mathbf{z}_{t-1} + \phi(\mathbf{k}_t).$$
    1. Show that the parallel form now weights the contribution of position
       $s$ to the output at $t$ by $\gamma^{t-s}$, and implement it by
       rescaling the cumulative sums of `linear_attention_parallel` with
       powers of $\gamma$.
    1. Add the decay to `linear_attention_recurrent`, and verify that the
       two forms agree for $n = 512$ and $\gamma = 0.99$.
    1. The rescaling multiplies position $s$ by $\gamma^{-s}$ before the
       cumulative sum. For which $n$ does this overflow single precision at
       $\gamma = 0.9$ and at $\gamma = 0.5$?
    1. Add the decay to `linear_attention_chunked`: rescale each position
       relative to the start of its chunk, and carry the state from one
       chunk to the next with the decayed recurrence. Show that no factor
       larger than $\gamma^{-c}$ appears, run the result for $\gamma = 0.5$,
       $n = 512$, and $c = 64$, and compare it with the recurrent form.
    1. Compute the lag at which the weight $\gamma^{t-s}$ falls below
       $0.01$ for $\gamma = 0.99$. A task requires recalling one token
       from $2000$ positions back, while the tokens in between are filler.
       Explain why no fixed $\gamma$ serves both that token and the
       filler, and what a decay computed from each token's own input could
       do instead.

[Discussions](https://d2l.discourse.group/t/36882)

## Attention Circuits <a id="sec_what-attention-computes" name="sec_what-attention-computes"></a>

As noted in [Section 10.1](#sec_queries-keys-values), an attention heatmap is a
hypothesis about what a layer computes, not a proof. The heatmap shows where
a head looks, which is only half of its computation; what the head actually
writes to the output depends on its value and output projections. A head that
attends sharply to a token may copy that token's identity, extract a single
subspace feature, or contribute a negligible vector.

To understand what trained attention heads compute, we adopt the mechanistic
circuit formulation of Elhage et al. (2021) on the
attention-only language model `TinyCharLM` ([Section 10.4](#sec_positional-information)).
Each head factors into two rank-$d_h$ bilinear/linear operators on the
*residual stream*: a *QK circuit* that determines which positions are
attended to, and an *OV circuit* that determines how attended vectors alter
output logits. Using this decomposition, we show why a one-layer model can
express bigrams and skip-trigrams (including single-token copying) but cannot
perform in-context pattern completion ($[\mathrm{A}][\mathrm{B}] \ldots
[\mathrm{A}] \to [\mathrm{B}]$), whereas a two-layer model can compose a
*previous-token head* with a *match-and-copy head* to form an *induction
head* (Olsson et al., 2022). Finally, we test this circuit
hypothesis via weight inspection and causal head ablations.

<a id="what-attention-computes" name="what-attention-computes"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="what-attention-computes-attention-circuits-1" name="what-attention-computes-attention-circuits-1"></a>

```python
import copy
```

### Circuits and the Residual Stream <a id="circuits-and-the-residual-stream" name="circuits-and-the-residual-stream"></a>

#### QK and OV Circuits <a id="qk-and-ov-circuits" name="qk-and-ov-circuits"></a>

In `TinyCharLM` ([The Language Model TinyCharLM](#subsec_tinycharlm)), token embeddings
$\mathbf{e}_{x_i} \in \mathbb{R}^d$ ($d = 128$) pass through $N$ residual
blocks, each consisting of $H = 4$ causal attention heads of width $d_h =
d/H = 32$ with no MLP, normalization, or bias terms, followed by a tied
unembedding projection $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$.

Writing token vectors as column vectors $\mathbf{h}_j \in \mathbb{R}^d$, each
head projects $\mathbf{h}_j$ via $\mathbf{W}_v \in \mathbb{R}^{d_h \times d}$
and forms the weighted sum $\sum_{j \le i} \alpha_{ij} \mathbf{W}_v
\mathbf{h}_j$. Partitioning the block's output matrix into $H$ column slices
$\mathbf{W}_o \in \mathbb{R}^{d \times d_h}$ (one per head) expresses the
concatenation-and-projection step as a sum of independent head contributions:

$$
\mathbf{W}_o \sum_{j \leq i} \alpha_{ij}\, \mathbf{W}_v \mathbf{h}_j = \sum_{j \leq i} \alpha_{ij}\, \mathbf{W}_o \mathbf{W}_v\, \mathbf{h}_j.
$$

Similarly, the pre-softmax score between query position $i$ and key position
$j$ is $(\mathbf{W}_q \mathbf{h}_i)^\top (\mathbf{W}_k \mathbf{h}_j) /
\sqrt{d_h}$ with $\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d_h \times d}$.
Each head is therefore completely characterized by two $d \times d$ matrices
of rank at most $d_h$ (Elhage et al., 2021):

$$
s_{ij} = \frac{\mathbf{h}_i^\top \mathbf{W}_{\mathrm{QK}}\, \mathbf{h}_j}{\sqrt{d_h}}, \qquad \mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k, \qquad \mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v.
$$

<p align="right">(10.7.1)</p>

<a id="eq_qkov" name="eq_qkov"></a>

* The **QK circuit** $\mathbf{W}_{\mathrm{QK}}$ (or $\mathbf{W}_q^\top
  \mathbf{R}_{j-i} \mathbf{W}_k$ under RoPE, [Rotary Position Embeddings](#subsec_pos-rope))
  governs *where* the head attends.
* The **OV circuit** $\mathbf{W}_{\mathrm{OV}}$ governs *what* vector the
  head writes into the destination position when a source position is
  attended to.

Studying the products $\mathbf{W}_{\mathrm{QK}}$ and
$\mathbf{W}_{\mathrm{OV}}$ rather than the individual factors eliminates
gauge freedom ($\mathbf{W}_o \mathbf{G}^{-1}$ and $\mathbf{G}\mathbf{W}_v$
yield the exact same $\mathbf{W}_{\mathrm{OV}}$ for any invertible
$\mathbf{G} \in \mathbb{R}^{d_h \times d_h}$) and makes the rank-$d_h$
subspace bottleneck explicit.

#### Residual Representations Across Layers <a id="residual-representations-across-layers" name="residual-representations-across-layers"></a>

Setting $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$, block $\ell \in \{1, \ldots,
N\}$ updates the representation at position $i$ additively:

$$
\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{\ell m}\, \mathbf{W}_{\mathrm{OV}}^{\ell m}\, \mathbf{h}_j^{(\ell-1)},
$$

<p align="right">(10.7.2)</p>

<a id="eq_stream-update" name="eq_stream-update"></a>

and the tied output head produces logits $\mathbf{z}_i = \mathbf{E}\,
\mathbf{h}_i^{(N)}$. The sequence $\mathbf{h}_i^{(0)}, \ldots,
\mathbf{h}_i^{(N)}$ is the *residual stream* at position $i$
([Figure: The residual stream](#fig_residual-stream)): a shared communication channel into which
every head reads and writes additively.

![The residual stream. Each position carries a vector from its embedding to the output logits. The QK circuit determines the attention weights $\alpha_{3j}$, and the OV circuit determines the contribution of each attended vector to the destination stream.](img/mdl-attention-residual-stream.svg)

<a id="fig_residual-stream" name="fig_residual-stream"></a>

#### Bigrams, Skip-Trigrams, and the Limits of One Layer <a id="bigrams-skip-trigrams-and-the-limits-of-one-layer" name="bigrams-skip-trigrams-and-the-limits-of-one-layer"></a>

Expanding [Eq. 10.7.2](#eq_stream-update) by depth reveals what functions $N$
attention layers can express:

* **Zero blocks ($N = 0$):** $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$,
  modeling only constrained token-bigram logits via the symmetric, positive
  semidefinite Gram matrix $\mathbf{E}\mathbf{E}^\top$ (Exercise [Tied bigrams](#ex_what-attention-computes-tied-bigrams)).
* **One block ($N = 1$):**

  $$
  \mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{m}\; \mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^{m}\,\mathbf{e}_{x_j}.
  $$

  <p align="right">(10.7.3)</p>

<a id="eq_one-layer-paths" name="eq_one-layer-paths"></a>

  Each head term implements a *skip-trigram* rule of the form $x_j \ldots
  x_i \to x_{\textrm{next}}$ (e.g., attending from *"in"* to an earlier
  *"keep"* and boosting *"mind"*, or *copying* by boosting $x_j$ itself).
* **Two blocks ($N = 2$) and the induction head:** Suppose a context contains
  $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ and the model must predict
  $[\mathrm{B}]$ by in-context lookup. A one-block model cannot do this by
  content matching: to copy $[\mathrm{B}]$ from position $j$, a head must
  attend to position $j$, but in [Eq. 10.7.3](#eq_one-layer-paths) the key at
  position $j$ depends only on $\mathbf{e}_{x_j} = \mathbf{e}_{[\mathrm{B}]}$
  and knows nothing about its predecessor $x_{j-1} = [\mathrm{A}]$.

  Two blocks solve this via *K-composition* ([Figure: The induction circuit spans two layers](#fig_induction-circuit),
  Exercise [Paths through two blocks](#ex_what-attention-computes-paths)): in block 1, a
  *previous-token head* attends to offset $-1$ and writes $x_{j-1} =
  [\mathrm{A}]$ into the residual stream $\mathbf{h}_j^{(1)}$ at position $j$;
  in block 2, an *induction head* matches its query $[\mathrm{A}]$ against
  that key feature in $\mathbf{h}_j^{(1)}$ and uses its OV circuit to copy
  $x_j = [\mathrm{B}]$ into the prediction logits.

![The induction circuit spans two layers. In layer 1 a previous-token head writes each token's predecessor into its stream, so the key at B's position can announce "follows A". In layer 2 the induction head's QK circuit matches the current A against that announcement, and its OV circuit copies B into the prediction.](img/mdl-attention-induction-circuit.svg)

<a id="fig_induction-circuit" name="fig_induction-circuit"></a>

### Copying and Induction <a id="copying-and-induction" name="copying-and-induction"></a>

#### A Repeated-Sequence Task <a id="a-repeated-sequence-task" name="a-repeated-sequence-task"></a>

To test whether gradient descent discovers this two-layer circuit, we train on
synthetic sequences of *repeated random tokens*: each sequence draws a random
pattern of length $L \in [L_{\min}, L_{\max}]$ uniformly from a vocabulary of
size $64$ and tiles it to length $64$. Because every pattern is drawn fresh,
the first copy ($t < L$) is unpredictable (chance cross-entropy $\log 64
\approx 4.16$ nats). So is the token at position $t = L$, where the pattern
restarts: nothing in its context has repeated yet, and the model cannot know
$L$. We therefore count the targets $t \le L$ as the first copy. Later copies
($t > L$) can be predicted from the context by in-context lookup.

<a id="what-attention-computes-repetition-as-a-task-1" name="what-attention-computes-repetition-as-a-task-1"></a>

```python
def repeated_batch(batch_size, num_steps, vocab, Lmin, Lmax, device=None):
    """Random patterns of length Lmin..Lmax, tiled to num_steps tokens."""
    L = torch.randint(Lmin, Lmax + 1, (batch_size,), device=device)
    s = torch.randint(0, vocab, (batch_size, num_steps), device=device)
    pos = torch.arange(num_steps, device=device)
    return torch.gather(s, 1, pos[None, :] % L[:, None]), L

x, L = repeated_batch(batch_size=2, num_steps=16, vocab=10, Lmin=5, Lmax=8)
print(f'pattern lengths: {L.tolist()}')
print(x)
```

`eval_copy` measures the cross-entropy on the first copy ($t \le L$), the
cross-entropy on later copies ($t > L$), and the top-1 accuracy on later
copies:

<a id="what-attention-computes-repetition-as-a-task-2" name="what-attention-computes-repetition-as-a-task-2"></a>

```python
@torch.inference_mode()
def eval_copy(model, x, L):
    """First-copy loss, later-copy loss, and later-copy accuracy."""
    logits, Y = model(x[:, :-1]), x[:, 1:]
    ce = F.cross_entropy(logits.transpose(1, 2), Y, reduction='none')
    later = torch.arange(1, Y.shape[1] + 1, device=Y.device) > L[:, None]
    acc = (logits.argmax(-1) == Y)[later].float().mean()
    return torch.stack((ce[~later].mean(), ce[later].mean(), acc)).tolist()

class RepeatedTokens(d2l.DataModule):
    """An endless stream of fresh repeated-token minibatches."""
    def __init__(self, Lmin, Lmax, batch_size=128, num_steps=64, vocab=64):
        super().__init__()
        self.save_hyperparameters()

    def train_dataloader(self):
        while True:
            x, _ = repeated_batch(self.batch_size, self.num_steps,
                                  self.vocab, self.Lmin, self.Lmax)
            yield x[:, :-1], x[:, 1:]

def train_repeat(model, num_steps, Lmin, Lmax, eval_every=50):
    """Train with Adam; return (first, later) copy losses per round."""
    data, device = RepeatedTokens(Lmin, Lmax), d2l.try_gpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for _ in range(num_steps // eval_every):
        d2l.train_steps(model, data, optimizer, eval_every)
        x, L = repeated_batch(256, 64, 64, Lmin, Lmax, device)
        history.append(eval_copy(model, x, L)[:2])
    return history

def drop_step(hist, eval_every=50):
    """First step at which the later-copy loss is below 1 nat, or None."""
    return next((eval_every * (k + 1) for k, (_, rep) in enumerate(hist)
                 if rep < 1), None)
```

#### A Fixed-Offset Solution <a id="subsec_fixed-offset-shortcut" name="subsec_fixed-offset-shortcut"></a>

Before testing variable periods, suppose the pattern period is fixed at
$L = 32$. A *one-block* model (`num_blks=1, bias=True`) easily achieves $100\%$
second-copy accuracy:

<a id="what-attention-computes-the-positional-shortcut-1" name="what-attention-computes-the-positional-shortcut-1"></a>

```python
model_shortcut = d2l.TinyCharLM(vocab_size=64, num_blks=1, pos='rope',
                                bias=True)
train_repeat(model_shortcut, 800, Lmin=32, Lmax=32)
first, rep, acc = eval_copy(model_shortcut, *repeated_batch(
    256, 64, 64, 32, 32, d2l.try_gpu()))
print(f'first copy {first:.2f} nats, second copy {rep:.2f} nats, '
      f'second-copy accuracy {acc:.2f}')
```

How can a single layer copy the successor when our circuit analysis argued
that content-based induction requires two layers? When $L = 32$ is constant,
the target token at position $i + 1$ always equals the token at fixed offset
$j = i - 31$. A single RoPE head with constant bias queries and keys can
attend purely by relative offset $-31$ without matching content at all
(Exercise [The shortcut without biases](#ex_what-attention-computes-shortcut-bias)). Evaluating
`model_shortcut` on patterns of period $L = 24$ (where the target lies at
offset $-23$) immediately exposes the shortcut: attention remains locked at
offset $-31$ and accuracy collapses to chance ($1/64 \approx 0.02$):

<a id="what-attention-computes-the-positional-shortcut-2" name="what-attention-computes-the-positional-shortcut-2"></a>

```python
x, L = repeated_batch(256, 64, 64, 24, 24, d2l.try_gpu())
first, rep, acc = eval_copy(model_shortcut, x, L)
with torch.inference_mode():
    m = model_shortcut.attention_weights(x[:, :-1])[0]
print(f'patterns of length 24: second-copy accuracy {acc:.2f}')
for offset in (31, 23):
    mass = m.diagonal(-offset, dim1=2, dim2=3).mean((0, 2))
    print(f'mass at offset {offset}, per head: '
          + ' '.join(f'{v:.2f}' for v in mass.tolist()))
```

#### A Two-Block Induction Circuit <a id="subsec_two-block-induction" name="subsec_two-block-induction"></a>

Sampling the pattern period uniformly from $L \in \{16, \ldots, 32\}$
eliminates any fixed-offset shortcut. We train three independent two-block
models and a one-block control (all with `bias=False`) for $5{,}000$ steps:

<a id="what-attention-computes-two-blocks-learn-to-look-things-up-1" name="what-attention-computes-two-blocks-learn-to-look-things-up-1"></a>

```python
runs = []  # (blocks, model, history): three two-block runs, one control
for num_blks in (2, 2, 2, 1):
    model = d2l.TinyCharLM(vocab_size=64, num_blks=num_blks, pos='rope')
    runs.append((num_blks, model, train_repeat(model, 5000, 16, 32)))
models_two = [model for _, model, _ in runs[:3]]
_, model_two, hist_two = runs[0]   # Run 1: maps and curves shown for it
_, model_one, hist_one = runs[3]
x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
print('blocks  first copy  later copies  accuracy  below 1 nat at step')
for num_blks, model, hist in runs:
    first, rep, acc = eval_copy(model, x, L)
    print(f'{num_blks:6d}{first:12.2f}{rep:14.2f}{acc:10.2f}'
          f'{drop_step(hist) or "never":>21}')
```

All three two-block runs achieve more than $90\%$ later-copy accuracy (losses of
roughly $0.2$--$0.4$ nats), whereas the one-block model stalls above $3$ nats
($\sim 10\%$ accuracy, only boosting the unigram set of tokens present in the
context). The first-copy loss ends slightly *above* the chance value $\log 64$
in every run. All four models have learned to favor tokens that already
occurred in the context, and in the first period this confidence is misplaced:
when a token repeats there by chance, a two-block model predicts its earlier
successor. Furthermore, the training curve exhibits an abrupt phase transition
after an initial plateau:

<a id="what-attention-computes-two-blocks-learn-to-look-things-up-2" name="what-attention-computes-two-blocks-learn-to-look-things-up-2"></a>

```python
steps = list(range(50, 5001, 50))
d2l.plot(steps, [[h[1] for h in hist_two], [h[1] for h in hist_one],
                 [h[0] for h in hist_two], [math.log(64)] * len(steps)],
         'step', 'loss (nats)',
         legend=['later copies, 2 blocks', 'later copies, 1 block',
                 'first copy, 2 blocks', 'log 64'], figsize=(5, 3))
```

### Evidence for the Circuit <a id="evidence-for-the-circuit" name="evidence-for-the-circuit"></a>

To verify whether `model_two` actually implements the two-step induction
circuit of [Figure: The induction circuit spans two layers](#fig_induction-circuit), we inspect (1) its attention maps,
(2) its OV copy matrices, and (3) head ablations.

#### Attention Patterns of the Learned Heads <a id="attention-patterns-of-the-learned-heads" name="attention-patterns-of-the-learned-heads"></a>

On a test sequence of period $L = 24$, our circuit predicts that at least one
block-1 head should attend one position back ($j = i - 1$), and block-2 heads
should attend to the induction target $j = i + 1 - L = i - 23$ once $i \ge
24$:

<a id="what-attention-computes-the-heads-caught-in-the-act-1" name="what-attention-computes-the-heads-caught-in-the-act-1"></a>

```python
x, L = repeated_batch(1, 64, 64, 24, 24, d2l.try_gpu())
with torch.inference_mode():
    maps = torch.stack(model_two.attention_weights(x[:, :-1]))
d2l.show_heatmaps(maps[:, 0], xlabel='key position',
                  ylabel='query position',
                  titles=[f'head {h}' for h in range(4)],
                  figsize=(9, 4.5), cmap='Blues')
```

To quantify both roles across variable pattern lengths $L \in \{16, \ldots,
32\}$ and across all three runs, `head_scores` computes each head's mean
attention weight on the previous token ($j = i - 1$) and on the induction
target ($j = i + 1 - L$ for $i \ge L$):

<a id="what-attention-computes-the-heads-caught-in-the-act-2" name="what-attention-computes-the-heads-caught-in-the-act-2"></a>

```python
@torch.inference_mode()
def head_scores(model, x, L):
    """Mean attention on the previous token and on the induction target:
    shape (blocks, 2, heads)."""
    maps = torch.stack(model.attention_weights(x[:, :-1]))
    i = torch.arange(maps.shape[-1], device=x.device)
    tgt = i + 1 - L[:, None]               # Induction target of query i
    is_tgt = i == tgt[..., None]           # (batch, query, key)
    valid = tgt >= 1                       # Query token occurred before
    prev = maps.diagonal(-1, dim1=3, dim2=4).mean((1, 3))
    ind = (maps * is_tgt[:, None]).sum(-1)  # (blocks, batch, heads, query)
    ind = (ind * valid[:, None]).sum((1, 3)) / valid.sum()
    return torch.stack((prev, ind), 1)

x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
all_scores = [head_scores(model, x, L) for model in models_two]
scores = all_scores[0]  # Run 1, whose maps are shown above
for r, run_scores in enumerate(all_scores):
    for b, rows in enumerate(run_scores.tolist()):
        for name, row in zip(('previous', 'induction'), rows):
            print(f'run {r + 1}, block {b + 1}, {name:<9}: '
                  + ' '.join(f'{v:.2f}' for v in row))
```

In every run, between one and three block-1 heads specialize as previous-token heads,
while block-2 heads concentrate attention on the induction target $j = i + 1
- L$.

#### The Copy Matrix <a id="the-copy-matrix" name="the-copy-matrix"></a>

Attending to position $j$ predicts $x_j$ only if block 2's OV circuit boosts
the logit of token $x_j$. Let

$$
C_{ab} = \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\, \bar{\mathbf{h}}_a
$$

<p align="right">(10.7.4)</p>

<a id="eq_copy-matrix" name="eq_copy-matrix"></a>

denote the logit boost assigned to token $b$ when the summed OV circuit of a
block reads the mean residual-stream vector $\bar{\mathbf{h}}_a$ at positions
holding token $a$ (or the raw embedding $\mathbf{e}_a$). A copying OV circuit
has its row maximum on the diagonal ($b = a$) across nearly all $64$ rows
(versus $1/64 \approx 0.02$ by chance):

<a id="what-attention-computes-copy-matrix-definitions" name="what-attention-computes-copy-matrix-definitions"></a>

```python
def circuits(model, blk):
    """W_QK and W_OV of every head of block blk, each (heads, D, D)."""
    # nn.Linear stores its weight as (output, input), the orientation of the
    # column-vector equations, so no transpose is needed
    W_qkv = model.blks[blk]['qkv'].weight           # (3D, D): W_q; W_k; W_v
    W_o = model.blks[blk]['proj'].weight            # (D, D): heads in columns
    H, D = model.num_heads, W_o.shape[0]
    W_q, W_k, W_v = W_qkv.reshape(3, H, D // H, D)  # Each (H, d_h, D)
    W_QK = W_q.mT @ W_k
    W_OV = W_o.reshape(D, H, D // H).transpose(0, 1) @ W_v
    return W_QK, W_OV

@torch.inference_mode()
def copy_matrix(model, blk, X=None):
    """C[a, b] = e_b^T W_OV h_a: W_OV summed over the heads of blk, h_a the
    mean stream vector entering blk at the positions of token a in X, or the
    embedding e_a if X is None."""
    E = h = model.token_emb.weight
    if X is not None:
        S = model.stream(X, blk)[0]            # The stream entering blk
        h = torch.zeros_like(E).index_add_(0, X.flatten(), S.flatten(0, 1))
        h = h / torch.bincount(X.flatten(), minlength=len(E))[:, None]
    W_OV = circuits(model, blk)[1].sum(0)
    return h @ W_OV.T @ E.T

def diagonal_share(C):
    """Fraction of the rows of C whose largest entry is on the diagonal."""
    rows = torch.arange(len(C), device=C.device)
    return float((C.argmax(-1) == rows).float().mean())
```

Evaluating `diagonal_share(copy_matrix(...))` across all three two-block training runs (both on the mean block-1 residual stream $\bar{\mathbf{h}}_a$ and on raw token embeddings $\mathbf{e}_a$) as well as on the one-block control model shows that the OV circuit forms a near-diagonal copying matrix:

<a id="what-attention-computes-the-circuit-is-in-the-weights" name="what-attention-computes-the-circuit-is-in-the-weights"></a>

```python
x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
print('rows whose largest entry is the diagonal (chance 1/64)')
print(f'{"":<32}   run 1   run 2   run 3')
for name, X in (('2 blocks, block 2, mean stream', x),
                ('2 blocks, block 2, embeddings', None)):
    shares = [diagonal_share(copy_matrix(m, 1, X)) for m in models_two]
    print(f'{name:<32}' + ''.join(f'{v:8.2f}' for v in shares))
print(f'{"1 block, mean stream":<32}'
      f'{diagonal_share(copy_matrix(model_one, 0, x)):8.2f}')
d2l.show_heatmaps(copy_matrix(model_two, 1, x)[None, None].cpu(),
                  xlabel='logit boosted', ylabel='token attended to',
                  figsize=(3.6, 3.6), cmap='Blues')
```

Notice two instructive subtleties: (1) the one-block control *also* learns a
diagonal OV copy matrix, showing that OV copying without QK K-composition
does not retrieve in-context successors (see Exercise
[K-composition in the weights](#ex_what-attention-computes-k-composition)); and (2) block 2 copies
more reliably from the block-1 stream $\bar{\mathbf{h}}_a$ than from raw
embeddings $\mathbf{e}_a$ alone, where the diagonal share varies widely from
run to run.

#### Head Ablation <a id="subsec_head-ablation" name="subsec_head-ablation"></a>

To test causal necessity, `ablate` zeroes out the output-projection slice
$\mathbf{W}_o^m$ of selected heads in a block. We compare removing block 1's
previous-token heads (score $> 0.2$), removing block 1's remaining heads, and
cumulatively removing block 2's induction heads from strongest to weakest:

<a id="what-attention-computes-head-ablation-1" name="what-attention-computes-head-ablation-1"></a>

```python
def ablate(model, blk, heads):
    """Copy of model with the given heads of block blk removed."""
    model = copy.deepcopy(model)
    W_o = model.blks[blk]['proj'].weight   # (D, D): heads side by side
    with torch.no_grad():
        W_o.view(W_o.shape[0], model.num_heads, -1)[:, heads] = 0
    return model
```

Applying `ablate` across all three trained two-block models quantifies how much later-copy cross-entropy and copy accuracy degrade when we remove block 1's previous-token heads versus block 2's top induction heads:

<a id="what-attention-computes-head-ablation-2" name="what-attention-computes-head-ablation-2"></a>

```python
x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
H, table = model_two.num_heads, {}  # Variant: (loss, accuracy) per run
for r, (model, s) in enumerate(zip(models_two, all_scores)):
    prev = [h for h in range(H) if s[0, 0, h] > 0.2]  # Previous-token heads
    rest = [h for h in range(H) if h not in prev]
    order = s[1, 1].argsort(descending=True).tolist()  # Strongest first
    print(f'run {r + 1}: block 1 previous-token heads {prev}, others {rest}')
    variants = {'none': model,
                'block 1, previous-token heads': ablate(model, 0, prev),
                'block 1, all other heads': ablate(model, 0, rest)}
    for k in range(1, H + 1):
        variants[f'block 2, top {k} induction'] = ablate(model, 1, order[:k])
    for name, variant in variants.items():
        table.setdefault(name, []).append(eval_copy(variant, x, L)[1:])
table['one-block model'] = [eval_copy(model_one, x, L)[1:]]
print(f'{"heads removed":<31}later-copy loss / accuracy: run 1, 2, 3')
for name, cols in table.items():
    print(f'{name:<31}'
          + ''.join(f'{rep:7.2f} /{acc:5.2f}' for rep, acc in cols))
```

Ablating block 1's previous-token heads collapses later-copy accuracy to
less than $0.2$, the level of the one-block model, confirming their necessity. Interestingly, ablating block 1's
*other* heads also breaks retrieval: because `copy_matrix` relied on block 1's
transformed stream (and zero-ablation shifts stream norms in an unnormalized
network; see Exercise [Zero and mean ablation](#ex_what-attention-computes-circuit-ablation) on
mean ablation), block 2 depends on those heads as well. In block 2, the four
heads share the induction workload redundantly, requiring multiple heads to
be ablated before accuracy drops to chance.

### In-Context Learning <a id="in-context-learning" name="in-context-learning"></a>

#### Generalization to Unseen Patterns <a id="subsec_unseen-patterns" name="subsec_unseen-patterns"></a>

Because $64^{16} \approx 8 \times 10^{28}$ possible patterns exist, every test
sequence is novel and all token pairs are equally likely across the training
distribution. The induction circuit binds each token to its successor on the
fly from a single exposure in the context window—a minimal instance of
*in-context learning*:

<a id="what-attention-computes-completing-patterns-it-has-never-seen" name="what-attention-computes-completing-patterns-it-has-never-seen"></a>

```python
x, L = repeated_batch(512, 64, 64, 24, 24, d2l.try_gpu())
with torch.inference_mode():
    acc = (model_two(x[:, :-1]).argmax(-1) == x[:, 1:]).float().mean(0)
d2l.plot([torch.arange(1, 64), [24, 24]], [acc.cpu(), [0, 1]],
         'target position', 'accuracy', fmts=('-', 'k:'))
```

Accuracy jumps from $1/64$ on the first copy (and at the restart boundary
$t = 24$, where content matching has not yet seen a repeated token) to
about $0.8$ at position $25$ and above $0.9$ a few positions later.

What accounts for the remaining error after the restart? When a
token appears $K > 1$ times within the $L$-token pattern with different
successors, matching on the current token alone is ambiguous: choosing
uniformly among the $K$ occurrences succeeds with probability $1/K$. For
$L = 24$ and $p = 1/64$, a token repeats in the pattern with probability
$1 - (63/64)^{23} \approx 0.30$, and uniform single-token matching predicts
an overall accuracy of

$$
\mathbb{E}\left[\frac{1}{K}\right] = \frac{1 - (1 - p)^L}{L p} \approx 0.84, \qquad p = \frac{1}{64},
$$

and $\approx 0.47$ on repeated tokens alone. Splitting test positions by
$K = 1$ (unique) versus $K > 1$ (repeated) shows that the three runs reach
$0.97$ or more on unique tokens and roughly $0.7$--$0.9$ on repeated tokens, well
above the $0.47$ single-token baseline. A plausible reason, which we do not
test here, is that the model also matches longer $n$-gram context and prefers
certain RoPE offsets (Exercise [Paths through two blocks](#ex_what-attention-computes-paths)):

<a id="what-attention-computes-generalization-to-unseen-patterns-1" name="what-attention-computes-generalization-to-unseen-patterns-1"></a>

```python
period, num_steps = 24, 64
x, _ = repeated_batch(512, num_steps, 64, period, period, d2l.try_gpu())
pattern = x[:, :period]
K = (pattern[:, :, None] == pattern[:, None, :]).sum(-1)  # Count in pattern
K = K[:, torch.arange(period, num_steps - 1) % period]  # Current token
parts = (K == 1, K > 1, K > 0)           # Unique, repeated, all
rows = {'share of targets': [p.float().mean() for p in parts],
        'single-token match': [(1 / K[p]).mean() for p in parts]}
for r, model in enumerate(models_two):
    with torch.inference_mode():
        hit = (model(x[:, :-1]).argmax(-1) == x[:, 1:])[:, period:]
    rows[f'run {r + 1} accuracy'] = [hit[p].float().mean() for p in parts]
print(f'{"current token":<18}   unique repeated      all')
for name, row in rows.items():
    print(f'{name:<18}' + ''.join(f'{v:9.2f}' for v in row))
```

#### Induction Heads in Larger Models <a id="subsec_induction-larger-models" name="subsec_induction-larger-models"></a>

Olsson et al. (2022) demonstrated that induction heads form
during an abrupt phase transition in language models across scales, coinciding
with the emergence of general in-context learning (Exercise
[Induction heads in text](#ex_what-attention-computes-text)). Beyond copying and fuzzy pattern
completion, attention layers can also implement in-context gradient steps on
regression tasks (Exercise
[A head that takes a gradient step](#ex_what-attention-computes-in-context-regression),
(Oswald et al., 2023)), although whether pretrained
language models learn in context this way is disputed
(Shen et al., 2024).

Our analysis leaned on a model with no normalization and no MLP, and a real
transformer block ([Chapter 11](17_chapter_transformers.md#chap_transformers)) has both. Each changes the
method without changing the idea. Layer normalization rescales the stream by
its own norm, so the map from stream to logits is linear only once that scale
is held fixed; circuit analyses freeze it at its observed value and treat the
rest as before. MLPs add paths that pass through no attention pattern, and a
head's output may be rewritten by an MLP before a later head reads it. Finally,
induction heads in trained language models match fuzzily: they complete
$[\mathrm{A}^*][\mathrm{B}^*] \ldots [\mathrm{A}] \to [\mathrm{B}]$ for tokens
that are merely similar, not identical, to the ones seen earlier.

### Attention Weights as Explanations <a id="attention-weights-as-explanations" name="attention-weights-as-explanations"></a>

Our investigation illustrates why attention heatmaps alone are insufficient as
mechanistic explanations:

* **Important heads can have unremarkable maps:** Block 1's non-previous-token
  heads looked inert in the heatmaps, yet ablating them broke block 2's
  retrieval.
* **Sharp maps can have negligible effect:** In pretrained language models,
  idle heads frequently place most of their weight on the first token (an
  *attention sink*), whose OV vector has near-zero norm
  (Xiao et al., 2024; Gu et al., 2025).

[Table: Evidence for the induction-head interpretation, by level](#tab_induction-evidence) summarizes the hierarchy of evidence used to
validate the induction circuit.

Evidence for the induction-head interpretation, by level.

<a id="tab_induction-evidence" name="tab_induction-evidence"></a>

| check in this section | evidence level | supported conclusion | remaining limitation |
|:--|:--|:--|:--|
| later-copy loss | behavioral | two blocks solve the repeated-token task, one does not | identifies no component |
| period change | input intervention | the fixed-period model uses position, not content | changes the task as well as the input |
| head scores | activation | heads attend with the predicted offsets | omits the value transformation |
| copy matrix | weights and mean activations | block 2's OV circuits copy tokens | also present in a model that does not retrieve |
| head ablation | component intervention | later-copy prediction needs all of block 1, not only its previous-token heads, and block 2's induction heads | zeroing moves the stream off its training distribution |

### Summary <a id="summary-7" name="summary-7"></a>

Each attention head acts on the residual stream through two matrices of rank at most $d_h$: a **QK circuit** $\mathbf{W}_q^\top \mathbf{W}_k$ governing where it attends and an **OV circuit** $\mathbf{W}_o \mathbf{W}_v$ governing what vector it writes to the destination position. A single attention layer can represent bigrams and skip-trigrams (including single-token copying), whereas completing novel in-context patterns $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$ requires at least two layers so that a **previous-token head** and a match-and-copy **induction head** can compose through the residual stream. Trained on repeated random patterns of variable period, a two-block model undergoes a sharp phase transition to more than $90\%$ in-context accuracy, whereas a fixed period allows a one-block model to exploit a brittle positional shortcut. Establishing what a head computes in practice therefore requires combining attention-pattern probes, OV weight inspection, and causal head ablations.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_what-attention-computes-tied-bigrams" name="ex_what-attention-computes-tied-bigrams"></a>**Tied bigrams.** With zero blocks, the logit of token $b$ after token
   $a$ is $\mathbf{e}_b^\top \mathbf{e}_a$, so the geometry of the
   embeddings alone fixes which successor the model prefers. Call $b$ the
   *top successor* of $a$ when $\mathbf{e}_b^\top \mathbf{e}_a$ is the
   largest logit of that row, and assume that there are no ties.
    1. Show that if all embeddings have the same norm, the top successor of
       every token is the token itself.
    1. Drop the equal-norm assumption. Show that a token $b \neq a$ can be
       the top successor of $a$ only if $\|\mathbf{e}_b\| >
       \|\mathbf{e}_a\|$, and conclude that the top successors cannot form a
       cycle $a_1 \to a_2 \to \cdots \to a_k \to a_1$ with $k \geq 2$.
    1. Suppose that in a corpus the most frequent successor of the
       character `t` is `h`, that of `h` is `e`, that of `e` is the space,
       and that of the space is `t`. Show that no zero-block model
       reproduces all four as top successors, however long it is trained.
    1. In a one-block model, every head at the first position attends only
       to that position. Write the logits there as $\mathbf{E}\mathbf{M}
       \mathbf{e}_{x_0}$ for a matrix $\mathbf{M}$ built from the OV
       circuits, and explain why neither constraint of the previous parts
       applies to $\mathbf{E}\mathbf{M}\mathbf{E}^\top$.

1. <a id="ex_what-attention-computes-paths" name="ex_what-attention-computes-paths"></a>**Paths through two blocks.** Fix the attention patterns of a model with
   $N$ blocks of $H$ heads on a sequence of $T$ tokens, and write
   $\mathbf{A}^{\ell m}$ for the $T \times T$ matrix with entries
   $\alpha_{ij}^{\ell m}$.
    1. Expand the logits of [Eq. 10.7.2](#eq_stream-update) for $N = 2$ into a
       sum of path terms. Show that the path through head $m$ of block 1 and
       head $m'$ of block 2 acts like a single head with pattern
       $\mathbf{A}^{2m'}\mathbf{A}^{1m}$ and OV circuit
       $\mathbf{W}_{\mathrm{OV}}^{2m'}\mathbf{W}_{\mathrm{OV}}^{1m}$, and
       bound the rank of that circuit.
    1. Count the path terms for $N$ blocks, and evaluate the count for
       `model_two`.
    1. In a trained model the patterns of block 2 are not fixed: they depend
       on $\mathbf{h}^{(1)}$ through the QK circuit of block 2. Substitute
       $\mathbf{h}_i^{(1)}$ and $\mathbf{h}_j^{(1)}$ into the score of
       [Eq. 10.7.1](#eq_qkov) and sort the terms by whether the query side, the
       key side, or both contain the output of a block-1 head. These terms
       are called *Q-composition* and *K-composition*, and the path of the
       first part is *V-composition* (Elhage et al., 2021).
       Which kind of term does the induction circuit of
       [Figure: The induction circuit spans two layers](#fig_induction-circuit) rely on?
    1. Show that two blocks can match on the two-token prefix
       $(x_{i-1}, x_i)$ when block 1 contains heads that attend to offsets
       $-1$ and $-2$, and name the composition term that carries each half
       of the match.

1. <a id="ex_what-attention-computes-shortcut-bias" name="ex_what-attention-computes-shortcut-bias"></a>[code] **The shortcut without biases.** The fixed-offset model of
   [A Fixed-Offset Solution](#subsec_fixed-offset-shortcut) has projection biases.
    1. Let a head's query and key before rotation be the same constant
       vectors $\mathbf{q}$ and $\mathbf{k}$ at every position. Show with
       $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ that the score
       depends only on the offset $j - i$, and explain how $\mathbf{q}$ and $\mathbf{k}$ can be chosen
       so that the score is largest at offset $-31$.
    1. Without biases, every query and key is a linear function of the
       stream. What must the token embeddings contain for a head to produce
       nearly constant queries and keys?
    1. Train the one-block model of the text with `bias=False` three times
       and report the second-copy accuracy and each head's attention at
       offset 31. How reliably does the shortcut form without biases, and
       does it survive the period-24 probe?

1. **Weights that change nothing.** The output of a head at query $i$ is
   $\mathbf{W}_{\mathrm{OV}} \sum_j \alpha_{ij}\, \mathbf{h}_j$ by
   [Eq. 10.7.2](#eq_stream-update), and the softmax makes every weight
   $\alpha_{ij}$ on an unmasked key positive. Jain & Wallace (2019)
   found that in trained text classifiers quite different attention
   distributions often leave the prediction unchanged, and concluded that
   attention weights do not explain predictions.
    1. Show that the attention distributions over $n$ keys that give the
       same head output as $\boldsymbol{\alpha}_i$ contain, around
       $\boldsymbol{\alpha}_i$, a piece of an affine subspace of dimension
       at least $n - 1 - d_h$. Evaluate the bound for the last query of a
       63-token input to `model_two`.
    1. The alternatives of the first part are constructed for one input at
       a time, as are those of Jain & Wallace (2019).
       Wiegreffe & Pinter (2019) argued that an alternative counts
       against an explanation only if a single trained model produces such
       alternatives on every input while making nearly the same
       predictions. Explain why the dimension count of the first part says
       nothing about whether such a model exists, and describe an
       experiment that would decide it for `model_two`.

1. <a id="ex_what-attention-computes-circuit-ablation" name="ex_what-attention-computes-circuit-ablation"></a>[code] **Zero and mean ablation.** The ablations of
   [Head Ablation](#subsec_head-ablation) set a head's output to zero.
    1. Explain why zeroing a head's columns of `proj` removes exactly that
       head's contribution to the residual stream. When a block-1 head is
       removed, which attention patterns stay unchanged and which can
       change?
    1. A head's output is never zero in training, so zeroing moves the
       stream to states the model has not seen. *Mean ablation* replaces
       the output $\mathbf{o}_m$ of head $m$ by its average
       $\bar{\mathbf{o}}_m$ over positions and sequences instead. Implement
       it: build a `TinyCharLM` with `bias=True`, copy the weights of
       `model_two` into it with zero `qkv` biases, zero head $m$'s columns
       of `proj`, and set the bias of `proj` to the product of these
       columns, before zeroing, with $\bar{\mathbf{o}}_m$. Repeat the
       ablations of the text. Does removing the heads of block 1 that are
       not previous-token heads still break retrieval, and which of the
       two readings of [Head Ablation](#subsec_head-ablation) does the answer
       support?
    1. Remove the second-strongest induction head of block 2 on its own.
       Compare the sum of the two single-head increases in later-copy loss
       with the increase when both heads are removed together. What does
       the comparison say about how the heads share the work?
    1. Which limitations in [Table: Evidence for the induction-head interpretation, by level](#tab_induction-evidence) does mean
       ablation remove, and which remain?

1. <a id="ex_what-attention-computes-k-composition" name="ex_what-attention-computes-k-composition"></a>[code] **K-composition in the weights.** ● The match of the induction
   head works because the QK circuit of block 2 reads what the OV circuit
   of block 1 wrote into the stream.
    1. For every pair of head $m$ of block 1 and head $m'$ of block 2 of
       `model_two`, compute the $64 \times 64$ matrix
       $$\mathbf{E}\, \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{W}_{\mathrm{OV}}^{1m}\, \mathbf{E}^\top,$$
       whose entry $(a, b)$ scores a query token $a$ against a key whose
       predecessor was $b$. Measure the fraction of rows whose largest
       entry lies on the diagonal, as the copy test of
       [Eq. 10.7.4](#eq_copy-matrix) does for copying.
    1. Compare with the direct path $\mathbf{E}\,
       \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{E}^\top$ of the same block-2
       heads. Which pairs of heads carry the match, and do they agree with
       the attention-based scores of `head_scores`?
    1. The computation ignores the rotation that RoPE applies inside the QK
       circuit. Include the relative rotation $\mathbf{R}_{j-i}$ for a
       fixed offset, and check whether doing so at offset $-23$ changes
       the ranking of the pairs.

1. <a id="ex_what-attention-computes-in-context-regression" name="ex_what-attention-computes-in-context-regression"></a>[code] **A head that takes a gradient step.** ● Induction heads learn
   from the context by copying. A model can also infer a rule from labeled
   examples in its context. Let a sequence hold pairs $(\mathbf{x}_i,
   y_i)$, $i = 1, \ldots, n$, with standard normal $\mathbf{x}_i \in
   \mathbb{R}^p$ and $y_i = \mathbf{w}^\top \mathbf{x}_i$ for a vector
   $\mathbf{w}$ drawn afresh for every sequence, followed by a query
   $\mathbf{x}_q$ whose label is to be predicted.
    1. Show that one step of gradient descent on $\frac{1}{2}\sum_i (y_i -
       \mathbf{w}^\top \mathbf{x}_i)^2$, started at $\mathbf{w} =
       \mathbf{0}$ with learning rate $\eta$, predicts $\hat{y}_q = \eta
       \sum_i y_i\, \mathbf{x}_i^\top \mathbf{x}_q$. Read this as
       attention without a softmax: what plays the query, the keys, and the
       values? Compare it with the linear attention of
       [Section 10.6](#sec_windowed-linear-attention) with feature map
       $\phi(\mathbf{x}) = \mathbf{x}$.
    1. Give each example the token $\mathbf{z}_i = [\mathbf{x}_i; y_i] \in
       \mathbb{R}^{p+1}$ and the query the token $\mathbf{z}_q =
       [\mathbf{x}_q; 0]$. Choose the query, key, and value maps of one
       head without a softmax so that its output at the query token is
       $\hat{y}_q$. Why does it not matter that the query token also
       attends to itself? Implement the head and check it against the
       gradient step. Do the head's weights depend on $\mathbf{w}$?
    1. With $\eta = 1/n$, show that the step gives $\mathbf{w}_1 =
       \big(\frac{1}{n}\sum_i \mathbf{x}_i \mathbf{x}_i^\top\big)
       \mathbf{w}$ and that $\mathbb{E}\,\|\mathbf{w}_1 - \mathbf{w}\|^2 =
       \frac{p+1}{n}\|\mathbf{w}\|^2$. Hint: for a standard normal
       $\mathbf{x}$, $\mathbb{E}[(\mathbf{x}^\top \mathbf{w})^2
       \|\mathbf{x}\|^2] = (p+2)\|\mathbf{w}\|^2$. Conclude that the
       expected squared error of $\hat{y}_q$, relative to the variance of
       $y_q$, is $(p+1)/n$.
    1. For $p = 8$, measure the relative error over 500 sequences at $n =
       10$, 100, and 1000 and compare it with the prediction $9/n$. At $n =
       10$, how does the head compare with always predicting zero?

1. <a id="ex_what-attention-computes-text" name="ex_what-attention-computes-text"></a>[extended] **Induction heads in text.** ●●
   Olsson et al. (2022) tie the formation of induction
   heads in language models to an abrupt gain in in-context learning,
   measured as the drop in loss from early to late positions of the
   context. Test this on the byte-level model
   of [The Experiment](#subsec_pos-experiment).
    1. Train `d2l.TinyCharLM` with `pos='rope'` on the WikiText-103 bytes
       of [The Experiment](#subsec_pos-experiment) in 30 rounds of 100 steps of
       `d2l.train_steps`. After each round, record two quantities. The
       first is the largest induction-target score of a block-2 head on
       repeated random sequences over the text vocabulary with pattern
       lengths 16 to 32, computed with `head_scores`. The second is the
       in-context gain, the validation loss at target positions 0 to 15
       minus that at positions 96 to 127.
    1. Plot both quantities against the training step. Do the induction
       score and the in-context gain rise in the same window?
    1. After training, remove the block-2 heads with the highest induction
       scores with `ablate`, and measure the in-context gain and the
       validation loss again. How much of the gain do these heads carry?
    1. The repeated random sequences contain no structure besides
       repetition, while text repeats words and phrases at irregular
       distances. Which of your results would change if the text contained
       no repeated words, and why?

[Discussions](https://d2l.discourse.group/t/36773)

## Further Reading <a id="sec_attention-further-reading" name="sec_attention-further-reading"></a>

The preceding sections developed one representative design for each layer
component: softmax lookup ([Section 10.1](#sec_queries-keys-values)), scaled
dot-product scoring and masking ([Section 10.2](#sec_attention-scoring-functions)),
multi-head and grouped-query self-attention ([Section 10.3](#sec_multihead-attention)),
positional encodings ([Section 10.4](#sec_positional-information)), tiled online
softmax ([Section 10.5](#sec_attention-at-scale)), sliding-window and linear
attention ([Section 10.6](#sec_windowed-linear-attention)), and mechanistic circuits
([Section 10.7](#sec_what-attention-computes)). This section surveys closely related
variants, architectural refinements in modern open-weights models, and primary
literature.

### The Lookup and Its Normalization <a id="the-lookup-and-its-normalization" name="the-lookup-and-its-normalization"></a>

#### Attention as Associative Memory <a id="attention-as-associative-memory" name="attention-as-associative-memory"></a>

Ramsauer et al. (2021) connect softmax attention to classical
associative memories by showing that one step of softmax attention corresponds
to a single update of a continuous *modern Hopfield network* whose stored
patterns are the key/value rows. The inverse temperature ($1/\sigma^2$ in
kernel regression, $1/\sqrt{d}$ in dot-product attention) determines whether
the fixed points are individual stored patterns (high inverse temperature) or
metastable averages over multiple patterns (low inverse temperature). Using
this lens, they observe that early layers in pretrained encoders such as BERT
predominantly operate in the broad-averaging regime, whereas deeper layers
operate in the sharp-retrieval regime. Adaptive kernel bandwidths
(Silverman, 1986) correspond to query- or head-dependent softmax
temperatures.

#### Monotone Alignment <a id="monotone-alignment" name="monotone-alignment"></a>

A year before Bahdanau et al. (2014) introduced unconstrained
content-based alignment for machine translation, Graves (2013)
introduced a differentiable *monotone* location-based attention mechanism for
handwriting synthesis, parameterizing a mixture of Gaussian windows whose mean
positions advance monotonically with each pen stroke—an inductive bias suited
to speech and handwriting (Rabiner, 1993) but too
restrictive for word-order inversions in translation
([Attention as Learned Alignment](#subsec_learned-alignment)).

#### Weights That Need Not Sum to One <a id="subsec_attention-fr-sinks" name="subsec_attention-fr-sinks"></a>

Because a softmax row must sum to one, a query with no relevant keys often
dumps its probability mass onto the initial token—the *attention sink* of
[Matching the Letters of Two Words](#subsec_cross-attention-alignment) and
[Section 10.7](#sec_what-attention-computes) (see also [Axis 3: Sliding Windows and Attention Sinks](17_chapter_transformers.md#subsec_kv-cache-sinks)).
Sun et al. (2024) link attention sinks to massive outlier
activations in the residual stream that act as implicit bias terms, while
Barbero et al. (2025) argue that sinks prevent representation
collapse in deep long-context transformers by providing a no-op target.

Several recent designs relax the unit-sum constraint so heads can idle without
an input token sink:

* **Sigmoid attention** (Ramapuram et al., 2025) replaces
  the row-wise softmax with an elementwise logistic sigmoid shifted by
  $-\log n$, initializing weights near $1/(n + 1)$.
* **Gated attention** (Qiu et al., 2025), used in Qwen3-Next
  (Qwen & Team, 2025), multiplies each head's softmax output by an
  input-dependent sigmoid gate.
* **Learnable sink logits**, used in `gpt-oss` (OpenAI, 2025), append a
  trainable virtual key score to the softmax denominator with no associated
  value vector.
* **Differential attention** (Ye et al., 2025) subtracts two
  softmax distributions per head to cancel common-mode background weight on
  irrelevant keys.

### Self-Attention and Heads <a id="self-attention-and-heads" name="self-attention-and-heads"></a>

#### Origins and Head Redundancy <a id="origins-and-head-redundancy" name="origins-and-head-redundancy"></a>

Self-attention evolved from *intra-attention* recurrences
(Cheng et al., 2016), recurrence-free decomposable attention for
natural language inference (Parikh et al., 2016), and
multi-row sentence embeddings with diversity penalties
(Lin et al., 2017), before Vaswani et al. (2017)
unified projected multi-head self-attention in the Transformer.

While multiple heads are essential to overcome the single-mixture bottleneck
([Limits of a Single Head](#subsec_one-mixture-bottleneck)), trained models often exhibit
substantial head redundancy at test time: Michel et al. (2019)
and Voita et al. (2019) showed that a large fraction of
heads in BERT and NMT models can be pruned post hoc with minimal degradation,
leaving a core of positional, syntactic, and rare-word heads. In modern
architectures, parameter and cache efficiency is achieved prior to training
via grouped-query attention ([Shared Keys and Values](#subsec_kv-head-sharing),
[Shrinking the KV Cache](17_chapter_transformers.md#sec_kv-cache-reduction)).

### Positions <a id="positions" name="positions"></a>

#### Learned Relative Positions <a id="learned-relative-positions" name="learned-relative-positions"></a>

Before RoPE, relative offsets were injected via trainable per-offset key
embeddings (Shaw, 2018), skew-indexed relative logits in the Music
Transformer (Huang, 2018), or logarithmic distance-bucket scalar
biases in T5 (Raffel, 2020). ALiBi replaced learned buckets with
fixed linear slopes, and RoPE achieved exact offset-only score dependence via
parameter-free coordinate rotations.

#### RoPE in Trained Models <a id="subsec_attention-fr-rope" name="subsec_attention-fr-rope"></a>

Open-weights models have progressively increased the RoPE base frequency $b$
to support longer contexts: from $b = 10^4$ in Llama 2 to $5 \times 10^5$ in
Llama 2 Long (Xiong et al., 2024) and Llama 3
(Grattafiori et al., 2024), and $10^6$ in the global layers of
Gemma 3 (Gemma & Team, 2025). Increasing $b$ shifts more coordinate pairs
into the slow regime whose wavelength exceeds the training window
([Extending a Trained Model's Context](#subsec_pos-context-extension)).
Barbero et al. (2025) show that trained models
use high-frequency RoPE pairs for positional heads (such as previous-token
heads) and low-frequency pairs as nearly position-invariant semantic
channels—motivating *p-RoPE*, which zeroes out the lowest frequencies entirely
so semantic channels do not drift at extreme distances. For post-training
context extension beyond YaRN (Peng et al., 2024), *LongRoPE*
(Ding et al., 2024) uses evolutionary search over per-dimension
rescale factors to extend context windows up to 2M tokens.

#### Length Generalization and Long-Context Utilization <a id="length-generalization-and-long-context-utilization" name="length-generalization-and-long-context-utilization"></a>

Chi et al. (2023) analyze ALiBi's effective receptive field,
corroborating our finding in [The Experiment](#subsec_pos-experiment) that flat
perplexity extrapolation reflects local windowing rather than long-range
retrieval. For causal models without positional encodings (NoPE,
(Haviv et al., 2022)), Wang et al. (2024) show that
attention entropy grows with sequence length and can be counteracted by
per-head temperature scaling—a mechanism used at inference time in the NoPE
global layers of Llama 4 (Meta, 2025). Finally, low aggregate perplexity
on long documents does not guarantee effective retrieval across the full
window: Liu et al. (2024) demonstrate a *"lost in the middle"*
phenomenon where accuracy drops significantly when relevant facts appear in
the middle of a long context rather than near the start or end.

### Cost <a id="cost" name="cost"></a>

#### Early Linear-Complexity Approximations <a id="early-linear-complexity-approximations" name="early-linear-complexity-approximations"></a>

Prior to FlashAttention, numerous architectures approximated the $n \times n$
attention matrix: *Performer* (Choromanski et al., 2021)
used positive orthogonal random features to approximate the exponential
kernel; *Linformer* (Wang et al., 2020) applied low-rank sequence
projections; *Reformer* (Kitaev et al., 2020) used
locality-sensitive hashing; and *Longformer* (Beltagy, 2020) and
*Sparse Transformer* (Child, 2019) combined local windows with
strided or global tokens (surveyed by Tay et al. (2020)).

#### Windows and Content-Adaptive Sparsity in Released Models <a id="windows-and-content-adaptive-sparsity-in-released-models" name="windows-and-content-adaptive-sparsity-in-released-models"></a>

While Mistral 7B (Jiang et al., 2023) applied sliding
windows in every layer (later dropped in (Mistral & AI, 2023)), subsequent
architectures interleave local windows with periodic global layers: 1:1 in
Gemma 2 (Gemma & Team, 2024), 5:1 in Gemma 3 ($w = 1{,}024$,
(Gemma & Team, 2025)), 1:1 with $w = 128$ in `gpt-oss`
(OpenAI, 2025), and chunked local layers paired with NoPE global layers
in Llama 4 (Meta, 2025).

Beyond fixed positional windows, hardware-aligned *content-based sparse
attention* has emerged for long-context training and decoding, including *Native Sparse Attention*
(NSA, (Yuan et al., 2025)), *Mixture of Block Attention* (MoBA,
(Lu et al., 2025)), and *DeepSeek Sparse Attention*
(Liu et al., 2025).

#### FlashAttention-2, FlashAttention-3, and FlexAttention <a id="flashattention-2-flashattention-3-and-flexattention" name="flashattention-2-flashattention-3-and-flexattention"></a>

Following FlashAttention (Dao et al., 2022), *FlashAttention-2*
(Dao, 2024) parallelizes across the query sequence dimension and defers
normalization until the end of the key loop. On Hopper GPUs, *FlashAttention-3*
(Shah et al., 2024) overlaps asynchronous Tensor Core matrix
multiplications with warp-specialized softmax exponentiation and supports FP8
via incoherent orthogonal pre-rotations. *FlexAttention*
(Dong et al., 2025) compiles arbitrary score-modification
closures and block masks into fused Triton kernels, while parallel KV-cache
decoding kernels split the key axis and
reduce partial $(m_B, s_B, \mathbf{o}_B)$ states via online softmax.

#### Gated Recurrences and Hybrids <a id="subsec_attention-fr-gated" name="subsec_attention-fr-gated"></a>

Modern linear-attention descendants address memory capacity via two upgrades
taught in [Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn): (1) data-dependent forget gates (*Gated
Linear Attention*, (Yang et al., 2024), [Section 12.6](18_chapter_recurrent-modern.md#sec_matrix-state))
and (2) error-correcting delta updates (*DeltaNet*,
(Schlag et al., 2021; Yang et al., 2024), and *Gated
DeltaNet*, (Yang et al., 2024), [Section 12.7](18_chapter_recurrent-modern.md#sec_deltanet)).
Production architectures combine these recurrent layers with periodic full
softmax attention layers (typically 1 in 4 to 1 in 8 layers) to preserve
exact associative recall
(Qwen & Team, 2025; Kimi & Team, 2025b; MiniMax, 2025) ([Section 12.8](18_chapter_recurrent-modern.md#sec_hybrids)).

### Circuits in Large Models <a id="circuits-in-large-models" name="circuits-in-large-models"></a>

#### Activation Patching, Superposition, and Explanation <a id="activation-patching-superposition-and-explanation" name="activation-patching-superposition-and-explanation"></a>

To go beyond zero/mean ablation ([Head Ablation](#subsec_head-ablation)), *activation
patching* substitutes activations from a clean run into a corrupted run to
isolate causal pathways (Meng et al., 2022; Wang et al., 2023),
automated via ACDC (Conmy et al., 2023) or first-order
*attribution patching*
(Nanda, 2023; Kramar et al., 2024; Zhang & Nanda, 2024; Heimersheim & Nanda, 2024).
When features outnumber residual-stream dimensions (*superposition*,
(Elhage et al., 2022)), *sparse autoencoders* and attribution
graphs disentangle polysemantic directions into monosemantic features

(Bricken et al., 2023; Cunningham et al., 2024; Ameisen et al., 2025). These interventional tools also resolve
the classical debate between Jain & Wallace (2019) and
Wiegreffe & Pinter (2019) over whether attention weights constitute
faithful explanations.

#### In-Context Learning as an Algorithm <a id="in-context-learning-as-an-algorithm" name="in-context-learning-as-an-algorithm"></a>

Alongside induction-head copying (Olsson et al., 2022),
transformers trained on in-context regression families can implement gradient
descent, ridge regression, and least-squares solvers directly in their forward
pass
(Garg et al., 2022; Oswald et al., 2023; Akyurek et al., 2023),
though the extent to which general text pretraining induces implicit gradient
descent remains debated (Shen et al., 2024).

### Recommended Resources <a id="recommended-resources" name="recommended-resources"></a>

* **Visual introductions:** 3Blue1Brown, [*Attention in Transformers,
  Step-by-Step*](https://www.3blue1brown.com/lessons/attention) (2024); Jay
  Alammar, [*The Illustrated
  Transformer*](https://jalammar.github.io/illustrated-transformer/) (2018);
  Peter Bloem, [*Transformers from
  Scratch*](https://peterbloem.nl/blog/transformers) (2019); Lilian Weng,
  [*The Transformer Family Version
  2.0*](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/)
  (2023).
* **Foundational and circuit monographs:** Elhage et al., [*A Mathematical
  Framework for Transformer
  Circuits*](https://transformer-circuits.pub/2021/framework/index.html)
  (2021); Olsson et al., [*In-Context Learning and Induction
  Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
  (2022); Weiss, Goldberg, and Yahav, [*Thinking Like
  Transformers*](https://arxiv.org/abs/2106.06981) (2021) and Sasha Rush's
  companion [*Transformer
  Puzzles*](https://github.com/srush/Transformer-Puzzles).

[Discussions](https://d2l.discourse.group/t/36852)
