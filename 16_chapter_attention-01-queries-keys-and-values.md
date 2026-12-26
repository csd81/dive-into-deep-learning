# Attention — Part 1 of 2

Part 1 of 2 of [Attention](16_chapter_attention.md).

## Queries, Keys, and Values <a id="sec_queries-keys-values" name="sec_queries-keys-values"></a>

A recurrent neural network ([Section 8.4](13_chapter_recurrent-neural-networks.md#sec_rnn)) compresses everything it has
read into a fixed-size state vector before knowing which details a later
prediction will require. For example, a recurrent model with hidden dimension
768 reading 1,024 tokens must summarize all 1,024 positions in 768 numbers.

A database avoids premature compression by storing records verbatim and
deciding what to retrieve only when a query arrives. However, an exact
database lookup is discontinuous: given key--value pairs
$\mathcal{D}=\\{(2,10),(5,20)\\}$, the exact query $q=5$ returns $20$, whereas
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

Let $\mathcal{D} \stackrel{\textrm{def}}{=} \\{(\mathbf{k}\_1, \mathbf{v}\_1),
\ldots, (\mathbf{k}\_m, \mathbf{v}\_m)\\}$ be a database of $m$ key--value pairs
with keys $\mathbf{k}\_i \in \mathbb{R}^{d}$ and values $\mathbf{v}\_i \in
\mathbb{R}^{d\_v}$. Given a query $\mathbf{q} \in \mathbb{R}^{d}$, *attention
pooling* returns a weighted sum of the values:

$$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum\_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}\_i) \mathbf{v}\_i,$$

<p align="right">(10.1.1)</p>

<a id="eq_attention_pooling" name="eq_attention_pooling"></a>

where $\alpha(\mathbf{q},\mathbf{k}\_i) \ge 0$ and $\sum\_{i=1}^m
\alpha(\mathbf{q},\mathbf{k}\_i) = 1$. The output is therefore a convex
combination of the values, interpolating between exact lookup (a one-hot
weight vector) and average pooling (uniform weights $1/m$).

To map arbitrary real-valued compatibility scores $a(\mathbf{q},
\mathbf{k}\_i)$ to convex weights, we apply the softmax function
([Section 3.1](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax)):

$$\alpha(\mathbf{q}, \mathbf{k}\_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}\_i))}{\sum\_j \exp(a(\mathbf{q}, \mathbf{k}\_j))}.$$

<p align="right">(10.1.2)</p>

<a id="eq_softmax_attention" name="eq_softmax_attention"></a>

Because $\alpha\_i = 1 / \big(1 + \sum\_{j \neq i} e^{a\_j - a\_i}\big)$, the
weights depend only on score differences $a\_j - a\_i$ and are invariant to
adding a constant across all keys. Both the softmax and the linear
combination are differentiable with respect to $\mathbf{q}$, $\mathbf{k}\_i$,
and $\mathbf{v}\_i$.

As a concrete vector example, take $a(\mathbf{q}, \mathbf{k}) = -\\|\mathbf{q}
{} - \mathbf{k}\\|^2$ with query $\mathbf{q} = (1, 1)$, keys $\mathbf{k}\_1 = (1,
1)$, $\mathbf{k}\_2 = (2, 1)$, $\mathbf{k}\_3 = (0, 0)$, and values
$\mathbf{v}\_1 = (1, 3)$, $\mathbf{v}\_2 = (0, 0)$, $\mathbf{v}\_3 = (4, 1)$.
The scores are $0$, $-1$, and $-2$, yielding softmax weights
$(1, e^{-1}, e^{-2}) / (1 + e^{-1} + e^{-2}) \approx (0.67, 0.24, 0.09)$ and
output

$$\mathbf{o} = 0.67\\,(1, 3) + 0.24\\,(0, 0) + 0.09\\,(4, 1) \approx (1.0, 2.1).$$

Notice two properties illustrated in Figure: Soft lookup of the query $\mathbf{q} = (1, 1)$ in three key--value…. First, even though
$\mathbf{k}\_1$ matches $\mathbf{q}$ exactly, it receives only two-thirds of
the weight; scaling the scores by a factor of $10$ (to $0, -10, -20$)
concentrates $99.995\\%$ of the weight on $\mathbf{k}\_1$. Thus the magnitude
of the scores governs how sharply the softmax commits. Second, although
$\mathbf{v}\_2 = (0, 0)$ adds zero to the sum, its $0.24$ weight still pulls
the output toward the origin by diluting the other values.

![Soft lookup of the query $\mathbf{q} = (1, 1)$ in three key--value pairs, with keys $(1, 1)$, $(2, 1)$, $(0, 0)$ and values $(1, 3)$, $(0, 0)$, $(4, 1)$. The scores $s\_i = -\\|\mathbf{q} - \mathbf{k}\_i\\|^2$ become softmax weights $\alpha\_i$ that sum to one (left), and the output $\mathbf{o} \approx (1.0, 2.1)$ is the weighted sum of the values, a point inside the triangle whose corners are the values (right).](img/mdl-attention-soft-lookup.svg)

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
the Gaussian kernel with *bandwidth* $\sigma \gt  0$,

$$K(\mathbf{q}, \mathbf{k}) = \exp\left(-\frac{\\|\mathbf{q} - \mathbf{k}\\|^2}{2\sigma^2}\right),$$

normalizing across keys yields the *Nadaraya--Watson estimator*:

$$f(\mathbf{q}) = \sum\_i \mathbf{v}\_i \frac{K(\mathbf{q}, \mathbf{k}\_i)}{\sum\_j K(\mathbf{q}, \mathbf{k}\_j)}.$$

<p align="right">(10.1.3)</p>

<a id="eq_nadaraya-watson" name="eq_nadaraya-watson"></a>

For any strictly positive kernel, [Eq. 10.1.3](#eq_nadaraya-watson) is softmax
attention [Eq. 10.1.2](#eq_softmax_attention) with score $a(\mathbf{q}, \mathbf{k})
= \log K(\mathbf{q}, \mathbf{k})$. For the Gaussian kernel, $a(\mathbf{q},
\mathbf{k}) = -\\|\mathbf{q} - \mathbf{k}\\|^2 / (2\sigma^2)$, which recovers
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
approach $1/n$ (the global sample mean). We plot $\sigma \in \\{0.1, 0.5,
2.0\\}$ below.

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
   $\mathbf{v}\_2 = (0, 0)$ in our vector example) or lies in the null space
   of downstream projections. Verifying a head's causal role requires
   interventional experiments ([Section 10.7](16_chapter_attention-02-positional-information.md#sec_what-attention-computes)).
2. **Fixed kernels enforce a static similarity metric:** In
   [Eq. 10.1.3](#eq_nadaraya-watson), every query uses the same Euclidean distance
   in input space. In sequence modeling, however, relevance is context- and
   task-dependent—a verb may need its syntactic subject several tokens away.
   Learned attention layers therefore project inputs into trainable query,
   key, and value spaces before scoring.

### Summary <a id="summary" name="summary"></a>

Attention pooling computes a convex combination of value vectors $\sum\_i \alpha(\mathbf{q}, \mathbf{k}\_i)\mathbf{v}\_i$, whose softmax weights $\alpha(\mathbf{q}, \mathbf{k}\_i)$ interpolate smoothly between exact dictionary lookup and uniform average pooling. Unlike a fixed-size recurrent state, attention accesses all stored key–value pairs directly using a rule independent of the number of pairs $m$, while working memory grows linearly with $m$. Nadaraya–Watson kernel regression corresponds to attention pooling with a fixed Euclidean similarity kernel whose bandwidth $\sigma$ acts as a softmax temperature governing the bias–variance trade-off. Although attention heatmaps visualize query–key alignments, moving beyond fixed input-space distance requires trainable projections and learned scoring functions.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_queries-keys-values-average-two-values" name="ex_queries-keys-values-average-two-values"></a>**An average of two values.** Let the keys $\mathbf{k}\_1, \ldots,
   \mathbf{k}\_m$ be orthonormal and let the score be $a(\mathbf{q},
   \mathbf{k}) = \mathbf{q}^\top \mathbf{k}$ with the weights
   of [Eq. 10.1.2](#eq_softmax_attention).
    1. For the query $\mathbf{q} = c\\,(\mathbf{k}\_a + \mathbf{k}\_b)$ with
       $c \gt  0$, compute all $m$ weights and show that the output tends to
       $\tfrac{1}{2}(\mathbf{v}\_a + \mathbf{v}\_b)$ as $c \to \infty$.
    1. How large must $c$ be for the two selected keys to receive at least
       99% of the total weight when $m = 10$?
    1. Now let the keys be orthogonal with $\\|\mathbf{k}\_b\\| =
       2\\,\\|\mathbf{k}\_a\\|$. Find a query that again averages
       $\mathbf{v}\_a$ and $\mathbf{v}\_b$, and state what
       $\mathbf{q} = c\\,(\mathbf{k}\_a + \mathbf{k}\_b)$ returns instead as
       $c \to \infty$.

    *Adapted from Stanford CS224N,
    [Assignment 4](https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf),
    Problems 1(b) and 1(c).*

1. [code] **Effective number of keys.** For the weights $\alpha\_i(q)$ of
   one query, define the effective number of keys
   $n\_{\textrm{eff}}(q) = 1 / \sum\_i \alpha\_i(q)^2$.
    1. Let the values be $y\_i = g(x\_i) + \epsilon\_i$ with independent noise
       of variance $s^2$, and hold the keys fixed. Show that the variance of
       the estimate [Eq. 10.1.3](#eq_nadaraya-watson) at $q$ is
       $s^2 / n\_{\textrm{eff}}(q)$.
    1. Compute $n\_{\textrm{eff}}$ at every query in `x_val` from the weights
       that `nadaraya_watson` returns, for each bandwidth in `sigmas`, and
       plot the three curves. Then redraw the noise in `y_train` 200 times
       with `x_train` fixed, and compare the standard deviation of the
       estimate at each query with $1 / \sqrt{n\_{\textrm{eff}}(q)}$.

1. [code] **The gradient of attention.** ● Suppose that $a(\mathbf{q},
   \mathbf{k}\_i) = \mathbf{q}^\top \mathbf{k}\_i$ and that $\mathbf{k}\_i =
   \mathbf{v}\_i$ for $i = 1, \ldots, m$. Denote by $p(\mathbf{k}\_i;
   \mathbf{q})$ the distribution over keys defined by the softmax
   normalization [Eq. 10.1.2](#eq_softmax_attention).
    1. Prove that
       $\displaystyle \nabla\_{\mathbf{q}} \mathop{\textrm{Attention}}(\mathbf{q}, \mathcal{D}) = \textrm{Cov}\_{p(\mathbf{k}\_i; \mathbf{q})}[\mathbf{k}\_i].$
    1. Conclude that this Jacobian is positive semidefinite, and determine
       for which databases it is the zero matrix.
    1. Let $\mathbf{q} = c\\,\mathbf{u}$ for a fixed direction $\mathbf{u}$
       for which exactly one key attains the largest score
       $\mathbf{u}^\top \mathbf{k}\_i$. Find the limit of the Jacobian as
       $c \to \infty$, and state what it implies for training the query by
       gradient descent.
    1. Verify the identity and the limit with automatic differentiation on
       a random database with $m = 8$ and $d = 4$.

1. [code] **Soft lookup as retrieval.** ● Build a database of $m$ keys
   drawn uniformly from the unit sphere in $\mathbb{R}^{16}$, with value
   $\mathbf{v}\_i$ the one-hot indicator of index $i$, and weight them with
   the Gaussian kernel of bandwidth $\sigma$ normalized as
   in [Eq. 10.1.3](#eq_nadaraya-watson), so that the output is the vector of
   weights. Query with a noisy copy $\mathbf{q} = \mathbf{k}\_i +
   \boldsymbol{\epsilon}$ of a stored key, with $\boldsymbol{\epsilon} \sim
   \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$.
    1. Show that the largest weight goes to the key nearest the query for
       every $\sigma \gt  0$, so the bandwidth does not affect which index
       wins. It does affect how much of the weight the winner takes.
    1. Without noise, the weight on the correct key is
       $\displaystyle \alpha\_i = \frac{1}{1 + \sum\_{j \neq i} \exp\big(-\\|\mathbf{k}\_i - \mathbf{k}\_j\\|^2 / 2\sigma^2\big)}.$
       Approximate $\mathbf{k}\_i^\top \mathbf{k}\_j \approx 0$ for random
       unit vectors, so that $\\|\mathbf{k}\_i - \mathbf{k}\_j\\|^2 \approx 2$,
       and derive the bandwidth at which $\alpha\_i$ falls to $0.9$ for
       $m = 20$ and for $m = 200$. How must $\sigma$ shrink as $m$ grows?
    1. A lookup whose output the next layer can use needs most of the
       weight on one key, not merely the largest share. Call the query
       retrieved when $\alpha\_i \geq 0.5$. Sweep $\tau$ from $0$ to $1$ at
       $m = 20$ and $m = 200$, with the bandwidth from (b) for each $m$,
       and plot the retrieval accuracy against $\tau$. Compute the weights as the softmax
       [Eq. 10.1.2](#eq_softmax_attention) of the scores
       $-\\|\mathbf{q} - \mathbf{k}\_j\\|^2 / 2\sigma^2$. Explain why a larger
       $m$ lowers the accuracy at fixed $\tau$ although the distance from
       the query to the correct key is unchanged.

1. <a id="ex_queries-keys-values-learned-metric" name="ex_queries-keys-values-learned-metric"></a>[extended] **A learned metric.** ● Kernel regression with a learned
   distance (Weinberger & Tesauro, 2007) replaces the fixed similarity
   of [Eq. 10.1.3](#eq_nadaraya-watson) by a learned one. Draw $n = 200$ inputs
   $\mathbf{x}\_i$ uniformly from $[0, 5]^5$ and labels $y\_i =
   2\sin(x\_{i1}) + x\_{i1} + \epsilon\_i$ with standard Gaussian noise, so
   that only the first coordinate matters. Score a query against a key by
   $\displaystyle a(\mathbf{q}, \mathbf{k}) = -\tfrac{1}{2} \\|\mathbf{W}(\mathbf{q} - \mathbf{k})\\|^2, \qquad \mathbf{W} = \textrm{diag}(w\_1, \ldots, w\_5),$
   normalize as in [Eq. 10.1.2](#eq_softmax_attention), and fit $\mathbf{W}$ to
   the leave-one-out error, in which the estimate at $\mathbf{x}\_i$
   excludes the pair $(\mathbf{x}\_i, y\_i)$. Measure the test error on
   $1000$ fresh inputs against the noise-free function.
    1. Fit the isotropic kernel $w\_1 = \cdots = w\_5 = 1/\sigma$ by a grid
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
       by separate matrices $\mathbf{W}\_q$ and $\mathbf{W}\_k$. State two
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
a(\mathbf{q}, \mathbf{k}\_i) = -\frac{1}{2} \\|\mathbf{q} - \mathbf{k}\_i\\|^2 = \mathbf{q}^\top \mathbf{k}\_i -\frac{1}{2} \\|\mathbf{k}\_i\\|^2 -\frac{1}{2} \\|\mathbf{q}\\|^2.
$$

<p align="right">(10.2.1)</p>

<a id="eq_gaussian-expansion" name="eq_gaussian-expansion"></a>

Because $-\tfrac{1}{2}\\|\mathbf{q}\\|^2$ is constant across all keys $i$, the
softmax normalization cancels it out. If all keys have equal norm,
$-\tfrac{1}{2}\\|\mathbf{k}\_i\\|^2$ cancels as well. Dropping both norm terms
even when key norms vary yields the *dot-product score* $\mathbf{q}^\top
\mathbf{k}\_i$. Unlike the Gaussian kernel, which penalizes large
$\\|\mathbf{k}\_i\\|$, the dot product allows a key's norm to act as a multiplicative
prior: a longer key attracts larger weight from every query aligned with it
(Exercise [An average of two values](#ex_queries-keys-values-average-two-values)c).

Early neural machine translation models instead used a one-hidden-layer MLP
known as *additive attention* (Bahdanau et al., 2014):

$$a(\mathbf{q}, \mathbf{k}) = \mathbf{w}\_v^\top \tanh(\mathbf{W}\_q \mathbf{q} + \mathbf{W}\_k \mathbf{k}) \in \mathbb{R},$$

<p align="right">(10.2.2)</p>

<a id="eq_additive-attn" name="eq_additive-attn"></a>

with learned matrices $\mathbf{W}\_q \in \mathbb{R}^{r \times d\_q}$,
$\mathbf{W}\_k \in \mathbb{R}^{r \times d\_k}$, and weight vector
$\mathbf{w}\_v \in \mathbb{R}^{r}$. Although additive and dot-product scoring
have similar asymptotic operation counts ($O(nmr)$ versus $O(nmd)$ for $n$
queries and $m$ keys), additive attention must materialize an $n \times m
\times r$ tensor of hidden activations and apply $\tanh$ elementwise.
Dot-product attention computes all $n \times m$ scores in a single matrix
multiplication $\mathbf{Q}\mathbf{K}^\top$. A bilinear score is less general
than an MLP, but the loss is of no practical consequence when queries and keys
are themselves produced by learned projections
$(\mathbf{W}\_q \mathbf{q})^\top (\mathbf{W}\_k \mathbf{k})$ (see also Exercise
[Additive scores near zero](#ex_attention-scoring-additive-near-zero)).

One crucial scaling factor remains. Suppose the coordinates of $\mathbf{q},
\mathbf{k} \in \mathbb{R}^d$ are independent random variables with mean $0$
and variance $1$. Then each term $q\_j k\_j$ has mean $0$ and variance $1$, so
the sum $\mathbf{q}^\top \mathbf{k}$ has mean $0$ and variance $d$ (standard
deviation $8$ at $d = 64$). To prevent large dot products from pushing the
softmax into regions of vanishing gradients at large $d$,
Vaswani et al. (2017) divide by $\sqrt{d}$ to restore unit
variance, giving the *scaled dot-product* score:

$$a(\mathbf{q}, \mathbf{k}\_i) = \mathbf{q}^\top \mathbf{k}\_i / \sqrt{d}.$$

<p align="right">(10.2.3)</p>

<a id="eq_dot_product_attention" name="eq_dot_product_attention"></a>

Here $1/\sqrt{d}$ plays the role of the inverse temperature $1/\sigma^2$ in
[Attention Pooling with Fixed Kernels](#sec_attention-pooling), calibrated automatically to the vector width
$d$. Softmax normalization then yields the attention weights

$$\alpha(\mathbf{q}, \mathbf{k}\_i) = \mathrm{softmax}(a(\mathbf{q}, \mathbf{k}\_i)) = \frac{\exp(\mathbf{q}^\top \mathbf{k}\_i / \sqrt{d})}{\sum\_{j=1}^m \exp(\mathbf{q}^\top \mathbf{k}\_j / \sqrt{d})},$$

<p align="right">(10.2.4)</p>

<a id="eq_attn-scoring-alpha" name="eq_attn-scoring-alpha"></a>

and the output $\sum\_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}\_i)\\, \mathbf{v}\_i$.

#### A Worked Example <a id="subsec_attention-worked-example" name="subsec_attention-worked-example"></a>

Let $d = 4$ (so $1/\sqrt{d} = 1/2$) with two queries and three key--value
pairs:

$$
\begin{aligned}
\mathbf{q}\_1 &= (2, 2, 0, 0), & \mathbf{k}\_1 &= (1, 1, 0, 0), & \mathbf{v}\_1 &= (1, 0),\\
\mathbf{q}\_2 &= (0, 0, 2, 0), & \mathbf{k}\_2 &= (0, 0, 1, 1), & \mathbf{v}\_2 &= (0, 1),\\
& & \mathbf{k}\_3 &= (0, 0, 1, -1), & \mathbf{v}\_3 &= (1, 1).
\end{aligned}
$$

1. *Scores:* $\mathbf{q}\_1$ has raw dot products $(4, 0, 0)$ with the three
   keys; $\mathbf{q}\_2$ has $(0, 2, 2)$.
2. *Scaling:* Dividing by $\sqrt{4} = 2$ gives $(2, 0, 0)$ and $(0, 1, 1)$.
3. *Softmax:* $\mathbf{q}\_1$ assigns weights
   $\big(e^2/(e^2 + 2),\\, 1/(e^2 + 2),\\, 1/(e^2 + 2)\big) \approx
   (0.787, 0.107, 0.107)$; $\mathbf{q}\_2$ assigns
   $\big(1/(1 + 2e),\\, e/(1 + 2e),\\, e/(1 + 2e)\big) \approx
   (0.155, 0.422, 0.422)$.
4. *Weighted sum:* $\mathbf{o}\_1 = 0.787\\,\mathbf{v}\_1 + 0.107\\,\mathbf{v}\_2
   {} + 0.107\\,\mathbf{v}\_3 \approx (0.893, 0.213)$ and $\mathbf{o}\_2 \approx
   (0.578, 0.845)$.

Even an orthogonal key receives nonzero softmax weight ($0.107$), and keys
that tie on the active coordinates of a query ($\mathbf{k}\_2$ and
$\mathbf{k}\_3$ under $\mathbf{q}\_2$) split the remaining weight equally.
Omitting the $1/2$ scaling factor would sharpen $\mathbf{q}\_1$'s weight on
$\mathbf{k}\_1$ from $0.787$ to $e^4/(e^4 + 2) \approx 0.96$.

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
\\{4, \ldots, 512\\}$, comparing unscaled scores against scores scaled by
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
$\approx 0.2$ nats, the top key takes over $90\\%$ of the weight at random
initialization, and the Jacobian norm falls by half. Scaling by $1/\sqrt{d}$
decouples initial softmax sharpness from head width while leaving learned
projections free to sharpen weights during training (once queries and keys
align, dot products grow as $O(d)$, motivating the $1/d$ scaling in maximal
update parametrization, [Section 9.9](15_chapter_optimization-03-batch-size.md#sec_scaling)). Many recent models do not
leave the temperature to the projections at all: they normalize queries and
keys to unit length and learn the score scale as a separate parameter, a
design called *QK-norm* that we meet in [Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block).

The scaling fixes the sharpness against the width $d$ but not against the
number of keys $m$. With unit-variance scores the entropy is about $\log m -
\tfrac{1}{2}$, so the weights spread over roughly $0.6\\,m$ keys: a fixed
fraction of the context, however long it is. A lookup is diluted in the same
way. If the matching key leads each of the other $m - 1$ keys by a score gap
$g$, it receives weight $1/(1 + (m-1)e^{-g})$. A gap of $g = 9$ gives about
$0.9$ among $1{,}000$ keys and less than $0.1$ among $100{,}000$. To stay
sharp, the gap must grow like $\log m$. A model trained at one context length
therefore attends more diffusely at a longer one, which is why some models
raise the score scale with the length of the context
([Further Reading](16_chapter_attention-02-positional-information.md#sec_attention-further-reading)).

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
broadcasting (Figure: Masks compose by logical AND).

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
$\mathbf{V} \in \mathbb{R}^{m \times d\_v}$ expresses scaled dot-product
attention as two matrix multiplications and a row-wise softmax
(Figure: Shapes in scaled dot-product attention):

$$\mathrm{softmax}\left(\frac{\mathbf{Q} \mathbf{K}^\top}{\sqrt{d}}\right) \mathbf{V} \in \mathbb{R}^{n \times d\_v}.$$

<p align="right">(10.2.6)</p>

<a id="eq_softmax_QK_V" name="eq_softmax_QK_V"></a>

![Shapes in scaled dot-product attention. $\mathbf{Q}\mathbf{K}^\top/\sqrt{d}$ holds the scores of all $n \times m$ query--key pairs; masking and a softmax over each row turn them into the weights $\mathbf{A}$ (here with a causal mask, which leaves the upper triangle empty); multiplying by $\mathbf{V}$ gives one weighted sum of values per query.](img/mdl-attention-shapes.svg)

<a id="fig_attention-shapes" name="fig_attention-shapes"></a>

For batched inputs with leading batch (and head) axes, the batched matrix
product `@` operates over the last two dimensions and broadcasts leading axes
automatically. For one head of GPT-2 small ($n = m = 1{,}024$, $d = d\_v =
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
expected scaled score $\mathbb{E}[\\|\mathbf{e}\\|^2]/\sqrt{32} = \sqrt{32}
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
sequence-to-sequence RNNs ([Section 12.2](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_seq2seq)). At each decoding step, the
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
$100\\%$ accuracy, placing more than $99\\%$ of the weight on $\pi(j)$, on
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
across sequence lengths ([Section 10.4](16_chapter_attention-02-positional-information.md#sec_positional-information)).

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
       $\mathbf{q} = \mathbf{W}\_q \mathbf{x} + \mathbf{b}\_q$ and
       $\mathbf{k}\_i = \mathbf{W}\_k \mathbf{y}\_i + \mathbf{b}\_k$. Expand
       $\mathbf{q}^\top \mathbf{k}\_i$ into four terms and show that the
       weights do not depend on $\mathbf{b}\_k$. What is the gradient of the
       loss with respect to $\mathbf{b}\_k$?
    1. Through which of the four terms does $\mathbf{b}\_q$ affect the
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
       pairs and $c \lt  0$ for excluded pairs, and compose masks by adding
       their biases. Take for $c$ the most negative finite single-precision
       value, about $-3.4 \times 10^{38}$. Compute the sum of two such
       biases in single precision, and determine what the softmax returns
       for a row in which every key is excluded by both masks and for a row
       in which every key is excluded but some keys by only one mask.

1. <a id="ex_attention-scoring-entropy-of-random-scores" name="ex_attention-scoring-entropy-of-random-scores"></a>**Entropy of random scores.** ● The scaled entropy curve above
   stays near $3.7$ nats, below the uniform value $\log 64 \approx 4.16$.
   Fix one query $\mathbf{q} \in \mathbb{R}^d$ and draw $m$ keys with
   independent standard normal coordinates, as `softmax_weights` does.
    1. Show that the scaled scores $a\_i = \mathbf{q}^\top \mathbf{k}\_i /
       \sqrt{d}$ are independent normal variables with mean $0$ and variance
       $s^2 = \\|\mathbf{q}\\|^2 / d$, and compute the expected value of $s^2$
       when $\mathbf{q}$ is drawn as in `softmax_weights`.
    1. The entropy of the weights is $H = \log Z - \sum\_i \alpha\_i a\_i$ with
       $Z = \sum\_j \exp(a\_j)$. For large $m$, replace $Z/m$ and
       $\sum\_i \exp(a\_i)\\, a\_i / m$ by their expected values and derive
       $\displaystyle H \approx \log m - \frac{s^2}{2}.$
       Evaluate the approximation for $m = 64$ and $s = 1$.
    1. The approximation needs $Z$ to concentrate around its mean. Compute
       the relative standard deviation of $Z$ as a function of $s$ and $m$,
       and derive from it a condition on $s^2$ under which the approximation
       holds. Unscaled scores have $s^2 = \\|\mathbf{q}\\|^2$, whose expected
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
       this dependence scales when $\mathbf{W}\_q$ and $\mathbf{W}\_k$ are
       both multiplied by a small factor $\epsilon$.
    1. Implement the additive score for $3$ queries and $6$ keys in
       $\mathbb{R}^8$ with standard normal entries and a hidden width
       $r = 16$, drawing $\mathbf{W}\_q$, $\mathbf{W}\_k$, and $\mathbf{w}\_v$
       with standard normal entries divided by the square root of their
       input width. Multiply $\mathbf{W}\_q$ and $\mathbf{W}\_k$ by
       $\epsilon \in \\{1, 0.3, 0.1, 0.03\\}$, measure the largest difference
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
       compare the number of steps that each model needs to reach $99\\%$
       accuracy. Before training, use Exercise
       [Additive scores near zero](#ex_attention-scoring-additive-near-zero) to predict how the
       additive model starts when its projections are initialized small,
       and test the prediction.
    1. Give queries and keys the width $d \in \\{16, 256, 1024\\}$ with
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

In self-attention, each token representation $\mathbf{x}\_i \in \mathbb{R}^d$
(row $i$ of $\mathbf{X} \in \mathbb{R}^{n \times d}$) plays three distinct
roles via learned linear projections $\mathbf{W}\_q, \mathbf{W}\_k \in
\mathbb{R}^{d \times d\_h}$ and $\mathbf{W}\_v \in \mathbb{R}^{d \times d\_v}$:
the *query* $\mathbf{x}\_i\mathbf{W}\_q$ specifies what the token seeks, the
*key* $\mathbf{x}\_i\mathbf{W}\_k$ specifies what it offers to other queries,
and the *value* $\mathbf{x}\_i\mathbf{W}\_v$ specifies the content returned
when selected. Applying scaled dot-product attention yields one attention
*head* of width $d\_h$:

$$
\mathrm{softmax}\left(\frac{(\mathbf{X}\mathbf{W}\_q)(\mathbf{X}\mathbf{W}\_k)^\top}{\sqrt{d\_h}}\right)\mathbf{X}\mathbf{W}\_v \in \mathbb{R}^{n \times d\_v}.
$$

<p align="right">(10.3.1)</p>

<a id="eq_self-attention" name="eq_self-attention"></a>

#### One Head on One Sentence <a id="one-head-on-one-sentence" name="one-head-on-one-sentence"></a>

To trace [Eq. 10.3.1](#eq_self-attention) concretely, represent each word of
*"Alice gave Bob the book"* by a 9-dimensional vector concatenating a 4D
one-hot grammatical role (person, action, thing, or function word) and a 5D
one-hot word identity. Set $\mathbf{W}\_q$ and $\mathbf{W}\_k$ to read only the
4D role into $d\_h = 2$ dimensions, and $\mathbf{W}\_v$ to extract the 5D word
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
and *"the"* (Figure: One head of self-attention on "Alice gave Bob the book", with the…).

![One head of self-attention on "Alice gave Bob the book", with the hand-set maps of the code above ($d\_h = 2$). Every token emits a query, a key, and a value. The query of *gave*, $(1, 1)$, is scored against every key by $\mathbf{q} \cdot \mathbf{k}/\sqrt{2}$; the softmax turns the scores $1.41$ and $0$ into weights $0.29$ and $0.07$; the output of *gave* is the weighted sum of the values, which mark the five words.](img/mdl-attention-self-attention.svg)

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

Why use separate matrices $\mathbf{W}\_q$ and $\mathbf{W}\_k$? If a single
projection $\mathbf{u}\_i = \mathbf{x}\_i\mathbf{W}$ served as both query and
key, the score matrix $s\_{ij} = \mathbf{u}\_i^\top \mathbf{u}\_j / \sqrt{d\_h}$
would be symmetric and positive semidefinite, satisfying $s\_{ij} \le
\sqrt{s\_{ii}\\, s\_{jj}} \le \max(s\_{ii}, s\_{jj})$ by Cauchy--Schwarz. Two
things are then impossible. A verb could not seek a noun more strongly than
the noun seeks the verb, since $s\_{ij} = s\_{ji}$. And two tokens could never
each score the other above themselves: a verb can prefer nouns to itself only
if nouns have the larger norm, and then nouns prefer themselves to the verb.
Separate query, key,
and value projections decouple *who looks*, *who is found*, and *what content
is passed on*.

### Limits of a Single Head <a id="subsec_one-mixture-bottleneck" name="subsec_one-mixture-bottleneck"></a>

In our five-word sentence, *gave* blended *Alice*, *Bob*, and *book* into a
single weighted average. To quantify the bottleneck of having only one
attention distribution per query, consider the *copy-both task*: two source
positions hold independent standard Gaussian value vectors $\mathbf{v}\_1,
\mathbf{v}\_2 \in \mathbb{R}^{d\_v}$ with fixed position-only keys, and a
single query must output their concatenation $\mathbf{t} = [\mathbf{v}\_1;
\mathbf{v}\_2] \in \mathbb{R}^{2d\_v}$ via a linear readout.

Because the keys depend only on position, a single head assigns fixed softmax
weights $(\alpha\_1, \alpha\_2)$ with $\alpha\_1 + \alpha\_2 = 1$ and passes a
single mixture $\mathbf{m} = \alpha\_1 \mathbf{v}\_1 + \alpha\_2 \mathbf{v}\_2
\in \mathbb{R}^{d\_v}$ to the linear readout.

**Proposition.** For one attention head with two fixed position-only keys,
independent standard Gaussian values $\mathbf{v}\_1, \mathbf{v}\_2 \in
\mathbb{R}^{d\_v}$, and a linear readout, the minimum achievable relative
squared error on the copy-both task is $1/2$ for every softmax pair
$(\alpha\_1, \alpha\_2)$.

**Proof.** Given $\mathbf{m} = \alpha\_1 \mathbf{v}\_1 + \alpha\_2 \mathbf{v}\_2$,
the minimum mean-squared error estimator of $\mathbf{v}\_1$ is the conditional
expectation $\mathbb{E}[\mathbf{v}\_1 \mid \mathbf{m}] =
\tfrac{\alpha\_1}{\alpha\_1^2 + \alpha\_2^2}\\, \mathbf{m}$, which is linear in
$\mathbf{m}$ and leaves residual variance $1 - \tfrac{\alpha\_1^2}{\alpha\_1^2
{} + \alpha\_2^2} = \tfrac{\alpha\_2^2}{\alpha\_1^2 + \alpha\_2^2}$ per coordinate.
By symmetry, estimating $\mathbf{v}\_2$ leaves residual variance
$\tfrac{\alpha\_1^2}{\alpha\_1^2 + \alpha\_2^2}$ per coordinate. Their sum is
$1$ per coordinate out of a total target variance of $2$ per coordinate,
giving a relative squared error of $1/2$ regardless of $(\alpha\_1, \alpha\_2)$.
$\blacksquare$

Solving the copy-both task requires two ingredients: (1) at least two
linearly independent *weightings* over the keys, and (2) sufficient *output
dimension* (room) to hold all $2d\_v$ retrieved coordinates (Exercise
[What the bound counts](#ex_multihead-what-the-bound-counts)). We verify the $\sqrt{1/2}
\approx 0.707$ root-mean-square relative error bound for one head, and show
that two heads with distinct weightings—even soft ones such as $(0.88, 0.12)$
and $(0.12, 0.88)$—allow a linear readout to invert the $2 \times 2$ mixing
matrix up to floating-point precision (Figure: One weighting per query against two).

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
value projections $\mathbf{W}\_i^{(q)}, \mathbf{W}\_i^{(k)}, \mathbf{W}\_i^{(v)}
\in \mathbb{R}^{d \times d\_h}$:

$$
\mathbf{Z}\_i = \mathrm{softmax}\left(\frac{(\mathbf{X}\mathbf{W}\_i^{(q)})(\mathbf{X}\mathbf{W}\_i^{(k)})^\top}{\sqrt{d\_h}}\right)\mathbf{X}\mathbf{W}\_i^{(v)} \in \mathbb{R}^{n \times d\_h}, \qquad i = 1, \ldots, H,
$$

<p align="right">(10.3.2)</p>

<a id="eq_multihead-head" name="eq_multihead-head"></a>

and concatenates their outputs before applying a final linear projection
$\mathbf{W}\_o \in \mathbb{R}^{H d\_h \times d}$ (Figure: Multi-head attention):

$$
[\mathbf{Z}\_1, \ldots, \mathbf{Z}\_H]\\, \mathbf{W}\_o \in \mathbb{R}^{n \times d}.
$$

<p align="right">(10.3.3)</p>

<a id="eq_multihead-output" name="eq_multihead-output"></a>

![Multi-head attention. Every head reads the same queries, keys, and values, projects them into its own subspace, and attends there; the head outputs are concatenated and recombined by one output projection.](img/mdl-attention-multi-head.svg)

<a id="fig_multi-head-attention" name="fig_multi-head-attention"></a>

#### Parameter and FLOP Counts <a id="parameter-and-flop-counts" name="parameter-and-flop-counts"></a>

Setting the head width to $d\_h = d/H$ keeps the total dimension across all
heads equal to $H d\_h = d$. Stacked side by side, the $H$ query projections
form a single $d \times d$ matrix, as do the key, value, and output
projections. Counting one multiply--add as $2$ FLOPs, a multi-head
self-attention layer over $n$ tokens requires

$$
\underbrace{8nd^2}\_{\textrm{projections}} \\;+\\; \underbrace{4n^2 d}\_{\textrm{scores and mixing}} \quad \textrm{FLOPs,} \qquad 4d^2 \ \textrm{parameters.}
$$

<p align="right">(10.3.4)</p>

<a id="eq_multihead-flops" name="eq_multihead-flops"></a>

For one layer of GPT-2 small ($d = 768$, $n = 1{,}024$), this amounts to
$4.8$ GFLOPs for projections, $3.2$ GFLOPs for scores and value mixing, and
$2.4 \times 10^6$ parameters. Remarkably, neither the parameter count nor the
leading FLOP count depends on the number of heads $H$: splitting $d$ into
$H$ heads shrinks each head's inner product by $1/H$ while running $H$ of
them (only the $O(Hn^2)$ softmax overhead scales with $H$). Conversely, $d\_h$
cannot be made arbitrarily small: at $d\_h = 1$, scalar scores $q k\_j$ are
monotone in $k\_j$, so a query can focus only on the extremal keys (Exercise
[Narrow heads](#ex_multihead-narrow-heads)). In practice, $d\_h \in \\{64, 128\\}$ is
standard.

#### Comparison with Convolution and Recurrence <a id="comparison-with-convolution-and-recurrence" name="comparison-with-convolution-and-recurrence"></a>

Figure: Sequence-layer connectivity for five tokens and Table: Per-layer cost of mapping $n$ tokens of dimension $d$ to $n$ tokens… compare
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
cost once $n \gt  2d$ ($n \gt  1{,}536$ for GPT-2 small).

#### Implementation <a id="implementation" name="implementation"></a>

In `MultiHeadAttention`, a single linear layer computes all $H$ head
projections at once, and `split_heads` reshapes `(batch, length, H * d_h)`
into `(batch, H, length, d_h)` so that `DotProductAttention` executes all
heads in one batched operation (Figure: Heads as slices of one projection). Projections omit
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

![Heads as slices of one projection. The projected queries of $n$ tokens are cut into $H$ column slices of width $d\_h = d/H$, which become a separate head axis; each head attends on its own, and the head outputs are placed side by side again before the output projection $\mathbf{W}\_o$. Keys and values are split in the same way.](img/mdl-attention-head-split.svg)

<a id="fig_head-split" name="fig_head-split"></a>

The two reshape-and-transpose helpers `split_heads` and `merge_heads` (Figure: Heads as slices of one projection) fold the last dimension $H d\_h$ into an explicit head axis `(batch, num_heads, length, width)` before attention and re-concatenate the $H$ head outputs afterward:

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
($d\_v = 8$, padded with zeros to width $16$; keys $\mathbf{e}\_1,
\mathbf{e}\_2$ and query $\mathbf{e}\_3$).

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

Training two seeds at each head count $H \in \\{1, 2, 4\\}$ (all sharing the same total width $d = 16$ and parameter count $1{,}024$) compares their relative reconstruction error and the attention weight $\alpha\_1$ that each head places on the first value vector $\mathbf{v}\_1$:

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
whereas $H \in \\{2, 4\\}$ learns distinct head weightings and reduces the
error to $\sim 10^{-7}$.

#### Shared Keys and Values <a id="subsec_kv-head-sharing" name="subsec_kv-head-sharing"></a>

During autoregressive generation, past keys and values are cached in memory,
so that each new token can attend to all previous positions without
recomputing their projections ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)). *Grouped-query
attention* (GQA)
(Ainslie et al., 2023) reduces this cache by a factor of
$H / H\_\textrm{kv}$ by sharing each key--value head across a group of $H /
H\_\textrm{kv}$ query heads; setting $H\_\textrm{kv} = 1$ gives *multi-query
attention* (MQA) (Shazeer, 2019).

On the copy-both task, the shared value heads span at most $H\_\textrm{kv}
d\_h$ coordinates per value, so recovering a $d\_v$-dimensional value requires
$H\_\textrm{kv} d\_h \ge d\_v$ (Exercise
[Sharing keys and values on the copy-both task](#ex_multihead-sharing-keys-and-values)). With $d = 16$ and $d\_v = 8$,
layouts $(H, H\_\textrm{kv}) = (2, 1)$ and $(4, 2)$ have $H\_\textrm{kv} d\_h =
8$ and solve the task to fp32 precision, whereas $(4, 1)$ has $H\_\textrm{kv}
d\_h = 4$ and returns to the $0.71$ bottleneck despite learning distinct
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
[Section 10.4](16_chapter_attention-02-positional-information.md#sec_positional-information).

### Summary <a id="summary-3" name="summary-3"></a>

Self-attention projects each token of a sequence into a query, a key, and a value, connecting all pairs of positions in $O(1)$ sequential steps and $O(1)$ path length at $O(nd^2 + n^2d)$ FLOPs. Because a single head forms only one convex mixture of values per query, any single head incurs a relative squared error of at least $1/2$ when tasked with retrieving two independent values simultaneously. Multi-head attention overcomes this bottleneck by running $H$ subspace heads of width $d\_h = d/H$ in parallel and combining their outputs through $\mathbf{W}\_o$, requiring $4d^2$ parameters and $8nd^2 + 4n^2d$ FLOPs independent of $H$. Grouped-query and multi-query attention share $H\_\textrm{kv} \lt  H$ key–value heads across query groups to shrink generation caches by a factor of $H/H\_\textrm{kv}$, preserving retrieval capacity whenever the shared value width $H\_\textrm{kv} d\_h$ can accommodate the retrieved features.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_multihead-narrow-heads" name="ex_multihead-narrow-heads"></a>[code] **Narrow heads.** With $d\_h = d/H$, the leading count of
   [Eq. 10.3.4](#eq_multihead-flops) does not depend on $H$, so the number of heads
   looks free up to $H = d$. Consider one head with scores
   $\mathbf{q}^\top \mathbf{k}\_j / \sqrt{d\_h}$ over keys $\mathbf{k}\_1,
   \ldots, \mathbf{k}\_m \in \mathbb{R}^{d\_h}$ and no mask. Call a query sharp
   on key $j$ when its weights concentrate on $\mathbf{k}\_j$ as the query
   is scaled by a factor that grows without bound.
    1. For $d\_h = 1$ and distinct scalar keys, show that every query's weights
       are monotone in $k\_j$. Conclude that the queries of such a head can
       be sharp only on the largest or the smallest key.
    1. Show that for $d\_h = 2$ the keys and queries can be chosen so that
       each of $n$ queries is sharp on a key of its own choosing, for every
       assignment of queries to keys.
    1. Use these two results to state which attention patterns a layer
       gives up as $H$ approaches $d$.
    1. Time the forward pass of `MultiHeadAttention` with dropout 0 for
       self-attention with $d = 256$ and $n = 512$ on a minibatch of $8$
       sequences for $H \in \\{1, 2, 4, 8, 16, 32, 64\\}$. Make a warm-up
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
   them exactly for every $\epsilon \gt  0$.
    1. Write the $2 \times 2$ mixing matrix, compute its eigenvalues and
       eigenvectors, and express its condition number as a function of
       $\epsilon$.
    1. Add independent Gaussian noise of standard deviation $\sigma = 0.01$
       to both mixtures and measure the error with `readout_error` for
       $\epsilon \in \\{0.4, 0.1, 0.03, 0.01, 0.003, 0.001\\}$. Plot the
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
   vector $\mathbf{m} \in \mathbb{R}^{d\_v}$ and must produce the target
   $\mathbf{t} \in \mathbb{R}^{2d\_v}$.
    1. Let $\mathbf{m} \in \mathbb{R}^{d\_v}$ be any function of
       $\mathbf{v}\_1$ and $\mathbf{v}\_2$, including a mixture whose weights
       depend on the values, and let $\mathbf{W}\_o \in \mathbb{R}^{d\_v
       \times 2d\_v}$ be any matrix. Show that
       $\displaystyle \mathbb{E}\\,\\|\mathbf{m}\mathbf{W}\_o - \mathbf{t}\\|^2 \geq \tfrac{1}{2}\\, \mathbb{E}\\,\\|\mathbf{t}\\|^2.$
       Conclude that content-dependent keys, more layers, or a residual
       connection leave the bound in place as long as the readout is linear
       and receives $d\_v$ numbers.
    1. A layer of width $d$ with two heads of width $d\_h = d/2$ receives the
       values $\mathbf{v}\_1, \mathbf{v}\_2 \in \mathbb{R}^{d/2}$ padded with
       zeros to width $d$. Give the attention weights of each head, value
       projections $\mathbf{W}\_i^{(v)}$, and an output projection
       $\mathbf{W}\_o$ that solve the task exactly. Compare your weights with
       those printed in [Learned Heads on the Copy-Both Task](#subsec_copy-both-learned).
    1. Generalize the proposition to $k$ source positions with independent
       standard Gaussian values $\mathbf{v}\_1, \ldots, \mathbf{v}\_k \in
       \mathbb{R}^{d\_v}$ and the target $[\mathbf{v}\_1; \ldots;
       \mathbf{v}\_k]$. Each of $H$ heads applies fixed weights to the
       values, the weights of head $i$ form row $i$ of a matrix
       $\mathbf{A} \in \mathbb{R}^{H \times k}$, and a linear readout sees
       all $H$ mixtures. Show that the best relative squared error is
       $\displaystyle 1 - \frac{\mathrm{rank}(\mathbf{A})}{k},$
       and that softmax weights, whose entries are all positive, can attain
       $\mathrm{rank}(\mathbf{A}) = \min(H, k)$.

1. <a id="ex_multihead-sharing-keys-and-values" name="ex_multihead-sharing-keys-and-values"></a>[code] **Sharing keys and values on the copy-both task.** ● Let a layer
   of width $d$ have $H$ query heads of width $d\_h = d/H$ and
   $H\_\textrm{kv} \lt  H$ key--value heads.
    1. Use the counting of Exercise
       [What the bound counts](#ex_multihead-what-the-bound-counts) to show that it can solve
       the task only if $H\_\textrm{kv} d\_h \ge d\_v$, and that this condition
       suffices.
    1. Train a layer with `train_copy_both(2, 1)`, in which two query heads
       share one key--value head. Find the parameters that differ between
       the two heads and those they share, and explain from the copy-both
       task why the difference must lie where you found it.

[Discussions](https://d2l.discourse.group/t/36770)

