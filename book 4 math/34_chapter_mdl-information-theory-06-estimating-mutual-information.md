# Information Theory and Divergences — Part 6 of 6

Part 6 of 6 of [Information Theory and Divergences](34_chapter_mdl-information-theory.md).

## Estimating Mutual Information <a id="sec_mdl-mi-estimation" name="sec_mdl-mi-estimation"></a>

Every mutual information we have computed so far came from a closed-form joint
density. In practice, data never come with a density attached. Instead, we are
given a collection of pairs, such as spoken sentences with their transcripts or
search queries with the documents that answered them, and from those samples
alone we want to quantify how much one member of a pair reveals about the other.
Representation learning pushes this one step further: it trains models to make
that shared information large, turning the estimate itself into a training
objective.

A familiar contrastive loss makes the challenge concrete. Systems such as SimCLR
and CLIP train on paired *views* of the same example, such as two random crops
of a photograph or an image paired with its caption. Given one view, the model
learns to identify its true partner among a batch of candidates, say $128$ of
them, by minimizing a cross-entropy loss known as the InfoNCE loss. Papers
frequently subtract this loss from $\ln 128 = 4.85$ and report the difference as
the mutual information between the two views. Yet that difference can never
exceed $4.85$ nats, no matter how much information the views actually share: a
model that picks the right partner every time has only proved that it can
distinguish $128$ candidates. Because we both train models on such quantities
and interpret them as measurements, we need to distinguish a genuine measurement
from a lower bound, and to separate the slack of a bound from the error of a
learned model.

There are two main ways to estimate mutual information from samples. The direct
approach counts samples, either inside histogram bins or within nearest-neighbor
regions; it works well for small amounts of information between low-dimensional
variables, but breaks down for vectors. The second approach replaces the unknown
densities with a learned model arranged so that the resulting expectation is a
lower bound on $I(X; Y)$, and then maximizes that bound. Two results anchor the
rest of this section: the fundamental limit on what any estimator can guarantee
without distributional assumptions ([Limits of Distribution-Free Estimation](#subsec_mdl-mi-distribution-free)),
and the variational bound behind the InfoNCE loss together with its logarithmic
ceiling ([InfoNCE](#sec_mdl-infonce)).

<a id="mdl-mi-estimation-estimating-mutual-information-1" name="mdl-mi-estimation-estimating-mutual-information-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-mi-estimation-estimating-mutual-information-3" name="mdl-mi-estimation-estimating-mutual-information-3"></a>

```python
from scipy.spatial.distance import cdist
from scipy.special import digamma, logsumexp
```

### A Pair with Known Information <a id="a-pair-with-known-information" name="a-pair-with-known-information"></a>

To judge an estimator fairly, we need a benchmark whose exact mutual information
we already know. Throughout this section we use the standard bivariate Gaussian
pair from [The Gaussian Pair](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-mi-gaussian) with correlation $\rho$, which shares

$$I(X; Y) = -\tfrac{1}{2}\log\left(1 - \rho^2\right)$$

nats: $0.83$ nats at $\rho = 0.9$ and $1.96$ nats at $\rho = 0.99$. All
logarithms in this section are natural.

The variational bounds we will derive rely on the *pointwise mutual information*
([Pointwise Mutual Information](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-pmi)),
$\textrm{pmi}(x, y) = \log \frac{p(x, y)}{p(x)\\,p(y)}$, which measures how much
more likely a specific pair $(x, y)$ is under the joint distribution than under
independence. For our standard Gaussian pair, the pmi is a simple quadratic
function:

$$\textrm{pmi}(x, y) = -\tfrac{1}{2}\log(1 - \rho^2) - \frac{x^2 - 2\rho x y + y^2}{2(1 - \rho^2)} + \frac{x^2 + y^2}{2}.$$

Two identities follow immediately from this definition. First, averaging
$\textrm{pmi}(x, y)$ over pairs drawn from the joint distribution gives
$I(X; Y)$. Second, averaging its exponential $e^{\textrm{pmi}(x, y)}$ over
*independent* draws of $x$ and $y$ gives $1$, because
$p(x)\\,p(y)\\,e^{\textrm{pmi}(x, y)} = p(x, y)$ integrates to $1$. Let us verify
both identities on samples. For the second identity, we break the dependence by
pairing each $x$ with the $y$ from the next sample in the array. We call these
*mismatched pairs*; each one is an independent draw from $P\_X \otimes P\_Y$, and
we will reuse this simple trick whenever a bound requires independent pairs.

<a id="mdl-mi-estimation-estimating-mutual-information-2" name="mdl-mi-estimation-estimating-mutual-information-2"></a>

```python
def gauss_pair(rng, rho, n):
    """Samples of the standard Gaussian pair; n is a count or a shape."""
    x = rng.standard_normal(n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return x, y

def mi_gauss(rho):
    """I(X;Y) of the pair, in nats."""
    return -0.5 * np.log(1 - rho**2)

def pmi_gauss(x, y, rho):
    """Pointwise mutual information pmi(x, y) of the pair, in nats."""
    c = 1 - rho**2
    return (-0.5 * np.log(c) - (x**2 - 2 * rho * x * y + y**2) / (2 * c)
            + (x**2 + y**2) / 2)

rng = np.random.default_rng()
x, y = gauss_pair(rng, 0.9, 200_000)
print(f'I(X;Y) = {mi_gauss(0.9):.3f} nats, mean pmi over pairs = '
      f'{pmi_gauss(x, y, 0.9).mean():.3f}')
print(f'mean exp(pmi) over independent pairs = '
      f'{np.exp(pmi_gauss(x, np.roll(y, 1), 0.9)).mean():.3f}')
```

Both sample averages match their theoretical values to within about $0.01$.
Every variational bound in this section builds on these two identities, and it
is the second one that will cause almost all of our statistical trouble. At
$\rho = 0.9$, $e^{\textrm{pmi}}$ is well behaved: its variance over independent
pairs is $e^{2I} - 1$ (Exercise [Heavy tails of the exponentiated pmi](#ex_mdl-mi-estimation-heavy-tails)),
which is only $4.3$ here. At $I = 6$, however, that variance explodes to
$160{,}000$, leaving the same $200{,}000$-sample average uncertain by roughly
$0.9$.

### Nonparametric Estimation <a id="sec_mdl-mi-hard" name="sec_mdl-mi-hard"></a>

The most direct way to estimate a probability distribution from data is to count
how many samples fall into each region of space. The key design choice is how to
define those regions. We begin with the simplest choice: a fixed grid.

#### Histograms <a id="subsec_mdl-mi-high-dim" name="subsec_mdl-mi-high-dim"></a>

The histogram estimator partitions the range of each variable into $b$
equal-width intervals, counts how many samples land in each of the $b \times b$
cells, and plugs the resulting empirical frequencies into the discrete formula
for mutual information. Despite its simplicity, this estimator suffers from two
competing biases that push in opposite directions.

The first bias pulls the estimate *down*. Replacing a continuous value by its
bin index applies a deterministic function to $X$, and by the data-processing
inequality ([The Data-Processing Inequality](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-dpi)) any function of $X$ shares at most as
much information with $Y$ as $X$ itself does. Binning can therefore only destroy
information, and the loss is severe whenever the dependence is narrower than a
bin. At $\rho = 0.99$, for example, the conditional standard deviation of $y$
given $x$ is $\sqrt{1 - \rho^2} = 0.14$. Dividing a sample that spans roughly
$[-4.5, 4.5]$ into $10$ bins produces cells of width $0.9$, more than six times
wider than the conditional spread.

The second bias pulls the estimate *up*. The plug-in estimate is the KL
divergence between the empirical joint table and the product of its row and
column marginals. It is therefore always nonnegative, and equals zero only if
the table factorizes exactly. Even when $X$ and $Y$ are completely independent,
random sampling fluctuations prevent exact factorization, so noise masquerades
as dependence. The fewer samples each cell contains, the worse this upward bias
becomes.

On top of these two errors, a histogram has a hard ceiling. Its estimate cannot
exceed the entropy of the binned $X$, and $b$ bins can carry at most $\log b$
nats: just $2.30$ nats for ten bins, no matter how tightly $X$ and $Y$ are
linked. We will encounter a version of this ceiling in every estimator in this
section: no method can report more information than the logarithm of the number
of states it can distinguish.

Let us implement this estimator as `binned_mi` and test it on $200{,}000$
samples from four distributions using $b = 10$, $40$, and $160$: an independent
pair, the Gaussian pair at $\rho = 0.9$ and $\rho = 0.99$, and the parabolic
pair $Y = X^2 + 0.3\\,\epsilon$ from
[Mutual Information and Correlation](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mi-nonlinear-correlation), which has zero linear correlation
yet shares $1.141$ nats.

<a id="mutual-information-gaussian-binned" name="mutual-information-gaussian-binned"></a>

```python
def binned_mi(x, y, bins):
    """Plug-in MI of the bins x bins histogram of (x, y), in nats."""
    p = np.histogram2d(x, y, bins=bins)[0] / len(x)       # cell frequencies
    q = p.sum(axis=1, keepdims=True) * p.sum(axis=0, keepdims=True)
    nz = p > 0                                            # occupied cells
    return float((p[nz] * np.log(p[nz] / q[nz])).sum())

mi_parabola = 1.141  # by quadrature, sec_mdl-mi-nonlinear-correlation
n = 200_000
x = rng.standard_normal(n)
pairs = {'rho = 0': (gauss_pair(rng, 0.0, n), 0.0),
         'rho = 0.9': (gauss_pair(rng, 0.9, n), mi_gauss(0.9)),
         'rho = 0.99': (gauss_pair(rng, 0.99, n), mi_gauss(0.99)),
         'parabola': ((x, x**2 + 0.3 * rng.standard_normal(n)), mi_parabola)}
print('pair        truth  b = 10  b = 40  b = 160')
for name, ((u, v), truth) in pairs.items():
    print(f'{name:10}  {truth:5.3f}'
          + ''.join(f'  {binned_mi(u, v, b):6.3f}' for b in (10, 40, 160)))
```

Both biases show up clearly in the table. With $b = 10$, every dependent pair
reads low: roughly $0.6$ instead of $0.83$ nats at $\rho = 0.9$, and only about
half the true value at $\rho = 0.99$ and for the parabola. With $b = 160$, the
independent pair is credited with a few hundredths of a nat, and the pair at
$\rho = 0.9$ actually overshoots its true value, something coarse binning alone
could never cause. At $\rho = 0.99$ with $b = 160$, the estimate lands within
about $0.01$ of the truth, but only through a fortunate cancellation of opposite
errors; the row directly above shows the same grid overshooting. When the true
value is unknown, nothing in the table tells us which column to trust.

A third weakness is sensitivity to coordinates. Applying an invertible
transformation to either variable leaves mutual information unchanged
([Mutual Information and Correlation](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mi-nonlinear-correlation)), yet it distorts a fixed-width
grid. Suppose we replace $x$ with $x^3$ in the Gaussian pair at $\rho = 0.9$.
The largest of $200{,}000$ standard normal draws is around $\pm 4.5$, so $x^3$
spans roughly $\pm 90$. Each of $40$ equal-width bins is then about $4.5$ wide,
which packs roughly nine out of ten samples into the two or three bins around
zero. A clean fix is to bin the *ranks*, meaning each value's position in the
sorted sample. Any strictly increasing map preserves ranks, and every rank bin
automatically holds the same number of samples.

<a id="mdl-mutual-information-mutual-information-as-nonlinear-correlation-2" name="mdl-mutual-information-mutual-information-as-nonlinear-correlation-2"></a>

```python
x, y = gauss_pair(rng, 0.9, n)
rank = lambda a: np.argsort(np.argsort(a))       # position in sorted order
print(f'true I = {mi_gauss(0.9):.3f} nats; histograms with b = 40:')
for name, u in (('x', x), ('x**3', x**3)):
    print(f'{name:4}: correlation {np.corrcoef(u, y)[0, 1]:.3f}, '
          f'raw {binned_mi(u, y, 40):.3f}, '
          f'ranks {binned_mi(rank(u), rank(y), 40):.3f} nats')
```

Even though the true mutual information remains $0.830$ nats, cubing $x$ drops
the linear correlation from $0.90$ to about $0.7$ and slashes the raw histogram
estimate to between $0.3$ and $0.5$ nats (with the exact value depending on the
few extreme draws that set the bin span). Binning the ranks, by contrast, gives
the exact same estimate for $x$ and $x^3$, digit for digit, and stays within
$0.02$ nats of the truth.

Ranks fix the coordinate problem, but nothing can save histograms from high
dimension. A pair of five-dimensional vectors requires a ten-dimensional grid;
putting just ten bins along each axis creates $10^{10}$ cells, almost all of
which will be empty for any realistic sample size. To handle vectors, an
estimator must let the data themselves set the resolution, using small regions
where samples are dense and larger ones where they are sparse.

#### The KSG Estimator <a id="subsec_mdl-ksg" name="subsec_mdl-ksg"></a>

The estimator of Kraskov et al. (2004), known as KSG,
replaces fixed histogram cells with adaptive nearest-neighbor regions around
each data point. It is the standard nonparametric tool for pairs of
low-dimensional variables. (This subsection and the next can be skipped on a
first reading.)

KSG measures distances using the largest coordinate difference (the Chebyshev,
or $\ell\_\infty$, distance), so that a ball of radius $r$ is a square in two
dimensions and a hypercube in higher dimensions. Around each sample point $i$,
we draw the smallest box in the joint $(x, y)$ space that reaches its $m$-th
nearest neighbor, and let $r\_i$ denote the half-width of that box. By
construction, this box contains a fraction $m/n$ of the $n$ samples, giving a
local estimate of the joint probability mass near $(x\_i, y\_i)$.

Next, we measure the two marginal probabilities at the exact same scale $r\_i$.
Let $n\_x^{(i)}$ be the number of other samples falling strictly inside the
vertical strip $|x - x\_i| \lt  r\_i$, and let $n\_y^{(i)}$ be the number falling
strictly inside the horizontal strip $|y - y\_i| \lt  r\_i$. Sharing the half-width
$r\_i$ is what lets raw counts stand in for probability densities: if the
densities are roughly constant across the box, the box holds probability mass
about $p(x\_i, y\_i)\\,(2r\_i)^2$ while the two strips hold about
$p(x\_i)\\,2r\_i$ and $p(y\_i)\\,2r\_i$. When we divide the box fraction by the
product of the two strip fractions, the geometric factors $2r\_i$ cancel out.
Taking the logarithm produces a local estimate of the pointwise mutual
information computed purely by counting. Figure: The KSG count at one sample point $i$ (the star), with $m = 3$ illustrates
these three counts at a single point.

![The KSG count at one sample point $i$ (the star), with $m = 3$. The box of half-width $r\_i$ reaches the third nearest neighbor in the joint plane (the ring on its left edge, which lies in the horizontal strip and counts toward $n\_y^{(i)}$ only), while two neighbors lie strictly inside. The vertical strip of the same half-width holds $n\_x^{(i)}$ other samples and the horizontal strip holds $n\_y^{(i)}$ (blue and green dots lie in one strip only). Each summand of the estimator is approximately $\log\frac{m/n}{(n\_x/n)(n\_y/n)}$, a pointwise mutual information computed from counts.](img/mdl-it-ksg-box.svg)

<a id="fig_mdl-ksg-box" name="fig_mdl-ksg-box"></a>

Averaging these local log ratios across all $n$ points estimates $I(X; Y)$,
with one finite-sample correction. Taking the logarithm of a small count is a
biased estimate of a log probability: for the box reaching the $m$-th of
$n - 1$ neighbors, the expected log probability mass is
$\mathbb{E}[\log p] = \psi(m) - \psi(n)$ rather than $\log(m/n)$, where
$\psi = (\log \Gamma)'$ is the digamma function (we omit the derivation).
Replacing logarithms with $\psi$ gives the KSG estimator:

$$\hat{I}\_{\textrm{KSG}} = \psi(m) + \psi(n) - \frac{1}{n} \sum\_{i=1}^{n} \left(\psi\left(n\_x^{(i)} + 1\right) + \psi\left(n\_y^{(i)} + 1\right)\right).$$

<p align="right">(37.7.1)</p>

<a id="eq_mdl-ksg" name="eq_mdl-ksg"></a>

Because $\psi(j) \approx \log j$ for large $j$, each summand is approximately
$\log\frac{m\\,n}{n\_x^{(i)}\\, n\_y^{(i)}}$, matching the local log ratio of the
box fraction to the product of the strip fractions. The $+1$ inside the strip
terms aligns them with the box: $\psi(m)$ corresponds to a box whose boundary
passes through its $m$-th neighbor, so a strip containing $n\_x^{(i)}$ points
strictly inside is treated as if its boundary passed through the
$(n\_x^{(i)} + 1)$-th point. Both strip counts use strict inequalities and
exclude point $i$ itself, so a neighbor lying right on a strip boundary is not
counted. Because every radius $r\_i$ adapts automatically to the local sample
density, there is no bin width or kernel bandwidth to tune.

We can compute all neighbor counts at once from the $n \times n$ matrices of
Chebyshev distances in $x$ and $y$ using `cdist`, taking their elementwise
maximum for the joint distance.

<a id="mdl-mutual-information-the-curse-of-estimation" name="mdl-mutual-information-the-curse-of-estimation"></a>

```python
def ksg_counts(x, y, m=5):
    """Strip counts n_x, n_y of every sample point; x, y are (n, d)."""
    dx, dy = cdist(x, x, 'chebyshev'), cdist(y, y, 'chebyshev')
    d = np.maximum(dx, dy)                       # joint Chebyshev distance
    np.fill_diagonal(d, np.inf)
    r = np.partition(d, m - 1, axis=1)[:, m - 1]  # half-width: m-th neighbor
    n_x = (dx < r[:, None]).sum(axis=1) - 1      # strict, self excluded
    n_y = (dy < r[:, None]).sum(axis=1) - 1
    return n_x, n_y

def ksg_mi(x, y, m=5):
    """KSG nearest-neighbor estimate of I(X;Y) in nats; x, y are (n, d)."""
    n_x, n_y = ksg_counts(x, y, m)
    return float(digamma(m) + digamma(len(x))
                 - (digamma(n_x + 1) + digamma(n_y + 1)).mean())
```

Because every summand in [Eq. 37.7.1](#eq_mdl-ksg) depends solely on neighbor counts,
counting alone places a hard ceiling on what KSG can report.

**Proposition (sample-size ceiling of KSG).** For any sample of $n$ points
in which no two joint distances from the same point are equal,

$$\hat{I}\_{\textrm{KSG}} \leq \psi(n) - \psi(m),$$

<p align="right">(37.7.2)</p>

<a id="eq_mdl-ksg-ceiling" name="eq_mdl-ksg-ceiling"></a>

with equality when $Y = X$.

**Proof.** Without distance ties, exactly $m - 1$ samples lie strictly closer
to point $i$ than its $m$-th neighbor. Since the joint Chebyshev distance is
the larger of the two coordinate distances, each of these $m - 1$ points
satisfies both $|x\_j - x\_i| \lt  r\_i$ and $|y\_j - y\_i| \lt  r\_i$, so it lies in both
strips: $n\_x^{(i)} \geq m - 1$ and $n\_y^{(i)} \geq m - 1$. Because $\psi$ is
strictly increasing, every summand is at most
$\psi(m) + \psi(n) - 2\psi(m) = \psi(n) - \psi(m)$. When $Y = X$, the joint
and marginal distances coincide, so both strips contain only the $m - 1$ points
strictly inside the box and every summand attains the bound. $\blacksquare$

For $n = 2{,}000$ and $m = 5$, this ceiling is $\psi(2000) - \psi(5) = 6.09$
nats, close to $\log(n/m) = 5.99$. Even for $Y = X$ with continuous $X$, where
the true mutual information is infinite, KSG reports $6.1$ nats, and doubling
the sample size raises that ceiling by only about $\log 2$. We are seeing the
histogram's $\log b$ ceiling again, with adaptive neighborhoods in place of
bins: a neighbor-counting estimator can report at most the logarithm of the
number of distinct neighborhoods the sample affords, roughly $n/m$.

#### KSG in High Dimension <a id="subsec_mdl-ksg-dimension" name="subsec_mdl-ksg-dimension"></a>

Unfortunately, in higher dimensions KSG breaks down well below its sample-size
ceiling, and for a geometric reason. Consider $d$ independent copies of our
Gaussian pair, each with $\rho = 0.9$, so that $X$ and $Y$ are $d$-dimensional
vectors. Because the log density ratio splits into a sum of $d$ independent
terms, mutual information is additive across independent coordinates, making
the true value $d \times 0.83$ nats.

KSG relies on the joint and marginal densities being nearly constant across
each neighbor box, an assumption that collapses as dimension grows. With
$n = 2{,}000$ and $m = 5$, each box captures a fraction $m/n = 0.0025$ of the
sample. If points were spread uniformly across $2d$ dimensions, such a box
would span a fraction $(m/n)^{1/(2d)}$ of the data's width along every axis:
$0.05$ at $d = 1$, jumping to $0.47$ at $d = 4$ and $0.83$ at $d = 16$. Yet the
dependence lives inside a thin band around $y = \rho x$: given $x$, each
coordinate of $y$ has standard deviation $\sqrt{1 - \rho^2} = 0.44$, roughly
$0.07$ of the total span (about $-3.3$ to $3.3$) of the sample. A box many
times wider than that band smears out the dependence just like an overly coarse
histogram bin. Let us run KSG on $2{,}000$ samples for $d = 1, 2, 4, 8, 16$,
recording both the estimate and the average strip count, along with the
$Y = X$ case that attains the ceiling.

<a id="mdl-mi-estimation-ksg-in-dimension" name="mdl-mi-estimation-ksg-in-dimension"></a>

```python
n, rho = 2000, 0.9
print(' d  true I    KSG  mean strip count')
for dim in (1, 2, 4, 8, 16):
    x, y = gauss_pair(rng, rho, (n, dim))        # dim independent pairs
    n_x, n_y = ksg_counts(x, y)
    print(f'{dim:2d}  {dim * mi_gauss(rho):6.2f}  {ksg_mi(x, y):5.2f}  '
          f'{(n_x.mean() + n_y.mean()) / 2:16.1f}')
x = rng.standard_normal((n, 1))
print(f'Y = X:  KSG = {ksg_mi(x, x):.2f}, '
      f'ceiling psi(n) - psi(m) = {digamma(n) - digamma(5):.2f} nats')
```

In one and two dimensions, KSG stays within about $0.1$ nat of the truth. By
$d = 4$, it drops to roughly $2.5$ nats against a true value of $3.3$, nearly a
full nat low. After that it stalls: at both $d = 8$ and $d = 16$, KSG reports
just under $3$ nats even as the true mutual information doubles from $6.6$ to
$13.3$. Notice that the sample-size ceiling is not what stops it here, since
$3$ nats is less than half of the $6.1$-nat ceiling printed for $Y = X$.

The average strip counts expose why the estimate stalls. Each summand is
approximately $\log\frac{m\\,n}{n\_x n\_y}$, so the estimate can climb only if
the marginal strips empty out. They drop from about $70$ points at $d = 1$ to
about $31$ at $d = 4$, and then level off near $26$. To keep boxes as local at
$d = 16$ as they were at $d = 1$, we would need $m/n = 0.05^{32}$, requiring a
sample of roughly $10^{42}$ points. The sample size needed to maintain local
neighborhoods grows exponentially with the dimension.

#### Limits of Distribution-Free Estimation <a id="subsec_mdl-mi-distribution-free" name="subsec_mdl-mi-distribution-free"></a>

Perhaps a more clever estimator could bypass this bottleneck. To test that
hope, let us ask for something weaker than an exact measurement: a *lower
bound*. Specifically, we seek a function $B$ of $n$ samples such that
$B \leq I(X; Y)$ with probability at least $0.95$ *for every distribution* of
the pair $(X, Y)$. (Any confidence level above $1/2$ would work just as well.)
Lower bounds are also what representation learning wants, since we want to be
confident that two views share a large amount of information.

The simplest possible case already reveals the fundamental barrier. Set
$Y = X$ for a discrete variable $X$, so that $I(X; Y) = H(X)$. If an estimator
treats the discrete symbols as arbitrary labels with no built-in metric or
ordering, it cannot exploit *which* symbols appeared. All it can inspect is the
pattern of repetitions: how many distinct values appeared once, how many
appeared twice, and so on. This summary is called the *type* of the sample, and
we assume $B$ depends only on it. Four short steps establish the limit, with
the third step doing the real work:

1. Let $X$ be uniform over $M$ symbols and draw $n$ samples. Any given pair of
   draws collides with probability $1/M$, so by the union bound the probability
   that *some* two of the $n(n-1)/2$ pairs coincide is at most $n(n-1)/(2M)$.
1. Apply the $0.95$ guarantee to the uniform distribution on $M = n^2$ symbols,
   whose entropy is $2 \log n$: on a sample drawn from *this* distribution,
   $B \leq 2 \log n$ with probability at least $0.95$.
1. By the first step, a sample of size $n$ from $M = n^2$ symbols consists of
   $n$ distinct values with probability greater than $\tfrac{1}{2}$. Because
   two events whose probabilities sum to more than $1$ must overlap, there
   exists at least one all-distinct sample on which $B \leq 2 \log n$.
1. Every sample of $n$ distinct values has the exact same type, so $B$ must
   return the same value (at most $2 \log n$) on *every* all-distinct sample,
   no matter what distribution actually generated it.

Now test this bound on a uniform distribution over $M = 2^{256}$ symbols, whose
entropy is $256 \ln 2 = 177$ nats. With $n = 10^6$ samples, all draws are
distinct with probability at least $1 - 4.3 \times 10^{-66}$, and on that
sample $B$ can certify at most $2 \log 10^6 = 27.6$ nats. A million samples
cannot guarantee $177$ nats; in fact, they cannot even guarantee $30$. Exercise
[Entropy bounds from samples](#ex_mdl-mutual-information-entropy-bounds-samples) sharpens the constant
and asks how many samples would be needed.

McAllester & Stratos (2020) proved the general theorem without restricting
the estimator to depend only on the sample type:

> **Theorem (McAllester–Stratos, informal).** Any distribution-free lower
> bound on $I(X; Y)$ that holds with fixed confidence from $n$ samples is
> $O(\log n)$.

The invariance of mutual information lies behind this barrier. Because any
invertible relabelling of $X$ or $Y$ leaves $I(X; Y)$ unchanged
([Mutual Information and Correlation](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mi-nonlinear-correlation)), an estimator that makes no
assumptions about the coordinates must behave consistently under every possible
relabelling, leaving only the pattern of repetitions to work with. To break
past $O(\log n)$, an estimator must assume something about the data. KSG
assumes that coordinate distances are meaningful and that densities are smooth,
yielding an estimate with no finite-sample guarantee. The variational bounds of
[Variational Lower Bounds](#sec_mdl-mi-variational-bounds) can report numbers larger than
$\log n$, and in [Exact Critics Compared](#subsec_mdl-exact-critics) we will see how much we
can actually trust them when they do.

#### The Compression-Phase Debate <a id="subsec_mdl-compression-debate" name="subsec_mdl-compression-debate"></a>

The two limitations we have just seen, coordinate-dependent histograms and the
logarithmic sample ceiling, shed light on a famous debate in deep learning.
Shwartz-Ziv & Tishby (2017) trained a small classifier on the $4{,}096$
binary patterns of $12$ bits, binned the activations of each hidden layer $Z$
throughout training, and plotted estimates of $I(X; Z)$ and $I(Y; Z)$ for input
$X$ and label $Y$. They observed a brief *fitting* phase in which both
quantities rose, followed by a long *compression* phase in which $I(X; Z)$
dropped while $I(Y; Z)$ remained high, and proposed that this compression
explains why deep networks generalize. Later,
Saxe et al. (2018) showed that this compression phase appears
with saturating activations like $\tanh$, but disappears with ReLU
activations, even though ReLU networks generalize just as well.

What was the histogram actually measuring? In a deterministic network, the
binned activation $Z\_{\textrm{bin}}$ is a deterministic function of the input
$X$. Consequently, $H(Z\_{\textrm{bin}} \mid X) = 0$, and the binned estimate
simplifies to $I(X; Z\_{\textrm{bin}}) = H(Z\_{\textrm{bin}})$, simply the
entropy of the binned activations. That quantity can never exceed the logarithm
of the number of inputs, $\ln 4096 = 8.3$ nats, and it drops whenever distinct
inputs collapse into the same histogram cell, exactly what happens when
training drives saturating $\tanh$ units into the two outer bins near $\pm 1$.
The true mutual information $I(X; Z)$ itself never moves: as long as distinct
inputs produce distinct activations, $I(X; Z) = H(X)$ for a finite input set,
and for continuous inputs $I(X; Z)$ is infinite
([The Gaussian Pair](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-mi-gaussian)). The plotted curves track how activations
cluster across fixed bins, a property of the estimator rather than of the
network's true mutual information (Exercise
[Compression phase at small scale](#ex_mdl-mutual-information-compression-phase)).

### Variational Lower Bounds <a id="sec_mdl-mi-variational-bounds" name="sec_mdl-mi-variational-bounds"></a>

Because counting cannot measure large mutual information in high dimensions,
variational methods change the goal. Rather than estimating the unknown
densities in $\log\frac{p(x, y)}{p(x)\\,p(y)}$ directly, we introduce an
auxiliary model arranged so that its expected score is guaranteed to be a
*lower bound* on $I(X; Y)$, no matter how imperfect the model is. Training the
model to maximize that expectation tightens the bound without ever overshooting
$I(X; Y)$. Estimation thus becomes optimization. Its output carries two
distinct sources of error: approximation error from the auxiliary model, which
may fall short of the optimal one, and sampling error, because we must replace
population expectations with finite batch averages.

We examine four variational bounds in turn, unified in a single framework by
Poole et al. (2019). The first uses a normalized decoder
(Barber–Agakov). The next two use an unnormalized scoring function, yielding
the Donsker–Varadhan (DV) bound and the bound of Nguyen, Wainwright, and Jordan
(NWJ). The fourth, InfoNCE, is important enough to merit its own section. Every
proof relies on a single tool, Gibbs' inequality
([Section 37.1](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#sec_mdl-information_theory)): a KL divergence is always nonnegative.

#### The Barber–Agakov Bound <a id="the-barberagakov-bound" name="the-barberagakov-bound"></a>

The simplest variational bound replaces the unknown posterior $p(x \mid y)$ with
a tractable model $q(x \mid y)$.

**Proposition (Barber–Agakov bound).** For any conditional density
$q(x \mid y)$,

$$I(X; Y) \geq H(X) + \mathbb{E}\_{(x,y) \sim P\_{X,Y}}\left[\log q(x \mid y)\right],$$

<p align="right">(37.7.3)</p>

<a id="eq_mdl-ba_bound" name="eq_mdl-ba_bound"></a>

with equality if and only if $q(x \mid y) = p(x \mid y)$. For continuous
$X$, the differential entropy $h(X)$ replaces $H(X)$.

**Proof.** Starting from $I(X; Y) = H(X) - H(X \mid Y)$, we subtract the
right-hand side of [Eq. 37.7.3](#eq_mdl-ba_bound):

$$
\begin{aligned}
I(X; Y) - H(X) - \mathbb{E}\left[\log q(x \mid y)\right]
&= \mathbb{E}\left[\log \frac{p(x \mid y)}{q(x \mid y)}\right] \\
&= \mathbb{E}\_{y}\left[D\_{\textrm{KL}}\big(p(\cdot \mid y) \\,\\|\\, q(\cdot \mid y)\big)\right]
\geq 0.
\end{aligned}
$$

The inequality follows from Gibbs' inequality applied for each $y$ and averaged
over $P\_Y$. Equality holds if and only if the KL divergence vanishes for every
$y$, meaning $q(x \mid y) = p(x \mid y)$. $\blacksquare$

The Barber–Agakov bound (Barber & Agakov, 2003) gives an
information-theoretic reading of an encoder–decoder: if a decoder $q(x \mid y)$
reconstructs $X$ from $Y$ with low cross-entropy, then $X$ and $Y$ must share a
large amount of information. Its practical limitation is the term $H(X)$, which
is usually unknown. Fortunately, $H(X)$ does not depend on $q$, so *maximizing*
the bound over $q$ never requires knowing it. Writing
$H(X) = -\mathbb{E}[\log p(x)]$ yields the equivalent ratio form
$I(X; Y) \geq \mathbb{E}\left[\log \left(q(x \mid y)/p(x)\right)\right]$, which
will be the key step in proving the InfoNCE bound.

Throughout this section, we say that a model *certifies* the value of its
bound. Keep in mind that this certification holds at the level of population
expectations; a finite batch average only estimates the certified value and can
fluctuate above or below it.

A standard classifier is a familiar special case. By the symmetry of mutual
information, we can swap $X$ and $Y$ and treat a classifier $q(y \mid x)$ as a
decoder of the label. This recovers the loss certificate of
[The Loss Certificate](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-loss-certificate): for $k$ balanced classes and held-out
cross-entropy $L$, $I(X; Y) \geq \log k - L$. Because $L \geq 0$, a $10$-class
classifier can never certify more than $\ln 10 = 2.30$ nats. InfoNCE will take
the exact same form.

Our Gaussian pair illustrates how much a mismatched decoder can lose. Training a
predictor by squared error alone corresponds to a unit-variance Gaussian
decoder $q(x \mid y) = \mathcal{N}(x; a y, 1)$. Since
$h(X) = \tfrac{1}{2}\log(2\pi e)$, the Barber–Agakov bound evaluates to
$\tfrac{1}{2} - \tfrac{1}{2}\mathbb{E}[(X - aY)^2] = \tfrac{1}{2} - \tfrac{1}{2}(1 - 2a\rho + a^2)$,
which peaks at $a = \rho$ with value $\rho^2/2$. At $\rho = 0.9$, this decoder
certifies only $0.41$ nats out of the true $0.83$, and no matter how close
$\rho$ gets to $1$, it can never certify more than $\tfrac{1}{2}$ nat. The
missing information is the penalty for fixing the decoder's variance at $1$
instead of matching the true conditional variance $1 - \rho^2$ (Exercise
[Barber–Agakov with a Gaussian decoder](#ex_mdl-mutual-information-ba-gaussian-decoder)).

#### The Donsker–Varadhan Bound <a id="the-donskervaradhan-bound" name="the-donskervaradhan-bound"></a>

Our second bound removes both requirements of Barber–Agakov: it needs neither
$H(X)$ nor a normalized density $q$. Because mutual information is the KL
divergence from the joint distribution to the product of its marginals
([Section 37.6](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mutual-information)), any lower bound on KL divergence
immediately bounds $I(X; Y)$. The Donsker–Varadhan bound achieves this using an
arbitrary scoring function $T$, called a *critic* (as in
[The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual)), with no normalization constraint whatsoever.

**Proposition (Donsker–Varadhan bound).** For distributions $P$ and $Q$ and
any function $T$ for which $\mathbb{E}\_P[T]$ is defined and
$\mathbb{E}\_Q[e^T] \lt  \infty$,

$$D\_{\textrm{KL}}(P \\| Q) \geq \mathbb{E}\_P[T] - \log \mathbb{E}\_Q\left[e^{T}\right],$$

<p align="right">(37.7.4)</p>

<a id="eq_mdl-dv_bound" name="eq_mdl-dv_bound"></a>

with equality if and only if $T = \log \frac{dP}{dQ} + c$ for some constant
$c$. When $P \ll Q$ and the divergence is finite, the supremum over $T$
attains $D\_{\textrm{KL}}(P \\| Q)$, giving the Donsker–Varadhan
representation of KL divergence (Donsker & Varadhan, 1983).

**Proof.** If $P$ is not absolutely continuous with respect to $Q$, the
left-hand side is infinite and the inequality is trivial. Otherwise, use the
critic to reweight $Q$: define the *tilted distribution* $\tilde{Q}$ with
density $\tilde{q}(x) = q(x)\\, e^{T(x)} / Z$, where $Z = \mathbb{E}\_Q[e^T]$ is
the normalizing constant. Then

$$
\begin{aligned}
D\_{\textrm{KL}}(P \\| Q) - \left(\mathbb{E}\_P[T] - \log Z\right)
&= \mathbb{E}\_P\left[\log \frac{p}{q} - T + \log Z\right] \\
&= \mathbb{E}\_P\left[\log \frac{p}{\tilde{q}}\right]
= D\_{\textrm{KL}}(P \\| \tilde{Q}) \geq 0
\end{aligned}
$$

by Gibbs' inequality. Equality holds if and only if $P = \tilde{Q}$, which
means $p/q = e^{T}/Z$, or equivalently $T = \log(p/q) + \log Z$. $\blacksquare$

The slack in the bound is simply $D\_{\textrm{KL}}(P \\| \tilde{Q})$, so a critic
is accurate precisely when tilting $Q$ by $e^T$ reproduces $P$. Notice also
that shifting $T$ by any constant $c$ cancels between the two terms. Setting
$P = P\_{X,Y}$ and $Q = P\_X \otimes P\_Y$ gives a lower bound on mutual
information for any critic $T(x, y)$:

$$
I(X; Y) \geq \mathbb{E}\_{P\_{X,Y}}[T] - \log \mathbb{E}\_{P\_X \otimes P\_Y}\left[e^{T}\right],
$$

whose optimal critic is $\textrm{pmi}(x, y)$ up to an arbitrary additive
constant. In practice, we estimate the first expectation by averaging $T$ over
observed pairs and the second by averaging $e^T$ over mismatched pairs from the
same minibatch. Parameterizing $T$ with a neural network yields *MINE* (mutual
information neural estimation) (Belghazi et al., 2018).

#### The NWJ Bound <a id="the-nwj-bound" name="the-nwj-bound"></a>

Although the Donsker–Varadhan bound is tight in expectation, the logarithm
outside $\mathbb{E}\_Q[e^T]$ creates a subtle bias on minibatches. Because
$\log$ is concave, Jensen's inequality implies that the logarithm of a batch
average is on average smaller than the logarithm of the true expectation.
Subtracting a smaller number pushes the batch estimate
$\overline{T} - \log \overline{e^T}$ *upward* on average, an undesirable
property for an estimator of a lower bound.

We can eliminate the logarithm using the elementary tangent inequality
$\log z \leq z/e$, which holds for all $z \gt  0$ with equality at $z = e$.
Applying it to $Z = \mathbb{E}\_Q[e^T]$ in [Eq. 37.7.4](#eq_mdl-dv_bound) gives, for
every critic $T$,

$$I(X; Y) \geq \mathbb{E}\_{P\_{X,Y}}[T] - e^{-1}\\, \mathbb{E}\_{P\_X \otimes P\_Y}\left[e^{T}\right].$$

<p align="right">(37.7.5)</p>

<a id="eq_mdl-nwj_bound" name="eq_mdl-nwj_bound"></a>

This is the *NWJ bound* (Nguyen et al., 2010). For any fixed
critic $T$, NWJ is never larger than DV, matching it only when $Z = e$. It is
tight at $T^\ast = 1 + \textrm{pmi}$: whereas DV is invariant to adding a constant
to the critic, NWJ pins that constant to $1$. Writing
$e^{-1}\\, \mathbb{E}\_Q[e^T] = \mathbb{E}\_Q[e^{T-1}]$ shows that NWJ is simply
the general f-divergence dual bound of [The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual) specialized
to the KL divergence,
$D\_{\textrm{KL}}(P \\| Q) \geq \mathbb{E}\_P[T] - \mathbb{E}\_Q[e^{T-1}]$,
derived there from the convex conjugate of $u \log u$. For KL divergence,
Donsker–Varadhan strictly sharpens that general bound.

Because no logarithm wraps the second expectation, evaluating
[Eq. 37.7.5](#eq_mdl-nwj_bound) on a minibatch yields an *unbiased* estimate of the
lower bound. Unbiased, however, does not mean reliable. At the optimal critic,
$e^{T^\ast-1} = e^{\textrm{pmi}}$ is the density ratio $p(x,y)/(p(x)p(y))$. Its
expectation over independent pairs is $1$, but when $X$ and $Y$ are strongly
dependent, that expectation is dominated by a tiny fraction of huge values
mixed among many values near zero. Any batch that happens to miss those rare
spikes severely underestimates the second term and therefore overshoots the
bound. We will quantify and measure this behavior in
[Exact Critics Compared](#subsec_mdl-exact-critics).

### InfoNCE <a id="sec_mdl-infonce" name="sec_mdl-infonce"></a>

#### The Contrastive Loss <a id="the-contrastive-loss" name="the-contrastive-loss"></a>

Because the exponential term $e^T$ in the DV and NWJ bounds is unnormalized, a
single extreme pair can dominate an entire batch. InfoNCE avoids this
instability by normalizing *within* the batch, forcing the candidates to compete
against one another. Specifically, we draw one *positive* pair
$(x, y^+) \sim P\_{X,Y}$, calling $x$ the *anchor*, together with $N - 1$
*negatives* $y\_2, \ldots, y\_N$ drawn independently from the marginal $P\_Y$. We
score all $N$ candidates with a critic $T(x, y)$ and pass the scores through a
softmax to predict which candidate is the true partner. The *InfoNCE loss*
(Oord et al., 2018) is the resulting cross-entropy:

$$\mathcal{L}\_{\textrm{NCE}} = -\mathbb{E}\left[\log \frac{e^{T(x, y^+)}}{e^{T(x, y^+)} + \sum\_{j=2}^{N} e^{T(x, y\_j)}}\right],$$

<p align="right">(37.7.6)</p>

<a id="eq_mdl-infonce_def" name="eq_mdl-infonce_def"></a>

where the expectation runs over both the positive pair and the $N - 1$
negatives. The corresponding mutual information estimate subtracts this loss
from $\log N$:

$$\hat{I}\_{\textrm{NCE}} = \log N - \mathcal{L}\_{\textrm{NCE}}.$$

<p align="right">(37.7.7)</p>

<a id="eq_mdl-infonce_est" name="eq_mdl-infonce_est"></a>

Some papers write the denominator as an average
$\frac{1}{N}\sum\_{j=1}^N e^{T(x, y\_j)}$, in which case the expected log ratio
directly equals $\hat{I}\_{\textrm{NCE}}$. Conceptually, $\mathcal{L}\_{\textrm{NCE}}$
is simply an $N$-class cross-entropy whose classes are the other examples in the
batch rather than fixed labels. This is the training objective behind CPC,
SimCLR, and CLIP
(Oord et al., 2018; Chen et al., 2020; Radford, 2021),
where $x$ and $y$ are two views or two modalities of the same example and the
remaining examples in the batch serve as negatives.

![The InfoNCE task. Left: an anchor $x$ is scored by the critic against its positive partner $y^+$, drawn jointly with it, and $N-1$ negatives drawn independently from the marginal; the rays carry the scores $T(x, y\_j)$. Right: a softmax over the $N$ scores must identify the positive. The resulting cross-entropy certifies $I(X;Y) \geq \log N - \mathcal{L}\_{\textrm{NCE}}$, a bound that can never exceed $\log N$.](img/mdl-it-infonce-pos-neg.svg)

<a id="fig_mdl-infonce-pos-neg" name="fig_mdl-infonce-pos-neg"></a>

Figure: The InfoNCE task illustrates the setup. In the smallest
nontrivial case, $N = 2$, the model faces a single negative and the loss
reduces to binary cross-entropy: telling the true partner from one distractor.
Even a perfect model can then demonstrate only that it chose the right option
out of two, so the estimate is capped at $\ln 2 = 0.69$ nats.

#### The InfoNCE Bound <a id="the-infonce-bound" name="the-infonce-bound"></a>

The following proposition confirms that minimizing the InfoNCE loss certifies a
lower bound on mutual information, and shows where the $\log N$ ceiling comes
from (Poole et al., 2019).

**Proposition (InfoNCE bound).** For any measurable critic $T$ and any
$N \geq 1$,

$$I(X; Y) \geq \log N - \mathcal{L}\_{\textrm{NCE}}.$$

<p align="right">(37.7.8)</p>

<a id="eq_mdl-infonce_bound" name="eq_mdl-infonce_bound"></a>

Moreover, the right-hand side is at most $\log N$.

**Proof.** Label the candidates $y\_1 = y^+, y\_2, \ldots, y\_N$ and collect them
into a single random bag $V = (Y\_1, \ldots, Y\_N)$, where the negatives
$Y\_{2:N}$ are independent of $(X, Y\_1)$. The strategy is to replace $Y$ with
the bag $V$, construct a normalized conditional distribution over bags given
$X$, and invoke the Barber–Agakov bound.

*Step 1: independent negatives add no information.* By the chain rule for
mutual information ([Section 37.6](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mutual-information)),
$I(X; Y\_1, Y\_{2:N}) = I(X; Y\_1) + I(X; Y\_{2:N} \mid Y\_1)$. Because $Y\_{2:N}$ is
independent of $(X, Y\_1)$, it remains independent of $X$ given $Y\_1$. The
second term is therefore $0$, giving $I(X; V) = I(X; Y)$.

*Step 2: the softmax ratio defines a normalized model.* Here is the key
calculation. Define the rescaled softmax score

$$
\gamma(x, v) = \frac{e^{T(x, y\_1)}}{\frac{1}{N}\sum\_{j=1}^N e^{T(x, y\_j)}},
$$

which takes values in $(0, N]$. Let $p(v)$ be the distribution of a bag of $N$
independent draws from $P\_Y$, including the first slot. Because all $N$ entries
are i.i.d., permuting them leaves $p(v)$ unchanged. Consequently, all $N$
ratios $e^{T(x, Y\_i)} / \left(\frac{1}{N}\sum\_j e^{T(x, Y\_j)}\right)$ have the
same expectation under $p(v)$, and for every fixed $x$ we have

$$
\begin{aligned}
\mathbb{E}\_{p(v)}\left[\gamma(x, V)\right]
&= \frac{1}{N}\sum\_{i=1}^{N} \mathbb{E}\_{p(v)}\left[\frac{e^{T(x, Y\_i)}}{\frac{1}{N}\sum\_{j} e^{T(x, Y\_j)}}\right] \\
&= \mathbb{E}\_{p(v)}\left[\frac{\frac{1}{N}\sum\_{i} e^{T(x, Y\_i)}}{\frac{1}{N}\sum\_{j} e^{T(x, Y\_j)}}\right] = 1.
\end{aligned}
$$

Thus $q(v \mid x) = p(v)\\, \gamma(x, v)$ is a valid conditional probability
distribution over bags.

*Step 3: apply Barber–Agakov to the bag.* Because $Y\_1$ has marginal $P\_Y$ and
is independent of $Y\_{2:N}$, the marginal distribution of $V$ is also $p(v)$.
Applying the ratio form of [Eq. 37.7.3](#eq_mdl-ba_bound) to $(X, V)$ with the roles
of the two variables swapped (using the symmetry of $I$) gives

$$
I(X; V) \geq \mathbb{E}\_{p(x, v)}\left[\log \frac{q(v \mid x)}{p(v)}\right]
= \mathbb{E}\left[\log \gamma(X, V)\right]
= \log N - \mathcal{L}\_{\textrm{NCE}}.
$$

The final equality holds because $\log \gamma$ equals $\log N$ plus the
log-softmax probability assigned to the positive. Combining this with Step 1
proves the bound. Finally, since the softmax probability of the positive cannot
exceed $1$, we have $\mathcal{L}\_{\textrm{NCE}} \geq 0$, and hence the
right-hand side is at most $\log N$. $\blacksquare$

Intuitively, picking the true partner out of $N$ candidates, even with zero
error, demonstrates at most $\log N$ nats: the information contained in a
single choice among $N$ alternatives. No critic can squeeze more information
out of that task, just as a $10$-class classifier could never certify more than
$\ln 10$ nats. Increasing $N$ raises the ceiling, which is one motivation
given for the large batches of contrastive methods such as CPC, SimCLR, and
CLIP. It is not the whole story: as we will see at the end of the section, a
tighter bound is not what makes a representation good. The loss is
minimized by any critic of the form $T^\ast(x, y) = \textrm{pmi}(x, y) + c(x)$,
where $c(x)$ is an arbitrary function of the anchor alone (Exercise
[Optimal InfoNCE critic](#ex_mdl-mutual-information-optimal-critic)).

#### The Ceiling with an Exact Critic <a id="subsec_mdl-infonce-ceiling" name="subsec_mdl-infonce-ceiling"></a>

One might naturally expect that with the exact critic $T = \textrm{pmi}$,
$\hat{I}\_{\textrm{NCE}}$ tracks the true $I(X; Y)$ all the way up to $\log N$
and then flattens out at a sharp corner. Substituting $T = \textrm{pmi}$ into
[Eq. 37.7.7](#eq_mdl-infonce_est) reveals a softer, and more sobering, behavior:

$$\hat{I}\_{\textrm{NCE}} = I(X; Y) - \mathbb{E}\left[\log \frac{1}{N}\sum\_{j=1}^N e^{\textrm{pmi}(x, y\_j)}\right].$$

The estimate equals the true mutual information minus a slack term, which is
nonnegative by the proposition. We can estimate the size of this slack with a
quick back-of-the-envelope calculation. Inside the logarithm sits an average of
$N$ terms: the $N - 1$ negatives are independent of $x$, so each has mean $1$
(the second identity we checked at the start of the section), contributing
roughly $1$ to the average; meanwhile, the positive contributes
$e^{\textrm{pmi}(x, y^+)}/N$, which is roughly $e^I / N$ for a typical pair.
Replacing the random average by this typical value yields

$$\hat{I}\_{\textrm{NCE}} \approx I - \log\left(1 + \frac{e^I}{N}\right) = -\log\left(e^{-I} + \frac{1}{N}\right).$$

<p align="right">(37.7.9)</p>

<a id="eq_mdl-infonce-smooth-min" name="eq_mdl-infonce-smooth-min"></a>

The right-hand side is a smooth minimum of $I$ and $\log N$. It tracks $I$
closely when $e^I \ll N$, approaches $\log N$ when $e^I \gg N$, and bends well
below both in the transition region: right at $I = \log N$, it reads
$\log N - \log 2$, falling $0.69$ nats short. Our initial guess forgot that the
positive sits inside its own denominator alongside negatives that average $1$;
the positive dominates the denominator only once $e^I$ greatly exceeds $N$.

Because replacing a heavy-tailed average with its mean is a rough heuristic, we
should check [Eq. 37.7.9](#eq_mdl-infonce-smooth-min) empirically. For $N = 128$ and
$I = 4$, it predicts $3.6$ nats even though the ceiling $\ln 128 = 4.85$ still
looks comfortably far away. Below, we score all $N \times N$ pairs in a batch
simultaneously: row $i$ pairs anchor $x\_i$ with every $y\_j$, so its diagonal
entry is the positive and the $N - 1$ off-diagonal entries are its negatives.
Although the rows share candidates, the bound remains valid (Exercise
[In-batch negatives and the symmetric loss](#ex_mdl-mi-estimation-in-batch-negatives)). Let us sweep $I(X; Y)$ for
$N = 16$, $128$, and $1024$ (ceilings $2.77$, $4.85$, and $6.93$ nats) and
compare the empirical estimates against the truth.

<a id="mutual-information-log-n-ceiling" name="mutual-information-log-n-ceiling"></a>

```python
def infonce_bound(f):
    """log N minus the InfoNCE loss of an N x N score matrix f[i, j]."""
    return np.log(len(f)) + np.mean(np.diag(f) - logsumexp(f, axis=1))

def exact_scores(x, y, rho):
    """The exact critic T = pmi on all N x N pairs (x_i, y_j) of a batch."""
    return pmi_gauss(x[:, None], y[None, :], rho)

true_mi = np.array([0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7])
rhos = np.sqrt(1 - np.exp(-2 * true_mi))                 # invert mi_gauss
Ns = (16, 128, 1024)
ests = np.array([[np.mean([infonce_bound(exact_scores(*gauss_pair(rng, r, N), r))
                            for _ in range(200 if N <= 128 else 50)])
                  for r in rhos] for N in Ns])              # (N, level)
ceilings = [[np.log(N)] * len(true_mi) for N in Ns]
d2l.plot(true_mi, [*ests, true_mi, *ceilings], 'true I(X;Y) (nats)',
         'InfoNCE estimate (nats)',
         legend=[f'N = {N}' for N in Ns] + ['truth'] + [f'ln {N}' for N in Ns],
         fmts=('C0-', 'C1-', 'C2-', 'k--', 'C0:', 'C1:', 'C2:'),
         figsize=(5.5, 3), legend_loc='outside')
for I in (1, 4, 7):
    k = list(true_mi).index(I)
    print(f'I = {I}:  ' + '   '.join(f'N = {N}: {e:.2f}'
                                     for N, e in zip(Ns, ests[:, k])))
```

None of the curves has a sharp corner. Each peels away from the diagonal early
and bends smoothly toward its ceiling, with all nine printed values falling
within $0.1$ nat of [Eq. 37.7.9](#eq_mdl-infonce-smooth-min). At $I = 1$, every batch
size lands within about $0.1$ nat of the truth. By $I = 4$, a batch of $128$
reports only $3.7$ nats, and even $N = 1024$ begins to lag slightly behind. At
$I = 7$, just past its ceiling of $6.93$, $N = 1024$ reports only $6.3$.

Two exact facts explain why this happens. First, the average inside the
logarithm is at least the positive's own term $e^{\textrm{pmi}(x, y^+)}/N$, so
the slack is at least $\mathbb{E}[\textrm{pmi}(x, y^+)] - \log N = I - \log N$,
recovering the $\log N$ ceiling. Second, the slack disappears only in the limit
$N \to \infty$ (Exercise [Optimal InfoNCE critic](#ex_mdl-mutual-information-optimal-critic)). The
hard ceiling $\log N$ is merely the crudest symptom of this finite-batch slack.

This smooth compression also makes the estimate difficult to invert. With
$N = 128$, a reading of $3.7$ corresponds to $4$ nats and a reading near $4.75$
corresponds to $7$ nats, squeezing every true value from $4$ nats to infinity
into the top $1.2$ nats of the scale.

Image classification puts these numbers in perspective. Suppose two views of an
image each determine its class among $1{,}000$ balanced categories. Because the
label is a function of either view, the data-processing inequality
([The Data-Processing Inequality](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-dpi)) implies that the two views share at least the
entropy of the label, $\ln 1000 = 6.91$ nats. An InfoNCE loss with $N = 128$
candidates can never certify anything close to that, and even with $N = 1024$
the estimate reads only $6.3$ when the true shared information is $7$. Whether
two views retain enough information for fine-grained classification simply
cannot be read off such a number.

#### Exact Critics Compared <a id="subsec_mdl-exact-critics" name="subsec_mdl-exact-critics"></a>

We can now compare DV, NWJ, and InfoNCE on equal footing: batch size $N = 128$,
each given the exact optimal critic $T^\ast = 1 + \textrm{pmi}$ (adding a constant
leaves InfoNCE unchanged). DV and NWJ draw their independent pairs from the $N$
mismatched pairs of the batch, and the heavy-tailed behavior we noted earlier
lets us predict what will happen before running a single line of code.

A typical joint pair has pmi close to $I$. Under the product distribution
$P\_X \otimes P\_Y$, such a pair occurs with probability roughly $e^{-I}$, since
$p(x)\\,p(y) = p(x, y)\\,e^{-\textrm{pmi}}$. In other words, roughly one
mismatched pair in $e^I$ looks plausible enough to pass for a genuine pair.
Each of these *rare pairs* carries a huge weight $e^{\textrm{pmi}} \approx e^I$,
and together they account for the entire expectation $\mathbb{E}[e^{\textrm{pmi}}] = 1$.
A batch of size $N$ contains roughly $N e^{-I}$ such pairs on average: about
six at $I = 3$, two at $I = 4$, and only $0.3$ at $I = 6$.

As long as a batch contains several rare pairs, its sample average of
$e^{\textrm{pmi}}$ stays near $1$ and all three bounds should agree. Once the
expected count $N e^{-I}$ drops below $1$, most batches contain no rare pairs
at all. Call such a batch *starved*. On a starved batch, the average of
$e^{\textrm{pmi}}$ is close to zero: NWJ then reports the batch mean of $T^\ast$
minus almost nothing (about $I + 1$, one nat too high), while DV subtracts the
logarithm of a tiny number and overshoots by many nats.

Because NWJ is unbiased, something must balance those starved batches. That
counterweight is a *hit* batch, one that happens to contain a mismatched pair
with $e^{\textrm{pmi}} \geq N$. A single such pair adds at least $1$ to the
batch mean of $e^{\textrm{pmi}}$ and drags NWJ down by at least a nat, leaving
it near $I$ or occasionally far below. At $I = 6$, a rare pair has
$e^{\textrm{pmi}} \approx e^6 = 403 \gt  N$, so every batch that contains one is a
hit batch. With an average of $0.3$ rare pairs per batch, roughly one batch in
four should be hit, while most of the remaining batches are starved.

InfoNCE behaves completely differently. Because it normalizes within the batch,
a convincing negative affects at most one row of the softmax. It should stay
steady right where [Eq. 37.7.9](#eq_mdl-infonce-smooth-min) predicts, around $4.6$
nats at $I = 6$. Notice that the crossover $N e^{-I} \approx 1$ occurs at
$I \approx \ln N$. The logarithm of the batch size limits DV and NWJ just as
much as it limits InfoNCE; DV and NWJ simply hide that limit behind exploding
variance instead of a visible ceiling.

Let us test these predictions by drawing $200$ batches at each level of $I$.
Because heavy-tailed distributions distort sample means and standard
deviations, we report the median and interquartile range for each bound, along
with the sample mean for NWJ. The final two columns track the fraction of
starved batches (mean $e^{\textrm{pmi}} \lt  0.1$) and the fraction of hit batches
($\max e^{\textrm{pmi}} \geq N$), and the plot compares the three medians.

<a id="mutual-information-perfect-critic-bounds" name="mutual-information-perfect-critic-bounds"></a>

```python
def quartiles(a):
    """Median and quartiles of a list of batch values, as text."""
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return f'{med:5.2f} [{q1:5.2f}, {q3:5.2f}]'

N, true_mi = 128, np.array([0.5, 1, 2, 3, 4, 5, 6])
medians = []
# Last two columns: share of batches whose mean e^pmi over mismatched pairs
# is below 0.1, and share holding a mismatched pair with e^pmi >= N.
print(f'{"I":>3}  {"DV median [IQR]":20}  {"NWJ median [IQR]":20}  '
      f'{"NWJ mean":>8}  {"InfoNCE median [IQR]":20}  {"<0.1":>4}  {">=N":>4}')
for I in true_mi:
    rho, batches = np.sqrt(1 - np.exp(-2 * I)), []
    for _ in range(200):
        x, y = gauss_pair(rng, rho, N)
        T_joint = 1 + pmi_gauss(x, y, rho)               # T* on true pairs
        T_prod = 1 + pmi_gauss(x, np.roll(y, 1), rho)    # T* on mismatched
        e_pmi = np.exp(T_prod - 1)                       # e^pmi, mismatched
        batches.append((T_joint.mean() - (logsumexp(T_prod) - np.log(N)),  # DV
                        T_joint.mean() - e_pmi.mean(),                     # NWJ
                        infonce_bound(exact_scores(x, y, rho)),
                        e_pmi.mean() < 0.1, e_pmi.max() >= N))
    dv, nwj, nce, low, rare = np.array(batches).T
    medians.append([np.median(a) for a in (dv, nwj, nce)])
    print(f'{I:3.1f}  {quartiles(dv)}  {quartiles(nwj)}  {nwj.mean():8.2f}'
          f'  {quartiles(nce)}  {low.mean():4.0%}  {rare.mean():4.0%}')
d2l.plot(true_mi, [*np.array(medians).T, true_mi, [np.log(N)] * len(true_mi)],
         'true I(X;Y) (nats)', 'median batch value (nats)',
         legend=['DV', 'NWJ', 'InfoNCE', 'truth', 'ln N'], ylim=[0, 8],
         fmts=('C0-', 'C1-', 'C2-', 'k--', 'k:'), figsize=(5.5, 3),
         legend_loc='outside')
```

Up to $I = 3$, all three medians stay within about $0.2$ nat of the truth,
almost no batch is starved or hit, and InfoNCE displays the tightest spread.
Beyond that point, starved batches appear right on schedule: at most about one
in ten at $I = 4$, roughly a third at $I = 5$, and more than half at $I = 6$.

In the $I = 6$ row, NWJ's median climbs to about $7 = I + 1$ with its upper
quartile sitting right on top of it, meaning that half of all batches overshoot
by roughly a full nat. The quarter or so of hit batches drag the sample mean
back to within about half a nat of $6$. DV fares even worse: its median sits
several nats above the truth, and its upper quartile reaches into the tens,
sending its curve right off the top of the plot. InfoNCE, by contrast, reads a
rock-steady $4.6$ nats with an interquartile range under $0.1$.

We can also calculate NWJ's spread analytically. Its mismatched-pair term is a
batch average of $e^{\textrm{pmi}}$, whose variance is $(e^{2I} - 1)/N$. At
$I = 6$ and $N = 128$, that works out to a standard deviation of $36$ nats,
driven by extreme hit batches so rare that $200$ draws rarely contain one
(Exercise [Heavy tails of the exponentiated pmi](#ex_mdl-mi-estimation-heavy-tails)).

None of this contradicts the variational inequalities, which hold for
population expectations. Rather, it shows how variational bounds reconcile with
the distribution-free limit of [Limits of Distribution-Free Estimation](#subsec_mdl-mi-distribution-free).
InfoNCE cannot exceed $\log N$ (with $N$ at most the sample size), so it obeys
the logarithmic limit by construction. DV and NWJ are free to report larger
numbers, but whenever they do, their batch estimates cease to be reliable
lower bounds.

#### Training a Critic <a id="subsec_mdl-infonce-learned-critic" name="subsec_mdl-infonce-learned-critic"></a>

In real applications we do not know the true pmi, so the critic must be
learned from data. When a contrastive loss reports less than the true mutual
information, how do we tell whether the shortfall comes from an imperfect
critic or from the slack of the bound itself? To answer this, let us train a
dual-encoder critic of the exact form used by CLIP and SimCLR: two small
networks $g, h : \mathbb{R} \to \mathbb{R}^{16}$ embed $x$ and $y$, and the
critic is their inner product $T(x, y) = g(x)^\top h(y)$. Computing all
$N \times N$ scores for a batch then takes just one matrix multiplication of
the two embedding matrices, reducing $N^2$ network evaluations to $2N$. We
generate two disjoint pools of $4{,}096$ pairs at $\rho = 0.99$ (true
information $1.96$ nats), one for training and one for evaluation.

<a id="mdl-mi-estimation-training-a-critic-1" name="mdl-mi-estimation-training-a-critic-1"></a>

```python
rho, n_pool = 0.99, 4096
x_tr, y_tr = (a.astype(np.float32) for a in gauss_pair(rng, rho, n_pool))
x_ev, y_ev = (a.astype(np.float32) for a in gauss_pair(rng, rho, n_pool))
```

Each encoder is a multilayer perceptron with two hidden layers of $64$ ReLU
units and Glorot-uniform initialization. On the resulting $N \times N$ score
matrix, the InfoNCE loss is simply standard multi-class cross-entropy where the
target class for row $i$ is $i$, the index of its diagonal positive pair.

<a id="mdl-mi-estimation-training-a-critic-2" name="mdl-mi-estimation-training-a-critic-2"></a>

```python
def encoder(d_out=16, hidden=64):
    """An MLP that embeds a scalar in d_out dimensions."""
    net = torch.nn.Sequential(torch.nn.Linear(1, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, d_out))
    for layer in net[::2]:                          # the Linear layers
        torch.nn.init.xavier_uniform_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    return net

def scores(g, h, x, y):
    """All N x N critic values T(x_i, y_j) = g(x_i) . h(y_j)."""
    return g(x[:, None]) @ h(y[:, None]).T

def infonce_loss(f):
    """Cross-entropy of each row's softmax at its positive, the diagonal."""
    return torch.nn.functional.cross_entropy(f, torch.arange(len(f)))

g, h = encoder(), encoder()
```

We train for $1{,}000$ Adam steps with learning rate $10^{-3}$ on minibatches
of $N = 128$ pairs sampled from the training pool, then wrap the trained model
as `critic_np` so it accepts NumPy arrays just like `exact_scores`.

<a id="mutual-information-infonce-train" name="mutual-information-infonce-train"></a>

```python
opt = torch.optim.Adam([*g.parameters(), *h.parameters()], lr=1e-3)
N = 128
for step in range(1000):
    idx = rng.choice(n_pool, N, replace=False)
    loss = infonce_loss(scores(g, h, torch.tensor(x_tr[idx]),
                               torch.tensor(y_tr[idx])))
    opt.zero_grad()
    loss.backward()
    opt.step()

def critic_np(a, b):
    """The trained critic on NumPy inputs, as an N x N NumPy array."""
    with torch.inference_mode():
        return scores(g, h, torch.tensor(a), torch.tensor(b)).numpy()
```

To separate critic error from bound slack cleanly, we evaluate both the learned
critic and the exact critic on the *same* held-out batches. Below, we partition
the evaluation pool into disjoint batches of size $N \in \\{2, 8, 32, 128\\}$ and
average the InfoNCE bound across them. Notice that a critic trained at $N = 128$
can be evaluated at any other batch size, because the optimal critic
$\textrm{pmi}(x, y) + c(x)$ does not depend on $N$.

<a id="mdl-mi-estimation-training-a-critic-3" name="mdl-mi-estimation-training-a-critic-3"></a>

```python
def infonce_eval(score, x, y, N):
    """Mean InfoNCE bound over the disjoint batches of N pairs in (x, y)."""
    return np.mean([infonce_bound(score(x[i:i + N], y[i:i + N]))
                    for i in range(0, len(x), N)])

exact_np = lambda a, b: exact_scores(a, b, rho)   # the exact critic T = pmi

print('   N   ln N   learned   exact')
for N_ev in (2, 8, 32, 128):
    print(f'{N_ev:4d}  {np.log(N_ev):5.2f}  '
          f'{infonce_eval(critic_np, x_ev, y_ev, N_ev):7.2f}  '
          f'{infonce_eval(exact_np, x_ev, y_ev, N_ev):6.2f}')
print(f'true I(X;Y) = {mi_gauss(rho):.2f} nats')
```

Across every batch size, the learned critic matches the exact critic to within
a few hundredths of a nat. The remaining gap to the true $1.96$ nats therefore
belongs entirely to the bound, closing gradually as $N$ increases until both
critics reach about $1.9$ nats at $N = 128$. Look closely at $N = 8$: the
ceiling $\ln 8 = 2.08$ already sits above the true value of $1.96$, so the
shortfall of roughly $0.55$ nat is not caused by hitting the ceiling. It is the
smooth-minimum slack of the bound, which [Eq. 37.7.9](#eq_mdl-infonce-smooth-min)
predicts at about $0.6$ nat. Of course, a scalar Gaussian pair gives the critic
an easy task; in high dimensions, critic approximation error is no longer
negligible, and without a known ground truth the two sources of error cannot be
disentangled.

Contrastive systems such as SimCLR modify the critic slightly: they normalize
the embeddings $z\_x$ and $z\_y$ to unit length and divide their cosine
similarity by a *temperature* $\tau$, setting
$T(x, y) = \textrm{sim}(z\_x, z\_y)/\tau$ (Chen et al., 2020).
The temperature controls how sharply the softmax separates candidates, and it
introduces a second ceiling of its own. Because cosine similarity lies in
$[-1, 1]$, no two scores can differ by more than $2/\tau$, so a cosine critic
can never certify $2/\tau$ nats or more regardless of how large $N$ is
(Exercise [Temperature of a cosine critic](#ex_mdl-mutual-information-temperature)): that caps the bound
below $4$ nats at $\tau = 0.5$ and below $20$ nats at $\tau = 0.1$. A large
temperature can therefore bottle up the bound well before the batch size does.

In practice, which estimator should we choose? For a pair of one- or
two-dimensional variables sharing at most a few nats, nearest-neighbor counting
is the right tool: KSG landed within about $0.1$ nat of the truth in that
regime. For high-dimensional vectors, none of the estimators in this section
can accurately measure a large mutual information, so the question shifts from
*how much* information two views share to *at least how much*. InfoNCE answers
that question reliably: train it with as many negatives as memory allows and
interpret $\log N - \mathcal{L}\_{\textrm{NCE}}$ strictly as a lower bound. A
reading within a nat or so of $\log N$ tells us only that the views share at
least that much, while a low reading could simply reflect a weak critic. As for
DV and NWJ, they have no sweet spot of their own: several nats below $\log N$,
where their batch estimates remain trustworthy, InfoNCE is nearly as accurate
and far steadier; higher up, their typical minibatch overshoots.

Finally, a tighter lower bound does not automatically produce a better
representation. Tschannen et al. (2020) showed that
downstream task performance correlates poorly with the tightness of the mutual
information bound being maximized: looser bounds often yield stronger
representations, and architectural choices for the encoder and critic matter at
least as much as the estimated information. Two fundamental questions thus
remain open: how to estimate large mutual information reliably in high
dimensions, and why maximizing loose variational bounds still produces such
effective representations.

### Summary <a id="summary-7" name="summary-7"></a>

From finite samples alone, mutual information can be measured directly only
when the variables are low-dimensional and the shared information is modest.
Beyond that regime, every estimator is constrained by the logarithm of the
number of outcomes it can distinguish: $\log b$ for a histogram with $b$ bins,
roughly $\log(n/m)$ for KSG nearest-neighbor counts (which saturate far below
even that ceiling in high dimensions), and $O(\log n)$ for any
distribution-free lower bound. Variational methods sidestep density estimation
by maximizing a lower bound parameterized by a decoder or a critic. InfoNCE,
the cross-entropy objective of contrastive learning, is low-variance and well
behaved, yielding roughly $-\log(e^{-I} + 1/N)$ with an exact critic and never
exceeding $\log N$ for $N$ candidates. Donsker–Varadhan and NWJ have no hard
ceiling, yet their minibatch estimates remain reliable only a couple of nats
below $\log N$. On our Gaussian benchmark, a learned dual-encoder critic
matched the exact pmi critic to within a few hundredths of a nat, confirming
that the observed gap belonged to the bound itself. Even so, the tightness of
an information bound does not by itself predict the quality of a learned
representation.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_mdl-mi-estimation-heavy-tails" name="ex_mdl-mi-estimation-heavy-tails"></a>**Heavy tails of the exponentiated pmi.** ● Let $(X, Y)$ be the Gaussian
   pair with correlation $\rho$, $I = -\tfrac{1}{2}\log(1 - \rho^2)$, and
   $Q = P\_X \otimes P\_Y$. Under $Q$ the mean of $e^{\textrm{pmi}}$ is $1$
   for every $\rho$, although a typical independent pair has
   $e^{\textrm{pmi}}$ near $0$ when $\rho$ is close to $1$.
    1. Show that
       $\mathbb{E}\_Q[e^{2\\,\textrm{pmi}}] = \int p^2/q = 1/(1 - \rho^2) = e^{2I}$,
       so that $e^{\textrm{pmi}}$ has variance $e^{2I} - 1$ under $Q$.
       *Hint:* the integrand is proportional to a Gaussian density with
       precision matrix $2\boldsymbol{\Sigma}^{-1} - \mathbf{I}$, where
       $\boldsymbol{\Sigma}$ is the covariance of the pair, and
       $\det(2\boldsymbol{\Sigma}^{-1} - \mathbf{I}) = 1$.
    1. A random permutation of a batch leaves on average one $y$ paired with
       its own $x$. Show that such a fixed point adds $e^{\textrm{pmi}}/N$ to
       the batch mean of $e^{\textrm{pmi}}$ over the permuted pairs, with
       expectation $e^{2I}/N$: $0.43$, $23$ and $1270$ at $I = 2, 4, 6$ with
       $N = 128$. Why does `np.roll` avoid this?
    1. For the NWJ critic $T^\ast = 1 + \textrm{pmi}$, show that the batch
       estimate has mean $I$ when the mismatched pairs are independent draws,
       and that its mismatched-pair term then has variance $(e^{2I} - 1)/N$:
       standard deviations of $0.65$, $4.8$ and $36$ nats at $I = 2, 4, 6$
       with $N = 128$. Show that the rolled pairs $(x\_j, y\_{j+1})$ of the cell
       give the same variance for $N \geq 3$, although neighboring terms
       share a variable. *Hint:* condition on the shared pair.

1. <a id="ex_mdl-mutual-information-ba-gaussian-decoder" name="ex_mdl-mutual-information-ba-gaussian-decoder"></a>**Barber–Agakov with a Gaussian decoder.** Take the standard bivariate
   Gaussian pair with correlation $\rho$, whose information is
   $-\tfrac{1}{2}\log(1 - \rho^2)$, and the decoders
   $q(x \mid y) = \mathcal{N}(x; a y, s^2)$ with parameters $a \in \mathbb{R}$
   and $s^2 \gt  0$. In the bound [Eq. 37.7.3](#eq_mdl-ba_bound), use the
   differential entropy $h(X) = \tfrac{1}{2}\log(2\pi e)$.
    1. Evaluate the right-hand side of [Eq. 37.7.3](#eq_mdl-ba_bound) as a
       function of $a$ and $s^2$. Maximize it over both parameters and show
       that the maximum is the true information.
    1. The text fixes $s^2 = 1$, which is what training with the squared
       error alone amounts to, and finds the best bound $\rho^2/2$. Show
       that its gap to the true information is
       $D\_{\textrm{KL}}\big(\mathcal{N}(0, 1 - \rho^2) \\,\\|\\, \mathcal{N}(0, 1)\big)$,
       as the proof of the proposition says it must be. How does the gap
       behave as $\rho \to 1$?
    1. Let $\hat{x}(y)$ be any predictor of $X$ with mean squared error $D$.
       Use the decoder $\mathcal{N}(x; \hat{x}(y), D)$ to show that
       $I(X; Y) \geq -\tfrac{1}{2}\log D$. What is the corresponding bound
       when $X \sim \mathcal{N}(0, v)$? Compare it with the Gaussian
       rate–distortion function $R(D) = \tfrac{1}{2}\log(v/D)$ for $D \lt  v$
       of [Rate–Distortion](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-rate-distortion), the least information any
       description of $X$ needs to reach squared error $D$.

1. <a id="ex_mdl-mutual-information-temperature" name="ex_mdl-mutual-information-temperature"></a>**Temperature of a cosine critic.** SimCLR-style systems score candidates
   with $T(x, y) = s(x, y)/\tau$, where
   $s(x, y) = \textrm{sim}(z\_x, z\_y) \in [-1, 1]$ is a cosine similarity and
   $\tau \gt  0$ is the temperature. For one anchor $x$, write
   $s\_j = s(x, y\_j)$, with $y\_1 = y^+$ the positive, and let $\ell$ be the
   loss inside the expectation [Eq. 37.7.6](#eq_mdl-infonce_def).
    1. Show that
       $\mathcal{L}\_{\textrm{NCE}} \geq \log\big(1 + (N-1)e^{-2/\tau}\big)$,
       and hence $\hat{I}\_{\textrm{NCE}} \lt  2/\tau$ for every $N$. Evaluate
       the ceiling $\log N - \log\big(1 + (N-1)e^{-2/\tau}\big)$ for $N = 4096$
       and $\tau \in \\{1, 0.5, 0.1\\}$ (you should find about $2.0$, $4.0$ and
       $8.3$ nats). When does the temperature rather than the batch size
       limit the bound?
    1. Show that $\partial \ell / \partial s\_j = p\_j/\tau$ for every negative
       $j \geq 2$, where $p\_j$ is the softmax probability of candidate $j$.
       Express $\partial \ell / \partial s\_1$ through the $p\_j$.
    1. Show that $\tau \ell \to \max\\{0, \max\_{j \geq 2} s\_j - s\_1\\}$ as
       $\tau \to 0$, and that

       $\displaystyle \ell = \log N - \frac{1}{\tau}\Big(s\_1 - \frac{1}{N}\sum\_{j=1}^N s\_j\Big) + O(\tau^{-2}) \quad \textrm{as } \tau \to \infty.$

       Which negatives drive the gradient in each limit
       (Wang & Liu, 2021)?

1. <a id="ex_mdl-mutual-information-entropy-bounds-samples" name="ex_mdl-mutual-information-entropy-bounds-samples"></a>**Entropy bounds from samples.** ●
   [Limits of Distribution-Free Estimation](#subsec_mdl-mi-distribution-free) states the theorem of
   McAllester & Stratos (2020) informally and proves a version of it
   for entropy; this problem sharpens and applies that proof. Draw a sample
   $S$ of $n$ i.i.d. values from a discrete distribution $p$. The *type* of
   $S$ records, for each $i \geq 1$, how many distinct values occur exactly
   $i$ times in $S$; it forgets which values these are. Let $B$ be a
   function of the type that is a lower confidence bound for every discrete
   distribution: $P\_{S \sim p^n}\big(B \leq H(p)\big) \geq 0.95$ for every
   $p$. Let $\mathcal{T}\_0$ be the type of a sample of $n$ distinct values.
    1. The text applies the guarantee to the uniform distribution on $n^2$
       values. Show that any integer $M \geq n^2/1.9$ serves as well, so
       that $B(\mathcal{T}\_0) \leq \log M$. By how much does this improve
       on $2 \log n$?
    1. Let $p$ be uniform on $M = 2^{256}$ values. How large must $n$ be
       before $2 \log n$ reaches $H(p)$? What does this say about measuring
       the entropy of a cryptographic key from samples?

1. <a id="ex_mdl-mutual-information-optimal-critic" name="ex_mdl-mutual-information-optimal-critic"></a>**Optimal InfoNCE critic.** ● For one anchor $x$ and one bag
   $v = (y\_1, \ldots, y\_N)$ with $y\_1 = y^+$, write
   $\ell(x, v) = -\log\big(e^{T(x, y\_1)} / \sum\_{j=1}^N e^{T(x, y\_j)}\big)$,
   so that $\mathcal{L}\_{\textrm{NCE}}$ of [Eq. 37.7.6](#eq_mdl-infonce_def) is
   its expectation.
    1. Show that replacing $T(x, y)$ by $T(x, y) + c(x)$, for any function
       $c$, leaves $\mathcal{L}\_{\textrm{NCE}}$ unchanged.
    1. Shuffle the bag so that the positive sits at a uniformly random
       position $J$ and the other $N - 1$ positions hold the negatives. Show
       that

       $\displaystyle P(J = i \mid x, y\_1, \ldots, y\_N) = \frac{e^{\textrm{pmi}(x, y\_i)}}{\sum\_{j=1}^N e^{\textrm{pmi}(x, y\_j)}}.$

       Use Gibbs' inequality to conclude that every critic
       $T(x, y) = \textrm{pmi}(x, y) + c(x)$ minimizes
       $\mathcal{L}\_{\textrm{NCE}}$.
    1. For this critic, show that

       $\displaystyle \hat{I}\_{\textrm{NCE}} = I(X;Y) - \mathbb{E}\left[\log \frac{1}{N}\sum\_{j=1}^N e^{\textrm{pmi}(x, y\_j)}\right].$

       Use the law of large numbers to argue that the correction tends to
       zero as $N \to \infty$ when $I(X;Y)$ is finite. Evaluate the
       correction by Monte Carlo at $\rho = 0.99$ and $N = 8$, and compare it
       with the gap between the exact-critic value (about $1.4$) and the
       truth ($1.96$) in [Training a Critic](#subsec_mdl-infonce-learned-critic).
    1. The approximation [Eq. 37.7.9](#eq_mdl-infonce-smooth-min) replaces the
       negatives' share of the average by $1$ and $\textrm{pmi}(x, y^+)$ by
       $I$. Use Jensen's inequality to show that the first replacement
       lowers the estimate and the second raises it. Which of the two wins
       in the table of [The Ceiling with an Exact Critic](#subsec_mdl-infonce-ceiling)?

1. <a id="ex_mdl-mi-estimation-in-batch-negatives" name="ex_mdl-mi-estimation-in-batch-negatives"></a>**In-batch negatives and the symmetric loss.** The cells of
   [Training a Critic](#subsec_mdl-infonce-learned-critic) score all $N \times N$ pairs
   of a batch of $N$ independent pairs $(x\_i, y\_i)$ and use row $i$'s
   off-diagonal entries as the negatives of anchor $x\_i$.
    1. Show that each row satisfies the hypotheses of the InfoNCE
       proposition: its candidates $y\_j$, $j \neq i$, are draws from $P\_Y$
       that are independent of $(x\_i, y\_i)$. Conclude that the mean row loss
       $\mathcal{L}$ certifies $I(X; Y) \geq \log N - \mathcal{L}$ in
       expectation.
    1. The rows share candidates, so their losses are dependent. Does this
       affect the validity of the bound, the expectation of the mean row
       loss, or its variance?
    1. CLIP uses the symmetric loss, the mean of the row-wise and the
       column-wise cross-entropies. Show that it bounds $I(X; Y)$ in the same
       way, with the same ceiling $\log N$.
    1. A joint critic $T(x, y)$, a network applied to the concatenated
       pair, needs $N^2$ network evaluations for the scores of a batch,
       where the separable critic $g(x)^\top h(y)$ needs $2N$. Evaluate both
       counts for CLIP's batches of $N = 32{,}768$. A separable critic
       cannot represent every function of the pair. Show that the pmi of
       the Gaussian pair is separable with embeddings of three dimensions,
       and that two suffice for InfoNCE.

1. <a id="ex_mdl-mutual-information-negative-sampling-pmi" name="ex_mdl-mutual-information-negative-sampling-pmi"></a>**Negative sampling as shifted PMI.** ● Skip-gram with negative
   sampling, the training method of word2vec, scores a center word $w$ and
   a context word $o$ by the inner product
   $s(w, o) = \mathbf{u}\_o^\top \mathbf{v}\_w$ of their vectors. It learns to
   tell the pairs that occur in a corpus from pairs whose context word is
   one of $K$ noise words drawn from a distribution $P$. Let $p(w, o)$ be
   the frequency of the pair among all (center, context) pairs of the
   corpus, with marginals $p(w)$ and $p(o)$. Averaged over the corpus, the
   loss is

   $\displaystyle \ell = -\sum\_{w, o} p(w, o) \log \sigma\big(s(w, o)\big) - K \sum\_{w} p(w) \sum\_{o} P(o) \log \sigma\big(-s(w, o)\big),$

   where $\sigma(s) = 1/(1 + e^{-s})$ is the sigmoid. Assume that the
   embeddings have enough dimensions for every score $s(w, o)$ to be chosen
   independently.
    1. Show that $\ell$ is minimized at
       $s^\ast(w, o) = \log \frac{p(w, o)}{p(w)\\, P(o)} - \log K$, which equals
       $\textrm{pmi}(w, o) - \log K$ when $P$ is the unigram distribution
       $p(o)$ (Levy & Goldberg, 2014).
    1. word2vec draws noise words with probability proportional to their
       count raised to the power $0.75$. Show that $s^\ast$ then differs from
       $\textrm{pmi}(w, o) - \log K$ by a term that depends on $o$ alone.
       For which context words is this term negative? How does it act on
       pairs of rare words, such as the "sri lanka" of Exercise
       [Rare pairs and PMI](34_chapter_mdl-information-theory-05-mutual-information.md#ex_mdl-mutual-information-rare-pairs) of
       [Section 37.6](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mutual-information)?
    1. Compare $s^\ast$ with the optimal InfoNCE critic of Exercise
       [Optimal InfoNCE critic](#ex_mdl-mutual-information-optimal-critic)b. Why does the
       binary classification of negative sampling fix the additive term that
       InfoNCE leaves free?

1. <a id="ex_mdl-mutual-information-compression-phase" name="ex_mdl-mutual-information-compression-phase"></a>[extended] **Compression phase at small scale.** ●●
   Shwartz-Ziv & Tishby (2017) studied fully connected tanh networks of
   widths 12-10-7-5-4-3-2 on the $4096$ binary input patterns of $12$ bits.
   For each hidden layer $Z$ they binned every unit's activation into $30$
   equal intervals of $[-1, 1]$ and computed $I(X;Z)$ and $I(Y;Z)$ from the
   binned values. [The Compression-Phase Debate](#subsec_mdl-compression-debate) describes the
   debate about the compression phase they reported.
    1. Let $X$ be uniform on the $4096$ patterns and let $Z\_{\textrm{bin}}$
       be the binned layer of a deterministic network. Show that the binned
       estimate of $I(X;Z)$ equals $H(Z\_{\textrm{bin}})$ and never exceeds
       $\ln 4096 \approx 8.32$ nats. When does it decrease during training?
    1. Fix a random vector $\mathbf{w} \in \mathbb{R}^{12}$ and let $Y = 1$
       when $\mathbf{w}^\top \mathbf{x}$ exceeds its median over the $4096$
       patterns. Train the tanh network, with a softmax over its two output
       units, by SGD with the cross-entropy loss on a random $85\\%$ of the
       patterns. Plot the trajectory of every hidden layer in the
       information plane $\big(I(X;Z), I(Y;Z)\big)$ over training.
    1. Repeat (b) with ReLU hidden units, binning each unit into $30$ equal
       intervals between $0$ and its largest activation over the run.
    1. Record the fraction of tanh units with $|z| \gt  0.99$ during training.
       Does the decrease of the binned $I(X;Z)$ in (b) track this fraction?
       Which conclusions about compression survive the change of activation
       in (c) (Saxe et al., 2018)?

[Discussions](https://d2l.discourse.group/t/36866)

## Further Reading <a id="sec_mdl-information-theory-further-reading" name="sec_mdl-information-theory-further-reading"></a>

The main sections of this chapter stick to results that we can prove cleanly
and check on small examples. Each short note below picks up where a section
left off, covering neighboring ideas that did not make the core path. If you
are short on time, start with the three topics that show up most directly in
everyday practice: model calibration, the irreducible-loss constant in scaling
laws, and the bias--variance trade-off of mutual-information estimators.
Bits-back coding is also well worth reading simply because the trick is so
clever. Channel capacity and information geometry can easily wait, and nothing
later in the book depends on this page.

### Entropy and Losses <a id="entropy-and-losses" name="entropy-and-losses"></a>

#### Calibration after Training <a id="calibration-after-training" name="calibration-after-training"></a>

In principle, minimizing the population log-loss recovers the true conditional
class probabilities ([The Irreducible Loss](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#subsec_mdl-irreducible-loss)), which are
automatically calibrated. Trained neural networks, however, rarely sit at that
optimum. As Guo et al. (2017) famously observed, modern
networks tend to err in one particular direction: they are overconfident.
One-hot training labels are a major culprit. Because they reward pushing the
winning logit infinitely far ahead of the rest
([Section 37.1](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#sec_mdl-information_theory)), once a network classifies the training
set perfectly, the only way it can keep lowering the loss is to push its
logits further and further apart. Late in training, the same authors see
held-out log-loss begin to climb even while held-out classification error
stays flat: the network is overfitting its probability estimates rather than
its decisions. Temperature scaling ([Section 3.4](08_chapter_linear-classification-01-softmax-regression.md#sec_classification)) fixes much
of this with a single scalar fitted on a held-out validation set. It is the
same temperature parameter used in distillation, repurposed here to soften
overconfident predictions.

How far can a post-hoc recalibration like this go? Let
$\bar{\mathbf{p}}(\mathbf{q})$ denote the actual empirical class frequencies
among all inputs for which the model outputs the probability vector
$\mathbf{q}$. Since any cross-entropy decomposes into an entropy plus a KL
divergence, applying that identity conditionally at each predicted vector
$\mathbf{q}$ splits the held-out log-loss into two pieces:

$$
\mathbb{E}\big[-\log q\_y\big]
= \mathbb{E}\_{\mathbf{q}}\big[D\_{\textrm{KL}}\big(\bar{\mathbf{p}}(\mathbf{q}) \\,\\|\\, \mathbf{q}\big)\big]
{} + \mathbb{E}\_{\mathbf{q}}\big[H\big(\bar{\mathbf{p}}(\mathbf{q})\big)\big].
$$

The first term measures miscalibration in nats: it vanishes if and only if
events actually happen as often as the model's predicted probabilities claim.
The second term is the uncertainty that still remains about the true label
even after we know the model's prediction. Any post-hoc remapping of the
predicted probabilities can drive the first term toward zero, but it can never
reduce the second. Temperature scaling is simply a one-parameter family of
such remappings, which makes it wonderfully simple, though a single scalar
cannot fix a model that is overconfident on some classes and underconfident on
others. More generally, every proper scoring rule admits an analogous
decomposition into a divergence term and an entropy term
(Gneiting & Raftery, 2007).

#### Entropy Relative to a Reference <a id="entropy-relative-to-a-reference" name="entropy-relative-to-a-reference"></a>

In [Differential Entropy](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#subsec_mdl-differential-entropy), we saw an awkward quirk of
differential entropy: switching units from meters to centimeters shifts it up
by $\ln 100$. A KL divergence, by contrast, does not budge, because both
densities inside the ratio rescale by the same factor. We can give entropy the
same coordinate invariance by measuring it against a reference density $m$,
defining $-\int p \log(p/m)\\,dx = -D\_{\textrm{KL}}(p\\|m)$. Ordinary
differential entropy $h$ is just the special case $m = 1$ in whatever units we
happened to pick. Because a uniform density of one per meter is not the same
measure as one per centimeter, that $\ln 100$ shift was really a hidden change
of reference. Jaynes (1968) derives this relative form as the limit of
discrete entropies on increasingly fine grids; with it, the maximum-entropy
principle takes the natural form "stay as close to the reference measure as
the constraints allow." Up to a sign, the KL penalty in a variational
autoencoder ([The Variational Information Bottleneck](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-variational-bottleneck)) is an entropy of
this kind with the prior playing the role of $m$, which is why it remains
invariant under smooth reparameterizations of the latent space.

### Codes and Compression <a id="codes-and-compression" name="codes-and-compression"></a>

#### Compression without a Model <a id="compression-without-a-model" name="compression-without-a-model"></a>

Every compressor in [Section 37.2](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#sec_mdl-coding-compression) relies on an explicit
probabilistic model to predict the next symbol. The Lempel–Ziv family does
away with that requirement altogether. LZ77 (Ziv & Lempel, 1977) replaces
any repeated substring with a short pointer back to an earlier occurrence,
while LZ78 (Ziv & Lempel, 1978) builds up a dictionary of phrases on the
fly as it scans the file. Remarkably, both algorithms are *universal*: for any
stationary ergodic source (roughly, one whose long-run statistics are revealed
by a single long sample), their average code length approaches the true entropy
rate as the file grows, even though nobody tells them anything about the
source in advance. In practice, however, convergence to that limit is slow. On
*The Time Machine*, `zlib` (which pairs LZ77 with Huffman coding) uses $2.84$
bits per character, whereas the simple counting model of
[A Language Model as a Compressor](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#subsec_mdl-lm-compressor), which predicts each character from the
three characters before it, already gets down to $2.55$.

#### Bits-Back Coding <a id="bits-back-coding" name="bits-back-coding"></a>

A latent-variable model such as a variational autoencoder cannot directly
drive the arithmetic coder of [Arithmetic Coding](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#subsec_mdl-arithmetic-coding). The
coder needs the exact marginal probability $p(x)$, whereas the model only
gives us the ELBO ([Section 36.7](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-latent-em-elbo)), a lower bound on
$\log p(x)$ built from an approximate posterior $q(z \mid x)$. Surprisingly,
that lower bound still corresponds to an achievable file length, thanks to a
clever duality: decoding a compressed stream is mathematically the same as
sampling. If you feed random bits into a decoder designed for $q(z \mid x)$,
it consumes roughly $\log\_2 1/q(z \mid x)$ bits and outputs a latent sample
$z$ drawn from $q$.

*Bits-back coding* turns this observation into a practical scheme. Suppose the
sender already has a compressed file holding earlier data points; because good
compression removes redundancy, the bits at the end of that file look
indistinguishable from random coin flips. To encode a new data point $x$, the
sender borrows $\log\_2 1/q(z \mid x)$ bits from the end of the file and
"decodes" them with $q(z \mid x)$ to draw a latent $z$. The sender then
encodes $x$ using $p(x \mid z)$ and $z$ using the prior $p(z)$, appending both
to the file. To unpack $x$, the receiver reverses the process: it decodes $z$
from the prior, decodes $x$ from $p(x \mid z)$, and then *re-encodes* $z$
using $q(z \mid x)$, which puts the borrowed bits right back where they came
from. Overall, the file grew by $\log\_2 1/p(x \mid z) + \log\_2 1/p(z)$ bits
and shrank by $\log\_2 1/q(z \mid x)$ bits, so its expected net growth under
$q$ is the negative ELBO. Because the receiver must undo the sender's
operations in last-in, first-out order, the underlying coder has to behave
like a stack. The bits-back argument itself goes back to
Wallace (1990) and Hinton & Van-Camp (1993), and
Frey & Hinton (1997) built the first working coder from it on top of
traditional arithmetic coding, which behaves like a queue instead. Asymmetric numeral systems (Duda, 2013) are naturally
stack-based, and using them Townsend et al. (2019) demonstrated
compressing MNIST with a small variational autoencoder at rates right near its
negative ELBO.

#### Description Length beyond Two-Part Codes <a id="description-length-beyond-two-part-codes" name="description-length-beyond-two-part-codes"></a>

The two-part code of [Minimum Description Length](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#subsec_mdl-mdl) encodes the model parameters
explicitly at some chosen precision, which makes the total description length
sensitive to how finely we discretize the parameter space. A *prequential*
code avoids sending any parameters at all. Instead, it encodes each data point
using the model fitted to the points seen so far, just like the adaptive
counting model in [A Language Model as a Compressor](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#subsec_mdl-lm-compressor), so the cost of learning
the model is absorbed directly into the data code length.
Blier & Ollivier (2018) used prequential coding to compress the training
labels of deep neural networks and obtained far shorter codes than either
two-part codes or variational codes (which apply bits-back coding to the
network weights). Even a heavily overparameterized network compresses its
labels when measured this way. Grunwald (2007) develops
both prequential codes and normalized maximum likelihood, the code that
minimizes worst-case regret relative to the best model in the class chosen in
hindsight. Pushing this compression viewpoint to its theoretical extreme leads
to Kolmogorov complexity, the length of the shortest computer program that
outputs the data, which unifies all of these ideas, though it is famously
uncomputable (Li & Vitanyi, 2019).

#### The Constant of a Scaling Law <a id="the-constant-of-a-scaling-law" name="the-constant-of-a-scaling-law"></a>

In [Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws), the held-out loss of language models across
many scales is modeled as a constant $E$ plus two power-law terms, one
decaying with the number of parameters and the other with the number of
training tokens (Hoffmann, 2022). It is tempting to read $E$ as
the true entropy of natural text, and in the best case $E$ does correspond to
the entropy rate per token ([The Entropy Rate](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#subsec_mdl-entropy-rate)), the floor
below which no expected loss can fall. In practice, however, $E$ is only a
fitted regression constant extrapolated from losses that all sit well above
it, not a direct measurement of the entropy rate. Earlier work by
Kaplan (2020) fit similar scaling curves with no additive
constant at all, an approximation that must eventually break down at large
enough scale because the loss cannot fall below the entropy floor. Keep in
mind, too, that $E$ is measured per token: constants fitted under different
tokenizers cannot be compared directly until both are converted to bits per
byte ([Bits per Byte](13_chapter_recurrent-neural-networks.md#subsec_bits-per-byte)).

### Comparing Distributions <a id="comparing-distributions" name="comparing-distributions"></a>

#### Rényi Divergences and Privacy <a id="renyi-divergences-and-privacy" name="renyi-divergences-and-privacy"></a>

How much does a randomized algorithm leak about a single training record when
we run it repeatedly? Differential privacy formalizes this leak as a
divergence between the algorithm's output distributions on two datasets that
differ in just that one record. Because differentially private SGD injects
noise at every gradient step and runs for thousands of iterations, we need a
divergence that composes cleanly across independent steps. The Rényi
divergence of order $\alpha$ (Renyi, 1961),

$$
D\_\alpha(P\\|Q) = \frac{1}{\alpha - 1}\log\sum\_x p(x)^\alpha q(x)^{1-\alpha},
$$

has this property. Notice that the logarithm sits *outside* the sum,
whereas an f-divergence applies its convex function inside. Because the sum
factorizes over independent coordinates, the logarithm turns that product into
a sum, so $D\_\alpha$ adds cleanly over independent steps, just like KL
divergence does and unlike $\chi^2$ or total variation distance. Rényi
differential privacy (Mironov, 2017) bounds $D\_\alpha$ for a single noisy
step and then sums that bound over the entire training run. While KL
divergence also adds across steps, it only controls the log-density ratio
$\log(p(x)/q(x))$ on average. Because $D\_\alpha$ increases monotonically with
$\alpha$, interpolating from KL divergence as $\alpha \to 1$ to the worst-case
log-ratio as $\alpha \to \infty$, choosing a larger order $\alpha$ protects
against rare, high-leakage outputs as well.
Van-Erven & Harremoes (2014) provide a thorough catalog of these limits
and inequalities, and Exercise
[Divergence functions and argument order](34_chapter_mdl-information-theory-03-f-divergences.md#ex_mdl-divergences-distances-recover-kl-reverse-kl)d of
[Section 37.3](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-divergences-distances) connects $D\_\alpha$ to the
$\alpha$-divergences.

#### Information Geometry <a id="information-geometry" name="information-geometry"></a>

In [Section 37.3](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-divergences-distances), a quick Taylor expansion showed
that every smooth f-divergence between $q\_{\boldsymbol\theta + \mathbf{h}}$
and $q\_{\boldsymbol\theta}$ reduces, to second order, to the quadratic form
$\tfrac12 f''(1)\\, \mathbf{h}^\top \mathbf{I}(\boldsymbol\theta)\\, \mathbf{h}$
in the Fisher information matrix. That might look like an algebraic
coincidence, yet Chentsov's theorem shows that it could not have turned out
any other way. A positive-definite quadratic form assigns a length to every
infinitesimal step $\mathbf{h}$, turning the space of distributions into a
Riemannian manifold (measuring local steps, whereas the metrics of
[Divergences and Metrics](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-what-is-a-divergence) measure global distances between two
distributions). For distributions on finite sets, Chentsov proved that the
Fisher information is, up to a positive constant, the *only* Riemannian metric
that remains invariant when the raw data are replaced by a sufficient
statistic (Cencov, 1982). Every f-divergence shares this invariance:
since the data can be resampled from a sufficient statistic without knowing
$\boldsymbol\theta$, the data-processing inequality of
[Data Processing](34_chapter_mdl-information-theory-03-f-divergences.md#subsec_mdl-f-div-data-processing) applies in both directions, forcing
equality. Consequently, the local quadratic approximation of any smooth
f-divergence must be a multiple of the Fisher information. Taking gradient
steps whose length is measured in this geometry yields the natural gradient,
which K-FAC approximates with one Kronecker product per layer
([Structured Preconditioners](32_chapter_mdl-optimization-05-adaptive-methods.md#subsec_mdl-preconditioning-ladder)), and the KL trust region of
[Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) is, to second order, a ball in this very metric.
Amari (2016) develops this geometric perspective in full, showing how
maximum likelihood and both steps of the EM algorithm
([Section 36.7](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-latent-em-elbo)) can be understood as orthogonal
projections.

#### Sinkhorn Divergences and Sliced Wasserstein <a id="sinkhorn-divergences-and-sliced-wasserstein" name="sinkhorn-divergences-and-sliced-wasserstein"></a>

Turning an optimal transport distance into a practical loss on high-dimensional
minibatches runs into two obstacles: computational cost and statistical bias.
Entropic regularization ([Entropic Regularization and Sinkhorn Iterations](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#subsec_mdl-sinkhorn)) solves the
computational problem, yet it introduces a subtle bias: the regularized
transport cost from a distribution to itself is strictly nonzero, so a model
trained to minimize it tends to shrink toward a narrower distribution than the
data. The Sinkhorn divergence of Exercise
[Entropic transport and Sinkhorn divergences](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#ex_mdl-divergences-distances-sinkhorn-divergences) in
[Section 37.4](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-test-functions-transport) fixes this by subtracting the
average of the two self-transport costs. Beyond that exercise lies the theorem
that makes it a trustworthy training objective: on a bounded domain, using the
Euclidean distance or its square as the ground cost, the Sinkhorn divergence
is nonnegative, equals zero if and only if the two distributions agree, and
converges to zero if and only if the model converges in distribution to the
data (Feydy et al., 2019).

The *sliced* Wasserstein distance takes a completely different route. If we
project two high-dimensional samples onto a single one-dimensional line,
optimal transport reduces to simply sorting the projected values
([Optimal Transport and the Wasserstein Distance](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-optimal-transport)). Averaging this one-dimensional cost
over many random directions produces the sliced Wasserstein distance
(Bonneel et al., 2015). The catch in high dimensions is that a
random direction rarely aligns with the subspace where two distributions
actually differ. To get around this, Deshpande et al. (2018)
train a discriminator to extract informative features and compute the sliced
Wasserstein distance in that learned feature space instead of raw pixels.

#### Lipschitz Critics in Wasserstein GANs <a id="lipschitz-critics-in-wasserstein-gans" name="lipschitz-critics-in-wasserstein-gans"></a>

The Kantorovich–Rubinstein dual in [Optimal Transport and the Wasserstein Distance](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-optimal-transport)
optimizes over 1-Lipschitz functions, a constraint that an ordinary neural
network does not satisfy out of the box. [Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)
compares the three main ways to enforce it (weight clipping, spectral
normalization, and gradient penalties), while [Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence)
examines gradient penalties in detail. In particular, the penalty of
Gulrajani et al. (2017) nudges the critic's gradient norm
toward one at random points interpolated between real and generated samples,
reflecting the geometric fact that an optimal critic has unit slope along the
transport rays connecting matched points (Exercise
[Optimal critics on the line](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#ex_mdl-test-functions-transport-optimal-critics)d of
[Section 37.4](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-test-functions-transport)).

#### Stein Variational Gradient Descent <a id="stein-variational-gradient-descent" name="stein-variational-gradient-descent"></a>

Drawing samples from a distribution $Q$ known only through its score $s\_Q$
ordinarily requires running a long stochastic random walk
([Section 37.5](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-scores)). In [The Kernel Stein Discrepancy](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-ksd), we saw that the kernel
Stein discrepancy measures how far a sample distribution $P$ sits from such a
model $Q$. Stein variational gradient descent (Liu & Wang, 2016) turns that
discrepancy into a deterministic algorithm that actively transports a set of
particles toward $Q$. Starting from any initial cloud of points with
distribution $P$, each particle $y$ moves in small steps along the velocity
field

$$
v(y) = \mathbb{E}\_{x \sim P}\big[k(x, y)\\, s\_Q(x) + \nabla\_x k(x, y)\big].
$$

The two terms inside the expectation play complementary roles. The first is a
kernel-weighted average of the scores near $y$, which steers particles uphill
toward regions of higher probability density. The second is a repulsive force
that pushes $y$ away from its neighbors, taking over the role of random noise
in Langevin dynamics; without it, every particle would collapse onto a single
mode. When normalized to the unit ball of the reproducing kernel Hilbert space
from [The Kernel Stein Discrepancy](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-ksd), this velocity field is the steepest descent
direction for $D\_{\textrm{KL}}(P\\|Q)$, reducing the KL divergence at rate
$\\|v\\| = \mathrm{KSD}(P, Q)$. Remarkably, the same Stein operator serves both
as a goodness-of-fit test and as a particle transport rule. Although the
particles still require many small steps, the updates are deterministic and
the particles spread out cooperatively, which makes the method well suited to
approximating a posterior with only a few dozen particles, such as the weights
of a small neural network in the original paper.

### Mutual Information <a id="mutual-information-2" name="mutual-information-2"></a>

#### Codes That Approach Capacity <a id="codes-that-approach-capacity" name="codes-that-approach-capacity"></a>

Shannon's channel coding theorem ([Channel Capacity](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-channel-capacity))
guarantees that reliable communication is possible at every rate below channel
capacity, but his proof relies on random codebooks that take exponential time
to decode. Bridging the gap between that existence theorem and practical
hardware took decades. Low-density parity-check (LDPC) codes, decoded
efficiently by passing messages along a sparse factor graph, come remarkably
close to capacity in practice (Richardson & Urbanke, 2008). Polar codes
(Arikan, 2009) go a step further: they are the first explicit code family
provably shown to achieve capacity on symmetric binary-input channels, with
both encoding and decoding running in $O(n \log n)$ operations for block
length $n$. Modern 5G wireless standards put both families to work.

#### Learned Lossy Compression <a id="learned-lossy-compression" name="learned-lossy-compression"></a>

In [Rate–Distortion](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-rate-distortion), we derived the exact rate--distortion
curve for a Gaussian source. For natural photographs, no closed-form
rate--distortion function is known, so any learned image codec represents a
practical operating point somewhere above that unknown frontier.
Balle et al. (2017) train three components jointly: an
encoder, a decoder, and an *entropy model* that defines a learned probability
distribution over the quantized latent representation. Because rounding has
zero gradient almost everywhere, they replace quantization with additive
uniform noise during training. Their objective minimizes $R + \lambda D$,
where the rate $R$ is the arithmetic-coding length of the latent under the
entropy model ([Section 37.2](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#sec_mdl-coding-compression)) and $D$ is the
reconstruction distortion of the decoded image; varying $\lambda$ traces out
the codec's rate--distortion curve by selecting the point with slope
$-\lambda$. In follow-up work, Balle et al. (2018) condition
the entropy model on a second, smaller latent called a *hyperprior*, which
captures spatial variations in image complexity and substantially lowers the
bit rate at the same visual quality.

### Estimating Mutual Information <a id="estimating-mutual-information" name="estimating-mutual-information"></a>

#### Upper Bounds <a id="upper-bounds" name="upper-bounds"></a>

Every variational estimator developed in [Section 37.7](#sec_mdl-mi-estimation) is a
*lower* bound on mutual information. That is useful when you want to maximize
shared information, but it cannot certify that a learned representation keeps
*little* information about a sensitive or protected attribute it is supposed
to discard. Obtaining a genuine upper bound requires access to the conditional
density $p(z \mid x)$, which a stochastic encoder provides. The variational
information bottleneck ([The Variational Information Bottleneck](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-variational-bottleneck)) is one
such upper bound, using a fixed marginal approximation $r(z)$. The contrastive
log-ratio upper bound, or CLUB (Cheng et al., 2020), removes the need
for $r(z)$ altogether: it averages $\log p(z \mid x)$ over matched pairs in a
minibatch and subtracts the average over mismatched pairs. When $p(z \mid x)$
is the true encoder density, CLUB is an upper bound in expectation. Between a
representation and a protected attribute, however, no analytic conditional
density is available, so one must fit a neural network in its place. The upper
bound then holds only if the fitted conditional is closer in KL divergence to
the true joint distribution than to the product of the marginals, a condition
that cannot be verified without the very density we were missing in the first
place.

#### Bias and Variance of the Bounds <a id="bias-and-variance-of-the-bounds" name="bias-and-variance-of-the-bounds"></a>

Even when given the exact optimal critic, variational bounds face a sharp
trade-off: NWJ is unbiased on average but suffers from high variance, whereas
InfoNCE is low-variance but capped at $\log N$
([Exact Critics Compared](#subsec_mdl-exact-critics)). Poole et al. (2019)
introduce a single mixing parameter that smoothly interpolates between the two
bounds, letting you dial along this trade-off. Worse still,
Song & Ermon (2020b) prove that the variance explosion is fundamental
rather than an artifact of any one objective: for both NWJ and
Donsker--Varadhan bounds, the estimator variance grows exponentially with the
true mutual information, even with an exact critic. Their proposed fix clips
the critic's density ratio, which tames the variance at the cost of
introducing bias. In short, every available remedy shifts error between
variance and bias rather than eliminating it.

Because ground-truth mutual information is rarely known on real data, the same
authors suggest self-consistency sanity checks that require no known answer: a
reliable estimator should remain unchanged when a deterministic function of
one variable is appended to that variable, and it should double when a single
pair $(X, Y)$ is replaced by two independent copies of itself. On image
datasets, the standard estimators they evaluate fail these basic tests. As a
practical rule of thumb, always compare a reported mutual information estimate
of several nats against the logarithm of the batch size, and trust an
estimator on your own data only after verifying that it passes these
consistency checks there.

#### Noisy Networks and the Bottleneck View <a id="noisy-networks-and-the-bottleneck-view" name="noisy-networks-and-the-bottleneck-view"></a>

The compression debate of [The Compression-Phase Debate](#subsec_mdl-compression-debate) began when
Tishby & Zaslavsky (2015) proposed plotting each layer of a neural
network against the information bottleneck frontier
([The Information Bottleneck](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-information-bottleneck)), which tracks the maximum $I(Y; Z)$
achievable for a given $I(X; Z)$. As we saw in that subsection, however, the
idea runs into a mathematical snag: in a deterministic network fed continuous
inputs, $I(X; Z)$ is formally infinite, leaving no finite compression curve
to track. Goldfeld et al. (2019) make the question well
posed by injecting small Gaussian noise into the hidden activations, which
renders $I(X; Z)$ finite. Under this noisy model, $I(X; Z)$ can indeed
decrease during training, and the authors trace that drop to geometric
clustering as hidden representations from the same class pull closer together.
This clustering, they argue, is what earlier binned mutual-information
estimates on deterministic networks were really picking up all along.

### General Information Theory Resources <a id="general-information-theory-resources" name="general-information-theory-resources"></a>

**Books**

- [Elements of Information Theory — Cover & Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X): the classic graduate reference that develops entropy, KL divergence (here called relative entropy), mutual information, and their chain rules from first principles, alongside source coding, channel capacity, and rate--distortion theory; accompanies [Section 37.1](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#sec_mdl-information_theory), [Section 37.2](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#sec_mdl-coding-compression), and [Section 37.6](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mutual-information).
- [Information Theory, Inference, and Learning Algorithms — David MacKay](https://www.inference.org.uk/mackay/itila/): freely available online; weaves information theory and machine learning together throughout, with chapters on symbol codes and stream codes (including arithmetic coding) that accompany [Section 37.2](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#sec_mdl-coding-compression).
- [Information Theory: From Coding to Learning — Polyanskiy & Wu](https://www.cambridge.org/9781108832908): a modern graduate text geared toward statistics and machine learning, whose treatment of f-divergences, variational representations, and data processing accompanies [Section 37.3](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-divergences-distances) and [Section 37.6](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mutual-information); the [MIT 6.441 lecture notes](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/) from which the book grew are freely available.
- [Computational Optimal Transport — Peyré & Cuturi](https://optimaltransport.github.io/book/): covers Wasserstein distances, entropic regularization, and Sinkhorn iterations for data science, supporting the transport half of [Section 37.4](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-test-functions-transport); the full text is also on [arXiv](https://arxiv.org/abs/1803.00567).
- [The Minimum Description Length Principle — Peter Grünwald](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/): develops statistical learning as data compression through two-part and universal codes, expanding on [Minimum Description Length](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#subsec_mdl-mdl); the core ideas are also presented in a [freely available tutorial](https://arxiv.org/abs/math/0406077).

**Courses, tutorials, and software**

- [Stanford EE376A Information Theory — Tsachy Weissman](https://web.stanford.edu/class/ee376a/): an accessible course with public, student-scribed [lecture notes](https://web.stanford.edu/class/ee376a/files/scribes/lecture_notes.pdf) covering entropy, prefix codes, and typical sets, accompanying [Section 37.1](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#sec_mdl-information_theory) and [Section 37.2](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#sec_mdl-coding-compression).
- [Visual Information Theory — Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/): an intuitive visual introduction that builds from codeword lengths to entropy, cross-entropy, and mutual information; accompanies [Section 37.1](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#sec_mdl-information_theory), [Section 37.2](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#sec_mdl-coding-compression), and [Section 37.6](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mutual-information).
- [From GAN to WGAN — Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/): a clear walkthrough comparing the KL, Jensen--Shannon, and Wasserstein losses for generative models, paralleling [Section 37.3](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-divergences-distances) and [Section 37.4](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-test-functions-transport).
- [POT: Python Optimal Transport — Flamary et al.](https://pythonot.github.io/): an open-source Python library providing solvers for both exact optimal transport and entropically regularized Sinkhorn iterations, useful for computing the distances of [Optimal Transport and the Wasserstein Distance](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-optimal-transport) on your own datasets.
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/): an accessible tutorial explaining why score functions avoid normalizing constants and how score matching fits them to data (covering [Section 37.5](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-scores)) before moving on to sampling and diffusion models.

**Foundational papers**

- [Language Modeling Is Compression — Delétang et al.](https://arxiv.org/abs/2309.10668): pairs an arithmetic coder with a language model's next-token probabilities, the exact idea demonstrated in [A Language Model as a Compressor](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#subsec_mdl-lm-compressor).
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization — Nowozin et al.](https://arxiv.org/abs/1606.00709): shows that any f-divergence yields an adversarial training objective via its Fenchel conjugate lower bound, as derived in [The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual).
- [A Kernel Two-Sample Test — Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html): introduces the maximum mean discrepancy, its unbiased two-sample estimator, and the resulting hypothesis test from [Integral Probability Metrics and MMD](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-ipm-mmd).
- [Wasserstein GAN — Arjovsky et al.](https://arxiv.org/abs/1701.07875): replaces the Jensen--Shannon divergence with the Wasserstein-1 distance so that gradients remain informative even when supports do not overlap; accompanies [Optimal Transport and the Wasserstein Distance](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-optimal-transport).
- [Estimation of Non-Normalized Statistical Models by Score Matching — Aapo Hyvärinen](https://jmlr.org/papers/v6/hyvarinen05a.html): fits unnormalized models by matching the gradient of the log-density to that of the data and eliminating the unknown data score via integration by parts, the two key steps of [Section 37.5](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-scores).
- [A Kernelized Stein Discrepancy for Goodness-of-fit Tests — Liu, Lee & Jordan](https://proceedings.mlr.press/v48/liub16.html): tests whether a sample comes from a model known only through its score using pairwise kernel evaluations, as presented in [The Kernel Stein Discrepancy](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-ksd).
- [The Information Bottleneck Method — Tishby, Pereira & Bialek](https://arxiv.org/abs/physics/0004057): formulates the problem of compressing $X$ while preserving information about $Y$, the framework studied in [The Information Bottleneck](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-information-bottleneck).
- [Estimating Mutual Information — Kraskov, Stögbauer & Grassberger](https://arxiv.org/abs/cond-mat/0305641): estimates the mutual information of continuous variables from nearest-neighbor distances, the estimator of [The KSG Estimator](#subsec_mdl-ksg) on which scikit-learn's [`mutual_info_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) is built.
- [On Variational Bounds of Mutual Information — Poole et al.](https://arxiv.org/abs/1905.06922): unifies the Barber--Agakov, Donsker--Varadhan, NWJ, and InfoNCE bounds in a single framework and analyzes their bias--variance trade-offs, accompanying [Variational Lower Bounds](#sec_mdl-mi-variational-bounds).
- [Representation Learning with Contrastive Predictive Coding — van den Oord et al.](https://arxiv.org/abs/1807.03748): introduces the InfoNCE loss as a lower bound on mutual information for self-supervised representation learning, as developed in [InfoNCE](#sec_mdl-infonce).

[Discussions](https://d2l.discourse.group/t/36867)
