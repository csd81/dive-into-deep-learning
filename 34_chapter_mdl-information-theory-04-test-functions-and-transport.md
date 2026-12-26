# Information Theory and Divergences — Part 4 of 6

Part 4 of 6 of [Information Theory and Divergences](34_chapter_mdl-information-theory.md).

## Test Functions and Transport <a id="sec_mdl-test-functions-transport" name="sec_mdl-test-functions-transport"></a>

A model whose samples miss the data learns nothing from an f-divergence: on
disjoint supports, every member of that family reduces to a constant
([The f-Divergence Template](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-divergences)), and a constant has zero gradient. That
diagnosis came from an extreme example, two point masses. Real distributions
usually have spread: two Gaussians overlap everywhere because their tails
never reach zero. Does a little overlap bring the gradient back? The f-divergences also left us with a practical burden: because
they depend on the density ratio $p/q$, which raw samples do not provide, we
had to train a critic network just to estimate the divergence
([The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual)). Can we compare two distributions from samples
alone, with no critic at all?

To answer the first question with numbers, let the data distribution be
$P = \mathcal{N}(0, 1)$ and the model be $Q = \mathcal{N}(d, 1)$, the same
bell curve shifted by $d$ standard deviations, where $d$ is the model's single
parameter. Below, after importing the libraries we need, we evaluate the five
comparisons from [Table: Five comparisons of the point masses $\delta\_0$ and $\delta\_d$](34_chapter_mdl-information-theory-03-f-divergences.md#tab_mdl-point-mass-table) on this pair along with
their slopes in $d$, which are the gradients the model would receive during
training. The formulas used in the code are derived in the previous section
and this one; for now, focus only on the printed numbers, which we will refer
to as the opening table.

<a id="mdl-test-functions-transport-test-functions-and-transport-1" name="mdl-test-functions-transport-test-functions-and-transport-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-test-functions-transport-test-functions-and-transport-2" name="mdl-test-functions-transport-test-functions-and-transport-2"></a>

```python
from scipy import optimize
from scipy.stats import norm
```

<a id="mdl-test-functions-transport-test-functions-and-transport-3" name="mdl-test-functions-transport-test-functions-and-transport-3"></a>

```python
def js(d, x=np.linspace(-12, 20, 6401)):
    """JS divergence of N(0, 1) and N(d, 1) by quadrature on the grid x."""
    log_p, log_q = norm.logpdf(x), norm.logpdf(x, loc=d)
    log_m = np.logaddexp(log_p, log_q) - math.log(2)    # log of the mixture
    terms = np.exp(log_p) * (log_p - log_m) + np.exp(log_q) * (log_q - log_m)
    return terms.sum() * (x[1] - x[0]) / 2

comparisons = {                       # N(0, 1) against N(d, 1), RBF ell = 1
    'KL': lambda d: d ** 2 / 2,
    'JS': js,
    'TV': lambda d: 2 * norm.cdf(d / 2) - 1,
    'MMD^2': lambda d: 2 / math.sqrt(3) * (1 - math.exp(-d ** 2 / 6)),
    'W1': lambda d: d}
h = 1e-3                              # step of the central difference
print('   d' + ''.join(f'{name:>8s} {"slope":>7s}' for name in comparisons))
for d in (0.5, 1.0, 2.0, 4.0, 8.0):
    print(f'{d:4.1f}' + ''.join(
        f'{f(d):8.3f} {(f(d + h) - f(d - h)) / (2 * h):7.1e}'
        for f in comparisons.values()))
```

When the two Gaussians are half a standard deviation apart, all five slopes
lie between $0.1$ and $1$, so any of these objectives would train the model
effectively. By $d = 8$, however, the Jensen--Shannon divergence has saturated at $0.693$
and total variation at $1.000$ (the same constants $\log 2$ and $1$ we saw for
disjoint point masses), and both slopes have fallen to roughly $10^{-4}$. Overlapping tails do not rescue them. The KL divergence still has a
healthy slope equal to $d$ itself, but only because a Gaussian model assigns
positive density to every data point; an implicit generator whose samples lie
on a low-dimensional surface has no such density. That leaves the two
distances that remained informative for point masses. $\textrm{MMD}^2$ grows
initially but stalls by $d = 8$, reaching $1.155$ with a slope below
$10^{-4}$. Only $W\_1$ stays linear, equaling $d$ with a slope of $1$ at every
separation.

Neither MMD nor $W\_1$ relies on the density ratio $p/q$. Instead, MMD compares
how $P$ and $Q$ *average* a class of functions: averages can be estimated
directly from samples, and the choice of function class governs how far apart
two distributions can be and still produce a useful signal. $W\_1$ begins from a geometric question: how far must probability mass travel
to reshape one distribution into the other? Surprisingly, it turns out to be a
comparison of averages as well. Two results organize the rest of this section. Over a fixed
set of features, the comparison of averages admits a closed form with no
auxiliary network to train. Meanwhile, the minimum cost of moving mass equals
the largest gap in averages over functions of slope at most one, which is the
duality behind the Wasserstein GAN ([Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)). Throughout,
$P$ denotes the data and $Q$ the model, and we work with concrete examples on
the real line.

### Integral Probability Metrics and MMD <a id="sec_mdl-ipm-mmd" name="sec_mdl-ipm-mmd"></a>

#### Classes of Test Functions <a id="classes-of-test-functions" name="classes-of-test-functions"></a>

Total variation is a proper metric, yet it still flattened out in the opening
table. Its variational form explains both why that happened and how to fix it:
total variation is the largest disagreement between $P$ and $Q$ over the
probability of any event $A$ ([Total Variation, Pinsker's Inequality, and Data Processing](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-tv-pinsker)), namely
$\textrm{TV}(P, Q) = \sup\_A |P(A) - Q(A)|$. Since the probability of an event
is simply the expectation of its indicator function, total variation is a
supremum, taken over a class of functions, of the difference between two
averages. Nothing forces us to restrict ourselves to indicator functions.
Given any class $\mathcal{G}$ of *test functions* $g$, the **integral
probability metric** (IPM) (Muller, 1997) is defined as

$$
\textrm{IPM}\_{\mathcal{G}}(P, Q)
= \sup\_{g \in \mathcal{G}} \\,\big( \mathbb{E}\_{x \sim P}[g(x)] - \mathbb{E}\_{x \sim Q}[g(x)] \big).
$$

<p align="right">(37.4.1)</p>

<a id="eq_mdl-ipm-def" name="eq_mdl-ipm-def"></a>

Think of $\mathcal{G}$ as a panel of auditors, each scoring points in the
space; the IPM reports the largest gap in average score that any auditor on
the panel can uncover. Every class we consider is symmetric, meaning $-g$
belongs to $\mathcal{G}$ whenever $g$ does, so the gap is always non-negative
and symmetric in $P$ and $Q$. Whether the IPM vanishes only when $P = Q$, as
the word "metric" promises, depends on whether $\mathcal{G}$ is rich enough to
distinguish any two distinct distributions. The critic of
[The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual) played a similar auditing role, but with a crucial
difference: in the variational bound
$D\_f(P\\|Q) \geq \mathbb{E}\_P[T] - \mathbb{E}\_Q[f^\ast(T)]$, the convex conjugate
$f^\ast$ automatically keeps an unconstrained critic $T$ in check. In an IPM, $g$
is averaged directly under both $P$ and $Q$, so nothing constrains $g$ except
membership in $\mathcal{G}$. Everything therefore hinges on choosing the right
class.

Three function classes take center stage here:

- Bounded functions with $|g| \leq \tfrac{1}{2}$ recover total variation. An
  indicator function minus $\tfrac{1}{2}$ satisfies this bound, the constant
  cancels in the difference of averages, and $g = \tfrac{1}{2}\\,\textrm{sign}(p - q)$
  attains the supremum.
- Functions that are linear in a fixed set of features yield the **maximum
  mean discrepancy** (MMD) (Gretton et al., 2012), which we
  construct next.
- Functions with slope at most one yield the Wasserstein distance, covered in
  detail in [Optimal Transport and the Wasserstein Distance](#sec_mdl-optimal-transport).

Why not simply choose the largest possible class $\mathcal{G}$ every time? A
useful class must satisfy two competing requirements, and making $\mathcal{G}$
too large breaks the first. First, sample averages must track true
expectations. While samples let us estimate expectations directly without a
density ratio, an overly rich panel of auditors will always find spurious gaps
between finite samples. For example, two independent samples of $1{,}000$
points drawn from the *same* continuous distribution share no points at all.
The indicator function of the first sample averages to $1$ on the first sample
and $0$ on the second, so the empirical total variation is $1$ regardless of
whether $P$ and $Q$ are identical. To avoid this, $\mathcal{G}$ must be small
or smooth enough to exclude such spiky functions.

Second, the gap should keep growing as $P$ and $Q$ move farther apart, which
requires $\mathcal{G}$ to contain functions that grow with distance. Total
variation has none: because its test functions are bounded by $\tfrac{1}{2}$,
its gap can never exceed $1$. The largest disagreement occurs on the event
$\\{p \gt  q\\}$, which for the two Gaussians in the opening table is the half-line
$x \lt  d/2$. Computing the probability of that half-line under both Gaussians
gives $\textrm{TV} = \Phi(d/2) - \Phi(-d/2) = 2\Phi(d/2) - 1$, where $\Phi$ is
the standard normal cumulative distribution function (CDF). That value reaches
$0.954$ at $d = 4$ and lies within $10^{-4}$ of $1$ at $d = 8$. Once a step
function separates the two bell curves almost completely, pushing them farther
apart changes the score by virtually nothing. Total variation fails both
requirements, and we will judge our next two classes against both.

#### Mean Features and Kernels <a id="mean-features-and-kernels" name="mean-features-and-kernels"></a>

Let us build a better class from the ground up, starting from the smallest
possible panel of auditors and testing each step on a single pair:
$P = \mathcal{N}(0, 1)$ against $Q = \mathcal{N}(0, 4)$, which share the same
mean but differ in variance.

Start with the simplest choice, linear test functions $g(x) = w\\, x$ with
$|w| \leq 1$. Here
$\mathbb{E}\_P g - \mathbb{E}\_Q g = w\\,(\mathbb{E}\_P X - \mathbb{E}\_Q X)$, so
taking the supremum over $|w| \leq 1$ gives $|\mathbb{E}\_P X - \mathbb{E}\_Q X|$,
the distance between the two means. That panel is blind to variance, and on
our test pair it reports $0$.

To see spread as well as location, add a second feature. Define the feature
map $\boldsymbol{\varphi}(x) = (x, x^2)$ and take linear combinations
$g(x) = \mathbf{w}^\top \boldsymbol{\varphi}(x)$ with $\\|\mathbf{w}\\| \leq 1$.
Writing $\mathbf{m}\_P = \mathbb{E}\_P[\boldsymbol{\varphi}(x)]$ for the *mean
feature* of $P$ (and similarly $\mathbf{m}\_Q$ for $Q$), the gap in averages is
$\mathbb{E}\_P g - \mathbb{E}\_Q g = \mathbf{w}^\top(\mathbf{m}\_P - \mathbf{m}\_Q)$.
By the Cauchy--Schwarz inequality, the maximum of a linear function over the
unit ball is simply the Euclidean norm of its coefficient vector:

$$
\textrm{MMD}(P, Q) = \sup\_{\\|\mathbf{w}\\| \leq 1} \mathbf{w}^\top(\mathbf{m}\_P - \mathbf{m}\_Q)
= \\|\mathbf{m}\_P - \mathbf{m}\_Q\\|.
$$

<p align="right">(37.4.2)</p>

<a id="eq_mdl-mmd-features" name="eq_mdl-mmd-features"></a>

Thus MMD is the distance between the mean feature vectors of $P$ and $Q$, and
the supremum has disappeared altogether. On our test pair, the mean features
are $\mathbf{m}\_P = (0, 1)$ and $\mathbf{m}\_Q = (0, 4)$, giving
$\textrm{MMD}^2 = 0^2 + 3^2 = 9$: the comparison now detects differences in
both means and second moments.

Next, expand the squared norm. Because the product of two expectations equals
the expectation of a product over independent draws, we can write
$\\|\mathbf{m}\_P\\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$
for independent $x, x' \sim P$. Doing the same for independent $y, y' \sim Q$
and the cross term gives
$\\|\mathbf{m}\_P - \mathbf{m}\_Q\\|^2 =
\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle +
\mathbb{E}\langle\boldsymbol{\varphi}(y), \boldsymbol{\varphi}(y')\rangle -
2\\,\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(y)\rangle$.
Notice that the features $\boldsymbol{\varphi}(x)$ never appear alone; only
their inner products do. Defining the **kernel**
$k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$,
we obtain

$$
\textrm{MMD}^2(P, Q)
= \mathbb{E}\_{x, x' \sim P}[k(x, x')] + \mathbb{E}\_{y, y' \sim Q}[k(y, y')]
- 2\\, \mathbb{E}\_{x \sim P, y \sim Q}[k(x, y)].
$$

<p align="right">(37.4.3)</p>

<a id="eq_mdl-mmd2" name="eq_mdl-mmd2"></a>

This expression has an immediate geometric reading: the first two terms
measure average similarity *within* $P$ and *within* $Q$, while the third
measures similarity *across* them. When draws from $P$ and $Q$ intermingle,
within-sample and cross-sample similarities match and the three terms cancel;
when they separate into distinct clusters, the within terms dominate. Our
first step corresponds to the *linear kernel* $k(x, x') = x x'$, and our
second to the *quadratic kernel* $k(x, x') = x x' + x^2 x'^2$.

Even the quadratic kernel still has a blind spot: any two distributions with
the same mean and variance have distance zero. Adding $x^3$, then $x^4$, and
so on would never end. The decisive step is therefore to choose the kernel
directly as a similarity measure, without ever writing down a finite list of
features. The *RBF kernel* $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ treats two
points as similar when they lie within roughly a *length scale* $\ell$ of each
other. Although we chose it directly, it is still an inner product of
features: factoring it as
$e^{-x^2/(2\ell^2)}\\, e^{-x'^2/(2\ell^2)}\\, e^{x x'/\ell^2}$ and expanding the
last factor as a power series reveals an inner product over infinitely many
features $\varphi\_j(x) = x^j e^{-x^2/(2\ell^2)} / (\ell^j \sqrt{j!})$ for
$j = 0, 1, 2, \ldots$, which are damped monomials of every order with rapidly
decaying weights. Our panel now contains infinitely many auditors, yet
evaluating its verdict still requires only the three averages in
[Eq. 37.4.3](#eq_mdl-mmd2). In $\mathbb{R}^n$, we simply replace $(x - x')^2$ with
$\\|x - x'\\|^2$ and nothing else changes.

With this kernel, no blind spot remains: $\textrm{MMD}(P, Q) = 0$ if and only
if $P = Q$ (Gretton et al., 2012), making RBF-MMD a true
metric. Kernels with this property are called *characteristic*; the linear and
quadratic kernels are not.

For Gaussians, we can evaluate the RBF expectations in closed form. If
$Z \sim \mathcal{N}(\mu, s^2)$, a standard Gaussian integral gives

$$
\mathbb{E}\big[e^{-Z^2/(2\ell^2)}\big]
= \Big(1 + \frac{s^2}{\ell^2}\Big)^{-1/2} \exp\\!\Big(-\frac{\mu^2}{2(\ell^2 + s^2)}\Big).
$$

<p align="right">(37.4.4)</p>

<a id="eq_mdl-rbf-gaussian-integral" name="eq_mdl-rbf-gaussian-integral"></a>

Because the difference of two independent Gaussians is again Gaussian with the
sum of their variances, we can read off all three terms of [Eq. 37.4.3](#eq_mdl-mmd2)
immediately. On our test pair $\mathcal{N}(0, 1)$ versus $\mathcal{N}(0, 4)$
at $\ell = 1$, the differences $x - x'$, $y - y'$, and $x - y$ all have mean
zero and variances $2$, $8$, and $5$, yielding
$\textrm{MMD}^2 = 3^{-1/2} + 9^{-1/2} - 2 \cdot 6^{-1/2} \approx 0.094$. For
the two shifted Gaussians of the opening table, the same integral gives
$\tfrac{2}{\sqrt{3}}\big(1 - e^{-d^2/6}\big)$ (Exercise
[MMD in closed form](#ex_mdl-divergences-distances-q-mathcaln-delta)a). For the point masses
of [Table: Five comparisons of the point masses $\delta\_0$ and $\delta\_d$](34_chapter_mdl-information-theory-03-f-divergences.md#tab_mdl-point-mass-table), there is no averaging to do at all, and
[Eq. 37.4.3](#eq_mdl-mmd2) immediately gives $1 + 1 - 2k(0, d) = 2 - 2e^{-d^2/2}$,
matching the fourth row of that table. In both cases, only the cross term
depends on $d$, and it decays rapidly once $d$ exceeds a few length scales.
The gap therefore flattens out, failing our second requirement: an RBF auditor
is smooth, but nearsighted.

#### Estimation from Samples <a id="estimation-from-samples" name="estimation-from-samples"></a>

Where a kernel shines is our first requirement: reliable estimation from
samples. Given finite samples from $P$ and $Q$, each expectation in
[Eq. 37.4.3](#eq_mdl-mmd2) becomes an average over pairs of points. To obtain an
unbiased estimator (Gretton et al., 2012), we omit the
diagonal terms pairing a point with itself, which would otherwise bias the
within-sample averages upward. Below, we evaluate this estimator on
$N = 1{,}000$ draws from $\mathcal{N}(0, 1)$ and $1{,}000$ draws from
$\mathcal{N}(0, 4)$ under the linear, quadratic, and RBF kernels, whose
population values we just computed as $0$, $9$, and $0.094$. For the RBF
kernel, we also test two additional pairs: a second independent sample from
$\mathcal{N}(0, 1)$ (population value $0$), and a shifted sample from
$\mathcal{N}(0.5, 1)$ (population value $0.047$ in the opening table). The
goal is to see how tightly the sample estimates track these population values.

<a id="divergences-distances-mmd" name="divergences-distances-mmd"></a>

```python
def mmd2_unbiased(x, y, k):
    """Unbiased MMD^2 between samples x and y for the kernel k(a, b)."""
    kxx = k(x[:, None], x[None, :])
    kyy = k(y[:, None], y[None, :])
    n, m = len(x), len(y)
    return ((kxx.sum() - np.trace(kxx)) / (n * (n - 1))
            + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
            - 2 * k(x[:, None], y[None, :]).mean())

linear = lambda a, b: a * b                         # features phi(x) = x
quadratic = lambda a, b: a * b + a ** 2 * b ** 2    # features (x, x^2)
rbf = lambda a, b: np.exp(-(a - b) ** 2 / 2)        # RBF kernel, ell = 1

rng = np.random.default_rng()
n = 1000
x_p = rng.standard_normal(n)                # P = N(0, 1)
y_var = 2 * rng.standard_normal(n)          # N(0, 4)
y_same = rng.standard_normal(n)             # N(0, 1) again
y_shift = rng.standard_normal(n) + 0.5      # N(0.5, 1)
for name, y, k, pop in [
        ('linear,    N(0,1) vs N(0,4)', y_var, linear, 0.0),
        ('quadratic, N(0,1) vs N(0,4)', y_var, quadratic, 9.0),
        ('RBF,       N(0,1) vs N(0,4)', y_var, rbf,
         3 ** -0.5 + 9 ** -0.5 - 2 * 6 ** -0.5),
        ('RBF,       N(0,1) vs N(0,1)', y_same, rbf, 0.0),
        ('RBF,       N(0,1) vs N(0.5,1)', y_shift, rbf,
         2 / np.sqrt(3) * (1 - np.exp(-1 / 24)))]:
    print(f'{name:30s} MMD^2 = {mmd2_unbiased(x_p, y, k):+.4f}  '
          f'(population {pop:.4f})')
```

The linear kernel returns a number close to zero because the two means match.
Specifically, its unbiased estimate equals the squared difference of the two
sample means minus an estimate of that difference's variance, roughly
$(1 + 4)/1{,}000 = 0.005$; as a result, it rarely dips much below $-0.005$,
while about one run in twenty exceeds $+0.015$. The quadratic kernel lands
near $9$, give or take $3$, because fourth powers amplify sampling noise.
Under the RBF kernel, the estimate is roughly $0.094 \pm 0.03$ for the
variance-shifted pair and $0.047 \pm 0.02$ for the mean-shifted pair, so the
sampling error can be a noticeable fraction of the signal. Between two
independent samples from the *same* $\mathcal{N}(0, 1)$ distribution, however,
the RBF estimate is remarkably tight, staying within a few thousandths of zero
(and occasionally dipping slightly below it) because the first-order sampling
errors in the three averages cancel out. Where total variation reported a spurious gap of
$1$ between two samples from the same distribution, the RBF kernel sees none.

In short, the RBF estimator has relatively large error when measuring a
non-zero gap, yet extraordinary precision when $P = Q$. That makes it a
powerful *two-sample test*: with $1{,}000$ points per sample, an RBF
$\textrm{MMD}^2$ of even a few hundredths is strong evidence that the two
distributions differ, obtained without training a critic or evaluating a
single density.

#### The Witness <a id="the-witness" name="the-witness"></a>

Because an IPM is defined as a supremum, it is natural to ask which test
function actually achieved the maximum gap. For MMD, the supremum in
[Eq. 37.4.2](#eq_mdl-mmd-features) is attained by
$\mathbf{w}^\star \propto \mathbf{m}\_P - \mathbf{m}\_Q$. The resulting test
function, known as the **witness**, is
$g^\star(x) \propto \langle \mathbf{m}\_P - \mathbf{m}\_Q, \boldsymbol{\varphi}(x)\rangle = \mathbb{E}\_P[k(x, X)] - \mathbb{E}\_Q[k(x, Y)]$,
which again requires only kernel evaluations. For our shifted Gaussians
$\mathcal{N}(0, 1)$ and $\mathcal{N}(0.5, 1)$, the two densities are mirror
images across $x = 0.25$, so the population witness changes sign right at
$0.25$. Below, we estimate the witness from our samples on a grid and plot it
alongside the two densities. We also print $\mathbb{E}\_P g - \mathbb{E}\_Q g$
for the unscaled witness
$g = \langle \mathbf{m}\_P - \mathbf{m}\_Q, \boldsymbol{\varphi}\rangle$, which
equals $\\|\mathbf{m}\_P - \mathbf{m}\_Q\\|^2 = \textrm{MMD}^2$, estimated here
with the self-pairs included.

<a id="mdl-divergences-distances-integral-probability-metrics-and-mmd-1" name="mdl-divergences-distances-integral-probability-metrics-and-mmd-1"></a>

```python
g = lambda s: (rbf(s[:, None], x_p[None, :]).mean(axis=1)    # the unscaled
               - rbf(s[:, None], y_shift[None, :]).mean(axis=1))  # witness
grid = np.linspace(-4.0, 4.5, 400)
witness = g(grid)
print(f'witness changes sign at x = {grid[np.argmax(witness < 0)]:.2f}')
print(f'E_P g - E_Q g = {g(x_p).mean() - g(y_shift).mean():.4f}')
d2l.plot(grid, [witness / np.abs(witness).max(), norm.pdf(grid),
                norm.pdf(grid, loc=0.5)], 'x', '',
         legend=['witness (scaled)', 'p = N(0, 1)', 'q = N(0.5, 1)'],
         figsize=(5, 3))
```

As expected, the witness is positive where $P$ has higher density and negative
where $Q$ has higher density, crossing zero near $x = 0.25$ (with $1{,}000$
points per sample, the crossing fluctuates by a tenth or two across runs). The
printed gap matches the unbiased estimate from the previous cell to within
about $0.001$, with the small discrepancy coming from the self-pairs.

The tails of the witness plot reveal something even more important than the
crossing. To shrink the gap $\mathbb{E}\_P[g] - \mathbb{E}\_Q[g]$, a generative
model must push each of its samples uphill along $g$, so the slope of the
witness at a model sample is the gradient signal that sample receives. Between
the two bell curves, the witness is steep and provides a strong pull toward
the data. A few length scales out in the tails, however, the witness flattens
to zero, leaving any distant model sample with almost no gradient. We are
seeing the $\textrm{MMD}^2$ column of the opening table from the vantage point
of a single sample.

Fixed-kernel MMD therefore plays two distinct roles in practice: as a
non-parametric two-sample test, and as a training objective for generative
models that avoids adversarial optimization (Li et al., 2015). For
instance, the kernel inception distance used to evaluate image generators
([Section 16.5](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_dcgan)) is simply the unbiased MMD estimator applied to deep
image features with a cubic kernel. Choosing the length scale $\ell$ carefully
is essential: at $\ell = 1$, the slope at $d = 8$ collapsed to
$7 \times 10^{-5}$ (Exercise
[MMD in closed form](#ex_mdl-divergences-distances-q-mathcaln-delta)b explores larger scales).
In practice, one often sets $\ell$ to the median pairwise distance between
samples or sums RBF kernels across multiple length scales, the strategy used
when training a GAN *generator* with MMD in [Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives).

### Optimal Transport and the Wasserstein Distance <a id="sec_mdl-optimal-transport" name="sec_mdl-optimal-transport"></a>

One column of the opening table never flattened out. $W\_1$ kept a constant
slope of $1$ because it incorporates the geometry of the underlying space,
which f-divergences ignore and a fixed kernel sees only locally. Under
$W\_1$, the point mass $\delta\_{0.01}$ is close to $\delta\_0$ simply because
its mass need only travel a distance of $0.01$. The idea goes back to 1781,
when Gaspard Monge asked how to move a pile of earth into a pit of equal
volume with the least total work. That minimum work is a natural measure of
how far apart two distributions are.

#### Transport Plans <a id="transport-plans" name="transport-plans"></a>

Consider two discrete distributions supported on the six points
$0, 1, \ldots, 5$ of the real line, with $P$ concentrated on the left and $Q$
on the right, as shown in the top left panel of
Figure: Transport on the line. To reshape $P$ into $Q$, we must specify
how much mass moves from each source $x$ to each destination $y$. Such a
*transport plan* is a joint distribution $\gamma$ over pairs $(x, y)$ whose
marginals are $P$ and $Q$: the total mass leaving each $x$ equals $P(x)$, and
the total mass arriving at each $y$ equals $Q(y)$. In probability theory, a
transport plan is also called a *coupling* of $P$ and $Q$. The
**Wasserstein-1 distance** (also known as the earth mover's distance) is the
minimum expected distance traveled over all valid plans. Writing $\Pi(P, Q)$
for the set of all couplings of $P$ and $Q$ on $\mathbb{R}^n$ with finite
first moments,

$$
W\_1(P, Q) = \inf\_{\gamma \in \Pi(P, Q)} \mathbb{E}\_{(x, y) \sim \gamma}\big[ \\|x - y\\| \big].
$$

<p align="right">(37.4.5)</p>

<a id="eq_mdl-w1-primal" name="eq_mdl-w1-primal"></a>

The subscript $1$ refers to the first power of the distance; we will meet the
squared-distance version $W\_2$ shortly. Between two point masses $\delta\_0$
and $\delta\_d$, there is only one possible plan, moving all mass from $0$ to
$d$, so $W\_1(\delta\_0, \delta\_d) = |d|$, with gradient $\pm 1$ for $d \neq 0$.
For the two shifted Gaussians of the opening table, translating every point by
$d$ is a valid plan of cost $d$, and no plan can do better because
$\mathbb{E}\_\gamma|x - y| \geq |\mathbb{E}\_\gamma[x - y]| = d$ for every
coupling $\gamma$. In both cases, $W\_1$ recovers the separation $d$ itself,
providing the clean gradient signal that f-divergences lack.

![Transport on the line. Top left: a transport plan between two distributions on six points; each ribbon carries mass from a point of $P$ (top) to a point of $Q$ (bottom), with width proportional to the mass moved. Bottom left: the CDFs of $P$ and $Q$; the shaded area between them is $1.7$. Right: for two point masses separated by $d$, the Jensen--Shannon divergence (in nats) stays flat at $\log 2$, whereas $W\_1$ (in units of $x$) grows linearly with $d$.](img/mdl-it-ot-transport-plan.svg)

<a id="fig_mdl-ot-transport-plan" name="fig_mdl-ot-transport-plan"></a>

#### Kantorovich--Rubinstein Duality <a id="kantorovich-rubinstein-duality" name="kantorovich-rubinstein-duality"></a>

As a computational recipe, [Eq. 37.4.5](#eq_mdl-w1-primal) looks intimidating: it
minimizes over joint distributions $\gamma$, which are awkward even to
parameterize from samples. On finite point sets, however, it is a familiar
optimization problem: a linear program. The unknowns are the entries of the
plan, and both the transport cost and the marginal constraints are linear in
those entries. Every linear program has a *dual* problem that maximizes over
multipliers for its constraints ([The Dual Problem](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-dual-problem)). For
optimal transport, the dual replaces the search over joint distributions with
a maximization over a single function, and that reformulation is what makes
$W\_1$ practical in deep learning.

**Proposition (Kantorovich--Rubinstein duality).** *For distributions $P$ and
$Q$ on $\mathbb{R}^n$ with finite first moments,*

$$
W\_1(P, Q) = \sup\_{\\|g\\|\_{\textrm{Lip}} \leq 1}
\big( \mathbb{E}\_{x \sim P}[g(x)] - \mathbb{E}\_{y \sim Q}[g(y)] \big),
$$

<p align="right">(37.4.6)</p>

<a id="eq_mdl-kr-dual" name="eq_mdl-kr-dual"></a>

*where the supremum runs over all 1-Lipschitz functions $g$, meaning
$|g(x) - g(y)| \leq \\|x - y\\|$ for all $x, y$.*

An infimum over couplings has turned into a supremum over a single test
function: $W\_1$ is precisely the IPM [Eq. 37.4.1](#eq_mdl-ipm-def) over functions
with slope at most $1$, the third class we promised earlier. A 1-Lipschitz
auditor cannot make sudden jumps, so it cannot memorize individual sample
points the way an indicator function does. Yet unlike bounded functions or RBF
kernels, it can grow without limit, satisfying our second requirement. On the
two shifted Gaussians of the opening table, for example, $g(x) = -x$ is
1-Lipschitz and has expectations $0$ under $P$ and $-d$ under $Q$, achieving a
gap of $d = W\_1(P, Q)$. Better still, its gradient points toward the data with
magnitude $1$ everywhere, no matter how far a model sample lies from the data.

Because a neural network can approximate such a test function, the **WGAN**
(Arjovsky et al., 2017) trains the dual objective
[Eq. 37.4.6](#eq_mdl-kr-dual) directly, using a neural critic constrained to be
approximately 1-Lipschitz in the role of $g$. [Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)
compares this objective with other adversarial losses and trains such a
critic, whose slope a gradient penalty pulls toward one.
[Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence) shows why later recipes center their penalties
at zero instead: a penalty that prefers unit slope keeps pushing a generator
that already matches the data, while one centered at zero only keeps the
critic's gradient small at the samples and enforces no Lipschitz constraint.
Keep in mind that when a critic is only
approximately Lipschitz and restricted to a neural architecture, the score it
reports is no longer exact $W\_1$.

#### Transport on the Line <a id="transport-on-the-line" name="transport-on-the-line"></a>

We prove Kantorovich--Rubinstein duality in one dimension, where the argument
also delivers a closed-form formula requiring no optimization at all;
Peyre & Cuturi (2019) give the proof in higher dimensions. The intuition
is simply to count how much mass crosses each point $t \in \mathbb{R}$. To the
left of $t$ (including $t$), $P$ holds mass $F\_P(t)$ and $Q$ holds mass
$F\_Q(t)$, so any valid transport plan must move at least $|F\_P(t) - F\_Q(t)|$
of mass across $t$. Moreover, a parcel moved from $x$ to $y$ crosses every $t$
between $x$ and $y$, so its distance $|x - y|$ equals the length of the
interval of points it crosses. Summing over all parcels, the total transport
cost is the integral over $t$ of the total mass crossing $t$.

**Proposition ($W\_1$ on the line).** *For distributions $P$ and $Q$ on
$\mathbb{R}$ with CDFs $F\_P$, $F\_Q$ and finite first moments,*

$$
W\_1(P, Q) = \int\_{-\infty}^{\infty} \lvert F\_P(t) - F\_Q(t) \rvert \\, dt
= \sup\_{\\|g\\|\_{\textrm{Lip}} \leq 1}
\big( \mathbb{E}\_P[g] - \mathbb{E}\_Q[g] \big),
$$

<p align="right">(37.4.7)</p>

<a id="eq_mdl-w1-cdf" name="eq_mdl-w1-cdf"></a>

*so Kantorovich--Rubinstein duality holds on the real line.*

**Proof.** *Step 1: Every plan costs at least the area between the CDFs.* For
$(X, Y) \sim \gamma$, write
$|X - Y| = \int \mathbf{1}(t \textrm{ lies between } X \textrm{ and } Y)\\, dt$.
Because the integrand is non-negative, we may exchange expectation and
integration:

$$
\begin{aligned}
\mathbb{E}\_\gamma|X - Y|
&= \int \Big( \gamma(X \leq t \lt  Y) + \gamma(Y \leq t \lt  X) \Big)\\, dt \\
&\geq \int \big| \gamma(X \leq t \lt  Y) - \gamma(Y \leq t \lt  X) \big|\\, dt.
\end{aligned}
$$

The key step is simplifying the difference inside the last integral. Adding
and subtracting $\gamma(X \leq t, Y \leq t)$ gives
$\gamma(X \leq t \lt  Y) - \gamma(Y \leq t \lt  X) = \gamma(X \leq t) - \gamma(Y \leq t) = F\_P(t) - F\_Q(t)$,
since $\gamma$ has marginals $P$ and $Q$. Thus every transport plan costs at
least $\int |F\_P - F\_Q|$.

*Step 2: One plan achieves this lower bound.* Match quantiles directly: send
the lowest tenth of $P$ to the lowest tenth of $Q$, and so on up the line.
Formally, let $U$ be uniform on $(0, 1)$ and set $X = F\_P^{-1}(U)$ and
$Y = F\_Q^{-1}(U)$, where the quantile function
$F^{-1}(\lambda) = \inf\\{x : F(x) \geq \lambda\\}$ for $\lambda \in (0, 1)$
satisfies $F^{-1}(\lambda) \leq t$ if and only if $\lambda \leq F(t)$. This
defines a valid coupling because $\Pr(X \leq t) = \Pr(U \leq F\_P(t)) = F\_P(t)$
and similarly for $Y$. We call it the *monotone plan*, since $X$ and $Y$
increase together. Under this coupling,
$\gamma(X \leq t \lt  Y) = \Pr\big(F\_Q(t) \lt  U \leq F\_P(t)\big)$ and
$\gamma(Y \leq t \lt  X) = \Pr\big(F\_P(t) \lt  U \leq F\_Q(t)\big)$. At every $t$, at
least one of these two probabilities is zero, meaning the monotone plan never
sends mass in both directions across the same point. The inequality in Step 1
therefore holds with equality, so the minimum transport cost equals the area
between the CDFs.

*Step 3: No 1-Lipschitz test function beats any plan.* This *weak duality*
argument holds in every dimension. For any 1-Lipschitz function $g$ and any
coupling $\gamma$, we have $g(x) - g(y) \leq \\|x - y\\|$ pointwise; taking the
expectation under $\gamma$ immediately gives
$\mathbb{E}\_P[g] - \mathbb{E}\_Q[g] \leq \mathbb{E}\_\gamma\\|x - y\\|$ (compare
the weak duality of [The Dual Problem](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-dual-problem)).

*Step 4: One 1-Lipschitz test function achieves the area.* It suffices to
consider functions of the form $g(x) = g(0) + \int\_0^x g'(t)\\, dt$ with
$|g'| \leq 1$: every such $g$ is 1-Lipschitz, and Step 3 already bounds all
others. The constant $g(0)$ cancels in $\mathbb{E}\_P[g] - \mathbb{E}\_Q[g]$.
Rewriting
$\int\_0^X g'(t)\\,dt = \int\_0^{\infty} g'(t)\\, \mathbf{1}(X \gt  t)\\, dt - \int\_{-\infty}^0 g'(t)\\, \mathbf{1}(X \leq t)\\, dt$
and exchanging expectation and integration (justified by Fubini's theorem from
[Section 34.6](31_chapter_mdl-calculus-04-integral-calculus.md#sec_mdl-integral_calculus), given the finite first moments) yields

$$
\mathbb{E}\_P[g] - \mathbb{E}\_Q[g] = \int\_{-\infty}^{\infty} g'(t)\\, \big( F\_Q(t) - F\_P(t) \big)\\, dt.
$$

Choosing $g'(t) = \textrm{sign}\big(F\_Q(t) - F\_P(t)\big)$ turns the right-hand
side into $\int |F\_P(t) - F\_Q(t)|\\, dt$. Combining all four steps, the
supremum over 1-Lipschitz functions is at least the area (Step 4) and at most
the minimum plan cost (Step 3), which equals the area (Steps 1 and 2).
$\blacksquare$

On the real line, then, $W\_1$ is simply the area between the two CDFs, and for
two equal-sized samples it reduces to the mean absolute difference of the
sorted values (Exercise
[One-dimensional transport](#ex_mdl-divergences-distances-eqref-eq-mdl-w1)a). It is remarkable that
a full linear program collapses so cleanly. Let us verify this collapse on the
six-point example from Figure: Transport on the line. Across the five
intervals between adjacent atoms, the CDF gaps are $0.25$, $0.35$, $0.5$,
$0.35$, and $0.25$, summing to $1.7$, the shaded area in the figure. The code
below computes $W\_1$ in three ways: by summing the five CDF gaps, by solving
the $36$-variable linear program over $6 \times 6$ transport matrices with row
sums $p$ and column sums $q$, and by constructing the monotone plan of Step 2
(where each route carries the overlap of the corresponding quantile intervals)
and evaluating its cost. Finally, it checks whether the linear program
returned the monotone plan.

<a id="divergences-distances-w1" name="divergences-distances-w1"></a>

```python
atoms = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
p_w = np.array([0.30, 0.20, 0.25, 0.10, 0.10, 0.05])
q_w = np.array([0.05, 0.10, 0.10, 0.25, 0.20, 0.30])

F_p, F_q = np.cumsum(p_w), np.cumsum(q_w)
w1_cdf = np.sum(np.abs(F_p - F_q)[:-1] * np.diff(atoms))

C = np.abs(atoms[:, None] - atoms[None, :])      # cost matrix |x_i - y_j|
n_atoms = len(atoms)
A_eq = np.zeros((2 * n_atoms, n_atoms * n_atoms))
for i in range(n_atoms):
    A_eq[i, i * n_atoms:(i + 1) * n_atoms] = 1   # row sums    = p
    A_eq[n_atoms + i, i::n_atoms] = 1            # column sums = q
res = optimize.linprog(C.ravel(), A_eq=A_eq,
                       b_eq=np.concatenate([p_w, q_w]), method='highs')
plan_lp = res.x.reshape(n_atoms, n_atoms)
# Monotone plan (Step 2): source i holds the quantiles (F_p[i-1], F_p[i]],
# destination j holds (F_q[j-1], F_q[j]]; route i -> j carries their overlap
lo_p, lo_q = F_p - p_w, F_q - q_w
mono = np.clip(np.minimum(F_p[:, None], F_q[None, :])
               - np.maximum(lo_p[:, None], lo_q[None, :]), 0, None)
print(f'W1 from the CDF gaps     : {w1_cdf:.4f}')
print(f'W1 from the LP           : {res.fun:.4f}')
print(f'cost of the monotone plan: {np.sum(mono * C):.4f}')
print(f'LP plan = monotone plan  : {np.allclose(plan_lp, mono)}, '
      f'mass the LP plan moves leftward: {np.tril(plan_lp, -1).sum():.2f}')
```

All three methods agree on $W\_1 = 1.7$: summing five CDF gaps gives the exact
same answer as solving a $36$-variable linear program. The last line, however,
holds a small surprise: the linear program did not return the monotone plan.
Instead, it found a different plan with the exact same cost, which likewise
moves zero mass to the left.

The optimal $W\_1$ plan is therefore not unique here, and the reason is easy to
spot. Because $F\_P \geq F\_Q$ everywhere, no mass ever needs to move leftward.
For *any* plan that moves mass strictly rightward ($y \geq x$), we have
$|x - y| = y - x$, so its total cost equals the difference of the two means,
$3.35 - 1.65 = 1.7$, regardless of how the routes cross. The monotone plan
drawn in the figure is simply one of many equally good plans.

Two tools that appear elsewhere in the book replace the absolute distance with
its square: the Fréchet inception distance for evaluating image generators
([Section 16.5](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_dcgan)), and minibatch optimal transport in flow matching, which
pairs noise with data by minimizing squared distance
([Section 38.7](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#sec_mdl-flow-matching-transport)). The **Wasserstein-2 distance**
averages the squared distance and takes the square root afterwards:
$W\_2(P, Q) = \big(\inf\_{\gamma} \mathbb{E}\_\gamma \\|x - y\\|^2\big)^{1/2}$.
Under a squared cost, crossing two transport ribbons always costs strictly
more than uncrossing them, so on the line the monotone plan becomes the
*unique* optimum (Exercise
[One-dimensional transport](#ex_mdl-divergences-distances-eqref-eq-mdl-w1)d). Between two
one-dimensional Gaussians with means $\mu\_1, \mu\_2$ and standard deviations
$\sigma\_1, \sigma\_2$, it evaluates cleanly to
$W\_2^2 = (\mu\_1 - \mu\_2)^2 + (\sigma\_1 - \sigma\_2)^2$ (Exercise
[$W\_2$ between Gaussians and the Fréchet distance](#ex_mdl-test-functions-transport-w2-gaussians)a). The Fréchet inception
distance is the multivariate counterpart of this formula applied to Gaussians
fitted to image features, with covariance matrices replacing the variances.

#### Entropic Regularization and Sinkhorn Iterations <a id="subsec_mdl-sinkhorn" name="subsec_mdl-sinkhorn"></a>

This subsection may be skipped on a first reading. Beyond one dimension, there
is in general no closed-form CDF formula, and the linear program over $N$
points on each side has $N^2$ variables. The standard way to make optimal
transport fast and differentiable is **entropic regularization**
(Cuturi, 2013): given a cost matrix $\mathbf{C}$ and a regularization
strength $\varepsilon \gt  0$, we add
$\varepsilon \sum\_{ij} \gamma\_{ij} (\log \gamma\_{ij} - 1)$ to the transport
cost $\sum\_{ij} \gamma\_{ij} C\_{ij}$. Because any valid plan satisfies
$\sum\_{ij}\gamma\_{ij} = 1$, this extra term equals $-\varepsilon$ times the
entropy of $\gamma$ plus a constant; it discourages plans that concentrate all
their mass on a few sharp routes. Entropic regularization is what turned
optimal transport into a practical loss function for deep learning, enabling
generative models to be trained directly on regularized transport costs
(Genevay et al., 2018).

Remarkably, the regularized problem solves almost in closed form. Forming the
Lagrangian ([The Dual Problem](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-dual-problem)) with a multiplier $\xi\_i$ for
each row-sum constraint $\sum\_j \gamma\_{ij} = p\_i$ and a multiplier $\zeta\_j$
for each column-sum constraint $\sum\_i \gamma\_{ij} = q\_j$, and setting the
derivative with respect to $\gamma\_{ij}$ to zero, we obtain
$C\_{ij} + \varepsilon \log \gamma\_{ij} - \xi\_i - \zeta\_j = 0$, or
$\gamma\_{ij} = e^{-(C\_{ij} - \xi\_i - \zeta\_j)/\varepsilon}$. Each route
carries mass decaying exponentially in how far its cost $C\_{ij}$ exceeds
$\xi\_i + \zeta\_j$, measured in units of $\varepsilon$. In matrix form,

$$
\boldsymbol{\gamma}\_\varepsilon = \textrm{diag}(\mathbf{a})\\, \mathbf{K}\\, \textrm{diag}(\mathbf{b}),
\qquad \mathbf{K} = e^{-\mathbf{C}/\varepsilon} \textrm{ (entrywise)},
$$

<p align="right">(37.4.8)</p>

<a id="eq_mdl-sinkhorn-form" name="eq_mdl-sinkhorn-form"></a>

where $\mathbf{a} = e^{\boldsymbol{\xi}/\varepsilon}$ and
$\mathbf{b} = e^{\boldsymbol{\zeta}/\varepsilon}$ are positive scaling
vectors. The regularized plan is simply the *Gibbs kernel* $\mathbf{K}$ (a
matrix of positive weights, unrelated to the kernels of MMD), rescaled row by
row and column by column. Only $\mathbf{a}$ and $\mathbf{b}$ remain to be
found, and each set of marginal constraints determines one of them: with
$\mathbf{b}$ fixed, setting $\mathbf{a} = \mathbf{p} / (\mathbf{K}\mathbf{b})$
(entrywise) enforces the row sums $\mathbf{p}$; with $\mathbf{a}$ fixed,
setting $\mathbf{b} = \mathbf{q} / (\mathbf{K}^\top \mathbf{a})$ enforces the
column sums $\mathbf{q}$.

The **Sinkhorn iterations** alternate these two updates, updating $\mathbf{b}$
and then $\mathbf{a}$ until both marginals match. After the $\mathbf{a}$
update the row sums are exact, so we stop once the column sums match
$\mathbf{q}$ within $10^{-9}$. Every step requires only two matrix-vector
products, making the algorithm fast on GPUs and trivial to differentiate
through. Below we report the *entropic cost*, meaning the transport cost
$\sum\_{ij} (\gamma\_\varepsilon)\_{ij} C\_{ij}$ of the regularized plan (without
the entropy penalty). As $\varepsilon \to 0$, this cost approaches the exact
unregularized optimum, but convergence slows dramatically
(Peyre & Cuturi, 2019) and the entries of $\mathbf{K}$ can underflow;
production implementations therefore work in log-space on $\log \mathbf{a}$
and $\log \mathbf{b}$ (Exercise
[Entropic transport and Sinkhorn divergences](#ex_mdl-divergences-distances-sinkhorn-divergences)b).

To see how small $\varepsilon$ must be, and how expensive a small
$\varepsilon$ becomes, we apply Sinkhorn to the six-point example with the
squared cost $C\_{ij} = (x\_i - x\_j)^2$, where the monotone plan of
Figure: Transport on the line is the unique optimum and its ten active
routes cost $W\_2^2 = 3.5$. The cell below verifies this optimum with a linear
program and runs Sinkhorn at three values of $\varepsilon$, reporting the
iteration count, entropic cost, and number of routes carrying mass above
$10^{-3}$.

<a id="divergences-distances-sinkhorn" name="divergences-distances-sinkhorn"></a>

```python
def sinkhorn(p, q, C, eps, tol=1e-9, max_iters=10 ** 6):
    """Entropic OT by Sinkhorn iterations, stopped once the column sums are
    within tol of q (L1); returns the plan, its cost and the iterations."""
    K = np.exp(-C / eps)                         # the Gibbs kernel
    a = np.ones_like(p)
    for it in range(1, max_iters + 1):
        b = q / (K.T @ a)                        # match the column sums
        a = p / (K @ b)                          # match the row sums ...
        if np.abs(b * (K.T @ a) - q).sum() < tol:  # ... columns still right?
            break
    plan = a[:, None] * K * b[None, :]
    return plan, np.sum(plan * C), it

C2 = (atoms[:, None] - atoms[None, :]) ** 2      # squared cost (x_i - y_j)^2
res2 = optimize.linprog(C2.ravel(), A_eq=A_eq,
                        b_eq=np.concatenate([p_w, q_w]), method='highs')
print(f'squared cost, LP optimum : {res2.fun:.5f}')
plans, eps_values = [], (2.0, 0.5, 0.1)
for eps in eps_values:
    plan, cost, iters = sinkhorn(p_w, q_w, C2, eps)
    plans.append(plan)
    print(f'epsilon = {eps}: {iters:6d} iterations, entropic cost = '
          f'{cost:.5f}, routes above 1e-3 = {(plan > 1e-3).sum()}')
d2l.show_heatmaps(d2l.tensor(np.stack(plans)[None]), 'destination j',
                  'source i', titles=[f'epsilon = {e}' for e in eps_values],
                  figsize=(9, 2.8), cmap='Blues')
```

The linear program confirms $W\_2^2 = 3.5$. At $\varepsilon = 2$, the
regularized plan smears each source's mass across many destinations ($25$ of
the $36$ routes carry more than $10^{-3}$), pushing the cost up to $4.06$. At
$\varepsilon = 0.5$, the plan tightens to $14$ active routes with cost $3.57$.
By $\varepsilon = 0.1$, only the ten routes of the monotone plan survive, and
the cost reaches $3.50002$, within $2 \times 10^{-5}$ of the exact optimum. In
the heatmaps, a blurry band sharpens into a clean staircase. The natural scale
for $\varepsilon$ is the cost gap between competing routes, which is of order
$1$ on this grid; setting $\varepsilon$ to a tenth of that scale recovers the
optimum accurately.

The iteration counts reveal the catch. Sinkhorn needed about $50$ iterations
at $\varepsilon = 2$ and about $190$ at $\varepsilon = 0.5$, but roughly
$150{,}000$ at $\varepsilon = 0.1$. Cutting $\varepsilon$ by a factor of five
increased the work by a factor of more than $800$. Sinkhorn iterations are fast
only when you can afford a blurred transport plan (Exercise
[Sinkhorn iterations at small $\varepsilon$](#ex_mdl-test-functions-transport-sinkhorn-iterations)b tracks this
growth quantitatively).

### Fixed Kernels and Trained Critics <a id="fixed-kernels-and-trained-critics" name="fixed-kernels-and-trained-critics"></a>

MMD and $W\_1$ split our two requirements right down the middle. A fixed kernel
defines a small, smooth function class: MMD reduces to three sample averages,
and its estimation error from $N$ points decays as $O(N^{-1/2})$ in *any*
dimension (Gretton et al., 2012). Kernels do not escape the
curse of dimension that way, unfortunately. The error rate is dimension-free,
but the size of the signal is not: with a fixed kernel, the population MMD
between two given distributions typically shrinks as the dimension grows
(Ramdas et al., 2015), which is why the kernel inception
distance and MMD losses are computed on learned features, not on raw pixels.
A fixed kernel also loses sight of the data beyond a few length scales. By
contrast, 1-Lipschitz functions provide a
steady gradient at every separation, which is exactly what a model far from
its data needs. However, even though they cannot jump like indicators, the
class of all 1-Lipschitz functions is still enormous in high dimensions: for
two samples in dimension $n \gt  2$, the empirical $W\_1$ error decays only as
$O(N^{-1/n})$ (Weed & Bach, 2019). In $100$ dimensions, halving that
estimation error would require $2^{100}$ times as much data. Nobody estimates
$W\_1$ directly from high-dimensional samples that way. Instead, a WGAN critic
searches over a much smaller class of neural networks, while Sinkhorn
iterations handle smaller discrete matching problems.

Both kernels and adversarial critics start by drawing samples from the model.
For some generative models, sampling itself is the bottleneck, and
[Section 37.5](#sec_mdl-scores) asks how we can compare two distributions without
drawing model samples at all.

### Summary <a id="summary-4" name="summary-4"></a>

Overlapping tails do not rescue f-divergences: when two unit Gaussians sit
eight standard deviations apart, both the Jensen--Shannon divergence and total
variation have slopes near $10^{-4}$. Integral probability metrics sidestep
density ratios by comparing how $P$ and $Q$ average a class of test functions,
and the choice of class determines both sample efficiency and how far the
metric can see. Test functions linear in fixed features yield MMD, the
distance between mean feature vectors: it evaluates in closed form as three
kernel averages with no critic to train, and estimates at rate $O(N^{-1/2})$
regardless of dimension, though the MMD itself tends to shrink as the
dimension grows and an RBF kernel goes blind beyond a few length scales. Functions of slope at most one yield $W\_1$, the minimum mass-times-distance
cost of transporting $P$ into $Q$, which maintains slope one at every
separation and underpins the Wasserstein GAN critic. In one dimension, $W\_1$
collapses to the area between the two CDFs; in higher dimensions, it requires
either a trained critic or, on small discrete problems, Sinkhorn iterations
with entropic regularization.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_mdl-divergences-distances-q-mathcaln-delta" name="ex_mdl-divergences-distances-q-mathcaln-delta"></a>[code] **MMD in closed form.** Use the Gaussian integral
   [Eq. 37.4.4](#eq_mdl-rbf-gaussian-integral) for the RBF kernel with length scale
   $\ell$, with $P = \mathcal{N}(0, 1)$ and $Q = \mathcal{N}(d, 1)$.
    1. Show that
       $\textrm{MMD}^2 = \frac{2\ell}{\sqrt{\ell^2 + 2}}
       \big(1 - e^{-d^2/(2(\ell^2 + 2))}\big)$, and check that $\ell = 1$
       gives the $\textrm{MMD}^2$ column of the opening table. Which length
       scale maximizes $\textrm{MMD}^2$ for small shifts $d$? What happens
       as $\ell \to 0$ and as $\ell \to \infty$?
    1. Evaluate the slope in $d$ at $d = 8$ for $\ell = 1$, $4$ and $16$.
       What do the three values say about the length scale for a model that
       starts far from its data?

1. <a id="ex_mdl-divergences-distances-eqref-eq-mdl-w1" name="ex_mdl-divergences-distances-eqref-eq-mdl-w1"></a>[code] **One-dimensional transport.** ● On the real line, $W\_1$ is the
   area between the CDFs [Eq. 37.4.7](#eq_mdl-w1-cdf).
    1. For two empirical distributions on samples $x\_1, \ldots, x\_N$ and
       $y\_1, \ldots, y\_N$ of equal size, use the monotone plan of the proof
       to show that $W\_1 = \tfrac{1}{N} \sum\_i |x\_{(i)} - y\_{(i)}|$, the mean
       absolute difference of the sorted values. Check this against the
       linear program of the six-point example on two random samples of
       size $7$.
    1. Compute the sorted-sample $W\_1$ between `x_p` and `y_shift` and
       between `x_p` and `y_same` of the MMD experiment. Then average it
       over $20$ pairs of independent samples of size $N$ from
       $\mathcal{N}(0, 1)$, for $N \in \\{10^2, 10^3, 10^4\\}$, and find the
       rate at which it decreases. The estimate is never negative. Why does
       this rule out unbiasedness when $P = Q$?
    1. Change `q_w` to $(0.40, 0.05, 0.05, 0.10, 0.10, 0.30)$, so that the
       two CDFs cross, and rerun the cell that computes $W\_1$. Build the test
       function $g$ with $g(0) = 0$ and slope
       $\textrm{sign}\big(F\_Q(t) - F\_P(t)\big)$ between neighboring atoms, as
       in Step 4 of the proof, and check that
       $\mathbb{E}\_P[g] - \mathbb{E}\_Q[g]$ equals the LP value. For every
       route $(i, j)$ that carries mass in the LP solution `plan_lp`, compare
       $g(x\_i) - g(x\_j)$ with $|x\_i - x\_j|$. Why must the two agree on every
       such route for any optimal plan and any optimal test function?
    1. *Uniqueness under the squared cost.* Suppose a plan moves mass from
       $x$ to $y'$ and from $x'$ to $y$, with $x \lt  x'$ and $y \lt  y'$, so that
       the two ribbons cross. Show that under the squared cost, sending the
       same mass from $x$ to $y$ and from $x'$ to $y'$ saves
       $2(x' - x)(y' - y)$ per unit of mass, and deduce that the monotone
       plan is the only optimal one. What does the same exchange save under
       the cost $|x - y|$ when all four moves go rightward? Find two ribbons
       that cross in `plan_lp`, the plan that the linear program returned for
       the six-point example, and check your answer on them.

1. <a id="ex_mdl-test-functions-transport-optimal-critics" name="ex_mdl-test-functions-transport-optimal-critics"></a>**Optimal critics on the line.** Step 4 of the proof of
   [Eq. 37.4.7](#eq_mdl-w1-cdf) shows that a test function with slope
   $g'(t) = \textrm{sign}\big(F\_Q(t) - F\_P(t)\big)$ attains $W\_1$.
    1. For $P = \mathcal{N}(0, 1)$ and $Q = \mathcal{N}(d, 1)$ with $d \gt  0$,
       show that $F\_P \gt  F\_Q$ everywhere, so that Step 4 returns
       $g(x) = -x$, the critic that the text found by inspection.
    1. For $P = \mathcal{N}(0, 1)$ and $Q = \mathcal{N}(0, 4)$, show that
       the two CDFs cross only at $0$, that $g(x) = -|x|$ is optimal, and
       that $W\_1 = \sqrt{2/\pi} \approx 0.80$. (For
       $X \sim \mathcal{N}(0, \sigma^2)$, $\mathbb{E}|X| = \sigma\sqrt{2/\pi}$.)
       The linear kernel reported $0$ on this pair. Which way does the
       critic move the samples of $Q$?
    1. Let $P = \tfrac12 \delta\_0 + \tfrac12 \delta\_3$ and
       $Q = \tfrac12 \delta\_1 + \tfrac12 \delta\_3$. Find $W\_1(P, Q)$ and
       describe every optimal critic of the form used in Step 4. Then show
       in general that such a critic is optimal if and only if
       $g'(t) = \textrm{sign}\big(F\_Q(t) - F\_P(t)\big)$ at almost every $t$
       with $F\_P(t) \neq F\_Q(t)$, the points that mass has to cross, while
       its slope elsewhere is free.
    1. A WGAN critic is often trained with a penalty on
       $(|g'(x)| - 1)^2$ at points $x$ between the data and the generated
       samples (Gulrajani et al., 2017). Explain this choice
       by (c). Which critics are optimal when $P = Q$, and which of them does
       the penalty prefer? [Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence) shows what follows
       for training.

1. <a id="ex_mdl-test-functions-transport-w2-gaussians" name="ex_mdl-test-functions-transport-w2-gaussians"></a>[code] **$W\_2$ between Gaussians and the Fréchet distance.** On the
   line the monotone plan $X = F\_P^{-1}(U)$, $Y = F\_Q^{-1}(U)$ is optimal
   for the squared cost.
    1. Show that for $P = \mathcal{N}(\mu\_1, \sigma\_1^2)$ and
       $Q = \mathcal{N}(\mu\_2, \sigma\_2^2)$ the monotone plan is
       $Y = \mu\_2 + (\sigma\_2/\sigma\_1)(X - \mu\_1)$, and deduce that
       $W\_2^2(P, Q) = (\mu\_1 - \mu\_2)^2 + (\sigma\_1 - \sigma\_2)^2$. With the
       same plan, recover $W\_1 = |\mu\_1 - \mu\_2|$ for equal variances, the
       $W\_1$ column of the opening table.
    1. Let both standard deviations be $\sigma$ and the means $d$ apart. Then
       $W\_2^2 = d^2$ for every $\sigma$, while the KL divergence between the
       two Gaussians is $d^2/(2\sigma^2)$. What do the two report as
       $\sigma \to 0$, when the Gaussians become the point masses of
       [Table: Five comparisons of the point masses $\delta\_0$ and $\delta\_d$](34_chapter_mdl-information-theory-03-f-divergences.md#tab_mdl-point-mass-table)?
    1. In $\mathbb{R}^n$ the squared $W\_2$ between
       $\mathcal{N}(\boldsymbol{\mu}\_1, \boldsymbol{\Sigma}\_1)$ and
       $\mathcal{N}(\boldsymbol{\mu}\_2, \boldsymbol{\Sigma}\_2)$ is the
       squared *Fréchet distance*
       $\\|\boldsymbol{\mu}\_1 - \boldsymbol{\mu}\_2\\|^2 + \textrm{tr}\big(\boldsymbol{\Sigma}\_1 + \boldsymbol{\Sigma}\_2 - 2\\,(\boldsymbol{\Sigma}\_1^{1/2} \boldsymbol{\Sigma}\_2 \boldsymbol{\Sigma}\_1^{1/2})^{1/2}\big)$
       (Dowson & Landau, 1982). Check that it reduces to (a) for $n = 1$
       and, for diagonal covariance matrices, to the sum of (a) over the
       coordinates. Prove the diagonal case directly: the squared cost is a
       sum over coordinates, so no plan costs less than the sum of the
       coordinatewise optima, and the monotone plans of the coordinates
       together attain it.
    1. The Fréchet inception distance fits a Gaussian to each of two feature
       distributions and reports the squared Fréchet distance between the
       fits. Let $P$ be the mixture
       $0.7\\,\mathcal{N}(-2, 0.6^2) + 0.3\\,\mathcal{N}(2, 0.6^2)$ and
       $Q = \mathcal{N}(-0.8, 3.72)$, which has the same mean and variance.
       What is the Fréchet distance between the two fits? Estimate
       $W\_2^2(P, Q)$ from $10^5$ sorted draws of each (you should find about
       $0.63$). What does a Fréchet distance of zero certify, and what does
       it not?

1. <a id="ex_mdl-divergences-distances-sinkhorn-divergences" name="ex_mdl-divergences-distances-sinkhorn-divergences"></a>[code] **Entropic transport and Sinkhorn divergences.** ●● Regularize the
   transport LP of the six-point example by the divergence from the
   independent plan,

   $$
   \textrm{OT}\_\varepsilon(P, Q) = \min\_{\gamma}\\, \sum\_{i, j} \gamma\_{ij} C\_{ij}
   + \varepsilon\\, D\_{\textrm{KL}}\big(\gamma \\,\\|\\, p\\, q^\top\big),
   $$

   where $\gamma$ ranges over the plans with row sums $p$ and column sums
   $q$.
    1. Show that
       $D\_{\textrm{KL}}(\gamma \\,\\|\\, p\\, q^\top) = -H(\gamma) + H(P) + H(Q)$
       for every such plan, where $H$ denotes the entropy, so that `sinkhorn`
       returns the minimizer. Show that
       $\textrm{OT}\_\varepsilon(P, Q) \to \sum\_{i, j} p\_i q\_j C\_{ij}$
       as $\varepsilon \to \infty$, and that
       $\textrm{OT}\_\varepsilon(P, P) \gt  0$ for every $\varepsilon \gt  0$
       unless $P$ is a point mass. With $C\_{ij} = |x\_i - x\_j|$, show that
       the distributions $P$ on the atoms that minimize the limit
       $\sum\_{i, j} p\_i q\_j C\_{ij}$ put all their mass on medians of $Q$,
       for `q_w` the atoms $3$ and $4$. What would a model trained on
       $\textrm{OT}\_\varepsilon$ with a large $\varepsilon$ learn?
    1. The Sinkhorn divergence
       $S\_\varepsilon(P, Q) = \textrm{OT}\_\varepsilon(P, Q)
       - \tfrac{1}{2} \textrm{OT}\_\varepsilon(P, P)
       - \tfrac{1}{2} \textrm{OT}\_\varepsilon(Q, Q)$ removes this bias
       (Genevay et al., 2018; Feydy et al., 2019).
       Compute $S\_\varepsilon(P, Q)$ for `p_w` and `q_w` with the absolute
       cost `C` at $\varepsilon \in \\{10^{-3}, 10^{-2}, \ldots, 10^3\\}$. At
       $\varepsilon = 10^{-3}$ the entries of $\mathbf{K}$ underflow, so
       carry out the Sinkhorn updates on $\log \mathbf{a}$ and
       $\log \mathbf{b}$ there, with `scipy.special.logsumexp`. Check that
       $S\_\varepsilon$ approaches $W\_1$ as $\varepsilon \to 0$ and
       $\tfrac{1}{2} \mathcal{E}(P, Q)$ as $\varepsilon \to \infty$, where
       $\mathcal{E}(P, Q) = 2\mathbb{E}|X - Y| - \mathbb{E}|X - X'| - \mathbb{E}|Y - Y'|$
       is the energy distance (Szekely & Rizzo, 2013), the expression
       [Eq. 37.4.3](#eq_mdl-mmd2) with $-|x - y|$ in place of the kernel. Derive
       the second limit from (a).

1. <a id="ex_mdl-test-functions-transport-sinkhorn-iterations" name="ex_mdl-test-functions-transport-sinkhorn-iterations"></a>[code] **Sinkhorn iterations at small $\varepsilon$.** ● Use `sinkhorn`,
   `p_w` and `q_w` of the six-point example.
    1. *Stopping early.* Call `sinkhorn` with the squared cost `C2` at
       $\varepsilon = 0.1$ and `max_iters=5000`, so that the loop ends before
       the column sums have settled. The cost that it returns is below the
       optimum $3.5$. Print the column sums of the returned matrix minus
       `q_w`. Which destinations receive too little, and why does that lower
       the cost? Why can no matrix with row sums `p_w` and column sums `q_w`
       cost less than $3.5$?
    1. *The number of iterations.* Count the iterations that `sinkhorn`
       needs with `C2` at
       $\varepsilon \in \\{2, 1, 0.5, 0.3, 0.2, 0.15, 0.1\\}$, and plot the
       logarithm of the count against $1/\varepsilon$. What kind of growth do
       the points at small $\varepsilon$ show, and what count does it predict
       for $\varepsilon = 0.05$?
    1. *Ties.* Under the absolute cost `C` every plan that moves mass only
       rightward is optimal for `p_w` and `q_w`. Run `sinkhorn` with `C` at
       $\varepsilon = 0.1$ and $0.02$. How many routes carry mass? Show that
       the limit plan has the form $\gamma\_{ij} = a\_i b\_j$ for $j \geq i$
       and $0$ otherwise. On plans the regularizer is $-\varepsilon$ times
       the entropy plus a constant. Use this to explain why the limit is the
       plan of largest entropy among the optimal plans.

[Discussions](https://d2l.discourse.group/t/36895)

## Score-Based Comparisons <a id="sec_mdl-scores" name="sec_mdl-scores"></a>

A softmax layer turns ten logits into probabilities by exponentiating them and
dividing by their sum, and nobody gives that sum a second thought. Now imagine
letting a neural network assign a score not to ten classes, but to every
possible input. By convention the sign is reversed: the network outputs an
energy $E(\mathbf{x})$ that is low for plausible inputs (where a logit would be
high) and high for implausible ones, defining a density proportional to
$\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$. The sum over ten classes becomes
an integral over all possible inputs,
$Z = \int \tilde{q}(\mathbf{x})\\, d\mathbf{x}$, which in high dimensions is
completely intractable. Such an *energy-based model* can tell us how plausible
an input is relative to another, but not its actual probability.

None of the distribution comparisons we have developed so far can handle this
situation. Maximum likelihood requires the normalized density
$q = \tilde{q}/Z$. Sample-based methods, whether built from a critic
([The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual)), a kernel, or a transport plan
([Section 37.4](#sec_mdl-test-functions-transport)), avoid $Z$, but they require
drawing samples from the model, and an energy function does not hand out
samples. Each sample must be generated by a long random walk taking many small
noisy steps toward lower energy, with every step requiring a gradient through
the network ([Sampling with a Score](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-langevin-sampling)).

Computing a single gradient, however, is cheap: it costs just one backward
pass, and it turns out to be all we need. The gradient of $\log \tilde{q}$ with
respect to the input $\mathbf{x}$, which measures the slope of the log-density,
eliminates $Z$ completely because a constant has zero slope. This gradient is
called the *score*, and in this section we compare distributions using scores
alone. The mean squared difference between two scores gives the objective of
score matching, which underlies diffusion models ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)).
Yet comparing slopes comes with an important blind spot that anyone training a
score-based model should understand: because a slope is purely local, it cannot
tell how probability mass is divided between modes that lie far apart. We will
measure just how blind it is.

As in the previous sections, $P$ denotes the data distribution, which we observe
only through samples, and $Q$ denotes the model, which we now know only through
its score $s\_Q$. We ask two central questions: what does a difference of slopes
tell us about two distributions (and what does it miss), and how can we compare
slopes at all when the data, a finite set of points, have no slope?
[Learning the Score](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-matching) builds directly on these two answers. We also
explore a third question, how to test whether a sample came from a model we
cannot sample from, which can be skipped on a first reading. Finally, we pull
all the comparisons from this chapter together into a table of training
objectives and practical guidance on choosing among them.

<a id="mdl-scores-score-based-comparisons-1" name="mdl-scores-score-based-comparisons-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-scores-score-based-comparisons-2" name="mdl-scores-score-based-comparisons-2"></a>

```python
from scipy import integrate
```

Our running examples are one-dimensional Gaussians and mixtures of two
Gaussians. We start with three small helpers: `log_components` and `log_mix`
evaluate the log-density of a Gaussian mixture stably by factoring out the
largest term so the tails do not underflow
([Stable Softmax and Cross-Entropy](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#subsec_mdl-stable-softmax)), and `kl` computes the KL divergence
between two densities on a grid in nats.

<a id="mdl-scores-score-based-comparisons-3" name="mdl-scores-score-based-comparisons-3"></a>

```python
def log_components(x, w, mus, sigmas):
    """log(w_k N(x; mu_k, sigma_k^2)) for every component k; shape (k, len(x))."""
    return (np.log(w)[:, None] - 0.5 * np.log(2 * np.pi * sigmas[:, None] ** 2)
            - (x - mus[:, None]) ** 2 / (2 * sigmas[:, None] ** 2))

def log_mix(x, w, mus, sigmas):
    """Log-density of the mixture sum_k w_k N(mu_k, sigma_k^2), computed stably."""
    c = log_components(x, w, mus, sigmas)
    c_max = c.max(axis=0)
    return c_max + np.log(np.exp(c - c_max).sum(axis=0))

def kl(log_a, log_b, x):
    """D_KL(A||B) by quadrature on the grid x; in nats."""
    return integrate.trapezoid(np.exp(log_a) * (log_a - log_b), x)
```

### The Score and the Fisher Divergence <a id="sec_mdl-fisher-divergence" name="sec_mdl-fisher-divergence"></a>

#### The Score <a id="the-score" name="the-score"></a>

At every point in space, the score answers a simple geometric question: in
which direction does the density rise, and how steeply? Formally, for a
distribution $P$ with a differentiable density $p$, the **score** is the
gradient of the log-density *with respect to the data point*:

$$
s\_P(\mathbf{x}) = \nabla\_{\mathbf{x}} \log p(\mathbf{x}).
$$

<p align="right">(37.5.1)</p>

<a id="eq_mdl-score-def" name="eq_mdl-score-def"></a>

Be careful not to confuse this with classical statistics, where "score" refers
to the gradient of the log-likelihood with respect to the *parameters*
([Section 36.6](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-maximum_likelihood)); here, we differentiate with respect to
$\mathbf{x}$. For a one-dimensional Gaussian $\mathcal{N}(\mu, \sigma^2)$, the
score is simply

$$
s(x) = -\frac{x - \mu}{\sigma^2},
$$

which acts like a spring pulling $x$ back toward the mean $\mu$ with stiffness
$1/\sigma^2$. For a mixture $p = \sum\_k w\_k\\, p\_k$, applying the chain rule
gives $s(x) = \sum\_k r\_k(x)\\, s\_k(x)$, where $r\_k(x) = w\_k p\_k(x) / p(x)$ is
the posterior probability, or *responsibility*, that $x$ came from component $k$.
Each point therefore feels a weighted combination of the component springs.
Near any mode, that mode's responsibility is close to $1$, so the point feels
that mode's spring alone; along the valley between modes, the responsibilities
smoothly hand control from one attractor to the next, as illustrated in
Figure: The score field of a two-component Gaussian mixture. We implement this formula directly below,
computing the responsibilities in log space for numerical stability.

![The score field of a two-component Gaussian mixture. Arrows show the gradient of the log-density: near each mode the field acts as a spring pulling toward that mode's mean, and along the valley between modes the responsibilities hand points off from one attractor to the other. Density contours are underlaid for reference.](img/mdl-it-score-field.svg)

<a id="fig_mdl-score-field" name="fig_mdl-score-field"></a>

<a id="divergences-distances-score" name="divergences-distances-score"></a>

```python
def mix_score(x, w, mus, sigmas):
    """Score of a Gaussian mixture: responsibility-weighted component scores."""
    r = np.exp(log_components(x, w, mus, sigmas) - log_mix(x, w, mus, sigmas))
    return np.sum(r * -(x - mus[:, None]) / sigmas[:, None] ** 2, axis=0)
```

What makes the score so useful for energy-based models is that it ignores any
normalizing constant. If $q(\mathbf{x}) = \tilde{q}(\mathbf{x}) / Z$, then

$$
\nabla\_{\mathbf{x}} \log q(\mathbf{x})
= \nabla\_{\mathbf{x}} \log \tilde{q}(\mathbf{x})
- \nabla\_{\mathbf{x}} \log Z
= \nabla\_{\mathbf{x}} \log \tilde{q}(\mathbf{x}),
$$

because $Z$ does not depend on $\mathbf{x}$. For example, the unnormalized
quartic density $\tilde{q}(x) = e^{-x^4/4}$ has the score $-x^3$, and we can
evaluate it everywhere without ever learning that $Z \approx 2.56$.

#### The Fisher Divergence <a id="the-fisher-divergence" name="the-fisher-divergence"></a>

Because scores drop $Z$, any comparison built from scores applies directly to
unnormalized models. The most natural choice is the mean squared difference
between the two score fields averaged under the data, known as the **Fisher
divergence**:

$$
D\_{\textrm{F}}(P\\|Q) = \frac{1}{2}\\, \mathbb{E}\_{\mathbf{x} \sim P}\\!\left[
\big\\| s\_P(\mathbf{x}) - s\_Q(\mathbf{x}) \big\\|^2 \right].
$$

<p align="right">(37.5.2)</p>

<a id="eq_mdl-fisher-div-def" name="eq_mdl-fisher-div-def"></a>

Clearly $D\_{\textrm{F}}(P\\|Q) \geq 0$, and it is a genuine divergence, zero if
and only if $P = Q$ ([Divergences and Metrics](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-what-is-a-divergence)), provided both
densities are strictly positive on the same connected region. On a connected
region, matching scores force $\log p - \log q$ to be constant, and because
both densities must integrate to $1$, that constant must be zero.

Comparing two Gaussians reveals an important difference between the Fisher
divergence and the KL divergence. When both distributions have variance
$\sigma^2$ and their means are a distance $\Delta$ apart, their scores differ
by the constant $\Delta/\sigma^2$ at every $x$, so

$$
D\_{\textrm{F}} = \frac{\Delta^2}{2\sigma^4}
\qquad \textrm{whereas} \qquad
D\_{\textrm{KL}} = \frac{\Delta^2}{2\sigma^2},
$$

using the Gaussian KL formula from [Section 37.1](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#sec_mdl-information_theory). When
$\sigma = 1$, the two values match. Now rescale the coordinate $x$ by a factor
of $2$, doubling both $\Delta$ and $\sigma$: the KL divergence stays unchanged,
whereas the Fisher divergence drops to a quarter of its previous value. Unlike
KL divergence, which is dimensionless (measured in nats), the Fisher divergence
carries units of $1/x^2$, as a squared slope must. Its numerical value therefore
depends on how the data are scaled, so a score-matching loss on one dataset
cannot be compared directly with the loss on another, nor interpreted as a
coding budget in nats. Exercise
[Fisher divergence and Stein moments](#ex_mdl-divergences-distances-fisher-stein)a works out the case of unequal
variances.

#### Mixing Weights of Distant Modes <a id="mixing-weights-of-distant-modes" name="mixing-weights-of-distant-modes"></a>

The expectation in [Eq. 37.5.2](#eq_mdl-fisher-div-def) averages a difference of
slopes over the data distribution $P$. When the data have multiple
well-separated modes, these two ingredients combine badly. Consider two
mixtures built from the exact same Gaussian components, but with swapped
mixing weights:

$$
P\_w = w\\,\mathcal{N}(-m, 1) + (1 - w)\\,\mathcal{N}(m, 1),
\qquad w = 0.7 \textrm{ against } w = 0.3.
$$

As distributions, these two mixtures are far apart. Once the modes are well
separated, their KL divergence approaches that of the discrete weight vectors
$(0.7, 0.3)$ and $(0.3, 0.7)$, which is
$0.7 \log\tfrac{7}{3} + 0.3 \log\tfrac{3}{7} = 0.339$ nats regardless of how
large $m$ becomes.

Their scores, however, barely differ at all. Near either mode, that mode's
responsibility is close to $1$ in *both* mixtures, so both score fields reduce
to that mode's spring. Explicitly (as derived in Exercise
[Score blindness to mixing weights](#ex_mdl-divergences-distances-score-blindness)b), the score of $P\_w$ is

$$
s\_w(x) = -x + m \tanh(m x - c\_w), \qquad c\_w = \tfrac{1}{2} \log\frac{w}{1 - w}.
$$

This expression behaves like the spring $-(x + m)$ far to the left, the spring
$-(x - m)$ far to the right, and transitions between them near $x = c\_w/m$.
Notice that the mixing weight $w$ enters *only* through the location of that
transition. At $m = 5$, the transition sits at $x = 0.085$ for $w = 0.7$ and at
$x = -0.085$ for $w = 0.3$, right in the middle of the empty valley between the
two modes, where the density is $e^{-m^2/2}/\sqrt{2\pi} \approx 1.5 \times 10^{-6}$.
The data almost never visit the one place where the two scores disagree. Let us
compute both divergences by quadrature as $m$ increases; we expect the KL
divergence to stay near $0.339$ nats while the Fisher divergence collapses
roughly like $e^{-m^2/2}$.

<a id="mdl-divergences-distances-the-score-and-the-fisher-divergence-1" name="mdl-divergences-distances-the-score-and-the-fisher-divergence-1"></a>

```python
xs = np.linspace(-14.0, 14.0, 14001)
w_a, w_b, unit = np.array([0.7, 0.3]), np.array([0.3, 0.7]), np.ones(2)
for m in (1.0, 3.0, 5.0):
    mus_m = np.array([-m, m])
    log_a, log_b = log_mix(xs, w_a, mus_m, unit), log_mix(xs, w_b, mus_m, unit)
    score_gap = mix_score(xs, w_a, mus_m, unit) - mix_score(xs, w_b, mus_m, unit)
    fisher = 0.5 * integrate.trapezoid(np.exp(log_a) * score_gap ** 2, xs)
    print(f'm = {m:.0f}: KL = {kl(log_a, log_b, xs):.3f} nats, '
          f'Fisher = {fisher:.1e}')
```

As expected, the KL divergence settles at $0.339$ nats while the Fisher
divergence plunges by more than four orders of magnitude, from about $0.1$ down
to roughly $4 \times 10^{-6}$. At $m = 5$ it is on the order of
$e^{-m^2/2} = e^{-12.5} \approx 4 \times 10^{-6}$, just as the nearly empty
valley predicted. A loss built purely from scores cannot see how probability
mass is divided between distant modes. That is why we insisted on a *connected*
region earlier: on two disconnected regions, identical scores allow
$\log p - \log q$ to take a different constant on each region. Consequently, a
model trained by minimizing the Fisher divergence can get the location and
shape of every mode right and still place $30\\%$ of its mass where the data
place $70\\%$ (Wenliang & Kanagawa, 2020).

Fortunately, adding noise fills the valley. If we add independent Gaussian
noise of standard deviation $2$ to both mixtures, each component's variance
grows from $1$ to $5$. Modes that were ten standard deviations apart are now
only $4.5$ standard deviations apart, raising the density in the valley from
$1.5 \times 10^{-6}$ to roughly $0.015$. Now the data actually visit the region
where the two scores disagree (Exercise
[Score blindness to mixing weights](#ex_mdl-divergences-distances-score-blindness)c quantifies the gain).
This is a major reason why diffusion models perturb data with noise across many
scales before matching scores; [Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising) measures this
exact blind spot on trained neural networks.

### Stein's Identity <a id="sec_mdl-stein-discrepancy" name="sec_mdl-stein-discrepancy"></a>

The Fisher divergence suffers from a second, even more immediate obstacle: it
depends on $s\_P$, the score of the data distribution, yet we only observe data
as samples. A finite set of points has no slope. To see where $s\_P$ enters, let
us expand the square in one dimension:

$$
D\_{\textrm{F}}(P\\|Q) = \tfrac{1}{2}\\, \mathbb{E}\_P\big[s\_P^2\big]
- \mathbb{E}\_P\big[s\_P\\, s\_Q\big] + \tfrac{1}{2}\\, \mathbb{E}\_P\big[s\_Q^2\big].
$$

<p align="right">(37.5.3)</p>

<a id="eq_mdl-fisher-expanded" name="eq_mdl-fisher-expanded"></a>

The third term is an expectation over the data of a function supplied by the
model, so we can estimate it directly from samples. The first term does not
depend on $Q$ at all, so it is an irrelevant constant when fitting or ranking
models. All the trouble sits in the middle cross term, where the unknown data
score multiplies the model score. Remarkably, a single identity satisfied by
every smooth density eliminates that cross term completely. We state and prove
it for a one-dimensional density, and then put it to work twice: first on the
data distribution to remove the cross term, and second on the model
distribution to test whether a sample came from $Q$.

**Proposition (Stein's identity).** *Let $p \gt  0$ be a differentiable density
on $\mathbb{R}$ with score $s = (\log p)'$, and let $g$ be differentiable with
$g(x)\\, p(x) \to 0$ as $x \to \pm\infty$, $\mathbb{E}\_p|g'| \lt  \infty$, and
$\mathbb{E}\_p|g\\, s| \lt  \infty$. Then*

$$
\mathbb{E}\_{x \sim p}\big[ g'(x) + g(x)\\, s(x) \big] = 0.
$$

<p align="right">(37.5.4)</p>

<a id="eq_mdl-stein-identity" name="eq_mdl-stein-identity"></a>

**Proof.** By definition $s = p'/p$, so $p' = s\\, p$. Integrating by parts
([Integration by Parts](31_chapter_mdl-calculus-04-integral-calculus.md#subsec_mdl-integration-by-parts)) gives

$$
\int g'\\, p\\, dx = \big[ g\\, p \big]\_{-\infty}^{\infty} - \int g\\, p'\\, dx
= -\int g\\, s\\, p\\, dx,
$$

where the boundary term vanishes and both integrals converge by the assumptions
on $g$. $\blacksquare$

For the standard normal distribution, $s(x) = -x$, and Stein's identity reads
$\mathbb{E}[g'(X)] = \mathbb{E}[X g(X)]$. Setting $g(x) = x$, for instance,
immediately yields $\mathbb{E}[X^2] = 1$. This Gaussian case is Stein's lemma
(Stein, 1981), and the general form is due to (Stein, 1986). What
makes the identity so powerful is that it converts knowledge of a slope into an
equation about expectations, and expectations are what samples can
estimate.

#### Score Matching <a id="score-matching" name="score-matching"></a>

Suppose the data distribution $P$ has a smooth density, even though we only see
samples from it. Applying Stein's identity to $P$ (with $s = s\_P$) and choosing
the model's score as the test function ($g = s\_Q$) gives
$\mathbb{E}\_P[s\_Q' + s\_Q\\, s\_P] = 0$. The cross term in
[Eq. 37.5.3](#eq_mdl-fisher-expanded) therefore becomes $-\mathbb{E}\_P[s\_Q']$,
eliminating $s\_P$ entirely:

$$
D\_{\textrm{F}}(P\\|Q) = \mathbb{E}\_{x \sim P}\Big[ \tfrac{1}{2}\\, s\_Q(x)^2 + s\_Q'(x) \Big]
+ \tfrac{1}{2}\\, \mathbb{E}\_P\big[s\_P^2\big].
$$

<p align="right">(37.5.5)</p>

<a id="eq_mdl-score-matching-line" name="eq_mdl-score-matching-line"></a>

Integration by parts has shifted the derivative off the data, which have none,
and onto the model. Since the trailing term $\tfrac{1}{2}\mathbb{E}\_P[s\_P^2]$
is the same for every model, minimizing the Fisher divergence is equivalent to
minimizing the first expectation: an average over data points of quantities the
model itself supplies, requiring neither $Z$ nor $s\_P$. This procedure is
called *score matching*; Hyvarinen (2005) introduced it specifically to
fit unnormalized models, demonstrating it on natural image patches.

Our unnormalized quartic from [The Score and the Fisher Divergence](#sec_mdl-fisher-divergence) shows how
cleanly this works in practice. Introduce a scale parameter $\theta \gt  0$ via
$\tilde{q}\_\theta(x) = e^{-\theta x^4/4}$, which gives $s\_Q(x) = -\theta x^3$
and $s\_Q'(x) = -3\theta x^2$. Writing a bar for the sample average over the
data, the model-dependent part of [Eq. 37.5.5](#eq_mdl-score-matching-line) is
estimated by a simple quadratic in $\theta$:

$$
\overline{\tfrac{1}{2}\\, s\_Q^2 + s\_Q'}
= \tfrac{1}{2}\\, \theta^2\\, \overline{x^6} - 3\\, \theta\\, \overline{x^2},
\qquad \textrm{which is minimized at} \qquad
\hat\theta = \frac{3\\, \overline{x^2}}{\overline{x^6}}.
$$

Just two sample moments fit the parameter, without ever integrating
$e^{-\theta x^4/4}$. Maximum likelihood requires $Z(\theta)$ and leads to a
different estimator (Exercise [An unnormalized quartic](#ex_mdl-scores-unnormalized-quartic)),
though for a Gaussian model the two estimators coincide (Exercise
[Score matching for a Gaussian model](#ex_mdl-scores-gaussian-score-matching)).

In one dimension, $s\_Q'$ is just a single extra derivative. In $\mathbb{R}^n$,
however, it becomes the trace of the Jacobian, a sum of $n$ second derivatives
(one per coordinate), turning the single backward pass that computed the score
into $n$ backward passes, which is far too expensive for images.
[Learning the Score](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-matching) extends score matching to $\mathbb{R}^n$,
shows how adding noise to the data avoids computing these second derivatives,
and derives the training loss of diffusion models from the result.

#### A Test for Samples <a id="a-test-for-samples" name="a-test-for-samples"></a>

Stein's identity also works in the opposite direction: to test whether a given
sample came from a model $Q$. Applied to the model itself, the identity states
that for every valid test function $g$, the quantity $g' + g\\, s\_Q$ has mean
zero under $Q$. The linear operator mapping $g$ to $g' + g\\, s\_Q$ is called
the *Stein operator* of $Q$. If the sample average of $g' + g\\, s\_Q$ is far
from zero for some $g$, we have evidence that the sample was not drawn from
$Q$. Notice what this check needs: only the model's score evaluated at the
sample points, with no normalizing constant $Z$ and no samples from the model.

How much can a single test function catch? Let the model be
$Q = \mathcal{N}(0, 1)$, whose score is $-x$, so the Stein operator maps $g$ to
$g'(x) - x\\, g(x)$. Choosing $g(x) = 1$ yields $-x$, which checks the sample
mean; choosing $g(x) = x$ yields $1 - x^2$, which checks the second moment
against $1$. As a third choice without a simple moment interpretation, let us
try $g(x) = \sin x$. Below we draw $200{,}000$ points from three sources: the
true model $\mathcal{N}(0, 1)$, a shifted distribution $\mathcal{N}(0.5, 1)$,
and a widened distribution $\mathcal{N}(0, 4)$, and print each test average
alongside its standard error. From the first two moments alone, we expect
$-0.5$ and $1 - 1.25 = -0.25$ on the shifted sample, and $0$ and $1 - 4 = -3$
on the widened one.

<a id="divergences-distances-stein" name="divergences-distances-stein"></a>

```python
rng = np.random.default_rng()
n = 200_000
# Stein operator of the model Q = N(0, 1), whose score is -x:  g'(x) - x g(x)
tests = [('g = 1', np.ones_like, np.zeros_like),
         ('g = x', lambda t: t, np.ones_like),
         ('g = sin x', np.sin, np.cos)]
samples = [('N(0, 1)', rng.normal(0.0, 1.0, n)),
           ('N(0.5, 1)', rng.normal(0.5, 1.0, n)),
           ('N(0, 4)', rng.normal(0.0, 2.0, n))]
print(f'{"sample":10s}' + ''.join(f'{name:>18s}' for name, _, _ in tests))
for s_name, x in samples:
    vals = [g_prime(x) - x * g(x) for _, g, g_prime in tests]
    print(f'{s_name:10s}' + ''.join(f'{v.mean():+10.3f} ± {v.std() / np.sqrt(n):.3f}'
                                    for v in vals))
```

On the model's own sample, every average lands within a couple of standard
errors of zero. All three test functions readily catch the shifted sample,
reporting about $-0.50$, $-0.25$, and $-0.15$. The widened sample tells a
different story: because its mean is still zero, $g = 1$ reports a value near
zero (within a hundredth or so), completely missing a fourfold error in
variance. Only $g(x) = x$ (near $-3$) and $g(x) = \sin x$ (near $-0.4$) flag
the mismatch. Any individual test function probes only one aspect of the
sample, and a wrong distribution can easily agree with the model on that
aspect.

To see why $g = 1$ catches the shift but misses the variance, note that any
smooth data distribution $P$ satisfies its own Stein identity,
$\mathbb{E}\_P[g'] = -\mathbb{E}\_P[g\\, s\_P]$. Substituting this into the model's
Stein expectation gives

$$
\mathbb{E}\_P\big[ g' + g\\, s\_Q \big] = \mathbb{E}\_P\big[ (s\_Q - s\_P)\\, g \big].
$$

<p align="right">(37.5.6)</p>

<a id="eq_mdl-stein-score-diff" name="eq_mdl-stein-score-diff"></a>

Thus the test average is simply the difference between the two scores, weighted
by $g$. For the shifted sample, that score gap is the constant
$-x + (x - 0.5) = -0.5$, which $g = 1$ captures completely. For the widened
sample, the score gap is $-x + x/4 = -\tfrac{3}{4}x$, an odd function whose
integral against any symmetric density is zero when weighted by $g = 1$. No
single test function can be correlated with every possible score difference.

### The Kernel Stein Discrepancy <a id="sec_mdl-ksd" name="sec_mdl-ksd"></a>

Since one test function checks only one property, we do what
[Integral Probability Metrics and MMD](#sec_mdl-ipm-mmd) did for the maximum mean discrepancy (MMD): we test
over an entire family of functions at once, namely all functions in the unit
ball of a reproducing kernel feature space, and take the largest violation.
Remarkably, this supremum over infinitely many test functions once again
reduces to a closed form built from kernel evaluations on pairs of data points.

Let $\mathcal{A}\_Q$ denote the Stein operator of $Q$, defined by
$(\mathcal{A}\_Q g)(x) = g'(x) + s\_Q(x)\\, g(x)$. Stein's identity states that
$\mathbb{E}\_Q[\mathcal{A}\_Q g] = 0$, so we measure how badly $P$ violates the
model's identity by $\sup\_g \mathbb{E}\_P[\mathcal{A}\_Q g]$.

Consider test functions of the form
$g(x) = \langle \mathbf{w}, \boldsymbol{\varphi}(x) \rangle$ with feature map
$\boldsymbol{\varphi}$ and $\\|\mathbf{w}\\| \leq 1$. By linearity, the Stein
operator acts directly on the features:
$(\mathcal{A}\_Q g)(x) = \langle \mathbf{w}, \boldsymbol{\psi}(x) \rangle$,
where $\boldsymbol{\psi} = \boldsymbol{\varphi}' + s\_Q\\, \boldsymbol{\varphi}$.
By the Cauchy--Schwarz inequality, the supremum of
$\langle \mathbf{w}, \mathbb{E}\_P[\boldsymbol{\psi}] \rangle$ over the unit
ball is simply $\big\\| \mathbb{E}\_P[\boldsymbol{\psi}] \big\\|$. Squaring this
norm gives $\mathbb{E}\langle \boldsymbol{\psi}(x), \boldsymbol{\psi}(x') \rangle$
for two independent draws $x, x' \sim P$. Expanding the inner product produces
four terms, each expressed in terms of the kernel
$k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$
and its partial derivatives:

$$
\begin{aligned}
\langle \boldsymbol{\varphi}'(x), \boldsymbol{\varphi}(x') \rangle &= \partial\_x k, \qquad
\langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}'(x') \rangle = \partial\_{x'} k, \\
\langle \boldsymbol{\varphi}'(x), \boldsymbol{\varphi}'(x') \rangle &= \partial\_x \partial\_{x'} k.
\end{aligned}
$$

Collecting these four terms with the score weights defines the **Stein kernel**
of $Q$:

$$
\begin{aligned}
k\_Q(x, x') &= s\_Q(x)\\, s\_Q(x')\\, k(x, x') + s\_Q(x)\\, \partial\_{x'} k(x, x') \\
&\quad + \partial\_x k(x, x')\\, s\_Q(x') + \partial\_x \partial\_{x'} k(x, x').
\end{aligned}
$$

<p align="right">(37.5.7)</p>

<a id="eq_mdl-stein-kernel" name="eq_mdl-stein-kernel"></a>

The squared **kernel Stein discrepancy** (KSD) is then the expectation of the
Stein kernel over two independent draws from the data:

$$
\mathrm{KSD}^2(P, Q) = \mathbb{E}\_{x, x' \sim P}\big[ k\_Q(x, x') \big].
$$

<p align="right">(37.5.8)</p>

<a id="eq_mdl-ksd-def" name="eq_mdl-ksd-def"></a>

Because this expectation depends only on $P$, a sample $x\_1, \ldots, x\_N$ from
$P$ yields the unbiased estimator

$$
\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)} \sum\_{i \neq j} k\_Q(x\_i, x\_j),
$$

the same off-diagonal pairwise average used for MMD. In statistics, an average
of this form over distinct tuples is called a U-statistic, hence the function
name `ksd2_ustat` below.

To understand what KSD actually measures, apply [Eq. 37.5.6](#eq_mdl-stein-score-diff)
to each coordinate of $\boldsymbol{\varphi}$. This yields
$\mathbb{E}\_P[\boldsymbol{\psi}] = \mathbb{E}\_P[(s\_Q - s\_P)\\, \boldsymbol{\varphi}]$,
and squaring the norm gives

$$
\mathrm{KSD}^2(P, Q) = \mathbb{E}\_{x, x' \sim P}\big[ (s\_Q - s\_P)(x)\\, k(x, x')\\, (s\_Q - s\_P)(x') \big].
$$

<p align="right">(37.5.9)</p>

<a id="eq_mdl-ksd-score-diff" name="eq_mdl-ksd-score-diff"></a>

Thus KSD is a kernel-smoothed cousin of the Fisher divergence
$D\_{\textrm{F}}(P\\|Q)$: instead of squaring the score gap at each point
individually, it multiplies the score gap across pairs of data points weighted
by $k(x, x')$. Unfortunately, this means KSD inherits the mode-weight blind
spot, and makes it even worse. For the separated mixtures of
[The Score and the Fisher Divergence](#sec_mdl-fisher-divergence), *both* points in a pair must now land in
the empty valley where the scores differ, so $\mathrm{KSD}^2$ decays roughly
like $e^{-m^2}$, the square of the Fisher divergence rate (Exercise
[Score blindness to mixing weights](#ex_mdl-divergences-distances-score-blindness)e).

When both scores are known, [Eq. 37.5.9](#eq_mdl-ksd-score-diff) lets us predict the
exact population value. Let the data be $P = \mathcal{N}(0, 1)$, and test it
against three candidate models. Against the true model $\mathcal{N}(0, 1)$, the
score gap vanishes and $\mathrm{KSD}^2 = 0$. Against the shifted model
$\mathcal{N}(1, 1)$, the score gap is $-(x - 1) - (-x) = 1$ everywhere, so
$\mathrm{KSD}^2 = \mathbb{E}[k(X, X')]$. For the RBF kernel
$k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ with length scale $\ell$, this is the
same Gaussian integral we met in [Integral Probability Metrics and MMD](#sec_mdl-ipm-mmd): since
$X - X' \sim \mathcal{N}(0, 2)$, the expectation equals
$(1 + 2/\ell^2)^{-1/2}$, which at $\ell = 1$ gives
$\mathrm{KSD}^2 = 1/\sqrt{3} \approx 0.577$.

Our third candidate is the unnormalized quartic $\tilde{q}(x) = e^{-x^4/4}$
from [The Score and the Fisher Divergence](#sec_mdl-fisher-divergence), whose normalizing constant we never
need. Its score is $-x^3$, making the score gap $x - x^3$; the resulting double
integral in [Eq. 37.5.9](#eq_mdl-ksd-score-diff) has no elementary closed form, so
`ksd2_population` below evaluates it by quadrature on a grid (which we can do
here only because we know the true data density for our synthetic benchmark).

For the one-dimensional RBF kernel, the derivatives in
[Eq. 37.5.7](#eq_mdl-stein-kernel) are
$\partial\_{x'} k = \frac{x - x'}{\ell^2}\\, k$,
$\partial\_x k = -\frac{x - x'}{\ell^2}\\, k$, and
$\partial\_x \partial\_{x'} k = \big(\frac{1}{\ell^2} - \frac{(x - x')^2}{\ell^4}\big)\\, k$.
In the code below, `dk_dy` is the derivative with respect to the second
argument and `kappa` stores the matrix of values $k\_Q(x\_i, x\_j)$. We test a
single sample of $2{,}000$ points from $\mathcal{N}(0, 1)$ against all three
models, passing `ksd2_ustat` nothing more than each model's score function.

<a id="divergences-distances-ksd" name="divergences-distances-ksd"></a>

```python
def ksd2_ustat(x, score, ell=1.0):
    """U-statistic KSD^2 with the RBF kernel exp(-(a-b)^2 / (2 ell^2))."""
    d = x[:, None] - x[None, :]
    k = np.exp(-d ** 2 / (2 * ell ** 2))
    dk_dx = -d / ell ** 2 * k
    dk_dy = d / ell ** 2 * k
    d2k = (1 / ell ** 2 - d ** 2 / ell ** 4) * k
    s = score(x)
    kappa = (s[:, None] * s[None, :] * k + s[:, None] * dk_dy
             + dk_dx * s[None, :] + d2k)
    n = len(x)
    return (kappa.sum() - np.trace(kappa)) / (n * (n - 1))

def ksd2_population(score, ell=1.0):
    """KSD^2 of the data P = N(0, 1) against a model with this score, from
    the score difference s_Q - s_P weighted by the kernel, by quadrature."""
    t = np.linspace(-10.0, 10.0, 2001)
    h = np.exp(-t ** 2 / 2) / np.sqrt(2 * np.pi) * (score(t) + t)
    k = np.exp(-(t[:, None] - t[None, :]) ** 2 / (2 * ell ** 2))
    return h @ k @ h * (t[1] - t[0]) ** 2

x_p = rng.standard_normal(2000)          # the data sample, P = N(0, 1)
for name, s in [('true model  N(0,1)', lambda t: -t),
                ('wrong model N(1,1)', lambda t: -(t - 1)),
                ('quartic exp(-x^4/4)', lambda t: -t ** 3)]:
    print(f'KSD^2 vs the {name:19s}: {ksd2_ustat(x_p, s):+.4f}  '
          f'(population {ksd2_population(s):.4f})')
```

Against the true model, the estimate falls within a few thousandths of zero
(and may even be slightly negative, as any unbiased estimator of zero can be).
Against the shifted model, it lands close to our predicted $1/\sqrt{3} \approx 0.58$,
typically within about $0.1$. Against the quartic, it is several tenths,
clearly far from zero. Here the population value is $0.32$, though a single sample can
easily miss it by $0.1$ or more because the cubic score $-x^3$ grows rapidly in
the tails, letting a handful of extreme points dominate the average.

Notice that across all three tests, only the score function changed. The data
sample was fixed, we never sampled from any model, and the quartic's
normalizing constant $Z \approx 2.56$ never appeared in the code.

With the RBF kernel, a population value of zero is trustworthy: for smooth data
densities under mild regularity conditions on the scores,
$\mathrm{KSD}^2(P, Q) = 0$ if and only if $P = Q$
(Liu et al., 2016; Chwialkowski et al., 2016). Still, our
two-mixture example is a useful caution: "nonzero in theory" does not prevent
the value from being astronomically small for distributions that are
far apart.

Extending KSD to $\mathbb{R}^n$ changes only the notation: $g$ becomes a vector
field, the Stein operator becomes $s\_Q^\top g + \nabla \cdot g$, the scalar
products in [Eq. 37.5.7](#eq_mdl-stein-kernel) become vector inner products, and the
last term becomes $\sum\_i \partial\_{x\_i} \partial\_{x'\_i} k$. In practice, KSD
serves as a goodness-of-fit test for unnormalized models and as a diagnostic
for MCMC samplers. Applying the Stein operator to the kernel itself also gives
a deterministic update direction that nudges particles toward $Q$, an algorithm
known as Stein variational gradient descent (Liu & Wang, 2016). None of the
training objectives in this book use KSD directly.

### Training Objectives and Their Divergences <a id="sec_mdl-divergence-objective-map" name="sec_mdl-divergence-objective-map"></a>

Across the previous two sections we built three major families of distribution
comparisons, and this section added two score-based comparisons.
Figure: The ratio, test-function, and transport families and their shared… maps out the three families and the
divergences they share. It omits the Fisher divergence, which lies outside all
three families, as well as KSD: although KSD has the form of an integral
probability metric (a supremum over test functions), its test class depends on
the model's score and therefore changes with $Q$.

![The ratio, test-function, and transport families and their shared members. f-divergences average a convex function of the density ratio, integral probability metrics maximize mean differences over a class of test functions, and optimal-transport distances measure the minimum cost of moving mass. Total variation belongs to the first two families and Wasserstein-1 to the last two. (Total variation is also a transport cost that charges 1 for moving mass by any nonzero distance, omitted from the diagram for clarity.) Boxed names are metrics; JS and the squared Hellinger divergence $d\_{\mathrm{H}}^2$ are squares of metrics.](img/mdl-it-divergence-taxonomy.svg)

<a id="fig_mdl-divergence-taxonomy" name="fig_mdl-divergence-taxonomy"></a>

[Table: Training objectives, ordered by what they need, and the divergences…](#tab_mdl-divergence-objectives) organizes the training objectives built
on these comparisons. For each objective, the table lists what it requires from
the model and the data, along with the divergence it minimizes in the ideal
limit of exact expectations and, for adversarial objectives, an optimal critic
(the auxiliary network trained to tell real and generated samples apart in
[The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual)). The fourth column revisits the diagnostic test
case that opened [Section 37.3](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-divergences-distances): data concentrated at
a single point $P = \delta\_0$ and model samples at $Q = \delta\_d$ a distance
$d$ away. Any comparison that stays constant as $d$ varies leaves such a model
with no gradient pointing toward the data.

Training objectives, ordered by what they need, and the divergences they minimize when averages are exact and the critic is optimal. The column on point masses is the value for $\delta\_0$ against $\delta\_d$ with $d \neq 0$; $f(0)$ and $f'(\infty)$ are the limits of $f(u)$ at $0$ and of $f(u)/u$ at infinity, and the MMD entry uses the RBF kernel with length scale $\ell$.

<a id="tab_mdl-divergence-objectives" name="tab_mdl-divergence-objectives"></a>

| What the objective needs | Objective | Divergence | Two point masses $d$ apart | Treated in |
|:----|:----|:----|:----|:----|
| model density at data points | maximum likelihood (autoregressive models, flows) | forward KL | $\infty$ | [Forward and Reverse KL](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-fwd-vs-rev-kl) |
| samples of both, through a critic | original GAN | Jensen--Shannon | $\log 2$, constant | [The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual) |
| samples of both, through a critic | f-GAN | the chosen $D\_f$ | $f(0) + f'(\infty)$, constant | [The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual) |
| samples of both, no critic for a fixed kernel | moment matching, two-sample tests | MMD | $\textrm{MMD}^2 = 2 - 2e^{-d^2/(2\ell^2)}$, flat beyond a few $\ell$ | [Integral Probability Metrics and MMD](#sec_mdl-ipm-mmd) |
| samples of both, a 1-Lipschitz critic | WGAN | $W\_1$ | $d$ | [Optimal Transport and the Wasserstein Distance](#sec_mdl-optimal-transport) |
| model samples, the model's density at them, the unnormalized target | variational inference, VAE posterior | reverse KL | $\infty$ | [Forward and Reverse KL](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-fwd-vs-rev-kl) |
| model score, data samples | score matching, diffusion models | Fisher | undefined (a point mass has no score) | [The Score and the Fisher Divergence](#sec_mdl-fisher-divergence) |
| model score, data samples | goodness-of-fit tests, sampler quality | KSD | undefined (a point mass has no score) | [The Kernel Stein Discrepancy](#sec_mdl-ksd) |

Read from top to bottom, the table serves as a practical decision guide because
its rows are ordered by what a model can provide. Whenever you can evaluate the
model's normalized density, and it stays positive wherever data may appear,
train by maximum likelihood: forward KL needs only the data, gives an unbiased
sample estimate, and penalizes leaving any data mode uncovered. When a model
can only generate samples, you have three options. Training a learned critic as
in a GAN ([Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan)) is the standard choice for sample-only
models of complex data like images, where we do not know ahead of time which
features distinguish real samples from generated ones. Today these are mostly
one-step generators distilled from diffusion models and the decoders of latent
autoencoders. The drawbacks of a learned critic are that the estimated
divergence is biased downward and flattens out when the model is far
from the data ([The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual)). The optimal 1-Lipschitz critic
has no such flat stretch, because $W\_1$ keeps a constant slope at every
distance. Trained critics need not behave like their optimal versions, though:
in the experiment of [Trained Critics from a Separated Start](22_chapter_generative-adversarial-networks-01-notation.md#subsec_gan_objectives_separated_start) a trained
logistic critic still slopes at far generated samples, and a $W\_1$ critic held
near unit slope by the usual two-sided gradient penalty carries its generator
to the data and then past it. A fixed
kernel avoids training a second network altogether and achieves $O(N^{-1/2})$
estimation error in any dimension ([Integral Probability Metrics and MMD](#sec_mdl-ipm-mmd)), making it ideal
for two-sample tests and sample evaluation. It is usually applied to learned
features, because the MMD of a fixed kernel weakens as the dimension of raw
data grows, and its gradient vanishes beyond a few length scales.

The final three rows cover settings where a normalizing constant is unknown.
When the *target* density is unnormalized while the *model* provides both
samples and a tractable density (as in variational inference), reverse KL
applies, at the risk of collapsing onto a single mode. When the model itself is
known only through its score, the Fisher divergence (via score matching) is the
natural choice, provided we add noise across scales so it does not lose sight
of distant mode weights, just as diffusion models do
([Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising)).

This table tells us *which* comparison each objective targets, but not how
reliably we can estimate it from finite data. Every sample-based estimator from
the last three sections (the critic bound, $\textrm{MMD}^2$, and
$\mathrm{KSD}^2$) carries estimation error, and the critic bound is biased low
to boot. The next two sections shift from comparing two distributions to
measuring dependence between two random variables:
[Section 37.6](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mutual-information) uses KL divergence to define how much one
variable tells us about another, and [Section 37.7](34_chapter_mdl-information-theory-06-estimating-mutual-information.md#sec_mdl-mi-estimation) asks how
much dependence a sample of $n$ pairs can actually certify.

### Summary <a id="summary-5" name="summary-5"></a>

Even when a model's normalizing constant is intractable, we can compare it to
data through its score, the gradient of the log-density with respect to the
input, because the constant disappears upon differentiation. The Fisher
divergence averages the squared gap between the data and model scores, and
Stein's identity eliminates the unknown data score via a single integration by
parts, yielding score matching. Because scores are purely local, however, they
cannot see how probability mass is split between distant modes: for two
mixtures separated by ten standard deviations, the Fisher divergence drops to
$4 \times 10^{-6}$ while the KL divergence remains $0.339$ nats. Applying
Stein's identity to the model instead gives the kernel Stein discrepancy, which
tests samples using only the model's score. Ultimately, the right training
objective is determined by what your model can supply: a normalized density,
samples, or a score.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_mdl-divergences-distances-fisher-stein" name="ex_mdl-divergences-distances-fisher-stein"></a>**Fisher divergence and Stein moments.** Recall that the score of
   $\mathcal{N}(\mu, \sigma^2)$ is $-(x - \mu)/\sigma^2$.
    1. Compute the Fisher divergence [Eq. 37.5.2](#eq_mdl-fisher-div-def) between
       $\mathcal{N}(\mu\_1, \sigma\_1^2)$ and $\mathcal{N}(\mu\_2, \sigma\_2^2)$
       in closed form, and verify that it reduces to
       $(\mu\_1 - \mu\_2)^2 / (2\sigma^4)$ when the variances are equal. Is the
       Fisher divergence symmetric?
    1. Apply Stein's identity [Eq. 37.5.4](#eq_mdl-stein-identity) for
       $\mathcal{N}(0, 1)$ to $g(x) = x^k$ to derive the recursion
       $\mathbb{E}[X^{k+1}] = k\\, \mathbb{E}[X^{k-1}]$, and use it to compute
       $\mathbb{E}[X^4]$ and $\mathbb{E}[X^6]$. What does $g(x) = 1$ yield for
       any density satisfying the conditions of the identity?
    1. Suppose a distribution $P$ on $\mathbb{R}$ has finite moments of all
       orders and satisfies $\mathbb{E}\_P[g'(X) - X g(X)] = 0$ for every
       polynomial $g$. Using the fact that the normal distribution is uniquely
       determined by its moments, explain why $P = \mathcal{N}(0, 1)$. Now let
       $P(X = 1) = P(X = -1) = \tfrac{1}{2}$, and show that it satisfies the
       identity for every polynomial $g$ of degree at most $2$, yet fails for
       $g(x) = x^3$. What does this imply for a goodness-of-fit test that
       checks Stein's identity only on polynomials up to a fixed degree?

1. <a id="ex_mdl-divergences-distances-score-blindness" name="ex_mdl-divergences-distances-score-blindness"></a>[code] **Score blindness to mixing weights.** ● Let
   $P\_w = w\\, \mathcal{N}(-m, 1) + (1 - w)\\, \mathcal{N}(m, 1)$.
    1. The text computes $D\_{\textrm{F}}(P\_{0.7}\\|P\_{0.3})$ and
       $D\_{\textrm{KL}}(P\_{0.7}\\|P\_{0.3})$ for $m \in \\{1, 3, 5\\}$. Extend the
       computation to $m \in \\{1, \ldots, 6\\}$. Show that the KL divergence
       approaches $0.4 \log\tfrac{7}{3} \approx 0.339$, and determine the decay
       rate of the Fisher divergence by fitting $\log D\_{\textrm{F}}$ against
       $m^2$.
    1. Derive the score formula $s\_w(x) = -x + m \tanh(m x - c\_w)$ from the
       component responsibilities. Show that $s\_{0.7}$ and $s\_{0.3}$ differ
       most at $x = 0$, by $0.8\\,m$, and substitute $u = m x$ into the Fisher
       divergence integral to show that it scales as $C\\, m\\, e^{-m^2/2}$ for
       large $m$, where $C$ depends only on the weights. Compare this with your
       fitted rate in (a). What does this imply for the mixing weights learned
       by score matching (Wenliang & Kanagawa, 2020)?
    1. Add independent $\mathcal{N}(0, \sigma^2)$ noise to samples of both
       mixtures, turning each component into $\mathcal{N}(\pm m, 1 + \sigma^2)$.
       Repeat (a) at $m = 5$ for $\sigma \in \\{0, 0.5, 1, 2\\}$. How does adding
       noise affect each divergence? Heavy noise reveals the mixing weights but
       blurs each mode's shape, whereas light noise does the reverse. Why can a
       model that matches scores across multiple noise levels recover both
       (Song, 2019)?
    1. Let $P\_t$ and $Q\_t$ denote two distributions after adding independent
       $\mathcal{N}(0, t)$ noise to both. For two Gaussians of equal variance
       $\sigma^2$ (raised to $\sigma^2 + t$ by the noise), verify from the
       closed forms in the text that
       $\frac{d}{dt} D\_{\textrm{KL}}(P\_t\\|Q\_t) = -D\_{\textrm{F}}(P\_t\\|Q\_t)$.
       This identity holds for every pair of smooth densities. Confirm it using
       a finite difference for the two mixtures at $m = 5$ and
       $t \in \\{1, 4, 9\\}$, and conclude that
       $D\_{\textrm{KL}}(P\\|Q) = \int\_0^\infty D\_{\textrm{F}}(P\_t\\|Q\_t)\\, dt$.
       At which noise level is the Fisher divergence largest? What does this
       integral tell us about matching scores at a single noise level versus
       across all noise levels (Song et al., 2021)?
    1. The kernel Stein discrepancy shares the same blind spot. Evaluate
       [Eq. 37.5.9](#eq_mdl-ksd-score-diff) for the two mixtures by quadrature on a
       grid, using the RBF kernel with $\ell = 1$ and $m \in \\{1, 3, 5\\}$, and
       compare with the Fisher divergences in the text (at $m = 5$ you should
       find roughly $10^{-11}$). Adapt `ksd2_population` from the text,
       replacing $\mathcal{N}(0, 1)$ with $P\_{0.7}$ as the data distribution.
       Where must both points of a pair fall to contribute, and how wide is
       that region relative to $\ell$? Conclude that $\mathrm{KSD}^2$ decays
       like $e^{-m^2}$. Would choosing a smaller length scale help?

1. <a id="ex_mdl-scores-gaussian-score-matching" name="ex_mdl-scores-gaussian-score-matching"></a>**Score matching for a Gaussian model.** Let the data distribution $P$ have
   mean $a$ and variance $v$, take the model $Q = \mathcal{N}(\mu, \sigma^2)$,
   and write $J = \mathbb{E}\_P\big[\tfrac{1}{2} s\_Q^2 + s\_Q'\big]$ for the
   model-dependent part of [Eq. 37.5.5](#eq_mdl-score-matching-line).
    1. Show that $J = \big(v + (a - \mu)^2\big)/(2\sigma^4) - 1/\sigma^2$, and
       verify that it is minimized at $\mu = a$ and $\sigma^2 = v$, regardless
       of the rest of $P$. Compare this with the Gaussian that minimizes
       forward KL divergence ([Forward and Reverse KL](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-fwd-vs-rev-kl)).
    1. At the minimum, $J = -1/(2v)$, so the Fisher divergence from $P$ to its
       best Gaussian approximation is
       $\tfrac{1}{2}\big(\mathbb{E}\_P[s\_P^2] - 1/v\big)$. Apply Stein's
       identity for $P$ to $g(x) = x - a$, followed by the Cauchy--Schwarz
       inequality, to prove that $\mathbb{E}\_P[s\_P^2] \geq 1/v$, with equality
       if and only if $P$ is Gaussian. Which density of a given variance has
       the smallest mean squared score?
    1. Reparameterize the model as
       $\tilde{q}\_{\boldsymbol{\theta}}(x) = \exp(\theta\_1 x + \theta\_2 x^2)$.
       Show that $J$ is a quadratic function of $\boldsymbol{\theta}$, so score
       matching reduces to solving two linear equations in the data moments.
       Show that the same holds for any exponential-family model
       $\tilde{q}\_{\boldsymbol{\theta}}(x) = \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(x)\big)$.
       What would maximum likelihood need to compute instead?

1. <a id="ex_mdl-scores-unnormalized-quartic" name="ex_mdl-scores-unnormalized-quartic"></a>[code] **An unnormalized quartic.** Let
   $\tilde{q}\_\theta(x) = e^{-\theta x^4/4}$ with $\theta \gt  0$.
    1. Compute the score. Apply Stein's identity with $g(x) = x$ and with
       $g(x) = x^3$ to show that under the model $\mathbb{E}[X^4] = 1/\theta$
       and $\mathbb{E}[X^6] = (3/\theta)\\, \mathbb{E}[X^2]$, without computing
       the normalizing constant. Can Stein's identity with a polynomial $g$
       also determine $\mathbb{E}[X^2]$?
    1. The text derives the score-matching estimator
       $\hat\theta = 3\\, \overline{x^2} / \overline{x^6}$, where a bar denotes
       the sample average. Show that the normalizing constant scales as
       $Z(\theta) = \theta^{-1/4} Z(1)$ and that maximum likelihood yields
       $\hat\theta = 1 / \overline{x^4}$. Use part (a) to argue that both
       estimators converge to the true $\theta$ on a large sample from the
       model, even though they are different functions of the data.
    1. If $U$ follows a Gamma distribution with shape $\tfrac{1}{4}$ and scale
       $1$, then $(4U/\theta)^{1/4}$ with a random sign has density
       $\tilde{q}\_\theta / Z(\theta)$. Draw $1{,}000$ points at $\theta = 1$,
       compute both estimates, and repeat $2{,}000$ times. Which estimator has
       the smaller standard deviation, and by what factor? What does score
       matching trade away in exchange for avoiding $Z$?
    1. Now suppose the data are standard normal (as in the KSD experiment), so
       no quartic model is exact. On a large sample, the two estimators in (b)
       converge to $3\\, \mathbb{E}[X^2]/\mathbb{E}[X^6] = \tfrac{1}{5}$ and
       $1/\mathbb{E}[X^4] = \tfrac{1}{3}$. Evaluate `ksd2_population` at the
       scores of both fits, and find the $\theta$ that minimizes it. Three
       criteria have selected three different quartics. Why is this not a
       contradiction, and under what condition would all three agree?

1. <a id="ex_mdl-scores-ksd-length-scale" name="ex_mdl-scores-ksd-length-scale"></a>[code] **The length scale of the Stein kernel.** Let the data be
   $P = \mathcal{N}(0, 1)$, as in the KSD experiment, and use the RBF kernel
   with length scale $\ell$.
    1. For the model $\mathcal{N}(\mu, 1)$, use [Eq. 37.5.9](#eq_mdl-ksd-score-diff)
       to show that $\mathrm{KSD}^2 = \mu^2\\, (1 + 2/\ell^2)^{-1/2}$. What is
       its limit as $\ell \to \infty$? Which single test function $g$ produces
       that same limit as the square of $\mathbb{E}\_P[g' + g\\, s\_Q]$?
    1. For the model $\mathcal{N}(0, 4)$, whose score is $-x/4$, show that
       $\mathrm{KSD}^2 = \tfrac{9}{16}\\, \ell\\, (\ell^2 + 2)^{-3/2}$.
       (Hint: rewrite $X X'$ in terms of the independent variables $X + X'$ and
       $X - X'$.) Show that this value is maximized at $\ell = 1$, the standard
       deviation of the data, and approaches zero as $\ell \to \infty$. Explain
       this limit using your answer to (a).
    1. Check both formulas with `ksd2_population` at
       $\ell \in \\{0.25, 1, 4, 16\\}$, and compute the corresponding four values
       for the quartic model with score $-x^3$. Why can no single length scale
       be optimal against every wrong model?

[Discussions](https://d2l.discourse.group/t/36896)

