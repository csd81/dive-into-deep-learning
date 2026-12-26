# Optimization — Part 3 of 9

Part 3 of 9 of [Optimization](32_chapter_mdl-optimization.md).

### Consequences of Convexity <a id="subsec_mdl-why-convexity-matters" name="subsec_mdl-why-convexity-matters"></a>

The rest of this book draws on three major consequences of convexity, and all
three spring from the same geometric source: a supporting line or hyperplane
that bounds the function from below everywhere. Averaged over a random
variable, that bound yields Jensen's inequality. Evaluated at a stationary
point, it certifies global optimality—sharpening what
[Local Minima Are Global](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-local-global) deduced from the chord condition alone.
Summed along the steps of gradient descent, it turns local progress into global
convergence rates. Jensen's inequality stands on its own, so if you are reading
purely for optimization you can skip directly to the next subsection.

#### Jensen's Inequality <a id="subsec_mdl-jensen" name="subsec_mdl-jensen"></a>

Expected losses, average log-likelihoods, and KL divergences all confront the
same basic question: how does a function of an average compare with the average
of the function? The simplest two-point example shows which way the inequality
points. Let $Z$ take the values $0$ and $2$ with probability $\tfrac12$ each,
and let $f(x) = x^2$. Evaluating $f$ at the mean gives
$f(\mathbb{E}[Z]) = f(1) = 1$, whereas averaging $f$ over the outcomes gives
$\mathbb{E}[f(Z)] = \tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$. The gap of $1$ is
simply the variance of $Z$; in fact, for $f(x) = x^2$ the difference
$\mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ is always the variance. Look back at
Figure: Two equivalent conditions(a): the chord inequality is making this
exact comparison for a two-point distribution with weights $\theta$ and
$1 - \theta$, and the gap $\theta(1-\theta)(x - y)^2$ we computed earlier for
$x^2$ is that distribution's variance.

Nothing about this argument is restricted to two points. Applying
[Eq. 35.3.2](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#eq_mdl-opt-chord) inductively (Exercise
[Convex combinations and Jensen's inequality](#ex_mdl-convexity-prove-jensen-s-finite)) gives the finite form

$$
f\left(\sum\_i \theta\_i \mathbf{x}\_i\right) \\;\le\\; \sum\_i \theta\_i\\, f(\mathbf{x}\_i),
\qquad \theta\_i \ge 0,\ \sum\_i \theta\_i = 1.
$$

<p align="right">(35.3.6)</p>

<a id="eq_mdl-opt-jensen-finite" name="eq_mdl-opt-jensen-finite"></a>

Because nonnegative weights summing to one define a discrete probability
distribution on the points $\mathbf{x}\_i$, the natural generalization replaces
the finite average with an arbitrary expectation.

**Proposition (Jensen's inequality).** Let $f$ be convex on a convex set
$C \subseteq \mathbb{R}^d$, and let $\mathbf{Z}$ be a random vector taking
values in $C$, with $\mathbb{E}\\|\mathbf{Z}\\| \lt  \infty$ and mean
$\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ in the interior of $C$. Then

$$
f\left(\mathbf{m}\right) \\;\le\\; \mathbb{E}\left[f(\mathbf{Z})\right].
$$

<p align="right">(35.3.7)</p>

<a id="eq_mdl-opt-jensen" name="eq_mdl-opt-jensen"></a>

If $f$ is strictly convex, equality holds if and only if
$\mathbf{Z} = \mathbf{m}$ with probability one.

**Proof.** Because $\mathbf{m}$ lies in the interior of $C$, $f$ has at least
one subgradient $\mathbf{g} \in \partial f(\mathbf{m})$. The supporting
hyperplane at $\mathbf{m}$ bounds $f$ for every outcome at once: by
[Eq. 35.3.5](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#eq_mdl-opt-subgradient),

$$
f(\mathbf{Z}) \\;\ge\\; f(\mathbf{m}) + \mathbf{g}^\top (\mathbf{Z} - \mathbf{m}).
$$

Now take expectations of both sides. Because
$\mathbb{E}[\mathbf{Z} - \mathbf{m}] = \mathbf{0}$, the linear term vanishes,
leaving $\mathbb{E}[f(\mathbf{Z})] \ge f(\mathbf{m})$. When $f$ is strictly
convex, this supporting hyperplane touches the graph *only* at $\mathbf{m}$: if
it also touched at some $\mathbf{x} \neq \mathbf{m}$, strict convexity would
force
$f\bigl(\tfrac{\mathbf{x} + \mathbf{m}}{2}\bigr) \lt  \tfrac12 f(\mathbf{x}) + \tfrac12 f(\mathbf{m})$,
placing the graph strictly below the supporting hyperplane at the midpoint, a
contradiction. Hence the pointwise inequality is strict whenever
$\mathbf{Z} \neq \mathbf{m}$, so equality in expectation forces
$\mathbf{Z} = \mathbf{m}$ with probability one. $\blacksquare$

As a bonus, the same pointwise bound shows that $f(\mathbf{Z})$ is bounded
below by an integrable random variable, so $\mathbb{E}[f(\mathbf{Z})]$ is
always well-defined (possibly $+\infty$, in which case the inequality holds
trivially). In plain terms, spreading a random variable out while keeping its
mean fixed can only increase the expected value of a convex function. For a
concave function $f$, the inequality reverses:
$\mathbb{E}[f(\mathbf{Z})] \le f(\mathbb{E}[\mathbf{Z}])$.

In machine learning, the most frequent application of Jensen's inequality is
proving that KL divergence is never negative; [Section 37.1](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#sec_mdl-information_theory)
meets this same result as Gibbs' inequality.

**Corollary (nonnegativity of KL divergence).** For probability
distributions $p$ and $q$ on a common finite alphabet, with $q(x) \gt  0$
wherever $p(x) \gt  0$,

$$
D\_{\textrm{KL}}(p \\,\\|\\, q) \\;=\\; \sum\_x p(x) \log \frac{p(x)}{q(x)} \\;\ge\\; 0,
$$

with equality if and only if $p = q$.

**Proof.** Draw $Z \sim p$ and apply Jensen's inequality to the strictly
convex function $-\log$ and the positive random variable $R = q(Z)/p(Z)$:

$$
D\_{\textrm{KL}}(p \\,\\|\\, q)
= \mathbb{E}\_p\left[-\log R\right]
\\;\ge\\; -\log \mathbb{E}\_p[R]
= -\log \sum\_{x : p(x) \gt  0} p(x)\\, \frac{q(x)}{p(x)}
\\;\ge\\; -\log 1 = 0,
$$

where the last step uses $\sum\_{x : p(x) \gt  0} q(x) \le 1$. By the equality
condition of Jensen's inequality, equality holds if and only if $R$ is constant
with probability one and $q$ places no mass outside the support of $p$—that is,
$q = c\\,p$ with $c = 1$. $\blacksquare$

Applying the same idea to the concave function $\log$ yields the classical
**arithmetic–geometric mean inequality**: for any positive numbers
$x\_1, \ldots, x\_N$, concavity gives
$\log\bigl(\tfrac1N \sum\_i x\_i\bigr) \ge \tfrac1N \sum\_i \log x\_i$, and
exponentiating both sides produces

$$
\frac{1}{N} \sum\_{i=1}^N x\_i \\;\ge\\; \left(\prod\_{i=1}^N x\_i\right)^{1/N},
$$

with equality if and only if all $x\_i$ are equal, since $\log$ is strictly
concave. Likewise, the evidence lower bound (ELBO) of
[Section 36.7](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-latent-em-elbo), which bounds the logarithm of an expectation
from below, is another direct application of Jensen's inequality to $\log$.

Let us test both Jensen's gap and the KL equality case numerically. First, for
$Z \sim \mathcal{N}(0, 1)$ and $f(x) = e^x$, we can compute both sides in
closed form— $\mathbb{E}[e^Z] = \sqrt{e} \approx 1.649$ versus
$e^{\mathbb{E}[Z]} = 1$—and see how closely Monte Carlo matches them. Second,
as we blend $q$ into $p$ via $(1 - \varepsilon)p + \varepsilon q$, how quickly
does the KL divergence vanish: linearly in $\varepsilon$, or faster?

<a id="convexity-jensen-mc" name="convexity-jensen-mc"></a>

```python
rng = np.random.default_rng()
z = rng.normal(size=1_000_000)                 # Z ~ N(0, 1)
print(f'E[exp(Z)] = {np.exp(z).mean():.2f} vs exp(E[Z]) = {np.exp(z.mean()):.2f}'
      f'  (population: {np.exp(0.5):.4f} vs 1)')
kl = lambda p, q: (p * np.log(p / q)).sum(axis=1)
p = rng.dirichlet(np.ones(10), size=1000)      # 1000 random pairs, 10 symbols
q = rng.dirichlet(np.ones(10), size=1000)
print('median KL(p || (1-eps) p + eps q), eps = 1e-2, 1e-3, 1e-4:',
      *[f'{np.median(kl(p, (1 - e) * p + e * q)):.1e}' for e in (1e-2, 1e-3, 1e-4)])
```

The Monte Carlo averages land right around $1.65$ versus $1.00$; drawing more
samples shrinks the estimation noise, but the structural Jensen gap remains
fixed. In the KL experiment, the divergence vanishes much faster than
$\varepsilon$: every tenfold reduction in $\varepsilon$ cuts the median
divergence roughly a hundredfold. Expanding the logarithm explains why:
$D\_{\textrm{KL}}(p \\,\\|\\, (1-\varepsilon)p + \varepsilon q) \approx \tfrac{\varepsilon^2}{2}\sum\_x (q(x) - p(x))^2/p(x)$
once $\varepsilon\\,q(x)/p(x)$ is small for every $x$. (Pairs where $p$ assigns
tiny probability to some symbol enter this quadratic regime last, which is why
we report the median rather than the maximum.) Equality is approached
quadratically, and attained only in the limit $q \to p$.

#### Local and Global Minima <a id="local-and-global-minima" name="local-and-global-minima"></a>

We already proved that every local minimum of a convex function is global
([Local Minima Are Global](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-local-global)). Three companion facts follow just as
effortlessly, each in a single line. First, the set of all global minimizers is
convex: if both $\mathbf{x}$ and $\mathbf{y}$ attain the minimum value
$f^\star$, the chord inequality forces every point between them to lie at or
below $f^\star$. Second, for a differentiable convex $f$ on an open set,
$\nabla f(\mathbf{x}) = \mathbf{0}$ immediately implies
$f(\mathbf{x}) = f^\star$, because the first-order condition with a zero
gradient reads $f(\mathbf{y}) \ge f(\mathbf{x})$ for all $\mathbf{y}$. Third,
a small gradient guarantees a small suboptimality gap: pointing the first-order
condition at a minimizer $\mathbf{x}^\star$ gives
$f(\mathbf{x}) - f^\star \le \nabla f(\mathbf{x})^\top(\mathbf{x} - \mathbf{x}^\star) \le \\|\nabla f(\mathbf{x})\\|\\,\\|\mathbf{x} - \mathbf{x}^\star\\|$.
Thus the stationarity result of [Descent Directions and Smoothness](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-gd-smoothness)—that
gradient descent with $\eta = 1/L$ drives the smallest gradient norm to
zero—upgrades for convex objectives into a guarantee on the *loss value*
itself, provided the iterates stay within a bounded distance of
$\mathbf{x}^\star$. In [Convergence Rates](#subsec_mdl-convergence-rates) we will prove
that they do, and pin down the exact rate.

Be aware of two things that plain convexity does *not* guarantee: a minimizer
need not be unique (a convex function can be flat along an entire segment), and
it need not even exist ($e^x$ approaches $0$ as $x \to -\infty$ without ever
attaining it). Strict convexity rules out multiple minimizers, and strong
convexity guarantees both existence and uniqueness.

**Proposition (uniqueness).** A strictly convex $f$ has at most one
minimizer. A continuous $\mu$-strongly convex $f$ on a nonempty closed convex
set $C$ with nonempty interior has exactly one.

**Proof.** Suppose $\mathbf{x} \neq \mathbf{y}$ were both global minimizers
with value $f^\star$. By the strict chord inequality at $\theta = \tfrac12$,
their midpoint would satisfy
$f\bigl(\tfrac{\mathbf{x} + \mathbf{y}}{2}\bigr) \lt  f^\star$, a contradiction.
Because strong convexity implies strict convexity, it remains only to prove
existence. We prove it for a differentiable $f$ on $C = \mathbb{R}^d$, which
covers the unconstrained losses in this book; the general case follows the same
steps using a subgradient of $f - \tfrac{\mu}{2}\\|\cdot\\|^2$ at an interior
point of $C$. Fix any starting point $\mathbf{x}\_0$. In
[Eq. 35.3.4](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#eq_mdl-opt-strong-convexity), the linear term is at least
$-\\|\nabla f(\mathbf{x}\_0)\\|\\,\\|\mathbf{y} - \mathbf{x}\_0\\|$, so
$f(\mathbf{y}) \gt  f(\mathbf{x}\_0)$ whenever
$\\|\mathbf{y} - \mathbf{x}\_0\\| \gt  2\\|\nabla f(\mathbf{x}\_0)\\|/\mu$. Hence the
sublevel set $\\{\mathbf{y} : f(\mathbf{y}) \le f(\mathbf{x}\_0)\\}$ is bounded,
and continuity of $f$ ensures that it is closed. Every continuous function on a
nonempty closed and bounded set attains its minimum, and the minimum over this
sublevel set is automatically the global minimum over $\mathbb{R}^d$.
$\blacksquare$

The technical hypotheses on $C$ and continuity merely exclude pathological
functions that jump upward at the boundary of their domain, which never occur
for the losses in this book. By contrast, the missing minimizer of $e^x$ shows
up in real machine learning: Exercise
[Existence of minimizers](#ex_mdl-convexity-minimizer-existence) traces it directly to logistic
regression on linearly separable data.

#### Convergence Rates <a id="subsec_mdl-convergence-rates" name="subsec_mdl-convergence-rates"></a>

Convexity tells us *where* gradient descent stops, but not *how fast* it gets
there—and on speed, plain convexity promises surprisingly little. Compare
$f(x) = x^2$ and $f(x) = x^4$: both are strictly convex with unique minimizer
$0$, yet only $x^2$ is strongly convex. Let us run the exact same
gradient-descent loop ($\eta = \tfrac18$, starting from $x\_0 = 1$) on both
functions for $10^4$ steps and watch how differently they behave.

<a id="mdl-convexity-strict-and-strong-convexity" name="mdl-convexity-strict-and-strong-convexity"></a>

```python
eta, steps = 1 / 8, 10_000
x2, x4 = np.ones(steps + 1), np.ones(steps + 1)  # iterates from x_0 = 1
for j in range(steps):                         # same start, same step
    x2[j + 1] = x2[j] - eta * 2 * x2[j]        # f(x) = x^2
    x4[j + 1] = x4[j] - eta * 4 * x4[j]**3     # f(x) = x^4
k = np.arange(1, steps + 1)
print('x^2: first k with x_k < 1e-6:', k[x2[1:] < 1e-6][0])
print('x^4: x_k * sqrt(k) at k = 1e2, 1e3, 1e4:',
      (x4[1:] * np.sqrt(k))[[99, 999, 9999]].round(3))
d2l.plot(k, [x4[1:]**4, x2[1:]**2], 'k', 'f(x_k)', xscale='log',
         yscale='log', ylim=(1e-12, 1), legend=['x^4', 'x^2'])
```

The contrast is dramatic. On $x^2$, every step multiplies the iterate by a
constant factor $1 - 2\eta = 0.75$, driving it below $10^{-6}$ in just $49$
steps; the loss drops off the bottom of the plot almost immediately. On $x^4$,
by contrast, each step multiplies $x\_k$ by $1 - 4\eta x\_k^2$, a contraction
factor that creeps closer and closer to $1$ as the iterate approaches the flat
valley at $0$. The printed products $x\_k\sqrt{k}$ settle near $1$, showing that
$x\_k$ decays only like $1/\sqrt{k}$ and still sits at $0.01$ after $10{,}000$
steps. On a log–log plot, the loss gap $x\_k^4$ therefore traces a straight line
of slope $-2$. Strict convexity rules out multiple minimizers, but it cannot
guarantee fast convergence; a geometric rate requires $\mu \gt  0$.

The next two propositions make this contrast completely general: every smooth
strongly convex function converges geometrically like $x^2$, whereas without
$\mu \gt  0$ we can guarantee only an $O(1/k)$ decay. Both proofs begin with the
**descent lemma** from [Descent Directions and Smoothness](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-gd-smoothness): for an $L$-smooth
function $f$ and the gradient step
$\mathbf{x}\_{k+1} = \mathbf{x}\_k - \tfrac1L\nabla f(\mathbf{x}\_k)$,

$$
f(\mathbf{x}\_{k+1}) \\;\le\\; f(\mathbf{x}\_k) - \frac{1}{2L}\\, \\|\nabla f(\mathbf{x}\_k)\\|^2.
$$

Each step reduces the objective by at least $\\|\nabla f(\mathbf{x}\_k)\\|^2/(2L)$.
On a general nonconvex function, that only proves the gradient shrinks to zero.
Convexity supplies the missing link between the gradient and the suboptimality
gap: whenever $f(\mathbf{x}\_k) - f^\star$ is still large, the gradient must be
large enough to keep making progress, so the iterates cannot stall far from the
optimum.

**Proposition (gradient descent on smooth convex functions).** Let $f$ be
convex and $L$-smooth with a minimizer $\mathbf{x}^\star$. Gradient descent
with $\eta = 1/L$ satisfies, for every $k \ge 1$,

$$
f(\mathbf{x}\_k) - f(\mathbf{x}^\star) \\;\le\\; \frac{L\\, \\|\mathbf{x}\_0 - \mathbf{x}^\star\\|^2}{2k}.
$$

<p align="right">(35.3.8)</p>

<a id="eq_mdl-opt-rate-convex" name="eq_mdl-opt-rate-convex"></a>

Thus the loss gap decays at least as fast as $1/k$, scaled by the smoothness
constant and the squared initial distance to the minimizer. To put numbers on
it, if $L = 1$ and $\\|\mathbf{x}\_0 - \mathbf{x}^\star\\| = 10$, the bound is
$50/k$, guaranteeing a gap below $10^{-2}$ within $5{,}000$ steps.

**Proof.** Combine the descent lemma with the first-order condition
[Eq. 35.3.3](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#eq_mdl-opt-first-order) evaluated at $\mathbf{x}\_k$ toward the optimum,
$f(\mathbf{x}\_k) - f(\mathbf{x}^\star) \le \nabla f(\mathbf{x}\_k)^\top(\mathbf{x}\_k - \mathbf{x}^\star)$:

$$
f(\mathbf{x}\_{k+1}) - f(\mathbf{x}^\star)
\\;\le\\; \nabla f(\mathbf{x}\_k)^\top (\mathbf{x}\_k - \mathbf{x}^\star) - \frac{1}{2L} \\|\nabla f(\mathbf{x}\_k)\\|^2.
$$

Now comes the clever step: complete the square so that the right side turns
into a difference of two squared distances to $\mathbf{x}^\star$,

$$
\begin{aligned}
\nabla f(\mathbf{x}\_k)^\top (\mathbf{x}\_k - \mathbf{x}^\star) &- \frac{1}{2L} \\|\nabla f(\mathbf{x}\_k)\\|^2 \\
&= \frac{L}{2} \left( \\|\mathbf{x}\_k - \mathbf{x}^\star\\|^2
{} - \left\\|\mathbf{x}\_k - \mathbf{x}^\star - \tfrac{1}{L}\nabla f(\mathbf{x}\_k)\right\\|^2 \right).
\end{aligned}
$$

Notice that the second norm is simply $\\|\mathbf{x}\_{k+1} - \mathbf{x}^\star\\|^2$.
Summing over $j = 0, \ldots, k - 1$, the right side telescopes cleanly:

$$
\begin{aligned}
\sum\_{j=0}^{k-1} \left( f(\mathbf{x}\_{j+1}) - f(\mathbf{x}^\star) \right)
&\le \frac{L}{2} \left( \\|\mathbf{x}\_0 - \mathbf{x}^\star\\|^2 - \\|\mathbf{x}\_k - \mathbf{x}^\star\\|^2 \right) \\
&\le \frac{L}{2}\\, \\|\mathbf{x}\_0 - \mathbf{x}^\star\\|^2.
\end{aligned}
$$

Because the descent lemma ensures that $f(\mathbf{x}\_j)$ never increases, the
final term $f(\mathbf{x}\_k) - f(\mathbf{x}^\star)$ is the smallest term in the
sum, so $k\left(f(\mathbf{x}\_k) - f(\mathbf{x}^\star)\right)$ is bounded by the
total sum. Dividing by $k$ gives [Eq. 35.3.8](#eq_mdl-opt-rate-convex). $\blacksquare$

Two features of this proof are worth noting. First, the dimension $d$ never
appears: a model with a billion weights and the same $L$ and initial distance
enjoys the exact same worst-case guarantee. Second, before summing, the
per-step inequality has a nonnegative left side
$f(\mathbf{x}\_{k+1}) - f^\star \ge 0$, which forces
$\\|\mathbf{x}\_{k+1} - \mathbf{x}^\star\\| \le \\|\mathbf{x}\_k - \mathbf{x}^\star\\|$:
every single step moves monotonically closer to every minimizer.

Adding strong convexity transforms this $1/k$ decay into a geometric rate.

**Proposition (linear rate under strong convexity).** Let $f$ be
$\mu$-strongly convex and $L$-smooth, with minimizer $\mathbf{x}^\star$.
Gradient descent with $\eta = 1/L$ satisfies

$$
f(\mathbf{x}\_k) - f(\mathbf{x}^\star)
\\;\le\\; \left(1 - \frac{\mu}{L}\right)^{k} \left( f(\mathbf{x}\_0) - f(\mathbf{x}^\star) \right).
$$

<p align="right">(35.3.9)</p>

<a id="eq_mdl-opt-rate-strong" name="eq_mdl-opt-rate-strong"></a>

In words, every iteration shaves off at least a fraction $\mu/L = 1/\kappa$ of
the remaining loss gap.

**Proof.** The proof splits into two short steps. First, strong convexity
bounds the squared gradient norm from below in terms of the suboptimality gap.
Minimize both sides of [Eq. 35.3.4](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#eq_mdl-opt-strong-convexity) over $\mathbf{y}$:
the left side attains its minimum $f(\mathbf{x}^\star)$, while the right side
is a simple quadratic in $\mathbf{y}$ minimized at
$\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$, where its value
is $f(\mathbf{x}) - \tfrac{1}{2\mu}\\|\nabla f(\mathbf{x})\\|^2$. Rearranging
gives

$$
\frac12\\, \\|\nabla f(\mathbf{x})\\|^2 \\;\ge\\; \mu \left( f(\mathbf{x}) - f(\mathbf{x}^\star) \right)
\qquad \textrm{for all } \mathbf{x}.
$$

<p align="right">(35.3.10)</p>

<a id="eq_mdl-opt-pl" name="eq_mdl-opt-pl"></a>

Second, substitute [Eq. 35.3.10](#eq_mdl-opt-pl) directly into the descent lemma:

$$
\begin{aligned}
f(\mathbf{x}\_{k+1}) - f(\mathbf{x}^\star)
&\le f(\mathbf{x}\_k) - f(\mathbf{x}^\star) - \frac{1}{2L} \\|\nabla f(\mathbf{x}\_k)\\|^2 \\
&\le \left(1 - \frac{\mu}{L}\right) \left( f(\mathbf{x}\_k) - f(\mathbf{x}^\star) \right).
\end{aligned}
$$

Applying this contraction $k$ times completes the proof. $\blacksquare$

Look closely at the second half of that proof: it never invoked convexity at
all, only the inequality [Eq. 35.3.10](#eq_mdl-opt-pl). We will return to that
surprising fact in [Beyond Convexity](#subsec_mdl-beyond-convexity). Notice also the
enormous speedup over the non-strongly-convex case: reaching relative accuracy
$\epsilon$ now takes roughly $\kappa \log(1/\epsilon)$ steps instead of
$O(1/\epsilon)$. On our running quadratic with $\kappa = 10^3$, gaining six
digits of accuracy, $(1 - 10^{-3})^k \le 10^{-6}$, takes about $13{,}800$ steps
by this bound.

How tight is [Eq. 35.3.9](#eq_mdl-opt-rate-strong) in practice? Let us measure it on
a least-squares problem whose Hessian $\mathbf{X}^\top\mathbf{X}$ has
eigenvalues $1$ and $10$ by construction ($\mu = 1$, $L = 10$, $\kappa = 10$).
We run gradient descent with $\eta = 1/L$ and track the actual per-step ratio
of successive loss gaps, $(f(\mathbf{w}\_{k+1}) - f^\star)/(f(\mathbf{w}\_k) - f^\star)$.

<a id="convexity-rate-check" name="convexity-rate-check"></a>

```python
rng = np.random.default_rng()
Q, _ = np.linalg.qr(rng.normal(size=(20, 2)))  # orthonormal columns
R, _ = np.linalg.qr(rng.normal(size=(2, 2)))   # random rotation
X = Q @ np.diag([1.0, np.sqrt(10.0)]) @ R      # X^T X has eigenvalues 1, 10
y = rng.normal(size=20)
f = lambda w: 0.5 * ((X @ w - y) ** 2).sum()
mu, L = np.linalg.eigvalsh(X.T @ X)[[0, -1]]
w_star = np.linalg.lstsq(X, y, rcond=None)[0]
w, gaps = np.zeros(2), [f(np.zeros(2)) - f(w_star)]
for _ in range(60):                            # gradient descent, eta = 1/L
    w = w - X.T @ (X @ w - y) / L
    gaps.append(f(w) - f(w_star))
r = np.array(gaps[1:]) / np.array(gaps[:-1])   # per-step contraction of f - f*
print(f'mu = {mu:.4f}, L = {L:.4f}: bound 1 - mu/L = {1 - mu / L:.4f},'
      f' its square {(1 - mu / L)**2:.4f}')
print('first three ratios:', r[:3].round(4), ' largest ratio:', r.max().round(4))
```

Our bound promises a contraction factor of $0.9$ per step, yet from the second
step onward the measured ratio is $0.81$—which is $(1 - \mu/L)^2$. (The very
first ratio depends on the random starting direction and varies from run to
run.) Viewing the update in the eigenvector coordinates of
$\mathbf{X}^\top\mathbf{X}$ explains what happened. With $\eta = 1/L$, the
first step multiplies the stiff eigen-component of
$\mathbf{w} - \mathbf{w}^\star$ by $1 - L/L = 0$, wiping it out completely. In
two dimensions, only the slow component remains; its distance to
$\mathbf{w}^\star$ shrinks by $1 - \mu/L$ per step, so the loss gap—which is
quadratic in that distance—shrinks by $(1 - \mu/L)^2$. In higher dimensions,
the ratio climbs toward $(1 - \mu/L)^2$ as the faster eigen-components decay.

Our short proof gave away a square in the contraction factor. A sharper
analysis shows that gradient descent with $\eta = 1/L$ in fact contracts
$f - f^\star$ by $(1 - \mu/L)^2$ per step on *every* $L$-smooth $\mu$-strongly
convex function (Taylor et al., 2018), with quadratics
achieving equality; Exercise [Contraction of the distance](#ex_mdl-convexity-distance-contraction)
proves the closely related bound $\kappa(1 - \mu/L)^{2k}$. Returning to our
$\kappa = 10^3$ running quadratic, six digits of accuracy in the loss gap
(three digits in the distance to the minimizer) cost roughly $13{,}800$ steps
by our simple bound, about $6{,}900$ steps at the true $(1 - \mu/L)^2$ rate,
and half as many, $3{,}454$ steps, at the optimal fixed step
$\eta = 2/(\mu + L)$. This is half of the $6{,}908$ steps that
[Section 35.1](32_chapter_mdl-optimization-01-notation.md#sec_mdl-gradient-based-optimization) counted at the same step for six
digits in the distance. One factor of two came from the looseness of our
proof, and the second from doubling the step size.

### Recognizing Convexity <a id="subsec_mdl-recognizing-convexity" name="subsec_mdl-recognizing-convexity"></a>

Global optimality and clean convergence rates are useful only if we can tell
whether a given loss function is convex in the first place. Computing Hessians
by hand quickly becomes tedious (and fails altogether at kinks), so in practice we
rarely check convexity from scratch. Instead, we recognize convex objectives by
assembling them from simple convex building blocks.

#### A Calculus of Convex Functions <a id="a-calculus-of-convex-functions" name="a-calculus-of-convex-functions"></a>

Four elementary operations preserve convexity, and almost every convex loss in
machine learning is built from basic convex atoms using just these four rules.

1. **Nonnegative weighted sums.** If $f\_1, \ldots, f\_m$ are convex and
   $w\_i \ge 0$, then $\sum\_i w\_i f\_i$ is convex: simply multiply the chord
   inequality for each $f\_i$ by $w\_i$ and add. In particular, averaging a
   convex per-example loss over a training set always yields a convex
   objective.
2. **Affine pre-composition.** If $f$ is convex, then so is
   $\mathbf{x} \mapsto f(\mathbf{A}\mathbf{x} + \mathbf{b})$: an affine map
   carries the line segment between $\mathbf{x}$ and $\mathbf{y}$ onto the
   segment between their images with the exact same weight $\theta$, so the
   chord inequality transfers directly. As a result, any loss that is convex
   in a model's *predictions* is automatically convex in the *weights of a
   linear model* producing those predictions.
3. **Pointwise maximum and supremum.** If every $f\_i$ is convex, then so is
   $\max\_i f\_i$. The quickest proof uses epigraphs: the epigraph of a pointwise
   maximum is the intersection of the individual epigraphs, and intersections of
   convex sets are convex. Consequently, the upper envelope of any collection
   of affine functions is convex, no matter how large the collection.
4. **Monotone composition.** If $g$ is convex and $h$ is both convex *and
   nondecreasing*, then the composition $h \circ g$ is convex. Two lines
   prove it:

   $\displaystyle h\bigl(g(\theta\mathbf{x} + (1-\theta)\mathbf{y})\bigr) \\;\le\\; h\bigl(\theta g(\mathbf{x}) + (1-\theta) g(\mathbf{y})\bigr) \\;\le\\; \theta\\, h(g(\mathbf{x})) + (1-\theta)\\, h(g(\mathbf{y})),$

   where the first inequality uses convexity of $g$ together with monotonicity
   of $h$, and the second uses convexity of $h$. Do not forget the monotonicity
   requirement on $h$: $h(t) = t^2$ is convex but not nondecreasing, and
   composing it with the convex function $g(x) = x^2 - 1$ produces the
   nonconvex double well $(x^2 - 1)^2$ (which becomes $\phi$ after adding
   $x/2$).

These four rules certify nearly all the standard convex losses in one sweep.
The hinge loss $\max(0, 1 - y\\,\mathbf{w}^\top\mathbf{x})$ is the maximum of
two affine functions of $\mathbf{w}$ (rules 3 and 2). The $\ell\_1$ norm
$\\|\mathbf{w}\\|\_1 = \sum\_i \max(w\_i, -w\_i)$ is a sum of maxima of affine
functions (rules 1, 3, and 2). The logistic loss
$\log(1 + e^{-y\\,\mathbf{w}^\top\mathbf{x}})$ starts from the scalar function
$t \mapsto \log(1 + e^t)$—convex because its second derivative
$e^t/(1 + e^t)^2$ is strictly positive—pre-composed with an affine map (rule 2)
and summed over training examples (rule 1). Adding the ridge penalty
$\tfrac{\lambda}{2}\\|\mathbf{w}\\|^2$ to any of these produces a strongly convex
objective. Notice, however, that convexity does not automatically upgrade to
strong convexity under rule 3: $\max(x^2, 1 - x)$ is convex, yet it equals the
flat affine line $1 - x$ across the entire interval $(-1.618, 0.618)$ between
the two roots of $x^2 = 1 - x$, so it is not strongly convex.

Notice what is conspicuously absent from our list: composition with an inner
map that is neither affine nor convex. A two-layer neural network
$\mathbf{W}\_2\\,\mathrm{relu}(\mathbf{W}\_1\mathbf{x})$ is precisely such a
composition in its weights, which is the exact point where convexity breaks
down ([Beyond Convexity](#subsec_mdl-beyond-convexity)).

#### Log-Sum-Exp and the Softmax Covariance <a id="log-sum-exp-and-the-softmax-covariance" name="log-sum-exp-and-the-softmax-covariance"></a>

One fundamental loss sits just outside the four rules above: the log-sum-exp
function $\mathrm{lse}(\mathbf{x}) = \log \sum\_{i=1}^d e^{x\_i}$ at the heart of
every softmax cross-entropy loss. Geometrically, $\mathrm{lse}(\mathbf{x})$ is
a smooth upper approximation to $\max\_i x\_i$ that never overshoots it by more
than $\log d$. Rather than force it into the composition rules, we can certify
its convexity directly through its Hessian—which turns out to have a
remarkably clean probabilistic interpretation.

**Proposition (log-sum-exp is convex).** The Hessian of $\mathrm{lse}$ at
$\mathbf{x}$ is

$$
\nabla^2 \mathrm{lse}(\mathbf{x}) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top,
\qquad \mathbf{s} = \mathrm{softmax}(\mathbf{x}),
$$

<p align="right">(35.3.11)</p>

<a id="eq_mdl-opt-lse-hessian" name="eq_mdl-opt-lse-hessian"></a>

which is the covariance matrix of the one-hot encoding of a class drawn from
$\mathbf{s}$. Since every covariance matrix is PSD, $\mathrm{lse}$ is convex.

**Proof.** Differentiating once gives
$\partial\\, \mathrm{lse} / \partial x\_i = e^{x\_i} / \sum\_k e^{x\_k} = s\_i$, so
the gradient of $\mathrm{lse}$ is simply the softmax vector $\mathbf{s}$.
Differentiating $s\_i = e^{x\_i}/\sum\_k e^{x\_k}$ a second time by the quotient
rule yields

$$
\frac{\partial s\_i}{\partial x\_j}
= \frac{\delta\_{ij}\\, e^{x\_i}}{\sum\_k e^{x\_k}} - \frac{e^{x\_i}\\, e^{x\_j}}{\left(\sum\_k e^{x\_k}\right)^2}
= s\_i\\,(\delta\_{ij} - s\_j),
$$

which is the $(i, j)$ entry of $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$
(the same softmax Jacobian derived in [Section 34.4](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus)). Now
let $Y$ be a random class index drawn with probabilities $P(Y = i) = s\_i$, and
let $\mathbf{e}\_Y$ be its one-hot vector. Then $\mathbb{E}[\mathbf{e}\_Y] = \mathbf{s}$
and $\mathbb{E}[\mathbf{e}\_Y \mathbf{e}\_Y^\top] = \mathrm{diag}(\mathbf{s})$,
so the Hessian is literally
$\textrm{Cov}(\mathbf{e}\_Y) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$.
Every covariance matrix is PSD; explicitly, for any direction $\mathbf{v}$,

$$
\mathbf{v}^\top \nabla^2 \mathrm{lse}(\mathbf{x})\\, \mathbf{v}
= \sum\_i s\_i v\_i^2 - \left(\sum\_i s\_i v\_i\right)^2
= \mathbb{E}\left[v\_Y^2\right] - \left(\mathbb{E}[v\_Y]\right)^2
= \textrm{Var}(v\_Y) \\;\ge\\; 0. \\;\blacksquare
$$

In other words, the curvature of log-sum-exp along a direction $\mathbf{v}$ is
nothing more than the variance of the coordinate $v\_Y$ under the softmax
distribution.

Three practical consequences follow immediately from this formula. First, the
cross-entropy loss as a function of the logits,
$\ell(\mathbf{z}) = \mathrm{lse}(\mathbf{z}) - z\_y$ for true class $y$, is
log-sum-exp minus a linear term, hence convex. Second, softmax regression
([Section 3.1](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax)) feeds affine logits $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$
into $\ell(\mathbf{z})$, so by rule 2 the loss is convex in the weights:
training a linear classifier on fixed features is always a convex problem.
Third, the variance formula immediately predicts a *zero* eigenvalue along the
all-ones vector $\mathbf{1}$, because $\textrm{Var}(v\_Y) = 0$ whenever all
entries $v\_i$ are equal. That flat direction reflects the shift invariance
$\mathrm{lse}(\mathbf{x} + c\mathbf{1}) = \mathrm{lse}(\mathbf{x}) + c$ that
makes the numerically stable softmax possible. The very same Jacobian
$\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ also governs the
backward pass of every attention head, whose attention weights are a softmax of
query–key scores ([Section 10.2](16_chapter_attention-01-queries-keys-and-values.md#sec_attention-scoring-functions)).

How large can the curvature of log-sum-exp get? As Exercise
[Smoothing the maximum](#ex_mdl-convexity-smoothing-maximum) proves, no eigenvalue of its
Hessian ever exceeds $\tfrac12$, regardless of the logits, so $\tfrac12$ is a
global smoothness constant. Where is that ceiling approached, and how curved is
the loss at typical logits? Below, we draw $10{,}000$ random six-class logit
vectors, rescale them by a temperature multiplier $c$, and report both the
largest Hessian eigenvalue across all draws and the median.

<a id="convexity-lse-hessian" name="convexity-lse-hessian"></a>

```python
z = rng.normal(size=(10_000, 6))               # 10,000 draws of six logits
print('  c   largest eigenvalue   median')
for c in (0.1, 1.0, 3.0, 10.0, 30.0):
    s = np.exp(c * z - (c * z).max(axis=1, keepdims=True))
    s /= s.sum(axis=1, keepdims=True)          # softmax of each row
    hess = s[:, :, None] * np.eye(6) - s[:, :, None] * s[:, None, :]
    top = np.linalg.eigvalsh(hess)[:, -1]      # largest eigenvalue per draw
    print(f'{c:5.1f}  {top.max():14.4f}  {np.median(top):12.4f}')
```

As predicted, the largest eigenvalue never exceeds $\tfrac12$, confirming that
softmax cross-entropy is $\tfrac12$-smooth in the logits at every temperature.
When the logits are small ($c = 0.1$), the softmax is nearly uniform across the
six classes and the curvature hovers just above $\tfrac16$. At moderate scales,
the typical curvature peaks with a median near $0.3$. Push $c$ larger, however,
and a split emerges: a typical draw becomes sharply confident (nearly
one-hot), so its median curvature collapses toward zero—the loss is almost
completely flat around a confident prediction. Meanwhile, the *maximum* over
the $10{,}000$ draws climbs toward $\tfrac12$, coming from the rare draws where
the top two logits nearly tie and the softmax splits its probability evenly
between two classes.

### Beyond Convexity <a id="subsec_mdl-beyond-convexity" name="subsec_mdl-beyond-convexity"></a>

Deep neural networks do not have convex loss landscapes. In this final
subsection we show why with just two scalar weights, identify the weaker
condition that preserves gradient descent's linear convergence rate without
convexity, and ask how an optimizer chooses a single solution when infinitely
many global minimizers exist.

#### Nonconvex Networks <a id="nonconvex-networks" name="nonconvex-networks"></a>

Consider $f(a, b) = (ab - 1)^2$: a linear model with two scalar weights stacked
in sequence under a squared loss—the simplest possible "deep" network. As
Figure: The two-weight model $(ab-1)^2$ shows, its global minimizers form the
hyperbola $\\{ab = 1\\}$. We proved in [Consequences of Convexity](#subsec_mdl-why-convexity-matters)
that the minimizer set of any convex function must be convex, yet a hyperbola
is manifestly not convex: the midpoint of the two minimizers $(1, 1)$ and
$(-1, -1)$ is the origin $(0, 0)$, where $f(0, 0) = 1$ sits well above the
minimum value $0$. The origin is a stationary point, not a minimum—its Hessian
$\nabla^2 f(0, 0)$ has eigenvalues $\pm 2$, making it a saddle point.

![The two-weight model $(ab-1)^2$. Its minimizers form the hyperbola $ab=1$, which is not convex: the midpoint of $(1,1)$ and $(-1,-1)$ is the origin, where $f=1$ and the Hessian has eigenvalues $\pm2$.](img/mdl-opt-factored-model.svg)

<a id="fig_mdl-opt-factored-model" name="fig_mdl-opt-factored-model"></a>

Real neural networks lose convexity for a closely related structural reason.
Permuting the hidden units of any layer—together with their incoming and
outgoing weights—leaves the network's input–output function unchanged, so every
minimizer automatically comes with a huge number of symmetric copies scattered
across parameter space. Generically these copies are distinct, and averaging
two of them alters the function and raises the loss, just as averaging $(1, 1)$
and $(-1, -1)$ landed on the saddle at the origin. A minimizer set that
contains distinct points without containing their midpoints cannot belong to a
convex objective.

Even a tiny network with two ReLU units already exhibits this failure. The
parameter vector $(w\_1, v\_1, w\_2, v\_2) = (1, 1, -1, 1)$ in
$v\_1\\,\mathrm{relu}(w\_1 x) + v\_2\\,\mathrm{relu}(w\_2 x)$ computes $|x|$, and
swapping the two units computes $|x|$ identically. Yet averaging the two
parameter vectors cancels the input weights to zero and collapses the network
to the zero function.

#### The Polyak–Łojasiewicz Condition <a id="subsec_mdl-pl-condition" name="subsec_mdl-pl-condition"></a>

Remember how our proof of the linear convergence rate under strong convexity
worked? It used convexity *only* in the first step, to derive
[Eq. 35.3.10](#eq_mdl-opt-pl); the second step never touched convexity at all. That
intermediate inequality has a name of its own. A function $f$ with infimum
$f^\star$ satisfies the **Polyak–Łojasiewicz (PL) inequality** with constant
$\mu \gt  0$ if
$\tfrac12\\|\nabla f(\mathbf{x})\\|^2 \ge \mu\\,(f(\mathbf{x}) - f^\star)$ for
all $\mathbf{x}$, a condition introduced independently by Polyak and
Łojasiewicz in 1963 (Polyak, 1963; Lojasiewicz, 1963). Intuitively, it says
that the gradient is allowed to be small only where the loss is already close
to optimal.

**Proposition (linear rate under PL).** Let $f$ be $L$-smooth, bounded
below with $f^\star = \inf f$, and satisfy the PL inequality with constant
$\mu$. Then gradient descent with $\eta = 1/L$ satisfies
$f(\mathbf{x}\_k) - f^\star \le (1 - \mu/L)^k\\,(f(\mathbf{x}\_0) - f^\star)$.

**Proof.** Repeat the second half of the strong-convexity proof verbatim:
combining the descent lemma with the PL inequality yields
$f(\mathbf{x}\_{k+1}) - f^\star \le (1 - \mu/L)(f(\mathbf{x}\_k) - f^\star)$
(Karimi et al., 2016), and iterating $k$ times finishes the proof.
$\blacksquare$

What makes the PL condition so appealing is how much nonconvexity it tolerates.
A PL function can have multiple minimizers, flat manifolds of minimizers, and
regions of negative curvature. Two things, however, are non-negotiable: every
stationary point must be a global minimizer (since
$\nabla f(\mathbf{x}) = \mathbf{0}$ forces $f(\mathbf{x}) = f^\star$), *and*
$f - f^\star$ must grow at least quadratically away from the minimizer set.
The quartic $x^4$ shows why the second requirement matters: it has only one
stationary point, its global minimum, yet it fails PL because
$\tfrac12 f'(x)^2 = 8x^6$ cannot stay above $\mu x^4$ as $x \to 0$ for any
$\mu \gt  0$. That failure is precisely why gradient descent crawled on $x^4$ in
[Convergence Rates](#subsec_mdl-convergence-rates). In short, strong convexity implies PL
(as we proved earlier), but the converse is false.

The classic example of a nonconvex PL function is
$f(x) = x^2 + 3\sin^2 x$, whose second derivative $2 + 6\cos 2x$ dips all the
way to $-4$ and peaks at $L = 8$. Let us estimate its PL constant numerically
on $[-5, 5]$ and run gradient descent from $x\_0 = 4.5$ using step size
$\eta = \tfrac1{16} = 1/(2L)$. (We choose $1/(2L)$ rather than $1/L$ because at
$\eta = 1/L$ the local contraction factor $1 - f''(0)\\,\eta$ vanishes at the
origin, hiding the asymptotic rate.) At $\eta = 1/(2L)$, the quadratic ceiling
guarantees a per-step decrease of $\tfrac{3}{8L} f'(x\_k)^2$, which the PL
inequality turns into the contraction factor $1 - \tfrac{3\mu}{4L}$.

<a id="convexity-pl-rate" name="convexity-pl-rate"></a>

```python
f_pl = lambda x: x**2 + 3 * np.sin(x)**2       # nonconvex; f* = 0 at x = 0
df_pl = lambda x: 2 * x + 3 * np.sin(2 * x)
xs = np.linspace(-5, 5, 100001)
xs = xs[np.abs(xs) > 1e-3]                     # avoid 0/0 at the minimizer
mu = (0.5 * df_pl(xs)**2 / f_pl(xs)).min()
print(f'PL constant on [-5, 5]: mu = {mu:.4f}')
print(f"min f'' = {(2 + 6 * np.cos(2 * xs)).min():.2f}  (f is not convex)")
path = [4.5]
for _ in range(80):                            # gradient descent, eta = 1/16
    path.append(path[-1] - df_pl(path[-1]) / 16.0)
path = np.array(path)
ratios = f_pl(path[1:]) / f_pl(path[:-1])      # per-step contraction of f - f*
j = ratios.argmax()
print(f'guaranteed {1 - 3 * mu / 32:.4f}; largest ratio {ratios[j]:.4f}'
      f' from x = {path[j]:.2f}; last ratio {ratios[-1]:.4f}')
```

The PL constant on $[-5, 5]$ is $\mu \approx 0.1755$, and the minimum of
$f''$ is $-4$: the function is nonconvex yet PL. The window suffices,
because outside it the ratio $\tfrac12 f'(x)^2 / f(x)$ stays well above this
value and tends to $2$ as $|x| \to \infty$; Exercise
[The PL condition beyond convexity](#ex_mdl-convexity-show-that-polyak-ojasiewicz) proves the bound.

With this $\mu$ the guaranteed factor is about $0.98$ per step. The largest
measured ratio, about $0.978$, comes from $x \approx 2.2$, where
$\tfrac12 f'(x)^2/f(x)$ attains its minimum $\mu$, so there the guarantee is
nearly tight. Near the minimizer the ratio settles at $0.25$. That limit
comes from the local quadratic: near $0$, $f \approx \tfrac12 f''(0)\\,x^2$
with $f''(0) = 8$, each step multiplies $x$ by $1 - 8/16 = \tfrac12$, and
the gap, quadratic in $x$, by $\tfrac14$.

PL can also hold on part of the space. For $(ab - 1)^2$ the gradient
satisfies $\tfrac12\\|\nabla f\\|^2 = 2(a^2 + b^2) f$, so PL holds with
constant $2r^2$ on the region $\\{a^2 + b^2 \ge r^2\\}$ and with no constant
near the saddle at the origin. Analyses of wide networks
establish such local PL inequalities near interpolating solutions
(Liu et al., 2022), which gives a rate for the training loss and
says nothing about generalization.

#### Implicit Bias <a id="implicit-bias" name="implicit-bias"></a>

When a loss has many global minimizers, convex or not, the optimizer decides
which one it reaches: it has an **implicit bias**. For deep learning this is
not a curiosity. A network with more weights than training examples can fit
its data in many ways, all with the same training loss and with different
predictions elsewhere, so the choice among them decides how the model
generalizes. The simplest case is underdetermined least squares, with fewer
examples than weights and $\mathbf{X}$ of full row rank. Every gradient
$\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ lies in the row space
of $\mathbf{X}$, so iterates started from $\mathbf{w}\_0 = \mathbf{0}$ never
leave it. The limit is therefore the one interpolant in the row space, the
*minimum-norm* interpolant that the pseudoinverse computes (Exercise
[Ridgeless limit and gradient descent](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#ex_mdl-svd-low-rank-ridgeless-gradient-descent) of
[Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank)). For logistic regression on separable data
the loss has no minimizer at all, yet the direction of the iterates
converges to the maximum-margin separator, the solution of the hard-margin
support vector machine (Soudry et al., 2018) (Exercise
[Max-margin bias of gradient descent](#ex_mdl-convexity-max-margin-bias)). Which minimizer is selected
depends on the model, the loss, the start, and the update rule. A fixed
diagonal preconditioner $\mathbf{D}$, for instance, leads to the interpolant
that minimizes $\mathbf{w}^\top\mathbf{D}^{-1}\mathbf{w}$ instead of
$\\|\mathbf{w}\\|^2$ (Exercise
[Implicit bias and the optimizer](#ex_mdl-convexity-implicit-bias-verified)), so the per-coordinate
steps of Adam ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)) need not select the solution that
gradient descent selects.

Every result of this section assumes the exact gradient and weights free to
range over all of $\mathbb{R}^d$. Training uses minibatch gradients that are
right only on average ([Section 35.4](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#sec_mdl-stochastic-gradient-methods)), and a
weight vector confined to a ball, a simplex, or a half-space needs the
projections and multipliers of
[Section 35.6](32_chapter_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality).

### Summary <a id="summary-3" name="summary-3"></a>

A convex function lies below its chords. For differentiable functions this
is equivalent to lying above every tangent, and for twice-differentiable
functions to a PSD Hessian; at a corner a subgradient takes the place of the
gradient. Because one gradient bounds the function everywhere, a stationary
point is a global minimizer, and the descent lemma turns into global rates
for gradient descent: $L\\|\mathbf{x}\_0 - \mathbf{x}^\star\\|^2/(2k)$ for
smooth convex $f$, and a factor $1 - \mu/L$ per step with strong convexity,
hence about $\kappa\log(1/\epsilon)$ steps. Jensen's inequality is the chord
inequality for expectations and gives $D\_{\textrm{KL}} \ge 0$. Four closure
rules certify the hinge, $\ell\_1$, and logistic losses; log-sum-exp, and
with it the softmax cross-entropy, is convex because its Hessian is a
covariance. Network losses are generically nonconvex. Where a PL inequality
holds, the linear rate survives without convexity, and among many minimizers
the optimizer's dynamics pick one.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_mdl-convexity-compute-full-subdifferential-f" name="ex_mdl-convexity-compute-full-subdifferential-f"></a>**Subdifferentials of norms and maxima.** Compute each subdifferential
   from the definition [Eq. 35.3.5](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#eq_mdl-opt-subgradient).
    1. Compute $\partial \\|\mathbf{x}\\|\_2$ at every
       $\mathbf{x} \in \mathbb{R}^d$, including $\mathbf{x} = \mathbf{0}$.
    1. Let $f(\mathbf{x}) = \max\_i x\_i$, and let
       $\mathcal{A}(\mathbf{x}) = \\{i : x\_i = f(\mathbf{x})\\}$ be its set of
       active coordinates. Show that $\partial f(\mathbf{x})$ is the convex
       hull of $\\{\mathbf{e}\_i : i \in \mathcal{A}(\mathbf{x})\\}$.
       Backpropagation through max pooling passes the incoming gradient to a
       single maximal input, so it uses one vertex $\mathbf{e}\_i$ of this
       hull. Suppose that two or more inputs tie. Show that a small step
       along $-\mathbf{e}\_i$ does not decrease $f$. For which
       $\mathbf{g} \in \partial f(\mathbf{x})$ is $-\mathbf{g}$ a descent
       direction, and which of them makes the directional derivative of $f$
       along $-\mathbf{g}/\\|\mathbf{g}\\|$ most negative?
    1. Use (a) and the optimality criterion $\mathbf{0} \in \partial(\cdot)$
       to minimize
       $\lambda\\|\mathbf{w}\\|\_2 + \tfrac12\\|\mathbf{w} - \mathbf{z}\\|^2$ over
       $\mathbf{w} \in \mathbb{R}^d$, which gives the proximal operator of
       $\lambda\\|\cdot\\|\_2$. Compare the zero pattern of the solution with
       that of coordinatewise soft-thresholding,
       $w\_i = \mathrm{sign}(z\_i)\max(|z\_i| - \lambda, 0)$. What does this
       penalty do when $\mathbf{w}$ collects the outgoing weights of one
       hidden unit?

1. <a id="ex_mdl-convexity-prove-jensen-s-finite" name="ex_mdl-convexity-prove-jensen-s-finite"></a>**Convex combinations and Jensen's inequality.** Write
   $\sum\_{i=1}^N \theta\_i \mathbf{x}\_i$ with $\theta\_i \ge 0$ and
   $\sum\_i \theta\_i = 1$ for a convex combination of $N$ points.
    1. Show by induction on $N$ that a convex set $C$ contains every convex
       combination of points of $C$. This is the inclusion that completes
       the description of the convex hull in [Convex Sets](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-convex-sets).
    1. Apply (a) to the epigraph of a convex function $f$ to derive the
       finite form [Eq. 35.3.6](#eq_mdl-opt-jensen-finite) of Jensen's
       inequality.
    1. Let $f$ be twice differentiable with $\alpha \le f'' \le \beta$ on an
       interval that contains the values of a random variable $Z$ with mean
       $m$ and variance $s^2$. Show that the Jensen gap
       $\mathbb{E}[f(Z)] - f(m)$ lies between $\alpha s^2/2$ and
       $\beta s^2/2$. Check the bounds on the two-point example of the text,
       $Z \in \\{0, 2\\}$ with $f(x) = x^2$, where $\alpha = \beta = 2$. Then
       apply the result to $f = -\log$ to bound
       $\log \mathbb{E}[Z] - \mathbb{E}[\log Z]$ for $Z$ with values in
       $[a, b] \subset (0, \infty)$.

1. <a id="ex_mdl-convexity-minimizer-existence" name="ex_mdl-convexity-minimizer-existence"></a>**Existence of minimizers.** Let
   $\ell(\mathbf{w}) = \sum\_i \log\bigl(1 + e^{-y\_i \mathbf{w}^\top \mathbf{x}\_i}\bigr)$
   be the logistic loss of labels $y\_i \in \\{\pm 1\\}$, and let $\mathbf{X}$
   be the matrix with rows $\mathbf{x}\_i^\top$. The uniqueness proposition of
   [Consequences of Convexity](#subsec_mdl-why-convexity-matters) states that a strictly convex
   function has at most one minimizer, and that a continuous, strongly
   convex function on a nonempty closed convex set with nonempty interior
   has exactly one.
    1. Suppose that some $\mathbf{w}$ satisfies
       $y\_i \mathbf{w}^\top \mathbf{x}\_i \gt  0$ for every $i$, that is, the
       data are linearly separable by a hyperplane through the origin. Show
       that $\inf\_{\mathbf{w}} \ell(\mathbf{w}) = 0$ and that $\ell$ has no
       minimizer.
    1. Show that $\ell$ is strictly convex whenever $\mathbf{X}$ has full
       column rank. Why does this not contradict (a)?
    1. Show that $\ell(\mathbf{w}) + \tfrac{\lambda}{2}\\|\mathbf{w}\\|^2$ has
       exactly one minimizer for every $\lambda \gt  0$ and every dataset.
       Which hypothesis of the uniqueness proposition does the penalty
       supply?

1. <a id="ex_mdl-convexity-show-that-polyak-ojasiewicz" name="ex_mdl-convexity-show-that-polyak-ojasiewicz"></a>**The PL condition beyond convexity.** The cell that studies
   $f(x) = x^2 + 3\sin^2 x$ measures its PL constant $\mu \approx 0.1755$ on
   the window $[-5, 5]$.
    1. Bound $|f'(x)|$ from below and $f(x)$ from above for $|x| \ge 5$.
       Conclude that the PL inequality [Eq. 35.3.10](#eq_mdl-opt-pl) holds on all
       of $\mathbb{R}$ with the constant measured on the window.
    1. Let $\mathbf{X} \in \mathbb{R}^{n \times d}$ with $n \lt  d$ have full
       row rank, and let
       $f(\mathbf{w}) = \tfrac12\\|\mathbf{X}\mathbf{w} - \mathbf{y}\\|^2$.
       Show that $f$ is not strongly convex and has infinitely many
       minimizers, but satisfies the PL inequality with
       $\mu = \lambda\_{\min}(\mathbf{X}\mathbf{X}^\top)$, the smallest
       eigenvalue of $\mathbf{X}\mathbf{X}^\top$. Which linear rate does
       gradient descent with $\eta = 1/L$ then achieve, and how is $L$
       related to $\mathbf{X}\mathbf{X}^\top$?

1. <a id="ex_mdl-convexity-distance-contraction" name="ex_mdl-convexity-distance-contraction"></a>[code] **Contraction of the distance.** ● The rate
   [Eq. 35.3.9](#eq_mdl-opt-rate-strong) guarantees the per-step factor
   $1 - \mu/L$ for $f - f^\star$, but the rate-check cell measures
   $(1 - \mu/L)^2$. Let $f$ be twice continuously differentiable with
   $\mu \mathbf{I} \preceq \nabla^2 f \preceq L \mathbf{I}$, and let
   $\mathbf{x}\_{k+1} = \mathbf{x}\_k - \eta \nabla f(\mathbf{x}\_k)$. Two facts
   from [Section 35.1](32_chapter_mdl-optimization-01-notation.md#sec_mdl-gradient-based-optimization) are used: the
   quadratic ceiling
   $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\\|\mathbf{y} - \mathbf{x}\\|^2$
   and the step
   $\eta^\star = 2/(\mu + L)$, the best
   fixed step on a quadratic.
    1. Write
       $\nabla f(\mathbf{x}\_k) = \bar{\mathbf{H}}\_k (\mathbf{x}\_k - \mathbf{x}^\star)$
       with
       $\bar{\mathbf{H}}\_k = \int\_0^1 \nabla^2 f\bigl(\mathbf{x}^\star + s(\mathbf{x}\_k - \mathbf{x}^\star)\bigr)\\,ds$.
       Show that

       $\displaystyle \\|\mathbf{x}\_{k+1} - \mathbf{x}^\star\\| \le \max\bigl(|1 - \eta\mu|,\\, |1 - \eta L|\bigr)\\, \\|\mathbf{x}\_k - \mathbf{x}^\star\\|.$

    1. Set $\eta = 1/L$ and $\kappa = L/\mu$. Combine (a) with the lower
       bound [Eq. 35.3.4](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#eq_mdl-opt-strong-convexity) and the quadratic
       ceiling, both taken at $\mathbf{x}^\star$, to show that
       $f(\mathbf{x}\_k) - f^\star \le \kappa\\,(1 - \mu/L)^{2k}\\,(f(\mathbf{x}\_0) - f^\star)$.
       From which $k$ on is this bound stronger than
       [Eq. 35.3.9](#eq_mdl-opt-rate-strong)?
    1. Predict the per-step contraction of $f - f^\star$ on the
       $\kappa = 10$ design of the rate-check cell at $\eta^\star = 2/11$.
       (Hint: both eigen-components are multiplied by numbers of absolute
       value $9/11$.) Verify the prediction by changing the step in that
       cell, and explain why, unlike at $\eta = 1/L$, the first ratio is no
       longer special.

1. <a id="ex_mdl-convexity-smoothing-maximum" name="ex_mdl-convexity-smoothing-maximum"></a>**Smoothing the maximum.** ● A maximum of affine functions, the shape of
   hinge-type and worst-case objectives, has a kink wherever two of its
   pieces tie. For a temperature $\tau \gt  0$, let
   $\mathrm{lse}\_\tau(\mathbf{z}) = \tau\\, \mathrm{lse}(\mathbf{z}/\tau)$ for
   $\mathbf{z} \in \mathbb{R}^m$. This smoothing technique is due to
   Nesterov (2005).
    1. Show that
       $\max\_j z\_j \le \mathrm{lse}(\mathbf{z}) \le \max\_j z\_j + \log m$,
       and conclude that
       $\max\_j z\_j \le \mathrm{lse}\_\tau(\mathbf{z}) \le \max\_j z\_j + \tau\log m$.
    1. Use [Eq. 35.3.11](#eq_mdl-opt-lse-hessian) to show that the largest
       eigenvalue of $\nabla^2 \mathrm{lse}\_\tau(\mathbf{z})$ is at most
       $1/(2\tau)$, by bounding $\textrm{Var}(v\_Y)$ by
       $\mathbb{E}[(v\_Y - c)^2]$ for a well-chosen constant $c$. Is the
       bound attained?
    1. Let $F(\mathbf{w}) = \max\_j (\mathbf{A}\mathbf{w} + \mathbf{r})\_j$ and
       $F\_\tau(\mathbf{w}) = \mathrm{lse}\_\tau(\mathbf{A}\mathbf{w} + \mathbf{r})$,
       and assume that $F\_\tau$ has a minimizer within distance $R$ of
       $\mathbf{w}\_0$. Show with (b) that $F\_\tau$ is $L$-smooth for
       $L = \\|\mathbf{A}\\|\_2^2/(2\tau)$, and that $k$ steps of gradient
       descent on $F\_\tau$ with $\eta = 1/L$ give

       $\displaystyle F(\mathbf{w}\_k) - \min F \le \tau \log m + \frac{\\|\mathbf{A}\\|\_2^2 R^2}{4\tau k}.$

       Choose $\tau$ to minimize this bound, and give the number of steps
       that guarantees accuracy $\epsilon$. How does the count change when
       an accelerated method with error $O(LR^2/k^2)$ replaces gradient
       descent?

1. <a id="ex_mdl-convexity-implicit-bias-verified" name="ex_mdl-convexity-implicit-bias-verified"></a>[code] **Implicit bias and the optimizer.** ● Exercise
   [Ridgeless limit and gradient descent](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#ex_mdl-svd-low-rank-ridgeless-gradient-descent) of
   [Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank) shows on paper that gradient descent on
   $\tfrac12\\|\mathbf{X}\mathbf{w} - \mathbf{y}\\|^2$, for
   $\mathbf{X} \in \mathbb{R}^{n \times d}$ with $n \lt  d$ and full row rank,
   started at $\mathbf{w}\_0 = \mathbf{0}$, stays in the row space of
   $\mathbf{X}$ and converges to the minimum-norm interpolant
   $\mathbf{X}^+\mathbf{y}$. Here the start stays at
   $\mathbf{w}\_0 = \mathbf{0}$ and the algorithm changes. Take a random
   $4 \times 10$ system, and compare the limit of each method and its norm
   with `np.linalg.pinv(X) @ y`.
    1. Run gradient descent with
       $\eta = 1/\lambda\_{\max}(\mathbf{X}^\top \mathbf{X})$, and track the
       norm of the component of $\mathbf{w}\_k$ orthogonal to the row space,
       computed with the projector $\mathbf{I} - \mathbf{X}^+\mathbf{X}$.
    1. Heavy-ball momentum updates
       $\mathbf{w}\_{k+1} = \mathbf{w}\_k - \eta\nabla f(\mathbf{w}\_k) + \beta(\mathbf{w}\_k - \mathbf{w}\_{k-1})$.
       Show that its iterates stay in the row space, and predict their
       limit. Verify the prediction with the step of (a) and $\beta = 0.9$.
    1. Replace the update by the diagonally preconditioned step
       $\mathbf{w}\_{k+1} = \mathbf{w}\_k - \eta\\, \mathbf{D} \mathbf{X}^\top (\mathbf{X}\mathbf{w}\_k - \mathbf{y})$,
       where $\mathbf{D}$ is a fixed diagonal matrix with entries drawn
       uniformly from $[0.1, 10]$ and
       $\eta = 1/\lambda\_{\max}(\mathbf{D}^{1/2} \mathbf{X}^\top \mathbf{X} \mathbf{D}^{1/2})$.
       Use the substitution $\mathbf{u} = \mathbf{D}^{-1/2}\mathbf{w}$ to
       find the limit in closed form, and verify it numerically. Is the
       limit still the minimum-norm interpolant? What does this suggest
       about the implicit bias of adaptive methods such as Adam
       ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)), whose per-coordinate
       step sizes act like $\mathbf{D}$?
    1. Run exact cyclic coordinate descent for 1000 sweeps, with
       $\mathbf{A} = \mathbf{X}^\top \mathbf{X}$,
       $\mathbf{b} = \mathbf{X}^\top \mathbf{y}$, and the update
       $w\_j \leftarrow (b\_j - \sum\_{i \ne j} A\_{ji} w\_i)/A\_{jj}$ for
       $j = 1, \ldots, d$ in turn. Check that the limit interpolates the
       data. Is it the minimum-norm interpolant, and which step of the
       row-space argument fails? Repeat the run three times with coordinates
       drawn uniformly at random. Does the limit depend on the draw?

1. <a id="ex_mdl-convexity-max-margin-bias" name="ex_mdl-convexity-max-margin-bias"></a>[extended] **Max-margin bias of gradient descent.** ●● On data that a hyperplane
   through the origin separates, the logistic loss has no minimizer
   (part (a) of Exercise [Existence of minimizers](#ex_mdl-convexity-minimizer-existence)).
   Soudry et al. (2018) prove that gradient descent on it
   nevertheless diverges in a definite direction: the iterates satisfy
   $\mathbf{w}\_k = \hat{\mathbf{w}} \log k + \boldsymbol{\rho}\_k$, with
   $\boldsymbol{\rho}\_k$ bounded for almost every dataset, where

   $\displaystyle \hat{\mathbf{w}} = \mathop{\mathrm{argmin}}\_{\mathbf{w}} \\|\mathbf{w}\\| \quad \textrm{subject to} \quad y\_i \mathbf{w}^\top \mathbf{x}\_i \ge 1 \textrm{ for all } i$

   is the hard-margin SVM solution, with margin
   $\gamma = 1/\\|\hat{\mathbf{w}}\\|$. The vector $\hat{\mathbf{w}}$ is
   characterized by $\hat{\mathbf{w}} = \sum\_i \alpha\_i y\_i \mathbf{x}\_i$
   with $\alpha\_i \ge 0$, where $\alpha\_i = 0$ unless
   $y\_i \hat{\mathbf{w}}^\top \mathbf{x}\_i = 1$; the points with equality
   are the support vectors.
    1. Derive the direction heuristically. Replace the logistic loss by its
       tail $e^{-q}$ in the margin $q = y\_i \mathbf{w}^\top \mathbf{x}\_i$,
       and suppose that $\mathbf{w}\_k = g(k)\\,\mathbf{u} + O(1)$ with
       $\\|\mathbf{u}\\| = 1$ and $g(k) \to \infty$. Show that the negative
       gradient is asymptotically a nonnegative combination of the points
       $y\_i\mathbf{x}\_i$ of smallest margin $y\_i \mathbf{u}^\top \mathbf{x}\_i$.
       Conclude that $\mathbf{u}$ is proportional to $\hat{\mathbf{w}}$.
    1. Derive the growth rate. Keep only the support vectors in the
       gradient flow $\dot{\mathbf{w}} = -\nabla \ell(\mathbf{w})$, show
       that $\dot g \approx c\\, e^{-\gamma g}$ for a constant $c \gt  0$, and
       conclude that $\\|\mathbf{w}(t)\\| \approx \\|\hat{\mathbf{w}}\\| \log t$.
    1. Take the support vectors $\mathbf{x}\_1 = (0.5, 1.5)$ and
       $\mathbf{x}\_2 = (1.5, 0.5)$ with label $+1$, their negatives with
       label $-1$, and 12 random points, 6 per class, with
       $y\_i \hat{\mathbf{w}}^\top \mathbf{x}\_i \gt  1$ for
       $\hat{\mathbf{w}} = (\tfrac12, \tfrac12)$. Let $\mathbf{X}$ be the
       $16 \times 2$ matrix with rows $\mathbf{x}\_i^\top$. Run gradient
       descent on the summed logistic loss from $\mathbf{w}\_0 = \mathbf{0}$
       with $\eta = 1/\\|\mathbf{X}\\|\_2^2$ for $10^6$ steps, which takes
       seconds in vectorized NumPy. Plot, against $k$ on a logarithmic axis,
       the norm $\\|\mathbf{w}\_k\\|$, the training loss, the angle between
       $\mathbf{w}\_k$ and $\hat{\mathbf{w}}$, and the margin gap
       $\gamma - \min\_i y\_i \mathbf{w}\_k^\top \mathbf{x}\_i / \\|\mathbf{w}\_k\\|$.
       Compare the slope of $\\|\mathbf{w}\_k\\|$ against $\log k$ with (b).
    1. The training error reaches zero within the first few steps. By what
       factor do the margin gap and the training loss change between
       $k = 10^3$ and $k = 10^6$? What does the comparison imply for stopping
       training as soon as the training error reaches zero?

1. <a id="ex_mdl-convexity-log-partition" name="ex_mdl-convexity-log-partition"></a>**Convexity of the log-partition function.** This exercise generalizes the
   log-sum-exp proposition to the log-partition functions that
   [Section 36.4](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#sec_mdl-exponential-family) builds on. For a finite set
   $\mathcal{X}$, weights $h(x) \gt  0$, statistics
   $\mathbf{T}(x) \in \mathbb{R}^p$, and natural parameters
   $\boldsymbol{\eta} \in \mathbb{R}^p$ (not a step size here), let
   $A(\boldsymbol{\eta}) = \log\sum\_{x \in \mathcal{X}} h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x))$
   and $p\_{\boldsymbol{\eta}}(x) = h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x) - A(\boldsymbol{\eta}))$.
    1. Show that $\nabla A(\boldsymbol{\eta}) = \mathbb{E}\_{\boldsymbol{\eta}}[\mathbf{T}]$
       and $\nabla^2 A(\boldsymbol{\eta}) = \textrm{Cov}\_{\boldsymbol{\eta}}[\mathbf{T}]$,
       with expectation and covariance under $p\_{\boldsymbol{\eta}}$.
    1. Conclude that $A$ is convex, and that it is strictly convex if and
       only if no nonzero $\mathbf{v}$ makes $\mathbf{v}^\top\mathbf{T}(x)$
       constant on $\mathcal{X}$.
    1. Recover [Eq. 35.3.11](#eq_mdl-opt-lse-hessian) with
       $\mathcal{X} = \\{1, \ldots, d\\}$, $\mathbf{T}(x) = \mathbf{e}\_x$, and
       $h \equiv 1$, and name the direction in which $A$ is flat.
    1. For observations $x\_1, \ldots, x\_n$ with average statistic
       $\bar{\mathbf{T}} = \tfrac1n\sum\_i \mathbf{T}(x\_i)$, show that the
       average negative log-likelihood
       $A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top\bar{\mathbf{T}} - \tfrac1n\sum\_i \log h(x\_i)$
       is convex in $\boldsymbol{\eta}$, and that a minimizer satisfies
       $\mathbb{E}\_{\boldsymbol{\eta}}[\mathbf{T}] = \bar{\mathbf{T}}$
       (moment matching). For the softmax case of (c), why does no
       minimizer exist when one class is never observed?

[Discussions](https://d2l.discourse.group/t/36830)

