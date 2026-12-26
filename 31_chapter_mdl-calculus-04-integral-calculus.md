# Calculus and Automatic Differentiation — Part 4 of 4

Part 4 of 4 of [Calculus and Automatic Differentiation](31_chapter_mdl-calculus.md).

## Integral Calculus <a id="sec_mdl-integral_calculus" name="sec_mdl-integral_calculus"></a>

Earlier chapters used continuous random variables without asking how their
probabilities are computed. We described a normal distribution by its density
([Squared Loss and Gaussian Noise](07_chapter_linear-regression-01-linear-regression.md#subsec_normal_distribution_and_squared_loss)), wrote an expected loss
as an average over that density, and treated both as given. In this section we
ask how to add up a quantity that is spread continuously over an interval.

The standard normal distribution, the familiar bell curve, shows why continuous
summation requires care. A standard normal random variable $Z$ has density
$p(z)=e^{-z^2/2}/\sqrt{2\pi}$. At $z=0$ the curve reaches height
$p(0)\approx 0.40$, yet the probability of landing on zero is $P(Z=0)=0$, and
the same is true for every other single point. Intervals, on the other hand, do
carry probability: $P(-1\le Z\le 1)\approx 0.68$. Geometrically, that number is
the area under $p$ between $-1$ and $1$, and $1/\sqrt{2\pi}$ is the constant
that makes the total area under the curve equal to $1$. Where does $\sqrt{2\pi}$
come from, and how do we compute $0.68$?

These questions reach well beyond the bell curve. Every probability and every
expected loss over a continuous variable is an area of this kind. Training a
model through random sampling, as variational autoencoders and policy-gradient
methods do, also requires differentiating such an area with respect to a model
parameter.

Our strategy is simple: cut the area into thin slices, add their areas, and let
the slices shrink to zero. The limit is the integral. The fundamental theorem
of calculus then replaces this infinite addition with the reverse of
differentiation, which settles most integrals in a single line. It does not
settle the bell curve, whose normalizing constant $\sqrt{2\pi}$ requires a
detour through two dimensions. Three results anchor the section: the
fundamental theorem [Eq. 34.6.3](#eq_mdl-ftc), the multivariable change-of-variables
formula [Eq. 34.6.11](#eq_mdl-change_var_nd), and the Gaussian integral
[Eq. 34.6.13](#eq_mdl-gaussian-integral). If you already have first-year calculus at
hand, you can skim through to [Improper Integrals](#subsec_mdl-improper-integrals).
Differentiating an integral with respect to a parameter builds on all of these
tools and has a section of its own in [Section 34.7](#sec_mdl-expectation-gradients).
We leave out measure theory and the Lebesgue integral, pointing interested
readers to [Further Reading](#sec_mdl-calculus-further-reading).

<a id="integral-imports" name="integral-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Definite Integral <a id="the-definite-integral" name="the-definite-integral"></a>

#### Riemann Sums <a id="riemann-sums" name="riemann-sums"></a>

A probability density gives probability per unit length, so over a short
interval of width $\epsilon$ the probability is approximately density times
width. Over a longer interval, we cut it into thin slices, multiply height by
width on each slice, and add the results. Nothing in this idea is specific to
densities: the same recipe works for any function.

Let us start with a case we can work out by hand. Take $f(x)=x^2$ on $[0,1]$
and divide the interval into $N$ slices of equal width $\epsilon=1/N$. On the
$i$-th slice $[i/N,(i+1)/N]$, we approximate the area by a rectangle whose
height is the value of $f$ at the left endpoint, $(i/N)^2$. Adding all $N$
rectangles gives

$$
\sum\_{i=0}^{N-1}\frac1N\Bigl(\frac iN\Bigr)^2
=\frac{1}{N^3}\sum\_{i=0}^{N-1}i^2
=\frac{(N-1)N(2N-1)}{6N^3}
=\frac13-\frac1{2N}+\frac1{6N^2},
$$

where the middle step uses the classical identity
$\sum\_{i=0}^{N-1}i^2=(N-1)N(2N-1)/6$. As $N$ grows, the rectangle sums converge
to $\tfrac13$, missing the limit by roughly $\tfrac1{2N}$, an error of first
order in the slice width $\epsilon$.

The helper function `left_sum` implements this **left-endpoint rule** for any
function $f$: divide $[a,b]$ into slices of width $\epsilon$ and evaluate $f$
at the left end of each slice, as shown in Figure: Left-endpoint rectangles under $f(x)=x/(1+x^2)$ on $\[0,2\]$ for slice…. We will
use `left_sum` for every grid sum in this section, starting with a quick check
on $x^2$.

<a id="mdl-integral-calculus-riemann-sums-1" name="mdl-integral-calculus-riemann-sums-1"></a>

```python
def left_sum(f, a, b, eps):
    """Left-endpoint Riemann sum of f on [a, b] with slices of width eps."""
    x = a + eps * np.arange(round((b - a) / eps))   # left ends of the slices
    return float(np.sum(eps * f(x)))

for N in [10, 100, 1000]:
    print(f'N={N:<5} left sum={left_sum(lambda x: x**2, 0, 1, 1 / N):.6f}  '
          f'formula={1/3 - 1/(2*N) + 1/(6*N**2):.6f}')
```

The numerical sums match the closed-form formula to every printed digit.

**The definition.** Nothing in this construction requires equal slice widths or
left endpoints. More generally, a *partition* $P:a=x\_0\lt x\_1\lt \cdots\lt x\_N=b$ cuts
$[a,b]$ into subintervals, a *tag* $\xi\_i\in[x\_{i-1},x\_i]$ picks one sample
point inside each slice, and the *mesh* $\\|P\\|=\max\_i(x\_i-x\_{i-1})$ measures
the width of the widest slice. A bounded function $f$ is **Riemann integrable**
on $[a,b]$ if there is a single number $I$ that every tagged sum approaches as
the mesh shrinks to zero, regardless of how the tags are chosen:

$$
\int\_a^b f(x)\\,dx = I = \lim\_{\\|P\\|\to0}\sum\_{i=1}^N f(\xi\_i)(x\_i-x\_{i-1}).
$$

<p align="right">(34.6.1)</p>

<a id="eq_mdl-riemann" name="eq_mdl-riemann"></a>

In short, the definite integral is the common limit of the slice sums as the
slices become arbitrarily thin. Our hand calculation above establishes
$\int\_0^1x^2\\,dx=\tfrac13$. Every continuous function on $[a,b]$ is Riemann
integrable, and so is every bounded function with finitely many jump
discontinuities (Rudin, 1976). Some pathological bounded functions, such
as the indicator of the rational numbers, fail to have a Riemann integral; the
Lebesgue integral ([Further Reading](#sec_mdl-calculus-further-reading)) extends
integration to them while agreeing with the Riemann integral whenever the
latter exists.

Two elementary properties follow straight from the definition and will power
the proofs below. First, the integral is **monotone**: if $f\le g$ everywhere
on $[a,b]$, then every tagged sum of $f$ is no larger than the corresponding
tagged sum of $g$, and taking limits preserves the inequality, giving
$\int\_a^b f\\,dx\le\int\_a^b g\\,dx$. Second, it is **additive over
subintervals**: for any $a\le b\le c$,
$\int\_a^c f\\,dx=\int\_a^b f\\,dx+\int\_b^c f\\,dx$, because any partition that
includes the point $b$ splits cleanly into a partition of $[a,b]$ and a
partition of $[b,c]$.

**The running example.** Until we reach the Gaussian integral, we will carry
one concrete example through the section:

$$
\int\_0^2\frac{x}{1+x^2}\\,dx=\tfrac12\log5\approx 0.80472.
$$

We will see why its value is $\tfrac12\log5$ once we establish the evaluation
rule [Eq. 34.6.4](#eq_mdl-ftc-eval). Figure: Left-endpoint rectangles under $f(x)=x/(1+x^2)$ on $\[0,2\]$ for slice… illustrates
left-endpoint rectangles under this curve at three slice widths.

![Left-endpoint rectangles under $f(x)=x/(1+x^2)$ on $[0,2]$ for slice widths $\epsilon=0.5$, $0.2$, and $0.05$. Each slice takes the height of $f$ at its left endpoint, and the rectangle sums approach the area $\tfrac12\log 5$ as $\epsilon\to0$.](img/mdl-cal-riemann.svg)

<a id="fig_mdl-riemann" name="fig_mdl-riemann"></a>

How quickly do the left sums converge to $\tfrac12\log5$? For $x^2$ on $[0,1]$
the error was $\tfrac1{2N}=\tfrac\epsilon2$. If first-order convergence is
typical, making the slices ten times thinner should reduce the error by a
factor of ten. Let us check by printing the error alongside $0.2\\,\epsilon$.

<a id="integral-riemann-converge" name="integral-riemann-converge"></a>

```python
f = lambda x: x / (1 + x**2)
truth = math.log(5) / 2
for eps in [1e-1, 1e-2, 1e-3, 1e-4]:
    s = left_sum(f, 0, 2, eps)
    print(f'eps={eps:.0e}  sum={s:.6f}  truth-sum={truth - s:.2e}  '
          f'0.2*eps={0.2 * eps:.0e}')
print(f'truth = (1/2) log 5 = {truth:.6f}')
```

Each time $\epsilon$ shrinks by a factor of ten, the error shrinks by ten as
well, and every sum sits below the true value. The constant $0.2$ happens to be
half of $f(2)-f(0)=0.4$. This is no coincidence, and we will derive the formula
behind it as soon as the fundamental theorem is in place.

#### Signed Area <a id="signed-area" name="signed-area"></a>

Rectangles below the horizontal axis have negative height $f(\xi\_i)\lt 0$ and
enter the Riemann sum with a minus sign. The integral therefore measures
*signed* area: regions where $f\lt 0$ contribute negatively, as in
$\int\_0^1(-1)\\,dx=-1$. By convention, integrating from right to left also
negates the result, $\int\_b^a f\\,dx=-\int\_a^b f\\,dx$. This convention ensures
that additivity holds regardless of how $a$, $b$, and $c$ are ordered.
Figure: Signed area illustrates both conventions on a single curve.

![Signed area. Lobes above the axis count positively and the lobe below counts negatively, so $\int\_a^b f$ totals the shaded regions with their signs; reversing the limits traverses the same area from right to left and negates the total.](img/mdl-cal-signed-area.svg)

<a id="fig_mdl-signed-area" name="fig_mdl-signed-area"></a>

### The Fundamental Theorem <a id="the-fundamental-theorem" name="the-fundamental-theorem"></a>

#### The Theorem <a id="the-theorem" name="the-theorem"></a>

Adding slices gave $\tfrac13$ for $x^2$ only because $\sum i^2$ happens to have
a closed form. For our running example, the left sum is
$\sum\_i\epsilon\cdot i\epsilon/(1+i^2\epsilon^2)$, and no algebraic identity
collapses it. We need a way to evaluate integrals without adding slices at all.

The breakthrough comes from treating the upper limit as a variable. Fix a base
point $a$ and define the **area-so-far function**

$$
F(x) = \int\_a^x f(y)\\,dy,
$$

<p align="right">(34.6.2)</p>

<a id="eq_mdl-area-fn" name="eq_mdl-area-fn"></a>

which records the signed area accumulated from $a$ out to $x$. This single
function encodes every definite integral of $f$: by additivity, the area over
any interval $[x\_1,x\_2]$ is simply the difference of two accumulated areas,

$$
\int\_{x\_1}^{x\_2} f(x)\\,dx = F(x\_2) - F(x\_1),
$$

as shown in Figure: The area under $f$ from $x\_1$ to $x\_2$ as the difference of two areas…. Finding $F$ therefore solves the
whole problem.

![The area under $f$ from $x\_1$ to $x\_2$ as the difference of two areas accumulated from the base point $a$ at the plot's left edge: $\int\_{x\_1}^{x\_2} f\\,dx=\int\_a^{x\_2} f\\,dx-\int\_a^{x\_1} f\\,dx$.](img/mdl-cal-sub-area.svg)

<a id="fig_mdl-area-subtract" name="fig_mdl-area-subtract"></a>

How does $F$ change when we nudge $x$ slightly to the right?
Figure: The area-so-far $F(x)$ under $f(y)=y/(1+y^2)$ from $a=0$ to $x=1.2$… shows the accumulated area up to $x$ alongside the
thin strip of width $\epsilon$ added by moving to $x+\epsilon$. That strip is
nearly a rectangle of height $f(x)$, so $F(x+\epsilon)-F(x)\approx\epsilon f(x)$.
Dividing by $\epsilon$ suggests that $F'(x)=f(x)$.

![The area-so-far $F(x)$ under $f(y)=y/(1+y^2)$ from $a=0$ to $x=1.2$ (light), and the strip added by moving to $x+\epsilon$ (dark). The strip is close to the dashed rectangle of height $f(x)$, so $F(x+\epsilon)-F(x)\approx\epsilon f(x)$.](img/mdl-cal-ftc-sliver.svg)

<a id="fig_mdl-ftc-sliver" name="fig_mdl-ftc-sliver"></a>

**Theorem (Fundamental theorem of calculus).** Let $f$ be Riemann integrable
on $[a,b]$, let $F(x)=\int\_a^x f(y)\\,dy$, and let $f$ be continuous at a point
$x\in(a,b)$. Then $F$ is differentiable at $x$ and

$$
\frac{dF}{dx}(x) = f(x).
$$

<p align="right">(34.6.3)</p>

<a id="eq_mdl-ftc" name="eq_mdl-ftc"></a>

*In words, the rate at which area accumulates equals the current height of the
curve.*

**Proof.** Nudge $x$ by $\epsilon\gt 0$ and look at the added area. By
[Eq. 34.6.2](#eq_mdl-area-fn) and additivity, the change is a single sliver,

$$
F(x+\epsilon) - F(x) = \int\_x^{x+\epsilon} f(y)\\,dy .
$$

Let $m\_\epsilon = \inf\_{[x,x+\epsilon]} f$ and
$M\_\epsilon = \sup\_{[x,x+\epsilon]} f$ be the tightest constant bounds on $f$
over this sliver; both are finite because an integrable function is bounded.
Since $m\_\epsilon\le f\le M\_\epsilon$ throughout $[x,x+\epsilon]$, monotonicity
of the integral traps the sliver's area between two rectangles of width
$\epsilon$:

$$
\epsilon\\, m\_\epsilon
\ \le\ F(x+\epsilon) - F(x)\ \le\
\epsilon\\, M\_\epsilon .
$$

Now divide through by $\epsilon$. Because $f$ is continuous at $x$, for any
$\delta\gt 0$ the entire interval $[x,x+\epsilon]$ eventually lies inside the
region where $|f(y)-f(x)|\lt \delta$. Both $m\_\epsilon$ and $M\_\epsilon$ therefore
converge to $f(x)$ as $\epsilon \to 0$, and the squeeze forces
$\lim\_{\epsilon\to 0}\frac{F(x+\epsilon)-F(x)}{\epsilon}=f(x)$. When
$\epsilon\lt 0$, the sliver sits to the left of $x$, and the same bounds hold with
both sign flips canceling in the difference quotient. That limit is $F'(x)$.
$\blacksquare$

Notice that the proof used only monotonicity and additivity, the two properties
we read off the definition. The theorem turns the problem of finding an area
into the problem of finding an **antiderivative**, a function $G$ satisfying
$G'=f$, which we can often read straight off the derivative table in
[Computing Derivatives](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-derivative_table). Any antiderivative yields the definite
integral via the **evaluation rule**: if $f$ is continuous on $[a,b]$ and
$G'=f$ on all of $[a,b]$, then

$$
\int\_a^b f(x)\\,dx = G(b) - G(a).
$$

<p align="right">(34.6.4)</p>

<a id="eq_mdl-ftc-eval" name="eq_mdl-ftc-eval"></a>

Why does any antiderivative work, not just $F$? Because $F$ and $G$ share the
same derivative $f$ on $(a,b)$, so their difference $G-F$ has derivative zero
and must be constant by the mean value theorem ([The Mean Value Theorem](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-mvt)). That
additive constant cancels out in $G(b)-G(a)=F(b)-F(a)=\int\_a^b f\\,dx$.

The requirement "on all of $[a,b]$" is essential. Since $(-1/x)'=x^{-2}$,
blindly applying the rule gives $\int\_{-1}^1x^{-2}\\,dx=[-1/x]\_{-1}^1=-2$, a
negative answer for a strictly positive integrand. The rule does not apply here
because $G'=f$ breaks down at $x=0$, where neither function is defined; in fact
the integral diverges ([Improper Integrals](#subsec_mdl-improper-integrals)).

Read backwards, every derivative formula becomes an integral: $(y^3)'=3y^2$
gives $\int\_0^1y^2\\,dy=\tfrac13$ without a single slice, and $(e^t)'=e^t$ gives
$\int\_0^xe^t\\,dt=e^x-1$. For our running example, try
$G(x)=\tfrac12\log(1+x^2)$. By the chain rule,
$G'(x)=\tfrac12\cdot\frac{2x}{1+x^2}=\frac{x}{1+x^2}$, so

$$
\int\_0^2\frac{x}{1+x^2}\\,dx=G(2)-G(0)=\tfrac12\log5-\tfrac12\log1=\tfrac12\log5,
$$

confirming the limit our Riemann sums were approaching.

**The error of the left rule.** The evaluation rule also explains where the
constant $0.2$ in the left-sum error came from. On the slice starting at $x\_i$,
a first-order expansion gives $f(x)\approx f(x\_i)+f'(x\_i)(x-x\_i)$. Integrating
over $[x\_i,x\_i+\epsilon]$ shows that the true area of the slice exceeds its
rectangle $\epsilon f(x\_i)$ by roughly $\tfrac{\epsilon^2}2f'(x\_i)$. Summing
these triangular excesses across all slices yields $\tfrac\epsilon2$ times a
left sum of $f'$, which approximates
$\tfrac\epsilon2\int\_a^bf'\\,dx=\tfrac\epsilon2(f(b)-f(a))$. To first order in
$\epsilon$,

$$
\text{left sum}-\int\_a^b f(x)\\,dx\approx\frac\epsilon2\bigl(f(a)-f(b)\bigr).
$$

For $x^2$ on $[0,1]$ this gives $-\tfrac\epsilon2=-\tfrac1{2N}$, matching the
leading error term we found by hand. For the running example, $f(0)=0$ and
$f(2)=0.4$ give $-0.2\\,\epsilon$. This estimate is numerical analysis rather
than pure calculus, yet it accounts for the residual error in three more
experiments in this section and serves as the baseline against which random
sampling is judged in [Monte Carlo Estimation](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-monte-carlo).

The fundamental theorem actually tells us more than $\int\_0^2f=G(2)-G(0)$: the
area-so-far function $F(x)$ must equal $G(x)-G(0)$ at every $x$. Let us verify
this by computing $F$ as a cumulative left sum across $[0,2]$ and comparing it
with $G(x)-G(0)$ at every grid point. The two will not match to machine
precision, because the left sum on $[0,x]$ carries the bias
$\tfrac\epsilon2\bigl(f(0)-f(x)\bigr)$. That bias is largest where $f$ peaks,
at $x=1$ where $f(1)=\tfrac12$, so the maximum discrepancy across the interval
should be $\tfrac\epsilon4$.

<a id="integral-ftc-check" name="integral-ftc-check"></a>

```python
G = lambda x: np.log(1 + x**2) / 2             # antiderivative of f
for eps in [1e-2, 1e-3, 1e-4]:
    x = eps * np.arange(round(2 / eps))        # left ends of the slices of [0, 2]
    F = np.cumsum(eps * f(x))                  # F[k]: left sum on [0, x_k + eps]
    gap = np.abs(F - (G(x + eps) - G(0))).max()
    print(f'eps={eps:.0e}  max over x of |F(x) - (G(x) - G(0))| = {gap:.2e}')
```

At every slice width, the maximum discrepancy is $\tfrac\epsilon4$, just as
predicted. The cumulative sum tracks the antiderivative across the entire
interval, not only at the right endpoint $x=2$.

#### Improper Integrals <a id="subsec_mdl-improper-integrals" name="subsec_mdl-improper-integrals"></a>

The normal, exponential, and many other probability densities live on unbounded
domains, whereas [Eq. 34.6.1](#eq_mdl-riemann) defines integrals only over a finite
interval $[a,b]$. We extend the definition the same way we built it, by taking
a limit. The **improper integral** over $[a,\infty)$ is

$$
\int\_a^\infty f(x)\\,dx = \lim\_{b\to\infty}\int\_a^b f(x)\\,dx ,
$$

<p align="right">(34.6.5)</p>

<a id="eq_mdl-improper" name="eq_mdl-improper"></a>

the area accumulated out to $b$ in the limit of large $b$. If this limit exists
and is finite, the integral *converges*; otherwise it *diverges*. To integrate
over the entire real line, we split $\int\_{-\infty}^\infty f\\,dx$ at any
convenient point into two one-sided improper integrals, and *both* must
converge independently. A symmetric limit is not enough: $\int\_{-b}^b x\\,dx=0$
for every $b$, yet $\int\_0^\infty x\\,dx=\infty$, so $\int\_{-\infty}^\infty
x\\,dx$ does not exist.

The power law $x^{-s}$ (with exponent $s\gt 0$) is the standard benchmark for
deciding whether a tail decays fast enough to enclose finite area. Applying the
evaluation rule on $[1,b]$ and taking $b\to\infty$ gives

$$
\begin{aligned}
\int\_1^b x^{-s}\\,dx &= \frac{b^{1-s}-1}{1-s} \\
&\xrightarrow{\ b\to\infty\ }
\begin{cases} \dfrac{1}{s-1}, & s\gt 1\ \text{(converges)},\\\\[1ex] \infty, & s\le 1\ \text{(diverges)}.\end{cases}
\end{aligned}
$$

(At $s=1$ the expression reads $0/0$; the definite integral is $\log b$, which
is the limit of the formula as $s\to 1$ and diverges as $b\to\infty$.) Thus
$\int\_1^\infty x^{-2}\\,dx=1$ whereas $\int\_1^\infty x^{-1}\\,dx=\infty$: the
dividing line between finite and infinite area lies right at $s=1$.

Power laws are the canonical **heavy-tailed** distributions
([Section 36.1](33_chapter_mdl-probability-statistics-01-random-variables.md#sec_mdl-random_variables), which also examines how heavy tails affect
averages). For a density with tail $p(x)\propto x^{-s}$, the normalizing
constant is finite only when $s\gt 1$, and the mean, tested by applying the same
criterion to $x\cdot x^{-s}=x^{1-s}$, is finite only when $s\gt 2$.

The same limiting device handles an integrand that blows up at an endpoint:
$\int\_0^1 f\\,dx=\lim\_{a\to0^+}\int\_a^1 f\\,dx$. For the power law $x^{-s}$, the
condition reverses:

$$
\int\_0^1x^{-s}\\,dx=\lim\_{a\to0^+}\frac{1-a^{1-s}}{1-s}=\frac1{1-s}\quad\text{for } s\lt 1,
$$

while the integral diverges for $s\ge1$. At $s=\tfrac12$, for instance,
$x^{-1/2}$ shoots to infinity at $0$, yet the area under it is only $2$. Near
infinity, a power law must fall faster than $1/x$ to have finite area; near
zero, it must grow more slowly than $1/x$.

When we approximate an improper integral numerically, two distinct errors enter:
we cut off the domain at a finite $b$, and we sum slices of finite width
$\epsilon$. For $\int\_0^\infty e^{-x}\\,dx = 1$, we can separate the two. Below
we print the exact partial integral $\int\_0^b e^{-x}\\,dx = 1-e^{-b}$ (from the
antiderivative $-e^{-x}$) next to a left sum with $\epsilon = 10^{-3}$.

<a id="integral-improper" name="integral-improper"></a>

```python
for b in [1, 2, 5, 10, 20]:
    left = left_sum(lambda x: np.exp(-x), 0, b, 1e-3)
    print(f'b={b:<3}  left sum={left:.6f}  exact 1-e^-b={1 - math.exp(-b):.6f}')
```

The exact partial integrals converge to $1$ rapidly: the *truncation error*
from stopping at $b$ is $e^{-b}$, already below the sixth decimal place by
$b=20$. The left sums, however, settle near $1.0005$ rather than $1$. That
residual is *discretization error*, our left-rule bias
$\tfrac{\epsilon}{2}\bigl(f(0)-f(b)\bigr)\to\tfrac{\epsilon}{2}=0.0005$. To
leading order the two errors simply add: pushing $b$ higher removes truncation
error, while shrinking $\epsilon$ removes discretization error.

#### Integration by Parts <a id="subsec_mdl-integration-by-parts" name="subsec_mdl-integration-by-parts"></a>

Every differentiation rule, read through the evaluation rule, yields a
matching integration rule. The product rule becomes integration by parts.

For continuously differentiable functions $u$ and $v$ on $[a,b]$,

$$
\int\_a^b u(x)\\,v'(x)\\,dx
= \Bigl[\\,u(x)\\,v(x)\\,\Bigr]\_a^b - \int\_a^b u'(x)\\,v(x)\\,dx ,
$$

<p align="right">(34.6.6)</p>

<a id="eq_mdl-parts" name="eq_mdl-parts"></a>

where $[\\,h(x)\\,]\_a^b$ is shorthand for $h(b)-h(a)$. The proof takes one line:
by the product rule, $uv$ is an antiderivative of $u'v + uv'$, so
[Eq. 34.6.4](#eq_mdl-ftc-eval) gives
$\int\_a^b (u'v + uv')\\,dx = [\\,u(x)v(x)\\,]\_a^b$, and subtracting
$\int\_a^b u'v\\,dx$ from both sides yields [Eq. 34.6.6](#eq_mdl-parts).

What this formula does is shift a derivative from one factor onto the other at
the cost of a boundary term. It pays off whenever the new integrand $u'v$ is
simpler than $uv'$. Choosing $u(x)=x$ and $v'(x)=e^{-x}$ (so $u'=1$ and
$v=-e^{-x}$), applying [Eq. 34.6.6](#eq_mdl-parts) on $[0,b]$, and letting
$b\to\infty$ gives

$$
\int\_0^\infty x\\,e^{-x}\\,dx
= \Bigl[\\,-x\\,e^{-x}\\,\Bigr]\_0^\infty + \int\_0^\infty e^{-x}\\,dx
= 0 + 1 = 1 .
$$

The boundary term vanishes because $x e^{-x}\to 0$ at both endpoints, leaving
the improper integral we just evaluated. This integral is the mean of the
exponential distribution ([Section 36.3](33_chapter_mdl-probability-statistics-03-distributions.md#sec_mdl-distributions)).

Because expectations are integrals of products, a recurring trick in
probability and machine learning is to shift a derivative off an intractable
factor and onto a tractable one. The bell curve shows this technique at its
cleanest. Consider the unnormalized bell weight $w(z)=e^{-z^2/2}$, which
satisfies $w'(z)=-z\\,w(z)$. Let $g$ be continuously differentiable with
$g(z)w(z)\to0$ as $z\to\pm\infty$, and suppose the two integrals below
converge. Integrating by parts on $[-a,b]$ and then taking $a\to\infty$ and
$b\to\infty$ separately yields

$$
\int\_{-\infty}^{\infty}g'(z)\\,w(z)\\,dz
=\Bigl[\\,g(z)\\,w(z)\\,\Bigr]\_{-\infty}^{\infty}-\int\_{-\infty}^{\infty}g(z)\\,w'(z)\\,dz
=\int\_{-\infty}^{\infty}z\\,g(z)\\,w(z)\\,dz .
$$

<p align="right">(34.6.7)</p>

<a id="eq_mdl-stein-1d" name="eq_mdl-stein-1d"></a>

Under the bell weight, multiplying by $z$ has the same effect as
differentiating $g$. Both hypotheses hold for every polynomial $g$. Taking
$g(z)=z$ gives $\int z^2 w\\,dz=\int w\\,dz$: the mean of $z^2$ under the bell
weight is $1$, regardless of what the normalizing constant $\int w\\,dz$ turns
out to be (we will show it is $\sqrt{2\pi}$ in
[Eq. 34.6.14](#eq_mdl-normal-normalizer)). Taking $g(z)=z^3$ gives
$\int z^4 w\\,dz=3\int z^2 w\\,dz=3\int w\\,dz$, so the mean of $z^4$ is $3$. Once
$w$ is normalized into the standard normal density $p=w/\sqrt{2\pi}$, this
becomes $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\\,g(Z)]$, known as Stein's identity for
the standard normal. Shifting a derivative from an unknown factor onto a known
one is also the key step behind score matching
([Section 38.6](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-matching-diffusion-flow), (Hyvarinen, 2005)). In
$\mathbb{R}^d$, the corresponding rule moves a divergence instead of a
one-dimensional derivative; [Divergence, Laplacian, and Integration by Parts](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-dyn-vector-calculus) introduces
the divergence, the Laplacian, and that multivariable identity where they are
first needed.

#### Substitution <a id="substitution" name="substitution"></a>

Reading the chain rule backwards through the evaluation rule produces the
substitution rule. Suppose $u$ is continuously differentiable on $[a,b]$ and
$f$ is continuous on an interval containing $u([a,b])$, with antiderivative
$G$. By the chain rule, $(G\circ u)'(x)=f(u(x))\\,u'(x)$, so

$$
\int\_a^b f(u(x))\\,u'(x)\\,dx=\int\_a^b (G\circ u)'(x)\\,dx=G(u(b))-G(u(a))=\int\_{u(a)}^{u(b)}f(y)\\,dy .
$$

Read from right to left, this is the **change-of-variables formula**

$$
\int\_{u(a)}^{u(b)} f(y)\\,dy = \int\_a^b f(u(x))\\,\frac{du}{dx}\\,dx .
$$

<p align="right">(34.6.8)</p>

<a id="eq_mdl-change_var" name="eq_mdl-change_var"></a>

In words, an integral over $y$ can be rewritten as an integral over $x$
provided we multiply the integrand by the local stretch factor $du/dx$. Note
that $u$ does not even need to be monotone.

A single thin slice makes the stretch factor transparent. Partition $[a,b]$
into slices of width $\epsilon$. The map $u$ carries the slice at $x$ to a
slice of width approximately $\epsilon\\,u'(x)$ at $y=u(x)$, where the curve has
height $f(y)=f(u(x))$. Its area is therefore $f(u(x))\\,u'(x)\\,\epsilon$, which
is the quantity the $x$-integral sums (Figure: A thin sliver under the substitution $y=u(x)$.)

![A thin sliver under the substitution $y=u(x)$. Left, the $x$ side (the right-hand side of the formula): a sliver of width $\epsilon$ at $x$ and height $f(u(x))$. Right, the $y$ side: its image, of width $\epsilon\\,u'(x)$ and the same height. Matching the two areas requires the factor $du/dx$.](img/mdl-cal-rect-trans.svg)

<a id="fig_mdl-rect-transform" name="fig_mdl-rect-transform"></a>

In practice, substitution works by spotting the pattern $f(u(x))\\,u'(x)$ inside
an integrand. In $\int\_0^1 x\\,e^{-x^2}\\,dx$, set $u(x)=x^2$ so $u'(x)=2x$: the
integrand is $\tfrac12 e^{-u(x)}u'(x)$, and

$$
\int\_0^1x\\,e^{-x^2}\\,dx=\frac12\int\_0^1e^{-y}\\,dy=\frac{1-e^{-1}}2\approx 0.316 .
$$

Here the factor $x$ supplied the $u'(x)$ that substitution needs. Remove that
$x$ and we are left with $\int e^{-x^2}\\,dx$, which has no elementary
antiderivative and is the very integral behind the bell curve's normalizer
$1/\sqrt{2\pi}$. To evaluate it in [Eq. 34.6.13](#eq_mdl-gaussian-integral), we will
obtain the missing factor by moving to two dimensions and switching to polar
coordinates.

### Multiple Integrals <a id="multiple-integrals" name="multiple-integrals"></a>

From this point on we quote two standard theorems without proof, both from
(Folland, 1999): Fubini's theorem and the multivariable change-of-variables
formula.

#### Double Integrals and Fubini's Theorem <a id="double-integrals-and-fubini-s-theorem" name="double-integrals-and-fubini-s-theorem"></a>

Because our route to $\int e^{-x^2}\\,dx$ passes through two dimensions, we
first extend integration from intervals to regions of the plane. Consider the
two-dimensional bell surface $f(x,y)=e^{-x^2-y^2}$ over the square $[-2,2]^2$,
which encloses a volume above the base plane. We approximate that volume just
as we approximated areas: tile the base with $\epsilon\times\epsilon$ squares,
erect on each square a column of height $f$, and sum the column volumes
(Figure: The bell surface $z=e^{-x^2-y^2}$ over the square $\[-2,2\]^2$). For a function $f$ on a rectangle
$R=[a,b]\times[c,d]$, the limit of these box sums as $\epsilon\to0$ is the
**double integral** $\iint\_R f(x,y)\\,dx\\,dy$, the signed volume beneath the
surface.

![The bell surface $z=e^{-x^2-y^2}$ over the square $[-2,2]^2$. Tiling the base with $\epsilon\times\epsilon$ squares ($\epsilon=0.5$) and placing a box of height $f$ on each approximates the volume under the surface; the highlighted column of boxes at a fixed $x$ corresponds to one inner sum in Fubini's theorem.](img/mdl-cal-bell-surface.svg)

<a id="fig_mdl-bell-surface" name="fig_mdl-bell-surface"></a>

How can we compute such a volume using our one-dimensional tools? Any finite
sum can be totaled in whatever order we like. Indexing the grid squares by $i$
along $x$ and $j$ along $y$, we can sum the boxes column by column
(Figure: Totalling a grid of $\epsilon\times\epsilon$ cells with corner…):

$$
\sum\_{i,j}\epsilon^2 f(a+\epsilon i,c+\epsilon j)
=\sum\_i \epsilon\Bigl(\sum\_j \epsilon\\, f(a+\epsilon i,c+\epsilon j)\Bigr).
$$

The inner sum is the left-endpoint approximation to
$\int\_c^d f(a+\epsilon i,y)\\,dy$, the cross-sectional area of the surface at
$x=a+\epsilon i$ (the highlighted column in Figure: The bell surface $z=e^{-x^2-y^2}$ over the square $\[-2,2\]^2$),
and the outer sum integrates that slice area across $x$.

![Totalling a grid of $\epsilon\times\epsilon$ cells with corner $(a,c)$, indexed by $i$ along $x$ and $j$ along $y$. (1) Sum each column, at fixed $i$, over $j$. (2) Add the column totals from left to right. Reordering a finite sum changes nothing; this discrete fact underlies iterated integration.](img/mdl-cal-sum-order.svg)

<a id="fig_mdl-sum-order" name="fig_mdl-sum-order"></a>

Reordering a finite grid sum is elementary, but ensuring that the equality
survives the limit $\epsilon\to0$ requires a theorem and a condition.
**Fubini's theorem** states that if $f$ is **absolutely integrable** on $R$,
meaning $\iint\_R|f(x,y)|\\,dx\\,dy\lt \infty$, then the double integral equals
either iterated integral:

$$
\iint\_R f(x,y)\\,dx\\,dy
= \int\_c^{d}\\!\left(\int\_a^{b} f(x,y)\\,dx\right)dy
= \int\_a^{b}\\!\left(\int\_c^{d} f(x,y)\\,dy\right)dx .
$$

<p align="right">(34.6.9)</p>

<a id="eq_mdl-fubini" name="eq_mdl-fubini"></a>

In geometric terms, a volume can be computed slice by slice in either direction.
When $f\ge0$, the same equality holds with no integrability check at all,
allowing all three sides to equal $+\infty$ (*Tonelli's theorem*).
Probability densities, squared losses, and other nonnegative integrands
therefore require no verification; for a signed integrand, however, we must
check $\iint|f|\lt \infty$ first. Fubini's theorem is at work whenever we
marginalize a variable out of a joint density or swap an expectation with
another integral.

The most common special case is a product integrand $f(x,y)=g(x)h(y)$. Because
$g(x)$ is constant with respect to $y$, it pulls straight out of the inner
integral, $\int\_c^d g(x)h(y)\\,dy=g(x)\int\_c^d h(y)\\,dy$, leaving

$$
\iint\_R g(x)\\,h(y)\\,dx\\,dy=\int\_a^b g(x)\\,dx\int\_c^d h(y)\\,dy .
$$

<p align="right">(34.6.10)</p>

<a id="eq_mdl-fubini-product" name="eq_mdl-fubini-product"></a>

A product integrand integrates factor by factor. Crucially, the two-dimensional
bell factors in this way, $e^{-x^2-y^2}=e^{-x^2}e^{-y^2}$, and our evaluation
of the Gaussian integral below rests on this observation.

The absolute-integrability hypothesis is not a mere formality. Consider
$f(x,y)=(x^2-y^2)/(x^2+y^2)^2$ on $[0,1]^2$. A quick differentiation shows that
$\partial\_y\bigl(y/(x^2+y^2)\bigr)=f(x,y)$, so the evaluation rule gives
$\int\_0^1 f(x,y)\\,dy=\frac1{1+x^2}$ for $x\gt 0$, and integrating over $x$ yields
$\int\_0^1\frac{dx}{1+x^2}=\arctan 1=\frac\pi4$. Yet $f(x,y)=-f(y,x)$, so
integrating in the reverse order gives $-\frac\pi4$. The two orders disagree
because $\iint|f|=\infty$: near the origin, $|f|$ grows like the inverse
square of the distance, and its total volume diverges.

When the domain $D$ is not a rectangle, $\int\_D f(\mathbf x)\\,d\mathbf x$ is
defined by *zero-extension*: set $f$ to $0$ outside $D$ and integrate over any
rectangle that contains $D$.

#### Change of Variables in Many Dimensions <a id="change-of-variables-in-many-dimensions" name="change-of-variables-in-many-dimensions"></a>

The one-dimensional stretch factor $du/dx$ generalizes naturally to higher
dimensions, and linear maps already show the form it must take. A linear map
scales every area or volume by the absolute value of its determinant
([Section 33.2](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#sec_mdl-linear-maps)), while the sign of the determinant merely
tracks orientation. For example, the map $\boldsymbol\phi(u,v)=(au,bv)$ with
$a,b\gt 0$ has determinant $ab$ and stretches the unit disc (of area $\pi$) into
the ellipse $x^2/a^2+y^2/b^2\le1$, whose area is therefore $\pi ab$.

Locally, a smooth nonlinear map looks linear, with its Jacobian matrix serving
as the linear approximation; the volume scale factor simply varies from point
to point. Let $\Omega\subseteq\mathbb{R}^n$ be open and let
$\boldsymbol{\phi}:\Omega\to\mathbb{R}^n$ be a **$C^1$-diffeomorphism** onto
its image: $\boldsymbol{\phi}$ is continuously differentiable and injective,
and its Jacobian $\mathbf J\_{\boldsymbol\phi}$ (the matrix of partial
derivatives from [Section 34.4](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus)) satisfies
$\det\mathbf J\_{\boldsymbol\phi}(\mathbf{x})\neq 0$ everywhere on $\Omega$.
Injectivity prevents the map from folding space onto itself, and a nonzero
determinant prevents it from flattening a region to a lower dimension. Under
these conditions, for any absolutely integrable $f$,

$$
\int\_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\\,d\mathbf{y}
= \int\_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\\,
  \bigl|\det \mathbf J\_{\boldsymbol\phi}(\mathbf{x})\bigr|\\,d\mathbf{x}.
$$

<p align="right">(34.6.11)</p>

<a id="eq_mdl-change_var_nd" name="eq_mdl-change_var_nd"></a>

An infinitesimal cube of volume $d\mathbf x$ at $\mathbf x$ maps to an
infinitesimal parallelepiped of volume
$|\det\mathbf J\_{\boldsymbol\phi}(\mathbf x)|\\,d\mathbf x$ at
$\mathbf y=\boldsymbol\phi(\mathbf x)$, and the Jacobian determinant adjusts
the integrand for that local distortion. Figure: Left: one-dimensional substitution scales a segment of length… places
the one- and two-dimensional pictures side by side.

![Left: one-dimensional substitution scales a segment of length $\epsilon$ by $u'(x)$. Right: in two dimensions, a linear map $\boldsymbol\phi$ sends the unit square to a parallelogram whose area is the volume factor $|\det\mathbf J\_{\boldsymbol\phi}|$.](img/mdl-cal-cov-jacobian.svg)

<a id="fig_mdl-cov-jacobian" name="fig_mdl-cov-jacobian"></a>

Why does [Eq. 34.6.11](#eq_mdl-change_var_nd) carry the absolute value
$|\det\mathbf J\_{\boldsymbol\phi}|$ rather than $\det\mathbf J\_{\boldsymbol\phi}$?
Because the left-hand side integrates over an unoriented set, not between
ordered endpoints. In one dimension, the order of the limits carries the sign:
if $u$ is decreasing, the limits in [Eq. 34.6.8](#eq_mdl-change_var) run backwards
while $u'\lt 0$, so the two minus signs cancel and we can equivalently integrate
over the image interval with $|u'|$. Regions in $\mathbb R^n$ have no natural
ordering, so only this unsigned form generalizes.

When $f$ is a probability density, [Eq. 34.6.11](#eq_mdl-change_var_nd) tells us how
a density transforms under a smooth invertible map, which is how a normalizing
flow computes the density of its output ([Section 36.2](33_chapter_mdl-probability-statistics-02-joint-distributions-and-transformations.md#sec_mdl-joint-distributions)).

#### The Gaussian Integral <a id="the-gaussian-integral" name="the-gaussian-integral"></a>

The normalizing constant $1/\sqrt{2\pi}$ of the bell curve comes from the
one-dimensional integral $\int\_{-\infty}^\infty e^{-x^2}\\,dx$. Here the
fundamental theorem cannot give us a closed form: an antiderivative certainly
exists because $e^{-x^2}$ is continuous, but it is a fundamentally new function
that cannot be written in terms of elementary ones. Surprisingly, the integral
over the entire real line can still be evaluated in closed form by taking a
detour through two dimensions. The argument takes three steps and is the most
elegant calculation in the section. (Normalized, the antiderivative is the
**error function** $\mathrm{erf}(x)=\frac2{\sqrt\pi}\int\_0^x
e^{-t^2}\\,dt$, which tends to $1$ as $x\to\infty$ by the result we are about
to prove; standard libraries provide it as `math.erf`.)

**I. Square and factor.** On the square $[-b,b]^2$, the product rule
[Eq. 34.6.10](#eq_mdl-fubini-product) gives
$\iint\_{[-b,b]^2}e^{-x^2-y^2}\\,dx\\,dy=\bigl(\int\_{-b}^b e^{-x^2}\\,dx\bigr)^2$.
Letting $b\to\infty$ on both sides yields

$$
\left(\int\_{-\infty}^{\infty} e^{-x^2}\\,dx\right)^{\\!2}
= \lim\_{b\to\infty}\iint\_{[-b,b]^2} e^{-x^2-y^2}\\,dx\\,dy
= \iint\_{\mathbb R^2} e^{-x^2-y^2}\\,dx\\,dy .
$$

<p align="right">(34.6.12)</p>

<a id="eq_mdl-gauss-square" name="eq_mdl-gauss-square"></a>

The square of our one-dimensional integral is simply the volume under the
two-dimensional bell, and that surface is rotationally symmetric around the
origin.

**II. Polar coordinates.** Rotational symmetry invites polar coordinates,
$\boldsymbol{\phi}(r,\theta)=(r\cos\theta, r\sin\theta)$, on the open set
$\Omega=(0,\infty)\times(0,2\pi)$, where the map is injective. Its Jacobian
determinant is

$$
\bigl|\det \mathbf J\_{\boldsymbol\phi}\bigr|
= \left|\det\begin{bmatrix}\cos\theta & -r\sin\theta\\\\ \sin\theta & r\cos\theta\end{bmatrix}\right|
= r(\cos^2\theta + \sin^2\theta) = r .
$$

Geometrically, a polar cell with radial side $dr$ and arc length $r\\,d\theta$
has area approximately $r\\,dr\\,d\theta$ (Figure: A polar grid with one cell shaded: radial side $dr$ and arc side…),
reflecting the fact that cells farther from the origin are wider. Crucially,
this factor $r$ supplies the missing factor $x$ from our substitution example
$\int\_0^1 x\\,e^{-x^2}\\,dx$.

![A polar grid with one cell shaded: radial side $dr$ and arc side $r\\,d\theta$, giving an area of approximately $r\\,dr\\,d\theta$. Switching to polar coordinates multiplies the integrand by $|\det\mathbf J\_{\boldsymbol\phi}|=r$.](img/mdl-cal-polar-cell.svg)

<a id="fig_mdl-polar-cell" name="fig_mdl-polar-cell"></a>

**III. Integrate.** Applying [Eq. 34.6.11](#eq_mdl-change_var_nd) and using the
antiderivative $-\tfrac12 e^{-r^2}$ of $r e^{-r^2}$, we obtain

$$
\iint\_{\mathbb{R}^2} e^{-x^2-y^2}\\,dx\\,dy
= \int\_0^{2\pi}\\!\\!\int\_0^\infty r\\,e^{-r^2}\\,dr\\,d\theta
= 2\pi\cdot\frac12 = \pi .
$$

Taking the positive square root of [Eq. 34.6.12](#eq_mdl-gauss-square) gives

$$
\int\_{-\infty}^{\infty} e^{-x^2}\\,dx = \sqrt{\pi} .
$$

<p align="right">(34.6.13)</p>

<a id="eq_mdl-gaussian-integral" name="eq_mdl-gaussian-integral"></a>

Thus the total area under $e^{-x^2}$ is $\sqrt\pi\approx 1.7725$.

Three technical points make this argument completely rigorous. First, because
the integrand is nonnegative, integrals over expanding squares and over
expanding discs converge to the same limit: every disc fits inside some square
and every square inside some disc, so the shape of the growing region does not
matter. Second, the polar map omits the nonnegative ray $\theta=0$, which has
zero area and contributes nothing to the integral. Third, we apply the change
of variables on the bounded rectangles $(0,b)\times(0,2\pi)$, where the
integrand is bounded and continuous, and let $b\to\infty$ afterward.

The normalizing constant of the standard normal now follows from a single
substitution. Setting $z=\sqrt2\\,x$ in [Eq. 34.6.8](#eq_mdl-change_var) gives

$$
\int\_{-\infty}^{\infty}e^{-z^2/2}\\,dz=\sqrt2\int\_{-\infty}^{\infty}e^{-x^2}\\,dx=\sqrt{2\pi}.
$$

<p align="right">(34.6.14)</p>

<a id="eq_mdl-normal-normalizer" name="eq_mdl-normal-normalizer"></a>

Dividing the bell $e^{-z^2/2}$ by $\sqrt{2\pi}\approx 2.5066$ scales its total
area to $1$, which is where the constant in the standard normal density comes
from.

Let us check step I numerically: do the expanding squares $[-b,b]^2$ really
exhaust the plane and converge to $\pi$? The code below computes the
two-dimensional grid sum over $[-b,b]^2$ at $\epsilon=0.01$ alongside the exact
square volume $\bigl(\int\_{-b}^b e^{-x^2}\\,dx\bigr)^2=\pi\mathrm{erf}(b)^2$
and the limiting value $\pi$.

<a id="integral-gaussian" name="integral-gaussian"></a>

```python
eps = 0.01
for b in [1, 2, 3, 6]:
    g = -b + eps * np.arange(round(2 * b / eps))    # left ends of the slices
    x, y = np.meshgrid(g, g, indexing='ij')
    grid = np.sum(eps**2 * np.exp(-x**2 - y**2))
    print(f'b={b}  grid sum={grid:.6f}  pi*erf(b)^2={math.pi * math.erf(b)**2:.6f}'
          f'  pi={math.pi:.6f}')
```

The grid sums track $\pi\mathrm{erf}(b)^2$ closely and climb to $\pi$; by
$b=3$, the volume left outside the square is only about $10^{-4}$. Agreement to
four or more decimal places at $\epsilon=0.01$ has a simple explanation: for an
even integrand on a symmetric interval, the left rule's first-order bias
$\tfrac\epsilon2\bigl(f(-b)-f(b)\bigr)$ vanishes identically.

We can now compute the standard normal probability $P(-1\le Z\le1)\approx0.68$
as well. Substituting $z=\sqrt2\\,t$ turns the area under
$p(z)=e^{-z^2/2}/\sqrt{2\pi}$ into an error function:

$$
P(-1\le Z\le1)=\frac{1}{\sqrt{2\pi}}\int\_{-1}^1e^{-z^2/2}\\,dz
=\frac{1}{\sqrt\pi}\int\_{-1/\sqrt2}^{1/\sqrt2}e^{-t^2}\\,dt
=\mathrm{erf}\bigl(1/\sqrt2\bigr)\approx 0.683 .
$$

Both questions we asked about the bell curve are now answered, and the apparent
paradox that $p(0)\approx 0.40$ while $P(Z=0)=0$ disappears: a density measures
probability per unit length, and a single point is an interval of length zero.

One question from the opening remains open. Training a model through random
sampling requires knowing how an area of this kind changes when a parameter of
the density moves, and for that we need to differentiate an integral.

### Summary <a id="summary-6" name="summary-6"></a>

The definite integral is the limit of sums of thin slices, measuring signed
area under a curve. The fundamental theorem of calculus replaces that limit
with antidifferentiation: because the area-so-far function satisfies $F'=f$,
any antiderivative $G$ gives $\int\_a^b f\\,dx=G(b)-G(a)$. Integration by parts
and substitution are the product and chain rules read backwards. In multiple
dimensions, Fubini's theorem reduces volume integrals to iterated
one-dimensional integrals, and the change-of-variables stretch factor becomes
$|\det\mathbf J\_{\boldsymbol\phi}|$, the local volume distortion; combined with
polar coordinates, this yields $\int\_{-\infty}^\infty e^{-x^2}\\,dx=\sqrt\pi$
and the standard normal normalizing constant $\sqrt{2\pi}$.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_mdl-integral-calculus-activation-areas" name="ex_mdl-integral-calculus-activation-areas"></a>**Activations as accumulated areas.** Let $H$ be the unit step, with
   $H(t)=1$ for $t\gt 0$ and $H(t)=0$ for $t\le 0$. Let
   $\phi(t)=e^{-t^2/2}/\sqrt{2\pi}$ be the standard Gaussian density and
   $\Phi(x)=\int\_{-\infty}^x \phi(t)\\,dt$ its distribution function.
    1. Show that $\int\_{-\infty}^{x} H(t)\\,dt=\mathrm{ReLU}(x)$. Which
       hypothesis of the fundamental theorem [Eq. 34.6.3](#eq_mdl-ftc) fails at
       $x=0$? What are the one-sided derivatives of the integral there?
    1. Write $\Phi(x)=\Phi(0)+\int\_0^x \phi(t)\\,dt$ to conclude that
       $\Phi'=\phi$. Then substitute $t=\sqrt2\\,s$ to show that
       $\Phi(x)=\tfrac12\bigl(1+\mathrm{erf}(x/\sqrt2)\bigr)$.
    1. The GELU activation of [Section 4.1](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp) is $x\Phi(x)$. Derive its
       derivative, find the points where the derivative is largest and
       smallest, and evaluate it there with `math.erf`. In which interval
       does the slope of GELU lie, and how does that interval compare with
       the slopes $0$ and $1$ of ReLU?

1. <a id="ex_mdl-integral-calculus-heavy-tails" name="ex_mdl-integral-calculus-heavy-tails"></a>**Heavy tails.** The *Pareto density* with tail index $\alpha\gt 0$ is
   $p(x)=\alpha x^{-\alpha-1}$ for $x\ge 1$ and $p(x)=0$ otherwise. The
   *Cauchy density* is $p(x)=\tfrac{1}{\pi(1+x^2)}$ on $\mathbb R$.
    1. Show that the Pareto density is normalized for every $\alpha\gt 0$.
       For which $\alpha$ are $\mathbb{E}[X]$ and $\mathbb{E}[X^2]$ finite?
       Compute $\mathbb{E}[X]$ where it is finite.
    1. Show that the Cauchy density is normalized, using the antiderivative
       $\arctan x$ of $\tfrac{1}{1+x^2}$.
    1. Show that $\int\_{-b}^{b} x\\,p(x)\\,dx=0$ for the Cauchy density and
       every $b\gt 0$. Why does the Cauchy density nevertheless have no mean
       under the definition of $\int\_{-\infty}^{\infty}$ that follows
       [Eq. 34.6.5](#eq_mdl-improper)? How fast does $\int\_0^b x\\,p(x)\\,dx$ grow
       with $b$?

1. <a id="ex_mdl-integral-calculus-gamma-function" name="ex_mdl-integral-calculus-gamma-function"></a>**Gamma function by parts.** The *Gamma function* is
   $\Gamma(t)=\int\_0^\infty u^{t-1}e^{-u}\\,du$. For $t\lt 1$ the integrand is
   unbounded at $u=0$, and the integral near $0$ is defined by a limit,
   $\int\_0^1=\lim\_{a\to 0^+}\int\_a^1$, as in [Improper Integrals](#subsec_mdl-improper-integrals).
    1. For which $t$ does the integral converge at $u=0$? Compare the
       condition with the test for $\int\_0^1x^{-s}\\,dx$ in [Improper Integrals](#subsec_mdl-improper-integrals).
    1. Integrate by parts [Eq. 34.6.6](#eq_mdl-parts) at a general $t\gt 0$ to show
       that $\Gamma(t+1)=t\\,\Gamma(t)$, and conclude that $\Gamma(n+1)=n!$
       for every integer $n\ge 0$. Where does the argument use $t\gt 0$? Use
       the result to compute the variance of the exponential density
       $e^{-u}$ on $u\ge 0$, whose mean we computed in [Integration by Parts](#subsec_mdl-integration-by-parts).
    1. Substitute $u=x^2$ and use the Gaussian integral
       [Eq. 34.6.13](#eq_mdl-gaussian-integral) to evaluate $\Gamma(\tfrac12)$.
    1. The product rule [Eq. 34.6.10](#eq_mdl-fubini-product), applied $d$ times,
       gives $\int\_{\mathbb R^d}e^{-\\|\mathbf x\\|^2}\\,d\mathbf x=\pi^{d/2}$. In
       polar form the same integral is
       $S\_{d-1}\int\_0^\infty r^{d-1}e^{-r^2}\\,dr$, where $S\_{d-1}$ is the
       surface area of the unit sphere in $\mathbb R^d$. Show that the radial
       integral is $\tfrac12\Gamma(d/2)$ and deduce
       $S\_{d-1}=2\pi^{d/2}/\Gamma(d/2)$. Integrate $S\_{d-1}r^{d-1}$ over
       $r\in[0,1]$ to show that the unit ball has volume
       $V\_d=\pi^{d/2}/\Gamma(d/2+1)$. Evaluate $V\_d$ for
       $d\in\\{1,2,3,5,10,20\\}$ and explain why $V\_d\to0$. A midpoint grid with
       three points per axis on the cube $[-1,1]^{10}$ has $3^{10}$ points;
       what fraction of them lies inside the unit ball, and what does that say
       about grids in high dimensions?

1. <a id="ex_mdl-integral-calculus-order-of-integration" name="ex_mdl-integral-calculus-order-of-integration"></a>**Swapping the order.** Fubini's theorem [Eq. 34.6.9](#eq_mdl-fubini), together
   with zero-extension for regions that are not rectangles, lets us choose
   the order of integration.
    1. The inner integral of
       $\int\_0^1\bigl(\int\_y^1 e^{-x^2}\\,dx\bigr)\\,dy$ has no elementary
       antiderivative. Sketch the triangular region of integration, reverse
       the order, and evaluate the integral in closed form.
    1. Let $X\ge 0$ have density $p$. Write $x=\int\_0^x dt$ inside
       $\mathbb{E}[X]=\int\_0^\infty x\\,p(x)\\,dx$ and swap the two integrals to
       show that $\mathbb{E}[X]=\int\_0^\infty P(X\gt t)\\,dt$. Why is the swap
       valid even when $\mathbb{E}[X]=\infty$? Check the formula on the
       density $\lambda e^{-\lambda x}$ for $x\ge 0$.

1. <a id="ex_mdl-integral-calculus-gaussian-normalizers" name="ex_mdl-integral-calculus-gaussian-normalizers"></a>**Gaussian normalizers and moments.** The text normalizes the standard
   normal and computes its moments with the Stein identity
   [Eq. 34.6.7](#eq_mdl-stein-1d) for the bell weight. Let
   $p(x)=\tfrac{1}{\sqrt{2\pi\sigma^2}}\exp\bigl(-\tfrac{(x-\mu)^2}{2\sigma^2}\bigr)$
   with $\sigma\gt 0$.
    1. Substitute $x=\mu+\sigma z$ and use
       [Eq. 34.6.14](#eq_mdl-normal-normalizer) to show that $p$ is normalized.
       Which $\mu$ and $\sigma^2$ does the density
       $\tfrac{1}{\sqrt\pi}e^{-x^2}$ have?
    1. Let $X$ have density $p$, and let $g$ be continuously differentiable with
       $g(x)\\,p(x)\to 0$ as $x\to\pm\infty$. Use
       $p'(x)=-\tfrac{x-\mu}{\sigma^2}\\,p(x)$ and integration by parts to
       show that

       $\displaystyle \mathbb{E}\bigl[(X-\mu)\\,g(X)\bigr]=\sigma^2\\,\mathbb{E}\bigl[g'(X)\bigr].$

       Deduce that $\mathbb{E}[(X-\mu)^2]=\sigma^2$ and
       $\mathbb{E}[(X-\mu)^4]=3\sigma^4$.
    1. Let $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ be a $d\times d$
       covariance matrix with invertible $\mathbf L$. Use the change of
       variables $\mathbf x=\mathbf L\mathbf z$ in
       [Eq. 34.6.11](#eq_mdl-change_var_nd) and the product rule
       [Eq. 34.6.10](#eq_mdl-fubini-product) to show that

       $\displaystyle \int\_{\mathbb R^d}\exp\bigl(-\tfrac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x\bigr)\\,d\mathbf x=(2\pi)^{d/2}\\,(\det\boldsymbol\Sigma)^{1/2}.$

[Discussions](https://d2l.discourse.group/t/1092)

## Expectations and Their Gradients <a id="sec_mdl-expectation-gradients" name="sec_mdl-expectation-gradients"></a>

Almost every loss we have minimized so far is an average: over a minibatch of
examples, over random dropout masks, or over noise injected into an input. As
long as the source of randomness does not depend on the model parameters,
differentiating such an average is straightforward. The derivative of an
average equals the average of the derivatives, so minibatch gradient descent
computes it directly without any extra machinery. The difficulty arises when
the parameters control the probability distribution itself. A variational
autoencoder draws its latent code from a distribution whose mean and variance
are produced by its encoder; a policy-gradient agent
([Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient)) samples actions from the very policy it is
trying to improve. In both cases, the objective is an expectation over samples
whose distribution shifts with the parameters, yet a sample, once drawn, is
just a number. It carries no memory of the parameter that generated it.

Consider the simplest problem of this kind. Let $X\sim\mathcal N(\theta,1)$ be
a normal random variable with mean $\theta$ and unit variance, and take the
expected squared loss

$$
\ell(\theta)=\mathbb{E}\bigl[X^2\bigr]=\theta^2+1 .
$$

The closed form follows immediately by writing $X=\theta+Z$ with $Z$ standard
normal:
$\mathbb{E}[(\theta+Z)^2]=\theta^2+2\theta\\,\mathbb{E}[Z]+\mathbb{E}[Z^2]$,
where $\mathbb{E}[Z]=0$ by symmetry and $\mathbb{E}[Z^2]=1$
([Integration by Parts](#subsec_mdl-integration-by-parts)). At $\theta=1.5$, the exact
derivative is $\ell'(1.5)=3$. In practice, however, a model can draw samples of
$X$ but cannot evaluate $\ell(\theta)$ in closed form. How, then, can we
estimate $\ell'(\theta)$ from samples alone?

Calculus offers two fundamentally different answers. Both express the
expectation as an integral ([Section 34.6](#sec_mdl-integral_calculus)) and pass the
derivative inside it. From there they diverge: the *score-function* estimator
differentiates the probability density while leaving the samples untouched,
whereas the *pathwise* estimator differentiates the samples while leaving the
noise density untouched. Neither method dominates in every setting, and
comparing them ([Score-Function and Pathwise Gradients](#subsec_mdl-stochastic-gradient-estimators)) is the
central goal of this section. First, we briefly recall how expectations are
written as integrals and establish when passing a derivative inside an integral
is valid, because that step is where subtle errors can creep in.

<a id="mdl-expectation-gradients-expectations-and-their-gradients" name="mdl-expectation-gradients-expectations-and-their-gradients"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Expectations as Integrals <a id="subsec_mdl-integration-in-probability" name="subsec_mdl-integration-in-probability"></a>

Before differentiating anything, let us fix our notation for densities and
expectations. The probability chapter develops both notions in detail
([Section 36.1](33_chapter_mdl-probability-statistics-01-random-variables.md#sec_mdl-random_variables)); here we restate them in the integral
language of the preceding section. A probability **density** on a domain
$\mathcal X$ is a nonnegative function whose total integral equals $1$:

$$
p(x)\ge 0, \qquad \int\_{\mathcal X} p(x)\\,dx = 1 .
$$

<p align="right">(34.7.1)</p>

<a id="eq_mdl-density" name="eq_mdl-density"></a>

The probability that a random variable $X$ with density $p$ lands in an
interval $[a, b]$ is the area under $p$ over that interval,
$P(a\le X\le b)=\int\_a^b p(x)\\,dx$ ([Section 36.1](33_chapter_mdl-probability-statistics-01-random-variables.md#sec_mdl-random_variables)). Because a
density measures probability per unit length rather than probability itself,
its value can exceed $1$; for example, the uniform density on $[0,\tfrac12]$
equals $2$ everywhere on its support. Our main running example is the
**standard normal** distribution $\mathcal N(0,1)$, whose density
$p(z)=e^{-z^2/2}/\sqrt{2\pi}$ is normalized by the Gaussian integral of
[Section 34.6](#sec_mdl-integral_calculus).

An **expectation** computes the weighted average of $X$, or of a function
$g(X)$, weighting each outcome by its probability density:

$$
\mathbb{E}[X] = \int\_{\mathcal X} x\\,p(x)\\,dx,
\qquad
\mathbb{E}[g(X)] = \int\_{\mathcal X} g(x)\\,p(x)\\,dx .
$$

<p align="right">(34.7.2)</p>

<a id="eq_mdl-expectation" name="eq_mdl-expectation"></a>

The expectation $\mathbb{E}[g(X)]$ is well defined whenever the integral
converges absolutely, $\int\_{\mathcal X}|g(x)|\\,p(x)\\,dx\lt \infty$. Heavy-tailed
distributions can violate this condition; the Cauchy density in exercise
[Heavy tails](#ex_mdl-integral-calculus-heavy-tails), for instance, has no finite
mean.

In deep learning, expectations rarely have closed-form expressions, and they
often live in thousands of dimensions where numerical quadrature on a grid is
out of the question. Instead, we draw independent samples $x\_1,\ldots,x\_n$ from
$p$ and form the sample average $\frac1n\sum\_{i=1}^n g(x\_i)$, known as the
*Monte Carlo* estimate. If a single sample $g(X)$ has standard deviation
$\sigma$, the Monte Carlo average has root-mean-square error $\sigma/\sqrt n$,
regardless of the dimension ([Monte Carlo Estimation](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-monte-carlo)). Both gradient
estimators in this section are Monte Carlo averages of this form. Because both
are unbiased for the same true gradient, they differ only in the spread of a
single sample, making the single-sample standard deviation $\sigma$ the natural
yardstick for comparing them.

### Differentiation under the Integral Sign <a id="differentiation-under-the-integral-sign" name="differentiation-under-the-integral-sign"></a>

#### The Swap <a id="the-swap" name="the-swap"></a>

Our toy loss $\ell(\theta)=\mathbb{E}[X^2]$ is an integral that varies with a
parameter $\theta$. In general, a parameter can affect an integral in two
places: through the limits of integration, which the fundamental theorem of
calculus ([Section 34.6](#sec_mdl-integral_calculus)) handles, or through the integrand itself.

When the limits of integration are fixed and only the integrand depends on
$\theta$, we differentiate by passing the derivative inside the integral:

$$
\frac{d}{d\theta} \int f(x, \theta)\\,dx
= \int \frac{\partial f}{\partial\theta}(x, \theta)\\,dx .
$$

<p align="right">(34.7.3)</p>

<a id="eq_mdl-diff-under-integral" name="eq_mdl-diff-under-integral"></a>

Geometrically, the rate of change of the total area equals the integral of the
pointwise rate of change of the height. We will refer to this exchange of
derivative and integral as the *swap*; both gradient estimators depend on it.
At first glance the identity looks harmless, since a derivative is a limit of
difference quotients, an integral is a limit of sums, and finite sums and
differences always commute. Yet exchanging two limits is never automatic and
requires regularity conditions. On a bounded interval of $x$, continuity of
$\partial\_\theta f$ in both variables is enough. On an unbounded domain, we
also need an integrable function of $x$ that dominates
$|\partial\_\theta f(x,\theta')|$ for all $\theta'$ near $\theta$ (an immediate
consequence of the dominated convergence theorem, quoted without proof from
(Folland, 1999)). For our running example $f(x,\theta)=x^2p\_\theta(x)$
with a normal density, such a dominating bound always exists because the
Gaussian tail decays faster than any polynomial grows.

#### The Leibniz Rule <a id="the-leibniz-rule" name="the-leibniz-rule"></a>

When the limits of integration also move with $\theta$, the plain swap is
incomplete and gives the wrong answer. The Leibniz rule supplies the missing
boundary terms: the interior change and the sweeping boundaries simply add
(Figure: The Leibniz rule for $f(x,\theta)=x/\theta$ on $\[0,\theta\]$, the…).

**Proposition (Leibniz rule).** Let $f$ and $\partial\_\theta f$ be continuous
on a region containing $\\{(x,\theta):x\in[a(\theta),b(\theta)]\\}$ for $\theta$
in an open interval, and let $a$ and $b$ be differentiable. Then

$$
\frac{d}{d\theta} \int\_{a(\theta)}^{b(\theta)} f(x, \theta)\\,dx
= \int\_{a(\theta)}^{b(\theta)} \frac{\partial f}{\partial\theta}(x,\theta)\\,dx
{} + f\bigl(b(\theta), \theta\bigr)\\,b'(\theta)
{} - f\bigl(a(\theta), \theta\bigr)\\,a'(\theta) .
$$

<p align="right">(34.7.4)</p>

<a id="eq_mdl-leibniz" name="eq_mdl-leibniz"></a>

**Proof.** Define $H(\alpha,\beta,\theta)=\int\_\alpha^\beta f(x,\theta)\\,dx$.
By the fundamental theorem of calculus, $\partial\_\beta H=f(\beta,\theta)$ and
$\partial\_\alpha H=-f(\alpha,\theta)$, while the swap on the bounded interval
$[\alpha,\beta]$ gives $\partial\_\theta H=\int\_\alpha^\beta\partial\_\theta f\\,dx$.
Since all three partial derivatives are continuous, the multivariable chain
rule ([Section 34.3](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-chain-rule-graphs)) applies to the composition
$\theta\mapsto H(a(\theta),b(\theta),\theta)$ and combines the three terms
weighted by $a'(\theta)$, $b'(\theta)$, and $1$. $\blacksquare$

![The Leibniz rule for $f(x,\theta)=x/\theta$ on $[0,\theta]$, the uniform example. When $\theta$ increases by $d\theta$, the integrand curve shifts to $f(\cdot,\theta+d\theta)$ (dashed; here it drops, so the hatched region represents lost area), while the right boundary moves outward and sweeps in a strip of height $f(b,\theta)$ and width $b'\\,d\theta$.](img/mdl-cal-leibniz-boundary.svg)

<a id="fig_mdl-leibniz-boundary" name="fig_mdl-leibniz-boundary"></a>

Ignoring the boundary term is not a minor inaccuracy; it can flip the sign of
the derivative. Suppose $X$ is uniform on $[0,\theta]$, with density $1/\theta$
on that interval. Its mean is
$\mathbb{E}[X]=\int\_0^\theta\frac x\theta\\,dx=\frac\theta2$, whose derivative
is $+\tfrac12$. Differentiating only the integrand gives
$\int\_0^\theta-\frac{x}{\theta^2}\\,dx=-\tfrac12$, which has the wrong sign.
Adding the upper boundary contribution
$f(\theta,\theta)\\,b'(\theta)=\frac\theta\theta\cdot1=1$ restores the true
derivative, $-\tfrac12+1=+\tfrac12$. Whenever the support of a distribution
depends on the parameter, the plain swap alone is not valid (exercise
[A moving support](#ex_mdl-integral-calculus-moving-support) works out $\mathbb{E}[X^2]$).

#### Log-Integral-Exp <a id="log-integral-exp" name="log-integral-exp"></a>

The swap also produces the continuous counterpart of the log-sum-exp function.
Applying the chain rule and [Eq. 34.7.3](#eq_mdl-diff-under-integral) to
$\log\int e^{\theta x}p(x)\\,dx$ yields

$$
\frac{d}{d\theta}\log\int e^{\theta x}p(x)\\,dx=\frac{\int x\\,e^{\theta x}p(x)\\,dx}{\int e^{\theta x}p(x)\\,dx}.
$$

The right-hand side is the mean of $x$ under the exponentially *tilted* density
proportional to $e^{\theta x}p(x)$. For the standard normal density, completing
the square via $\theta z-\tfrac12z^2=\tfrac12\theta^2-\tfrac12(z-\theta)^2$
shows that the tilted density is $\mathcal N(\theta,1)$ and that
$\log\mathbb{E}[e^{\theta Z}]=\theta^2/2$, whose derivative $\theta$ is indeed
the tilted mean. Just as the gradient of log-sum-exp is the softmax vector, the
gradient of log-integral-exp is an expectation. We will encounter this identity
again as the derivative $A'(\eta)$ of the log-partition function in
[Section 36.4](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#sec_mdl-exponential-family).

### Score-Function and Pathwise Gradients <a id="subsec_mdl-stochastic-gradient-estimators" name="subsec_mdl-stochastic-gradient-estimators"></a>

Applying the swap to an expected loss gives the integral
$\int g(x)\\,\partial\_\theta p\_\theta(x)\\,dx$. Unfortunately, we cannot estimate
this integral directly by Monte Carlo sampling: $\partial\_\theta p\_\theta$ is
not a probability density (it takes both positive and negative values and
integrates to zero), so we cannot draw samples from it. Two simple identities
rewrite this integral back into an expectation that samples can estimate.

#### The Score-Function Estimator <a id="the-score-function-estimator" name="the-score-function-estimator"></a>

Let $p\_{\boldsymbol\theta}$ be a density parameterized by
$\boldsymbol\theta$. Applying the chain rule to $\log p\_{\boldsymbol\theta}(x)$
yields the **log-derivative identity**:

$$
\nabla\_{\boldsymbol\theta}\\,p\_{\boldsymbol\theta}(x)=p\_{\boldsymbol\theta}(x)\\,\nabla\_{\boldsymbol\theta}\log p\_{\boldsymbol\theta}(x).
$$

<p align="right">(34.7.5)</p>

<a id="eq_mdl-log-derivative" name="eq_mdl-log-derivative"></a>

In words, the gradient of a density equals the density itself multiplied by the
gradient of its logarithm, a vector known as the **score**
$\nabla\_{\boldsymbol\theta}\log p\_{\boldsymbol\theta}$. Whenever the swap is
valid and the support of $p\_{\boldsymbol\theta}$ does not move with
$\boldsymbol\theta$, the score has expectation zero:
$\mathbb{E}[\nabla\_{\boldsymbol\theta}\log p\_{\boldsymbol\theta}(X)]=\int\nabla\_{\boldsymbol\theta}p\_{\boldsymbol\theta}\\,dx=\nabla\_{\boldsymbol\theta}\int p\_{\boldsymbol\theta}\\,dx=\nabla\_{\boldsymbol\theta}1=\mathbf 0$.
The uniform density on $[0,\theta]$ shows why fixed support is essential: its
score is $\partial\_\theta\log(1/\theta)=-1/\theta$, whose expectation is
$-1/\theta\ne0$, because differentiating $\int\_0^\theta p\_\theta(x)\\,dx=1$ also
picks up the boundary term $p\_\theta(\theta)=1/\theta$. The mean-zero property
of the score is also the starting point for Fisher information
([Section 36.6](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-maximum_likelihood)).

Multiplying [Eq. 34.7.5](#eq_mdl-log-derivative) by a function $g(x)$ that does not
depend on $\boldsymbol\theta$ and integrating gives the **score-function
identity**:

$$
\nabla\_{\boldsymbol{\theta}}\\,\mathbb{E}\_{X\sim p\_{\boldsymbol{\theta}}}[g(X)]
=\int g(x)\\,\nabla\_{\boldsymbol\theta}p\_{\boldsymbol\theta}(x)\\,dx
= \mathbb{E}\bigl[g(X)\\,\nabla\_{\boldsymbol{\theta}}\log
p\_{\boldsymbol{\theta}}(X)\bigr].
$$

<p align="right">(34.7.6)</p>

<a id="eq_mdl-score-function-gradient" name="eq_mdl-score-function-gradient"></a>

This identity turns the gradient of an expected loss back into an expectation
under $p\_{\boldsymbol\theta}$: each sample's loss $g(x)$ is weighted by how
strongly $\boldsymbol\theta$ increases that sample's log-probability. To
estimate it by Monte Carlo, we draw samples $x\_i\sim p\_{\boldsymbol\theta}$ and
average $g(x\_i)\nabla\_{\boldsymbol\theta}\log p\_{\boldsymbol\theta}(x\_i)$. In
reinforcement learning, this is the REINFORCE estimator of policy-gradient
methods ([Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient)) (Williams, 1992). (If $g$ also
depends directly on
$\boldsymbol\theta$, the product rule simply adds the term
$\mathbb{E}[\nabla\_{\boldsymbol\theta}g(X,\boldsymbol\theta)]$.)

Because the score has mean zero, we may subtract any constant **baseline** $b$
(independent of $x$) from $g(X)$ without biasing the estimator
([Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines)):
$\mathbb{E}[(g(X)-b)\nabla\_{\boldsymbol\theta}\log p\_{\boldsymbol\theta}(X)]=\mathbb{E}[g(X)\nabla\_{\boldsymbol\theta}\log p\_{\boldsymbol\theta}(X)]$.
Choosing $b$ well can substantially reduce the variance of the estimate.

#### The Pathwise Estimator <a id="the-pathwise-estimator" name="the-pathwise-estimator"></a>

The second identity restores the sample's memory of $\boldsymbol\theta$. Often,
a sample from $p\_{\boldsymbol\theta}$ can be generated by applying a
deterministic transformation $x=T\_{\boldsymbol\theta}(\mathbf z)$ to an
auxiliary noise variable $\mathbf z\sim q$ whose distribution does not depend
on $\boldsymbol\theta$. A normal random variable $\mathcal N(\mu,\sigma^2)$,
for instance, is simply $\mu+\sigma z$ with $z\sim\mathcal N(0,1)$. Rewriting
the expectation as an integral over $\mathbf z$ removes $\boldsymbol\theta$
from the density entirely, so the swap yields the **pathwise identity**:

$$
\nabla\_{\boldsymbol\theta}\\,
\mathbb{E}\_{X\sim p\_{\boldsymbol\theta}}[g(X)]
=\nabla\_{\boldsymbol\theta}\int g\bigl(T\_{\boldsymbol\theta}(\mathbf z)\bigr)\\,q(\mathbf z)\\,d\mathbf z
=\mathbb{E}\_{\mathbf z\sim q}
\Bigl[\nabla\_{\boldsymbol\theta}\\,
 g\bigl(T\_{\boldsymbol\theta}(\mathbf z)\bigr)\Bigr].
$$

<p align="right">(34.7.7)</p>

<a id="eq_mdl-pathwise-gradient" name="eq_mdl-pathwise-gradient"></a>

Instead of differentiating the density, this estimator differentiates right
through the sample: automatic differentiation traces the path from
$\boldsymbol\theta$ through $T\_{\boldsymbol\theta}$ into $g$. Known as the
*reparameterization trick*, this is how variational autoencoders backpropagate
through Gaussian latent variables
(Kingma & Welling, 2014; Rezende, 2014). The estimator itself is
older: the simulation literature had long used it under the names pathwise
and infinitesimal-perturbation derivative
(Mohamed et al., 2020). Valid use
requires $T\_{\boldsymbol\theta}$ to be differentiable in $\boldsymbol\theta$,
$g$ to be differentiable along the path (a Lipschitz $g$ suffices when $X$ has
a continuous density), and an integrable dominating bound for the swap. Notice
that no boundary term ever appears, even if the support of $X$ moves with
$\boldsymbol\theta$, because the integral is taken over $\mathbf z$ whose
density $q$ stays fixed.

The differentiability requirement on $g$ is not a technicality we can ignore.
Consider the step function $g(x)=\mathbf{1}(x\gt 0)$, which equals $1$ for
positive $x$ and $0$ otherwise, with $X=\theta+z$. The true expectation
$\mathbb{E}[g(X)]=P(z\gt -\theta)$ has derivative
$\varphi(\theta)=e^{-\theta^2/2}/\sqrt{2\pi}$, which evaluates to about $0.13$
at $\theta=1.5$. Yet the pathwise sample $\partial\_\theta\mathbf{1}(\theta+z\gt 0)$
is $0$ for every $z$ except the single point $z=-\theta$ (an event of
probability zero), so the pathwise estimator returns $0$ with probability $1$.
By contrast, the score-function sample $\mathbf{1}(x\gt 0)\\,z$ has expectation
$\int\_{-\theta}^\infty z\\,\varphi(z)\\,dz=\bigl[-\varphi(z)\bigr]\_{-\theta}^\infty=\varphi(\theta)$,
recovering the exact derivative. Because the score-function estimator never
differentiates through $g$ or the sampling step, it applies equally well to
discontinuous losses and to discrete distributions such as Bernoulli or
categorical choices, where no differentiable path from $\boldsymbol\theta$ to
the sample exists.

#### The Two Estimators Compared <a id="the-two-estimators-compared" name="the-two-estimators-compared"></a>

We now have two unbiased estimators of the same derivative, and our running
example $\ell(\theta)=\mathbb{E}[X^2]$ with $X=\theta+z$ is simple enough to
compute the variance of both by hand. For the pathwise estimator, a single
sample contributes $\partial\_\theta(\theta+z)^2 = 2X$, whose variance is
$\textrm{Var}(2X)=4$. For the score-function estimator, the score of the normal
location family is $\partial\_\theta\log p\_\theta(X)=X-\theta=z$, so one sample
contributes $X^2z$, or $(X^2-b)z$ when using a baseline $b$. To find the
variance of $X^2z$, we use the standard normal moments $\mathbb{E}[z^2]=1$,
$\mathbb{E}[z^4]=3$, and $\mathbb{E}[z^6]=15$, all of which follow from Stein's
identity $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\\,g(Z)]$
([Integration by Parts](#subsec_mdl-integration-by-parts)). By symmetry, all odd powers of $z$
vanish in the second moment:

$$
\mathbb{E}\bigl[(\theta+z)^4z^2\bigr]=\theta^4\\,\mathbb{E}[z^2]+6\theta^2\\,\mathbb{E}[z^4]+\mathbb{E}[z^6]=\theta^4+18\theta^2+15.
$$

Subtracting the squared mean $(2\theta)^2$ leaves a variance of
$\theta^4+14\theta^2+15$. The variance-minimizing constant baseline turns out
to be $b^\star=\theta^2+3$, reducing the variance to $8\theta^2+6$ (exercise
[Estimator variance for a quartic](#ex_mdl-integral-calculus-quartic-estimators)). At $\theta=1.5$, the
three single-sample standard deviations are $2$ for the pathwise estimator,
$7.18$ for the plain score-function estimator, and $4.90$ for the
score-function estimator with the optimal baseline. Although the baseline
helps noticeably, it cannot close the gap for this loss, since $8\theta^2+6\gt 4$
for every $\theta$.

Let us test all three closed-form predictions in a single Monte Carlo
simulation. Because the pathwise derivative is simply $2x\_i$, we do not even
need automatic differentiation here. If our algebra is right, the three sample
standard deviations should land near $2$, $7.18$, and $4.90$, and each sample
mean should fall within a few standard errors $\mathrm{sd}/\sqrt n$ of the
true derivative $3$.

<a id="mdl-integral-calculus-score-function-and-pathwise-gradients-1" name="mdl-integral-calculus-score-function-and-pathwise-gradients-1"></a>

```python
theta, n = 1.5, 200_000
z = np.random.default_rng().standard_normal(n)     # noise, independent of theta
x = theta + z                                      # samples of N(theta, 1)
pathwise = 2 * x                                   # d/dtheta (theta + z_i)^2
score = x**2 * z                                   # g(x) times the score x - theta
baseline = (x**2 - (theta**2 + 3)) * z             # with the optimal baseline
exact_sd = {'pathwise': 2, 'score': math.sqrt(theta**4 + 14 * theta**2 + 15),
            'score+baseline': math.sqrt(8 * theta**2 + 6)}
print(f'true derivative 2*theta = {2 * theta}')
for name, s in zip(exact_sd, [pathwise, score, baseline]):
    print(f'{name:15s} mean={s.mean():.4f}  sd={s.std():.3f} '
          f'(exact {exact_sd[name]:.3f})  se={s.std() / math.sqrt(n):.4f}')
```

In typical runs, all three means lie within a couple of standard errors of $3$,
and the empirical standard deviations match the closed-form predictions to
within a few percent. For a fixed sample budget, the pathwise estimate is about
$3.6$ times more accurate than the plain score-function estimate; equivalently,
the plain score-function estimator needs roughly thirteen times as many samples
to reach the same precision.

It would be a mistake, however, to conclude that the pathwise estimator always
has lower variance. Consider an oscillating loss $g(x)=\sin(\omega x)$, for
which the true derivative of the expectation is
$\omega\cos(\omega\theta)e^{-\omega^2/2}$. The pathwise sample
$\omega\cos(\omega X)$ scales with the frequency $\omega$ and has standard
deviation close to $\omega/\sqrt2$, whereas the score-function sample
$\sin(\omega X)\\,z$ has standard deviation at most
$\sqrt{\mathbb{E}[z^2]}=1$ because $|\sin|\le1$. Whenever an integrand
oscillates rapidly, its derivative can be huge even while its values remain
bounded. Let us compare the two estimators at $\omega=1$ and $\omega=3$,
reusing the samples already drawn.

<a id="integral-score-wins" name="integral-score-wins"></a>

```python
for omega in [1, 3]:
    true = omega * math.cos(omega * theta) * math.exp(-omega**2 / 2)
    path, score = omega * np.cos(omega * x), np.sin(omega * x) * z
    print(f'omega={omega}  true={true:+.4f}  pathwise {path.mean():+.4f} '
          f'(sd {path.std():.2f})  score {score.mean():+.4f} (sd {score.std():.2f})')
```

Even at $\omega=1$, the score-function estimator already has the smaller spread
(about $0.5$ versus $0.7$), and at $\omega=3$ it wins by a factor of three
(about $0.7$ versus $2.1$). Both sample means agree with the exact derivatives
within a few standard errors.

Neither estimator dominates in every problem. The pathwise estimator
differentiates $g$, so its variance grows whenever $g'$ is large; the
score-function estimator multiplies $g$ by the score, so its variance grows
whenever $g$ itself is large. In both cases, the single-sample standard
deviation $\sigma$ governs how many samples are needed for a given accuracy.
Because $\sigma$ also depends on the distribution from which we draw samples,
choosing a proposal distribution that makes $\sigma$ small leads directly to
importance sampling, which we take up in [Section 36.8](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation).

### Summary <a id="summary-7" name="summary-7"></a>

When a model's parameters govern the distribution of its samples, the gradient
of an expected loss must be rewritten as an expectation before Monte Carlo
sampling can estimate it. Both ways of doing so pass the derivative inside the
integral, a step that requires an integrable dominating bound and, whenever the
limits of integration move with the parameter, the boundary terms of the
Leibniz rule. The score-function identity differentiates the log-density; it
works for arbitrary losses $g$ and discrete random variables, though its
samples scale with the magnitude of $g$ and can be noisy without a good
baseline. The pathwise identity differentiates through a reparameterized
sample; it requires a differentiable $g$ and often, though not always, achieves
much lower variance. Because both estimators have root-mean-square error
$\sigma/\sqrt n$ ([Monte Carlo Estimation](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-monte-carlo)), the single-sample standard
deviation $\sigma$ decides which one is preferable for a given problem.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_mdl-integral-calculus-moving-support" name="ex_mdl-integral-calculus-moving-support"></a>**A moving support.** Let $X$ be uniform on $[0,\theta]$ with
   $\theta\gt 0$, so that
   $\ell(\theta)=\mathbb{E}[X^2]=\int\_0^\theta \tfrac{x^2}{\theta}\\,dx=\tfrac{\theta^2}{3}$
   and $\ell'(\theta)=\tfrac{2\theta}{3}$.
    1. Differentiate $\ell$ with the Leibniz rule [Eq. 34.7.4](#eq_mdl-leibniz).
       Which part of the result does the plain swap
       [Eq. 34.7.3](#eq_mdl-diff-under-integral) produce, and which part does it
       miss?
    1. On the support, $\log p\_\theta(x)=-\log\theta$. Compute the
       expectation of the score-function estimator
       $X^2\\,\partial\_\theta\log p\_\theta(X)$
       of [Eq. 34.7.6](#eq_mdl-score-function-gradient). Then let $g$ be continuous
       on $[0,\infty)$. Show that the mean of
       $g(X)\\,\partial\_\theta\log p\_\theta(X)$ equals the plain swap
       [Eq. 34.7.3](#eq_mdl-diff-under-integral) applied to
       $\mathbb{E}[g(X)]=\int\_0^\theta g(x)\\,p\_\theta(x)\\,dx$. What is its
       bias as an estimate of $\frac{d}{d\theta}\mathbb{E}[g(X)]$, in terms
       of $g(\theta)$ and $\theta$?
    1. Write $X=\theta U$ with $U$ uniform on $[0,1]$ and compute the
       expectation of the pathwise estimator
       of [Eq. 34.7.7](#eq_mdl-pathwise-gradient). Why does it need no boundary term,
       although the support of $X$ moves with $\theta$?

1. <a id="ex_mdl-integral-calculus-quartic-estimators" name="ex_mdl-integral-calculus-quartic-estimators"></a>[code] **Estimator variance for a quartic.** ● Let
   $X\sim\mathcal N(\theta,1)$, write $X=\theta+z$, and let
   $s(X)=\partial\_\theta\log p\_\theta(X)=z$ be the score.
    1. Take $g(X)=X^4$, so that
       $\frac{d}{d\theta}\mathbb{E}[X^4]=4\theta^3+12\theta$. Derive the
       single-sample pathwise estimator from
       [Eq. 34.7.7](#eq_mdl-pathwise-gradient) and the single-sample score-function
       estimator from [Eq. 34.7.6](#eq_mdl-score-function-gradient). Use the
       identity of exercise
       [Gaussian normalizers and moments](#ex_mdl-integral-calculus-gaussian-normalizers) (b) to show
       that both have mean $4\theta^3+12\theta$.
    1. For a constant baseline $b$, show that the variance of
       $(g(X)-b)\\,s(X)$ is minimized by
       $b^\star=\mathbb{E}[g(X)s(X)^2]/\mathbb{E}[s(X)^2]$. For $g(X)=X^2$ show
       that $b^\star=\theta^2+3$, and use $\mathbb{E}[z^2]=1$,
       $\mathbb{E}[z^4]=3$, $\mathbb{E}[z^6]=15$ to derive the three variances
       $4$, $\theta^4+14\theta^2+15$ and $8\theta^2+6$ that the text quotes.
    1. Evaluate $b^\star$ for $g(X)=X^4$. With $10^6$ samples at
       $\theta\in\\{0,1,2\\}$, estimate the standard deviations of the
       pathwise estimator, the score-function estimator, and the
       score-function estimator with the baseline. For which $\theta$ is the
       baseline's gain largest, and does it ever close the gap to the
       pathwise estimator? Explain the ordering from the sizes of $g'$ and
       of $g$.
    1. Take $g(x)=\mathbf{1}(x\gt 0)$ at $\theta=1.5$. The text shows that the
       pathwise estimator is $0$ for almost every sample, while the
       score-function estimator $\mathbf{1}(x\gt 0)\\,z$ has the correct mean
       $\varphi(\theta)=0.1295$. Verify both by simulation.

1. <a id="ex_mdl-integral-calculus-coin-flip" name="ex_mdl-integral-calculus-coin-flip"></a>[extended] **Gradients through a coin flip.** ●● When $x$ is a discrete
   choice there is no differentiable path from $\theta$ to the sample, so
   the pathwise estimator does not exist. Continuous relaxations such as
   Gumbel-softmax (Jang et al., 2017; Maddison et al., 2017) create a
   differentiable surrogate, and straight-through estimators
   (Bengio et al., 2013) use the hard sample in the forward
   pass and the surrogate in the backward pass; both are biased for the
   original objective. This problem measures that bias.
   Tucker et al. (2017) illustrate it on a toy problem. A
   single Bernoulli variable $b\in\\{0,1\\}$ has $P(b=1)=\sigma(\theta)$ for a
   logit $\theta$, and the objective is $\ell(\theta)=\mathbb{E}[(b-t)^2]$ with
   target $t=0.45$. Let $U$ be uniform on $(0,1)$, let
   $\zeta=\log U-\log(1-U)$, and, for a temperature $\tau\gt 0$, let
   $z=\sigma\bigl((\theta+\zeta)/\tau\bigr)$, the two-class case of the
   Gumbel-softmax relaxation.
    1. Compute $\ell(\theta)$ and $\ell'(\theta)$ in closed form. Which probability
       $\sigma(\theta)$ minimizes $\ell$, and does a finite $\theta$ attain it?
    1. Show that $b=\mathbf{1}(z\gt \tfrac12)$ satisfies $P(b=1)=\sigma(\theta)$
       for every $\tau$.
    1. Implement three single-sample estimators of $\ell'(\theta)$: REINFORCE
       [Eq. 34.7.6](#eq_mdl-score-function-gradient) with the baseline
       $\ell(\theta)$; the relaxed estimator $\frac{d}{d\theta}(z-t)^2$; and the
       straight-through estimator $2(b-t)\frac{dz}{d\theta}$, which uses the
       hard sample in the loss and the relaxed sample in the derivative.
       Tabulate the mean and the standard deviation of each estimator
       against $\ell'(\theta)$ for $\theta\in\\{-2,0,2\\}$ and
       $\tau\in\\{1,0.5,0.1\\}$. How does the bias of each estimator depend on
       $\theta$ and $\tau$?
    1. Run stochastic gradient descent on $\theta$ from $\theta=0$ with step
       size $1$ for $5000$ steps with REINFORCE and with the relaxed and
       straight-through estimators at each $\tau$, replacing the REINFORCE
       baseline by an exponential moving average of past losses.
       Plot $\ell(\theta)$ along each run. Compute the relaxed objective
       $R\_\tau(\theta)=\mathbb{E}[(z-t)^2]$ by quadrature over $U$, and compare
       its minimizer with the values of $\theta$ at which the relaxed runs
       settle. How does lowering $\tau$ trade the bias of the relaxed
       estimator against its variance?

[Discussions](https://d2l.discourse.group/t/36878)

## Further Reading <a id="sec_mdl-calculus-further-reading" name="sec_mdl-calculus-further-reading"></a>

Throughout this chapter, we proved our main results under clean assumptions
that deep learning practice routinely bends: a ReLU network is full of sharp
kinks, a reverse-mode tape can easily outgrow GPU memory, and a
thousand-dimensional integral cannot be placed on a grid. The short notes
below summarize what happens when those assumptions break down, followed by a
curated list of textbooks, courses, and tutorials covering the chapter's core
material. Two topics bear directly on everyday training and are worth reading
first: conservative fields, which explain in what sense backpropagation
through kinks is still valid, and recursive checkpointing, which keeps memory
manageable on long computations. Nothing elsewhere in the book depends on this
section.

### Derivatives at Kinks <a id="derivatives-at-kinks" name="derivatives-at-kinks"></a>

#### Conservative Fields <a id="conservative-fields" name="conservative-fields"></a>

As [Section 34.1](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus) illustrates, adopting the
standard convention $\mathrm{ReLU}'(0)=0$ leads to a curious anomaly: if we
write the identity function as $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)=x$,
backpropagation returns slope $0$ at $x=0$, a number that is neither the true
derivative nor even a valid subgradient of $x$. Classical subdifferentials
cannot explain this behavior, because their sum and chain rules hold only as
set inclusions once the constituent functions are no longer convex. To close
this gap, Bolte & Pauwels (2021) introduce *conservative fields*,
set-valued generalizations of the derivative that obey the chain rule by
construction and agree with the ordinary gradient everywhere outside a set of
measure zero. Backpropagation with any fixed choice of slope at each kink
always returns an element of such a field. And why is the exceptional set of
kinks harmlessly small? By Rademacher's theorem (Rademacher, 1919), every
Lipschitz function on $\mathbb R^n$ is differentiable almost everywhere, so
the kinks of a ReLU network's loss occupy a set of measure zero.

The same work settles the practical question of whether stochastic gradient
descent driven by these backpropagation values still converges. For losses
built from standard neural network layers, assuming bounded iterates and the
usual conditions on step sizes and gradient noise, the iterates converge to
the set of critical points where the conservative field contains zero. That
guarantee holds in exact arithmetic, whereas in finite-precision floating
point, iterates actually land on kinks.
[Section 34.1](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus) reports how often this occurs across
three numerical precisions, as measured by
Bertoin et al. (2021) and corrected in their 2023
erratum, and shows how little the choice of $\mathrm{ReLU}'(0)$ ends up
affecting training.

#### Subgradient Methods <a id="subgradient-methods" name="subgradient-methods"></a>

Smooth optimization relies on the descent lemma, which guarantees that a small
step against the gradient lowers the objective. Nonsmooth functions break that
guarantee: at the minimum of $|x|$, the valid subgradient $\tfrac12$ actually
points uphill, as shown in [Section 34.1](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus).
Remarkably, the subgradient method converges anyway, because its analysis
tracks the Euclidean distance to a minimizer rather than the objective value
itself. With diminishing step sizes satisfying $\sum\_t\eta\_t=\infty$ and
$\sum\_t\eta\_t^2\lt \infty$, the best objective value seen so far converges to the
minimum. Obtaining the optimal convergence rate calls for a different schedule:
for a convex function whose subgradients have norm at most $G$, starting at
distance $R$ from a minimizer, a constant step size $R/(G\sqrt T)$ brings the
best of $T$ iterates within $RG/\sqrt T$ of the minimum. When the dimension
exceeds $T$, no method relying solely on subgradients can improve on this rate
by more than a constant factor (Nesterov, 2018). For a systematic
development of subdifferential calculus, including exact conditions under
which the sum rule holds with equality, see Rockafellar (1970).

### Derivatives of Vector and Matrix Maps <a id="derivatives-of-vector-and-matrix-maps" name="derivatives-of-vector-and-matrix-maps"></a>

#### The Mean Value Theorem for Vector-Valued Maps <a id="the-mean-value-theorem-for-vector-valued-maps" name="the-mean-value-theorem-for-vector-valued-maps"></a>

In one dimension, the mean value theorem of
[Section 34.1](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus) guarantees an intermediate point
$\xi$ such that $f(b)-f(a)=f'(\xi)(b-a)$. It is tempting to assume the same
equality holds for vector-valued curves
$\boldsymbol\gamma:\mathbb R\to\mathbb R^n$, but it fails completely. Take the
unit circle $\boldsymbol\gamma(t)=(\cos t,\sin t)$: after a full turn at
$t=2\pi$, the curve returns to its starting point so
$\boldsymbol\gamma(2\pi)-\boldsymbol\gamma(0)=\mathbf 0$, yet the velocity
$\boldsymbol\gamma'(\xi)$ has unit length and is never $\mathbf 0$ for any
$\xi$. What survives in higher dimensions is only the *mean value inequality*,
$\\|\boldsymbol\gamma(b)-\boldsymbol\gamma(a)\\|\le\sup\_\xi\\|\boldsymbol\gamma'(\xi)\\|\\,|b-a|$
(Theorem 5.19 of Rudin (1976)). Fortunately, the Taylor bounds in
[Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus) never need a vector version of the
theorem, because they restrict a scalar-valued loss to a line segment, where
the ordinary one-variable theorem applies directly.

#### Jacobians of Matrix-Valued Maps <a id="jacobians-of-matrix-valued-maps" name="jacobians-of-matrix-valued-maps"></a>

In [Section 34.4](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus), we differentiate scalar losses, so every
gradient conveniently has the same shape as its matrix variable. Once we
differentiate a matrix-valued function with respect to a matrix input, however,
the full derivative becomes a four-index array. A standard way to keep the
algebra linear and familiar is to flatten both matrices with the column-stacking
operator $\mathrm{vec}$, turning the four-index tensor into an ordinary
Jacobian matrix. Under this flattening, a matrix differential
$d\mathbf F=\mathbf A\\,d\mathbf X\\,\mathbf B$ becomes
$d\mathrm{vec}\mathbf F=(\mathbf B^\top\otimes\mathbf A)\\,d\mathrm{vec}\mathbf X$,
and the chain rule simply multiplies Kronecker products. Giles (2008b)
provides a handy catalog of forward and reverse differentiation rules for
matrix products, inverses, determinants, and standard matrix decompositions.

### Automatic Differentiation <a id="automatic-differentiation" name="automatic-differentiation"></a>

#### Optimal Jacobian Accumulation <a id="optimal-jacobian-accumulation" name="optimal-jacobian-accumulation"></a>

As [Section 34.4](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus) shows, simply changing the order in which
we multiply a chain of Jacobians can alter the computational cost by roughly a
factor of the layer width. For a straight chain of $K$ factors, finding the
cheapest parenthesization is the classical matrix-chain multiplication problem,
which dynamic programming solves in $O(K^3)$ time. A general computation graph
with branches and skip connections opens up a much larger space of elimination
orders: each intermediate node can be eliminated by multiplying the partial
derivatives on its incoming and outgoing edges, in any sequence. Finding the
elimination order with the fewest multiplications turns out to be NP-complete
(Naumann, 2008). Deep learning frameworks therefore do not attempt global
optimization of the elimination order; instead, they provide forward mode,
reverse mode, and their compositions, leaving the choice of mode to the user.
Griewank & Walther (2008) develop vertex, edge, and face elimination in
full generality and review the heuristics used by derivative compilers.

#### Recursive Checkpointing <a id="recursive-checkpointing" name="recursive-checkpointing"></a>

The one-level checkpointing scheme in
[Section 34.5](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus-autodiff) reduces peak activation memory to
$T/s+s$ stored states, reaching $2\sqrt T$ at the optimal block size $s$ at the
cost of one extra forward pass (Chen et al., 2016). For very long
sequences or unrolled iterative solvers, even $O(\sqrt T)$ memory can be too
much. Applying the same idea recursively inside each recomputed segment brings
memory all the way down to $O(\log T)$ while requiring $O(T\log T)$
recomputation (Griewank, 1992). When every step has the same cost,
Griewank's binomial checkpointing schedule is provably optimal for any fixed
memory budget (Griewank & Walther, 2008). In practice,
checkpointing utilities implement one level of
checkpointing per marked block.

PyTorch provides `torch.utils.checkpoint`.

#### Taylor Mode <a id="taylor-mode" name="taylor-mode"></a>

Computing a $k$-th directional derivative by nesting forward-mode automatic
differentiation $k$ times is wasteful, because each nesting doubles the state
and carries $2^k$ components per value. *Taylor mode* avoids this exponential
blow-up by replacing dual numbers with truncated power series
$a\_0+a\_1\varepsilon+\cdots+a\_k\varepsilon^k$ subject to $\varepsilon^{k+1}=0$.
Each elementary operation propagates all $k+1$ coefficients in a single pass:
multiplication convolves the two coefficient sequences in $O(k^2)$ operations,
and transcendental functions such as $\exp$, $\log$, and $\sin$ follow from
recurrences of the same $O(k^2)$ cost (Griewank & Walther, 2008). The
exercise on computing second derivatives in one forward pass in
[Section 34.5](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus-autodiff) is the $k=2$ case.

#### Forward Gradients <a id="forward-gradients" name="forward-gradients"></a>

Reverse-mode differentiation requires storing a tape of intermediate values,
whereas forward mode avoids the tape but requires one pass per input parameter.
Baydin et al. (2022) sidestep both costs by running a
single forward pass along a random Gaussian tangent
$\mathbf v\sim\mathcal N(\mathbf 0,\mathbf I)$ and taking
$(\nabla\ell^\top\mathbf v)\\,\mathbf v$ as a stochastic gradient estimate.
Because $\mathbb{E}[\mathbf v\mathbf v^\top]=\mathbf I$, the estimate is
unbiased, and for $n$ parameters its mean squared error is
$(n+1)\\|\nabla\ell\\|^2$. The
memory tape disappears completely, but the trade-off is stark: the typical
estimation error is roughly $\sqrt n$ times the norm of the true gradient,
which is manageable for small models yet prohibitive at modern neural network
scales.

### Integration <a id="integration" name="integration"></a>

#### The Lebesgue Integral <a id="the-lebesgue-integral" name="the-lebesgue-integral"></a>

The Riemann integral partitions the domain into intervals, a strategy that
breaks down on wildly discontinuous functions: as shown in
[Section 34.6](#sec_mdl-integral_calculus), the indicator of the rational numbers has
tagged sums that never settle, and even a pointwise limit of
Riemann-integrable functions need not remain Riemann integrable. Lebesgue's
insight is to slice the range instead of the domain: measure the size of the
set where $f$ exceeds each height level, and add up those measures. Sets of
measure zero, such as the rational numbers or the ray $\theta=0$ in polar
coordinates, contribute nothing at all, so the indicator of the rationals
cleanly integrates to $0$. Both [Section 34.6](#sec_mdl-integral_calculus) and
[Section 34.7](#sec_mdl-expectation-gradients) invoke three workhorse theorems of
this theory without proof: Fubini–Tonelli, the $n$-dimensional change of
variables, and differentiation under an integral over an infinite domain. All
three rest on the monotone and dominated convergence theorems, which specify
when a limit may be swapped with an integral: if $f\_k\to f$ pointwise and
$|f\_k|\le g$ for a single integrable function $g$, then $\int f\_k\to\int f$
(Folland, 1999).

#### Quasi-Monte Carlo <a id="quasi-monte-carlo" name="quasi-monte-carlo"></a>

In [Monte Carlo Estimation](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-monte-carlo), we compared a second-order grid, whose
error decays as $N^{-2/d}$, with Monte Carlo integration, whose error decays
as $N^{-1/2}$ regardless of dimension. Purely random samples, however,
inevitably leave accidental clumps and empty gaps. *Low-discrepancy* point
sets (such as Sobol sequences, Halton sequences, and lattice rules) are
constructed to fill the unit cube far more evenly, achieving an error of
$O(N^{-1}(\log N)^d)$ for integrands of bounded variation (in the sense of
Hardy and Krause). Taken purely as a worst-case guarantee, this bound is
sobering: ignoring constants, it drops below $N^{-1/2}$ only past several
thousand points for $d=2$ and past $10^{15}$ points for $d=5$. In practice,
quasi-Monte Carlo still frequently outperforms ordinary Monte Carlo even in
high dimensions, usually because real integrands depend primarily on a small
number of effective coordinates at a time. Because a deterministic point set
provides no built-in error bar, *randomized quasi-Monte Carlo* randomly shifts
or scrambles the points so that independent replicates yield an unbiased
variance estimate. Owen (2013) covers both deterministic and randomized
methods in Chapters 15–17.

#### Gradient Estimators beyond Score and Pathwise <a id="gradient-estimators-beyond-score-and-pathwise" name="gradient-estimators-beyond-score-and-pathwise"></a>

In [Section 34.7](#sec_mdl-expectation-gradients), we derived the score-function and
pathwise estimators and reduced the variance of the score-function estimator
using a constant baseline. More sophisticated control variates exploit the
structure of the model itself: REBAR (Tucker et al., 2017)
subtracts the pathwise gradient of a continuous relaxation from the
score-function estimator and adds back its analytic expectation, lowering
variance while keeping the estimator unbiased for discrete random variables.
The continuous relaxations themselves, such as Gumbel-softmax
(Jang et al., 2017; Maddison et al., 2017) and straight-through
estimators (Bengio et al., 2013), offer low variance at the
cost of introducing bias relative to the original discrete objective. A third
approach, *measure-valued derivatives*, expresses the derivative of a
probability density as a scaled difference of two densities and estimates the
gradient by sampling from both. Mohamed et al. (2020) unite
all three families in a single framework and spell out the conditions under
which each applies.

### Books, Courses, and Tutorials <a id="books-courses-and-tutorials" name="books-courses-and-tutorials"></a>

**Books**

- [Mathematics for Machine Learning](https://mml-book.github.io/) by Deisenroth, Faisal, and Ong: Chapter 5 ("Vector Calculus") covers gradients, Jacobians, and the chain rule for machine learning ([Section 34.1](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus) and [Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus)).
- [Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/) by Gilbert Strang (MIT OpenCourseWare): a free textbook whose chapters on integrals, the fundamental theorem, and multiple integrals accompany [Section 34.6](#sec_mdl-integral_calculus).
- [The Matrix Cookbook](https://archive.org/details/imm3274) by Petersen and Pedersen: a reference table of matrix-derivative identities useful for checking results derived by the differential method ([Section 34.4](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus)).
- [Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation](https://epubs.siam.org/doi/book/10.1137/1.9780898717761) by Griewank and Walther, and [The Art of Differentiating Computer Programs](https://epubs.siam.org/doi/book/10.1137/1.9781611972078) by Naumann: the standard monographs on forward and reverse mode, VJPs and JVPs, checkpointing, and derivative compilers ([Section 34.5](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus-autodiff)).

**Courses and Tutorials**

- [Essence of Calculus](https://www.3blue1brown.com/topics/calculus) by 3Blue1Brown, [Single Variable Calculus (18.01SC)](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/), and [Multivariable Calculus (18.02SC)](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) on MIT OpenCourseWare.
- [Matrix Calculus for Machine Learning and Beyond (18.S096)](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/) by Edelman and Johnson (MIT OCW), [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/) by Parr and Howard, and [matrixcalculus.org](https://www.matrixcalculus.org/) by Laue, Mitterreiter, and Giesen.
- [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/) by Christopher Olah, [Automatic Differentiation in Machine Learning: a Survey](https://www.jmlr.org/papers/volume18/17-468/17-468.pdf) by Baydin et al., [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) and [Autodidax](https://docs.jax.dev/en/latest/autodidax.html) in the JAX documentation ([Section 34.5](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus-autodiff)), and [Monte Carlo Gradient Estimation in Machine Learning](https://jmlr.org/papers/v21/19-346.html) by Mohamed et al. for the score-function (REINFORCE) estimator, pathwise reparameterization, and variance reduction with control variates ([Section 34.7](#sec_mdl-expectation-gradients)).

[Discussions](https://d2l.discourse.group/t/36858)
