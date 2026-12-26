# Optimization — Part 1 of 9

Part 1 of 9 of [Optimization](32_chapter_mdl-optimization.md).

## Notation <a id="notation" name="notation"></a>

Throughout this chapter, we follow the conventions summarized in
[Table: Symbols of the optimization chapter](#tab_mdl-opt-notation). Each section restates the symbols it uses
most, and notation specific to a single section is introduced where it first
appears.

Symbols of the optimization chapter. A star $\star$ marks an optimum and an asterisk $\ast$ a convex conjugate. Matrices are bold.

<a id="tab_mdl-opt-notation" name="tab_mdl-opt-notation"></a>

| Symbol | Meaning |
|:--|:--|
| $f$, $\ell(\mathbf{w})$ | objective; training loss as a function of the weights |
| $\mathbf{x}^\star$, $f^\star$ | a minimizer and the minimum value |
| $\nabla f$, $\nabla^2 f$, $\mathbf{g}\_k$ | gradient, Hessian; the gradient (or a stochastic gradient) used at step $k$ |
| $L$, $\mu$ | smoothness and strong-convexity constants, $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ |
| $\kappa = L/\mu$; $\kappa(\mathbf{A})$ | condition number of the problem; of a matrix, $\sigma\_{\max}(\mathbf{A})/\sigma\_{\min}(\mathbf{A})$ |
| $\lambda\_i$, $\lambda\_{\max}(\mathbf{A})$ | eigenvalues of a Hessian or of a quadratic's matrix $\mathbf{A}$ |
| $\eta$, $\beta$ | step size (learning rate); momentum coefficient |
| $k$, $t$ | iteration index; optimizer step in the adaptive methods |
| $\epsilon$ | target accuracy; in Adam, the constant that keeps a division finite |
| $n$, $d$, $\mathcal{B}$, $b$ | number of examples; number of variables; a minibatch and its size |
| $\boldsymbol{\Sigma}$ | covariance of a per-example gradient |
| $\mathbf{m}\_t$, $\mathbf{v}\_t$; $\beta\_1$, $\beta\_2$ | Adam's first- and second-moment estimates; their decay rates |
| $\mathbf{P}$ | preconditioner: the step is $-\eta\\,\mathbf{P}^{-1}\mathbf{g}$ |
| $g\_i$, $h\_j$ | inequality constraints $g\_i(\mathbf{x}) \le 0$; equality constraints $h\_j(\mathbf{x}) = 0$ |
| $\lambda$, $\nu$ | multipliers of inequality and equality constraints; $\lambda$ also weights the decay term $\tfrac{\lambda}{2}\\|\mathbf{w}\\|^2$ |
| $\mathcal{L}$, $q$ | Lagrangian; dual function |
| $p^\star$, $d^\star$ | optimal values of the primal and the dual problem |
| $f^\ast$ | convex conjugate of $f$ |
| $\Pi\_C$, $\mathrm{prox}\_\psi$ | Euclidean projection onto a set $C$; proximal operator of $\psi$ |
| $u$, $\varepsilon\_{\mathrm{mach}}$ | unit roundoff and machine epsilon of a floating-point format, $u = \varepsilon\_{\mathrm{mach}}/2$ |

## Gradient Descent and Curvature <a id="sec_mdl-gradient-based-optimization" name="sec_mdl-gradient-based-optimization"></a>

In practice, a learning rate is usually chosen by trial and error: we pick a
value, watch the loss, and turn it down if training blows up. Because every
step moves opposite the gradient of the loss, the gradient fixes the direction
and the learning rate sets only the distance. Yet a poor choice of distance
turns training either painfully slow or unstable. How far can we trust a step
along the gradient, and how many iterations does that limit force upon us?

A function of just two variables already exposes the difficulty. Consider the
elliptical bowl $f(x, y) = \tfrac12(x^2 + 10\\,y^2)$, which curves ten times
more steeply along $y$ than along $x$, and start at $(2, 1)$, where $f = 7$
and $\nabla f = (2, 10)$. Taking a step of size $\eta$ against the gradient
lands at $(2 - 2\eta,\\, 1 - 10\eta)$. With $\eta = 0.01$, the loss barely
budges, dropping to $6.01$. With $\eta = 0.1$, it falls sharply to $1.62$.
With $\eta = 0.25$, it *rises* to $12.4$. Every one of those steps pointed
downhill; only the step length changed.

The culprit is curvature. A step short enough to stay safe along the steep
$y$-axis creeps along the flat $x$-axis. Even the best fixed learning rate
needs $69$ iterations to shrink the error by a factor of $10^6$ (six digits of
accuracy). Stretch the curvature ratio to $1000$—our chapter's running example
$\tfrac12(x\_1^2 + 1000\\,x\_2^2)$—and gradient descent needs $6{,}908$ steps.
Adding momentum brings that count down to $315$. We will work by hand on the
gentler bowl, whose Hessian $\mathrm{diag}(1, 10)$ keeps every number easy to
check, and quote the corresponding counts for the stiffer running example.

We build the analysis in three stages. First, we formalize smoothness to turn
the local linear approximation of [Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus) into
a guarantee on finite steps, yielding the descent lemma
[Eq. 35.1.5](#eq_mdl-opt-descent-lemma). Next, we solve gradient descent exactly on
quadratics, where the ratio of curvatures emerges as the condition number and
fixes the optimal step [Eq. 35.1.10](#eq_mdl-opt-optimal-step). Finally, we introduce
momentum and derive its $\sqrt\kappa$ convergence law
[Eq. 35.1.15](#eq_mdl-opt-hb-rate). Throughout this section, our methods only respect
curvature without modeling it; methods that model curvature directly, such as
Newton's method, appear in [Section 35.2](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-curvature-methods). We also assume
exact gradients here, leaving the noisy gradients of minibatch training to
[Section 35.4](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#sec_mdl-stochastic-gradient-methods). All code below is plain NumPy,
so each update can be read directly against its equation.

<a id="gradient-based-optimization-imports" name="gradient-based-optimization-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Descent Directions and Smoothness <a id="subsec_mdl-gd-smoothness" name="subsec_mdl-gd-smoothness"></a>

Every gradient step settles two questions: which way to move, and how far. The
first has an immediate answer from the first-order Taylor expansion. The second
requires knowing how quickly the gradient itself can change—an assumption that
turns a local linear approximation into a guarantee for steps of finite length.

#### The Steepest Direction <a id="subsec_mdl-descent-directions" name="subsec_mdl-descent-directions"></a>

In our opening example, we stepped along $-\nabla f$ without asking whether
another direction might be better. To see why the negative gradient is the
natural choice, expand $f : \mathbb{R}^d \to \mathbb{R}$ to first order. A
small step of size $\eta \gt  0$ along a direction $\mathbf{d}$ changes the
function value by

$$
f(\mathbf{x} + \eta\\,\mathbf{d}) = f(\mathbf{x}) + \eta\\, \nabla f(\mathbf{x})^\top \mathbf{d} + o(\eta).
$$

To first order, the change is simply $\eta$ times the directional derivative
$\nabla f(\mathbf{x})^\top \mathbf{d}$. We call $\mathbf{d}$ a **descent
direction** at $\mathbf{x}$ whenever $\nabla f(\mathbf{x})^\top \mathbf{d} \lt  0$.

**Proposition (descent directions, and the steepest one).** *Let $f$ be
differentiable at $\mathbf{x}$ with $\nabla f(\mathbf{x}) \neq \mathbf{0}$.*

1. *If $\nabla f(\mathbf{x})^\top \mathbf{d} \lt  0$, then
   $f(\mathbf{x} + \eta\\,\mathbf{d}) \lt  f(\mathbf{x})$ for every sufficiently
   small $\eta \gt  0$.*
2. *Among all unit vectors, the directional derivative is minimized uniquely by
   the normalized negative gradient:*

$$
\begin{aligned}
\min\_{\\|\mathbf{d}\\| = 1} \nabla f(\mathbf{x})^\top \mathbf{d} &= -\\|\nabla f(\mathbf{x})\\|, \\
\textrm{attained only at }\mathbf{d} &= -\frac{\nabla f(\mathbf{x})}{\\|\nabla f(\mathbf{x})\\|}.
\end{aligned}
$$

<p align="right">(35.1.1)</p>

<a id="eq_mdl-opt-steepest" name="eq_mdl-opt-steepest"></a>

**Proof.** For the first claim, define
$\varphi(\eta) = f(\mathbf{x} + \eta\\,\mathbf{d})$. By the chain rule,
$\varphi'(0) = \nabla f(\mathbf{x})^\top \mathbf{d} \lt  0$, so the difference
quotient $(\varphi(\eta) - \varphi(0))/\eta$ is strictly negative for all
sufficiently small $\eta \gt  0$; hence $\varphi(\eta) \lt  \varphi(0)$. For the
second claim, the Cauchy--Schwarz inequality gives
$\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\\|\nabla f(\mathbf{x})\\|\\,\\|\mathbf{d}\\| = -\\|\nabla f(\mathbf{x})\\|$
for every unit vector $\mathbf{d}$, with equality if and only if $\mathbf{d}$
is a negative scalar multiple of $\nabla f(\mathbf{x})$. The unique such unit
vector is $-\nabla f(\mathbf{x})/\\|\nabla f(\mathbf{x})\\|$, and it attains the
bound. $\blacksquare$

On our opening bowl, the steepest unit direction at $(2, 1)$ is
$-(2, 10)/\sqrt{104} = (-0.196, -0.981)$, with slope
$-\\|\nabla f\\| = -10.198$. The coordinate direction $(-1, 0)$ also points
downhill, but with a much gentler slope of $-2$. In fact, descent directions
fill the entire open half-space of vectors making an acute angle with
$-\nabla f$; the negative gradient simply picks out the steepest one. Because
this result governs slopes (the limit of vanishingly short steps), we next check
how faithfully those slopes predict the actual decrease over a small finite
step, $\eta = 0.01$, across four unit directions.

<a id="gradient-based-optimization-steepest-direction" name="gradient-based-optimization-steepest-direction"></a>

```python
def f(v):
    return 0.5 * (v[0]**2 + 10 * v[1]**2)

def grad(v):
    return np.array([v[0], 10 * v[1]])

x = np.array([2.0, 1.0])
g = grad(x)
steepest = -g / np.linalg.norm(g)
candidates = [('steepest -grad/|grad|', steepest),
              ('diagonal -(1,1)/sqrt(2)', -np.ones(2) / np.sqrt(2)),
              ('axis     (-1,0)', np.array([-1.0, 0.0])),
              ('uphill   +(1,1)/sqrt(2)', np.ones(2) / np.sqrt(2))]
eta = 0.01
for name, d in candidates:
    print(f'{name}:  slope = {g @ d:+8.4f},  '
          f'f(x + eta d) - f(x) = {f(x + eta * d) - f(x):+.6f}')
```

At $\eta = 0.01$, each actual change matches $\eta$ times the directional slope
to within one percent, so the first-order model is a reliable guide for short
steps. Differentiability promises nothing beyond that: a decrease for
sufficiently small steps. How small is "sufficiently small" is the question we
turn to next.

#### Smoothness and the Descent Lemma <a id="smoothness-and-the-descent-lemma" name="smoothness-and-the-descent-lemma"></a>

**Gradient descent** repeats the steepest-descent step with a fixed **step
size** (or learning rate) $\eta \gt  0$:

$$
\mathbf{x}\_{k+1} = \mathbf{x}\_k - \eta\\, \nabla f(\mathbf{x}\_k).
$$

<p align="right">(35.1.2)</p>

<a id="eq_mdl-opt-gd-step" name="eq_mdl-opt-gd-step"></a>

Throughout this section, $k$ indexes iterations and we abbreviate
$\mathbf{g}\_k = \nabla f(\mathbf{x}\_k)$. The first-order Taylor expansion
justified the direction $-\mathbf{g}\_k$, but it says nothing about how far to
trust it: once the iterate moves far enough that the gradient changes
significantly, $\mathbf{g}\_k$ no longer describes $f$. To certify a finite step
size, we need a bound on how fast the gradient can vary.

**Definition ($L$-smoothness).** A differentiable function $f$ is
**$L$-smooth** if its gradient changes by at most $L$ per unit of distance:

$$
\\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\\| \\;\le\\; L\\, \\|\mathbf{x} - \mathbf{y}\\|
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}.
$$

<p align="right">(35.1.3)</p>

<a id="eq_mdl-opt-smoothness" name="eq_mdl-opt-smoothness"></a>

When $f$ is twice continuously differentiable, $L$-smoothness is equivalent to
requiring every eigenvalue of its Hessian to lie in $[-L, L]$. Bounded
eigenvalues imply [Eq. 35.1.3](#eq_mdl-opt-smoothness) by integrating the Hessian
along the line segment from $\mathbf{y}$ to $\mathbf{x}$, and the converse
follows by taking a difference-quotient limit (exercise
[Smoothness constants](#ex_mdl-gradient-based-optimization-smoothness-constants)a). In short,
$L$ caps the curvature in every direction. Our opening bowl has constant
Hessian $\mathrm{diag}(1, 10)$, so $L = 10$. By contrast, a function whose
curvature grows without bound has no global smoothness constant: $\tfrac14 x^4$
has $f''(x) = 3x^2$, so no finite global $L$ exists. We will handle that case
shortly using backtracking line search.

Smoothness upgrades the local tangent plane into a global upper bound—a
quadratic ceiling:

$$
f(\mathbf{y}) \\;\le\\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top (\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\\, \\|\mathbf{y} - \mathbf{x}\\|^2.
$$

<p align="right">(35.1.4)</p>

<a id="eq_mdl-opt-quadratic-ceiling" name="eq_mdl-opt-quadratic-ceiling"></a>

Geometrically, the graph of $f$ can never rise above its tangent plane at
$\mathbf{x}$ by more than $\tfrac{L}{2}$ times the squared distance. Before we
prove this inequality, plug in a gradient step
$\mathbf{y} = \mathbf{x} - \eta\\,\mathbf{g}$ and watch the two terms compete.
The linear first-order decrease $\eta\\,\\|\mathbf{g}\\|^2$ grows proportionally
to $\eta$, whereas the quadratic curvature penalty
$\tfrac{L}{2}\eta^2\\|\mathbf{g}\\|^2$ grows as $\eta^2$. For small $\eta$, the
linear decrease wins; at $\eta = 2/L$, the two terms exactly cancel.

**Proposition (descent lemma).** *If $f$ is $L$-smooth, then the gradient step
[Eq. 35.1.2](#eq_mdl-opt-gd-step) satisfies*

$$
f(\mathbf{x}\_{k+1}) \\;\le\\; f(\mathbf{x}\_k) - \eta \left(1 - \tfrac{L\eta}{2}\right) \\|\mathbf{g}\_k\\|^2.
$$

<p align="right">(35.1.5)</p>

<a id="eq_mdl-opt-descent-lemma" name="eq_mdl-opt-descent-lemma"></a>

*In particular, $f$ strictly decreases whenever $0 \lt  \eta \lt  2/L$ and
$\mathbf{g}\_k \neq \mathbf{0}$. The guaranteed decrease is maximized at
$\eta = 1/L$, where
$f(\mathbf{x}\_{k+1}) \le f(\mathbf{x}\_k) - \tfrac{1}{2L}\\|\mathbf{g}\_k\\|^2$.*

**Proof.** We first establish the quadratic ceiling
[Eq. 35.1.4](#eq_mdl-opt-quadratic-ceiling). Restrict $f$ to the line segment
between $\mathbf{x}$ and $\mathbf{y}$ via
$\psi(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ for $t \in [0, 1]$, so
that $\psi'(t) = \nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x}))^\top (\mathbf{y} - \mathbf{x})$.
Applying the fundamental theorem of calculus, Cauchy--Schwarz, and the
Lipschitz condition [Eq. 35.1.3](#eq_mdl-opt-smoothness) yields

$$
\begin{aligned}
f(\mathbf{y}) - f(\mathbf{x}) &- \nabla f(\mathbf{x})^\top (\mathbf{y}-\mathbf{x}) \\
&= \int\_0^1 \big(\nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x})) - \nabla f(\mathbf{x})\big)^\top (\mathbf{y}-\mathbf{x})\\, dt \\
&\le \int\_0^1 L\\,t\\, \\|\mathbf{y}-\mathbf{x}\\|^2\\, dt = \tfrac{L}{2}\\|\mathbf{y}-\mathbf{x}\\|^2.
\end{aligned}
$$

Substituting the gradient step $\mathbf{y} = \mathbf{x}\_k - \eta\\,\mathbf{g}\_k$
gives

$$
f(\mathbf{x}\_{k+1}) \\;\le\\; f(\mathbf{x}\_k) - \eta\\,\\|\mathbf{g}\_k\\|^2 + \tfrac{L}{2}\\,\eta^2\\, \\|\mathbf{g}\_k\\|^2.
$$

The factor $\eta(1 - L\eta/2)$ is strictly positive if and only if
$0 \lt  \eta \lt  2/L$, and it reaches its maximum at $\eta = 1/L$. $\blacksquare$

Notice that the proof only compares gradients between $\mathbf{x}\_k$ and points
along the segment to $\mathbf{x}\_{k+1}$, so it suffices for $\nabla f$ to be
$L$-Lipschitz on that segment. Let us test the lemma on our opening bowl, where
$\\|\mathbf{g}\\|^2 = 104$ and $L = 10$. At $\eta = 1/L = 0.1$, the bound
guarantees $f \le 7 - 104/20 = 1.8$. At $\eta = 0.01$, it guarantees
$f \le 7 - 104 \cdot 0.01 \cdot 0.95 = 6.012$. At $\eta = 0.25 \gt  2/L$, the
factor $1 - L\eta/2$ turns negative and the bound rises above the starting
value, offering no guarantee at all. How tight are these bounds compared with
the values the three steps actually reach?

<a id="mdl-gradient-based-optimization-smoothness-and-the-descent-lemma" name="mdl-gradient-based-optimization-smoothness-and-the-descent-lemma"></a>

```python
x, L = np.array([2.0, 1.0]), 10.0
g = grad(x)
for eta in (0.01, 0.1, 0.25):
    bound = f(x) - eta * (1 - L * eta / 2) * (g @ g)
    print(f'eta = {eta:4.2f}:  bound {bound:7.4f},  actual {f(x - eta * g):7.4f}')
```

For the two stable steps, the bounds are remarkably tight: $6.0102$ lies just
under $6.012$, and $1.62$ sits cleanly below $1.8$. At $\eta = 0.25$, the bound
$13.5$ lies well above the starting value $f = 7$, and indeed the step overshoots
to $12.375$. Figure: The descent lemma on the opening example plots both curves as
functions of $\eta$. Along the search direction,
$\mathbf{g}^\top\mathrm{diag}(1, 10)\\,\mathbf{g} = 1004$, so the true objective
is the parabola $7 - 104\\,\eta + 502\\,\eta^2$, while the quadratic ceiling is
$7 - 104\\,\eta + 520\\,\eta^2$. The two parabolas hug each other so closely
because this gradient points almost along the stiff axis, where the directional
curvature is nearly $L$.

![The descent lemma on the opening example. Along $-\mathbf{g}$ from $(2,1)$, the true objective is the lower parabola and the quadratic ceiling $f-\eta\\|\mathbf{g}\\|^2+\tfrac{L}{2}\eta^2\\|\mathbf{g}\\|^2$ is the upper one, tangent at $\eta=0$. Minimizing the ceiling at $\eta=1/L=0.1$ guarantees $f\le 1.8$, and the step achieves $1.62$. Beyond $2/L=0.2$ the ceiling rises above the starting value and promises nothing; at $\eta=0.25$ the objective climbs to $12.4$.](img/mdl-opt-descent-lemma-slice.svg)

<a id="fig_mdl-opt-descent-lemma-slice" name="fig_mdl-opt-descent-lemma-slice"></a>

In short, the step $\eta = 1/L$ minimizes the quadratic ceiling, and $f$ is
guaranteed to lie beneath that ceiling. [Section 34.1](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus)
develops the same geometric argument in one variable.

#### Stationary Points Without Convexity <a id="stationary-points-without-convexity" name="stationary-points-without-convexity"></a>

Surprisingly, the descent lemma alone, without any convexity assumption, already
places a quantitative limit on a long run: the gradient cannot stay large
forever.

**Proposition (gradient descent finds approximate stationary points).** *Let
$f$ be $L$-smooth and bounded below by $f\_{\mathrm{low}}$, and run
[Eq. 35.1.2](#eq_mdl-opt-gd-step) with $\eta = 1/L$. Then for every $K \ge 1$,*

$$
\min\_{0 \le k \lt  K} \\|\nabla f(\mathbf{x}\_k)\\|^2 \\;\le\\; \frac{2L\\,\big(f(\mathbf{x}\_0) - f\_{\mathrm{low}}\big)}{K}.
$$

<p align="right">(35.1.6)</p>

<a id="eq_mdl-opt-stationarity-rate" name="eq_mdl-opt-stationarity-rate"></a>

**Proof.** At $\eta = 1/L$, the descent lemma rearranges to
$\\|\mathbf{g}\_k\\|^2 \le 2L\\,(f(\mathbf{x}\_k) - f(\mathbf{x}\_{k+1}))$. Summing
over $k = 0, \ldots, K-1$, the right-hand side telescopes to
$2L\\,(f(\mathbf{x}\_0) - f(\mathbf{x}\_K)) \le 2L\\,(f(\mathbf{x}\_0) - f\_{\mathrm{low}})$.
Because the minimum of $K$ numbers is at most their average, dividing by $K$
gives the bound. $\blacksquare$

Thus, among the first $K$ iterates, at least one has squared gradient norm
$O(1/K)$, using nothing beyond a lower bound on $f$ and a smoothness constant.
Keep in mind that this result assumes a global $L$; ReLU networks are not
smooth, so for them the bound serves as an idealized model rather than a formal
guarantee.

A small gradient, however, does not guarantee a minimum. Consider
$f(x, y) = \tfrac12 x^2 + \cos y$, which is bounded below by $-1$ and
$1$-smooth (its Hessian $\mathrm{diag}(1, -\cos y)$ has eigenvalues in
$[-1, 1]$). Starting gradient descent with $\eta = 1$ at $(1, 0)$ drives $x$ to
$0$ in a single step and never changes $y$, since $\partial f/\partial y = -\sin y$
vanishes at $y = 0$. The algorithm halts at $(0, 0)$ with $f = 1$—a saddle
point where $f$ curves upward along $x$ and downward along $y$, far from the
true minimum value $-1$ at $(0, \pi)$. The theorem still holds, because the
gradient vanishes at the saddle, yet it cannot tell us which kind of stationary
point we reached. The stall itself is an accident of the starting point. Start
at $(1, y\_0)$ with any small $y\_0 \neq 0$ instead, and each step
$y \leftarrow y + \eta \sin y$ moves $y$ further from $0$ until the run settles
at a minimum. In general, the starting points from which gradient descent
converges to a saddle with a direction of negative curvature form a set of
measure zero ([Critical Points, Saddle Points, and Plateaus](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_opt-intro-saddles)), so a random initialization
avoids it, although the iterates can linger nearby for a long time. For convex
objectives, the question does not arise: every stationary point is
automatically a global minimum ([Section 35.3](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-convexity)).

#### Backtracking Line Search <a id="backtracking-line-search" name="backtracking-line-search"></a>

Using $\eta = 1/L$ presupposes that we know $L$. In practice we rarely do, and
even when a global $L$ exists, the local curvature varies across the loss
landscape, making a single global constant overly conservative. A **line
search** adapts the step size at run time. Given a candidate step $\eta$, it
accepts the step only if the actual decrease achieves at least a fixed fraction
$c \in (0, 1)$ of the decrease predicted by the first-order model—the **Armijo
condition** (or sufficient decrease condition) (Armijo, 1966):

$$
f\big(\mathbf{x} - \eta\\, \nabla f(\mathbf{x})\big) \\;\le\\; f(\mathbf{x}) - c\\,\eta\\, \\|\nabla f(\mathbf{x})\\|^2.
$$

<p align="right">(35.1.7)</p>

<a id="eq_mdl-opt-armijo" name="eq_mdl-opt-armijo"></a>

The right-hand side is simply the linear Taylor prediction with its slope
scaled down by $c$. **Backtracking** starts from an optimistic trial step
$\eta\_0$ and repeatedly halves $\eta$ until [Eq. 35.1.7](#eq_mdl-opt-armijo) is
satisfied. By the descent lemma, the test is guaranteed to pass as soon as
$1 - L\eta/2 \ge c$, or equivalently $\eta \le 2(1-c)/L$. Consequently, the
loop always terminates in finitely many halvings and returns a step
$\eta \ge \min\big(\eta\_0,\\, (1-c)/L\big)$—within a factor of two of the
theoretical threshold—without ever needing to know $L$ in advance.

Better still, this guarantee only requires $L$ on the region the iterates
actually visit. Take the quartic $f(x) = \tfrac14 x^4$, which has no global
$L$, starting at $x\_0 = 3$ with $c = \tfrac12$. Because backtracking never
increases $f$, every iterate remains in $[-3, 3]$, where $f''(x) = 3x^2 \le 27$.
A trial step with $\eta \le 1/27$ sends $x$ to $x(1 - \eta x^2)$, which lies
between $\tfrac23 x$ and $x$, keeping the entire segment inside $[-3, 3]$ so
that $L = 27$ suffices locally. Since the quartic's curvature is steep far from
the origin and vanishes near zero, no single fixed step size suits the entire
trajectory. Let us compare both strategies from $x\_0 = 3$: a fixed step
$\eta = 0.3$ (which would be completely safe near the origin) and backtracking
starting from $\eta\_0 = 1$.

<a id="gradient-based-optimization-backtracking" name="gradient-based-optimization-backtracking"></a>

```python
quartic = lambda v: 0.25 * (v ** 4).sum()
quartic_grad = lambda v: v ** 3

x = np.array([3.0])
for _ in range(6):                            # fixed step, too large at x0
    x = x - 0.3 * quartic_grad(x)
print(f'fixed eta = 0.3 from x0 = 3:  |x_6| = {abs(x[0]):.2e}  (diverged)')

x, etas = np.array([3.0]), []
for _ in range(25):                           # backtracking line search
    g = quartic_grad(x)
    eta = 1.0
    while quartic(x - eta * g) > quartic(x) - 0.5 * eta * (g * g).sum():
        eta *= 0.5                            # Armijo fails: halve the step
    x = x - eta * g
    etas.append(eta)
print('accepted steps:', np.array(etas[:8]), '...')
print(f'backtracking from x0 = 3:  f(x_25) = {quartic(x):.2e}  (monotone descent)')
```

The fixed step explodes immediately: after just six iterations,
$|x\_6| \approx 6.5 \times 10^{103}$. Because the update
$x \mapsto x(1 - \eta x^2)$ shrinks $|x|$ if and only if $\eta x^2 \lt  2$, a
fixed step from $x\_0 = 3$ converges for $\eta \lt  2/9 \approx 0.22$ and diverges
above it. Notice
that this stability threshold is $2/9$, not $2/f''(x\_0) = 2/27$; the
$2/f''(x\_0)$ rule belongs to quadratics. A step toward the origin experiences
the average of $f''$ between $0$ and $x$ (which is $x^2$) rather than its peak
value $3x^2$. The descent lemma must guard against the worst-case curvature
along the segment and therefore certifies only a third of the true safe range.

Backtracking, by contrast, accepts $0.031$ on the first step. Its previous
trial, $0.0625$, fails the Armijo test, which on this quartic holds if and only
if $\eta x^2 \le 0.456$ (roughly $\eta \le 0.05$ at $x\_0 = 3$). As the iterate
moves toward the origin and the curvature flattens, the accepted steps grow
automatically ($0.0625, 0.125, 0.25, 0.5, 1.0$, each close to $0.3/x^2$) because
the line search probes the local curvature on the fly. Deep learning training
rarely uses backtracking, since a minibatch loss is too noisy to compare two
candidate steps reliably and each trial costs an extra forward pass. Instead,
training usually specifies the step size in advance via a schedule
([Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler)).

#### Relaxed Smoothness and Gradient Clipping <a id="subsec_mdl-relaxed-smoothness" name="subsec_mdl-relaxed-smoothness"></a>

A schedule cannot react when the iterate enters a region of high curvature.
The safeguard that training uses for this is gradient clipping, and the
quartic shows why it works. The curvature $f''(x) = 3x^2$ is unbounded, but it
is large only where the gradient $f'(x) = x^3$ is large as well:
$3x^2 \le 4 + |x|^3$ for every $x$. A twice differentiable function is
**$(L\_0, L\_1)$-smooth** if its curvature is bounded in this way by its
gradient (Zhang et al., 2020):

$$
\\|\nabla^2 f(\mathbf{x})\\| \\;\le\\; L\_0 + L\_1\\, \\|\nabla f(\mathbf{x})\\|
\qquad \textrm{for all } \mathbf{x},
$$

<p align="right">(35.1.8)</p>

<a id="eq_mdl-opt-relaxed-smoothness" name="eq_mdl-opt-relaxed-smoothness"></a>

where the norm on the left is the largest absolute eigenvalue of the Hessian.
Setting $L\_1 = 0$ recovers $L$-smoothness, and the quartic qualifies with
$L\_0 = 4$ and $L\_1 = 1$. Under this condition, the step that the descent lemma
can certify is no longer a constant $1/L$. It is of order
$1/(L\_0 + L\_1\\|\mathbf{g}\\|)$: a fixed step where the gradient is small, and
a fixed *distance* $\eta\\,\\|\mathbf{g}\\|$ of order $1/L\_1$ where it is large.
Gradient clipping, which replaces $\mathbf{g}$ by
$\min(1, c/\\|\mathbf{g}\\|)\\,\mathbf{g}$ for a threshold $c$, takes steps of
this form at no extra cost. On the quartic with $c = 1$, the step
$\eta = 0.3$ that diverged above now moves $x$ by $0.3$ per iteration until
$|x| \le 1$ and converges from there (Exercise
[Clipping on the quartic](#ex_mdl-gradient-based-optimization-relaxed-smoothness)).

### The Quadratic Model and the Condition Number <a id="subsec_mdl-quadratic-model" name="subsec_mdl-quadratic-model"></a>

In the opening, we promised to explain why one bowl takes $69$ steps and
another takes $6{,}908$. Both objectives are quadratics, and on a quadratic we
can solve gradient descent in closed form. Remarkably, the iteration count
boils down to a single quantity: the ratio of the largest curvature to the
smallest.

#### Ill-Conditioned Valleys <a id="ill-conditioned-valleys" name="ill-conditioned-valleys"></a>

Before writing any algebra, look at Figure: Gradient descent on two quadratics…,
which contrasts gradient descent on two quadratics. On a round bowl, the
iterates march almost straight to the minimum. In an elongated valley, the
walls are steep while the floor is flat: any step near the stability ceiling
imposed by the walls overshoots across the valley and bounces from wall to
wall, while barely inching along the floor. The result is the classic zigzag
trajectory. (The valley shown uses $\mathrm{diag}(1, 20)$ with $\eta = 0.097$,
just below its stability ceiling $0.1$, producing the contraction factors noted
in the caption.)

![Gradient descent on two quadratics $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$. Left: on a well-conditioned bowl, the iterates head nearly straight to the minimum. Right: in an ill-conditioned valley, a step near the stability ceiling makes the steep mode overshoot and alternate (factor $-0.94$) while the slow axis contracts by only $0.90$ per step.](img/mdl-opt-gd-bowl-vs-valley.svg)

<a id="fig_mdl-opt-gd-bowl-vs-valley" name="fig_mdl-opt-gd-bowl-vs-valley"></a>

Quadratics deserve a complete analysis because every smooth function looks like
one near a strict minimum. Around a minimizer $\mathbf{x}^\star$ with
positive-definite Hessian $\mathbf{A}$, the second-order Taylor expansion
approximates $f$ by
$f(\mathbf{x}^\star) + \tfrac12 (\mathbf{x}-\mathbf{x}^\star)^\top \mathbf{A}\\, (\mathbf{x}-\mathbf{x}^\star)$.
Shifting the minimizer to the origin and dropping the additive constant leaves
our model problem:

$$
\begin{aligned}
f(\mathbf{x}) &= \tfrac12\\, \mathbf{x}^\top \mathbf{A}\\, \mathbf{x}, \\
&\quad \mathbf{A} \textrm{ symmetric positive definite, with eigenvalues }
0 \lt  \lambda\_{\min} = \lambda\_1 \le \cdots \le \lambda\_d = \lambda\_{\max}.
\end{aligned}
$$

Its gradient is $\mathbf{A}\mathbf{x}$ and its Hessian is $\mathbf{A}$, so its
smoothness constant is simply $L = \lambda\_{\max}$. The ratio of the largest
curvature to the smallest,

$$
\kappa = \frac{\lambda\_{\max}}{\lambda\_{\min}},
$$

is the **condition number** of the problem. It equals $10$ for our opening bowl
$\mathrm{diag}(1, 10)$ and $10^3$ for the chapter's running example. Because
$\mathbf{A}$ is symmetric positive definite, $\kappa$ coincides with the
singular-value ratio $\kappa(\mathbf{A})$ introduced in
[The Condition Number](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-condition-number).

#### Per-Mode Contraction and the Stability Ceiling <a id="per-mode-contraction-and-the-stability-ceiling" name="per-mode-contraction-and-the-stability-ceiling"></a>

The zigzagging in Figure: Gradient descent on two quadratics… comes directly from
the step-size ceiling enforced by the steepest direction. To pinpoint that
ceiling and see how severely it slows down the flat direction, let us solve
gradient descent on a quadratic exactly—starting, as always, with a single
variable.

Take $f(u) = \tfrac{\lambda}{2} u^2$ with $\lambda \gt  0$. One gradient step
sends $u\_k$ to $u\_{k+1} = u\_k - \eta\lambda u\_k$, so

$$
u\_{k+1} = (1 - \eta\lambda)\\, u\_k, \qquad u\_k = (1 - \eta\lambda)^k\\, u\_0 .
$$

Every iteration simply multiplies the error by the same scalar factor
$1 - \eta\lambda$. Convergence occurs if and only if $|1 - \eta\lambda| \lt  1$,
meaning $0 \lt  \eta \lt  2/\lambda$. At the sweet spot $\eta = 1/\lambda$, the
iterate lands on $0$ in a single step. For $1/\lambda \lt  \eta \lt  2/\lambda$, the
factor is negative, so $u\_k$ flips sign at every step while shrinking toward
zero. For $\lambda = 10$, for instance, $\eta = 0.1$ gives factor $0$,
$\eta = 0.19$ gives $-0.9$, and $\eta = 0.21$ gives $-1.1$, which diverges.

The $d$-dimensional quadratic keeps the exact same structure. Since
$\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$, the update
[Eq. 35.1.2](#eq_mdl-opt-gd-step) becomes

$$
\mathbf{x}\_{k+1} = (\mathbf{I} - \eta \mathbf{A})\\, \mathbf{x}\_k .
$$

Each step applies the same linear operator, so after $k$ steps
$\mathbf{x}\_k = (\mathbf{I} - \eta\mathbf{A})^k\mathbf{x}\_0$. Because
$\mathbf{A}$ is symmetric, it admits an orthonormal basis of eigenvectors
([Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions)). Express $\mathbf{x}\_k$ in this
eigenbasis with coordinates $u\_i^{(k)}$. The matrix
$\mathbf{I} - \eta\mathbf{A}$ shares the same eigenvectors with eigenvalues
$1 - \eta\lambda\_i$, so the coordinates decouple completely and evolve
independently:

$$
u\_i^{(k+1)} = (1 - \eta \lambda\_i)\\, u\_i^{(k)},
\qquad \textrm{hence} \qquad
u\_i^{(k)} = (1 - \eta \lambda\_i)^k\\, u\_i^{(0)}.
$$

<p align="right">(35.1.9)</p>

<a id="eq_mdl-opt-per-mode" name="eq_mdl-opt-per-mode"></a>

Thus, gradient descent on a $d$-dimensional quadratic is nothing more than $d$
independent copies of the one-variable recursion—one per eigenvalue, or
**mode**. Two consequences follow immediately from the factors
$1 - \eta\lambda\_i$:

* **Convergence** requires $|1 - \eta \lambda\_i| \lt  1$ for every mode, which
  reduces to $0 \lt  \eta \lt  2/\lambda\_{\max} = 2/L$. This threshold is the
  **stability ceiling**. On quadratics, the bound $2/L$ that the descent lemma
  guaranteed as sufficient is also strictly necessary. Push $\eta$ past it, and
  the stiffest mode's factor drops below $-1$: that coordinate oscillates with
  growing amplitude even while all other modes decay cleanly.
* **Speed** is governed by the slowest mode. The error norm decays as
  $\rho(\eta)^k$, where $\rho(\eta) = \max\_i |1 - \eta\lambda\_i|$ is the
  **spectral radius** of $\mathbf{I} - \eta\mathbf{A}$—the largest eigenvalue
  magnitude.

On $\mathbf{A} = \mathrm{diag}(1, 10)$, the stability ceiling is $\eta = 0.2$.
Before running the sweep below, predict which step size leaves the smallest
error after $60$ steps from $(1, 1)$: the cautious $0.02$, the descent-lemma
favorite $0.1 = 1/L$, or something closer to the ceiling?

<a id="gradient-based-optimization-eta-sweep" name="gradient-based-optimization-eta-sweep"></a>

```python
A = np.diag([1.0, 10.0])                      # eigenvalues 1 and 10, so L = 10
x0 = np.array([1.0, 1.0])

def run_gd(A, x0, eta, steps):
    xs = [x0]
    for _ in range(steps):
        xs.append(xs[-1] - eta * (A @ xs[-1]))
    return np.array(xs)

print(' eta    |1-eta*1|  |1-eta*10|  spectral radius   |x_60|')
for eta in [0.02, 0.10, 2 / 11, 0.19, 0.20, 0.21]:
    f1, f10 = abs(1 - eta * 1.0), abs(1 - eta * 10.0)
    print(f'{eta:5.3f}    {f1:6.3f}     {f10:6.3f}        {max(f1, f10):6.3f}     '
          f'{np.linalg.norm(run_gd(A, x0, eta, 60)[-1]):9.1e}')
```

The cautious $\eta = 0.02$ is safe but sluggish ($\rho = 0.98$, leaving an
error of $0.3$ after $60$ steps). At $\eta = 0.1$, the stiff mode vanishes in a
single step, yet the slow mode still limits the overall rate to $\rho = 0.9$.
Interestingly, $\eta = 0.19$ shares that exact same rate $\rho = 0.9$, for the
opposite reason: now the stiff mode oscillates with factor $-0.9$. Between
them, $\eta = 2/11 \approx 0.182$ balances both extremes and beats every other
choice by two orders of magnitude ($\rho = 0.818$, error $8.3 \times 10^{-6}$).
Right at the ceiling $\eta = 0.2$, the stiff mode has factor $-1$, flipping
between $\pm 1$ forever so $\\|\mathbf{x}\_{60}\\| = 1.0$. Step just past it to
$\eta = 0.21$, and sixty iterations inflate the error to $3 \times 10^{2}$.

#### The Optimal Step <a id="the-optimal-step" name="the-optimal-step"></a>

Within the stable range, which fixed step size $\eta$ converges fastest? The
sweep points directly to the answer: balance the two extreme modes. For any
fixed $\eta$, the map $\lambda \mapsto |1 - \eta\lambda|$ traces a V-shape with
its vertex at $\lambda = 1/\eta$. On the interval
$[\lambda\_{\min}, \lambda\_{\max}]$, a V-shaped function attains its maximum at
one of the endpoints, so
$\rho(\eta) = \max\big(|1 - \eta\lambda\_{\min}|,\\, |1 - \eta\lambda\_{\max}|\big)$.
Once $\eta$ passes $1/\lambda\_{\max}$, increasing it further helps the slow
mode at $\lambda\_{\min}$ while hurting the stiff mode at $\lambda\_{\max}$.

**Proposition (optimal fixed step on a quadratic).** *For
$f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$, the
convergence factor $\rho(\eta) = \max\_i |1 - \eta\lambda\_i|$ is minimized by*

$$
\eta^\star = \frac{2}{\lambda\_{\min} + \lambda\_{\max}},
\qquad
\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1},
\qquad \kappa = \frac{\lambda\_{\max}}{\lambda\_{\min}}.
$$

<p align="right">(35.1.10)</p>

<a id="eq_mdl-opt-optimal-step" name="eq_mdl-opt-optimal-step"></a>

**Proof.** For every $\eta$, we have
$\rho(\eta) \ge \max(1 - \eta\lambda\_{\min},\\, \eta\lambda\_{\max} - 1)$, and
the maximum of two numbers is at least any convex combination of them. Choosing
the weights $\lambda\_{\max}/(\lambda\_{\min}+\lambda\_{\max})$ and
$\lambda\_{\min}/(\lambda\_{\min}+\lambda\_{\max})$ makes the $\eta$-terms cancel
cleanly:

$$
\rho(\eta) \\;\ge\\; \frac{\lambda\_{\max}(1 - \eta\lambda\_{\min}) + \lambda\_{\min}(\eta\lambda\_{\max} - 1)}{\lambda\_{\min} + \lambda\_{\max}}
= \frac{\lambda\_{\max} - \lambda\_{\min}}{\lambda\_{\max} + \lambda\_{\min}} = \frac{\kappa - 1}{\kappa + 1}.
$$

Equality holds only when the two terms agree,
$1 - \eta\lambda\_{\min} = \eta\lambda\_{\max} - 1$, which solves to
$\eta = \eta^\star$. At $\eta^\star$, both endpoints equal
$(\kappa - 1)/(\kappa + 1)$, and the V-shape keeps every interior eigenvalue
below that height, so the bound is attained. $\blacksquare$

Figure: The per-mode contraction factors $|1-\eta\lambda|$ form a V with its… illustrates this proof on
$\mathrm{diag}(1, 10)$: the optimal V is the one whose two endpoints sit at
the same height. Here $\eta^\star = 2/11$ and $\rho = 9/11 = 0.818$, so gaining
six digits takes $\log 10^6/\log(11/9) \approx 69$ steps. On the chapter's
running example ($\kappa = 1000$), $\rho = 999/1001$, and those same six digits
demand $6{,}908$ steps.

![The per-mode contraction factors $|1-\eta\lambda|$ form a V with its vertex at $\lambda = 1/\eta$, and the convergence factor $\rho(\eta)$ is the larger of its values at the extreme eigenvalues $\lambda\_{\min} = 1$ and $\lambda\_{\max} = 10$. Choosing $\eta = 0.1$ eliminates the stiff mode immediately but leaves the slow mode contracting at $0.9$; the optimal step $\eta^\star = 2/(\lambda\_{\min} + \lambda\_{\max})$ equalizes both endpoints at $(\kappa-1)/(\kappa+1) = 9/11$. Lowering either endpoint would raise the other.](img/mdl-opt-eta-tent.svg)

<a id="fig_mdl-opt-eta-tent" name="fig_mdl-opt-eta-tent"></a>

When $\kappa = 1$ (a perfectly round bowl), $\rho = 0$ and a single step lands
on the minimum. For large $\kappa$, $(\kappa-1)/(\kappa+1) \approx 1 - 2/\kappa$,
so $\log(1/\rho) \approx 2/\kappa$, and shrinking the error by a factor of
$\epsilon$ takes roughly $\tfrac{\kappa}{2}\log\tfrac1\epsilon$ iterations:
**the iteration count of gradient descent grows linearly with the condition
number**. The bottleneck is easy to see in one sentence: stability forces the
step to obey the stiffest mode, $\eta \lesssim 2/\lambda\_{\max}$, leaving the
flattest mode to advance by only $\eta\\,\lambda\_{\min} \approx 2/\kappa$ per
iteration.

At $\eta^\star$, the factor $\rho$ is even stronger than an asymptotic rate. On
$\mathrm{diag}(1, 10)$, the two per-mode factors are $+9/11$ and $-9/11$ (the
$\eta = 2/11$ row of the sweep): the slow mode contracts monotonically while
the stiff mode alternates in sign. Because both coordinates shrink by the same
magnitude, $\\|\mathbf{x}\_k\\|$ contracts by $(\kappa-1)/(\kappa+1)$ on every
single step, not just on average.

#### The Edge of Stability <a id="subsec_mdl-edge-of-stability" name="subsec_mdl-edge-of-stability"></a>

The stability ceiling suggests a simple recipe for neural networks: compute the
**sharpness**, the largest Hessian eigenvalue $\lambda\_{\max}(\nabla^2 f)$, and
set $\eta \lt  2/\lambda\_{\max}$. In practice, training a neural network does not
cooperate, because the Hessian evolves along the trajectory. Under full-batch
gradient descent, the sharpness typically climbs until it hits roughly
$2/\eta$ and then hovers right around that threshold; meanwhile, the loss
decreases over the long run even though it jumps upward on many individual
steps (Cohen et al., 2021). [The Edge of Stability](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_gd-edge-of-stability) runs
this experiment on a small $\tanh$ network and examines it in detail. Here we
ask a narrower question: how much of this behavior does our quadratic model
explain?

Roughly half. In the Hessian's eigenbasis, the top mode's multiplier is
$1 - \eta\lambda\_{\max}$, which drops below $-1$ precisely when
$\lambda\_{\max} \gt  2/\eta$. That coordinate then alternates in sign with growing
amplitude, explaining how a loss that trends downward overall can spike on
individual steps. On a fixed quadratic, however, that growth would run away to
infinity. What pulls the sharpness back down instead lies outside the quadratic
approximation: the third-order Taylor term, which the quadratic model ignores,
turns the oscillation into a gradual drift toward flatter regions of lower
sharpness (Damian et al., 2023). Exercise
[Edge of stability with momentum](#ex_mdl-gradient-based-optimization-edge-of-stability-momentum) shows
that adding momentum shifts this stability threshold to $(2 + 2\beta)/\eta$.

#### From Quadratics to Convex Functions <a id="from-quadratics-to-convex-functions" name="from-quadratics-to-convex-functions"></a>

What carries over beyond quadratics is the linear dependence on $\kappa$. A
differentiable function is convex if it lies on or above each of its tangent
planes, and $\mu$-strongly convex if it clears them by a quadratic margin,
$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{\mu}{2}\\|\mathbf{y} - \mathbf{x}\\|^2$
for all $\mathbf{x}, \mathbf{y}$; [Section 35.3](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-convexity) develops both
notions. If $f$ is $L$-smooth and $\mu$-strongly convex, then at every point
it is sandwiched between two quadratics of curvatures $\mu$ and $L$. The ratio $\kappa = L/\mu$
replaces $\lambda\_{\max}/\lambda\_{\min}$, and gradient descent with
$\eta = 1/L$ satisfies

$$
f(\mathbf{x}\_k)-f^\star \le \Big(1-\frac{1}{\kappa}\Big)^k\big(f(\mathbf{x}\_0)-f^\star\big),
$$

<p align="right">(35.1.11)</p>

<a id="eq_mdl-opt-gd-rate-strongly-convex" name="eq_mdl-opt-gd-rate-strongly-convex"></a>

which again requires $O(\kappa\log\tfrac1\epsilon)$ iterations. If $f$ is
smooth and convex without being strongly convex, gradient descent still
converges to the global optimum, though at the slower sublinear rate $O(1/k)$;
drop convexity altogether, and only the stationarity bound
[Eq. 35.1.6](#eq_mdl-opt-stationarity-rate) remains. The proofs rely on convexity
and are developed in [Convergence Rates](32_chapter_mdl-optimization-03-convexity.md#subsec_mdl-convergence-rates), which also
compares these general bounds against the sharper rate attained on quadratics.

### Momentum and Acceleration <a id="subsec_mdl-momentum-acceleration" name="subsec_mdl-momentum-acceleration"></a>

Gradient descent requires $O(\kappa)$ iterations because a single step size
must simultaneously accommodate the stiffest and flattest modes. Momentum
keeps the same single gradient evaluation per step, yet changes the update rule
so that both modes can contract at the same rate.

#### Heavy-Ball Momentum <a id="heavy-ball-momentum" name="heavy-ball-momentum"></a>

The geometry of the valley immediately suggests what to change. Along the steep
walls, consecutive gradients point in opposite directions (the zigzagging in
Figure: Gradient descent on two quadratics…), so averaging recent gradients cancels
the oscillation. Along the flat floor, consecutive gradients are small but
consistently aligned, so accumulating them builds speed. One simple mechanism
does both: give the iterate a velocity with memory. **Heavy-ball momentum**
(Polyak, 1964) replaces the plain gradient step with

$$
\mathbf{v}\_{k+1} = \beta\\, \mathbf{v}\_k - \eta\\, \nabla f(\mathbf{x}\_k),
\qquad
\mathbf{x}\_{k+1} = \mathbf{x}\_k + \mathbf{v}\_{k+1},
$$

<p align="right">(35.1.12)</p>

<a id="eq_mdl-opt-heavy-ball" name="eq_mdl-opt-heavy-ball"></a>

where $\beta \in [0, 1)$ is the momentum parameter. The velocity $\mathbf{v}\_k$
is an exponentially decaying sum of past gradients. Since
$\mathbf{v}\_k = \mathbf{x}\_k - \mathbf{x}\_{k-1}$, eliminating $\mathbf{v}$
gives the equivalent two-step form

$$
\mathbf{x}\_{k+1} = \mathbf{x}\_k - \eta\\, \nabla f(\mathbf{x}\_k) + \beta\\,(\mathbf{x}\_k - \mathbf{x}\_{k-1}).
$$

Each update takes a gradient step and adds $\beta$ times the previous
displacement; setting $\beta = 0$ recovers ordinary gradient descent.

On a quadratic, the modes once again decouple. In a single mode with gradient
$\lambda u\_k$, the two-step update reads
$u\_{k+1} = (1 + \beta - \eta\lambda)\\, u\_k - \beta\\, u\_{k-1}$, so each iterate
depends on its two predecessors. A second-order recurrence of this form is the
discrete counterpart of a damped harmonic oscillator—a heavy ball rolling in a
bowl with friction $1 - \beta$—where $\beta$ controls the damping.

Figure: Heavy ball on the $\kappa=10$ valley $\tfrac12(x^2+10y^2)$, with all… displays the three resulting regimes on
$\mathrm{diag}(1, 10)$, all using gradient descent's optimal step
$\eta = 2/11$. With too little momentum, the path zigzags much like plain
gradient descent. With just the right amount, it settles smoothly after a
single overshoot. With too much momentum, the ball carries excess inertia and
spirals around the minimum. Next, we attach exact convergence rates to all
three regimes—and discover that achieving the fastest possible rate also calls
for a larger step size.

![Heavy ball on the $\kappa=10$ valley $\tfrac12(x^2+10y^2)$, with all three runs using gradient descent's step $\eta=2/11$. Too little momentum zigzags like gradient descent (the stiff mode's coefficient $1+\beta-\eta\lambda\_{\max}$ is negative, giving a negative real root); the critically damped $\beta$ for this step is fastest; too much momentum spirals around the minimum. Reaching the optimal $\sqrt\kappa$ rate of $0.52$ requires the larger step $\eta\_{\mathrm{HB}}$ of Eq. 35.1.14, at which $\beta=0.05$ would diverge.](img/mdl-opt-momentum-damping.svg)

<a id="fig_mdl-opt-momentum-damping" name="fig_mdl-opt-momentum-damping"></a>

#### The $\sqrt{\kappa}$ Law <a id="the-law" name="the-law"></a>

We now show that with the right pair $(\eta, \beta)$, every mode contracts at
the identical rate $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. For $\kappa = 10$,
this optimal pair is $\beta^\star \approx 0.27$ and
$\eta\_{\mathrm{HB}} \approx 0.23$, dropping the contraction factor from
gradient descent's $0.82$ to $0.52$—reaching six digits in $27$ steps instead
of $69$. Remarkably, the entire result follows from a single algebraic fact
about one mode.

**Proposition (heavy ball contracts every mode at $\sqrt\beta$).** *Let
$0 \lt  \beta \lt  1$. On $f(u) = \tfrac{\lambda}{2}u^2$, the heavy-ball iterates
obey $u\_{k+1} = (1 + \beta - \eta\lambda)u\_k - \beta u\_{k-1}$. Whenever
$(1 - \sqrt\beta)^2 \le \eta\lambda \le (1 + \sqrt\beta)^2$, both roots of the
characteristic polynomial have modulus $\sqrt\beta$, and
$|u\_k| \le C\\,k\\,\beta^{k/2}$ for $k \ge 1$ and a constant $C$ depending on
$u\_0$, $u\_1$, and $\eta\lambda$. The linear factor $k$ is needed only at the
two endpoints, where the root is repeated.*

**Proof.** Substitute the trial solution $u\_k = z^k$ into the recurrence and
divide by $z^{k-1}$ to obtain the characteristic equation

$$
z^2 - (1 + \beta - \eta\lambda)\\, z + \beta = 0.
$$

<p align="right">(35.1.13)</p>

<a id="eq_mdl-opt-hb-char-poly" name="eq_mdl-opt-hb-char-poly"></a>

The product of the two roots is $\beta$. They form a complex-conjugate pair
whenever the discriminant $(1 + \beta - \eta\lambda)^2 - 4\beta$ is negative,
that is, when $|1 + \beta - \eta\lambda| \lt  2\sqrt\beta$, which rearranges to
$(1 - \sqrt\beta)^2 \lt  \eta\lambda \lt  (1 + \sqrt\beta)^2$. Because complex
conjugates $z, \bar z$ satisfy $|z|^2 = z\bar z = \beta$, both roots have
modulus $\sqrt\beta$ regardless of $\lambda$, and the general solution
$u\_k = a z^k + b \bar z^k$ satisfies $|u\_k| \le (|a| + |b|)\beta^{k/2}$. At
the two endpoints, the discriminant vanishes and we get a double real root
$(1 + \beta - \eta\lambda)/2 = \pm\sqrt\beta$. A repeated root $z$ yields the
general solution $u\_k = (a + bk)z^k$, which accounts for the extra factor $k$.
$\blacksquare$

**Corollary (the tuning).** Place the two extreme modes right at the endpoints
of the complex-root interval: $\eta\lambda\_{\min} = (1 - \sqrt\beta)^2$ and
$\eta\lambda\_{\max} = (1 + \sqrt\beta)^2$. Every intermediate eigenvalue then
falls inside the interval, so every single mode has root modulus $\sqrt\beta$.
Taking square roots gives
$\sqrt{\eta\lambda\_{\max}} - \sqrt{\eta\lambda\_{\min}} = 2\sqrt\beta$ and
$\sqrt{\eta\lambda\_{\max}} + \sqrt{\eta\lambda\_{\min}} = 2$. Solving the
second equation for $\eta$ and dividing the first by the second gives
$\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. With the tuning

$$
\eta\_{\mathrm{HB}} = \left(\frac{2}{\sqrt{\lambda\_{\max}} + \sqrt{\lambda\_{\min}}}\right)^{\\!2},
\qquad
\beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{\\!2},
$$

<p align="right">(35.1.14)</p>

<a id="eq_mdl-opt-hb-tuning" name="eq_mdl-opt-hb-tuning"></a>

heavy ball contracts every mode at the rate

$$
\rho\_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}
\\;\approx\\; 1 - \frac{2}{\sqrt{\kappa}}.
$$

<p align="right">(35.1.15)</p>

<a id="eq_mdl-opt-hb-rate" name="eq_mdl-opt-hb-rate"></a>

Compare this with [Eq. 35.1.10](#eq_mdl-opt-optimal-step): momentum replaces $\kappa$
with $\sqrt\kappa$, slashing the iteration complexity from
$O(\kappa \log \tfrac1\epsilon)$ to $O(\sqrt{\kappa} \log \tfrac1\epsilon)$
(Polyak, 1964). At finite $k$, the double roots at the two extreme modes
add a modest logarithmic overhead: the error scales as $k\rho^k$, so with
$\log(1/\rho) \approx 2/\sqrt\kappa$, reaching accuracy $\epsilon$ solves
$k \approx \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$—the
asymptotic law plus a correction of order $\sqrt\kappa\log\kappa$.

Figure: Heavy ball at the tuning of Eq. 35.1.14 on the $\kappa=10$ example makes this proof visual for $\kappa = 10$.
On the left, the modulus of the dominant root sits flat at $\sqrt\beta$ across
the entire complex-root interval. On the right, in the complex plane, every
mode's root pair lies squarely on the circle of radius
$\sqrt{\beta^\star} = 0.52$, whereas gradient descent's real multipliers
stretch out to $\pm 0.82$. By allowing the roots to move off the real axis,
momentum lets the stiff and flat modes share a single small modulus instead of
forcing the flat mode to crawl at $1 - 2/\kappa$.

The proposition also explains the exact rates of the three trajectories in
Figure: Heavy ball on the $\kappa=10$ valley $\tfrac12(x^2+10y^2)$, with all…, where $\eta = 2/11$ places the two
modes at $\eta\lambda = 0.18$ and $1.82$. At $\beta = 0.85$, both modes lie
strictly inside the interval: the contraction rate is $\sqrt{0.85} = 0.92$,
and the complex roots produce the spiraling overshoot. The smallest $\beta$
whose interval still captures the slow mode,
$\beta = (1 - \sqrt{2/11})^2 \approx 0.33$, is the fastest choice for this
step size, achieving rate $0.57$. At $\beta = 0.05$, the interval
$[0.60, 1.50]$ misses both modes: the slow mode gets a real root $0.81$, while
the stiff mode gets a negative real root that flips sign on every step—an
alternation that a continuous-time physical oscillator can never produce.

![Heavy ball at the tuning of Eq. 35.1.14 on the $\kappa=10$ example. (a) For fixed $\beta$, the modulus of the larger root is flat at $\sqrt\beta$ wherever the roots are complex; the optimal tuning places the two extreme modes at the ends of that interval. (b) In the complex plane, every mode's root pair (labeled by its eigenvalue $\lambda$) lies on the circle of radius $\sqrt{\beta^\star}=0.52$, while gradient descent's factors span $[-0.82,0.82]$ on the real axis. The extreme modes are double roots, producing the factor $k$ in the error.](img/mdl-opt-hb-eigenvalues.svg)

<a id="fig_mdl-opt-hb-eigenvalues" name="fig_mdl-opt-hb-eigenvalues"></a>

Be aware that this $\sqrt\kappa$ theorem holds strictly for quadratics.
Lessard et al. (2016) constructed a one-dimensional, smooth,
strongly convex function on which heavy ball with the tuning
[Eq. 35.1.14](#eq_mdl-opt-hb-tuning) fails to converge from certain initializations,
trapping the iterates in a stable limit cycle (exercise
[Heavy ball beyond quadratics](#ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle)). Thus, the
widespread use of heavy-ball momentum in deep learning
(Sutskever et al., 2013) rests on the local quadratic picture
and empirical success rather than a global convergence theorem.

#### Nesterov's Look-Ahead <a id="nesterov-s-look-ahead" name="nesterov-s-look-ahead"></a>

One small modification recovers a global guarantee: evaluate the gradient not
at the current position $\mathbf{x}\_k$, but at the look-ahead point
$\mathbf{x}\_k + \beta\\,\mathbf{v}\_k$ where momentum is about to carry us.
**Nesterov's accelerated gradient** (Nesterov, 1983) updates via

$$
\mathbf{v}\_{k+1} = \beta\\, \mathbf{v}\_k - \eta\\, \nabla f(\mathbf{x}\_k + \beta\\, \mathbf{v}\_k),
\qquad
\mathbf{x}\_{k+1} = \mathbf{x}\_k + \mathbf{v}\_{k+1}.
$$

<p align="right">(35.1.16)</p>

<a id="eq_mdl-opt-nesterov" name="eq_mdl-opt-nesterov"></a>

That shift in evaluation point is the only difference from heavy ball.
Intuitively, if momentum is about to carry the iterate past the minimum, the
gradient at the look-ahead point already points back uphill and applies the
brakes before the overshoot occurs.

**Proposition (Nesterov on quadratics).** *Let $\kappa = L/\mu$. With
$\eta = 1/L$ and $\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$, every mode of a
quadratic with eigenvalues in $[\mu, L]$ has characteristic roots of modulus
at most $1 - 1/\sqrt\kappa$, with a double root at the slow mode
$\lambda = \mu$. Consequently, the error is bounded by
$C\\,k\\,(1 - 1/\sqrt\kappa)^k$.*

**Proof.** In a single mode with eigenvalue $\lambda$, write
$a = 1 - \eta\lambda \in [0, 1 - 1/\kappa]$. The velocity update becomes
$v\_{k+1} = a\beta v\_k - \eta\lambda u\_k$, giving
$u\_{k+1} = a u\_k + a\beta v\_k$. Substituting $v\_k = u\_k - u\_{k-1}$ yields the
recurrence $u\_{k+1} = (1 + \beta)a\\,u\_k - \beta a\\,u\_{k-1}$, whose
characteristic polynomial $z^2 - (1 + \beta)a\\,z + \beta a$ has discriminant
$a\\,[(1 + \beta)^2 a - 4\beta]$. For our choice of $\beta$,
$(1 + \beta)^2 = 4\kappa/(\sqrt\kappa + 1)^2$. At the slow mode
$a = (\kappa - 1)/\kappa$, the bracket evaluates to
$4(\kappa - 1)/(\sqrt\kappa + 1)^2 - 4\beta = 4\beta - 4\beta = 0$, giving a
double root at $(1 + \beta)a/2 = (\sqrt\kappa - 1)/\sqrt\kappa = 1 - 1/\sqrt\kappa$.
Every stiffer mode has a smaller $a$, making the bracket strictly negative and
producing complex roots (or roots at $0$ when $a = 0$) of modulus
$\sqrt{\beta a} \lt  \sqrt{\beta(1 - 1/\kappa)} = 1 - 1/\sqrt\kappa$.
$\blacksquare$

On quadratics, Nesterov's contraction factor is $0.684$ for $\kappa = 10$,
$0.900$ for $\kappa = 100$, and $0.968$ for $\kappa = 1000$—slightly slower
than heavy ball's $0.519$, $0.818$, and $0.939$, yet preserving the same
$\sqrt\kappa$ scaling. Crucially, unlike heavy ball, Nesterov's method keeps
its guarantees beyond quadratics, which we state here without proof
(Nesterov, 2018). On every $\mu$-strongly convex, $L$-smooth function,
Nesterov's update with the same constant $\beta$ satisfies
$f(\mathbf{x}\_k) - f^\star \le C\\,(1 - 1/\sqrt\kappa)^k$. (Mind the units:
this bounds the function gap $f - f^\star$, which scales as the squared
distance, so its exponent is half the exponent in the quadratic proposition.)
On smooth convex functions without strong convexity, a schedule
$\beta\_k \to 1$ achieves $f(\mathbf{x}\_k) - f^\star = O(1/k^2)$, improving on
gradient descent's $O(1/k)$. Moreover, this speed cannot be beaten in general:
no method that builds its iterates solely from past gradients can surpass
$O(1/k^2)$ or the $\sqrt\kappa$ dependence in the worst case, provided the
dimension is large relative to the number of iterations
(Nemirovski & Yudin, 1983). Exercise
[A lower bound for first-order methods](#ex_mdl-gradient-based-optimization-first-order-lower-bound) constructs
the worst-case function that proves this limit.

Let us now verify the iteration counts we quoted at the start of the section.
On $\mathrm{diag}(1, \kappa)$ starting from $(1, 1)$, gaining six digits
should cost gradient descent roughly $\tfrac{\kappa}{2}\log 10^6 \approx 6.9\\,\kappa$
steps and heavy ball somewhat more than $6.9\sqrt\kappa$.

<a id="gradient-based-optimization-momentum" name="gradient-based-optimization-momentum"></a>

```python
def iterations(lam, eta, beta=0.0, lookahead=False, tol=1e-6):
    """Steps until |x_k| <= tol |x_0| on f(x) = sum_i lam_i x_i^2 / 2."""
    x, v = np.array([1.0, 1.0]), np.zeros(2)
    n0 = np.linalg.norm(x)
    for k in range(1, 10**6):
        g = lam * (x + beta * v) if lookahead else lam * x
        v = beta * v - eta * g
        x = x + v
        if np.linalg.norm(x) <= tol * n0:
            return k

print('kappa      GD   heavy ball   Nesterov     GD/kappa   HB/sqrt(kappa)')
for kappa in [10.0, 100.0, 1000.0]:
    lam, sk = np.array([1.0, kappa]), np.sqrt(kappa)
    gd = iterations(lam, 2 / (1 + kappa))
    hb = iterations(lam, (2 / (1 + sk))**2, ((sk - 1) / (sk + 1))**2)
    na = iterations(lam, 1 / kappa, (sk - 1) / (sk + 1), lookahead=True)
    print(f'{kappa:5.0f} {gd:7d} {hb:9d} {na:10d}      '
          f'{gd / kappa:7.1f}     {hb / sk:7.1f}')
```

The table confirms every prediction. Gradient descent's step count divided by
$\kappa$ stays pinned at $6.9$, reaching $6{,}908$ iterations at
$\kappa = 1000$, while heavy ball finishes in just $315$. Notice that heavy
ball's ratio $k/\sqrt\kappa$ drifts gently upward ($8.5$, $9.3$, $10.0$) because
each extreme mode has a double root: its $2\times 2$ iteration matrix forms a
Jordan block, a repeated eigenvalue with only a single eigenvector
([The Jordan Normal Form](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-jordan)), whose $k$-th power brings in the factor $k$.
The refined prediction $k \approx \tfrac{\sqrt\kappa}{2}(\log 10^6 + \log k)$
matches closely ($8.6$, $9.2$, $9.8$), and at $\kappa = 10^4$, heavy ball takes
$1{,}056$ steps, a ratio of $10.6$ (exercise
[Heavy ball: the double root and the factor $k$](#ex_mdl-gradient-based-optimization-write-heavy-ball-eqref)).
Nesterov's $508$ iterations at $\kappa = 1000$ sit cleanly between the two,
just as its contraction factor $0.968$ versus heavy ball's $0.939$ predicts.
Because all three methods evaluate only one gradient per step, momentum's
speedup costs no extra gradient work. Yet $\sqrt\kappa$ is also the limit of
what gradients alone can achieve: by the first-order lower bound, no method
built solely from past gradients can beat it in high dimensions. Removing the
dependence on $\kappa$ altogether requires a step that actually models the
curvature ([Section 35.2](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-curvature-methods)).

### Summary <a id="summary" name="summary"></a>

Smoothness caps how far a gradient step can be trusted: on an $L$-smooth
objective, descent is guaranteed up to $\eta = 2/L$. On a quadratic, the best
fixed step contracts the error by $(\kappa - 1)/(\kappa + 1)$ per iteration,
forcing the step count to grow linearly with the condition number $\kappa$
because stability is governed by the stiffest mode while progress is governed
by the flattest. Momentum equalizes every mode at the shared contraction rate
$\sqrt\beta$, and its tuned factor $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ cuts
the iteration count from $O(\kappa)$ to $O(\sqrt\kappa)$ at no extra gradient
cost. On neural networks, sharpness rises to the stability ceiling $2/\eta$ of
the chosen step size, a phenomenon that the quadratic model explains only in
part. Three questions remain open: what an optimizer can achieve when it models
curvature directly ([Section 35.2](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-curvature-methods)), when a stationary
point is guaranteed to be a global minimum ([Section 35.3](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-convexity)), and
what changes when gradients are noisy
([Section 35.4](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#sec_mdl-stochastic-gradient-methods)).

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_mdl-gradient-based-optimization-show-that-is-de" name="ex_mdl-gradient-based-optimization-show-that-is-de"></a>**Preconditioned descent directions.** The proposition of
   [The Steepest Direction](#subsec_mdl-descent-directions) measures the length of a direction
   with the Euclidean norm. Choosing a different norm yields a different
   steepest-descent direction.
    1. Show that $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ is a
       descent direction for every positive definite matrix $\mathbf{P}$.
    1. Measure length by
       $\\|\mathbf{d}\\|\_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\\, \mathbf{d}}$.
       Show that the minimizer of $\nabla f(\mathbf{x})^\top \mathbf{d}$ over
       $\\|\mathbf{d}\\|\_{\mathbf{P}} = 1$ is proportional to
       $-\mathbf{P}^{-1}\nabla f(\mathbf{x})$, and identify the $\mathbf{P}$
       that recovers Newton's direction
       $-\big(\nabla^2 f(\mathbf{x})\big)^{-1}\nabla f(\mathbf{x})$, the
       subject of [Section 35.2](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-curvature-methods). The change of variables
       $\mathbf{u} = \mathbf{P}^{1/2}\mathbf{d}$ reduces the problem to the
       Euclidean case.

1. <a id="ex_mdl-gradient-based-optimization-smoothness-constants" name="ex_mdl-gradient-based-optimization-smoothness-constants"></a>[code] **Smoothness constants.** The smoothness constant $L$ of
   [Eq. 35.1.3](#eq_mdl-opt-smoothness) bounds the curvature of $f$, and for a
   logistic loss it can be computed directly from the data.
    1. Let $f$ be twice continuously differentiable and $L$-smooth. Show that
       $\\|\nabla^2 f(\mathbf{x})\\,\mathbf{v}\\| \le L\\,\\|\mathbf{v}\\|$ for all
       $\mathbf{x}$ and $\mathbf{v}$, and conclude that every Hessian
       eigenvalue lies in $[-L, L]$. This establishes the converse direction of
       the equivalence stated after [Eq. 35.1.3](#eq_mdl-opt-smoothness).
    1. Consider

       $$
       f(\mathbf{w}) = \frac1n \sum\_{i=1}^n \log\big(1 + \exp(-y\_i\\, \mathbf{x}\_i^\top \mathbf{w})\big) + \frac{\nu}{2}\\|\mathbf{w}\\|^2
       $$

       with labels $y\_i = \pm 1$ and $\nu = 0.1$—the `loss` function that we
       will use in the data cell of [Newton's Method](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-why-not-newton), where
       $\mathbf{x}\_i^\top$ is the $i$-th row of
       $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n = 200$, $d = 5$, with
       independent standard Gaussian entries). Show that
       $L = \lambda\_{\max}(\mathbf{X}^\top \mathbf{X})/(4n) + \nu$ is a valid
       smoothness constant and that the Hessian attains this bound at
       $\mathbf{w} = \mathbf{0}$.
    1. Compute this $L$ for a $200 \times 5$ matrix $\mathbf{X}$ of standard
       Gaussian entries and labels $y\_i \in \\{\pm 1\\}$ drawn with
       $P(y\_i = 1) = 1/(1 + \exp(-\mathbf{x}\_i^\top \mathbf{w}\_{\mathrm{true}}))$
       for $\mathbf{w}\_{\mathrm{true}} = (1, -2, 1.5, 0, 2)$. It comes out near $0.4$ for
       every draw; explain why using
       $\lambda\_{\max}(\mathbf{X}^\top\mathbf{X})/n \approx (1 + \sqrt{d/n})^2$
       for standard Gaussian entries. Count how many steps $\eta = 0.5$ (the
       reference step) and $\eta = 1/L$ each need from $\mathbf{w} = \mathbf{0}$
       to reach $\\|\nabla f(\mathbf{w})\\| \le 10^{-10}$. Which is faster, and
       does $\eta = 0.5$ stay below $2/L$?

1. <a id="ex_mdl-gradient-based-optimization-relaxed-smoothness" name="ex_mdl-gradient-based-optimization-relaxed-smoothness"></a>[code] **Clipping on the quartic.** Take $f(x) = \tfrac14 x^4$ and the
   clipped update $x \leftarrow x - \eta \min(1, c/|g|)\\, g$ with
   $g = x^3$.
    1. Show that $3x^2 \le 4 + |x|^3$ for all $x$, with equality at
       $|x| = 2$, so that $f$ satisfies [Eq. 35.1.8](#eq_mdl-opt-relaxed-smoothness)
       with $L\_0 = 4$ and $L\_1 = 1$. Show also that no $L\_0$ works with
       $L\_1 = 0$.
    1. Run the clipped update from $x\_0 = 3$ with $\eta = 0.3$ and $c = 1$,
       the step at which the unclipped iteration reached
       $6.5 \times 10^{103}$ in six steps. How many steps are clipped, and
       how far does each of them move $x$?
    1. Show that the clipped update decreases $|x|$ at every step, from every
       starting point $x\_0 \neq 0$, whenever $\eta\\, c^{2/3} \lt  2$. Treat the
       clipped case $|x| \gt  c^{1/3}$ and the unclipped case separately. Why
       can no fixed step without clipping have this property?

1. <a id="ex_mdl-gradient-based-optimization-steepest-other-norms" name="ex_mdl-gradient-based-optimization-steepest-other-norms"></a>**Steepest descent in other norms.** ● Problem
   [Preconditioned descent directions](#ex_mdl-gradient-based-optimization-show-that-is-de)b measures length
   by a norm $\\|\cdot\\|\_{\mathbf{P}}$ induced by an inner product. Norms that
   do not come from an inner product produce steepest directions of a very
   different form.
    1. Find the minimizers of $\nabla f(\mathbf{x})^\top \mathbf{d}$ over
       $\\|\mathbf{d}\\|\_\infty = 1$ and over $\\|\mathbf{d}\\|\_1 = 1$, together
       with their minimal slopes, and state when each minimizer is unique.
    1. Let the parameter be a matrix whose gradient $\mathbf{G}$ has reduced
       SVD $\mathbf{G} = \mathbf{U}\\, \mathrm{diag}(\sigma\_i)\\, \mathbf{V}^\top$,
       let the directional slope of $\mathbf{D}$ be
       $\mathrm{tr}(\mathbf{G}^\top \mathbf{D})$, and measure length by
       the spectral norm $\\|\mathbf{D}\\|\_2$. Show that the minimal slope over
       $\\|\mathbf{D}\\|\_2 \le 1$ is $-\sum\_i \sigma\_i$, attained at
       $\mathbf{D} = -\mathbf{U} \mathbf{V}^\top$—the polar factor that Muon
       applies to its momentum matrix ([Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)). Writing
       $\mathrm{tr}(\mathbf{G}^\top \mathbf{D}) = \sum\_i \sigma\_i\\, \mathbf{u}\_i^\top \mathbf{D}\\, \mathbf{v}\_i$
       is a helpful first step. This is the steepest-descent perspective of
       Bernstein & Newhouse (2024).

1. <a id="ex_mdl-gradient-based-optimization-write-heavy-ball-eqref" name="ex_mdl-gradient-based-optimization-write-heavy-ball-eqref"></a>[code] **Heavy ball: the double root and the factor $k$.** ● Apply heavy
   ball [Eq. 35.1.12](#eq_mdl-opt-heavy-ball) to $f(u) = \tfrac{\lambda}{2} u^2$.
    1. Write one iteration as a linear map on the state $(u\_k, u\_{k-1})$ and
       show that the characteristic polynomial of its $2 \times 2$ matrix
       is [Eq. 35.1.13](#eq_mdl-opt-hb-char-poly).
    1. At the tuning [Eq. 35.1.14](#eq_mdl-opt-hb-tuning), the two extreme modes have
       double eigenvalues $\sqrt{\beta^\star}$ and $-\sqrt{\beta^\star}$. Show
       that the matrix then has only a single eigenvector, and that the $k$-th
       power of the Jordan block
       $\left(\begin{smallmatrix}\rho&1\\\\0&\rho\end{smallmatrix}\right)$ has
       entry $k\rho^{k-1}$ above the diagonal.
    1. With $\\|\mathbf{e}\_k\\| \approx k\rho^k$ and
       $\log(1/\rho) \approx 2/\sqrt\kappa$, solve
       $k = \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$
       numerically for $\epsilon = 10^{-6}$ and
       $\kappa \in \\{10, 100, 1000\\}$, and compare $k/\sqrt\kappa$ with the
       momentum cell's column $8.5$, $9.3$, $10.0$.
    1. Run the momentum cell's heavy ball at $\kappa = 10^4$ and compare its
       step count with your prediction. Explain why the ratio $k/\sqrt\kappa$
       never settles to a constant as $\kappa$ grows.

1. <a id="ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle" name="ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle"></a>[code] **Heavy ball beyond quadratics.** ●
   Lessard et al. (2016) define a one-dimensional function
   through its gradient:

   $$
   \nabla f(x) = \begin{cases} 25x, & x \lt  1, \\\\ x + 24, & 1 \le x \lt  2, \\\\ 25x - 24, & x \ge 2. \end{cases}
   $$

    1. Show that $f$ is $\mu$-strongly convex with $\mu = 1$ and $L$-smooth
       with $L = 25$.
    1. Run heavy ball with the tuning [Eq. 35.1.14](#eq_mdl-opt-hb-tuning) for $300$
       steps from $x\_0 = 3.3$ with zero initial velocity, and run Nesterov's
       method [Eq. 35.1.16](#eq_mdl-opt-nesterov) with $\eta = 1/L$ and
       $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ from the same start,
       where $\kappa = L/\mu$. Plot $x\_k$ against $k$ for both methods.
    1. The heavy-ball iterates approach a period-three cycle that visits the
       piece $x \lt  1$ twice and the piece $x \ge 2$ once. Express the
       heavy-ball update across these pieces as a linear system for the three
       cycle points, solve it, and compare your solution with the simulation.
    1. Repeat the heavy-ball run from a grid of starting points on $[-6, 6]$
       and report the fraction that land on the cycle. Every piece of $f$ is a
       quadratic with curvature in $[\mu, L]$; why does the per-mode analysis
       behind [Eq. 35.1.15](#eq_mdl-opt-hb-rate) fail to apply to $f$?

1. <a id="ex_mdl-gradient-based-optimization-first-order-lower-bound" name="ex_mdl-gradient-based-optimization-first-order-lower-bound"></a>[code] **A lower bound for first-order methods.** ● This problem derives
   the $O(1/k^2)$ part of the bound of Nemirovski & Yudin (1983) quoted
   in [Momentum and Acceleration](#subsec_mdl-momentum-acceleration) (the smooth convex case), following
   the construction of Nesterov (2018). Here, a first-order method is
   any algorithm whose iterates satisfy
   $\mathbf{x}\_k \in \mathbf{x}\_0 + \mathrm{span}\\{\nabla f(\mathbf{x}\_0), \ldots, \nabla f(\mathbf{x}\_{k-1})\\}$;
   take $\mathbf{x}\_0 = \mathbf{0}$. For $p \le d$, let
   $\mathbf{A}\_p \in \mathbb{R}^{d \times d}$ be zero except for its leading
   $p \times p$ block, which is tridiagonal with $2$ on the diagonal and $-1$
   on both off-diagonals, and define

   $$
   f\_p(\mathbf{x}) = \frac{L}{4} \left( \tfrac12\\, \mathbf{x}^\top \mathbf{A}\_p\\, \mathbf{x} - x\_1 \right).
   $$

    1. Show that $f\_p$ is convex and $L$-smooth.
    1. Show that if $\mathbf{x}$ is supported on the first $j$ coordinates,
       then $\nabla f\_p(\mathbf{x})$ is supported on the first $j + 1$.
       Conclude that the $k$-th iterate of every first-order method is
       supported on the first $k$ coordinates.
    1. Show that the minimizer of $f\_p$ has entries
       $x\_i^\star = 1 - i/(p+1)$ for $i \le p$ and zero beyond, that the
       minimum value is $-\frac{L}{8}\big(1 - \frac{1}{p+1}\big)$, and that
       $\\|\mathbf{x}^\star\\|^2 \le (p+1)/3$.
    1. Let $2k + 1 \le d$. The functions $f\_{2k+1}$ and $f\_k$ agree on all
       vectors supported on the first $k$ coordinates. Use this fact to show
       that every first-order method applied to $f\_{2k+1}$ satisfies, with
       $\mathbf{x}^\star$ the minimizer of $f\_{2k+1}$,

       $$
       f\_{2k+1}(\mathbf{x}\_k) - \min f\_{2k+1} \\;\ge\\; \frac{3L\\, \\|\mathbf{x}\_0 - \mathbf{x}^\star\\|^2}{32\\,(k+1)^2}.
       $$

       Because the construction requires $d \ge 2k + 1$, the bound governs
       roughly the first $d/2$ iterations. In fixed dimension, long runs can
       eventually do better asymptotically, but for neural networks with $d$ in
       the millions this restriction never bites.
    1. For $k \in \\{5, 10, 25, 50, 100, 200, 400\\}$, run $k$ steps of gradient
       descent with $\eta = 1/L$ and of Nesterov's update
       [Eq. 35.1.16](#eq_mdl-opt-nesterov) with $\eta = 1/L$ and
       $\beta\_j = (j-1)/(j+2)$ at step $j = 1, 2, \ldots$ on $f\_{2k+1}$ with
       $d = 2k + 1$, and divide each suboptimality gap by the lower bound.
       Which ratio stays bounded as $k$ grows?

1. <a id="ex_mdl-gradient-based-optimization-edge-of-stability-momentum" name="ex_mdl-gradient-based-optimization-edge-of-stability-momentum"></a>[code] **Edge of stability with momentum.** ●●
   Cohen et al. (2021) report that when momentum is added, the
   sharpness settles at a threshold different from $2/\eta$.
    1. Use the iteration matrix from problem
       [Heavy ball: the double root and the factor $k$](#ex_mdl-gradient-based-optimization-write-heavy-ball-eqref)a to
       show that heavy ball [Eq. 35.1.12](#eq_mdl-opt-heavy-ball) on
       $f(x) = \tfrac{\lambda}{2} x^2$ with $0 \le \beta \lt  1$ converges if and
       only if $0 \lt  \eta\lambda \lt  2 + 2\beta$. Derive the corresponding
       stability interval for Nesterov's update [Eq. 35.1.16](#eq_mdl-opt-nesterov).
    1. Modify the edge-of-stability experiment of
       [The Edge of Stability](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_gd-edge-of-stability) to train with heavy ball
       and with Nesterov's update for $\beta \in \\{0.25, 0.5\\}$, choosing for
       each run a step size whose predicted threshold lies between $5$ and
       $12$. Track the sharpness against both $2/\eta$ and your threshold from
       (a).
    1. At which threshold does the sharpness settle? What does this imply for
       choosing $\eta$ from a sharpness measured at initialization when
       training with momentum?

[Discussions](https://d2l.discourse.group/t/36828)

