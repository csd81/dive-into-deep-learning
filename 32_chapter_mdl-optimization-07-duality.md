# Optimization — Part 7 of 9

Part 7 of 9 of [Optimization](32_chapter_mdl-optimization.md).

## Duality <a id="sec_mdl-lagrangian-duality" name="sec_mdl-lagrangian-duality"></a>

When an iterative solver stops making progress and reports convergence, a
natural question remains: is the point it returned actually optimal? For an
unconstrained convex function, a zero gradient settles the question at once
([Section 35.3](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-convexity)). With constraints, however, the optimum usually
sits on the boundary with a nonzero gradient
([Section 35.6](32_chapter_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality)), so that simple test
disappears. Both numerical solvers and mathematical proofs therefore need a
different tool: a reliable lower bound on the optimal value. In this section we
develop a systematic way to construct such bounds and uncover what the Lagrange
multipliers of the KKT conditions actually measure.

To see the difficulty concretely, return to the clipping problem of
[Inequality Constraints and the KKT Conditions](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-kkt-conditions). There we minimized the squared distance
$\tfrac12\\|\mathbf{x} - \mathbf{x}_0\\|^2$ to the target $\mathbf{x}_0 = (3, 4)$
over the unit disk $\\|\mathbf{x}\\| \le 1$, finding the optimum
$\mathbf{x}^\star = (0.6, 0.8)$ with optimal value $8$. (We write
$\mathbf{x}_0$ here instead of $\mathbf{y}$, reserving $\mathbf{y}$ for labels
and for the argument of the convex conjugate later.) Now imagine an iterative
solver stops at $\mathbf{x} = (0.55, 0.835)$. This point is feasible, since
$\\|\mathbf{x}\\|^2 = 0.9997 \le 1$, and achieves an objective value of $8.01$.
How can we tell whether $8.01$ is nearly optimal, or whether some other point
in the disk reaches $7$? The gradient at the true optimum is $(-2.4, -3.2)$,
nowhere near zero, and the disk contains infinitely many points, so checking
them one by one is out of the question.

The key idea is to fold the constraint into the objective. Add a nonnegative
multiple $\lambda \ge 0$ of the constraint function
$\tfrac12(\\|\mathbf{x}\\|^2 - 1)$ to the objective. At every feasible point this
added term is nonpositive, so minimizing the modified objective over *all* of
$\mathbb{R}^2$ must yield a value no larger than the constrained optimum. Each
choice of $\lambda \ge 0$ thus produces a lower bound through an unconstrained
minimization, and $\lambda = 4$ gives a bound of $8$—proving immediately that
the solver's $8.01$ is within $0.01$ of optimal. Searching for the tightest such
bound defines a companion optimization problem, the *dual problem*. Remarkably,
the dual problem is always convex, even when the original problem is not. For a
convex problem with a strictly feasible point, its optimal value matches the
constrained optimum, and its optimal multipliers tell us how rapidly the
optimal value improves when each constraint is relaxed.

In what follows, we first use this bounding idea to prove optimality for the
clipping problem and state *weak duality*, a two-line argument that holds for
every optimization problem. We then establish *strong duality* for convex
problems, whose proof contains the one subtle geometric step in the section,
and interpret the optimal multipliers as *shadow prices*, connecting weight
decay directly to norm constraints. After introducing the *convex conjugate* as
a convenient tool for computing duals of linearly constrained problems (which
can be skimmed on a first reading), we work through three revealing examples:
the support vector machine, water-filling power allocation, and a nonconvex
problem whose best dual bound stays strictly below its optimum. All
computations are small enough for NumPy, and `d2l` handles the plots.

<a id="mdl-lagrangian-duality-duality" name="mdl-lagrangian-duality-duality"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Dual Problem <a id="subsec_mdl-dual-problem" name="subsec_mdl-dual-problem"></a>

Our first goal is to prove that no feasible point of the clipping problem
achieves a value below $8$, without checking feasible points one by one. Every
lower bound in this section rests on a single elementary observation: at any
feasible point, every inequality constraint function is nonpositive.

#### A Lower Bound from One Multiplier <a id="a-lower-bound-from-one-multiplier" name="a-lower-bound-from-one-multiplier"></a>

Recall the clipping problem: minimize
$f(\mathbf{x}) = \tfrac12\\|\mathbf{x} - \mathbf{x}_0\\|^2$ with
$\mathbf{x}_0 = (3, 4)$, subject to
$g(\mathbf{x}) = \tfrac12(\\|\mathbf{x}\\|^2 - 1) \le 0$. Including the factor of
$\tfrac12$ in $g$ simply makes its gradient equal to $\mathbf{x}$. From the KKT
conditions we already know the solution:
$\mathbf{x}^\star = \mathbf{x}_0 / \\|\mathbf{x}_0\\| = (0.6, 0.8)$ with optimal
value $p^\star = \tfrac12(5 - 1)^2 = 8$, and optimal multiplier
$\lambda^\star = 4$, determined by the stationarity condition
$\nabla f(\mathbf{x}^\star) + \lambda^\star \mathbf{x}^\star = (-2.4, -3.2) + 4\\,(0.6, 0.8) = \mathbf{0}$.

Now pick any multiplier $\lambda \ge 0$ and any feasible point $\mathbf{x}$.
Because $g(\mathbf{x}) \le 0$ and $\lambda \ge 0$, their product
$\lambda g(\mathbf{x})$ is nonpositive, which means
$f(\mathbf{x}) + \lambda g(\mathbf{x}) \le f(\mathbf{x})$. Minimizing the
left-hand side over all of $\mathbb{R}^2$ can only make it smaller still, so
that unconstrained minimum is at most $f(\mathbf{x})$. Since this holds for
every feasible $\mathbf{x}$, it also holds for the best feasible $\mathbf{x}$:

$$
\min_{\mathbf{x} \in \mathbb{R}^2} \bigl[ f(\mathbf{x}) + \lambda g(\mathbf{x}) \bigr]
\\;\le\\; \min_{\\|\mathbf{x}\\| \le 1} f(\mathbf{x}) \\;=\\; p^\star
\qquad \textrm{for every } \lambda \ge 0 .
$$

Let us evaluate the left-hand side explicitly. The function being minimized is
the Lagrangian
$\mathcal{L}(\mathbf{x}, \lambda) = \tfrac12\\|\mathbf{x} - \mathbf{x}_0\\|^2 + \tfrac\lambda2(\\|\mathbf{x}\\|^2 - 1)$.
For any $\lambda \ge 0$, this is a convex quadratic in $\mathbf{x}$ with
Hessian $(1 + \lambda)\mathbf{I}$, so its unique minimizer occurs where the
gradient $(\mathbf{x} - \mathbf{x}_0) + \lambda \mathbf{x}$ vanishes:
$\mathbf{x}(\lambda) = \mathbf{x}_0 / (1 + \lambda)$. Increasing $\lambda$
shrinks $\mathbf{x}_0$ more strongly toward the origin. Substituting
$\mathbf{x}(\lambda)$ back into the Lagrangian—using
$\mathbf{x}(\lambda) - \mathbf{x}_0 = -\lambda\mathbf{x}_0 / (1 + \lambda)$ and
$\\|\mathbf{x}_0\\|^2 = 25$—gives
$\tfrac12\\|\mathbf{x}(\lambda) - \mathbf{x}_0\\|^2 = \tfrac{25}{2}\lambda^2/(1+\lambda)^2$
and $\tfrac\lambda2\\|\mathbf{x}(\lambda)\\|^2 = \tfrac{25}{2}\lambda/(1+\lambda)^2$.
Combining these two fractions cancels a factor of $(1 + \lambda)$, leaving the
minimum value as a simple function of $\lambda$:

$$
q(\lambda) \\;=\\; \frac{25}{2}\\,\frac{\lambda}{1 + \lambda} \\;-\\; \frac{\lambda}{2}.
$$

<p align="right">(35.7.1)</p>

<a id="eq_mdl-opt-ball-dual" name="eq_mdl-opt-ball-dual"></a>

The two terms pull in opposite directions. As $\lambda$ grows, the first term
rises toward $12.5$, while the second term—coming from the constant $-\tfrac12$
inside $g$—drops linearly without bound. The tightest lower bound sits where
these two effects balance.

Plugging in a few numbers makes this balance concrete: $q(0) = 0$,
$q(1) = 5.75$, $q(2) = 7.33$, $q(3) = 7.875$, $q(4) = 8$, $q(5) = 7.92$, and
$q(8) = 7.11$. Every single one of these values is a valid lower bound on
$p^\star$. Differentiating gives
$q'(\lambda) = \tfrac{25}{2(1 + \lambda)^2} - \tfrac12$, which vanishes when
$(1 + \lambda)^2 = 25$, or $\lambda = 4$. Since
$q''(\lambda) = -25/(1 + \lambda)^3 \lt  0$, $\lambda = 4$ is the unique maximum,
attaining $q(4) = 10 - 2 = 8 = p^\star$. The best lower bound equals the true
optimum, and the multiplier that achieves it is the KKT multiplier. This
certifies that the solver's value of $8.01$ is within $0.01$ of optimal; even
an unoptimized guess like $\lambda = 3$ already certifies that it is within
$0.135$.

Why does $\lambda = 4$ hit the optimum? Look at the constraint value at the
Lagrangian minimizer:
$g(\mathbf{x}(\lambda)) = \tfrac12\bigl(25/(1 + \lambda)^2 - 1\bigr)$. When
$\lambda \lt  4$, the multiplier is too weak to pull the minimizer inside the
unit disk (for example, $\mathbf{x}(1) = (1.5, 2)$ has norm $2.5$), so
$g(\mathbf{x}(\lambda)) \gt  0$ and the bound reflects an infeasible point. When
$\lambda \gt  4$, the multiplier pulls the minimizer too far inside (for example,
$\mathbf{x}(8)$ has norm $\tfrac59$), so $\lambda g(\mathbf{x}(\lambda)) \lt  0$
drags the bound back down. Right at $\lambda = 4$, the minimizer
$\mathbf{x}(4) = (0.6, 0.8)$ lands on the boundary circle, the penalty term
$\lambda g(\mathbf{x}(\lambda))$ vanishes, and the bound coincides with the
objective of a feasible point.

Let us plot $q(\lambda)$ alongside $p^\star$ across a grid of $\lambda$ values
to see how these bounds behave.

<a id="mdl-lagrangian-duality-a-lower-bound-from-one-multiplier" name="mdl-lagrangian-duality-a-lower-bound-from-one-multiplier"></a>

```python
x0 = np.array([3.0, 4.0])                             # the point to clip
f = lambda x: 0.5 * np.sum((x - x0) ** 2)             # objective
g = lambda x: 0.5 * (np.sum(x ** 2) - 1.0)            # constraint g(x) <= 0
x_of = lambda lam: x0 / (1 + lam)                     # minimizer of L(., lam)
q = lambda lam: f(x_of(lam)) + lam * g(x_of(lam))     # dual function
p_star = f(x0 / np.linalg.norm(x0))                   # value at the clipped point
lams = np.linspace(0.0, 12.0, 1201)
qs = np.array([q(l) for l in lams])
d2l.plot(lams, [qs, np.full_like(lams, p_star)], 'lambda', 'value',
         legend=['dual function q(lambda)', 'p* = 8'])
```

The resulting curve is concave and stays everywhere below the horizontal line
$p^\star = 8$, touching it once at $\lambda = 4$. Surprisingly, concavity here
has nothing to do with the geometry of the disk: as we now show, the dual
function is concave for *every* optimization problem.

#### The Lagrange Dual Function <a id="the-lagrange-dual-function" name="the-lagrange-dual-function"></a>

Nothing in the bounding argument above depended on the clipping problem. Let us
apply the same construction to the general constrained problem from
[Inequality Constraints and the KKT Conditions](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-kkt-conditions),

$$
\min_{\mathbf{x} \in \mathcal{D}}\\; f(\mathbf{x}) \quad \textrm{subject to} \quad
g_i(\mathbf{x}) \le 0,\\; i = 1, \ldots, m, \qquad h_j(\mathbf{x}) = 0,\\; j = 1, \ldots, p,
$$

with optimal value $p^\star$, defined as the infimum of $f$ over all feasible
points (with $p^\star = +\infty$ if no feasible point exists). Here
$\mathcal{D}$ is the domain on which $f$ and all constraint functions are
defined; it is simply $\mathbb{R}^n$ unless we keep a set as a hard constraint,
as we will do with $[0, 1]$ in the duality-gap example at the end of this
section. The Lagrangian introduces one multiplier per constraint,

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}) + \sum_{i=1}^m \lambda_i\\, g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j\\, h_j(\mathbf{x}),
$$

with $\lambda_i \ge 0$ for inequalities and $\nu_j \in \mathbb{R}$ unconstrained
in sign for equalities. We write $\boldsymbol{\lambda} \succeq 0$ to mean
$\lambda_i \ge 0$ for every coordinate $i$.

Minimizing the Lagrangian over $\mathbf{x}$ for fixed multipliers turns our
lower-bound construction into a function of $(\boldsymbol{\lambda}, \boldsymbol{\nu})$.
The **Lagrange dual function** is

$$
q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}}\\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}).
$$

<p align="right">(35.7.2)</p>

<a id="eq_mdl-opt-dual-function" name="eq_mdl-opt-dual-function"></a>

In words, $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ asks how low $f$ can go
once we drop the hard constraints and replace them with linear penalties
weighted by $\boldsymbol{\lambda}$ and $\boldsymbol{\nu}$. For the clipping
problem this gave [Eq. 35.7.1](#eq_mdl-opt-ball-dual). In general, the infimum need
not be attained, and it can even be $-\infty$. For example, suppose we minimize
$x$ subject to $-x \le 0$: the Lagrangian $(1 - \lambda)x$ is unbounded below
unless $\lambda = 1$, so $q(1) = 0$ and $q(\lambda) = -\infty$ for all other
$\lambda$. A bound of $-\infty$ is trivially valid but useless. The set of
multipliers where $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \gt  -\infty$ is
called the *effective domain* of $q$; when we derive the support vector machine
dual below, this implicit domain restriction will surface as an explicit
equality constraint.

Two fundamental properties of $q$ hold with no assumptions whatsoever on $f$,
$g_i$, or $h_j$—not even convexity or differentiability.

**Proposition (the dual function is concave).** *For any primal problem,
$q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ in [Eq. 35.7.2](#eq_mdl-opt-dual-function)
is concave.*

**Proof.** Fix any $\mathbf{x} \in \mathcal{D}$. Because the multipliers enter
$\mathcal{L}$ linearly, the map
$(\boldsymbol{\lambda}, \boldsymbol{\nu}) \mapsto \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$
is affine. The dual function $q$ is the pointwise infimum of this family of
affine functions. Its **hypograph**—the set of points lying on or below its
graph—is therefore the intersection of the half-spaces below these affine
functions. Since any intersection of convex sets is convex, $q$ is concave.
$\blacksquare$

[Figure: The dual function of the clipping problem as a lower envelope](#fig_mdl-opt-dual-envelope) draws this construction for the clipping
problem. Each dashed line is the Lagrangian of one fixed $\mathbf{x}$ as a
function of $\lambda$, and $q$ is the curve that stays below all of them. The
objective of the clipping problem happens to be convex, but the argument never
used that: a lower envelope of lines is concave whatever shape $f$ and $g$
have.

![The dual function of the clipping problem as a lower envelope. Each fixed $\mathbf{x}$ contributes one line $\lambda \mapsto \mathcal{L}(\mathbf{x}, \lambda)$ (dashed), and $q(\lambda)$ is the lowest value that any of these lines takes at $\lambda$. The lines drawn belong to the minimizers $\mathbf{x}(\lambda) = \mathbf{x}_0/(1+\lambda)$ for several values of $\lambda$, and each touches $q$ at its own $\lambda$ (dots). The line of $\mathbf{x}^\star = \mathbf{x}(4)$ is flat because $g(\mathbf{x}^\star) = 0$; it touches $q$ at the maximum $d^\star = q(4) = p^\star = 8$.](img/mdl-opt-dual-envelope.svg)

<a id="fig_mdl-opt-dual-envelope" name="fig_mdl-opt-dual-envelope"></a>

**Proposition (weak duality).** *If $\mathbf{x}$ is feasible and
$\boldsymbol{\lambda} \succeq 0$, then
$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le f(\mathbf{x})$. Consequently,*

$$
d^\star \\;=\\; \sup_{\boldsymbol{\lambda} \succeq 0,\\, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu})
\\;\le\\; \inf_{\mathbf{x}\ \textrm{feasible}} f(\mathbf{x}) \\;=\\; p^\star.
$$

<p align="right">(35.7.3)</p>

<a id="eq_mdl-opt-weak-duality" name="eq_mdl-opt-weak-duality"></a>

**Proof.** For any feasible $\mathbf{x}$ and any $\boldsymbol{\lambda} \succeq 0$,
we have $\lambda_i g_i(\mathbf{x}) \le 0$ (since $\lambda_i \ge 0$ and
$g_i(\mathbf{x}) \le 0$) and $\nu_j h_j(\mathbf{x}) = 0$. Therefore,

$$
q(\boldsymbol{\lambda}, \boldsymbol{\nu})
\\;\le\\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
\\;=\\; f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})
\\;\le\\; f(\mathbf{x}).
$$

Taking the supremum over $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ with
$\boldsymbol{\lambda} \succeq 0$ on the left and the infimum over feasible
$\mathbf{x}$ on the right yields [Eq. 35.7.3](#eq_mdl-opt-weak-duality). $\blacksquare$

Weak duality is the two-line inequality that turned every $q(\lambda)$ in the
clipping problem into a certified lower bound. It is also the exact engine
behind KKT sufficiency in [Inequality Constraints and the KKT Conditions](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-kkt-conditions), where evaluating
the same chain at the KKT multipliers makes both inequalities tight via
complementary slackness.

Maximizing $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ over
$\boldsymbol{\lambda} \succeq 0$ and $\boldsymbol{\nu}$ is called the **dual
problem**. Because it maximizes a concave function over a convex set, the dual
problem is *always* a convex optimization problem, even when the primal problem
is badly nonconvex. Its optimal value $d^\star$ is the tightest lower bound
this construction can provide, and every dual-feasible
$(\boldsymbol{\lambda}, \boldsymbol{\nu})$ gives a valid lower bound. The
nonnegative difference $p^\star - d^\star \ge 0$ is the **duality gap**. For
the clipping problem the gap was zero, whereas our final worked example will
exhibit a strict gap. The natural next question is when we can guarantee in
advance that the gap vanishes.

### Strong Duality <a id="subsec_mdl-strong-duality" name="subsec_mdl-strong-duality"></a>

In the clipping problem, the best dual bound matched the primal optimum
exactly. For a nonconvex problem, however, the dual bound can fall strictly
short, certifying only part of the answer. Fortunately, two mild ingredients—
convexity and a single strictly feasible point—are enough to close the gap. A
simple geometric view of the attainable constraint and objective values shows
why both are needed.

#### Slater's Condition <a id="slater-s-condition" name="slater-s-condition"></a>

**Proposition (Slater's condition implies strong duality).** *Suppose the
problem is convex ($f$ and every $g_i$ convex, every $h_j$ affine) and
satisfies Slater's condition ([Constraint Qualifications and Sufficiency](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-constraint-qualifications)): there exists a
feasible point $\bar{\mathbf{x}}$ in the relative interior of $\mathcal{D}$
such that $g_i(\bar{\mathbf{x}}) \lt  0$ for every inequality constraint $g_i$
that is not affine. Then $d^\star = p^\star$, and whenever $p^\star$ is finite,
the dual optimum is attained.*

This is the same constraint qualification introduced for convex problems in
[Inequality Constraints and the KKT Conditions](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-kkt-conditions): at least one point must sit strictly
inside all curved inequality constraints. (See
Boyd & Vandenberghe (2004), section 5.3.2 for the full proof in multiple
dimensions.) The clipping problem satisfies Slater's condition effortlessly:
both $f$ and $g$ are convex, and the origin $\mathbf{0}$ satisfies
$g(\mathbf{0}) = -\tfrac12 \lt  0$. Thus $q(4) = p^\star$ was guaranteed before we
ever computed a derivative.

To understand *why* convexity and strict feasibility close the gap, consider a
problem with a single inequality constraint $g(\mathbf{x}) \le 0$. Map every
point $\mathbf{x} \in \mathcal{D}$ to the pair $(g(\mathbf{x}), f(\mathbf{x}))$
of its constraint value and objective value, and collect all points lying above
and to the right of these pairs:

$$
\mathcal{A} = \bigl\lbrace  (u, t) : u \ge g(\mathbf{x}),\ t \ge f(\mathbf{x})
\ \textrm{for some } \mathbf{x} \in \mathcal{D} \bigr\rbrace .
$$

In this $(u, t)$-plane, feasible points correspond to $u \le 0$, so the primal
optimum $p^\star$ is simply the lowest height $t$ that $\mathcal{A}$ reaches on
the vertical axis $u = 0$. Now fix $\lambda \ge 0$. Over all $(u, t)$
contributed by a given $\mathbf{x}$, the linear function $t + \lambda u$ is
minimized at $(g(\mathbf{x}), f(\mathbf{x}))$, so
$q(\lambda) = \inf_{(u, t) \in \mathcal{A}} (t + \lambda u)$. Geometrically, we
take a line $t + \lambda u = c$ of slope $-\lambda$ and push it upward from
below until it just supports $\mathcal{A}$; its intercept on the vertical axis
$u = 0$ is $q(\lambda)$. Because the entire set $\mathcal{A}$ lies on or above
this supporting line, the intercept $q(\lambda)$ can never exceed $p^\star$.
This is weak duality made visible ([Figure: The supporting-line geometry of duality](#fig_mdl-opt-primal-dual-gap)).

![The supporting-line geometry of duality. Every $\mathbf{x}$ maps to $(g(\mathbf{x}),f(\mathbf{x}))$; the shaded set $\mathcal{A}$ contains these pairs and all points above and to the right of them. Evaluating the dual at $\lambda$ pushes a line of slope $-\lambda$ up until it supports $\mathcal{A}$ from below, and its intercept at $u=0$ is $q(\lambda)$. (a) The clipping problem: $\mathcal{A}$ is convex and $\mathbf{0}$ is strictly feasible, so the optimal supporting line touches at $(0,p^\star)$ with slope $-4$, giving $d^\star=p^\star=8$. (b) Minimizing $-x^2$ on $[0,1]$ subject to $x\le\tfrac12$: $\mathcal{A}$ is nonconvex, so the highest supporting line passes strictly below $(0,p^\star)$, leaving $d^\star=-\tfrac12\lt -\tfrac14=p^\star$.](img/mdl-opt-primal-dual-gap.svg)

<a id="fig_mdl-opt-primal-dual-gap" name="fig_mdl-opt-primal-dual-gap"></a>

With this geometry in place, the proof of strong duality for a single
inequality constraint becomes transparent.

**Proof (one inequality constraint with $g(\bar{\mathbf{x}}) \lt  0$, $p^\star$ finite).**
First, $\mathcal{A}$ is convex. Take any two points $(u_1, t_1)$ and
$(u_2, t_2)$ in $\mathcal{A}$, contributed by $\mathbf{x}_1$ and $\mathbf{x}_2$,
and any $\theta \in [0, 1]$. By convexity of $g$, the midpoint
$\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ satisfies
$g(\mathbf{x}_\theta) \le \theta g(\mathbf{x}_1) + (1 - \theta) g(\mathbf{x}_2) \le \theta u_1 + (1 - \theta) u_2$,
and the same inequality holds for $f$. Hence the convex combination of
$(u_1, t_1)$ and $(u_2, t_2)$ belongs to $\mathcal{A}$.

Second, $(0, p^\star)$ lies on the boundary of $\mathcal{A}$: it is a limit of
points in $\mathcal{A}$, whereas $(0, p^\star - \varepsilon) \notin \mathcal{A}$
for every $\varepsilon \gt  0$. Every boundary point of a convex set admits a
supporting line: there exists a nonzero vector $(\lambda, \gamma) \neq (0, 0)$
such that $\gamma t + \lambda u \ge \gamma p^\star$ for all
$(u, t) \in \mathcal{A}$ (Boyd & Vandenberghe (2004), section 2.5.2; this
is the same geometric fact that produces subgradients in
[Section 35.3](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-convexity)). Because $\mathcal{A}$ extends indefinitely upward
and to the right, we must have $\gamma \ge 0$ and $\lambda \ge 0$.

Could $\gamma = 0$? If so, the supporting line is vertical and $\lambda \gt  0$,
forcing $\lambda u \ge 0$ (and thus $u \ge 0$) throughout $\mathcal{A}$. That
contradicts the strictly feasible point $\bar{\mathbf{x}}$, which contributes
$u = g(\bar{\mathbf{x}}) \lt  0$. Therefore $\gamma \gt  0$. Dividing by $\gamma$
yields $t + (\lambda/\gamma)\\,u \ge p^\star$ for all $(u, t) \in \mathcal{A}$,
which means $q(\lambda/\gamma) \ge p^\star$. Combined with weak duality,
$q(\lambda/\gamma) = p^\star$: the dual optimum is attained and equals
$p^\star$. $\blacksquare$

Notice how cleanly the two hypotheses separate in the proof. Convexity is used
once, to make $\mathcal{A}$ convex so that a supporting line exists at
$(0, p^\star)$. Slater's condition is used once, to prevent that supporting
line from being vertical, which would correspond to an infinite multiplier. In
panel (a) of [Figure: The supporting-line geometry of duality](#fig_mdl-opt-primal-dual-gap), for the clipping problem,
a point of norm $\\|\mathbf{x}\\| = r$ has minimum objective $\tfrac12(5 - r)^2$
and constraint value $u = \tfrac12(r^2 - 1)$, so the lower boundary of
$\mathcal{A}$ is the curve $t = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$. Its
slope at $u = 0$ is $-4$, matching the optimal supporting line of slope
$-\lambda^\star = -4$. Panel (b) previews the nonconvex example at the end of
this section: there $\mathcal{A}$ bends the wrong way, so every line below
$\mathcal{A}$ passes strictly underneath $(0, p^\star)$.

#### Saddle Points <a id="saddle-points-2" name="saddle-points-2"></a>

Strong duality can also be restated purely in terms of the Lagrangian, without
even mentioning the dual function. Observe that we can rewrite the primal
problem as a min--max problem: for any $\mathbf{x} \in \mathcal{D}$,

$$
\sup_{\boldsymbol{\lambda} \succeq 0,\\, \boldsymbol{\nu}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= \begin{cases} f(\mathbf{x}) & \textrm{if } \mathbf{x} \textrm{ is feasible}, \\\\ +\infty & \textrm{otherwise}. \end{cases}
$$

If $\mathbf{x}$ violates any constraint, we can scale the corresponding
multiplier to drive $\mathcal{L}$ to $+\infty$; if $\mathbf{x}$ is feasible,
the best the multipliers can do is set $\lambda_i = 0$ on every slack
constraint, leaving $f(\mathbf{x})$. Consequently,
$p^\star = \inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \mathcal{L}$,
while by definition
$d^\star = \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L}$.
Weak duality is simply the universal inequality $\sup \inf \le \inf \sup$,
which holds for any function of two variables. Strong duality says that we can
swap the order of minimization and maximization without changing the value.
When both optima are attained, this swapability is equivalent to the existence
of a saddle point of the Lagrangian.

**Proposition (strong duality is a saddle point).** *Suppose strong duality
holds and both optima are attained, at a primal optimum $\mathbf{x}^\star$ and
a dual optimum $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Then
$(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ is a*
**saddle point** *of the Lagrangian: for all $\mathbf{x} \in \mathcal{D}$, all
$\boldsymbol{\lambda} \succeq 0$, and all $\boldsymbol{\nu}$,*

$$
\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
\\;\le\\; \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\\;\le\\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star).
$$

<p align="right">(35.7.4)</p>

<a id="eq_mdl-opt-saddle-point" name="eq_mdl-opt-saddle-point"></a>

*Conversely, any saddle point of $\mathcal{L}$ over
$\mathbf{x} \in \mathcal{D}$ and $(\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu})$
closes the duality gap, with saddle value $p^\star = d^\star$.*

**Proof.** By definition of $q$ and weak duality,

$$
d^\star
= q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
= \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\\;\le\\; \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\\;\le\\; f(\mathbf{x}^\star)
= p^\star,
$$

where the final inequality holds because $\lambda_i^\star \ge 0$ and
$g_i(\mathbf{x}^\star) \le 0$ make every penalty term nonpositive. Strong
duality ($d^\star = p^\star$) forces every inequality in this chain to be an
equality. Equality on the left means $\mathbf{x}^\star$ minimizes
$\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$,
giving the right-hand inequality of [Eq. 35.7.4](#eq_mdl-opt-saddle-point). Equality
on the right forces $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$, which
is complementary slackness. Hence, for any $\boldsymbol{\lambda} \succeq 0$ and
$\boldsymbol{\nu}$,
$\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}^\star) + \sum_i \lambda_i g_i(\mathbf{x}^\star)
\le f(\mathbf{x}^\star)
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$,
giving the left-hand inequality of [Eq. 35.7.4](#eq_mdl-opt-saddle-point).

Conversely, if $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$
is a saddle point, then

$$
\begin{aligned}
\inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0,\\, \boldsymbol{\nu}} \mathcal{L}
&\le \sup_{\boldsymbol{\lambda} \succeq 0,\\, \boldsymbol{\nu}} \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \\
&= \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\le \sup_{\boldsymbol{\lambda} \succeq 0,\\, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L},
\end{aligned}
$$

which shows $p^\star \le d^\star$. Weak duality supplies the reverse
inequality, so $p^\star = d^\star$. $\blacksquare$

In our clipping example, the saddle point is
$(\mathbf{x}^\star, \lambda^\star) = ((0.6, 0.8), 4)$: perturbing $\mathbf{x}$
away from $\mathbf{x}^\star$ increases $\mathcal{L}(\cdot, 4)$, while varying
$\lambda$ leaves $\mathcal{L}(\mathbf{x}^\star, \lambda) = 8$ flat because
$g(\mathbf{x}^\star) = 0$.

Strong duality brings three practical benefits:

- *The dual can be simpler or smaller than the primal.* The support vector
  machine dual has one variable per data point with simple sign constraints and
  at most one equality; the ridge regression dual in
  Exercise [The dual of ridge regression](32_chapter_mdl-optimization-08-duality.md#ex_mdl-lagrangian-duality-ridge-dual) reduces to a linear
  system of size equal to the number of examples rather than the feature
  dimension.
- *Every dual point gives a stopping criterion.* For any primal-feasible
  $\mathbf{x}$ and any dual-feasible $(\boldsymbol{\lambda}, \boldsymbol{\nu})$,
  the gap $f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ upper-bounds
  how far $f(\mathbf{x})$ can be from $p^\star$.
- *The dual solution helps recover the primal solution.* By
  [Eq. 35.7.4](#eq_mdl-opt-saddle-point), $\mathbf{x}^\star$ is *among* the
  minimizers of $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$.
  When that minimizer is unique (for instance, when $f$ is strictly convex), it
  immediately gives $\mathbf{x}^\star$, as in the clipping problem where
  $\mathbf{x}(4) = \mathbf{x}_0 / 5 = \mathbf{x}^\star$. When the minimizer is
  not unique, feasibility and complementary slackness pick $\mathbf{x}^\star$
  out of the minimizer set. In a linear program,
  $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star)$ is flat in $\mathbf{x}$; in
  the SVM with an unpenalized offset below, minimizing the Lagrangian leaves
  the offset undetermined, and complementary slackness pins it down.

The saddle-point proposition also settles the necessity of the KKT conditions,
which [Inequality Constraints and the KKT Conditions](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-kkt-conditions) established as sufficient for convex
problems. Suppose a convex problem with differentiable $f$, $g_i$, and $h_j$ on
$\mathcal{D} = \mathbb{R}^n$ satisfies Slater's condition and attains its
optimum at $\mathbf{x}^\star$. Then strong duality holds with an attained dual
optimum $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Because
$\mathbf{x}^\star$ minimizes
$\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ over
all of $\mathbb{R}^n$, its gradient $\nabla_{\mathbf{x}} \mathcal{L}$ vanishes
there, and as we just saw, complementary slackness holds as well. Combined with
primal and dual feasibility, these are precisely the four KKT conditions: under
Slater's condition, they are both necessary and sufficient.

Finally, the min--max structure appears even in deep learning problems that have
no explicit constraints. Generative adversarial networks
([Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan)) and adversarial training are formulated directly as
$\min_{\boldsymbol{\theta}} \max_{\boldsymbol{\phi}}$ games
(Goodfellow et al., 2014; Madry et al., 2018).
Without a saddle point, a gap can separate their $\min\max$ and $\max\min$
values. Even when a saddle point does exist, taking simultaneous gradient
descent steps in the minimizing variable and ascent steps in the maximizing
variable can fail to converge: for the simple bilinear objective $xy$, whose
saddle point is the origin, simultaneous descent--ascent spirals outward for
every positive step size
(Exercise [Gradient descent--ascent](32_chapter_mdl-optimization-08-duality.md#ex_mdl-lagrangian-duality-descent-ascent)).

### Multipliers as Prices <a id="subsec_mdl-shadow-prices" name="subsec_mdl-shadow-prices"></a>

What is a constraint worth? In the clipping problem, if we slightly enlarge the
unit disk, how much closer to $\mathbf{x}_0$ can we get? The optimal Lagrange
multiplier answers that question directly. Even better, the same sensitivity
argument reveals that for a convex loss, weight decay and a norm constraint on
the weights trace out the exact same family of solutions.

#### Shadow Prices <a id="shadow-prices" name="shadow-prices"></a>

To measure the value of each constraint, perturb its right-hand side and track
how the optimal objective changes. For perturbation vectors
$\mathbf{u} \in \mathbb{R}^m$ and $\mathbf{v} \in \mathbb{R}^p$, define the
perturbed optimal value

$$
p^\star(\mathbf{u}, \mathbf{v}) = \inf\\,\\{ f(\mathbf{x}) : g_i(\mathbf{x}) \le u_i,\\; h_j(\mathbf{x}) = v_j \\}.
$$

At $(\mathbf{0}, \mathbf{0})$ we recover the original optimum
$p^\star(\mathbf{0}, \mathbf{0})$, while taking $u_i \gt  0$ relaxes the $i$-th
inequality constraint. We have already seen this function geometrically: for a
single inequality constraint, $p^\star(u)$ is the lowest height $t$ that the
set $\mathcal{A}$ in [Figure: The supporting-line geometry of duality](#fig_mdl-opt-primal-dual-gap) reaches at
horizontal coordinate $u$. The lower boundary of $\mathcal{A}$ is the graph of
$p^\star(u)$, and the supporting line of slope $-\lambda^\star$ lies everywhere
below it. The next proposition extends that geometric inequality to any number
of constraints.

**Proposition (multipliers are shadow prices).** *Suppose strong duality
holds with dual optimum $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$.
Then for all $\mathbf{u}$ and $\mathbf{v}$,*

$$
p^\star(\mathbf{u}, \mathbf{v}) \\;\ge\\; p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top} \mathbf{u} - \boldsymbol{\nu}^{\star\top} \mathbf{v},
$$

<p align="right">(35.7.5)</p>

<a id="eq_mdl-opt-shadow-price" name="eq_mdl-opt-shadow-price"></a>

*and if $p^\star$ is differentiable at $(\mathbf{0}, \mathbf{0})$, then
$\nabla_{\mathbf{u}} p^\star = -\boldsymbol{\lambda}^\star$ and
$\nabla_{\mathbf{v}} p^\star = -\boldsymbol{\nu}^\star$ there.*

**Proof.** Let $\mathbf{x}$ be any point feasible for the perturbed problem, so
$g_i(\mathbf{x}) \le u_i$ and $h_j(\mathbf{x}) = v_j$. Using strong duality,
the definition of $q$ as an infimum, $\lambda_i^\star \ge 0$, and the perturbed
constraints, we obtain

$$
\begin{aligned}
p^\star(\mathbf{0}, \mathbf{0}) &= q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\le f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x}) \\
&\le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}.
\end{aligned}
$$

Taking the infimum over all perturbed-feasible $\mathbf{x}$ yields
[Eq. 35.7.5](#eq_mdl-opt-shadow-price). If $p^\star$ is differentiable at the origin,
the nonnegative function
$p^\star(\mathbf{u}, \mathbf{v}) - p^\star(\mathbf{0}, \mathbf{0}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$
attains its global minimum of $0$ at $(\mathbf{0}, \mathbf{0})$, so its
gradient must vanish there. $\blacksquare$

The optimal multiplier $\lambda_i^\star$ is called the **shadow price** of
constraint $i$: it measures the rate at which the optimal value improves as the
constraint is relaxed. Notice that [Eq. 35.7.5](#eq_mdl-opt-shadow-price) is global,
holding for perturbations of *any* size. Relaxing constraint $i$ by $u_i \gt  0$
can lower the optimal value by at most $\lambda_i^\star u_i$, whereas
tightening it by the same amount raises the optimal value by at least
$\lambda_i^\star u_i$; to first order, when $p^\star$ is differentiable, the
change is $-\lambda_i^\star u_i$. A slack constraint has $\lambda_i^\star = 0$
by complementary slackness, matching intuition: loosening a constraint that is
not binding cannot improve the optimum.

Let us check this on the clipping problem. Relaxing $g(\mathbf{x}) \le 0$ to
$g(\mathbf{x}) \le u$ expands the disk to radius $r = \sqrt{1 + 2u}$, giving
$p^\star(u) = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$—the lower boundary of
$\mathcal{A}$ we computed earlier—whose derivative at $u = 0$ is indeed
$-4 = -\lambda^\star$. If we relax the constraint by $u = \tfrac12$ (a disk of
radius $\sqrt2$), the new optimum is
$p^\star(\tfrac12) = \tfrac12(5 - \sqrt2)^2 \approx 6.43$, safely above the
global lower bound $8 - 4 \cdot \tfrac12 = 6$ guaranteed by
[Eq. 35.7.5](#eq_mdl-opt-shadow-price).

One subtlety is worth keeping in mind: a multiplier depends on how the
constraint is scaled. Here $\lambda^\star = 4$ prices $u$, which is *half* the
squared radius, rather than the radius $r$ itself. Per unit of radius, the
chain rule gives $\mathrm{d}p^\star / \mathrm{d}r = -(5 - r)$, which equals $r$
times the derivative with respect to $u$ and matches $-\lambda^\star$ only
because $r = 1$. Rescaling a constraint rescales its multiplier accordingly:
writing $\\|\mathbf{x}\\|^2 - 1 \le 0$ without the factor of $\tfrac12$ would
halve the multiplier to $2$.

The closest-point problem of [The Closest Point on a Hyperplane](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-closest-point) illustrates the
equality case. There, the minimum of $\tfrac12\\|\mathbf{x}\\|^2$ over the
hyperplane $\mathbf{a}^\top\mathbf{x} = b$ is
$p^\star(b) = b^2 / (2\\|\mathbf{a}\\|^2)$, and
$\partial p^\star / \partial b = -\nu^\star$ is simply
[Eq. 35.7.5](#eq_mdl-opt-shadow-price) applied to the perturbation
$h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = v$, which shifts the
hyperplane to $b + v$. That explains the increase of $0.02 = 0.2 \cdot 0.1$
that we observed numerically in that section.

#### Weight Decay and Norm Constraints <a id="subsec_mdl-weight-decay-duality" name="subsec_mdl-weight-decay-duality"></a>

In deep learning, we regularly control model complexity either by adding weight
decay ([Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay)) to a training loss $\ell(\mathbf{w})$ or by
imposing a hard norm constraint on the weights. Using the book's convention,
these two problems are

$$
\min_{\mathbf{w}}\\; \ell(\mathbf{w}) + \frac{\lambda}{2} \\|\mathbf{w}\\|^2
\qquad \textrm{and} \qquad
\min_{\mathbf{w}}\\; \ell(\mathbf{w}) \quad \textrm{subject to} \quad \tfrac12\\|\mathbf{w}\\|^2 \le \tfrac12 r^2 .
$$

At a stationary point of the penalized problem,
$\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$. For the constrained
problem, introducing a multiplier $\lambda \ge 0$ for
$g(\mathbf{w}) = \tfrac12\\|\mathbf{w}\\|^2 - \tfrac12 r^2$ produces the KKT
stationarity condition $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$:
the very same equation, with the weight-decay coefficient playing the role of
the Lagrange multiplier.

When the loss $\ell$ is *convex*, this equivalence works in both directions.
Going from penalty to constraint, let $\mathbf{w}_\lambda$ minimize the
penalized objective and choose the norm budget $r = \\|\mathbf{w}_\lambda\\|$.
Then $\mathbf{w}_\lambda$ is feasible, the constraint is active (satisfying
complementary slackness), and KKT stationarity holds automatically. Because the
KKT conditions are sufficient for convex problems
([Inequality Constraints and the KKT Conditions](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-kkt-conditions)), $\mathbf{w}_\lambda$ solves the
constrained problem.

Going from constraint to penalty, take any budget $r \gt  0$. The origin
$\mathbf{w} = \mathbf{0}$ is strictly feasible, so Slater's condition holds. If
the constrained minimum is attained at $\mathbf{w}^\star$, KKT necessity yields
a multiplier $\lambda^\star(r) \ge 0$, and $\mathbf{w}^\star$ minimizes the
convex penalized objective $\ell(\mathbf{w}) + \tfrac{\lambda^\star}{2}\\|\mathbf{w}\\|^2$.
Whenever $\lambda^\star \gt  0$, the quadratic term makes this objective strictly
convex, so $\mathbf{w}^\star$ is its unique minimizer; when the budget is
slack, $\lambda^\star = 0$ and the penalized problem reduces to unregularized
minimization. By the shadow-price proposition,
$\lambda^\star(r) = -\partial p^\star / \partial(\tfrac12 r^2)$: the
weight-decay coefficient is the marginal reduction in training loss per unit of
half squared norm.

In fact, neither direction depends on the $\ell_2$ norm specifically. Replace
$\tfrac12\\|\mathbf{w}\\|^2$ by any convex penalty $\Omega(\mathbf{w})$, such as
the $\ell_1$ norm $\\|\mathbf{w}\\|_1$ used in the lasso
([Soft-Thresholding and the Proximal Operator](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-proximal-operators)). Any minimizer $\mathbf{w}_\lambda$
of $\ell + \lambda\Omega$ solves the constrained problem with budget
$\Omega(\mathbf{w}) \le \Omega(\mathbf{w}_\lambda)$, since every $\mathbf{w}$
within that budget satisfies
$\ell(\mathbf{w}) \ge \ell(\mathbf{w}_\lambda) + \lambda\\,(\Omega(\mathbf{w}_\lambda) - \Omega(\mathbf{w})) \ge \ell(\mathbf{w}_\lambda)$.
Conversely, for convex $\ell$ and any budget strictly above $\inf \Omega$,
Slater's condition holds, and the saddle-point proposition ensures that any
constrained minimizer also minimizes $\ell + \lambda^\star\Omega$.

Convexity of $\ell$, however, is essential for the full equivalence. For a
nonconvex loss, a penalized stationary point is still a KKT point of the
matching constrained problem, but the global solution sets can differ, and
certain norm budgets may be unattainable by *any* penalty weight $\lambda$
(Exercise [Penalty versus constraint without convexity](32_chapter_mdl-optimization-08-duality.md#ex_mdl-lagrangian-duality-penalty-nonconvex)).

It is worth noting a third interpretation of the same quadratic term. For a
squared loss with noise variance $\sigma^2$ and an isotropic Gaussian prior
$\mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$ on the weights, the penalty
$\tfrac\lambda2\\|\mathbf{w}\\|^2$ with $\lambda = \sigma^2/\tau^2$ is the
negative log-prior up to a constant and overall scale
([Section 36.6](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-maximum_likelihood)). Thus a single number $\lambda$ can be
read three ways: as a weight-decay coefficient, as a Lagrange multiplier for a
norm budget, and as a ratio of noise to prior variance.

Let us verify this equivalence numerically. For the convex least-squares loss
$\ell(\mathbf{w}) = \tfrac12\\|\mathbf{A}\mathbf{w} - \mathbf{b}\\|^2$ on random
data, we solve the penalized problem in closed form via
$(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$,
set $r = \\|\mathbf{w}_\lambda\\|$, and then solve the constrained problem using
projected gradient descent with step size $1/\lambda_{\max}(\mathbf{A}^\top\mathbf{A})$,
projecting onto the $r$-ball by clipping. Does the constrained solver recover
the same weights, and does the multiplier computed from stationarity—taking the
inner product of $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ with
$\mathbf{w}$ to get $\lambda = -\mathbf{w}^\top\nabla\ell(\mathbf{w}) / r^2$—match
$\lambda$?

<a id="constrained-weight-decay" name="constrained-weight-decay"></a>

```python
rng = np.random.default_rng()
A, b = rng.normal(size=(30, 5)), rng.normal(size=30)
grad = lambda w: A.T @ (A @ w - b)                    # gradient of 1/2 |Aw - b|^2
step = 1.0 / np.linalg.eigvalsh(A.T @ A).max()        # 1 / lambda_max(A^T A)
print(' lambda   r = |w_pen|   |w_con - w_pen|   recovered multiplier')
for lam in [0.1, 1.0, 10.0]:
    w_pen = np.linalg.solve(A.T @ A + lam * np.eye(5), A.T @ b)  # penalty form
    r = np.linalg.norm(w_pen)                         # its norm becomes the budget
    w = np.zeros(5)                                   # constraint form: PGD
    for _ in range(5000):
        w -= step * grad(w)
        w *= min(1.0, r / np.linalg.norm(w))          # project onto the r-ball
    lam_rec = -(w @ grad(w)) / r ** 2                 # KKT: grad l + lam w = 0
    print(f'{lam:7.2f}  {r:10.4f}  {np.linalg.norm(w - w_pen):15.2e}  {lam_rec:20.6f}')
```

In every row, the constrained solution agrees with the penalized one to machine
precision, and the multiplier recovered from stationarity matches $\lambda$ to
all six printed decimals (the exact budgets $r$ vary with the random draw).
Penalty and constraint are simply two parameterizations of the same solution
path, with the Lagrange multiplier translating between them.

### The Convex Conjugate <a id="subsec_mdl-convex-conjugate" name="subsec_mdl-convex-conjugate"></a>

Evaluating the dual function $q$ normally requires solving a fresh unconstrained
minimization for each choice of multipliers. When the constraints are linear,
however, we can factor out the shared work and perform that minimization once
and for all. For constraints $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$, the
Lagrangian is
$f(\mathbf{x}) + \boldsymbol{\lambda}^\top(\mathbf{A}\mathbf{x} - \mathbf{b})$,
so

$$
q(\boldsymbol{\lambda}) = \inf_{\mathbf{x}} \bigl[ f(\mathbf{x}) + (\mathbf{A}^\top\boldsymbol{\lambda})^\top \mathbf{x} \bigr] - \mathbf{b}^\top \boldsymbol{\lambda}.
$$

Notice that the infimum depends on $f$ and on the single vector
$\mathbf{A}^\top\boldsymbol{\lambda}$, not on $\mathbf{A}$ or $\mathbf{b}$
separately. If we compute, once for each common objective $f$, the value of
$\inf_{\mathbf{x}} [f(\mathbf{x}) - \mathbf{y}^\top\mathbf{x}]$ as a function
of $\mathbf{y}$, then the dual of *any* linearly constrained problem with
objective $f$ can be read straight off a lookup table. That lookup table is
the convex conjugate.

#### Supporting Lines <a id="supporting-lines" name="supporting-lines"></a>

Start in one dimension with $f(x) = \tfrac12 x^2$ and pick a slope $y = 2$.
Which lines $t = 2x + c$ of slope $2$ stay everywhere on or below the parabola?
We need $2x + c \le \tfrac12 x^2$ for all $x$, meaning
$c \le \min_x (\tfrac12 x^2 - 2x) = -2$, attained at $x = 2$. The highest such
line, $t = 2x - 2$, touches the parabola tangentially at $(2, 2)$, where
$f'(2) = 2$. Lowering a line of slope $2$ until it touches the graph lands its
vertical intercept at $-2$, and the number
$\max_x (2x - \tfrac12 x^2) = 2$ is minus that intercept, as shown in
[Figure: The convex conjugate as a supporting line](#fig_mdl-opt-conjugate-intercept)(a).

![The convex conjugate as a supporting line. (a) For $f(x)=\tfrac12x^2$ and slope $2$, lowering the dashed line of slope $2$ until it touches the graph lands at $x=2$ with intercept $-2$, giving $f^\ast(2)=2$. (b) For $f(x)=|x|$, a line of slope $\tfrac12$ supports the graph at the origin with intercept $0$, whereas a line of slope $2$ climbs faster than $|x|$ for every intercept, giving $f^\ast(\tfrac12)=0$ and $f^\ast(2)=+\infty$. Thus the conjugate is finite precisely for the slopes that admit a supporting line below the graph.](img/mdl-opt-conjugate-intercept.svg)

<a id="fig_mdl-opt-conjugate-intercept" name="fig_mdl-opt-conjugate-intercept"></a>

The **convex conjugate** (also known as the Fenchel--Legendre transform) of a
function $f : \mathbb{R}^n \to \mathbb{R} \cup \\{+\infty\\}$ records this
negated intercept for every slope vector $\mathbf{y}$ (we use an asterisk $\ast$
for conjugates and a star $\star$ for optima):

$$
f^\ast(\mathbf{y}) \\;=\\; \sup_{\mathbf{x}} \\;\left( \mathbf{y}^\top \mathbf{x} - f(\mathbf{x}) \right).
$$

<p align="right">(35.7.6)</p>

<a id="eq_mdl-opt-conjugate" name="eq_mdl-opt-conjugate"></a>

In geometric terms, $f^\ast(\mathbf{y})$ is minus the vertical intercept of the
highest affine function of slope $\mathbf{y}$ that lies everywhere below the
graph of $f$. Rather than describing $f$ by its point values, the conjugate
describes $f$ by its family of supporting lines. For $f(x) = \tfrac12 x^2$ and
any slope $y$, the supremum is attained at $x = y$, giving
$f^\ast(y) = \tfrac12 y^2$: the quadratic is its own conjugate.

Allowing $f$ to take the value $+\infty$ is a convenient way to encode a
restricted domain: points where $f(\mathbf{x}) = +\infty$ never contribute to
the supremum, and convexity of such an extended-valued function simply means
convexity of its epigraph.

The supremum itself can also be $+\infty$. Take $f(x) = |x|$ and slope $y = 2$.
For $x \gt  0$, $2x - |x| = x$ grows without bound: no line of slope $2$ can stay
below the V-shaped graph, no matter how low its intercept. Whenever $|y| \le 1$,
on the other hand, $yx - |x| \le 0$ with equality at $x = 0$, so the line of
slope $y$ through the origin supports the graph. Therefore $f^\ast(y) = 0$ for
$|y| \le 1$ and $f^\ast(y) = +\infty$ otherwise
([Figure: The convex conjugate as a supporting line](#fig_mdl-opt-conjugate-intercept)(b)). In other words, the conjugate
of the absolute value is the *indicator function* of the interval $[-1, 1]$—the
function equal to $0$ inside the set and $+\infty$ outside it.

Two immediate properties follow straight from [Eq. 35.7.6](#eq_mdl-opt-conjugate).
First, $f^\ast$ is *always* convex, regardless of whether $f$ is convex. For each
fixed $\mathbf{x}$, the expression $\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$
is affine in $\mathbf{y}$, and the pointwise supremum of affine functions is
convex because its epigraph is the intersection of the half-spaces above them
(the exact mirror image of the argument that made $q$ concave).

Second, because $f^\ast(\mathbf{y})$ is the supremum over all $\mathbf{x}$, we
have $f^\ast(\mathbf{y}) \ge \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ for every
$\mathbf{x}$ and $\mathbf{y}$. Rearranging gives the **Fenchel--Young
inequality**,

$$
\mathbf{y}^\top \mathbf{x} \\;\le\\; f(\mathbf{x}) + f^\ast(\mathbf{y})
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}.
$$

<p align="right">(35.7.7)</p>

<a id="eq_mdl-opt-fenchel-young" name="eq_mdl-opt-fenchel-young"></a>

Equality holds if and only if $\mathbf{x}$ attains the supremum in
[Eq. 35.7.6](#eq_mdl-opt-conjugate). When $f$ is convex and differentiable, this
happens precisely when $\mathbf{y} = \nabla f(\mathbf{x})$, since
$\mathbf{x} \mapsto \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ is then concave
and maximized where its gradient vanishes. Convexity matters here: the
nonconvex double well $\phi_0(x) = (x^2 - 1)^2$ has $\phi_0'(0) = 0$, yet
$\phi_0^\ast(0) = -\min \phi_0 = 0$ and $\phi_0(0) + \phi_0^\ast(0) = 1 \gt  0$,
because $x = 0$ is a local maximum rather than a point where a horizontal line
supports the graph from below. For the self-conjugate pair
$\tfrac12\\|\mathbf{x}\\|^2$, Fenchel--Young reduces to the familiar inequality
$\mathbf{y}^\top\mathbf{x} \le \tfrac12\\|\mathbf{x}\\|^2 + \tfrac12\\|\mathbf{y}\\|^2$.

Does passing to the conjugate lose any information? For any convex function $f$
that is *proper* (never $-\infty$ and not identically $+\infty$) and *closed*
(its epigraph is a closed set), its supporting lines determine the graph
completely, and taking the conjugate a second time recovers $f$: $f^{\ast\ast} = f$
(Rockafellar, 1970). When $f$ is nonconvex (and bounded below by at least
one affine function), $f^{\ast\ast}$ is the tightest closed convex function lying
below $f$—its convex envelope
(Exercise [Conjugate pairs](32_chapter_mdl-optimization-08-duality.md#ex_mdl-convexity-conjugate-pairs)d).

Here are the four conjugate pairs we use in this section and its exercises:

- $\tfrac12\\|\mathbf{x}\\|^2$ and $\tfrac12\\|\mathbf{y}\\|^2$, the self-conjugate
  pair;
- $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ and
  $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$ for $\mathbf{A} \succ 0$
  (attained at $\mathbf{x} = \mathbf{A}^{-1}\mathbf{y}$);
- $e^x$ and $y \log y - y$ for $y \gt  0$, taking the value $0$ at $y = 0$ and
  $+\infty$ for $y \lt  0$ (attained at $x = \log y$, so for instance
  $f^\ast(1) = -1$ and $f^\ast(e) = 0$);
- $\lambda\\|\mathbf{x}\\|_1$ and the indicator of the box
  $\\{\mathbf{y} : \\|\mathbf{y}\\|_\infty \le \lambda\\}$, the vector version of
  the absolute value above.

#### Duals of Linearly Constrained Problems <a id="duals-of-linearly-constrained-problems" name="duals-of-linearly-constrained-problems"></a>

Now return to the linearly constrained problem that motivated the conjugate:
minimize $f(\mathbf{x})$ subject to $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$.
Pulling a minus sign out of the infimum turns it directly into the supremum
defining $f^\ast$:

$$
\begin{aligned}
q(\boldsymbol{\lambda})
&= \inf_{\mathbf{x}} \left[ f(\mathbf{x}) + (\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x} \right] - \mathbf{b}^\top\boldsymbol{\lambda} \\
&= -\sup_{\mathbf{x}} \left[ (-\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x} - f(\mathbf{x}) \right] - \mathbf{b}^\top\boldsymbol{\lambda} \\
&= -f^\ast(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}.
\end{aligned}
$$

<p align="right">(35.7.8)</p>

<a id="eq_mdl-opt-dual-conjugate" name="eq_mdl-opt-dual-conjugate"></a>

For equality constraints $\mathbf{A}\mathbf{x} = \mathbf{b}$, the exact same
three lines yield
$q(\boldsymbol{\nu}) = -f^\ast(-\mathbf{A}^\top\boldsymbol{\nu}) - \mathbf{b}^\top\boldsymbol{\nu}$,
with $\boldsymbol{\nu}$ unconstrained in sign. Notice that this gives a second
explanation for why $q$ is concave: $f^\ast$ is convex, its argument is linear in
$\boldsymbol{\lambda}$, and the minus sign flips convexity to concavity.

Let us try [Eq. 35.7.8](#eq_mdl-opt-dual-conjugate) on the smallest possible example:
finding the point closest to the origin in a half-plane,
$\min_{\mathbf{x}} \tfrac12\\|\mathbf{x}\\|^2$ subject to
$\mathbf{a}^\top\mathbf{x} \le b$, with $\mathbf{a} = (1, 2)$ and $b = -1$.
Since the origin violates the constraint ($\mathbf{a}^\top\mathbf{0} = 0 \gt  -1$),
the constraint must bind at the optimum. Plugging
$f^\ast(\mathbf{y}) = \tfrac12\\|\mathbf{y}\\|^2$ and $\\|\mathbf{a}\\|^2 = 5$ into
[Eq. 35.7.8](#eq_mdl-opt-dual-conjugate) gives the dual function in one step:

$$
q(\lambda) = -\tfrac12 \lambda^2 \\|\mathbf{a}\\|^2 - b\lambda = \lambda - \tfrac52 \lambda^2 .
$$

Setting $q'(\lambda) = 1 - 5\lambda = 0$ yields $\lambda^\star = \tfrac15$ and
$d^\star = \tfrac15 - \tfrac1{10} = \tfrac1{10}$. The minimizer of the
Lagrangian at $\lambda^\star$ is the point attaining the conjugate supremum,
$\mathbf{x} = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$. Checking directly,
$\mathbf{a}^\top\mathbf{x} = -1 = b$ and
$f(\mathbf{x}) = \tfrac12(0.04 + 0.16) = \tfrac1{10} = d^\star$, so weak
duality certifies that $\mathbf{x}$ is optimal. This matches the projection
formula $(b / \\|\mathbf{a}\\|^2)\\,\mathbf{a}$ from
[The Closest Point on a Hyperplane](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-closest-point), obtained here for a different hyperplane—and
where the primal had two variables, the dual had one and fell in a single line.

#### Log-Sum-Exp and Entropy <a id="log-sum-exp-and-entropy" name="log-sum-exp-and-entropy"></a>

Throughout deep learning, softmax converts raw scores into probabilities by
exponentiating and normalizing. Why exponentials, rather than some other
positive function? The conjugate of the log-sum-exp function,
$\mathrm{lse}(\mathbf{x}) = \log \sum_i e^{x_i}$, gives a clean answer. Let
$\Delta = \\{\mathbf{p} : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\\}$
denote the probability simplex and $H(\mathbf{p}) = -\sum_i p_i \log p_i$ the
Shannon entropy.

To compute
$\mathrm{lse}^\ast(\mathbf{p}) = \sup_{\mathbf{x}} \bigl(\mathbf{p}^\top\mathbf{x} - \mathrm{lse}(\mathbf{x})\bigr)$,
first check when the supremum can be finite. If any coordinate $p_i$ is
negative, sending $x_i \to -\infty$ drives $\mathbf{p}^\top\mathbf{x}$ to
$+\infty$ while $\mathrm{lse}(\mathbf{x})$ stays bounded, so the supremum is
$+\infty$. If $\mathbf{1}^\top\mathbf{p} \neq 1$, shifting all coordinates by a
constant $\mathbf{x} = c\mathbf{1}$ gives
$c(\mathbf{1}^\top\mathbf{p} - 1) - \log n$ (since
$\mathrm{lse}(c\mathbf{1}) = c + \log n$), which again blows up as
$c \to \pm\infty$. Hence $\mathrm{lse}^\ast(\mathbf{p})$ is finite only on the
probability simplex $\Delta$.

For $\mathbf{p}$ in the interior of $\Delta$ (all $p_i \gt  0$), setting the
gradient with respect to $\mathbf{x}$ to zero gives
$\mathrm{softmax}(\mathbf{x}) = \mathbf{p}$, which is solved by
$\mathbf{x} = \log\mathbf{p}$ (up to an additive constant), yielding the value
$\sum_i p_i \log p_i$. If $\mathbf{p}$ lies on the boundary of $\Delta$ with
some $p_i = 0$, no finite maximizer exists because softmax outputs are always
strictly positive; nevertheless, sending those coordinates $x_i \to -\infty$
approaches the same value, so the formula extends continuously to all of
$\Delta$ under the standard convention $0 \log 0 = 0$. Because $\mathrm{lse}$
is convex and finite everywhere, $\mathrm{lse}^{\ast\ast} = \mathrm{lse}$, giving the
conjugate pair

$$
\begin{aligned}
\mathrm{lse}^\ast(\mathbf{p}) &=
\begin{cases}
\sum_i p_i \log p_i = -H(\mathbf{p}), & \mathbf{p} \in \Delta, \\
+\infty, & \textrm{otherwise,}
\end{cases} \\
\mathrm{lse}(\mathbf{x}) &= \max_{\mathbf{p} \in \Delta} \left( \mathbf{p}^\top \mathbf{x} + H(\mathbf{p}) \right) \quad \textrm{(dually)}.
\end{aligned}
$$

<p align="right">(35.7.9)</p>

<a id="eq_mdl-opt-lse-entropy" name="eq_mdl-opt-lse-entropy"></a>

Read the second line of [Eq. 35.7.9](#eq_mdl-opt-lse-entropy) in words: log-sum-exp
is the maximum of an expected score $\mathbf{p}^\top\mathbf{x}$ plus an entropy
bonus $H(\mathbf{p})$ over all distributions on $n$ outcomes. Which
distribution achieves this maximum? By the equality condition of Fenchel--Young,
it is $\mathbf{p} = \nabla\mathrm{lse}(\mathbf{x})$, whose $i$-th entry is
$\partial\\,\mathrm{lse}/\partial x_i = e^{x_i} / \sum_j e^{x_j}$—precisely the
softmax (whose Hessian we computed in [Section 35.3](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-convexity)). Put another
way, among all distributions achieving the same expected score
$\mathbf{p}^\top\mathbf{x}$, softmax is the one with the largest entropy,
matching the maximum-entropy derivation in
[Maximum Entropy](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#subsec_mdl-max-entropy-derivation) (and
Exercise [Maximum entropy and temperature](32_chapter_mdl-optimization-08-duality.md#ex_mdl-lagrangian-duality-max-entropy) derives softmax from
that constraint side). Without the entropy term, maximizing
$\mathbf{p}^\top\mathbf{x}$ over $\Delta$ puts all mass on $\arg\max_i x_i$;
adding entropy softens that hard selection into a smooth probability
distribution. The very same conjugacy construction, applied to the convex
generator of an $f$-divergence, produces the variational bounds used to train
$f$-GANs ([The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual)).

