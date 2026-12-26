# Optimization — Part 6 of 9

Part 6 of 9 of [Optimization](32_chapter_mdl-optimization.md).

## Constrained Optimization <a id="sec_mdl-constrained-optimization-duality" name="sec_mdl-constrained-optimization-duality"></a>

Up to this point, every parameter we optimized was free to take any real value,
so finding a minimum meant hunting for a point where the gradient vanishes.
Many quantities in deep learning do not have that freedom. Attention weights
must be nonnegative and sum to one, gradient clipping caps the norm of an
update at a threshold, a norm budget restricts the size of a weight vector, and
a support vector machine requires every training margin to be at least one.
When the variables must stay inside a feasible set, the gradient rarely
vanishes at the optimum, and the zero-gradient test of the earlier sections
breaks down. How do we recognize an optimal point under constraints, and how do
we compute it?

Gradient clipping offers the simplest concrete example. Suppose we want to clip
the vector $\mathbf{y} = (3, 4)$ so that its norm is at most $1$. Rescaling it
to unit length returns $(0.6, 0.8)$, which is the point of the unit disk
closest to $\mathbf{y}$. In other words, $(0.6, 0.8)$ minimizes the squared
distance $f(\mathbf{x}) = \tfrac12\\|\mathbf{x} - \mathbf{y}\\|^2$ over the disk
$\\|\mathbf{x}\\| \le 1$, reaching the optimal value $f = 8$. Yet the gradient
there is $(-2.4, -3.2)$, nowhere near zero. What makes $(0.6, 0.8)$ optimal is
that no *allowed* direction lowers $f$: every move that keeps
$\\|\mathbf{x}\\| \le 1$ either increases $f$ or leaves it unchanged to first
order. To handle problems like this, we need both a replacement for the
zero-gradient condition and a replacement for plain gradient descent, which on
its own would step right out of the feasible set.

The replacement for "the gradient is zero" introduces one scalar per
constraint, called its *multiplier*, which measures how hard the optimum
presses against that constraint. At $(0.6, 0.8)$ the boundary pushes back with
strength $4$ along the outward normal, so that
$(-2.4, -3.2) + 4\\,(0.6, 0.8) = \mathbf{0}$. Multipliers give us the
first-order optimality conditions: Lagrange's condition for equality
constraints, and the Karush--Kuhn--Tucker (KKT) conditions for inequalities.
Meanwhile, the projection that mapped $(3, 4)$ to $(0.6, 0.8)$ suggests a
direct algorithm: take an ordinary gradient step, then project back to the
nearest feasible point. And when a hard boundary is replaced by a kinked
penalty, such as the absolute-value penalty that the lasso places on each
weight, the projection generalizes to a *proximal step*, which drives small
weights to exact zeros. Throughout the section, convexity
([Section 35.3](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-convexity)) is what turns these conditions into guarantees of
global optimality and ensures that our algorithms converge.

Three ideas carry the section: the KKT conditions and their sufficiency for
convex problems, the obtuse-angle inequality that characterizes a projection,
and soft-thresholding.

<a id="constrained-imports" name="constrained-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Equality Constraints and Lagrange Multipliers <a id="subsec_mdl-lagrange-multipliers" name="subsec_mdl-lagrange-multipliers"></a>

#### Tangency and the Lagrange Condition <a id="tangency-and-the-lagrange-condition" name="tangency-and-the-lagrange-condition"></a>

Equality constraints are simpler than inequalities, so let us start by
replacing the solid disk of the clipping example with its boundary: minimize
$f(\mathbf{x}) = \tfrac12\\|\mathbf{x} - \mathbf{y}\\|^2$ with
$\mathbf{y} = (3, 4)$ over the unit circle, written as
$h(\mathbf{x}) = \tfrac12(\\|\mathbf{x}\\|^2 - 1) = 0$. More generally, we want
to minimize a differentiable objective $f : \mathbb{R}^n \to \mathbb{R}$
subject to a single equality constraint,

$$
\min\_{\mathbf{x}}\\; f(\mathbf{x}) \quad \textrm{subject to} \quad h(\mathbf{x}) = 0.
$$

Because the feasible set is a surface (a curve in two dimensions) rather than a
full-dimensional region, every feasible move must stay on that surface.

Figure: Minimizing $f=\tfrac12\\|\mathbf{x}-\mathbf{y}\\|^2$ with… illustrates the geometric signature of
an optimum. Suppose we stand at a feasible point where a level set of $f$
*crosses* the circle. Then $\nabla f$ has a nonzero component along the circle,
so sliding along the circle opposite that component reduces $f$ without leaving
the feasible set. Such a point cannot be optimal. An optimum can occur only
where the level set is *tangent* to the circle, so that every move along the
circle leaves $f$ unchanged to first order. Since tangent curves share parallel
normal vectors, $\nabla f$ must be a scalar multiple of $\nabla h$ at the
optimum.

![Minimizing $f=\tfrac12\\|\mathbf{x}-\mathbf{y}\\|^2$ with $\mathbf{y}=(3,4)$ on the unit circle $h(\mathbf{x})=0$. Where a level set crosses the circle, $\nabla f$ has a component along the constraint, giving a feasible descent direction. At $\mathbf{x}^\star=(0.6,0.8)$ the level set is tangent to the circle and $\nabla f=-4\\,\nabla h$. The antipode $(-0.6,-0.8)$ also satisfies the tangency condition, with $\nu=-6$, and is the maximum.](img/mdl-opt-lagrange-tangency.svg)

<a id="fig_mdl-opt-lagrange-tangency" name="fig_mdl-opt-lagrange-tangency"></a>

**Proposition (Lagrange condition).** *Let $\mathbf{x}^\star$ be a local
minimum of $f$ on $\\{\mathbf{x} : h(\mathbf{x}) = 0\\}$. Assume that $f$ is
differentiable at $\mathbf{x}^\star$, that $h$ is continuously differentiable
near $\mathbf{x}^\star$, and that $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$.
Then there exists a unique scalar $\nu^\star$, the **Lagrange multiplier**,
such that*

$$
\nabla f(\mathbf{x}^\star) + \nu^\star\\,\nabla h(\mathbf{x}^\star) = \mathbf{0}.
$$

<p align="right">(35.6.1)</p>

<a id="eq_mdl-opt-lagrange-condition" name="eq_mdl-opt-lagrange-condition"></a>

In words, the gradient of the objective is balanced by a multiple of the
constraint's normal vector. This is the same Lagrange condition proved in
[Constrained Optimization and Lagrange Multipliers](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-lagrange), where the constraint is written as
$g(\mathbf{x}) = c$ and the condition as $\nabla f = \mu\\,\nabla g$. Setting
$h = g - c$ and $\nu = -\mu$ reconciles the two forms; we use the plus sign
here because it matches the sign of the Lagrangian introduced next.

Checking the tangent point $(0.6, 0.8)$ in Figure: Minimizing $f=\tfrac12\\|\mathbf{x}-\mathbf{y}\\|^2$ with…,
we have $\nabla f = \mathbf{x} - \mathbf{y} = (-2.4, -3.2)$ and
$\nabla h = \mathbf{x} = (0.6, 0.8)$. The two vectors are indeed parallel, with
$\nabla f = -4\\,\nabla h$, which gives $\nu^\star = 4$.

The assumption $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ is our first
example of a **constraint qualification**, and it is essential rather than a
technicality. Consider minimizing $f(\mathbf{x}) = x\_1$ subject to
$h(\mathbf{x}) = x\_1^2 + x\_2^2 = 0$. The feasible set consists of the single
point $\mathbf{0}$, which is automatically the minimum. Yet
$\nabla f(\mathbf{0}) = (1, 0)$ while $\nabla h(\mathbf{0}) = \mathbf{0}$, so
no multiplier $\nu^\star$ can satisfy [Eq. 35.6.1](#eq_mdl-opt-lagrange-condition).
Because the feasible set has collapsed to a single point with no tangent
directions, the tangency argument has nothing to grab onto.

#### The Lagrangian <a id="the-lagrangian" name="the-lagrangian"></a>

Notice that we have two unknowns, $\mathbf{x}$ and $\nu$, and two requirements:
parallel gradients and feasibility. Both requirements can be packaged into the
stationarity of a single function of $(\mathbf{x}, \nu)$, called the
**Lagrangian**, which adds the constraint weighted by its multiplier to the
objective:

$$
\mathcal{L}(\mathbf{x}, \nu) = f(\mathbf{x}) + \nu\\, h(\mathbf{x}).
$$

<p align="right">(35.6.2)</p>

<a id="eq_mdl-opt-lagrangian-eq" name="eq_mdl-opt-lagrangian-eq"></a>

Setting all partial derivatives of $\mathcal{L}$ to zero yields

$$
\nabla\_{\mathbf{x}} \mathcal{L} = \nabla f + \nu\\, \nabla h = \mathbf{0}
\qquad\textrm{and}\qquad
\frac{\partial \mathcal{L}}{\partial \nu} = h(\mathbf{x}) = 0,
$$

recovering [Eq. 35.6.1](#eq_mdl-opt-lagrange-condition) and the equality constraint
together. In this way, a constrained optimization problem in $\mathbf{x}$
becomes an unconstrained stationarity problem in $(\mathbf{x}, \nu)$.

Let us solve the unit-circle problem using the Lagrangian. Stationarity with
respect to $\mathbf{x}$ gives
$\nabla\_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$,
so $\mathbf{x} = \mathbf{y}/(1 + \nu)$ must lie on the line through the origin
and $\mathbf{y}$. Enforcing feasibility, $\\|\mathbf{x}\\| = 1$, then requires
$|1 + \nu| = \\|\mathbf{y}\\| = 5$, which produces two solutions:

* $\nu = 4$: $\mathbf{x} = (0.6, 0.8)$, at distance $4$ from $\mathbf{y}$, with $f = 8$;
* $\nu = -6$: $\mathbf{x} = (-0.6, -0.8)$, at distance $6$ from $\mathbf{y}$, with $f = 18$.

The second solution is the point on the circle *farthest* from $\mathbf{y}$.
This highlights an important caveat: the Lagrange condition is necessary, not
sufficient, because it holds at every stationary point of $f$ along the
surface, including maxima and saddles. Here the sign of the multiplier
distinguishes the minimum from the maximum. When we move to inequality
constraints in the next section, the KKT conditions will turn that sign into a
general rule.

When there are multiple equality constraints $h\_j(\mathbf{x}) = 0$ for
$j = 1, \ldots, p$, each constraint receives its own multiplier and the
Lagrangian becomes $\mathcal{L} = f + \sum\_j \nu\_j h\_j$. Provided that the
constraint gradients $\nabla h\_j(\mathbf{x}^\star)$ are linearly independent,
the same reasoning shows that $\nabla f(\mathbf{x}^\star)$ lies in the *span*
of the constraint normals—that is, the objective gradient is balanced by a
linear combination of the constraint gradients.

#### The Closest Point on a Hyperplane <a id="subsec_mdl-closest-point" name="subsec_mdl-closest-point"></a>

The simplest constrained problem with a linear constraint asks for the point on
a hyperplane closest to the origin: minimize
$f(\mathbf{x}) = \tfrac12\\|\mathbf{x}\\|^2$ subject to
$h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$. Setting the gradient of
$\mathcal{L} = \tfrac12\\|\mathbf{x}\\|^2 + \nu(\mathbf{a}^\top\mathbf{x} - b)$
to zero gives $\mathbf{x} + \nu\mathbf{a} = \mathbf{0}$, so the closest point
must lie along the normal vector $\mathbf{a}$. Substituting
$\mathbf{x} = -\nu\mathbf{a}$ into the constraint yields
$-\nu\\|\mathbf{a}\\|^2 = b$, which fixes $\nu^\star = -b/\\|\mathbf{a}\\|^2$. The
solution and optimal value are therefore

$$
\mathbf{x}^\star = \frac{b}{\\|\mathbf{a}\\|^2}\\,\mathbf{a},
\qquad
p^\star = \frac{b^2}{2\\,\\|\mathbf{a}\\|^2}.
$$

Geometrically, the nearest point sits at distance $b/\\|\mathbf{a}\\|$ along the
unit normal $\mathbf{a}/\\|\mathbf{a}\\|$, matching the projection formula of
[Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops).

For $\mathbf{a} = (3, 4)$ and $b = 5$, we land on $(0.6, 0.8)$ once again, this
time with $\nu^\star = -0.2$ and $p^\star = \tfrac12$: the line
$3x\_1 + 4x\_2 = 5$ is tangent to the unit circle at $(0.6, 0.8)$. Notice that
the multiplier is more than an algebraic helper. If we nudge $b$ from $5$ to
$5.1$, pushing the line slightly farther from the origin, the optimal value
rises by about $0.02 = -\nu^\star \cdot 0.1$. As
[Multipliers as Prices](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-shadow-prices) will show in full generality, this is what a
multiplier always measures: the sensitivity of the optimal value to shifting
its constraint.

### Inequality Constraints and the KKT Conditions <a id="subsec_mdl-kkt-conditions" name="subsec_mdl-kkt-conditions"></a>

#### Active and Inactive Constraints <a id="active-and-inactive-constraints" name="active-and-inactive-constraints"></a>

Most constraints in machine learning are one-sided: a norm must be at most $r$,
a probability at least $0$, or a resource budget not exceeded. We write
inequality constraints in the standard form

$$
\min\_{\mathbf{x}}\\; f(\mathbf{x}) \quad \textrm{subject to} \quad g\_i(\mathbf{x}) \le 0,\\; i = 1, \ldots, m,
$$

so that each $g\_i$ is negative strictly inside its region and zero along its
boundary. At a solution $\mathbf{x}^\star$, every inequality falls into one
of two regimes. If $g\_i(\mathbf{x}^\star) \lt  0$, the constraint is
**inactive**: the solution lies strictly inside the region, so locally the
constraint has no effect. If $g\_i(\mathbf{x}^\star) = 0$, the constraint is
**active**: the solution sits right on the boundary, where the inequality acts
like an equality.

Gradient clipping illustrates both regimes cleanly. Suppose we project a vector
$\mathbf{y}$ onto the Euclidean ball of radius $r$ by minimizing
$f(\mathbf{x}) = \tfrac12\\|\mathbf{x} - \mathbf{y}\\|^2$ subject to
$g(\mathbf{x}) = \tfrac12(\\|\mathbf{x}\\|^2 - r^2) \le 0$. Introducing a
multiplier $\lambda$, stationarity of $f + \lambda g$ yields
$(\mathbf{x} - \mathbf{y}) + \lambda\mathbf{x} = \mathbf{0}$, so
$\mathbf{x} = \mathbf{y}/(1 + \lambda)$ is always a radial rescaling of
$\mathbf{y}$. Which regime applies depends on $\\|\mathbf{y}\\|$:

* If $\\|\mathbf{y}\\| \le r$, then $\mathbf{y}$ is already feasible and
  minimizes $f$ outright. The constraint is inactive, $\lambda^\star = 0$, and
  $\mathbf{x}^\star = \mathbf{y}$; for example, $\mathbf{y} = (0.3, 0.4)$ with
  $r = 1$ stays untouched.
* If $\\|\mathbf{y}\\| \gt  r$, no interior point can be optimal, because any
  interior minimum would have to be an unconstrained minimum of $f$, and the
  only unconstrained minimum is the infeasible point $\mathbf{y}$. The
  constraint must therefore be active, and $\\|\mathbf{x}^\star\\| = r$ forces
  $\lambda^\star = \\|\mathbf{y}\\|/r - 1 \gt  0$. For $\mathbf{y} = (3, 4)$ and
  $r = 1$, we get $\lambda^\star = 4$, $\mathbf{x}^\star = (0.6, 0.8)$, and
  $p^\star = \tfrac12 \cdot 4^2 = 8$.

Both cases collapse into a single formula,

$$
\mathbf{x}^\star = \frac{\mathbf{y}}{\max\left(1,\\; \\|\mathbf{y}\\|/r\right)},
$$

which leaves short vectors alone and rescales long ones to norm $r$. Applied to
a gradient vector, this is *gradient clipping*
(Pascanu et al., 2013). In code, the case split becomes a single
`max`, and we can check directly that at the clipped point the gradient of $f$
is cancelled by $\lambda^\star$ times the constraint gradient
$\nabla g(\mathbf{x}) = \mathbf{x}$.

<a id="mdl-constrained-optimization-duality-active-and-inactive-constraints" name="mdl-constrained-optimization-duality-active-and-inactive-constraints"></a>

```python
y, r = np.array([3.0, 4.0]), 1.0
lam = max(np.linalg.norm(y) / r - 1, 0.0)    # multiplier: 0 if y is inside the ball
x = y / (1 + lam)                            # x* = y / max(1, |y|/r)
print('x* =', x, ' lambda* =', lam, ' f(x*) =', 0.5 * ((x - y)**2).sum())
print('grad f(x*) =', x - y, ' lambda* grad g(x*) =', lam * x,
      ' sum =', (x - y) + lam * x)
```

Stationarity holds even though $\nabla f$ is far from zero: the objective
gradient $(-2.4, -3.2)$ and the boundary's push $(2.4, 3.2)$ sum to zero, with
the multiplier $\lambda^\star = 4$ giving the ratio of their lengths.

Notice the geometric meaning of the multiplier's sign. Because $g(\mathbf{x})$
increases as we leave the ball, its gradient $\nabla g = \mathbf{x}$ points
outward. Stationarity written as $-\nabla f = \lambda\nabla g$ with
$\lambda \gt  0$ says that the downhill direction $-\nabla f$ pulls outward,
while the boundary wall pushes back. If $-\nabla f$ pointed inward instead, we
could step into the interior of the ball to lower $f$, so the point could not
be optimal. A negative multiplier is therefore ruled out: $\lambda = -6$ would
select the far point $(-0.6, -0.8)$ on the circle, which is a maximum rather
than a minimum over the disk. Unlike an equality constraint, an inequality wall
pushes in only one direction.

#### The Karush--Kuhn--Tucker Conditions <a id="the-karush-kuhn-tucker-conditions" name="the-karush-kuhn-tucker-conditions"></a>

Combining inequality and equality constraints gives the general optimization
problem

$$
\min\_{\mathbf{x}}\\; f(\mathbf{x}) \quad \textrm{subject to} \quad
g\_i(\mathbf{x}) \le 0,\\; i = 1, \ldots, m, \qquad h\_j(\mathbf{x}) = 0,\\; j = 1, \ldots, p.
$$

<p align="right">(35.6.3)</p>

<a id="eq_mdl-opt-standard-problem" name="eq_mdl-opt-standard-problem"></a>

Its **Lagrangian** assigns one multiplier to each constraint, with the
inequality multipliers required to be nonnegative:

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}) + \sum\_{i=1}^m \lambda\_i\\, g\_i(\mathbf{x}) + \sum\_{j=1}^p \nu\_j\\, h\_j(\mathbf{x}),
\qquad \lambda\_i \ge 0.
$$

<p align="right">(35.6.4)</p>

<a id="eq_mdl-opt-lagrangian" name="eq_mdl-opt-lagrangian"></a>

At any local minimum $\mathbf{x}^\star$ where a constraint qualification holds
(we specify which ones in the next subsection), there exist multipliers
satisfying the four **Karush--Kuhn--Tucker (KKT) conditions**
(Karush, 1939; Kuhn & Tucker, 1951):

$$
\begin{aligned}
&\textrm{stationarity:}
&& \nabla f(\mathbf{x}^\star) + \textstyle\sum\_i \lambda\_i^\star \nabla g\_i(\mathbf{x}^\star) + \sum\_j \nu\_j^\star \nabla h\_j(\mathbf{x}^\star) = \mathbf{0}, \\
&\textrm{primal feasibility:}
&& g\_i(\mathbf{x}^\star) \le 0, \qquad h\_j(\mathbf{x}^\star) = 0, \\
&\textrm{dual feasibility:}
&& \lambda\_i^\star \ge 0, \\
&\textrm{complementary slackness:}
&& \lambda\_i^\star\\, g\_i(\mathbf{x}^\star) = 0 \quad \textrm{for every } i.
\end{aligned}
$$

<p align="right">(35.6.5)</p>

<a id="eq_mdl-opt-kkt" name="eq_mdl-opt-kkt"></a>

We have already seen the first three conditions in our examples: a balance of
gradients, satisfaction of the constraints themselves, and the one-way sign
restriction on inequality multipliers. The fourth, **complementary slackness**,
states that for each $i$ at least one of $\lambda\_i^\star$ and
$g\_i(\mathbf{x}^\star)$ must vanish. Consequently, every inactive constraint
($g\_i(\mathbf{x}^\star) \lt  0$) automatically gets $\lambda\_i^\star = 0$ and
drops out of the stationarity equation. Keep in mind a subtle asymmetry: a
positive multiplier guarantees that a constraint is active, but an active
constraint can still have $\lambda\_i^\star = 0$ if it happens to touch
$\mathbf{x}^\star$ without exerting any force. In the ball-projection example,
complementary slackness encodes the exact case split we carried out by hand,
and at $(0.6, 0.8)$ we have $\lambda^\star g(\mathbf{x}^\star) = 4 \cdot 0 = 0$.

Figure: Geometry of the KKT conditions on a feasible region defined by two… shows the geometry of stationarity and
dual feasibility together. At the optimum, the descent direction $-\nabla f$
must be a nonnegative linear combination of the outward normals of the active
constraints. Equivalently, $-\nabla f$ lies inside the cone spanned by those
outward normals (the *normal cone*), while inactive constraints contribute nothing.

![Geometry of the KKT conditions on a feasible region defined by two inequality constraints. In (a), one constraint is active at $\mathbf{x}^\star$ and the other is inactive: $-\nabla f$ aligns with the active outward normal with $\lambda\_1 \gt  0$, while $\lambda\_2 = 0$. In (b), both constraints are active at a corner, so $-\nabla f$ must lie in the shaded normal cone spanned by both outward normals. Orange arcs show level sets of $f$ around its unconstrained minimizer (+).](img/mdl-opt-kkt-active-set.svg)

<a id="fig_mdl-opt-kkt-active-set" name="fig_mdl-opt-kkt-active-set"></a>

Like the Lagrange condition, the KKT conditions are first-order conditions and
are not sufficient on their own. Consider minimizing $f(x) = -x^2$ on
$[-1, 1]$, written as $x - 1 \le 0$ and $-1 - x \le 0$. At $x = 0$, the
gradient vanishes, both constraints are inactive, and setting both multipliers
to zero satisfies all four KKT conditions—yet $x = 0$ is the *maximum*. The
true minima $x = \pm 1$ are KKT points too, each with multiplier $2$ on its
active boundary constraint.

#### Constraint Qualifications and Sufficiency <a id="subsec_mdl-constraint-qualifications" name="subsec_mdl-constraint-qualifications"></a>

This leaves two complementary questions. First, when is a local minimum
*guaranteed* to satisfy the KKT conditions? Second, when is a KKT point
*guaranteed* to be a minimum?

For the first question, the answer parallels the equality case: a minimum must
satisfy the KKT conditions whenever a constraint qualification holds. The most
common general condition is the *linear independence constraint qualification*
(LICQ). Suppose $\mathbf{x}^\star$ is a local minimum of
[Eq. 35.6.3](#eq_mdl-opt-standard-problem) with $f$, $g\_i$, and $h\_j$ continuously
differentiable. If the gradients of all active inequality constraints together
with the gradients of all equality constraints,
$\\{\nabla g\_i(\mathbf{x}^\star) : g\_i(\mathbf{x}^\star) = 0\\} \cup \\{\nabla h\_j(\mathbf{x}^\star) : j = 1, \ldots, p\\}$,
are linearly independent, then multipliers satisfying [Eq. 35.6.5](#eq_mdl-opt-kkt)
are guaranteed to exist (Nocedal & Wright (2006), chapter 12). LICQ
directly generalizes $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, and
Exercise [Degenerate constraints](#ex_mdl-constrained-degenerate-constraints) illustrates what
can go wrong when it fails.

For convex problems, there is a much simpler check that requires finding only
a single feasible point rather than inspecting gradients at the unknown
solution. Call problem [Eq. 35.6.3](#eq_mdl-opt-standard-problem) *convex* when $f$
and every $g\_i$ are convex and every $h\_j$ is affine. A convex problem
satisfies **Slater's condition** (Slater, 1950) if there exists a point
$\bar{\mathbf{x}}$ such that

$$
\begin{aligned}
g\_i(\bar{\mathbf{x}}) &\lt  0 \quad\textrm{for every } g\_i \textrm{ that is not affine}, \\
g\_i(\bar{\mathbf{x}}) &\le 0 \quad\textrm{for every affine } g\_i, \\
h\_j(\bar{\mathbf{x}}) &= 0 \quad\textrm{for every } j.
\end{aligned}
$$

<p align="right">(35.6.6)</p>

<a id="eq_mdl-opt-slater" name="eq_mdl-opt-slater"></a>

In plain terms, $\bar{\mathbf{x}}$ must be feasible and lie strictly inside
every curved inequality constraint; if all constraints are affine, then mere
feasibility already satisfies Slater's condition. (When $f$ or some $g\_i$ is
defined only on a subset of $\mathbb{R}^n$, which will not occur here,
$\bar{\mathbf{x}}$ must also lie in the relative interior of that domain.) For
the Euclidean ball, $\bar{\mathbf{x}} = \mathbf{0}$ immediately works because
$g(\mathbf{0}) = -r^2/2 \lt  0$. Whenever Slater's condition holds for a convex
problem with differentiable $f$ and $g\_i$, every minimum is a KKT point
(Boyd & Vandenberghe, 2004). The deeper reason is strong duality, which
[Strong Duality](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-strong-duality) derives from the very same condition.

Convexity also settles the second question, giving the single most useful
result of this section.

**Proposition (KKT sufficiency under convexity).** *In problem
[Eq. 35.6.3](#eq_mdl-opt-standard-problem), let $f$ and every $g\_i$ be convex and
differentiable and every $h\_j$ affine. If
$(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$
satisfies the KKT conditions [Eq. 35.6.5](#eq_mdl-opt-kkt), then $\mathbf{x}^\star$ is
a global minimum.*

**Proof.** Define
$\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$.
Because $\lambda\_i^\star \ge 0$, $\varphi$ is a nonnegative combination of
convex functions plus affine terms, so $\varphi$ is convex. Stationarity says
$\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$, which means $\mathbf{x}^\star$
is a *global* minimizer of $\varphi$ over all of $\mathbb{R}^n$. Now pick any
feasible $\mathbf{x}$. Since $\lambda\_i^\star \ge 0$, $g\_i(\mathbf{x}) \le 0$,
and $h\_j(\mathbf{x}) = 0$, we have

$$
f(\mathbf{x}) \\;\ge\\; f(\mathbf{x}) + \sum\_i \lambda\_i^\star g\_i(\mathbf{x}) + \sum\_j \nu\_j^\star h\_j(\mathbf{x})
= \varphi(\mathbf{x}) \\;\ge\\; \varphi(\mathbf{x}^\star)
= f(\mathbf{x}^\star),
$$

where the final equality follows from complementary slackness
($\sum\_i \lambda\_i^\star g\_i(\mathbf{x}^\star) = 0$) and primal feasibility
($h\_j(\mathbf{x}^\star) = 0$). $\blacksquare$

Notice a broader principle tucked inside this short proof. For *any* fixed
multipliers with $\boldsymbol{\lambda} \ge 0$, the first inequality holds for
every feasible $\mathbf{x}$, so minimizing the Lagrangian over $\mathbf{x}$
always yields a lower bound on the constrained optimum; at the KKT
multipliers, that lower bound is exact. [Section 35.7](32_chapter_mdl-optimization-07-duality.md#sec_mdl-lagrangian-duality)
builds the entire theory of duality from this observation. For convex
problems, then, the KKT conditions are always sufficient—and under Slater's
condition they are necessary as well, characterizing the global minima
completely.

### Projections and Projected Gradient Descent <a id="subsec_mdl-projected-gd" name="subsec_mdl-projected-gd"></a>

The KKT conditions tell us how to *recognize* an optimum, and for simple
constraints they let us solve for one by hand. To *compute* solutions more
generally, we pair gradient descent with the nearest-feasible-point operation:
take a standard gradient step, and whenever it leaves the feasible set, project
it right back in.

#### Projection onto a Convex Set <a id="projection-onto-a-convex-set" name="projection-onto-a-convex-set"></a>

For a nonempty closed convex set $C \subseteq \mathbb{R}^n$, the
**projection** of a point $\mathbf{y}$ onto $C$ is the unique point of $C$
closest to $\mathbf{y}$,

$$
\Pi\_C(\mathbf{y}) = \mathop{\mathrm{argmin}}\_{\mathbf{x} \in C}\\; \tfrac12 \\|\mathbf{x} - \mathbf{y}\\|^2.
$$

Why does a unique minimizer always exist? Because we can intersect $C$ with a
large closed ball centered at $\mathbf{y}$ without excluding the optimum; that
intersection is closed and bounded (hence compact), so the continuous objective
attains its minimum there. Strict convexity of the squared distance then rules
out ties, making $\Pi\_C$ a well-defined map.

We have already computed two projections in closed form: onto a hyperplane (the
closest-point problem) and onto a ball (the clipping formula). Projection onto
a half-space $\\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \ge b\\}$ follows
immediately from the hyperplane formula. If $\mathbf{y}$ already satisfies the
inequality, we leave it alone; if it violates it, we move straight along
$\mathbf{a}$ onto the boundary hyperplane:

$$
\Pi(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\\; b - \mathbf{a}^\top\mathbf{y})}{\\|\mathbf{a}\\|^2}\\,\mathbf{a}.
$$

Projections onto closed convex sets obey a remarkably clean geometric
characterization. Let $\hat{\mathbf{x}} = \Pi\_C(\mathbf{y})$ be the minimizer
of $\tfrac12\\|\mathbf{x} - \mathbf{y}\\|^2$ over $C$. For any other point
$\mathbf{x} \in C$, convexity guarantees that the entire line segment from
$\hat{\mathbf{x}}$ to $\mathbf{x}$ stays inside $C$. Moving from
$\hat{\mathbf{x}}$ toward $\mathbf{x}$ therefore cannot decrease the objective
to first order, so its directional derivative is nonnegative:
$(\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$.
Flipping the sign gives the **obtuse-angle inequality** (or variational
inequality):

$$
\left(\mathbf{y} - \Pi\_C(\mathbf{y})\right)^\top \left(\mathbf{x} - \Pi\_C(\mathbf{y})\right) \\;\le\\; 0
\qquad \textrm{for all } \mathbf{x} \in C.
$$

<p align="right">(35.6.7)</p>

<a id="eq_mdl-opt-proj-variational" name="eq_mdl-opt-proj-variational"></a>

Geometrically, the *residual* vector $\mathbf{y} - \Pi\_C(\mathbf{y})$ forms an
angle of at least $90^\circ$ with the vector from $\Pi\_C(\mathbf{y})$ to every
point $\mathbf{x} \in C$ (Figure: (a) The residual $\mathbf{y}-\Pi\_C(\mathbf{y})$ makes an angle of at…, panel
(a)). Put differently, the hyperplane through $\Pi\_C(\mathbf{y})$ with normal
$\mathbf{y} - \Pi\_C(\mathbf{y})$ is a *supporting hyperplane* of $C$, keeping
the entire set $C$ on its far side.

![(a) The residual $\mathbf{y}-\Pi\_C(\mathbf{y})$ makes an angle of at least $90^\circ$ with every direction into $C$, so $C$ lies entirely on the far side of the supporting line through $\Pi\_C(\mathbf{y})$. (b) Projection onto a closed convex set never increases distances: $\\|\mathbf{u}-\mathbf{v}\\|\le\\|\mathbf{x}-\mathbf{x}'\\|$.](img/mdl-opt-projection-inequality.svg)

<a id="fig_mdl-opt-projection-inequality" name="fig_mdl-opt-projection-inequality"></a>

Let us check this inequality on our running example. For $\mathbf{y} = (3, 4)$
projected onto the unit disk, the residual is
$(2.4, 3.2) = 4\\,(0.6, 0.8)$—once again, the multiplier times the outward
normal. For any $\mathbf{x}$ with $\\|\mathbf{x}\\| \le 1$,

$$
(2.4, 3.2)^\top\bigl(\mathbf{x} - (0.6, 0.8)\bigr) = 4\\,(0.6x\_1 + 0.8x\_2) - 4 \\;\le\\; 4\\,\\|\mathbf{x}\\| - 4 \\;\le\\; 0,
$$

where the first inequality uses Cauchy--Schwarz,
$\mathbf{u}^\top\mathbf{v} \le \\|\mathbf{u}\\|\\,\\|\mathbf{v}\\|$. The supporting
line here is $3x\_1 + 4x\_2 = 5$, the very hyperplane from our closest-point
example.

Just as importantly, the obtuse-angle inequality is also *sufficient*. Suppose
some point $\hat{\mathbf{x}} \in C$ satisfies
[Eq. 35.6.7](#eq_mdl-opt-proj-variational), and write
$\varphi(\mathbf{x}) = \tfrac12\\|\mathbf{x} - \mathbf{y}\\|^2$, whose gradient
at $\hat{\mathbf{x}}$ is $\hat{\mathbf{x}} - \mathbf{y}$. Because a convex
differentiable function always lies above its tangent planes
([Section 35.3](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-convexity)), we have
$\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}})$.
The last term is nonnegative for every $\mathbf{x} \in C$ by assumption, so
$\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}})$ across all of $C$, proving
that $\hat{\mathbf{x}} = \Pi\_C(\mathbf{y})$. Thus
[Eq. 35.6.7](#eq_mdl-opt-proj-variational) *completely characterizes* the projection.
Every property we need for projected algorithms flows directly from it,
beginning with the fact that projections never stretch distances.

**Proposition (projections are nonexpansive).** *For a nonempty closed convex
set $C$ and all $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$,*

$$
\\|\Pi\_C(\mathbf{x}) - \Pi\_C(\mathbf{y})\\| \\;\le\\; \\|\mathbf{x} - \mathbf{y}\\|.
$$

**Proof.** Set $\mathbf{u} = \Pi\_C(\mathbf{x})$ and $\mathbf{v} = \Pi\_C(\mathbf{y})$.
Applying [Eq. 35.6.7](#eq_mdl-opt-proj-variational) twice—first at $\mathbf{x}$ with
$\mathbf{v} \in C$, then at $\mathbf{y}$ with $\mathbf{u} \in C$—gives

$$
(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0,
\qquad
(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0.
$$

Adding these two inequalities yields
$(\mathbf{x} - \mathbf{y} - (\mathbf{u} - \mathbf{v}))^\top(\mathbf{v} - \mathbf{u}) \le 0$,
which rearranges to

$$
\\|\mathbf{u} - \mathbf{v}\\|^2 \\;\le\\; (\mathbf{x} - \mathbf{y})^\top (\mathbf{u} - \mathbf{v})
\\;\le\\; \\|\mathbf{x} - \mathbf{y}\\|\\, \\|\mathbf{u} - \mathbf{v}\\|
$$

by Cauchy--Schwarz. Dividing by $\\|\mathbf{u} - \mathbf{v}\\|$ finishes the
proof (and when $\\|\mathbf{u} - \mathbf{v}\\| = 0$ the claim is trivial).
$\blacksquare$

Panel (b) of Figure: (a) The residual $\mathbf{y}-\Pi\_C(\mathbf{y})$ makes an angle of at… depicts this visually:
two points outside the disk are always at least as far apart as their
projections. Convexity of $C$ is essential here. Take the nonconvex two-point
set $C = \\{-1, 1\\}$: then $y = 0.01$ projects to $1$ while $y = -0.01$ projects
to $-1$, turning an input gap of $0.02$ into an output gap of $2$—and at
$y = 0$ the projection is not even unique. Projecting onto a nonconvex set can
be both discontinuous and multivalued.

#### Projected Gradient Descent <a id="projected-gradient-descent" name="projected-gradient-descent"></a>

**Projected gradient descent** (PGD) turns projection into an iterative solver
by projecting after every gradient step:

$$
\mathbf{x}\_{k+1} = \Pi\_C\left(\mathbf{x}\_k - \eta\\, \nabla f(\mathbf{x}\_k)\right).
$$

<p align="right">(35.6.8)</p>

<a id="eq_mdl-opt-pgd" name="eq_mdl-opt-pgd"></a>

Every iterate stays feasible by construction. Better yet, the fixed points of
PGD are precisely the constrained stationary points. For any differentiable
$f$, closed convex $C$, and step size $\eta \gt  0$, the fixed-point equation
$\mathbf{x}^\star = \Pi\_C(\mathbf{x}^\star - \eta \nabla f(\mathbf{x}^\star))$
holds if and only if $\mathbf{x}^\star \in C$ satisfies the obtuse-angle
inequality [Eq. 35.6.7](#eq_mdl-opt-proj-variational) with
$\mathbf{y} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$. Cancelling
$\mathbf{x}^\star$ and dividing by $\eta \gt  0$ turns that inequality into

$$
\nabla f(\mathbf{x}^\star)^\top (\mathbf{x} - \mathbf{x}^\star) \\;\ge\\; 0
\qquad \textrm{for all } \mathbf{x} \in C.
$$

In plain words, no feasible direction is a descent direction. This is the
general constrained first-order condition, reducing to
$\nabla f(\mathbf{x}^\star) = \mathbf{0}$ when $C = \mathbb{R}^n$. When $f$ is
convex, the tangent-plane inequality immediately makes this condition
sufficient for a global minimum; when $f$ is nonconvex, it certifies
stationarity. And when $C = \\{\mathbf{x} : g\_i(\mathbf{x}) \le 0\\}$ for
differentiable convex $g\_i$ satisfying Slater's condition, it is equivalent to
the KKT conditions.

Does the extra projection step slow gradient descent down? Remarkably, no—and
nonexpansiveness gives a three-line proof.

**Proposition (PGD contracts at least as fast as GD).** *Let $C$ be nonempty,
closed, and convex, let $f$ be twice continuously differentiable with
$\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ for some
$0 \lt  \mu \le L$, let $\mathbf{x}^\star$ be the minimizer of $f$ over $C$, and
let $\eta \gt  0$. Then the iterates of [Eq. 35.6.8](#eq_mdl-opt-pgd) satisfy*

$$
\\|\mathbf{x}\_{k+1} - \mathbf{x}^\star\\| \\;\le\\; \rho\\, \\|\mathbf{x}\_k - \mathbf{x}^\star\\|,
\qquad \rho = \max\left(|1 - \eta\mu|,\\; |1 - \eta L|\right).
$$

<p align="right">(35.6.9)</p>

<a id="eq_mdl-opt-pgd-contraction" name="eq_mdl-opt-pgd-contraction"></a>

**Proof.** (i) Because $\mathbf{x}^\star$ is a fixed point of PGD, we can write
$\mathbf{x}^\star = \Pi\_C(\mathbf{b})$ with
$\mathbf{b} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$.
(ii) That choice of $\mathbf{b}$ is the key step: applying nonexpansiveness to
$\mathbf{x}\_k - \eta\nabla f(\mathbf{x}\_k)$ and $\mathbf{b}$ strips away the
projection altogether,

$$
\\|\mathbf{x}\_{k+1} - \mathbf{x}^\star\\| \\;\le\\; \left\\|(\mathbf{x}\_k - \mathbf{x}^\star) - \eta\left(\nabla f(\mathbf{x}\_k) - \nabla f(\mathbf{x}^\star)\right)\right\\|.
$$

(iii) By the fundamental theorem of calculus along the segment joining
$\mathbf{x}^\star$ to $\mathbf{x}\_k$, we have
$\nabla f(\mathbf{x}\_k) - \nabla f(\mathbf{x}^\star) = \bar{\mathbf{H}}(\mathbf{x}\_k - \mathbf{x}^\star)$,
where
$\bar{\mathbf{H}} = \int\_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}\_k - \mathbf{x}^\star))\\,dt$.
This averaged Hessian is symmetric with all eigenvalues in $[\mu, L]$, so every
eigenvalue of $\mathbf{I} - \eta\bar{\mathbf{H}}$ has the form $1 - \eta h$
with $h \in [\mu, L]$ and magnitude at most $\rho$. The right-hand side is
therefore at most $\rho\\,\\|\mathbf{x}\_k - \mathbf{x}^\star\\|$. $\blacksquare$

Once step (ii) removes the projection, all that remains is the contraction of
unconstrained gradient descent. For a quadratic
$f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, we have
$\bar{\mathbf{H}} = \mathbf{A}$, and step (iii) recovers the exact per-mode
factor $|1 - \eta\lambda\_i(\mathbf{A})|$ from
[Section 35.1](32_chapter_mdl-optimization-01-notation.md#sec_mdl-gradient-based-optimization), which is strictly less than $1$
whenever $0 \lt  \eta \lt  2/L$. For a convex $L$-smooth $f$ that is not strongly
convex, PGD with $\eta = 1/L$ likewise preserves gradient descent's $O(1/k)$
objective-value rate (Nesterov, 2018).

Let us test how tight the contraction factor $\rho$ is in practice. Consider
the ill-conditioned quadratic
$f(\mathbf{x}) = \tfrac12(x\_1^2 + 1000\\,x\_2^2)$ with condition number
$\kappa = 10^3$, minimized over the half-space $x\_1 + x\_2 \ge 1$ (written
$g(\mathbf{x}) = 1 - x\_1 - x\_2 \le 0$). We can solve the KKT conditions by
hand: the unconstrained minimizer $\mathbf{0}$ is infeasible, so the constraint
must be active. Stationarity, $(x\_1, 1000\\,x\_2) - \lambda(1, 1) = \mathbf{0}$,
gives $x\_1 = \lambda$ and $x\_2 = \lambda/1000$, and plugging these into
$x\_1 + x\_2 = 1$ yields $\lambda^\star = 1000/1001 \approx 0.999$,
$\mathbf{x}^\star = (1000/1001,\\; 1/1001) \approx (0.999, 0.001)$, and
$p^\star = 500/1001 \approx 0.4995$.

Now run PGD with step size $\eta = 0.0015$, safely below the stability limit
$2/L = 0.002$. The proposition guarantees a per-step factor of
$\rho = \max(1 - \eta,\ |1 - 1000\\,\eta|) = 0.9985$. Starting from $(3, 4)$ at
distance $4.47$ from $\mathbf{x}^\star$, that bound predicts up to
$\log(4.47 \times 10^6)/\log(1/\rho) \approx 10{,}200$ steps to reach distance
$10^{-6}$. The code below runs PGD and inspects the worst single-step ratio,
the actual step count, the moment when every step begins hitting the boundary,
the contraction ratio along the boundary, and the final gradient.

<a id="mdl-constrained-optimization-duality-projected-gradient-descent" name="mdl-constrained-optimization-duality-projected-gradient-descent"></a>

```python
A = np.diag([1.0, 1000.0])                         # f(x) = 1/2 x^T A x, kappa = 1000
x_star = np.array([1000 / 1001, 1 / 1001])         # KKT point of x1 + x2 >= 1
project = lambda y: y + max(0.0, 1 - y.sum()) / 2  # onto the half-space x1 + x2 >= 1
eta = 1.5e-3
rho = max(abs(1 - eta), abs(1 - 1000 * eta))       # the GD contraction factor
x, dist, projected = np.array([3.0, 4.0]), [], []
for k in range(1000):
    y = x - eta * A @ x
    projected.append(y.sum() < 1)                  # did the step leave C?
    x = project(y)
    dist.append(np.linalg.norm(x - x_star))
dist, projected = np.array(dist), np.array(projected)
ratios = dist[1:] / dist[:-1]
steps = np.argmax(dist < 1e-6) + 1
on_line = np.flatnonzero(~projected).max() + 2     # every step from here on is projected
print(f'bound rho = {rho:.4f}   largest ratio in a step = '
      f'{ratios[dist[:-1] > 1e-12].max():.4f}')
print(f'steps to |x - x*| < 1e-6: {steps}   every step projected from step {on_line} on')
print(f'ratio per step on the line: {np.median(ratios[on_line:steps - 1]):.4f}'
      f'   1 - 500.5 eta = {1 - 500.5 * eta:.4f}')
print(f'grad f at the end = {A @ x}')
```

The largest single-step ratio, $0.9977$, comes close to $\rho = 0.9985$, so
the worst-case per-step bound is nearly tight. The total step count, however,
is a pleasant surprise: $738$ steps instead of $10{,}200$. The printed
diagnostics reveal why—the trajectory unfolds in two distinct phases. During
the first phase, the constraint is inactive after the initial step: the stiff
coordinate $x\_2$ collapses within a few dozen iterations, while the flat
coordinate $x\_1$ creeps inward by the factor $1 - \eta$ per step, just as in
unconstrained gradient descent. Reaching the boundary line from $x\_1 = 3$
takes roughly $\log 3 / \eta \approx 730$ steps. From step $733$ onward, every
update hits the boundary and is projected onto the line $x\_1 + x\_2 = 1$. Along
that line, the quadratic has curvature $(1 + 1000)/2 = 500.5$, so the distance
to $\mathbf{x}^\star$ shrinks by $1 - 500.5\\,\eta = 0.249$ per step—the exact
rate of one-dimensional gradient descent along the line—and just a handful of
additional steps finish the run. While $\rho$ must guard against the worst
curvature anywhere in the plane, once the constraint becomes active only the
curvature *along the boundary* matters. Finally, notice the gradient at
termination: $(0.999, 0.999) = \lambda^\star(1, 1) = -\lambda^\star\nabla g$.
Far from vanishing, it hands us back the multiplier $\lambda^\star = 1000/1001$
we derived by hand.

PGD is a workhorse whenever $\Pi\_C$ is inexpensive to compute. Nonnegativity
constraints project onto the nonnegative orthant simply by zeroing negative
entries, and max-norm constraints on the rows of a weight matrix rescale each
row onto a ball after every update. Perhaps the most famous deep learning
application is generating adversarial examples via projected gradient ascent
on an input perturbation $\boldsymbol{\delta}$ with
$\\|\boldsymbol{\delta}\\|\_\infty \le \epsilon$, where projection simply clips
each entry to $[-\epsilon, \epsilon]$ (Madry et al., 2018).
Keep in mind that gradient clipping also uses a ball projection, but it
projects the *gradient vector* rather than the parameters, so it is not PGD
for any constraint on the weights
(Exercise [Projected fixed points](#ex_mdl-constrained-projected-fixed-points) highlights the
difference). What clipping does achieve is a step that stays safe where the
curvature grows with the gradient ([Relaxed Smoothness and Gradient Clipping](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-relaxed-smoothness)).

#### Projection onto the Simplex <a id="projection-onto-the-simplex" name="projection-onto-the-simplex"></a>

Attention weights and class probabilities live on the **probability simplex**
$\Delta = \\{\mathbf{x} : \mathbf{x} \ge 0,\\; \sum\_i x\_i = 1\\}$. Given a vector
of real scores $\mathbf{y}$, how do we find the closest point on $\Delta$? The
problem

$$
\min\_{\mathbf{x}}\\; \tfrac12\\|\mathbf{x} - \mathbf{y}\\|^2
\quad \textrm{subject to} \quad \textstyle\sum\_i x\_i = 1, \\;\\; -x\_i \le 0,
$$

is a small **quadratic program** (QP)—a convex quadratic objective subject to
affine constraints—and the KKT conditions collapse it to finding a single
scalar. Introduce a multiplier $\tau$ for the sum constraint and multipliers
$\lambda\_i \ge 0$ for the nonnegativity constraints $-x\_i \le 0$. Stationarity
gives $x\_i - y\_i + \tau - \lambda\_i = 0$, and complementary slackness splits
the coordinates into two groups. Wherever $x\_i \gt  0$, we must have
$\lambda\_i = 0$ and thus $x\_i = y\_i - \tau$. Wherever $x\_i = 0$, stationarity
gives $\lambda\_i = \tau - y\_i$, and dual feasibility $\lambda\_i \ge 0$ forces
$y\_i \le \tau$. Putting both cases together gives

$$
x\_i^\star = \max(y\_i - \tau,\\, 0),
\qquad \textrm{with } \tau \textrm{ set by } \sum\_i \max(y\_i - \tau,\\, 0) = 1.
$$

<p align="right">(35.6.10)</p>

<a id="eq_mdl-opt-simplex" name="eq_mdl-opt-simplex"></a>

In other words, projecting onto the simplex simply shifts every score down by
the same threshold $\tau$ and clips negative results to zero. Remarkably, this
threshold formula automatically satisfies stationarity, complementary slackness,
dual feasibility, and nonnegativity for *any* $\tau$; the unit-sum budget
$\sum\_i x\_i = 1$ alone pins down $\tau$. Because the left-hand side
$\varphi(\tau) = \sum\_i \max(y\_i - \tau, 0)$ is continuous, piecewise linear,
and strictly decreasing wherever it is positive, there is a unique $\tau$ that
solves $\varphi(\tau) = 1$.

A quick hand calculation shows how to find $\tau$. Take the already-sorted
vector $\mathbf{y} = (0.9, 0.5, -0.2)$, and guess that the $k$ largest scores
survive above zero. Then the budget $\sum\_{j \le k}(y\_j - \tau) = 1$ predicts
the candidate threshold $\tau\_k = (\sum\_{j \le k} y\_j - 1)/k$, which is
self-consistent only if the $k$-th score stays strictly above $\tau\_k$:

* $k = 1$: $\tau\_1 = -0.1$, and $y\_1 = 0.9 \gt  \tau\_1$;
* $k = 2$: $\tau\_2 = 0.2$, and $y\_2 = 0.5 \gt  \tau\_2$;
* $k = 3$: $\tau\_3 \approx 0.067$, but $y\_3 = -0.2 \lt  \tau\_3$.

The largest valid choice is $k = 2$, giving $\tau = 0.2$ and
$\mathbf{x}^\star = (0.7, 0.3, 0)$ (Figure: Projection of $\mathbf{y}=(0.9,0.5,-0.2)$ onto the probability…).
For comparison, softmax applied to the same scores yields $(0.50, 0.33, 0.17)$,
keeping every entry strictly positive.

![Projection of $\mathbf{y}=(0.9,0.5,-0.2)$ onto the probability simplex in (a): every score is shifted down by the threshold $\tau=0.2$ and clipped at zero, with $\tau$ uniquely fixed by $\sum\_i x\_i=1$. Softmax on the same scores in (b) keeps every coordinate strictly positive.](img/mdl-opt-simplex-threshold.svg)

<a id="fig_mdl-opt-simplex-threshold" name="fig_mdl-opt-simplex-threshold"></a>

Two simple observations turn this hand check into a general algorithm. First,
the *support* $\\{i : x\_i^\star \gt  0\\}$ always consists of the largest scores:
if $y\_i \gt  y\_j$ and $x\_j^\star \gt  0$, then
$x\_i^\star \ge y\_i - \tau \gt  y\_j - \tau = x\_j^\star \gt  0$. (The *active* sign
constraints are the remaining zero coordinates.) Second, once the scores are
sorted as $u\_1 \ge \cdots \ge u\_n$, the test $u\_k \gt  \tau\_k$ holds for every
$k$ up to the true support size and fails beyond it. Indeed, rearranging
$u\_k \gt  \tau\_k$ gives $\sum\_{j \lt  k}(u\_j - u\_k) \lt  1$, which is just
$\varphi(u\_k) \lt  1 = \varphi(\tau)$; because $\varphi$ is strictly decreasing,
this is equivalent to $u\_k \gt  \tau$. We therefore sort $\mathbf{y}$, pick the
largest $k$ with $u\_k \gt  \tau\_k$, and set $\tau = \tau\_k$, taking $O(n \log n)$
time (Held et al., 1974; Duchi et al., 2008).

When applied to attention scores, this simplex projection is known as
*sparsemax* (Martins & Astudillo, 2016), because it assigns exact zero
weight to low-scoring positions. Softmax and sparsemax differ by just one
regularization term: expanding the squared distance shows that sparsemax
maximizes $\mathbf{y}^\top\mathbf{x} - \tfrac12\\|\mathbf{x}\\|^2$ over
$\Delta$, whereas softmax maximizes $\mathbf{y}^\top\mathbf{x} + H(\mathbf{x})$,
replacing the quadratic penalty with Shannon entropy
([Section 35.7](32_chapter_mdl-optimization-07-duality.md#sec_mdl-lagrangian-duality)).

Whenever we implement a projection, it is good practice to verify its output.
The KKT residuals are the natural first test, though we have to be careful
about which ones actually discriminate. The cell below tests six random scores
at both the computed $\tau$ and a perturbed value $\tau + 0.3$, and then checks
the optimality certificate from the obtuse-angle inequality
[Eq. 35.6.7](#eq_mdl-opt-proj-variational). Because the left-hand side of
[Eq. 35.6.7](#eq_mdl-opt-proj-variational) is affine in $\mathbf{x}$, its maximum
over $\Delta$ occurs at a vertex, so testing the $n$ standard basis vectors
$\mathbf{e}\_i$ is enough to certify the entire simplex.

<a id="constrained-simplex-projection" name="constrained-simplex-projection"></a>

```python
def project_simplex(y):
    """Sort-and-threshold projection onto {x >= 0, sum x = 1}; returns x* and tau."""
    u = np.sort(y)[::-1]
    tau_k = (np.cumsum(u) - 1) / np.arange(1, len(y) + 1)   # tau_k for k = 1..n
    k = np.nonzero(u > tau_k)[0][-1]                          # largest k with u_k > tau_k
    return np.maximum(y - tau_k[k], 0.0), tau_k[k]

y = np.random.default_rng().normal(size=6)
x, tau = project_simplex(y)
print('x* =', x.round(3), ' zeros:', int((x == 0).sum()), ' tau =', round(tau, 3))
for t in (tau, tau + 0.3):                     # three conditions hold for every tau ...
    xt, lam = np.maximum(y - t, 0), np.maximum(0, t - y)
    print(f'tau = {t:6.3f}: stationarity {abs(xt - y + t - lam).max():.0e}, '
          f'comp. slack {abs(lam * xt).max():.0e}, dual feas. {lam.min() >= 0}, '
          f'sum x = {xt.sum():.3f}')            # ... only the budget differs
cert = ((y - x) @ (np.eye(6) - x).T).max()     # max_i (y - x*)^T (e_i - x*)
print(f'certificate max_i (y - x*)^T(e_i - x*) = {cert:.0e}  '
      f'(<= 0 up to rounding: {cert <= 1e-12})')
```

Typically three to five of the six coordinates are set to exact zero; these are
the active nonnegativity constraints, each carrying the positive multiplier
$\tau - y\_i$. Notice the diagnostic pitfall: stationarity, complementary
slackness, and dual feasibility all pass up to rounding error for *both* the
correct $\tau$ and the wrong one. Only the sum constraint catches the error, so
checking those three residuals alone cannot confirm the solution. The vertex
certificate does: seeing that $\max\_i (\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}\_i - \mathbf{x}^\star) \le 0$
up to rounding error proves that no point on the simplex lies closer to
$\mathbf{y}$.

### Proximal Operators and Coordinate Descent <a id="proximal-operators-and-coordinate-descent" name="proximal-operators-and-coordinate-descent"></a>

#### Soft-Thresholding and the Proximal Operator <a id="subsec_mdl-proximal-operators" name="subsec_mdl-proximal-operators"></a>

A hard boundary is not the only way to keep weights under control. The
**lasso** (Tibshirani, 1996) replaces a hard wall with a kinked
$\ell\_1$ penalty added to a least-squares loss,

$$
F(\mathbf{w}) = \tfrac12\\|\mathbf{A}\mathbf{w} - \mathbf{b}\\|^2 + \lambda\\|\mathbf{w}\\|\_1,
\qquad \mathbf{A} \in \mathbb{R}^{n \times d},
$$

whose minimizer typically sets many coordinates to exact zero. We write the
penalty weight as $\lambda$ on purpose, because it acts like the Lagrange
multiplier for a norm constraint $\\|\mathbf{w}\\|\_1 \le c$: every minimizer of
$F$ also minimizes the least-squares loss under the $\ell\_1$ budget $c$ that it
uses, and conversely every budget $c \gt  0$ corresponds to some penalty $\lambda$.
[Weight Decay and Norm Constraints](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-weight-decay-duality) proves both directions, for the
lasso and for $\ell\_2$ weight decay alike.

To see what happens numerically, let us plant a sparse vector $\mathbf{w}$ in
$\mathbb{R}^8$ with five zero coordinates, generate $n = 100$ noisy linear
observations, and set $\lambda = 3$. We choose the step size $\eta = 1/L$,
where $L = \lambda\_{\max}(\mathbf{A}^\top\mathbf{A})$ is the largest eigenvalue
of $\mathbf{A}^\top\mathbf{A}$ and the smoothness constant of the least-squares
term.

<a id="mdl-constrained-optimization-duality-soft-thresholding-and-the-proximal-operator-1" name="mdl-constrained-optimization-duality-soft-thresholding-and-the-proximal-operator-1"></a>

```python
rng = np.random.default_rng()
w_planted = np.array([2.0, 0, 0, -1.5, 0, 0, 0, 1.0])
A = rng.normal(size=(100, 8))
b = A @ w_planted + 0.05 * rng.normal(size=100)
lam = 3.0
L = np.linalg.eigvalsh(A.T @ A).max()
eta = 1 / L
F = lambda w: 0.5 * ((A @ w - b)**2).sum() + lam * np.abs(w).sum()
soft = lambda z, t: np.sign(z) * np.maximum(np.abs(z) - t, 0.0)  # derived below
print(f'L = lambda_max(A^T A) = {L:.1f};  |a_j|^2 range from '
      f'{(A**2).sum(0).min():.0f} to {(A**2).sum(0).max():.0f}')
```

Here $L$ typically lands between $130$ and $190$, while the squared column
norms $\\|\mathbf{a}\_j\\|^2$ of $\mathbf{A}$ sit around $100$.

The most naive algorithm to try is subgradient descent. Recall from
[Section 35.3](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-convexity) that the subgradients of $|w|$ are
$\mathrm{sign}(w)$ for $w \neq 0$ and the entire interval $[-1, 1]$ at the
kink $w = 0$. Picking $\mathrm{sign}(\mathbf{w})$ at each step gives the update
$\mathbf{w} \leftarrow \mathbf{w} - \eta\left(\mathbf{A}^\top(\mathbf{A}\mathbf{w} - \mathbf{b}) + \lambda\\,\mathrm{sign}(\mathbf{w})\right)$.
Does it recover the five zeros?

<a id="mdl-constrained-optimization-duality-soft-thresholding-and-the-proximal-operator-2" name="mdl-constrained-optimization-duality-soft-thresholding-and-the-proximal-operator-2"></a>

```python
w_sub, signs = np.zeros(8), []
for k in range(50):                                # subgradient descent, step 1/L
    w_sub = w_sub - eta * (A.T @ (A @ w_sub - b) + lam * np.sign(w_sub))
    signs.append(np.sign(w_sub))
null = w_planted == 0
S = np.array(signs)[-20:, null]
print(f'exact zeros: {int((w_sub == 0).sum())} of 8;  sign flips of the null '
      f'coordinates, last 20 steps: {(S[1:] != S[:-1]).sum()} of 95')
print(f'largest null coordinate: {np.abs(w_sub[null]).max():.3f};  '
      f'eta * lam = {eta * lam:.3f}')
```

It fails completely to produce exact zeros. None of the coordinates land on
zero, and the five *null* coordinates (those planted at zero) flip sign on
nearly every iteration, bouncing back and forth at an amplitude of about
$\eta\lambda$. The culprit is the kink at zero. At the true lasso solution, the
smooth gradient on a null coordinate has magnitude strictly smaller than
$\lambda$. Near zero, the penalty term $-\eta\lambda\\,\mathrm{sign}(w\_j)$
therefore dominates the step and kicks the coordinate across zero by about
$\eta\lambda$ every time. Because subgradient descent commits to a single slope
out of the interval $[-\lambda, \lambda]$ at each step, a fixed step size can
never settle at the exact slope that cancels the smooth gradient.

The cure is simple: instead of linearizing the kinked penalty, handle it
*exactly*. Start in one dimension by minimizing
$\lambda|x| + \tfrac12(x - z)^2$ over $x \in \mathbb{R}$. Because the objective
is convex, $x$ is optimal if and only if $0$ belongs to its set of subgradients:

* If $x \neq 0$, the objective is differentiable at $x$, so
  $\lambda\\,\mathrm{sign}(x) + x - z = 0$. When $x \gt  0$ this gives
  $x = z - \lambda$, which requires $z \gt  \lambda$; when $x \lt  0$ it gives
  $x = z + \lambda$, which requires $z \lt  -\lambda$.
* If $x = 0$, the subgradients form the interval $[-\lambda, \lambda] - z$,
  which contains $0$ if and only if $|z| \le \lambda$.

These two cases partition the real line and combine into **soft-thresholding**,

$$
\mathrm{prox}\_{\lambda|\cdot|}(z) \\;=\\; \mathrm{sign}(z)\\, \max\left(|z| - \lambda,\\, 0\right).
$$

<p align="right">(35.6.11)</p>

<a id="eq_mdl-opt-soft-threshold" name="eq_mdl-opt-soft-threshold"></a>

Any input with magnitude at most $\lambda$ is snapped to exact zero, while
larger inputs are shrunk toward zero by $\lambda$. For example, with
$\lambda = 0.7$, $z = 0.5$ maps to $0$, $z = 2$ maps to $1.3$, and $z = -2$
maps to $-1.3$ (Figure: Soft-thresholding $\mathrm{prox}\_{\lambda|\cdot|}(z)$ for…). That dead zone
$[-\lambda, \lambda]$ is precisely how $\ell\_1$
regularization creates exact sparsity, whereas $\ell\_2$ regularization only
shrinks weights toward zero without ever zeroing them out.

![Soft-thresholding $\mathrm{prox}\_{\lambda|\cdot|}(z)$ for $\lambda = 0.7$ (solid). Inputs in the dead zone $[-\lambda, \lambda]$ map to $0$, as $z = 0.5$ does, and every other input moves toward $0$ by $\lambda$, as $z = 2$ does. The dashed line is the identity. The dotted line is the corresponding map for the squared penalty $\tfrac12 x^2$, which halves every input and sends none but $z = 0$ to zero.](img/mdl-opt-soft-threshold.svg)

<a id="fig_mdl-opt-soft-threshold" name="fig_mdl-opt-soft-threshold"></a>

Soft-thresholding is one instance of a much more general operation. The
**proximal operator** of a function $\psi$ trades off lowering $\psi(\mathbf{x})$
against staying close to a reference point $\mathbf{z}$:

$$
\mathrm{prox}\_{\psi}(\mathbf{z}) \\;=\\; \mathop{\mathrm{argmin}}\_{\mathbf{x}}\\; \left( \psi(\mathbf{x}) + \tfrac12\\, \\|\mathbf{x} - \mathbf{z}\\|^2 \right).
$$

<p align="right">(35.6.12)</p>

<a id="eq_mdl-opt-prox" name="eq_mdl-opt-prox"></a>

This map is well defined for every *proper closed convex* function $\psi$—that
is, convex, taking values in $\mathbb{R} \cup \\{+\infty\\}$, finite at least
somewhere, and having a closed epigraph. Under those conditions, the objective
in [Eq. 35.6.12](#eq_mdl-opt-prox) is $1$-strongly convex and therefore has a unique
minimizer (Parikh & Boyd, 2014).

Three special cases reveal how the proximal operator unifies ideas we already
know:

* When $\psi = 0$, the proximal operator is simply the identity map.
* When $\psi$ is the *indicator* of a closed convex set $C$ (equal to $0$ on
  $C$ and $+\infty$ outside), any minimizer must lie in $C$, so the proximal
  operator reduces to the Euclidean projection $\mathrm{prox}\_\psi = \Pi\_C$.
  Proximal operators are projections generalized from sets to functions.
* When $\psi = \lambda\\|\cdot\\|\_1$, the objective separates completely across
  coordinates, so the proximal operator applies soft-thresholding
  [Eq. 35.6.11](#eq_mdl-opt-soft-threshold) coordinate by coordinate.

Exercise [Block soft-thresholding (the group lasso)](#ex_mdl-constrained-group-lasso-prox) works out the proximal
operator of the Euclidean norm, which zeroes an entire block of weights at
once, and Exercise [Moreau decomposition](#ex_mdl-convexity-moreau-decomposition) shows that
the proximal operator of a norm and the projection onto its dual ball sum to
the identity.

#### Proximal Gradient Descent <a id="proximal-gradient-descent" name="proximal-gradient-descent"></a>

The lasso objective has the composite form $F = s + \psi$, combining a smooth
loss $s$ with a nonsmooth penalty $\psi$ whose proximal operator is cheap to
evaluate. Suppose $s$ is convex with an $L$-Lipschitz gradient, $\psi$ is
proper closed convex, and $0 \lt  \eta \le 1/L$. By the descent lemma
([Section 35.1](32_chapter_mdl-optimization-01-notation.md#sec_mdl-gradient-based-optimization), with $1/\eta \ge L$), $s$ is
bounded above by the quadratic model
$s(\mathbf{x}\_k) + \nabla s(\mathbf{x}\_k)^\top(\mathbf{x} - \mathbf{x}\_k) + \tfrac{1}{2\eta}\\|\mathbf{x} - \mathbf{x}\_k\\|^2$.
Rather than linearizing $\psi$ as well, we minimize this quadratic upper bound
on $s$ together with the *exact* $\psi$. Completing the square shows that the
minimizer is

$$
\mathop{\mathrm{argmin}}\_{\mathbf{x}}\\; \psi(\mathbf{x}) + \frac{1}{2\eta}\left\\|\mathbf{x} - \left(\mathbf{x}\_k - \eta\nabla s(\mathbf{x}\_k)\right)\right\\|^2
\\;=\\; \mathrm{prox}\_{\eta\psi}\left(\mathbf{x}\_k - \eta\\, \nabla s(\mathbf{x}\_k)\right),
$$

which is an ordinary gradient step on the smooth part followed by a proximal
step on the kinked part. Iterating this update,

$$
\mathbf{x}\_{k+1} = \mathrm{prox}\_{\eta\psi}\left(\mathbf{x}\_k - \eta\\, \nabla s(\mathbf{x}\_k)\right),
$$

<p align="right">(35.6.13)</p>

<a id="eq_mdl-opt-ista" name="eq_mdl-opt-ista"></a>

gives **proximal gradient descent**, known as **ISTA** (the iterative
shrinkage-thresholding algorithm) when $\psi = \lambda\\|\cdot\\|\_1$. It
subsumes both projected gradient descent (take $\psi$ to be the indicator of
$C$) and plain gradient descent (take $\psi = 0$).

Even though $F$ is not differentiable, proximal gradient descent with
$\eta = 1/L$ achieves the same $O(1/k)$ rate as smooth gradient descent:
$F(\mathbf{x}\_k) - F^\star \le L\\|\mathbf{x}\_0 - \mathbf{x}^\star\\|^2/(2k)$
(Beck & Teboulle (2009), Theorem 3.1). Moreover, if $s$ is twice
continuously differentiable and $\mu$-strongly convex
($\mu\mathbf{I} \preceq \nabla^2 s$), our PGD contraction proof carries over
verbatim, because all it needs is that $\mathbf{x}^\star$ is a fixed point and
that $\mathrm{prox}\_{\eta\psi}$ is nonexpansive just like $\Pi\_C$
(Exercise [Accelerated proximal gradient](#ex_mdl-convexity-accelerated-proximal-gradient) proves this).

For the lasso, the proximal step is soft-thresholding with threshold
$\eta\lambda$, which snaps every coordinate within $\eta\lambda$ of zero
directly to zero. That threshold matches the exact amplitude at which
subgradient descent was chattering, so ISTA should hold the null coordinates
cleanly at zero. Let us check.

<a id="convexity-prox-ista" name="convexity-prox-ista"></a>

```python
w = np.zeros(8)
for k in range(50):                                # ISTA: gradient step, then prox
    w = soft(w - eta * A.T @ (A @ w - b), eta * lam)
print(f'exact zeros: {int((w == 0).sum())} of 8;  support recovered: '
      f'{np.array_equal(w != 0, w_planted != 0)};  '
      f'max deviation on the support: {np.abs(w - w_planted)[~null].max():.3f}')
```

After the same fifty iterations—at the same cost per step as subgradient
descent—ISTA recovers the exact support, setting all five null coordinates to
zero and leaving the three active coordinates nonzero. Those three entries sit
within about $0.05$ of the planted values; they cannot get much closer, because
the $\ell\_1$ penalty shrinks even the true lasso solution toward zero by
roughly $\lambda/\\|\mathbf{a}\_j\\|^2 \approx 0.03$.

#### Coordinate Descent <a id="subsec_mdl-coordinate-descent" name="subsec_mdl-coordinate-descent"></a>

You may skip this subsection on a first reading: coordinate descent is the
standard solver for the lasso, though it is not how neural networks are
trained.

On the lasso, minimizing along a single coordinate $w\_j$ while holding all
others fixed reduces to the exact one-dimensional problem we just solved. Let
$\mathbf{r}\_{-j} = \mathbf{b} - \sum\_{i \neq j}\mathbf{a}\_i w\_i$ be the
residual computed without coordinate $j$. The $j$-th subproblem,
$\tfrac12\\|\mathbf{a}\_j w\_j - \mathbf{r}\_{-j}\\|^2 + \lambda|w\_j|$, equals
$\\|\mathbf{a}\_j\\|^2\left(\tfrac12(w\_j - c\_j/\\|\mathbf{a}\_j\\|^2)^2 + (\lambda/\\|\mathbf{a}\_j\\|^2)|w\_j|\right)$
up to an additive constant, where $c\_j = \mathbf{a}\_j^\top\mathbf{r}\_{-j}$.
Soft-thresholding with threshold $\lambda/\\|\mathbf{a}\_j\\|^2$ solves it in
closed form:

$$
w\_j \leftarrow \frac{\mathrm{sign}(c\_j)\\,\max(|c\_j| - \lambda,\\, 0)}{\\|\mathbf{a}\_j\\|^2},
\qquad c\_j = \mathbf{a}\_j^\top\mathbf{r}\_{-j}.
$$

<p align="right">(35.6.14)</p>

<a id="eq_mdl-opt-lasso-coordinate" name="eq_mdl-opt-lasso-coordinate"></a>

Whenever a feature's correlation $c\_j$ with the current residual has magnitude
at most $\lambda$, its weight is set immediately to zero. Cycling through the
coordinates with this update is the algorithm behind the widely used `glmnet`
package (Friedman et al., 2010). By updating the residual
incrementally after each coordinate change, one full sweep over all $d$
coordinates costs the same as a single gradient evaluation.

The same principle applies to any differentiable objective $f$ with
coordinate-wise smoothness constants $L\_j$,

$$
f(\mathbf x+t\mathbf e\_j)
\le f(\mathbf x)+t\\,\partial\_jf(\mathbf x)+\tfrac12L\_jt^2,
$$

<p align="right">(35.6.15)</p>

<a id="eq_mdl-coordinate-smoothness" name="eq_mdl-coordinate-smoothness"></a>

where minimizing the quadratic upper bound over $t$ produces the
**coordinate-descent** update

$$
x\_j\leftarrow x\_j-\frac{1}{L\_j}\partial\_jf(\mathbf x).
$$

<p align="right">(35.6.16)</p>

<a id="eq_mdl-coordinate-step" name="eq_mdl-coordinate-step"></a>

Because $L\_j$ measures curvature along a single axis, it can be substantially
smaller than the global smoothness constant $L$, allowing larger steps: in our
lasso problem, $L\_j = \\|\mathbf{a}\_j\\|^2 \approx 100$, compared with
$L \in [130, 190]$. For a positive-definite quadratic
$f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf{A}\mathbf x-\mathbf b^\top\mathbf x$,
the upper bound is exact with $L\_j = A\_{jj}$, and the update

$$
x\_j\leftarrow x\_j-\frac{(\mathbf{A}\mathbf x-\mathbf b)\_j}{A\_{jj}}
$$

<p align="right">(35.6.17)</p>

<a id="eq_mdl-quadratic-coordinate" name="eq_mdl-quadratic-coordinate"></a>

minimizes $f$ exactly along coordinate $j$. Sweeping cyclically through all
coordinates recovers the classical Gauss--Seidel iteration for
$\mathbf{A}\mathbf x = \mathbf b$.

How much faster is a coordinate sweep than an ISTA step of the same cost? Let
us count how many passes over the data each method takes to push the objective
gap $F(\mathbf{w}) - F^\star$ below $10^{-8}$ on our lasso problem.

<a id="mdl-convexity-coordinate-descent" name="mdl-convexity-coordinate-descent"></a>

```python
w_ref = np.zeros(8)
for k in range(5000):                              # reference optimum by ISTA
    w_ref = soft(w_ref - eta * A.T @ (A @ w_ref - b), eta * lam)
F_star, col2 = F(w_ref), (A**2).sum(0)             # col2[j] = |a_j|^2
w_i, w_c, r = np.zeros(8), np.zeros(8), b.copy()   # r = b - A w_c, kept up to date
gap_i, gap_c = [], []
for sweep in range(30):
    w_i = soft(w_i - eta * A.T @ (A @ w_i - b), eta * lam)   # one ISTA step
    for j in range(8):                                       # one coordinate sweep
        c_j = A[:, j] @ r + col2[j] * w_c[j]                 # a_j^T r_{-j}
        w_new = soft(c_j, lam) / col2[j]
        r -= A[:, j] * (w_new - w_c[j])
        w_c[j] = w_new
    gap_i.append(F(w_i) - F_star); gap_c.append(F(w_c) - F_star)
passes = lambda gap: next((k + 1 for k, g in enumerate(gap) if g < 1e-8),
                          '> 30')                  # not reached in 30 passes
print(f'passes to gap < 1e-8: ISTA {passes(gap_i)}, coordinate descent {passes(gap_c)}')
d2l.plot(np.arange(1, 31), [np.maximum(gap_i, 1e-16), np.maximum(gap_c, 1e-16)],
         'passes over the data', 'F - F*', legend=['ISTA', 'coordinate descent'],
         yscale='log')                             # gaps floored at rounding level
```

On the logarithmic plot, both methods trace straight lines—linear
convergence—but coordinate descent drops much more steeply, typically reaching
a gap of $10^{-8}$ in four to six sweeps compared with a dozen to twenty-five
steps for ISTA. Nothing we proved in this section predicts that exact speedup.
The sharpest rates for coordinate descent are proved for randomly chosen
coordinates (Nesterov, 2012); cyclic sweeps like ours also converge at a
guaranteed rate, but with weaker constants (Beck & Tetruashvili, 2013).

Coordinate descent does have an important limitation. If a nonsmooth kink does
not separate across coordinates, coordinate descent can get stuck far from the
optimum: for $f(x, y) = \max(|x|, |y|)$ at $(1, 1)$, moving along $x$ alone or
along $y$ alone cannot decrease $f$, even though the global minimum $0$ sits at
the origin. Coordinate descent succeeds on the lasso specifically because its
nonsmooth penalty $\lambda\sum\_j |w\_j|$ is separable across coordinates
(Tseng, 2001). For sparse
linear models and block-alternating minimization, it remains the method of
choice. For training dense neural networks, however, it plays no role, because
modern accelerators are engineered for parallel matrix multiplications rather
than sequential scalar updates.

Notice one pattern running through everything we did in this section: every
time we wanted a multiplier, we first solved for $\mathbf{x}$. In
[Section 35.7](32_chapter_mdl-optimization-07-duality.md#sec_mdl-lagrangian-duality), we flip the question around and ask how
to solve for the multipliers *directly*—and how any choice of multipliers
provides a certificate proving that no feasible point can beat a given lower
bound. Our clipping example, with $\lambda^\star = 4$ and $p^\star = 8$, will
be its opening case.

### Summary <a id="summary-6" name="summary-6"></a>

At a constrained optimum, the gradient need not vanish; instead, no feasible
direction can decrease the objective. For a single equality constraint with
$\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, this means
$\nabla f + \nu\nabla h = \mathbf{0}$ for a Lagrange multiplier $\nu$ that
measures how hard the solution presses against the constraint. Adding
inequality constraints leads to the four KKT conditions, where dual feasibility
($\lambda\_i \ge 0$) enforces one-way walls and complementary slackness
($\lambda\_i g\_i = 0$) zeroes out the multiplier of every inactive constraint.
For convex problems, every KKT point is a global minimum, and under a
constraint qualification (such as LICQ or Slater's condition) every minimum is
a KKT point.

To compute constrained solutions iteratively, projected gradient descent
follows each gradient step with a Euclidean projection $\Pi\_C$. Because
projection onto a closed convex set is unique, characterized by the
obtuse-angle inequality, and nonexpansive, projected gradient descent preserves
the convergence rate of unconstrained gradient descent. Projections onto a
ball, a half-space, and the probability simplex each reduce to solving for a
single scalar multiplier. Finally, the proximal operator generalizes projection
from sets to nonsmooth functions: soft-thresholding is the proximal operator of
$\lambda|\cdot|$, and both ISTA and coordinate descent use it to solve the
lasso with exact zeros that subgradient descent cannot attain.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_mdl-constrained-degenerate-constraints" name="ex_mdl-constrained-degenerate-constraints"></a>**Degenerate constraints.** The Lagrange condition
   [Eq. 35.6.1](#eq_mdl-opt-lagrange-condition) and the KKT conditions
   [Eq. 35.6.5](#eq_mdl-opt-kkt) hold at a minimum only under a constraint
   qualification. Each of the following problems violates one.
    1. Minimize $f(\mathbf{x}) = x\_1 + x\_2^2$ over $\mathbb{R}^3$ subject to
       $h\_1(\mathbf{x}) = x\_3 = 0$ and $h\_2(\mathbf{x}) = x\_3 - x\_1^2 = 0$.
       Show that the feasible set is a line, find the minimizer, and show
       that both constraint gradients are nonzero everywhere. Show that no
       multipliers $\nu\_1, \nu\_2$ satisfy
       $\nabla f + \nu\_1 \nabla h\_1 + \nu\_2 \nabla h\_2 = \mathbf{0}$ at the
       minimizer. Describe the same line by two other equality constraints
       for which multipliers exist. Is a constraint qualification a property
       of the feasible set or of the functions that describe it?
    1. Minimize $f(x) = x$ over $\mathbb{R}$ subject to $x^2 \le 0$. Find
       $p^\star$ and show that no $\lambda \ge 0$ satisfies the KKT
       stationarity condition at the minimizer. Which of LICQ and Slater's
       condition fails? Explain why for each.
    1. Minimize $f(x) = x$ over $\mathbb{R}$ subject to the constraint
       $-x \le 0$ written twice, $g\_1(x) = g\_2(x) = -x$. Show that LICQ fails
       and Slater's condition holds. Find all pairs
       $(\lambda\_1^\star, \lambda\_2^\star)$ that satisfy the KKT conditions at
       the minimizer. Under the relaxed constraints $-x \le u\_1$ and
       $-x \le u\_2$, compute the optimal value $p^\star(u\_1, u\_2)$, and verify
       that every KKT pair satisfies
       $p^\star(\mathbf{u}) \ge p^\star(\mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u}$
       for all $\mathbf{u}$. Is $p^\star$ differentiable at $\mathbf{0}$, and what
       takes the place of the relation
       $\boldsymbol{\lambda}^\star = -\nabla p^\star(\mathbf{0})$?

1. <a id="ex_mdl-constrained-projected-fixed-points" name="ex_mdl-constrained-projected-fixed-points"></a>**Projected fixed points.** For a closed convex set $C$, the fixed points
   of projected gradient descent [Eq. 35.6.8](#eq_mdl-opt-pgd) are the constrained
   stationary points, whatever the step size $\eta \gt  0$.
    1. Let $C = \\{\mathbf{x} : \mathbf{x} \ge 0\\}$. Show that
       $\mathbf{x}^\star$ is a fixed point if and only if, for every
       coordinate $i$, either $\partial f / \partial x\_i (\mathbf{x}^\star) = 0$
       and $x\_i^\star \ge 0$, or
       $\partial f / \partial x\_i (\mathbf{x}^\star) \gt  0$ and $x\_i^\star = 0$.
       Show that these conditions are the KKT conditions for the constraints
       $-x\_i \le 0$, and express the multipliers through
       $\nabla f(\mathbf{x}^\star)$.
    1. Gradient clipping updates
       $\mathbf{x}\_{k+1} = \mathbf{x}\_k - \eta\\,\Pi\_{B\_c}(\nabla f(\mathbf{x}\_k))$,
       where $B\_c = \\{\mathbf{z} : \\|\mathbf{z}\\| \le c\\}$. Find the fixed
       points of this update and compare them with those of projected
       gradient descent onto the parameter ball
       $\\{\mathbf{x} : \\|\mathbf{x}\\| \le r\\}$. Which of the two updates
       solves a constrained problem?
    1. Binary weights restrict a parameter to the nonconvex set
       $C = \\{-1, 1\\}$, and projecting onto $C$ rounds to the nearer element
       (to $1$ at a tie). Let $f(x) = \tfrac12 (x - a)^2$ with $0 \lt  a \lt  1$.
       For which step sizes is $x = 1$ a fixed point of
       [Eq. 35.6.8](#eq_mdl-opt-pgd), and for which is $x = -1$ one? What do the
       iterates do when $\eta$ exceeds both ranges? Which point minimizes
       $f$ over $C$? Does either point satisfy
       $f'(x^\star)(x - x^\star) \ge 0$ for all $x \in C$? Which step of the
       fixed-point argument fails for this set?
    1. Run the PGD cell on the half-space with $\eta = 2.2/1000$ instead of
       $0.0015$. The projection is nonexpansive; why does the run still
       diverge? Which factor of the contraction proposition exceeds $1$?

1. [code] **Sparsemax and the $\ell\_1$ ball.** The function `project_simplex`
   computes the simplex projection [Eq. 35.6.10](#eq_mdl-opt-simplex), which is
   sparsemax; its first output is the projected vector.
    1. Show that adding the same constant to every score leaves the
       projection unchanged. Divide the scores by a temperature $T \gt  0$, and
       let $u\_1 \gt  u\_2$ be the two largest entries of $\mathbf{y}$. Show that
       the projection of $\mathbf{y} / T$ is one-hot exactly when
       $T \le u\_1 - u\_2$, and find its limit as $T \to \infty$. Plot the
       number of nonzero entries of the projection of $\mathbf{y} / T$
       against $T$ for ten standard normal scores.
    1. Let $S$ be the support of $\mathbf{x}^\star$, and suppose that no
       $y\_i$ equals the threshold $\tau$. Derive the Jacobian
       $\partial \mathbf{x}^\star / \partial \mathbf{y}$ from
       [Eq. 35.6.10](#eq_mdl-opt-simplex) (Martins & Astudillo, 2016) and check
       it against central finite differences. How many arithmetic operations
       does the backward pass through sparsemax need for an input of length
       $n$?
    1. Show that the projection onto the $\ell\_1$ ball
       $\\{\mathbf{x} : \\|\mathbf{x}\\|\_1 \le z\\}$ keeps the signs of
       $\mathbf{y}$ and, when $\\|\mathbf{y}\\|\_1 \gt  z$, equals
       $\mathrm{sign}(\mathbf{y}) \odot z\\,\Pi\_\Delta(|\mathbf{y}| / z)$
       (Duchi et al., 2008). Implement it with
       `project_simplex`. Certify the result with the variational inequality
       $(\mathbf{y} - \hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) \le 0$,
       checked at the $2n$ points $\pm z\\,\mathbf{e}\_i$. Why do these points
       suffice?

1. **Second-order conditions on the sphere.** ● The Lagrange condition is a
   first-order condition and cannot tell minima from saddles. A second-order
   test must account for the curvature of the constraint.
    1. Let $f$ and $h$ be twice continuously differentiable, and let
       $\mathbf{x}^\star$ satisfy [Eq. 35.6.1](#eq_mdl-opt-lagrange-condition) with
       multiplier $\nu^\star$. For every curve $\mathbf{x}(t)$ on
       $\\{h = 0\\}$ with $\mathbf{x}(0) = \mathbf{x}^\star$ and
       $\dot{\mathbf{x}}(0) = \mathbf{v}$, show that

       $$\left.\frac{d^2}{dt^2} f(\mathbf{x}(t))\right|\_{t=0} = \mathbf{v}^\top \nabla^2\_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \nu^\star)\\, \mathbf{v},$$

       with the Lagrangian [Eq. 35.6.2](#eq_mdl-opt-lagrangian-eq). Conclude that
       $\mathbf{v}^\top \nabla^2\_{\mathbf{x}} \mathcal{L}\\, \mathbf{v} \ge 0$
       for every tangent direction $\mathbf{v}$ at a local minimum. Why is the
       Hessian of $f$ alone the wrong matrix for this test? Conversely,
       positive definiteness on the tangent space implies a strict local
       minimum (Nocedal & Wright (2006), chapter 12).
    1. Let $\mathbf{A}$ be symmetric with distinct eigenvalues
       $a\_1 \lt  a\_2 \lt  \cdots \lt  a\_n$ and unit eigenvectors
       $\mathbf{q}\_1, \ldots, \mathbf{q}\_n$, and minimize
       $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$ subject to
       $\mathbf{x}^\top \mathbf{x} = 1$. Show that the Lagrange points are
       $\pm \mathbf{q}\_i$ with $\nu^\star = -a\_i$, and find the eigenvalues of
       $\nabla^2\_{\mathbf{x}} \mathcal{L}$ on the tangent space at
       $\mathbf{q}\_i$. Which Lagrange points are local minima, which are local
       maxima, and which are saddles? How many independent descent directions
       does $\mathbf{q}\_i$ have?
    1. Projected gradient descent onto the sphere,
       $\mathbf{x} \leftarrow (\mathbf{x} - \eta \nabla f(\mathbf{x})) / \\|\mathbf{x} - \eta \nabla f(\mathbf{x})\\|$,
       projects onto a nonconvex set. Show that for this $f$ it is the power
       iteration for $\mathbf{I} - 2\eta \mathbf{A}$. Assume $a\_1 + a\_n \gt  0$.
       From a random start, what do the iterates $\mathbf{x}\_k$ and the values
       $f(\mathbf{x}\_k)$ do? How does the answer depend on $\eta \gt  0$?

1. <a id="ex_mdl-constrained-group-lasso-prox" name="ex_mdl-constrained-group-lasso-prox"></a>**Block soft-thresholding (the group lasso).** The penalty
   $\lambda\\|\mathbf{w}\\|\_2$ on a whole vector is kinked only at
   $\mathbf{w} = \mathbf{0}$. Its subgradients are $\mathbf{w}/\\|\mathbf{w}\\|$
   for $\mathbf{w} \neq \mathbf{0}$ and every vector of the unit ball at
   $\mathbf{0}$ (times $\lambda$).
    1. Show that
       $\mathrm{prox}\_{\lambda\\|\cdot\\|\_2}(\mathbf{z}) = \max\left(0,\\; 1 - \lambda/\\|\mathbf{z}\\|\right)\mathbf{z}$.
    1. Compare the zero pattern with that of coordinatewise
       soft-thresholding [Eq. 35.6.11](#eq_mdl-opt-soft-threshold). When does the block prox return
       exactly $\mathbf{0}$, and can it zero a single coordinate of a block?
    1. What does the penalty $\lambda\sum\_u\\|\mathbf{w}\_u\\|\_2$, summed over the
       vectors $\mathbf{w}\_u$ of outgoing weights of the hidden units $u$ of a
       network, do to the network?
    1. [code] Verify (a) against a brute-force minimization on a 2-D grid for
       $\mathbf{z} = (0.3, 0.4)$ and $\mathbf{z} = (3, 4)$ with $\lambda = 1$.
       The answers are $\mathbf{0}$ and $(2.4, 3.2)$; where has $(2.4, 3.2)$
       appeared in this section?

1. <a id="ex_mdl-convexity-moreau-decomposition" name="ex_mdl-convexity-moreau-decomposition"></a>**Moreau decomposition.** ● The *convex conjugate* of $\psi$ is
   $\psi^\ast(\mathbf{y}) = \sup\_{\mathbf{x}}\left(\mathbf{y}^\top\mathbf{x} - \psi(\mathbf{x})\right)$.
   For a proper closed convex $\psi$, two facts connect it with the proximal
   operator [Eq. 35.6.12](#eq_mdl-opt-prox): $\mathbf{x} = \mathrm{prox}\_\psi(\mathbf{z})$
   exactly when $\mathbf{z} - \mathbf{x} \in \partial \psi(\mathbf{x})$ (the
   set of subgradients), and $\mathbf{y} \in \partial \psi(\mathbf{x})$
   exactly when $\mathbf{x} \in \partial \psi^\ast(\mathbf{y})$
   (Parikh & Boyd, 2014).
    1. Derive the Moreau decomposition
       $\mathbf{z} = \mathrm{prox}\_\psi(\mathbf{z}) + \mathrm{prox}\_{\psi^\ast}(\mathbf{z})$.
    1. The conjugate of $\psi = \lambda\\|\cdot\\|\_1$ is the indicator of the box
       $\\{\mathbf{y} : \\|\mathbf{y}\\|\_\infty \le \lambda\\}$. Show that the
       decomposition writes soft-thresholding
       [Eq. 35.6.11](#eq_mdl-opt-soft-threshold) as $\mathbf{z}$ minus a clipped
       copy of $\mathbf{z}$.
    1. The conjugate of $\psi = \lambda\\|\cdot\\|\_2$ is the indicator of the
       $\ell\_2$ ball of radius $\lambda$, whose prox is the projection onto
       the ball, the clip-by-norm map of gradient clipping. Use the
       decomposition to recover the block soft-thresholding formula of the
       group-lasso exercise from the clipping formula. For $\mathbf{z} = (3, 4)$
       and $\lambda = 1$, which two vectors of this section add up to
       $\mathbf{z}$?

1. <a id="ex_mdl-convexity-accelerated-proximal-gradient" name="ex_mdl-convexity-accelerated-proximal-gradient"></a>[code] **Accelerated proximal gradient.** ● FISTA
   (Beck & Teboulle, 2009) adds momentum to the ISTA update
   [Eq. 35.6.13](#eq_mdl-opt-ista) for $F = s + \psi$. With
   $\mathbf{v}\_1 = \mathbf{x}\_0$ and $t\_1 = 1$, it iterates for $k \ge 1$

   $$\begin{aligned}\mathbf{x}\_k &= \mathrm{prox}\_{\eta \psi}\bigl(\mathbf{v}\_k - \eta \nabla s(\mathbf{v}\_k)\bigr), \\\\ t\_{k+1} &= \tfrac12\Bigl(1 + \sqrt{1 + 4t\_k^2}\Bigr), \\\\ \mathbf{v}\_{k+1} &= \mathbf{x}\_k + \frac{t\_k - 1}{t\_{k+1}}\\,(\mathbf{x}\_k - \mathbf{x}\_{k-1}).\end{aligned}$$

   With $\eta = 1/L$ its objective gap satisfies
   $F(\mathbf{x}\_k) - F^\star \le 2L\\|\mathbf{x}\_0 - \mathbf{x}^\star\\|^2/(k+1)^2$,
   against $O(1/k)$ for ISTA.
    1. Show that the prox is nonexpansive,
       $\\|\mathrm{prox}\_{\eta\psi}(\mathbf{u}) - \mathrm{prox}\_{\eta\psi}(\mathbf{v})\\| \le \\|\mathbf{u} - \mathbf{v}\\|$,
       by adding the two subgradient inequalities that characterize
       $\mathrm{prox}\_{\eta\psi}(\mathbf{u})$ and
       $\mathrm{prox}\_{\eta\psi}(\mathbf{v})$, as in the proof for
       projections.
    1. Add FISTA to the ISTA cell, on the same lasso, and plot
       $F(\mathbf{x}\_k) - F^\star$ of both methods over 100 steps on a
       logarithmic axis, with $F^\star$ taken from $10^4$ ISTA steps. Which
       method is ahead after 10 steps, and which after 30? Explain the
       straight line of ISTA with the PGD contraction proposition and part (a).
    1. Is $F(\mathbf{x}\_k)$ monotone along the FISTA iterates?
    1. Replace $\mathbf{A}$ by a $30 \times 100$ Gaussian matrix, plant the
       same three nonzero coefficients, and run both methods for 1000 steps.
       Over which range of $k$ is FISTA ahead now? Why does ISTA still end
       with a fast linear phase, although $\mathbf{A}^\top\mathbf{A}$ is
       singular?

[Discussions](https://d2l.discourse.group/t/36831)

