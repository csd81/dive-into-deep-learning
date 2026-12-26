# Calculus and Automatic Differentiation — Part 2 of 4

Part 2 of 4 of [Calculus and Automatic Differentiation](31_chapter_mdl-calculus.md).

## Multivariable Calculus <a id="sec_mdl-multivariable_calculus" name="sec_mdl-multivariable_calculus"></a>

In the previous section, we studied a loss as a function of a single weight
while holding every other weight fixed. Real training never works that way.
Every step of gradient descent nudges all the weights at once, so we need to
know how the loss responds to a joint move, and which joint move drives it
down fastest. Having a million separate slopes, one per weight, does not by
itself answer either question.

Yet under one modest hypothesis, those slopes answer both. When the loss is
differentiable, the vector of slopes, called the *gradient*, predicts the
effect of every small joint move at once to first order and points in the
direction of steepest increase. To go further and tell a local minimum from a
saddle, we need a symmetric table of second derivatives, the *Hessian*, which
measures how the surface bends. This section develops what these two objects
tell us about a function of many variables. How a program actually computes a
gradient for a large network is a separate problem, which
[Section 34.3](#sec_mdl-chain-rule-graphs) takes up next.

[Section 1.4](06_chapter_preliminaries-02-calculus.md#sec_calculus) already stated the differentiation rules and put the
gradient to work. Here we supply the foundations, much as
[Section 34.1](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus) did for one variable: we prove when
the linear approximation holds and how second derivatives classify critical
points. Two results carry the entire section: the multivariable linear model
and the second-derivative test. The short subsection on tangent planes and the
closing material on Lagrange multipliers can safely be skipped on a first
reading. Throughout, we will test each idea on a running example: the
two-variable log-sum-exp function $f(x, y) = \log(e^x + e^y)$ evaluated at
$(0, \log 2)$. Its gradient will turn out to be the familiar softmax.

### Partial Derivatives and the Gradient <a id="partial-derivatives-and-the-gradient" name="partial-derivatives-and-the-gradient"></a>

#### Partial Derivatives <a id="partial-derivatives" name="partial-derivatives"></a>

If we freeze every weight except $w\_1$, the loss becomes a function of a
single variable. Its ordinary derivative is the *partial derivative*
$\partial\ell/\partial w\_1$ from [Section 1.4](06_chapter_preliminaries-02-calculus.md#sec_calculus): geometrically, it is
the slope of the one-dimensional slice of the graph of $\ell$ obtained by
varying only $w\_1$. Just as in single-variable calculus, this slope predicts
the effect of a small change $\epsilon\_1$ in $w\_1$ alone,

$$\ell(w\_1+\epsilon\_1, w\_2, \ldots, w\_N) \approx \ell(w\_1, w\_2, \ldots, w\_N) + \epsilon\_1 \frac{\partial \ell}{\partial w\_1}(w\_1, w\_2, \ldots, w\_N).$$

<p align="right">(34.2.1)</p>

<a id="eq_mdl-part_der" name="eq_mdl-part_der"></a>

Let us compute the partial derivatives of our running example
$f(x, y) = \log(e^x + e^y)$. Holding $y$ fixed and differentiating with
respect to $x$ gives $\partial f/\partial x = e^x/(e^x+e^y)$, and by symmetry
$\partial f/\partial y = e^y/(e^x+e^y)$. At the point $(0, \log 2)$, we have
$e^x = 1$ and $e^y = 2$, so $f(0, \log 2) = \log 3 \approx 1.0986$,
$\partial f/\partial x = \tfrac13$, and $\partial f/\partial y = \tfrac23$.
In other words, nudging $y$ alone raises $f$ twice as fast as nudging $x$
alone.

#### Differentiability and the Gradient <a id="subsec_mdl-gradient" name="subsec_mdl-gradient"></a>

Partial derivatives tell us the slope along each coordinate axis, one at a
time. They do not automatically tell us what happens when all coordinates move
together, for instance when we step from $(0, \log 2)$ by
$\boldsymbol{\epsilon} = (0.01, -0.03)$. It is tempting to guess that the two
coordinate-wise changes simply add, giving
$\tfrac13 \cdot 0.01 + \tfrac23 \cdot (-0.03)$. That guess is actually a strong
claim about how $f$ behaves near the point, and it requires a hypothesis.

The hypothesis is that near $\mathbf{w}$, the function $\ell$ looks linear up
to an error that vanishes faster than the step size. Formally, we say that
$\ell$ is *differentiable* at $\mathbf{w}$ if there exists a linear map
$\Lambda$ such that

$$
\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \Lambda(\boldsymbol{\epsilon}) + o(\\|\boldsymbol{\epsilon}\\|),
$$

<p align="right">(34.2.2)</p>

<a id="eq_mdl-differentiable" name="eq_mdl-differentiable"></a>

where $o(\\|\boldsymbol{\epsilon}\\|)$ denotes any remainder that, when divided
by $\\|\boldsymbol{\epsilon}\\|$, tends to zero as
$\boldsymbol{\epsilon} \to \mathbf{0}$.

Whenever such a linear map $\Lambda$ exists, the partial derivatives determine
it completely. Setting $\boldsymbol{\epsilon} = h\mathbf{e}\_i$ in
[Eq. 34.2.2](#eq_mdl-differentiable), dividing both sides by $h$, and letting
$h \to 0$ forces $\Lambda(\mathbf{e}\_i) = \partial\ell/\partial w\_i$. Because
$\Lambda$ is linear, its action on any joint step $\boldsymbol{\epsilon}$ is
then fixed:

$$
\Lambda(\boldsymbol{\epsilon}) = \Lambda\Bigl(\sum\_{i=1}^N \epsilon\_i \mathbf{e}\_i\Bigr) = \sum\_{i=1}^N \epsilon\_i \frac{\partial \ell}{\partial w\_i} = \boldsymbol{\epsilon} \cdot \nabla\_{\mathbf{w}} \ell,
\qquad
\nabla\_{\mathbf{w}} \ell = \left[\frac{\partial \ell}{\partial w\_1}, \ldots, \frac{\partial \ell}{\partial w\_N}\right]^\top.
$$

We call this column vector $\nabla\_{\mathbf{w}}\ell$ of partial derivatives
the *gradient* of $\ell$. Substituting it back into
[Eq. 34.2.2](#eq_mdl-differentiable) gives the multivariable linear approximation

$$\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot \nabla\_{\mathbf{w}} \ell(\mathbf{w}) + o(\\|\boldsymbol{\epsilon}\\|).$$

<p align="right">(34.2.3)</p>

<a id="eq_mdl-nabla_use" name="eq_mdl-nabla_use"></a>

Compare this with the one-variable approximation
$f(x+\epsilon) \approx f(x) + \epsilon f'(x)$: the shape is identical, with
the scalar slope replaced by a vector and ordinary multiplication replaced by
a dot product. The gradient is the unique vector whose dot product with a step
gives the first-order change in $\ell$. Of all the ways to think about a
gradient, this is the one to remember. Throughout this book, we treat the
gradient as a column vector.

Returning to our running example at $(0, \log 2)$, we have
$\nabla f = [\tfrac13, \tfrac23]^\top$. Plugging
$\boldsymbol{\epsilon} = (0.01, -0.03)$ into [Eq. 34.2.3](#eq_mdl-nabla_use)
predicts
$f(0.01, \log 2 - 0.03) \approx \log 3 + \tfrac13 \cdot 0.01 - \tfrac23 \cdot 0.03 \approx 1.081946$.
Notice that at *every* point $(x, y)$, the two entries of $\nabla f$ are
positive and sum to one: the gradient of log-sum-exp is the softmax
$\mathbf{p} = \mathrm{softmax}(x, y)$, with entries
$e^x/(e^x+e^y)$ and $e^y/(e^x+e^y)$.

It is worth pausing to see why differentiability asks for more than the mere
existence of partial derivatives. Consider $f(x, y) = 2xy/(x^2+y^2)$ with
$f(0, 0) = 0$. Along both coordinate axes $f$ is identically zero, so both
partial derivatives at the origin are $0$, leaving the constant function $0$
as the only possible linear model. Yet along the diagonal $x = y \neq 0$, we
have $f(x, x) = 1$ no matter how close we get to the origin, so no linear
approximation can hold there. Here $f$ is not even continuous at the origin,
and Exercise [Directional derivatives without a gradient](#ex_mdl-multivariable-calculus-no-gradient) shows that
even a continuous function can have all partial derivatives and still fail to
be differentiable.

Fortunately, we rarely have to check [Eq. 34.2.2](#eq_mdl-differentiable) directly.
A convenient sufficient condition is that all partial derivatives exist in a
neighborhood of $\mathbf{w}$ and are continuous at $\mathbf{w}$
(Rudin, 1976). Since the partial derivatives of log-sum-exp are
continuous everywhere, it is differentiable everywhere.

The definition of differentiability promises only that the approximation error
is $o(\\|\boldsymbol{\epsilon}\\|)$, meaning it shrinks faster than
$\\|\boldsymbol{\epsilon}\\|$. How much faster is it in practice? Before
running the next cell, guess by what factor the error of the linear model
shrinks when we cut the step $\boldsymbol{\epsilon} = (0.01, -0.03)$ by a
factor of ten. The experiment below uses plain NumPy to check.

<a id="multivariable-calculus-imports" name="multivariable-calculus-imports"></a>

```python
import numpy as np
import torch
```

<a id="multivariable-calculus-higher-dimensional-differentiation" name="multivariable-calculus-higher-dimensional-differentiation"></a>

```python
def lse(xy):  # f(x, y) = log(e^x + e^y), computed stably
    return np.logaddexp(xy[0], xy[1])

def grad_lse(xy):  # its gradient, the softmax of (x, y)
    return np.exp(xy - lse(xy))

xy0 = np.array([0.0, np.log(2)])
print('gradient:', grad_lse(xy0))
for scale in [1, 0.1, 0.01]:
    eps = scale * np.array([0.01, -0.03])
    linear = lse(xy0) + eps @ grad_lse(xy0)
    true = lse(xy0 + eps)
    print(f'|eps| {np.linalg.norm(eps):.1e}: linear {linear:.8f}, '
          f'true {true:.8f}, gap {true - linear:.3e}')
```

At $\\|\boldsymbol{\epsilon}\\| \approx 0.03$, the linear model misses the true
value by $1.79 \times 10^{-4}$ (only in the fourth decimal place), and each
tenfold reduction in the step shrinks the gap by a factor of a hundred. That
means the error is second order in the step, which is considerably tighter
than differentiability alone guarantees. Soon, the Hessian will let us predict
this gap accurately ([The Second-Order Taylor Approximation](#subsec_mdl-second-order-taylor)).

#### Directional Derivatives <a id="directional-derivatives" name="directional-derivatives"></a>

So far we have used the gradient to predict small steps. It also gives the
exact instantaneous slope along any direction, not just along the coordinate
axes. Take any unit vector $\mathbf{u}$, substitute
$\boldsymbol{\epsilon} = h\mathbf{u}$ into [Eq. 34.2.3](#eq_mdl-nabla_use), divide
by $h$, and let $h \to 0$. The $o(\\|h\mathbf{u}\\|)$ remainder vanishes,
leaving

$$
\lim\_{h \to 0} \frac{\ell(\mathbf{w} + h\mathbf{u}) - \ell(\mathbf{w})}{h} = \mathbf{u} \cdot \nabla\_{\mathbf{w}} \ell(\mathbf{w}).
$$

<p align="right">(34.2.4)</p>

<a id="eq_mdl-directional-derivative" name="eq_mdl-directional-derivative"></a>

The limit on the left is the *directional derivative* of $\ell$ along
$\mathbf{u}$; the right side says it is simply the projection of the gradient
onto $\mathbf{u}$. A single vector therefore encodes the slope in every
possible direction at once.

Three directions for our running example at $(0, \log 2)$ illustrate the full
range of behavior. Along the diagonal $\mathbf{u} = (1, 1)/\sqrt{2}$, the
slope is $(\tfrac13 + \tfrac23)/\sqrt{2} = 1/\sqrt{2} \approx 0.707$. In
fact, this slope is the same at *every* point, because
$f(x+t, y+t) = \log\bigl(e^t(e^x+e^y)\bigr) = f(x, y) + t$: moving a distance
$\sqrt{2}\\,t$ along the diagonal always raises $f$ by $t$. Pointing directly
against the gradient, along $\mathbf{u} = -(1, 2)/\sqrt{5}$, gives the slope
$-(\tfrac13 + \tfrac43)/\sqrt{5} = -\sqrt{5}/3 \approx -0.745$. Finally,
along $\mathbf{u} = (2, -1)/\sqrt{5}$, the slope is
$(\tfrac23 - \tfrac23)/\sqrt{5} = 0$, so to first order $f$ does not change
at all in that direction.

### The Geometry of Gradients <a id="the-geometry-of-gradients" name="the-geometry-of-gradients"></a>

#### Steepest Descent <a id="subsec_mdl-steepest-descent" name="subsec_mdl-steepest-descent"></a>

Gradient descent ([Section 2.1](07_chapter_linear-regression-01-linear-regression.md#sec_linear_regression)) nudges the parameters a
short distance in the direction along which the loss drops fastest. By
[Eq. 34.2.4](#eq_mdl-directional-derivative), we are looking for the unit vector
$\mathbf{v}$ whose projection $\mathbf{v}\cdot\nabla\ell$ is as negative as
possible. [Section 1.4](06_chapter_preliminaries-02-calculus.md#sec_calculus) identified this direction from the cosine of
the angle between $\mathbf{v}$ and the gradient; the Cauchy–Schwarz inequality
gives an even cleaner proof and confirms that the direction is unique.

**Proposition (steepest ascent and descent).** *At any point where
$\nabla \ell \neq \mathbf{0}$, among all unit vectors $\mathbf{v}$, the
directional derivative $\mathbf{v}\cdot\nabla \ell$ is maximized by
$\mathbf{v} = \nabla\ell/\\|\nabla\ell\\|$ and minimized by
$\mathbf{v} = -\nabla\ell/\\|\nabla\ell\\|$. Thus $+\nabla \ell$ is the
direction of steepest ascent and $-\nabla \ell$ is the direction of steepest
descent.*

**Proof.** The Cauchy–Schwarz inequality
([Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops)) states that
$|\mathbf{v}\cdot\mathbf{g}| \le \\|\mathbf{v}\\|\\|\mathbf{g}\\|$, with equality
if and only if $\mathbf{v}$ and $\mathbf{g}$ are collinear. For a unit vector
$\mathbf{v}$ and $\mathbf{g} = \nabla \ell$, this reads

$$
-\\|\nabla \ell\\| \\;\le\\; \mathbf{v}\cdot\nabla \ell \\;\le\\; \\|\nabla \ell\\|.
$$

Each bound is attained uniquely by a unit vector collinear with $\nabla \ell$:
the upper bound by $\mathbf{v} = \nabla \ell/\\|\nabla \ell\\|$ and the lower
bound by $\mathbf{v} = -\nabla \ell/\\|\nabla \ell\\|$. $\blacksquare$

In our running example at $(0, \log 2)$, the steepest descent direction is
$-(1, 2)/\sqrt{5}$, with slope $-\\|\nabla f\\| = -\sqrt{5}/3 \approx -0.745$,
the most negative of the three slopes we computed a moment ago. Taking a step
along $-\nabla\_{\mathbf{w}} \ell$ gives the familiar gradient-descent update

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta\\,\nabla\_{\mathbf{w}} \ell(\mathbf{w}).
$$

Notice that the update does not normalize the gradient. Its step length is
$\eta\\|\nabla\ell\\|$, which naturally shrinks as the gradient gets smaller
near a minimum.

It is easy to overlook that "unit" in the proposition means unit *Euclidean*
length, and that this is a modeling choice rather than a law of nature. If we
instead constrain each coordinate of the step to have magnitude at most one,
the steepest descent step becomes $-\mathrm{sign}(\nabla \ell)$ applied
coordinate by coordinate. At $(0, \log 2)$, that step is $(-1, -1)$, with
slope $-(\tfrac13 + \tfrac23) = -1$. Adaptive optimizers like Adam, which
divide each coordinate of the update by a running estimate of its scale
([Chapter 9](15_chapter_optimization.md#chap_optimization)), behave much more like this sign step than like
Euclidean steepest descent. Exercise
[Steepest descent in other norms](32_chapter_mdl-optimization-01-notation.md#ex_mdl-gradient-based-optimization-steepest-other-norms) explores
steepest descent under other norms.

#### Gradients and Level Sets <a id="gradients-and-level-sets" name="gradients-and-level-sets"></a>

We can also read the gradient directly off a contour map, without talking
about steps at all. A *level set* of $\ell$ is the collection of all points
where $\ell$ takes a fixed value $c$. Because moving along a level set keeps
$\ell$ constant, the directional derivative along any tangent direction should
vanish.

**Proposition (gradients are normal to level sets).** *Let $\ell$ be
differentiable at $\mathbf{x}$. Then $\nabla \ell(\mathbf{x})$ is orthogonal
to every direction tangent at $\mathbf{x}$ to the level set
$\\{\mathbf{x}' : \ell(\mathbf{x}') = c\\}$ passing through $\mathbf{x}$.*

**Proof.** A vector $\mathbf{v}$ is *tangent* to the level set at $\mathbf{x}$
if $\mathbf{v} = \boldsymbol{\gamma}'(0)$ for some differentiable curve
$\boldsymbol{\gamma}(t)$ lying inside the level set with
$\boldsymbol{\gamma}(0) = \mathbf{x}$. Along such a curve,
$\ell(\boldsymbol{\gamma}(t)) = c$ for all $t$, so the derivative of
$t \mapsto \ell(\boldsymbol{\gamma}(t))$ at $t = 0$ must be zero. To first
order, $\boldsymbol{\gamma}(t) = \mathbf{x} + t\mathbf{v} + o(t)$, so
[Eq. 34.2.3](#eq_mdl-nabla_use) tells us that this derivative equals
$\mathbf{v}\cdot\nabla \ell(\mathbf{x})$. Hence
$\mathbf{v}\cdot\nabla \ell(\mathbf{x}) = 0$. $\blacksquare$

Let us check this on our running example. The level set of $f$ passing through
$(0, \log 2)$ is the curve $e^x + e^y = 3$. Differentiating along it gives
$e^x\\,dx + e^y\\,dy = 0$, so the tangent direction at $(0, \log 2)$ is
$(e^y, -e^x) = (2, -1)$. Taking the dot product with the gradient confirms
$(2, -1)\cdot(\tfrac13, \tfrac23) = 0$, the direction of zero slope we found
earlier.

On a contour map, the gradient therefore crosses every contour at a right
angle and points toward higher values. Moreover, if neighboring contours
differ by $\Delta c$ and sit a distance $d$ apart, the slope across them is
roughly $\Delta c/d$, so the gradient is longest wherever the contours are
packed most tightly (Figure: Contours of a loss $\ell$ (gray) with $\nabla \ell$ at several points).

![Contours of a loss $\ell$ (gray) with $\nabla \ell$ at several points. Each gradient is normal to its contour, points toward larger values, and is longest where the contours are packed most tightly.](img/mdl-cal-gradient-field.svg)

<a id="fig_mdl-cal-gradient-field" name="fig_mdl-cal-gradient-field"></a>

#### Tangent Planes <a id="tangent-planes" name="tangent-planes"></a>

If we drop the error term from the linear approximation
[Eq. 34.2.3](#eq_mdl-nabla_use) and write the predicted height as $z$, we obtain the
*tangent plane* to the graph of $f$ at $\mathbf{x}\_0$,

$$
z = f(\mathbf{x}\_0) + \nabla f(\mathbf{x}\_0)\cdot(\mathbf{x}-\mathbf{x}\_0).
$$

<p align="right">(34.2.5)</p>

<a id="eq_mdl-tangent_plane" name="eq_mdl-tangent_plane"></a>

For our running example at $(0, \log 2)$, this plane is
$z = \log 3 + \tfrac13 x + \tfrac23 (y - \log 2)$. Rewriting
[Eq. 34.2.5](#eq_mdl-tangent_plane) as
$\nabla f(\mathbf{x}\_0)\cdot(\mathbf{x}-\mathbf{x}\_0) - (z - f(\mathbf{x}\_0)) = 0$
shows immediately that the vector $[\nabla f(\mathbf{x}\_0), -1]^\top$ is
normal to the tangent plane in $(\mathbf{x}, z)$-space. Dropping its height
coordinate leaves $\nabla f(\mathbf{x}\_0)$, which is the normal to the level
curve in the base plane (Figure: A surface $z = f(\mathbf{x})$ (blue) with its tangent plane at a…).

![A surface $z = f(\mathbf{x})$ (blue) with its tangent plane at a point (orange). The vector $[-\nabla f, 1]$, the negative of $[\nabla f, -1]$, is normal to the plane (black arrow). Dropping the height coordinate leaves a multiple of $\nabla f$, which on the base plane (orange arrow) is normal to the level curve through the point (black).](img/mdl-cal-tangent-plane.svg)

<a id="fig_mdl-tangent-plane" name="fig_mdl-tangent-plane"></a>

#### Critical Points <a id="critical-points" name="critical-points"></a>

Deep learning losses are far too complicated to minimize in closed form, yet
the linear model still gives a necessary condition that every minimum must
obey, and gradient descent comes to rest right where this condition holds.
Throughout this discussion, suppose $f$ is defined on all of $\mathbb{R}^n$
and differentiable at $\mathbf{x}\_0$.

If $\nabla f(\mathbf{x}\_0) \neq \mathbf{0}$, we can step against it by setting
$\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x}\_0)$ with $\eta \gt  0$. By
[Eq. 34.2.3](#eq_mdl-nabla_use), the resulting change in $f$ is
$-\eta\\|\nabla f(\mathbf{x}\_0)\\|^2 + o(\eta)$, which is strictly negative for
every sufficiently small $\eta$. Thus $\mathbf{x}\_0$ cannot be a local
minimum; repeating the argument with $+\eta$ shows it cannot be a local
maximum either. Therefore, **at any local minimum or maximum,
$\nabla f(\mathbf{x}\_0) = \mathbf{0}$.** Points where the gradient vanishes
are called *critical points*. This first-order condition is necessary, not
sufficient, and the next example shows what else we need to be sure we have
found a global extremum.

Consider $\psi(x, y) = x e^{-x^2-y^2}$, a surface with a positive hill for
$x \gt  0$ and a matching negative pit for $x \lt  0$. Its partial derivatives are

$$
\frac{\partial \psi}{\partial x} = (1 - 2x^2)\\,e^{-x^2-y^2}, \qquad
\frac{\partial \psi}{\partial y} = -2xy\\,e^{-x^2-y^2}.
$$

Setting the second partial to zero forces either $x = 0$ or $y = 0$. Since
$x = 0$ makes the first partial equal to $e^{-y^2} \neq 0$, we must have
$y = 0$, and then $1 - 2x^2 = 0$ gives $x = \pm 1/\sqrt{2}$. The two critical
points have values
$\psi(\mp 1/\sqrt{2}, 0) = \mp e^{-1/2}/\sqrt{2} \approx \mp 0.4289$.

To conclude that $(-1/\sqrt{2}, 0)$ is the *global* minimum, however, we also
need to know that a global minimum exists at all. Outside the disc of radius
$R = 2$, the exponential decay forces $|\psi| \le R e^{-R^2} \lt  0.04$, whereas
inside the disc $\psi(-1/\sqrt{2}, 0) \approx -0.43$. Because $\psi$ is
continuous, it attains its minimum on the closed disc; since that minimum is
below $-0.04$, it cannot lie on the boundary and must be a global minimum of
$\psi$ on all of $\mathbb{R}^2$, hence a critical point. Comparing our two
candidates identifies $(-1/\sqrt{2}, 0)$ as the global minimum, and the same
argument identifies $(+1/\sqrt{2}, 0)$ as the global maximum. Skip the
existence check and the logic breaks down: $x^3$ has a single critical point
yet no minimum anywhere.

Notice also what first-order information cannot do: both the minimum and the
maximum have zero gradient, so the gradient alone cannot tell them apart. For
that, we turn to second derivatives ([The Second-Derivative Test](#subsec_mdl-second-derivative-test)).

### The Hessian <a id="the-hessian" name="the-hessian"></a>

#### Symmetry of the Hessian <a id="subsec_mdl-hessian-symmetry" name="subsec_mdl-hessian-symmetry"></a>

The linear model captures only first-order behavior. Whether a critical point
is a minimum, a maximum, or neither depends on how the surface curves away
from its tangent plane, and curvature is measured by second derivatives. A
function of $n$ variables has $n^2$ second partial derivatives,

$$
\frac{\partial^2 f}{\partial x\_i \partial x\_j} = \frac{\partial}{\partial x\_i}\left(\frac{\partial f}{\partial x\_j}\right),
$$

which we collect into the *Hessian* matrix

$$\mathbf{H}\_f(\mathbf{x}) = \begin{bmatrix} \frac{\partial^2 f}{\partial x\_1 \partial x\_1} & \cdots & \frac{\partial^2 f}{\partial x\_1 \partial x\_n} \\\\ \vdots & \ddots & \vdots \\\\ \frac{\partial^2 f}{\partial x\_n \partial x\_1} & \cdots & \frac{\partial^2 f}{\partial x\_n \partial x\_n} \\\\ \end{bmatrix}.$$

<p align="right">(34.2.6)</p>

<a id="eq_mdl-hess_def" name="eq_mdl-hess_def"></a>

Entry $(i, j)$ measures how fast the $j$-th slope changes as we move along
coordinate $x\_i$. The Hessian is also written $\nabla^2 f$, and when the
function and point are clear from context we simply write $\mathbf{H}$.

For log-sum-exp, let us write $(x\_1, x\_2) = (x, y)$ and differentiate the
softmax entries $p\_i = e^{x\_i}/(e^{x\_1}+e^{x\_2})$ once more. Applying the
quotient rule gives $\partial p\_i/\partial x\_j = p\_i\delta\_{ij} - p\_ip\_j$,
where $\delta\_{ij}$ is $1$ when $i = j$ and $0$ otherwise. In matrix form,

$$
\begin{aligned}
\mathbf{H}\_f &= \mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top, \\
\mathbf{H}\_f(0, \log 2) &= \begin{bmatrix} \tfrac13 - \tfrac19 & -\tfrac29 \\\\ -\tfrac29 & \tfrac23 - \tfrac49 \end{bmatrix} = \frac{2}{9}\begin{bmatrix} 1 & -1 \\\\ -1 & 1 \end{bmatrix}.
\end{aligned}
$$

<p align="right">(34.2.7)</p>

<a id="eq_mdl-lse-hessian" name="eq_mdl-lse-hessian"></a>

This $2 \times 2$ matrix has eigenvalue $0$ along $(1, 1)$ and eigenvalue
$\tfrac49$ along $(1, -1)$. The zero eigenvalue matches what we already saw:
along the diagonal $(1, 1)$, $f(x+t, y+t) = f(x, y) + t$ is completely linear
and has no curvature at all. We will meet this positive semidefinite, singular
Hessian again in the second-derivative test.

The $n^2$ entries of a Hessian are not independent. Whenever $f$ is twice
continuously differentiable, the order of differentiation does not matter and
the Hessian is symmetric, a classical result known as the Clairaut–Schwarz
theorem (Rudin, 1976). That symmetry is crucial: it guarantees real
eigenvalues and orthogonal eigenvectors via the spectral theorem
([Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions)), which makes the second-derivative
test possible.

**Proposition (symmetry of the Hessian; Clairaut–Schwarz).** *Suppose the first
partial derivatives of $f$ and the mixed partials
$\frac{\partial^2 f}{\partial x\_i \partial x\_j}$ and
$\frac{\partial^2 f}{\partial x\_j \partial x\_i}$ exist near $\mathbf{x}$, and
suppose the mixed partials are continuous at $\mathbf{x}$. Then*

$$
\frac{\partial^2 f}{\partial x\_i \partial x\_j}(\mathbf{x}) = \frac{\partial^2 f}{\partial x\_j \partial x\_i}(\mathbf{x}).
$$

*When this holds for all $i, j$, the Hessian is symmetric:
$\mathbf{H}\_f = \mathbf{H}\_f^\top$.*

**Proof.** The idea is to realize both mixed partials as limits of the *same*
quantity, the symmetric second difference

$$
\Delta\_h = \frac{f(\mathbf{x}+h\mathbf{e}\_i+h\mathbf{e}\_j) - f(\mathbf{x}+h\mathbf{e}\_i) - f(\mathbf{x}+h\mathbf{e}\_j) + f(\mathbf{x})}{h^2},
$$

<p align="right">(34.2.8)</p>

<a id="eq_mdl-second-difference" name="eq_mdl-second-difference"></a>

which is visibly unchanged if we swap $i$ and $j$. Our task is to express
$\Delta\_h$ as a mixed partial evaluated at a nearby point. Define the
one-variable function
$\varphi(t) = f(\mathbf{x}+t\mathbf{e}\_i+h\mathbf{e}\_j) - f(\mathbf{x}+t\mathbf{e}\_i)$,
so that $h^2\Delta\_h = \varphi(h)-\varphi(0)$. Applying the mean value theorem
([The Mean Value Theorem](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-mvt)) twice, first to $\varphi$ and then along $x\_j$ to the
difference of first partials inside $\varphi'$, gives numbers $\tau$ and
$\sigma$ between $0$ and $h$ such that

$$
\begin{aligned}
\varphi(h)-\varphi(0) &= h\\,\varphi'(\tau)
= h\Bigl[\frac{\partial f}{\partial x\_i}(\mathbf{x}+\tau\mathbf{e}\_i+h\mathbf{e}\_j) - \frac{\partial f}{\partial x\_i}(\mathbf{x}+\tau\mathbf{e}\_i)\Bigr] \\
&= h^2\\,\frac{\partial^2 f}{\partial x\_j \partial x\_i}(\mathbf{x}+\tau\mathbf{e}\_i+\sigma\mathbf{e}\_j).
\end{aligned}
$$

Thus
$\Delta\_h = \frac{\partial^2 f}{\partial x\_j \partial x\_i}(\boldsymbol{\xi}\_h)$
at a point $\boldsymbol{\xi}\_h$ inside the square with corners $\mathbf{x}$
and $\mathbf{x} + h\mathbf{e}\_i + h\mathbf{e}\_j$, at distance at most
$\sqrt{2}\\,|h|$ from $\mathbf{x}$. Swapping the roles of $i$ and $j$ leaves
$\Delta\_h$ unchanged and yields
$\Delta\_h = \frac{\partial^2 f}{\partial x\_i \partial x\_j}(\boldsymbol{\xi}'\_h)$
at another point of the same square. Letting $h \to 0$, continuity of the
mixed partials at $\mathbf{x}$ sends the two expressions to the two mixed
partials at $\mathbf{x}$. Because they agree for every $h$, their limits must
agree as well. $\blacksquare$

The continuity hypothesis is strictly needed: there exist functions
whose mixed partials exist everywhere yet fail to be continuous at the
origin, where they disagree.

#### The Second-Order Taylor Approximation <a id="subsec_mdl-second-order-taylor" name="subsec_mdl-second-order-taylor"></a>

Just as the gradient supplies the best linear approximation to $f$, the
Hessian supplies the best *quadratic* approximation. To see where the
coefficients come from, it helps to read them off an exact quadratic first.
Take
$f(x\_1, x\_2) = a + b\_1x\_1 + b\_2x\_2 + c\_{11}x\_1^{2} + c\_{12}x\_1x\_2 + c\_{22}x\_2^{2}$.
Evaluating its value, gradient, and Hessian [Eq. 34.2.6](#eq_mdl-hess_def) at the
origin gives

$$
f(0,0) = a, \qquad
\nabla f (0,0) = \begin{bmatrix}b\_1 \\\\ b\_2\end{bmatrix}, \qquad
\mathbf{H}\_f (0,0) = \begin{bmatrix}2 c\_{11} & c\_{12} \\\\ c\_{12} & 2c\_{22}\end{bmatrix},
$$

and assembling these pieces recovers the polynomial exactly:
$f(\mathbf{x}) = f(\mathbf{0}) + \nabla f(\mathbf{0}) \cdot \mathbf{x} + \tfrac12\mathbf{x}^\top \mathbf{H}\_f(\mathbf{0})\\, \mathbf{x}$.
The factor of $\tfrac12$ simply cancels the factor of $2$ produced when we
differentiate a square.

For a general function $f$, this quadratic is no longer exact, but restricting
$f$ to a line segment shows how accurate it is. Suppose $f$ is twice
continuously differentiable near the segment connecting $\mathbf{x}\_0$ to
$\mathbf{x}$. Write the displacement as
$\boldsymbol{\delta} = \mathbf{x} - \mathbf{x}\_0$, and consider the
single-variable slice $\varphi(t) = f(\mathbf{x}\_0 + t\boldsymbol{\delta})$.
By the linear model [Eq. 34.2.3](#eq_mdl-nabla_use), its first derivative is
$\varphi'(t) = \sum\_i \frac{\partial f}{\partial x\_i}(\mathbf{x}\_0 + t\boldsymbol{\delta})\\,\delta\_i$.
Because each partial derivative in this sum is itself differentiable, applying
the same step once more gives the second derivative:
$\varphi''(t) = \sum\_{i,j} \delta\_j\frac{\partial^2 f}{\partial x\_j\partial x\_i}(\mathbf{x}\_0 + t\boldsymbol{\delta})\\,\delta\_i = \boldsymbol{\delta}^\top \mathbf{H}\_f(\mathbf{x}\_0 + t\boldsymbol{\delta})\\,\boldsymbol{\delta}$.

Now apply the one-variable Taylor theorem with Lagrange remainder
([The Taylor Polynomial](31_chapter_mdl-calculus-01-single-variable-calculus.md#subsec_mdl-taylor-series)) of degree one to $\varphi$ between $0$ and $1$: there
is some $\tau \in (0, 1)$ such that
$\varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(\tau)$. Translating
back to $f$ gives

$$
f(\mathbf{x}) = f(\mathbf{x}\_0) + \nabla f(\mathbf{x}\_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top \mathbf{H}\_f(\boldsymbol{\xi})\\,\boldsymbol{\delta}, \qquad \boldsymbol{\xi} = \mathbf{x}\_0 + \tau\boldsymbol{\delta}.
$$

This identity is exact, at the cost of evaluating the Hessian at an unknown
intermediate point $\boldsymbol{\xi}$ on the segment rather than at
$\mathbf{x}\_0$. Because the second partials are continuous, replacing
$\mathbf{H}\_f(\boldsymbol{\xi})$ by $\mathbf{H}\_f(\mathbf{x}\_0)$ changes the
quadratic term by at most
$\tfrac12\\|\mathbf{H}\_f(\boldsymbol{\xi}) - \mathbf{H}\_f(\mathbf{x}\_0)\\|\\,\\|\boldsymbol{\delta}\\|^2 = o(\\|\boldsymbol{\delta}\\|^2)$.
That yields the *second-order Taylor approximation*:

$$
\begin{aligned}
f(\mathbf{x}) &= f(\mathbf{x}\_0) + \nabla f (\mathbf{x}\_0) \cdot (\mathbf{x}-\mathbf{x}\_0) \\
&\quad + \frac{1}{2}(\mathbf{x}-\mathbf{x}\_0)^\top \mathbf{H}\_f (\mathbf{x}\_0) (\mathbf{x}-\mathbf{x}\_0) + o(\\|\mathbf{x}-\mathbf{x}\_0\\|^2).
\end{aligned}
$$

<p align="right">(34.2.9)</p>

<a id="eq_mdl-second_taylor" name="eq_mdl-second_taylor"></a>

This quadratic model misses $f$ only by an error that vanishes faster than the
squared step size, and it is the unique quadratic with that property. Whenever
$f$ has three continuous derivatives, the error is of third order in the step.

Along any single direction $\mathbf{v}$, a step $t\mathbf{v}$ produces a
quadratic term of $\tfrac{t^2}{2}\mathbf{v}^\top\mathbf{H}\mathbf{v}$. The
number
$\mathbf{v}^\top\mathbf{H}\mathbf{v} = \tfrac{d^2}{dt^2}f(\mathbf{x}\_0 + t\mathbf{v})\big|\_{t=0}$
is the *second directional derivative*: it measures the curvature of the slice
of $f$ along $\mathbf{v}$.

We can now explain the gap left by the linear model in our first code cell.
For the step $\boldsymbol{\epsilon} = (0.01, -0.03)$ from $(0, \log 2)$, the
Hessian [Eq. 34.2.7](#eq_mdl-lse-hessian) predicts a second-order correction of
$\tfrac12\boldsymbol{\epsilon}^\top\mathbf{H}\boldsymbol{\epsilon} = \tfrac19(\epsilon\_1 - \epsilon\_2)^2 = \tfrac19 (0.04)^2 \approx 1.78 \times 10^{-4}$,
which closely matches the measured gap of $1.786 \times 10^{-4}$. Let us
verify both the eigenvalues of $\mathbf{H}$ and the predicted gaps in code.

<a id="mdl-multivariable-calculus-the-second-order-taylor-approximation-1" name="mdl-multivariable-calculus-the-second-order-taylor-approximation-1"></a>

```python
p = grad_lse(xy0)                # the softmax at (0, log 2)
H = np.diag(p) - np.outer(p, p)  # Hessian of log-sum-exp
print('9 H =', (9 * H).round(6).tolist())
print('eigenvalues:', np.linalg.eigvalsh(H).round(6) + 0.0)  # no '-0.'
for scale in [1, 0.1]:
    eps = scale * np.array([0.01, -0.03])
    print(f'|eps| {np.linalg.norm(eps):.1e}: '
          f'predicted gap {0.5 * eps @ H @ eps:.4e}')
```

Both the matrix and its eigenvalues, $0$ and $\tfrac49$, match
[Eq. 34.2.7](#eq_mdl-lse-hessian). The predicted gaps of $1.7778 \times 10^{-4}$
and $1.7778 \times 10^{-6}$ agree with the measured $1.786 \times 10^{-4}$
and $1.779 \times 10^{-6}$ to two or three significant digits. The tiny
leftover of about $10^{-6}$ in the first gap comes from the third-order term,
and when the step shrinks by a factor of ten, that leftover drops by roughly a
thousandfold, disappearing below the printed digits.

In the log-sum-exp example, one direction was completely flat. Let us look at
a function that bends in both directions: $\psi(x, y) = xe^{-x^2-y^2}$ at the
base point $\mathbf{x}\_0 = (-1, 0)$. From the partial derivatives we computed
earlier, $\psi(-1, 0) = -e^{-1}$ and $\nabla \psi(-1, 0) = (-e^{-1}, 0)$, and
differentiating once more gives $\mathbf{H}\_\psi(-1, 0) = 2e^{-1}\mathbf{I}$.
Substituting these into [Eq. 34.2.9](#eq_mdl-second_taylor) yields the quadratic
model $q(x, y) = e^{-1}\bigl(-1 - (x+1) + (x+1)^2 + y^2\bigr)$. As
Figure: The surface $z = xe^{-x^2-y^2}$ (blue) and its second-order Taylor… shows, the surface and its quadratic
approximation are nearly indistinguishable near $(-1, 0)$ before pulling apart
farther away.

![The surface $z = xe^{-x^2-y^2}$ (blue) and its second-order Taylor quadratic at the base point $(-1, 0)$ (orange). The two agree in value, slope, and curvature there, so they are nearly indistinguishable near the base point and separate farther out.](img/mdl-cal-taylor-quadratic.svg)

<a id="fig_mdl-taylor-quadratic" name="fig_mdl-taylor-quadratic"></a>

If the error of this quadratic model is indeed third order, doubling the step
size should multiply the gap by about eight. The next cell evaluates $\psi$
and $q$ at steps of $d$ in each coordinate from $(-1, 0)$ to check.

<a id="multivariable-calculus-hessians" name="multivariable-calculus-hessians"></a>

```python
def psi(x, y):
    return x * np.exp(-x**2 - y**2)

def quad(x, y):  # second-order Taylor model of psi at (-1, 0)
    return np.exp(-1) * (-1 - (x + 1) + (x + 1)**2 + y**2)

for d in [0.0, 0.05, 0.1, 0.3]:  # step d in each coordinate from (-1, 0)
    x, y = -1 + d, d
    print(f'step {d:.2f}: psi = {psi(x, y):.6f}, quadratic = {quad(x, y):.6f}, '
          f'gap = {abs(psi(x, y) - quad(x, y)):.6f}')
```

As expected, the gap vanishes at the base point, and doubling the step from
$0.05$ to $0.1$ multiplies it by just under eight (from $0.000119$ to
$0.000921$), matching a third-order remainder. Fitting this local quadratic
and jumping directly to *its* minimum at each step is Newton's method, which
[Newton's Method](31_chapter_mdl-calculus-01-single-variable-calculus.md#subsec_mdl-newton) introduced in one variable and
[Second-Order Steps and Newton's Method](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_gd-newton) develops as a multivariable optimizer.

#### The Second-Derivative Test <a id="subsec_mdl-second-derivative-test" name="subsec_mdl-second-derivative-test"></a>

At a critical point $\mathbf{x}\_0$, the linear term in
[Eq. 34.2.9](#eq_mdl-second_taylor) disappears. Near $\mathbf{x}\_0$, the function
therefore behaves like its quadratic term up to an error of
$o(\\|\mathbf{x} - \mathbf{x}\_0\\|^2)$, so whether $f$ rises or falls as we
move away in a direction $\mathbf{v}$ is governed by the sign of
$\mathbf{v}^\top\mathbf{H}\mathbf{v}$, provided that curvature is nonzero.

The eigenvalues of $\mathbf{H}$ organize these signs cleanly. Because
$\mathbf{H}$ is symmetric, the spectral theorem
([Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions)) guarantees an orthonormal basis of
eigenvectors $\mathbf{q}\_i$ with real eigenvalues $\lambda\_i$. Expanded in
this basis, the quadratic form becomes a simple weighted sum of squares:

$$
\mathbf{v}^\top \mathbf{H}\mathbf{v} = \sum\_{i=1}^n \lambda\_i \\,(\mathbf{q}\_i^\top \mathbf{v})^2.
$$

<p align="right">(34.2.10)</p>

<a id="eq_mdl-quadform-eig" name="eq_mdl-quadform-eig"></a>

From this formula we can read the local geometry at a glance. If every
$\lambda\_i \gt  0$, the curvature is strictly positive in every direction and is
at least $\lambda\_{\min}\\|\mathbf{v}\\|^2$. If the eigenvalues have mixed
signs, the surface bends upward along some eigenvectors and downward along
others.

**Proposition (second-order conditions).** *Let $f$ be twice continuously
differentiable near a critical point $\mathbf{x}\_0$, and write
$\mathbf{H} = \mathbf{H}\_f(\mathbf{x}\_0)$.*

1. *If $\mathbf{x}\_0$ is a local minimum, then $\mathbf{H} \succeq 0$ (all
   eigenvalues are $\ge 0$).*
2. *If $\mathbf{H} \succ 0$ (all eigenvalues are $\gt  0$), then $\mathbf{x}\_0$
   is a strict local minimum.*
3. *If $\mathbf{H}$ has eigenvalues of both signs, then $\mathbf{x}\_0$ is
   neither a local minimum nor a local maximum, regardless of any zero
   eigenvalues: it is a saddle point.*

*The corresponding statements for maxima follow by applying the proposition to
$-f$. When $\mathbf{H}$ is singular and semidefinite, neither case 2 nor case
3 applies, and the second-derivative test is inconclusive.*

**Proof.** (1) Suppose instead that $\mathbf{v}^\top\mathbf{H}\mathbf{v} \lt  0$
for some direction $\mathbf{v}$. The one-variable slice
$\varphi(t) = f(\mathbf{x}\_0 + t\mathbf{v})$ has
$\varphi'(0) = \nabla f(\mathbf{x}\_0)\cdot\mathbf{v} = 0$ and
$\varphi''(0) = \mathbf{v}^\top\mathbf{H}\mathbf{v} \lt  0$. By the
single-variable second-derivative test, $\varphi$ has a strict local maximum
at $t = 0$, so $f$ takes values strictly below $f(\mathbf{x}\_0)$ arbitrarily
close to $\mathbf{x}\_0$, contradicting the assumption that $\mathbf{x}\_0$ is a
local minimum.

(2) This is the step that requires care, because we must control the remainder
uniformly in all directions at once. Using the exact Taylor identity with
$\nabla f(\mathbf{x}\_0) = \mathbf{0}$, we have
$f(\mathbf{x}\_0 + \boldsymbol{\delta}) - f(\mathbf{x}\_0) = \tfrac12 \boldsymbol{\delta}^\top\mathbf{H}\_f(\boldsymbol{\xi})\boldsymbol{\delta}$
for some $\boldsymbol{\xi}$ on the segment from $\mathbf{x}\_0$ to
$\mathbf{x}\_0 + \boldsymbol{\delta}$. Split the Hessian as
$\mathbf{H}\_f(\boldsymbol{\xi}) = \mathbf{H} + \bigl(\mathbf{H}\_f(\boldsymbol{\xi}) - \mathbf{H}\bigr)$.
By [Eq. 34.2.10](#eq_mdl-quadform-eig), the leading term satisfies
$\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta} \ge \lambda\_{\min}\\|\boldsymbol{\delta}\\|^2$.
By continuity of the second partials,
$\\|\mathbf{H}\_f(\boldsymbol{\xi}) - \mathbf{H}\\| \le \tfrac12\lambda\_{\min}$
for all sufficiently small $\boldsymbol{\delta}$. Combining the two bounds
gives
$f(\mathbf{x}\_0 + \boldsymbol{\delta}) - f(\mathbf{x}\_0) \ge \tfrac12\bigl(\lambda\_{\min} - \tfrac12\lambda\_{\min}\bigr)\\|\boldsymbol{\delta}\\|^2 = \tfrac14\lambda\_{\min}\\|\boldsymbol{\delta}\\|^2 \gt  0$
for every sufficiently small $\boldsymbol{\delta} \neq \mathbf{0}$.

(3) Along an eigenvector with $\lambda \gt  0$, the slice $\varphi$ satisfies
$\varphi'(0) = 0$ and $\varphi''(0) = \lambda \gt  0$, so $f$ takes strictly
larger values than $f(\mathbf{x}\_0)$ arbitrarily close to $\mathbf{x}\_0$. Along
an eigenvector with $\lambda \lt  0$, it takes strictly smaller values.
$\blacksquare$

Of the three statements, the second is the one to remember, and the only one
whose proof takes real work. Notice also that the inconclusive case is not
just a theoretical footnote: along a zero eigenvector the quadratic model is
completely flat, leaving higher-order terms in charge. For example,
$x^2 + y^4$ and $x^2 - y^4$ share the same Hessian
$\mathrm{diag}(2, 0)$ at the origin, yet the first has a strict minimum
there while the second has a saddle (Exercise
[Flat directions](#ex_mdl-multivariable-calculus-flat) pushes this phenomenon even
further). Figure: Contours of the quadratic model… illustrates all four
cases on the quadratic models from our running examples.

![Contours of the quadratic model $\tfrac12\mathbf{v}^\top\mathbf{H}\mathbf{v}$ (gray), its eigenvector directions with their eigenvalues (dashed), and descent arrows $-\mathbf{H}\mathbf{v}$ (red). (a) $\mathbf{H}\succ 0$: a minimum, every descent arrow points in. (b) $\mathbf{H}\prec 0$: a maximum. (c) Indefinite: a saddle; descent flows in along one eigenvector and out along the other. (d) Singular and semidefinite: the quadratic model is flat along the zero eigenvector, and second order is inconclusive.](img/mdl-cal-second-derivative-test.svg)

<a id="fig_mdl-cal-second-derivative-test" name="fig_mdl-cal-second-derivative-test"></a>

In Figure: Contours of the quadratic model…, panel (a) shows the Hessian
of $\psi$ at $(-1/\sqrt{2}, 0)$, which equals
$e^{-1/2}\mathrm{diag}(2\sqrt{2}, \sqrt{2})$, while panel (b) shows its
negative at $(+1/\sqrt{2}, 0)$. Panel (c) shows the origin of
$x^4 + y^4 - 4xy$, whose Hessian is
$\left(\begin{smallmatrix} 0 & -4 \\\\ -4 & 0 \end{smallmatrix}\right)$. Panel
(d) reuses the log-sum-exp Hessian [Eq. 34.2.7](#eq_mdl-lse-hessian) purely as an
example matrix: log-sum-exp itself has no critical point, because its
gradient, the softmax, never vanishes.

What happens when we implement the second-derivative test numerically and run
it on a flat direction? A Hessian built from finite differences almost never
produces an exact zero eigenvalue, so we must choose a tolerance below which
an eigenvalue is treated as zero. In the next cell, the centered mixed
difference `fxy` is the second difference [Eq. 34.2.8](#eq_mdl-second-difference)
with step $2h$ anchored at $(x-h, y-h)$.

<a id="mdl-multivariable-calculus-the-second-derivative-test" name="mdl-multivariable-calculus-the-second-derivative-test"></a>

```python
def hessian(f, x, y, h=1e-4):  # 2x2 Hessian from second differences
    fxx = (f(x + h, y) - 2 * f(x, y) + f(x - h, y)) / h**2
    fyy = (f(x, y + h) - 2 * f(x, y) + f(x, y - h)) / h**2
    fxy = (f(x + h, y + h) - f(x + h, y - h)
           - f(x - h, y + h) + f(x - h, y - h)) / (4 * h**2)
    return np.array([[fxx, fxy], [fxy, fyy]])

def classify(lo, hi, tol=1e-6):  # from the smallest, largest eigenvalue
    if lo > tol:
        return 'minimum'
    if hi < -tol:
        return 'maximum'
    if lo < -tol < tol < hi:
        return 'saddle'
    return 'inconclusive'

quartic = lambda x, y: x**4 + y**4 - 4 * x * y
trough = lambda x, y: x**2 + y**4
for fn, x0 in [(psi, -1 / np.sqrt(2)), (psi, 1 / np.sqrt(2)),
               (quartic, 0.0), (trough, 0.0)]:
    lo, hi = np.linalg.eigvalsh(hessian(fn, x0, 0.0))
    print(f'({x0:+.4f}, 0): eigenvalues {lo:+.3f}, {hi:+.3f} '
          f'-> {classify(lo, hi)}')
```

At $(-1/\sqrt{2}, 0)$, the eigenvalues come out to $0.858$ and $1.716$
(matching $\sqrt{2}e^{-1/2}$ and $2\sqrt{2}e^{-1/2}$), confirming the global
minimum we found earlier. At $(+1/\sqrt{2}, 0)$, both flip sign, confirming a
maximum. At the origin of $x^4 + y^4 - 4xy$, the eigenvalues are $\pm 4$, giving a
saddle whose directions of rise and fall, $(1, -1)$ and $(1, 1)$, are rotated
away from the coordinate axes. The fourth point is the instructive one. At the
origin of $x^2 + y^4$, finite differences return $2h^2 = 2 \times 10^{-8}$
along the flat direction; because this sits below our tolerance, the program
rightly reports "inconclusive" even though the origin is a strict minimum.
Second-order information simply cannot see the quartic rise, and only the
tolerance prevents the numerical test from claiming otherwise.

#### Saddles in High Dimension <a id="saddles-in-high-dimension" name="saddles-in-high-dimension"></a>

In $n$ dimensions, a local minimum requires all $n$ eigenvalues of the Hessian
to be nonnegative, and a nondegenerate minimum requires all $n$ to be strictly
positive. If the eigenvalue signs at a random critical point behaved like
independent coin flips, all $n$ would land positive with probability $2^{-n}$,
already vanishingly small when $n$ is large.

Surprisingly, this coin-flip heuristic actually *overestimates* the chance of
finding a minimum. Consider random symmetric matrices from the Gaussian
orthogonal ensemble, whose diagonal entries have twice the variance of the
off-diagonal entries. Even at $n = 2$, the exact probability that both
eigenvalues are positive is $(1 - 1/\sqrt{2})/2 \approx 0.146$ rather than
$0.25$ (Exercise [Random Hessians](#ex_mdl-multivariable-calculus-random-hessians)). For
large $n$, the probability decays far faster than exponentially, like
$\exp\bigl(-\tfrac{\ln 3}{4}n^2\bigr)$ (Dean & Majumdar, 2006), because the
eigenvalues of a random symmetric matrix repel one another and almost never
crowd onto one side of zero.

In random high-dimensional landscapes, then, critical points at typical (high)
function values are overwhelmingly saddles. Only at low function values does
the Hessian shift toward positive eigenvalues so that minima begin to
dominate (Bray & Dean, 2007). Neural networks exhibit the same behavior:
when Newton's method locates critical points on the loss surfaces of small
networks, the high-loss critical points are saddles
(Dauphin et al., 2014). Practically, when an optimizer
stalls at high loss, a poor local minimum is the least likely explanation. The
optimizer may be lingering near a saddle or, more often still, crossing a
poorly conditioned region in which the gradient is not small at all.

### Constrained Optimization and Lagrange Multipliers <a id="subsec_mdl-lagrange" name="subsec_mdl-lagrange"></a>

Until now, our variables were free to move in any direction. Many machine
learning problems instead restrict the parameters to a surface: weights
normalized to unit length, probabilities constrained to sum to one, or the
closest point on a curve to the origin. In all of these, we want to minimize
$f(\mathbf{x})$ subject to a constraint $g(\mathbf{x}) = c$. The unconstrained
condition $\nabla f = \mathbf{0}$ no longer holds, because at the best
feasible point $\nabla f$ need not vanish; it only has to produce no
first-order decrease along moves that stay on the constraint surface. Remarkably,
what replaces $\nabla f = \mathbf{0}$ follows directly from the geometry of
level sets, without any second derivatives at all.

Suppose $f$ and $g$ are differentiable. At a feasible point, the admissible
infinitesimal moves are the directions $\mathbf{v}$ tangent to the constraint
surface $\\{g = c\\}$. At a constrained local minimizer $\mathbf{x}^\star$, no
admissible move can decrease $f$ to first order, so
$\mathbf{v}\cdot\nabla f(\mathbf{x}^\star) \ge 0$ for every tangent direction
$\mathbf{v}$. Because $-\mathbf{v}$ is tangent as well, we must have equality:
$\nabla f(\mathbf{x}^\star)$ is orthogonal to every tangent direction. By our
level-set proposition, $\nabla g(\mathbf{x}^\star)$ is also orthogonal to
every tangent direction, which forces the two gradients to align.

**Proposition (Lagrange condition).** *Let $\mathbf{x}^\star$ be a local
minimizer of $f$ on $\\{\mathbf{x} : g(\mathbf{x}) = c\\}$. Assume that $f$ is
differentiable at $\mathbf{x}^\star$, that $g$ is continuously differentiable
near $\mathbf{x}^\star$, and that $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$.
Then there exists a scalar $\mu$, called the Lagrange multiplier, such that*

$$
\nabla f(\mathbf{x}^\star) = \mu\\,\nabla g(\mathbf{x}^\star).
$$

<p align="right">(34.2.11)</p>

<a id="eq_mdl-lagrange-condition" name="eq_mdl-lagrange-condition"></a>

**Proof.** The proof relies on one geometric fact about the constraint set.
Under the last two hypotheses, $\\{g = c\\}$ is a smooth surface near
$\mathbf{x}^\star$, and every vector $\mathbf{v}$ satisfying
$\nabla g(\mathbf{x}^\star)\cdot\mathbf{v} = 0$ is the velocity
$\boldsymbol{\gamma}'(0)$ of a differentiable curve $\boldsymbol{\gamma}$
lying in $\\{g = c\\}$ with $\boldsymbol{\gamma}(0) = \mathbf{x}^\star$
(Rudin, 1976). Along such a curve, the one-variable function
$t \mapsto f(\boldsymbol{\gamma}(t))$ has a local minimum at $t = 0$, so its
derivative there must vanish. Just as in the level-set proof, that derivative
equals $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star)$. Consequently,
$\nabla f(\mathbf{x}^\star)$ is orthogonal to the entire hyperplane of vectors
$\mathbf{v}$ orthogonal to $\nabla g(\mathbf{x}^\star)$. The only vectors
orthogonal to that hyperplane are scalar multiples of
$\nabla g(\mathbf{x}^\star)$, so
$\nabla f(\mathbf{x}^\star) = \mu\nabla g(\mathbf{x}^\star)$. $\blacksquare$

Geometrically, at a constrained optimum the gradients of $f$ and $g$ are
parallel, meaning the level set of $f$ through $\mathbf{x}^\star$ is tangent
to the constraint surface. Algebraically, pairing the $n$ equations of
[Eq. 34.2.11](#eq_mdl-lagrange-condition) with the constraint $g(\mathbf{x}) = c$
gives $n + 1$ equations in the $n + 1$ unknowns $\mathbf{x}$ and $\mu$.

As a concrete example, let us find the points on the hyperbola $xy = 1$
closest to the origin: we want to minimize $f(x, y) = x^2 + y^2$ subject to
$g(x, y) = xy = 1$. The gradients are $\nabla f = (2x, 2y)$ and
$\nabla g = (y, x)$, and $\nabla g \neq \mathbf{0}$ everywhere on the
hyperbola. The Lagrange condition gives $2x = \mu y$ and $2y = \mu x$.
Substituting the second equation into the first yields $4x = \mu^2 x$, or
$x(4 - \mu^2) = 0$. Since $x = 0$ is impossible on $xy = 1$, we must have
$\mu = \pm 2$. Choosing $\mu = -2$ forces $y = -x$ and hence $xy = -x^2 = 1$,
which has no real solution. That leaves $\mu = 2$ and $x = y$, giving the two
candidates $(1, 1)$ and $(-1, -1)$, both with $f = 2$. Because
$f = x^2 + 1/x^2$ grows without bound as $x \to 0$ or $|x| \to \infty$ on
each branch, a global minimum must exist, so these two points are indeed the
closest ones. At $(1, 1)$, the circle $x^2 + y^2 = 2$ kisses the hyperbola
tangently, and $\nabla f = (2, 2) = 2\\,\nabla g$
(Figure: The closest point of $xy = 1$ to the origin).

![The closest point of $xy = 1$ to the origin. At $(1, 1)$ the circle $x^2+y^2=2$ is tangent to the hyperbola and $\nabla f = (2,2) = 2\nabla g$, so $\mu = 2$; the mirror solution $(-1,-1)$ is off the frame. At a feasible point that is not optimal the two gradients point in different directions, and $\nabla f$ keeps a component along the constraint.](img/mdl-cal-lagrange-tangency.svg)

<a id="fig_mdl-lagrange-tangency" name="fig_mdl-lagrange-tangency"></a>

The hyperbola makes the geometry easy to draw, but the same tool brings us
straight back to our running example. Consider maximizing
$\mathbf{z}\cdot\mathbf{p} - \sum\_i p\_i\log p\_i$ over probability vectors
$\mathbf{p}$ subject to $\sum\_i p\_i = 1$. Writing out the Lagrange condition
gives $z\_i - \log p\_i - 1 = \mu$ for each coordinate $i$, which implies
$p\_i \propto e^{z\_i}$. The optimal distribution is therefore the softmax, and
the maximum value attained is the log-sum-exp ([Section 35.7](32_chapter_mdl-optimization-07-duality.md#sec_mdl-lagrangian-duality)).

The regularity hypothesis $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ cannot
be dropped: without it, a Lagrange multiplier need not exist at all (Exercise
[Lagrange multipliers and the Rayleigh quotient](#ex_mdl-multivariable-calculus-rayleigh) gives a clean counterexample).
Later, [Section 35.6](32_chapter_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality) extends this
condition to inequality constraints through the KKT conditions, and
[Section 35.7](32_chapter_mdl-optimization-07-duality.md#sec_mdl-lagrangian-duality) develops the dual problem.

Every result in this section took the gradient as already known. For a
two-variable formula on a blackboard, computing it by hand is effortless. For
a neural network with a million weights, obtaining the gradient efficiently is
the hard part.

### Summary <a id="summary-2" name="summary-2"></a>

A differentiable function changes, to first order, by the dot product of the
step with its gradient; merely having partial derivatives does not guarantee
this. Geometrically, the negative gradient points in the direction of
steepest descent, and the gradient stands normal to every level set. One
order higher, the symmetric Hessian defines the local quadratic approximation:
at a critical point, the signs of its eigenvalues distinguish minima, maxima,
and saddles, while a singular semidefinite Hessian leaves the test
inconclusive. When the variables are restricted to a constraint surface
$g(\mathbf{x}) = c$, the geometry of level sets replaces
$\nabla f = \mathbf{0}$ with the Lagrange condition $\nabla f = \mu\nabla g$.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_mdl-multivariable-calculus-no-gradient" name="ex_mdl-multivariable-calculus-no-gradient"></a>**Directional derivatives without a gradient.** Let
   $f(x, y) = x^2 y / (x^2 + y^2)$ for $(x, y) \neq (0, 0)$ and
   $f(0, 0) = 0$.
    1. Show that $f$ is continuous at the origin.
    1. Compute the two partial derivatives of $f$ at the origin and the
       directional derivative there along every unit vector
       $\mathbf{u} = [\cos\theta, \sin\theta]^\top$.
    1. Show that no vector $\mathbf{g}$ gives these directional derivatives
       as $\mathbf{u}\cdot\mathbf{g}$, so that $f$ is not differentiable at
       the origin. Which hypothesis of the sufficient condition for
       differentiability in [Differentiability and the Gradient](#subsec_mdl-gradient) fails? What does
       this function show that the counterexample $2xy/(x^2+y^2)$ there does
       not?

1. **Gradients of an elongated bowl.** Let $f(x, y) = x^2 + \kappa y^2$ with
   $\kappa \ge 1$. Its minimizer is the origin, and $\kappa$ measures how much
   more strongly $f$ curves along $y$ than along $x$.
    1. Find a direction tangent to the level curve of $f$ through $(1, 1)$,
       check that it is orthogonal to $\nabla f(1, 1)$, and compute the angle
       between $-\nabla f(1, 1)$ and the direction $-[1, 1]^\top$ from
       $(1, 1)$ to the minimizer. At which points $(x, y) \neq (0, 0)$ does
       the negative gradient point at the minimizer?
    1. Find the smallest value of the cosine of this angle over all points
       $(x, y) \neq (0, 0)$, and the points where it is attained. (Hint: set
       $\rho = y/x$ and minimize over $\rho$.) Evaluate it for $\kappa = 10$.
       What does the result imply for a gradient-descent step on such a loss
       as $\kappa$ grows?

1. <a id="ex_mdl-multivariable-calculus-flat" name="ex_mdl-multivariable-calculus-flat"></a>**Flat directions.**
    1. Give three functions of $(x, y)$ that have a critical point at the
       origin with Hessian $\mathrm{diag}(2, 0)$ there: one with a
       strict local minimum, one with a local minimum that is not strict, and
       one without a local minimum.
    1. The function $f(x, y) = (x - y^2)(x - 2y^2)$ also has Hessian
       $\mathrm{diag}(2, 0)$ at the origin. Show that its restriction
       to every line through the origin has a strict local minimum there.
       Sketch the region of the plane where $f \lt  0$, and show that the origin
       is nevertheless not a local minimum of $f$. What does this imply for
       testing a critical point by probing the loss along a few directions?
    1. The *monkey saddle* $f(x, y) = x^3 - 3xy^2$ has a critical point at
       the origin. Compute its Hessian there, write $f$ in polar coordinates,
       and find the directions along which $f$ decreases. How does
       $\\|\nabla f\\|$ scale with the distance to the origin, compared with the
       saddle $x^2 - y^2$? What does this imply for gradient descent started
       near each of the two saddles?

1. <a id="ex_mdl-multivariable-calculus-random-hessians" name="ex_mdl-multivariable-calculus-random-hessians"></a>[code] **Random Hessians.** ● A local minimum requires all $n$ eigenvalues
   of the Hessian to be nonnegative, and a nondegenerate one requires them all
   positive; the section's coin-flip heuristic puts the latter at $2^{-n}$.
   Test this heuristic on random symmetric matrices
   $\mathbf{A} = (\mathbf{G} + \mathbf{G}^\top)/\sqrt{2}$, where the
   $n \times n$ matrix $\mathbf{G}$ has independent standard normal entries.
    1. For $n = 2$, show that $s = (a\_{11} + a\_{22})/2$,
       $d = (a\_{11} - a\_{22})/2$, and $a\_{12}$ are independent standard normal
       variables, and that $\mathbf{A} \succ 0$ exactly when
       $s \gt  \sqrt{d^2 + a\_{12}^2}$. Use the rotational symmetry of the
       standard normal distribution in three dimensions to compute
       $P(\mathbf{A} \succ 0)$ exactly, and compare it with $2^{-2}$.
    1. Estimate $P(\mathbf{A} \succ 0)$ by Monte Carlo for
       $n = 1, \ldots, 6$, with $10^6$ draws for $n \le 5$ and $10^7$ draws,
       generated in batches, for $n = 6$. Plot $\log P$ against $n$ together
       with $\log 2^{-n}$, and fit a quadratic in $n$ to your estimates.
       Dean & Majumdar (2006) prove that
       $\log P \approx -\tfrac{\ln 3}{4} n^2$ for large $n$. Compare this
       coefficient with the quadratic coefficient of your fit. Does the
       heuristic over- or underestimate the probability of a minimum, and
       which property of the eigenvalues does it ignore?
    1. For large $n$ the smallest eigenvalue of $\mathbf{A}$ lies close to
       $-2\sqrt{n}$. For $n = 5, 10, 20$, find the shift $\beta$ at which half
       of the matrices $\mathbf{A} + \beta\mathbf{I}$ are positive definite,
       and compare it with $2\sqrt{n}$. In the random landscapes of
       Bray & Dean (2007), the Hessian at a critical point behaves like
       such a shifted matrix, with a shift that grows as the value of the
       random function at the critical point decreases. What does your result
       suggest about critical points of low loss?

1. [extended] **Saddles of a linear network.** ●● Let $\mathbf{A}$ be a
   symmetric $n \times n$ matrix with eigenvalues
   $\lambda\_1 \gt  \lambda\_2 \gt  \cdots \gt  \lambda\_n \gt  0$ and orthonormal
   eigenvectors $\mathbf{q}\_1, \ldots, \mathbf{q}\_n$. A linear network with
   one hidden unit, input weights $\mathbf{v}$, and output weights
   $\mathbf{u}$ maps $\mathbf{x}$ to $\mathbf{u}\mathbf{v}^\top\mathbf{x}$.
   Trained on whitened inputs ($\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{I}$)
   with targets $\mathbf{A}\mathbf{x}$, half its expected squared error is

   $$\ell(\mathbf{u}, \mathbf{v}) = \tfrac12 \\|\mathbf{A} - \mathbf{u}\mathbf{v}^\top\\|\_F^2.$$

   Baldi & Hornik (1989) showed that the local minima of such linear
   networks are global. This problem derives the complete set of critical
   points and compares it with the relation between loss and index that
   Dauphin et al. (2014) measured for nonlinear
   networks; the *index* of a critical point is the fraction of negative
   eigenvalues of its Hessian.
    1. Compute $\nabla\_{\mathbf{u}} \ell$ and $\nabla\_{\mathbf{v}} \ell$. Show
       that the critical points are the origin and the points
       $\mathbf{u} = \alpha\mathbf{q}\_i$,
       $\mathbf{v} = (\lambda\_i / \alpha)\mathbf{q}\_i$ with $\alpha \neq 0$,
       and compute $\ell$ at each of them.
    1. Compute the eigenvalues of the $2n \times 2n$ Hessian at the balanced
       point $\mathbf{u} = \mathbf{v} = \sqrt{\lambda\_i}\\,\mathbf{q}\_i$ and at
       the origin. (In the eigenvector basis, the Hessian splits into
       $2 \times 2$ blocks, one for each pair of coordinates along
       $\mathbf{q}\_j$ in $\mathbf{u}$ and in $\mathbf{v}$.) How many
       eigenvalues are negative at each critical point? Explain the zero
       eigenvalue by a symmetry of $\ell$, and conclude that every local
       minimum is global.
    1. Take $n = 4$, $(\lambda\_1, \ldots, \lambda\_4) = (4, 3, 2, 1)$, and a
       random orthonormal basis of eigenvectors. Run Newton's method from
       many random starting points of different scales, and record the loss
       and the index of every critical point it reaches. The Hessian is
       singular at every critical point other than the origin, so compute
       each Newton step by least squares. Plot the loss against the index,
       as in Figure 1 of Dauphin et al. (2014). How often
       does Newton's method end at each kind of critical point, and where
       does gradient descent from small random initializations end?
    1. Replace $\mathbf{u}\mathbf{v}^\top$ by $\mathbf{U}\mathbf{V}^\top$ with
       two hidden units, so that $\mathbf{U}$ and $\mathbf{V}$ are
       $4 \times 2$ matrices. Predict the loss values of the critical points
       from the rank-one analysis, and confirm them with Newton's method.
       How many zero eigenvalues does the Hessian have at the critical
       points, and which symmetry explains them? Is the index a monotone
       function of the loss?

1. <a id="ex_mdl-multivariable-calculus-rayleigh" name="ex_mdl-multivariable-calculus-rayleigh"></a>**Lagrange multipliers and the Rayleigh quotient.** Let $\mathbf{A}$ be a
   symmetric $n \times n$ matrix. Maximize $f(\mathbf{x}) =
   \mathbf{x}^\top\mathbf{A}\mathbf{x}$ subject to $g(\mathbf{x}) =
   \\|\mathbf{x}\\|^2 = 1$.
    1. Write the Lagrange condition and show that it reads
       $\mathbf{A}\mathbf{x} = \mu\mathbf{x}$: every constrained critical point
       is a unit eigenvector, and its multiplier is the eigenvalue.
    1. Show that $f(\mathbf{x}) = \mu$ at every constrained critical point.
       Why does a constrained maximum exist? Conclude that the maximum is
       $\lambda\_{\max}(\mathbf{A})$ and the minimum $\lambda\_{\min}(\mathbf{A})$.
    1. For $\mathbf{A} = \left(\begin{smallmatrix} 2 & 1 \\\\ 1 & 2 \end{smallmatrix}\right)$
       find the maximizers and minimizers and their values, and check at a
       maximizer that the level set of $f$ through it is tangent to the unit
       circle.
    1. Which hypothesis of the Lagrange proposition does
       $g(\mathbf{x}) = \\|\mathbf{x}\\|^2$ satisfy at every point of the unit
       sphere? Now minimize the linear function $\mathbf{c}^\top\mathbf{x}$,
       $\mathbf{c} \neq \mathbf{0}$, subject to $\\|\mathbf{x}\\|^2 = 0$. What is
       the minimizer, and why does no multiplier $\mu$ satisfy
       $\nabla f = \mu\nabla g$ there?

[Discussions](https://d2l.discourse.group/t/1090)

## The Chain Rule on Computational Graphs <a id="sec_mdl-chain-rule-graphs" name="sec_mdl-chain-rule-graphs"></a>

Every training step in this book begins with a single call, `backward()` or
`grad`, that returns the slope of the loss with respect to every weight in the
network. In [Section 34.2](#sec_mdl-multivariable_calculus) we saw what those slopes
mean: together they form the gradient, the vector that predicts how the loss
changes under any small joint move of the parameters. What we have not yet
explained is how a program computes millions of these slopes in roughly the
time it takes to evaluate the network a few times. The naive approach, nudging
one weight at a time and rerunning the network for each perturbation, requires
a separate pass per weight and quickly becomes infeasible.

The chain rule does vastly better, and the reason is easy to see before writing
down any algebra. A neural network is a deep composition of simple functions,
so the derivatives with respect to its many weights share almost all of their
work: every weight's influence has to travel through the later layers to reach
the loss. A single nested formula hides this shared structure, whereas a
*computational graph* lays it bare: one node for each intermediate value and one
directed edge for each direct dependence. Viewed on a graph, the chain rule
becomes a sum over paths, and exploiting the shared work amounts to choosing
how to group that sum. Grouping the paths from the output backward yields the
derivative with respect to every input in a single pass. That grouping is
backpropagation.

To make every step concrete and easy to verify by hand, we work on small graphs
of scalar variables with integer values throughout. The entire development
rests on one fact from [Section 34.2](#sec_mdl-multivariable_calculus): near any point
where a function is differentiable, its change is approximated by the dot
product of the step with its gradient, the linear model of
[Differentiability and the Gradient](#subsec_mdl-gradient). Extending the idea to layers that map vectors to
vectors, and measuring its computational cost on real networks, comes in the
two sections that follow.

<a id="mdl-chain-rule-graphs-the-chain-rule-on-computational-graphs" name="mdl-chain-rule-graphs-the-chain-rule-on-computational-graphs"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Chain Rule as a Sum over Paths <a id="subsec_mdl-chain-rule-paths" name="subsec_mdl-chain-rule-paths"></a>

#### A Graph of Scalars <a id="a-graph-of-scalars" name="a-graph-of-scalars"></a>

Let us start with a concrete example small enough to trace completely by hand.
Four scalar inputs $w, x, y, z$ feed through two layers of intermediate
variables to produce a single scalar output:

$$
\begin{aligned}
f(u, v) & = (u+v)^{2}, \\
u(a, b) & = (a+b)^{2}, \qquad v(a, b) = (a-b)^{2}, \\
a(w, x, y, z) & = (w+x+y+z)^{2}, \qquad b(w, x, y, z) = (w+x-y-z)^2.
\end{aligned}
$$

<p align="right">(34.3.1)</p>

<a id="eq_mdl-multi_func_def" name="eq_mdl-multi_func_def"></a>

These equations define a directed acyclic graph (Figure: The dependency graph of Eq. 34.3.1: each node represents a variable…),
where each node holds an intermediate value and each arrow indicates a direct
functional dependence. There is nothing special about the squaring operations;
we choose them simply because they keep all intermediate values and derivatives
exact integers. Throughout this section, $f$ denotes the scalar output of the
graph under study.

![The dependency graph of Eq. 34.3.1: each node represents a variable and each directed edge represents a direct functional dependence.](img/mdl-cal-chain-net1.svg)

<a id="fig_mdl-chain-1" name="fig_mdl-chain-1"></a>

#### Two Paths through One Step <a id="two-paths-through-one-step" name="two-paths-through-one-step"></a>

Before tackling the whole graph, consider just its final composite step,
$f(u(a,b), v(a,b))$, and ask how $f$ responds when we nudge $a$ by a small
amount $\epsilon$. Both intermediate nodes feel the perturbation according to
their partial derivatives: $u$ shifts to
$u + \epsilon\frac{\partial u}{\partial a}$, and $v$ shifts to
$v + \epsilon\frac{\partial v}{\partial a}$. Substituting both shifts into the
first-order linear approximation ([Differentiability and the Gradient](#subsec_mdl-gradient)) of $f$ yields

$$
f\\!\left(u + \epsilon\tfrac{\partial u}{\partial a},\\, v + \epsilon\tfrac{\partial v}{\partial a}\right)
\approx f(u, v) + \epsilon\left[\frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}\right].
$$

Reading off the coefficient of $\epsilon$ gives the derivative of the composite
function with respect to $a$, which is the multivariable chain rule:

$$
\frac{\mathrm{d} f}{\mathrm{d} a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}.
$$

Notice the two different symbols for differentiation; we will keep them strictly
separate from here on. The curly $\partial$ denotes the derivative of a single
node's defining function with respect to one of its direct arguments, holding
its other arguments fixed. The upright $\mathrm{d}$ denotes the *total*
derivative $\mathrm{d}f/\mathrm{d}a$, which allows every variable downstream of
$a$ to respond. (For an input node, the total derivative coincides with the
ordinary partial derivative of $f$ viewed as a function of the inputs alone.)
Geometrically, there are two directed *paths* by which $a$ influences $f$,
namely $a \to u \to f$ and $a \to v \to f$. Each path contributes the product
of the derivatives along its edges, and the total derivative sums those
contributions across all paths.

This derivation mirrors the one-variable proof of the chain rule
([Computing Derivatives](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-derivative_table)): we feed the linear change of the inner
functions into the linear model of the outer one. Because two variables move
simultaneously, however, $f$ must be *differentiable* at $(u, v)$, not merely
possess partial derivatives. Recall the counterexample $2xy/(x^2+y^2)$ from
[Differentiability and the Gradient](#subsec_mdl-gradient): along the diagonal $x = y = t$, both partial
derivatives vanish at the origin, so the chain rule would predict a derivative
of $0$ at $t = 0$, yet the function jumps discontinuously from $0$ to $1$
there.

#### Edge Derivatives and Total Derivatives <a id="edge-derivatives-and-total-derivatives" name="edge-derivatives-and-total-derivatives"></a>

The same reasoning extends by induction to any directed acyclic graph. Define
the *edge derivative* of a node with respect to one of its parents as the
partial derivative of that node's function with respect to that parent, with
all other parents held fixed. Then the total derivative of an output $f$ with
respect to an input $x$ is

$$
\frac{\mathrm{d} f}{\mathrm{d} x} = \sum\_{\text{directed paths } x \to \cdots \to f} \\;\\; \prod\_{\text{edges on the path}} (\text{edge derivative}).
$$

<p align="right">(34.3.2)</p>

<a id="eq_mdl-chain-rule-paths" name="eq_mdl-chain-rule-paths"></a>

In words, each directed path from $x$ to $f$ multiplies the local rates of
change along its edges, and the total derivative adds those path products
together.

A graph with a skip connection makes it clear why edge derivatives and total
derivatives must never be confused. Consider the five-node system

$$
\begin{aligned}
p(x, y) & = x + y, \qquad q(x, y) = x - y, \\
r(p) & = p^2, \qquad s(q) = q^2, \\
f(r, p, s) & = r + p + s.
\end{aligned}
$$

<p align="right">(34.3.3)</p>

<a id="eq_mdl-multi_func_def_2" name="eq_mdl-multi_func_def_2"></a>

Here $f$ depends on $r$ and $s$, and also directly on $p$ through a skip edge
(Figure: The dependency graph of Eq. 34.3.3: the input $y$ reaches $f$ by…). Consequently, the input $y$ reaches $f$ along
three distinct paths: $y \to p \to r \to f$, the shortcut $y \to p \to f$, and
$y \to q \to s \to f$. The local edge derivatives are
$\partial f/\partial r = \partial f/\partial p = \partial f/\partial s = 1$,
$\partial r/\partial p = 2p$, $\partial s/\partial q = 2q$,
$\partial p/\partial y = 1$, and $\partial q/\partial y = -1$. Summing the
three path products gives

$$
\begin{aligned}
\frac{\mathrm{d} f}{\mathrm{d} y} &= \underbrace{1 \cdot 2p \cdot 1}\_{y \to p \to r \to f} + \underbrace{1 \cdot 1}\_{y \to p \to f} + \underbrace{1 \cdot 2q \cdot (-1)}\_{y \to q \to s \to f} \\
&= 2p + 1 - 2q = 1 + 4y.
\end{aligned}
$$

We can check this directly by substituting everything into $f$:
$f = (x+y)^2 + (x+y) + (x-y)^2$, whose derivative with respect to $y$ is indeed
$1 + 4y$. At $(x, y) = (1, 2)$, we have $p = 3$ and $q = -1$, so the three
paths contribute $6 + 1 + 2 = 9 = 1 + 4 \cdot 2$. Notice the sharp distinction
at node $p$: the *edge* derivative $\partial f/\partial p$ is just $1$ (holding
$r$ fixed), whereas the *total* derivative $\mathrm{d}f/\mathrm{d}p$ accounts
for both the skip edge and the indirect route through $r$, giving
$2p + 1 = 7$. Confusing these two quantities is the single most common mistake
when applying the multivariable chain rule.

![The dependency graph of Eq. 34.3.3: the input $y$ reaches $f$ by three paths, namely $y\to p\to r\to f$, the skip edge $y\to p\to f$, and $y\to q\to s\to f$.](img/mdl-cal-chain-net2.svg)

<a id="fig_mdl-chain-2" name="fig_mdl-chain-2"></a>

This path-sum viewpoint also explains how gradients travel through deep
architectures. Mechanisms that open or close paths, such as the gates in an LSTM
([Section 12.1](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_lstm)) or the skip connections in a residual network
([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)), shape learning directly by controlling which paths carry
gradient signal back to earlier layers.

### Backpropagation <a id="subsec_mdl-backpropagation" name="subsec_mdl-backpropagation"></a>

As a mathematical identity, the sum over paths [Eq. 34.3.2](#eq_mdl-chain-rule-paths)
is completely general: it gives every derivative of every computational graph.
As a literal algorithm, however, it is hopeless, because the number of paths
can grow exponentially with depth. Even a simple chain of $m$ stages with two
parallel nodes per stage already contains $2^m$ paths from start to finish.
Fortunately, those paths overlap heavily, and any sub-product shared by many
paths needs to be computed only once. The order in which we factor out those
shared sub-products determines the computational cost.

#### Forward Mode <a id="forward-mode" name="forward-mode"></a>

Let us compare two ways of factoring the sum on our four-input function
[Eq. 34.3.1](#eq_mdl-multi_func_def) at the point $(w, x, y, z) = (1, 1, -2, 1)$. A
*forward pass* evaluates the nodes in topological order: $a = 1^2 = 1$,
$b = 3^2 = 9$, $u = 10^2 = 100$, $v = (-8)^2 = 64$, and $f = 164^2 = 26896$.
From these node values we read off all the local edge derivatives:

$$
\begin{aligned}
\frac{\partial f}{\partial u} = \frac{\partial f}{\partial v} &= 2(u+v) = 328, \\
\frac{\partial u}{\partial a} = \frac{\partial u}{\partial b} &= 2(a+b) = 20, \\
\frac{\partial v}{\partial a} = 2(a-b) &= -16, \qquad \frac{\partial v}{\partial b} = -2(a-b) = 16, \\
\frac{\partial a}{\partial w} = \frac{\partial a}{\partial x} = \frac{\partial a}{\partial y} = \frac{\partial a}{\partial z} &= 2(w+x+y+z) = 2, \\
\frac{\partial b}{\partial w} = \frac{\partial b}{\partial x} = 2(w+x-y-z) &= 6, \qquad \frac{\partial b}{\partial y} = \frac{\partial b}{\partial z} = -6.
\end{aligned}
$$

Each edge derivative is a local number computed solely from a node and its
immediate parents.

To find $\mathrm{d}f/\mathrm{d}w$, notice that all four paths from $w$ to $f$
pass first through $a$ or $b$ and then through $u$ or $v$. Factoring the paths
from the input $w$ forward through the graph gives

$$
\begin{aligned}
\frac{\mathrm{d} f}{\mathrm{d} w} &= \frac{\partial f}{\partial u}\Bigl(\frac{\partial u}{\partial a}\frac{\partial a}{\partial w} + \frac{\partial u}{\partial b}\frac{\partial b}{\partial w}\Bigr) + \frac{\partial f}{\partial v}\Bigl(\frac{\partial v}{\partial a}\frac{\partial a}{\partial w} + \frac{\partial v}{\partial b}\frac{\partial b}{\partial w}\Bigr) \\
&= 328\\,(20\cdot 2 + 20 \cdot 6) + 328\\,(-16 \cdot 2 + 16 \cdot 6) \\
&= 328 \cdot 224 = 73472.
\end{aligned}
$$

The two parenthesized sums are simply $\mathrm{d}u/\mathrm{d}w = 160$ and
$\mathrm{d}v/\mathrm{d}w = 64$, the total derivatives of the intermediate nodes
with respect to $w$. Propagating the sensitivity to one input forward through
the graph in this way is called *forward mode*. We can verify this calculation
in plain Python:

<a id="multivariable-calculus-the-backpropagation-algorithm-1" name="multivariable-calculus-the-backpropagation-algorithm-1"></a>

```python
w, x, y, z = 1, 1, -2, 1
# Forward pass: node values
a, b = (w + x + y + z)**2, (w + x - y - z)**2
u, v = (a + b)**2, (a - b)**2
f = (u + v)**2
print('a, b, u, v, f =', a, b, u, v, f)

# Edge derivatives
df_du, df_dv = 2*(u + v), 2*(u + v)
du_da, du_db, dv_da, dv_db = 2*(a + b), 2*(a + b), 2*(a - b), -2*(a - b)
da_dw, db_dw = 2*(w + x + y + z), 2*(w + x - y - z)

# Forward mode: push the dependence on w through the graph
du_dw, dv_dw = du_da*da_dw + du_db*db_dw, dv_da*da_dw + dv_db*db_dw
df_dw = df_du*du_dw + df_dv*dv_dw
print('df/dw =', df_dw)
```

Forward mode returns $\mathrm{d}f/\mathrm{d}w = 73472$, but none of its
intermediate derivatives can be reused for $x$, $y$, or $z$: both
$\mathrm{d}u/\mathrm{d}w$ and $\mathrm{d}v/\mathrm{d}w$ are tied to $w$ alone.
Because training a neural network requires the derivative of a single scalar
loss with respect to every parameter, computing them one input at a time leaves
most of the shared structure unused.

#### Adjoints and the Backward Pass <a id="adjoints-and-the-backward-pass" name="adjoints-and-the-backward-pass"></a>

The remedy is to reverse the perspective: keep the output fixed rather than the
input. Forward mode fixed one input and asked how every downstream node
responds to it. Now we fix the single output $f$ and ask how it responds to
every upstream node. Define the *adjoint* $\bar{n}$ of a node $n$ as the total
derivative $\mathrm{d}f/\mathrm{d}n$ of the output with respect to $n$:
the sum of the edge-derivative products over all directed paths from $n$ to
$f$. Every such path must leave $n$ through one of its immediate children $c$,
and the remaining paths from $c$ to $f$ sum to $\bar{c}$. Grouping the path sum
[Eq. 34.3.2](#eq_mdl-chain-rule-paths) by this first edge turns it into a simple
recursion:

$$
\bar{f} = 1, \qquad
\bar{n} = \sum\_{\text{children } c \text{ of } n} \bar{c}\\,\frac{\partial c}{\partial n}.
$$

<p align="right">(34.3.4)</p>

<a id="eq_mdl-adjoint" name="eq_mdl-adjoint"></a>

Only local edge derivatives and the adjoints of downstream nodes appear on the
right-hand side. Starting from $\bar f = 1$ and visiting the nodes in reverse
topological order, every child's adjoint is already known by the time we need
it. On the skip-edge graph [Eq. 34.3.3](#eq_mdl-multi_func_def_2), for instance, the
recursion gives $\bar r = 1$ and
$\bar p = \bar r \cdot 2p + \bar f \cdot 1 = 7$, matching the total derivative
we found earlier. Applying the same sweep to our four-input graph gives:

* $\bar{u} = \bar{v} = 328$;
* $\bar{a} = \bar{u}\cdot 20 + \bar{v}\cdot(-16) = 1312$ and
  $\bar{b} = \bar{u}\cdot 20 + \bar{v}\cdot 16 = 11808$;
* $\bar{w} = \bar{x} = \bar{a}\cdot 2 + \bar{b}\cdot 6 = 73472$ and
  $\bar{y} = \bar{z} = \bar{a}\cdot 2 - \bar{b}\cdot 6 = -68224$.

A single *backward pass* thus produces the partial derivatives with respect to
all four inputs at once (Figure: (a) The forward pass records every node value and local edge…). Let us run this
backward sweep in Python, reusing the edge derivatives from the previous cell.

![(a) The forward pass records every node value and local edge derivative. (b) The backward pass accumulates adjoints starting from $\bar f = 1$, giving $\bar a = 328\cdot 20 + 328\cdot(-16) = 1312$ and $\bar w = 1312\cdot 2 + 11808\cdot 6 = 73472$.](img/mdl-cal-backward-sweep.svg)

<a id="fig_mdl-cal-backward-sweep" name="fig_mdl-cal-backward-sweep"></a>

<a id="multivariable-calculus-the-backpropagation-algorithm-2" name="multivariable-calculus-the-backpropagation-algorithm-2"></a>

```python
da_dy, db_dy = 2*(w + x + y + z), -2*(w + x - y - z)  # also for x, z
# Backward pass: adjoints from the output toward the inputs
u_bar, v_bar = df_du, df_dv
a_bar = u_bar*du_da + v_bar*dv_da
b_bar = u_bar*du_db + v_bar*dv_db
print(f'adjoints: u {u_bar}, v {v_bar}, a {a_bar}, b {b_bar}')
w_bar = a_bar*da_dw + b_bar*db_dw  # x enters a, b like w
y_bar = a_bar*da_dy + b_bar*db_dy  # z enters a, b like y
print('gradient:', {'w': w_bar, 'x': w_bar, 'y': y_bar, 'z': y_bar})
```

The derivatives with respect to $w$ and $x$ match, as do those with respect to
$y$ and $z$, because $f$ depends on its inputs only through the combinations
$w + x$ and $y + z$.

A quick operation count makes the advantage concrete. Forward mode needs six
multiplications per input (two each for $\mathrm{d}u/\mathrm{d}w$,
$\mathrm{d}v/\mathrm{d}w$, and $\mathrm{d}f/\mathrm{d}w$), or $24$ in total for
all four inputs. The backward pass needs four multiplications to compute
$\bar a$ and $\bar b$ and then two per input, or $12$ in total, because it
traverses the shared upper part of the graph only once. A factor of two on a
toy graph is modest, but the gap widens rapidly with the number of inputs:
every additional input costs forward mode an entire pass through the graph,
whereas the backward pass needs only two more multiplications.

#### Backpropagation in a Framework <a id="backpropagation-in-a-framework" name="backpropagation-in-a-framework"></a>

Computing derivatives by propagating adjoints from the output back to the
inputs is *backpropagation* (Rumelhart et al., 1988), which
[Section 4.3](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_backprop) applies to multilayer perceptrons. Every modern
automatic differentiation engine executes the same two passes: it records
intermediate values (or the operations needed to form edge derivatives) during
the forward pass, and then accumulates adjoints during the backward pass. Let
us check our hand computation against the framework's automatic differentiation
on the same four inputs.

<a id="multivariable-calculus-the-backpropagation-algorithm-3" name="multivariable-calculus-the-backpropagation-algorithm-3"></a>

```python
wxyz = torch.tensor([1., 1., -2., 1.], requires_grad=True)
w, x, y, z = wxyz
a, b = (w + x + y + z)**2, (w + x - y - z)**2
u, v = (a + b)**2, (a - b)**2
f = (u + v)**2
f.backward()  # one backward pass
print(wxyz.grad)
```

The framework returns $(73472, 73472, -68224, -68224)$, matching the adjoints
from our hand calculation. The agreement is exact rather than approximate
because every intermediate number is an integer below $2^{24}$, which single
precision represents without rounding error.

So far every node in our graphs has been a scalar, and we could count
multiplications on the back of an envelope. In a real neural network, each
layer maps a vector to a vector, so the edge derivatives become matrices and
the order in which those matrices are multiplied matters far more than the
order of scalar multiplications. We take that step in
[Section 34.4](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus).

### Summary <a id="summary-3" name="summary-3"></a>

On a computational graph, the total derivative of an output with respect to an
input equals the sum, over all directed paths between them, of the products of
the local edge derivatives. The adjoint of a node, the total derivative of the
output with respect to that node, collects every path leaving it. Factoring
those paths by their first outgoing edge yields a recursion that, run backward
from the output, computes every adjoint in a single pass. This reverse
accumulation is backpropagation. Propagating one input forward instead computes
only that input's derivative, which is why differentiating a scalar loss with
respect to many parameters is always done backward.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. [code] **Backward pass for two tanh units.** A network with one input
   $x$, two hidden units, and one output computes, for a target $t$,

   $$h\_i = \tanh(w\_i x + b\_i) \quad (i = 1, 2), \qquad f = v\_1 h\_1 + v\_2 h\_2, \qquad \ell = \tfrac12 (f - t)^2.$$

    1. Draw the dependency graph of $\ell$. In plain Python, write a forward
       pass that stores every intermediate value and a backward pass that
       returns the partial derivatives of $\ell$ with respect to all six
       parameters $w\_1, b\_1, w\_2, b\_2, v\_1, v\_2$. Check them against
       automatic differentiation at $x = 1.5$, $t = 0.5$, and
       $(w\_1, b\_1, w\_2, b\_2, v\_1, v\_2) = (0.5, 0, -1, 0.2, 1, -0.5)$.
       Which intermediate derivative does every one of the six partials
       reuse?
    1. Set $w\_1 = 5$ and $x = 2$, keeping the other values. Compute
       $\partial \ell / \partial w\_1$ with the plain-Python backward pass
       and explain its size from the product of edge derivatives along its
       path. Compare it with the value that automatic differentiation returns
       in single precision, and explain the difference. What does this imply
       for training a unit whose pre-activation is large?
    1. Set $w\_1 = w\_2$, $b\_1 = b\_2$, and $v\_1 = v\_2$. Show from the backward
       pass that both units receive identical gradients, so that gradient
       descent keeps them identical at every step. What does this imply for
       the initialization of hidden units?

1. **Paths through a residual stack.** ● In a one-dimensional model of the
   residual networks of [Section 7.4](12_chapter_convolutional-modern.md#sec_resnet), scalar blocks compute
   $x\_{l+1} = x\_l + g\_l(x\_l)$ for $l = 0, \ldots, m-1$ with differentiable
   functions $g\_l$.
    1. Use the chain rule to write $\partial x\_m / \partial x\_0$ as a product
       of $m$ factors.
    1. Expand the product and match each term to a directed path from $x\_0$
       to $x\_m$ in the dependency graph. How many paths are there, and how
       many of them pass through exactly $k$ of the functions $g\_l$? Compare
       the number of paths with the number of multiplications that a
       backward pass needs to compute $\partial x\_m / \partial x\_0$.
    1. For a trained network of $m = 54$ residual blocks,
       Veit et al. (2016) found that almost all of the
       gradient flows along the paths through $5$ to $17$ blocks. What
       fraction of all paths are these? Now assume that
       $g\_l'(x\_l) = c \gt  0$ for every block. Which value of $c$ makes the
       paths through about $11$ blocks contribute the most to
       $\partial x\_m / \partial x\_0$, and what share of the derivative do the
       paths through $5$ to $17$ blocks then carry?

1. <a id="ex_mdl-multivariable-calculus-gradient-check" name="ex_mdl-multivariable-calculus-gradient-check"></a>[code] **Gradient checks in single precision.** ● A gradient check
   compares a backward pass with the central difference
   $\bigl(f(w + h, x, y, z) - f(w - h, x, y, z)\bigr) / (2h)$. Let $f$ be the
   function of [Eq. 34.3.1](#eq_mdl-multi_func_def), whose exact partial derivative
   at $(w, x, y, z) = (1, 1, -2, 1)$ is
   $\partial f / \partial w = 73472$.
    1. Implement $f$ in NumPy and compute the central difference at this point
       for $h = 10^{-1}, 10^{-2}, \ldots, 10^{-12}$, once in `float64` and
       once in `float32`. Plot the relative error against $h$ on log-log axes
       for both precisions, and read off the best $h$ and the smallest
       relative error of each.
    1. The error of the central difference is a truncation part of order
       $h^2$ plus a rounding part of order
       $\varepsilon\_{\textrm{mach}} |f| / h$, where the machine epsilon
       $\varepsilon\_{\textrm{mach}}$ is about $2.2 \times 10^{-16}$ for
       `float64` and $1.2 \times 10^{-7}$ for `float32`. By which factors
       should the best $h$ and the smallest relative error change from
       `float64` to `float32`? Compare the predicted factors with the plot.
    1. Which tolerance on the relative error can a `float32` gradient check
       use without rejecting a correct backward pass? Why are gradient
       checks run in double precision?
    1. Why does the `float32` estimate become exactly zero for the smallest
       values of $h$?

[Discussions](https://d2l.discourse.group/t/36877)

