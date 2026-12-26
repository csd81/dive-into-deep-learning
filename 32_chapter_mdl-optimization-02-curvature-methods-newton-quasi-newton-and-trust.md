# Optimization — Part 2 of 9

Part 2 of 9 of [Optimization](32_chapter_mdl-optimization.md).

## Curvature Methods: Newton, Quasi-Newton, and Trust Regions <a id="sec_mdl-curvature-methods" name="sec_mdl-curvature-methods"></a>

Gradient descent never measures the curvature of the function it minimizes;
it only endures it. The steepest direction caps the step size, the flattest
direction then crawls, and the number of iterations grows with the condition
number $\kappa$, or with $\sqrt\kappa$ once momentum is added
([Momentum and Acceleration](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-momentum-acceleration)). On our running example
$\tfrac12(x_1^2 + 1000\\,x_2^2)$, that came to $6{,}908$ steps of gradient
descent, or $315$ with momentum. Yet anyone can solve this problem by
inspection: divide each coordinate of the gradient by its curvature ($1$ or
$1000$) and a single step lands directly on the minimum. What can an
optimizer achieve when it accounts for curvature instead of merely surviving
it?

The classical answer is Newton's method, which predates gradient descent by
a century and a half. At each iterate, it fits a quadratic approximation to
the objective and jumps straight to the minimizer of that quadratic. In this
section we examine how fast that step converges, what it costs, where it
breaks down, and how much of its curvature information can be recovered from
gradients alone when second derivatives are unavailable. Near a minimum,
Newton's method is remarkably fast; for a neural network, however, forming
the Hessian is far too expensive, and on nonconvex functions the method is
drawn to saddle points just as readily as to minima. We then turn to two
remedies: quasi-Newton methods, which rebuild curvature from successive
gradient differences, and trust-region methods, which restrict each step to
a neighborhood where the quadratic model actually agrees with the function.

For training deep networks, these classical methods are used much less often
than first-order optimizers, and it is worth being candid about why. A full
Hessian is too large to form, and minibatch noise spoils curvature estimates
built from differences of gradients. Even so, the underlying ideas reappear
throughout deep learning: the per-coordinate scaling of Adam acts as a
diagonal stand-in for Newton's inverse Hessian
([Section 35.5](32_chapter_mdl-optimization-05-adaptive-methods.md#sec_mdl-adaptive-stochastic-methods)), and the damping added to
curvature matrices plays the same stabilizing role as a trust region. The
central result to keep in mind is the quadratic convergence of Newton's
method [Eq. 35.2.3](#eq_mdl-opt-newton-error); the subsection on quasi-Newton
methods may be skipped on a first reading. From
[Section 35.1](32_chapter_mdl-optimization-01-notation.md#sec_mdl-gradient-based-optimization), we carry over two ingredients:
the Armijo condition for backtracking line search and the test function
$\tfrac12 x^2 + \cos y$, whose saddle point stalled gradient descent.

<a id="mdl-curvature-methods-curvature-methods-newton-quasi-newton-and-trust-regions" name="mdl-curvature-methods-curvature-methods-newton-quasi-newton-and-trust-regions"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Newton's Method <a id="subsec_mdl-why-not-newton" name="subsec_mdl-why-not-newton"></a>

Gradient descent builds a linear approximation to $f$ at the current point.
Because a linear function has no minimum, the algorithm cannot choose its own
step length and must rely on an external learning rate. A quadratic
approximation, by contrast, has a unique minimum whenever it curves upward,
giving us a step whose length is set automatically by the local geometry.

#### The Newton Step <a id="the-newton-step" name="the-newton-step"></a>

Newton's method lets the local curvature determine both the direction and the
length of the step ([Second-Order Steps and Newton's Method](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_gd-newton)). Writing
$\mathbf{g}_k = \nabla f(\mathbf{x}_k)$, we approximate $f$ near
$\mathbf{x}_k$ by its second-order Taylor expansion in the displacement
$\mathbf{p}$:

$$
m_k(\mathbf{p}) = f(\mathbf{x}_k) + \mathbf{g}_k^\top \mathbf{p} + \tfrac12\\, \mathbf{p}^\top \nabla^2 f(\mathbf{x}_k)\\, \mathbf{p}.
$$

<p align="right">(35.2.1)</p>

<a id="eq_mdl-opt-newton-model" name="eq_mdl-opt-newton-model"></a>

When the Hessian $\nabla^2 f(\mathbf{x}_k)$ is positive definite, the model
$m_k$ is a strictly convex bowl with a unique minimizer, found by setting
$\nabla m_k(\mathbf{p}) = \mathbf{g}_k + \nabla^2 f(\mathbf{x}_k)\\,\mathbf{p} = \mathbf{0}$.
Solving for $\mathbf{p}$ and moving there gives **Newton's method**:

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \big(\nabla^2 f(\mathbf{x}_k)\big)^{-1} \nabla f(\mathbf{x}_k).
$$

<p align="right">(35.2.2)</p>

<a id="eq_mdl-opt-newton-step" name="eq_mdl-opt-newton-step"></a>

![One Newton step on $f(x) = \tfrac14 x^4 + \tfrac12 x^2$ from $x_k = 1$. The model $m_k$ (dashed) shares the value, slope and curvature of $f$ at $x_k$, and the step $p$ moves to the minimizer of the model, $x_{k+1} = \tfrac12$. The minimizer of $f$ is $x^\star = 0$.](img/mdl-opt-newton-model.svg)

<a id="fig_mdl-opt-newton-model" name="fig_mdl-opt-newton-model"></a>

[Figure: One Newton step on $f(x) = \tfrac14 x^4 + \tfrac12 x^2$ from $x_k = 1$](#fig_mdl-opt-newton-model) shows one such step in one dimension.
Notice that no step size appears in [Eq. 35.2.2](#eq_mdl-opt-newton-step): the
inverse Hessian rescales each direction according to its curvature. More
broadly, Newton's direction belongs to the family of preconditioned steps
$\mathbf{d} = -\mathbf{P}^{-1}\nabla f$ with a positive definite matrix
$\mathbf{P}$ (here $\mathbf{P} = \nabla^2 f$). Every such direction is a
descent direction, since
$\nabla f^\top \mathbf{d} = -\nabla f^\top \mathbf{P}^{-1}\nabla f \lt  0$.
In fact, Newton's direction is simply the direction of steepest descent when
step lengths are measured in the norm induced by the Hessian rather than the
Euclidean norm (exercise
[Preconditioned descent directions](32_chapter_mdl-optimization-01-notation.md#ex_mdl-gradient-based-optimization-show-that-is-de)).

On a positive definite quadratic $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$,
the Taylor model is exact, so a single Newton step lands immediately on the
minimizer:
$\mathbf{x}_1 = \mathbf{x}_0 - \mathbf{A}^{-1}\mathbf{A}\mathbf{x}_0 = \mathbf{0}$,
regardless of the condition number $\kappa$. The reason goes deeper than
matrix cancellation. Newton's method is **affine-invariant**, meaning that
its trajectory does not depend on the choice of coordinates. Under any
invertible linear change of variables $\mathbf{x} = \mathbf{T}\mathbf{y}$,
running Newton's method on $f(\mathbf{T}\mathbf{y})$ produces the exact
images of Newton's iterates for $f$. Gradient descent, by contrast, changes
its path under every non-orthogonal $\mathbf{T}$, while a scalar multiple of
an orthogonal matrix merely rescales the effective step size (exercise
[Reparametrization and preconditioning](#ex_mdl-gradient-based-optimization-newton-show-that-any)). Because
some linear transformation turns any positive definite quadratic into a
perfect sphere, the condition number cannot affect Newton's method. A long
valley is, to Newton's method, a round bowl drawn on stretched paper.

#### Quadratic Convergence <a id="quadratic-convergence" name="quadratic-convergence"></a>

For a general non-quadratic objective, the Taylor model is only a local
approximation, so one step is no longer enough. What survives is remarkable
speed. Once the iterate enters a neighborhood of a minimizer, Newton's
method converges much faster than geometrically, and the proof requires
little more than the fundamental theorem of calculus. Let
$\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ denote the error at
iteration $k$.

**Proposition (quadratic convergence).** *Let $\nabla f(\mathbf{x}^\star) = \mathbf{0}$,
and suppose that on a ball around $\mathbf{x}^\star$ the Hessian satisfies
$\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ and
$\\|\nabla^2 f(\mathbf{x}) - \nabla^2 f(\mathbf{y})\\| \le L_2\\|\mathbf{x} - \mathbf{y}\\|$.
If $\mathbf{x}_k$ lies in the ball, then*

$$
\\|\mathbf{e}_{k+1}\\| \\;\le\\; \frac{L_2}{2\mu}\\, \\|\mathbf{e}_k\\|^2.
$$

<p align="right">(35.2.3)</p>

<a id="eq_mdl-opt-newton-error" name="eq_mdl-opt-newton-error"></a>

**Proof.** Abbreviate $\nabla^2 f_k = \nabla^2 f(\mathbf{x}_k)$. Because
$\nabla f(\mathbf{x}^\star) = \mathbf{0}$, subtracting $\mathbf{x}^\star$
from the Newton update yields
$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\big[\nabla^2 f_k\\,\mathbf{e}_k - (\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star))\big]$.
Applying the fundamental theorem of calculus along the line segment from
$\mathbf{x}^\star$ to $\mathbf{x}_k$ expresses the gradient difference as
$\int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\\,\mathbf{e}_k\\,dt$,
so the bracketed term becomes
$\int_0^1 \big[\nabla^2 f_k - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\\,dt$.
Since $\mathbf{x}_k$ and $\mathbf{x}^\star + t\mathbf{e}_k$ are separated by
$(1 - t)\mathbf{e}_k$, the Lipschitz bound on the Hessian gives this integral
norm at most
$\int_0^1 L_2(1 - t)\\|\mathbf{e}_k\\|^2\\,dt = \tfrac{L_2}{2}\\|\mathbf{e}_k\\|^2$.
Combining this with $\\|(\nabla^2 f_k)^{-1}\\| \le 1/\mu$ completes the
proof. $\blacksquare$

To read what [Eq. 35.2.3](#eq_mdl-opt-newton-error) implies, multiply both sides by
$L_2/(2\mu)$:
$\tfrac{L_2}{2\mu}\\|\mathbf{e}_{k+1}\\| \le \big(\tfrac{L_2}{2\mu}\\|\mathbf{e}_k\\|\big)^2$.
The scaled error squares at every step. If it starts below $1$, it shrinks
monotonically and every subsequent iterate remains in the ball. Once it drops
below $0.1$, it plunges to $10^{-2}$, $10^{-4}$, $10^{-8}$, roughly doubling
the number of accurate digits at each iteration. Compare that with gradient
descent on our running example, which needs about $1{,}150$ steps to gain a
single digit. The catch is written directly into the hypotheses: this
quadratic rate is strictly local and guarantees nothing until the iterate is
already close to $\mathbf{x}^\star$.

Far from $\mathbf{x}^\star$, the pure Newton step can overshoot even when
the Hessian is positive definite. The standard safeguard is **damping**:
update via $\mathbf{x}_k + \alpha_k\mathbf{p}_k$ along the Newton direction
$\mathbf{p}_k = -(\nabla^2 f(\mathbf{x}_k))^{-1}\mathbf{g}_k$, choosing
$\alpha_k \le 1$ by backtracking until the Armijo condition
$f(\mathbf{x}_k + \alpha\mathbf{p}_k) \le f(\mathbf{x}_k) + c\\,\alpha\\,\mathbf{g}_k^\top\mathbf{p}_k$
holds (the general-direction form of the Armijo rule in [Section 35.1](32_chapter_mdl-optimization-01-notation.md#sec_mdl-gradient-based-optimization)). Near a
minimizer with a positive definite Hessian, the full step $\alpha = 1$
automatically passes this test whenever $c \lt  \tfrac12$, so damping adds no
overhead once quadratic convergence kicks in.

To test these predictions in code, we use $\ell_2$-regularized logistic
regression on $n = 200$ synthetic examples in $d = 5$ dimensions,

$$
f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\\,\mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\\|\mathbf{w}\\|^2,
\qquad \nu = 0.1,
$$

with binary labels $y_i = \pm 1$ sampled from a logistic model (we write
$\nu$ for the weight-decay coefficient to reserve $\lambda$ for eigenvalues).
The setup cell below also computes a reference optimum $\mathbf{w}^\star$
using $4{,}000$ gradient steps of size $\eta = 0.5$, which is safely below
$2/L$ because $L = \lambda_{\max}(\mathbf{X}^\top\mathbf{X})/(4n) + \nu$ is
roughly $0.4$ here (exercise
[Smoothness constants](32_chapter_mdl-optimization-01-notation.md#ex_mdl-gradient-based-optimization-smoothness-constants)).

<a id="mdl-gradient-based-optimization-newton-s-method-and-its-computational-cost-1" name="mdl-gradient-based-optimization-newton-s-method-and-its-computational-cost-1"></a>

```python
rng = np.random.default_rng()
n, d, nu = 200, 5, 0.1
w_true = np.array([1.0, -2.0, 1.5, 0.0, 2.0])
X = rng.normal(size=(n, d))
y = np.where(rng.random(n) < 1 / (1 + np.exp(-X @ w_true)), 1.0, -1.0)

def loss(w, X, y, nu):
    return np.logaddexp(0, -y * (X @ w)).mean() + nu / 2 * (w @ w)

def grad_rows(w, X, y, nu):                   # row i: gradient of example i
    s = 1 / (1 + np.exp(y * (X @ w)))         # sigmoid(-y_i x_i^T w)
    return -(y * s)[:, None] * X + nu * w

w_star = np.zeros(d)
for _ in range(4000):                         # full-batch reference optimum
    w_star = w_star - 0.5 * grad_rows(w_star, X, y, nu).mean(axis=0)
```

We can now test both predictions directly. On our running quadratic
$\mathrm{diag}(1, 1000)$, a single Newton step should replace the
$\log 10^6/\log(1001/999) \approx 6{,}908$ steps required by gradient descent
at its optimal fixed step size ([Momentum and Acceleration](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-momentum-acceleration)).
On the non-quadratic logistic loss, the exponent of the gradient norm should
roughly double at every iteration once the local phase begins.

<a id="gradient-based-optimization-newton" name="gradient-based-optimization-newton"></a>

```python
A2 = np.diag([1.0, 1000.0])                   # the running example, kappa = 1000
x = np.array([1.0, 1.0])
x_new = x - np.linalg.solve(A2, A2 @ x)       # one Newton step
rate = (1000 - 1) / (1000 + 1)
print(f'Newton on the quadratic: |x_1| = {np.linalg.norm(x_new):.1e} after one step')
print(f'GD at the optimal step contracts by {rate:.4f}; it needs '
      f'{int(np.ceil(np.log(1e-6) / np.log(rate)))} steps for |x_k| <= 1e-6 |x_0|')
w = np.zeros(d)                               # Newton on the logistic loss
for it in range(6):
    s = 1 / (1 + np.exp(y * (X @ w)))
    g = grad_rows(w, X, y, nu).mean(axis=0)
    hess = (X * (s * (1 - s))[:, None]).T @ X / n + nu * np.eye(d)
    w = w - np.linalg.solve(hess, g)
    print(f'Newton iteration {it + 1}:  |grad| = {np.linalg.norm(g):.1e}')
print(f'max |w - w_star| = {np.abs(w - w_star).max():.1e}')
```

Both predictions hold. On the quadratic, a single Newton step drives the
error to zero, whereas optimal fixed-step gradient descent contracts by only
$0.998$ per step and requires $6{,}908$ iterations. On the logistic loss, the
gradient norm starts at a few tenths and drops below $10^{-8}$ by the fifth
iteration, its exponent roughly doubling once it becomes small. After just
six iterations, Newton's iterate agrees with the reference optimum to roughly
$10^{-15}$, matching the precision of the reference itself. Six linear solves
have accomplished what took $4{,}000$ gradient steps.

#### The Cost of a Step <a id="the-cost-of-a-step" name="the-cost-of-a-step"></a>

Unfortunately, comparing iteration counts alone flatters Newton's method. The
Hessian contains $d^2$ entries, and solving the linear system in
[Eq. 35.2.2](#eq_mdl-opt-newton-step) generally requires $O(d^3)$ operations per
step. For $d = 5$ this cost is negligible, but for a neural network with even
a modest $10^8$ parameters, the Hessian has $10^{16}$ entries, ruling out
exact Newton's method before the first step is ever taken
([Second-Order Steps and Newton's Method](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_gd-newton)). Practical alternatives either approximate the
Hessian from gradients, as in the quasi-Newton methods below, or use cheap
diagonal and structured preconditioners
([Section 35.5](32_chapter_mdl-optimization-05-adaptive-methods.md#sec_mdl-adaptive-stochastic-methods)).

#### Saddle Points <a id="saddle-points" name="saddle-points"></a>

Computational cost is not the only drawback of Newton's method, nor is it the
most instructive one. Because the Newton step solves $\nabla m_k = \mathbf{0}$,
it jumps to the stationary point of the quadratic model whether that point is
a minimum, a maximum, or a saddle. Return to the function
$f(x, y) = \tfrac12 x^2 + \cos y$ from
[Section 35.1](32_chapter_mdl-optimization-01-notation.md#sec_mdl-gradient-based-optimization), which has a saddle at the
origin and a minimum of $-1$ at $(0, \pi)$, and start at $(0.5, 0.3)$. Here
the gradient is $(0.5, -\sin 0.3) = (0.5, -0.296)$, and the Hessian
$\mathrm{diag}(1, -\cos 0.3) = \mathrm{diag}(1, -0.955)$ is indefinite: the
surface curves upward along $x$ and downward along $y$. Which way does a
Newton step move $y$ from this point, compared with a plain gradient step of
size $\eta = 1$?

<a id="mdl-gradient-based-optimization-newton-s-method-1" name="mdl-gradient-based-optimization-newton-s-method-1"></a>

```python
def f_s(v):
    return 0.5 * v[0]**2 + np.cos(v[1])

def grad_s(v):
    return np.array([v[0], -np.sin(v[1])])

def hess_s(v):
    return np.diag([1.0, -np.cos(v[1])])

x_n = x_g = np.array([0.5, 0.3])
ys_n, ys_g = [], []
for _ in range(6):
    x_n = x_n - np.linalg.solve(hess_s(x_n), grad_s(x_n))    # Newton
    x_g = x_g - 1.0 * grad_s(x_g)                            # GD, eta = 1
    ys_n.append(x_n[1])
    ys_g.append(x_g[1])
print('Newton y:', np.array(ys_n[:3]), f'  f = {f_s(x_n):.4f}')
print('GD     y:', np.array(ys_g).round(4), f'  f = {f_s(x_g):.4f}')
```

Newton's first step sends $x$ to $0$ and $y$ to $0.3 - \tan 0.3 = -0.0093$;
the second sends $y$ to $2.7 \times 10^{-7}$. We are seeing Newton's rapid
local convergence (here even cubic, since $y - \tan y \approx -y^3/3$), driving
the iterate straight into the saddle $(0, 0)$ with $f = 1$. Gradient descent
moves $y$ in the opposite direction, through $0.60$, $1.16$, $2.07$, $2.95$,
$3.140$, and $3.1416$, reaching the minimum $(0, \pi)$ with $f = -1$. The
richer model has led to the worse point. Because the curvature along $y$ is
negative, the stationary point of the quadratic model is a saddle, and
Newton's method is blind to the difference between a saddle and a minimum.
A trust region ([Trust Regions](#subsec_mdl-trust-region)) fixes this flaw.

### Quasi-Newton Methods <a id="quasi-newton-methods" name="quasi-newton-methods"></a>

Newton's method requires explicit second derivatives. Can we instead infer
curvature from the gradients we are already computing? When the gradient
changes rapidly along a step, the objective must have large curvature in that
direction. An optimizer that records these changes can gradually assemble a
model of the Hessian without ever evaluating a second derivative.

#### The Secant Method <a id="the-secant-method" name="the-secant-method"></a>

In one dimension the idea is immediate: the slope of the chord connecting
the last two gradients estimates $f''$,

$$
h_k = \frac{f'(x_k) - f'(x_{k-1})}{x_k - x_{k-1}},
\qquad
x_{k+1} = x_k - \frac{f'(x_k)}{h_k}.
$$

This is the **secant method**, which is simply Newton's step with $f''(x_k)$
replaced by a finite difference of gradients. Consider $f(x) = e^x - 2x$,
whose minimizer is $\log 2 \approx 0.6931$, starting from $x_0 = 0$ and
$x_1 = 1$. The first secant slope is $h_1 = (e - 2) - (1 - 2) = e - 1 \approx 1.718$,
giving $x_2 = 1 - (e - 2)/1.718 \approx 0.582$. From there the errors shrink
as $1.1 \times 10^{-1}$, $1.6 \times 10^{-2}$, $9.3 \times 10^{-4}$,
$7.7 \times 10^{-6}$, and $3.6 \times 10^{-9}$. Each error is roughly half
the product of the previous two (the factor of one-half comes from
$f'''/(2f'')$ at the minimizer), so the number of correct digits grows by a
factor approaching $1.6$ per step. That is slightly slower than Newton's
factor of $2$, yet each iteration requires only a single gradient evaluation
and no second derivative. On a one-dimensional quadratic
$\tfrac{\lambda}{2}x^2$, the secant slope equals $\lambda$ exactly, and the
step from $x_1$ lands directly on the minimizer.

In $d$ dimensions, the analogous secant condition is a single vector
equation, which is far from enough to pin down a $d \times d$ matrix: one
step reveals curvature along one direction only. We need a principled rule to
fill in the remaining directions.

#### BFGS <a id="subsec_mdl-quasi-newton" name="subsec_mdl-quasi-newton"></a>

A **quasi-Newton** method maintains an approximation $\mathbf{M}_k$ to the
inverse Hessian and updates it after each step using the observed change in
the gradient. After moving from $\mathbf{x}_k$ to $\mathbf{x}_{k+1}$, we
record the secant pair

$$
\mathbf s_k=\mathbf x_{k+1}-\mathbf x_k,
\qquad
\mathbf y_k=\nabla f(\mathbf x_{k+1})-\nabla f(\mathbf x_k).
$$

On a quadratic $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, the gradient
difference satisfies $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$, so the true
inverse Hessian maps $\mathbf{y}_k$ back to $\mathbf{s}_k$. We require the
updated approximation $\mathbf{M}_{k+1}$ to obey the same **secant
equation**:

$$
\mathbf{M}_{k+1}\\,\mathbf{y}_k = \mathbf{s}_k .
$$

<p align="right">(35.2.4)</p>

<a id="eq_mdl-opt-secant" name="eq_mdl-opt-secant"></a>

Among all symmetric matrices satisfying [Eq. 35.2.4](#eq_mdl-opt-secant), **BFGS**
(named after Broyden, Fletcher, Goldfarb, and Shanno) chooses the one closest
to the previous estimate $\mathbf{M}_k$ in a suitably weighted Frobenius
norm:

$$
\mathbf{M}_{k+1}
=(\mathbf{I}-\gamma_k\mathbf s_k\mathbf y_k^\top)\\,\mathbf{M}_k\\,
 (\mathbf{I}-\gamma_k\mathbf y_k\mathbf s_k^\top)
 +\gamma_k\mathbf s_k\mathbf s_k^\top,
\qquad
\gamma_k=\frac{1}{\mathbf y_k^\top\mathbf s_k}.
$$

<p align="right">(35.2.5)</p>

<a id="eq_mdl-opt-bfgs" name="eq_mdl-opt-bfgs"></a>

Even without deriving [Eq. 35.2.5](#eq_mdl-opt-bfgs), we can read off how it works
(dropping the index $k$ on the pair for clarity). The right factor
$\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top$ sends $\mathbf{y}$ to zero,
because $\gamma\\,\mathbf{s}^\top\mathbf{y} = 1$, while leaving every vector
orthogonal to $\mathbf{s}$ untouched. Thus the first term erases what
$\mathbf{M}_k$ previously predicted along $\mathbf{y}$, and the second term
writes in the new observation:
$\mathbf{M}_{k+1}\mathbf{y} = \gamma\\,\mathbf{s}\\,(\mathbf{s}^\top\mathbf{y}) = \mathbf{s}$,
satisfying the secant equation.

Just as importantly, the update preserves positive definiteness, ensuring
that the next search direction $-\mathbf{M}_{k+1}\nabla f(\mathbf{x}_{k+1})$
remains a descent direction. For any nonzero vector $\mathbf{z}$, set
$\mathbf{w} = (\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top)\mathbf{z}$, so
that
$\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + \gamma(\mathbf{s}^\top\mathbf{z})^2$.
When $\mathbf{M}_k \succ 0$ and $\gamma \gt  0$, both terms are nonnegative and
cannot vanish simultaneously: $\mathbf{w} = \mathbf{0}$ forces
$\mathbf{z} = \gamma(\mathbf{s}^\top\mathbf{z})\\,\mathbf{y}$, which requires
$\mathbf{s}^\top\mathbf{z} \neq 0$. The requirement $\gamma \gt  0$ is the
**curvature condition** $\mathbf{y}_k^\top\mathbf{s}_k \gt  0$, meaning that the
directional slope increased along the step. It holds automatically on any
strictly convex objective; on general objectives, the line search enforces it
via a second check known as the Wolfe condition (Nocedal & Wright, 2006).

How quickly do secant pairs reconstruct the true curvature? Let us run BFGS
from $(1, 1)$ on the two-dimensional quadratic $\mathrm{diag}(1, 10)$,
starting with $\mathbf{M}_0 = \mathbf{I}$ and using the exact line search
$\alpha = -\mathbf{g}^\top\mathbf{p}/(\mathbf{p}^\top\mathbf{A}\mathbf{p})$,
and inspect both $\mathbf{x}$ and $\mathbf{M}$ after each step.

<a id="mdl-gradient-based-optimization-bfgs-1" name="mdl-gradient-based-optimization-bfgs-1"></a>

```python
def bfgs_update(M, s, y):
    gamma = 1.0 / (y @ s)
    V = np.eye(len(s)) - gamma * np.outer(s, y)
    return V @ M @ V.T + gamma * np.outer(s, s)

A = np.diag([1.0, 10.0])
x, M = np.array([1.0, 1.0]), np.eye(2)
for k in range(2):
    g = A @ x
    p = -M @ g
    alpha = -(g @ p) / (p @ A @ p)            # exact line search
    s = alpha * p
    M = bfgs_update(M, s, A @ s)              # y = A s on a quadratic
    x = x + s
    print(f'step {k + 1}: x = {x.round(4)},  M = {M.round(4).tolist()}')
print(f'A^-1 = {np.linalg.inv(A).tolist()},  '
      f'max |M_2 - A^-1| = {np.abs(M - np.linalg.inv(A)).max():.0e}')
```

After a single step, $\mathbf{M}_1 \approx \mathrm{diag}(1.009, 0.100)$ is
already close to $\mathbf{A}^{-1}$ along the steep direction it has just
probed. After the second step, $\mathbf{M}_2 = \mathbf{A}^{-1}$ up to
floating-point rounding and $\mathbf{x}_2 = \mathbf{0}$. This two-dimensional
behavior generalizes cleanly: on any $d$-dimensional positive definite
quadratic with exact line searches, each secant equation remains satisfied
after subsequent updates, and the steps are mutually $\mathbf{A}$-conjugate
($\mathbf{s}_i^\top\mathbf{A}\mathbf{s}_j = 0$ for $i \neq j$). After $d$
steps, $\mathbf{M}_d\mathbf{A} = \mathbf{I}$ and BFGS reaches the exact
minimizer (exercise
[BFGS on a quadratic](#ex_mdl-gradient-based-optimization-bfgs-quadratic)).

Finite termination, however, holds specifically for quadratics with exact
line searches and should not be taken as a general guarantee. On non-quadratic
objectives, line searches are inexact, the true Hessian varies from step to
step, and stochastic gradients corrupt $\mathbf{y}_k$: the difference between
two minibatch gradients is often dominated by sampling noise rather than
curvature. In addition, full BFGS stores a dense $d \times d$ matrix.
**L-BFGS** avoids that memory cost by retaining only the $m$ most recent
secant pairs and applying the resulting inverse-Hessian approximation (a
scaled identity plus a correction of rank at most $2m$) in $O(md)$ time and
memory (Liu & Nocedal, 1989). It works very well on deterministic,
medium-scale problems, though it remains awkward when fresh minibatch noise
makes gradient differences unreliable.

### Trust Regions <a id="subsec_mdl-trust-region" name="subsec_mdl-trust-region"></a>

Newton's method went astray at $(0.5, 0.3)$ because it trusted its local
quadratic model across the entire space. That model was built from derivatives
at a single point and accurately reflects $f$ only nearby. A trust-region
method takes this limitation literally: it keeps the full curvature
information, including directions of negative curvature, and instead bounds the
step to a region where the model can be trusted.

#### The Subproblem <a id="the-subproblem" name="the-subproblem"></a>

At $(0.5, 0.3)$, the quadratic model of $\tfrac12 x^2 + \cos y$ has
curvature $-0.955$ along $y$. Because it curves downward without bound,
asking for its unconstrained minimum makes no sense. A **trust-region
method** instead minimizes the quadratic model inside a ball of radius
$\Delta_k$, which represents how far we believe the approximation holds:

$$
\min_{\\|\mathbf p\\|\le\Delta_k}
 m_k(\mathbf p)
 =f(\mathbf x_k)+\nabla f(\mathbf x_k)^\top\mathbf p
  +\tfrac12\mathbf p^\top \mathbf{B}_k\mathbf p.
$$

<p align="right">(35.2.6)</p>

<a id="eq_mdl-opt-trust-region" name="eq_mdl-opt-trust-region"></a>

Here $\mathbf{B}_k$ is either the exact Hessian or a symmetric approximation
to it. Restricting $\mathbf{p}$ to a closed ball guarantees that a minimizer
exists even when $\mathbf{B}_k$ has negative eigenvalues, because any
continuous function achieves a minimum on a compact set. Better still, the
exact solutions of this constrained problem have a clean characterization.

**Proposition (solution of the subproblem).** *A step $\mathbf{p}$ with
$\\|\mathbf{p}\\| \le \Delta$ solves [Eq. 35.2.6](#eq_mdl-opt-trust-region) if and only
if there is a $\tau \ge 0$ with*

$$
(\mathbf{B} + \tau\mathbf{I})\\,\mathbf{p} = -\mathbf{g},
\qquad \mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0},
\qquad \tau\\,(\Delta - \\|\mathbf{p}\\|) = 0.
$$

This result is Theorem 4.1 of Nocedal & Wright (2006); exercise
[Trust region at a saddle](#ex_mdl-gradient-based-optimization-trust-region-saddle) proves the
sufficiency of these conditions. Geometrically, the trust region adds a
uniform shift $\tau$ to every eigenvalue of $\mathbf{B}$, just enough to
make the shifted quadratic convex. Two cases arise. When $\mathbf{B}$ is
positive definite and the unconstrained Newton step already lies inside the
ball, we have $\tau = 0$ and simply take the Newton step. Otherwise the
solution lies on the boundary $\\|\mathbf{p}\\| = \Delta$, and $\tau$ is the
root of the scalar equation
$\\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\\| = \Delta$ over
$\tau \gt  -\lambda_{\min}(\mathbf{B})$, where the left-hand side decreases
strictly as $\tau$ grows.

This scalar equation fails to have a root only in the degenerate *hard case*,
when $\mathbf{g}$ is orthogonal to the eigenvectors associated with the
smallest eigenvalue of $\mathbf{B}$ (explored in part d of exercise
[Trust region at a saddle](#ex_mdl-gradient-based-optimization-trust-region-saddle)). As we will
see in [Section 35.6](32_chapter_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality), the shift $\tau$
is simply the Lagrange multiplier enforcing the constraint
$\tfrac12\\|\mathbf{p}\\|^2 \le \tfrac12\Delta^2$.

Between iterations, the radius $\Delta_k$ adapts according to how accurately
the model predicted the actual drop in $f$. After solving
[Eq. 35.2.6](#eq_mdl-opt-trust-region), we form the ratio of actual decrease to
predicted decrease:

$$
r_k=
\frac{f(\mathbf x_k)-f(\mathbf x_k+\mathbf p_k)}
     {m_k(\mathbf 0)-m_k(\mathbf p_k)}.
$$

<p align="right">(35.2.7)</p>

<a id="eq_mdl-opt-trust-ratio" name="eq_mdl-opt-trust-ratio"></a>

A ratio near $1$ indicates that the quadratic model matched the objective
well. In the implementation below, we accept the step whenever $r_k \gt  0.1$.
Independently, we shrink the radius to $\Delta \leftarrow \Delta/4$ whenever
$r_k \lt  \tfrac14$, and we double it when $r_k \gt  \tfrac34$ and the step hit
the boundary $\\|\mathbf{p}_k\\| = \Delta_k$.

#### The Trust-Region Step at a Saddle <a id="the-trust-region-step-at-a-saddle" name="the-trust-region-step-at-a-saddle"></a>

Let us work out one trust-region step at $(0.5, 0.3)$ by hand with
$\Delta = 0.5$. At this point $\mathbf{g} = (0.5, -0.296)$ and
$\mathbf{B} = \mathrm{diag}(1, -0.955)$. Making
$\mathbf{B} + \tau\mathbf{I}$ positive semidefinite requires
$\tau \ge 0.955$, so $\tau = 0$ is impossible and the step must lie on the
boundary of the ball. The optimality system gives
$(1 + \tau)p_1 = -0.5$ and $(\tau - 0.955)p_2 = 0.296$ subject to
$p_1^2 + p_2^2 = 0.25$, whose solution is $\tau \approx 1.60$ and
$\mathbf{p} \approx (-0.19, 0.46)$. Moving to $(0.31, 0.76)$ lowers $f$ from
$1.080$ to $0.771$. Because the model predicted a decrease of $0.316$ and
the actual decrease is $0.309$, the ratio is $r = 0.98$, so the step is
accepted and the radius doubles. Crucially, the trust-region step moves
*away* from the saddle along the negative-curvature direction where the
model drops, whereas the unconstrained Newton step $(-0.5, -0.31)$ marched
straight toward it.

To see where this subproblem solution leads over several iterations, we first
implement `tr_step(g, B, Delta)`, which returns the unconstrained Newton step
when $\mathbf{B} \succ \mathbf{0}$ and $\\|\mathbf{B}^{-1}\mathbf{g}\\| \le \Delta$,
and otherwise bisects on $\tau$ until
$\\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\\| = \Delta$:

<a id="mdl-gradient-based-optimization-the-trust-region-step-at-a-saddle-1" name="mdl-gradient-based-optimization-the-trust-region-step-at-a-saddle-1"></a>

```python
def tr_step(g, B, Delta):
    """Minimize g p + p B p / 2 over |p| <= Delta; return (p, tau)."""
    eig_min = np.linalg.eigvalsh(B).min()
    if eig_min > 0 and np.linalg.norm(np.linalg.solve(B, -g)) <= Delta:
        return np.linalg.solve(B, -g), 0.0     # Newton step fits: tau = 0
    lo = hi = max(0.0, -eig_min)
    hi += 1e3
    for _ in range(100):                       # bisection for |p(tau)| = Delta
        tau = (lo + hi) / 2
        p = np.linalg.solve(B + tau * np.eye(len(g)), -g)
        lo, hi = (tau, hi) if np.linalg.norm(p) > Delta else (lo, tau)
    return p, tau
```

Starting from $\mathbf{x} = (0.5, 0.3)$ with $\Delta = 0.5$, we now run six
trust-region iterations on $f_s$, printing the iterate, objective value, step
norm $\\|\mathbf{p}\\|$, shift $\tau$, agreement ratio $r$, and radius $\Delta$
at each step:

<a id="mdl-gradient-based-optimization-the-trust-region-step-at-a-saddle-2" name="mdl-gradient-based-optimization-the-trust-region-step-at-a-saddle-2"></a>

```python
x, Delta = np.array([0.5, 0.3]), 0.5
print(' k        x            f      |p|    tau      r  Delta')
for k in range(6):
    g, B = grad_s(x), hess_s(x)
    p, tau = tr_step(g, B, Delta)
    r = (f_s(x) - f_s(x + p)) / -(g @ p + 0.5 * p @ B @ p)
    print(f'{k:2d} ({x[0]:6.3f},{x[1]:6.3f}) {f_s(x):7.4f} '
          f'{np.linalg.norm(p):6.3f} {tau:6.3f} {r:6.2f} {Delta:5.2f}')
    if r > 0.1:                                # accept the step
        x = x + p
    if r < 0.25:
        Delta /= 4                             # poor prediction: shrink
    elif r > 0.75 and np.linalg.norm(p) > 0.99 * Delta:
        Delta *= 2                             # good, and on the boundary
print(f'final x = ({x[0]:.4f}, {x[1]:.4f}),  f = {f_s(x):.4f}')
```

The first row matches our hand calculation. The radius doubles from $0.5$ to
$1$ and then to $2$, while the third step (with ratio $0.41$) is accepted
without changing the radius. By the third iterate, $(0.18, 1.75)$, the
algorithm has entered the basin where the Hessian is positive definite. From
the next iterate on, the unconstrained Newton step fits inside the trust-region
ball with $\tau = 0$, so the method seamlessly turns into Newton's method and
converges quadratically to the minimum $(0, \pi)$ with $f = -1$. Six
iterations are enough; [Figure: Newton's method and a trust-region method from $(0.5,0.3)$ on…](#fig_mdl-opt-trust-region-saddle) contrasts
both trajectories.

![Newton's method and a trust-region method from $(0.5,0.3)$ on $\tfrac12 x^2 + \cos y$, where the Hessian is $\mathrm{diag}(1,-0.96)$. (a) The local quadratic model forms a saddle surface: Newton's step moves to its stationary point, whereas minimizing the model over the ball of radius $\Delta = 0.5$ follows the negative-curvature direction away from the saddle. (b) Newton's method converges quadratically to the saddle $(0,0)$ with $f = 1$, while the trust-region method (shown with its initial radius) reaches the minimum $(0,\pi)$ with $f = -1$ in six steps as its radius expands through $0.5, 1, 2$.](img/mdl-opt-trust-region-saddle.svg)

<a id="fig_mdl-opt-trust-region-saddle" name="fig_mdl-opt-trust-region-saddle"></a>

Solving the trust-region subproblem exactly requires factoring
$\mathbf{B}_k + \tau\mathbf{I}$ for each trial value of $\tau$. Large-scale
implementations instead solve it approximately using Hessian--vector
products, each costing roughly the same as a single gradient evaluation
([Section 34.5](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus-autodiff)). Even with that speedup, neither
BFGS nor trust-region methods replace stochastic gradient descent on large,
noisy deep learning objectives.

The saddle of $\tfrac12 x^2 + \cos y$ has now tripped up two optimizers:
gradient descent stalled at it from a start on the line $y = 0$, and Newton's
method ran straight into it from a generic one. A
trust region escapes, but only by checking each local model against the true
objective. Yet there is a large class of functions where none of these
precautions are needed: functions with no saddles, no spurious basins, and
where every stationary point is a global minimum. Identifying those
functions is the subject of [Section 35.3](#sec_mdl-convexity).

### Summary <a id="summary-2" name="summary-2"></a>

Newton's method minimizes a local quadratic model of $f$ at each iterate. It
solves any positive definite quadratic in a single step regardless of the
condition number, and near a minimizer with a positive definite,
Lipschitz-continuous Hessian it squares the error at every iteration. That
speed comes with two obstacles: each step requires $O(d^2)$ memory and
$O(d^3)$ operations, far beyond what a neural network can afford, and the
unconstrained step is attracted to saddle points just as strongly as to
minima. BFGS avoids explicit second derivatives by reconstructing the inverse
Hessian from past step and gradient differences, recovering it completely in
$d$ steps on a $d$-dimensional quadratic. Trust-region methods make any
quadratic model safe to use by confining each step to a ball, comparing the
predicted and actual decreases in $f$, and expanding or shrinking the ball
accordingly.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_mdl-gradient-based-optimization-newton-show-that-any" name="ex_mdl-gradient-based-optimization-newton-show-that-any"></a>**Reparametrization and preconditioning.** Let $\mathbf{T}$ be an invertible
   matrix and $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$, so that
   $\mathbf{x} = \mathbf{T}\mathbf{y}$ is a change of coordinates.
    1. Express $\nabla h$ and $\nabla^2 h$ through the derivatives of $f$.
       Show that Newton's iterates [Eq. 35.2.2](#eq_mdl-opt-newton-step) for $h$,
       started at $\mathbf{y}_0 = \mathbf{T}^{-1}\mathbf{x}_0$, satisfy
       $\mathbf{y}_k = \mathbf{T}^{-1}\mathbf{x}_k$, where $\mathbf{x}_k$ are
       Newton's iterates for $f$.
    1. Run gradient descent with step $\eta$ on $h$ and map every iterate
       back by $\mathbf{x}_k = \mathbf{T}\mathbf{y}_k$. Show that the mapped iterates
       follow $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\\, \mathbf{P}^{-1} \nabla f(\mathbf{x}_k)$
       for a positive definite matrix $\mathbf{P}$, and find $\mathbf{P}$. By
       problem [Preconditioned descent directions](32_chapter_mdl-optimization-01-notation.md#ex_mdl-gradient-based-optimization-show-that-is-de)b
       this direction is the steepest one in the norm $\\|\cdot\\|_{\mathbf{P}}$.
       What is $\\|\mathbf{x}\\|_{\mathbf{P}}$ in the coordinates $\mathbf{y}$?
    1. For $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top \mathbf{A}\\,\mathbf{x}$ with
       $\mathbf{A} = \mathrm{diag}(1, 1000)$, the $\kappa = 1000$ quadratic of the
       Newton subsection, find a diagonal $\mathbf{T}$ for which gradient
       descent on $h$ with $\eta = 1$ reaches the minimizer in one step. What
       does constructing such a $\mathbf{T}$ require for a general positive
       definite $\mathbf{A}$?

1. <a id="ex_mdl-gradient-based-optimization-bfgs-quadratic" name="ex_mdl-gradient-based-optimization-bfgs-quadratic"></a>[code] **BFGS on a quadratic.** ● Let
   $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} - \mathbf{b}^\top\mathbf{x}$
   with $\mathbf{A}$ positive definite, and run BFGS
   [Eq. 35.2.5](#eq_mdl-opt-bfgs) with exact line searches from
   $\mathbf{M}_0 = \mathbf{I}$.
    1. Show that an exact line search along $\mathbf{p}_k$ gives
       $\nabla f(\mathbf{x}_{k+1})^\top\mathbf{p}_k = 0$, and that
       $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$.
    1. Show the hereditary property: if $\mathbf{M}_k\mathbf{y}_j = \mathbf{s}_j$
       for all $j \lt  k$ and the steps $\mathbf{s}_0, \ldots, \mathbf{s}_{k-1}$,
       $\mathbf{s}_k$ are $\mathbf{A}$-conjugate, then
       $\mathbf{M}_{k+1}\mathbf{y}_j = \mathbf{s}_j$ for all $j \le k$. (Hint:
       $\mathbf{s}_j^\top\mathbf{y}_k = \mathbf{s}_j^\top\mathbf{A}\mathbf{s}_k = 0$
       for $j \lt  k$.) Conclude that after $d$ linearly independent steps
       $\mathbf{M}_d\mathbf{A} = \mathbf{I}$.
    1. Run the BFGS loop of the text in $d = 6$ dimensions, on a randomly
       rotated quadratic with eigenvalues from $1$ to $1000$. Print
       $\max_{j \le k}\\|\mathbf{M}_{k+1}\mathbf{y}_j - \mathbf{s}_j\\|$
       after each step, and confirm that it stays at rounding level and that
       $\mathbf{M}_6 = \mathbf{A}^{-1}$. How far from the minimizer is
       gradient descent at its best fixed step after the same six
       gradients?
    1. The symmetric rank-one update
       $\mathbf{M}_{k+1} = \mathbf{M}_k + \frac{(\mathbf{s} - \mathbf{M}_k\mathbf{y})(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top}{(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top\mathbf{y}}$
       also satisfies the secant equation. Show by a $2 \times 2$ example that
       it need not stay positive definite even when $\mathbf{y}^\top\mathbf{s} \gt  0$,
       and say which of the two checks in the text fails for it.

1. <a id="ex_mdl-gradient-based-optimization-trust-region-saddle" name="ex_mdl-gradient-based-optimization-trust-region-saddle"></a>[code] **Trust region at a saddle.** ● Consider the model
   $m(\mathbf{p}) = \mathbf{g}^\top\mathbf{p} + \tfrac12\mathbf{p}^\top\mathbf{B}\mathbf{p}$
   with $\mathbf{B} = \mathrm{diag}(1, -1)$ and
   $\mathbf{g} = (\tfrac12, -\tfrac{3}{10})$.
    1. Show that $m$ is unbounded below on $\mathbb{R}^2$ and that the Newton
       point $-\mathbf{B}^{-1}\mathbf{g} = (-\tfrac12, -\tfrac{3}{10})$ is a
       saddle of $m$, not a minimum.
    1. Prove that the conditions of the subproblem proposition are
       sufficient: if $(\mathbf{B} + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}$
       with $\tau \ge 0$, $\mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}$, and
       $\tau(\Delta - \\|\mathbf{p}\\|) = 0$, then every $\\|\mathbf{q}\\| \le \Delta$
       satisfies
       $m(\mathbf{q}) \ge m(\mathbf{p}) + \tfrac{\tau}{2}(\\|\mathbf{p}\\|^2 - \\|\mathbf{q}\\|^2) \ge m(\mathbf{p})$.
       (Hint: expand $m(\mathbf{q}) - m(\mathbf{p})$ around $\mathbf{p}$ and use
       $\mathbf{g} = -(\mathbf{B} + \tau\mathbf{I})\mathbf{p}$.)
    1. For $\Delta = \tfrac12$ find $\tau \ge 1$ by bisection on
       $\\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\\| = \Delta$ (the answer
       is $\tau \approx 1.65$, $\mathbf{p} \approx (-0.19, 0.46)$), and check
       that the step increases the coordinate with negative curvature while
       the Newton step decreases it.
    1. Replace $\mathbf{g}$ by $(\tfrac12, 0)$. Show that
       $\\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\\| = \tfrac12/(1 + \tau) \le \tfrac14$
       for all $\tau \gt  1$, so the boundary equation has no solution with
       $\tau \gt  1$. Find the minimizers on the ball directly (they have
       $\tau = 1$ and $p_2 = \pm\sqrt{\Delta^2 - p_1^2}$), and explain in one
       sentence what the ball does with a direction of negative curvature that
       the gradient does not see.

[Discussions](https://d2l.discourse.group/t/36879)

## Convexity <a id="sec_mdl-convexity" name="sec_mdl-convexity"></a>

When a training run finishes, we usually know only one thing about the point
where it stopped: the loss no longer decreases there. Gradient descent with a
safe step size reliably reaches such a point, where the gradient is nearly zero
([Section 35.1](32_chapter_mdl-optimization-01-notation.md#sec_mdl-gradient-based-optimization)), and Newton's method gets there
faster, even when the stationary point turns out to be a saddle
([Section 35.2](#sec_mdl-curvature-methods)). Neither guarantee tells us whether a
much better point is hiding somewhere else. In this section we ask when a
stationary point is actually the best point available, and how quickly gradient
descent converges to it.

A simple one-dimensional experiment shows that this is not an idle question.
Suppose we run the exact same gradient-descent loop from $500$ random starting
points, first on the bowl $f(x) = (x - \tfrac12)^2$ and then on the tilted
double well $\phi(x) = (x^2 - 1)^2 + x/2$. On the bowl, every single run lands
at the same minimizer. On the double well, nearly half of the runs get trapped
in a shallower valley whose loss sits almost a full unit above the global
minimum. Those stranded runs still have zero gradient—which is all that a
stationarity guarantee promises—and looking at the gradient alone gives no hint
that a deeper valley exists nearby.

The difference between the two functions comes down to a single geometric
property. Every chord drawn between two points on the bowl lies above its
graph, whereas the double well has chords that cut below the curve. Functions
whose chords always lie on or above their graph are called *convex*, and for
them our opening question has the cleanest possible answer: every local minimum
is a global minimum. The proof takes just three lines
([Local Minima Are Global](#subsec_mdl-local-global)). Underneath it lies an even more useful
fact: any tangent line to a convex function stays below the graph across the
entire domain, so local information at a single point constrains the function
everywhere. Summing this tangent bound along the iterates of gradient descent
yields convergence rates that hold from any starting point. Averaging it over a
random variable yields Jensen's inequality, a workhorse of the probability and
information-theory chapters.

We cover a fair amount of ground here, and not every result carries the same
weight. Three ideas are worth keeping at your fingertips: the tangent lower
bound, the fact that local minima are global, and the linear convergence rate
of gradient descent—whose proof relies on a single inequality that survives even
when convexity fails. We begin with convex sets and three equivalent tests for
convex functions, derive their main consequences, and assemble a short calculus
for recognizing convex losses. Since deep-network losses are not convex, we
close by asking which parts of the theory carry over to them. If you are in a
hurry, you can read the chord and tangent conditions in
[Convex Functions](#subsec_mdl-three-lenses) and jump straight to
[Consequences of Convexity](32_chapter_mdl-optimization-03-convexity.md#subsec_mdl-why-convexity-matters). Two examples will accompany us
throughout: the chapter's running quadratic $\tfrac12(x_1^2 + 1000\\,x_2^2)$ for
measuring convergence rates, and the double well $\phi$, which fails every test
of convexity we throw at it.

<a id="convexity-imports" name="convexity-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Convex Sets <a id="subsec_mdl-convex-sets" name="subsec_mdl-convex-sets"></a>

Because convex functions are defined along line segments between points of
their domain, we start with the sets those points live in. The domain of a
loss, the feasible region of a constrained problem, and the set of all
minimizers are all sets. Fortunately, we need only a short toolkit: one
definition, three standard families of examples, and one rule for building new
convex sets from old ones.

#### Definition and Examples <a id="definition-and-examples" name="definition-and-examples"></a>

Geometrically, a set is convex if the straight line segment connecting any two
of its points stays entirely inside the set. Formally, a set
$C \subseteq \mathbb{R}^d$ of $d$-dimensional points is **convex** if

$$
\theta \mathbf{x} + (1 - \theta)\\, \mathbf{y} \in C
\qquad \textrm{for all } \mathbf{x}, \mathbf{y} \in C \textrm{ and all } \theta \in [0, 1].
$$

<p align="right">(35.3.1)</p>

<a id="eq_mdl-opt-convex-set" name="eq_mdl-opt-convex-set"></a>

As $\theta$ moves from $1$ to $0$, the combination
$\theta\mathbf{x} + (1-\theta)\mathbf{y}$ sweeps out the line segment from
$\mathbf{x}$ to $\mathbf{y}$. [Figure: Convex versus nonconvex sets](#fig_mdl-opt-convex-vs-nonconvex-set)
contrasts a convex set with a nonconvex crescent and illustrates the two convex
sets that appear most often in deep learning: the probability simplex and a
half-space.

![Convex versus nonconvex sets. Left: a convex set, where the segment between any two points stays inside. Middle: a nonconvex crescent, where a chord between two of its points passes outside the set. Right: the probability simplex $\\{\mathbf{p}\succeq0,\ \mathbf{1}^\top\mathbf{p}=1\\}$ and a half-space $\\{\mathbf{x}:\mathbf{a}^\top\mathbf{x}\leq b\\}$, both convex.](img/mdl-opt-convex-vs-nonconvex-set.svg)

<a id="fig_mdl-opt-convex-vs-nonconvex-set" name="fig_mdl-opt-convex-vs-nonconvex-set"></a>

To see what the definition rules out, consider the annulus
$\\{\mathbf{x} : 1 \le \\|\mathbf{x}\\| \le 2\\}$. It contains both
$(\tfrac32, 0)$ and $(-\tfrac32, 0)$, yet their midpoint is the origin, which
lies in the hole. A single missing midpoint is enough to violate
[Eq. 35.3.1](#eq_mdl-opt-convex-set).

Three families of convex sets cover almost everything we meet in this chapter.
First, any hyperplane $\\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\\}$ and any
half-space $\\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\\}$ are convex
because $\mathbf{a}^\top\mathbf{x}$ is linear: a weighted average of two
numbers equal to $b$ (or at most $b$) is again equal to $b$ (or at most $b$).
Second, any norm ball $\\{\mathbf{x} : \\|\mathbf{x}\\| \le r\\}$ is convex by the
triangle inequality and homogeneity,
$\\|\theta\mathbf{x} + (1-\theta)\mathbf{y}\\| \le \theta\\|\mathbf{x}\\| + (1-\theta)\\|\mathbf{y}\\| \le r$.
This single check covers both the $\ell_2$ balls of weight decay and gradient
clipping and the $\ell_1$ balls of sparsity-inducing regularization. Third is
the probability simplex
$\Delta = \\{\mathbf{p} \in \mathbb{R}^d : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\\}$,
where $\mathbf{p} \succeq 0$ means every entry is nonnegative. Attention
weights, class probabilities, and mixture weights all live on $\Delta$, and its
convexity follows immediately from our next rule.

#### New Convex Sets from Old <a id="new-convex-sets-from-old" name="new-convex-sets-from-old"></a>

The intersection of any collection of convex sets, finite or infinite, is always
convex. If two points lie in the intersection, then they lie in every set of
the collection, so the segment between them stays inside every set and
therefore inside the intersection. Intuitively, a convex set has no dents, and
carving a dent-free set with another dent-free set cannot create one. Unions,
by contrast, have no such guarantee: $[0,1] \cup [2,3]$ is a union of two
convex intervals, yet the segment from $1$ to $2$ leaves the set.

This single intersection rule certifies two central sets at once. The
probability simplex is the intersection of one hyperplane
($\mathbf{1}^\top\mathbf{p} = 1$) with $d$ half-spaces ($-p_i \le 0$), so it is
convex. Likewise, the set of symmetric positive semidefinite (PSD) matrices is
convex because it is an intersection of infinitely many half-spaces: for each
fixed vector $\mathbf{z}$, the constraint
$\mathbf{z}^\top \mathbf{A} \mathbf{z} \ge 0$ is a single linear inequality in
the entries of $\mathbf{A}$.

We can also build a convex set from the inside out. The **convex hull** of a
set $S$ is the collection of all weighted averages $\sum_i \theta_i \mathbf{x}_i$
of points $\mathbf{x}_i \in S$ with $\theta_i \ge 0$ and $\sum_i \theta_i = 1$.
It is convex, and in fact it is the smallest convex set containing $S$
(Exercise [Convex combinations and Jensen's inequality](32_chapter_mdl-optimization-03-convexity.md#ex_mdl-convexity-prove-jensen-s-finite)). Seen this way, the
probability simplex is simply the convex hull of the standard basis vectors
$\mathbf{e}_1, \ldots, \mathbf{e}_d$: every probability distribution is a
weighted average of certainties.

### Convex Functions <a id="subsec_mdl-three-lenses" name="subsec_mdl-three-lenses"></a>

Just as a convex set has no dents, a convex function is one whose graph curves
upward without ever dipping into a second valley. We now develop three
equivalent tests for convexity—requiring zero, one, and two derivatives
respectively—followed by two refinements: strong convexity, which governs how
fast gradient descent converges, and subgradients, which handle losses with
corners. If you remember only one of the three tests, make it the second: the
tangent lower bound is the engine behind almost every proof in this section.

#### The Chord Condition <a id="the-chord-condition" name="the-chord-condition"></a>

The first test needs no derivatives at all, which means it applies just as
easily to the absolute value and the hinge loss as to smooth objectives. A
function $f : C \to \mathbb{R}$ on a convex domain $C$ is **convex** if its
graph lies on or below every chord joining two of its points:

$$
f\left(\theta \mathbf{x} + (1 - \theta)\\, \mathbf{y}\right)
\\;\le\\; \theta f(\mathbf{x}) + (1 - \theta) f(\mathbf{y})
\qquad \textrm{for all } \mathbf{x}, \mathbf{y} \in C,\ \theta \in [0, 1].
$$

<p align="right">(35.3.2)</p>

<a id="eq_mdl-opt-chord" name="eq_mdl-opt-chord"></a>

Here the left side evaluates $f$ at a point on the segment between
$\mathbf{x}$ and $\mathbf{y}$, while the right side gives the height of the
straight chord joining $(\mathbf{x}, f(\mathbf{x}))$ to
$(\mathbf{y}, f(\mathbf{y}))$ directly above that point. Let us check a
concrete case: for $f(x) = x^2$ with $x = 0$, $y = 2$, and $\theta = \tfrac12$,
the graph sits at $f(1) = 1$ while the chord sits at
$\tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$, and indeed $1 \le 2$. For arbitrary
$x$, $y$, and $\theta$, expanding the squares shows that the height gap between
chord and graph is

$$
\theta x^2 + (1-\theta) y^2 - \left(\theta x + (1-\theta) y\right)^2 = \theta(1-\theta)(x-y)^2 \\;\ge\\; 0.
$$

Thus $x^2$ is convex, with a gap that grows quadratically with the separation
between the two points. We will meet this exact expression again shortly as the
variance in Jensen's inequality.

Two nearby notions are worth naming right away. If the inequality
[Eq. 35.3.2](#eq_mdl-opt-chord) is strict whenever $\mathbf{x} \neq \mathbf{y}$ and
$\theta \in (0, 1)$, we call $f$ **strictly convex**; if $-f$ is convex, we
call $f$ **concave**. Notice that a linear function $f(x) = x$ is convex (and
concave) but not strictly convex, because every chord lies directly on its
graph. Notice also why the domain $C$ must be convex: without that requirement,
the intermediate point $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ might not even
belong to the domain where $f$ is defined.

Convex functions and convex sets are two sides of the same geometric coin. The
**epigraph** of $f$ is the region on and above its graph,
$\\{(\mathbf{x}, t) : t \ge f(\mathbf{x})\\}$. A function $f$ is convex if and
only if its epigraph is a convex set, because a chord between two points of the
epigraph stays above the graph precisely when [Eq. 35.3.2](#eq_mdl-opt-chord) holds.
Convexity also passes from functions to sets via their **sublevel sets**
$\\{\mathbf{x} \in C : f(\mathbf{x}) \le c\\}$: if $f(\mathbf{x}) \le c$ and
$f(\mathbf{y}) \le c$, the chord inequality immediately gives
$f(\theta\mathbf{x} + (1-\theta)\mathbf{y}) \le \theta c + (1-\theta) c = c$.
This is why any inequality constraint $g(\mathbf{x}) \le 0$ with a convex $g$
automatically carves out a convex feasible region.
[Figure: Epigraphs and sublevel sets](#fig_mdl-opt-epigraph-sublevel)(a) shows both sets for a parabola.

![Epigraphs and sublevel sets. (a) The epigraph of the convex function $f(x) = \tfrac12 x^2 + \tfrac14$ (shaded, continuing upward without bound) is a convex set, so the chord between any two of its points stays inside it. Cutting the epigraph at height $c$ and projecting onto the $x$-axis gives the sublevel set $\\{f \le c\\}$. (b) Every sublevel set of $f(x) = \sqrt{|x|}$ is an interval, yet the epigraph is not convex: the midpoint of the chord lies below the graph.](img/mdl-opt-epigraph-sublevel.svg)

<a id="fig_mdl-opt-epigraph-sublevel" name="fig_mdl-opt-epigraph-sublevel"></a>

Be careful, though: the converse does not hold. Every sublevel set of
$f(x) = \sqrt{|x|}$ is a convex interval $\\{|x| \le c^2\\}$, yet $f$ itself is
not convex. At $x = 0$, $y = 1$, and $\theta = \tfrac12$, the graph sits at
$\sqrt{1/2} \approx 0.71$ while the chord sits below it at $0.5$
([Figure: Epigraphs and sublevel sets](#fig_mdl-opt-epigraph-sublevel)(b)).

#### Local Minima Are Global <a id="subsec_mdl-local-global" name="subsec_mdl-local-global"></a>

Remarkably, the chord condition alone is already enough to answer the question
we posed at the opening. [Figure: (a) On a convex objective, gradient descent with a small fixed step…](#fig_mdl-opt-local-equals-global) contrasts
the two landscapes: a single basin on a convex objective versus two competing
basins on the double well.

![(a) On a convex objective, gradient descent with a small fixed step reaches the global minimizer from either start. (b) On a double well, the same update from different starts reaches different minima; the basins meet at the local maximum.](img/mdl-opt-local-equals-global.svg)

<a id="fig_mdl-opt-local-equals-global" name="fig_mdl-opt-local-equals-global"></a>

**Proposition (local minima are global).** *If $f$ is convex on a convex set
$C$, every local minimizer of $f$ on $C$ is a global minimizer.*

**Proof.** Let $\mathbf{x}^\star$ be a local minimizer and let
$\mathbf{y} \in C$ be any other point. For sufficiently small $\theta \gt  0$, the
point $\mathbf{z}_\theta = (1-\theta)\mathbf{x}^\star + \theta\mathbf{y}$ along
the segment toward $\mathbf{y}$ falls inside the neighborhood where
$\mathbf{x}^\star$ is minimal. Combining local minimality with the chord
inequality gives

$$
f(\mathbf{x}^\star) \\;\le\\; f(\mathbf{z}_\theta)
\\;\le\\; (1-\theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y}).
$$

Subtract $(1-\theta)f(\mathbf{x}^\star)$ from both sides and divide by
$\theta \gt  0$ to obtain $f(\mathbf{x}^\star) \le f(\mathbf{y})$. $\blacksquare$

The geometric picture is just as crisp: if any strictly better point
$\mathbf{y}$ existed anywhere in $C$, the chord from $\mathbf{x}^\star$ toward
$\mathbf{y}$ would slope downward immediately, forcing the graph below
$f(\mathbf{x}^\star)$ arbitrarily close to $\mathbf{x}^\star$ and contradicting
local minimality.

Let us now run the experiment from the opening and see how the proposition
plays out numerically. We apply the same gradient-descent loop (step size
$0.05$, $600$ steps) to both the bowl $(x - \tfrac12)^2$ and the double well
$\phi$, starting from the same $500$ points drawn uniformly on $[-1.5, 1.5]$.
Because the step is small, each iterate rolls downhill without hopping over the
central hump, so a run on $\phi$ should land in whichever well lies on its own
side of the local maximum. We compute that local maximum as a root of
$\phi'(x) = 4x^3 - 4x + \tfrac12$ and check whether the fraction of starts to
its right matches the fraction of runs that end in the shallower right well.

<a id="convexity-basins" name="convexity-basins"></a>

```python
def gd(grad_fn, x, eta=0.05, steps=600):
    for _ in range(steps):
        x = x - eta * grad_fn(x)
    return x

phi = lambda x: (x**2 - 1)**2 + 0.5 * x        # tilted double well
dphi = lambda x: 4 * x * (x**2 - 1) + 0.5      # its derivative
rng = np.random.default_rng()
inits = rng.uniform(-1.5, 1.5, size=500)       # 500 random starting points
bowl = gd(lambda x: 2 * (x - 0.5), inits)      # convex: (x - 1/2)^2
well = gd(dphi, inits)
left, right = well[well < 0], well[well > 0]
print(f'bowl: all {bowl.size} runs end at x = {bowl.mean():.6f}'
      f' (spread {np.ptp(bowl):.0e})')
for name, w in (('left ', left), ('right', right)):
    print(f'well, {name}: {w.size} runs, x = {w.mean():.4f}, phi = {phi(w.mean()):.4f}')
x_max = np.sort(np.roots([4, 0, -4, 0.5]).real)[1]   # local max of phi
print(f'local max at {x_max:.4f}: predicted share right {(1.5 - x_max) / 3:.3f},'
      f' observed {right.size / inits.size:.3f}')
```

On the bowl, all $500$ runs converge to $x = 0.5$ to within numerical rounding.
On the double well, the runs split cleanly into two camps: one at
$x \approx -1.0575$ with $\phi \approx -0.515$, and another at
$x \approx 0.9304$ with $\phi \approx 0.483$—nearly a full unit worse. The
local maximum separating the two basins sits at $x \approx 0.127$, so a
fraction $(1.5 - 0.127)/3 \approx 0.458$ of uniform starts fall to its right.
Across random draws, the observed share hovers within a few percentage points
of $46\\%$, matching the prediction up to the sampling noise of $500$ starts.

Both experiments ran the exact same optimizer; only the objective changed.
Convexity eliminates the second basin, though it does not by itself guarantee
that gradient descent will reach the minimizer—that still requires smoothness
and a safe step size, as in [Descent Directions and Smoothness](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-gd-smoothness).

#### The First-Order Condition <a id="the-first-order-condition" name="the-first-order-condition"></a>

The chord condition has the virtue of needing no derivatives, but optimization
proofs are built out of gradients. When $f$ is differentiable, convexity takes
an equivalent first-order form: the tangent hyperplane at any point is a
*global under-estimator* of the function,

$$
f(\mathbf{y}) \\;\ge\\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top (\mathbf{y} - \mathbf{x})
\qquad \textrm{for all } \mathbf{x}, \mathbf{y} \in C.
$$

<p align="right">(35.3.3)</p>

<a id="eq_mdl-opt-first-order" name="eq_mdl-opt-first-order"></a>

Check this on $f(x) = x^2$ at $x = 1$: the tangent line is
$1 + 2(y - 1) = 2y - 1$, and the vertical gap between graph and tangent is
$y^2 - (2y - 1) = (y - 1)^2 \ge 0$ for every $y$. Pause to appreciate how
strong a statement [Eq. 35.3.3](#eq_mdl-opt-first-order) is: a single gradient,
computed at a single point $\mathbf{x}$, bounds $f$ from below at every other
point in the domain. Almost every proof in the rest of this section rests on
this one inequality. [Figure: Two equivalent conditions](#fig_mdl-opt-chord-above-graph) places the first
two tests side by side: chords lie above the graph, while tangents lie below
it.

![Two equivalent conditions. (a) The chord joining two points of the graph lies above the graph: $f(\theta\mathbf{x}+(1-\theta)\mathbf{y})\le\theta f(\mathbf{x})+(1-\theta)f(\mathbf{y})$. (b) The tangent at any point lies below the graph: $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$.](img/mdl-opt-chord-above-graph.svg)

<a id="fig_mdl-opt-chord-above-graph" name="fig_mdl-opt-chord-above-graph"></a>

#### The Second-Order Condition <a id="the-second-order-condition" name="the-second-order-condition"></a>

For smooth objectives, the quickest way to verify convexity is usually a matrix
test. When $f$ is twice differentiable on an **open** convex domain $C$, $f$ is
convex if and only if its Hessian is positive semidefinite everywhere:

$$
\nabla^2 f(\mathbf{x}) \succeq 0 \qquad \textrm{for all } \mathbf{x} \in C.
$$

In one dimension this reduces to the familiar calculus rule $f''(x) \ge 0$: the
curve bends upward. In $d$ dimensions it says that every one-dimensional slice
through $\mathbf{x}$ bends upward, since
$\mathbf{v}^\top \nabla^2 f(\mathbf{x})\\, \mathbf{v}$ is the second derivative
of $f$ along the line in direction $\mathbf{v}$
([Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus)).

This matrix test settles three workhorse examples immediately. First, a
quadratic $\tfrac12\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{b}^\top\mathbf{x}$
with symmetric $\mathbf{A}$ has constant Hessian $\mathbf{A}$, so it is convex
if and only if $\mathbf{A} \succeq 0$. Second, the least-squares loss
$\tfrac12\\|\mathbf{X}\mathbf{w} - \mathbf{y}\\|^2$ for a design matrix
$\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n$ examples, $d$ weights) has
Hessian $\mathbf{X}^\top \mathbf{X}$; because
$\mathbf{v}^\top \mathbf{X}^\top\mathbf{X} \mathbf{v} = \\|\mathbf{X}\mathbf{v}\\|^2 \ge 0$
for every $\mathbf{v}$, least squares is always convex
([Positive Definiteness](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-psd)). Third, the scalar functions $e^x$, $-\log x$, and
$x \log x$ are all convex on their domains, since their second derivatives
$e^x$, $1/x^2$, and $1/x$ are positive everywhere.

Why did we insist that the domain $C$ be open? On a lower-dimensional domain,
only directions that stay inside $C$ matter: for instance, $x^2 - y^2$ is
convex when restricted to the line $y = 0$, even though its full two-dimensional
Hessian is indefinite.

We now verify that all three tests single out the exact same class of
functions. The proof has four short parts, and the second is the one worth
remembering: applying the tangent bound at the *intermediate* point of a chord
makes the gradient terms cancel—the same trick we will use to prove Jensen's
inequality.

**Proposition (the three characterizations agree).** *Let $f$ be
differentiable on an open convex domain $C$. Then the chord condition
[Eq. 35.3.2](#eq_mdl-opt-chord) and the first-order condition
[Eq. 35.3.3](#eq_mdl-opt-first-order) are equivalent. If $f$ is twice
differentiable, both are equivalent to $\nabla^2 f(\mathbf{x}) \succeq 0$ on
$C$.*

**Proof.** *(Chord $\Rightarrow$ first-order.)* Fix $\mathbf{x}, \mathbf{y} \in C$
and $\theta \in (0, 1]$. Apply the chord inequality at the intermediate point
$\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$, subtract $f(\mathbf{x})$ from
both sides, and divide by $\theta$:

$$
\frac{f(\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})) - f(\mathbf{x})}{\theta}
\\;\le\\; f(\mathbf{y}) - f(\mathbf{x}).
$$

Letting $\theta \downarrow 0$, the left side approaches the directional
derivative $\nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$, yielding
[Eq. 35.3.3](#eq_mdl-opt-first-order).

*(First-order $\Rightarrow$ chord.)* Set
$\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ and apply the tangent
lower bound at $\mathbf{z}$ twice, once toward each endpoint:

$$
f(\mathbf{x}) \ge f(\mathbf{z}) + \nabla f(\mathbf{z})^\top(\mathbf{x} - \mathbf{z}),
\qquad
f(\mathbf{y}) \ge f(\mathbf{z}) + \nabla f(\mathbf{z})^\top(\mathbf{y} - \mathbf{z}).
$$

Multiply the first inequality by $\theta$, the second by $1 - \theta$, and add.
The linear terms combine to
$\nabla f(\mathbf{z})^\top(\theta\mathbf{x} + (1-\theta)\mathbf{y} - \mathbf{z}) = 0$,
leaving [Eq. 35.3.2](#eq_mdl-opt-chord).

*(Second-order $\Rightarrow$ first-order.)* Restrict $f$ to the line segment
between $\mathbf{x}$ and $\mathbf{y}$ by defining
$g(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$. Its second derivative is
$g''(t) = (\mathbf{y} - \mathbf{x})^\top \nabla^2 f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))\\,(\mathbf{y} - \mathbf{x}) \ge 0$.
By Taylor's theorem with the Lagrange remainder
([Section 34.1](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus)),
$g(1) = g(0) + g'(0) + \tfrac12 g''(\tau)$ for some $\tau \in (0, 1)$. Dropping
the nonnegative remainder yields [Eq. 35.3.3](#eq_mdl-opt-first-order).

*(First-order $\Rightarrow$ second-order.)* Suppose for contradiction that
$\mathbf{v}^\top \nabla^2 f(\mathbf{x})\\, \mathbf{v} \lt  0$ for some
$\mathbf{x} \in C$ and direction $\mathbf{v}$. Expanding $f$ along $\mathbf{v}$
gives

$$
f(\mathbf{x} + t\mathbf{v}) = f(\mathbf{x}) + t\\, \nabla f(\mathbf{x})^\top\mathbf{v}
+ \frac{t^2}{2}\\, \mathbf{v}^\top \nabla^2 f(\mathbf{x})\\, \mathbf{v} + o(t^2).
$$

For sufficiently small $t \gt  0$, the negative quadratic term dominates the
$o(t^2)$ remainder, so $f(\mathbf{x} + t\mathbf{v})$ drops strictly below the
tangent value $f(\mathbf{x}) + t \nabla f(\mathbf{x})^\top\mathbf{v}$,
contradicting [Eq. 35.3.3](#eq_mdl-opt-first-order). $\blacksquare$

#### A Numerical Check of the Three Tests <a id="a-numerical-check-of-the-three-tests" name="a-numerical-check-of-the-three-tests"></a>

Let us put all three tests to work numerically on two losses: the least-squares
objective $f(\mathbf{w}) = \tfrac12\\|\mathbf{X}\mathbf{w} - \mathbf{y}\\|^2$
with $n = 20$ random examples and $d = 2$ weights, and the double well $\phi$
from our opening experiment. For least squares we already know the exact
formulas for the violations: expanding the squares as we did for $x^2$ gives
the chord gap (graph minus chord) as
$-\tfrac12\theta(1-\theta)\\|\mathbf{X}(\mathbf{u} - \mathbf{v})\\|^2$ and the
tangent gap (tangent minus graph) as
$-\tfrac12\\|\mathbf{X}(\mathbf{v} - \mathbf{u})\\|^2$, both nonpositive. For
each loss, the code below samples $1{,}000$ random chords and tangents in
$[-1.5, 1.5]^d$, reports the largest violation of each kind, and checks the
smallest Hessian eigenvalue across the sampled points.

<a id="convexity-three-lenses" name="convexity-three-lenses"></a>

```python
X, y = rng.normal(size=(20, 2)), rng.normal(size=20)  # least squares, d = 2
losses = {'least squares': (2, lambda w: 0.5 * ((X @ w - y) ** 2).sum(),
                            lambda w: X.T @ (X @ w - y), lambda w: X.T @ X),
          'double well': (1, lambda w: phi(w[0]), dphi,  # phi'' = 12 x^2 - 4
                          lambda w: np.diag(12 * w**2 - 4))}
print('               worst chord gap  worst tangent gap  smallest Hessian eig')
for name, (d, f, grad, hess) in losses.items():
    U, V = rng.uniform(-1.5, 1.5, size=(2, 1000, d))  # 1000 random pairs
    T = rng.uniform(size=1000)
    chord = [f(t * u + (1 - t) * v) - (t * f(u) + (1 - t) * f(v))
             for u, v, t in zip(U, V, T)]             # graph minus chord
    tangent = [f(u) + grad(u) @ (v - u) - f(v)        # tangent minus graph
               for u, v in zip(U, V)]
    eig = min(np.linalg.eigvalsh(hess(u))[0] for u in U)
    print(f'{name:15s}{max(chord):15.3f}{max(tangent):19.3f}{eig:22.3f}')
i = int(np.argmax(chord))                             # the double well's worst
print(f'worst chord of the double well: from {U[i, 0]:.2f} to {V[i, 0]:.2f}')
```

For least squares, not a single sampled chord dips below the graph, no tangent
rises above it, and the Hessian eigenvalues stay positive, just as the algebra
predicted. The double well fails all three checks: its worst chord cuts nearly
one unit below the graph between points in the two valleys, its tangents slice
through the curve, and its second derivative drops near $-4$ at the central
hump, where $\phi''(0) = -4$. Notice, however, an asymmetry between the tests.
Random sampling can *refute* convexity—a single bad chord is a complete
counterexample for $\phi$—but it can never *prove* convexity; for least squares
it only failed to find a violation. What proves convexity for least squares is
the Hessian test, because $\mathbf{X}^\top \mathbf{X}$ is the same PSD matrix
at every $\mathbf{w}$.

#### Strict and Strong Convexity <a id="strict-and-strong-convexity" name="strict-and-strong-convexity"></a>

Plain convexity still permits arbitrarily flat stretches, and on a flat stretch
gradient descent can crawl arbitrarily slowly. To guarantee fast convergence,
we need curvature that stays bounded away from zero everywhere. Three simple
functions illustrate the hierarchy, shown in
[Figure: (a) Convex, strictly convex, strongly convex: $x$ has chords on its…](#fig_mdl-opt-convexity-hierarchy)(a). The line $f(x) = x$ is convex but
not strictly convex, because its chords sit right on its graph. The quartic
$x^4$ is strictly convex—its second derivative $12x^2$ vanishes only at $0$, so
its slope increases strictly everywhere—yet $f''(0) = 0$ leaves it completely
flat at the minimizer. The quadratic $x^2$, by contrast, has constant curvature
$f''(x) = 2$ at every point.

Strong convexity turns this observation into a quantitative bound. For
$\mu \gt  0$, a function $f$ is **$\mu$-strongly convex** if subtracting a
quadratic of curvature $\mu$ leaves a convex function—that is, if
$h(\mathbf{x}) = f(\mathbf{x}) - \tfrac{\mu}{2}\\|\mathbf{x}\\|^2$ is convex.
When $f$ is differentiable, applying the first-order condition to $h$ (whose
gradient is $\nabla f(\mathbf{x}) - \mu\mathbf{x}$) and using the identity
$\\|\mathbf{y}\\|^2 - \\|\mathbf{x}\\|^2 - 2\mathbf{x}^\top(\mathbf{y} - \mathbf{x}) = \\|\mathbf{y} - \mathbf{x}\\|^2$
yields the equivalent inequality

$$
f(\mathbf{y}) \\;\ge\\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})
+ \frac{\mu}{2}\\, \\|\mathbf{y} - \mathbf{x}\\|^2
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}.
$$

<p align="right">(35.3.4)</p>

<a id="eq_mdl-opt-strong-convexity" name="eq_mdl-opt-strong-convexity"></a>

Geometrically, the graph of $f$ must sit not merely above its tangent line at
$\mathbf{x}$, but above a parabola of curvature $\mu$ tangent to it there.
Applying the second-order condition to $h$ gives the matrix test: a
twice-differentiable $f$ is $\mu$-strongly convex if and only if
$\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ everywhere, where $\mathbf{I}$
is the identity matrix. Thus $x^2$ is $2$-strongly convex, whereas $x^4$ fails
to be strongly convex on any neighborhood of $0$ because $f''(0) = 0 \lt  \mu$ for
every $\mu \gt  0$. Notice also a practical bonus: adding the ridge penalty
$\tfrac{\lambda}{2}\\|\mathbf{w}\\|^2$ to any convex loss immediately makes the
sum $\lambda$-strongly convex, because subtracting
$\tfrac{\lambda}{2}\\|\mathbf{w}\\|^2$ recovers the original convex loss. Weight
decay does not just shrink parameters; it guarantees strong convexity.

![(a) Convex, strictly convex, strongly convex: $x$ has chords on its graph, $x^4$ is flat at the origin, $x^2$ curves everywhere. (b) A $\mu$-strongly convex, $L$-smooth function, here $f(x)=\tfrac12x^2+3\log\cosh x$, lies between two parabolas tangent at $x_0=1$, with curvatures $\mu=1$ and $L=4$; their ratio is $\kappa$.](img/mdl-opt-convexity-hierarchy.svg)

<a id="fig_mdl-opt-convexity-hierarchy" name="fig_mdl-opt-convexity-hierarchy"></a>

Strong convexity is the natural counterpart to smoothness. Recall from
[Descent Directions and Smoothness](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-gd-smoothness) that $f$ is **$L$-smooth** when its gradient
is $L$-Lipschitz,
$\\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\\| \le L\\|\mathbf{x} - \mathbf{y}\\|$;
for a convex twice-differentiable function, this means
$\nabla^2 f \preceq L\mathbf{I}$. Smoothness places a quadratic ceiling above
the graph,
$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\\|\mathbf{y} - \mathbf{x}\\|^2$,
while strong convexity places a quadratic floor [Eq. 35.3.4](#eq_mdl-opt-strong-convexity)
beneath it. Together they sandwich $f$ between two tangent parabolas of
curvatures $\mu$ and $L$, as illustrated in
[Figure: (a) Convex, strictly convex, strongly convex: $x$ has chords on its…](#fig_mdl-opt-convexity-hierarchy)(b) for
$f(x) = \tfrac12 x^2 + 3\log\cosh x$, whose second derivative
$f''(x) = 1 + 3/\cosh^2 x$ ranges between $\mu = 1$ and $L = 4$.

The ratio $\kappa = L/\mu$ is the **condition number**, generalizing the
eigenvalue ratio we encountered for quadratics in
[The Quadratic Model and the Condition Number](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-quadratic-model). On our running quadratic
$\tfrac12(x_1^2 + 1000\\,x_2^2)$, the extreme curvatures are $\mu = 1$ and
$L = 1000$, giving $\kappa = 10^3$.

#### Subgradients <a id="subgradients" name="subgradients"></a>

Important losses such as the $\ell_1$ norm $\\|\mathbf{x}\\|_1$ and the hinge
loss $\max(0, 1 - z)$ have sharp corners, where no gradient exists and
[Eq. 35.3.3](#eq_mdl-opt-first-order) cannot be written as stated. Rather than give
up on the tangent bound, we keep the *job* the gradient was doing—producing a
global linear under-estimator—and turn that job into a definition. A vector
$\mathbf{g}$ is a **subgradient** of $f$ at $\mathbf{x}$ if

$$
f(\mathbf{y}) \\;\ge\\; f(\mathbf{x}) + \mathbf{g}^\top (\mathbf{y} - \mathbf{x})
\qquad \textrm{for all } \mathbf{y}.
$$

<p align="right">(35.3.5)</p>

<a id="eq_mdl-opt-subgradient" name="eq_mdl-opt-subgradient"></a>

The set of all subgradients at $\mathbf{x}$ is called the **subdifferential**,
written $\partial f(\mathbf{x})$. Wherever a convex function $f$ is
differentiable, the subdifferential collapses to a single vector,
$\\{\nabla f(\mathbf{x})\\}$. At a corner, however, it fans out into a whole set
of supporting slopes ([Figure: At the kink of $f(x) = |x|$ the gradient does not exist, but the…](#fig_mdl-opt-subgradient-fan)). For $f(x) = |x|$
at $x = 0$, every slope $g \in [-1, 1]$ satisfies $|y| \ge g y$ for all $y$, so
$\partial f(0) = [-1, 1]$; similarly, for the hinge loss $\max(0, 1 - z)$ at
the kink $z = 1$, we get $\partial f(1) = [-1, 0]$.

![At the kink of $f(x) = |x|$ the gradient does not exist, but the subdifferential is a set: every slope $g \in \left(-1, 1\right)$ defines a supporting line below the V, and the two extreme slopes $\pm 1$ lie along the branches themselves, so $\partial f(0)$ is the whole interval from $-1$ to $1$. The zero-slope member (orange) is the optimality certificate $0 \in \partial f(0)$: the corner is a minimum certified without differentiability.](img/mdl-opt-subgradient-fan.svg)

<a id="fig_mdl-opt-subgradient-fan" name="fig_mdl-opt-subgradient-fan"></a>

This immediately gives a derivative-free optimality test: $\mathbf{x}^\star$
minimizes $f$ if and only if $\mathbf{0} \in \partial f(\mathbf{x}^\star)$.
The proof is a one-line tautology: setting $\mathbf{g} = \mathbf{0}$ in
[Eq. 35.3.5](#eq_mdl-opt-subgradient) reads $f(\mathbf{y}) \ge f(\mathbf{x}^\star)$
for all $\mathbf{y}$, which is literally the definition of a global minimizer.

Does a convex function always possess a subgradient? At every interior point of
its domain, yes—a fact we will rely on to prove Jensen's inequality. In one
dimension the reason is elementary. For any three points $a \lt  b \lt  c$ in an open
interval where $f$ is convex, rearranging the chord inequality at $b$ gives

$$
\frac{f(b) - f(a)}{b - a} \\;\le\\; \frac{f(c) - f(a)}{c - a} \\;\le\\; \frac{f(c) - f(b)}{c - b},
$$

meaning that chord slopes are nondecreasing from left to right. Consequently,
the difference quotient $q(x) = (f(x) - f(x_0))/(x - x_0)$ at any interior
point $x_0$ is nondecreasing in $x$, so its one-sided limits—the left and right
derivatives $f'_-(x_0) \le f'_+(x_0)$—both exist and are finite. Every slope
$g \in [f'_-(x_0), f'_+(x_0)]$ is a subgradient: for $y \gt  x_0$ we have
$q(y) \ge f'_+(x_0) \ge g$, which rearranges to
$f(y) \ge f(x_0) + g(y - x_0)$, and the case $y \lt  x_0$ is symmetric.

The same guarantee extends to $d$ dimensions: at every interior point of its
domain, a convex function has at least one subgradient, so a supporting
hyperplane always fits beneath its graph (Rockafellar (1970);
Boyd & Vandenberghe (2004), section 2.5). We will use this result without
proof. Keep in mind, though, that as a search direction a subgradient is much
weaker than a true gradient: stepping along $-\mathbf{g}$ need not decrease
$f$ at all (at the minimum $x = 0$ of $|x|$, the valid subgradient
$g = \tfrac12$ steps to $-\eta/2$, raising the loss). For that reason, the
subgradient method requires diminishing step sizes and converges slowly, with
error falling only as $1/\sqrt{k}$.

