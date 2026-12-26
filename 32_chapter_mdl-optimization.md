# Optimization <a id="chap_mdl-optimization" name="chap_mdl-optimization"></a>

## Table of Contents

- [Notation](#notation)
- [Gradient Descent and Curvature](#sec_mdl-gradient-based-optimization)
  - [Descent Directions and Smoothness](#subsec_mdl-gd-smoothness)
    - [The Steepest Direction](#subsec_mdl-descent-directions)
    - [Smoothness and the Descent Lemma](#smoothness-and-the-descent-lemma)
    - [Stationary Points Without Convexity](#stationary-points-without-convexity)
    - [Backtracking Line Search](#backtracking-line-search)
    - [Relaxed Smoothness and Gradient Clipping](#subsec_mdl-relaxed-smoothness)
  - [The Quadratic Model and the Condition Number](#subsec_mdl-quadratic-model)
    - [Ill-Conditioned Valleys](#ill-conditioned-valleys)
    - [Per-Mode Contraction and the Stability Ceiling](#per-mode-contraction-and-the-stability-ceiling)
    - [The Optimal Step](#the-optimal-step)
    - [The Edge of Stability](#subsec_mdl-edge-of-stability)
    - [From Quadratics to Convex Functions](#from-quadratics-to-convex-functions)
  - [Momentum and Acceleration](#subsec_mdl-momentum-acceleration)
    - [Heavy-Ball Momentum](#heavy-ball-momentum)
    - [The $\sqrt{\kappa}$ Law](#the-law)
    - [Nesterov's Look-Ahead](#nesterov-s-look-ahead)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Curvature Methods: Newton, Quasi-Newton, and Trust Regions](#sec_mdl-curvature-methods)
  - [Newton's Method](#subsec_mdl-why-not-newton)
    - [The Newton Step](#the-newton-step)
    - [Quadratic Convergence](#quadratic-convergence)
    - [The Cost of a Step](#the-cost-of-a-step)
    - [Saddle Points](#saddle-points)
  - [Quasi-Newton Methods](#quasi-newton-methods)
    - [The Secant Method](#the-secant-method)
    - [BFGS](#subsec_mdl-quasi-newton)
  - [Trust Regions](#subsec_mdl-trust-region)
    - [The Subproblem](#the-subproblem)
    - [The Trust-Region Step at a Saddle](#the-trust-region-step-at-a-saddle)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Convexity](#sec_mdl-convexity)
  - [Convex Sets](#subsec_mdl-convex-sets)
    - [Definition and Examples](#definition-and-examples)
    - [New Convex Sets from Old](#new-convex-sets-from-old)
  - [Convex Functions](#subsec_mdl-three-lenses)
    - [The Chord Condition](#the-chord-condition)
    - [Local Minima Are Global](#subsec_mdl-local-global)
    - [The First-Order Condition](#the-first-order-condition)
    - [The Second-Order Condition](#the-second-order-condition)
    - [A Numerical Check of the Three Tests](#a-numerical-check-of-the-three-tests)
    - [Strict and Strong Convexity](#strict-and-strong-convexity)
    - [Subgradients](#subgradients)
  - [Consequences of Convexity](#subsec_mdl-why-convexity-matters)
    - [Jensen's Inequality](#subsec_mdl-jensen)
    - [Local and Global Minima](#local-and-global-minima)
    - [Convergence Rates](#subsec_mdl-convergence-rates)
  - [Recognizing Convexity](#subsec_mdl-recognizing-convexity)
    - [A Calculus of Convex Functions](#a-calculus-of-convex-functions)
    - [Log-Sum-Exp and the Softmax Covariance](#log-sum-exp-and-the-softmax-covariance)
  - [Beyond Convexity](#subsec_mdl-beyond-convexity)
    - [Nonconvex Networks](#nonconvex-networks)
    - [The Polyak–Łojasiewicz Condition](#subsec_mdl-pl-condition)
    - [Implicit Bias](#implicit-bias)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Stochastic Gradient Methods](#sec_mdl-stochastic-gradient-methods)
  - [Minibatch Gradients](#subsec_mdl-stochastic-gradients)
    - [The Cost of a Full Gradient](#the-cost-of-a-full-gradient)
    - [Unbiasedness and the $1/b$ Law](#unbiasedness-and-the-1-b-law)
    - [The Noise Floor](#the-noise-floor)
  - [Step-Size Decay](#subsec_mdl-step-size-decay)
    - [The Robbins--Monro Conditions](#the-robbins-monro-conditions)
    - [The Constant in a $1/k$ Schedule](#the-constant-in-a-1-k-schedule)
    - [Schedule Shapes under the Exact Recursion](#schedule-shapes-under-the-exact-recursion)
  - [Rates for a Fixed Budget](#subsec_mdl-fixed-budget-rates)
    - [Averaged Iterates on Convex Losses](#averaged-iterates-on-convex-losses)
    - [Random Iterates on Nonconvex Losses](#subsec_mdl-nonconvex-sgd)
    - [The Rate on a Single $\tanh$ Neuron](#the-rate-on-a-single-neuron)
  - [Variance Reduction](#sec_mdl-variance-reduction)
    - [Control Variates](#control-variates)
    - [SVRG and SAGA](#svrg-and-saga)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Adaptive Methods](#sec_mdl-adaptive-stochastic-methods)
  - [Per-Coordinate Step Sizes](#subsec_mdl-per-coordinate)
    - [A Diagonal Quadratic](#a-diagonal-quadratic)
    - [AdaGrad](#adagrad)
    - [RMSProp](#rmsprop)
    - [Adam and Its Bias Correction](#adam-and-its-bias-correction)
    - [Scale Invariance](#scale-invariance)
  - [Coordinate Scaling and Its Limits](#coordinate-scaling-and-its-limits)
    - [Aligned and Rotated Valleys](#aligned-and-rotated-valleys)
    - [A Convex Counterexample to Adam](#subsec_mdl-adam-counterexample)
  - [Decoupled Weight Decay](#subsec_mdl-decoupled-weight-decay)
    - [Coupled and Decoupled Decay](#coupled-and-decoupled-decay)
    - [Fixed Points](#fixed-points)
  - [Warmup](#subsec_mdl-schedules-warmup)
  - [Structured Preconditioners](#subsec_mdl-preconditioning-ladder)
    - [Kronecker Factors](#kronecker-factors)
    - [K-FAC, Shampoo and Muon](#k-fac-shampoo-and-muon)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Constrained Optimization](#sec_mdl-constrained-optimization-duality)
  - [Equality Constraints and Lagrange Multipliers](#subsec_mdl-lagrange-multipliers)
    - [Tangency and the Lagrange Condition](#tangency-and-the-lagrange-condition)
    - [The Lagrangian](#the-lagrangian)
    - [The Closest Point on a Hyperplane](#subsec_mdl-closest-point)
  - [Inequality Constraints and the KKT Conditions](#subsec_mdl-kkt-conditions)
    - [Active and Inactive Constraints](#active-and-inactive-constraints)
    - [The Karush--Kuhn--Tucker Conditions](#the-karush-kuhn-tucker-conditions)
    - [Constraint Qualifications and Sufficiency](#subsec_mdl-constraint-qualifications)
  - [Projections and Projected Gradient Descent](#subsec_mdl-projected-gd)
    - [Projection onto a Convex Set](#projection-onto-a-convex-set)
    - [Projected Gradient Descent](#projected-gradient-descent)
    - [Projection onto the Simplex](#projection-onto-the-simplex)
  - [Proximal Operators and Coordinate Descent](#proximal-operators-and-coordinate-descent)
    - [Soft-Thresholding and the Proximal Operator](#subsec_mdl-proximal-operators)
    - [Proximal Gradient Descent](#proximal-gradient-descent)
    - [Coordinate Descent](#subsec_mdl-coordinate-descent)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Duality](#sec_mdl-lagrangian-duality)
  - [The Dual Problem](#subsec_mdl-dual-problem)
    - [A Lower Bound from One Multiplier](#a-lower-bound-from-one-multiplier)
    - [The Lagrange Dual Function](#the-lagrange-dual-function)
  - [Strong Duality](#subsec_mdl-strong-duality)
    - [Slater's Condition](#slater-s-condition)
    - [Saddle Points](#saddle-points-2)
  - [Multipliers as Prices](#subsec_mdl-shadow-prices)
    - [Shadow Prices](#shadow-prices)
    - [Weight Decay and Norm Constraints](#subsec_mdl-weight-decay-duality)
  - [The Convex Conjugate](#subsec_mdl-convex-conjugate)
    - [Supporting Lines](#supporting-lines)
    - [Duals of Linearly Constrained Problems](#duals-of-linearly-constrained-problems)
    - [Log-Sum-Exp and Entropy](#log-sum-exp-and-entropy)
  - [Worked Examples](#subsec_mdl-worked-duals)
    - [The Support Vector Machine Dual](#subsec_mdl-svm-dual)
    - [Water-Filling](#water-filling)
    - [An Explicit Duality Gap](#subsec_mdl-explicit-duality-gap)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Numerical Stability and Conditioning](#sec_mdl-numerical-stability-conditioning)
  - [Floating-Point Arithmetic](#subsec_mdl-floating-point)
    - [Representation and Spacing](#representation-and-spacing)
    - [Formats](#formats)
    - [Overflow, Underflow, and Small Updates](#overflow-underflow-and-small-updates)
  - [Stable Softmax and Cross-Entropy](#subsec_mdl-stable-softmax)
    - [The Max Shift](#the-max-shift)
    - [Bounds for Log-Sum-Exp](#bounds-for-log-sum-exp)
    - [Cross-Entropy from Logits](#cross-entropy-from-logits)
  - [Catastrophic Cancellation](#subsec_mdl-catastrophic-cancellation)
    - [The Condition Number of a Function](#subsec_mdl-relative-condition-number)
    - [Subtraction of Nearly Equal Numbers](#subtraction-of-nearly-equal-numbers)
    - [One-Pass Variance](#one-pass-variance)
    - [Summation Order](#summation-order)
  - [Conditioning](#subsec_mdl-conditioning-revisited)
    - [Two Nearly Parallel Lines](#subsec_mdl-two-lines)
    - [Backward and Forward Error](#backward-and-forward-error)
    - [Example: The Hilbert Matrix](#example-the-hilbert-matrix)
    - [Conditioning of the Normal Equations](#conditioning-of-the-normal-equations)
    - [Ridge Regularization and Conditioning](#ridge-regularization-and-conditioning)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)
- [Further Reading](#sec_mdl-optimization-further-reading)
  - [Gradient Methods](#gradient-methods)
    - [Self-Stabilization at the Edge of Stability](#self-stabilization-at-the-edge-of-stability)
    - [Optimal Polynomials and Conjugate Gradients](#optimal-polynomials-and-conjugate-gradients)
    - [Rates Certified by Semidefinite Programs](#rates-certified-by-semidefinite-programs)
  - [Stochastic and Adaptive Methods](#stochastic-and-adaptive-methods)
    - [Averaging with a Constant Step](#averaging-with-a-constant-step)
    - [Interpolation](#interpolation)
    - [The Fisher and the Gauss–Newton Matrix](#the-fisher-and-the-gaussnewton-matrix)
    - [Mirror Descent](#mirror-descent)
  - [Constraints and Duality](#constraints-and-duality)
    - [Saddle-Point Methods](#saddle-point-methods)
    - [Problem Classes and Interior-Point Methods](#problem-classes-and-interior-point-methods)
    - [Operator Splitting and ADMM](#operator-splitting-and-admm)
    - [The Frank–Wolfe Method](#the-frankwolfe-method)
  - [Floating Point](#floating-point)
    - [Probabilistic Rounding-Error Analysis](#probabilistic-rounding-error-analysis)
    - [Growth Factors and Iterative Refinement](#growth-factors-and-iterative-refinement)
  - [General Optimization Resources](#general-optimization-resources)

Every neural network in this book is trained by the same basic loop: compute
the gradient of the loss, take a step in the opposite direction, and repeat.
In [Chapter 9](15_chapter_optimization.md#chap_optimization), we saw empirically what momentum, adaptive
step sizes, and learning-rate schedules do for that loop on real networks,
leaving three questions open. Why is there a hard ceiling on the learning rate?
Why can a step safely below that ceiling still make painfully slow progress?
And why does gradient noise keep a training run from settling down?

Optimization theory ties each question to the geometry of the objective. The
steepest curvature sets the largest safe step size; the ratio of the steepest
curvature to the flattest sets the iteration count; and convexity decides
whether a stationary point is globally optimal. Throughout this chapter, we
return to the narrow bowl $\tfrac12(x_1^2 + 1000\,x_2^2)$, which is a thousand
times steeper in one direction than in the other: a step size that stays safe
along the steep wall barely nudges the iterate along the flat valley. While
[Chapter 9](15_chapter_optimization.md#chap_optimization) focuses on practice and measurement, this chapter
supplies the self-contained proofs and underlying geometry.

The chapter unfolds in three parts. Under exact gradients,
[Section 35.1](#sec_mdl-gradient-based-optimization) proves the step-size ceiling and
iteration count and shows how momentum replaces the curvature ratio with its
square root, while [Section 35.3](#sec_mdl-convexity) establishes when stationary
points are global minima; between them, [Section 35.2](#sec_mdl-curvature-methods)
covers Newton, quasi-Newton, and trust-region methods that actively model
curvature. Turning to noisy gradients,
[Section 35.4](#sec_mdl-stochastic-gradient-methods) shows why fixed-step SGD stalls
at a noise floor proportional to the step size, and
[Section 35.5](#sec_mdl-adaptive-stochastic-methods) tests per-coordinate scaling and
AdamW against heavy-ball momentum. Finally,
[Section 35.6](#sec_mdl-constrained-optimization-duality) and
[Section 35.7](#sec_mdl-lagrangian-duality) develop KKT conditions, projections,
proximal steps, and duality behind norm budgets ([Section 2.7](07_chapter_linear-regression.md#sec_weight_decay)),
and [Section 35.8](#sec_mdl-numerical-stability-conditioning) analyzes floating-point
precision, cancellation, and conditioning ([Section 5.5](10_chapter_builders-guide.md#sec_numerics)).

We assume familiarity with gradients and Hessians
([Section 34.2](31_chapter_mdl-calculus.md#sec_mdl-multivariable_calculus)) and eigendecompositions
([Section 33.3](30_chapter_mdl-linear-algebra.md#sec_mdl-eigendecompositions)). Because deep-network losses are
neither globally smooth nor convex, our theorems serve as local models whose
limits each section notes explicitly; interior-point and operator-splitting
methods are surveyed in [Further Reading](#sec_mdl-optimization-further-reading).

## Notation <a id="notation" name="notation"></a>

Throughout this chapter, we follow the conventions summarized in
[Table: Symbols of the optimization chapter](#tab_mdl-opt-notation). Each section restates the symbols it uses
most, and notation specific to a single section is introduced where it first
appears.

Symbols of the optimization chapter. A star $\star$ marks an optimum and an asterisk $*$ a convex conjugate. Matrices are bold.

<a id="tab_mdl-opt-notation" name="tab_mdl-opt-notation"></a>

| Symbol | Meaning |
|:--|:--|
| $f$, $\ell(\mathbf{w})$ | objective; training loss as a function of the weights |
| $\mathbf{x}^\star$, $f^\star$ | a minimizer and the minimum value |
| $\nabla f$, $\nabla^2 f$, $\mathbf{g}_k$ | gradient, Hessian; the gradient (or a stochastic gradient) used at step $k$ |
| $L$, $\mu$ | smoothness and strong-convexity constants, $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ |
| $\kappa = L/\mu$; $\kappa(\mathbf{A})$ | condition number of the problem; of a matrix, $\sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$ |
| $\lambda_i$, $\lambda_{\max}(\mathbf{A})$ | eigenvalues of a Hessian or of a quadratic's matrix $\mathbf{A}$ |
| $\eta$, $\beta$ | step size (learning rate); momentum coefficient |
| $k$, $t$ | iteration index; optimizer step in the adaptive methods |
| $\epsilon$ | target accuracy; in Adam, the constant that keeps a division finite |
| $n$, $d$, $\mathcal{B}$, $b$ | number of examples; number of variables; a minibatch and its size |
| $\boldsymbol{\Sigma}$ | covariance of a per-example gradient |
| $\mathbf{m}_t$, $\mathbf{v}_t$; $\beta_1$, $\beta_2$ | Adam's first- and second-moment estimates; their decay rates |
| $\mathbf{P}$ | preconditioner: the step is $-\eta\,\mathbf{P}^{-1}\mathbf{g}$ |
| $g_i$, $h_j$ | inequality constraints $g_i(\mathbf{x}) \le 0$; equality constraints $h_j(\mathbf{x}) = 0$ |
| $\lambda$, $\nu$ | multipliers of inequality and equality constraints; $\lambda$ also weights the decay term $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |
| $\mathcal{L}$, $q$ | Lagrangian; dual function |
| $p^\star$, $d^\star$ | optimal values of the primal and the dual problem |
| $f^*$ | convex conjugate of $f$ |
| $\Pi_C$, $\mathrm{prox}_\psi$ | Euclidean projection onto a set $C$; proximal operator of $\psi$ |
| $u$, $\varepsilon_{\mathrm{mach}}$ | unit roundoff and machine epsilon of a floating-point format, $u = \varepsilon_{\mathrm{mach}}/2$ |

## Gradient Descent and Curvature <a id="sec_mdl-gradient-based-optimization" name="sec_mdl-gradient-based-optimization"></a>

In practice, a learning rate is usually chosen by trial and error: we pick a
value, watch the loss, and turn it down if training blows up. Because every
step moves opposite the gradient of the loss, the gradient fixes the direction
and the learning rate sets only the distance. Yet a poor choice of distance
turns training either painfully slow or unstable. How far can we trust a step
along the gradient, and how many iterations does that limit force upon us?

A function of just two variables already exposes the difficulty. Consider the
elliptical bowl $f(x, y) = \tfrac12(x^2 + 10\,y^2)$, which curves ten times
more steeply along $y$ than along $x$, and start at $(2, 1)$, where $f = 7$
and $\nabla f = (2, 10)$. Taking a step of size $\eta$ against the gradient
lands at $(2 - 2\eta,\, 1 - 10\eta)$. With $\eta = 0.01$, the loss barely
budges, dropping to $6.01$. With $\eta = 0.1$, it falls sharply to $1.62$.
With $\eta = 0.25$, it *rises* to $12.4$. Every one of those steps pointed
downhill; only the step length changed.

The culprit is curvature. A step short enough to stay safe along the steep
$y$-axis creeps along the flat $x$-axis. Even the best fixed learning rate
needs $69$ iterations to shrink the error by a factor of $10^6$ (six digits of
accuracy). Stretch the curvature ratio to $1000$—our chapter's running example
$\tfrac12(x_1^2 + 1000\,x_2^2)$—and gradient descent needs $6{,}908$ steps.
Adding momentum brings that count down to $315$. We will work by hand on the
gentler bowl, whose Hessian $\mathrm{diag}(1, 10)$ keeps every number easy to
check, and quote the corresponding counts for the stiffer running example.

We build the analysis in three stages. First, we formalize smoothness to turn
the local linear approximation of [Section 34.2](31_chapter_mdl-calculus.md#sec_mdl-multivariable_calculus) into
a guarantee on finite steps, yielding the descent lemma
[Eq. 35.1.5](#eq_mdl-opt-descent-lemma). Next, we solve gradient descent exactly on
quadratics, where the ratio of curvatures emerges as the condition number and
fixes the optimal step [Eq. 35.1.10](#eq_mdl-opt-optimal-step). Finally, we introduce
momentum and derive its $\sqrt\kappa$ convergence law
[Eq. 35.1.15](#eq_mdl-opt-hb-rate). Throughout this section, our methods only respect
curvature without modeling it; methods that model curvature directly, such as
Newton's method, appear in [Section 35.2](#sec_mdl-curvature-methods). We also assume
exact gradients here, leaving the noisy gradients of minibatch training to
[Section 35.4](#sec_mdl-stochastic-gradient-methods). All code below is plain NumPy,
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
small step of size $\eta > 0$ along a direction $\mathbf{d}$ changes the
function value by

$$
f(\mathbf{x} + \eta\,\mathbf{d}) = f(\mathbf{x}) + \eta\, \nabla f(\mathbf{x})^\top \mathbf{d} + o(\eta).
$$

To first order, the change is simply $\eta$ times the directional derivative
$\nabla f(\mathbf{x})^\top \mathbf{d}$. We call $\mathbf{d}$ a **descent
direction** at $\mathbf{x}$ whenever $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$.

**Proposition (descent directions, and the steepest one).** *Let $f$ be
differentiable at $\mathbf{x}$ with $\nabla f(\mathbf{x}) \neq \mathbf{0}$.*

1. *If $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$, then
   $f(\mathbf{x} + \eta\,\mathbf{d}) < f(\mathbf{x})$ for every sufficiently
   small $\eta > 0$.*
2. *Among all unit vectors, the directional derivative is minimized uniquely by
   the normalized negative gradient:*

$$
\begin{aligned}
\min_{\|\mathbf{d}\| = 1} \nabla f(\mathbf{x})^\top \mathbf{d} &= -\|\nabla f(\mathbf{x})\|, \\
\textrm{attained only at }\mathbf{d} &= -\frac{\nabla f(\mathbf{x})}{\|\nabla f(\mathbf{x})\|}.
\end{aligned}
$$

<p align="right">(35.1.1)</p>

<a id="eq_mdl-opt-steepest" name="eq_mdl-opt-steepest"></a>

**Proof.** For the first claim, define
$\varphi(\eta) = f(\mathbf{x} + \eta\,\mathbf{d})$. By the chain rule,
$\varphi'(0) = \nabla f(\mathbf{x})^\top \mathbf{d} < 0$, so the difference
quotient $(\varphi(\eta) - \varphi(0))/\eta$ is strictly negative for all
sufficiently small $\eta > 0$; hence $\varphi(\eta) < \varphi(0)$. For the
second claim, the Cauchy--Schwarz inequality gives
$\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|\,\|\mathbf{d}\| = -\|\nabla f(\mathbf{x})\|$
for every unit vector $\mathbf{d}$, with equality if and only if $\mathbf{d}$
is a negative scalar multiple of $\nabla f(\mathbf{x})$. The unique such unit
vector is $-\nabla f(\mathbf{x})/\|\nabla f(\mathbf{x})\|$, and it attains the
bound. $\blacksquare$

On our opening bowl, the steepest unit direction at $(2, 1)$ is
$-(2, 10)/\sqrt{104} = (-0.196, -0.981)$, with slope
$-\|\nabla f\| = -10.198$. The coordinate direction $(-1, 0)$ also points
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
size** (or learning rate) $\eta > 0$:

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k).
$$

<p align="right">(35.1.2)</p>

<a id="eq_mdl-opt-gd-step" name="eq_mdl-opt-gd-step"></a>

Throughout this section, $k$ indexes iterations and we abbreviate
$\mathbf{g}_k = \nabla f(\mathbf{x}_k)$. The first-order Taylor expansion
justified the direction $-\mathbf{g}_k$, but it says nothing about how far to
trust it: once the iterate moves far enough that the gradient changes
significantly, $\mathbf{g}_k$ no longer describes $f$. To certify a finite step
size, we need a bound on how fast the gradient can vary.

**Definition ($L$-smoothness).** A differentiable function $f$ is
**$L$-smooth** if its gradient changes by at most $L$ per unit of distance:

$$
\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \;\le\; L\, \|\mathbf{x} - \mathbf{y}\|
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
f(\mathbf{y}) \;\le\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top (\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\, \|\mathbf{y} - \mathbf{x}\|^2.
$$

<p align="right">(35.1.4)</p>

<a id="eq_mdl-opt-quadratic-ceiling" name="eq_mdl-opt-quadratic-ceiling"></a>

Geometrically, the graph of $f$ can never rise above its tangent plane at
$\mathbf{x}$ by more than $\tfrac{L}{2}$ times the squared distance. Before we
prove this inequality, plug in a gradient step
$\mathbf{y} = \mathbf{x} - \eta\,\mathbf{g}$ and watch the two terms compete.
The linear first-order decrease $\eta\,\|\mathbf{g}\|^2$ grows proportionally
to $\eta$, whereas the quadratic curvature penalty
$\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ grows as $\eta^2$. For small $\eta$, the
linear decrease wins; at $\eta = 2/L$, the two terms exactly cancel.

**Proposition (descent lemma).** *If $f$ is $L$-smooth, then the gradient step
[Eq. 35.1.2](#eq_mdl-opt-gd-step) satisfies*

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \eta \left(1 - \tfrac{L\eta}{2}\right) \|\mathbf{g}_k\|^2.
$$

<p align="right">(35.1.5)</p>

<a id="eq_mdl-opt-descent-lemma" name="eq_mdl-opt-descent-lemma"></a>

*In particular, $f$ strictly decreases whenever $0 < \eta < 2/L$ and
$\mathbf{g}_k \neq \mathbf{0}$. The guaranteed decrease is maximized at
$\eta = 1/L$, where
$f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$.*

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
&= \int_0^1 \big(\nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x})) - \nabla f(\mathbf{x})\big)^\top (\mathbf{y}-\mathbf{x})\, dt \\
&\le \int_0^1 L\,t\, \|\mathbf{y}-\mathbf{x}\|^2\, dt = \tfrac{L}{2}\|\mathbf{y}-\mathbf{x}\|^2.
\end{aligned}
$$

Substituting the gradient step $\mathbf{y} = \mathbf{x}_k - \eta\,\mathbf{g}_k$
gives

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \eta\,\|\mathbf{g}_k\|^2 + \tfrac{L}{2}\,\eta^2\, \|\mathbf{g}_k\|^2.
$$

The factor $\eta(1 - L\eta/2)$ is strictly positive if and only if
$0 < \eta < 2/L$, and it reaches its maximum at $\eta = 1/L$. $\blacksquare$

Notice that the proof only compares gradients between $\mathbf{x}_k$ and points
along the segment to $\mathbf{x}_{k+1}$, so it suffices for $\nabla f$ to be
$L$-Lipschitz on that segment. Let us test the lemma on our opening bowl, where
$\|\mathbf{g}\|^2 = 104$ and $L = 10$. At $\eta = 1/L = 0.1$, the bound
guarantees $f \le 7 - 104/20 = 1.8$. At $\eta = 0.01$, it guarantees
$f \le 7 - 104 \cdot 0.01 \cdot 0.95 = 6.012$. At $\eta = 0.25 > 2/L$, the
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
to $12.375$. [Figure: The descent lemma on the opening example](#fig_mdl-opt-descent-lemma-slice) plots both curves as
functions of $\eta$. Along the search direction,
$\mathbf{g}^\top\mathrm{diag}(1, 10)\,\mathbf{g} = 1004$, so the true objective
is the parabola $7 - 104\,\eta + 502\,\eta^2$, while the quadratic ceiling is
$7 - 104\,\eta + 520\,\eta^2$. The two parabolas hug each other so closely
because this gradient points almost along the stiff axis, where the directional
curvature is nearly $L$.

![The descent lemma on the opening example. Along $-\mathbf{g}$ from $(2,1)$, the true objective is the lower parabola and the quadratic ceiling $f-\eta\|\mathbf{g}\|^2+\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ is the upper one, tangent at $\eta=0$. Minimizing the ceiling at $\eta=1/L=0.1$ guarantees $f\le 1.8$, and the step achieves $1.62$. Beyond $2/L=0.2$ the ceiling rises above the starting value and promises nothing; at $\eta=0.25$ the objective climbs to $12.4$.](img/mdl-opt-descent-lemma-slice.svg)

<a id="fig_mdl-opt-descent-lemma-slice" name="fig_mdl-opt-descent-lemma-slice"></a>

In short, the step $\eta = 1/L$ minimizes the quadratic ceiling, and $f$ is
guaranteed to lie beneath that ceiling. [Section 34.1](31_chapter_mdl-calculus.md#sec_mdl-single_variable_calculus)
develops the same geometric argument in one variable.

#### Stationary Points Without Convexity <a id="stationary-points-without-convexity" name="stationary-points-without-convexity"></a>

Surprisingly, the descent lemma alone, without any convexity assumption, already
places a quantitative limit on a long run: the gradient cannot stay large
forever.

**Proposition (gradient descent finds approximate stationary points).** *Let
$f$ be $L$-smooth and bounded below by $f_{\mathrm{low}}$, and run
[Eq. 35.1.2](#eq_mdl-opt-gd-step) with $\eta = 1/L$. Then for every $K \ge 1$,*

$$
\min_{0 \le k < K} \|\nabla f(\mathbf{x}_k)\|^2 \;\le\; \frac{2L\,\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)}{K}.
$$

<p align="right">(35.1.6)</p>

<a id="eq_mdl-opt-stationarity-rate" name="eq_mdl-opt-stationarity-rate"></a>

**Proof.** At $\eta = 1/L$, the descent lemma rearranges to
$\|\mathbf{g}_k\|^2 \le 2L\,(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1}))$. Summing
over $k = 0, \ldots, K-1$, the right-hand side telescopes to
$2L\,(f(\mathbf{x}_0) - f(\mathbf{x}_K)) \le 2L\,(f(\mathbf{x}_0) - f_{\mathrm{low}})$.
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
at $(1, y_0)$ with any small $y_0 \neq 0$ instead, and each step
$y \leftarrow y + \eta \sin y$ moves $y$ further from $0$ until the run settles
at a minimum. In general, the starting points from which gradient descent
converges to a saddle with a direction of negative curvature form a set of
measure zero ([Critical Points, Saddle Points, and Plateaus](15_chapter_optimization.md#subsec_opt-intro-saddles)), so a random initialization
avoids it, although the iterates can linger nearby for a long time. For convex
objectives, the question does not arise: every stationary point is
automatically a global minimum ([Section 35.3](#sec_mdl-convexity)).

#### Backtracking Line Search <a id="backtracking-line-search" name="backtracking-line-search"></a>

Using $\eta = 1/L$ presupposes that we know $L$. In practice we rarely do, and
even when a global $L$ exists, the local curvature varies across the loss
landscape, making a single global constant overly conservative. A **line
search** adapts the step size at run time. Given a candidate step $\eta$, it
accepts the step only if the actual decrease achieves at least a fixed fraction
$c \in (0, 1)$ of the decrease predicted by the first-order model—the **Armijo
condition** (or sufficient decrease condition) (Armijo, 1966):

$$
f\big(\mathbf{x} - \eta\, \nabla f(\mathbf{x})\big) \;\le\; f(\mathbf{x}) - c\,\eta\, \|\nabla f(\mathbf{x})\|^2.
$$

<p align="right">(35.1.7)</p>

<a id="eq_mdl-opt-armijo" name="eq_mdl-opt-armijo"></a>

The right-hand side is simply the linear Taylor prediction with its slope
scaled down by $c$. **Backtracking** starts from an optimistic trial step
$\eta_0$ and repeatedly halves $\eta$ until [Eq. 35.1.7](#eq_mdl-opt-armijo) is
satisfied. By the descent lemma, the test is guaranteed to pass as soon as
$1 - L\eta/2 \ge c$, or equivalently $\eta \le 2(1-c)/L$. Consequently, the
loop always terminates in finitely many halvings and returns a step
$\eta \ge \min\big(\eta_0,\, (1-c)/L\big)$—within a factor of two of the
theoretical threshold—without ever needing to know $L$ in advance.

Better still, this guarantee only requires $L$ on the region the iterates
actually visit. Take the quartic $f(x) = \tfrac14 x^4$, which has no global
$L$, starting at $x_0 = 3$ with $c = \tfrac12$. Because backtracking never
increases $f$, every iterate remains in $[-3, 3]$, where $f''(x) = 3x^2 \le 27$.
A trial step with $\eta \le 1/27$ sends $x$ to $x(1 - \eta x^2)$, which lies
between $\tfrac23 x$ and $x$, keeping the entire segment inside $[-3, 3]$ so
that $L = 27$ suffices locally. Since the quartic's curvature is steep far from
the origin and vanishes near zero, no single fixed step size suits the entire
trajectory. Let us compare both strategies from $x_0 = 3$: a fixed step
$\eta = 0.3$ (which would be completely safe near the origin) and backtracking
starting from $\eta_0 = 1$.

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
$|x_6| \approx 6.5 \times 10^{103}$. Because the update
$x \mapsto x(1 - \eta x^2)$ shrinks $|x|$ if and only if $\eta x^2 < 2$, a
fixed step from $x_0 = 3$ converges for $\eta < 2/9 \approx 0.22$ and diverges
above it. Notice
that this stability threshold is $2/9$, not $2/f''(x_0) = 2/27$; the
$2/f''(x_0)$ rule belongs to quadratics. A step toward the origin experiences
the average of $f''$ between $0$ and $x$ (which is $x^2$) rather than its peak
value $3x^2$. The descent lemma must guard against the worst-case curvature
along the segment and therefore certifies only a third of the true safe range.

Backtracking, by contrast, accepts $0.031$ on the first step. Its previous
trial, $0.0625$, fails the Armijo test, which on this quartic holds if and only
if $\eta x^2 \le 0.456$ (roughly $\eta \le 0.05$ at $x_0 = 3$). As the iterate
moves toward the origin and the curvature flattens, the accepted steps grow
automatically ($0.0625, 0.125, 0.25, 0.5, 1.0$, each close to $0.3/x^2$) because
the line search probes the local curvature on the fly. Deep learning training
rarely uses backtracking, since a minibatch loss is too noisy to compare two
candidate steps reliably and each trial costs an extra forward pass. Instead,
training usually specifies the step size in advance via a schedule
([Section 9.7](15_chapter_optimization.md#sec_scheduler)).

#### Relaxed Smoothness and Gradient Clipping <a id="subsec_mdl-relaxed-smoothness" name="subsec_mdl-relaxed-smoothness"></a>

A schedule cannot react when the iterate enters a region of high curvature.
The safeguard that training uses for this is gradient clipping, and the
quartic shows why it works. The curvature $f''(x) = 3x^2$ is unbounded, but it
is large only where the gradient $f'(x) = x^3$ is large as well:
$3x^2 \le 4 + |x|^3$ for every $x$. A twice differentiable function is
**$(L_0, L_1)$-smooth** if its curvature is bounded in this way by its
gradient (Zhang et al., 2020):

$$
\|\nabla^2 f(\mathbf{x})\| \;\le\; L_0 + L_1\, \|\nabla f(\mathbf{x})\|
\qquad \textrm{for all } \mathbf{x},
$$

<p align="right">(35.1.8)</p>

<a id="eq_mdl-opt-relaxed-smoothness" name="eq_mdl-opt-relaxed-smoothness"></a>

where the norm on the left is the largest absolute eigenvalue of the Hessian.
Setting $L_1 = 0$ recovers $L$-smoothness, and the quartic qualifies with
$L_0 = 4$ and $L_1 = 1$. Under this condition, the step that the descent lemma
can certify is no longer a constant $1/L$. It is of order
$1/(L_0 + L_1\|\mathbf{g}\|)$: a fixed step where the gradient is small, and
a fixed *distance* $\eta\,\|\mathbf{g}\|$ of order $1/L_1$ where it is large.
Gradient clipping, which replaces $\mathbf{g}$ by
$\min(1, c/\|\mathbf{g}\|)\,\mathbf{g}$ for a threshold $c$, takes steps of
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

Before writing any algebra, look at [Figure: Gradient descent on two quadratics…](#fig_mdl-opt-gd-bowl-vs-valley),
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
$f(\mathbf{x}^\star) + \tfrac12 (\mathbf{x}-\mathbf{x}^\star)^\top \mathbf{A}\, (\mathbf{x}-\mathbf{x}^\star)$.
Shifting the minimizer to the origin and dropping the additive constant leaves
our model problem:

$$
\begin{aligned}
f(\mathbf{x}) &= \tfrac12\, \mathbf{x}^\top \mathbf{A}\, \mathbf{x}, \\
&\quad \mathbf{A} \textrm{ symmetric positive definite, with eigenvalues }
0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}.
\end{aligned}
$$

Its gradient is $\mathbf{A}\mathbf{x}$ and its Hessian is $\mathbf{A}$, so its
smoothness constant is simply $L = \lambda_{\max}$. The ratio of the largest
curvature to the smallest,

$$
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}},
$$

is the **condition number** of the problem. It equals $10$ for our opening bowl
$\mathrm{diag}(1, 10)$ and $10^3$ for the chapter's running example. Because
$\mathbf{A}$ is symmetric positive definite, $\kappa$ coincides with the
singular-value ratio $\kappa(\mathbf{A})$ introduced in
[The Condition Number](30_chapter_mdl-linear-algebra.md#subsec_mdl-condition-number).

#### Per-Mode Contraction and the Stability Ceiling <a id="per-mode-contraction-and-the-stability-ceiling" name="per-mode-contraction-and-the-stability-ceiling"></a>

The zigzagging in [Figure: Gradient descent on two quadratics…](#fig_mdl-opt-gd-bowl-vs-valley) comes directly from
the step-size ceiling enforced by the steepest direction. To pinpoint that
ceiling and see how severely it slows down the flat direction, let us solve
gradient descent on a quadratic exactly—starting, as always, with a single
variable.

Take $f(u) = \tfrac{\lambda}{2} u^2$ with $\lambda > 0$. One gradient step
sends $u_k$ to $u_{k+1} = u_k - \eta\lambda u_k$, so

$$
u_{k+1} = (1 - \eta\lambda)\, u_k, \qquad u_k = (1 - \eta\lambda)^k\, u_0 .
$$

Every iteration simply multiplies the error by the same scalar factor
$1 - \eta\lambda$. Convergence occurs if and only if $|1 - \eta\lambda| < 1$,
meaning $0 < \eta < 2/\lambda$. At the sweet spot $\eta = 1/\lambda$, the
iterate lands on $0$ in a single step. For $1/\lambda < \eta < 2/\lambda$, the
factor is negative, so $u_k$ flips sign at every step while shrinking toward
zero. For $\lambda = 10$, for instance, $\eta = 0.1$ gives factor $0$,
$\eta = 0.19$ gives $-0.9$, and $\eta = 0.21$ gives $-1.1$, which diverges.

The $d$-dimensional quadratic keeps the exact same structure. Since
$\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$, the update
[Eq. 35.1.2](#eq_mdl-opt-gd-step) becomes

$$
\mathbf{x}_{k+1} = (\mathbf{I} - \eta \mathbf{A})\, \mathbf{x}_k .
$$

Each step applies the same linear operator, so after $k$ steps
$\mathbf{x}_k = (\mathbf{I} - \eta\mathbf{A})^k\mathbf{x}_0$. Because
$\mathbf{A}$ is symmetric, it admits an orthonormal basis of eigenvectors
([Section 33.3](30_chapter_mdl-linear-algebra.md#sec_mdl-eigendecompositions)). Express $\mathbf{x}_k$ in this
eigenbasis with coordinates $u_i^{(k)}$. The matrix
$\mathbf{I} - \eta\mathbf{A}$ shares the same eigenvectors with eigenvalues
$1 - \eta\lambda_i$, so the coordinates decouple completely and evolve
independently:

$$
u_i^{(k+1)} = (1 - \eta \lambda_i)\, u_i^{(k)},
\qquad \textrm{hence} \qquad
u_i^{(k)} = (1 - \eta \lambda_i)^k\, u_i^{(0)}.
$$

<p align="right">(35.1.9)</p>

<a id="eq_mdl-opt-per-mode" name="eq_mdl-opt-per-mode"></a>

Thus, gradient descent on a $d$-dimensional quadratic is nothing more than $d$
independent copies of the one-variable recursion—one per eigenvalue, or
**mode**. Two consequences follow immediately from the factors
$1 - \eta\lambda_i$:

* **Convergence** requires $|1 - \eta \lambda_i| < 1$ for every mode, which
  reduces to $0 < \eta < 2/\lambda_{\max} = 2/L$. This threshold is the
  **stability ceiling**. On quadratics, the bound $2/L$ that the descent lemma
  guaranteed as sufficient is also strictly necessary. Push $\eta$ past it, and
  the stiffest mode's factor drops below $-1$: that coordinate oscillates with
  growing amplitude even while all other modes decay cleanly.
* **Speed** is governed by the slowest mode. The error norm decays as
  $\rho(\eta)^k$, where $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ is the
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
between $\pm 1$ forever so $\|\mathbf{x}_{60}\| = 1.0$. Step just past it to
$\eta = 0.21$, and sixty iterations inflate the error to $3 \times 10^{2}$.

#### The Optimal Step <a id="the-optimal-step" name="the-optimal-step"></a>

Within the stable range, which fixed step size $\eta$ converges fastest? The
sweep points directly to the answer: balance the two extreme modes. For any
fixed $\eta$, the map $\lambda \mapsto |1 - \eta\lambda|$ traces a V-shape with
its vertex at $\lambda = 1/\eta$. On the interval
$[\lambda_{\min}, \lambda_{\max}]$, a V-shaped function attains its maximum at
one of the endpoints, so
$\rho(\eta) = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$.
Once $\eta$ passes $1/\lambda_{\max}$, increasing it further helps the slow
mode at $\lambda_{\min}$ while hurting the stiff mode at $\lambda_{\max}$.

**Proposition (optimal fixed step on a quadratic).** *For
$f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$, the
convergence factor $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ is minimized by*

$$
\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}},
\qquad
\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1},
\qquad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}}.
$$

<p align="right">(35.1.10)</p>

<a id="eq_mdl-opt-optimal-step" name="eq_mdl-opt-optimal-step"></a>

**Proof.** For every $\eta$, we have
$\rho(\eta) \ge \max(1 - \eta\lambda_{\min},\, \eta\lambda_{\max} - 1)$, and
the maximum of two numbers is at least any convex combination of them. Choosing
the weights $\lambda_{\max}/(\lambda_{\min}+\lambda_{\max})$ and
$\lambda_{\min}/(\lambda_{\min}+\lambda_{\max})$ makes the $\eta$-terms cancel
cleanly:

$$
\rho(\eta) \;\ge\; \frac{\lambda_{\max}(1 - \eta\lambda_{\min}) + \lambda_{\min}(\eta\lambda_{\max} - 1)}{\lambda_{\min} + \lambda_{\max}}
= \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}} = \frac{\kappa - 1}{\kappa + 1}.
$$

Equality holds only when the two terms agree,
$1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1$, which solves to
$\eta = \eta^\star$. At $\eta^\star$, both endpoints equal
$(\kappa - 1)/(\kappa + 1)$, and the V-shape keeps every interior eigenvalue
below that height, so the bound is attained. $\blacksquare$

[Figure: The per-mode contraction factors $|1-\eta\lambda|$ form a V with its…](#fig_mdl-opt-eta-tent) illustrates this proof on
$\mathrm{diag}(1, 10)$: the optimal V is the one whose two endpoints sit at
the same height. Here $\eta^\star = 2/11$ and $\rho = 9/11 = 0.818$, so gaining
six digits takes $\log 10^6/\log(11/9) \approx 69$ steps. On the chapter's
running example ($\kappa = 1000$), $\rho = 999/1001$, and those same six digits
demand $6{,}908$ steps.

![The per-mode contraction factors $|1-\eta\lambda|$ form a V with its vertex at $\lambda = 1/\eta$, and the convergence factor $\rho(\eta)$ is the larger of its values at the extreme eigenvalues $\lambda_{\min} = 1$ and $\lambda_{\max} = 10$. Choosing $\eta = 0.1$ eliminates the stiff mode immediately but leaves the slow mode contracting at $0.9$; the optimal step $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ equalizes both endpoints at $(\kappa-1)/(\kappa+1) = 9/11$. Lowering either endpoint would raise the other.](img/mdl-opt-eta-tent.svg)

<a id="fig_mdl-opt-eta-tent" name="fig_mdl-opt-eta-tent"></a>

When $\kappa = 1$ (a perfectly round bowl), $\rho = 0$ and a single step lands
on the minimum. For large $\kappa$, $(\kappa-1)/(\kappa+1) \approx 1 - 2/\kappa$,
so $\log(1/\rho) \approx 2/\kappa$, and shrinking the error by a factor of
$\epsilon$ takes roughly $\tfrac{\kappa}{2}\log\tfrac1\epsilon$ iterations:
**the iteration count of gradient descent grows linearly with the condition
number**. The bottleneck is easy to see in one sentence: stability forces the
step to obey the stiffest mode, $\eta \lesssim 2/\lambda_{\max}$, leaving the
flattest mode to advance by only $\eta\,\lambda_{\min} \approx 2/\kappa$ per
iteration.

At $\eta^\star$, the factor $\rho$ is even stronger than an asymptotic rate. On
$\mathrm{diag}(1, 10)$, the two per-mode factors are $+9/11$ and $-9/11$ (the
$\eta = 2/11$ row of the sweep): the slow mode contracts monotonically while
the stiff mode alternates in sign. Because both coordinates shrink by the same
magnitude, $\|\mathbf{x}_k\|$ contracts by $(\kappa-1)/(\kappa+1)$ on every
single step, not just on average.

#### The Edge of Stability <a id="subsec_mdl-edge-of-stability" name="subsec_mdl-edge-of-stability"></a>

The stability ceiling suggests a simple recipe for neural networks: compute the
**sharpness**, the largest Hessian eigenvalue $\lambda_{\max}(\nabla^2 f)$, and
set $\eta < 2/\lambda_{\max}$. In practice, training a neural network does not
cooperate, because the Hessian evolves along the trajectory. Under full-batch
gradient descent, the sharpness typically climbs until it hits roughly
$2/\eta$ and then hovers right around that threshold; meanwhile, the loss
decreases over the long run even though it jumps upward on many individual
steps (Cohen et al., 2021). [The Edge of Stability](15_chapter_optimization.md#subsec_gd-edge-of-stability) runs
this experiment on a small $\tanh$ network and examines it in detail. Here we
ask a narrower question: how much of this behavior does our quadratic model
explain?

Roughly half. In the Hessian's eigenbasis, the top mode's multiplier is
$1 - \eta\lambda_{\max}$, which drops below $-1$ precisely when
$\lambda_{\max} > 2/\eta$. That coordinate then alternates in sign with growing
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
$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|^2$
for all $\mathbf{x}, \mathbf{y}$; [Section 35.3](#sec_mdl-convexity) develops both
notions. If $f$ is $L$-smooth and $\mu$-strongly convex, then at every point
it is sandwiched between two quadratics of curvatures $\mu$ and $L$. The ratio $\kappa = L/\mu$
replaces $\lambda_{\max}/\lambda_{\min}$, and gradient descent with
$\eta = 1/L$ satisfies

$$
f(\mathbf{x}_k)-f^\star \le \Big(1-\frac{1}{\kappa}\Big)^k\big(f(\mathbf{x}_0)-f^\star\big),
$$

<p align="right">(35.1.11)</p>

<a id="eq_mdl-opt-gd-rate-strongly-convex" name="eq_mdl-opt-gd-rate-strongly-convex"></a>

which again requires $O(\kappa\log\tfrac1\epsilon)$ iterations. If $f$ is
smooth and convex without being strongly convex, gradient descent still
converges to the global optimum, though at the slower sublinear rate $O(1/k)$;
drop convexity altogether, and only the stationarity bound
[Eq. 35.1.6](#eq_mdl-opt-stationarity-rate) remains. The proofs rely on convexity
and are developed in [Convergence Rates](#subsec_mdl-convergence-rates), which also
compares these general bounds against the sharper rate attained on quadratics.

### Momentum and Acceleration <a id="subsec_mdl-momentum-acceleration" name="subsec_mdl-momentum-acceleration"></a>

Gradient descent requires $O(\kappa)$ iterations because a single step size
must simultaneously accommodate the stiffest and flattest modes. Momentum
keeps the same single gradient evaluation per step, yet changes the update rule
so that both modes can contract at the same rate.

#### Heavy-Ball Momentum <a id="heavy-ball-momentum" name="heavy-ball-momentum"></a>

The geometry of the valley immediately suggests what to change. Along the steep
walls, consecutive gradients point in opposite directions (the zigzagging in
[Figure: Gradient descent on two quadratics…](#fig_mdl-opt-gd-bowl-vs-valley)), so averaging recent gradients cancels
the oscillation. Along the flat floor, consecutive gradients are small but
consistently aligned, so accumulating them builds speed. One simple mechanism
does both: give the iterate a velocity with memory. **Heavy-ball momentum**
(Polyak, 1964) replaces the plain gradient step with

$$
\mathbf{v}_{k+1} = \beta\, \mathbf{v}_k - \eta\, \nabla f(\mathbf{x}_k),
\qquad
\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1},
$$

<p align="right">(35.1.12)</p>

<a id="eq_mdl-opt-heavy-ball" name="eq_mdl-opt-heavy-ball"></a>

where $\beta \in [0, 1)$ is the momentum parameter. The velocity $\mathbf{v}_k$
is an exponentially decaying sum of past gradients. Since
$\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$, eliminating $\mathbf{v}$
gives the equivalent two-step form

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k) + \beta\,(\mathbf{x}_k - \mathbf{x}_{k-1}).
$$

Each update takes a gradient step and adds $\beta$ times the previous
displacement; setting $\beta = 0$ recovers ordinary gradient descent.

On a quadratic, the modes once again decouple. In a single mode with gradient
$\lambda u_k$, the two-step update reads
$u_{k+1} = (1 + \beta - \eta\lambda)\, u_k - \beta\, u_{k-1}$, so each iterate
depends on its two predecessors. A second-order recurrence of this form is the
discrete counterpart of a damped harmonic oscillator—a heavy ball rolling in a
bowl with friction $1 - \beta$—where $\beta$ controls the damping.

[Figure: Heavy ball on the $\kappa=10$ valley $\tfrac12(x^2+10y^2)$, with all…](#fig_mdl-opt-momentum-damping) displays the three resulting regimes on
$\mathrm{diag}(1, 10)$, all using gradient descent's optimal step
$\eta = 2/11$. With too little momentum, the path zigzags much like plain
gradient descent. With just the right amount, it settles smoothly after a
single overshoot. With too much momentum, the ball carries excess inertia and
spirals around the minimum. Next, we attach exact convergence rates to all
three regimes—and discover that achieving the fastest possible rate also calls
for a larger step size.

![Heavy ball on the $\kappa=10$ valley $\tfrac12(x^2+10y^2)$, with all three runs using gradient descent's step $\eta=2/11$. Too little momentum zigzags like gradient descent (the stiff mode's coefficient $1+\beta-\eta\lambda_{\max}$ is negative, giving a negative real root); the critically damped $\beta$ for this step is fastest; too much momentum spirals around the minimum. Reaching the optimal $\sqrt\kappa$ rate of $0.52$ requires the larger step $\eta_{\mathrm{HB}}$ of Eq. 35.1.14, at which $\beta=0.05$ would diverge.](img/mdl-opt-momentum-damping.svg)

<a id="fig_mdl-opt-momentum-damping" name="fig_mdl-opt-momentum-damping"></a>

#### The $\sqrt{\kappa}$ Law <a id="the-law" name="the-law"></a>

We now show that with the right pair $(\eta, \beta)$, every mode contracts at
the identical rate $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. For $\kappa = 10$,
this optimal pair is $\beta^\star \approx 0.27$ and
$\eta_{\mathrm{HB}} \approx 0.23$, dropping the contraction factor from
gradient descent's $0.82$ to $0.52$—reaching six digits in $27$ steps instead
of $69$. Remarkably, the entire result follows from a single algebraic fact
about one mode.

**Proposition (heavy ball contracts every mode at $\sqrt\beta$).** *Let
$0 < \beta < 1$. On $f(u) = \tfrac{\lambda}{2}u^2$, the heavy-ball iterates
obey $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$. Whenever
$(1 - \sqrt\beta)^2 \le \eta\lambda \le (1 + \sqrt\beta)^2$, both roots of the
characteristic polynomial have modulus $\sqrt\beta$, and
$|u_k| \le C\,k\,\beta^{k/2}$ for $k \ge 1$ and a constant $C$ depending on
$u_0$, $u_1$, and $\eta\lambda$. The linear factor $k$ is needed only at the
two endpoints, where the root is repeated.*

**Proof.** Substitute the trial solution $u_k = z^k$ into the recurrence and
divide by $z^{k-1}$ to obtain the characteristic equation

$$
z^2 - (1 + \beta - \eta\lambda)\, z + \beta = 0.
$$

<p align="right">(35.1.13)</p>

<a id="eq_mdl-opt-hb-char-poly" name="eq_mdl-opt-hb-char-poly"></a>

The product of the two roots is $\beta$. They form a complex-conjugate pair
whenever the discriminant $(1 + \beta - \eta\lambda)^2 - 4\beta$ is negative,
that is, when $|1 + \beta - \eta\lambda| < 2\sqrt\beta$, which rearranges to
$(1 - \sqrt\beta)^2 < \eta\lambda < (1 + \sqrt\beta)^2$. Because complex
conjugates $z, \bar z$ satisfy $|z|^2 = z\bar z = \beta$, both roots have
modulus $\sqrt\beta$ regardless of $\lambda$, and the general solution
$u_k = a z^k + b \bar z^k$ satisfies $|u_k| \le (|a| + |b|)\beta^{k/2}$. At
the two endpoints, the discriminant vanishes and we get a double real root
$(1 + \beta - \eta\lambda)/2 = \pm\sqrt\beta$. A repeated root $z$ yields the
general solution $u_k = (a + bk)z^k$, which accounts for the extra factor $k$.
$\blacksquare$

**Corollary (the tuning).** Place the two extreme modes right at the endpoints
of the complex-root interval: $\eta\lambda_{\min} = (1 - \sqrt\beta)^2$ and
$\eta\lambda_{\max} = (1 + \sqrt\beta)^2$. Every intermediate eigenvalue then
falls inside the interval, so every single mode has root modulus $\sqrt\beta$.
Taking square roots gives
$\sqrt{\eta\lambda_{\max}} - \sqrt{\eta\lambda_{\min}} = 2\sqrt\beta$ and
$\sqrt{\eta\lambda_{\max}} + \sqrt{\eta\lambda_{\min}} = 2$. Solving the
second equation for $\eta$ and dividing the first by the second gives
$\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. With the tuning

$$
\eta_{\mathrm{HB}} = \left(\frac{2}{\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}}\right)^{\!2},
\qquad
\beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{\!2},
$$

<p align="right">(35.1.14)</p>

<a id="eq_mdl-opt-hb-tuning" name="eq_mdl-opt-hb-tuning"></a>

heavy ball contracts every mode at the rate

$$
\rho_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}
\;\approx\; 1 - \frac{2}{\sqrt{\kappa}}.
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

[Figure: Heavy ball at the tuning of Eq. 35.1.14 on the $\kappa=10$ example](#fig_mdl-opt-hb-eigenvalues) makes this proof visual for $\kappa = 10$.
On the left, the modulus of the dominant root sits flat at $\sqrt\beta$ across
the entire complex-root interval. On the right, in the complex plane, every
mode's root pair lies squarely on the circle of radius
$\sqrt{\beta^\star} = 0.52$, whereas gradient descent's real multipliers
stretch out to $\pm 0.82$. By allowing the roots to move off the real axis,
momentum lets the stiff and flat modes share a single small modulus instead of
forcing the flat mode to crawl at $1 - 2/\kappa$.

The proposition also explains the exact rates of the three trajectories in
[Figure: Heavy ball on the $\kappa=10$ valley $\tfrac12(x^2+10y^2)$, with all…](#fig_mdl-opt-momentum-damping), where $\eta = 2/11$ places the two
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
at the current position $\mathbf{x}_k$, but at the look-ahead point
$\mathbf{x}_k + \beta\,\mathbf{v}_k$ where momentum is about to carry us.
**Nesterov's accelerated gradient** (Nesterov, 1983) updates via

$$
\mathbf{v}_{k+1} = \beta\, \mathbf{v}_k - \eta\, \nabla f(\mathbf{x}_k + \beta\, \mathbf{v}_k),
\qquad
\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1}.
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
$C\,k\,(1 - 1/\sqrt\kappa)^k$.*

**Proof.** In a single mode with eigenvalue $\lambda$, write
$a = 1 - \eta\lambda \in [0, 1 - 1/\kappa]$. The velocity update becomes
$v_{k+1} = a\beta v_k - \eta\lambda u_k$, giving
$u_{k+1} = a u_k + a\beta v_k$. Substituting $v_k = u_k - u_{k-1}$ yields the
recurrence $u_{k+1} = (1 + \beta)a\,u_k - \beta a\,u_{k-1}$, whose
characteristic polynomial $z^2 - (1 + \beta)a\,z + \beta a$ has discriminant
$a\,[(1 + \beta)^2 a - 4\beta]$. For our choice of $\beta$,
$(1 + \beta)^2 = 4\kappa/(\sqrt\kappa + 1)^2$. At the slow mode
$a = (\kappa - 1)/\kappa$, the bracket evaluates to
$4(\kappa - 1)/(\sqrt\kappa + 1)^2 - 4\beta = 4\beta - 4\beta = 0$, giving a
double root at $(1 + \beta)a/2 = (\sqrt\kappa - 1)/\sqrt\kappa = 1 - 1/\sqrt\kappa$.
Every stiffer mode has a smaller $a$, making the bracket strictly negative and
producing complex roots (or roots at $0$ when $a = 0$) of modulus
$\sqrt{\beta a} < \sqrt{\beta(1 - 1/\kappa)} = 1 - 1/\sqrt\kappa$.
$\blacksquare$

On quadratics, Nesterov's contraction factor is $0.684$ for $\kappa = 10$,
$0.900$ for $\kappa = 100$, and $0.968$ for $\kappa = 1000$—slightly slower
than heavy ball's $0.519$, $0.818$, and $0.939$, yet preserving the same
$\sqrt\kappa$ scaling. Crucially, unlike heavy ball, Nesterov's method keeps
its guarantees beyond quadratics, which we state here without proof
(Nesterov, 2018). On every $\mu$-strongly convex, $L$-smooth function,
Nesterov's update with the same constant $\beta$ satisfies
$f(\mathbf{x}_k) - f^\star \le C\,(1 - 1/\sqrt\kappa)^k$. (Mind the units:
this bounds the function gap $f - f^\star$, which scales as the squared
distance, so its exponent is half the exponent in the quadratic proposition.)
On smooth convex functions without strong convexity, a schedule
$\beta_k \to 1$ achieves $f(\mathbf{x}_k) - f^\star = O(1/k^2)$, improving on
gradient descent's $O(1/k)$. Moreover, this speed cannot be beaten in general:
no method that builds its iterates solely from past gradients can surpass
$O(1/k^2)$ or the $\sqrt\kappa$ dependence in the worst case, provided the
dimension is large relative to the number of iterations
(Nemirovski & Yudin, 1983). Exercise
[A lower bound for first-order methods](#ex_mdl-gradient-based-optimization-first-order-lower-bound) constructs
the worst-case function that proves this limit.

Let us now verify the iteration counts we quoted at the start of the section.
On $\mathrm{diag}(1, \kappa)$ starting from $(1, 1)$, gaining six digits
should cost gradient descent roughly $\tfrac{\kappa}{2}\log 10^6 \approx 6.9\,\kappa$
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
([The Jordan Normal Form](30_chapter_mdl-linear-algebra.md#subsec_mdl-jordan)), whose $k$-th power brings in the factor $k$.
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
curvature ([Section 35.2](#sec_mdl-curvature-methods)).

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
curvature directly ([Section 35.2](#sec_mdl-curvature-methods)), when a stationary
point is guaranteed to be a global minimum ([Section 35.3](#sec_mdl-convexity)), and
what changes when gradients are noisy
([Section 35.4](#sec_mdl-stochastic-gradient-methods)).

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_mdl-gradient-based-optimization-show-that-is-de" name="ex_mdl-gradient-based-optimization-show-that-is-de"></a>**Preconditioned descent directions.** The proposition of
   [The Steepest Direction](#subsec_mdl-descent-directions) measures the length of a direction
   with the Euclidean norm. Choosing a different norm yields a different
   steepest-descent direction.
    1. Show that $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ is a
       descent direction for every positive definite matrix $\mathbf{P}$.
    1. Measure length by
       $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$.
       Show that the minimizer of $\nabla f(\mathbf{x})^\top \mathbf{d}$ over
       $\|\mathbf{d}\|_{\mathbf{P}} = 1$ is proportional to
       $-\mathbf{P}^{-1}\nabla f(\mathbf{x})$, and identify the $\mathbf{P}$
       that recovers Newton's direction
       $-\big(\nabla^2 f(\mathbf{x})\big)^{-1}\nabla f(\mathbf{x})$, the
       subject of [Section 35.2](#sec_mdl-curvature-methods). The change of variables
       $\mathbf{u} = \mathbf{P}^{1/2}\mathbf{d}$ reduces the problem to the
       Euclidean case.

1. <a id="ex_mdl-gradient-based-optimization-smoothness-constants" name="ex_mdl-gradient-based-optimization-smoothness-constants"></a>[code] **Smoothness constants.** The smoothness constant $L$ of
   [Eq. 35.1.3](#eq_mdl-opt-smoothness) bounds the curvature of $f$, and for a
   logistic loss it can be computed directly from the data.
    1. Let $f$ be twice continuously differentiable and $L$-smooth. Show that
       $\|\nabla^2 f(\mathbf{x})\,\mathbf{v}\| \le L\,\|\mathbf{v}\|$ for all
       $\mathbf{x}$ and $\mathbf{v}$, and conclude that every Hessian
       eigenvalue lies in $[-L, L]$. This establishes the converse direction of
       the equivalence stated after [Eq. 35.1.3](#eq_mdl-opt-smoothness).
    1. Consider

       $$
       f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\, \mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2
       $$

       with labels $y_i = \pm 1$ and $\nu = 0.1$—the `loss` function that we
       will use in the data cell of [Newton's Method](#subsec_mdl-why-not-newton), where
       $\mathbf{x}_i^\top$ is the $i$-th row of
       $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n = 200$, $d = 5$, with
       independent standard Gaussian entries). Show that
       $L = \lambda_{\max}(\mathbf{X}^\top \mathbf{X})/(4n) + \nu$ is a valid
       smoothness constant and that the Hessian attains this bound at
       $\mathbf{w} = \mathbf{0}$.
    1. Compute this $L$ for a $200 \times 5$ matrix $\mathbf{X}$ of standard
       Gaussian entries and labels $y_i \in \{\pm 1\}$ drawn with
       $P(y_i = 1) = 1/(1 + \exp(-\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}}))$
       for $\mathbf{w}_{\mathrm{true}} = (1, -2, 1.5, 0, 2)$. It comes out near $0.4$ for
       every draw; explain why using
       $\lambda_{\max}(\mathbf{X}^\top\mathbf{X})/n \approx (1 + \sqrt{d/n})^2$
       for standard Gaussian entries. Count how many steps $\eta = 0.5$ (the
       reference step) and $\eta = 1/L$ each need from $\mathbf{w} = \mathbf{0}$
       to reach $\|\nabla f(\mathbf{w})\| \le 10^{-10}$. Which is faster, and
       does $\eta = 0.5$ stay below $2/L$?

1. <a id="ex_mdl-gradient-based-optimization-relaxed-smoothness" name="ex_mdl-gradient-based-optimization-relaxed-smoothness"></a>[code] **Clipping on the quartic.** Take $f(x) = \tfrac14 x^4$ and the
   clipped update $x \leftarrow x - \eta \min(1, c/|g|)\, g$ with
   $g = x^3$.
    1. Show that $3x^2 \le 4 + |x|^3$ for all $x$, with equality at
       $|x| = 2$, so that $f$ satisfies [Eq. 35.1.8](#eq_mdl-opt-relaxed-smoothness)
       with $L_0 = 4$ and $L_1 = 1$. Show also that no $L_0$ works with
       $L_1 = 0$.
    1. Run the clipped update from $x_0 = 3$ with $\eta = 0.3$ and $c = 1$,
       the step at which the unclipped iteration reached
       $6.5 \times 10^{103}$ in six steps. How many steps are clipped, and
       how far does each of them move $x$?
    1. Show that the clipped update decreases $|x|$ at every step, from every
       starting point $x_0 \neq 0$, whenever $\eta\, c^{2/3} < 2$. Treat the
       clipped case $|x| > c^{1/3}$ and the unclipped case separately. Why
       can no fixed step without clipping have this property?

1. <a id="ex_mdl-gradient-based-optimization-steepest-other-norms" name="ex_mdl-gradient-based-optimization-steepest-other-norms"></a>**Steepest descent in other norms.** ● Problem
   [Preconditioned descent directions](#ex_mdl-gradient-based-optimization-show-that-is-de)b measures length
   by a norm $\|\cdot\|_{\mathbf{P}}$ induced by an inner product. Norms that
   do not come from an inner product produce steepest directions of a very
   different form.
    1. Find the minimizers of $\nabla f(\mathbf{x})^\top \mathbf{d}$ over
       $\|\mathbf{d}\|_\infty = 1$ and over $\|\mathbf{d}\|_1 = 1$, together
       with their minimal slopes, and state when each minimizer is unique.
    1. Let the parameter be a matrix whose gradient $\mathbf{G}$ has reduced
       SVD $\mathbf{G} = \mathbf{U}\, \mathrm{diag}(\sigma_i)\, \mathbf{V}^\top$,
       let the directional slope of $\mathbf{D}$ be
       $\operatorname{tr}(\mathbf{G}^\top \mathbf{D})$, and measure length by
       the spectral norm $\|\mathbf{D}\|_2$. Show that the minimal slope over
       $\|\mathbf{D}\|_2 \le 1$ is $-\sum_i \sigma_i$, attained at
       $\mathbf{D} = -\mathbf{U} \mathbf{V}^\top$—the polar factor that Muon
       applies to its momentum matrix ([Section 9.6](15_chapter_optimization.md#sec_muon)). Writing
       $\operatorname{tr}(\mathbf{G}^\top \mathbf{D}) = \sum_i \sigma_i\, \mathbf{u}_i^\top \mathbf{D}\, \mathbf{v}_i$
       is a helpful first step. This is the steepest-descent perspective of
       Bernstein & Newhouse (2024).

1. <a id="ex_mdl-gradient-based-optimization-write-heavy-ball-eqref" name="ex_mdl-gradient-based-optimization-write-heavy-ball-eqref"></a>[code] **Heavy ball: the double root and the factor $k$.** ● Apply heavy
   ball [Eq. 35.1.12](#eq_mdl-opt-heavy-ball) to $f(u) = \tfrac{\lambda}{2} u^2$.
    1. Write one iteration as a linear map on the state $(u_k, u_{k-1})$ and
       show that the characteristic polynomial of its $2 \times 2$ matrix
       is [Eq. 35.1.13](#eq_mdl-opt-hb-char-poly).
    1. At the tuning [Eq. 35.1.14](#eq_mdl-opt-hb-tuning), the two extreme modes have
       double eigenvalues $\sqrt{\beta^\star}$ and $-\sqrt{\beta^\star}$. Show
       that the matrix then has only a single eigenvector, and that the $k$-th
       power of the Jordan block
       $\left(\begin{smallmatrix}\rho&1\\0&\rho\end{smallmatrix}\right)$ has
       entry $k\rho^{k-1}$ above the diagonal.
    1. With $\|\mathbf{e}_k\| \approx k\rho^k$ and
       $\log(1/\rho) \approx 2/\sqrt\kappa$, solve
       $k = \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$
       numerically for $\epsilon = 10^{-6}$ and
       $\kappa \in \{10, 100, 1000\}$, and compare $k/\sqrt\kappa$ with the
       momentum cell's column $8.5$, $9.3$, $10.0$.
    1. Run the momentum cell's heavy ball at $\kappa = 10^4$ and compare its
       step count with your prediction. Explain why the ratio $k/\sqrt\kappa$
       never settles to a constant as $\kappa$ grows.

1. <a id="ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle" name="ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle"></a>[code] **Heavy ball beyond quadratics.** ●
   Lessard et al. (2016) define a one-dimensional function
   through its gradient:

   $$
   \nabla f(x) = \begin{cases} 25x, & x < 1, \\ x + 24, & 1 \le x < 2, \\ 25x - 24, & x \ge 2. \end{cases}
   $$

    1. Show that $f$ is $\mu$-strongly convex with $\mu = 1$ and $L$-smooth
       with $L = 25$.
    1. Run heavy ball with the tuning [Eq. 35.1.14](#eq_mdl-opt-hb-tuning) for $300$
       steps from $x_0 = 3.3$ with zero initial velocity, and run Nesterov's
       method [Eq. 35.1.16](#eq_mdl-opt-nesterov) with $\eta = 1/L$ and
       $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ from the same start,
       where $\kappa = L/\mu$. Plot $x_k$ against $k$ for both methods.
    1. The heavy-ball iterates approach a period-three cycle that visits the
       piece $x < 1$ twice and the piece $x \ge 2$ once. Express the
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
   $\mathbf{x}_k \in \mathbf{x}_0 + \mathrm{span}\{\nabla f(\mathbf{x}_0), \ldots, \nabla f(\mathbf{x}_{k-1})\}$;
   take $\mathbf{x}_0 = \mathbf{0}$. For $p \le d$, let
   $\mathbf{A}_p \in \mathbb{R}^{d \times d}$ be zero except for its leading
   $p \times p$ block, which is tridiagonal with $2$ on the diagonal and $-1$
   on both off-diagonals, and define

   $$
   f_p(\mathbf{x}) = \frac{L}{4} \left( \tfrac12\, \mathbf{x}^\top \mathbf{A}_p\, \mathbf{x} - x_1 \right).
   $$

    1. Show that $f_p$ is convex and $L$-smooth.
    1. Show that if $\mathbf{x}$ is supported on the first $j$ coordinates,
       then $\nabla f_p(\mathbf{x})$ is supported on the first $j + 1$.
       Conclude that the $k$-th iterate of every first-order method is
       supported on the first $k$ coordinates.
    1. Show that the minimizer of $f_p$ has entries
       $x_i^\star = 1 - i/(p+1)$ for $i \le p$ and zero beyond, that the
       minimum value is $-\frac{L}{8}\big(1 - \frac{1}{p+1}\big)$, and that
       $\|\mathbf{x}^\star\|^2 \le (p+1)/3$.
    1. Let $2k + 1 \le d$. The functions $f_{2k+1}$ and $f_k$ agree on all
       vectors supported on the first $k$ coordinates. Use this fact to show
       that every first-order method applied to $f_{2k+1}$ satisfies, with
       $\mathbf{x}^\star$ the minimizer of $f_{2k+1}$,

       $$
       f_{2k+1}(\mathbf{x}_k) - \min f_{2k+1} \;\ge\; \frac{3L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{32\,(k+1)^2}.
       $$

       Because the construction requires $d \ge 2k + 1$, the bound governs
       roughly the first $d/2$ iterations. In fixed dimension, long runs can
       eventually do better asymptotically, but for neural networks with $d$ in
       the millions this restriction never bites.
    1. For $k \in \{5, 10, 25, 50, 100, 200, 400\}$, run $k$ steps of gradient
       descent with $\eta = 1/L$ and of Nesterov's update
       [Eq. 35.1.16](#eq_mdl-opt-nesterov) with $\eta = 1/L$ and
       $\beta_j = (j-1)/(j+2)$ at step $j = 1, 2, \ldots$ on $f_{2k+1}$ with
       $d = 2k + 1$, and divide each suboptimality gap by the lower bound.
       Which ratio stays bounded as $k$ grows?

1. <a id="ex_mdl-gradient-based-optimization-edge-of-stability-momentum" name="ex_mdl-gradient-based-optimization-edge-of-stability-momentum"></a>[code] **Edge of stability with momentum.** ●●
   Cohen et al. (2021) report that when momentum is added, the
   sharpness settles at a threshold different from $2/\eta$.
    1. Use the iteration matrix from problem
       [Heavy ball: the double root and the factor $k$](#ex_mdl-gradient-based-optimization-write-heavy-ball-eqref)a to
       show that heavy ball [Eq. 35.1.12](#eq_mdl-opt-heavy-ball) on
       $f(x) = \tfrac{\lambda}{2} x^2$ with $0 \le \beta < 1$ converges if and
       only if $0 < \eta\lambda < 2 + 2\beta$. Derive the corresponding
       stability interval for Nesterov's update [Eq. 35.1.16](#eq_mdl-opt-nesterov).
    1. Modify the edge-of-stability experiment of
       [The Edge of Stability](15_chapter_optimization.md#subsec_gd-edge-of-stability) to train with heavy ball
       and with Nesterov's update for $\beta \in \{0.25, 0.5\}$, choosing for
       each run a step size whose predicted threshold lies between $5$ and
       $12$. Track the sharpness against both $2/\eta$ and your threshold from
       (a).
    1. At which threshold does the sharpness settle? What does this imply for
       choosing $\eta$ from a sharpness measured at initialization when
       training with momentum?

[Discussions](https://d2l.discourse.group/t/36828)

## Curvature Methods: Newton, Quasi-Newton, and Trust Regions <a id="sec_mdl-curvature-methods" name="sec_mdl-curvature-methods"></a>

Gradient descent never measures the curvature of the function it minimizes;
it only endures it. The steepest direction caps the step size, the flattest
direction then crawls, and the number of iterations grows with the condition
number $\kappa$, or with $\sqrt\kappa$ once momentum is added
([Momentum and Acceleration](#subsec_mdl-momentum-acceleration)). On our running example
$\tfrac12(x_1^2 + 1000\,x_2^2)$, that came to $6{,}908$ steps of gradient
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
([Section 35.5](#sec_mdl-adaptive-stochastic-methods)), and the damping added to
curvature matrices plays the same stabilizing role as a trust region. The
central result to keep in mind is the quadratic convergence of Newton's
method [Eq. 35.2.3](#eq_mdl-opt-newton-error); the subsection on quasi-Newton
methods may be skipped on a first reading. From
[Section 35.1](#sec_mdl-gradient-based-optimization), we carry over two ingredients:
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
length of the step ([Second-Order Steps and Newton's Method](15_chapter_optimization.md#subsec_gd-newton)). Writing
$\mathbf{g}_k = \nabla f(\mathbf{x}_k)$, we approximate $f$ near
$\mathbf{x}_k$ by its second-order Taylor expansion in the displacement
$\mathbf{p}$:

$$
m_k(\mathbf{p}) = f(\mathbf{x}_k) + \mathbf{g}_k^\top \mathbf{p} + \tfrac12\, \mathbf{p}^\top \nabla^2 f(\mathbf{x}_k)\, \mathbf{p}.
$$

<p align="right">(35.2.1)</p>

<a id="eq_mdl-opt-newton-model" name="eq_mdl-opt-newton-model"></a>

When the Hessian $\nabla^2 f(\mathbf{x}_k)$ is positive definite, the model
$m_k$ is a strictly convex bowl with a unique minimizer, found by setting
$\nabla m_k(\mathbf{p}) = \mathbf{g}_k + \nabla^2 f(\mathbf{x}_k)\,\mathbf{p} = \mathbf{0}$.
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
$\nabla f^\top \mathbf{d} = -\nabla f^\top \mathbf{P}^{-1}\nabla f < 0$.
In fact, Newton's direction is simply the direction of steepest descent when
step lengths are measured in the norm induced by the Hessian rather than the
Euclidean norm (exercise
[Preconditioned descent directions](#ex_mdl-gradient-based-optimization-show-that-is-de)).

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
$\|\nabla^2 f(\mathbf{x}) - \nabla^2 f(\mathbf{y})\| \le L_2\|\mathbf{x} - \mathbf{y}\|$.
If $\mathbf{x}_k$ lies in the ball, then*

$$
\|\mathbf{e}_{k+1}\| \;\le\; \frac{L_2}{2\mu}\, \|\mathbf{e}_k\|^2.
$$

<p align="right">(35.2.3)</p>

<a id="eq_mdl-opt-newton-error" name="eq_mdl-opt-newton-error"></a>

**Proof.** Abbreviate $\nabla^2 f_k = \nabla^2 f(\mathbf{x}_k)$. Because
$\nabla f(\mathbf{x}^\star) = \mathbf{0}$, subtracting $\mathbf{x}^\star$
from the Newton update yields
$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\big[\nabla^2 f_k\,\mathbf{e}_k - (\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star))\big]$.
Applying the fundamental theorem of calculus along the line segment from
$\mathbf{x}^\star$ to $\mathbf{x}_k$ expresses the gradient difference as
$\int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$,
so the bracketed term becomes
$\int_0^1 \big[\nabla^2 f_k - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$.
Since $\mathbf{x}_k$ and $\mathbf{x}^\star + t\mathbf{e}_k$ are separated by
$(1 - t)\mathbf{e}_k$, the Lipschitz bound on the Hessian gives this integral
norm at most
$\int_0^1 L_2(1 - t)\|\mathbf{e}_k\|^2\,dt = \tfrac{L_2}{2}\|\mathbf{e}_k\|^2$.
Combining this with $\|(\nabla^2 f_k)^{-1}\| \le 1/\mu$ completes the
proof. $\blacksquare$

To read what [Eq. 35.2.3](#eq_mdl-opt-newton-error) implies, multiply both sides by
$L_2/(2\mu)$:
$\tfrac{L_2}{2\mu}\|\mathbf{e}_{k+1}\| \le \big(\tfrac{L_2}{2\mu}\|\mathbf{e}_k\|\big)^2$.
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
$f(\mathbf{x}_k + \alpha\mathbf{p}_k) \le f(\mathbf{x}_k) + c\,\alpha\,\mathbf{g}_k^\top\mathbf{p}_k$
holds (the general-direction form of the Armijo rule in [Section 35.1](#sec_mdl-gradient-based-optimization)). Near a
minimizer with a positive definite Hessian, the full step $\alpha = 1$
automatically passes this test whenever $c < \tfrac12$, so damping adds no
overhead once quadratic convergence kicks in.

To test these predictions in code, we use $\ell_2$-regularized logistic
regression on $n = 200$ synthetic examples in $d = 5$ dimensions,

$$
f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\,\mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2,
\qquad \nu = 0.1,
$$

with binary labels $y_i = \pm 1$ sampled from a logistic model (we write
$\nu$ for the weight-decay coefficient to reserve $\lambda$ for eigenvalues).
The setup cell below also computes a reference optimum $\mathbf{w}^\star$
using $4{,}000$ gradient steps of size $\eta = 0.5$, which is safely below
$2/L$ because $L = \lambda_{\max}(\mathbf{X}^\top\mathbf{X})/(4n) + \nu$ is
roughly $0.4$ here (exercise
[Smoothness constants](#ex_mdl-gradient-based-optimization-smoothness-constants)).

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
at its optimal fixed step size ([Momentum and Acceleration](#subsec_mdl-momentum-acceleration)).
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
([Second-Order Steps and Newton's Method](15_chapter_optimization.md#subsec_gd-newton)). Practical alternatives either approximate the
Hessian from gradients, as in the quasi-Newton methods below, or use cheap
diagonal and structured preconditioners
([Section 35.5](#sec_mdl-adaptive-stochastic-methods)).

#### Saddle Points <a id="saddle-points" name="saddle-points"></a>

Computational cost is not the only drawback of Newton's method, nor is it the
most instructive one. Because the Newton step solves $\nabla m_k = \mathbf{0}$,
it jumps to the stationary point of the quadratic model whether that point is
a minimum, a maximum, or a saddle. Return to the function
$f(x, y) = \tfrac12 x^2 + \cos y$ from
[Section 35.1](#sec_mdl-gradient-based-optimization), which has a saddle at the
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
\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k .
$$

<p align="right">(35.2.4)</p>

<a id="eq_mdl-opt-secant" name="eq_mdl-opt-secant"></a>

Among all symmetric matrices satisfying [Eq. 35.2.4](#eq_mdl-opt-secant), **BFGS**
(named after Broyden, Fletcher, Goldfarb, and Shanno) chooses the one closest
to the previous estimate $\mathbf{M}_k$ in a suitably weighted Frobenius
norm:

$$
\mathbf{M}_{k+1}
=(\mathbf{I}-\gamma_k\mathbf s_k\mathbf y_k^\top)\,\mathbf{M}_k\,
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
because $\gamma\,\mathbf{s}^\top\mathbf{y} = 1$, while leaving every vector
orthogonal to $\mathbf{s}$ untouched. Thus the first term erases what
$\mathbf{M}_k$ previously predicted along $\mathbf{y}$, and the second term
writes in the new observation:
$\mathbf{M}_{k+1}\mathbf{y} = \gamma\,\mathbf{s}\,(\mathbf{s}^\top\mathbf{y}) = \mathbf{s}$,
satisfying the secant equation.

Just as importantly, the update preserves positive definiteness, ensuring
that the next search direction $-\mathbf{M}_{k+1}\nabla f(\mathbf{x}_{k+1})$
remains a descent direction. For any nonzero vector $\mathbf{z}$, set
$\mathbf{w} = (\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top)\mathbf{z}$, so
that
$\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + \gamma(\mathbf{s}^\top\mathbf{z})^2$.
When $\mathbf{M}_k \succ 0$ and $\gamma > 0$, both terms are nonnegative and
cannot vanish simultaneously: $\mathbf{w} = \mathbf{0}$ forces
$\mathbf{z} = \gamma(\mathbf{s}^\top\mathbf{z})\,\mathbf{y}$, which requires
$\mathbf{s}^\top\mathbf{z} \neq 0$. The requirement $\gamma > 0$ is the
**curvature condition** $\mathbf{y}_k^\top\mathbf{s}_k > 0$, meaning that the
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
\min_{\|\mathbf p\|\le\Delta_k}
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
$\|\mathbf{p}\| \le \Delta$ solves [Eq. 35.2.6](#eq_mdl-opt-trust-region) if and only
if there is a $\tau \ge 0$ with*

$$
(\mathbf{B} + \tau\mathbf{I})\,\mathbf{p} = -\mathbf{g},
\qquad \mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0},
\qquad \tau\,(\Delta - \|\mathbf{p}\|) = 0.
$$

This result is Theorem 4.1 of Nocedal & Wright (2006); exercise
[Trust region at a saddle](#ex_mdl-gradient-based-optimization-trust-region-saddle) proves the
sufficiency of these conditions. Geometrically, the trust region adds a
uniform shift $\tau$ to every eigenvalue of $\mathbf{B}$, just enough to
make the shifted quadratic convex. Two cases arise. When $\mathbf{B}$ is
positive definite and the unconstrained Newton step already lies inside the
ball, we have $\tau = 0$ and simply take the Newton step. Otherwise the
solution lies on the boundary $\|\mathbf{p}\| = \Delta$, and $\tau$ is the
root of the scalar equation
$\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ over
$\tau > -\lambda_{\min}(\mathbf{B})$, where the left-hand side decreases
strictly as $\tau$ grows.

This scalar equation fails to have a root only in the degenerate *hard case*,
when $\mathbf{g}$ is orthogonal to the eigenvectors associated with the
smallest eigenvalue of $\mathbf{B}$ (explored in part d of exercise
[Trust region at a saddle](#ex_mdl-gradient-based-optimization-trust-region-saddle)). As we will
see in [Section 35.6](#sec_mdl-constrained-optimization-duality), the shift $\tau$
is simply the Lagrange multiplier enforcing the constraint
$\tfrac12\|\mathbf{p}\|^2 \le \tfrac12\Delta^2$.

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
well. In the implementation below, we accept the step whenever $r_k > 0.1$.
Independently, we shrink the radius to $\Delta \leftarrow \Delta/4$ whenever
$r_k < \tfrac14$, and we double it when $r_k > \tfrac34$ and the step hit
the boundary $\|\mathbf{p}_k\| = \Delta_k$.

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
when $\mathbf{B} \succ \mathbf{0}$ and $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$,
and otherwise bisects on $\tau$ until
$\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$:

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
norm $\|\mathbf{p}\|$, shift $\tau$, agreement ratio $r$, and radius $\Delta$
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
([Section 34.5](31_chapter_mdl-calculus.md#sec_mdl-matrix-calculus-autodiff)). Even with that speedup, neither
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
       follow $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{P}^{-1} \nabla f(\mathbf{x}_k)$
       for a positive definite matrix $\mathbf{P}$, and find $\mathbf{P}$. By
       problem [Preconditioned descent directions](#ex_mdl-gradient-based-optimization-show-that-is-de)b
       this direction is the steepest one in the norm $\|\cdot\|_{\mathbf{P}}$.
       What is $\|\mathbf{x}\|_{\mathbf{P}}$ in the coordinates $\mathbf{y}$?
    1. For $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$ with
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
       for all $j < k$ and the steps $\mathbf{s}_0, \ldots, \mathbf{s}_{k-1}$,
       $\mathbf{s}_k$ are $\mathbf{A}$-conjugate, then
       $\mathbf{M}_{k+1}\mathbf{y}_j = \mathbf{s}_j$ for all $j \le k$. (Hint:
       $\mathbf{s}_j^\top\mathbf{y}_k = \mathbf{s}_j^\top\mathbf{A}\mathbf{s}_k = 0$
       for $j < k$.) Conclude that after $d$ linearly independent steps
       $\mathbf{M}_d\mathbf{A} = \mathbf{I}$.
    1. Run the BFGS loop of the text in $d = 6$ dimensions, on a randomly
       rotated quadratic with eigenvalues from $1$ to $1000$. Print
       $\max_{j \le k}\|\mathbf{M}_{k+1}\mathbf{y}_j - \mathbf{s}_j\|$
       after each step, and confirm that it stays at rounding level and that
       $\mathbf{M}_6 = \mathbf{A}^{-1}$. How far from the minimizer is
       gradient descent at its best fixed step after the same six
       gradients?
    1. The symmetric rank-one update
       $\mathbf{M}_{k+1} = \mathbf{M}_k + \frac{(\mathbf{s} - \mathbf{M}_k\mathbf{y})(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top}{(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top\mathbf{y}}$
       also satisfies the secant equation. Show by a $2 \times 2$ example that
       it need not stay positive definite even when $\mathbf{y}^\top\mathbf{s} > 0$,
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
       $\tau(\Delta - \|\mathbf{p}\|) = 0$, then every $\|\mathbf{q}\| \le \Delta$
       satisfies
       $m(\mathbf{q}) \ge m(\mathbf{p}) + \tfrac{\tau}{2}(\|\mathbf{p}\|^2 - \|\mathbf{q}\|^2) \ge m(\mathbf{p})$.
       (Hint: expand $m(\mathbf{q}) - m(\mathbf{p})$ around $\mathbf{p}$ and use
       $\mathbf{g} = -(\mathbf{B} + \tau\mathbf{I})\mathbf{p}$.)
    1. For $\Delta = \tfrac12$ find $\tau \ge 1$ by bisection on
       $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ (the answer
       is $\tau \approx 1.65$, $\mathbf{p} \approx (-0.19, 0.46)$), and check
       that the step increases the coordinate with negative curvature while
       the Newton step decreases it.
    1. Replace $\mathbf{g}$ by $(\tfrac12, 0)$. Show that
       $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \tfrac12/(1 + \tau) \le \tfrac14$
       for all $\tau > 1$, so the boundary equation has no solution with
       $\tau > 1$. Find the minimizers on the ball directly (they have
       $\tau = 1$ and $p_2 = \pm\sqrt{\Delta^2 - p_1^2}$), and explain in one
       sentence what the ball does with a direction of negative curvature that
       the gradient does not see.

[Discussions](https://d2l.discourse.group/t/36879)

## Convexity <a id="sec_mdl-convexity" name="sec_mdl-convexity"></a>

When a training run finishes, we usually know only one thing about the point
where it stopped: the loss no longer decreases there. Gradient descent with a
safe step size reliably reaches such a point, where the gradient is nearly zero
([Section 35.1](#sec_mdl-gradient-based-optimization)), and Newton's method gets there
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
[Consequences of Convexity](#subsec_mdl-why-convexity-matters). Two examples will accompany us
throughout: the chapter's running quadratic $\tfrac12(x_1^2 + 1000\,x_2^2)$ for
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
\theta \mathbf{x} + (1 - \theta)\, \mathbf{y} \in C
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

![Convex versus nonconvex sets. Left: a convex set, where the segment between any two points stays inside. Middle: a nonconvex crescent, where a chord between two of its points passes outside the set. Right: the probability simplex $\{\mathbf{p}\succeq0,\ \mathbf{1}^\top\mathbf{p}=1\}$ and a half-space $\{\mathbf{x}:\mathbf{a}^\top\mathbf{x}\leq b\}$, both convex.](img/mdl-opt-convex-vs-nonconvex-set.svg)

<a id="fig_mdl-opt-convex-vs-nonconvex-set" name="fig_mdl-opt-convex-vs-nonconvex-set"></a>

To see what the definition rules out, consider the annulus
$\{\mathbf{x} : 1 \le \|\mathbf{x}\| \le 2\}$. It contains both
$(\tfrac32, 0)$ and $(-\tfrac32, 0)$, yet their midpoint is the origin, which
lies in the hole. A single missing midpoint is enough to violate
[Eq. 35.3.1](#eq_mdl-opt-convex-set).

Three families of convex sets cover almost everything we meet in this chapter.
First, any hyperplane $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ and any
half-space $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ are convex
because $\mathbf{a}^\top\mathbf{x}$ is linear: a weighted average of two
numbers equal to $b$ (or at most $b$) is again equal to $b$ (or at most $b$).
Second, any norm ball $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ is convex by the
triangle inequality and homogeneity,
$\|\theta\mathbf{x} + (1-\theta)\mathbf{y}\| \le \theta\|\mathbf{x}\| + (1-\theta)\|\mathbf{y}\| \le r$.
This single check covers both the $\ell_2$ balls of weight decay and gradient
clipping and the $\ell_1$ balls of sparsity-inducing regularization. Third is
the probability simplex
$\Delta = \{\mathbf{p} \in \mathbb{R}^d : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$,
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
(Exercise [Convex combinations and Jensen's inequality](#ex_mdl-convexity-prove-jensen-s-finite)). Seen this way, the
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
f\left(\theta \mathbf{x} + (1 - \theta)\, \mathbf{y}\right)
\;\le\; \theta f(\mathbf{x}) + (1 - \theta) f(\mathbf{y})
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
\theta x^2 + (1-\theta) y^2 - \left(\theta x + (1-\theta) y\right)^2 = \theta(1-\theta)(x-y)^2 \;\ge\; 0.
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
$\{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$. A function $f$ is convex if and
only if its epigraph is a convex set, because a chord between two points of the
epigraph stays above the graph precisely when [Eq. 35.3.2](#eq_mdl-opt-chord) holds.
Convexity also passes from functions to sets via their **sublevel sets**
$\{\mathbf{x} \in C : f(\mathbf{x}) \le c\}$: if $f(\mathbf{x}) \le c$ and
$f(\mathbf{y}) \le c$, the chord inequality immediately gives
$f(\theta\mathbf{x} + (1-\theta)\mathbf{y}) \le \theta c + (1-\theta) c = c$.
This is why any inequality constraint $g(\mathbf{x}) \le 0$ with a convex $g$
automatically carves out a convex feasible region.
[Figure: Epigraphs and sublevel sets](#fig_mdl-opt-epigraph-sublevel)(a) shows both sets for a parabola.

![Epigraphs and sublevel sets. (a) The epigraph of the convex function $f(x) = \tfrac12 x^2 + \tfrac14$ (shaded, continuing upward without bound) is a convex set, so the chord between any two of its points stays inside it. Cutting the epigraph at height $c$ and projecting onto the $x$-axis gives the sublevel set $\{f \le c\}$. (b) Every sublevel set of $f(x) = \sqrt{|x|}$ is an interval, yet the epigraph is not convex: the midpoint of the chord lies below the graph.](img/mdl-opt-epigraph-sublevel.svg)

<a id="fig_mdl-opt-epigraph-sublevel" name="fig_mdl-opt-epigraph-sublevel"></a>

Be careful, though: the converse does not hold. Every sublevel set of
$f(x) = \sqrt{|x|}$ is a convex interval $\{|x| \le c^2\}$, yet $f$ itself is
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
$\mathbf{y} \in C$ be any other point. For sufficiently small $\theta > 0$, the
point $\mathbf{z}_\theta = (1-\theta)\mathbf{x}^\star + \theta\mathbf{y}$ along
the segment toward $\mathbf{y}$ falls inside the neighborhood where
$\mathbf{x}^\star$ is minimal. Combining local minimality with the chord
inequality gives

$$
f(\mathbf{x}^\star) \;\le\; f(\mathbf{z}_\theta)
\;\le\; (1-\theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y}).
$$

Subtract $(1-\theta)f(\mathbf{x}^\star)$ from both sides and divide by
$\theta > 0$ to obtain $f(\mathbf{x}^\star) \le f(\mathbf{y})$. $\blacksquare$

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
of $46\%$, matching the prediction up to the sampling noise of $500$ starts.

Both experiments ran the exact same optimizer; only the objective changed.
Convexity eliminates the second basin, though it does not by itself guarantee
that gradient descent will reach the minimizer—that still requires smoothness
and a safe step size, as in [Descent Directions and Smoothness](#subsec_mdl-gd-smoothness).

#### The First-Order Condition <a id="the-first-order-condition" name="the-first-order-condition"></a>

The chord condition has the virtue of needing no derivatives, but optimization
proofs are built out of gradients. When $f$ is differentiable, convexity takes
an equivalent first-order form: the tangent hyperplane at any point is a
*global under-estimator* of the function,

$$
f(\mathbf{y}) \;\ge\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top (\mathbf{y} - \mathbf{x})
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
$\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v}$ is the second derivative
of $f$ along the line in direction $\mathbf{v}$
([Section 34.2](31_chapter_mdl-calculus.md#sec_mdl-multivariable_calculus)).

This matrix test settles three workhorse examples immediately. First, a
quadratic $\tfrac12\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{b}^\top\mathbf{x}$
with symmetric $\mathbf{A}$ has constant Hessian $\mathbf{A}$, so it is convex
if and only if $\mathbf{A} \succeq 0$. Second, the least-squares loss
$\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ for a design matrix
$\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n$ examples, $d$ weights) has
Hessian $\mathbf{X}^\top \mathbf{X}$; because
$\mathbf{v}^\top \mathbf{X}^\top\mathbf{X} \mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$
for every $\mathbf{v}$, least squares is always convex
([Positive Definiteness](30_chapter_mdl-linear-algebra.md#subsec_mdl-psd)). Third, the scalar functions $e^x$, $-\log x$, and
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
\;\le\; f(\mathbf{y}) - f(\mathbf{x}).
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
$g''(t) = (\mathbf{y} - \mathbf{x})^\top \nabla^2 f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))\,(\mathbf{y} - \mathbf{x}) \ge 0$.
By Taylor's theorem with the Lagrange remainder
([Section 34.1](31_chapter_mdl-calculus.md#sec_mdl-single_variable_calculus)),
$g(1) = g(0) + g'(0) + \tfrac12 g''(\tau)$ for some $\tau \in (0, 1)$. Dropping
the nonnegative remainder yields [Eq. 35.3.3](#eq_mdl-opt-first-order).

*(First-order $\Rightarrow$ second-order.)* Suppose for contradiction that
$\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} < 0$ for some
$\mathbf{x} \in C$ and direction $\mathbf{v}$. Expanding $f$ along $\mathbf{v}$
gives

$$
f(\mathbf{x} + t\mathbf{v}) = f(\mathbf{x}) + t\, \nabla f(\mathbf{x})^\top\mathbf{v}
+ \frac{t^2}{2}\, \mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} + o(t^2).
$$

For sufficiently small $t > 0$, the negative quadratic term dominates the
$o(t^2)$ remainder, so $f(\mathbf{x} + t\mathbf{v})$ drops strictly below the
tangent value $f(\mathbf{x}) + t \nabla f(\mathbf{x})^\top\mathbf{v}$,
contradicting [Eq. 35.3.3](#eq_mdl-opt-first-order). $\blacksquare$

#### A Numerical Check of the Three Tests <a id="a-numerical-check-of-the-three-tests" name="a-numerical-check-of-the-three-tests"></a>

Let us put all three tests to work numerically on two losses: the least-squares
objective $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$
with $n = 20$ random examples and $d = 2$ weights, and the double well $\phi$
from our opening experiment. For least squares we already know the exact
formulas for the violations: expanding the squares as we did for $x^2$ gives
the chord gap (graph minus chord) as
$-\tfrac12\theta(1-\theta)\|\mathbf{X}(\mathbf{u} - \mathbf{v})\|^2$ and the
tangent gap (tangent minus graph) as
$-\tfrac12\|\mathbf{X}(\mathbf{v} - \mathbf{u})\|^2$, both nonpositive. For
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
$\mu > 0$, a function $f$ is **$\mu$-strongly convex** if subtracting a
quadratic of curvature $\mu$ leaves a convex function—that is, if
$h(\mathbf{x}) = f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ is convex.
When $f$ is differentiable, applying the first-order condition to $h$ (whose
gradient is $\nabla f(\mathbf{x}) - \mu\mathbf{x}$) and using the identity
$\|\mathbf{y}\|^2 - \|\mathbf{x}\|^2 - 2\mathbf{x}^\top(\mathbf{y} - \mathbf{x}) = \|\mathbf{y} - \mathbf{x}\|^2$
yields the equivalent inequality

$$
f(\mathbf{y}) \;\ge\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})
+ \frac{\mu}{2}\, \|\mathbf{y} - \mathbf{x}\|^2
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
to be strongly convex on any neighborhood of $0$ because $f''(0) = 0 < \mu$ for
every $\mu > 0$. Notice also a practical bonus: adding the ridge penalty
$\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ to any convex loss immediately makes the
sum $\lambda$-strongly convex, because subtracting
$\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ recovers the original convex loss. Weight
decay does not just shrink parameters; it guarantees strong convexity.

![(a) Convex, strictly convex, strongly convex: $x$ has chords on its graph, $x^4$ is flat at the origin, $x^2$ curves everywhere. (b) A $\mu$-strongly convex, $L$-smooth function, here $f(x)=\tfrac12x^2+3\log\cosh x$, lies between two parabolas tangent at $x_0=1$, with curvatures $\mu=1$ and $L=4$; their ratio is $\kappa$.](img/mdl-opt-convexity-hierarchy.svg)

<a id="fig_mdl-opt-convexity-hierarchy" name="fig_mdl-opt-convexity-hierarchy"></a>

Strong convexity is the natural counterpart to smoothness. Recall from
[Descent Directions and Smoothness](#subsec_mdl-gd-smoothness) that $f$ is **$L$-smooth** when its gradient
is $L$-Lipschitz,
$\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$;
for a convex twice-differentiable function, this means
$\nabla^2 f \preceq L\mathbf{I}$. Smoothness places a quadratic ceiling above
the graph,
$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$,
while strong convexity places a quadratic floor [Eq. 35.3.4](#eq_mdl-opt-strong-convexity)
beneath it. Together they sandwich $f$ between two tangent parabolas of
curvatures $\mu$ and $L$, as illustrated in
[Figure: (a) Convex, strictly convex, strongly convex: $x$ has chords on its…](#fig_mdl-opt-convexity-hierarchy)(b) for
$f(x) = \tfrac12 x^2 + 3\log\cosh x$, whose second derivative
$f''(x) = 1 + 3/\cosh^2 x$ ranges between $\mu = 1$ and $L = 4$.

The ratio $\kappa = L/\mu$ is the **condition number**, generalizing the
eigenvalue ratio we encountered for quadratics in
[The Quadratic Model and the Condition Number](#subsec_mdl-quadratic-model). On our running quadratic
$\tfrac12(x_1^2 + 1000\,x_2^2)$, the extreme curvatures are $\mu = 1$ and
$L = 1000$, giving $\kappa = 10^3$.

#### Subgradients <a id="subgradients" name="subgradients"></a>

Important losses such as the $\ell_1$ norm $\|\mathbf{x}\|_1$ and the hinge
loss $\max(0, 1 - z)$ have sharp corners, where no gradient exists and
[Eq. 35.3.3](#eq_mdl-opt-first-order) cannot be written as stated. Rather than give
up on the tangent bound, we keep the *job* the gradient was doing—producing a
global linear under-estimator—and turn that job into a definition. A vector
$\mathbf{g}$ is a **subgradient** of $f$ at $\mathbf{x}$ if

$$
f(\mathbf{y}) \;\ge\; f(\mathbf{x}) + \mathbf{g}^\top (\mathbf{y} - \mathbf{x})
\qquad \textrm{for all } \mathbf{y}.
$$

<p align="right">(35.3.5)</p>

<a id="eq_mdl-opt-subgradient" name="eq_mdl-opt-subgradient"></a>

The set of all subgradients at $\mathbf{x}$ is called the **subdifferential**,
written $\partial f(\mathbf{x})$. Wherever a convex function $f$ is
differentiable, the subdifferential collapses to a single vector,
$\{\nabla f(\mathbf{x})\}$. At a corner, however, it fans out into a whole set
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
dimension the reason is elementary. For any three points $a < b < c$ in an open
interval where $f$ is convex, rearranging the chord inequality at $b$ gives

$$
\frac{f(b) - f(a)}{b - a} \;\le\; \frac{f(c) - f(a)}{c - a} \;\le\; \frac{f(c) - f(b)}{c - b},
$$

meaning that chord slopes are nondecreasing from left to right. Consequently,
the difference quotient $q(x) = (f(x) - f(x_0))/(x - x_0)$ at any interior
point $x_0$ is nondecreasing in $x$, so its one-sided limits—the left and right
derivatives $f'_-(x_0) \le f'_+(x_0)$—both exist and are finite. Every slope
$g \in [f'_-(x_0), f'_+(x_0)]$ is a subgradient: for $y > x_0$ we have
$q(y) \ge f'_+(x_0) \ge g$, which rearranges to
$f(y) \ge f(x_0) + g(y - x_0)$, and the case $y < x_0$ is symmetric.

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

### Consequences of Convexity <a id="subsec_mdl-why-convexity-matters" name="subsec_mdl-why-convexity-matters"></a>

The rest of this book draws on three major consequences of convexity, and all
three spring from the same geometric source: a supporting line or hyperplane
that bounds the function from below everywhere. Averaged over a random
variable, that bound yields Jensen's inequality. Evaluated at a stationary
point, it certifies global optimality—sharpening what
[Local Minima Are Global](#subsec_mdl-local-global) deduced from the chord condition alone.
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
[Figure: Two equivalent conditions](#fig_mdl-opt-chord-above-graph)(a): the chord inequality is making this
exact comparison for a two-point distribution with weights $\theta$ and
$1 - \theta$, and the gap $\theta(1-\theta)(x - y)^2$ we computed earlier for
$x^2$ is that distribution's variance.

Nothing about this argument is restricted to two points. Applying
[Eq. 35.3.2](#eq_mdl-opt-chord) inductively (Exercise
[Convex combinations and Jensen's inequality](#ex_mdl-convexity-prove-jensen-s-finite)) gives the finite form

$$
f\left(\sum_i \theta_i \mathbf{x}_i\right) \;\le\; \sum_i \theta_i\, f(\mathbf{x}_i),
\qquad \theta_i \ge 0,\ \sum_i \theta_i = 1.
$$

<p align="right">(35.3.6)</p>

<a id="eq_mdl-opt-jensen-finite" name="eq_mdl-opt-jensen-finite"></a>

Because nonnegative weights summing to one define a discrete probability
distribution on the points $\mathbf{x}_i$, the natural generalization replaces
the finite average with an arbitrary expectation.

**Proposition (Jensen's inequality).** *Let $f$ be convex on a convex set
$C \subseteq \mathbb{R}^d$, and let $\mathbf{Z}$ be a random vector taking
values in $C$, with $\mathbb{E}\|\mathbf{Z}\| < \infty$ and mean
$\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ in the interior of $C$. Then*

$$
f\left(\mathbf{m}\right) \;\le\; \mathbb{E}\left[f(\mathbf{Z})\right].
$$

<p align="right">(35.3.7)</p>

<a id="eq_mdl-opt-jensen" name="eq_mdl-opt-jensen"></a>

*If $f$ is strictly convex, equality holds if and only if
$\mathbf{Z} = \mathbf{m}$ with probability one.*

**Proof.** Because $\mathbf{m}$ lies in the interior of $C$, $f$ has at least
one subgradient $\mathbf{g} \in \partial f(\mathbf{m})$. The supporting
hyperplane at $\mathbf{m}$ bounds $f$ for every outcome at once: by
[Eq. 35.3.5](#eq_mdl-opt-subgradient),

$$
f(\mathbf{Z}) \;\ge\; f(\mathbf{m}) + \mathbf{g}^\top (\mathbf{Z} - \mathbf{m}).
$$

Now take expectations of both sides. Because
$\mathbb{E}[\mathbf{Z} - \mathbf{m}] = \mathbf{0}$, the linear term vanishes,
leaving $\mathbb{E}[f(\mathbf{Z})] \ge f(\mathbf{m})$. When $f$ is strictly
convex, this supporting hyperplane touches the graph *only* at $\mathbf{m}$: if
it also touched at some $\mathbf{x} \neq \mathbf{m}$, strict convexity would
force
$f\bigl(\tfrac{\mathbf{x} + \mathbf{m}}{2}\bigr) < \tfrac12 f(\mathbf{x}) + \tfrac12 f(\mathbf{m})$,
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
proving that KL divergence is never negative; [Section 37.1](34_chapter_mdl-information-theory.md#sec_mdl-information_theory)
meets this same result as Gibbs' inequality.

**Corollary (nonnegativity of KL divergence).** *For probability
distributions $p$ and $q$ on a common finite alphabet, with $q(x) > 0$
wherever $p(x) > 0$,*

$$
D_{\textrm{KL}}(p \,\|\, q) \;=\; \sum_x p(x) \log \frac{p(x)}{q(x)} \;\ge\; 0,
$$

*with equality if and only if $p = q$.*

**Proof.** Draw $Z \sim p$ and apply Jensen's inequality to the strictly
convex function $-\log$ and the positive random variable $R = q(Z)/p(Z)$:

$$
D_{\textrm{KL}}(p \,\|\, q)
= \mathbb{E}_p\left[-\log R\right]
\;\ge\; -\log \mathbb{E}_p[R]
= -\log \sum_{x : p(x) > 0} p(x)\, \frac{q(x)}{p(x)}
\;\ge\; -\log 1 = 0,
$$

where the last step uses $\sum_{x : p(x) > 0} q(x) \le 1$. By the equality
condition of Jensen's inequality, equality holds if and only if $R$ is constant
with probability one and $q$ places no mass outside the support of $p$—that is,
$q = c\,p$ with $c = 1$. $\blacksquare$

Applying the same idea to the concave function $\log$ yields the classical
**arithmetic–geometric mean inequality**: for any positive numbers
$x_1, \ldots, x_N$, concavity gives
$\log\bigl(\tfrac1N \sum_i x_i\bigr) \ge \tfrac1N \sum_i \log x_i$, and
exponentiating both sides produces

$$
\frac{1}{N} \sum_{i=1}^N x_i \;\ge\; \left(\prod_{i=1}^N x_i\right)^{1/N},
$$

with equality if and only if all $x_i$ are equal, since $\log$ is strictly
concave. Likewise, the evidence lower bound (ELBO) of
[Section 36.7](33_chapter_mdl-probability-statistics.md#sec_mdl-latent-em-elbo), which bounds the logarithm of an expectation
from below, is another direct application of Jensen's inequality to $\log$.

Let us test both Jensen's gap and the KL equality case numerically. First, for
$Z \sim \mathcal{N}(0, 1)$ and $f(x) = e^x$, we can compute both sides in
closed form—$\mathbb{E}[e^Z] = \sqrt{e} \approx 1.649$ versus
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
$D_{\textrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \tfrac{\varepsilon^2}{2}\sum_x (q(x) - p(x))^2/p(x)$
once $\varepsilon\,q(x)/p(x)$ is small for every $x$. (Pairs where $p$ assigns
tiny probability to some symbol enter this quadratic regime last, which is why
we report the median rather than the maximum.) Equality is approached
quadratically, and attained only in the limit $q \to p$.

#### Local and Global Minima <a id="local-and-global-minima" name="local-and-global-minima"></a>

We already proved that every local minimum of a convex function is global
([Local Minima Are Global](#subsec_mdl-local-global)). Three companion facts follow just as
effortlessly, each in a single line. First, the set of all global minimizers is
convex: if both $\mathbf{x}$ and $\mathbf{y}$ attain the minimum value
$f^\star$, the chord inequality forces every point between them to lie at or
below $f^\star$. Second, for a differentiable convex $f$ on an open set,
$\nabla f(\mathbf{x}) = \mathbf{0}$ immediately implies
$f(\mathbf{x}) = f^\star$, because the first-order condition with a zero
gradient reads $f(\mathbf{y}) \ge f(\mathbf{x})$ for all $\mathbf{y}$. Third,
a small gradient guarantees a small suboptimality gap: pointing the first-order
condition at a minimizer $\mathbf{x}^\star$ gives
$f(\mathbf{x}) - f^\star \le \nabla f(\mathbf{x})^\top(\mathbf{x} - \mathbf{x}^\star) \le \|\nabla f(\mathbf{x})\|\,\|\mathbf{x} - \mathbf{x}^\star\|$.
Thus the stationarity result of [Descent Directions and Smoothness](#subsec_mdl-gd-smoothness)—that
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

**Proposition (uniqueness).** *A strictly convex $f$ has at most one
minimizer. A continuous $\mu$-strongly convex $f$ on a nonempty closed convex
set $C$ with nonempty interior has exactly one.*

**Proof.** Suppose $\mathbf{x} \neq \mathbf{y}$ were both global minimizers
with value $f^\star$. By the strict chord inequality at $\theta = \tfrac12$,
their midpoint would satisfy
$f\bigl(\tfrac{\mathbf{x} + \mathbf{y}}{2}\bigr) < f^\star$, a contradiction.
Because strong convexity implies strict convexity, it remains only to prove
existence. We prove it for a differentiable $f$ on $C = \mathbb{R}^d$, which
covers the unconstrained losses in this book; the general case follows the same
steps using a subgradient of $f - \tfrac{\mu}{2}\|\cdot\|^2$ at an interior
point of $C$. Fix any starting point $\mathbf{x}_0$. In
[Eq. 35.3.4](#eq_mdl-opt-strong-convexity), the linear term is at least
$-\|\nabla f(\mathbf{x}_0)\|\,\|\mathbf{y} - \mathbf{x}_0\|$, so
$f(\mathbf{y}) > f(\mathbf{x}_0)$ whenever
$\|\mathbf{y} - \mathbf{x}_0\| > 2\|\nabla f(\mathbf{x}_0)\|/\mu$. Hence the
sublevel set $\{\mathbf{y} : f(\mathbf{y}) \le f(\mathbf{x}_0)\}$ is bounded,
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
gradient-descent loop ($\eta = \tfrac18$, starting from $x_0 = 1$) on both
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
by contrast, each step multiplies $x_k$ by $1 - 4\eta x_k^2$, a contraction
factor that creeps closer and closer to $1$ as the iterate approaches the flat
valley at $0$. The printed products $x_k\sqrt{k}$ settle near $1$, showing that
$x_k$ decays only like $1/\sqrt{k}$ and still sits at $0.01$ after $10{,}000$
steps. On a log–log plot, the loss gap $x_k^4$ therefore traces a straight line
of slope $-2$. Strict convexity rules out multiple minimizers, but it cannot
guarantee fast convergence; a geometric rate requires $\mu > 0$.

The next two propositions make this contrast completely general: every smooth
strongly convex function converges geometrically like $x^2$, whereas without
$\mu > 0$ we can guarantee only an $O(1/k)$ decay. Both proofs begin with the
**descent lemma** from [Descent Directions and Smoothness](#subsec_mdl-gd-smoothness): for an $L$-smooth
function $f$ and the gradient step
$\mathbf{x}_{k+1} = \mathbf{x}_k - \tfrac1L\nabla f(\mathbf{x}_k)$,

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \frac{1}{2L}\, \|\nabla f(\mathbf{x}_k)\|^2.
$$

Each step reduces the objective by at least $\|\nabla f(\mathbf{x}_k)\|^2/(2L)$.
On a general nonconvex function, that only proves the gradient shrinks to zero.
Convexity supplies the missing link between the gradient and the suboptimality
gap: whenever $f(\mathbf{x}_k) - f^\star$ is still large, the gradient must be
large enough to keep making progress, so the iterates cannot stall far from the
optimum.

**Proposition (gradient descent on smooth convex functions).** *Let $f$ be
convex and $L$-smooth with a minimizer $\mathbf{x}^\star$. Gradient descent
with $\eta = 1/L$ satisfies, for every $k \ge 1$,*

$$
f(\mathbf{x}_k) - f(\mathbf{x}^\star) \;\le\; \frac{L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}.
$$

<p align="right">(35.3.8)</p>

<a id="eq_mdl-opt-rate-convex" name="eq_mdl-opt-rate-convex"></a>

Thus the loss gap decays at least as fast as $1/k$, scaled by the smoothness
constant and the squared initial distance to the minimizer. To put numbers on
it, if $L = 1$ and $\|\mathbf{x}_0 - \mathbf{x}^\star\| = 10$, the bound is
$50/k$, guaranteeing a gap below $10^{-2}$ within $5{,}000$ steps.

**Proof.** Combine the descent lemma with the first-order condition
[Eq. 35.3.3](#eq_mdl-opt-first-order) evaluated at $\mathbf{x}_k$ toward the optimum,
$f(\mathbf{x}_k) - f(\mathbf{x}^\star) \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$:

$$
f(\mathbf{x}_{k+1}) - f(\mathbf{x}^\star)
\;\le\; \nabla f(\mathbf{x}_k)^\top (\mathbf{x}_k - \mathbf{x}^\star) - \frac{1}{2L} \|\nabla f(\mathbf{x}_k)\|^2.
$$

Now comes the clever step: complete the square so that the right side turns
into a difference of two squared distances to $\mathbf{x}^\star$,

$$
\begin{aligned}
\nabla f(\mathbf{x}_k)^\top (\mathbf{x}_k - \mathbf{x}^\star) &- \frac{1}{2L} \|\nabla f(\mathbf{x}_k)\|^2 \\
&= \frac{L}{2} \left( \|\mathbf{x}_k - \mathbf{x}^\star\|^2
- \left\|\mathbf{x}_k - \mathbf{x}^\star - \tfrac{1}{L}\nabla f(\mathbf{x}_k)\right\|^2 \right).
\end{aligned}
$$

Notice that the second norm is simply $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2$.
Summing over $j = 0, \ldots, k - 1$, the right side telescopes cleanly:

$$
\begin{aligned}
\sum_{j=0}^{k-1} \left( f(\mathbf{x}_{j+1}) - f(\mathbf{x}^\star) \right)
&\le \frac{L}{2} \left( \|\mathbf{x}_0 - \mathbf{x}^\star\|^2 - \|\mathbf{x}_k - \mathbf{x}^\star\|^2 \right) \\
&\le \frac{L}{2}\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2.
\end{aligned}
$$

Because the descent lemma ensures that $f(\mathbf{x}_j)$ never increases, the
final term $f(\mathbf{x}_k) - f(\mathbf{x}^\star)$ is the smallest term in the
sum, so $k\left(f(\mathbf{x}_k) - f(\mathbf{x}^\star)\right)$ is bounded by the
total sum. Dividing by $k$ gives [Eq. 35.3.8](#eq_mdl-opt-rate-convex). $\blacksquare$

Two features of this proof are worth noting. First, the dimension $d$ never
appears: a model with a billion weights and the same $L$ and initial distance
enjoys the exact same worst-case guarantee. Second, before summing, the
per-step inequality has a nonnegative left side
$f(\mathbf{x}_{k+1}) - f^\star \ge 0$, which forces
$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \|\mathbf{x}_k - \mathbf{x}^\star\|$:
every single step moves monotonically closer to every minimizer.

Adding strong convexity transforms this $1/k$ decay into a geometric rate.

**Proposition (linear rate under strong convexity).** *Let $f$ be
$\mu$-strongly convex and $L$-smooth, with minimizer $\mathbf{x}^\star$.
Gradient descent with $\eta = 1/L$ satisfies*

$$
f(\mathbf{x}_k) - f(\mathbf{x}^\star)
\;\le\; \left(1 - \frac{\mu}{L}\right)^{k} \left( f(\mathbf{x}_0) - f(\mathbf{x}^\star) \right).
$$

<p align="right">(35.3.9)</p>

<a id="eq_mdl-opt-rate-strong" name="eq_mdl-opt-rate-strong"></a>

In words, every iteration shaves off at least a fraction $\mu/L = 1/\kappa$ of
the remaining loss gap.

**Proof.** The proof splits into two short steps. First, strong convexity
bounds the squared gradient norm from below in terms of the suboptimality gap.
Minimize both sides of [Eq. 35.3.4](#eq_mdl-opt-strong-convexity) over $\mathbf{y}$:
the left side attains its minimum $f(\mathbf{x}^\star)$, while the right side
is a simple quadratic in $\mathbf{y}$ minimized at
$\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$, where its value
is $f(\mathbf{x}) - \tfrac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2$. Rearranging
gives

$$
\frac12\, \|\nabla f(\mathbf{x})\|^2 \;\ge\; \mu \left( f(\mathbf{x}) - f(\mathbf{x}^\star) \right)
\qquad \textrm{for all } \mathbf{x}.
$$

<p align="right">(35.3.10)</p>

<a id="eq_mdl-opt-pl" name="eq_mdl-opt-pl"></a>

Second, substitute [Eq. 35.3.10](#eq_mdl-opt-pl) directly into the descent lemma:

$$
\begin{aligned}
f(\mathbf{x}_{k+1}) - f(\mathbf{x}^\star)
&\le f(\mathbf{x}_k) - f(\mathbf{x}^\star) - \frac{1}{2L} \|\nabla f(\mathbf{x}_k)\|^2 \\
&\le \left(1 - \frac{\mu}{L}\right) \left( f(\mathbf{x}_k) - f(\mathbf{x}^\star) \right).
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
of successive loss gaps, $(f(\mathbf{w}_{k+1}) - f^\star)/(f(\mathbf{w}_k) - f^\star)$.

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
[Section 35.1](#sec_mdl-gradient-based-optimization) counted at the same step for six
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

1. **Nonnegative weighted sums.** If $f_1, \ldots, f_m$ are convex and
   $w_i \ge 0$, then $\sum_i w_i f_i$ is convex: simply multiply the chord
   inequality for each $f_i$ by $w_i$ and add. In particular, averaging a
   convex per-example loss over a training set always yields a convex
   objective.
2. **Affine pre-composition.** If $f$ is convex, then so is
   $\mathbf{x} \mapsto f(\mathbf{A}\mathbf{x} + \mathbf{b})$: an affine map
   carries the line segment between $\mathbf{x}$ and $\mathbf{y}$ onto the
   segment between their images with the exact same weight $\theta$, so the
   chord inequality transfers directly. As a result, any loss that is convex
   in a model's *predictions* is automatically convex in the *weights of a
   linear model* producing those predictions.
3. **Pointwise maximum and supremum.** If every $f_i$ is convex, then so is
   $\max_i f_i$. The quickest proof uses epigraphs: the epigraph of a pointwise
   maximum is the intersection of the individual epigraphs, and intersections of
   convex sets are convex. Consequently, the upper envelope of any collection
   of affine functions is convex, no matter how large the collection.
4. **Monotone composition.** If $g$ is convex and $h$ is both convex *and
   nondecreasing*, then the composition $h \circ g$ is convex. Two lines
   prove it:

   $$
   h\bigl(g(\theta\mathbf{x} + (1-\theta)\mathbf{y})\bigr)
   \;\le\; h\bigl(\theta g(\mathbf{x}) + (1-\theta) g(\mathbf{y})\bigr)
   \;\le\; \theta\, h(g(\mathbf{x})) + (1-\theta)\, h(g(\mathbf{y})),
   $$

   where the first inequality uses convexity of $g$ together with monotonicity
   of $h$, and the second uses convexity of $h$. Do not forget the monotonicity
   requirement on $h$: $h(t) = t^2$ is convex but not nondecreasing, and
   composing it with the convex function $g(x) = x^2 - 1$ produces the
   nonconvex double well $(x^2 - 1)^2$ (which becomes $\phi$ after adding
   $x/2$).

These four rules certify nearly all the standard convex losses in one sweep.
The hinge loss $\max(0, 1 - y\,\mathbf{w}^\top\mathbf{x})$ is the maximum of
two affine functions of $\mathbf{w}$ (rules 3 and 2). The $\ell_1$ norm
$\|\mathbf{w}\|_1 = \sum_i \max(w_i, -w_i)$ is a sum of maxima of affine
functions (rules 1, 3, and 2). The logistic loss
$\log(1 + e^{-y\,\mathbf{w}^\top\mathbf{x}})$ starts from the scalar function
$t \mapsto \log(1 + e^t)$—convex because its second derivative
$e^t/(1 + e^t)^2$ is strictly positive—pre-composed with an affine map (rule 2)
and summed over training examples (rule 1). Adding the ridge penalty
$\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ to any of these produces a strongly convex
objective. Notice, however, that convexity does not automatically upgrade to
strong convexity under rule 3: $\max(x^2, 1 - x)$ is convex, yet it equals the
flat affine line $1 - x$ across the entire interval $(-1.618, 0.618)$ between
the two roots of $x^2 = 1 - x$, so it is not strongly convex.

Notice what is conspicuously absent from our list: composition with an inner
map that is neither affine nor convex. A two-layer neural network
$\mathbf{W}_2\,\mathrm{relu}(\mathbf{W}_1\mathbf{x})$ is precisely such a
composition in its weights, which is the exact point where convexity breaks
down ([Beyond Convexity](#subsec_mdl-beyond-convexity)).

#### Log-Sum-Exp and the Softmax Covariance <a id="log-sum-exp-and-the-softmax-covariance" name="log-sum-exp-and-the-softmax-covariance"></a>

One fundamental loss sits just outside the four rules above: the log-sum-exp
function $\mathrm{lse}(\mathbf{x}) = \log \sum_{i=1}^d e^{x_i}$ at the heart of
every softmax cross-entropy loss. Geometrically, $\mathrm{lse}(\mathbf{x})$ is
a smooth upper approximation to $\max_i x_i$ that never overshoots it by more
than $\log d$. Rather than force it into the composition rules, we can certify
its convexity directly through its Hessian—which turns out to have a
remarkably clean probabilistic interpretation.

**Proposition (log-sum-exp is convex).** *The Hessian of $\mathrm{lse}$ at
$\mathbf{x}$ is*

$$
\nabla^2 \mathrm{lse}(\mathbf{x}) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top,
\qquad \mathbf{s} = \mathrm{softmax}(\mathbf{x}),
$$

<p align="right">(35.3.11)</p>

<a id="eq_mdl-opt-lse-hessian" name="eq_mdl-opt-lse-hessian"></a>

*which is the covariance matrix of the one-hot encoding of a class drawn from
$\mathbf{s}$. Since every covariance matrix is PSD, $\mathrm{lse}$ is convex.*

**Proof.** Differentiating once gives
$\partial\, \mathrm{lse} / \partial x_i = e^{x_i} / \sum_k e^{x_k} = s_i$, so
the gradient of $\mathrm{lse}$ is simply the softmax vector $\mathbf{s}$.
Differentiating $s_i = e^{x_i}/\sum_k e^{x_k}$ a second time by the quotient
rule yields

$$
\frac{\partial s_i}{\partial x_j}
= \frac{\delta_{ij}\, e^{x_i}}{\sum_k e^{x_k}} - \frac{e^{x_i}\, e^{x_j}}{\left(\sum_k e^{x_k}\right)^2}
= s_i\,(\delta_{ij} - s_j),
$$

which is the $(i, j)$ entry of $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$
(the same softmax Jacobian derived in [Section 34.4](31_chapter_mdl-calculus.md#sec_mdl-matrix-calculus)). Now
let $Y$ be a random class index drawn with probabilities $P(Y = i) = s_i$, and
let $\mathbf{e}_Y$ be its one-hot vector. Then $\mathbb{E}[\mathbf{e}_Y] = \mathbf{s}$
and $\mathbb{E}[\mathbf{e}_Y \mathbf{e}_Y^\top] = \mathrm{diag}(\mathbf{s})$,
so the Hessian is literally
$\textrm{Cov}(\mathbf{e}_Y) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$.
Every covariance matrix is PSD; explicitly, for any direction $\mathbf{v}$,

$$
\mathbf{v}^\top \nabla^2 \mathrm{lse}(\mathbf{x})\, \mathbf{v}
= \sum_i s_i v_i^2 - \left(\sum_i s_i v_i\right)^2
= \mathbb{E}\left[v_Y^2\right] - \left(\mathbb{E}[v_Y]\right)^2
= \textrm{Var}(v_Y) \;\ge\; 0. \;\blacksquare
$$

In other words, the curvature of log-sum-exp along a direction $\mathbf{v}$ is
nothing more than the variance of the coordinate $v_Y$ under the softmax
distribution.

Three practical consequences follow immediately from this formula. First, the
cross-entropy loss as a function of the logits,
$\ell(\mathbf{z}) = \mathrm{lse}(\mathbf{z}) - z_y$ for true class $y$, is
log-sum-exp minus a linear term, hence convex. Second, softmax regression
([Section 3.1](08_chapter_linear-classification.md#sec_softmax)) feeds affine logits $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$
into $\ell(\mathbf{z})$, so by rule 2 the loss is convex in the weights:
training a linear classifier on fixed features is always a convex problem.
Third, the variance formula immediately predicts a *zero* eigenvalue along the
all-ones vector $\mathbf{1}$, because $\textrm{Var}(v_Y) = 0$ whenever all
entries $v_i$ are equal. That flat direction reflects the shift invariance
$\mathrm{lse}(\mathbf{x} + c\mathbf{1}) = \mathrm{lse}(\mathbf{x}) + c$ that
makes the numerically stable softmax possible. The very same Jacobian
$\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ also governs the
backward pass of every attention head, whose attention weights are a softmax of
query–key scores ([Section 10.2](16_chapter_attention.md#sec_attention-scoring-functions)).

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
[Figure: The two-weight model $(ab-1)^2$](#fig_mdl-opt-factored-model) shows, its global minimizers form the
hyperbola $\{ab = 1\}$. We proved in [Consequences of Convexity](#subsec_mdl-why-convexity-matters)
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
parameter vector $(w_1, v_1, w_2, v_2) = (1, 1, -1, 1)$ in
$v_1\,\mathrm{relu}(w_1 x) + v_2\,\mathrm{relu}(w_2 x)$ computes $|x|$, and
swapping the two units computes $|x|$ identically. Yet averaging the two
parameter vectors cancels the input weights to zero and collapses the network
to the zero function.

#### The Polyak–Łojasiewicz Condition <a id="subsec_mdl-pl-condition" name="subsec_mdl-pl-condition"></a>

Remember how our proof of the linear convergence rate under strong convexity
worked? It used convexity *only* in the first step, to derive
[Eq. 35.3.10](#eq_mdl-opt-pl); the second step never touched convexity at all. That
intermediate inequality has a name of its own. A function $f$ with infimum
$f^\star$ satisfies the **Polyak–Łojasiewicz (PL) inequality** with constant
$\mu > 0$ if
$\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\,(f(\mathbf{x}) - f^\star)$ for
all $\mathbf{x}$, a condition introduced independently by Polyak and
Łojasiewicz in 1963 (Polyak, 1963; Lojasiewicz, 1963). Intuitively, it says
that the gradient is allowed to be small only where the loss is already close
to optimal.

**Proposition (linear rate under PL).** *Let $f$ be $L$-smooth, bounded
below with $f^\star = \inf f$, and satisfy the PL inequality with constant
$\mu$. Then gradient descent with $\eta = 1/L$ satisfies
$f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k\,(f(\mathbf{x}_0) - f^\star)$.*

**Proof.** Repeat the second half of the strong-convexity proof verbatim:
combining the descent lemma with the PL inequality yields
$f(\mathbf{x}_{k+1}) - f^\star \le (1 - \mu/L)(f(\mathbf{x}_k) - f^\star)$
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
$\mu > 0$. That failure is precisely why gradient descent crawled on $x^4$ in
[Convergence Rates](#subsec_mdl-convergence-rates). In short, strong convexity implies PL
(as we proved earlier), but the converse is false.

The classic example of a nonconvex PL function is
$f(x) = x^2 + 3\sin^2 x$, whose second derivative $2 + 6\cos 2x$ dips all the
way to $-4$ and peaks at $L = 8$. Let us estimate its PL constant numerically
on $[-5, 5]$ and run gradient descent from $x_0 = 4.5$ using step size
$\eta = \tfrac1{16} = 1/(2L)$. (We choose $1/(2L)$ rather than $1/L$ because at
$\eta = 1/L$ the local contraction factor $1 - f''(0)\,\eta$ vanishes at the
origin, hiding the asymptotic rate.) At $\eta = 1/(2L)$, the quadratic ceiling
guarantees a per-step decrease of $\tfrac{3}{8L} f'(x_k)^2$, which the PL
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
comes from the local quadratic: near $0$, $f \approx \tfrac12 f''(0)\,x^2$
with $f''(0) = 8$, each step multiplies $x$ by $1 - 8/16 = \tfrac12$, and
the gap, quadratic in $x$, by $\tfrac14$.

PL can also hold on part of the space. For $(ab - 1)^2$ the gradient
satisfies $\tfrac12\|\nabla f\|^2 = 2(a^2 + b^2) f$, so PL holds with
constant $2r^2$ on the region $\{a^2 + b^2 \ge r^2\}$ and with no constant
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
of $\mathbf{X}$, so iterates started from $\mathbf{w}_0 = \mathbf{0}$ never
leave it. The limit is therefore the one interpolant in the row space, the
*minimum-norm* interpolant that the pseudoinverse computes (Exercise
[Ridgeless limit and gradient descent](30_chapter_mdl-linear-algebra.md#ex_mdl-svd-low-rank-ridgeless-gradient-descent) of
[Section 33.5](30_chapter_mdl-linear-algebra.md#sec_mdl-svd-low-rank)). For logistic regression on separable data
the loss has no minimizer at all, yet the direction of the iterates
converges to the maximum-margin separator, the solution of the hard-margin
support vector machine (Soudry et al., 2018) (Exercise
[Max-margin bias of gradient descent](#ex_mdl-convexity-max-margin-bias)). Which minimizer is selected
depends on the model, the loss, the start, and the update rule. A fixed
diagonal preconditioner $\mathbf{D}$, for instance, leads to the interpolant
that minimizes $\mathbf{w}^\top\mathbf{D}^{-1}\mathbf{w}$ instead of
$\|\mathbf{w}\|^2$ (Exercise
[Implicit bias and the optimizer](#ex_mdl-convexity-implicit-bias-verified)), so the per-coordinate
steps of Adam ([Section 9.5](15_chapter_optimization.md#sec_adam)) need not select the solution that
gradient descent selects.

Every result of this section assumes the exact gradient and weights free to
range over all of $\mathbb{R}^d$. Training uses minibatch gradients that are
right only on average ([Section 35.4](#sec_mdl-stochastic-gradient-methods)), and a
weight vector confined to a ball, a simplex, or a half-space needs the
projections and multipliers of
[Section 35.6](#sec_mdl-constrained-optimization-duality).

### Summary <a id="summary-3" name="summary-3"></a>

A convex function lies below its chords. For differentiable functions this
is equivalent to lying above every tangent, and for twice-differentiable
functions to a PSD Hessian; at a corner a subgradient takes the place of the
gradient. Because one gradient bounds the function everywhere, a stationary
point is a global minimizer, and the descent lemma turns into global rates
for gradient descent: $L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$ for
smooth convex $f$, and a factor $1 - \mu/L$ per step with strong convexity,
hence about $\kappa\log(1/\epsilon)$ steps. Jensen's inequality is the chord
inequality for expectations and gives $D_{\textrm{KL}} \ge 0$. Four closure
rules certify the hinge, $\ell_1$, and logistic losses; log-sum-exp, and
with it the softmax cross-entropy, is convex because its Hessian is a
covariance. Network losses are generically nonconvex. Where a PL inequality
holds, the linear rate survives without convexity, and among many minimizers
the optimizer's dynamics pick one.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_mdl-convexity-compute-full-subdifferential-f" name="ex_mdl-convexity-compute-full-subdifferential-f"></a>**Subdifferentials of norms and maxima.** Compute each subdifferential
   from the definition [Eq. 35.3.5](#eq_mdl-opt-subgradient).
    1. Compute $\partial \|\mathbf{x}\|_2$ at every
       $\mathbf{x} \in \mathbb{R}^d$, including $\mathbf{x} = \mathbf{0}$.
    1. Let $f(\mathbf{x}) = \max_i x_i$, and let
       $\mathcal{A}(\mathbf{x}) = \{i : x_i = f(\mathbf{x})\}$ be its set of
       active coordinates. Show that $\partial f(\mathbf{x})$ is the convex
       hull of $\{\mathbf{e}_i : i \in \mathcal{A}(\mathbf{x})\}$.
       Backpropagation through max pooling passes the incoming gradient to a
       single maximal input, so it uses one vertex $\mathbf{e}_i$ of this
       hull. Suppose that two or more inputs tie. Show that a small step
       along $-\mathbf{e}_i$ does not decrease $f$. For which
       $\mathbf{g} \in \partial f(\mathbf{x})$ is $-\mathbf{g}$ a descent
       direction, and which of them makes the directional derivative of $f$
       along $-\mathbf{g}/\|\mathbf{g}\|$ most negative?
    1. Use (a) and the optimality criterion $\mathbf{0} \in \partial(\cdot)$
       to minimize
       $\lambda\|\mathbf{w}\|_2 + \tfrac12\|\mathbf{w} - \mathbf{z}\|^2$ over
       $\mathbf{w} \in \mathbb{R}^d$, which gives the proximal operator of
       $\lambda\|\cdot\|_2$. Compare the zero pattern of the solution with
       that of coordinatewise soft-thresholding,
       $w_i = \mathrm{sign}(z_i)\max(|z_i| - \lambda, 0)$. What does this
       penalty do when $\mathbf{w}$ collects the outgoing weights of one
       hidden unit?

1. <a id="ex_mdl-convexity-prove-jensen-s-finite" name="ex_mdl-convexity-prove-jensen-s-finite"></a>**Convex combinations and Jensen's inequality.** Write
   $\sum_{i=1}^N \theta_i \mathbf{x}_i$ with $\theta_i \ge 0$ and
   $\sum_i \theta_i = 1$ for a convex combination of $N$ points.
    1. Show by induction on $N$ that a convex set $C$ contains every convex
       combination of points of $C$. This is the inclusion that completes
       the description of the convex hull in [Convex Sets](#subsec_mdl-convex-sets).
    1. Apply (a) to the epigraph of a convex function $f$ to derive the
       finite form [Eq. 35.3.6](#eq_mdl-opt-jensen-finite) of Jensen's
       inequality.
    1. Let $f$ be twice differentiable with $\alpha \le f'' \le \beta$ on an
       interval that contains the values of a random variable $Z$ with mean
       $m$ and variance $s^2$. Show that the Jensen gap
       $\mathbb{E}[f(Z)] - f(m)$ lies between $\alpha s^2/2$ and
       $\beta s^2/2$. Check the bounds on the two-point example of the text,
       $Z \in \{0, 2\}$ with $f(x) = x^2$, where $\alpha = \beta = 2$. Then
       apply the result to $f = -\log$ to bound
       $\log \mathbb{E}[Z] - \mathbb{E}[\log Z]$ for $Z$ with values in
       $[a, b] \subset (0, \infty)$.

1. <a id="ex_mdl-convexity-minimizer-existence" name="ex_mdl-convexity-minimizer-existence"></a>**Existence of minimizers.** Let
   $\ell(\mathbf{w}) = \sum_i \log\bigl(1 + e^{-y_i \mathbf{w}^\top \mathbf{x}_i}\bigr)$
   be the logistic loss of labels $y_i \in \{\pm 1\}$, and let $\mathbf{X}$
   be the matrix with rows $\mathbf{x}_i^\top$. The uniqueness proposition of
   [Consequences of Convexity](#subsec_mdl-why-convexity-matters) states that a strictly convex
   function has at most one minimizer, and that a continuous, strongly
   convex function on a nonempty closed convex set with nonempty interior
   has exactly one.
    1. Suppose that some $\mathbf{w}$ satisfies
       $y_i \mathbf{w}^\top \mathbf{x}_i > 0$ for every $i$, that is, the
       data are linearly separable by a hyperplane through the origin. Show
       that $\inf_{\mathbf{w}} \ell(\mathbf{w}) = 0$ and that $\ell$ has no
       minimizer.
    1. Show that $\ell$ is strictly convex whenever $\mathbf{X}$ has full
       column rank. Why does this not contradict (a)?
    1. Show that $\ell(\mathbf{w}) + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ has
       exactly one minimizer for every $\lambda > 0$ and every dataset.
       Which hypothesis of the uniqueness proposition does the penalty
       supply?

1. <a id="ex_mdl-convexity-show-that-polyak-ojasiewicz" name="ex_mdl-convexity-show-that-polyak-ojasiewicz"></a>**The PL condition beyond convexity.** The cell that studies
   $f(x) = x^2 + 3\sin^2 x$ measures its PL constant $\mu \approx 0.1755$ on
   the window $[-5, 5]$.
    1. Bound $|f'(x)|$ from below and $f(x)$ from above for $|x| \ge 5$.
       Conclude that the PL inequality [Eq. 35.3.10](#eq_mdl-opt-pl) holds on all
       of $\mathbb{R}$ with the constant measured on the window.
    1. Let $\mathbf{X} \in \mathbb{R}^{n \times d}$ with $n < d$ have full
       row rank, and let
       $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$.
       Show that $f$ is not strongly convex and has infinitely many
       minimizers, but satisfies the PL inequality with
       $\mu = \lambda_{\min}(\mathbf{X}\mathbf{X}^\top)$, the smallest
       eigenvalue of $\mathbf{X}\mathbf{X}^\top$. Which linear rate does
       gradient descent with $\eta = 1/L$ then achieve, and how is $L$
       related to $\mathbf{X}\mathbf{X}^\top$?

1. <a id="ex_mdl-convexity-distance-contraction" name="ex_mdl-convexity-distance-contraction"></a>[code] **Contraction of the distance.** ● The rate
   [Eq. 35.3.9](#eq_mdl-opt-rate-strong) guarantees the per-step factor
   $1 - \mu/L$ for $f - f^\star$, but the rate-check cell measures
   $(1 - \mu/L)^2$. Let $f$ be twice continuously differentiable with
   $\mu \mathbf{I} \preceq \nabla^2 f \preceq L \mathbf{I}$, and let
   $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$. Two facts
   from [Section 35.1](#sec_mdl-gradient-based-optimization) are used: the
   quadratic ceiling
   $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$
   and the step
   $\eta^\star = 2/(\mu + L)$, the best
   fixed step on a quadratic.
    1. Write
       $\nabla f(\mathbf{x}_k) = \bar{\mathbf{H}}_k (\mathbf{x}_k - \mathbf{x}^\star)$
       with
       $\bar{\mathbf{H}}_k = \int_0^1 \nabla^2 f\bigl(\mathbf{x}^\star + s(\mathbf{x}_k - \mathbf{x}^\star)\bigr)\,ds$.
       Show that

       $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \max\bigl(|1 - \eta\mu|,\, |1 - \eta L|\bigr)\, \|\mathbf{x}_k - \mathbf{x}^\star\|.$$

    1. Set $\eta = 1/L$ and $\kappa = L/\mu$. Combine (a) with the lower
       bound [Eq. 35.3.4](#eq_mdl-opt-strong-convexity) and the quadratic
       ceiling, both taken at $\mathbf{x}^\star$, to show that
       $f(\mathbf{x}_k) - f^\star \le \kappa\,(1 - \mu/L)^{2k}\,(f(\mathbf{x}_0) - f^\star)$.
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
   pieces tie. For a temperature $\tau > 0$, let
   $\mathrm{lse}_\tau(\mathbf{z}) = \tau\, \mathrm{lse}(\mathbf{z}/\tau)$ for
   $\mathbf{z} \in \mathbb{R}^m$. This smoothing technique is due to
   Nesterov (2005).
    1. Show that
       $\max_j z_j \le \mathrm{lse}(\mathbf{z}) \le \max_j z_j + \log m$,
       and conclude that
       $\max_j z_j \le \mathrm{lse}_\tau(\mathbf{z}) \le \max_j z_j + \tau\log m$.
    1. Use [Eq. 35.3.11](#eq_mdl-opt-lse-hessian) to show that the largest
       eigenvalue of $\nabla^2 \mathrm{lse}_\tau(\mathbf{z})$ is at most
       $1/(2\tau)$, by bounding $\textrm{Var}(v_Y)$ by
       $\mathbb{E}[(v_Y - c)^2]$ for a well-chosen constant $c$. Is the
       bound attained?
    1. Let $F(\mathbf{w}) = \max_j (\mathbf{A}\mathbf{w} + \mathbf{r})_j$ and
       $F_\tau(\mathbf{w}) = \mathrm{lse}_\tau(\mathbf{A}\mathbf{w} + \mathbf{r})$,
       and assume that $F_\tau$ has a minimizer within distance $R$ of
       $\mathbf{w}_0$. Show with (b) that $F_\tau$ is $L$-smooth for
       $L = \|\mathbf{A}\|_2^2/(2\tau)$, and that $k$ steps of gradient
       descent on $F_\tau$ with $\eta = 1/L$ give

       $$F(\mathbf{w}_k) - \min F \le \tau \log m + \frac{\|\mathbf{A}\|_2^2 R^2}{4\tau k}.$$

       Choose $\tau$ to minimize this bound, and give the number of steps
       that guarantees accuracy $\epsilon$. How does the count change when
       an accelerated method with error $O(LR^2/k^2)$ replaces gradient
       descent?

1. <a id="ex_mdl-convexity-implicit-bias-verified" name="ex_mdl-convexity-implicit-bias-verified"></a>[code] **Implicit bias and the optimizer.** ● Exercise
   [Ridgeless limit and gradient descent](30_chapter_mdl-linear-algebra.md#ex_mdl-svd-low-rank-ridgeless-gradient-descent) of
   [Section 33.5](30_chapter_mdl-linear-algebra.md#sec_mdl-svd-low-rank) shows on paper that gradient descent on
   $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$, for
   $\mathbf{X} \in \mathbb{R}^{n \times d}$ with $n < d$ and full row rank,
   started at $\mathbf{w}_0 = \mathbf{0}$, stays in the row space of
   $\mathbf{X}$ and converges to the minimum-norm interpolant
   $\mathbf{X}^+\mathbf{y}$. Here the start stays at
   $\mathbf{w}_0 = \mathbf{0}$ and the algorithm changes. Take a random
   $4 \times 10$ system, and compare the limit of each method and its norm
   with `np.linalg.pinv(X) @ y`.
    1. Run gradient descent with
       $\eta = 1/\lambda_{\max}(\mathbf{X}^\top \mathbf{X})$, and track the
       norm of the component of $\mathbf{w}_k$ orthogonal to the row space,
       computed with the projector $\mathbf{I} - \mathbf{X}^+\mathbf{X}$.
    1. Heavy-ball momentum updates
       $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla f(\mathbf{w}_k) + \beta(\mathbf{w}_k - \mathbf{w}_{k-1})$.
       Show that its iterates stay in the row space, and predict their
       limit. Verify the prediction with the step of (a) and $\beta = 0.9$.
    1. Replace the update by the diagonally preconditioned step
       $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\, \mathbf{D} \mathbf{X}^\top (\mathbf{X}\mathbf{w}_k - \mathbf{y})$,
       where $\mathbf{D}$ is a fixed diagonal matrix with entries drawn
       uniformly from $[0.1, 10]$ and
       $\eta = 1/\lambda_{\max}(\mathbf{D}^{1/2} \mathbf{X}^\top \mathbf{X} \mathbf{D}^{1/2})$.
       Use the substitution $\mathbf{u} = \mathbf{D}^{-1/2}\mathbf{w}$ to
       find the limit in closed form, and verify it numerically. Is the
       limit still the minimum-norm interpolant? What does this suggest
       about the implicit bias of adaptive methods such as Adam
       ([Section 9.5](15_chapter_optimization.md#sec_adam)), whose per-coordinate
       step sizes act like $\mathbf{D}$?
    1. Run exact cyclic coordinate descent for 1000 sweeps, with
       $\mathbf{A} = \mathbf{X}^\top \mathbf{X}$,
       $\mathbf{b} = \mathbf{X}^\top \mathbf{y}$, and the update
       $w_j \leftarrow (b_j - \sum_{i \ne j} A_{ji} w_i)/A_{jj}$ for
       $j = 1, \ldots, d$ in turn. Check that the limit interpolates the
       data. Is it the minimum-norm interpolant, and which step of the
       row-space argument fails? Repeat the run three times with coordinates
       drawn uniformly at random. Does the limit depend on the draw?

1. <a id="ex_mdl-convexity-max-margin-bias" name="ex_mdl-convexity-max-margin-bias"></a>[extended] **Max-margin bias of gradient descent.** ●● On data that a hyperplane
   through the origin separates, the logistic loss has no minimizer
   (part (a) of Exercise [Existence of minimizers](#ex_mdl-convexity-minimizer-existence)).
   Soudry et al. (2018) prove that gradient descent on it
   nevertheless diverges in a definite direction: the iterates satisfy
   $\mathbf{w}_k = \hat{\mathbf{w}} \log k + \boldsymbol{\rho}_k$, with
   $\boldsymbol{\rho}_k$ bounded for almost every dataset, where

   $$\hat{\mathbf{w}} = \mathop{\mathrm{argmin}}_{\mathbf{w}} \|\mathbf{w}\| \quad \textrm{subject to} \quad y_i \mathbf{w}^\top \mathbf{x}_i \ge 1 \textrm{ for all } i$$

   is the hard-margin SVM solution, with margin
   $\gamma = 1/\|\hat{\mathbf{w}}\|$. The vector $\hat{\mathbf{w}}$ is
   characterized by $\hat{\mathbf{w}} = \sum_i \alpha_i y_i \mathbf{x}_i$
   with $\alpha_i \ge 0$, where $\alpha_i = 0$ unless
   $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i = 1$; the points with equality
   are the support vectors.
    1. Derive the direction heuristically. Replace the logistic loss by its
       tail $e^{-q}$ in the margin $q = y_i \mathbf{w}^\top \mathbf{x}_i$,
       and suppose that $\mathbf{w}_k = g(k)\,\mathbf{u} + O(1)$ with
       $\|\mathbf{u}\| = 1$ and $g(k) \to \infty$. Show that the negative
       gradient is asymptotically a nonnegative combination of the points
       $y_i\mathbf{x}_i$ of smallest margin $y_i \mathbf{u}^\top \mathbf{x}_i$.
       Conclude that $\mathbf{u}$ is proportional to $\hat{\mathbf{w}}$.
    1. Derive the growth rate. Keep only the support vectors in the
       gradient flow $\dot{\mathbf{w}} = -\nabla \ell(\mathbf{w})$, show
       that $\dot g \approx c\, e^{-\gamma g}$ for a constant $c > 0$, and
       conclude that $\|\mathbf{w}(t)\| \approx \|\hat{\mathbf{w}}\| \log t$.
    1. Take the support vectors $\mathbf{x}_1 = (0.5, 1.5)$ and
       $\mathbf{x}_2 = (1.5, 0.5)$ with label $+1$, their negatives with
       label $-1$, and 12 random points, 6 per class, with
       $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i > 1$ for
       $\hat{\mathbf{w}} = (\tfrac12, \tfrac12)$. Let $\mathbf{X}$ be the
       $16 \times 2$ matrix with rows $\mathbf{x}_i^\top$. Run gradient
       descent on the summed logistic loss from $\mathbf{w}_0 = \mathbf{0}$
       with $\eta = 1/\|\mathbf{X}\|_2^2$ for $10^6$ steps, which takes
       seconds in vectorized NumPy. Plot, against $k$ on a logarithmic axis,
       the norm $\|\mathbf{w}_k\|$, the training loss, the angle between
       $\mathbf{w}_k$ and $\hat{\mathbf{w}}$, and the margin gap
       $\gamma - \min_i y_i \mathbf{w}_k^\top \mathbf{x}_i / \|\mathbf{w}_k\|$.
       Compare the slope of $\|\mathbf{w}_k\|$ against $\log k$ with (b).
    1. The training error reaches zero within the first few steps. By what
       factor do the margin gap and the training loss change between
       $k = 10^3$ and $k = 10^6$? What does the comparison imply for stopping
       training as soon as the training error reaches zero?

1. <a id="ex_mdl-convexity-log-partition" name="ex_mdl-convexity-log-partition"></a>**Convexity of the log-partition function.** This exercise generalizes the
   log-sum-exp proposition to the log-partition functions that
   [Section 36.4](33_chapter_mdl-probability-statistics.md#sec_mdl-exponential-family) builds on. For a finite set
   $\mathcal{X}$, weights $h(x) > 0$, statistics
   $\mathbf{T}(x) \in \mathbb{R}^p$, and natural parameters
   $\boldsymbol{\eta} \in \mathbb{R}^p$ (not a step size here), let
   $A(\boldsymbol{\eta}) = \log\sum_{x \in \mathcal{X}} h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x))$
   and $p_{\boldsymbol{\eta}}(x) = h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x) - A(\boldsymbol{\eta}))$.
    1. Show that $\nabla A(\boldsymbol{\eta}) = \mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}]$
       and $\nabla^2 A(\boldsymbol{\eta}) = \textrm{Cov}_{\boldsymbol{\eta}}[\mathbf{T}]$,
       with expectation and covariance under $p_{\boldsymbol{\eta}}$.
    1. Conclude that $A$ is convex, and that it is strictly convex if and
       only if no nonzero $\mathbf{v}$ makes $\mathbf{v}^\top\mathbf{T}(x)$
       constant on $\mathcal{X}$.
    1. Recover [Eq. 35.3.11](#eq_mdl-opt-lse-hessian) with
       $\mathcal{X} = \{1, \ldots, d\}$, $\mathbf{T}(x) = \mathbf{e}_x$, and
       $h \equiv 1$, and name the direction in which $A$ is flat.
    1. For observations $x_1, \ldots, x_n$ with average statistic
       $\bar{\mathbf{T}} = \tfrac1n\sum_i \mathbf{T}(x_i)$, show that the
       average negative log-likelihood
       $A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top\bar{\mathbf{T}} - \tfrac1n\sum_i \log h(x_i)$
       is convex in $\boldsymbol{\eta}$, and that a minimizer satisfies
       $\mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}] = \bar{\mathbf{T}}$
       (moment matching). For the softmax case of (c), why does no
       minimizer exist when one class is never observed?

[Discussions](https://d2l.discourse.group/t/36830)

## Stochastic Gradient Methods <a id="sec_mdl-stochastic-gradient-methods" name="sec_mdl-stochastic-gradient-methods"></a>

Training a neural network almost never uses the exact gradient of its loss.
Instead of sweeping through the entire dataset for every update, each step
computes the gradient on a random minibatch of a few hundred examples. Every
section so far assumed exact gradients, where curvature determines the number
of steps and convexity turns any stationary point into a global minimizer. A
minibatch gradient points in the right direction on average, but it is noisy,
and that noise changes the central question of optimization from how many steps
a run needs to how close to the minimizer it can get. This section asks what
gradient noise costs and how we can overcome it.

Even the simplest possible loss reveals the cost. Consider
$f(x) = \tfrac12 x^2$, whose minimizer is $0$, and suppose we add independent
noise of unit variance to every gradient while taking constant steps of size
$\eta = 0.1$. With exact gradients, each step would shrink $x$ by a tenth,
driving the iterate as close to $0$ as we like. With noisy gradients, the
iterate never settles: its mean square converges to $0.1/1.9 \approx 0.053$, so
it wanders roughly $0.23$ away from the minimizer no matter how many steps we
take. Three quantities determine how low the loss can get: the size of the
noise, the step size, and the number of steps we can afford.

We begin by quantifying the noise of a minibatch gradient. On a quadratic
objective, we then compute where a fixed step size stalls and how many steps it
takes to get there. Next, we show how decaying step sizes eliminate that stall
and what constant a $1/k$ schedule requires, before bounding the error that a
constant step tuned to a fixed budget achieves on both convex and nonconvex
losses. Finally, we show how to cancel the noise on a finite training set using
a stored snapshot gradient. Three takeaways are worth keeping in mind
throughout: the noise floor is proportional to the step size, a $1/k$ schedule
needs a large enough constant to achieve its rate, and a fixed budget of $K$
steps calls for a step size proportional to $1/\sqrt{K}$. The final subsection
on variance reduction can be skipped on a first reading.

<a id="mdl-stochastic-gradient-methods-stochastic-gradient-methods" name="mdl-stochastic-gradient-methods-stochastic-gradient-methods"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Minibatch Gradients <a id="subsec_mdl-stochastic-gradients" name="subsec_mdl-stochastic-gradients"></a>

#### The Cost of a Full Gradient <a id="the-cost-of-a-full-gradient" name="the-cost-of-a-full-gradient"></a>

A typical training objective averages the losses of $n$ examples,

$$
f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x}),
$$

where $f_i$ is the loss on example $i$ and $\mathbf{x} \in \mathbb{R}^d$ holds
the model parameters. Because its gradient
$\nabla f = \tfrac1n \sum_i \nabla f_i$ is also an average, evaluating it
touches all $n$ examples. When $n = 10^9$, a single step of gradient descent
requires a full pass over the dataset, and gradient descent typically needs
thousands of steps. Even on this chapter's running example,
$\tfrac12(x_1^2 + 1000\,x_2^2)$, whose curvatures differ by a factor of
$1000$, the optimal fixed step requires about $7{,}000$ iterations to shrink
the error a million-fold ([Section 35.1](#sec_mdl-gradient-based-optimization)).
**Stochastic gradient descent** (SGD) avoids this cost by replacing the full
average with the average over a random **minibatch** $\mathcal{B}$ of $b$
indices,

$$
\hat{\mathbf{g}}_b(\mathbf{x}) = \frac{1}{b} \sum_{i \in \mathcal{B}} \nabla f_i(\mathbf{x}),
\qquad
\mathbf{x}_{k+1} = \mathbf{x}_k - \eta_k\, \hat{\mathbf{g}}_b(\mathbf{x}_k).
$$

<p align="right">(35.4.1)</p>

<a id="eq_mdl-opt-minibatch" name="eq_mdl-opt-minibatch"></a>

Each step now inspects only $b$ examples instead of $n$: a minibatch of
$b = 256$ out of $10^9$ examples is roughly four million times cheaper than a
full pass. Throughout this section, $k$ indexes optimizer steps, and the step
size $\eta_k$ may vary with $k$. For our analysis, we draw a fresh minibatch at
every step whose $b$ indices are independent and uniform on $\{1, \ldots, n\}$
(sampling with replacement). Real training loops usually shuffle the dataset
and sample without replacement, which multiplies the gradient variance derived
below by $(n-b)/(n-1)$—a factor close to one whenever $b \ll n$
([Section 9.2](15_chapter_optimization.md#sec_sgd)).

#### Unbiasedness and the $1/b$ Law <a id="unbiasedness-and-the-1-b-law" name="unbiasedness-and-the-1-b-law"></a>

How accurate is a minibatch gradient? Two quantities capture its quality: its
mean, which tells us whether it points in the right direction on average, and
its mean squared distance from the true gradient, which we call its *noise
power*. That noise power depends on how widely individual example gradients
scatter around their mean, as measured by their covariance matrix.

**Proposition (minibatch gradients are unbiased with noise power
$\operatorname{tr}\boldsymbol{\Sigma}/b$).** *Fix $\mathbf{x}$ and let*

$$
\boldsymbol{\Sigma} = \frac{1}{n} \sum_{i=1}^n \big(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\big)\big(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\big)^\top
$$

*be the covariance of a single uniformly drawn example gradient. If the $b$
indices of $\mathcal{B}$ are independent and uniform on $\{1, \ldots, n\}$, then*

$$
\mathbb{E}\big[\hat{\mathbf{g}}_b(\mathbf{x})\big] = \nabla f(\mathbf{x}),
\qquad
\mathbb{E}\big[\|\hat{\mathbf{g}}_b(\mathbf{x}) - \nabla f(\mathbf{x})\|^2\big] = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}.
$$

<p align="right">(35.4.2)</p>

<a id="eq_mdl-opt-variance" name="eq_mdl-opt-variance"></a>

**Proof.** For a single uniform index $i$,
$\mathbb{E}[\nabla f_i(\mathbf{x})] = \tfrac1n \sum_i \nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x})$.
Every term in the minibatch therefore has mean $\nabla f(\mathbf{x})$, and so
does their average. Because the $b$ indices are independent and each term has
covariance $\boldsymbol{\Sigma}$, the covariance of their sum is
$b\boldsymbol{\Sigma}$, and dividing by $b$ scales the covariance by $1/b^2$ to
give $\boldsymbol{\Sigma}/b$. Finally, the expected squared norm of any
mean-zero random vector equals the trace of its covariance matrix.
$\blacksquare$

During optimization, $\mathbf{x}$ is the current iterate $\mathbf{x}_k$ and the
minibatch is drawn independently of past steps, so both identities hold
conditionally on $\mathbf{x}_k$. Note that unbiasedness depends on uniform
sampling: if a sampler draws example $i$ with probability $p_i$, each gradient
must be reweighted by $1/(np_i)$ to keep the estimator unbiased.

Because the noise power decays like $1/b$, its root-mean-square amplitude
decays only like $1/\sqrt{b}$: cutting the gradient noise in ten requires a
hundred times as many examples per step. Meanwhile, the true gradient signal
has squared norm $\|\nabla f\|^2$ regardless of batch size. Signal and noise
have equal power at the batch size
$b_{\textrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f\|^2$,
which the main text calls the *gradient-noise scale* ([Section 9.8](15_chapter_optimization.md#sec_batch_size));
exercise [Noise scale and critical batch size](#ex_mdl-gradient-based-optimization-use-eqref-eq-mdl) derives
its curvature-weighted counterpart.

To see how large this noise is on concrete data, we set up a small
logistic-regression problem that we will reuse in the step-size experiment
below. It has $n = 200$ examples $\mathbf{a}_i \in \mathbb{R}^5$ with standard
normal features, labels $y_i \in \{-1, +1\}$ generated from a logistic model
with true weights $(1, -2, 1.5, 0, 2)$, and the regularized loss

$$
f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n \log\big(1 + e^{-y_i \mathbf{a}_i^\top \mathbf{x}}\big) + \frac{0.1}{2} \|\mathbf{x}\|^2.
$$

The quadratic penalty makes $f$ strongly convex with $\mu \ge 0.1$. The gradient
of example $i$ is
$\nabla f_i(\mathbf{x}) = -y_i s_i \mathbf{a}_i + 0.1\,\mathbf{x}$, where
$s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$ is the probability that
the model assigns to the wrong label. The cell below generates the dataset and
defines the loss together with a vectorized helper returning all $n$
per-example gradients as the rows of an $n \times d$ matrix.

<a id="mdl-stochastic-gradient-methods-unbiasedness-and-the-1-b-law-1" name="mdl-stochastic-gradient-methods-unbiasedness-and-the-1-b-law-1"></a>

```python
n, d, reg = 200, 5, 0.1                          # examples, parameters, l2 weight
x_true = np.array([1.0, -2.0, 1.5, 0.0, 2.0])
rng = np.random.default_rng()
A = rng.normal(size=(n, d))                       # row i: the features a_i
y = np.where(rng.random(n) < 1 / (1 + np.exp(-A @ x_true)), 1.0, -1.0)

def loss(x, A, y, reg):
    """The regularized logistic loss f(x)."""
    return np.mean(np.log1p(np.exp(-y * (A @ x)))) + 0.5 * reg * x @ x

def example_grads(x, A, y, reg):
    """The n x d matrix whose row i is the gradient of f_i at x."""
    s = 1 / (1 + np.exp(y * (A @ x)))             # probability of the wrong label
    return -(y * s)[:, None] * A + reg * x
```

Since the proposition is exact, simulation serves mainly as a sanity check and
to show the actual scale of $\operatorname{tr}\boldsymbol{\Sigma}$ on this
problem. Below, we evaluate $10{,}000$ random minibatches of each size at
$\mathbf{x} = \mathbf{0}$ and compare the empirical error against
$\operatorname{tr}\boldsymbol{\Sigma}/b$.

<a id="gradient-based-optimization-sgd-variance" name="gradient-based-optimization-sgd-variance"></a>

```python
G = example_grads(np.zeros(d), A, y, reg)        # per-example gradients at x = 0
g = G.mean(axis=0)                                # the full gradient
tr_sigma = ((G - g)**2).sum(axis=1).mean()
print(f'tr Sigma = {tr_sigma:.3f}')
for b in [1, 4, 16, 64]:
    idx = rng.integers(0, n, size=(10000, b))    # minibatches, with replacement
    err = ((G[idx].mean(axis=1) - g)**2).sum(axis=1).mean()
    print(f'b = {b:2d}: measured {err:.4f}, tr Sigma / b = {tr_sigma / b:.4f}, '
          f'ratio {err * b / tr_sigma:.3f}')
```

The single-example noise power $\operatorname{tr}\boldsymbol{\Sigma}$ is about
$1.1$, and across all four batch sizes the measured error matches
$\operatorname{tr}\boldsymbol{\Sigma}/b$ to within a few percent of sampling
fluctuation. Knowing the noise of a single step, we can now ask what that noise
does over an entire optimization run.

#### The Noise Floor <a id="the-noise-floor" name="the-noise-floor"></a>

Does gradient noise average out over many steps, or does it accumulate?
[Section 9.2](15_chapter_optimization.md#sec_sgd) measured the cloud in which SGD settles inside a valley and
derived its radius. Here we solve the entire trajectory in closed form, which
also tells us how many steps it takes to reach that cloud. The simplest case
already contains the full mechanism: a single coordinate of a quadratic,
$f(x) = \tfrac12 \lambda x^2$ with curvature $\lambda > 0$ and minimizer $0$.
Model the stochastic gradient as the true gradient $\lambda x_k$ plus random
noise $\xi_k$ with mean zero given $x_k$ and variance $\sigma^2$. Here
$\sigma^2$ plays the role of a diagonal entry of $\boldsymbol{\Sigma}/b$, so
every quantity proportional to $\sigma^2$ scales as $1/b$. One SGD step reads

$$
x_{k+1} = x_k - \eta\,(\lambda x_k + \xi_k) = \rho\, x_k - \eta\, \xi_k,
\qquad \rho = 1 - \eta\lambda.
$$

At each step, the deterministic part pulls the iterate toward the minimizer by
the factor $\rho$, just as exact gradient descent does, while the stochastic
part delivers a random kick $-\eta\xi_k$. To track the iterate's size, we
follow its second moment $e_k = \mathbb{E}[x_k^2]$. Squaring the update and
taking expectations, the cross term $-2\rho\eta\,\mathbb{E}[x_k \xi_k]$
vanishes because $\xi_k$ has mean zero conditioned on $x_k$, leaving

$$
e_{k+1} = \rho^2 e_k + \eta^2 \sigma^2.
$$

Every step contracts the second moment by $\rho^2$ and injects fresh noise
power $\eta^2\sigma^2$. Nearly every result in this section can be read off
this one recursion. A linear recurrence with a constant driving term is solved
by finding its fixed point $V$, where $V = \rho^2 V + \eta^2\sigma^2$.
Subtracting that fixed-point equation from the recursion shows that the
remainder $e_k - V$ shrinks by $\rho^2$ at every step, giving

$$
e_k = V + \rho^{2k}\,(e_0 - V)
$$

<p align="right">(35.4.3)</p>

<a id="eq_mdl-opt-noise-floor-trajectory" name="eq_mdl-opt-noise-floor-trajectory"></a>

with the **noise floor**

$$
V = \frac{\eta^2 \sigma^2}{1 - \rho^2}
= \frac{\eta\, \sigma^2}{\lambda\, (2 - \eta\lambda)}
\;\approx\; \frac{\eta\, \sigma^2}{2\lambda}
\qquad (\eta\lambda \ll 1).
$$

<p align="right">(35.4.4)</p>

<a id="eq_mdl-opt-noise-ball" name="eq_mdl-opt-noise-ball"></a>

The floor grows linearly with the step size and the noise variance, and shrinks
inversely with the curvature. Both formulas require $0 < \eta < 2/\lambda$, the
same stability ceiling as exact gradient descent on a quadratic; above it, the
second moment diverges even without noise.

The trajectory splits cleanly into two phases. The transient
$\rho^{2k}(e_0 - V)$ decays geometrically, just as in deterministic gradient
descent, whereas the floor $V$ is purely an effect of noise. Far from the
minimizer, the transient dominates and SGD behaves much like gradient descent.
Close to the minimizer, the inward pull $\eta\lambda x$ weakens while the
random kicks keep the same variance $\eta^2\sigma^2$, until the two balance at
$e = V$. From then on the iterate never converges; instead, its distribution
settles into a stationary **noise ball** around the minimizer whose
root-mean-square radius, roughly $\sqrt{\eta\sigma^2/(2\lambda)}$, scales as
$\sqrt{\eta}$. [Figure: Gradient descent and fixed-step SGD on $\tfrac12\|\mathbf{x}\|^2$…](#fig_mdl-opt-sgd-noise-ball) illustrates both phases on
a two-dimensional quadratic bowl.

![Gradient descent and fixed-step SGD on $\tfrac12\|\mathbf{x}\|^2$ with $\eta=0.15$ and gradient noise of standard deviation $0.6$. The full-batch path converges to the minimizer, whereas SGD descends like gradient descent and then fluctuates inside a noise ball. Dashed circles mark the noise ball at this step size and at half the step size; their radii, drawn at three times the per-coordinate root-mean-square distance $\sqrt{\eta\sigma^2/(2\lambda)}$ to enclose the scatter, differ by a factor of $\sqrt{2}$.](img/mdl-opt-sgd-noise-ball.svg)

<a id="fig_mdl-opt-sgd-noise-ball" name="fig_mdl-opt-sgd-noise-ball"></a>

In practice we care about the expected loss rather than the squared distance.
Because $\mathbb{E} f(x_k) = \tfrac12 \lambda e_k$, the loss floor is

$$
\tfrac12 \lambda V = \frac{\eta\, \sigma^2}{2\,(2 - \eta\lambda)} \;\approx\; \frac{\eta\, \sigma^2}{4}.
$$

Surprisingly, for small steps the curvature $\lambda$ cancels out completely: a
flatter direction lets the iterate wander farther, by precisely the factor that
its flatness discounts from the loss.

On a $d$-dimensional quadratic, the coordinates along the eigenvectors of the
Hessian decouple into $d$ independent copies of this scalar recursion, each
with its own eigenvalue $\lambda_i$ and noise variance $\sigma_i^2$. The total
expected loss floor is therefore the sum
$\sum_i \eta\sigma_i^2/(2(2 - \eta\lambda_i))$. Because the $\sigma_i^2$ are
the diagonal entries of $\boldsymbol{\Sigma}/b$ in the eigenbasis, they sum to
$\operatorname{tr}\boldsymbol{\Sigma}/b$. Whenever every $\eta\lambda_i \ll 1$,
the total loss floor simplifies to approximately
$\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$, which depends on the step size
and batch size only through their ratio $\eta/b$. Halving the step size and
doubling the batch size therefore lower the floor by the same factor—the
coupling behind the large-batch learning-rate rules in
[Section 9.8](15_chapter_optimization.md#sec_batch_size).

How quickly does a run reach its floor? Take $\lambda = \sigma = 1$, as in the
opening example, where $\eta = 0.1$ produced $V = 0.053$. Raising the step to
$\eta = 0.3$ raises the floor to $V = 0.176$ (a little more than three times as
high, with a loss floor of $0.088$). Starting from $x_0 = 3$ ($e_0 = 9$), the
transient $e_k - V$ drops below a tenth of $V$ after $36$ steps at $\eta = 0.1$
($\rho^2 = 0.81$), compared with just $9$ steps at $\eta = 0.3$
($\rho^2 = 0.49$). Cutting the step size to a third cuts the floor to roughly a
third, but demands four times as many steps to reach it. Every method in the
rest of this section is a different way of navigating this trade-off between
speed and accuracy.

Now return to our running example $\tfrac12(x_1^2 + 1000\,x_2^2)$, modeling the
noise directly by adding independent mean-zero noise of variance $\sigma^2 = 1$
to each coordinate of the gradient $(x_1, 1000\,x_2)$ at every step. The two
coordinates obey the scalar recursion with $\lambda_1 = 1$ and
$\lambda_2 = 1000$. Set $\eta = 1/L = 10^{-3}$, half the stability ceiling
$2/1000$. The stiff coordinate has $\rho_2 = 0$: a single step erases its
transient completely, leaving it on its floor $V_2 = 10^{-3}/1000 = 10^{-6}$.
The slow coordinate has $\rho_1 = 0.999$ and floor
$V_1 = 10^{-3}/1.999 = 5.0 \times 10^{-4}$, and its transient takes
$\log 1000/(-2\log 0.999) \approx 3{,}450$ steps to shrink a thousandfold. The
total loss floor is $7.5 \times 10^{-4}$, split between $2.5 \times 10^{-4}$
from the slow coordinate and $5 \times 10^{-4}$ from the stiff one. Notice the
irony: the stiff coordinate that gradient descent eliminates in one step
accounts for two-thirds of the loss floor, because at $\eta\lambda_2 = 1$ its
loss floor is $\eta\sigma^2/2$, twice the small-step value $\eta\sigma^2/4$.
Ill-conditioning slows down the flat direction, while noise raises the loss
along both.

Our closed-form floor is exact only for a quadratic with additive noise. Next,
we test whether the scaling "floor proportional to $\eta$" still holds on the
non-quadratic logistic loss, and see how decaying step sizes break through the
floor.

### Step-Size Decay <a id="subsec_mdl-step-size-decay" name="subsec_mdl-step-size-decay"></a>

#### The Robbins--Monro Conditions <a id="the-robbins-monro-conditions" name="the-robbins-monro-conditions"></a>

Because the noise floor scales linearly with $\eta$, actually reaching the
minimizer requires shrinking the step size toward zero. Shrink it too fast,
however, and the iterate stalls short of the goal: with unit-sized gradients,
the total distance traveled cannot exceed $\sum_k \eta_k$. The classical
conditions of Robbins & Monro (1951) capture both requirements at once,

$$
\sum_{k} \eta_k = \infty,
\qquad
\sum_{k} \eta_k^2 < \infty.
$$

<p align="right">(35.4.5)</p>

<a id="eq_mdl-opt-robbins-monro" name="eq_mdl-opt-robbins-monro"></a>

The first condition guarantees that the iterate can travel arbitrarily far from
its starting point, while the second keeps the cumulative variance injected by
the noise, $\sigma^2 \sum_k \eta_k^2$, finite. The schedule $\eta_k = c/k$
satisfies both conditions, whereas $\eta_k = c/\sqrt{k}$ and a constant step
satisfy only the first. Together with unbiased gradients whose variance grows
at most quadratically with the distance to the minimizer, these two conditions
guarantee that SGD converges to the minimizer of any strongly convex loss
(Robbins & Monro, 1951; Bottou et al., 2018).

On our scalar quadratic, convergence in mean square actually needs less.
Unrolling the recursion shows that $e_k \to 0$ whenever $\eta_k \to 0$ and
$\sum_k \eta_k = \infty$ (with $\eta_k < 2/\lambda$); in particular,
$\eta_k = c/\sqrt{k}$ yields $e_k \approx c\sigma^2/(2\lambda\sqrt{k})$, which
simply tracks the instantaneous floor of the current step.
The stronger square-summability condition is what the general theorem requires
to guarantee convergence along almost every individual sample path.

Two questions remain for a non-quadratic objective: does the noise floor still
scale linearly with $\eta$, and does a decaying schedule push below it? To
check on our logistic-regression problem, we first compute the reference
optimum $f^\star$ with $4{,}000$ full-gradient steps, then define a minibatch
SGD loop that records the suboptimality gap $f(\mathbf{x}_k) - f^\star$ at
every step.

<a id="mdl-stochastic-gradient-methods-the-robbins-monro-conditions-1" name="mdl-stochastic-gradient-methods-the-robbins-monro-conditions-1"></a>

```python
x_star = np.zeros(d)
for _ in range(4000):                             # full-gradient reference optimum
    x_star -= 0.5 * example_grads(x_star, A, y, reg).mean(axis=0)
f_star = loss(x_star, A, y, reg)

def sgd(schedule, A, y, reg, f_star, rng, steps=4000, b=8):
    """Minibatch SGD from x = 0; returns the gap f(x_k) - f* after every step."""
    x, gaps = np.zeros(A.shape[1]), np.empty(steps)
    for k in range(steps):
        idx = rng.integers(0, len(y), size=b)
        x -= schedule(k) * example_grads(x, A[idx], y[idx], reg).mean(axis=0)
        gaps[k] = loss(x, A, y, reg) - f_star
    return gaps
```

If the quadratic model is a reliable guide, halving a fixed step size should
halve the gap at which SGD stalls. We run $4{,}000$ steps with $b = 8$ using
constant steps $\eta = 0.8$ and $\eta = 0.4$, alongside the decaying schedule
$\eta_k = 80/(k + 100) = 0.8/(1 + k/100)$, which begins at $0.8$. The cell
prints the mean gap over the final $1{,}000$ steps of each run, reports the
ratios between them, and plots $100$-step moving averages on log--log axes.

<a id="gradient-based-optimization-sgd-schedule" name="gradient-based-optimization-sgd-schedule"></a>

```python
rules = {'fixed 0.8': lambda k: 0.8, 'fixed 0.4': lambda k: 0.4,
         'decay 0.8/(1+k/100)': lambda k: 0.8 / (1 + k / 100)}
gaps = {name: sgd(s, A, y, reg, f_star, rng) for name, s in rules.items()}
tail = [gap[-1000:].mean() for gap in gaps.values()]
print('mean gap, last 1000 steps: ' + ', '.join(f'{t:.1e}' for t in tail))
print(f'floor(0.8) / floor(0.4) = {tail[0] / tail[1]:.2f}, '
      f'floor(0.8) / decay = {tail[0] / tail[2]:.0f}')
window = np.ones(100) / 100                       # plot 100-step moving averages
d2l.plot(np.arange(100, 4001), [np.convolve(gap, window, 'valid') for gap in gaps.values()],
         'step k', 'f(x_k) - f*', xscale='log', yscale='log', legend=list(gaps))
```

Both fixed-step runs stall. At $\eta = 0.8$, the mean gap over the last
$1{,}000$ steps settles around $1$ to $2 \times 10^{-2}$, and halving the step
size cuts it roughly in half: across repeated runs, the ratio fluctuates
between about $1.7$ and $2.8$, centered on the factor of $2$ predicted by the
quadratic model even though the logistic loss is not quadratic. Meanwhile, the
decaying schedule finishes roughly $20$ to $90$ times below the $\eta = 0.8$
floor, and its curve on the log--log plot is still trending downward despite
minibatch jitter. Its large early steps cover the distance to the minimizer
quickly, while its small late steps shrink the noise ball.

#### The Constant in a $1/k$ Schedule <a id="the-constant-in-a-1-k-schedule" name="the-constant-in-a-1-k-schedule"></a>

The schedule $\eta_k = c/(k + k_0)$ satisfies both Robbins--Monro conditions
for any $c > 0$, with the shift $k_0$ keeping the initial steps safely below
the stability ceiling. Does every choice of $c$ achieve an $O(1/k)$ rate? The
scalar quadratic with curvature $\lambda = \mu$ gives an exact answer. Writing
$t = k + k_0$, the second-moment recursion becomes

$$
e_{k+1} = \Big(1 - \frac{c\mu}{t}\Big)^2 e_k + \frac{c^2 \sigma^2}{t^2}.
$$

Here the contraction weakens like $1/t$, while the injected noise power falls
like $1/t^2$. Which effect dominates depends critically on $c$: if $c$ is too
small, the step size shrinks faster than the iterate can contract toward the
minimizer, so the schedule itself becomes the bottleneck rather than the noise.

**Proposition (the constant of a $1/k$ schedule).** *On the scalar model with
curvature $\mu$ and step sizes $\eta_k = c/(k + k_0)$, if $2c\mu > 1$ then
$k\, e_k \to A$, where*

$$
A = \frac{c^2 \sigma^2}{2c\mu - 1}.
$$

<p align="right">(35.4.6)</p>

<a id="eq_mdl-opt-one-over-k-constant" name="eq_mdl-opt-one-over-k-constant"></a>

*If $2c\mu < 1$, then $e_k$ decays like $k^{-2c\mu}$, strictly slower than
$1/k$, and at the boundary $2c\mu = 1$ it decays like $\log k / k$. For every
$c > 0$, $e_k \to 0$.*

We omit the full proof here, deriving the constant $A$ by matching leading
terms and sketching the other two regimes informally; exercise
[The constant in a $1/k$ schedule](#ex_mdl-gradient-based-optimization-one-over-k-constant) provides a
complete proof by induction above the threshold and by unrolling the recursion
below it.

**Derivation of the constant.** Try the asymptotic form $e_k \approx A/t$. The
left-hand side of the recursion is $A/(t+1) \approx A/t - A/t^2$. On the
right-hand side, expanding $(1 - c\mu/t)^2 \approx 1 - 2c\mu/t$ gives
$A/t - 2c\mu A/t^2 + c^2\sigma^2/t^2$ up to terms of order $t^{-3}$. The $1/t$
terms match automatically, and equating the $1/t^2$ coefficients yields
$-A = -2c\mu A + c^2\sigma^2$, or $A(2c\mu - 1) = c^2\sigma^2$. Notice the
subtle term on the left: advancing from $t$ to $t+1$ contributes $-A/t^2$,
which is of the same order as the contraction term and creates the threshold
$2c\mu > 1$. Ignoring that shift would falsely predict $A = c\sigma^2/(2\mu)$
for every $c > 0$.

**Below the threshold (informally).** When $2c\mu < 1$, the cumulative
contraction sets the decay rate for both the initial error and the early noise.
Because $\log(1 - u) \approx -u$ and $\sum_{j \le t} 1/j \approx \log t$, the
product of contractions behaves as
$\prod_{j}(1 - c\mu/(j + k_0))^2 \approx (k_0/t)^{2c\mu}$, which decays more
slowly than $1/t$. At the boundary $2c\mu = 1$, noise injected at step $j$
survives at step $t$ with weight roughly $c^2\sigma^2/(jt)$, and summing over
$j$ produces the extra $\log k$ factor.

To see the sensitivity in numbers, take $\mu = \sigma = 1$. Setting $c = 1$
gives $A = 1$, and iterating the recursion from $e_0 = 1$ with $k_0 = 10$
yields $k\, e_k = 1.0001$ at $k = 10^6$. Doubling to $c = 2$ raises the
constant only modestly, to $A = 4/3$. Dropping below the threshold is far more
damaging: $c = 0.25$ yields a log--log slope of $-0.50$ between $k = 10^5$ and
$10^6$, and $c = 0.1$ yields a slope of just $-0.20$. Minimizing $A$ over $c$
gives the optimal constant $c = 1/\mu$, where $A = \sigma^2/\mu^2$ and
$e_k \approx \sigma^2/(\mu^2 k)$. Remarkably, averaging the iterates of a
constant-step run achieves the exact same optimal constant without decaying the
step size at all (exercise
[Iterate averaging](#ex_mdl-stochastic-gradient-methods-iterate-averaging)). The sharp
threshold at $c = 1/(2\mu)$ makes $1/k$ schedules fragile in practice: the
smallest curvature $\mu$ is rarely known, and underestimating $c$ sacrifices
the convergence rate itself. This fragility is one major reason practical
learning-rate schedules decay more slowly than $1/k$.

On the running example $\tfrac12(x_1^2 + 1000\,x_2^2)$, the shift $k_0$
creates a second difficulty. Stability at the very first step requires
$c/k_0 < 2/L$, or $k_0 > cL/2$. Choosing the optimal constant $c = 1/\mu = 1$
for the slow coordinate therefore forces $k_0 > 500$. With $k_0 = 1000$ and
$\mathbf{x}_0 = (1, 1)$, the slow coordinate's transient still retains a
fraction $(k_0/(k + k_0))^2 \approx 0.008$ of its initial error after
$k = 10^4$ steps, leaving the expected loss at $4.2 \times 10^{-3}$—more than
five times worse than the constant-step floor of $7.5 \times 10^{-4}$. The
small initial steps demanded by the stiff coordinate starve the slow
coordinate, and the condition number reappears inside $k_0$.

#### Schedule Shapes under the Exact Recursion <a id="schedule-shapes-under-the-exact-recursion" name="schedule-shapes-under-the-exact-recursion"></a>

Modern training rarely uses $1/k$ decay; instead, practitioners favor cosine
decay and warmup--stable--decay, which [Section 9.7](15_chapter_optimization.md#sec_scheduler) compares on
neural networks. Although no general theorem ranks those schedules on deep
networks, our quadratic model lets us compute the expected loss of *any*
schedule exactly, with no sampling and no random noise. Because our earlier
derivation of the second-moment recursion holds step by step even when $\eta_k$
varies, we simply have

$$
e_{k+1} = (1 - \eta_k \lambda)^2 e_k + \eta_k^2 \sigma^2,
\qquad
\mathbb{E} f(x_k) = \tfrac12 \lambda e_k.
$$

Iterating this update computes the exact expected loss curve across a budget of
$K$ steps in $K$ multiplications. We compare four shapes over the same budget
$K$, illustrated in [Figure: Schedule shapes over one budget $K$: constant, the $1/k$ decay…](#fig_mdl-opt-schedule-zoo): a constant step
$\eta_0$; the $1/k$ schedule $c/(k + k_0)$ with $c = \eta_0 k_0$ so that it
also starts at $\eta_0$; **cosine decay** (Loshchilov & Hutter, 2016); and
**warmup--stable--decay** (WSD) (Hu et al., 2024), which holds $\eta_0$
constant for the first $80\%$ of the budget and then decays linearly to zero:

$$
\begin{aligned}
\eta_k^{\textrm{cos}} &= \tfrac12 \eta_0 \Big(1 + \cos\frac{\pi k}{K}\Big), \\
\eta_k^{\textrm{WSD}} &=
\begin{cases}
\eta_0, & k < 0.8K, \\
\eta_0\, \dfrac{K - k}{0.2K}, & k \ge 0.8K.
\end{cases}
\end{aligned}
$$

Both cosine and WSD start at $\eta_0$ and end at zero, but cosine decays
continuously throughout the run while WSD delays all decay until the final
fifth. We omit the brief initial warmup ramp (discussed in
[Warmup](#subsec_mdl-schedules-warmup)) because the quadratic model is already
stable at $\eta_0$ from step zero. WSD is popular in large-scale pretraining
for an operational reason: any checkpoint from its constant plateau can be
decayed to any chosen horizon, so the total budget need not be committed in
advance. Our quadratic model evaluates final expected loss, not that
flexibility.

![Schedule shapes over one budget $K$: constant, the $1/k$ decay (labelled $c/k$), cosine, and warmup--stable--decay (WSD), each preceded by a short linear warmup omitted in the computation below. The figure plots the step-size sequences; the expected loss each produces on the quadratic model is computed below.](img/mdl-opt-schedule-zoo.svg)

<a id="fig_mdl-opt-schedule-zoo" name="fig_mdl-opt-schedule-zoo"></a>

Which of these four schedules reaches the lowest final loss? It is worth
guessing before running the numbers. The cell below iterates the exact
recursion with $\lambda = \sigma = 1$, $K = 2000$, $\eta_0 = 0.3$, $x_0 = 3$,
and $k_0 = 50$ for the $1/k$ schedule, printing the expected loss at $80\%$ of
the budget and at the end before plotting $\mathbb{E} f(x_k)$.

<a id="adaptive-stochastic-methods-schedules" name="adaptive-stochastic-methods-schedules"></a>

```python
lam, sigma, K, eta0, x0 = 1.0, 1.0, 2000, 0.3, 3.0

def expected_loss(schedule, lam, sigma, K, x0):
    """E f(x_k) = lam e_k / 2 for k = 1..K from the exact second-moment recursion."""
    e, Ef = x0**2, np.empty(K)
    for k in range(K):
        eta = schedule(k)
        e = (1 - eta * lam)**2 * e + eta**2 * sigma**2
        Ef[k] = 0.5 * lam * e
    return Ef

schedules = {
    'constant': lambda k: eta0,
    'c/k': lambda k: eta0 / (1 + k / 50),
    'cosine': lambda k: 0.5 * eta0 * (1 + np.cos(np.pi * k / K)),
    'WSD': lambda k: eta0 if k < 0.8 * K else eta0 * (K - k) / (0.2 * K)}
traces = {name: expected_loss(s, lam, sigma, K, x0) for name, s in schedules.items()}
print(f'floor {eta0 * sigma**2 / (2 * (2 - eta0 * lam)):.4f}   '
      + ''.join(f'{name:>10s}' for name in traces))
for label, k in [('E f at 80%', int(0.8 * K) - 1), ('E f at end', K - 1)]:
    print(f'{label:15s}' + ''.join(f'{Ef[k]:10.2e}' for Ef in traces.values()))
d2l.plot(np.arange(1, K + 1), list(traces.values()), 'step k', 'E f(x_k)',
         yscale='log', legend=list(traces))
```

Because the recursion is deterministic, the numbers are identical on every run.
The constant step settles within a tenth of its loss floor $0.0882$ by step $9$
and stays there. WSD *is* the constant run until its decay phase begins, so at
$80\%$ of the budget it sits on the exact same floor; its final $400$ steps
then drop the loss by a factor of $14.4$, down to $6.1 \times 10^{-3}$,
accounting for all of its gain. Cosine decay and $1/k$ decay finish close
together at $1.7 \times 10^{-3}$ and $1.9 \times 10^{-3}$, roughly three to
four times lower than WSD.

The $1/k$ endpoint matches our proposition closely: here
$c = 0.3 \cdot 50 = 15$, giving $A = 225/29 \approx 7.8$ and
$\mathbb{E} f(x_K) \approx \tfrac12 A/(K + k_0) = 1.9 \times 10^{-3}$. Keep in
mind that this ranking is exact for these quadratic parameters and need not
transfer directly to neural networks. On the quadratic itself, holding a
constant plateau does not improve the final loss: lengthening WSD's decay phase
reduces the final loss monotonically, reaching $2.7 \times 10^{-3}$ for a
linear decay across the entire run.

### Rates for a Fixed Budget <a id="subsec_mdl-fixed-budget-rates" name="subsec_mdl-fixed-budget-rates"></a>

A decaying schedule is built for an indefinite run. In practice, however, we
usually know our compute budget $K$ ahead of time, which reframes the question:
what constant step size should we choose for $K$ steps, and what accuracy does
it guarantee? Without strong convexity, there is no geometric contraction
factor and no exact noise floor, so we prove upper bounds rather than exact
trajectories. Both bounds below share the same two-term structure: a transient
term that decreases as $1/(\eta K)$ plus a noise term that grows as $\eta$.
Balancing the two selects $\eta \propto 1/\sqrt{K}$, as shown in
[Figure: The two-term bound $D^2/(2\eta K)+\eta G^2/2$ of Eq. 35.4.7 plotted…](#fig_mdl-opt-budget-tradeoff).

![The two-term bound $D^2/(2\eta K)+\eta G^2/2$ of Eq. 35.4.7 plotted against the step size $\eta$ for $D=G=1$ and two budgets. The transient falls with $\eta$ while the floor rises with it; their sum reaches its minimum $DG/\sqrt{K}$ at $\eta^\star=D/(G\sqrt{K})$, so a $100\times$ larger budget lowers both the optimal step and the bound by $10\times$.](img/mdl-opt-budget-tradeoff.svg)

<a id="fig_mdl-opt-budget-tradeoff" name="fig_mdl-opt-budget-tradeoff"></a>

#### Averaged Iterates on Convex Losses <a id="averaged-iterates-on-convex-losses" name="averaged-iterates-on-convex-losses"></a>

Our first bound requires nothing beyond convexity, applied through the
subgradient inequality of [Section 35.3](#sec_mdl-convexity):
$f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{s}^\top(\mathbf{y} - \mathbf{x})$
for all $\mathbf{y}$ and every subgradient
$\mathbf{s} \in \partial f(\mathbf{x})$ (which reduces to $\nabla f(\mathbf{x})$
wherever $f$ is differentiable).

**Proposition (SGD on a convex loss, averaged iterate).** *Let $f$ be convex
with a minimizer $\mathbf{x}^\star$ and optimal value
$f^\star = f(\mathbf{x}^\star)$. Run
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$ from an initial point
satisfying $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$, where each stochastic
gradient satisfies
$\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] \in \partial f(\mathbf{x}_k)$ and
$\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$. Then the averaged
iterate $\bar{\mathbf{x}}_K = \frac1K \sum_{k=0}^{K-1} \mathbf{x}_k$ satisfies*

$$
\mathbb{E}\big[f(\bar{\mathbf{x}}_K)\big] - f^\star \;\le\; \frac{D^2}{2\eta K} + \frac{\eta\, G^2}{2},
$$

<p align="right">(35.4.7)</p>

<a id="eq_mdl-opt-convex-averaged" name="eq_mdl-opt-convex-averaged"></a>

*and choosing $\eta = D/(G\sqrt{K})$ gives
$\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le DG/\sqrt{K}$.*

**Proof.** We track the squared distance to the minimizer. Expanding one update
gives

$$
\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2
= \|\mathbf{x}_k - \mathbf{x}^\star\|^2 - 2\eta\, \mathbf{g}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) + \eta^2 \|\mathbf{g}_k\|^2.
$$

Now take the conditional expectation given $\mathbf{x}_k$. Writing
$\mathbf{s}_k = \mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k]$, the cross term
becomes $-2\eta\, \mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star)$. By the
subgradient inequality at $\mathbf{y} = \mathbf{x}^\star$,
$\mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) \ge f(\mathbf{x}_k) - f^\star$.
The entire argument hinges on this step: whenever the loss gap is large, the
gradient aligns with the displacement from $\mathbf{x}^\star$ and pulls the
iterate closer. Bounding the final term by $\eta^2 G^2$, taking total
expectations, and setting
$r_k = \mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$, we obtain

$$
2\eta\, \mathbb{E}\big[f(\mathbf{x}_k) - f^\star\big] \;\le\; r_k - r_{k+1} + \eta^2 G^2 .
$$

Summing over $k = 0, \ldots, K-1$ telescopes the distances, and since
$r_0 - r_K \le r_0 \le D^2$, we have
$2\eta \sum_{k<K} \mathbb{E}[f(\mathbf{x}_k) - f^\star] \le D^2 + K\eta^2 G^2$.
Dividing by $2\eta K$ and applying Jensen's inequality to the convex function
$f$, $f(\bar{\mathbf{x}}_K) \le \frac1K \sum_{k<K} f(\mathbf{x}_k)$, yields
[Eq. 35.4.7](#eq_mdl-opt-convex-averaged). The two terms match at
$\eta = D/(G\sqrt{K})$, where each equals $DG/(2\sqrt{K})$. $\blacksquare$

The meaning of the two terms is transparent: $D^2/(2\eta K)$ is the transient
cost of traversing distance $D$ in $K$ steps of size $\eta$, while
$\eta G^2/2$ is the noise floor injected per step. Notably, the proof requires
no smoothness at all, so the bound holds even for nonsmooth losses with
corners such as the hinge loss. Multiplying the budget by $100$ reduces both
the optimal step size and the guaranteed error by a factor of $10$. This
$O(1/\sqrt{K})$ rate is unimprovable in the worst case: over the class of
problems in the proposition, no algorithm that sees only unbiased stochastic
gradients with $\mathbb{E}\|\mathbf{g}\|^2 \le G^2$ can guarantee better than
a constant multiple of $DG/\sqrt{K}$ (Nemirovski & Yudin, 1983).

Adding strong convexity changes the scaling dramatically. On our scalar
quadratic, the optimal constant step for a budget $K$ achieves
$e_K = \Theta(\log K / K)$, because strong
convexity shrinks the transient geometrically like $\rho^{2K}$ rather than
algebraically like $1/(\eta K)$.

Two caveats are worth noting. First, the proposition bounds the *averaged*
iterate $\bar{\mathbf{x}}_K$; the final iterate obeys a weaker bound, and for
the final iterate over a known budget the worst-case optimal schedule decays
linearly to zero (Defazio et al., 2023). Second, the assumption
$\mathbb{E}\|\mathbf{g}_k\|^2 \le G^2$ excludes unbounded-gradient losses such
as a quadratic on all of $\mathbb{R}^d$, though it holds for Lipschitz losses
with bounded features (such as unregularized logistic regression) or whenever
the iterates remain inside a bounded set. Because it is a worst-case bound, it
can also be conservative on benign problems: on our logistic-regression task
restricted to a ball, it overestimates the true gap by roughly an order of
magnitude.

#### Random Iterates on Nonconvex Losses <a id="subsec_mdl-nonconvex-sgd" name="subsec_mdl-nonconvex-sgd"></a>

Neural networks confront us with nonconvex losses *and* noisy gradients at the
same time, whereas our results so far have tackled one difficulty at a time.
For a function $f$ whose gradient is $L$-Lipschitz (an $L$-smooth function),
the loss surface lies everywhere below a tangent parabola of curvature $L$:

$$
f(\mathbf{y}) \;\le\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \frac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2
\quad \textrm{for all } \mathbf{x}, \mathbf{y}.
$$

With exact gradients and $\eta = 1/L$, this quadratic upper bound yields
$\min_{k<K}\|\nabla f(\mathbf{x}_k)\|^2 \le 2L\Delta/K$ without any convexity
assumption, where $f^\star$ is a lower bound on $f$ and
$\Delta = f(\mathbf{x}_0) - f^\star$
([Section 35.1](#sec_mdl-gradient-based-optimization)). With noisy gradients on a
quadratic, a constant step stalls on a noise floor. The theorem of
Ghadimi & Lan (2013) combines both ingredients. Model each SGD step as
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$, where the stochastic
gradient satisfies

$$
\mathbb{E}\left[\mathbf{g}_k \mid \mathbf{x}_k\right] = \nabla f(\mathbf{x}_k),
\qquad
\mathbb{E}\left[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k\right] \;\le\; \sigma^2.
$$

<p align="right">(35.4.8)</p>

<a id="eq_mdl-opt-sgd-oracle" name="eq_mdl-opt-sgd-oracle"></a>

In words, the stochastic gradient is unbiased and its noise power is uniformly
bounded by $\sigma^2$. By [Eq. 35.4.2](#eq_mdl-opt-variance), a minibatch gradient
satisfies both assumptions with
$\sigma^2 = \sup_{\mathbf{x}} \operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x})/b$,
provided that supremum is finite. It is finite for the bounded $\tanh$ model
below, though it is infinite for least squares on all of $\mathbb{R}^d$, where
the gradient noise grows with the distance from the minimizer.

**Proposition (SGD finds approximate stationary points).** *Let $f$ be
$L$-smooth and bounded below by $f^\star$, set
$\Delta = f(\mathbf{x}_0) - f^\star$, and run SGD with stochastic gradients
satisfying [Eq. 35.4.8](#eq_mdl-opt-sgd-oracle) and a constant step size
$\eta \le 1/L$. Then*

$$
\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right]
\;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2,
$$

<p align="right">(35.4.9)</p>

<a id="eq_mdl-opt-ghadimi-lan" name="eq_mdl-opt-ghadimi-lan"></a>

*and choosing
$\eta = \min\bigl(1/L,\ \sqrt{2\Delta/(L\sigma^2 K)}\bigr)$ ensures that for
an index $R$ drawn uniformly from $\{0, \ldots, K-1\}$ independently of the
run,*

$$
\mathbb{E}\left[\|\nabla f(\mathbf{x}_R)\|^2\right]
\;\le\; \frac{2L\Delta}{K} + 2\sigma\,\sqrt{\frac{2L\Delta}{K}}.
$$

<p align="right">(35.4.10)</p>

<a id="eq_mdl-opt-ghadimi-lan-balanced" name="eq_mdl-opt-ghadimi-lan-balanced"></a>

**Proof.** Apply the $L$-smoothness upper bound to the actual step
$\mathbf{y} - \mathbf{x} = -\eta\, \mathbf{g}_k$:

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \eta\, \nabla f(\mathbf{x}_k)^\top \mathbf{g}_k + \tfrac{L\eta^2}{2}\, \|\mathbf{g}_k\|^2.
$$

Taking the conditional expectation given $\mathbf{x}_k$ accomplishes two things
at once: unbiasedness turns the middle term into
$-\eta\,\|\nabla f(\mathbf{x}_k)\|^2$, and the variance decomposition splits
the quadratic term into signal plus noise,
$\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] = \|\nabla f(\mathbf{x}_k)\|^2 + \mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$.
Collecting terms gives

$$
\mathbb{E}\left[f(\mathbf{x}_{k+1}) \mid \mathbf{x}_k\right]
\;\le\; f(\mathbf{x}_k) - \eta\left(1 - \tfrac{L\eta}{2}\right) \|\nabla f(\mathbf{x}_k)\|^2 + \tfrac{L\eta^2 \sigma^2}{2}.
$$

This is the standard descent lemma with one extra variance penalty
$\tfrac12 L\eta^2\sigma^2$ per step. Whenever $\eta \le 1/L$, we have
$1 - \tfrac{L\eta}{2} \ge \tfrac12$. Taking total expectations and summing over
$k = 0, \ldots, K-1$, the losses telescope to
$\mathbb{E}[f(\mathbf{x}_K)] - f(\mathbf{x}_0) \ge -\Delta$; dividing both
sides by $\eta K/2$ yields [Eq. 35.4.9](#eq_mdl-opt-ghadimi-lan). The left-hand side
is precisely $\mathbb{E}[\|\nabla f(\mathbf{x}_R)\|^2]$ for a uniformly random
index $R$. Finally, for the balanced step size there are two cases. If
$\sqrt{2\Delta/(L\sigma^2 K)} \le 1/L$, the two terms in
[Eq. 35.4.9](#eq_mdl-opt-ghadimi-lan) are equal, each giving
$\sigma\sqrt{2L\Delta/K}$. Otherwise $\eta = 1/L$ and
$\sigma^2 < 2L\Delta/K$, so the bound is
$2L\Delta/K + \sigma^2 \le 2L\Delta/K + \sigma\sqrt{2L\Delta/K}$. Both cases
are bounded by [Eq. 35.4.10](#eq_mdl-opt-ghadimi-lan-balanced). $\blacksquare$

When $\sigma = 0$, the second term disappears and we recover the deterministic
rate $2L\Delta/K$. When noise is present and the budget is large enough that
$K > 2L\Delta/\sigma^2$ (so $\eta < 1/L$), the noise term dominates and decays
only like $K^{-1/2}$. With $L = \Delta = \sigma = 1$ and $K = 10^4$, for
instance, the balanced step is $\eta \approx 0.014$ and the bound reads
$2 \times 10^{-4} + 0.028$—the noise term is $140$ times larger than the
deterministic term. Notice also that this bound controls the *squared* gradient
norm: multiplying the budget by $100$ reduces $\mathbb{E}\|\nabla f\|^2$ by a
factor of $10$, meaning that shrinking the gradient norm itself by a factor of
$10$ requires $10^4$ times as many steps. If the gradient estimator is biased,
an extra inner product survives the proof and adds a constant floor that never
vanishes with $K$ (exercise
[Biased gradient estimators](#ex_mdl-stochastic-gradient-methods-biased-estimators)).

Why does the theorem return a *random* iterate $\mathbf{x}_R$ rather than the
best one? With exact gradients, we observe $\|\nabla f(\mathbf{x}_k)\|$ at
every step and can simply pick the iterate with the smallest gradient. With
stochastic gradients, the true gradient norm is hidden from the algorithm;
picking an index $R$ uniformly at random is an implementable rule, and the
time-average in [Eq. 35.4.9](#eq_mdl-opt-ghadimi-lan) is exactly its expected squared
gradient norm.

Compared with the convex case, two things changed: we bound the squared
gradient norm instead of the loss gap, and we evaluate at a random iterate
instead of the average. Without convexity, a small gradient is all a first-order
method can certify, since a stationary point need not be a global minimizer.
Like the convex bound, this $K^{-1/2}$ rate is worst-case optimal for any
method given access only to stochastic gradients satisfying
[Eq. 35.4.8](#eq_mdl-opt-sgd-oracle) (Arjevani et al., 2023).

#### The Rate on a Single $\tanh$ Neuron <a id="the-rate-on-a-single-neuron" name="the-rate-on-a-single-neuron"></a>

Because the proposition is an upper bound, an experiment cannot prove that the
rate is tight; it can only check how real runs behave relative to the $K^{-1/2}$
ceiling. Below, we measure both the random-iterate quantity and the best
iterate on a small nonconvex problem—fitting a single $\tanh$ neuron by least
squares to $n = 64$ noisy examples in five dimensions:

$$
f(\mathbf{x}) = \frac1n \sum_{i=1}^n \big(\tanh(\mathbf{a}_i^\top \mathbf{x}) - y_i\big)^2 .
$$

Each component is smooth and bounded, but none is convex because $\tanh$
saturates into flat plateaus for large arguments. The cell below creates the
data and defines a vectorized helper computing the exact full gradient for a
batch of parameter vectors, one per row of `X`.

<a id="mdl-stochastic-gradient-methods-the-measured-slope-1" name="mdl-stochastic-gradient-methods-the-measured-slope-1"></a>

```python
n_nc, d_nc = 64, 5                                # a small nonconvex problem
A_nc = rng.normal(size=(n_nc, d_nc))
y_nc = np.tanh(A_nc @ rng.normal(size=d_nc)) + 0.5 * rng.normal(size=n_nc)

def full_grad(X, A, y):
    """Exact gradient of mean_i (tanh(a_i^T x) - y_i)^2 at each row x of X."""
    t = np.tanh(X @ A.T)                          # (runs, n)
    return 2 * ((t - y) * (1 - t**2)) @ A / len(y)
```

We run single-example SGD for budgets $K \in \{125, 500, 2000, 8000\}$ using
the theorem's scaling $\eta = 0.5/\sqrt{K}$, executing $20$ independent runs in
parallel as the rows of `X`. For each budget, the cell records both the average
of $\|\nabla f(\mathbf{x}_k)\|^2$ across the run (the random-iterate metric)
and its minimum (the best iterate), prints their log--log slopes against $K$,
and plots the random-iterate curve beside a reference slope of $-1/2$.

<a id="adaptive-stochastic-methods-ghadimi-lan" name="adaptive-stochastic-methods-ghadimi-lan"></a>

```python
runs, Ks, avg, best = 20, np.array([125, 500, 2000, 8000]), [], []
for K in Ks:
    eta = 0.5 / np.sqrt(K)                        # the theorem's eta ~ 1/sqrt(K)
    X = np.zeros((runs, d_nc))                    # one row per independent run
    total, low = np.zeros(runs), np.full(runs, np.inf)
    for k in range(K):
        g2 = (full_grad(X, A_nc, y_nc)**2).sum(axis=1)   # |grad f(x_k)|^2
        total, low = total + g2, np.minimum(low, g2)
        i = rng.integers(0, n_nc, size=runs)             # one example per run
        t = np.tanh((X * A_nc[i]).sum(axis=1))
        X -= eta * (2 * (t - y_nc[i]) * (1 - t**2))[:, None] * A_nc[i]
    avg.append(total.mean() / K), best.append(low.mean())

def slope(v):
    return np.polyfit(np.log(Ks), np.log(v), 1)[0]

for name, v in [('random iterate', avg), ('best iterate', best)]:
    print(f'{name:15s}' + ' '.join(f'{u:.1e}' for u in v) + f'   slope {slope(v):.2f}')
d2l.plot(Ks, [avg, avg[0] * (Ks / Ks[0])**-0.5], 'budget K', 'E |grad f(x_R)|^2',
         xscale='log', yscale='log', legend=['random iterate', 'slope -1/2'])
```

Over a $64$-fold increase in budget, the random-iterate metric drops by a
factor of about $12$ (typically between $9$ and $16$ across runs), corresponding
to a log--log slope near $-0.6$. That is slightly steeper than the theorem's
$-1/2$ upper bound, as expected. The best iterate falls much faster—with a
slope around $-1$ or steeper—but as noted above, an algorithm that sees only
noisy gradients has no way to identify it.

### Variance Reduction <a id="sec_mdl-variance-reduction" name="sec_mdl-variance-reduction"></a>

#### Control Variates <a id="control-variates" name="control-variates"></a>

Decaying the step size eliminates the noise floor by shrinking $\eta$, but only
by slowing progress to an algebraic rate. When the objective is a *finite* sum
over $n$ examples, there is a second option: eliminate the gradient noise
itself. At the minimizer $\mathbf{x}^\star$, the full gradient vanishes, yet
the individual example gradients $\nabla f_i(\mathbf{x}^\star)$ generally do
not—and those nonzero component gradients are the noise that a constant step
size keeps injecting.

One important regime needs no remedy at all. If a model interpolates the
training set (fitting every single example with zero loss), then every
$\nabla f_i(\mathbf{x}^\star)$ vanishes at the minimizer, and constant-step
SGD on a strongly convex objective converges linearly with no noise floor
(exercise [Interpolation and linear convergence](#ex_mdl-stochastic-gradient-methods-interpolation)). Large
neural networks often interpolate their training sets, which helps explain why
constant-step SGD performs much better on them than the additive-noise floor
predicts.

When the component gradients do not vanish at $\mathbf{x}^\star$, we must
cancel their variance directly. A standard Monte Carlo trick does this: from
the noisy estimator $\nabla f_i(\mathbf{x})$, subtract a correlated random
variable whose exact mean we know, and add that mean back. Such a correction
is called a **control variate**; we meet it again in the baseline of policy
gradients ([Section 14.8](20_chapter_reinforcement-learning.md#sec_baselines)). On a finite sum, a natural control
variate is the gradient $\nabla f_i(\tilde{\mathbf{x}})$ of the same example
evaluated at a saved snapshot $\tilde{\mathbf{x}}$, whose average over all $i$
is the full gradient $\nabla f(\tilde{\mathbf{x}})$, computed once per pass
over the dataset. This yields the **SVRG** (stochastic variance-reduced
gradient) estimator (Johnson & Zhang, 2013),

$$
\tilde{\mathbf{g}}_i(\mathbf{x})
= \nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}}).
$$

<p align="right">(35.4.11)</p>

<a id="eq_mdl-opt-svrg" name="eq_mdl-opt-svrg"></a>

In words, SVRG starts from the exact full gradient at the snapshot and adjusts
it by how much a single example's gradient has changed between
$\tilde{\mathbf{x}}$ and $\mathbf{x}$. For a uniformly drawn index $i$, the
estimator remains unbiased,

$$
\mathbb{E}_i\big[\tilde{\mathbf{g}}_i(\mathbf{x})\big]
= \nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})
= \nabla f(\mathbf{x}),
$$

while its variance shrinks to zero as the iterate and snapshot converge.

**Proposition (SVRG variance is bounded by the distance to the snapshot).**
*If each component $f_i$ has an $L_i$-Lipschitz gradient and
$L_{\max} = \max_i L_i$, then for a uniformly drawn index $i$,*

$$
\mathbb{E}_i\big\|\tilde{\mathbf{g}}_i(\mathbf{x}) - \nabla f(\mathbf{x})\big\|^2
\;\le\; \mathbb{E}_i\big\|\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})\big\|^2
\;\le\; L_{\max}^2\, \|\mathbf{x} - \tilde{\mathbf{x}}\|^2 .
$$

<p align="right">(35.4.12)</p>

<a id="eq_mdl-opt-svrg-variance" name="eq_mdl-opt-svrg-variance"></a>

**Proof.** The left-hand side is the variance of the random vector
$\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})$, whose mean is
$\nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}})$. Because the variance of
any random vector is at most its second moment, the first inequality follows
immediately. Applying the $L_i$-Lipschitz bound to each term of the second
moment gives the second inequality. $\blacksquare$

Because the noise power is bounded by a multiple of
$\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$, it vanishes automatically as both
$\mathbf{x}$ and $\tilde{\mathbf{x}}$ approach $\mathbf{x}^\star$, removing
the noise floor even for a constant step size. Intuitively, evaluating the same
example at two nearby points produces gradients that share nearly identical
noise; taking their difference cancels that shared noise while retaining the
small genuine change in the gradient.

#### SVRG and SAGA <a id="svrg-and-saga" name="svrg-and-saga"></a>

To keep the bound [Eq. 35.4.12](#eq_mdl-opt-svrg-variance) shrinking, the snapshot
must periodically catch up to the iterate; yet recomputing a full gradient at
every step would defeat the purpose of stochastic optimization. SVRG resolves
this by running in epochs. At the beginning of each epoch, it saves the current
iterate as the snapshot $\tilde{\mathbf{x}}$ and computes its full gradient
$\nabla f(\tilde{\mathbf{x}})$. It then performs $m$ inner updates
$\mathbf{x} \leftarrow \mathbf{x} - \eta\, \tilde{\mathbf{g}}_i(\mathbf{x})$
with fresh random indices, and sets the final inner iterate as the next
snapshot. One epoch therefore costs $n + 2m$ example-gradient evaluations.
Johnson & Zhang (2013) (Theorem 1) prove that if every $f_i$ is convex
with an $L_{\max}$-Lipschitz gradient, $f$ is $\mu$-strongly convex,
$\eta < 1/(4L_{\max})$, and $m$ is large enough that the per-epoch contraction
factor falls below one, then the expected suboptimality
$\mathbb{E}[f(\tilde{\mathbf{x}})] - f^\star$ decays geometrically with the
number of epochs. (The theorem selects a random inner iterate as the next
snapshot; our implementation uses the last iterate, which behaves similarly in
practice.)

We test SVRG on ridge regression, a strongly convex finite sum with
$f_i(\mathbf{x}) = \tfrac12(\mathbf{a}_i^\top\mathbf{x} - y_i)^2 + \tfrac{0.1}{2}\|\mathbf{x}\|^2$,
$n = 300$ examples, and $d = 12$ parameters. Its exact minimizer solves the
normal equations, and each component gradient is $L_i$-Lipschitz with
$L_i = \|\mathbf{a}_i\|^2 + 0.1$. The cell below generates the data, defines
the component and full gradients, and prints $L_{\max}$ along with the
theoretical step-size ceiling $1/(4L_{\max})$.

<a id="mdl-stochastic-gradient-methods-svrg-and-saga-1" name="mdl-stochastic-gradient-methods-svrg-and-saga-1"></a>

```python
n_r, d_r, reg_r = 300, 12, 0.1                    # ridge regression, a finite sum
A_r = rng.standard_normal((n_r, d_r))
y_r = A_r @ rng.standard_normal(d_r) + 0.5 * rng.standard_normal(n_r)
H_r = A_r.T @ A_r / n_r + reg_r * np.eye(d_r)     # Hessian of f
x_star_r = np.linalg.solve(H_r, A_r.T @ y_r / n_r)

def component_grad(x, i, A, y, reg):
    """Gradient of f_i(x) = (a_i^T x - y_i)^2 / 2 + reg |x|^2 / 2 (i: index or array)."""
    return A[i] * (A[i] @ x - y[i])[..., None] + reg * x

def full_grad_sum(x, A, y, reg):
    """Gradient of the finite sum f = mean_i f_i."""
    return A.T @ (A @ x - y) / len(y) + reg * x

def objective(x, A, y, reg):
    """The ridge objective f(x)."""
    return 0.5 * np.mean((A @ x - y)**2) + 0.5 * reg * x @ x

L_max = (A_r**2).sum(axis=1).max() + reg_r       # largest per-example smoothness
print(f'L_max = {L_max:.0f}, 1 / (4 L_max) = {1 / (4 * L_max):.4f}')
```

Across random draws of the data, $L_{\max}$ is typically between $25$ and $40$,
putting the theorem's step-size ceiling $1/(4L_{\max})$ between roughly $0.006$
and $0.01$.

Next, we compare SVRG ($m = n$) against single-example SGD at the same constant
step size $\eta = 0.02$ (more than twice the theorem's bound) for $12$ epochs
costing $3n$ example-gradient evaluations each. We also test our earlier
quadratic-floor formula on SGD: its steady-state loss gap should equal the sum
of $\eta\sigma_i^2/(2(2 - \eta\lambda_i))$ over the eigenvectors of the
Hessian, where $\sigma_i^2$ is the variance of the example gradients at
$\mathbf{x}^\star$ along eigenvector $i$.

<a id="mdl-adaptive-svrg" name="mdl-adaptive-svrg"></a>

```python
eta, epochs = 0.02, 12
f_star_r = objective(x_star_r, A_r, y_r, reg_r)
snap, gaps_svrg = np.zeros(d_r), []
for _ in range(epochs):                           # n + 2n example gradients per epoch
    g_snap = full_grad_sum(snap, A_r, y_r, reg_r)
    x = snap.copy()
    for i in rng.integers(0, n_r, size=n_r):
        x -= eta * (component_grad(x, i, A_r, y_r, reg_r)
                    - component_grad(snap, i, A_r, y_r, reg_r) + g_snap)
    snap = x
    gaps_svrg.append(objective(snap, A_r, y_r, reg_r) - f_star_r)
x, gaps_sgd = np.zeros(d_r), []
for _ in range(epochs):
    for i in rng.integers(0, n_r, size=3 * n_r):  # the same 3n budget per epoch
        x -= eta * component_grad(x, i, A_r, y_r, reg_r)
    gaps_sgd.append(objective(x, A_r, y_r, reg_r) - f_star_r)
G_r = component_grad(x_star_r, np.arange(n_r), A_r, y_r, reg_r)  # noise at x*
ev, Q = np.linalg.eigh(H_r)                       # Hessian eigenvalues, eigenvectors
s2 = ((G_r @ Q)**2).mean(axis=0)                  # noise variance per eigenvector
floor = (eta * s2 / (2 * (2 - eta * ev))).sum()   # the loss floors add
print(f'SGD: predicted floor {floor:.1e}, mean gap in epochs 4-12 '
      f'{np.mean(gaps_sgd[3:]):.1e}')
print('SVRG: gap after epochs 1, 4, 12: '
      + ', '.join(f'{gaps_svrg[e - 1]:.0e}' for e in (1, 4, 12)))
d2l.plot(np.arange(1, epochs + 1), [gaps_sgd, gaps_svrg], 'epoch (3n gradients)',
         'f(x) - f*', yscale='log', legend=['SGD', 'SVRG'])
```

SGD drops rapidly at first and then plateaus at a few times $10^{-2}$, right
where our floor formula predicts. Across runs, the measured plateau falls
between roughly $10\%$ below and $40\%$ above the prediction—slightly above
more often than below, because the formula evaluates gradient variance only at
$\mathbf{x}^\star$, whereas the example gradients spread slightly more away
from the minimizer. SVRG starts behind and finishes far ahead. After its first
epoch (which takes only $n$ inner steps anchored at the starting point), its gap
still exceeds SGD's. From epoch $2$ onward, however, it shrinks by roughly a
factor of eight per epoch (between five and thirteen across runs), reaching
$10^{-13}$ to $10^{-8}$ by epoch $12$. Notably, it achieves this linear
convergence at a step size more than twice the theorem's limit, showing that
the theoretical step condition is sufficient rather than necessary. Keep in
mind the three assumptions behind this win: a finite sum, multiple passes over
it, and strong convexity for the linear rate. On streaming data, where each
example is seen only once, there is no finite sum to snapshot.

**SAGA** (Defazio et al., 2014) avoids periodic full passes
altogether by replacing the snapshot with a table
$\mathbf{t}_1, \ldots, \mathbf{t}_n$ storing the most recent gradient evaluated
for each example. At each step it forms the estimator
$\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n\sum_j \mathbf{t}_j$ and then
overwrites $\mathbf{t}_i$ with $\nabla f_i(\mathbf{x})$. SAGA computes only one
new example gradient per step, at the price of storing $n \times d$ numbers (or
just one scalar per example for generalized linear models; see exercise
[SVRG inner loop and SAGA](#ex_mdl-adaptive-stochastic-methods-svrg-inner-loop)).

On deep neural networks, unfortunately, neither SVRG nor SAGA has delivered
consistent gains: the control variate quickly goes stale when the loss
landscape shifts rapidly or when data augmentation perturbs each example on
every pass. Meanwhile, a second limitation has been with us since the
ill-conditioned valley: every method in this section applies a single global
step size to all coordinates, forcing the stiffest direction of our running
example to cap $\eta$ at $2/1000$. In the next section, we remove that
bottleneck by letting each coordinate adapt its own step size from the
gradients it has observed.

### Summary <a id="summary-4" name="summary-4"></a>

A minibatch gradient of size $b$ is an unbiased estimator of $\nabla f$ whose
noise power is $\operatorname{tr}\boldsymbol{\Sigma}/b$. On a quadratic, a
fixed step size $\eta$ drives the second moment of each coordinate
geometrically at rate $(1 - \eta\lambda)^2$ onto the noise floor
$\eta\sigma^2/(\lambda(2 - \eta\lambda))$, and the per-coordinate loss floors
$\eta\sigma^2/(2(2 - \eta\lambda))$ add up across dimensions. Because the floor
grows linearly with $\eta$ while the transient shrinks faster at larger $\eta$,
no constant step reaches the minimizer, and every technique in this section
manages that trade-off. A Robbins--Monro schedule removes the floor, with
$\eta_k = c/k$ achieving $O(1/k)$ only when $c > 1/(2\mu)$. Over a fixed budget
of $K$ steps, a constant step $\eta \propto 1/\sqrt{K}$ guarantees
$DG/\sqrt{K}$ for the averaged iterate on convex losses and
$O(\sigma\sqrt{L\Delta/K})$ for the expected squared gradient at a random
iterate on smooth nonconvex losses. Finally, on a finite sum, the SVRG control
variate stays unbiased with variance at most
$L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$, allowing a fixed step size
to converge linearly on strongly convex problems.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_mdl-gradient-based-optimization-use-eqref-eq-mdl" name="ex_mdl-gradient-based-optimization-use-eqref-eq-mdl"></a>[code] **Noise scale and critical batch size.** ● How much does one
   minibatch step lower the loss, and how does the gain depend on $b$? Write
   $\mathbf{g} = \nabla f(\mathbf{x})$ and $\mathbf{H} = \nabla^2 f(\mathbf{x})$,
   and approximate the loss after the step
   $\mathbf{x} - \eta\,\hat{\mathbf{g}}_b$ of [Eq. 35.4.1](#eq_mdl-opt-minibatch)
   by its second-order Taylor expansion at $\mathbf{x}$. The analysis follows
   McCandlish et al. (2018).
    1. Use the covariance $\boldsymbol{\Sigma}/b$ of $\hat{\mathbf{g}}_b$,
       established in the proof of [Eq. 35.4.2](#eq_mdl-opt-variance), to show that
       the expected loss after the step is minimized by
       $\eta_{\textrm{opt}}(b) = \eta_{\max} / (1 + B_{\textrm{noise}}/b)$,
       with expected improvement $\Delta_{\max} / (1 + B_{\textrm{noise}}/b)$,
       where

       $$
       \eta_{\max} = \frac{\|\mathbf{g}\|^2}{\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       \Delta_{\max} = \frac{\|\mathbf{g}\|^4}{2\,\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       B_{\textrm{noise}} = \frac{\operatorname{tr}(\mathbf{H} \boldsymbol{\Sigma})}{\mathbf{g}^\top \mathbf{H} \mathbf{g}}.
       $$

    1. The linear scaling rule of Goyal et al. (2017)
       multiplies $\eta$ by the same factor as $b$. For which
       batch sizes does this rule follow from $\eta_{\textrm{opt}}(b)$? What
       does a larger batch gain per step once $b \gg B_{\textrm{noise}}$?
    1. For $\mathbf{H}$ proportional to the identity, $B_{\textrm{noise}}$
       reduces to $B_{\textrm{simple}} = \operatorname{tr}\boldsymbol{\Sigma} / \|\mathbf{g}\|^2$,
       the gradient-noise scale $b_{\textrm{noise}}$ of the text. Compute
       $B_{\textrm{simple}}$ and $B_{\textrm{noise}}$ for the logistic-regression
       problem of this section at $\mathbf{x} = \mathbf{0}$ and after $5$, $10$,
       and $20$ full-gradient steps with $\eta = 0.5$, using `example_grads`
       and the Hessian
       $\mathbf{H}(\mathbf{x}) = \frac1n \sum_i s_i(1 - s_i)\,\mathbf{a}_i \mathbf{a}_i^\top + 0.1\,\mathbf{I}$
       with $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$. How does the
       noise scale change as the iterates approach the optimum? Treat
       $B_{\textrm{noise}}$ as the critical batch size that separates the two
       regimes of (b). How should the batch size change over a training run?

1. <a id="ex_mdl-gradient-based-optimization-one-over-k-constant" name="ex_mdl-gradient-based-optimization-one-over-k-constant"></a>[code] **The constant in a $1/k$ schedule.** ●● The text found the
   constant $A$ of [Eq. 35.4.6](#eq_mdl-opt-one-over-k-constant) to leading order.
   This exercise makes it rigorous and carries it to the running example.
    1. Let $t = k + k_0$ and suppose
       $u_{k+1} \le (1 - a/t)\, u_k + q/t^2$ for all $k \ge 0$, with $a > 1$,
       $q > 0$, $u_k \ge 0$ and $k_0 \ge a$. Prove by induction that
       $u_k \le \nu/(k + k_0)$ with $\nu = \max\{q/(a - 1),\ k_0 u_0\}$.
       (Hint: $1 - a/t \ge 0$, and $1/t - 1/t^2 \le 1/(t + 1)$.)
    1. Apply the lemma to the recursion
       $e_{k+1} = (1 - c\mu/t)^2 e_k + c^2\sigma^2/t^2$. Show that
       $(1 - c\mu/t)^2 \le 1 - (2c\mu - (c\mu)^2/k_0)/t$ for $t \ge k_0$, so
       that any $2c\mu > 1$ gives $e_k = O(1/k)$ once $k_0$ is large enough.
       Identify $a$ and $q$, and show that $q/(a - 1) \to A$ as $k_0 \to \infty$.
    1. For $2c\mu < 1$, show $e_k = \Theta(k^{-2c\mu})$ from the product
       $\prod_{j<k}(1 - c\mu/(j + k_0))^2$ and the unrolled noise sum.
    1. Iterate the recursion with $\mu = \sigma = 1$, $k_0 = 10$ and $e_0 = 1$
       up to $k = 10^6$ for $c \in \{0.1, 0.25, 0.5, 1, 2\}$. Report the
       log–log slope between $k = 10^5$ and $10^6$ and the value of $k\, e_k$
       at $10^6$. Which costs more, a constant twice the minimizer of $A$ or
       half of it?
    1. On the running example $\tfrac12(x_1^2 + 1000\,x_2^2)$ with unit
       noise per coordinate, stability at the first step forces
       $c/k_0 < 2/1000$. Take $c = 1/\mu = 1$, $k_0 = 1000$,
       $\mathbf{x}_0 = (1, 1)$ and $K = 10^4$. Compute the expected loss by the
       two-coordinate recursion (it is about $4.2 \times 10^{-3}$) and compare
       it with the constant step $\eta = 10^{-3}$ ($7.5 \times 10^{-4}$) and with
       cosine decay from the same $\eta_0$ ($1.0 \times 10^{-4}$). Which
       coordinate does the $1/k$ decay starve, and why does the condition
       number reappear in $k_0$?

1. <a id="ex_mdl-adaptive-stochastic-methods-svrg-inner-loop" name="ex_mdl-adaptive-stochastic-methods-svrg-inner-loop"></a>[code] **SVRG inner loop and SAGA.** Use the ridge data and the functions
   `component_grad`, `full_grad_sum` and `objective` of this section with a
   budget of $36n = 10{,}800$ example-gradient evaluations, the budget behind
   the $12$ reported epochs of the SVRG cell. Measure each run by the number
   of evaluations it needs to bring the gap below $10^{-10}$, checking once per
   epoch.
    1. Let the inner loop run $m$ steps, so that one epoch costs $n + 2m$
       evaluations, and vary $m \in \{10, 30, 75, 300, 1200\}$ at
       $\eta \in \{0.01, 0.02\}$. Which $m$ is best at each step size?
       Explain the trade-off between amortizing the snapshot gradient and
       letting the control variate go stale, and why the best $m$ moves
       with $\eta$.
    1. Implement SAGA: keep a table with the most recent gradient of every
       example, filled at $\mathbf{x}_0$ for $n$ evaluations, and use
       $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n \sum_j \mathbf{t}_j$
       as the estimator, where $\mathbf{t}_i$ is the table entry of example
       $i$. Compare SAGA with the best SVRG run at both step sizes. How many
       numbers does the table hold for this problem, and how many would
       suffice if you stored only the scalar $\mathbf{a}_i^\top\mathbf{x} - y_i$
       per example?

1. <a id="ex_mdl-stochastic-gradient-methods-biased-estimators" name="ex_mdl-stochastic-gradient-methods-biased-estimators"></a>**Biased gradient estimators.** ● Keep the variance bound of
   [Eq. 35.4.8](#eq_mdl-opt-sgd-oracle), now measured around the conditional mean,
   but replace unbiasedness by
   $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k$
   with $\|\boldsymbol{\delta}_k\| \le \delta$.
    1. Redo the proof of [Eq. 35.4.9](#eq_mdl-opt-ghadimi-lan) for
       $\eta \le 1/L$ and show

       $$\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right] \;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2 + \delta^2.$$

       Use $L\eta \le 1$ on the term
       $\tfrac{L\eta^2}{2}\|\nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k\|^2$
       before expanding it.
    1. Show that the term $\delta^2$ cannot be removed: give a
       one-dimensional $f$ and a constant bias for which SGD with $\sigma = 0$
       converges to a point where $|f'|^2 = \delta^2$.
    1. A single minibatch drawn uniformly without replacement is still an
       unbiased estimator of the full gradient. Which of the following
       estimators are biased in this sense: the example gradient
       at a step of random reshuffling ([Section 9.2](15_chapter_optimization.md#sec_sgd)), which visits
       every example once per epoch in a fresh random order; a stochastic
       gradient clipped to a fixed maximum norm; the gradient evaluated at the
       iterate of $\tau$ steps earlier, as in asynchronous training?

1. <a id="ex_mdl-stochastic-gradient-methods-iterate-averaging" name="ex_mdl-stochastic-gradient-methods-iterate-averaging"></a>[code] **Iterate averaging.** ● Polyak & Juditsky (1992) showed that
   averaging the iterates of a slowly decaying or constant-step run reaches
   the best possible constant. Consider the scalar model with a constant step
   $\eta \in (0, 2/\lambda)$, started in its stationary distribution.
    1. Show that $\textrm{Cov}(x_j, x_k) = V\rho^{|j - k|}$.
    1. Show that the average $\bar{x}_K = \frac1K \sum_{k<K} x_k$ has
       $\mathbb{E}[\bar{x}_K^2] = \frac{V}{K}\cdot\frac{1 + \rho}{1 - \rho} - O(K^{-2})$,
       and that $V(1 + \rho)/(1 - \rho) = \sigma^2/\lambda^2$ for every such
       $\eta$: to leading order the averaged iterate does not depend on the
       step.
    1. Check by simulation with $K = 2000$ and $4{,}000$ runs at $\eta = 0.3$ and
       $\eta = 0.1$, with $\lambda = \sigma = 1$. You should find
       $\mathbb{E}[\bar{x}_K^2] \approx 5 \times 10^{-4}$ in both cases, against
       last-iterate floors of $0.18$ and $0.053$.
    1. Started at $x_0 = 3$ instead, the average remembers the transient. Show
       that its contribution to $\mathbb{E}[\bar{x}_K^2]$ is about
       $(x_0/(\eta\lambda K))^2$, and decide when averaging only the second half
       of the run is better.
    1. Compare with the best $1/k$ schedule, whose constant is
       $A = \sigma^2/\mu^2$. What does each of the two routes to the rate
       $\sigma^2/(\mu^2 K)$ require?

1. <a id="ex_mdl-stochastic-gradient-methods-interpolation" name="ex_mdl-stochastic-gradient-methods-interpolation"></a>[code] **Interpolation and linear convergence.** ●● Suppose each $f_i$ is
   convex with an $L_i$-Lipschitz gradient, $f$ is $\mu$-strongly convex, and
   every $f_i$ is minimized at the same point $\mathbf{x}^\star$, as when a
   model fits every training example exactly. The analysis follows
   Vaswani et al. (2019).
    1. Show that $\mathbb{E}_i\|\nabla f_i(\mathbf{x})\|^2 \le 2L_{\max}(f(\mathbf{x}) - f^\star)$.
       (Hint: a convex $L$-smooth $h$ minimized at $\mathbf{x}^\star$ satisfies
       $\|\nabla h(\mathbf{x})\|^2 \le 2L(h(\mathbf{x}) - h(\mathbf{x}^\star))$.)
    1. Deduce that single-example SGD with a constant $\eta \le 1/L_{\max}$
       satisfies
       $\mathbb{E}\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2 \le (1 - \eta\mu)\,\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$:
       linear convergence with no floor. What is
       $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ in this case?
    1. Check it on least squares with $n = 50$ examples and $d = 100$
       parameters, $\eta = 1/L_{\max}$ and $\mathbf{x}_0 = \mathbf{0}$. The
       iterates stay in the row space of $\mathbf{A}$, where $f$ is strongly
       convex, so (b) applies there. Show that the gap falls linearly with
       consistent labels and also with labels corrupted by noise of standard
       deviation $0.5$, and explain why the noise does not matter here.
    1. Repeat with $n = 200$ and $d = 100$. Now the noisy labels bring the
       floor back. Why?

[Discussions](https://d2l.discourse.group/t/36859)

## Adaptive Methods <a id="sec_mdl-adaptive-stochastic-methods" name="sec_mdl-adaptive-stochastic-methods"></a>

The transformers in this book, like most large neural networks, are trained
with Adam or its variant AdamW ([Decoupled Weight Decay (AdamW)](15_chapter_optimization.md#sec_adamw)) rather than with plain
stochastic gradient descent. A primary reason is the step size. The methods of
[Section 35.4](#sec_mdl-stochastic-gradient-methods) apply a single step size to every
coordinate, adjusting it only over time. Yet a modern network has $10^7$ to
$10^{11}$ parameters whose curvatures differ by orders of magnitude and are
unknown in advance. When all coordinates share one step size, the steepest
direction caps the step and the flat directions barely move. This section asks
how an optimizer can choose a separate step size for each coordinate from the
gradients alone—and where that strategy breaks down.

Our running example illustrates how much is at stake. Consider the narrow
valley $f(\mathbf{x}) = \tfrac12\bigl(x_1^2 + 1000\, x_2^2\bigr)$ starting at
$(1, 1)$. Gradient descent with the optimal single step size,
$\eta = 2/1001$, needs 6,160 steps to drive $f$ below $10^{-8}$, because a
step small enough to keep $x_2$ stable is a thousand times too small for
$x_1$. The heavy-ball method of [Section 35.1](#sec_mdl-gradient-based-optimization),
which adds a fraction of the previous step to each new one, cuts that to 296
steps. (Both counts are a little below the $6{,}908$ and $315$ steps quoted
there, because that section stopped on the distance to the minimizer and this
one stops on the value of $f$.) An optimizer that gives each coordinate its own step size, estimated
purely from the gradients it has observed, needs only a few dozen. Even more
striking is what that count does not depend on: make the valley a hundred
times narrower still, and the iteration count grows by just six steps.

Headline counts like these are easy to produce and easy to misread, so much of
this section is devoted to making the comparison fair. We will run heavy ball
at its theoretically optimal settings, give Adam a simple sweep of step sizes,
and also rotate the valley by $45^\circ$. Under that fairer test, Adam's
advantage looks quite different from what the first count suggests.

The underlying mechanism is simple: divide each coordinate's step by the root
mean square of its past gradients, as AdaGrad, RMSProp, and Adam do. We first
prove that this normalization makes Adam blind to the scale of each
coordinate, and then follow that symmetry to the boundaries where it breaks: a
rotation of the valley, a periodic sequence of convex losses, weight decay,
the opening steps of training, and the matrix structure of a layer. Two
results carry the most weight: the scale-invariance proposition and the
fixed-point analysis of AdamW. The regret bounds for AdaGrad and the
structured preconditioners at the end can be skipped on a first reading.
Throughout, $t$ indexes optimizer steps, $h_i$ denotes the curvature of
coordinate $i$, and $\lambda$ is the weight-decay coefficient.

<a id="adaptive-stochastic-methods-imports" name="adaptive-stochastic-methods-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Per-Coordinate Step Sizes <a id="subsec_mdl-per-coordinate" name="subsec_mdl-per-coordinate"></a>

#### A Diagonal Quadratic <a id="a-diagonal-quadratic" name="a-diagonal-quadratic"></a>

Gradient descent on a quadratic requires a number of steps proportional to
the condition number $\kappa = h_{\max}/h_{\min}$, because its single step
size must stay below $2/h_{\max}$
([Section 35.1](#sec_mdl-gradient-based-optimization)). The simplest setting where
a remedy becomes visible is the two-variable diagonal quadratic,

$$
f(\mathbf{x}) = \tfrac12\bigl(h_1 x_1^2 + h_2 x_2^2\bigr),
\qquad
\frac{\partial f}{\partial x_i} = h_i x_i .
$$

Because each partial derivative depends only on its own coordinate, nothing
forces the two coordinates to share a step size. With a separate step
$\eta_i$ for each coordinate, $x_i$ updates to
$x_i - \eta_i h_i x_i = (1 - \eta_i h_i)\, x_i$, and choosing
$\eta_i = 1/h_i$ sends every coordinate to zero in a single step. For
$h = (1, 1000)$, the ideal steps are $1$ and $10^{-3}$. This is Newton's
method for a diagonal Hessian, and the condition number vanishes from the
iteration count.

Two obstacles stand between this ideal and a practical optimizer: the
curvatures $h_i$ are unknown and shift over the course of training, and the
gradients we observe are noisy minibatch estimates. We must therefore infer
each coordinate's step size from the gradients alone, using gradient
magnitude as a proxy. On the diagonal quadratic, the gradient entry
$g_i = h_i x_i$ has magnitude $h_i |x_i|$. Whenever coordinates are of
comparable size, a coordinate with large gradients also has high curvature,
so dividing by its gradient magnitude effectively divides by its curvature.
When coordinates differ sharply in scale, however, $g_i/|g_i|$ still has
unit magnitude: normalization fixes the distance traveled per step at $\eta$,
rather than taking the true Newton step $x_i$.

#### AdaGrad <a id="adagrad" name="adagrad"></a>

Varying curvature is one reason to give each coordinate its own step size. A
second, independent reason is that coordinates are updated at very different
frequencies. A global decaying step size such as $\eta/\sqrt{t}$—the
classical choice in online and nonsmooth convex optimization—treats every
coordinate identically. Suppose coordinate 1 receives a gradient of $\pm 1$
at every step while coordinate 2 receives one only once every $10^4$ steps,
as happens for a rare word's weight in a bag-of-words model. By $t = 10^4$,
a global schedule reduces both step sizes to $\eta/100$, so the single piece
of evidence about the rare coordinate moves it by only a hundredth of
$\eta$. If instead each coordinate accumulates its own squared gradients,
the running sums are $10^4$ and $1$, and dividing $\eta$ by their square
roots gives the busy coordinate $\eta/100$ while leaving the rare coordinate
at $\eta$.

This is **AdaGrad** (Duchi et al., 2011). Write
$\mathbf{g}_t \odot \mathbf{g}_t$ for the vector of squared gradient entries
(abbreviated as $\mathbf{g}_t^2$ from here on), with square roots and
divisions of vectors likewise applied elementwise. AdaGrad maintains the
running sum $\mathbf{s}_t$ of squared gradients and divides the step by its
square root:

$$
\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t \odot \mathbf{g}_t,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{s}_t} + \epsilon}\, \mathbf{g}_t,
$$

<p align="right">(35.5.1)</p>

<a id="eq_mdl-opt-adagrad" name="eq_mdl-opt-adagrad"></a>

starting from $\mathbf{s}_0 = \mathbf{0}$, where a small constant $\epsilon$
prevents division by zero ([Section 9.5](15_chapter_optimization.md#sec_adam) in the main text places
$\epsilon$ inside the square root, which makes no qualitative difference
here). Each coordinate's step size now decays according to its own gradient
history rather than the global step count.

*The metric view.* Steepest descent depends on how we measure step length.
Under the weighted norm
$\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$
for a positive definite matrix $\mathbf{P}$, the steepest descent direction
is $-\mathbf{P}^{-1}\nabla f$ (Exercise
[Preconditioned descent directions](#ex_mdl-gradient-based-optimization-show-that-is-de) of
[Section 35.1](#sec_mdl-gradient-based-optimization)). AdaGrad is steepest descent in
the diagonal metric $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$:
moving along coordinate $i$ is penalized in proportion to the accumulated
evidence $\sqrt{\sum_{\tau \le t} g_{\tau,i}^2}$ that its gradient has been
large. A matrix such as $\mathbf{P}_t$ that rescales the gradient before
taking a step is called a **preconditioner**. Whereas Newton's method uses
the true curvature $\mathrm{diag}(h_i)$, AdaGrad substitutes the gradient
history (Exercise
[AdaGrad from the metric view](#ex_mdl-adaptive-stochastic-methods-adagrad-metric-view)).

*The regret view.* AdaGrad was originally designed for **online convex
optimization**, in which convex losses $f_1, f_2, \ldots$ arrive one at a
time and the learner must choose $\mathbf{x}_t$ before seeing $f_t$.
Performance over $T$ rounds is measured by the **regret**,
$\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$:
the cumulative excess loss relative to the best fixed point chosen in
hindsight. An algorithm learns in this framework when its average regret
(regret divided by $T$) tends to zero.

On a convex set of Euclidean diameter $D_2$ with bounded gradients
$\|\mathbf{g}_t\| \le G$, online gradient descent with a tuned global step
size achieves regret of order $D_2 G \sqrt{T}$
(proved in Exercise [Regret of online gradient descent](#ex_mdl-adaptive-stochastic-methods-regret-ogd)).
AdaGrad, by contrast, achieves regret of order (Duchi et al., 2011)

$$
D_\infty \sum_{i=1}^{d} \sqrt{\textstyle\sum_{t=1}^{T} g_{t,i}^2} ,
$$

where $D_\infty$ is the diameter of the set in the $\ell_\infty$ norm. Each
of the $d$ coordinates pays only for its own gradient history rather than
for the worst-case gradient norm across all coordinates.

On the box $[-1, 1]^d$, we have $D_2 = \sqrt{d}\, D_\infty$. When gradient
mass concentrates on a small subset of coordinates, AdaGrad's bound is up to
a factor of $\sqrt{d}$ smaller; when the mass is spread evenly across
coordinates, the two bounds match. For one-hot gradients that hit coordinate
$i$ with probability $p_i$, the expected ratio of the two bounds is at most
$\sum_i \sqrt{p_i}/\sqrt{d}$
(Exercise [Concentrated gradients and AdaGrad's bound](#ex_mdl-adaptive-stochastic-methods-concentrated-gradients)).
For uniform $p_i$ this ratio is $1.00$ even though every individual gradient
is sparse, whereas for word frequencies following Zipf's law with exponent
$1$ at $d = 10^4$ it drops to $0.63$. AdaGrad's advantage therefore comes from
the *concentration* of gradient mass on certain coordinates, not from
sparsity by itself.

The square root in [Eq. 35.5.1](#eq_mdl-opt-adagrad) is not arbitrary: it is the
exact exponent that balances the two competing terms in the regret proof
(Exercise [Regret of online gradient descent](#ex_mdl-adaptive-stochastic-methods-regret-ogd)c).

Outside online convex optimization, however, unbounded accumulation becomes
AdaGrad's main weakness. Under persistent gradient noise of variance
$\sigma^2$, the sum grows as $s_{t,i} \approx \sigma^2 t$, so the effective
step size shrinks as $\eta/(\sigma\sqrt{t})$. AdaGrad thus carries a
built-in decay schedule tied to the step count rather than to optimization
progress. That $1/\sqrt{t}$ rate is optimal for convex regret, but on long
nonconvex training runs it causes the step size to decay relentlessly whether
or not the loss is still improving, leaving almost no step size by the time
the optimizer reaches a late plateau.

#### RMSProp <a id="rmsprop" name="rmsprop"></a>

**RMSProp** (Tieleman & Hinton, 2012) fixes this decay by replacing the
all-time sum with an exponential moving average, keeping the scale estimate
responsive to recent gradients:

$$
\mathbf{v}_t = \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{v}_t} + \epsilon}\, \mathbf{g}_t .
$$

<p align="right">(35.5.2)</p>

<a id="eq_mdl-opt-rmsprop" name="eq_mdl-opt-rmsprop"></a>

Unrolling the recursion shows that $\mathbf{v}_t$ assigns the squared
gradient from $k$ steps ago the weight $(1 - \beta_2)\beta_2^k$, so old
gradients halve in weight roughly every $\log 2/(1 - \beta_2)$ steps—every
7 steps at RMSProp's customary $\beta_2 = 0.9$, and every 693 steps at
$\beta_2 = 0.999$. Step sizes no longer vanish by construction. The
trade-off is that any single large gradient is forgotten on that same
timescale, a vulnerability we will exploit in a counterexample below.

#### Adam and Its Bias Correction <a id="adam-and-its-bias-correction" name="adam-and-its-bias-correction"></a>

**Adam** (Kingma & Ba, 2014) combines RMSProp's second-moment estimate
with an exponential moving average of the gradient itself, and corrects both
averages for their initialization at zero. In the notation of [Section 9.5](15_chapter_optimization.md#sec_adam),
the update reads

$$
\begin{aligned}
\mathbf{m}_t &= \beta_1\, \mathbf{m}_{t-1} + (1 - \beta_1)\, \mathbf{g}_t,
\qquad &
\hat{\mathbf{m}}_t &= \mathbf{m}_t / (1 - \beta_1^t), \\
\mathbf{v}_t &= \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad &
\hat{\mathbf{v}}_t &= \mathbf{v}_t / (1 - \beta_2^t), \\
\mathbf{x}_{t+1} &= \mathbf{x}_t - \eta\; \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon},
\end{aligned}
$$

<p align="right">(35.5.3)</p>

<a id="eq_mdl-opt-adam" name="eq_mdl-opt-adam"></a>

with $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$ and the standard defaults
$\beta_1 = 0.9$, $\beta_2 = 0.999$, and $\epsilon = 10^{-8}$. The first
moment $\mathbf{m}_t$ is the heavy-ball velocity of
[Momentum and Acceleration](#subsec_mdl-momentum-acceleration) scaled by $1 - \beta_1$, which
turns a running sum into a weighted average and smooths the minibatch noise
that plain RMSProp steps along directly.

Dividing by $1 - \beta_2^t$ compensates for starting from
$\mathbf{v}_0 = \mathbf{0}$. Unrolling the recursion gives
$\mathbf{v}_t = (1 - \beta_2) \sum_{\tau \le t} \beta_2^{\,t-\tau}\, \mathbf{g}_\tau^2$.
If the squared-gradient scale is stationary, with
$\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$ for every $\tau$,
summing the geometric series yields

$$
\mathbb{E}[\mathbf{v}_t]
= (1 - \beta_2)\, \overline{\mathbf{g}^2} \sum_{\tau=1}^{t} \beta_2^{\,t-\tau}
= \left(1 - \beta_2^t\right) \overline{\mathbf{g}^2} .
$$

<p align="right">(35.5.4)</p>

<a id="eq_mdl-opt-bias-correction" name="eq_mdl-opt-bias-correction"></a>

Thus $\hat{\mathbf{v}}_t$ is an unbiased estimate of $\overline{\mathbf{g}^2}$
at every step $t$ under stationarity, and the same calculation with $\beta_1$
shows that $\hat{\mathbf{m}}_t$ is unbiased for the mean gradient.

Without this correction, the initialization deficit is both large and
long-lived: at the default $\beta_2 = 0.999$, $\mathbf{v}_{10}$ captures
only about $1\%$ of its stationary target, and even at $t = 1000$ it has
reached just $63\%$ ([Section 9.5](15_chapter_optimization.md#sec_adam)). More striking is how the error
evolves over time. Dropping both bias corrections mis-scales the update
$\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ by the factor
$(1 - \beta_1^t)/\sqrt{1 - \beta_2^t}$, which starts at $3.16$ at $t = 1$
and, perhaps surprisingly, climbs to a peak of $6.6$ at $t = 12$. The
first-moment average fills in roughly ten steps, whereas the second-moment
average needs about a thousand. [Figure: Bias correction in Adam](#fig_mdl-opt-bias-correction) plots
both the deficit and the resulting step inflation.

![Bias correction in Adam. Left: starting from zero, the running average $\mathbf{v}_t$ captures only the fraction $1-\beta_2^t$ of the squared-gradient scale ($63\%$ at $t=1000$ for $\beta_2=0.999$); dividing by $1-\beta_2^t$ restores the full scale at every step. Right: without bias correction, the update $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ is inflated by $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$, starting at $3.16$ at $t=1$, peaking at $6.6$ at $t=12$ as the numerator fills in ten steps while the denominator takes a thousand, and returning to $1$ only on the $1/(1-\beta_2)$ timescale. Uncorrected Adam thus takes its largest steps when its preconditioner rests on the fewest gradients.](img/mdl-opt-bias-correction.svg)

<a id="fig_mdl-opt-bias-correction" name="fig_mdl-opt-bias-correction"></a>

Even an unbiased $\hat{\mathbf{v}}_t$ does not make the step size itself
unbiased. Because Adam divides by $\sqrt{\hat{\mathbf{v}}_t}$ rather than
$\hat{\mathbf{v}}_t$, concavity of the square root biases the denominator
downward: by Jensen's inequality,
$\mathbb{E}\sqrt{\hat{v}_t} < \sqrt{\mathbb{E}[\hat{v}_t]}$ unless
$\hat{v}_t$ is constant. The first step is the extreme case. At $t = 1$,
$\hat{m}_1 = g_1$ and $\sqrt{\hat{v}_1} = |g_1|$, so the ratio is
$\mathrm{sign}(g_1)$ and the step has magnitude $\eta$ in every coordinate,
whatever the gradient, rather than $\eta\,|g_1|/\sigma$ for a gradient of
scale $\sigma$. We examine how much this matters in
[Warmup](#subsec_mdl-schedules-warmup).

#### Scale Invariance <a id="scale-invariance" name="scale-invariance"></a>

In our opening example, $h_2 = 1000\, h_1$, yet Adam crosses the valley as
if that thousandfold ratio did not exist. The reason is an exact symmetry of
the update, and it is the central result of this section.

**Proposition (Adam ignores the scale of each coordinate).** *Let
$\epsilon = 0$ and let $\mathbf{C} = \mathrm{diag}(c_1, \ldots, c_d)$ with
every $c_i > 0$. Suppose two problems have gradients related by
$\nabla \tilde{f}(\mathbf{x}) = \mathbf{C}\, \nabla f(\mathbf{x})$ at every
$\mathbf{x}$. Then Adam with the same $\beta_1$, $\beta_2$, step schedule,
and starting point produces identical iterates on both problems, as long as
the updates remain defined.*

In other words, the second problem is the first with coordinate $i$'s
gradient rescaled by a positive constant $c_i$. We denote its quantities
with a tilde.

**Proof.** We proceed by induction on $t$. Suppose the iterates agree up to
$\mathbf{x}_t$. Then $\tilde{\mathbf{g}}_\tau = \mathbf{C}\mathbf{g}_\tau$
for every $\tau \le t$. Because the recursions for $\mathbf{m}$ and
$\mathbf{v}$ are linear in $\mathbf{g}_\tau$ and $\mathbf{g}_\tau^2$, we
obtain $\tilde{m}_{t,i} = c_i m_{t,i}$ and $\tilde{v}_{t,i} = c_i^2 v_{t,i}$.
The bias-correction denominators are the same scalars in both problems, so
the corrected ratio $\hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$ of the second
problem is
$c_i \hat{m}_{t,i}/(c_i \sqrt{\hat{v}_{t,i}}) = \hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$.
The updates therefore coincide, giving $\tilde{\mathbf{x}}_{t+1} = \mathbf{x}_{t+1}$. $\blacksquare$

On the diagonal quadratic, $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$
is simply the gradient of the round bowl $\tfrac12\|\mathbf{x}\|^2$
multiplied by $\mathbf{C} = \mathrm{diag}(h)$. Consequently, Adam on the
$1000{:}1$ valley traces, step for step, the exact same trajectory as Adam
on the round bowl—and on the bowl, two coordinates started at equal values
remain equal forever. Each coordinate follows the same one-dimensional
iteration on $\tfrac12 x^2$,

$$
x_{t+1} = x_t \Bigl(1 - \frac{\eta}{\sqrt{\hat{v}_t}}\Bigr)
\qquad (\beta_1 = 0),
$$

where $\hat{v}_t$ averages the past squares $x_\tau^2$ for $\tau \le t$.
Because earlier iterates were larger, $\sqrt{\hat{v}_t}$ exceeds $|x_t|$
from the second step onward, so each update moves by less than $\eta$ and
contracts geometrically by the factor $1 - \eta/\sqrt{\hat{v}_t}$. At
$\eta = 0.1$, this factor tightens from $0.9$ at $t = 1$ to $0.67$ at
$t = 48$ as $\hat{v}_t$ catches up with the shrinking iterates. The iterates
themselves are completely independent of $h_2/h_1$. Only the stopping test
depends on the curvature ratio, because
$f(\mathbf{x}_t) = \tfrac12(h_1 + h_2)\, x_t^2$ weights the common iterate
by the curvatures. Making the valley far narrower should therefore add only
a handful of geometric contraction steps, never a factor of $\kappa$.

What the step count *does* depend on is the starting distance measured in
units of $\eta$, since the early steps have length roughly $\eta$ per
coordinate regardless of curvature. An experiment in the next subsection
checks both predictions directly.

In short, Adam measures every coordinate in units of its own gradient size,
making coordinate-wise scaling invisible to it. Three caveats bound this
invariance. First, $\epsilon > 0$ breaks the symmetry once a coordinate's
gradients shrink to the order of $\epsilon$. Second, the
proposition says nothing about a change of basis that mixes coordinates,
which we test next on the rotated valley. Third, Adam is not in general sign
descent: its update reduces to the **sign step**
$\eta\,\mathrm{sign}(\mathbf{g}_t)$ in only three special cases—at $t = 1$;
when $\beta_1 = \beta_2 = 0$ (Exercise
[Rotation sensitivity](#ex_mdl-adaptive-stochastic-methods-rotation-sensitivity)d); and, for
$\beta_1 = 0$, whenever each coordinate's gradient magnitude stays constant
over the memory of $\hat{\mathbf{v}}$.

### Coordinate Scaling and Its Limits <a id="coordinate-scaling-and-its-limits" name="coordinate-scaling-and-its-limits"></a>

#### Aligned and Rotated Valleys <a id="aligned-and-rotated-valleys" name="aligned-and-rotated-valleys"></a>

How much of gradient descent's 6,160 steps does coordinate scaling alone
eliminate, and does that gain survive when the valley is rotated? To
separate per-coordinate scaling from momentum, we compare four methods:
gradient descent at its optimal single step size; heavy ball at its optimal
step size and momentum; Adam with $\beta_1 = 0$, which only rescales; and
Adam with its default momentum $\beta_1 = 0.9$. To rotate the problem by an
angle $\theta$, we replace $\mathrm{diag}(h)$ with
$\mathbf{A}_\theta = \mathbf{R}_\theta\, \mathrm{diag}(h)\, \mathbf{R}_\theta^\top$,
where $\mathbf{R}_\theta$ is the $2 \times 2$ rotation matrix, and rotate
the starting point alongside it, $\mathbf{x}_0 = \mathbf{R}_\theta (1, 1)^\top$,
so that the initial point retains the same components along both curvature
axes. At $\theta = \pi/4$, this gives
$\mathbf{A} = \left(\begin{smallmatrix}500.5 & -499.5\\ -499.5 & 500.5\end{smallmatrix}\right)$.
The code below defines the valley, a loop that counts steps to reach the
target tolerance, and the three optimizer updates.

<a id="adaptive-stochastic-methods-adam-vs-gd" name="adaptive-stochastic-methods-adam-vs-gd"></a>

```python
h = np.array([1.0, 1000.0])                      # curvatures h_i, kappa = 1000

def rotated(theta):
    """A = R diag(h) R^T and the start R (1, 1): the valley turned by theta."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag(h) @ R.T, R @ np.ones(2)

def run(step, A, x0, K=40000, tol=1e-8):
    """First t with f(x_t) = x_t^T A x_t / 2 < tol, or None within K steps."""
    x, state = x0.copy(), {}
    for t in range(1, K + 1):
        x = step(x, A @ x, t, state)
        if 0.5 * x @ A @ x < tol:
            return t
    return None

def gd(eta):
    return lambda x, g, t, state: x - eta * g

def heavy_ball(eta, beta):
    def step(x, g, t, state):
        state['d'] = beta * state.get('d', 0.0) - eta * g    # velocity
        return x + state['d']
    return step

def adam(eta, beta1=0.9, beta2=0.999, eps=1e-8):
    def step(x, g, t, state):
        state['m'] = beta1 * state.get('m', 0.0) + (1 - beta1) * g
        state['v'] = beta2 * state.get('v', 0.0) + (1 - beta2) * g * g
        m_hat, v_hat = state['m'] / (1 - beta1**t), state['v'] / (1 - beta2**t)
        return x - eta * m_hat / (np.sqrt(v_hat) + eps)
    return step
```

Before reading the step counts, notice what information each method is
given. Gradient descent and heavy ball run at their theoretically optimal
settings, computed in closed form from the true curvatures $1$ and $1000$.
That is a generous handicap, since in practice nobody knows the extreme
curvatures of a neural network. Adam has no closed-form formula, so we give
it what a practitioner would use: a log-spaced sweep of seven step sizes
from $0.002$ to $2$ (spaced by factors of about three), reading each row at
its best entry. The grid deliberately skips $\eta = 1$: because Adam's first
step has length $\eta$ in every coordinate
([Warmup](#subsec_mdl-schedules-warmup)), starting at $(1, 1)$ with
$\eta = 1$ would land directly on the origin in one step. That would be a
coincidence of the starting point, not a fair measure of optimizer speed.

<a id="mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-1" name="mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-1"></a>

```python
mu, L = h.min(), h.max()
rho = (np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))
tuned = {'GD, eta = 2/(mu + L)': gd(2 / (mu + L)),
         'heavy ball, tuned': heavy_ball(4 / (np.sqrt(L) + np.sqrt(mu))**2,
                                         rho**2)}
valleys = {'aligned': rotated(0.0), 'rotated 45': rotated(np.pi / 4)}
print(f'{"steps to f < 1e-8":28s}{"aligned":>9s}{"rotated 45":>12s}')
for name, step in tuned.items():
    hits = [run(step, *problem) for problem in valleys.values()]
    print(f'{name:28s}{hits[0] or "never":>9}{hits[1] or "never":>12}')
etas = np.geomspace(0.002, 2.0, 7)              # step sizes for Adam
print(f'\n{"Adam, eta =":28s}' + ''.join(f'{eta:>7.2g}' for eta in etas))
for beta1 in (0.0, 0.9):
    for name, problem in valleys.items():
        hits = [run(adam(eta, beta1=beta1), *problem) for eta in etas]
        print(f'{f"beta1 = {beta1}, {name}":28s}'
              + ''.join(f'{k or "never":>7}' for k in hits))
```

Consider the aligned valley first. Per-coordinate scaling alone ($\beta_1 = 0$)
needs just 22 steps at its best step size, compared with 6,160 for gradient
descent and 296 for heavy ball—thirteen times fewer steps than a heavy-ball
method given both true curvatures, from an optimizer told neither. That row
also clarifies what tuning Adam actually adjusts. The iteration count scales
roughly as $1/\eta$, because the early steps have length about $\eta$ and
the total count mainly reflects the distance to the minimizer measured in
step lengths. At the two largest step sizes, however, scaling alone never
converges: the iterate overshoots the minimum and settles into a cycle that
bounces each coordinate between $+\eta/2$ and $-\eta/2$. Adam has thus
traded one unknown (the curvature) for another: the distance to the minimizer
in units of $\eta$.

Adding Adam's default momentum ($\beta_1 = 0.9$) brings the count to between
165 and 205 steps across the entire range of step sizes from $0.02$ to $2$.
Two features stand out. The first is robustness: a hundredfold change in
$\eta$ shifts the iteration count by only a quarter, and the two largest
step sizes that cycled forever without momentum now converge cleanly because
the momentum average damps the alternating signs. Heavy ball enjoys no such
margin: its optimal step size sits within $0.1\%$ of its stability limit
$(2 + 2\beta)/\lambda_{\max}$ (Exercise
[Edge of stability with momentum](#ex_mdl-gradient-based-optimization-edge-of-stability-momentum)a of
[Section 35.1](#sec_mdl-gradient-based-optimization)), so its 296-step result
presupposes near-exact knowledge of the largest curvature. The second
feature is the price of that robustness: momentum makes Adam roughly seven
times slower than scaling alone. The cause is the $\sqrt\beta$ contraction
limit from [Momentum and Acceleration](#subsec_mdl-momentum-acceleration): an iteration with
momentum $\beta$ contracts any mode with complex roots at rate $\sqrt\beta$
per step, and no faster. After per-coordinate scaling, both coordinates
effectively run on a round bowl of condition number one, where the optimal
momentum is zero. With $\beta_1 = 0.9$, the contraction factor is
$\sqrt{0.9} \approx 0.95$ per step, which predicts roughly 230 steps to
reach the tolerance, closely matching the observed counts. Momentum that
accelerates progress along an ill-conditioned valley acts as a brake on a
round bowl, yet Adam's default applies it unconditionally.

Now turn to the rotated valley. Gradient descent and heavy ball require the
exact same number of steps as before, because their updates are
rotation-invariant and simply rotate with the problem. Adam's updates are
not. Scaling alone fails to reach the tolerance at every single step size on
the grid. Adam with momentum does converge, but only toward the upper end of
the grid: its best count is 559 at $\eta = 2$, nearly twice heavy ball's
296, and at the smallest step size it needs 12,862 steps—twice as many as
plain gradient descent. Its step-size robustness vanishes too, with counts
now spanning more than a twentyfold range across the grid.

The fair verdict therefore has two halves. When the coordinate axes align
with the principal curvature directions, per-coordinate scaling beats a
perfectly tuned heavy ball by an order of magnitude while requiring far
less prior knowledge. When the valley is rotated, the benefit of diagonal
scaling disappears completely; whatever convergence remains comes from
momentum, and a well-tuned heavy ball performs that job twice as fast. Let
us examine both halves in closer detail.

On the aligned valley, our scale-invariance proposition predicts that both
coordinates follow identical iterates while the stiff coordinate receives an
effective step a thousand times smaller. Below, we print the iterates and
effective step sizes $\eta/\sqrt{\hat{\mathbf{v}}_t}$ of scaling-only Adam
($\epsilon = 0$, $\eta = 0.1$). The last two lines then test what actually
controls the iteration count by varying the curvature ratio across five
orders of magnitude and moving the starting point a hundred times farther
from the origin.

<a id="mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-2" name="mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-2"></a>

```python
A, x = rotated(0.0)
step, state, eta, gap = adam(0.1, beta1=0.0, eps=0.0), {}, 0.1, 0.0
for t in range(1, 49):
    x = step(x, A @ x, t, state)
    gap = max(gap, abs(x[0] - x[1]))
    if t in (1, 10, 48):
        eff = eta / np.sqrt(state['v'] / (1 - 0.999**t))
        print(f't = {t:2d}: x = {x[0]:.3g}, {x[1]:.3g};  '
              f'eta/sqrt(v_hat) = {eff[0]:.3g}, {eff[1]:.3g}')
print(f'largest |x_1 - x_2| over the run: {gap:.1e}')
counts = [run(adam(0.1, beta1=0.0), np.diag([1.0, r]), np.ones(2))
          for r in (1.0, 1e3, 1e5)]
print('steps to f < 1e-8 at curvature ratios 1, 1e3, 1e5:', *counts)
print('steps from (100, 100) at ratio 1e3:',
      run(adam(0.1, beta1=0.0), A, 100 * np.ones(2)))
```

From the very first step, the effective step sizes stand in the exact ratio
$1000{:}1$—the true curvature ratio recovered from gradient magnitudes alone,
without ever forming a Hessian. The two coordinates agree to floating-point
precision throughout, and the effective step on the flat coordinate grows
from $0.1$ to $0.33$ as $\hat{v}_t$ adapts to the shrinking gradients.
Raising the curvature ratio from $1$ to $10^3$ to $10^5$ increases the step
count only from 40 to 48 to 54: a hundred-thousandfold worsening in
conditioning costs just fourteen extra steps. Moving the starting point a
hundred times farther away, however, pushes the count to 4,145. The
iteration count measures starting distance in units of $\eta$, and barely
feels the curvature at all.

Why is a $45^\circ$ rotation fatal to all of this? The rotated matrix has
diagonal entries near $500$, and its steep direction $(-1, 1)/\sqrt{2}$
projects equally onto both coordinate axes. Every coordinate's gradient is
therefore dominated by the steep mode, so both coordinates accumulate nearly
identical scale estimates (across the runs, their $\hat{v}$ values agree to
within one percent). Because a per-coordinate preconditioner assigns only
one scalar to each coordinate, it cannot shrink the steep component of a
coordinate's gradient without equally shrinking its flat component. With
equal scales on both coordinates, the preconditioner reduces to a scalar
multiple of the identity. Scaling-only Adam ($\beta_1 = 0$) thus reverts to
gradient descent whose step size is dictated by the steep mode, leaving the
flat mode to crawl. Adam with $\beta_1 = 0.9$ reverts to heavy ball: its
momentum is close to the optimal $0.88$, but its effective step
$\eta/\sqrt{\hat{v}_t}$ is governed by gradient history rather than
curvature, leaving even the best grid point twice as slow as tuned heavy
ball.

Without momentum, the rotated run ends in oscillation. As the steep
component initially shrinks, $\hat{\mathbf{v}}$ decreases and the effective
step size grows until it crosses the stability limit $2/h_{\max}$ of the
steep mode. At $\eta = 0.2$—the optimal step size for the aligned
valley—the loss drops to about $10^{-3}$ around $t = 1{,}700$, at which
point the steep mode begins to oscillate. That steady oscillation locks the
gradient magnitude in place, driving $\hat{\mathbf{v}}_t \to \mathbf{g}_t^2$
so that the update collapses to the sign step
$\eta\,\mathrm{sign}(\mathbf{g}_t)$ of length $\eta\sqrt{2}$ across the
valley. The iterate is trapped forever in a two-cycle of amplitude
$\eta/\sqrt{2}$ with loss $f = 250\,\eta^2 = 10$ (Exercise
[Rotation sensitivity](#ex_mdl-adaptive-stochastic-methods-rotation-sensitivity) verifies
this formula across the step-size grid). Momentum averages out these
alternating steps, which is why the $\beta_1 = 0.9$ runs eventually reach
the target tolerance. [Figure: Comparison on a two-dimensional valley ($\kappa=20$; the text's runs…](#fig_mdl-opt-per-coordinate) illustrates all
three behaviors on a valley shallow enough to plot clearly.

![Comparison on a two-dimensional valley ($\kappa=20$; the text's runs use $\kappa=10^3$, whose contours are too thin to draw) from the same starting point. (a) Gradient descent with a single step size near the stability limit oscillates across the steep direction while crawling along the flat one. (b) Per-coordinate normalization (Adam with $\beta_1=0$) moves both coordinates at the same speed and curves smoothly into the minimum. (c) Rotating the valley and starting point by $45^\circ$ misaligns the coordinate axes from the curvature directions, leaving the iterate creeping along the valley floor ($f=0.19$ after 40 steps, versus $4\times10^{-7}$ in (b)).](img/mdl-opt-per-coordinate.svg)

<a id="fig_mdl-opt-per-coordinate" name="fig_mdl-opt-per-coordinate"></a>

**Per-coordinate scaling eliminates ill-conditioning if and only if the
coordinate axes align with the eigenvectors of the curvature.** Scaling
changes the metric by a diagonal matrix, and no diagonal matrix can capture
curvature along directions that mix coordinates. A full matrix built from
outer products $\mathbf{g}_\tau\mathbf{g}_\tau^\top$ rotates with the
problem and avoids this flaw, but storing and inverting it is far too
expensive for large neural networks. The structured preconditioners at the
end of this section address this limitation for weight matrices by using
compact factors that mix coordinates.

#### A Convex Counterexample to Adam <a id="subsec_mdl-adam-counterexample" name="subsec_mdl-adam-counterexample"></a>

RMSProp and Adam forget past gradients, whereas AdaGrad remembers them
indefinitely. Can that forgetting make even a simple convex problem
unsolvable? Reddi et al. (2019) showed that it can, using a
one-dimensional periodic sequence of convex losses.

**Proposition (Adam need not converge).** *Let $C > 2$ and consider online
optimization over $x \in [-1, 1]$ with the periodic losses*

$$
f_t(x) =
\begin{cases}
C\,x, & t \bmod 3 = 1, \\
-x, & \textrm{otherwise}.
\end{cases}
$$

<p align="right">(35.5.5)</p>

<a id="eq_mdl-opt-reddi" name="eq_mdl-opt-reddi"></a>

*Run Adam without bias correction, with $\beta_1 = 0$,
$\beta_2 = 1/(1 + C^2)$, step sizes $\eta_t = \eta/\sqrt{t}$ satisfying
$\eta < \sqrt{1 - \beta_2}$, and projection of each iterate back onto
$[-1, 1]$, starting from $x_1 = 1$. Then $x_t > 0$ for every $t$ and
$x_{3k+1} = 1$ for every $k \ge 0$. Each three-step period adds at least
$2C - 4 > 0$ to the regret, so the average regret never tends to zero.*
(Reddi et al., 2019)

Here, projection onto $[-1, 1]$ is simply clipping
([Section 35.6](#sec_mdl-constrained-optimization-duality) treats projection in
general). Because the gradients over each three-step period sum to
$C - 2 > 0$, the best fixed point in hindsight is $x^\star = -1$. Yet Adam
returns to $x = +1$, the worst point in the interval, at the start of every
period. Each period costs Adam at least $C - 2$ (it incurs $C$ on the first
step at $x = 1$, and at least $-1$ on each of the other two), whereas
$x^\star = -1$ incurs $-(C - 2)$, producing a regret increment of at least
$2C - 4$ per period. The proof proceeds by induction over periods; Exercise
[The Reddi example by hand](#ex_mdl-adaptive-stochastic-methods-reddi-by-hand) works through the
key step, where $\eta < \sqrt{1 - \beta_2}$ ensures that the downward step
stays inside $(0, 1]$. Nor is this failure an artifact of setting
$\beta_1 = 0$: the same paper constructs, for every fixed pair with
$\beta_1 < \sqrt{\beta_2}$, both an online convex sequence and a stochastic
convex problem on which Adam fails to converge.

We can see the mechanism directly in a single period with $C = 4$ and
$\beta_2 = 1/17$, once $v$ has settled into its steady periodic cycle.
Following the gradients $+4, -1, -1$, the second-moment estimate $v$ takes
the values $15.12$, $1.83$, and $1.05$, so $\sqrt{v}$ is $3.89$, $1.35$, and
$1.02$. The three resulting displacements $-\eta g_t/\sqrt{v_t}$ are

$$
-1.03\,\eta, \qquad +0.74\,\eta, \qquad +0.98\,\eta,
$$

yielding a net drift of $+0.69\,\eta$ per period toward $+1$. Normalization
caps the rare large gradient $+C$ to a move of roughly $\eta$—barely larger
than the move from a gradient of size $1$—and $v$ forgets the $C^2$ spike
within two steps. Together, the two $-1$ gradients therefore push $x$
farther upward than the single $+C$ gradient pulls it downward. By contrast,
plain SGD with step $\eta g_t/C$ moves by $-\eta$, $+0.25\,\eta$, and
$+0.25\,\eta$, for a net $-0.5\,\eta$ toward the optimum. Unlike the noise
floor of constant-step SGD ([Section 35.4](#sec_mdl-stochastic-gradient-methods)),
Adam's wrong-way drift does not disappear as the step size shrinks: it
points toward $+1$ at every step size.

To repair this flaw, Reddi et al. (2019) proposed **AMSGrad**,
which replaces $\mathbf{v}_t$ in the denominator with its running maximum
$\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$ of the
uncorrected average. The effective step $\eta_t/\sqrt{\tilde{v}_t}$ is then
nonincreasing, so a large gradient is never forgotten. In our periodic
example, $\tilde{v}$ remains pinned at $15.12$ throughout, changing the
three displacements to $-1.03\,\eta$, $+0.26\,\eta$, and $+0.26\,\eta$—a net
$-0.51\,\eta$ toward the optimum. Adam should therefore converge to $+1$,
while AMSGrad and SGD converge to $-1$. The cell below tests all three with
the same $1/\sqrt{t}$ decay starting from $x = 0$, the midpoint of the
interval, so that Adam is not even initialized at the bad endpoint.

<a id="adaptive-stochastic-methods-reddi" name="adaptive-stochastic-methods-reddi"></a>

```python
def online(update, C=4.0, T=15000, alpha=0.5):
    """Projected iterates on the periodic losses; beta_1 = 0, no bias correction."""
    beta2 = 1 / (1 + C * C)
    x, v, vmax, xs = 0.0, 0.0, 0.0, []
    for t in range(1, T + 1):
        g = C if t % 3 == 1 else -1.0            # rare +C, frequent -1
        v = beta2 * v + (1 - beta2) * g * g
        vmax = max(vmax, v)                      # running maximum (AMSGrad)
        x = min(1.0, max(-1.0, x - alpha / np.sqrt(t) * update(g, v, vmax, C)))
        xs.append(x)
    return xs

updates = {'adam': lambda g, v, vmax, C: g / (np.sqrt(v) + 1e-8),
           'amsgrad': lambda g, v, vmax, C: g / (np.sqrt(vmax) + 1e-8),
           'sgd': lambda g, v, vmax, C: g / C}
print('x_t at t =        30      300     3000    15000   (x* = -1)')
for name, update in updates.items():
    xs = online(update)
    print(f'{name:9s}' + ''.join(f'{xs[t - 1]:9.3f}' for t in (30, 300, 3000, 15000)))
```

Here `alpha` plays the role of $\eta$ in the proposition, and
$\eta = 0.5 < \sqrt{16/17}$, so the step-size hypothesis holds. Even from
the midpoint of the interval, Adam still marches straight to $+1$: from
$t \approx 300$ onward it returns to $+1$ at every period and never drops
below $0.97$. Meanwhile, AMSGrad and SGD steadily approach the optimum $-1$
and agree to two decimal places. This counterexample proves that Adam lacks
a general convex convergence guarantee, though it should be read as an
existence result rather than a prediction of failure on typical deep
learning problems.

### Decoupled Weight Decay <a id="subsec_mdl-decoupled-weight-decay" name="subsec_mdl-decoupled-weight-decay"></a>

#### Coupled and Decoupled Decay <a id="coupled-and-decoupled-decay" name="coupled-and-decoupled-decay"></a>

Almost every modern training recipe includes weight decay, which forces an
adaptive optimizer to make a design choice: should the decay term pass
through the preconditioner? Under SGD, the distinction does not exist.
Adding an $\ell_2$ penalty $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ to the loss
adds $\lambda \mathbf{w}$ to the gradient, and the resulting update
$\mathbf{w}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{w}_t) = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\, \mathbf{g}_t$
is simultaneously a gradient step on the loss and a uniform shrinkage of the
weights ([Decoupled Weight Decay (AdamW)](15_chapter_optimization.md#sec_adamw), which writes
$\mathbf{x}$ for the weights). Inside Adam, however, those two mechanisms
diverge. Feeding the penalized gradient into [Eq. 35.5.3](#eq_mdl-opt-adam) and
isolating the decay term (setting $\beta_1 = 0$ for clarity, so the update
is $-\eta\,(\mathbf{g}_t + \lambda\mathbf{w}_t)/(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$),
the per-step shrinkage of coordinate $i$ becomes

$$
\textrm{coupled ($\ell_2$ through Adam):}\quad
\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; w_{t,i}
\qquad \textrm{versus} \qquad
\textrm{decoupled:}\quad \eta\,\lambda\, w_{t,i} .
$$

<p align="right">(35.5.6)</p>

<a id="eq_mdl-opt-adamw" name="eq_mdl-opt-adamw"></a>

In coupled Adam, the preconditioner divides both the loss gradient and the
penalty gradient, so a coordinate's shrinkage rate is inversely proportional
to its gradient scale: weights with large gradients are barely decayed,
while quiet weights are decayed heavily. **AdamW**
(Loshchilov & Hutter, 2019) decouples the two operations so that only the
loss gradient passes through the preconditioner while weight decay acts
directly on the parameters:

$$
\mathbf{w}_{t+1} = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\; \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}.
$$

<p align="right">(35.5.7)</p>

<a id="eq_mdl-opt-adamw-decoupled" name="eq_mdl-opt-adamw-decoupled"></a>

Every coordinate now shrinks by the same factor $1 - \eta\lambda$ per step,
just as in SGD, and the moment averages track only the loss gradient.

`torch.optim.Adam(weight_decay=...)` adds $\lambda\mathbf{w}$ to the gradient:
it implements the coupled rule. `torch.optim.AdamW` implements the decoupled
rule [Eq. 35.5.7](#eq_mdl-opt-adamw-decoupled).

The sharpest test of [Eq. 35.5.6](#eq_mdl-opt-adamw) is a weight whose loss
gradient is pure zero-mean noise, leaving weight decay as the only
systematic drift. If the noise has standard deviation $\sigma$, then
$\sqrt{\hat{v}} \approx \sigma$, so we expect coupled Adam to shrink the
weight to roughly $e^{-\eta\lambda T/\sigma}$ after $T$ steps, whereas AdamW
should shrink every weight to $(1 - \eta\lambda)^T$ regardless of $\sigma$.
Below, we initialize $10^4$ weights with noise scale $\sigma = 10$ and
$10^4$ with $\sigma = 0.1$, all at $w = 1$, run 4,000 steps of each method
with $\eta = 10^{-3}$ and $\lambda = 0.1$, and compare the group means with
these predictions.

<a id="adaptive-stochastic-methods-adamw" name="adaptive-stochastic-methods-adamw"></a>

```python
sigma, eta, lam, T, n = np.array([[10.0], [0.1]]), 1e-3, 0.1, 4000, 10_000
rng = np.random.default_rng()

def decay(decoupled, beta1=0.9, beta2=0.999, eps=1e-8):
    """Mean of w over n weights per noise scale after T Adam steps from w = 1."""
    w, m, v = np.ones((2, n)), np.zeros((2, n)), np.zeros((2, n))
    for t in range(1, T + 1):
        g = sigma * rng.standard_normal((2, n))     # loss gradient: pure noise
        if decoupled:
            w = (1 - eta * lam) * w                 # decay outside the preconditioner
        else:
            g = g + lam * w                         # l2 penalty inside the gradient
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        w = w - eta * (m / (1 - beta1**t)) / (np.sqrt(v / (1 - beta2**t)) + eps)
    return w.mean(axis=1)

print('per-step decay rates: coupled', eta * lam / sigma.ravel(), ' AdamW', eta * lam)
print('mean w, coupled:', decay(False).round(3),
      '  predictions exp(-eta lam T / sigma):', np.exp(-eta * lam * T / sigma.ravel()).round(3))
print('mean w, AdamW:  ', decay(True).round(3),
      '  prediction (1 - eta lam)^T:', round((1 - eta * lam)**T, 3))
```

A single value of $\lambda$ gives the two groups coupled decay rates of
$10^{-5}$ and $10^{-3}$ per step—a hundredfold difference. The noisy weights
retain $0.96$ of their initial magnitude as predicted, while the quiet
weights drop to about $0.03$, slightly above the $0.018$ estimate. That
small shortfall has a straightforward cause: near $w = 1$, the penalty
gradient $\lambda w = 0.1$ on a quiet weight is comparable to its noise and
inflates its own $\hat{v}$, slowing its initial decay. Under AdamW, by
contrast, both groups finish right at $0.67 = (1 - \eta\lambda)^{4000}$. For
AdamW this prediction is exact in expectation, because the normalized noise
steps have mean zero and the multiplicative decay is identical at every
step.

#### Fixed Points <a id="fixed-points" name="fixed-points"></a>

The pure-noise experiment has no stationary point because its gradients
never settle. With exact gradients, however, an optimizer can come to rest,
and at a fixed point $\lambda$ takes on a surprisingly different meaning.

**Proposition (fixed points of coupled and decoupled decay).** *Let the
gradient $\mathbf{g}(\mathbf{w}) = \nabla\ell(\mathbf{w})$ of a loss $\ell$
be exact (noiseless), let $\epsilon > 0$, and call $\mathbf{w}$ a fixed
point of an update if the update vanishes there once the moment estimates
have settled. (a) Adam on $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ has a
fixed point at $\mathbf{w}$ if and only if
$\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$, the same
stationary point as SGD on the penalized loss. (b) AdamW has a fixed point
at $\mathbf{w}$ if and only if, for every coordinate $i$,*

$$
\lambda\, w_i \bigl(|g_i| + \epsilon\bigr) = -g_i ,
\qquad g_i = \partial_i \ell(\mathbf{w}).
$$

<p align="right">(35.5.8)</p>

<a id="eq_mdl-opt-adamw-fixed-point" name="eq_mdl-opt-adamw-fixed-point"></a>

*Every fixed point of AdamW therefore lies strictly inside the box
$|w_i| < 1/\lambda$, and as $\epsilon \to 0$ the condition reduces to a
dichotomy: either $g_i = 0$, or $|w_i| = 1/\lambda$ with $w_i$ opposite in
sign to $g_i$.*

**Proof.** At a fixed point, the vector $\mathbf{u}$ fed into the moment
averages is constant, so $\hat{\mathbf{m}}_t \to \mathbf{u}$ and
$\hat{\mathbf{v}}_t \to \mathbf{u}^2$. (a) For coupled Adam,
$\mathbf{u} = \mathbf{g} + \lambda\mathbf{w}$, and coordinate $i$'s update
approaches $-\eta\, u_i/(|u_i| + \epsilon)$, which vanishes if and only if
$u_i = 0$. (b) For AdamW, $\mathbf{u} = \mathbf{g}$, so coordinate $i$'s
update approaches $-\eta\lambda w_i - \eta\, g_i/(|g_i| + \epsilon)$;
setting this to zero and multiplying through by $(|g_i| + \epsilon)/\eta$
yields [Eq. 35.5.8](#eq_mdl-opt-adamw-fixed-point). Taking absolute values gives
$|w_i| = |g_i|/\bigl(\lambda(|g_i| + \epsilon)\bigr) < 1/\lambda$. Letting
$\epsilon \to 0$ turns the condition into $\lambda w_i |g_i| = -g_i$, which
holds precisely when $g_i = 0$ or $\lambda w_i = -\mathrm{sign}(g_i)$.
$\blacksquare$

This proposition characterizes fixed points; it does not assert that one
exists or that the iterates converge to it. Nor is the dichotomy merely a
limiting curiosity: since $1 - \lambda|w_i| = \epsilon/(|g_i| + \epsilon)$,
at $\epsilon = 10^{-8}$ every coordinate either sits within a fraction
$\epsilon/|g_i|$ of the box boundary or has a gradient of order $\epsilon$.

A one-dimensional example makes the contrast concrete. Consider
$\ell(w) = \tfrac12 (w - 3)^2$, whose unconstrained minimizer is $w = 3$.
With $\lambda = \tfrac14$, coupled Adam rests at the penalized minimizer
$3/(1 + \lambda) = 2.4$, whereas AdamW rests at $3.0$: the box $|w| \le 4$
does not bind, so decoupled decay leaves the minimizer untouched. With
$\lambda = 1$, coupled Adam rests at $1.5$, while AdamW is pinned at $1.0$,
right on the boundary of the box.

The two interpretations of $\lambda$ are thus completely distinct. In the
noise-dominated regime of training, AdamW applies uniform per-step shrinkage
across all coordinates while coupled Adam distorts it by gradient scale. At
exact-gradient fixed points, the roles flip: coupled Adam preserves the
maximum a posteriori (MAP) solution of a Gaussian prior on the weights
([Section 36.6](33_chapter_mdl-probability-statistics.md#sec_mdl-maximum_likelihood)), whereas AdamW turns $\lambda$ into
the radius $1/\lambda$ of an $\ell_\infty$ constraint box
(Xie & Li, 2024). Exercise
[AdamW's implicit $\ell_\infty$ constraint](#ex_mdl-adaptive-stochastic-methods-adamw-linf) connects this box
directly to constrained optimization.

### Warmup <a id="subsec_mdl-schedules-warmup" name="subsec_mdl-schedules-warmup"></a>

At step $t = 1$, Adam's bias-corrected moments are
$\hat{\mathbf{m}}_1 = \mathbf{g}_1$ and
$\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, so the update is simply
$\eta\,\mathrm{sign}(\mathbf{g}_1)$—a step of full size $\eta$ in every
coordinate. A coordinate whose gradient is $10^{-6}$ moves just as far as
one whose gradient is $10^3$, on the evidence of a single minibatch.
**Warmup** ramps the step size up from near zero over the opening steps of
training (Goyal et al., 2017), keeping these early updates
small. It is tempting to blame this early instability on the preconditioner
$\hat{\mathbf{v}}_t$, which at $t = 1$ rests on a single sample. A simple
experiment shows that something else is at work.

Is a step of size $\eta$ actually too large? Not for a coordinate with a
consistent gradient, whose steady-state step is also $\eta$. For a
coordinate whose gradient is pure noise, however, it is wasted motion. To
measure how large that wasted motion is, we draw $2 \times 10^4$ independent
gradient coordinates from $\mathcal{N}(0, 1)$ at each step, run default
Adam, and track the root-mean-square update in units of $\eta$. We compare
four curves: standard Adam; Adam with $\hat{\mathbf{v}}_t$ replaced by the
exact variance $\sigma^2 = 1$ (eliminating preconditioner estimation error
entirely); Adam with both bias corrections removed; and Adam multiplied by a
linear warmup over the first $20$ steps.

<a id="mdl-adaptive-stochastic-methods-warmup" name="mdl-adaptive-stochastic-methods-warmup"></a>

```python
n, T, beta1, beta2, eps, T_w = 20_000, 3000, 0.9, 0.999, 1e-8, 20
m, v = np.zeros(n), np.zeros(n)
rms = {'Adam': [], 'exact variance': [], 'no bias correction': [],
       f'warmup over {T_w} steps': []}
for t in range(1, T + 1):
    g = rng.standard_normal(n)                      # pure noise, sigma = 1
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)
    step = m_hat / (np.sqrt(v_hat) + eps)          # Adam's update / eta
    for r, u in zip(rms.values(), (step, m_hat, m / (np.sqrt(v) + eps),
                                   min(1.0, t / T_w) * step)):
        r.append(np.sqrt(np.mean(u**2)))
d2l.plot(np.arange(1, T + 1), list(rms.values()), 't', 'RMS update / eta',
         legend=list(rms), xscale='log')
ts = (1, 2, 3, 10, 20, 30, 100, 1000, 3000)
print(f'{"t:":24s}' + ''.join(f'{t:>6d}' for t in ts))
for name, r in rms.items():
    print(f'{name + ":":24s}' + ''.join(f'{r[t - 1]:6.2f}' for t in ts))
```

Standard Adam starts with an RMS update of $1.00\,\eta$, drops to
$0.33\,\eta$ by $t = 10$, and settles within about fifty steps at
$\sqrt{(1 - \beta_1)/(1 + \beta_1)}\,\eta = 0.23\,\eta$—the steady-state
size of an exponential moving average of independent unit noise. On a pure
noise coordinate, Adam's opening steps are therefore roughly four times
larger than their steady-state size, and this transient lasts about ten
steps.

Is the noisy preconditioner to blame? The second curve says no. Replacing
$\hat{\mathbf{v}}_t$ with the exact variance leaves the RMS update unchanged
to within $0.01$ at every step (the sampling noise of $2 \times 10^4$
coordinates). The fourfold inflation comes from the *momentum* average,
which needs roughly $1/(1 - \beta_1) = 10$ steps to average out independent
noise. What the preconditioner actually does at $t = 1$ is equalize
coordinates of different scales, an effect hidden when every coordinate
shares $\sigma = 1$.

Bias correction matters far more. Without it, the opening update jumps to
$3.16\,\eta$—matching the $(1 - \beta_1)/\sqrt{1 - \beta_2}$ factor in
[Figure: Bias correction in Adam](#fig_mdl-opt-bias-correction)—and the transient stretches from ten
steps to hundreds: the update is still around $0.75\,\eta$ at $t = 100$ and
$0.29\,\eta$ at $t = 1000$, because the uncorrected $\mathbf{v}_t$ fills on
the slow $1/(1 - \beta_2) = 1000$ timescale. An uncorrected optimizer would
need a thousand-step warmup merely to undo its own zero initialization. With
bias correction in place, a linear ramp over just $20$ steps tames what
remains, keeping the warmup curve below $0.26\,\eta$ throughout.

That accounts for warmups of tens of steps, not the thousands of steps often
used in large-scale training. Longer warmups respond to a second mechanism
absent from this noise model: curvature. A step size is stable only below
the ceiling $2/\lambda_{\max}$ imposed by the steepest curvature direction
([The Quadratic Model and the Condition Number](#subsec_mdl-quadratic-model)). Immediately after random
initialization, that curvature can be unusually large and shift rapidly, so
a step size that is safe later in training may initially be unstable.
[Learning-Rate Warmup](15_chapter_optimization.md#subsec_scheduler-warmup) revisits both mechanisms on a real neural
network and measures the opening step sizes directly.

### Structured Preconditioners <a id="subsec_mdl-preconditioning-ladder" name="subsec_mdl-preconditioning-ladder"></a>

#### Kronecker Factors <a id="kronecker-factors" name="kronecker-factors"></a>

Our rotated valley defeated every diagonal preconditioner. All of the
methods in this section share the preconditioned form
$\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \mathbf{P}_t^{-1} \mathbf{g}_t$
for a positive definite matrix $\mathbf{P}_t$: gradient descent uses
$\mathbf{P} = \mathbf{I}$, Newton's method uses the Hessian $\nabla^2 f$,
and Adam uses a diagonal matrix estimated from past gradients. A full
curvature matrix captures steepness along any direction—aligned with the
axes or not—but it is far too large to store. A single $4096 \times 4096$
weight matrix already has $1.7 \times 10^7$ parameters; its full curvature
matrix would contain $2.8 \times 10^{14}$ entries, requiring roughly two
petabytes in double precision.

What makes a middle ground possible is that neural network parameters are
organized into matrices. Consider a linear layer
$\mathbf{y} = \mathbf{W}\mathbf{a}$ with weight matrix
$\mathbf{W} \in \mathbb{R}^{m \times n}$, input $\mathbf{a} \in \mathbb{R}^n$,
and output gradient
$\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$.
The gradient with respect to $\mathbf{W}$ is the rank-one outer product
$\boldsymbol{\delta}\mathbf{a}^\top$. Writing $\mathrm{vec}(\mathbf{V})$
for the vector obtained by stacking the columns of a matrix $\mathbf{V}$, we
have
$\mathrm{vec}(\boldsymbol{\delta}\mathbf{a}^\top) = \mathbf{a} \otimes \boldsymbol{\delta}$,
where the **Kronecker product** $\mathbf{B} \otimes \mathbf{D}$ is the block
matrix whose $(i, j)$ block is $b_{ij}\mathbf{D}$.

The outer-product curvature of this layer—the block of the Fisher
information matrix $\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$ (which we will
study in [Section 36.6](33_chapter_mdl-probability-statistics.md#sec_mdl-maximum_likelihood)) corresponding to $\mathbf{W}$—is
therefore
$\mathbb{E}\bigl[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)\bigr]$.
**K-FAC** (Martens & Grosse, 2015) approximates this expectation by the
Kronecker product $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$,
where $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top]$
is $n \times n$ and
$\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top]$
is $m \times m$. This factorization would be exact if inputs and output
gradients were statistically independent; nobody expects that to hold in a
trained network, but the approximation is adopted because it can be inverted
cheaply.

Specifically, the inverse of a Kronecker product acts directly on the
unstacked gradient matrix. For symmetric invertible factors,

$$
\bigl(\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}\bigr)^{-1} \mathrm{vec}(\mathbf{V})
= \mathrm{vec}\bigl(\mathbf{S}_{\mathrm{out}}^{-1}\, \mathbf{V}\, \mathbf{S}_{\mathrm{in}}^{-1}\bigr).
$$

<p align="right">(35.5.9)</p>

<a id="eq_mdl-opt-kronecker" name="eq_mdl-opt-kronecker"></a>

To verify this identity, write column $j$ of the product
$\mathbf{D}\mathbf{V}\mathbf{B}$ as $\sum_k b_{kj}\, \mathbf{D}\mathbf{v}_k$,
where $\mathbf{v}_k$ is column $k$ of $\mathbf{V}$. Stacking these columns
produces the block product $(\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$,
so $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$.
Using $(\mathbf{B} \otimes \mathbf{D})^{-1} = \mathbf{B}^{-1} \otimes \mathbf{D}^{-1}$
together with the symmetry of the factors, setting
$\mathbf{B} = \mathbf{S}_{\mathrm{in}}^{-1}$ and
$\mathbf{D} = \mathbf{S}_{\mathrm{out}}^{-1}$ yields
[Eq. 35.5.9](#eq_mdl-opt-kronecker). In this way, a curvature matrix with
$(mn)^2$ entries is inverted and applied through two modest inverses of
sizes $n$ and $m$. The cell below compares the storage and operation counts
for our $4096 \times 4096$ layer.

<a id="mdl-adaptive-stochastic-methods-kronecker-factors" name="mdl-adaptive-stochastic-methods-kronecker-factors"></a>

```python
m = n = 4096
print(f'stored entries: full {(m * n)**2:.1e}, two factors {m**2 + n**2:.1e}')
print(f'flops to invert: full {(m * n)**3:.1e}, two factors {m**3 + n**3:.1e}')
```

Factoring cuts storage from $2.8 \times 10^{14}$ entries down to
$3.4 \times 10^7$, and cuts the inversion cost from $4.7 \times 10^{21}$
operations to roughly $1.4 \times 10^{11}$.

#### K-FAC, Shampoo and Muon <a id="k-fac-shampoo-and-muon" name="k-fac-shampoo-and-muon"></a>

The Kronecker identity leaves two choices open: which matrices to factor,
and what exponent to apply to them. Modern structured optimizers share the
two-sided preconditioning form
$\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-a}$
applied to a layer's gradient matrix $\mathbf{G}$ (bold, distinguishing it
from the scalar gradient bound $G$ of the regret analysis). Together, they
form a natural progression from Adam's diagonal scaling to matrix-level
normalization.

K-FAC constructs its factors from the second moments of layer inputs and
output gradients with exponent $a = 1$. It approximates preconditioning by
the Fisher information matrix—the **natural gradient** (Amari, 1998),
which is the metric view of AdaGrad using the Fisher matrix as the metric.
For softmax cross-entropy and squared loss, the Fisher matrix (with labels
sampled from the model) coincides with the Gauss–Newton matrix, a positive
semidefinite approximation to the Hessian that drops the term involving
second derivatives of the network. For these losses, K-FAC therefore
approximates genuine curvature.

**Shampoo** (Gupta et al., 2018) instead builds its left and
right factors directly from accumulated gradient matrices in the spirit of
AdaGrad, setting
$\mathbf{P}_{\mathrm{l}} = \sum_t \mathbf{G}_t\mathbf{G}_t^\top$ and
$\mathbf{P}_{\mathrm{r}} = \sum_t \mathbf{G}_t^\top\mathbf{G}_t$ with
$a = \tfrac14$. **Muon** (Jordan et al., 2024) can be viewed as
memoryless Shampoo: using only the current matrix
$\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ (assumed square
and invertible),

$$
\bigl(\mathbf{G}\mathbf{G}^\top\bigr)^{-1/4}\, \mathbf{G}\, \bigl(\mathbf{G}^\top\mathbf{G}\bigr)^{-1/4}
= \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\, \boldsymbol{\Sigma}\, \boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top
= \mathbf{U}\mathbf{V}^\top ,
$$

which is the polar factor of $\mathbf{G}$. It preserves the singular vectors
of $\mathbf{G}$ while setting every singular value to one. Where Adam
equalizes the coordinates of the update, Muon equalizes its singular
directions—and unlike per-coordinate normalization, this map commutes with
orthogonal rotations of the rows and columns (Exercise
[Rotation sensitivity](#ex_mdl-adaptive-stochastic-methods-rotation-sensitivity)d). Muon as
a practical optimizer, which applies this orthogonalization to the momentum
matrix, is covered in the main text ([Section 9.6](15_chapter_optimization.md#sec_muon)), while the
Newton–Schulz iteration that computes the polar factor using matrix
multiplications alone is analyzed in
[Orthogonalized Updates](30_chapter_mdl-linear-algebra.md#subsec_mdl-orthogonalized-updates).

None of these three methods reproduces full Newton's method. Muon stores no
second-moment matrices and requires only a handful of matrix products per
step, whereas K-FAC and Shampoo invert or take matrix roots of their two
factors, typically amortizing that cost over several steps. Moreover, every
positive result in this section assumes that curvature aligns either with
the coordinate axes or with the Kronecker structure of individual layers.
Because the true curvature of a deep neural network is neither diagonal nor
fixed, explaining why these adaptive methods perform as well as they do in
practice remains an active open question.

### Summary <a id="summary-5" name="summary-5"></a>

Dividing each coordinate's update by the root mean square of its past
gradients, the common thread linking AdaGrad, RMSProp, and Adam, removes the
condition number whenever curvature aligns with the coordinate axes. With
$\epsilon = 0$, Adam's iterates are strictly invariant to per-coordinate
rescaling, allowing scaling alone to beat an optimally tuned heavy-ball
method by an order of magnitude on an aligned valley. Rotate the valley by
$45^\circ$, however, and that advantage vanishes: scaling alone never
converges, and Adam with momentum takes roughly twice as many steps as heavy
ball.

Forgetting past gradients introduces further subtleties. On a periodic
sequence of convex losses, Adam's short second-moment memory can drive it to
the worst point of the domain, a failure fixed by AMSGrad's running maximum.
With weight decay, passing an $\ell_2$ penalty through Adam scales each
coordinate's shrinkage inversely with its gradient size while preserving the
MAP fixed point; AdamW decouples the decay so that every coordinate shrinks
uniformly per step, turning $\lambda$ into the radius $1/\lambda$ of an
$\ell_\infty$ box at exact-gradient fixed points.

Finally, Adam's opening updates on pure-noise coordinates are roughly four
times larger than their steady-state size because of the momentum average
rather than the preconditioner, and dropping bias correction inflates them
much further for hundreds of steps; longer practical warmups address early
curvature instead. Beyond diagonal scaling, Kronecker-factored
preconditioners such as K-FAC, Shampoo, and Muon capture cross-coordinate
structure within weight matrices using two compact factors, with Muon
equalizing the singular directions of a layer's update.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_mdl-adaptive-stochastic-methods-adagrad-metric-view" name="ex_mdl-adaptive-stochastic-methods-adagrad-metric-view"></a>**AdaGrad from the metric view.** Exercise
   [Preconditioned descent directions](#ex_mdl-gradient-based-optimization-show-that-is-de)b of
   [Section 35.1](#sec_mdl-gradient-based-optimization) showed that the steepest
   descent direction under the norm
   $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P} \mathbf{d}}$
   is proportional to $-\mathbf{P}^{-1}\nabla f$.
    1. Set $\mathbf{P}_t = \mathrm{diag}\bigl(\sqrt{\mathbf{s}_t}\bigr) + \epsilon \mathbf{I}$
       with $\mathbf{s}_t = \sum_{\tau \le t} \mathbf{g}_\tau^2$ and
       recover [Eq. 35.5.1](#eq_mdl-opt-adagrad).
    1. Replace the objective $f$ by $cf$ for a constant $c > 0$ and set
       $\epsilon = 0$. How does the AdaGrad update change? How would it
       change if $\mathbf{P}_t$ were built from $\mathbf{s}_t$ instead of
       $\sqrt{\mathbf{s}_t}$? Compare both with gradient descent and with
       Newton's method.
    1. Let the gradients of one coordinate be i.i.d. with
       $\mathbb{E}[g_{t,i}^2] = \sigma^2$. How fast does the effective step
       of that coordinate decay in $t$ under each of the two choices, and how
       does it depend on $\sigma$?

1. <a id="ex_mdl-adaptive-stochastic-methods-concentrated-gradients" name="ex_mdl-adaptive-stochastic-methods-concentrated-gradients"></a>**Concentrated gradients and AdaGrad's bound.** Up to constant factors,
   projected online gradient descent with a tuned global step has regret
   $D_2 G \sqrt{T}$ on a convex set of Euclidean diameter $D_2$ when
   $\|\mathbf{g}_t\| \le G$
   (Exercise [Regret of online gradient descent](#ex_mdl-adaptive-stochastic-methods-regret-ogd)).
   Diagonal AdaGrad has regret
   $D_\infty \sum_{i=1}^{d} \sqrt{\sum_{t=1}^{T} g_{t,i}^2}$, where
   $D_\infty$ is the diameter of the set in the $\ell_\infty$ norm
   (Duchi et al., 2011). Take the box $[-1, 1]^d$ and one-hot
   gradients: at each step one coordinate $i$, drawn independently with
   probability $p_i$, receives the gradient $+1$ or $-1$, and all other
   coordinates receive $0$.
    1. Compute both bounds. For AdaGrad, bound the expectation of each square
       root with Jensen's inequality, and show that the ratio of the AdaGrad
       bound to the gradient-descent bound is at most $\sum_i \sqrt{p_i}/\sqrt{d}$.
    1. Evaluate the ratio for uniform $p_i$ and for Zipf frequencies
       $p_i \propto i^{-\alpha}$ with $d = 10^4$ and $\alpha \in \{1, 2, 3\}$.
    1. Word frequencies in natural text follow Zipf's law with
       $\alpha \approx 1$, and your ratio there is about $0.63$. How much of
       the factor $\sqrt{d}$ of [Per-Coordinate Step Sizes](#subsec_mdl-per-coordinate) does a
       bag-of-words model obtain? Which distribution of gradient mass would
       obtain all of it?

1. <a id="ex_mdl-adaptive-stochastic-methods-reddi-by-hand" name="ex_mdl-adaptive-stochastic-methods-reddi-by-hand"></a>**The Reddi example by hand.** Take $C = 4$, $\beta_1 = 0$, the
   proposition's $\beta_2 = 1/(1 + C^2) = 1/17$, and no bias correction, as
   in `online`.
    1. Assume a fixed step $\eta$, an iterate in the interior of $[-1, 1]$,
       and $v_t$ settled into its periodic pattern. Write $v_a$ for the value
       of $v$ after the $+C$ step, solve the three-step recursion for $v_a$
       in closed form, and derive the periodic values $15.12$, $1.83$, $1.05$
       and the three displacements of the text. Compute SGD's three steps
       $\eta g_t/C$. Which steps does Adam enlarge relative to SGD, and why?
    1. AMSGrad replaces $v_t$ by
       $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$. Show that its effective
       step $\eta_t/\sqrt{\tilde{v}_t}$ is nonincreasing in $t$ whenever
       $\eta_t$ is. Compute its three displacements in the periodic regime
       and show that the net displacement is $-0.51\,\eta$.
    1. The proposition needs $\eta < \sqrt{1 - \beta_2}$ for the steps
       $\eta_t = \eta/\sqrt{t}$. Show where this is used: starting a period
       at $x = 1$, use $v \ge (1-\beta_2)C^2$ after the $+C$ gradient to show
       that the first step of the period lands in $(0, 1)$, so that the
       projection does not act on it.

1. <a id="ex_mdl-adaptive-stochastic-methods-regret-ogd" name="ex_mdl-adaptive-stochastic-methods-regret-ogd"></a>**Regret of online gradient descent.** ● Projected online gradient
   descent plays
   $\mathbf{x}_{t+1} = \Pi_{\mathcal{C}}(\mathbf{x}_t - \eta_t \mathbf{g}_t)$
   with $\mathbf{g}_t = \nabla f_t(\mathbf{x}_t)$, where $\Pi_{\mathcal{C}}$
   is the Euclidean projection onto a closed convex set $\mathcal{C}$ of
   diameter $D$, $\|\mathbf{g}_t\| \le G$, and the steps $\eta_t$ are
   nonincreasing (Zinkevich, 2003).
    1. Prove that the regret satisfies

       $$\sum_{t=1}^{T} f_t(\mathbf{x}_t) - \min_{\mathbf{x} \in \mathcal{C}} \sum_{t=1}^{T} f_t(\mathbf{x}) \;\le\; \frac{D^2}{2\eta_T} + \frac{G^2}{2} \sum_{t=1}^{T} \eta_t.$$

       Start from $f_t(\mathbf{x}_t) - f_t(\mathbf{x}) \le \mathbf{g}_t^\top(\mathbf{x}_t - \mathbf{x})$
       and use that the projection does not increase distances to points
       of $\mathcal{C}$.
    1. Show that $\eta_t = D/(G\sqrt{t})$ gives regret at most
       $\tfrac32 DG\sqrt{T}$, and that for $\eta_t = c/t$ the bound grows
       linearly in $T$ for every $c > 0$.
    1. Combine these two bounds with the decay rates of Exercise
       [AdaGrad from the metric view](#ex_mdl-adaptive-stochastic-methods-adagrad-metric-view)c to
       explain why AdaGrad divides by $\sqrt{\mathbf{s}_t}$ rather than
       by $\mathbf{s}_t$.

1. <a id="ex_mdl-adaptive-stochastic-methods-rotation-sensitivity" name="ex_mdl-adaptive-stochastic-methods-rotation-sensitivity"></a>[code] **Rotation sensitivity.** ● Use `rotated`, `run` and the update
   factories of the `#adaptive-stochastic-methods-adam-vs-gd` cell.
    1. Show that the iterates of gradient descent and of heavy ball on
       $\mathbf{A}_\theta$ from $\mathbf{R}_\theta(1, 1)^\top$ are
       $\mathbf{R}_\theta$ times their iterates on the aligned valley, so
       that their step counts do not depend on $\theta$.
    1. For $\beta_1 = 0$ at $\theta = \pi/4$, print $f$ after $40{,}000$
       steps at each $\eta$ of the table's grid and compare it with the
       value $250\,\eta^2$ of the text. Which component of Adam supplies
       what survives of its advantage over gradient descent?
    1. Print Adam's effective per-coordinate steps at $\theta = \pi/16$.
       Why does even this small rotation remove most of the step-size ratio
       that Adam builds on the aligned valley?
    1. Exercise
       [Steepest descent in other norms](#ex_mdl-gradient-based-optimization-steepest-other-norms) of
       [Section 35.1](#sec_mdl-gradient-based-optimization) identifies
       $-\mathrm{sign}(\mathbf{g})$ as the steepest direction under the
       $\ell_\infty$ norm and $-\mathbf{U}\mathbf{V}^\top$ as the steepest
       direction under the spectral norm, where
       $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. Show that
       Adam with $\beta_1 = \beta_2 = 0$ and $\epsilon = 0$ steps along
       $-\mathrm{sign}(\mathbf{g}_t)$. Then let $\mathbf{Q}_1$ and
       $\mathbf{Q}_2$ be orthogonal, show that the map
       $\mathbf{G} \mapsto \mathbf{U}\mathbf{V}^\top$ commutes with
       $\mathbf{G} \mapsto \mathbf{Q}_1 \mathbf{G} \mathbf{Q}_2$, and give a
       $2 \times 2$ example in which the sign map does not. What does this
       suggest about the rotation sensitivity of Muon compared with Adam?

1. <a id="ex_mdl-adaptive-stochastic-methods-adamw-linf" name="ex_mdl-adaptive-stochastic-methods-adamw-linf"></a>[extended] **AdamW's implicit $\ell_\infty$ constraint.** ●● The
   proposition of [Decoupled Weight Decay](#subsec_mdl-decoupled-weight-decay) found that the
   fixed points of AdamW lie in the box $|w_i| < 1/\lambda$ and, as
   $\epsilon \to 0$, on its boundary wherever the gradient does not vanish.
   Xie & Li (2024) prove that if full-batch AdamW with
   $\beta_1 \le \beta_2$ and a nonincreasing step schedule with divergent
   sum converges, its limit is a KKT point of
   $\min_{\mathbf{w}} \ell(\mathbf{w})$ subject to
   $\|\mathbf{w}\|_\infty \le 1/\lambda$.
    1. A feasible $\mathbf{w}$ is a KKT point of this problem
       ([Section 35.6](#sec_mdl-constrained-optimization-duality) derives the
       conditions in general) when every
       coordinate satisfies $\partial_i \ell(\mathbf{w}) = 0$ if
       $|w_i| < 1/\lambda$ and $w_i\, \partial_i \ell(\mathbf{w}) \le 0$ if
       $|w_i| = 1/\lambda$. Show that at such a
       point no feasible direction decreases $\ell$ to first order.
    1. Set $\epsilon = 0$, the setting of the theorem, in the AdamW
       condition [Eq. 35.5.8](#eq_mdl-opt-adamw-fixed-point). Show that a coordinate with
       $\partial_i \ell \ne 0$ satisfies the KKT conditions. Why does the
       condition alone not show $|w_i| \le 1/\lambda$ for a coordinate whose
       gradient vanishes?
    1. Generate linearly separable logistic-regression data with $n = 100$,
       $d = 5$, standard normal features, and labels
       $y_i = \mathrm{sign}(\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}})$,
       so that the unregularized loss has no finite minimizer. Run
       full-batch AdamW with $\epsilon = 10^{-16}$ for $5 \times 10^4$
       steps, with $\eta$ decaying from $10^{-2}$ to $0$ by a cosine
       schedule, for $\lambda \in \{0.05, 0.1, 0.2\}$. Compare the result
       with the solution of the box-constrained problem computed by
       projected gradient descent, which here clips every coordinate to
       $[-1/\lambda, 1/\lambda]$ after each gradient step, and with Adam on
       $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$.
    1. Repeat the AdamW runs with minibatch gradients of size $10$ and $50$.
       Where does the iterate end up relative to the box, and why?
    1. What does $\lambda$ control in AdamW according to these results, and
       how does that differ from the Gaussian-prior reading of $\lambda$ in
       [Section 36.6](33_chapter_mdl-probability-statistics.md#sec_mdl-maximum_likelihood)?

1. **The Kronecker identity and its cost.** Use column stacking for
   $\mathrm{vec}$.
    1. Prove $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$
       by writing out column $j$ of the product, and prove
       $(\mathbf{B} \otimes \mathbf{D})(\mathbf{B}' \otimes \mathbf{D}') = (\mathbf{B}\mathbf{B}') \otimes (\mathbf{D}\mathbf{D}')$.
    1. Deduce [Eq. 35.5.9](#eq_mdl-opt-kronecker) for symmetric invertible
       factors. Which formula replaces it for factors that are not
       symmetric, and which for row stacking?
    1. For an $m \times n$ layer, count the operations needed to invert the
       full $mn \times mn$ matrix and apply it, against inverting the two
       factors and applying them by [Eq. 35.5.9](#eq_mdl-opt-kronecker)
       ($O(m^3 + n^3 + mn(m + n))$). Evaluate both counts at $m = n = 4096$
       and at $m = 4096$, $n = 16384$.
    1. For a single gradient $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$,
       set $\mathbf{P}_{\mathrm{l}} = \mathbf{G}\mathbf{G}^\top$ and
       $\mathbf{P}_{\mathrm{r}} = \mathbf{G}^\top\mathbf{G}$. Show that the
       Shampoo step $\mathbf{P}_{\mathrm{l}}^{-1/4}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-1/4}$
       equals $\mathbf{U}\mathbf{V}^\top$. What must the inverse fourth root
       mean when $\mathbf{G}$ is not square, and which singular vectors does
       the result keep?

[Discussions](https://d2l.discourse.group/t/36829)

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
distance $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ over the disk
$\|\mathbf{x}\| \le 1$, reaching the optimal value $f = 8$. Yet the gradient
there is $(-2.4, -3.2)$, nowhere near zero. What makes $(0.6, 0.8)$ optimal is
that no *allowed* direction lowers $f$: every move that keeps
$\|\mathbf{x}\| \le 1$ either increases $f$ or leaves it unchanged to first
order. To handle problems like this, we need both a replacement for the
zero-gradient condition and a replacement for plain gradient descent, which on
its own would step right out of the feasible set.

The replacement for "the gradient is zero" introduces one scalar per
constraint, called its *multiplier*, which measures how hard the optimum
presses against that constraint. At $(0.6, 0.8)$ the boundary pushes back with
strength $4$ along the outward normal, so that
$(-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$. Multipliers give us the
first-order optimality conditions: Lagrange's condition for equality
constraints, and the Karush--Kuhn--Tucker (KKT) conditions for inequalities.
Meanwhile, the projection that mapped $(3, 4)$ to $(0.6, 0.8)$ suggests a
direct algorithm: take an ordinary gradient step, then project back to the
nearest feasible point. And when a hard boundary is replaced by a kinked
penalty, such as the absolute-value penalty that the lasso places on each
weight, the projection generalizes to a *proximal step*, which drives small
weights to exact zeros. Throughout the section, convexity
([Section 35.3](#sec_mdl-convexity)) is what turns these conditions into guarantees of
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
$f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ with
$\mathbf{y} = (3, 4)$ over the unit circle, written as
$h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$. More generally, we want
to minimize a differentiable objective $f : \mathbb{R}^n \to \mathbb{R}$
subject to a single equality constraint,

$$
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad h(\mathbf{x}) = 0.
$$

Because the feasible set is a surface (a curve in two dimensions) rather than a
full-dimensional region, every feasible move must stay on that surface.

[Figure: Minimizing $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$ with…](#fig_mdl-opt-lagrange-tangency) illustrates the geometric signature of
an optimum. Suppose we stand at a feasible point where a level set of $f$
*crosses* the circle. Then $\nabla f$ has a nonzero component along the circle,
so sliding along the circle opposite that component reduces $f$ without leaving
the feasible set. Such a point cannot be optimal. An optimum can occur only
where the level set is *tangent* to the circle, so that every move along the
circle leaves $f$ unchanged to first order. Since tangent curves share parallel
normal vectors, $\nabla f$ must be a scalar multiple of $\nabla h$ at the
optimum.

![Minimizing $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$ with $\mathbf{y}=(3,4)$ on the unit circle $h(\mathbf{x})=0$. Where a level set crosses the circle, $\nabla f$ has a component along the constraint, giving a feasible descent direction. At $\mathbf{x}^\star=(0.6,0.8)$ the level set is tangent to the circle and $\nabla f=-4\,\nabla h$. The antipode $(-0.6,-0.8)$ also satisfies the tangency condition, with $\nu=-6$, and is the maximum.](img/mdl-opt-lagrange-tangency.svg)

<a id="fig_mdl-opt-lagrange-tangency" name="fig_mdl-opt-lagrange-tangency"></a>

**Proposition (Lagrange condition).** *Let $\mathbf{x}^\star$ be a local
minimum of $f$ on $\{\mathbf{x} : h(\mathbf{x}) = 0\}$. Assume that $f$ is
differentiable at $\mathbf{x}^\star$, that $h$ is continuously differentiable
near $\mathbf{x}^\star$, and that $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$.
Then there exists a unique scalar $\nu^\star$, the **Lagrange multiplier**,
such that*

$$
\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}.
$$

<p align="right">(35.6.1)</p>

<a id="eq_mdl-opt-lagrange-condition" name="eq_mdl-opt-lagrange-condition"></a>

In words, the gradient of the objective is balanced by a multiple of the
constraint's normal vector. This is the same Lagrange condition proved in
[Constrained Optimization and Lagrange Multipliers](31_chapter_mdl-calculus.md#subsec_mdl-lagrange), where the constraint is written as
$g(\mathbf{x}) = c$ and the condition as $\nabla f = \mu\,\nabla g$. Setting
$h = g - c$ and $\nu = -\mu$ reconciles the two forms; we use the plus sign
here because it matches the sign of the Lagrangian introduced next.

Checking the tangent point $(0.6, 0.8)$ in [Figure: Minimizing $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$ with…](#fig_mdl-opt-lagrange-tangency),
we have $\nabla f = \mathbf{x} - \mathbf{y} = (-2.4, -3.2)$ and
$\nabla h = \mathbf{x} = (0.6, 0.8)$. The two vectors are indeed parallel, with
$\nabla f = -4\,\nabla h$, which gives $\nu^\star = 4$.

The assumption $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ is our first
example of a **constraint qualification**, and it is essential rather than a
technicality. Consider minimizing $f(\mathbf{x}) = x_1$ subject to
$h(\mathbf{x}) = x_1^2 + x_2^2 = 0$. The feasible set consists of the single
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
\mathcal{L}(\mathbf{x}, \nu) = f(\mathbf{x}) + \nu\, h(\mathbf{x}).
$$

<p align="right">(35.6.2)</p>

<a id="eq_mdl-opt-lagrangian-eq" name="eq_mdl-opt-lagrangian-eq"></a>

Setting all partial derivatives of $\mathcal{L}$ to zero yields

$$
\nabla_{\mathbf{x}} \mathcal{L} = \nabla f + \nu\, \nabla h = \mathbf{0}
\qquad\textrm{and}\qquad
\frac{\partial \mathcal{L}}{\partial \nu} = h(\mathbf{x}) = 0,
$$

recovering [Eq. 35.6.1](#eq_mdl-opt-lagrange-condition) and the equality constraint
together. In this way, a constrained optimization problem in $\mathbf{x}$
becomes an unconstrained stationarity problem in $(\mathbf{x}, \nu)$.

Let us solve the unit-circle problem using the Lagrangian. Stationarity with
respect to $\mathbf{x}$ gives
$\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$,
so $\mathbf{x} = \mathbf{y}/(1 + \nu)$ must lie on the line through the origin
and $\mathbf{y}$. Enforcing feasibility, $\|\mathbf{x}\| = 1$, then requires
$|1 + \nu| = \|\mathbf{y}\| = 5$, which produces two solutions:

* $\nu = 4$: $\mathbf{x} = (0.6, 0.8)$, at distance $4$ from $\mathbf{y}$, with $f = 8$;
* $\nu = -6$: $\mathbf{x} = (-0.6, -0.8)$, at distance $6$ from $\mathbf{y}$, with $f = 18$.

The second solution is the point on the circle *farthest* from $\mathbf{y}$.
This highlights an important caveat: the Lagrange condition is necessary, not
sufficient, because it holds at every stationary point of $f$ along the
surface, including maxima and saddles. Here the sign of the multiplier
distinguishes the minimum from the maximum. When we move to inequality
constraints in the next section, the KKT conditions will turn that sign into a
general rule.

When there are multiple equality constraints $h_j(\mathbf{x}) = 0$ for
$j = 1, \ldots, p$, each constraint receives its own multiplier and the
Lagrangian becomes $\mathcal{L} = f + \sum_j \nu_j h_j$. Provided that the
constraint gradients $\nabla h_j(\mathbf{x}^\star)$ are linearly independent,
the same reasoning shows that $\nabla f(\mathbf{x}^\star)$ lies in the *span*
of the constraint normals—that is, the objective gradient is balanced by a
linear combination of the constraint gradients.

#### The Closest Point on a Hyperplane <a id="subsec_mdl-closest-point" name="subsec_mdl-closest-point"></a>

The simplest constrained problem with a linear constraint asks for the point on
a hyperplane closest to the origin: minimize
$f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|^2$ subject to
$h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$. Setting the gradient of
$\mathcal{L} = \tfrac12\|\mathbf{x}\|^2 + \nu(\mathbf{a}^\top\mathbf{x} - b)$
to zero gives $\mathbf{x} + \nu\mathbf{a} = \mathbf{0}$, so the closest point
must lie along the normal vector $\mathbf{a}$. Substituting
$\mathbf{x} = -\nu\mathbf{a}$ into the constraint yields
$-\nu\|\mathbf{a}\|^2 = b$, which fixes $\nu^\star = -b/\|\mathbf{a}\|^2$. The
solution and optimal value are therefore

$$
\mathbf{x}^\star = \frac{b}{\|\mathbf{a}\|^2}\,\mathbf{a},
\qquad
p^\star = \frac{b^2}{2\,\|\mathbf{a}\|^2}.
$$

Geometrically, the nearest point sits at distance $b/\|\mathbf{a}\|$ along the
unit normal $\mathbf{a}/\|\mathbf{a}\|$, matching the projection formula of
[Section 33.1](30_chapter_mdl-linear-algebra.md#sec_mdl-geometry-linear-algebraic-ops).

For $\mathbf{a} = (3, 4)$ and $b = 5$, we land on $(0.6, 0.8)$ once again, this
time with $\nu^\star = -0.2$ and $p^\star = \tfrac12$: the line
$3x_1 + 4x_2 = 5$ is tangent to the unit circle at $(0.6, 0.8)$. Notice that
the multiplier is more than an algebraic helper. If we nudge $b$ from $5$ to
$5.1$, pushing the line slightly farther from the origin, the optimal value
rises by about $0.02 = -\nu^\star \cdot 0.1$. As
[Multipliers as Prices](#subsec_mdl-shadow-prices) will show in full generality, this is what a
multiplier always measures: the sensitivity of the optimal value to shifting
its constraint.

### Inequality Constraints and the KKT Conditions <a id="subsec_mdl-kkt-conditions" name="subsec_mdl-kkt-conditions"></a>

#### Active and Inactive Constraints <a id="active-and-inactive-constraints" name="active-and-inactive-constraints"></a>

Most constraints in machine learning are one-sided: a norm must be at most $r$,
a probability at least $0$, or a resource budget not exceeded. We write
inequality constraints in the standard form

$$
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad g_i(\mathbf{x}) \le 0,\; i = 1, \ldots, m,
$$

so that each $g_i$ is negative strictly inside its region and zero along its
boundary. At a solution $\mathbf{x}^\star$, every inequality falls into one
of two regimes. If $g_i(\mathbf{x}^\star) < 0$, the constraint is
**inactive**: the solution lies strictly inside the region, so locally the
constraint has no effect. If $g_i(\mathbf{x}^\star) = 0$, the constraint is
**active**: the solution sits right on the boundary, where the inequality acts
like an equality.

Gradient clipping illustrates both regimes cleanly. Suppose we project a vector
$\mathbf{y}$ onto the Euclidean ball of radius $r$ by minimizing
$f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ subject to
$g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - r^2) \le 0$. Introducing a
multiplier $\lambda$, stationarity of $f + \lambda g$ yields
$(\mathbf{x} - \mathbf{y}) + \lambda\mathbf{x} = \mathbf{0}$, so
$\mathbf{x} = \mathbf{y}/(1 + \lambda)$ is always a radial rescaling of
$\mathbf{y}$. Which regime applies depends on $\|\mathbf{y}\|$:

* If $\|\mathbf{y}\| \le r$, then $\mathbf{y}$ is already feasible and
  minimizes $f$ outright. The constraint is inactive, $\lambda^\star = 0$, and
  $\mathbf{x}^\star = \mathbf{y}$; for example, $\mathbf{y} = (0.3, 0.4)$ with
  $r = 1$ stays untouched.
* If $\|\mathbf{y}\| > r$, no interior point can be optimal, because any
  interior minimum would have to be an unconstrained minimum of $f$, and the
  only unconstrained minimum is the infeasible point $\mathbf{y}$. The
  constraint must therefore be active, and $\|\mathbf{x}^\star\| = r$ forces
  $\lambda^\star = \|\mathbf{y}\|/r - 1 > 0$. For $\mathbf{y} = (3, 4)$ and
  $r = 1$, we get $\lambda^\star = 4$, $\mathbf{x}^\star = (0.6, 0.8)$, and
  $p^\star = \tfrac12 \cdot 4^2 = 8$.

Both cases collapse into a single formula,

$$
\mathbf{x}^\star = \frac{\mathbf{y}}{\max\left(1,\; \|\mathbf{y}\|/r\right)},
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
$\lambda > 0$ says that the downhill direction $-\nabla f$ pulls outward,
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
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad
g_i(\mathbf{x}) \le 0,\; i = 1, \ldots, m, \qquad h_j(\mathbf{x}) = 0,\; j = 1, \ldots, p.
$$

<p align="right">(35.6.3)</p>

<a id="eq_mdl-opt-standard-problem" name="eq_mdl-opt-standard-problem"></a>

Its **Lagrangian** assigns one multiplier to each constraint, with the
inequality multipliers required to be nonnegative:

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}) + \sum_{i=1}^m \lambda_i\, g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j\, h_j(\mathbf{x}),
\qquad \lambda_i \ge 0.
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
&& \nabla f(\mathbf{x}^\star) + \textstyle\sum_i \lambda_i^\star \nabla g_i(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}, \\
&\textrm{primal feasibility:}
&& g_i(\mathbf{x}^\star) \le 0, \qquad h_j(\mathbf{x}^\star) = 0, \\
&\textrm{dual feasibility:}
&& \lambda_i^\star \ge 0, \\
&\textrm{complementary slackness:}
&& \lambda_i^\star\, g_i(\mathbf{x}^\star) = 0 \quad \textrm{for every } i.
\end{aligned}
$$

<p align="right">(35.6.5)</p>

<a id="eq_mdl-opt-kkt" name="eq_mdl-opt-kkt"></a>

We have already seen the first three conditions in our examples: a balance of
gradients, satisfaction of the constraints themselves, and the one-way sign
restriction on inequality multipliers. The fourth, **complementary slackness**,
states that for each $i$ at least one of $\lambda_i^\star$ and
$g_i(\mathbf{x}^\star)$ must vanish. Consequently, every inactive constraint
($g_i(\mathbf{x}^\star) < 0$) automatically gets $\lambda_i^\star = 0$ and
drops out of the stationarity equation. Keep in mind a subtle asymmetry: a
positive multiplier guarantees that a constraint is active, but an active
constraint can still have $\lambda_i^\star = 0$ if it happens to touch
$\mathbf{x}^\star$ without exerting any force. In the ball-projection example,
complementary slackness encodes the exact case split we carried out by hand,
and at $(0.6, 0.8)$ we have $\lambda^\star g(\mathbf{x}^\star) = 4 \cdot 0 = 0$.

[Figure: Geometry of the KKT conditions on a feasible region defined by two…](#fig_mdl-opt-kkt-active-set) shows the geometry of stationarity and
dual feasibility together. At the optimum, the descent direction $-\nabla f$
must be a nonnegative linear combination of the outward normals of the active
constraints. Equivalently, $-\nabla f$ lies inside the cone spanned by those
outward normals (the *normal cone*), while inactive constraints contribute nothing.

![Geometry of the KKT conditions on a feasible region defined by two inequality constraints. In (a), one constraint is active at $\mathbf{x}^\star$ and the other is inactive: $-\nabla f$ aligns with the active outward normal with $\lambda_1 > 0$, while $\lambda_2 = 0$. In (b), both constraints are active at a corner, so $-\nabla f$ must lie in the shaded normal cone spanned by both outward normals. Orange arcs show level sets of $f$ around its unconstrained minimizer (+).](img/mdl-opt-kkt-active-set.svg)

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
[Eq. 35.6.3](#eq_mdl-opt-standard-problem) with $f$, $g_i$, and $h_j$ continuously
differentiable. If the gradients of all active inequality constraints together
with the gradients of all equality constraints,
$\{\nabla g_i(\mathbf{x}^\star) : g_i(\mathbf{x}^\star) = 0\} \cup \{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\}$,
are linearly independent, then multipliers satisfying [Eq. 35.6.5](#eq_mdl-opt-kkt)
are guaranteed to exist (Nocedal & Wright (2006), chapter 12). LICQ
directly generalizes $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, and
Exercise [Degenerate constraints](#ex_mdl-constrained-degenerate-constraints) illustrates what
can go wrong when it fails.

For convex problems, there is a much simpler check that requires finding only
a single feasible point rather than inspecting gradients at the unknown
solution. Call problem [Eq. 35.6.3](#eq_mdl-opt-standard-problem) *convex* when $f$
and every $g_i$ are convex and every $h_j$ is affine. A convex problem
satisfies **Slater's condition** (Slater, 1950) if there exists a point
$\bar{\mathbf{x}}$ such that

$$
\begin{aligned}
g_i(\bar{\mathbf{x}}) &< 0 \quad\textrm{for every } g_i \textrm{ that is not affine}, \\
g_i(\bar{\mathbf{x}}) &\le 0 \quad\textrm{for every affine } g_i, \\
h_j(\bar{\mathbf{x}}) &= 0 \quad\textrm{for every } j.
\end{aligned}
$$

<p align="right">(35.6.6)</p>

<a id="eq_mdl-opt-slater" name="eq_mdl-opt-slater"></a>

In plain terms, $\bar{\mathbf{x}}$ must be feasible and lie strictly inside
every curved inequality constraint; if all constraints are affine, then mere
feasibility already satisfies Slater's condition. (When $f$ or some $g_i$ is
defined only on a subset of $\mathbb{R}^n$, which will not occur here,
$\bar{\mathbf{x}}$ must also lie in the relative interior of that domain.) For
the Euclidean ball, $\bar{\mathbf{x}} = \mathbf{0}$ immediately works because
$g(\mathbf{0}) = -r^2/2 < 0$. Whenever Slater's condition holds for a convex
problem with differentiable $f$ and $g_i$, every minimum is a KKT point
(Boyd & Vandenberghe, 2004). The deeper reason is strong duality, which
[Strong Duality](#subsec_mdl-strong-duality) derives from the very same condition.

Convexity also settles the second question, giving the single most useful
result of this section.

**Proposition (KKT sufficiency under convexity).** *In problem
[Eq. 35.6.3](#eq_mdl-opt-standard-problem), let $f$ and every $g_i$ be convex and
differentiable and every $h_j$ affine. If
$(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$
satisfies the KKT conditions [Eq. 35.6.5](#eq_mdl-opt-kkt), then $\mathbf{x}^\star$ is
a global minimum.*

**Proof.** Define
$\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$.
Because $\lambda_i^\star \ge 0$, $\varphi$ is a nonnegative combination of
convex functions plus affine terms, so $\varphi$ is convex. Stationarity says
$\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$, which means $\mathbf{x}^\star$
is a *global* minimizer of $\varphi$ over all of $\mathbb{R}^n$. Now pick any
feasible $\mathbf{x}$. Since $\lambda_i^\star \ge 0$, $g_i(\mathbf{x}) \le 0$,
and $h_j(\mathbf{x}) = 0$, we have

$$
f(\mathbf{x}) \;\ge\; f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})
= \varphi(\mathbf{x}) \;\ge\; \varphi(\mathbf{x}^\star)
= f(\mathbf{x}^\star),
$$

where the final equality follows from complementary slackness
($\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$) and primal feasibility
($h_j(\mathbf{x}^\star) = 0$). $\blacksquare$

Notice a broader principle tucked inside this short proof. For *any* fixed
multipliers with $\boldsymbol{\lambda} \ge 0$, the first inequality holds for
every feasible $\mathbf{x}$, so minimizing the Lagrangian over $\mathbf{x}$
always yields a lower bound on the constrained optimum; at the KKT
multipliers, that lower bound is exact. [Section 35.7](#sec_mdl-lagrangian-duality)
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
\Pi_C(\mathbf{y}) = \mathop{\mathrm{argmin}}_{\mathbf{x} \in C}\; \tfrac12 \|\mathbf{x} - \mathbf{y}\|^2.
$$

Why does a unique minimizer always exist? Because we can intersect $C$ with a
large closed ball centered at $\mathbf{y}$ without excluding the optimum; that
intersection is closed and bounded (hence compact), so the continuous objective
attains its minimum there. Strict convexity of the squared distance then rules
out ties, making $\Pi_C$ a well-defined map.

We have already computed two projections in closed form: onto a hyperplane (the
closest-point problem) and onto a ball (the clipping formula). Projection onto
a half-space $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \ge b\}$ follows
immediately from the hyperplane formula. If $\mathbf{y}$ already satisfies the
inequality, we leave it alone; if it violates it, we move straight along
$\mathbf{a}$ onto the boundary hyperplane:

$$
\Pi(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\; b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|^2}\,\mathbf{a}.
$$

Projections onto closed convex sets obey a remarkably clean geometric
characterization. Let $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$ be the minimizer
of $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ over $C$. For any other point
$\mathbf{x} \in C$, convexity guarantees that the entire line segment from
$\hat{\mathbf{x}}$ to $\mathbf{x}$ stays inside $C$. Moving from
$\hat{\mathbf{x}}$ toward $\mathbf{x}$ therefore cannot decrease the objective
to first order, so its directional derivative is nonnegative:
$(\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$.
Flipping the sign gives the **obtuse-angle inequality** (or variational
inequality):

$$
\left(\mathbf{y} - \Pi_C(\mathbf{y})\right)^\top \left(\mathbf{x} - \Pi_C(\mathbf{y})\right) \;\le\; 0
\qquad \textrm{for all } \mathbf{x} \in C.
$$

<p align="right">(35.6.7)</p>

<a id="eq_mdl-opt-proj-variational" name="eq_mdl-opt-proj-variational"></a>

Geometrically, the *residual* vector $\mathbf{y} - \Pi_C(\mathbf{y})$ forms an
angle of at least $90^\circ$ with the vector from $\Pi_C(\mathbf{y})$ to every
point $\mathbf{x} \in C$ ([Figure: (a) The residual $\mathbf{y}-\Pi_C(\mathbf{y})$ makes an angle of at…](#fig_mdl-opt-projection-inequality), panel
(a)). Put differently, the hyperplane through $\Pi_C(\mathbf{y})$ with normal
$\mathbf{y} - \Pi_C(\mathbf{y})$ is a *supporting hyperplane* of $C$, keeping
the entire set $C$ on its far side.

![(a) The residual $\mathbf{y}-\Pi_C(\mathbf{y})$ makes an angle of at least $90^\circ$ with every direction into $C$, so $C$ lies entirely on the far side of the supporting line through $\Pi_C(\mathbf{y})$. (b) Projection onto a closed convex set never increases distances: $\|\mathbf{u}-\mathbf{v}\|\le\|\mathbf{x}-\mathbf{x}'\|$.](img/mdl-opt-projection-inequality.svg)

<a id="fig_mdl-opt-projection-inequality" name="fig_mdl-opt-projection-inequality"></a>

Let us check this inequality on our running example. For $\mathbf{y} = (3, 4)$
projected onto the unit disk, the residual is
$(2.4, 3.2) = 4\,(0.6, 0.8)$—once again, the multiplier times the outward
normal. For any $\mathbf{x}$ with $\|\mathbf{x}\| \le 1$,

$$
(2.4, 3.2)^\top\bigl(\mathbf{x} - (0.6, 0.8)\bigr) = 4\,(0.6x_1 + 0.8x_2) - 4 \;\le\; 4\,\|\mathbf{x}\| - 4 \;\le\; 0,
$$

where the first inequality uses Cauchy--Schwarz,
$\mathbf{u}^\top\mathbf{v} \le \|\mathbf{u}\|\,\|\mathbf{v}\|$. The supporting
line here is $3x_1 + 4x_2 = 5$, the very hyperplane from our closest-point
example.

Just as importantly, the obtuse-angle inequality is also *sufficient*. Suppose
some point $\hat{\mathbf{x}} \in C$ satisfies
[Eq. 35.6.7](#eq_mdl-opt-proj-variational), and write
$\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$, whose gradient
at $\hat{\mathbf{x}}$ is $\hat{\mathbf{x}} - \mathbf{y}$. Because a convex
differentiable function always lies above its tangent planes
([Section 35.3](#sec_mdl-convexity)), we have
$\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}})$.
The last term is nonnegative for every $\mathbf{x} \in C$ by assumption, so
$\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}})$ across all of $C$, proving
that $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$. Thus
[Eq. 35.6.7](#eq_mdl-opt-proj-variational) *completely characterizes* the projection.
Every property we need for projected algorithms flows directly from it,
beginning with the fact that projections never stretch distances.

**Proposition (projections are nonexpansive).** *For a nonempty closed convex
set $C$ and all $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$,*

$$
\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \;\le\; \|\mathbf{x} - \mathbf{y}\|.
$$

**Proof.** Set $\mathbf{u} = \Pi_C(\mathbf{x})$ and $\mathbf{v} = \Pi_C(\mathbf{y})$.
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
\|\mathbf{u} - \mathbf{v}\|^2 \;\le\; (\mathbf{x} - \mathbf{y})^\top (\mathbf{u} - \mathbf{v})
\;\le\; \|\mathbf{x} - \mathbf{y}\|\, \|\mathbf{u} - \mathbf{v}\|
$$

by Cauchy--Schwarz. Dividing by $\|\mathbf{u} - \mathbf{v}\|$ finishes the
proof (and when $\|\mathbf{u} - \mathbf{v}\| = 0$ the claim is trivial).
$\blacksquare$

Panel (b) of [Figure: (a) The residual $\mathbf{y}-\Pi_C(\mathbf{y})$ makes an angle of at…](#fig_mdl-opt-projection-inequality) depicts this visually:
two points outside the disk are always at least as far apart as their
projections. Convexity of $C$ is essential here. Take the nonconvex two-point
set $C = \{-1, 1\}$: then $y = 0.01$ projects to $1$ while $y = -0.01$ projects
to $-1$, turning an input gap of $0.02$ into an output gap of $2$—and at
$y = 0$ the projection is not even unique. Projecting onto a nonconvex set can
be both discontinuous and multivalued.

#### Projected Gradient Descent <a id="projected-gradient-descent" name="projected-gradient-descent"></a>

**Projected gradient descent** (PGD) turns projection into an iterative solver
by projecting after every gradient step:

$$
\mathbf{x}_{k+1} = \Pi_C\left(\mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k)\right).
$$

<p align="right">(35.6.8)</p>

<a id="eq_mdl-opt-pgd" name="eq_mdl-opt-pgd"></a>

Every iterate stays feasible by construction. Better yet, the fixed points of
PGD are precisely the constrained stationary points. For any differentiable
$f$, closed convex $C$, and step size $\eta > 0$, the fixed-point equation
$\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta \nabla f(\mathbf{x}^\star))$
holds if and only if $\mathbf{x}^\star \in C$ satisfies the obtuse-angle
inequality [Eq. 35.6.7](#eq_mdl-opt-proj-variational) with
$\mathbf{y} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$. Cancelling
$\mathbf{x}^\star$ and dividing by $\eta > 0$ turns that inequality into

$$
\nabla f(\mathbf{x}^\star)^\top (\mathbf{x} - \mathbf{x}^\star) \;\ge\; 0
\qquad \textrm{for all } \mathbf{x} \in C.
$$

In plain words, no feasible direction is a descent direction. This is the
general constrained first-order condition, reducing to
$\nabla f(\mathbf{x}^\star) = \mathbf{0}$ when $C = \mathbb{R}^n$. When $f$ is
convex, the tangent-plane inequality immediately makes this condition
sufficient for a global minimum; when $f$ is nonconvex, it certifies
stationarity. And when $C = \{\mathbf{x} : g_i(\mathbf{x}) \le 0\}$ for
differentiable convex $g_i$ satisfying Slater's condition, it is equivalent to
the KKT conditions.

Does the extra projection step slow gradient descent down? Remarkably, no—and
nonexpansiveness gives a three-line proof.

**Proposition (PGD contracts at least as fast as GD).** *Let $C$ be nonempty,
closed, and convex, let $f$ be twice continuously differentiable with
$\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ for some
$0 < \mu \le L$, let $\mathbf{x}^\star$ be the minimizer of $f$ over $C$, and
let $\eta > 0$. Then the iterates of [Eq. 35.6.8](#eq_mdl-opt-pgd) satisfy*

$$
\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \;\le\; \rho\, \|\mathbf{x}_k - \mathbf{x}^\star\|,
\qquad \rho = \max\left(|1 - \eta\mu|,\; |1 - \eta L|\right).
$$

<p align="right">(35.6.9)</p>

<a id="eq_mdl-opt-pgd-contraction" name="eq_mdl-opt-pgd-contraction"></a>

**Proof.** (i) Because $\mathbf{x}^\star$ is a fixed point of PGD, we can write
$\mathbf{x}^\star = \Pi_C(\mathbf{b})$ with
$\mathbf{b} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$.
(ii) That choice of $\mathbf{b}$ is the key step: applying nonexpansiveness to
$\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)$ and $\mathbf{b}$ strips away the
projection altogether,

$$
\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \;\le\; \left\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\left(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\right)\right\|.
$$

(iii) By the fundamental theorem of calculus along the segment joining
$\mathbf{x}^\star$ to $\mathbf{x}_k$, we have
$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \bar{\mathbf{H}}(\mathbf{x}_k - \mathbf{x}^\star)$,
where
$\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$.
This averaged Hessian is symmetric with all eigenvalues in $[\mu, L]$, so every
eigenvalue of $\mathbf{I} - \eta\bar{\mathbf{H}}$ has the form $1 - \eta h$
with $h \in [\mu, L]$ and magnitude at most $\rho$. The right-hand side is
therefore at most $\rho\,\|\mathbf{x}_k - \mathbf{x}^\star\|$. $\blacksquare$

Once step (ii) removes the projection, all that remains is the contraction of
unconstrained gradient descent. For a quadratic
$f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, we have
$\bar{\mathbf{H}} = \mathbf{A}$, and step (iii) recovers the exact per-mode
factor $|1 - \eta\lambda_i(\mathbf{A})|$ from
[Section 35.1](#sec_mdl-gradient-based-optimization), which is strictly less than $1$
whenever $0 < \eta < 2/L$. For a convex $L$-smooth $f$ that is not strongly
convex, PGD with $\eta = 1/L$ likewise preserves gradient descent's $O(1/k)$
objective-value rate (Nesterov, 2018).

Let us test how tight the contraction factor $\rho$ is in practice. Consider
the ill-conditioned quadratic
$f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ with condition number
$\kappa = 10^3$, minimized over the half-space $x_1 + x_2 \ge 1$ (written
$g(\mathbf{x}) = 1 - x_1 - x_2 \le 0$). We can solve the KKT conditions by
hand: the unconstrained minimizer $\mathbf{0}$ is infeasible, so the constraint
must be active. Stationarity, $(x_1, 1000\,x_2) - \lambda(1, 1) = \mathbf{0}$,
gives $x_1 = \lambda$ and $x_2 = \lambda/1000$, and plugging these into
$x_1 + x_2 = 1$ yields $\lambda^\star = 1000/1001 \approx 0.999$,
$\mathbf{x}^\star = (1000/1001,\; 1/1001) \approx (0.999, 0.001)$, and
$p^\star = 500/1001 \approx 0.4995$.

Now run PGD with step size $\eta = 0.0015$, safely below the stability limit
$2/L = 0.002$. The proposition guarantees a per-step factor of
$\rho = \max(1 - \eta,\ |1 - 1000\,\eta|) = 0.9985$. Starting from $(3, 4)$ at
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
coordinate $x_2$ collapses within a few dozen iterations, while the flat
coordinate $x_1$ creeps inward by the factor $1 - \eta$ per step, just as in
unconstrained gradient descent. Reaching the boundary line from $x_1 = 3$
takes roughly $\log 3 / \eta \approx 730$ steps. From step $733$ onward, every
update hits the boundary and is projected onto the line $x_1 + x_2 = 1$. Along
that line, the quadratic has curvature $(1 + 1000)/2 = 500.5$, so the distance
to $\mathbf{x}^\star$ shrinks by $1 - 500.5\,\eta = 0.249$ per step—the exact
rate of one-dimensional gradient descent along the line—and just a handful of
additional steps finish the run. While $\rho$ must guard against the worst
curvature anywhere in the plane, once the constraint becomes active only the
curvature *along the boundary* matters. Finally, notice the gradient at
termination: $(0.999, 0.999) = \lambda^\star(1, 1) = -\lambda^\star\nabla g$.
Far from vanishing, it hands us back the multiplier $\lambda^\star = 1000/1001$
we derived by hand.

PGD is a workhorse whenever $\Pi_C$ is inexpensive to compute. Nonnegativity
constraints project onto the nonnegative orthant simply by zeroing negative
entries, and max-norm constraints on the rows of a weight matrix rescale each
row onto a ball after every update. Perhaps the most famous deep learning
application is generating adversarial examples via projected gradient ascent
on an input perturbation $\boldsymbol{\delta}$ with
$\|\boldsymbol{\delta}\|_\infty \le \epsilon$, where projection simply clips
each entry to $[-\epsilon, \epsilon]$ (Madry et al., 2018).
Keep in mind that gradient clipping also uses a ball projection, but it
projects the *gradient vector* rather than the parameters, so it is not PGD
for any constraint on the weights
(Exercise [Projected fixed points](#ex_mdl-constrained-projected-fixed-points) highlights the
difference). What clipping does achieve is a step that stays safe where the
curvature grows with the gradient ([Relaxed Smoothness and Gradient Clipping](#subsec_mdl-relaxed-smoothness)).

#### Projection onto the Simplex <a id="projection-onto-the-simplex" name="projection-onto-the-simplex"></a>

Attention weights and class probabilities live on the **probability simplex**
$\Delta = \{\mathbf{x} : \mathbf{x} \ge 0,\; \sum_i x_i = 1\}$. Given a vector
of real scores $\mathbf{y}$, how do we find the closest point on $\Delta$? The
problem

$$
\min_{\mathbf{x}}\; \tfrac12\|\mathbf{x} - \mathbf{y}\|^2
\quad \textrm{subject to} \quad \textstyle\sum_i x_i = 1, \;\; -x_i \le 0,
$$

is a small **quadratic program** (QP)—a convex quadratic objective subject to
affine constraints—and the KKT conditions collapse it to finding a single
scalar. Introduce a multiplier $\tau$ for the sum constraint and multipliers
$\lambda_i \ge 0$ for the nonnegativity constraints $-x_i \le 0$. Stationarity
gives $x_i - y_i + \tau - \lambda_i = 0$, and complementary slackness splits
the coordinates into two groups. Wherever $x_i > 0$, we must have
$\lambda_i = 0$ and thus $x_i = y_i - \tau$. Wherever $x_i = 0$, stationarity
gives $\lambda_i = \tau - y_i$, and dual feasibility $\lambda_i \ge 0$ forces
$y_i \le \tau$. Putting both cases together gives

$$
x_i^\star = \max(y_i - \tau,\, 0),
\qquad \textrm{with } \tau \textrm{ set by } \sum_i \max(y_i - \tau,\, 0) = 1.
$$

<p align="right">(35.6.10)</p>

<a id="eq_mdl-opt-simplex" name="eq_mdl-opt-simplex"></a>

In other words, projecting onto the simplex simply shifts every score down by
the same threshold $\tau$ and clips negative results to zero. Remarkably, this
threshold formula automatically satisfies stationarity, complementary slackness,
dual feasibility, and nonnegativity for *any* $\tau$; the unit-sum budget
$\sum_i x_i = 1$ alone pins down $\tau$. Because the left-hand side
$\varphi(\tau) = \sum_i \max(y_i - \tau, 0)$ is continuous, piecewise linear,
and strictly decreasing wherever it is positive, there is a unique $\tau$ that
solves $\varphi(\tau) = 1$.

A quick hand calculation shows how to find $\tau$. Take the already-sorted
vector $\mathbf{y} = (0.9, 0.5, -0.2)$, and guess that the $k$ largest scores
survive above zero. Then the budget $\sum_{j \le k}(y_j - \tau) = 1$ predicts
the candidate threshold $\tau_k = (\sum_{j \le k} y_j - 1)/k$, which is
self-consistent only if the $k$-th score stays strictly above $\tau_k$:

* $k = 1$: $\tau_1 = -0.1$, and $y_1 = 0.9 > \tau_1$;
* $k = 2$: $\tau_2 = 0.2$, and $y_2 = 0.5 > \tau_2$;
* $k = 3$: $\tau_3 \approx 0.067$, but $y_3 = -0.2 < \tau_3$.

The largest valid choice is $k = 2$, giving $\tau = 0.2$ and
$\mathbf{x}^\star = (0.7, 0.3, 0)$ ([Figure: Projection of $\mathbf{y}=(0.9,0.5,-0.2)$ onto the probability…](#fig_mdl-opt-simplex-threshold)).
For comparison, softmax applied to the same scores yields $(0.50, 0.33, 0.17)$,
keeping every entry strictly positive.

![Projection of $\mathbf{y}=(0.9,0.5,-0.2)$ onto the probability simplex in (a): every score is shifted down by the threshold $\tau=0.2$ and clipped at zero, with $\tau$ uniquely fixed by $\sum_i x_i=1$. Softmax on the same scores in (b) keeps every coordinate strictly positive.](img/mdl-opt-simplex-threshold.svg)

<a id="fig_mdl-opt-simplex-threshold" name="fig_mdl-opt-simplex-threshold"></a>

Two simple observations turn this hand check into a general algorithm. First,
the *support* $\{i : x_i^\star > 0\}$ always consists of the largest scores:
if $y_i > y_j$ and $x_j^\star > 0$, then
$x_i^\star \ge y_i - \tau > y_j - \tau = x_j^\star > 0$. (The *active* sign
constraints are the remaining zero coordinates.) Second, once the scores are
sorted as $u_1 \ge \cdots \ge u_n$, the test $u_k > \tau_k$ holds for every
$k$ up to the true support size and fails beyond it. Indeed, rearranging
$u_k > \tau_k$ gives $\sum_{j < k}(u_j - u_k) < 1$, which is just
$\varphi(u_k) < 1 = \varphi(\tau)$; because $\varphi$ is strictly decreasing,
this is equivalent to $u_k > \tau$. We therefore sort $\mathbf{y}$, pick the
largest $k$ with $u_k > \tau_k$, and set $\tau = \tau_k$, taking $O(n \log n)$
time (Held et al., 1974; Duchi et al., 2008).

When applied to attention scores, this simplex projection is known as
*sparsemax* (Martins & Astudillo, 2016), because it assigns exact zero
weight to low-scoring positions. Softmax and sparsemax differ by just one
regularization term: expanding the squared distance shows that sparsemax
maximizes $\mathbf{y}^\top\mathbf{x} - \tfrac12\|\mathbf{x}\|^2$ over
$\Delta$, whereas softmax maximizes $\mathbf{y}^\top\mathbf{x} + H(\mathbf{x})$,
replacing the quadratic penalty with Shannon entropy
([Section 35.7](#sec_mdl-lagrangian-duality)).

Whenever we implement a projection, it is good practice to verify its output.
The KKT residuals are the natural first test, though we have to be careful
about which ones actually discriminate. The cell below tests six random scores
at both the computed $\tau$ and a perturbed value $\tau + 0.3$, and then checks
the optimality certificate from the obtuse-angle inequality
[Eq. 35.6.7](#eq_mdl-opt-proj-variational). Because the left-hand side of
[Eq. 35.6.7](#eq_mdl-opt-proj-variational) is affine in $\mathbf{x}$, its maximum
over $\Delta$ occurs at a vertex, so testing the $n$ standard basis vectors
$\mathbf{e}_i$ is enough to certify the entire simplex.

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
$\tau - y_i$. Notice the diagnostic pitfall: stationarity, complementary
slackness, and dual feasibility all pass up to rounding error for *both* the
correct $\tau$ and the wrong one. Only the sum constraint catches the error, so
checking those three residuals alone cannot confirm the solution. The vertex
certificate does: seeing that $\max_i (\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$
up to rounding error proves that no point on the simplex lies closer to
$\mathbf{y}$.

### Proximal Operators and Coordinate Descent <a id="proximal-operators-and-coordinate-descent" name="proximal-operators-and-coordinate-descent"></a>

#### Soft-Thresholding and the Proximal Operator <a id="subsec_mdl-proximal-operators" name="subsec_mdl-proximal-operators"></a>

A hard boundary is not the only way to keep weights under control. The
**lasso** (Tibshirani, 1996) replaces a hard wall with a kinked
$\ell_1$ penalty added to a least-squares loss,

$$
F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \lambda\|\mathbf{w}\|_1,
\qquad \mathbf{A} \in \mathbb{R}^{n \times d},
$$

whose minimizer typically sets many coordinates to exact zero. We write the
penalty weight as $\lambda$ on purpose, because it acts like the Lagrange
multiplier for a norm constraint $\|\mathbf{w}\|_1 \le c$: every minimizer of
$F$ also minimizes the least-squares loss under the $\ell_1$ budget $c$ that it
uses, and conversely every budget $c > 0$ corresponds to some penalty $\lambda$.
[Weight Decay and Norm Constraints](#subsec_mdl-weight-decay-duality) proves both directions, for the
lasso and for $\ell_2$ weight decay alike.

To see what happens numerically, let us plant a sparse vector $\mathbf{w}$ in
$\mathbb{R}^8$ with five zero coordinates, generate $n = 100$ noisy linear
observations, and set $\lambda = 3$. We choose the step size $\eta = 1/L$,
where $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ is the largest eigenvalue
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
norms $\|\mathbf{a}_j\|^2$ of $\mathbf{A}$ sit around $100$.

The most naive algorithm to try is subgradient descent. Recall from
[Section 35.3](#sec_mdl-convexity) that the subgradients of $|w|$ are
$\mathrm{sign}(w)$ for $w \neq 0$ and the entire interval $[-1, 1]$ at the
kink $w = 0$. Picking $\mathrm{sign}(\mathbf{w})$ at each step gives the update
$\mathbf{w} \leftarrow \mathbf{w} - \eta\left(\mathbf{A}^\top(\mathbf{A}\mathbf{w} - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w})\right)$.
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
$\lambda$. Near zero, the penalty term $-\eta\lambda\,\mathrm{sign}(w_j)$
therefore dominates the step and kicks the coordinate across zero by about
$\eta\lambda$ every time. Because subgradient descent commits to a single slope
out of the interval $[-\lambda, \lambda]$ at each step, a fixed step size can
never settle at the exact slope that cancels the smooth gradient.

The cure is simple: instead of linearizing the kinked penalty, handle it
*exactly*. Start in one dimension by minimizing
$\lambda|x| + \tfrac12(x - z)^2$ over $x \in \mathbb{R}$. Because the objective
is convex, $x$ is optimal if and only if $0$ belongs to its set of subgradients:

* If $x \neq 0$, the objective is differentiable at $x$, so
  $\lambda\,\mathrm{sign}(x) + x - z = 0$. When $x > 0$ this gives
  $x = z - \lambda$, which requires $z > \lambda$; when $x < 0$ it gives
  $x = z + \lambda$, which requires $z < -\lambda$.
* If $x = 0$, the subgradients form the interval $[-\lambda, \lambda] - z$,
  which contains $0$ if and only if $|z| \le \lambda$.

These two cases partition the real line and combine into **soft-thresholding**,

$$
\mathrm{prox}_{\lambda|\cdot|}(z) \;=\; \mathrm{sign}(z)\, \max\left(|z| - \lambda,\, 0\right).
$$

<p align="right">(35.6.11)</p>

<a id="eq_mdl-opt-soft-threshold" name="eq_mdl-opt-soft-threshold"></a>

Any input with magnitude at most $\lambda$ is snapped to exact zero, while
larger inputs are shrunk toward zero by $\lambda$. For example, with
$\lambda = 0.7$, $z = 0.5$ maps to $0$, $z = 2$ maps to $1.3$, and $z = -2$
maps to $-1.3$ ([Figure: Soft-thresholding $\mathrm{prox}_{\lambda|\cdot|}(z)$ for…](#fig_mdl-opt-soft-threshold)). That dead zone
$[-\lambda, \lambda]$ is precisely how $\ell_1$
regularization creates exact sparsity, whereas $\ell_2$ regularization only
shrinks weights toward zero without ever zeroing them out.

![Soft-thresholding $\mathrm{prox}_{\lambda|\cdot|}(z)$ for $\lambda = 0.7$ (solid). Inputs in the dead zone $[-\lambda, \lambda]$ map to $0$, as $z = 0.5$ does, and every other input moves toward $0$ by $\lambda$, as $z = 2$ does. The dashed line is the identity. The dotted line is the corresponding map for the squared penalty $\tfrac12 x^2$, which halves every input and sends none but $z = 0$ to zero.](img/mdl-opt-soft-threshold.svg)

<a id="fig_mdl-opt-soft-threshold" name="fig_mdl-opt-soft-threshold"></a>

Soft-thresholding is one instance of a much more general operation. The
**proximal operator** of a function $\psi$ trades off lowering $\psi(\mathbf{x})$
against staying close to a reference point $\mathbf{z}$:

$$
\mathrm{prox}_{\psi}(\mathbf{z}) \;=\; \mathop{\mathrm{argmin}}_{\mathbf{x}}\; \left( \psi(\mathbf{x}) + \tfrac12\, \|\mathbf{x} - \mathbf{z}\|^2 \right).
$$

<p align="right">(35.6.12)</p>

<a id="eq_mdl-opt-prox" name="eq_mdl-opt-prox"></a>

This map is well defined for every *proper closed convex* function $\psi$—that
is, convex, taking values in $\mathbb{R} \cup \{+\infty\}$, finite at least
somewhere, and having a closed epigraph. Under those conditions, the objective
in [Eq. 35.6.12](#eq_mdl-opt-prox) is $1$-strongly convex and therefore has a unique
minimizer (Parikh & Boyd, 2014).

Three special cases reveal how the proximal operator unifies ideas we already
know:

* When $\psi = 0$, the proximal operator is simply the identity map.
* When $\psi$ is the *indicator* of a closed convex set $C$ (equal to $0$ on
  $C$ and $+\infty$ outside), any minimizer must lie in $C$, so the proximal
  operator reduces to the Euclidean projection $\mathrm{prox}_\psi = \Pi_C$.
  Proximal operators are projections generalized from sets to functions.
* When $\psi = \lambda\|\cdot\|_1$, the objective separates completely across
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
proper closed convex, and $0 < \eta \le 1/L$. By the descent lemma
([Section 35.1](#sec_mdl-gradient-based-optimization), with $1/\eta \ge L$), $s$ is
bounded above by the quadratic model
$s(\mathbf{x}_k) + \nabla s(\mathbf{x}_k)^\top(\mathbf{x} - \mathbf{x}_k) + \tfrac{1}{2\eta}\|\mathbf{x} - \mathbf{x}_k\|^2$.
Rather than linearizing $\psi$ as well, we minimize this quadratic upper bound
on $s$ together with the *exact* $\psi$. Completing the square shows that the
minimizer is

$$
\mathop{\mathrm{argmin}}_{\mathbf{x}}\; \psi(\mathbf{x}) + \frac{1}{2\eta}\left\|\mathbf{x} - \left(\mathbf{x}_k - \eta\nabla s(\mathbf{x}_k)\right)\right\|^2
\;=\; \mathrm{prox}_{\eta\psi}\left(\mathbf{x}_k - \eta\, \nabla s(\mathbf{x}_k)\right),
$$

which is an ordinary gradient step on the smooth part followed by a proximal
step on the kinked part. Iterating this update,

$$
\mathbf{x}_{k+1} = \mathrm{prox}_{\eta\psi}\left(\mathbf{x}_k - \eta\, \nabla s(\mathbf{x}_k)\right),
$$

<p align="right">(35.6.13)</p>

<a id="eq_mdl-opt-ista" name="eq_mdl-opt-ista"></a>

gives **proximal gradient descent**, known as **ISTA** (the iterative
shrinkage-thresholding algorithm) when $\psi = \lambda\|\cdot\|_1$. It
subsumes both projected gradient descent (take $\psi$ to be the indicator of
$C$) and plain gradient descent (take $\psi = 0$).

Even though $F$ is not differentiable, proximal gradient descent with
$\eta = 1/L$ achieves the same $O(1/k)$ rate as smooth gradient descent:
$F(\mathbf{x}_k) - F^\star \le L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$
(Beck & Teboulle (2009), Theorem 3.1). Moreover, if $s$ is twice
continuously differentiable and $\mu$-strongly convex
($\mu\mathbf{I} \preceq \nabla^2 s$), our PGD contraction proof carries over
verbatim, because all it needs is that $\mathbf{x}^\star$ is a fixed point and
that $\mathrm{prox}_{\eta\psi}$ is nonexpansive just like $\Pi_C$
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
the $\ell_1$ penalty shrinks even the true lasso solution toward zero by
roughly $\lambda/\|\mathbf{a}_j\|^2 \approx 0.03$.

#### Coordinate Descent <a id="subsec_mdl-coordinate-descent" name="subsec_mdl-coordinate-descent"></a>

You may skip this subsection on a first reading: coordinate descent is the
standard solver for the lasso, though it is not how neural networks are
trained.

On the lasso, minimizing along a single coordinate $w_j$ while holding all
others fixed reduces to the exact one-dimensional problem we just solved. Let
$\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ be the
residual computed without coordinate $j$. The $j$-th subproblem,
$\tfrac12\|\mathbf{a}_j w_j - \mathbf{r}_{-j}\|^2 + \lambda|w_j|$, equals
$\|\mathbf{a}_j\|^2\left(\tfrac12(w_j - c_j/\|\mathbf{a}_j\|^2)^2 + (\lambda/\|\mathbf{a}_j\|^2)|w_j|\right)$
up to an additive constant, where $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$.
Soft-thresholding with threshold $\lambda/\|\mathbf{a}_j\|^2$ solves it in
closed form:

$$
w_j \leftarrow \frac{\mathrm{sign}(c_j)\,\max(|c_j| - \lambda,\, 0)}{\|\mathbf{a}_j\|^2},
\qquad c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}.
$$

<p align="right">(35.6.14)</p>

<a id="eq_mdl-opt-lasso-coordinate" name="eq_mdl-opt-lasso-coordinate"></a>

Whenever a feature's correlation $c_j$ with the current residual has magnitude
at most $\lambda$, its weight is set immediately to zero. Cycling through the
coordinates with this update is the algorithm behind the widely used `glmnet`
package (Friedman et al., 2010). By updating the residual
incrementally after each coordinate change, one full sweep over all $d$
coordinates costs the same as a single gradient evaluation.

The same principle applies to any differentiable objective $f$ with
coordinate-wise smoothness constants $L_j$,

$$
f(\mathbf x+t\mathbf e_j)
\le f(\mathbf x)+t\,\partial_jf(\mathbf x)+\tfrac12L_jt^2,
$$

<p align="right">(35.6.15)</p>

<a id="eq_mdl-coordinate-smoothness" name="eq_mdl-coordinate-smoothness"></a>

where minimizing the quadratic upper bound over $t$ produces the
**coordinate-descent** update

$$
x_j\leftarrow x_j-\frac{1}{L_j}\partial_jf(\mathbf x).
$$

<p align="right">(35.6.16)</p>

<a id="eq_mdl-coordinate-step" name="eq_mdl-coordinate-step"></a>

Because $L_j$ measures curvature along a single axis, it can be substantially
smaller than the global smoothness constant $L$, allowing larger steps: in our
lasso problem, $L_j = \|\mathbf{a}_j\|^2 \approx 100$, compared with
$L \in [130, 190]$. For a positive-definite quadratic
$f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf{A}\mathbf x-\mathbf b^\top\mathbf x$,
the upper bound is exact with $L_j = A_{jj}$, and the update

$$
x_j\leftarrow x_j-\frac{(\mathbf{A}\mathbf x-\mathbf b)_j}{A_{jj}}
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
nonsmooth penalty $\lambda\sum_j |w_j|$ is separable across coordinates
(Tseng, 2001). For sparse
linear models and block-alternating minimization, it remains the method of
choice. For training dense neural networks, however, it plays no role, because
modern accelerators are engineered for parallel matrix multiplications rather
than sequential scalar updates.

Notice one pattern running through everything we did in this section: every
time we wanted a multiplier, we first solved for $\mathbf{x}$. In
[Section 35.7](#sec_mdl-lagrangian-duality), we flip the question around and ask how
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
($\lambda_i \ge 0$) enforces one-way walls and complementary slackness
($\lambda_i g_i = 0$) zeroes out the multiplier of every inactive constraint.
For convex problems, every KKT point is a global minimum, and under a
constraint qualification (such as LICQ or Slater's condition) every minimum is
a KKT point.

To compute constrained solutions iteratively, projected gradient descent
follows each gradient step with a Euclidean projection $\Pi_C$. Because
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
    1. Minimize $f(\mathbf{x}) = x_1 + x_2^2$ over $\mathbb{R}^3$ subject to
       $h_1(\mathbf{x}) = x_3 = 0$ and $h_2(\mathbf{x}) = x_3 - x_1^2 = 0$.
       Show that the feasible set is a line, find the minimizer, and show
       that both constraint gradients are nonzero everywhere. Show that no
       multipliers $\nu_1, \nu_2$ satisfy
       $\nabla f + \nu_1 \nabla h_1 + \nu_2 \nabla h_2 = \mathbf{0}$ at the
       minimizer. Describe the same line by two other equality constraints
       for which multipliers exist. Is a constraint qualification a property
       of the feasible set or of the functions that describe it?
    1. Minimize $f(x) = x$ over $\mathbb{R}$ subject to $x^2 \le 0$. Find
       $p^\star$ and show that no $\lambda \ge 0$ satisfies the KKT
       stationarity condition at the minimizer. Which of LICQ and Slater's
       condition fails? Explain why for each.
    1. Minimize $f(x) = x$ over $\mathbb{R}$ subject to the constraint
       $-x \le 0$ written twice, $g_1(x) = g_2(x) = -x$. Show that LICQ fails
       and Slater's condition holds. Find all pairs
       $(\lambda_1^\star, \lambda_2^\star)$ that satisfy the KKT conditions at
       the minimizer. Under the relaxed constraints $-x \le u_1$ and
       $-x \le u_2$, compute the optimal value $p^\star(u_1, u_2)$, and verify
       that every KKT pair satisfies
       $p^\star(\mathbf{u}) \ge p^\star(\mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u}$
       for all $\mathbf{u}$. Is $p^\star$ differentiable at $\mathbf{0}$, and what
       takes the place of the relation
       $\boldsymbol{\lambda}^\star = -\nabla p^\star(\mathbf{0})$?

1. <a id="ex_mdl-constrained-projected-fixed-points" name="ex_mdl-constrained-projected-fixed-points"></a>**Projected fixed points.** For a closed convex set $C$, the fixed points
   of projected gradient descent [Eq. 35.6.8](#eq_mdl-opt-pgd) are the constrained
   stationary points, whatever the step size $\eta > 0$.
    1. Let $C = \{\mathbf{x} : \mathbf{x} \ge 0\}$. Show that
       $\mathbf{x}^\star$ is a fixed point if and only if, for every
       coordinate $i$, either $\partial f / \partial x_i (\mathbf{x}^\star) = 0$
       and $x_i^\star \ge 0$, or
       $\partial f / \partial x_i (\mathbf{x}^\star) > 0$ and $x_i^\star = 0$.
       Show that these conditions are the KKT conditions for the constraints
       $-x_i \le 0$, and express the multipliers through
       $\nabla f(\mathbf{x}^\star)$.
    1. Gradient clipping updates
       $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\Pi_{B_c}(\nabla f(\mathbf{x}_k))$,
       where $B_c = \{\mathbf{z} : \|\mathbf{z}\| \le c\}$. Find the fixed
       points of this update and compare them with those of projected
       gradient descent onto the parameter ball
       $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$. Which of the two updates
       solves a constrained problem?
    1. Binary weights restrict a parameter to the nonconvex set
       $C = \{-1, 1\}$, and projecting onto $C$ rounds to the nearer element
       (to $1$ at a tie). Let $f(x) = \tfrac12 (x - a)^2$ with $0 < a < 1$.
       For which step sizes is $x = 1$ a fixed point of
       [Eq. 35.6.8](#eq_mdl-opt-pgd), and for which is $x = -1$ one? What do the
       iterates do when $\eta$ exceeds both ranges? Which point minimizes
       $f$ over $C$? Does either point satisfy
       $f'(x^\star)(x - x^\star) \ge 0$ for all $x \in C$? Which step of the
       fixed-point argument fails for this set?
    1. Run the PGD cell on the half-space with $\eta = 2.2/1000$ instead of
       $0.0015$. The projection is nonexpansive; why does the run still
       diverge? Which factor of the contraction proposition exceeds $1$?

1. [code] **Sparsemax and the $\ell_1$ ball.** The function `project_simplex`
   computes the simplex projection [Eq. 35.6.10](#eq_mdl-opt-simplex), which is
   sparsemax; its first output is the projected vector.
    1. Show that adding the same constant to every score leaves the
       projection unchanged. Divide the scores by a temperature $T > 0$, and
       let $u_1 > u_2$ be the two largest entries of $\mathbf{y}$. Show that
       the projection of $\mathbf{y} / T$ is one-hot exactly when
       $T \le u_1 - u_2$, and find its limit as $T \to \infty$. Plot the
       number of nonzero entries of the projection of $\mathbf{y} / T$
       against $T$ for ten standard normal scores.
    1. Let $S$ be the support of $\mathbf{x}^\star$, and suppose that no
       $y_i$ equals the threshold $\tau$. Derive the Jacobian
       $\partial \mathbf{x}^\star / \partial \mathbf{y}$ from
       [Eq. 35.6.10](#eq_mdl-opt-simplex) (Martins & Astudillo, 2016) and check
       it against central finite differences. How many arithmetic operations
       does the backward pass through sparsemax need for an input of length
       $n$?
    1. Show that the projection onto the $\ell_1$ ball
       $\{\mathbf{x} : \|\mathbf{x}\|_1 \le z\}$ keeps the signs of
       $\mathbf{y}$ and, when $\|\mathbf{y}\|_1 > z$, equals
       $\mathrm{sign}(\mathbf{y}) \odot z\,\Pi_\Delta(|\mathbf{y}| / z)$
       (Duchi et al., 2008). Implement it with
       `project_simplex`. Certify the result with the variational inequality
       $(\mathbf{y} - \hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) \le 0$,
       checked at the $2n$ points $\pm z\,\mathbf{e}_i$. Why do these points
       suffice?

1. **Second-order conditions on the sphere.** ● The Lagrange condition is a
   first-order condition and cannot tell minima from saddles. A second-order
   test must account for the curvature of the constraint.
    1. Let $f$ and $h$ be twice continuously differentiable, and let
       $\mathbf{x}^\star$ satisfy [Eq. 35.6.1](#eq_mdl-opt-lagrange-condition) with
       multiplier $\nu^\star$. For every curve $\mathbf{x}(t)$ on
       $\{h = 0\}$ with $\mathbf{x}(0) = \mathbf{x}^\star$ and
       $\dot{\mathbf{x}}(0) = \mathbf{v}$, show that

       $$\left.\frac{d^2}{dt^2} f(\mathbf{x}(t))\right|_{t=0} = \mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \nu^\star)\, \mathbf{v},$$

       with the Lagrangian [Eq. 35.6.2](#eq_mdl-opt-lagrangian-eq). Conclude that
       $\mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}\, \mathbf{v} \ge 0$
       for every tangent direction $\mathbf{v}$ at a local minimum. Why is the
       Hessian of $f$ alone the wrong matrix for this test? Conversely,
       positive definiteness on the tangent space implies a strict local
       minimum (Nocedal & Wright (2006), chapter 12).
    1. Let $\mathbf{A}$ be symmetric with distinct eigenvalues
       $a_1 < a_2 < \cdots < a_n$ and unit eigenvectors
       $\mathbf{q}_1, \ldots, \mathbf{q}_n$, and minimize
       $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$ subject to
       $\mathbf{x}^\top \mathbf{x} = 1$. Show that the Lagrange points are
       $\pm \mathbf{q}_i$ with $\nu^\star = -a_i$, and find the eigenvalues of
       $\nabla^2_{\mathbf{x}} \mathcal{L}$ on the tangent space at
       $\mathbf{q}_i$. Which Lagrange points are local minima, which are local
       maxima, and which are saddles? How many independent descent directions
       does $\mathbf{q}_i$ have?
    1. Projected gradient descent onto the sphere,
       $\mathbf{x} \leftarrow (\mathbf{x} - \eta \nabla f(\mathbf{x})) / \|\mathbf{x} - \eta \nabla f(\mathbf{x})\|$,
       projects onto a nonconvex set. Show that for this $f$ it is the power
       iteration for $\mathbf{I} - 2\eta \mathbf{A}$. Assume $a_1 + a_n > 0$.
       From a random start, what do the iterates $\mathbf{x}_k$ and the values
       $f(\mathbf{x}_k)$ do? How does the answer depend on $\eta > 0$?

1. <a id="ex_mdl-constrained-group-lasso-prox" name="ex_mdl-constrained-group-lasso-prox"></a>**Block soft-thresholding (the group lasso).** The penalty
   $\lambda\|\mathbf{w}\|_2$ on a whole vector is kinked only at
   $\mathbf{w} = \mathbf{0}$. Its subgradients are $\mathbf{w}/\|\mathbf{w}\|$
   for $\mathbf{w} \neq \mathbf{0}$ and every vector of the unit ball at
   $\mathbf{0}$ (times $\lambda$).
    1. Show that
       $\mathrm{prox}_{\lambda\|\cdot\|_2}(\mathbf{z}) = \max\left(0,\; 1 - \lambda/\|\mathbf{z}\|\right)\mathbf{z}$.
    1. Compare the zero pattern with that of coordinatewise
       soft-thresholding [Eq. 35.6.11](#eq_mdl-opt-soft-threshold). When does the block prox return
       exactly $\mathbf{0}$, and can it zero a single coordinate of a block?
    1. What does the penalty $\lambda\sum_u\|\mathbf{w}_u\|_2$, summed over the
       vectors $\mathbf{w}_u$ of outgoing weights of the hidden units $u$ of a
       network, do to the network?
    1. [code] Verify (a) against a brute-force minimization on a 2-D grid for
       $\mathbf{z} = (0.3, 0.4)$ and $\mathbf{z} = (3, 4)$ with $\lambda = 1$.
       The answers are $\mathbf{0}$ and $(2.4, 3.2)$; where has $(2.4, 3.2)$
       appeared in this section?

1. <a id="ex_mdl-convexity-moreau-decomposition" name="ex_mdl-convexity-moreau-decomposition"></a>**Moreau decomposition.** ● The *convex conjugate* of $\psi$ is
   $\psi^*(\mathbf{y}) = \sup_{\mathbf{x}}\left(\mathbf{y}^\top\mathbf{x} - \psi(\mathbf{x})\right)$.
   For a proper closed convex $\psi$, two facts connect it with the proximal
   operator [Eq. 35.6.12](#eq_mdl-opt-prox): $\mathbf{x} = \mathrm{prox}_\psi(\mathbf{z})$
   exactly when $\mathbf{z} - \mathbf{x} \in \partial \psi(\mathbf{x})$ (the
   set of subgradients), and $\mathbf{y} \in \partial \psi(\mathbf{x})$
   exactly when $\mathbf{x} \in \partial \psi^*(\mathbf{y})$
   (Parikh & Boyd, 2014).
    1. Derive the Moreau decomposition
       $\mathbf{z} = \mathrm{prox}_\psi(\mathbf{z}) + \mathrm{prox}_{\psi^*}(\mathbf{z})$.
    1. The conjugate of $\psi = \lambda\|\cdot\|_1$ is the indicator of the box
       $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$. Show that the
       decomposition writes soft-thresholding
       [Eq. 35.6.11](#eq_mdl-opt-soft-threshold) as $\mathbf{z}$ minus a clipped
       copy of $\mathbf{z}$.
    1. The conjugate of $\psi = \lambda\|\cdot\|_2$ is the indicator of the
       $\ell_2$ ball of radius $\lambda$, whose prox is the projection onto
       the ball, the clip-by-norm map of gradient clipping. Use the
       decomposition to recover the block soft-thresholding formula of the
       group-lasso exercise from the clipping formula. For $\mathbf{z} = (3, 4)$
       and $\lambda = 1$, which two vectors of this section add up to
       $\mathbf{z}$?

1. <a id="ex_mdl-convexity-accelerated-proximal-gradient" name="ex_mdl-convexity-accelerated-proximal-gradient"></a>[code] **Accelerated proximal gradient.** ● FISTA
   (Beck & Teboulle, 2009) adds momentum to the ISTA update
   [Eq. 35.6.13](#eq_mdl-opt-ista) for $F = s + \psi$. With
   $\mathbf{v}_1 = \mathbf{x}_0$ and $t_1 = 1$, it iterates for $k \ge 1$

   $$\begin{aligned}\mathbf{x}_k &= \mathrm{prox}_{\eta \psi}\bigl(\mathbf{v}_k - \eta \nabla s(\mathbf{v}_k)\bigr), \\ t_{k+1} &= \tfrac12\Bigl(1 + \sqrt{1 + 4t_k^2}\Bigr), \\ \mathbf{v}_{k+1} &= \mathbf{x}_k + \frac{t_k - 1}{t_{k+1}}\,(\mathbf{x}_k - \mathbf{x}_{k-1}).\end{aligned}$$

   With $\eta = 1/L$ its objective gap satisfies
   $F(\mathbf{x}_k) - F^\star \le 2L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(k+1)^2$,
   against $O(1/k)$ for ISTA.
    1. Show that the prox is nonexpansive,
       $\|\mathrm{prox}_{\eta\psi}(\mathbf{u}) - \mathrm{prox}_{\eta\psi}(\mathbf{v})\| \le \|\mathbf{u} - \mathbf{v}\|$,
       by adding the two subgradient inequalities that characterize
       $\mathrm{prox}_{\eta\psi}(\mathbf{u})$ and
       $\mathrm{prox}_{\eta\psi}(\mathbf{v})$, as in the proof for
       projections.
    1. Add FISTA to the ISTA cell, on the same lasso, and plot
       $F(\mathbf{x}_k) - F^\star$ of both methods over 100 steps on a
       logarithmic axis, with $F^\star$ taken from $10^4$ ISTA steps. Which
       method is ahead after 10 steps, and which after 30? Explain the
       straight line of ISTA with the PGD contraction proposition and part (a).
    1. Is $F(\mathbf{x}_k)$ monotone along the FISTA iterates?
    1. Replace $\mathbf{A}$ by a $30 \times 100$ Gaussian matrix, plant the
       same three nonzero coefficients, and run both methods for 1000 steps.
       Over which range of $k$ is FISTA ahead now? Why does ISTA still end
       with a fast linear phase, although $\mathbf{A}^\top\mathbf{A}$ is
       singular?

[Discussions](https://d2l.discourse.group/t/36831)

## Duality <a id="sec_mdl-lagrangian-duality" name="sec_mdl-lagrangian-duality"></a>

When an iterative solver stops making progress and reports convergence, a
natural question remains: is the point it returned actually optimal? For an
unconstrained convex function, a zero gradient settles the question at once
([Section 35.3](#sec_mdl-convexity)). With constraints, however, the optimum usually
sits on the boundary with a nonzero gradient
([Section 35.6](#sec_mdl-constrained-optimization-duality)), so that simple test
disappears. Both numerical solvers and mathematical proofs therefore need a
different tool: a reliable lower bound on the optimal value. In this section we
develop a systematic way to construct such bounds and uncover what the Lagrange
multipliers of the KKT conditions actually measure.

To see the difficulty concretely, return to the clipping problem of
[Inequality Constraints and the KKT Conditions](#subsec_mdl-kkt-conditions). There we minimized the squared distance
$\tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ to the target $\mathbf{x}_0 = (3, 4)$
over the unit disk $\|\mathbf{x}\| \le 1$, finding the optimum
$\mathbf{x}^\star = (0.6, 0.8)$ with optimal value $8$. (We write
$\mathbf{x}_0$ here instead of $\mathbf{y}$, reserving $\mathbf{y}$ for labels
and for the argument of the convex conjugate later.) Now imagine an iterative
solver stops at $\mathbf{x} = (0.55, 0.835)$. This point is feasible, since
$\|\mathbf{x}\|^2 = 0.9997 \le 1$, and achieves an objective value of $8.01$.
How can we tell whether $8.01$ is nearly optimal, or whether some other point
in the disk reaches $7$? The gradient at the true optimum is $(-2.4, -3.2)$,
nowhere near zero, and the disk contains infinitely many points, so checking
them one by one is out of the question.

The key idea is to fold the constraint into the objective. Add a nonnegative
multiple $\lambda \ge 0$ of the constraint function
$\tfrac12(\|\mathbf{x}\|^2 - 1)$ to the objective. At every feasible point this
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
$f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ with
$\mathbf{x}_0 = (3, 4)$, subject to
$g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$. Including the factor of
$\tfrac12$ in $g$ simply makes its gradient equal to $\mathbf{x}$. From the KKT
conditions we already know the solution:
$\mathbf{x}^\star = \mathbf{x}_0 / \|\mathbf{x}_0\| = (0.6, 0.8)$ with optimal
value $p^\star = \tfrac12(5 - 1)^2 = 8$, and optimal multiplier
$\lambda^\star = 4$, determined by the stationarity condition
$\nabla f(\mathbf{x}^\star) + \lambda^\star \mathbf{x}^\star = (-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$.

Now pick any multiplier $\lambda \ge 0$ and any feasible point $\mathbf{x}$.
Because $g(\mathbf{x}) \le 0$ and $\lambda \ge 0$, their product
$\lambda g(\mathbf{x})$ is nonpositive, which means
$f(\mathbf{x}) + \lambda g(\mathbf{x}) \le f(\mathbf{x})$. Minimizing the
left-hand side over all of $\mathbb{R}^2$ can only make it smaller still, so
that unconstrained minimum is at most $f(\mathbf{x})$. Since this holds for
every feasible $\mathbf{x}$, it also holds for the best feasible $\mathbf{x}$:

$$
\min_{\mathbf{x} \in \mathbb{R}^2} \bigl[ f(\mathbf{x}) + \lambda g(\mathbf{x}) \bigr]
\;\le\; \min_{\|\mathbf{x}\| \le 1} f(\mathbf{x}) \;=\; p^\star
\qquad \textrm{for every } \lambda \ge 0 .
$$

Let us evaluate the left-hand side explicitly. The function being minimized is
the Lagrangian
$\mathcal{L}(\mathbf{x}, \lambda) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2 + \tfrac\lambda2(\|\mathbf{x}\|^2 - 1)$.
For any $\lambda \ge 0$, this is a convex quadratic in $\mathbf{x}$ with
Hessian $(1 + \lambda)\mathbf{I}$, so its unique minimizer occurs where the
gradient $(\mathbf{x} - \mathbf{x}_0) + \lambda \mathbf{x}$ vanishes:
$\mathbf{x}(\lambda) = \mathbf{x}_0 / (1 + \lambda)$. Increasing $\lambda$
shrinks $\mathbf{x}_0$ more strongly toward the origin. Substituting
$\mathbf{x}(\lambda)$ back into the Lagrangian—using
$\mathbf{x}(\lambda) - \mathbf{x}_0 = -\lambda\mathbf{x}_0 / (1 + \lambda)$ and
$\|\mathbf{x}_0\|^2 = 25$—gives
$\tfrac12\|\mathbf{x}(\lambda) - \mathbf{x}_0\|^2 = \tfrac{25}{2}\lambda^2/(1+\lambda)^2$
and $\tfrac\lambda2\|\mathbf{x}(\lambda)\|^2 = \tfrac{25}{2}\lambda/(1+\lambda)^2$.
Combining these two fractions cancels a factor of $(1 + \lambda)$, leaving the
minimum value as a simple function of $\lambda$:

$$
q(\lambda) \;=\; \frac{25}{2}\,\frac{\lambda}{1 + \lambda} \;-\; \frac{\lambda}{2}.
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
$q''(\lambda) = -25/(1 + \lambda)^3 < 0$, $\lambda = 4$ is the unique maximum,
attaining $q(4) = 10 - 2 = 8 = p^\star$. The best lower bound equals the true
optimum, and the multiplier that achieves it is the KKT multiplier. This
certifies that the solver's value of $8.01$ is within $0.01$ of optimal; even
an unoptimized guess like $\lambda = 3$ already certifies that it is within
$0.135$.

Why does $\lambda = 4$ hit the optimum? Look at the constraint value at the
Lagrangian minimizer:
$g(\mathbf{x}(\lambda)) = \tfrac12\bigl(25/(1 + \lambda)^2 - 1\bigr)$. When
$\lambda < 4$, the multiplier is too weak to pull the minimizer inside the
unit disk (for example, $\mathbf{x}(1) = (1.5, 2)$ has norm $2.5$), so
$g(\mathbf{x}(\lambda)) > 0$ and the bound reflects an infeasible point. When
$\lambda > 4$, the multiplier pulls the minimizer too far inside (for example,
$\mathbf{x}(8)$ has norm $\tfrac59$), so $\lambda g(\mathbf{x}(\lambda)) < 0$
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
[Inequality Constraints and the KKT Conditions](#subsec_mdl-kkt-conditions),

$$
\min_{\mathbf{x} \in \mathcal{D}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad
g_i(\mathbf{x}) \le 0,\; i = 1, \ldots, m, \qquad h_j(\mathbf{x}) = 0,\; j = 1, \ldots, p,
$$

with optimal value $p^\star$, defined as the infimum of $f$ over all feasible
points (with $p^\star = +\infty$ if no feasible point exists). Here
$\mathcal{D}$ is the domain on which $f$ and all constraint functions are
defined; it is simply $\mathbb{R}^n$ unless we keep a set as a hard constraint,
as we will do with $[0, 1]$ in the duality-gap example at the end of this
section. The Lagrangian introduces one multiplier per constraint,

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}) + \sum_{i=1}^m \lambda_i\, g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j\, h_j(\mathbf{x}),
$$

with $\lambda_i \ge 0$ for inequalities and $\nu_j \in \mathbb{R}$ unconstrained
in sign for equalities. We write $\boldsymbol{\lambda} \succeq 0$ to mean
$\lambda_i \ge 0$ for every coordinate $i$.

Minimizing the Lagrangian over $\mathbf{x}$ for fixed multipliers turns our
lower-bound construction into a function of $(\boldsymbol{\lambda}, \boldsymbol{\nu})$.
The **Lagrange dual function** is

$$
q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}}\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}).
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
multipliers where $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$ is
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
d^\star \;=\; \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu})
\;\le\; \inf_{\mathbf{x}\ \textrm{feasible}} f(\mathbf{x}) \;=\; p^\star.
$$

<p align="right">(35.7.3)</p>

<a id="eq_mdl-opt-weak-duality" name="eq_mdl-opt-weak-duality"></a>

**Proof.** For any feasible $\mathbf{x}$ and any $\boldsymbol{\lambda} \succeq 0$,
we have $\lambda_i g_i(\mathbf{x}) \le 0$ (since $\lambda_i \ge 0$ and
$g_i(\mathbf{x}) \le 0$) and $\nu_j h_j(\mathbf{x}) = 0$. Therefore,

$$
q(\boldsymbol{\lambda}, \boldsymbol{\nu})
\;\le\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
\;=\; f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})
\;\le\; f(\mathbf{x}).
$$

Taking the supremum over $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ with
$\boldsymbol{\lambda} \succeq 0$ on the left and the infimum over feasible
$\mathbf{x}$ on the right yields [Eq. 35.7.3](#eq_mdl-opt-weak-duality). $\blacksquare$

Weak duality is the two-line inequality that turned every $q(\lambda)$ in the
clipping problem into a certified lower bound. It is also the exact engine
behind KKT sufficiency in [Inequality Constraints and the KKT Conditions](#subsec_mdl-kkt-conditions), where evaluating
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
satisfies Slater's condition ([Constraint Qualifications and Sufficiency](#subsec_mdl-constraint-qualifications)): there exists a
feasible point $\bar{\mathbf{x}}$ in the relative interior of $\mathcal{D}$
such that $g_i(\bar{\mathbf{x}}) < 0$ for every inequality constraint $g_i$
that is not affine. Then $d^\star = p^\star$, and whenever $p^\star$ is finite,
the dual optimum is attained.*

This is the same constraint qualification introduced for convex problems in
[Inequality Constraints and the KKT Conditions](#subsec_mdl-kkt-conditions): at least one point must sit strictly
inside all curved inequality constraints. (See
Boyd & Vandenberghe (2004), section 5.3.2 for the full proof in multiple
dimensions.) The clipping problem satisfies Slater's condition effortlessly:
both $f$ and $g$ are convex, and the origin $\mathbf{0}$ satisfies
$g(\mathbf{0}) = -\tfrac12 < 0$. Thus $q(4) = p^\star$ was guaranteed before we
ever computed a derivative.

To understand *why* convexity and strict feasibility close the gap, consider a
problem with a single inequality constraint $g(\mathbf{x}) \le 0$. Map every
point $\mathbf{x} \in \mathcal{D}$ to the pair $(g(\mathbf{x}), f(\mathbf{x}))$
of its constraint value and objective value, and collect all points lying above
and to the right of these pairs:

$$
\mathcal{A} = \bigl\{ (u, t) : u \ge g(\mathbf{x}),\ t \ge f(\mathbf{x})
\ \textrm{for some } \mathbf{x} \in \mathcal{D} \bigr\}.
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

![The supporting-line geometry of duality. Every $\mathbf{x}$ maps to $(g(\mathbf{x}),f(\mathbf{x}))$; the shaded set $\mathcal{A}$ contains these pairs and all points above and to the right of them. Evaluating the dual at $\lambda$ pushes a line of slope $-\lambda$ up until it supports $\mathcal{A}$ from below, and its intercept at $u=0$ is $q(\lambda)$. (a) The clipping problem: $\mathcal{A}$ is convex and $\mathbf{0}$ is strictly feasible, so the optimal supporting line touches at $(0,p^\star)$ with slope $-4$, giving $d^\star=p^\star=8$. (b) Minimizing $-x^2$ on $[0,1]$ subject to $x\le\tfrac12$: $\mathcal{A}$ is nonconvex, so the highest supporting line passes strictly below $(0,p^\star)$, leaving $d^\star=-\tfrac12<-\tfrac14=p^\star$.](img/mdl-opt-primal-dual-gap.svg)

<a id="fig_mdl-opt-primal-dual-gap" name="fig_mdl-opt-primal-dual-gap"></a>

With this geometry in place, the proof of strong duality for a single
inequality constraint becomes transparent.

**Proof (one inequality constraint with $g(\bar{\mathbf{x}}) < 0$, $p^\star$ finite).**
First, $\mathcal{A}$ is convex. Take any two points $(u_1, t_1)$ and
$(u_2, t_2)$ in $\mathcal{A}$, contributed by $\mathbf{x}_1$ and $\mathbf{x}_2$,
and any $\theta \in [0, 1]$. By convexity of $g$, the midpoint
$\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ satisfies
$g(\mathbf{x}_\theta) \le \theta g(\mathbf{x}_1) + (1 - \theta) g(\mathbf{x}_2) \le \theta u_1 + (1 - \theta) u_2$,
and the same inequality holds for $f$. Hence the convex combination of
$(u_1, t_1)$ and $(u_2, t_2)$ belongs to $\mathcal{A}$.

Second, $(0, p^\star)$ lies on the boundary of $\mathcal{A}$: it is a limit of
points in $\mathcal{A}$, whereas $(0, p^\star - \varepsilon) \notin \mathcal{A}$
for every $\varepsilon > 0$. Every boundary point of a convex set admits a
supporting line: there exists a nonzero vector $(\lambda, \gamma) \neq (0, 0)$
such that $\gamma t + \lambda u \ge \gamma p^\star$ for all
$(u, t) \in \mathcal{A}$ (Boyd & Vandenberghe (2004), section 2.5.2; this
is the same geometric fact that produces subgradients in
[Section 35.3](#sec_mdl-convexity)). Because $\mathcal{A}$ extends indefinitely upward
and to the right, we must have $\gamma \ge 0$ and $\lambda \ge 0$.

Could $\gamma = 0$? If so, the supporting line is vertical and $\lambda > 0$,
forcing $\lambda u \ge 0$ (and thus $u \ge 0$) throughout $\mathcal{A}$. That
contradicts the strictly feasible point $\bar{\mathbf{x}}$, which contributes
$u = g(\bar{\mathbf{x}}) < 0$. Therefore $\gamma > 0$. Dividing by $\gamma$
yields $t + (\lambda/\gamma)\,u \ge p^\star$ for all $(u, t) \in \mathcal{A}$,
which means $q(\lambda/\gamma) \ge p^\star$. Combined with weak duality,
$q(\lambda/\gamma) = p^\star$: the dual optimum is attained and equals
$p^\star$. $\blacksquare$

Notice how cleanly the two hypotheses separate in the proof. Convexity is used
once, to make $\mathcal{A}$ convex so that a supporting line exists at
$(0, p^\star)$. Slater's condition is used once, to prevent that supporting
line from being vertical, which would correspond to an infinite multiplier. In
panel (a) of [Figure: The supporting-line geometry of duality](#fig_mdl-opt-primal-dual-gap), for the clipping problem,
a point of norm $\|\mathbf{x}\| = r$ has minimum objective $\tfrac12(5 - r)^2$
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
\sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= \begin{cases} f(\mathbf{x}) & \textrm{if } \mathbf{x} \textrm{ is feasible}, \\ +\infty & \textrm{otherwise}. \end{cases}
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
\;\le\; \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\;\le\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star).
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
\;\le\; \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\;\le\; f(\mathbf{x}^\star)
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
\inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \mathcal{L}
&\le \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \\
&= \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\le \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L},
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
  Exercise [The dual of ridge regression](#ex_mdl-lagrangian-duality-ridge-dual) reduces to a linear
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
which [Inequality Constraints and the KKT Conditions](#subsec_mdl-kkt-conditions) established as sufficient for convex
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
([Section 16.1](22_chapter_generative-adversarial-networks.md#sec_basic_gan)) and adversarial training are formulated directly as
$\min_{\boldsymbol{\theta}} \max_{\boldsymbol{\phi}}$ games
(Goodfellow et al., 2014; Madry et al., 2018).
Without a saddle point, a gap can separate their $\min\max$ and $\max\min$
values. Even when a saddle point does exist, taking simultaneous gradient
descent steps in the minimizing variable and ascent steps in the maximizing
variable can fail to converge: for the simple bilinear objective $xy$, whose
saddle point is the origin, simultaneous descent--ascent spirals outward for
every positive step size
(Exercise [Gradient descent--ascent](#ex_mdl-lagrangian-duality-descent-ascent)).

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
p^\star(\mathbf{u}, \mathbf{v}) = \inf\,\{ f(\mathbf{x}) : g_i(\mathbf{x}) \le u_i,\; h_j(\mathbf{x}) = v_j \}.
$$

At $(\mathbf{0}, \mathbf{0})$ we recover the original optimum
$p^\star(\mathbf{0}, \mathbf{0})$, while taking $u_i > 0$ relaxes the $i$-th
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
p^\star(\mathbf{u}, \mathbf{v}) \;\ge\; p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top} \mathbf{u} - \boldsymbol{\nu}^{\star\top} \mathbf{v},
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
holding for perturbations of *any* size. Relaxing constraint $i$ by $u_i > 0$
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
writing $\|\mathbf{x}\|^2 - 1 \le 0$ without the factor of $\tfrac12$ would
halve the multiplier to $2$.

The closest-point problem of [The Closest Point on a Hyperplane](#subsec_mdl-closest-point) illustrates the
equality case. There, the minimum of $\tfrac12\|\mathbf{x}\|^2$ over the
hyperplane $\mathbf{a}^\top\mathbf{x} = b$ is
$p^\star(b) = b^2 / (2\|\mathbf{a}\|^2)$, and
$\partial p^\star / \partial b = -\nu^\star$ is simply
[Eq. 35.7.5](#eq_mdl-opt-shadow-price) applied to the perturbation
$h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = v$, which shifts the
hyperplane to $b + v$. That explains the increase of $0.02 = 0.2 \cdot 0.1$
that we observed numerically in that section.

#### Weight Decay and Norm Constraints <a id="subsec_mdl-weight-decay-duality" name="subsec_mdl-weight-decay-duality"></a>

In deep learning, we regularly control model complexity either by adding weight
decay ([Section 2.7](07_chapter_linear-regression.md#sec_weight_decay)) to a training loss $\ell(\mathbf{w})$ or by
imposing a hard norm constraint on the weights. Using the book's convention,
these two problems are

$$
\min_{\mathbf{w}}\; \ell(\mathbf{w}) + \frac{\lambda}{2} \|\mathbf{w}\|^2
\qquad \textrm{and} \qquad
\min_{\mathbf{w}}\; \ell(\mathbf{w}) \quad \textrm{subject to} \quad \tfrac12\|\mathbf{w}\|^2 \le \tfrac12 r^2 .
$$

At a stationary point of the penalized problem,
$\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$. For the constrained
problem, introducing a multiplier $\lambda \ge 0$ for
$g(\mathbf{w}) = \tfrac12\|\mathbf{w}\|^2 - \tfrac12 r^2$ produces the KKT
stationarity condition $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$:
the very same equation, with the weight-decay coefficient playing the role of
the Lagrange multiplier.

When the loss $\ell$ is *convex*, this equivalence works in both directions.
Going from penalty to constraint, let $\mathbf{w}_\lambda$ minimize the
penalized objective and choose the norm budget $r = \|\mathbf{w}_\lambda\|$.
Then $\mathbf{w}_\lambda$ is feasible, the constraint is active (satisfying
complementary slackness), and KKT stationarity holds automatically. Because the
KKT conditions are sufficient for convex problems
([Inequality Constraints and the KKT Conditions](#subsec_mdl-kkt-conditions)), $\mathbf{w}_\lambda$ solves the
constrained problem.

Going from constraint to penalty, take any budget $r > 0$. The origin
$\mathbf{w} = \mathbf{0}$ is strictly feasible, so Slater's condition holds. If
the constrained minimum is attained at $\mathbf{w}^\star$, KKT necessity yields
a multiplier $\lambda^\star(r) \ge 0$, and $\mathbf{w}^\star$ minimizes the
convex penalized objective $\ell(\mathbf{w}) + \tfrac{\lambda^\star}{2}\|\mathbf{w}\|^2$.
Whenever $\lambda^\star > 0$, the quadratic term makes this objective strictly
convex, so $\mathbf{w}^\star$ is its unique minimizer; when the budget is
slack, $\lambda^\star = 0$ and the penalized problem reduces to unregularized
minimization. By the shadow-price proposition,
$\lambda^\star(r) = -\partial p^\star / \partial(\tfrac12 r^2)$: the
weight-decay coefficient is the marginal reduction in training loss per unit of
half squared norm.

In fact, neither direction depends on the $\ell_2$ norm specifically. Replace
$\tfrac12\|\mathbf{w}\|^2$ by any convex penalty $\Omega(\mathbf{w})$, such as
the $\ell_1$ norm $\|\mathbf{w}\|_1$ used in the lasso
([Soft-Thresholding and the Proximal Operator](#subsec_mdl-proximal-operators)). Any minimizer $\mathbf{w}_\lambda$
of $\ell + \lambda\Omega$ solves the constrained problem with budget
$\Omega(\mathbf{w}) \le \Omega(\mathbf{w}_\lambda)$, since every $\mathbf{w}$
within that budget satisfies
$\ell(\mathbf{w}) \ge \ell(\mathbf{w}_\lambda) + \lambda\,(\Omega(\mathbf{w}_\lambda) - \Omega(\mathbf{w})) \ge \ell(\mathbf{w}_\lambda)$.
Conversely, for convex $\ell$ and any budget strictly above $\inf \Omega$,
Slater's condition holds, and the saddle-point proposition ensures that any
constrained minimizer also minimizes $\ell + \lambda^\star\Omega$.

Convexity of $\ell$, however, is essential for the full equivalence. For a
nonconvex loss, a penalized stationary point is still a KKT point of the
matching constrained problem, but the global solution sets can differ, and
certain norm budgets may be unattainable by *any* penalty weight $\lambda$
(Exercise [Penalty versus constraint without convexity](#ex_mdl-lagrangian-duality-penalty-nonconvex)).

It is worth noting a third interpretation of the same quadratic term. For a
squared loss with noise variance $\sigma^2$ and an isotropic Gaussian prior
$\mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$ on the weights, the penalty
$\tfrac\lambda2\|\mathbf{w}\|^2$ with $\lambda = \sigma^2/\tau^2$ is the
negative log-prior up to a constant and overall scale
([Section 36.6](33_chapter_mdl-probability-statistics.md#sec_mdl-maximum_likelihood)). Thus a single number $\lambda$ can be
read three ways: as a weight-decay coefficient, as a Lagrange multiplier for a
norm budget, and as a ratio of noise to prior variance.

Let us verify this equivalence numerically. For the convex least-squares loss
$\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2$ on random
data, we solve the penalized problem in closed form via
$(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$,
set $r = \|\mathbf{w}_\lambda\|$, and then solve the constrained problem using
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

![The convex conjugate as a supporting line. (a) For $f(x)=\tfrac12x^2$ and slope $2$, lowering the dashed line of slope $2$ until it touches the graph lands at $x=2$ with intercept $-2$, giving $f^*(2)=2$. (b) For $f(x)=|x|$, a line of slope $\tfrac12$ supports the graph at the origin with intercept $0$, whereas a line of slope $2$ climbs faster than $|x|$ for every intercept, giving $f^*(\tfrac12)=0$ and $f^*(2)=+\infty$. Thus the conjugate is finite precisely for the slopes that admit a supporting line below the graph.](img/mdl-opt-conjugate-intercept.svg)

<a id="fig_mdl-opt-conjugate-intercept" name="fig_mdl-opt-conjugate-intercept"></a>

The **convex conjugate** (also known as the Fenchel--Legendre transform) of a
function $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ records this
negated intercept for every slope vector $\mathbf{y}$ (we use an asterisk $*$
for conjugates and a star $\star$ for optima):

$$
f^*(\mathbf{y}) \;=\; \sup_{\mathbf{x}} \;\left( \mathbf{y}^\top \mathbf{x} - f(\mathbf{x}) \right).
$$

<p align="right">(35.7.6)</p>

<a id="eq_mdl-opt-conjugate" name="eq_mdl-opt-conjugate"></a>

In geometric terms, $f^*(\mathbf{y})$ is minus the vertical intercept of the
highest affine function of slope $\mathbf{y}$ that lies everywhere below the
graph of $f$. Rather than describing $f$ by its point values, the conjugate
describes $f$ by its family of supporting lines. For $f(x) = \tfrac12 x^2$ and
any slope $y$, the supremum is attained at $x = y$, giving
$f^*(y) = \tfrac12 y^2$: the quadratic is its own conjugate.

Allowing $f$ to take the value $+\infty$ is a convenient way to encode a
restricted domain: points where $f(\mathbf{x}) = +\infty$ never contribute to
the supremum, and convexity of such an extended-valued function simply means
convexity of its epigraph.

The supremum itself can also be $+\infty$. Take $f(x) = |x|$ and slope $y = 2$.
For $x > 0$, $2x - |x| = x$ grows without bound: no line of slope $2$ can stay
below the V-shaped graph, no matter how low its intercept. Whenever $|y| \le 1$,
on the other hand, $yx - |x| \le 0$ with equality at $x = 0$, so the line of
slope $y$ through the origin supports the graph. Therefore $f^*(y) = 0$ for
$|y| \le 1$ and $f^*(y) = +\infty$ otherwise
([Figure: The convex conjugate as a supporting line](#fig_mdl-opt-conjugate-intercept)(b)). In other words, the conjugate
of the absolute value is the *indicator function* of the interval $[-1, 1]$—the
function equal to $0$ inside the set and $+\infty$ outside it.

Two immediate properties follow straight from [Eq. 35.7.6](#eq_mdl-opt-conjugate).
First, $f^*$ is *always* convex, regardless of whether $f$ is convex. For each
fixed $\mathbf{x}$, the expression $\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$
is affine in $\mathbf{y}$, and the pointwise supremum of affine functions is
convex because its epigraph is the intersection of the half-spaces above them
(the exact mirror image of the argument that made $q$ concave).

Second, because $f^*(\mathbf{y})$ is the supremum over all $\mathbf{x}$, we
have $f^*(\mathbf{y}) \ge \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ for every
$\mathbf{x}$ and $\mathbf{y}$. Rearranging gives the **Fenchel--Young
inequality**,

$$
\mathbf{y}^\top \mathbf{x} \;\le\; f(\mathbf{x}) + f^*(\mathbf{y})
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
$\phi_0^*(0) = -\min \phi_0 = 0$ and $\phi_0(0) + \phi_0^*(0) = 1 > 0$,
because $x = 0$ is a local maximum rather than a point where a horizontal line
supports the graph from below. For the self-conjugate pair
$\tfrac12\|\mathbf{x}\|^2$, Fenchel--Young reduces to the familiar inequality
$\mathbf{y}^\top\mathbf{x} \le \tfrac12\|\mathbf{x}\|^2 + \tfrac12\|\mathbf{y}\|^2$.

Does passing to the conjugate lose any information? For any convex function $f$
that is *proper* (never $-\infty$ and not identically $+\infty$) and *closed*
(its epigraph is a closed set), its supporting lines determine the graph
completely, and taking the conjugate a second time recovers $f$: $f^{**} = f$
(Rockafellar, 1970). When $f$ is nonconvex (and bounded below by at least
one affine function), $f^{**}$ is the tightest closed convex function lying
below $f$—its convex envelope
(Exercise [Conjugate pairs](#ex_mdl-convexity-conjugate-pairs)d).

Here are the four conjugate pairs we use in this section and its exercises:

- $\tfrac12\|\mathbf{x}\|^2$ and $\tfrac12\|\mathbf{y}\|^2$, the self-conjugate
  pair;
- $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ and
  $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$ for $\mathbf{A} \succ 0$
  (attained at $\mathbf{x} = \mathbf{A}^{-1}\mathbf{y}$);
- $e^x$ and $y \log y - y$ for $y > 0$, taking the value $0$ at $y = 0$ and
  $+\infty$ for $y < 0$ (attained at $x = \log y$, so for instance
  $f^*(1) = -1$ and $f^*(e) = 0$);
- $\lambda\|\mathbf{x}\|_1$ and the indicator of the box
  $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$, the vector version of
  the absolute value above.

#### Duals of Linearly Constrained Problems <a id="duals-of-linearly-constrained-problems" name="duals-of-linearly-constrained-problems"></a>

Now return to the linearly constrained problem that motivated the conjugate:
minimize $f(\mathbf{x})$ subject to $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$.
Pulling a minus sign out of the infimum turns it directly into the supremum
defining $f^*$:

$$
\begin{aligned}
q(\boldsymbol{\lambda})
&= \inf_{\mathbf{x}} \left[ f(\mathbf{x}) + (\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x} \right] - \mathbf{b}^\top\boldsymbol{\lambda} \\
&= -\sup_{\mathbf{x}} \left[ (-\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x} - f(\mathbf{x}) \right] - \mathbf{b}^\top\boldsymbol{\lambda} \\
&= -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}.
\end{aligned}
$$

<p align="right">(35.7.8)</p>

<a id="eq_mdl-opt-dual-conjugate" name="eq_mdl-opt-dual-conjugate"></a>

For equality constraints $\mathbf{A}\mathbf{x} = \mathbf{b}$, the exact same
three lines yield
$q(\boldsymbol{\nu}) = -f^*(-\mathbf{A}^\top\boldsymbol{\nu}) - \mathbf{b}^\top\boldsymbol{\nu}$,
with $\boldsymbol{\nu}$ unconstrained in sign. Notice that this gives a second
explanation for why $q$ is concave: $f^*$ is convex, its argument is linear in
$\boldsymbol{\lambda}$, and the minus sign flips convexity to concavity.

Let us try [Eq. 35.7.8](#eq_mdl-opt-dual-conjugate) on the smallest possible example:
finding the point closest to the origin in a half-plane,
$\min_{\mathbf{x}} \tfrac12\|\mathbf{x}\|^2$ subject to
$\mathbf{a}^\top\mathbf{x} \le b$, with $\mathbf{a} = (1, 2)$ and $b = -1$.
Since the origin violates the constraint ($\mathbf{a}^\top\mathbf{0} = 0 > -1$),
the constraint must bind at the optimum. Plugging
$f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|^2$ and $\|\mathbf{a}\|^2 = 5$ into
[Eq. 35.7.8](#eq_mdl-opt-dual-conjugate) gives the dual function in one step:

$$
q(\lambda) = -\tfrac12 \lambda^2 \|\mathbf{a}\|^2 - b\lambda = \lambda - \tfrac52 \lambda^2 .
$$

Setting $q'(\lambda) = 1 - 5\lambda = 0$ yields $\lambda^\star = \tfrac15$ and
$d^\star = \tfrac15 - \tfrac1{10} = \tfrac1{10}$. The minimizer of the
Lagrangian at $\lambda^\star$ is the point attaining the conjugate supremum,
$\mathbf{x} = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$. Checking directly,
$\mathbf{a}^\top\mathbf{x} = -1 = b$ and
$f(\mathbf{x}) = \tfrac12(0.04 + 0.16) = \tfrac1{10} = d^\star$, so weak
duality certifies that $\mathbf{x}$ is optimal. This matches the projection
formula $(b / \|\mathbf{a}\|^2)\,\mathbf{a}$ from
[The Closest Point on a Hyperplane](#subsec_mdl-closest-point), obtained here for a different hyperplane—and
where the primal had two variables, the dual had one and fell in a single line.

#### Log-Sum-Exp and Entropy <a id="log-sum-exp-and-entropy" name="log-sum-exp-and-entropy"></a>

Throughout deep learning, softmax converts raw scores into probabilities by
exponentiating and normalizing. Why exponentials, rather than some other
positive function? The conjugate of the log-sum-exp function,
$\mathrm{lse}(\mathbf{x}) = \log \sum_i e^{x_i}$, gives a clean answer. Let
$\Delta = \{\mathbf{p} : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$
denote the probability simplex and $H(\mathbf{p}) = -\sum_i p_i \log p_i$ the
Shannon entropy.

To compute
$\mathrm{lse}^*(\mathbf{p}) = \sup_{\mathbf{x}} \bigl(\mathbf{p}^\top\mathbf{x} - \mathrm{lse}(\mathbf{x})\bigr)$,
first check when the supremum can be finite. If any coordinate $p_i$ is
negative, sending $x_i \to -\infty$ drives $\mathbf{p}^\top\mathbf{x}$ to
$+\infty$ while $\mathrm{lse}(\mathbf{x})$ stays bounded, so the supremum is
$+\infty$. If $\mathbf{1}^\top\mathbf{p} \neq 1$, shifting all coordinates by a
constant $\mathbf{x} = c\mathbf{1}$ gives
$c(\mathbf{1}^\top\mathbf{p} - 1) - \log n$ (since
$\mathrm{lse}(c\mathbf{1}) = c + \log n$), which again blows up as
$c \to \pm\infty$. Hence $\mathrm{lse}^*(\mathbf{p})$ is finite only on the
probability simplex $\Delta$.

For $\mathbf{p}$ in the interior of $\Delta$ (all $p_i > 0$), setting the
gradient with respect to $\mathbf{x}$ to zero gives
$\mathrm{softmax}(\mathbf{x}) = \mathbf{p}$, which is solved by
$\mathbf{x} = \log\mathbf{p}$ (up to an additive constant), yielding the value
$\sum_i p_i \log p_i$. If $\mathbf{p}$ lies on the boundary of $\Delta$ with
some $p_i = 0$, no finite maximizer exists because softmax outputs are always
strictly positive; nevertheless, sending those coordinates $x_i \to -\infty$
approaches the same value, so the formula extends continuously to all of
$\Delta$ under the standard convention $0 \log 0 = 0$. Because $\mathrm{lse}$
is convex and finite everywhere, $\mathrm{lse}^{**} = \mathrm{lse}$, giving the
conjugate pair

$$
\begin{aligned}
\mathrm{lse}^*(\mathbf{p}) &=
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
$\partial\,\mathrm{lse}/\partial x_i = e^{x_i} / \sum_j e^{x_j}$—precisely the
softmax (whose Hessian we computed in [Section 35.3](#sec_mdl-convexity)). Put another
way, among all distributions achieving the same expected score
$\mathbf{p}^\top\mathbf{x}$, softmax is the one with the largest entropy,
matching the maximum-entropy derivation in
[Maximum Entropy](33_chapter_mdl-probability-statistics.md#subsec_mdl-max-entropy-derivation) (and
Exercise [Maximum entropy and temperature](#ex_mdl-lagrangian-duality-max-entropy) derives softmax from
that constraint side). Without the entropy term, maximizing
$\mathbf{p}^\top\mathbf{x}$ over $\Delta$ puts all mass on $\arg\max_i x_i$;
adding entropy softens that hard selection into a smooth probability
distribution. The very same conjugacy construction, applied to the convex
generator of an $f$-divergence, produces the variational bounds used to train
$f$-GANs ([The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory.md#sec_mdl-f-gan-dual)).

### Worked Examples <a id="subsec_mdl-worked-duals" name="subsec_mdl-worked-duals"></a>

We now work through three examples that highlight what duality reveals in
practice. In the support vector machine, complementary slackness concentrates
the solution on a handful of data points, while the dual exposes the data only
through inner products. In water-filling, the Lagrange multiplier carries
tangible engineering units—communication rate per unit of power. Finally, a
one-dimensional nonconvex problem demonstrates the strict duality gap that
convexity prevents.

#### The Support Vector Machine Dual <a id="subsec_mdl-svm-dual" name="subsec_mdl-svm-dual"></a>

Given linearly separable training data $(\mathbf{x}_i, y_i)$ with labels
$y_i \in \{\pm 1\}$, the support vector machine
(Boser et al., 1992)
seeks the separating hyperplane $\mathbf{w}^\top\mathbf{x} + b = 0$ with the
widest possible margin. Its primal problem is

$$
\min_{\mathbf{w}, b}\; \tfrac12 \|\mathbf{w}\|^2
\quad \textrm{subject to} \quad y_i\,(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1, \;\; i = 1, \ldots, n.
$$

<p align="right">(35.7.10)</p>

<a id="eq_mdl-opt-svm-primal" name="eq_mdl-opt-svm-primal"></a>

Because the distance from a point $\mathbf{x}$ to the hyperplane is
$|\mathbf{w}^\top\mathbf{x} + b| / \|\mathbf{w}\|$
([Section 33.1](30_chapter_mdl-linear-algebra.md#sec_mdl-geometry-linear-algebraic-ops)), the two margin hyperplanes
$\mathbf{w}^\top\mathbf{x} + b = \pm 1$ sit at distance $1/\|\mathbf{w}\|$ on
either side of the decision boundary, or $2/\|\mathbf{w}\|$ apart. Minimizing
$\tfrac12\|\mathbf{w}\|^2$ therefore maximizes the margin. This is a convex
quadratic program with one affine inequality per training point. Since the
constraints are affine, Slater's condition requires only a feasible point—which
we obtain by rescaling any separating $(\mathbf{w}, b)$ until every point has
margin at least $1$. Strong duality is thus guaranteed.

Introduce one nonnegative multiplier $\alpha_i \ge 0$ for each constraint and
form the Lagrangian,

$$
\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha})
= \tfrac12\|\mathbf{w}\|^2 + \sum_i \alpha_i \left(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\right).
$$

To compute the dual function
$q(\boldsymbol{\alpha}) = \inf_{\mathbf{w}, b} \mathcal{L}$, notice first that
$\mathcal{L}$ is affine in the unpenalized offset $b$, with coefficient
$-\sum_i \alpha_i y_i$. Unless that coefficient vanishes, sending
$b \to \pm\infty$ drives $\mathcal{L}$ to $-\infty$, so
$q(\boldsymbol{\alpha}) = -\infty$ whenever $\sum_i \alpha_i y_i \neq 0$. Here
we see the effective domain of [Eq. 35.7.2](#eq_mdl-opt-dual-function) in action:
the finiteness condition $\sum_i \alpha_i y_i = 0$ becomes an explicit equality
constraint in the dual. On this domain the $b$-term disappears, leaving a
strictly convex quadratic in $\mathbf{w}$ whose unique minimum occurs where
$\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$:

$$
\mathbf{w} = \sum_i \alpha_i y_i\, \mathbf{x}_i,
\qquad\textrm{on the domain}\qquad
\sum_i \alpha_i y_i = 0.
$$

Thus the optimal weight vector is a linear combination of the training inputs,
weighted by their multipliers. Substituting this expression back into
$\mathcal{L}$ yields the **SVM dual**:

$$
\max_{\boldsymbol{\alpha} \succeq 0,\ \sum_i \alpha_i y_i = 0}\;\;
\sum_i \alpha_i \;-\; \tfrac12 \sum_{i,j} \alpha_i \alpha_j\, y_i y_j\, \mathbf{x}_i^\top \mathbf{x}_j.
$$

<p align="right">(35.7.11)</p>

<a id="eq_mdl-opt-svm-dual" name="eq_mdl-opt-svm-dual"></a>

Two striking consequences follow before we even choose a solver. First,
complementary slackness, $\alpha_i (1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)) = 0$,
tells us that any point with $\alpha_i > 0$ must satisfy
$y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$, lying right on one of the margin
hyperplanes. These points are the **support vectors**. In
[Figure: Maximum-margin separation of the eight points that the code cell…](#fig_mdl-opt-svm-margin) they can only be among the four ringed
points. Their constraints are active and their normals balance $\nabla f$, as
in [Figure: Geometry of the KKT conditions on a feasible region defined by two…](#fig_mdl-opt-kkt-active-set), whereas every point with
$\alpha_i = 0$ drops out of $\mathbf{w}$ completely. Second, the training inputs enter
[Eq. 35.7.11](#eq_mdl-opt-svm-dual) exclusively through inner products
$\mathbf{x}_i^\top\mathbf{x}_j$. Replacing those inner products with a kernel
function $k(\mathbf{x}_i, \mathbf{x}_j)$ immediately yields a nonlinear
classifier—a structure the primal formulation hides.

![Maximum-margin separation of the eight points that the code cell below uses. The solid line is the decision boundary $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = 0$ with $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ and $b^\star = -\tfrac37$. The dashed lines are the margin hyperplanes $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = \pm 1$, a distance $2/\|\mathbf{w}^\star\|$ apart. Only the four ringed points, which lie on a margin hyperplane, can carry $\alpha_i > 0$.](img/mdl-opt-svm-margin.svg)

<a id="fig_mdl-opt-svm-margin" name="fig_mdl-opt-svm-margin"></a>

Notice that the equality constraint $\sum_i \alpha_i y_i = 0$ arose solely
because the unpenalized offset $b$ left the Lagrangian affine in one direction.
To keep the dual feasible set as simple as the nonnegative orthant (where
projection just clips negative entries to zero), we solve a closely related
variant in code by folding the offset into the weights: augment each input with
a constant feature $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$, set
$\tilde{\mathbf{w}} = (\mathbf{w}, b)$, and minimize
$\tfrac12\|\tilde{\mathbf{w}}\|^2$ subject to
$y_i \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}_i \ge 1$. Because this variant
penalizes $b$ as well, its decision boundary can differ slightly from
[Eq. 35.7.10](#eq_mdl-opt-svm-primal); in return, its Lagrangian is strictly convex in
every primal variable, eliminating the equality constraint. Defining
$\mathbf{Q}_{ij} = y_i y_j \tilde{\mathbf{x}}_i^\top \tilde{\mathbf{x}}_j$, the
dual becomes

$$
\max_{\boldsymbol{\alpha} \succeq 0}\;\; \mathbf{1}^\top \boldsymbol{\alpha} - \tfrac12 \boldsymbol{\alpha}^\top \mathbf{Q}\, \boldsymbol{\alpha},
$$

<p align="right">(35.7.12)</p>

<a id="eq_mdl-opt-svm-dual-folded" name="eq_mdl-opt-svm-dual-folded"></a>

a concave quadratic over the nonnegative orthant. Applying projected gradient
ascent—the update of [Projections and Projected Gradient Descent](#subsec_mdl-projected-gd) with the step sign
flipped—iterates
$\boldsymbol{\alpha} \leftarrow \max(\mathbf{0},\, \boldsymbol{\alpha} + \eta\,(\mathbf{1} - \mathbf{Q}\boldsymbol{\alpha}))$
using the safe step size $\eta = 1/\lambda_{\max}(\mathbf{Q})$. Let us run this
ascent on eight points in the plane and check three predictions: does the
recovered hyperplane separate the data, do all positive multipliers sit on
points of margin $1$, and does the dual value match the primal value?

<a id="constrained-svm-dual" name="constrained-svm-dual"></a>

```python
X = np.array([[1.0, 1.5], [2.0, 0.5], [2.5, 2.0], [1.5, 3.0],
              [-1.0, -0.5], [-2.0, 1.0], [-1.5, -2.0], [0.5, -1.5]])
y = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
Xa = np.hstack([X, np.ones((len(X), 1))])     # fold the offset b into w
G = y[:, None] * Xa                           # rows y_i x~_i
Q = G @ G.T                                   # Q_ij = y_i y_j x~_i^T x~_j
alpha = np.zeros(len(X))
eta = 1.0 / np.linalg.eigvalsh(Q).max()       # 1 / lambda_max(Q)
for _ in range(5000):                         # projected gradient ascent
    alpha = np.maximum(0.0, alpha + eta * (1.0 - Q @ alpha))
w = G.T @ alpha                               # w~* = sum_i alpha_i y_i x~_i
margins = y * (Xa @ w)
dual, primal = alpha.sum() - 0.5 * alpha @ Q @ alpha, 0.5 * w @ w
print('alpha* =', alpha.round(4))
print('rank of Q =', np.linalg.matrix_rank(Q), '  multipliers > 0:', int((alpha > 1e-8).sum()))
print('w* =', w[:2].round(4), ' b* =', w[2].round(4),
      ' separates data:', bool((np.sign(Xa @ w) == y).all()))
print('margins y_i (w^T x_i + b) =', margins.round(4))
print(f'primal = {primal:.6f}, dual = {dual:.6f}, gap = {abs(primal - dual):.1e}, '
      f'comp. slack = {np.abs(alpha * (margins - 1.0)).max():.1e}')
```

All three predictions hold. Four multipliers are positive, and precisely those
four points sit at margin $1$; the other four have margins between $1.29$ and
$2.43$ with $\alpha_i = 0$. The printed digits match the exact solution
$\tilde{\mathbf{w}}^\star = (\tfrac47, \tfrac47, -\tfrac37)$—that is,
$\mathbf{w}^\star = (\tfrac47, \tfrac47)$ and $b^\star = -\tfrac37$—with
$p^\star = d^\star = \tfrac{41}{98} \approx 0.418367$ and a duality gap near
$10^{-16}$. (The equality of the primal and dual values also follows directly
from the identity $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ at
the optimum; see
Exercise [Support vectors and the dual value](#ex_mdl-constrained-optimization-duality-offset-folded-svm-dual)a.)

The printout also highlights a subtle point about interpreting dual solutions.
Because the primal objective $\tfrac12\|\tilde{\mathbf{w}}\|^2$ is strictly
convex, the primal optimum $\tilde{\mathbf{w}}^\star$ is unique. The dual
optimum $\boldsymbol{\alpha}^\star$ is *not*. Here
$\mathbf{Q} = \mathbf{G}\mathbf{G}^\top$, where $\mathbf{G}$ is the
$8 \times 3$ matrix with rows $y_i\tilde{\mathbf{x}}_i^\top$, so $\mathbf{Q}$
has rank at most $3$. Because the four support vectors correspond to four
vectors in $\mathbb{R}^3$, they are linearly dependent: there exists a nonzero
vector $\mathbf{d}$ supported on those four indices with
$\mathbf{G}^\top\mathbf{d} = \mathbf{0}$. Moving $\boldsymbol{\alpha}^\star$
along $\mathbf{d}$ leaves the quadratic term unchanged (since
$\mathbf{Q}\mathbf{d} = \mathbf{0}$) and leaves the linear term unchanged as
well, because every support vector has margin $1$:
$\mathbf{1}^\top\mathbf{d} = \sum_i d_i\, y_i\tilde{\mathbf{w}}^{\star\top}\tilde{\mathbf{x}}_i = \tilde{\mathbf{w}}^{\star\top}\mathbf{G}^\top\mathbf{d} = 0$.
Thus an entire line segment of multiplier vectors is optimal, all yielding the
same $\tilde{\mathbf{w}}^\star$ and the same dual value; projected ascent from
$\mathbf{0}$ simply returns one point on that segment. At each endpoint of the
segment, one of the four margin-$1$ points actually has $\alpha_i = 0$
(Exercise [Support vectors and the dual value](#ex_mdl-constrained-optimization-duality-offset-folded-svm-dual)c).
Remember that complementary slackness runs in one direction: $\alpha_i > 0$
guarantees margin $1$, but margin $1$ does not force $\alpha_i > 0$.

#### Water-Filling <a id="water-filling" name="water-filling"></a>

Our second worked example has both a closed-form solution and an unforgettable
physical picture. Suppose a transmitter must divide a total power budget $P$
across $n$ independent communication channels. Channel $i$ has background noise
power $N_i > 0$, and allocating power $P_i \ge 0$ to it yields a transmission
rate of $\log(1 + P_i / N_i)$ nats per use (Cover & Thomas, 1999). (Cover
and Thomas include a factor of $\tfrac12$ for a real Gaussian channel, which
rescales the Lagrange multiplier below without changing the optimal
allocation.) To maximize the total rate, we solve

$$
\max_{\mathbf{P}}\; U(\mathbf{P}) = \sum_{i=1}^n \log\left(1 + \frac{P_i}{N_i}\right)
\quad \textrm{subject to} \quad P_i \ge 0, \;\; \sum_i P_i = P.
$$

<p align="right">(35.7.13)</p>

<a id="eq_mdl-opt-waterfilling" name="eq_mdl-opt-waterfilling"></a>

Maximizing the concave function $U$ is equivalent to minimizing the convex
function $-U$ under affine constraints. Because a strictly positive feasible
allocation exists, Slater's condition holds, and the KKT conditions are both
necessary and sufficient. Introducing a multiplier $\nu$ for the budget
equality $\sum_i P_i - P = 0$ and multipliers $\lambda_i \ge 0$ for the
nonnegativity constraints $-P_i \le 0$, stationarity of the Lagrangian of $-U$
reads

$$
\frac{1}{N_i + P_i} = \nu - \lambda_i .
$$

Now read off the two cases. Whenever channel $i$ receives positive power
($P_i > 0$), complementary slackness forces $\lambda_i = 0$, so
$N_i + P_i = 1/\nu$: every active channel ends up at the exact same total
level $1/\nu$. Whenever channel $i$ receives no power ($P_i = 0$), dual
feasibility $\lambda_i = \nu - 1/N_i \ge 0$ requires $N_i \ge 1/\nu$. Writing
$\theta = 1/\nu$ for this common threshold, the optimal allocation takes the
compact form

$$
P_i^\star = \max(\theta - N_i,\, 0),
\qquad \textrm{with } \theta \textrm{ set by } \sum_i \max(\theta - N_i,\, 0) = P.
$$

This is the classic **water-filling** rule. Imagine each channel as a basin
whose floor sits at height $N_i$, and pour a volume $P$ of water into the
collection of basins. As [Figure: Water-filling for the noise floors and budget in the code cell below…](#fig_mdl-opt-water-filling) illustrates, the
water settles to a uniform surface level $\theta$, pouring the most power into
the quietest channels and leaving any basin whose floor exceeds $\theta$
completely dry. Because $\sum_i \max(\theta - N_i, 0)$ is continuous, piecewise
linear, zero for $\theta \le \min_i N_i$, and strictly increasing for
$\theta > \min_i N_i$, any budget $P > 0$ determines a unique water level
$\theta$, which bisection finds effortlessly. (The simplex projection in
[Projections and Projected Gradient Descent](#subsec_mdl-projected-gd) has the same threshold structure inverted:
subtract a common level from each coordinate and clip at zero.)

![Water-filling for the noise floors and budget in the code cell below: pouring $P=3$ units of power into basins with floors at $N_i$ fills the three quietest channels to the common level $\theta=1/\nu^\star\approx1.43$, allocating $P_i^\star=\theta-N_i$ to each, while the two basins with floors above $\theta$ receive nothing, as complementary slackness requires.](img/mdl-opt-water-filling.svg)

<a id="fig_mdl-opt-water-filling" name="fig_mdl-opt-water-filling"></a>

The shadow-price proposition gives $\nu^\star$ an immediate engineering
meaning. Since maximizing $U$ is minimizing $-U$, relaxing the budget from $P$
to $P + v$ changes $-U^\star$ at rate $-\nu^\star$, so
$\mathrm{d}U^\star / \mathrm{d}P = \nu^\star = 1/\theta$: the optimal
multiplier is the extra communication rate gained per unit of additional power.
Let us compute the water-filling allocation for five channels and check this
shadow-price prediction against finite differences at $P \pm 10^{-4}$.

<a id="constrained-water-filling" name="constrained-water-filling"></a>

```python
N = np.array([0.1, 0.4, 0.8, 1.6, 2.5])       # channel noise levels
P = 3.0                                       # total power budget

def water_fill(P, N, steps=60):
    lo, hi = N.min(), N.min() + P             # bracket for the water level
    for _ in range(steps):                    # bisection on the level theta
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if np.maximum(0, mid - N).sum() < P else (lo, mid)
    theta = 0.5 * (lo + hi)
    return theta, np.maximum(0.0, theta - N)

theta, power = water_fill(P, N)
print('water level theta =', f'{theta:.6f}', ' P* =', power.round(4),
      ' total =', f'{power.sum():.6f}')
print('wet channels at the common level:', (N + power)[power > 0].round(6))
print('dry channels above the level:    ', bool((N[power == 0] >= theta).all()))
rate = lambda power: np.log(1.0 + power / N).sum()
dP = 1e-4                                     # shadow price, two ways
nu = 1.0 / theta
sens = (rate(water_fill(P + dP, N)[1]) - rate(water_fill(P - dP, N)[1])) / (2 * dP)
print(f'nu = 1/theta = {nu:.6f} vs finite-difference dU*/dP = {sens:.6f}')
```

The power budget is met to machine precision, the three active channels all sit
at the common level $\theta = (3 + 0.1 + 0.4 + 0.8)/3 \approx 1.4333$, and the
noisy channels at $1.6$ and $2.5$ stay dry, just as dual feasibility requires.
Moreover, the multiplier $\nu^\star = 1/\theta = 0.697674$ matches the
finite-difference sensitivity $\mathrm{d}U^\star / \mathrm{d}P$ to all six
printed digits.

#### An Explicit Duality Gap <a id="subsec_mdl-explicit-duality-gap" name="subsec_mdl-explicit-duality-gap"></a>

Weak duality holds for every problem, but strong duality does not. A
one-dimensional nonconvex example makes the gap concrete. Over the domain
$\mathcal{D} = [0, 1]$, consider

$$
\min_{x \in [0, 1]}\; f(x) = -x^2
\quad \textrm{subject to} \quad g(x) = x - \tfrac12 \le 0 .
$$

Because $f(x) = -x^2$ is concave rather than convex, the problem is nonconvex.
The feasible set is $[0, \tfrac12]$, and the minimum sits at the right
endpoint, $p^\star = f(\tfrac12) = -\tfrac14$. We dualize only the constraint
$g(x) \le 0$, keeping $\mathcal{D} = [0, 1]$ as a hard domain constraint so
that the infimum in [Eq. 35.7.2](#eq_mdl-opt-dual-function) runs over $[0, 1]$ (weak
duality applies unchanged). For any $\lambda \ge 0$, the Lagrangian
$\mathcal{L}(x, \lambda) = -x^2 + \lambda(x - \tfrac12)$ is concave in $x$, so
its minimum on $[0, 1]$ must occur at one of the two endpoints:
$\mathcal{L}(0, \lambda) = -\lambda/2$ or
$\mathcal{L}(1, \lambda) = \lambda/2 - 1$. Therefore,

$$
q(\lambda) = \min\!\left(-\frac{\lambda}{2},\; \frac{\lambda}{2} - 1\right),
$$

which is piecewise linear and concave, as guaranteed. The two lines intersect
at $\lambda^\star = 1$, where $d^\star = -\tfrac12 < -\tfrac14 = p^\star$: a
strict duality gap of $\tfrac14$. Let us plot $q(\lambda)$ alongside $p^\star$
to compare this nonconvex dual curve with the clipping plot from the start of
the section.

<a id="constrained-duality-gap" name="constrained-duality-gap"></a>

```python
xs = np.linspace(0.0, 1.0, 4001)              # the domain D = [0, 1]
fx, gx = -xs**2, xs - 0.5                     # objective and constraint on D
p_star = fx[gx <= 0.0].min()                  # primal optimum: -1/4
lams = np.linspace(0.0, 3.0, 601)
q = np.array([(fx + lam * gx).min() for lam in lams])  # dual function on D
d_star, lam_star = q.max(), lams[q.argmax()]
print(f'p* = {p_star:.4f},  d* = {d_star:.4f} at lambda = {lam_star:.2f},'
      f'  gap = {p_star - d_star:.4f}')
d2l.plot(lams, [q, np.full_like(lams, p_star)], 'lambda', 'value',
         legend=['dual function q(lambda)', 'primal optimum p*'])
```

Unlike the clipping curve, which rose smoothly to touch $p^\star$, this tent
peaks at $-\tfrac12$, a full quarter below the primal optimum. Notice that a
strictly feasible point certainly exists—$x = \tfrac14$ lies in the interior of
$\mathcal{D}$ with $g(\tfrac14) = -\tfrac14 < 0$—so the gap is caused entirely
by the lack of convexity, not by a failure of Slater's condition. Returning to
panel (b) of [Figure: The supporting-line geometry of duality](#fig_mdl-opt-primal-dual-gap), the image curve
$\{(u, -(u + \tfrac12)^2) : u \in [-\tfrac12, \tfrac12]\}$ bends downward, so
no supporting line below $\mathcal{A}$ can reach $(0, p^\star)$; the highest
one, of slope $-1$, certifies only $-\tfrac12$.

Two open challenges remain. First, for a nonconvex problem, the dual can bound
the optimum but need not reach it. Second, even when a saddle point exists,
updating $\mathbf{x}$ and $\boldsymbol{\lambda}$ simultaneously can fail to
converge, a central difficulty in minimax training. While training an entire
deep network is nonconvex, many of its building blocks (projections, clipped
updates, last-layer fits, and convex trust-region subproblems) are convex, and
everything in this section applies directly to them. So far, however, every
derivation in this chapter has assumed exact real arithmetic; in the next
section we turn to what happens when finite floating-point precision, rather
than the optimization algorithm itself, determines the answer.

### Summary <a id="summary-7" name="summary-7"></a>

For any constrained optimization problem, the Lagrange dual function
$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$
is concave and satisfies weak duality, $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$,
so every choice of $\boldsymbol{\lambda} \succeq 0$ certifies a lower bound on
the primal optimum. When the primal problem is convex and satisfies Slater's
condition (a strictly feasible point for all non-affine inequalities), strong
duality closes the gap ($d^\star = p^\star$) and attained primal--dual optima
form a saddle point of the Lagrangian. For linear constraints, the dual reduces
to the convex conjugate,
$q(\boldsymbol{\lambda}) = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$,
which turns conjugate pairs such as log-sum-exp and negative entropy directly
into dual formulations. Under strong duality, the optimal multipliers act as
shadow prices ($\lambda_i^\star = -\partial p^\star / \partial u_i$ and
$\nu_j^\star = -\partial p^\star / \partial v_j$ wherever $p^\star$ is
differentiable), explaining why weight decay matches a norm constraint for
convex losses, why SVM multipliers vanish off the support vectors, and why the
water-filling multiplier $1/\theta$ measures communication rate per unit of
power. Without convexity, a strict duality gap can remain, as shown by
minimizing $-x^2$ on $[0, 1]$ subject to $x \le \tfrac12$.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_mdl-convexity-conjugate-pairs" name="ex_mdl-convexity-conjugate-pairs"></a>**Conjugate pairs.** Compute each conjugate
   from [Eq. 35.7.6](#eq_mdl-opt-conjugate).
    1. $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ with $\lambda > 0$.
    1. $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$ with
       $\mathbf{A} \succ 0$. What does the Fenchel--Young inequality
       [Eq. 35.7.7](#eq_mdl-opt-fenchel-young) state for this pair?
    1. The softplus $f(t) = \log(1 + e^t)$ on $\mathbb{R}$. The binary
       cross-entropy of a logit $t$ against a soft label $p \in [0, 1]$ is
       $\log(1 + e^t) - pt$. Use Fenchel--Young to show that it is at least
       the binary entropy $H(p) = -p\log p - (1-p)\log(1-p)$, with equality
       exactly when $p = 1/(1 + e^{-t})$, the sigmoid of $t$. Write the
       difference as a KL divergence.
    1. The double well $\phi_0(x) = (x^2 - 1)^2$ of
       [Recognizing Convexity](#subsec_mdl-recognizing-convexity) (the function $\phi$ there
       without its tilt $x/2$) is not convex. Find its convex envelope
       $\phi_0^{**}$ and the set on which $\phi_0^{**} < \phi_0$.

   *Adapted from Boyd and Vandenberghe,
   [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/),
   Examples 3.22 and 3.26.*

1. <a id="ex_mdl-lagrangian-duality-max-entropy" name="ex_mdl-lagrangian-duality-max-entropy"></a>**Maximum entropy and temperature.** The entropy of a probability vector
   $\mathbf{p} \in \mathbb{R}^n$ is $H(\mathbf{p}) = -\sum_i p_i \log p_i$.
   This exercise derives the softmax from the constraint side.
    1. Maximize $H$ subject to $\sum_i p_i = 1$ with one Lagrange
       multiplier, ignoring the sign constraints $p_i \ge 0$. Show that the
       only stationary point is the uniform distribution. Why does ignoring
       the sign constraints not change the answer?
    1. Fix scores $s_1, \ldots, s_n$, not all equal, and a target $\bar s$
       strictly between $\min_i s_i$ and $\max_i s_i$, and add the constraint
       $\sum_i p_i s_i = \bar s$. Show that the maximizer is
       $\mathbf{p} = \mathrm{softmax}(\beta\mathbf{s})$ for a scalar $\beta$
       determined by the multiplier of the score constraint. Show that the
       mean score under $\mathrm{softmax}(\beta\mathbf{s})$ increases strictly
       with $\beta$, so that exactly one $\beta$ meets the target.
    1. Let $H^\star(\bar s)$ be the maximal entropy. Show that
       $\mathrm{d}H^\star / \mathrm{d}\bar s = -\beta$, so that the multiplier
       prices the score constraint as the multiplier of
       [The Closest Point on a Hyperplane](#subsec_mdl-closest-point) prices the offset $b$. For which
       targets $\bar s$ is $\beta$ negative? What happens to the softmax
       temperature $1/\beta$ as $\bar s$ approaches $\max_i s_i$?

1. **A dual certificate for $\ell_1$ minimization.** Basis pursuit,

   $$\min_{\mathbf{x}}\; \|\mathbf{x}\|_1 \quad \textrm{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b},$$

   with $\mathbf{A} \in \mathbb{R}^{m \times n}$ and $m < n$, selects a sparse
   solution of an underdetermined linear system. Its constraints are affine,
   so Slater's condition needs only a feasible point and gives
   $d^\star = p^\star$ whenever the system has a solution. The conjugate of
   $\|\cdot\|_1$ is the indicator of the box
   $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le 1\}$.
    1. Use the equality form of [Eq. 35.7.8](#eq_mdl-opt-dual-conjugate) to show
       that, after replacing $\boldsymbol{\nu}$ by $-\boldsymbol{\nu}$, the
       dual problem is $\max_{\boldsymbol{\nu}} \mathbf{b}^\top \boldsymbol{\nu}$
       subject to $\|\mathbf{A}^\top \boldsymbol{\nu}\|_\infty \le 1$.
    1. Solve both problems by hand for $\mathbf{A} = (1\;\; 2)$ and $b = 2$,
       and check $d^\star = p^\star$.
    1. Let $\mathbf{x}^\star$ and $\boldsymbol{\nu}^\star$ be optimal. Show
       that $x_i^\star = 0$ wherever
       $|(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i| < 1$, and that
       $(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i = \mathrm{sign}(x_i^\star)$
       wherever $x_i^\star \neq 0$. A candidate $\mathbf{x}$ with
       $\mathbf{A}\mathbf{x} = \mathbf{b}$ is given. Which conditions must a
       vector $\boldsymbol{\nu}$ satisfy to certify that $\mathbf{x}$ is
       optimal without solving the problem?

1. <a id="ex_mdl-constrained-optimization-duality-offset-folded-svm-dual" name="ex_mdl-constrained-optimization-duality-offset-folded-svm-dual"></a>**Support vectors and the dual value.** For the offset-folded SVM dual
   [Eq. 35.7.12](#eq_mdl-opt-svm-dual-folded), let $\boldsymbol{\alpha}^\star$ be
   optimal and
   $\tilde{\mathbf{w}}^\star = \sum_i \alpha_i^\star y_i \tilde{\mathbf{x}}_i$.
    1. Show that $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ by
       writing the KKT conditions of the dual over the orthant. Conclude that
       the dual optimal value equals the primal value
       $\tfrac12 \|\tilde{\mathbf{w}}^\star\|^2$.
    1. Show that deleting a training point with $\alpha_j^\star = 0$ leaves
       the remaining multipliers optimal for the smaller problem and leaves
       $\tilde{\mathbf{w}}^\star$ unchanged. In leave-one-out validation, each
       of the $n$ points is classified by the SVM trained on the other
       $n - 1$ points. Conclude that the leave-one-out error rate is at most
       the fraction of points with $\alpha_i^\star > 0$, for every optimal
       $\boldsymbol{\alpha}^\star$. Which optimal $\boldsymbol{\alpha}^\star$
       gives the best bound?
    1. [code] The matrix $\mathbf{Q}$ of the SVM cell has rank $3$. Let $S$
       be the four indices with $\alpha_i^\star > 0$ and $\mathbf{G}_S$ the
       corresponding rows of `G`. Find a nonzero $\mathbf{d} \in \mathbb{R}^4$
       with $\mathbf{G}_S^\top\mathbf{d} = \mathbf{0}$ (use `np.linalg.svd` of
       $\mathbf{G}_S^\top$), and move $\boldsymbol{\alpha}^\star_S + t\mathbf{d}$ in
       each direction until a coordinate reaches zero. Verify that both
       endpoints are dual feasible, have dual value $\tfrac{41}{98}$, and give
       the same $\tilde{\mathbf{w}}^\star$. Which margin-$1$ point has
       $\alpha_i = 0$ at each endpoint? What does this say about reading
       "support vector" off the multipliers? (You should find the endpoints
       $(0, 0.204, 0, 0, 0, 0.192, 0, 0.441)$ and
       $(0.204, 0, 0, 0, 0, 0.273, 0, 0.359)$.)

1. <a id="ex_mdl-lagrangian-duality-descent-ascent" name="ex_mdl-lagrangian-duality-descent-ascent"></a>[code] **Gradient descent--ascent.** ● Primal--dual methods and GAN
   training update the minimizing variable by gradient descent and the
   maximizing variable by gradient ascent at the same time.
    1. For the bilinear game $\min_x \max_y\, xy$, whose saddle point is the
       origin, write simultaneous descent--ascent,
       $x \leftarrow x - \eta y$ and $y \leftarrow y + \eta x$, as a linear
       map. Show that every nonzero start spirals away from the saddle for
       every $\eta > 0$. Show that the alternating version, in which the
       $y$-update uses the new $x$, is a linear map with determinant $1$.
       What do its iterates do for $\eta < 2$?
    1. Run simultaneous descent--ascent on the Lagrangian
       $\mathcal{L}(\mathbf{x}, \nu) = \tfrac12\mathbf{x}^\top \mathbf{x} + \nu(\mathbf{a}^\top \mathbf{x} - b)$
       of the closest-point problem of [The Closest Point on a Hyperplane](#subsec_mdl-closest-point), here
       with $\mathbf{a} = (1, 2)$, $b = 1$, and the start
       $\mathbf{x} = \mathbf{0}$, $\nu = 0$. Find the step sizes for which the
       iterates converge to
       $(\mathbf{x}^\star, \nu^\star)$. Derive them from the eigenvalues of
       the update acting on the pair
       $(\mathbf{a}^\top \mathbf{x} / \|\mathbf{a}\|, \nu)$ and on the
       components of $\mathbf{x}$ orthogonal to $\mathbf{a}$.
    1. Add $\tfrac{\epsilon}{2} x^2$ with $0 < \epsilon \le 2$ to the
       objective of the bilinear game. For which step sizes does simultaneous
       descent--ascent converge now? Which term of the Lagrangian of the
       previous part plays the role of $\epsilon$?

1. <a id="ex_mdl-lagrangian-duality-penalty-nonconvex" name="ex_mdl-lagrangian-duality-penalty-nonconvex"></a>[code] **Penalty versus constraint without convexity.** ● For a convex
   loss, [Weight Decay and Norm Constraints](#subsec_mdl-weight-decay-duality) shows that weight decay and
   a norm constraint trace the same solutions. Take instead the nonconvex
   one-dimensional loss $\ell(w) = (w - 1)^2 (w - 3)^2 - w$, whose local
   minima lie near $w = 1.16$ and $w = 3.11$.
    1. On a fine grid of $w$, compute the penalized minimizers
       $w_\lambda = \mathrm{argmin}_w\, \ell(w) + \tfrac\lambda2 w^2$ for
       $\lambda$ on a logarithmic grid, and the constrained optimum
       $p^\star(r) = \min \{\ell(w) : w^2 \le r^2\}$ for $r \in [0, 3.2]$. Plot
       the points $(w_\lambda^2, \ell(w_\lambda))$ on top of the curve
       $(r^2, p^\star(r))$. Which budgets $r$ are never the norm $|w_\lambda|$
       of a penalized minimizer?
    1. Show that $w_\lambda$ minimizes $\ell(w) + \tfrac\lambda2 w^2$ if and
       only if the line of slope $-\tfrac\lambda2$ through
       $(w_\lambda^2, \ell(w_\lambda))$ lies below every point of the set
       $\{(w^2, \ell(w)) : w \in \mathbb{R}\}$. Use this and the
       supporting-line picture of [Figure: The supporting-line geometry of duality](#fig_mdl-opt-primal-dual-gap) to
       explain the missing budgets.
    1. Pick a budget $r$ in the missing range at which the constraint is
       active. Compute the KKT multiplier $\lambda$ of the constrained
       solution, with the constraint written $\tfrac12 w^2 \le \tfrac12 r^2$
       as in the text, and find a point where the penalized objective with this
       $\lambda$ is lower. Compute the duality gap $p^\star(r) - d^\star(r)$
       of the constrained problem.

1. <a id="ex_mdl-lagrangian-duality-entropic-ot" name="ex_mdl-lagrangian-duality-entropic-ot"></a>[extended] **Entropic optimal transport.** ●● Given probability vectors
   $\mathbf{p} \in \mathbb{R}^n$ and $\mathbf{r} \in \mathbb{R}^m$ and a cost
   matrix $\mathbf{C} \in \mathbb{R}^{n \times m}$, optimal transport finds
   the cheapest plan $\boldsymbol{\Gamma}$ that moves the mass $\mathbf{p}$ to
   the mass $\mathbf{r}$,

   $$\mathrm{OT} = \min_{\boldsymbol{\Gamma} \ge 0}\; \sum_{i,j} C_{ij} \Gamma_{ij} \quad \textrm{subject to} \quad \boldsymbol{\Gamma} \mathbf{1} = \mathbf{p}, \;\; \boldsymbol{\Gamma}^\top \mathbf{1} = \mathbf{r},$$

   a linear program with $nm$ variables. Entropic regularization
   (Cuturi, 2013) adds $\varepsilon \sum_{i,j} \Gamma_{ij} (\log \Gamma_{ij} - 1)$
   to the objective, with $\varepsilon > 0$; let $\boldsymbol{\Gamma}_\varepsilon$
   be the regularized optimum. Its solution by Sinkhorn iterations is used to
   compare distributions (Peyre & Cuturi, 2019).
    1. Form the Lagrangian with the terms
       $\boldsymbol{\phi}^\top (\mathbf{p} - \boldsymbol{\Gamma} \mathbf{1}) + \boldsymbol{\psi}^\top (\mathbf{r} - \boldsymbol{\Gamma}^\top \mathbf{1})$
       for the marginal constraints. Show that
       $\boldsymbol{\Gamma}_\varepsilon = \mathrm{diag}(\mathbf{u})\, \mathbf{K}\, \mathrm{diag}(\mathbf{v})$
       with $K_{ij} = e^{-C_{ij} / \varepsilon}$, $u_i = e^{\phi_i / \varepsilon}$,
       and $v_j = e^{\psi_j / \varepsilon}$. Why can the sign constraints
       $\Gamma_{ij} \ge 0$ be left out of the Lagrangian?
    1. Show that the dual function is

       $$q(\boldsymbol{\phi}, \boldsymbol{\psi}) = \mathbf{p}^\top \boldsymbol{\phi} + \mathbf{r}^\top \boldsymbol{\psi} - \varepsilon \sum_{i,j} e^{(\phi_i + \psi_j - C_{ij}) / \varepsilon},$$

       and that maximizing it exactly over $\boldsymbol{\phi}$ with
       $\boldsymbol{\psi}$ fixed gives the Sinkhorn update
       $\mathbf{u} = \mathbf{p} / (\mathbf{K} \mathbf{v})$, elementwise.
       Conclude that Sinkhorn's algorithm is block-coordinate ascent on a
       concave function and that its dual value never decreases. Why is every
       dual value a lower bound on $\mathrm{OT}$?
    1. Let $H(\boldsymbol{\Gamma}) = -\sum_{i,j} \Gamma_{ij} \log \Gamma_{ij}$,
       and grant that every feasible plan satisfies
       $\max(H(\mathbf{p}), H(\mathbf{r})) \le H(\boldsymbol{\Gamma}) \le H(\mathbf{p}) + H(\mathbf{r})$.
       Show that
       $0 \le \sum_{i,j} C_{ij} (\boldsymbol{\Gamma}_\varepsilon)_{ij} - \mathrm{OT} \le \varepsilon \min(H(\mathbf{p}), H(\mathbf{r}))$.
    1. Let the costs lie in $[0, 1]$. In float64, $e^{-x}$ rounds to zero
       for $x$ above about $745$. For which $\varepsilon$ can entries of
       $\mathbf{K}$ vanish, and what then happens to the multiplicative
       updates $\mathbf{u} = \mathbf{p} / (\mathbf{K}\mathbf{v})$? Explain why
       updating $\boldsymbol{\phi}$ and $\boldsymbol{\psi}$ directly, with a
       log-sum-exp in place of the products with $\mathbf{K}$, avoids the
       problem.

1. <a id="ex_mdl-lagrangian-duality-ridge-dual" name="ex_mdl-lagrangian-duality-ridge-dual"></a>[code] **The dual of ridge regression.** Write
   $\min_{\mathbf{w}}\tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$,
   with $\mathbf{A} \in \mathbb{R}^{n \times d}$, as
   $\min_{\mathbf{w}, \mathbf{z}}\tfrac12\|\mathbf{z}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$
   subject to $\mathbf{A}\mathbf{w} - \mathbf{b} - \mathbf{z} = \mathbf{0}$,
   with multiplier $\boldsymbol{\alpha} \in \mathbb{R}^n$.
    1. Minimize the Lagrangian over $\mathbf{z}$ and $\mathbf{w}$ to get
       $\mathbf{z} = \boldsymbol{\alpha}$, $\mathbf{w} = -\mathbf{A}^\top\boldsymbol{\alpha}/\lambda$,
       and the dual function
       $q(\boldsymbol{\alpha}) = -\tfrac12\|\boldsymbol{\alpha}\|^2 - \tfrac1{2\lambda}\boldsymbol{\alpha}^\top\mathbf{A}\mathbf{A}^\top\boldsymbol{\alpha} - \mathbf{b}^\top\boldsymbol{\alpha}$.
       Why does strong duality hold?
    1. Maximize $q$ to get
       $\boldsymbol{\alpha}^\star = -\lambda(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$
       and
       $\mathbf{w}^\star = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$.
       Explain why the solution is a combination of the rows of $\mathbf{A}$,
       as the SVM weight vector is a combination of the data points, and why
       the data enter only through $\mathbf{A}\mathbf{A}^\top$.
    1. For $n = 20$ examples and $d = 50$ features, verify numerically that
       the primal solve
       $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$
       and the dual formula agree to about $10^{-14}$, and that the primal and
       dual values coincide. Which solve is cheaper when $n \ll d$? What does
       replacing $\mathbf{A}\mathbf{A}^\top$ by a kernel matrix give?

[Discussions](https://d2l.discourse.group/t/36860)

## Numerical Stability and Conditioning <a id="sec_mdl-numerical-stability-conditioning" name="sec_mdl-numerical-stability-conditioning"></a>

Every computation in this chapter so far ran in floating point, and we read
its results as if they were exact real numbers. Most of the time, that
convenient fiction holds up. Occasionally, however, a training loss turns into
`NaN`, or a linear solver returns an answer that looks completely plausible
and is badly wrong. In this section we ask when finite-precision arithmetic,
rather than the optimization algorithm, decides the answer—and what we can do
about it.

Two small examples show the two ways numerical trouble arrives. First, the
three logits $(1000, 1001, 1002)$ define an entirely ordinary softmax, with
probabilities $(0.09, 0.24, 0.67)$. Yet if we evaluate the textbook formula as
written, it returns `NaN` three times, even in double precision (fp64).
Second, `np.linalg.solve` applied to a $12\times12$ linear system returns an
answer that is off by 30%, even though it is the exact solution of a system
that differs from the stated one only in the seventeenth decimal digit. The
first failure halts training with a `NaN` loss; the second slips past
unnoticed.

These two failures have fundamentally different causes. The naive softmax
formula passes through $e^{1000}$, a number too large for any standard
floating-point format to hold, whereas an algebraically equivalent rewrite
that never forms $e^{1000}$ is accurate to a few units in the last place. By
contrast, the $12\times12$ linear system is so sensitive that a rounding error
in the sixteenth digit of its data moves the solution in the first digit, and
no rewriting of the solver can undo that sensitivity.

To tell those two situations apart, we begin by examining how computers store
real numbers and how much error each rounding introduces. Next, we rewrite
softmax and cross-entropy so they never pass through numbers the format cannot
hold, and we rewrite the variance so it never subtracts nearly equal large
numbers. We then introduce a sensitivity measure—the condition number of a
function—that separates a bad algorithm from an inherently hard problem.
Finally, we see how the condition number of a linear system governs both the
digits a least-squares solve can keep and, as in
[Section 35.1](#sec_mdl-gradient-based-optimization), the number of steps gradient
descent requires. While [Section 5.5](10_chapter_builders-guide.md#sec_numerics) shows how modern training uses
low-precision formats in practice, here we derive why computations in them
succeed or fail.

Three ideas matter more than any individual formula: the relative rounding
model for floating-point arithmetic, the principle that an unstable algorithm
routes a well-conditioned problem through an ill-conditioned intermediate
step, and the bound linking a solver's solution error to the problem's
sensitivity. The subsections on summation order and ridge regularization can
be skipped on a first reading.

<a id="numerical-stability-conditioning-imports" name="numerical-stability-conditioning-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-numerical-stability-conditioning-numerical-stability-and-conditioning-1" name="mdl-numerical-stability-conditioning-numerical-stability-and-conditioning-1"></a>

```python
from fractions import Fraction
```

### Floating-Point Arithmetic <a id="subsec_mdl-floating-point" name="subsec_mdl-floating-point"></a>

#### Representation and Spacing <a id="representation-and-spacing" name="representation-and-spacing"></a>

What does a computer actually store when we ask it to store $1.1$? The
mechanism is easiest to see in a toy binary format that keeps only two bits
after the binary point. Between $1$ and $2$, this format can hold just four
values: $(1.00)_2=1$, $(1.01)_2=1.25$, $(1.10)_2=1.5$, and $(1.11)_2=1.75$.
Multiplying these four values by powers of two fills out the other intervals:
$2, 2.5, 3, 3.5$ between $2$ and $4$, and $0.5, 0.625, 0.75, 0.875$ between
$0.5$ and $1$. Each *octave*—an interval $[2^e, 2^{e+1})$ between consecutive
powers of two—holds exactly four values, so the absolute gap between adjacent
numbers doubles every time the magnitude doubles.

Any real number that falls between grid points is rounded to the nearest one:
$1.1\mapsto1$ (a relative error of $-0.091$), $1.3\mapsto1.25$ (an error of
$-0.038$), and $3.3\mapsto3.5$ (an error of $+0.061$). Halfway points are
ties, and standard arithmetic breaks ties toward the neighbor whose last bit
is $0$: the midpoint $1.125$ therefore rounds to $1$, an error of $-0.111$.
Notice that no relative error exceeds $1/8$. Rounding moves a number by at
most half a gap, and in every octave half a gap is $1/8$ of the octave's
smallest value. [Figure: Floating-point numbers on the real line for a toy format with two…](#fig_mdl-opt-fp-number-line) sketches this grid on the
real line.

![Floating-point numbers on the real line for a toy format with two mantissa bits (four values per octave, $\varepsilon_{\mathrm{mach}}=1/4$, smallest normal $0.25$). The absolute gap between neighbors doubles at every power of two while the relative gap stays near $\varepsilon_{\mathrm{mach}}$. Below the smallest normal, subnormal numbers continue with the same spacing down to zero; after the axis break, real formats end at their overflow thresholds (fp16 at $65504$, fp32 at about $3.4\times10^{38}$).](img/mdl-opt-fp-number-line.svg)

<a id="fig_mdl-opt-fp-number-line" name="fig_mdl-opt-fp-number-line"></a>

Real floating-point formats work in the same way, simply with more bits. A
floating-point number is scientific notation in base two with a fixed budget
of $p$ binary digits after the binary point,

$$
x = (-1)^s \cdot (1.b_1 b_2 \ldots b_p)_2 \cdot 2^{e},
$$

<p align="right">(35.8.1)</p>

<a id="eq_mdl-opt-float-format" name="eq_mdl-opt-float-format"></a>

specified by a sign bit $s$, *mantissa* (or significand) bits
$b_1,\ldots,b_p$, and an integer exponent $e$ drawn from a fixed range. The
exponent sets the range of magnitudes the format can represent, while the
mantissa sets its relative precision. Within the octave $[2^e, 2^{e+1})$,
adjacent values are spaced $2^{e-p}$ apart. The gap from $1$ to the next
representable number, $\varepsilon_{\mathrm{mach}}=2^{-p}$, is called
*machine epsilon*; our toy format has $p=2$ and
$\varepsilon_{\mathrm{mach}}=1/4$.

Rounding a real number $x$ to the nearest representable value moves it by at
most half a gap, $2^{e-p-1}$. Because $|x|\ge2^e$ throughout the octave, the
relative error is at most $2^{-p-1}$. Calling a value *normal* when it has the
form [Eq. 35.8.1](#eq_mdl-opt-float-format) with an in-range exponent, every real
$x$ that rounds to a normal number satisfies

$$
\mathrm{fl}(x) = x\,(1 + \delta), \qquad |\delta| \le u = \tfrac12\,\varepsilon_{\mathrm{mach}} = 2^{-p-1} .
$$

<p align="right">(35.8.2)</p>

<a id="eq_mdl-opt-rounding-model" name="eq_mdl-opt-rounding-model"></a>

In words, each rounding perturbs a number by at most one part in $2^{p+1}$:
one part in $8$ for our toy format, about one part in 17 million for fp32
($p=23$), and one part in $256$ for bf16 ($p=7$). The bound $u$ is called the
*unit roundoff*. Standard IEEE arithmetic rounds the result of every basic
operation to the nearest representable value, so the computed sum
$x\oplus y$ equals $(x+y)(1+\delta)$ with $|\delta|\le u$, and the same
guarantee holds for $-$, $\times$, and $/$
(IEEE & 754, 2019; Goldberg, 1991).

This clean relative model has three exceptions. Results larger than the format
can hold *overflow* to $\infty$. Results smaller than the smallest normal
number *underflow*, stepping down through *subnormal* numbers that fill the
remaining gap to zero. Undefined operations, such as $0/0$ or $\infty/\infty$,
produce `NaN`. All three are absolute-scale effects rather than relative ones,
and we will return to them right after putting the standard formats on the
table.

#### Formats <a id="formats" name="formats"></a>

Deep learning relies on five formats narrower than double precision (fp64).
Let us inspect each format's machine epsilon $\varepsilon_{\mathrm{mach}}$,
smallest normal number, and largest finite value directly from the library:

<a id="numerical-stability-conditioning-finfo" name="numerical-stability-conditioning-finfo"></a>

```python
print(f'{"dtype":>14} {"eps":>10} {"smallest normal":>16} {"max":>10}')
for dt in [torch.float16, torch.float32, torch.bfloat16,
           torch.float8_e4m3fn, torch.float8_e5m2]:
    fi = torch.finfo(dt)
    print(f'{str(dt).removeprefix("torch."):>14} {fi.eps:10.3e} '
          f'{fi.smallest_normal:16.3e} {fi.max:10.3e}')
```

**fp32** keeps $p=23$ mantissa bits (about seven decimal digits) and reaches up
to $3.4\times10^{38}$. **fp16** keeps $p=10$ bits (about three decimal digits)
but has a narrow exponent range: it overflows above $65504$, and below
$2^{-14}\approx6.1\times10^{-5}$ its values become subnormal. **bf16**
(`bfloat16` in the libraries) makes the opposite trade-off. It keeps all eight
exponent bits of fp32, preserving its vast dynamic range, at the cost of
keeping only $p=7$ mantissa bits ($\varepsilon_{\mathrm{mach}}=2^{-7}\approx
0.0078$, roughly two to three decimal digits). Notice that the value $2^{-8}$
often quoted for bf16 is its unit roundoff $u=\varepsilon_{\mathrm{mach}}/2$.
The two fp8 formats push this trade-off further still: E4M3 keeps three
mantissa bits (about one decimal digit) and tops out at $448$, while E5M2
keeps two mantissa bits with fp16's exponent range. With so little dynamic
range, fp8 is practical only when paired with a separate scale factor per
tensor or per block of values.

Because bf16 is simply the top 16 bits of an fp32 number—the same sign bit,
the same eight exponent bits, and the first seven mantissa bits—converting
fp32 to bf16 amounts to rounding off the low 16 bits. We can implement that
rounding directly with integer arithmetic on the raw bit pattern. The midpoint
of the discarded 16 bits is `0x8000`, so we add `0x7FFF` (one below the
midpoint), plus one more if the lowest kept bit is $1$, and then clear the
low 16 bits. This sum carries into the kept bits if and only if the discarded
part lies strictly above the midpoint, or sits right on the midpoint with an
odd kept bit. That is round-to-nearest, ties-to-even in a single line of bit
manipulation; Exercise
[Stochastic rounding](#ex_mdl-numerical-stability-conditioning-stochastic-rounding) builds
stochastic rounding on top of it. Let us verify it on one input above a
midpoint and two exact ties:

<a id="mdl-numerical-stability-conditioning-formats-1" name="mdl-numerical-stability-conditioning-formats-1"></a>

```python
def to_bf16(x):
    """Round float32 to the nearest bfloat16, ties to even."""
    bits = np.atleast_1d(np.asarray(x, np.float32)).view(np.uint32)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)

for x, expected in [(1 + 2**-8 + 2**-10, 1 + 2**-7),   # above the midpoint
                    (1 + 2**-8, 1.0),                  # tie, 1 is even
                    (1 + 3 * 2**-8, 1 + 2**-6)]:       # tie, 1 + 2^-6 is even
    print(f'{x:.8f} -> {to_bf16(x).item():.8f}   (expected {expected:.8f})')
```

As expected, the first input lies above the midpoint between $1$ and
$1+2^{-7}$ and rounds up. The second sits right on that midpoint and rounds
down to the even neighbor $1$, whereas the third sits on the midpoint between
$1+2^{-7}$ and $1+2^{-6}$ and rounds up to the even neighbor $1+2^{-6}$. Next,
let us check the same tie rule in fp32, observe how the spacing grows with
magnitude, and find the largest logit each format can exponentiate without
overflow:

<a id="numerical-stability-conditioning-spacing" name="numerical-stability-conditioning-spacing"></a>

```python
eps = np.finfo(np.float32).eps
one = np.float32(1.0)
print('1 + eps   != 1 :', one + eps != one)
print('1 + eps/2 == 1 :', one + np.float32(eps / 2) == one)
print('gap between float32 neighbors at 1    :', np.spacing(one))
print('gap between float32 neighbors at 2^20 :', np.spacing(np.float32(2.0**20)))
for dt in [np.float16, np.float32, np.float64]:
    print(f'{np.dtype(dt).name}: exp(x) overflows for x >',
          f'{np.log(np.finfo(dt).max):.2f}')
```

Here $1+\varepsilon_{\mathrm{mach}}/2$ is the midpoint between $1$ and its
upper neighbor, so ties-to-even sends it back to $1$. The worst-case rounding
error of half a gap really does occur, giving a relative error of $u/(1+u)$,
just inside the bound $|\delta|\le u$. Meanwhile, the gap at $2^{20}$ is
$2^{20}$ times (about a million times) the gap at $1$. Finally, the last three
lines pinpoint where $e^x$ overflows: above $11.09$ in fp16, $88.72$ in fp32,
and $709.78$ in fp64.

#### Overflow, Underflow, and Small Updates <a id="overflow-underflow-and-small-updates" name="overflow-underflow-and-small-updates"></a>

Because the exponential turns an additive scale into a multiplicative one,
even modest logits can overflow. In fp16, the ceiling
$\log 65504\approx11.09$ sits well inside the range of ordinary unnormalized
classifier scores.

At the opposite end, $e^{-x}$ underflows. Below the smallest normal number, a
format steps through subnormal numbers that keep the same absolute spacing
while shedding significant bits one by one, until values round all the way to
$0$. Taking $\log 0$ later produces $-\infty$, and the backward pass fills
with `inf` or `NaN`. In fp16, subnormals begin below
$2^{-14}\approx6.1\times10^{-5}$, the smallest subnormal is
$2^{-24}\approx6\times10^{-8}$, and anything below
$2^{-25}\approx3\times10^{-8}$ rounds straight to zero.

Addition introduces a second absolute threshold that matters directly for
training. A gradient step replaces a weight $w$ by $w-\eta g$. If the update
$\eta g$ is small compared with the spacing around $w$, the sum simply rounds
back to $w$, and the step vanishes without a trace.

**Proposition (small updates vanish).** *Let $w>0$ be a floating-point number
with $2^e\le w<2^{e+1}$ in a format with $p$ mantissa bits, and let
$\Delta$ be real. If $|\Delta|<2^{e-p-1}$, then $\mathrm{fl}(w+\Delta)=w$,
except when $w=2^e$ and $\Delta<0$; in that case the same holds for
$|\Delta|<2^{e-p-2}$.*

**Proof.** In $[2^e, 2^{e+1}]$ the representable numbers are $2^{e-p}$ apart,
so the neighbors of $w$ are $w\pm2^{e-p}$, except that below $w=2^e$ the
lower octave $[2^{e-1},2^e)$ begins and the spacing halves to $2^{e-p-1}$.
Rounding to the nearest number returns $w$ whenever $w+\Delta$ is closer to
$w$ than to the adjacent grid point on its side—that is, whenever $|\Delta|$
is strictly less than half of that gap. $\blacksquare$

For a weight update $\Delta=-\eta g$ with $2^e<w<2^{e+1}$, the proposition
reads

$$
\mathrm{fl}(w-\eta g)=w \qquad \textrm{whenever } |\eta g|<2^{e-p-1}=u\,2^e .
$$

<p align="right">(35.8.3)</p>

<a id="eq_mdl-opt-small-update" name="eq_mdl-opt-small-update"></a>

In short, any update smaller than roughly $u|w|$ is lost. The relative model
[Eq. 35.8.2](#eq_mdl-opt-rounding-model) describes products and quotients well, but
when we add two numbers of very different magnitudes, it hides this sharp
absolute cutoff.

A weight sitting right on a power of two, such as $w=1$, falls into the
exceptional case of the proposition: because the spacing halves below $1$, an
increase vanishes below $u$ (as [Section 5.5](10_chapter_builders-guide.md#sec_numerics) tests), whereas a
decrease already vanishes below $u/2$. In bf16, a weight equal to $1$ therefore
ignores any decrease smaller than $2^{-9}\approx0.002$, so a learning rate of
$10^{-3}$ with an order-$1$ gradient leaves the weight completely frozen. The
corresponding threshold is $2^{-12}\approx2.4\times10^{-4}$ in fp16 and
$2^{-25}\approx3\times10^{-8}$ in fp32—which is why mixed-precision training
keeps a master copy of the weights in fp32. Let us test steps straddling these
thresholds (computing the bf16 updates in fp32 and rounding with `to_bf16`):

<a id="mdl-numerical-stability-conditioning-overflow-underflow-and-small-updates" name="mdl-numerical-stability-conditioning-overflow-underflow-and-small-updates"></a>

```python
one32, one16 = np.float32(1.0), np.float16(1.0)
print('bfloat16: 1 - 1e-3 ->', to_bf16(one32 - np.float32(1e-3)).item())
print('bfloat16: 1 - 2e-3 ->', to_bf16(one32 - np.float32(2e-3)).item())
print('fp16    : 1 - 1e-4 ->', one16 - np.float16(1e-4))
print('fp16    : 1 - 3e-4 ->', one16 - np.float16(3e-4))
print('fp32    : 1 - 1e-3 ->', one32 - np.float32(1e-3))
```

Sure enough, a step of $10^{-3}$ leaves the bf16 weight stuck at $1$, whereas
$2\times10^{-3}$ clears the $0.00195$ threshold and jumps to the neighbor
$1-2^{-8}=0.99609375$. Similarly, fp16 swallows $10^{-4}$ and responds to
$3\times10^{-4}$ by stepping to $1-2^{-11}\approx0.9995$, while fp32 keeps the
full update.

Gradients run into the underflow threshold instead. In fp16, gradients below
$6.1\times10^{-5}$ lose precision and those below $3\times10^{-8}$ vanish to
zero. Multiplying the loss by a constant factor $S$ before the backward pass
scales every gradient up by $S$ and lifts them back into the normal range;
dividing by $S$ afterward in fp32 restores the true scale
([Loss Scaling for fp16](10_chapter_builders-guide.md#subsec_loss_scaling) covers the practical workflow, and Exercise
[Loss-scale window](#ex_mdl-numerical-stability-conditioning-loss-scale-window) determines
the admissible window for $S$).

*Stochastic rounding* (Gupta et al., 2015) removes the
lost-update cutoff in a different way. Instead of always rounding to the
nearest grid point, it rounds up or down at random with probabilities chosen
so that the expected stored value equals the exact result. Updates far too
small for round-to-nearest then still accumulate over many steps in
expectation
(Exercise [Stochastic rounding](#ex_mdl-numerical-stability-conditioning-stochastic-rounding)).

### Stable Softmax and Cross-Entropy <a id="subsec_mdl-stable-softmax" name="subsec_mdl-stable-softmax"></a>

Softmax, log-sum-exp, and cross-entropy all exponentiate logits, so all three
collide head-on with the overflow and underflow thresholds we just computed.
To keep everything concrete, we will carry one running example through this
subsection: a two-class classifier with logits $\mathbf z=(0,t)$ whose true
label is the unlikely class $0$. Its probabilities are
$\mathrm{softmax}(\mathbf z)=\bigl(1/(1+e^t),\, e^t/(1+e^t)\bigr)$, its
log-sum-exp is $\log(1+e^t)$, and the cross-entropy loss for class $0$ is
$\log(1+e^t)\approx t$ for large $t$. None of these outputs is extreme: even
at $t=100$, the probabilities are $3.7\times10^{-44}$ and $1$, and the loss
is simply $100$.

#### The Max Shift <a id="the-max-shift" name="the-max-shift"></a>

Given logits $\mathbf z\in\mathbb R^n$, the softmax vector is defined by

$$
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}} .
$$

At $t=100$, evaluating this formula directly forms $e^{100}$, which exceeds
fp32's overflow ceiling of $88.72$. The second entry turns into `inf/inf`
(`NaN`), and the first collapses to $1/\infty=0$. Notice that the true
probabilities themselves fit easily in fp32; only the intermediate exponential
does not.

Luckily, multiplying numerator and denominator by the same positive constant
$e^{-c}$ leaves the ratio untouched, so softmax is *shift-invariant*:

$$
\mathrm{softmax}(\mathbf{z} - c\mathbf{1}) = \mathrm{softmax}(\mathbf{z})
\qquad \textrm{for every } c \in \mathbb{R}.
$$

<p align="right">(35.8.4)</p>

<a id="eq_mdl-opt-softmax-shift" name="eq_mdl-opt-softmax-shift"></a>

Factoring $e^c$ out of the sum inside a logarithm gives the companion
identity for **log-sum-exp**, $\mathrm{lse}(\mathbf{z}) = \log \sum_j e^{z_j}$,
which is the logarithm of the softmax denominator:

$$
\mathrm{lse}(\mathbf{z}) = c + \log \sum_{j=1}^n e^{z_j - c} .
$$

<p align="right">(35.8.5)</p>

<a id="eq_mdl-opt-stable-lse" name="eq_mdl-opt-stable-lse"></a>

Both identities hold for any $c\in\mathbb{R}$, and choosing $c=\max_j z_j$
makes both computations safe. Every shifted exponent $z_j-c$ is then at most
$0$, so no exponential can overflow. At the same time, the largest term
equals $e^0=1$, so the sum is guaranteed to lie in $[1,n]$ and its logarithm
cannot underflow to $-\infty$. Let us test this on $(0, 100)$ in fp32, on the
opening's $(1000, 1001, 1002)$ in fp64, and on $(0, 10)$ where both versions
stay finite—do they return the exact same bits there?

<a id="numerical-stability-conditioning-stable-softmax" name="numerical-stability-conditioning-stable-softmax"></a>

```python
def softmax_naive(z):
    e = np.exp(z)
    return e / e.sum()

def softmax_stable(z):
    e = np.exp(z - z.max())        # shift by the max: largest exponent is 0
    return e / e.sum()

z = np.array([0.0, 100.0], dtype=np.float32)
with np.errstate(over='ignore', invalid='ignore'):
    print('naive  softmax(0, 100):', softmax_naive(z))
print('stable softmax(0, 100):', softmax_stable(z))
z = np.array([1000.0, 1001.0, 1002.0])        # the opening's logits, fp64
with np.errstate(over='ignore', invalid='ignore'):
    print('naive  softmax(1000, 1001, 1002):', softmax_naive(z))
print('stable softmax(1000, 1001, 1002):', softmax_stable(z).round(4))
z = np.array([0.0, 10.0], dtype=np.float32)
a, b = softmax_naive(z), softmax_stable(z)
print('softmax(0, 10), naive minus stable, in ulps:',
      (a - b) / np.spacing(b))
```

At $t=100$, the shifted softmax returns $(3.8\times10^{-44}, 1)$, the true
$3.7\times10^{-44}$ rounded onto the subnormal grid with five significant
bits left, while the direct formula returns $0$ and `NaN`. Switching to higher
precision does not cure the problem: the logits $(1000, 1001, 1002)$ from the
opening overflow $e^{1000}$ even in fp64, turning the direct formula into
three `NaN`s where the shifted version cleanly returns $(0.09, 0.24, 0.67)$.
At $t=10$, the two formulas either agree to the last bit or differ by one or
two units in the last place (*ulps*), because real-number identities do not
guarantee identical rounding orders. One edge case remains: the max shift
cannot rescue non-finite logits—if an entire row is $-\infty$, then
$c=-\infty$ and $z_j-c$ is undefined.

#### Bounds for Log-Sum-Exp <a id="bounds-for-log-sum-exp" name="bounds-for-log-sum-exp"></a>

Log-sum-exp is the log-normalizer of every exponential-family model
([Section 36.4](33_chapter_mdl-probability-statistics.md#sec_mdl-exponential-family)), and up to a single subtraction it is
the cross-entropy loss. The shift [Eq. 35.8.5](#eq_mdl-opt-stable-lse) immediately
tells us how close it sits to the largest logit:

**Proposition (log-sum-exp sandwich).** *For every
$\mathbf{z} \in \mathbb{R}^n$,*

$$
\max_j z_j \;\le\; \mathrm{lse}(\mathbf{z}) \;\le\; \max_j z_j + \log n .
$$

**Proof.** Set $c = \max_j z_j$ in [Eq. 35.8.5](#eq_mdl-opt-stable-lse). Every
exponential $e^{z_j - c}$ lies in $(0, 1]$ and the maximizing term equals
$1$, so the sum lies in $[1, n]$ and its logarithm in $[0, \log n]$. Adding
$c$ yields both bounds. $\blacksquare$

Log-sum-exp is therefore a *soft maximum*. In our two-class example,
$\mathrm{lse}(0,t)=\log(1+e^t)$ stays within $\log 2\approx0.69$ of
$\max(0,t)$, attaining the full gap at $t=0$ where the two logits tie and
hugging the maximum closely as $|t|$ grows
([Figure: Log-sum-exp as a soft maximum: $\mathrm{lse}(0,t)=\log(1+e^t)$ stays…](#fig_mdl-opt-softplus-max)).

![Log-sum-exp as a soft maximum: $\mathrm{lse}(0,t)=\log(1+e^t)$ stays within $\log 2$ of $\max(0,t)$, matching the sandwich bound for $n=2$. The gap peaks at $t=0$, where the two logits tie, and vanishes as $|t|$ grows.](img/mdl-opt-softplus-max.svg)

<a id="fig_mdl-opt-softplus-max" name="fig_mdl-opt-softplus-max"></a>

Moreover, its gradient is the softmax itself,
$\partial\,\mathrm{lse}(\mathbf z)/\partial z_i=e^{z_i}/\sum_j e^{z_j}=\mathrm{softmax}(\mathbf z)_i$.
That is why the gradient of cross-entropy with respect to the logits, for
label $y$, simplifies to $\mathrm{softmax}(\mathbf z)-\mathbf e_y$;
[Section 35.3](#sec_mdl-convexity) also shows that log-sum-exp is convex.

Subtracting the shifted log-sum-exp from the shifted logit yields the
**log-softmax**, computing log-probabilities directly without ever forming
the probabilities themselves:

$$
\log \mathrm{softmax}(\mathbf{z})_i = (z_i - c) - \log \sum_{j=1}^n e^{z_j - c},
\qquad c=\max_j z_j .
$$

<p align="right">(35.8.6)</p>

<a id="eq_mdl-opt-log-softmax" name="eq_mdl-opt-log-softmax"></a>

Because we never exponentiate the final result, a tiny probability cannot
underflow to zero before its logarithm is taken. Notice a subtle detail in
[Eq. 35.8.6](#eq_mdl-opt-log-softmax): the algebraically equivalent form
$z_i-\mathrm{lse}(\mathbf z)$ is noticeably worse in floating point, because
it first forms the large number $\mathrm{lse}=c+\log\sum_j e^{z_j-c}$ and
then subtracts it from the large number $z_i$. How much difference does that
parenthesization make? Let us compare both forms in fp32 on the logits
$(1000, 1001, 1002)$:

<a id="numerical-stability-conditioning-logsumexp" name="numerical-stability-conditioning-logsumexp"></a>

```python
z = np.array([1000.0, 1001.0, 1002.0], dtype=np.float32)
c = z.max()
s = np.log(np.exp(z - c).sum())           # log sum exp(z - c), in [0, log 3]
with np.errstate(over='ignore'):
    print('naive log(sum(exp(z))):', np.log(np.exp(z).sum()))
lse = c + s
print('lse = c + s           :', lse, '  float32 gap at 1002:', np.spacing(c))
log_p_sub = z - lse                       # forms lse, then subtracts it
log_p = (z - c) - s                       # never forms c + s
print(f'sum of exp(z - lse)    : {np.exp(log_p_sub).sum():.8f}')
print(f'sum of exp((z - c) - s): {np.exp(log_p).sum():.8f}')
```

The direct computation overflows to `inf`—as it would even in fp64, since
$1000>709.78$, which is what turned `inf/inf` into three `NaN`s in the
opening. The shifted value $\mathrm{lse}=1002.4076$ sits comfortably inside
the sandwich $[1002, 1002+\log 3]$. More interestingly, the two log-softmax
forms disagree: exponentiating $z_i-\mathrm{lse}$ gives probabilities that
sum to $1.0000132$, whereas [Eq. 35.8.6](#eq_mdl-opt-log-softmax) sums to
$1.0000000$.

Why did $z_i-\mathrm{lse}$ lose accuracy? Surprisingly, the subtraction
itself made no error at all. Whenever two floating-point numbers lie within a
factor of two of each other, their difference is exactly representable,
because both are multiples of the smaller number's spacing and their
difference needs no extra bits (Sterbenz's lemma, Exercise
[Exact subtraction](#ex_mdl-numerical-stability-conditioning-exact-subtraction)).

The error entered earlier, when $\mathrm{lse}$ was stored. Near $1002$,
fp32 numbers are $2^{-14}\approx6.1\times10^{-5}$ apart, so the true value
$1002.4076060$ rounds down by $1.32\times10^{-5}$. Every log-probability
computed as $z_i-\mathrm{lse}$ is therefore $1.32\times10^{-5}$ too high,
every resulting probability is inflated by the factor $e^{1.32\times10^{-5}}$,
and their sum overshoots $1$ by $1.32\times10^{-5}$. An absolute error in an
exponent turns into a relative error of the same size after exponentiation,
and the subtraction merely exposed an error that was already sitting in its
input—the central theme of [Catastrophic Cancellation](#subsec_mdl-catastrophic-cancellation).

#### Cross-Entropy from Logits <a id="cross-entropy-from-logits" name="cross-entropy-from-logits"></a>

The cross-entropy loss for label $y$ is simply the negative log-softmax, so
[Eq. 35.8.6](#eq_mdl-opt-log-softmax) gives it directly from the logits:

$$
-\log \mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y .
$$

<p align="right">(35.8.7)</p>

<a id="eq_mdl-opt-ce-from-logits" name="eq_mdl-opt-ce-from-logits"></a>

Computing the loss this way requires one stable log-sum-exp and one
subtraction, without ever forming a probability. On our running example, the
loss for class $0$ is $\mathrm{lse}(0,t)-0=\log(1+e^t)$. If we instead
compute probabilities first, the true-class probability
$e^{-t}/(1+e^{-t})\approx e^{-t}$ drops below fp32's normal range once
$t>87.3$ and underflows completely to zero near $t=104$, sending its negative
logarithm to $\infty$. Let us compare the two routes using the library's
built-in functions, with $t=103$ and $104$ straddling that cliff:

<a id="numerical-stability-conditioning-cross-entropy" name="numerical-stability-conditioning-cross-entropy"></a>

```python
print('    t  CE from logits    CE via probabilities')
for t in [20.0, 60.0, 103.0, 104.0]:
    logits = torch.tensor([[0.0, t]])
    y = torch.tensor([0])                        # label = the unlikely class
    from_logits = F.cross_entropy(logits, y)
    probs = F.softmax(logits, dim=1)             # stable softmax, then...
    from_probs = -torch.log(probs[0, y])         # ...take the log yourself
    print(f'{t:5.0f}  {from_logits.item():15.4f}  {from_probs.item():15.4f}')
```

Computed directly from logits, the loss equals $t$ in every row, and the
probability route matches it at $t=20$ and $60$. At $t=103$, however, the
probability $e^{-103}$ falls into the subnormal range, and what happens next
depends on how the library handles subnormal numbers.

PyTorch preserves subnormals: $e^{-103}\approx1.32\times2^{-149}$ rounds to
the smallest fp32 subnormal, $2^{-149}$. Only a single significant bit
survives, so the loss reads $149\log 2=103.2789$—wrong in the first decimal
place with no warning. At $t=104$, $e^{-104}<2^{-150}$ rounds to $0$, and
the loss becomes `inf`.

The practical takeaway is simple: keep losses, likelihoods, and posteriors
in log space until you actually need a probability. The fused loss in
[A Stable Cross-Entropy Loss](08_chapter_linear-classification.md#subsec_softmax-implementation-revisited) implements
[Eq. 35.8.7](#eq_mdl-opt-ce-from-logits) for this reason,
[Section 37.1](34_chapter_mdl-information-theory.md#sec_mdl-information_theory) interprets what cross-entropy measures,
and [Section 36.11](33_chapter_mdl-probability-statistics.md#sec_mdl-naive_bayes) sums hundreds of per-pixel
log-probabilities to avoid the same underflow.

### Catastrophic Cancellation <a id="subsec_mdl-catastrophic-cancellation" name="subsec_mdl-catastrophic-cancellation"></a>

#### The Condition Number of a Function <a id="subsec_mdl-relative-condition-number" name="subsec_mdl-relative-condition-number"></a>

In fp32, evaluating $\log(1+x)$ at $x=10^{-8}$ returns $0$—a relative error
of 100%—whereas the library function `log1p` returns $10^{-8}$. Is
$\log(1+x)$ near $x=0$ inherently hard to compute, or is the formula to
blame? To answer questions like this systematically, we need a quantity that
measures how strongly a function amplifies errors in its input, independent
of any particular algorithm.

The **relative condition number** of a differentiable function $f$ at a point
$x$ with $f(x)\ne0$ is the factor by which a small relative perturbation in
$x$ turns into a relative perturbation in $f(x)$. Perturbing $x$ to
$x(1+\delta)$ changes the output, to first order, to
$f(x(1+\delta))\approx f(x)+xf'(x)\,\delta$. Dividing the change by $f(x)$
gives the amplification factor

$$
\kappa_f(x)=\left|\frac{x\,f'(x)}{f(x)}\right| .
$$

<p align="right">(35.8.8)</p>

<a id="eq_mdl-opt-kappa-f" name="eq_mdl-opt-kappa-f"></a>

For example, the exponential has $\kappa_f(x)=|x|$: at $x=88$, an input error
of one unit roundoff becomes $88$ units in the output. That is the exact
mechanism we just saw in the log-softmax cell, where an absolute error in an
exponent became a relative error of the same size in the probability. Notice
that $\kappa_f$ is a first-order property of the exact mathematical function.
It says nothing about how $f$ is evaluated, and it breaks down where
$f(x)=0$, since relative error is undefined there.

Subtraction takes two inputs, and the same first-order reasoning applies to
both. Suppose $\hat a=a(1+\delta_a)$ and $\hat b=b(1+\delta_b)$ carry
relative errors $|\delta_a|,|\delta_b|\le u$, and suppose the subtraction
itself is exact. Then $\hat a-\hat b=(a-b)+(a\delta_a-b\delta_b)$, so the
triangle inequality bounds the relative error of the difference by

$$
\frac{|(\hat a-\hat b)-(a-b)|}{|a-b|}
=\frac{|a\delta_a-b\delta_b|}{|a-b|}
\le \frac{|a| + |b|}{|a - b|}\; u .
$$

<p align="right">(35.8.9)</p>

<a id="eq_mdl-opt-cancellation-factor" name="eq_mdl-opt-cancellation-factor"></a>

The factor $(|a|+|b|)/|a-b|$ is subtraction's condition number, and it blows
up whenever $a\approx b$. Subtracting two nearly equal numbers that already
carry rounding errors is called **catastrophic cancellation**: the accurate
leading digits cancel out, promoting the noise in the trailing digits into
the leading digits of the answer. For reference, the table below collects the
condition numbers of several common problems:

| problem | $\kappa_f$ | regime |
|----|----|----|
| $a-b$ | $(\lvert a\rvert+\lvert b\rvert)/\lvert a-b\rvert$ | large when $a\approx b$ |
| $\log(1+x)$ | $x/((1+x)\log(1+x))$ | $1.000$ at $x=10^{-8}$, $0.82$ at $x=0.5$ |
| $e^x$ | $\lvert x\rvert$ | large for large $\lvert x\rvert$ |
| $1-\cos x$ | $x\sin x/(1-\cos x)$ | tends to $2$ as $x\to0$ |
| $\sqrt x$ | $1/2$ | always |
| variance of data with mean $m$, spread $s$ | at most $2(1+\lvert m\rvert/s)$ | derived below |

The second row settles our opening question: $\log(1+x)$ near $x=0$ is
completely well conditioned ($\kappa_f\approx 1$). The naive algorithm
`log(1 + x)` fails because it takes a detour through an ill-conditioned
intermediate step. It first forms $y=1+x$ and then evaluates $\log y$ at
$y\approx 1$, where the logarithm has
$\kappa_{\log}(y)=1/|\log y|\approx 1/x=10^8$. Rounding $1+x$ introduces a
relative error of order $u$ in $y$, which $\log$ magnifies by $10^8$—more
than 100% in fp32. By contrast, `log1p` is written so that the rounding error
of $1+x$ never enters the result; for tiny $x$, it simply returns $x$.

This gives us the organizing principle of the entire section: *an unstable
algorithm routes a well-conditioned problem through an ill-conditioned
intermediate step.* Whenever $\kappa_f$ is small and the computed answer is
bad, the algorithm is at fault and we should rewrite it. Whenever $\kappa_f$
itself is large, no algorithm can rescue the answer—we must change the
problem instead, which is the subject of
[Conditioning](#subsec_mdl-conditioning-revisited).

#### Subtraction of Nearly Equal Numbers <a id="subtraction-of-nearly-equal-numbers" name="subtraction-of-nearly-equal-numbers"></a>

Let us test this in code. The cell below repeats the $\log(1+x)$ experiment
and then subtracts two fp32 numbers that agree in their first seven decimal
digits, $1.0002344$ and $1.0002341$, whose true difference is
$3.0\times10^{-7}$:

<a id="numerical-stability-conditioning-log1p" name="numerical-stability-conditioning-log1p"></a>

```python
x = np.float32(1e-8)
print('float32 rounds 1 + x to:', np.float32(1.0) + x)
print('log(1 + x) =', np.log(np.float32(1.0) + x), '   log1p(x) =', np.log1p(x))
a, b = np.float32(1.0002344), np.float32(1.0002341)
print(f'stored a = {float(a):.10f}, b = {float(b):.10f}')
print('a - b =', a - b, '=', (a - b) / np.spacing(np.float32(1.0)), 'ulps of 1')
print('float64: log(1 + 1e-20) =', np.log(1 + 1e-20),
      '  log1p(1e-20) =', np.log1p(1e-20))
```

Between $1$ and $2$, every fp32 difference is an integer multiple of
$\varepsilon_{\mathrm{mach}}=1.19\times10^{-7}$, and the true difference
$3.0\times10^{-7}$ does not fall on that grid. The subtraction returned two
ulps, $2.38\times10^{-7}$ (20% too small), yet once again it committed no error
of its own. The inputs were stored as $1.0002343655$ and $1.0002341270$, and
their exact difference is what the cell printed; the error was already baked
into the stored inputs. Here the cancellation factor
[Eq. 35.8.9](#eq_mdl-opt-cancellation-factor) is
$2.0005/(3\times10^{-7})\approx7\times10^6$. Multiplied by
$u\approx6\times10^{-8}$, it allows a relative error of up to $0.4$, and the
observed $0.2$ falls squarely inside the bound.

The same cancellation appears in $\log(1+x)$ and $e^x-1$ near $0$ (where
`log1p` and `expm1` avoid it), in $1-\cos x$ near $0$ (rewritten as
$2\sin^2(x/2)$), and in the quadratic formula when $b^2\gg 4|ac|$ (Exercise
[Blame the problem or the algorithm](#ex_mdl-numerical-stability-conditioning-blame)). In every one of
these cases, an algebraic rewrite removes the offending subtraction.

Finite differences are the one place where we cannot eliminate the
subtraction and must settle for a compromise. A numerical gradient check
compares automatic differentiation against the forward difference
$(f(x+h)-f(x))/h$. How small should we make the step $h$? By Taylor's
theorem, the mathematical truncation error is about $\tfrac h2|f''(x)|$,
which shrinks as $h\to 0$. Meanwhile, each function evaluation carries a
rounding error of roughly $u|f(x)|$, and dividing their difference by $h$
magnifies that error to about $2u|f(x)|/h$, which blows up as $h\to 0$. The
total error is minimized where the two terms balance, at

$$
h^\star=2\sqrt{\frac{u\,|f(x)|}{|f''(x)|}},
\qquad \textrm{with error about } 2\sqrt{u\,|f(x)f''(x)|} .
$$

Because the optimal error scales as $\sqrt{u}$, the best possible forward
difference keeps only about half of the format's digits. For $f=\sin$ at
$x=1$, this predicts $h^\star\approx2\times10^{-8}$ (error
$1.8\times10^{-8}$) in fp64 and $h^\star\approx5\times10^{-4}$ in fp32. Let
us sweep $h$ from $10^{-2}$ down to $10^{-12}$ in both formats to see the
trade-off directly:

<a id="mdl-numerical-stability-conditioning-subtraction-of-nearly-equal-numbers-1" name="mdl-numerical-stability-conditioning-subtraction-of-nearly-equal-numbers-1"></a>

```python
print('      h   error in fp64   error in fp32')
for h in 10.0 ** -np.arange(2, 13):
    err = [abs(float((np.sin(t(1) + t(h)) - np.sin(t(1))) / t(h)) - np.cos(1.0))
           for t in (np.float64, np.float32)]  # forward difference of sin at 1
    print(f'{h:7.0e}  {err[0]:14.1e}  {err[1]:14.1e}')
```

In fp64, the error drops linearly with $h$ from $4\times10^{-3}$ at
$h=10^{-2}$ (where truncation dominates) down to roughly $10^{-8}$ near
$h=10^{-8}$ (the exact value at any single $h$ fluctuates with rounding
noise), and then climbs back to $4\times10^{-5}$ at $h=10^{-12}$ as
cancellation takes over. In fp32, the sweet spot at $h=10^{-3}$ to $10^{-4}$
leaves only about three correct digits; from $h=10^{-8}$ downward, $1+h$
rounds straight to $1$, making the difference quotient $0$ and the error
equal to the entire derivative, $\cos 1=0.54$. That is why numerical gradient
checks should always run in fp64.

Notice, too, that switching to higher precision never cures cancellation—it
merely pushes the failure to smaller inputs. The last line of the earlier
`log1p` cell showed `log(1 + 1e-20)` returning $0$ in fp64 just as fp32 did
at $10^{-8}$, while `log1p` stayed accurate in both. Reformulating the
expression removes the ill-conditioned step itself (Higham, 2002).

#### One-Pass Variance <a id="one-pass-variance" name="one-pass-variance"></a>

Catastrophic cancellation also hides inside formulas that look completely
innocent. Computing a sample variance is the classic example—and it matters
directly in deep learning, where normalization layers and data-preprocessing
pipelines compute variances continuously.

For data $x_1,\ldots,x_N$ with mean $m$ and standard deviation $s$, the
textbook identity

$$
\frac1N\sum_{i=1}^N(x_i-m)^2 = \frac1N\sum_{i=1}^N x_i^2 - m^2 ,
$$

tempts us to compute the variance in a single pass by accumulating only the
sums of $x_i$ and $x_i^2$. In exact arithmetic the identity is flawless; in
floating point it is a trap. Whenever $s\ll|m|$, both terms on the right sit
near $m^2$ while their difference is $s^2$, so the cancellation factor
[Eq. 35.8.9](#eq_mdl-opt-cancellation-factor) is roughly $2m^2/s^2$. For $m=10^9$
and $s=1$, that factor reaches $2\times10^{18}$—two orders of magnitude
larger than the $10^{16}$ that fp64 can absorb.

How much of this loss is forced by the problem itself? Let us check the
condition number of the variance. Perturb each input $x_i$ by a relative
error $\delta_i$ with $|\delta_i|\le u$, replacing $x_i$ by
$x_i+x_i\delta_i$. The derivative of the variance with respect to $x_i$ is
$\tfrac2N(x_i-m)$, because the induced change in $m$ multiplies
$\sum_i(x_i-m)=0$. Writing $x_i=(x_i-m)+m$, the first-order change in the
variance is therefore

$$
\frac2N\sum_{i=1}^N(x_i-m)\,x_i\delta_i
=\frac2N\sum_{i=1}^N(x_i-m)^2\delta_i+\frac{2m}N\sum_{i=1}^N(x_i-m)\,\delta_i .
$$

The first sum has magnitude at most $2s^2 u$. By the Cauchy–Schwarz
inequality, the second has magnitude at most
$2|m|u\cdot\frac1N\sum_i|x_i-m|\le 2|m|s\,u$. Dividing by $s^2$ shows that
the relative condition number of the variance is at most
$2(1+|m|/s)\approx 2|m|/s$, or about $2\times10^9$ here (choosing
$\delta_i=u\,\mathrm{sign}(x_i-m)$ gives $1.6\,|m|/s$ for Gaussian data).
The problem itself therefore permits an error of only
$2\times10^9 u\approx 2\times10^{-7}$—about seven accurate digits. The naive
one-pass formula, by contrast, suffers an error of order $(m/s)^2 u$: it
*squares* the condition number, just as the normal equations will square the
condition number of a matrix in [Conditioning](#subsec_mdl-conditioning-revisited).

A stable one-pass algorithm keeps all deviations at the scale $s$ rather than
$m^2$. Welford (1962) maintains a running mean $m_k$ and a running sum
of *centered* squares $M_k = \sum_{i \le k} (x_i - m_k)^2$, updating both
from the deviation $d_k=x_k-m_{k-1}$ of each new sample from the previous
mean:

$$
m_k = m_{k-1} + \frac{d_k}{k},
\qquad
M_k = M_{k-1} + d_k\,(x_k - m_k).
$$

<p align="right">(35.8.10)</p>

<a id="eq_mdl-opt-welford" name="eq_mdl-opt-welford"></a>

Notice the asymmetry in the update of $M_k$: it multiplies the deviation from
the *old* mean by the deviation from the *new* mean. That asymmetry is
precisely what makes the recursion exact:

**Proposition (Welford's recursion).** *With $m_0 = M_0 = 0$, the
recursions [Eq. 35.8.10](#eq_mdl-opt-welford) satisfy, for every $k \ge 1$ and in
exact arithmetic,*

$$
m_k = \frac{1}{k} \sum_{i=1}^k x_i,
\qquad
M_k = \sum_{i=1}^k (x_i - m_k)^2 .
$$

**Proof.** The mean identity $k\, m_k = (k-1)\, m_{k-1} + x_k$ follows
immediately from the first recursion. For $M_k$, we induct on $k$. Using
$m_k - m_{k-1} = d_k/k$ and $x_k - m_k = d_k\,(k-1)/k$, we split off the
$k$-th term and recenter the first $k-1$ terms around $m_{k-1}$:

$$
\begin{aligned}
\sum_{i=1}^{k} (x_i - m_k)^2
&= \sum_{i=1}^{k-1} \left( (x_i - m_{k-1}) - \tfrac{d_k}{k} \right)^2 + (x_k - m_k)^2 \\
&= M_{k-1} + (k-1)\tfrac{d_k^2}{k^2} + \tfrac{(k-1)^2}{k^2}d_k^2 .
\end{aligned}
$$

The cross term vanishes because $\sum_{i \le k-1} (x_i - m_{k-1}) = 0$, and
the inductive hypothesis identifies the first sum as $M_{k-1}$. Combining the
remaining two terms gives
$\frac{k-1}{k}\,d_k^2 = d_k \cdot d_k\frac{k-1}{k} = d_k(x_k - m_k)$, which
is exactly what the recursion adds. $\blacksquare$

Proving that Welford's recursion also stays accurate in floating point is the
harder step, and we sketch only the intuition here (see Higham (2002)
for the full analysis). At first glance, Welford's update still subtracts
large numbers, since $x_k$ and $m_{k-1}$ both sit near $10^9$. By Sterbenz's
lemma, however, that subtraction is exact, and $x_k$ is exact input data, so
the only error in $d_k$ comes from the running mean—at most a few dozen ulps
at $|m|$ over $10^5$ steps. Every quantity added into $M_k$ is therefore a
deviation of scale $s$, so rounding errors in the updates enter relative to
$s^2$ rather than $m^2$. Even a constant offset $\varepsilon$ in the mean
shifts a centered sum of squares only by $N\varepsilon^2$, because the
first-order term multiplies $\sum_i(x_i-m)=0$. In practice, Welford's error
matches the problem's own sensitivity, $u|m|/s\approx 1.1\times10^{-7}$,
whereas the naive one-pass formula suffers an error of
$(m/s)^2 u\approx 100$.

Let us compare all three methods—naive one-pass, Welford, and a two-pass
reference—on $10^5$ fp64 samples with mean $10^9$ and variance $1$:

<a id="numerical-stability-conditioning-welford" name="numerical-stability-conditioning-welford"></a>

```python
rng = np.random.default_rng()
x = 1e9 + rng.normal(0.0, 1.0, size=100_000)    # mean 1e9, variance 1

naive = (x**2).mean() - x.mean()**2             # one pass, cancels
two_pass = ((x - x.mean())**2).mean()           # subtract the mean first

m, M = 0.0, 0.0                                 # Welford: one pass
for k, xk in enumerate(x, start=1):
    d = xk - m
    m += d / k                                  # m_k
    M += d * (xk - m)                           # M_k
welford = M / len(x)

print(f'naive E[x^2] - E[x]^2 : {naive:12.6f}   (= {naive / 128:.0f} x 128)')
print(f'Welford, one pass     : {welford:12.6f}')
print(f'two-pass reference    : {two_pass:12.6f}')
print(f'Welford vs two-pass   : {abs(welford - two_pass) / two_pass:.1e} relative')
print('float64 gap near 1e18 :', np.spacing(1e18))
```

The naive one-pass estimate comes out as an exact multiple of $128$ (typically
$0$, $\pm128$, or $\pm256$), nowhere near the true variance $1$, and frequently
negative. Why $128$? Both $\frac1N\sum x_i^2$ and $m^2$ lie in
$[2^{59}, 2^{60})$, where adjacent fp64 numbers are $2^{59-52}=128$ apart, so
their difference can only be a multiple of $128$: our predicted error of
about $100$, quantized to the grid. Welford's recursion, on the other hand,
matches the two-pass reference to at least seven digits—and often eight or
nine, because rounding errors of opposite signs partly cancel across the sum.

The same caution applies whenever a variance is accumulated in one pass, such
as computing streaming statistics over a dataset. (The running moments that
batch normalization maintains for inference are exponential moving averages,
[Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm), which do not subtract large running sums.)

#### Summation Order <a id="summation-order" name="summation-order"></a>

Both the naive variance and the two-pass reference sum $10^5$ numbers, and in
floating point the order of addition matters. Each addition introduces a
factor $(1+\delta_k)$, so in a plain left-to-right sum the first term passes
through all $n-1$ roundings. To first order in $u$, a left-to-right sum
satisfies

$$
\Bigl|\mathrm{fl}\Bigl(\sum_{i=1}^n x_i\Bigr)-\sum_{i=1}^n x_i\Bigr|
\le(n-1)\,u\sum_{i=1}^n|x_i| .
$$

Because early terms accumulate the rounding error of every subsequent
addition, the worst-case error grows linearly with $n$. *Pairwise* summation
avoids this by recursively summing the two halves of the array, so every term
passes through only $\log_2 n$ additions and the bound shrinks to
$u\log_2 n\sum_i|x_i|$; NumPy's `sum` uses a blocked version of this idea.
Kahan's compensated summation goes one step further, carrying each addition's
rounding error in a running correction variable to achieve an error bound
independent of $n$ (Exercise
[Summation error growth](#ex_mdl-numerical-stability-conditioning-summation-error-growth)). Let
us add $10^7$ copies of fp32's $0.1$ (whose stored value is
$0.100000001490\ldots$) both left to right and pairwise, padding the pairwise
array with zeros to $2^{24}$ entries and repeatedly adding adjacent pairs:

<a id="mdl-numerical-stability-conditioning-summation-order" name="mdl-numerical-stability-conditioning-summation-order"></a>

```python
x = np.full(10_000_000, 0.1, dtype=np.float32)
exact = len(x) * float(x[0])                  # x[0] = 0.100000001490...
s = np.concatenate([x, np.zeros(2**24 - len(x), np.float32)])  # pad to 2^24
while len(s) > 1:                             # pairwise: add neighbors, halve
    s = s[0::2] + s[1::2]
print(f'in order (cumsum): {np.cumsum(x)[-1]:16.4f}')
print(f'pairwise         : {s[0]:16.4f}')
print(f'exact            : {exact:16.4f}')
```

The left-to-right sum finishes at $1{,}087{,}937$—almost 9% too high, though
still inside its bound $(n-1)u\sum_i|x_i|\approx6\times10^5$. Pairwise
summation lands at $1{,}000{,}000$, within $0.015$ of the exact sum and well
inside its bound $u\log_2 n\sum_i|x_i|\approx1.4$.

The culprit behind the left-to-right drift is the same grid effect that
erased small weight updates: each addend is rounded to the spacing of the
current running sum. Once the sum crosses $2^{19}=524{,}288$, fp32 numbers
sit $1/16$ apart, so $0.1$ equals $1.6$ gaps and every addition rounds up to
two gaps, $0.125$—25% too large. Above $2^{20}$ the spacing doubles to $1/8$,
and each addend again rounds to $0.125$; earlier, between $2^{17}$ and
$2^{19}$, it rounded down to $0.09375$. Because floating-point addition is
not associative, a parallel reduction across GPU threads need not produce the
exact same bits from one device or run to another. Fortunately, Welford's
recursion also supports pairwise reduction: the merge rule in Exercise
[Merging running moments](#ex_mdl-numerical-stability-conditioning-pairwise-merge) combines
statistics from two partial sums, which is how running moments are merged
across devices in distributed training.

### Conditioning <a id="subsec_mdl-conditioning-revisited" name="subsec_mdl-conditioning-revisited"></a>

The condition number of a matrix and the filter factors of ridge regression
are developed in [Section 33.5](30_chapter_mdl-linear-algebra.md#sec_mdl-svd-low-rank). New here are forward and
backward error, a formula that measures the backward error, and the price in
digits of the normal equations.

#### Two Nearly Parallel Lines <a id="subsec_mdl-two-lines" name="subsec_mdl-two-lines"></a>

So far the answer of a computation was a number. For a linear system it is a
vector, and [The Condition Number](30_chapter_mdl-linear-algebra.md#subsec_mdl-condition-number) showed on the system

$$
x_1+x_2=2, \qquad x_1+1.0001\,x_2=2.0001 ,
$$

how fragile such an answer can be. The solution is $(1,1)$, and raising the
second right-hand side by $10^{-4}$, a relative change of $3.5\times10^{-5}$
in the data, moves it to $(0,2)$. Each equation is a line in the plane, and
the solution is where the lines cross. These two lines have slopes $-1$ and
$-0.9999$ and meet at an angle of $0.003^\circ$, so shifting one of them
slightly slides the crossing far along the other
([Figure: A linear system is sensitive when its lines are nearly parallel](#fig_mdl-opt-two-lines)).

![A linear system is sensitive when its lines are nearly parallel. (a) Two perpendicular lines meet at $(1,1)$; shifting the second by $0.1$ moves the crossing by 5%: amplification $1$, $\kappa=1$. (b) The lines $x_1+x_2=2$ and $x_1+1.1x_2=2.1$ also meet at $(1,1)$, but the same shift moves the crossing to $(0,2)$, a 100% change from a 3.4% change in $\mathbf{b}$: amplification $29$, bounded by $\kappa\approx42$. The text's system, with $1.0001$ in place of $1.1$, has the same geometry at an angle of $0.003^\circ$ and $\kappa\approx4\times10^4$.](img/mdl-opt-two-lines.svg)

<a id="fig_mdl-opt-two-lines" name="fig_mdl-opt-two-lines"></a>

Let us read the same numbers in the other direction. Suppose a solver returned
$\hat{\mathbf x}=(0,2)$ for the original system. Its **forward error**, the
distance to the true solution, is 100%. Yet $(0,2)$ is the exact solution of a
nearby problem, the one with $b_2$ changed by $10^{-4}$. The smallest such
change of the data is the **backward error**. A solver with a tiny backward
error has solved a nearby problem exactly, and it can still be far from the
answer.

How far is a property of the problem, not of the solver. It is the condition
number of [The Condition Number of a Function](#subsec_mdl-relative-condition-number) once more, now for
the function $\mathbf b\mapsto\mathbf A^{-1}\mathbf b$: the largest factor
by which a relative change of the input can become a relative change of the
output, taken over all right-hand sides and all directions of the change.
For a matrix with singular values $\sigma_1\ge\cdots\ge\sigma_d>0$ that
factor is $\kappa(\mathbf A)=\sigma_1/\sigma_d$
([The Condition Number](30_chapter_mdl-linear-algebra.md#subsec_mdl-condition-number)), and it is about $4\times10^4$ for the two
lines. The shift $(0,10^{-4})$ realizes $2.8\times10^4$ of it, because it is
not along the most amplified direction.

#### Backward and Forward Error <a id="backward-and-forward-error" name="backward-and-forward-error"></a>

For a linear system $\mathbf A\mathbf x=\mathbf b$ and a computed solution
$\hat{\mathbf x}$, the forward error is
$\|\hat{\mathbf x}-\mathbf x\|/\|\mathbf x\|$ and the backward error is the
size of the smallest change of the data that makes $\hat{\mathbf x}$ exact.
An algorithm is **backward stable** if its backward error is of the order of
$u$, so that it returns the exact answer of a problem that differs from the
given one by about one rounding of the data. The SVD and the QR decomposition
are backward stable, and so in practice is the LU decomposition with pivoting
that `np.linalg.solve` uses. The one-pass variance is not: the variance of
any data set is nonnegative, so a negative output is the exact variance of no
data at all.

The definition asks for a minimization over all changes of the data. Luckily,
for changes of the matrix it has a closed form, computable from the residual.

**Proposition (backward error from the residual).** *Let
$\hat{\mathbf x}\ne\mathbf 0$ and $\mathbf r=\mathbf b-\mathbf A\hat{\mathbf x}$.
The smallest $\|\Delta\mathbf A\|_2$ with
$(\mathbf A+\Delta\mathbf A)\hat{\mathbf x}=\mathbf b$ is
$\|\mathbf r\|/\|\hat{\mathbf x}\|$, attained by
$\Delta\mathbf A=\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$.*

**Proof.** Any such $\Delta\mathbf A$ satisfies
$\Delta\mathbf A\hat{\mathbf x}=\mathbf b-\mathbf A\hat{\mathbf x}=\mathbf r$,
so $\|\mathbf r\|\le\|\Delta\mathbf A\|\,\|\hat{\mathbf x}\|$. The rank-one
matrix $\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$ maps
$\hat{\mathbf x}$ to $\mathbf r$, and its norm is
$\|\mathbf r\|\,\|\hat{\mathbf x}\|/\|\hat{\mathbf x}\|^2=\|\mathbf r\|/\|\hat{\mathbf x}\|$.
$\blacksquare$

Relative to the size of $\mathbf A$, the backward error is

$$
\omega=\frac{\|\mathbf b-\mathbf A\hat{\mathbf x}\|}{\|\mathbf A\|\,\|\hat{\mathbf x}\|} .
$$

<p align="right">(35.8.11)</p>

<a id="eq_mdl-opt-residual-backward-error" name="eq_mdl-opt-residual-backward-error"></a>

A small residual certifies a small backward error, whatever the condition of
the problem. For $\hat{\mathbf x}=(0,2)$ in the two-line system,
$\mathbf r=(0,-10^{-4})$ and
$\omega=10^{-4}/(2.00005\cdot2)=2.5\times10^{-5}$. The version that perturbs
$\mathbf b$ as well is due to Rigal and Gaches (see Higham (2002)). In
floating point the residual is itself computed with rounding errors, so
printed values of $\omega$ below about $u$ are noise.

The condition number converts backward error into forward error. This is the
result to remember, and its proof needs only the two norms
$\|\mathbf A\|=\sigma_1$ and $\|\mathbf A^{-1}\|=1/\sigma_d$
([Section 33.5](30_chapter_mdl-linear-algebra.md#sec_mdl-svd-low-rank)).

**Proposition (forward error $\le$ condition number $\times$ backward
error).** *Let $\mathbf{A}$ be invertible, let
$\mathbf{A}\mathbf{x} = \mathbf{b}$, and suppose the computed
$\hat{\mathbf{x}}$ exactly solves a nearby system,
$(\mathbf{A} + \Delta\mathbf{A})\,\hat{\mathbf{x}} = \mathbf{b}$ with
$\|\Delta\mathbf{A}\| \le \omega \|\mathbf{A}\|$. Then*

$$
\frac{\|\hat{\mathbf{x}} - \mathbf{x}\|}{\|\hat{\mathbf{x}}\|}
\;\le\; \kappa(\mathbf{A})\, \omega .
$$

<p align="right">(35.8.12)</p>

<a id="eq_mdl-opt-backward-forward" name="eq_mdl-opt-backward-forward"></a>

**Proof.** Subtracting $\mathbf{A}\mathbf{x} = \mathbf{b}$ from
$(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ gives
$\mathbf{A}(\hat{\mathbf{x}} - \mathbf{x}) = -\Delta\mathbf{A}\,\hat{\mathbf{x}}$,
hence $\hat{\mathbf{x}} - \mathbf{x} = -\mathbf{A}^{-1}\Delta\mathbf{A}\,\hat{\mathbf{x}}$
and

$$
\|\hat{\mathbf{x}} - \mathbf{x}\|
\le \|\mathbf{A}^{-1}\|\, \|\Delta\mathbf{A}\|\, \|\hat{\mathbf{x}}\|
\le \frac{1}{\sigma_d}\, \sigma_1\, \omega\, \|\hat{\mathbf{x}}\|
= \kappa(\mathbf{A})\,\omega\, \|\hat{\mathbf{x}}\| .
\qquad\blacksquare
$$

The error here is measured relative to $\hat{\mathbf x}$, the vector we have.
Relative to the true $\mathbf x$, substituting
$\|\hat{\mathbf x}\|\le\|\mathbf x\|+\|\hat{\mathbf x}-\mathbf x\|$ and
solving for $\|\hat{\mathbf x}-\mathbf x\|$ gives the bound
$\kappa\omega/(1-\kappa\omega)$ when $\kappa\omega<1$, the same to first
order. On the two-line system, $\kappa\omega=4\times10^4\cdot
2.5\times10^{-5}=1.0$, and the error relative to $\hat{\mathbf x}$ is
$\|(-1,1)\|/\|(0,2)\|=0.71$, inside the bound. For an error in the
right-hand side instead of the matrix, the corresponding bound appears in
[The Condition Number](30_chapter_mdl-linear-algebra.md#subsec_mdl-condition-number).

A backward-stable solver has $\omega\approx u$, and taking $\log_{10}$ of the
bound gives the rule of thumb

$$
\textrm{correct digits in } \hat{\mathbf{x}}
\;\approx\; \textrm{digits carried by the format} \;-\; \log_{10} \kappa(\mathbf{A}).
$$

The rule is a worst case. A matrix with $\kappa=10^3$ can lose three of fp32's
seven digits. The chapter's running example $\tfrac12(x_1^2+1000x_2^2)$ has
that $\kappa$ and loses none: its matrix is diagonal, and each unknown takes
one correctly rounded division.

#### Example: The Hilbert Matrix <a id="example-the-hilbert-matrix" name="example-the-hilbert-matrix"></a>

The **Hilbert matrix** $\mathbf H_{ij}=1/(i+j-1)$, $i,j=1,\ldots,n$, has a
condition number that grows exponentially with $n$: its rows become nearly
parallel in the same way as the two lines above. We solve
$\mathbf H\mathbf x=\mathbf b$ with $\mathbf b=\mathbf H\mathbf 1$, whose
exact solution is $\mathbf 1$, and compare the forward error with the rule of
thumb and with the backward error [Eq. 35.8.11](#eq_mdl-opt-residual-backward-error).
One caveat before we judge the solver. Computing
$\mathbf b=\mathbf H\mathbf 1$ in fp64 rounds every entry of $\mathbf b$, a
change of the data of relative size $u$ before the solver starts. (Rounding
the entries $1/3$, $1/7$, … does no harm here, because $\mathbf b$ is built
from the matrix as stored.) How much does that alone cost? Every fp64
number is a rational number, so the stored system can also be solved without
any rounding, by Gauss–Jordan elimination on `Fraction` entries. The table
reports the error of that exact solve beside the error of `np.linalg.solve`.

<a id="mdl-numerical-stability-conditioning-example-the-hilbert-matrix-1" name="mdl-numerical-stability-conditioning-example-the-hilbert-matrix-1"></a>

```python
def solve_exact(A, b):
    """Gauss-Jordan elimination in exact rational arithmetic."""
    M = [[Fraction(a) for a in row] + [Fraction(c)] for row, c in zip(A, b)]
    n = len(M)
    for j in range(n):              # no pivoting: A is positive definite here
        for i in range(n):
            if i != j:
                r = M[i][j] / M[j][j]
                M[i] = [a - r * c for a, c in zip(M[i], M[j])]
    return np.array([float(M[i][n] / M[i][i]) for i in range(n)])
```

For dimensions $n \in \{4, 6, 8, 10, 12\}$, we now construct the $n \times n$
Hilbert matrix `H` and right-hand side `b = H @ x_true`, comparing the
floating-point solver `np.linalg.solve(H, b)` against `solve_exact(H, b)`
across condition number, forward error, digits retained, and backward error:

<a id="numerical-stability-conditioning-hilbert" name="numerical-stability-conditioning-hilbert"></a>

```python
print(' n     kappa  forward error  digits kept  16 - log10 kappa  backward error'
      '  exact solve error')
for n in [4, 6, 8, 10, 12]:
    i = np.arange(n)
    H = 1.0 / (1.0 + i[:, None] + i[None, :])   # Hilbert matrix
    x_true = np.ones(n)
    b = H @ x_true
    x_hat = np.linalg.solve(H, b)
    kappa = np.linalg.cond(H)
    fwd = np.linalg.norm(x_hat - x_true) / np.linalg.norm(x_true)
    omega = (np.linalg.norm(b - H @ x_hat)
             / (np.linalg.norm(H, 2) * np.linalg.norm(x_hat)))
    exact = np.linalg.norm(solve_exact(H, b) - x_true) / np.linalg.norm(x_true)
    print(f'{n:2d}  {kappa:8.1e}  {fwd:13.1e}  {-np.log10(fwd):11.1f}'
          f'  {16 - np.log10(kappa):16.1f}  {omega:14.1e}  {exact:17.1e}')
```

The digits kept fall from about $13$ at $n=4$ to well under one at $n=12$,
while the backward error stays at or below about $10^{-16}$: each computed
vector solves a system that differs from the stored one in the sixteenth or
seventeenth digit. Is the solver to blame for the lost digits, then? The
last column acquits it. The exact solve of the stored system, which commits
no rounding error at all, misses $\mathbf 1$ by an error of the same order
in every row, about $10^{-7}$, $10^{-4}$ and $10^{-1}$ for $n=8$, $10$ and
$12$. The digits were lost when $\mathbf b$ was stored, before any solver
ran. The rule of
thumb is pessimistic by about one digit (from about half a digit to about
one and a half, depending on the row), because the error is not aligned with
the most amplified direction. At
$n=12$, $\kappa u\approx2$ and the bound no longer constrains anything. The
last decimals vary with the LAPACK build; the trend does not.

#### Conditioning of the Normal Equations <a id="conditioning-of-the-normal-equations" name="conditioning-of-the-normal-equations"></a>

The least-squares problem
$\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2$ with
$\mathbf A\in\mathbb R^{n\times d}$ of full column rank is solved by the
normal equations
$\mathbf{A}^\top\mathbf{A}\mathbf{w}=\mathbf{A}^\top\mathbf{b}$. This is an
algebraically equivalent route through a worse-conditioned matrix
([The Condition Number](30_chapter_mdl-linear-algebra.md#subsec_mdl-condition-number)):

$$
\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2 .
$$

<p align="right">(35.8.13)</p>

<a id="eq_mdl-opt-kappa-squared" name="eq_mdl-opt-kappa-squared"></a>

We have seen this before, in the one-pass variance: the convenient formula
squares the condition number of the problem. By the rule of thumb, the normal
equations can lose about $2\log_{10}\kappa$ digits. A solve by QR
($\mathbf A=\mathbf Q\mathbf R$ with orthonormal $\mathbf Q$ and triangular
$\mathbf R$) or by the SVD works on $\mathbf A$ directly and loses about
$\log_{10}\kappa$, *when the residual $\mathbf b-\mathbf A\mathbf w$ is
small*. With a large residual the least-squares problem itself is more
sensitive: its condition number is about $\kappa+\kappa^2\tan\theta$, where
$\theta$ is the angle between $\mathbf b$ and the column space of $\mathbf A$.
QR and SVD then lose close to $2\log_{10}\kappa$ digits too, but never more
than the problem forces; the normal equations lose that many whatever the
residual.

The chapter's running example is too well conditioned to show the difference:
its design has $\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$, so
$\kappa(\mathbf A)=\sqrt{1000}\approx32$. The cell therefore builds harder
designs, with $\kappa(\mathbf A)=10^3$ and $10^6$, from random orthonormal
factors and a right-hand side in the column space (zero residual). We expect
gaps of three and of six digits:

<a id="numerical-stability-conditioning-normal-equations" name="numerical-stability-conditioning-normal-equations"></a>

```python
rng = np.random.default_rng()
n, d = 100, 10
for kappa in [1e3, 1e6]:
    U, _ = np.linalg.qr(rng.normal(size=(n, d)))    # orthonormal columns
    V, _ = np.linalg.qr(rng.normal(size=(d, d)))
    sigma = np.logspace(0, -np.log10(kappa), d)     # kappa(A) as chosen
    A = U * sigma @ V.T                             # A = U diag(sigma) V^T
    w_true = rng.normal(size=d)
    b = A @ w_true                                  # zero residual
    w_ne = np.linalg.solve(A.T @ A, A.T @ b)        # normal equations
    w_ls = np.linalg.lstsq(A, b, rcond=None)[0]     # SVD-based solve
    digits = [-np.log10(np.linalg.norm(w - w_true) / np.linalg.norm(w_true))
              for w in (w_ne, w_ls)]
    print(f'kappa(A) = {kappa:.0e}: normal equations keep {digits[0]:4.1f} '
          f'digits, lstsq keeps {digits[1]:4.1f}')
```

At $\kappa(\mathbf A)=10^3$ the normal equations keep about $10$ to $12$
digits against about $14$ for `lstsq`, and at $10^6$ about $4$ to $6$
against about $11$ to $13$. The exact digits vary from run to run by a digit
or two; the gaps scatter around $\log_{10}\kappa$, mostly within a digit of
it. This is why `lstsq` and the pseudoinverse of
[The Pseudoinverse and Least Squares](30_chapter_mdl-linear-algebra.md#subsec_mdl-pseudoinverse) work from the SVD and not from
$(\mathbf A^\top\mathbf A)^{-1}\mathbf A^\top$.

#### Ridge Regularization and Conditioning <a id="ridge-regularization-and-conditioning" name="ridge-regularization-and-conditioning"></a>

When $\kappa(\mathbf A)$ itself is large, because features are nearly
collinear or the design is rank deficient, no choice of algorithm helps: the
problem must change. One change keeps the answer. A **preconditioner**
changes variables so that the new problem is better conditioned and its
solution maps back to the original one. Dividing each column of $\mathbf A$
by its norm is an example (Exercise
[Feature scaling as preconditioning](#ex_mdl-numerical-stability-conditioning-feature-scaling)), and the
per-coordinate step sizes of [Section 35.5](#sec_mdl-adaptive-stochastic-methods)
do the same inside an optimizer.

Ridge regularization changes the answer as well. It minimizes
$\tfrac12\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2+\tfrac\lambda2\|\mathbf{w}\|^2$,
whose minimizer is

$$
\mathbf{w}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda \mathbf{I})^{-1} \mathbf{A}^\top \mathbf{b} ,
$$

<p align="right">(35.8.14)</p>

<a id="eq_mdl-opt-ridge-solution" name="eq_mdl-opt-ridge-solution"></a>

the ridge solution of [The Pseudoinverse and Least Squares](30_chapter_mdl-linear-algebra.md#subsec_mdl-pseudoinverse). Let $\sigma_1\ge\cdots\ge\sigma_d\ge0$ be the singular values
of $\mathbf A\in\mathbb R^{n\times d}$, with $\sigma_i=0$ beyond its rank. The
matrix $\mathbf A^\top\mathbf A+\lambda\mathbf I$ has the eigenvectors of
$\mathbf A^\top\mathbf A$ and the eigenvalues
$\sigma_i^2+\lambda\ge\lambda>0$. It is therefore positive definite, hence
invertible even when $\mathbf A$ is rank deficient, and

$$
\kappa(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})
= \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda} .
$$

<p align="right">(35.8.15)</p>

<a id="eq_mdl-opt-ridge-kappa" name="eq_mdl-opt-ridge-kappa"></a>

Whenever $\sigma_1>\sigma_d$ this ratio decreases strictly in $\lambda$ (its
derivative is $(\sigma_d^2-\sigma_1^2)/(\sigma_d^2+\lambda)^2<0$) and tends to
$1$ as $\lambda\to\infty$. Adding $\lambda$ lifts the floor of the spectrum.
While $\lambda\ll\sigma_1^2$ it barely moves the ceiling, so $\kappa$ falls
about in proportion to $1/\lambda$ once $\lambda\gg\sigma_d^2$. The damping
term of second-order optimizers and the jitter added to a kernel matrix in
Gaussian process regression ([Gaussian Processes](39_chapter_gaussian-processes.md#chap_gp)) are this $\lambda\mathbf I$
under other names.

The price is a different minimizer. In the present notation, with
$\mathbf v_i$ the right singular vectors of $\mathbf A$ and
$\mathbf w_0=\mathbf A^+\mathbf b$ the minimum-norm least-squares solution,
the filter factors of [The Pseudoinverse and Least Squares](30_chapter_mdl-linear-algebra.md#subsec_mdl-pseudoinverse) read

$$
\mathbf w_\lambda=\sum_{i=1}^d\frac{\sigma_i^2}{\sigma_i^2+\lambda}\,(\mathbf v_i^\top\mathbf w_0)\,\mathbf v_i .
$$

<p align="right">(35.8.16)</p>

<a id="eq_mdl-opt-filter-factors" name="eq_mdl-opt-filter-factors"></a>

Ridge damps most the directions with small $\sigma_i$, and these are the very
directions in which the unregularized solve amplifies data errors by
$1/\sigma_i$. [Figure: Level sets of the least-squares objective before and after adding the…](#fig_mdl-opt-conditioning-ellipse) shows the effect on
the level sets; each panel is centered on its own minimizer, so the shift of
the minimizer toward the origin is not drawn.

![Level sets of the least-squares objective before and after adding the ridge term $\tfrac\lambda2\|\mathbf{w}\|^2$, drawn for $\kappa=16$ so that both panels stay legible (the running example's $\kappa=1000$ would draw as a line). The penalty lifts every eigenvalue of $\mathbf{A}^\top\mathbf{A}$ by $\lambda$; the semi-axes, proportional to $1/\sqrt{\sigma_i^2+\lambda}$, are long where the curvature is small, and the valley rounds into a bowl. Orange: gradient-descent iterates from the same start at each panel's best fixed step; green arrows: the principal axes, labeled by their curvatures.](img/mdl-opt-conditioning-ellipse.svg)

<a id="fig_mdl-opt-conditioning-ellipse" name="fig_mdl-opt-conditioning-ellipse"></a>

The same $\kappa$ counts the steps of gradient descent on the ridge objective.
At the best fixed step, gradient descent on a quadratic with condition number
$\kappa>1$ contracts the error by $\rho=(\kappa-1)/(\kappa+1)$ per step
([Section 35.1](#sec_mdl-gradient-based-optimization)). Started at the origin, where the error is
$-\mathbf w^\star$, it has relative error
$\|\mathbf w_k-\mathbf w^\star\|/\|\mathbf w^\star\|\le\rho^k$ after $k$
steps, so a tolerance $0<\mathrm{tol}<1$ is met within

$$
k \le \left\lceil\frac{\log(1/\mathrm{tol})}{\log\frac{\kappa+1}{\kappa-1}}\right\rceil
\le \left\lceil\frac\kappa2\,\log\frac1{\mathrm{tol}}\right\rceil
\quad\textrm{steps.}
$$

<p align="right">(35.8.17)</p>

<a id="eq_mdl-opt-gd-iteration-bound" name="eq_mdl-opt-gd-iteration-bound"></a>

The second inequality holds because
$\log\frac{\kappa+1}{\kappa-1}=2\,\mathrm{artanh}(1/\kappa)\ge2/\kappa$. For
six digits it allows $\tfrac12\log10^6=6.9$ steps per unit of $\kappa$; a
run in more than two dimensions can finish sooner (Exercise
[Feature scaling as preconditioning](#ex_mdl-numerical-stability-conditioning-feature-scaling)).

How many steps does a given $\lambda$ save, and what does it cost? We measure
both on the running example. Its objective
$\tfrac12(w_1^2+1000w_2^2)-w_1-1000w_2$ is least squares with
$\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$ and
$\mathbf A^\top\mathbf b=(1,1000)$. Its minimizer is $(1,1)$, so the ridge
minimizer displays the two filter factors directly. The function
`gd_iterations` runs gradient descent at the best fixed step and returns the
step count and the ridge minimizer:

<a id="numerical-stability-conditioning-ridge" name="numerical-stability-conditioning-ridge"></a>

```python
def gd_iterations(AtA, Atb, lam, tol=1e-6):
    """GD steps at step 2/(L+mu) to reach relative error tol on ridge."""
    M = AtA + lam * np.eye(len(Atb))
    w_star = np.linalg.solve(M, Atb)
    mu, L = np.linalg.eigvalsh(M)[[0, -1]]
    eta, w, k = 2 / (L + mu), np.zeros(len(Atb)), 0
    while np.linalg.norm(w - w_star) > tol * np.linalg.norm(w_star):
        w, k = w - eta * (M @ w - Atb), k + 1
    return k, w_star

AtA, Atb = np.diag([1.0, 1000.0]), np.array([1.0, 1000.0])
print('lambda   kappa  steps  steps/kappa  ridge minimizer')
for lam in [0, 1, 10, 100, 1000]:
    kappa = (1000 + lam) / (1 + lam)
    k, w_star = gd_iterations(AtA, Atb, lam)
    print(f'{lam:6d} {kappa:7.1f} {k:6d} {k / kappa:12.2f}  {w_star.round(4)}')
```

The condition number falls from $1000$ to $2$ as $\lambda$ goes from $0$ to
$1000$, and the step count falls with it, from $6{,}908$ to $13$. The ratio of
steps to $\kappa$ stays near $6.9$ (at small $\kappa$ the approximation
$2/\kappa$ is loose, and rounding up to a whole step matters). The last column
shows what the saved steps cost. At $\lambda=1$ the slow direction, with
$\sigma^2=1$, is halved to $0.5$, while the stiff direction, with
$\sigma^2=1000$, moves by $0.1\%$. At $\lambda=1000$ the stiff direction is
halved too. A sweep over $\lambda$ shows $\kappa$ and the step count together:

<a id="mdl-numerical-stability-conditioning-ridge-regularization-and-conditioning-1" name="mdl-numerical-stability-conditioning-ridge-regularization-and-conditioning-1"></a>

```python
lams = np.logspace(-2, 3, 11)
kappas = (1000 + lams) / (1 + lams)
steps = [gd_iterations(AtA, Atb, lam)[0] for lam in lams]
d2l.plot(lams, [kappas, steps], 'lambda', None,
         legend=['kappa', 'GD steps to 1e-6'], xscale='log', yscale='log')
```

On log–log axes the two curves are parallel, a factor of $6.9$ apart, with
slope close to $-1$ while $\lambda$ lies well between the eigenvalues $1$
and $1000$. Ridge thus conditions the linear solve and
gradient descent alike, and it pays for both by shrinking the solution.
[Weight Decay and Norm Constraints](#subsec_mdl-weight-decay-duality) shows that the penalty
$\tfrac\lambda2\|\mathbf w\|^2$ corresponds to a constraint on
$\|\mathbf w\|$, so a $\lambda$ chosen for statistical reasons also sets the
conditioning of the computation.

None of these tools covers error that grows over many steps of an iteration,
such as a gradient through a hundred layers;
[Section 4.4](09_chapter_multilayer-perceptrons.md#sec_numerical_stability) takes that up.

### Summary <a id="summary-8" name="summary-8"></a>

A floating-point format stores numbers with about $p$ bits of relative
precision and a finite exponent range. Every rounding introduces a relative
error of at most $u=2^{-p-1}$, while overflow, underflow, and a lost small
update are absolute effects that the relative model does not show. Softmax and
cross-entropy fail because they pass through values the format cannot hold,
and the one-pass variance because it subtracts nearly equal large numbers;
none of their answers is extreme. The max shift, cross-entropy computed from
logits, and Welford's recursion avoid the detour. The relative condition
number $\kappa_f=|xf'/f|$ separates a bad algorithm from a hard problem: when
it is small and the computed answer is bad, the algorithm is to blame. For a
linear system, $\kappa(\mathbf A)$ bounds the forward error by $\kappa$ times
the backward error, which a residual certifies, so about $\log_{10}\kappa$
digits are lost, and twice that through the normal equations. Ridge adds
$\lambda$ to every squared singular value, which lowers $\kappa$ for the solve
and for gradient descent alike, at the price of shrinking the solution by the
filter factors $\sigma_i^2/(\sigma_i^2+\lambda)$.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. <a id="ex_mdl-numerical-stability-conditioning-loss-scale-window" name="ex_mdl-numerical-stability-conditioning-loss-scale-window"></a>**Loss-scale window.** Loss scaling multiplies the loss by a factor $S$,
   which multiplies every gradient by $S$, and divides the gradients by $S$
   after they have been converted to fp32. In fp16 the smallest normal
   number is $2^{-14} \approx 6.1 \times 10^{-5}$, the smallest subnormal
   number is $2^{-24} \approx 6.0 \times 10^{-8}$ (values below $2^{-25}$
   round to zero), and the largest finite number is $65504$. Suppose that
   the exact nonzero gradient entries of a network have magnitudes between
   $10^{-9}$ and $10^{-1}$, and that the backward pass computes the scaled
   gradients in fp16.
    1. Find all powers of two $S$ for which every scaled gradient is a
       normal fp16 number.
    1. The gradients of a deeper network have magnitudes between
       $10^{-12}$ and $10^{-1}$. Show that no scale keeps all of them
       normal. Take the largest power of two $S$ that avoids overflow. How
       many significant bits does a scaled gradient of magnitude $10^{-12}$
       keep, and what is its relative rounding error?
    1. Dynamic loss scaling ([Loss Scaling for fp16](10_chapter_builders-guide.md#subsec_loss_scaling)) picks the
       largest scale that avoids overflow and thereby sacrifices the
       smallest gradients. Why is that the better end to sacrifice?
    1. How do the answers to the first two sub-items change when the
       gradients are computed in bf16?

1. <a id="ex_mdl-numerical-stability-conditioning-blame" name="ex_mdl-numerical-stability-conditioning-blame"></a>[code] **Blame the problem or the algorithm.** Each expression below is
   evaluated in fp32. For each, compute the relative condition number
   [Eq. 35.8.8](#eq_mdl-opt-kappa-f) of the *function* in the stated regime and the
   cancellation factor [Eq. 35.8.9](#eq_mdl-opt-cancellation-factor) of the
   *formula as written*. Decide whether the problem or the algorithm is to
   blame, and rewrite the formula so that its error matches the problem's.
   Check both forms against fp64.
    1. The root of smaller magnitude of $ax^2 + bx + c = 0$ for $b > 0$ and
       $b^2 \gg 4|ac|$, as a function of $c$, for example $a = c = 1$ and
       $b = 10^4$. (Hint: multiply by the conjugate.)
    1. The function $\log(1 - e^{-x})$ for $x > 0$, which computes
       $\log(1 - q)$ from $\log q = -x$, at
       $x \in \{10^{-6}, 10^{-3}, 1, 20\}$. Find one formulation that is
       accurate for small $x$ and one that is accurate for large $x$, and
       choose a switching point.
    1. The binary cross-entropy of a logit $t$ with label $1$,
       $\log(1+e^{-t})$, at $t\in\{-800,-50,0,50\}$. At which of these
       does the formula as written overflow, and at which does it return
       $0$? Show that $\max(-t,0)+\mathrm{log1p}(e^{-|t|})$ equals it,
       never overflows, and loses no digits. Which part of the log-sum-exp
       sandwich is it?
    1. $\sqrt{x+1}-\sqrt x$ at $x=10^8$.

    *Part 2 is adapted from Martin Mächler, [Accurately Computing log(1 − exp(−|a|))](https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf), Section 2.*

1. [code] **Normal equations in floating point.** The normal equations
   square the condition number [Eq. 35.8.13](#eq_mdl-opt-kappa-squared).
    1. For $\tau > 0$, the $(m + 1) \times m$ matrix $\mathbf{A}$ of
       Lauchli (1961) has a first row of ones and $\tau\mathbf{I}$
       below it. Compute $\mathbf{A}^\top\mathbf{A}$, the singular values
       of $\mathbf{A}$, and $\kappa(\mathbf{A})$. Show that for
       $\tau = 10^{-8}$ the matrix $\mathbf{A}^\top\mathbf{A}$ rounds to
       a singular matrix in fp64. How many correct digits does the rule
       of thumb of [Conditioning](#subsec_mdl-conditioning-revisited) predict for
       a QR-based least-squares solve with this $\mathbf{A}$ when
       $\mathbf b$ lies in the range of $\mathbf A$? What changes in the
       prediction when the residual is large?
    1. Modify the `#numerical-stability-conditioning-normal-equations` cell
       to sweep $\kappa(\mathbf{A}) = 10^k$ for $k = 2, \ldots, 10$. Plot
       the correct digits of the normal equations and of `lstsq` against
       $k$, together with the two rule-of-thumb lines $16-2k$ and $16-k$.
       At which $k$ does the rule predict that the normal equations keep no
       correct digit, and what do you observe there?

1. <a id="ex_mdl-numerical-stability-conditioning-feature-scaling" name="ex_mdl-numerical-stability-conditioning-feature-scaling"></a>[code] **Feature scaling as preconditioning.** Features measured in
   different units give the columns of a design matrix very different
   norms. Let $\mathbf{X}$ be a $200 \times 5$ matrix with standard normal
   entries, let $\mathbf{A} = \mathbf{X}\,\mathrm{diag}(1, 3, 10, 30, 100)$,
   and let $\mathbf{b} = \mathbf{A}\mathbf{w}^\star$ for a random
   $\mathbf{w}^\star$.
    1. Apply `gd_iterations` of the `#numerical-stability-conditioning-ridge`
       cell, which takes $\mathbf A^\top\mathbf A$ and $\mathbf A^\top\mathbf b$,
       to this design at $\lambda = 0$. Compute
       $\kappa(\mathbf{A}^\top\mathbf{A})$ and compare the step count with
       the bound [Eq. 35.8.17](#eq_mdl-opt-gd-iteration-bound). Explain the
       shortfall through the components of the start's error along the two
       extreme eigenvectors of $\mathbf A^\top\mathbf A$.
    1. Divide every column of $\mathbf{A}$ by its norm and repeat the
       measurement. How does the minimizer of the rescaled problem map back
       to $\mathbf{w}^\star$?
    1. Part 2 of Exercise
       [Reparametrization and preconditioning](#ex_mdl-gradient-based-optimization-newton-show-that-any) of
       [Section 35.2](#sec_mdl-curvature-methods) writes gradient descent
       in new coordinates $\mathbf{u}$ with $\mathbf{w} = \mathbf T\mathbf{u}$
       as gradient descent on the original problem preconditioned by a
       positive definite matrix $\mathbf P$, with update
       $\mathbf{w} \leftarrow \mathbf{w} - \eta\,\mathbf{P}^{-1}\nabla f(\mathbf{w})$.
       Which $\mathbf T$ and which $\mathbf P$ correspond to column
       scaling? How is $\mathbf P$ related to the diagonal of
       $\mathbf{A}^\top\mathbf{A}$?

1. <a id="ex_mdl-numerical-stability-conditioning-stochastic-rounding" name="ex_mdl-numerical-stability-conditioning-stochastic-rounding"></a>[code] **Stochastic rounding.** ● Stochastic rounding
   (Gupta et al., 2015) rounds a real number $x$
   between adjacent representable values $x_- < x_+$ to $x_+$ with
   probability $q = (x - x_-)/(x_+ - x_-)$ and to $x_-$ otherwise.
    1. Show that the rounded value has expectation $x$ and variance
       $q(1 - q)\Delta^2 \le \Delta^2/4$, where $\Delta = x_+ - x_-$.
    1. A bf16 weight starts at $w = 1$ and receives $K = 1000$ updates
       of $-10^{-4}$, each followed by stochastic rounding. The weight stays
       in $[0.5, 1]$, where the bf16 spacing is $\Delta = 2^{-8}$. Show
       that the rounding errors of different steps are uncorrelated, and
       predict the mean and the standard deviation of the final weight.
       Which final weight does round-to-nearest produce?
    1. For a positive fp32 number, adding a uniformly random integer
       from $\{0, \ldots, 2^{16} - 1\}$ to its bit pattern and then clearing
       the lower 16 bits rounds it stochastically to bf16. Explain why.
       Implement this rounding next to the `to_bf16` function of
       [Floating-Point Arithmetic](#subsec_mdl-floating-point) and check the predictions of the
       previous sub-item with 1000 independent runs. Compare with an fp32
       master copy that receives the same updates.

1. <a id="ex_mdl-numerical-stability-conditioning-exact-subtraction" name="ex_mdl-numerical-stability-conditioning-exact-subtraction"></a>**Exact subtraction.** ● Subtraction can be exact and still return an
   inaccurate difference.
    1. Show that the bound [Eq. 35.8.9](#eq_mdl-opt-cancellation-factor) is
       attained for suitable $\delta_a$ and $\delta_b$ with
       $|\delta_a|,|\delta_b|\le u$.
    1. Prove Sterbenz's lemma (Sterbenz, 1974): if $a$ and $b$ are
       floating-point numbers in the format
       [Eq. 35.8.1](#eq_mdl-opt-float-format) with $b/2 \le a \le 2b$, then
       $a - b$ is a floating-point number, so the computed difference is
       exact. Assume that the format includes subnormal numbers.
    1. In the `#numerical-stability-conditioning-log1p` cell, the fp32
       difference $a - b$ misses the true value $3.0 \times 10^{-7}$ by
       about 20 percent. Use Sterbenz's lemma and the printed number of
       ulps to verify that the subtraction was exact, compute the relative
       errors of the stored $a$ and $b$, and check that the bound of the
       first sub-item covers the error.

1. <a id="ex_mdl-numerical-stability-conditioning-pairwise-merge" name="ex_mdl-numerical-stability-conditioning-pairwise-merge"></a>[code] **Merging running moments.** ● Data-parallel training computes
   statistics on shards and combines them. Let shard $A$ hold $k_A$ values
   with mean $m_A$ and centered sum of squares $M_A$, and let shard $B$
   hold $k_B$ values with $m_B$ and $M_B$.
    1. Derive exact formulas for the mean $m$ and the centered sum of
       squares $M$ of the union of the two shards in terms of $k_A$, $m_A$,
       $M_A$, $k_B$, $m_B$, and $M_B$.
    1. Show that the case $k_B = 1$ is Welford's
       recursion [Eq. 35.8.10](#eq_mdl-opt-welford).
    1. Split the $10^5$ samples of the
       `#numerical-stability-conditioning-welford` cell into $2^j$ shards
       of nearly equal size (`np.array_split`) for $j \in \{1, 4, 8\}$.
       Compute each shard's statistics with
       Welford's recursion, merge them pairwise in a binary tree, and
       compare the variance with the two-pass reference. Merge the shards a
       second time by adding their sums $\sum_i x_i$ and $\sum_i x_i^2$ and
       applying the one-pass formula. Explain the difference.

1. <a id="ex_mdl-numerical-stability-conditioning-summation-error-growth" name="ex_mdl-numerical-stability-conditioning-summation-error-growth"></a>[code] **Summation error growth.** ● Let $S_n = \sum_{i=1}^n x_i$ and
   let $\hat S_n$ be its computed value. In-order summation has the
   worst-case bound $|\hat S_n - S_n| \le (n - 1)\,u \sum_i |x_i| + O(u^2)$.
    1. For $n = 2^k$, recursive pairwise summation splits the terms into
       two halves, sums each half recursively, and adds the two results.
       Prove that it satisfies
       $|\hat S_n - S_n| \le u \log_2(n) \sum_i |x_i| + O(u^2)$.
    1. For $n \in \{2^4, 2^8, 2^{12}, 2^{16}, 2^{20}\}$ uniform random
       numbers in $[0, 1)$ stored as fp32, measure the relative errors of
       in-order summation (`np.cumsum(x)[-1]`), of `np.sum` (a blocked
       pairwise summation), and of Kahan's compensated summation
       (Kahan, 1965) against a float64 reference. Kahan's method keeps
       a correction $c$: after each addition $t = s + y$ it sets
       $c = (t - s) - y$ and subtracts $c$ from the next term. Plot the
       three errors against $n$ together with the two bounds.
    1. How does the measured error of in-order summation grow with $n$
       compared with its worst-case bound, and why? Why is the text's sum
       of $10^7$ copies of $0.1$ so much closer to the worst case?
    1. What limits the error of the two accurate methods at large $n$?

    *Adapted from Steven G. Johnson, [MIT 18.335 Introduction to Numerical Methods, Problem Set 1](https://ocw.mit.edu/courses/18-335j-introduction-to-numerical-methods-spring-2019/6e6730885b20bd046cbde805d15a4835_MIT18_335JS19_pset1.pdf), Problem 4.*

1. [code] **Mixed-precision iterative refinement.** ●● Mixed-precision
   training does the bulk of its arithmetic in low precision and keeps the
   quantities that accumulate small corrections in high precision. Iterative
   refinement (Moler, 1967; Carson & Higham, 2018) applies the same split
   to $\mathbf{A}\mathbf{x} = \mathbf{b}$: the $O(n^3)$ factorization runs
   in low precision and only $O(n^2)$ residual work runs in high precision.
   Starting from an fp32 solution $\mathbf{x}_0$, it repeats
   $$
   \mathbf{r}_k = \mathbf{b} - \mathbf{A}\mathbf{x}_k, \qquad
   (\mathbf{A} + \Delta\mathbf{A}_k)\,\mathbf{d}_k = \mathbf{r}_k, \qquad
   \mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{d}_k,
   $$
   where the residual and the update are computed in fp64 and the
   correction $\mathbf{d}_k$ comes from an fp32 solve.
    1. Model the fp32 solve as backward stable,
       $\|\Delta\mathbf{A}_k\| \le c\,u_{32}\,\|\mathbf{A}\|$ with
       $u_{32} = 2^{-24}$ and a moderate constant $c$, and neglect the
       fp64 rounding errors. Show that the error
       $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}$ satisfies
       $\mathbf{e}_{k+1} = (\mathbf{A} + \Delta\mathbf{A}_k)^{-1}
       \Delta\mathbf{A}_k\,\mathbf{e}_k$. Derive a contraction factor in
       terms of $c\,\kappa(\mathbf{A})\,u_{32}$, and state when it is below
       $1$.
    1. Implement the iteration for the Hilbert matrices of the
       `#numerical-stability-conditioning-hilbert` cell with
       $n = 3, \ldots, 10$, using `np.linalg.solve` on fp32 copies of
       $\mathbf{H}$ and $\mathbf{r}_k$ for the correction. Record the
       forward error over ten iterations and compare its final value with
       that of an fp64 solve. For which $n$ does refinement reach the
       accuracy of the fp64 solve? For which $n$ does it still converge,
       but too slowly to reach that accuracy within ten iterations? For
       which $n$ does the error grow?
    1. Estimate the measured contraction per iteration for each $n$ and
       compare it with $\kappa(\mathbf{H})\,u_{32}$ and with the spectral
       radius of $\mathbf{I} - \hat{\mathbf{H}}^{-1}\mathbf{H}$, where
       $\hat{\mathbf{H}}$ is the fp32 copy of $\mathbf{H}$ and the
       inverse is applied in fp64. Which perturbation dominates
       $\Delta\mathbf{A}_k$ in this experiment, and how pessimistic is the
       bound of the first sub-item?

[Discussions](https://d2l.discourse.group/t/36832)

## Further Reading <a id="sec_mdl-optimization-further-reading" name="sec_mdl-optimization-further-reading"></a>

This section points beyond the chapter, and its topics are not all equally
urgent. Five of them bear directly on training neural networks, so we place
them first under their respective headings: the edge of stability, iterate
averaging, interpolation, the Fisher matrix, and saddle-point methods. The
remaining topics come from classical optimization and numerical analysis,
followed by general textbooks, courses, and surveys;
[Further Reading](15_chapter_optimization.md#sec_optimization-further-reading) surveys the practical side of
training. Nothing else in the book depends on this section, so feel free to
browse selectively.

### Gradient Methods <a id="gradient-methods" name="gradient-methods"></a>

#### Self-Stabilization at the Edge of Stability <a id="self-stabilization-at-the-edge-of-stability" name="self-stabilization-at-the-edge-of-stability"></a>

When you train a neural network with full-batch gradient descent, something
surprising happens: the sharpness of the loss (its largest Hessian
eigenvalue) climbs up to the stability limit $2/\eta$ and then hovers right
around it rather than diverging (Cohen et al., 2021). The quadratic
model in [The Edge of Stability](#subsec_mdl-edge-of-stability) explains the first half of
this behavior, showing why the top eigenmode grows as soon as the sharpness
crosses $2/\eta$, yet a purely quadratic model predicts unbounded divergence
and cannot explain what pulls the sharpness back down.
Damian et al. (2023) resolve the puzzle by keeping just one more
term in the Taylor expansion: the cubic term along the top eigenvector. Once
oscillations build along that direction, this cubic coupling pushes the
iterate against the gradient of the sharpness itself. That lowers the
sharpness back below $2/\eta$, letting the oscillation die down until the
cycle repeats. Without the cubic term, the oscillation would simply grow
unchecked.

#### Optimal Polynomials and Conjugate Gradients <a id="optimal-polynomials-and-conjugate-gradients" name="optimal-polynomials-and-conjugate-gradients"></a>

Consider minimizing a quadratic $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$
whose eigenvalues lie in $[\mu, L]$ and whose minimizer is $\mathbf{0}$. Any
first-order method whose $k$-th step stays inside the span of the gradients
seen so far produces an iterate of the form
$\mathbf{x}_k = p_k(\mathbf{A})\mathbf{x}_0$, where $p_k$ is a polynomial of
degree at most $k$ satisfying $p_k(0) = 1$. Viewed this way, designing a fast
gradient method on quadratics is equivalent to choosing a polynomial that is
as small as possible across the interval $[\mu, L]$. The polynomial that
achieves the smallest maximum over the whole interval is a scaled Chebyshev
polynomial, whose peak value is $2\rho^k/(1 + \rho^{2k}) \approx 2\rho^k$,
with the exact same contraction factor
$\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ that appeared for heavy ball
([Momentum and Acceleration](#subsec_mdl-momentum-acceleration)). When the dimension $d$ is
large compared with $k$, the eigenvalues can spread across the entire
interval, so no method in this family can beat that worst-case rate. The
conjugate gradient method does even better in practice: at every step it
automatically finds the polynomial that minimizes $f$ for the *actual*
matrix $\mathbf{A}$ and starting point $\mathbf{x}_0$, without ever needing
to know $\mu$ or $L$, and in exact arithmetic it terminates after at most
$d$ steps. Nocedal & Wright (2006) (ch. 5) derive both the standard
method and its preconditioned variant.

#### Rates Certified by Semidefinite Programs <a id="rates-certified-by-semidefinite-programs" name="rates-certified-by-semidefinite-programs"></a>

Proving tight convergence rates by hand is famously delicate. Our hand proof
in [Convergence Rates](#subsec_mdl-convergence-rates) yielded a per-step contraction
factor of $1 - \mu/L$, whereas the section quoted the exact factor
$(1 - \mu/L)^2$, which cuts the required step count in half. That tighter
bound comes from a technique called *performance estimation*. Instead of
searching for a clever algebraic trick by hand, Drori & Teboulle (2014)
cast the worst-case performance of an algorithm over all $L$-smooth convex
functions as an optimization problem over the Gram matrix (the table of all
pairwise inner products) of its iterates and gradients. Bounding that
problem leads to a small semidefinite program, whose dual solution
literally produces a human-checkable proof.
Taylor et al. (2018) obtain the squared factor in just
this way. Taking a control-theoretic perspective,
Lessard et al. (2016) view the gradient as an unknown
nonlinearity inside a linear dynamical system constrained only by $\mu$ and
$L$, certifying convergence rates with a semidefinite program whose size
stays fixed regardless of the number of steps. Remarkably, the same
machinery also uncovers counterexamples: it is how they discovered the
function on which the heavy-ball method fails to converge
([Momentum and Acceleration](#subsec_mdl-momentum-acceleration)).

### Stochastic and Adaptive Methods <a id="stochastic-and-adaptive-methods" name="stochastic-and-adaptive-methods"></a>

#### Averaging with a Constant Step <a id="averaging-with-a-constant-step" name="averaging-with-a-constant-step"></a>

As we saw in [Minibatch Gradients](#subsec_mdl-stochastic-gradients), constant-step SGD
settles into a noise floor proportional to the step size $\eta$. Shrinking
$\eta$ over time eliminates that floor, but it also slows down late progress
and makes the schedule sensitive to tuning. Averaging the iterates offers a
cleaner way out: the individual iterates keep bouncing around the minimum,
while their running average cancels the zero-mean noise.
Polyak & Juditsky (1992) show that averaging iterates obtained with
step sizes decaying more slowly than $1/k$ achieves the asymptotically
optimal covariance. For least squares, Bach & Moulines (2013) go one
step further and show that a *constant* step size is already enough: the
averaged iterate reaches an error of order $1/n$ after $n$ examples, even
without strong convexity.

#### Interpolation <a id="interpolation" name="interpolation"></a>

Classical stochastic optimization assumes that individual training examples
pull the parameters in conflicting directions at the optimum, creating an
unavoidable noise floor. Modern overparameterized neural networks often
operate in a very different regime: when a model fits every training example
exactly, every per-example gradient vanishes at the minimizer. The noise
floor then disappears, and on a strongly convex loss constant-step SGD
converges linearly without any variance reduction
([Variance Reduction](#sec_mdl-variance-reduction)). Ma et al. (2018)
analyze this interpolation regime for least squares and identify the
critical batch size beyond which larger minibatches stop speeding up
training; intriguingly, that threshold is governed by the ratio of
per-example curvature to full-batch curvature rather than by gradient noise.
Under a related *strong growth condition*, where the gradient variance
shrinks in proportion to the squared norm of the full gradient, SGD can even
be accelerated to match momentum rates (Vaswani et al., 2019).

#### The Fisher and the Gauss–Newton Matrix <a id="the-fisher-and-the-gaussnewton-matrix" name="the-fisher-and-the-gaussnewton-matrix"></a>

Second-order approximations such as K-FAC
([Structured Preconditioners](#subsec_mdl-preconditioning-ladder)) aim to approximate the Fisher
information matrix
$\mathbf{F} = \mathbb{E}[\nabla\log p\,\nabla\log p^\top]$, where the
expectation draws labels from the model's own predictive distribution
(Amari, 1998; Martens & Grosse, 2015). For standard losses like softmax
cross-entropy and squared error, $\mathbf{F}$ coincides with the
Gauss–Newton matrix $\mathbf{J}^\top\mathbf{H}_{\mathrm{out}}\mathbf{J}$,
where $\mathbf{H}_{\mathrm{out}}$ is the Hessian of the loss with respect to
the network's output. More generally, this identity holds whenever the
network output parameterizes the natural parameter of an exponential-family
likelihood ([Section 36.4](33_chapter_mdl-probability-statistics.md#sec_mdl-exponential-family)). A common pitfall in
practice is substituting the *empirical* Fisher, which averages the same
outer product over the ground-truth dataset labels instead of sampling from
the model. It is cheaper to compute and is often labeled "Fisher" in
codebases, yet in general it equals neither the true Fisher nor the
Gauss–Newton matrix (Martens, 2020).

#### Mirror Descent <a id="mirror-descent" name="mirror-descent"></a>

In the metric view of AdaGrad ([Per-Coordinate Step Sizes](#subsec_mdl-per-coordinate)), step
lengths are measured in a quadratic Euclidean norm. That geometry fits
unconstrained spaces like $\mathbb{R}^d$, where all directions look alike,
but it is awkward on the probability simplex, where coordinates must stay
nonnegative and sum to one and multiplicative updates are far more natural.
Mirror descent adapts the geometry of gradient descent by replacing the
squared distance $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ in the proximal
form of the gradient step with a Bregman divergence
$D_\phi(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x}) - \phi(\mathbf{y}) - \nabla\phi(\mathbf{y})^\top(\mathbf{x} - \mathbf{y})$
(Nemirovski & Yudin, 1983; Beck & Teboulle, 2003). Choosing $\phi$ to be the
negative entropy turns the update into the exponentiated gradient rule
$x_i \leftarrow x_i e^{-\eta g_i} / \sum_j x_j e^{-\eta g_j}$. When
gradients are bounded coordinatewise, this choice improves the regret
defined in [Per-Coordinate Step Sizes](#subsec_mdl-per-coordinate) on the $d$-dimensional
simplex from the $\sqrt{d}$ scaling of projected gradient descent to a much
gentler $\sqrt{\log d}$.

### Constraints and Duality <a id="constraints-and-duality" name="constraints-and-duality"></a>

#### Saddle-Point Methods <a id="saddle-point-methods" name="saddle-point-methods"></a>

The saddle points we met in Lagrangian duality
([Strong Duality](#subsec_mdl-strong-duality)) also arise directly as the equilibria
of two-player games, including GAN training ([Section 16.1](22_chapter_generative-adversarial-networks.md#sec_basic_gan)).
Unfortunately, the naive strategy of simultaneous gradient descent on one
player and gradient ascent on the other behaves badly: on the simple
bilinear game $xy$, it spirals outward from the saddle point for every
positive step size (exercise
[Gradient descent--ascent](#ex_mdl-lagrangian-duality-descent-ascent)). The extragradient method
breaks this spiral by peeking ahead: it takes a trial step, evaluates the
gradient at that lookahead point, and applies that gradient from the
original iterate. On convex–concave problems with Lipschitz gradients, its
averaged iterates converge at the rate $O(1/k)$ (Nemirovski, 2004).
Optimistic methods achieve a similar stabilizing effect at half the gradient
cost by reusing the previous step's gradient as a cheap proxy for the trial
gradient, an idea that Daskalakis et al. (2018) apply
successfully to stabilize GAN training.

#### Problem Classes and Interior-Point Methods <a id="problem-classes-and-interior-point-methods" name="problem-classes-and-interior-point-methods"></a>

The dual problems we solved by hand in [Worked Examples](#subsec_mdl-worked-duals) are
quadratic programs, which sit inside a standard nested hierarchy of convex
optimization classes: linear programs, quadratic programs, second-order cone
programs, and semidefinite programs. Modern interior-point methods solve all
of these classes to high accuracy in polynomial time. Rather than handling
the inequalities $g_i(\mathbf{x}) \le 0$ directly, they add a smooth
logarithmic barrier $-\tfrac1s\sum_i \log(-g_i(\mathbf{x}))$ to the
objective and track the unconstrained minimizers as $s$ grows, tracing out
the *central path* toward the boundary. At each point along this path, the
quantities $-1/(s\,g_i(\mathbf{x}))$ automatically form dual-feasible
multipliers, certifying a duality gap of $m/s$ for $m$ constraints. This
gives an automated version of the optimality certificates we built by hand in
[Section 35.7](#sec_mdl-lagrangian-duality)
(Boyd & Vandenberghe, 2004; Nesterov, 2018).

#### Operator Splitting and ADMM <a id="operator-splitting-and-admm" name="operator-splitting-and-admm"></a>

The proximal gradient steps of [Soft-Thresholding and the Proximal Operator](#subsec_mdl-proximal-operators)
handle a smooth loss plus a single simple nonsmooth penalty. Many structured
problems instead have the composite form
$\min_{\mathbf{x}} f(\mathbf{x}) + h(\mathbf{A}\mathbf{x})$, where both
terms are convex and possibly nonsmooth; its Fenchel dual is
$\max_{\mathbf{y}} -f^*(-\mathbf{A}^\top\mathbf{y}) - h^*(\mathbf{y})$
(Rockafellar, 1970). To decouple the two terms so each can be handled
separately, we introduce an auxiliary variable $\mathbf{z} = \mathbf{A}\mathbf{x}$
and add a quadratic penalty $\tfrac{\tau}{2}\|\mathbf{A}\mathbf{x} - \mathbf{z}\|^2$
to the Lagrangian. Minimizing alternately over $\mathbf{x}$, then over
$\mathbf{z}$ (which reduces to a proximal step on $h$), and finally taking a
dual ascent step on $\mathbf{y}$ gives the alternating direction method of
multipliers (ADMM), which converges for every $\tau > 0$.
Boyd et al. (2011) show how this splitting naturally
distributes large optimization problems across machines, and
Parikh & Boyd (2014) provide a handy catalog of closed-form proximal
operators for common regularizers and constraints.

#### The Frank–Wolfe Method <a id="the-frankwolfe-method" name="the-frankwolfe-method"></a>

Projected gradient descent requires projecting onto the constraint set at
every iteration. That is effortless for a box or an $\ell_2$ ball, but on a
nuclear-norm ball (matrices whose singular values sum to at most a given
bound) a single projection costs a full SVD. The Frank–Wolfe method
(Frank & Wolfe, 1956) avoids projection altogether by minimizing a linear
approximation of the objective over the constraint set instead: it finds
$\mathbf{s}_k = \operatorname{argmin}_{\mathbf{s} \in C} \nabla f(\mathbf{x}_k)^\top\mathbf{s}$
and takes a convex combination
$\mathbf{x}_{k+1} = (1 - \gamma_k)\mathbf{x}_k + \gamma_k\mathbf{s}_k$
with step size $\gamma_k = 2/(k + 2)$. On the nuclear-norm ball this linear
subproblem needs only the top singular vector pair of the gradient, and on
the probability simplex it reduces to finding the single smallest
coordinate. The method converges at rate $O(LD^2/k)$ on a set of diameter
$D$, and as a bonus the quantity
$\nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{s}_k)$ provides an
upper bound on $f(\mathbf{x}_k) - f^\star$ at every step with no extra
computation (Jaggi, 2013).

### Floating Point <a id="floating-point" name="floating-point"></a>

#### Probabilistic Rounding-Error Analysis <a id="probabilistic-rounding-error-analysis" name="probabilistic-rounding-error-analysis"></a>

The worst-case summation bounds in
[Catastrophic Cancellation](#subsec_mdl-catastrophic-cancellation) grow linearly as $nu$ when
$n$ terms are added in sequence, yet measured rounding errors in practice
are usually much smaller. The reason is that worst-case analysis assumes
every single rounding error pushes in the same adversarial direction.
Higham & Mary (2019) instead model the individual rounding errors as
independent, zero-mean random variables and prove bounds of order
$\sqrt{n}\,u$ that hold with high probability, matching the random-walk
cancellation typically seen in experiments. Just as importantly, their
analysis clarifies when the optimistic $\sqrt{n}\,u$ behavior breaks down:
whenever the rounding errors are strongly correlated, as in that
subsection's sum of $10^7$ copies of $0.1$, where long stretches of
additions all round in the same direction.

#### Growth Factors and Iterative Refinement <a id="growth-factors-and-iterative-refinement" name="growth-factors-and-iterative-refinement"></a>

In [Conditioning](#subsec_mdl-conditioning-revisited), we noted that LU
factorization with partial pivoting is backward stable in practice. Strictly
speaking, its backward error is bounded by a low-degree polynomial in $n$
times $\rho_n u$, where the *growth factor* $\rho_n$ measures the ratio of
the largest intermediate entry created during elimination to the largest
entry of $\mathbf{A}$. In the worst case, Wilkinson's famous pathological
matrix drives $\rho_n$ all the way to $2^{n-1}$. Yet for almost every matrix
encountered in real computations $\rho_n$ remains modest, and if you need an
ironclad guarantee, QR factorization eliminates exponential growth
altogether at roughly twice the arithmetic cost
(Higham, 2002; Trefethen & Bau, 1997). To recover high accuracy without
paying for double precision everywhere, mixed-precision iterative refinement
factors $\mathbf{A}$ cheaply in fp32, evaluates the residual in fp64, and
solves for a correction using the low-precision factors; the final exercise
of [Section 35.8](#sec_mdl-numerical-stability-conditioning) determines just how
ill conditioned $\mathbf{A}$ can get before this basic loop stalls. Using
the low-precision factors instead as a preconditioner inside GMRES, an
iterative solver for general linear systems, pushes mixed-precision
refinement to far more severely conditioned matrices
(Carson & Higham, 2018).

### General Optimization Resources <a id="general-optimization-resources" name="general-optimization-resources"></a>

**Books**

- [Convex Optimization — Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/): convex sets and functions, duality, and interior-point methods, with a free [PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf); the reference for [Section 35.3](#sec_mdl-convexity), [Section 35.6](#sec_mdl-constrained-optimization-duality), and [Section 35.7](#sec_mdl-lagrangian-duality).
- [Numerical Optimization — Nocedal & Wright (2nd ed., Springer)](https://doi.org/10.1007/978-0-387-40065-5): line search, trust regions, quasi-Newton and conjugate-gradient methods, and constrained optimization, in more depth than [Section 35.1](#sec_mdl-gradient-based-optimization), [Section 35.2](#sec_mdl-curvature-methods), and [Section 35.6](#sec_mdl-constrained-optimization-duality).
- [Lectures on Convex Optimization — Nesterov (2nd ed., Springer)](https://doi.org/10.1007/978-3-319-91578-4): complexity bounds and accelerated first-order methods, with the general proofs that [Section 35.1](#sec_mdl-gradient-based-optimization) and [Section 35.3](#sec_mdl-convexity) cite.
- [Optimization for Data Analysis — Wright & Recht (Cambridge, 2022)](https://www.cambridge.org/core/books/optimization-for-data-analysis/C02C3708905D236AA354D1CE1739A6A2): gradient, accelerated, stochastic, and coordinate methods for data analysis, a companion to [Section 35.1](#sec_mdl-gradient-based-optimization) through [Section 35.5](#sec_mdl-adaptive-stochastic-methods).
- [Accuracy and Stability of Numerical Algorithms — Higham (2nd ed., SIAM)](https://doi.org/10.1137/1.9780898718027): rounding-error analysis, summation, and the conditioning of linear systems and least squares ([Section 35.8](#sec_mdl-numerical-stability-conditioning)).
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/): a free, self-contained chapter on gradient descent, constrained optimization, and convexity.

**Courses and Video Lectures**

- [Stanford EE364a: Convex Optimization I — Boyd](https://web.stanford.edu/class/ee364a/): slides, homework, and software for the Boyd & Vandenberghe text, with [2023 lecture videos](https://www.youtube.com/playlist?list=PLoROMvodv4rMJqxxviPa4AmDClvcbHi6h) ([Section 35.3](#sec_mdl-convexity), [Section 35.7](#sec_mdl-lagrangian-duality)).
- [CMU 10-725: Convex Optimization — Tibshirani](https://www.stat.cmu.edu/~ryantibs/convexopt/): ML-oriented slides and scribed notes on subgradients, proximal and stochastic methods, duality, and ADMM, with [Fall 2016 lecture videos](https://www.youtube.com/playlist?list=PLjbUi5mgii6AVdvImLB9-Hako68p9MpIC) ([Section 35.4](#sec_mdl-stochastic-gradient-methods), [Section 35.6](#sec_mdl-constrained-optimization-duality), [Section 35.7](#sec_mdl-lagrangian-duality)).

**Tutorials, Notes, and Surveys**

- [Why Momentum Really Works — Goh (Distill)](https://distill.pub/2017/momentum/): interactive figures of momentum on convex quadratics ([Momentum and Acceleration](#subsec_mdl-momentum-acceleration)).
- [Optimization Methods for Large-Scale Machine Learning — Bottou, Curtis & Nocedal](https://arxiv.org/abs/1606.04838): the theory of stochastic-gradient methods for large-scale learning ([Section 35.4](#sec_mdl-stochastic-gradient-methods)).
- [An overview of gradient descent optimization algorithms — Ruder](https://www.ruder.io/optimizing-gradient-descent/): momentum, Nesterov acceleration, AdaGrad, RMSProp, and Adam side by side ([Section 35.5](#sec_mdl-adaptive-stochastic-methods)).
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic — Goldberg](https://doi.org/10.1145/103162.103163): the IEEE format, rounding, and cancellation ([Section 35.8](#sec_mdl-numerical-stability-conditioning)).
- [Optimization (Chapter 5), Patterns, Predictions, and Actions — Hardt & Recht](https://mlstory.org/optimization.html): a concise account of optimization in supervised learning ([Section 35.1](#sec_mdl-gradient-based-optimization), [Section 35.4](#sec_mdl-stochastic-gradient-methods)).

[Discussions](https://d2l.discourse.group/t/36861)
