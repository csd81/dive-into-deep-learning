# Calculus and Automatic Differentiation <a id="chap_mdl-calculus" name="chap_mdl-calculus"></a>

## Table of Contents

- [Single Variable Calculus](#sec_mdl-single_variable_calculus)
  - [The Derivative](#the-derivative)
    - [The Difference Quotient](#the-difference-quotient)
    - [The Derivative and the Linear Approximation](#the-derivative-and-the-linear-approximation)
  - [Computing Derivatives](#sec_mdl-derivative_table)
    - [A Table of Common Derivatives](#a-table-of-common-derivatives)
    - [Rules for Combining Derivatives](#rules-for-combining-derivatives)
    - [Inverse Functions](#inverse-functions)
    - [The Softplus, the Sigmoid, and the Logit](#the-softplus-the-sigmoid-and-the-logit)
  - [The Mean Value Theorem](#sec_mdl-mvt)
  - [Gradient Descent in One Variable](#gradient-descent-in-one-variable)
    - [The Gradient-Descent Step](#the-gradient-descent-step)
    - [The Quadratic Case](#the-quadratic-case)
  - [Curvature and Taylor Series](#curvature-and-taylor-series)
    - [The Second Derivative](#the-second-derivative)
    - [The Taylor Polynomial](#subsec_mdl-taylor-series)
    - [The Lagrange Remainder](#the-lagrange-remainder)
    - [The Descent Lemma](#subsec_mdl-descent-lemma)
    - [Newton's Method](#subsec_mdl-newton)
  - [Nondifferentiable Points](#sec_mdl-tangent-fails)
    - [One-Sided Derivatives](#one-sided-derivatives)
    - [Subgradients and Optimality](#subgradients-and-optimality)
    - [Kinks in a Network](#subsec_mdl-nonsmooth-training)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Multivariable Calculus](#sec_mdl-multivariable_calculus)
  - [Partial Derivatives and the Gradient](#partial-derivatives-and-the-gradient)
    - [Partial Derivatives](#partial-derivatives)
    - [Differentiability and the Gradient](#subsec_mdl-gradient)
    - [Directional Derivatives](#directional-derivatives)
  - [The Geometry of Gradients](#the-geometry-of-gradients)
    - [Steepest Descent](#subsec_mdl-steepest-descent)
    - [Gradients and Level Sets](#gradients-and-level-sets)
    - [Tangent Planes](#tangent-planes)
    - [Critical Points](#critical-points)
  - [The Hessian](#the-hessian)
    - [Symmetry of the Hessian](#subsec_mdl-hessian-symmetry)
    - [The Second-Order Taylor Approximation](#subsec_mdl-second-order-taylor)
    - [The Second-Derivative Test](#subsec_mdl-second-derivative-test)
    - [Saddles in High Dimension](#saddles-in-high-dimension)
  - [Constrained Optimization and Lagrange Multipliers](#subsec_mdl-lagrange)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [The Chain Rule on Computational Graphs](#sec_mdl-chain-rule-graphs)
  - [The Chain Rule as a Sum over Paths](#subsec_mdl-chain-rule-paths)
    - [A Graph of Scalars](#a-graph-of-scalars)
    - [Two Paths through One Step](#two-paths-through-one-step)
    - [Edge Derivatives and Total Derivatives](#edge-derivatives-and-total-derivatives)
  - [Backpropagation](#subsec_mdl-backpropagation)
    - [Forward Mode](#forward-mode)
    - [Adjoints and the Backward Pass](#adjoints-and-the-backward-pass)
    - [Backpropagation in a Framework](#backpropagation-in-a-framework)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Matrix Calculus](#sec_mdl-matrix-calculus)
  - [The Jacobian](#subsec_mdl-jacobian)
    - [The Best Linear Approximation](#the-best-linear-approximation)
    - [Gradients, Hessians, and the Shape of a Derivative](#gradients-hessians-and-the-shape-of-a-derivative)
  - [The Chain Rule for Jacobians](#the-chain-rule-for-jacobians)
    - [Composition as a Matrix Product](#composition-as-a-matrix-product)
    - [The Jacobian of a Network](#the-jacobian-of-a-network)
    - [The Order of Multiplication](#the-order-of-multiplication)
  - [Derivatives with Respect to Vectors and Matrices](#subsec_mdl-matrix-identities)
    - [The Differential Method](#subsec_mdl-differential-method)
    - [Backward Rules of a Layer](#subsec_mdl-layer-vjp)
    - [Softmax and Cross-Entropy](#softmax-and-cross-entropy)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Automatic Differentiation](#sec_mdl-matrix-calculus-autodiff)
  - [Forward Mode and Dual Numbers](#subsec_mdl-forward-mode)
    - [Dual Numbers](#dual-numbers)
    - [A Forward-Mode Engine](#a-forward-mode-engine)
    - [Vector Tangents and Jacobian Columns](#vector-tangents-and-jacobian-columns)
  - [Reverse Mode and the Tape](#subsec_mdl-reverse-mode)
    - [Two Orders of One Product](#two-orders-of-one-product)
    - [The Tape](#the-tape)
    - [Parameter Gradients](#subsec_mdl-param-gradients)
    - [Cost of the Two Modes](#subsec_mdl-cost-asymmetry)
    - [Gradient Checkpointing](#subsec_mdl-checkpointing)
  - [Composing Jacobian Products](#subsec_mdl-composing-products)
    - [Jacobian--Vector and Vector--Jacobian Products](#subsec_mdl-jvp-vjp)
    - [Hessian--Vector Products](#subsec_mdl-hvp)
    - [Implicit Differentiation](#subsec_mdl-implicit-diff)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Integral Calculus](#sec_mdl-integral_calculus)
  - [The Definite Integral](#the-definite-integral)
    - [Riemann Sums](#riemann-sums)
    - [Signed Area](#signed-area)
  - [The Fundamental Theorem](#the-fundamental-theorem)
    - [The Theorem](#the-theorem)
    - [Improper Integrals](#subsec_mdl-improper-integrals)
    - [Integration by Parts](#subsec_mdl-integration-by-parts)
    - [Substitution](#substitution)
  - [Multiple Integrals](#multiple-integrals)
    - [Double Integrals and Fubini's Theorem](#double-integrals-and-fubini-s-theorem)
    - [Change of Variables in Many Dimensions](#change-of-variables-in-many-dimensions)
    - [The Gaussian Integral](#the-gaussian-integral)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Expectations and Their Gradients](#sec_mdl-expectation-gradients)
  - [Expectations as Integrals](#subsec_mdl-integration-in-probability)
  - [Differentiation under the Integral Sign](#differentiation-under-the-integral-sign)
    - [The Swap](#the-swap)
    - [The Leibniz Rule](#the-leibniz-rule)
    - [Log-Integral-Exp](#log-integral-exp)
  - [Score-Function and Pathwise Gradients](#subsec_mdl-stochastic-gradient-estimators)
    - [The Score-Function Estimator](#the-score-function-estimator)
    - [The Pathwise Estimator](#the-pathwise-estimator)
    - [The Two Estimators Compared](#the-two-estimators-compared)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Further Reading](#sec_mdl-calculus-further-reading)
  - [Derivatives at Kinks](#derivatives-at-kinks)
    - [Conservative Fields](#conservative-fields)
    - [Subgradient Methods](#subgradient-methods)
  - [Derivatives of Vector and Matrix Maps](#derivatives-of-vector-and-matrix-maps)
    - [The Mean Value Theorem for Vector-Valued Maps](#the-mean-value-theorem-for-vector-valued-maps)
    - [Jacobians of Matrix-Valued Maps](#jacobians-of-matrix-valued-maps)
  - [Automatic Differentiation](#automatic-differentiation)
    - [Optimal Jacobian Accumulation](#optimal-jacobian-accumulation)
    - [Recursive Checkpointing](#recursive-checkpointing)
    - [Taylor Mode](#taylor-mode)
    - [Forward Gradients](#forward-gradients)
  - [Integration](#integration)
    - [The Lebesgue Integral](#the-lebesgue-integral)
    - [Quasi-Monte Carlo](#quasi-monte-carlo)
    - [Gradient Estimators beyond Score and Pathwise](#gradient-estimators-beyond-score-and-pathwise)
  - [Books, Courses, and Tutorials](#books-courses-and-tutorials)

Throughout this book, training a neural network follows the same rhythm:
evaluate a loss, ask the framework for its gradient, and nudge every weight a
small step downhill. We have relied on that loop without pausing to ask two
natural questions about how it works. First, suppose a training run suddenly
diverges after we double the learning rate. The gradient itself is still
correct, yet the step has carried us past the small neighborhood where a local
slope reliably predicts the loss. How far can that linear approximation be
trusted? Second, notice how remarkably cheap the gradient is. Estimating every
slope by perturbing a hundred million weights one at a time would require a
hundred million forward passes, yet a single backward call returns all of them
for roughly the cost of a few forward passes. How is that possible?

Both questions belong to calculus, a subject born in the seventeenth century
when Newton and Leibniz asked how to measure continuous change and how to add
up infinitely many tiny pieces. Their two tools, the derivative and the
integral, turn out to be inverses of each other. In deep learning, the
derivative supplies the best linear model of a loss surface near our current
weights, and aside from the loss value itself, it is the only information an
optimizer ever sees. The integral enters as soon as data or weights are
random: a probability or an expected loss is an area under a curve, and
methods such as policy gradients ([Section 14.7](20_chapter_reinforcement-learning.md#sec_policygradient)) must
differentiate that integral with respect to the very distribution they sample
from.

Earlier in the book, we stated the basic rules of differentiation
([Section 1.4](06_chapter_preliminaries.md#sec_calculus)) and treated automatic differentiation as a ready-made
tool ([Section 1.5](06_chapter_preliminaries.md#sec_autograd)). The main chapters require nothing more, so this
appendix chapter is optional reading for readers who want to see why the
machinery works and where its guarantees come from. Three results do most of
the heavy lifting: the descent lemma, which converts a bound on curvature into
the safe step-size rule quoted in [Section 9.1](15_chapter_optimization.md#sec_gd); the chain rule written as
a product of Jacobians, which becomes far cheaper when multiplied from the
loss backward to give backpropagation ([Section 4.3](09_chapter_multilayer-perceptrons.md#sec_backprop)); and the two
complementary estimators for the gradient of an expectation, which trade
generality against variance.

The chapter unfolds in three parts. We first build linear and quadratic
approximations of a function, in one variable
([Section 34.1](#sec_mdl-single_variable_calculus)) and then in many
([Section 34.2](#sec_mdl-multivariable_calculus)), so we can bound safe step sizes
and tell a minimum from a saddle point. Next, we follow the chain rule from a
sum over paths in a computation graph ([Section 34.3](#sec_mdl-chain-rule-graphs)) to
products of layer Jacobians ([Section 34.4](#sec_mdl-matrix-calculus)), and finally
to the algorithms that multiply them automatically
([Section 34.5](#sec_mdl-matrix-calculus-autodiff)). The closing part introduces
integration ([Section 34.6](#sec_mdl-integral_calculus)) and brings sampling and
differentiation together to estimate gradients of expectations
([Section 34.7](#sec_mdl-expectation-gradients)).

If you are already comfortable with introductory calculus, feel free to skim
the warm-up pages that open several sections. We omit vector calculus beyond
the gradient (such as divergence and Stokes' theorem) as well as measure
theory; for differential equations, see [Chapter 38](35_chapter_mdl-dynamics.md#chap_mdl-dynamics).

## Single Variable Calculus <a id="sec_mdl-single_variable_calculus" name="sec_mdl-single_variable_calculus"></a>

Every model in the Basics part was trained by gradient descent. At each step,
the optimizer evaluates the loss and its slope at the current weights, nudges
the weights a little downhill, and repeats. Because it never inspects the loss
anywhere else, every step rests on a local prediction: the slope at the current
point is assumed to describe the loss a short distance away. How accurate is
that prediction, and how large a step can it safely support?

A single weight already shows what the answer looks like. Consider one training
example, one scalar weight $w$, and the logistic loss
$\ell(w)=\log(1+e^{-w})$. At $w=0$, the loss is $0.693147$ and its slope is
$-\tfrac12$. If we move the weight to $w=0.1$, a straight line through $w=0$
with that slope predicts a loss of $0.693147-0.05=0.643147$. The actual loss is
$0.644397$, so the linear prediction is off by only $0.00125$. Remarkably, that
small gap has a simple structure: to the digits shown, it equals
$\tfrac12\cdot\tfrac14\cdot0.1^2$, where the factor $\tfrac14$ measures how
sharply the graph of $\ell$ bends at $w=0$. The slope makes the prediction, and
the bend tells us how quickly that prediction drifts off as the step grows. We
will derive both constants shortly, once we have the rules of differentiation
in hand.

This section develops the local straight-line model from the first derivative
and extends it, using the second derivative, to a parabola that also captures
the bend. Three results anchor the development: the Mean Value Theorem, which
connects slopes at points to changes over intervals; the Lagrange remainder,
which bounds the error of both the line and the parabola; and the descent
lemma, which turns a bound on curvature into a guaranteed safe step size for
gradient descent. We also meet Newton's method and the corner of
$\mathrm{ReLU}$, where no tangent line exists yet backpropagation must still
return a number. Here we study all of these ideas in one variable; their
multivariable optimization theory belongs to [Chapter 35](32_chapter_mdl-optimization.md#chap_mdl-optimization).

Earlier, [Section 1.4](06_chapter_preliminaries.md#sec_calculus) introduced the derivative, listed the rules of
differentiation, and used automatic differentiation as a practical tool. Here
we review those rules briefly and focus on the proofs, geometric intuition, and
error bounds. If you are already comfortable with the differentiation rules,
you can jump straight to [The Mean Value Theorem](#sec_mdl-mvt). One variable is the natural
starting point because every multivariable loss contains it: holding all
weights of $\ell(w_1,\ldots,w_n)$ fixed except $w_i$ yields a one-dimensional
slice, and single-variable calculus is the study of such slices.

Our running example throughout this section is the *softplus* function,
$s(x)=\log(1+e^{x})$. It is the one-variable slice $\log(e^0+e^x)$ of the
log-sum-exp function used across this chapter, and the logistic loss above is
simply $\ell(w)=s(-w)$.

<a id="single-variable-calculus-imports" name="single-variable-calculus-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Derivative <a id="the-derivative" name="the-derivative"></a>

#### The Difference Quotient <a id="the-difference-quotient" name="the-difference-quotient"></a>

Zoom in far enough on the graph of a smooth function $f$ near a point $x$, and
the curve becomes indistinguishable from a straight line
([Figure: The curve $\sin(x^x)$ near $x_0=2$, shown in windows of half-width…](#fig_mdl-zoom-sequence)). The slope of that line is the derivative.

![The curve $\sin(x^x)$ near $x_0=2$, shown in windows of half-width $0.6$, $0.06$, and $0.006$. As the window shrinks, the curve (solid) becomes indistinguishable from its tangent line (dashed).](img/mdl-cal-zoom-sequence.svg)

<a id="fig_mdl-zoom-sequence" name="fig_mdl-zoom-sequence"></a>

To capture that slope algebraically, we follow [Section 1.4](06_chapter_preliminaries.md#sec_calculus) and start
with the *secant* line through $(x, f(x))$ and $(x+\epsilon, f(x+\epsilon))$.
Its slope is the *difference quotient* $\bigl(f(x+\epsilon)-f(x)\bigr)/\epsilon$.
As $\epsilon$ shrinks toward zero, the secant rotates toward the tangent line
([Figure: The difference quotient is the slope of the secant through…](#fig_mdl-secant-to-tangent)).

![The difference quotient is the slope of the secant through $(x, f(x))$ and $(x+\epsilon, f(x+\epsilon))$. As $\epsilon \to 0$, this slope approaches the tangent slope $f'(x)$.](img/mdl-cal-secant-to-tangent.svg)

<a id="fig_mdl-secant-to-tangent" name="fig_mdl-secant-to-tangent"></a>

How small must $\epsilon$ be before the secant slope is a trustworthy stand-in
for the tangent slope? Unfortunately, there is no universal threshold: it
depends entirely on the function. Consider the polynomial
$f(x) = x^2 + 1701(x-4)^3$, whose true slope at $x=4$ is $8$, and observe how
slowly the secant slope settles as $\epsilon$ shrinks.

<a id="single-variable-calculus-differential-calculus-4" name="single-variable-calculus-differential-calculus-4"></a>

```python
def f(x):
    return x**2 + 1701*(x-4)**3

# Slope of the secant through x=4, for shrinking epsilon
for epsilon in [0.1, 0.001, 0.0001, 0.00001]:
    print(f'epsilon = {epsilon:.5f} -> {(f(4+epsilon) - f(4)) / epsilon:.5f}')
```

At $\epsilon=0.1$, the secant slope is $25.11$, more than three times the true
limit, and the printed values only settle near $8$ once $\epsilon$ reaches
$0.001$. Expanding $f(4+\epsilon)-f(4)=8\epsilon+\epsilon^2+1701\epsilon^3$
shows why: the difference quotient equals $8+\epsilon+1701\epsilon^2$, so the
cubic term adds $17$ at $\epsilon=0.1$ but only $1.7\times10^{-7}$ at
$\epsilon=10^{-5}$. The large coefficient delays the approach to the limit
without changing it. Automatic differentiation sidesteps this problem
altogether: it never chooses an $\epsilon$, instead applying the rules of
differentiation directly ([Section 34.5](#sec_mdl-matrix-calculus-autodiff)).

#### The Derivative and the Linear Approximation <a id="the-derivative-and-the-linear-approximation" name="the-derivative-and-the-linear-approximation"></a>

The **derivative** of $f$ at $x$ is the limit of the secant slopes,

$$
f'(x) = \frac{df}{dx}(x) = \lim_{\epsilon \rightarrow 0}\frac{f(x+\epsilon) - f(x)}{\epsilon},
$$

<p align="right">(34.1.1)</p>

<a id="eq_mdl-der_def" name="eq_mdl-der_def"></a>

whenever this limit exists, in which case we say $f$ is *differentiable* at
$x$. For the cubic above, $f'(4)=8$. We write $f'$ or $\frac{df}{dx}$, and
$\frac{d}{dx}[\ldots]$ when differentiating a bulky expression. The limit can
also fail to exist, as it does for $|x|$ at $0$; we return to such corners in
[Nondifferentiable Points](#sec_mdl-tangent-fails).

It is instructive to rearrange this definition. Let
$r(\epsilon)=f(x+\epsilon)-f(x)-\epsilon f'(x)$ denote the error of the
straight-line prediction; the limit [Eq. 34.1.1](#eq_mdl-der_def) says that
$r(\epsilon)/\epsilon\to0$. Writing $o(\epsilon)$ for any quantity
$r(\epsilon)$ satisfying $r(\epsilon)/\epsilon\to0$ as $\epsilon\to0$, we
obtain the **linear approximation**

$$
f(x+\epsilon) = f(x) + \epsilon f'(x) + o(\epsilon).
$$

<p align="right">(34.1.2)</p>

<a id="eq_mdl-small_change" name="eq_mdl-small_change"></a>

In plain words, a small step $\epsilon$ changes the output by $\epsilon f'(x)$,
up to an error that vanishes faster than $\epsilon$. The converse holds too: if
$f(x+\epsilon)=f(x)+a\epsilon+o(\epsilon)$ for some constant $a$, then dividing
by $\epsilon$ and letting $\epsilon\to0$ proves that $f$ is differentiable at
$x$ with $f'(x)=a$. The expansion [Eq. 34.1.2](#eq_mdl-small_change) and the limit
[Eq. 34.1.1](#eq_mdl-der_def) therefore carry the same information, and our proofs of
the sum and chain rules will lean on this equivalence.

Plotted as a function of $x+\epsilon$, the line $f(x)+\epsilon f'(x)$ is the
*tangent* to the graph at $x$, the limit of the rotating secants. This is the
line that predicted the logistic loss at $w=0.1$, and the gap of $0.00125$ was
its $o(\epsilon)$ remainder. By itself, $o(\epsilon)$ promises very little: an
error of order $o(\epsilon)$ could shrink only slightly faster than $\epsilon$.
Here, however, the gap shrank as $\epsilon^2$, and as we will see in
[The Taylor Polynomial](#subsec_mdl-taylor-series), quadratic error decay is the rule for every
twice differentiable function.

### Computing Derivatives <a id="sec_mdl-derivative_table" name="sec_mdl-derivative_table"></a>

In practice, nobody computes derivatives by taking limits. Instead, as in
[Section 1.4](06_chapter_preliminaries.md#sec_calculus), we combine a short table of elementary derivatives with
rules for sums, products, and compositions. Here we prove each rule directly
from the linear approximation. Among the table entries, we derive the
exponential, the logarithm, and the power rule; we take the sine and cosine
entries, along with the existence of a base whose exponential has slope $1$ at
$0$, as known from a first calculus course.

#### A Table of Common Derivatives <a id="a-table-of-common-derivatives" name="a-table-of-common-derivatives"></a>

The following formulas hold wherever the right-hand sides are defined: the
power rule for every real $n$ when $x>0$ and for integer $n$ wherever $x^n$
is defined, and the logarithm for $x>0$.

* **Derivative of constants.** $\frac{d}{dx}c = 0$.
* **Derivative of linear functions.** $\frac{d}{dx}(ax) = a$.
* **Power rule.** $\frac{d}{dx}x^n = nx^{n-1}$.
* **Derivative of exponentials.** $\frac{d}{dx}e^x = e^x$.
* **Derivative of the logarithm.** $\frac{d}{dx}\log(x) = \frac{1}{x}$.
* **Derivative of sine.** $\frac{d}{dx}\sin(x) = \cos(x)$.
* **Derivative of cosine.** $\frac{d}{dx}\cos(x) = -\sin(x)$.

The exponential entry rests on a one-line observation that also reveals what
makes the base $e$ special. For any $a>0$, the difference quotient of $a^x$
factors cleanly as

$$
\frac{a^{x+\epsilon}-a^x}{\epsilon} = a^x\,\frac{a^\epsilon-1}{\epsilon},
$$

where the second factor is simply the difference quotient at $0$. Thus, if
$a^x$ is differentiable at $0$ with slope $c_a$, then $\frac{d}{dx}a^x=c_a\,a^x$
for every $x$: the slope of an exponential is always proportional to its
height, with a single proportionality constant per base. Numerically, at
$\epsilon=10^{-6}$ we find $(2^\epsilon-1)/\epsilon=0.69315$ for base $2$ and
$(10^\epsilon-1)/\epsilon=2.30259$ for base $10$. The number $e$ is defined as
the unique base whose constant is $1$, which immediately yields
$\frac{d}{dx}e^x=e^x$. Once we have the derivative of the logarithm, the chain
rule will identify $c_a$ for every other base.

#### Rules for Combining Derivatives <a id="rules-for-combining-derivatives" name="rules-for-combining-derivatives"></a>

A loss function builds on the table above using sums, products, quotients, and
compositions. Let $g$ and $h$ be differentiable at $x$ (for the chain rule,
assume $h$ is differentiable at $x$ and $g$ is differentiable at $h(x)$). Then:

* **Sum rule.** $\frac{d}{dx}\bigl(g(x) + h(x)\bigr) = g'(x) + h'(x)$.
* **Product rule.** $\frac{d}{dx}\bigl(g(x)\, h(x)\bigr) = g(x)h'(x) + g'(x)h(x)$.
* **Quotient rule.** $\frac{d}{dx}\frac{g(x)}{h(x)} = \frac{g'(x)h(x) - g(x)h'(x)}{h(x)^2}$, where $h(x)\neq 0$.
* **Chain rule.** $\frac{d}{dx}g(h(x)) = g'(h(x))\, h'(x)$.

The sum and product rules are routine; only the chain rule requires real care,
because the naive argument divides by $h(x+\epsilon)-h(x)$, which can vanish
even when $\epsilon\neq 0$. The proofs all rely on one basic fact: **a function
differentiable at $x$ is continuous at $x$**, because
$g(x+\epsilon)-g(x)=\epsilon\cdot\frac{g(x+\epsilon)-g(x)}{\epsilon}$ tends to
$0\cdot g'(x)=0$ as $\epsilon\to 0$.

**Sum rule.** Adding the linear approximations for $g$ and $h$ gives

$$
g(x+\epsilon) + h(x+\epsilon) = g(x) + h(x) + \epsilon\bigl(g'(x) + h'(x)\bigr) + o(\epsilon),
$$

since the sum of two quantities that vanish faster than $\epsilon$ also
vanishes faster than $\epsilon$. By the converse of the linear approximation,
the coefficient of $\epsilon$ is the derivative: first-order changes simply
add. $\blacksquare$

**Product rule.** Adding and subtracting $g(x+\epsilon)h(x)$ in the numerator
splits the difference quotient of the product into two quotients we already
know:

$$
\frac{g(x+\epsilon)h(x+\epsilon)-g(x)h(x)}{\epsilon}
= g(x+\epsilon)\,\frac{h(x+\epsilon)-h(x)}{\epsilon} + h(x)\,\frac{g(x+\epsilon)-g(x)}{\epsilon}.
$$

As $\epsilon\to0$, continuity gives $g(x+\epsilon)\to g(x)$, so the right-hand
side converges to $g(x)h'(x)+h(x)g'(x)$. $\blacksquare$

**Chain rule.** Rather than dividing by $h(x+\epsilon)-h(x)$, we feed the
change of the inner function directly into the linear approximation of the
outer function. Because $g$ is differentiable at $h(x)$, the error ratio
$\rho(t)=\frac{g(h(x)+t)-g(h(x))}{t}-g'(h(x))$ for $t\neq0$, extended by
$\rho(0)=0$, tends to $0$ as $t\to0$. For every $t$, including $t=0$, we can
therefore write

$$
g(h(x)+t) = g(h(x)) + \bigl(g'(h(x)) + \rho(t)\bigr)\,t.
$$

Now set $t=h(x+\epsilon)-h(x)=\epsilon h'(x)+o(\epsilon)$. By continuity of
$h$, $t\to0$ as $\epsilon\to0$, so $\rho(t)\to0$ as well. Substituting this $t$
yields

$$
\begin{aligned}
g(h(x+\epsilon)) - g(h(x))
&= \bigl(g'(h(x)) + \rho(t)\bigr)\bigl(\epsilon h'(x) + o(\epsilon)\bigr) \\
&= \epsilon\, g'(h(x))\, h'(x) + o(\epsilon),
\end{aligned}
$$

because every term other than $g'(h(x))\,\epsilon h'(x)$ contains a factor
that vanishes faster than $\epsilon$. Applying the converse of the linear
approximation finishes the proof. $\blacksquare$

Rates multiply along a composition. Applied layer by layer to a neural
network, the chain rule produces a product of local slopes, and evaluating
that product efficiently is precisely what backpropagation does. The quotient
rule follows immediately by applying the product and chain rules to
$g\cdot h^{-1}$.

#### Inverse Functions <a id="inverse-functions" name="inverse-functions"></a>

The chain rule also differentiates a function that undoes another. A function
$g$ satisfying $g(f(x))=x$ for all $x$ near a point is an *inverse* of $f$
there. Suppose such a $g$ exists and is differentiable at $f(x)$; by the
inverse function theorem (Rudin, 1976), which we use without proof, both
hold whenever $f'$ is continuous and nonzero near $x$. Differentiating both
sides of $g(f(x))=x$ with the chain rule gives

$$
g'(f(x))\,f'(x) = 1, \qquad\text{so}\qquad g'(y) = \frac{1}{f'(g(y))} \quad\text{at } y = f(x).
$$

In other words, the slope of the inverse is the reciprocal of the slope of $f$,
evaluated at the matching point. Geometrically, the graph of $g$ is the graph
of $f$ reflected across the diagonal, and reflecting a line across the diagonal
turns rise over run upside down.

Since the logarithm undoes $e^x$, this rule gives
$\log'(y)=1/e^{\log y}=1/y$, the fifth entry in our table. Notice that the
condition $f'(x)\neq0$ is strictly necessary. For $f(x)=x^3$ we have
$f'(0)=0$, so the formula breaks down at $y=0$; indeed, its inverse $x^{1/3}$
is not differentiable at $0$, because the difference quotient
$\epsilon^{1/3}/\epsilon=\epsilon^{-2/3}$ grows without bound and the graph has
a vertical tangent there.

With the logarithm in hand, the chain rule settles the remaining two entries
of the table. Writing $a^x=e^{x\log a}$ gives $\frac{d}{dx}a^x=(\log a)\,a^x$,
identifying the constant $c_a=\log a$; indeed, $\log 2=0.69315$ and
$\log 10=2.30259$ are the constants we measured numerically above. Similarly,
writing $x^n=e^{n\log x}$ for $x>0$ yields
$\frac{d}{dx}x^n=e^{n\log x}\cdot\frac{n}{x}=nx^{n-1}$ for every real $n$.

#### The Softplus, the Sigmoid, and the Logit <a id="the-softplus-the-sigmoid-and-the-logit" name="the-softplus-the-sigmoid-and-the-logit"></a>

We can now apply these rules to our running function, $s(x)=\log(1+e^x)$. Using
the chain rule with outer function $\log$ and inner function $1+e^x$ gives

$$
s'(x) = \frac{e^x}{1+e^x} = \frac{1}{1+e^{-x}} = \sigma(x),
$$

so the derivative of the softplus is the *sigmoid* $\sigma$. Applying the chain
rule a second time to $\sigma(x)=(1+e^{-x})^{-1}$, with outer function $u^{-1}$
and inner function $1+e^{-x}$ of slope $-e^{-x}$, yields

$$
\sigma'(x) = \frac{e^{-x}}{(1+e^{-x})^2} = \sigma(x)\bigl(1-\sigma(x)\bigr),
$$

since $1-\sigma(x)=e^{-x}/(1+e^{-x})$. Because a product $p(1-p)$ is maximized
at $p=\tfrac12$, the sigmoid is steepest at the origin, where
$\sigma(0)=\tfrac12$ and $\sigma'(0)=\tfrac14$. The inverse of $\sigma$ is the
*logit* function $\mathrm{logit}(p)=\log\frac{p}{1-p}$, and the inverse-function
rule immediately gives
$\mathrm{logit}'(p)=1/\sigma'(\mathrm{logit}\,p)=\frac{1}{p(1-p)}$. At
$p=\tfrac12$, this equals $4=1/\tfrac14$, matching the reciprocal of the
sigmoid's slope.

We can now verify the two constants from the opening logistic-loss example.
Since $\ell(w)=s(-w)$, the chain rule gives $\ell'(w)=-\sigma(-w)$, so
$\ell'(0)=-\tfrac12$. Differentiating once more gives
$\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)$ and thus $\ell''(0)=\tfrac14$,
the curvature at the origin. Let us check numerically whether the gap between
$\ell(\epsilon)$ and its linear approximation $\ell(0)-\tfrac12\epsilon$
indeed shrinks like $\epsilon^2$ with leading constant
$\tfrac12\ell''(0)=\tfrac18$.

<a id="mdl-single-variable-calculus-the-softplus-the-sigmoid-and-the-logit-1" name="mdl-single-variable-calculus-the-softplus-the-sigmoid-and-the-logit-1"></a>

```python
# The logistic loss l(w) = log(1 + e^{-w}) near w = 0, where l'(0) = -1/2
def ell(w):
    return np.log(1 + np.exp(-w))

for eps in [0.1, 0.01, 0.001]:
    line = ell(0) - 0.5 * eps          # the linear approximation
    gap = ell(eps) - line
    print(f'eps = {eps:<5}: l = {ell(eps):.6f}, line = {line:.6f}, '
          f'gap = {gap:.2e}, gap / eps^2 = {gap / eps**2:.4f}')
```

Sure enough, the gap drops a hundredfold every time we cut $\epsilon$ by a
factor of ten, and $\text{gap}/\epsilon^2$ settles to
$0.125=\tfrac12\ell''(0)$. The error of the linear approximation is indeed of
second order, with a leading constant governed by the curvature. Notice also
that the first line prints $0.1249$ rather than $0.1250$: the gap is not quite
$\epsilon^2/8$, and [The Taylor Polynomial](#subsec_mdl-taylor-series) will identify the
higher-order term responsible for that small difference.

So far, every calculation has lived in an infinitesimal neighborhood of a
single point. Asking what the slope tells us about a function across an entire
interval is a different kind of question.

### The Mean Value Theorem <a id="sec_mdl-mvt" name="sec_mdl-mvt"></a>

In optimization, we routinely act on two intuitions: a positive slope means the
function is climbing, and a point where the slope vanishes is a candidate
minimum. Gradient descent relies on both. Yet each claim infers the behavior of
$f$ over an interval from its derivative at individual points, and neither is
built into the definition of the derivative. We prove the second claim first,
as it is the simpler one.

**Lemma (Fermat).** *If $f$ attains a local maximum or a local minimum at an
interior point $\xi$ of an interval and is differentiable at $\xi$, then
$f'(\xi)=0$.*

**Proof.** At a local maximum, $f(\xi + \epsilon) - f(\xi) \le 0$ for all
sufficiently small $\epsilon$ of either sign. The difference quotient is
therefore $\le 0$ for $\epsilon > 0$ and $\ge 0$ for $\epsilon < 0$. Because
$f$ is differentiable at $\xi$, both one-sided limits must equal $f'(\xi)$, and
the only number that is simultaneously $\le 0$ and $\ge 0$ is zero. A local
minimum follows by the same argument with inequalities reversed. $\blacksquare$

The first intuition requires a deeper tool: the Mean Value Theorem. Every error
bound in the remainder of this section is obtained by applying this theorem to
a well-chosen auxiliary function. Geometrically ([Figure: Over the interval from $a$ to $b$, the secant chord through the…](#fig_mdl-mvt)), it
states that the chord joining the endpoints of the graph over $[a,b]$ is
parallel to the tangent line at some interior point.

![Over the interval from $a$ to $b$, the secant chord through the endpoints has slope equal to the average rate of change; the Mean Value Theorem guarantees that some interior point $\xi$ has a tangent of that same slope, parallel to the chord.](img/mdl-cal-mvt.svg)

<a id="fig_mdl-mvt" name="fig_mdl-mvt"></a>

On a simple example like $f(x)=x^2$ over $[0,2]$, the chord has slope
$(4-0)/2=2$, and the tangent slope $f'(\xi)=2\xi$ matches it at the midpoint
$\xi=1$. Notice, however, that the theorem truly requires differentiability at
every interior point. The absolute value $|x|$ on $[-1,1]$ satisfies
$f(-1)=f(1)$, so its chord is horizontal, yet no interior point has slope $0$:
the slope is $-1$ on the left, $+1$ on the right, and undefined at $0$.

**Proposition (Mean Value Theorem).** *If $f$ is continuous on $[a,b]$ and
differentiable on $(a,b)$, then there exists a point $\xi \in (a,b)$ such that*

$$
f'(\xi) = \frac{f(b) - f(a)}{b - a}.
$$

<p align="right">(34.1.3)</p>

<a id="eq_mdl-mvt" name="eq_mdl-mvt"></a>

**Proof.** Consider first the flat case $f(a) = f(b)$, known as Rolle's
theorem. We invoke one foundational result from real analysis, the **extreme
value theorem**: a continuous function on a closed interval attains both a
maximum and a minimum (Rudin, 1976). If both extrema occur at the
endpoints, then $f$ is constant and $f' \equiv 0$ everywhere inside. Otherwise,
at least one extremum occurs at an interior point $\xi$, where $f'(\xi)=0$ by
Fermat's lemma.

For the general case, we subtract the chord to flatten the endpoints. Define
the tilted function $\tilde f(x) = f(x) - \frac{f(b)-f(a)}{b-a}(x - a)$. Since
$\tilde f(a) = \tilde f(b) = f(a)$, Rolle's theorem provides an interior point
$\xi$ with $\tilde f'(\xi) = 0$, which rearranges directly to
[Eq. 34.1.3](#eq_mdl-mvt). $\blacksquare$

In words, the average rate of change over an interval is always realized as an
instantaneous rate of change at some point inside it. Two consequences will
appear repeatedly throughout the chapter:

1. *If $f'>0$ on an interval, then $f$ is strictly increasing there.* For any
   $x_1<x_2$ in the interval, [Eq. 34.1.3](#eq_mdl-mvt) gives
   $f(x_2)-f(x_1)=f'(\xi)(x_2-x_1)>0$ for some $\xi$ between them. By the same
   token, $f'<0$ implies $f$ is strictly decreasing, and $f'=0$ implies $f$ is
   constant.
2. *If $f'<0$ on $(x_0-\delta,x_0)$ and $f'>0$ on $(x_0,x_0+\delta)$ for some
   $\delta>0$, and $f$ is continuous at $x_0$, then $x_0$ is a strict local
   minimum.* Applying the first consequence on each side shows that $f$ falls
   into $x_0$ from the left and rises out of it to the right.

Returning to our running function, $s'=\sigma>0$ everywhere, so the softplus is
strictly increasing on all of $\mathbb R$.

### Gradient Descent in One Variable <a id="gradient-descent-in-one-variable" name="gradient-descent-in-one-variable"></a>

#### The Gradient-Descent Step <a id="the-gradient-descent-step" name="the-gradient-descent-step"></a>

The linear approximation predicts how $f$ responds to any small step
$\epsilon$: $f(x+\epsilon)\approx f(x)+\epsilon f'(x)$. To decrease $f$, we
should choose $\epsilon$ with the sign opposite to the slope. Setting
$\epsilon=-\eta f'(x)$ for a positive *step size* $\eta>0$, the linear model
predicts the change

$$
f\bigl(x-\eta f'(x)\bigr) - f(x) \approx -\eta\, f'(x)^2,
$$

which is strictly negative whenever $f'(x)\neq0$. Regardless of whether the
slope is positive or negative, stepping opposite to it lowers the linear model
by an amount proportional to the squared slope ([Figure: One gradient-descent step on a 1-D bowl](#fig_mdl-gd-step)).

![One gradient-descent step on a 1-D bowl. At $x$ the tangent line has slope $f'(x)$; the step $-\eta f'(x)$ moves opposite the slope and lands at $x - \eta f'(x)$, lower on the curve, with the drop equal to $\eta f'(x)^2$ to first order.](img/mdl-cal-gd-step.svg)

<a id="fig_mdl-gd-step" name="fig_mdl-gd-step"></a>

Iterating this update gives one-dimensional **gradient descent**:

$$
x_{t+1} = x_t - \eta\, f'(x_t).
$$

<p align="right">(34.1.4)</p>

<a id="eq_mdl-gd-loop" name="eq_mdl-gd-loop"></a>

Each step moves against the local slope, and the iteration comes to rest at a
*stationary point*, where $f'(x_t)=0$. In a neural network, every coordinate of
the weight update $w_i\leftarrow w_i-\eta\,\partial\ell/\partial w_i$ takes
this form, with all coordinates updated simultaneously. On our logistic loss
starting at $w=0$, the slope is $\ell'(0)=-\tfrac12$, so a step of size $\eta$
moves the weight by $\epsilon=\eta/2$ and predicts a loss drop of $\eta/4$.

Notice a glaring limitation of the linear model: its predicted change
$-\eta f'(x)^2$ is negative for every $\eta > 0$, no matter how huge. In
reality, too large a step can overshoot the minimum and land higher than where
it began. The tangent line cannot warn us of this danger because it knows
nothing about how the curve bends. The simplest bowl, $f(x)=x^2$, already
reveals where the linear prediction breaks down.

#### The Quadratic Case <a id="the-quadratic-case" name="the-quadratic-case"></a>

For $f(x)=x^2$, the slope is $f'(x)=2x$, so the gradient-descent update
simplifies to

$$
x_{t+1} = x_t - \eta\,(2x_t) = (1 - 2\eta)\, x_t.
$$

Every step multiplies the current iterate by the same factor $1-2\eta$, giving
the closed form $x_t=(1-2\eta)^t x_0$. The iterates therefore converge to the
minimum $x = 0$ if and only if $|1 - 2\eta| < 1$, which is $0 < \eta < 1$.
Within this convergent range, a small $\eta$ creeps monotonically toward $0$,
$\eta = \tfrac12$ lands on the minimum in a single step, and
$\tfrac12 < \eta < 1$ overshoots and oscillates inward. Right at the boundary
$\eta = 1$, the iterates bounce forever between $+x_0$ and $-x_0$, and for
$\eta > 1$ they blow up.

Let us run ten steps from $x_0=1$ across five step sizes, one from each regime,
to see these trajectories side by side.

<a id="single-variable-calculus-gradient-descent" name="single-variable-calculus-gradient-descent"></a>

```python
# Gradient descent on f(x) = x^2 from x0 = 1, for several step sizes
def gd(eta, steps=10, x0=1.0):
    xs = [x0]
    for _ in range(steps):
        xs.append(xs[-1] - eta * (2 * xs[-1]))  # x <- x - eta * f'(x)
    return xs

etas = [0.05, 0.5, 0.9, 1.0, 1.1]
trajectories = [gd(eta) for eta in etas]
for eta, xs in zip(etas, trajectories):
    print(f'eta = {eta:.2f} -> x_10 = {xs[-1]:+.5f}')
d2l.plot(list(range(11)), trajectories, 'step t', 'x_t', ylim=[-2.5, 2.5],
         legend=[f'eta = {eta}' for eta in etas],
         fmts=('-', 'm--', 'g-.', 'r:', 'c-'))
```

The printed values match the closed-form powers $(1-2\eta)^{10}$: the cautious
step $\eta=0.05$ has only crawled down to $0.349$, $\eta=0.9$ has zig-zagged
down to $0.107$, $\eta=1$ is right back at $1$, and $\eta=1.1$ has already
diverged to $6.19$. Notice that the stability threshold $\eta=1$ equals
$2/f''$, because $f''\equiv2$ for $x^2$. As we will see in
[The Descent Lemma](#subsec_mdl-descent-lemma), this is no coincidence: any bound $L$ on
the curvature gives the safe step-size threshold $2/L$ for every smooth
function.

### Curvature and Taylor Series <a id="curvature-and-taylor-series" name="curvature-and-taylor-series"></a>

How far can we trust the linear approximation, and how large a step size is
safe? Both questions depend on how fast the slope itself changes.

#### The Second Derivative <a id="the-second-derivative" name="the-second-derivative"></a>

Because $f'$ is itself a function of $x$, we can differentiate it again. The
result is the *second derivative*,
$f''=\frac{d^2f}{dx^2}=\frac{d}{dx}\bigl(\frac{df}{dx}\bigr)$, which measures
the rate of change of the slope. Repeating this process $n$ times yields the
$n$-th derivative,

$$
f^{(n)}(x) = \frac{d^{n}f}{dx^{n}} = \left(\frac{d}{dx}\right)^{n} f.
$$

Geometrically, $f''>0$ means the slope is increasing, so the graph curves
upward like a bowl; $f''<0$ means the slope is decreasing, so the graph curves
downward like a dome. At a stationary point, this sign tells a local minimum
apart from a local maximum.

**Proposition (second-derivative test).** *Let $f'(x_0)=0$ and suppose
$f''(x_0)$ exists. If $f''(x_0)>0$, then $x_0$ is a strict local minimum; if
$f''(x_0)<0$, it is a strict local maximum.*

**Proof.** Because $f'(x_0)=0$, the definition of $f''(x_0)$ simplifies to
$f''(x_0)=\lim_{\epsilon\to0}f'(x_0+\epsilon)/\epsilon$. If this limit is
positive, then the quotient $f'(x_0+\epsilon)/\epsilon$ must be positive for
all sufficiently small $\epsilon\neq0$. Hence $f'(x_0+\epsilon)$ shares the
sign of $\epsilon$: negative just to the left of $x_0$ and positive just to
the right. By the second consequence of the Mean Value Theorem, $x_0$ is a
strict local minimum. The case $f''(x_0)<0$ follows identically with all signs
reversed. $\blacksquare$

Notice where the real work happened in that proof: turning a local sign
pattern of $f'$ into a minimum over an interval requires the Mean Value
Theorem. Note also that the test certifies only a neighborhood of $x_0$, not
the entire domain. When we move to many variables, the signs of the
eigenvalues of the matrix of second derivatives will play this same role.

![The second-derivative test. Rows: $f''(0)>0$ (a bowl, minimum), $f''(0)<0$ (a dome, maximum), and $f''(0)=0$, where $x^3$, $x^4$, and $-x^4$ share $f'(0)=f''(0)=0$ yet have an inflection point, a minimum, and a maximum at $0$. Columns: $f''$, $f'$, $f$.](img/mdl-cal-second-derivative-1d.svg)

<a id="fig_mdl-second-derivative-test" name="fig_mdl-second-derivative-test"></a>

When $f''(x_0)=0$ at a stationary point, the test is silent
([Figure: The second-derivative test](#fig_mdl-second-derivative-test), bottom row): $x^3$, $x^4$, and
$-x^4$ all satisfy $f'(0)=f''(0)=0$, yet $0$ is an inflection point for the
first, a minimum for the second, and a maximum for the third; higher-order
derivatives decide such flat stationary points.

#### The Taylor Polynomial <a id="subsec_mdl-taylor-series" name="subsec_mdl-taylor-series"></a>

The tangent line matches the value and the slope of $f$ at a base point $x_0$.
To capture the bend as well, we can fit a parabola. A general quadratic
$q(x)=ax^2+bx+c$ has derivatives

$$
q'(x) = 2ax + b, \qquad q''(x) = 2a,
$$

so its curvature is the constant $2a$. Matching the curvature of $f$ at $x_0$
fixes $a=f''(x_0)/2$, and matching the value and slope fixes $b$ and $c$. For
$f(x) = \sin(x)$, where $\sin'=\cos$ and $\sin''=-\sin$, the best-fitting
parabola at $x_0$ is

$$
q(x) = \sin(x_0) + \cos(x_0)\,(x - x_0) - \tfrac{1}{2}\sin(x_0)\,(x-x_0)^2.
$$

Because this parabola follows the bend of the sine curve, it stays accurate
over a noticeably wider interval than the tangent line
([Figure: The sine curve with its two local models at $x_0$: the tangent line…](#fig_mdl-best-parabola), drawn at a base point where $\sin x_0\neq0$
so the parabola has nonzero curvature).

![The sine curve with its two local models at $x_0$: the tangent line matches value and slope, while the best parabola also matches curvature and remains accurate over a wider interval.](img/mdl-cal-best-parabola.svg)

<a id="fig_mdl-best-parabola" name="fig_mdl-best-parabola"></a>

For our running function at $x_0=0$, the values $s(0)=\log2$,
$s'(0)=\tfrac12$, and $s''(0)=\tfrac14$ produce the best parabola
$\log2+\tfrac{x}{2}+\tfrac{x^2}{8}$. Its quadratic coefficient $\tfrac18$ is
the exact constant to which $\text{gap}/\epsilon^2$ converged for the logistic
loss $\ell(w)=s(-w)$.

The same idea extends to any degree $n$. The degree-$n$ **Taylor polynomial**
of $f$ at $x_0$ is

$$
P_n(x) = \sum_{i = 0}^{n} \frac{f^{(i)}(x_0)}{i!}(x-x_0)^{i},
$$

which is the unique polynomial of degree at most $n$ whose value and first $n$
derivatives agree with those of $f$ at $x_0$. The factorials appear because
differentiating $(x-x_0)^i$ exactly $i$ times at $x_0$ produces $i!$, while
every other term vanishes. In this notation, $P_1$ is the tangent line and
$P_2$ is the best parabola. For $e^x$ at $x_0=0$, where every derivative
equals $1$, we obtain $P_n(x)=\sum_{i=0}^n x^i/i!$, and each new term lets the
polynomial hug the exponential curve a little farther from the origin. To know
just how far we can trust $P_n$, and how rapidly its error grows beyond that
range, we need an explicit formula for the remainder.

#### The Lagrange Remainder <a id="the-lagrange-remainder" name="the-lagrange-remainder"></a>

The Mean Value Theorem yields an exact formula for the error of $P_n$,
expressed in terms of a single unknown interior point. This is the centerpiece
of the section: both the descent lemma and Newton's quadratic convergence rate
fall out of its $n=1$ case.

**Proposition (Lagrange remainder).** *If $f$ is $(n+1)$-times differentiable
on an open interval containing $x_0$ and $x$, with $x\neq x_0$, then*

$$
f(x) = P_n(x) + R_n(x), \qquad R_n(x) = \frac{f^{(n+1)}(\xi)}{(n+1)!}\,(x - x_0)^{n+1},
$$

<p align="right">(34.1.5)</p>

<a id="eq_mdl-lagrange" name="eq_mdl-lagrange"></a>

*for some $\xi$ strictly between $x_0$ and $x$. Note that the case $n = 0$
recovers the Mean Value Theorem, $f(x) = f(x_0) + f'(\xi)(x - x_0)$.*

**Proof.** The one clever step is choosing the right auxiliary function;
everything after that is straightforward differentiation. Fix $x$ and treat
the base point $t$ as the variable: for $t$ between $x_0$ and $x$, define

$$
G(t) = f(x) - \sum_{k=0}^{n} \frac{f^{(k)}(t)}{k!}\,(x-t)^k - M\,\frac{(x-t)^{n+1}}{(n+1)!},
$$

which is the error at $x$ of the Taylor polynomial centered at $t$, minus a
term of the form we expect that error to take. Choose the constant $M$ so that
$G(x_0)=0$. The proof now finishes in three steps.

First, $G$ vanishes at both endpoints. Our choice of $M$ ensures $G(x_0)=0$,
while $G(x)=0$ because every positive power of $(x-t)$ vanishes at $t=x$ and
the $k=0$ term leaves $f(x)-f(x)=0$. Rolle's theorem therefore guarantees a
point $\xi$ strictly between $x_0$ and $x$ where $G'(\xi)=0$.

Second, differentiate $G(t)$ with respect to $t$. By the product rule, each
summand with $k\geq1$ contributes

$$
-\frac{f^{(k+1)}(t)}{k!}(x-t)^k + \frac{f^{(k)}(t)}{(k-1)!}(x-t)^{k-1}
$$

to $G'(t)$, while the $k=0$ term contributes $-f'(t)$. Adjacent terms cancel
in pairs (the sum telescopes), leaving only the highest-order derivative and the
derivative of the $M$ term:

$$
G'(t) = -\frac{f^{(n+1)}(t)}{n!}\,(x-t)^n + M\,\frac{(x-t)^n}{n!}.
$$

Third, evaluate at $t=\xi$. Because $\xi$ lies strictly between $x_0$ and $x$,
we have $(x-\xi)^n\neq0$, so $G'(\xi)=0$ forces $M=f^{(n+1)}(\xi)$. Plugging
this back into $G(x_0)=0$ yields [Eq. 34.1.5](#eq_mdl-lagrange). $\blacksquare$

The remainder looks just like the next term of the Taylor polynomial, except
that the $(n+1)$-st derivative is evaluated at an unknown interior point $\xi$
rather than at $x_0$. Whenever $f^{(n+1)}$ stays bounded near $x_0$, the error
therefore scales as $|x-x_0|^{n+1}$: each additional matched derivative raises
the order of accuracy by one.

Let us test this on our running function. For the softplus,
$s'''=\sigma(1-\sigma)(1-2\sigma)$ vanishes at $0$ and $s''''(0)=-\tfrac18$,
giving the fourth-degree polynomial

$$
P_4(x) = \log 2 + \frac{x}{2} + \frac{x^2}{8} - \frac{x^4}{192}.
$$

At $x=0.5$, this evaluates to $0.974072$ against the true value
$s(0.5)=0.974077$, an error of only $5\times10^{-6}$. In fact, the error is
even smaller than an $x^5$ estimate would suggest, because
$s(x)-\tfrac{x}{2}=\log\bigl(2\cosh\tfrac{x}{2}\bigr)$ is an even function, so
all higher odd terms vanish and the next nonzero term is sixth order. That
quartic term also explains why our earlier script printed $0.1249$ instead of
$0.1250$ at $\epsilon=0.1$: we were seeing
$\tfrac18-\tfrac{\epsilon^2}{192}=0.12495$.

We can check the $h^{n+1}$ scaling directly in code. If the worst-case error of
$P_n$ on the window $|x|\le h$ behaves like $h^{n+1}$, then halving $h$ should
divide the maximum error by $2^{n+1}$: by $4$ for the tangent line, $8$ for the
parabola, and $16$ for the cubic. Let us verify this prediction on $e^x$ at
$x_0=0$.

<a id="single-variable-calculus-taylor-error-rate" name="single-variable-calculus-taylor-error-rate"></a>

```python
# Max error of P_n for e^x on |x| <= h. Lagrange predicts error ~ h^(n+1),
# so halving h should divide it by 2^(n+1)
def taylor_error(n, h, m=1000):
    x = h * np.arange(-m, m + 1) / m
    P = sum(x**k / math.factorial(k) for k in range(n + 1))
    return np.max(np.abs(np.exp(x) - P))

hs = [0.4, 0.2, 0.1, 0.05]
errs = [[taylor_error(n, h) for h in hs] for n in (1, 2, 3)]
for n, e in zip((1, 2, 3), errs):
    ratios = ' '.join(f'{a / b:.1f}' for a, b in zip(e, e[1:]))
    print(f'n = {n}: ratios between successive windows {ratios}, '
          f'predicted {2**(n + 1)}')
d2l.plot(hs, errs, 'window h', 'max error', xscale='log', yscale='log',
         legend=['n = 1', 'n = 2', 'n = 3'])
```

The measured ratios indeed sit near $4$, $8$, and $16$, and on the log–log
plot the three error curves appear as straight lines with slopes $2$, $3$, and
$4$, matching $n+1$. The ratios slightly exceed the theoretical values on the
wider windows because the factor $e^{\xi}$ in the remainder is larger there.

The Lagrange remainder also answers when the infinite Taylor series reproduces
the function itself. For $e^x$, every derivative equals $e^x$, so
[Eq. 34.1.5](#eq_mdl-lagrange) around $x_0=0$ gives

$$
\bigl|e^x - P_n(x)\bigr| = \frac{e^{\xi}\,|x|^{n+1}}{(n+1)!} \le \frac{e^{|x|}\,|x|^{n+1}}{(n+1)!}.
$$

For any fixed $x$, the right-hand side vanishes as $n\to\infty$ because
factorials eventually outgrow powers. Hence

$$
e^{x} = \sum_{n = 0}^\infty \frac{x^{n}}{n!} = 1 + x + \frac{x^2}{2} + \frac{x^3}{6} + \cdots
$$

on all of $\mathbb R$. Be careful, though: having infinitely many derivatives
does not guarantee that a function equals its Taylor series. For
$f(x) = e^{-1/x^2}$ (extended by $f(0) = 0$), every single derivative vanishes
at $0$, so its Taylor series at the origin is identically zero and agrees with
$f$ only at $x=0$ ([Figure: The smooth function $f(x) = e^{-1/x^2}$ has every derivative equal to…](#fig_mdl-smooth-not-analytic)). Luckily, nothing we
do later depends on infinite series: we work exclusively with finite Taylor
polynomials $P_n$, whose error [Eq. 34.1.5](#eq_mdl-lagrange) bounds directly.

![The smooth function $f(x) = e^{-1/x^2}$ has every derivative equal to zero at the origin, so its Taylor series there is identically zero. The series converges everywhere yet agrees with $f$ only at $x = 0$: smooth does not imply analytic.](img/mdl-cal-smooth-not-analytic.svg)

<a id="fig_mdl-smooth-not-analytic" name="fig_mdl-smooth-not-analytic"></a>

#### The Descent Lemma <a id="subsec_mdl-descent-lemma" name="subsec_mdl-descent-lemma"></a>

Does a bound on curvature guarantee that gradient descent lowers any smooth
function, just as it did for $x^2$? The Lagrange remainder with $n=1$ answers
yes. Among all results in this section, this is the one optimization theory
uses most.

**Proposition (descent lemma).** *Let $f$ be twice differentiable on an open
interval $I$ containing $x$ and $x-\eta f'(x)$, with $|f''|\le L$ on $I$. Then*

$$
f\bigl(x - \eta\, f'(x)\bigr) \;\le\; f(x) - \eta\Bigl(1 - \frac{L\eta}{2}\Bigr)f'(x)^2.
$$

<p align="right">(34.1.6)</p>

<a id="eq_mdl-descent" name="eq_mdl-descent"></a>

*In particular, $f$ strictly decreases whenever $0 < \eta < 2/L$ and
$f'(x) \neq 0$, and the guaranteed decrease is maximized at $\eta = 1/L$,
where it equals $f'(x)^2/(2L)$.*

**Proof.** For any step $u$, the Lagrange remainder with $n=1$ gives
$f(x+u)=f(x)+f'(x)u+\tfrac12f''(\xi)u^2\le f(x)+f'(x)u+\tfrac L2u^2$. Setting
$u=-\eta f'(x)$ turns the right-hand side into
$f(x)-\eta(1-L\eta/2)f'(x)^2$. The factor $1-L\eta/2$ is positive whenever
$\eta<2/L$, and the quadratic $\eta(1-L\eta/2)$ attains its maximum at
$\eta=1/L$. $\blacksquare$

Geometrically, the lemma replaces the unknown local curvature $f''(\xi)$ with
its worst-case bound $L$. The resulting quadratic
$f(x)+f'(x)u+\tfrac L2u^2$ acts as an upper-bounding parabola that touches $f$
at $x$ and stays above it throughout $I$. The step $\eta=1/L$ simply jumps to
the exact minimizer of this ceiling parabola ([Figure: For $|f''|\le L$, $f(x) + f'(x)u + \frac{L}{2}u^2$ is a quadratic…](#fig_mdl-descent-lemma)).
This bound is the workhorse of smooth optimization (Nesterov, 2018). In
fact, it does not even require a second derivative: it holds whenever $f'$ is
*$L$-Lipschitz*, meaning that slopes at any two points differ by at most $L$
times their distance, $|f'(u)-f'(v)|\le L|u-v|$. That is the form used in
multivariable optimization ([Section 35.1](32_chapter_mdl-optimization.md#sec_mdl-gradient-based-optimization)), and exercise
[Smoothness of the logistic loss](#ex_mdl-single-variable-calculus-logistic-smoothness) proves it in one
variable.

![For $|f''|\le L$, $f(x) + f'(x)u + \frac{L}{2}u^2$ is a quadratic upper bound in the step $u$ that equals $f$ at the base point. The gradient step with $\eta = 1/L$ minimizes this bound and guarantees a decrease of at least $\frac{1}{2L}f'(x)^2$. Here $f(x) = \sin(2x)$ with $L = 4$, and the actual decrease exceeds the worst-case guarantee.](img/mdl-cal-descent-lemma.svg)

<a id="fig_mdl-descent-lemma" name="fig_mdl-descent-lemma"></a>

Let us check the lemma on two familiar functions. For $x^2$, we have $L=2$, so
$2/L=1$ recovers the exact stability threshold we found from the closed form.
For the logistic loss,
$\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)\le\tfrac14$ with equality at
$w=0$, so $L=\tfrac14$ and every step size $\eta<8$ is guaranteed to decrease
$\ell$ from any starting weight. Starting from $w=0$ with $\eta=1$ moves to
$w_1=0.5$: the bound guarantees a loss at most
$0.693147-(1-\tfrac18)\cdot\tfrac14=0.4744$, and the actual value is
$\ell(0.5)=0.4741$. The bound is nearly tight here because the curvature stays
close to its maximum $L$ over that short step. With the larger step
$\eta=4=1/L$, the bound promises $0.1931$ while the actual loss drops all the
way to $\ell(2)=0.1269$: away from the origin, the curvature flattens out, so
the curve descends even further than the worst-case ceiling predicts.

#### Newton's Method <a id="subsec_mdl-newton" name="subsec_mdl-newton"></a>

The descent lemma builds its quadratic model using the global worst-case
curvature $L$. If instead we use the actual local curvature $f''(x_t)$ at the
current iterate, we obtain a step that minimizes any quadratic function in a
single leap. The local model at $x_t$ is the second-order Taylor polynomial
$P_2$,

$$
q(x) = f(x_t) + f'(x_t)\,(x - x_t) + \tfrac{1}{2}f''(x_t)\,(x - x_t)^2.
$$

Whenever $f''(x_t)>0$, this parabola opens upward and has a unique minimizer.
Setting $q'(x) = f'(x_t) + f''(x_t)(x - x_t) = 0$ and solving for $x$ yields
the update of **Newton's method**:

$$
x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}.
$$

<p align="right">(34.1.7)</p>

<a id="eq_mdl-newton" name="eq_mdl-newton"></a>

This is a gradient step with an adaptive local step size $1/f''(x_t)$, and on
any upward-opening parabola it lands on the exact minimizer in one step.
[Figure: One Newton step on $f(x)=x^4/4-x$ from $x_t=2$](#fig_mdl-newton-step) illustrates one step on $f(x)=x^4/4-x$, whose
minimizer is $x^\star=1$. At $x_t=2$, we have $f(2)=2$, $f'(2)=7$, and
$f''(2)=12$, so the parabola's minimizer lies at $x_{t+1}=2-7/12=1.4167$.

![One Newton step on $f(x)=x^4/4-x$ from $x_t=2$. The parabola $q$ matches the value, slope, and curvature of $f$ at $x_t$; its minimizer is the next iterate $x_{t+1}=x_t-f'(x_t)/f''(x_t)=2-7/12$, closer to the minimizer $x^\star=1$.](img/mdl-cal-newton-step.svg)

<a id="fig_mdl-newton-step" name="fig_mdl-newton-step"></a>

Let us see how quickly Newton's method converges on $x^4/4-x$ from $x_0=2$, and
also test what happens on a second function,
$x\arctan x-\tfrac12\log(1+x^2)$, starting from $x_0=1.4$ and $x_0=1.3$. We
will analyze that second example right after inspecting the numbers.

<a id="mdl-single-variable-calculus-newton-s-method" name="mdl-single-variable-calculus-newton-s-method"></a>

```python
# Newton on f(x) = x^4/4 - x: solve f'(x) = x^3 - 1 = 0, root x* = 1
x = 2.0
for t in range(6):
    print(f't = {t}: x = {x:.12f}, error = {abs(x - 1):.1e}')
    x = x - (x**3 - 1) / (3 * x**2)  # x - f'(x) / f''(x)

# Newton on the convex f(x) = x arctan(x) - log(1 + x^2)/2,
# with f' = arctan(x) and f'' = 1/(1 + x^2)
for x0 in [1.4, 1.3]:
    x, xs = x0, []
    for t in range(6):
        x = x - math.atan(x) * (1 + x**2)
        xs.append(x)
    print(f'from x0 = {x0}:', ', '.join(f'{v:.2f}' for v in xs))
```

On $x^4/4-x$, the errors plummet through $1.0$, $0.42$, $0.11$,
$1.1\times10^{-2}$, $1.1\times10^{-4}$, and $1.2\times10^{-8}$: once close to
the minimum, each step squares the previous error and roughly doubles the
number of correct digits. By contrast, gradient descent on $x^2$ shrank the
error by a constant factor $|1-2\eta|$ per step, gaining only a fixed number
of digits at each iteration.

The Lagrange remainder explains why the error squares. Let $x^\star$ be a
stationary point and let $e_t=x_t-x^\star$ denote the error at step $t$.
Applying [Eq. 34.1.5](#eq_mdl-lagrange) with $n=1$ to $f'$ around the base point
$x_t$ and evaluating at $x^\star$ gives
$0=f'(x_t)-f''(x_t)\,e_t+\tfrac12f'''(\xi_t)\,e_t^2$. Dividing through by
$f''(x_t)\neq0$ and substituting Newton's update [Eq. 34.1.7](#eq_mdl-newton) leaves

$$
e_{t+1} = \frac{f'''(\xi_t)}{2f''(x_t)}\,e_t^2
$$

<p align="right">(34.1.8)</p>

<a id="eq_mdl-newton-error" name="eq_mdl-newton-error"></a>

for some $\xi_t$ between $x_t$ and $x^\star$, provided $f$ is three times
differentiable. For $x^4/4-x$, the prefactor converges to
$f'''(1)/(2f''(1))=6/(2\cdot3)=1$, and the printed errors indeed yield
$e_{t+1}/e_t^2\approx0.42$, $0.64$, $0.87$, and $0.99$. The general
multivariable theorem, giving quadratic convergence from any starting point
close enough to a minimizer with positive curvature, appears in
[Section 35.2](32_chapter_mdl-optimization.md#sec_mdl-curvature-methods).

That qualification "close enough" is essential, even for a strictly convex
function. Consider $f(x)=x\arctan x-\tfrac12\log(1+x^2)$, which has
$f'(x)=\arctan x$ and $f''(x)=1/(1+x^2)>0$, so it is strictly convex with a
unique global minimum at $0$. Starting from $x_0=1.4$, the second loop above
prints $-1.41, 1.45, -1.55, 1.85, -2.89, 8.71$: Newton's method diverges
wildly. Starting slightly closer at $x_0=1.3$, it converges smoothly ($-1.16$,
$0.86$, $-0.37$, $0.03$, …), with the threshold between convergence and
divergence sitting near $x_0\approx1.39$.

The local parabola explains what went wrong. Far from the origin, the curvature
$1/(1+x^2)$ becomes tiny, so the approximating parabola $q$ is nearly flat and
places its minimizer far past $x^\star$. The standard fix is to scale back the
step by a factor chosen to ensure $f$ actually decreases, a technique called
*damping*. We develop damped Newton steps, and examine the cost of computing
them in high dimensions, in [Newton's Method](32_chapter_mdl-optimization.md#subsec_mdl-why-not-newton).

### Nondifferentiable Points <a id="sec_mdl-tangent-fails" name="sec_mdl-tangent-fails"></a>

Every $\mathrm{ReLU}$ network is full of corners: $\mathrm{ReLU}(x)=\max(0,x)$
has no derivative at $0$. Yet backpropagation still returns a number there.
Which number does it pick, and in what sense is that number a valid slope?

#### One-Sided Derivatives <a id="one-sided-derivatives" name="one-sided-derivatives"></a>

The difference quotient [Eq. 34.1.1](#eq_mdl-der_def) exposes the problem
immediately. For $f(x) = |x|$ at $x = 0$,

$$
\frac{|0+\epsilon| - |0|}{\epsilon} = \frac{|\epsilon|}{\epsilon} =
\begin{cases} +1 & \epsilon > 0, \\ -1 & \epsilon < 0. \end{cases}
$$

The quotient is constant on either side of $0$, but the two constants disagree.
Approaching from the right, the graph rises with slope $+1$; approaching from
the left, it falls with slope $-1$. These limits are the **one-sided
derivatives**, $f'_+(0) = +1$ and $f'_-(0) = -1$, and an ordinary derivative
exists only when the two match. The same calculation for $\mathrm{ReLU}$ at $0$
gives $f'_-(0) = 0$ on the flat left side and $f'_+(0) = 1$ on the right. No
tangent slope exists at these corners, yet an automatic differentiation engine
must still return a number. Let us check what automatic differentiation actually returns.

<a id="single-variable-calculus-one-sided" name="single-variable-calculus-one-sided"></a>

```python
# What autograd returns at the corner, where no derivative exists
for name, fn in [('d|x|/dx', torch.abs), ("ReLU'", torch.relu)]:
    x = torch.tensor(0.0, requires_grad=True)
    fn(x).backward()
    print(f"{name} at 0: autograd returns {x.grad.item():.1f}")
```

For $\mathrm{ReLU}'(0)$, autograd returns $0$, the left-hand slope. For
$\frac{d}{dx}|x|$ at $0$, it returns a fixed value chosen by convention.

Here it returns $0$, following the convention $\operatorname{sign}(0)=0$.

#### Subgradients and Optimality <a id="subgradients-and-optimality" name="subgradients-and-optimality"></a>

Although a corner has no single tangent line, it has an entire family of lines
that touch the graph at the corner without ever rising above it. For a *convex*
function, one whose chords all lie on or above its graph
([Section 35.3](32_chapter_mdl-optimization.md#sec_mdl-convexity)), these supporting lines step into the role of the
tangent. A number $g$ is called a **subgradient** of a convex function $f$ at
$x$ if

$$
f(y) \ge f(x) + g\,(y - x) \quad \textrm{for all } y,
$$

<p align="right">(34.1.9)</p>

<a id="eq_mdl-subgrad" name="eq_mdl-subgrad"></a>

meaning that the line through $(x, f(x))$ with slope $g$ lies everywhere on or
below the graph of $f$. The set of all subgradients at $x$ is the
**subdifferential** $\partial f(x)$ (Rockafellar, 1970). At any point
where $f$ is differentiable, $\partial f(x)$ contains only the single number
$f'(x)$. At a corner, it expands into the closed interval between the one-sided
derivatives, corresponding to the fan of supporting lines in
[Figure: Two corners and their subdifferentials: the fan of supporting lines…](#fig_mdl-relu-corner):

$$
\partial |x|(0) = [-1, 1], \qquad \partial\, \mathrm{ReLU}(0) = [0, 1].
$$

Every value returned by autograd above lies inside the corresponding interval.

![Two corners and their subdifferentials: the fan of supporting lines through the origin of $|x|$ (left) and of $\mathrm{ReLU}$ (right), with slopes running over $\partial|x|(0)$ and $\partial\,\mathrm{ReLU}(0)$ respectively. Off each corner there is a single tangent and the subdifferential collapses to the ordinary derivative.](img/mdl-cal-relu-corner.svg)

<a id="fig_mdl-relu-corner" name="fig_mdl-relu-corner"></a>

Our running function shows intuitively where this interval comes from. The
sharpened softplus $\mathrm{softplus}_\beta(x)=\tfrac1\beta s(\beta x)$
converges to $\mathrm{ReLU}(x)$ as $\beta\to\infty$, and its derivative is
$\sigma(\beta x)$ ([Figure: Smoothing the corner](#fig_mdl-softplus-relu)). At $x=\pm0.1$, the slopes
are $0.40$ and $0.60$ when $\beta=4$, and sharpen to $0.17$ and $0.83$ when
$\beta=16$. The subdifferential $[0,1]$ is precisely the set of slopes that
these smooth approximations approach as $\beta\to\infty$ and $x\to0$ together.

![Smoothing the corner. Left: $\mathrm{softplus}_\beta(x)=\frac1\beta\log(1+e^{\beta x})$ approaches $\mathrm{ReLU}$ as $\beta$ grows. Right: its slope $\sigma(\beta x)$ steepens into the step from $0$ to $1$; near $x=0$ the slopes of the smooth neighbors fill the interval $[0,1]$, the subdifferential of $\mathrm{ReLU}$ at the corner.](img/mdl-cal-softplus-relu.svg)

<a id="fig_mdl-softplus-relu" name="fig_mdl-softplus-relu"></a>

Subgradients also yield a clean optimality test. Setting $g=0$ in
[Eq. 34.1.9](#eq_mdl-subgrad) gives $f(y)\ge f(x)$ for all $y$, so a point $x$ is a
global minimizer of a convex function $f$ if and only if

$$
0 \in \partial f(x).
$$

<p align="right">(34.1.10)</p>

<a id="eq_mdl-subopt" name="eq_mdl-subopt"></a>

Both directions of the equivalence are immediate from that one line. For $|x|$,
the membership $0 \in [-1,1]$ certifies the origin as the global minimum even
though no derivative exists there. Without convexity, by contrast, $f'(x)=0$ is
only necessary (Fermat's lemma): $x^3$ satisfies $f'(0)=0$ yet has no minimum
at all.

We extend subgradients to many variables in [Section 35.3](32_chapter_mdl-optimization.md#sec_mdl-convexity), but
one caution belongs right here: unlike a true gradient step, a subgradient step
is not guaranteed to descend. Right at the minimum of $|x|$, the number
$g = \tfrac12$ is a valid subgradient, yet stepping to $x=-\eta/2$ actually
increases $|x|$. Subgradient methods therefore converge by gradually shrinking
their step sizes rather than by guaranteeing progress on every step
(Nesterov, 2018).

#### Kinks in a Network <a id="subsec_mdl-nonsmooth-training" name="subsec_mdl-nonsmooth-training"></a>

Each kink in a neural network originates in a simple convex building block such
as $|x|$, $\mathrm{ReLU}$, or the hinge loss. At the kink, autograd picks one
fixed element from that block's subdifferential (for example,
$\mathrm{ReLU}'(0)=0$) and propagates it through the surrounding composition
using the chain rule. Unfortunately, chaining valid subgradients of individual
pieces can produce a number that is not a subgradient of the composite function
at all. The simplest counterexample is the identity function written in a
roundabout way:

$$
\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x) = x \quad \textrm{for all } x.
$$

Because $\varphi(x)=x$ everywhere, its only true slope at $0$ is $1$. Yet
applying the chain rule mechanically gives
$\varphi'(x) = \mathrm{ReLU}'(x) + \mathrm{ReLU}'(-x)$, which equals $1$
everywhere except at $x=0$, where the convention $\mathrm{ReLU}'(0)=0$ yields
$0 + 0 = 0$. Let us verify that automatic differentiation indeed does this.

<a id="mdl-single-variable-calculus-why-sgd-shrugs" name="mdl-single-variable-calculus-why-sgd-shrugs"></a>

```python
# phi(x) = relu(x) - relu(-x) is the identity, so the true slope at 0 is 1
x = torch.tensor(0.0, requires_grad=True)
phi = torch.relu(x) - torch.relu(-x)
phi.backward()
print(f"autograd: phi'(0) = {x.grad.item():.1f}  (true slope: 1.0)")
```

As predicted, autograd reports slope $0$ for the identity function.

Triggering such an error requires a pre-activation to land on $0$ exactly. In
exact real arithmetic, when data and initial weights are drawn from continuous
distributions, this occurs with probability zero at any fixed step. In finite
floating-point arithmetic, however, exact zeros do occur.
Bertoin et al. (2021) measured how often on a small fully
connected network. We quote the figures of the authors' 2023 erratum (the
revised arXiv version of the paper), which repairs a bug in the published
experiments and reverses some of their conclusions. Backpropagation with $\mathrm{ReLU}'(0)=0$ and with
$\mathrm{ReLU}'(0)=1$ produced different gradients on at least one minibatch
for every initialization in 16-bit precision, for a little under half of all
initializations in 32-bit precision, and for none in 64-bit precision.

Whether those discrepancies affect training is a separate question, and the
answer is reassuring: practically not at all. In 32-bit arithmetic, only a few
minibatches in a million are affected, and even on those the two gradients
differ by a relative amount of only about $10^{-3}$. In the corrected experiments, any
choice of $\mathrm{ReLU}'(0)$ in $[0,1]$ yields virtually identical training
loss and test accuracy; training degrades only for extreme choices such as
$\mathrm{ReLU}'(0)=10^4$, and batch normalization and Adam tame even those. The
convention is therefore a real source of minor numerical differences between
runs, yet a harmless one. Exercise
[Chained subgradients](#ex_mdl-single-variable-calculus-chained-subgradients)
examines this behavior on a small scale.

Everything in this section concerned a single scalar weight. A neural network
has millions of weights moving together: which joint direction lowers the loss,
and what curvature means in many dimensions, are the subjects of
[Section 34.2](#sec_mdl-multivariable_calculus).

### Summary <a id="summary" name="summary"></a>

The derivative $f'(x)$ is the slope of the linear approximation
$f(x+\epsilon)=f(x)+\epsilon f'(x)+o(\epsilon)$. Proved from this
approximation, the sum, product, and chain rules let us differentiate any
composition built from a short table of elementary functions, such as
$s'=\sigma$ for the softplus. To go from slopes at single points to guarantees
over intervals, we rely on the Mean Value Theorem and its higher-order
extension, the Lagrange remainder, which bounds the error of the degree-$n$
Taylor polynomial by a multiple of $|x-x_0|^{n+1}$ whenever $f^{(n+1)}$ is
bounded.

Applied at order $n=1$, the Lagrange remainder gives the descent lemma: if
$|f''|\le L$ on the step interval and $f'(x)\neq0$, every gradient step with
$0<\eta<2/L$ strictly lowers $f$. Replacing the global bound $L$ with the local
curvature $f''(x_t)$ gives Newton's step $-f'/f''$, which squares the error
near a minimizer with $f''>0$ but can diverge far from it, even on a strictly
convex function. Finally, at nondifferentiable corners of a convex function,
the subdifferential $\partial f(x)$ replaces the derivative and
$0\in\partial f(x)$ characterizes global minima; autograd selects one element
per kink, and although chaining those choices can fail to produce a true
subgradient in floating point, the effect on training is negligible.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_mdl-single-variable-calculus-logistic-smoothness" name="ex_mdl-single-variable-calculus-logistic-smoothness"></a>**Smoothness of the logistic loss.** The descent lemma
   [Eq. 34.1.6](#eq_mdl-descent) requires a bound $L$ on the curvature.
    1. Use the Mean Value Theorem [Eq. 34.1.3](#eq_mdl-mvt) to show that if
       $|f''| \le L$ on an interval, then $f'$ is $L$-Lipschitz there.
       Conversely, show from the definition [Eq. 34.1.1](#eq_mdl-der_def) that a
       twice differentiable $f$ with an $L$-Lipschitz $f'$ satisfies
       $|f''| \le L$.
    1. Logistic regression with one weight $w$, inputs $a_i \in \mathbb{R}$,
       and labels $y_i \in \{-1, 1\}$ minimizes

       $$\ell(w) = \frac{1}{n}\sum_{i=1}^{n} \log\bigl(1 + e^{-y_i a_i w}\bigr).$$

       Express $\ell''$ in terms of $\sigma$. Find the smallest $L$ for which
       $\ell'$ is $L$-Lipschitz on all of $\mathbb{R}$, and the step sizes for
       which [Eq. 34.1.6](#eq_mdl-descent) guarantees a decrease from every
       starting point.
    1. Prove the descent lemma when $f$ is only differentiable and $f'$ is
       $L$-Lipschitz on the interval of the step. For $u=-\eta f'(x)$ let
       $\psi(t)=f(x+tu)-f(x)-tf'(x)u-\tfrac L2t^2u^2$. Show that $\psi(0)=0$
       and $\psi'(t)=u\,\bigl(f'(x+tu)-f'(x)\bigr)-Ltu^2\le0$ for
       $t\in[0,1]$, and conclude $\psi(1)\le0$ from the Mean Value Theorem.
       This is the form of the lemma that optimization uses for functions of
       many variables.
1. **Entropy extremes.** The binary entropy of a coin that shows heads with
   probability $p$ is

   $$H(p) = -p\log p - (1-p)\log(1-p), \qquad 0 < p < 1.$$

    1. Find the minimum of $f(x) = x\log x$ on $x \ge 0$, where $f(0) = 0$ is
       the limiting value. Why does the minimum not lie at the boundary
       $x = 0$?
    1. Show that $H'(p) = -\log\frac{p}{1-p}$, the negative logit of $p$.
       Locate the stationary point of $H$ and classify it with the
       second-derivative test.
    1. Find the limit of $H'(p)$ as $p \to 0$. Then parameterize the coin by
       its logit $z$, so that $p = \sigma(z)$, and compute
       $\frac{d}{dz}H(\sigma(z))$. In which of the two parameterizations is
       the slope of $H$ Lipschitz on the whole domain, so that
       [Eq. 34.1.6](#eq_mdl-descent) certifies one step size of gradient descent on
       $-H$ for every starting point?
1. <a id="ex_mdl-single-variable-calculus-newton-degenerate" name="ex_mdl-single-variable-calculus-newton-degenerate"></a>**Newton at degenerate minima.** For $p > 1$, the function
   $f_p(x) = |x|^p/p$ is convex with its unique minimum at $x = 0$.
    1. Show that $f_p$ is differentiable everywhere, including at $0$, with
       $f_p'(x) = \operatorname{sign}(x)\,|x|^{p-1}$, and compute $f_p''(x)$
       for $x \neq 0$. For which $p$ does $f_p''(0)$ exist, and what is its
       value?
    1. Show that Newton's method [Eq. 34.1.7](#eq_mdl-newton) maps every
       $x_t \neq 0$ to $x_{t+1} = \frac{p-2}{p-1}\,x_t$. For which $p$ does
       the iteration converge? How fast does it converge for $p = 4$?
    1. Which hypothesis of the local convergence statement in
       [Newton's Method](#subsec_mdl-newton) fails for $p = 4/3$, and which fails for
       $p = 4$?
    1. For $p = 4/3$, the damped update
       $x_{t+1} = x_t - \alpha f_p'(x_t)/f_p''(x_t)$ shortens the Newton step
       by a factor $\alpha > 0$. For which $\alpha$ does it converge from
       every $x_0$, and at what rate?

    *Adapted from MIT 18.01SC,
    [Session 33 problems](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/resources/mit18_01scf10_ex33prb/),
    "Cube Root of x".*
1. [code] **Minimizers at kinks.** A support vector machine with one weight
   $x$, weight decay $\lambda > 0$, and a single training example whose label
   times input equals $1$ minimizes

   $$F(x) = \max(0, 1 - x) + \frac{\lambda}{2}x^2.$$

    1. Compute the subdifferential of the hinge loss $\max(0, 1-x)$ at every
       $x$ from [Eq. 34.1.9](#eq_mdl-subgrad).
    1. Take as given that adding a differentiable convex function $q$ to a
       convex function $h$ adds $q'$ to every subgradient,
       $\partial(q + h)(x) = q'(x) + \partial h(x)$. Use the optimality
       condition [Eq. 34.1.10](#eq_mdl-subopt) to find the minimizer of $F$ for
       every $\lambda > 0$. For which $\lambda$ does it sit at the kink?
    1. Take $\lambda = 1/2$ and run the subgradient method
       $x_{t+1} = x_t - \eta_t g_t$ from $x_0 = 0$ for $10^4$ steps, where
       $g_t$ is the value that autograd returns for $F'(x_t)$ when the hinge
       is written as $\mathrm{ReLU}(1-x)$. Compare the constant steps
       $\eta_t = 0.1$ and $\eta_t = 0.01$ with the decaying steps
       $\eta_t = 0.5/\sqrt{t+1}$. How does the final distance to the
       minimizer depend on the schedule?
    1. The kink $\{x = 1\}$ is a single point, which a draw from a density
       hits with probability zero. What do (b) and (c) imply for the argument
       in [Kinks in a Network](#subsec_mdl-nonsmooth-training) that training rarely meets
       a kink?
1. <a id="ex_mdl-single-variable-calculus-chained-subgradients" name="ex_mdl-single-variable-calculus-chained-subgradients"></a>[code] **Chained subgradients.** Autograd returns
   $\mathrm{ReLU}'(0) = 0$ and chains this value through every expression, as
   in [Kinks in a Network](#subsec_mdl-nonsmooth-training).
    1. Let $f_1$ and $f_2$ be convex, $g_1 \in \partial f_1(x)$,
       $g_2 \in \partial f_2(x)$, and $c_1, c_2 \ge 0$. Show from
       [Eq. 34.1.9](#eq_mdl-subgrad) that
       $c_1 g_1 + c_2 g_2 \in \partial (c_1 f_1 + c_2 f_2)(x)$. Why does this
       argument not cover $\mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$?
    1. Show that for every real $c$,

       $$k_c(x) = \mathrm{ReLU}(x) + \mathrm{ReLU}(-x) + c\,\bigl(x - \mathrm{ReLU}(x) + \mathrm{ReLU}(-x)\bigr) = |x|.$$

       Predict the value that autograd returns for $k_c'(0)$, and check the
       prediction for $c = 0$, $1$, and $5$. For which $c$ is the returned
       value a subgradient of $|x|$ at $0$?
    1. Run gradient descent with the derivative from autograd on
       $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$ for $10$ steps from
       $x_0 = 0.5$, once with $\eta = 0.125$ and once with $\eta = 0.1$.
       What happens in each run? Why do the two step sizes behave
       differently? What does the difference imply for the probability-zero
       argument of [Kinks in a Network](#subsec_mdl-nonsmooth-training) in
       floating-point arithmetic?
1. <a id="ex_mdl-single-variable-calculus-quartic-descent" name="ex_mdl-single-variable-calculus-quartic-descent"></a>**Quartic descent.** ● The minimum of $f(x) = x^4/4$ is flat, since
   $f''(0) = 0$. Gradient descent [Eq. 34.1.4](#eq_mdl-gd-loop) on $f$ reads
   $x_{t+1} = x_t - \eta x_t^3$.
    1. Using problem
       [Smoothness of the logistic loss](#ex_mdl-single-variable-calculus-logistic-smoothness)a, find
       the smallest $L$ for which $f'$ is $L$-Lipschitz on $[-R, R]$. Which
       starting points $x_0$ does the descent lemma [Eq. 34.1.6](#eq_mdl-descent)
       cover for a given $\eta$? Why does no fixed $\eta$ cover all of them?
    1. Show that the iterates converge to $0$ if $\eta x_0^2 < 2$ and
       diverge if $\eta x_0^2 > 2$. What happens at $\eta x_0^2 = 2$? Compare
       this threshold with the starting points covered in (a).
    1. Show that $1/x_{t+1}^2 = 1/x_t^2 + 2\eta + O(x_t^2)$, and conclude that
       $x_t^2 \approx 1/(x_0^{-2} + 2\eta t)$. Check the prediction for
       $\eta = 0.1$ and $x_0 = 1$ at $t = 10$, $100$, and $1000$. How does
       this rate compare with gradient descent on $x^2$, and with Newton's
       method on $x^4/4$ in problem
       [Newton at degenerate minima](#ex_mdl-single-variable-calculus-newton-degenerate)b?
1. <a id="ex_mdl-single-variable-calculus-central-differences" name="ex_mdl-single-variable-calculus-central-differences"></a>[code] **Central differences.** ● The forward difference
   $D_+f(x)=\frac{f(x+\epsilon)-f(x)}{\epsilon}$ and the central difference
   $D_0f(x)=\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}$ both approximate
   $f'(x)$.
    1. Use the Lagrange remainder [Eq. 34.1.5](#eq_mdl-lagrange) to show
       $D_+f(x)-f'(x)=\tfrac12f''(\xi)\,\epsilon$ and
       $D_0f(x)-f'(x)=\tfrac16f'''(\xi')\,\epsilon^2$ for some $\xi$, $\xi'$
       near $x$, where $f$ is three times continuously differentiable (the
       continuity of $f'''$ merges two remainder points into one). Expand
       $f(x\pm\epsilon)$ to the needed order and subtract.
    1. For $f(x)=x^2+1701(x-4)^3$ at $x=4$, show that the two errors are
       $\epsilon+1701\epsilon^2$ and $1701\epsilon^2$. At $\epsilon=0.1$ they
       are $17.11$ and $17.01$, nearly equal. The central difference raises the
       order of the error, which helps only once $\epsilon$ is small. At which $\epsilon$ is the central error a
       hundred times smaller than the forward one?

   In floating point, rounding puts a floor under $\epsilon$. The
   gradient-check exercise of [Section 34.3](#sec_mdl-chain-rule-graphs)
   balances it against the truncation error of (a).
1. [code] **Gradient descent past $2/L$.** ●● On $f(x) = x^2$, every step
   size $\eta > 2/L$ diverges. On other functions, gradient descent past this
   threshold can settle into an oscillation instead (Chen & Bruna, 2023),
   a one-dimensional version of the edge of stability
   (Cohen et al., 2021). Let $x^\star$ be a local minimizer of a
   four times continuously differentiable $f$ with $f''(x^\star) > 0$, and
   write $T(x) = x - \eta f'(x)$ for one step of [Eq. 34.1.4](#eq_mdl-gd-loop).
    1. Use [Eq. 34.1.3](#eq_mdl-mvt) to show that iterates that start close enough
       to $x^\star$ converge to it if $\eta < 2/f''(x^\star)$. Show that if
       $\eta > 2/f''(x^\star)$, every iterate in some neighborhood of
       $x^\star$, other than $x^\star$ itself, is followed by one farther
       from $x^\star$.
    1. A period-2 orbit is a pair $a \neq b$ with $T(a) = b$ and $T(b) = a$.
       Show that for every period-2 orbit there is a point $\xi$ strictly
       between $a$ and $b$ with $f''(\xi) = 2/\eta$.
    1. Let $\eta = (1 + \delta)\,2/f''(x^\star)$ with a small $\delta > 0$.
       Expand $T(T(x))$ around $x^\star$ to third order, and show that a
       period-2 orbit near $x^\star$ exists and attracts nearby iterates if

       $$3 f'''(x^\star)^2 - f''(x^\star)\, f''''(x^\star) > 0.$$

       Derive the half-width $|a - b|/2$ of the orbit to leading order in
       $\delta$.
    1. Run gradient descent on the double well
       $f(x) = \tfrac14 (x^2 - 1)^2$ from $x_0 = 0.5$ for $5000$ steps for
       each step size $\eta \in [0.9, 1.5]$, and plot the last $100$
       iterates against $\eta$. Compare the half-width of the orbit near
       $\eta = 1$ with (c). Compare the range of $\eta$ with a stable
       period-2 orbit with the range $1 < \eta < \sqrt{4.5} - 1$ in which
       Chen & Bruna (2023) prove convergence to the orbit from almost
       every $0 < x_0 < 1$.
    1. Predict from (c) what gradient descent with $\eta = 2.02$ does on
       $\log\cosh x$ and on $x^2/2 + x^4/4$, both of which have
       $x^\star = 0$ and $f''(x^\star) = 1$. Confirm the predictions by
       running both from $x_0 = 0.01$ for $500$ steps.

[Discussions](https://d2l.discourse.group/t/1088)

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

[Section 1.4](06_chapter_preliminaries.md#sec_calculus) already stated the differentiation rules and put the
gradient to work. Here we supply the foundations, much as
[Section 34.1](#sec_mdl-single_variable_calculus) did for one variable: we prove when
the linear approximation holds and how second derivatives classify critical
points. Two results carry the entire section: the multivariable linear model
and the second-derivative test. The short subsection on tangent planes and the
closing material on Lagrange multipliers can safely be skipped on a first
reading. Throughout, we will test each idea on a running example: the
two-variable log-sum-exp function $f(x, y) = \log(e^x + e^y)$ evaluated at
$(0, \log 2)$. Its gradient will turn out to be the familiar softmax.

### Partial Derivatives and the Gradient <a id="partial-derivatives-and-the-gradient" name="partial-derivatives-and-the-gradient"></a>

#### Partial Derivatives <a id="partial-derivatives" name="partial-derivatives"></a>

If we freeze every weight except $w_1$, the loss becomes a function of a
single variable. Its ordinary derivative is the *partial derivative*
$\partial\ell/\partial w_1$ from [Section 1.4](06_chapter_preliminaries.md#sec_calculus): geometrically, it is
the slope of the one-dimensional slice of the graph of $\ell$ obtained by
varying only $w_1$. Just as in single-variable calculus, this slope predicts
the effect of a small change $\epsilon_1$ in $w_1$ alone,

$$\ell(w_1+\epsilon_1, w_2, \ldots, w_N) \approx \ell(w_1, w_2, \ldots, w_N) + \epsilon_1 \frac{\partial \ell}{\partial w_1}(w_1, w_2, \ldots, w_N).$$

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
\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \Lambda(\boldsymbol{\epsilon}) + o(\|\boldsymbol{\epsilon}\|),
$$

<p align="right">(34.2.2)</p>

<a id="eq_mdl-differentiable" name="eq_mdl-differentiable"></a>

where $o(\|\boldsymbol{\epsilon}\|)$ denotes any remainder that, when divided
by $\|\boldsymbol{\epsilon}\|$, tends to zero as
$\boldsymbol{\epsilon} \to \mathbf{0}$.

Whenever such a linear map $\Lambda$ exists, the partial derivatives determine
it completely. Setting $\boldsymbol{\epsilon} = h\mathbf{e}_i$ in
[Eq. 34.2.2](#eq_mdl-differentiable), dividing both sides by $h$, and letting
$h \to 0$ forces $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$. Because
$\Lambda$ is linear, its action on any joint step $\boldsymbol{\epsilon}$ is
then fixed:

$$
\Lambda(\boldsymbol{\epsilon}) = \Lambda\Bigl(\sum_{i=1}^N \epsilon_i \mathbf{e}_i\Bigr) = \sum_{i=1}^N \epsilon_i \frac{\partial \ell}{\partial w_i} = \boldsymbol{\epsilon} \cdot \nabla_{\mathbf{w}} \ell,
\qquad
\nabla_{\mathbf{w}} \ell = \left[\frac{\partial \ell}{\partial w_1}, \ldots, \frac{\partial \ell}{\partial w_N}\right]^\top.
$$

We call this column vector $\nabla_{\mathbf{w}}\ell$ of partial derivatives
the *gradient* of $\ell$. Substituting it back into
[Eq. 34.2.2](#eq_mdl-differentiable) gives the multivariable linear approximation

$$\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot \nabla_{\mathbf{w}} \ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|).$$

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
$\mathbf{p} = \operatorname{softmax}(x, y)$, with entries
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
is $o(\|\boldsymbol{\epsilon}\|)$, meaning it shrinks faster than
$\|\boldsymbol{\epsilon}\|$. How much faster is it in practice? Before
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

At $\|\boldsymbol{\epsilon}\| \approx 0.03$, the linear model misses the true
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
by $h$, and let $h \to 0$. The $o(\|h\mathbf{u}\|)$ remainder vanishes,
leaving

$$
\lim_{h \to 0} \frac{\ell(\mathbf{w} + h\mathbf{u}) - \ell(\mathbf{w})}{h} = \mathbf{u} \cdot \nabla_{\mathbf{w}} \ell(\mathbf{w}).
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
$\sqrt{2}\,t$ along the diagonal always raises $f$ by $t$. Pointing directly
against the gradient, along $\mathbf{u} = -(1, 2)/\sqrt{5}$, gives the slope
$-(\tfrac13 + \tfrac43)/\sqrt{5} = -\sqrt{5}/3 \approx -0.745$. Finally,
along $\mathbf{u} = (2, -1)/\sqrt{5}$, the slope is
$(\tfrac23 - \tfrac23)/\sqrt{5} = 0$, so to first order $f$ does not change
at all in that direction.

### The Geometry of Gradients <a id="the-geometry-of-gradients" name="the-geometry-of-gradients"></a>

#### Steepest Descent <a id="subsec_mdl-steepest-descent" name="subsec_mdl-steepest-descent"></a>

Gradient descent ([Section 2.1](07_chapter_linear-regression.md#sec_linear_regression)) nudges the parameters a
short distance in the direction along which the loss drops fastest. By
[Eq. 34.2.4](#eq_mdl-directional-derivative), we are looking for the unit vector
$\mathbf{v}$ whose projection $\mathbf{v}\cdot\nabla\ell$ is as negative as
possible. [Section 1.4](06_chapter_preliminaries.md#sec_calculus) identified this direction from the cosine of
the angle between $\mathbf{v}$ and the gradient; the Cauchy–Schwarz inequality
gives an even cleaner proof and confirms that the direction is unique.

**Proposition (steepest ascent and descent).** *At any point where
$\nabla \ell \neq \mathbf{0}$, among all unit vectors $\mathbf{v}$, the
directional derivative $\mathbf{v}\cdot\nabla \ell$ is maximized by
$\mathbf{v} = \nabla\ell/\|\nabla\ell\|$ and minimized by
$\mathbf{v} = -\nabla\ell/\|\nabla\ell\|$. Thus $+\nabla \ell$ is the
direction of steepest ascent and $-\nabla \ell$ is the direction of steepest
descent.*

**Proof.** The Cauchy–Schwarz inequality
([Section 33.1](30_chapter_mdl-linear-algebra.md#sec_mdl-geometry-linear-algebraic-ops)) states that
$|\mathbf{v}\cdot\mathbf{g}| \le \|\mathbf{v}\|\|\mathbf{g}\|$, with equality
if and only if $\mathbf{v}$ and $\mathbf{g}$ are collinear. For a unit vector
$\mathbf{v}$ and $\mathbf{g} = \nabla \ell$, this reads

$$
-\|\nabla \ell\| \;\le\; \mathbf{v}\cdot\nabla \ell \;\le\; \|\nabla \ell\|.
$$

Each bound is attained uniquely by a unit vector collinear with $\nabla \ell$:
the upper bound by $\mathbf{v} = \nabla \ell/\|\nabla \ell\|$ and the lower
bound by $\mathbf{v} = -\nabla \ell/\|\nabla \ell\|$. $\blacksquare$

In our running example at $(0, \log 2)$, the steepest descent direction is
$-(1, 2)/\sqrt{5}$, with slope $-\|\nabla f\| = -\sqrt{5}/3 \approx -0.745$,
the most negative of the three slopes we computed a moment ago. Taking a step
along $-\nabla_{\mathbf{w}} \ell$ gives the familiar gradient-descent update

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta\,\nabla_{\mathbf{w}} \ell(\mathbf{w}).
$$

Notice that the update does not normalize the gradient. Its step length is
$\eta\|\nabla\ell\|$, which naturally shrinks as the gradient gets smaller
near a minimum.

It is easy to overlook that "unit" in the proposition means unit *Euclidean*
length, and that this is a modeling choice rather than a law of nature. If we
instead constrain each coordinate of the step to have magnitude at most one,
the steepest descent step becomes $-\operatorname{sign}(\nabla \ell)$ applied
coordinate by coordinate. At $(0, \log 2)$, that step is $(-1, -1)$, with
slope $-(\tfrac13 + \tfrac23) = -1$. Adaptive optimizers like Adam, which
divide each coordinate of the update by a running estimate of its scale
([Chapter 9](15_chapter_optimization.md#chap_optimization)), behave much more like this sign step than like
Euclidean steepest descent. Exercise
[Steepest descent in other norms](32_chapter_mdl-optimization.md#ex_mdl-gradient-based-optimization-steepest-other-norms) explores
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
$\{\mathbf{x}' : \ell(\mathbf{x}') = c\}$ passing through $\mathbf{x}$.*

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
$e^x\,dx + e^y\,dy = 0$, so the tangent direction at $(0, \log 2)$ is
$(e^y, -e^x) = (2, -1)$. Taking the dot product with the gradient confirms
$(2, -1)\cdot(\tfrac13, \tfrac23) = 0$, the direction of zero slope we found
earlier.

On a contour map, the gradient therefore crosses every contour at a right
angle and points toward higher values. Moreover, if neighboring contours
differ by $\Delta c$ and sit a distance $d$ apart, the slope across them is
roughly $\Delta c/d$, so the gradient is longest wherever the contours are
packed most tightly ([Figure: Contours of a loss $\ell$ (gray) with $\nabla \ell$ at several points](#fig_mdl-cal-gradient-field)).

![Contours of a loss $\ell$ (gray) with $\nabla \ell$ at several points. Each gradient is normal to its contour, points toward larger values, and is longest where the contours are packed most tightly.](img/mdl-cal-gradient-field.svg)

<a id="fig_mdl-cal-gradient-field" name="fig_mdl-cal-gradient-field"></a>

#### Tangent Planes <a id="tangent-planes" name="tangent-planes"></a>

If we drop the error term from the linear approximation
[Eq. 34.2.3](#eq_mdl-nabla_use) and write the predicted height as $z$, we obtain the
*tangent plane* to the graph of $f$ at $\mathbf{x}_0$,

$$
z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0).
$$

<p align="right">(34.2.5)</p>

<a id="eq_mdl-tangent_plane" name="eq_mdl-tangent_plane"></a>

For our running example at $(0, \log 2)$, this plane is
$z = \log 3 + \tfrac13 x + \tfrac23 (y - \log 2)$. Rewriting
[Eq. 34.2.5](#eq_mdl-tangent_plane) as
$\nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$
shows immediately that the vector $[\nabla f(\mathbf{x}_0), -1]^\top$ is
normal to the tangent plane in $(\mathbf{x}, z)$-space. Dropping its height
coordinate leaves $\nabla f(\mathbf{x}_0)$, which is the normal to the level
curve in the base plane ([Figure: A surface $z = f(\mathbf{x})$ (blue) with its tangent plane at a…](#fig_mdl-tangent-plane)).

![A surface $z = f(\mathbf{x})$ (blue) with its tangent plane at a point (orange). The vector $[-\nabla f, 1]$, the negative of $[\nabla f, -1]$, is normal to the plane (black arrow). Dropping the height coordinate leaves a multiple of $\nabla f$, which on the base plane (orange arrow) is normal to the level curve through the point (black).](img/mdl-cal-tangent-plane.svg)

<a id="fig_mdl-tangent-plane" name="fig_mdl-tangent-plane"></a>

#### Critical Points <a id="critical-points" name="critical-points"></a>

Deep learning losses are far too complicated to minimize in closed form, yet
the linear model still gives a necessary condition that every minimum must
obey, and gradient descent comes to rest right where this condition holds.
Throughout this discussion, suppose $f$ is defined on all of $\mathbb{R}^n$
and differentiable at $\mathbf{x}_0$.

If $\nabla f(\mathbf{x}_0) \neq \mathbf{0}$, we can step against it by setting
$\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x}_0)$ with $\eta > 0$. By
[Eq. 34.2.3](#eq_mdl-nabla_use), the resulting change in $f$ is
$-\eta\|\nabla f(\mathbf{x}_0)\|^2 + o(\eta)$, which is strictly negative for
every sufficiently small $\eta$. Thus $\mathbf{x}_0$ cannot be a local
minimum; repeating the argument with $+\eta$ shows it cannot be a local
maximum either. Therefore, **at any local minimum or maximum,
$\nabla f(\mathbf{x}_0) = \mathbf{0}$.** Points where the gradient vanishes
are called *critical points*. This first-order condition is necessary, not
sufficient, and the next example shows what else we need to be sure we have
found a global extremum.

Consider $\psi(x, y) = x e^{-x^2-y^2}$, a surface with a positive hill for
$x > 0$ and a matching negative pit for $x < 0$. Its partial derivatives are

$$
\frac{\partial \psi}{\partial x} = (1 - 2x^2)\,e^{-x^2-y^2}, \qquad
\frac{\partial \psi}{\partial y} = -2xy\,e^{-x^2-y^2}.
$$

Setting the second partial to zero forces either $x = 0$ or $y = 0$. Since
$x = 0$ makes the first partial equal to $e^{-y^2} \neq 0$, we must have
$y = 0$, and then $1 - 2x^2 = 0$ gives $x = \pm 1/\sqrt{2}$. The two critical
points have values
$\psi(\mp 1/\sqrt{2}, 0) = \mp e^{-1/2}/\sqrt{2} \approx \mp 0.4289$.

To conclude that $(-1/\sqrt{2}, 0)$ is the *global* minimum, however, we also
need to know that a global minimum exists at all. Outside the disc of radius
$R = 2$, the exponential decay forces $|\psi| \le R e^{-R^2} < 0.04$, whereas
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
\frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial}{\partial x_i}\left(\frac{\partial f}{\partial x_j}\right),
$$

which we collect into the *Hessian* matrix

$$\mathbf{H}_f(\mathbf{x}) = \begin{bmatrix} \frac{\partial^2 f}{\partial x_1 \partial x_1} & \cdots & \frac{\partial^2 f}{\partial x_1 \partial x_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial^2 f}{\partial x_n \partial x_1} & \cdots & \frac{\partial^2 f}{\partial x_n \partial x_n} \\ \end{bmatrix}.$$

<p align="right">(34.2.6)</p>

<a id="eq_mdl-hess_def" name="eq_mdl-hess_def"></a>

Entry $(i, j)$ measures how fast the $j$-th slope changes as we move along
coordinate $x_i$. The Hessian is also written $\nabla^2 f$, and when the
function and point are clear from context we simply write $\mathbf{H}$.

For log-sum-exp, let us write $(x_1, x_2) = (x, y)$ and differentiate the
softmax entries $p_i = e^{x_i}/(e^{x_1}+e^{x_2})$ once more. Applying the
quotient rule gives $\partial p_i/\partial x_j = p_i\delta_{ij} - p_ip_j$,
where $\delta_{ij}$ is $1$ when $i = j$ and $0$ otherwise. In matrix form,

$$
\begin{aligned}
\mathbf{H}_f &= \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top, \\
\mathbf{H}_f(0, \log 2) &= \begin{bmatrix} \tfrac13 - \tfrac19 & -\tfrac29 \\ -\tfrac29 & \tfrac23 - \tfrac49 \end{bmatrix} = \frac{2}{9}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}.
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
([Section 33.3](30_chapter_mdl-linear-algebra.md#sec_mdl-eigendecompositions)), which makes the second-derivative
test possible.

**Proposition (symmetry of the Hessian; Clairaut–Schwarz).** *Suppose the first
partial derivatives of $f$ and the mixed partials
$\frac{\partial^2 f}{\partial x_i \partial x_j}$ and
$\frac{\partial^2 f}{\partial x_j \partial x_i}$ exist near $\mathbf{x}$, and
suppose the mixed partials are continuous at $\mathbf{x}$. Then*

$$
\frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x}) = \frac{\partial^2 f}{\partial x_j \partial x_i}(\mathbf{x}).
$$

*When this holds for all $i, j$, the Hessian is symmetric:
$\mathbf{H}_f = \mathbf{H}_f^\top$.*

**Proof.** The idea is to realize both mixed partials as limits of the *same*
quantity, the symmetric second difference

$$
\Delta_h = \frac{f(\mathbf{x}+h\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+h\mathbf{e}_i) - f(\mathbf{x}+h\mathbf{e}_j) + f(\mathbf{x})}{h^2},
$$

<p align="right">(34.2.8)</p>

<a id="eq_mdl-second-difference" name="eq_mdl-second-difference"></a>

which is visibly unchanged if we swap $i$ and $j$. Our task is to express
$\Delta_h$ as a mixed partial evaluated at a nearby point. Define the
one-variable function
$\varphi(t) = f(\mathbf{x}+t\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+t\mathbf{e}_i)$,
so that $h^2\Delta_h = \varphi(h)-\varphi(0)$. Applying the mean value theorem
([The Mean Value Theorem](#sec_mdl-mvt)) twice, first to $\varphi$ and then along $x_j$ to the
difference of first partials inside $\varphi'$, gives numbers $\tau$ and
$\sigma$ between $0$ and $h$ such that

$$
\begin{aligned}
\varphi(h)-\varphi(0) &= h\,\varphi'(\tau)
= h\Bigl[\frac{\partial f}{\partial x_i}(\mathbf{x}+\tau\mathbf{e}_i+h\mathbf{e}_j) - \frac{\partial f}{\partial x_i}(\mathbf{x}+\tau\mathbf{e}_i)\Bigr] \\
&= h^2\,\frac{\partial^2 f}{\partial x_j \partial x_i}(\mathbf{x}+\tau\mathbf{e}_i+\sigma\mathbf{e}_j).
\end{aligned}
$$

Thus
$\Delta_h = \frac{\partial^2 f}{\partial x_j \partial x_i}(\boldsymbol{\xi}_h)$
at a point $\boldsymbol{\xi}_h$ inside the square with corners $\mathbf{x}$
and $\mathbf{x} + h\mathbf{e}_i + h\mathbf{e}_j$, at distance at most
$\sqrt{2}\,|h|$ from $\mathbf{x}$. Swapping the roles of $i$ and $j$ leaves
$\Delta_h$ unchanged and yields
$\Delta_h = \frac{\partial^2 f}{\partial x_i \partial x_j}(\boldsymbol{\xi}'_h)$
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
$f(x_1, x_2) = a + b_1x_1 + b_2x_2 + c_{11}x_1^{2} + c_{12}x_1x_2 + c_{22}x_2^{2}$.
Evaluating its value, gradient, and Hessian [Eq. 34.2.6](#eq_mdl-hess_def) at the
origin gives

$$
f(0,0) = a, \qquad
\nabla f (0,0) = \begin{bmatrix}b_1 \\ b_2\end{bmatrix}, \qquad
\mathbf{H}_f (0,0) = \begin{bmatrix}2 c_{11} & c_{12} \\ c_{12} & 2c_{22}\end{bmatrix},
$$

and assembling these pieces recovers the polynomial exactly:
$f(\mathbf{x}) = f(\mathbf{0}) + \nabla f(\mathbf{0}) \cdot \mathbf{x} + \tfrac12\mathbf{x}^\top \mathbf{H}_f(\mathbf{0})\, \mathbf{x}$.
The factor of $\tfrac12$ simply cancels the factor of $2$ produced when we
differentiate a square.

For a general function $f$, this quadratic is no longer exact, but restricting
$f$ to a line segment shows how accurate it is. Suppose $f$ is twice
continuously differentiable near the segment connecting $\mathbf{x}_0$ to
$\mathbf{x}$. Write the displacement as
$\boldsymbol{\delta} = \mathbf{x} - \mathbf{x}_0$, and consider the
single-variable slice $\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$.
By the linear model [Eq. 34.2.3](#eq_mdl-nabla_use), its first derivative is
$\varphi'(t) = \sum_i \frac{\partial f}{\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i$.
Because each partial derivative in this sum is itself differentiable, applying
the same step once more gives the second derivative:
$\varphi''(t) = \sum_{i,j} \delta_j\frac{\partial^2 f}{\partial x_j\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i = \boldsymbol{\delta}^\top \mathbf{H}_f(\mathbf{x}_0 + t\boldsymbol{\delta})\,\boldsymbol{\delta}$.

Now apply the one-variable Taylor theorem with Lagrange remainder
([The Taylor Polynomial](#subsec_mdl-taylor-series)) of degree one to $\varphi$ between $0$ and $1$: there
is some $\tau \in (0, 1)$ such that
$\varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(\tau)$. Translating
back to $f$ gives

$$
f(\mathbf{x}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top \mathbf{H}_f(\boldsymbol{\xi})\,\boldsymbol{\delta}, \qquad \boldsymbol{\xi} = \mathbf{x}_0 + \tau\boldsymbol{\delta}.
$$

This identity is exact, at the cost of evaluating the Hessian at an unknown
intermediate point $\boldsymbol{\xi}$ on the segment rather than at
$\mathbf{x}_0$. Because the second partials are continuous, replacing
$\mathbf{H}_f(\boldsymbol{\xi})$ by $\mathbf{H}_f(\mathbf{x}_0)$ changes the
quadratic term by at most
$\tfrac12\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}_f(\mathbf{x}_0)\|\,\|\boldsymbol{\delta}\|^2 = o(\|\boldsymbol{\delta}\|^2)$.
That yields the *second-order Taylor approximation*:

$$
\begin{aligned}
f(\mathbf{x}) &= f(\mathbf{x}_0) + \nabla f (\mathbf{x}_0) \cdot (\mathbf{x}-\mathbf{x}_0) \\
&\quad + \frac{1}{2}(\mathbf{x}-\mathbf{x}_0)^\top \mathbf{H}_f (\mathbf{x}_0) (\mathbf{x}-\mathbf{x}_0) + o(\|\mathbf{x}-\mathbf{x}_0\|^2).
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
$\mathbf{v}^\top\mathbf{H}\mathbf{v} = \tfrac{d^2}{dt^2}f(\mathbf{x}_0 + t\mathbf{v})\big|_{t=0}$
is the *second directional derivative*: it measures the curvature of the slice
of $f$ along $\mathbf{v}$.

We can now explain the gap left by the linear model in our first code cell.
For the step $\boldsymbol{\epsilon} = (0.01, -0.03)$ from $(0, \log 2)$, the
Hessian [Eq. 34.2.7](#eq_mdl-lse-hessian) predicts a second-order correction of
$\tfrac12\boldsymbol{\epsilon}^\top\mathbf{H}\boldsymbol{\epsilon} = \tfrac19(\epsilon_1 - \epsilon_2)^2 = \tfrac19 (0.04)^2 \approx 1.78 \times 10^{-4}$,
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
base point $\mathbf{x}_0 = (-1, 0)$. From the partial derivatives we computed
earlier, $\psi(-1, 0) = -e^{-1}$ and $\nabla \psi(-1, 0) = (-e^{-1}, 0)$, and
differentiating once more gives $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$.
Substituting these into [Eq. 34.2.9](#eq_mdl-second_taylor) yields the quadratic
model $q(x, y) = e^{-1}\bigl(-1 - (x+1) + (x+1)^2 + y^2\bigr)$. As
[Figure: The surface $z = xe^{-x^2-y^2}$ (blue) and its second-order Taylor…](#fig_mdl-taylor-quadratic) shows, the surface and its quadratic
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
[Newton's Method](#subsec_mdl-newton) introduced in one variable and
[Second-Order Steps and Newton's Method](15_chapter_optimization.md#subsec_gd-newton) develops as a multivariable optimizer.

#### The Second-Derivative Test <a id="subsec_mdl-second-derivative-test" name="subsec_mdl-second-derivative-test"></a>

At a critical point $\mathbf{x}_0$, the linear term in
[Eq. 34.2.9](#eq_mdl-second_taylor) disappears. Near $\mathbf{x}_0$, the function
therefore behaves like its quadratic term up to an error of
$o(\|\mathbf{x} - \mathbf{x}_0\|^2)$, so whether $f$ rises or falls as we
move away in a direction $\mathbf{v}$ is governed by the sign of
$\mathbf{v}^\top\mathbf{H}\mathbf{v}$, provided that curvature is nonzero.

The eigenvalues of $\mathbf{H}$ organize these signs cleanly. Because
$\mathbf{H}$ is symmetric, the spectral theorem
([Section 33.3](30_chapter_mdl-linear-algebra.md#sec_mdl-eigendecompositions)) guarantees an orthonormal basis of
eigenvectors $\mathbf{q}_i$ with real eigenvalues $\lambda_i$. Expanded in
this basis, the quadratic form becomes a simple weighted sum of squares:

$$
\mathbf{v}^\top \mathbf{H}\mathbf{v} = \sum_{i=1}^n \lambda_i \,(\mathbf{q}_i^\top \mathbf{v})^2.
$$

<p align="right">(34.2.10)</p>

<a id="eq_mdl-quadform-eig" name="eq_mdl-quadform-eig"></a>

From this formula we can read the local geometry at a glance. If every
$\lambda_i > 0$, the curvature is strictly positive in every direction and is
at least $\lambda_{\min}\|\mathbf{v}\|^2$. If the eigenvalues have mixed
signs, the surface bends upward along some eigenvectors and downward along
others.

**Proposition (second-order conditions).** *Let $f$ be twice continuously
differentiable near a critical point $\mathbf{x}_0$, and write
$\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$.*

1. *If $\mathbf{x}_0$ is a local minimum, then $\mathbf{H} \succeq 0$ (all
   eigenvalues are $\ge 0$).*
2. *If $\mathbf{H} \succ 0$ (all eigenvalues are $> 0$), then $\mathbf{x}_0$
   is a strict local minimum.*
3. *If $\mathbf{H}$ has eigenvalues of both signs, then $\mathbf{x}_0$ is
   neither a local minimum nor a local maximum, regardless of any zero
   eigenvalues: it is a saddle point.*

*The corresponding statements for maxima follow by applying the proposition to
$-f$. When $\mathbf{H}$ is singular and semidefinite, neither case 2 nor case
3 applies, and the second-derivative test is inconclusive.*

**Proof.** (1) Suppose instead that $\mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$
for some direction $\mathbf{v}$. The one-variable slice
$\varphi(t) = f(\mathbf{x}_0 + t\mathbf{v})$ has
$\varphi'(0) = \nabla f(\mathbf{x}_0)\cdot\mathbf{v} = 0$ and
$\varphi''(0) = \mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$. By the
single-variable second-derivative test, $\varphi$ has a strict local maximum
at $t = 0$, so $f$ takes values strictly below $f(\mathbf{x}_0)$ arbitrarily
close to $\mathbf{x}_0$, contradicting the assumption that $\mathbf{x}_0$ is a
local minimum.

(2) This is the step that requires care, because we must control the remainder
uniformly in all directions at once. Using the exact Taylor identity with
$\nabla f(\mathbf{x}_0) = \mathbf{0}$, we have
$f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) = \tfrac12 \boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$
for some $\boldsymbol{\xi}$ on the segment from $\mathbf{x}_0$ to
$\mathbf{x}_0 + \boldsymbol{\delta}$. Split the Hessian as
$\mathbf{H}_f(\boldsymbol{\xi}) = \mathbf{H} + \bigl(\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\bigr)$.
By [Eq. 34.2.10](#eq_mdl-quadform-eig), the leading term satisfies
$\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta} \ge \lambda_{\min}\|\boldsymbol{\delta}\|^2$.
By continuity of the second partials,
$\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\| \le \tfrac12\lambda_{\min}$
for all sufficiently small $\boldsymbol{\delta}$. Combining the two bounds
gives
$f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac12\bigl(\lambda_{\min} - \tfrac12\lambda_{\min}\bigr)\|\boldsymbol{\delta}\|^2 = \tfrac14\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$
for every sufficiently small $\boldsymbol{\delta} \neq \mathbf{0}$.

(3) Along an eigenvector with $\lambda > 0$, the slice $\varphi$ satisfies
$\varphi'(0) = 0$ and $\varphi''(0) = \lambda > 0$, so $f$ takes strictly
larger values than $f(\mathbf{x}_0)$ arbitrarily close to $\mathbf{x}_0$. Along
an eigenvector with $\lambda < 0$, it takes strictly smaller values.
$\blacksquare$

Of the three statements, the second is the one to remember, and the only one
whose proof takes real work. Notice also that the inconclusive case is not
just a theoretical footnote: along a zero eigenvector the quadratic model is
completely flat, leaving higher-order terms in charge. For example,
$x^2 + y^4$ and $x^2 - y^4$ share the same Hessian
$\operatorname{diag}(2, 0)$ at the origin, yet the first has a strict minimum
there while the second has a saddle (Exercise
[Flat directions](#ex_mdl-multivariable-calculus-flat) pushes this phenomenon even
further). [Figure: Contours of the quadratic model…](#fig_mdl-cal-second-derivative-test) illustrates all four
cases on the quadratic models from our running examples.

![Contours of the quadratic model $\tfrac12\mathbf{v}^\top\mathbf{H}\mathbf{v}$ (gray), its eigenvector directions with their eigenvalues (dashed), and descent arrows $-\mathbf{H}\mathbf{v}$ (red). (a) $\mathbf{H}\succ 0$: a minimum, every descent arrow points in. (b) $\mathbf{H}\prec 0$: a maximum. (c) Indefinite: a saddle; descent flows in along one eigenvector and out along the other. (d) Singular and semidefinite: the quadratic model is flat along the zero eigenvector, and second order is inconclusive.](img/mdl-cal-second-derivative-test.svg)

<a id="fig_mdl-cal-second-derivative-test" name="fig_mdl-cal-second-derivative-test"></a>

In [Figure: Contours of the quadratic model…](#fig_mdl-cal-second-derivative-test), panel (a) shows the Hessian
of $\psi$ at $(-1/\sqrt{2}, 0)$, which equals
$e^{-1/2}\operatorname{diag}(2\sqrt{2}, \sqrt{2})$, while panel (b) shows its
negative at $(+1/\sqrt{2}, 0)$. Panel (c) shows the origin of
$x^4 + y^4 - 4xy$, whose Hessian is
$\left(\begin{smallmatrix} 0 & -4 \\ -4 & 0 \end{smallmatrix}\right)$. Panel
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
surface $\{g = c\}$. At a constrained local minimizer $\mathbf{x}^\star$, no
admissible move can decrease $f$ to first order, so
$\mathbf{v}\cdot\nabla f(\mathbf{x}^\star) \ge 0$ for every tangent direction
$\mathbf{v}$. Because $-\mathbf{v}$ is tangent as well, we must have equality:
$\nabla f(\mathbf{x}^\star)$ is orthogonal to every tangent direction. By our
level-set proposition, $\nabla g(\mathbf{x}^\star)$ is also orthogonal to
every tangent direction, which forces the two gradients to align.

**Proposition (Lagrange condition).** *Let $\mathbf{x}^\star$ be a local
minimizer of $f$ on $\{\mathbf{x} : g(\mathbf{x}) = c\}$. Assume that $f$ is
differentiable at $\mathbf{x}^\star$, that $g$ is continuously differentiable
near $\mathbf{x}^\star$, and that $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$.
Then there exists a scalar $\mu$, called the Lagrange multiplier, such that*

$$
\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star).
$$

<p align="right">(34.2.11)</p>

<a id="eq_mdl-lagrange-condition" name="eq_mdl-lagrange-condition"></a>

**Proof.** The proof relies on one geometric fact about the constraint set.
Under the last two hypotheses, $\{g = c\}$ is a smooth surface near
$\mathbf{x}^\star$, and every vector $\mathbf{v}$ satisfying
$\nabla g(\mathbf{x}^\star)\cdot\mathbf{v} = 0$ is the velocity
$\boldsymbol{\gamma}'(0)$ of a differentiable curve $\boldsymbol{\gamma}$
lying in $\{g = c\}$ with $\boldsymbol{\gamma}(0) = \mathbf{x}^\star$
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
tangently, and $\nabla f = (2, 2) = 2\,\nabla g$
([Figure: The closest point of $xy = 1$ to the origin](#fig_mdl-lagrange-tangency)).

![The closest point of $xy = 1$ to the origin. At $(1, 1)$ the circle $x^2+y^2=2$ is tangent to the hyperbola and $\nabla f = (2,2) = 2\nabla g$, so $\mu = 2$; the mirror solution $(-1,-1)$ is off the frame. At a feasible point that is not optimal the two gradients point in different directions, and $\nabla f$ keeps a component along the constraint.](img/mdl-cal-lagrange-tangency.svg)

<a id="fig_mdl-lagrange-tangency" name="fig_mdl-lagrange-tangency"></a>

The hyperbola makes the geometry easy to draw, but the same tool brings us
straight back to our running example. Consider maximizing
$\mathbf{z}\cdot\mathbf{p} - \sum_i p_i\log p_i$ over probability vectors
$\mathbf{p}$ subject to $\sum_i p_i = 1$. Writing out the Lagrange condition
gives $z_i - \log p_i - 1 = \mu$ for each coordinate $i$, which implies
$p_i \propto e^{z_i}$. The optimal distribution is therefore the softmax, and
the maximum value attained is the log-sum-exp ([Section 35.7](32_chapter_mdl-optimization.md#sec_mdl-lagrangian-duality)).

The regularity hypothesis $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ cannot
be dropped: without it, a Lagrange multiplier need not exist at all (Exercise
[Lagrange multipliers and the Rayleigh quotient](#ex_mdl-multivariable-calculus-rayleigh) gives a clean counterexample).
Later, [Section 35.6](32_chapter_mdl-optimization.md#sec_mdl-constrained-optimization-duality) extends this
condition to inequality constraints through the KKT conditions, and
[Section 35.7](32_chapter_mdl-optimization.md#sec_mdl-lagrangian-duality) develops the dual problem.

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
       origin with Hessian $\operatorname{diag}(2, 0)$ there: one with a
       strict local minimum, one with a local minimum that is not strict, and
       one without a local minimum.
    1. The function $f(x, y) = (x - y^2)(x - 2y^2)$ also has Hessian
       $\operatorname{diag}(2, 0)$ at the origin. Show that its restriction
       to every line through the origin has a strict local minimum there.
       Sketch the region of the plane where $f < 0$, and show that the origin
       is nevertheless not a local minimum of $f$. What does this imply for
       testing a critical point by probing the loss along a few directions?
    1. The *monkey saddle* $f(x, y) = x^3 - 3xy^2$ has a critical point at
       the origin. Compute its Hessian there, write $f$ in polar coordinates,
       and find the directions along which $f$ decreases. How does
       $\|\nabla f\|$ scale with the distance to the origin, compared with the
       saddle $x^2 - y^2$? What does this imply for gradient descent started
       near each of the two saddles?

1. <a id="ex_mdl-multivariable-calculus-random-hessians" name="ex_mdl-multivariable-calculus-random-hessians"></a>[code] **Random Hessians.** ● A local minimum requires all $n$ eigenvalues
   of the Hessian to be nonnegative, and a nondegenerate one requires them all
   positive; the section's coin-flip heuristic puts the latter at $2^{-n}$.
   Test this heuristic on random symmetric matrices
   $\mathbf{A} = (\mathbf{G} + \mathbf{G}^\top)/\sqrt{2}$, where the
   $n \times n$ matrix $\mathbf{G}$ has independent standard normal entries.
    1. For $n = 2$, show that $s = (a_{11} + a_{22})/2$,
       $d = (a_{11} - a_{22})/2$, and $a_{12}$ are independent standard normal
       variables, and that $\mathbf{A} \succ 0$ exactly when
       $s > \sqrt{d^2 + a_{12}^2}$. Use the rotational symmetry of the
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
   $\lambda_1 > \lambda_2 > \cdots > \lambda_n > 0$ and orthonormal
   eigenvectors $\mathbf{q}_1, \ldots, \mathbf{q}_n$. A linear network with
   one hidden unit, input weights $\mathbf{v}$, and output weights
   $\mathbf{u}$ maps $\mathbf{x}$ to $\mathbf{u}\mathbf{v}^\top\mathbf{x}$.
   Trained on whitened inputs ($\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{I}$)
   with targets $\mathbf{A}\mathbf{x}$, half its expected squared error is

   $$\ell(\mathbf{u}, \mathbf{v}) = \tfrac12 \|\mathbf{A} - \mathbf{u}\mathbf{v}^\top\|_F^2.$$

   Baldi & Hornik (1989) showed that the local minima of such linear
   networks are global. This problem derives the complete set of critical
   points and compares it with the relation between loss and index that
   Dauphin et al. (2014) measured for nonlinear
   networks; the *index* of a critical point is the fraction of negative
   eigenvalues of its Hessian.
    1. Compute $\nabla_{\mathbf{u}} \ell$ and $\nabla_{\mathbf{v}} \ell$. Show
       that the critical points are the origin and the points
       $\mathbf{u} = \alpha\mathbf{q}_i$,
       $\mathbf{v} = (\lambda_i / \alpha)\mathbf{q}_i$ with $\alpha \neq 0$,
       and compute $\ell$ at each of them.
    1. Compute the eigenvalues of the $2n \times 2n$ Hessian at the balanced
       point $\mathbf{u} = \mathbf{v} = \sqrt{\lambda_i}\,\mathbf{q}_i$ and at
       the origin. (In the eigenvector basis, the Hessian splits into
       $2 \times 2$ blocks, one for each pair of coordinates along
       $\mathbf{q}_j$ in $\mathbf{u}$ and in $\mathbf{v}$.) How many
       eigenvalues are negative at each critical point? Explain the zero
       eigenvalue by a symmetry of $\ell$, and conclude that every local
       minimum is global.
    1. Take $n = 4$, $(\lambda_1, \ldots, \lambda_4) = (4, 3, 2, 1)$, and a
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
   \|\mathbf{x}\|^2 = 1$.
    1. Write the Lagrange condition and show that it reads
       $\mathbf{A}\mathbf{x} = \mu\mathbf{x}$: every constrained critical point
       is a unit eigenvector, and its multiplier is the eigenvalue.
    1. Show that $f(\mathbf{x}) = \mu$ at every constrained critical point.
       Why does a constrained maximum exist? Conclude that the maximum is
       $\lambda_{\max}(\mathbf{A})$ and the minimum $\lambda_{\min}(\mathbf{A})$.
    1. For $\mathbf{A} = \left(\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right)$
       find the maximizers and minimizers and their values, and check at a
       maximizer that the level set of $f$ through it is tangent to the unit
       circle.
    1. Which hypothesis of the Lagrange proposition does
       $g(\mathbf{x}) = \|\mathbf{x}\|^2$ satisfy at every point of the unit
       sphere? Now minimize the linear function $\mathbf{c}^\top\mathbf{x}$,
       $\mathbf{c} \neq \mathbf{0}$, subject to $\|\mathbf{x}\|^2 = 0$. What is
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

These equations define a directed acyclic graph ([Figure: The dependency graph of Eq. 34.3.1: each node represents a variable…](#fig_mdl-chain-1)),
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
f\!\left(u + \epsilon\tfrac{\partial u}{\partial a},\, v + \epsilon\tfrac{\partial v}{\partial a}\right)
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
([Computing Derivatives](#sec_mdl-derivative_table)): we feed the linear change of the inner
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
\frac{\mathrm{d} f}{\mathrm{d} x} = \sum_{\text{directed paths } x \to \cdots \to f} \;\; \prod_{\text{edges on the path}} (\text{edge derivative}).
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
([Figure: The dependency graph of Eq. 34.3.3: the input $y$ reaches $f$ by…](#fig_mdl-chain-2)). Consequently, the input $y$ reaches $f$ along
three distinct paths: $y \to p \to r \to f$, the shortcut $y \to p \to f$, and
$y \to q \to s \to f$. The local edge derivatives are
$\partial f/\partial r = \partial f/\partial p = \partial f/\partial s = 1$,
$\partial r/\partial p = 2p$, $\partial s/\partial q = 2q$,
$\partial p/\partial y = 1$, and $\partial q/\partial y = -1$. Summing the
three path products gives

$$
\begin{aligned}
\frac{\mathrm{d} f}{\mathrm{d} y} &= \underbrace{1 \cdot 2p \cdot 1}_{y \to p \to r \to f} + \underbrace{1 \cdot 1}_{y \to p \to f} + \underbrace{1 \cdot 2q \cdot (-1)}_{y \to q \to s \to f} \\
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
([Section 12.1](18_chapter_recurrent-modern.md#sec_lstm)) or the skip connections in a residual network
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
&= 328\,(20\cdot 2 + 20 \cdot 6) + 328\,(-16 \cdot 2 + 16 \cdot 6) \\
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
\bar{n} = \sum_{\text{children } c \text{ of } n} \bar{c}\,\frac{\partial c}{\partial n}.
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
all four inputs at once ([Figure: (a) The forward pass records every node value and local edge…](#fig_mdl-cal-backward-sweep)). Let us run this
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
[Section 4.3](09_chapter_multilayer-perceptrons.md#sec_backprop) applies to multilayer perceptrons. Every modern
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
[Section 34.4](#sec_mdl-matrix-calculus).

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

   $$h_i = \tanh(w_i x + b_i) \quad (i = 1, 2), \qquad f = v_1 h_1 + v_2 h_2, \qquad \ell = \tfrac12 (f - t)^2.$$

    1. Draw the dependency graph of $\ell$. In plain Python, write a forward
       pass that stores every intermediate value and a backward pass that
       returns the partial derivatives of $\ell$ with respect to all six
       parameters $w_1, b_1, w_2, b_2, v_1, v_2$. Check them against
       automatic differentiation at $x = 1.5$, $t = 0.5$, and
       $(w_1, b_1, w_2, b_2, v_1, v_2) = (0.5, 0, -1, 0.2, 1, -0.5)$.
       Which intermediate derivative does every one of the six partials
       reuse?
    1. Set $w_1 = 5$ and $x = 2$, keeping the other values. Compute
       $\partial \ell / \partial w_1$ with the plain-Python backward pass
       and explain its size from the product of edge derivatives along its
       path. Compare it with the value that automatic differentiation returns
       in single precision, and explain the difference. What does this imply
       for training a unit whose pre-activation is large?
    1. Set $w_1 = w_2$, $b_1 = b_2$, and $v_1 = v_2$. Show from the backward
       pass that both units receive identical gradients, so that gradient
       descent keeps them identical at every step. What does this imply for
       the initialization of hidden units?

1. **Paths through a residual stack.** ● In a one-dimensional model of the
   residual networks of [Section 7.4](12_chapter_convolutional-modern.md#sec_resnet), scalar blocks compute
   $x_{l+1} = x_l + g_l(x_l)$ for $l = 0, \ldots, m-1$ with differentiable
   functions $g_l$.
    1. Use the chain rule to write $\partial x_m / \partial x_0$ as a product
       of $m$ factors.
    1. Expand the product and match each term to a directed path from $x_0$
       to $x_m$ in the dependency graph. How many paths are there, and how
       many of them pass through exactly $k$ of the functions $g_l$? Compare
       the number of paths with the number of multiplications that a
       backward pass needs to compute $\partial x_m / \partial x_0$.
    1. For a trained network of $m = 54$ residual blocks,
       Veit et al. (2016) found that almost all of the
       gradient flows along the paths through $5$ to $17$ blocks. What
       fraction of all paths are these? Now assume that
       $g_l'(x_l) = c > 0$ for every block. Which value of $c$ makes the
       paths through about $11$ blocks contribute the most to
       $\partial x_m / \partial x_0$, and what share of the derivative do the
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
       $\varepsilon_{\textrm{mach}} |f| / h$, where the machine epsilon
       $\varepsilon_{\textrm{mach}}$ is about $2.2 \times 10^{-16}$ for
       `float64` and $1.2 \times 10^{-7}$ for `float32`. By which factors
       should the best $h$ and the smallest relative error change from
       `float64` to `float32`? Compare the predicted factors with the plot.
    1. Which tolerance on the relative error can a `float32` gradient check
       use without rejecting a correct backward pass? Why are gradient
       checks run in double precision?
    1. Why does the `float32` estimate become exactly zero for the smallest
       values of $h$?

[Discussions](https://d2l.discourse.group/t/36877)

## Matrix Calculus <a id="sec_mdl-matrix-calculus" name="sec_mdl-matrix-calculus"></a>

In the last two sections we treated a loss as a function of scalar variables.
In [Section 34.2](#sec_mdl-multivariable_calculus) we assembled its gradient as a
column of partial derivatives, and in [Section 34.3](#sec_mdl-chain-rule-graphs) we
computed that column by a backward pass through a graph with one number per
node. A neural network, however, is not written in scalars: each layer maps a
vector to a vector, and its weights form a matrix. What is the derivative of a
loss with respect to a vector or a matrix, and how do we compute it for a whole
layer at once?

A network small enough to work by hand shows what is needed. Consider a network
with two inputs, two ReLU hidden units, and one output,

$$
g(\mathbf x)=\mathbf w_2^\top\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b),\qquad
\mathbf W_1=\begin{pmatrix}1&2\\3&-1\end{pmatrix},\quad
\mathbf b=\begin{pmatrix}0\\-4\end{pmatrix},\quad
\mathbf w_2=\begin{pmatrix}2\\-1\end{pmatrix},
$$

where $\boldsymbol\varphi$ applies $\max(0,\cdot)$ to each entry. At
$\mathbf x=(1,1)$ the pre-activations are $\mathbf W_1\mathbf x+\mathbf b=(3,-2)$,
so the second hidden unit is off, the hidden vector is $(3,0)$, and the output
is $g=6$. A training step raises three questions about this output. First, if
the input moves by a small $\boldsymbol\delta$, the output changes by
$2\delta_1+4\delta_2$, a row of two numbers that is the transpose of the column
gradient. Second, if the weight matrix moves by $\Delta\mathbf W_1$, the output
changes by $2\,\Delta W_{11}+2\,\Delta W_{12}$ and not at all through the
second row, so the derivative with respect to a matrix is itself a matrix,
$\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$. Third, the hidden
layer $\mathbf x\mapsto\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ maps
a vector to a vector. Neither a scalar slope nor a gradient vector describes
its derivative, yet the output depends on $\mathbf W_1$ only through that layer.

Derivatives like these are surprisingly easy to get wrong by hand. If you drop
a transpose on a square weight matrix, the dimensions still match, no error is
raised, and training simply goes astray. Reference tables of matrix derivatives
run to hundreds of entries, yet looking up formulas does little to protect
against that kind of slip.

This section answers all three questions with a single object and a single
principle. The derivative of a vector-valued map is a matrix, the *Jacobian*,
defined as the map's best linear approximation. Composing maps multiplies their
Jacobians, so the derivative of a network becomes a product of matrices, one
per layer. Every gradient a layer needs (linear and quadratic forms, least
squares, matrix products, and softmax) then follows from one method: write down
the first-order change of the function and read off the gradient as its
coefficient. That same method produces the backward pass of each layer used in
[Section 4.3](09_chapter_multilayer-perceptrons.md#sec_backprop), as well as $\mathbf p-\mathbf y$, the classifier
gradient of [The Gradient](08_chapter_linear-classification.md#subsec_softmax_and_derivatives).

Three results are worth remembering: the product of Jacobians
[Eq. 34.4.6](#eq_mdl-jacobian-product), the rule that a gradient always has the shape
of its variable, and the backward rule [Eq. 34.4.9](#eq_mdl-matmul-vjp) for a matrix
product. You can skip the proof of the chain rule on a first reading, but not
the differential method ([The Differential Method](#subsec_mdl-differential-method)), since
everything that follows relies on it.

We use the following imports throughout this section.

<a id="mdl-matrix-calculus-matrix-calculus" name="mdl-matrix-calculus-matrix-calculus"></a>

```python
import numpy as np
import torch
```

### The Jacobian <a id="subsec_mdl-jacobian" name="subsec_mdl-jacobian"></a>

#### The Best Linear Approximation <a id="the-best-linear-approximation" name="the-best-linear-approximation"></a>

Near $\mathbf x=(1,1)$ the hidden layer of our network is affine, so its
linear approximation is exact there and leaves no error to study. Let us
therefore begin with a curved map that we will reuse as a running example here
and in the next section, returning to the network once the definition is in
place:

$$
\mathbf f(x,y)=\begin{pmatrix}x+\sin y\\ y+x^2/2\end{pmatrix},\qquad
\mathbf x_0=(0.5,\ 0.5).
$$

At $\mathbf x_0$, the map evaluates to $\mathbf f(\mathbf x_0)=(0.9794,\ 0.6250)$.
Each of the two outputs has two partial derivatives:
$\partial f_1/\partial x=1$, $\partial f_1/\partial y=\cos y=0.8776$,
$\partial f_2/\partial x=x=0.5$, and $\partial f_2/\partial y=1$. We arrange
these four numbers in a matrix with one row per output and one column per
input,

$$
\mathbf J(\mathbf x_0)=\begin{pmatrix}1&\cos 0.5\\0.5&1\end{pmatrix}
=\begin{pmatrix}1&0.8776\\0.5&1\end{pmatrix}.
$$

Column $j$ records how both outputs respond when input $j$ moves. This matrix
is the derivative of $\mathbf f$ at $\mathbf x_0$, in the sense that
$\mathbf f(\mathbf x_0+\boldsymbol\delta)\approx\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$
for small $\boldsymbol\delta$, and no other matrix approximates $\mathbf f$ as
closely.

In one variable, the derivative is the slope of the best straight-line fit,
$f(x+\delta)\approx f(x)+f'(x)\,\delta$. The vector-valued generalization rests
on the same local approximation. We say that $\mathbf f:\mathbb R^n\to\mathbb R^m$
is *differentiable* at $\mathbf x$ if there is a matrix
$\mathbf J\in\mathbb R^{m\times n}$ such that

$$
\mathbf f(\mathbf x+\boldsymbol\delta)
   = \mathbf f(\mathbf x) + \mathbf J\,\boldsymbol\delta + o(\|\boldsymbol\delta\|),
$$

<p align="right">(34.4.1)</p>

<a id="eq_mdl-jacobian-linearization" name="eq_mdl-jacobian-linearization"></a>

meaning that the error of the linear model $\mathbf f(\mathbf x)+\mathbf J\boldsymbol\delta$
divided by $\|\boldsymbol\delta\|$ tends to zero as $\boldsymbol\delta\to\mathbf 0$.
Whenever such a matrix exists, it is unique. We call it the *Jacobian*
$\mathbf J_{\mathbf f}(\mathbf x)$, and its entries are simply the partial
derivatives:

$$
[\mathbf J_{\mathbf f}]_{ij} = \frac{\partial f_i}{\partial x_j}.
$$

<p align="right">(34.4.2)</p>

<a id="eq_mdl-jacobian-entries" name="eq_mdl-jacobian-entries"></a>

To see why, substitute the perturbation $\boldsymbol\delta=t\,\mathbf e_j$ (a
small step along coordinate axis $j$) into [Eq. 34.4.1](#eq_mdl-jacobian-linearization)
and look at component $i$. Dividing by $t$ and letting $t\to0$ leaves
$\partial f_i/\partial x_j$ in the $(i,j)$ slot, regardless of which matrix
$\mathbf J$ we started with. The partial derivatives therefore supply the
entries of $\mathbf J$, while the linear approximation is what defines it.

The existence of partial derivatives alone does not guarantee
differentiability. Consider the function $f(x,y)=2xy/(x^2+y^2)$ with
$f(0,0)=0$ from [Differentiability and the Gradient](#subsec_mdl-gradient): both partials are $0$ at the
origin, yet $f$ equals $1$ everywhere along the diagonal $x=y$. The only
candidate Jacobian is the zero row vector, whose approximation error along the
diagonal remains $1$ no matter how small $\boldsymbol\delta$ is, so $f$ has no
Jacobian at the origin. Continuity of the partial derivatives is sufficient to
rule out such behavior: if every partial $\partial f_i/\partial x_j$ exists in
a neighborhood of $\mathbf x$ and is continuous at $\mathbf x$, then $\mathbf f$
is differentiable at $\mathbf x$ (Rudin, 1976).

[Figure: A differentiable map is locally its Jacobian](#fig_mdl-cal-jacobian-ellipse) illustrates the definition geometrically:
near $\mathbf x_0$, the map acts like its Jacobian. A circle of radius $r$
around $\mathbf x_0$ maps nearly onto the ellipse
$\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ ($\|\boldsymbol\delta\|=r$),
whose semi-axes are $r$ times the singular values of $\mathbf J$ (as shown in
[Section 33.5](30_chapter_mdl-linear-algebra.md#sec_mdl-svd-low-rank), any matrix maps the unit circle to an ellipse
with these semi-axes). Here the singular values are $1.706$ and $0.329$, so the
circle of radius $0.35$ becomes an ellipse with semi-axes $0.60$ and $0.12$.
The largest gap between the true image and the ellipse is $0.061$ at $r=0.35$
and $0.015$ at $r=0.175$: halving the radius cuts the gap fourfold.

![A differentiable map is locally its Jacobian. Two circles of radius $0.35$ and $0.175$ around $\mathbf x_0=(0.5,0.5)$ (left) and their images under $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ (right, blue) against the ellipses $\mathbf f(\mathbf x_0)+\mathbf J(\mathbf x_0)\boldsymbol\delta$ (orange, dashed). The semi-axes of each ellipse are the radius times the singular values $1.71$ and $0.33$ of $\mathbf J$. Halving the radius cuts the largest gap between image and ellipse from $0.061$ to $0.015$, the $o(\|\boldsymbol\delta\|)$ remainder.](img/mdl-cal-jacobian-ellipse.svg)

<a id="fig_mdl-cal-jacobian-ellipse" name="fig_mdl-cal-jacobian-ellipse"></a>

The definition guarantees that the error of the linear model divided by
$\|\boldsymbol\delta\|$ tends to zero, but it does not say how fast. Let us
shrink a perturbation tenfold at a time and inspect that ratio.

<a id="matrix-calculus-autodiff-jacobian-finite-diff" name="matrix-calculus-autodiff-jacobian-finite-diff"></a>

```python
def f(v):                                   # the running map, R^2 -> R^2
    x, y = v
    return np.array([x + np.sin(y), y + x**2 / 2])

def J(v):                                   # its Jacobian, entry by entry
    x, y = v
    return np.array([[1.0, np.cos(y)], [x, 1.0]])

x0 = np.array([0.5, 0.5])
for s in [1, 0.1, 0.01, 0.001]:
    delta = s * np.array([0.2, 0.1])
    err = np.linalg.norm(f(x0 + delta) - f(x0) - J(x0) @ delta)
    print(f'|delta| = {np.linalg.norm(delta):.1e}   '
          f'error / |delta| = {err / np.linalg.norm(delta):.1e}')
```

The ratio drops from $0.09$ to $0.009$, $0.0009$, and $0.00009$. It tends to
zero, confirming the $o(\|\boldsymbol\delta\|)$ remainder in the definition.
Notice that it also falls tenfold for every tenfold reduction in
$\|\boldsymbol\delta\|$, which means the error itself falls a hundredfold and
is $O(\|\boldsymbol\delta\|^2)$. The definition promises only the first
property; the faster quadratic decay holds because $\mathbf f$ has continuous
second derivatives.

#### Gradients, Hessians, and the Shape of a Derivative <a id="gradients-hessians-and-the-shape-of-a-derivative" name="gradients-hessians-and-the-shape-of-a-derivative"></a>

Both the gradient and the Hessian from [Section 34.2](#sec_mdl-multivariable_calculus)
are special cases of the Jacobian. Viewing them this way settles a shape
question that arises in every hand derivation: whether a derivative is a row or
a column, and how a derivative with respect to a matrix should be arranged.

For a scalar-valued function $f:\mathbb R^n\to\mathbb R$ ($m=1$), the Jacobian
is a single row, $\partial f/\partial\mathbf x=[\partial f/\partial x_1,\ldots,\partial f/\partial x_n]$,
and [Eq. 34.4.1](#eq_mdl-jacobian-linearization) becomes the first-order expansion
$f(\mathbf x+\boldsymbol\delta)\approx f(\mathbf x)+(\partial f/\partial\mathbf x)\,\boldsymbol\delta$.
In [Section 34.2](#sec_mdl-multivariable_calculus) we wrote the gradient as a column
vector. The two are simply transposes of each other,

$$
\nabla_{\mathbf x} f = \Bigl(\frac{\partial f}{\partial\mathbf x}\Bigr)^{\!\top},
$$

<p align="right">(34.4.3)</p>

<a id="eq_mdl-grad-is-jacobian-transpose" name="eq_mdl-grad-is-jacobian-transpose"></a>

and we use both in this book, each for its own purpose. Jacobians of
vector-valued maps are $m\times n$, with one row per output, so that the chain
rule below composes cleanly without transposes. Gradients of scalars are column
vectors, $\nabla_{\mathbf x}f$, matching the shape of $\mathbf x$ so an
optimizer can subtract them directly. For our opening network,
$\partial g/\partial\mathbf x=(2,\ 4)$ is a $1\times2$ Jacobian, while
$\nabla_{\mathbf x}g=(2,4)^\top$ is the column gradient.

A scalar function of a matrix $\mathbf W\in\mathbb R^{p\times q}$ needs one
more convention. We define its gradient $\nabla_{\mathbf W}f$ as the
$p\times q$ matrix with entries $\partial f/\partial W_{ij}$, matching the
shape of $\mathbf W$. The first-order expansion then reads

$$
f(\mathbf W+\mathbf E)=f(\mathbf W)+\langle\nabla_{\mathbf W}f,\ \mathbf E\rangle+o(\|\mathbf E\|),
\qquad
\langle\mathbf A,\mathbf B\rangle=\operatorname{tr}(\mathbf A^\top\mathbf B)=\sum_{ij}A_{ij}B_{ij},
$$

<p align="right">(34.4.4)</p>

<a id="eq_mdl-matrix-gradient" name="eq_mdl-matrix-gradient"></a>

where the inner product $\langle\cdot,\cdot\rangle$ multiplies two matrices of
the same shape entry by entry and sums the products, just like the ordinary dot
product of the matrices flattened into vectors. In words, the first-order
change in $f$ is the sum over all entries of "sensitivity times nudge". In our
opening example, $\nabla_{\mathbf W_1}g$ is the $2\times2$ matrix
$\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$, and
$\langle\nabla_{\mathbf W_1}g,\Delta\mathbf W_1\rangle=2\,\Delta W_{11}+2\,\Delta W_{12}$
recovers the change we found earlier. This gives a single sanity check for
every formula in the section: a gradient always has the shape of its variable.
If a derived gradient does not, a transpose is missing.

Differentiating once more brings in the Hessian. The gradient field
$\nabla f:\mathbb R^n\to\mathbb R^n$ is itself a vector-valued map, and its
Jacobian is the matrix of second partials, the Hessian $\mathbf H_f$, whose
entries are $[\mathbf H_f]_{ij}=\partial^2 f/\partial x_i\partial x_j$. Strictly
speaking, $[\mathbf J_{\nabla f}]_{ij}=\partial^2 f/\partial x_j\partial x_i$
takes the two derivatives in the opposite order, but the two agree, and
$\mathbf H_f$ is symmetric, whenever the mixed partials are continuous (the
Clairaut–Schwarz theorem of [Section 34.2](#sec_mdl-multivariable_calculus)).

### The Chain Rule for Jacobians <a id="the-chain-rule-for-jacobians" name="the-chain-rule-for-jacobians"></a>

A neural network is a composition of layers. On a graph of scalars, the chain
rule summed the product of derivatives over every path from an input to an
output ([The Chain Rule as a Sum over Paths](#subsec_mdl-chain-rule-paths)). When the layers are vector-valued
maps, that sum over paths becomes a matrix product.

#### Composition as a Matrix Product <a id="composition-as-a-matrix-product" name="composition-as-a-matrix-product"></a>

**Proposition (chain rule).** *If $\mathbf f:\mathbb R^n\to\mathbb R^p$ is
differentiable at $\mathbf x$ and $\mathbf g:\mathbb R^p\to\mathbb R^m$ is
differentiable at $\mathbf f(\mathbf x)$, then $\mathbf g\circ\mathbf f$ is
differentiable at $\mathbf x$ and*

$$
\mathbf J_{\mathbf g\circ\mathbf f}(\mathbf x)
   = \mathbf J_{\mathbf g}\!\bigl(\mathbf f(\mathbf x)\bigr)\,\mathbf J_{\mathbf f}(\mathbf x).
$$

<p align="right">(34.4.5)</p>

<a id="eq_mdl-jacobian-chain" name="eq_mdl-jacobian-chain"></a>

**Proof.** Write $\mathbf y=\mathbf f(\mathbf x)$, $\mathbf A=\mathbf
J_{\mathbf f}(\mathbf x)$, and $\mathbf B=\mathbf J_{\mathbf g}(\mathbf y)$.
The idea is simply to substitute the linear model for $\mathbf f$ into the
linear model for $\mathbf g$. By [Eq. 34.4.1](#eq_mdl-jacobian-linearization),
$\mathbf f(\mathbf x+\boldsymbol\delta)=\mathbf y+\mathbf A\boldsymbol\delta
+o(\|\boldsymbol\delta\|)$. Calling that displacement
$\boldsymbol\eta=\mathbf A\boldsymbol\delta+o(\|\boldsymbol\delta\|)$ and
passing it to $\mathbf g$ gives

$$
\mathbf g\bigl(\mathbf f(\mathbf x+\boldsymbol\delta)\bigr)
   = \mathbf g(\mathbf y) + \mathbf B\,\boldsymbol\eta + o(\|\boldsymbol\eta\|)
   = \mathbf g(\mathbf y) + \mathbf B\mathbf A\,\boldsymbol\delta + o(\|\boldsymbol\delta\|).
$$

The second equality relies on two facts. First, multiplying an
$o(\|\boldsymbol\delta\|)$ remainder by the fixed matrix $\mathbf B$ leaves it
$o(\|\boldsymbol\delta\|)$. Second, because
$\|\boldsymbol\eta\|\le\|\mathbf A\|\,\|\boldsymbol\delta\|+o(\|\boldsymbol\delta\|)$
is bounded by a constant multiple of $\|\boldsymbol\delta\|$, the remainder
$o(\|\boldsymbol\eta\|)$ from $\mathbf g$ is also $o(\|\boldsymbol\delta\|)$;
this is the one step that is not purely algebraic. The coefficient of
$\boldsymbol\delta$ is therefore a matrix satisfying
[Eq. 34.4.1](#eq_mdl-jacobian-linearization), and by uniqueness it is the Jacobian of
the composite: $\mathbf J_{\mathbf g\circ\mathbf f}=\mathbf B\mathbf A$.
$\blacksquare$

Looking at a single entry of the product recovers the scalar sum over paths:
$[\mathbf B\mathbf A]_{ik}=\sum_j (\partial g_i/\partial y_j)(\partial f_j/\partial x_k)$
sums, over all intermediate variables $y_j$, the product of derivatives along
each path from $x_k$ to $g_i$.

#### The Jacobian of a Network <a id="the-jacobian-of-a-network" name="the-jacobian-of-a-network"></a>

Returning to our opening network, we can view it as a composition of three
maps: the affine transformation $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$, the
ReLU activation $\mathbf h=\boldsymbol\varphi(\mathbf a)$, and the linear
output $g=\mathbf w_2^\top\mathbf h$. The first map is already affine, so its
Jacobian is $\mathbf W_1$; the bias shifts the value without changing the
slope. The ReLU acts on each entry independently, with slope $1$ where $a_i>0$
and $0$ where $a_i<0$, so its Jacobian is the diagonal matrix
$\operatorname{diag}(\mathbf m)$ formed from the *mask* $\mathbf m$ of these
slopes. Finally, the output map has Jacobian $\mathbf w_2^\top$. At
$\mathbf x=(1,1)$, where $\mathbf a=(3,-2)$ and $\mathbf m=(1,0)$, the chain
rule multiplies the three factors:

$$
\mathbf J_g(\mathbf x)=\mathbf w_2^\top\operatorname{diag}(\mathbf m)\,\mathbf W_1
=\begin{pmatrix}2&-1\end{pmatrix}\begin{pmatrix}1&0\\0&0\end{pmatrix}\begin{pmatrix}1&2\\3&-1\end{pmatrix}
=\begin{pmatrix}2&0\end{pmatrix}\begin{pmatrix}1&2\\3&-1\end{pmatrix}
=\begin{pmatrix}2&4\end{pmatrix}.
$$

The mask zeroes out the second entry of $\mathbf w_2^\top$, so the second row
of $\mathbf W_1$ never reaches the output: the weights of an inactive unit
contribute nothing to the derivative ([Figure: The Jacobian of the 2-2-1 ReLU network at $\mathbf x=(1,1)$ is the…](#fig_mdl-cal-relu-net-jacobian)).
The resulting row $(2,4)$ matches the change $2\delta_1+4\delta_2$ from the
opening. At a different input, the mask changes and so does the Jacobian. For
instance, at $\mathbf x=(2,-3)$ the pre-activations are $(-4,5)$, the mask
flips to $(0,1)$, and $\mathbf J_g=(0,\ -1)\,\mathbf W_1=(-3,\ 1)$. Because
ReLU is piecewise linear, a finite difference along each axis reproduces these
entries exactly for any step small enough to keep the mask fixed (exercise
[Jacobian of a ReLU network](#ex_mdl-matrix-calculus-relu-jacobian)).

![The Jacobian of the 2-2-1 ReLU network at $\mathbf x=(1,1)$ is the product of three matrices. The second unit's pre-activation is $-2$, so its mask entry is $0$ and the second row of $\mathbf W_1$ never reaches the output: $\mathbf J_g=\mathbf w_2^\top\operatorname{diag}(1,0)\,\mathbf W_1=(2,\ 4)$.](img/mdl-cal-relu-net-jacobian.svg)

<a id="fig_mdl-cal-relu-net-jacobian" name="fig_mdl-cal-relu-net-jacobian"></a>

Every multilayer perceptron is built from the same two kinds of factors. A
dense layer $\mathbf x\mapsto\mathbf W\mathbf x$ has Jacobian $\mathbf W$. An
elementwise activation $\boldsymbol\varphi(\mathbf x)=(\varphi(x_1),\ldots,\varphi(x_n))$
does not couple distinct coordinates, so its Jacobian is diagonal:
$\mathbf J_{\boldsymbol\varphi}(\mathbf x)=\operatorname{diag}\bigl(\varphi'(x_1),\ldots,\varphi'(x_n)\bigr)$.
This assumes that $\varphi$ is differentiable at every $x_i$; ReLU has no
derivative at $0$, where frameworks supply a fixed value by convention
([Nondifferentiable Points](#sec_mdl-tangent-fails)). A network of depth $K$ is a composition
$\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$, and iterating
[Eq. 34.4.5](#eq_mdl-jacobian-chain) turns its derivative into a single product,

$$
\mathbf J = \mathbf J_K\,\mathbf J_{K-1}\cdots\mathbf J_1,
$$

<p align="right">(34.4.6)</p>

<a id="eq_mdl-jacobian-product" name="eq_mdl-jacobian-product"></a>

with each factor evaluated at the input of its own layer. For alternating dense
layers and activations, this becomes
$\mathbf J=\operatorname{diag}(\boldsymbol\varphi_K')\,\mathbf W_K\cdots
\operatorname{diag}(\boldsymbol\varphi_1')\,\mathbf W_1$: weight matrices
interleaved with diagonal matrices. Because multiplying a vector by a diagonal
matrix simply scales each entry, each activation factor costs $O(n)$
operations rather than $O(n^2)$.

Let us now define the 2-2-1 network in code, which we will reuse later in the
section, and compare the product $\mathbf w_2^\top\operatorname{diag}(\mathbf m)\mathbf W_1$
against the gradient returned by automatic differentiation.

<a id="mdl-matrix-calculus-the-jacobian-of-a-network" name="mdl-matrix-calculus-the-jacobian-of-a-network"></a>

```python
W1, b = torch.tensor([[1.0, 2.0], [3.0, -1.0]]), torch.tensor([0.0, -4.0])
w2, x = torch.tensor([2.0, -1.0]), torch.tensor([1.0, 1.0])

def g(x, W1, b, w2):                         # the 2-2-1 ReLU network
    return w2 @ torch.relu(W1 @ x + b)

m = (W1 @ x + b > 0).float()                 # the ReLU mask
print('by hand    :', (w2 @ torch.diag(m) @ W1).numpy())
print('by autograd:', torch.func.grad(g)(x, W1, b, w2).numpy())
```

Both lines print $(2,4)$, as expected.

The product [Eq. 34.4.6](#eq_mdl-jacobian-product) also tells us how large or small a
derivative can grow through a deep network. When every factor is the same
matrix $\mathbf W$ (as in a recurrent network applying one weight matrix at
every step, ignoring the activations), the product simplifies to $\mathbf W^K$.
For a diagonalizable matrix $\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$
we have $\mathbf W^K=\mathbf V\boldsymbol\Lambda^K\mathbf V^{-1}$, so for large
$K$ its norm grows or shrinks like $|\lambda_{\max}|^K$, where $\lambda_{\max}$
is the eigenvalue of largest magnitude: $0.9^{50}\approx0.005$, whereas
$1.1^{50}\approx117$. This exponential scaling is the vanishing and exploding
gradient problem of deep and recurrent networks
([Section 4.4](09_chapter_multilayer-perceptrons.md#sec_numerical_stability), [Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt)). Keep in mind that
$|\lambda_{\max}|^K$ describes only the long-run rate. When the eigenvectors in
$\mathbf V$ are far from orthogonal, the product can grow for many steps before
eventually decaying ([Transient Growth](30_chapter_mdl-linear-algebra.md#subsec_mdl-transient-growth)), and a product of
distinct factors is governed by singular values rather than eigenvalues
([Products of Jacobians](30_chapter_mdl-linear-algebra.md#subsec_mdl-jacobian-products)).

Notice, however, an important limitation of [Eq. 34.4.6](#eq_mdl-jacobian-product)
for training: it gives the derivative with respect to the *input*. The weight
matrices $\mathbf W_k$ appear in it as fixed factors rather than variables, so
it does not yet tell us how the output changes when a weight changes. Computing
weight gradients requires one more rule per layer, which
[Backward Rules of a Layer](#subsec_mdl-layer-vjp) derives and applies to this same network.

#### The Order of Multiplication <a id="the-order-of-multiplication" name="the-order-of-multiplication"></a>

Because matrix multiplication is associative, we may bracket the product
[Eq. 34.4.6](#eq_mdl-jacobian-product) in any order and obtain the exact same matrix.
Yet different bracketings differ enormously in cost, by a factor that grows
with the width of the network. In training we want the gradient of a scalar
loss $\ell$, so the chain starts on the left with a row vector: the $1\times h$
Jacobian $\mathbf u^\top=\partial\ell/\partial\mathbf h_K$ of the loss with
respect to the last layer's output $\mathbf h_K$. Multiplying from the left
keeps every intermediate result a row vector, so every step is a matrix–vector
product. Multiplying from the right instead forms expensive matrix–matrix
products all the way across until the row vector finally arrives at the end.
The cheap order is the one that keeps every step a matrix–vector product.

A quick operation count makes the gap concrete. Consider
$\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ with shapes $1\times h$,
$h\times h$, $h\times h$, and $h\times n$, taking $h=n=1000$ and recalling that
multiplying a $p\times q$ matrix by a $q\times r$ matrix costs $pqr$
multiplications. From the left, we perform three matrix–vector products for a
total of $h^2+h^2+hn=3\times10^6$ multiplications. From the right, forming
$\mathbf J_2\mathbf J_1$ and then $\mathbf J_3(\mathbf J_2\mathbf J_1)$ costs
$h^2n=10^9$ multiplications each, and the final product with $\mathbf u^\top$
adds $hn=10^6$, totaling $2.001\times10^9$. Three million against two billion
is a factor of about $670$, or $2h/3$
([Figure: Two orders for $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ with…](#fig_mdl-cal-jacobian-chain-order)).

![Two orders for $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ with $h=n=1000$. From the left every intermediate is a $1\times h$ row and every step is a matrix–vector product: $3\times10^6$ multiplications. From the right the first two steps are matrix–matrix products of $10^9$ multiplications each. The shapes, not the depth, decide the cost.](img/mdl-cal-jacobian-chain-order.svg)

<a id="fig_mdl-cal-jacobian-chain-order" name="fig_mdl-cal-jacobian-chain-order"></a>

These two orders correspond to two directions through the network. Multiplying
from the left propagates the sensitivity of the output backward through the
layers, at the cost of one matrix–vector product per layer. Multiplying from
the right is the cheap order when a column vector $\mathbf v$ stands at the
right end of the chain: it propagates a single input direction forward and
yields $\mathbf J\mathbf v$. Algorithms that automate these two orders are
called reverse-mode and forward-mode automatic differentiation
([Section 34.5](#sec_mdl-matrix-calculus-autodiff)).

The count above assumed layers of equal width. When the factors have varying
shapes, neither end-to-end order need be optimal. For a chain, the cheapest
parenthesization can be found by dynamic programming (exercise
[Cheapest chain order](#ex_mdl-matrix-calculus-chain-order)); for a general computation graph,
the problem is NP-complete (Naumann, 2008).

### Derivatives with Respect to Vectors and Matrices <a id="subsec_mdl-matrix-identities" name="subsec_mdl-matrix-identities"></a>

Training a layer requires the gradient of a scalar loss with respect to vectors
and matrices alike: its input, its weights, and its bias. In this section we
derive every gradient we need with a single method, one that automatically
returns each result in the shape of its variable.

#### The Differential Method <a id="subsec_mdl-differential-method" name="subsec_mdl-differential-method"></a>

Write $d\mathbf x$ for a small perturbation of the variable and $df$ for the
part of the resulting change in $f$ that is linear in $d\mathbf x$—simply the
term $\mathbf J\boldsymbol\delta$ of [Eq. 34.4.1](#eq_mdl-jacobian-linearization)
with $\boldsymbol\delta$ renamed $d\mathbf x$. By
[Eq. 34.4.1](#eq_mdl-jacobian-linearization) and [Eq. 34.4.4](#eq_mdl-matrix-gradient),
this linear part is an inner product with the gradient,

$$
df=\langle\nabla f,\ d\mathbf x\rangle,
$$

<p align="right">(34.4.7)</p>

<a id="eq_mdl-differential-rule" name="eq_mdl-differential-rule"></a>

for both vector variables ($\langle\mathbf a,\mathbf b\rangle=\mathbf a^\top\mathbf b$)
and matrix variables. We can read [Eq. 34.4.7](#eq_mdl-differential-rule) in two
ways. Given the gradient, it tells us how $f$ responds to a nudge. Given $f$,
it gives a direct recipe for the gradient: compute $df$ using the ordinary
rules of differentiation, rearrange it into the form
$\langle\mathbf M,\,d\mathbf x\rangle$, and read off $\nabla f=\mathbf M$.
This reading is unambiguous because a linear function of $d\mathbf x$ can be
written as $\langle\mathbf M,d\mathbf x\rangle$ for only one $\mathbf M$:
setting $d\mathbf x$ to the matrix with a single $1$ in position $(i,j)$ and
zeros elsewhere isolates $M_{ij}$.

Four familiar rules suffice to compute $df$. First, the differential is linear.
Second, it obeys the product rule
$d(\mathbf A\mathbf B)=d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$, because
expanding $(\mathbf A+d\mathbf A)(\mathbf B+d\mathbf B)$ differs from
$\mathbf A\mathbf B+d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ only by the
second-order term $d\mathbf A\,d\mathbf B$. Third, it commutes with
transposition, $d(\mathbf A^\top)=(d\mathbf A)^\top$. Fourth, a scalar function
applied entry by entry obeys the scalar chain rule in every entry,
$d\varphi(\mathbf X)=\varphi'(\mathbf X)\odot d\mathbf X$, where $\odot$
denotes elementwise multiplication.

To rearrange $df$ into the form $\langle\mathbf M,d\mathbf x\rangle$, we need
just one more tool. The *move rule* shifts a factor standing next to
$d\mathbf x$ across to the other side of the inner product:

$$
\langle\mathbf A,\ \mathbf B\mathbf C\rangle
=\langle\mathbf B^\top\mathbf A,\ \mathbf C\rangle
=\langle\mathbf A\mathbf C^\top,\ \mathbf B\rangle,
$$

which follows directly from the cyclic property of the trace,
$\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X)$:
$\operatorname{tr}(\mathbf A^\top\mathbf B\mathbf C)=\operatorname{tr}\bigl((\mathbf B^\top\mathbf A)^\top\mathbf C\bigr)
=\operatorname{tr}(\mathbf C\mathbf A^\top\mathbf B)=\operatorname{tr}\bigl((\mathbf A\mathbf C^\top)^\top\mathbf B\bigr)$.
In words, a factor to the left of the variable moves across as its transpose on
the left, while a factor to the right moves across as its transpose on the
right. An elementwise factor moves across unchanged,
$\langle\mathbf A,\mathbf B\odot\mathbf C\rangle=\langle\mathbf A\odot\mathbf B,\mathbf C\rangle$,
since both sides equal $\sum_{ij}A_{ij}B_{ij}C_{ij}$.

The two simplest cases take one line each. For a linear form,
$d(\mathbf a^\top\mathbf x)=\mathbf a^\top d\mathbf x=\langle\mathbf a,d\mathbf x\rangle$,
so $\nabla_{\mathbf x}\,\mathbf a^\top\mathbf x=\mathbf a$. For a quadratic
form, the product rule hits both copies of $\mathbf x$:

$$
\begin{aligned}
d(\mathbf x^\top\mathbf A\mathbf x)
&=d\mathbf x^\top\mathbf A\mathbf x+\mathbf x^\top\mathbf A\,d\mathbf x
=\mathbf x^\top\mathbf A^\top d\mathbf x+\mathbf x^\top\mathbf A\,d\mathbf x \\
&=\bigl\langle(\mathbf A+\mathbf A^\top)\mathbf x,\ d\mathbf x\bigr\rangle.
\end{aligned}
$$

In the second equality we transposed a $1\times1$ matrix:
$d\mathbf x^\top\mathbf A\mathbf x$ is a scalar, so it equals its own
transpose $\mathbf x^\top\mathbf A^\top d\mathbf x$. Reading off the
coefficient yields
$\nabla_{\mathbf x}\,\mathbf x^\top\mathbf A\mathbf x=(\mathbf A+\mathbf A^\top)\mathbf x$,
which simplifies to $2\mathbf A\mathbf x$ whenever $\mathbf A$ is symmetric.

Writing out indices offers a second route. Entry by entry, the same derivative
is
$\partial\bigl(\sum_{ij}x_iA_{ij}x_j\bigr)/\partial x_k=\sum_jA_{kj}x_j+\sum_ix_iA_{ik}$,
recovering the $k$-th entry of $(\mathbf A+\mathbf A^\top)\mathbf x$. Index
derivations are longer, but they leave no doubt about transposes;
[Section 4.3](09_chapter_multilayer-perceptrons.md#sec_backprop) uses them to derive the matrix-product rule.

A fast sanity check on any matrix identity is to set every matrix to
$1\times1$, in which case the formula must reduce to the familiar scalar rule.
Our quadratic-form gradient passes, since $\frac{d}{dx}(ax^2)=2ax=(a+a)x$.
This *$1\times1$ check* reliably catches a wrong coefficient or a missing term,
but it is blind to transposes and factor order because $1\times1$ matrices
commute and equal their own transposes. The shape rule catches most transpose
errors, though unfortunately not when the factor is square—the exact pitfall we
warned about at the start of the section. For square factors, only a numerical
check will catch the mistake. Take
$\mathbf A=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ and
$\mathbf x=(1,2)$. Then $\mathbf x^\top\mathbf A\mathbf x=x_1x_2$, whose true
gradient $(x_2,x_1)=(2,1)$ equals $(\mathbf A+\mathbf A^\top)\mathbf x$. The
naive guess $2\mathbf A\mathbf x=(4,0)$, suggested by the scalar rule $2ax$,
passes the $1\times1$ check, has the right shape, and is still wrong.

The differential method handles matrix variables with no extra effort. For the
least-squares loss $\ell=\|\mathbf W\mathbf x-\mathbf y\|^2$ with residual
$\mathbf r=\mathbf W\mathbf x-\mathbf y$, varying $\mathbf W$ gives
$d\mathbf r=d\mathbf W\,\mathbf x$, and the move rule shifts $\mathbf x$ to the
other side:
$d\ell=2\mathbf r^\top d\mathbf r=\langle 2\mathbf r,\ d\mathbf W\,\mathbf x\rangle
=\langle2\mathbf r\mathbf x^\top,\ d\mathbf W\rangle$. Therefore,

$$
\nabla_{\mathbf W}\|\mathbf W\mathbf x-\mathbf y\|^2 = 2\,(\mathbf W\mathbf x-\mathbf y)\,\mathbf x^\top,
$$

<p align="right">(34.4.8)</p>

<a id="eq_mdl-lstsq-grad" name="eq_mdl-lstsq-grad"></a>

a rank-one outer product of the residual with the input, automatically in the
shape of $\mathbf W$. When $\mathbf x$ varies instead,
$d\mathbf r=\mathbf W\,d\mathbf x$ and
$\nabla_{\mathbf x}\ell=2\mathbf W^\top\mathbf r$. In both cases, the gradient
is twice the residual multiplied by the transpose of whichever factor
multiplies the variable.

#### Backward Rules of a Layer <a id="subsec_mdl-layer-vjp" name="subsec_mdl-layer-vjp"></a>

Inside a network, a layer $\mathbf Y=\mathbf F(\mathbf X)$ is one step in a
long computation ending in a scalar loss $\ell$. Forming its full Jacobian is
out of the question: a $1000\times1000$ weight matrix applied to a minibatch of
$1000$ examples produces $10^6$ outputs from $10^6$ weights, so the Jacobian of
outputs with respect to weights would have $10^{12}$ entries. Fortunately,
backpropagation needs far less. All a layer must do is turn the gradient of the
loss with respect to its output into the gradients with respect to its inputs
and weights. Following [Backpropagation](#subsec_mdl-backpropagation), we write
$\bar{\mathbf Y}=\nabla_{\mathbf Y}\ell$ for the adjoint of $\mathbf Y$—now a
matrix of the same shape as $\mathbf Y$ holding the total derivative of the
loss with respect to each entry of $\mathbf Y$.

**Proposition (backward rule of a layer).** *Let $\mathbf Y=\mathbf F(\mathbf X)$
be differentiable at $\mathbf X$ and let $\ell$ be a differentiable scalar
function of $\mathbf Y$. Then the adjoint $\bar{\mathbf X}$ of the composite
$\ell(\mathbf F(\mathbf X))$ is the unique matrix satisfying*

$$
\langle\bar{\mathbf X},\ d\mathbf X\rangle=\langle\bar{\mathbf Y},\ d\mathbf Y\rangle
\quad\textit{for every } d\mathbf X,
$$

*where $d\mathbf Y$ is the first-order change of $\mathbf F$ caused by
$d\mathbf X$.*

**Proof.** By the chain rule [Eq. 34.4.5](#eq_mdl-jacobian-chain) (viewing matrices
as flattened vectors), the linear part of the composite is the linear part of
$\ell$ applied to the linear part of $\mathbf F$:
$d\ell=\langle\bar{\mathbf Y},d\mathbf Y\rangle$. Because $d\mathbf Y$ is
linear in $d\mathbf X$, so is $d\ell$, which means it can be written as
$\langle\mathbf M,d\mathbf X\rangle$ for a unique matrix $\mathbf M$. By
[Eq. 34.4.7](#eq_mdl-differential-rule), $\mathbf M=\bar{\mathbf X}$. $\blacksquare$

In practice, applying this proposition comes down to applying the move rule.
For a vector layer with $d\mathbf y=\mathbf J\,d\mathbf x$, it gives
$\langle\bar{\mathbf y},\mathbf J\,d\mathbf x\rangle=\langle\mathbf J^\top\bar{\mathbf y},d\mathbf x\rangle$,
so $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$: the backward rule of a
layer is simply the transpose of its linearization. The transpose of a linear
map is also called its adjoint, which is where the name comes from. Written as
$\bar{\mathbf x}^\top=\bar{\mathbf y}^\top\mathbf J$, this is just one step of
the left-to-right order in [Eq. 34.4.6](#eq_mdl-jacobian-product). A row vector times
a Jacobian is called a *vector–Jacobian product*. The proposition lets us
compute it for matrix variables without ever forming the Jacobian.

The single most frequent derivative in deep learning is that of a matrix
product. Depending on whether we process a minibatch or a single vector, the
weights stand on the right or the left of the data, so let us derive both
layouts together. A minibatch $\mathbf X\in\mathbb R^{n\times d}$ with one
example per row (the convention throughout the main text) multiplies the weight
matrix $\mathbf W\in\mathbb R^{d\times q}$ to produce
$\mathbf Y=\mathbf X\mathbf W$. The product rule gives
$d\mathbf Y=d\mathbf X\,\mathbf W+\mathbf X\,d\mathbf W$, and the move rule
splits the inner product into one term per variable:
$\langle\bar{\mathbf Y},d\mathbf X\,\mathbf W\rangle+\langle\bar{\mathbf Y},\mathbf X\,d\mathbf W\rangle
=\langle\bar{\mathbf Y}\mathbf W^\top,d\mathbf X\rangle+\langle\mathbf X^\top\bar{\mathbf Y},d\mathbf W\rangle$.
Reading off both coefficients gives

$$
\bar{\mathbf X}=\bar{\mathbf Y}\,\mathbf W^\top,\qquad
\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}.
$$

<p align="right">(34.4.9)</p>

<a id="eq_mdl-matmul-vjp" name="eq_mdl-matmul-vjp"></a>

For a single example written as a column vector, $\mathbf y=\mathbf W\mathbf x$,
the exact same calculation yields

$$
\bar{\mathbf W}=\bar{\mathbf y}\,\mathbf x^\top,\qquad
\bar{\mathbf x}=\mathbf W^\top\bar{\mathbf y},
$$

matching the pattern of [Eq. 34.4.8](#eq_mdl-lstsq-grad): the weight gradient is the
outer product of the output adjoint with the input. The two layouts are simply
transposes of each other. If $\mathbf x_i^\top$ and $\bar{\mathbf y}_i^\top$
are the rows of $\mathbf X$ and $\bar{\mathbf Y}$, the minibatch formula
$\mathbf X^\top\bar{\mathbf Y}=\sum_i\mathbf x_i\bar{\mathbf y}_i^\top$ sums
one such outer product per example.

The backward pass of a linear layer therefore consists of two matrix products,
each the same size as the forward product: the forward pass costs $ndq$
multiplications and the backward pass costs $2ndq$. Checking shapes confirms
both transposes: $\bar{\mathbf Y}\mathbf W^\top$ is $n\times d$ like
$\mathbf X$, and $\mathbf X^\top\bar{\mathbf Y}$ is $d\times q$ like
$\mathbf W$. Backward rules for more elaborate matrix operations (inverses,
determinants, and decompositions) follow from the very same method
(Giles, 2008b).

Two more layers complete a multilayer perceptron. An elementwise activation
$\mathbf Y=\boldsymbol\varphi(\mathbf X)$ has
$d\mathbf Y=\varphi'(\mathbf X)\odot d\mathbf X$, so moving $\varphi'(\mathbf X)$
across the inner product gives
$\bar{\mathbf X}=\varphi'(\mathbf X)\odot\bar{\mathbf Y}$—the diagonal Jacobian
from earlier, applied directly as a mask. A bias addition
$\mathbf y=\mathbf z+\mathbf b$ has $d\mathbf y=d\mathbf b$, so
$\bar{\mathbf b}=\bar{\mathbf y}$. For a minibatch, the bias is broadcast
across rows via $\mathbf Z=\mathbf X\mathbf W+\mathbf 1\mathbf b^\top$, which
is just another matrix product and gives
$\bar{\mathbf b}=\bar{\mathbf Z}^\top\mathbf 1$, summing the adjoint over all
examples. These three local rules are the building blocks from which
[Section 4.3](09_chapter_multilayer-perceptrons.md#sec_backprop) assembles the full backward pass of a multilayer
perceptron.

They also let us derive the weight-gradient matrix from the opening. Running
the network of [Figure: The Jacobian of the 2-2-1 ReLU network at $\mathbf x=(1,1)$ is the…](#fig_mdl-cal-relu-net-jacobian) backward from
$\bar g=1$, one layer at a time, at $\mathbf x=(1,1)$:

1. The output $g=\mathbf w_2^\top\mathbf h$ gives $\bar{\mathbf h}=\mathbf w_2=(2,-1)$
   and $\bar{\mathbf w}_2=\mathbf h=(3,0)$.
2. The ReLU gives $\bar{\mathbf a}=\mathbf m\odot\bar{\mathbf h}=(2,0)$, and the
   bias gives $\bar{\mathbf b}=\bar{\mathbf a}=(2,0)$.
3. The affine map $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$ gives
   $\bar{\mathbf W}_1=\bar{\mathbf a}\,\mathbf x^\top=\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$
   and $\bar{\mathbf x}=\mathbf W_1^\top\bar{\mathbf a}=(2,4)$.

Notice that $\bar{\mathbf x}$ is the transpose of the Jacobian row $(2,4)$ we
found earlier, and $\bar{\mathbf W}_1$ is the matrix we obtained in the opening
by nudging the weights. Differentiating `g` with respect to $\mathbf W_1$,
$\mathbf b$, and $\mathbf w_2$ in code confirms all three arrays.

<a id="mdl-matrix-calculus-backward-rules-of-a-layer-1" name="mdl-matrix-calculus-backward-rules-of-a-layer-1"></a>

```python
gW1, gb, gw2 = torch.func.grad(g, argnums=(1, 2, 3))(x, W1, b, w2)
h = torch.relu(W1 @ x + b)
show = lambda t: (t.numpy() + 0.0).tolist()     # + 0.0 turns -0.0 into 0.0
print('dg/dW1 = (w2*m) x^T:', show(torch.outer(w2 * m, x)),
      '  autograd:', show(gW1))
print('dg/db  = w2*m      :', show(w2 * m), '  autograd:', show(gb))
print('dg/dw2 = h         :', show(h), '  autograd:', show(gw2))
```

It is worth noting where the zeros land. The inactive hidden unit leaves three
zeros behind: a zero row in $\bar{\mathbf W}_1$, a zero in $\bar{\mathbf b}$,
and a zero in $\bar{\mathbf w}_2$ (because its output $h_2=0$ is what $w_{2,2}$
multiplies). A training step on this input leaves all four of that unit's
parameters untouched.

We still owe the numerical test that catches a misplaced transpose on a square
factor. A test that cannot fail proves nothing, so we design this one to expose
the mistake: every factor below is a random square (and hence nonsymmetric)
matrix, and we print each correct rule beside a plausible wrong guess of the
same shape. We test both the quadratic form and the matrix product. For the
product, we differentiate the scalar $\langle\bar{\mathbf Y},\mathbf X\mathbf W\rangle$
for a random $\bar{\mathbf Y}$; by our backward-rule proposition, its gradients
with respect to $\mathbf X$ and $\mathbf W$ are precisely $\bar{\mathbf X}$ and
$\bar{\mathbf W}$.

<a id="mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1" name="mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1"></a>

```python
A, x = torch.tensor(np.random.randn(3, 3)), torch.tensor(np.random.randn(3))
X, W, Ybar = (torch.tensor(np.random.randn(3, 3)) for _ in range(3))  # square
ok = lambda u, v: torch.allclose(u, v, atol=1e-5)
grad = torch.func.grad
gx = grad(lambda x: x @ A @ x)(x)
gX, gW = grad(lambda X, W: (Ybar * (X @ W)).sum(), argnums=(0, 1))(X, W)
print('grad x^T A x: (A + A^T) x', ok(gx, (A + A.T) @ x),
      '| wrong guess 2 A x       ', ok(gx, 2 * A @ x))
print('Xbar        : Ybar W^T   ', ok(gX, Ybar @ W.T),
      '| wrong guess Ybar W      ', ok(gX, Ybar @ W))
print('Wbar        : X^T Ybar   ', ok(gW, X.T @ Ybar),
      '| wrong guess (X^T Ybar)^T', ok(gW, (X.T @ Ybar).T))
```

The derived rules print `True` and the wrong guesses print `False`. Here the
design of the test matters even more than its outcome. With rectangular
factors, say $\mathbf X$ of shape $3\times4$ and $\mathbf W$ of shape
$4\times2$, the two wrong guesses for the product would not even execute: a
misplaced transpose would trigger a shape error before any number is compared,
which is the shape rule doing its job. Likewise, with a symmetric $\mathbf A$,
the wrong guess $2\mathbf A\mathbf x$ would have matched the true gradient and
slipped past the test. The treacherous case is a square, nonsymmetric factor,
so that is what a numerical check must draw.

The matrix-product rule handles losses in which both factors of a product are
unknown just as easily, such as the matrix-factorization loss
$\|\mathbf X-\mathbf U\mathbf V\|_F^2$ in exercise
[Backward rules of a matrix product](#ex_mdl-matrix-calculus-matmul-rules). In every case, the backward rule
multiplies the incoming adjoint by the transposes of whatever multiplied the
variable on the forward pass. Notice also which forward values each rule
requires: $\mathbf X$ and $\mathbf W$ for the matrix product,
$\varphi'(\mathbf X)$ for the activation, and nothing at all for the bias. A
backward pass must retain those intermediate values from the forward pass, a
memory cost that [Section 34.5](#sec_mdl-matrix-calculus-autodiff) measures directly.

#### Softmax and Cross-Entropy <a id="softmax-and-cross-entropy" name="softmax-and-cross-entropy"></a>

The derivative a classifier evaluates most often is that of softmax composed
with cross-entropy loss. Softmax converts a vector of scores $\mathbf z$, the
*logits*, into a probability vector: setting $S=\sum_k e^{z_k}$, we have
$p_i=e^{z_i}/S$. The same quotient rule that gave the log-sum-exp Hessian in [Section 34.2](#sec_mdl-multivariable_calculus)
for two logits yields the softmax Jacobian for any number of classes. Writing
$\delta_{ij}=1$ if $i=j$ and $0$ otherwise,

$$
\frac{\partial p_i}{\partial z_j}
=\frac{\delta_{ij}e^{z_i}S-e^{z_i}e^{z_j}}{S^2}
=p_i(\delta_{ij}-p_j),
\qquad
\mathbf J_{\operatorname{softmax}} = \operatorname{diag}(\mathbf p) - \mathbf p\mathbf p^\top.
$$

<p align="right">(34.4.10)</p>

<a id="eq_mdl-softmax-jacobian" name="eq_mdl-softmax-jacobian"></a>

In words, increasing logit $i$ raises $p_i$ at rate $p_i(1-p_i)$ and lowers
every other probability $p_j$ at rate $p_ip_j$. As a quick check,
$\mathbf J\mathbf 1=\mathbf p-\mathbf p(\mathbf p^\top\mathbf 1)=\mathbf 0$
because the probabilities sum to one. This must hold, since adding the same
constant to every logit leaves $\mathbf p$ unchanged; consequently, the
softmax Jacobian is always singular.

Notice that $\mathbf J_{\operatorname{softmax}}$ is also symmetric, a property
an arbitrary Jacobian need not have. The reason is that it is actually a
Hessian: softmax is the gradient of the log-sum-exp function
$\operatorname{LSE}(\mathbf z)=\log\sum_k e^{z_k}$, our chapter's running
example, because $\partial\operatorname{LSE}/\partial z_i=e^{z_i}/S=p_i$, and
the Jacobian of a gradient is its Hessian. What [Eq. 34.4.10](#eq_mdl-softmax-jacobian)
adds to that two-logit formula is a clean statistical reading of the
matrix. It is the covariance matrix of a one-hot vector drawn with
probabilities $\mathbf p$, so for every $\mathbf z$ and every vector
$\mathbf v$ the quadratic form
$\mathbf v^\top\mathbf J\mathbf v=\sum_ip_iv_i^2-\bigl(\sum_ip_iv_i\bigr)^2$
is the variance of the entries of $\mathbf v$ under the distribution
$\mathbf p$. Because a variance is never negative, this Hessian is positive
semidefinite everywhere, proving that log-sum-exp is convex. A constant vector
$\mathbf v$ has zero variance, recovering the null vector $\mathbf 1$ once
again.

Now compose softmax with the cross-entropy loss $\ell=-\sum_i y_i\log p_i$
against a target distribution $\mathbf y$. The chain rule multiplies the row
$\partial\ell/\partial\mathbf p=(-y_i/p_i)_i$ by
[Eq. 34.4.10](#eq_mdl-softmax-jacobian), and the algebra collapses dramatically:

$$
\frac{\partial\ell}{\partial z_j}
   = -\sum_i \frac{y_i}{p_i}\,p_i(\delta_{ij}-p_j)
   = -y_j + p_j\sum_i y_i
   = p_j - y_j,
\qquad\text{that is,}\qquad
\nabla_{\mathbf z}\ell=\mathbf p-\mathbf y.
$$

<p align="right">(34.4.11)</p>

<a id="eq_mdl-softmax-ce-grad" name="eq_mdl-softmax-ce-grad"></a>

The gradient with respect to the logits is simply predicted probability minus
target, the formula written as $\hat{\mathbf y}-\mathbf y$ in
[The Gradient](08_chapter_linear-classification.md#subsec_softmax_and_derivatives). Because the final step used only
$\sum_iy_i=1$, the result holds for any probability vector $\mathbf y$, not
just one-hot labels—so label smoothing and distillation targets obey the exact
same formula. For a target that does not sum to one, the gradient is instead
$(\sum_iy_i)\,\mathbf p-\mathbf y$. At $\mathbf z=(1,-0.5,2)$, for example, we
have $\mathbf p=(0.254,\ 0.057,\ 0.690)$; with the second class as the target,
the gradient is $(0.254,\ -0.943,\ 0.690)$.

In practice, libraries fuse softmax and cross-entropy into a single primitive
for numerical stability ([A Stable Cross-Entropy Loss](08_chapter_linear-classification.md#subsec_softmax-implementation-revisited),
[Stable Softmax and Cross-Entropy](32_chapter_mdl-optimization.md#subsec_mdl-stable-softmax)). Below, we compute the softmax Jacobian at
$\mathbf z$ by automatic differentiation and print its eigenvalues, which our
variance argument predicts must be nonnegative with one zero. We then
differentiate the fused loss for both the one-hot target above and the two-hot
target $\mathbf y=(1,1,0)$, whose entries do not sum to one.

<a id="matrix-calculus-autodiff-softmax-jacobian" name="matrix-calculus-autodiff-softmax-jacobian"></a>

```python
z = torch.tensor([1.0, -0.5, 2.0])
p = torch.softmax(z, 0)
J = torch.func.jacrev(lambda z: torch.softmax(z, 0))(z)   # the Jacobian, by autograd
print('eigenvalues of J:', torch.linalg.eigvalsh(J).numpy().round(3) + 0.0)
loss = lambda z, y: -(y * torch.log_softmax(z, 0)).sum()
for y in [torch.tensor([0.0, 1.0, 0.0]), torch.tensor([1.0, 1.0, 0.0])]:
    print(f'y = {y.numpy()}: d loss / d z = {torch.func.grad(loss)(z, y).numpy().round(4)}, '
          f'p - y = {(p - y).numpy().round(4)}')
```

The eigenvalues are $0$, $0.079$, and $0.378$: one zero, corresponding to the
direction $\mathbf 1$, and two positive values. For the one-hot target, the
gradient of the fused loss is
$\mathbf p-\mathbf y=(0.2537,-0.9434,0.6897)$, matching our hand calculation.
For the two-hot target, however, it returns $(-0.4926,-0.8868,1.3793)$, which
is $2\mathbf p-\mathbf y$ rather than the $\mathbf p-\mathbf y$ printed beside
it. "Prediction minus target" is a property of targets that sum to one, not of
the loss alone.

Here we multiplied $\mathbf J_K\cdots\mathbf J_1$ by hand for a simple
three-layer chain. In practice, a program must handle arbitrary computation
graphs that branch and merge, retain the forward values that each backward rule
needs, and compute all gradients at a cost that stays a small constant multiple
of evaluating the network, no matter how many parameters it has. That program
is automatic differentiation, the subject of
[Section 34.5](#sec_mdl-matrix-calculus-autodiff).

### Summary <a id="summary-4" name="summary-4"></a>

The Jacobian of a map $\mathbf f:\mathbb R^n\to\mathbb R^m$ is the $m\times n$
matrix of its best linear approximation, with entries
$[\mathbf J_{\mathbf f}]_{ij}=\partial f_i/\partial x_j$; both the gradient
(a single row, written as a column) and the Hessian (the Jacobian of the
gradient) are special cases of it. A network's derivative with respect to its
input is the product of its layers' Jacobians, $\mathbf J_K\cdots\mathbf J_1$,
and the order of multiplication governs the cost: three million versus two
billion multiplications for three layers of width $1000$. The differential rule
$df=\langle\nabla f,d\mathbf x\rangle$ derives every gradient a layer needs
automatically in the shape of its variable, including the matrix-product
backward rules $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ and
$\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$, as well as the collapse of
softmax with cross-entropy to $\mathbf p-\mathbf y$. While the shape rule and
the $1\times1$ check catch most slips in a hand derivation, a misplaced
transpose on a square factor escapes both and requires a numerical test on a
nonsymmetric matrix.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_mdl-matrix-calculus-relu-jacobian" name="ex_mdl-matrix-calculus-relu-jacobian"></a>**Jacobian of a ReLU network.** Let
   $\mathbf g(\mathbf x)=\mathbf W_2\,\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$
   with $\mathbf W_1\in\mathbb R^{h\times n}$, $\mathbf b\in\mathbb R^h$,
   $\mathbf W_2\in\mathbb R^{m\times h}$, and the elementwise ReLU
   $\boldsymbol\varphi$. Assume that no entry of the pre-activation
   $\mathbf W_1\mathbf x+\mathbf b$ is zero. By
   [Eq. 34.4.5](#eq_mdl-jacobian-chain),
   $\mathbf J_{\mathbf g}(\mathbf x)=\mathbf W_2\mathbf M(\mathbf x)\mathbf W_1$,
   where the diagonal matrix $\mathbf M(\mathbf x)$ has the entry $1$ for
   each active hidden unit and $0$ for each inactive one.
    1. Show that
       $\mathbf g(\mathbf x+\boldsymbol\delta)=\mathbf g(\mathbf x)+\mathbf J_{\mathbf g}(\mathbf x)\,\boldsymbol\delta$
       holds exactly for every sufficiently small $\boldsymbol\delta$, so
       that the remainder in [Eq. 34.4.1](#eq_mdl-jacobian-linearization)
       vanishes identically. For the 2-2-1 network of this section at
       $\mathbf x=(1,1)$, find the largest $r$ such that this holds for all
       $\boldsymbol\delta$ with $\|\boldsymbol\delta\|_\infty<r$. For $n=m=2$,
       how does the image of a small circle under $\mathbf g$ differ from the
       one in [Figure: A differentiable map is locally its Jacobian](#fig_mdl-cal-jacobian-ellipse)?
    1. Let $k$ hidden units be active at $\mathbf x$. Show that
       $\operatorname{rank}\mathbf J_{\mathbf g}(\mathbf x)\le k$. For
       $n=m=2$ and $k=1$, what is the image of a small circle around
       $\mathbf x$?
    1. Describe the set of inputs at which some pre-activation is zero.
       What happens to $\mathbf J_{\mathbf g}$ when $\mathbf x$ crosses
       this set?

1. <a id="ex_mdl-matrix-calculus-chain-order" name="ex_mdl-matrix-calculus-chain-order"></a>[code] **Cheapest chain order.** ● By [Eq. 34.4.6](#eq_mdl-jacobian-product)
   the Jacobian of a chain of $K$ maps is $\mathbf J_K\cdots\mathbf J_1$
   with $\mathbf J_k\in\mathbb R^{d_k\times d_{k-1}}$. Multiplying a
   $p\times q$ matrix by a $q\times r$ matrix costs $pqr$ multiplications.
    1. Give the costs of the forward order, which multiplies from the
       right, and of the reverse order, which multiplies from the left, as
       functions of $d_0,\ldots,d_K$. Evaluate both for
       $(d_0,\ldots,d_4)=(1000,10,1000,10,1000)$, a map whose layers
       alternate between wide and narrow, and compare with the section's
       count for $(1\times h)(h\times h)(h\times h)(h\times n)$.
    1. Write a dynamic program over the sub-chains
       $\mathbf J_j\cdots\mathbf J_i$ that finds the cheapest
       parenthesization, and run it on the dimensions of (a). Which order
       does it choose, and how much cheaper is it than the better of the
       two orders of (a)?
    1. For a scalar output, $d_K=1$, compare the optimum with the reverse
       order on a few thousand random dimension vectors, with $K$ between
       $2$ and $6$ and each of $d_0,\ldots,d_{K-1}$ drawn uniformly from
       $\{1,\ldots,10\}$. Characterize the vectors for which some other
       order is cheaper.

3. <a id="ex_mdl-matrix-calculus-matmul-rules" name="ex_mdl-matrix-calculus-matmul-rules"></a>[code] **Backward rules of a matrix product.**
    1. For $\mathbf Y=\mathbf X\mathbf W$, derive
       [Eq. 34.4.9](#eq_mdl-matmul-vjp) by the differential method, then derive it
       again by indices to confirm the transposes.
    1. Verify both rules with the vector–Jacobian product
       `torch.func.vjp` on
       $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$
       and a random adjoint $\bar{\mathbf Y}$. Count the multiplications of the
       forward product and of the two backward products.
    1. For the factorization loss $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ with
       $\mathbf R=\mathbf X-\mathbf U\mathbf V$, check
       $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ and
       $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$ numerically. Then write
       the alternating least-squares step that sets one gradient to zero with
       the other factor fixed, and show that each step is one linear solve.

4. **Softmax vector–Jacobian product.** A backward pass never forms the
   softmax Jacobian [Eq. 34.4.10](#eq_mdl-softmax-jacobian). It maps the adjoint
   $\mathbf u=\bar{\mathbf p}$ of the probabilities to the adjoint
   $\bar{\mathbf z}=\mathbf J_{\operatorname{softmax}}^\top\mathbf u$ of the
   logits.
    1. Show that
       $\mathbf J_{\operatorname{softmax}}^\top\mathbf u=\mathbf p\odot\bigl(\mathbf u-(\mathbf p^\top\mathbf u)\,\mathbf 1\bigr)$,
       where $\odot$ is the elementwise product. For $n$ classes, count
       the operations of this formula and those of forming
       $\mathbf J_{\operatorname{softmax}}$ and multiplying it by
       $\mathbf u$.
    1. Self-attention applies softmax to each row of an $n\times n$ score
       matrix $\mathbf S$ and produces the weights $\mathbf P$. How many
       entries does the Jacobian of $\mathbf P$ with respect to
       $\mathbf S$ have, and how many of them can be nonzero? For
       $n=4096$ tokens in float32, compare the memory of the full
       Jacobian, of its nonzero entries, and of the adjoint of
       $\mathbf S$ that the formula of (a), applied row by row, returns.

1. [code] **The LayerNorm Jacobian.** Layer normalization
   (Ba et al., 2016) maps $\mathbf x\in\mathbb R^n$ to
   $\hat{\mathbf x}=(\mathbf x-\mu\mathbf 1)/\sigma$ with
   $\mu=\frac1n\sum_ix_i$ and $\sigma^2=\frac1n\sum_i(x_i-\mu)^2>0$ (no
   learned scale and no $\epsilon$).
    1. Show by the differential method that
       $\mathbf J=\frac1\sigma\bigl(\mathbf I-\frac1n\mathbf 1\mathbf 1^\top-\frac1n\hat{\mathbf x}\hat{\mathbf x}^\top\bigr)$.
       *Hint:* $d\mu=\frac1n\mathbf 1^\top d\mathbf x$ and
       $d\sigma=\frac1n\hat{\mathbf x}^\top d\mathbf x$.
    1. Show that $\mathbf 1$ and $\hat{\mathbf x}$ are orthogonal and that
       $\|\hat{\mathbf x}\|^2=n$. Conclude that $\sigma\mathbf J$ is the
       orthogonal projection onto the complement of
       $\operatorname{span}\{\mathbf 1,\hat{\mathbf x}\}$ and that
       $\operatorname{rank}\mathbf J=n-2$ for $n\ge2$. Which two changes of
       the input can LayerNorm not see, and why?
    1. Check (a) and the two null vectors against the Jacobian computed by
       automatic differentiation for a random $\mathbf x\in\mathbb R^5$, and print the eigenvalues of
       $\mathbf J$.

1. **Log-determinant gradient.** ● A normalizing flow
   (Rezende, 2015) passes a random vector $\mathbf X$
   through invertible layers. For one layer $\mathbf Y=\mathbf g(\mathbf X)$,
   the log-density of $\mathbf Y$ at $\mathbf g(\mathbf x)$ is
   $\log p_{\mathbf X}(\mathbf x)-\log|\det\mathbf J_{\mathbf g}(\mathbf x)|$,
   by the change-of-variables formula for densities.
   For a linear layer $\mathbf x\mapsto\mathbf A\mathbf x$ the correction is
   $-\log|\det\mathbf A|$, so maximum-likelihood training differentiates
   $\log|\det\mathbf A|$ with respect to $\mathbf A$.
    1. Expand $\det(\mathbf I+t\mathbf M)$ to first order in $t$ and use
       $\det(\mathbf A+d\mathbf A)=\det\mathbf A\,\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$
       to derive Jacobi's formula
       $d\det\mathbf A=\det\mathbf A\,\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$
       for invertible $\mathbf A$. Conclude with
       [Eq. 34.4.7](#eq_mdl-differential-rule) that
       $\nabla_{\mathbf A}\log|\det\mathbf A|=\mathbf A^{-\top}$. Why does the
       sign of $\det\mathbf A$ not matter?
    1. Check the identity on a random invertible $3\times3$ matrix by
       central differences of `np.linalg.slogdet`.
    1. How does the norm of the gradient behave as $\mathbf A$ approaches
       a singular matrix? What does this imply for a flow layer whose
       weight matrix is nearly singular?

1. **Gradient of the spectral norm.** ● Spectral normalization
   (Miyato et al., 2018) divides each weight matrix
   $\mathbf W$ of a network by its largest singular value
   $\sigma_1(\mathbf W)$, so training differentiates $\sigma_1$.
    1. Let $\mathbf S$ be a real symmetric matrix with a simple eigenvalue
       $\lambda$ and unit eigenvector $\mathbf q$, and perturb it to
       $\mathbf S+t\mathbf E$ with $\mathbf E$ symmetric. Take as given that
       $\lambda(t)$ and $\mathbf q(t)$, defined by
       $(\mathbf S+t\mathbf E)\mathbf q=\lambda\mathbf q$ and
       $\mathbf q^\top\mathbf q=1$, are differentiable near $t=0$ (the
       implicit function theorem gives this because $\lambda$ is simple).
       Differentiate both equations at $t=0$ to show the Hellmann--Feynman
       theorem
       $\lambda'(0)=\mathbf q^\top\mathbf E\,\mathbf q$, and give
       $\nabla_{\mathbf S}\lambda$ for the inner product
       $\operatorname{tr}(\mathbf A^\top\mathbf B)$.
    1. Apply (a) to
       $\sigma_1(\mathbf W)^2=\lambda_{\max}(\mathbf W^\top\mathbf W)$ to
       show that $\nabla_{\mathbf W}\sigma_1=\mathbf u_1\mathbf v_1^\top$
       when $\sigma_1>0$ is simple, where $\mathbf u_1$ and $\mathbf v_1$
       are the top left and right singular vectors. Why is $\sigma_1>0$
       needed? Consider $\mathbf W=\mathbf w\in\mathbb R^{n\times1}$ near
       $\mathbf w=\mathbf 0$. Check the formula by central differences on
       a random $5\times3$ matrix in NumPy.
    1. Compute $\sigma_1(\mathbf I+t\operatorname{diag}(1,-1))$ for small
       $t$ of both signs. Is $\sigma_1$ differentiable at the $2\times2$
       identity, and which hypothesis of (a) fails there?

    *Adapted from Alan Edelman and Steven G. Johnson,
    [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf),
    MIT 18.S096, IAP 2023, Problem 3.*

[Discussions](https://d2l.discourse.group/t/36857)

## Automatic Differentiation <a id="sec_mdl-matrix-calculus-autodiff" name="sec_mdl-matrix-calculus-autodiff"></a>

Throughout the Basics part of this book, every gradient came from a single call
to the framework's automatic differentiation engine. The previous section showed
what that call computes mathematically: the derivative of a network is a product
of Jacobians, one per layer, and the order in which we multiply those matrices
determines the cost. A real program, however, is not a neat list of matrices; it
is a sequence of additions, multiplications, and function calls. How does a
framework extract those factors from ordinary code, and how does it multiply
them in the cheap order?

How much the cheap order saves becomes unmistakable on a modern network. Consider a model
with $10^8$ parameters that outputs a single scalar loss $\ell$. Every training
step needs the derivative of $\ell$ with respect to all $10^8$ parameters. The
direct finite-difference approach nudges one parameter at a time, reruns the
network, and divides the change in $\ell$ by the nudge. That requires $10^8$
runs per step. At 10 ms per run, computing a single gradient would take $10^6$ s,
nearly twelve days, and the choice of step size would still introduce truncation
and rounding errors. Backpropagation returns all $10^8$ derivatives, exact up to
floating-point rounding, for roughly the cost of three forward runs, about
30 ms. This section explains where that factor of $10^8$ goes.

The core idea is surprisingly simple: a product of Jacobians can be evaluated
from either end. Starting from the input end, each pass propagates one input
direction forward, so $10^8$ inputs demand $10^8$ passes. Starting from the loss
end, each pass propagates one output direction backward, and a scalar loss has
only a single output.

In [Section 1.5](06_chapter_preliminaries.md#sec_autograd), we saw how to invoke both modes in a deep learning
framework. Here we open the hood. We will build forward mode and reverse mode
from scratch in a few dozen lines of Python, prove that they return true
derivatives, trace a backward pass by hand, and measure the cost of each mode.
We will then compose the two modes to compute second-order curvature along a
direction and to differentiate the solution of an equation without
differentiating through the solver itself. Two takeaways stand above the rest:
evaluating a program on *dual numbers* yields derivatives automatically (the
section's one proposition), and every sweep costs only a small multiple of one
program evaluation, with forward mode needing one sweep per input direction and
reverse mode one per output direction. Readers on a first pass may save
[Composing Jacobian Products](#subsec_mdl-composing-products) for a second reading.

Three small running examples will anchor the discussion: the chapter's
log-sum-exp $\ell(\mathbf x)=\log\sum_j e^{x_j}$, whose gradient is the softmax;
the plane map $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ from the previous section;
and the polynomial expression $y=(uv+u)^2$, which is small enough to trace
completely by hand.

We use the following imports throughout this section.

<a id="matrix-calculus-autodiff-imports" name="matrix-calculus-autodiff-imports"></a>

```python
import numpy as np
import torch
```

### Forward Mode and Dual Numbers <a id="subsec_mdl-forward-mode" name="subsec_mdl-forward-mode"></a>

#### Dual Numbers <a id="dual-numbers" name="dual-numbers"></a>

We want both the value of a program and its derivative from a single run, with
no step size to tune and no symbolic formula for $f'$ written down in advance.
The trick is a remarkably small extension of the real numbers. We adjoin a new
symbol $\varepsilon$ that is nonzero, yet whose square vanishes:

$$
\varepsilon^2 = 0, \qquad \varepsilon\neq0.
$$

<p align="right">(34.5.1)</p>

<a id="eq_mdl-dual-rule" name="eq_mdl-dual-rule"></a>

With this single rule in place, we compute with expressions of the form
$a+b\varepsilon$, called *dual numbers*, using the ordinary rules of algebra.
Every differentiation rule in [Section 34.1](#sec_mdl-single_variable_calculus) works
by discarding second-order terms, and setting $\varepsilon^2=0$ builds that
discard directly into the arithmetic.

Let us see what happens when we apply this rule to $3+\varepsilon$. Squaring
and cubing it yields

$$
(3+\varepsilon)^2=9+6\varepsilon+\varepsilon^2=9+6\varepsilon,
\qquad
(3+\varepsilon)^3=(9+6\varepsilon)(3+\varepsilon)=27+27\varepsilon .
$$

Look at the coefficients of $\varepsilon$: $6$ and $27$ are the derivatives of
$x^2$ and $x^3$ at $x=3$. We did not invoke any differentiation rule; the
derivatives fell straight out of multiplication. The same holds for any product.
Multiplying two dual numbers and dropping the $\varepsilon^2$ term gives

$$
(a+b\varepsilon)(c+d\varepsilon) = ac + (ad+bc)\,\varepsilon.
$$

<p align="right">(34.5.2)</p>

<a id="eq_mdl-dual-mul" name="eq_mdl-dual-mul"></a>

If $b$ and $d$ are the derivatives of two quantities whose values are $a$ and
$c$, then $ad+bc$ is the derivative of their product. Multiplication of dual
numbers simply is the product rule.

A skeptical reader may object that no number can be nonzero and still have a
zero square. No real number can, of course, but a matrix easily can. Take
$\varepsilon=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$. Then
$\varepsilon^2=\mathbf 0$, the dual number $a+b\varepsilon$ becomes the
$2\times2$ matrix
$\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)$, and ordinary
matrix multiplication
$\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)\left(\begin{smallmatrix}c&d\\0&c\end{smallmatrix}\right)=\left(\begin{smallmatrix}ac&ad+bc\\0&ac\end{smallmatrix}\right)$
reproduces [Eq. 34.5.2](#eq_mdl-dual-mul). Dual numbers are just as concrete as
$2\times2$ matrices, much as complex numbers are as concrete as rotations and
scalings of the plane.

Real programs also call elementary functions such as $\sin$, $\exp$, and $\log$.
For a function $\varphi$ given by its Taylor series around $a$, substituting
$a+b\varepsilon$ into the series kills every term from $(b\varepsilon)^2$
onward, leaving only the linear approximation:

$$
\varphi(a+b\varepsilon)=\varphi(a)+\varphi'(a)\,b\,\varepsilon .
$$

Thus $e^{a+b\varepsilon}=e^a+e^a b\,\varepsilon$ and
$\sin(a+b\varepsilon)=\sin a+(\cos a)\,b\,\varepsilon$ are forced by the
algebra itself. For a primitive that is merely differentiable at $a$ rather than
analytic, we adopt the formula above as the definition of its action on dual
numbers. In either case, the $\varepsilon$-part obeys the chain rule: the
incoming derivative $b$ of the argument is multiplied by the local derivative
$\varphi'(a)$.

**Proposition (dual numbers compute derivatives).** *Let $f$ be an expression
built from constants, the identity, sums, products, and primitives $\varphi$
(such as $\sin$, $\exp$, $\log$). Suppose each primitive is differentiable at
the argument it receives when $f$ is evaluated at $x$ (for $\log$, a positive
argument). Then evaluating the same expression on the dual number
$x+\varepsilon$ gives*

$$
f(x + \varepsilon) = f(x) + f'(x)\,\varepsilon.
$$

<p align="right">(34.5.3)</p>

<a id="eq_mdl-dual-eval" name="eq_mdl-dual-eval"></a>

**Proof.** We proceed by structural induction on the expression. A constant $c$
is represented as $c+0\varepsilon$ and the identity as $x+1\varepsilon$, so
their $\varepsilon$-parts are their derivatives, $0$ and $1$. Now suppose two
subexpressions satisfy $g(x+\varepsilon)=g(x)+g'(x)\varepsilon$ and
$h(x+\varepsilon)=h(x)+h'(x)\varepsilon$. Their sum has $\varepsilon$-part
$g'+h'=(g+h)'$. By [Eq. 34.5.2](#eq_mdl-dual-mul), their product has
$\varepsilon$-part $g'h+gh'=(gh)'$. Finally, applying a primitive $\varphi$ to
$g$ produces, by the rule above with $a=g(x)$ and $b=g'(x)$, the
$\varepsilon$-part $\varphi'(g(x))\,g'(x)=(\varphi\circ g)'(x)$. Every way of
combining subexpressions preserves the property, so the full expression
satisfies [Eq. 34.5.3](#eq_mdl-dual-eval). $\blacksquare$

To differentiate a program, we therefore run it on $x+\varepsilon$ and read off
the $\varepsilon$-part of the output. Programs with loops and branches are
handled automatically as well: for any fixed input, the program executes a
single concrete sequence of elementary operations, which is an expression of
this exact form, and the dual-number run differentiates that execution path
([Control Flow](06_chapter_preliminaries.md#subsec_autograd_control_flow) demonstrates this in the frameworks).
Note, however, that the result is the derivative of the executed path, which
equals $f'(x)$ only if all nearby inputs take the same branches. A program that
returns `x` if `x != 0` and `0.0` otherwise computes the identity, yet at $x=0$
it executes the constant branch, and the dual-number run reports slope $0$.
This is the failure we met with $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ in
[Kinks in a Network](#subsec_mdl-nonsmooth-training).
The input's $\varepsilon$-part, here $1$, is called the *seed*. No symbolic
expression for $f'$ is ever constructed and no step size is chosen; the only
error is floating-point rounding.

#### A Forward-Mode Engine <a id="a-forward-mode-engine" name="a-forward-mode-engine"></a>

Operator overloading turns this algebra directly into code. The `Dual` class
below stores a value $a$ together with its derivative part $b$, which we call
the *tangent* and write as $\dot v$ for a quantity $v$. It implements
[Eq. 34.5.2](#eq_mdl-dual-mul) for `*` and equips `sin`, `exp`, and `log` with the
primitive rule. A class counter `ops` tallies how many primitive operations have
executed, which we will use to measure cost in
[Cost of the Two Modes](#subsec_mdl-cost-asymmetry).

<a id="matrix-calculus-autodiff-dual-numbers" name="matrix-calculus-autodiff-dual-numbers"></a>

```python
class Dual:
    """A dual number a + b*eps with eps^2 = 0; b carries the derivative."""
    ops = 0                                         # primitive operations run
    def __init__(self, a, b=0.0):
        self.a, self.b = a, b                       # value, tangent
    def __add__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        Dual.ops += 1
        return Dual(self.a + o.a, self.b + o.b)
    __radd__ = __add__
    def __mul__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        Dual.ops += 1
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)   # product rule
    __rmul__ = __mul__
    def sin(self):
        Dual.ops += 1
        return Dual(np.sin(self.a), np.cos(self.a) * self.b)     # chain rule
    def exp(self):
        Dual.ops += 1
        return Dual(np.exp(self.a), np.exp(self.a) * self.b)
    def log(self):
        Dual.ops += 1
        return Dual(np.log(self.a), self.b / self.a)
    def __repr__(self):
        return f'{np.round(self.a, 6)} + {np.round(self.b, 6)} eps'
```

Let us test `Dual` on $f(x)=\sin(x^2)+e^x$ at $x=1.3$ by passing in
$1.3+\varepsilon$, and compare its $\varepsilon$-part against the hand-derived
derivative $f'(x)=2x\cos(x^2)+e^x$:

<a id="matrix-calculus-autodiff-dual-eval" name="matrix-calculus-autodiff-dual-eval"></a>

```python
def f(x):
    return (x * x).sin() + x.exp()                  # sin(x^2) + e^x, in dual algebra

x0 = 1.3
out = f(Dual(x0, 1.0))                              # seed the derivative with 1
exact = 2 * x0 * np.cos(x0**2) + np.exp(x0)         # f'(x) by hand
print('dual result :', out)
print('value f(x)  :', np.sin(x0**2) + np.exp(x0))
print("derivative  : dual %.6f  vs  exact %.6f" % (out.b, exact))
```

A single run returns both the function value $4.6622$ and the derivative
$3.360101$, matching the analytic formula to every printed digit.

A single-variable example, however, hides the main limitation of forward mode.
Consider log-sum-exp at the three-dimensional input $\mathbf x=(1,-0.5,2)$,
whose gradient is the softmax
$\partial\ell/\partial x_j=e^{x_j}/\sum_k e^{x_k}=p_j$. How many passes does
forward mode need to obtain this full gradient? Seeding input $j$ with $1$ and
all other inputs with $0$ yields the single partial derivative
$\partial\ell/\partial x_j$ in the output's $\varepsilon$-part, and nothing
else.

<a id="mdl-matrix-calculus-autodiff-a-forward-mode-engine-1" name="mdl-matrix-calculus-autodiff-a-forward-mode-engine-1"></a>

```python
def lse_dual(xs):                                   # log-sum-exp, in dual algebra
    total = 0.0
    for x in xs:
        total = total + x.exp()
    return total.log()

x_lse = [1.0, -0.5, 2.0]
p = np.exp(x_lse) / np.exp(x_lse).sum()             # softmax, the known gradient
for j in range(3):                                  # one pass per input direction
    out = lse_dual([Dual(x, 1.0 if k == j else 0.0) for k, x in enumerate(x_lse)])
    print(f'seed e{j + 1}: value {out.a:.6f}, partial {out.b:.6f}, '
          f'softmax {p[j]:.6f}')
```

It takes three passes. Each pass recomputes the same value $2.371539$ and
recovers just one softmax entry: $0.253716$, $0.056612$, or $0.689672$. More
generally, a gradient over $n$ inputs requires $n$ passes. For the
$10^8$-parameter network from the opening, that puts us right back at $10^8$
runs of the program. Forward mode eliminates the finite-difference step size,
but not the number of runs.

#### Vector Tangents and Jacobian Columns <a id="vector-tangents-and-jacobian-columns" name="vector-tangents-and-jacobian-columns"></a>

Now consider a vector-valued map $\mathbf f:\mathbb R^n\to\mathbb R^m$ with
$m\times n$ Jacobian $\mathbf J$. What does a single forward pass compute?
Suppose we seed the inputs with an arbitrary direction $\mathbf v$, setting
input $j$ to $x_j+v_j\varepsilon$. Applying our proposition to the
one-dimensional slice $t\mapsto f_i(\mathbf x+t\mathbf v)$ shows that output $i$
emerges as $f_i(\mathbf x)+(\nabla f_i\cdot\mathbf v)\,\varepsilon$. Collecting
the $\varepsilon$-parts across all $m$ outputs therefore produces the vector
$\mathbf J\mathbf v$, known as the *Jacobian--vector product* (JVP). When
$\mathbf v$ is the $j$-th standard basis vector $\mathbf e_j$, the JVP picks out
column $j$ of $\mathbf J$. One forward pass carries one input direction through
the entire map.

Let us verify this on the plane map $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ at
$(0.5,0.5)$. Its Jacobian, whose row $i$ holds the partial derivatives of
output $i$, is

$$
\mathbf J=\begin{pmatrix}1&\cos y\\ x&1\end{pmatrix}
=\begin{pmatrix}1&0.877583\\0.5&1\end{pmatrix}.
$$

Two forward passes, seeded first with $\mathbf e_1$ and then with $\mathbf e_2$,
recover its two columns.

<a id="matrix-calculus-autodiff-forward-jvp" name="matrix-calculus-autodiff-forward-jvp"></a>

```python
def plane_dual(x, y):
    return [x + y.sin(), y + 0.5 * (x * x)]         # (x + sin y, y + x^2/2)

z0 = (0.5, 0.5)
cols = []
for seed in ((1.0, 0.0), (0.0, 1.0)):               # e1, then e2
    out = plane_dual(Dual(z0[0], seed[0]), Dual(z0[1], seed[1]))
    cols.append([out[0].b, out[1].b])               # tangent = J @ seed, a column
J_fwd = np.array(cols).T                            # columns side by side
J_exact = np.array([[1.0, np.cos(0.5)], [0.5, 1.0]])
print('forward-mode J:\n', J_fwd.round(6))
print('matches the analytic Jacobian:', np.allclose(J_fwd, J_exact))
```

Notice that nothing in `Dual` forces the tangent to be a scalar. If we give $x$
the vector tangent $(1,0)$ and $y$ the vector tangent $(0,1)$, every operation
propagates both input directions simultaneously, and the tangent of output $i$
becomes row $i$ of $\mathbf J$. Can a single pass recover the entire matrix?

<a id="mdl-matrix-calculus-autodiff-vector-tangents-and-jacobian-columns-1" name="mdl-matrix-calculus-autodiff-vector-tangents-and-jacobian-columns-1"></a>

```python
out = plane_dual(Dual(z0[0], np.array([1.0, 0.0])),     # identity seed:
                 Dual(z0[1], np.array([0.0, 1.0])))     # both directions at once
J_one = np.array([out[0].b, out[1].b])                  # row i = tangent of f_i
print('one-pass J:\n', J_one.round(6))
print('matches the analytic Jacobian:', np.allclose(J_one, J_exact))
```

It can, though the savings are illusory. Every tangent operation now acts on
arrays of length $n$, so that single pass performs roughly $n$ times as much
arithmetic as a scalar pass. Counting passes and counting arithmetic are not
the same thing, and we will measure arithmetic directly in
[Cost of the Two Modes](#subsec_mdl-cost-asymmetry). For a scalar loss with $10^8$ inputs,
forward mode demands either $10^8$ scalar passes or one pass carrying tangents
of length $10^8$. Either way, its total work scales with $n$ runs of the
program.

### Reverse Mode and the Tape <a id="subsec_mdl-reverse-mode" name="subsec_mdl-reverse-mode"></a>

#### Two Orders of One Product <a id="two-orders-of-one-product" name="two-orders-of-one-product"></a>

To eliminate the factor of $n$, we must multiply the chain of derivatives in
the opposite order. In [Section 34.4](#sec_mdl-matrix-calculus), we saw that the
Jacobian of a $K$-step program $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$
is the product of the step Jacobians,

$$
\mathbf J = \mathbf J_K\,\mathbf J_{K-1}\cdots\mathbf J_1,
$$

<p align="right">(34.5.4)</p>

<a id="eq_mdl-ad-jacobian-product" name="eq_mdl-ad-jacobian-product"></a>

and that the parenthesization of this product governs its cost: for three layers
of width $1000$ multiplied by a row vector on the left, associating from the
left takes $3\times10^6$ multiplications, whereas associating from the right
takes $2\times10^9$ ([Figure: Two orders for $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ with…](#fig_mdl-cal-jacobian-chain-order)). An automatic
differentiation engine never materializes these Jacobian matrices explicitly.
Instead, it propagates a seed vector through one step after another. Forward
mode multiplies a column direction $\mathbf v$ in from the right; reverse mode
multiplies a row vector $\mathbf u^\top$ in from the left:

$$
\mathbf J\mathbf v=\mathbf J_K\Bigl(\cdots\bigl(\mathbf J_2(\mathbf J_1\mathbf v)\bigr)\Bigr),
\qquad
\mathbf u^\top\mathbf J=\Bigl(\bigl((\mathbf u^\top\mathbf J_K)\mathbf J_{K-1}\bigr)\cdots\Bigr)\mathbf J_1.
$$

<p align="right">(34.5.5)</p>

<a id="eq_mdl-ad-two-orders" name="eq_mdl-ad-two-orders"></a>

Because a seed vector is present from the start, every step is a matrix--vector
product and never a matrix--matrix product. On the left, an input direction
travels forward to produce the JVP $\mathbf J\mathbf v$. On the right, an output
direction travels backward to produce the *vector--Jacobian product* (VJP)
$\mathbf u^\top\mathbf J$, a linear combination of the rows of $\mathbf J$
weighted by $\mathbf u$. Setting $\mathbf u=\mathbf e_i$ extracts row $i$ of
$\mathbf J$.

From this symmetry comes the fundamental cost rule of automatic
differentiation. Forward mode requires one sweep per input direction, while
reverse mode requires one sweep per output direction, and each sweep costs only
a small constant multiple of evaluating the program once. For programs built
from $+,-,\times,\div$, Baur and Strassen proved that computing all partial
derivatives together takes at most a fixed multiple of the program's own
operation count, between three and five depending on which operations are
counted (Baur & Strassen, 1983). A scalar loss has a $1\times n$ Jacobian, a
single row, so one reverse sweep seeded with $1$ returns the entire gradient at
once. [Figure: The shape of the Jacobian decides the cheaper mode](#fig_mdl-cal-jacobian-shapes) illustrates this rule in terms of
matrix shapes.

![The shape of the Jacobian decides the cheaper mode. A scalar loss has a $1\times n$ Jacobian: one row, one VJP, one backward pass. A map with one input has an $m\times 1$ Jacobian: one column, one JVP, one forward pass. A full $m\times n$ Jacobian costs $\min(m,n)$ passes with the cheaper mode.](img/mdl-cal-jacobian-shapes.svg)

<a id="fig_mdl-cal-jacobian-shapes" name="fig_mdl-cal-jacobian-shapes"></a>

The two modes evaluate the exact same matrix product from opposite ends. Which
end wins depends solely on the shape of $\mathbf J$: the cheaper mode is the one
whose number of seeds matches the shorter side. A neural network loss, with one
scalar output and millions or billions of parameters, has the most lopsided
Jacobian imaginable.

#### The Tape <a id="the-tape" name="the-tape"></a>

Forward mode and reverse mode propagate fundamentally different quantities. In a
program taking input $x$ to output $y$, the tangent $\dot v$ of an intermediate
variable $v$ measures how fast $v$ changes when the input moves in the direction
$\dot x$. By contrast, the *adjoint* $\bar v$ introduced in
[Section 34.3](#sec_mdl-chain-rule-graphs) is the total derivative of the final output
$y$ with respect to $v$, summed over all paths from $v$ to $y$. A tangent
depends only on the steps *before* $v$, whereas an adjoint depends on the steps
*after* $v$. In $y=v^2$ with $v=3x$, for example, we have $\dot v=3\dot x$
coming from below and $\bar v=2v$ coming from above.

This asymmetry dictates how each mode executes
([Figure: Forward and reverse mode on a chain $x\to a\to b\to\ell$](#fig_mdl-cal-fwd-vs-rev)). Because tangents move in the same direction
as the values, forward mode finishes in a single pass alongside the program
itself; `Dual` never needs to remember past intermediates. Adjoints, however,
travel against the flow of execution: computing the adjoint of a node requires
the adjoints of every node that consumes it, and those exist only after the
program has reached its output. Reverse mode therefore runs in two phases. First
it executes the program forward while recording every elementary operation; then
it replays that record in reverse. The record is called the *tape*, or Wengert
list, after the list of elementary operations that Wengert (1964)
introduced for forward mode; reversing the list yields reverse mode, introduced
by Linnainmaa (1970).

![Forward and reverse mode on a chain $x\to a\to b\to\ell$. Both evaluate the chain from left to right (gray). Forward mode (top) carries the tangents $\dot v$ along with the values, one input direction per sweep. Reverse mode (bottom) runs the chain first and then carries the adjoints $\bar v$, the total derivatives of $\ell$ with respect to $v$, back from the seed $\bar\ell=1$, one output direction per sweep, which for a scalar loss is the whole gradient.](img/mdl-cal-fwd-vs-rev.svg)

<a id="fig_mdl-cal-fwd-vs-rev" name="fig_mdl-cal-fwd-vs-rev"></a>

We can build a working reverse-mode engine in about forty lines of Python. Each
node on the tape stores its forward value, its parent nodes, and a small
backward closure. Given the node's own adjoint $g$, that closure adds the
node's contribution to each parent's adjoint: for $c=a+b$ it adds $g$ to both
parents, while for $c=ab$ it adds $b\,g$ to $\bar a$ and $a\,g$ to $\bar b$.
The function `backprop` topologically sorts the graph so that every node appears
after its parents, seeds the output adjoint with $1$, and invokes the closures
in reverse order. Just like `Dual`, the class maintains an `ops` counter across
both forward and backward steps.

<a id="matrix-calculus-autodiff-tape" name="matrix-calculus-autodiff-tape"></a>

```python
class Var:
    """A scalar node on the autodiff tape; .grad accumulates the adjoint."""
    ops = 0                                         # recorded ops + backward steps
    def __init__(self, value, parents=(), backward=lambda g: None):
        self.value = value
        self.grad = 0.0
        self._parents = parents                     # nodes this one depends on
        self._backward = backward                   # pushes adjoint to parents
    def __add__(self, o):
        o = o if isinstance(o, Var) else Var(o)
        Var.ops += 1
        out = Var(self.value + o.value, (self, o))
        def back(g):                                # d(a+b) = 1*g to each parent
            Var.ops += 1
            self.grad += g; o.grad += g
        out._backward = back
        return out
    __radd__ = __add__
    def __mul__(self, o):
        o = o if isinstance(o, Var) else Var(o)
        Var.ops += 1
        out = Var(self.value * o.value, (self, o))
        def back(g):                                # product rule, reversed
            Var.ops += 1
            self.grad += o.value * g; o.grad += self.value * g
        out._backward = back
        return out
    __rmul__ = __mul__

def backprop(node):
    """Topologically sort the tape and replay it backward from `node`."""
    order, seen = [], set()
    def visit(v):
        if v not in seen:
            seen.add(v)
            for p in v._parents:
                visit(p)
            order.append(v)
    visit(node)
    node.grad = 1.0                                 # seed the output adjoint
    for v in reversed(order):
        v._backward(v.grad)
```

Although `Var` implements only `+` and `*`, that is already enough for our
third running example, $y=(uv+u)^2$. Before running the code, let us trace the
entire backward sweep by hand at $u=2$, $v=-3$. The forward pass records three
elementary operations: $t=uv=-6$, then $r=t+u=-4$, and finally
$y=r\cdot r=16$. The backward sweep visits nodes in a reverse topological order
such as $y,r,t,u,v$, ensuring that every node is processed only after all nodes
that depend on it (`backprop` happens to visit $v$ before $u$, which is equally
valid). Each adjoint is the sum of contributions arriving along its outgoing
edges, where each contribution multiplies the consumer's adjoint by the local
derivative:

| node | outgoing edges and their contributions | adjoint |
|----|----|----|
| $y$ | none: the seed | $\bar y=1$ |
| $r$ | both arguments of $y=r\cdot r$: $\bar y\,r+\bar y\,r$ | $\bar r=-8$ |
| $t$ | $r=t+u$: $\bar r\cdot1$ | $\bar t=-8$ |
| $u$ | $r=t+u$ and $t=uv$: $\bar r\cdot1+\bar t\cdot v$ | $\bar u=-8+24=16$ |
| $v$ | $t=uv$: $\bar t\cdot u$ | $\bar v=-16$ |

Direct differentiation of $y=(uv+u)^2$ confirms both answers:
$\partial y/\partial u=2(uv+u)(v+1)=2(-4)(-2)=16$ and
$\partial y/\partial v=2(uv+u)\,u=2(-4)(2)=-16$. Notice how crucial
accumulation is at two places in the graph: $r$ feeds both arguments of the
final product, and $u$ feeds both $t$ and $r$ ([Figure: The tape of $y=(uv+u)^2$ at $u=2$, $v=-3$](#fig_mdl-cal-tape-dag)).
Overwriting instead of adding would leave $\bar r=-4$, and even with $\bar r$
fixed it would leave $\bar u$ as either $-8$ or $24$, depending on which
closure happened to run last. Because an adjoint sums over all outgoing edges
(the chain rule's sum over paths), every backward closure must accumulate with
`+=`.

![The tape of $y=(uv+u)^2$ at $u=2$, $v=-3$. Each box shows the forward value of its node; the orange label shows its adjoint, the derivative of $y$ with respect to that node. The graph is a diamond, not a chain: $u$ feeds both $t=uv$ and $r=t+u$, and $r$ feeds both arguments of $y=r\cdot r$, so the adjoints of $r$ and $u$ are sums of two contributions.](img/mdl-cal-tape-dag.svg)

<a id="fig_mdl-cal-tape-dag" name="fig_mdl-cal-tape-dag"></a>

Recording the same expression with `Var` and running a single backward sweep
gives:

<a id="mdl-matrix-calculus-autodiff-the-tape-1" name="mdl-matrix-calculus-autodiff-the-tape-1"></a>

```python
u, v = Var(2.0), Var(-3.0)
r = u * v + u                                       # t = uv, then r = t + u
y = r * r                                           # r feeds both arguments
backprop(y)
print('our tape  : dy/du = %.4f  dy/dv = %.4f' % (u.grad, v.grad))
```

These match $\bar u$ and $\bar v$ from our hand trace. A production deep
learning framework runs the exact same algorithm at tensor scale and produces
the same two derivatives:

<a id="matrix-calculus-autodiff-tape-check" name="matrix-calculus-autodiff-tape-check"></a>

```python
ut = torch.tensor(2.0, requires_grad=True)
vt = torch.tensor(-3.0, requires_grad=True)
rt = ut * vt + ut
(rt * rt).backward()                                # framework autograd
print('torch     : dy/du = %.4f  dy/dv = %.4f' % (ut.grad, vt.grad))
```

A production framework differs from our toy `Var` engine in three practical
respects, none of which alters the underlying algorithm. First, its nodes hold
entire tensors rather than scalars, so each backward closure implements the VJP
of a whole tensor operation, such as $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ and $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$ ([Backward Rules of a Layer](#subsec_mdl-layer-vjp)) for matrix
multiplication. Second, its library of primitives is much larger, each paired
with a hand-tuned VJP rule. Third, frameworks construct the computation graph in
one of two ways. An *eager tape* records operations dynamically as the program
executes, just as `Var` does. A *tracer*, by contrast, runs the program once on
abstract placeholder inputs to capture its sequence of operations, builds the
linearized forward-mode rule for each step, and then transposes and reverses the
sequence. Both routes produce the exact same backward sweep. Applied to a neural
network, this reverse-mode sweep is what deep learning calls *backpropagation*
(Rumelhart et al., 1988).

PyTorch records eagerly: every operation on a tensor with
`requires_grad=True` appends a node to the graph, and `backward()` replays
those nodes in reverse.

The frameworks also inherit the hypothesis of the dual-number proposition: each
primitive must be differentiable at the argument it receives. Masking is where
this hypothesis fails most often in practice. Suppose that we sum $\log x_i$
over the real entries of a padded vector, and that a `where` sets the padded
entries to zero. A `where` chooses between two values that have both been
computed, so $\log$ still runs on the padding, here $x_2=0$. The forward pass
is unharmed: the $-\infty$ is discarded and the loss is $\log 2\approx0.6931$.
On the backward sweep, however, `where` sends the adjoint $0$ into the
discarded branch, and the VJP of $\log$ multiplies it by the local derivative
$1/0=\infty$. In floating-point arithmetic $0\cdot\infty$ is not $0$ but NaN.

<a id="mdl-matrix-calculus-autodiff-the-tape-2" name="mdl-matrix-calculus-autodiff-the-tape-2"></a>

```python
x = torch.tensor([2.0, 0.0], requires_grad=True)    # x[1] is padding
mask = torch.tensor([True, False])
loss = torch.where(mask, torch.log(x), 0.0).sum()   # sum of log x, real entries
loss.backward()
print('one where   : loss = %.4f, grad =' % loss.item(), x.grad.numpy())
x.grad = None
safe = torch.where(mask, x, 1.0)                    # padding never reaches log
loss = torch.where(mask, torch.log(safe), 0.0).sum()
loss.backward()
print('double where: loss = %.4f, grad =' % loss.item(), x.grad.numpy())
```

The first line reports the gradient $(0.5, \textrm{NaN})$, although the loss
does not depend on the padded entry at all and the true derivative there is
$0$. A single NaN is not a local blemish: every parameter upstream of $x_2$
receives it. The second line shows the standard remedy, the *double where*. An
inner `where` replaces the masked entries by a harmless value, here $1$, before
the primitive sees them, so that no infinite local derivative is ever formed
and the gradient is $(0.5, 0)$. Clamping the argument away from the edge of the
domain serves the same purpose. The same trap awaits $\sqrt{x}$ at $0$, and
with it a norm computed as $\sqrt{\sum_i x_i^2}$ at $\mathbf x=\mathbf 0$.

#### Parameter Gradients <a id="subsec_mdl-param-gradients" name="subsec_mdl-param-gradients"></a>

So far, the Jacobian product [Eq. 34.5.4](#eq_mdl-ad-jacobian-product) has tracked
derivatives with respect to the network's input, whereas training needs
derivatives with respect to its weights. Fortunately, the weight gradients drop
out of the very same backward sweep via the layer VJP rule
([Backward Rules of a Layer](#subsec_mdl-layer-vjp)). For a linear layer
$\mathbf h_k=\mathbf W_k\mathbf h_{k-1}$ with weight matrix $\mathbf W_k$ of
shape $d_k\times d_{k-1}$, that rule reads

$$
\nabla_{\mathbf W_k}\ell=\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top,
$$

<p align="right">(34.5.6)</p>

<a id="eq_mdl-ad-param-grad" name="eq_mdl-ad-param-grad"></a>

the outer product of the adjoint arriving from above and the activation stored
from below. Intuitively, a weight matters in proportion to both how strongly its
output affects the loss and how large its input activation was. What matters for
our cost analysis is how much arithmetic this rule takes.

Forming the outer product $\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top$ takes
$d_kd_{k-1}$ multiplications, the same count as the forward matrix--vector
product $\mathbf W_k\mathbf h_{k-1}$. Passing the adjoint down to the previous
layer, $\bar{\mathbf h}_{k-1}^\top=\bar{\mathbf h}_k^\top\mathbf W_k$, takes
another $d_kd_{k-1}$ multiplications. Measured in multiplications, the backward
sweep therefore costs roughly twice a forward pass, so a forward pass plus a
backward sweep costs about three forward passes, matching the 30 ms figure from
the opening. Forward mode, by contrast, would have to treat every individual
weight as its own input direction, requiring $d_kd_{k-1}$ passes for a single
layer alone. That is why no framework trains neural networks in forward mode.

#### Cost of the Two Modes <a id="subsec_mdl-cost-asymmetry" name="subsec_mdl-cost-asymmetry"></a>

Because we built both engines ourselves, we can measure their operation counts
directly instead of relying on asymptotic arguments. Take
$f(\mathbf x)=(\sum_j x_j^2)^2$ on $n=200$ inputs $x_j=0.01\,j$ for
$j=1,\ldots,200$. We choose a polynomial built solely from $+$ and $\times$ so
that `Var` can record it without adding `exp` and `log` closures (which would
mirror the methods of `Dual`). Its gradient is
$\nabla f=4\bigl(\sum_jx_j^2\bigr)\mathbf x$, and one plain evaluation runs
$2n+1=401$ primitive operations: $n$ squares, $n$ additions, and one final
square. Forward mode will clearly need $200$ passes of $401$ operations each.
Before reading the output below, pause and guess how many operations reverse
mode will take.

<a id="mdl-matrix-calculus-autodiff-the-cost-asymmetry-measured" name="mdl-matrix-calculus-autodiff-the-cost-asymmetry-measured"></a>

```python
n = 200
def f(xs):                       # f: R^n -> R, from + and * alone
    total = 0.0
    for x in xs:
        total = total + x * x
    return total * total         # (sum of squares)^2

xs0 = [0.01 * (j + 1) for j in range(n)]
Dual.ops = 0
grad_fwd = [f([Dual(x, 1.0 if k == j else 0.0) for k, x in enumerate(xs0)]).b
            for j in range(n)]   # forward mode: one pass per input direction
Var.ops = 0
xs = [Var(x) for x in xs0]       # reverse mode: one recorded pass...
backprop(f(xs))                  # ...and one backward sweep for all n partials
grad_rev = [x.grad for x in xs]

gap = max(abs(a - b) for a, b in zip(grad_fwd, grad_rev))
print(f'forward mode: {Dual.ops:,} operations ({n} passes of {2 * n + 1})')
print(f'reverse mode: {Var.ops:,} operations (one recorded pass, one sweep)')
print(f'ratio {Dual.ops / Var.ops:.1f}, largest gradient difference {gap:.1e}')
```

Forward mode executed $80{,}200=n(2n+1)$ operations, whereas reverse mode
executed only $802=2(2n+1)$: $401$ recorded during the forward pass and $401$
backward closures during the sweep. The ratio is $100=n/2$, and the two
gradients agree to every printed digit. For these engines, pass counts differ by
a factor of $n$ and operation counts by $n/2$; at $n=10^8$, that recovers the
factor from the opening up to the same small constant.

At first glance, the measured factor of two might seem to contradict the factor
of three we quoted earlier. It does not: `Var.ops` counts each backward closure
as a single operation, even though the closure for multiplication performs two
multiplications of its own. Counting scalar multiplications directly gives $402$
on the backward sweep against $201$ on the forward pass, so computing the value
and gradient together costs three times the value alone, just as it did for the
linear layer. Including the additions that accumulate adjoints brings the
backward sweep to $1204$ operations and the total factor to four, still well
within the Baur--Strassen bound.

Reverse mode trades memory for this speed. The tape must retain all $401$
recorded intermediate values until the backward sweep consumes them, whereas
forward mode, like the original program, holds only the current values alongside
their tangents.

#### Gradient Checkpointing <a id="subsec_mdl-checkpointing" name="subsec_mdl-checkpointing"></a>

A computation of $T$ recorded steps keeps $T$ intermediate values alive in
memory until the backward sweep reaches them. In a deep neural network, those
values are the activations of every layer for every example in the batch, and
activation memory, rather than arithmetic, is often what caps the batch size or
depth.

The simplest remedy divides the tape into segments of $s$ steps. During the
forward pass, we save only every $s$-th value, the $T/s$ *checkpoints*, and
discard everything in between. When the backward sweep arrives at a segment, it
recomputes that segment's $s$ steps from its saved checkpoint onto a temporary
tape, sweeps that short tape backward, and immediately frees it. At any instant,
memory holds only the $T/s$ checkpoints plus one active segment of length $s$.
Choosing $s$ to balance these two terms minimizes peak memory:

$$
M(s)=\frac{T}{s}+s,
\qquad
\min_s M(s)=M(\sqrt T)=2\sqrt T.
$$

<p align="right">(34.5.7)</p>

<a id="eq_mdl-ad-checkpoint-memory" name="eq_mdl-ad-checkpoint-memory"></a>

The minimum follows either from setting $M'(s)=1-T/s^2=0$ or directly from the
AM--GM inequality $T/s+s\ge2\sqrt T$. Peak memory now grows only as the square
root of the computation length rather than linearly. Because each step is
recomputed once, the extra compute is just one additional forward pass. For
$T=400$, segment lengths $s=1,5,10,20,100,400$ yield peak memory
$M=401,85,50,40,104,401$, with the minimum at $s=20=\sqrt{400}$. At $T=10^4$,
segments of length $s=100$ store just $200$ values instead of $10{,}000$
(Chen et al., 2016). [Figure: Gradient checkpointing on a tape of $T$ steps](#fig_mdl-cal-checkpointing) illustrates
this schedule.

![Gradient checkpointing on a tape of $T$ steps. Plain reverse mode (top) keeps all $T$ values until the backward sweep uses them. Checkpointing (bottom) keeps every $s$-th value; when the backward sweep reaches a segment, the segment is recomputed from its checkpoint and then swept. The memory is $T/s+s$, which is $2\sqrt T$ at $s=\sqrt T$, for one extra forward pass.](img/mdl-cal-checkpointing.svg)

<a id="fig_mdl-cal-checkpointing" name="fig_mdl-cal-checkpointing"></a>

Importantly, checkpointing alters time and memory without changing the gradient
at all, provided the recomputation is deterministic: the recomputed
intermediates are then identical, so the resulting derivatives match plain
reverse mode bit for bit. Deep learning frameworks expose this trade-off at the
level of network blocks, storing only a checkpointed block's input and rerunning
the block during backpropagation. There the proviso needs care. A rerun block
draws a fresh dropout mask unless the state of the random number generator is
restored, batch normalization updates its running statistics a second time, and
nondeterministic GPU kernels need not reproduce the first run's bits. Applying the same idea
recursively inside each segment pushes memory all the way down to $O(\log T)$ at
the cost of $O(T\log T)$ recomputation.

### Composing Jacobian Products <a id="subsec_mdl-composing-products" name="subsec_mdl-composing-products"></a>

Automatic differentiation offers both linear operators our toy engines just built: the
forward-mode JVP $\mathbf J\mathbf v$ and the reverse-mode VJP
$\mathbf u^\top\mathbf J$. Once both are available as composable primitives, we
can compute directional curvature, differentiate through numerical solvers, or
assemble full Jacobians when needed.

#### Jacobian--Vector and Vector--Jacobian Products <a id="subsec_mdl-jvp-vjp" name="subsec_mdl-jvp-vjp"></a>

In [Forward and Reverse Mode](06_chapter_preliminaries.md#subsec_autograd_fwd_rev), we met the framework APIs for both
products. Let us evaluate them on the plane map at $(0.5,0.5)$ with
$\mathbf v=\mathbf u=(1,2)$. Using the Jacobian we computed earlier with `Dual`,
we expect $\mathbf J\mathbf v=(1+2\cdot0.8776,\ 0.5+2)=(2.7552,\ 2.5)$ and
$\mathbf u^\top\mathbf J=(1+2\cdot0.5,\ 0.8776+2)=(2,\ 2.8776)$, and the
framework calls match these values directly.

<a id="mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products" name="mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products"></a>

```python
def plane(z):                                       # (x + sin y, y + x^2/2)
    return torch.stack([z[0] + torch.sin(z[1]), z[1] + 0.5 * z[0]**2])

z0 = torch.tensor([0.5, 0.5])
v, u = torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])
_, Jv = torch.func.jvp(plane, (z0,), (v,))          # forward mode: J v
_, vjp_fn = torch.func.vjp(plane, z0)               # reverse mode: records once,
uJ, = vjp_fn(u)                                     # then u^T J per seed
J = torch.func.jacrev(plane)(z0)                    # one VJP per row
print('J v   =', Jv.numpy().round(4))
print('u^T J =', uJ.numpy().round(4))
print('J     =', J.numpy().astype(float).round(4).tolist())
```

Both a JVP and a VJP cost a single sweep and propagate only a vector of
derivative information, though the VJP must also hold the forward intermediates
on its tape. Assembling a dense $m\times n$ Jacobian takes $\min(m,n)$ sweeps in
the cheaper mode plus $mn$ numbers of storage. Materializing the full matrix is
the right choice when $n$ is small, as in this $2\times2$ example, or when an
algorithm needs its determinant, as in normalizing flows that transform
probability densities by $|\det\mathbf J|$.

#### Hessian--Vector Products <a id="subsec_mdl-hvp" name="subsec_mdl-hvp"></a>

For a model with $n=10^6$ parameters, the Hessian has $10^{12}$ entries, which
would occupy 4 TB in float32. Yet second-order optimization methods rarely need
the matrix itself. Newton's method uses the Hessian only to solve
$\mathbf H\mathbf d=-\nabla\ell$ for the update step $\mathbf d$, and
Newton--CG (or truncated Newton) solves that linear system by conjugate
gradients, an iterative solver that accesses $\mathbf H$ solely through
matrix--vector products $\mathbf H\mathbf v$
(Nocedal & Wright, 2006; Martens, 2010). Can we compute $\mathbf H\mathbf v$
without ever forming $\mathbf H$?

We can, by composing reverse mode and forward mode. Because the Hessian is the
Jacobian of the gradient map $\nabla\ell$, the product $\mathbf H\mathbf v$ is
simply a JVP of the gradient, measuring how fast the gradient changes along
$\mathbf v$:

$$
\mathbf H\mathbf v
   = \mathbf J_{\nabla \ell}\,\mathbf v
   = \left.\frac{d}{dt}\right|_{t=0}\nabla \ell(\mathbf x + t\mathbf v).
$$

<p align="right">(34.5.8)</p>

<a id="eq_mdl-hvp" name="eq_mdl-hvp"></a>

A reverse sweep evaluates $\nabla\ell$, and a forward-mode pass through that
gradient computation, seeded with tangent $\mathbf v$, differentiates it along
$\mathbf v$. This composition is called *forward over reverse*
(Pearlmutter, 1994). Regardless of the dimension $n$, its cost is only a
small constant multiple of computing a single gradient.

Log-sum-exp gives us a clean test with a closed-form answer. Its gradient is the
softmax $\mathbf p$, so its Hessian is the softmax Jacobian
([Section 34.4](#sec_mdl-matrix-calculus), equivalently the covariance matrix of a
one-hot vector $\mathbf e_J$ with $J$ drawn from $\mathbf p$). Therefore,

$$
\mathbf H=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top,
\qquad
\mathbf H\mathbf v=\mathbf p\odot\mathbf v-\mathbf p\,(\mathbf p^\top\mathbf v),
$$

<p align="right">(34.5.9)</p>

<a id="eq_mdl-ad-lse-hessian" name="eq_mdl-ad-lse-hessian"></a>

where $\odot$ denotes entrywise multiplication. Evaluating the right-hand side
requires just $3n$ multiplications and never builds an $n\times n$ matrix. At
$\mathbf x=(1,-0.5,2)$ and $\mathbf v=(1,0.5,-1)$, we have
$\mathbf p=(0.2537,0.0566,0.6897)$ and $\mathbf p^\top\mathbf v=-0.4077$, which
gives

$$
\mathbf H\mathbf v=(0.3571,\ 0.0514,\ -0.4085).
$$

Notice that this is a genuine check, unlike testing on a quadratic
$\tfrac12\mathbf x^\top\mathbf A\mathbf x$. For a quadratic, the gradient at
$\mathbf v$ happens to equal $\mathbf H\mathbf v$, so a buggy implementation
could still pass; for log-sum-exp, $\mathbf H$ varies with $\mathbf x$, and the
gradient at $\mathbf v$, $\operatorname{softmax}(\mathbf v)=(0.574,0.348,0.078)$,
is nowhere near $\mathbf H\mathbf v$.

With both modes available, forward over reverse takes a single line
of code.

<a id="mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up" name="mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up"></a>

```python
x = torch.tensor([1.0, -0.5, 2.0])
v = torch.tensor([1.0, 0.5, -1.0])
lse = lambda x: torch.logsumexp(x, 0)
_, Hv = torch.func.jvp(torch.func.grad(lse), (x,), (v,))  # forward over reverse
p = torch.softmax(x, 0)
print('forward over reverse :', Hv.numpy().round(4))
print('p*v - p (p.v)        :', (p * v - p * (p @ v)).numpy().round(4))
```

The computed products match [Eq. 34.5.9](#eq_mdl-ad-lse-hessian) to full printed
precision, without ever forming the $3\times3$ Hessian matrix. In
Exercise [Hessian--vector product](#ex_mdl-matrix-calculus-autodiff-hessian-vector-product), you
will build the same product directly from our `Dual` and `Var` classes and
compare forward-over-reverse with reverse-over-reverse.

#### Implicit Differentiation <a id="subsec_mdl-implicit-diff" name="subsec_mdl-implicit-diff"></a>

Not every quantity of interest comes from an explicit formula. Many are defined
implicitly as the solution to an equation and computed by an iterative solver:
the fixed point of a recurrence, the equilibrium of a physical system, or the
minimizer of an inner optimization problem. Recording twenty Newton iterations
on a tape and backpropagating through all of them does work, but it stores
every intermediate iterate and differentiates the particular trajectory the
solver happened to follow. Can we obtain the derivative from the defining
equation alone?

Start with the simplest possible case: a single equation in one unknown,
$g(x,\theta)=x^2-\theta=0$, whose solution is $x^\star=\sqrt\theta$. Instead of
differentiating the closed form, differentiate the identity
$x^\star(\theta)^2-\theta\equiv0$ directly with respect to $\theta$. That gives
$2x^\star\,dx^\star/d\theta-1=0$, and solving for the derivative yields

$$
\frac{dx^\star}{d\theta}=\frac{1}{2x^\star}=\frac{1}{2\sqrt\theta},
$$

which is indeed the derivative of $\sqrt\theta$ (equal to $0.25$ at $\theta=4$).
Crucially, we never used an explicit formula for $x^\star$, only the equation
$g(x,\theta)=0$ and the value of the solution itself.

The general result is the *implicit function theorem* (Rudin, 1976), which
we state without proof. Let $\mathbf g(\mathbf x,\boldsymbol\theta)$ map
$\mathbb R^d\times\mathbb R^p$ to $\mathbb R^d$, suppose $\mathbf g$ is
continuously differentiable near a solution $(\mathbf x^\star,\boldsymbol\theta)$
of $\mathbf g=\mathbf 0$, and suppose the Jacobian
$\partial\mathbf g/\partial\mathbf x$ is invertible there. Then, in a
neighborhood of $\boldsymbol\theta$, the solution is a differentiable function
$\mathbf x^\star(\boldsymbol\theta)$. Applying the chain rule to the identity
$\mathbf g(\mathbf x^\star(\boldsymbol\theta),\boldsymbol\theta)\equiv\mathbf 0$
gives
$\frac{\partial\mathbf g}{\partial\mathbf x}\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
+\frac{\partial\mathbf g}{\partial\boldsymbol\theta}=\mathbf 0$, and therefore

$$
\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
   = -\Bigl(\frac{\partial\mathbf g}{\partial\mathbf x}\Bigr)^{\!-1}
     \frac{\partial\mathbf g}{\partial\boldsymbol\theta}.
$$

<p align="right">(34.5.10)</p>

<a id="eq_mdl-implicit-grad" name="eq_mdl-implicit-grad"></a>

Both Jacobians on the right are evaluated solely at the solution
$(\mathbf x^\star,\boldsymbol\theta)$. Computing the full derivative matrix
costs one linear solve with $\partial\mathbf g/\partial\mathbf x$ per parameter,
regardless of how many iterations the solver took. Even better, in VJP form it
takes just a single linear solve for all parameters combined:
$\mathbf u^\top\partial\mathbf x^\star/\partial\boldsymbol\theta
=-\mathbf a^\top\partial\mathbf g/\partial\boldsymbol\theta$, where the adjoint
vector $\mathbf a$ solves
$(\partial\mathbf g/\partial\mathbf x)^\top\mathbf a=\mathbf u$.

This same principle powers several major techniques in machine learning: the
adjoint method for differentiating through ODE solvers
([The Adjoint Method](35_chapter_mdl-dynamics.md#sec_mdl-adjoint-method)), deep equilibrium models
(Bai et al., 2019) that define an entire layer as a fixed point
$\mathbf z^\star=\mathbf f(\mathbf z^\star,\boldsymbol\theta)$ and train it
via [Eq. 34.5.10](#eq_mdl-implicit-grad), and gradient-based hyperparameter tuning
through an inner minimization.

Let us test [Eq. 34.5.10](#eq_mdl-implicit-grad) on a nonlinear $2\times2$ system,
$g_1=x_1^2+\theta x_2-2=0$ and $g_2=x_1x_2+\theta-1=0$, solved with twenty
Newton steps, and check the implicit gradient against a central difference of
the solver's output.

<a id="mdl-matrix-calculus-autodiff-differentiating-through-equations" name="mdl-matrix-calculus-autodiff-differentiating-through-equations"></a>

```python
# Implicit gradient dx*/dtheta = -(dg/dx)^{-1} dg/dtheta on a 2x2 system,
# checked against a finite difference of the solver output
def g(x, th):                        # g(x, theta) = 0 defines x*(theta)
    return np.array([x[0]**2 + th * x[1] - 2, x[0] * x[1] + th - 1])

def dg_dx(x, th):                    # Jacobian in x, evaluated at (x, th)
    return np.array([[2 * x[0], th], [x[1], x[0]]])

def solve(th):                       # Newton iteration, from a fixed start
    x = np.array([1.0, 1.0])
    for _ in range(20):
        x = x - np.linalg.solve(dg_dx(x, th), g(x, th))
    return x

th, h = 0.3, 1e-6
xs = solve(th)
dg_dth = np.array([xs[1], 1.0])      # dg/dtheta at the solution
implicit = -np.linalg.solve(dg_dx(xs, th), dg_dth)
fd = (solve(th + h) - solve(th - h)) / (2 * h)
print('implicit-function gradient:', implicit.round(8))
print('finite-difference check   :', fd.round(8))
```

The two vectors agree to the full precision of the finite difference, and none
of the twenty Newton iterations ever appeared in the implicit formula. Because
the derivative depends only on $\mathbf g$ and the solution $\mathbf x^\star$,
any solver that converges to the same root produces the same gradient.

Like any theorem, the implicit function theorem has two clear boundaries, and
both are easy to observe in practice. First, $\partial\mathbf g/\partial\mathbf x$
must be invertible at the solution. In our scalar example $x^2=\theta$, at
$\theta=0$ we have $\partial g/\partial x=2x^\star=0$, so the formula divides by
zero, reflecting the vertical tangent of $\sqrt\theta$ at the origin. Second,
the formula assumes the solver has actually converged. To see what goes wrong
when it has not, let us run Newton's method on $x^2=4$ starting from $x=1$ and
stop early after $k=1,2,3$ steps, comparing the implicit formula $1/(2\tilde x_k)$
evaluated at the unconverged iterate $\tilde x_k$ with the derivative of the
$k$-step unrolled solver itself (estimated by a central difference in $\theta$).

<a id="mdl-matrix-calculus-autodiff-implicit-differentiation-1" name="mdl-matrix-calculus-autodiff-implicit-differentiation-1"></a>

```python
def newton(theta, k, x=1.0):                        # k Newton steps on x^2 = theta
    for _ in range(k):
        x = x - (x * x - theta) / (2 * x)
    return x

theta, h = 4.0, 1e-6
for k in (1, 2, 3):
    x_k = newton(theta, k)
    unrolled = (newton(theta + h, k) - newton(theta - h, k)) / (2 * h)
    print(f'k={k}: x = {x_k:.5f}, formula {1 / (2 * x_k):.4f}, '
          f'unrolled {unrolled:.4f}, exact 0.25')
```

After one, two, and three steps, Newton's method reaches $2.5$, $2.05$, and
$2.00061$. Against the true derivative $0.25$, the implicit formula returns
$0.2000$, $0.2439$, and $0.2499$, while the unrolled derivative gives $0.5000$,
$0.2900$, and $0.2509$. Both are inaccurate before convergence: the implicit
formula inherits the solver's residual error, and the unrolled derivative, which
differentiates the truncated iteration path, is even further off here. The
remedy is straightforward: let the solver converge first.

One fundamental problem remains open. Automatic differentiation computes the
product $\mathbf J_K\cdots\mathbf J_1$ accurately up to floating-point rounding,
but it cannot alter the value of that product. Across many layers, a long
product of Jacobians can still shrink or explode geometrically
([Section 34.4](#sec_mdl-matrix-calculus)), and an exact gradient of $10^{-20}$ is no
more useful for training than zero. Controlling vanishing and exploding
gradients requires careful initialization and architectural choices, which we
take up starting in [Section 4.4](09_chapter_multilayer-perceptrons.md#sec_numerical_stability).

### Summary <a id="summary-5" name="summary-5"></a>

The derivative of a program is the product of the Jacobians of its elementary
steps, and automatic differentiation evaluates that product against a seed
vector so that every step is a matrix--vector product rather than a
matrix--matrix product. Forward mode runs the program on dual numbers to compute
one Jacobian--vector product (one input direction) per pass; reverse mode
records a tape during the forward pass and replays it backward to compute one
vector--Jacobian product (one output direction) per pass. The shape of the
Jacobian determines which mode is cheaper. Because a scalar loss has a single
output, one reverse sweep yields all parameter gradients at roughly three times
the cost of evaluating the loss. On $(\sum_j x_j^2)^2$ with $n=200$ inputs,
reverse mode took $802$ operations against $80{,}200$ for forward mode. The
tape's memory grows linearly with the computation length $T$, and gradient
checkpointing lowers peak memory to $2\sqrt T$ for one extra forward pass.
Finally, composing forward mode over reverse mode computes Hessian--vector
products at a small constant multiple of one gradient evaluation, and the
implicit function theorem differentiates a solver's output with a single linear
solve at the converged solution.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. [code] **Dual and complex steps.** Take
   $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ at $\mathbf x_0=(0.5,0.5)$ and the
   second column $\mathbf J\mathbf e_2=(\cos0.5,\ 1)$ of its Jacobian. The
   central difference
   $(\mathbf f(\mathbf x_0+t\mathbf e_2)-\mathbf f(\mathbf x_0-t\mathbf e_2))/(2t)$
   has an error of order $t^2$ from truncation plus an error of order $u/t$
   from rounding, where $u\approx10^{-16}$ is the float64 unit roundoff.
    1. Predict the best step and the smallest error, then check the prediction
       for $t=10^{-1},10^{-2},\ldots,10^{-12}$ (you should find about
       $2\times10^{-11}$ near $t=10^{-5}$). Compare with one pass of `Dual`
       seeded with $\mathbf e_2$. Why does no step size enter the dual
       computation?
    1. Repeat (a) for the first column $\mathbf J\mathbf e_1$, and explain why
       the central difference is exact there for every $t$, up to rounding.
       (Hint: $\mathbf f$ is a polynomial of degree two in $x$.)
    1. Replacing $\varepsilon$ by the imaginary unit $i$ gives the complex-step
       estimate $\operatorname{Im}\mathbf f(\mathbf x_0+it\mathbf e_2)/t$
       (Squire & Trapp, 1998), valid for an $\mathbf f$ that extends
       analytically to complex arguments, as this one does. Expand
       $\mathbf f(\mathbf x_0+it\mathbf e_2)$ to third order in $t$ and show that
       the error of the estimate is $O(t^2)$. Why does the estimate subtract no
       nearly equal numbers?
    1. Evaluate the complex-step estimate with NumPy's complex arithmetic for
       $t=10^{-1},10^{-2},\ldots,10^{-20}$ and compare its errors with those of
       (a). Which difference between $\varepsilon^2=0$ and $i^2=-1$ causes the
       $O(t^2)$ error of the complex step?

1. [code] **Hyperparameter gradient.** Ridge regression with one penalty
   $\lambda_j>0$ per feature fits

   $$\mathbf w^\star(\boldsymbol\lambda)=\operatorname*{argmin}_{\mathbf w}\ \|\mathbf X\mathbf w-\mathbf y\|^2+\sum_{j=1}^d\lambda_jw_j^2$$

   on training data $(\mathbf X,\mathbf y)$, and its validation loss on
   data $(\mathbf X_{\text{v}},\mathbf y_{\text{v}})$ is
   $V(\boldsymbol\lambda)=\|\mathbf X_{\text{v}}\mathbf w^\star(\boldsymbol\lambda)-\mathbf y_{\text{v}}\|^2$.
    1. Show that $\mathbf w^\star$ solves
       $\mathbf g(\mathbf w,\boldsymbol\lambda)=(\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda))\,\mathbf w-\mathbf X^\top\mathbf y=\mathbf 0$,
       and use [Eq. 34.5.10](#eq_mdl-implicit-grad) to derive
       $\partial\mathbf w^\star/\partial\boldsymbol\lambda$.
    1. Show that $\nabla_{\boldsymbol\lambda}V=-\mathbf a\odot\mathbf w^\star$,
       where $\mathbf a$ solves one linear system with the matrix
       $\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda)$,
       and give its right-hand side. How many linear solves does the
       forward route through $\partial\mathbf w^\star/\partial\boldsymbol\lambda$
       need for $d$ penalties, and how many does this adjoint route need?
    1. Implement $V$ and the adjoint gradient in NumPy for random data
       with $50$ training examples, $50$ validation examples, and $d=10$
       features. Check the gradient against central differences of $V$.

    *Adapted from Alan Edelman and Steven G. Johnson,
    [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf),
    MIT 18.S096, IAP 2023, Problem 1.*

1. <a id="ex_mdl-matrix-calculus-autodiff-hessian-vector-product" name="ex_mdl-matrix-calculus-autodiff-hessian-vector-product"></a>[code] **Hessian--vector product.** ● The function
   $f(\mathbf x)=\bigl(\sum_j x_j^2\bigr)^2$ of
   [Cost of the Two Modes](#subsec_mdl-cost-asymmetry), evaluated at the inputs `xs0` with
   $n=200$, is built from addition and multiplication alone, so both
   `Dual` and `Var` can evaluate it.
    1. Derive $\nabla f$ and the Hessian $\mathbf H$ of $f$, and write
       $\mathbf H\mathbf v$ in a form that never builds $\mathbf H$.
    1. Draw a random direction $\mathbf v$, wrap each input $x_j$ as
       `Var(Dual(x_j, v_j))`, and run `backprop`. Show that the value
       parts of the resulting adjoints form $\nabla f$ and that their
       $\varepsilon$-parts form $\mathbf H\mathbf v$, and compare both with
       (a) and with the Hessian--vector product of [Hessian--Vector Products](#subsec_mdl-hvp)
       applied to the same $f$. Which operations of the backward closures run in dual
       arithmetic, and why does this make the computation
       forward over reverse in the sense of [Eq. 34.5.8](#eq_mdl-hvp)?
    1. Nest the tape in itself instead. Wrap each input as
       `Var(Var(x_j))` and run `backprop`; the adjoints are now `Var`
       objects. Form $\sum_j(\nabla f)_jv_j$ from them and run `backprop`
       on it to obtain $\mathbf H\mathbf v$ by reverse over reverse.
       Count the `Var` objects that each method creates, for example with
       a counter in `Var.__init__`, and compare both counts with that of
       one plain gradient. Which method records the backward pass, and
       what does that cost in memory?

1. [code] **Checkpointing on the tape.** ● Let
   $x_k=x_{k-1}-0.01\,x_{k-1}^2$ for $k=1,\ldots,T$ with $T=400$ and
   $x_0=1$, and differentiate $x_T$ with respect to $x_0$. `Var` has no
   subtraction, so record each step as `x + (-0.01) * x * x`.
    1. Record the chain on the tape with plain `backprop` and count the
       nodes that the tape holds when the backward sweep starts.
    1. `backprop` seeds the output adjoint with $1$. Generalize it to
       accept any seed. Show that recording a segment
       $x_i\mapsto x_j$ from a fresh leaf for $x_i$ and running the
       generalized `backprop` from $x_j$ with the seed
       $\partial x_T/\partial x_j$ returns $\partial x_T/\partial x_i$ in
       the adjoint of the leaf.
    1. Implement the schedule of [Figure: Gradient checkpointing on a tape of $T$ steps](#fig_mdl-cal-checkpointing) with
       segments of $s$ steps: a forward pass in plain floats that stores
       $x_0,x_s,x_{2s},\ldots$, followed by a backward pass that re-records
       one segment at a time, from the last to the first, and applies (b).
       Check that the result equals the gradient of (a).
    1. For $s\in\{1,5,10,20,100,400\}$, report the number of stored
       checkpoints, the largest tape in steps, and the number of evaluations of the
       step $x\mapsto x-0.01x^2$, the first forward pass included. Confirm
       the memory $T/s+s$ of [Eq. 34.5.7](#eq_mdl-ad-checkpoint-memory), that is
       $401,85,50,40,104,401$, and its minimizer $s=\sqrt T=20$. Repeat the
       sweep for $T=100$ and $T=1600$ over the divisors $s\le800$ of $T$ (a
       single segment of $1600$ steps exceeds Python's default recursion
       limit in `backprop`). How does the minimizing $s$ scale with $T$, and
       how many step evaluations does the best schedule need?

1. [extended] **Equilibrium layer.** ●● A deep equilibrium layer
   (Bai et al., 2019) outputs the fixed point

   $$\mathbf z^\star=\tanh(\mathbf W\mathbf z^\star+\mathbf c),$$

   where $\mathbf c$ depends on the layer's input. Let the loss be
   $\ell=\tfrac12\|\mathbf z^\star-\mathbf y\|^2$, and write
   $\mathbf D=\operatorname{diag}\bigl(1-(z^\star_1)^2,\ldots,1-(z^\star_d)^2\bigr)$
   for the derivative of $\tanh$ at the fixed point.
    1. Show that the map $\mathbf z\mapsto\tanh(\mathbf W\mathbf z+\mathbf c)$
       is a contraction when $\|\mathbf W\|_2<1$, so that the fixed point
       exists and is unique, and that $\mathbf I-\mathbf D\mathbf W$ is
       then invertible. Use [Eq. 34.5.10](#eq_mdl-implicit-grad) to derive
       $\nabla_{\mathbf W}\ell$, and show that it equals
       $(\mathbf D\mathbf a)(\mathbf z^\star)^\top$ for the adjoint
       $\mathbf a$ that solves
       $(\mathbf I-\mathbf D\mathbf W)^\top\mathbf a=\mathbf z^\star-\mathbf y$.
    1. Take $d=20$, a standard normal $\mathbf G\in\mathbb R^{d\times d}$,
       $\mathbf S=\mathbf G+\mathbf G^\top$, and
       $\mathbf W=\rho\,\mathbf S/\|\mathbf S\|_2$ for
       $\rho\in\{0.5,0.9,0.99\}$, and draw the entries of $\mathbf c$ and
       $\mathbf y$ independently from $\mathcal N(0,0.1^2)$. In NumPy,
       compute $\mathbf z^\star$ by fixed-point iteration and the gradient
       of (a) with one linear solve. Check a few of its entries against
       central differences of $\ell$.
    1. Unrolled differentiation runs $K$ iterations from
       $\mathbf z_0=\mathbf 0$ and backpropagates through all of them.
       Implement this backward sweep by hand, one VJP per iteration. Plot
       against $K$ the error of the unrolled gradient relative to the
       gradient of (b), together with the forward error
       $\|\mathbf z_K-\mathbf z^\star\|$. Compare the decay rate of both
       errors with the spectral radius of $\mathbf D\mathbf W$. How does
       the ratio of the two errors behave as $K$ grows, and why? How does
       the memory of each gradient scale with $K$?
    1. Replace the linear solve by $m$ steps of the iteration
       $\mathbf a\leftarrow(\mathbf z^\star-\mathbf y)+(\mathbf D\mathbf W)^\top\mathbf a$
       from $\mathbf a=\mathbf 0$, a truncated Neumann series that
       Geng et al. (2021) use as a *phantom gradient*. Show
       that this truncated adjoint gives the same gradient as
       backpropagation through $m$ iterations started at
       $\mathbf z^\star$. Plot the cosine between the truncated and the
       exact gradient against $m$ for each $\rho$. The gradient for $m=1$
       needs no linear solve and is the Jacobian-free backpropagation of
       Fung et al. (2022). Is it still a descent direction
       for $\ell$?

1. [code] **Second derivatives in one forward pass.** Adjoin $\varepsilon$
   with $\varepsilon^3=0$ (but $\varepsilon^2\neq0$), and write
   $a+b\varepsilon+c\varepsilon^2$ as a triple $(a,b,c)$.
    1. Derive the product
       $(a,b,c)(a',b',c')=(aa',\ ab'+ba',\ ac'+bb'+ca')$, and show that for an
       analytic $\varphi$,
       $\varphi(a+b\varepsilon+c\varepsilon^2)=\varphi(a)+\varphi'(a)\,b\,\varepsilon+\bigl(\varphi'(a)\,c+\tfrac12\varphi''(a)\,b^2\bigr)\varepsilon^2$.
    1. Implement `Dual2` with `__add__`, `__mul__`, `sin`, and `exp`, and
       evaluate $f(x)=\sin(x^2)+e^x$ on $(1.3,1,0)$. Show that the result is
       $(f(1.3),\ f'(1.3),\ \tfrac12f''(1.3))$, and check
       $f''(1.3)\approx-3.2806$ against the hand formula
       $f''(x)=2\cos x^2-4x^2\sin x^2+e^x$.
    1. For $\ell:\mathbb R^n\to\mathbb R$ with inputs seeded by a direction
       $\mathbf v$, what does the $\varepsilon^2$-part return? (Answer:
       $\tfrac12\mathbf v^\top\mathbf H\mathbf v$, a number.) How many such
       passes give the vector $\mathbf H\mathbf v$ by polarization, against one
       forward-over-reverse pass?
    1. Write $\varepsilon$ as a $3\times3$ matrix with $\varepsilon^3=\mathbf 0$
       and verify the product of (a) by matrix multiplication.

[Discussions](https://d2l.discourse.group/t/36827)

## Integral Calculus <a id="sec_mdl-integral_calculus" name="sec_mdl-integral_calculus"></a>

Earlier chapters used continuous random variables without asking how their
probabilities are computed. We described a normal distribution by its density
([Squared Loss and Gaussian Noise](07_chapter_linear-regression.md#subsec_normal_distribution_and_squared_loss)), wrote an expected loss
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
\sum_{i=0}^{N-1}\frac1N\Bigl(\frac iN\Bigr)^2
=\frac{1}{N^3}\sum_{i=0}^{N-1}i^2
=\frac{(N-1)N(2N-1)}{6N^3}
=\frac13-\frac1{2N}+\frac1{6N^2},
$$

where the middle step uses the classical identity
$\sum_{i=0}^{N-1}i^2=(N-1)N(2N-1)/6$. As $N$ grows, the rectangle sums converge
to $\tfrac13$, missing the limit by roughly $\tfrac1{2N}$, an error of first
order in the slice width $\epsilon$.

The helper function `left_sum` implements this **left-endpoint rule** for any
function $f$: divide $[a,b]$ into slices of width $\epsilon$ and evaluate $f$
at the left end of each slice, as shown in [Figure: Left-endpoint rectangles under $f(x)=x/(1+x^2)$ on $\[0,2\]$ for slice…](#fig_mdl-riemann). We will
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
left endpoints. More generally, a *partition* $P:a=x_0<x_1<\cdots<x_N=b$ cuts
$[a,b]$ into subintervals, a *tag* $\xi_i\in[x_{i-1},x_i]$ picks one sample
point inside each slice, and the *mesh* $\|P\|=\max_i(x_i-x_{i-1})$ measures
the width of the widest slice. A bounded function $f$ is **Riemann integrable**
on $[a,b]$ if there is a single number $I$ that every tagged sum approaches as
the mesh shrinks to zero, regardless of how the tags are chosen:

$$
\int_a^b f(x)\,dx = I = \lim_{\|P\|\to0}\sum_{i=1}^N f(\xi_i)(x_i-x_{i-1}).
$$

<p align="right">(34.6.1)</p>

<a id="eq_mdl-riemann" name="eq_mdl-riemann"></a>

In short, the definite integral is the common limit of the slice sums as the
slices become arbitrarily thin. Our hand calculation above establishes
$\int_0^1x^2\,dx=\tfrac13$. Every continuous function on $[a,b]$ is Riemann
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
$\int_a^b f\,dx\le\int_a^b g\,dx$. Second, it is **additive over
subintervals**: for any $a\le b\le c$,
$\int_a^c f\,dx=\int_a^b f\,dx+\int_b^c f\,dx$, because any partition that
includes the point $b$ splits cleanly into a partition of $[a,b]$ and a
partition of $[b,c]$.

**The running example.** Until we reach the Gaussian integral, we will carry
one concrete example through the section:

$$
\int_0^2\frac{x}{1+x^2}\,dx=\tfrac12\log5\approx 0.80472.
$$

We will see why its value is $\tfrac12\log5$ once we establish the evaluation
rule [Eq. 34.6.4](#eq_mdl-ftc-eval). [Figure: Left-endpoint rectangles under $f(x)=x/(1+x^2)$ on $\[0,2\]$ for slice…](#fig_mdl-riemann) illustrates
left-endpoint rectangles under this curve at three slice widths.

![Left-endpoint rectangles under $f(x)=x/(1+x^2)$ on $[0,2]$ for slice widths $\epsilon=0.5$, $0.2$, and $0.05$. Each slice takes the height of $f$ at its left endpoint, and the rectangle sums approach the area $\tfrac12\log 5$ as $\epsilon\to0$.](img/mdl-cal-riemann.svg)

<a id="fig_mdl-riemann" name="fig_mdl-riemann"></a>

How quickly do the left sums converge to $\tfrac12\log5$? For $x^2$ on $[0,1]$
the error was $\tfrac1{2N}=\tfrac\epsilon2$. If first-order convergence is
typical, making the slices ten times thinner should reduce the error by a
factor of ten. Let us check by printing the error alongside $0.2\,\epsilon$.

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

Rectangles below the horizontal axis have negative height $f(\xi_i)<0$ and
enter the Riemann sum with a minus sign. The integral therefore measures
*signed* area: regions where $f<0$ contribute negatively, as in
$\int_0^1(-1)\,dx=-1$. By convention, integrating from right to left also
negates the result, $\int_b^a f\,dx=-\int_a^b f\,dx$. This convention ensures
that additivity holds regardless of how $a$, $b$, and $c$ are ordered.
[Figure: Signed area](#fig_mdl-signed-area) illustrates both conventions on a single curve.

![Signed area. Lobes above the axis count positively and the lobe below counts negatively, so $\int_a^b f$ totals the shaded regions with their signs; reversing the limits traverses the same area from right to left and negates the total.](img/mdl-cal-signed-area.svg)

<a id="fig_mdl-signed-area" name="fig_mdl-signed-area"></a>

### The Fundamental Theorem <a id="the-fundamental-theorem" name="the-fundamental-theorem"></a>

#### The Theorem <a id="the-theorem" name="the-theorem"></a>

Adding slices gave $\tfrac13$ for $x^2$ only because $\sum i^2$ happens to have
a closed form. For our running example, the left sum is
$\sum_i\epsilon\cdot i\epsilon/(1+i^2\epsilon^2)$, and no algebraic identity
collapses it. We need a way to evaluate integrals without adding slices at all.

The breakthrough comes from treating the upper limit as a variable. Fix a base
point $a$ and define the **area-so-far function**

$$
F(x) = \int_a^x f(y)\,dy,
$$

<p align="right">(34.6.2)</p>

<a id="eq_mdl-area-fn" name="eq_mdl-area-fn"></a>

which records the signed area accumulated from $a$ out to $x$. This single
function encodes every definite integral of $f$: by additivity, the area over
any interval $[x_1,x_2]$ is simply the difference of two accumulated areas,

$$
\int_{x_1}^{x_2} f(x)\,dx = F(x_2) - F(x_1),
$$

as shown in [Figure: The area under $f$ from $x_1$ to $x_2$ as the difference of two areas…](#fig_mdl-area-subtract). Finding $F$ therefore solves the
whole problem.

![The area under $f$ from $x_1$ to $x_2$ as the difference of two areas accumulated from the base point $a$ at the plot's left edge: $\int_{x_1}^{x_2} f\,dx=\int_a^{x_2} f\,dx-\int_a^{x_1} f\,dx$.](img/mdl-cal-sub-area.svg)

<a id="fig_mdl-area-subtract" name="fig_mdl-area-subtract"></a>

How does $F$ change when we nudge $x$ slightly to the right?
[Figure: The area-so-far $F(x)$ under $f(y)=y/(1+y^2)$ from $a=0$ to $x=1.2$…](#fig_mdl-ftc-sliver) shows the accumulated area up to $x$ alongside the
thin strip of width $\epsilon$ added by moving to $x+\epsilon$. That strip is
nearly a rectangle of height $f(x)$, so $F(x+\epsilon)-F(x)\approx\epsilon f(x)$.
Dividing by $\epsilon$ suggests that $F'(x)=f(x)$.

![The area-so-far $F(x)$ under $f(y)=y/(1+y^2)$ from $a=0$ to $x=1.2$ (light), and the strip added by moving to $x+\epsilon$ (dark). The strip is close to the dashed rectangle of height $f(x)$, so $F(x+\epsilon)-F(x)\approx\epsilon f(x)$.](img/mdl-cal-ftc-sliver.svg)

<a id="fig_mdl-ftc-sliver" name="fig_mdl-ftc-sliver"></a>

**Theorem (Fundamental theorem of calculus).** *Let $f$ be Riemann integrable
on $[a,b]$, let $F(x)=\int_a^x f(y)\,dy$, and let $f$ be continuous at a point
$x\in(a,b)$. Then $F$ is differentiable at $x$ and*

$$
\frac{dF}{dx}(x) = f(x).
$$

<p align="right">(34.6.3)</p>

<a id="eq_mdl-ftc" name="eq_mdl-ftc"></a>

*In words, the rate at which area accumulates equals the current height of the
curve.*

**Proof.** Nudge $x$ by $\epsilon>0$ and look at the added area. By
[Eq. 34.6.2](#eq_mdl-area-fn) and additivity, the change is a single sliver,

$$
F(x+\epsilon) - F(x) = \int_x^{x+\epsilon} f(y)\,dy .
$$

Let $m_\epsilon = \inf_{[x,x+\epsilon]} f$ and
$M_\epsilon = \sup_{[x,x+\epsilon]} f$ be the tightest constant bounds on $f$
over this sliver; both are finite because an integrable function is bounded.
Since $m_\epsilon\le f\le M_\epsilon$ throughout $[x,x+\epsilon]$, monotonicity
of the integral traps the sliver's area between two rectangles of width
$\epsilon$:

$$
\epsilon\, m_\epsilon
\ \le\ F(x+\epsilon) - F(x)\ \le\
\epsilon\, M_\epsilon .
$$

Now divide through by $\epsilon$. Because $f$ is continuous at $x$, for any
$\delta>0$ the entire interval $[x,x+\epsilon]$ eventually lies inside the
region where $|f(y)-f(x)|<\delta$. Both $m_\epsilon$ and $M_\epsilon$ therefore
converge to $f(x)$ as $\epsilon \to 0$, and the squeeze forces
$\lim_{\epsilon\to 0}\frac{F(x+\epsilon)-F(x)}{\epsilon}=f(x)$. When
$\epsilon<0$, the sliver sits to the left of $x$, and the same bounds hold with
both sign flips canceling in the difference quotient. That limit is $F'(x)$.
$\blacksquare$

Notice that the proof used only monotonicity and additivity, the two properties
we read off the definition. The theorem turns the problem of finding an area
into the problem of finding an **antiderivative**, a function $G$ satisfying
$G'=f$, which we can often read straight off the derivative table in
[Computing Derivatives](#sec_mdl-derivative_table). Any antiderivative yields the definite
integral via the **evaluation rule**: *if $f$ is continuous on $[a,b]$ and
$G'=f$ on all of $[a,b]$, then*

$$
\int_a^b f(x)\,dx = G(b) - G(a).
$$

<p align="right">(34.6.4)</p>

<a id="eq_mdl-ftc-eval" name="eq_mdl-ftc-eval"></a>

Why does any antiderivative work, not just $F$? Because $F$ and $G$ share the
same derivative $f$ on $(a,b)$, so their difference $G-F$ has derivative zero
and must be constant by the mean value theorem ([The Mean Value Theorem](#sec_mdl-mvt)). That
additive constant cancels out in $G(b)-G(a)=F(b)-F(a)=\int_a^b f\,dx$.

The requirement "on all of $[a,b]$" is essential. Since $(-1/x)'=x^{-2}$,
blindly applying the rule gives $\int_{-1}^1x^{-2}\,dx=[-1/x]_{-1}^1=-2$, a
negative answer for a strictly positive integrand. The rule does not apply here
because $G'=f$ breaks down at $x=0$, where neither function is defined; in fact
the integral diverges ([Improper Integrals](#subsec_mdl-improper-integrals)).

Read backwards, every derivative formula becomes an integral: $(y^3)'=3y^2$
gives $\int_0^1y^2\,dy=\tfrac13$ without a single slice, and $(e^t)'=e^t$ gives
$\int_0^xe^t\,dt=e^x-1$. For our running example, try
$G(x)=\tfrac12\log(1+x^2)$. By the chain rule,
$G'(x)=\tfrac12\cdot\frac{2x}{1+x^2}=\frac{x}{1+x^2}$, so

$$
\int_0^2\frac{x}{1+x^2}\,dx=G(2)-G(0)=\tfrac12\log5-\tfrac12\log1=\tfrac12\log5,
$$

confirming the limit our Riemann sums were approaching.

**The error of the left rule.** The evaluation rule also explains where the
constant $0.2$ in the left-sum error came from. On the slice starting at $x_i$,
a first-order expansion gives $f(x)\approx f(x_i)+f'(x_i)(x-x_i)$. Integrating
over $[x_i,x_i+\epsilon]$ shows that the true area of the slice exceeds its
rectangle $\epsilon f(x_i)$ by roughly $\tfrac{\epsilon^2}2f'(x_i)$. Summing
these triangular excesses across all slices yields $\tfrac\epsilon2$ times a
left sum of $f'$, which approximates
$\tfrac\epsilon2\int_a^bf'\,dx=\tfrac\epsilon2(f(b)-f(a))$. To first order in
$\epsilon$,

$$
\text{left sum}-\int_a^b f(x)\,dx\approx\frac\epsilon2\bigl(f(a)-f(b)\bigr).
$$

For $x^2$ on $[0,1]$ this gives $-\tfrac\epsilon2=-\tfrac1{2N}$, matching the
leading error term we found by hand. For the running example, $f(0)=0$ and
$f(2)=0.4$ give $-0.2\,\epsilon$. This estimate is numerical analysis rather
than pure calculus, yet it accounts for the residual error in three more
experiments in this section and serves as the baseline against which random
sampling is judged in [Monte Carlo Estimation](33_chapter_mdl-probability-statistics.md#subsec_mdl-monte-carlo).

The fundamental theorem actually tells us more than $\int_0^2f=G(2)-G(0)$: the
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
\int_a^\infty f(x)\,dx = \lim_{b\to\infty}\int_a^b f(x)\,dx ,
$$

<p align="right">(34.6.5)</p>

<a id="eq_mdl-improper" name="eq_mdl-improper"></a>

the area accumulated out to $b$ in the limit of large $b$. If this limit exists
and is finite, the integral *converges*; otherwise it *diverges*. To integrate
over the entire real line, we split $\int_{-\infty}^\infty f\,dx$ at any
convenient point into two one-sided improper integrals, and *both* must
converge independently. A symmetric limit is not enough: $\int_{-b}^b x\,dx=0$
for every $b$, yet $\int_0^\infty x\,dx=\infty$, so $\int_{-\infty}^\infty
x\,dx$ does not exist.

The power law $x^{-s}$ (with exponent $s>0$) is the standard benchmark for
deciding whether a tail decays fast enough to enclose finite area. Applying the
evaluation rule on $[1,b]$ and taking $b\to\infty$ gives

$$
\begin{aligned}
\int_1^b x^{-s}\,dx &= \frac{b^{1-s}-1}{1-s} \\
&\xrightarrow{\ b\to\infty\ }
\begin{cases} \dfrac{1}{s-1}, & s>1\ \text{(converges)},\\[1ex] \infty, & s\le 1\ \text{(diverges)}.\end{cases}
\end{aligned}
$$

(At $s=1$ the expression reads $0/0$; the definite integral is $\log b$, which
is the limit of the formula as $s\to 1$ and diverges as $b\to\infty$.) Thus
$\int_1^\infty x^{-2}\,dx=1$ whereas $\int_1^\infty x^{-1}\,dx=\infty$: the
dividing line between finite and infinite area lies right at $s=1$.

Power laws are the canonical **heavy-tailed** distributions
([Section 36.1](33_chapter_mdl-probability-statistics.md#sec_mdl-random_variables), which also examines how heavy tails affect
averages). For a density with tail $p(x)\propto x^{-s}$, the normalizing
constant is finite only when $s>1$, and the mean, tested by applying the same
criterion to $x\cdot x^{-s}=x^{1-s}$, is finite only when $s>2$.

The same limiting device handles an integrand that blows up at an endpoint:
$\int_0^1 f\,dx=\lim_{a\to0^+}\int_a^1 f\,dx$. For the power law $x^{-s}$, the
condition reverses:

$$
\int_0^1x^{-s}\,dx=\lim_{a\to0^+}\frac{1-a^{1-s}}{1-s}=\frac1{1-s}\quad\text{for } s<1,
$$

while the integral diverges for $s\ge1$. At $s=\tfrac12$, for instance,
$x^{-1/2}$ shoots to infinity at $0$, yet the area under it is only $2$. Near
infinity, a power law must fall faster than $1/x$ to have finite area; near
zero, it must grow more slowly than $1/x$.

When we approximate an improper integral numerically, two distinct errors enter:
we cut off the domain at a finite $b$, and we sum slices of finite width
$\epsilon$. For $\int_0^\infty e^{-x}\,dx = 1$, we can separate the two. Below
we print the exact partial integral $\int_0^b e^{-x}\,dx = 1-e^{-b}$ (from the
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
\int_a^b u(x)\,v'(x)\,dx
= \Bigl[\,u(x)\,v(x)\,\Bigr]_a^b - \int_a^b u'(x)\,v(x)\,dx ,
$$

<p align="right">(34.6.6)</p>

<a id="eq_mdl-parts" name="eq_mdl-parts"></a>

where $[\,h(x)\,]_a^b$ is shorthand for $h(b)-h(a)$. The proof takes one line:
by the product rule, $uv$ is an antiderivative of $u'v + uv'$, so
[Eq. 34.6.4](#eq_mdl-ftc-eval) gives
$\int_a^b (u'v + uv')\,dx = [\,u(x)v(x)\,]_a^b$, and subtracting
$\int_a^b u'v\,dx$ from both sides yields [Eq. 34.6.6](#eq_mdl-parts).

What this formula does is shift a derivative from one factor onto the other at
the cost of a boundary term. It pays off whenever the new integrand $u'v$ is
simpler than $uv'$. Choosing $u(x)=x$ and $v'(x)=e^{-x}$ (so $u'=1$ and
$v=-e^{-x}$), applying [Eq. 34.6.6](#eq_mdl-parts) on $[0,b]$, and letting
$b\to\infty$ gives

$$
\int_0^\infty x\,e^{-x}\,dx
= \Bigl[\,-x\,e^{-x}\,\Bigr]_0^\infty + \int_0^\infty e^{-x}\,dx
= 0 + 1 = 1 .
$$

The boundary term vanishes because $x e^{-x}\to 0$ at both endpoints, leaving
the improper integral we just evaluated. This integral is the mean of the
exponential distribution ([Section 36.3](33_chapter_mdl-probability-statistics.md#sec_mdl-distributions)).

Because expectations are integrals of products, a recurring trick in
probability and machine learning is to shift a derivative off an intractable
factor and onto a tractable one. The bell curve shows this technique at its
cleanest. Consider the unnormalized bell weight $w(z)=e^{-z^2/2}$, which
satisfies $w'(z)=-z\,w(z)$. Let $g$ be continuously differentiable with
$g(z)w(z)\to0$ as $z\to\pm\infty$, and suppose the two integrals below
converge. Integrating by parts on $[-a,b]$ and then taking $a\to\infty$ and
$b\to\infty$ separately yields

$$
\int_{-\infty}^{\infty}g'(z)\,w(z)\,dz
=\Bigl[\,g(z)\,w(z)\,\Bigr]_{-\infty}^{\infty}-\int_{-\infty}^{\infty}g(z)\,w'(z)\,dz
=\int_{-\infty}^{\infty}z\,g(z)\,w(z)\,dz .
$$

<p align="right">(34.6.7)</p>

<a id="eq_mdl-stein-1d" name="eq_mdl-stein-1d"></a>

Under the bell weight, multiplying by $z$ has the same effect as
differentiating $g$. Both hypotheses hold for every polynomial $g$. Taking
$g(z)=z$ gives $\int z^2 w\,dz=\int w\,dz$: the mean of $z^2$ under the bell
weight is $1$, regardless of what the normalizing constant $\int w\,dz$ turns
out to be (we will show it is $\sqrt{2\pi}$ in
[Eq. 34.6.14](#eq_mdl-normal-normalizer)). Taking $g(z)=z^3$ gives
$\int z^4 w\,dz=3\int z^2 w\,dz=3\int w\,dz$, so the mean of $z^4$ is $3$. Once
$w$ is normalized into the standard normal density $p=w/\sqrt{2\pi}$, this
becomes $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$, known as Stein's identity for
the standard normal. Shifting a derivative from an unknown factor onto a known
one is also the key step behind score matching
([Section 38.6](35_chapter_mdl-dynamics.md#sec_mdl-score-matching-diffusion-flow), (Hyvarinen, 2005)). In
$\mathbb{R}^d$, the corresponding rule moves a divergence instead of a
one-dimensional derivative; [Divergence, Laplacian, and Integration by Parts](35_chapter_mdl-dynamics.md#sec_mdl-dyn-vector-calculus) introduces
the divergence, the Laplacian, and that multivariable identity where they are
first needed.

#### Substitution <a id="substitution" name="substitution"></a>

Reading the chain rule backwards through the evaluation rule produces the
substitution rule. Suppose $u$ is continuously differentiable on $[a,b]$ and
$f$ is continuous on an interval containing $u([a,b])$, with antiderivative
$G$. By the chain rule, $(G\circ u)'(x)=f(u(x))\,u'(x)$, so

$$
\int_a^b f(u(x))\,u'(x)\,dx=\int_a^b (G\circ u)'(x)\,dx=G(u(b))-G(u(a))=\int_{u(a)}^{u(b)}f(y)\,dy .
$$

Read from right to left, this is the **change-of-variables formula**

$$
\int_{u(a)}^{u(b)} f(y)\,dy = \int_a^b f(u(x))\,\frac{du}{dx}\,dx .
$$

<p align="right">(34.6.8)</p>

<a id="eq_mdl-change_var" name="eq_mdl-change_var"></a>

In words, an integral over $y$ can be rewritten as an integral over $x$
provided we multiply the integrand by the local stretch factor $du/dx$. Note
that $u$ does not even need to be monotone.

A single thin slice makes the stretch factor transparent. Partition $[a,b]$
into slices of width $\epsilon$. The map $u$ carries the slice at $x$ to a
slice of width approximately $\epsilon\,u'(x)$ at $y=u(x)$, where the curve has
height $f(y)=f(u(x))$. Its area is therefore $f(u(x))\,u'(x)\,\epsilon$, which
is the quantity the $x$-integral sums ([Figure: A thin sliver under the substitution $y=u(x)$](#fig_mdl-rect-transform)).

![A thin sliver under the substitution $y=u(x)$. Left, the $x$ side (the right-hand side of the formula): a sliver of width $\epsilon$ at $x$ and height $f(u(x))$. Right, the $y$ side: its image, of width $\epsilon\,u'(x)$ and the same height. Matching the two areas requires the factor $du/dx$.](img/mdl-cal-rect-trans.svg)

<a id="fig_mdl-rect-transform" name="fig_mdl-rect-transform"></a>

In practice, substitution works by spotting the pattern $f(u(x))\,u'(x)$ inside
an integrand. In $\int_0^1 x\,e^{-x^2}\,dx$, set $u(x)=x^2$ so $u'(x)=2x$: the
integrand is $\tfrac12 e^{-u(x)}u'(x)$, and

$$
\int_0^1x\,e^{-x^2}\,dx=\frac12\int_0^1e^{-y}\,dy=\frac{1-e^{-1}}2\approx 0.316 .
$$

Here the factor $x$ supplied the $u'(x)$ that substitution needs. Remove that
$x$ and we are left with $\int e^{-x^2}\,dx$, which has no elementary
antiderivative and is the very integral behind the bell curve's normalizer
$1/\sqrt{2\pi}$. To evaluate it in [Eq. 34.6.13](#eq_mdl-gaussian-integral), we will
obtain the missing factor by moving to two dimensions and switching to polar
coordinates.

### Multiple Integrals <a id="multiple-integrals" name="multiple-integrals"></a>

From this point on we quote two standard theorems without proof, both from
(Folland, 1999): Fubini's theorem and the multivariable change-of-variables
formula.

#### Double Integrals and Fubini's Theorem <a id="double-integrals-and-fubini-s-theorem" name="double-integrals-and-fubini-s-theorem"></a>

Because our route to $\int e^{-x^2}\,dx$ passes through two dimensions, we
first extend integration from intervals to regions of the plane. Consider the
two-dimensional bell surface $f(x,y)=e^{-x^2-y^2}$ over the square $[-2,2]^2$,
which encloses a volume above the base plane. We approximate that volume just
as we approximated areas: tile the base with $\epsilon\times\epsilon$ squares,
erect on each square a column of height $f$, and sum the column volumes
([Figure: The bell surface $z=e^{-x^2-y^2}$ over the square $\[-2,2\]^2$](#fig_mdl-bell-surface)). For a function $f$ on a rectangle
$R=[a,b]\times[c,d]$, the limit of these box sums as $\epsilon\to0$ is the
**double integral** $\iint_R f(x,y)\,dx\,dy$, the signed volume beneath the
surface.

![The bell surface $z=e^{-x^2-y^2}$ over the square $[-2,2]^2$. Tiling the base with $\epsilon\times\epsilon$ squares ($\epsilon=0.5$) and placing a box of height $f$ on each approximates the volume under the surface; the highlighted column of boxes at a fixed $x$ corresponds to one inner sum in Fubini's theorem.](img/mdl-cal-bell-surface.svg)

<a id="fig_mdl-bell-surface" name="fig_mdl-bell-surface"></a>

How can we compute such a volume using our one-dimensional tools? Any finite
sum can be totaled in whatever order we like. Indexing the grid squares by $i$
along $x$ and $j$ along $y$, we can sum the boxes column by column
([Figure: Totalling a grid of $\epsilon\times\epsilon$ cells with corner…](#fig_mdl-sum-order)):

$$
\sum_{i,j}\epsilon^2 f(a+\epsilon i,c+\epsilon j)
=\sum_i \epsilon\Bigl(\sum_j \epsilon\, f(a+\epsilon i,c+\epsilon j)\Bigr).
$$

The inner sum is the left-endpoint approximation to
$\int_c^d f(a+\epsilon i,y)\,dy$, the cross-sectional area of the surface at
$x=a+\epsilon i$ (the highlighted column in [Figure: The bell surface $z=e^{-x^2-y^2}$ over the square $\[-2,2\]^2$](#fig_mdl-bell-surface)),
and the outer sum integrates that slice area across $x$.

![Totalling a grid of $\epsilon\times\epsilon$ cells with corner $(a,c)$, indexed by $i$ along $x$ and $j$ along $y$. (1) Sum each column, at fixed $i$, over $j$. (2) Add the column totals from left to right. Reordering a finite sum changes nothing; this discrete fact underlies iterated integration.](img/mdl-cal-sum-order.svg)

<a id="fig_mdl-sum-order" name="fig_mdl-sum-order"></a>

Reordering a finite grid sum is elementary, but ensuring that the equality
survives the limit $\epsilon\to0$ requires a theorem and a condition.
**Fubini's theorem** states that if $f$ is **absolutely integrable** on $R$,
meaning $\iint_R|f(x,y)|\,dx\,dy<\infty$, then the double integral equals
either iterated integral:

$$
\iint_R f(x,y)\,dx\,dy
= \int_c^{d}\!\left(\int_a^{b} f(x,y)\,dx\right)dy
= \int_a^{b}\!\left(\int_c^{d} f(x,y)\,dy\right)dx .
$$

<p align="right">(34.6.9)</p>

<a id="eq_mdl-fubini" name="eq_mdl-fubini"></a>

In geometric terms, a volume can be computed slice by slice in either direction.
When $f\ge0$, the same equality holds with no integrability check at all,
allowing all three sides to equal $+\infty$ (*Tonelli's theorem*).
Probability densities, squared losses, and other nonnegative integrands
therefore require no verification; for a signed integrand, however, we must
check $\iint|f|<\infty$ first. Fubini's theorem is at work whenever we
marginalize a variable out of a joint density or swap an expectation with
another integral.

The most common special case is a product integrand $f(x,y)=g(x)h(y)$. Because
$g(x)$ is constant with respect to $y$, it pulls straight out of the inner
integral, $\int_c^d g(x)h(y)\,dy=g(x)\int_c^d h(y)\,dy$, leaving

$$
\iint_R g(x)\,h(y)\,dx\,dy=\int_a^b g(x)\,dx\int_c^d h(y)\,dy .
$$

<p align="right">(34.6.10)</p>

<a id="eq_mdl-fubini-product" name="eq_mdl-fubini-product"></a>

A product integrand integrates factor by factor. Crucially, the two-dimensional
bell factors in this way, $e^{-x^2-y^2}=e^{-x^2}e^{-y^2}$, and our evaluation
of the Gaussian integral below rests on this observation.

The absolute-integrability hypothesis is not a mere formality. Consider
$f(x,y)=(x^2-y^2)/(x^2+y^2)^2$ on $[0,1]^2$. A quick differentiation shows that
$\partial_y\bigl(y/(x^2+y^2)\bigr)=f(x,y)$, so the evaluation rule gives
$\int_0^1 f(x,y)\,dy=\frac1{1+x^2}$ for $x>0$, and integrating over $x$ yields
$\int_0^1\frac{dx}{1+x^2}=\arctan 1=\frac\pi4$. Yet $f(x,y)=-f(y,x)$, so
integrating in the reverse order gives $-\frac\pi4$. The two orders disagree
because $\iint|f|=\infty$: near the origin, $|f|$ grows like the inverse
square of the distance, and its total volume diverges.

When the domain $D$ is not a rectangle, $\int_D f(\mathbf x)\,d\mathbf x$ is
defined by *zero-extension*: set $f$ to $0$ outside $D$ and integrate over any
rectangle that contains $D$.

#### Change of Variables in Many Dimensions <a id="change-of-variables-in-many-dimensions" name="change-of-variables-in-many-dimensions"></a>

The one-dimensional stretch factor $du/dx$ generalizes naturally to higher
dimensions, and linear maps already show the form it must take. A linear map
scales every area or volume by the absolute value of its determinant
([Section 33.2](30_chapter_mdl-linear-algebra.md#sec_mdl-linear-maps)), while the sign of the determinant merely
tracks orientation. For example, the map $\boldsymbol\phi(u,v)=(au,bv)$ with
$a,b>0$ has determinant $ab$ and stretches the unit disc (of area $\pi$) into
the ellipse $x^2/a^2+y^2/b^2\le1$, whose area is therefore $\pi ab$.

Locally, a smooth nonlinear map looks linear, with its Jacobian matrix serving
as the linear approximation; the volume scale factor simply varies from point
to point. Let $\Omega\subseteq\mathbb{R}^n$ be open and let
$\boldsymbol{\phi}:\Omega\to\mathbb{R}^n$ be a **$C^1$-diffeomorphism** onto
its image: $\boldsymbol{\phi}$ is continuously differentiable and injective,
and its Jacobian $\mathbf J_{\boldsymbol\phi}$ (the matrix of partial
derivatives from [Section 34.4](#sec_mdl-matrix-calculus)) satisfies
$\det\mathbf J_{\boldsymbol\phi}(\mathbf{x})\neq 0$ everywhere on $\Omega$.
Injectivity prevents the map from folding space onto itself, and a nonzero
determinant prevents it from flattening a region to a lower dimension. Under
these conditions, for any absolutely integrable $f$,

$$
\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y}
= \int_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\,
  \bigl|\det \mathbf J_{\boldsymbol\phi}(\mathbf{x})\bigr|\,d\mathbf{x}.
$$

<p align="right">(34.6.11)</p>

<a id="eq_mdl-change_var_nd" name="eq_mdl-change_var_nd"></a>

An infinitesimal cube of volume $d\mathbf x$ at $\mathbf x$ maps to an
infinitesimal parallelepiped of volume
$|\det\mathbf J_{\boldsymbol\phi}(\mathbf x)|\,d\mathbf x$ at
$\mathbf y=\boldsymbol\phi(\mathbf x)$, and the Jacobian determinant adjusts
the integrand for that local distortion. [Figure: Left: one-dimensional substitution scales a segment of length…](#fig_mdl-cov-jacobian) places
the one- and two-dimensional pictures side by side.

![Left: one-dimensional substitution scales a segment of length $\epsilon$ by $u'(x)$. Right: in two dimensions, a linear map $\boldsymbol\phi$ sends the unit square to a parallelogram whose area is the volume factor $|\det\mathbf J_{\boldsymbol\phi}|$.](img/mdl-cal-cov-jacobian.svg)

<a id="fig_mdl-cov-jacobian" name="fig_mdl-cov-jacobian"></a>

Why does [Eq. 34.6.11](#eq_mdl-change_var_nd) carry the absolute value
$|\det\mathbf J_{\boldsymbol\phi}|$ rather than $\det\mathbf J_{\boldsymbol\phi}$?
Because the left-hand side integrates over an unoriented set, not between
ordered endpoints. In one dimension, the order of the limits carries the sign:
if $u$ is decreasing, the limits in [Eq. 34.6.8](#eq_mdl-change_var) run backwards
while $u'<0$, so the two minus signs cancel and we can equivalently integrate
over the image interval with $|u'|$. Regions in $\mathbb R^n$ have no natural
ordering, so only this unsigned form generalizes.

When $f$ is a probability density, [Eq. 34.6.11](#eq_mdl-change_var_nd) tells us how
a density transforms under a smooth invertible map, which is how a normalizing
flow computes the density of its output ([Section 36.2](33_chapter_mdl-probability-statistics.md#sec_mdl-joint-distributions)).

#### The Gaussian Integral <a id="the-gaussian-integral" name="the-gaussian-integral"></a>

The normalizing constant $1/\sqrt{2\pi}$ of the bell curve comes from the
one-dimensional integral $\int_{-\infty}^\infty e^{-x^2}\,dx$. Here the
fundamental theorem cannot give us a closed form: an antiderivative certainly
exists because $e^{-x^2}$ is continuous, but it is a fundamentally new function
that cannot be written in terms of elementary ones. Surprisingly, the integral
over the entire real line can still be evaluated in closed form by taking a
detour through two dimensions. The argument takes three steps and is the most
elegant calculation in the section. (Normalized, the antiderivative is the
**error function** $\operatorname{erf}(x)=\frac2{\sqrt\pi}\int_0^x
e^{-t^2}\,dt$, which tends to $1$ as $x\to\infty$ by the result we are about
to prove; standard libraries provide it as `math.erf`.)

**I. Square and factor.** On the square $[-b,b]^2$, the product rule
[Eq. 34.6.10](#eq_mdl-fubini-product) gives
$\iint_{[-b,b]^2}e^{-x^2-y^2}\,dx\,dy=\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2$.
Letting $b\to\infty$ on both sides yields

$$
\left(\int_{-\infty}^{\infty} e^{-x^2}\,dx\right)^{\!2}
= \lim_{b\to\infty}\iint_{[-b,b]^2} e^{-x^2-y^2}\,dx\,dy
= \iint_{\mathbb R^2} e^{-x^2-y^2}\,dx\,dy .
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
\bigl|\det \mathbf J_{\boldsymbol\phi}\bigr|
= \left|\det\begin{bmatrix}\cos\theta & -r\sin\theta\\ \sin\theta & r\cos\theta\end{bmatrix}\right|
= r(\cos^2\theta + \sin^2\theta) = r .
$$

Geometrically, a polar cell with radial side $dr$ and arc length $r\,d\theta$
has area approximately $r\,dr\,d\theta$ ([Figure: A polar grid with one cell shaded: radial side $dr$ and arc side…](#fig_mdl-polar-cell)),
reflecting the fact that cells farther from the origin are wider. Crucially,
this factor $r$ supplies the missing factor $x$ from our substitution example
$\int_0^1 x\,e^{-x^2}\,dx$.

![A polar grid with one cell shaded: radial side $dr$ and arc side $r\,d\theta$, giving an area of approximately $r\,dr\,d\theta$. Switching to polar coordinates multiplies the integrand by $|\det\mathbf J_{\boldsymbol\phi}|=r$.](img/mdl-cal-polar-cell.svg)

<a id="fig_mdl-polar-cell" name="fig_mdl-polar-cell"></a>

**III. Integrate.** Applying [Eq. 34.6.11](#eq_mdl-change_var_nd) and using the
antiderivative $-\tfrac12 e^{-r^2}$ of $r e^{-r^2}$, we obtain

$$
\iint_{\mathbb{R}^2} e^{-x^2-y^2}\,dx\,dy
= \int_0^{2\pi}\!\!\int_0^\infty r\,e^{-r^2}\,dr\,d\theta
= 2\pi\cdot\frac12 = \pi .
$$

Taking the positive square root of [Eq. 34.6.12](#eq_mdl-gauss-square) gives

$$
\int_{-\infty}^{\infty} e^{-x^2}\,dx = \sqrt{\pi} .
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
substitution. Setting $z=\sqrt2\,x$ in [Eq. 34.6.8](#eq_mdl-change_var) gives

$$
\int_{-\infty}^{\infty}e^{-z^2/2}\,dz=\sqrt2\int_{-\infty}^{\infty}e^{-x^2}\,dx=\sqrt{2\pi}.
$$

<p align="right">(34.6.14)</p>

<a id="eq_mdl-normal-normalizer" name="eq_mdl-normal-normalizer"></a>

Dividing the bell $e^{-z^2/2}$ by $\sqrt{2\pi}\approx 2.5066$ scales its total
area to $1$, which is where the constant in the standard normal density comes
from.

Let us check step I numerically: do the expanding squares $[-b,b]^2$ really
exhaust the plane and converge to $\pi$? The code below computes the
two-dimensional grid sum over $[-b,b]^2$ at $\epsilon=0.01$ alongside the exact
square volume $\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2=\pi\operatorname{erf}(b)^2$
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

The grid sums track $\pi\operatorname{erf}(b)^2$ closely and climb to $\pi$; by
$b=3$, the volume left outside the square is only about $10^{-4}$. Agreement to
four or more decimal places at $\epsilon=0.01$ has a simple explanation: for an
even integrand on a symmetric interval, the left rule's first-order bias
$\tfrac\epsilon2\bigl(f(-b)-f(b)\bigr)$ vanishes identically.

We can now compute the standard normal probability $P(-1\le Z\le1)\approx0.68$
as well. Substituting $z=\sqrt2\,t$ turns the area under
$p(z)=e^{-z^2/2}/\sqrt{2\pi}$ into an error function:

$$
P(-1\le Z\le1)=\frac{1}{\sqrt{2\pi}}\int_{-1}^1e^{-z^2/2}\,dz
=\frac{1}{\sqrt\pi}\int_{-1/\sqrt2}^{1/\sqrt2}e^{-t^2}\,dt
=\operatorname{erf}\bigl(1/\sqrt2\bigr)\approx 0.683 .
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
any antiderivative $G$ gives $\int_a^b f\,dx=G(b)-G(a)$. Integration by parts
and substitution are the product and chain rules read backwards. In multiple
dimensions, Fubini's theorem reduces volume integrals to iterated
one-dimensional integrals, and the change-of-variables stretch factor becomes
$|\det\mathbf J_{\boldsymbol\phi}|$, the local volume distortion; combined with
polar coordinates, this yields $\int_{-\infty}^\infty e^{-x^2}\,dx=\sqrt\pi$
and the standard normal normalizing constant $\sqrt{2\pi}$.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_mdl-integral-calculus-activation-areas" name="ex_mdl-integral-calculus-activation-areas"></a>**Activations as accumulated areas.** Let $H$ be the unit step, with
   $H(t)=1$ for $t>0$ and $H(t)=0$ for $t\le 0$. Let
   $\phi(t)=e^{-t^2/2}/\sqrt{2\pi}$ be the standard Gaussian density and
   $\Phi(x)=\int_{-\infty}^x \phi(t)\,dt$ its distribution function.
    1. Show that $\int_{-\infty}^{x} H(t)\,dt=\mathrm{ReLU}(x)$. Which
       hypothesis of the fundamental theorem [Eq. 34.6.3](#eq_mdl-ftc) fails at
       $x=0$? What are the one-sided derivatives of the integral there?
    1. Write $\Phi(x)=\Phi(0)+\int_0^x \phi(t)\,dt$ to conclude that
       $\Phi'=\phi$. Then substitute $t=\sqrt2\,s$ to show that
       $\Phi(x)=\tfrac12\bigl(1+\operatorname{erf}(x/\sqrt2)\bigr)$.
    1. The GELU activation of [Section 4.1](09_chapter_multilayer-perceptrons.md#sec_mlp) is $x\Phi(x)$. Derive its
       derivative, find the points where the derivative is largest and
       smallest, and evaluate it there with `math.erf`. In which interval
       does the slope of GELU lie, and how does that interval compare with
       the slopes $0$ and $1$ of ReLU?

1. <a id="ex_mdl-integral-calculus-heavy-tails" name="ex_mdl-integral-calculus-heavy-tails"></a>**Heavy tails.** The *Pareto density* with tail index $\alpha>0$ is
   $p(x)=\alpha x^{-\alpha-1}$ for $x\ge 1$ and $p(x)=0$ otherwise. The
   *Cauchy density* is $p(x)=\tfrac{1}{\pi(1+x^2)}$ on $\mathbb R$.
    1. Show that the Pareto density is normalized for every $\alpha>0$.
       For which $\alpha$ are $\mathbb{E}[X]$ and $\mathbb{E}[X^2]$ finite?
       Compute $\mathbb{E}[X]$ where it is finite.
    1. Show that the Cauchy density is normalized, using the antiderivative
       $\arctan x$ of $\tfrac{1}{1+x^2}$.
    1. Show that $\int_{-b}^{b} x\,p(x)\,dx=0$ for the Cauchy density and
       every $b>0$. Why does the Cauchy density nevertheless have no mean
       under the definition of $\int_{-\infty}^{\infty}$ that follows
       [Eq. 34.6.5](#eq_mdl-improper)? How fast does $\int_0^b x\,p(x)\,dx$ grow
       with $b$?

1. <a id="ex_mdl-integral-calculus-gamma-function" name="ex_mdl-integral-calculus-gamma-function"></a>**Gamma function by parts.** The *Gamma function* is
   $\Gamma(t)=\int_0^\infty u^{t-1}e^{-u}\,du$. For $t<1$ the integrand is
   unbounded at $u=0$, and the integral near $0$ is defined by a limit,
   $\int_0^1=\lim_{a\to 0^+}\int_a^1$, as in [Improper Integrals](#subsec_mdl-improper-integrals).
    1. For which $t$ does the integral converge at $u=0$? Compare the
       condition with the test for $\int_0^1x^{-s}\,dx$ in [Improper Integrals](#subsec_mdl-improper-integrals).
    1. Integrate by parts [Eq. 34.6.6](#eq_mdl-parts) at a general $t>0$ to show
       that $\Gamma(t+1)=t\,\Gamma(t)$, and conclude that $\Gamma(n+1)=n!$
       for every integer $n\ge 0$. Where does the argument use $t>0$? Use
       the result to compute the variance of the exponential density
       $e^{-u}$ on $u\ge 0$, whose mean we computed in [Integration by Parts](#subsec_mdl-integration-by-parts).
    1. Substitute $u=x^2$ and use the Gaussian integral
       [Eq. 34.6.13](#eq_mdl-gaussian-integral) to evaluate $\Gamma(\tfrac12)$.
    1. The product rule [Eq. 34.6.10](#eq_mdl-fubini-product), applied $d$ times,
       gives $\int_{\mathbb R^d}e^{-\|\mathbf x\|^2}\,d\mathbf x=\pi^{d/2}$. In
       polar form the same integral is
       $S_{d-1}\int_0^\infty r^{d-1}e^{-r^2}\,dr$, where $S_{d-1}$ is the
       surface area of the unit sphere in $\mathbb R^d$. Show that the radial
       integral is $\tfrac12\Gamma(d/2)$ and deduce
       $S_{d-1}=2\pi^{d/2}/\Gamma(d/2)$. Integrate $S_{d-1}r^{d-1}$ over
       $r\in[0,1]$ to show that the unit ball has volume
       $V_d=\pi^{d/2}/\Gamma(d/2+1)$. Evaluate $V_d$ for
       $d\in\{1,2,3,5,10,20\}$ and explain why $V_d\to0$. A midpoint grid with
       three points per axis on the cube $[-1,1]^{10}$ has $3^{10}$ points;
       what fraction of them lies inside the unit ball, and what does that say
       about grids in high dimensions?

1. <a id="ex_mdl-integral-calculus-order-of-integration" name="ex_mdl-integral-calculus-order-of-integration"></a>**Swapping the order.** Fubini's theorem [Eq. 34.6.9](#eq_mdl-fubini), together
   with zero-extension for regions that are not rectangles, lets us choose
   the order of integration.
    1. The inner integral of
       $\int_0^1\bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ has no elementary
       antiderivative. Sketch the triangular region of integration, reverse
       the order, and evaluate the integral in closed form.
    1. Let $X\ge 0$ have density $p$. Write $x=\int_0^x dt$ inside
       $\mathbb{E}[X]=\int_0^\infty x\,p(x)\,dx$ and swap the two integrals to
       show that $\mathbb{E}[X]=\int_0^\infty P(X>t)\,dt$. Why is the swap
       valid even when $\mathbb{E}[X]=\infty$? Check the formula on the
       density $\lambda e^{-\lambda x}$ for $x\ge 0$.

1. <a id="ex_mdl-integral-calculus-gaussian-normalizers" name="ex_mdl-integral-calculus-gaussian-normalizers"></a>**Gaussian normalizers and moments.** The text normalizes the standard
   normal and computes its moments with the Stein identity
   [Eq. 34.6.7](#eq_mdl-stein-1d) for the bell weight. Let
   $p(x)=\tfrac{1}{\sqrt{2\pi\sigma^2}}\exp\bigl(-\tfrac{(x-\mu)^2}{2\sigma^2}\bigr)$
   with $\sigma>0$.
    1. Substitute $x=\mu+\sigma z$ and use
       [Eq. 34.6.14](#eq_mdl-normal-normalizer) to show that $p$ is normalized.
       Which $\mu$ and $\sigma^2$ does the density
       $\tfrac{1}{\sqrt\pi}e^{-x^2}$ have?
    1. Let $X$ have density $p$, and let $g$ be continuously differentiable with
       $g(x)\,p(x)\to 0$ as $x\to\pm\infty$. Use
       $p'(x)=-\tfrac{x-\mu}{\sigma^2}\,p(x)$ and integration by parts to
       show that

       $$\mathbb{E}\bigl[(X-\mu)\,g(X)\bigr]=\sigma^2\,\mathbb{E}\bigl[g'(X)\bigr].$$

       Deduce that $\mathbb{E}[(X-\mu)^2]=\sigma^2$ and
       $\mathbb{E}[(X-\mu)^4]=3\sigma^4$.
    1. Let $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ be a $d\times d$
       covariance matrix with invertible $\mathbf L$. Use the change of
       variables $\mathbf x=\mathbf L\mathbf z$ in
       [Eq. 34.6.11](#eq_mdl-change_var_nd) and the product rule
       [Eq. 34.6.10](#eq_mdl-fubini-product) to show that

       $$\int_{\mathbb R^d}\exp\bigl(-\tfrac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x\bigr)\,d\mathbf x=(2\pi)^{d/2}\,(\det\boldsymbol\Sigma)^{1/2}.$$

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
([Section 14.7](20_chapter_reinforcement-learning.md#sec_policygradient)) samples actions from the very policy it is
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
$\mathbb{E}[(\theta+Z)^2]=\theta^2+2\theta\,\mathbb{E}[Z]+\mathbb{E}[Z^2]$,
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
([Section 36.1](33_chapter_mdl-probability-statistics.md#sec_mdl-random_variables)); here we restate them in the integral
language of the preceding section. A probability **density** on a domain
$\mathcal X$ is a nonnegative function whose total integral equals $1$:

$$
p(x)\ge 0, \qquad \int_{\mathcal X} p(x)\,dx = 1 .
$$

<p align="right">(34.7.1)</p>

<a id="eq_mdl-density" name="eq_mdl-density"></a>

The probability that a random variable $X$ with density $p$ lands in an
interval $[a, b]$ is the area under $p$ over that interval,
$P(a\le X\le b)=\int_a^b p(x)\,dx$ ([Section 36.1](33_chapter_mdl-probability-statistics.md#sec_mdl-random_variables)). Because a
density measures probability per unit length rather than probability itself,
its value can exceed $1$; for example, the uniform density on $[0,\tfrac12]$
equals $2$ everywhere on its support. Our main running example is the
**standard normal** distribution $\mathcal N(0,1)$, whose density
$p(z)=e^{-z^2/2}/\sqrt{2\pi}$ is normalized by the Gaussian integral of
[Section 34.6](#sec_mdl-integral_calculus).

An **expectation** computes the weighted average of $X$, or of a function
$g(X)$, weighting each outcome by its probability density:

$$
\mathbb{E}[X] = \int_{\mathcal X} x\,p(x)\,dx,
\qquad
\mathbb{E}[g(X)] = \int_{\mathcal X} g(x)\,p(x)\,dx .
$$

<p align="right">(34.7.2)</p>

<a id="eq_mdl-expectation" name="eq_mdl-expectation"></a>

The expectation $\mathbb{E}[g(X)]$ is well defined whenever the integral
converges absolutely, $\int_{\mathcal X}|g(x)|\,p(x)\,dx<\infty$. Heavy-tailed
distributions can violate this condition; the Cauchy density in exercise
[Heavy tails](#ex_mdl-integral-calculus-heavy-tails), for instance, has no finite
mean.

In deep learning, expectations rarely have closed-form expressions, and they
often live in thousands of dimensions where numerical quadrature on a grid is
out of the question. Instead, we draw independent samples $x_1,\ldots,x_n$ from
$p$ and form the sample average $\frac1n\sum_{i=1}^n g(x_i)$, known as the
*Monte Carlo* estimate. If a single sample $g(X)$ has standard deviation
$\sigma$, the Monte Carlo average has root-mean-square error $\sigma/\sqrt n$,
regardless of the dimension ([Monte Carlo Estimation](33_chapter_mdl-probability-statistics.md#subsec_mdl-monte-carlo)). Both gradient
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
\frac{d}{d\theta} \int f(x, \theta)\,dx
= \int \frac{\partial f}{\partial\theta}(x, \theta)\,dx .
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
$\partial_\theta f$ in both variables is enough. On an unbounded domain, we
also need an integrable function of $x$ that dominates
$|\partial_\theta f(x,\theta')|$ for all $\theta'$ near $\theta$ (an immediate
consequence of the dominated convergence theorem, quoted without proof from
(Folland, 1999)). For our running example $f(x,\theta)=x^2p_\theta(x)$
with a normal density, such a dominating bound always exists because the
Gaussian tail decays faster than any polynomial grows.

#### The Leibniz Rule <a id="the-leibniz-rule" name="the-leibniz-rule"></a>

When the limits of integration also move with $\theta$, the plain swap is
incomplete and gives the wrong answer. The Leibniz rule supplies the missing
boundary terms: the interior change and the sweeping boundaries simply add
([Figure: The Leibniz rule for $f(x,\theta)=x/\theta$ on $\[0,\theta\]$, the…](#fig_mdl-leibniz-boundary)).

**Proposition (Leibniz rule).** *Let $f$ and $\partial_\theta f$ be continuous
on a region containing $\{(x,\theta):x\in[a(\theta),b(\theta)]\}$ for $\theta$
in an open interval, and let $a$ and $b$ be differentiable. Then*

$$
\frac{d}{d\theta} \int_{a(\theta)}^{b(\theta)} f(x, \theta)\,dx
= \int_{a(\theta)}^{b(\theta)} \frac{\partial f}{\partial\theta}(x,\theta)\,dx
+ f\bigl(b(\theta), \theta\bigr)\,b'(\theta)
- f\bigl(a(\theta), \theta\bigr)\,a'(\theta) .
$$

<p align="right">(34.7.4)</p>

<a id="eq_mdl-leibniz" name="eq_mdl-leibniz"></a>

**Proof.** Define $H(\alpha,\beta,\theta)=\int_\alpha^\beta f(x,\theta)\,dx$.
By the fundamental theorem of calculus, $\partial_\beta H=f(\beta,\theta)$ and
$\partial_\alpha H=-f(\alpha,\theta)$, while the swap on the bounded interval
$[\alpha,\beta]$ gives $\partial_\theta H=\int_\alpha^\beta\partial_\theta f\,dx$.
Since all three partial derivatives are continuous, the multivariable chain
rule ([Section 34.3](#sec_mdl-chain-rule-graphs)) applies to the composition
$\theta\mapsto H(a(\theta),b(\theta),\theta)$ and combines the three terms
weighted by $a'(\theta)$, $b'(\theta)$, and $1$. $\blacksquare$

![The Leibniz rule for $f(x,\theta)=x/\theta$ on $[0,\theta]$, the uniform example. When $\theta$ increases by $d\theta$, the integrand curve shifts to $f(\cdot,\theta+d\theta)$ (dashed; here it drops, so the hatched region represents lost area), while the right boundary moves outward and sweeps in a strip of height $f(b,\theta)$ and width $b'\,d\theta$.](img/mdl-cal-leibniz-boundary.svg)

<a id="fig_mdl-leibniz-boundary" name="fig_mdl-leibniz-boundary"></a>

Ignoring the boundary term is not a minor inaccuracy; it can flip the sign of
the derivative. Suppose $X$ is uniform on $[0,\theta]$, with density $1/\theta$
on that interval. Its mean is
$\mathbb{E}[X]=\int_0^\theta\frac x\theta\,dx=\frac\theta2$, whose derivative
is $+\tfrac12$. Differentiating only the integrand gives
$\int_0^\theta-\frac{x}{\theta^2}\,dx=-\tfrac12$, which has the wrong sign.
Adding the upper boundary contribution
$f(\theta,\theta)\,b'(\theta)=\frac\theta\theta\cdot1=1$ restores the true
derivative, $-\tfrac12+1=+\tfrac12$. Whenever the support of a distribution
depends on the parameter, the plain swap alone is not valid (exercise
[A moving support](#ex_mdl-integral-calculus-moving-support) works out $\mathbb{E}[X^2]$).

#### Log-Integral-Exp <a id="log-integral-exp" name="log-integral-exp"></a>

The swap also produces the continuous counterpart of the log-sum-exp function.
Applying the chain rule and [Eq. 34.7.3](#eq_mdl-diff-under-integral) to
$\log\int e^{\theta x}p(x)\,dx$ yields

$$
\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx=\frac{\int x\,e^{\theta x}p(x)\,dx}{\int e^{\theta x}p(x)\,dx}.
$$

The right-hand side is the mean of $x$ under the exponentially *tilted* density
proportional to $e^{\theta x}p(x)$. For the standard normal density, completing
the square via $\theta z-\tfrac12z^2=\tfrac12\theta^2-\tfrac12(z-\theta)^2$
shows that the tilted density is $\mathcal N(\theta,1)$ and that
$\log\mathbb{E}[e^{\theta Z}]=\theta^2/2$, whose derivative $\theta$ is indeed
the tilted mean. Just as the gradient of log-sum-exp is the softmax vector, the
gradient of log-integral-exp is an expectation. We will encounter this identity
again as the derivative $A'(\eta)$ of the log-partition function in
[Section 36.4](33_chapter_mdl-probability-statistics.md#sec_mdl-exponential-family).

### Score-Function and Pathwise Gradients <a id="subsec_mdl-stochastic-gradient-estimators" name="subsec_mdl-stochastic-gradient-estimators"></a>

Applying the swap to an expected loss gives the integral
$\int g(x)\,\partial_\theta p_\theta(x)\,dx$. Unfortunately, we cannot estimate
this integral directly by Monte Carlo sampling: $\partial_\theta p_\theta$ is
not a probability density (it takes both positive and negative values and
integrates to zero), so we cannot draw samples from it. Two simple identities
rewrite this integral back into an expectation that samples can estimate.

#### The Score-Function Estimator <a id="the-score-function-estimator" name="the-score-function-estimator"></a>

Let $p_{\boldsymbol\theta}$ be a density parameterized by
$\boldsymbol\theta$. Applying the chain rule to $\log p_{\boldsymbol\theta}(x)$
yields the **log-derivative identity**:

$$
\nabla_{\boldsymbol\theta}\,p_{\boldsymbol\theta}(x)=p_{\boldsymbol\theta}(x)\,\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x).
$$

<p align="right">(34.7.5)</p>

<a id="eq_mdl-log-derivative" name="eq_mdl-log-derivative"></a>

In words, the gradient of a density equals the density itself multiplied by the
gradient of its logarithm, a vector known as the **score**
$\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}$. Whenever the swap is
valid and the support of $p_{\boldsymbol\theta}$ does not move with
$\boldsymbol\theta$, the score has expectation zero:
$\mathbb{E}[\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\int\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}\int p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}1=\mathbf 0$.
The uniform density on $[0,\theta]$ shows why fixed support is essential: its
score is $\partial_\theta\log(1/\theta)=-1/\theta$, whose expectation is
$-1/\theta\ne0$, because differentiating $\int_0^\theta p_\theta(x)\,dx=1$ also
picks up the boundary term $p_\theta(\theta)=1/\theta$. The mean-zero property
of the score is also the starting point for Fisher information
([Section 36.6](33_chapter_mdl-probability-statistics.md#sec_mdl-maximum_likelihood)).

Multiplying [Eq. 34.7.5](#eq_mdl-log-derivative) by a function $g(x)$ that does not
depend on $\boldsymbol\theta$ and integrating gives the **score-function
identity**:

$$
\nabla_{\boldsymbol{\theta}}\,\mathbb{E}_{X\sim p_{\boldsymbol{\theta}}}[g(X)]
=\int g(x)\,\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}(x)\,dx
= \mathbb{E}\bigl[g(X)\,\nabla_{\boldsymbol{\theta}}\log
p_{\boldsymbol{\theta}}(X)\bigr].
$$

<p align="right">(34.7.6)</p>

<a id="eq_mdl-score-function-gradient" name="eq_mdl-score-function-gradient"></a>

This identity turns the gradient of an expected loss back into an expectation
under $p_{\boldsymbol\theta}$: each sample's loss $g(x)$ is weighted by how
strongly $\boldsymbol\theta$ increases that sample's log-probability. To
estimate it by Monte Carlo, we draw samples $x_i\sim p_{\boldsymbol\theta}$ and
average $g(x_i)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x_i)$. In
reinforcement learning, this is the REINFORCE estimator of policy-gradient
methods ([Section 14.7](20_chapter_reinforcement-learning.md#sec_policygradient)) (Williams, 1992). (If $g$ also
depends directly on
$\boldsymbol\theta$, the product rule simply adds the term
$\mathbb{E}[\nabla_{\boldsymbol\theta}g(X,\boldsymbol\theta)]$.)

Because the score has mean zero, we may subtract any constant **baseline** $b$
(independent of $x$) from $g(X)$ without biasing the estimator
([Section 14.8](20_chapter_reinforcement-learning.md#sec_baselines)):
$\mathbb{E}[(g(X)-b)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\mathbb{E}[g(X)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]$.
Choosing $b$ well can substantially reduce the variance of the estimate.

#### The Pathwise Estimator <a id="the-pathwise-estimator" name="the-pathwise-estimator"></a>

The second identity restores the sample's memory of $\boldsymbol\theta$. Often,
a sample from $p_{\boldsymbol\theta}$ can be generated by applying a
deterministic transformation $x=T_{\boldsymbol\theta}(\mathbf z)$ to an
auxiliary noise variable $\mathbf z\sim q$ whose distribution does not depend
on $\boldsymbol\theta$. A normal random variable $\mathcal N(\mu,\sigma^2)$,
for instance, is simply $\mu+\sigma z$ with $z\sim\mathcal N(0,1)$. Rewriting
the expectation as an integral over $\mathbf z$ removes $\boldsymbol\theta$
from the density entirely, so the swap yields the **pathwise identity**:

$$
\nabla_{\boldsymbol\theta}\,
\mathbb{E}_{X\sim p_{\boldsymbol\theta}}[g(X)]
=\nabla_{\boldsymbol\theta}\int g\bigl(T_{\boldsymbol\theta}(\mathbf z)\bigr)\,q(\mathbf z)\,d\mathbf z
=\mathbb{E}_{\mathbf z\sim q}
\Bigl[\nabla_{\boldsymbol\theta}\,
 g\bigl(T_{\boldsymbol\theta}(\mathbf z)\bigr)\Bigr].
$$

<p align="right">(34.7.7)</p>

<a id="eq_mdl-pathwise-gradient" name="eq_mdl-pathwise-gradient"></a>

Instead of differentiating the density, this estimator differentiates right
through the sample: automatic differentiation traces the path from
$\boldsymbol\theta$ through $T_{\boldsymbol\theta}$ into $g$. Known as the
*reparameterization trick*, this is how variational autoencoders backpropagate
through Gaussian latent variables
(Kingma & Welling, 2014; Rezende, 2014). The estimator itself is
older: the simulation literature had long used it under the names pathwise
and infinitesimal-perturbation derivative
(Mohamed et al., 2020). Valid use
requires $T_{\boldsymbol\theta}$ to be differentiable in $\boldsymbol\theta$,
$g$ to be differentiable along the path (a Lipschitz $g$ suffices when $X$ has
a continuous density), and an integrable dominating bound for the swap. Notice
that no boundary term ever appears, even if the support of $X$ moves with
$\boldsymbol\theta$, because the integral is taken over $\mathbf z$ whose
density $q$ stays fixed.

The differentiability requirement on $g$ is not a technicality we can ignore.
Consider the step function $g(x)=\mathbf{1}(x>0)$, which equals $1$ for
positive $x$ and $0$ otherwise, with $X=\theta+z$. The true expectation
$\mathbb{E}[g(X)]=P(z>-\theta)$ has derivative
$\varphi(\theta)=e^{-\theta^2/2}/\sqrt{2\pi}$, which evaluates to about $0.13$
at $\theta=1.5$. Yet the pathwise sample $\partial_\theta\mathbf{1}(\theta+z>0)$
is $0$ for every $z$ except the single point $z=-\theta$ (an event of
probability zero), so the pathwise estimator returns $0$ with probability $1$.
By contrast, the score-function sample $\mathbf{1}(x>0)\,z$ has expectation
$\int_{-\theta}^\infty z\,\varphi(z)\,dz=\bigl[-\varphi(z)\bigr]_{-\theta}^\infty=\varphi(\theta)$,
recovering the exact derivative. Because the score-function estimator never
differentiates through $g$ or the sampling step, it applies equally well to
discontinuous losses and to discrete distributions such as Bernoulli or
categorical choices, where no differentiable path from $\boldsymbol\theta$ to
the sample exists.

#### The Two Estimators Compared <a id="the-two-estimators-compared" name="the-two-estimators-compared"></a>

We now have two unbiased estimators of the same derivative, and our running
example $\ell(\theta)=\mathbb{E}[X^2]$ with $X=\theta+z$ is simple enough to
compute the variance of both by hand. For the pathwise estimator, a single
sample contributes $\partial_\theta(\theta+z)^2 = 2X$, whose variance is
$\textrm{Var}(2X)=4$. For the score-function estimator, the score of the normal
location family is $\partial_\theta\log p_\theta(X)=X-\theta=z$, so one sample
contributes $X^2z$, or $(X^2-b)z$ when using a baseline $b$. To find the
variance of $X^2z$, we use the standard normal moments $\mathbb{E}[z^2]=1$,
$\mathbb{E}[z^4]=3$, and $\mathbb{E}[z^6]=15$, all of which follow from Stein's
identity $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$
([Integration by Parts](#subsec_mdl-integration-by-parts)). By symmetry, all odd powers of $z$
vanish in the second moment:

$$
\mathbb{E}\bigl[(\theta+z)^4z^2\bigr]=\theta^4\,\mathbb{E}[z^2]+6\theta^2\,\mathbb{E}[z^4]+\mathbb{E}[z^6]=\theta^4+18\theta^2+15.
$$

Subtracting the squared mean $(2\theta)^2$ leaves a variance of
$\theta^4+14\theta^2+15$. The variance-minimizing constant baseline turns out
to be $b^\star=\theta^2+3$, reducing the variance to $8\theta^2+6$ (exercise
[Estimator variance for a quartic](#ex_mdl-integral-calculus-quartic-estimators)). At $\theta=1.5$, the
three single-sample standard deviations are $2$ for the pathwise estimator,
$7.18$ for the plain score-function estimator, and $4.90$ for the
score-function estimator with the optimal baseline. Although the baseline
helps noticeably, it cannot close the gap for this loss, since $8\theta^2+6>4$
for every $\theta$.

Let us test all three closed-form predictions in a single Monte Carlo
simulation. Because the pathwise derivative is simply $2x_i$, we do not even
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
$\sin(\omega X)\,z$ has standard deviation at most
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
importance sampling, which we take up in [Section 36.8](33_chapter_mdl-probability-statistics.md#sec_mdl-bayesian-computation).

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
$\sigma/\sqrt n$ ([Monte Carlo Estimation](33_chapter_mdl-probability-statistics.md#subsec_mdl-monte-carlo)), the single-sample standard
deviation $\sigma$ decides which one is preferable for a given problem.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_mdl-integral-calculus-moving-support" name="ex_mdl-integral-calculus-moving-support"></a>**A moving support.** Let $X$ be uniform on $[0,\theta]$ with
   $\theta>0$, so that
   $\ell(\theta)=\mathbb{E}[X^2]=\int_0^\theta \tfrac{x^2}{\theta}\,dx=\tfrac{\theta^2}{3}$
   and $\ell'(\theta)=\tfrac{2\theta}{3}$.
    1. Differentiate $\ell$ with the Leibniz rule [Eq. 34.7.4](#eq_mdl-leibniz).
       Which part of the result does the plain swap
       [Eq. 34.7.3](#eq_mdl-diff-under-integral) produce, and which part does it
       miss?
    1. On the support, $\log p_\theta(x)=-\log\theta$. Compute the
       expectation of the score-function estimator
       $X^2\,\partial_\theta\log p_\theta(X)$
       of [Eq. 34.7.6](#eq_mdl-score-function-gradient). Then let $g$ be continuous
       on $[0,\infty)$. Show that the mean of
       $g(X)\,\partial_\theta\log p_\theta(X)$ equals the plain swap
       [Eq. 34.7.3](#eq_mdl-diff-under-integral) applied to
       $\mathbb{E}[g(X)]=\int_0^\theta g(x)\,p_\theta(x)\,dx$. What is its
       bias as an estimate of $\frac{d}{d\theta}\mathbb{E}[g(X)]$, in terms
       of $g(\theta)$ and $\theta$?
    1. Write $X=\theta U$ with $U$ uniform on $[0,1]$ and compute the
       expectation of the pathwise estimator
       of [Eq. 34.7.7](#eq_mdl-pathwise-gradient). Why does it need no boundary term,
       although the support of $X$ moves with $\theta$?

1. <a id="ex_mdl-integral-calculus-quartic-estimators" name="ex_mdl-integral-calculus-quartic-estimators"></a>[code] **Estimator variance for a quartic.** ● Let
   $X\sim\mathcal N(\theta,1)$, write $X=\theta+z$, and let
   $s(X)=\partial_\theta\log p_\theta(X)=z$ be the score.
    1. Take $g(X)=X^4$, so that
       $\frac{d}{d\theta}\mathbb{E}[X^4]=4\theta^3+12\theta$. Derive the
       single-sample pathwise estimator from
       [Eq. 34.7.7](#eq_mdl-pathwise-gradient) and the single-sample score-function
       estimator from [Eq. 34.7.6](#eq_mdl-score-function-gradient). Use the
       identity of exercise
       [Gaussian normalizers and moments](#ex_mdl-integral-calculus-gaussian-normalizers) (b) to show
       that both have mean $4\theta^3+12\theta$.
    1. For a constant baseline $b$, show that the variance of
       $(g(X)-b)\,s(X)$ is minimized by
       $b^\star=\mathbb{E}[g(X)s(X)^2]/\mathbb{E}[s(X)^2]$. For $g(X)=X^2$ show
       that $b^\star=\theta^2+3$, and use $\mathbb{E}[z^2]=1$,
       $\mathbb{E}[z^4]=3$, $\mathbb{E}[z^6]=15$ to derive the three variances
       $4$, $\theta^4+14\theta^2+15$ and $8\theta^2+6$ that the text quotes.
    1. Evaluate $b^\star$ for $g(X)=X^4$. With $10^6$ samples at
       $\theta\in\{0,1,2\}$, estimate the standard deviations of the
       pathwise estimator, the score-function estimator, and the
       score-function estimator with the baseline. For which $\theta$ is the
       baseline's gain largest, and does it ever close the gap to the
       pathwise estimator? Explain the ordering from the sizes of $g'$ and
       of $g$.
    1. Take $g(x)=\mathbf{1}(x>0)$ at $\theta=1.5$. The text shows that the
       pathwise estimator is $0$ for almost every sample, while the
       score-function estimator $\mathbf{1}(x>0)\,z$ has the correct mean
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
   single Bernoulli variable $b\in\{0,1\}$ has $P(b=1)=\sigma(\theta)$ for a
   logit $\theta$, and the objective is $\ell(\theta)=\mathbb{E}[(b-t)^2]$ with
   target $t=0.45$. Let $U$ be uniform on $(0,1)$, let
   $\zeta=\log U-\log(1-U)$, and, for a temperature $\tau>0$, let
   $z=\sigma\bigl((\theta+\zeta)/\tau\bigr)$, the two-class case of the
   Gumbel-softmax relaxation.
    1. Compute $\ell(\theta)$ and $\ell'(\theta)$ in closed form. Which probability
       $\sigma(\theta)$ minimizes $\ell$, and does a finite $\theta$ attain it?
    1. Show that $b=\mathbf{1}(z>\tfrac12)$ satisfies $P(b=1)=\sigma(\theta)$
       for every $\tau$.
    1. Implement three single-sample estimators of $\ell'(\theta)$: REINFORCE
       [Eq. 34.7.6](#eq_mdl-score-function-gradient) with the baseline
       $\ell(\theta)$; the relaxed estimator $\frac{d}{d\theta}(z-t)^2$; and the
       straight-through estimator $2(b-t)\frac{dz}{d\theta}$, which uses the
       hard sample in the loss and the relaxed sample in the derivative.
       Tabulate the mean and the standard deviation of each estimator
       against $\ell'(\theta)$ for $\theta\in\{-2,0,2\}$ and
       $\tau\in\{1,0.5,0.1\}$. How does the bias of each estimator depend on
       $\theta$ and $\tau$?
    1. Run stochastic gradient descent on $\theta$ from $\theta=0$ with step
       size $1$ for $5000$ steps with REINFORCE and with the relaxed and
       straight-through estimators at each $\tau$, replacing the REINFORCE
       baseline by an exponential moving average of past losses.
       Plot $\ell(\theta)$ along each run. Compute the relaxed objective
       $R_\tau(\theta)=\mathbb{E}[(z-t)^2]$ by quadrature over $U$, and compare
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

As [Section 34.1](#sec_mdl-single_variable_calculus) illustrates, adopting the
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
[Section 34.1](#sec_mdl-single_variable_calculus) reports how often this occurs across
three numerical precisions, as measured by
Bertoin et al. (2021) and corrected in their 2023
erratum, and shows how little the choice of $\mathrm{ReLU}'(0)$ ends up
affecting training.

#### Subgradient Methods <a id="subgradient-methods" name="subgradient-methods"></a>

Smooth optimization relies on the descent lemma, which guarantees that a small
step against the gradient lowers the objective. Nonsmooth functions break that
guarantee: at the minimum of $|x|$, the valid subgradient $\tfrac12$ actually
points uphill, as shown in [Section 34.1](#sec_mdl-single_variable_calculus).
Remarkably, the subgradient method converges anyway, because its analysis
tracks the Euclidean distance to a minimizer rather than the objective value
itself. With diminishing step sizes satisfying $\sum_t\eta_t=\infty$ and
$\sum_t\eta_t^2<\infty$, the best objective value seen so far converges to the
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
[Section 34.1](#sec_mdl-single_variable_calculus) guarantees an intermediate point
$\xi$ such that $f(b)-f(a)=f'(\xi)(b-a)$. It is tempting to assume the same
equality holds for vector-valued curves
$\boldsymbol\gamma:\mathbb R\to\mathbb R^n$, but it fails completely. Take the
unit circle $\boldsymbol\gamma(t)=(\cos t,\sin t)$: after a full turn at
$t=2\pi$, the curve returns to its starting point so
$\boldsymbol\gamma(2\pi)-\boldsymbol\gamma(0)=\mathbf 0$, yet the velocity
$\boldsymbol\gamma'(\xi)$ has unit length and is never $\mathbf 0$ for any
$\xi$. What survives in higher dimensions is only the *mean value inequality*,
$\|\boldsymbol\gamma(b)-\boldsymbol\gamma(a)\|\le\sup_\xi\|\boldsymbol\gamma'(\xi)\|\,|b-a|$
(Theorem 5.19 of Rudin (1976)). Fortunately, the Taylor bounds in
[Section 34.2](#sec_mdl-multivariable_calculus) never need a vector version of the
theorem, because they restrict a scalar-valued loss to a line segment, where
the ordinary one-variable theorem applies directly.

#### Jacobians of Matrix-Valued Maps <a id="jacobians-of-matrix-valued-maps" name="jacobians-of-matrix-valued-maps"></a>

In [Section 34.4](#sec_mdl-matrix-calculus), we differentiate scalar losses, so every
gradient conveniently has the same shape as its matrix variable. Once we
differentiate a matrix-valued function with respect to a matrix input, however,
the full derivative becomes a four-index array. A standard way to keep the
algebra linear and familiar is to flatten both matrices with the column-stacking
operator $\operatorname{vec}$, turning the four-index tensor into an ordinary
Jacobian matrix. Under this flattening, a matrix differential
$d\mathbf F=\mathbf A\,d\mathbf X\,\mathbf B$ becomes
$d\operatorname{vec}\mathbf F=(\mathbf B^\top\otimes\mathbf A)\,d\operatorname{vec}\mathbf X$,
and the chain rule simply multiplies Kronecker products. Giles (2008b)
provides a handy catalog of forward and reverse differentiation rules for
matrix products, inverses, determinants, and standard matrix decompositions.

### Automatic Differentiation <a id="automatic-differentiation" name="automatic-differentiation"></a>

#### Optimal Jacobian Accumulation <a id="optimal-jacobian-accumulation" name="optimal-jacobian-accumulation"></a>

As [Section 34.4](#sec_mdl-matrix-calculus) shows, simply changing the order in which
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
[Section 34.5](#sec_mdl-matrix-calculus-autodiff) reduces peak activation memory to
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
$a_0+a_1\varepsilon+\cdots+a_k\varepsilon^k$ subject to $\varepsilon^{k+1}=0$.
Each elementary operation propagates all $k+1$ coefficients in a single pass:
multiplication convolves the two coefficient sequences in $O(k^2)$ operations,
and transcendental functions such as $\exp$, $\log$, and $\sin$ follow from
recurrences of the same $O(k^2)$ cost (Griewank & Walther, 2008). The
exercise on computing second derivatives in one forward pass in
[Section 34.5](#sec_mdl-matrix-calculus-autodiff) is the $k=2$ case.

#### Forward Gradients <a id="forward-gradients" name="forward-gradients"></a>

Reverse-mode differentiation requires storing a tape of intermediate values,
whereas forward mode avoids the tape but requires one pass per input parameter.
Baydin et al. (2022) sidestep both costs by running a
single forward pass along a random Gaussian tangent
$\mathbf v\sim\mathcal N(\mathbf 0,\mathbf I)$ and taking
$(\nabla\ell^\top\mathbf v)\,\mathbf v$ as a stochastic gradient estimate.
Because $\mathbb{E}[\mathbf v\mathbf v^\top]=\mathbf I$, the estimate is
unbiased, and for $n$ parameters its mean squared error is
$(n+1)\|\nabla\ell\|^2$. The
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
when a limit may be swapped with an integral: if $f_k\to f$ pointwise and
$|f_k|\le g$ for a single integrable function $g$, then $\int f_k\to\int f$
(Folland, 1999).

#### Quasi-Monte Carlo <a id="quasi-monte-carlo" name="quasi-monte-carlo"></a>

In [Monte Carlo Estimation](33_chapter_mdl-probability-statistics.md#subsec_mdl-monte-carlo), we compared a second-order grid, whose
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

- [Mathematics for Machine Learning](https://mml-book.github.io/) by Deisenroth, Faisal, and Ong: Chapter 5 ("Vector Calculus") covers gradients, Jacobians, and the chain rule for machine learning ([Section 34.1](#sec_mdl-single_variable_calculus) and [Section 34.2](#sec_mdl-multivariable_calculus)).
- [Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/) by Gilbert Strang (MIT OpenCourseWare): a free textbook whose chapters on integrals, the fundamental theorem, and multiple integrals accompany [Section 34.6](#sec_mdl-integral_calculus).
- [The Matrix Cookbook](https://archive.org/details/imm3274) by Petersen and Pedersen: a reference table of matrix-derivative identities useful for checking results derived by the differential method ([Section 34.4](#sec_mdl-matrix-calculus)).
- [Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation](https://epubs.siam.org/doi/book/10.1137/1.9780898717761) by Griewank and Walther, and [The Art of Differentiating Computer Programs](https://epubs.siam.org/doi/book/10.1137/1.9781611972078) by Naumann: the standard monographs on forward and reverse mode, VJPs and JVPs, checkpointing, and derivative compilers ([Section 34.5](#sec_mdl-matrix-calculus-autodiff)).

**Courses and Tutorials**

- [Essence of Calculus](https://www.3blue1brown.com/topics/calculus) by 3Blue1Brown, [Single Variable Calculus (18.01SC)](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/), and [Multivariable Calculus (18.02SC)](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) on MIT OpenCourseWare.
- [Matrix Calculus for Machine Learning and Beyond (18.S096)](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/) by Edelman and Johnson (MIT OCW), [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/) by Parr and Howard, and [matrixcalculus.org](https://www.matrixcalculus.org/) by Laue, Mitterreiter, and Giesen.
- [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/) by Christopher Olah, [Automatic Differentiation in Machine Learning: a Survey](https://www.jmlr.org/papers/volume18/17-468/17-468.pdf) by Baydin et al., [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) and [Autodidax](https://docs.jax.dev/en/latest/autodidax.html) in the JAX documentation ([Section 34.5](#sec_mdl-matrix-calculus-autodiff)), and [Monte Carlo Gradient Estimation in Machine Learning](https://jmlr.org/papers/v21/19-346.html) by Mohamed et al. for the score-function (REINFORCE) estimator, pathwise reparameterization, and variance reduction with control variates ([Section 34.7](#sec_mdl-expectation-gradients)).

[Discussions](https://d2l.discourse.group/t/36858)
