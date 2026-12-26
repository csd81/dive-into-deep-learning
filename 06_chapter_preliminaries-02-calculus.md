# Preliminaries — Part 2 of 2

Part 2 of 2 of [Preliminaries](06_chapter_preliminaries.md).

## Calculus <a id="sec_calculus" name="sec_calculus"></a>

In Ancient Greece, Archimedes calculated the area of a circle by inscribing regular polygons with increasing numbers of sides $n \to \infty$ ([Figure: Regular polygons with 4, 5, 6, and 8 sides inscribed in a circle](#fig_circle_area)): as the triangles become thinner, their height approaches $r$ and their combined bases approach the circumference $2\pi r$, giving area $\frac{1}{2} r (2\pi r) = \pi r^2$. Approximating curved quantities by simple linear pieces in the limit of small steps lies at the root of both integral calculus and *differential calculus*.

![Regular polygons with 4, 5, 6, and 8 sides inscribed in a circle. As the number of sides grows, the area of the polygon approaches the area of the circle.](img/polygon-circle.svg)

<a id="fig_circle_area" name="fig_circle_area"></a>

In deep learning, differential calculus is the engine of *optimization*. Training a model means adjusting its parameters to minimize a scalar loss function measuring how poorly the model fits its training examples. With millions or billions of parameters, probing each parameter by trial and error would require millions of forward passes per update. Instead, the *derivative* gives the instantaneous rate at which the loss changes with respect to each parameter; collecting all partial derivatives into the *gradient* vector identifies the direction of steepest ascent, and the *chain rule* assembles gradients across nested layers in a single backward pass.

In this section, we develop derivatives, gradients, and the chain rule on a running linear-regression example small enough that every number can be verified by hand. In [Section 1.5](#sec_autograd), we will see how deep learning frameworks automate these calculations for arbitrary programs.

<a id="calculus" name="calculus"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Derivatives <a id="derivatives" name="derivatives"></a>

#### The Derivative as a Limit <a id="the-derivative-as-a-limit" name="the-derivative-as-a-limit"></a>

Suppose a single-parameter model predicts the constant value $w$ for every example, and we evaluate it on three training examples with labels $1$, $1$, and $0$. Summing the squared errors gives

$$L(w) = (w-1)^2 + (w-1)^2 + (w-0)^2 = 3w^2 - 4w + 2.$$

At $w = 1$, the loss is $L(1) = 1$:

<a id="calculus-derivatives-and-differentiation-1" name="calculus-derivatives-and-differentiation-1"></a>

```python
def loss(w):
    return 3 * w ** 2 - 4 * w + 2
```

To see how $L(w)$ responds to a small perturbation $h \neq 0$, we evaluate the difference quotient $\frac{L(1+h) - L(1)}{h}$ as $h$ shrinks from $10^{-1}$ to $10^{-5}$:

<a id="calculus-derivatives-and-differentiation-2" name="calculus-derivatives-and-differentiation-2"></a>

```python
for h in 10.0 ** -np.arange(1, 6):
    print(f'h = {h:.0e}   ratio = {(loss(1 + h) - loss(1)) / h:.5f}')
```

Expanding $L(1+h) = 1 + 2h + 3h^2$ shows that $\frac{L(1+h) - L(1)}{h} = 2 + 3h \to 2$ as $h \to 0$. Formally, for $f: \mathbb{R} \rightarrow \mathbb{R}$, the *derivative* of $f$ at $x$ is the limit

$$f'(x) = \lim_{h \rightarrow 0} \frac{f(x+h) - f(x)}{h}.$$

<p align="right">(1.4.1)</p>

<a id="eq_derivative" name="eq_derivative"></a>

Geometrically, the difference quotient is the slope of the *secant line* through $P = (x, f(x))$ and $Q = (x+h, f(x+h))$; as $h \to 0$, the secant rotates into the *tangent line* at $P$ with slope $f'(x)$ ([Figure: The difference quotient $(f(x+h)-f(x))/h$ is the slope of the secant…](#fig_calc_secant_tangent)).

![The difference quotient $(f(x+h)-f(x))/h$ is the slope of the secant through $P$ and $Q$. As $h \to 0$, $Q$ slides toward $P$ and the secant turns into the tangent at $P$, whose slope is $f'(x)$.](img/calculus-secant-tangent.svg)

<a id="fig_calc_secant_tangent" name="fig_calc_secant_tangent"></a>

Not every function is differentiable everywhere: $|x|$ has a corner at $x = 0$ (slope $-1$ from the left, $+1$ from the right). Even worse, discrete classification accuracy is flat ($f'(x) = 0$) almost everywhere and jumps discontinuously where a prediction flips, providing no gradient signal. That is why classifiers are trained by minimizing smooth surrogate losses such as cross-entropy ([Figure: The 0--1 error ($1$ for a wrong prediction, $0$ for a correct one)…](#fig_calc_surrogate)).

![The 0--1 error ($1$ for a wrong prediction, $0$ for a correct one) and a smooth surrogate loss, plotted against a score $z$ that is positive when the classifier is right. The 0--1 error is flat on either side of its jump, so its slope says nothing. The surrogate slopes downward everywhere and tells the parameters which way to move.](img/calculus-surrogate-loss.svg)

<a id="fig_calc_surrogate" name="fig_calc_surrogate"></a>

#### Rules of Differentiation <a id="rules-of-differentiation" name="rules-of-differentiation"></a>

Given $y = f(x)$, we write $f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx} f(x) = Df(x)$. Common elementary derivatives are

$$
\frac{d}{dx} C = 0, \quad \frac{d}{dx} x^n = n x^{n-1}, \quad
\frac{d}{dx} e^x = e^x, \quad \frac{d}{dx} \log x = \frac{1}{x} \quad (x \gt  0),
$$

and combinations of differentiable functions $f, g$ obey

$$
\begin{aligned}
\frac{d}{dx} [C f(x)] & = C f'(x), &
\frac{d}{dx} [f(x) + g(x)] & = f'(x) + g'(x), \\
\frac{d}{dx} [f(x) g(x)] & = f'(x) g(x) + f(x) g'(x), &
\frac{d}{dx} \frac{f(x)}{g(x)} & = \frac{f'(x) g(x) - f(x) g'(x)}{g(x)^2}.
\end{aligned}
$$

[Figure: The product rule as the area of a rectangle](#fig_calc_product_rule) illustrates the product rule geometrically via the area of a $f(x) \times g(x)$ rectangle (full proofs appear in [Section 34.1](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus)). Applying these rules to $L(w) = 3w^2 - 4w + 2$ immediately gives $L'(w) = 6w - 4$, so $L'(1) = 2$.

![The product rule as the area of a rectangle. When $x$ grows by $h$, the sides $f(x)$ and $g(x)$ grow by about $f'(x) h$ and $g'(x) h$, and the area grows by two thin strips and a corner of area $f'(x) g'(x) h^2$, which is negligible for small $h$.](img/calculus-product-rule.svg)

<a id="fig_calc_product_rule" name="fig_calc_product_rule"></a>

#### First-Order Linear Approximation and Minima <a id="first-order-linear-approximation-and-minima" name="first-order-linear-approximation-and-minima"></a>

Multiplying $\frac{f(x+h) - f(x)}{h} \approx f'(x)$ by $h$ gives the *first-order linear approximation*

$$f(x + h) \approx f(x) + f'(x)\\, h.$$

<p align="right">(1.4.2)</p>

<a id="eq_calculus-linear-1d" name="eq_calculus-linear-1d"></a>

Because $L'(1) = 2 \gt  0$, decreasing $w$ lowers the loss. Stepping opposite the derivative via $w \leftarrow w - \eta L'(w)$ with step size $\eta = 0.1$ moves $w$ from $1$ to $1 - 0.1(2) = 0.8$ and drops $L$ from $1$ to $L(0.8) = 0.72$, close to the tangent prediction $1 + 2(-0.2) = 0.60$ (the $0.12$ gap is the neglected quadratic curvature $3h^2$). At any smooth local minimum, the tangent must be horizontal ($f'(x) = 0$); setting $L'(w) = 6w - 4 = 0$ gives the unique global minimizer $w^\ast = 2/3$, the sample mean of the three labels $1, 1, 0$.

<a id="calculus-visualization-utilities-5" name="calculus-visualization-utilities-5"></a>

```python
w = np.linspace(0, 2, 101)
d2l.plot(w, [loss(w), 2 * w - 1], 'w', 'L(w)',
         legend=['L(w)', 'tangent at w = 1'])
```

### Partial Derivatives and Gradients <a id="subsec_calculus-grad" name="subsec_calculus-grad"></a>

#### Partial Derivatives <a id="partial-derivatives" name="partial-derivatives"></a>

Now give our three-example problem scalar inputs $0$, $1$, and $2$ paired with labels $1$, $1$, and $0$, and fit an affine line $w_1 + w_2 \cdot \textrm{input}$:

$$L(w_1, w_2) = (w_1 - 1)^2 + (w_1 + w_2 - 1)^2 + (w_1 + 2 w_2 - 0)^2.$$

For a multivariate function $y = f(x_1, \ldots, x_n)$, the *partial derivative* with respect to $x_i$ perturbs only coordinate $i$ while holding all other variables fixed:

$$\frac{\partial f}{\partial x_i} = \lim_{h \rightarrow 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_i, \ldots, x_n)}{h}.$$

At $(w_1, w_2) = (1, 0)$, holding $w_2 = 0$ fixed gives $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$, so $\frac{\partial L}{\partial w_1}(1, 0) = 2$; holding $w_1 = 1$ fixed gives $L(1, w_2) = 5w_2^2 + 4w_2 + 1$, with derivative $10w_2 + 4$, so $\frac{\partial L}{\partial w_2}(1, 0) = 4$ ([Figure: The loss $L(w_1, w_2)$ of the line model near $\mathbf{w} = (1, 0)$…](#fig_calc_partial_slices)).

![The loss $L(w_1, w_2)$ of the line model near $\mathbf{w} = (1, 0)$ (black dot). Holding $w_2 = 0$ cuts out the orange curve, the loss of the constant model; holding $w_1 = 1$ cuts out the green curve. Their tangents at the dot (dashed) have slopes $\partial L / \partial w_1 = 2$ and $\partial L / \partial w_2 = 4$.](img/calculus-partial-slices.svg)

<a id="fig_calc_partial_slices" name="fig_calc_partial_slices"></a>

In matrix--vector form ([Section 1.3](06_chapter_preliminaries-01-data-manipulation.md#sec_linear-algebra)), writing each example as a row $(1, \textrm{input}_i)$ of $\mathbf{X}$ gives

$$\mathbf{X} = \begin{bmatrix} 1 & 0 \\\\ 1 & 1 \\\\ 1 & 2 \end{bmatrix}, \quad \mathbf{y} = \begin{bmatrix} 1 \\\\ 1 \\\\ 0 \end{bmatrix}, \quad L(\mathbf{w}) = \\|\mathbf{X}\mathbf{w} - \mathbf{y}\\|^2.$$

We can check these partial derivatives numerically by defining `line_loss(w)` and a finite-difference helper `numerical_gradient(f, w, h=1e-6)` that perturbs one coordinate of `w` at a time by $h = 10^{-6}$ in `float64`:

<a id="calculus-partial-derivatives-1" name="calculus-partial-derivatives-1"></a>

```python
X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows [1, input]
y = np.array([1.0, 1.0, 0.0])

def line_loss(w):
    return np.sum((X @ w - y) ** 2)

def numerical_gradient(f, w, h=1e-6):
    """Finite differences of f at w, moving one coordinate at a time."""
    grad = np.zeros_like(w)
    for i in range(len(w)):
        step = np.zeros_like(w)
        step[i] = h
        grad[i] = (f(w + step) - f(w)) / h
    return grad
```

Evaluating `numerical_gradient(line_loss, w)` at $\mathbf{w} = (1, 0)$ reproduces our analytical partial derivatives $(2, 4)$ to within the $O(h) \approx 10^{-6}$ truncation error:

<a id="calculus-partial-derivatives-2" name="calculus-partial-derivatives-2"></a>

```python
w = np.array([1.0, 0.0])
numerical_gradient(line_loss, w)
```

Note that `numerical_gradient` requires $n$ extra evaluations of $f$ for $n$ parameters, which becomes prohibitive when $n = 10^8$.

#### Numerical Precision Limits of Finite Differences <a id="numerical-precision-limits-of-finite-differences" name="numerical-precision-limits-of-finite-differences"></a>

Finite differences also suffer from floating-point cancellation when $h$ is too small. In finite precision (machine epsilon $\epsilon \approx 2.2 \times 10^{-16}$ in `float64`, $\epsilon \approx 1.2 \times 10^{-7}$ in `float32`), subtracting nearly equal numbers $f(x+h) - f(x)$ cancels leading digits (*catastrophic cancellation*) and divides the $\sim \epsilon$ rounding residual by $h$. Thus *truncation error* ($\propto h$) and *rounding error* ($\propto \epsilon / h$) compete:

<a id="calculus-derivatives-and-differentiation-3" name="calculus-derivatives-and-differentiation-3"></a>

```python
def quotient_error(f, x, df, h):
    """Error of (f(x + h) - f(x)) / h as an estimate of f'(x) = df."""
    return abs((f(x + h) - f(x)) / h - df)

h = np.logspace(-1, -16, 61)  # 61 values of h, evenly spaced on a log scale
```

To compare 64-bit NumPy arithmetic against the 32-bit floating-point format used by default in deep learning, we cast the step grid `h` to a `float32` framework tensor `h32`:

<a id="calculus-finite-differences-1" name="calculus-finite-differences-1"></a>

```python
h32 = torch.tensor(h, dtype=torch.float32)
```

We now evaluate `quotient_error(loss, 1, 2, ...)` at $w = 1$ (where the exact derivative is $L'(1) = 2$) across all $61$ step sizes in both `float64` (`h`) and `float32` (`h32`), overlaying the truncation error line $3h$ and the `float32` rounding asymptote $\epsilon / h$:

<a id="calculus-finite-differences-2" name="calculus-finite-differences-2"></a>

```python
eps32 = np.finfo(np.float32).eps
d2l.plot(h, [quotient_error(loss, 1, 2, h), quotient_error(loss, 1, 2, h32),
             3 * h, eps32 / h], 'h', 'error', xscale='log', yscale='log',
         ylim=(1e-10, 1e1), legend=['float64', 'float32', '3h', 'ε/h'],
         figsize=(5, 3.5))
```

Balancing $3h \approx \epsilon / h$ puts the optimal step at $h^\ast \approx \sqrt{\epsilon / 3}$, losing half the format's digits (best error $\sim 10^{-8}$ at $h \approx 10^{-8}$ in `float64`, and $\sim 10^{-4}$ at $h \approx 10^{-4}$ in `float32`). Analytical differentiation via the chain rule avoids both the $O(n)$ cost and the $\sqrt{\epsilon}$ precision loss, leaving `float64` finite differences for unit-test gradient checking.

#### The Gradient and Steepest Descent <a id="the-gradient-and-steepest-descent" name="the-gradient-and-steepest-descent"></a>

Concatenating all $n$ partial derivatives of $f: \mathbb{R}^n \to \mathbb{R}$ forms the *gradient* vector $\nabla_{\mathbf{x}} f(\mathbf{x}) = (\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n})^\top$ (matching the shape of $\mathbf{x}$), which generalizes [Eq. 1.4.2](#eq_calculus-linear-1d) to simultaneous perturbations $\mathbf{h} \in \mathbb{R}^n$:

$$f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}.$$

<p align="right">(1.4.3)</p>

<a id="eq_calculus-linear" name="eq_calculus-linear"></a>

For a step $\mathbf{h} = t\mathbf{d}$ of length $t \gt  0$ along unit vector $\mathbf{d}$ ($\\|\mathbf{d}\\|_2 = 1$), [Eq. 1.3.4](06_chapter_preliminaries-01-data-manipulation.md#eq_dot_cos) gives $f(\mathbf{x} + t\mathbf{d}) - f(\mathbf{x}) \approx t\\,\\|\nabla f(\mathbf{x})\\|\cos\theta$. Thus $\nabla f(\mathbf{x})$ points in the direction of *steepest ascent* ($\theta = 0^\circ$), $-\nabla f(\mathbf{x})$ points in the direction of *steepest descent* ($\theta = 180^\circ$), and $\nabla f(\mathbf{x})$ is perpendicular to the level set passing through $\mathbf{x}$ ($\theta = 90^\circ$) ([Figure: Level sets of the loss $L(w_1, w_2)$ of the line model](#fig_calc_gradient_field)).

![Level sets of the loss $L(w_1, w_2)$ of the line model. The gradients (red) are perpendicular to the level set through their base points and point uphill. From $\mathbf{w} = (1, 0)$ (black dot), gradient descent with $\eta = 0.1$ (orange) starts along $-\nabla L$, which does not point at the minimum, and zigzags toward it.](img/calculus-gradient-field.svg)

<a id="fig_calc_gradient_field" name="fig_calc_gradient_field"></a>

This motivates *gradient descent*, $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$: from $\mathbf{w} = (1, 0)$ with learning rate $\eta = 0.1$, one step moves to $(1, 0) - 0.1(2, 4) = (0.8, -0.4)$, cutting the loss from $1.0$ to $0.4$. Why does steepest descent zigzag across the valley in [Figure: Level sets of the loss $L(w_1, w_2)$ of the line model](#fig_calc_gradient_field) instead of pointing straight at the global minimum $\mathbf{w}^\ast = (7/6, -1/2)$? Because "steepest" is measured per unit of Euclidean step length $\\|\mathbf{h}\\|_2$, which depends on the units of each coordinate: stretching one feature axis flattens its contours and tilts $-\nabla L$ away from the minimum, which is why standardizing features ([Section 1.2](06_chapter_preliminaries-01-data-manipulation.md#sec_pandas)) and preconditioning curvature ([Chapter 9](15_chapter_optimization.md#chap_optimization)) matter so much in practice.

#### Matrix Calculus Identities <a id="matrix-calculus-identities" name="matrix-calculus-identities"></a>

Three vector gradient identities ([Section 34.4](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus)) allow us to differentiate vector expressions without writing out coordinates:

$$
\begin{aligned}
\nabla_{\mathbf{x}}\\, (\mathbf{a}^\top \mathbf{x}) &= \mathbf{a}, \qquad
\nabla_{\mathbf{x}}\\, (\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, \\
\nabla_{\mathbf{x}} \\|\mathbf{x}\\|^2 &= 2\mathbf{x}.
\end{aligned}
$$

Expanding $L(\mathbf{w}) = \\|\mathbf{X}\mathbf{w} - \mathbf{y}\\|^2 = \mathbf{w}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{w} - 2(\mathbf{X}^\top\mathbf{y})^\top\mathbf{w} + \mathbf{y}^\top\mathbf{y}$ and applying these rules gives

$$\nabla L(\mathbf{w}) = 2\mathbf{X}^\top \mathbf{X} \mathbf{w} - 2\mathbf{X}^\top \mathbf{y} = 2\mathbf{X}^\top (\mathbf{X}\mathbf{w} - \mathbf{y}).$$

<p align="right">(1.4.4)</p>

<a id="eq_calculus-line-grad" name="eq_calculus-line-grad"></a>

In words, each component of the gradient is twice the dot product of the corresponding feature column of $\mathbf{X}$ with the residual vector $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$; at the optimum $\nabla L(\mathbf{w}^\ast) = \mathbf{0}$, the prediction errors are orthogonal to every feature.

### The Chain Rule <a id="subsec_calculus-chain-rule" name="subsec_calculus-chain-rule"></a>

Deep networks compose many nested layers $y = f_L(f_{L-1}(\cdots f_1(\mathbf{x})\cdots))$; differentiating compositions without expanding them relies on the *chain rule*.

For scalar functions $z = f(u)$ and $u = g(x)$, rates of change multiply: $\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$. More generally, if $z = f(u_1, \ldots, u_m)$ where each $u_j = g_j(x_1, \ldots, x_n)$, rates multiply along each path $x_i \to u_j \to z$ and sum across all parallel paths:

$$\frac{\partial z}{\partial x_i} = \sum_{j=1}^m \frac{\partial z}{\partial u_j} \frac{\partial u_j}{\partial x_i} \quad \Longrightarrow \quad \nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z,$$

where $\mathbf{J} \in \mathbb{R}^{m \times n}$ is the *Jacobian matrix* of $\mathbf{u}$ with respect to $\mathbf{x}$, with entries $J_{ji} = \frac{\partial u_j}{\partial x_i}$. For an affine map $\mathbf{u} = \mathbf{A}\mathbf{x} - \mathbf{y}$, the Jacobian is simply $\mathbf{J} = \mathbf{A}$.

A small case is worth working by hand. Let $z = u^2 + v$ with $u = x_1 x_2$ and $v = x_2^2$, evaluated at $(x_1, x_2) = (1, 2)$. The input $x_2$ reaches $z$ along two paths, one through $u$ and one through $v$ ([Figure: The chain rule for $z = u^2 + v$ with $u = x_1 x_2$ and $v = x_2^2$…](#fig_calc_chain_paths)). Each path contributes the product of its local derivatives, and the two contributions add: $\partial z / \partial x_2 = 4 \cdot 1 + 1 \cdot 4 = 8$.

![The chain rule for $z = u^2 + v$ with $u = x_1 x_2$ and $v = x_2^2$ at $(x_1, x_2) = (1, 2)$. Each box shows the value of a variable (black) and the derivative of $z$ with respect to it (red), and each red arrow carries a local derivative. Derivatives multiply along a path and add where two paths meet, as they do at $x_2$.](img/calculus-parallel-dag.svg)

<a id="fig_calc_chain_paths" name="fig_calc_chain_paths"></a>

Decomposing our line loss $L(\mathbf{w}) = \\|\mathbf{X}\mathbf{w} - \mathbf{y}\\|^2$ into two stages, namely (1) inner residuals $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ with Jacobian $\mathbf{J} = \mathbf{X}$ and (2) outer squared norm $L = \\|\mathbf{r}\\|^2$ with gradient $\nabla_{\mathbf{r}} L = 2\mathbf{r}$, the multivariate chain rule recovers $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r})$ in two passes:

<a id="calculus-functions-of-many-variables" name="calculus-functions-of-many-variables"></a>

```python
r = X @ w - y    # forward: errors, from which the loss is r @ r
grad_r = 2 * r   # backward: gradient of the loss with respect to r
X.T @ grad_r     # backward: gradient with respect to w
```

The *forward pass* computes $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ and $L = \mathbf{r}^\top\mathbf{r}$; the *backward pass* (*backpropagation*) multiplies $2\mathbf{r}$ by $\mathbf{X}^\top$, computing the exact gradient with respect to all parameters at roughly the cost of one forward evaluation. In [Section 1.5](#sec_autograd), we hand this mechanical backward pass over to the framework's automatic differentiation engine.

### Summary <a id="summary-4" name="summary-4"></a>

The derivative $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ gives the slope of the tangent line and the local linear approximation $f(x+h) \approx f(x) + f'(x)h$. For $f: \mathbb{R}^n \to \mathbb{R}$, the gradient $\nabla_{\mathbf{x}} f(\mathbf{x})$ collects all partial derivatives, satisfies $f(\mathbf{x}+\mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}$, and points in the direction of steepest ascent (perpendicular to level sets), motivating gradient descent $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$. Unlike finite differences, which cost $O(n)$ evaluations and lose precision to catastrophic cancellation ($\sim \sqrt{\epsilon}$), the multivariate chain rule $\nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z$ propagates exact gradients backward from the loss to all parameters in a single backward pass (*backpropagation*).

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **Differentiating $x^x$ when both base and exponent vary.** For $x \gt  0$, consider the function $f(x) = x^x$, in which $x$ appears in both the base and the exponent.
    1. Explain why applying the power rule alone (treating the exponent as constant to get $x \cdot x^{x-1} = x^x$) and applying the exponential rule alone (treating the base as constant to get $x^x \log x$) are both incorrect.
    1. Rewrite $x^x = e^{x \log x}$ and apply the chain rule and product rule to find $f'(x)$. Notice that the true derivative is the *sum* of the two naive answers from Part 1; explain why this happens using the two-variable chain rule applied to $g(u, v) = u^v$ along $u = x, v = x$.

1. **Why squared error yields the mean and absolute error yields the median.** Suppose a single-parameter model predicts the constant value $w \in \mathbb{R}$ for $n$ training examples with scalar labels $y_1, \ldots, y_n$.
    1. Differentiate the sum of squared errors $L_2(w) = \sum_{i=1}^n (w - y_i)^2$ with respect to $w$, set the derivative to zero, and prove that the unique minimizer is the sample *mean* $w^\ast = \frac{1}{n}\sum_{i=1}^n y_i$.
    1. Now consider the sum of absolute errors $L_1(w) = \sum_{i=1}^n |w - y_i|$. Show that at any point $w$ not equal to one of the labels $y_i$, the derivative $L_1'(w)$ equals the number of labels strictly less than $w$ minus the number of labels strictly greater than $w$. At which values of $w$ does $L_1'(w)$ fail to exist? Conclude that $L_1(w)$ is minimized by any sample *median* of $\\{y_1, \ldots, y_n\\}$.
    1. For the four labels $\\{1, 1, 0, 10\\}$, compute the $L_2$ minimizer (mean) and the $L_1$ minimizer (median). What happens to each minimizer if the outlier label $10$ is corrupted to $100$?

1. **Gradient of the Euclidean norm.** Compute the gradient $\nabla_{\mathbf{x}} f(\mathbf{x})$ of the unsquared Euclidean norm $f(\mathbf{x}) = \\|\mathbf{x}\\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$ for any nonzero vector $\mathbf{x} \neq \mathbf{0}$, and verify that $\\|\nabla_{\mathbf{x}} f(\mathbf{x})\\|_2 = 1$ everywhere it exists. What happens to the gradient at the origin $\mathbf{x} = \mathbf{0}$, and why?

1. **Step-size stability of gradient descent.** Consider minimizing the isotropic quadratic bowl $f(\mathbf{x}) = \\|\mathbf{x}\\|_2^2$ via the gradient descent update $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$ with learning rate $\eta \gt  0$.
    1. Starting from $\mathbf{x}_0 = (1, 1)^\top$, compute $\mathbf{x}_1$ and the new objective value $f(\mathbf{x}_1)$ after a single step for three choices of learning rate: $\eta = 0.1$, $\eta = 1.0$, and $\eta = 2.0$.
    1. Write $\mathbf{x}_{k+1}$ in closed form in terms of $\mathbf{x}_k$ and $\eta$. For what range of learning rates $\eta \gt  0$ does a gradient descent step strictly decrease $f(\mathbf{x})$ from any nonzero starting point $\mathbf{x}_k \neq \mathbf{0}$? Which special value of $\eta$ jumps directly to the global minimum $\mathbf{x}^\ast = \mathbf{0}$ in a single step, and what happens when $\eta \gt  1$?
    1. Characterize the stationary points $\mathbf{x}$ at which a gradient descent step leaves the parameter vector unchanged ($\mathbf{x}_{k+1} = \mathbf{x}_k$), both for $f(\mathbf{x}) = \\|\mathbf{x}\\|_2^2$ and for a general differentiable objective $f$.

1. [code] **Central differences versus forward differences.** ● The one-sided *forward difference* $\frac{f(x+h) - f(x)}{h}$ analyzed in this section has truncation error $O(h)$. The symmetric *central difference*

   $$\frac{f(x+h) - f(x-h)}{2h}$$

   evaluates $f$ at $x+h$ and $x-h$ so that the $O(h)$ quadratic terms cancel out. Write a central-difference version of `quotient_error` and evaluate it across our logarithmic grid of $h$ values in `float64`:
    1. For the quadratic loss $L(w) = 3w^2 - 4w + 2$ at $w = 1$, plot the forward-difference and central-difference error curves on the same log--log axes. Why does the central-difference error drop straight to machine epsilon ($\sim 10^{-16}$) even at large $h = 10^{-1}$ on a quadratic function?
    1. Now repeat the comparison on a non-quadratic function, $f(x) = e^x$ at $x = 0$ (where $f'(0) = 1$). Compare the slope of the large-$h$ truncation branch of the central-difference curve against the slope-$1$ forward-difference branch, identify the optimal step size $h^\ast$ and minimum achievable error for each method, and explain both using the Taylor expansion $e^{\pm h} = 1 \pm h + \frac{h^2}{2} \pm \frac{h^3}{6} + \cdots$.

1. [code] **Gradient checking in `float64` versus `float32`.** ● Although finite differences are far too slow for training, central finite differences are the gold standard for unit-testing hand-derived or custom-kernel gradients.
    1. Write a function `central_gradient(f, x, h=1e-5)` that estimates $\nabla f(\mathbf{x})$ for $f: \mathbb{R}^n \to \mathbb{R}$ via central differences. Use it in `float64` to test the quadratic-form gradient identity $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ on a random *non-symmetric* $5 \times 5$ matrix $\mathbf{A}$ at a random vector $\mathbf{x} \in \mathbb{R}^5$, and report the maximum relative error across the five coordinates.
    1. Now run the same check against the *buggy* formula $2\mathbf{A}\mathbf{x}$ (a common mistake made when forgetting that $\mathbf{A}$ is not symmetric). How large is the relative error now?
    1. Finally, repeat the check of the correct formula $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ in 32-bit `float32` using framework tensors across $h \in \\{10^{-1}, 10^{-2}, \ldots, 10^{-6}\\}$. Which $h$ achieves the smallest relative error in `float32`, why does it differ from the forward-difference optimum $h^\ast \approx 10^{-4}$, and what relative-error threshold cleanly separates a correct gradient implementation from a buggy one in `float32`?

[Discussions](https://d2l.discourse.group/t/33)

## Automatic Differentiation <a id="sec_autograd" name="sec_autograd"></a>

In [Section 1.4](#sec_calculus), deriving the gradient $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r}) = (2, 4)$ of our two-parameter line model by hand was straightforward, whereas doing so across dozens of layers and billions of parameters would be hopeless. Modern deep learning frameworks automate this via *automatic differentiation* (*autograd*): as a program evaluates a scalar loss, the framework traces the elementary operations into a *computational graph* and traverses that graph in reverse (*backpropagation*) to apply the chain rule mechanically. Remarkably, whether a model has two parameters or a billion, a single backward sweep computes the exact gradient with respect to *all* of them at only a small constant multiple of the forward-pass cost.

<a id="autograd-automatic-differentiation" name="autograd-automatic-differentiation"></a>

```python
import torch
```

### Computing Gradients <a id="computing-gradients" name="computing-gradients"></a>

#### The Forward Pass <a id="the-forward-pass" name="the-forward-pass"></a>

We first set up the line model $L(\mathbf{w}) = \\|\mathbf{X}\mathbf{w} - \mathbf{y}\\|^2$ at $\mathbf{w} = (1, 0)$ from [Section 1.4](#sec_calculus) using framework tensors, writing only the forward pass:

<a id="autograd-a-simple-function-1" name="autograd-a-simple-function-1"></a>

```python
X = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # [1, input]
y = torch.tensor([1.0, 1.0, 0.0])
w = torch.tensor([1.0, 0.0])

def loss(w):
    return ((X @ w - y) ** 2).sum()
```

Because recording operations and saving intermediate activations consumes memory, the framework tracks only operations that depend on parameters explicitly marked for gradients.

Calling `w.requires_grad_(True)` marks `w` in place so PyTorch tracks operations involving `w` and stores the resulting gradient in `w.grad`:

<a id="autograd-a-simple-function-2" name="autograd-a-simple-function-2"></a>

```python
w.requires_grad_(True)
```

We now evaluate `L = loss(w)`, and PyTorch automatically records the sequence of operations connecting `w` to `L`:

<a id="autograd-a-simple-function-3" name="autograd-a-simple-function-3"></a>

```python
L = loss(w)
L
```

Notice `grad_fn=<SumBackward0>` on `L`, recording the final operation in the computational graph.

The recorded trace forms the *computational graph* shown in [Figure: The computational graph of…](#fig_autograd_graph), breaking the loss into four primitive operations: $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$, $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$, $\mathbf{s} = \mathbf{r} \odot \mathbf{r}$, and $L = \sum_i s_i$.

![The computational graph of $L = \\|\mathbf{X}\mathbf{w} - \mathbf{y}\\|^2$ at $\mathbf{w} = (1, 0)$, with one node for $\mathbf{w}$ and for each value computed from it; the constants $\mathbf{X}$ and $\mathbf{y}$ are not drawn, and $\mathbf{r} \odot \mathbf{r}$ is the elementwise square. Each node shows its value (black) and the gradient of $L$ with respect to it (red). The forward pass (blue) runs from left to right; the backward pass (red) starts from $1$ at $L$ and applies the local rule of each operation, from right to left.](img/autograd-comp-graph.svg)

<a id="fig_autograd_graph" name="fig_autograd_graph"></a>

#### The Backward Pass <a id="the-backward-pass" name="the-backward-pass"></a>

Triggering the backward pass propagates sensitivities from $\partial L/\partial L = 1$ at the output back to $\mathbf{w}$ through each node's local derivative rule,

$$\nabla_{\mathbf{s}} L = \mathbf{1} \to \nabla_{\mathbf{r}} L = 2\mathbf{r} \to \nabla_{\hat{\mathbf{y}}} L = 2\mathbf{r} \to \nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r}),$$

reproducing $(2, 4)$:

`L.backward()` runs the backward pass and stores the gradient in `w.grad`.

<a id="autograd-a-simple-function-4" name="autograd-a-simple-function-4"></a>

```python
L.backward()
w.grad
```

Because local backward rules require intermediate activations from the forward pass (such as $\mathbf{r}$ and $\mathbf{X}$), training consumes substantially more memory than inference ([Figure: Memory during a forward pass through four layers with outputs…](#fig_autograd_memory)).

![Memory during a forward pass through four layers with outputs $\mathbf{h}_1, \ldots, \mathbf{h}_4$. (a) When gradients are tracked, every output is kept, because the backward pass (red) will need it. (b) When they are not, as during inference, an output can be freed as soon as the next layer has used it.](img/autograd-activation-memory.svg)

<a id="fig_autograd_memory" name="fig_autograd_memory"></a>

#### Repeated Backward Passes <a id="repeated-backward-passes" name="repeated-backward-passes"></a>

What happens when we evaluate the gradient a second time at the same parameter vector $\mathbf{w}$?

<a id="autograd-a-simple-function-6" name="autograd-a-simple-function-6"></a>

```python
L = loss(w)
L.backward()
w.grad  # the new gradient was added to the old one
```

In PyTorch, `w.grad` becomes `(4, 8)` because PyTorch *adds* each new gradient into `w.grad` by default, which makes summing gradients across micro-batches or multiple loss terms convenient. In a standard training loop, always clear the buffer before the next step via `w.grad.zero_()`.

#### Vector-Valued Functions <a id="vector-valued-functions" name="vector-valued-functions"></a>

When an operation produces a vector of $m$ outputs $\mathbf{u} \in \mathbb{R}^m$ from $n$ inputs $\mathbf{x} \in \mathbb{R}^n$ with $m \times n$ Jacobian $\mathbf{J}$, a backward pass seeded with a weight vector $\mathbf{v} \in \mathbb{R}^m$ computes the transposed *vector--Jacobian product* $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{x}}(\mathbf{v}^\top \mathbf{u})$ without materializing $\mathbf{J}$. Passing $\mathbf{v} = \mathbf{1}$ on the per-example squared errors $(r_1^2, r_2^2, r_3^2)$ differentiates their sum:

Calling `backward()` on a non-scalar tensor requires passing $\mathbf{v}$ explicitly via `gradient=torch.ones(3)` (equivalent to `losses.sum().backward()`).

<a id="autograd-backward-for-non-scalar-variables" name="autograd-backward-for-non-scalar-variables"></a>

```python
w.grad.zero_()
losses = (X @ w - y) ** 2  # one loss per example
losses.backward(gradient=torch.ones(3))  # = losses.sum().backward()
w.grad
```

### Controlling the Graph <a id="controlling-the-graph" name="controlling-the-graph"></a>

#### Detaching Values <a id="detaching-values" name="detaching-values"></a>

*Detaching* a tensor creates a view or copy with the same numerical values but no link to its ancestors in the computational graph, so backpropagation treats it as a constant. Consider $u = x^2$ and $z = u x$ on $\mathbf{x} = (0, 1, 2, 3)$ ([Figure: The product $z = ux$ with $u = x^2$, (a) attached and (b) detached](#fig_autograd_detach)): when $u$ is attached, gradient flows along both paths to give $\partial z/\partial x = 3x^2$; when $u$ is detached to $c$, differentiating $z = c x$ treats $c$ as a constant and gives $\partial z/\partial x = c = x^2$ (essential whenever a network computes its own bootstrap target, as in deep Q-learning, [Section 15.4](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_dqn)).

![The product $z = ux$ with $u = x^2$, (a) attached and (b) detached. Blue arrows are operations of the forward pass; red arrows show the backward pass, labeled with the local derivatives it multiplies by. Detaching $u$ creates a constant $c$ with the same value and no connection to $x$.](img/autograd-detach.svg)

<a id="fig_autograd_detach" name="fig_autograd_detach"></a>

`u.detach()` returns a tensor sharing `u`'s values but stripped of its history.

<a id="autograd-detaching-computation-1" name="autograd-detaching-computation-1"></a>

```python
x = torch.arange(4.0, requires_grad=True)
u = x * x
c = u.detach()  # values of u, no history
z = c * x
z.sum().backward()
x.grad
```

By contrast, if we compute `z = u * x` directly without detaching `u`, backpropagation flows through both factors of $z = x^3$ and returns $\partial z / \partial x = 3x^2 = (0, 3, 12, 27)$:

<a id="autograd-detaching-computation-2" name="autograd-detaching-computation-2"></a>

```python
x.grad.zero_()
z = u * x
z.sum().backward()
x.grad
```

#### Disabling Gradient Tracking <a id="disabling-gradient-tracking" name="disabling-gradient-tracking"></a>

During validation, inference, or parameter updates $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$, we disable gradient tracking so those operations are not recorded on the loss graph:

`with torch.no_grad():` disables tracking (required when modifying a leaf tensor with `requires_grad=True` in place).

<a id="autograd-turning-off-gradient-tracking-1" name="autograd-turning-off-gradient-tracking-1"></a>

```python
with torch.no_grad():  # nothing in this block is recorded
    w -= 0.1 * w.grad
    L = loss(w)
w, L
```

As in [Section 1.4](#sec_calculus), one step with $\eta = 0.1$ moves $\mathbf{w}$ from $(1, 0)$ to $(0.8, -0.4)$ and lowers the loss from $1$ to $0.4$.

### Differentiating Programs <a id="differentiating-programs" name="differentiating-programs"></a>

#### Control Flow <a id="subsec_autograd_control_flow" name="subsec_autograd_control_flow"></a>

Because autograd records the sequence of elementary operations that *actually executed* on a given input, it differentiates Python functions containing data-dependent `while` loops and `if`/`else` branches directly:

<a id="autograd-gradients-and-python-control-flow-1" name="autograd-gradients-and-python-control-flow-1"></a>

```python
def f(a):
    b = a * 2
    while torch.linalg.vector_norm(b) < 1000:
        b = b * 2
    if b.sum() > 0:
        c = b
    else:
        c = 100 * b
    return c
```

For any nonzero scalar $a$ (at $a = 0$ the `while` loop would never terminate), `f(a)` performs a fixed sequence of multiplications by $2$ (and possibly $100$), so `f(a) = k * a` is piecewise linear with local slope $k = f(a)/a$ ([Figure: The graphs recorded by `f` for two inputs](#fig_autograd_dynamic)). Specifically, $a = 0.3$ doubles $12$ times to reach $0.3 \times 2^{12} = 1228.8 \ge 1000$ and takes the positive branch ($k = 2^{12} = 4096$), whereas $a = -0.75$ doubles $11$ times to $-1536$ and takes the `else` branch ($k = 100 \times 2^{11} = 204{,}800$). Autograd recovers both slopes:

<a id="autograd-gradients-and-python-control-flow-2" name="autograd-gradients-and-python-control-flow-2"></a>

```python
for value in (0.3, -0.75):
    a = torch.tensor(value, requires_grad=True)
    fa = f(a)
    fa.backward()
    print(f'a = {value:5.2f}   f(a) / a = {fa.item() / value:6.0f}   '
          f'gradient = {a.grad.item():6.0f}')
```

![The graphs recorded by `f` for two inputs. For $a = 0.3$, `f` doubles $a$ $12$ times and the first branch runs; for $a = -0.75$, it doubles $a$ $11$ times and the second branch runs. Each graph is linear in $a$, with its own slope.](img/autograd-dynamic.svg)

<a id="fig_autograd_dynamic" name="fig_autograd_dynamic"></a>

Keep in mind that autograd differentiates the *executed trace* rather than the abstract mathematical function: at a threshold point where the loop count jumps, $f(a)$ is discontinuous, yet autograd returns the slope of whichever branch ran.

### Forward and Reverse Mode <a id="subsec_autograd_fwd_rev" name="subsec_autograd_fwd_rev"></a>

For a mapping $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$ with $m \times n$ Jacobian $\mathbf{J}$, the chain rule can be traversed in either direction ([Figure: Two ways to fill the $m \times n$ Jacobian $\mathbf{J}$ of a function…](#fig_autograd_fwd_rev); see Wengert (1964); Linnainmaa (1970) and [Section 34.5](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus-autodiff)):

* **Reverse mode (vector--Jacobian product, VJP):** A reverse sweep seeded with $\mathbf{v} \in \mathbb{R}^m$ at the outputs computes $\mathbf{J}^\top \mathbf{v}$; seeding with the $j^\textrm{th}$ standard basis vector $\mathbf{v} = \mathbf{e}_j$ extracts row $j$ of $\mathbf{J}$ ($m$ sweeps for the full Jacobian).
* **Forward mode (Jacobian--vector product, JVP):** A forward sweep seeded with a tangent $\mathbf{d} \in \mathbb{R}^n$ at the inputs propagates derivatives forward alongside values to compute $\mathbf{J}\mathbf{d}$; seeding with $\mathbf{d} = \mathbf{e}_i$ extracts column $i$ of $\mathbf{J}$ ($n$ sweeps for the full Jacobian, with constant $2\times$ memory overhead).

![Two ways to fill the $m \times n$ Jacobian $\mathbf{J}$ of a function with $n$ inputs and $m$ outputs: (a) forward mode, $n$ sweeps in all; (b) reverse mode, $m$ sweeps in all.](img/autograd-fwd-vs-rev.svg)

<a id="fig_autograd_fwd_rev" name="fig_autograd_fwd_rev"></a>

PyTorch provides `torch.func.vjp`, `torch.func.jvp`, `torch.func.jacrev`, and `torch.func.jacfwd`.

A scalar loss function has $m = 1$ output and $n$ parameters, so its Jacobian is a single row $\nabla_{\mathbf{w}} L^\top$. Reverse mode (*backpropagation*) computes all $n$ components of the gradient in *one sweep*, whereas forward mode would require $n$ sweeps, which explains why reverse mode is universal for training deep networks.

### Summary <a id="summary-5" name="summary-5"></a>

Automatic differentiation traces the elementary operations of a forward pass into a computational graph and applies local derivative rules in reverse to compute exact gradients, reproducing $\nabla_{\mathbf{w}} L = (2, 4)$ on our line model without hand-written derivative code. Detaching an intermediate value severs its history so backpropagation treats it as a constant, while disabling gradient tracking keeps parameter updates and inference evaluations off the graph and avoids caching forward activations. Because the graph records the operations that actually executed on a given input, autograd differentiates seamlessly through Python loops and conditionals. Finally, one forward-mode sweep computes a Jacobian--vector product $\mathbf{J}\mathbf{d}$ (one column per basis seed) whereas one reverse-mode sweep computes a vector--Jacobian product $\mathbf{J}^\top\mathbf{v}$ (one row per basis seed), so for a scalar loss ($m = 1$) a single reverse sweep yields the entire $n$-parameter gradient.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. [code] **Detached intermediates.** Let `u = x * x` and `c = u.detach()`,
   and consider `z = c * c`, `z = u * c`, and `z = u * u`. For each `z`,
   recompute `u` and `c`, reset `x.grad`, and call `backward` on the sum of
   the entries of `z`. Before running any code, predict the outcome of each
   call, including the resulting `x.grad`. Check your predictions, and
   explain the ratio between the gradients for `z = u * c` and `z = u * u`.

2. [code] **Manual parameter updates.** Perform the gradient step of this
   section as `w = w - 0.1 * w.grad`, outside `torch.no_grad()`, and inspect
   `w.requires_grad`, `w.grad_fn`, `w.is_leaf`, and `w.grad`. Explain what
   the update has done to the graph, predict what a second forward and
   backward pass leaves in `w.grad`, and check.

3. [code] **From scalar to vector input.** Replace the scalar input `a` of
   the function `f` defined in [Control Flow](#subsec_autograd_control_flow) by a
   random vector of length 5, and differentiate the sum of the entries of
   `fa = f(a)` with respect to `a`.
    1. Express `f(a)` in terms of `a`, and give the Jacobian of `f` at `a`
       and the gradient of the sum of the entries of `fa`.
    1. Compute this gradient with automatic differentiation and check
       whether it still equals `fa / a` elementwise.
    1. Describe the set of inputs `a` at which `f` jumps. Which part of
       this set has no counterpart for a scalar input?

1. [code] **Programs versus functions.** Automatic differentiation
   differentiates the operations that a program executes, not the function
   that the program computes.
    1. The functions $|x|$ and $\sqrt{x^2}$ are equal. Compute the
       derivative of each at $x = 0$ by automatic differentiation, using the
       framework's absolute value and square root. Explain both results from
       the local derivatives of the operations involved. Neither function
       has a derivative at $0$; which of the two results does more harm in
       training, and why?
    1. Write a program that returns $x^2$ for every input $x$ but whose
       automatic derivative at $x = 0$ is $1$ instead of $0$. Explain why
       automatic differentiation cannot detect the difference.

1. **Cost of second derivatives.** ● The counting argument in
   [Forward and Reverse Mode](#subsec_autograd_fwd_rev) puts the cost of the gradient of a
   scalar loss with $n$ parameters at one reverse sweep. Use the same argument to
   estimate, in units of function evaluations, the cost of the full Hessian
   (the $n \times n$ matrix of second derivatives) and the cost of a single
   Hessian–vector product. Explain the difference between the two costs.

[Discussions](https://d2l.discourse.group/t/35)

## Probability and Statistics <a id="sec_prob" name="sec_prob"></a>

Machine learning is all about reasoning under uncertainty: predicting how likely a patient is to suffer a heart attack, judging whether a sensor reading is anomalous, or telling whether an accuracy difference from $0.90$ ($230/256$ test images) to $0.87$ on the next minibatch reflects a real change or random sampling fluctuation.

Probability theory's cleanest thought experiment is still the coin toss: if a coin lands on heads $56$ times in $100$ tosses, should we suspect that it is biased? Even a fair coin rarely lands on heads exactly $50$ times, so we must ask whether a deviation of $6$ heads is larger than chance routinely produces. *Probability* reasons forward from a known model (a fair coin) to the likelihood of outcomes, while *statistics* reasons backward from observed data ($56$ heads in $100$ tosses) to infer properties of the underlying process.

In this section, we simulate coin tosses to watch sampling fluctuations unfold, introduce sample spaces, events, random variables, joint distributions, and independence, and derive the *standard error* $\sigma/\sqrt{n}$ via expectation and variance to settle the coin question. We then develop conditional probability and Bayes' theorem on a two-step medical diagnostic test.

<a id="probability-probability-and-statistics" name="probability-probability-and-statistics"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="probability-probability-and-statistics-1" name="probability-probability-and-statistics-1"></a>

```python
import random
from torch.distributions.multinomial import Multinomial
```

### Sampling <a id="sampling" name="sampling"></a>

#### Simulated Coin Tosses <a id="simulated-coin-tosses" name="simulated-coin-tosses"></a>

For a *fair* coin, symmetry between heads and tails implies $P(\textrm{heads}) = 0.5$. Drawing realizations from a random process is called *sampling*: below, we simulate $100$ tosses first by testing whether uniform draws from $[0, 1)$ exceed $0.5$, and then using our framework's *multinomial* sampler with $n = 100$ and probabilities $(0.5, 0.5)$:

<a id="probability-a-simple-example-tossing-coins-1" name="probability-a-simple-example-tossing-coins-1"></a>

```python
num_tosses = 100
heads = sum([random.random() > 0.5 for _ in range(num_tosses)])
tails = num_tosses - heads
print("heads, tails: ", [heads, tails])
```

<a id="probability-a-simple-example-tossing-coins-2" name="probability-a-simple-example-tossing-coins-2"></a>

```python
fair_probs = torch.tensor([0.5, 0.5])
Multinomial(100, fair_probs).sample()
```

#### Frequencies and Probabilities <a id="frequencies-and-probabilities" name="frequencies-and-probabilities"></a>

Dividing the observed counts by $n$ gives the empirical *frequency* $\hat{p}$, an *estimator* of the true probability $p = P(\textrm{heads}) = 0.5$. Repeating the 100-toss experiment five times simultaneously produces a $5 \times 2$ matrix of empirical frequencies that fluctuate noticeably around $0.5$:

<a id="probability-a-simple-example-tossing-coins-3" name="probability-a-simple-example-tossing-coins-3"></a>

```python
Multinomial(100, fair_probs).sample((5,)) / 100
```

Increasing the sample size a hundredfold to $n = 10{,}000$ tosses shrinks the typical sampling error by $\sqrt{100} = 10$, pulling the empirical head and tail frequencies much closer to $(0.5, 0.5)$:

<a id="probability-a-simple-example-tossing-coins-4" name="probability-a-simple-example-tossing-coins-4"></a>

```python
Multinomial(10000, fair_probs).sample() / 10000
```

Tracking the running frequency after every toss from $1$ to $10{,}000$ via `cumsum` illustrates the *law of large numbers* ([Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics)), which guarantees that $\hat{p} \to p$ as $n \to \infty$:

<a id="probability-a-simple-example-tossing-coins-5" name="probability-a-simple-example-tossing-coins-5"></a>

```python
n = 10000
tosses = (torch.rand(n) < 0.5).to(torch.float32)  # 1 is heads, 0 is tails
estimates = tosses.cumsum(dim=0) / torch.arange(1, n + 1)
d2l.plot(torch.arange(1, n + 1), [estimates, torch.full((n,), 0.5)],
         'tosses', 'frequency of heads',
         legend=['running frequency', 'P(heads)'], xscale='log',
         figsize=(4.5, 3))
```

To know *how fast* $\hat{p}$ settles—and whether $56/100$ is suspicious—we now formalize random variables and their spread.

### Events and Random Variables <a id="events-and-random-variables" name="events-and-random-variables"></a>

#### Sample Spaces and Events <a id="sample-spaces-and-events" name="sample-spaces-and-events"></a>

The set of all possible outcomes of a random experiment is its *sample space* $\mathcal{S}$ (for one die roll, $\mathcal{S} = \\{1, 2, 3, 4, 5, 6\\}$). An *event* is any subset $\mathcal{A} \subseteq \mathcal{S}$ (such as "rolling an even number," $\mathcal{A} = \\{2, 4, 6\\}$, or "at least $5$," $\mathcal{B} = \\{5, 6\\}$). A *probability* function $P$ assigns a real number to every event $\mathcal{A} \subseteq \mathcal{S}$ subject to Kolmogorov's three axioms (Kolmogorov, 1933):

* **Nonnegativity:** $P(\mathcal{A}) \geq 0$;
* **Normalization:** $P(\mathcal{S}) = 1$;
* **Countable additivity:** for mutually exclusive events $\mathcal{A}_1, \mathcal{A}_2, \ldots$ ($\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$ for $i \neq j$), $P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$.

From these axioms follow the complement rule $P(\mathcal{A}') = 1 - P(\mathcal{A})$, $P(\emptyset) = 0$, and the inclusion--exclusion formula ([Figure: Two events $\mathcal{A}$ and $\mathcal{B}$ in a sample space…](#fig_prob_venn)):

$$P(\mathcal{A} \cup \mathcal{B}) = P(\mathcal{A}) + P(\mathcal{B}) - P(\mathcal{A} \cap \mathcal{B}).$$

![Two events $\mathcal{A}$ and $\mathcal{B}$ in a sample space $\mathcal{S}$. The sum $P(\mathcal{A}) + P(\mathcal{B})$ counts the overlap $\mathcal{A} \cap \mathcal{B}$ twice.](img/probability-venn.svg)

<a id="fig_prob_venn" name="fig_prob_venn"></a>

#### Random Variables and Distributions <a id="random-variables-and-distributions" name="random-variables-and-distributions"></a>

A *random variable* $X$ maps outcomes in $\mathcal{S}$ to numerical values (for example, the number of heads in $100$ coin tosses maps $2^{100}$ sequences to $\\{0, \ldots, 100\\}$). A *discrete* random variable assigns probability mass $P(X = v)$ to each value $v$ (its *distribution* $P(X)$). A *continuous* random variable (such as a person's exact height) is described instead by a *probability density* $p(x)$ ([Figure: A discrete random variable puts probability on individual values…](#fig_prob_density)), where the probability of landing in $[a, b]$ is the area under the density curve, $P(a \leq X \leq b) = \int_a^b p(x)\\,dx$ ([Section 36.1](33_chapter_mdl-probability-statistics-01-random-variables.md#sec_mdl-random_variables)).

![A discrete random variable puts probability on individual values (left). A continuous random variable has a density, and the probability of an interval is the area under the density (right).](img/probability-density.svg)

<a id="fig_prob_density" name="fig_prob_density"></a>

#### Joint, Marginal, and Independent Distributions <a id="joint-marginal-and-independent-distributions" name="joint-marginal-and-independent-distributions"></a>

The *joint distribution* $P(X = x, Y = y)$ of two random variables gives the probability that $X = x$ and $Y = y$ occur together. For example, for rain ($X$) and carrying an umbrella ($Y$) on a random day:

| $P(X, Y)$ | umbrella | no umbrella |
|:--|--:|--:|
| rain | 0.25 | 0.05 |
| no rain | 0.10 | 0.60 |

Summing out one variable recovers the *marginal distribution* of the other (*marginalization*, [Figure: A joint distribution $P(X, Y)$ as a table](#fig_prob_joint)):

$$P(X = x) = \sum_y P(X = x, Y = y),$$

so $P(\textrm{rain}) = 0.25 + 0.05 = 0.30$ and $P(\textrm{umbrella}) = 0.25 + 0.10 = 0.35$.

![A joint distribution $P(X, Y)$ as a table. Summing a row or a column gives a marginal distribution. Dividing a row by its sum gives a conditional distribution, here $P(Y \mid X = x_2)$.](img/probability-joint-grid.svg)

<a id="fig_prob_joint" name="fig_prob_joint"></a>

Two random variables $X$ and $Y$ are *independent* ($X \perp Y$) if their joint distribution factorizes into the product of their marginals:

$$P(X, Y) = P(X) P(Y).$$

Successive coin tosses are independent, whereas rain and umbrellas are not ($0.25 \neq 0.30 \cdot 0.35 = 0.105$).

### Expectation and Variance <a id="expectation-and-variance" name="expectation-and-variance"></a>

#### Expectation <a id="expectation" name="expectation"></a>

The *expectation* (or *mean*) of a discrete random variable $X$ is its probability-weighted average:

$$\mathbb{E}[X] = \sum_x x \\, P(X = x),$$

and for any function $f$, $\mathbb{E}[f(X)] = \sum_x f(x)\\,P(X = x)$. For an investment returning $0\times$ with probability $0.5$, $2\times$ with probability $0.4$, and $10\times$ with probability $0.1$, $\mathbb{E}[X] = 0.5(0) + 0.4(2) + 0.1(10) = 1.8$. For a coin-toss indicator $X = \mathbf{1}(\textrm{heads}) \in \\{0, 1\\}$, $\mathbb{E}[X] = 1\cdot p + 0\cdot(1-p) = p$.

Expectation is always *linear*: $\mathbb{E}[aX + bY] = a\\,\mathbb{E}[X] + b\\,\mathbb{E}[Y]$ holds whether or not $X$ and $Y$ are independent. Consequently, the sample frequency $\hat{p} = \frac{1}{n}\sum_{i=1}^n X_i$ satisfies $\mathbb{E}[\hat{p}] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$, making $\hat{p}$ an *unbiased* estimator of $p$.

#### Variance and Sums of Independent Variables <a id="variance-and-sums-of-independent-variables" name="variance-and-sums-of-independent-variables"></a>

To measure spread around $\mu = \mathbb{E}[X]$, the *variance* averages the squared deviations, and the *standard deviation* $\sigma = \sqrt{\textrm{Var}(X)}$ restores the original units:

$$\textrm{Var}(X) = \mathbb{E}\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - \mu^2, \qquad \textrm{Var}(aX + b) = a^2\\,\textrm{Var}(X).$$

For our investment, $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$, so $\textrm{Var}(X) = 11.6 - 1.8^2 = 8.36$ ($\sigma \approx 2.9$). For a single coin-toss indicator $X \in \\{0, 1\\}$, $X^2 = X$, so $\textrm{Var}(X) = p - p^2 = p(1 - p)$, which reaches its maximum $1/4$ at $p = 0.5$. When estimating variance from $n$ observations around their sample mean as in [Section 1.2](06_chapter_preliminaries-01-data-manipulation.md#sec_pandas), dividing by $n - 1$ (*Bessel's correction*) compensates for the slight downward bias of dividing by $n$.

For a sum of two random variables, expanding $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ gives

$$
\begin{aligned}
\textrm{Var}(X + Y) &= \textrm{Var}(X) + \textrm{Var}(Y) + 2\\,\textrm{Cov}(X, Y), \\
\textrm{Cov}(X, Y) &= \mathbb{E}\left[(X - \mu_X)(Y - \mu_Y)\right],
\end{aligned}
$$

where the *covariance* $\textrm{Cov}(X, Y)$ and dimensionless *correlation* $\rho = \textrm{Cov}(X, Y)/(\sigma_X\sigma_Y) \in [-1, 1]$ measure linear co-movement ([Figure: Samples of three pairs of random variables, with positive, near-zero…](#fig_prob_covariance)). More generally, for a random vector $\mathbf{x} \in \mathbb{R}^d$ with mean $\boldsymbol{\mu} = \mathbb{E}[\mathbf{x}]$, collecting all pairwise covariances $\Sigma_{ij} = \textrm{Cov}(x_i, x_j)$ forms the symmetric $d \times d$ *covariance matrix* $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{x}-\boldsymbol{\mu})(\mathbf{x}-\boldsymbol{\mu})^\top]$, and any linear combination $\mathbf{v}^\top\mathbf{x}$ has variance $\textrm{Var}(\mathbf{v}^\top\mathbf{x}) = \mathbf{v}^\top\boldsymbol{\Sigma}\mathbf{v}$.

![Samples of three pairs of random variables, with positive, near-zero, and negative covariance.](img/probability-covariance.svg)

<a id="fig_prob_covariance" name="fig_prob_covariance"></a>

When $X$ and $Y$ are *independent*, their expectation factorizes so $\textrm{Cov}(X, Y) = \mathbb{E}[X - \mu_X]\mathbb{E}[Y - \mu_Y] = 0$, and **variances of independent variables add**:

$$\textrm{Var}(X + Y) = \textrm{Var}(X) + \textrm{Var}(Y).$$

Zero covariance does not, however, imply independence: if $X$ takes $-1, 0, +1$ with equal probability and $Y = X^2$, then $Y$ is completely determined by $X$, yet by symmetry $\mathbb{E}[X] = 0$ and $\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$, giving $\textrm{Cov}(X, Y) = 0$.

### Estimation Error <a id="estimation-error" name="estimation-error"></a>

#### The Standard Error of a Frequency <a id="the-standard-error-of-a-frequency" name="the-standard-error-of-a-frequency"></a>

Because $n$ independent coin tosses each have variance $p(1 - p)$, their sum has variance $np(1 - p)$, and dividing by $n$ scales the variance by $1/n^2$:

$$\textrm{Var}(\hat{p}) = \frac{p(1-p)}{n}.$$

<p align="right">(1.6.1)</p>

<a id="eq_prob_var_phat" name="eq_prob_var_phat"></a>

Taking the square root gives the *standard error* of $\hat{p}$: $\sqrt{p(1-p)/n}$, which for a fair coin ($p = 0.5$) is $0.5/\sqrt{n}$ ($0.05$ at $n = 100$; $0.005$ at $n = 10{,}000$). Because of the $1/\sqrt{n}$ rate, halving the error requires $4\times$ the data. More generally, the average of any $n$ independent draws with variance $\sigma^2$ has standard error $\sigma/\sqrt{n}$. Simulating $1000$ repetitions at each $n \in \\{10, 100, 1000, 10000\\}$ confirms the $0.5/\sqrt{n}$ line of slope $-1/2$:

<a id="probability-a-simple-example-tossing-coins-6" name="probability-a-simple-example-tossing-coins-6"></a>

```python
ns = [10, 100, 1000, 10000]
stds = [float((torch.rand(1000, n) < 0.5).to(torch.float32)
              .mean(dim=1).std()) for n in ns]
d2l.plot(ns, [stds, [0.5 / n ** 0.5 for n in ns]], 'tosses n',
         'std of frequency', legend=['simulation', r'$0.5/\sqrt{n}$'],
         xscale='log', yscale='log', fmts=('o', '-'))
```

#### Testing for Bias and Uncertainty <a id="testing-for-bias-and-uncertainty" name="testing-for-bias-and-uncertainty"></a>

We can now answer our coin question. In $100$ tosses, $\hat{p} = 0.56$ is $0.06 / 0.05 = 1.2$ standard errors from $0.5$; in $10{,}000$ tosses, the same frequency $\hat{p} = 0.56$ ($5{,}600$ heads) is $0.06 / 0.005 = 12$ standard errors away. Simulating $1000$ fair-coin experiments shows how often a fair coin strays at least that far (estimating the *p-value*):

<a id="probability-is-the-coin-biased" name="probability-is-the-coin-biased"></a>

```python
def fraction_as_far(heads, n, num_experiments=1000):
    """Fraction of fair-coin experiments at least as far from n/2 as heads."""
    counts = (torch.rand(num_experiments, n) < 0.5).sum(dim=1)
    far = (counts - n / 2).abs() >= abs(heads - n / 2)
    return far.to(torch.float32).mean()

fraction_as_far(56, 100), fraction_as_far(5600, 10000)
```

Roughly a quarter of fair 100-toss runs deviate by $6$ or more heads, so $56/100$ is no evidence of bias, whereas zero out of $1000$ fair 10,000-toss runs come anywhere near $5{,}600$. Two general theorems quantify these tail probabilities: *Chebyshev's inequality* ([Section 36.1](33_chapter_mdl-probability-statistics-01-random-variables.md#sec_mdl-random_variables)) guarantees $P(|X - \mu| \geq k\sigma) \leq 1/k^2$ for any distribution with finite variance, while the *central limit theorem* ([Section 36.3](33_chapter_mdl-probability-statistics-03-distributions.md#sec_mdl-distributions)) shows that averages of independent draws approach a Gaussian bell curve, landing within $2$ standard errors about $95\\%$ of the time. The same arithmetic governs model evaluation: a classifier with true accuracy $0.9$ has standard error $\sqrt{0.9 \cdot 0.1 / 256} \approx 0.019$ on a single $256$-image minibatch (so $\pm 2\\%$ swings are ordinary noise), versus $0.003$ across a $10{,}000$-image test set.

Notice finally that collecting more data shrinks *epistemic uncertainty* (uncertainty about the model parameter $p$, decaying as $1/\sqrt{n}$), but never reduces *aleatoric uncertainty* (the intrinsic 50/50 randomness of the next coin toss itself, or an inherently ambiguous image) (Der-Kiureghian & Ditlevsen, 2009).

### Conditional Probability <a id="conditional-probability" name="conditional-probability"></a>

#### Conditioning, Bayes' Theorem, and Conditional Independence <a id="conditioning-bayes-theorem-and-conditional-independence" name="conditioning-bayes-theorem-and-conditional-independence"></a>

Restricting attention to outcomes where $X = x$ ($P(X = x) \gt  0$) and renormalizing defines the *conditional probability* of $Y = y$ given $X = x$:

$$P(Y = y \mid X = x) = \frac{P(X = x, Y = y)}{P(X = x)} \quad \Longrightarrow \quad P(X, Y) = P(Y \mid X) P(X).$$

In our weather table, conditioning on rain rescales the rain row $(0.25, 0.05)$ by $0.30$ to give $P(\textrm{umbrella} \mid \textrm{rain}) = 0.25/0.30 \approx 0.83$ (versus $0.35$ unconditionally). Writing the joint probability in both orders, $P(X, Y) = P(Y \mid X)P(X) = P(X \mid Y)P(Y)$, and dividing by $P(Y) = \sum_x P(Y \mid X = x)P(X = x)$ yields *Bayes' theorem* (Bayes, 1763):

$$P(X \mid Y) = \frac{P(Y \mid X) P(X)}{P(Y)}.$$

For a hypothesis $H$ and observed data $D$, Bayes' theorem updates the *prior* $P(H)$ via the *likelihood* $P(D \mid H)$ and evidence $P(D)$ to produce the *posterior* $P(H \mid D) \propto P(D \mid H)P(H)$.

Two variables $X$ and $Y$ are *conditionally independent* given $Z$ ($X \perp Y \mid Z$) if $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$. Conditioning can either remove or introduce dependence ([Figure: Conditioning changes dependence](#fig_prob_explaining_away)): observing a *common cause* $Z$ (such as a child's age) removes the correlation between shoe size and reading level, and observing the present state $Y$ in a *Markov chain* $X \to Y \to Z$ renders past $X$ and future $Z$ independent; conversely, conditioning on a *common effect* $Z$ (*explaining away*) couples two independent causes, as when learning that a hospitalized patient has a broken bone lowers the probability they were admitted for lung cancer.

![Conditioning changes dependence. A common cause $Z$ makes $X$ and $Y$ dependent, and observing $Z$ removes the dependence. In a chain, $X$ and $Z$ are independent given $Y$. A common effect $Z$ makes its independent causes dependent once $Z$ is observed.](img/probability-explaining-away.svg)

<a id="fig_prob_explaining_away" name="fig_prob_explaining_away"></a>

#### Example: Diagnostic Testing <a id="subsec_probability_hiv_app" name="subsec_probability_hiv_app"></a>

Suppose a patient takes an HIV screening test $D_1 \in \\{0, 1\\}$ with true HIV status $H \in \\{0, 1\\}$. The test has $100\\%$ sensitivity and a $1\\%$ false-positive rate:

| $P(D_1 \mid H)$ | $H=1$ (HIV) | $H=0$ (healthy) |
|:--|--:|--:|
| test positive, $D_1 = 1$ | 1.00 | 0.01 |
| test negative, $D_1 = 0$ | 0.00 | 0.99 |

If the population prevalence is $P(H = 1) = 0.0015$ ($P(H = 0) = 0.9985$) and the patient tests positive ($D_1 = 1$), marginalizing gives $P(D_1 = 1) = 0.01(0.9985) + 1(0.0015) = 0.011485$, and Bayes' theorem gives

$$P(H = 1 \mid D_1 = 1) = \frac{P(D_1=1 \mid H=1) P(H=1)}{P(D_1=1)} = \frac{0.0015}{0.011485} = 0.1306.$$

Out of $10{,}000$ people ([Figure: The HIV test applied to 10,000 people](#fig_prob_natural_freq)), all $15$ infected people test positive, but so do $1\\%$ of the $9{,}985$ healthy people ($\approx 100$ false alarms), leaving only $15 / 115 \approx 13\\%$ of positive tests truly infected.

![The HIV test applied to 10,000 people. The 15 infected people test positive, and so do about 100 of the 9,985 healthy people, so only 15 of about 115 positive results are correct.](img/probability-natural-frequencies.svg)

<a id="fig_prob_natural_freq" name="fig_prob_natural_freq"></a>

Now suppose a follow-up test $D_2$ (with $P(D_2 = 1 \mid H = 1) = 0.98$ and false-positive rate $P(D_2 = 1 \mid H = 0) = 0.03$) also comes back positive. Assuming $D_1$ and $D_2$ are conditionally independent given $H$, the joint false-positive rate drops to $0.01 \cdot 0.03 = 0.0003$ while sensitivity is $1 \cdot 0.98 = 0.98$. Marginalizing gives $P(D_1 = 1, D_2 = 1) = 0.0003(0.9985) + 0.98(0.0015) = 0.00176955$, and Bayes' theorem raises the posterior probability of infection ([Figure: The probability that the patient has HIV: the prior, after one…](#fig_prob_update)) to

$$P(H = 1 \mid D_1 = 1, D_2 = 1) = \frac{0.98 \cdot 0.0015}{0.00176955} = 0.8307.$$

Simulating two million virtual patients yields an empirical fraction around $0.82\text{--}0.83$, within two $\pm 0.006$ standard errors ($\sqrt{0.83 \cdot 0.17 / 3500}$) of the exact value $0.8307$ across the $\approx 3{,}500$ double-positive patients:

![The probability that the patient has HIV: the prior, after one positive test, and after two conditionally independent positive tests.](img/probability-bayes-update.svg)

<a id="fig_prob_update" name="fig_prob_update"></a>

<a id="probability-worked-example-hiv-testing-1" name="probability-worked-example-hiv-testing-1"></a>

```python
n = 2000000
H = torch.rand(n) < 0.0015
D1 = torch.rand(n) < torch.where(H, 1.00, 0.01)
D2 = torch.rand(n) < torch.where(H, 0.98, 0.03)
H[D1 & D2].to(torch.float32).mean()  # Exact value: 0.8307
```

### Summary <a id="summary-6" name="summary-6"></a>

Probability reasons forward from a model to the likelihood of outcomes, whereas statistics reasons backward from observed data to infer properties of the underlying process. Built on Kolmogorov's three axioms, joint distributions $P(X, Y)$ marginalize by summing out variables and factorize as $P(X)P(Y)$ when variables are independent. Expectation $\mathbb{E}[X]$ is always linear, while variance $\textrm{Var}(X) = \mathbb{E}[(X-\mu)^2]$ adds across independent variables, giving the average of $n$ independent draws standard error $\sigma/\sqrt{n}$: measuring deviations in standard errors shows why $56/100$ heads ($1.2$ standard errors) is routine chance whereas $5{,}600/10{,}000$ ($12$ standard errors) is decisive, and why collecting more data shrinks *epistemic* uncertainty as $1/\sqrt{n}$ while leaving *aleatoric* uncertainty unchanged. Finally, Bayes' theorem $P(H \mid D) = P(D \mid H)P(H)/P(D)$ updates prior beliefs in light of evidence, explaining why a single positive test for a rare condition ($0.15\\%$ prevalence, $1\\%$ false-positive rate) yields only a $13.1\\%$ posterior until a second conditionally independent test raises it to $83.1\\%$.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **Portfolio return and risk.** Assume that you manage a portfolio of
   $n$ stocks whose returns $\mathbf{s} \in \mathbb{R}^n$ are random with
   mean $\boldsymbol{\mu} = \mathbb{E}[\mathbf{s}]$ and covariance matrix
   $\boldsymbol{\Sigma}$. You invest a fraction $\alpha_i \geq 0$ of your
   capital in stock $i$, with $\sum_i \alpha_i = 1$.
    1. Compute the expected return and the variance of the return of the
       portfolio $\boldsymbol{\alpha}$.
    1. Assume that every stock has variance $\sigma^2$ and that every pair
       of distinct stocks has correlation $\rho \geq 0$. Compute the
       variance of the equally weighted portfolio $\alpha_i = 1/n$ and its
       limit as $n \to \infty$. Compare the case $\rho = 0$
       with [Eq. 1.6.1](#eq_prob_var_phat).
    1. (Optional.) Formulate an optimization problem that maximizes the
       expected return while constraining the variance to an upper bound.
       This is the
       [Markowitz portfolio](https://en.wikipedia.org/wiki/Markowitz_model)
       problem (Markowitz, 1952). Methods for constrained problems of
       this kind are developed
       in [Section 35.6](32_chapter_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality).

1. [code] **Chebyshev for the coin-toss estimator.**
   [Eq. 1.6.1](#eq_prob_var_phat) gives the variance of the frequency $\hat{p}$
   of heads after $n$ tosses.
    1. For a fair coin and $n = 100$, use Chebyshev's inequality to bound
       $P(|\hat{p} - p| \geq 0.1)$.
    1. Estimate the same probability by simulating 10,000 repetitions of
       100 tosses, compare it with the bound, and account for the gap.
    1. Determine how many tosses Chebyshev's inequality requires to
       guarantee $P(|\hat{p} - p| \geq 0.01) \leq 0.05$ for a fair coin,
       and compare with the $n$ at which the standard error
       $\sqrt{p(1-p)/n}$ itself equals $0.01$.

1. **Comparing two classifiers.** ● Two classifiers are evaluated on the same
   test set of $n = 10{,}000$ images. Classifier A labels 9,050 images
   correctly and classifier B labels 9,000 correctly. Treat the test images
   as independent draws.
    1. Compute the standard error of each accuracy.
    1. Assume that the two accuracies are independent and compute the
       standard error of their difference. Is the difference of $0.005$
       large compared with the noise?
    1. The two accuracies are measured on the same images, so they are not
       independent. Suppose that the classifiers disagree on 300 images,
       A being correct on 175 of them and B on 125. For image $i$, let
       $Z_i = 1$ if only A is correct, $Z_i = -1$ if only B is correct, and
       $Z_i = 0$ otherwise, so that the difference in accuracy is the average
       of the $Z_i$. Compute the standard error of this average and compare
       it with your answer to the previous part.
    1. Use $\textrm{Var}(X - Y) = \textrm{Var}(X) + \textrm{Var}(Y) - 2\\,\textrm{Cov}(X, Y)$
       to explain the difference. What sign does the covariance between the
       two classifiers' correctness on an image have, and why?

1. **Factorizing a chain.** Let $X$, $Y$, and $Z$ be random variables such
   that $Z$ is conditionally independent of $X$ given $Y$, as in the chain
   of [Figure: Conditioning changes dependence](#fig_prob_explaining_away).
    1. Write the joint probability $P(X, Y, Z)$ as a product of factors that
       each involve at most two of the variables.
    1. Generalize to a sequence $X_1, \ldots, X_T$ in which each $X_t$
       depends on the earlier variables only through $X_{t-1}$. How many
       numbers specify the joint distribution if every $X_t$ takes $k$
       values, compared with an arbitrary joint distribution of $T$ such
       variables?

1. **Conditioning on a common effect.** Toss two independent fair coins, and
   let $X, Y \in \\{0, 1\\}$ indicate heads on each. Let $Z = \max(X, Y)$
   indicate that at least one coin came up heads. Compute $P(X = 1)$,
   $P(X = 1 \mid Z = 1)$, and $P(X = 1 \mid Z = 1, Y = 1)$. Use these values
   to decide whether $X$ and $Y$ are conditionally independent given
   $Z = 1$, and relate the change from the second value to the third
   to [Figure: Conditioning changes dependence](#fig_prob_explaining_away).

1. **A second, correlated test.** ● Revisit
   [Example: Diagnostic Testing](#subsec_probability_hiv_app) with two new tests whose outcomes
   are conditionally independent for patients with HIV but not for
   healthy patients. Either test on its own has a false positive rate of
   10% and a false negative rate of 1%:

   $$P(D_i = 1 \mid H = 0) = 0.1, \quad P(D_i = 0 \mid H = 1) = 0.01 \quad \textrm{for } i = 1, 2.$$

   For $H = 1$, the joint distribution factorizes as
   $P(D_1, D_2 \mid H = 1) = P(D_1 \mid H = 1)\\, P(D_2 \mid H = 1)$. For
   $H = 0$, the outcomes are coupled through
   $P(D_1 = D_2 = 1 \mid H = 0) = 0.02$. The baseline probability is
   $P(H = 1) = 0.0015$ as before.
    1. Work out the joint probability table for $D_1$ and $D_2$ given
       $H = 0$.
    1. Derive the probability that the patient has HIV after the first
       test returns positive, before the second test is run.
    1. Derive the probability that the patient has HIV after both tests
       return positive.
    1. Repeat the previous calculation for tests that are conditionally
       independent given $H = 0$ as well, and explain why the two
       posteriors differ.

1. **A defense lawyer's statistics.** A suspect had a documented history of
   abusing his now-murdered wife. His lawyer argues that, statistically,
   only one in a thousand wife-abusers goes on to murder his wife, so the
   history of abuse is weak evidence and the jury should acquit. Write
   $M$ for "the suspect murdered his wife," $K$ for "his wife was killed,"
   and $B$ for "he had a history of abusing her."
    1. Express the lawyer's one-in-a-thousand figure and the posterior
       probability of guilt in these terms, and identify which probability
       the lawyer has confused with which.
    1. Assume that, over the time span the lawyer's statistic refers to, an
       abused wife is murdered by someone other than her husband with
       probability $10^{-5}$. Compute the posterior probability of guilt and
       compare it with the lawyer's figure.

    *Adapted from MIT 18.05,
    [problem set 7](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset07_sol.pdf),
    Problem 4.*

[Discussions](https://d2l.discourse.group/t/37)
