# Optimization Algorithms — Part 1 of 3

Part 1 of 3 of [Optimization Algorithms](15_chapter_optimization.md).

## Landscapes and Gradient Descent <a id="sec_gd" name="sec_gd"></a>

Underneath their differences in momentum, adaptive preconditioning, or learning-rate schedules, all standard deep learning optimizers iterate the same fundamental operation: evaluate the gradient of the loss and step in the opposite direction. Why does that step make rapid progress on some objective functions and crawl on others, and why does increasing the learning rate beyond a threshold cause sudden divergence?

A network with $d$ parameters defines an empirical risk $f: \mathbb{R}^d \to \mathbb{R}$ over a $d$-dimensional parameter vector $\mathbf{x}$. While generalization ultimately depends on the expected risk on unseen data ([Training Error and Generalization Error](07_chapter_linear-regression-02-generalization.md#subsec_empirical-risk-and-risk)), the primary task of an optimization algorithm is to reduce the empirical objective $f(\mathbf{x})$ as quickly and reliably as possible. Traditional accounts of non-convex optimization often emphasize the danger of getting trapped in poor local minima. In high-dimensional neural networks, however, two other geometric features dominate training dynamics: **ill-conditioning** (large disparities in curvature across different directions) and **saddle points**.

In this section, we first analyze gradient descent on an ill-conditioned two-dimensional quadratic valley to establish the exact relationship between curvature, the maximum stable learning rate, and the iteration count. We then examine critical points, saddle points, and plateaus in high-dimensional loss landscapes, prove the general descent guarantee for smooth functions, show how the learning rate selects among local minima by their sharpness (leading to the *edge of stability* in neural network training), and introduce *preconditioning* as a remedy for ill-conditioning.

<a id="gd-one-dimensional-gradient-descent-1" name="gd-one-dimensional-gradient-descent-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Optimization Landscapes and the Condition Number <a id="sec_optimization-intro" name="sec_optimization-intro"></a>

To isolate the effect of uneven curvature, consider the two-dimensional quadratic objective

$$f(\mathbf{x}) = 0.1 x\_1^2 + 2 x\_2^2,$$

<p align="right">(9.1.1)</p>

<a id="eq_opt-intro-valley" name="eq_opt-intro-valley"></a>

whose unique minimum lies at the origin. The second derivative (curvature) is $\lambda\_1 = 0.2$ along the flat axis $x\_1$ and $\lambda\_2 = 4$ along the steep axis $x\_2$, producing elongated elliptical level sets that form a narrow valley.

Gradient descent with learning rate $\eta \gt  0$ updates the iterate via $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$. Because $\nabla f(\mathbf{x}) = (0.2 x\_1, 4 x\_2)$, the two coordinates decouple and evolve multiplicatively on each step:

$$
\begin{aligned}
x\_1 &\leftarrow (1 - 0.2\eta)\\, x\_1, \\
x\_2 &\leftarrow (1 - 4\eta)\\, x\_2.
\end{aligned}
$$

Each coordinate places a competing constraint on $\eta$:

* **Stability ceiling (steep direction):** The steep coordinate $x\_2$ contracts if and only if $|1 - 4\eta| \lt  1$, which imposes the hard stability ceiling $\eta \lt  0.5$.
* **Convergence pace (flat direction):** For any stable step size $\eta \lt  0.5$, the flat contraction factor satisfies $1 - 0.2\eta \gt  0.9$, meaning that each step removes less than $10\\%$ of the remaining error along $x\_1$.

We save the valley objective `f_valley`, its gradient `valley_grad`, a two-dimensional trajectory runner `train_2d` starting from $(-5, -2)$, and the plain gradient descent step `gd_2d` in `d2l` so that subsequent sections can benchmark every optimizer on the exact same surface.

<a id="gd-multivariate-gradient-descent-4" name="gd-multivariate-gradient-descent-4"></a>

```python
VALLEY_CURVATURES = (0.2, 4.0)  #@save
h1, h2 = VALLEY_CURVATURES  # Curvatures of the valley along x1 and x2

def f_valley(x1, x2):  #@save
    """The ill-conditioned quadratic valley h1/2 x1^2 + h2/2 x2^2, with
    (h1, h2) = VALLEY_CURVATURES."""
    h1, h2 = VALLEY_CURVATURES
    return h1 / 2 * x1 ** 2 + h2 / 2 * x2 ** 2

def valley_grad(x1, x2):  #@save
    """Gradient of f_valley."""
    h1, h2 = VALLEY_CURVATURES
    return h1 * x1, h2 * x2

def train_2d(trainer, f_grad, steps=20, **hparams):  #@save
    """Run a 2D update rule from (-5, -2) and return the iterates."""
    x1, x2, s1, s2 = -5, -2, 0, 0  # s1, s2: state of stateful optimizers
    results = [(x1, x2)]
    for _ in range(steps):
        x1, x2, s1, s2 = trainer(x1, x2, s1, s2, f_grad, **hparams)
        results.append((x1, x2))
    print(f'step {steps}, x1: {float(x1):f}, x2: {float(x2):f}')
    return results

def gd_2d(x1, x2, s1, s2, f_grad, eta):  #@save
    """One step of gradient descent in 2D; the state stays zero."""
    g1, g2 = f_grad(x1, x2)
    return x1 - eta * g1, x2 - eta * g2, 0, 0
```

At $\eta = 0.45$, just below the stability ceiling, the steep multiplier is $1 - 4(0.45) = -0.8$, so $x\_2$ overshoots the valley floor and flips sign on every step while shrinking by $20\\%$ in magnitude. Meanwhile, the flat multiplier is $1 - 0.2(0.45) = 0.91$, so after $30$ steps from $(-5, -2)$ the flat coordinate still remains near $-5 \times 0.91^{30} \approx -0.3$.

<a id="optimization-intro-an-ill-conditioned-valley" name="optimization-intro-an-ill-conditioned-valley"></a>

```python
h = np.array([0.2, 4.0])  # Curvatures h1, h2 along x1 and x2

def gd_valley(eta, steps, x0=(-5.0, -2.0)):
    """Gradient descent on the valley; returns all iterates."""
    xs = [np.array(x0)]
    for _ in range(steps):
        xs.append(xs[-1] - eta * h * xs[-1])  # The gradient is h * x
    return np.stack(xs)

xs = gd_valley(0.45, steps=30)
d2l.plot(np.arange(31), [xs[:, 0], xs[:, 1]], 'step', 'coordinate',
         legend=['$x_1$', '$x_2$'])
```

Sweeping $\eta$ across $(0, 0.5]$ shows how the overall convergence time (measured by the number of steps required to bring both coordinates within $1\\%$ of their initial distance from the origin) depends on balancing these two factors:

<a id="optimization-intro-an-ill-conditioned-valley-1" name="optimization-intro-an-ill-conditioned-valley-1"></a>

```python
print('  eta   factor x1   factor x2   steps to 1%')
for eta in [0.1, 0.2, 0.3, 0.4, 0.45, 2 / 4.2, 0.49, 0.5]:
    xs = gd_valley(eta, steps=1000)
    done = np.all(np.abs(xs) <= 0.01 * np.abs(xs[0]), axis=1)
    steps = int(np.argmax(done)) if done.any() else 'never'
    print(f'{eta:5.3f}   {1 - 0.2 * eta:9.3f}   {1 - 4 * eta:9.3f}   '
          f'{steps:>11}')
```

The optimal step size equates the magnitudes of the flat and steep multipliers, $1 - 0.2\eta = -(1 - 4\eta)$, yielding $\eta^\star = 2 / 4.2 \approx 0.476$, where both factors have magnitude $0.905$ and convergence to $1\\%$ takes $47$ steps. Notice the sharp asymmetry near the stability threshold: dropping slightly below $\eta^\star$ to $\eta = 0.45$ costs only two extra steps ($49$), whereas pushing slightly above to $\eta = 0.49$ more than doubles the step count ($113$).

This analysis extends immediately to any $d$-dimensional positive-definite quadratic $f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x}$ with symmetric Hessian $\mathbf{H} \succ \mathbf{0}$. Expanding $\mathbf{x} = \sum\_{i=1}^d c\_i \mathbf{v}\_i$ in the orthonormal eigenbasis of $\mathbf{H}$ (where $\mathbf{H}\mathbf{v}\_i = \lambda\_i \mathbf{v}\_i$ and $0 \lt  \lambda\_{\min} = \lambda\_1 \le \cdots \le \lambda\_d = \lambda\_{\max}$) decouples the gradient descent step along each eigenvector:

$$(\mathbf{I} - \eta\mathbf{H}) \sum\_{i=1}^d c\_i \mathbf{v}\_i = \sum\_{i=1}^d (1 - \eta\lambda\_i)\\, c\_i \mathbf{v}\_i.$$

Stability requires $|1 - \eta\lambda\_i| \lt  1$ for all $i$, which is governed by the largest eigenvalue:

$$\eta \lt  \frac{2}{\lambda\_{\max}}.$$

Subject to this ceiling, progress along the flattest eigenvector $\mathbf{v}\_1$ depends only on the **condition number**

$$\kappa = \frac{\lambda\_{\max}}{\lambda\_{\min}}.$$

Rescaling the objective $f$ by a constant $c \gt  0$ multiplies all eigenvalues by $c$ and divides the stable learning rate by $c$, leaving the trajectory invariant; the dimensionless ratio $\kappa$ captures the intrinsic geometric difficulty of the surface. Balancing the extreme contraction factors $1 - \eta\lambda\_{\min} = -(1 - \eta\lambda\_{\max})$ gives the optimal constant learning rate $\eta^\star = 2 / (\lambda\_{\min} + \lambda\_{\max})$ and worst-case per-step contraction factor $(\kappa - 1)/(\kappa + 1) \approx 1 - 2/\kappa$ ([The Quadratic Model and the Condition Number](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-quadratic-model)). Reducing the error by a factor $\epsilon$ therefore requires

$$t \approx \frac{\kappa}{2} \log \frac{1}{\epsilon}$$

steps. On our valley ($\kappa = 4 / 0.2 = 20$, $\epsilon = 0.01$), this formula predicts $10 \log 100 \approx 46$ steps, matching the $47$ steps observed above. Because $t$ scales linearly with $\kappa$, no scalar learning rate can overcome ill-conditioning; accelerating convergence requires changing the update direction itself.

### Critical Points, Saddle Points, and Plateaus <a id="subsec_opt-intro-saddles" name="subsec_opt-intro-saddles"></a>

Unlike a convex quadratic bowl, a neural network loss surface is non-convex and possesses many **critical points** where $\nabla f(\mathbf{x}) = \mathbf{0}$, as well as **plateaus** where $\\|\nabla f(\mathbf{x})\\|$ is vanishingly small. At any critical point of a twice-differentiable function $f: \mathbb{R}^d \to \mathbb{R}$, the eigenvalues of the Hessian $\mathbf{H} = \nabla^2 f(\mathbf{x})$ classify the local geometry:

* **Local minimum:** all $d$ eigenvalues are strictly positive ($\mathbf{H} \succ \mathbf{0}$).
* **Local maximum:** all $d$ eigenvalues are strictly negative ($\mathbf{H} \prec \mathbf{0}$).
* **Saddle point:** $\mathbf{H}$ has both positive and negative eigenvalues, curving upward along some eigenvectors and downward along others, as illustrated by $f(x, y) = x^2 - y^2$ at the origin (Figure: The saddle surface $z=x^2-y^2$ has a minimum along $x$ and a maximum…).
* **Degenerate critical point:** $\mathbf{H}$ has zero eigenvalues and no eigenvalues of opposite sign, so higher-order derivatives determine whether the point is an extremum (like $x^4$) or an inflection point (like $x^3$).

![The saddle surface $z=x^2-y^2$ has a minimum along $x$ and a maximum along $y$ (left), as shown in the two cross-sections through the origin (right).](img/mdl-opt-saddle.svg)

<a id="fig_mdl-opt-saddle" name="fig_mdl-opt-saddle"></a>

In high dimensions, saddle points vastly outnumber local minima. For a critical point to be a local minimum, every one of the $d$ Hessian eigenvalues must be positive; under a simple random-sign heuristic, all $d$ eigenvalues are positive with probability $2^{-d}$ (and random matrix theory confirms that symmetric random matrices have eigenvalues split evenly around zero until the baseline loss is very low; see Exercise [Eigenvalues of symmetric random matrices](#ex_optimization-intro-eigenvalues-symmetric-random-matrices)). Empirical Hessian measurements on neural networks confirm that critical points at high loss are overwhelmingly saddle points with many negative eigenvalues, while the fraction of negative eigenvalues drops toward zero only at low loss values (Dauphin et al., 2014).

Crucially, **strict saddle points** (critical points with at least one negative eigenvalue $\lambda \lt  0$) do not trap gradient descent. Along a downward-curving eigenvector with curvature $-\mu \lt  0$, each gradient step amplifies the displacement by $(1 + \eta\mu) \gt  1$. The stable manifold of initializations that converge into a strict saddle has measure zero, so gradient descent from a random initialization escapes with probability one (Lee et al., 2016). Starting at distance $\delta$ from the ridge, reaching distance $1$ along the unstable direction takes $\log(1/\delta)/\log(1 + \eta\mu) \approx \log(1/\delta)/(\eta\mu)$ steps—logarithmic in $\delta$, though inversely proportional to the negative curvature $\mu$. Moreover, minibatch gradient noise actively kicks iterates off the ridge even when $\delta = 0$ (Exercise [Saddle escape time](#ex_optimization-intro-saddle-escape-time)).

![Minimizing $f(x)=\tanh x$ from $x=4$ stalls on an activation plateau where $f'(4) \approx 0.0013$ despite the absence of any critical point.](img/mdl-opt-tanh-flat.svg)

<a id="fig_mdl-opt-tanh-flat" name="fig_mdl-opt-tanh-flat"></a>

By contrast, **plateaus** arise without any critical point when activation derivatives saturate, as in $f(x) = \tanh(x)$ at $x = 4$ (Figure: Minimizing $f(x)=\tanh x$ from $x=4$ stalls on an activation plateau…), where $f'(4) = 1 - \tanh^2(4) \approx 0.0013$ causes gradient descent with $\eta = 1$ to spend $370$ steps creeping from $x = 4$ to $x = 2$. In deep networks, such vanishing gradients ([Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability)) are eliminated primarily by architectural design: non-saturating activations ([Activation Functions](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_activation-functions)), normalization layers ([Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm)), and residual connections ([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)), leaving ill-conditioning as the central challenge for the optimizer.

Even though a neural network loss is globally non-convex (for instance, permuting the $d$ hidden units of a layer yields $d!$ distinct parameter vectors with identical loss whose average collapses to a single-unit network of higher loss; Exercise [Permutation-symmetric minima and non-convexity](#ex_optimization-intro-permutation-symmetric-minima)), its local geometry around any iterate is governed by its Hessian spectrum. Empirical spectra of deep networks exhibit a massive bulk of eigenvalues near zero alongside a few large positive outlier eigenvalues (Ghorbani et al., 2019). The largest eigenvalue, called the **sharpness** $\lambda\_{\max}$, caps the stable learning rate, while the flat bulk progresses at rate $\eta\lambda\_i \ll 1$, reproducing the narrow-valley bottleneck in high dimensions.

### The Descent Guarantee and Stability of Minima <a id="subsec_gd-local-minima" name="subsec_gd-local-minima"></a>

On a non-quadratic objective, curvature varies from point to point. Why does the $2/\lambda\_{\max}$ rule still govern step-size stability?

By a first-order Taylor expansion $f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x})$ and the Cauchy–Schwarz inequality, the negative gradient $-\nabla f(\mathbf{x})$ is the direction of steepest local descent. To guarantee that a finite step $\mathbf{x} - \eta \nabla f(\mathbf{x})$ actually decreases $f$, suppose $f$ is **$L$-smooth**, meaning its gradient is $L$-Lipschitz continuous (in one variable, $|f'(y) - f'(x)| \le L|y - x|$, or $|f''(x)| \le L$). Integrating the slope difference along a step $\epsilon$ bounds $f$ above by a touching parabola of curvature $L$:

$$
\begin{aligned}
f(x + \epsilon) - f(x) - \epsilon f'(x) &= \int\_0^\epsilon \big(f'(x + s) - f'(x)\big)\\, ds \\
&\leq \int\_0^\epsilon L s \\, ds = \frac{L}{2} \epsilon^2.
\end{aligned}
$$

Substituting the gradient step $\epsilon = -\eta f'(x)$ (or $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$ in $d$ dimensions, where $\\|\nabla^2 f(\mathbf{x})\\|\_2 \le L$; [Descent Directions and Smoothness](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-gd-smoothness)) yields the **descent lemma**:

$$f(\mathbf{x} - \eta \nabla f(\mathbf{x})) \leq f(\mathbf{x}) - \eta \Big(1 - \frac{\eta L}{2}\Big) \\|\nabla f(\mathbf{x})\\|^2.$$

<p align="right">(9.1.2)</p>

<a id="gd-guarantee" name="gd-guarantee"></a>

Whenever $0 \lt  \eta \lt  2/L$, every gradient step strictly decreases $f$ at any non-critical point, with the largest guaranteed single-step decrease $\\|\nabla f(\mathbf{x})\\|^2 / (2L)$ occurring at $\eta = 1/L$.

Now invert this perspective: fix the learning rate $\eta$ on a loss surface with multiple local minima of different curvatures. Near any local minimum $x^\star$ with curvature $\lambda = f''(x^\star) \gt  0$, a gradient step multiplies a small displacement $x - x^\star$ by $1 - \eta\lambda$. Consequently:

* If $\lambda \lt  2/\eta$, then $|1 - \eta\lambda| \lt  1$ and the minimum is **linearly stable** (attracting nearby iterates).
* If $\lambda \gt  2/\eta$, then $1 - \eta\lambda \lt  -1$ and the minimum is **unstable** (repelling any iterate that does not land on $x^\star$ exactly).

Thus, the learning rate $\eta$ filters local minima by their **sharpness** rather than their depth: gradient descent can only converge to minima whose sharpness satisfies $\lambda\_{\max} \le 2/\eta$. We can observe this selection directly on $f(x) = x\cos(0.15\pi x)$, which has a deep, sharper minimum near $x = 7.27$ ($f'' \approx 1.81$) and a shallower, flatter minimum near $x = -1.83$ ($f'' \approx 0.98$), as summarized in [Table: Local curvature $f''$ and per-step displacement multiplier…](#tab_gd-minima-factors).

Local curvature $f''$ and per-step displacement multiplier $1 - \eta f''$ at the two minima of $f(x) = x \cos(0.15\pi x)$.

<a id="tab_gd-minima-factors" name="tab_gd-minima-factors"></a>

| Minimum | Curvature $f''$ | Multiplier at $\eta = 0.5$ | Multiplier at $\eta = 2$ |
|:--|--:|--:|--:|
| Deep ($x = 7.27$) | $1.81$ | $0.09$ (stable) | $-2.62$ (unstable) |
| Shallow ($x = -1.83$) | $0.98$ | $0.51$ (stable) | $-0.96$ (stable) |

We first define the 1D gradient descent runner `gd` and trajectory plotter `show_trace`:

<a id="gd-one-dimensional-gradient-descent-3" name="gd-one-dimensional-gradient-descent-3"></a>

```python
def gd(eta, f_grad, x=10.0, steps=10):
    """Gradient descent from x; returns all iterates."""
    xs = [x]
    for _ in range(steps):
        x = x - eta * f_grad(x)
        xs.append(float(x))
    return xs

def show_trace(f, *runs, legend=None):
    """Draw the iterates of one or more runs on the graph of f."""
    n = max(abs(x) for xs in runs for x in xs)
    grid = d2l.arange(-n, n, 0.01)
    d2l.plot([grid, *runs], [f(grid), *[[f(x) for x in xs] for xs in runs]],
             '$x$', '$f(x)$', legend=legend, fmts=['-', '-o', '-s'])
```

Next we define $f(x) = x\cos(0.15\pi x)$ along with its first derivative `f_cos_grad` and second derivative `f_cos_hess`:

<a id="gd-local-minima-1" name="gd-local-minima-1"></a>

```python
c = d2l.tensor(0.15 * np.pi)

def f_cos(x):  # Objective function
    return x * d2l.cos(c * x)

def f_cos_grad(x):  # Its derivative
    return d2l.cos(c * x) - c * x * d2l.sin(c * x)

def f_cos_hess(x):  # Its second derivative
    return -2 * c * d2l.sin(c * x) - c**2 * x * d2l.cos(c * x)
```

Evaluating `f_cos_hess` at the two local minima and running `gd` from $x = 10$ at $\eta \in \\{0.5, 2\\}$ demonstrates how the stability ceiling $2/\eta$ selects between the deep sharp minimum and the shallow flat minimum:

<a id="gd-local-minima" name="gd-local-minima"></a>

```python
minima = [gd(0.5, f_cos_grad, x=x, steps=50)[-1] for x in (10.0, 0.0)]
print(', '.join(f"f''({x:.2f}) = {float(f_cos_hess(x)):.2f}" for x in minima))
runs = {eta: gd(eta, f_cos_grad, steps=100) for eta in (0.5, 2)}
for eta, xs in runs.items():
    print(f'eta {eta}, 2/eta = {2/eta:.0f}: x = {xs[10]:.3f} after 10 steps, '
          f'{xs[100]:.3f} after 100')
show_trace(f_cos, *[xs[:11] for xs in runs.values()],
           legend=['$f$', r'$\eta = 0.5$', r'$\eta = 2$'])
```

Starting from $x = 10$, the run with $\eta = 0.5$ ($2/\eta = 4 \gt  1.81$) converges rapidly into the deep minimum at $x = 7.269$. At $\eta = 2$ ($2/\eta = 1 \lt  1.81$), the deep minimum is unstable ($1 - \eta f'' = -2.62$), and the iterate settles instead into the flatter minimum near $x = -1.83$, where $f'' = 0.98 \lt  2/\eta$.

### The Edge of Stability <a id="subsec_gd-edge-of-stability" name="subsec_gd-edge-of-stability"></a>

In neural network training, the relationship between sharpness $\lambda\_{\max}$ and the stability limit $2/\eta$ becomes dynamic. Cohen et al. (2021) demonstrated that under full-batch gradient descent, the Hessian sharpness $\lambda\_{\max}(\nabla^2 f(\mathbf{x}\_t))$ steadily increases as the loss falls (**progressive sharpening**) until it reaches the stability threshold $2/\eta$. Instead of diverging, the sharpness then hovers near $2/\eta$ for the remainder of training while the loss continues to decrease non-monotonically. This operating regime is known as the **edge of stability**.

We can measure this phenomenon directly on a 25-parameter single-hidden-layer $\tanh$ network fitting $16$ points of $y = \sin(3x)$ on $[-2, 2]$. Because $d = 25$, we can compute the exact $25 \times 25$ Hessian and its largest eigenvalue $\lambda\_{\max}$ every $500$ steps across $10$ random initializations for $\eta = 0.4$ ($2/\eta = 5$) and $\eta = 0.25$ ($2/\eta = 8$).

<a id="optimization-intro-the-edge-of-stability-1" name="optimization-intro-the-edge-of-stability-1"></a>

```python
X = torch.linspace(-2, 2, 16)
Y = torch.sin(3 * X)

def mlp_loss(p):  # 8 hidden units: weights, biases, output weights, bias
    W1, b1, W2, b2 = p[:8], p[8:16], p[16:24], p[24]
    return 0.5 * ((torch.tanh(X[:, None] * W1 + b1) @ W2 + b2 - Y) ** 2).mean()

def sharpness(P):  # Largest eigenvalue of the Hessian, for each row of P
    H = torch.func.vmap(torch.func.hessian(mlp_loss))(P)
    return torch.linalg.eigvalsh(H)[:, -1]

def gd_sharpness(eta, P, steps=20000, every=500, last=1000):
    """Full-batch gradient descent from each row of P. Returns the sharpness
    every `every` steps, the final loss, and the fraction of the last `last`
    steps on which the loss rose."""
    grad_and_loss = torch.func.vmap(torch.func.grad_and_value(mlp_loss))
    sharp, losses = [], []
    for k in range(steps + 1):
        if k % every == 0:
            sharp.append(sharpness(P))
        g, loss = grad_and_loss(P)
        losses.append(loss)
        if k < steps:  # The last pass only measures
            P = P - eta * g
    losses = torch.stack(losses[-last - 1:])  # (last + 1, starts)
    return (torch.stack(sharp, 1), losses[-1],
            (losses[1:] > losses[:-1]).float().mean(0))

P0 = 0.5 * torch.randn(10, 25)  # Ten random starts, shared by both runs
```

Running `gd_sharpness` from the ten shared initializations `P0` at $\eta = 0.4$ ($2/\eta = 5$) and $\eta = 0.25$ ($2/\eta = 8$) tabulates the initial and final sharpness, final loss, and fraction of late steps on which the loss rose:

<a id="optimization-intro-the-edge-of-stability-2" name="optimization-intro-the-edge-of-stability-2"></a>

```python
runs = {eta: gd_sharpness(eta, P0) for eta in (0.4, 0.25)}
print('      start      |' + '|'.join(
    f'    eta {eta}, 2/eta = {2 / eta:.0f}     ' for eta in runs))
print('sharpness   loss |' + '|'.join([' sharpness    loss  rising '] * 2))
for i in range(len(P0)):
    print(f'{float(runs[0.4][0][i, 0]):9.2f} {float(mlp_loss(P0[i])):6.3f} |'
          + '|'.join(f' {float(s[i, -1]):9.2f} {float(l[i]):7.1e} '
                     f'{float(r[i]):6.0%} ' for s, l, r in runs.values()))
```

Plotting the sharpness normalized by the stability threshold, $\lambda\_{\max} / (2/\eta)$, over all $20{,}000$ steps shows the sharpness rising toward the edge of stability at $1$ for both learning rates:

<a id="gd-the-edge-of-stability-1" name="gd-the-edge-of-stability-1"></a>

```python
curves = {rf'$\eta = {eta}$': eta / 2 * s for eta, (s, _, _) in runs.items()}
d2l.plot_curves(curves, 'step', r'sharpness$\,/\,(2/\eta)$',
                x=np.arange(0, 20001, 500), reference=1)
```

From the exact same initializations, the normalized sharpness $\lambda\_{\max} / (2/\eta)$ climbs to $1$ and plateaus there: runs with $\eta = 0.4$ arrest at sharpness $\lambda\_{\max} \approx 5.0$, while most runs with $\eta = 0.25$ climb to $\lambda\_{\max} \approx 8.0$. Not every run gets there: at $\eta = 0.25$ a few starts fit the data before the sharpness reaches $8$, stay just below the threshold, and descend with hardly a rising step. For the runs at the threshold $2/\eta$, the loss typically rises on roughly $50\\%$ of steps as the iterate oscillates along the sharpest eigenvector ($1 - \eta\lambda\_{\max} \approx -1$) while continuing to descend along the remaining $24$ flatter directions. Whenever $\lambda\_{\max}$ momentarily exceeds $2/\eta$, the growing oscillation along the sharpest eigenvector couples with the third-order derivatives of the loss to induce a restoring drift toward flatter regions, stabilizing $\lambda\_{\max}$ at $2/\eta$ (Damian et al., 2023). This self-stabilization also explains why gradually ramping up $\eta$ at the start of training (*learning-rate warmup*, [Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler)) steers the network into a region flat enough to tolerate the peak learning rate (Kalra & Barkeshli, 2024).

This experiment used full-batch gradient descent, whereas the rest of the chapter trains with momentum, Adam, and minibatches. The edge of stability survives all three, with a different threshold in each. Heavy-ball momentum with coefficient $\beta$ ([Section 9.4](#sec_momentum)) raises the stability limit from $\eta\lambda\_{\max} \lt  2$ to $\eta\lambda\_{\max} \lt  2(1 + \beta)$, and the sharpness settles at $2(1 + \beta)/\eta$ accordingly (Cohen et al., 2021). Adam ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)) divides every coordinate of the step by its own gradient scale, so the quantity that settles is the sharpness of the Hessian after the same rescaling, the *preconditioned sharpness*. With Adam's usual momentum coefficient $\beta\_1 = 0.9$, its threshold is about $38/\eta$ (Cohen et al., 2022). With minibatch gradients the sharpness stops rising below $2/\eta$, and the smaller the batch, the earlier it stops. In every case a larger learning rate means a lower ceiling on the sharpness, so the warmup argument carries over to the optimizers we use from here on.

### Newton's Method and Preconditioning <a id="subsec_gd-preconditioning" name="subsec_gd-preconditioning"></a>

#### Second-Order Steps and Newton's Method <a id="subsec_gd-newton" name="subsec_gd-newton"></a>

Why does gradient descent struggle on the valley [Eq. 9.1.1](#eq_opt-intro-valley)? At $(-5, -2)$, the negative gradient $(1, 8)$ points almost directly across the steep wall rather than toward the origin $(0, 0)$. The steep coordinate $x\_2$ requires $\eta = 1/4 = 0.25$ to reach the valley floor in one step, whereas the flat coordinate $x\_1$ requires $\eta = 1/0.2 = 5$.

**Newton's method** supplies each direction with the inverse of its own local curvature by minimizing the second-order Taylor approximation around $\mathbf{x}$:

$$f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x}) + \frac{1}{2} \boldsymbol{\epsilon}^\top \mathbf{H} \boldsymbol{\epsilon}.$$

Setting the gradient with respect to $\boldsymbol{\epsilon}$ to zero yields the Newton update:

$$\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1} \nabla f(\mathbf{x}).$$

On any positive-definite quadratic, the second-order expansion is exact and a single Newton step reaches the minimum regardless of the condition number $\kappa$. Near a regular local minimum of a general smooth function, Newton's method achieves *quadratic convergence*, doubling the number of accurate digits on every step ([Section 35.2](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-curvature-methods)).

Despite this rapid local convergence, exact Newton steps are impractical for deep neural networks for three reasons:

1. **Computational cost:** Even when using Hessian–vector products ([Hessian--Vector Products](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-hvp)) to avoid storing the $d \times d$ Hessian ($10^{18}$ entries for $d = 10^9$), solving $\mathbf{H}\boldsymbol{\epsilon} = -\nabla f(\mathbf{x})$ iteratively requires dozens of backpropagation passes per parameter update.
2. **Negative curvature:** Because $\mathbf{H}$ acts symmetrically on all critical points, negative eigenvalues invert the step direction and drive iterates uphill toward saddle points or local maxima unless modified by damping or absolute-spectrum projections ([Newton's Method](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-why-not-newton)).
3. **Sensitivity to minibatch noise:** Inverting noisy curvature estimates near zero amplifies sampling noise catastrophically.

#### Diagonal Preconditioning <a id="diagonal-preconditioning" name="diagonal-preconditioning"></a>

Instead of inverting the full Hessian, practical deep learning optimizers keep the affordable core of second-order methods: rescaling each coordinate (or layer matrix) by an inexpensive estimate of its curvature. In general, any update of the form $\mathbf{x} \leftarrow \mathbf{x} - \eta \mathbf{P}^{-1} \nabla f(\mathbf{x})$ is called **preconditioned gradient descent**, where the **preconditioner** $\mathbf{P}$ reduces the effective condition number of $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$.

The simplest choice is the **diagonal preconditioner** $\mathbf{P} = \mathrm{diag}(\mathbf{H})$, which divides each coordinate of the gradient by its own second derivative:

$$\mathbf{x} \leftarrow \mathbf{x} - \eta \\, \textrm{diag}(\mathbf{H})^{-1} \nabla f(\mathbf{x}).$$

<p align="right">(9.1.3)</p>

<a id="eq_gd-diag-precond" name="eq_gd-diag-precond"></a>

On the axis-aligned valley where $\mathrm{diag}(\mathbf{H}) = (0.2, 4)$, [Eq. 9.1.3](#eq_gd-diag-precond) contracts both coordinates by the identical factor $1 - \eta$ on every step, reducing the effective condition number from $\kappa = 20$ to $1$. At $\eta = 0.5$, both coordinates drop below $1\\%$ of their initial values in just $7$ steps ($0.5^7 \approx 0.0078$) instead of $47$:

<a id="gd-preconditioning" name="gd-preconditioning"></a>

```python
def precond_gd_2d(x1, x2, s1, s2, f_grad, eta):
    g1, g2 = f_grad(x1, x2)
    return x1 - eta * g1 / h1, x2 - eta * g2 / h2, 0, 0  # diag(H) = (h1, h2)

def steps_to_1pct(xs):  # First step with both coordinates within 1% of start
    return next(t for t, (x1, x2) in enumerate(xs)
                if abs(x1) <= 0.01 * 5 and abs(x2) <= 0.01 * 2)

plain = train_2d(gd_2d, valley_grad, steps=100, eta=2 / (h1 + h2))
precond = train_2d(precond_gd_2d, valley_grad, steps=10, eta=0.5)
print(f'steps to 1%: plain at its best rate {steps_to_1pct(plain)}, '
      f'preconditioned {steps_to_1pct(precond)}')
d2l.show_trace_2d(f_valley, precond)
```

In deep networks, we are not given $\mathrm{diag}(\mathbf{H})$ directly, nor are the principal curvature directions aligned with the coordinate axes (rotating the valley by $45^\circ$ makes the diagonal entries of $\mathbf{H}$ equal and renders diagonal preconditioning ineffective; Exercise [Diagonal preconditioning under rotation and Newton's convergence order](#ex_gd-diagonal-preconditioning)). Later sections address both limitations: Adam ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)) estimates per-coordinate scales online from squared gradients, while Momentum ([Section 9.4](#sec_momentum)) and Muon ([Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)) accelerate progress across non-axis-aligned directions. First, however, we examine what happens when exact gradients are replaced by noisy minibatch estimates ([Section 9.2](#sec_sgd)).

### Summary <a id="summary" name="summary"></a>

On a positive-definite quadratic with Hessian eigenvalues $\lambda\_{\min} \le \cdots \le \lambda\_{\max}$, gradient descent is stable if and only if $\eta \lt  2/\lambda\_{\max}$, and reaching relative accuracy $\epsilon$ at the optimal constant step size $\eta^\star = 2/(\lambda\_{\min} + \lambda\_{\max})$ requires $t \approx (\kappa/2)\log(1/\epsilon)$ steps, where $\kappa = \lambda\_{\max}/\lambda\_{\min}$ is the condition number. In high-dimensional non-convex landscapes, critical points at elevated loss are predominantly strict saddle points that gradient descent escapes along negative-curvature eigenvectors, while activation plateaus are largely prevented by modern activations, normalization layers, and residual connections. For any $L$-smooth objective, the descent lemma guarantees monotonic decrease whenever $0 \lt  \eta \lt  2/L$; conversely, a fixed learning rate $\eta$ destabilizes any minimum sharper than $2/\eta$, and full-batch neural network training sharpens progressively until $\lambda\_{\max}$ hovers near this *edge of stability* $2/\eta$. Rescaling the gradient by a curvature preconditioner reduces the effective condition number, and diagonal preconditioning eliminates axis-aligned ill-conditioning in $O(d)$ memory, motivating the adaptive coordinate-wise methods of [Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam).

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_optimization-intro-saddle-escape-time" name="ex_optimization-intro-saddle-escape-time"></a>[code] **Saddle escape time.** Consider the saddle surface $f(x, y) = x^2 - \mu y^2$ with $\mu \gt  0$ (downward curvature $2\mu$), and start gradient descent with learning rate $\eta$ at $(1, \delta)$.
    1. Show that the number of steps until $|y| \geq 1$ is approximately $\log(1/\delta)/(2\eta\mu)$ for small $\eta\mu$. Verify this estimate numerically for $\mu \in \\{1, 0.01\\}$ at $\delta = 10^{-2}$ and $\eta = 0.1$, and compare it with the steps required to shrink a positive-curvature coordinate of curvature $2\mu$ by factor $\delta$.
    1. Set $\mu = 1$ and $\delta = 0$, add zero-mean Gaussian noise of standard deviation $\sigma \in \\{10^{-3}, 10^{-1}\\}$ to each gradient evaluation, and measure the escape time. Reconcile your findings with the measure-zero stable manifold result of [Critical Points, Saddle Points, and Plateaus](#subsec_opt-intro-saddles).

1. <a id="ex_optimization-intro-learning-rate-sharpness" name="ex_optimization-intro-learning-rate-sharpness"></a>[code] **Learning rate and sharpness.** A two-layer scalar linear network predicts $ab$ on input $1$ with squared loss $\ell(a, b) = \frac{1}{2}(ab - 1)^2$, so every point on the hyperbola $ab = 1$ is a global minimizer.
    1. Show that the Hessian at a minimizer $(a, b)$ on $ab = 1$ has largest eigenvalue $\lambda\_{\max} = a^2 + b^2$. Which minimizers are flattest?
    1. Run $200$ steps of gradient descent from $(a, b) = (4, 0.1)$ at $\eta \in \\{0.05, 0.1, 0.15, 0.2\\}$, and compare the final sharpness $\lambda\_{\max}$ against the stability threshold $2/\eta$.

1. <a id="ex_optimization-intro-permutation-symmetric-minima" name="ex_optimization-intro-permutation-symmetric-minima"></a>**Permutation-symmetric minima and non-convexity.** ● Let $\boldsymbol{\theta}^\star$ be a local minimum of a single-hidden-layer MLP with $d \ge 2$ hidden units at which no two hidden units share identical incoming weights.
    1. Show that permuting the hidden units yields $d!$ distinct parameter vectors with identical loss, and prove that if the loss were convex, their average would also be a global minimizer equivalent to a single-hidden-unit network.
    1. For a $\tanh$ activation, identify the sign-flip symmetry of each hidden unit and state the resulting number of equivalent minima.

1. <a id="ex_optimization-intro-eigenvalues-symmetric-random-matrices" name="ex_optimization-intro-eigenvalues-symmetric-random-matrices"></a>**Eigenvalues of symmetric random matrices.** ● Let $\mathbf{M}$ be a symmetric $k \times k$ random matrix with independent entries $M\_{ij} = M\_{ji}$ ($i \le j$) drawn from symmetric distributions $p\_{ij}(x) = p\_{ij}(-x)$ (Wigner, 1958).
    1. Prove that a uniformly chosen eigenvalue $\lambda$ of $\mathbf{M}$ satisfies $P(\lambda \gt  0) = P(\lambda \lt  0)$, and use Wigner's semicircle law on $[-2\sigma, 2\sigma]$ to state the limiting fraction of negative eigenvalues in a single large realization of $\mathbf{M}/\sqrt{k}$.
    1. For $k = 2$ with $M\_{ii} \sim \mathcal{N}(0, 1)$ and $M\_{12} \sim \mathcal{N}(0, 1/2)$, compute the exact probability that both eigenvalues are positive and compare it with the independent coin-flip estimate $2^{-2}$.

1. <a id="ex_gd-guarantee-long-run" name="ex_gd-guarantee-long-run"></a>**The descent guarantee over many steps.** Let $f$ be $L$-smooth and bounded below by $f^\star$, and run gradient descent at $\eta = 1/L$ from $\mathbf{x}\_0$.
    1. Sum [Eq. 9.1.2](#gd-guarantee) over $T$ steps to show that $\min\_{0 \le t \lt  T} \\|\nabla f(\mathbf{x}\_t)\\|^2 \le 2L\\,(f(\mathbf{x}\_0) - f^\star)/T$. Does this bound require convexity?
    1. On the valley from $(-5, -2)$ at $T = 100$, compare this upper bound with the actual squared gradient norm reached by the iterate.

1. [code] **Minima within reach and operating below the edge.**
    1. <a id="ex_gd-minima-within-reach" name="ex_gd-minima-within-reach"></a>Locate the four local minima of $f(x) = x\cos(0.15\pi x)$ on $(-20, 30)$, compute $f''$ and the stability threshold $2/f''$ at each, and test gradient descent initialized $0.01$ away from each minimum at $0.9\times$ and $1.1\times$ its threshold.
    1. <a id="ex_gd-below-the-edge" name="ex_gd-below-the-edge"></a>On the 25-parameter network of [The Edge of Stability](#subsec_gd-edge-of-stability), predict the final sharpness of `gd_sharpness(0.5, P0)` before running it, then test $\eta = 0.1$ for $50{,}000$ steps ($2/\eta = 20$) and explain why runs that fit the data before reaching $2/\eta$ remain monotonic (`rising = 0%`).

1. [code] **Diagonal preconditioning under rotation and Newton's convergence order.** ●
    1. <a id="ex_gd-diagonal-preconditioning" name="ex_gd-diagonal-preconditioning"></a>Rotate the valley by angle $\theta$ via $\mathbf{H}\_\theta = \mathbf{R}\_\theta \mathrm{diag}(0.2, 4)\mathbf{R}\_\theta^\top$. Compute the condition number of the diagonally preconditioned Hessian $\mathbf{D}^{-1/2}\mathbf{H}\_\theta\mathbf{D}^{-1/2}$ (where $\mathbf{D} = \mathrm{diag}(\mathbf{H}\_\theta)$) as a function of $\theta$, and verify numerically at $\theta = 45^\circ$ that diagonal preconditioning reduces to a scalar learning-rate change with $\kappa = 20$.
    1. <a id="ex_gd-newton-order" name="ex_gd-newton-order"></a>Run 1D Newton's method $x\_{t+1} = x\_t - f'(x\_t)/f''(x\_t)$ on $f(x) = \cosh(0.5x)$ from $x\_0 = 10$, estimate the local convergence order $p$ in $|x\_{t+1}| \approx C|x\_t|^p$ near $0$, and derive $p = 3$ from the Taylor expansion of $x - 2\tanh(0.5x)$.

[Discussions](https://d2l.discourse.group/t/351)

## Stochastic and Minibatch Gradient Descent <a id="sec_sgd" name="sec_sgd"></a>

In [Section 9.1](#sec_gd), every parameter update used the exact gradient of the objective, which requires evaluating the loss across the entire training set on every step. In deep learning, full-batch gradient descent is computationally prohibitive: training ResNet-50 on the $1.28$ million images of ImageNet for $90$ epochs with minibatches of $256$ images takes $450{,}000$ updates (Goyal et al., 2017), whereas $450{,}000$ full-batch steps would require $450{,}000$ complete passes over the dataset—$5{,}000$ times as much computation.

Instead, **stochastic gradient descent** (SGD) estimates the gradient from a single randomly sampled example or a small **minibatch** of $b$ examples ([Minibatch Stochastic Gradient Descent](07_chapter_linear-regression-01-linear-regression.md#subsec_linear-regression-minibatch-sgd)). This estimate is unbiased, and its variance decreases as $1/b$, but the sampling noise fundamentally alters the late-stage behavior of optimization: with a constant learning rate $\eta$, iterates do not converge to a point minimum but fluctuate inside a stationary **noise ball**.

In this section, we combine gradient noise with uneven curvature. Using the two-dimensional valley of [Optimization Landscapes and the Condition Number](#sec_optimization-intro), we derive the stationary variance of constant-step SGD along each curvature direction, test the resulting excess-loss prediction on a real regression dataset, examine how sampling without replacement and hardware parallelism shape minibatch selection, and motivate learning-rate decay ([Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler)) and momentum ([Section 9.4](#sec_momentum)).

<a id="sgd-stochastic-gradient-descent" name="sgd-stochastic-gradient-descent"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Stochastic Gradient Descent <a id="stochastic-gradient-descent" name="stochastic-gradient-descent"></a>

#### Sampled Gradients and the Valley <a id="sampled-gradients-and-the-valley" name="sampled-gradients-and-the-valley"></a>

For an empirical risk $f(\mathbf{x}) = \frac{1}{n} \sum\_{i=1}^n f\_i(\mathbf{x})$ over $n$ training examples, the exact gradient is the average of the per-example gradients:

$$\nabla f(\mathbf{x}) = \frac{1}{n} \sum\_{i = 1}^n \nabla f\_i(\mathbf{x}).$$

Single-example SGD draws an index $i \in \\{1, \ldots, n\\}$ uniformly at random at each step and updates

$$\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f\_i(\mathbf{x}).$$

Because $\mathbb{E}\_i[\nabla f\_i(\mathbf{x})] = \nabla f(\mathbf{x})$, the stochastic gradient can be decomposed as $\nabla f\_i(\mathbf{x}) = \nabla f(\mathbf{x}) + \boldsymbol{\xi}$, where the gradient noise $\boldsymbol{\xi}$ has mean zero.

To see how $\boldsymbol{\xi}$ interacts with curvature, we first define `sgd_2d` to add independent zero-mean, unit-variance Gaussian noise to both gradient coordinates:

<a id="sgd-stochastic-gradient-updates-2" name="sgd-stochastic-gradient-updates-2"></a>

```python
def sgd_2d(x1, x2, s1, s2, f_grad, eta, rng):
    g1, g2 = f_grad(x1, x2)
    n1, n2 = rng.normal(size=2)  # Unit-variance gradient noise
    return x1 - eta * (g1 + n1), x2 - eta * (g2 + n2), 0, 0
```

We then run $300$ steps of `sgd_2d` on the valley $f(\mathbf{x}) = 0.1 x\_1^2 + 2 x\_2^2$ ([Optimization Landscapes and the Condition Number](#sec_optimization-intro)) at $\eta = 0.1$ from $(-5, -2)$:

<a id="sgd-stochastic-gradient-updates-3" name="sgd-stochastic-gradient-updates-3"></a>

```python
rng = np.random.default_rng()
trace = d2l.train_2d(sgd_2d, d2l.valley_grad, steps=300, eta=0.1, rng=rng)
d2l.show_trace_2d(d2l.f_valley, trace)
```

During the first $\sim 100$ steps, the deterministic gradient dominates and the iterate approaches the origin. Once near the origin, $\\|\nabla f(\mathbf{x})\\|$ becomes small while the noise amplitude remains constant, trapping the iterate in an elongated cloud stretched along the flat axis $x\_1$.

#### The Noise Ball <a id="the-noise-ball" name="the-noise-ball"></a>

We can compute the dimensions of this cloud analytically. Along an eigenvector with curvature $\lambda \gt  0$ and independent zero-mean gradient noise $\xi\_t$ of variance $\sigma^2$, a single SGD step evolves according to

$$x\_{t+1} = x\_t - \eta\\, (\lambda x\_t + \xi\_t) = (1 - \eta\lambda)\\, x\_t - \eta\\, \xi\_t.$$

Squaring both sides and taking expectations (using $\mathbb{E}[x\_t \xi\_t] = 0$) gives the second-moment recursion

$$\mathbb{E}\big[x\_{t+1}^2\big] = (1 - \eta\lambda)^2\\, \mathbb{E}\big[x\_t^2\big] + \eta^2 \sigma^2.$$

For any stable step size $0 \lt  \eta \lt  2/\lambda$, the mean $\mathbb{E}[x\_t]$ decays to zero and the second moment converges to the stationary variance where deterministic contraction balances noise injection, $\mathbb{E}[x\_\infty^2] = (1 - \eta\lambda)^2 \mathbb{E}[x\_\infty^2] + \eta^2 \sigma^2$:

$$\mathbb{E}\big[x\_\infty^2\big] = \frac{\eta\\, \sigma^2}{\lambda\\, (2 - \eta\lambda)} \approx \frac{\eta\\, \sigma^2}{2\lambda} \quad \textrm{for } \eta\lambda \ll 1.$$

<p align="right">(9.2.1)</p>

<a id="eq_sgd-noise-ball" name="eq_sgd-noise-ball"></a>

Equation [Eq. 9.2.1](#eq_sgd-noise-ball) characterizes the **noise ball** ([Minibatch Gradients](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#subsec_mdl-stochastic-gradients) derives the full finite-time trajectory):

1. **Stability ceiling preserved:** As $\eta \to 2/\lambda$, the denominator $(2 - \eta\lambda) \to 0$ and the variance diverges.
2. **Inverse curvature scaling:** The stationary variance is inversely proportional to curvature $\lambda$. On the valley at $\eta = 0.1$ with $\sigma^2 = 1$, the stationary variance is $0.1 / (0.2 \times 1.98) \approx 0.2525$ along the flat coordinate $x\_1$ ($\text{std} \approx 0.50$) and $0.1 / (4 \times 1.6) \approx 0.0156$ along the steep coordinate $x\_2$ ($\text{std} \approx 0.125$). Flat directions suffer twice: they converge slowly during the transient phase and fluctuate widely at steady state.
3. **Linear step-size scaling:** For $\eta\lambda \ll 1$, halving the learning rate $\eta$ halves the stationary variance along every direction, as confirmed by simulating $10{,}000$ independent trajectories:

<a id="sgd-the-noise-ball" name="sgd-the-noise-ball"></a>

```python
def noise_ball(eta, lam, num_runs=10000, num_steps=2000):
    """Variance of SGD iterates on sum(lam * x**2 / 2) with unit noise."""
    rng = np.random.default_rng()
    x = np.zeros((num_runs, len(lam)))
    for _ in range(num_steps):
        x = x - eta * (lam * x + rng.normal(size=x.shape))
    return x.var(axis=0)

lam = np.array(d2l.VALLEY_CURVATURES)  # Curvatures of the valley
for eta in (0.1, 0.05):
    print(f'eta={eta}: measured {noise_ball(eta, lam).round(4)}, '
          f'predicted {(eta / (lam * (2 - eta * lam))).round(4)}')
```

#### Decreasing Learning Rates <a id="decreasing-learning-rates" name="decreasing-learning-rates"></a>

Constant-step SGD faces a fundamental trade-off: a smaller learning rate $\eta$ shrinks the noise ball $\propto \eta$ but slows down initial convergence by reducing the per-step contraction rate $\eta\lambda$. Eliminating the noise floor requires decaying the learning rate $\eta\_t$ over time. Robbins & Monro (1951) established that for smooth, strongly convex objectives with bounded gradient variance, SGD converges to the exact minimizer if the step sizes satisfy

$$\sum\_{t=1}^{\infty} \eta\_t = \infty \qquad \textrm{and} \qquad \sum\_{t=1}^{\infty} \eta\_t^2 \lt  \infty.$$

<p align="right">(9.2.2)</p>

<a id="eq_sgd-robbins-monro" name="eq_sgd-robbins-monro"></a>

The first condition ensures that the cumulative step budget is infinite so the iterate can reach the optimum from any initialization, while the second ensures that the cumulative injected noise variance $\propto \sum\_t \eta\_t^2$ remains finite. Polynomial schedules such as $\eta\_t = c / (t + t\_0)$ with $c \gt  1/(2\lambda\_{\min})$ satisfy both conditions and reduce the expected squared error at rate $\mathbb{E}[\\|\mathbf{x}\_t - \mathbf{x}^\star\\|^2] = O(1/t)$ ([Step-Size Decay](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#subsec_mdl-step-size-decay); Exercise [The constant of a $1/t$ schedule](#ex_sgd-one-over-t)). On a fixed training budget of $T$ steps, practical deep learning replaces asymptotic $1/t$ schedules with cosine, linear, or warmup–stable–decay schedules ([Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler)).

### Minibatches <a id="sec_minibatch_sgd" name="sec_minibatch_sgd"></a>

#### Gradient Variance and Batch Size <a id="subsec_sgd-variance" name="subsec_sgd-variance"></a>

Instead of a single example, minibatch SGD averages the gradient over a random subset $\mathcal{B}\_t$ of $b$ examples:

$$\mathbf{g}\_t = \frac{1}{b} \sum\_{i \in \mathcal{B}\_t} \nabla f\_i(\mathbf{x}\_t).$$

Let $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}\_i\big[(\nabla f\_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f\_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ denote the per-example gradient covariance matrix, whose trace $\mathrm{tr}\boldsymbol{\Sigma} = \mathbb{E}\_i\\|\nabla f\_i(\mathbf{x}) - \nabla f(\mathbf{x})\\|^2$ is the total per-example gradient variance. For $b$ examples drawn independently with replacement, averaging divides the covariance by $b$:

$$\mathbb{E} \big\\|\mathbf{g}\_t - \nabla f(\mathbf{x}\_t)\big\\|^2 = \frac{\mathrm{tr} \boldsymbol{\Sigma}}{b}.$$

<p align="right">(9.2.3)</p>

<a id="eq_sgd-variance" name="eq_sgd-variance"></a>

Substituting $\sigma^2 \leftarrow \sigma^2 / b$ into [Eq. 9.2.1](#eq_sgd-noise-ball) gives the minibatch stationary variance along curvature $\lambda$:

$$\mathbb{E}\big[x\_\infty^2\big] = \frac{\eta\\, \sigma^2}{b\\,\lambda\\, (2 - \eta\lambda)} \approx \frac{\eta}{b} \cdot \frac{\sigma^2}{2\lambda} \quad \textrm{for } \eta\lambda \ll 1.$$

In the small-step regime $\eta\lambda \ll 1$, the learning rate and batch size govern the stationary noise ball solely through their ratio **$\eta / b$**: doubling the batch size $b$ has the same effect on the noise floor as halving the learning rate $\eta$.

#### The Excess Loss on Data <a id="subsec_sgd-where-stops" name="subsec_sgd-where-stops"></a>

How much does fluctuation inside the noise ball raise the training loss above its minimum $f(\mathbf{x}^\star)$? Along the $k$-th eigenvector of the Hessian $\mathbf{H}$ (with eigenvalue $\lambda\_k$ and per-example gradient variance $\sigma\_k^2$), a stationary displacement of variance $v\_k \approx \frac{\eta \sigma\_k^2}{2 \lambda\_k b}$ contributes $\frac{1}{2}\lambda\_k v\_k$ to the expected quadratic loss:

$$\frac{1}{2} \lambda\_k \left(\frac{\eta\\, \sigma\_k^2}{2 \lambda\_k b}\right) = \frac{\eta\\, \sigma\_k^2}{4b}.$$

Notice that the curvature $\lambda\_k$ cancels: flat directions fluctuate across a wider radius ($\propto 1/\lambda\_k$), but a unit displacement along a flat direction raises the loss less ($\propto \lambda\_k$). Summing across all $d$ orthogonal eigenvectors ($\sum\_{k=1}^d \sigma\_k^2 = \mathrm{tr}\boldsymbol{\Sigma}$) yields the stationary **excess loss**:

$$\mathbb{E}\big[f(\mathbf{x}\_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta \mathrm{tr} \boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}.$$

<p align="right">(9.2.4)</p>

<a id="eq_sgd-excess-loss" name="eq_sgd-excess-loss"></a>

We test [Eq. 9.2.4](#eq_sgd-excess-loss) on the NASA airfoil self-noise regression dataset ($n = 1{,}500$ wind-tunnel measurements with $5$ standardized features and $1$ standardized sound-pressure target):

<a id="minibatch-sgd-reading-the-dataset" name="minibatch-sgd-reading-the-dataset"></a>

```python
#@save
d2l.DATA_HUB['airfoil'] = (d2l.DATA_URL + 'airfoil_self_noise.dat',
                           '76e5be1548fd8222e5074cf0faae75edff8cf93f')

#@save
def get_airfoil(batch_size=10, n=1500):
    """Load the standardized airfoil self-noise data as minibatches."""
    data = np.genfromtxt(d2l.download('airfoil'),
                         dtype=np.float32, delimiter='\t')
    data = torch.from_numpy((data - data.mean(axis=0)) / data.std(axis=0))
    dataset = torch.utils.data.TensorDataset(
        *(t.to(d2l.try_gpu()) for t in (data[:n, :-1], data[:n, -1])))
    sampler = torch.utils.data.BatchSampler(  # Whole minibatches of indices
        torch.utils.data.RandomSampler(dataset), batch_size, drop_last=False)
    data_iter = torch.utils.data.DataLoader(dataset, sampler=sampler,
                                            batch_size=None)
    return data_iter, data.shape[1]-1
```

For linear regression with squared loss (representing the bias as a $6$th weight on a constant feature), we compute the exact Hessian $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$, the closed-form minimizer $\mathbf{w}^\star$, the largest curvature $L = \lambda\_{\max}(\mathbf{H}) \approx 2.10$, and the per-example gradient variance $\mathrm{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$:

<a id="sgd-where-the-model-stops-1" name="sgd-where-the-model-stops-1"></a>

```python
data_iter, num_features = get_airfoil(batch_size=1500)
X, y = map(d2l.numpy, next(iter(data_iter)))  # All 1,500 examples
X = np.hstack([X, np.ones((len(X), 1), np.float32)])  # Bias as a 6th weight
H = X.T @ X / len(X)  # Hessian of the loss
w_star = np.linalg.lstsq(X, y)[0]  # The minimizer, in closed form
G = X * (X @ w_star - y)[:, None]  # Per-example gradients at w_star
tr_Sigma = (G ** 2).sum(axis=1).mean()
print(f'L = {np.linalg.eigvalsh(H).max():.2f}, tr Sigma = {tr_Sigma:.2f}')
```

To measure the empirical excess loss against this prediction, `sgd_runs` simulates `num_runs=400` vectorized minibatch SGD trajectories sampled with replacement, and `excess_loss` evaluates $\frac{1}{2}(\mathbf{w} - \mathbf{w}^\star)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\star)$:

<a id="sgd-where-the-model-stops-2" name="sgd-where-the-model-stops-2"></a>

```python
def sgd_runs(X, y, w, eta, b, num_steps, rng, num_runs=400):
    """Run minibatch SGD on the squared loss num_runs times from w, drawing
    examples with replacement; return every iterate, (steps, runs, d)."""
    W, trace = np.tile(w, (num_runs, 1)), []
    for idx in rng.integers(0, len(X), (num_steps, num_runs, b)):
        r = np.einsum('rbd,rd->rb', X[idx], W) - y[idx]  # Residuals
        W = W - eta / b * np.einsum('rbd,rb->rd', X[idx], r)
        trace.append(W)
    return np.array(trace)

def excess_loss(W, w_star, H):
    """f(w) - f(w_star) of the quadratic loss, for every w in the last axis."""
    D = W - w_star
    return 0.5 * np.einsum('...d,de,...e->...', D, H, D)
```

Starting at $\mathbf{w}^\star$ with batch size $b = 10$, we average `excess_loss` over the third epoch ($150$ steps) at $\eta \in \\{0.05, 0.025\\}$ and compare with $\eta\mathrm{tr}\boldsymbol{\Sigma}/(4b)$:

<a id="sgd-where-the-model-stops-3" name="sgd-where-the-model-stops-3"></a>

```python
rng = np.random.default_rng()
for eta in (0.05, 0.025):  # b = 10, three epochs of 150 steps from w_star
    trace = sgd_runs(X, y, w_star, eta, 10, 450, rng)
    measured = excess_loss(trace[-150:], w_star, H).mean()  # The last epoch
    print(f'eta={eta}: excess loss {measured:.4f}, '
          f'predicted {eta * tr_Sigma / (4 * 10):.4f}')
```

At $b = 10$, the measured excess losses (about $0.004$ at $\eta = 0.05$ and $0.002$ at $\eta = 0.025$) closely match the prediction $\eta\mathrm{tr}\boldsymbol{\Sigma}/(4b)$. Notice what happens in the **interpolating regime**, where a model has enough capacity to fit every training example exactly so that $\nabla f\_i(\mathbf{x}^\star) = \mathbf{0}$ for all $i$: in that limit, $\mathrm{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$, the noise ball vanishes as the iterate approaches $\mathbf{x}^\star$, and constant-step SGD converges geometrically to the exact minimizer. Overparameterized classifiers trained for many epochs approach this interpolating regime, whereas large language models trained for a single pass over massive corpora remain in the noise-limited regime where $\mathrm{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) \gt  0$.

#### Sampling without Replacement <a id="sampling-without-replacement" name="sampling-without-replacement"></a>

In practice, data loaders do not sample minibatches independently with replacement; instead, they randomly permute the dataset at the start of each epoch and partition it into disjoint minibatches of size $b$. Sampling $b$ distinct examples without replacement from a finite population of size $n$ introduces a negative correlation between per-example gradient errors (since $\sum\_{i=1}^n (\nabla f\_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$), multiplying the minibatch gradient variance [Eq. 9.2.3](#eq_sgd-variance) by the finite-population correction factor (Exercise [The finite-population factor and reshuffling](#ex_sgd-finite-population)):

$$\mathbb{E} \big\\|\mathbf{g}\_t - \nabla f(\mathbf{x}\_t)\big\\|^2 = \frac{\mathrm{tr} \boldsymbol{\Sigma}}{b} \cdot \frac{n - b}{n - 1}.$$

<p align="right">(9.2.5)</p>

<a id="eq_sgd-finite-population" name="eq_sgd-finite-population"></a>

When $b \ll n$ ($10$ out of $1{,}500$), this factor is nearly unity ($0.994$); when $b = n$, the variance vanishes as required for full-batch gradient descent. Across a full epoch, random reshuffling also forces the minibatch gradient errors over the $n/b$ steps of the epoch to cancel to first order, yielding a smaller stationary error than sampling with replacement at small learning rates (Mishchenko et al., 2020).

#### Batch Size and Hardware Throughput <a id="batch-size-and-hardware-throughput" name="batch-size-and-hardware-throughput"></a>

When $\eta\lambda \ll 1$ and $\eta / b$ is held constant, a single step on a minibatch of size $b$ with learning rate $\eta$ contracts the expected error by $(1 - \eta\lambda)$ and lands in the same noise ball as $b$ single-example steps of learning rate $\eta / b$, since $(1 - \eta\lambda / b)^b \approx 1 - \eta\lambda$. Counted purely in per-example gradient evaluations, increasing $b$ within this linear regime neither speeds up nor slows down learning.

What makes minibatches essential is **hardware amortization**. Every parameter update incurs fixed Python dispatch and kernel-launch overhead independent of $b$, and vector processors (CPUs and GPUs) evaluate $b$ examples in parallel while reading the model weights from memory only once ([Chapter 13](19_chapter_computational-performance.md#chap_performance)). To benchmark both wall-clock time per epoch and loss versus examples processed on the airfoil dataset, `train_sgd` runs minibatch SGD on linear regression from $\mathbf{w} = \mathbf{0}$ and returns the full-dataset loss after every update alongside the seconds per epoch:

<a id="sgd-the-training-function" name="sgd-the-training-function"></a>

```python
def train_sgd(lr, batch_size, num_epochs=2):
    """Minibatch SGD on linear regression from w = 0; return the loss after
    every update and the seconds per epoch."""
    data_iter, num_features = get_airfoil(batch_size)
    X, y = (torch.cat(t) for t in zip(*data_iter))  # The whole dataset
    w = torch.zeros(num_features + 1, device=X.device, requires_grad=True)
    loss = lambda X, y: ((X @ w[:-1] + w[-1] - y) ** 2).mean() / 2
    loss(X, y).backward()  # Warm-up; the first update clears the gradient
    ws = []

    def epoch():
        for X_b, y_b in data_iter:
            w.grad = None
            loss(X_b, y_b).backward()
            with torch.no_grad():
                w.sub_(lr * w.grad)
            ws.append(w.detach().clone())

    seconds = d2l.Benchmark(epoch, warmup=0, repeats=num_epochs).time
    W = torch.stack(ws)  # The weights after every update, (updates, 6)
    losses = ((X @ W[:, :-1].T + W[:, -1] - y[:, None]) ** 2).mean(0) / 2
    return losses, seconds
```

We now execute `train_sgd` across $b \in \\{1, 10, 100\\}$ at fixed ratio $\eta / b = 0.005$, alongside full-batch gradient descent ($b = 1{,}500$ at $\eta = 0.9 \lt  2/L \approx 0.95$):

<a id="minibatch-sgd-implementation-from-scratch-3" name="minibatch-sgd-implementation-from-scratch-3"></a>

```python
runs = {}
for b, lr, num_epochs in ((1500, 0.9, 10), (1, 0.005, 2), (10, 0.05, 2),
                          (100, 0.5, 2)):  # lr / b = 0.005 for SGD
    runs[b], seconds = train_sgd(lr, b, num_epochs)
    updates = 1500 // b
    print(f'b={b:4d}: {updates:4d} updates/epoch, {seconds:.3f} s/epoch '
          f'({1000 * seconds / updates:.1f} ms/update), '
          f'last-epoch loss {float(runs[b][-updates:].mean()):.3f}')
```

Plotting the training loss against total examples processed ($b \times \text{updates}$) overlays the sample efficiency of all four batch sizes:

<a id="minibatch-sgd-implementation-from-scratch-7" name="minibatch-sgd-implementation-from-scratch-7"></a>

```python
d2l.plot([b * np.arange(1, len(losses) + 1) for b, losses in runs.items()],
         [d2l.numpy(losses) for losses in runs.values()],
         'examples processed', 'loss', legend=[f'b = {b}' for b in runs],
         xscale='log')
```

An update on $b = 100$ examples takes roughly the same wall-clock time as an update on $b = 1$, making the $b = 100$ epoch nearly $50\text{--}100\times$ faster while tracking the exact same loss curve per example processed. Notice also where linear scaling $\eta \propto b$ breaks down: holding $\eta / b = 0.005$ pushes the learning rate at $b = 100$ to $\eta = 0.5$, where $\eta L = 0.5 \times 2.10 = 1.05$ is no longer small compared to $2$ (inflating the denominator $(2 - \eta\lambda)^{-1}$ in [Eq. 9.2.1](#eq_sgd-noise-ball)), and any batch size beyond $b \approx 190$ violates the stability ceiling $\eta \lt  2/L \approx 0.95$. We analyze this critical batch size transition systematically in [Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size).

### Summary <a id="summary-2" name="summary-2"></a>

Minibatch SGD estimates the gradient from $b$ examples, reducing the sampling variance to $\mathrm{tr}(\boldsymbol{\Sigma})/b$ (times $(n-b)/(n-1)$ when sampling without replacement) while amortizing per-step dispatch and memory-bandwidth costs across the minibatch. Under a constant learning rate $\eta$, iterates converge to a stationary **noise ball** whose coordinate variance along curvature $\lambda$ is $\frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$, widest along the flattest directions. Summing quadratic loss contributions across all modes cancels $\lambda$, leaving an expected stationary **excess loss** of $\mathbb{E}[f(\mathbf{x}\_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\mathrm{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ that vanishes only when the model interpolates every training example at the optimum. Whenever $\eta L \ll 1$, both transient progress per example and the stationary noise floor depend on $\eta$ and $b$ only through their ratio $\eta/b$, until increasing $b$ with $\eta \propto b$ approaches the deterministic curvature ceiling $\eta \lt  2/L$.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_sgd-noise-dataset" name="ex_sgd-noise-dataset"></a>**Noise as a random dataset.** Show that `sgd_2d` on $f(\mathbf{x}) = 0.1 x\_1^2 + 2x\_2^2$ with unit-variance Gaussian gradient noise is equivalent to single-example SGD on $f(\mathbf{x}, \mathbf{w}) = 0.1 (x\_1 - w\_1)^2 + 2 (x\_2 - w\_2)^2$ with $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$, and determine the covariance $\mathbf{C}$.

1. <a id="ex_sgd-one-over-t" name="ex_sgd-one-over-t"></a>[code] **The constant of a $1/t$ schedule.** ● For a 1D quadratic of curvature $\lambda$ under gradient noise of variance $\sigma^2$ and learning rate $\eta\_t = c / (t + t\_0)$:
    1. Write the exact recursion for $e\_t = \mathbb{E}[x\_t^2]$ and substitute the asymptotic ansatz $e\_t \approx A/t$ to show that $A = c^2 \sigma^2 / (2 c \lambda - 1)$ whenever $c \gt  1/(2\lambda)$. Which value of $c$ minimizes $A$?
    1. Iterate the deterministic recursion for $e\_t$ on $\lambda = 0.2, \sigma = 1$ from $e\_0 = 25$ with $t\_0 = 20$ and $c \in \\{1, 2.5, 5, 10\\}$ up to $t = 10^6$, plotting $t\\,e\_t$ versus $t$ on log–log axes, and explain why no single $c$ is simultaneously optimal for both $\lambda\_1 = 0.2$ and $\lambda\_2 = 4$.

1. [code] **The finite-population factor and reshuffling.**
    1. <a id="ex_sgd-finite-population" name="ex_sgd-finite-population"></a>Let $\mathbf{e}\_i = \nabla f\_i(\mathbf{x}) - \nabla f(\mathbf{x})$. Using $\sum\_{i=1}^n \mathbf{e}\_i = \mathbf{0}$, show that $\mathbb{E}\_{i \neq j}[\mathbf{e}\_i^\top \mathbf{e}\_j] = -\mathrm{tr}\boldsymbol{\Sigma}/(n - 1)$ and derive [Eq. 9.2.5](#eq_sgd-finite-population). Verify the formula empirically on the per-example gradients `G` of the airfoil dataset for $b \in \\{10, 100, 500, 1000\\}$ drawn with and without replacement.
    1. <a id="ex_sgd-reshuffling" name="ex_sgd-reshuffling"></a>Draw $n = 100$ vectors $\mathbf{w}\_i$ from the distribution of Exercise [Noise as a random dataset](#ex_sgd-noise-dataset) and compare 20-epoch SGD trajectories sampled with replacement versus per-epoch reshuffling at $\eta \in \\{0.1, 0.01\\}$.

1. <a id="ex_sgd-variance-training" name="ex_sgd-variance-training"></a>[code] **Gradient variance during training.** ●
    1. On the airfoil linear model, compare $\mathrm{tr}\boldsymbol{\Sigma}$ at $\mathbf{w} = \mathbf{0}$ versus $\mathbf{w} = \mathbf{w}^\star$.
    1. Train a two-layer ReLU MLP ($64$ hidden units) on the airfoil data for $10$ epochs ($b = 10, \eta = 0.05$) and compare $\mathrm{tr}\boldsymbol{\Sigma}$ (broken down across `W1`, `b1`, `W2`, `b2`) at initialization versus after training.

1. <a id="ex_sgd-batch-lr" name="ex_sgd-batch-lr"></a>[code] **Batch size and learning rate scaling.** ● Fix $\eta = 0.05$ at $b = 10$ on the airfoil linear regression model and test $b \in \\{1, 10, 100, 1500\\}$ under both linear scaling ($\eta \propto b$) and square-root scaling ($\eta \propto \sqrt{b}$). Explain which configurations diverge using $L = 2.10$, and compute the exact stationary excess loss across all $6$ eigenvectors of `H` using [Eq. 9.2.1](#eq_sgd-noise-ball) to explain why $b = 100, \eta = 0.5$ has a slightly higher floor than $b = 10, \eta = 0.05$.

[Discussions](https://d2l.discourse.group/t/497)

## Two Test Models <a id="sec_test_models" name="sec_test_models"></a>

Analytical models such as the two-dimensional quadratic valley explain how curvature and gradient noise govern simple update rules, but evaluating modern optimizers requires empirical measurement on real neural networks. Why does AdamW outperform SGD by a wide margin on Transformers while offering a much smaller advantage on convolutional networks? Answering such questions requires training actual models under a controlled experimental protocol.

Because stochastic training runs vary across random initializations and minibatch draws, a difference between two optimizer configurations is meaningful only if it exceeds the run-to-run variation of a single configuration. This section defines the two benchmark architectures used throughout the rest of this chapter: the byte-level Transformer language model `TinyLM` ($470{,}784$ parameters) and the convolutional classifier `FashionCNN` ($421{,}642$ parameters), along with our shared training loop, learning-rate sweep harness, baseline SGD measurements, and significance thresholds.

<a id="test-models-two-test-models-1" name="test-models-two-test-models-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="test-models-two-test-models-2" name="test-models-two-test-models-2"></a>

```python
import os
import pandas as pd
import random
import textwrap
```

### The Language Model TinyLM <a id="subsec_tinylm" name="subsec_tinylm"></a>

`TinyLM` is an autoregressive byte-level language model that predicts the next UTF-8 byte ($V = 256$) given a context window of $64$ consecutive bytes ([Section 8.2](13_chapter_recurrent-neural-networks.md#sec_text-sequence)). A standard $2{,}000$-step run with minibatches of $64$ windows processes $2{,}000 \times 64 \times 64 \approx 8.2 \times 10^6$ target bytes. To avoid repeating training examples (which would conflate optimization speed with memorization), we train on the first shard of WikiText-103 (Merity et al., 2016) ($\sim 2.7 \times 10^8$ UTF-8 bytes of Wikipedia articles). Each training minibatch samples $64$ windows at random byte offsets, so a $2{,}000$-step run sees only $\sim 3\\%$ of the corpus and every training step evaluates fresh text. Validation perplexity is measured on consecutive non-overlapping windows of the $1.1 \times 10^6$-byte validation split.

<a id="adam-the-language-model-1" name="adam-the-language-model-1"></a>

```python
class WikiText103(d2l.DataModule):  #@save
    """WikiText-103 as UTF-8 bytes, cut into windows of num_steps bytes."""
    def __init__(self, batch_size, num_steps, num_train=None, num_val=None):
        super().__init__()
        self.save_hyperparameters()
        self.vocab = d2l.BPETokenizer(vocab_size=256, specials=())  # Bytes
        self.train = self._read('train-00000-of-00002',
                                '3cbc792dfc0eeedf8d7333acdc15a9f536032d9a')
        self.val = self._read('validation-00000-of-00001',
                              '49d15019b0476afc752bd5f010b5a2aab2de89ca')
        self.train, self.val = self.train[:num_train], self.val[:num_val]

    def _read(self, split, sha1):
        url = ('https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
               f'main/wikitext-103-raw-v1/{split}.parquet')
        fname = d2l.download(url, os.path.join(self.root, 'wikitext-103'),
                             sha1)
        lines = pd.read_parquet(fname)['text']  # Each line ends with '\n'
        return np.frombuffer(b''.join(s.encode() for s in lines), np.uint8)

    def windows(self, corpus, starts):
        """Inputs and next-byte targets of the windows at `starts`."""
        idx = np.asarray(starts)[:, None] + np.arange(self.num_steps + 1)
        array = torch.from_numpy(corpus[idx].astype(np.int64))
        return array[:, :-1], array[:, 1:]

    def train_dataloader(self):  # A pass of minibatches at random offsets
        n = len(self.train) - self.num_steps
        for _ in range(n // (self.batch_size * self.num_steps)):
            yield self.windows(self.train,
                               torch.randint(n, (self.batch_size,)).numpy())

    def val_dataloader(self):  # Consecutive, non-overlapping windows
        starts = np.arange(0, len(self.val) - self.num_steps, self.num_steps)
        for i in range(0, len(starts), self.batch_size):
            yield self.windows(self.val, starts[i:i + self.batch_size])
```

Instantiating `WikiText103(batch_size=64, num_steps=64)` downloads the training and validation shards and decodes the opening $300$ bytes of the corpus:

<a id="adam-a-tiny-language-model-1" name="adam-a-tiny-language-model-1"></a>

```python
data = WikiText103(batch_size=64, num_steps=64)
print(f'{len(data.train):,} training bytes, '
      f'{len(data.val):,} validation bytes')
text = data.vocab.decode(data.train[:300])
print('\n'.join(textwrap.fill(line, 72) for line in text.splitlines()))
```

#### Architecture and Parameter Groups <a id="architecture-and-parameter-groups" name="architecture-and-parameter-groups"></a>

`TinyLM` is a two-block decoder-only Transformer ([Chapter 11](17_chapter_transformers.md#chap_transformers)) with embedding width $d\_{\text{model}} = 128$, $2$ causal attention heads, and a two-layer GELU MLP of hidden width $4 d\_{\text{model}} = 512$ per block. Each sublayer is preceded by LayerNorm ([Layer Normalization](12_chapter_convolutional-modern.md#subsec_layer-normalization-in-bn)) and wrapped in a residual connection, followed by a final LayerNorm and linear output head projecting to $256$ byte logits. Embedding rows are initialized from $\mathcal{N}(0, 1)$, and all linear weights and biases are drawn uniformly from $[-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}}]$.

<a id="adam-a-tiny-language-model-2" name="adam-a-tiny-language-model-2"></a>

```python
class TinyLM(nn.Module):  #@save
    """A small decoder-only transformer language model."""
    def __init__(self, vocab_size, d_model=128, num_heads=2, num_blks=2,
                 max_len=64):
        super().__init__()
        self.num_heads = num_heads
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blks = nn.ModuleList([nn.ModuleDict(dict(
            norm1=nn.LayerNorm(d_model),
            qkv=nn.Linear(d_model, 3 * d_model),
            proj=nn.Linear(d_model, d_model),
            norm2=nn.LayerNorm(d_model),
            mlp=nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                              nn.Linear(4 * d_model, d_model))))
            for _ in range(num_blks)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def attention(self, blk, X):
        B, T, D = X.shape
        q, k, v = blk['qkv'](X).chunk(3, dim=-1)
        q, k, v = (u.reshape(B, T, self.num_heads, -1).transpose(1, 2)
                   for u in (q, k, v))
        Y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return blk['proj'](Y.transpose(1, 2).reshape(B, T, D))

    def forward(self, X):
        H = self.token_emb(X) + self.pos_emb(torch.arange(X.shape[1],
                                                          device=X.device))
        for blk in self.blks:
            H = H + self.attention(blk, blk['norm1'](H))
            H = H + blk['mlp'](blk['norm2'](H))
        return self.head(self.norm(H))
```

For an optimizer, the $470{,}784$ parameters of `TinyLM` divide into three distinct structural groups that later sections treat differently (e.g., for decoupled weight decay in [Decoupled Weight Decay (AdamW)](15_chapter_optimization-02-adam-and-adamw.md#sec_adamw) and matrix orthogonalization in [Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)):

* **Embeddings ($9\\%$):** lookup tables (`token_emb`, `pos_emb`) whose rows receive sparse gradients proportional to token frequency.
* **Weight matrices ($90\\%$):** dense 2D projection matrices (`qkv`, `proj`, the two MLP layers per block, and `head`).
* **1D vectors ($\lt 1\\%$):** linear biases and LayerNorm scale/shift vectors.

<a id="adam-a-tiny-language-model-3" name="adam-a-tiny-language-model-3"></a>

```python
# nn.Linear and nn.Embedding initialize as described above by default;
# nn.GELU is the exact GELU
model = TinyLM(vocab_size=len(data.vocab))
kinds = {'embeddings': 0, 'matrices': 0, 'vectors': 0}
print(f'{"parameter":<22} {"shape":<14} {"count":>7}')
for name, p in model.named_parameters():
    kind = ('embeddings' if 'emb' in name else
            'matrices' if p.ndim == 2 else 'vectors')
    kinds[kind] += p.numel()
    print(f'{name:<22} {str(tuple(p.shape)):<14} {p.numel():>7}')
for kind, count in kinds.items():
    print(f'{kind:>37} {count:>7}')
print(f'{"total":>37} {sum(kinds.values()):>7}')
```

### The Image Classifier FashionCNN <a id="subsec_fashioncnn" name="subsec_fashioncnn"></a>

Because optimizer rankings on Transformers differ markedly from those on convolutional networks, our second benchmark is `FashionCNN`, a classifier for $28 \times 28$ Fashion-MNIST images ([Section 3.2](08_chapter_linear-classification-01-softmax-regression.md#sec_fashion_mnist)). Two $3 \times 3$ convolution + ReLU + $2 \times 2$ max-pooling stages ($32$ and $64$ channels) reduce the spatial resolution to $64 \times 7 \times 7$, followed by two linear layers ($3{,}136 \to 128 \to 10$). All layers use uniform $\pm 1/\sqrt{\text{fan-in}}$ initialization, totaling $421{,}642$ parameters.

<a id="adam-the-same-race-on-a-cnn-1" name="adam-the-same-race-on-a-cnn-1"></a>

```python
class FashionCNN(nn.Module):  #@save
    """A compact CNN for Fashion-MNIST: two conv-pool stages, two linear."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, X):
        X = F.max_pool2d(F.relu(self.conv1(X)), 2)
        X = F.max_pool2d(F.relu(self.conv2(X)), 2)
        return self.fc2(F.relu(self.fc1(X.flatten(1))))
```

We verify with `d2l.num_params` that `FashionCNN` has $421{,}642$ trainable parameters:

<a id="test-models-the-image-classifier-1" name="test-models-the-image-classifier-1"></a>

```python
# nn.Conv2d and nn.Linear draw from U(-a, a), a = 1/sqrt(fan-in), by default;
# images arrive as (batch, channel, height, width)
print(f'{d2l.num_params(FashionCNN()):,} parameters')
```

With batch size $256$, a $2{,}000$-step run makes $\sim 8.5$ passes over the $60{,}000$ Fashion-MNIST training images, so we report held-out test accuracy alongside training loss via `evaluate_accuracy`:

<a id="adam-the-image-classifier-1" name="adam-the-image-classifier-1"></a>

```python
fashion = d2l.FashionMNIST(batch_size=256)

def evaluate_accuracy(model, batches):  #@save
    """Fraction of the examples in batches that model classifies correctly."""
    device = next(model.parameters()).device
    training, correct, total = model.training, 0, 0
    model.eval()  # Dropout off, batch norm on running statistics
    with torch.inference_mode():
        for X, y in batches:
            y_hat = model(X.to(device)).argmax(dim=1)
            correct += (y_hat == y.to(device)).sum()
            total += len(y)
    model.train(training)
    return float(correct) / total
```

### Training Harness and Evaluation Helpers <a id="training-harness-and-evaluation-helpers" name="training-harness-and-evaluation-helpers"></a>

Both models map a minibatch to logits and minimize mean cross-entropy loss over a fixed step budget. [Table: Shared training and evaluation functions saved in `d2l`](#tab_test-models-helpers) summarizes the training loop and evaluation utilities saved in `d2l`.

Shared training and evaluation functions saved in `d2l`.

<a id="tab_test-models-helpers" name="tab_test-models-helpers"></a>

| Function | Purpose |
|:--|:--|
| `train_steps` | Train for `num_steps` steps (or until `stop(step)` holds) and return the per-step cross-entropy losses |
| `lm_perplexity` | Compute token perplexity $\exp(\text{mean cross-entropy})$ over an iterator of batches ([Section 8.3](13_chapter_recurrent-neural-networks.md#sec_language-model)) |
| `evaluate_accuracy` | Compute classification accuracy over an iterator of batches |
| `final_loss` | Mean of the last $k=100$ step losses (`inf` if diverged) |
| `smooth` | Block average over consecutive windows of $k=25$ losses for plotting |
| `steps_to_reach` | First step at which the $25$-step smoothed loss drops to `target` (or `None`) |
| `lr_sweep` | Train from identical initial weights across a list of learning rates and return loss curves and evaluation scores |

We first implement `train_steps`, which minimizes mean cross-entropy over `num_steps` minibatches (ignoring padding label `-100`) or until an optional predicate `stop(step)` holds:

<a id="adam-a-tiny-language-model-4" name="adam-a-tiny-language-model-4"></a>

```python
def train_steps(model, data, optimizer, num_steps, *, stop=None):  #@save
    """Minimize the mean cross-entropy of the logits model(X) for the labels
    Y over the minibatches (X, Y) of data, leaving out the labels -100, for
    num_steps steps or until stop(step) is true; return every step's loss."""
    device = d2l.try_gpu()
    model.to(device)
    losses, step = [], 0
    while step < num_steps:
        for X, Y in data.train_dataloader():
            X, Y = X.to(device), Y.to(device)
            logits = model(X)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   Y.reshape(-1), ignore_index=-100)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            step += 1
            if step >= num_steps or (stop is not None and stop(step)):
                return torch.stack(losses).tolist()
```

Next, `lm_perplexity` evaluates a language model in inference mode over an iterator of minibatches and returns $\exp(\text{mean cross-entropy})$ per token:

<a id="adam-training-for-a-fixed-number-of-steps-1" name="adam-training-for-a-fixed-number-of-steps-1"></a>

```python
def lm_perplexity(model, batches):  #@save
    """Perplexity of a language model on the minibatches (X, Y) of batches."""
    device = next(model.parameters()).device
    modes = {m: m.training for m in model.modules()}  # Restored at the end
    model.eval()  # Dropout off while we measure
    total, count = 0, 0
    with torch.inference_mode():
        for X, Y in batches:
            logits = model(X.to(device))
            total += F.cross_entropy(logits.flatten(0, 1),
                                     Y.to(device).flatten(), reduction='sum')
            count += Y.numel()
    for m, training in modes.items():
        m.training = training
    return math.exp(float(total) / count)
```

To summarize and plot noisy step-loss histories, `final_loss` averages the last $k = 100$ step losses, `smooth` computes $25$-step block averages, and `steps_to_reach` finds the first step where the smoothed loss reaches `target`:

<a id="adam-a-tiny-language-model-5" name="adam-a-tiny-language-model-5"></a>

```python
def final_loss(losses, k=100):  #@save
    """Mean of the last k losses; infinity if the run diverged."""
    v = sum(losses[-k:]) / k
    return v if math.isfinite(v) else float('inf')

def smooth(losses, k=25):  #@save
    """Means over consecutive blocks of k losses, for plotting."""
    return [sum(losses[i:i + k]) / k
            for i in range(0, len(losses) - k + 1, k)]

def steps_to_reach(losses, target, k=25):  #@save
    """First step at which the smoothed losses reach target; None if they
    never do."""
    for i, v in enumerate(smooth(losses, k)):
        if v <= target:
            return k * (i + 1)
    return None
```

Finally, `lr_sweep` trains a fresh model from the same random `seed` for every learning rate in `lrs`, optionally running `evaluate(model)` every `every` steps:

<a id="adam-the-race-on-the-language-model-1" name="adam-the-race-on-the-language-model-1"></a>

```python
def lr_sweep(make_model, make_optimizer, data, lrs, seed,  #@save
             num_steps=2000, *, evaluate=None, metric='score', every=None,
             verbose=True):
    """Train make_model() with make_optimizer(model, lr) for each lr, from
    one initialization; return the loss curves and the evaluations."""
    every = every or num_steps
    curves, scores = {}, {}
    for lr in lrs:
        torch.manual_seed(seed)  # The same initialization for every lr
        model = make_model()
        optimizer = make_optimizer(model, lr)
        curves[lr], scores[lr] = [], []
        for _ in range(num_steps // every):
            curves[lr] += train_steps(model, data, optimizer, every)
            if evaluate is not None:
                scores[lr].append(evaluate(model))
        line = f'lr {lr:g}: final loss {final_loss(curves[lr]):.3f}'
        if scores[lr]:
            line += f', {metric} {scores[lr][-1]:.3f}'
        if verbose:
            print(line)
    return curves, scores
```

### Baseline Minibatch SGD Runs and Experimental Protocol <a id="baseline-minibatch-sgd-runs-and-experimental-protocol" name="baseline-minibatch-sgd-runs-and-experimental-protocol"></a>

We now establish our baseline with constant-rate minibatch SGD ($2{,}000$ steps, no momentum or weight decay). On `TinyLM`, an untrained model starts slightly above the uniform-distribution cross-entropy $\ln 256 \approx 5.55$ nats/byte (at $\sim 5.71$ nats/byte due to initial logit variance; Exercise [Initial loss before training](#ex_test-models-initial-loss)). As reference landmarks on WikiText-103, a unigram byte-frequency table achieves $\sim 3.2$ nats/byte and a bigram byte-pair table achieves $\sim 2.5$ nats/byte (Exercise [Count-based $n$-gram landmarks](#ex_test-models-landmarks)). Figure: Loss landmarks for byte-level language modeling on WikiText-103 places these landmarks on one scale; every loss in this chapter can be read against it.

![Loss landmarks for byte-level language modeling on WikiText-103. Gray: the untrained `TinyLM` and the uniform guess. Blue: unigram and bigram byte tables. Orange: `TinyLM` after $2{,}000$ steps of SGD, measured below, and after the best tuned runs later in this chapter.](img/mdl-opt-loss-landmarks.svg)

<a id="fig_opt_loss_landmarks" name="fig_opt_loss_landmarks"></a>

We first define the model and plain-SGD factory closures `make_lm`, `sgd`, and `new_seed`:

<a id="test-models-a-first-run-with-minibatch-sgd-1" name="test-models-a-first-run-with-minibatch-sgd-1"></a>

```python
make_lm = lambda: TinyLM(len(data.vocab))
sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr)
new_seed = lambda: random.getrandbits(31)
```

Running `lr_sweep` on `TinyLM` across $\eta \in \\{0.1, 0.5, 2.5\\}$ and plotting the step losses against the uniform-guess baseline $\ln 256$ exhibits the three canonical learning-rate regimes:

<a id="test-models-a-first-run-with-minibatch-sgd-2" name="test-models-a-first-run-with-minibatch-sgd-2"></a>

```python
lm_sgd, _ = lr_sweep(make_lm, sgd, data, lrs=[0.1, 0.5, 2.5], seed=new_seed())
d2l.plot(list(range(1, 2001)),
         list(lm_sgd.values()) + [[math.log(256)] * 2000],
         'step', 'training loss', xscale='log', ylim=[1.5, 6],
         legend=[f'lr {lr:g}' for lr in lm_sgd] + ['uniform guess'],
         legend_loc='outside', figsize=(5, 2.5))
```

* **Too high ($\eta = 2.5$):** Exceeds the local stability threshold $2/L$ after the first step and diverges to `inf` within ten steps.
* **Too low ($\eta = 0.1$):** Descends smoothly but slowly, reaching only $\sim 2.5$ nats/byte (bigram level) at step $2{,}000$.
* **Well-tuned ($\eta = 0.5$):** Experiences brief early transient spikes as the network navigates initial high-curvature regions, then recovers and reaches about $2.1$ nats/byte.

On `FashionCNN`, plain SGD at $\eta = 0.3$ reaches a training loss of $\sim 0.22$ and a held-out test accuracy of $\sim 90\\%$:

<a id="test-models-a-first-run-with-minibatch-sgd-3" name="test-models-a-first-run-with-minibatch-sgd-3"></a>

```python
test_acc = lambda model: evaluate_accuracy(model, fashion.val_dataloader())
cnn_sgd, _ = lr_sweep(FashionCNN, sgd, fashion, lrs=[0.3], seed=new_seed(),
                      evaluate=test_acc, metric='test accuracy')
```

#### Comparison Protocol and Significance Thresholds <a id="comparison-protocol-and-significance-thresholds" name="comparison-protocol-and-significance-thresholds"></a>

Following the Deep Learning Tuning Playbook (Godbole et al., 2023), comparing two optimizers fairly requires treating the learning rate $\eta$ as a **nuisance hyperparameter** that must be swept independently for each method (`lr_sweep` over a log-spaced grid from shared initial weights) rather than comparing two optimizers at an arbitrary shared learning rate (Schmidt et al., 2021). Alongside the minimum loss achieved at each optimizer's best learning rate, we track its **usable learning-rate range** (grid points finishing within $0.15$ nats of the optimum).

Across $5$ independent random seeds at a well-tuned learning rate, the final $100$-step training loss (`final_loss`) and validation loss of `TinyLM` vary over a range of $\sim 0.01\text{--}0.015$ nats, while `FashionCNN` varies by $\sim 0.02$ in training loss and $\sim 1\\%$ in test accuracy. Adopting a conservative $3\times$ range margin, we treat a single-run difference as statistically meaningful only if it exceeds **$0.05$ nats** on `TinyLM` or **$0.06$ training loss ($3\\%$ test accuracy)** on `FashionCNN`; smaller differences are treated as ties unless confirmed across multiple seeds.

### Summary <a id="summary-3" name="summary-3"></a>

Our empirical comparisons pair two complementary neural network benchmarks: `TinyLM` ($470{,}784$ parameters: $90\\%$ 2D projection matrices, $9\\%$ embeddings, and $\lt 1\\%$ 1D vectors), which trains in a single-pass streaming regime on random $64$-byte windows of WikiText-103 so that a $2{,}000$-step run evaluates fresh text on every step, and `FashionCNN` ($421{,}642$ parameters), which trains for $\sim 8.5$ epochs on $256$-image minibatches of Fashion-MNIST and is evaluated by both training loss and held-out test accuracy. Closed-form uniform, unigram, and bigram byte entropies anchor the `TinyLM` loss scale before any training takes place. To separate genuine algorithmic improvements from hyperparameter and seed sensitivity, every comparison sweeps the learning rate $\eta$ independently for each optimizer from identical initial weights, reporting both the optimal loss and the usable learning-rate range against a multi-seed significance threshold of $0.05$ nats on `TinyLM` ($0.06$ loss or $3\\%$ accuracy on `FashionCNN`).

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_test-models-initial-loss" name="ex_test-models-initial-loss"></a>**Initial loss before training.**
    1. If logits $z\_1, \ldots, z\_V$ are drawn i.i.d. from $\mathcal{N}(0, s^2)$ independently of the target, use $\sum\_{i=1}^V e^{z\_i} \approx V \mathbb{E}[e^{z\_i}] = V e^{s^2/2}$ to show that the expected initial cross-entropy is approximately $\ln V + s^2 / 2$.
    1. Given LayerNorm outputs of mean $0$ and variance $1$ and head weights/biases drawn from $\mathcal{U}(-1/\sqrt{128}, 1/\sqrt{128})$, show that $s^2 = 129/384 \approx 1/3$ and $\ln 256 + 1/6 \approx 5.71$ nats, matching the step-$1$ loss of `TinyLM`. What is the initial loss if the head weights and bias are initialized to zero?

1. <a id="ex_test-models-diagnosis" name="ex_test-models-diagnosis"></a>[code] **Diagnosing loss curves on `FashionCNN`.** Train `FashionCNN` with plain SGD across $\eta \in \\{0.003, 0.03, 0.3, 1.0\\}$ and plot the step losses on a logarithmic step axis against the uniform baseline $\ln 10 \approx 2.3026$. For the run that stalls near $\ln 10$, inspect the fraction of dead ReLU activations across a minibatch to explain why gradients vanish.

1. <a id="ex_test-models-edge" name="ex_test-models-edge"></a>[code] **The edge of divergence on `TinyLM`.** Sweep plain SGD on `TinyLM` across $\eta \in \\{0.7, 1.0, 1.4, 2.0\\}$ across $5$ seeds (`lr_sweep(..., verbose=False)`). Record the survival rate, the step at which divergent runs fail, and the lowest surviving loss.

1. <a id="ex_test-models-range" name="ex_test-models-range"></a>[code] **Multi-seed spread and standard error.** ● Run $20$ seeds of `TinyLM` with AdamW ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)) at $\eta = 3 \times 10^{-3}$ (`weight_decay=0`), compare the sample standard deviation $\sigma$ of `final_loss` against the normal range estimator $\text{range}/3.7$, and compute how many seeds $k$ are required to detect a $0.005$-nat difference at two standard errors ($\sigma\sqrt{2/k}$).

1. <a id="ex_test-models-held-out" name="ex_test-models-held-out"></a>[code] **Training loss vs. validation loss and overfitting small corpora.**
    1. Explain why `final_loss` (averaged over the last $100$ training steps) is slightly higher ($0.02\text{--}0.03$ nats) than the post-step-$2000$ validation loss on `TinyLM`, and verify by evaluating the final checkpoint on held-out training windows.
    1. Restrict the corpus to $100{,}000$ bytes via `WikiText103(batch_size=64, num_steps=64, num_train=100000)` ($\sim 80$ epochs in $2{,}000$ steps) and plot training vs. validation loss every $250$ steps (`every=250`).

1. <a id="ex_test-models-landmarks" name="ex_test-models-landmarks"></a>[code] **Count-based $n$-gram landmarks.** Compute the empirical byte unigram entropy ($\sim 3.2$ nats) and add-one smoothed bigram ($\sim 2.5$ nats) and trigram cross-entropies from the first $10^7$ training bytes of `WikiText103` evaluated on the validation split, and compare them against the $2{,}000$-step SGD (about $2.1$ nats) and AdamW ($1.59$ nats, [Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)) losses of `TinyLM`.

[Discussions](https://d2l.discourse.group/t/36884)

## Momentum <a id="sec_momentum" name="sec_momentum"></a>

In [Section 9.1](#sec_gd), we saw why plain gradient descent struggles on an ill-conditioned valley: the steepest curvature $\lambda\_{\max}$ imposes the stability ceiling $\eta \lt  2/\lambda\_{\max}$, forcing the flattest direction $\lambda\_{\min}$ to contract by at most $O(1/\kappa)$ per step, where $\kappa = \lambda\_{\max}/\lambda\_{\min}$ is the condition number. Plain gradient descent is slow because each step relies solely on the instantaneous gradient $\mathbf{g}\_t$. Yet the history of recent gradients carries clear geometric information: along the valley floor, successive gradients point consistently in the same direction, whereas across the steep walls they alternate in sign as the iterate overshoots from side to side.

Polyak (1964) proposed stepping along an exponentially weighted sum of past gradients, called the **velocity**, so that persistent components along flat directions accumulate while oscillating components across steep directions cancel. Analogous to a heavy ball rolling down a trough against friction, **heavy-ball momentum** reduces the worst-case iteration count on a quadratic bowl from $O(\kappa)$ to $O(\sqrt{\kappa})$ at the cost of storing a single velocity buffer per parameter.

In this section, we analyze the velocity recursion, its effective step size and memory timescale, and the $\sqrt{\kappa}$ acceleration law via critical damping. We then test momentum on full-batch softmax regression and minibatch training of `FashionCNN`, introduce Nesterov look-ahead momentum, and establish practical rules for tuning $\beta$ and $\eta$.

<a id="momentum" name="momentum"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="momentum-1" name="momentum-1"></a>

```python
import random
```

### The Momentum Method <a id="the-momentum-method" name="the-momentum-method"></a>

#### Velocity and Effective Step Size <a id="velocity-and-effective-step-size" name="velocity-and-effective-step-size"></a>

Given gradient $\mathbf{g}\_t$ at step $t$ (exact or minibatch), heavy-ball momentum maintains a velocity vector $\mathbf{v}\_t$ initialized at $\mathbf{v}\_0 = \mathbf{0}$ and updates:

$$
\begin{aligned}
\mathbf{v}\_t &= \beta\\, \mathbf{v}\_{t-1} + \mathbf{g}\_t, \\
\mathbf{x}\_{t+1} &= \mathbf{x}\_t - \eta\\, \mathbf{v}\_t,
\end{aligned}
$$

<p align="right">(9.4.1)</p>

<a id="eq_momentum" name="eq_momentum"></a>

where $\beta \in [0, 1)$ is the momentum coefficient ($\beta = 0$ recovers gradient descent). Unrolling the recursion expresses the velocity as an exponentially weighted sum of all past gradients:

$$\mathbf{v}\_t = \sum\_{k=0}^{t-1} \beta^k \mathbf{g}\_{t-k} = \mathbf{g}\_t + \beta\\, \mathbf{g}\_{t-1} + \beta^2\\, \mathbf{g}\_{t-2} + \cdots + \beta^{t-1}\\, \mathbf{g}\_1.$$

Consider what this weighted sum does to the two coordinates of the valley $f(\mathbf{x}) = 0.1 x\_1^2 + 2 x\_2^2$ ($\lambda\_1 = 0.2, \lambda\_2 = 4$) at $\eta = 0.6$—above the plain gradient descent stability limit $2/\lambda\_2 = 0.5$, where plain gradient descent diverges along $x\_2$ by factor $1 - 4(0.6) = -1.4$ per step. Adding momentum $\beta = 0.5$ stabilizes the trajectory and brings both coordinates within $0.01$ of the origin in $20$ steps:

<a id="momentum-the-momentum-method-1" name="momentum-the-momentum-method-1"></a>

```python
h1, h2 = d2l.VALLEY_CURVATURES
f_valley, valley_grad = d2l.f_valley, d2l.valley_grad

def momentum_2d(x1, x2, v1, v2, f_grad, eta, beta):
    g1, g2 = f_grad(x1, x2)
    v1, v2 = beta * v1 + g1, beta * v2 + g2
    return x1 - eta * v1, x2 - eta * v2, v1, v2

d2l.show_trace_2d(f_valley, d2l.train_2d(momentum_2d, valley_grad, eta=0.6,
                                         beta=0.5))
```

Two limiting cases explain why momentum simultaneously accelerates the flat coordinate and stabilizes the steep one:

* **Persistent gradients (flat floor):** When successive gradients remain nearly constant ($\mathbf{g}\_{t-k} \approx \mathbf{g}$), the velocity builds up to $\mathbf{v}\_t \approx (1 + \beta + \beta^2 + \cdots)\mathbf{g} = \frac{1}{1-\beta}\mathbf{g}$, yielding the **effective step size**
  $$\eta\_\textrm{eff} = \frac{\eta}{1-\beta}.$$
* **Alternating gradients (steep walls):** When successive gradients alternate in sign ($\mathbf{g}\_{t-k} \approx (-1)^k \mathbf{g}$), the geometric series sums to $1 - \beta + \beta^2 - \cdots = \frac{1}{1+\beta}$, damped to an effective step size of $\frac{\eta}{1+\beta}$.

Figure: The velocity $v\_t = \beta v\_{t-1} + g\_t$ (blue) for unit gradients… shows both cases for gradients of unit size.

![The velocity $v\_t = \beta v\_{t-1} + g\_t$ (blue) for unit gradients $g\_t$ (gray bars) at $\beta = 0.5$. Left: gradients of the same sign add up, and $v\_t$ approaches $1/(1-\beta) = 2$. Right: gradients of alternating sign largely cancel, and $v\_t$ settles into an oscillation of amplitude $1/(1+\beta) = 2/3$.](img/mdl-opt-momentum-gain.svg)

<a id="fig_opt_momentum_gain" name="fig_opt_momentum_gain"></a>

At $\eta = 0.6$ and $\beta = 0.5$, momentum amplifies progress along the valley floor to $\eta\_{\text{eff}} = 0.6 / 0.5 = 1.2$ while damping oscillations across the steep wall to $0.6 / 1.5 = 0.4 \lt  0.5$. Consequently, the stability ceiling for curvature $\lambda$ rises from $\eta\lambda \lt  2$ to $\eta\lambda \lt  2(1 + \beta)$ (Exercise [Equivalent forms of Nesterov momentum and stability](#ex_momentum-stability)).

#### The Timescale of $\beta$ and Minibatch Noise <a id="subsec_momentum-timescale" name="subsec_momentum-timescale"></a>

Because the weights $1, \beta, \beta^2, \ldots$ sum to $1/(1-\beta)$, the velocity has an effective memory window of $\tau = 1/(1-\beta)$ steps and a half-life of $\log(1/2)/\log\beta$ steps:

<a id="momentum-effective-sample-weight" name="momentum-effective-sample-weight"></a>

```python
print('beta   window   half-life   weight inside the window')
for beta in [0.5, 0.9, 0.99]:
    window = 1 / (1 - beta)
    half_life = np.log(0.5) / np.log(beta)
    inside = 1 - beta ** window
    print(f'{beta:4}   {window:6.0f}   {half_life:9.1f}   {inside:24.2f}')
```

Increasing $\beta$ from $0.9$ to $0.99$ expands both the memory horizon and the effective step size $\eta\_{\text{eff}} = \eta/(1-\beta)$ tenfold (from $10$ steps to $100$ steps).

Under stochastic gradients $\mathbf{g}\_t = \nabla f(\mathbf{x}\_t) + \boldsymbol{\xi}\_t$, does averaging over $1/(1-\beta)$ steps shrink the stationary noise ball of [Section 9.2](#sec_sgd)? No: each noise perturbation $\boldsymbol{\xi}\_t$ enters $\mathbf{v}\_t$ with weight $1$ and decays as $\beta^k$ over subsequent steps, contributing a cumulative displacement of $\eta(1 + \beta + \beta^2 + \cdots)\boldsymbol{\xi}\_t = \eta\_{\text{eff}}\boldsymbol{\xi}\_t$. Thus, at matched effective step size $\eta\_{\text{eff}} = \eta/(1-\beta)$, SGD with and without momentum settle into stationary noise balls of nearly identical variance (Exercise [Momentum under minibatch noise across batch sizes](#ex_momentum-momentum-under-minibatch-noise)). When increasing $\beta$ in a noise-limited run, $\eta$ should therefore be scaled proportional to $1 - \beta$ to hold $\eta\_{\text{eff}}$ constant.

### Acceleration and Critical Damping <a id="subsec_momentum_acceleration" name="subsec_momentum_acceleration"></a>

What choice of $(\eta, \beta)$ is optimal on a quadratic with eigenvalues $\lambda\_{\min} \le \cdots \le \lambda\_{\max}$ and condition number $\kappa = \lambda\_{\max}/\lambda\_{\min}$? Polyak (1964) proved that setting

$$
\eta^\star = \frac{4}{\left(\sqrt{\lambda\_{\max}} + \sqrt{\lambda\_{\min}}\right)^2},
\qquad
\beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{2}
$$

<p align="right">(9.4.2)</p>

<a id="eq_momentum-optimal" name="eq_momentum-optimal"></a>

achieves the worst-case per-step contraction factor

$$\rho^\star = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}},$$

reducing the steps needed to reach relative accuracy $\epsilon$ from $\frac{\kappa}{2}\log(1/\epsilon)$ to $\frac{\sqrt{\kappa}}{2}\log(1/\epsilon)$ ([Momentum and Acceleration](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-momentum-acceleration)).

To see why the contraction factor equals $\sqrt{\beta^\star}$, substitute $\eta v\_t = x\_t - x\_{t+1}$ into the 1D velocity update along an eigenvector of curvature $\lambda$ to obtain the second-order linear recurrence

$$x\_{t+1} = (1 + \beta - \eta\lambda)\\, x\_t - \beta\\, x\_{t-1},$$

<p align="right">(9.4.3)</p>

<a id="eq_momentum-recurrence" name="eq_momentum-recurrence"></a>

whose characteristic polynomial is $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$. By Vieta's formulas, the product of the two roots is $z\_1 z\_2 = \beta$. Whenever the discriminant $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta$ is non-positive (which occurs for all $\beta \ge \beta\_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$), the roots form a complex-conjugate pair of identical modulus $|z\_1| = |z\_2| = \sqrt{\beta}$, independent of the curvature $\lambda$ (Figure: Per-step contraction factor of heavy-ball momentum along curvature…).

![Per-step contraction factor of heavy-ball momentum along curvature $\lambda$ as a function of $\beta$. Convergence is fastest at the critical damping threshold $\beta\_\textrm{c} = (1 - \sqrt{\eta\lambda})^2$; below $\beta\_\textrm{c}$ the mode is overdamped, while above $\beta\_\textrm{c}$ it oscillates with modulus $\sqrt{\beta}$.](img/mdl-opt-critical-damping.svg)

<a id="fig_opt_critical_damping" name="fig_opt_critical_damping"></a>

The optimal parameters [Eq. 9.4.2](#eq_momentum-optimal) equate the critical damping thresholds of the flattest and steepest eigenvalues, $(1 - \sqrt{\eta^\star\lambda\_{\min}})^2 = (\sqrt{\eta^\star\lambda\_{\max}} - 1)^2 = \beta^\star$, critically damping both extreme modes while ensuring that every intermediate eigenvalue $\lambda \in [\lambda\_{\min}, \lambda\_{\max}]$ lies in the underdamped complex-root regime and contracts at rate $\sqrt{\beta^\star}$.

On our valley ($\kappa = 20$), [Eq. 9.4.2](#eq_momentum-optimal) yields $\eta^\star \approx 0.668, \beta^\star \approx 0.403$, reducing the asymptotic contraction factor from $0.905$ to $\sqrt{\beta^\star} \approx 0.635$ and cutting the steps to reach $10^{-6}$ relative error from $139$ down to $40$:

<a id="momentum-acceleration-and-damping-1" name="momentum-acceleration-and-damping-1"></a>

```python
def steps_to(tol, eta, beta, steps=400):
    """Steps after which |x1|, |x2| stay below tol times their start."""
    x1, x2, v1, v2, last = -5.0, -2.0, 0.0, 0.0, 0
    for t in range(1, steps + 1):
        x1, x2, v1, v2 = momentum_2d(x1, x2, v1, v2, valley_grad, eta, beta)
        if abs(x1) > 5 * tol or abs(x2) > 2 * tol:
            last = t
    return last + 1

def contraction(eta, beta):
    return max(abs(np.roots([1, -(1 + beta - eta * lam), beta])).max()
               for lam in (h1, h2))

eta_opt = 4 / (np.sqrt(h2) + np.sqrt(h1)) ** 2
beta_opt = ((np.sqrt(h2 / h1) - 1) / (np.sqrt(h2 / h1) + 1)) ** 2
print('  eta   beta   factor   steps to 1%   steps to 1e-6')
for eta, beta in [(2 / (h1 + h2), 0), (0.6, 0.5), (eta_opt, beta_opt),
                  (0.3, 0.8)]:
    print(f'{eta:5.3f}  {beta:5.3f}  {contraction(eta, beta):7.3f}  '
          f'{steps_to(1e-2, eta, beta):12d}  {steps_to(1e-6, eta, beta):14d}')
```

Notice the fourth row ($\eta = 0.3, \beta = 0.8$): choosing $\beta$ well above the critical threshold $\beta\_{\text{c}}$ leaves both coordinates underdamped with modulus $\sqrt{0.8} \approx 0.894$, causing the trajectory to overshoot and ring around the origin:

<a id="momentum-acceleration-and-damping" name="momentum-acceleration-and-damping"></a>

```python
d2l.show_trace_2d(f_valley, d2l.train_2d(momentum_2d, valley_grad, eta=0.3,
                                         beta=0.8))
```

### Momentum on Data <a id="momentum-on-data" name="momentum-on-data"></a>

Our analysis predicts two distinct regimes when training on data:

1. **Curvature-limited regime (accurate gradients, large $\kappa$):** Momentum permits a larger effective step $\eta\_{\text{eff}}$ and reduces the required iteration count by a large factor.
2. **Noise-limited regime (small minibatches):** The stationary noise floor is governed by $\eta\_{\text{eff}} = \eta/(1-\beta)$, so adding $\beta = 0.9$ shifts the optimal learning rate down by a factor of $1 - \beta = 0.1$ while achieving comparable convergence speed.

We verify both regimes on Fashion-MNIST by comparing $\beta = 0$ and $\beta = 0.9$ on (1) full-batch softmax regression ($b = 60{,}000$, exact gradients, ill-conditioned due to non-negative pixel intensities) and (2) `FashionCNN` ([The Image Classifier FashionCNN](#subsec_fashioncnn)) with small minibatches ($b = 32$). First we preload the normalized Fashion-MNIST tensors onto the accelerator inside an in-memory `Batches` loader:

<a id="momentum-momentum-on-a-network-1" name="momentum-momentum-on-a-network-1"></a>

```python
fashion = d2l.FashionMNIST()
X = fashion.train.data[:, None].to(d2l.try_gpu()) / 255  # NCHW
y = fashion.train.targets.to(d2l.try_gpu())

class Batches:
    """The examples X, y on the GPU, in a new random order on every pass."""
    def __init__(self, X, y, batch_size):
        self.X, self.y, self.batch_size = X, y, batch_size

    def train_dataloader(self):
        order = torch.randperm(len(self.y), device=self.y.device)
        return ((self.X[i], self.y[i])
                for i in order.view(-1, self.batch_size))
```

Next we define the zero-initialized linear `softmax_regression` model and the momentum-parameterized SGD constructor `make_sgd(beta)`:

<a id="momentum-momentum-on-data-1" name="momentum-momentum-on-data-1"></a>

```python
def softmax_regression():
    """A linear layer from the pixels to the logits, starting at zero."""
    net = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))
    nn.init.zeros_(net[1].weight)
    nn.init.zeros_(net[1].bias)
    return net

make_sgd = lambda beta: lambda model, lr: torch.optim.SGD(
    model.parameters(), lr, momentum=beta)
new_seed = lambda: random.getrandbits(31)
```

We now sweep `d2l.lr_sweep` across `grids` for both models at $\beta \in \\{0.0, 0.9\\}$, recording each configuration's best learning rate, steps to reach its target loss, and final loss:

<a id="momentum-momentum-on-a-network-2" name="momentum-momentum-on-a-network-2"></a>

```python
# Model, batch size, steps, target loss
setups = {'softmax regression': (softmax_regression, 60000, 1000, 0.5),
          'FashionCNN': (d2l.FashionCNN, 32, 3000, 0.3)}
grids = {('softmax regression', 0.0): [0.0625, 0.125, 0.25, 0.5, 1],
         ('softmax regression', 0.9): [0.1, 0.2, 0.4, 0.8],
         ('FashionCNN', 0.0): [0.05, 0.1, 0.2, 0.4],
         ('FashionCNN', 0.9): [0.005, 0.01, 0.02, 0.04]}
best = {}
for (name, beta), lrs in grids.items():
    make_model, b, num_steps, target = setups[name]
    curves, _ = d2l.lr_sweep(make_model, make_sgd(beta), Batches(X, y, b),
                             lrs, new_seed(), num_steps, verbose=False)
    best[name, beta] = min(lrs, key=lambda lr: d2l.final_loss(curves[lr]))
    c = curves[best[name, beta]]
    print(f'{name:<18}  beta={beta}  best lr {best[name, beta]:<5g}  steps to '
          f'{target}: {d2l.steps_to_reach(c, target)}  final loss '
          f'{d2l.final_loss(c):.3f}')
```

Both predictions hold quantitatively:

* On full-batch **softmax regression**, adding momentum $\beta = 0.9$ increases the optimal learning rate from $\eta = 0.125$ to $\eta = 0.4$ ($\eta\_{\text{eff}} = 4.0$, a $32\times$ larger effective step), cutting the steps needed to reach loss $0.5$ by more than $6\times$ ($625 \to 100$ steps) and lowering the final loss from $0.472$ to $0.365$.
* On small-batch **`FashionCNN`** ($b = 32$), the run is noise-limited: the optimal learning rate drops from $\eta \approx 0.1$–$0.2$ at $\beta = 0$ to $\eta \approx 0.02$–$0.04$ at $\beta = 0.9$ (a factor of $5$–$10$ that keeps the effective step $\eta\_{\text{eff}}$ within one step of the factor-of-two grid of its $\beta = 0$ value), and both configurations reach loss $0.3$ and final losses of $0.26$–$0.30$ within the single-seed variation of [Section 9.3](#sec_test_models).

### Nesterov Momentum <a id="nesterov-momentum" name="nesterov-momentum"></a>

In the underdamped run ($\eta = 0.3, \beta = 0.8$), heavy-ball momentum overshot the minimum because it evaluated the gradient at the current position $\mathbf{x}\_t$ rather than at the point where the velocity was about to carry it. Nesterov (1983) proposed evaluating the gradient at the **look-ahead point** $\mathbf{x}\_t - \eta\beta\mathbf{v}\_{t-1}$ (Figure: One step of heavy-ball versus Nesterov momentum from the same iterate…):

$$
\begin{aligned}
\mathbf{v}\_t &= \beta\\, \mathbf{v}\_{t-1} + \nabla f(\mathbf{x}\_t - \eta \beta\\, \mathbf{v}\_{t-1}), \\
\mathbf{x}\_{t+1} &= \mathbf{x}\_t - \eta\\, \mathbf{v}\_t.
\end{aligned}
$$

<p align="right">(9.4.4)</p>

<a id="eq_nesterov" name="eq_nesterov"></a>

![One step of heavy-ball versus Nesterov momentum from the same iterate and velocity. Heavy-ball evaluates the gradient at $\mathbf{x}\_t$ and overshoots; Nesterov evaluates the gradient at the look-ahead point $\mathbf{x}\_t - \eta\beta\mathbf{v}\_{t-1}$, applying an immediate restoring correction.](img/mdl-opt-nesterov-lookahead.svg)

<a id="fig_opt_nesterov_lookahead" name="fig_opt_nesterov_lookahead"></a>

Evaluating the gradient at the look-ahead point introduces anticipatory damping that suppresses steep-direction oscillations. The guarantees are also broader than those of heavy-ball momentum. With the constant $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$, Nesterov momentum attains the $\sqrt{\kappa}$ rate on every smooth, strongly convex function, not only on quadratics. With the increasing schedule $\beta\_t = (t-1)/(t+2)$, it achieves the optimal $O(1/t^2)$ convergence rate on general smooth convex objectives (Nesterov, 2018) ([Momentum and Acceleration](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-momentum-acceleration)). We use a constant $\beta$ here:

<a id="momentum-nesterov-momentum-1" name="momentum-nesterov-momentum-1"></a>

```python
def nesterov_2d(x1, x2, v1, v2, f_grad, eta, beta):
    g1, g2 = f_grad(x1 - eta * beta * v1,  # Gradient at the look-ahead
                    x2 - eta * beta * v2)  # point, not at (x1, x2)
    v1, v2 = beta * v1 + g1, beta * v2 + g2
    return x1 - eta * v1, x2 - eta * v2, v1, v2

d2l.show_trace_2d(f_valley, d2l.train_2d(nesterov_2d, valley_grad, eta=0.3,
                                         beta=0.8))
```

In practice, $\beta = 0.9$ is a robust default across most architectures, with the learning rate tuned via the effective step $\eta\_{\text{eff}} = \eta/(1-\beta)$. However, momentum still applies a single scalar step size to all coordinates. When gradient scales differ by orders of magnitude across layers, as in Transformers, we need per-coordinate adaptive scaling ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)).

### Summary <a id="summary-4" name="summary-4"></a>

Heavy-ball momentum updates parameters along an exponentially decaying velocity $\mathbf{v}\_t = \beta\mathbf{v}\_{t-1} + \mathbf{g}\_t$ with memory horizon $1/(1-\beta)$, amplifying persistent gradient directions to an effective step $\eta\_{\text{eff}} = \eta/(1-\beta)$ while damping sign-alternating directions to $\eta/(1+\beta)$ and raising the stability ceiling to $\eta\lambda \lt  2(1+\beta)$. On a quadratic bowl with condition number $\kappa$, critically damping the extreme eigenvalues at $(\eta^\star, \beta^\star)$ lowers the iteration complexity from $O(\kappa)$ to $O(\sqrt{\kappa})$. Nesterov momentum evaluates the gradient at the look-ahead point $\mathbf{x}\_t - \eta\beta\mathbf{v}\_{t-1}$, providing anticipatory damping that suppresses underdamped ringing and extends acceleration to general smooth convex functions. Under minibatch noise, momentum preserves the stationary noise ball at matched effective step $\eta\_{\text{eff}} = \eta/(1-\beta)$, yielding large speedups in curvature-limited regimes while requiring $\eta \propto 1 - \beta$ in noise-limited regimes.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_momentum-momentum-learning-rate-together" name="ex_momentum-momentum-learning-rate-together"></a>[code] **Momentum and learning rate grid.** Run `momentum_2d` on `f_valley` across $\beta \in \\{0, 0.25, 0.5, 0.8\\}$ and $\eta \in \\{0.1, 0.3, 0.6, 1.0\\}$ for up to $1{,}000$ steps. Tabulate the steps required to reach $\\|\mathbf{x}\_t\\| \le 10^{-3}$ (or divergence) and compare the empirical optimum at each $\eta$ against $\beta^\star$ [Eq. 9.4.2](#eq_momentum-optimal) and $\beta\_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$.

1. <a id="ex_momentum-velocity-noise" name="ex_momentum-velocity-noise"></a>**Velocity noise-to-signal ratio.** For $\mathbf{g}\_t = \mathbf{g} + \boldsymbol{\xi}\_t$ with i.i.d. zero-mean noise of variance $\sigma^2$ per coordinate, show that $\mathbf{v}\_t$ in [Eq. 9.4.1](#eq_momentum) has stationary mean $\mathbf{g}/(1-\beta)$ and stationary variance $\sigma^2/(1-\beta^2)$, reducing the velocity's noise-to-signal ratio by $\sqrt{(1-\beta)/(1+\beta)}$.

1. **Equivalent forms of Nesterov momentum and stability.**
    1. <a id="ex_momentum-two-forms-nesterov-momentum" name="ex_momentum-two-forms-nesterov-momentum"></a>Show by induction that the library form $\mathbf{v}\_t = \beta\mathbf{v}\_{t-1} + \nabla f(\mathbf{y}\_t)$, $\mathbf{y}\_{t+1} = \mathbf{y}\_t - \eta(\nabla f(\mathbf{y}\_t) + \beta\mathbf{v}\_t)$ produces the exact same velocities as [Eq. 9.4.4](#eq_nesterov) with $\mathbf{y}\_t = \mathbf{x}\_t - \eta\beta\mathbf{v}\_{t-1}$.
    1. <a id="ex_momentum-stability" name="ex_momentum-stability"></a>Prove from [Eq. 9.4.3](#eq_momentum-recurrence) that both roots of $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ lie strictly inside the unit circle for $0 \le \beta \lt  1$ if and only if $0 \lt  \eta\lambda \lt  2(1+\beta)$.

1. <a id="ex_momentum-averaged-form" name="ex_momentum-averaged-form"></a>**The exponentially averaged momentum form.** Compare [Eq. 9.4.1](#eq_momentum) against the normalized EMA form $\mathbf{m}\_t = \beta\mathbf{m}\_{t-1} + (1-\beta)\mathbf{g}\_t$, $\mathbf{x}\_{t+1} = \mathbf{x}\_t - \alpha\mathbf{m}\_t$ used in Adam ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)). Show that $\mathbf{m}\_t = (1-\beta)\mathbf{v}\_t$, so both trajectories coincide when $\alpha = \eta/(1-\beta) = \eta\_{\text{eff}}$.

1. <a id="ex_momentum-momentum-under-minibatch-noise" name="ex_momentum-momentum-under-minibatch-noise"></a>[code] **Momentum under minibatch noise across batch sizes.** ●
    1. On $f(x) = \frac{\lambda}{2}x^2$ with noisy gradient $g\_t = \lambda x\_t + \xi\_t$, compare the stationary iterate variance of plain SGD at step size $\alpha$ against momentum ($\beta = 0.9$) at $\eta = (1-\beta)\alpha$ for $\alpha\lambda \in \\{0.05, 0.2\\}$.
    1. Train `d2l.FashionCNN` for $1{,}000$ steps at batch sizes $b \in \\{32, 500, 6000\\}$ with $\beta \in \\{0, 0.9\\}$ at matched effective step $\eta/(1-\beta) = 0.2$, then sweep $\eta$ at $b = 6000$ to verify that momentum accelerates training once the batch size is large enough to enter the curvature-limited regime.

[Discussions](https://d2l.discourse.group/t/1070)

