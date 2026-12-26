# Optimization Algorithms <a id="chap_optimization" name="chap_optimization"></a>

## Table of Contents

- [Landscapes and Gradient Descent](#sec_gd)
  - [Optimization Landscapes and the Condition Number](#sec_optimization-intro)
  - [Critical Points, Saddle Points, and Plateaus](#subsec_opt-intro-saddles)
  - [The Descent Guarantee and Stability of Minima](#subsec_gd-local-minima)
  - [The Edge of Stability](#subsec_gd-edge-of-stability)
  - [Newton's Method and Preconditioning](#subsec_gd-preconditioning)
    - [Second-Order Steps and Newton's Method](#subsec_gd-newton)
    - [Diagonal Preconditioning](#diagonal-preconditioning)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Stochastic and Minibatch Gradient Descent](#sec_sgd)
  - [Stochastic Gradient Descent](#stochastic-gradient-descent)
    - [Sampled Gradients and the Valley](#sampled-gradients-and-the-valley)
    - [The Noise Ball](#the-noise-ball)
    - [Decreasing Learning Rates](#decreasing-learning-rates)
  - [Minibatches](#sec_minibatch_sgd)
    - [Gradient Variance and Batch Size](#subsec_sgd-variance)
    - [The Excess Loss on Data](#subsec_sgd-where-stops)
    - [Sampling without Replacement](#sampling-without-replacement)
    - [Batch Size and Hardware Throughput](#batch-size-and-hardware-throughput)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Two Test Models](#sec_test_models)
  - [The Language Model TinyLM](#subsec_tinylm)
    - [Architecture and Parameter Groups](#architecture-and-parameter-groups)
  - [The Image Classifier FashionCNN](#subsec_fashioncnn)
  - [Training Harness and Evaluation Helpers](#training-harness-and-evaluation-helpers)
  - [Baseline Minibatch SGD Runs and Experimental Protocol](#baseline-minibatch-sgd-runs-and-experimental-protocol)
    - [Comparison Protocol and Significance Thresholds](#comparison-protocol-and-significance-thresholds)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Momentum](#sec_momentum)
  - [The Momentum Method](#the-momentum-method)
    - [Velocity and Effective Step Size](#velocity-and-effective-step-size)
    - [The Timescale of $\beta$ and Minibatch Noise](#subsec_momentum-timescale)
  - [Acceleration and Critical Damping](#subsec_momentum_acceleration)
  - [Momentum on Data](#momentum-on-data)
  - [Nesterov Momentum](#nesterov-momentum)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Adam and AdamW](#sec_adam)
  - [Per-Coordinate Adaptive Learning Rates](#per-coordinate-adaptive-learning-rates)
    - [AdaGrad and RMSProp](#adagrad-and-rmsprop)
    - [Adam and Bias Correction](#adam-and-bias-correction)
  - [Adam on a Language Model](#adam-on-a-language-model)
    - [Gradient Scales and Comparison with SGD on `TinyLM`](#subsec_adam-where-wins)
    - [Role of $\epsilon$ and Limits of the Second-Moment Estimate](#subsec_adam-variance-estimate)
  - [Decoupled Weight Decay (AdamW)](#sec_adamw)
    - [Coupled $\ell_2$ Regularization vs. Decoupled Weight Decay](#coupled-2-regularization-vs-decoupled-weight-decay)
    - [The Timescale of Decay and Equilibrium Norm](#subsec_wd-at-scale)
    - [Parameters Exempt from Weight Decay and Optimizer State Memory](#subsec_adamw-what-not-to-decay)
    - [Optimizer State Memory](#subsec_adamw-memory)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Muon](#sec_muon)
  - [Norms and Steepest Descent](#norms-and-steepest-descent)
    - [Steepest Descent in a Norm Ball](#steepest-descent-in-a-norm-ball)
    - [Matrices and the Spectral Norm](#matrices-and-the-spectral-norm)
    - [Connection to Matrix Preconditioners (Shampoo) and Parameter Partitioning](#connection-to-matrix-preconditioners-shampoo-and-parameter-partitioning)
  - [Orthogonalization by Newton–Schulz](#subsec_muon-newton-schulz)
  - [Muon from Scratch](#muon-from-scratch)
    - [The Update and RMS Alignment](#the-update-and-rms-alignment)
    - [Parameter Groups and Hybrid Optimizer](#subsec_muon-parameter-groups)
    - [Comparison with AdamW](#subsec_muon-comparison)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Schedules](#sec_scheduler)
  - [Learning-Rate Decay on the Noisy Valley](#subsec_scheduler-valley)
  - [Decay Shapes on a Language Model](#subsec_scheduler-decay-shapes)
  - [Learning-Rate Warmup](#subsec_scheduler-warmup)
  - [Warmup–Stable–Decay (WSD) and Checkpoint Branching](#warmupstabledecay-wsd-and-checkpoint-branching)
    - [Branching Off the Plateau](#subsec_scheduler-branching)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Batch Size](#sec_batch_size)
  - [The Gradient-Noise Scale](#the-gradient-noise-scale)
    - [Signal, Noise, and a Two-Batch Estimator](#subsec_batch-size-estimator)
  - [Batch Size, Step Efficiency, and Learning-Rate Scaling](#batch-size-step-efficiency-and-learning-rate-scaling)
    - [Optimal Step Size and the Efficiency Frontier](#optimal-step-size-and-the-efficiency-frontier)
    - [Linear vs. Square-Root Learning-Rate Scaling](#subsec_batch-size-limits)
  - [Empirical Verification: Steps to Target and Scaling Rules](#subsec_batch-size-steps)
    - [Practical Procedure for Selecting Batch Size](#practical-procedure-for-selecting-batch-size)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)
- [Scaling Up](#sec_scaling)
  - [Learning Rate and Width Under Standard Parametrization](#learning-rate-and-width-under-standard-parametrization)
    - [A Family of Widths and Learning-Rate Drift](#subsec_scaling-sweep)
    - [Optimal Learning Rate Drift on the First Adam Step](#optimal-learning-rate-drift-on-the-first-adam-step)
  - [Maximal Update Parametrization ($\mu\text{P}$)](#maximal-update-parametrization)
    - [The $\mu\text{P}$ Scaling Rules](#the-scaling-rules)
    - [The Coordinate Check and Learning-Rate Transfer](#subsec_scaling-coord-check)
  - [Extensions to Transformers and Spectral Optimizers](#extensions-to-transformers-and-spectral-optimizers)
    - [$\mu\text{P}$ Rules for a Transformer](#rules-for-a-transformer)
    - [The Spectral Scaling Condition and Muon](#the-spectral-scaling-condition-and-muon)
    - [Depth, Weight Decay, and Finite Size](#subsec_scaling-depth)
  - [Summary](#summary-9)
  - [Exercises](#exercises-9)
- [Practice](#sec_practice)
  - [Gradient Clipping and Spike Recovery](#gradient-clipping-and-spike-recovery)
    - [Clipping as a Guard vs. a Constant Brake](#subsec_practice-nan)
    - [Clipping Under AdamW and Operational Spike Recovery](#subsec_practice-spikes)
  - [Weight Averaging (EMA)](#subsec_practice-weight-averaging)
  - [A Worked End-to-End Configuration](#a-worked-end-to-end-configuration)
  - [Summary](#summary-10)
  - [Exercises](#exercises-10)
- [Further Reading](#sec_optimization-further-reading)
  - [Foundational Textbooks, Surveys, and Playbooks](#foundational-textbooks-surveys-and-playbooks)
  - [The Loss Surface](#the-loss-surface)
    - [Visualizing High-Dimensional Loss Landscapes and Mode Connectivity](#subsec_optimization-fr-connected-minima)
    - [Flat Minima and Sharpness-Aware Minimization (SAM)](#subsec_optimization-fr-flat-minima)
  - [Classical Second-Order and Variance-Reduced Methods](#classical-second-order-and-variance-reduced-methods)
    - [Quasi-Newton, Line Search, and Trust-Region Methods](#subsec_optimization-fr-quasi-newton)
    - [Hessian-Free and Saddle-Free Newton Methods](#subsec_optimization-fr-hessian-free)
    - [Stochastic Convergence Rates and Variance Reduction](#stochastic-convergence-rates-and-variance-reduction)
  - [Matrix and Structural Optimizers](#matrix-and-structural-optimizers)
  - [Schedules, Averaging, and Large-Scale Benchmarks](#schedules-averaging-and-large-scale-benchmarks)

Every deep network in the preceding chapters was trained with a standard recipe—such as minibatch SGD with momentum $0.9$, or AdamW with linear warmup and cosine decay ([Section 7.6](12_chapter_convolutional-modern.md#sec_training_recipes)). When a training run diverges to `nan`, we lower the learning rate; when progress stalls, we adjust the schedule or batch size. This chapter opens the black box of the optimizer to answer three practical questions: what determines the largest safe learning rate and the speed of convergence below it, how does each component of a modern training recipe reshape the update step, and how must those hyperparameters scale as models and batch sizes grow?

Gradient descent itself predates modern computing: Augustin-Louis Cauchy proposed it in 1847 to compute planetary orbits, and in 1951 Herbert Robbins and Sutton Monro analyzed root-finding under noisy observations with decaying step sizes. Across both classical and modern settings, two fundamental obstacles limit any gradient-based optimizer:

1. **Ill-conditioning (uneven curvature):** When the loss surface curves sharply in some directions and gently in others, a learning rate small enough to remain stable along the steepest direction makes painfully slow progress along the flattest directions.
2. **Gradient noise:** Because gradients are estimated from finite minibatches rather than the full dataset, every update carries sampling variance that prevents constant-step-size iterates from settling at a minimum.

![The two obstacles on a valley whose curvature is $20$ times larger across than along ($\kappa = 20$). Left: gradient descent zig-zags across the steep direction and creeps along the flat one. Right: with noisy gradients and a constant step size, the iterates reach the minimum but never settle; they wander inside a noise ball (dashed ellipse: two standard deviations).](img/mdl-opt-two-obstacles.svg)

<a id="fig_opt_two_obstacles" name="fig_opt_two_obstacles"></a>

[Figure: The two obstacles on a valley whose curvature is $20$ times larger…](#fig_opt_two_obstacles) shows both obstacles on the same two-dimensional valley. Every design choice in a modern optimizer targets one of them through three levers:

* **Step direction:** Momentum ([Section 9.4](#sec_momentum)), adaptive coordinate-wise methods such as Adam and AdamW ([Section 9.5](#sec_adam)), and matrix-level orthogonalized methods such as Muon ([Section 9.6](#sec_muon)) replace the raw gradient with a preconditioned or smoothed direction that travels faster along ill-conditioned valleys.
* **Step-size schedule:** Learning-rate warmup, cosine or linear decay, and warmup–stable–decay (WSD) schedules ([Section 9.7](#sec_scheduler)) navigate the trade-off between rapid early traversal and low final noise.
* **Minibatch size and scaling:** The critical batch size ([Section 9.8](#sec_batch_size)) determines when larger minibatches stop reducing the number of optimization steps, while Maximal Update Parametrization ($\mu\text{P}$, [Section 9.9](#sec_scaling)) allows learning rates tuned on a small proxy model to transfer directly to much wider networks.

We develop each method by pairing an analytical model (a two-dimensional quadratic valley with condition number $\kappa = 20$) with systematic empirical measurements on two neural network benchmarks introduced in [Section 9.3](#sec_test_models): the convolutional classifier `FashionCNN` and the byte-level Transformer language model `TinyLM`. Finally, [Section 9.10](#sec_practice) combines gradient clipping, weight averaging, and hyperparameter scaling into an end-to-end protocol for configuring and diagnosing large-scale training runs.

This chapter assumes familiarity with gradients, eigenvalues of symmetric matrices, and basic minibatch SGD ([Minibatch Stochastic Gradient Descent](07_chapter_linear-regression.md#subsec_linear-regression-minibatch-sgd)). We give concise derivations where they directly guide hyperparameter choices and defer longer mathematical proofs to [Chapter 35](32_chapter_mdl-optimization.md#chap_mdl-optimization). Annotated references to textbooks, papers, and practitioner playbooks are collected in [Further Reading](#sec_optimization-further-reading).

## Landscapes and Gradient Descent <a id="sec_gd" name="sec_gd"></a>

Underneath their differences in momentum, adaptive preconditioning, or learning-rate schedules, all standard deep learning optimizers iterate the same fundamental operation: evaluate the gradient of the loss and step in the opposite direction. Why does that step make rapid progress on some objective functions and crawl on others, and why does increasing the learning rate beyond a threshold cause sudden divergence?

A network with $d$ parameters defines an empirical risk $f: \mathbb{R}^d \to \mathbb{R}$ over a $d$-dimensional parameter vector $\mathbf{x}$. While generalization ultimately depends on the expected risk on unseen data ([Training Error and Generalization Error](07_chapter_linear-regression.md#subsec_empirical-risk-and-risk)), the primary task of an optimization algorithm is to reduce the empirical objective $f(\mathbf{x})$ as quickly and reliably as possible. Traditional accounts of non-convex optimization often emphasize the danger of getting trapped in poor local minima. In high-dimensional neural networks, however, two other geometric features dominate training dynamics: **ill-conditioning** (large disparities in curvature across different directions) and **saddle points**.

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

$$f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2,$$

<p align="right">(9.1.1)</p>

<a id="eq_opt-intro-valley" name="eq_opt-intro-valley"></a>

whose unique minimum lies at the origin. The second derivative (curvature) is $\lambda_1 = 0.2$ along the flat axis $x_1$ and $\lambda_2 = 4$ along the steep axis $x_2$, producing elongated elliptical level sets that form a narrow valley.

Gradient descent with learning rate $\eta > 0$ updates the iterate via $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$. Because $\nabla f(\mathbf{x}) = (0.2 x_1, 4 x_2)$, the two coordinates decouple and evolve multiplicatively on each step:

$$
\begin{aligned}
x_1 &\leftarrow (1 - 0.2\eta)\, x_1, \\
x_2 &\leftarrow (1 - 4\eta)\, x_2.
\end{aligned}
$$

Each coordinate places a competing constraint on $\eta$:

* **Stability ceiling (steep direction):** The steep coordinate $x_2$ contracts if and only if $|1 - 4\eta| < 1$, which imposes the hard stability ceiling $\eta < 0.5$.
* **Convergence pace (flat direction):** For any stable step size $\eta < 0.5$, the flat contraction factor satisfies $1 - 0.2\eta > 0.9$, meaning that each step removes less than $10\%$ of the remaining error along $x_1$.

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

At $\eta = 0.45$, just below the stability ceiling, the steep multiplier is $1 - 4(0.45) = -0.8$, so $x_2$ overshoots the valley floor and flips sign on every step while shrinking by $20\%$ in magnitude. Meanwhile, the flat multiplier is $1 - 0.2(0.45) = 0.91$, so after $30$ steps from $(-5, -2)$ the flat coordinate still remains near $-5 \times 0.91^{30} \approx -0.3$.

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

Sweeping $\eta$ across $(0, 0.5]$ shows how the overall convergence time (measured by the number of steps required to bring both coordinates within $1\%$ of their initial distance from the origin) depends on balancing these two factors:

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

The optimal step size equates the magnitudes of the flat and steep multipliers, $1 - 0.2\eta = -(1 - 4\eta)$, yielding $\eta^\star = 2 / 4.2 \approx 0.476$, where both factors have magnitude $0.905$ and convergence to $1\%$ takes $47$ steps. Notice the sharp asymmetry near the stability threshold: dropping slightly below $\eta^\star$ to $\eta = 0.45$ costs only two extra steps ($49$), whereas pushing slightly above to $\eta = 0.49$ more than doubles the step count ($113$).

This analysis extends immediately to any $d$-dimensional positive-definite quadratic $f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x}$ with symmetric Hessian $\mathbf{H} \succ \mathbf{0}$. Expanding $\mathbf{x} = \sum_{i=1}^d c_i \mathbf{v}_i$ in the orthonormal eigenbasis of $\mathbf{H}$ (where $\mathbf{H}\mathbf{v}_i = \lambda_i \mathbf{v}_i$ and $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}$) decouples the gradient descent step along each eigenvector:

$$(\mathbf{I} - \eta\mathbf{H}) \sum_{i=1}^d c_i \mathbf{v}_i = \sum_{i=1}^d (1 - \eta\lambda_i)\, c_i \mathbf{v}_i.$$

Stability requires $|1 - \eta\lambda_i| < 1$ for all $i$, which is governed by the largest eigenvalue:

$$\eta < \frac{2}{\lambda_{\max}}.$$

Subject to this ceiling, progress along the flattest eigenvector $\mathbf{v}_1$ depends only on the **condition number**

$$\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}.$$

Rescaling the objective $f$ by a constant $c > 0$ multiplies all eigenvalues by $c$ and divides the stable learning rate by $c$, leaving the trajectory invariant; the dimensionless ratio $\kappa$ captures the intrinsic geometric difficulty of the surface. Balancing the extreme contraction factors $1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})$ gives the optimal constant learning rate $\eta^\star = 2 / (\lambda_{\min} + \lambda_{\max})$ and worst-case per-step contraction factor $(\kappa - 1)/(\kappa + 1) \approx 1 - 2/\kappa$ ([The Quadratic Model and the Condition Number](32_chapter_mdl-optimization.md#subsec_mdl-quadratic-model)). Reducing the error by a factor $\epsilon$ therefore requires

$$t \approx \frac{\kappa}{2} \log \frac{1}{\epsilon}$$

steps. On our valley ($\kappa = 4 / 0.2 = 20$, $\epsilon = 0.01$), this formula predicts $10 \log 100 \approx 46$ steps, matching the $47$ steps observed above. Because $t$ scales linearly with $\kappa$, no scalar learning rate can overcome ill-conditioning; accelerating convergence requires changing the update direction itself.

### Critical Points, Saddle Points, and Plateaus <a id="subsec_opt-intro-saddles" name="subsec_opt-intro-saddles"></a>

Unlike a convex quadratic bowl, a neural network loss surface is non-convex and possesses many **critical points** where $\nabla f(\mathbf{x}) = \mathbf{0}$, as well as **plateaus** where $\|\nabla f(\mathbf{x})\|$ is vanishingly small. At any critical point of a twice-differentiable function $f: \mathbb{R}^d \to \mathbb{R}$, the eigenvalues of the Hessian $\mathbf{H} = \nabla^2 f(\mathbf{x})$ classify the local geometry:

* **Local minimum:** all $d$ eigenvalues are strictly positive ($\mathbf{H} \succ \mathbf{0}$).
* **Local maximum:** all $d$ eigenvalues are strictly negative ($\mathbf{H} \prec \mathbf{0}$).
* **Saddle point:** $\mathbf{H}$ has both positive and negative eigenvalues, curving upward along some eigenvectors and downward along others, as illustrated by $f(x, y) = x^2 - y^2$ at the origin ([Figure: The saddle surface $z=x^2-y^2$ has a minimum along $x$ and a maximum…](#fig_mdl-opt-saddle)).
* **Degenerate critical point:** $\mathbf{H}$ has zero eigenvalues and no eigenvalues of opposite sign, so higher-order derivatives determine whether the point is an extremum (like $x^4$) or an inflection point (like $x^3$).

![The saddle surface $z=x^2-y^2$ has a minimum along $x$ and a maximum along $y$ (left), as shown in the two cross-sections through the origin (right).](img/mdl-opt-saddle.svg)

<a id="fig_mdl-opt-saddle" name="fig_mdl-opt-saddle"></a>

In high dimensions, saddle points vastly outnumber local minima. For a critical point to be a local minimum, every one of the $d$ Hessian eigenvalues must be positive; under a simple random-sign heuristic, all $d$ eigenvalues are positive with probability $2^{-d}$ (and random matrix theory confirms that symmetric random matrices have eigenvalues split evenly around zero until the baseline loss is very low; see Exercise [Eigenvalues of symmetric random matrices](#ex_optimization-intro-eigenvalues-symmetric-random-matrices)). Empirical Hessian measurements on neural networks confirm that critical points at high loss are overwhelmingly saddle points with many negative eigenvalues, while the fraction of negative eigenvalues drops toward zero only at low loss values (Dauphin et al., 2014).

Crucially, **strict saddle points** (critical points with at least one negative eigenvalue $\lambda < 0$) do not trap gradient descent. Along a downward-curving eigenvector with curvature $-\mu < 0$, each gradient step amplifies the displacement by $(1 + \eta\mu) > 1$. The stable manifold of initializations that converge into a strict saddle has measure zero, so gradient descent from a random initialization escapes with probability one (Lee et al., 2016). Starting at distance $\delta$ from the ridge, reaching distance $1$ along the unstable direction takes $\log(1/\delta)/\log(1 + \eta\mu) \approx \log(1/\delta)/(\eta\mu)$ steps—logarithmic in $\delta$, though inversely proportional to the negative curvature $\mu$. Moreover, minibatch gradient noise actively kicks iterates off the ridge even when $\delta = 0$ (Exercise [Saddle escape time](#ex_optimization-intro-saddle-escape-time)).

![Minimizing $f(x)=\tanh x$ from $x=4$ stalls on an activation plateau where $f'(4) \approx 0.0013$ despite the absence of any critical point.](img/mdl-opt-tanh-flat.svg)

<a id="fig_mdl-opt-tanh-flat" name="fig_mdl-opt-tanh-flat"></a>

By contrast, **plateaus** arise without any critical point when activation derivatives saturate, as in $f(x) = \tanh(x)$ at $x = 4$ ([Figure: Minimizing $f(x)=\tanh x$ from $x=4$ stalls on an activation plateau…](#fig_mdl-opt-tanh-flat)), where $f'(4) = 1 - \tanh^2(4) \approx 0.0013$ causes gradient descent with $\eta = 1$ to spend $370$ steps creeping from $x = 4$ to $x = 2$. In deep networks, such vanishing gradients ([Section 4.4](09_chapter_multilayer-perceptrons.md#sec_numerical_stability)) are eliminated primarily by architectural design: non-saturating activations ([Activation Functions](09_chapter_multilayer-perceptrons.md#subsec_activation-functions)), normalization layers ([Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm)), and residual connections ([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)), leaving ill-conditioning as the central challenge for the optimizer.

Even though a neural network loss is globally non-convex (for instance, permuting the $d$ hidden units of a layer yields $d!$ distinct parameter vectors with identical loss whose average collapses to a single-unit network of higher loss; Exercise [Permutation-symmetric minima and non-convexity](#ex_optimization-intro-permutation-symmetric-minima)), its local geometry around any iterate is governed by its Hessian spectrum. Empirical spectra of deep networks exhibit a massive bulk of eigenvalues near zero alongside a few large positive outlier eigenvalues (Ghorbani et al., 2019). The largest eigenvalue, called the **sharpness** $\lambda_{\max}$, caps the stable learning rate, while the flat bulk progresses at rate $\eta\lambda_i \ll 1$, reproducing the narrow-valley bottleneck in high dimensions.

### The Descent Guarantee and Stability of Minima <a id="subsec_gd-local-minima" name="subsec_gd-local-minima"></a>

On a non-quadratic objective, curvature varies from point to point. Why does the $2/\lambda_{\max}$ rule still govern step-size stability?

By a first-order Taylor expansion $f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x})$ and the Cauchy–Schwarz inequality, the negative gradient $-\nabla f(\mathbf{x})$ is the direction of steepest local descent. To guarantee that a finite step $\mathbf{x} - \eta \nabla f(\mathbf{x})$ actually decreases $f$, suppose $f$ is **$L$-smooth**, meaning its gradient is $L$-Lipschitz continuous (in one variable, $|f'(y) - f'(x)| \le L|y - x|$, or $|f''(x)| \le L$). Integrating the slope difference along a step $\epsilon$ bounds $f$ above by a touching parabola of curvature $L$:

$$
\begin{aligned}
f(x + \epsilon) - f(x) - \epsilon f'(x) &= \int_0^\epsilon \big(f'(x + s) - f'(x)\big)\, ds \\
&\leq \int_0^\epsilon L s \, ds = \frac{L}{2} \epsilon^2.
\end{aligned}
$$

Substituting the gradient step $\epsilon = -\eta f'(x)$ (or $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$ in $d$ dimensions, where $\|\nabla^2 f(\mathbf{x})\|_2 \le L$; [Descent Directions and Smoothness](32_chapter_mdl-optimization.md#subsec_mdl-gd-smoothness)) yields the **descent lemma**:

$$f(\mathbf{x} - \eta \nabla f(\mathbf{x})) \leq f(\mathbf{x}) - \eta \Big(1 - \frac{\eta L}{2}\Big) \|\nabla f(\mathbf{x})\|^2.$$

<p align="right">(9.1.2)</p>

<a id="gd-guarantee" name="gd-guarantee"></a>

Whenever $0 < \eta < 2/L$, every gradient step strictly decreases $f$ at any non-critical point, with the largest guaranteed single-step decrease $\|\nabla f(\mathbf{x})\|^2 / (2L)$ occurring at $\eta = 1/L$.

Now invert this perspective: fix the learning rate $\eta$ on a loss surface with multiple local minima of different curvatures. Near any local minimum $x^\star$ with curvature $\lambda = f''(x^\star) > 0$, a gradient step multiplies a small displacement $x - x^\star$ by $1 - \eta\lambda$. Consequently:

* If $\lambda < 2/\eta$, then $|1 - \eta\lambda| < 1$ and the minimum is **linearly stable** (attracting nearby iterates).
* If $\lambda > 2/\eta$, then $1 - \eta\lambda < -1$ and the minimum is **unstable** (repelling any iterate that does not land on $x^\star$ exactly).

Thus, the learning rate $\eta$ filters local minima by their **sharpness** rather than their depth: gradient descent can only converge to minima whose sharpness satisfies $\lambda_{\max} \le 2/\eta$. We can observe this selection directly on $f(x) = x\cos(0.15\pi x)$, which has a deep, sharper minimum near $x = 7.27$ ($f'' \approx 1.81$) and a shallower, flatter minimum near $x = -1.83$ ($f'' \approx 0.98$), as summarized in [Table: Local curvature $f''$ and per-step displacement multiplier…](#tab_gd-minima-factors).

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

Evaluating `f_cos_hess` at the two local minima and running `gd` from $x = 10$ at $\eta \in \{0.5, 2\}$ demonstrates how the stability ceiling $2/\eta$ selects between the deep sharp minimum and the shallow flat minimum:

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

Starting from $x = 10$, the run with $\eta = 0.5$ ($2/\eta = 4 > 1.81$) converges rapidly into the deep minimum at $x = 7.269$. At $\eta = 2$ ($2/\eta = 1 < 1.81$), the deep minimum is unstable ($1 - \eta f'' = -2.62$), and the iterate settles instead into the flatter minimum near $x = -1.83$, where $f'' = 0.98 < 2/\eta$.

### The Edge of Stability <a id="subsec_gd-edge-of-stability" name="subsec_gd-edge-of-stability"></a>

In neural network training, the relationship between sharpness $\lambda_{\max}$ and the stability limit $2/\eta$ becomes dynamic. Cohen et al. (2021) demonstrated that under full-batch gradient descent, the Hessian sharpness $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ steadily increases as the loss falls (**progressive sharpening**) until it reaches the stability threshold $2/\eta$. Instead of diverging, the sharpness then hovers near $2/\eta$ for the remainder of training while the loss continues to decrease non-monotonically. This operating regime is known as the **edge of stability**.

We can measure this phenomenon directly on a 25-parameter single-hidden-layer $\tanh$ network fitting $16$ points of $y = \sin(3x)$ on $[-2, 2]$. Because $d = 25$, we can compute the exact $25 \times 25$ Hessian and its largest eigenvalue $\lambda_{\max}$ every $500$ steps across $10$ random initializations for $\eta = 0.4$ ($2/\eta = 5$) and $\eta = 0.25$ ($2/\eta = 8$).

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

Plotting the sharpness normalized by the stability threshold, $\lambda_{\max} / (2/\eta)$, over all $20{,}000$ steps shows the sharpness rising toward the edge of stability at $1$ for both learning rates:

<a id="gd-the-edge-of-stability-1" name="gd-the-edge-of-stability-1"></a>

```python
curves = {rf'$\eta = {eta}$': eta / 2 * s for eta, (s, _, _) in runs.items()}
d2l.plot_curves(curves, 'step', r'sharpness$\,/\,(2/\eta)$',
                x=np.arange(0, 20001, 500), reference=1)
```

From the exact same initializations, the normalized sharpness $\lambda_{\max} / (2/\eta)$ climbs to $1$ and plateaus there: runs with $\eta = 0.4$ arrest at sharpness $\lambda_{\max} \approx 5.0$, while most runs with $\eta = 0.25$ climb to $\lambda_{\max} \approx 8.0$. Not every run gets there: at $\eta = 0.25$ a few starts fit the data before the sharpness reaches $8$, stay just below the threshold, and descend with hardly a rising step. For the runs at the threshold $2/\eta$, the loss typically rises on roughly $50\%$ of steps as the iterate oscillates along the sharpest eigenvector ($1 - \eta\lambda_{\max} \approx -1$) while continuing to descend along the remaining $24$ flatter directions. Whenever $\lambda_{\max}$ momentarily exceeds $2/\eta$, the growing oscillation along the sharpest eigenvector couples with the third-order derivatives of the loss to induce a restoring drift toward flatter regions, stabilizing $\lambda_{\max}$ at $2/\eta$ (Damian et al., 2023). This self-stabilization also explains why gradually ramping up $\eta$ at the start of training (*learning-rate warmup*, [Section 9.7](#sec_scheduler)) steers the network into a region flat enough to tolerate the peak learning rate (Kalra & Barkeshli, 2024).

This experiment used full-batch gradient descent, whereas the rest of the chapter trains with momentum, Adam, and minibatches. The edge of stability survives all three, with a different threshold in each. Heavy-ball momentum with coefficient $\beta$ ([Section 9.4](#sec_momentum)) raises the stability limit from $\eta\lambda_{\max} < 2$ to $\eta\lambda_{\max} < 2(1 + \beta)$, and the sharpness settles at $2(1 + \beta)/\eta$ accordingly (Cohen et al., 2021). Adam ([Section 9.5](#sec_adam)) divides every coordinate of the step by its own gradient scale, so the quantity that settles is the sharpness of the Hessian after the same rescaling, the *preconditioned sharpness*. With Adam's usual momentum coefficient $\beta_1 = 0.9$, its threshold is about $38/\eta$ (Cohen et al., 2022). With minibatch gradients the sharpness stops rising below $2/\eta$, and the smaller the batch, the earlier it stops. In every case a larger learning rate means a lower ceiling on the sharpness, so the warmup argument carries over to the optimizers we use from here on.

### Newton's Method and Preconditioning <a id="subsec_gd-preconditioning" name="subsec_gd-preconditioning"></a>

#### Second-Order Steps and Newton's Method <a id="subsec_gd-newton" name="subsec_gd-newton"></a>

Why does gradient descent struggle on the valley [Eq. 9.1.1](#eq_opt-intro-valley)? At $(-5, -2)$, the negative gradient $(1, 8)$ points almost directly across the steep wall rather than toward the origin $(0, 0)$. The steep coordinate $x_2$ requires $\eta = 1/4 = 0.25$ to reach the valley floor in one step, whereas the flat coordinate $x_1$ requires $\eta = 1/0.2 = 5$.

**Newton's method** supplies each direction with the inverse of its own local curvature by minimizing the second-order Taylor approximation around $\mathbf{x}$:

$$f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x}) + \frac{1}{2} \boldsymbol{\epsilon}^\top \mathbf{H} \boldsymbol{\epsilon}.$$

Setting the gradient with respect to $\boldsymbol{\epsilon}$ to zero yields the Newton update:

$$\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1} \nabla f(\mathbf{x}).$$

On any positive-definite quadratic, the second-order expansion is exact and a single Newton step reaches the minimum regardless of the condition number $\kappa$. Near a regular local minimum of a general smooth function, Newton's method achieves *quadratic convergence*, doubling the number of accurate digits on every step ([Section 35.2](32_chapter_mdl-optimization.md#sec_mdl-curvature-methods)).

Despite this rapid local convergence, exact Newton steps are impractical for deep neural networks for three reasons:

1. **Computational cost:** Even when using Hessian–vector products ([Hessian--Vector Products](31_chapter_mdl-calculus.md#subsec_mdl-hvp)) to avoid storing the $d \times d$ Hessian ($10^{18}$ entries for $d = 10^9$), solving $\mathbf{H}\boldsymbol{\epsilon} = -\nabla f(\mathbf{x})$ iteratively requires dozens of backpropagation passes per parameter update.
2. **Negative curvature:** Because $\mathbf{H}$ acts symmetrically on all critical points, negative eigenvalues invert the step direction and drive iterates uphill toward saddle points or local maxima unless modified by damping or absolute-spectrum projections ([Newton's Method](32_chapter_mdl-optimization.md#subsec_mdl-why-not-newton)).
3. **Sensitivity to minibatch noise:** Inverting noisy curvature estimates near zero amplifies sampling noise catastrophically.

#### Diagonal Preconditioning <a id="diagonal-preconditioning" name="diagonal-preconditioning"></a>

Instead of inverting the full Hessian, practical deep learning optimizers keep the affordable core of second-order methods: rescaling each coordinate (or layer matrix) by an inexpensive estimate of its curvature. In general, any update of the form $\mathbf{x} \leftarrow \mathbf{x} - \eta \mathbf{P}^{-1} \nabla f(\mathbf{x})$ is called **preconditioned gradient descent**, where the **preconditioner** $\mathbf{P}$ reduces the effective condition number of $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$.

The simplest choice is the **diagonal preconditioner** $\mathbf{P} = \operatorname{diag}(\mathbf{H})$, which divides each coordinate of the gradient by its own second derivative:

$$\mathbf{x} \leftarrow \mathbf{x} - \eta \, \textrm{diag}(\mathbf{H})^{-1} \nabla f(\mathbf{x}).$$

<p align="right">(9.1.3)</p>

<a id="eq_gd-diag-precond" name="eq_gd-diag-precond"></a>

On the axis-aligned valley where $\operatorname{diag}(\mathbf{H}) = (0.2, 4)$, [Eq. 9.1.3](#eq_gd-diag-precond) contracts both coordinates by the identical factor $1 - \eta$ on every step, reducing the effective condition number from $\kappa = 20$ to $1$. At $\eta = 0.5$, both coordinates drop below $1\%$ of their initial values in just $7$ steps ($0.5^7 \approx 0.0078$) instead of $47$:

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

In deep networks, we are not given $\operatorname{diag}(\mathbf{H})$ directly, nor are the principal curvature directions aligned with the coordinate axes (rotating the valley by $45^\circ$ makes the diagonal entries of $\mathbf{H}$ equal and renders diagonal preconditioning ineffective; Exercise [Diagonal preconditioning under rotation and Newton's convergence order](#ex_gd-diagonal-preconditioning)). Later sections address both limitations: Adam ([Section 9.5](#sec_adam)) estimates per-coordinate scales online from squared gradients, while Momentum ([Section 9.4](#sec_momentum)) and Muon ([Section 9.6](#sec_muon)) accelerate progress across non-axis-aligned directions. First, however, we examine what happens when exact gradients are replaced by noisy minibatch estimates ([Section 9.2](#sec_sgd)).

### Summary <a id="summary" name="summary"></a>

On a positive-definite quadratic with Hessian eigenvalues $\lambda_{\min} \le \cdots \le \lambda_{\max}$, gradient descent is stable if and only if $\eta < 2/\lambda_{\max}$, and reaching relative accuracy $\epsilon$ at the optimal constant step size $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ requires $t \approx (\kappa/2)\log(1/\epsilon)$ steps, where $\kappa = \lambda_{\max}/\lambda_{\min}$ is the condition number. In high-dimensional non-convex landscapes, critical points at elevated loss are predominantly strict saddle points that gradient descent escapes along negative-curvature eigenvectors, while activation plateaus are largely prevented by modern activations, normalization layers, and residual connections. For any $L$-smooth objective, the descent lemma guarantees monotonic decrease whenever $0 < \eta < 2/L$; conversely, a fixed learning rate $\eta$ destabilizes any minimum sharper than $2/\eta$, and full-batch neural network training sharpens progressively until $\lambda_{\max}$ hovers near this *edge of stability* $2/\eta$. Rescaling the gradient by a curvature preconditioner reduces the effective condition number, and diagonal preconditioning eliminates axis-aligned ill-conditioning in $O(d)$ memory, motivating the adaptive coordinate-wise methods of [Section 9.5](#sec_adam).

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_optimization-intro-saddle-escape-time" name="ex_optimization-intro-saddle-escape-time"></a>[code] **Saddle escape time.** Consider the saddle surface $f(x, y) = x^2 - \mu y^2$ with $\mu > 0$ (downward curvature $2\mu$), and start gradient descent with learning rate $\eta$ at $(1, \delta)$.
    1. Show that the number of steps until $|y| \geq 1$ is approximately $\log(1/\delta)/(2\eta\mu)$ for small $\eta\mu$. Verify this estimate numerically for $\mu \in \{1, 0.01\}$ at $\delta = 10^{-2}$ and $\eta = 0.1$, and compare it with the steps required to shrink a positive-curvature coordinate of curvature $2\mu$ by factor $\delta$.
    1. Set $\mu = 1$ and $\delta = 0$, add zero-mean Gaussian noise of standard deviation $\sigma \in \{10^{-3}, 10^{-1}\}$ to each gradient evaluation, and measure the escape time. Reconcile your findings with the measure-zero stable manifold result of [Critical Points, Saddle Points, and Plateaus](#subsec_opt-intro-saddles).

1. <a id="ex_optimization-intro-learning-rate-sharpness" name="ex_optimization-intro-learning-rate-sharpness"></a>[code] **Learning rate and sharpness.** A two-layer scalar linear network predicts $ab$ on input $1$ with squared loss $\ell(a, b) = \frac{1}{2}(ab - 1)^2$, so every point on the hyperbola $ab = 1$ is a global minimizer.
    1. Show that the Hessian at a minimizer $(a, b)$ on $ab = 1$ has largest eigenvalue $\lambda_{\max} = a^2 + b^2$. Which minimizers are flattest?
    1. Run $200$ steps of gradient descent from $(a, b) = (4, 0.1)$ at $\eta \in \{0.05, 0.1, 0.15, 0.2\}$, and compare the final sharpness $\lambda_{\max}$ against the stability threshold $2/\eta$.

1. <a id="ex_optimization-intro-permutation-symmetric-minima" name="ex_optimization-intro-permutation-symmetric-minima"></a>**Permutation-symmetric minima and non-convexity.** ● Let $\boldsymbol{\theta}^\star$ be a local minimum of a single-hidden-layer MLP with $d \ge 2$ hidden units at which no two hidden units share identical incoming weights.
    1. Show that permuting the hidden units yields $d!$ distinct parameter vectors with identical loss, and prove that if the loss were convex, their average would also be a global minimizer equivalent to a single-hidden-unit network.
    1. For a $\tanh$ activation, identify the sign-flip symmetry of each hidden unit and state the resulting number of equivalent minima.

1. <a id="ex_optimization-intro-eigenvalues-symmetric-random-matrices" name="ex_optimization-intro-eigenvalues-symmetric-random-matrices"></a>**Eigenvalues of symmetric random matrices.** ● Let $\mathbf{M}$ be a symmetric $k \times k$ random matrix with independent entries $M_{ij} = M_{ji}$ ($i \le j$) drawn from symmetric distributions $p_{ij}(x) = p_{ij}(-x)$ (Wigner, 1958).
    1. Prove that a uniformly chosen eigenvalue $\lambda$ of $\mathbf{M}$ satisfies $P(\lambda > 0) = P(\lambda < 0)$, and use Wigner's semicircle law on $[-2\sigma, 2\sigma]$ to state the limiting fraction of negative eigenvalues in a single large realization of $\mathbf{M}/\sqrt{k}$.
    1. For $k = 2$ with $M_{ii} \sim \mathcal{N}(0, 1)$ and $M_{12} \sim \mathcal{N}(0, 1/2)$, compute the exact probability that both eigenvalues are positive and compare it with the independent coin-flip estimate $2^{-2}$.

1. <a id="ex_gd-guarantee-long-run" name="ex_gd-guarantee-long-run"></a>**The descent guarantee over many steps.** Let $f$ be $L$-smooth and bounded below by $f^\star$, and run gradient descent at $\eta = 1/L$ from $\mathbf{x}_0$.
    1. Sum [Eq. 9.1.2](#gd-guarantee) over $T$ steps to show that $\min_{0 \le t < T} \|\nabla f(\mathbf{x}_t)\|^2 \le 2L\,(f(\mathbf{x}_0) - f^\star)/T$. Does this bound require convexity?
    1. On the valley from $(-5, -2)$ at $T = 100$, compare this upper bound with the actual squared gradient norm reached by the iterate.

1. [code] **Minima within reach and operating below the edge.**
    1. <a id="ex_gd-minima-within-reach" name="ex_gd-minima-within-reach"></a>Locate the four local minima of $f(x) = x\cos(0.15\pi x)$ on $(-20, 30)$, compute $f''$ and the stability threshold $2/f''$ at each, and test gradient descent initialized $0.01$ away from each minimum at $0.9\times$ and $1.1\times$ its threshold.
    1. <a id="ex_gd-below-the-edge" name="ex_gd-below-the-edge"></a>On the 25-parameter network of [The Edge of Stability](#subsec_gd-edge-of-stability), predict the final sharpness of `gd_sharpness(0.5, P0)` before running it, then test $\eta = 0.1$ for $50{,}000$ steps ($2/\eta = 20$) and explain why runs that fit the data before reaching $2/\eta$ remain monotonic (`rising = 0%`).

1. [code] **Diagonal preconditioning under rotation and Newton's convergence order.** ●
    1. <a id="ex_gd-diagonal-preconditioning" name="ex_gd-diagonal-preconditioning"></a>Rotate the valley by angle $\theta$ via $\mathbf{H}_\theta = \mathbf{R}_\theta \operatorname{diag}(0.2, 4)\mathbf{R}_\theta^\top$. Compute the condition number of the diagonally preconditioned Hessian $\mathbf{D}^{-1/2}\mathbf{H}_\theta\mathbf{D}^{-1/2}$ (where $\mathbf{D} = \operatorname{diag}(\mathbf{H}_\theta)$) as a function of $\theta$, and verify numerically at $\theta = 45^\circ$ that diagonal preconditioning reduces to a scalar learning-rate change with $\kappa = 20$.
    1. <a id="ex_gd-newton-order" name="ex_gd-newton-order"></a>Run 1D Newton's method $x_{t+1} = x_t - f'(x_t)/f''(x_t)$ on $f(x) = \cosh(0.5x)$ from $x_0 = 10$, estimate the local convergence order $p$ in $|x_{t+1}| \approx C|x_t|^p$ near $0$, and derive $p = 3$ from the Taylor expansion of $x - 2\tanh(0.5x)$.

[Discussions](https://d2l.discourse.group/t/351)

## Stochastic and Minibatch Gradient Descent <a id="sec_sgd" name="sec_sgd"></a>

In [Section 9.1](#sec_gd), every parameter update used the exact gradient of the objective, which requires evaluating the loss across the entire training set on every step. In deep learning, full-batch gradient descent is computationally prohibitive: training ResNet-50 on the $1.28$ million images of ImageNet for $90$ epochs with minibatches of $256$ images takes $450{,}000$ updates (Goyal et al., 2017), whereas $450{,}000$ full-batch steps would require $450{,}000$ complete passes over the dataset—$5{,}000$ times as much computation.

Instead, **stochastic gradient descent** (SGD) estimates the gradient from a single randomly sampled example or a small **minibatch** of $b$ examples ([Minibatch Stochastic Gradient Descent](07_chapter_linear-regression.md#subsec_linear-regression-minibatch-sgd)). This estimate is unbiased, and its variance decreases as $1/b$, but the sampling noise fundamentally alters the late-stage behavior of optimization: with a constant learning rate $\eta$, iterates do not converge to a point minimum but fluctuate inside a stationary **noise ball**.

In this section, we combine gradient noise with uneven curvature. Using the two-dimensional valley of [Optimization Landscapes and the Condition Number](#sec_optimization-intro), we derive the stationary variance of constant-step SGD along each curvature direction, test the resulting excess-loss prediction on a real regression dataset, examine how sampling without replacement and hardware parallelism shape minibatch selection, and motivate learning-rate decay ([Section 9.7](#sec_scheduler)) and momentum ([Section 9.4](#sec_momentum)).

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

For an empirical risk $f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x})$ over $n$ training examples, the exact gradient is the average of the per-example gradients:

$$\nabla f(\mathbf{x}) = \frac{1}{n} \sum_{i = 1}^n \nabla f_i(\mathbf{x}).$$

Single-example SGD draws an index $i \in \{1, \ldots, n\}$ uniformly at random at each step and updates

$$\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f_i(\mathbf{x}).$$

Because $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$, the stochastic gradient can be decomposed as $\nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x}) + \boldsymbol{\xi}$, where the gradient noise $\boldsymbol{\xi}$ has mean zero.

To see how $\boldsymbol{\xi}$ interacts with curvature, we first define `sgd_2d` to add independent zero-mean, unit-variance Gaussian noise to both gradient coordinates:

<a id="sgd-stochastic-gradient-updates-2" name="sgd-stochastic-gradient-updates-2"></a>

```python
def sgd_2d(x1, x2, s1, s2, f_grad, eta, rng):
    g1, g2 = f_grad(x1, x2)
    n1, n2 = rng.normal(size=2)  # Unit-variance gradient noise
    return x1 - eta * (g1 + n1), x2 - eta * (g2 + n2), 0, 0
```

We then run $300$ steps of `sgd_2d` on the valley $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ ([Optimization Landscapes and the Condition Number](#sec_optimization-intro)) at $\eta = 0.1$ from $(-5, -2)$:

<a id="sgd-stochastic-gradient-updates-3" name="sgd-stochastic-gradient-updates-3"></a>

```python
rng = np.random.default_rng()
trace = d2l.train_2d(sgd_2d, d2l.valley_grad, steps=300, eta=0.1, rng=rng)
d2l.show_trace_2d(d2l.f_valley, trace)
```

During the first $\sim 100$ steps, the deterministic gradient dominates and the iterate approaches the origin. Once near the origin, $\|\nabla f(\mathbf{x})\|$ becomes small while the noise amplitude remains constant, trapping the iterate in an elongated cloud stretched along the flat axis $x_1$.

#### The Noise Ball <a id="the-noise-ball" name="the-noise-ball"></a>

We can compute the dimensions of this cloud analytically. Along an eigenvector with curvature $\lambda > 0$ and independent zero-mean gradient noise $\xi_t$ of variance $\sigma^2$, a single SGD step evolves according to

$$x_{t+1} = x_t - \eta\, (\lambda x_t + \xi_t) = (1 - \eta\lambda)\, x_t - \eta\, \xi_t.$$

Squaring both sides and taking expectations (using $\mathbb{E}[x_t \xi_t] = 0$) gives the second-moment recursion

$$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\, \mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2.$$

For any stable step size $0 < \eta < 2/\lambda$, the mean $\mathbb{E}[x_t]$ decays to zero and the second moment converges to the stationary variance where deterministic contraction balances noise injection, $\mathbb{E}[x_\infty^2] = (1 - \eta\lambda)^2 \mathbb{E}[x_\infty^2] + \eta^2 \sigma^2$:

$$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\, \sigma^2}{\lambda\, (2 - \eta\lambda)} \approx \frac{\eta\, \sigma^2}{2\lambda} \quad \textrm{for } \eta\lambda \ll 1.$$

<p align="right">(9.2.1)</p>

<a id="eq_sgd-noise-ball" name="eq_sgd-noise-ball"></a>

Equation [Eq. 9.2.1](#eq_sgd-noise-ball) characterizes the **noise ball** ([Minibatch Gradients](32_chapter_mdl-optimization.md#subsec_mdl-stochastic-gradients) derives the full finite-time trajectory):

1. **Stability ceiling preserved:** As $\eta \to 2/\lambda$, the denominator $(2 - \eta\lambda) \to 0$ and the variance diverges.
2. **Inverse curvature scaling:** The stationary variance is inversely proportional to curvature $\lambda$. On the valley at $\eta = 0.1$ with $\sigma^2 = 1$, the stationary variance is $0.1 / (0.2 \times 1.98) \approx 0.2525$ along the flat coordinate $x_1$ ($\text{std} \approx 0.50$) and $0.1 / (4 \times 1.6) \approx 0.0156$ along the steep coordinate $x_2$ ($\text{std} \approx 0.125$). Flat directions suffer twice: they converge slowly during the transient phase and fluctuate widely at steady state.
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

Constant-step SGD faces a fundamental trade-off: a smaller learning rate $\eta$ shrinks the noise ball $\propto \eta$ but slows down initial convergence by reducing the per-step contraction rate $\eta\lambda$. Eliminating the noise floor requires decaying the learning rate $\eta_t$ over time. Robbins & Monro (1951) established that for smooth, strongly convex objectives with bounded gradient variance, SGD converges to the exact minimizer if the step sizes satisfy

$$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \textrm{and} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty.$$

<p align="right">(9.2.2)</p>

<a id="eq_sgd-robbins-monro" name="eq_sgd-robbins-monro"></a>

The first condition ensures that the cumulative step budget is infinite so the iterate can reach the optimum from any initialization, while the second ensures that the cumulative injected noise variance $\propto \sum_t \eta_t^2$ remains finite. Polynomial schedules such as $\eta_t = c / (t + t_0)$ with $c > 1/(2\lambda_{\min})$ satisfy both conditions and reduce the expected squared error at rate $\mathbb{E}[\|\mathbf{x}_t - \mathbf{x}^\star\|^2] = O(1/t)$ ([Step-Size Decay](32_chapter_mdl-optimization.md#subsec_mdl-step-size-decay); Exercise [The constant of a $1/t$ schedule](#ex_sgd-one-over-t)). On a fixed training budget of $T$ steps, practical deep learning replaces asymptotic $1/t$ schedules with cosine, linear, or warmup–stable–decay schedules ([Section 9.7](#sec_scheduler)).

### Minibatches <a id="sec_minibatch_sgd" name="sec_minibatch_sgd"></a>

#### Gradient Variance and Batch Size <a id="subsec_sgd-variance" name="subsec_sgd-variance"></a>

Instead of a single example, minibatch SGD averages the gradient over a random subset $\mathcal{B}_t$ of $b$ examples:

$$\mathbf{g}_t = \frac{1}{b} \sum_{i \in \mathcal{B}_t} \nabla f_i(\mathbf{x}_t).$$

Let $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ denote the per-example gradient covariance matrix, whose trace $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ is the total per-example gradient variance. For $b$ examples drawn independently with replacement, averaging divides the covariance by $b$:

$$\mathbb{E} \big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}.$$

<p align="right">(9.2.3)</p>

<a id="eq_sgd-variance" name="eq_sgd-variance"></a>

Substituting $\sigma^2 \leftarrow \sigma^2 / b$ into [Eq. 9.2.1](#eq_sgd-noise-ball) gives the minibatch stationary variance along curvature $\lambda$:

$$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\, \sigma^2}{b\,\lambda\, (2 - \eta\lambda)} \approx \frac{\eta}{b} \cdot \frac{\sigma^2}{2\lambda} \quad \textrm{for } \eta\lambda \ll 1.$$

In the small-step regime $\eta\lambda \ll 1$, the learning rate and batch size govern the stationary noise ball solely through their ratio **$\eta / b$**: doubling the batch size $b$ has the same effect on the noise floor as halving the learning rate $\eta$.

#### The Excess Loss on Data <a id="subsec_sgd-where-stops" name="subsec_sgd-where-stops"></a>

How much does fluctuation inside the noise ball raise the training loss above its minimum $f(\mathbf{x}^\star)$? Along the $k$-th eigenvector of the Hessian $\mathbf{H}$ (with eigenvalue $\lambda_k$ and per-example gradient variance $\sigma_k^2$), a stationary displacement of variance $v_k \approx \frac{\eta \sigma_k^2}{2 \lambda_k b}$ contributes $\frac{1}{2}\lambda_k v_k$ to the expected quadratic loss:

$$\frac{1}{2} \lambda_k \left(\frac{\eta\, \sigma_k^2}{2 \lambda_k b}\right) = \frac{\eta\, \sigma_k^2}{4b}.$$

Notice that the curvature $\lambda_k$ cancels: flat directions fluctuate across a wider radius ($\propto 1/\lambda_k$), but a unit displacement along a flat direction raises the loss less ($\propto \lambda_k$). Summing across all $d$ orthogonal eigenvectors ($\sum_{k=1}^d \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$) yields the stationary **excess loss**:

$$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta \operatorname{tr} \boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}.$$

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

For linear regression with squared loss (representing the bias as a $6$th weight on a constant feature), we compute the exact Hessian $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$, the closed-form minimizer $\mathbf{w}^\star$, the largest curvature $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$, and the per-example gradient variance $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$:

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

Starting at $\mathbf{w}^\star$ with batch size $b = 10$, we average `excess_loss` over the third epoch ($150$ steps) at $\eta \in \{0.05, 0.025\}$ and compare with $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$:

<a id="sgd-where-the-model-stops-3" name="sgd-where-the-model-stops-3"></a>

```python
rng = np.random.default_rng()
for eta in (0.05, 0.025):  # b = 10, three epochs of 150 steps from w_star
    trace = sgd_runs(X, y, w_star, eta, 10, 450, rng)
    measured = excess_loss(trace[-150:], w_star, H).mean()  # The last epoch
    print(f'eta={eta}: excess loss {measured:.4f}, '
          f'predicted {eta * tr_Sigma / (4 * 10):.4f}')
```

At $b = 10$, the measured excess losses (about $0.004$ at $\eta = 0.05$ and $0.002$ at $\eta = 0.025$) closely match the prediction $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$. Notice what happens in the **interpolating regime**, where a model has enough capacity to fit every training example exactly so that $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ for all $i$: in that limit, $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$, the noise ball vanishes as the iterate approaches $\mathbf{x}^\star$, and constant-step SGD converges geometrically to the exact minimizer. Overparameterized classifiers trained for many epochs approach this interpolating regime, whereas large language models trained for a single pass over massive corpora remain in the noise-limited regime where $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$.

#### Sampling without Replacement <a id="sampling-without-replacement" name="sampling-without-replacement"></a>

In practice, data loaders do not sample minibatches independently with replacement; instead, they randomly permute the dataset at the start of each epoch and partition it into disjoint minibatches of size $b$. Sampling $b$ distinct examples without replacement from a finite population of size $n$ introduces a negative correlation between per-example gradient errors (since $\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$), multiplying the minibatch gradient variance [Eq. 9.2.3](#eq_sgd-variance) by the finite-population correction factor (Exercise [The finite-population factor and reshuffling](#ex_sgd-finite-population)):

$$\mathbb{E} \big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b} \cdot \frac{n - b}{n - 1}.$$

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

We now execute `train_sgd` across $b \in \{1, 10, 100\}$ at fixed ratio $\eta / b = 0.005$, alongside full-batch gradient descent ($b = 1{,}500$ at $\eta = 0.9 < 2/L \approx 0.95$):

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

An update on $b = 100$ examples takes roughly the same wall-clock time as an update on $b = 1$, making the $b = 100$ epoch nearly $50\text{--}100\times$ faster while tracking the exact same loss curve per example processed. Notice also where linear scaling $\eta \propto b$ breaks down: holding $\eta / b = 0.005$ pushes the learning rate at $b = 100$ to $\eta = 0.5$, where $\eta L = 0.5 \times 2.10 = 1.05$ is no longer small compared to $2$ (inflating the denominator $(2 - \eta\lambda)^{-1}$ in [Eq. 9.2.1](#eq_sgd-noise-ball)), and any batch size beyond $b \approx 190$ violates the stability ceiling $\eta < 2/L \approx 0.95$. We analyze this critical batch size transition systematically in [Section 9.8](#sec_batch_size).

### Summary <a id="summary-2" name="summary-2"></a>

Minibatch SGD estimates the gradient from $b$ examples, reducing the sampling variance to $\operatorname{tr}(\boldsymbol{\Sigma})/b$ (times $(n-b)/(n-1)$ when sampling without replacement) while amortizing per-step dispatch and memory-bandwidth costs across the minibatch. Under a constant learning rate $\eta$, iterates converge to a stationary **noise ball** whose coordinate variance along curvature $\lambda$ is $\frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$, widest along the flattest directions. Summing quadratic loss contributions across all modes cancels $\lambda$, leaving an expected stationary **excess loss** of $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ that vanishes only when the model interpolates every training example at the optimum. Whenever $\eta L \ll 1$, both transient progress per example and the stationary noise floor depend on $\eta$ and $b$ only through their ratio $\eta/b$, until increasing $b$ with $\eta \propto b$ approaches the deterministic curvature ceiling $\eta < 2/L$.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_sgd-noise-dataset" name="ex_sgd-noise-dataset"></a>**Noise as a random dataset.** Show that `sgd_2d` on $f(\mathbf{x}) = 0.1 x_1^2 + 2x_2^2$ with unit-variance Gaussian gradient noise is equivalent to single-example SGD on $f(\mathbf{x}, \mathbf{w}) = 0.1 (x_1 - w_1)^2 + 2 (x_2 - w_2)^2$ with $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$, and determine the covariance $\mathbf{C}$.

1. <a id="ex_sgd-one-over-t" name="ex_sgd-one-over-t"></a>[code] **The constant of a $1/t$ schedule.** ● For a 1D quadratic of curvature $\lambda$ under gradient noise of variance $\sigma^2$ and learning rate $\eta_t = c / (t + t_0)$:
    1. Write the exact recursion for $e_t = \mathbb{E}[x_t^2]$ and substitute the asymptotic ansatz $e_t \approx A/t$ to show that $A = c^2 \sigma^2 / (2 c \lambda - 1)$ whenever $c > 1/(2\lambda)$. Which value of $c$ minimizes $A$?
    1. Iterate the deterministic recursion for $e_t$ on $\lambda = 0.2, \sigma = 1$ from $e_0 = 25$ with $t_0 = 20$ and $c \in \{1, 2.5, 5, 10\}$ up to $t = 10^6$, plotting $t\,e_t$ versus $t$ on log–log axes, and explain why no single $c$ is simultaneously optimal for both $\lambda_1 = 0.2$ and $\lambda_2 = 4$.

1. [code] **The finite-population factor and reshuffling.**
    1. <a id="ex_sgd-finite-population" name="ex_sgd-finite-population"></a>Let $\mathbf{e}_i = \nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})$. Using $\sum_{i=1}^n \mathbf{e}_i = \mathbf{0}$, show that $\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\operatorname{tr}\boldsymbol{\Sigma}/(n - 1)$ and derive [Eq. 9.2.5](#eq_sgd-finite-population). Verify the formula empirically on the per-example gradients `G` of the airfoil dataset for $b \in \{10, 100, 500, 1000\}$ drawn with and without replacement.
    1. <a id="ex_sgd-reshuffling" name="ex_sgd-reshuffling"></a>Draw $n = 100$ vectors $\mathbf{w}_i$ from the distribution of Exercise [Noise as a random dataset](#ex_sgd-noise-dataset) and compare 20-epoch SGD trajectories sampled with replacement versus per-epoch reshuffling at $\eta \in \{0.1, 0.01\}$.

1. <a id="ex_sgd-variance-training" name="ex_sgd-variance-training"></a>[code] **Gradient variance during training.** ●
    1. On the airfoil linear model, compare $\operatorname{tr}\boldsymbol{\Sigma}$ at $\mathbf{w} = \mathbf{0}$ versus $\mathbf{w} = \mathbf{w}^\star$.
    1. Train a two-layer ReLU MLP ($64$ hidden units) on the airfoil data for $10$ epochs ($b = 10, \eta = 0.05$) and compare $\operatorname{tr}\boldsymbol{\Sigma}$ (broken down across `W1`, `b1`, `W2`, `b2`) at initialization versus after training.

1. <a id="ex_sgd-batch-lr" name="ex_sgd-batch-lr"></a>[code] **Batch size and learning rate scaling.** ● Fix $\eta = 0.05$ at $b = 10$ on the airfoil linear regression model and test $b \in \{1, 10, 100, 1500\}$ under both linear scaling ($\eta \propto b$) and square-root scaling ($\eta \propto \sqrt{b}$). Explain which configurations diverge using $L = 2.10$, and compute the exact stationary excess loss across all $6$ eigenvectors of `H` using [Eq. 9.2.1](#eq_sgd-noise-ball) to explain why $b = 100, \eta = 0.5$ has a slightly higher floor than $b = 10, \eta = 0.05$.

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

`TinyLM` is an autoregressive byte-level language model that predicts the next UTF-8 byte ($V = 256$) given a context window of $64$ consecutive bytes ([Section 8.2](13_chapter_recurrent-neural-networks.md#sec_text-sequence)). A standard $2{,}000$-step run with minibatches of $64$ windows processes $2{,}000 \times 64 \times 64 \approx 8.2 \times 10^6$ target bytes. To avoid repeating training examples (which would conflate optimization speed with memorization), we train on the first shard of WikiText-103 (Merity et al., 2016) ($\sim 2.7 \times 10^8$ UTF-8 bytes of Wikipedia articles). Each training minibatch samples $64$ windows at random byte offsets, so a $2{,}000$-step run sees only $\sim 3\%$ of the corpus and every training step evaluates fresh text. Validation perplexity is measured on consecutive non-overlapping windows of the $1.1 \times 10^6$-byte validation split.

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

`TinyLM` is a two-block decoder-only Transformer ([Chapter 11](17_chapter_transformers.md#chap_transformers)) with embedding width $d_{\text{model}} = 128$, $2$ causal attention heads, and a two-layer GELU MLP of hidden width $4 d_{\text{model}} = 512$ per block. Each sublayer is preceded by LayerNorm ([Layer Normalization](12_chapter_convolutional-modern.md#subsec_layer-normalization-in-bn)) and wrapped in a residual connection, followed by a final LayerNorm and linear output head projecting to $256$ byte logits. Embedding rows are initialized from $\mathcal{N}(0, 1)$, and all linear weights and biases are drawn uniformly from $[-1/\sqrt{\text{fan-in}}, 1/\sqrt{\text{fan-in}}]$.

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

For an optimizer, the $470{,}784$ parameters of `TinyLM` divide into three distinct structural groups that later sections treat differently (e.g., for decoupled weight decay in [Decoupled Weight Decay (AdamW)](#sec_adamw) and matrix orthogonalization in [Section 9.6](#sec_muon)):

* **Embeddings ($9\%$):** lookup tables (`token_emb`, `pos_emb`) whose rows receive sparse gradients proportional to token frequency.
* **Weight matrices ($90\%$):** dense 2D projection matrices (`qkv`, `proj`, the two MLP layers per block, and `head`).
* **1D vectors ($<1\%$):** linear biases and LayerNorm scale/shift vectors.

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

Because optimizer rankings on Transformers differ markedly from those on convolutional networks, our second benchmark is `FashionCNN`, a classifier for $28 \times 28$ Fashion-MNIST images ([Section 3.2](08_chapter_linear-classification.md#sec_fashion_mnist)). Two $3 \times 3$ convolution + ReLU + $2 \times 2$ max-pooling stages ($32$ and $64$ channels) reduce the spatial resolution to $64 \times 7 \times 7$, followed by two linear layers ($3{,}136 \to 128 \to 10$). All layers use uniform $\pm 1/\sqrt{\text{fan-in}}$ initialization, totaling $421{,}642$ parameters.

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

We now establish our baseline with constant-rate minibatch SGD ($2{,}000$ steps, no momentum or weight decay). On `TinyLM`, an untrained model starts slightly above the uniform-distribution cross-entropy $\ln 256 \approx 5.55$ nats/byte (at $\sim 5.71$ nats/byte due to initial logit variance; Exercise [Initial loss before training](#ex_test-models-initial-loss)). As reference landmarks on WikiText-103, a unigram byte-frequency table achieves $\sim 3.2$ nats/byte and a bigram byte-pair table achieves $\sim 2.5$ nats/byte (Exercise [Count-based $n$-gram landmarks](#ex_test-models-landmarks)). [Figure: Loss landmarks for byte-level language modeling on WikiText-103](#fig_opt_loss_landmarks) places these landmarks on one scale; every loss in this chapter can be read against it.

![Loss landmarks for byte-level language modeling on WikiText-103. Gray: the untrained `TinyLM` and the uniform guess. Blue: unigram and bigram byte tables. Orange: `TinyLM` after $2{,}000$ steps of SGD, measured below, and after the best tuned runs later in this chapter.](img/mdl-opt-loss-landmarks.svg)

<a id="fig_opt_loss_landmarks" name="fig_opt_loss_landmarks"></a>

We first define the model and plain-SGD factory closures `make_lm`, `sgd`, and `new_seed`:

<a id="test-models-a-first-run-with-minibatch-sgd-1" name="test-models-a-first-run-with-minibatch-sgd-1"></a>

```python
make_lm = lambda: TinyLM(len(data.vocab))
sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr)
new_seed = lambda: random.getrandbits(31)
```

Running `lr_sweep` on `TinyLM` across $\eta \in \{0.1, 0.5, 2.5\}$ and plotting the step losses against the uniform-guess baseline $\ln 256$ exhibits the three canonical learning-rate regimes:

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

On `FashionCNN`, plain SGD at $\eta = 0.3$ reaches a training loss of $\sim 0.22$ and a held-out test accuracy of $\sim 90\%$:

<a id="test-models-a-first-run-with-minibatch-sgd-3" name="test-models-a-first-run-with-minibatch-sgd-3"></a>

```python
test_acc = lambda model: evaluate_accuracy(model, fashion.val_dataloader())
cnn_sgd, _ = lr_sweep(FashionCNN, sgd, fashion, lrs=[0.3], seed=new_seed(),
                      evaluate=test_acc, metric='test accuracy')
```

#### Comparison Protocol and Significance Thresholds <a id="comparison-protocol-and-significance-thresholds" name="comparison-protocol-and-significance-thresholds"></a>

Following the Deep Learning Tuning Playbook (Godbole et al., 2023), comparing two optimizers fairly requires treating the learning rate $\eta$ as a **nuisance hyperparameter** that must be swept independently for each method (`lr_sweep` over a log-spaced grid from shared initial weights) rather than comparing two optimizers at an arbitrary shared learning rate (Schmidt et al., 2021). Alongside the minimum loss achieved at each optimizer's best learning rate, we track its **usable learning-rate range** (grid points finishing within $0.15$ nats of the optimum).

Across $5$ independent random seeds at a well-tuned learning rate, the final $100$-step training loss (`final_loss`) and validation loss of `TinyLM` vary over a range of $\sim 0.01\text{--}0.015$ nats, while `FashionCNN` varies by $\sim 0.02$ in training loss and $\sim 1\%$ in test accuracy. Adopting a conservative $3\times$ range margin, we treat a single-run difference as statistically meaningful only if it exceeds **$0.05$ nats** on `TinyLM` or **$0.06$ training loss ($3\%$ test accuracy)** on `FashionCNN`; smaller differences are treated as ties unless confirmed across multiple seeds.

### Summary <a id="summary-3" name="summary-3"></a>

Our empirical comparisons pair two complementary neural network benchmarks: `TinyLM` ($470{,}784$ parameters: $90\%$ 2D projection matrices, $9\%$ embeddings, and $<1\%$ 1D vectors), which trains in a single-pass streaming regime on random $64$-byte windows of WikiText-103 so that a $2{,}000$-step run evaluates fresh text on every step, and `FashionCNN` ($421{,}642$ parameters), which trains for $\sim 8.5$ epochs on $256$-image minibatches of Fashion-MNIST and is evaluated by both training loss and held-out test accuracy. Closed-form uniform, unigram, and bigram byte entropies anchor the `TinyLM` loss scale before any training takes place. To separate genuine algorithmic improvements from hyperparameter and seed sensitivity, every comparison sweeps the learning rate $\eta$ independently for each optimizer from identical initial weights, reporting both the optimal loss and the usable learning-rate range against a multi-seed significance threshold of $0.05$ nats on `TinyLM` ($0.06$ loss or $3\%$ accuracy on `FashionCNN`).

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_test-models-initial-loss" name="ex_test-models-initial-loss"></a>**Initial loss before training.**
    1. If logits $z_1, \ldots, z_V$ are drawn i.i.d. from $\mathcal{N}(0, s^2)$ independently of the target, use $\sum_{i=1}^V e^{z_i} \approx V \mathbb{E}[e^{z_i}] = V e^{s^2/2}$ to show that the expected initial cross-entropy is approximately $\ln V + s^2 / 2$.
    1. Given LayerNorm outputs of mean $0$ and variance $1$ and head weights/biases drawn from $\mathcal{U}(-1/\sqrt{128}, 1/\sqrt{128})$, show that $s^2 = 129/384 \approx 1/3$ and $\ln 256 + 1/6 \approx 5.71$ nats, matching the step-$1$ loss of `TinyLM`. What is the initial loss if the head weights and bias are initialized to zero?

1. <a id="ex_test-models-diagnosis" name="ex_test-models-diagnosis"></a>[code] **Diagnosing loss curves on `FashionCNN`.** Train `FashionCNN` with plain SGD across $\eta \in \{0.003, 0.03, 0.3, 1.0\}$ and plot the step losses on a logarithmic step axis against the uniform baseline $\ln 10 \approx 2.3026$. For the run that stalls near $\ln 10$, inspect the fraction of dead ReLU activations across a minibatch to explain why gradients vanish.

1. <a id="ex_test-models-edge" name="ex_test-models-edge"></a>[code] **The edge of divergence on `TinyLM`.** Sweep plain SGD on `TinyLM` across $\eta \in \{0.7, 1.0, 1.4, 2.0\}$ across $5$ seeds (`lr_sweep(..., verbose=False)`). Record the survival rate, the step at which divergent runs fail, and the lowest surviving loss.

1. <a id="ex_test-models-range" name="ex_test-models-range"></a>[code] **Multi-seed spread and standard error.** ● Run $20$ seeds of `TinyLM` with AdamW ([Section 9.5](#sec_adam)) at $\eta = 3 \times 10^{-3}$ (`weight_decay=0`), compare the sample standard deviation $\sigma$ of `final_loss` against the normal range estimator $\text{range}/3.7$, and compute how many seeds $k$ are required to detect a $0.005$-nat difference at two standard errors ($\sigma\sqrt{2/k}$).

1. <a id="ex_test-models-held-out" name="ex_test-models-held-out"></a>[code] **Training loss vs. validation loss and overfitting small corpora.**
    1. Explain why `final_loss` (averaged over the last $100$ training steps) is slightly higher ($0.02\text{--}0.03$ nats) than the post-step-$2000$ validation loss on `TinyLM`, and verify by evaluating the final checkpoint on held-out training windows.
    1. Restrict the corpus to $100{,}000$ bytes via `WikiText103(batch_size=64, num_steps=64, num_train=100000)` ($\sim 80$ epochs in $2{,}000$ steps) and plot training vs. validation loss every $250$ steps (`every=250`).

1. <a id="ex_test-models-landmarks" name="ex_test-models-landmarks"></a>[code] **Count-based $n$-gram landmarks.** Compute the empirical byte unigram entropy ($\sim 3.2$ nats) and add-one smoothed bigram ($\sim 2.5$ nats) and trigram cross-entropies from the first $10^7$ training bytes of `WikiText103` evaluated on the validation split, and compare them against the $2{,}000$-step SGD (about $2.1$ nats) and AdamW ($1.59$ nats, [Section 9.5](#sec_adam)) losses of `TinyLM`.

[Discussions](https://d2l.discourse.group/t/36884)

## Momentum <a id="sec_momentum" name="sec_momentum"></a>

In [Section 9.1](#sec_gd), we saw why plain gradient descent struggles on an ill-conditioned valley: the steepest curvature $\lambda_{\max}$ imposes the stability ceiling $\eta < 2/\lambda_{\max}$, forcing the flattest direction $\lambda_{\min}$ to contract by at most $O(1/\kappa)$ per step, where $\kappa = \lambda_{\max}/\lambda_{\min}$ is the condition number. Plain gradient descent is slow because each step relies solely on the instantaneous gradient $\mathbf{g}_t$. Yet the history of recent gradients carries clear geometric information: along the valley floor, successive gradients point consistently in the same direction, whereas across the steep walls they alternate in sign as the iterate overshoots from side to side.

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

Given gradient $\mathbf{g}_t$ at step $t$ (exact or minibatch), heavy-ball momentum maintains a velocity vector $\mathbf{v}_t$ initialized at $\mathbf{v}_0 = \mathbf{0}$ and updates:

$$
\begin{aligned}
\mathbf{v}_t &= \beta\, \mathbf{v}_{t-1} + \mathbf{g}_t, \\
\mathbf{x}_{t+1} &= \mathbf{x}_t - \eta\, \mathbf{v}_t,
\end{aligned}
$$

<p align="right">(9.4.1)</p>

<a id="eq_momentum" name="eq_momentum"></a>

where $\beta \in [0, 1)$ is the momentum coefficient ($\beta = 0$ recovers gradient descent). Unrolling the recursion expresses the velocity as an exponentially weighted sum of all past gradients:

$$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k} = \mathbf{g}_t + \beta\, \mathbf{g}_{t-1} + \beta^2\, \mathbf{g}_{t-2} + \cdots + \beta^{t-1}\, \mathbf{g}_1.$$

Consider what this weighted sum does to the two coordinates of the valley $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4$) at $\eta = 0.6$—above the plain gradient descent stability limit $2/\lambda_2 = 0.5$, where plain gradient descent diverges along $x_2$ by factor $1 - 4(0.6) = -1.4$ per step. Adding momentum $\beta = 0.5$ stabilizes the trajectory and brings both coordinates within $0.01$ of the origin in $20$ steps:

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

* **Persistent gradients (flat floor):** When successive gradients remain nearly constant ($\mathbf{g}_{t-k} \approx \mathbf{g}$), the velocity builds up to $\mathbf{v}_t \approx (1 + \beta + \beta^2 + \cdots)\mathbf{g} = \frac{1}{1-\beta}\mathbf{g}$, yielding the **effective step size**
  $$\eta_\textrm{eff} = \frac{\eta}{1-\beta}.$$
* **Alternating gradients (steep walls):** When successive gradients alternate in sign ($\mathbf{g}_{t-k} \approx (-1)^k \mathbf{g}$), the geometric series sums to $1 - \beta + \beta^2 - \cdots = \frac{1}{1+\beta}$, damped to an effective step size of $\frac{\eta}{1+\beta}$.

[Figure: The velocity $v_t = \beta v_{t-1} + g_t$ (blue) for unit gradients…](#fig_opt_momentum_gain) shows both cases for gradients of unit size.

![The velocity $v_t = \beta v_{t-1} + g_t$ (blue) for unit gradients $g_t$ (gray bars) at $\beta = 0.5$. Left: gradients of the same sign add up, and $v_t$ approaches $1/(1-\beta) = 2$. Right: gradients of alternating sign largely cancel, and $v_t$ settles into an oscillation of amplitude $1/(1+\beta) = 2/3$.](img/mdl-opt-momentum-gain.svg)

<a id="fig_opt_momentum_gain" name="fig_opt_momentum_gain"></a>

At $\eta = 0.6$ and $\beta = 0.5$, momentum amplifies progress along the valley floor to $\eta_{\text{eff}} = 0.6 / 0.5 = 1.2$ while damping oscillations across the steep wall to $0.6 / 1.5 = 0.4 < 0.5$. Consequently, the stability ceiling for curvature $\lambda$ rises from $\eta\lambda < 2$ to $\eta\lambda < 2(1 + \beta)$ (Exercise [Equivalent forms of Nesterov momentum and stability](#ex_momentum-stability)).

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

Increasing $\beta$ from $0.9$ to $0.99$ expands both the memory horizon and the effective step size $\eta_{\text{eff}} = \eta/(1-\beta)$ tenfold (from $10$ steps to $100$ steps).

Under stochastic gradients $\mathbf{g}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t$, does averaging over $1/(1-\beta)$ steps shrink the stationary noise ball of [Section 9.2](#sec_sgd)? No: each noise perturbation $\boldsymbol{\xi}_t$ enters $\mathbf{v}_t$ with weight $1$ and decays as $\beta^k$ over subsequent steps, contributing a cumulative displacement of $\eta(1 + \beta + \beta^2 + \cdots)\boldsymbol{\xi}_t = \eta_{\text{eff}}\boldsymbol{\xi}_t$. Thus, at matched effective step size $\eta_{\text{eff}} = \eta/(1-\beta)$, SGD with and without momentum settle into stationary noise balls of nearly identical variance (Exercise [Momentum under minibatch noise across batch sizes](#ex_momentum-momentum-under-minibatch-noise)). When increasing $\beta$ in a noise-limited run, $\eta$ should therefore be scaled proportional to $1 - \beta$ to hold $\eta_{\text{eff}}$ constant.

### Acceleration and Critical Damping <a id="subsec_momentum_acceleration" name="subsec_momentum_acceleration"></a>

What choice of $(\eta, \beta)$ is optimal on a quadratic with eigenvalues $\lambda_{\min} \le \cdots \le \lambda_{\max}$ and condition number $\kappa = \lambda_{\max}/\lambda_{\min}$? Polyak (1964) proved that setting

$$
\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2},
\qquad
\beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{2}
$$

<p align="right">(9.4.2)</p>

<a id="eq_momentum-optimal" name="eq_momentum-optimal"></a>

achieves the worst-case per-step contraction factor

$$\rho^\star = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}},$$

reducing the steps needed to reach relative accuracy $\epsilon$ from $\frac{\kappa}{2}\log(1/\epsilon)$ to $\frac{\sqrt{\kappa}}{2}\log(1/\epsilon)$ ([Momentum and Acceleration](32_chapter_mdl-optimization.md#subsec_mdl-momentum-acceleration)).

To see why the contraction factor equals $\sqrt{\beta^\star}$, substitute $\eta v_t = x_t - x_{t+1}$ into the 1D velocity update along an eigenvector of curvature $\lambda$ to obtain the second-order linear recurrence

$$x_{t+1} = (1 + \beta - \eta\lambda)\, x_t - \beta\, x_{t-1},$$

<p align="right">(9.4.3)</p>

<a id="eq_momentum-recurrence" name="eq_momentum-recurrence"></a>

whose characteristic polynomial is $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$. By Vieta's formulas, the product of the two roots is $z_1 z_2 = \beta$. Whenever the discriminant $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta$ is non-positive (which occurs for all $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$), the roots form a complex-conjugate pair of identical modulus $|z_1| = |z_2| = \sqrt{\beta}$, independent of the curvature $\lambda$ ([Figure: Per-step contraction factor of heavy-ball momentum along curvature…](#fig_opt_critical_damping)).

![Per-step contraction factor of heavy-ball momentum along curvature $\lambda$ as a function of $\beta$. Convergence is fastest at the critical damping threshold $\beta_\textrm{c} = (1 - \sqrt{\eta\lambda})^2$; below $\beta_\textrm{c}$ the mode is overdamped, while above $\beta_\textrm{c}$ it oscillates with modulus $\sqrt{\beta}$.](img/mdl-opt-critical-damping.svg)

<a id="fig_opt_critical_damping" name="fig_opt_critical_damping"></a>

The optimal parameters [Eq. 9.4.2](#eq_momentum-optimal) equate the critical damping thresholds of the flattest and steepest eigenvalues, $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$, critically damping both extreme modes while ensuring that every intermediate eigenvalue $\lambda \in [\lambda_{\min}, \lambda_{\max}]$ lies in the underdamped complex-root regime and contracts at rate $\sqrt{\beta^\star}$.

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

Notice the fourth row ($\eta = 0.3, \beta = 0.8$): choosing $\beta$ well above the critical threshold $\beta_{\text{c}}$ leaves both coordinates underdamped with modulus $\sqrt{0.8} \approx 0.894$, causing the trajectory to overshoot and ring around the origin:

<a id="momentum-acceleration-and-damping" name="momentum-acceleration-and-damping"></a>

```python
d2l.show_trace_2d(f_valley, d2l.train_2d(momentum_2d, valley_grad, eta=0.3,
                                         beta=0.8))
```

### Momentum on Data <a id="momentum-on-data" name="momentum-on-data"></a>

Our analysis predicts two distinct regimes when training on data:

1. **Curvature-limited regime (accurate gradients, large $\kappa$):** Momentum permits a larger effective step $\eta_{\text{eff}}$ and reduces the required iteration count by a large factor.
2. **Noise-limited regime (small minibatches):** The stationary noise floor is governed by $\eta_{\text{eff}} = \eta/(1-\beta)$, so adding $\beta = 0.9$ shifts the optimal learning rate down by a factor of $1 - \beta = 0.1$ while achieving comparable convergence speed.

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

We now sweep `d2l.lr_sweep` across `grids` for both models at $\beta \in \{0.0, 0.9\}$, recording each configuration's best learning rate, steps to reach its target loss, and final loss:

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

* On full-batch **softmax regression**, adding momentum $\beta = 0.9$ increases the optimal learning rate from $\eta = 0.125$ to $\eta = 0.4$ ($\eta_{\text{eff}} = 4.0$, a $32\times$ larger effective step), cutting the steps needed to reach loss $0.5$ by more than $6\times$ ($625 \to 100$ steps) and lowering the final loss from $0.472$ to $0.365$.
* On small-batch **`FashionCNN`** ($b = 32$), the run is noise-limited: the optimal learning rate drops from $\eta \approx 0.1$–$0.2$ at $\beta = 0$ to $\eta \approx 0.02$–$0.04$ at $\beta = 0.9$ (a factor of $5$–$10$ that keeps the effective step $\eta_{\text{eff}}$ within one step of the factor-of-two grid of its $\beta = 0$ value), and both configurations reach loss $0.3$ and final losses of $0.26$–$0.30$ within the single-seed variation of [Section 9.3](#sec_test_models).

### Nesterov Momentum <a id="nesterov-momentum" name="nesterov-momentum"></a>

In the underdamped run ($\eta = 0.3, \beta = 0.8$), heavy-ball momentum overshot the minimum because it evaluated the gradient at the current position $\mathbf{x}_t$ rather than at the point where the velocity was about to carry it. Nesterov (1983) proposed evaluating the gradient at the **look-ahead point** $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ ([Figure: One step of heavy-ball versus Nesterov momentum from the same iterate…](#fig_opt_nesterov_lookahead)):

$$
\begin{aligned}
\mathbf{v}_t &= \beta\, \mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta \beta\, \mathbf{v}_{t-1}), \\
\mathbf{x}_{t+1} &= \mathbf{x}_t - \eta\, \mathbf{v}_t.
\end{aligned}
$$

<p align="right">(9.4.4)</p>

<a id="eq_nesterov" name="eq_nesterov"></a>

![One step of heavy-ball versus Nesterov momentum from the same iterate and velocity. Heavy-ball evaluates the gradient at $\mathbf{x}_t$ and overshoots; Nesterov evaluates the gradient at the look-ahead point $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$, applying an immediate restoring correction.](img/mdl-opt-nesterov-lookahead.svg)

<a id="fig_opt_nesterov_lookahead" name="fig_opt_nesterov_lookahead"></a>

Evaluating the gradient at the look-ahead point introduces anticipatory damping that suppresses steep-direction oscillations. The guarantees are also broader than those of heavy-ball momentum. With the constant $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$, Nesterov momentum attains the $\sqrt{\kappa}$ rate on every smooth, strongly convex function, not only on quadratics. With the increasing schedule $\beta_t = (t-1)/(t+2)$, it achieves the optimal $O(1/t^2)$ convergence rate on general smooth convex objectives (Nesterov, 2018) ([Momentum and Acceleration](32_chapter_mdl-optimization.md#subsec_mdl-momentum-acceleration)). We use a constant $\beta$ here:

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

In practice, $\beta = 0.9$ is a robust default across most architectures, with the learning rate tuned via the effective step $\eta_{\text{eff}} = \eta/(1-\beta)$. However, momentum still applies a single scalar step size to all coordinates. When gradient scales differ by orders of magnitude across layers, as in Transformers, we need per-coordinate adaptive scaling ([Section 9.5](#sec_adam)).

### Summary <a id="summary-4" name="summary-4"></a>

Heavy-ball momentum updates parameters along an exponentially decaying velocity $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t$ with memory horizon $1/(1-\beta)$, amplifying persistent gradient directions to an effective step $\eta_{\text{eff}} = \eta/(1-\beta)$ while damping sign-alternating directions to $\eta/(1+\beta)$ and raising the stability ceiling to $\eta\lambda < 2(1+\beta)$. On a quadratic bowl with condition number $\kappa$, critically damping the extreme eigenvalues at $(\eta^\star, \beta^\star)$ lowers the iteration complexity from $O(\kappa)$ to $O(\sqrt{\kappa})$. Nesterov momentum evaluates the gradient at the look-ahead point $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$, providing anticipatory damping that suppresses underdamped ringing and extends acceleration to general smooth convex functions. Under minibatch noise, momentum preserves the stationary noise ball at matched effective step $\eta_{\text{eff}} = \eta/(1-\beta)$, yielding large speedups in curvature-limited regimes while requiring $\eta \propto 1 - \beta$ in noise-limited regimes.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_momentum-momentum-learning-rate-together" name="ex_momentum-momentum-learning-rate-together"></a>[code] **Momentum and learning rate grid.** Run `momentum_2d` on `f_valley` across $\beta \in \{0, 0.25, 0.5, 0.8\}$ and $\eta \in \{0.1, 0.3, 0.6, 1.0\}$ for up to $1{,}000$ steps. Tabulate the steps required to reach $\|\mathbf{x}_t\| \le 10^{-3}$ (or divergence) and compare the empirical optimum at each $\eta$ against $\beta^\star$ [Eq. 9.4.2](#eq_momentum-optimal) and $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$.

1. <a id="ex_momentum-velocity-noise" name="ex_momentum-velocity-noise"></a>**Velocity noise-to-signal ratio.** For $\mathbf{g}_t = \mathbf{g} + \boldsymbol{\xi}_t$ with i.i.d. zero-mean noise of variance $\sigma^2$ per coordinate, show that $\mathbf{v}_t$ in [Eq. 9.4.1](#eq_momentum) has stationary mean $\mathbf{g}/(1-\beta)$ and stationary variance $\sigma^2/(1-\beta^2)$, reducing the velocity's noise-to-signal ratio by $\sqrt{(1-\beta)/(1+\beta)}$.

1. **Equivalent forms of Nesterov momentum and stability.**
    1. <a id="ex_momentum-two-forms-nesterov-momentum" name="ex_momentum-two-forms-nesterov-momentum"></a>Show by induction that the library form $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{y}_t)$, $\mathbf{y}_{t+1} = \mathbf{y}_t - \eta(\nabla f(\mathbf{y}_t) + \beta\mathbf{v}_t)$ produces the exact same velocities as [Eq. 9.4.4](#eq_nesterov) with $\mathbf{y}_t = \mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$.
    1. <a id="ex_momentum-stability" name="ex_momentum-stability"></a>Prove from [Eq. 9.4.3](#eq_momentum-recurrence) that both roots of $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ lie strictly inside the unit circle for $0 \le \beta < 1$ if and only if $0 < \eta\lambda < 2(1+\beta)$.

1. <a id="ex_momentum-averaged-form" name="ex_momentum-averaged-form"></a>**The exponentially averaged momentum form.** Compare [Eq. 9.4.1](#eq_momentum) against the normalized EMA form $\mathbf{m}_t = \beta\mathbf{m}_{t-1} + (1-\beta)\mathbf{g}_t$, $\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha\mathbf{m}_t$ used in Adam ([Section 9.5](#sec_adam)). Show that $\mathbf{m}_t = (1-\beta)\mathbf{v}_t$, so both trajectories coincide when $\alpha = \eta/(1-\beta) = \eta_{\text{eff}}$.

1. <a id="ex_momentum-momentum-under-minibatch-noise" name="ex_momentum-momentum-under-minibatch-noise"></a>[code] **Momentum under minibatch noise across batch sizes.** ●
    1. On $f(x) = \frac{\lambda}{2}x^2$ with noisy gradient $g_t = \lambda x_t + \xi_t$, compare the stationary iterate variance of plain SGD at step size $\alpha$ against momentum ($\beta = 0.9$) at $\eta = (1-\beta)\alpha$ for $\alpha\lambda \in \{0.05, 0.2\}$.
    1. Train `d2l.FashionCNN` for $1{,}000$ steps at batch sizes $b \in \{32, 500, 6000\}$ with $\beta \in \{0, 0.9\}$ at matched effective step $\eta/(1-\beta) = 0.2$, then sweep $\eta$ at $b = 6000$ to verify that momentum accelerates training once the batch size is large enough to enter the curvature-limited regime.

[Discussions](https://d2l.discourse.group/t/1070)

## Adam and AdamW <a id="sec_adam" name="sec_adam"></a>

In [Section 9.3](#sec_test_models), plain minibatch SGD required a learning rate of $\eta = 0.5$ on `TinyLM` to reach a loss of about $2.1$ nats/byte. Adam with $\eta = 3 \times 10^{-3}$, a learning rate more than a hundred times smaller, reaches $1.59$ nats/byte in the same $2{,}000$ steps, as we will measure below. Why does an optimizer with a hundredfold smaller nominal learning rate train faster, and why is it the universal default for Transformers?

Momentum ([Section 9.4](#sec_momentum)) averages gradients over time but still applies a single scalar step size to every parameter. Yet in deep networks, and especially in Transformers, gradient magnitudes vary by orders of magnitude across embeddings, attention projections, MLP layers, and normalization parameters. **Adam** (*Adaptive Moment Estimation*, Kingma & Ba (2014)) combines momentum with a per-coordinate root-mean-square (RMS) gradient preconditioner developed through **AdaGrad** (Duchi et al., 2011) and **RMSProp** (Tieleman & Hinton, 2012). Dividing each coordinate's update by its own historical gradient scale makes the learning rate $\eta$ a direct step length in parameter space rather than a multiplier on raw gradients.

That same per-coordinate division, however, breaks standard $\ell_2$ regularization: adding $\frac{\lambda}{2}\|\mathbf{x}\|^2$ to the loss rescales each weight's decay rate by the inverse of its gradient scale. Loshchilov & Hutter (2019) resolved this by decoupling weight decay from the adaptive preconditioner, creating **AdamW**. In this section, we trace the progression from AdaGrad and RMSProp to Adam, measure coordinate gradient scales and compare Adam against SGD with momentum on `TinyLM`, derive AdamW and its weight-decay timescale $\tau = 1/(\eta\lambda)$ and equilibrium norm, and detail which parameter groups must be exempt from weight decay.

<a id="adam" name="adam"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="adam-adam-and-adamw-1" name="adam-adam-and-adamw-1"></a>

```python
import copy
import random
```

### Per-Coordinate Adaptive Learning Rates <a id="per-coordinate-adaptive-learning-rates" name="per-coordinate-adaptive-learning-rates"></a>

#### AdaGrad and RMSProp <a id="adagrad-and-rmsprop" name="adagrad-and-rmsprop"></a>

In models with sparse or heterogeneous features (such as token embeddings where common tokens appear in every minibatch and rare tokens appear only occasionally), a single global learning rate cannot serve all coordinates. **AdaGrad** (Duchi et al., 2011) accumulates the running sum of squared gradients $\mathbf{s}_t$ elementwise and scales each coordinate's step inversely by $\sqrt{\mathbf{s}_t + \epsilon}$:

$$
\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t,
$$

<p align="right">(9.5.1)</p>

<a id="eq_adagrad" name="eq_adagrad"></a>

where $\mathbf{s}_0 = \mathbf{0}$ and $\epsilon > 0$ prevents division by zero. On an axis-aligned valley, scaling each coordinate by its own gradient magnitude automatically cancels the directional curvature difference, acting as a gradient-only approximation to the diagonal preconditioner of [Newton's Method and Preconditioning](#subsec_gd-preconditioning) ([Per-Coordinate Step Sizes](32_chapter_mdl-optimization.md#subsec_mdl-per-coordinate)).

<a id="adam-per-coordinate-learning-rates-1" name="adam-per-coordinate-learning-rates-1"></a>

```python
def adagrad_2d(x1, x2, s1, s2, f_grad, eta=2.0, eps=1e-6):
    g1, g2 = f_grad(x1, x2)
    s1, s2 = s1 + g1 ** 2, s2 + g2 ** 2
    x1 -= eta / math.sqrt(s1 + eps) * g1
    x2 -= eta / math.sqrt(s2 + eps) * g2
    return x1, x2, s1, s2

d2l.show_trace_2d(d2l.f_valley, d2l.train_2d(adagrad_2d, d2l.valley_grad))
```

Because $\mathbf{s}_t$ accumulates squared gradients monotonically without bound, AdaGrad's effective step size decays as $O(t^{-1/2})$ under persistent stochastic gradients, eventually halting progress on non-convex deep networks. **RMSProp** (Tieleman & Hinton, 2012) replaces the cumulative sum with an exponential moving average (EMA) $\mathbf{v}_t$ of squared gradients over a window of $\sim 1/(1-\beta_2)$ steps:

$$
\mathbf{v}_t = \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{v}_t + \epsilon}} \odot \mathbf{g}_t.
$$

<p align="right">(9.5.2)</p>

<a id="eq_rmsprop" name="eq_rmsprop"></a>

*(Note: following standard optimization notation, $\mathbf{v}_t$ here denotes the second-moment squared-gradient average rather than the velocity vector of [Section 9.4](#sec_momentum).)* By forgetting ancient gradients, RMSProp maintains a non-vanishing step size even from a moderate learning rate $\eta = 0.4$:

<a id="adam-rmsprop-forgetting-on-purpose-1" name="adam-rmsprop-forgetting-on-purpose-1"></a>

```python
def rmsprop_2d(x1, x2, v1, v2, f_grad, eta=0.4, beta2=0.9, eps=1e-6):
    g1, g2 = f_grad(x1, x2)
    v1 = beta2 * v1 + (1 - beta2) * g1 ** 2
    v2 = beta2 * v2 + (1 - beta2) * g2 ** 2
    x1 -= eta / math.sqrt(v1 + eps) * g1
    x2 -= eta / math.sqrt(v2 + eps) * g2
    return x1, x2, v1, v2

d2l.show_trace_2d(d2l.f_valley, d2l.train_2d(rmsprop_2d, d2l.valley_grad))
```

Notice two properties of [Eq. 9.5.2](#eq_rmsprop):

1. **Early step amplification without bias correction:** Because $\mathbf{v}_0 = \mathbf{0}$, the first step has $\mathbf{v}_1 = (1 - \beta_2)\mathbf{g}_1^2$, causing an oversized initial jump of magnitude $\eta/\sqrt{1-\beta_2} \approx 3.16\,\eta$ at $\beta_2 = 0.9$ (and $31.6\,\eta$ at $\beta_2 = 0.999$).
2. **Normalized step length:** Whenever a coordinate's gradient has roughly steady magnitude, $\sqrt{v_t} \approx |g_t|$ and the update has magnitude $\approx \eta$ regardless of how small $|g_t|$ becomes. Near a minimum, a constant-rate adaptive method therefore oscillates within an $O(\eta)$ neighborhood until $\eta$ is decayed by a schedule ([Section 9.7](#sec_scheduler)).

#### Adam and Bias Correction <a id="adam-and-bias-correction" name="adam-and-bias-correction"></a>

**Adam** (Kingma & Ba, 2014) combines an EMA of the first moment (momentum, $\mathbf{m}_t$) with an EMA of the uncentered second moment ($\mathbf{v}_t$), and applies exact **bias correction** to both estimators. Unrolling $\mathbf{v}_t = (1-\beta_2)\sum_{s=1}^t \beta_2^{t-s}\mathbf{g}_s^2$ from $\mathbf{v}_0 = \mathbf{0}$ shows that the weights sum to $1 - \beta_2^t$ rather than $1$. Dividing by $1 - \beta_1^t$ and $1 - \beta_2^t$ yields unbiased moment estimators $\hat{\mathbf{m}}_t$ and $\hat{\mathbf{v}}_t$:

$$
\begin{aligned}
\mathbf{m}_t &= \beta_1\, \mathbf{m}_{t-1} + (1 - \beta_1)\, \mathbf{g}_t,
\qquad &
\hat{\mathbf{m}}_t &= \frac{\mathbf{m}_t}{1 - \beta_1^t}, \\
\mathbf{v}_t &= \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad &
\hat{\mathbf{v}}_t &= \frac{\mathbf{v}_t}{1 - \beta_2^t}.
\end{aligned}
$$

<p align="right">(9.5.3)</p>

<a id="eq_adam-moments" name="eq_adam-moments"></a>

The parameter update divides the bias-corrected first moment by the coordinate RMS scale $\sqrt{\hat{\mathbf{v}}_t}$:

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}.
$$

<p align="right">(9.5.4)</p>

<a id="eq_adam-update" name="eq_adam-update"></a>

Standard defaults are $\beta_1 = 0.9$, $\beta_2 = 0.999$ (or $\beta_2 = 0.95$ in large language model training (Brown, 2020)), and $\epsilon = 10^{-8}$. At $t = 1$, $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ and $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, so the initial step is exactly $-\eta\,\operatorname{sign}(\mathbf{g}_1)$.

More generally, rescaling any coordinate of the objective by a positive constant $c > 0$ multiplies both $\hat{m}_{t,i}$ and $\sqrt{\hat{v}_{t,i}}$ by $c$, leaving their ratio invariant (for $\epsilon \to 0$). Thus, **under Adam, $\eta$ specifies a direct coordinate step length in parameter space**: a coordinate with consistent gradient sign moves by $\approx \eta$ per step, whereas a coordinate dominated by zero-mean noise moves by $\approx \eta\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23\,\eta$.

<a id="adam-adam-on-the-valley-1" name="adam-adam-on-the-valley-1"></a>

```python
def adam_2d(x1, x2, s1, s2, f_grad, eta=0.4, beta1=0.9, beta2=0.999,
            eps=1e-8):
    def update(x, g, state):  # state: (m, v, t), 0 before the first step
        m, v, t = state if state else (0, 0, 0)
        m, v = beta1 * m + (1 - beta1) * g, beta2 * v + (1 - beta2) * g ** 2
        m_hat, v_hat = m / (1 - beta1 ** (t + 1)), v / (1 - beta2 ** (t + 1))
        return x - eta * m_hat / (math.sqrt(v_hat) + eps), (m, v, t + 1)
    g1, g2 = f_grad(x1, x2)
    (x1, s1), (x2, s2) = update(x1, g1, s1), update(x2, g2, s2)
    return x1, x2, s1, s2

path = d2l.train_2d(adam_2d, d2l.valley_grad, steps=200, beta2=0.999)
d2l.show_trace_2d(d2l.f_valley, path)
```

Implementing Adam from scratch requires maintaining the step counter $t$ and the two buffers $(\mathbf{m}, \mathbf{v})$ for each parameter tensor:

<a id="adam-adam-both-moments-debiased-1" name="adam-adam-both-moments-debiased-1"></a>

```python
class Adam(torch.optim.Optimizer):
    """Adam from scratch: steps scaled by two debiased moving averages."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            (beta1, beta2), lr, eps = group['betas'], group['lr'], group['eps']
            for p in group['params']:
                if p.grad is None:  # A parameter that received no gradient
                    continue
                state = self.state[p]
                if not state:  # First step: t = 0 and m = v = 0
                    state.update(t=0, m=torch.zeros_like(p),
                                 v=torch.zeros_like(p))
                state['t'] += 1
                t, m, v = state['t'], state['m'], state['v']
                m.mul_(beta1).add_(p.grad, alpha=1 - beta1)
                v.mul_(beta2).add_(p.grad ** 2, alpha=1 - beta2)
                m_hat, v_hat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
                p.sub_(lr * m_hat / (v_hat.sqrt() + eps))
```

### Adam on a Language Model <a id="adam-on-a-language-model" name="adam-on-a-language-model"></a>

#### Gradient Scales and Comparison with SGD on `TinyLM` <a id="subsec_adam-where-wins" name="subsec_adam-where-wins"></a>

Why is per-coordinate scaling so critical for Transformers? To measure gradient scales across `TinyLM` ([The Language Model TinyLM](#subsec_tinylm)), we first load the `WikiText103` dataset ($b = 64$, window length $64$):

<a id="adam-adam-from-scratch-1" name="adam-adam-from-scratch-1"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=64)
```

Next we define `gradients(model, data)` to compute the root-mean-square (RMS) gradient of each parameter tensor over $10$ minibatches, `snapshot(model)` to clone parameter values, and an initial `TinyLM` instance with Adam ($\eta = 3 \times 10^{-3}$):

<a id="adam-gradient-scales-in-a-network-1" name="adam-gradient-scales-in-a-network-1"></a>

```python
def gradients(model, data, num_batches=10):
    """RMS over num_batches minibatches of each parameter's gradient."""
    device = d2l.try_gpu()
    sq = {name: 0 for name, _ in model.named_parameters()}
    for _, (X, Y) in zip(range(num_batches), data.train_dataloader()):
        model.zero_grad()
        loss = F.cross_entropy(model(X.to(device)).flatten(0, 1),
                               Y.to(device).flatten())
        loss.backward()
        for name, p in model.named_parameters():
            sq[name] += p.grad ** 2 / num_batches
    return {name: v.sqrt() for name, v in sq.items()}

def snapshot(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}

model = d2l.TinyLM(len(data.vocab)).to(d2l.try_gpu())
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
```

Grouping tensors into the $8$ functional parameter kinds via `rms_by_kind`, we compare their RMS gradient magnitudes at step $0$ and step $500$ alongside the normalized Adam step length $\|\Delta\mathbf{x}\|_{\text{RMS}} / \eta$:

<a id="adam-gradient-scales-in-a-network-2" name="adam-gradient-scales-in-a-network-2"></a>

```python
KINDS = ['token_emb', 'pos_emb', 'qkv', 'proj', 'mlp', 'head']

def rms_by_kind(tensors):
    """RMS of the entries of each kind of parameter, from {name: tensor}."""
    sums, counts = {}, {}
    for name, t in tensors.items():
        kind = (('LayerNorm' if 'norm' in name else 'biases')
                if len(t.shape) == 1 else
                next(k for k in KINDS if k in name))
        sums[kind] = sums.get(kind, 0) + float((t ** 2).sum())
        counts[kind] = counts.get(kind, 0) + math.prod(t.shape)
    return {kind: math.sqrt(sums[kind] / counts[kind]) for kind in sums}

grad_init = rms_by_kind(gradients(model, data))
d2l.train_steps(model, data, optimizer, num_steps=500)
grad_500 = rms_by_kind(gradients(model, data))
before = snapshot(model)
d2l.train_steps(model, data, optimizer, num_steps=1)
after = snapshot(model)
step = rms_by_kind({name: (before[name] - after[name]) / 3e-3
                    for name in before})
print(f'{"":<11}{"RMS gradient at step 0":>24}{"at step 500":>13}'
      f'{"Adam step / lr":>16}')
for kind in KINDS + ['LayerNorm', 'biases']:
    print(f'{kind:<11}{grad_init[kind]:>24.1e}{grad_500[kind]:>13.1e}'
          f'{step[kind]:>16.2f}')
ratio = lambda column: max(column.values()) / min(column.values())
print(f'{"max / min":<11}{ratio(grad_init):>24.0f}{ratio(grad_500):>13.0f}'
      f'{ratio(step):>16.1f}')
```

Raw gradient magnitudes span a **$40\times$ range** at initialization (from $\sim 2 \times 10^{-4}$ on token embeddings to $\sim 7 \times 10^{-3}$ on biases) and a **$15\times$ range** at step $500$. Under SGD, a single scalar learning rate moves the groups with the largest gradients (biases, LayerNorm, the output head) $15\text{--}40\times$ faster than the embeddings; under Adam, the normalized step size across all eight parameter groups lies within a narrow $2\times$ band ($0.1\eta\text{--}0.3\eta$, close to the pure-noise ratio $\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23$).

Because gradient scales in `TinyLM` lie around $10^{-4}\text{--}10^{-2}$ and Adam's EMA includes $(1-\beta_1) = 0.1$, Adam at $\eta \sim 3 \times 10^{-3}$ produces parameter steps comparable in magnitude to SGD with momentum $0.9$ at $\eta \sim 0.3$. To compare both optimizers across $3$ shared seeds, we first set up the model and optimizer closures `make_lm`, `make_sgd`, and `make_adam`:

<a id="adam-comparison-on-the-language-model-1" name="adam-comparison-on-the-language-model-1"></a>

```python
make_lm = lambda: d2l.TinyLM(len(data.vocab))
make_sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr,
                                             momentum=0.9)
make_adam = lambda model, lr: torch.optim.Adam(model.parameters(), lr)
seeds = [random.getrandbits(31) for _ in range(3)]
```

We then sweep SGD with momentum across $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ and Adam across $\eta \in \{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\}$ from identical initial weights per seed:

<a id="adam-the-race-on-the-language-model-2" name="adam-the-race-on-the-language-model-2"></a>

```python
def sweep(make_optimizer, lrs):
    """Loss curves of one run per learning rate and seed, printing the final
    losses; the runs of one seed start from the same initialization."""
    runs = [d2l.lr_sweep(make_lm, make_optimizer, data, lrs, seed,
                         verbose=False)[0] for seed in seeds]
    for lr in lrs:
        print(f'  lr {lr:<7g}', *(f'{d2l.final_loss(run[lr]):6.3f}'
                                  for run in runs))
    return {lr: [run[lr] for run in runs] for lr in lrs}

print('final loss of three runs, SGD with momentum')
sgd_lm = sweep(make_sgd, [0.1, 0.3, 0.5, 1.0])
print('Adam')
adam_lm = sweep(make_adam, [3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
```

Summarizing each optimizer at its best learning rate (`best_rate`), we compare the usable learning-rate range (within $0.15$ nats of the optimum), steps to reach $1.8$ nats, maximum single-step loss spikes, and smoothed loss trajectories:

<a id="adam-the-race-on-the-language-model-3" name="adam-the-race-on-the-language-model-3"></a>

```python
def best_rate(curves):
    """The lr with the lowest mean final loss, and each lr's mean."""
    mean = {lr: sum(map(d2l.final_loss, runs)) / len(runs)
            for lr, runs in curves.items()}
    return min(mean, key=mean.get), mean

print(f'{"":6}{"best lr":>8}{"final loss":>17}   {"within 0.15 nats":<18}'
      f'{"steps to 1.8":<16}largest one-step rise')
for name, curves in [('SGD', sgd_lm), ('Adam', adam_lm)]:
    best, mean = best_rate(curves)
    runs = curves[best]
    finals = [d2l.final_loss(run) for run in runs]
    usable = [f'{lr:g}' for lr in curves if mean[lr] <= mean[best] + 0.15]
    steps = ' '.join(str(d2l.steps_to_reach(run, 1.8)) for run in runs)
    rises = ' '.join(f'{max(b - a for a, b in zip(run, run[1:])):.2f}'
                     for run in runs)
    print(f'{name:<6}{best:>8g}{min(finals):>8.3f} to {max(finals):.3f}   '
          f'{" ".join(usable):<18}{steps:<16}{rises}')
best_sgd, best_adam = best_rate(sgd_lm)[0], best_rate(adam_lm)[0]
d2l.plot(list(range(0, 2000, 25)),
         [d2l.smooth(sgd_lm[best_sgd][0]),
          d2l.smooth(adam_lm[best_adam][0])],
         'step', 'training loss',
         legend=[f'SGD + momentum, lr {best_sgd:g}',
                 f'Adam, lr {best_adam:g}'])
```

On `TinyLM`, Adam reaches a target loss of $1.8$ nats in nearly half the steps of SGD with momentum ($650\text{--}800$ vs. $1{,}100\text{--}1{,}500$), finishes at a lower final loss, operates across a $10\times$ usable learning-rate window ($10^{-3}$ to $10^{-2}$), and remains finite even at $\eta = 3 \times 10^{-2}$ because its normalized update length is bounded by $\eta$. SGD's best rate, $\eta = 0.3$, sits one grid step below divergence: its worst one-step loss spikes are several times Adam's, and at $\eta = 0.5$ most runs diverge to `inf`. On larger Transformers with subword vocabularies, this gap widens further due to block-level Hessian heterogeneity (Zhang et al., 2024) and heavy-tailed token frequencies (Kunstner et al., 2023; Kunstner et al., 2024).

In this run, one spike sets an SGD seed back so far that it never reaches $1.8$.

#### Role of $\epsilon$ and Limits of the Second-Moment Estimate <a id="subsec_adam-variance-estimate" name="subsec_adam-variance-estimate"></a>

In [Eq. 9.5.4](#eq_adam-update), $\epsilon$ caps the maximum effective coordinate learning rate at $\eta / \epsilon$; in the limit $\epsilon \gg \sqrt{\hat{v}_{t,i}}$, Adam reduces to SGD with momentum at step size $(1-\beta_1)\eta/\epsilon$. Conversely, when $\beta_2$ is too small, a short-memory second-moment estimate can weight frequent small gradients more heavily than occasional large opposing gradients—a phenomenon used by Reddi et al. (2019) to construct a synthetic periodic convex counterexample ($+4, -1, -1$) on which small-$\beta_2$ Adam fails to converge ([A Convex Counterexample to Adam](32_chapter_mdl-optimization.md#subsec_mdl-adam-counterexample); Exercise [Adversarial periodic gradients and second-moment repairs](#ex_adam-two-repairs-variance-estimate)). In practice, keeping $\beta_2 \in [0.95, 0.999]$ prevents this pathology without requiring monotonic running maxima (AMSGrad).

### Decoupled Weight Decay (AdamW) <a id="sec_adamw" name="sec_adamw"></a>

#### Coupled $\ell_2$ Regularization vs. Decoupled Weight Decay <a id="coupled-2-regularization-vs-decoupled-weight-decay" name="coupled-2-regularization-vs-decoupled-weight-decay"></a>

Under plain SGD ([Section 2.7](07_chapter_linear-regression.md#sec_weight_decay)), adding an $\ell_2$ penalty $\frac{\lambda}{2}\|\mathbf{x}\|^2$ to the objective adds $\lambda\mathbf{x}_t$ to the gradient, which is mathematically identical to shrinking the weights by $(1 - \eta\lambda)$ before each step:

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{x}_t)
= (1 - \eta\lambda)\,\mathbf{x}_t - \eta\,\mathbf{g}_t.
$$

<p align="right">(9.5.5)</p>

<a id="eq_l2-is-decay" name="eq_l2-is-decay"></a>

When the penalized gradient $\mathbf{g}_t + \lambda\mathbf{x}_t$ is fed into Adam, however, the penalty term is divided by the coordinate preconditioner $\sqrt{\hat{v}_{t,i}} + \epsilon$:

$$
\underbrace{\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}}_{\textrm{coupled $\ell_2$ penalty in Adam}}
\qquad \textrm{versus} \qquad
\underbrace{\eta\,\lambda\; x_{t,i}\vphantom{\frac{\eta}{\sqrt{\hat{v}_{t,i}}}}}_{\textrm{decoupled weight decay}}.
$$

<p align="right">(9.5.6)</p>

<a id="eq_coupled-decay" name="eq_coupled-decay"></a>

Under coupled $\ell_2$ regularization, weights with small loss gradients are decayed up to $10^3\times$ more aggressively than weights with large gradients—or, when $\lambda|x_{t,i}|$ dominates the loss gradient, Adam normalizes the penalty by its own magnitude and drives the weight toward zero at speed $\eta$ per step until $\lambda|x| \sim |g_{\text{loss}}|$.

Loshchilov & Hutter (2019) introduced **AdamW**, which decouples weight decay from the adaptive gradient step:

$$
\mathbf{x}_{t+1} = (1 - \eta\lambda)\,\mathbf{x}_t
- \eta\, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon},
$$

<p align="right">(9.5.7)</p>

<a id="eq_adamw" name="eq_adamw"></a>

where $\hat{\mathbf{m}}_t$ and $\hat{\mathbf{v}}_t$ are computed solely from the data loss gradient $\mathbf{g}_t$.

<a id="adamw-adamw-from-scratch-1" name="adamw-adamw-from-scratch-1"></a>

```python
class AdamW(torch.optim.Adam):
    """Adam with decoupled weight decay: shrink the weights, then step."""
    def __init__(self, params, lr=1e-3, weight_decay=0.01):
        super().__init__(params, lr)  # Adam's own weight_decay stays 0
        self.weight_decay = weight_decay

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    p.mul_(1 - group['lr'] * self.weight_decay)
        super().step()
```

To compare no decay, coupled `Adam + l2`, and decoupled `AdamW` on `TinyLM`, we first define `matrix_rms` to measure the entrywise RMS of the 2D non-embedding weight matrices and `train_tracked` to record both the step losses and the matrix RMS every $250$ steps:

<a id="adamw-coupled-and-decoupled-decay-compared-2" name="adamw-coupled-and-decoupled-decay-compared-2"></a>

```python
def matrix_rms(model):
    """RMS of the entries of the weight matrices, embeddings excluded."""
    W = torch.cat([p.detach().flatten() for name, p in model.named_parameters()
                   if p.ndim == 2 and 'emb' not in name])
    return float(W.square().mean().sqrt())

def train_tracked(make_optimizer, data, seed, num_steps, every=250):
    """Train TinyLM from seed with make_optimizer(params); return the losses,
    the matrix RMS at the start and every `every` steps, and the model."""
    torch.manual_seed(seed)
    model = d2l.TinyLM(len(data.vocab))
    optimizer = make_optimizer(model.parameters())
    losses, rms = [], [matrix_rms(model)]
    for _ in range(num_steps // every):
        losses += d2l.train_steps(model, data, optimizer, every)
        rms.append(matrix_rms(model))
    return losses, rms, model
```

Running all three configurations for $1{,}000$ steps at $\eta = 3 \times 10^{-3}$ and $\lambda = 0.1$ from a shared seed shows the dramatic difference between coupled $\ell_2$ penalty and decoupled weight decay:

<a id="adamw-one-number-two-meanings" name="adamw-one-number-two-meanings"></a>

```python
seed = random.getrandbits(31)
curves = {}
for name, make_optimizer in [
        ('no decay', lambda params: torch.optim.Adam(params, 3e-3)),
        ('Adam + ℓ2', lambda params: torch.optim.Adam(params, 3e-3,
                                                       weight_decay=0.1)),
        ('AdamW', lambda params: torch.optim.AdamW(params, 3e-3,
                                                    weight_decay=0.1))]:
    curves[name], rms, _ = train_tracked(make_optimizer, data, seed, 1000)
    print(f'{name:<10} final loss {d2l.final_loss(curves[name]):.3f}, RMS of '
          f'the weight matrices {rms[0]:.4f} -> {rms[-1]:.4f}')
d2l.plot(list(range(0, 1000, 25)), [d2l.smooth(c) for c in curves.values()],
         'step', 'training loss', legend=list(curves))
```

Coupled `Adam + l2` at $\lambda = 0.1$ collapses the hidden weight matrices from an initial RMS of $0.045$ down to $< 0.003$, destroying the network's representation and stalling at the unigram byte-frequency entropy ($\sim 3.2$ nats/byte). Decoupled `AdamW` trains cleanly alongside the unregularized baseline while bounding weight growth.

#### The Timescale of Decay and Equilibrium Norm <a id="subsec_wd-at-scale" name="subsec_wd-at-scale"></a>

Writing $\mathbf{u}_t = \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ for Adam's normalized update direction and unrolling [Eq. 9.5.7](#eq_adamw) over $t$ steps yields

$$
\mathbf{x}_t = (1 - \eta\lambda)^t\, \mathbf{x}_0
- \eta \sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\, \mathbf{u}_s.
$$

<p align="right">(9.5.8)</p>

<a id="eq_adamw-unrolled" name="eq_adamw-unrolled"></a>

Thus, AdamW expresses the parameters $\mathbf{x}_t$ as an exponentially weighted moving average of past updates with decay factor $1 - \eta\lambda \approx e^{-\eta\lambda}$ and characteristic **decay timescale**

$$\tau = \frac{1}{\eta\lambda}$$

steps (Wang & Aitchison, 2025). At $\eta = 3 \times 10^{-3}$ and $\lambda = 0.1$, the decay timescale is $\tau = 1 / 0.0003 \approx 3{,}333$ steps. Over a $T$-step run, weight decay acts across $T / \tau = T\eta\lambda$ timescales.

Over runs longer than $\tau = 1/(\eta\lambda)$, the initial weights decay away and each coordinate $x_{t,i}$ reaches a stochastic **equilibrium norm** where per-step shrinkage $\eta\lambda x_{t,i}$ balances the injection of normalized updates $-\eta n_{t,i}$ (with $n_{t,i} = g_{t,i}/\sqrt{\hat{v}_{t,i}}$ of unit mean square $\sigma^2 \approx 1$). By the exact same variance recursion as the SGD noise ball ([Section 9.2](#sec_sgd)) with $\lambda_{\text{decay}}$ in place of curvature:

$$
\begin{aligned}
\mathbb{E}\big[x_{t+1}^2\big] &= (1 - \eta\lambda)^2\, \mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2 \\
\Longrightarrow \quad \mathbb{E}\big[x_\infty^2\big] &\approx \frac{\eta\, \sigma^2}{2\lambda} \approx \frac{\eta}{2\lambda}.
\end{aligned}
$$

<p align="right">(9.5.9)</p>

<a id="eq_adamw-equilibrium" name="eq_adamw-equilibrium"></a>

Stabilizing the root-mean-square weight magnitude at $\text{RMS}(\mathbf{x}_\infty) \propto \sqrt{\eta / (2\lambda)}$ stabilizes the **relative angular update rate** of normalized weight matrices at $\eta / \text{RMS}(\mathbf{x}_\infty) \propto \sqrt{2\eta\lambda}$ (*rotational equilibrium*, Kosson et al. (2024)), preventing the uncontrolled $\sqrt{t}$ random-walk growth of unregularized weights that would otherwise decay the effective angular step size as $1/\sqrt{t}$ over long pretraining runs (DAngelo et al., 2024). When sweeping $\eta$, holding the per-step shrinkage $s = \eta\lambda$ (and thus the timescale $\tau = 1/s$) fixed decouples the learning-rate search from the decay timescale (Loshchilov & Hutter, 2019; Wang & Aitchison, 2025; Bergsma et al., 2025b).

#### Parameters Exempt from Weight Decay and Optimizer State Memory <a id="subsec_adamw-what-not-to-decay" name="subsec_adamw-what-not-to-decay"></a>

Standard Transformer recipes apply decoupled weight decay to the weight matrices and exempt biases and normalization parameters. OLMo 2 additionally exempts the embedding tables, and we adopt that choice here. Decay is then applied **only to 2D internal projection matrices** ($90\%$ of `TinyLM`), while two parameter groups are exempted ($\lambda = 0$):

1. **1D biases and LayerNorm/RMSNorm gain and shift vectors:** Normalization scales start near $1$ and directly control feature variance; decaying them toward zero distorts layer activations rather than regulating angular update speed.
2. **Token and positional embedding tables (the OLMo 2 exemption):** Token embedding rows receive gradients only when their token appears in a minibatch, whereas decoupled decay shrinks every row on every step, collapsing rare token representations and inflating downstream LayerNorm gradients (OLMo, 2025).

<a id="adamw-what-not-to-decay-1" name="adamw-what-not-to-decay-1"></a>

```python
model = d2l.TinyLM(len(data.vocab))
decay = [p for name, p in model.named_parameters()
         if p.ndim == 2 and 'emb' not in name]
no_decay = [p for name, p in model.named_parameters()
            if p.ndim != 2 or 'emb' in name]
optimizer = torch.optim.AdamW([
    {'params': decay, 'weight_decay': 0.1},
    {'params': no_decay, 'weight_decay': 0.0}], lr=3e-3)
n_decay = sum(p.numel() for p in decay)
n = n_decay + sum(p.numel() for p in no_decay)
print(f'decayed: {n_decay} of {n} parameters')
```

#### Optimizer State Memory <a id="subsec_adamw-memory" name="subsec_adamw-memory"></a>

Finally, maintaining the two per-parameter buffers $(\mathbf{m}_t, \mathbf{v}_t)$ doubles the static parameter memory footprint. In 32-bit floating point ($4$ bytes per scalar), each trainable parameter requires **$16$ bytes** of device memory: $4$ bytes for the parameter $\mathbf{x}$, $4$ bytes for the gradient $\mathbf{g}$, and $8$ bytes for the AdamW state $(\mathbf{m}, \mathbf{v})$ ([Section 13.4](19_chapter_computational-performance.md#sec_memory_precision)). For a $10^9$-parameter model, the optimizer state alone consumes $8\text{ GB}$ before storing any activations. Freezing parameters (leaving them out of the optimizer) or quantizing/factoring $(\mathbf{m}, \mathbf{v})$ directly eliminates or compresses this $8$-byte-per-parameter overhead.

While AdamW normalizes each weight entry independently, 2D weight matrices act as linear operators on activation vectors. [Section 9.6](#sec_muon) asks whether we can do even better by normalizing the update of each 2D weight matrix as a whole operator rather than entry by entry.

### Summary <a id="summary-5" name="summary-5"></a>

**AdaGrad** scales each coordinate inversely by the root of its cumulative squared gradients, **RMSProp** replaces that unbounded sum with a leaky exponential moving average $\mathbf{v}_t$, and **Adam** adds first-moment momentum $\mathbf{m}_t$ together with bias corrections $1 - \beta_1^t$ and $1 - \beta_2^t$. Dividing $\hat{\mathbf{m}}_t$ by $\sqrt{\hat{\mathbf{v}}_t}$ makes Adam invariant to diagonal rescaling of the gradient, turning $\eta$ into a direct coordinate step length in parameter space and equalizing update magnitudes across Transformer parameter groups whose raw gradients differ by $15\text{--}40\times$. **AdamW** decouples weight decay $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$ from the adaptive preconditioner, establishing a uniform decay timescale $\tau = 1/(\eta\lambda)$, an equilibrium weight RMS proportional to $\sqrt{\eta/(2\lambda)}$, and a steady relative angular step proportional to $\sqrt{2\eta\lambda}$. Standard recipes decay only 2D weight matrices while exempting 1D biases and normalization parameters (and, following OLMo 2, embedding tables), with $(\mathbf{m}_t, \mathbf{v}_t)$ accounting for $8$ of the $16$ bytes per trainable parameter in `float32`.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_adam-rotation" name="ex_adam-rotation"></a>[code] **Coordinate rotation vs. diagonal scale invariance.**
    1. Verify with `adam_2d` on `d2l.f_valley` that Adam is invariant to rescaling the objective by $c > 0$ (for $c \gg \epsilon$) and to changing $\lambda_2$ from $4$ to $400$.
    1. Rotate the valley by $45^\circ$ via $f(\mathbf{x}) = 0.05(x_1 + x_2)^2 + (x_1 - x_2)^2$. Run `adagrad_2d`, `rmsprop_2d`, and `adam_2d` at $\eta = 0.4$ for $2{,}000$ steps on the unrotated and rotated valleys (and with $\lambda_2 = 400$), and explain why rotating the eigenbasis away from the coordinate axes restores ill-conditioning for diagonal preconditioners.

1. <a id="ex_adam-constant-rate" name="ex_adam-constant-rate"></a>[code] **Constant-rate limit cycles and AMSGrad.** ●
    1. Show that if a 1D coordinate alternates as $x_t = (-1)^t a$ on $f(x) = \frac{\lambda}{2}x^2$ under Adam, its amplitude is $a = \frac{1-\beta_1}{1+\beta_1}\frac{\eta}{2}$ independent of $\lambda$.
    1. Run `adam_2d` on `f_valley` for $20{,}000$ steps and explain why the iterate approaches within $10^{-40}$ of the origin while $\hat{v}_t$ remembers the initial gradients, then gets ejected once $\hat{v}_t$ decays below the momentum stability threshold. Verify that replacing $\hat{v}_t$ with $\max_{s \le t} \hat{v}_s$ (AMSGrad) prevents the ejection.

1. [extended] **Frequent and rare tokens and per-group learning rates.**
    1. <a id="ex_adam-frequent-and-rare-tokens" name="ex_adam-frequent-and-rare-tokens"></a>Following Kunstner et al. (2024), partition the $256$ byte values of `WikiText103` into frequent ($\ge 0.1\%$) and rare ($< 0.1\%$) tokens, and compare validation loss on each group under tuned SGD with momentum, Adam, and sign descent with momentum ($\eta\,\operatorname{sign}(\mathbf{m}_t)$).
    1. <a id="ex_adam-per-group-learning-rates" name="ex_adam-per-group-learning-rates"></a>Assign separate learning rates to the three parameter groups of `TinyLM` (embeddings, 2D matrices, 1D vectors) under SGD with momentum, and measure how much of the SGD–Adam gap is closed by group-level versus coordinate-level scaling.

1. <a id="ex_adam-two-repairs-variance-estimate" name="ex_adam-two-repairs-variance-estimate"></a>[code] **Adversarial periodic gradients and second-moment repairs.** On the 3-periodic sequence $f_t(x) = 4x$ ($t \equiv 1 \pmod 3$) and $f_t(x) = -x$ otherwise on $x \in [-1, 1]$ (Reddi et al., 2019), run Adam with $\beta_1 = 0, \beta_2 = 1/17, \eta_t = 0.5/\sqrt{t}$ and compare it against AMSGrad and Yogi (Zaheer et al., 2018).

1. <a id="ex_adamw-two-limits" name="ex_adamw-two-limits"></a>**Two limits of AdamW and rotational equilibrium.**
    1. For $x_{t+1} = (1 - \eta\lambda)x_t - \eta n_t$, derive the deterministic equilibrium $|x_\infty| = 1/\lambda$ when $n_t = -1$ is constant, the zero-mean noise equilibrium $\mathbb{E}[x_\infty^2] \approx \eta/(2\lambda)$ when $n_t$ is i.i.d. with $\mathbb{E}[n_t]=0, \mathbb{E}[n_t^2]=1$, and the mixed equilibrium $\mathbb{E}[x_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$ when $n_t = \bar{n} + \xi_t$.
    1. Simulate $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\mathbf{u}_t$ in $\mathbb{R}^{1000}$ with $\mathbf{u}_t \perp \mathbf{x}_t$ (Kosson et al., 2024) to verify that the equilibrium RMS matches $\sqrt{\eta/(2\lambda)}$ and the per-step rotation angle matches $\sqrt{2\eta\lambda}$.

1. [code] **Joint $(\eta, \lambda)$ search and parameter-group exemptions.** ●
    1. <a id="ex_adamw-joint-search" name="ex_adamw-joint-search"></a>Train `TinyLM` on $8{,}000$ overlapping windows of `d2l.TimeMachine` for $800$ steps across a grid of $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ and $\lambda$, comparing parametrization by $\lambda$ versus per-step shrinkage $s = \eta\lambda$.
    1. <a id="ex_adamw-exemptions" name="ex_adamw-exemptions"></a>Compare validation perplexity on `WikiText103` at $\lambda \in \{0.5, 1.0\}$ when decaying all parameters versus decaying only 2D weight matrices ([Parameters Exempt from Weight Decay and Optimizer State Memory](#subsec_adamw-what-not-to-decay)), and identify whether exempting embeddings or 1D vectors accounts for most of the gain.

[Discussions](https://d2l.discourse.group/t/1078)

## Muon <a id="sec_muon" name="sec_muon"></a>

Every optimizer examined so far (SGD, Momentum, and AdamW) treats the parameters of a neural network as an unstructured flat vector. Even AdamW maintains two scalar averages $(m_{t,ij}, v_{t,ij})$ independently for each entry $W_{ij}$ of a weight matrix $\mathbf{W}$: if the entries of $\mathbf{W}$ were arbitrarily permuted, AdamW would take the exact same steps.

Yet more than $80\%$ of the parameters in a Transformer reside in two-dimensional hidden projection matrices $\mathbf{W} \in \mathbb{R}^{m \times n}$ that act as linear operators mapping layer activations $\mathbf{x} \in \mathbb{R}^n$ to $\mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$. What is the direction of steepest descent for a weight matrix *viewed as a linear operator*?

As Bernstein & Newhouse (2024) emphasize, steepest descent is defined relative to the norm chosen to bound the update step. Measuring the step in the Euclidean ($\ell_2$) norm yields the raw gradient direction of SGD; measuring it in the coordinate-wise $\ell_\infty$ box norm yields sign descent, the memoryless limit of Adam. If instead we bound the maximum change that an update $\Delta\mathbf{W}$ can induce in the layer output $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$, namely the **spectral norm** $\|\Delta\mathbf{W}\|_2$, the direction of steepest descent replaces every nonzero singular value of the gradient matrix with $1$, yielding the **orthogonalized gradient** $\mathbf{U}\mathbf{V}^\top$.

Computing an exact Singular Value Decomposition (SVD) at every step is too slow for GPUs, but a five-step odd matrix polynomial (**Newton–Schulz iteration**) approximates $\mathbf{U}\mathbf{V}^\top$ using only matrix multiplications. Applied to Nesterov momentum buffers on hidden 2D weight matrices (while leaving embeddings, 1D parameters, and the output head to AdamW), this yields **Muon** (*Momentum Orthogonalized by Newton–Schulz*, Jordan et al. (2024)). In this section, we derive steepest descent across the Euclidean, $\ell_\infty$, and spectral norm balls, analyze the tuned quintic Newton–Schulz iteration, implement the hybrid Muon+AdamW optimizer from scratch, and benchmark it against AdamW on `TinyLM`.

<a id="muon" name="muon"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="muon-1" name="muon-1"></a>

```python
import random
```

### Norms and Steepest Descent <a id="norms-and-steepest-descent" name="norms-and-steepest-descent"></a>

#### Steepest Descent in a Norm Ball <a id="steepest-descent-in-a-norm-ball" name="steepest-descent-in-a-norm-ball"></a>

Given the first-order Taylor expansion $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle \mathbf{g}, \mathbf{d} \rangle$ with gradient $\mathbf{g} = \nabla f(\mathbf{x})$, the steepest descent step of radius $\eta > 0$ under a norm $\|\cdot\|$ solves

$$
\mathbf{d}^\star = \operatorname*{argmin}_{\|\mathbf{d}\| \leq \eta} \; \langle \mathbf{g}, \mathbf{d} \rangle.
$$

<p align="right">(9.6.1)</p>

<a id="eq_muon-ball" name="eq_muon-ball"></a>

Different norm geometries yield fundamentally different update directions (Bernstein & Newhouse, 2024) ([Figure: Steepest descent directions under three norm balls: Euclidean…](#fig_opt_norm_balls) and [Table: Steepest descent under three norm geometries](#tab_muon_norms)):

1. **Euclidean ball ($\|\mathbf{d}\|_2 \le \eta$):** By Cauchy–Schwarz, the minimizer aligns with the negative gradient, $\mathbf{d}^\star = -\eta\,\mathbf{g}/\|\mathbf{g}\|_2$, decreasing the linearized objective by $\eta\|\mathbf{g}\|_2$ (the direction of SGD).
2. **Coordinate box ($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$):** Minimizing $\sum_i g_i d_i$ subject to $|d_i| \le \eta$ pushes every coordinate to its boundary, $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$, decreasing the linearized objective by the dual $\ell_1$ norm $\eta\|\mathbf{g}\|_1$. This is sign descent, the zero-memory ($\beta_1 = \beta_2 = 0$) limit of Adam ([Section 9.5](#sec_adam)).

#### Matrices and the Spectral Norm <a id="matrices-and-the-spectral-norm" name="matrices-and-the-spectral-norm"></a>

For a hidden weight matrix $\mathbf{W} \in \mathbb{R}^{m \times n}$ mapping $\mathbf{x} \mapsto \mathbf{W}\mathbf{x}$, a perturbation $\Delta\mathbf{W}$ shifts the output by $\|\Delta\mathbf{W}\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2 \|\mathbf{x}\|_2$, where $\|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$ is the **spectral norm** (operator norm, [Eigenvectors and Eigenvalues](06_chapter_preliminaries.md#subsec_lin-alg-eigenvalues)). Let the gradient matrix $\mathbf{G} \in \mathbb{R}^{m \times n}$ have reduced Singular Value Decomposition ([Section 33.5](30_chapter_mdl-linear-algebra.md#sec_mdl-svd-low-rank))

$$
\mathbf{G} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top = \sum_{i=1}^r \sigma_i\, \mathbf{u}_i \mathbf{v}_i^\top,
$$

where $\mathbf{U} \in \mathbb{R}^{m \times r}$ and $\mathbf{V} \in \mathbb{R}^{n \times r}$ have orthonormal columns and $\sigma_1 \ge \cdots \ge \sigma_r > 0$. Notice that the Frobenius norm $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ (the Euclidean norm of the flattened matrix) can exceed the spectral norm $\sigma_1$ by up to $\sqrt{\min(m, n)}$ when singular values are comparable.

Solving [Eq. 9.6.1](#eq_muon-ball) under the spectral norm constraint $\|\Delta\mathbf{W}\|_2 \le \eta$ yields the **orthogonalized gradient**:

$$
\Delta \mathbf{W}^\star = \operatorname*{argmin}_{\|\Delta \mathbf{W}\|_2 \leq \eta} \; \langle \mathbf{G}, \Delta \mathbf{W} \rangle = -\eta\, \mathbf{U} \mathbf{V}^\top,
$$

<p align="right">(9.6.2)</p>

<a id="eq_muon-spectral-step" name="eq_muon-spectral-step"></a>

which sets every nonzero singular value of $\mathbf{G}$ to $1$. The proof is immediate: for any $\mathbf{A}$ with $\|\mathbf{A}\|_2 \le 1$, cyclic trace invariance gives

$$
\langle \mathbf{G}, \mathbf{A} \rangle = \operatorname{tr}(\mathbf{G}^\top \mathbf{A}) = \operatorname{tr}(\boldsymbol{\Sigma}\, \mathbf{U}^\top \mathbf{A} \mathbf{V}) = \sum_{i=1}^r \sigma_i\, (\mathbf{U}^\top \mathbf{A} \mathbf{V})_{ii} \leq \sum_{i=1}^r \sigma_i,
$$

since $\|(\mathbf{U}^\top \mathbf{A} \mathbf{V})\|_2 \le \|\mathbf{A}\|_2 \le 1$ implies $|(\mathbf{U}^\top \mathbf{A} \mathbf{V})_{ii}| \le 1$ (Exercise [Diagonal-entry bound and uniqueness of the spectral step](#ex_muon-diagonal-entry)). Setting $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ makes $\mathbf{U}^\top\mathbf{A}\mathbf{V} = -\mathbf{I}_r$, achieving the minimum $-\eta\sum_i \sigma_i = -\eta\|\mathbf{G}\|_*$ (the dual **nuclear norm**).

![Steepest descent directions under three norm balls: Euclidean $\ell_2$ (gradient direction), coordinate $\ell_\infty$ box (sign descent), and spectral norm $\|\cdot\|_2$ (orthogonalized gradient $\mathbf{U}\mathbf{V}^{\top}$, where every active singular value equals $1$).](img/mdl-opt-norm-balls.svg)

<a id="fig_opt_norm_balls" name="fig_opt_norm_balls"></a>

Whereas Adam equalizes update magnitudes across *individual matrix entries* (which can still collapse onto a rank-$1$ direction, as $\operatorname{sign}\!\begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix} = \begin{bmatrix}1 & 1\\ 1 & 1\end{bmatrix}$ has singular values $2$ and $0$), spectral steepest descent $-\eta\mathbf{U}\mathbf{V}^\top$ moves with equal step size $\eta$ along every active singular direction $(\mathbf{u}_i, \mathbf{v}_i)$ of the gradient. [Figure: Singular values of a gradient matrix…](#fig_opt_muon_spectrum) shows what this does to the spectrum: a gradient dominated by a few directions becomes an update that weights all of them equally.

![Singular values of a gradient matrix $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ relative to the largest, $\sigma_i/\sigma_1$ (left), and of its orthogonalization $\mathbf{U}\mathbf{V}^\top$ (right). Orthogonalization keeps the singular vectors and sets every nonzero singular value to $1$, so the update moves by $\eta$ along each of them.](img/mdl-opt-muon-spectrum.svg)

<a id="fig_opt_muon_spectrum" name="fig_opt_muon_spectrum"></a>

Steepest descent under three norm geometries.

<a id="tab_muon_norms" name="tab_muon_norms"></a>

| Norm ball on update | Steepest direction | Linearized decrease (dual norm) | Suited parameter group |
|:--|:--|:--|:--|
| Euclidean ($\|\mathbf{d}\|_2 \leq \eta$) | $-\eta\, \mathbf{g} / \|\mathbf{g}\|_2$ | $\eta\, \|\mathbf{g}\|_2$ | Unstructured vector (SGD) |
| Coordinate box ($\|\mathbf{d}\|_\infty \leq \eta$) | $-\eta\, \mathrm{sign}(\mathbf{g})$ | $\eta\, \|\mathbf{g}\|_1$ | Heterogeneous coordinates / embeddings (AdamW) |
| Spectral ($\|\Delta \mathbf{W}\|_2 \leq \eta$) | $-\eta\, \mathbf{U}\mathbf{V}^\top$ | $\eta \|\mathbf{G}\|_* = \eta \sum_i \sigma_i$ | Dense 2D hidden weight matrices (Muon) |

#### Connection to Matrix Preconditioners (Shampoo) and Parameter Partitioning <a id="connection-to-matrix-preconditioners-shampoo-and-parameter-partitioning" name="connection-to-matrix-preconditioners-shampoo-and-parameter-partitioning"></a>

The orthogonalized gradient $\mathbf{U}\mathbf{V}^\top$ also arises as the zero-memory limit of Kronecker-factored matrix preconditioning. **Shampoo** (Gupta et al., 2018) accumulates left and right Gram matrices $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ and $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$ and preconditions the gradient via $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$. Evaluated on a single gradient $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ without historical accumulation, the singular values cancel identically:

$$
(\mathbf{G}\mathbf{G}^\top)^{-1/4}\, \mathbf{G}\, (\mathbf{G}^\top\mathbf{G})^{-1/4} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top \cdot \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \cdot \mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top = \mathbf{U}\mathbf{V}^\top.
$$

<p align="right">(9.6.3)</p>

<a id="eq_muon-shampoo" name="eq_muon-shampoo"></a>

By applying orthogonalization to a standard first-moment momentum buffer rather than storing and inverting $\mathbf{L}_t$ and $\mathbf{R}_t$, Muon captures full-matrix preconditioning with only a single momentum buffer per matrix ([Structured Preconditioners](32_chapter_mdl-optimization.md#subsec_mdl-preconditioning-ladder)).

Because the spectral-norm geometry applies specifically to dense linear maps between activation spaces, Muon is applied **only to hidden 2D weight matrices** (attention `qkv`/`proj` and MLP weights). Embedding tables (which perform one-hot row lookups), 1D biases and LayerNorm scales, and the final vocabulary readout head are optimized with AdamW (Jordan et al., 2024).

### Orthogonalization by Newton–Schulz <a id="subsec_muon-newton-schulz" name="subsec_muon-newton-schulz"></a>

Computing $\mathbf{U}\mathbf{V}^\top$ via an explicit SVD is prohibitively slow during training. Instead, observe that any **odd matrix polynomial** acts independently on the singular values of $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ while preserving its singular vectors:

$$
p(\mathbf{X}) = a\mathbf{X} + b\,(\mathbf{X}\mathbf{X}^\top)\mathbf{X} + c\,(\mathbf{X}\mathbf{X}^\top)^2\mathbf{X} = \mathbf{U}\, p(\boldsymbol{\Sigma})\, \mathbf{V}^\top,
$$

<p align="right">(9.6.4)</p>

<a id="eq_muon-odd-poly" name="eq_muon-odd-poly"></a>

since $\mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$. Normalizing $\mathbf{X} \leftarrow \mathbf{X} / \|\mathbf{X}\|_F$ first ensures that all singular values lie in $[0, 1]$. Iterating an odd scalar polynomial $p(x)$ that maps $(0, 1]$ toward $1$ (**Newton–Schulz iteration**, [Orthogonalized Updates](30_chapter_mdl-linear-algebra.md#subsec_mdl-orthogonalized-updates)) therefore orthogonalizes $\mathbf{X}$ using only fast matrix multiplications.

Rather than the classical cubic $p(x) = \frac{3}{2}x - \frac{1}{2}x^3$ (whose small slope $p'(0) = 1.5$ lifts small singular values too slowly over $5$ steps), Jordan et al. (2024) use a tuned quintic polynomial with a steep initial slope $p'(0) = 3.4445$:

$$
p(x) = 3.4445\,x - 4.7750\,x^3 + 2.0315\,x^5.
$$

<p align="right">(9.6.5)</p>

<a id="eq_muon-quintic" name="eq_muon-quintic"></a>

As shown in [Figure: Newton–Schulz polynomials acting on singular values](#fig_opt_ns_maps), five compositions of [Eq. 9.6.5](#eq_muon-quintic) lift every singular value in $[0.01, 1]$ into the narrow band $[0.68, 1.13]$ (and every singular value above $0.0015$ to at least $0.68$), trading exact asymptotic convergence to $1$ for rapid $5$-step inflation of small singular directions.

![Newton–Schulz polynomials acting on singular values. Left: single application of the classical cubic vs. the tuned quintic Eq. 9.6.5. Right: five composed iterations on $[10^{-3}, 1]$ (alongside the multi-polynomial Polar Express variant (Amsel et al., 2026)).](img/mdl-opt-ns-maps.svg)

<a id="fig_opt_ns_maps" name="fig_opt_ns_maps"></a>

<a id="muon-orthogonalization-by-newton-schulz-1" name="muon-orthogonalization-by-newton-schulz-1"></a>

```python
def newton_schulz(M, num_iters=5, a=3.4445, b=-4.7750, c=2.0315, eps=1e-7):
    """Approximate the orthogonalization U V^T of M by num_iters steps of
    the odd polynomial a x + b x^3 + c x^5 (Jordan et al.'s tuned quintic)."""
    tall = M.shape[0] > M.shape[1]
    X = M.T if tall else M  # Keep the Gram factor X @ X.T small
    X = X / (X.norm() + eps)
    for _ in range(num_iters):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X
```

For an $m \times n$ matrix ($m \le n$) and token batch size $B$, five Newton–Schulz iterations cost $5(4m^2n + 2m^3)$ FLOPs compared to $6mnB$ FLOPs for the forward and backward passes—an overhead of $\sim 5m/B$ ($<1\%$ at production batch sizes $B \sim 5 \times 10^5$, and $\sim 12\%$ on `TinyLM` at $B = 4{,}096$). Applying `newton_schulz` to a $96 \times 64$ Gaussian matrix illustrates how the iterations collapse the singular value spectrum: into $[0.68, 1.20]$ after $k = 3$ and $[0.68, 1.13]$ after $k = 5$:

<a id="muon-orthogonalization-by-newton-schulz-2" name="muon-orthogonalization-by-newton-schulz-2"></a>

```python
G = torch.randn(96, 64)
sigmas = [torch.linalg.svdvals(newton_schulz(G, num_iters=k))
          for k in (0, 1, 3, 5)]
d2l.plot(torch.arange(1, 65), sigmas, 'index', 'singular value',
         legend=[f'k = {k}' for k in (0, 1, 3, 5)], yscale='log')
for k, sigma in zip((3, 5), sigmas[2:]):
    print(f'after {k} iterations: [{sigma.min():.2f}, {sigma.max():.2f}]')
```

On real network gradients, two details work in Muon's favor: first, Muon orthogonalizes the Nesterov momentum buffer $\mathbf{G}_t + \beta\mathbf{M}_t$ (averaged over $\sim 1/(1-\beta) = 20$ steps at $\beta = 0.95$) rather than a noisy single-batch gradient; second, any singular value below $0.15\%$ of the Frobenius norm (where $3.4445^5 \approx 485$ is insufficient to reach $0.68$) is amplified linearly rather than pushed all the way to $1$, naturally damping pure noise directions in the trailing spectrum.

### Muon from Scratch <a id="muon-from-scratch" name="muon-from-scratch"></a>

#### The Update and RMS Alignment <a id="the-update-and-rms-alignment" name="the-update-and-rms-alignment"></a>

For an $m \times n$ hidden weight matrix $\mathbf{W}$ with gradient $\mathbf{G}_t$, Muon updates the momentum buffer $\mathbf{M}_t$ ($\beta = 0.95$) and applies five Newton–Schulz iterations $\mathrm{NS}_5$ to the Nesterov look-ahead gradient $\mathbf{G}_t + \beta\mathbf{M}_t$, combined with decoupled weight decay (Liu et al., 2025):

$$
\begin{aligned}
\mathbf{M}_t &= \beta\, \mathbf{M}_{t-1} + \mathbf{G}_t, \\
\mathbf{W}_{t+1} &= (1 - \eta\lambda)\, \mathbf{W}_t - \eta \cdot 0.2 \sqrt{\max(m, n)}\; \mathrm{NS}_5(\mathbf{G}_t + \beta\, \mathbf{M}_t).
\end{aligned}
$$

<p align="right">(9.6.6)</p>

<a id="eq_muon-update" name="eq_muon-update"></a>

Why multiply by $0.2\sqrt{\max(m, n)}$? An orthogonal $m \times n$ matrix $\mathbf{U}\mathbf{V}^\top$ has $\min(m, n)$ unit singular values, Frobenius norm $\sqrt{\min(m, n)}$, and entrywise RMS $\sqrt{\min(m, n)/(mn)} = 1/\sqrt{\max(m, n)}$. Multiplying by $0.2\sqrt{\max(m, n)}$ gives the update an entrywise RMS of $0.2\,\eta$ regardless of matrix dimensions—matching the empirical $\sim 0.2\,\eta$ entrywise RMS step of AdamW measured in [Section 9.5](#sec_adam) so that both optimizers can share the same learning rate $\eta$ and weight decay $\lambda$ (Liu et al., 2025).

<a id="muon-the-update" name="muon-the-update"></a>

```python
class Muon(torch.optim.Optimizer):
    """Steepest descent under the spectral norm: orthogonalized momentum."""
    def __init__(self, params, lr, momentum=0.95, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum,
                                      weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:  # A parameter that received no gradient
                    continue
                state = self.state[p]
                if not state:  # First step: allocate the momentum buffer
                    state['buf'] = torch.zeros_like(p)
                buf = state['buf'].mul_(group['momentum']).add_(p.grad)
                G = p.grad + group['momentum'] * buf  # Nesterov momentum
                M = G.reshape(len(G), -1)             # Flattens conv kernels
                O = newton_schulz(M).reshape(p.shape)
                rms_scale = 0.2 * math.sqrt(max(M.shape))  # AdamW's RMS
                p.mul_(1 - group['lr'] * group['weight_decay'])  # Decoupled
                p.add_(O, alpha=-group['lr'] * rms_scale)
```

We wrote Muon ourselves to see every step of it, but the framework also ships one. How do its settings relate to the factor $0.2\sqrt{\max(m, n)}$ of [Eq. 9.6.6](#eq_muon-update)? To find out, we take a single step from zero weights on a $96 \times 64$ Gaussian gradient, once with our implementation and once with the library's, and compare the two updates:

<a id="muon-the-update-and-rms-alignment-1" name="muon-the-update-and-rms-alignment-1"></a>

```python
grad, steps = torch.randn(96, 64), []
for make in (lambda p: Muon([p], lr=0.01),
             lambda p: torch.optim.Muon([p], lr=0.01,
                                        adjust_lr_fn='match_rms_adamw')):
    p = nn.Parameter(torch.zeros(96, 64))
    p.grad = grad.clone()
    make(p).step()
    steps.append(p.detach())  # The update, since p started at zero
for name, step in zip(('ours', 'torch.optim.Muon'), steps):
    rms = step.pow(2).mean().sqrt()
    print(f'{name:16s} update RMS / lr = {rms / 0.01:.3f}')
gap = (steps[0] - steps[1]).norm() / steps[0].norm()
print(f'relative difference: {gap:.1e}')
```

The two updates agree to within about a percent, and both have an entrywise RMS of about $0.18\,\eta$. This is a little below the nominal $0.2\,\eta$ because five Newton–Schulz iterations leave the singular values spread between $0.68$ and $1.13$, not at $1$. The experiments below keep our own implementation.

`torch.optim.Muon` accepts only 2D parameters, so biases, normalization parameters, and embeddings still need a second optimizer. Its setting `adjust_lr_fn='match_rms_adamw'` is the factor $0.2\sqrt{\max(m, n)}$; the default, `'original'`, multiplies by $\sqrt{\max(1, m/n)}$ instead, and the default weight decay is $0.1$. The library runs Newton–Schulz in bfloat16, which accounts for the difference of about a percent between the two updates.

#### Parameter Groups and Hybrid Optimizer <a id="subsec_muon-parameter-groups" name="subsec_muon-parameter-groups"></a>

On `TinyLM`, routing the $8$ internal block matrices (`qkv`, `proj`, `mlp1`, `mlp2` across $2$ blocks) to Muon and the remaining $22$ tensors (embeddings, LayerNorm vectors, biases, and output head) to AdamW assigns $393{,}216$ of the $470{,}784$ parameters ($84\%$) to Muon. Because Muon stores only one momentum buffer per parameter instead of AdamW's two moments, the hybrid optimizer reduces total optimizer-state memory by $42\%$.

<a id="muon-dividing-the-census-1" name="muon-dividing-the-census-1"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=64)

def split_lm(model):
    hidden, rest = [], []
    for name, p in model.named_parameters():
        is_hidden = p.ndim == 2 and 'emb' not in name and 'head' not in name
        (hidden if is_hidden else rest).append(p)
    return hidden, rest

hidden, rest = split_lm(d2l.TinyLM(len(data.vocab)))
print(f'Muon:  {len(hidden):>2} tensors, '
      f'{sum(p.numel() for p in hidden):>7} parameters')
print(f'AdamW: {len(rest):>2} tensors, '
      f'{sum(p.numel() for p in rest):>7} parameters')
```

We then combine `Muon` (with decoupled weight decay on the hidden 2D matrices) and `AdamW` (without weight decay on the remaining parameters) into a single hybrid optimizer via `muon_adamw`:

<a id="muon-dividing-the-census-2" name="muon-dividing-the-census-2"></a>

```python
class MultiOptimizer:
    """Apply independent optimizers to disjoint parameter groups."""
    def __init__(self, *optimizers):
        self.optimizers = optimizers

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def zero_grad(self):
        for opt in self.optimizers:
            opt.zero_grad()

def muon_adamw(hidden, rest, lr, weight_decay):
    """Muon with decoupled weight decay on hidden, AdamW without it on rest."""
    return MultiOptimizer(Muon(hidden, lr, weight_decay=weight_decay),
                          torch.optim.AdamW(rest, lr, weight_decay=0.0))
```

#### Comparison with AdamW <a id="subsec_muon-comparison" name="subsec_muon-comparison"></a>

We benchmark the Muon+AdamW hybrid against standard AdamW across $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 10^{-1}\}$ with $\lambda = 0.1$ on the hidden matrices for $2{,}000$ steps from shared initial weights, evaluating validation loss every $250$ steps. First we run the `adamw` baseline sweep via `run_lm`:

<a id="muon-the-race-on-the-language-model-1" name="muon-the-race-on-the-language-model-1"></a>

```python
def val_loss(model):
    """Mean cross-entropy per byte over the validation split."""
    return math.log(d2l.lm_perplexity(model, data.val_dataloader()))

def run_lm(make_optimizer, lrs, seed):
    """d2l.lr_sweep of TinyLM, validated every 250 steps."""
    return d2l.lr_sweep(lambda: d2l.TinyLM(len(data.vocab)), make_optimizer,
                        data, lrs, seed, evaluate=val_loss,
                        metric='validation loss', every=250)

lrs, wd = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1], 0.1

def adamw(model, lr):  # Decay on the hidden matrices only, as for Muon
    hidden, rest = split_lm(model)
    return torch.optim.AdamW([{'params': hidden, 'weight_decay': wd},
                              {'params': rest, 'weight_decay': 0.0}], lr=lr)

seed = random.getrandbits(32)  # One draw, shared by every run below
adamw_lm, adamw_val = run_lm(adamw, lrs, seed)
```

Next we sweep the `muon_adamw` hybrid across the exact same learning-rate grid `lrs` and initial `seed`:

<a id="muon-the-race-on-the-language-model-2" name="muon-the-race-on-the-language-model-2"></a>

```python
muon_lm, muon_val = run_lm(
    lambda model, lr: muon_adamw(*split_lm(model), lr, wd), lrs, seed)
```

Comparing each optimizer at its best validation learning rate (`best_adamw` and `best_muon`), we plot the smoothed training and validation curves and tabulate the step at which validation loss drops below $1.6$ nats alongside the usable learning-rate window:

<a id="muon-the-race-on-the-language-model-3" name="muon-the-race-on-the-language-model-3"></a>

```python
best_adamw = min(adamw_val, key=lambda lr: adamw_val[lr][-1])
best_muon = min(muon_val, key=lambda lr: muon_val[lr][-1])
d2l.plot([list(range(0, 2000, 25))] * 2 + [list(range(250, 2001, 250))] * 2,
         [d2l.smooth(adamw_lm[best_adamw]), d2l.smooth(muon_lm[best_muon]),
          adamw_val[best_adamw], muon_val[best_muon]], 'step', 'loss',
         legend=['AdamW, training', 'Muon + AdamW, training',
                 'AdamW, validation', 'Muon + AdamW, validation'],
         fmts=('C0-', 'C1-', 'C0o--', 'C1o--'), ylim=(1.4, 2.6),
         figsize=(5, 3.5))
print('validation loss  lr     step 500  step 2000  below 1.6  within 0.15')
for name, lr, vals in [('AdamW', best_adamw, adamw_val),
                       ('Muon+AdamW', best_muon, muon_val)]:
    below = d2l.steps_to_reach(vals[lr], 1.6, k=1)  # Checkpoint 1, 2, ...
    near = [r for r in lrs if vals[r][-1] < vals[lr][-1] + 0.15]
    print(f'{name:<16} {lr:<6g} {vals[lr][1]:<9.3f} {vals[lr][-1]:<10.3f} '
          f'{250 * below if below else "never":<10} '
          f'{near[0]:g} to {near[-1]:g}')
```

On `TinyLM`, Muon+AdamW establishes a $>0.1$-nat validation lead at step $500$, crosses the $1.6$-nat threshold at least one checkpoint ($250$ steps) earlier than AdamW, and expands the usable learning-rate window up to $\eta = 3 \times 10^{-2}$ (where AdamW finishes well above $2$ nats because rank-$1$ early gradients under entrywise normalization can have spectral norm $\sqrt{\min(m, n)}$ times larger than an orthogonalized update).

At larger scale the advantage is smaller and less well documented. With full learning-rate decay, Wen et al. (2025) measure step reductions over heavily tuned AdamW that shrink as the model grows, from about $1.4\times$ at $0.1\text{B}$ parameters to about $1.1\times$ at $1.2\text{B}$. Liu et al. (2025) report roughly twice the compute efficiency of AdamW in their own scaling experiments. The trillion-parameter Kimi K2 was trained with Muon and attention-logit clipping (Kimi & Team, 2025), but no AdamW run exists at that size to compare it with. The saving in optimizer state, nearly half, does not depend on scale.

### Summary <a id="summary-6" name="summary-6"></a>

Steepest descent is defined relative to the norm ball bounding the update: the Euclidean $\ell_2$ ball yields SGD, the coordinate $\ell_\infty$ box yields sign descent (smoothed by Adam), and the spectral norm ball $\|\Delta\mathbf{W}\|_2 \le \eta$ yields the orthogonalized gradient $-\eta\mathbf{U}\mathbf{V}^\top$, which steps equally along every active singular direction of a matrix operator. **Muon** approximates $\mathbf{U}\mathbf{V}^\top$ on the Nesterov momentum buffer of each hidden 2D weight matrix via five iterations of a tuned quintic Newton–Schulz polynomial [Eq. 9.6.5](#eq_muon-quintic), scales the update by $0.2\sqrt{\max(m, n)}$ to match AdamW's entrywise RMS step size, and applies decoupled weight decay while leaving embeddings, 1D vectors, and the readout head to AdamW. On `TinyLM`, this Muon+AdamW hybrid accelerates early convergence, remains stable at $3\times$ higher learning rates than AdamW, and reduces optimizer-state memory by $42\%$.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_muon-diagonal-entry" name="ex_muon-diagonal-entry"></a>**Diagonal-entry bound and uniqueness of the spectral step.** Let $\mathbf{U} \in \mathbb{R}^{m \times r}$ and $\mathbf{V} \in \mathbb{R}^{n \times r}$ have orthonormal columns. Show that $\|\mathbf{U}^\top\mathbf{A}\mathbf{V}\|_2 \le \|\mathbf{A}\|_2$ and $|(\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii}| \le \|\mathbf{A}\|_2$, and determine when the minimizer $\Delta\mathbf{W}^\star = -\eta\mathbf{U}\mathbf{V}^\top$ in [Eq. 9.6.2](#eq_muon-spectral-step) is unique.

1. <a id="ex_muon-step-size" name="ex_muon-step-size"></a>[code] **Empirical update RMS and singular value spectrum.** Instrument `Muon` on `TinyLM` to track the entrywise RMS of $\Delta\mathbf{W} / \eta$ across $2{,}000$ steps and compare the singular value spectrum of a single minibatch gradient $\mathbf{G}_t$ against the momentum buffer $\mathbf{M}_t$ at step $0$ and step $500$.

1. <a id="ex_muon-iterations" name="ex_muon-iterations"></a>[code] **Newton–Schulz iteration count and polynomial degree.** Compare `num_iters` $\in \{1, 3, 5, 10\}$ with the tuned quintic [Eq. 9.6.5](#eq_muon-quintic) against $5$ iterations of the classical cubic $p(x) = 1.5x - 0.5x^3$ on `TinyLM`, reporting validation loss and wall-clock step time.

1. <a id="ex_muon-embeddings" name="ex_muon-embeddings"></a>[code] **Why embeddings remain with AdamW.**
    1. If an $m \times n$ gradient matrix $\mathbf{M}$ has only $r \le n$ nonzero linearly independent rows (corresponding to $r$ distinct tokens in a minibatch), show that every active row of $\mathbf{U}\mathbf{V}^\top$ has unit $\ell_2$ norm regardless of whether its token occurred once or $500$ times.
    1. Move `token_emb` into the Muon parameter group on `TinyLM` and verify empirically that validation perplexity degrades compared to keeping `token_emb` in the AdamW group.

[Discussions](https://d2l.discourse.group/t/36764)

## Schedules <a id="sec_scheduler" name="sec_scheduler"></a>

Throughout the preceding sections, we held the learning rate $\eta$ constant across training—and twice observed why a fixed step size is suboptimal. Under minibatch SGD ([Section 9.2](#sec_sgd)), a constant learning rate traps the iterate in a stationary noise ball of variance $O(\eta\sigma^2 / \lambda)$: halving $\eta$ halves the noise floor but doubles the transient steps required to reach it. Under normalized optimizers such as AdamW ([Section 9.5](#sec_adam)) and Muon ([Section 9.6](#sec_muon)), the update magnitude remains $O(\eta)$ even as the gradient approaches zero, preventing the iterate from settling at a minimum until $\eta$ is reduced.

Modern training recipes resolve this trade-off with a **learning-rate schedule** $\eta_t$ that varies across steps $t = 0, \ldots, T-1$. Almost every contemporary schedule combines two phases: an initial **warmup** ramp from zero to a peak learning rate $\eta_0$, followed by a **decay** phase toward zero. In this section, we first analyze learning-rate decay on the noisy quadratic valley in terms of two quantities—the **cumulative learning-rate budget** $B_T = \sum_{t=0}^{T-1}\eta_t$ and the **terminal learning rate** $\eta_T$. We then compare constant, cosine, and warmup–stable–decay (WSD) schedules on `TinyLM`, demonstrate why linear warmup prevents early step instability at high peak learning rates, and show how branching short decay phases off a constant-rate plateau produces competitive checkpoints across multiple training horizons.

<a id="lr-scheduler-a-testbed-1" name="lr-scheduler-a-testbed-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="lr-scheduler-schedules-1" name="lr-scheduler-schedules-1"></a>

```python
import copy
import random
```

### Learning-Rate Decay on the Noisy Valley <a id="subsec_scheduler-valley" name="subsec_scheduler-valley"></a>

Consider a single coordinate of the quadratic valley with curvature $\lambda > 0$ and zero-mean gradient noise $\xi_t$ of variance $\sigma^2$ under time-varying step sizes $\eta_t$:

$$x_{t+1} = (1 - \eta_t \lambda)\, x_t - \eta_t\, \xi_t.$$

Over $t$ steps, the deterministic mean contracts by $\prod_{s < t}(1 - \eta_s\lambda) \approx e^{-\lambda B_t}$, where

$$B_t = \sum_{s=0}^{t-1} \eta_s$$

is the **cumulative learning-rate budget** (the area under the learning-rate curve up to step $t$). Provided that $\eta_t$ changes slowly over the local relaxation window $1/(\eta_t\lambda)$, the variance tracks the instantaneous noise ball $\eta_t\sigma^2 / (2\lambda)$, yielding the mean-squared error decomposition

$$\mathbb{E}\big[x_t^2\big] \approx e^{-2\lambda B_t}\, x_0^2 + \frac{\eta_t\, \sigma^2}{2\lambda}.$$

<p align="right">(9.7.1)</p>

<a id="eq_scheduler-bias-noise" name="eq_scheduler-bias-noise"></a>

Equation [Eq. 9.7.1](#eq_scheduler-bias-noise) highlights the two requirements on any finite-horizon schedule over $T$ steps:

1. **Sufficient cumulative budget $B_T$:** The total budget $B_T = \sum_{t=0}^{T-1}\eta_t$ must be large enough that the initial bias $e^{-2\lambda_{\min} B_T} x_0^2$ vanishes along the flattest direction.
2. **Small terminal learning rate $\eta_T$ with sufficient remaining budget:** The terminal rate $\eta_T$ must decay toward zero slowly enough that noise injected at intermediate steps $s$ is contracted by the remaining budget $R_s = \sum_{u=s}^{T-1}\eta_u \gtrsim 1/\lambda_{\min}$.

Three classical parametric schedule families are piecewise-constant (step) decay, exponential decay, and polynomial decay:

$$
\begin{aligned}
\eta_t &= \eta_i \quad \textrm{for } t_i \leq t < t_{i+1} && \textrm{(piecewise constant)}, \\
\eta_t &= \eta_0\, \gamma^t && \textrm{(exponential)}, \\
\eta_t &= \eta_0\, (1 + t/\tau)^{-\alpha} && \textrm{(polynomial)},
\end{aligned}
$$

<p align="right">(9.7.2)</p>

<a id="eq_scheduler-classical" name="eq_scheduler-classical"></a>

with decay factor $\gamma \in (0, 1)$, timescale $\tau > 0$, and exponent $\alpha > 0$. Simulating $1{,}000$ independent SGD runs on the valley $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ over $T = 3{,}000$ steps illustrates how the cumulative budget $B_T$ and terminal rate $\eta_T$ govern convergence—and why overly rapid exponential decay freezes noise:

<a id="lr-scheduler-four-schedules-on-the-valley" name="lr-scheduler-four-schedules-on-the-valley"></a>

```python
def sgd_valley(schedule, num_steps=3000, num_runs=1000):
    """Mean squared distance to the minimum of SGD runs on the valley."""
    rng = np.random.default_rng()
    h = np.array(d2l.VALLEY_CURVATURES)  # Curvatures along x1 and x2
    x = np.tile([-5.0, -2.0], (num_runs, 1))
    dist = []
    for t in range(num_steps):
        x = x - schedule(t) * (h * x + rng.normal(size=x.shape))
        dist.append((x ** 2).sum(axis=1).mean())
    return dist

valley_schedules = {
    'constant': lambda t: 0.1,
    'exponential': lambda t: 0.4 * 0.98 ** t,
    'polynomial 1/2': lambda t: 0.4 / (1 + t / 25) ** 0.5,
    'polynomial 1': lambda t: 0.4 / (1 + t / 25)}
dists = {}
for name, schedule in valley_schedules.items():
    dists[name] = sgd_valley(schedule)
    budget = sum(schedule(t) for t in range(3000))
    print(f'{name:15s} budget {budget:6.1f}, final rate {schedule(2999):.2g}, '
          f'mean squared distance {dists[name][-1]:.3f}')
d2l.plot(np.arange(1, 3001), list(dists.values()), 'step',
         'mean squared distance', legend=list(dists), xscale='log',
         yscale='log')
```

The constant rate ($\eta = 0.1$) plateaus at its stationary noise ball ($0.25 + 0.016 \approx 0.27$). Polynomial decay with $\alpha = 1/2$ ($\eta_T \approx 0.036$) and $\alpha = 1$ ($\eta_T \approx 0.0033$) track [Eq. 9.7.1](#eq_scheduler-bias-noise) down to $0.09\text{--}0.10$ and $0.011\text{--}0.012$, respectively. By contrast, exponential decay ($\gamma = 0.98$) has a terminal rate of $10^{-27}$ yet freezes at a mean-squared error of $0.12\text{--}0.13$: because its remaining budget after step $s$ is only $R_s \approx \eta_s / (1-\gamma) = 50\eta_s$, noise injected once $\eta_s \lesssim 0.1$ ($R_s \lambda_1 \lesssim 1$) is never contracted away, leaving a frozen variance of $(1-\gamma)\sigma^2 / (4\lambda_1^2) = 0.125$ (Exercise [Frozen noise under exponential decay](#ex_scheduler-frozen-noise)).

### Decay Shapes on a Language Model <a id="subsec_scheduler-decay-shapes" name="subsec_scheduler-decay-shapes"></a>

On a fixed step budget $T$, two decay profiles dominate modern deep learning:

* **Cosine decay** (Loshchilov & Hutter, 2016), which follows a half-cosine wave from peak rate $\eta_0$ at $t = 0$ to terminal rate $\eta_T$ at $t = T$:
  $$
  \eta_t = \eta_T + \frac{\eta_0 - \eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right).
  $$

  <p align="right">(9.7.3)</p>

<a id="eq_scheduler-cosine" name="eq_scheduler-cosine"></a>

  When $\eta_T = 0$, cosine decay has cumulative budget $B_T = \frac{1}{2}\eta_0 T$ (half the budget of a constant rate $\eta_0$).
* **Stable–then–decay (late linear decay)**, which holds the peak rate $\eta_0$ constant until step $t_{\text{decay}}$ (here $0.8\,T = 1{,}600$) and then decays linearly to $0$ over the final $20\%$ of training, preserving $90\%$ of the constant-rate budget ($B_T = 0.9\,\eta_0 T$) while still finishing at $\eta_T = 0$.

To compare constant, cosine, and stable–then–decay schedules ($\eta_0 = 3 \times 10^{-3}, T = 2{,}000$) with AdamW ($\lambda = 0$) on `TinyLM`, we first load `WikiText103` and define the model constructor `tiny_lm(seed)` and scheduled optimizer wrapper `adamw(model, schedule)`:

<a id="lr-scheduler-language-model-1" name="lr-scheduler-language-model-1"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=64)
new_seed = lambda: random.getrandbits(31)

def tiny_lm(seed):
    torch.manual_seed(seed)  # The initialization and the minibatch order
    return d2l.TinyLM(len(data.vocab)).to(d2l.try_gpu())

class Scheduled:
    """An optimizer whose learning rate at step t is schedule(t)."""
    def __init__(self, optimizer, schedule, start=0):
        self.optimizer = optimizer  # Its rate is 1, which LambdaLR multiplies
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, schedule, last_epoch=start - 1)

    def step(self):
        self.optimizer.step()
        self.scheduler.step()

    def zero_grad(self):
        self.optimizer.zero_grad()

def adamw(model, schedule):
    """AdamW without weight decay at the learning rate schedule(t)."""
    return Scheduled(torch.optim.AdamW(model.parameters(), lr=1.0,
                                       weight_decay=0), schedule)
```

Next we define the schedule functions `constant`, `cosine`, and `stable_decay` (which holds $\eta_0$ until `decay_start=1600` before decaying linearly to zero at $T = 2{,}000$), along with the linear ramp wrapper `warmup`:

<a id="lr-scheduler-language-model-2" name="lr-scheduler-language-model-2"></a>

```python
def constant(t, eta=3e-3):
    return eta

def cosine(t, eta=3e-3, T=2000):
    return eta * (1 + math.cos(math.pi * t / T)) / 2

def stable_decay(t, eta=3e-3, decay_start=1600, T=2000):
    """eta until decay_start, then a linear decay to zero at step T."""
    return eta * min(1, (T - t) / (T - decay_start))

def warmup(schedule, num_steps):
    """schedule, ramped up linearly over its first num_steps steps."""
    return lambda t: min(1, (t + 1) / num_steps) * schedule(t)
```

We now train `TinyLM` under each of the three decay profiles across two seeds, recording the cumulative budget $B_T$ and the validation loss at step $1{,}500$ (before late decay starts) and step $2{,}000$:

<a id="lr-scheduler-decay-on-a-language-model-1" name="lr-scheduler-decay-on-a-language-model-1"></a>

```python
schedules = {'constant': constant, 'cosine': cosine,
             'stable, then decay': stable_decay}
val_loss = lambda model: math.log(d2l.lm_perplexity(model,
                                                    data.val_dataloader()))
seeds, curves = [new_seed(), new_seed()], {}
print(f'{"schedule":<20}{"budget":>7}  validation loss at step 1500, 2000')
for name, schedule in schedules.items():
    at_1500, at_2000 = [], []
    for seed in seeds:
        model = tiny_lm(seed)
        optimizer = adamw(model, schedule)
        losses = d2l.train_steps(model, data, optimizer, 1500)
        at_1500.append(val_loss(model))
        losses += d2l.train_steps(model, data, optimizer, 500)
        at_2000.append(val_loss(model))
    curves[name] = d2l.smooth(losses)
    budget = sum(float(schedule(t)) for t in range(2000))
    print(f'{name:<20}{budget:7.2f}  ', ' '.join(f'{v:.3f}' for v in at_1500),
          '  ', ' '.join(f'{v:.3f}' for v in at_2000))
d2l.plot(list(range(25, 2001, 25)), list(curves.values()), 'step',
         'training loss', legend=list(curves), xlim=[500, 2000],
         ylim=[1.45, 1.95])
```

At step $1{,}500$, cosine decay leads because its learning rate has already fallen to $15\%$ of the peak, damping high-frequency oscillation. However, between steps $1{,}600$ and $2{,}000$, when `stable_decay` linearly reduces $\eta_t \to 0$, its loss drops sharply by $\sim 0.10$ nats—finishing $0.05\text{--}0.06$ nats below the constant schedule and $\sim 0.05$ nats ahead of cosine decay, which had only half the cumulative travel budget ($B_T = 3.0$ vs. $5.4$). Notice that comparing checkpoints before learning-rate decay completes can reverse the true end-of-training ranking (Wen et al., 2025).

### Learning-Rate Warmup <a id="subsec_scheduler-warmup" name="subsec_scheduler-warmup"></a>

While decay settles the iterate at the end of training, **learning-rate warmup** stabilizes the opening steps by ramping $\eta_t$ linearly from $0$ to $\eta_0$ over $W$ steps (typically $1\%\text{--}5\%$ of $T$).

Why is warmup needed? First, under Adam ([Section 9.5](#sec_adam)), step $1$ moves every coordinate by $\pm\eta_0$ based on a single minibatch before the momentum average $\mathbf{m}_t$ and second-moment average $\mathbf{v}_t$ have accumulated multi-batch statistics. On `TinyLM`, where initial linear weight matrices have $\text{RMS}(\mathbf{W}_0) \approx 0.045$, a cold start at $\eta_0 = 0.03$ alters every weight by $\sim 67\%$ of its initial magnitude on step $1$, corrupting the initialization and causing the run to stall near $2.8$ nats. Second, as shown in [The Edge of Stability](#subsec_gd-edge-of-stability), gradually raising $\eta_t$ lowers the sharpness ceiling progressively ($2/\eta_t$ for gradient descent, about $38/\eta_t$ on the preconditioned sharpness for Adam), guiding the network into a flat region that can tolerate the peak learning rate (Goyal et al., 2017; Kalra & Barkeshli, 2024).

Adding a $20$-step linear ramp (`warmup(peak, 20)`, just $1\%$ of the $2{,}000$-step run) caps the initial relative weight change at about $10\%$ and rescues training at $\eta_0 = 0.03$, lowering the final validation loss by about a full nat. To measure the step-by-step weight change, `linear_weights` extracts the 2D non-embedding weight matrices of `TinyLM`:

<a id="lr-scheduler-cold-and-ramped-1" name="lr-scheduler-cold-and-ramped-1"></a>

```python
def linear_weights(model):
    return [p.detach().clone() for name, p in model.named_parameters()
            if p.ndim == 2 and 'emb' not in name]
```

Using `relative_change` to compute $\|\Delta\mathbf{W}\|_{\text{RMS}} / \|\mathbf{W}\|_{\text{RMS}}$ at steps $1, 5, 20,$ and $100$, we compare a cold start at $\eta_0 = 0.03$ against a $20$-step linear warmup over $2{,}000$ steps:

<a id="lr-scheduler-cold-and-ramped-2" name="lr-scheduler-cold-and-ramped-2"></a>

```python
def relative_change(old, new):
    """RMS change of a list of weight matrices relative to their RMS."""
    return math.sqrt(float(sum(((n - o) ** 2).sum() for o, n in zip(old, new))
                           / sum((o ** 2).sum() for o in old)))

peak = lambda t: constant(t, eta=3e-2)
seed = new_seed()
print('step size / weight size at steps 1, 5, 20, 100; final loss')
for name, schedule in [('cold start', peak),
                       ('20-step ramp', warmup(peak, 20))]:
    model = tiny_lm(seed)
    optimizer = adamw(model, schedule)
    losses, sizes = [], []
    for step in range(1, 101):
        before = linear_weights(model)
        losses += d2l.train_steps(model, data, optimizer, 1)
        if step in (1, 5, 20, 100):
            sizes.append(relative_change(before, linear_weights(model)))
    losses += d2l.train_steps(model, data, optimizer, 1900)
    print(f'{name:<14}', ' '.join(f'{s:.2f}' for s in sizes),
          f'  training {d2l.final_loss(losses):.3f},',
          f'validation {val_loss(model):.3f}')
```

### Warmup–Stable–Decay (WSD) and Checkpoint Branching <a id="warmupstabledecay-wsd-and-checkpoint-branching" name="warmupstabledecay-wsd-and-checkpoint-branching"></a>

Cosine decay [Eq. 9.7.3](#eq_scheduler-cosine) requires fixing the total step horizon $T$ before step $1$: intermediate checkpoints are still at elevated learning rates, and extending training beyond $T$ requires restarting or splicing schedules. Combining a short warmup with a constant peak-rate plateau and a short final decay yields the **warmup–stable–decay (WSD)** schedule (Hu et al., 2024; Hagele et al., 2024).

Geometrically, Wen et al. (2024) model the WSD trajectory via a **river valley** landscape ([Figure: The river-valley geometry of warmup–stable–decay (WSD): the high…](#fig_opt_river_valley)): during the high-rate plateau, the iterate oscillates across the steep transverse walls while making rapid progress down the flat longitudinal river bed; the short final decay damps the transverse oscillations (which have large curvature $\lambda_{\text{steep}}$ and therefore require only a small remaining budget $R \gtrsim 1/\lambda_{\text{steep}}$) and drops the iterate directly onto the valley floor.

![The river-valley geometry of warmup–stable–decay (WSD): the high constant plateau makes rapid progress downstream while oscillating across steep transverse walls, and a short decay branch quickly settles onto the valley floor.](img/mdl-opt-river-valley.svg)

<a id="fig_opt_river_valley" name="fig_opt_river_valley"></a>

#### Branching Off the Plateau <a id="subsec_scheduler-branching" name="subsec_scheduler-branching"></a>

Because the plateau phase does not depend on the target horizon $T$, we can maintain a single continuous plateau run and **branch** a short linear cooldown ($250$ steps) from any checkpoint. First, `branch(model, optimizer, schedule)` clones both the model weights and AdamW's moment buffers $(\mathbf{m}_t, \mathbf{v}_t)$ to continue under a cooldown `schedule`:

<a id="lr-scheduler-branching-1" name="lr-scheduler-branching-1"></a>

```python
def branch(model, optimizer, schedule):
    """Copies of model and optimizer that continue under schedule."""
    model, adam = copy.deepcopy((model, optimizer.optimizer))  # With moments
    return model, Scheduled(adam, schedule, optimizer.scheduler.last_epoch)
```

We now run a $2{,}000$-step constant-rate plateau on `TinyLM`, fork $250$-step linear decay branches at steps $500, 1{,}000,$ and $1{,}500$, and compare the step-$1{,}000 \to 1{,}250$ branch against a dedicated $1{,}250$-step run planned from scratch:

<a id="lr-scheduler-branching-2" name="lr-scheduler-branching-2"></a>

```python
seed = new_seed()  # The planned run below starts from the same weights
model = tiny_lm(seed)
optimizer = adamw(model, constant)
plateau, branched = {}, {}
for step in range(250, 2001, 250):
    d2l.train_steps(model, data, optimizer, 250)
    plateau[step] = val_loss(model)
    if step in (500, 1000, 1500):  # A 250-step decay on a copy
        decay = lambda t, s=step: stable_decay(t, decay_start=s, T=s + 250)
        twin, twin_optimizer = branch(model, optimizer, decay)
        d2l.train_steps(twin, data, twin_optimizer, 250)
        branched[step + 250] = val_loss(twin)
planned = tiny_lm(seed)  # Decays from step 1000 to 1250 by design
d2l.train_steps(planned, data, adamw(planned, lambda t: stable_decay(
    t, decay_start=1000, T=1250)), 1250)
print('step  plateau  branch')
for step, v in branched.items():
    print(f'{step:>4} {plateau[step]:8.3f} {v:7.3f}')
planned_loss = val_loss(planned)
print(f'planned run of 1250 steps: {planned_loss:.3f}')
d2l.plot([list(plateau), [1250]] + [[s - 250, s] for s in branched],
         [list(plateau.values()), [planned_loss]] +
         [[plateau[s - 250], v] for s, v in branched.items()],
         'step', 'validation loss', legend=['plateau', 'planned', 'branches'],
         fmts=('-', 'ko', 'r--', 'r--', 'r--'))
```

Every branched cooldown drops the validation loss sharply below the continuing plateau ($0.05\text{--}0.06$ nats at steps $1{,}250$ and $1{,}750$), and the branch at step $1{,}000 \to 1{,}250$ matches a dedicated $1{,}250$-step run planned from scratch—delivering finished models across three training horizons in $2{,}250$ total steps instead of $3{,}750$.

### Summary <a id="summary-7" name="summary-7"></a>

A learning-rate schedule $\eta_t$ is governed by its **cumulative learning-rate budget** $B_T = \sum_{t=0}^{T-1}\eta_t$, which sets how far the iterate travels along flat directions, and its **terminal learning rate** $\eta_T$, which determines the final noise floor provided the remaining budget $R_s \gtrsim 1/\lambda$ decays slowly enough to damp earlier noise. On `TinyLM`, decaying the learning rate to zero at the end of training eliminates the $O(\eta)$ step jitter of constant-rate AdamW and reduces validation loss by $0.05\text{--}0.06$ nats. **Linear warmup** over the first $1\%\text{--}5\%$ of steps prevents oversized initial Adam jumps before $(\mathbf{m}_t, \mathbf{v}_t)$ stabilize and steers the trajectory below the sharpness ceiling. Finally, **warmup–stable–decay (WSD)** holds $\eta_0$ constant after warmup and decays only over the final $10\%\text{--}20\%$ of steps, preserving roughly $90\%$ of the travel budget and allowing short cooldown branches to be forked from any intermediate checkpoint.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_scheduler-frozen-noise" name="ex_scheduler-frozen-noise"></a>[code] **Frozen noise under exponential decay.** Under $\eta_s = \eta_0\gamma^s$ with remaining budget $R_s \approx \eta_s/(1-\gamma)$, integrate $\sum_{s} \eta_s^2 \sigma^2 e^{-2\lambda R_s}$ to show that the asymptotic frozen variance along curvature $\lambda$ is $(1-\gamma)\sigma^2 / (4\lambda^2)$ when $2\lambda\eta_0 \gg 1-\gamma$. Verify this prediction with `sgd_valley` for $\gamma \in \{0.98, 0.99, 0.995\}$.

1. <a id="ex_scheduler-step-decay" name="ex_scheduler-step-decay"></a>[code] **Piecewise-constant step decay.** Use [Eq. 9.7.1](#eq_scheduler-bias-noise) to design a $3$-stage piecewise-constant schedule over $3{,}000$ steps on `sgd_valley` and compare its final mean-squared distance against $\alpha = 1$ polynomial decay (about $0.01$).

1. <a id="ex_scheduler-same-two-numbers" name="ex_scheduler-same-two-numbers"></a>[code] **Schedules with identical cumulative budget $B_T$ and terminal rate $\eta_T$.** ● Compare full-horizon linear decay $\eta_t = \eta_0(1 - t/T)$ and cosine decay [Eq. 9.7.3](#eq_scheduler-cosine) with $\eta_T = 0$ (both of which have $B_T = \eta_0 T / 2$ and $\eta_T = 0$) on `sgd_valley` ($\eta_0 = 0.4, T = 3{,}000$), and explain why cosine decay finishes at a lower terminal distance by comparing their remaining budgets $R_t$ near $t \approx T$.

1. <a id="ex_scheduler-warmup-length" name="ex_scheduler-warmup-length"></a>[code] **Warmup duration and maximum tolerable peak rate.** ● On `TinyLM`, vary the linear warmup length across $W \in \{2, 5, 10, 20, 50\}$ steps at $\eta_0 = 0.03$, compare the minimum stable warmup against Adam's first-moment window $1/(1-\beta_1) = 10$, and find how much a $20$-step warmup increases the maximum trainable peak learning rate $\eta_0$.

[Discussions](https://d2l.discourse.group/t/1080)

## Batch Size <a id="sec_batch_size" name="sec_batch_size"></a>

In practice, the minibatch size $b$ is often chosen to fill accelerator memory and then left untouched. Yet the moment we scale training across multiple GPUs, or trade wall-clock training time against total compute FLOPs, we face a fundamental question: if we double the minibatch size $b$ (doubling the parallel computation per step), does the run reach our target loss in half as many steps?

In [Section 9.2](#sec_sgd), we saw that a minibatch of $b$ examples reduces the gradient sampling variance to $\operatorname{tr}(\boldsymbol{\Sigma})/b$. This implies two distinct regimes:

1. **Small-batch (noise-dominated) regime:** When sampling noise is larger than the true gradient, doubling $b$ halves the noise variance, allowing a larger learning rate that cuts the required step count $S(b)$ in half while keeping total examples processed $E(b) = b\,S(b)$ constant (*perfect linear scaling*).
2. **Large-batch (curvature-dominated) regime:** Once $b$ is large enough that the minibatch gradient closely approximates the true full-batch gradient, further increasing $b$ yields diminishing reductions in $S(b)$ while multiplying the data and compute cost $E(b)$ linearly.

McCandlish et al. (2018) showed that the transition between these two regimes occurs at the **critical batch size** $b_{\text{crit}}$, which is predicted by the **gradient-noise scale** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$. In this section, we build a two-batch estimator for $b_{\text{noise}}$, derive the step-versus-data trade-off frontier and the learning-rate scaling rules for SGD ($\eta \propto b$) and Adam ($\eta \propto \sqrt{b}$), and test both predictions on `TinyLM` and `FashionCNN`.

<a id="batch-size" name="batch-size"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="batch-size-1" name="batch-size-1"></a>

```python
import random
```

### The Gradient-Noise Scale <a id="the-gradient-noise-scale" name="the-gradient-noise-scale"></a>

#### Signal, Noise, and a Two-Batch Estimator <a id="subsec_batch-size-estimator" name="subsec_batch-size-estimator"></a>

Let $\nabla f(\mathbf{x})$ denote the exact full-dataset gradient and $\hat{\mathbf{g}}_b$ denote a minibatch gradient averaged over $b$ independent examples, with per-example gradient covariance $\boldsymbol{\Sigma}$. Because $\mathbb{E}[\hat{\mathbf{g}}_b] = \nabla f$ and $\mathbb{E}[\|\hat{\mathbf{g}}_b - \nabla f\|^2] = \operatorname{tr}(\boldsymbol{\Sigma})/b$, the expected squared norm of the minibatch gradient decomposes into signal power $\|\nabla f\|^2$ plus noise power $\operatorname{tr}(\boldsymbol{\Sigma})/b$:

$$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \|\nabla f\|^2 + \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}.$$

<p align="right">(9.8.1)</p>

<a id="eq_sqnorm-bias" name="eq_sqnorm-bias"></a>

The signal power and noise power are equal at the **simple gradient-noise scale** (McCandlish et al., 2018):

$$b_{\textrm{noise}} = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{\|\nabla f\|^2}.$$

<p align="right">(9.8.2)</p>

<a id="eq_noise-scale" name="eq_noise-scale"></a>

We can estimate both $\operatorname{tr}\boldsymbol{\Sigma}$ and $\|\nabla f\|^2$ without a full pass over the dataset by measuring the mean squared gradient norm $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ at two batch sizes $b_{\text{s}} < b_{\text{l}}$ and solving the two-by-two linear system [Eq. 9.8.1](#eq_sqnorm-bias):

$$
\operatorname{tr} \boldsymbol{\Sigma} \approx
\frac{N_{b_{\textrm{s}}} - N_{b_{\textrm{l}}}}{1/b_{\textrm{s}} - 1/b_{\textrm{l}}},
\qquad
\|\nabla f\|^2 \approx
\frac{b_{\textrm{l}} N_{b_{\textrm{l}}} - b_{\textrm{s}} N_{b_{\textrm{s}}}}{b_{\textrm{l}} - b_{\textrm{s}}}.
$$

We first load WikiText-103 and Fashion-MNIST onto the accelerator and define the random minibatch samplers `sample_fashion(b)` and `sample_lm(b)`:

<a id="batch-size-a-two-batch-estimator-1" name="batch-size-a-two-batch-estimator-1"></a>

```python
device = d2l.try_gpu()
data = d2l.WikiText103(batch_size=64, num_steps=64)
fashion = d2l.FashionMNIST(batch_size=256)
X_f = (fashion.train.data.float() / 255).unsqueeze(1).to(device)
y_f = fashion.train.targets.to(device)

def sample_fashion(b):  # b random training images
    i = torch.randint(len(y_f), (b,), device=device)
    return X_f[i], y_f[i]

def sample_lm(b):  # b windows at random offsets in the training text
    starts = torch.randint(len(data.train) - data.num_steps, (b,))
    X, Y = data.windows(data.train, starts.numpy())
    return X.to(device), Y.to(device)
```

Using these samplers, we save the cross-entropy helper `ce_loss`, the parameter-wide squared gradient norm `grad_sq_norm`, and the two-batch estimator `noise_scale` in `d2l`:

<a id="batch-size-a-two-batch-estimator-2" name="batch-size-a-two-batch-estimator-2"></a>

```python
def ce_loss(model, X, Y):  #@save
    """Mean cross-entropy of the logits model(X) for the labels Y."""
    logits = model(X)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                           Y.reshape(-1))

def grad_sq_norm(model, X, Y):  #@save
    """Squared norm of the gradient of ce_loss over all parameters."""
    grads = torch.autograd.grad(ce_loss(model, X, Y),
                                list(model.parameters()))
    return sum((g ** 2).sum() for g in grads)

def noise_scale(model, sample, b_small=16, b_big=2048, m=400):  #@save
    """Gradient-noise scale from the mean squared gradient norms of m
    minibatches of size b_small and m // 8 of size b_big from sample(b)."""
    def mean_sq_norm(b, m):  # N_b, averaged over m random minibatches
        return torch.stack([grad_sq_norm(model, *sample(b))
                            for _ in range(m)]).mean()
    n_small, n_big = mean_sq_norm(b_small, m), mean_sq_norm(b_big, m // 8)
    tr_sigma = (n_small - n_big) / (1 / b_small - 1 / b_big)
    sq_norm = (b_big * n_big - b_small * n_small) / (b_big - b_small)
    return (tr_sigma / sq_norm).item()
```

We now evaluate `noise_scale` on `TinyLM` ($b_{\text{s}} = 8, b_{\text{l}} = 256$) at initialization and again after $500$ steps of Adam ($\eta = 3 \times 10^{-3}$):

<a id="batch-size-a-two-batch-estimator-4" name="batch-size-a-two-batch-estimator-4"></a>

```python
lm = d2l.TinyLM(len(data.vocab)).to(device)
print(f'noise scale at initialization: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.1f}')
optimizer = torch.optim.Adam(lm.parameters(), lr=0.003)
d2l.train_steps(lm, data, optimizer, num_steps=500)
print(f'after 500 steps of Adam: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.0f}')
```

Does the noise scale of a convolutional network on images grow in the same way? We repeat the measurement on `FashionCNN`, with the default $b_{\text{s}} = 16$ and $b_{\text{l}} = 2{,}048$ images, at initialization and after $200$ steps of Adam ($\eta = 0.004$, the rate the sweep below uses at $b = 256$):

<a id="batch-size-signal-noise-and-a-two-batch-estimator-1" name="batch-size-signal-noise-and-a-two-batch-estimator-1"></a>

```python
cnn = d2l.FashionCNN().to(device)
print(f'noise scale at initialization: {noise_scale(cnn, sample_fashion):.0f}')
optimizer = torch.optim.Adam(cnn.parameters(), lr=0.004)
d2l.train_steps(cnn, fashion, optimizer, num_steps=200)
print(f'after 200 steps of Adam: {noise_scale(cnn, sample_fashion):.0f}')
```

On `TinyLM` at initialization, every window demands the same coarse unigram adjustment, so the signal $\|\nabla f\|^2$ is large and $b_{\text{noise}} \approx 2$ sequences. Once common byte statistics are learned (by step $500$), $\|\nabla f\|^2$ drops while inter-sequence variance $\operatorname{tr}\boldsymbol{\Sigma}$ persists, causing $b_{\text{noise}}$ to grow more than tenfold to $\sim 50\text{--}150$ sequences.

`FashionCNN` behaves differently. Its ten classes are balanced, so an untrained network finds no adjustment that every image agrees on, and the noise scale is of the order of $100$ images from the first step. Over the $200$ steps the estimate moves by less than a factor of two, in either direction depending on the run, and stays of the order of $100$ images.

### Batch Size, Step Efficiency, and Learning-Rate Scaling <a id="batch-size-step-efficiency-and-learning-rate-scaling" name="batch-size-step-efficiency-and-learning-rate-scaling"></a>

#### Optimal Step Size and the Efficiency Frontier <a id="optimal-step-size-and-the-efficiency-frontier" name="optimal-step-size-and-the-efficiency-frontier"></a>

Taking expectations of the $L$-smooth descent bound $f(\mathbf{x} - \eta\hat{\mathbf{g}}_b) - f(\mathbf{x}) \le -\eta\nabla f^\top \hat{\mathbf{g}}_b + \frac{L}{2}\eta^2\|\hat{\mathbf{g}}_b\|^2$ and substituting [Eq. 9.8.1](#eq_sqnorm-bias) gives

$$
\mathbb{E}\big[f(\mathbf{x} - \eta\, \hat{\mathbf{g}}_b)\big] - f(\mathbf{x})
\leq -\eta\, \|\nabla f\|^2
+ \frac{L}{2}\, \eta^2 \Big(\|\nabla f\|^2 + \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}\Big).
$$

<p align="right">(9.8.3)</p>

<a id="eq_noisy-step" name="eq_noisy-step"></a>

Minimizing the right-hand side over $\eta$ yields the optimal step size $\eta_{\text{opt}}(b)$ and single-step guaranteed decrease:

$$
\begin{aligned}
\eta_{\textrm{opt}}(b) &= \frac{1}{L} \cdot \frac{1}{1 + b_{\textrm{noise}} / b}, \\
f(\mathbf{x}) - \mathbb{E}\big[f(\mathbf{x} - \eta_{\textrm{opt}}\, \hat{\mathbf{g}}_b)\big]
&\geq \frac{\|\nabla f\|^2}{2L} \cdot \frac{1}{1 + b_{\textrm{noise}} / b}.
\end{aligned}
$$

<p align="right">(9.8.4)</p>

<a id="eq_best-step" name="eq_best-step"></a>

*(Replacing the scalar smoothness bound $L\mathbf{I}$ with the local Hessian $\mathbf{H}$ yields the exact same expressions with the curvature-weighted noise scale $\operatorname{tr}(\mathbf{H}\boldsymbol{\Sigma}) / (\nabla f^\top\mathbf{H}\nabla f)$ (McCandlish et al., 2018), for which $b_{\text{noise}}$ in [Eq. 9.8.2](#eq_noise-scale) serves as a Hessian-free proxy.)*

Because each step at batch size $b$ makes a fraction $(1 + b_{\text{noise}}/b)^{-1}$ of the progress of an exact full-batch step, reaching a target loss that requires $S_{\min}$ full-batch steps takes $S(b)$ steps and $E(b) = b\,S(b)$ total training examples:

$$
\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\textrm{noise}}}{b},
\qquad
\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\textrm{noise}}},
$$

<p align="right">(9.8.5)</p>

<a id="eq_steps-examples" name="eq_steps-examples"></a>

where $E_{\min} = b_{\text{noise}} S_{\min}$ is the minimal data budget achieved in the small-batch limit $b \ll b_{\text{noise}}$. At the **critical batch size** $b_{\text{crit}} = b_{\text{noise}}$, both the step count and the example count equal twice their theoretical minimum ($S = 2S_{\min}, E = 2E_{\min}$), marking the knee of the Pareto frontier $((E/E_{\min} - 1)(S/S_{\min} - 1) = 1$).

#### Linear vs. Square-Root Learning-Rate Scaling <a id="subsec_batch-size-limits" name="subsec_batch-size-limits"></a>

When increasing the batch size from $b_0$ to $b$ in the noise-dominated regime ($b_0, b \ll b_{\text{noise}}$), how must the learning rate $\eta$ scale?

* **SGD and Momentum (linear scaling):** From [Eq. 9.8.4](#eq_best-step), when $b \ll b_{\text{noise}}$, $\eta_{\text{opt}}(b) \approx \frac{b}{L b_{\text{noise}}} \propto b$. Equivalently, $k$ steps of size $\eta_0$ on batch size $b_0$ match one step of size $k\eta_0$ on batch size $k b_0$ while preserving the stationary noise floor $\propto \eta / b$ (Goyal et al., 2017; Smith et al., 2018).
* **Adam and AdamW (square-root scaling):** In the noise-dominated regime where a coordinate gradient has mean $\bar{g}$ and standard deviation $\sigma / \sqrt{b}$, Adam normalizes the gradient by its RMS scale $\sqrt{\hat{v}_t} \approx \sigma / \sqrt{b}$, yielding single-step drift $-\eta(\sqrt{b}/\sigma)\bar{g}$ and step noise $-\eta z$ ($z \sim \mathcal{N}(0, 1)$). Because the denominator $\sigma/\sqrt{b}$ already supplies a factor of $\sqrt{b/b_0}$, matching the drift and cumulative variance of $k = b/b_0$ small steps in a single large step requires scaling $\eta$ by $\sqrt{b/b_0}$ (Malladi et al., 2022):

$$
\begin{aligned}
\eta(b) &= \frac{b}{b_0}\, \eta_0 \;\; \textrm{(SGD)}, \\
\eta(b) &= \sqrt{\frac{b}{b_0}}\, \eta_0 \;\; \textrm{(Adam / AdamW)}.
\end{aligned}
$$

<p align="right">(9.8.6)</p>

<a id="eq_lr-rules" name="eq_lr-rules"></a>

Once $b$ exceeds $b_{\text{crit}}$, gradient noise no longer dominates the denominator and the optimal learning rate saturates at the deterministic curvature limit rather than continuing to grow with $b$ (Shallue et al., 2019).

### Empirical Verification: Steps to Target and Scaling Rules <a id="subsec_batch-size-steps" name="subsec_batch-size-steps"></a>

To measure the steps $S(b)$ required to reach a fixed held-out loss target, we first define `eval_loss` to evaluate `ce_loss` over validation tensors in chunks of $4{,}096$ examples:

<a id="batch-size-steps-to-a-target" name="batch-size-steps-to-a-target"></a>

```python
def eval_loss(model, X, Y, chunk=4096):
    with torch.inference_mode():
        return torch.stack([ce_loss(model, X[i:i + chunk], Y[i:i + chunk])
                            for i in range(0, len(Y), chunk)]).mean().item()
```

The stopping harness `train_to_target` checks `eval_loss` every `eval_every` steps inside `d2l.train_steps` and returns the step count at which `target` is reached (or `inf` if `max_steps` is exhausted):

<a id="batch-size-steps-to-a-target-1" name="batch-size-steps-to-a-target-1"></a>

```python
def train_to_target(model, data, optimizer, X_eval, Y_eval, target,
                    max_steps, eval_every=10):
    """Return the number of steps until the eval loss reaches target."""
    def reached(step):
        return (step % eval_every == 0
                and eval_loss(model, X_eval, Y_eval) <= target)
    steps = len(d2l.train_steps(model, data, optimizer, max_steps,
                                stop=reached))
    return steps if reached(steps) else float('inf')
```

We first run `train_to_target` on `TinyLM` (target validation loss $1.9$ nats/byte) across $b \in \{4, 16, 64, 256\}$ sequences from a shared initialization, scaling the Adam learning rate as $\eta = 0.003\sqrt{b / 64}$:

<a id="batch-size-the-language-model" name="batch-size-the-language-model"></a>

```python
starts = np.arange(0, len(data.val) - data.num_steps, data.num_steps)
X_val, Y_val = (t.to(device) for t in data.windows(data.val,
                                                   starts[::8][:2048]))
lm_bs, lm_steps = [4, 16, 64, 256], []
seed = random.getrandbits(32)  # One initialization for all batch sizes
for b in lm_bs:
    torch.manual_seed(seed)
    data.batch_size = b
    model = d2l.TinyLM(len(data.vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=0.003 * math.sqrt(b / 64))
    lm_steps.append(train_to_target(model, data, optimizer, X_val, Y_val,
                                    target=1.9, max_steps=8000))
    print(f'b={b:4d}  steps={lm_steps[-1]:6.0f}  '
          f'examples={b * lm_steps[-1]:8.0f}')
d2l.plot(lm_bs, [lm_steps, [lm_steps[0] * lm_bs[0] / b for b in lm_bs]],
         'batch size (sequences)', 'steps to loss 1.9', xscale='log',
         yscale='log', legend=['measured', 'perfect scaling'])
```

We repeat the step-to-target sweep on `FashionCNN` (target loss $0.35$) across $b \in \{8, 32, 128, 512, 2048\}$ images, scaling $\eta = 0.004\sqrt{\min(b, 512)/256}$ up to $b = 512$:

<a id="batch-size-the-cnn" name="batch-size-the-cnn"></a>

```python
cnn_bs, cnn_steps = [8, 32, 128, 512, 2048], []
seed = random.getrandbits(32)  # One initialization for all batch sizes
for b in cnn_bs:
    torch.manual_seed(seed)
    fashion_b = d2l.FashionMNIST(batch_size=b)
    model = d2l.FashionCNN().to(device)
    lr = 0.004 * math.sqrt(min(b, 512) / 256)  # Held fixed above 512
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    cnn_steps.append(train_to_target(model, fashion_b, optimizer,
                                     X_f[:8192], y_f[:8192], target=0.35,
                                     max_steps=8000))
    print(f'b={b:4d}  steps={cnn_steps[-1]:6.0f}  '
          f'examples={b * cnn_steps[-1]:8.0f}')
d2l.plot(cnn_bs, [cnn_steps,
                  [cnn_steps[0] * cnn_bs[0] / b for b in cnn_bs]],
         'batch size', 'steps to loss 0.35', xscale='log', yscale='log',
         legend=['measured', 'perfect scaling'])
```

Because $S(b) = S_{\min}(1 + b_{\text{crit}}/b)$ is linear in $1/b$, `fit_steps` extracts the asymptotic step floor $S_{\min}$ and empirical critical batch size $b_{\text{crit}}$ for both models via weighted least squares:

<a id="batch-size-the-critical-batch-size-1" name="batch-size-the-critical-batch-size-1"></a>

```python
def fit_steps(bs, steps):
    """Fit S(b) = S_min (1 + b_crit / b) by least squares in 1/b."""
    b, S = np.array(bs, dtype=float), np.array(steps, dtype=float)
    ok = np.isfinite(S)  # Leave out runs that never reached the target
    slope, S_min = np.polyfit(1 / b[ok], S[ok], 1, w=1 / S[ok])
    assert S_min > 0, 'step counts never level off: no floor to fit'
    return S_min, slope / S_min

fits = {'TinyLM': fit_steps(lm_bs, lm_steps),
        'FashionCNN': fit_steps(cnn_bs, cnn_steps)}
for name, (S_min, b_crit) in fits.items():
    print(f'{name:10s}  S_min = {S_min:4.0f} steps  b_crit = {b_crit:4.0f}')
```

Normalizing each run's example count $E(b) = b\,S(b)$ by $E_{\min} = b_{\text{crit}} S_{\min}$ and step count by $S_{\min}$ plots both models against the universal Pareto frontier [Eq. 9.8.5](#eq_steps-examples):

<a id="batch-size-the-bill-in-examples" name="batch-size-the-bill-in-examples"></a>

```python
x = np.logspace(0.005, 1.3, 100)  # E / E_min along the model curve
xs, ys = [x], [1 + 1 / (x - 1)]
for (S_min, b_crit), bs, steps in zip(fits.values(), (lm_bs, cnn_bs),
                                      (lm_steps, cnn_steps)):
    xs.append([b * S / (b_crit * S_min) for b, S in zip(bs, steps)])
    ys.append([S / S_min for S in steps])
d2l.plot(xs, ys, 'examples / minimum', 'steps / minimum', xscale='log',
         yscale='log', fmts=('-', 'o', 's'),
         legend=['model', 'TinyLM', 'FashionCNN'])
```

Both architectures fall near the universal curve $(E/E_{\min} - 1)(S/S_{\min} - 1) = 1$ (a point close to $E = E_{\min}$ sits on the curve's steep wall, where a small error in the measured step count moves it far up or down) with fitted critical batch sizes $b_{\text{crit}} \sim 100$ sequences for `TinyLM` and $b_{\text{crit}} \sim 200\text{--}400$ images for `FashionCNN`. For `TinyLM` the fit agrees with the two-batch estimate of $b_{\text{noise}}$ measured above, somewhat under $100$ sequences. For `FashionCNN` it is two to four times the estimate of about $100$ images. The simple noise scale ignores curvature, so it gives the order of magnitude of $b_{\text{crit}}$ and not its value.

Finally, we directly verify the linear ($\eta \propto b$) versus square-root ($\eta \propto \sqrt{b}$) learning-rate scaling rules [Eq. 9.8.6](#eq_lr-rules) on `FashionCNN` at a fixed data budget of $12{,}800$ images ($1/5$ epoch). The helper `final_loss_at` runs `d2l.lr_sweep` for `num_examples // b` steps at batch size `b` and returns the terminal losses averaged over the final quarter of each run:

<a id="batch-size-learning-rate-rules-1" name="batch-size-learning-rate-rules-1"></a>

```python
def final_loss_at(make_optimizer, lrs, b, seed, num_examples=12800):
    """Train the CNN once per learning rate; return the final losses."""
    curves, _ = d2l.lr_sweep(d2l.FashionCNN, make_optimizer,
                             d2l.FashionMNIST(batch_size=b), lrs, seed,
                             num_examples // b, verbose=False)
    return [d2l.final_loss(c, k=len(c) // 4) for c in curves.values()]
```

Under SGD with momentum ($\beta = 0.9$), increasing the batch size $8\times$ from $b = 8$ to $b = 64$ across `sgd_lrs` shifts the optimal learning rate rightward by $4\text{--}8\times$ (at $b = 64$ the final loss is nearly flat between $\eta = 0.05$ and $0.1$):

<a id="batch-size-learning-rate-rules-2" name="batch-size-learning-rate-rules-2"></a>

```python
sgd_lrs = [0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2]
make_sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr,
                                             momentum=0.9)
seed = random.getrandbits(32)
sgd_small = final_loss_at(make_sgd, sgd_lrs, b=8, seed=seed)
sgd_big = final_loss_at(make_sgd, sgd_lrs, b=64, seed=seed)
for b, loss in ((8, sgd_small), (64, sgd_big)):
    print(f'b={b:2d}: best lr {sgd_lrs[np.nanargmin(loss)]:g}')
d2l.plot(sgd_lrs, [sgd_small, sgd_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=8', 'b=64'])
```

By contrast, increasing the batch size $64\times$ from $b = 2$ to $b = 128$ under Adam across `adam_lrs` shifts the optimal learning rate by only $4\text{--}8\times$ ($2$ to $3$ grid steps of $2\times$), matching $\sqrt{64} = 8\times$ rather than $64\times$:

<a id="batch-size-learning-rate-rules-3" name="batch-size-learning-rate-rules-3"></a>

```python
adam_lrs = [0.0001 * 2 ** k for k in range(13)]  # 0.0001 to 0.4096
make_adam = lambda model, lr: torch.optim.Adam(model.parameters(), lr)
seed = random.getrandbits(32)
adam_small = final_loss_at(make_adam, adam_lrs, b=2, seed=seed)
adam_big = final_loss_at(make_adam, adam_lrs, b=128, seed=seed)
i, j = int(np.nanargmin(adam_small)), int(np.nanargmin(adam_big))
print(f'best lr: {adam_lrs[i]:g} at b=2; {adam_lrs[j]:g} at b=128, '
      f'final loss {adam_big[j]:.3f}')
for rule, k in (('no scaling', 0), ('square root', 3), ('linear', 6)):
    if i + k < len(adam_lrs):
        print(f'{rule:11s}: lr {adam_lrs[i + k]:g} at b=128, '
              f'final loss {adam_big[i + k]:.3f}')
    else:
        print(f'{rule:11s}: lr {adam_lrs[i] * 2 ** k:g}, beyond the grid')
d2l.plot(adam_lrs, [adam_small, adam_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=2', 'b=128'])
```

#### Practical Procedure for Selecting Batch Size <a id="practical-procedure-for-selecting-batch-size" name="practical-procedure-for-selecting-batch-size"></a>

1. **Saturate hardware arithmetic first:** Increase $b$ at least until per-step execution time begins to scale linearly with $b$ ([Section 9.2](#sec_sgd)).
2. **Estimate $b_{\text{noise}}$ post-warmup:** Measure `noise_scale` after the initial loss drop (e.g., a few hundred steps into training), as $b_{\text{noise}}$ can start very small at initialization and grow by $1\text{--}2$ orders of magnitude during training, as it did for `TinyLM` (motivating batch-size warmup ramps in large pretraining runs such as GPT-3 (Brown, 2020)).
3. **Position $b$ relative to $b_{\text{crit}} \approx b_{\text{noise}}$:** When compute/data is the bottleneck, choose $b \lesssim 0.3\,b_{\text{crit}}$; when wall-clock time across parallel accelerators is the bottleneck, choose $b \approx b_{\text{crit}}$ (where $S = 2S_{\min}$ and $E = 2E_{\min}$), and avoid $b \gg b_{\text{crit}}$.
4. **Scale $\eta$ via [Eq. 9.8.6](#eq_lr-rules):** Scale $\eta \propto b$ for SGD/Momentum and $\eta \propto \sqrt{b}$ for AdamW up to $b_{\text{crit}}$, paired with linear warmup ([Learning-Rate Warmup](#subsec_scheduler-warmup)).

### Summary <a id="summary-8" name="summary-8"></a>

The **gradient-noise scale** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ marks the batch size at which sampling noise power equals signal power, and can be estimated online without full-dataset passes from squared gradient norms at two batch sizes $b_{\text{s}} < b_{\text{l}}$ ([Eq. 9.8.1](#eq_sqnorm-bias)). Under tuned learning rates, the steps $S(b)$ and examples $E(b) = b\,S(b)$ required to reach a target loss follow the hyperbolic trade-off $S(b)/S_{\min} = 1 + b_{\text{crit}}/b$ and $E(b)/E_{\min} = 1 + b/b_{\text{crit}}$ around the knee $b_{\text{crit}} \approx b_{\text{noise}}$, separating a data-efficient small-batch regime ($b \ll b_{\text{crit}}$) from a step-saturated large-batch regime ($b \gg b_{\text{crit}}$). Below $b_{\text{crit}}$, the optimal learning rate scales linearly ($\eta \propto b$) for SGD and momentum and as the square root ($\eta \propto \sqrt{b}$) for Adam and AdamW, leveling off once $b$ passes $b_{\text{crit}}$.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. <a id="ex_batch-size-fixed-rate" name="ex_batch-size-fixed-rate"></a>**Larger batch size at an unchanged learning rate.** Using [Eq. 9.8.3](#eq_noisy-step) and [Eq. 9.8.4](#eq_best-step), show that if $\eta$ is held fixed at $\eta_0 = \eta_{\text{opt}}(b_0)$ while the batch size is increased to $b > b_0$, the guaranteed single-step decrease improves by factor $2 - (1 + b_{\text{noise}}/b)/(1 + b_{\text{noise}}/b_0) < 2$, never more than doubling even as $b \to \infty$.

1. <a id="ex_batch-size-time-optimal-compute-optimal" name="ex_batch-size-time-optimal-compute-optimal"></a>**Time-optimal vs. compute-optimal batch size.** If one step at batch size $b$ takes wall-clock time $t(b) = t_0(1 + b/b_{\text{sat}})$, use [Eq. 9.8.5](#eq_steps-examples) to derive the batch size $b^\star$ that minimizes total wall-clock time $T(b) = t(b)S(b)$ and compute its data overhead $E(b^\star)/E_{\min}$.

1. <a id="ex_batch-size-noise-scale-over-training" name="ex_batch-size-noise-scale-over-training"></a>[code] **Evolution of signal and noise over training.** Modify `noise_scale` to return $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$, and their ratio $b_{\text{noise}}$ separately, track all three on `TinyLM` at steps $0, 25, 50, 100, 200, 500, 1000, 2000, 3000$, and verify that the $100\times$ growth in $b_{\text{noise}}$ is driven primarily by the drop in signal $\|\nabla f\|^2$ rather than an increase in $\operatorname{tr}\boldsymbol{\Sigma}$.

1. <a id="ex_batch-size-past-elbow" name="ex_batch-size-past-elbow"></a>[code] **Scaling past the critical batch size.** Extend the `TinyLM` step-to-target sweep of [Empirical Verification: Steps to Target and Scaling Rules](#subsec_batch-size-steps) to $b = 1{,}024$ under the square-root rule $\eta \propto \sqrt{b}$ versus clamping $\eta$ at its $b = 256$ value, and explain why continuing to scale $\eta$ above $b_{\text{crit}}$ degrades convergence.

[Discussions](https://d2l.discourse.group/t/36765)

## Scaling Up <a id="sec_scaling" name="sec_scaling"></a>

Neural networks are developed at small scale and deployed at large scale. Because a multi-billion-parameter pretraining run cannot afford a grid search over learning rates, practitioners tune hyperparameters on a small **proxy model** of the same architectural family and transfer them to the target scale.

Under the **standard parametrization** (SP) used by default in deep learning frameworks, where layer weights are initialized with variance $1/\text{fan-in}$ and all layers share a single global learning rate $\eta$, the optimal learning rate *does not transfer across model width*. As layer width $n$ increases, a single Adam step changes hidden-layer pre-activations by $O(\eta n)$ because the $n$ terms in the matrix-vector product $\Delta\mathbf{W}\,\mathbf{h}$ align in sign with the incoming activations $\mathbf{h}$. Consequently, the optimal learning rate drifts downward as the model widens.

The **Maximal Update Parametrization** ($\mu\text{P}$, Yang & Hu (2021); Yang et al. (2022)) eliminates this drift by scaling the learning rate and output multiplier of each layer according to its fan-in and fan-out growth, ensuring that every hidden layer experiences $\Theta(1)$ feature updates as width $n \to \infty$. In this section, we measure the learning-rate drift under SP across a $64\times$ range of MLP widths ($n = 128$ to $8{,}192$), derive the first-step scaling rule, implement $\mu\text{P}$ and verify it with the one-step **coordinate check** (Yang et al., 2022; Dey et al., 2024), demonstrate zero-shot learning-rate transfer across widths, and extend the rules to Transformers, spectral-norm optimizers, and depth.

<a id="scaling-scaling-up" name="scaling-scaling-up"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="scaling-scaling-up-1" name="scaling-scaling-up-1"></a>

```python
import random
```

### Learning Rate and Width Under Standard Parametrization <a id="learning-rate-and-width-under-standard-parametrization" name="learning-rate-and-width-under-standard-parametrization"></a>

#### A Family of Widths and Learning-Rate Drift <a id="subsec_scaling-sweep" name="subsec_scaling-sweep"></a>

Consider a three-hidden-layer ReLU MLP on Fashion-MNIST whose hidden width $n$ varies across $\{128, 512, 2048, 8192\}$ (from $1.35 \times 10^5$ to $1.41 \times 10^8$ parameters). Note how each weight matrix scales with $n$:

* **Input layer (`fc_in`, $784 \to n$):** fan-in is fixed ($784$), fan-out grows with $n$.
* **Hidden layers (`fc_h1`, `fc_h2`, $n \to n$):** both fan-in and fan-out grow with $n$.
* **Output readout (`fc_out`, $n \to 10$):** fan-in grows with $n$, fan-out is fixed ($10$).

Under standard parametrization (SP), every weight matrix is initialized from $\mathcal{N}(0, 1/\text{fan-in})$, biases are initialized to zero, and all parameters share a single Adam learning rate $\eta$. We first flatten and normalize the $60{,}000$ Fashion-MNIST training images onto the accelerator:

<a id="scaling-a-family-of-widths-1" name="scaling-a-family-of-widths-1"></a>

```python
fashion = d2l.FashionMNIST()
device = d2l.try_gpu()
X = (fashion.train.data.float().reshape(-1, 784) / 255).to(device)
Y = fashion.train.targets.to(device)
```

Next we define `MLP(width)` with layers $784 \to n \to n \to n \to 10$ initialized with standard deviation $\text{fan-in}^{-1/2}$ and a single Adam learning rate across all parameters:

<a id="scaling-a-family-of-widths-2" name="scaling-a-family-of-widths-2"></a>

```python
class MLP(nn.Module):
    """A three-hidden-layer ReLU network under standard parametrization."""
    def __init__(self, width):
        super().__init__()
        self.fc_in = nn.Linear(784, width)
        self.fc_h1 = nn.Linear(width, width)
        self.fc_h2 = nn.Linear(width, width)
        self.fc_out = nn.Linear(width, 10)
        for lin in (self.fc_in, self.fc_h1, self.fc_h2, self.fc_out):
            nn.init.normal_(lin.weight, std=lin.in_features ** -0.5)
            nn.init.zeros_(lin.bias)

    def features(self, X):
        h = F.relu(self.fc_h1(F.relu(self.fc_in(X))))
        return F.relu(self.fc_h2(h))

    def forward(self, X):
        return self.fc_out(self.features(X))

    def configure_adam(self, lr):
        return torch.optim.Adam(self.parameters(), lr)
```

To measure how the optimal learning rate varies with width $n$, `train_mlp` trains `arch(width)` for $400$ steps of Adam ($b = 512$) and returns the mean loss over the final $50$ steps (capped at $2.5$ for diverged runs):

<a id="scaling-a-family-of-widths-3" name="scaling-a-family-of-widths-3"></a>

```python
def train_step(model, optimizer, Xb, Yb):
    loss = F.cross_entropy(model(Xb), Yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach()

def train_mlp(arch, width, lr, seed, num_steps=400, batch_size=512):
    torch.manual_seed(seed)
    model = arch(width).to(device)
    optimizer = model.configure_adam(lr)
    idx = torch.as_tensor(np.random.default_rng(seed).integers(
        0, X.shape[0], (num_steps, batch_size)), device=device)
    losses = torch.stack([train_step(model, optimizer, X[i], Y[i])
                          for i in idx])
    v = float(losses[-50:].mean())  # Mean minibatch loss of the last 50 steps
    return min(v, 2.5) if math.isfinite(v) else 2.5
```

The helpers `sweep`, `print_optimum`, and `plot_sweep` evaluate `train_mlp` across a grid of widths, learning rates, and seeds, fit the log–log slope of the optimal learning rate $\eta^\star(n)$ versus $n$, and plot the seed-averaged loss curves:

<a id="scaling-learning-rate-sweep-1" name="scaling-learning-rate-sweep-1"></a>

```python
def sweep(arch, widths, lrs, seeds):
    """Score of every width and learning rate, one column per seed."""
    return {w: np.array([[train_mlp(arch, w, lr, s) for s in seeds]
                         for lr in lrs]) for w in widths}

def print_optimum(loss, lrs):
    """Best rate of the seed-averaged loss per width; slope in log-log."""
    widths = list(loss)
    best = [lrs[loss[w].mean(1).argmin()] for w in widths]
    slope = np.polyfit(np.log(widths), np.log(best), 1)[0]
    print('best lr:', '  '.join(f'{lr:.1e}' for lr in best),
          f'   slope {slope:+.2f}')

def plot_sweep(loss, lrs):
    d2l.plot(lrs, [l.mean(1) for l in loss.values()], 'learning rate',
             'training loss', xscale='log', ylim=[0.2, 0.8],
             legend=[f'width {w}' for w in loss])
```

We now execute `sweep` on `MLP` across widths $n \in \{128, 512, 2048, 8192\}$ and $10$ log-spaced learning rates $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ over two shared seeds:

<a id="scaling-the-sweep" name="scaling-the-sweep"></a>

```python
widths = [128, 512, 2048, 8192]
lrs = [2.0 ** k for k in range(-14, -4)]
seeds = [random.getrandbits(32) for _ in range(2)]  # Shared by every sweep
sp_loss = sweep(MLP, widths, lrs, seeds)
print_optimum(sp_loss, lrs)
plot_sweep(sp_loss, lrs)
```

Under standard parametrization, the U-shaped loss curves shift steadily to the left as width grows: the optimal learning rate drops $16$–$32\times$ (from $\sim 3.9 \times 10^{-3}$ at width $128$ to $\sim 1$–$2 \times 10^{-4}$ at width $8{,}192$, a log–log slope of $-0.7$ to $-0.8$). Applying the width-$128$ optimal learning rate directly to the width-$8{,}192$ model pushes it far up the unstable right arm of its curve, wiping out the benefit of the $1{,}000\times$ larger parameter count.

#### Optimal Learning Rate Drift on the First Adam Step <a id="optimal-learning-rate-drift-on-the-first-adam-step" name="optimal-learning-rate-drift-on-the-first-adam-step"></a>

To see why $\eta^\star$ must fall with width $n$, consider a square hidden weight matrix $\mathbf{W} \in \mathbb{R}^{n \times n}$ mapping activation vector $\mathbf{h} \in \mathbb{R}^n$ to $\mathbf{z} = \mathbf{W}\mathbf{h}$. Because $W_{ij} \sim \mathcal{N}(0, 1/n)$ is independent of $\mathbf{h}$ at initialization, each coordinate $z_i$ has variance $\Theta(1)$ independent of $n$.

For a single example with backpropagated output gradient $\boldsymbol{\delta} = \partial \ell / \partial \mathbf{z}$, the weight gradient is the outer product $\mathbf{G} = \boldsymbol{\delta}\mathbf{h}^\top$. On step $1$, Adam's bias-corrected update is $\Delta\mathbf{W} = -\eta\,\operatorname{sign}(\mathbf{G}) = -\eta\,\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$. Evaluated on the same activation vector $\mathbf{h}$, the resulting shift in pre-activation $z_i$ is

$$
\begin{aligned}
(\Delta\mathbf{W}\, \mathbf{h})_i
&= -\eta \sum_{j=1}^{n} \operatorname{sign}(\delta_i h_j)\, h_j
= -\eta\, \operatorname{sign}(\delta_i) \sum_{j=1}^{n} |h_j| \\
&= -\eta\, \operatorname{sign}(\delta_i)\, n\, \overline{|h|},
\end{aligned}
$$

<p align="right">(9.9.1)</p>

<a id="eq_scaling_first_step" name="eq_scaling_first_step"></a>

where $\overline{|h|} = \frac{1}{n}\sum_{j=1}^n |h_j| = \Theta(1)$. Because $\Delta W_{ij}$ is correlated with $h_j$, all $n$ terms in the sum share the same sign and add coherently ($O(n)$) rather than cancelling like random-sign initialization terms ($O(\sqrt{n})$). To keep the feature update $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ invariant to width $n$, the learning rate of a hidden matrix with fan-in $n$ must scale as **$\eta \propto 1/n$** (log–log slope $-1$; the empirical slope of $-0.7$ to $-0.8$ on the full MLP reflects a compromise between the $n \times n$ hidden matrices and the fixed-fan-in input layer and biases).

### Maximal Update Parametrization ($\mu\text{P}$) <a id="maximal-update-parametrization" name="maximal-update-parametrization"></a>

#### The $\mu\text{P}$ Scaling Rules <a id="the-scaling-rules" name="the-scaling-rules"></a>

Rather than forcing a single global learning rate across layers with different fan-in scaling, **Maximal Update Parametrization** ($\mu\text{P}$, Yang & Hu (2021); Yang et al. (2022)) scales each layer relative to a reference **base width** $n_{\text{base}}$ via the **width multiplier** $m = n / n_{\text{base}}$ ([Table: Maximal Update Parametrization ($\mu\text{P}$) rules for Adam…](#tab_mup-rules)):

1. **Input weights and 1D biases/norms (fixed fan-in):** Keep initial variance $1/\text{fan-in}$ and learning rate $\eta$ unchanged.
2. **Hidden matrices (fan-in and fan-out $\propto n$):** Keep initial variance $1/\text{fan-in} = 1/n$ and scale the Adam learning rate as **$\eta / m$**, so that $(\eta / m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ at every width.
3. **Output readout matrix (fan-in $\propto n$, fixed fan-out):** Because both $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ and $\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$ sum $n$ correlated terms into the output logits, $\mathbf{W}_{\text{out}}$ must have entry magnitude $O(1/n)$ rather than $O(1/\sqrt{n})$. Fixing the unscaled weight initialization variance at $1/n_{\text{base}}$, multiplying the output logits by **$1/m$** in the forward pass, and keeping the Adam learning rate at $\eta$ ensures that both the effective output weights and their updates scale as $O(1/n)$, producing $\Theta(1)$ logit updates at every width.

Maximal Update Parametrization ($\mu\text{P}$) rules for Adam relative to base width $n_{\textrm{base}}$ with width multiplier $m = n/n_{\textrm{base}}$.

<a id="tab_mup-rules" name="tab_mup-rules"></a>

| Parameter group | Initial variance | Adam learning rate | Forward multiplier |
|:--|:--|:--|:--|
| Input weights & all biases | $1/\textrm{fan-in}$ (biases $0$) | $\eta$ | $1$ |
| Hidden matrices ($n \times n$) | $1/\textrm{fan-in} = 1/n$ | $\eta / m$ | $1$ |
| Output readout ($n \times d_{\text{out}}$) | $1/n_{\textrm{base}}$ | $\eta$ | $1/m$ |

<a id="scaling-the-rules" name="scaling-the-rules"></a>

```python
class MuMLP(MLP):
    """The same network under muP, relative to a width-8,192 base."""
    def __init__(self, width, base_width=8192):
        super().__init__(width)
        self.m = width / base_width
        # Rule 3: output init variance 1/base_width at every width
        with torch.no_grad():
            self.fc_out.weight.mul_(self.m ** 0.5)

    def forward(self, X):
        # Rule 3: scale the output matrix's logits; the bias is untouched
        return self.fc_out(self.features(X) / self.m)

    def configure_adam(self, lr):
        hidden = [self.fc_h1.weight, self.fc_h2.weight]
        rest = [p for p in self.parameters()
                if not any(p is q for q in hidden)]
        return torch.optim.Adam([
            {'params': rest, 'lr': lr},
            {'params': hidden, 'lr': lr / self.m}])  # Rule 2: hidden LR / m
```

*(Setting `base_width=8192` makes `MuMLP` identical to `MLP` at the largest width $n = 8{,}192$, allowing direct comparison with the SP sweep above; in production, `base_width` is set to the small proxy width and $m > 1$ scales up to the target model.)*

#### The Coordinate Check and Learning-Rate Transfer <a id="subsec_scaling-coord-check" name="subsec_scaling-coord-check"></a>

To verify a $\mu\text{P}$ implementation before launching a sweep, the **coordinate check** (Yang et al., 2022; Dey et al., 2024) takes a single Adam step across widths $n \in \{128, 256, \ldots, 8192\}$ and measures the mean absolute activation $\overline{|h_\ell|}$ of each layer via `activations` and `coord_check`:

<a id="scaling-the-coordinate-check-1" name="scaling-the-coordinate-check-1"></a>

```python
def activations(model, Xb):
    with torch.inference_mode():
        h1 = F.relu(model.fc_in(Xb))
        h2 = F.relu(model.fc_h1(h1))
        h3 = F.relu(model.fc_h2(h2))
        return [float(h.abs().mean()) for h in (h1, h2, h3, model(Xb))]

def coord_check(arch, widths, lr, seed, num_steps=1):
    Xb, Yb = X[:256], Y[:256]
    sizes = []
    for width in widths:
        torch.manual_seed(seed)
        model = arch(width).to(device)
        optimizer = model.configure_adam(lr)
        for _ in range(num_steps):
            train_step(model, optimizer, Xb, Yb)
        sizes.append(activations(model, Xb))
    return list(zip(*sizes))
```

Running `coord_check` on the standard-parametrization `MLP` across seven widths $n \in \{128, 256, \ldots, 8192\}$ at width $128$'s optimal learning rate `lr_128` reveals severe activation blow-up with width:

<a id="scaling-the-coordinate-check-2" name="scaling-the-coordinate-check-2"></a>

```python
check_widths = [128 * 2 ** k for k in range(7)]  # 128 to 8,192
lr_128 = lrs[sp_loss[128].mean(1).argmin()]  # SP's best rate at width 128
sp_acts = coord_check(MLP, check_widths, lr_128, seeds[0])
d2l.plot(check_widths, list(sp_acts), 'width', 'mean |activation|',
         xscale='log', yscale='log', ylim=[0.05, 1000],
         legend=['layer 1', 'layer 2', 'layer 3', 'logits'])
```

Running the exact same one-step `coord_check` on `MuMLP` at the base-width learning rate `lr_base` confirms that $\mu\text{P}$ keeps all three hidden layers and the output logits invariant across widths:

<a id="scaling-the-coordinate-check-3" name="scaling-the-coordinate-check-3"></a>

```python
lr_base = lrs[sp_loss[8192].mean(1).argmin()]  # Best at the base width
mup_acts = coord_check(MuMLP, check_widths, lr_base, seeds[0])
d2l.plot(check_widths, list(mup_acts), 'width', 'mean |activation|',
         xscale='log', yscale='log', ylim=[0.05, 1000],
         legend=['layer 1', 'layer 2', 'layer 3', 'logits'])
```

Under SP (`MLP`), layer $2$, layer $3$ and the output logits approach $O(n)$, $O(n^2)$ and $O(n^3)$ growth at the widest widths (the logits rise about $1{,}000\times$ from width $128$ to width $8{,}192$ after a single step). Under $\mu\text{P}$ (`MuMLP`), every layer's activation and logit scale remains flat across all seven widths.

Repeating the $400$-step learning-rate sweep under $\mu\text{P}$ confirms that the optimal learning rate aligns across the entire $64\times$ width range:

<a id="scaling-learning-rate-transfer" name="scaling-learning-rate-transfer"></a>

```python
mup_loss = sweep(MuMLP, widths[:-1], lrs, seeds)
mup_loss[widths[-1]] = sp_loss[widths[-1]]  # At the base width muP is SP
print_optimum(mup_loss, lrs)
plot_sweep(mup_loss, lrs)
```

Finally, we compare the training loss achieved at width $8{,}192$ when transferring the learning rate tuned on the narrow width-$128$ proxy versus tuning directly at width $8{,}192$ under both SP and $\mu\text{P}$:

<a id="scaling-learning-rate-transfer-1" name="scaling-learning-rate-transfer-1"></a>

```python
for name, loss in (('SP', sp_loss), ('muP', mup_loss)):
    mean = {w: l.mean(1) for w, l in loss.items()}
    print(f'{name:3s} best loss per width:',
          '  '.join(f'{m.min():.3f}' for m in mean.values()))
    small, wide = widths[0], widths[-1]
    tuned, own = mean[small].argmin(), mean[wide].argmin()
    for label, i in ((f'the width-{small} lr', tuned), ('its own lr', own)):
        runs = '  '.join(f'{v:.3f}' for v in loss[wide][i])
        print(f'    width {wide} at {label:16s} {mean[wide][i]:.3f}'
              f'  (seeds {runs})')
```

Under $\mu\text{P}$, the log–log slope of $\eta^\star(n)$ collapses from $-0.7$ or steeper under SP to near zero (the optimum moves by at most one grid step across the $64\times$ width range): transferring the learning rate tuned at width $128$ directly to width $8{,}192$ incurs $\le 0.003$ nats of suboptimality (well below seed noise), compared to a $0.10\text{--}0.15$-nat penalty under SP.

### Extensions to Transformers and Spectral Optimizers <a id="extensions-to-transformers-and-spectral-optimizers" name="extensions-to-transformers-and-spectral-optimizers"></a>

#### $\mu\text{P}$ Rules for a Transformer <a id="rules-for-a-transformer" name="rules-for-a-transformer"></a>

Applying $\mu\text{P}$ to a Transformer such as `TinyLM` ([The Language Model TinyLM](#subsec_tinylm)) with model dimension $d$ and width multiplier $m = d / d_{\text{base}}$ follows the exact same fan-in/fan-out classification, with one additional rule for attention logits ([Table: Maximal Update Parametrization ($\mu\text{P}$) rules for a…](#tab_mup-transformer)): because learned query and key vectors align during training, their dot product $\mathbf{q}^\top\mathbf{k}$ over head dimension $d_k \propto d$ grows as $O(d_k)$, requiring attention scaling by $1/d_k$ (an extra factor of $1/\sqrt{m}$ relative to standard $1/\sqrt{d_k}$ scaling (Yang et al., 2022)).

Maximal Update Parametrization ($\mu\text{P}$) rules for a Transformer under Adam ($m = d/d_{\textrm{base}}$).

<a id="tab_mup-transformer" name="tab_mup-transformer"></a>

| Component | Scaling reason | $\mu\text{P}$ rule |
|:--|:--|:--|
| Embeddings, 1D biases, LayerNorm scales/shifts | Fixed fan-in (lookup or elementwise) | Learning rate $\eta$ |
| Internal block matrices (`qkv`, `proj`, `mlp1`, `mlp2`) | Both fan-in and fan-out $\propto d$ | Learning rate $\eta/m$, init variance $1/\text{fan-in}$ |
| Output readout `head` | Fan-in $\propto d$, fixed vocabulary size $V$ | Init variance $1/d_{\text{base}}$, logits $\times 1/m$, learning rate $\eta$ |
| Attention dot-product scores | Inner product of aligned $d_k$-vectors | Scale scores by $1/d_k$ (extra factor $1/\sqrt{m}$) |
| Residual branches, when the depth $L$ also grows | $L$ branch outputs add in the residual stream | Multiply each branch by $L_{\text{base}}/L$ ([Depth, Weight Decay, and Finite Size](#subsec_scaling-depth)) |

#### The Spectral Scaling Condition and Muon <a id="the-spectral-scaling-condition-and-muon" name="the-spectral-scaling-condition-and-muon"></a>

As Yang et al. (2023) show, all $\mu\text{P}$ rules can be unified under a single operator-norm principle: for a layer mapping $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ with $\|\mathbf{h}\|_2 = \Theta(\sqrt{d_{\text{in}}})$ to $\mathbf{z} \in \mathbb{R}^{d_{\text{out}}}$ with $\|\mathbf{z}\|_2 = \Theta(\sqrt{d_{\text{out}}})$, preserving $\Theta(1)$ entrywise activations and updates requires both the weight matrix $\mathbf{W}$ and its update $\Delta\mathbf{W}$ to have spectral norm

$$
\|\Delta\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\textrm{out}}}{d_{\textrm{in}}}}\right).
$$

<p align="right">(9.9.2)</p>

<a id="eq_spectral_condition" name="eq_spectral_condition"></a>

For a square $n \times n$ hidden matrix, [Eq. 9.9.2](#eq_spectral_condition) requires $\|\Delta\mathbf{W}\|_2 = \Theta(1)$. Under Adam, a rank-$1$ sign update has $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n)$, requiring $\eta \propto 1/n$. Under Muon ([Section 9.6](#sec_muon)), the orthogonalized update $\mathrm{NS}_5(\cdot)$ has unit spectral norm by construction; if scaled by $\sqrt{d_{\text{out}}/d_{\text{in}}}$ (Bernstein, 2025), its learning rate transfers across widths directly with no $1/m$ correction (whereas the AdamW-matched factor $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ of [Section 9.6](#sec_muon) has spectral norm $\Theta(\eta\sqrt{n})$ and therefore scales as $\eta \propto 1/\sqrt{n}$; Exercise [Spectral norm condition across layers and optimizers](#ex_scaling-spectral)).

#### Depth, Weight Decay, and Finite Size <a id="subsec_scaling-depth" name="subsec_scaling-depth"></a>

So far we have varied the width alone. A real scale-up also adds layers, and under AdamW the weight decay has to follow whatever is done to the learning rate. Both need a rule of their own.

Consider depth first. In a network of $L$ residual blocks, the residual stream is the sum of $L$ branch outputs. If every branch contributes $\Theta(1)$, the sum grows with $L$, and so does the effect of one optimizer step, since every block moves the output. The remedy has the same form as the logit multiplier: multiply each residual branch by $(L_{\text{base}}/L)^{\alpha}$. Two exponents have been proposed. With $\alpha = 1/2$ the branch outputs add like independent random terms, which they are at initialization (Bordelon et al., 2024; Yang et al., 2024). With $\alpha = 1$ they add like aligned terms, which they become once training has correlated them. This is the argument that gave the readout $1/n$ and not $1/\sqrt{n}$. Dey et al. (2025) find that in Transformers only $\alpha = 1$ keeps every block learning features as $L$ grows, and that the learning rate then transfers across depth as it does across width.

Weight decay comes next. Under AdamW, the decay timescale $\tau = 1/(\eta\lambda)$ sets how fast the weights approach their equilibrium norm ([Section 9.5](#sec_adam)). A rule that divides a layer's learning rate by $m$ and leaves $\lambda$ alone makes that layer's $\tau$ grow $m$-fold, so the wide model is regularized differently from the small one it was tuned on. One consistent choice is to hold $\tau$ fixed: multiply $\lambda$ by $m$ wherever $\eta$ is divided by $m$ (Wang & Aitchison, 2025).

Finally, all of these rules are exact only in the limit of infinite size. At practical widths the optimum still drifts a little; in our own sweep it moved by one grid step. A transferred learning rate is therefore best used as the center of a narrow sweep at the target size, not as a substitute for one.

### Summary <a id="summary-9" name="summary-9"></a>

Under standard parametrization (SP), a single Adam step changes the output of a hidden layer with fan-in $n$ by $\Theta(\eta n)$, causing the optimal learning rate $\eta^\star(n)$ to drift downward as the network widens. **Maximal Update Parametrization ($\mu\text{P}$)** scales hidden-matrix learning rates by $1/m$ (where $m = n/n_{\text{base}}$), fixes output-layer initialization variance at $1/n_{\text{base}}$ while scaling logits by $1/m$, and scales Transformer attention scores by $1/d_k$, achieving $\Theta(1)$ feature updates and zero-shot learning-rate transfer across widths. A one-step **coordinate check** verifies across a geometric progression of widths that layer activation magnitudes remain flat after an optimizer step. Extending hyperparameter transfer to full scale-ups additionally scales residual branches by $L_{\text{base}}/L$ with depth and holds the AdamW decay timescale $\tau = 1/(\eta\lambda)$ constant as layer learning rates vary, providing an asymptotic anchor around which narrow target-scale sweeps can be centered.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. <a id="ex_scaling-breaking-mup" name="ex_scaling-breaking-mup"></a>[code] **Diagnosing broken $\mu\text{P}$ rules with the coordinate check.** Set `base_width=128` in `MuMLP` and use `coord_check` at `lr_128` to test three deliberate bugs one at a time: (a) omitting the $1/m$ logit multiplier, (b) omitting the $\eta/m$ hidden learning-rate scaling, and (c) scaling the hidden learning rate by $\eta/m^2$. Identify which errors `coord_check` catches immediately and why over-shrinking updates ($\eta/m^2$) requires a multi-step loss sweep to detect.

1. <a id="ex_scaling-base" name="ex_scaling-base"></a>[code] **Effect of the reference base width.** Rerun the $\mu\text{P}$ sweep with `base_width=128` across widths $\{128, 512, 2048, 8192\}$, verify that the log–log slope of $\eta^\star(n)$ remains near zero, and identify which constant ratio (input-to-hidden learning-rate ratio vs. initial logit scale) accounts for the loss difference at width $8{,}192$.

1. <a id="ex_scaling-spectral" name="ex_scaling-spectral"></a>**Spectral norm condition across layers and optimizers.** ● Using [Eq. 9.9.2](#eq_spectral_condition), verify that the $\mu\text{P}$ rules of [Table: Maximal Update Parametrization ($\mu\text{P}$) rules for Adam…](#tab_mup-rules) give input, hidden, and output layers updates of spectral norm $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ under a rank-$1$ Adam step, and derive the width scaling of $\eta$ required for Muon ([Section 9.6](#sec_muon)) on the four block matrices of `TinyLM`.

1. <a id="ex_scaling-tinylm" name="ex_scaling-tinylm"></a>[code] **Implementing $\mu\text{P}$ and the coordinate check on `TinyLM`.** ● Apply [Table: Maximal Update Parametrization ($\mu\text{P}$) rules for a…](#tab_mup-transformer) to `d2l.TinyLM` across `d_model` $\in \{64, 128, 256, 512, 1024\}$ (`num_heads=2`, `base_width=64`) and verify with a one-step coordinate check at $\eta = 3 \times 10^{-3}$ that all sublayer output and logit magnitudes remain flat with width.

[Discussions](https://d2l.discourse.group/t/36766)

## Practice <a id="sec_practice" name="sec_practice"></a>

In our small experiments so far, training took a few seconds per run, allowing us to sweep grids of learning rates and repeat runs whenever an update diverged. Production training runs are different: when a single training run takes days or weeks, most settings must be fixed in advance, a single unguarded gradient spike can corrupt hours of progress, and the final checkpoint must not depend on the luck of the last minibatch draw.

Even at extreme scale (such as the $540$-billion-parameter PaLM model trained across $6{,}144$ TPU chips, which experienced roughly $20$ sudden loss spikes despite active gradient clipping (Chowdhery, 2022)), reliable training rests on three operational pillars:

1. **Guards against transient instabilities:** Global-norm **gradient clipping** ([An RNN Language Model from Scratch](13_chapter_recurrent-neural-networks.md#sec_rnn-scratch)) caps anomalous steps under SGD and protects AdamW's second-moment accumulator $\mathbf{v}_t$ from transient gradient spikes, paired with checkpoint-and-rewind recovery.
2. **Iterate smoothing:** Maintaining an **exponential moving average (EMA)** of model weights eliminates high-frequency noise-ball fluctuations without requiring a full learning-rate decay to zero.
3. **Systematic calibration from short proxy runs:** Selecting the batch size from device throughput and $b_{\text{noise}}$ ([Section 9.8](#sec_batch_size)), adopting battle-tested optimizer defaults, and calibrating the peak learning rate on a short run ($10\%$ of the horizon) before executing the full warmup-and-decay schedule ([Section 9.7](#sec_scheduler)).

In this section, we examine each of these three pillars and assemble them into a complete end-to-end configuration for an untuned $3.3$-million-parameter, $4$-block `TinyLM`.

<a id="practice" name="practice"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="practice-1" name="practice-1"></a>

```python
import random
```

### Gradient Clipping and Spike Recovery <a id="gradient-clipping-and-spike-recovery" name="gradient-clipping-and-spike-recovery"></a>

As introduced for recurrent networks in [An RNN Language Model from Scratch](13_chapter_recurrent-neural-networks.md#sec_rnn-scratch), global-norm **gradient clipping** treats the concatenated gradient across all parameters as a single vector $\mathbf{g}$ and rescales it whenever its Euclidean norm $\|\mathbf{g}\|_2$ exceeds a threshold $\theta$:

$$
\mathbf{g} \leftarrow \min\left(1,\; \frac{\theta}{\|\mathbf{g}\|_2}\right) \mathbf{g}.
$$

<p align="right">(9.10.1)</p>

<a id="eq_practice_clip" name="eq_practice_clip"></a>

Because the scaling factor $\theta / \|\mathbf{g}\|_2$ is global, clipping preserves the relative direction across all layers while capping the Euclidean norm of the gradient entering the optimizer at $\theta$.

<a id="practice-gradient-clipping-1" name="practice-gradient-clipping-1"></a>

```python
class Clipped:
    """Clip the global gradient norm before every optimizer step."""
    def __init__(self, optimizer, params, max_norm=1.0):
        self.optimizer, self.params = optimizer, list(params)
        self.max_norm, self.norms = max_norm, []

    def step(self):
        self.norms.append(nn.utils.clip_grad_norm_(self.params, self.max_norm))
        self.optimizer.step()

    def zero_grad(self):
        self.optimizer.zero_grad()
```

#### Clipping as a Guard vs. a Constant Brake <a id="subsec_practice-nan" name="subsec_practice-nan"></a>

In [Section 9.5](#sec_adam), SGD with momentum $0.9$ on `TinyLM` diverged to `inf` at $\eta = 1.0$ within the first $20$ steps. Is $\eta = 1.0$ too large for the entire loss surface, or only during the initial transient steps where freshly initialized weights produce large gradients? We first load the `WikiText103` stream ($b = 64$, window length $64$):

<a id="practice-a-nan-averted-1" name="practice-a-nan-averted-1"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=64)
```

Next, `run(seed, lr, max_norm)` trains `TinyLM` for $2{,}000$ steps of SGD with momentum $0.9$ clipped at `max_norm`, returning both the step losses and the pre-clip gradient norms:

<a id="practice-preventing-a-numerical-failure-1" name="practice-preventing-a-numerical-failure-1"></a>

```python
new_seed = lambda: random.getrandbits(31)

def run(seed, lr, max_norm, num_steps=2000):
    """SGD with momentum 0.9 on TinyLM, clipped at max_norm (math.inf: not
    at all); return the losses and the gradient norms before clipping."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    model = d2l.TinyLM(len(data.vocab))
    optimizer = Clipped(torch.optim.SGD(model.parameters(), lr, momentum=0.9),
                        model.parameters(), max_norm)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    return losses, torch.stack(optimizer.norms).cpu().numpy()
```

We now test $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ across two seeds, logging how many steps trigger clipping ($\|\mathbf{g}_t\|_2 > \theta$), the last step on which clipping fires, and the median gradient norm:

<a id="practice-a-nan-averted-2" name="practice-a-nan-averted-2"></a>

```python
settings = [(1.0, math.inf), (1.0, 1.0), (0.3, math.inf), (3.0, 1.0)]
seeds, runs = [new_seed() for _ in range(2)], {}
print(f'{"lr":>4}{"clip at":>9}{"final loss":>12}{"steps clipped":>15}'
      f'{"last":>6}{"median norm":>13}{"largest / median":>18}')
for seed in seeds:
    for lr, max_norm in settings:
        losses, norms = runs[seed, lr, max_norm] = run(seed, lr, max_norm)
        line = f'{lr:4g}{max_norm:9g}{d2l.final_loss(losses):12.3f}'
        if max_norm < math.inf:
            fired = np.nonzero(norms > max_norm)[0]  # Steps clipping changed
            median = np.median(norms)
            line += (f'{len(fired):15d}{fired.max(initial=0):6d}{median:13.2f}'
                     f'{norms[100:].max() / median:18.1f}')  # After step 100
        print(line)
```

At $\eta = 1.0$, clipping at $\theta = 1.0$ fires on only the first few dozen steps (all before step $50$) and never fires again over the remaining $1{,}950$ steps (where the median gradient norm is $\sim 0.25$), rescuing the run from `inf` down to $\sim 1.61\text{--}1.64$ nats. Here clipping acts as a **guard**: it intervenes on $<2\%$ of steps to prevent early transient blow-up (and handle heavy-tailed gradient noise (Zhang et al., 2020)). By contrast, at $\eta = 3.0$, clipping fires on every step for as long as the gradient norm stays finite, and the run still fails to train (its loss stalls at $100\text{--}200$ nats or overflows to `inf`): when clipping is permanently active as a **brake**, the learning rate $\eta$ is simply too large (Godbole et al., 2023). In practice, set $\theta$ roughly $3\text{--}5\times$ above the steady-state median gradient norm (typically $\theta = 1.0$) and monitor the clipping fraction.

#### Clipping Under AdamW and Operational Spike Recovery <a id="subsec_practice-spikes" name="subsec_practice-spikes"></a>

Under AdamW ([Section 9.5](#sec_adam)), a single anomalous gradient $g \gg \sqrt{v_{t-1}}$ already produces a bounded step of at most $\eta(1-\beta_1)/\sqrt{1-\beta_2}$ ($\approx 3.2\,\eta$ at $\beta_2 = 0.999$, or $0.45\,\eta$ at $\beta_2 = 0.95$). Instead of bounding the immediate step, **clipping under AdamW protects the second-moment state $\mathbf{v}_t$**: an unclipped $100\times$ gradient spike injects $(1-\beta_2) \times 10^4$ times the normal squared gradient into $v_t$, inflating the denominator $\sqrt{\hat{v}_t}$ and paralyzing learning for the next $\sim 1/(1-\beta_2)$ steps ($1{,}000$ steps at $\beta_2 = 0.999$; $20$ steps at $\beta_2 = 0.95$).

When a sudden loss spike occurs despite gradient clipping (and auxiliary logit regularizers such as PaLM's $z$-loss $10^{-4}\log^2(\sum_j e^{o_j})$; Exercise [Softmax logit drift and PaLM's $z$-loss](#ex_practice-logit-drift)), the standard operational remedy (Chowdhery, 2022; Zhang, 2022) is to **rewind to a checkpoint saved $\sim 100$ steps prior to the spike and skip the $200\text{--}500$ minibatches surrounding the trigger**, which requires checkpointing the model weights, optimizer moments $(\mathbf{m}_t, \mathbf{v}_t)$, scheduler step counter, and data-stream cursor at regular intervals.

### Weight Averaging (EMA) <a id="subsec_practice-weight-averaging" name="subsec_practice-weight-averaging"></a>

At a constant or non-zero learning rate, stochastic iterates fluctuate continuously around the optimum inside the noise ball ([Section 9.2](#sec_sgd)), where a mode of curvature $\lambda_{\text{curv}}$ has autocorrelation time $\sim 1/(\eta\lambda_{\text{curv}})$ steps. Maintaining an **exponential moving average (EMA)** $\bar{\mathbf{x}}_t$ of the live parameters $\mathbf{x}_t$ with decay coefficient $\alpha \in [0.99, 0.9999]$ (Polyak & Juditsky, 1992),

$$
\bar{\mathbf{x}}_t = \alpha\, \bar{\mathbf{x}}_{t-1} + (1 - \alpha)\, \mathbf{x}_t,
$$

<p align="right">(9.10.2)</p>

<a id="eq_practice_ema" name="eq_practice_ema"></a>

averages over a trailing window of $1/(1-\alpha)$ steps to cancel noise-ball fluctuations at evaluation time without altering the live training trajectory.

We compare constant-rate SGD ($\eta = 0.3$) with and without weight EMA ($\alpha = 0.999$, window $1{,}000$ steps $\approx 4.2$ epochs, started after epoch $5$ to avoid initial lag) against cosine learning-rate decay over $15$ epochs ($3{,}525$ steps) on `FashionCNN`. First we load `FashionMNIST` ($b = 256$) and define the validation accuracy helper `test_acc`:

<a id="practice-weight-averaging-1" name="practice-weight-averaging-1"></a>

```python
fashion = d2l.FashionMNIST(batch_size=256)
num_epochs, num_batches = 15, len(fashion.train_dataloader())
test_acc = lambda model: d2l.evaluate_accuracy(model, fashion.val_dataloader())
```

Next we define the `warmup_cosine` schedule helper and a weight EMA:

PyTorch's `torch.optim.swa_utils.AveragedModel` keeps the EMA, so only the schedule needs defining here.

<a id="practice-weight-averaging-4" name="practice-weight-averaging-4"></a>

```python
def warmup_cosine(peak, warmup, num_steps):
    """A linear warmup to peak over warmup steps, then a cosine to zero."""
    def schedule(t):
        if t < warmup:
            return peak * t / warmup
        return peak * (1 + math.cos(math.pi * (t - warmup)
                                    / (num_steps - warmup))) / 2
    return schedule
```

The training loop `train_fashion` runs plain SGD under `schedule(t)` for `num_epochs=15` epochs, recording held-out test accuracy at the end of every epoch for both the live weights and their EMA (started at epoch `start=5`):

<a id="practice-averaging-at-a-constant-learning-rate-1" name="practice-averaging-at-a-constant-learning-rate-1"></a>

```python
def train_fashion(seed, schedule, alpha=0.999, start=5):
    """Plain SGD on FashionCNN at the rate schedule(t); the test accuracy
    after every epoch of the weights and of their EMA from epoch start on."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    model = d2l.FashionCNN().to(d2l.try_gpu())
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)  # Times schedule
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    optimizer.register_step_post_hook(lambda *_: scheduler.step())
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(alpha))
    live, avg = [], []
    for epoch in range(num_epochs):
        if epoch == start:  # Its first update copies the current weights
            optimizer.register_step_post_hook(
                lambda *_: ema.update_parameters(model))
        d2l.train_steps(model, fashion, optimizer, num_batches)
        live.append(test_acc(model))
        avg.append(test_acc(ema) if epoch >= start else math.nan)
    return live, avg
```

We run `train_fashion` across two seeds for both a constant learning rate ($\eta = 0.3$) and cosine decay ($\eta: 0.3 \to 0$), comparing the range of live accuracies over the last five epochs against the final EMA accuracy:

<a id="practice-weight-averaging-2" name="practice-weight-averaging-2"></a>

```python
schedules = {'constant rate': lambda t: 0.3,
             'cosine decay': warmup_cosine(0.3, 0, num_epochs * num_batches)}
cnn_seeds, curves = [new_seed() for _ in range(2)], {}
print(f'{"test accuracy":<15}{"live, last five epochs":>24}{"live, final":>13}'
      f'{"EMA, final":>12}')
for seed in cnn_seeds:
    for name, schedule in schedules.items():
        live, avg = curves[seed, name] = train_fashion(seed, schedule)
        print(f'{name:<15}{min(live[-5:]):15.3f} to {max(live[-5:]):.3f}'
              f'{live[-1]:13.3f}{avg[-1]:12.3f}')
```

Plotting the epoch-by-epoch test accuracy trajectories for the first seed visualizes how the constant-rate EMA eliminates the noise-ball jitter of the live weights:

<a id="practice-weight-averaging-3" name="practice-weight-averaging-3"></a>

```python
(live, avg), (decayed, _) = (curves[cnn_seeds[0], name] for name in schedules)
d2l.plot(list(range(1, num_epochs + 1)), [live, avg, decayed], 'epoch',
         'test accuracy', ylim=[0.85, 0.925], figsize=(5, 2.5),
         legend=['constant rate, live weights', 'constant rate, EMA',
                 'cosine decay, live weights'], legend_loc='outside')
```

At a constant learning rate, the live weights jitter over a test-accuracy band of a few percentage points across the last five epochs, and occasionally far more when a single epoch goes badly, whereas their EMA rises smoothly along the top of the band to about $91\%$—matching the final accuracy of the cosine-decayed run without ever lowering the learning rate. Thus, during the constant plateau of a WSD schedule, weight EMA is a cheap approximation to a cooldown branch ([Branching Off the Plateau](#subsec_scheduler-branching)): it costs no extra steps. It is not a full replacement. On language models, averaging along the plateau recovers part of the cooldown gain, not all of it (Hagele et al., 2024).

### A Worked End-to-End Configuration <a id="a-worked-end-to-end-configuration" name="a-worked-end-to-end-configuration"></a>

We now synthesize the entire chapter to configure a $3{,}000$-step training run for an untuned $4$-block, width-$256$, $4$-head `TinyLM` ($3.3$ million parameters). [Table: Published optimizer configurations for four large language model…](#tab_practice_recipes) summarizes the published optimizer configurations of four frontier pretraining runs, and [Table: Diagnosing optimization failures from logged metrics (loss, pre-clip…](#tab_practice_symptoms) provides a diagnostic lookup table mapping training log symptoms to their remedies.

Published optimizer configurations for four large language model pretraining runs.

<a id="tab_practice_recipes" name="tab_practice_recipes"></a>

| Model | Optimizer | $\beta_1, \beta_2$ | Peak LR & schedule | Warmup | Clip $\theta$ | Weight decay $\lambda$ | Batch size |
|:--|:--|:--|:--|:--|:--|:--|:--|
| Llama 3 405B (Grattafiori et al., 2024) | AdamW | — | $8{\times}10^{-5}$, cosine to $8{\times}10^{-7}$ | 8k steps | — | — | ramp 4M $\to$ 16M tokens |
| DeepSeek-V3 (Liu et al., 2024) | AdamW | 0.9, 0.95 | $2.2{\times}10^{-4}$, WSD cosine to $2.2{\times}10^{-5}$ | 2k steps | 1.0 | 0.1 | ramp 3,072 $\to$ 15,360 seqs |
| OLMo 2 7B (OLMo, 2025) | AdamW | 0.9, 0.95 | $3{\times}10^{-4}$, cosine to $3{\times}10^{-5}$ | 2k steps | 1.0 | 0.1 (no emb) | 1,024 seqs |
| Kimi K2 (Kimi & Team, 2025) | MuonClip | — | $2{\times}10^{-4}$, WSD cosine to $2{\times}10^{-5}$ | 500 steps | — | 0.1 | 67M tokens |

Diagnosing optimization failures from logged metrics (loss, pre-clip gradient norm, clipping fraction, and relative step size $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$).

<a id="tab_practice_symptoms" name="tab_practice_symptoms"></a>

| Logged symptom | Diagnosis | Primary remedy |
|:--|:--|:--|
| Loss diverges in first few steps with exploding gradient norms | Step size exceeds initial local sharpness $2/L$ | Add linear warmup or global-norm clipping |
| Loss stalls high under Adam; initial relative weight updates $>10\%$ | Cold-start step corrupts initialization | Add linear warmup ($1\%\text{--}5\%$ of steps) |
| Loss stalls high under Adam even behind warmup | Peak learning rate $\eta_0$ too large | Lower $\eta_0$ by $2\text{--}3\times$ |
| Clipping fires on $>20\%\text{--}50\%$ of steps throughout training | Clipping acting as a constant brake | Lower $\eta_0$ before adjusting $\theta$ |
| Loss plateaus early with high step-to-step variance | Stationary noise ball at current $\eta / b$ | Decay $\eta_t \to 0$, evaluate weight EMA, or increase $b$ |
| Loss descends smoothly at constant slope until final step | Under-budgeted cumulative travel $B_T$ | Increase peak $\eta_0$ or total steps $T$ |

Following [Table: Published optimizer configurations for four large language model…](#tab_practice_recipes), we configure our $3.3\text{M}$-parameter `TinyLM` with:

1. **Batch size:** $b = 256$ sequences (where hardware throughput saturates and comparable to the post-warmup gradient-noise scale $b_{\text{noise}} \sim 100\text{--}200$).
2. **Optimizer & guards:** AdamW with $(\beta_1, \beta_2) = (0.9, 0.95)$, decoupled weight decay $\lambda = 0.1$ applied exclusively to 2D hidden matrices ([Parameters Exempt from Weight Decay and Optimizer State Memory](#subsec_adamw-what-not-to-decay)), global-norm gradient clipping at $\theta = 1.0$, and a short-window weight EMA ($\alpha = 0.995$).
3. **Peak learning rate calibration:** Three $300$-step ($10\%$-horizon) trial runs across $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ identify $\eta_0 = 3 \times 10^{-3}$ as optimal (with $<5\%$ of steps clipped, confirming that $\theta = 1.0$ acts purely as a guard).
4. **Schedule:** $60$-step linear warmup ($2\%$ of $T = 3{,}000$) followed by cosine decay to zero, which lowers validation loss by $0.05\text{--}0.06$ nats below the constant-rate baseline ($<0.01$-nat seed spread).

We first define `tiny_lm(seed)` to instantiate the $4$-block, width-$256$, $4$-head `TinyLM` and `sample_lm(b)` to draw random training windows for noise-scale estimation:

<a id="practice-a-worked-configuration-1" name="practice-a-worked-configuration-1"></a>

```python
def tiny_lm(seed):
    """A TinyLM of four blocks of width 256 on the GPU."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    return d2l.TinyLM(len(data.vocab), d_model=256, num_heads=4,
                      num_blks=4).to(d2l.try_gpu())

def sample_lm(b):  # b windows at random offsets in the training text
    starts = torch.randint(len(data.train) - data.num_steps, (b,))
    X, Y = data.windows(data.train, starts.numpy())
    return X.to(d2l.try_gpu()), Y.to(d2l.try_gpu())
```

The harness `train(seed, schedule, num_steps)` configures AdamW with $(\beta_1, \beta_2) = (0.9, 0.95)$ and weight decay $0.1$ restricted to 2D non-embedding matrices, wraps it in global-norm clipping (`max_norm=1.0`) and weight EMA (`alpha=0.995`), and returns the losses, live model, EMA model, and clipping rate:

<a id="practice-a-worked-configuration-3" name="practice-a-worked-configuration-3"></a>

```python
def train(seed, schedule, num_steps, max_norm=1.0, alpha=0.995):
    """AdamW with betas (0.9, 0.95) and weight decay 0.1 on the matrices at
    the rate schedule(t), clipped at max_norm, with an EMA of the weights;
    return the losses, the model, the EMA and the fraction of clipped steps."""
    model = tiny_lm(seed)
    matrices = [p for name, p in model.named_parameters()
                if p.ndim == 2 and 'emb' not in name]
    others = [p for name, p in model.named_parameters()
              if p.ndim != 2 or 'emb' in name]
    adamw = torch.optim.AdamW([{'params': matrices, 'weight_decay': 0.1},
                               {'params': others, 'weight_decay': 0.0}],
                              lr=1.0, betas=(0.9, 0.95))  # Times schedule
    scheduler = torch.optim.lr_scheduler.LambdaLR(adamw, schedule)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(alpha))
    adamw.register_step_post_hook(lambda *_: scheduler.step())
    adamw.register_step_post_hook(lambda *_: ema.update_parameters(model))
    optimizer = Clipped(adamw, model.parameters(), max_norm)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    clip_rate = (torch.stack(optimizer.norms) > max_norm).float().mean()
    return losses, model, ema, float(clip_rate)
```

At $b = 256$, we measure `d2l.noise_scale` at initialization, run three $300$-step ($10\%$-horizon) proxy trials across $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ to select the peak learning rate `peak`, and re-estimate `noise_scale` after $300$ steps:

<a id="practice-a-worked-configuration-4" name="practice-a-worked-configuration-4"></a>

```python
data.batch_size = 256  # Where the throughput levels off
seed, short = new_seed(), {}
print('noise scale at initialization: '
      f'{d2l.noise_scale(tiny_lm(seed), sample_lm, b_small=8, b_big=256):.0f}')
for lr in [1e-3, 3e-3, 1e-2]:
    losses, model, _, clip_rate = train(seed, lambda t: lr, num_steps=300)
    short[lr] = (d2l.final_loss(losses), model)
    print(f'lr {lr:g}: loss {short[lr][0]:.3f} after 300 steps, '
          f'{clip_rate:.0%} of the steps clipped')
peak = min(short, key=lambda lr: short[lr][0])
print(f'peak rate {peak:g}; noise scale after its 300 steps: '
      f'{d2l.noise_scale(short[peak][1], sample_lm, b_small=8, b_big=256):.0f}')
```

Finally, we execute the full $3{,}000$-step run across two seeds comparing our configured schedule (`warmup_cosine(peak, 60, 3000)`) and its weight EMA against a constant-rate baseline at `peak`:

<a id="practice-a-worked-configuration-5" name="practice-a-worked-configuration-5"></a>

```python
num_steps = 3000
val_loss = lambda model: math.log(d2l.lm_perplexity(model, data.val_dataloader()))
print(f'{"validation loss":<16}{"configured":>11}{"its EMA":>9}'
      f'{"clipped":>9}{"baseline":>10}{"gap":>7}')
results = []
for seed in [new_seed() for _ in range(2)]:
    _, model, ema, clip_rate = train(
        seed, warmup_cosine(peak, num_steps // 50, num_steps), num_steps)
    _, baseline, _, _ = train(seed, lambda t: peak, num_steps)
    results.append((val_loss(model), val_loss(baseline)))
    print(f'{"seed " + str(len(results)):<16}{results[-1][0]:11.3f}'
          f'{val_loss(ema):9.3f}{clip_rate:9.1%}{results[-1][1]:10.3f}'
          f'{results[-1][1] - results[-1][0]:7.3f}')
(c1, b1), (c2, b2) = results
print(f'spread between the seeds: configured {abs(c1 - c2):.3f}, '
      f'baseline {abs(b1 - b2):.3f}')
```

### Summary <a id="summary-10" name="summary-10"></a>

**Global-norm gradient clipping** ($\mathbf{g} \leftarrow \min(1, \theta/\|\mathbf{g}\|_2)\mathbf{g}$) acts as a **guard** when it fires on a small fraction ($<5\%$) of early or anomalous steps, preventing initial blow-up under SGD and protecting AdamW's second-moment buffer $\mathbf{v}_t$ from gradient spikes, whereas continuous firing signals that $\eta$ is too large and clipping has become a **brake**. **Exponential moving averaging (EMA)** of model weights ($\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$) smooths out stationary noise-ball fluctuations without modifying the live trajectory, matching the accuracy of a full cosine decay on constant-rate runs. Reliable large-scale training combines hardware-saturated batch sizes positioned near $b_{\text{noise}}$, AdamW with $(\beta_1, \beta_2) = (0.9, 0.95)$ and decoupled weight decay $\lambda = 0.1$ restricted to 2D weight matrices, global-norm clipping at $\theta = 1.0$, short-horizon peak-LR calibration, and linear warmup followed by cosine or WSD cooldown.

### Exercises <a id="exercises-10" name="exercises-10"></a>

1. <a id="ex_practice-clipping-regimes" name="ex_practice-clipping-regimes"></a>[code] **Clipping regimes: guard vs. brake.** Sweep $\theta \in \{0.01, 0.1, 0.5, 1.0, 4.0, \infty\}$ at $\eta = 1.0$ with `run` on `TinyLM`, recording the final loss and clipping fraction, and compare clipping against replacing clipping with a $20$-step or $100$-step linear warmup.

1. <a id="ex_practice-logit-drift" name="ex_practice-logit-drift"></a>**Softmax logit drift and PaLM's $z$-loss.** For output logits $\mathbf{o} \in \mathbb{R}^V$ and partition function $Z = \sum_{j=1}^V e^{o_j}$, show that the cross-entropy gradient has zero sum ($\mathbf{1}^\top \nabla_{\mathbf{o}}\ell_{\text{CE}} = 0$) whereas adding the auxiliary penalty $10^{-4}\log^2 Z$ (Chowdhery, 2022) introduces a restoring gradient $2 \times 10^{-4}(\log Z)\,\mathbf{p}$ that pulls $\log Z$ toward $0$ without altering the uniform-shift invariance of $\mathbf{p} = \operatorname{softmax}(\mathbf{o})$.

1. <a id="ex_practice-averaging-window" name="ex_practice-averaging-window"></a>[code] **Weight EMA window and start time.** Sweep the EMA decay $\alpha \in \{0.9, 0.99, 0.999, 0.9999\}$ and start epoch `start` $\in \{0, 5, 10\}$ on `train_fashion` at constant $\eta = 0.3$, relating the accuracy trajectories to the effective window $1/(1-\alpha)$ in epochs.

1. <a id="ex_practice-worked-configuration" name="ex_practice-worked-configuration"></a>[code] **Ablating the worked configuration.** ● On the $4$-block width-$256$ `TinyLM` of `train`, run two-seed ablations testing: (a) WSD late linear decay vs. cosine decay, (b) removing warmup or removing gradient clipping, (c) shifting the peak rate to $10^{-3}$ or $10^{-2}$, and (d) evaluating the weight EMA of the constant-rate baseline at $\alpha \in \{0.995, 0.999\}$.

[Discussions](https://d2l.discourse.group/t/36767)

## Further Reading <a id="sec_optimization-further-reading" name="sec_optimization-further-reading"></a>

This section collects foundational textbooks, survey papers, and recent research extending the methods of this chapter. Mathematical proofs of the convergence rates cited in the text are given in [Chapter 35](32_chapter_mdl-optimization.md#chap_mdl-optimization) (with additional theory references in [Further Reading](32_chapter_mdl-optimization.md#sec_mdl-optimization-further-reading)), automated hyperparameter optimization is covered in [Hyperparameter Optimization](40_chapter_hyperparameter-optimization.md#chap_hyperopt), and distributed multi-device training systems are covered in [Chapter 13](19_chapter_computational-performance.md#chap_performance).

### Foundational Textbooks, Surveys, and Playbooks <a id="foundational-textbooks-surveys-and-playbooks" name="foundational-textbooks-surveys-and-playbooks"></a>

* **Convex and Numerical Optimization:** Boyd & Vandenberghe (2004) (*[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)*) is the standard reference for conditioning, gradient descent, Newton's method ([Section 9.1](#sec_gd)), and steepest descent under general norms ([Section 9.6](#sec_muon)). Nocedal & Wright (2006) (*Numerical Optimization*) provides a comprehensive treatment of Newton, quasi-Newton, line-search, and trust-region methods.
* **Stochastic Optimization:** Bottou et al. (2018) (*[Optimization Methods for Large-Scale Machine Learning](https://arxiv.org/abs/1606.04838)*) surveys stochastic gradient noise balls, step-size decay ([Section 9.2](#sec_sgd)), and variance reduction.
* **Interactive Guides and Practitioner Playbooks:** Gabriel Goh's *[Why Momentum Really Works](https://distill.pub/2017/momentum/)* (Distill, 2017) provides interactive visualizations of critical damping and the $\sqrt{\kappa}$ acceleration law ([Section 9.4](#sec_momentum)); Jeremy Bernstein's *[Deriving Muon](https://jeremybernste.in/writing/deriving-muon)* and Bernstein & Newhouse (2024) unify steepest descent across norm balls ([Section 9.6](#sec_muon)); EleutherAI's *[Practitioner's Guide to Maximal Update Parameterization](https://blog.eleuther.ai/mutransfer/)* details $\mu\text{P}$ coordinate checks ([Section 9.9](#sec_scaling)); and Google Research's *[Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)* (Godbole et al., 2023) formalizes the distinction between scientific, nuisance, and fixed hyperparameters used throughout [Section 9.3](#sec_test_models) and [Section 9.10](#sec_practice).

### The Loss Surface <a id="the-loss-surface" name="the-loss-surface"></a>

#### Visualizing High-Dimensional Loss Landscapes and Mode Connectivity <a id="subsec_optimization-fr-connected-minima" name="subsec_optimization-fr-connected-minima"></a>

Low-dimensional cross-sections of neural network loss surfaces can be misleading unless perturbation directions are normalized filter-by-filter to remove positive-homogeneity scale invariances ($c\,\mathbf{W}_1$ and $c^{-1}\mathbf{W}_2$ compute the same ReLU network). Using filter-normalized slices, Li et al. (2018) showed that residual connections ([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)) transform jagged, non-convex surfaces into smooth basins.

While linear interpolation between two independently trained networks crosses a high-loss barrier, Garipov et al. (2018) and Draxler et al. (2018) discovered **mode connectivity**: simple piecewise-linear curves with a single bend connect independent minima along paths of uniformly low training and test loss. Entezari et al. (2022) and Ainsworth et al. (2023) demonstrated that after aligning hidden units via permutation symmetry ([Section 9.1](#sec_gd)), the linear barrier between wide networks nearly vanishes.

#### Flat Minima and Sharpness-Aware Minimization (SAM) <a id="subsec_optimization-fr-flat-minima" name="subsec_optimization-fr-flat-minima"></a>

Motivated by the hypothesis that flatter minima generalize better, **Sharpness-Aware Minimization (SAM)** (Foret et al., 2021) minimizes the worst-case loss inside an $\ell_2$ ball around the current weights by taking a gradient-ascent perturbation step before evaluating the descent gradient (at $2\times$ the gradient cost per update). Note, however, that raw Hessian sharpness is not invariant to layerwise reparametrization (Dinh et al., 2017).

### Classical Second-Order and Variance-Reduced Methods <a id="classical-second-order-and-variance-reduced-methods" name="classical-second-order-and-variance-reduced-methods"></a>

#### Quasi-Newton, Line Search, and Trust-Region Methods <a id="subsec_optimization-fr-quasi-newton" name="subsec_optimization-fr-quasi-newton"></a>

**Quasi-Newton methods** approximate the inverse Hessian $\mathbf{H}^{-1}$ from successive secant pairs $(\mathbf{x}_{t+1} - \mathbf{x}_t, \mathbf{g}_{t+1} - \mathbf{g}_t)$ using only first-order gradients. Limited-memory BFGS (**L-BFGS**, Liu & Nocedal (1989)) stores the $m$ most recent pairs in $O(md)$ memory and is the method of choice for deterministic smooth problems ([BFGS](32_chapter_mdl-optimization.md#subsec_mdl-quasi-newton)), though it is sensitive to minibatch gradient differences. **Line search** (choosing $\eta_t$ dynamically via Armijo sufficient-decrease checks) and **trust-region methods** ([Trust Regions](32_chapter_mdl-optimization.md#subsec_mdl-trust-region); see Kovalev (2025) for a trust-region analysis of Muon) similarly excel in deterministic optimization.

#### Hessian-Free and Saddle-Free Newton Methods <a id="subsec_optimization-fr-hessian-free" name="subsec_optimization-fr-hessian-free"></a>

To apply second-order methods to deep networks without forming the $d \times d$ Hessian, **Hessian-free optimization** (Martens, 2010) solves $\mathbf{H}\mathbf{d} = -\mathbf{g}$ approximately via conjugate gradients using Hessian–vector products ([Hessian--Vector Products](31_chapter_mdl-calculus.md#subsec_mdl-hvp)) on the positive-semidefinite Gauss–Newton matrix, while **Saddle-Free Newton** (Dauphin et al., 2014) preconditions via $|\mathbf{H}|^{-1}$ on a low-dimensional Krylov subspace so that negative-curvature directions repel rather than attract iterates.

#### Stochastic Convergence Rates and Variance Reduction <a id="stochastic-convergence-rates-and-variance-reduction" name="stochastic-convergence-rates-and-variance-reduction"></a>

For general convex objectives, minibatch SGD achieves the minimax-optimal $O(1/\sqrt{T})$ rate (Nemirovski & Yudin, 1983) ([Rates for a Fixed Budget](32_chapter_mdl-optimization.md#subsec_mdl-fixed-budget-rates)), while on non-convex smooth objectives it guarantees $\min_{t \le T} \mathbb{E}[\|\nabla f(\mathbf{x}_t)\|^2] = O(1/\sqrt{T})$ (Ghadimi & Lan, 2013) ([Random Iterates on Nonconvex Losses](32_chapter_mdl-optimization.md#subsec_mdl-nonconvex-sgd)). Polyak–Ruppert iterate averaging (Polyak & Juditsky, 1992) achieves optimal asymptotic covariance ([Weight Averaging (EMA)](#subsec_practice-weight-averaging)). On finite datasets, **SVRG** (Johnson & Zhang, 2013) ([Variance Reduction](32_chapter_mdl-optimization.md#sec_mdl-variance-reduction)) eliminates the stationary noise ball via periodic full-dataset control variates, though data augmentation and rapidly shifting features limit its effectiveness in deep learning.

### Matrix and Structural Optimizers <a id="matrix-and-structural-optimizers" name="matrix-and-structural-optimizers"></a>

* **Natural Gradient, K-FAC, and SOAP:** The **natural gradient** (Amari, 1998) preconditions updates by the inverse Fisher information matrix to measure step length in output-distribution space. **K-FAC** (Martens & Grosse, 2015) approximates layerwise Fisher blocks as Kronecker products of input covariances and output-gradient covariances ([Structured Preconditioners](32_chapter_mdl-optimization.md#subsec_mdl-preconditioning-ladder)), while **SOAP** (Vyas et al., 2024) runs Adam in the eigenbasis of Shampoo's left and right preconditioners (Gupta et al., 2018).
* **Understanding and Scaling Muon:** Wang et al. (2025) trace Muon's speedup over AdamW to associative-memory projections (attention value/output and MLP matrices) on tail features, mirroring Adam's advantage over SGD on rare tokens (Kunstner et al., 2023; Kunstner et al., 2024), while Shah et al. (2025) find that Muon remains data-efficient at larger batch sizes than AdamW. **Scion** (Pethick et al., 2025) extends operator-norm steepest descent to every layer (including embeddings and readout heads) without falling back to AdamW.
* **Efficient and Distributed Orthogonalization:** **Polar Express** (Amsel et al., 2026) and Cesista et al. (2025) optimize per-step Newton–Schulz polynomial coefficients ([Figure: Newton–Schulz polynomials acting on singular values](#fig_opt_ns_maps)), Kim & Oh (2026) analyze convergence under inexact $q$-step orthogonalization, and **Dion** (Ahn et al., 2025) orthogonalizes low-rank momentum approximations to reduce cross-device communication in sharded training.

### Schedules, Averaging, and Large-Scale Benchmarks <a id="schedules-averaging-and-large-scale-benchmarks" name="schedules-averaging-and-large-scale-benchmarks"></a>

* **Warm Restarts, Schedule-Free Optimization, and Model Soups:** Cosine annealing was originally introduced with periodic warm restarts (**SGDR**, Loshchilov & Hutter (2016)), enabling **snapshot ensembles** (Huang et al., 2017) that average predictions across cycles, whereas **model soups** (Wortsman et al., 2022) average the weights of models fine-tuned from a shared initialization. **Schedule-Free SGD and AdamW** (Defazio et al., 2024) eliminate predetermined horizon schedules $T$ by evaluating gradients at an interpolation between the live iterate and the running iterate average.
* **Batch-Size Ramps and Scaling Laws:** Malladi et al. (2022) derive full SDE scaling rules for Adam moments $(\beta_1, \beta_2, \epsilon)$ as batch size grows; Zhang et al. (2024) and Merrill et al. (2025) show that the critical batch size grows primarily with tokens processed rather than model size; and Dey et al. (2023), Bi et al. (2024), and Meta (2025) document hyperparameter transfer across scales in production language models.
* **Optimizer Benchmarks and Protocols:** Apparent gains from new optimizers (such as LARS/LAMB (You et al., 2017) or NorMuon (Li et al., 2026)) often shrink or vanish once baseline nuisance hyperparameters are tuned with equal effort (Nado et al., 2021; Schmidt et al., 2021; Wen et al., 2025). Standardized benchmarks such as **AlgoPerf** (Dahl et al., 2023; Kasimbeg et al., 2025), language-model benchmarking suites (Semenov et al., 2025), and the **NanoGPT speedrun** optimization track (Jordan, 2024; Jordan, 2026) enforce explicit tuning budgets and statistical significance thresholds. Finally, the public **OPT-175B training logbook** (Zhang, 2022) provides an unfiltered day-by-day record of mid-run loss spikes, checkpoint rewinds, and hardware recovery at scale.

[Discussions](https://d2l.discourse.group/t/36851)
