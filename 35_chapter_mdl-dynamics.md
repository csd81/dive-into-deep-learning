# Dynamics: Differential Equations and Generative Flows <a id="chap_mdl-dynamics" name="chap_mdl-dynamics"></a>

## Table of Contents

- [Notation](#notation)
- [Ordinary Differential Equations](#sec_mdl-odes-solvers)
  - [Vector Fields and Flows](#sec_mdl-vector-fields-trajectories)
    - [Decay, Rotation, and the Spiral](#decay-rotation-and-the-spiral)
    - [The Initial-Value Problem](#the-initial-value-problem)
    - [Existence and Uniqueness](#sec_mdl-ode-existence-uniqueness)
    - [The Flow Map](#subsec_mdl-ode-flow-map)
  - [Linear ODEs and Stability](#sec_mdl-linear-odes-stability)
    - [The Matrix Exponential](#the-matrix-exponential)
    - [Stability from Eigenvalues](#stability-from-eigenvalues)
    - [Linear Systems with an Input](#subsec_mdl-ode-driven-linear)
    - [Transient Growth](#subsec_mdl-ode-transient-growth)
    - [Linearization at Fixed Points](#subsec_mdl-ode-linearization)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Numerical Solvers](#sec_mdl-euler-runge-kutta)
  - [Forward Euler](#forward-euler)
  - [Runge--Kutta Methods](#runge-kutta-methods)
    - [Midpoint, Heun and RK4](#midpoint-heun-and-rk4)
    - [The Stability Function](#the-stability-function)
    - [Order at Equal Cost](#order-at-equal-cost)
  - [Stiffness and Implicit Methods](#sec_mdl-stiffness-implicit)
    - [Backward Euler](#backward-euler)
    - [Stability Regions](#stability-regions)
  - [Gradient Descent as a Solver](#sec_mdl-gd-as-solver)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Neural ODEs, Adjoints, and Continuous Flows](#sec_mdl-neural-odes-cnf)
  - [Neural ODEs](#sec_mdl-neural-odes)
    - [From Residual Blocks to a Continuous Model](#from-residual-blocks-to-a-continuous-model)
    - [Order Preservation on the Line](#subsec_mdl-flow-order)
    - [Training Through the Solver](#training-through-the-solver)
  - [The Adjoint Method](#sec_mdl-adjoint-method)
    - [The Scalar Case](#the-scalar-case)
    - [The Adjoint Equations](#the-adjoint-equations)
    - [Backpropagation as the Discrete Adjoint](#backpropagation-as-the-discrete-adjoint)
    - [Memory and Drift](#memory-and-drift)
  - [Continuous Normalizing Flows](#sec_mdl-continuous-normalizing-flows)
    - [Density Along a Flow](#density-along-a-flow)
    - [The Instantaneous Change of Variables](#the-instantaneous-change-of-variables)
    - [Checking the Trace Integral](#checking-the-trace-integral)
    - [The Hutchinson Trace Estimator](#the-hutchinson-trace-estimator)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Stochastic Differential Equations](#sec_mdl-sdes)
  - [Brownian Motion](#brownian-motion)
    - [Noise as a Forward Process](#sec_mdl-why-randomness)
    - [From Random Walks to the Wiener Process](#sec_mdl-wiener-process)
    - [Simulation of Brownian Paths](#simulation-of-brownian-paths)
  - [Itô Calculus](#ito-calculus)
    - [Quadratic Variation](#sec_mdl-quadratic-variation)
    - [The Itô Integral](#sec_mdl-ito-integral)
    - [Drift, Diffusion, and Solutions](#sec_mdl-sde-definition)
    - [Itô's Lemma](#sec_mdl-ito-lemma)
  - [The Ornstein--Uhlenbeck Process](#sec_mdl-ornstein-uhlenbeck)
    - [The Transition Kernel](#the-transition-kernel)
    - [The Stationary Distribution](#the-stationary-distribution)
    - [The Variance-Preserving Normalization](#the-variance-preserving-normalization)
  - [Simulation](#simulation)
    - [The Euler--Maruyama Scheme](#sec_mdl-euler-maruyama)
    - [Strong and Weak Convergence](#sec_mdl-sde-strong-weak)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [The Fokker--Planck Equation and Probability Flow](#sec_mdl-fokker-planck-probability-flow)
  - [From Paths to Densities](#sec_mdl-paths-to-densities)
    - [Paths and Marginals](#paths-and-marginals)
    - [Simulated Marginals](#simulated-marginals)
  - [The Fokker--Planck Equation](#sec_mdl-fokker-planck)
    - [Divergence, Laplacian, and Integration by Parts](#sec_mdl-dyn-vector-calculus)
    - [From Itô's Lemma to the PDE](#from-ito-s-lemma-to-the-pde)
    - [The Heat Equation and the Two Terms](#the-heat-equation-and-the-two-terms)
    - [Gaussian Solutions of the OU Equation](#gaussian-solutions-of-the-ou-equation)
    - [Linearity and Mixtures](#linearity-and-mixtures)
  - [The Score Function](#sec_mdl-score-function)
    - [Definition and Geometry](#definition-and-geometry)
    - [The Score of a Gaussian Mixture](#the-score-of-a-gaussian-mixture)
  - [The Continuity Equation and the Probability-Flow ODE](#sec_mdl-continuity-equation)
    - [Conservation of Probability](#conservation-of-probability)
    - [Diffusion as Transport](#diffusion-as-transport)
    - [The Probability-Flow ODE](#sec_mdl-probability-flow-ode)
    - [SDE and ODE Marginals Compared](#sde-and-ode-marginals-compared)
  - [Time Reversal](#sec_mdl-time-reversal)
    - [Bayes' Rule on an Infinitesimal Step](#bayes-rule-on-an-infinitesimal-step)
    - [The Reverse-Time SDE](#the-reverse-time-sde)
    - [Reverse-Time Sampling](#reverse-time-sampling)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Score Matching and Diffusion Models](#sec_mdl-score-matching-diffusion-flow)
  - [Learning the Score](#sec_mdl-score-matching)
    - [A Normalizer-Free Objective](#a-normalizer-free-objective)
    - [Denoising Score Matching](#sec_mdl-denoising-score-matching)
    - [A Least-Squares Score in One Dimension](#a-least-squares-score-in-one-dimension)
  - [Sampling with a Score](#sec_mdl-langevin-sampling)
    - [Langevin Dynamics](#langevin-dynamics)
    - [Limits of a Single Noise Level](#limits-of-a-single-noise-level)
  - [Scores Across Noise Levels](#sec_mdl-score-based-generative-modeling)
    - [Forward Processes and the Noise-Conditional Loss](#forward-processes-and-the-noise-conditional-loss)
    - [DDPM and the Variance-Preserving SDE](#sec_mdl-ddpm-discretized-sde)
  - [Deterministic Sampling and Guidance](#sec_mdl-ddim-guidance)
    - [Denoising Diffusion Implicit Models](#denoising-diffusion-implicit-models)
    - [DDIM on Fitted Scores](#ddim-on-fitted-scores)
    - [Guidance with Bayes' Rule](#guidance-with-bayes-rule)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Flow Matching and Optimal Transport](#sec_mdl-flow-matching-transport)
  - [Flow Matching](#sec_mdl-flow-matching)
    - [Probability Paths and Velocity Fields](#probability-paths-and-velocity-fields)
    - [The Conditional Flow Matching Theorem](#the-conditional-flow-matching-theorem)
    - [Score, Noise, and Velocity](#sec_mdl-score-velocity-dictionary)
    - [Example: Two Points in One Dimension](#subsec_mdl-fm-two-point)
  - [Rectified Flow](#sec_mdl-rectified-flow)
    - [Straight Paths and Their Crossings](#straight-paths-and-their-crossings)
    - [Example: Two Moons](#example-two-moons)
    - [Reflow](#subsec_mdl-reflow)
  - [Optimal Transport and Straightness](#sec_mdl-ot-connection)
    - [Couplings and the Wasserstein Distance](#couplings-and-the-wasserstein-distance)
    - [The Benamou–Brenier Theorem](#the-benamoubrenier-theorem)
  - [Sampling with a Learned Field](#sec_mdl-sampling-learned-dynamics)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Further Reading](#sec_mdl-dynamics-further-reading)
  - [Solvers](#solvers)
    - [Exponential Integrators](#exponential-integrators)
    - [Geometric Integration and Leapfrog](#geometric-integration-and-leapfrog)
  - [Continuous-Time Models](#continuous-time-models)
    - [Flows with Cheap Determinants](#flows-with-cheap-determinants)
    - [Reversible Solvers and Regularized Flows](#reversible-solvers-and-regularized-flows)
    - [Latent and Controlled Differential Equations](#latent-and-controlled-differential-equations)
    - [Transformers as Interacting Particles](#transformers-as-interacting-particles)
  - [Noise](#noise)
    - [Wasserstein Gradient Flows](#wasserstein-gradient-flows)
    - [Physical Noise and the Wong--Zakai Theorem](#physical-noise-and-the-wong-zakai-theorem)
    - [Stochastic Gradient Descent as an SDE](#stochastic-gradient-descent-as-an-sde)
    - [Neural SDEs](#neural-sdes)
  - [Learned Generators](#learned-generators)
    - [Sliced Score Matching](#sliced-score-matching)
    - [Score Error and Sampling Error](#score-error-and-sampling-error)
    - [Schrödinger Bridges and Entropic Transport](#schrodinger-bridges-and-entropic-transport)
    - [Straight Couplings and Optimal Couplings](#straight-couplings-and-optimal-couplings)
  - [General Dynamics and Generative Flow Resources](#general-dynamics-and-generative-flow-resources)

A residual network adds a small update to its input at every layer, gradient descent nudges weights downhill step by step, and a diffusion model turns noise into an image along a learned vector field. All three discretize differential equations—rules specifying how fast a state changes. Two practical questions follow immediately: how few steps can a sampler take, and how can we learn the velocity or score direction from example images alone?

Adding noise gradually to training images answers the second question from the reverse end. Although each noisy particle wanders unpredictably, the density of the whole cloud evolves deterministically, and reversing that evolution turns Gaussian noise back into data. Earlier chapters stop short of this machinery: backpropagation differentiates a fixed computation graph rather than an ODE solution, static probability does not track moving densities, and Brownian increments of order $\sqrt{\Delta t}$ break the ordinary chain rule.

The chapter unfolds in three stages. First, deterministic ODEs move single states exactly and numerically: the fastest decaying mode caps the step size of gradient descent and every explicit Runge–Kutta solver ([Section 38.2](#sec_mdl-euler-runge-kutta)), while straighter transport paths enable few-step generation ([Rectified Flow](#sec_mdl-rectified-flow)). Along the way, driven linear ODEs yield the recurrence of state space models ([Linear Systems with an Input](#subsec_mdl-ode-driven-linear), [Section 12.4](18_chapter_recurrent-modern.md#sec_ssm)), and deep residual networks ([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)) pass to neural ODEs and continuous normalizing flows ([Section 38.3](#sec_mdl-neural-odes-cnf)). Second, stochastic calculus repairs the chain rule ([Section 38.4](#sec_mdl-sdes)) and tracks cloud densities through the Fokker–Planck equation, showing that time reversal requires only the *score* $\nabla \log p_t$ ([Section 38.5](#sec_mdl-fokker-planck-probability-flow)). Third, least-squares regression on noisy or interpolated pairs learns the score or marginal velocity directly without ground-truth field labels ([Section 38.6](#sec_mdl-score-matching-diffusion-flow), [Section 38.7](#sec_mdl-flow-matching-transport)).

Readers headed straight for [Chapter 17](23_chapter_diffusion-models.md#chap_diffusion) may skip the continuous adjoint method ([The Adjoint Method](#sec_mdl-adjoint-method)) and optimal transport ([Optimal Transport and Straightness](#sec_mdl-ot-connection)) on a first pass. Most experiments here test samplers on closed-form vector fields so discretization errors can be isolated cleanly. We assume eigendecompositions ([Section 33.3](30_chapter_mdl-linear-algebra.md#sec_mdl-eigendecompositions)), Jacobians ([The Jacobian](31_chapter_mdl-calculus.md#subsec_mdl-jacobian)), and Gaussian conditioning, without measure theory.

## Notation <a id="notation" name="notation"></a>

[Table: Notation for the dynamics chapter](#tab_mdl-dyn-notation) lists the symbols that recur from one section
to the next. Each section restates the ones it needs and defines the letters
it uses only once. Where a letter in the table carries two meanings, its row
says where each one holds.

Notation for the dynamics chapter.

<a id="tab_mdl-dyn-notation" name="tab_mdl-dyn-notation"></a>

| Symbol | Meaning | First used in |
|----------|----------------|------|
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | state, its time derivative | [Section 38.1](#sec_mdl-odes-solvers) |
| $\mathbf x_0$ | state at $t=0$: the start of a trajectory; for a noising process, a data point | [Section 38.1](#sec_mdl-odes-solvers) |
| $\mathbf f(\mathbf x,t)$ | vector field of an ODE; drift of an SDE | [Section 38.1](#sec_mdl-odes-solvers); [Section 38.4](#sec_mdl-sdes) |
| $\Phi_t$; $\Phi_{s\to t}$ | flow map, $\Phi_t(\mathbf x_0)=\mathbf x(t)$; the map from the state at time $s$ to the state at time $t$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $L$ | Lipschitz constant of $\mathbf f$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $T$ | final time (horizon) | [Section 38.1](#sec_mdl-odes-solvers) |
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | matrix of a linear field $\dot{\mathbf x}=\mathbf A\mathbf x$; its eigenvalues; matrix of eigenvectors, diagonal matrix of eigenvalues | [Section 38.1](#sec_mdl-odes-solvers) |
| $\lambda$ | an eigenvalue of $\mathbf A$ or of a Jacobian; for the reverse-time samplers, the multiple $\lambda g$ of the noise amplitude that they inject | [Section 38.1](#sec_mdl-odes-solvers); [Section 38.5](#sec_mdl-fokker-planck-probability-flow) |
| $\mathbf K$ | matrix $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ of the rotation $\dot{\mathbf x}=\mathbf K\mathbf x$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $\mathbf J$ | Jacobian of $\mathbf f$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $\mathbf x^\star$ | fixed point of a field, $\mathbf f(\mathbf x^\star)=\mathbf 0$; for a gradient flow, a critical point of the loss | [Section 38.1](#sec_mdl-odes-solvers) |
| $\mathbf u(t)$, $\mathbf B$ | an input and its matrix, in $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $h$, $t_n=nh$, $\mathbf x_n$ | step size (written $\Delta t$ in [Section 38.4](#sec_mdl-sdes) and [Section 38.5](#sec_mdl-fokker-planck-probability-flow)), time grid, state at $t_n$ (exact, or a solver's iterate) | [Section 38.1](#sec_mdl-odes-solvers); [Section 38.2](#sec_mdl-euler-runge-kutta) |
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | exact step with the input held over $h$, $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $R(z)$, $z=h\lambda$ | stability function of a solver | [Section 38.2](#sec_mdl-euler-runge-kutta) |
| $\varepsilon_n$ | global error $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | [Section 38.2](#sec_mdl-euler-runge-kutta) |
| $\mathcal L$, $\eta$, $\mathbf H$ | loss, learning rate, Hessian | [Section 38.1](#sec_mdl-odes-solvers); [Section 38.2](#sec_mdl-euler-runge-kutta) |
| $N$ | number of steps to the final time: solver steps $n=1,\ldots,N$ with $Nh=T$ (the first two sections write $n$ for this number as well); in [Section 38.6](#sec_mdl-score-matching-diffusion-flow) also the noise levels $t=1,\ldots,N$ of DDPM | [Section 38.3](#sec_mdl-neural-odes-cnf) |
| $\boldsymbol\theta$ | network parameters | [Section 38.3](#sec_mdl-neural-odes-cnf) |
| $\mathbf a(t)$ | adjoint state | [Section 38.3](#sec_mdl-neural-odes-cnf) |
| $p_t$ | density of the state at time $t$ | [Section 38.3](#sec_mdl-neural-odes-cnf) |
| $\boldsymbol\epsilon$ | in [Section 38.3](#sec_mdl-neural-odes-cnf), the random probe of the trace estimator; from [Section 38.4](#sec_mdl-sdes) on, standard Gaussian noise, as in $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$, which [Section 38.7](#sec_mdl-flow-matching-transport) also writes $\mathbf x_1$, the noise endpoint | [Section 38.3](#sec_mdl-neural-odes-cnf); [Section 38.4](#sec_mdl-sdes) |
| $\mathbf X_t$ ($X_t$ in one dimension) | state of a stochastic process at time $t$, a random variable; $\mathbf x$ is a value it takes | [Section 38.4](#sec_mdl-sdes) |
| $\mathbf W_t$ | Brownian motion | [Section 38.4](#sec_mdl-sdes) |
| $g$, $g(t)$; $\mathbf G$ | noise amplitude of an SDE (its diffusion coefficient), constant or varying in time; noise matrix | [Section 38.4](#sec_mdl-sdes) |
| $\theta$ | rate of the OU process $dX=-\theta X\,dt+g\,dW$; in the scalar example of [Section 38.3](#sec_mdl-neural-odes-cnf), the parameter of $\dot x=\theta x$ | [Section 38.3](#sec_mdl-neural-odes-cnf); [Section 38.4](#sec_mdl-sdes) |
| $\alpha_t$, $\sigma_t$ | mean factor and standard deviation of $\mathbf X_t$ given $\mathbf X_0$; $\sigma_t$ is the noise level | [Section 38.4](#sec_mdl-sdes) |
| $\phi$ | a smooth function of the state: the function in Itô's lemma and the test function behind the Fokker--Planck equation (elsewhere an angle) | [Section 38.4](#sec_mdl-sdes) |
| $\psi$ | a smooth scalar field, in the vector-calculus preliminaries | [Section 38.5](#sec_mdl-fokker-planck-probability-flow) |
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | score; learned score | [Section 38.5](#sec_mdl-fokker-planck-probability-flow); [Section 38.6](#sec_mdl-score-matching-diffusion-flow) |
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | velocity that transports $p_t$ (the probability-flow velocity), unrelated to the input $\mathbf u(t)$; learned velocity | [Section 38.5](#sec_mdl-fokker-planck-probability-flow); [Section 38.7](#sec_mdl-flow-matching-transport) |
| $\mathbf j$ | probability current | [Section 38.5](#sec_mdl-fokker-planck-probability-flow) |
| $\bar t=T-t$ | reversed clock | [Section 38.5](#sec_mdl-fokker-planck-probability-flow) |
| $w_k$, $r_k(\mathbf x)$, $v_k$ | mixture weights, responsibilities, component variances | [Section 38.5](#sec_mdl-fokker-planck-probability-flow) |
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | rate of the variance-preserving SDE; noise schedule of DDPM, about $\beta(t)$ times the step (written $\beta_k$ in [Section 38.4](#sec_mdl-sdes)), and its running product $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$, which is our $\alpha_t^2$ | [Section 38.4](#sec_mdl-sdes); [Section 38.6](#sec_mdl-score-matching-diffusion-flow) |
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | DDIM coordinates: the rescaled point $\mathbf x_t/\sqrt{\bar\alpha_t}$ and its ratio of noise to signal $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | [Section 38.6](#sec_mdl-score-matching-diffusion-flow) |
| $w(t)$; $\gamma$ | weight of noise level $t$ in the loss; guidance scale | [Section 38.6](#sec_mdl-score-matching-diffusion-flow) |
| $\pi$ | coupling: a joint law of pairs of data and noise, also called a pairing | [Section 38.7](#sec_mdl-flow-matching-transport) |
| $\mathrm i$, $\mathbf I$ | imaginary unit (upright), identity matrix | throughout |

## Ordinary Differential Equations <a id="sec_mdl-odes-solvers" name="sec_mdl-odes-solvers"></a>

A gradient step, a residual block and one step of a diffusion sampler have
something in common, as the chapter introduction claimed: each is a short
move along an arrow that says how fast a state changes. The next section
asks how good such steps are. This one asks what they are steps *of*.
Suppose a velocity is prescribed at every point, as the wind is on a weather
map, and a balloon is released into it. Is its path determined? Could two
balloons released at the same spot part company? Can we tell where the
balloon was an hour ago? And where does it end up?

Newton's laws of 1687 are rules of this kind: they say how the state of a
body changes, not where it will be. That such a rule has exactly one
solution is not automatic. The theorem that secures it, proved by Picard and
Lindelöf in the 1890s, asks that the velocity not change too abruptly from
one point to the next, and we shall meet a harmless-looking rule that fails
the test.

Models need this theorem. When a network supplies the velocity and the
model's output is the place to which the motion carries its input,
uniqueness makes the output a function of the input, and running the motion
backward inverts that function, which a generative flow needs. For a linear
rule we can do more and write the solution down. The eigenvalues of its
matrix say whether the motion decays, grows or turns; the memory of a state
space model ([Section 12.4](18_chapter_recurrent-modern.md#sec_ssm)) and the convergence of a training run are
read from them.

We begin with two motions that can be solved by hand, prove the theorem, and
then solve linear equations completely. Everything later rests on two
results: a velocity rule that changes gently has one trajectory through each
point, and the real parts of the eigenvalues of a linear rule decide whether
its motion decays. The last two subsections, on a decaying system that grows
before it decays and on the pendulum, can be skipped on a first reading.

<a id="odes-solvers-imports" name="odes-solvers-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Vector Fields and Flows <a id="sec_mdl-vector-fields-trajectories" name="sec_mdl-vector-fields-trajectories"></a>

#### Decay, Rotation, and the Spiral <a id="decay-rotation-and-the-spiral" name="decay-rotation-and-the-spiral"></a>

The simplest motion is *decay*. The rule "move toward zero at a speed
proportional to the distance" is the equation $\dot x=-x$, where the dot is
the derivative in time. Its solution from $x(0)=x_0$ is

$$
x(t)=e^{-t}x_0,
$$

as differentiating shows: $\dot x=-e^{-t}x_0=-x$. Each unit of time
multiplies the distance to the origin by $e^{-1}\approx0.37$.

Next comes *rotation*. In the plane, let the velocity be the position
turned by a right angle,

$$
\dot{\mathbf x}=\mathbf K\mathbf x,
\qquad
\mathbf K=\begin{pmatrix}0&-1\\1&0\end{pmatrix},
$$

that is $\dot x_1=-x_2$ and $\dot x_2=x_1$. The velocity is perpendicular to
the position, because $\mathbf x^\top\mathbf K\mathbf x=-x_1x_2+x_2x_1=0$, so
the length of $\mathbf x$ never changes:

$$
\frac{d}{dt}\|\mathbf x\|^2=2\,\mathbf x^\top\dot{\mathbf x}
=2\,\mathbf x^\top\mathbf K\mathbf x=0 .
$$

A point moves on a circle, and since its speed $\|\mathbf K\mathbf x\|$
equals its radius $\|\mathbf x\|$ it turns at one radian per unit of time:
one revolution takes $2\pi$.

Adding half of the decay to the rotation gives the equation that serves as
the running example of this section and the next two,

$$
\dot{\mathbf x}=\mathbf A\mathbf x,
\qquad
\mathbf A=-\tfrac12\mathbf I+\mathbf K
=\begin{pmatrix}-0.5&-1\\1&-0.5\end{pmatrix}.
$$

The rotation part does not change the length and the decay part shrinks it:
$\tfrac{d}{dt}\|\mathbf x\|^2=2\mathbf x^\top\mathbf A\mathbf x
=-\|\mathbf x\|^2$. This is the decay equation again, now for the squared
length, so $\|\mathbf x(t)\|^2=e^{-t}\|\mathbf x_0\|^2$ and
$\|\mathbf x(t)\|=e^{-t/2}\|\mathbf x_0\|$. A point loses length at rate
$\tfrac12$ while it turns at unit speed: it spirals into the origin
([Figure: An ODE as a velocity field](#fig_mdl-dyn-ode-field)). The eigenvalues of $\mathbf A$ are
$-0.5\pm\mathrm i$. Their real part, $-\tfrac12$, gives the decay and their
imaginary part, $\pm1$, the angular speed. This is no accident:
[Linear ODEs and Stability](#sec_mdl-linear-odes-stability) shows that every linear equation of
this kind is a sum of decays, growths and rotations, one for each eigenvalue.

![An ODE as a velocity field. The faint grid arrows are the field $\mathbf{f}(\mathbf{x})=\mathbf{A}\mathbf{x}$ with $\mathbf{A}=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$ and eigenvalues $-0.5\pm\mathrm{i}$. The two coloured curves are trajectories: each follows the local arrow at every instant and spirals into the origin, the one point where the field vanishes (a fixed point).](img/mdl-dyn-ode-field.svg)

<a id="fig_mdl-dyn-ode-field" name="fig_mdl-dyn-ode-field"></a>

#### The Initial-Value Problem <a id="the-initial-value-problem" name="the-initial-value-problem"></a>

Most rules of motion are not linear, so we need a form that covers them all.
The general problem gives a velocity rule and a starting point:

$$
\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t), t),
\qquad \mathbf{x}(0) = \mathbf{x}_0 .
$$

<p align="right">(38.1.1)</p>

<a id="eq_mdl-ode-ivp" name="eq_mdl-ode-ivp"></a>

Here $\mathbf x(t)\in\mathbb R^d$ is the state. The function
$\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ is a **vector field**:
it attaches an arrow to every point at every time. A **trajectory** is a
differentiable path whose tangent at each instant is the arrow at its current
position.

The vector $\mathbf x_0$ is the **initial value**, and [Eq. 38.1.1](#eq_mdl-ode-ivp)
is called an **initial-value problem**. When $\mathbf f$ does not depend on
$t$, the system is **autonomous**: the arrows stay fixed and only the state
moves. Decay, rotation and the spiral are the autonomous fields
$\mathbf f(\mathbf x)=-\mathbf x$, $\mathbf K\mathbf x$ and
$\mathbf A\mathbf x$. A weather map is not autonomous, since the wind
changes while the balloon flies.

Integrating both sides from $0$ to $t$ ([Section 34.6](31_chapter_mdl-calculus.md#sec_mdl-integral_calculus))
gives the equivalent **integral form**

$$
\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds .
$$

<p align="right">(38.1.2)</p>

<a id="eq_mdl-ode-integral-form" name="eq_mdl-ode-integral-form"></a>

The solution is the start plus the accumulated velocity. The unknown path
appears on both sides, so this is still an equation and not a formula, but
the existence proof below works with it.

#### Existence and Uniqueness <a id="sec_mdl-ode-existence-uniqueness" name="sec_mdl-ode-existence-uniqueness"></a>

Does an initial-value problem have a solution, and only one? Not always.
Consider $\dot x=\sqrt{|x|}$ from $x_0=0$. The constant path $x\equiv0$
solves it. So does, for every waiting time $c\ge0$,

$$
x_c(t) =
\begin{cases}
0, & t \le c, \\
(t - c)^2/4, & t > c,
\end{cases}
$$

since $\dot x_c=(t-c)/2=\sqrt{x_c}$ for $t>c$. A particle at rest may leave
at any time. The solutions fan out from the axis, one for each departure
time (panel (a) of [Figure: Two fields that the theorem below does not cover](#fig_mdl-dyn-uniqueness-fan)), and we shall call
this picture the *fan*. A model defined by this field would not assign one
output to its input. The cause is the slope of $\sqrt{|x|}$, which is unbounded at $0$: a
small displacement $x$ produces the much larger velocity $\sqrt{|x|}$.

![Two fields that the theorem below does not cover. (a) Solutions of $\dot{x} = \sqrt{|x|}$ through $x(0) = 0$: the constant solution $x \equiv 0$ and a parabolic solution $x_c(t) = (t-c)^2/4$ for every departure time $c$. The slope of $\sqrt{|x|}$ is unbounded at the origin, so no constant bounds how fast the velocity changes there (the Lipschitz condition of the theorem fails), and the solution is not unique. (b) Solutions of $\dot x = x^2$ from $x_0 = 2$, $1$ and $1/2$ (dots). Here the slope of the field is bounded near every point but not by one constant for all $x$, and each solution, $x_0/(1 - x_0 t)$, exists only up to the time $t = 1/x_0$ (dashed), where it reaches infinity.](img/mdl-dyn-uniqueness-fan.svg)

<a id="fig_mdl-dyn-uniqueness-fan" name="fig_mdl-dyn-uniqueness-fan"></a>

For a well-behaved field a solution can be built by iterating the integral
form [Eq. 38.1.2](#eq_mdl-ode-integral-form): guess a path, read off the velocities
that the field prescribes along it, add them up from the start to obtain a
new path, and repeat. This is **Picard iteration**. For
$\dot x=x$ with $x_0=1$, start from the constant path $\varphi_0\equiv1$ and
set $\varphi_{k+1}(t)=1+\int_0^t\varphi_k(s)\,ds$:

$$
\varphi_1(t) = 1 + t,
\qquad
\varphi_2(t) = 1 + t + \tfrac{t^2}{2},
\qquad
\varphi_3(t) = 1 + t + \tfrac{t^2}{2} + \tfrac{t^3}{6} .
$$

The iterates converge to the solution $e^t$. Here each iteration adds one
Taylor term of $e^t$; for other fields the iterates look different, but they
still converge, provided the field does not change too abruptly from point to
point. The theorem makes "too abruptly" precise.

**Theorem (Picard--Lindelöf).** *Let $\mathbf{f}(\mathbf{x}, t)$ be
continuous in $t$ and globally Lipschitz in $\mathbf{x}$: there is an $L$
with*

$$
\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\|
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}, t.
$$

*Then the initial-value problem [Eq. 38.1.1](#eq_mdl-ode-ivp) has exactly one
solution on $[0, T]$, for every $\mathbf{x}_0$ and every $T>0$*
(Coddington & Levinson, 1955).

This is the theorem that allows a model to be defined by a field. The
constant $L$ bounds how fast the arrows may change from point to point.
Decay has $L=1$, and a linear field $\mathbf A\mathbf x$ has
$L=\|\mathbf A\|$, where the norm of a matrix is, here and in the rest of
the section, its spectral norm: the largest factor by which the matrix
stretches a vector ([Normal Matrices](30_chapter_mdl-linear-algebra.md#subsec_mdl-normal-matrices)). The fan is what
happens when no such $L$ exists near $0$. The proof shows that the Picard
iterates converge, and that they converge to the only solution.

**Proof.** A continuous path $\boldsymbol\varphi$ on $[0,\delta]$ solves the
problem if and only if it is a fixed point of the **Picard operator**

$$
(P\boldsymbol{\varphi})(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\boldsymbol{\varphi}(s), s)\,ds .
$$

In words, $P$ is one round of Picard iteration: it reads the velocities along
a guessed path and adds them up from the start. (A solution satisfies the
integral form; conversely, a continuous fixed point is differentiable by the
fundamental theorem of calculus, with the right derivative and the right
start.)

The step that is not routine pulls the Lipschitz bound through the
integral. For two paths on $[0,\delta]$, write
$d(\boldsymbol\varphi,\boldsymbol\psi)=\max_{t\le\delta}\|\boldsymbol\varphi(t)-\boldsymbol\psi(t)\|$.
Then for $t\le\delta$,

$$
\|(P\boldsymbol{\varphi})(t) - (P\boldsymbol{\psi})(t)\|
\le \int_0^t L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds
\le L\,\delta\; d(\boldsymbol\varphi,\boldsymbol\psi) .
$$

With $\delta=1/(2L)$, every application of $P$ halves the distance between
two candidate paths.

Start from the constant path $\boldsymbol\varphi_0\equiv\mathbf x_0$ and set
$\boldsymbol\varphi_{k+1}=P\boldsymbol\varphi_k$. Consecutive iterates then
differ by at most $2^{-k}d(\boldsymbol\varphi_1,\boldsymbol\varphi_0)$, and
these differences add up like a geometric series. So the iterates converge
in the distance $d$, that is, uniformly on $[0,\delta]$, to a path
$\boldsymbol\varphi$. We take one fact from analysis on trust here: a uniform
limit of continuous paths is continuous. Since
$d(P\boldsymbol\varphi_k,P\boldsymbol\varphi)\le\tfrac12d(\boldsymbol\varphi_k,\boldsymbol\varphi)\to0$,
the paths $P\boldsymbol\varphi_k=\boldsymbol\varphi_{k+1}$ converge to
$P\boldsymbol\varphi$ as well as to $\boldsymbol\varphi$. Hence
$\boldsymbol\varphi=P\boldsymbol\varphi$: the limit is a solution. Two
solutions $\boldsymbol\varphi,\boldsymbol\psi$ would satisfy
$d(\boldsymbol\varphi,\boldsymbol\psi)=d(P\boldsymbol\varphi,P\boldsymbol\psi)\le\tfrac12d(\boldsymbol\varphi,\boldsymbol\psi)$,
so they coincide.

Finally restart at $t=\delta$ from $\boldsymbol\varphi(\delta)$. The step
length $1/(2L)$ does not depend on where the solution is, because $L$ is the
same everywhere, so $\lceil 2LT\rceil$ pieces of this length cover $[0,T]$,
with one solution on each. $\blacksquare$

The theorem asks for a Lipschitz bound and for that bound to hold globally,
and each requirement rules out a different failure. The fan shows what happens
without a Lipschitz bound. Without the global bound, the solution can blow up.
The field $\dot x=x^2$ is smooth, and we can solve it. Since
$\tfrac{d}{dt}(-1/x)=\dot x/x^2=1$, the quantity $-1/x$ grows at unit rate:
$-1/x(t)=t-1/x_0$, and so

$$
x(t) = \frac{x_0}{1 - x_0 t},
$$

which from a start $x_0>0$ reaches infinity at the finite time $t=1/x_0$
(panel (b) of [Figure: Two fields that the theorem below does not cover](#fig_mdl-dyn-uniqueness-fan)). The last step of the
proof shows why the theorem does not cover it. On the interval
$|x|\le\rho$ the field is Lipschitz with $L=2\rho$, since
$|x^2-y^2|=|x+y|\,|x-y|$. The restart length $1/(2L)=1/(4\rho)$ therefore
shrinks as the solution grows, and the restarts can add up to a finite time.
A field that is Lipschitz only on bounded sets guarantees a solution only
for a while.

#### The Flow Map <a id="subsec_mdl-ode-flow-map" name="subsec_mdl-ode-flow-map"></a>

A generative model moves a whole cloud of starting points at once, so we now
fix the field and vary the start. Let us take the simple case first, a field
that does not change in time; the wind returns at the end of the subsection.
For an autonomous, globally Lipschitz field, write

$$
\Phi_t(\mathbf x_0)=\mathbf x(t)
$$

for the state at time $t$ of the one trajectory started at $\mathbf x_0$.
This **flow map** $\Phi_t:\mathbb R^d\to\mathbb R^d$ moves all of space
forward by $t$ along the arrows.

For decay the flow map is $\Phi_t(x)=e^{-t}x$. Flowing for $s$ and then for
$t$ gives $\Phi_t(\Phi_s(x))=e^{-t}e^{-s}x=e^{-(t+s)}x=\Phi_{t+s}(x)$, and
$\Phi_{-t}(x)=e^{t}x$ undoes $\Phi_t$. The same law holds for every
autonomous field:

$$
\Phi_0 = \mathrm{id},
\qquad
\Phi_{t+s} = \Phi_t \circ \Phi_s .
$$

<p align="right">(38.1.3)</p>

<a id="eq_mdl-ode-flow-group" name="eq_mdl-ode-flow-group"></a>

The reason is that the arrows do not change with time: the path
$\tau\mapsto\mathbf x(s+\tau)$ starts at $\Phi_s(\mathbf x_0)$ and follows
the same arrows, so by uniqueness it is the trajectory from that point. The
decay example suggests that the law also holds for negative times. It does,
because running a field backward is the same theorem applied to a second
field.

**Corollary (the flow map is a bijection).** *Let $\mathbf f(\mathbf x)$ be
autonomous and globally Lipschitz. Then $\Phi_t$ exists for every
$t\in\mathbb R$, and each $\Phi_t$ is a bijection of $\mathbb R^d$ with
inverse $\Phi_{-t}$. If instead $\mathbf f(\mathbf x,t)$ depends on time and
satisfies the hypotheses of the theorem, then for every $T>0$ the map that
carries the state at time $0$ to the state at time $T$ is a bijection of
$\mathbb R^d$.*

**Proof.** The field $\mathbf g(\mathbf y)=-\mathbf f(\mathbf y)$ is Lipschitz
with the same $L$. A path $\mathbf x(t)$ solves $\dot{\mathbf x}=\mathbf f$ on
$[-T,0]$ if and only if $\mathbf y(s)=\mathbf x(-s)$ solves
$\dot{\mathbf y}=\mathbf g$ on $[0,T]$, since
$\dot{\mathbf y}(s)=-\dot{\mathbf x}(-s)=-\mathbf f(\mathbf y(s))$. The
theorem applied to $\mathbf g$ gives a unique solution backward in time for
every start, so $\Phi_t$ is defined for all real $t$. The composition law
[Eq. 38.1.3](#eq_mdl-ode-flow-group), whose argument did not use the sign of $s$ or
$t$, then gives
$\Phi_{-t}\circ\Phi_t=\Phi_t\circ\Phi_{-t}=\Phi_0=\mathrm{id}$.

The reversal did not need the arrows to stand still. For a field that
depends on time, play the film backward from time $T$: a path $\mathbf x(t)$
solves $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ on $[0,T]$ if and only if
$\mathbf y(s)=\mathbf x(T-s)$ solves $\dot{\mathbf y}=\mathbf g(\mathbf y,s)$
with $\mathbf g(\mathbf y,s)=-\mathbf f(\mathbf y,T-s)$. This $\mathbf g$ is
again continuous in time and Lipschitz with the same $L$, so by the theorem
exactly one reversed path leaves each point $\mathbf z$. Read forward, it is
the one trajectory that ends at $\mathbf z$ at time $T$: every end state
comes from exactly one start. $\blacksquare$

A field that changes in time loses the law [Eq. 38.1.3](#eq_mdl-ode-flow-group)
in this form only. An hour of wind from noon and an hour from midnight are
different maps, so the map depends on the starting time as well as on the
duration. Write $\Phi_{s\to t}(\mathbf x)$ for the state at time $t$ of the
trajectory that is at $\mathbf x$ at time $s$. Travelling from $s$ to $r$ and
on from $r$ to $t$ is travelling from $s$ to $t$, by the same uniqueness
argument as before:

$$
\Phi_{s\to s} = \mathrm{id},
\qquad
\Phi_{r\to t}\circ\Phi_{s\to r} = \Phi_{s\to t} .
$$

<p align="right">(38.1.4)</p>

<a id="eq_mdl-ode-two-time-flow" name="eq_mdl-ode-two-time-flow"></a>

The three times may come in any order, so $\Phi_{t\to s}$ inverts
$\Phi_{s\to t}$. For an autonomous field $\Phi_{s\to t}=\Phi_{t-s}$, and
[Eq. 38.1.4](#eq_mdl-ode-two-time-flow) is the old law. We keep the symbol $\Phi_t$
for a field that depends on time, as short for $\Phi_{0\to t}$. The
two-time law is not a formality: the few-step samplers of
[Section 17.8](23_chapter_diffusion-models.md#sec_diffusion-few-step) train a network to imitate
$\Phi_{s\to t}$ itself, and some of them take the law as their training
signal: two short jumps of the network must make its long one.

One consequence is that two different trajectories are never at the same
point at the same time: run backward from such a meeting, the theorem allows
only one path. For a Lipschitz wind this answers the first three questions of
the opening. The balloon's path is determined, two balloons released together
stay together, and playing the weather map backward shows where they were an
hour ago.

An invertible map from noise to data whose inverse can be computed is what a
generative flow needs, and the fields of many neural networks qualify. A
field built from linear maps and Lipschitz activations, such as
$\mathbf f(\mathbf x)=\mathbf W_2\tanh(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2$,
is globally Lipschitz, with $L$ at most the product of the weight norms and
the activations' constants ($\|\mathbf W_2\|\,\|\mathbf W_1\|$ here). The
model of [Section 38.3](#sec_mdl-neural-odes-cnf), whose field may also depend on
time, is therefore well-posed, and by the corollary its map from input to
output is a bijection.

### Linear ODEs and Stability <a id="sec_mdl-linear-odes-stability" name="sec_mdl-linear-odes-stability"></a>

The last question of the opening, where the motion ends up, has a complete
answer for one family. Linear fields can be solved in closed form, and they
describe most other fields near a point where the field vanishes.

#### The Matrix Exponential <a id="the-matrix-exponential" name="the-matrix-exponential"></a>

The scalar equation $\dot x=ax$ is solved by $x(t)=e^{at}x_0$. For a linear
system

$$
\dot{\mathbf{x}} = \mathbf A\mathbf{x},
\qquad
\mathbf{x}(0) = \mathbf{x}_0,
\qquad \mathbf A \in \mathbb{R}^{d \times d},
$$

we look for the same form with a matrix in the exponent. For any square
matrix $\mathbf C$, define the **matrix exponential** by the power series that
defines $e^z$:

$$
e^{\mathbf C} = \sum_{k=0}^{\infty} \frac{\mathbf C^k}{k!}
= \mathbf I + \mathbf C + \frac{\mathbf C^2}{2} + \frac{\mathbf C^3}{6} + \cdots .
$$

<p align="right">(38.1.5)</p>

<a id="eq_mdl-ode-matrix-exp-series" name="eq_mdl-ode-matrix-exp-series"></a>

The series converges for every matrix. Stretching by one matrix and then by
another stretches by at most the product of the two factors,
$\|\mathbf C\mathbf D\|\le\|\mathbf C\|\,\|\mathbf D\|$, so
$\|\mathbf C^k\| \le \|\mathbf C\|^k$, and term by term the series is
dominated by the scalar series for $e^{\|\mathbf C\|}$, which converges.

**Proposition (the matrix exponential solves linear ODEs).**
*$\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ is the unique solution of
$\dot{\mathbf{x}} = \mathbf A\mathbf{x}$, $\mathbf{x}(0) = \mathbf{x}_0$.*

**Proof.** Differentiate the series [Eq. 38.1.5](#eq_mdl-ode-matrix-exp-series) with
$\mathbf C = \mathbf At$ term by term (legitimate: on any bounded $t$-interval
the differentiated series still converges uniformly, by the same domination):

$$
\frac{d}{dt} e^{\mathbf At}
= \sum_{k=1}^{\infty} \frac{\mathbf A^k\, t^{k-1}}{(k-1)!}
= \mathbf A \sum_{j=0}^{\infty} \frac{(\mathbf At)^j}{j!}
= \mathbf A\, e^{\mathbf At}.
$$

So $\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ satisfies the ODE, and at
$t = 0$ the series collapses to $\mathbf I$, so $\mathbf{x}(0) = \mathbf{x}_0$.
Uniqueness is Picard--Lindelöf: the field $\mathbf{x} \mapsto \mathbf A\mathbf{x}$
is Lipschitz with $L = \|\mathbf A\|$. $\blacksquare$

An infinite series of matrix powers is not yet a formula we can read. The
eigendecomposition turns it into $d$ scalar exponentials. Recall from
[Section 33.3](30_chapter_mdl-linear-algebra.md#sec_mdl-eigendecompositions) that if $\mathbf A$ has $d$
independent eigenvectors $\mathbf v_j$,
$\mathbf A\mathbf v_j=\lambda_j\mathbf v_j$, then with
$\mathbf V=(\mathbf v_1,\ldots,\mathbf v_d)$ and
$\boldsymbol\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_d)$ we have
$\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$.

Powers then telescope,
$(\mathbf At)^k = \mathbf V (\boldsymbol\Lambda t)^k \mathbf V^{-1}$, because
each adjacent $\mathbf V^{-1} \mathbf V$ cancels, and summing the series
[Eq. 38.1.5](#eq_mdl-ode-matrix-exp-series) gives

$$
e^{\mathbf At} = \mathbf V e^{\boldsymbol\Lambda t} \mathbf V^{-1},
\qquad
e^{\boldsymbol\Lambda t} = \mathrm{diag}\!\left(e^{\lambda_1 t}, \ldots, e^{\lambda_d t}\right).
$$

<p align="right">(38.1.6)</p>

<a id="eq_mdl-ode-matrix-exp-eig" name="eq_mdl-ode-matrix-exp-eig"></a>

The eigenvalue section quoted this formula and left its development to us.
It says that the system decouples. Expand the start in the eigenbasis,
$\mathbf{x}_0 = \sum_j c_j \mathbf{v}_j$; then

$$
\mathbf{x}(t) = \sum_{j=1}^{d} c_j\, e^{\lambda_j t}\, \mathbf{v}_j .
$$

Along each eigendirection the system is the scalar equation
$\dot{x} = \lambda_j x$, evolving independently of the others.
Each term $c_je^{\lambda_jt}\mathbf v_j$ is called a **mode** of the system.

For the spiral we can do better than the general formula. Its matrix is a
sum, $\mathbf A=-\tfrac12\mathbf I+\mathbf K$, and we would like to split
the exponential as $e^{p+q}=e^pe^q$ splits for numbers. For matrices the rule
$e^{\mathbf P+\mathbf Q}=e^{\mathbf P}e^{\mathbf Q}$ holds when
$\mathbf P\mathbf Q=\mathbf Q\mathbf P$, since then
$(\mathbf P+\mathbf Q)^k$ expands by the binomial theorem as it does for
numbers. The identity commutes with every matrix, so
$e^{\mathbf At}=e^{-t/2}e^{\mathbf Kt}$. Because $\mathbf K^2=-\mathbf I$,
the powers of $\mathbf K$ cycle through
$\mathbf I,\mathbf K,-\mathbf I,-\mathbf K$, and the series for
$e^{\mathbf Kt}$ splits into even and odd terms, the series of $\cos t$ and
$\sin t$:

$$
e^{\mathbf At}
=e^{-t/2}\left(\cos t\,\mathbf I+\sin t\,\mathbf K\right)
=e^{-t/2}\begin{pmatrix}\cos t&-\sin t\\\sin t&\cos t\end{pmatrix}.
$$

The flow shrinks by $e^{-t/2}$ and turns by $t$ radians, as we found from the
field itself. From $\mathbf x_0=(2,0)$ at $t=2$ the state is
$e^{-1}(2\cos2,\,2\sin2)=(-0.306,\,0.669)$, with length $2e^{-1}=0.736$. For this $\mathbf A$ the eigenvectors and eigenvalues
$-0.5\pm\mathrm i$ are complex, but the product
$\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ is real.

A word of caution: when the two matrices do not commute, the split fails.
For $\mathbf P=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ and
$\mathbf Q=\mathbf P^\top$, which both square to zero,
$e^{\mathbf P}e^{\mathbf Q}=(\mathbf I+\mathbf P)(\mathbf I+\mathbf Q)
=\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)$,
whereas $e^{\mathbf P+\mathbf Q}$ has $\cosh1\approx1.54$ in both diagonal
entries.

There is a third route to $e^{\mathbf At}$, which needs neither a series nor
eigenvectors: the compound-interest limit $(\mathbf I+t\mathbf A/n)^n$ as
$n\to\infty$. Each factor moves the state along the field for the short time
$t/n$. How fast does the limit arrive? In the eigenbasis the product is
$\mathbf V\,\mathrm{diag}\bigl((1+\lambda_jt/n)^n\bigr)\mathbf V^{-1}$, so
it is enough to ask one eigenvalue. Since $\log(1+z)=z-z^2/2+\cdots$,

$$
\left(1+\frac{\lambda t}{n}\right)^{n}
=\exp\Bigl(n\log\bigl(1+\tfrac{\lambda t}{n}\bigr)\Bigr)
\approx e^{\lambda t}\left(1-\frac{(\lambda t)^2}{2n}\right),
$$

so each $(1+\lambda_jt/n)^n$ tends to $e^{\lambda_jt}$ and misses it by the
fraction $|\lambda_jt|^2/(2n)$ of its size. For the spiral at $t=2$ this
fraction is $2.5/n$ for both eigenvalues, and $|e^{\lambda t}|=e^{-1}$, which
predicts an error of about $0.9/n$. The cell computes $e^{\mathbf At}$ from
the eigendecomposition and compares the compounding with it at three values
of $n$.

<a id="odes-solvers-matrix-exponential" name="odes-solvers-matrix-exponential"></a>

```python
A = np.array([[-0.5, -1.0], [1.0, -0.5]])      # spiral: eigenvalues -0.5 +- i
t, x0 = 2.0, np.array([2.0, 0.0])
lam, V = np.linalg.eig(A)                      # A = V diag(lam) V^{-1}
expAt = (V @ np.diag(np.exp(lam * t)) @ np.linalg.inv(V)).real
x = expAt @ x0
print('eigenvalues of A:', lam.round(4))
print('x(2) =', x.round(4), f' length {np.linalg.norm(x):.6f}')
for n in [2 ** 10, 2 ** 16, 2 ** 24]:          # compounding (I + tA/n)^n
    err = np.abs(np.linalg.matrix_power(np.eye(2) + (t / n) * A, n) - expAt).max()
    print(f'n = 2^{int(np.log2(n))}: error {err:.1e}, n * error = {n * err:.2f}')
```

The state $(-0.3062,\,0.6690)$ and its length $0.735759$ agree with the
values computed by hand. The compounding converges at the predicted rate and
no faster: the largest entry of its error, multiplied by $n$, stays at
$0.90$ from $n=2^{10}$ to $n=2^{24}$. This is compound interest with a matrix
interest rate. It defines the exponential well and computes it badly. After
nearly seventeen million compounding periods the error is still
$5\times10^{-8}$.

#### Stability from Eigenvalues <a id="stability-from-eigenvalues" name="stability-from-eigenvalues"></a>

The decoupled form tells us at a glance whether a linear system settles down.
Write each eigenvalue as $\lambda_j = a_j + \mathrm i\, b_j$. Its mode has
magnitude $|e^{\lambda_j t}| = e^{a_j t}$, since
$e^{\mathrm i b_jt}=\cos b_jt+\mathrm i\sin b_jt$ has modulus one. The real
part sets growth or decay; the imaginary part sets rotation. For a
diagonalizable $\mathbf A$ this gives the following classification.

* If $\operatorname{Re}\lambda_j < 0$ for all $j$, every mode decays, and
  $\mathbf{x}(t) \to \mathbf{0}$ from every start: the origin is
  **asymptotically stable**. The slowest mode sets the decay rate
  $-\max_j \operatorname{Re}\lambda_j$.
* If $\operatorname{Re}\lambda_j > 0$ for some $j$, that mode grows
  exponentially, and every start with a component along $\mathbf v_j$
  escapes: the origin is **unstable**.
* In between, a mode with $\operatorname{Re}\lambda_j=0$ neither grows nor
  decays. It stands still or circles forever, as the rotation did.

A complex pair $a\pm\mathrm ib$ is the spiral with general rates: a rotation
at angular speed $b$ that decays or grows with the sign of $a$. To see this,
write the eigenvector of $\lambda=a+\mathrm ib$ as
$\mathbf v=\mathbf p+\mathrm i\mathbf q$ with real $\mathbf p,\mathbf q$
(independent, since $b\ne0$). The real and imaginary parts of
$\mathbf A\mathbf v=(a+\mathrm ib)\mathbf v$ are

$$
\mathbf A\mathbf p=a\mathbf p-b\mathbf q,
\qquad
\mathbf A\mathbf q=b\mathbf p+a\mathbf q .
$$

So $\mathbf A$ maps the plane of $\mathbf p$ and $\mathbf q$ to itself, and
in the basis $(\mathbf q,\mathbf p)$ it is the matrix
$a\mathbf I+b\mathbf K$. The computation for the spiral then gives

$$
e^{(a\mathbf I+b\mathbf K)t}=e^{at}\left(\cos bt\,\mathbf I+\sin bt\,\mathbf K\right):
$$

scaling by $e^{at}$ composed with rotation by the angle $bt$. The same block,
iterated in discrete time instead of flowed, appears in
[Complex Eigenvalues](30_chapter_mdl-linear-algebra.md#subsec_mdl-complex-rotation).

In two dimensions this leaves six pictures, and
[Figure: Six planar linear systems](#fig_mdl-dyn-phase-portraits) draws one field of each kind. With
real eigenvalues the origin is a **stable node** (both negative), an
**unstable node** (both positive) or a **saddle** (one of each sign). With a
complex pair it is a **stable spiral**, an **unstable spiral** or, when the
real part is zero, a **center**. (A zero eigenvalue is left out: it gives a
whole line of points at rest.) The stable spiral is our running example.

![Six planar linear systems. Top row, real eigenvalues: a stable node (both negative), an unstable node (both positive) and a saddle (opposite signs), with the eigendirections dashed; trajectories enter or leave along them. Bottom row, a complex pair $a\pm\mathrm{i}b$: a stable spiral ($a<0$), an unstable spiral ($a>0$) and a center ($a=0$, closed orbits).](img/mdl-dyn-phase-portraits.svg)

<a id="fig_mdl-dyn-phase-portraits" name="fig_mdl-dyn-phase-portraits"></a>

In training we meet the top row most often. Gradient descent in continuous
time on a quadratic loss $\tfrac12\mathbf x^\top\mathbf H\mathbf x$ is the
linear field $\dot{\mathbf x}=-\mathbf H\mathbf x$, and a symmetric
$\mathbf H$ has real eigenvalues, so such a loss produces only nodes and
saddles. Rotation needs a field that is not a gradient, such as the two
players of the smallest GAN, who circle their equilibrium in a center
([Section 16.4](22_chapter_generative-adversarial-networks.md#sec_gan_convergence)).

When $\mathbf A$ has too few eigenvectors to be diagonalized, the modes
acquire polynomial factors $t^ke^{\lambda t}$. They change the verdict only
for eigenvalues on the imaginary axis, and Exercise
[A repeated eigenvalue](#ex_mdl-odes-solvers-repeated-eigenvalue) works out the smallest case.

#### Linear Systems with an Input <a id="subsec_mdl-ode-driven-linear" name="subsec_mdl-ode-driven-linear"></a>

So far nothing pushed the system from outside. The state of a state space
model that reads a sequence ([Section 12.4](18_chapter_recurrent-modern.md#sec_ssm)) obeys a linear equation with
an input $\mathbf u(t)$, which enters the state through a matrix $\mathbf B$:

$$
\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t),
\qquad \mathbf x(0)=\mathbf x_0 .
$$

The matrix exponential solves this equation as well, and one observation
finds the solution. Without the input, the quantity
$e^{-\mathbf At}\mathbf x(t)$ stands still at $\mathbf x_0$: it is the state
carried back to time $0$ along the free motion. With the input it can move
only as fast as the input pushes it. Indeed, since
$\tfrac{d}{dt}e^{-\mathbf At}=-e^{-\mathbf At}\mathbf A$, the product rule
gives
$\tfrac{d}{dt}\bigl(e^{-\mathbf At}\mathbf x\bigr)
=e^{-\mathbf At}(\dot{\mathbf x}-\mathbf A\mathbf x)
=e^{-\mathbf At}\mathbf B\mathbf u$,
and the right-hand side no longer contains $\mathbf x$. Integrating from $0$
to $t$ and multiplying by $e^{\mathbf At}$ yields

$$
\mathbf x(t)=e^{\mathbf At}\mathbf x_0
+\int_0^t e^{\mathbf A(t-s)}\,\mathbf B\mathbf u(s)\,ds .
$$

<p align="right">(38.1.7)</p>

<a id="eq_mdl-ode-variation-of-constants" name="eq_mdl-ode-variation-of-constants"></a>

This is the **variation of constants** formula, so called because the
constant $\mathbf x_0$ of the free solution $e^{\mathbf At}\mathbf x_0$ has
been allowed to vary in time. The state is the decayed start plus every past
input, each decayed for the time since it arrived.

A sequence model receives its input one sample per step, not at every
instant. So cut time into steps of length $h$, with grid times $t_n=nh$ and
grid states $\mathbf x_n=\mathbf x(t_n)$, and suppose that the input is constant during
each step, $\mathbf u(s)=\mathbf u_n$ for $s\in[t_n,t_n+h)$. This is called
a *zero-order hold*. Apply [Eq. 38.1.7](#eq_mdl-ode-variation-of-constants) to one
step, which starts from $\mathbf x_n$ at time $t_n$. The constant
$\mathbf u_n$ comes out of the integral, and with $\tau=t_{n+1}-s$ what
remains is $\int_0^he^{\mathbf A\tau}d\tau$, the same matrix for every
step. The grid states therefore obey a linear recurrence, without any
approximation:

$$
\mathbf x_{n+1}=\bar{\mathbf A}\,\mathbf x_n+\bar{\mathbf B}\,\mathbf u_n,
\qquad
\bar{\mathbf A}=e^{\mathbf Ah},
\qquad
\bar{\mathbf B}=\int_0^h e^{\mathbf A\tau}\,d\tau\;\mathbf B
=\mathbf A^{-1}\bigl(e^{\mathbf Ah}-\mathbf I\bigr)\mathbf B ,
$$

<p align="right">(38.1.8)</p>

<a id="eq_mdl-ode-zoh" name="eq_mdl-ode-zoh"></a>

where the last form needs $\mathbf A$ to be invertible. In one dimension
these are $\bar a=e^{h\lambda}$ and $\bar b=(e^{h\lambda}-1)\,b/\lambda$, the
coefficients on which the state space models of [Discretization](18_chapter_recurrent-modern.md#subsec_zoh) are
built (there the step is $\Delta$ and the state is $h$).

The point to remember is that
$|e^{h\lambda}|=e^{h\operatorname{Re}\lambda}<1$ for every step $h>0$
whenever $\operatorname{Re}\lambda<0$: the exact recurrence is stable
whenever the equation is. Compare the factor $1+h\lambda$ of one compounding
period, which follows the field for a time $h$ without looking again. On
$\dot x=-50x$ with $h=0.05$ the exact factor is $e^{-2.5}=0.08$, while
$1+h\lambda=-1.5$ flips the sign of the state and enlarges it. Stepping along
the field in this way is Euler's method, and
[Section 38.2](#sec_mdl-euler-runge-kutta) shows what the factor $-1.5$ does to a
training run.

The recurrence is exact only while the input is constant over each step, and
a sequence model reads samples of a signal that moves between them. What
does the hold cost then? The cell runs the scalar recurrence on
$\dot x=\lambda x+\sin t$ from $x(0)=1$ to $T=2$, with the input held at its
value at the start of each step, and compares the result with the closed-form
solution. It does so for a slow rate $\lambda=-1$ and a fast one
$\lambda=-50$, and prints $1+h\lambda$ beside the exact factor
$e^{h\lambda}$.

<a id="mdl-odes-zero-order-hold" name="mdl-odes-zero-order-hold"></a>

```python
def zoh(lam, h, u, x0=1.0, T=2.0):
    """Exact steps of dx/dt = lam x + u(t), u held at u(t_n) over each step."""
    a, b = np.exp(h * lam), np.expm1(h * lam) / lam
    x = x0
    for n in range(round(T / h)):
        x = a * x + b * u(n * h)
    return x

def exact_sin(lam, T=2.0):
    """Solution of dx/dt = lam x + sin t with x(0) = 1, at time T."""
    c = 1 + lam ** 2
    return np.exp(lam * T) * (1 + 1 / c) - (lam * np.sin(T) + np.cos(T)) / c

print(f'{"lam":>5} {"h":>5} {"e^(h lam)":>10} {"1 + h lam":>10}'
      f' {"error at T":>11}')
for lam in [-1.0, -50.0]:
    for h in [0.5, 0.1, 0.02]:
        err = abs(zoh(lam, h, np.sin) - exact_sin(lam))
        print(f'{lam:5.0f} {h:5.2f} {np.exp(h * lam):10.3g}'
              f' {1 + h * lam:10.2f} {err:11.1e}')
```

The recurrence itself approximates nothing, so the only error is that of
the hold, which pretends that the sine stands still during each step. It
shrinks about in proportion to the step: for $\lambda=-1$ it is $0.068$,
$0.0097$ and $0.0018$ at $h=0.5$, $0.1$ and $0.02$. The row to study is
$\lambda=-50$ with $h=0.5$, a step twenty-five times longer than the time
$1/|\lambda|$ in which the state forgets. There the exact factor is
$1.4\times10^{-11}$ and the error is $0.0016$, where the factor
$1+h\lambda=-24$ would have blown the state up. The models of
[Discretization](18_chapter_recurrent-modern.md#subsec_zoh) rest on this fact. As long as the rates stay negative,
no step size that training might choose makes the recurrence grow.

#### Transient Growth <a id="subsec_mdl-ode-transient-growth" name="subsec_mdl-ode-transient-growth"></a>

One caveat to the verdict by eigenvalues is still owed. When every mode
decays, the state goes to zero, but its length $\|\mathbf x(t)\|$ need not
decrease on the way. A triangular matrix shows it:

$$
\dot{\mathbf x}=\begin{pmatrix}-1&10\\0&-2\end{pmatrix}\mathbf x,
\qquad \mathbf x_0=(0,1),
$$

with eigenvalues $-1$ and $-2$, both negative. The second row involves only
$x_2$, so $x_2(t)=e^{-2t}$. The first row is then $\dot x_1=-x_1+10e^{-2t}$,
a decay equation with an input, and [Eq. 38.1.7](#eq_mdl-ode-variation-of-constants)
gives

$$
x_1(t)=10\int_0^te^{-(t-s)}e^{-2s}\,ds=10\left(e^{-t}-e^{-2t}\right).
$$

The first coordinate starts at $0$ and rises until its derivative
$10(2e^{-2t}-e^{-t})$ vanishes, at $e^{-t}=\tfrac12$. There, at
$t=\log2\approx0.69$, it equals $10(\tfrac12-\tfrac14)=2.5$, and
$x_2=\tfrac14$, so a state that started with length $1$ now has length
$\sqrt{2.5^2+0.25^2}\approx2.51$. From then on $x_1$ decays, in the long run
like $10e^{-t}$, the rate of the slower mode
([Figure: The length $\|\mathbf x(t)\|$ of the state of the triangular system…](#fig_mdl-dyn-nonnormal-transient)).

![The length $\|\mathbf x(t)\|$ of the state of the triangular system, started at $\mathbf x_0=(0,1)$, on a logarithmic axis. It rises to $2.51$ at $t=\log 2$ before it decays like $10e^{-t}$. Dashed: $\|e^{\boldsymbol\Lambda t}\|_2=e^{-t}$ for $\boldsymbol\Lambda=\mathrm{diag}(-1,-2)$, the greatest length that a unit start can have at time $t$ under the diagonal matrix with the same eigenvalues. The two curves end with the same slope, which is all that the eigenvalues determine.](img/mdl-dyn-nonnormal-transient.svg)

<a id="fig_mdl-dyn-nonnormal-transient" name="fig_mdl-dyn-nonnormal-transient"></a>

The reason is the one of [Transient Growth](30_chapter_mdl-linear-algebra.md#subsec_mdl-transient-growth), which treats
the discrete-time case in full: the eigenvectors $\mathbf v_1=(1,0)$ and
$\mathbf v_2=(0.995,\,-0.0995)$ span lines only $5.7^\circ$ apart, so the
short vector $\mathbf x_0=10.0\,\mathbf v_1-10.05\,\mathbf v_2$ is the
difference of two long ones. They decay at different rates, and the
cancellation stops before both have died away. Eigenvalues give the
asymptotic rate of decay, not the size of the transient. This is worth
remembering in front of a training curve: a momentum run that converges can
grow for its first few steps (Exercise
[Transient growth and nonnormality](#ex_mdl-odes-solvers-transient-growth)).

#### Linearization at Fixed Points <a id="subsec_mdl-ode-linearization" name="subsec_mdl-ode-linearization"></a>

Few nonlinear fields have a closed-form solution, but near a point where the
field vanishes they behave like a linear one. A **fixed point** of an
autonomous field is a state $\mathbf x^\star$ with
$\mathbf f(\mathbf x^\star)=\mathbf 0$: a particle placed there never moves.
For a continuously differentiable $\mathbf f$ and a small displacement
$\boldsymbol\delta(t)=\mathbf x(t)-\mathbf x^\star$, Taylor's theorem
([Section 34.2](31_chapter_mdl-calculus.md#sec_mdl-multivariable_calculus)) gives

$$
\dot{\boldsymbol{\delta}}
= \mathbf{f}(\mathbf{x}^\star + \boldsymbol{\delta})
= \mathbf J\,\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|),
\qquad
\mathbf J = \frac{\partial \mathbf{f}}{\partial \mathbf{x}}(\mathbf{x}^\star) .
$$

Near the fixed point the field is the linear field of its Jacobian
$\mathbf J$, up to a remainder that vanishes faster than the displacement.
May we ignore the remainder? In most cases, yes. A fixed point is
**hyperbolic** if no eigenvalue of $\mathbf J$ has zero real part. For a
hyperbolic fixed point, the Hartman--Grobman theorem
(Hartman, 1960; Grobman, 1959), which we cite without proof, says that near $\mathbf x^\star$ the trajectories of the
nonlinear field are those of $\dot{\boldsymbol\delta}=\mathbf J\boldsymbol\delta$,
up to a continuous change of coordinates. The eigenvalues of the Jacobian
then decide local stability by the classification above.

For gradient descent in continuous time,
$\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$, this is a familiar
statement in new words. The fixed points are the critical points of the
loss, and the Jacobian is $-\mathbf H$, minus the Hessian. A minimum with
positive curvature in every direction is therefore a stable node, and a
saddle point of the loss is a saddle of the flow.

The damped pendulum is the one nonlinear field we work out. In units of time
that make the ratio $g/\ell$ of gravity to length equal to one, its angle
$\phi$ from the bottom obeys $\ddot\phi=-\sin\phi-c\dot\phi$, with damping coefficient $c\ge0$. With the
angular velocity $\omega=\dot\phi$ it becomes a first-order system, written
here with its Jacobian:

$$
\dot\phi=\omega,\qquad \dot\omega=-\sin\phi-c\,\omega,
\qquad
\mathbf J(\phi,\omega)=\begin{pmatrix}0&1\\-\cos\phi&-c\end{pmatrix}.
$$

The fixed points have $\omega=0$ and $\sin\phi=0$: the pendulum hanging at
$\phi=0$ and balanced upright at $\phi=\pi$.

* At the bottom, $\mathbf J$ has characteristic polynomial
  $\lambda^2+c\lambda+1$, with roots
  $\lambda=-c/2\pm\mathrm i\sqrt{1-c^2/4}$ for $c<2$. At $c=0.5$ they are
  $-0.25\pm0.97\,\mathrm i$, a stable spiral. This is the ring-down of a
  released pendulum: it swings with period about $2\pi/0.97$ while its
  amplitude decays like $e^{-t/4}$.
* At the top, the polynomial is $\lambda^2+c\lambda-1$, whose roots
  $(-c\pm\sqrt{c^2+4})/2$ have product $-1$, so one is positive and one
  negative for every $c$. At $c=0.5$ they are $0.78$ and $-1.28$: a saddle.
  Only the starts on one curve approach the top. They are the pendulum swung
  up with just the right speed, which comes to rest balanced like a pencil on
  its tip.

The same computation, a Jacobian and its eigenvalues, classifies the fixed
points of any smooth field, with one exception. When no eigenvalue has
positive real part but one lies on the imaginary axis, the linearization
does not decide stability. The fields $\dot x=-x^3$ and $\dot x=x^3$ both
have Jacobian $0$ at the origin. The first is stable, with
$x(t)=x_0/\sqrt{1+2x_0^2t}\to0$; the second escapes to infinity at
$t=1/(2x_0^2)$.

We could tell the two apart only because we could solve them. Lyapunov's
idea, from 1892, decides such cases without a solution: find a quantity that
the motion can only decrease. A **Lyapunov function** for a fixed point
$\mathbf x^\star$ is a continuously differentiable function $V$ of the state
with $V(\mathbf x^\star)=0$ and $V(\mathbf x)>0$ at every other point
nearby, whose value does not rise along any trajectory:

$$
\frac{d}{dt}V(\mathbf x(t))
=\nabla V(\mathbf x(t))^\top\mathbf f(\mathbf x(t))\le0 .
$$

The middle expression is the chain rule, and it needs the field but no
trajectory. A state that starts where $V$ is small can never reach a place
where $V$ is larger, so it stays near $\mathbf x^\star$: the fixed point is
stable. If the inequality is strict away from $\mathbf x^\star$, the nearby
states converge to it. For the two cubic fields take $V(x)=x^2$, with
derivative $2x\dot x$. Under $\dot x=-x^3$ this is $-2x^4$, and the origin
is stable. Under $\dot x=x^3$ it is $+2x^4$: now $x^2$ grows along every
trajectory, and the origin is unstable.

We have in fact used the idea already. For the spiral the squared length
$V=\|\mathbf x\|^2$ obeyed $\dot V=-V$. For gradient descent in continuous
time the loss, measured from its value at an isolated minimum, is a Lyapunov
function near that minimum, since
$\tfrac{d}{dt}\mathcal L=\nabla\mathcal L^\top\dot{\mathbf x}=-\|\nabla\mathcal L\|^2$
(Exercise [A gradient flow cannot circle](#ex_mdl-odes-solvers-gradient-flow-orbits)). And the
pendulum has its energy $E=\tfrac12\omega^2+1-\cos\phi$, kinetic plus
potential, which is zero at the bottom and changes at the rate

$$
\dot E=\omega\,\dot\omega+\sin\phi\,\dot\phi
=\omega(-\sin\phi-c\,\omega)+\omega\sin\phi=-c\,\omega^2\le0 .
$$

Damping can only remove energy. This holds for swings of any size, far from
the bottom, where the Jacobian has nothing to say. The inequality is not
strict, since the energy stands still for an instant at each turning point,
where $\omega=0$. That the damped pendulum nevertheless comes to rest takes
one more argument, which we skip. The Jacobian comes with a recipe and a
Lyapunov function does not. It has to be guessed, and an energy or a loss is
the usual first guess.

So far a formula has done all the work. For a field given by a network there
is no formula at all, and a computer can only take steps: read the arrow,
move a little, read it again. How far do such steps stray from the
trajectory they imitate, and can they fail where the equation does not?

### Summary <a id="summary" name="summary"></a>

An ordinary differential equation prescribes a velocity at every point, and
the first question is whether that determines a motion. When the field is
globally Lipschitz it does: one trajectory passes through each point,
forward and backward, so the flow map is a bijection and a model can be
defined by a field. Linear systems are solved by
$e^{\mathbf At}=\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$: the real
parts of the eigenvalues decide decay, the imaginary parts rotation. An
input held constant over each step turns the equation into a recurrence that
is exact, and stable at every step size when the equation is stable.
Eigenvalues give the rate of decay in the long run, not the size of the
transient, and at a hyperbolic fixed point they classify a nonlinear field
through its Jacobian. Where the Jacobian does not decide, or the
displacement is large, a Lyapunov function does: a quantity such as an
energy or a loss that no trajectory can increase. None of this computes a
trajectory when no formula exists.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_mdl-odes-solvers-uniqueness-exponent" name="ex_mdl-odes-solvers-uniqueness-exponent"></a>**One exponent, two failures.** Consider $\dot x=|x|^\alpha$ for
   $\alpha>0$.
    1. For $0<\alpha<1$, find every solution with $x(0)=0$, and check that
       $\alpha=\tfrac12$ gives the fan of [Figure: Two fields that the theorem below does not cover](#fig_mdl-dyn-uniqueness-fan).
       Which hypothesis of the Picard--Lindelöf theorem fails, and at which
       point?
    1. For $\alpha=1$ the theorem applies. What is $L$, and what is the
       solution from $x(0)=0$?
    1. For $\alpha>1$ and $x_0>0$, solve the equation as the text solved
       $\dot x=x^2$ (differentiate $x^{1-\alpha}$) and find the time at which
       the solution reaches infinity. Which hypothesis fails now? Show that
       the solution from $x(0)=0$ is unique all the same. (Two solutions both
       stay in $|x|\le1$ for a short time, where the field is Lipschitz with
       constant $\alpha$; apply the uniqueness step of the proof on a short
       interval, then restart.)
    1. Reverse time in the case $\alpha=\tfrac12$. The equation
       $\dot x=-\sqrt x$ for $x\ge0$ describes, in suitable units, the level
       of water in a bucket that drains through a hole in its bottom
       (Torricelli's law). Show that every solution reaches $0$ in finite
       time and stays there. An empty bucket does not say when it ran dry:
       which statement of the corollary on the flow map fails?

1. <a id="ex_mdl-odes-solvers-trajectory-separation" name="ex_mdl-odes-solvers-trajectory-separation"></a>**Separation of trajectories.** Consider a field of the form
   $\mathbf{f}(\mathbf{x}) = \mathbf W_2 \tanh(\mathbf W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$,
   the kind of field that a Neural ODE integrates
   ([Section 38.3](#sec_mdl-neural-odes-cnf)).
    1. Show that $\mathbf{f}$ is Lipschitz with constant
       $L = \|\mathbf W_2\|\,\|\mathbf W_1\|$ in the spectral norm. Which
       property of $\tanh$ does the proof use? Does the bound change when
       $\tanh$ is replaced by ReLU?
    1. Let $\mathbf{x}(t)$ and $\mathbf{y}(t)$ be two trajectories of an
       autonomous field with Lipschitz constant $L$. Differentiate
       $\|\mathbf{x}(t) - \mathbf{y}(t)\|^2$ and show that

       $$
       e^{-Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\|
       \le \|\mathbf{x}(t) - \mathbf{y}(t)\|
       \le e^{Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\| .
       $$

       What does the lower bound imply for two trajectories that start at
       distinct points? What do the two bounds imply for the Lipschitz
       constants of $\Phi_T$ and of its inverse?

1. <a id="ex_mdl-odes-solvers-repeated-eigenvalue" name="ex_mdl-odes-solvers-repeated-eigenvalue"></a>**A repeated eigenvalue.** The matrix
   $\mathbf A=\left(\begin{smallmatrix}\lambda&1\\0&\lambda\end{smallmatrix}\right)$
   with real $\lambda$ has a single eigenvalue and only one eigendirection,
   so [Eq. 38.1.6](#eq_mdl-ode-matrix-exp-eig) does not apply to it.
    1. Write $\mathbf A=\lambda\mathbf I+\mathbf N$ and use
       $\mathbf N^2=\mathbf 0$ to show that
       $e^{\mathbf At}=e^{\lambda t}\left(\begin{smallmatrix}1&t\\0&1\end{smallmatrix}\right)$.
       Why may the exponential be split here?
    1. From $\mathbf x_0=(0,1)$ the first coordinate is $te^{\lambda t}$. For
       $\lambda<0$, find its peak and the time at which it occurs. For which
       $\lambda$ does the factor $t$ change the verdict that the sign of
       $\lambda$ alone would give?
    1. Let the two eigenvalues of the matrix of
       [Transient Growth](#subsec_mdl-ode-transient-growth) approach each other. For
       $\left(\begin{smallmatrix}-1&10\\0&-1-\varepsilon\end{smallmatrix}\right)$
       and $\mathbf x_0=(0,1)$, compute $x_1(t)$ and its limit as
       $\varepsilon\to0$. What happens to the angle between the two
       eigendirections in this limit, and what does that say about a matrix
       that cannot be diagonalized?

1. <a id="ex_mdl-odes-solvers-zero-order-hold" name="ex_mdl-odes-solvers-zero-order-hold"></a>[code] **The zero-order hold.** Consider the scalar equation
   $\dot x=\lambda x+b\,u(t)$ with $\lambda<0$. (The exercise on
   discretization rules in [Section 12.4](18_chapter_recurrent-modern.md#sec_ssm) compares the hold with three
   other ways to turn this equation into a recurrence.)
    1. Specialize [Eq. 38.1.8](#eq_mdl-ode-zoh) to one dimension to obtain
       $\bar a=e^{h\lambda}$ and $\bar b=(e^{h\lambda}-1)\,b/\lambda$, and
       find the limit of $\bar b$ as $\lambda\to0$. Show that for a constant
       input the recurrence and the equation settle at the same value.
    1. On the samples $u(t_n)$ of a moving input, the recurrence solves the
       equation driven by a staircase. Argue that the staircase is, on
       average, the input delayed by $h/2$, and conclude that to first order
       in $h$ the error at time $T$ has size
       $\tfrac h2\bigl|\int_0^Te^{\lambda(T-s)}\,b\,u'(s)\,ds\bigr|$.
       Evaluate this for $\lambda=-1$, $b=1$, $u=\sin$ and $T=2$. How close
       is it to the three errors that the cell of
       [Linear Systems with an Input](#subsec_mdl-ode-driven-linear) prints for $\lambda=-1$?
    1. Change the cell of that subsection so that it samples the input at
       the middle of each step, $u(t_n+h/2)$. How does the error for
       $\lambda=-1$ fall with $h$ now, and why?

1. <a id="ex_mdl-odes-solvers-transient-growth" name="ex_mdl-odes-solvers-transient-growth"></a>[code] **Transient growth and nonnormality.** ● The text shows one matrix
   with transient growth. This exercise finds how the growth depends on the
   angle between the eigenvectors, and meets it again in momentum.
    1. For $\mathbf A_\nu=\left(\begin{smallmatrix}-1&\nu\\0&-2\end{smallmatrix}\right)$
       and $\mathbf x_0=(0,1)$, show that $x_1(t)=\nu(e^{-t}-e^{-2t})$ and find
       the peak of $x_1$ and the time at which it occurs. Find numerically the
       smallest $\nu$ for which $\|\mathbf x(t)\|$ ever exceeds
       $\|\mathbf x_0\|$.
    1. Compute the angle between the two eigenvectors of $\mathbf A_\nu$ as a
       function of $\nu$, express $\mathbf x_0$ in the eigenbasis, and explain
       the growth as the cancellation of two large components.
    1. Compute $\max_t\|e^{\mathbf A_\nu t}\|_2$ for $\nu=1,5,10,20$ numerically
       and compare it with the peak of the trajectory from $(0,1)$. Why can
       the first never be smaller than the second?
    1. Heavy-ball momentum on $\mathcal L(x)=\tfrac\lambda2x^2$ is the
       recurrence $x_{k+1}=(1+\beta-\eta\lambda)x_k-\beta x_{k-1}$, which
       Exercise [Heavy ball as a discretized ODE](#ex_mdl-odes-solvers-heavy-ball-ode) of
       [Section 38.2](#sec_mdl-euler-runge-kutta) derives from a damped oscillator.
       It is the linear map $(x_{k+1},x_k)=\mathbf M(x_k,x_{k-1})$ with
       $\mathbf M=\left(\begin{smallmatrix}1+\beta-\eta\lambda&-\beta\\1&0\end{smallmatrix}\right)$.
       Show that $\mathbf M$ is not normal, that is,
       $\mathbf M\mathbf M^\top\ne\mathbf M^\top\mathbf M$ (normal matrices
       have orthogonal eigenvectors and no transient growth,
       [Transient Growth](30_chapter_mdl-linear-algebra.md#subsec_mdl-transient-growth)). For $\beta=0.9$, compute its
       eigenvalues at $\eta\lambda=0.1$ and at $\eta\lambda=3$, and check
       that their modulus is $\sqrt\beta\approx0.95$ in both cases. Run both
       from rest, $x_0=x_{-1}=1$. In which run does $\|(x_{k+1},x_k)\|$ grow
       before it decays, for how many steps and to what peak, and what
       happens to the loss in its first step? What does this say about
       reading the first iterations of a momentum run as divergence?

1. <a id="ex_mdl-odes-solvers-gradient-flow-orbits" name="ex_mdl-odes-solvers-gradient-flow-orbits"></a>**A gradient flow cannot circle.** Let $\mathcal L$ be twice continuously
   differentiable and bounded below, and consider the gradient flow
   $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$.
    1. Show that
       $\tfrac{d}{dt}\mathcal L(\mathbf x(t))=-\|\nabla\mathcal L(\mathbf x(t))\|^2$.
       Conclude that no trajectory returns to a point it has left, so that a
       gradient flow has no closed orbit and no center.
    1. Integrate the identity from $0$ to $T$ and show that
       $\min_{t\le T}\|\nabla\mathcal L(\mathbf x(t))\|^2\le(\mathcal L(\mathbf x_0)-\inf\mathcal L)/T$.
       Which assumptions on the loss did this bound not need?
    1. The game $\min_{x_1}\max_{x_2}x_1x_2$, in which $x_1$ descends and
       $x_2$ ascends the value $x_1x_2$, has the field $\dot x_1=-x_2$,
       $\dot x_2=x_1$: the rotation $\mathbf K$. Show that this field is not
       the negative gradient of any function. (Compare
       $\partial f_1/\partial x_2$ with $\partial f_2/\partial x_1$.) What
       does part (a) then say about the difference between training one loss
       and training two players against each other?

1. <a id="ex_mdl-odes-solvers-linearization-limits" name="ex_mdl-odes-solvers-linearization-limits"></a>**Limits of linearization.**
    1. The field $\dot x=x^2$ has Jacobian $0$ at the origin, like the two
       cubic fields of the text. Its solution in
       [Existence and Uniqueness](#sec_mdl-ode-existence-uniqueness) holds for every start
       $x_0$. Find the starts from which the state approaches the origin. Is
       the origin stable, unstable, or stable from one side only? What does
       the Hartman--Grobman theorem say about the three fields?
    1. For the damped pendulum, find the damping $c$ at which the bottom rest
       point changes from a spiral to a node. Sketch the portrait near the
       bottom for $c=0.5$, $c=2$ and $c=4$, and describe how a released
       pendulum moves in each case.
    1. The loss $\mathcal L(w_1,w_2)=\tfrac12(w_1w_2-1)^2$ is that of the
       smallest deep linear network, a product of two weights fitted to the
       target $1$. Write down its gradient flow
       $\dot{\mathbf w}=-\nabla\mathcal L(\mathbf w)$, find all fixed points,
       and classify the origin. Show that at every point of the curve
       $w_1w_2=1$ the Jacobian has the eigenvalues $0$ and
       $-(w_1^2+w_2^2)$. Why can no point of a curve of fixed points be
       hyperbolic, and what does the negative eigenvalue still tell you?

[Discussions](https://d2l.discourse.group/t/36837)

## Numerical Solvers <a id="sec_mdl-euler-runge-kutta" name="sec_mdl-euler-runge-kutta"></a>

Anyone who has trained a network has seen a run blow up because the learning
rate was too large. It is tempting to blame the loss surface, with its sharp
valleys and its plateaus. Yet the same thing happens on the simplest loss
there is. Gradient descent on the bowl $\mathcal L(x)=25x^2$ takes the step
$x\leftarrow x-\eta\cdot 50x$, and for every learning rate above $\eta=0.04$
the iterates grow without bound, although the bowl has a single minimum and
nothing about it is difficult. If the loss is not the problem, what is?

The answer comes from an older subject. Gradient descent is a step-by-step
solution of the differential equation $\dot x=-50x$, which says: move downhill
at a speed proportional to the slope. This is the decay equation solved in
[Section 38.1](#sec_mdl-odes-solvers), fifty times faster, and its exact solution
$x(t)=e^{-50t}x_0$ decays to zero from every start. Euler proposed in 1768 to
solve such an equation by following the arrow for a short time $h$ and then
reading it again, and the learning rate plays the role of $h$. One step
multiplies $x$ by $1-50h$. With $h=0.01$ the factor is $0.5$, and the computed
solution decays like the true one. With $h=0.05$ it is $-1.5$, where the
exact factor is $e^{-2.5}=0.08$, and the computed solution flips sign and
grows. The equation is stable; the steps are not. In the previous section
the eigenvalues of an equation gave its exact motion. Here the same
eigenvalues decide how large a step can follow that motion.

Deep learning meets this gap between an equation and its steps wherever it
takes steps: in gradient descent ([Section 9.1](15_chapter_optimization.md#sec_gd)), in the layers of a
residual network ([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)), and in the samplers of diffusion
and flow-matching models ([Section 17.5](23_chapter_diffusion-models.md#sec_diffusion-samplers)). A sampler evaluates a network once or
twice in every step, so the number of steps sets the cost of an image.

Three questions decide what a step-by-step solution is worth. How far does
it stray from the true one? How can it stray less for the same work? And how
long may a step be before the errors grow instead of dying out? It turns out
that one object answers all three: the factor by which a step multiplies the
solution, which for Euler on the bowl was $1-50h$. At the end we return to
gradient descent and ask what a better solver would do for training.

<a id="mdl-numerical-solvers-imports" name="mdl-numerical-solvers-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Forward Euler <a id="forward-euler" name="forward-euler"></a>

A trajectory is its start plus the velocity accumulated on the way. Over a
short step, Euler's proposal is the crudest one possible: pretend that the
velocity keeps the value it has at the start. Let us first see what this
does on an equation whose answer we know.

Take $\dot x=x$ from $x_0=1$ to $T=1$, where the answer is $e=2.718$. Divide
the interval into $n$ steps of length $h=1/n$, and in each step move with the
velocity at its start: $x\leftarrow x+hx=(1+1/n)x$. After $n$ steps,
$x_n=(1+1/n)^n$. This is a dollar at 100% annual interest compounded $n$
times a year:

| $n$ | 1 | 2 | 4 | 8 | 16 | 32 | 365 |
|---|---|---|---|---|---|---|---|
| $(1+1/n)^n$ | 2.000 | 2.250 | 2.441 | 2.566 | 2.638 | 2.677 | 2.7146 |
| error | 0.718 | 0.468 | 0.277 | 0.153 | 0.080 | 0.041 | 0.0037 |

The ratios of consecutive errors are $1.53,1.69,1.82,1.90,1.95$: doubling the
number of steps comes closer and closer to halving the error. Even daily
compounding falls more than a third of a cent short of $e$ dollars.

We have met this slow limit before. The compounding
$(\mathbf I+t\mathbf A/n)^n$ of [Section 38.1](#sec_mdl-odes-solvers) was Euler's
method before it had a name: $n$ steps of length $t/n$ along a linear field.
The expansion found there,
$(1+\lambda t/n)^n\approx e^{\lambda t}\bigl(1-\tfrac{(\lambda t)^2}{2n}\bigr)$,
gives the dollar's error with $\lambda t=1$. It is about $e/(2n)=1.36\,h$.
Error proportional to $h$ is what we will call order one.

For a general field $\mathbf f(\mathbf x,t)$, with step size $h$ and grid
$t_n = nh$, where $n$ from here on counts the steps taken so far,
**forward Euler** is

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + h\, \mathbf{f}(\mathbf{x}_n, t_n) .
$$

<p align="right">(38.2.1)</p>

<a id="eq_mdl-ode-euler-update" name="eq_mdl-ode-euler-update"></a>

The method follows the arrow at the current point for time $h$, then reads the
field again. Equivalently, it is the Taylor expansion of the true solution cut
after the linear term, and the error of one step is the first term dropped. If
$\|\ddot{\mathbf{x}}(t)\| \le M$ along the solution, then

$$
\mathbf{x}(t_{n+1}) = \mathbf{x}(t_n) + h\,\mathbf{f}(\mathbf{x}(t_n), t_n) + \mathbf{r}_n,
\qquad
\|\mathbf{r}_n\| \le \tfrac{M h^2}{2}.
$$

The remainder $\mathbf r_n$ is the **local error**: what one step loses when
it starts on the true solution. What we want to know is the **global
error**, the distance from the true solution after all the steps to a fixed
horizon $T$. A local error of order $h^2$ does not give a global error of
order $h^2$. Reaching $T$ takes $T/h$ steps, their local errors accumulate,
and each step may amplify the error already made. One power of $h$ is lost.
The proof is short, and its structure matters more than its constant.

**Proposition (Euler converges at order 1).** *Let $\mathbf{f}$ be
$L$-Lipschitz in $\mathbf{x}$, that is
$\|\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)\|\le L\|\mathbf x-\mathbf y\|$
for all $\mathbf x$, $\mathbf y$ and $t$, and let the solution of
$\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ from $\mathbf x(0)=\mathbf x_0$
satisfy $\|\ddot{\mathbf{x}}(t)\| \le M$ on $[0, T]$. Then the Euler iterates
[Eq. 38.2.1](#eq_mdl-ode-euler-update) from the same start obey*

$$
\max_{n \le T/h} \|\mathbf{x}_n - \mathbf{x}(t_n)\|
\;\le\; \frac{M h}{2L}\left(e^{LT} - 1\right)
\;=\; O(h).
$$

**Proof.** Let $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$, and
subtract the Taylor identity above from the update
[Eq. 38.2.1](#eq_mdl-ode-euler-update):

$$
\begin{aligned}
\varepsilon_{n+1}
&\le \underbrace{\|\mathbf{x}_n - \mathbf{x}(t_n)\| + h\,\|\mathbf{f}(\mathbf{x}_n, t_n) - \mathbf{f}(\mathbf{x}(t_n), t_n)\|}_{\le\, (1 + hL)\, \varepsilon_n \textrm{ by Lipschitz}} \\
&\quad + \underbrace{\|\mathbf{r}_n\|}_{\le\, Mh^2/2} .
\end{aligned}
$$

Each step multiplies the existing error by at most $1 + hL$ and adds at most
$Mh^2/2$. Unrolling the recursion from $\varepsilon_0 = 0$ sums a geometric
series:

$$
\varepsilon_n \le \frac{Mh^2}{2} \sum_{j=0}^{n-1} (1 + hL)^j
= \frac{Mh^2}{2} \cdot \frac{(1 + hL)^n - 1}{hL}
\le \frac{Mh}{2L}\left(e^{LT} - 1\right),
$$

using $(1 + hL)^n \le e^{nhL} \le e^{LT}$. $\blacksquare$

For $\dot x=x$ on $[0,1]$ we have $M=\max|\ddot x|=e$ and $L=1$, so the bound
is $\tfrac e2(e-1)h=2.3\,h$, against the true error $1.36\,h$: the right
order, with a pessimistic constant. The structure of the bound recurs for
every solver. A local error of order $h^{p+1}$ per step becomes a global
error of order $h^p$ after $T/h$ steps, inflated by the factor $e^{LT}$ that
measures how strongly the dynamics amplify old mistakes. A method with global
error of order $h^p$ has **order** $p$; Euler has order $1$.

The factor $e^{LT}$ is the crude part. The constant $L$ records how steep the
field is and not which way it leans, so the bound cannot tell a field that
drives trajectories apart from one that pulls them together. For the bowl's
equation $\dot x=-50x$ on $[0,1]$ the factor is $e^{50}\approx5\times10^{21}$,
useless at any step a computer could take, although small steps follow the
decay well. A field that contracts needs an analysis of its own, and we come
to it after raising the order.

### Runge--Kutta Methods <a id="runge-kutta-methods" name="runge-kutta-methods"></a>

Euler commits to the slope at the start of the step while the trajectory
curves away from it. Runge--Kutta methods measure the slope at points inside
the step and combine the measurements. [Figure: One step of size $h=1$ on $\dot x=x$ from $x=1$](#fig_mdl-dyn-solver-geometry)
shows one step of size $h=1$ on $\dot x=x$ from $x=1$.

![One step of size $h=1$ on $\dot x=x$ from $x=1$. (a) Euler follows the starting slope and lands at $2$. (b) The midpoint method takes a half step only to measure the slope there, $1.5$, and lands at $2.5$. (c) RK4 measures four slopes, $1$, $1.5$, $1.75$ and $2.75$, averages them with weights $\tfrac16(1,2,2,1)$ and lands at $2.708$; the exact value is $e=2.718$.](img/mdl-dyn-solver-geometry.svg)

<a id="fig_mdl-dyn-solver-geometry" name="fig_mdl-dyn-solver-geometry"></a>

#### Midpoint, Heun and RK4 <a id="midpoint-heun-and-rk4" name="midpoint-heun-and-rk4"></a>

The simplest improvement, the **midpoint method**, takes half an Euler step
only to measure the slope there, and then takes the real step with that
slope. Writing $\mathbf f(\mathbf x)$ for a field that does not depend on
time, it is
$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \tfrac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$.
One Taylor line in one dimension shows why it helps:

$$
x + h f\!\left(x + \tfrac{h}{2} f(x)\right)
= x + h f + \tfrac{h^2}{2} f' f + O(h^3).
$$

The true expansion is $x(t+h) = x + h\dot{x} + \tfrac{h^2}{2}\ddot{x} + O(h^3)$
with $\ddot{x} = \tfrac{d}{dt} f(x(t)) = f' f$, so the $h^2$ term is now
right instead of missing. The local error is $O(h^3)$ and the global order
$2$, for two field evaluations per step.

The midpoint method spends its first evaluation on a half step. **Heun's
method** takes a full trial Euler step instead and averages the slopes at the
two ends of the step:

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + \tfrac{h}{2}\Bigl[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}\bigl(\mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n)\bigr)\Bigr] .
$$

<p align="right">(38.2.2)</p>

<a id="eq_mdl-ode-heun-update" name="eq_mdl-ode-heun-update"></a>

If the midpoint method is the midpoint rule for an integral, this is the
trapezoid rule. The same Taylor line gives it the same order $2$, at the same
two evaluations. Heun's method is the one to remember of the two, because
many diffusion samplers use it ([Section 17.5](23_chapter_diffusion-models.md#sec_diffusion-samplers)).

Four slope measurements give the standard general-purpose method of
scientific computing, **classical Runge--Kutta (RK4)**, which goes back to
Kutta in 1901:

$$
\begin{aligned}
\mathbf{k}_1 &= \mathbf{f}(\mathbf{x}_n,\, t_n), \\
\mathbf{k}_2 &= \mathbf{f}(\mathbf{x}_n + \tfrac{h}{2}\mathbf{k}_1,\, t_n + \tfrac{h}{2}), \\
\mathbf{k}_3 &= \mathbf{f}(\mathbf{x}_n + \tfrac{h}{2}\mathbf{k}_2,\, t_n + \tfrac{h}{2}), \\
\mathbf{k}_4 &= \mathbf{f}(\mathbf{x}_n + h\,\mathbf{k}_3,\, t_n + h), \\
\mathbf{x}_{n+1} &= \mathbf{x}_n + \tfrac{h}{6}\left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right).
\end{aligned}
$$

<p align="right">(38.2.3)</p>

<a id="eq_mdl-ode-rk4-update" name="eq_mdl-ode-rk4-update"></a>

The update averages four slope measurements, weighting the two at the
midpoint twice. These are the weights of Simpson's rule,
$\int_a^b g \approx \tfrac{b-a}{6}\bigl(g(a) + 4g(\tfrac{a+b}{2}) + g(b)\bigr)$,
which integrates cubics exactly, with the midpoint's share split between two
measurements.

#### The Stability Function <a id="the-stability-function" name="the-stability-function"></a>

Why order $4$? On a linear field the answer takes one computation. Consider
the scalar equation $\dot y=\lambda y$, with $\lambda$ real or complex. It is
known as the *test equation*, and it stands for every linear field at once:
each mode of $\dot{\mathbf x}=\mathbf A\mathbf x$ obeys it, with $\lambda$ an
eigenvalue of $\mathbf A$ ([Section 38.1](#sec_mdl-odes-solvers)). Its true solution
gains the factor $e^{h\lambda}$ over a time $h$. Each method multiplies $y$
by a fixed function of $z=h\lambda$ per step, and we can compare that
function with $e^z$.

**Proposition (stability functions).** *On the test equation, with
$z=h\lambda$, one step of each method multiplies $y$ by its **stability
function** $R(z)$:*

$$
\begin{aligned}
R_{\textrm{Euler}}(z) &= 1+z, \qquad
R_{\textrm{mid}}(z) = R_{\textrm{Heun}}(z) = 1+z+\frac{z^2}{2}, \\
R_{\textrm{RK4}}(z) &= 1+z+\frac{z^2}{2}+\frac{z^3}{6}+\frac{z^4}{24}.
\end{aligned}
$$

<p align="right">(38.2.4)</p>

<a id="eq_mdl-ode-stability-function" name="eq_mdl-ode-stability-function"></a>

**Proof.** For RK4 the four measurements are $k_1=\lambda y$,
$k_2=\lambda y(1+\tfrac z2)$,
$k_3=\lambda y(1+\tfrac z2+\tfrac{z^2}4)$ and
$k_4=\lambda y(1+z+\tfrac{z^2}2+\tfrac{z^3}4)$, each obtained by
substituting the previous one. The update is
$y+\tfrac z6\left(6+3z+z^2+\tfrac{z^3}4\right)y$, which is the stated
polynomial times $y$. For Euler, $y+zy$. For the midpoint method,
$y+h\lambda(y+\tfrac z2y)$, and for Heun, $y+\tfrac z2(y+(1+z)y)$; both are
$(1+z+\tfrac{z^2}2)y$. $\blacksquare$

Each $R$ is the Taylor polynomial of the exact factor $e^z$, cut at the
method's order. For RK4, $e^z-R_{\textrm{RK4}}(z)=z^5/120+O(z^6)$, so on this
equation one step errs by $O(h^5)$ and $T/h$ steps by $O(h^4)$. For nonlinear
fields that are four times continuously differentiable and Lipschitz in
$\mathbf x$, a longer Taylor match gives the same orders: midpoint and Heun
have order $2$, RK4 order $4$ (Hairer et al., 1993). We do not
prove this; the expansion of four nested evaluations fills pages and teaches
little. The stability function is the object to keep from this section. How
closely it follows $e^z$ near $z=0$ is the accuracy of a method, and how
large it becomes far from zero will decide which steps are stable.

#### Order at Equal Cost <a id="order-at-equal-cost" name="order-at-equal-cost"></a>

It remains to measure the orders, and to compare the methods at the same
number of field evaluations. In code the two ends of the family take a few
lines each, for a field `f` that does not depend on time.

<a id="mdl-numerical-solvers-runge-kutta-methods-2" name="mdl-numerical-solvers-runge-kutta-methods-2"></a>

```python
def euler(f, x0, T, n):
    """Forward Euler: n steps of size h = T/n."""
    x, h = np.asarray(x0, dtype=float), T / n
    for _ in range(n):
        x = x + h * f(x)
    return x

def rk4(f, x0, T, n):
    """Classical Runge-Kutta: four slope measurements per step."""
    x, h = np.asarray(x0, dtype=float), T / n
    for _ in range(n):
        k1 = f(x)
        k2 = f(x + 0.5 * h * k1)
        k3 = f(x + 0.5 * h * k2)
        k4 = f(x + h * k3)
        x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return x
```

On log--log axes, $\textrm{error} \approx C h^p$ is a line of slope $p$, so
the measured slopes should be $1$ and $4$. We test this on the spiral
$\dot{\mathbf x}=\mathbf A\mathbf x$ of [Figure: An ODE as a velocity field](#fig_mdl-dyn-ode-field), whose
eigenvalues are $-0.5\pm\mathrm i$. A point on it loses length at rate
$\tfrac12$ while it turns at unit speed, so from $\mathbf x_0=(2,0)$ the exact
state at $T=2$ is $e^{-1}(2\cos 2,\,2\sin 2)=(-0.306,\,0.669)$, of length
$0.736$ ([Section 38.1](#sec_mdl-odes-solvers)).

<a id="mdl-numerical-solvers-runge-kutta-methods-1" name="mdl-numerical-solvers-runge-kutta-methods-1"></a>

```python
A = np.array([[-0.5, -1.0], [1.0, -0.5]])      # the spiral, eigenvalues -0.5 +- i
x0, T = np.array([2.0, 0.0]), 2.0
x_true = np.exp(-1) * np.array([2 * np.cos(2), 2 * np.sin(2)])  # e^{AT} x0
```

On a linear field we can predict the constants as well as the slopes. On
the spiral a step of either solver is a rotation combined with a rescaling,
as the exact motion is. A solver whose factor is off by some fraction in
each mode is therefore off by the same fraction of the length $0.736$ of the
true endpoint. For Euler the fraction is the one found for the compounding,
$|\lambda T|^2/(2n)$. Here $|\lambda T|^2=5$, so Euler should miss by $2.5/n$
of the length, that is by $1.84/n$.

For RK4 the fraction comes from the stability function. One step is off by
the fraction $|z|^5/120$, with $|z|=|\lambda T|/n=\sqrt5/n$, and the errors
of $n$ steps add. The sum is $5^{5/2}/(120\,n^4)$ of the length, or
$0.343/n^4$. The cell halves the step six times, from $8$ steps to $512$.

<a id="odes-solvers-euler-rk4-order" name="odes-solvers-euler-rk4-order"></a>

```python
f = lambda x: A @ x                            # the spiral field
ns = 2 ** np.arange(3, 10)                     # 8, 16, ..., 512 steps
hs = T / ns
err_eu = np.array([np.linalg.norm(euler(f, x0, T, n) - x_true) for n in ns])
err_rk = np.array([np.linalg.norm(rk4(f, x0, T, n) - x_true) for n in ns])
print('measured slope, Euler:', f'{np.polyfit(np.log(hs), np.log(err_eu), 1)[0]:.3f}')
print('measured slope, RK4  :', f'{np.polyfit(np.log(hs), np.log(err_rk), 1)[0]:.3f}')
print(f'error at 512 steps: Euler {err_eu[-1]:.1e}, RK4 {err_rk[-1]:.1e}')
print('RK4 with 128 steps (the same 512 evaluations):',
      f'{np.linalg.norm(rk4(f, x0, T, 128) - x_true):.1e}')
d2l.plot(hs, [err_eu, err_rk, err_eu[-1] * (hs / hs[-1]),
              err_rk[-1] * (hs / hs[-1]) ** 4],
         'step size h', 'global error at T', xscale='log', yscale='log',
         legend=['Euler', 'RK4', 'slope 1', 'slope 4'])
```

The fitted slopes are $1.04$ and $4.02$, a little above $1$ and $4$ because
the fit includes steps as coarse as $h=0.25$, where the next terms of the
expansions still count. At $512$ steps the errors are $3.6\times10^{-3}$ and
$5.0\times10^{-12}$, which is what $1.84/n$ and $0.343/n^4$ predict. The
slopes hide the cost, though. RK4 reads the field four times per step, so a
fair comparison gives it a quarter of the steps. With the same $512$ field
evaluations, that is $128$ steps, RK4 reaches $1.3\times10^{-9}$, six orders
of magnitude below Euler. To match that, Euler's law $1.84/n$ asks for more
than a billion steps. In general a method of order $p$ needs a number of
steps proportional to $\varepsilon^{-1/p}$ for an error $\varepsilon$.

Practical solvers also choose the step size as they go. An *embedded pair*
such as Dormand--Prince computes solutions of orders $4$ and $5$ from the
same evaluations and takes their difference as an estimate of the local
error (Dormand & Prince, 1980). The solver then shortens the step where
the estimate is large and lengthens it where the estimate is small. Exercise
[Adaptive step size](#ex_mdl-odes-solvers-adaptive-steps) builds the simplest such
controller.

All these methods start every step afresh and discard the slopes that the
step before has measured. A *multistep* method keeps them. The simplest one,
the two-step **Adams--Bashforth method**, reads the field once per step and
extrapolates from the last two readings:

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + h\Bigl[\tfrac32\,\mathbf{f}(\mathbf{x}_n) - \tfrac12\,\mathbf{f}(\mathbf{x}_{n-1})\Bigr] .
$$

<p align="right">(38.2.5)</p>

<a id="eq_mdl-ode-ab2-update" name="eq_mdl-ode-ab2-update"></a>

The bracket is
$\mathbf f(\mathbf x_n)+\tfrac12[\mathbf f(\mathbf x_n)-\mathbf f(\mathbf x_{n-1})]$,
the line through the two readings followed for half a step more. It is an
estimate of the slope at the middle of the coming step, so this is the
midpoint method with the midpoint slope taken from memory and not from a
second evaluation: order $2$ at the cost of Euler. Two things are lost. The
first step has no predecessor and must be taken by a one-step method, and
the weights $\tfrac32$ and $-\tfrac12$ hold for equal steps only and must be
recomputed when the step size changes. Where one evaluation is a pass
through a large network, the saving outweighs both, and the multistep
samplers of [Section 17.5](23_chapter_diffusion-models.md#sec_diffusion-samplers) are built on this step.

### Stiffness and Implicit Methods <a id="sec_mdl-stiffness-implicit" name="sec_mdl-stiffness-implicit"></a>

Order measures how accurate a step is when it is small. Stability asks a
different question: whether the errors of many steps die out or compound. For
Euler and RK4 the answer caps the step size, however little accuracy we need.

The smallest system that shows the problem has two decoupled modes,
$\dot{\mathbf x}=\mathrm{diag}(-50,-1)\,\mathbf x$ from $(1,1)$, followed to
$T=1$. By then the fast mode has decayed to $e^{-50}\approx10^{-22}$ and the
slow one stands at $e^{-1}=0.368$. After $t\approx0.1$ only the slow mode is
left, and steps of $h=0.1$ would follow it well. Yet the fast coordinate is
the opening's equation $\dot x=-50x$, and Euler multiplies it by $1-50h$ at
every step for as long as we integrate. A system is **stiff** when some
Jacobian eigenvalues have large negative real parts compared with the rate
at which the solution of interest varies: a mode that is long gone still
sets the step.

Which steps are allowed? The stability function answers. On the test
equation $\dot y=\lambda y$, whose solution decays if and only if
$\operatorname{Re}\lambda<0$, a method turns $y_0$ into $R(z)^ny_0$ after $n$
steps. The computed mode therefore decays if and only if $|R(z)|<1$. For
forward Euler this reads $|1+z|<1$, and for a real $\lambda<0$ it is
$-2<h\lambda<0$, or

$$
h < \frac{2}{|\lambda|} .
$$

For the bowl, $2/|\lambda|=2/50=0.04$ is the learning rate above which the
iterates of the opening grew.

Below the limit we also get what the error bound of Euler's method lacked,
an analysis for a field that contracts. A step now multiplies the error
already made by $|1+h\lambda|<1$, where the general proof could only bound
this factor by $1+hL$. For $h\le1/|\lambda|$ the geometric sum of that proof
stays below $1/(h|\lambda|)$, and the bound becomes $Mh/(2|\lambda|)$: the
old bound without its exponential. For the bowl's equation from $x_0=1$,
where $M=2500$, that is $25\,h$, within a factor of three of the true error.

#### Backward Euler <a id="backward-euler" name="backward-euler"></a>

A shorter step is one way out. The other looks odd at first: take Euler's
step with the slope at the *end* of the step,

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1}) .
$$

This is **backward Euler**. The unknown $\mathbf x_{n+1}$ stands on both
sides, a nuisance we postpone until we have seen what the method achieves.

**Proposition (backward Euler is stable at every step).** *On the test
equation with $\operatorname{Re}\lambda<0$, backward Euler has the stability
function $R(z)=1/(1-z)$, and $|R(z)|<1$ for every step $h>0$.*

**Proof.** One step is $y_{n+1}=y_n+h\lambda y_{n+1}$, so
$y_{n+1}=y_n/(1-z)$, and
$|1-z|\ge\operatorname{Re}(1-z)=1-\operatorname{Re}z>1$ when
$\operatorname{Re}z<0$. $\blacksquare$

The reason can be seen without the algebra. Forward Euler extrapolates with
the slope at the point where it stands, and on a steep mode that slope, held
for a long step, carries it far past zero. Backward Euler asks for the point
whose own slope leads back to where we are. A point that has almost decayed
has almost no slope, so no step is long enough to overshoot.

Now for the nuisance: the field is evaluated at a point that is not yet
known, so each step is an equation to solve, a linear system when the field
is linear and a few Newton iterations otherwise (Exercise
[Implicit steps on a stiff nonlinear field](#ex_mdl-odes-solvers-stiff-newton)). Such methods are called
*implicit*; Euler and RK4, which compute the new state by a formula, are
*explicit*. An implicit step is worth its solve when stability, not accuracy,
would set the step of an explicit method.

We now run both methods on the two-mode system at five step sizes, backward
Euler with one linear solve per step. The reader can predict the first row:
at $h=0.1$ forward Euler multiplies the fast coordinate by $1-5=-4$ ten
times.

<a id="odes-solvers-stiffness-sweep" name="odes-solvers-stiffness-sweep"></a>

```python
def backward_euler_linear(A, x0, T, n):
    """Backward Euler on dx/dt = A x: solve (I - h A) x_new = x at each step."""
    x, h = np.asarray(x0, dtype=float), T / n
    for _ in range(n):
        x = np.linalg.solve(np.eye(len(x)) - h * A, x)
    return x

A_stiff = np.diag([-50.0, -1.0])               # one fast mode, one slow mode
x0_stiff = np.array([1.0, 1.0])
T = 1.0
print(f'exact at T = 1: fast {np.exp(-50):.1e}, slow {np.exp(-1):.4f}')
print(f'{"h":>5} {"fwd fast":>10} {"fwd slow":>9} {"bwd fast":>10} {"bwd slow":>9}')
for n in [10, 20, 25, 50, 100]:
    fwd = euler(lambda x: A_stiff @ x, x0_stiff, T, n)
    bwd = backward_euler_linear(A_stiff, x0_stiff, T, n)
    print(f'{T / n:5.2f} {fwd[0]:10.1e} {fwd[1]:9.4f} {bwd[0]:10.1e} {bwd[1]:9.4f}')
```

At $h=0.1$ both methods have the slow mode within about $5\%$ of the truth
($0.349$ and $0.386$ against $0.368$), accurate enough for many purposes.
Forward Euler nonetheless returns $4^{10}\approx10^6$ for the fast component,
whose true value is $10^{-22}$. At $h=0.05$ its factor is the opening's
$-1.5$, applied twenty times. At $h=0.04$ the factor is $-1$, and the fast
component flips sign at every step and never shrinks. (The zero in the row
$h=0.02$ is exact: there $1-50h=0$, and one step removes the fast mode.)
Forward Euler needs $h<0.04$, a step at which its slow mode is already within
about $2\%$. We asked for $5\%$, and stability made us compute $2\%$.

Backward Euler is stable at every step size. Its slow-mode error is the
$O(h)$ error of a first-order method, so stability does not bring accuracy.

#### Stability Regions <a id="stability-regions" name="stability-regions"></a>

Forward Euler has a step-size limit and backward Euler has none. Where do
other methods stand? A plot of the $z$ plane shows all of them at once. The
**stability region** of a method is the set $\{z:|R(z)|<1\}$ where its update
decays. A method is **A-stable** if its region contains the whole open left
half-plane $\operatorname{Re}z<0$: it makes every decaying mode decay,
whatever the step (Dahlquist, 1963). Backward Euler is A-stable, since
its region is everything outside the closed unit disc around $+1$.

[Figure: Stability regions in the complex plane of $z = h\lambda$ for the test…](#fig_mdl-dyn-stability-regions) marks the examples. The opening's
step $h=0.05$ on $\dot x=-50x$ is the point $z=-2.5$, outside Euler's disc,
and $h=0.01$ is $z=-0.5$, inside. The spiral, with $\lambda=-0.5\pm\mathrm i$,
gives $|1+z|^2=(1-h/2)^2+h^2$, which is below $1$ if and only if $h<0.8$; at
$h=0.8$ its two points $-0.4\pm0.8\,\mathrm i$ lie on the circle. A pure
rotation puts $z$ on the imaginary axis, which touches Euler's disc only at
the origin, so forward Euler makes an undamped oscillation grow at every
step size (Exercises [Rotating modes](#ex_mdl-odes-solvers-rotating-modes) and
[Exercise: Symplectic Euler and splitting](#ex_mdl-odes-solvers-symplectic-euler)). The exact step $e^{z}$ of
[Linear Systems with an Input](#subsec_mdl-ode-driven-linear) has modulus below one on the whole
left half-plane, which is the behaviour backward Euler imitates and forward
Euler does not.

![Stability regions in the complex plane of $z = h\lambda$ for the test equation $\dot{y} = \lambda y$; a decaying mode sits in the left half-plane. Forward Euler decays only inside the disc $\lvert 1 + z \rvert < 1$, whose real slice is $-2 < h\lambda < 0$; RK4 enlarges it to a lobed region reaching $\approx -2.79$ on the real axis; backward Euler is stable everywhere except the disc around $+1$, in particular on the entire left half-plane, which is A-stability. The marked points are the opening's $h=0.05$ step, its $h=0.01$ step, and the spiral at $h=0.8$, on the edge of Euler's disc.](img/mdl-dyn-stability-regions.svg)

<a id="fig_mdl-dyn-stability-regions" name="fig_mdl-dyn-stability-regions"></a>

No explicit Runge--Kutta method is A-stable, however many stages it has. Its
$R$ is a polynomial (Exercise [Rotating modes](#ex_mdl-odes-solvers-rotating-modes)),
and a polynomial other than a constant grows without bound as $z$ runs out
along the negative real axis. Higher order therefore does not cure
stiffness. RK4's region ends on the real axis at $z=-2.79$, the negative
root of $R_{\textrm{RK4}}(z)=1$. On the bowl's equation it allows
$h<2.79/50=0.056$ where Euler allows $0.04$, and it reads the field four
times per step. This is why implicit methods are kept for stiff fields,
while explicit ones are the default everywhere else. The stiff field that
readers of this book meet most often is the gradient of a loss whose
curvature is large in some directions and small in others.

### Gradient Descent as a Solver <a id="sec_mdl-gd-as-solver" name="sec_mdl-gd-as-solver"></a>

The opening treated one coordinate. With several, the same factor appears
once per eigenvalue of the Hessian. Moving downhill continuously on a loss
$\mathcal L$, always along the negative gradient, is the **gradient flow**

$$
\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x}),
$$

a field that vanishes at the critical points of $\mathcal L$ and along
whose trajectories the loss only falls:
$\tfrac{d}{dt}\mathcal L(\mathbf{x}(t)) = \nabla \mathcal L^\top \dot{\mathbf{x}} = -\|\nabla \mathcal L\|^2 \le 0$.
Gradient descent with learning rate $\eta$,
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla \mathcal L(\mathbf{x}_k)$,
is forward Euler [Eq. 38.2.1](#eq_mdl-ode-euler-update) on this flow with $h = \eta$.

[Section 35.1](32_chapter_mdl-optimization.md#sec_mdl-gradient-based-optimization) derives the learning-rate
ceiling $\eta<2/\lambda_{\max}(\mathbf H)$ on a quadratic with Hessian
$\mathbf H$ and studies the speed below it. We do not repeat the study of
the speed. The ceiling we derive once more, in three arrows, because the
route is what the solver view adds. Write
$\boldsymbol\delta=\mathbf x-\mathbf x^\star$ for the displacement from a
minimum $\mathbf x^\star$ with Hessian $\mathbf H$. Near the minimum the flow
linearizes, and each eigenvalue $\lambda_i$ of $\mathbf H$ becomes a
decaying mode with rate $-\lambda_i$, a copy of the test equation:

$$
\begin{aligned}
\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x})
\;\;&\xrightarrow{\textrm{linearize}}\;\;
\dot{\boldsymbol{\delta}} = -\mathbf H\boldsymbol{\delta} \\
&\xrightarrow{\textrm{Euler}, \, h = \eta}\;\;
\boldsymbol{\delta}_{k+1} = (\mathbf I - \eta \mathbf H)\,\boldsymbol{\delta}_k
\;\;\xrightarrow{\textrm{stability}}\;\;
\eta < \frac{2}{\lambda_{\max}(\mathbf H)} .
\end{aligned}
$$

The learning-rate ceiling is thus the boundary of Euler's stability disc,
reached by the steepest mode at $z=-\eta\lambda_{\max}=-2$. The first arrow
holds the Hessian fixed, and so the ceiling is a statement about a quadratic.
On a network the Hessian moves during training, and a run above the ceiling
often does not blow up: its largest eigenvalue comes back toward $2/\eta$,
and the loss keeps falling over the long run, though not at every step
([The Edge of Stability](32_chapter_mdl-optimization.md#subsec_mdl-edge-of-stability)).

If this reading is right, the ceiling comes from Euler's method, and another
solver must have another ceiling. Let us test this prediction on the valley
on which [Section 35.1](32_chapter_mdl-optimization.md#sec_mdl-gradient-based-optimization) sweeps the learning
rate, $\mathcal L(\mathbf x)=\tfrac12\mathbf x^\top\mathbf H\mathbf x$ with
$\mathbf H=\mathrm{diag}(10,1)$ (that section lists the flat coordinate
first). Its gradient flow $\dot{\mathbf x}=-\mathbf H\mathbf x$ has a steep
mode with rate $-10$ and a flat one with rate $-1$. From $(1,1)$ we take
$100$ steps of size $\eta$ with three solvers. Forward Euler is gradient descent, with its ceiling at
$2/10=0.2$. RK4 reads the gradient four times per step, and since its region
reaches $-2.79$ on the real axis ([Figure: Stability regions in the complex plane of $z = h\lambda$ for the test…](#fig_mdl-dyn-stability-regions)),
its ceiling should be $0.279$. Backward Euler,
$\mathbf x_{k+1}=(\mathbf I+\eta\mathbf H)^{-1}\mathbf x_k$, should have none.
For each run the cell prints the factors by which one step multiplies the two
modes, $R(-10\eta)$ and $R(-\eta)$, and the length of the iterate after the
$100$ steps. The factors are measured, by applying one step to the identity
matrix.

<a id="mdl-odes-solvers-gradient-descent-is-a-solver" name="mdl-odes-solvers-gradient-descent-is-a-solver"></a>

```python
H = np.diag([10.0, 1.0])                       # Hessian of L(x) = x^T H x / 2
flow = lambda x: -H @ x                        # the gradient flow
solvers = {                                    # n steps of size eta on the flow
    'forward Euler': lambda x0, eta, n: euler(flow, x0, n * eta, n),
    'RK4': lambda x0, eta, n: rk4(flow, x0, n * eta, n),
    'backward Euler': lambda x0, eta, n: backward_euler_linear(-H, x0, n * eta, n)}
print(f'{"solver":<15}{"eta":>6}{"steep factor":>14}{"flat factor":>13}{"||x_100||":>12}')
for name, eta in [('forward Euler', 0.19), ('forward Euler', 0.21), ('RK4', 0.27),
                  ('RK4', 0.29), ('backward Euler', 0.25), ('backward Euler', 25)]:
    steep, flat = np.diag(solvers[name](np.eye(2), eta, 1))  # one step's matrix
    x_100 = solvers[name](np.array([1.0, 1.0]), eta, 100)
    print(f'{name:<15}{eta:6.2f}{steep:14.3f}{flat:13.3f}{np.linalg.norm(x_100):12.1e}')
```

Each solver has its own ceiling, where its stability region ends. Forward
Euler converges at $\eta=0.19$, with a steep factor of $-0.9$, and diverges
at $\eta=0.21$, with $-1.1$. RK4 still converges at $\eta=0.27$ and diverges
at $0.29$. Backward Euler converges at $\eta=0.25$, above the ceiling of
gradient descent, and at $\eta=25$, far above both, where its factors are
$0.004$ and $0.038$ and a hundred steps leave nothing measurable of the
iterate. The opening asked what the problem is, if it is not the loss. The
answer is that the ceiling is a quotient. The loss supplies its denominator,
$\lambda_{\max}$, and the solver supplies its numerator, which is $2$ for
forward Euler and $2.79$ for RK4. Backward Euler has no ceiling at all.

Should we then train with RK4? No. Its ceiling is $1.4$ times higher and its
step takes four gradients, so each gradient advances the flow by at most
$0.07$, against $0.2$ for gradient descent. The extra gradients serve to
follow the path of the gradient flow more closely, and an optimizer has no
use for the path. It wants the place where the path ends. Nor is leaving the
path only an error. To second order in $\eta$ the iterates of gradient
descent follow the flow of a modified loss that penalizes large gradients,
so the error that Euler makes as a solver acts as a regularizer (Exercise
[Implicit gradient regularization](#ex_mdl-odes-solvers-implicit-gradient-regularization)).

The two methods also fail differently. Euler's steep factor leaves the
stable range through $-1$, and the iterate jumps across the valley floor to
land higher each time. RK4's factor is positive on the whole real axis and
leaves through $+1$: at $\eta=0.29$ it is $1.187$, and the iterate walks
away from the minimum without once changing sign. The zigzag, too, belongs
to Euler's method. Momentum, the usual remedy for it, solves a different
equation: Polyak's heavy ball discretizes
$m\ddot{\mathbf x}+c\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$, the motion
of a ball with mass and friction (Polyak, 1964) (Exercise
[Heavy ball as a discretized ODE](#ex_mdl-odes-solvers-heavy-ball-ode)).

Backward Euler only improves as the step grows, since its factors
$1/(1+\eta\lambda_i)$ shrink. The catch is the solve. Its step
$\mathbf x_{k+1}=\mathbf x_k-\eta\nabla\mathcal L(\mathbf x_{k+1})$ says that
the gradient of
$\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$ vanishes at
$\mathbf x_{k+1}$, which for a convex loss makes it the proximal step
$\mathrm{prox}_{\eta\mathcal L}(\mathbf x_k)$ of
[Soft-Thresholding and the Proximal Operator](32_chapter_mdl-optimization.md#subsec_mdl-proximal-operators), applied to the loss itself. On our
quadratic that is one linear system. On a network it is an optimization
problem of its own at every step, and for large $\eta$ it is the problem we
set out to solve.

The valley is the stiff system of [Stiffness and Implicit Methods](#sec_mdl-stiffness-implicit) in a
milder form, with rates $10$ and $1$ in place of $50$ and $1$, and $\eta$ in
place of $h$. At any $\eta<0.2$ the flat factor $1-\eta$ of gradient descent
stays above $0.8$ (the table prints $0.81$ at $\eta=0.19$), so the flat
direction loses less than a fifth of its length per step, however well the
steep one does. In general it loses less than the fraction
$2\lambda_{\min}/\lambda_{\max}$, which is a five-hundredth for a condition
number of $1000$. Stability fixes $\eta$ through $\lambda_{\max}$, and
$\lambda_{\min}$ then sets the speed, so the condition number of the Hessian
is the stiffness of the gradient flow. On a quadratic, a diverging learning
rate is a solver instability.

We knew the eigenvalues of every field in this section before we took the
first step, because we had written the field down ourselves. A field that is
a network comes with no such list. [Section 38.3](#sec_mdl-neural-odes-cnf) takes a
learned field as the model itself, with layers for Euler steps, and asks how
such a model is trained and what it does to a probability density.

### Summary <a id="summary-2" name="summary-2"></a>

A numerical solver replaces a trajectory by steps, and two properties judge
it. Its order $p$ says how fast the error falls with the step: a local error
$O(h^{p+1})$ accumulates to a global error $O(h^p)$, with $p=1$ for Euler and
$p=4$ for RK4. Its stability region says which steps do not blow up: forward
Euler needs $|1+h\lambda|<1$, backward Euler is stable on the whole left
half-plane and solves an equation at every step, and a system is stiff when
a fast mode that has long decayed still sets the step. On a linear field
both properties are read from the stability function $R(h\lambda)$, the
factor by which one step multiplies a mode. Gradient descent is forward
Euler on $\dot{\mathbf x}=-\nabla\mathcal L$, so its ceiling
$\eta<2/\lambda_{\max}(\mathbf H)$ is the edge of Euler's region, and
ill-conditioning is stiffness.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_mdl-odes-solvers-adaptive-steps" name="ex_mdl-odes-solvers-adaptive-steps"></a>[code] **Adaptive step size.** ● An embedded pair estimates the local
   error from two methods of different order. The simplest pair uses the
   stages $\mathbf{k}_1 = \mathbf{f}(\mathbf{x})$ and
   $\mathbf{k}_2 = \mathbf{f}(\mathbf{x} + h\mathbf{k}_1)$ of Heun's method:
   the Euler value $\mathbf{x} + h\mathbf{k}_1$ and the Heun value
   $\mathbf{x} + \tfrac{h}{2}(\mathbf{k}_1 + \mathbf{k}_2)$ differ by
   $\Delta = \tfrac{h}{2}\|\mathbf{k}_2 - \mathbf{k}_1\|$. A controller
   accepts the step, keeping the Heun value, when $\Delta \le \texttt{tol}$,
   and in either case continues with the step size

   $$
   h \leftarrow h \min\!\Big(2,\ \max\!\big(0.2,\ 0.9\sqrt{\texttt{tol}/\Delta}\,\big)\Big).
   $$

    1. Which order of the local error does the exponent $1/2$ assume?
    1. Implement the controller, starting from $h = 0.1$ and shortening the
       last step so that it ends at $T$. Integrate the spiral field `f` from
       `x0` to $T = 2$ for $\texttt{tol} = 10^{-2}, 10^{-3}, \ldots, 10^{-6}$.
       Count the field evaluations, including those of rejected steps, and
       compare the error with the exact endpoint `x_true`. How does the
       number of evaluations scale with $\texttt{tol}$?
    1. Integrate the field of `A_stiff` from $(1, 1)$ to $T = 10$ with
       $\texttt{tol} = 10^{-3}$ and plot the accepted step sizes against
       time. At which value do they settle after the fast mode has decayed?
       Explain this value with Heun's stability function
       $1 + z + z^2/2$ from [Eq. 38.2.4](#eq_mdl-ode-stability-function).

1. <a id="ex_mdl-odes-solvers-rotating-modes" name="ex_mdl-odes-solvers-rotating-modes"></a>**Rotating modes.** ● The stiff example has real eigenvalues. A complex
   eigenvalue $\lambda$ enters through $z = h\lambda$, the coordinate of
   [Figure: Stability regions in the complex plane of $z = h\lambda$ for the test…](#fig_mdl-dyn-stability-regions), and its imaginary part can decide
   whether a step is stable.
    1. For the spiral field of [Figure: An ODE as a velocity field](#fig_mdl-dyn-ode-field), with
       eigenvalues $-0.5 \pm \mathrm i$, the text found that forward Euler
       decays for $h < 0.8$. Find the largest such step for Heun's method
       from its stability function in [Eq. 38.2.4](#eq_mdl-ode-stability-function)
       (the condition is a cubic in $h$; solve it numerically), and for RK4.
       Heun's method reads the field twice per step and RK4 four times.
       Which of the three methods covers the most time per field evaluation
       without growing?
    1. For the rotational field
       $\dot{\mathbf{x}} = \left(\begin{smallmatrix}0&-b\\b&0\end{smallmatrix}\right)\mathbf{x}$,
       show that forward Euler multiplies $\|\mathbf{x}\|$ by
       $\sqrt{1 + h^2 b^2}$ per step and that backward Euler divides it by the
       same factor. By which factor does each method change $\|\mathbf{x}\|$
       over one revolution, that is $2\pi/(hb)$ steps, when $hb = 0.1$?
    1. The stability function of RK4 is the last formula in
       [Eq. 38.2.4](#eq_mdl-ode-stability-function), and its square modulus on the
       imaginary axis decides rotation. Show that
       $|R(\mathrm iy)|^2 = 1 - y^6/72 + y^8/576$ for real $y$, and find the
       range of $hb$ for which RK4 does not amplify the rotation.
    1. An explicit Runge--Kutta method with $s$ stages computes
       $\mathbf{k}_i = \mathbf{f}\big(\mathbf{x}_n + h\sum_{j<i} a_{ij}\mathbf{k}_j\big)$
       for $i = 1, \ldots, s$ and
       $\mathbf{x}_{n+1} = \mathbf{x}_n + h\sum_{i} b_i\mathbf{k}_i$, as RK4
       does in [Eq. 38.2.3](#eq_mdl-ode-rk4-update). Show that its stability
       function is a polynomial in $z$ of degree at most $s$. Why does this
       rule out A-stability for explicit methods?

1. <a id="ex_mdl-odes-solvers-stiff-newton" name="ex_mdl-odes-solvers-stiff-newton"></a>[code] **Implicit steps on a stiff nonlinear field.** ● The text's stiff
   system is linear and diagonal, so each backward-Euler step was one linear
   solve. Take instead the damped pendulum
   $\dot\phi=\omega$, $\dot\omega=-\sin\phi-c\,\omega$ of
   [Linearization at Fixed Points](#subsec_mdl-ode-linearization) with the heavy damping $c=50$, from
   $(\phi,\omega)=(1,0)$ to $T=2$.
    1. Compute the eigenvalues of its Jacobian
       $\mathbf J(\phi,\omega)=\left(\begin{smallmatrix}0&1\\-\cos\phi&-c\end{smallmatrix}\right)$
       at the bottom, $(0,0)$, and the step-size limits of forward Euler and
       RK4 that they imply.
    1. Show that after the fast transient the motion nearly satisfies
       $\dot\phi=-\sin\phi/c$, and compute $\phi(2)$ from this
       one-dimensional equation.
    1. One backward-Euler step solves
       $\mathbf g(\mathbf y)=\mathbf y-\mathbf x_n-h\mathbf f(\mathbf y)=\mathbf 0$
       for $\mathbf y=\mathbf x_{n+1}$. Write Newton's iteration
       $\mathbf y\leftarrow\mathbf y-(\mathbf I-h\mathbf J(\mathbf y))^{-1}\mathbf g(\mathbf y)$
       for it, and implement backward Euler with three Newton iterations per
       step, started from $\mathbf x_n$.
    1. Run forward Euler, RK4 and backward Euler with $n=20$, $33$, $36$ and
       $100$ equal steps ($h=0.1$, $0.061$, $0.056$ and $0.02$), against a
       reference computed with `rk4` and $2^{16}$ steps. Which runs blow up,
       and do the limits of part a predict them? Then find for each method
       the smallest $n$ with an endpoint error below $10^{-4}$, and count
       the field and Jacobian evaluations it takes. For which method does
       accuracy set $n$, and for which does stability?

1. <a id="ex_mdl-odes-solvers-symplectic-euler" name="ex_mdl-odes-solvers-symplectic-euler"></a>[code] **Symplectic Euler and splitting.** ● The harmonic oscillator
   $\dot q=p$, $\dot p=-q$ conserves $q^2+p^2$. Forward Euler spirals out of
   its circular orbits and backward Euler spirals in. The *symplectic Euler*
   update advances $q$ with the old $p$ and then $p$ with the new $q$:
   $q_{n+1}=q_n+hp_n$, $p_{n+1}=p_n-hq_{n+1}$.
    1. Write the update as a matrix $\mathbf S_h$ acting on $(q,p)$ and show
       that $\det\mathbf S_h=1$ for every $h$, so the update preserves area as
       the exact flow does, while forward Euler's matrix has determinant
       $1+h^2$.
    1. Show that the eigenvalues of $\mathbf S_h$ are distinct and lie on the
       unit circle if and only if $0<h<2$. What happens at $h=2$ and for
       $h>2$?
    1. Show that $q^2+p^2+hqp$ is conserved exactly by the update. What does
       its level set through $(1,0)$ look like, and how far from the origin
       can the computed orbit get at $h=0.5$ and at $h=1$? (Hint: the axes of
       the quadratic form have lengths in the ratio
       $\sqrt{(2+h)/(2-h)}$.)
    1. Integrate from $(1,0)$ to $T=200$ with forward Euler, backward Euler
       and symplectic Euler at $h=0.1$ and $h=1$, and report the largest and
       smallest $\|(q,p)\|$ along each run.
    1. The update is the exact flow of $\dot q=p$ with $p$ frozen, for time
       $h$, followed by the exact flow of $\dot p=-q$ with $q$ frozen. Write
       the two generators $\mathbf P$ and $\mathbf Q$, whose sum is the
       oscillator's matrix, compute $e^{h\mathbf P}$, $e^{h\mathbf Q}$ and
       $e^{h(\mathbf P+\mathbf Q)}$, and show that
       $e^{h\mathbf Q}e^{h\mathbf P}=\mathbf S_h$ differs from
       $e^{h(\mathbf P+\mathbf Q)}$ by terms of order $h^2$. The spiral's
       closed form in [Section 38.1](#sec_mdl-odes-solvers) split an exponential
       without any error. Which property that it used fails here? The
       symmetric splitting
       $e^{h\mathbf Q/2}e^{h\mathbf P}e^{h\mathbf Q/2}$ is the *leapfrog*
       integrator of Hamiltonian Monte Carlo (Neal, 2011); what is its
       order?

1. <a id="ex_mdl-odes-solvers-implicit-gradient-regularization" name="ex_mdl-odes-solvers-implicit-gradient-regularization"></a>[code] **Implicit gradient regularization.** ●● Gradient descent is
   forward Euler on the gradient flow ([Gradient Descent as a Solver](#sec_mdl-gd-as-solver)), so
   each step leaves the flow of $\mathcal L$ by $O(\eta^2)$. Backward error
   analysis looks for a modified field
   $\tilde{\mathbf{f}} = \mathbf{f} + \eta\mathbf{f}_1$ whose exact
   time-$\eta$ flow agrees with one Euler step up to $O(\eta^3)$.
   Barrett & Dherin (2021) find that for gradient descent this field is
   again a gradient field, of the modified loss

   $$
   \tilde{\mathcal L}(\mathbf{x}) = \mathcal L(\mathbf{x}) + \frac{\eta}{4}\|\nabla \mathcal L(\mathbf{x})\|^2 .
   $$

    1. Expand the exact flow of $\tilde{\mathbf{f}}$ over time $\eta$ to
       second order, and show that
       $\mathbf{f}_1 = -\tfrac12(\partial\mathbf{f}/\partial\mathbf{x})\,\mathbf{f}$.
       Derive $\tilde{\mathcal L}$ for $\mathbf{f} = -\nabla \mathcal L$.
       Which regions of parameter space does the added term penalize?
    1. For $\mathcal L(x) = \tfrac{\lambda}{2}x^2$ with $0 < \eta\lambda < 1$,
       show that the iterates of gradient descent lie exactly on the gradient
       flow of $\tfrac{\tilde{\lambda}}{2}x^2$ with
       $\tilde{\lambda} = -\log(1 - \eta\lambda)/\eta$. Expand
       $\tilde{\lambda}$ in $\eta$ and compare it with the curvature of
       $\tilde{\mathcal L}$.
    1. Gradient descent on this quadratic still converges for
       $1 < \eta\lambda < 2$, with iterates that alternate in sign.
       Trajectories of a scalar autonomous field with a Lipschitz constant
       cannot cross, so the time-$\eta$ map of such a field preserves order.
       Conclude that no such field takes the values of the iterates at the
       times $k\eta$. For a quadratic with Hessian $\mathbf H$ in $d$
       dimensions, show that for every starting point with a component along
       the top eigenvector, the iterates lie on the flow of no gradient field
       $-\nabla\big(\tfrac12\mathbf{x}^\top\tilde{\mathbf H}\mathbf{x}\big)$
       once $\eta \ge 1/\lambda_{\max}(\mathbf H)$.
    1. For $\mathcal L(x) = x^4/4 + x^2/2$ and $x_0 = 1.5$, run gradient
       descent to $T = 1$ with $\eta = 0.1, 0.05, 0.025, 0.0125$. Compute the
       gradient flows of $\mathcal L$ and of $\tilde{\mathcal L}$ to $T = 1$
       with `rk4` and many steps, the latter separately for each $\eta$. Fit
       the slopes of the two endpoint errors of gradient descent against
       $\eta$.

1. <a id="ex_mdl-odes-solvers-heavy-ball-ode" name="ex_mdl-odes-solvers-heavy-ball-ode"></a>**Heavy ball as a discretized ODE.** ● Heavy-ball momentum
   $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla \mathcal L(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$
   discretizes the equation
   $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x})$
   of a ball with mass $m$ and friction $c$.
    1. Replace $\ddot{\mathbf{x}}(t_k)$ by the central difference
       $(\mathbf{x}_{k+1} - 2\mathbf{x}_k + \mathbf{x}_{k-1})/h^2$ and
       $\dot{\mathbf{x}}(t_k)$ by the backward difference
       $(\mathbf{x}_k - \mathbf{x}_{k-1})/h$. Show that the result is the
       heavy-ball update, and express $\eta$ and $\beta$ through $m$, $c$,
       and $h$.
    1. For $\mathcal L(x) = \tfrac{\lambda}{2}x^2$ the ODE is a damped
       oscillator, critically damped at $c = 2\sqrt{m\lambda}$. Express this
       condition through $\eta$, $\beta$, and $\lambda$. The heavy-ball
       recurrence is critically damped when its characteristic polynomial
       $z^2 - (1 + \beta - \eta\lambda)z + \beta$ has a double root. Find the
       corresponding $\beta$ and compare the two conditions for small
       $\eta\lambda$.
    1. The heavy-ball recurrence on this quadratic converges if and only if
       $0 < \eta\lambda < 2(1 + \beta)$ for $0 \le \beta < 1$ (Exercise
       [Edge of stability with momentum](32_chapter_mdl-optimization.md#ex_mdl-gradient-based-optimization-edge-of-stability-momentum)a
       of [Section 35.1](32_chapter_mdl-optimization.md#sec_mdl-gradient-based-optimization) asks for the proof).
       Translate the condition into one on $h$, $m$, $c$, and $\lambda$. The
       ODE decays for every $\lambda > 0$, but its discretization does not.
       What is the largest stable step $h$ as $c \to 0$, in terms of the
       angular frequency $\sqrt{\lambda/m}$ of the oscillator? Which
       eigenvalue of the Hessian of an ill-conditioned quadratic sets the
       step limit?

[Discussions](https://d2l.discourse.group/t/36897)

## Neural ODEs, Adjoints, and Continuous Flows <a id="sec_mdl-neural-odes-cnf" name="sec_mdl-neural-odes-cnf"></a>

A residual block adds a correction to its input, and so does a step of
Euler's method ([Section 38.2](#sec_mdl-euler-runge-kutta)). If a residual network
([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)) is a numerical solution of a differential equation,
what do we gain by taking the equation itself as the model, and what does it
cost?

Generative modelling gives one answer. Maximum likelihood needs the density
of what a model produces. A normalizing flow is a network that can be
inverted, so that this density follows from the change-of-variables formula.
The formula asks for the determinant of the network's Jacobian at every
sample, a matrix with $3072$ rows for a colour image of $32\times32$ pixels.
In continuous time the determinant turns into a trace, and the trace can be
estimated with one backward pass.

A *Neural ODE* (Chen et al., 2018) takes the equation
itself as the model: a differential equation
$\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ whose field
is a network and whose solution at a final time is the output. Training it
and computing its density each come down to integrating one more equation
beside the state. For training it is the *adjoint* equation, which optimal
control developed in the 1950s to ask how the cost of a trajectory changes
with its controls (Pontryagin et al., 1962). For
the density it is an integral of the Jacobian's trace.

Compared with a residual stack, the model gains an invertible map, a step
count that is no longer part of the model, a gradient that needs no stored
activations, and a computable density. Each gain has a catch, and this
section measures all four: a flow on the line cannot swap two points, a
trained field is tied to its solver, the gradient computed without stored
states drifts, and the cheap trace is noisy.

We train such a model through a solver, derive the adjoint, and follow a
density along the flow. The results to carry away are the adjoint equations
and the trace rule [Eq. 38.3.8](#eq_mdl-ode-instant-cov), on which the likelihoods
of diffusion models rest; a reader who wants only the second can begin at
[Continuous Normalizing Flows](#sec_mdl-continuous-normalizing-flows). Nothing later builds on the
subsection on memory and drift.

<a id="mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-2" name="mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-2"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

The cells below train through the Euler and RK4 steps of
[Section 38.2](#sec_mdl-euler-runge-kutta): the loop `solve` takes $N$ of them, of
size $T/N$, and a negative $T$ runs the field backward. The check of the
adjoint, further down, uses the spiral $\mathbf A$, its start
$\mathbf{x}_0$ and the matrix exponential
$e^{\mathbf Cs}=\mathbf Ve^{\boldsymbol\Lambda s}\mathbf V^{-1}$ of
[Section 38.1](#sec_mdl-odes-solvers).

<a id="mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-1" name="mdl-neural-odes-neural-odes-adjoints-and-continuous-flows-1"></a>

```python
rng = np.random.default_rng()
A = np.array([[-0.5, -1.0], [1.0, -0.5]])      # spiral sink: eigenvalues -0.5 +- i
x0 = np.array([2.0, 0.0])

def expm_eig(C, s):
    """e^{Cs} via the eigendecomposition C = V diag(mu) V^{-1}."""
    mu, V = np.linalg.eig(C)
    return (V @ np.diag(np.exp(mu * s)) @ np.linalg.inv(V)).real

def euler_step(f, x, h):
    """One forward-Euler step of size h for dx/dt = f(x)."""
    return x + h * f(x)

def rk4_step(f, x, h):
    """One classical Runge-Kutta step of size h for dx/dt = f(x)."""
    k1 = f(x)
    k2 = f(x + h / 2 * k1)
    k3 = f(x + h / 2 * k2)
    k4 = f(x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

def solve(step, f, x, T, N):
    """N steps of size T/N from time 0 to time T; T < 0 runs the field backward."""
    for _ in range(N):
        x = step(f, x, T / N)
    return x
```

### Neural ODEs <a id="sec_mdl-neural-odes" name="sec_mdl-neural-odes"></a>

A Neural ODE is what a residual network becomes when its depth turns into
time.

#### From Residual Blocks to a Continuous Model <a id="from-residual-blocks-to-a-continuous-model" name="from-residual-blocks-to-a-continuous-model"></a>

Set a residual block (He et al., 2016) beside a forward-Euler
step of the ODE $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$:

$$
\mathbf{x}_{l+1}=\mathbf{x}_l+\mathbf{f}_{\boldsymbol\theta_l}(\mathbf{x}_l)
\qquad\textrm{and}\qquad
\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,t_n).
$$

<p align="right">(38.3.1)</p>

<a id="eq_mdl-ode-resnet-euler" name="eq_mdl-ode-resnet-euler"></a>

With $h=1$ and $\mathbf{f}(\cdot,t_l)=\mathbf{f}_{\boldsymbol\theta_l}$ the
two updates are the same formula. A ResNet whose blocks have different
weights is therefore a time-dependent field sampled at the layer times and
integrated by Euler's method with unit steps
([Figure: Left: a stack of residual blocks that share one field, each adding…](#fig_mdl-dyn-resnet-as-euler) draws the case in which all blocks
share one field). Its horizon is its depth: ten blocks integrate the field
to time $10$.

![Left: a stack of residual blocks that share one field, each adding the learned branch to an identity skip. Right: the same updates read as forward-Euler steps of size $h=1$, beside the exact flow of the same field, from which they drift.](img/mdl-dyn-resnet-as-euler.svg)

<a id="fig_mdl-dyn-resnet-as-euler" name="fig_mdl-dyn-resnet-as-euler"></a>

To take the limit, fix the horizon $T$, keep one parameter vector
$\boldsymbol\theta$ for all times, and let the steps shrink. In the language
of layers, the network grows deeper while each layer corrects less. (The
field may still depend on $t$: the network takes $t$ as an input, and that
is how one parameter vector serves blocks that differ.) With $N$ steps of
size $h=T/N$ at the times $t_n=nh$,

$$
\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}_{\boldsymbol\theta}(\mathbf{x}_n,t_n),
\qquad
\mathbf{x}_N\;\xrightarrow{\;N\to\infty\;}\;
\mathbf{x}(T)=\mathbf{x}_0+\int_0^T\mathbf{f}_{\boldsymbol\theta}(\mathbf{x}(t),t)\,dt .
$$

<p align="right">(38.3.2)</p>

<a id="eq_mdl-ode-neural-ode" name="eq_mdl-ode-neural-ode"></a>

The convergence is Euler's error bound from
[Section 38.2](#sec_mdl-euler-runge-kutta): for a smooth field that is Lipschitz in
$\mathbf{x}$, the Euler iterate after $N$ steps is within $O(h)$ of the exact
solution. The **Neural ODE** is the limit object: the model whose output is
the solution $\mathbf{x}(T)$ of
$\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ with
$\mathbf{x}(0)=\mathbf{x}_0$. The parameters define the field. The solver
(Euler, RK4, an adaptive method) is a choice made afterwards, which changes
the computed map, its cost and its error, but not the model.

The exact map and the computed map can differ in kind, not only in accuracy.
The field $\dot{x}=-x$ has the exact flow $\Phi_t(x)=e^{-t}x$, a bijection of
$\mathbb{R}$ for every $t$. One Euler step with $h=1$ computes
$x+1\cdot(-x)=0$ and maps every input to zero. The exact map, by contrast,
is a bijection whenever the field is continuous in $t$ and globally
Lipschitz in $\mathbf{x}$: running the field backward from $\mathbf{x}(T)$
is again a problem with exactly one solution, and that solution leads back
to the start ([Existence and Uniqueness](#sec_mdl-ode-existence-uniqueness)).

#### Order Preservation on the Line <a id="subsec_mdl-flow-order" name="subsec_mdl-flow-order"></a>

Invertibility is a gain, but it is also a constraint. Is a Neural ODE at
least as expressive as the residual stack it came from? On the real line it
is not, and a picture shows why. In the $(t,x)$ plane, trajectories
of a Lipschitz field never cross. Two trajectories that swapped $-1$ and $1$
would have to meet on the way (panel (a) of [Figure: (a) On the line, trajectories of a Lipschitz field never cross (here…](#fig_mdl-dyn-flow-order)).

![(a) On the line, trajectories of a Lipschitz field never cross (here $\dot x=-x$), so the time-$T$ map preserves order; the dashed pair that swaps $-1$ and $1$ would need two solutions through one point. (b) The residual step $x+f(x)$ with $f(x)=-2x$ swaps the points in one step: it is an Euler step with $hL=2$, not a flow. (c) One extra dimension removes the obstruction: the rotation by $\pi$ carries $(x,0)$ to $(-x,0)$ along half circles that pass without meeting (colours as in (b)).](img/mdl-dyn-flow-order.svg)

<a id="fig_mdl-dyn-flow-order" name="fig_mdl-dyn-flow-order"></a>

**Proposition (flows on $\mathbb{R}$ preserve order).** *Let $f(x,t)$ be
continuous in $t$ and globally Lipschitz in $x$, and write $\Phi_t(x)$ for
the solution at time $t$ started from $x$ at time $0$. Then for every $T>0$
the map $\Phi_T$ is strictly increasing.*

**Proof.** Let $x<y$ and suppose $\Phi_T(x)\ge\Phi_T(y)$. The function
$g(t)=\Phi_t(y)-\Phi_t(x)$ is continuous with $g(0)>0$ and $g(T)\le0$, so by
the intermediate value theorem $g(s)=0$ for some $s\in(0,T]$: the two
trajectories meet at time $s$ at a point $z$. Now run time backward from $s$.
Both reversed trajectories $\tau\mapsto\Phi_{s-\tau}(x)$ and
$\tau\mapsto\Phi_{s-\tau}(y)$ solve the same initial-value problem
$\dot{w}=-f(w,s-\tau)$, $w(0)=z$, whose field is again Lipschitz. By
Picard--Lindelöf that problem has only one solution, so the two reversed
trajectories coincide, and at $\tau=s$ this says $x=y$, a contradiction.
$\blacksquare$

The proof has one idea, to apply uniqueness backward from the meeting time.
As a consequence, no Neural ODE on $\mathbb{R}$ realizes $x\mapsto-x$: that
map sends $-1$ to $1$ and $1$ to $-1$, which reverses their order.

The residual block $x+f(x)$ with $f(x)=-2x$ does realize it, in one step
(panel (b) of [Figure: (a) On the line, trajectories of a Lipschitz field never cross (here…](#fig_mdl-dyn-flow-order)). That block is the Euler
step with $h=1$ of $\dot{x}=-2x$, whose exact flow $e^{-2t}x$ never reverses
order. The two statements agree because one Euler step $x+hf(x)$ of a field
with Lipschitz constant $L$ is guaranteed to be increasing when $hL<1$: for
$x>y$,

$$
\big(x+hf(x)\big)-\big(y+hf(y)\big)\;\ge\;(x-y)-hL\,(x-y)\;=\;(1-hL)(x-y),
$$

which is positive when $hL<1$. Here $hL=2$, so the step may reverse order.
A finite step is not a flow, and the proposition does not constrain it.

One more dimension removes the obstruction. The rotation field
$\dot{\mathbf{x}}=\mathbf K\mathbf{x}$ of [Section 38.1](#sec_mdl-odes-solvers),
with $\mathbf K=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$,
has the flow $e^{s\mathbf K}=\cos s\,\mathbf{I}+\sin s\,\mathbf K$, which
turns the plane by the angle $s$. Run $\pi$ times as fast, as
$\dot{\mathbf{x}}=\pi \mathbf K\mathbf{x}$, it has the time-one map

$$
\Phi_1=e^{\pi \mathbf K}=\cos\pi\,\mathbf{I}+\sin\pi\,\mathbf K=-\mathbf{I}.
$$

It carries $(x,0)$ to $(-x,0)$ along half circles, and trajectories pass each
other in the plane without meeting (panel (c) of [Figure: (a) On the line, trajectories of a Lipschitz field never cross (here…](#fig_mdl-dyn-flow-order)).
Adding dimensions in this way is called *augmentation*
(Dupont et al., 2019): the input $x$ is embedded as $(x,0)$, the
flow runs in the plane, and the first coordinate is read out. A flow is a
continuous rearrangement of space, and on a line there is no room for two
points to pass.

#### Training Through the Solver <a id="training-through-the-solver" name="training-through-the-solver"></a>

The forward pass of a Neural ODE is a loop of $N$ solver steps. The direct
way to train it is to *discretize, then differentiate*: write the solver into
the computation graph, compute the loss on $\mathbf{x}_N$, and backpropagate
through the unrolled steps. With Euler as the solver the program is a ResNet
of $N$ blocks that share one set of weights, so ordinary automatic
differentiation trains it.

Let us try this on a task that is deliberately easy: carry $64$ points of
the unit circle to the matching points of the ellipse centred at $(1.5,0)$
with semi-axes $1.2$ and $0.4$, a stretch and a shift. The exact flow of the
affine field
$\dot{\mathbf{x}}=\mathrm{diag}(\ln1.2,\ln0.4)\,\mathbf{x}+\mathbf{c}$ does
this without error for a suitable $\mathbf{c}$, so whatever error we find
will not be for want of a solution. Will the trained field still reach the
targets when it is integrated accurately, or only with the ten steps it was
trained with? In the first case training has found a flow, in the second
only a ten-step program.

The field has one hidden layer of $32$ tanh units, the loss is the mean
squared error at the endpoints, and Adam
([Section 35.5](32_chapter_mdl-optimization.md#sec_mdl-adaptive-stochastic-methods)) runs full-batch iterations
$0$ to $400$ at learning rate $0.05$, lowered to $0.005$ for the last
hundred. We train twice from the same initial weights: once through $N=10$
Euler steps of size $h=0.1$, and once through ten steps of RK4, which
evaluates the field four times per step.

<a id="mdl-neural-odes-training-through-the-solver-2" name="mdl-neural-odes-training-through-the-solver-2"></a>

```python
angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
X0_ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)            # circle
X1_ring = np.stack([1.5 + 1.2 * np.cos(angle), 0.4 * np.sin(angle)], axis=1)
solvers = {'Euler': euler_step, 'RK4': rk4_step}
seed = int(rng.integers(2**31))                # one initialization for both solvers
```

With the source circle `X0_ring`, target ellipse `X1_ring`, and shared
initialization `seed` fixed, `train` fits the two-layer `tanh` vector field
`net` by backpropagating through 10 steps of `solve(step, net, X, 1.0, 10)` for
each solver in `solvers`:

<a id="odes-solvers-neural-ode-train" name="odes-solvers-neural-ode-train"></a>

```python
X, Y = torch.tensor(X0_ring).float(), torch.tensor(X1_ring).float()

def train(name, step, seed):
    """Fit the field through 10 steps of one solver, from the given seed."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 2))
    for layer in net[::2]:                     # Glorot-uniform weights, zero biases
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [300], 0.1)  # 0.005 from 300
    losses = []
    for it in range(401):
        loss = ((solve(step, net, X, 1.0, 10) - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 200 == 0:
            losses.append(loss.item())
    print(f'{name}-trained: loss', ', '.join(f'{l:.1e}' for l in losses),
          'at iterations 0, 200, 400')
    return net

trained = {name: train(name, step, seed) for name, step in solvers.items()}
```

Both losses fall from order one to below $10^{-5}$. Judged by the loss they
were trained on, the two fields are equally good.

Two tests follow. The first puts our question directly: integrate each
trained field with its own solver at $N=100$ and $N=1000$ steps ($Nh=1$
throughout). The larger $N$, the closer the computed map is to the exact
time-one flow of the field. Before running the cell, guess what this does to
the two endpoint errors. The second test is about invertibility, the first
gain on our list. Take the Euler-trained field forward $N$ steps and then
backward $N$ steps, and measure how far the round trip lands from where it
started. An exact flow would return every point to its start.

<a id="mdl-neural-odes-training-through-the-solver-1" name="mdl-neural-odes-training-through-the-solver-1"></a>

```python
dist = lambda P, Q: torch.linalg.vector_norm(P - Q, dim=1).mean().item()
print('   N   Euler-trained   RK4-trained   Euler round trip')
with torch.inference_mode():
    for N in (10, 100, 1000):
        err = [dist(solve(solvers[k], trained[k], X, 1.0, N), Y) for k in solvers]
        fwd = solve(euler_step, trained['Euler'], X, 1.0, N)
        back = solve(euler_step, trained['Euler'], fwd, -1.0, N)
        print(f'{N:4d}   {err[0]:13.1e}   {err[1]:11.1e}   {dist(back, X):16.1e}')
```

Take the round trip first, in the last column. It misses its start by about
$0.055$ at $N=10$, $0.0055$ at $N=100$ and $0.00055$ at $N=1000$, tenfold
less per tenfold more steps. Each pair of a forward and a backward Euler step
leaves a residual of order $h^2$, and $N$ of them add up to $O(h)$, Euler's
order. Running the field backward undoes the exact flow. It undoes the
Euler program only in the limit $h\to0$. An Euler program with $hL<1$ does
have an inverse, since each of its steps is then a bijection (Exercise
[Log-determinant of a residual step](#ex_mdl-odes-solvers-residual-logdet)). But that inverse is made of
implicit steps, not of Euler steps with $-h$.

Now the endpoint errors. At the training step count both fields land within
a few thousandths of their targets. Surprisingly, finer steps make the
Euler-trained field worse: its error *rises* to about $0.02$ and then stops
changing. Training fitted the ten-step program. The exact time-one flow of
that field, which $N=1000$ approximates, lands $0.02$ from the targets,
under $2\%$ of the ellipse's long semi-axis: the field defines a flow close
to its ten-step program, not equal to it.

The RK4-trained field prints the same error at ten, a hundred and a
thousand steps. Ten RK4 steps already compute the flow of so smooth a field
to the digits shown, so fitting the program fitted the flow, and the step
count is free after training. A field trained through a crude solver is a
program; a field trained through an accurate one is a flow.

The accuracy has to be supplied in every iteration, however. Training
through RK4 evaluates the field forty times per iteration and backpropagates
through all forty evaluations; training through Euler, ten times. A hundred
Euler steps or a second-order solver would change the count and nothing else.
The alternative is to take the solver out of training altogether: fit the
field by regression onto targets that are known in closed form, at one field
evaluation per example, so that what is fitted is a flow from the start. This
is how [Section 38.6](#sec_mdl-score-matching-diffusion-flow) and
[Section 38.7](#sec_mdl-flow-matching-transport) learn their fields.

### The Adjoint Method <a id="sec_mdl-adjoint-method" name="sec_mdl-adjoint-method"></a>

Training gave us the gradient of the ten-step program, and the program and
the flow turned out to be different maps. Are their gradients different too?
And can the gradient of the flow be computed at all, when no finite program
computes the flow?

It can, by an idea that reverse-mode differentiation already contains.
Reverse mode carries the derivative of the loss with respect to a layer's
activations backward from layer to layer;
[Backpropagation](31_chapter_mdl-calculus.md#subsec_mdl-backpropagation) called it the adjoint of a node. The
adjoint method carries the same quantity backward through time, with one
node $\mathbf{x}(t)$ for every instant. Its central object is the
*adjoint state* $\mathbf{a}(t)=\partial\mathcal{L}/\partial\mathbf{x}(t)$,
the gradient of the loss with respect to the state at time $t$, and it
turns out to obey a linear differential equation of its own.

#### The Scalar Case <a id="the-scalar-case" name="the-scalar-case"></a>

Before the general statement we work one example to the end, an example in
which every quantity has a closed form. Take $\dot{x}=\theta x$ with
$x(0)=x_0$ and the loss $\mathcal{L}=\tfrac12x(T)^2$ on the endpoint.
Directly,
$x(T)=e^{\theta T}x_0$, so $\partial x(T)/\partial\theta=T\,x(T)$ and

$$
\frac{\partial\mathcal{L}}{\partial\theta}=x(T)\,\frac{\partial x(T)}{\partial\theta}=T\,x(T)^2 .
$$

With $\theta=T=x_0=1$ this is $e^2=7.389$.

The adjoint reaches the same number by another route. A nudge $\delta$ to
the state at time $t$ grows to $e^{\theta(T-t)}\delta$ by time $T$ and
changes the loss by $x(T)\,e^{\theta(T-t)}\delta$, so
$a(t)=e^{\theta(T-t)}x(T)$. This adjoint solves the ODE $\dot{a}=-\theta a$
backward from the final value $a(T)=x(T)$, which is the derivative of the
loss $\ell(x)=\tfrac12x^2$ at $x(T)$. A change $\delta\theta$ of the
parameter alters the velocity by $x(t)\,\delta\theta$ at every instant,
since $\partial f/\partial\theta=x$, and the adjoint converts each of these
nudges into a change of the loss. Summing over time,

$$
\int_0^T a(t)\,\frac{\partial f}{\partial\theta}\,dt
=\int_0^T e^{\theta(T-t)}x(T)\;e^{\theta t}x_0\,dt
=\int_0^T x(T)^2\,dt
=T\,x(T)^2 .
$$

<p align="right">(38.3.3)</p>

<a id="eq_mdl-ode-scalar-adjoint" name="eq_mdl-ode-scalar-adjoint"></a>

The integrand is constant: $x$ grows forward, $a$ shrinks by the same factor
when read forward, and their product stays at $x(T)^2$
([Figure: The scalar adjoint for $\dot x=\theta x$ at $\theta=1$, $x_0=1$…](#fig_mdl-dyn-adjoint-timeline)). The gradient is the area under it.

![The scalar adjoint for $\dot x=\theta x$ at $\theta=1$, $x_0=1$, $T=1$: the state grows forward, the adjoint is integrated backward from the loss gradient $a(1)=x(1)$, and their product is constant; the parameter gradient is the shaded area, $Tx(T)^2=e^2$.](img/mdl-dyn-adjoint-timeline.svg)

<a id="fig_mdl-dyn-adjoint-timeline" name="fig_mdl-dyn-adjoint-timeline"></a>

#### The Adjoint Equations <a id="the-adjoint-equations" name="the-adjoint-equations"></a>

The general case keeps the shape of the scalar one: an adjoint that runs
backward from the gradient of the loss, and a parameter gradient that
integrates the adjoint against $\partial\mathbf{f}/\partial\boldsymbol\theta$.

**Proposition (the adjoint equations).** *Let $\mathbf{f}$ be continuously
differentiable in $\mathbf{x}$ and $\boldsymbol\theta$, let $\mathbf{x}(t)$
solve $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},\boldsymbol\theta,t)$ (the
field $\mathbf{f}_{\boldsymbol\theta}$, with its parameters written as an
argument) on $[0,T]$ from a fixed $\mathbf{x}(0)$, and let
$\mathcal{L}=\ell(\mathbf{x}(T))$ for a differentiable $\ell$. Then the
adjoint state satisfies the linear ODE*

$$
\dot{\mathbf{a}}(t) = -\left(\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right)^{\!\top}\! \mathbf{a}(t),
\qquad
\mathbf{a}(T) = \nabla \ell(\mathbf{x}(T)),
$$

<p align="right">(38.3.4)</p>

<a id="eq_mdl-ode-adjoint" name="eq_mdl-ode-adjoint"></a>

*integrated backward from $T$, and the parameter gradient is the integral*

$$
\frac{\partial \mathcal{L}}{\partial \boldsymbol\theta}
= \int_0^T \left(\frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\right)^{\!\top}\! \mathbf{a}(t)\, dt,
$$

<p align="right">(38.3.5)</p>

<a id="eq_mdl-ode-adjoint-grad" name="eq_mdl-ode-adjoint-grad"></a>

*with both partial derivatives evaluated along the trajectory
$(\mathbf{x}(t),\boldsymbol\theta,t)$* (Chen et al., 2018).

**Proof (variational).** Perturb the parameters by an infinitesimal
$\delta\boldsymbol\theta$. Because $\mathbf{f}$ is $C^1$, the solution is
differentiable in $\boldsymbol\theta$, and the first-order perturbation
$\delta\mathbf{x}(t)$ of the trajectory obeys the *linearization* of the
dynamics (differentiate the ODE in $\boldsymbol\theta$ and use the chain
rule):

$$
\delta\dot{\mathbf{x}}
= \frac{\partial \mathbf{f}}{\partial \mathbf{x}}\,\delta\mathbf{x}
+ \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\,\delta\boldsymbol\theta,
\qquad
\delta\mathbf{x}(0) = \mathbf{0}.
$$

Define $\mathbf{a}(t)$ by the backward ODE [Eq. 38.3.4](#eq_mdl-ode-adjoint) and
differentiate the pairing $\mathbf{a}^\top\delta\mathbf{x}$:

$$
\begin{aligned}
\frac{d}{dt}\left(\mathbf{a}^\top \delta\mathbf{x}\right)
&= \dot{\mathbf{a}}^\top \delta\mathbf{x} + \mathbf{a}^\top \delta\dot{\mathbf{x}} \\
&= -\mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \mathbf{x}}\,\delta\mathbf{x}
+ \mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \mathbf{x}}\,\delta\mathbf{x}
+ \mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\,\delta\boldsymbol\theta
= \mathbf{a}^\top \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\,\delta\boldsymbol\theta .
\end{aligned}
$$

The state-coupling terms cancel, and the adjoint ODE was defined so that
they would. Integrate from $0$ to $T$, using
$\delta\mathbf{x}(0)=\mathbf{0}$ at the left endpoint:

$$
\mathbf{a}(T)^\top \delta\mathbf{x}(T)
= \int_0^T \mathbf{a}(t)^\top \frac{\partial \mathbf{f}}{\partial \boldsymbol\theta}\, dt \;\delta\boldsymbol\theta .
$$

The left side is $\nabla\ell(\mathbf{x}(T))^\top\delta\mathbf{x}(T)=\delta\mathcal{L}$,
the first-order change of the loss; the right side is linear in
$\delta\boldsymbol\theta$ with coefficient [Eq. 38.3.5](#eq_mdl-ode-adjoint-grad).
It remains to identify $\mathbf{a}$ with the adjoint state. Run the same
argument with $\delta\boldsymbol\theta=\mathbf{0}$ and a nudge
$\delta\mathbf{x}(s)$ injected at time $s$: the pairing
$\mathbf{a}^\top\delta\mathbf{x}$ is then constant on $[s,T]$, so
$\delta\mathcal{L}=\mathbf{a}(T)^\top\delta\mathbf{x}(T)=\mathbf{a}(s)^\top\delta\mathbf{x}(s)$,
and the solution of [Eq. 38.3.4](#eq_mdl-ode-adjoint) is
$\partial\mathcal{L}/\partial\mathbf{x}(s)$. $\blacksquare$

The backward ODE is linear in $\mathbf{a}$, with the transposed Jacobian as
its matrix. Each of its steps computes
$\mathbf{a}^\top\partial\mathbf{f}/\partial\mathbf{x}$, one vector--Jacobian
product, which costs one reverse-mode pass through $\mathbf{f}$
([Section 34.5](31_chapter_mdl-calculus.md#sec_mdl-matrix-calculus-autodiff)). The same pass returns
$(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$, the
integrand of the parameter gradient, however many parameters there are. (A
ReLU field is only piecewise $C^1$, so the proposition does not cover it,
although automatic differentiation still differentiates the unrolled solver
piece by piece. Smooth activations such as tanh or GELU satisfy the
hypothesis.)

#### Backpropagation as the Discrete Adjoint <a id="backpropagation-as-the-discrete-adjoint" name="backpropagation-as-the-discrete-adjoint"></a>

Backpropagation through the Euler program can now be set beside the adjoint
ODE, line by line. To keep the formulas short, let the field be autonomous
and write $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ for its
Jacobian. Differentiate the program
$\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,\boldsymbol\theta)$
by the chain rule, with $\mathbf{a}_n=\partial\mathcal{L}/\partial\mathbf{x}_n$.
The Jacobian of one step is $\mathbf{I}+h\mathbf J(\mathbf{x}_n)$, so

$$
\begin{aligned}
\mathbf{a}_n &= \big(\mathbf{I}+h\mathbf J(\mathbf{x}_n)\big)^{\!\top}\mathbf{a}_{n+1},
\qquad
\mathbf{a}_N = \nabla\ell(\mathbf{x}_N), \\
\frac{\partial\mathcal{L}}{\partial\boldsymbol\theta}
&= \sum_{n=0}^{N-1}h\left(\frac{\partial\mathbf{f}}{\partial\boldsymbol\theta}(\mathbf{x}_n)\right)^{\!\top}\mathbf{a}_{n+1}.
\end{aligned}
$$

<p align="right">(38.3.6)</p>

<a id="eq_mdl-ode-discrete-adjoint" name="eq_mdl-ode-discrete-adjoint"></a>

Compare this with one explicit Euler step of the adjoint ODE
[Eq. 38.3.4](#eq_mdl-ode-adjoint) from $t_{n+1}$ back to $t_n$:

$$
\mathbf{a}_n=\mathbf{a}_{n+1}+h\,\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}.
$$

The two updates differ only in where the Jacobian is evaluated: at the start
$\mathbf{x}_n$ of the forward step or at its end $\mathbf{x}_{n+1}$. The sum in
[Eq. 38.3.6](#eq_mdl-ode-discrete-adjoint) is a rectangle rule for the integral
[Eq. 38.3.5](#eq_mdl-ode-adjoint-grad). So backpropagation through a solver is a
*discrete adjoint*, and a solver applied to the adjoint ODE is the
*continuous adjoint*, discretized. The literature calls the two routes
discretize-then-optimize, which is the "discretize, then differentiate" of
our training run, and optimize-then-discretize (Kidger, 2022). The
first is the exact gradient of the program, the second approximates the
gradient of the flow, and for Euler the two gradients differ at first order
in $h$. Of everything in this subsection, this is the statement to keep.

The scalar example shows both gradients at once. For $\dot{x}=\theta x$
the Euler program is $x_N=(1+h\theta)^Nx_0$, so
$\partial x_N/\partial\theta=Nh(1+h\theta)^{N-1}x_0=T\,x_N/(1+h\theta)$ and
the discrete adjoint gives
$\partial\mathcal{L}/\partial\theta=T\,x_N^2/(1+h\theta)$. With
$\theta=T=x_0=1$ this is $6.116$ at $N=10$, $7.244$ at $N=100$ and $7.374$
at $N=1000$, against the exact $e^2=7.389$. The gaps $1.27$, $0.145$ and
$0.0148$ shrink tenfold per tenfold $N$.

The spiral field of [Section 38.1](#sec_mdl-odes-solvers), $\dot{\mathbf{x}}=\mathbf A\mathbf{x}$
with $\mathbf A=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$,
gives the same check in two dimensions with every ingredient in closed form.
For a linear field the Jacobian is $\mathbf A$ at every point, so the two
recursions displayed above are one and the same. What is left to measure is
the error that both have against the flow, where the states, the adjoint
and the sum are all Euler's.

Take $\boldsymbol\theta$ to be the entries of $\mathbf A$ and
$\mathcal{L}=\tfrac12\|\mathbf{x}(T)\|^2$. The trajectory is
$e^{\mathbf At}\mathbf{x}_0$, the adjoint is
$\mathbf{a}(t)=e^{\mathbf A^\top(T-t)}\mathbf{x}(T)$ (the solution of
$\dot{\mathbf{a}}=-\mathbf A^\top\mathbf{a}$), and since
$\partial\mathbf{f}/\partial A_{ij}=x_j\mathbf{e}_i$, the gradient
[Eq. 38.3.5](#eq_mdl-ode-adjoint-grad) becomes
$\partial\mathcal{L}/\partial \mathbf A=\int_0^T\mathbf{a}(t)\,\mathbf{x}(t)^\top dt$.

The cell writes the backward sweep [Eq. 38.3.6](#eq_mdl-ode-discrete-adjoint) by
hand, for $T=2$. Its first line of output tests the sweep against central
finite differences of the same program at $N=1000$ steps, which tells us
only that the sweep is coded correctly. The distance that matters is the
one to the gradient of the exact flow. For it the cell evaluates the
continuous adjoint integral by the trapezoid rule on $2000$ intervals, with
$\mathbf{a}$ and $\mathbf{x}$ from the matrix exponential, and compares it
with the discrete adjoint at three step counts.

<a id="mdl-neural-odes-backpropagation-as-the-discrete-adjoint-1" name="mdl-neural-odes-backpropagation-as-the-discrete-adjoint-1"></a>

```python
def loss_and_grad_unrolled(A, x0, T, N):
    """L = ||x_N||^2 / 2 through N unrolled Euler steps; dL/dA by hand-written
    reverse mode, the discrete adjoint."""
    h, xs = T / N, [x0]
    for _ in range(N):
        xs.append(xs[-1] + h * (A @ xs[-1]))   # forward sweep, tape the states
    a, gA = xs[-1].copy(), np.zeros_like(A)    # a_N = dL/dx_N = x_N
    for n in range(N - 1, -1, -1):             # backward sweep: one VJP per step
        gA += h * np.outer(a, xs[n])           # dL/dA += h a_{n+1} x_n^T
        a = a + h * (A.T @ a)                  # a_n = (I + hA)^T a_{n+1}
    return 0.5 * xs[-1] @ xs[-1], gA

T = 2.0
loss = lambda A: loss_and_grad_unrolled(A, x0, T, 1000)[0]
g_fd = np.array([(loss(A + 1e-5 * E) - loss(A - 1e-5 * E)) / 2e-5
                 for E in np.eye(4).reshape(4, 2, 2)]).reshape(2, 2)
gap_fd = np.abs(loss_and_grad_unrolled(A, x0, T, 1000)[1] - g_fd).max()
print(f'N =  1000: |backward sweep - central differences| = {gap_fd:.1e}')
n_quad = 2000                                  # continuous adjoint, trapezoid rule
ts = np.linspace(0.0, T, n_quad + 1)
xT = expm_eig(A, T) @ x0
AX = np.stack([np.outer(expm_eig(A.T, T - s) @ xT, expm_eig(A, s) @ x0)
               for s in ts])                   # a(s) x(s)^T
g_cont = (T / n_quad) * (AX[1:-1].sum(axis=0) + 0.5 * (AX[0] + AX[-1]))
for N in (100, 1000, 10000):
    gap = np.abs(loss_and_grad_unrolled(A, x0, T, N)[1] - g_cont).max()
    print(f'N = {N:5d}: |discrete - continuous adjoint|     = {gap:.1e}')
```

The sweep matches the finite differences to about $10^{-10}$, the accuracy
of the differences themselves. Its gap to the gradient of the flow falls
from $2.9\times10^{-2}$ to $2.8\times10^{-3}$ to $2.8\times10^{-4}$, tenfold
per tenfold $N$, as in the scalar case.

#### Memory and Drift <a id="memory-and-drift" name="memory-and-drift"></a>

The adjoint ODE needs $\mathbf{x}(t)$ at every backward step, because the
Jacobian is evaluated there. There are two ways to supply it. Store the
forward states, as backpropagation does, which costs memory proportional to
$N$. Or re-integrate $\dot{\mathbf{x}}=\mathbf{f}$ backward from
$\mathbf{x}(T)$ alongside $\mathbf{a}$, which keeps the memory constant in
$N$ at the cost of one more field evaluation per step. The second option
sounds too good, and the smallest case shows why: it amplifies errors.

For $\dot{x}=-\lambda x$ with $\lambda>0$, the backward integration solves
$\dot{x}=+\lambda x$. An absolute error $\delta$ in the stored $x(T)$
therefore becomes $e^{\lambda T}\delta$ by the time it reaches $t=0$.

How large is $\delta$? Picture a state with two modes. One decays at the rate
$\lambda=50$, the fast rate of the stiff example of
[Stiffness and Implicit Methods](#sec_mdl-stiffness-implicit), and the other hardly moves. Let the
fast mode point along a diagonal, so that every coordinate contains some of
it. By time $T$ the fast mode has died out, the coordinates that are stored
are of size one, and double precision rounds each of them at about
$10^{-16}$. Rounding knows nothing of modes: part of the error lies along
the fast direction, so $\delta\approx10^{-16}$. The reconstructed start is
then off by $2.7\times10^{-11}$ at $T=0.25$, by $7\times10^{-6}$ at $T=0.5$
and by $5\times10^{5}$ at $T=1$, larger than the state itself. A double
carries about sixteen digits, and a factor of $e^{50}\approx5\times10^{21}$
is five digits more than it has. Exercise
[Reconstructing the trajectory backward](#ex_mdl-odes-solvers-backward-reconstruction) measures this growth.

For the spiral, whose eigenvalues have real part $-0.5$, the factor over
$T=2$ is only $e$. A strongly contracting forward flow is a strongly
expanding backward one, so re-integration saves memory at the cost of drift.
For stiff fields *checkpointing* ([Gradient Checkpointing](31_chapter_mdl-calculus.md#subsec_mdl-checkpointing)) is the
sturdier choice. It stores the state only at a few checkpoints and
recomputes the states in between forward from the checkpoint before them, so
nothing is ever integrated against the flow. With a checkpoint every
$\sqrt N$ steps the backward sweep holds about $2\sqrt N$ states, $63$
instead of $1000$ for $N=1000$, at the cost of one extra forward pass.

That makes three routes to a gradient. Which would we use? Backpropagation
through the solver, with checkpoints when memory is short: it returns the
exact gradient of the program that is actually run. The continuous adjoint
is what that gradient converges to, and the formula to reason with.
Re-integrating the state is a last resort, for fields that are not stiff.

### Continuous Normalizing Flows <a id="sec_mdl-continuous-normalizing-flows" name="sec_mdl-continuous-normalizing-flows"></a>

A Neural ODE moves points. A generative model trained by maximum likelihood
must also say how probable each of its outputs is, so we now follow a
density along the flow.

#### Density Along a Flow <a id="density-along-a-flow" name="density-along-a-flow"></a>

Pushing samples through a flow turns it into a generator: draw
$\mathbf{x}(0)$ from a simple density $p_0$ and integrate. Training such a
generator by maximum likelihood needs the density of what comes out. A
*normalizing flow* is an invertible network trained in this way, and its
density follows from the change-of-variables formula of
[Section 36.2](33_chapter_mdl-probability-statistics.md#sec_mdl-joint-distributions): for an invertible differentiable map
$\mathbf{g}$ with Jacobian $\mathbf J_{\mathbf{g}}$,

$$
\log p_{\textrm{out}}(\mathbf{g}(\mathbf{x}))
= \log p_{\textrm{in}}(\mathbf{x}) - \log \left|\det \mathbf J_{\mathbf{g}}(\mathbf{x})\right| .
$$

<p align="right">(38.3.7)</p>

<a id="eq_mdl-ode-discrete-cov" name="eq_mdl-ode-discrete-cov"></a>

The log-density drops by the logarithm of the factor by which $\mathbf{g}$
stretches volume near $\mathbf{x}$. A normalizing flow built from many
layers needs one log-determinant per layer and sample. A general determinant
costs $O(d^3)$ operations, about $2\times10^{10}$ for the $d=3072$ of a
$32\times32$ colour image. Discrete flows therefore restrict their layers to
triangular Jacobians, whose determinant is the product of the diagonal, or
to identity-plus-low-rank Jacobians, such as
$\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)=1+\mathbf{v}^\top\mathbf{u}$.
Both determinants cost $O(d)$.

In continuous time the formula simplifies. Start with one dimension.
The field $\dot{x}=\theta x$ on $\mathbb{R}$ has the flow
$\Phi_t(x)=e^{\theta t}x$, which stretches every interval by $e^{\theta t}$.
A density carried along is divided by the stretch, so
$\log p_t(x(t))=\log p_0(x_0)-\theta t$ and
$\tfrac{d}{dt}\log p_t(x(t))=-\theta$. The number $\theta$ is the
$1\times1$ Jacobian of the field, and therefore also its trace.

The spiral is the running example in two dimensions. Its flow
$e^{\mathbf At}=e^{-t/2}e^{t\mathbf K}$ is a rotation followed by a shrink
by $e^{-t/2}$ ([Section 38.1](#sec_mdl-odes-solvers)). A disc is carried to a disc
of $e^{-t/2}$ times its radius, so its area is multiplied by $e^{-t}$, and
the density along each trajectory rises by $e^{t}$. Here
$\operatorname{tr}\mathbf A=-1$, so the rate of change of the log-density is
again minus the trace. [Figure: A disc of samples carried by the exact flows of three linear fields…](#fig_mdl-dyn-divergence-volume) draws this
beside a field that preserves area and one that expands it: the darkest
disc of the spiral, at $t=1.2$, has $e^{-1.2}\approx0.30$ of the area of the
lightest.

![A disc of samples carried by the exact flows of three linear fields, shown at $t=0$, $0.6$ and $1.2$ (darker is later); the dotted line is the path of the centre. The density along a trajectory changes by the factor $e^{-t\operatorname{tr}\mathbf A}$: it rises where the flow contracts (left, the spiral), stays constant under the area-preserving saddle although the shape changes (middle), and falls where the flow expands (right).](img/mdl-dyn-divergence-volume.svg)

<a id="fig_mdl-dyn-divergence-volume" name="fig_mdl-dyn-divergence-volume"></a>

#### The Instantaneous Change of Variables <a id="the-instantaneous-change-of-variables" name="the-instantaneous-change-of-variables"></a>

Both examples were linear, and in both the log-density changed at the rate
minus the trace. The general case needs one fact about determinants: over a
short step the flow map is close to the identity, and the determinant of a
matrix close to the identity is governed by its trace.

**Lemma.** *For any square matrix $\mathbf J$,
$\det(\mathbf{I}+h\mathbf J)=1+h\operatorname{tr}\mathbf J+O(h^2)$.*

**Proof.** The permutation formula
([The Determinant in General](30_chapter_mdl-linear-algebra.md#subsec_mdl-determinant-general)) writes the determinant as a
signed sum, over all permutations, of products with one entry from every
row and every column. Any permutation other than the identity picks at
least two off-diagonal entries, each of size $O(h)$, so it contributes
$O(h^2)$. The identity permutation contributes
$\prod_i(1+hJ_{ii})=1+h\sum_iJ_{ii}+O(h^2)$. $\blacksquare$

**Proposition (instantaneous change of variables).** *Let
$\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ with $\mathbf{f}$ continuously
differentiable in $(\mathbf{x},t)$ and globally Lipschitz in $\mathbf{x}$, so
that each flow map $\Phi_t$ is a $C^1$ bijection with a $C^1$ inverse (the
solution of a $C^1$ field is $C^1$ in its initial value
(Hairer et al., 1993), and the inverse runs the field
backward). Let $\mathbf{x}(0)\sim p_0$ for a positive differentiable density
$p_0$. Then the density $p_t$ of $\mathbf{x}(t)$ exists and is positive, and
along each trajectory* (Chen et al., 2018)

$$
\frac{d}{dt} \log p_t(\mathbf{x}(t))
= -\operatorname{tr}\!\left(\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right)\!(\mathbf{x}(t), t).
$$

<p align="right">(38.3.8)</p>

<a id="eq_mdl-ode-instant-cov" name="eq_mdl-ode-instant-cov"></a>

**Proof.** The density exists by [Eq. 38.3.7](#eq_mdl-ode-discrete-cov) applied to
the bijection $\Phi_t$, and it is positive because $p_0$ is and the Jacobian
of a map with a differentiable inverse is nonsingular. Over a short interval
the flow advances by the map
$\Phi_{t\to t+h}(\mathbf{x})=\mathbf{x}+\int_t^{t+h}\mathbf{f}(\mathbf{x}(s),s)\,ds$.
Differentiating in $\mathbf{x}$ and using the continuity of $\mathbf J$, its Jacobian
is $\mathbf{I}+h\mathbf J+o(h)$, where $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ is
evaluated at $(\mathbf{x}(t),t)$ and $o(h)$ stands for terms that vanish
faster than $h$. Apply [Eq. 38.3.7](#eq_mdl-ode-discrete-cov) to this one map and
expand with the Lemma, which tolerates the perturbation: replacing $h\mathbf J$ by
$h\mathbf J+o(h)$ changes the determinant only by $o(h)$. For small $h$ the
determinant is close to $1$, hence positive, so the absolute value can be
dropped:

$$
\begin{aligned}
\log p_{t+h}(\mathbf{x}(t+h))
&= \log p_t(\mathbf{x}(t)) - \log\det\!\big(\mathbf{I} + h\mathbf J + o(h)\big) \\
&= \log p_t(\mathbf{x}(t)) - h \operatorname{tr} \mathbf J + o(h),
\end{aligned}
$$

using $\log(1+u)=u+O(u^2)$. Subtract $\log p_t(\mathbf{x}(t))$, divide by
$h$, and let $h\to0$. $\blacksquare$

The hypotheses look heavier than they are. They ask only that every flow map
be a smooth bijection, which a field with smooth Lipschitz activations such
as tanh provides. The content of the proposition is the one line with the
trace.

The trace of the Jacobian is the *divergence* $\nabla\cdot\mathbf{f}$ of
the field, the local rate at which the flow expands volume. Where the field
spreads samples apart
($\operatorname{tr}\mathbf J>0$) the log-density along each trajectory falls,
and where it compresses them, it rises. Integrating
[Eq. 38.3.8](#eq_mdl-ode-instant-cov) along a trajectory gives

$$
\log p_T(\mathbf{x}(T))
= \log p_0(\mathbf{x}(0)) - \int_0^T \operatorname{tr}\!\left(\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right) dt .
$$

<p align="right">(38.3.9)</p>

<a id="eq_mdl-ode-cnf-likelihood" name="eq_mdl-ode-cnf-likelihood"></a>

The per-layer sum of log-determinants of a discrete flow has become an
integral of traces. A model that computes it, by integrating the pair
$(\mathbf{x},\log p)$ with any ODE solver, is a **continuous normalizing
flow** (CNF) (Chen et al., 2018). It needs no
restriction on the architecture of $\mathbf{f}$. To evaluate the density of
a given point $\mathbf{x}(T)$, integrate the field backward from it to
$\mathbf{x}(0)$, accumulate the trace on the way, and read off $p_0$ there.
Likelihoods of diffusion models are computed in this way
([Section 17.6](23_chapter_diffusion-models.md#sec_diffusion-design-space)). Nothing in the formula prefers a
direction of time: the generators of
[Section 38.6](#sec_mdl-score-matching-diffusion-flow) and
[Section 38.7](#sec_mdl-flow-matching-transport) put the noise at the final time
and the data at $t=0$, and the same formula serves them.

For a linear field the trace integral is $t\operatorname{tr}\mathbf A$, and
[Eq. 38.3.9](#eq_mdl-ode-cnf-likelihood) compared with
[Eq. 38.3.7](#eq_mdl-ode-discrete-cov) for the map $e^{\mathbf At}$ says
$\log\det e^{\mathbf At}=t\operatorname{tr}\mathbf A$. For a diagonalizable
$\mathbf A=\mathbf V\boldsymbol\Lambda \mathbf V^{-1}$ the identity also
follows in one line from the eigenvalues,

$$
\det e^{\mathbf At}=\det\big(\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}\big)=\prod_je^{\Lambda_{jj}t}=e^{t\operatorname{tr}\mathbf A},
$$

<p align="right">(38.3.10)</p>

<a id="eq_mdl-ode-jacobi" name="eq_mdl-ode-jacobi"></a>

and the comparison of the two formulas gives it for every $\mathbf A$.

The proposition follows one trajectory at a time. Stated for the whole
density at once, the same law is the continuity equation of fluid
mechanics, which [Section 38.5](#sec_mdl-fokker-planck-probability-flow) derives
together with the term that noise adds.

#### Checking the Trace Integral <a id="checking-the-trace-integral" name="checking-the-trace-integral"></a>

A linear field is a weak test of the proposition: its trace is constant,
and the integral is just $t\operatorname{tr}\mathbf A$. A nonlinear field
is a real one, because its trace changes along the path. Take the planar
field
$\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)$ with $8$ hidden
units and random weights. Its Jacobian and trace are explicit:

$$
\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1,
\qquad
\mathbf{s}=1-\tanh^2(\mathbf W_1\mathbf{x}+\mathbf{b}_1),
\qquad
\operatorname{tr}\mathbf J=\sum_is_i\,(\mathbf W_1\mathbf W_2)_{ii},
$$

using the cyclic property
$\operatorname{tr}\big(\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1\big)=\operatorname{tr}\big(\mathrm{diag}(\mathbf{s})\,\mathbf W_1\mathbf W_2\big)$.
The cell integrates the pair
$(\mathbf{x},\int\operatorname{tr}\mathbf J\,dt)$ with RK4 to $T=1$ and
keeps the path. It prints the smallest and the largest trace met on the
way, and then compares the integral with $\log|\det D\Phi_T|$, where the
Jacobian $D\Phi_T$ of the flow map is computed from central finite
differences of the flow map itself.

<a id="mdl-neural-odes-checking-the-trace-integral-1" name="mdl-neural-odes-checking-the-trace-integral-1"></a>

```python
n_hidden = 8
W1, b1 = rng.standard_normal((n_hidden, 2)), rng.standard_normal(n_hidden)
W2 = rng.standard_normal((2, n_hidden)) / np.sqrt(n_hidden)
field = lambda x: W2 @ np.tanh(W1 @ x + b1)
trJ = lambda x: np.sum((1 - np.tanh(W1 @ x + b1) ** 2)
                       * np.einsum('ij,ji->i', W1, W2))
aug = lambda z: np.append(field(z[:2]), trJ(z[:2]))  # d/dt (x, int tr J)
xa, N = rng.standard_normal(2), 200
zs = [np.append(xa, 0.0)]                      # RK4 path of (x, int tr J)
for _ in range(N):
    zs.append(rk4_step(aug, zs[-1], 1.0 / N))
zT, tr_path = zs[-1], [trJ(z[:2]) for z in zs]
D = np.zeros((2, 2))                           # D Phi_1 by central differences
for j in range(2):
    e = np.zeros(2); e[j] = 1e-5
    D[:, j] = (solve(rk4_step, field, xa + e, 1.0, N)
               - solve(rk4_step, field, xa - e, 1.0, N)) / 2e-5
logdet = np.log(abs(np.linalg.det(D)))
print(f'tr J along the path: from {min(tr_path):+.3f} to {max(tr_path):+.3f}')
print(f'trace integral {zT[2]:+.6f}  log|det D Phi| {logdet:+.6f}  '
      f'gap {abs(zT[2] - logdet):.1e}')
```

The trace does move: the first line gives the interval that it covers along
the path. How wide the interval is depends on the draw of the weights. A
tenth or more is typical, and in some draws the interval contains zero, so
that the flow expands area on one stretch of the path and compresses it on
another. Yet the integral and the log-determinant agree to eight digits or
better, the accuracy of the solver and of the finite differences. Nothing in
the proposition used linearity.

#### The Hutchinson Trace Estimator <a id="the-hutchinson-trace-estimator" name="the-hutchinson-trace-estimator"></a>

The formula for $\operatorname{tr}\mathbf J$ above used the structure of a
one-layer field. For a general network the trace needs the $d$ diagonal
entries of $\mathbf J$, which cost $d$ reverse-mode passes, one per coordinate.
The trace has already replaced an $O(d^3)$ determinant by $d$ passes. A random
projection replaces the $d$ passes by one, and returns an unbiased but noisy
estimate (Hutchinson, 1989).

**Proposition (Hutchinson estimator).** *For any matrix
$\mathbf M\in\mathbb{R}^{d\times d}$ and any random vector
$\boldsymbol\epsilon\in\mathbb{R}^d$ with
$\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top]=\mathbf{I}$, such as
a standard Gaussian or a Rademacher vector with independent entries $\pm1$ of
equal probability,*

$$
\operatorname{tr}(\mathbf M) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top \mathbf M \boldsymbol{\epsilon}\right].
$$

<p align="right">(38.3.11)</p>

<a id="eq_mdl-ode-hutchinson" name="eq_mdl-ode-hutchinson"></a>

**Proof.** $\mathbb{E}[\boldsymbol\epsilon^\top \mathbf M\boldsymbol\epsilon]
=\mathbb{E}[\operatorname{tr}(\mathbf M\boldsymbol\epsilon\boldsymbol\epsilon^\top)]
=\operatorname{tr}(\mathbf M\,\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top])
=\operatorname{tr}(\mathbf M)$, by the cyclic property of the trace and its
linearity, which lets it commute with the expectation. $\blacksquare$

The estimator touches $\mathbf J$ only through $\boldsymbol\epsilon^\top \mathbf J$, one
vector--Jacobian product, which is one reverse-mode pass through $\mathbf{f}$
with $\boldsymbol\epsilon$ as the seed; no Jacobian is formed. For the
one-hidden-layer field the product is explicit,

$$
\boldsymbol\epsilon^\top \mathbf J=\big((\boldsymbol\epsilon^\top \mathbf W_2)\odot\mathbf{s}\big)\,\mathbf W_1,
$$

and it costs about as much as evaluating $\mathbf{f}$. A CNF evaluates one
such product with every evaluation of the field, so the likelihood costs one
additional backward pass per field evaluation. This is the method that
Grathwohl et al. (2018) named FFJORD.

The proposition says that the average over probes converges to the trace.
It does not say how fast, and for a single probe that is the whole question.
With $\mathbf S=(\mathbf J+\mathbf J^\top)/2$, one Rademacher probe has
variance $2\sum_{i\ne j}S_{ij}^2$ and one Gaussian probe
$2\sum_{i,j}S_{ij}^2$, the same sum with the diagonal included
(Exercise [Variance of the Hutchinson estimator](#ex_mdl-odes-solvers-hutchinson-variance)). The trace sees
only the diagonal of $\mathbf J$, and the noise of a Rademacher probe only
what lies off it.

Let us try the estimator on a field in $d=50$ whose trace we can predict: a
random one-hidden-layer part with $64$ tanh units and a pull toward the
origin,
$\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)-\mathbf{x}$.
Its Jacobian is
$\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$, so the
pull contributes $-50$ to the trace and the random part a number of order
one. The pull also adds $-\boldsymbol\epsilon^\top\boldsymbol\epsilon$ to
every estimate. For a Rademacher probe this is $-50$ exactly, and all the
noise comes from the random part. For a Gaussian probe
$\boldsymbol\epsilon^\top\boldsymbol\epsilon$ is itself random, and the two
variance formulas say what that costs. They differ by the diagonal term
$2\sum_iS_{ii}^2$, and here every $S_{ii}=J_{ii}$ is close to $-1$, so the
variance of a Gaussian probe should exceed that of a Rademacher probe by
about $2\cdot50=100$. The cell draws $m=1000$ probes of each kind and
computes each $\boldsymbol\epsilon^\top\mathbf J$ by reverse mode.

<a id="mdl-neural-odes-the-hutchinson-trace-estimator-1" name="mdl-neural-odes-the-hutchinson-trace-estimator-1"></a>

```python
d, n_hidden, m = 50, 64, 1000
W1 = rng.standard_normal((n_hidden, d)) / np.sqrt(d)
b1 = 0.1 * rng.standard_normal(n_hidden)
W2 = rng.standard_normal((d, n_hidden)) / np.sqrt(n_hidden)
x = rng.standard_normal(d)
s = 1 - np.tanh(W1 @ x + b1) ** 2
tr_tanh = np.sum(s * np.einsum('ij,ji->i', W1, W2))  # trace of W2 diag(s) W1
E = rng.choice([-1.0, 1.0], size=(m, d))         # Rademacher probes, one per row
E_gauss = rng.standard_normal((m, d))            # Gaussian probes, one per row
```

We now evaluate the reverse-mode vector–Jacobian product
$\boldsymbol\epsilon_k^\top \mathbf{J}$ at `x` for all $m = 1000$ Rademacher
(`E`) and Gaussian (`E_gauss`) probes and compare the resulting trace estimates
$\boldsymbol\epsilon_k^\top \mathbf{J}\boldsymbol\epsilon_k$ and their
single-probe standard deviations against the exact trace `tr_tanh - d`:

<a id="mdl-neural-odes-the-hutchinson-trace-estimator-2" name="mdl-neural-odes-the-hutchinson-trace-estimator-2"></a>

```python
W1t, b1t, W2t = (torch.tensor(w) for w in (W1, b1, W2))
field = lambda x: W2t @ torch.tanh(W1t @ x + b1t) - x
_, vjp = torch.func.vjp(field, torch.tensor(x))      # reverse mode at x
for name, P in (('Rademacher', E), ('Gaussian', E_gauss)):
    P = torch.tensor(P)
    rows = torch.func.vmap(vjp)(P)[0]                # row k: eps_k^T J
    est = (rows * P).sum(dim=1)                      # eps_k^T J eps_k
    sd = est.std(correction=0)
    print(f'{name:10s}: exact {tr_tanh - d:+6.2f}, mean of {m} probes '
          f'{est.mean():+6.2f} +- {sd / m ** 0.5:.2f}, one probe sd {sd:.2f}')
```

Both averages lie within a few of their standard errors of the exact
trace, as unbiased estimates should. One Rademacher probe has a standard
deviation of about $5$, a tenth of the trace: a single backward pass locates
the trace to ten percent, where the exact value takes $50$ passes. One
Gaussian probe has a standard deviation of about $11$, and $11^2-5^2=96$,
close to the predicted $100$. Rademacher probes are never the noisier kind,
and here they are much the quieter.

The ten percent belongs to this field, not to the estimator. Without the
pull every Rademacher estimate would shift by exactly $+50$: the standard
deviation would still be $5$, the trace would be of order one, and a single
probe would say next to nothing about it. Which of the two cases a model in
high dimension resembles is the subject of Exercise
[Variance of the Hutchinson estimator](#ex_mdl-odes-solvers-hutchinson-variance).

A likelihood needs more than one trace. It needs the integral
$\int_0^T\operatorname{tr}\mathbf J\,dt$ along a trajectory, one estimate
per solver step, and the probes can be supplied in two ways: one probe held
for the whole solve, or a fresh one at every step. What should we expect? A
held probe sees the sum $\sum_nh\,\mathbf J(\mathbf x_n)$ as one matrix and
estimates its trace once, so its noise is that of a single estimate whatever
$N$ is. Fresh probes make independent errors, each weighted by $h=1/N$, so
the noise of their sum falls like $1/\sqrt N$. The next cell follows one
Euler trajectory of the same field to $T=1$ with $N=10$, $100$ and $1000$
steps and repeats each policy $200$ times with Rademacher probes, taking
$\boldsymbol\epsilon^\top\mathbf J$ from the explicit product above.

<a id="mdl-neural-odes-the-hutchinson-trace-estimator-3" name="mdl-neural-odes-the-hutchinson-trace-estimator-3"></a>

```python
field = lambda x: W2 @ np.tanh(W1 @ x + b1) - x
diag_W1W2 = np.einsum('ij,ji->i', W1, W2)
for N in (10, 100, 1000):
    h, xs = 1 / N, [x]
    for _ in range(N - 1):                     # Euler trajectory x_0, ..., x_{N-1}
        xs.append(xs[-1] + h * field(xs[-1]))
    S = 1 - np.tanh(np.array(xs) @ W1.T + b1) ** 2  # s at every step, (N, n_hidden)
    exact = h * (S @ diag_W1W2).sum() - d      # h * sum_n tr J(x_n)
    held = np.broadcast_to(rng.choice([-1.0, 1.0], (200, 1, d)), (200, N, d))
    fresh = rng.choice([-1.0, 1.0], (200, N, d))
    row = f'N = {N:4d}: exact {exact:+.2f}'
    for name, P in (('held probe', held), ('fresh probes', fresh)):
        est = h * np.einsum('rnh,nh,rnh->r', P @ W2, S, P @ W1.T) - d  # eps^T eps = d
        row += f' | {name} {est.mean():+.2f}, sd {est.std():.2f}'
    print(row)
```

The exact integral is again close to $-50$, and the means of both policies
agree with it to within sampling error: the estimate is unbiased either way.
The spreads are as predicted. A held probe has a standard deviation of about
$5$ to $6$ at every $N$. Fresh probes come to between $1.5$ and $1.8$ at
$N=10$, about $0.5$ to $0.6$ at $N=100$ and just under $0.2$ at $N=1000$:
in each row, the held value divided by $\sqrt N$.

Fresh probes are about thirty times quieter at $N=1000$ and cost the same.
Why would anyone hold the probe? Because a held probe leaves the solver an
ordinary differential equation. With $\boldsymbol\epsilon$ fixed, the
estimate $\boldsymbol\epsilon^\top\mathbf J(\mathbf{x})\boldsymbol\epsilon$
is a deterministic function of the state, so any solver applies, an adaptive
one can control its error, and the adjoint equations give the gradient. With
a fresh probe at every evaluation the right-hand side is noise, and a solver
that compares two evaluations to judge its step would be comparing two
random draws. Our cell could use fresh probes because its Euler steps were
fixed in advance. FFJORD holds the probe, and keeps the noise.

Training can live with that noise, because training never needs an accurate
likelihood, only an unbiased one. The estimate enters the log-likelihood
linearly, so the estimated log-likelihood and its gradient are unbiased too,
and a stochastic gradient asks for nothing more
([Section 35.4](32_chapter_mdl-optimization.md#sec_mdl-stochastic-gradient-methods)). The noise of the probes is
averaged over the minibatch and over iterations, as the noise of the
minibatch itself is. What one held probe cannot give is the likelihood of a
single point. An error of $5$ in a log-likelihood is a factor of
$e^5\approx150$ in the density, so for that one averages many probes, draws
fresh ones along a fixed grid of steps, or computes the exact trace.

The only noise in this section sat in our probes. The trajectories
themselves were deterministic. A diffusion model adds fresh noise to the
state at every step, and increments that scale like $\sqrt{h}$ break the
Taylor expansions this section relied on. Integrating such an equation takes
a calculus of its own ([Section 38.4](#sec_mdl-sdes)).

### Summary <a id="summary-3" name="summary-3"></a>

A residual block is an Euler step, and one field with shrinking steps gives
a Neural ODE, whose exact flow is invertible and whose step count is left to
a solver. Both gains have limits: on $\mathbb{R}$ a flow preserves order, so
$x\mapsto-x$ needs a second dimension, and a field trained through ten Euler
steps fits the ten-step program, where one trained through RK4 fits the flow
at four times the field evaluations. The gradient of a loss on
$\mathbf{x}(T)$ is the integral of
$(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ along the
trajectory, where the adjoint $\mathbf{a}$ solves a linear ODE backward from
$\nabla\ell(\mathbf{x}(T))$; backpropagation through Euler is exact for the
program and within $O(h)$ of this gradient. Re-integrating the state
backward saves memory but amplifies a stored error by $e^{\lambda T}$ for a
mode that decays at rate $\lambda$. Along a trajectory
$\tfrac{d}{dt}\log p_t=-\operatorname{tr}\mathbf J$, a trace where a
discrete flow needs a determinant. Hutchinson's estimator obtains the trace
from one vector--Jacobian product per probe, without bias but with noise
that training averages out and a single likelihood does not.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_mdl-odes-solvers-flow-expressivity" name="ex_mdl-odes-solvers-flow-expressivity"></a>[code] **What a flow cannot represent.** ● Two trajectories of a field
   with Lipschitz constant $L$ satisfy
   $e^{-Lt}\|\mathbf{x}-\mathbf{y}\|\le\|\Phi_t(\mathbf{x})-\Phi_t(\mathbf{y})\|\le e^{Lt}\|\mathbf{x}-\mathbf{y}\|$
   (Exercise [Separation of trajectories](#ex_mdl-odes-solvers-trajectory-separation) of
   [Section 38.1](#sec_mdl-odes-solvers)), and [Order Preservation on the Line](#subsec_mdl-flow-order)
   showed that no flow on $\mathbb{R}$ reverses order
   (Dupont et al., 2019).
    1. Let $d=1$. Use the lower bound to give a second proof that $\Phi_T$
       is strictly increasing, and show that
       $\Phi_T(1)-\Phi_T(-1)\ge2e^{-LT}$. Which of the two statements, order
       or distance, does the proposition of the text give, and which needs
       the bound?
    1. The training example carries the circle points $(0,\pm1)$, which are
       $2$ apart, to $(1.5,\pm0.4)$, which are $0.8$ apart. Show that the
       exact time-$T$ flow of a field with Lipschitz constant $L$ can do this
       only if $LT\ge\ln2.5\approx0.92$, whereas the long axis, stretched from
       $2$ to $2.4$, gives only $LT\ge\ln1.2$. A one-hidden-layer tanh field
       has $L\le\|\mathbf W_2\|_2\|\mathbf W_1\|_2$ because $\tanh$ is $1$-Lipschitz.
       Compute this bound for the RK4-trained field and check the
       inequality.
    1. Embed $\mathbb{R}$ in $\mathbb{R}^2$ as $x\mapsto(x,0)$. Show that
       every linear field $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ whose time-one map
       sends $(x,0)$ to $(-x,0)$ for every $x$ has $e^{\mathbf C}=-\mathbf{I}$.
       *Hint: an eigenvalue $-1$ of $e^{\mathbf C}$ comes from an eigenvalue $\mu$ of
       $\mathbf C$ with $e^{\mu}=-1$, which is not real.* Find such a field whose
       trajectories are ellipses rather than circles.
    1. Change the training cell to fit the map $x\mapsto-x$ on $64$ evenly
       spaced points of $[-1,1]$ with a field of input and output dimension
       $1$ and $N=10$ Euler steps. What does the trained model output, and
       why does the loss settle at a value you can predict before training?
       Repeat with a field of dimension $2$, inputs $(x,0)$, and the loss on
       the first coordinate.
    1. Train the one-dimensional model once more with $N=1$ and $h=1$, and
       evaluate it with $N=1$ and with $N=100$ steps of size $h=0.01$.
       Relate the two results to the proposition and to the condition
       $hL<1$.

1. <a id="ex_mdl-odes-solvers-running-loss-adjoint" name="ex_mdl-odes-solvers-running-loss-adjoint"></a>**Adjoint with a running loss.** ● The adjoint equations
   [Eq. 38.3.4](#eq_mdl-ode-adjoint) and [Eq. 38.3.5](#eq_mdl-ode-adjoint-grad) treat a
   loss on the endpoint. Regularizers such as the kinetic energy
   $\int_0^T\|\mathbf{f}(\mathbf{x}(t),\boldsymbol\theta,t)\|^2\,dt$ of
   Finlay et al. (2020) accumulate a cost along the
   trajectory. Let

   $$
   \mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol\theta, t)\,dt .
   $$

    1. Extend the variational proof of [Eq. 38.3.4](#eq_mdl-ode-adjoint) to show
       that the adjoint acquires a source term,
       $\dot{\mathbf{a}} = -(\partial\mathbf{f}/\partial\mathbf{x})^\top\mathbf{a} - \nabla_{\mathbf{x}}\ell$
       with $\mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$, and that
       $\partial\mathcal{L}/\partial\boldsymbol\theta = \int_0^T \big((\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a} + \nabla_{\boldsymbol\theta}\ell\big)\,dt$.
    1. Finlay et al. (2020) instead append a
       coordinate $E$ with $\dot{E} = \ell$ and $E(0) = 0$ to the state, and
       add $E(T)$ to the endpoint loss. Apply [Eq. 38.3.4](#eq_mdl-ode-adjoint) to
       the extended state $(\mathbf{x},E)$ and show that it reproduces (a).
    1. For the kinetic energy, $\ell = \|\mathbf{f}\|^2$. Write
       $\nabla_{\mathbf{x}}\ell$ as a vector--Jacobian product. How many
       reverse-mode passes through $\mathbf{f}$ does one step of the adjoint
       ODE then require?

1. <a id="ex_mdl-odes-solvers-backward-reconstruction" name="ex_mdl-odes-solvers-backward-reconstruction"></a>[code] **Reconstructing the trajectory backward.** ● The continuous
   adjoint can avoid storing the forward states by integrating
   $\mathbf{x}(t)$ backward from $\mathbf{x}(T)$ alongside $\mathbf{a}(t)$.
   [The Adjoint Method](#sec_mdl-adjoint-method) found that a mode which decays at the
   rate $\lambda$ then amplifies an error $\delta$ in the stored
   $\mathbf{x}(T)$ to $e^{\lambda T}\delta$.
    1. Let $\mathbf R$ be the rotation by $0.6$ radians and
       $\mathbf C=\mathbf R\,\mathrm{diag}(-50,-1)\,\mathbf R^\top$. Integrate
       $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ from $(1,1)$ to time $T$ with
       $2000$ RK4 steps (`solve` with `rk4_step`), then integrate backward
       from the result for the same time, with a negative horizon. Report
       the reconstruction error for $T=0.25$, $0.5$, $1$ and $2$, and
       compare its growth with $e^{50T}\delta$. Which $\delta$ fits? Why is
       it nearer $10^{-17}$ than the $10^{-16}$ of the text? *Hint: how
       large are the coordinates of $\mathbf{x}(T)$?*
    1. Repeat with $\mathrm{diag}(-50,-1)$ itself. From $T=0.5$ on it
       reconstructs the start far more accurately than $\mathbf C$ does.
       Why?
    1. Activation checkpointing ([Activation Checkpointing](10_chapter_builders-guide.md#subsec_activation_checkpointing))
       stores the state at the start of each segment of the trajectory. A
       hybrid scheme reconstructs the states within a segment by integrating
       backward from the checkpoint at its end. For the matrix $\mathbf C$
       of (a), what is the longest segment duration for which the drift
       $e^{50T}\delta$ with $\delta=10^{-16}$ stays below $10^{-8}$?

1. <a id="ex_mdl-odes-solvers-residual-logdet" name="ex_mdl-odes-solvers-residual-logdet"></a>**Log-determinant of a residual step.** ●● The instantaneous change of
   variables [Eq. 38.3.8](#eq_mdl-ode-instant-cov) is a limit of infinitesimal
   steps. A finite residual step
   $F(\mathbf{x})=\mathbf{x}+\mathbf{g}(\mathbf{x})$ needs its exact
   log-determinant, as in the invertible residual networks of
   Behrmann et al. (2019).
    1. Let $\mathbf{g}$ be Lipschitz with constant $c<1$. For $d=1$ the
       one-line argument of [Order Preservation on the Line](#subsec_mdl-flow-order) (an Euler step
       is increasing when $hL<1$) shows that $F$ is strictly increasing,
       hence injective. For general $d$, write $F(\mathbf{x})=\mathbf{y}$ as
       a fixed-point equation for $\mathbf{x}$ and use the Banach
       fixed-point theorem, as in the proof of Picard--Lindelöf, to show
       that $F$ is a bijection of $\mathbb{R}^d$. How fast does the
       fixed-point iteration converge?
    1. Show that $\|\mathbf J_{\mathbf{g}}\|\le c$, where $\mathbf J_{\mathbf{g}}$ is the
       Jacobian of $\mathbf{g}$, and use the eigenvalues of $\mathbf J_{\mathbf{g}}$
       to show that

       $$
       \log\det(\mathbf{I} + \mathbf J_{\mathbf{g}})
       = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\big(\mathbf J_{\mathbf{g}}^k\big).
       $$

    1. An Euler step has $\mathbf{g}=h\mathbf{f}$ and $\mathbf J_{\mathbf{g}}=h\mathbf J$.
       Compare $\log\det(\mathbf{I}+h\mathbf J)$ with the term $h\operatorname{tr}\mathbf J$
       that [Eq. 38.3.9](#eq_mdl-ode-cnf-likelihood) accumulates per step. How
       large is the difference per step, and how large is it in total over
       $T/h$ steps?
    1. The Hutchinson estimator [Eq. 38.3.11](#eq_mdl-ode-hutchinson) estimates
       $\operatorname{tr}(\mathbf J_{\mathbf{g}}^k)$ by
       $\boldsymbol{\epsilon}^\top \mathbf J_{\mathbf{g}}^k\boldsymbol{\epsilon}$.
       How many vector--Jacobian products per probe does the series
       truncated after $K$ terms cost?

1. <a id="ex_mdl-odes-solvers-hutchinson-variance" name="ex_mdl-odes-solvers-hutchinson-variance"></a>[code] **Variance of the Hutchinson estimator.** ● The estimator
   [Eq. 38.3.11](#eq_mdl-ode-hutchinson) estimates $\operatorname{tr}\mathbf M$ by
   $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ for a single probe
   $\boldsymbol{\epsilon}$. Let $\mathbf S=(\mathbf M+\mathbf M^\top)/2$, so that
   $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}=\boldsymbol{\epsilon}^\top \mathbf S\boldsymbol{\epsilon}$.
    1. Show that the variance of
       $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ is $2\|\mathbf S\|_F^2$
       for Gaussian probes and $2\sum_{i\neq j}S_{ij}^2$ for Rademacher
       probes. For which matrices is a single Rademacher probe exact?
    1. Form the Jacobian
       $\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$
       of the field with the pull explicitly, from the weights and the point
       of the Hutchinson experiment (it is $50\times50$). Evaluate both
       variances and compare their square roots with the two one-probe
       standard deviations that the experiment printed. How many probes does
       each distribution need for a standard error of $0.01$?
    1. In a CNF, $\mathbf M$ is the Jacobian $\partial\mathbf{f}/\partial\mathbf{x}$
       in dimension $d$. Suppose that all entries have comparable magnitude.
       How does the relative standard error
       $\sqrt{\textrm{Var}}/|\operatorname{tr}\mathbf M|$ of one probe scale
       with $d$ when the diagonal entries share one sign, and when their
       signs are random?
    1. In training, each of the $B$ points of a minibatch has its own
       trajectory and its own held probe. How does the noise of the average
       log-likelihood depend on $B$? For which $B$ does it match the noise
       that one point has with fresh probes at $N=100$ steps?

1. <a id="ex_mdl-odes-solvers-re-derive-adjoint-equations" name="ex_mdl-odes-solvers-re-derive-adjoint-equations"></a>[code] **Discrete and continuous adjoints.** ●● Backpropagation through
   a solver differentiates the executed program, whereas a solver applied to
   the adjoint ODE [Eq. 38.3.4](#eq_mdl-ode-adjoint) approximates the gradient of
   the exact flow (Kidger, 2022). Compare the two recursions step by
   step for an autonomous field with Jacobian
   $\mathbf J(\mathbf{x})=\partial\mathbf{f}/\partial\mathbf{x}$ and forward states
   $\mathbf{x}_n$.
    1. For forward Euler, the discrete adjoint
       [Eq. 38.3.6](#eq_mdl-ode-discrete-adjoint) computes
       $\mathbf{a}_n=(\mathbf{I}+h\mathbf J(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$,
       whereas an explicit Euler step of the adjoint ODE from $t_{n+1}$ back
       to $t_n$ computes
       $\mathbf{a}_n=\mathbf{a}_{n+1}+h\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}$.
       Bound the difference of the two updates for a smooth $\mathbf{f}$.
       For a linear field the two coincide, and the text said that the gap
       to the gradient of the flow is then Euler's own error. Make this
       precise for the scalar program $x_N=(1+h\theta)^Nx_0$: show that the
       recursion computes the gradient $T\,x_N^2/(1+h\theta)$ that the text
       found, and that this equals
       $T\,x(T)^2\big(1-h\theta(1+\theta T)\big)+O(h^2)$.
    1. Differentiate one Heun step
       $\mathbf{x}_{n+1}=\mathbf{x}_n+\tfrac{h}{2}\big[\mathbf{f}(\mathbf{x}_n)+\mathbf{f}(\mathbf{u}_n)\big]$
       with $\mathbf{u}_n=\mathbf{x}_n+h\mathbf{f}(\mathbf{x}_n)$ to obtain
       its discrete adjoint recursion. Show that this recursion is a Heun
       step of the adjoint ODE from $t_{n+1}$ to $t_n$ in which
       $\mathbf J(\mathbf{x}_{n+1})$ is replaced by $\mathbf J(\mathbf{u}_n)$. At which order
       in $h$ do the two updates differ?
    1. For a linear field $\mathbf{f}(\mathbf{x})=\mathbf A\mathbf{x}$, one RK4 step
       multiplies the state by $R(h\mathbf A)$, where
       $R(z)=1+z+z^2/2+z^3/6+z^4/24$ is the stability function of RK4
       ([Section 38.2](#sec_mdl-euler-runge-kutta); Exercise
       [Rotating modes](#ex_mdl-odes-solvers-rotating-modes) there studies it on the
       imaginary axis). Show that the discrete
       adjoint of RK4 is an RK4 step of the adjoint ODE.
    1. Replace the Euler step of `loss_and_grad_unrolled` by an RK4 step,
       and compute the gradient of the unrolled loss by central finite
       differences instead of a hand-written backward sweep. Measure its gap
       to the continuous-adjoint gradient `g_cont` for $N=5$, $10$, $20$,
       $40$ and $80$ steps. The trapezoid rule that computes `g_cont` uses
       `n_quad = 2000` intervals and is accurate only to about $10^{-7}$, so
       refine it first. Which slope do you measure? Which order does the
       gradient computed through a solver of order $p$ inherit?

1. <a id="ex_mdl-neural-odes-liouville" name="ex_mdl-neural-odes-liouville"></a>[code] **Liouville's formula.** ●● The instantaneous change of variables
   followed a density along a trajectory. This exercise proves it a second
   way, through the Jacobian $\mathbf M(t)=D\Phi_t(\mathbf{x}_0)$ of the flow map
   itself.
    1. Differentiate
       $\tfrac{d}{dt}\Phi_t(\mathbf{x}_0)=\mathbf{f}(\Phi_t(\mathbf{x}_0),t)$
       with respect to $\mathbf{x}_0$ to obtain the variational equation
       $\dot{\mathbf M}=\mathbf J(\mathbf{x}(t),t)\,\mathbf M$ with $\mathbf M(0)=\mathbf{I}$.
    1. Prove Jacobi's formula
       $\tfrac{d}{dt}\det \mathbf M=\operatorname{tr}(\mathbf M^{-1}\dot{\mathbf M})\det \mathbf M$ for
       invertible $\mathbf M(t)$. *Hint: write
       $\det \mathbf M(t+h)=\det \mathbf M(t)\,\det\big(\mathbf{I}+h\mathbf M^{-1}\dot{\mathbf M}+O(h^2)\big)$
       and use the Lemma.*
    1. Conclude that
       $\log|\det D\Phi_T(\mathbf{x}_0)|=\int_0^T\operatorname{tr}\mathbf J(\mathbf{x}(t),t)\,dt$,
       and derive [Eq. 38.3.9](#eq_mdl-ode-cnf-likelihood) from the discrete
       change of variables [Eq. 38.3.7](#eq_mdl-ode-discrete-cov) applied to the
       bijection $\Phi_T$. For a linear field the result is the
       formula [Eq. 38.3.10](#eq_mdl-ode-jacobi).
    1. Integrate $\dot{\mathbf M}=\mathbf J\mathbf M$ with RK4 alongside the
       $8$-unit tanh field of [Continuous Normalizing Flows](#sec_mdl-continuous-normalizing-flows),
       in the cell that checks the trace integral (before the Hutchinson
       experiment reuses the names of its weights), and compare
       $\log|\det \mathbf M(1)|$ with the trace integral and the
       log-determinant that cell prints.

[Discussions](https://d2l.discourse.group/t/36868)

## Stochastic Differential Equations <a id="sec_mdl-sdes" name="sec_mdl-sdes"></a>

Every trajectory in the previous sections was fixed by its start, and a flow
never forgets where it came from: two starts always reach two different
ends. The diffusion models of [Chapter 17](23_chapter_diffusion-models.md#chap_diffusion) are built on
a process that does forget. Their *forward process* mixes new noise into its
state, a little at a time, until nothing of the start remains, and
generation, which runs it backward, has a known place to begin. Such a
process solves a differential equation too, but not one that ordinary
calculus can handle.

Let us begin with a case small enough to follow by hand. Take one number,
$x_0 = 2$. At each step keep $99\%$ of it and add an independent Gaussian
draw of standard deviation $\sqrt{0.02} \approx 0.14$:

$$
x_{k+1} = 0.99\, x_k + \sqrt{0.02}\; \xi_k, \qquad \xi_k \sim \mathcal{N}(0, 1).
$$

After $400$ steps the mean is $2 \cdot 0.99^{400} \approx 0.036$, and the
variance is close to $1$, where the $2\%$ that a step removes balances the
$0.02$ that it adds. Any other start ends in the same place, a draw from
nearly $\mathcal{N}(0, 1)$. One feature of the recurrence looks odd. If it
describes a process in continuous time with time step $h = 0.01$, then the
decay $0.99 = 1 - h$ changes $x$ by an amount of order $h$, but the noise
has size $\sqrt{h}$, not $h$. This choice is forced.
Noise of size $h$ would vanish as $h \to 0$, while noise of size $\sqrt{h}$
survives, and its square is of order $h$, the same order as the drift.
Ordinary calculus discards squares of small changes, so this one fact
requires a new calculus.

The limit of such noise is Brownian motion, named after the botanist Robert
Brown, who in 1827 watched particles from pollen grains jitter in water.
Norbert Wiener made it a mathematical object in 1923, and Kiyoshi Itô built
its calculus in the
1940s (Ito, 1944) on one rule: the squares of short Brownian increments
add up to the elapsed time, so the chain rule gains a second-derivative
term.

We build Brownian motion from coin flips and the calculus from that rule.
Then we solve the process behind the recurrence, the forward process of
[Section 17.2](23_chapter_diffusion-models.md#sec_diffusion-gaussian-paths). Given the start, its distribution at
every time is a Gaussian, so a diffusion model can noise its data to any
level in one draw. Simulation, and the measurement of its error, can wait
for a second reading. Only the rule for squares is hard to believe, and its
proof takes six lines.

<a id="sdes-imports" name="sdes-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Brownian Motion <a id="brownian-motion" name="brownian-motion"></a>

#### Noise as a Forward Process <a id="sec_mdl-why-randomness" name="sec_mdl-why-randomness"></a>

Before building any machinery, let us check what a forward process must do.
Starting from data distributed as $p_0 = p_{\textrm{data}}$, it must end at
one known distribution, whatever the data looked like,

$$
p_0 = p_{\textrm{data}} \;\longrightarrow\; p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

so that generation always knows where to start. No fixed flow does this for
two datasets at once. A flow is an invertible map $\Phi$
([Section 38.1](#sec_mdl-odes-solvers)), so if it carried two distributions $p$ and
$q$ to the same one, applying $\Phi^{-1}$ would show $p = q$.

Let us try three processes on two "datasets" that are as simple as datasets
can be: point masses at $x_0 = 2$ and at $x_0 = -2$.

- **Drift alone**, $\dot{x} = -x$. The solution $x(t) = x_0 e^{-t}$ puts the
  two starts at $\pm 2e^{-3} = \pm 0.0996$ at $t = 3$. They approach the
  point $0$, which is not a Gaussian, and at every finite time they are still
  two distinct points.
- **Noise alone**, $dX = \sqrt{2}\, dW$, which means
  $X_t = x_0 + \sqrt{2}\, W_t$ for a noise $W$ whose variance grows linearly
  in time (the next subsection constructs it). The distribution of $X_t$,
  its *law*, is $\mathcal{N}(x_0, 2t)$: each cloud keeps its center at
  $\pm 2$ while its standard deviation $\sqrt{2t}$ grows without bound ($2.45$ at $t = 3$). The
  start is forgotten only relative to this growing width, and there is no
  limiting law.
- **Both together**, $dX = -X\,dt + \sqrt{2}\, dW$. From either start the law
  at $t = 3$ is $\mathcal{N}(\pm 0.0996,\, 0.9975)$, as
  [The Ornstein--Uhlenbeck Process](#sec_mdl-ornstein-uhlenbeck) proves. The two laws are nearly
  indistinguishable from each other and from $\mathcal{N}(0, 1)$.

![One failure, one usable process and the one we use, from the two starts $x_0=\pm2$. Drift alone sends every start to the point $0$. Noise alone keeps each start as the center of a cloud whose two-standard-deviation envelope $x_0\pm2\sqrt{2t}$ (dashed) grows without bound. Both together carry every start into the same limiting law $\mathcal N(0,1)$, drawn sideways at the right. Green lines are the means.](img/mdl-dyn-sde-paths.svg)

<a id="fig_mdl-dyn-sde-paths" name="fig_mdl-dyn-sde-paths"></a>

[Figure: One failure, one usable process and the one we use, from the two…](#fig_mdl-dyn-sde-paths) draws the three. Only the first fails
outright. The second is usable, and is in use. Once its variance $2t$ is far
larger than that of the data, the start hardly matters. Processes of this
kind are called *variance-exploding*, because without a limiting law they
must make their final variance huge. The third is the running example of
this section, and the recurrence of the opening simulates it. Its drift pulls each start toward zero while the noise refills
the variance that the drift removes, and the two balance at variance $1$.

In general, a forward process of this kind is a deterministic vector field
plus a noise term. For data in $\mathbb{R}^d$ we write

$$
d\mathbf{X} \;=\; \underbrace{\mathbf{f}(\mathbf{X}, t)\,dt}_{\textrm{drift}}
\;+\; \underbrace{g(t)\,d\mathbf{W}}_{\textrm{diffusion}},
$$

<p align="right">(38.4.1)</p>

<a id="eq_mdl-sde-template" name="eq_mdl-sde-template"></a>

which reads: over a short time $dt$, the state moves by the velocity
$\mathbf{f}$ times $dt$ and receives a random kick whose size is set by the
noise amplitude $g$. The drift steers the mean, and the diffusion injects
variance. So far the kick $d\mathbf{W}$ is only a symbol. We give it a
meaning in one coordinate, and return to $\mathbb{R}^d$ only at the end of
the Itô calculus.

#### From Random Walks to the Wiener Process <a id="sec_mdl-wiener-process" name="sec_mdl-wiener-process"></a>

We put an object behind the symbol by taking the limit of the simplest random
process there is, a walk driven by coin flips. The limit explains the square
root in our recurrence.

Fix a step duration $\Delta t$ and let a walker take independent steps of size
$\pm\sqrt{\Delta t}$, each sign chosen by a fair coin. After $k$ steps, at time
$t = k\,\Delta t$, the position is a sum of $k$ independent mean-zero steps of
variance $\Delta t$ apiece. Variances of independent terms add
([Covariance](33_chapter_mdl-probability-statistics.md#subsec_mdl-covariance)), so

$$
\mathbb{E}\!\left[W^{(\Delta t)}_t\right] = 0,
\qquad
\textrm{Var}\!\left(W^{(\Delta t)}_t\right) = k\,\Delta t = t,
$$

whatever the step size. With $\Delta t = 0.01$, for instance, $100$ steps of
$\pm 0.1$ give variance $100 \cdot 0.01 = 1$ at time $1$. Steps of $\pm 0.01$
on the same clock would give variance $0.01$, and steps of $\pm 1$ would give
$100$. In general, steps of size $c\,\Delta t^{a}$ give variance
$c^2\, t\, \Delta t^{2a - 1}$ at time $t$,
which tends to $0$ for $a > \tfrac12$ and to $\infty$ for $a < \tfrac12$.
Only the square root leaves a finite nonzero variance in the limit, which is
why it returns in the noise term of every numerical scheme below.

As $\Delta t \to 0$ the number of steps before time $t$ grows without bound,
and the central limit theorem ([Gaussian](33_chapter_mdl-probability-statistics.md#subsec_mdl-gaussian-clt)) makes the
position Gaussian: a sum of many independent mean-zero terms with total
variance $t$ is approximately $\mathcal{N}(0, t)$.

The limit process is called **Brownian motion** or the **Wiener process**
(Wiener, 1923). It is defined by four properties:

1. $W_0 = 0$;
2. **independent increments**: for $s < t$, the increment $W_t - W_s$ is
   independent of the entire path up to time $s$;
3. **Gaussian increments**: $W_t - W_s \sim \mathcal{N}(0,\, t - s)$;
4. continuous sample paths.

That a process with these properties exists is Wiener's theorem, and that the
rescaled walks converge to it is Donsker's theorem; we take both as given.
The process spreads with standard deviation $\sqrt{t}$ forever
([Figure: One coin-flip walk of $1000$ steps $\pm\sqrt{0.001}$, viewed on…](#fig_mdl-dyn-brownian-paths)), and its increments have the form

$$
\Delta W \;=\; W_{t + \Delta t} - W_t \;=\; \sqrt{\Delta t}\;\xi,
\qquad \xi \sim \mathcal{N}(0, 1),
$$

<p align="right">(38.4.2)</p>

<a id="eq_mdl-sde-increment" name="eq_mdl-sde-increment"></a>

a standard normal draw scaled by $\sqrt{\Delta t}$.

![One coin-flip walk of $1000$ steps $\pm\sqrt{0.001}$, viewed on meshes $\Delta t=0.1$, $0.01$ and $0.001$ (faint gray: the full path). Each view is itself a random walk with step variance $\Delta t$; refining the mesh fills in detail without changing the large-scale path. At each fixed time the spread follows the $\pm\sqrt t$ and $\pm2\sqrt t$ envelopes.](img/mdl-dyn-brownian-paths.svg)

<a id="fig_mdl-dyn-brownian-paths" name="fig_mdl-dyn-brownian-paths"></a>

Independent increments also fix how the values of $W$ at two times are
related. For $s \le t$ write $W_t = W_s + (W_t - W_s)$. The increment is
independent of $W_s$ and has mean zero, so
$\textrm{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = s = \min(s, t)$: the walk
carries its position at time $s$ forward and adds noise that is uncorrelated
with it. The formula is worth more than its one-line proof suggests.
Jointly Gaussian values are determined by their means and covariances, so a
process with jointly Gaussian values at any finite set of times, mean zero,
covariance $\min(s, t)$ and continuous paths is a Brownian motion.

The same increments make the path rough. Brownian paths are continuous but
nowhere differentiable, a theorem of Paley, Wiener, and Zygmund
(Paley et al., 1933). The increment scaling
[Eq. 38.4.2](#eq_mdl-sde-increment) gives the heuristic reason:

$$
\left|\frac{\Delta W}{\Delta t}\right|
= \frac{|\xi|}{\sqrt{\Delta t}}
\;\longrightarrow\; \infty
\quad \textrm{in probability as } \Delta t \to 0,
$$

so a difference quotient grows without bound as the step shrinks. This is not
a proof (it rules out a derivative at each fixed time, while "nowhere"
concerns all times at once), but it shows the obstruction.

Rescaling time by a factor $c$ and space by $\sqrt{c}$ returns a Brownian
motion (Exercise [Brownian scaling and exit times](#ex_mdl-sdes-brownian-scaling-exit-times)), so zooming
in on a path shows the same roughness at every scale, where a differentiable
curve would flatten into its tangent. Hence $dW/dt$ does not exist, and $dW$
has to be given a meaning inside integrals. The Itô calculus supplies that
meaning.

#### Simulation of Brownian Paths <a id="simulation-of-brownian-paths" name="simulation-of-brownian-paths"></a>

The increment form [Eq. 38.4.2](#eq_mdl-sde-increment) is also a simulation recipe:
take cumulative sums of $\sqrt{\Delta t}\,\xi$ steps. We generate $20{,}000$
paths on $[0, 1]$ in $500$ steps and put a question to them. At any one time
$W_t \sim \mathcal{N}(0, t)$, so $95.4\%$ of the paths lie inside
$\pm 2\sqrt{t}$, the outer envelope of [Figure: One coin-flip walk of $1000$ steps $\pm\sqrt{0.001}$, viewed on…](#fig_mdl-dyn-brownian-paths).
What fraction stays inside the envelope at all times? It is worth a guess
before running the cell.

<a id="sdes-brownian-paths" name="sdes-brownian-paths"></a>

```python
rng = np.random.default_rng()
T_bm, n_bm, n_paths = 1.0, 500, 20000
dt_bm = T_bm / n_bm
dW_bm = np.sqrt(dt_bm) * rng.standard_normal((n_paths, n_bm))
W_bm = np.cumsum(dW_bm, axis=1)              # W at t = dt, 2 dt, ..., 1
band = 2 * np.sqrt(dt_bm * np.arange(1, n_bm + 1))  # 2 sqrt(t) on the grid
inside = np.abs(W_bm) < band
print(f'inside +-2 sqrt(t) at t = 1:   {inside[:, -1].mean():.3f}'
      '   (Gaussian: 0.954)')
for stride in (10, 1):                       # same paths, coarse then fine grid
    print(f'inside at all {n_bm // stride} grid times: '
          f'{inside[:, stride - 1::stride].all(axis=1).mean():.3f}')
```

At the single time $t = 1$ the fraction is about $95\%$, as it must be. But
only about seven paths in ten are inside at each of $50$ equally spaced
times, and only a little over half at all $500$. A band that holds at each
time does not hold for a path: every look is another chance to find the path
outside. Watched at every instant, no path stays inside, since near $t = 0$
a Brownian path crosses $\pm 2\sqrt{t}$ again and again (the law of the
iterated logarithm, which we do not prove). A statement about the law at one time is
much weaker than a statement about whole paths, and the two return as the
weak and the strong error of a simulation
([Strong and Weak Convergence](#sec_mdl-sde-strong-weak)).

### Itô Calculus <a id="ito-calculus" name="ito-calculus"></a>

#### Quadratic Variation <a id="sec_mdl-quadratic-variation" name="sec_mdl-quadratic-variation"></a>

Ordinary calculus stops its Taylor expansions at first order because the
square of a small change is negligible. For Brownian motion this fails, and
the result of this subsection says by how much. It is the one on which the
rest of the section rests.

Take a partition $0 = t_0 < t_1 < \cdots < t_n = t$ with increments
$\Delta t_i = t_{i+1} - t_i$ and mesh $h_{\max} = \max_i \Delta t_i$, and add
up the squared increments of a path along it. For a differentiable path $x$
with $|x'| \le M$, the mean value theorem gives
$|\Delta x_i| \le M\, \Delta t_i$, so

$$
\sum_{i} (\Delta x_i)^2
\;\le\; M^2 \sum_i \Delta t_i^2
\;\le\; M^2\, h_{\max}\, t
\;\longrightarrow\; 0
$$

as the mesh shrinks: a smooth increment squared is of order $\Delta t^2$. A
Brownian increment squared is of order $\Delta t$, since
$\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$, and these add up to $t$ however
fine the mesh ([Figure: Running sums of squared increments along one Brownian path for meshes…](#fig_mdl-dyn-qv-convergence)). The sum is random, but
its fluctuations vanish in the limit.

**Proposition (quadratic variation of Brownian motion).** *As the mesh
$h_{\max} \to 0$,*

$$
Q_n \;=\; \sum_{i=0}^{n-1} \left(W_{t_{i+1}} - W_{t_i}\right)^2
\;\longrightarrow\; t
\quad \textrm{in mean square:} \quad
\mathbb{E}\!\left[(Q_n - t)^2\right] \to 0.
$$

<p align="right">(38.4.3)</p>

<a id="eq_mdl-sde-qv" name="eq_mdl-sde-qv"></a>

**Proof.** Each increment is $\mathcal{N}(0, \Delta t_i)$, so
$\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$ and
$\mathbb{E}[Q_n] = \sum_i \Delta t_i = t$ for every partition. For the
spread, a Gaussian has fourth moment $3\,\Delta t_i^2$, so
$\textrm{Var}\!\left((\Delta W_i)^2\right) = 3\Delta t_i^2 - \Delta t_i^2
= 2\Delta t_i^2$; the increments are independent, so their variances add:

$$
\mathbb{E}\!\left[(Q_n - t)^2\right] = \textrm{Var}(Q_n)
= \sum_i 2\,\Delta t_i^2
\;\le\; 2\,h_{\max} \sum_i \Delta t_i = 2\,h_{\max}\, t \;\longrightarrow\; 0,
$$

and mean-square convergence follows. $\blacksquare$

The statement deserves a second look: every increment is random, and in the
limit the sum of their squares is not. On a uniform grid with $n$ intervals
of $[0, 1]$ the proof gives the sum a standard deviation of $\sqrt{2/n}$,
which is $0.35$ for $n = 16$ and $0.003$ for $n = 2^{18}$.

![Running sums of squared increments along one Brownian path for meshes of $n = 16$, $256$, and $4096$ intervals (darker shades are finer meshes). The sums approach $y = t$, whereas the sums for the smooth path $\sin 2\pi t$ (gray) shrink like $2\pi^2/n$.](img/mdl-dyn-qv-convergence.svg)

<a id="fig_mdl-dyn-qv-convergence" name="fig_mdl-dyn-qv-convergence"></a>

The proposition is usually written as the **Itô multiplication table**, the
working rules for products of differentials:

$$
(dW)^2 = dt, \qquad dW\,dt = 0, \qquad (dt)^2 = 0.
$$

<p align="right">(38.4.4)</p>

<a id="eq_mdl-sde-ito-table" name="eq_mdl-sde-ito-table"></a>

The first rule is [Eq. 38.4.3](#eq_mdl-sde-qv) in shorthand, and it is a statement
about sums. A single squared increment is $\Delta t\,\xi^2$, which is rarely
close to $\Delta t$: about one time in four it is below a tenth of
$\Delta t$, and about one time in six it is above twice $\Delta t$. Only the
sum over many steps settles, as the proof showed. (For the coin-flip walk
every squared step equals $\Delta t$, and nothing needs to settle.) The other
two rules record that $dW\,dt$, of size $\Delta t^{3/2}$, and $(dt)^2$ vanish
faster than $\Delta t$ and contribute nothing in the limit.

At fine meshes the fluctuations are so small that a single path shows the
limit. We sample a path on $2^{18}$ intervals of $[0, 1]$, view it on coarser
subgrids, and print its sum of squares next to the predicted standard
deviation. For comparison we print the same sum for the smooth path
$x(t) = \sin 2\pi t$ next to $2\pi^2/n$, the mesh $1/n$ times
$\int_0^1 x'(t)^2\,dt = 2\pi^2$.

<a id="sdes-quadratic-variation" name="sdes-quadratic-variation"></a>

```python
n_fine = 2**18
dW_qv = np.sqrt(1.0 / n_fine) * rng.standard_normal(n_fine)
W_qv = np.concatenate([[0.0], np.cumsum(dW_qv)])
print(f'{"n":>7} {"QV of W":>8} {"sqrt(2/n)":>10} {"QV of sin":>10}'
      f' {"2 pi^2/n":>9}')
for k in range(4, 19, 2):
    n = 2**k
    W_n = W_qv[::n_fine // n]                 # the same path on a coarser grid
    s_n = np.sin(2 * np.pi * np.linspace(0, 1, n + 1))
    print(f'{n:7d} {np.sum(np.diff(W_n)**2):8.4f} {np.sqrt(2 / n):10.4f} '
          f'{np.sum(np.diff(s_n)**2):10.6f} {2 * np.pi**2 / n:9.6f}')
```

The Brownian column scatters around $1$ with the standard deviation
$\sqrt{2/n}$ that the proof predicts. On $16$ intervals it typically lands
between about $0.5$ and $1.6$, and at $n = 2^{18}$ it is within about $0.01$
of $1$. The smooth column is still $1.22$ at $n = 16$, but it shrinks like
$2\pi^2/n$ and agrees with that prediction to three digits from $n = 256$
on.

#### The Itô Integral <a id="sec_mdl-ito-integral" name="sec_mdl-ito-integral"></a>

The rough path forces us to define integrals against $dW$ directly. We start
with the simplest one, $\int_0^t W\,dW$, and find that the usual Riemann-sum
definition does not single out an answer.

For a smooth integrator, Riemann sums with the integrand evaluated at the left
endpoint, the right endpoint, or the midpoint of each interval all converge to
the same limit. Here they do not. With $W$ itself as the integrand, the
right-endpoint sum exceeds the left-endpoint sum by

$$
\sum_i W_{t_{i+1}}\,\Delta W_i - \sum_i W_{t_i}\,\Delta W_i
= \sum_i \left(W_{t_{i+1}} - W_{t_i}\right)\Delta W_i = \sum_i (\Delta W_i)^2
\;\longrightarrow\; t,
$$

by the proposition just proved. The two discretizations of "the same"
integral disagree by a finite, deterministic amount. Let us look at one path
with $1000$ steps.

<a id="sdes-left-right-sums" name="sdes-left-right-sums"></a>

```python
n_lr = 1000
dt_lr = 1.0 / n_lr
t_lr = np.linspace(0, 1, n_lr + 1)
dW_lr = np.sqrt(dt_lr) * rng.standard_normal(n_lr)
W_lr = np.concatenate([[0.0], np.cumsum(dW_lr)])
left = np.sum(W_lr[:-1] * dW_lr)              # integrand at the left endpoint
right = np.sum(W_lr[1:] * dW_lr)              # integrand at the right endpoint
print(f'left sum {left:.4f}   right sum {right:.4f}')
print(f'right - left {right - left:.4f}   sum of (dW)^2 {np.sum(dW_lr**2):.4f}')
```

The left sum is a random number that changes from run to run. The right sum
exceeds it by the sum of squared increments in every printed digit, as the
identity above says it must. What the run adds is the size of the gap. It
usually lies within about $0.1$ of $1$ (its standard deviation is
$\sqrt{2/1000} \approx 0.045$), and a finer mesh would not close it.

Both sums have limits, and we can find them with what we have. Their total
telescopes, because
$\left(W_{t_{i+1}} + W_{t_i}\right)\Delta W_i = W_{t_{i+1}}^2 - W_{t_i}^2$
adds up to $W_t^2$ on every partition, and their difference tends to $t$.
Hence the left sum tends to $\tfrac12\left(W_t^2 - t\right)$ and the right
sum to $\tfrac12\left(W_t^2 + t\right)$, in mean square. Ordinary calculus
would answer $\tfrac12 W_t^2$, which is neither limit but their average. We
must choose an evaluation point, and the choice changes the answer. Which of
the two sums should be the integral?

Itô's choice is the left endpoint, so that the integrand never sees the
coming increment. A fair game explains why. Think of
$\Delta W_i$ as the outcome of the $i$-th fair bet and of $H_i$ as the stake
placed on it. A gambler must choose the stake from what is known at time
$t_i$, before the bet is settled, and the total winnings are
$\sum_i H_i\,\Delta W_i$. Because the increment $\Delta W_i$ is independent of
everything known at $t_i$, including $H_i$, each bet has expected winnings
$\mathbb{E}[H_i\,\Delta W_i] = \mathbb{E}[H_i]\,\mathbb{E}[\Delta W_i] = 0$, so
no betting strategy has positive expected winnings. A stake that could peek at
the outcome would make money on average. The right-endpoint sum places such
a stake, and its mean is indeed $t$, not zero.

The definition writes this rule down. An integrand is *predictable* if its
value on each interval is decided before the increment over that interval is
drawn. A **simple predictable process** $H$ is
constant on each interval, $H_s = H_i$ for $s \in (t_i, t_{i+1}]$, where $H_i$
is determined by the path up to time $t_i$ and $\mathbb{E}[H_i^2] < \infty$.
Its **Itô integral** is the sum of the winnings,

$$
\int_0^t H_s \, dW_s
\;=\; \sum_i H_i\left(W_{t_{i+1}}-W_{t_i}\right).
$$

<p align="right">(38.4.5)</p>

<a id="eq_mdl-sde-ito-integral" name="eq_mdl-sde-ito-integral"></a>

The fair-game argument shows that it has mean zero,
$\mathbb{E}\!\left[\int_0^t H\,dW\right] = 0$. Its variance is computable as
well.

**Proposition (Itô isometry).** *For a simple predictable $H$,*

$$
\mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^{\!2}\,\right]
\;=\; \int_0^t \mathbb{E}\!\left[H_s^2\right] ds.
$$

<p align="right">(38.4.6)</p>

<a id="eq_mdl-sde-ito-isometry" name="eq_mdl-sde-ito-isometry"></a>

**Proof.** Expand the square of the sum in
[Eq. 38.4.5](#eq_mdl-sde-ito-integral). The step that needs care is the cross terms.
A cross term with $i < j$ contains the factor $\Delta W_j$, which is
independent of everything known at time $t_j$, including the product
$H_i\,\Delta W_i\,H_j$. So the expectation factorizes:
$\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\, \Delta W_j\right] =
\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\right]\mathbb{E}[\Delta W_j] = 0$.
A diagonal term factorizes the same way into
$\mathbb{E}\!\left[H_i^2\right]\mathbb{E}\!\left[(\Delta W_i)^2\right] =
\mathbb{E}\!\left[H_i^2\right]\Delta t_i$. Summing the diagonal gives
$\sum_i \mathbb{E}[H_i^2]\,\Delta t_i = \int_0^t \mathbb{E}[H_s^2]\,ds$.
$\blacksquare$

The isometry also carries the definition beyond step processes, to
integrands such as $H = W$ itself. It says that $H \mapsto \int H\,dW$
preserves the norm $\|H\|^2 = \int_0^t \mathbb{E}[H_s^2]\,ds$. So if simple
predictable processes converge to $H$ in this norm, their integrals converge
in mean square, and the limit is taken as the definition of $\int_0^t H\,dW$.
The zero mean and the isometry survive the limit and hold for every
predictable $H$ of finite norm, and the left-endpoint sums of a continuous
integrand of this kind converge to its integral. We do not prove these
statements; see Oksendal (2003), chapter 3.

The integral we started from now has a value, the limit of its left-endpoint
sums:

$$
\int_0^t W_s\,dW_s = \tfrac12\left(W_t^2 - t\right).
$$

<p align="right">(38.4.7)</p>

<a id="eq_mdl-sde-wdw" name="eq_mdl-sde-wdw"></a>

This is the answer of ordinary calculus minus $t/2$. The $-t/2$ gives it the
mean zero that a fair game must have, since $\mathbb{E}[W_t^2] = t$. The
isometry can be checked on it too. It turns the variance of a noise integral
into an ordinary integral of a second moment, here
$\int_0^1 \mathbb{E}[W_s^2]\,ds = \int_0^1 s\,ds = \tfrac12$ at $t = 1$, and
the closed form agrees: $W_1^2$ is a squared standard normal, with variance
$2$, so $\textrm{Var}\big(\tfrac12(W_1^2 - 1)\big) = \tfrac14 \cdot 2 = \tfrac12$.

The other evaluation points define other integrals. The midpoint choice, or
the average of the left and right sums, defines the *Stratonovich integral*
(Stratonovich, 1966). It obeys the ordinary chain rule, as the average
$\tfrac12 W_t^2$ above suggests, but gives up the zero mean, because its
integrand sees half of the coming increment. This book
uses Itô's convention, for two reasons: the zero mean makes expectations
easy, and the simplest simulation step, which evaluates the coefficients at
the start of the step, is an Itô sum
(Exercise [Itô versus Stratonovich](#ex_mdl-sdes-ito-versus-stratonovich)).

#### Drift, Diffusion, and Solutions <a id="sec_mdl-sde-definition" name="sec_mdl-sde-definition"></a>

With the integral in hand, the forward-process template
[Eq. 38.4.1](#eq_mdl-sde-template) acquires a meaning. A **stochastic differential
equation** is written

$$
dX = f(X, t)\,dt + g(X, t)\,dW,
$$

<p align="right">(38.4.8)</p>

<a id="eq_mdl-sde-general" name="eq_mdl-sde-general"></a>

and the differential form is shorthand for the integral equation

$$
X_t = X_0 + \int_0^t f(X_s, s)\,ds + \int_0^t g(X_s, s)\,dW_s,
$$

an ordinary integral plus an Itô integral. Over a short step, with the
coefficients frozen at its start, $\mathbb{E}[dX] = f\,dt$ and
$\textrm{Var}(dX) = g^2\,dt$. So the **drift** $f$ is the conditional mean
velocity, and the **diffusion** coefficient $g$ sets the rate $g^2$ at which
variance is pumped in. With $g \equiv 0$ the equation is the ODE of
[Section 38.1](#sec_mdl-odes-solvers), and with $f \equiv 0$ and a constant $g$ it
is the noise-only process $X_t = X_0 + g\,W_t$ of
[Figure: One failure, one usable process and the one we use, from the two…](#fig_mdl-dyn-sde-paths).

What is a solution? For an ODE it is one curve. Here it is one curve for
each Brownian path. If $f$ and $g$ are Lipschitz in $x$ and grow at most
linearly, $|f(x, t)| + |g(x, t)| \le C(1 + |x|)$, and $X_0$ is independent of
$W$ with $\mathbb{E}[X_0^2] < \infty$, then the start and the Brownian path
determine the solution path uniquely (Oksendal (2003), Theorem 5.2.1).
The proof is a stochastic version of the Picard iteration of
[Existence and Uniqueness](#sec_mdl-ode-existence-uniqueness), with the isometry in place of the
integral bound. All the randomness therefore sits in $W$. Running the
equation many times from the same start with fresh noise gives a cloud of
paths like those of [Figure: One failure, one usable process and the one we use, from the two…](#fig_mdl-dyn-sde-paths), and what a generative
model cares about is the law of the cloud at each time.

One distinction will matter when we simulate. Noise is **additive** if its
amplitude depends on time only, $g = g(t)$, as in the template
[Eq. 38.4.1](#eq_mdl-sde-template) and in every diffusion-model SDE of this
chapter, the running example among them. It is **multiplicative** if the
amplitude depends on the state, $g = g(X, t)$, as for a stock price whose
fluctuations are proportional to its level. The difference looks cosmetic,
but it decides how accurately a simulated path follows the true one
([Strong and Weak Convergence](#sec_mdl-sde-strong-weak)).

#### Itô's Lemma <a id="sec_mdl-ito-lemma" name="sec_mdl-ito-lemma"></a>

To compute with an SDE we need the chain rule: if $X$ solves an SDE, what
equation does a function $\phi(X_t, t)$ solve? The ordinary chain rule would
give $d(W^2) = 2W\,dW$, and we know that this is wrong, since
$\int_0^t 2W\,dW = W_t^2 - t$ by [Eq. 38.4.7](#eq_mdl-sde-wdw). Something is
missing.

One step of a walk shows where the missing term comes from, and what it is
for other functions. Take $\phi(x) = x^2$ and one step
$\pm\sqrt{\Delta t}$ from $x$, each sign with probability $\tfrac12$. The
average of $\phi$ after the step is

$$
\tfrac12\left[(x + \sqrt{\Delta t})^2 + (x - \sqrt{\Delta t})^2\right]
= x^2 + \Delta t
= \phi(x) + \tfrac12\phi''(x)\,\Delta t ,
$$

since $\phi'' = 2$. The rise comes from the square of the step, which for a
coin flip is $\Delta t$ every time, and which the ordinary chain rule throws
away.

With $x = 0.7$ and $\Delta t = 0.25$ the step lands at $0.2$ or $1.2$, where
$\phi$ is $0.04$ or $1.44$. The average $0.74$ lies above $\phi(0.7) = 0.49$
by $0.25 = \Delta t$ ([Figure: The Itô correction as Jensen's gap](#fig_mdl-dyn-ito-jensen)). A convex function
gains from symmetric noise, and because a squared Brownian increment is of
order $dt$, the gain per unit time, $\tfrac12\phi''$, does not vanish in
the limit.

![The Itô correction as Jensen's gap. One step of $\pm\sqrt{\Delta t}$ from $x$ moves a convex $\phi$ to an average that lies above $\phi(x)$ by $\tfrac12\phi''(x)\,\Delta t$; here $\phi=x^2$, $x=0.7$, $\Delta t=0.25$, and the gap is $0.25$.](img/mdl-dyn-ito-jensen.svg)

<a id="fig_mdl-dyn-ito-jensen" name="fig_mdl-dyn-ito-jensen"></a>

The general formula comes from the same computation. Let $X$ solve
$dX = f\,dt + g\,dW$ and let $\phi(x, t)$ be smooth. A small change of
$\phi$, expanded to second order because first order is no longer enough, is

$$
d\phi = \phi_t\,dt + \phi_x\,dX + \tfrac12 \phi_{xx}\,(dX)^2 + \cdots.
$$

Substitute $dX = f\,dt + g\,dW$ and multiply out $(dX)^2$ with the table
[Eq. 38.4.4](#eq_mdl-sde-ito-table):

$$
(dX)^2 = f^2 (dt)^2 + 2 f g\, dt\, dW + g^2 (dW)^2 = g^2\,dt.
$$

The drift and cross terms vanish, and the noise term survives at first
order. Collecting terms gives the chain rule of stochastic calculus. What we
have given is a heuristic derivation, so we state the result as a theorem
without proof.

**Theorem (Itô's lemma).** *Let $X$ solve $dX = f\,dt + g\,dW$ under the
conditions of the previous subsection, and let $\phi \in C^{1,2}$, once
continuously differentiable in time and twice in the state. Then
$Y_t = \phi(X_t, t)$ satisfies*

$$
d\phi \;=\; \left(\phi_t + f\,\phi_x + \tfrac12 g^2\,\phi_{xx}\right) dt
\;+\; g\,\phi_x \, dW.
$$

<p align="right">(38.4.9)</p>

<a id="eq_mdl-sde-ito-lemma" name="eq_mdl-sde-ito-lemma"></a>

This is the working formula of the subject: the ordinary chain rule, plus
half the second derivative times the rate at which variance arrives. The new
term $\tfrac12 g^2 \phi_{xx}\,dt$ is called the **Itô correction**. The proof
has to control the remainder terms of the Taylor expansion in mean square
(Oksendal (2003), chapter 4), and it needs both derivatives in the
state: the lemma does not apply as stated to a function with a kink, such as
$\phi(x) = |x|$.

**Example 1: $W^2$.** Take $X = W$ (so $f = 0$, $g = 1$) and $\phi(x) = x^2$.
The lemma gives $d(W^2) = 2W\,dW + dt$, with the $dt$ that the ordinary chain
rule dropped. In integrated form this is $W_t^2 = \int_0^t 2W_s\,dW_s + t$,
which is [Eq. 38.4.7](#eq_mdl-sde-wdw) again. One line of the lemma has replaced
the telescoping sums.

The correction can be watched as it accumulates. On any grid the gap between
$W_t^2$ and the left-endpoint sum for $\int_0^t 2W\,dW$ telescopes,
$W_t^2 - \sum_{t_i < t} 2W_{t_i}\Delta W_i = \sum_{t_i < t} (\Delta W_i)^2$, so it
is the running quadratic variation and should follow the line $t$. We reuse
the path of the left and right sums.

<a id="sdes-ito-correction" name="sdes-ito-correction"></a>

```python
ito = np.concatenate([[0.0], np.cumsum(2 * W_lr[:-1] * dW_lr)])  # int 2W dW
gap = W_lr**2 - ito
print(f'final gap W_1^2 - int 2W dW = {gap[-1]:.4f}   (Ito correction: t = 1)')
print(f'max |gap_t - t| along the path = {np.abs(gap - t_lr).max():.4f}')
d2l.plot(t_lr, [W_lr**2, ito, ito + t_lr], 't', 'value',
         legend=['$W_t^2$', 'naive $\\int_0^t 2W\\,dW$',
                 '$\\int_0^t 2W\\,dW + t$'], figsize=(5, 3))
```

The curve labeled naive is the Itô integral $\int_0^t 2W\,dW$, which the
ordinary chain rule would take for $W_t^2$. It sags below $W_t^2$, and adding
$t$ puts it back on top. Along the whole path the gap usually stays within
about $0.1$ of $t$, since by the proof of [Eq. 38.4.3](#eq_mdl-sde-qv) its standard
deviation at time $t$ is $\sqrt{2t\,\Delta t} \le 0.045$ on this grid. At
$t = 1$ the gap is the sum of squared increments that the earlier cell
printed.

**Example 2: geometric Brownian motion.** The SDE
$dX = \mu X\,dt + \nu X\,dW$ with $X_0 > 0$ models a quantity that grows at
mean rate $\mu$ with noise proportional to its size. It is Samuelson's model
of a stock price (Samuelson, 1965), on which the option-pricing formula
of Black and Scholes rests (Black & Scholes, 1973). Its noise is
multiplicative. Apply the lemma to
$\phi(x) = \log x$, with $\phi' = 1/x$, $\phi'' = -1/x^2$, and
$g^2 = \nu^2 x^2$. The logarithm is smooth only for $x > 0$, so assume for
the moment that $X$ stays positive:

$$
d\log X = \left(\mu - \tfrac12\nu^2\right) dt + \nu\, dW,
\qquad\textrm{so}\qquad
X_t = X_0 \exp\!\left(\left(\mu - \tfrac12\nu^2\right) t + \nu W_t\right).
$$

<p align="right">(38.4.10)</p>

<a id="eq_mdl-sde-gbm" name="eq_mdl-sde-gbm"></a>

The formula we obtain is positive, and the lemma applied to it as a function
of $W_t$ and $t$ confirms that it solves the equation, which removes the
assumption. The $-\tfrac12\nu^2$ is the correction with $\phi'' < 0$: a concave function
loses from symmetric noise. Noise therefore lowers the typical growth rate
$\mu - \tfrac12\nu^2$ below the mean growth rate $\mu$, and
Exercise [Geometric Brownian motion and the $-\nu^2/2$ correction](#ex_mdl-sdes-geometric-brownian-motion-correction) shows how
far the mean and the median of $X_t$ drift apart. We will measure simulation
errors against this exact solution.

In several dimensions the pattern is the same, and we take the result as
given (Oksendal, 2003). For
$d\mathbf{X} = \mathbf{f}\,dt + \mathbf{G}\,d\mathbf{W}$
with $\mathbf{X} \in \mathbb{R}^d$, a matrix $\mathbf{G}$, and a Brownian
motion $\mathbf{W}$ whose coordinates are independent scalar Brownian
motions, the multiplication table reads $dW_i\, dW_j = \delta_{ij}\,dt$,
and a twice continuously differentiable $\phi$ satisfies

$$
d\phi(\mathbf{X}) \;=\; \nabla\phi \cdot d\mathbf{X}
\;+\; \tfrac12 \sum_{i,j} \left(\mathbf{G} \mathbf{G}^\top\right)_{ij}
\frac{\partial^2\phi}{\partial x_i\, \partial x_j} \; dt .
$$

<p align="right">(38.4.11)</p>

<a id="eq_mdl-ito-multivariate" name="eq_mdl-ito-multivariate"></a>

The correction weights each second derivative by the covariance rate
$\mathbf{G}\mathbf{G}^\top$ of the noise. The diffusion-model SDEs of this
chapter treat every coordinate alike, $\mathbf{G} = g(t)\,\mathbf{I}$, and for
them it reduces to
$\tfrac12 g(t)^2 \sum_i \partial^2\phi/\partial x_i^2\; dt$, a multiple of the
Laplacian of $\phi$. The next section needs the lemma in this form.

### The Ornstein--Uhlenbeck Process <a id="sec_mdl-ornstein-uhlenbeck" name="sec_mdl-ornstein-uhlenbeck"></a>

The running example now gets its name and its solution. The
Ornstein--Uhlenbeck (OU) process (Uhlenbeck & Ornstein, 1930) is

$$
dX = -\theta X \, dt + g\,dW, \qquad \theta > 0,
$$

<p align="right">(38.4.12)</p>

<a id="eq_mdl-sde-ou" name="eq_mdl-sde-ou"></a>

the decay ODE $\dot{x} = -\theta x$ of [Linear ODEs and Stability](#sec_mdl-linear-odes-stability)
with noise of constant amplitude $g$ added. Its authors wrote it for the
velocity of a particle that is kicked by molecules and slowed by friction.
The drift
pulls excursions back toward zero at rate $\theta$, and the noise keeps
producing new ones ([Figure: Mean reversion](#fig_mdl-dyn-ou-mean-reversion)). The recurrence
of the opening is this process with $\theta = 1$ and $g = \sqrt{2}$, advanced
on a grid with step $h = 0.01$ by freezing the drift over each step: one step
multiplies by $1 - \theta h = 0.99$ and adds noise of standard deviation
$g\sqrt{h} = \sqrt{0.02}$.

![Mean reversion. The drift $-\theta x$ (arrows) pulls every path toward $0$ at rate $\theta=1$ while noise of amplitude $g=\sqrt2$ keeps it moving; paths from three starts forget them within a few multiples of $1/\theta$ and then fluctuate inside the band of two standard deviations of the limiting law, $\pm2\sqrt{g^2/2\theta}=\pm2$ (labeled stationary). Right: its density.](img/mdl-dyn-ou-mean-reversion.svg)

<a id="fig_mdl-dyn-ou-mean-reversion" name="fig_mdl-dyn-ou-mean-reversion"></a>

#### The Transition Kernel <a id="the-transition-kernel" name="the-transition-kernel"></a>

The OU process is one of the few SDEs whose law is known in closed form at
every time, and this is why diffusion models are built on it. The law of
$X_t$ given the start $X_0 = x_0$, read as a function of the start, is called
the *transition kernel* (no relation to the kernels of a convolution). For
the OU process it is Gaussian. Of all the results of this section, this is
the one the rest of the book uses most.

**Proposition (OU transition kernel).** *For the OU process
[Eq. 38.4.12](#eq_mdl-sde-ou),*

$$
X_t \mid X_0 = x_0 \;\sim\; \mathcal{N}\!\left(
x_0\, e^{-\theta t},\;
\frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)
\right).
$$

<p align="right">(38.4.13)</p>

<a id="eq_mdl-sde-ou-kernel" name="eq_mdl-sde-ou-kernel"></a>

**Proof.** The integrating factor $e^{\theta t}$ solved the decay equation
with an input in [Linear Systems with an Input](#subsec_mdl-ode-driven-linear) (by the variation of
constants formula), and it works
when the input is noise. Apply Itô's lemma [Eq. 38.4.9](#eq_mdl-sde-ito-lemma) to
$\phi(x, t) = e^{\theta t} x$, for which
$\phi_t = \theta e^{\theta t} x$, $\phi_x = e^{\theta t}$, and
$\phi_{xx} = 0$, so there is no correction:

$$
d\!\left(e^{\theta t} X_t\right)
= \left(\theta e^{\theta t} X_t - \theta e^{\theta t} X_t\right) dt
+ e^{\theta t} g\,dW_t
= g\, e^{\theta t}\,dW_t.
$$

The drift cancels, and integrating from $0$ to $t$ and multiplying by
$e^{-\theta t}$ gives

$$
X_t = X_0\, e^{-\theta t} + g \int_0^t e^{-\theta (t - s)}\, dW_s .
$$

<p align="right">(38.4.14)</p>

<a id="eq_mdl-sde-ou-solution" name="eq_mdl-sde-ou-solution"></a>

The remaining integral has a deterministic integrand, so it is a limit of
weighted sums of independent Gaussian increments and is Gaussian with mean
zero (we grant that mean-square limits of Gaussians are Gaussian). The Itô
isometry [Eq. 38.4.6](#eq_mdl-sde-ito-isometry) gives its variance:

$$
\textrm{Var}(X_t \mid X_0)
= g^2 \int_0^t e^{-2\theta (t - s)}\, ds
= \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right).
\qquad \blacksquare
$$

The solution [Eq. 38.4.14](#eq_mdl-sde-ou-solution) reads as a fading memory. The
start decays at rate $\theta$, and a noise kick from time $s$ survives with
weight $e^{-\theta(t-s)}$: recent noise counts, old noise is forgotten. In the
recurrence a kick from $k$ steps ago survives with weight
$0.99^k \approx e^{-0.01k}$. Every later section,
and [Section 17.2](23_chapter_diffusion-models.md#sec_diffusion-gaussian-paths) in the main text, writes the
kernel with two coefficients, the mean factor and the standard deviation,

$$
\alpha_t = e^{-\theta t}, \qquad
\sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right),
\qquad\textrm{so that}\qquad
X_t \mid X_0 = x_0 \sim \mathcal{N}\!\left(\alpha_t x_0,\, \sigma_t^2\right).
$$

<p align="right">(38.4.15)</p>

<a id="eq_mdl-sde-kernel-coefficients" name="eq_mdl-sde-kernel-coefficients"></a>

The data enter only through the mean $\alpha_t x_0$, and the noise only
through the variance $\sigma_t^2$. For the running example ($\theta = 1$,
$g = \sqrt{2}$, $\sigma_t^2 = 1 - e^{-2t}$) started at $x_0 = 2$, the kernel is
$\mathcal{N}(1.213,\, 0.795^2)$ at $t = 0.5$, $\mathcal{N}(0.736,\, 0.930^2)$
at $t = 1$, and $\mathcal{N}(0.037,\, 1.000^2)$ at $t = 4$. Because the kernel is
Gaussian at every time and for every start, everything about the noised
state given its start is known in closed form, including the gradient of its
log-density, $-(x-\alpha_t x_0)/\sigma_t^2$. Generation will turn out to
depend on this gradient.

The recurrence is only a discretization of the process, so its cloud should
follow the kernel closely but need not follow it exactly. We run it as a
plain loop on $10{,}000$ copies of $x_0 = 2$, save the cloud at five times,
and print its mean and standard deviation next to $2\alpha_t$ and $\sigma_t$,
together with the fraction of the cloud inside $2\alpha_t \pm 2\sigma_t$.

<a id="sdes-ou-cloud" name="sdes-ou-cloud"></a>

```python
theta_ou, g_ou, h_ou = 1.0, np.sqrt(2.0), 0.01
X_ou = np.full(10000, 2.0)                    # 10,000 copies of x_0 = 2
snap_steps = {round(t / h_ou): t for t in (0.5, 1.0, 1.5, 2.0, 4.0)}
X_ou_snap = {}
for k in range(1, 401):
    xi = rng.standard_normal(X_ou.size)
    X_ou = (1 - theta_ou * h_ou) * X_ou + g_ou * np.sqrt(h_ou) * xi
    if k in snap_steps:
        X_ou_snap[snap_steps[k]] = X_ou.copy()
print(f'{"t":>4} {"mean":>6} {"2alpha_t":>8} {"std":>6} {"sigma_t":>7}'
      f' {"inside":>7}')
for t, X in X_ou_snap.items():
    alpha_t = np.exp(-theta_ou * t)
    sigma_t = np.sqrt(g_ou**2 / (2 * theta_ou) * (1 - alpha_t**2))
    inside = np.mean(np.abs(X - 2 * alpha_t) < 2 * sigma_t)
    print(f'{t:4.1f} {X.mean():6.3f} {2 * alpha_t:8.3f} {X.std():6.3f} '
          f'{sigma_t:7.3f} {inside:7.3f}')
```

Means and standard deviations agree with the kernel within two or three
standard errors (about $0.01$ for a mean and $0.007$ for a standard deviation
from $10{,}000$ samples). About $95\%$ of the cloud lies inside the band at
every time, as for any Gaussian. The cloud that began as the single point
$2$ widens quickly and then stops widening. At this sample size the
discretization cannot be seen.

#### The Stationary Distribution <a id="the-stationary-distribution" name="the-stationary-distribution"></a>

A forward process must forget its start, and the kernel
[Eq. 38.4.13](#eq_mdl-sde-ou-kernel) shows that the OU process does. As
$t \to \infty$ the mean $x_0 e^{-\theta t}$ decays to zero and the variance
approaches $g^2/(2\theta)$, so

$$
X_t \mid X_0 = x_0 \;\longrightarrow\; \mathcal{N}\!\left(0, \, \frac{g^2}{2\theta}\right)
\quad \textrm{in distribution, for every } x_0 .
$$

This is the endpoint, the same for all data, that
[Noise as a Forward Process](#sec_mdl-why-randomness) asked for. The limit is more than an
endpoint. A process started in it stays in it, and a law with this property
is called *stationary*. To see it, let $X_0 \sim \mathcal{N}(0, g^2/2\theta)$
be independent of $W$. By [Eq. 38.4.14](#eq_mdl-sde-ou-solution), $X_t$ is then the
sum of $X_0 e^{-\theta t}$ and an independent Gaussian of variance
$\sigma_t^2$, hence Gaussian with mean zero and variance

$$
e^{-2\theta t}\,\frac{g^2}{2\theta}
+ \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)
= \frac{g^2}{2\theta}.
$$

The decay of the start removes as much variance as the noise adds. How long
does the forgetting take? Its time scale is $1/\theta$, the *relaxation
time*, and after a few multiples of it $e^{-\theta t}$ is negligible. For the
running example $g^2/2\theta = 1$ and $1/\theta = 1$, so the stationary law
is $\mathcal{N}(0, 1)$, and by $t = 4$ the mean had fallen from $2$ to
$0.037$.

The recurrence has a stationary law of its own, and it is slightly different.
One step maps a variance $v$ to $(1 - \theta h)^2 v + g^2 h$. From $v = 1$ a
step of the running example gives $0.9801 + 0.02 = 1.0001$, slightly more than
$1$, and the fixed point of the map is

$$
v_\infty = \frac{g^2 h}{1 - (1 - \theta h)^2} = \frac{0.02}{0.0199} = 1.005
\qquad (h = 0.01).
$$

The recurrence therefore settles half a percent above the exact variance $1$.
No cloud of $10{,}000$ points can show half a percent, but the pencil can.
This is the first sign of a discretization error, and
[Strong and Weak Convergence](#sec_mdl-sde-strong-weak) shows that it shrinks in proportion to $h$.

#### The Variance-Preserving Normalization <a id="the-variance-preserving-normalization" name="the-variance-preserving-normalization"></a>

The stationary variance $g^2/2\theta$ is a free parameter, and diffusion
models fix it to $1$ by choosing

$$
g^2 = 2\theta
\qquad \Longrightarrow \qquad
X_t \mid X_0 = x_0 \;\longrightarrow\; \mathcal{N}(0, 1).
$$

The running example makes this choice. With it
$\sigma_t^2 = 1 - \alpha_t^2$, so one coefficient describes the kernel.

So far the start was a single number $x_0$. Let it now be a draw $X_0$ from
the data. In distribution, the solution [Eq. 38.4.14](#eq_mdl-sde-ou-solution) then
reads $X_t = \alpha_t X_0 + \sqrt{1 - \alpha_t^2}\,\epsilon$ with a
standard Gaussian $\epsilon$ independent of $X_0$. The law of this $X_t$,
which is the kernel averaged over the data, is called the *marginal* at
time $t$. Most papers write it with another letter. They follow the
denoising diffusion probabilistic model (DDPM) of Ho (2020),
the discrete-time diffusion model of [Section 17.2](23_chapter_diffusion-models.md#sec_diffusion-gaussian-paths),
which writes $\bar{\alpha}_t$ for our $\alpha_t^2 = e^{-2\theta t}$. The
main text does the same, and so do we:

$$
X_t \;=\; \sqrt{\bar{\alpha}_t}\; X_0 \;+\; \sqrt{1 - \bar{\alpha}_t}\;
\epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1)
\textrm{ independent of } X_0 .
$$

<p align="right">(38.4.16)</p>

<a id="eq_mdl-sde-vp-marginal" name="eq_mdl-sde-vp-marginal"></a>

The marginal is a weighted mix of data and fresh noise, with weights whose
squares add to one. Suppose the data have zero mean and unit variance. Taking
variances of the two independent terms gives

$$
\textrm{Var}(X_t)
= \bar{\alpha}_t \textrm{Var}(X_0) + (1 - \bar{\alpha}_t)
= \bar{\alpha}_t + (1 - \bar{\alpha}_t) = 1
\qquad \textrm{for all } t.
$$

This is what **variance-preserving** (VP) means. For unit-variance data the
marginal variance equals $1$ at every time, not only in the limit. The process
moves variance from the data to the noise, a fraction $\bar{\alpha}_t$ still
carried by the data and $1 - \bar{\alpha}_t$ already replaced by noise,
without changing the total. The name is accurate for unit-variance data only.
For data of variance $s^2$ the marginal variance drifts from $s^2$ to $1$
(Exercise [Variance preservation, exactly](#ex_mdl-sdes-variance-preservation-exactly)), so the scale of
the data matters. Images scaled to $[-1, 1]$, as in
[Section 17.1](23_chapter_diffusion-models.md#sec_diffusion-denoising), have variance below one, while latent
diffusion models rescale their latents to about unit variance
(Rombach et al., 2022).

The variance is preserved; the shape of the distribution is not. Take data
that are $\pm 1$ with probability $\tfrac12$ each, the outcome of a coin
flip. Their fourth moment is $1$, against $3$ for a standard Gaussian, and
along the process it climbs as
$\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2$, which is $2.264$ at $t = 0.25$
and $2.963$ at $t = 1$ for the running example (same exercise). The coin
turns into a bell curve, and its variance never moves.

Diffusion models usually let the rate vary with time. The **VP-SDE** of
score-based diffusion (Song, 2021),

$$
dX = -\tfrac12 \beta(t)\, X \, dt + \sqrt{\beta(t)}\; dW,
$$

<p align="right">(38.4.17)</p>

<a id="eq_mdl-sde-vp-sde" name="eq_mdl-sde-vp-sde"></a>

is an OU process with time-dependent rate $\theta(t) = \beta(t)/2$ and noise
amplitude $g(t)^2 = \beta(t)$; the running example is the constant schedule
$\beta = 2$. It keeps $g^2 = 2\theta$ at every instant, so
the variance stays at $1$ along the whole schedule, and its marginal is
[Eq. 38.4.16](#eq_mdl-sde-vp-marginal) with $\bar{\alpha}_t = e^{-\int_0^t \beta(s)\,ds}$
(Exercise [Exact transitions of linear SDEs](#ex_mdl-sdes-exact-vp-discretization) proves that its
transitions are exact Gaussians). This is the variance-preserving path of
[Section 17.2](23_chapter_diffusion-models.md#sec_diffusion-gaussian-paths), the forward process that a diffusion
model learns to reverse.

### Simulation <a id="simulation" name="simulation"></a>

#### The Euler--Maruyama Scheme <a id="sec_mdl-euler-maruyama" name="sec_mdl-euler-maruyama"></a>

Most SDEs have no closed-form solution, so we need to simulate them. Our
recurrence already shows how. To simulate [Eq. 38.4.8](#eq_mdl-sde-general) on a
grid $t_n = n\,\Delta t$ we freeze the coefficients over each step, as forward Euler does for ODEs
([Section 38.2](#sec_mdl-euler-runge-kutta)), and add a Gaussian kick whose size the
increment form [Eq. 38.4.2](#eq_mdl-sde-increment) dictates. The
**Euler--Maruyama** update (Maruyama, 1955) is

$$
\hat{X}_{n+1} = \hat{X}_n + f(\hat{X}_n, t_n)\,\Delta t
+ g(\hat{X}_n, t_n)\,\sqrt{\Delta t}\;\xi_n,
\qquad \xi_n \sim \mathcal{N}(0, 1) \textrm{ i.i.d.},
$$

<p align="right">(38.4.18)</p>

<a id="eq_mdl-sde-em" name="eq_mdl-sde-em"></a>

where $\hat{X}_n$ approximates $X_{t_n}$ and $\hat X_0 = X_0$. The kick
scales as $\sqrt{\Delta t}$, since any other exponent makes the noise vanish
or explode in the limit ([From Random Walks to the Wiener Process](#sec_mdl-wiener-process)), and with $g = 0$
the scheme is forward Euler.

For the OU process the step reads

$$
\hat{X}_{n+1} = (1 - \theta\,\Delta t)\,\hat{X}_n + g\sqrt{\Delta t}\;\xi_n
= 0.99\,\hat{X}_n + 0.1414\,\xi_n ,
$$

<p align="right">(38.4.19)</p>

<a id="eq_mdl-sde-em-ou" name="eq_mdl-sde-em-ou"></a>

where the second form is the running example at $\Delta t = h = 0.01$, the
recurrence we have been running all along.

For this process we could have done better. With $g^2 = 2\theta$ the kernel
[Eq. 38.4.13](#eq_mdl-sde-ou-kernel) over one interval is
$\mathcal{N}(e^{-\theta\Delta t}x, 1 - e^{-2\theta\Delta t})$, and sampling
from it is the forward step of DDPM
([Section 17.2](23_chapter_diffusion-models.md#sec_diffusion-gaussian-paths)),
$x_k = \sqrt{1 - \beta_k}\, x_{k-1} + \sqrt{\beta_k}\,\epsilon_k$ with
$\beta_k = 1 - e^{-2\theta\Delta t}$. DDPM's step is therefore exact at every
step size, and Euler--Maruyama is its first-order approximation. At
$\theta = 1$ and $\Delta t = 0.01$ the exact step multiplies by
$e^{-0.01} = 0.99005$ and adds noise of variance
$\beta_k = 1 - e^{-0.02} = 0.0198$, against $0.99$ and $0.02$. The two betas
should not be confused. The $\beta_k$ of the step is the fraction of the
variance that one step replaces by noise. It is about $\beta(t)\,\Delta t$
for the rate $\beta(t)$ of [Eq. 38.4.17](#eq_mdl-sde-vp-sde), here $0.0198$ against
$2 \cdot 0.01$. Exact steps need a linear equation
(Exercise [Exact transitions of linear SDEs](#ex_mdl-sdes-exact-vp-discretization)). A general drift has
no transition law in closed form, and the approximate scheme is all we have.

The helper below implements [Eq. 38.4.18](#eq_mdl-sde-em) for a whole batch of
paths. It takes the increments $\Delta W$ as an argument, so that two
simulations can be driven by the same noise. We need that at once: with the
noise switched on, "error" itself needs a definition, and there are two.

<a id="sdes-euler-maruyama" name="sdes-euler-maruyama"></a>

```python
def euler_maruyama(f, g, x0, t, dW):
    """Simulate dX = f dt + g dW on the grid t for a batch of paths."""
    X = np.empty((len(x0), len(t)))
    X[:, 0] = x0
    for k in range(len(t) - 1):
        h = t[k + 1] - t[k]
        X[:, k + 1] = (X[:, k] + f(X[:, k], t[k]) * h
                       + g(X[:, k], t[k]) * dW[:, k])
    return X
```

#### Strong and Weak Convergence <a id="sec_mdl-sde-strong-weak" name="sec_mdl-sde-strong-weak"></a>

A simulated path is random, and so is the true one. The two definitions of
error differ in what they compare: paths or laws, the two kinds of statement
that the band experiment told apart.

Let $N = T/\Delta t$ be the number of steps, so that $\hat{X}_N$ approximates
$X_T$. Drive the scheme and the exact solution with the same Brownian
increments. The **strong error** $\mathbb{E}\,|\hat{X}_N - X_T|$ measures
pathwise tracking: does the simulated trajectory follow the true trajectory
driven by that noise? The **weak error**
$|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)|$, for smooth test
functions $\varphi$, measures only whether the law at time $T$ comes out
right. A generative model needs weak accuracy, since it only uses the samples
at the final time. Strong accuracy matters when paths are coupled across
resolutions, as in multilevel Monte Carlo, which makes most of its estimate
on cheap coarse paths and corrects it with a few expensive fine ones
(Exercise [Multilevel Monte Carlo](#ex_mdl-sdes-multilevel-monte-carlo)).
[Figure: Strong versus weak convergence of Euler--Maruyama on the running…](#fig_mdl-dyn-strong-weak) shows the two notions side by side.

![Strong versus weak convergence of Euler--Maruyama on the running example from $X_0=2$ on $[0,1]$. Left: one coarse path ($16$ steps, orange) against a fine reference ($4096$ steps, blue) driven by the same Brownian increments; the strip below magnifies their gap at the coarse grid times, which is what the strong error measures. Right: the terminal histograms of $20{,}000$ paths at the two step sizes nearly match each other and the exact law (black), although at $16$ steps the variance is about $4\%$ too large.](img/mdl-dyn-strong-weak.svg)

<a id="fig_mdl-dyn-strong-weak" name="fig_mdl-dyn-strong-weak"></a>

A scheme has strong order $p$ if its strong error is at most
$C\,\Delta t^{p}$, and weak order $p$ likewise. The orders of
Euler--Maruyama are classical.

**Theorem (orders of Euler--Maruyama; stated without proof).** *Let $f$, $g$,
and $\varphi$ be smooth, with the growth conditions and the moments of $X_0$
that Kloeden & Platen (1992) make precise.*

1. *Euler--Maruyama has strong order $\tfrac12$:
   $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^{1/2}$.*
2. *If the noise is additive, $g = g(t)$, the strong order is $1$:
   $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t$.*
3. *The weak order is $1$, for additive and multiplicative noise alike:
   $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t$.*

A count of single-step errors explains the exponents. It is not a proof: it
adds the errors of the steps as if each stayed where it was made, and the
proofs must also control how the later dynamics carry an early error forward.

Euler--Maruyama freezes $g$ over the step, but $g$ moves with the path. At a
time $s$ inside the step the path has moved by about $g\,(W_s - W_{t_n})$, so
the noise coefficient there is about
$g + g\,\partial_x g\,(W_s - W_{t_n})$. The largest term that the scheme
leaves out is the integral of the second part against $dW$, which is
[Eq. 38.4.7](#eq_mdl-sde-wdw) for the Brownian motion $W_s - W_{t_n}$ that starts
afresh at $t_n$:

$$
g\,\partial_x g \int_{t_n}^{t_{n+1}} \left(W_s - W_{t_n}\right) dW_s
= \tfrac12\, g\,\partial_x g\left((\Delta W)^2 - \Delta t\right).
$$

Milstein's scheme puts this term back (Milstein, 1975). Its random
factor is the rule for squares seen a step at a time: $(\Delta W)^2 = \Delta t$
is true in sums, and off by something of mean zero and size $\Delta t$ in
every step. The $N = T/\Delta t$ steps contribute uncorrelated terms of this
kind, which add like a random walk to
$\sqrt{N}\,\Delta t = \sqrt{T\,\Delta t}$. That is order $\tfrac12$.

For additive noise $\partial_x g = 0$ removes this term. The next omitted
stochastic terms have size $\Delta t^{3/2}$ per step and add to
$\sqrt{N}\,\Delta t^{3/2} = O(\Delta t)$, as do the deterministic remainders,
$N\,\Delta t^2 = O(\Delta t)$, and the order is $1$. For the weak error only
means matter. Every omitted stochastic term has mean zero, the bias of one step is
of order $\Delta t^2$, and $N$ steps give $O(\Delta t)$, whatever the noise.

We measure both strong orders on the same noise. Geometric Brownian motion
($\mu = \nu = 1$, $X_0 = 1.5$) is compared with its exact solution
[Eq. 38.4.10](#eq_mdl-sde-gbm), and the running example from $X_0 = 2$ with a
reference on a $4096$-step grid, since the noise integral in its exact
solution [Eq. 38.4.14](#eq_mdl-sde-ou-solution) could itself be evaluated only on a
grid. Coarse increments are sums of consecutive fine ones, so every
resolution sees the same Brownian path.

<a id="sdes-em-strong-order" name="sdes-em-strong-order"></a>

```python
T, n_ref, n_em = 1.0, 2**12, 2000
mu_g, nu_g = 1.0, 1.0                        # GBM: multiplicative noise
ou_f, ou_g = lambda x, s: -theta_ou * x, lambda x, s: g_ou
gbm_f, gbm_g = lambda x, s: mu_g * x, lambda x, s: nu_g * x
x0_ou, x0_gbm = np.full(n_em, 2.0), np.full(n_em, 1.5)
dW_f = np.sqrt(T / n_ref) * rng.standard_normal((n_em, n_ref))
t_f = np.linspace(0, T, n_ref + 1)
ou_ref = euler_maruyama(ou_f, ou_g, x0_ou, t_f, dW_f)[:, -1]
gbm_exact = 1.5 * np.exp((mu_g - nu_g**2 / 2) * T + nu_g * dW_f.sum(axis=1))
dts, errs_ou, errs_gbm = [], [], []
for n in [2**k for k in range(3, 9)]:        # 8 to 256 steps
    dW = dW_f.reshape(n_em, n, n_ref // n).sum(axis=2)
    t = np.linspace(0, T, n + 1)
    ou = euler_maruyama(ou_f, ou_g, x0_ou, t, dW)[:, -1]
    gbm = euler_maruyama(gbm_f, gbm_g, x0_gbm, t, dW)[:, -1]
    dts.append(T / n)
    errs_ou.append(np.abs(ou - ou_ref).mean())
    errs_gbm.append(np.abs(gbm - gbm_exact).mean())
print('strong-order slopes:  OU (additive) '
      f'{np.polyfit(np.log(dts), np.log(errs_ou), 1)[0]:.2f},'
      '  GBM (multiplicative) '
      f'{np.polyfit(np.log(dts), np.log(errs_gbm), 1)[0]:.2f}')
d2l.plot(dts, [errs_ou, errs_gbm, np.array(dts), 0.5 * np.sqrt(dts)],
         'step size', 'strong error', xscale='log', yscale='log',
         legend=['OU (additive)', 'GBM (multiplicative)',
                 'slope 1', 'slope 1/2'], figsize=(5, 3))
```

The measured slopes are close to $1$ for the additive-noise OU process and
close to $\tfrac12$ for the multiplicative-noise geometric Brownian motion,
the two strong orders of the theorem. The two curves have different heights
because the processes have different scales. What can be compared is how
they fall: each halving of the step halves the OU error and divides the
error of geometric Brownian motion by about $\sqrt{2}$.

For the weak order no sampling is needed. Euler--Maruyama applied to the OU
process is a linear Gaussian recursion: if $\hat{X}_n$ is Gaussian, so is
$\hat{X}_{n+1}$. So the simulated marginal is Gaussian at every step, with mean
and variance

$$
m_{n+1} = (1 - \theta\,\Delta t)\,m_n,
\qquad
v_{n+1} = (1 - \theta\,\Delta t)^2\, v_n + g^2\,\Delta t .
$$

The mean is multiplied by $1 - \theta\Delta t$ per step where the exact
solution multiplies by $e^{-\theta\Delta t}$ ($0.900$ against $0.905$ at
$\Delta t = 0.1$). The variance recursion sums a geometric series,
$v_n = g^2\Delta t\,(1 - a^{2n})/(1 - a^2)$ with $a = 1 - \theta\Delta t$
and $v_0 = 0$, whose limit is the fixed point $v_\infty$ found earlier.
Evaluating these closed forms at $T = 1$ from $X_0 = 2$ for six step counts
gives the errors of the simulated law with no sampling error to blur their
slopes.

<a id="sdes-em-weak-order" name="sdes-em-weak-order"></a>

```python
mean_T, var_T = 2 * np.exp(-1), 1 - np.exp(-2)  # exact OU kernel at T = 1
print(f'{"n":>4} {"EM mean":>8} {"EM var":>7}'
      f'   exact {mean_T:.4f}, {var_T:.4f}')
dts, errs = [], []
for n in [10, 20, 40, 80, 160, 320]:
    h = 1 / n
    a_h = 1 - theta_ou * h                   # one-step mean multiplier
    m = 2 * a_h**n                           # EM mean after n steps
    v = g_ou**2 * h * (1 - a_h**(2 * n)) / (1 - a_h**2)   # geometric series
    print(f'{n:4d} {m:8.4f} {v:7.4f}')
    dts.append(h)
    errs.append([abs(m - mean_T), abs(v - var_T)])
s_m, s_v = np.polyfit(np.log(dts), np.log(np.array(errs)), 1)[0]
print(f'weak-order slopes:  mean {s_m:.2f},  variance {s_v:.2f}')
```

At $10$ steps the simulated law has mean $0.697$ and variance $0.925$,
against the exact $0.736$ and $0.865$ (the kernel
$\mathcal{N}(0.736,\, 0.930^2)$ from before), and at $320$ steps it has
$0.735$ and $0.866$. Both fitted slopes are $1.01$: halving the step halves
the error of the simulated law, which is weak order $1$.

The same computation for geometric Brownian motion also gives weak order $1$,
so multiplicative noise costs half an order in the paths and nothing in the
law. A scheme that looks more accurate can even converge to the wrong
equation. Heun's method, which averages the noise coefficient over the step,
converges to the Stratonovich solution instead of the Itô one
(Exercise [Itô versus Stratonovich](#ex_mdl-sdes-ito-versus-stratonovich)).

Simulation produces samples of the forward process, and the kernel gives its
law from a single start. Generation asks for more. Data are not a single
point: the marginal $p_t$ of the noised data is the kernel averaged over all
starts, and for real data, which we know only through samples, it has no
closed form. Yet running the process backward will require the gradient of
$\log p_t$, the quantity that we could write down for one start, and so far
we do not even have an equation that $p_t$ obeys.

### Summary <a id="summary-4" name="summary-4"></a>

A forward process must forget its start, which no deterministic flow can do,
so it is driven by noise. Noise that survives the limit of small steps has
size $\sqrt{\Delta t}$, and the squares of its increments add up to the
elapsed time, $(dW)^2 = dt$. An integral against $dW$ therefore depends on
where its integrand is evaluated, and Itô's left endpoint gives it mean zero
and the isometry $\mathbb{E}[(\int H\,dW)^2] = \int \mathbb{E}[H^2]\,ds$.
For the same reason the chain rule gains the correction
$\tfrac12 g^2 \phi_{xx}\,dt$. With these tools the Ornstein--Uhlenbeck
process $dX = -\theta X\,dt + g\,dW$ is solved: given its start $x_0$ it is
Gaussian at every time, with mean $x_0 e^{-\theta t}$ and variance
$\tfrac{g^2}{2\theta}(1 - e^{-2\theta t})$, and with $g^2 = 2\theta$ it is
the variance-preserving forward process of diffusion models. Equations
without a closed form are simulated by Euler--Maruyama, Euler's step plus a
$\sqrt{\Delta t}$ kick, which follows paths at order $1$ for additive noise
and $\tfrac12$ for multiplicative noise and reproduces laws at order $1$ for
both.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_mdl-sdes-infinite-total-variation" name="ex_mdl-sdes-infinite-total-variation"></a>**Infinite total variation.** The total variation of a path $x$ along a
   partition $0 = t_0 < t_1 < \cdots < t_n = t$ is
   $V_n = \sum_i |x(t_{i+1}) - x(t_i)|$. Pathwise integrals
   $\int H\,dx$, defined as limits of sums $\sum_i H(s_i)\,\Delta x_i$ with
   arbitrary evaluation points $s_i \in [t_i, t_{i+1}]$, exist for every
   continuous $H$ when $V_n$ stays bounded as the mesh shrinks.
    1. Let $x = W$ and use the uniform partition with $\Delta t_i = t/n$.
       Compute $\mathbb{E}[V_n]$ and $\textrm{Var}(V_n)$, using
       $\mathbb{E}|\xi| = \sqrt{2/\pi}$ for $\xi \sim \mathcal{N}(0, 1)$, and
       conclude that $V_n \to \infty$ in probability as $n \to \infty$.
    1. Let $x$ be continuous with $V_n \le V$ for every partition. Show that
       $\max_i |\Delta x_i| \to 0$ as the mesh shrinks, and deduce
       $\sum_i (\Delta x_i)^2 \le \max_i |\Delta x_i| \cdot V \to 0$: such a
       path has quadratic variation zero. Why does [Eq. 38.4.3](#eq_mdl-sde-qv)
       then give a second proof that Brownian paths have unbounded total
       variation?
    1. Let $x$ be continuous with bounded total variation. Show that the
       left-endpoint sums $\sum_i x(t_i)\,\Delta x_i$ and the right-endpoint
       sums $\sum_i x(t_{i+1})\,\Delta x_i$ both converge to
       $\tfrac12\left(x(t)^2 - x(0)^2\right)$. Compare with the two limits
       for $x = W$ in [The Itô Integral](#sec_mdl-ito-integral). Which step of your
       argument fails for a Brownian path?

1. <a id="ex_mdl-sdes-brownian-scaling-exit-times" name="ex_mdl-sdes-brownian-scaling-exit-times"></a>[code] **Brownian scaling and exit times.**
    1. For $c > 0$ let $\tilde{W}_t = W_{ct}/\sqrt{c}$. Check properties 1–4
       of [From Random Walks to the Wiener Process](#sec_mdl-wiener-process) and conclude that $\tilde{W}$ is a
       Brownian motion. Which property of the $\pm\sqrt{\Delta t}$ walk does
       this make exact?
    1. Let $\tau_a$ be the first time $|W_t|$ reaches a level $a > 0$. Use (a)
       to show that $\tau_a$ has the same distribution as $a^2 \tau_1$, so
       that $\mathbb{E}[\tau_a] = a^2\, \mathbb{E}[\tau_1]$.
    1. Granting $\mathbb{E}[\tau_1] = 1$ (it follows from
       $\mathbb{E}[W_{\tau}^2] = \mathbb{E}[\tau]$, a consequence of
       [Eq. 38.4.7](#eq_mdl-sde-wdw) and the zero mean of the Itô integral up to a
       stopping time), simulate $4{,}000$ walks with Gaussian steps of
       variance $\Delta t = 10^{-3}$ and estimate $\mathbb{E}[\tau_a]$ for
       $a = 0.5, 1, 2$, with Monte Carlo standard errors. The estimates tend
       to run slightly above $a^2$, most clearly for small $a$. Explain the
       sign of the bias from the way a discrete walk crosses a level, and say
       how it scales with $a$ and $\Delta t$.
    1. In the experiment of the text a little over half of the paths stay
       inside $\pm 2\sqrt{t}$ at all $500$ grid times. Use (a) to show that
       this fraction depends only on the number $n$ of grid times and not on
       the length of the interval. Measure it for $n = 50$, $500$, and
       $5000$. By what factor does it fall each time $n$ grows tenfold, and
       what does that say about the limit $n \to \infty$?

1. <a id="ex_mdl-sdes-geometric-brownian-motion-correction" name="ex_mdl-sdes-geometric-brownian-motion-correction"></a>**Geometric Brownian motion and the $-\nu^2/2$ correction.** Consider
   $dX = \mu X\,dt + \nu X\,dW$ with $X_0 > 0$ and its solution, given
   by [Eq. 38.4.10](#eq_mdl-sde-gbm).
    1. Using $\mathbb{E}\big[e^{\lambda Z}\big] = e^{\lambda^2 v/2}$ for
       $Z \sim \mathcal{N}(0, v)$, show that
       $\mathbb{E}[X_t] = X_0 e^{\mu t}$ and
       $\mathbb{E}[X_t^2] = X_0^2 e^{(2\mu + \nu^2) t}$. Find the median
       of $X_t$.
    1. Take $\mu = 0.1$ and $\nu = 0.6$. What happens to the mean, to the
       median, and to a typical path as $t \to \infty$? How can these
       statements hold at the same time?
    1. For which $\nu$, at a fixed $\mu > 0$, does the median stop growing?
       Check the condition for the parameters of (b) on $100$ paths
       simulated with `euler_maruyama` to $t = 20$ at $\Delta t = 10^{-2}$:
       what fraction of the paths ends below $X_0$, and what fraction does
       the exact solution [Eq. 38.4.10](#eq_mdl-sde-gbm) predict?

   *Adapted from Simo Särkkä and Arno Solin,
   [Applied Stochastic Differential Equations](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf),
   Exercise 4.3.*

1. <a id="ex_mdl-sdes-milstein-correction" name="ex_mdl-sdes-milstein-correction"></a>[code] **Strong order and Milstein's correction.** As
   [Strong and Weak Convergence](#sec_mdl-sde-strong-weak) explains, Euler--Maruyama omits the
   Milstein term
   $\tfrac12 g\,\partial_x g\left((\Delta W)^2 - \Delta t\right)$, and its
   strong order is $\tfrac12$ unless that term vanishes.
    1. By [Eq. 38.4.10](#eq_mdl-sde-gbm), $Y = \log X$ satisfies an SDE with
       additive noise. Apply `euler_maruyama` to that SDE with the
       increments `dW_f` and the step sizes of the strong-order
       experiment, exponentiate the endpoints, and measure the strong error against
       `gbm_exact`. Explain the result.
    1. Use Itô's lemma to show that for $dX = f(X)\,dt + g(X)\,dW$ with
       $g > 0$, the variable $Y = \psi(X)$ with $\psi' = 1/g$ has unit
       additive noise, and find its drift.
    1. Milstein's scheme (Milstein, 1975) adds that term to the
       Euler--Maruyama step,

       $$\hat X_{n+1} = \hat X_n + f\,\Delta t + g\,\Delta W_n + \tfrac12\, g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right),$$

       with $f$, $g$, and $\partial_x g$ evaluated at $(\hat X_n, t_n)$.
       Implement it for the geometric Brownian motion of the strong-order
       experiment, and measure its strong-order slope on the same increments
       and step sizes. By what factor does it reduce the
       strong error at $\Delta t = 2^{-8}$?

1. <a id="ex_mdl-sdes-variance-preservation-exactly" name="ex_mdl-sdes-variance-preservation-exactly"></a>**Variance preservation, exactly.** Let $X_t$ follow
   [Eq. 38.4.16](#eq_mdl-sde-vp-marginal) with zero-mean data $X_0$.
    1. Assume unit-variance data and show that
       $\mathbb{E}[X_t^4] = 3 + \bar{\alpha}_t^2\left(\mathbb{E}[X_0^4] - 3\right)$.
       Specialize to Rademacher data $X_0 = \pm 1$ to obtain the prediction
       $3 - 2\bar{\alpha}_t^2$ of the text.
    1. The excess kurtosis $\mathbb{E}[X^4]/\textrm{Var}(X)^2 - 3$ is
       zero for every Gaussian. At what rate in $t$ does it decay for
       $X_t$? Compare this rate with the rate at which the conditional mean
       $\mathbb{E}[X_t \mid X_0]$ forgets the data.
    1. Suppose instead that the data have variance $s^2$. Find
       $\textrm{Var}(X_t)$. For $s = 2$ and $\theta = 1$, how long must
       the process run before $\textrm{Var}(X_T)$ is within $1\%$ of
       the variance of the reference $\mathcal{N}(0, 1)$?

1. <a id="ex_mdl-sdes-ito-versus-stratonovich" name="ex_mdl-sdes-ito-versus-stratonovich"></a>[code] **Itô versus Stratonovich.** ● The left- and right-endpoint sums
   for $\int_0^t W\,dW$ add up to $W_t^2$ on every partition
   ([The Itô Integral](#sec_mdl-ito-integral)), so their average equals
   $\tfrac12 W_t^2$. Sums of this kind define the Stratonovich integral
   (Stratonovich, 1966), which obeys the ordinary chain rule.
    1. Heun's method of [Section 38.2](#sec_mdl-euler-runge-kutta) carries over to
       SDEs if the noise term is treated like a second slope. The predictor
       is the Euler--Maruyama step
       $\tilde{X} = \hat X_n + f(\hat X_n)\,\Delta t + g(\hat X_n)\,\Delta W_n$,
       and the corrector averages both coefficients:

       $$\hat X_{n+1} = \hat X_n + \tfrac12\left[f(\hat X_n) + f(\tilde{X})\right]\Delta t + \tfrac12\left[g(\hat X_n) + g(\tilde{X})\right]\Delta W_n.$$

       Implement it for the geometric Brownian motion of the strong-order
       experiment, on its increments `dW_f` and step sizes. Compare its endpoints with the exact Itô solution
       [Eq. 38.4.10](#eq_mdl-sde-gbm) and with $X_0 \exp(\mu T + \nu W_T)$. To which
       of the two does the scheme converge?
    1. Expand the corrector's noise term to first order in
       $\tilde{X} - \hat X_n$, and use $(\Delta W_n)^2 \approx \Delta t$ to
       show that the scheme behaves like Euler--Maruyama for an Itô SDE with
       a modified drift. Find that drift and check that it explains the limit
       in (a).
    1. Why do the two conventions give the same solution for every SDE of
       the form [Eq. 38.4.1](#eq_mdl-sde-template)?

1. <a id="ex_mdl-sdes-exact-vp-discretization" name="ex_mdl-sdes-exact-vp-discretization"></a>**Exact transitions of linear SDEs.** ● Consider the linear SDE
   $dX = -\theta(t) X\,dt + g(t)\,dW$ with continuous $\theta$ and
   $g$, and let $\Theta(t) = \int_0^t \theta(u)\,du$.
    1. Apply Itô's lemma to $\phi(x, t) = e^{\Theta(t)} x$ and show that,
       given $X_s$, the state $X_t$ at a later time $t$ is Gaussian with mean
       $e^{-(\Theta(t) - \Theta(s))} X_s$ and variance
       $\int_s^t e^{-2(\Theta(t) - \Theta(u))}\, g(u)^2\, du$.
    1. Specialize (a) to the VP-SDE [Eq. 38.4.17](#eq_mdl-sde-vp-sde) and show that
       a transition of any length maps a unit-variance state to a
       unit-variance state. Conversely, assume for the linear SDE of (a) that
       $\textrm{Var}(X_t) = 1$ for every $t \ge 0$ whenever
       $\textrm{Var}(X_0) = 1$, and show that
       $g(t)^2 = 2\,\theta(t)$ at every $t$.
    1. Consider the semilinear SDE
       $dX = \left(-\theta X + q(X)\right)dt + g\,dW$ with constants
       $\theta, g > 0$ and a smooth function $q$. The exponential
       Euler--Maruyama step holds $q$ at the value $q(\hat X_n)$ over a step
       of length $\Delta t$ and solves the remaining linear SDE exactly, by
       the method of (a). Write the step. Show that it agrees with the
       Euler--Maruyama step [Eq. 38.4.18](#eq_mdl-sde-em) to first order in
       $\Delta t$ and that it is exact when $q$ is constant. For
       $q \equiv 0$, Euler--Maruyama damps the mean only for
       $\Delta t < 2/\theta$ ([Stiffness and Implicit Methods](#sec_mdl-stiffness-implicit)). What
       limits the step size of the exponential step?
    1. Exact steps have zero weak error at every step size. Which property
       of the drift and the diffusion of the VP-SDE makes them available?
       The generative sampler of a diffusion model simulates,
       backward in time, an SDE whose drift is
       $-\tfrac12\beta(t)\,x - \beta(t)\,\nabla \log p_t(x)$: the VP drift
       plus a multiple of $\nabla \log p_t$, the *score* of the forward
       marginal, which is a nonlinear function of $x$ for non-Gaussian data.
       Why can its steps not be made exact? Exponential integrators for
       diffusion samplers (Zhang & Chen, 2023) apply the idea of (c) to
       the deterministic counterpart of this sampler, an ODE whose drift has
       the same two parts with half the score term
       ([Section 38.5](#sec_mdl-fokker-planck-probability-flow)). Which part of
       such a drift does the step treat exactly, and which part does it
       approximate?

1. <a id="ex_mdl-sdes-multilevel-monte-carlo" name="ex_mdl-sdes-multilevel-monte-carlo"></a>[extended] **Multilevel Monte Carlo.** ●● Estimating
   $\mathbb{E}[\varphi(X_T)]$ by averaging over Euler--Maruyama paths has two
   sources of error, the weak bias of the scheme and the sampling noise.
   Multilevel Monte Carlo (Giles, 2008) reduces the cost by coupling
   paths across step sizes, which is one of the uses of strong accuracy named
   in [Strong and Weak Convergence](#sec_mdl-sde-strong-weak). Throughout, the mean-square strong
   error $\mathbb{E}\big[(\hat X_N - X_T)^2\big]^{1/2}$ has the same
   orders as the strong error of that section.
    1. Plain Monte Carlo averages $\varphi(\hat X_N)$ over $M$
       independent paths at a cost of $MT/\Delta t$ steps. Assume a weak
       bias $c_1\,\Delta t$ and a variance $v$ of $\varphi(\hat X_N)$.
       Show that a mean squared error below $\varepsilon^2$ costs order
       $\varepsilon^{-3}$ steps at the best choice of $M$ and $\Delta t$.
    1. Let $P_l$ be $\varphi$ of the Euler--Maruyama endpoint with step
       $h_l = T\,2^{-l}$, and write
       $\mathbb{E}[P_L] = \mathbb{E}[P_0] + \sum_{l=1}^{L}\mathbb{E}[P_l - P_{l-1}]$.
       Each term is estimated from $M_l$ independent pairs in which the coarse
       path uses the sums of consecutive pairs of fine increments, as in
       the strong-order experiment. For Lipschitz $\varphi$, bound
       $V_l = \textrm{Var}(P_l - P_{l-1})$ by the mean-square strong
       error. Take $\varphi(x) = x$, and predict how $V_l$ scales with $h_l$
       for the OU process and the geometric Brownian motion of that
       experiment, with its parameters. Measure $V_l$
       for $l = 1, \ldots, 8$ with `euler_maruyama`, and fit the slopes on
       the finer levels.
    1. Minimize the total cost $\sum_l M_l / h_l$ subject to
       $\sum_l V_l / M_l \le \varepsilon^2 / 2$ with a Lagrange multiplier.
       Choose the finest level $L$ so that the bias stays below
       $\varepsilon / \sqrt{2}$. Assuming $V_l \propto h_l^{r}$, show that
       the cost is of order $\varepsilon^{-2}$ for $r = 2$ and of order
       $\varepsilon^{-2} (\log \varepsilon)^2$ for $r = 1$.
    1. Implement both estimators for $\mathbb{E}[X_T] = X_0 e^{\mu T}$ of the
       geometric Brownian motion of the strong-order experiment, with $M_l$ from
       (c) and your measured $V_l$. For
       $\varepsilon \in \{0.2, 0.1, 0.05, 0.02\}$, record the total number of
       steps each estimator uses and check its error over a few repetitions.
       Plot $\varepsilon^2$ times the cost against $\varepsilon$. Repeat with
       the Milstein scheme of Exercise [Strong order and Milstein's correction](#ex_mdl-sdes-milstein-correction)c
       in place of Euler--Maruyama. `euler_maruyama` stores every path in
       full, so simulate large $M_l$ in batches.
    1. Repeat the measurement of (b) for the discontinuous
       $\varphi(x) = \mathbf{1}(x > X_0)$. Why does $V_l$ decay more slowly,
       and what does the slower decay do to the cost?

[Discussions](https://d2l.discourse.group/t/36838)

## The Fokker--Planck Equation and Probability Flow <a id="sec_mdl-fokker-planck-probability-flow" name="sec_mdl-fokker-planck-probability-flow"></a>

The previous section simulated the Ornstein--Uhlenbeck process, the
stochastic differential equation $dX=-X\,dt+\sqrt2\,dW$ that pulls a
particle toward the origin while kicking it with noise. Every run drew
different paths, and no single path can be predicted. Yet something repeats
from run to run. Start a hundred thousand particles at $x=2$ and look at
their histogram at time $t=0.5$: on every run it is the same bell curve,
centered near $1.21$ with a standard deviation near $0.80$. The randomness of
the paths averages out, and the density of the cloud moves
deterministically. Which equation moves it?

Adriaan Fokker and Max Planck wrote that equation for particles that feel a
steady force and random kicks (Fokker, 1914; Planck, 1917), and Andrey
Kolmogorov showed that it governs the density of every diffusion
(Kolmogorov, 1931). It has two terms: the drift carries the density
along, and the noise smooths it. The smoothing can also be written as
transport, a flow that moves probability from where the density is high
toward where it is low. Seen at the level of the density, noise acts like a
deterministic velocity.

This matters for generative models. A diffusion model generates data by
running a noising process backward. No map takes the endpoint of a noisy path
back to its start, since many starts lead to the same endpoint. But we know
how the density of the whole cloud changed, and we can build processes whose
density changes the other way. One is an ordinary differential equation,
obtained by replacing the noise with the outward flow; its particles have the
same histogram as the stochastic process at every time. The other is again a
stochastic process, and it turns noise into data. In both, the drift and the
amount of noise are ours to choose. One quantity is not: the direction in
which the log-density increases, at every point and time.

We check each step on the Ornstein--Uhlenbeck process and on a two-mode
"data" density for which that direction has a closed form. For real data it
is unknown, and this is the question we leave open. If the derivations fade,
three displays should stay: the Fokker--Planck equation
[Eq. 38.5.7](#eq_mdl-dyn-fokker-planck), the identity
[Eq. 38.5.18](#eq_mdl-dyn-diffusion-as-transport) that turns its smoothing term into
transport, and the family of reverse processes
[Eq. 38.5.26](#eq_mdl-dyn-reverse-family). A reader at home with the divergence
theorem can skip [Divergence, Laplacian, and Integration by Parts](#sec_mdl-dyn-vector-calculus), and the likelihood
formula and the bias computation at the end can wait for a second reading.

<a id="fokker-planck-imports" name="fokker-planck-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### From Paths to Densities <a id="sec_mdl-paths-to-densities" name="sec_mdl-paths-to-densities"></a>

#### Paths and Marginals <a id="paths-and-marginals" name="paths-and-marginals"></a>

Every SDE in this section is

$$
d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W},
$$

with a drift $\mathbf{f} : \mathbb{R}^d \times [0, T] \to \mathbb{R}^d$, a
scalar noise amplitude $g(t)$, a $d$-dimensional Brownian motion $\mathbf W$, and
a random start $\mathbf{X}_0 \sim p_0$. Over a short step the particle moves
by $\mathbf f\,dt$ plus an independent Gaussian kick of variance $g^2\,dt$ in
each coordinate.

One realization of the Brownian motion produces one path $\mathbf{X}_t$,
different on every run. The object of this section is instead the density
$p_t(\mathbf{x})$ of the random variable $\mathbf{X}_t$, called the
**time-marginal**. It averages over both sources of randomness, the draw of
$\mathbf{X}_0$ and the noise along the way, and this averaging makes it
deterministic.

Our running process is the Ornstein--Uhlenbeck (OU) process of
[The Ornstein--Uhlenbeck Process](#sec_mdl-ornstein-uhlenbeck), $dX = -\theta X\,dt + g\,dW$. Started
from a point $X_0 = x_0$, its marginal is the Gaussian kernel, which we write as

$$
X_t \sim \mathcal{N}\big(\alpha_t x_0,\; \sigma_t^2\big),
\qquad \alpha_t = e^{-\theta t},\quad
\sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right).
$$

<p align="right">(38.5.1)</p>

<a id="eq_mdl-dyn-ou-marginal" name="eq_mdl-dyn-ou-marginal"></a>

We take $\theta = 1$ and $g = \sqrt{2}$ throughout, so the variance saturates
at $g^2/(2\theta)=1$ and the stationary law is $\mathcal{N}(0, 1)$. The
drift moves the center of the cloud and the noise widens it; the
Fokker--Planck equation will turn both actions into operators on $p_t$.

#### Simulated Marginals <a id="simulated-marginals" name="simulated-marginals"></a>

The SDE section compared the moments of such a cloud with the kernel. Here we
look at the whole histogram: $100{,}000$ particles start at $x_0 = 2$ and move
by Euler--Maruyama steps of size $\Delta t = 0.002$
([The Euler--Maruyama Scheme](#sec_mdl-euler-maruyama)), and at $t=0.1$, $0.5$ and $2$ the cloud is
drawn against its exact Gaussian density.

<a id="fokker-planck-cloud-marginals" name="fokker-planck-cloud-marginals"></a>

```python
theta, g = 1.0, np.sqrt(2.0)            # OU: dX = -theta X dt + g dW

def ou_mean_var(x0, t, theta=theta, g=g):
    """Mean and variance of X_t started at x0: N(alpha_t x0, sigma_t^2)."""
    alpha = np.exp(-theta * t)
    return alpha * x0, g**2 / (2 * theta) * (1 - alpha**2)

rng = np.random.default_rng()
n, dt, snap_at = 100_000, 0.002, {50: 0.1, 250: 0.5, 1000: 2.0}  # step -> t
x, snaps = np.full(n, 2.0), {}          # every particle starts at x0 = 2
for k in range(1, max(snap_at) + 1):    # Euler--Maruyama
    x += -theta * x * dt + g * np.sqrt(dt) * rng.standard_normal(n)
    if k in snap_at:
        snaps[snap_at[k]] = x.copy()

grid = np.linspace(-3.5, 4.5, 400)
d2l.set_figsize((6, 2.5))
for (t, cloud), c in zip(snaps.items(), ('C0', 'C1', 'C2')):
    m, v = ou_mean_var(2.0, t)
    d2l.plt.hist(cloud, bins=80, density=True, alpha=0.35, color=c)
    d2l.plt.plot(grid, np.exp(-(grid - m)**2 / (2 * v)) / np.sqrt(2 * np.pi * v),
                 color=c, label=f't = {t}')
d2l.plt.xlabel('x'); d2l.plt.ylabel('density'); d2l.plt.legend();
```

At each of the three times the histogram lies on its curve. By
[Eq. 38.5.1](#eq_mdl-dyn-ou-marginal) the curves have mean $2e^{-t}$ and standard
deviation $\sqrt{1-e^{-2t}}$; they are drawn from the formula, not fitted to
the cloud. At $t = 2$ the mean is still $2e^{-2}\approx0.27$, about a quarter
of a standard deviation away from the stationary $\mathcal{N}(0, 1)$:
forgetting a start takes time. This is one run, but the three curves it
matches contain no randomness. A second run would differ in every path and
match the same curves. It is time to find the equation that moves them.

### The Fokker--Planck Equation <a id="sec_mdl-fokker-planck" name="sec_mdl-fokker-planck"></a>

A path cannot be differentiated in time, but the average of a smooth function
of $\mathbf X_t$ over all paths can. Turning a statement about averages into
a statement about the density requires moving derivatives from the function
onto the density, and that needs three facts about fields in $\mathbb R^d$.

#### Divergence, Laplacian, and Integration by Parts <a id="sec_mdl-dyn-vector-calculus" name="sec_mdl-dyn-vector-calculus"></a>

All three are built from the gradient of
[Section 34.2](31_chapter_mdl-calculus.md#sec_mdl-multivariable_calculus), and each has a physical meaning that
we will need again. Let $\mathbf{u} : \mathbb{R}^d \to \mathbb{R}^d$ be a
smooth vector field, which we picture as the velocity of a fluid, and
$\psi : \mathbb{R}^d \to \mathbb{R}$ a smooth scalar field.

**Divergence.** We want to know how much fluid leaves a small box per unit
time. The **divergence** of $\mathbf u$ is the scalar field

$$
\nabla \cdot \mathbf{u} = \sum_{i=1}^d \frac{\partial u_i}{\partial x_i}.
$$

<p align="right">(38.5.2)</p>

<a id="eq_mdl-dyn-divergence" name="eq_mdl-dyn-divergence"></a>

It is the net rate at which fluid leaves an infinitesimal box around
$\mathbf{x}$, divided by the volume of the box: positive at a source, negative
at a sink. Two plane fields show the range. The expanding field
$\mathbf u=(x_1,x_2)$ has $\nabla\cdot\mathbf u=1+1=2$, so every box of area
$A$ loses fluid at the rate $2A$, wherever it sits. The rotation
$\mathbf u=(-x_2,x_1)$ has $\nabla\cdot\mathbf u=0+0=0$: fluid circulates, and
no box gains or loses any. A zero divergence therefore does not mean a zero
field. [Figure: The divergence as net outflow, on the box of side $0.5$ centered at…](#fig_mdl-dyn-divergence-boxes) checks both statements on one box.

![The divergence as net outflow, on the box of side $0.5$ centered at $(0.6,0.4)$. Each green arrow is the normal component of the field at the midpoint of a side, drawn away from the side for outflow and onto it for inflow. (a) For $\mathbf u=(x_1,x_2)$ fluid enters through the left and bottom sides and leaves through the right and top; the outflow exceeds the inflow by $2\times$ the area. (b) For the rotation $\mathbf u=(-x_2,x_1)$ the inflow through the right and bottom sides equals the outflow through the other two.](img/mdl-dyn-divergence-boxes.svg)

<a id="fig_mdl-dyn-divergence-boxes" name="fig_mdl-dyn-divergence-boxes"></a>

Summing the outflow of many small boxes cancels every interior face, which
leaves the flux through the outer boundary. This is the **divergence
theorem**: for a bounded region $\Omega$ with outward unit normal $\mathbf{n}$,

$$
\int_\Omega \nabla \cdot \mathbf{u}\; d\mathbf{x} = \oint_{\partial\Omega} \mathbf{u} \cdot \mathbf{n}\; dS.
$$

<p align="right">(38.5.3)</p>

<a id="eq_mdl-dyn-divergence-theorem" name="eq_mdl-dyn-divergence-theorem"></a>

The total divergence inside a region equals the net flow out through its
boundary. In one dimension it is the fundamental theorem of calculus,
$\int_a^b u'(x)\,dx = u(b) - u(a)$. We use the theorem without proof; it is
proved in any text on multivariable calculus.

**Laplacian.** We want a measure of how a function compares with its
surroundings. The **Laplacian** is the divergence of the gradient (in front of
a function, $\Delta$ is this operator and not an increment as in $\Delta t$),

$$
\Delta \psi = \nabla \cdot (\nabla \psi) = \sum_{i=1}^d \frac{\partial^2 \psi}{\partial x_i^2}.
$$

<p align="right">(38.5.4)</p>

<a id="eq_mdl-dyn-laplacian" name="eq_mdl-dyn-laplacian"></a>

It compares $\psi$ at a point with its average over a small sphere of radius
$r$ around the point: that average is
$\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$, which
Exercise [Laplacian as averaging](#ex_mdl-fokker-planck-probability-flow-laplacian-averaging)
proves. In one dimension, with $\psi(x)=x^2$, the "sphere" is the pair of
points $x\pm r$, the average is $\frac12\big((x-r)^2+(x+r)^2\big)=x^2+r^2$, and
$\frac{r^2}{2}\psi''=r^2$, so the formula holds with no remainder (at $x=1$,
$r=0.3$ the average is $1.09$). So $\Delta \psi > 0$ means that $\psi$ lies
below its neighborhood average. A zero Laplacian does not mean a constant
function: $\psi=x_1^2-x_2^2$ has $\Delta \psi=2-2=0$ and equals its average
over every circle.

**Integration by parts.** This is the $d$-dimensional form of the
one-dimensional rule of [Integration by Parts](31_chapter_mdl-calculus.md#subsec_mdl-integration-by-parts), and it is
the tool that moves a derivative from one factor onto the other. If $\psi$
and $\mathbf{u}$ are smooth and $\psi\,\mathbf u$ decays fast enough at
infinity (in this section, because $\psi$ vanishes outside a bounded set or
because both factors have Gaussian tails), then

$$
\int \psi\, (\nabla \cdot \mathbf{u})\; d\mathbf{x} = -\int \nabla \psi \cdot \mathbf{u}\; d\mathbf{x}.
$$

<p align="right">(38.5.5)</p>

<a id="eq_mdl-dyn-integration-by-parts" name="eq_mdl-dyn-integration-by-parts"></a>

The derivative moves from $\mathbf u$ onto $\psi$, and the sign flips.

**Proof.** The product rule gives
$\nabla \cdot (\psi \mathbf{u}) = \nabla \psi \cdot \mathbf{u} + \psi\, \nabla \cdot \mathbf{u}$.
Integrate both sides over a ball of radius $R$ and let $R \to \infty$. By the
divergence theorem the left side is the flux of $\psi\mathbf{u}$ through the
sphere of radius $R$, which tends to zero under the decay assumption.
$\blacksquare$

Applied twice, first with $\mathbf{u} = \nabla p$ and then with the roles
exchanged, it moves a whole Laplacian across the integral sign, and the two
signs cancel:
$\int \psi\, \Delta p = -\int\nabla \psi\cdot\nabla p = \int p\, \Delta \psi$.

#### From Itô's Lemma to the PDE <a id="from-ito-s-lemma-to-the-pde" name="from-ito-s-lemma-to-the-pde"></a>

We now derive the equation for $p_t$. Throughout we assume that $\mathbf f$ is
continuously differentiable in $\mathbf x$ and continuous in $t$, that $g$ is
continuous, that $p_t$ is smooth and positive, and that derivatives in $t$ may
be taken under the integral sign.

The idea is to look at the cloud through averages. If $\phi$ is a smooth bump
equal to $1$ on a small box and $0$ outside a slightly larger one, then
$\mathbb{E}[\phi(\mathbf{X}_t)]$ is roughly the probability of the box.
Knowing how every such average changes over time determines how the density
changes. So take any smooth **test function** $\phi : \mathbb{R}^d \to \mathbb{R}$
that vanishes outside a bounded set.

Itô's lemma ([Itô's Lemma](#sec_mdl-ito-lemma)) is the chain rule for SDE paths.
For $d\mathbf X=\mathbf f\,dt+\mathbf G\,d\mathbf W$ it adds to the ordinary
chain rule the second-order term
$\tfrac12\sum_{ij}(\mathbf G\mathbf G^\top)_{ij}\,\partial_i\partial_j\phi$,
because the squared Brownian increment $(dW)^2$ is of size $dt$ rather than
negligible. With
$\mathbf{G} = g(t)\, \mathbf I$ that term is $\tfrac12 g^2$ times the
Laplacian of $\phi$:

$$
d\phi(\mathbf{X}_t) = \left(\nabla\phi \cdot \mathbf{f} + \tfrac12 g^2 \Delta\phi\right) dt + g\, \nabla\phi \cdot d\mathbf{W}.
$$

The function changes by a drift part, the chain rule plus the Laplacian
correction, and a noise part. Now take expectations. The Itô integral of
$g\nabla\phi$ has mean zero, because each Brownian increment is independent of
the integrand at the start of that increment ([The Itô Integral](#sec_mdl-ito-integral)).
The noise part drops out:

$$
\frac{d}{dt}\, \mathbb{E}[\phi(\mathbf{X}_t)] = \mathbb{E}\!\left[\nabla\phi \cdot \mathbf{f} + \tfrac12 g^2 \Delta\phi\right].
$$

<p align="right">(38.5.6)</p>

<a id="eq_mdl-dyn-expectation-evolution" name="eq_mdl-dyn-expectation-evolution"></a>

The average of $\phi$ changes at the average of the rate that Itô's lemma
gave. Both sides are integrals against the marginal density. Writing
$\mathbb{E}[\,\cdot\,] = \int (\cdot)\, p_t(\mathbf{x})\, d\mathbf{x}$ and
moving $d/dt$ under the integral,

$$
\int \phi\; \partial_t p_t\; d\mathbf{x} = \int (\nabla\phi \cdot \mathbf{f})\, p_t\; d\mathbf{x} + \tfrac12 g^2 \int (\Delta\phi)\, p_t\; d\mathbf{x}.
$$

The derivatives on the right still act on $\phi$; we move them onto $p_t$ with
integration by parts [Eq. 38.5.5](#eq_mdl-dyn-integration-by-parts). Because $\phi$
vanishes outside a bounded set, no boundary terms appear and no decay of $p_t$
is needed. The drift term needs one move, with $\psi=\phi$ and
$\mathbf u=\mathbf fp_t$; the diffusion term needs two, and its signs cancel:

$$
\int (\nabla\phi\cdot\mathbf f)\,p_t\,d\mathbf x=-\int\phi\,\nabla\cdot(\mathbf f\,p_t)\,d\mathbf x,
\qquad
\int(\Delta\phi)\,p_t\,d\mathbf x=\int\phi\,\Delta p_t\,d\mathbf x.
$$

Substituting both gives one integral against $\phi$:

$$
\int \phi\, \Big(\partial_t p_t +\nabla \cdot (\mathbf{f}\, p_t) - \tfrac12 g^2 \Delta p_t\Big)\, d\mathbf{x}=0.
$$

This holds for every test function $\phi$. The bracket is continuous, and a
continuous function that integrates to zero against every bump is zero (a bump
placed where it is positive would give a positive integral). So the bracket
vanishes pointwise, and $p_t$ solves the **Fokker--Planck equation**, also
called the *Kolmogorov forward equation*:

$$
\partial_t p_t(\mathbf{x}) = -\nabla \cdot \big(\mathbf{f}(\mathbf{x}, t)\, p_t(\mathbf{x})\big) + \tfrac12 g(t)^2\, \Delta p_t(\mathbf{x}).
$$

<p align="right">(38.5.7)</p>

<a id="eq_mdl-dyn-fokker-planck" name="eq_mdl-dyn-fokker-planck"></a>

The first term is the drift's contribution, the second the noise's. For a
matrix noise $\mathbf G\,d\mathbf W$ the second term becomes
$\tfrac12\sum_{ij}\partial_i\partial_j(a_{ij}p_t)$ with
$\mathbf a=\mathbf G\mathbf G^\top$; Exercise
[State-dependent noise](#ex_mdl-fokker-planck-probability-flow-state-dependent-noise) works out
what changes. Risken (1996) collects the many variants of the equation
used in physics.

The derivation gives one direction only: the marginal of the SDE solves the
equation. Later we need the converse, that a solution which starts from $p_0$
*is* the marginal, and for this the equation must have only one solution. It
does under mild conditions, which every drift we use satisfies: $g>0$, and a
drift that is Lipschitz in $\mathbf x$ uniformly in $t$, that is, with a
slope in $\mathbf x$ bounded by one constant for all $t$. Among probability
densities with a given initial law the solution is then unique
(Bogachev et al. (2015) give precise statements). We use
this uniqueness without proof, and say so where we do.

#### The Heat Equation and the Two Terms <a id="the-heat-equation-and-the-two-terms" name="the-heat-equation-and-the-two-terms"></a>

Switch the drift off. The Fokker--Planck equation is then the **heat
equation**,

$$
\mathbf{f} = \mathbf{0} : \qquad \partial_t p_t = \tfrac12 g^2\, \Delta p_t.
$$

<p align="right">(38.5.8)</p>

<a id="eq_mdl-dyn-heat-equation" name="eq_mdl-dyn-heat-equation"></a>

The density rises wherever it lies below its neighborhood average. Before any
general statement, we check it at one point. Take $g=1$, $d=1$ and
$p_t=\mathcal N(0,t)$, the law of Brownian motion started at $0$. With
$p=e^{-x^2/(2t)}/\sqrt{2\pi t}$, direct differentiation gives
$\partial_tp=p\,\big(\tfrac{x^2}{2t^2}-\tfrac1{2t}\big)$ and
$\partial_{xx}p=p\,\big(\tfrac{x^2}{t^2}-\tfrac1t\big)$. At $x=0$, $t=1$:
$p=0.399$, $\partial_tp=-0.1995$ and $\tfrac12\partial_{xx}p=-0.1995$. The
peak sinks at the rate the Laplacian predicts.

More generally, a Gaussian $\mathcal N(\mathbf m,v_t\mathbf I)$ solves the heat
equation when its variance grows as $v_t=v_0+g^2t$ for constant $g$, or as
$v_t=v_0+\int_0^tg(\tau)^2\,d\tau$ when $g$ changes with time. This is the
$\textrm{Var}(W_t)=t$ law of Brownian motion. Noise alone is the
*variance-exploding* family of [Noise as a Forward Process](#sec_mdl-why-randomness), which
diffusion models use with a growing $g(t)$.

Now read the two terms of [Eq. 38.5.7](#eq_mdl-dyn-fokker-planck). The first,
$-\nabla \cdot (\mathbf{f} p)$, is *advection*: it removes density wherever
the drift carries more mass out of a small box than in. The second,
$\tfrac12 g^2 \Delta p$, is *diffusion*: it raises the density where it lies
below its neighborhood average and lowers it where it lies above. It is Itô's
$(dW)^2 = dt$ correction, seen at the level of the density.

#### Gaussian Solutions of the OU Equation <a id="gaussian-solutions-of-the-ou-equation" name="gaussian-solutions-of-the-ou-equation"></a>

For the OU process we know the answer in closed form, which lets us test the
equation on a whole family of solutions. With $f(x) = -\theta x$ in one
dimension, [Eq. 38.5.7](#eq_mdl-dyn-fokker-planck) reads

$$
\partial_t p = \theta\, \partial_x (x\, p) + \tfrac12 g^2\, \partial_{xx} p.
$$

The unknown of a partial differential equation is a whole function, and one
rarely finds it by hand. Here we are lucky. It turns out that for a Gaussian
the equation collapses to two ordinary differential equations, one for the
mean and one for the variance.

**Proposition (Gaussian solutions of the OU equation).** *Let
$p(x, t) = \mathcal{N}(x; m(t), v(t))$ be a Gaussian density with
differentiable mean $m(t)$ and variance $v(t) > 0$. Then $p$ solves the OU
Fokker--Planck equation if and only if*

$$
\dot{m} = -\theta m, \qquad \dot{v} = g^2 - 2\theta v.
$$

<p align="right">(38.5.9)</p>

<a id="eq_mdl-dyn-moment-odes" name="eq_mdl-dyn-moment-odes"></a>

**Proof.** For a Gaussian, $\partial_x p = -\frac{x - m}{v}\, p$. Direct
differentiation turns each side of the PDE into $p$ times a quadratic
polynomial in $(x - m)$:

$$
\partial_t p = p \left[\frac{\dot m}{v}(x - m) + \frac{\dot v}{2v^2}\big((x - m)^2 - v\big)\right],
$$

while, writing $x = (x - m) + m$ in the drift term,

$$
\theta\, \partial_x(x p) + \tfrac{g^2}{2} \partial_{xx} p = p \left[-\frac{\theta m}{v}(x - m) + \Big(\frac{g^2}{2v^2} - \frac{\theta}{v}\Big)\big((x - m)^2 - v\big)\right].
$$

The functions $1, (x - m), (x - m)^2$ are linearly independent, so the two
sides agree for all $x$ only when the coefficients match:
$\dot{m} = -\theta m$ from the linear term and
$\dot{v} = g^2 - 2\theta v$ from the quadratic term (the constant term
repeats the latter). $\blacksquare$

The mean decays and the variance relaxes toward $g^2/(2\theta)$. Solving the
two ODEs from $m(0)=m_0$, $v(0)=v_0$ gives

$$
m(t)=m_0e^{-\theta t},\qquad v(t)=v_0e^{-2\theta t}+\frac{g^2}{2\theta}\big(1-e^{-2\theta t}\big).
$$

For a point start, $v_0=0$, this is the kernel
[Eq. 38.5.1](#eq_mdl-dyn-ou-marginal) at every $t>0$, so the transition density of
[The Ornstein--Uhlenbeck Process](#sec_mdl-ornstein-uhlenbeck) solves the Fokker--Planck equation.

The fixed point $\dot m = \dot v = 0$ is $m = 0$, $v = g^2/(2\theta)$: the
stationary Gaussian is the steady state $\partial_t p = 0$ of the PDE
(Exercise [Stationary density from zero current](#ex_mdl-fokker-planck-probability-flow-stationary-density)
derives it without assuming a Gaussian form). Setting $\theta = 0$ recovers
the heat equation's $\dot v = g^2$.

The luck has a cause, and a limit. The drift is linear, so a Gaussian stays
Gaussian and its first two moments form a closed system. For the double-well
drift $f(x)=x-x^3$ of the same exercise, the equation for
$\mathbb{E}[X^2]$ contains $\mathbb{E}[X^4]$, the one for $\mathbb{E}[X^4]$
contains $\mathbb{E}[X^6]$, and the chain never closes.

#### Linearity and Mixtures <a id="linearity-and-mixtures" name="linearity-and-mixtures"></a>

Real data are not Gaussian either, so we need a density with more structure
that we can still follow in closed form. With a linear drift a Gaussian
mixture is one. Our running "data" density is

$$
p_0=\tfrac12\,\mathcal N(-2,\,0.25)+\tfrac12\,\mathcal N(2,\,0.25),
$$

two well-separated modes of standard deviation $0.5$. A draw from $p_0$ picks
a component $\mathcal N(\mu_k,v_k)$ and then a point from it. By the kernel
[Eq. 38.5.1](#eq_mdl-dyn-ou-marginal), $X_t$ is $\alpha_tX_0$ plus an independent
$\mathcal N(0,\sigma_t^2)$ variable. Given the component, it is therefore a
sum of two independent Gaussians, with mean $\alpha_t\mu_k$ and variance
$\alpha_t^2v_k+\sigma_t^2$, and averaging over the component gives the
marginal: the mixture of the evolved components. With $\theta=1$,
$g=\sqrt2$ it is the mixture of
$\mathcal N\big(\pm2e^{-t},\,1-0.75\,e^{-2t}\big)$, in closed form at every
time.

The same fact can be read off the Fokker--Planck equation, which is linear in
$p$. A mixture $w_1p^{(1)}_t+w_2p^{(2)}_t$ of solutions is therefore a
solution, and by the uniqueness stated after
[Eq. 38.5.7](#eq_mdl-dyn-fokker-planck) it is the marginal for the mixed start.
Under OU each Gaussian component follows the moment ODEs
[Eq. 38.5.9](#eq_mdl-dyn-moment-odes) on its own.

Every experiment from here on uses this marginal, so we define it once,
together with its CDF and a sampler. The parameters are explicit arguments, so
the exercises can change them.

<a id="fokker-planck-mixture-setup" name="fokker-planck-mixture-setup"></a>

```python
ws, mus, v0s = np.array([0.5, 0.5]), np.array([-2.0, 2.0]), np.array([0.25, 0.25])
erf = np.vectorize(math.erf)            # the error function, on arrays

def mixture_params(t, mus=mus, v0s=v0s, theta=theta, g=g):
    """Means and variances of the OU-evolved components (moment ODEs)."""
    alpha = np.exp(-theta * t)
    return alpha * mus, alpha**2 * v0s + g**2 / (2 * theta) * (1 - alpha**2)

def gauss(x, m, v):
    return np.exp(-(x - m)**2 / (2 * v)) / np.sqrt(2 * np.pi * v)

def p_t(x, t, ws=ws, mus=mus, v0s=v0s):
    """Exact marginal density of the mixture at time t."""
    m, v = mixture_params(t, mus, v0s)
    return sum(w * gauss(x, mk, vk) for w, mk, vk in zip(ws, m, v))

def mixture_cdf(x, t, ws=ws, mus=mus, v0s=v0s):
    m, v = mixture_params(t, mus, v0s)
    return sum(w * 0.5 * (1 + erf((x - mk) / np.sqrt(2 * vk)))
               for w, mk, vk in zip(ws, m, v))

def sample_p0(n, rng, ws=ws, mus=mus, v0s=v0s):
    k = rng.choice(len(ws), size=n, p=ws)   # component of each draw
    return mus[k] + np.sqrt(v0s[k]) * rng.standard_normal(n)
```

With the closed form in code, we can put it into the PDE directly. Both sides
are evaluated on a grid at $t=0.25$, $1$ and $3$, with $\partial_t$ by a
centered difference in time and the $x$-derivatives by `np.gradient`. Finite
differences leave a residual even for an exact solution, so the cell uses two
grids, the second twice as fine: the truncation error of these second-order
stencils must fall by a factor of four.

<a id="fokker-planck-ou-residual" name="fokker-planck-ou-residual"></a>

```python
def fp_residual(t, points, eps=1e-5):
    """Largest Fokker--Planck residual on a grid of `points`, and max|dp/dt|."""
    xs = np.linspace(-5.0, 5.0, points)
    dx = xs[1] - xs[0]
    dpdt = (p_t(xs, t + eps) - p_t(xs, t - eps)) / (2 * eps)
    p = p_t(xs, t)
    rhs = (np.gradient(theta * xs * p, dx)                 # -d/dx(f p)
           + 0.5 * g**2 * np.gradient(np.gradient(p, dx), dx))
    res = (dpdt - rhs)[5:-5]            # trim the one-sided edge stencils
    return np.abs(res).max(), np.abs(dpdt).max()

for t in (0.25, 1.0, 3.0):
    (r1, dpdt), (r2, _) = fp_residual(t, 4001), fp_residual(t, 8001)
    print(f't={t}: max|dp/dt| = {dpdt:.1e}; max|residual| at 4001, 8001 points: '
          f'{r1:.1e}, {r2:.1e} (ratio {r1 / r2:.1f})')
```

The residual is three to five orders of magnitude below $\partial_tp$ at each
time ($4\times10^{-6}$ against $0.44$ at $t=0.25$; at $t=3$ the density barely
moves, and $10^{-6}$ stands against $3\times10^{-3}$), and the finer grid
divides it by four at all three times. What is left is truncation error. The
argument did not need this computation; the cell guards against a slip in the
code on which all later experiments rely.

### The Score Function <a id="sec_mdl-score-function" name="sec_mdl-score-function"></a>

The smoothing term of the Fokker--Planck equation will turn out to be
transport in disguise, and the velocity of that transport is built from one
field, the gradient of $\log p_t$. The identity
$\nabla p=p\,\nabla\log p$ puts it inside the Laplacian
([The Continuity Equation and the Probability-Flow ODE](#sec_mdl-continuity-equation)). Every construction from there on
needs this field, so we look at it first, with the mixture as the main
example.

#### Definition and Geometry <a id="definition-and-geometry" name="definition-and-geometry"></a>

The question is which direction, from a point $\mathbf x$, leads most quickly
toward more probable points. The **score** of a density $p_t$ answers it:

$$
\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}).
$$

<p align="right">(38.5.10)</p>

<a id="eq_mdl-dyn-score-def" name="eq_mdl-dyn-score-def"></a>

The score is a vector field over data space that points uphill on the
log-density. The gradient is with respect to the input $\mathbf{x}$, not the
parameters of a model; [The Score and the Fisher Divergence](34_chapter_mdl-information-theory.md#sec_mdl-fisher-divergence) introduced this
data score and contrasted it with the parameter score of maximum likelihood.

The length of $\mathbf s_t$ is the rate at which $\log p_t$ increases,
$\|\nabla p_t\|/p_t$. It is therefore large where the density is small but
changing, in the tails and in the valleys between modes, and not where the
density is large. The score vanishes at the critical points of $p_t$: modes,
minima and saddles, which its derivative tells apart.

Take a Gaussian first. For
$p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf I)$ the
log-density is $-\|\mathbf{x} - \boldsymbol{\mu}\|^2 / (2v) + \textrm{const}$,
so

$$
\nabla \log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}.
$$

<p align="right">(38.5.11)</p>

<a id="eq_mdl-dyn-gaussian-score" name="eq_mdl-dyn-gaussian-score"></a>

This is the linear spring of [The Score and the Fisher Divergence](34_chapter_mdl-information-theory.md#sec_mdl-fisher-divergence): it pulls
toward the mean, and it is stiffer for smaller variance. With $\mu=0$,
$v=0.25$ and $x=1$ it is $-4$, four times the pull at unit variance. For a
general covariance the spring is
$-\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu})$.
[Figure: The score $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$ of a…](#fig_mdl-dyn-score-field) shows the score field of a two-mode density
in two dimensions.

![The score $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$ of a two-component Gaussian mixture, drawn over density contours. The arrows point uphill and vanish at critical points; the orange points mark the two modes, and the symmetry point between them is another zero, with different curvature. Arrows have the true length $\|\nabla p\|/p$, capped at $4$ in the far tails, where it grows without bound; they are short near the modes and the saddle.](img/mdl-dyn-score-field.svg)

<a id="fig_mdl-dyn-score-field" name="fig_mdl-dyn-score-field"></a>

#### The Score of a Gaussian Mixture <a id="the-score-of-a-gaussian-mixture" name="the-score-of-a-gaussian-mixture"></a>

Our data density is a mixture, so we need its score in a form we can evaluate
and read. For $p(x) = \sum_k w_k\, N_k(x)$ with weights $w_k$ and components
$N_k(x)=\mathcal{N}(x; \mu_k, v_k)$, differentiate $\log p$ directly:

$$
\nabla \log p(x) = \frac{\sum_k w_k \nabla N_k(x)}{\sum_j w_j N_j(x)} = \sum_k r_k(x) \left(-\frac{x - \mu_k}{v_k}\right), \qquad r_k(x) = \frac{w_k N_k(x)}{\sum_j w_j N_j(x)}.
$$

<p align="right">(38.5.12)</p>

<a id="eq_mdl-dyn-mixture-score" name="eq_mdl-dyn-mixture-score"></a>

The mixture's score is a weighted average of the component springs. The weight
$r_k(x)$ is the *responsibility* of component $k$, the posterior probability
that a point at $x$ came from it, as in [The Score and the Fisher Divergence](34_chapter_mdl-information-theory.md#sec_mdl-fisher-divergence).
For two components with equal weights, means $\pm\mu$ and a common variance
$v_0$, the responsibilities reduce to a logistic function of $x$ and the
score has the closed form

$$
s_0(x) = \frac{\mu \tanh\!\left(\mu x / v_0\right) - x}{v_0}.
$$

<p align="right">(38.5.13)</p>

<a id="eq_mdl-dyn-tanh-score" name="eq_mdl-dyn-tanh-score"></a>

Near each mode $\tanh \to \pm 1$ and the score is the local spring
$-(x \mp \mu)/v_0$. For the running mixture, $\mu=2$ and $v_0=0.25$, it is
$s_0(x)=8\tanh(8x)-4x$. At $x = 0$ the score vanishes, the third critical
point, and it grows from zero with slope

$$
s_0'(0)=\frac{\mu^2-v_0}{v_0^2}=60.
$$

A positive slope means that $x=0$ is a minimum of the density, a repeller of
the uphill flow $\dot x=s_0(x)$. The mixture has two modes exactly when
$\mu^2>v_0$; for $\mu^2\le v_0$ they merge into one (Exercise
[Mode merging](#ex_mdl-fokker-planck-probability-flow-mode-merging)).

In code we use the general formula [Eq. 38.5.12](#eq_mdl-dyn-mixture-score), with a
numerically stable softmax for the responsibilities, because the later
experiments need the score of $p_t$ at every time. The tanh form, the zeros
and the slope $60$ serve as checks on the implementation.

<a id="fokker-planck-mixture-score" name="fokker-planck-mixture-score"></a>

```python
def score_t(x, t, ws=ws, mus=mus, v0s=v0s):
    """Exact score of p_t: responsibility-weighted component springs."""
    m, v = mixture_params(t, mus, v0s)
    logw = np.stack([np.log(w) - 0.5 * np.log(2 * np.pi * vk)
                     - (x - mk)**2 / (2 * vk) for w, mk, vk in zip(ws, m, v)])
    r = np.exp(logw - logw.max(axis=0))
    r /= r.sum(axis=0)                  # responsibilities, a stable softmax
    return sum(rk * -(x - mk) / vk for rk, mk, vk in zip(r, m, v))

gs = np.linspace(-3.5, 3.5, 1400)
mu, v0 = mus[1], v0s[1]
s = score_t(gs, 0.0)
s_tanh = (mu * np.tanh(mu * gs / v0) - gs) / v0
print(f'max|responsibility form - tanh form| = {np.abs(s - s_tanh).max():.1e}')
mid = (gs[:-1] + gs[1:]) / 2
print('score changes sign near', np.round(mid[s[:-1] * s[1:] < 0], 2) + 0.0)
delta = 1e-5                            # centered difference at x = 0
print(f'slope at 0: {(score_t(delta, 0.0) - score_t(-delta, 0.0)) / (2 * delta):.2f}, '
      f'formula (mu^2 - v0) / v0^2 = {(mu**2 - v0) / v0**2:.2f}')
dens = p_t(gs, 0.0)
d2l.plot(gs, [s, dens * np.abs(s).max() / dens.max()], 'x', '',
         legend=['score s(x)', 'density (rescaled)'], figsize=(5.5, 3))
```

The checks pass: the two formulas agree to machine precision, and the zeros
and the slope are where we computed them. What the plot adds is where the
score is large: in the valley between the modes, where the density is nearly
zero but its logarithm climbs steeply toward either mode, and in the tails.

### The Continuity Equation and the Probability-Flow ODE <a id="sec_mdl-continuity-equation" name="sec_mdl-continuity-equation"></a>

The Fokker--Planck equation describes particles that move at random. Which
law governs particles that move deterministically? It turns out that the two
laws coincide once the noise is written as a velocity.

#### Conservation of Probability <a id="conservation-of-probability" name="conservation-of-probability"></a>

Forget noise for a moment. Suppose every particle follows a velocity field,
$\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$. What PDE does their density
$q_t$ obey? Probability is neither created nor destroyed, so the mass inside a
fixed region $\Omega$ can change only by flowing across its boundary.
Particles cross a small patch of boundary at the rate density times velocity.
We call this flux density the **probability current**,
$\mathbf j=q\,\mathbf u$: at each point it gives the rate, per unit area, at
which probability crosses a surface placed there. The mass balance of the
region is

$$
\frac{d}{dt} \int_\Omega q_t\; d\mathbf{x} = -\oint_{\partial\Omega} \mathbf j \cdot \mathbf{n}\; dS = -\int_\Omega \nabla \cdot (q_t \mathbf{u})\; d\mathbf{x},
$$

<p align="right">(38.5.14)</p>

<a id="eq_mdl-dyn-mass-balance" name="eq_mdl-dyn-mass-balance"></a>

where the divergence theorem [Eq. 38.5.3](#eq_mdl-dyn-divergence-theorem) turned the
boundary flux into a volume integral. The mass inside changes at minus the net
outflow. Since $\Omega$ is arbitrary, the integrands agree pointwise, which
gives the **continuity equation**:

$$
\partial_t q_t + \nabla \cdot (q_t\, \mathbf{u}) = 0.
$$

<p align="right">(38.5.15)</p>

<a id="eq_mdl-dyn-continuity" name="eq_mdl-dyn-continuity"></a>

The density at a point falls at the rate at which the current diverges there.
In one dimension the balance reads
$\partial_t \int_a^b q\,dx = j(a) - j(b)$: what flows in at $a$ minus what
flows out at $b$.
[Figure: The continuity equation as a flux balance](#fig_mdl-dyn-fokker-planck-flux) draws it.

![The continuity equation as a flux balance. The velocity is here a constant drift $f$ and the density is written $p$: the density $p(x)$ (blue) is carried by $f$, giving the probability current $j(x)=f\,p(x)$. On the window from $a$ to $b$ on the right flank of the bump, the mass inside (orange) grows at the rate $j(a)-j(b)$, the net inflow: more current enters at $a$ than leaves at $b$ because the density is higher at $a$.](img/mdl-dyn-fokker-planck-flux.svg)

<a id="fig_mdl-dyn-fokker-planck-flux" name="fig_mdl-dyn-fokker-planck-flux"></a>

The balance also says what happens at the edges of the domain. On all of
$\mathbb R^d$ we assume that the current decays at infinity. For the
Fokker--Planck equation this means that $\mathbf fp_t$ and $\nabla p_t$ decay,
which Gaussian tails ensure even though the OU drift grows linearly. Integrating
[Eq. 38.5.15](#eq_mdl-dyn-continuity) over $\mathbb{R}^d$ then gives
$\frac{d}{dt}\int q_t = 0$: total probability is conserved. On a bounded
domain a *reflecting* boundary imposes $\mathbf j\cdot\mathbf n=0$, so mass is
conserved there too, while an *absorbing* boundary imposes $q=0$, and mass can
leave.

Two small cases show the equation at work in one dimension. For a translation,
$u=c$, the equation is $\partial_tq+c\,\partial_xq=0$, solved by
$q_t(x)=q_0(x-ct)$: the profile slides without changing shape. For a
contraction, $u=-x$, every particle moves as $x(t)=x(0)e^{-t}$, the cloud
shrinks by the factor $e^{-t}$, and since the mass of each interval is
preserved, the density carried along each trajectory rises by $e^{t}$.

The contraction suggests a general rule for the density seen by a moving
particle. Expanding the divergence with the product rule,

$$
\nabla\cdot(q\,\mathbf u)=\mathbf u\cdot\nabla q+q\,\nabla\cdot\mathbf u,
$$

the continuity equation becomes $\partial_tq+\mathbf u\cdot\nabla q=-q\,\nabla\cdot\mathbf u$.
The left side is the rate of change of $q$ along a trajectory
$\mathbf x(t)$ of $\dot{\mathbf x}=\mathbf u$, by the chain rule. Dividing by
$q$,

$$
\frac{d}{dt}\log q_t(\mathbf{x}(t)) = -\nabla \cdot \mathbf{u}(\mathbf{x}(t), t).
$$

<p align="right">(38.5.16)</p>

<a id="eq_mdl-dyn-log-density-rule" name="eq_mdl-dyn-log-density-rule"></a>

Along a trajectory the log-density falls at the rate of the local expansion.
For the contraction, $\nabla\cdot u=-1$ and the log-density rises at rate
$1$, as computed above. The trajectories of $\dot{\mathbf x}=\mathbf u$ are
called the **characteristics** of the continuity equation. The rule is the
instantaneous change of variables of [Continuous Normalizing Flows](#sec_mdl-continuous-normalizing-flows),
proved there along trajectories.

#### Diffusion as Transport <a id="diffusion-as-transport" name="diffusion-as-transport"></a>

The Fokker--Planck equation [Eq. 38.5.7](#eq_mdl-dyn-fokker-planck) is not yet a
continuity equation: next to the transport term $-\nabla \cdot (\mathbf{f} p)$
it has a Laplacian. The chain rule turns the Laplacian into a transport term.
It is a one-line calculation, and the most consequential one of the section.
Wherever $p > 0$,

$$
\nabla p = p\, \nabla \log p,
$$

<p align="right">(38.5.17)</p>

<a id="eq_mdl-dyn-grad-log" name="eq_mdl-dyn-grad-log"></a>

which is the derivative of $\log p$ written backward, and therefore

$$
\tfrac12 g^2\, \Delta p = \tfrac12 g^2\, \nabla \cdot (\nabla p) = \nabla \cdot \big(p \cdot \tfrac12 g^2 \nabla \log p\big).
$$

<p align="right">(38.5.18)</p>

<a id="eq_mdl-dyn-diffusion-as-transport" name="eq_mdl-dyn-diffusion-as-transport"></a>

The diffusion term is the divergence of a current, the density times
$+\tfrac12 g^2\nabla\log p$. Moved to the left side of a continuity equation
it appears with a minus sign, as a velocity $-\tfrac12 g^2\nabla\log p$.

**Proposition (Fokker--Planck is a continuity equation).** *Wherever
$p_t > 0$, the Fokker--Planck equation [Eq. 38.5.7](#eq_mdl-dyn-fokker-planck) is
equivalent to*

$$
\partial_t p_t + \nabla \cdot (p_t\, \mathbf{u}_t) = 0, \qquad \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\, \nabla \log p_t(\mathbf{x}).
$$

<p align="right">(38.5.19)</p>

<a id="eq_mdl-dyn-pf-velocity" name="eq_mdl-dyn-pf-velocity"></a>

**Proof.** Substitute [Eq. 38.5.18](#eq_mdl-dyn-diffusion-as-transport) into
[Eq. 38.5.7](#eq_mdl-dyn-fokker-planck) and merge the two divergences:

$$
\begin{aligned}
\partial_t p
&= -\nabla \cdot (\mathbf{f} p) + \nabla \cdot \big(p \cdot \tfrac12 g^2 \nabla \log p\big) \\
&= -\nabla \cdot \big(p\, [\mathbf{f} - \tfrac12 g^2 \nabla \log p]\big). \qquad \blacksquare
\end{aligned}
$$

At the level of densities, the SDE moves probability as if each particle
followed the velocity $\mathbf u_t$: the drift plus a push down the
log-density gradient. The corresponding current is

$$
\mathbf j=\mathbf f\,p_t-\tfrac12g^2\,\nabla p_t=p_t\,\mathbf u_t.
$$

<p align="right">(38.5.20)</p>

<a id="eq_mdl-dyn-probability-current" name="eq_mdl-dyn-probability-current"></a>

The heat equation shows what this velocity looks like. Take $\mathbf f=0$ and
$p_t=\mathcal N(0,v_t)$ in one dimension with $v_t=v_0+g^2t$. The score is
$-x/v_t$, so

$$
u_t(x)=-\tfrac12g^2\Big(-\frac{x}{v_t}\Big)=\frac{g^2}{2v_t}\,x.
$$

The velocity points away from the center and is proportional to the distance
from it, and it weakens as the density widens. The ODE $\dot x=g^2x/(2v_t)$
separates: $\frac{d}{dt}\log x=\frac{g^2}{2v_t}=\frac12\frac{d}{dt}\log v_t$,
so

$$
x(t)=x(0)\sqrt{v_t/v_0}.
$$

<p align="right">(38.5.21)</p>

<a id="eq_mdl-dyn-heat-pf-solution" name="eq_mdl-dyn-heat-pf-solution"></a>

Every particle is stretched by the same factor, and a Gaussian stretched by
$\sqrt{v_t/v_0}$ has variance $v_t$, which is the variance that Brownian
motion produces. With $v_0=g=1$ and $t=3$ every particle doubles its distance
from the center. A Brownian particle started at $x=1$ instead lands at $1$
plus a draw of standard deviation $\sqrt3\approx1.73$. The two processes
agree on the histogram at every time but move individual particles differently
([Figure: The heat equation $\partial_tp=\frac12\partial_{xx}p$ from…](#fig_mdl-dyn-diffusion-outward-flow)).

![The heat equation $\partial_tp=\frac12\partial_{xx}p$ from $p_0=\mathcal N(0,1)$, solved as a flow. (a) The density at $t=0$ and at $t=3$, with the velocity $u_0(x)=x/2$ drawn as arrows on the axis: outward and proportional to distance. The particle at $x=1$ moves to $x=2$ by $t=3$, and the density it carries halves. (b) Flow trajectories $x(0)\sqrt{1+t}$, smooth and never crossing, against three Brownian paths from $x=1$ and their one-standard-deviation envelope $1\pm\sqrt t$.](img/mdl-dyn-diffusion-outward-flow.svg)

<a id="fig_mdl-dyn-diffusion-outward-flow" name="fig_mdl-dyn-diffusion-outward-flow"></a>

There is a limit to this construction. As $v_0\to0$ the velocity at small
times is $g^2x/(2g^2t)=x/(2t)$, which is unbounded as $t\to0$. A
deterministic flow can spread a point mass into a Gaussian only through a
field that blows up at the start, because a Lipschitz flow maps one point to
one point.

The next cell runs this example. From one draw of $20{,}000$ points of
$\mathcal N(0,1)$ it forms a Brownian cloud at $t=3$ (adding an independent
$\mathcal N(0,3)$ increment) and a flow cloud by integrating
$\dot x=x/(2(1+t))$ with Heun's method ([Section 38.2](#sec_mdl-euler-runge-kutta)).
It prints the two standard deviations, and how far the flow cloud is from the
starting sample doubled.

<a id="fokker-planck-diffusion-identity" name="fokker-planck-diffusion-identity"></a>

```python
def heat_velocity(x, t, v0=1.0, g=1.0):  # u_t = -(1/2) g^2 score = g^2 x / (2 v_t)
    return g**2 * x / (2 * (v0 + g**2 * t))

n, T, steps = 20_000, 3.0, 600
dt = T / steps
z = rng.standard_normal(n)              # p_0 = N(0, 1)
x_bm = z + np.sqrt(T) * rng.standard_normal(n)   # Brownian motion to time T
x_ode = z.copy()
for k in range(steps):                  # Heun steps for the probability flow
    k1 = heat_velocity(x_ode, k * dt)
    k2 = heat_velocity(x_ode + dt * k1, (k + 1) * dt)
    x_ode += 0.5 * dt * (k1 + k2)
print(f'std at t={T}: Brownian {x_bm.std():.3f}, flow {x_ode.std():.3f}, '
      f'exact {np.sqrt(1 + T):.3f}')
print(f'max|x_ode - 2 z| = {np.abs(x_ode - 2 * z).max():.1e}')
```

Both clouds have standard deviation $2.00$ up to a sampling error of order
$0.01$, and the flow map equals $x\mapsto2x$ up to a Heun error below
$10^{-5}$. Random kicks and a deterministic stretch have produced the same
histogram.

#### The Probability-Flow ODE <a id="sec_mdl-probability-flow-ode" name="sec_mdl-probability-flow-ode"></a>

The heat equation was one example. The proposition above says that the same
construction works for every SDE of our form: following the velocity
$\mathbf u_t$ gives an ODE,

$$
\frac{d\mathbf{x}}{dt} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\, \nabla \log p_t(\mathbf{x}),
$$

<p align="right">(38.5.22)</p>

<a id="eq_mdl-dyn-pf-ode" name="eq_mdl-dyn-pf-ode"></a>

the **probability-flow ODE** (Song, 2021). The next proposition is
the first of the two results that generative models take from this section.

**Proposition (the deterministic twin).** *Let $p_t$ be the marginal density
of $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$,
$\mathbf{X}_0 \sim p_0$, assumed smooth and positive, so that it solves the
Fokker--Planck equation. Suppose that $\mathbf u_t$ is
continuous in $t$, continuously differentiable in $\mathbf x$, and Lipschitz
in $\mathbf x$ with a constant that does not depend on $t$. Let
$\mathbf{x}(t)$ solve [Eq. 38.5.22](#eq_mdl-dyn-pf-ode) with
$\mathbf{x}(0) \sim p_0$. Then $\mathbf{x}(t) \sim p_t$ for every $t$: the ODE
and the SDE share all time-marginals.*

**Proof.** By the existence and uniqueness theorem of
[Existence and Uniqueness](#sec_mdl-ode-existence-uniqueness), a field that is Lipschitz with a
constant independent of $t$ has exactly one trajectory through every point,
forward and backward, so its time-$t$ map is a bijection of $\mathbb R^d$. Let
$q_t$ be the density of the ODE's state. There is no circle here: the field
$\mathbf{u}_t$ is built from $p$, not from $q$, so it is a known velocity and
$q_t$ obeys the continuity equation
$\partial_t q + \nabla \cdot (q \mathbf{u}_t)=0$. By the previous
proposition $p_t$ solves the same equation, and both start from
$q_0 = p_0$. The derivation of the log-density rule
[Eq. 38.5.16](#eq_mdl-dyn-log-density-rule) used only this PDE, so along each
characteristic $\log q_t$ and $\log p_t$ change at the same rate
$-\nabla\cdot\mathbf u_t$, and they start equal. Since the characteristics
reach every point, $q_t = p_t$ everywhere. $\blacksquare$

The Lipschitz hypothesis holds for the OU drift and for the score of a
Gaussian or a Gaussian mixture with positive component variances, whose
slope is bounded for $t$ in $[0,T]$.

The marginals agree; the paths do not. An SDE path is jagged and crosses
other paths. An ODE trajectory is smooth, and two trajectories never meet at
the same point at the same time, by uniqueness (panel (b) of
[Figure: The heat equation $\partial_tp=\frac12\partial_{xx}p$ from…](#fig_mdl-dyn-diffusion-outward-flow)).

The ODE also gives a likelihood. Integrating the log-density rule
[Eq. 38.5.16](#eq_mdl-dyn-log-density-rule) with $q_t=p_t$ along a trajectory from $0$
to $T$ gives

$$
\log p_0(\mathbf{x}(0)) = \log p_T(\mathbf{x}(T)) + \int_0^T \nabla \cdot \mathbf{u}_t(\mathbf{x}(t))\; dt.
$$

<p align="right">(38.5.23)</p>

<a id="eq_mdl-dyn-pf-likelihood" name="eq_mdl-dyn-pf-likelihood"></a>

The log-density of a data point is the log-density of its image at time $T$,
which is nearly Gaussian and easy to evaluate, plus the accumulated expansion
along the way. With a learned score in place of the exact one this is, up to
solver error, the log-density of the *model* defined by that field
(Song, 2021). It is one of the two numbers by which the likelihood
of a diffusion model is reported; the other is a variational bound
([Section 17.6](23_chapter_diffusion-models.md#sec_diffusion-design-space)).

#### SDE and ODE Marginals Compared <a id="sde-and-ode-marginals-compared" name="sde-and-ode-marginals-compared"></a>

The heat flow was a stretch of one Gaussian. On the mixture the proposition
has more to do: the density changes shape, from two modes to one, and the
jagged and the smooth process must still agree on it at every time. From one
sample of $p_0$ we launch two clouds of $20{,}000$ particles: one follows the
SDE with Euler--Maruyama steps, the other the probability-flow ODE with Heun
steps and the exact score. As a yardstick we compute the one-sample
Kolmogorov--Smirnov distance of each cloud to the exact CDF of $p_t$, the
largest gap between the empirical and the exact CDF. For an exact sample of
size $n$ this distance exceeds $1.36/\sqrt n$ only $5\%$ of the time. Before
looking at the output, guess which cloud's distance changes more from one
snapshot to the next.

<a id="fokker-planck-pf-ode-overlay" name="fokker-planck-pf-ode-overlay"></a>

```python
def pf_velocity(x, t, score=score_t, theta=theta, g=g):
    return -theta * x - 0.5 * g**2 * score(x, t)   # u_t = f - (1/2) g^2 s_t

def ks_exact(sample, t, **mixture):
    """One-sample Kolmogorov--Smirnov distance to the exact p_t."""
    xs_sorted, n = np.sort(sample), len(sample)
    F = mixture_cdf(xs_sorted, t, **mixture)
    return max((np.arange(1, n + 1) / n - F).max(), (F - np.arange(n) / n).max())

n, T, steps = 20_000, 3.0, 600
dt = T / steps
x_sde = sample_p0(n, rng)
x_ode = x_sde.copy()                    # both clouds start from one sample
snaps = {}
for k in range(steps):
    t = k * dt
    x_sde += -theta * x_sde * dt + g * np.sqrt(dt) * rng.standard_normal(n)
    k1 = pf_velocity(x_ode, t)          # Heun steps for the ODE
    k2 = pf_velocity(x_ode + dt * k1, t + dt)
    x_ode += 0.5 * dt * (k1 + k2)
    if k + 1 in (50, 200, 600):         # t = 0.25, 1, 3
        snaps[(k + 1) * dt] = (x_sde.copy(), x_ode.copy())
print(f'95% band for n = {n}: {1.36 / np.sqrt(n):.4f}')
for t, (a, b) in snaps.items():
    print(f't={t:.2f}: KS(SDE) = {ks_exact(a, t):.4f}, KS(ODE) = {ks_exact(b, t):.4f}')
gx = np.linspace(-3.5, 3.5, 400)
d2l.set_figsize((5.5, 3))
d2l.plt.hist(snaps[0.25][0], bins=80, density=True, alpha=0.4, label='SDE')
d2l.plt.hist(snaps[0.25][1], bins=80, density=True, alpha=0.4, label='PF-ODE')
d2l.plt.plot(gx, p_t(gx, 0.25), 'k', label='exact $p_t$, t = 0.25')
d2l.plt.xlabel('x'); d2l.plt.legend(loc='upper center', fontsize=8);
```

In most runs both clouds stay within the $0.0096$ band at all three times,
with distances between about $0.003$ and $0.01$. A value just above the band
is no alarm: the band is a $5\%$ threshold, and an exact sample crosses it one
time in twenty. At $t=0.25$ the marginal is still bimodal, and both
histograms reproduce its two modes; by $t=1$ it has a single mode (the
merging time is $0.78$, Exercise
[Mode merging](#ex_mdl-fokker-planck-probability-flow-mode-merging)).

Now the guess. The ODE's distance is the same at all three times, to every
digit printed. A strictly increasing map that carries $p_0$ to $p_t$ carries
the sample's empirical CDF along with it, so the ODE cloud keeps the distance
its starting sample had and adds only solver error. The SDE cloud is redrawn
by the noise at every step, and its distance fluctuates.

### Time Reversal <a id="sec_mdl-time-reversal" name="sec_mdl-time-reversal"></a>

The forward SDE turns data into noise. Generation needs the process played
backward, from noise to data. This may sound impossible: the heat equation
cannot be solved backward from an arbitrary final density, because smoothing
destroys detail that nothing can restore. We do not solve it backward. The
forward family $p_t$ is given, and we ask only for a process that visits it
in reverse order ([Figure: The forward marginals of the running mixture…](#fig_mdl-dyn-forward-reverse)); its drift will
contain $\nabla\log p_t$, which carries the destroyed detail. The
probability-flow ODE is one such process, integrated backward. For the SDE
the answer is less obvious: the backward process is again a diffusion, and
its drift carries twice the score correction of the ODE.

![The forward marginals of the running mixture $p_0=\frac12\mathcal N(-2,0.25)+\frac12\mathcal N(2,0.25)$ under OU with $\theta=1$, $g=\sqrt2$, exact at every time. The reverse processes of this section run the same marginals from right to left. The flat top at $t\approx0.78$ is where the two modes merge.](img/mdl-dyn-forward-reverse.svg)

<a id="fig_mdl-dyn-forward-reverse" name="fig_mdl-dyn-forward-reverse"></a>

#### Bayes' Rule on an Infinitesimal Step <a id="bayes-rule-on-an-infinitesimal-step" name="bayes-rule-on-an-infinitesimal-step"></a>

To reverse one small step we use Bayes' rule to ask where a particle came
from. Over a short interval $\tau$ the forward step is the Euler--Maruyama
Gaussian ([The Euler--Maruyama Scheme](#sec_mdl-euler-maruyama)):

$$
p(\mathbf{x}_{t+\tau} \mid \mathbf{x}_t) \approx \mathcal{N}\big(\mathbf{x}_{t+\tau};\; \mathbf{x}_t + \mathbf{f}(\mathbf{x}_t, t)\,\tau,\; g^2 \tau\, \mathbf I\big).
$$

Now condition on the endpoint $\mathbf{x}_{t+\tau} = \mathbf{y}$. Bayes' rule
gives the probable starting points as the forward kernel reweighted by the
marginal at time $t$:

$$
p(\mathbf{x}_t = \mathbf{x} \mid \mathbf{x}_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\; p_t(\mathbf{x}).
$$

A starting point is likely if it could have reached $\mathbf y$ and if it was
likely to begin with. Take logarithms and expand $\log p_t(\mathbf{x})$ around
the endpoint:
$\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y}) \cdot \nabla \log p_t(\mathbf{y})$.
The step $\mathbf x-\mathbf y$ is of size $\sqrt{\tau}$, so the neglected
quadratic term is of order $\tau$ and changes the posterior only at higher
order. To the same order we may evaluate $\mathbf f$ at $\mathbf y$ instead of
$\mathbf x$, since $\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)$ is of size
$\sqrt\tau$ and is multiplied by $\tau$. Now a linear term added to a
Gaussian exponent shifts the mean by the variance times the slope and leaves
the variance alone (complete the square). The exponent is
$-\|\mathbf{x} - (\mathbf{y} - \mathbf{f}(\mathbf y,t)\,\tau)\|^2 / (2 g^2 \tau)$,
the variance is $g^2\tau$ and the slope is $\nabla \log p_t(\mathbf{y})$:

$$
p(\mathbf{x} \mid \mathbf{y}) \approx \mathcal{N}\big(\mathbf{x};\; \mathbf{y} - [\mathbf{f}(\mathbf{y}, t) - g^2 \nabla \log p_t(\mathbf{y})]\,\tau,\; g^2 \tau\, \mathbf I\big).
$$

<p align="right">(38.5.24)</p>

<a id="eq_mdl-dyn-reverse-step" name="eq_mdl-dyn-reverse-step"></a>

A backward step is a Gaussian kick of the same variance $g^2\tau$, whose
drift is the forward drift corrected by the full $g^2$ times the score. The
marginal $p_t$ acts as a prior that bends the reversed step toward where the
data density was.

#### The Reverse-Time SDE <a id="the-reverse-time-sde" name="the-reverse-time-sde"></a>

The one-step calculation is a heuristic: it expands to first order and starts
from an approximate kernel. Anderson (1982) proved that it gives the
right answer for the whole process. We state his theorem without proof: the
time reversal of the diffusion $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$
is the **reverse-time SDE**

$$
d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\, \nabla_{\mathbf{x}} \log p_t(\mathbf{X})\big]\,dt + g(t)\, d\bar{\mathbf{W}},
$$

<p align="right">(38.5.25)</p>

<a id="eq_mdl-dyn-reverse-sde" name="eq_mdl-dyn-reverse-sde"></a>

integrated from $t = T$ down to $t = 0$. Here $\bar{\mathbf{W}}$ is a Brownian
motion that runs backward in time; in a simulation it means a fresh Gaussian
increment at each backward step. Started from $\mathbf{X}_T \sim p_T$, the
process has marginal $p_t$ at every intermediate time, and at $t=0$ it
delivers the data density. The theorem identifies the reversed process as a
whole; below we prove only the statement about marginals, which is the part
that sampling needs.

Read as steps, the display is the calculation of the previous subsection.
Going from $t+\tau$ down to $t$ is a step with $dt=-\tau$, so the particle
moves by $-[\mathbf f-g^2\nabla\log p_t]\,\tau$ plus a kick of variance
$g^2\tau$, and this is the Gaussian [Eq. 38.5.24](#eq_mdl-dyn-reverse-step). A clock
that runs forward is easier to compute with. In the **reversed clock**
$\bar t=T-t$ the same process is an ordinary SDE with drift
$-\mathbf f+g^2\,\nabla\log p_t$ and noise $g$: the drift changes sign with
the direction of time, and the noise does not care.

The smallest case can be checked by hand. Take OU at stationarity,
$p_t=\mathcal N(0,1)$ for all $t$, with $\theta=1$, $g=\sqrt2$ and score
$-x$. The probability-flow velocity is
$-x-\tfrac12\cdot2\cdot(-x)=0$: the ODE particles do not move, so the cloud
stays $\mathcal N(0,1)$. In the reversed clock the reverse SDE has drift
$-f+g^2s_t=x-2x=-x$ and noise $\sqrt2$, which is the same OU process.
Stationary OU is its own reverse.

With $\tfrac12g^2$ in place of $g^2$ the reverse drift would be
$x-x=0$, and the cloud would spread like Brownian motion instead of staying
put. So the reverse SDE needs the full factor $g^2$, twice the correction of
the ODE. A family of samplers explains the factor.

**Proposition (one family, marginals fixed).** *Let $p_t$ be the marginal
density of the forward SDE, under the hypotheses of the deterministic-twin
proposition and with $\mathbf f$ Lipschitz in $\mathbf x$. For any
$\lambda \ge 0$, the reverse-time SDE with noise amplitude $\lambda g$ and
drift*

$$
\mathbf{b}_\lambda = \mathbf{f} - \tfrac{1 + \lambda^2}{2}\, g^2\, \nabla \log p_t
$$

<p align="right">(38.5.26)</p>

<a id="eq_mdl-dyn-reverse-family" name="eq_mdl-dyn-reverse-family"></a>

*has marginals $p_t$ when started from $p_T$. The choice $\lambda = 1$ is
Anderson's reverse SDE [Eq. 38.5.25](#eq_mdl-dyn-reverse-sde); the choice
$\lambda = 0$ is the probability-flow ODE [Eq. 38.5.22](#eq_mdl-dyn-pf-ode).*

The more noise a sampler injects, the larger its score correction.

**Proof.** Work in the reversed clock $\bar t = T - t$ and let
$q_{\bar t} = p_{T-\bar t}$, the density evolution played in reverse, so that
$\partial_{\bar t} q = -\partial_t p = \nabla \cdot (\mathbf{f} q) - \tfrac12 g^2 \Delta q$,
with $\mathbf f$ and $g$ evaluated at forward time $T-\bar t$. A process
$d\mathbf{Y} = \mathbf{b}'\,d\bar t + \lambda g\, d\mathbf{W}$ in the reversed
clock has its own Fokker--Planck equation
$\partial_{\bar t} q = -\nabla \cdot (q\, \mathbf{b}') + \tfrac{\lambda^2}{2} g^2 \Delta q$.
For the two to agree we need

$$
-\nabla \cdot (q\, \mathbf{b}') = \nabla \cdot (\mathbf{f} q) - \tfrac{1 + \lambda^2}{2} g^2 \Delta q = \nabla \cdot \Big(q \Big[\mathbf{f} - \tfrac{1 + \lambda^2}{2} g^2 \nabla \log q\Big]\Big),
$$

where *both* Laplacians were converted to transport form with
[Eq. 38.5.18](#eq_mdl-dyn-diffusion-as-transport). The equation holds for
$\mathbf{b}' = -\mathbf{f} + \tfrac{1+\lambda^2}{2} g^2 \nabla \log q$. A
drift $\mathbf b'$ in the reversed clock is a drift $-\mathbf b'$ in forward
time, which gives [Eq. 38.5.26](#eq_mdl-dyn-reverse-family). It remains to pass from
equal evolution equations and the equal start $q_0 = p_T$ to equal marginals,
and this is the step that needs uniqueness. For $\lambda = 0$ it is the
argument along characteristics of the deterministic twin. For $\lambda > 0$
it is the uniqueness stated after [Eq. 38.5.7](#eq_mdl-dyn-fokker-planck), which we
did not prove; it applies because $\mathbf b'$ is Lipschitz when $\mathbf f$
and $\mathbf u_t$ are. $\blacksquare$

The proof also explains the factor of two. A reverse process with noise
$\lambda g$ smooths its own density, so its drift must undo two smoothings.
One $\tfrac12 g^2 \nabla \log p_t$ cancels the forward smoothing; that is the
whole correction of the probability-flow ODE, which injects no noise. A
further $\tfrac{\lambda^2}2 g^2 \nabla \log p_t$ compensates the smoothing by
the reverse process's own noise. Anderson's $\lambda = 1$ contains both
halves. The marginals do not determine the drift, though: any other drift
with the same marginals differs from $\mathbf b'$ by a field $\mathbf w$ with
$\nabla\cdot(q\mathbf w)=0$, and Exercise
[Divergence-free velocity fields](#ex_mdl-fokker-planck-probability-flow-divergence-free) builds such
fields.

What is the freedom good for? Noise lets a sampler forget. An error in the
distribution of the state, from a start that is not quite $p_T$ or from an
earlier step, is carried by the ODE all the way to $t=0$: its map is a
bijection and loses nothing. The noise of an SDE washes part of the error
out (Exercise
[Prior mismatch, ODE versus SDE](#ex_mdl-fokker-planck-probability-flow-prior-mismatch) makes both
statements exact). In exchange the score term is larger, and a long noisy
step adds error of its own. Diffusion-model samplers choose $\lambda$ with
this in mind ([Section 17.5](23_chapter_diffusion-models.md#sec_diffusion-samplers)). Whatever the choice, the
sampler needs the same field $\nabla\log p_t$, so one estimate of the score
serves the whole family.

[Figure: Reverse-time trajectories from the same four starting points at…](#fig_mdl-dyn-lambda-family) shows three values of $\lambda$ on the
running mixture. The deterministic paths split toward the two modes near
$\bar t\approx2.2$, that is, near forward time $0.78$, where the marginal
stops being bimodal.

![Reverse-time trajectories from the same four starting points at $t=T$, using the exact score of the running mixture with drift $\mathbf{f} - \tfrac{1+\lambda^2}{2} g^2 \nabla \log p_t$ and noise $\lambda g$. The probability-flow ODE ($\lambda = 0$) is deterministic; $\lambda = 0.5$ and Anderson's reverse SDE ($\lambda = 1$) add noise and a larger score correction. The three histograms at $t=0$, of $20{,}000$ particles each (right), agree with the data density $p_0$.](img/mdl-dyn-lambda-family.svg)

<a id="fig_mdl-dyn-lambda-family" name="fig_mdl-dyn-lambda-family"></a>

#### Reverse-Time Sampling <a id="reverse-time-sampling" name="reverse-time-sampling"></a>

Let us generate data, with the exact score in place of a trained network. For
this one experiment we make the data lopsided. The modes keep their places
and widths, but four fifths of the mass go to the left:
$p_0=0.8\,\mathcal N(-2,0.25)+0.2\,\mathcal N(2,0.25)$. A sampler that starts
from symmetric noise must then get the proportions right as well as the
modes, and that is a test it can fail.

We draw $20{,}000$ points from $\mathcal{N}(0, 1)$, which stands in for $p_T$
at $T = 3$, and integrate Anderson's reverse SDE down to $t = 0$ with
Euler--Maruyama steps in the reversed clock. The cell first measures how far
$p_T$ is from $\mathcal N(0,1)$, then compares the sample with the data: the
mass to the left of the origin, the means and widths of the modes, and the
KS distance to $p_0$ beside that of an exact sample of the same size.

<a id="fokker-planck-reverse-sde" name="fokker-planck-reverse-sde"></a>

```python
uneven = dict(ws=np.array([0.8, 0.2]))  # four fifths of the data on the left
pT = p_t(gs, 3.0, **uneven)
print(f'max|p_T - N(0,1)| at T=3: {np.abs(pT - gauss(gs, 0.0, 1.0)).max():.4f} '
      f'(peak {pT.max():.2f})')
x = rng.standard_normal(n)              # N(0, 1) stands in for p_T
for k in range(steps):                  # reversed clock: t_bar = k dt
    t = T - k * dt                      # forward time
    x += (theta * x + g**2 * score_t(x, t, **uneven)) * dt \
         + g * np.sqrt(dt) * rng.standard_normal(n)
left, right = x[x < 0], x[x >= 0]
print(f'mass on the left: {len(left) / n:.3f} (data 0.800)')
print(f'means {left.mean():+.3f}, {right.mean():+.3f} (data -2, +2)')
print(f'widths {left.std():.3f}, {right.std():.3f} (data 0.5)')
x_ref = sample_p0(n, rng, **uneven)     # an exact sample of the same size
print(f'KS to the exact p_0: sampler {ks_exact(x, 0.0, **uneven):.4f}, '
      f'exact sample {ks_exact(x_ref, 0.0, **uneven):.4f}')
d2l.set_figsize((5.5, 3))
d2l.plt.hist(x, bins=80, density=True, alpha=0.4, color='C1',
             label='reverse-SDE samples')
d2l.plt.plot(gs, p_t(gs, 0.0, **uneven), 'k', lw=1, label='data density $p_0$')
d2l.plt.xlabel('x'); d2l.plt.ylabel('density'); d2l.plt.legend();
```

The sampler recovers the data. Its modes sit within about $0.02$ of $\pm2$,
their widths are close to $0.5$, and four fifths of the particles end on the
left, to within a hundredth. This last number is the one to look at. Half of
the particles started to the right of the origin, and nothing in the sampler
mentions the weights except the score. Where does the score keep them? Not
near $t=0$. There the responsibilities in [Eq. 38.5.12](#eq_mdl-dyn-mixture-score)
are $0$ or $1$ wherever the density is not negligible, and the score is one
of the two springs $-(x\pm2)/0.25$, whatever the weights. This is the
blindness of the score to the weights of distant modes that
[The Score and the Fisher Divergence](34_chapter_mdl-information-theory.md#sec_mdl-fisher-divergence) found. Not at $t=3$ either. There the two
components are almost the same Gaussian, and the responsibility of the left
one is close to its weight, $0.8$, wherever a particle sits. But the two
springs nearly coincide as well: they differ by $2m_t/v_t$, for component
means $\mp m_t$ and variance $v_t$, which is $0.2$ at $t=3$ against $16$ at
$t=0$. Averaging two almost equal springs with the weights $0.8$ and $0.2$
gives a small steady push to the left and decides no particle's mode.

The weights act in between, while the modes separate. The two components are
equally responsible at the point $x^*_t=v_t\ln(0.8/0.2)/(2m_t)$. A particle
to the left of this point more probably came from the left component, and
under the reverse process it will more probably end there. At $t=3$ the
watershed lies at $x^*\approx7$, far to the right of every particle. At
$t=1$ it has come in to $0.85$, so a particle at $x=+0.5$ is still more
likely to end on the left than on the right. At $t=0$ it sits at $0.09$, in
the valley, and by then the valley is empty. At high noise the weights are
everywhere and decide nothing; at low noise they would decide, and no
particle is there.

The start was not quite right, and it hardly mattered. With unequal weights
$p_T$ has not forgotten the data altogether: its mean is
$-1.2\,e^{-3}\approx-0.06$, and the first line shows a gap of up to $0.0145$
to $\mathcal N(0,1)$, against a peak of $0.40$. The noise of the reverse SDE
washes most of this mismatch out: it costs about $0.002$ of the left mode's
mass, less than the binomial noise $0.003$ of the printed fraction. The
probability-flow ODE, which forgets nothing, would lose several times as
much (Exercise [Prior mismatch, ODE versus SDE](#ex_mdl-fokker-planck-probability-flow-prior-mismatch)).

The sampler is not exact, and the KS line gives no more than a hint of it.
Both distances are of the order of the $0.0096$ band. The sampler's is
usually the larger, and it lands above the band in about one run in six,
where an exact sample does so in one run in twenty. A single run of this
size cannot tell such a sampler from an exact one. Besides the start there
is a second source of error, the discretization. Euler--Maruyama has weak
order one
([The Euler--Maruyama Scheme](#sec_mdl-euler-maruyama)), so its output carries a bias
proportional to the step. The bias sits in the widths, but one run cannot
measure it there: the Monte Carlo error of a width estimated from $M$
samples is the width divided by $\sqrt{2M}$, about $0.003$ for the left mode
with its $16{,}000$ samples and $0.006$ for the right mode with $4{,}000$.

The bias can be isolated without sampling. For Gaussian data
$\mathcal N(2,0.25)$, the right mode alone, the marginal is a Gaussian
$\mathcal N(m_t,v_t)$ with score $-(x-m_t)/v_t$, so every reverse step is
affine in $x$, and the mean $m$ and the variance $V$ of the sampler's state
follow an exact recursion. With $\kappa_t=\theta-g^2/v_t$ the slope of the
reverse drift, it reads $m\leftarrow m+\Delta t\,(\kappa_tm+g^2m_t/v_t)$ and
$V\leftarrow(1+\kappa_t\Delta t)^2V+g^2\Delta t$. Started from the exact
$p_T$, the recursion has no error but the discretization. The cell evaluates
it on uniform grids of $300$ to $2{,}400$ steps, and then spends $1{,}500$
steps in two ways: uniformly, and with $1{,}000$ of them on $t\le0.5$.

<a id="mdl-fokker-planck-probability-flow-reverse-time-sampling-1" name="mdl-fokker-planck-probability-flow-reverse-time-sampling-1"></a>

```python
def em_reverse_width(ts, mu=2.0, v0=0.25):
    """Exact output width of reverse Euler--Maruyama on data N(mu, v0),
    stepping down the time grid ts = (0, t_1, ..., T) from T to 0."""
    mu, v0 = np.array([mu]), np.array([v0])
    (m,), (V,) = mixture_params(ts[-1], mu, v0)     # start from the exact p_T
    for t, dt in zip(ts[:0:-1], np.diff(ts)[::-1]):
        (mt,), (vt,) = mixture_params(t, mu, v0)
        kappa = theta - g**2 / vt       # slope of the reverse drift in x
        m, V = (m + dt * (kappa * m + g**2 * mt / vt),
                (1 + kappa * dt)**2 * V + g**2 * dt)
    return np.sqrt(V)

grids = {f'{N} uniform steps': np.linspace(0, T, N + 1)
         for N in (300, 600, 1200, 2400, 1500)}
grids['1500 steps, 1000 on t <= 0.5'] = np.concatenate(
    [np.linspace(0, 0.5, 1001), np.linspace(0.5, T, 501)[1:]])
for name, ts in grids.items():
    print(f'{name:>28}: width excess {em_reverse_width(ts) - 0.5:.4f}')
```

On the first four grids the width excess over $0.5$ is $0.0096$, $0.0047$,
$0.0024$ and $0.0012$: it halves when the step halves, as a first-order bias
must. At $600$ steps, the grid of the sampling run, it is $0.005$. This is
about the excess to expect in the printed widths, and it is the size of their
Monte Carlo errors: one sampling run cannot resolve it, and the recursion
can.

The last two lines ask where the steps should go. Spending $1{,}500$ steps
uniformly removes six tenths of the $600$-step bias. Making the steps ten
times finer on $t\le0.5$ only, also $1{,}500$ steps in all, removes nearly
nine tenths. A tenfold refinement divides the bias from the refined part by
ten, so the drop from $0.0047$ to $0.0006$ says that almost all of the
output's bias comes from the steps on $t\le0.5$, the last sixth of the
reverse run.

Two things combine. The reverse drift is steepest there, with slope
$\theta-g^2/v_0=1-8=-7$ at $t=0$ against $-1$ near $t=T$, so each step errs
more. And an error made early in the reverse run is contracted by every
later step, through the factor $(1+\kappa_t\Delta t)^2<1$ of the recursion,
while an error made in the last steps reaches the output as it is. For
narrower data the slope $\theta-g^2/v_0$ grows without bound, and the step
then meets the stability limit of [Stiffness and Implicit Methods](#sec_mdl-stiffness-implicit); here
we are far from it. Exercise
[Placing the steps](#ex_mdl-fokker-planck-probability-flow-step-placement) measures both
effects and looks for the best placement.

All of this rested on a score we could write down. The data were a
two-component mixture, and the only errors left were Euler--Maruyama's bias
and the small gap between $p_T$ and $\mathcal N(0,1)$. Real data offer no
such formula, and computing $p_t$ from the Fokker--Planck equation is out of
the question: a grid with $100$ cells per axis has $100^d$ unknowns, and $d$
counts pixels. The score has to be learned
([Section 38.6](#sec_mdl-score-matching-diffusion-flow)). For images we have samples
of $p_0$ and nothing else.

### Summary <a id="summary-5" name="summary-5"></a>

The density of an SDE $d\mathbf X=\mathbf f\,dt+g\,d\mathbf W$ obeys the
Fokker--Planck equation $\partial_tp=-\nabla\cdot(\mathbf fp)+\tfrac12g^2\Delta p$:
the drift transports the density and the noise smooths it. Because
$\nabla p=p\nabla\log p$, the smoothing is itself transport, with velocity
$-\tfrac12g^2\nabla\log p$, so the same density is moved by an ordinary
differential equation, the probability-flow ODE
$\dot{\mathbf x}=\mathbf f-\tfrac12g^2\nabla\log p_t$. This ODE has the SDE's
marginals at every time, smooth trajectories that never cross, and a
likelihood. The same densities can be visited in reverse order, by a family
of processes with noise $\lambda g$ and drift
$\mathbf f-\tfrac{1+\lambda^2}2g^2\nabla\log p_t$. One half of the score
correction undoes the forward smoothing and the rest compensates the
sampler's own noise, which is why Anderson's reverse SDE ($\lambda=1$) carries
twice the correction of the ODE ($\lambda=0$). We proved this for the
marginals, given uniqueness for the Fokker--Planck equation; Anderson's
theorem for the whole process is cited. Driven by the exact score, the
reverse SDE turned symmetric noise into a mixture with weights $0.8$ and
$0.2$, modes and proportions alike; the proportions are decided at
intermediate noise, while the modes separate. In all of these samplers the
only unknown is the score $\nabla\log p_t$.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_mdl-fokker-planck-probability-flow-laplacian-averaging" name="ex_mdl-fokker-planck-probability-flow-laplacian-averaging"></a>**Laplacian as averaging.** Averaging a smooth $\psi$ over the sphere of
   radius $r$ centered at $\mathbf{x}$ gives
   $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$, as
   stated in [Divergence, Laplacian, and Integration by Parts](#sec_mdl-dyn-vector-calculus).
    1. Let $\mathbf{e}$ be uniformly distributed on the unit sphere of
       $\mathbb{R}^d$. Show by symmetry that $\mathbb{E}[e_i] = 0$,
       $\mathbb{E}[e_i e_j] = \delta_{ij}/d$ and
       $\mathbb{E}[e_i e_j e_k] = 0$. Use these moments in a Taylor
       expansion of $\psi(\mathbf{x} + r\mathbf{e})$ to prove the averaging
       formula. Why does no $r^3$ term appear?
    1. In one dimension the sphere is the pair of points $x \pm \delta$.
       Show that one forward-Euler step of the heat equation
       $\partial_t p = D\,\partial_{xx} p$, with $\partial_{xx} p$ replaced
       by the centered difference $(p_{i+1} - 2p_i + p_{i-1})/\delta^2$,
       sets each new $p_i$ to a weighted combination of $p_{i-1}$, $p_i$
       and $p_{i+1}$ whose weights sum to one. Find the largest step
       $\Delta t$ for which all three weights are nonnegative. Why can the
       iteration then never create a new maximum?

1. <a id="ex_mdl-fokker-planck-probability-flow-moments-weak-form" name="ex_mdl-fokker-planck-probability-flow-moments-weak-form"></a>**Moments from the weak form.** The evolution law
   [Eq. 38.5.6](#eq_mdl-dyn-expectation-evolution) was derived for test functions
   that vanish outside a bounded set. Assume that it also holds for
   polynomial $\phi$, which the Gaussian tails of this section's densities
   justify.
    1. For the one-dimensional OU process, insert $\phi(x) = x$ and
       $\phi(x) = x^2$ and derive ODEs for the mean $m(t)$ and the variance
       $v(t)$ of $X_t$. Show that they are the moment ODEs
       [Eq. 38.5.9](#eq_mdl-dyn-moment-odes) for every initial law $p_0$, Gaussian
       or not. Check this against `mixture_params` by computing the mean and
       the variance of the two-mode mixture at time $t$.
    1. For the linear SDE $d\mathbf{X} = \mathbf A\mathbf{X}\,dt + g\,d\mathbf{W}$
       in $\mathbb{R}^d$ with a constant matrix $\mathbf A$, use
       $\phi(\mathbf{x}) = x_i$ and $\phi(\mathbf{x}) = x_i x_j$ to show that
       the mean and the covariance satisfy
       $\dot{\mathbf{m}} = \mathbf A\mathbf{m}$ and
       $\dot{\boldsymbol\Sigma} = \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^\top + g^2 \mathbf I$.
       Which matrix equation must a stationary covariance solve?

1. <a id="ex_mdl-fokker-planck-probability-flow-stationary-density" name="ex_mdl-fokker-planck-probability-flow-stationary-density"></a>**Stationary density from zero current.**
    1. Set $\partial_t p = 0$ in the OU Fokker--Planck equation,
       $0 = \theta\,\partial_x(x p) + \tfrac12 g^2 \partial_{xx} p$.
       Integrate once in $x$ and argue from decay at infinity that the
       constant of integration, which is minus the probability current
       [Eq. 38.5.20](#eq_mdl-dyn-probability-current), vanishes. Solve the
       resulting first-order ODE and show that
       $p_\infty = \mathcal{N}(0, g^2/(2\theta))$ without assuming a
       Gaussian form.
    1. Repeat the argument for a general drift $f(x)$ with constant $g$, and
       express $p_\infty$ through a potential $U$ with $f = -U'$. Conversely,
       given a density $p \propto e^{-E(x)}$, find the drift that makes $p$
       stationary and write it through the score of $p$.
    1. Apply the result to the double-well drift $f(x) = x - x^3$ with
       $g = \sqrt{2}$ and find the modes of $p_\infty$. What goes wrong for
       the unstable drift $f(x) = \theta x$ with $\theta > 0$?

1. <a id="ex_mdl-fokker-planck-probability-flow-mode-merging" name="ex_mdl-fokker-planck-probability-flow-mode-merging"></a>**Mode merging.** Consider the symmetric two-component mixture with the
   score [Eq. 38.5.13](#eq_mdl-dyn-tanh-score).
    1. Derive [Eq. 38.5.13](#eq_mdl-dyn-tanh-score) from the responsibility
       formula [Eq. 38.5.12](#eq_mdl-dyn-mixture-score).
    1. Show that the score has three zeros when $\mu^2 > v_0$ and only the
       zero $x = 0$ when $\mu^2 \le v_0$. Classify each zero as a local
       maximum or a local minimum of the density. (Hint: the slope at $0$ is
       $(\mu^2-v_0)/v_0^2$.)
    1. Under the OU process the mixture stays symmetric, with component
       means $\pm\mu e^{-\theta t}$ and the component variance computed by
       `mixture_params`. Find the time $t^*$ at which $p_t$ stops being
       bimodal for the section's parameters, $\mu = 2$, $v_0 = 0.25$,
       $\theta = 1$ and $g = \sqrt{2}$.
    1. What does the change at $t^*$ mean for a reverse-time sampler that
       starts from noise? (Biroli et al. (2024)
       analyze the high-dimensional counterpart of this symmetry breaking
       and call it speciation.)

1. <a id="ex_mdl-fokker-planck-probability-flow-state-dependent-noise" name="ex_mdl-fokker-planck-probability-flow-state-dependent-noise"></a>[code] **State-dependent noise.** ● For an SDE
   $d\mathbf X=\mathbf f\,dt+\mathbf G(\mathbf X,t)\,d\mathbf W$ with a
   matrix noise, write $\mathbf a=\mathbf G\mathbf G^\top$. Itô's correction
   is then $\tfrac12\sum_{ij}a_{ij}\,\partial_i\partial_j\phi$, and two
   integrations by parts,
   $\int p\,a_{ij}\,\partial_i\partial_j\phi=\int\phi\,\partial_i\partial_j(a_{ij}p)$,
   give $\partial_tp=-\nabla\cdot\mathbf j$ with the current

   $$
   j_i=f_i\,p-\tfrac12\sum_k\partial_k(a_{ik}\,p)
   $$

   and, dividing by $p$, the probability-flow velocity

   $$
   \mathbf u=\mathbf f-\tfrac12\,\mathbf a\,\nabla\log p-\tfrac12\,\nabla\cdot\mathbf a,
   \qquad(\nabla\cdot\mathbf a)_i=\sum_k\partial_ka_{ik}.
   $$

   A constant matrix only replaces $g^2$ by $\mathbf a$ in the score term;
   a state-dependent $\mathbf a$ adds the last term. Now let
   $dX = g(X)\,dW$ with no drift and a smooth positive $g$, on the circle
   $[0, 1)$ with periodic boundaries.
    1. Specialize the matrix current and the general velocity above
       to this SDE. Show
       that a stationary density has constant current, that periodicity
       forces the constant to vanish, and find $p_\infty$.
    1. Replacing the constant $g^2$ of [Eq. 38.5.7](#eq_mdl-dyn-fokker-planck) by
       $g(x)^2$ gives the PDE $\partial_t p = \tfrac12 g(x)^2\,\partial_{xx} p$.
       Which stationary density does this PDE predict?
    1. Simulate $50{,}000$ particles started from the uniform distribution
       with Euler--Maruyama, $g(x) = 1 + \tfrac12 \sin(2\pi x)$ and
       $\Delta t = 10^{-3}$ up to $t = 2$, wrapping positions modulo $1$.
       Compare the histogram with both predictions. Where do the particles
       accumulate, and why?

1. <a id="ex_mdl-fokker-planck-probability-flow-grid" name="ex_mdl-fokker-planck-probability-flow-grid"></a>[code] **Fokker--Planck on a grid.** ● Divide $[-6, 6]$ into $N$ cells
   of width $\delta = 12/N$ with centers $x_i$, and let $p_i(t)$
   approximate the density in cell $i$. A conservative discretization of
   the OU equation assigns to each interior face $x_{i+1/2}$ the current

   $$j_{i+1/2} = f(x_{i+1/2})\,\frac{p_i + p_{i+1}}{2} - \frac{g^2}{2}\,\frac{p_{i+1} - p_i}{\delta},$$

   sets the current through the two outer faces to zero, and evolves
   $\dot{p}_i = -(j_{i+1/2} - j_{i-1/2})/\delta$. This is a linear system
   $\dot{\mathbf{p}} = \mathbf F\mathbf{p}$.
    1. Show that $\sum_i p_i\,\delta$ is conserved for every $\mathbf{p}$,
       the discrete counterpart of the divergence theorem
       [Eq. 38.5.3](#eq_mdl-dyn-divergence-theorem), and say which boundary condition of
       [The Continuity Equation and the Probability-Flow ODE](#sec_mdl-continuity-equation) the zero outer currents
       impose.
    1. Build $\mathbf F$ for $\theta = 1$, $g = \sqrt{2}$ and
       $\delta = 0.05$. Start from the two-mode mixture `p_t(x, 0.0)` on the
       cell centers and integrate to $t = 0.5$ with forward Euler at step
       $\Delta t = 10^{-3}$ and with backward Euler at step $\Delta t = 10^{-2}$ (one
       `np.linalg.solve` per step). Compare both results with
       `p_t(x, 0.5)`.
    1. Increase the forward-Euler step from $10^{-3}$ and find the largest
       step that stays stable on a run to $t = 5$, long enough for an
       unstable mode seeded by rounding error to grow. Relate this step to
       the most negative eigenvalue $-\nu$ of $\mathbf F$ through the bound
       $\Delta t < 2/\nu$ of [Stiffness and Implicit Methods](#sec_mdl-stiffness-implicit). How does the
       limit change when $\delta$ is halved? Compare it with the condition
       of Exercise [Laplacian as averaging](#ex_mdl-fokker-planck-probability-flow-laplacian-averaging)b.
    1. A grid with $100$ cells per axis in $d$ dimensions has $100^d$
       unknowns. Evaluate this count for $d = 2$ and for $d = 784$, the
       pixel count of a $28 \times 28$ image. What does it imply for how
       diffusion models use the Fokker--Planck equation?

   *Adapted from Sarkka & Solin (2019), Exercise 5.3.*

1. <a id="ex_mdl-fokker-planck-probability-flow-divergence-free" name="ex_mdl-fokker-planck-probability-flow-divergence-free"></a>**Divergence-free velocity fields.** ● Let $\mathbf R$ be a constant
   antisymmetric $d \times d$ matrix.
    1. Show that $\nabla \cdot (p\,\mathbf R\nabla \log p) = 0$ for every
       smooth positive density $p$. Conclude that for every
       $\beta \in \mathbb{R}$ the ODE
       $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) + \beta \mathbf R \nabla \log p_t(\mathbf{x})$,
       with $\mathbf{u}_t$ from [Eq. 38.5.19](#eq_mdl-dyn-pf-velocity), has the
       same marginals as the probability-flow ODE.
    1. Take the two-dimensional OU process at stationarity,
       $p_t = \mathcal{N}(\mathbf{0}, \frac{g^2}{2\theta} \mathbf I)$ for
       all $t$, and $\mathbf R = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$.
       Show that the probability-flow velocity vanishes, and describe the
       trajectories of the modified ODE.
    1. Now put the rotation into the SDE itself:
       $d\mathbf{X} = (-\theta \mathbf I + \beta \mathbf R)\mathbf{X}\,dt + g\,d\mathbf{W}$
       in $\mathbb{R}^2$. Use the covariance equation of Exercise
       [Moments from the weak form](#ex_mdl-fokker-planck-probability-flow-moments-weak-form)b to
       show that $\frac{g^2}{2\theta} \mathbf I$ is a stationary covariance
       for every $\beta$, so that the SDE has the same stationary density as
       in (b). Compute its stationary current, the current
       [Eq. 38.5.20](#eq_mdl-dyn-probability-current) of this SDE. Why does the argument of
       Exercise [Stationary density from zero current](#ex_mdl-fokker-planck-probability-flow-stationary-density)a,
       which forces a stationary current to vanish, fail in two dimensions?
    1. Suppose that $\mathbf{f} = -\nabla U$, so that $\mathbf{u}_t$ is a
       gradient field. Among all velocity fields $\mathbf{w}$ whose
       continuity equation [Eq. 38.5.15](#eq_mdl-dyn-continuity) is solved by
       $p_t$, show that $\mathbf{u}_t$ has the smallest kinetic energy
       $\mathbb{E}_{p_t}\|\mathbf{w}\|^2$. The Benamou--Brenier formulation
       (Benamou & Brenier, 2000) minimizes the same energy over the path
       $p_t$ as well.

1. <a id="ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step" name="ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step"></a>**Exact Gaussian reverse step.** ● Let $p_t = \mathcal{N}(m_t, v_t)$ be a
   Gaussian OU marginal. Over a step $\tau$, the exact forward transition is
   $X_{t+\tau} \mid X_t = x \sim \mathcal{N}(\alpha_\tau x, \sigma_\tau^2)$
   with $\alpha_\tau = e^{-\theta\tau}$ and
   $\sigma_\tau^2 = \frac{g^2}{2\theta}(1 - e^{-2\theta\tau})$, by the
   kernel [Eq. 38.5.1](#eq_mdl-dyn-ou-marginal).
    1. Use Gaussian conditioning to show that

       $$X_t \mid X_{t+\tau} = y \;\sim\; \mathcal{N}\!\left(\frac{\sigma_\tau^2\, m_t + \alpha_\tau v_t\, y}{v_{t+\tau}},\; \frac{\sigma_\tau^2\, v_t}{v_{t+\tau}}\right).$$

       Here $v_{t+\tau} = \alpha_\tau^2 v_t + \sigma_\tau^2$ is the marginal
       variance at time $t + \tau$.
    1. Expand the mean and the variance to first order in $\tau$, and
       recover the reverse step [Eq. 38.5.24](#eq_mdl-dyn-reverse-step), including
       the full factor $g^2$ in front of the score.

1. <a id="ex_mdl-fokker-planck-probability-flow-step-placement" name="ex_mdl-fokker-planck-probability-flow-step-placement"></a>[code] **Placing the steps.** ● The function `em_reverse_width` returns
   the exact output width of reverse Euler--Maruyama on the data
   $\mathcal N(2, 0.25)$ for any time grid. The text compared two grids of
   $1{,}500$ steps.
    1. Start from the uniform grid of $600$ steps and make the steps ten
       times finer on $t \le c$ only, for
       $c \in \{0.1, 0.25, 0.5, 1, 2\}$. Record the number of steps and
       the width excess. A tenfold refinement divides the bias from the
       refined part by ten. Use this to compute the share of the $600$-step
       bias that comes from the steps on $t \le c$. How many extra steps
       on $t \le 0.1$ do the work of the $900$ extra uniform steps of the
       text? The text names two reasons why these steps dominate. Measure
       each on the uniform grid: for the single step that leaves
       $t \in \{0.1, 0.5, 3\}$, compute the error in $V$ that it commits
       when it starts from the exact $v_t$, and the factor by which the
       later steps multiply this error before $t = 0$.
    1. With a budget of $N = 1{,}500$ steps, try the grids
       $t_i = T\,(i/N)^\rho$ for $\rho \in \{1, 1.5, 2, 3, 4, 6\}$. Which
       $\rho$ gives the smallest excess? Why does a large $\rho$ do worse
       again?
    1. Is the bias on the squared grid, $\rho = 2$, still of first order in
       $1/N$? Check with $N = 750$, $1{,}500$ and $3{,}000$. What has the
       grid changed, the order or the constant?
    1. Repeat (b) for narrower data, $v_0 = 0.01$, where the slope of the
       reverse drift at $t = 0$ is $1 - 2/0.01 = -199$, and compare each
       excess with the target width $0.1$. How does the best $\rho$ move?
       What does this suggest for data whose variance is small in some
       directions? ([Section 17.5](23_chapter_diffusion-models.md#sec_diffusion-samplers) crowds the steps of
       image samplers toward low noise with a power-law grid in the noise
       level.)

1. <a id="ex_mdl-fokker-planck-probability-flow-prior-mismatch" name="ex_mdl-fokker-planck-probability-flow-prior-mismatch"></a>[extended] **Prior mismatch, ODE versus SDE.** ●● Samplers start from
   the reference $q_T = \mathcal{N}(0, 1)$ instead of the exact $p_T$.
   This project compares how the reverse SDE and the reverse
   probability-flow ODE carry that mismatch to $t = 0$. Use the unequal
   weights $w=(0.8, 0.2)$ of the reverse sampler in
   [Time Reversal](#sec_mdl-time-reversal), which make $p_T$ differ visibly from
   $q_T$ for small $T$: pass `**uneven` to `p_t`, `score_t`, `mixture_cdf`
   and `sample_p0`, and
   `score=lambda x, t: score_t(x, t, **uneven)` to `pf_velocity`.
    1. Run Anderson's reverse SDE as in the text and the reverse-time
       probability-flow ODE with Heun steps, both from $q_T$, for
       $T \in \{0.25, 0.5, 1, 2, 3\}$ with step $\Delta t = 0.005$. Record
       the fraction of samples with $x < 0$, whose target is $0.8$. The
       SDE at $T = 3$ is the run of the text.
    1. Anderson's theorem holds for the whole process: started at
       $X_T = y$, the reverse SDE produces $X_0 \sim p(x_0 \mid x_T = y)$.
       Use this to predict the SDE's left-mode mass as an expectation over
       $y \sim q_T$ of a responsibility of $p_T$
       ([Eq. 38.5.12](#eq_mdl-dyn-mixture-score)). For the ODE, use that its map
       from $x_T$ to $x_0$ is increasing and carries $p_T$ to $p_0$, and
       predict the left-mode mass from the standard normal CDF and the CDFs
       of $p_T$ and $p_0$. Evaluate both predictions by quadrature and
       compare them with the measurements.
    1. Let $q_0$ be the law of a sampler's output. Use the data-processing
       inequality of [Total Variation, Pinsker's Inequality, and Data Processing](34_chapter_mdl-information-theory.md#sec_mdl-tv-pinsker) to prove that the ODE
       output satisfies $D_{\textrm{KL}}(q_0 \| p_0) = D_{\textrm{KL}}(q_T \| p_T)$,
       while the SDE output satisfies
       $D_{\textrm{KL}}(q_0 \| p_0) \le D_{\textrm{KL}}(q_T \| p_T)$.
    1. Compute $D_{\textrm{KL}}(q_T \| p_T)$ and the SDE's
       $D_{\textrm{KL}}(q_0 \| p_0)$ by quadrature for each $T$. The
       posterior $p(x_0 \mid x_T = y)$ is a two-component Gaussian mixture
       whose components follow from Exercise
       [Exact Gaussian reverse step](#ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step)a,
       so $q_0$ is a one-dimensional integral over $y$. By what factor does
       the SDE shrink the mismatch at $T = 1$?
    1. Repeat the measurement of (a) at $T = 1$ for the samplers of the
       family [Eq. 38.5.26](#eq_mdl-dyn-reverse-family) with
       $\lambda \in \{0, 0.5, 1, 2\}$. Which sampler would you use when the
       forward horizon $T$ must be short? What limits how large $\lambda$
       can be at a fixed step size?

[Discussions](https://d2l.discourse.group/t/36839)

## Score Matching and Diffusion Models <a id="sec_mdl-score-matching-diffusion-flow" name="sec_mdl-score-matching-diffusion-flow"></a>

We know how to turn Gaussian noise into data: integrate the reverse-time SDE
or the probability-flow ODE. Both ask for one thing in return, the score
$\nabla\log p_t$ of the noised data at every point they visit. For the
two-mode mixture of the previous section a formula supplied it. Images come
with samples and no formula. Here the samples are 4,096 draws from that
mixture, standing in for a training set of images. We have to learn a field
that we cannot evaluate at even a single point.

Fitting a density by maximum likelihood and differentiating it does not help,
because a flexible density, the exponential of a network's output, needs a
normalizing constant, an integral over all of space. Aapo Hyvärinen observed
in 2005 that the score needs no normalizer, and that an integration by parts
removes the unknown data score from the objective (Hyvarinen, 2005).
Pascal Vincent noticed something simpler still (Vincent, 2011). The
score of noised data is the average, over the clean points that could have
produced a noisy point, of the direction back to the clean point. That
direction is known for every training pair, so ordinary least squares learns
the score from samples alone.

Diffusion models are trained this way: their standard loss, "predict the
noise you added", is this regression with a particular weighting. Their two
best-known samplers, DDPM and DDIM, bring no new equations either: each
discretizes one we already have. A one-dimensional Gaussian turns each claim
into a number we can check by hand before the mixture tests it.

No network is trained in this section. We learn the score at one noise level
by least squares, with a model small enough to be solved exactly. The
samplers are then analyzed on the exact score of the mixture, so that each
error we measure is the sampler's own: first at a single noise level, which
turns out not to be enough, then at all levels at once. Once, near the end,
a sampler runs on scores fitted by least squares at every level. Networks
and their errors are the business of [Chapter 17](23_chapter_diffusion-models.md#chap_diffusion), which builds
on three results from here: Vincent's theorem, the identification of DDPM
with the variance-preserving SDE of [Section 38.4](#sec_mdl-sdes), and that of DDIM
with Euler's method. The proof of Hyvärinen's identity and the subsection on
guidance can be skipped on a first reading.

<a id="score-matching-diffusion-flow-imports" name="score-matching-diffusion-flow-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Learning the Score <a id="sec_mdl-score-matching" name="sec_mdl-score-matching"></a>

We want a vector field $\mathbf{s}_{\boldsymbol{\theta}}$, in practice a
network with $d$ inputs and $d$ outputs, that approximates the score of the
data, and we can only draw samples. The first task is an objective that
compares the model with the true field and that we can evaluate from
samples.

#### A Normalizer-Free Objective <a id="a-normalizer-free-objective" name="a-normalizer-free-objective"></a>

A neural network defines a density most flexibly through an energy: an
*energy-based model* is
$p_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}/Z_{\boldsymbol{\theta}}$
with a network $E_{\boldsymbol{\theta}}$ and the normalizer
$Z_{\boldsymbol{\theta}} = \int e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\, d\mathbf{x}$
(LeCun et al., 2006). Maximum likelihood needs
$\nabla_{\boldsymbol{\theta}} \log Z_{\boldsymbol{\theta}}$, a
$d$-dimensional integral that changes with every update of
$\boldsymbol{\theta}$. The score in $\mathbf{x}$ does not see it:
$Z_{\boldsymbol{\theta}}$ is a constant in $\mathbf{x}$, so
$\nabla_{\mathbf{x}} \log p_{\boldsymbol{\theta}} = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}$.

So we compare fields instead of densities. With $\nabla\log p$ the score of
the data, the **explicit score-matching** objective is the mean squared distance
between the two fields, weighted by where the data are:

$$
J_{\mathrm{ESM}}(\boldsymbol{\theta})
= \tfrac{1}{2}\, \mathbb{E}_{\mathbf{x} \sim p}
\left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla \log p(\mathbf{x}) \right\|^2 \right].
$$

<p align="right">(38.6.1)</p>

<a id="eq_mdl-esm-objective" name="eq_mdl-esm-objective"></a>

It is zero exactly when the model field equals the data score wherever the
data have mass. When $\mathbf{s}_{\boldsymbol{\theta}}$ is the score of a
density $q$, this is the Fisher divergence of
[The Score and the Fisher Divergence](34_chapter_mdl-information-theory.md#sec_mdl-fisher-divergence), which also discusses what such a
divergence can and cannot see. Here $\mathbf{s}_{\boldsymbol{\theta}}$ may
be any vector field, because a network with $d$ outputs need not be the
gradient of anything. The objective has removed the normalizer, but it still
contains $\nabla \log p$, the one field we do not know. Hyvärinen's
integration by parts removes it.

**Proposition (Hyvärinen's identity).** *Let $p$ be a smooth positive density
and $\mathbf{s}_{\boldsymbol{\theta}}$ a smooth vector field, with
$p(\mathbf{x})\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \to \mathbf{0}$
as $\|\mathbf{x}\| \to \infty$ and all the expectations below finite. Then*

$$
J_{\mathrm{ESM}}(\boldsymbol{\theta})
= \mathbb{E}_{\mathbf{x} \sim p}
\left[\, \tfrac{1}{2} \| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \|^2
+ \nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \right] + C,
$$

<p align="right">(38.6.2)</p>

<a id="eq_mdl-hyvarinen" name="eq_mdl-hyvarinen"></a>

*where $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \sum_i \partial s_i / \partial x_i$
is the divergence and $C = \tfrac12\mathbb{E}_p\|\nabla\log p\|^2$ does not
depend on $\boldsymbol{\theta}$.*

**Proof.** Expand the square in [Eq. 38.6.1](#eq_mdl-esm-objective). The term
$\tfrac12 \mathbb{E}\|\nabla \log p\|^2$ is the constant $C$, the term
$\tfrac12 \mathbb{E}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ appears unchanged
in [Eq. 38.6.2](#eq_mdl-hyvarinen), and it remains to transform the cross term. In
one dimension,

$$
-\mathbb{E}_{x \sim p}\left[ s_{\boldsymbol{\theta}}(x)\, (\log p)'(x) \right]
= -\int s_{\boldsymbol{\theta}}(x)\, \frac{p'(x)}{p(x)}\, p(x)\, dx
= -\int s_{\boldsymbol{\theta}}(x)\, p'(x)\, dx,
$$

and integrating by parts with the boundary term
$\left[ s_{\boldsymbol{\theta}} \, p \right]_{-\infty}^{\infty} = 0$ leaves
$+\int s_{\boldsymbol{\theta}}'(x)\, p(x)\, dx = \mathbb{E}_p[s_{\boldsymbol{\theta}}']$.
This is Stein's identity
$\mathbb{E}_p[s_{\boldsymbol{\theta}}' + s_{\boldsymbol{\theta}}\, (\log p)'] = 0$
of [Stein's Identity](34_chapter_mdl-information-theory.md#sec_mdl-stein-discrepancy): the derivative has moved from the
unknown density onto the model. In $d$ dimensions, apply the same step to each
coordinate $i$, with $s_i$ in place of $s_{\boldsymbol{\theta}}$ and
$\partial_i p$ in place of $p'$, integrating over $x_i$ first; Fubini's
theorem allows this under the stated integrability. Summed over $i$, the
cross term becomes
$\mathbb{E}_p[\sum_i \partial_i s_i] = \mathbb{E}_p[\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}]$.
$\blacksquare$

Every term on the right of [Eq. 38.6.2](#eq_mdl-hyvarinen) is an expectation under
$p$ of something we can evaluate for a given model, so a sample average
estimates it, with no $Z_{\boldsymbol{\theta}}$ and no $\nabla \log p$. The
right-hand side is called **implicit score matching**.

A Gaussian shows that the identity works. Let the data be
$x \sim \mathcal{N}(0, v)$, whose score is $-x/v$, and take the
one-parameter model $s_w(x) = -x/w$. Then
$\tfrac12 s_w^2 + s_w' = x^2/(2w^2) - 1/w$, so the implicit objective is
$J(w) = v/(2w^2) - 1/w$. Its derivative $-v/w^3 + 1/w^2$ vanishes at $w = v$:
the objective never saw the data score and still returns the variance. The
constant agrees as well. At the minimum $J(v) = -1/(2v)$, and
$C = \tfrac12\mathbb{E}[x^2/v^2] = 1/(2v)$, so the explicit objective is
$J(v) + C = 0$ there, as it must be when the model matches the data.

In practice the expectation is a sample average. Let us replace $v$ in
$J$ by the mean of $x^2$ over 10,000 draws from $\mathcal{N}(0, 2)$ and
minimize over a grid of $w$. The minimizer is then that sample mean, whose
standard error is $v\sqrt{2/10^4} \approx 0.03$, so we should see $2$ give
or take a few hundredths.

<a id="mdl-score-matching-diffusion-flow-a-normalizer-free-objective" name="mdl-score-matching-diffusion-flow-a-normalizer-free-objective"></a>

```python
rng = np.random.default_rng()
v = 2.0
x = rng.normal(0.0, np.sqrt(v), 10000)        # data x ~ N(0, v)
w = np.linspace(0.5, 4.0, 701)                # model s_w(x) = -x / w
J_ism = (x**2).mean() / (2 * w**2) - 1 / w    # E[s_w^2 / 2 + s_w']
print(f'implicit score matching picks w = {w[J_ism.argmin()]:.2f}  (v = {v})')
```

We do. The two terms of [Eq. 38.6.2](#eq_mdl-hyvarinen) pull against each
other, and the Gaussian shows how. The divergence term $-1/w$ rewards a
field that points inward at the samples, a sink where the data are, and
rewards it more the steeper the sink. The squared norm $x^2/(2w^2)$ stops the
field from growing without bound. The balance sits at the true variance.

Implicit score matching has two limits. The proof needs the boundary term to
vanish. For data on a bounded interval it does not, and the implicit
objective then picks the wrong field. The second
limit is cost. The divergence is the trace of the Jacobian,
$\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}\, (\partial \mathbf{s}_{\boldsymbol{\theta}} / \partial \mathbf{x})$.
Computing it exactly takes one reverse-mode pass per row of the Jacobian, $d$
passes in all, and $d$ is in the millions for images. Hutchinson's estimator
([Continuous Normalizing Flows](#sec_mdl-continuous-normalizing-flows)) replaces the trace by one
vector-Jacobian product per random direction, but it adds variance.
Denoising score matching avoids the trace altogether.

#### Denoising Score Matching <a id="sec_mdl-denoising-score-matching" name="sec_mdl-denoising-score-matching"></a>

We want an objective without the trace, and we want the score where a sampler
will need it, which includes points near but not on the data. Matching the
score of *noised* data meets both requirements. Perturb each sample with
Gaussian noise of scale $\sigma$:

$$
\begin{aligned}
\tilde{\mathbf{x}} &= \mathbf{x} + \sigma \boldsymbol{\epsilon}, \qquad
\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), \\
p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) &= \mathcal{N}(\tilde{\mathbf{x}};\, \mathbf{x},\, \sigma^2 \mathbf{I}).
\end{aligned}
$$

The noised marginal
$p_\sigma(\tilde{\mathbf{x}}) = \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}$
is the data density blurred by a Gaussian, and it approaches $p$ as $\sigma$
shrinks. Its score is as unknown as the data score. The score of the
*conditional*, however, follows from the logarithm of a Gaussian density:

$$
\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})
= \frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2}
= -\frac{\boldsymbol{\epsilon}}{\sigma}.
$$

<p align="right">(38.6.3)</p>

<a id="eq_mdl-dsm-target" name="eq_mdl-dsm-target"></a>

This vector points from the noisy observation back to the clean sample that
produced it, and we know it for every pair we generate. **Denoising score
matching** (DSM) uses it as a regression target:

$$
\begin{aligned}
J_{\mathrm{DSM}}(\boldsymbol{\theta})
&= \tfrac12\,\mathbb{E}_{\mathbf{x} \sim p,\ \tilde{\mathbf{x}} \sim p_\sigma(\cdot \mid \mathbf{x})} \\
&\quad \left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})
- \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \right\|^2 \right].
\end{aligned}
$$

<p align="right">(38.6.4)</p>

<a id="eq_mdl-dsm-loss" name="eq_mdl-dsm-loss"></a>

The loss asks the network to predict, from the noisy point alone, the
direction back to a clean point that it cannot see. The target depends on the
clean point, while the score we want depends only on the noisy one. Least
squares connects the two, because it fits the target's conditional mean. The
following lemma states that fact. It is elementary, and this section and the
next both rest on it; the next applies it to a velocity.

**Lemma (regression to the conditional mean).** *Let $(X, Y)$ be jointly
distributed with $\mathbb{E}\|Y\|^2 < \infty$, and let
$\mathbf{m}(X) = \mathbb{E}[Y \mid X]$. Then for every measurable
$\mathbf{v}$ with $\mathbb{E}\|\mathbf{v}(X)\|^2 < \infty$,*

$$
\mathbb{E} \left\| \mathbf{v}(X) - Y \right\|^2
= \mathbb{E} \left\| \mathbf{v}(X) - \mathbf{m}(X) \right\|^2
+ \mathbb{E} \left\| Y - \mathbf{m}(X) \right\|^2.
$$

<p align="right">(38.6.5)</p>

<a id="eq_mdl-regression-lemma" name="eq_mdl-regression-lemma"></a>

*The second term does not involve $\mathbf{v}$: minimizing a least-squares
loss against the noisy target $Y$ is the same problem as minimizing it
against the conditional mean $\mathbf{m}(X)$, up to an additive constant.*

**Proof.** Insert $\pm\mathbf{m}(X)$ and expand. The cross term is
$2\, \mathbb{E}\left[ (\mathbf{v}(X) - \mathbf{m}(X))^\top (\mathbf{m}(X) - Y) \right]$.
By the tower rule $\mathbb{E}[Z] = \mathbb{E}[\mathbb{E}[Z \mid X]]$
([Section 36.2](33_chapter_mdl-probability-statistics.md#sec_mdl-joint-distributions)) we may first average over $Y$ with $X$
fixed, and $\mathbb{E}[\mathbf{m}(X) - Y \mid X] = \mathbf{0}$ makes the cross
term vanish. $\blacksquare$

**Proposition (Vincent's theorem).** *Let the noising kernel
$p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ be differentiable in
$\tilde{\mathbf{x}}$, with gradient and integral over $\mathbf{x}$
interchangeable (both hold for the Gaussian kernel), and let the DSM target
and $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})$ have finite second
moments. Then*

$$
J_{\mathrm{DSM}}(\boldsymbol{\theta})
= \tfrac12\,\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}
\left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) \right\|^2 \right] + C,
$$

*with $C$ independent of $\boldsymbol{\theta}$. The right-hand side is the
explicit objective [Eq. 38.6.1](#eq_mdl-esm-objective) for $p_\sigma$, so denoising
and explicit score matching on the noised data have the same minimizers and
the same gradients.*

**Proof.** Apply the lemma with $X = \tilde{\mathbf{x}}$ and
$Y = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$.
It remains to identify the conditional mean of $Y$, and the identification
is the content of the theorem: *the marginal score is the posterior mean of
the conditional scores*. Writing the posterior $p(\mathbf{x} \mid \tilde{\mathbf{x}})$ by
Bayes' rule and then exchanging gradient and integral,

$$
\begin{aligned}
\mathbb{E}\left[ Y \mid \tilde{\mathbf{x}} \right]
&= \int \frac{\nabla_{\tilde{\mathbf{x}}}\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}
\; \frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\, d\mathbf{x} \\
&= \frac{\nabla_{\tilde{\mathbf{x}}} \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})}
= \nabla \log p_\sigma(\tilde{\mathbf{x}}).
\end{aligned}
$$

$\blacksquare$

The proof used no property of the Gaussian beyond differentiability, and
none of the data distribution: for a finite training set the integral is a
sum, and the theorem returns the score of the blurred training set. That has
a sobering consequence. A network that reached the minimum at every noise
level, and a sampler that followed its score without error, would return the
training points and nothing else (Exercise
[The Bayes-risk floor](#ex_mdl-score-matching-diffusion-flow-bayes-risk-floor) takes the
limit $\sigma\to0$). A model that produces new samples therefore owes them
to a regression that stops short of its minimum, not to the objective;
[Further Reading](23_chapter_diffusion-models.md#sec_diffusion-further-reading) lists what is known about when it
does. Gaussian
noise is chosen because its conditional score [Eq. 38.6.3](#eq_mdl-dsm-target) is
the noise itself, scaled by $-1/\sigma$. Predicting the score and predicting
the noise $\boldsymbol{\epsilon}$ are therefore the same task, and a network
$\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ that predicts the noise defines
the score model $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma$.
This *noise-prediction* form is the one diffusion models use.

**Example: the Gaussian.** Let the data be $x \sim \mathcal{N}(0, v)$
again, noised at level $\sigma$. The noised marginal is
$p_\sigma = \mathcal{N}(0, v + \sigma^2)$, with score
$-\tilde x/(v + \sigma^2)$. Bayes' rule for two Gaussians gives the posterior
of the clean point,

$$
x \mid \tilde x \;\sim\; \mathcal{N}\Big(\frac{v}{v + \sigma^2}\,\tilde x,\ \frac{v \sigma^2}{v + \sigma^2}\Big),
$$

a shrinkage of the noisy point toward the data mean, with a spread that does
not depend on $\tilde x$. Every claim of this subsection becomes a formula.
The conditional mean of the target $Y = (x - \tilde x)/\sigma^2$ is
$\big(\tfrac{v}{v + \sigma^2} - 1\big)\tilde x/\sigma^2 = -\tilde x/(v + \sigma^2)$,
the marginal score, as Vincent's theorem says. The best possible mean squared
error, the second term of [Eq. 38.6.5](#eq_mdl-regression-lemma), is the posterior
variance of the target, $\textrm{Var}(x \mid \tilde x)/\sigma^4 = \tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$.
With $v = 1$ and $\sigma = 0.5$ the floor is $4 - 0.8 = 3.2$, and the posterior
mean of the clean point is $0.8\,\tilde x$. A Monte Carlo run on 100,000
pairs checks both numbers.

<a id="mdl-score-matching-diffusion-flow-denoising-score-matching" name="mdl-score-matching-diffusion-flow-denoising-score-matching"></a>

```python
x, eps = rng.standard_normal((2, 100000))             # v = 1
xt, y = x + 0.5 * eps, -eps / 0.5                      # sigma = 0.5; DSM target y
print(f'mean squared error of the conditional mean -xt/1.25: {((y + xt / 1.25)**2).mean():.3f}'
      '  (floor 3.2)')
print(f'least-squares slope of x on xt: {(xt * x).mean() / (xt**2).mean():.3f}  (0.8)')
```

The best regression function has mean squared error $3.2$ on the targets,
not $0$, because many clean points explain one noisy point and the regression
can only return their average. Here a loss of $3.2$ is a perfect fit, and a
loss of zero is impossible. The slope $0.80$ is the shrinkage factor
$v/(v+\sigma^2)$. Neither observation is special to the Gaussian.

The slope is an instance of *Tweedie's formula*, which Robbins published
and credited to Tweedie (Robbins, 1956; Efron, 2011).
Rearranging Vincent's identity
$\mathbb{E}[(\mathbf{x} - \tilde{\mathbf{x}})/\sigma^2 \mid \tilde{\mathbf{x}}] = \nabla \log p_\sigma(\tilde{\mathbf{x}})$
gives

$$
\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\, \nabla \log p_\sigma(\tilde{\mathbf{x}}).
$$

<p align="right">(38.6.6)</p>

<a id="eq_mdl-tweedie" name="eq_mdl-tweedie"></a>

The best denoiser under squared error moves the noisy point one step of size
$\sigma^2$ up the score of the noised data ([Figure: Tweedie's formula for the mixture…](#fig_mdl-dyn-tweedie)).
For the Gaussian it reads
$\tilde x - \sigma^2 \tilde x/(v + \sigma^2) = 0.8\,\tilde x$, the slope
just measured.

![Tweedie's formula for the mixture $\tfrac12\mathcal{N}(-2, 0.5^2) + \tfrac12\mathcal{N}(2, 0.5^2)$ noised at $\sigma = 0.5$. A noisy observation $\tilde{x}$ lies in the low-density valley of the noised density $p_\sigma$. The posterior of the clean point is bimodal but asymmetric, and the step $\tilde{x} + \sigma^2 \nabla \log p_\sigma(\tilde{x})$ lands on its mean $\hat{x}_0 = \mathbb{E}[x \mid \tilde{x}]$, the optimal denoiser.](img/mdl-dyn-tweedie.svg)

<a id="fig_mdl-dyn-tweedie" name="fig_mdl-dyn-tweedie"></a>

The floor is general as well. At the optimum the mean squared error
$2J_{\mathrm{DSM}}$ equals $\mathbb{E}\|Y - \mathbf{m}(X)\|^2$, the average
posterior variance of the target and the *Bayes risk* of the regression. To
compute it, apply the lemma [Eq. 38.6.5](#eq_mdl-regression-lemma) to the field
$\mathbf{v} = \mathbf{0}$, which gives
$\mathbb{E}\|Y\|^2 = \mathbb{E}\|\mathbf{m}(X)\|^2 + \mathbb{E}\|Y - \mathbf{m}(X)\|^2$.
The target $Y = -\boldsymbol{\epsilon}/\sigma$ has
$\mathbb{E}\|Y\|^2 = d/\sigma^2$ in $d$ dimensions, and its conditional mean
is the score, so

$$
\mathbb{E}\left\| Y - \nabla \log p_\sigma(\tilde{\mathbf{x}}) \right\|^2
= \frac{d}{\sigma^2} - \mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma} \left\| \nabla \log p_\sigma(\tilde{\mathbf{x}}) \right\|^2 .
$$

<p align="right">(38.6.7)</p>

<a id="eq_mdl-dsm-floor" name="eq_mdl-dsm-floor"></a>

For the Gaussian this is $\tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$
again. An observed loss also contains the fit's own error, so it should be
compared with this floor, not with zero.

The floor also says what goes wrong at a very small noise level. For data
with a smooth density it grows like $d/\sigma^2$ as $\sigma \to 0$. The
target $-\boldsymbol{\epsilon}/\sigma$ becomes large, while the score it
averages to keeps a finite mean square. A single small noise level therefore
gives a poorly conditioned regression, whose targets are mostly noise.

Tweedie's formula says where the best denoiser sends a noisy point.
Differentiating it once more says how fast that answer changes with the
noisy point, and this turns out to limit how sharply a noised density can
curve. We need the bound only once, in the last subsection, where a sampler
is steered toward a class, but the proof takes a few lines here, while the
posterior is in front of us.

**Proposition (curvature of a noised density).** *For any data distribution
and any $\sigma > 0$,*

$$
\nabla^2 \log p_\sigma(\tilde{\mathbf{x}})
= -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\, \textrm{Cov}\left[ \mathbf{x} \mid \tilde{\mathbf{x}} \right],
$$

<p align="right">(38.6.8)</p>

<a id="eq_mdl-noised-curvature" name="eq_mdl-noised-curvature"></a>

*so no eigenvalue of $-\nabla^2 \log p_\sigma$ exceeds $1/\sigma^2$.*

**Proof.** By Tweedie's formula [Eq. 38.6.6](#eq_mdl-tweedie),
$\nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] - \tilde{\mathbf{x}})/\sigma^2$,
so it remains to differentiate the posterior mean
$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \int \mathbf{x}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}$.
The posterior depends on $\tilde{\mathbf{x}}$ through Bayes' rule, which
gives
$\nabla_{\tilde{\mathbf{x}}} \log p(\mathbf{x} \mid \tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])/\sigma^2$.
Differentiating under the integral with
$\nabla p = p\, \nabla \log p$, the Jacobian of the posterior mean is

$$
\int \mathbf{x}\, \frac{(\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])^\top}{\sigma^2}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}
= \frac{1}{\sigma^2}\, \textrm{Cov}\left[ \mathbf{x} \mid \tilde{\mathbf{x}} \right].
$$

Subtracting the Jacobian $\mathbf{I}$ of $\tilde{\mathbf{x}}$ and dividing
by $\sigma^2$ gives [Eq. 38.6.8](#eq_mdl-noised-curvature). A covariance is
positive semidefinite, which gives the bound. $\blacksquare$

A noised density cannot curve more sharply than its own noise: none of its
peaks is narrower than the Gaussian that blurred it. For Gaussian data the
right-hand side of [Eq. 38.6.8](#eq_mdl-noised-curvature) is
$-\tfrac{1}{\sigma^2} + \tfrac{v}{\sigma^2 (v + \sigma^2)} = -\tfrac{1}{v + \sigma^2}$,
the curvature of $\log \mathcal{N}(0, v + \sigma^2)$, as it should be.

#### A Least-Squares Score in One Dimension <a id="a-least-squares-score-in-one-dimension" name="a-least-squares-score-in-one-dimension"></a>

The Gaussian has a linear score, which a one-parameter model can represent.
Does least squares on noisy pairs also recover a curved score? The data are
the mixture of the previous section,
$p = \tfrac12 \mathcal{N}(-2, 0.5^2) + \tfrac12 \mathcal{N}(2, 0.5^2)$,
noised at $\sigma = 0.5$. Noising adds $\sigma^2$ to each component's
variance, so $p_\sigma$ is again a mixture, with component variance
$0.25 + 0.25 = 0.5$. As derived in [The Score Function](#sec_mdl-score-function), a symmetric mixture
with means $\pm\mu$ and common component variance $v$ has the score
$(\mu \tanh(\mu x/v) - x)/v$. With $\mu = 2$ and $v = 0.5$ the target curve is

$$
\nabla \log p_\sigma(\tilde x) = 4 \tanh(4 \tilde x) - 2 \tilde x .
$$

Near each mode it is close to $-(\tilde x \mp 2)/0.5$, the linear score of
a single component. Between the modes it rises from about $-2.9$ at
$\tilde x = -0.45$ to $+2.9$ at $\tilde x = 0.45$, pushing points out of the
valley.

The model is not a network. It is a linear combination of 17 fixed
features, sixteen Gaussian bumps of width $0.6$ centered on $[-4.5, 4.5]$
plus the identity $x$. We choose it because fitting the DSM loss
[Eq. 38.6.4](#eq_mdl-dsm-loss) is then ordinary least squares on the pairs
$(\tilde x, -\epsilon/\sigma)$, which `np.linalg.lstsq` solves exactly: any
gap between the fit and the score is sampling error, with no optimizer to
blame. Noise costs nothing to draw, so each of the 4,096 clean points is
noised four times. We fit the model on these 16,384 pairs, compare it with
the analytic score, and evaluate both far outside the data, at $x = 8$. The
printed mean squared errors are $2J_{\mathrm{DSM}}$, the quantity the
regression lemma splits.

<a id="score-matching-diffusion-flow-dsm-train" name="score-matching-diffusion-flow-dsm-train"></a>

```python
n, sigma = 4096, 0.5
def mixture_score(q, var, means=(-2.0, 2.0), ws=(0.5, 0.5)):   # analytic score, any level
    logw = np.stack([np.log(w) - (q - mu)**2 / (2 * var) for mu, w in zip(means, ws)])
    r = np.exp(logw - logw.max(0))                              # responsibilities, stable softmax
    return (r * np.stack([(mu - q) / var for mu in means])).sum(0) / r.sum(0)
def noisy_pairs(n, rng):                                        # n points of p, four noisings each
    x = np.repeat(rng.normal(4.0 * rng.integers(0, 2, n) - 2.0, 0.5), 4)   # x ~ p, the mixture
    eps = rng.standard_normal(x.size)
    return x + sigma * eps, -eps / sigma                        # the (input, target) pairs
centers = np.linspace(-4.5, 4.5, 16)
def features(q):                                                # identity + 16 bumps, width 0.6
    return np.column_stack([q, np.exp(-(q[:, None] - centers)**2 / 0.72)])
def fit(xt, y):                                                 # least squares = the regression
    return np.linalg.lstsq(features(xt), y, rcond=None)[0]
xt, y = noisy_pairs(n, rng)
w_ls = fit(xt, y)
s_hat = lambda q: features(q) @ w_ls
g = np.linspace(-8, 8, 16001); dg = g[1] - g[0]
p_sigma = 0.5 * (np.exp(-(g + 2)**2) + np.exp(-(g - 2)**2)) / np.sqrt(np.pi)  # var 0.5 each
floor = 1 / sigma**2 - (p_sigma * mixture_score(g, 0.5)**2).sum() * dg
excess = (p_sigma * (s_hat(g) - mixture_score(g, 0.5))**2).sum() * dg
print(f'mean squared error: fit {((s_hat(xt) - y)**2).mean():.2f}, exact score '
      f'{((mixture_score(xt, 0.5) - y)**2).mean():.2f}, population floor {floor:.2f}')
print(f'excess risk {excess:.3f}; fit at x = 8: {s_hat(np.array([8.0]))[0]:+.1f}, '
      f'exact score {4 * np.tanh(32) - 16:.0f} (no pairs there)')
grid = np.linspace(-4, 4, 201)
d2l.plot([xt[:600], grid, grid], [y[:600], 4 * np.tanh(4 * grid) - 2 * grid, s_hat(grid)],
         'noisy input', 'target and score', fmts=('.', '-', '--'),
         legend=['pairs', 'score of p_sigma', 'least-squares fit'], figsize=(5.5, 3))
```

The plot shows all that the regression sees: a cloud of targets
$-\epsilon/\sigma$ that spreads over several units at every $\tilde x$.
Through the cloud runs its conditional mean, the score of $p_\sigma$, and the
least-squares fit lies on it. The printout follows the regression lemma. The
population floor [Eq. 38.6.7](#eq_mdl-dsm-floor), here
$\tfrac{1}{\sigma^2} - \mathbb{E}_{p_\sigma}(\nabla\log p_\sigma)^2$
computed by quadrature, is $2.11$. It is the mean squared vertical spread of
the cloud around the curve. The fit and the exact score both print a mean
squared error within a tenth of this floor, and they agree with each other
to about a hundredth. Neither need land on $2.11$, because each is an
average over one sample of pairs, and such an average moves from one sample
to the next. What separates the fit from the score is the *excess risk*, the
first term of the lemma. It is around $0.01$, under one percent of the
floor.

The last number shows the limit of the method. No noisy pair lands beyond
$|\tilde x| \approx 5$, so at $x = 8$ the fit is whatever the basis
extrapolates to. The printed value may fall near the exact $-12$ or far from
it, and one fit cannot tell us which to expect. Let us therefore repeat the
experiment twenty times, each time with fresh data and fresh noise. We
record the exact score's mean squared error, to see how far one sample moves
it, and the fit at two points: at $x = 1$, on the flank of the right mode,
where pairs are plentiful, and at $x = 8$, where there are none.

<a id="mdl-score-matching-diffusion-flow-a-least-squares-score-in-one-dimension-1" name="mdl-score-matching-diffusion-flow-a-least-squares-score-in-one-dimension-1"></a>

```python
runs = [noisy_pairs(n, rng) for _ in range(20)]                 # 20 fresh draws of data and noise
errs = np.array([((mixture_score(xt_r, 0.5) - y_r)**2).mean() for xt_r, y_r in runs])
W = np.array([fit(xt_r, y_r) for xt_r, y_r in runs])            # (20, 17) fitted weights
print(f'exact score over 20 draws: mean squared error {errs.mean():.2f}, sd {errs.std():.3f}')
for q in (1.0, 8.0):
    s_q = W @ features(np.array([q]))[0]
    print(f'fit at x = {q:.0f} over 20 draws: from {s_q.min():+.1f} to {s_q.max():+.1f} '
          f'(exact score {4 * np.tanh(4 * q) - 2 * q:+.1f})')
```

Over the twenty draws the exact score's mean squared error has a standard
deviation of $0.03$ to $0.05$. One sample of pairs therefore gives the floor
to a few hundredths and no better (Exercise
[The Bayes-risk floor](#ex_mdl-score-matching-diffusion-flow-bayes-risk-floor) obtains the
same figure from a single sample). At $x = 1$ the twenty fits stay within
about two tenths of the exact score $+2.0$. At $x = 8$ they are spread over
tens of units and take both signs: in some draws the fitted score is
positive and points away from the data. The regression has no opinion about
a place where it saw no pairs, and it returns a number there all the same.
Least squares constrains the fit only where pairs fall, so a sampler that
starts far from the data meets an arbitrary field there.

### Sampling with a Score <a id="sec_mdl-langevin-sampling" name="sec_mdl-langevin-sampling"></a>

The samplers of the previous section need the score at every noise level of
a forward process. With the score at one level only, or the exact score of
$p$ itself, we can still draw samples, by a method that needs no forward
process at all. It carries the name of Paul Langevin, who in 1908 described
a particle in a fluid by a force plus random kicks.

#### Langevin Dynamics <a id="langevin-dynamics" name="langevin-dynamics"></a>

Picture a particle that drifts uphill on the log-density and is jostled by
noise. The drift pulls it toward high density, and the noise keeps it from
collapsing onto a mode. **Langevin dynamics** is the SDE

$$
d\mathbf{X} = \tfrac{1}{2} \nabla \log p(\mathbf{X})\, dt + d\mathbf{W},
$$

<p align="right">(38.6.9)</p>

<a id="eq_mdl-langevin" name="eq_mdl-langevin"></a>

whose drift is half the score and whose noise is a standard Brownian motion
$\mathbf{W}$. The claim is that $p$ is its stationary law.

For the Gaussian $p = \mathcal{N}(0, v)$, with score $-x/v$, we already
know this. Then [Eq. 38.6.9](#eq_mdl-langevin) reads
$dX = -\tfrac{X}{2v}\, dt + dW$, an Ornstein–Uhlenbeck process. An OU
process $dX = -\theta X\, dt + g\, dW$ has the stationary law
$\mathcal{N}(0, g^2/(2\theta))$ ([The Ornstein--Uhlenbeck Process](#sec_mdl-ornstein-uhlenbeck)), and
here $\theta = 1/(2v)$ and $g = 1$ give the variance $v$. The proposition
extends this to smooth targets whose score grows at most linearly.

**Proposition (stationarity).** *Let $p$ be a smooth positive density whose
score $\nabla \log p$ is locally Lipschitz and grows at most linearly, so
that [Eq. 38.6.9](#eq_mdl-langevin) has a unique solution that does not explode and
its Fokker–Planck equation has a unique solution for each initial density.
If $\mathbf{X}_0 \sim p$, then $\mathbf{X}_t \sim p$ for all $t \ge 0$.*

**Proof.** For an SDE $d\mathbf{X} = \mathbf{b}\, dt + d\mathbf{W}$ with unit
diffusion, the density $q_t$ of $\mathbf{X}_t$ solves the Fokker–Planck
equation
$\partial_t q = -\nabla \cdot (q\, \mathbf{b}) + \tfrac12 \Delta q$
([The Fokker--Planck Equation](#sec_mdl-fokker-planck)). Substitute $\mathbf{b} = \tfrac12 \nabla \log p$
and $q = p$, and use $p\, \nabla \log p = \nabla p$:

$$
-\nabla \cdot \left( \tfrac{1}{2}\, p\, \nabla \log p \right) + \tfrac{1}{2} \Delta p
= -\tfrac{1}{2} \nabla \cdot (\nabla p) + \tfrac{1}{2} \Delta p = 0.
$$

So $q_t \equiv p$ solves the equation with the initial density $p$.
Uniqueness turns "$p$ solves the equation" into "the law of $\mathbf{X}_t$ is
$p$". $\blacksquare$

The drift transports mass up the log-density at exactly the rate at which
the noise spreads it out. Stationarity says nothing yet about a chain
started elsewhere, and a sampler always starts elsewhere. For targets like
those of the proposition, smooth and positive with a score that grows at
most linearly, the law of $\mathbf{X}_t$ does converge to $p$ from every
starting point (Roberts & Tweedie, 1996). We do not prove it. How long
the convergence takes is another matter, and the experiment below measures
it.

To sample, we discretize. The Euler–Maruyama step of
[Eq. 38.6.9](#eq_mdl-langevin) with step $h$ is the **Langevin sampler**

$$
\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\, \mathbf{s}(\mathbf{x}) + \sqrt{h}\, \boldsymbol{\xi},
\qquad \boldsymbol{\xi} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

which needs only a score $\mathbf{s}$, exact or learned. The discretized
chain does not inherit the stationarity of the SDE. For the Gaussian the
step is the linear recursion
$x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$, whose stationary
variance $V$ solves $V = (1 - \tfrac{h}{2v})^2 V + h$. Hence
$V = v/(1 - h/(4v))$, and the sampler overstates the variance by about $h/4$
(Exercise [Langevin discretization bias](#ex_mdl-score-matching-diffusion-flow-langevin-stationarity)
measures this).

A Gaussian has one mode, and one mode hides the difficulty. Let us give the
sampler the lopsided mixture of [Time Reversal](#sec_mdl-time-reversal),
$p = 0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$, and let us
give it the exact score of $p$, not a fit, so that whatever goes wrong is
the sampler's doing. A fifth of the mass of $p$ lies right of zero, and
$\mathbb{E}X^2 = 4 + 0.25 = 4.25$ whatever the weights. We run 10,000 chains
for 2,000 steps of size $h = 0.01$, three times: from a broad start
$\mathcal{N}(0, 3^2)$, from the left mean, and from the right mean. Before
reading the output, guess what fraction of the broad start ends right of
zero, and how many chains started in one mode end in the other.

<a id="score-matching-diffusion-flow-langevin" name="score-matching-diffusion-flow-langevin"></a>

```python
def langevin(q, h, steps, var=0.25, ws=(0.8, 0.2)):   # var: component variance of p
    for _ in range(steps):
        xi = rng.standard_normal(q.shape)
        q = q + 0.5 * h * mixture_score(q, var, ws=ws) + np.sqrt(h) * xi
    return q
warm = langevin(rng.normal(0.0, 3.0, 10000), 0.01, 2000)
print(f'broad start: P(X > 0) = {(warm > 0).mean():.3f}, '
      f'E[X^2] = {(warm**2).mean():.2f}  (truth 0.2, 4.25)')
for start, w in ((-2.0, 0.8), (2.0, 0.2)):              # every chain in one mode
    q = langevin(np.full(10000, start), 0.01, 2000)
    print(f'all chains at {start:+.0f} (weight {w}): '
          f'{(np.sign(q) != np.sign(start)).mean():.3f} end on the other side')
```

Of the 10,000 chains started in the heavy mode, about one in two hundred
has ended on the other side. Of those started in the light mode, about one
in forty or fifty has. In the valley the density is tiny and the drift points back to
the mode the chain came from. Crossing needs a rare run of noise in one
direction, and the waiting time grows exponentially with the height of the
barrier in $-\log p$.

The two fractions differ, as they should. In equilibrium as much mass flows
from left to right as from right to left, so the light mode, with a quarter
of the heavy mode's mass, must give up its chains four times as readily. The
sampler has its rates in about the right ratio. They are far too small. A
system with two states forgets its initial proportions at the sum of its two
rates, and the two printed fractions add up to about $0.03$ per run. An
error in the proportions therefore shrinks by a factor $e$ only every
$2{,}000/0.03 \approx 67{,}000$ steps, more than thirty times the length of
our run.

This changes how the first line must be read. The second moment matches
$4.25$ to within a few hundredths, the sampling error of 10,000 chains (the
step-size bias $h/4 \approx 0.0025$ is far below it). Each chain has
equilibrated inside the mode it fell into. But almost half of the chains end
right of zero, where $p$ has a fifth of its mass. The start is symmetric,
each chain slides into the mode on its side of the valley, and hardly any
leaves. The proportions are those of the start, not of $p$
([Section 17.1](23_chapter_diffusion-models.md#sec_diffusion-denoising) measures the same blindness with a
learned score on three modes).

The time a chain needs to forget where it started is its *mixing time*.
Slow mixing is a property of the SDE itself, so a smaller step does not cure
it. A smaller step removes only the discretization bias.

#### Limits of a Single Noise Level <a id="limits-of-a-single-noise-level" name="limits-of-a-single-noise-level"></a>

A score at one noise level has now failed in three ways. Where no noisy pair
landed, the learned score is arbitrary. With the correct score, Langevin
dynamics hardly ever crosses the valley between the modes. And its samples
have the proportions of its start: almost half of the mass in a mode that
holds a fifth. The third failure is not the sampler's alone. Where a mixture
of well-separated modes has mass, its score is almost that of the nearest
mode, whatever the weights ([The Score and the Fisher Divergence](34_chapter_mdl-information-theory.md#sec_mdl-fisher-divergence)): at low
noise the score hardly records the proportions.

The reverse sampler of [Time Reversal](#sec_mdl-time-reversal) met the same lopsided
mixture from an equally symmetric start and returned four fifths of the mass
to the left. It had what Langevin dynamics lacks, the score at every noise
level. Its proportions were settled at intermediate noise, where the two
components still overlap and their pulls already differ, so that the weights
decide where a particle goes.

A decreasing sequence of noise levels addresses all three limits. At a
large $\sigma$ the noised density has no valley, and the noisy pairs cover
the whole region a sampler visits. For the symmetric mixture, $p_\sigma$ has
component variance $0.25 + \sigma^2$ and is unimodal once its component
standard deviation reaches the distance $2$ from the center to each mean
(Exercise [Mode merging](#ex_mdl-fokker-planck-probability-flow-mode-merging) of the
previous section), that is, for $\sigma \ge 1.94$. Unequal weights close the
valley sooner. As $\sigma$ shrinks the detail returns, and a sampler that
has already spread its mass across both modes only needs to refine it.

*Annealed Langevin dynamics* (Song, 2019) runs the sampler
down such a sequence, each level with its own score. Exercise
[Annealing out of one mode](#ex_mdl-score-matching-diffusion-flow-annealing) frees chains from a
single mode this way, and [Section 17.2](23_chapter_diffusion-models.md#sec_diffusion-gaussian-paths) shows that
such a sequence recovers unequal weights. Levels chosen one by one leave two
questions open: how to space them, and how to move from one to the next. A
forward process settles both. It supplies a continuum of noise levels, and
its reverse is the sampler.

### Scores Across Noise Levels <a id="sec_mdl-score-based-generative-modeling" name="sec_mdl-score-based-generative-modeling"></a>

From here on the model is one field
$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ that takes the noise level
as a second input and is trained at every level at once, by the loss of the
next subsection. The samplers are the two we started from, the reverse-time
SDE of [Time Reversal](#sec_mdl-time-reversal) and the probability-flow ODE of
[The Probability-Flow ODE](#sec_mdl-probability-flow-ode).

#### Forward Processes and the Noise-Conditional Loss <a id="forward-processes-and-the-noise-conditional-loss" name="forward-processes-and-the-noise-conditional-loss"></a>

DSM needs the conditional law of the noised point given the clean one, and it
needs that law to be Gaussian so that the target is explicit. Every SDE
whose drift is linear in $\mathbf{x}$ and whose noise amplitude does not
depend on $\mathbf{x}$ has Gaussian transition kernels, as
[The Ornstein--Uhlenbeck Process](#sec_mdl-ornstein-uhlenbeck) showed for the OU process. The two standard
forward processes of [Section 38.4](#sec_mdl-sdes) are of this kind, and their
kernels can be written once for both as

$$
p_t(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\alpha_t \mathbf{x}_0,\ \sigma_t^2 \mathbf{I}),
\qquad\textrm{i.e.}\qquad
\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}.
$$

The coefficient $\alpha_t$ shrinks the signal and $\sigma_t$ scales the
noise. The two processes differ only in these two numbers.

* The **variance-exploding (VE)** SDE
  $d\mathbf{X} = \sqrt{\tfrac{d}{dt}\sigma^2(t)}\; d\mathbf{W}$, with
  $\sigma^2(t)$ increasing and $\sigma(0) = 0$, adds noise without shrinking
  the data: $\alpha_t = 1$ and $\sigma_t = \sigma(t)$. It is the continuous
  version of the sequence of noise levels that annealed Langevin dynamics
  descends.
* The **variance-preserving (VP)** SDE is an Ornstein–Uhlenbeck process with
  a time-dependent rate,

  $$
  d\mathbf{X} = -\tfrac12 \beta(t)\, \mathbf{X}\, dt + \sqrt{\beta(t)}\; d\mathbf{W},
  $$

  with $\alpha_t = e^{-\frac12 \int_0^t \beta(r)\, dr}$ and
  $\sigma_t^2 = 1 - \alpha_t^2$, so that unit-variance data keep unit
  variance at every $t$ ([Section 38.4](#sec_mdl-sdes)).

The rest of the section works with the VP process. The VE process returns
once, as the coordinates in which DDIM turns out to be simple.

With a Gaussian kernel at every $t$, the conditional score is
$-\boldsymbol{\epsilon}/\sigma_t$, and DSM applies at each level. Averaging
over levels with a weight $w(t) > 0$ gives the **noise-conditional DSM loss**

$$
\mathcal{L}(\boldsymbol{\theta})
= \tfrac12\, \mathbb{E}_{t}\, w(t)\; \mathbb{E}_{\mathbf{x}_0,\, \boldsymbol{\epsilon}}
\left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}, t)
+ \frac{\boldsymbol{\epsilon}}{\sigma_t} \right\|^2 \right],
$$

<p align="right">(38.6.10)</p>

<a id="eq_mdl-ncsm-loss" name="eq_mdl-ncsm-loss"></a>

with $t$ drawn uniformly from the training range. Each draw of
$(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ is one regression pair. This loss
is what the rest of the section uses. The choice of the weight, to which we
turn now, is a detail on a first reading.

The weight decides which levels the network serves best, not what it learns.
For any positive $w$ the population minimizer is
$\mathbf{s}(\cdot, t) = \nabla \log p_t$ at every $t$, by Vincent's theorem at
each level, provided the network can represent it. What the weight changes
is the size of each level's contribution. By [Eq. 38.6.7](#eq_mdl-dsm-floor) the
floor at level $t$ is $d/\sigma_t^2 - \mathbb{E}\|\nabla \log p_t\|^2$,
which grows like $d/\sigma_t^2$ at small $\sigma_t$. An unweighted loss is
therefore dominated by its least noisy levels.

Two weights are standard. The discrete-time model of the next subsection
uses $w(t) = \sigma_t^2$, which cancels this growth, so that every level
contributes a loss of the same order.

The *likelihood weighting* $w = g^2$, the squared diffusion coefficient of
the forward SDE, is the weight under which the score error controls a
likelihood. The squared error of the score under this weight, integrated
over the levels, bounds the KL divergence from the data to the model that
the reverse-time SDE defines, apart from a term for the mismatch between
$p_T$ and the Gaussian the sampler starts from (Exercise
[Score error and likelihood](#ex_mdl-score-matching-diffusion-flow-likelihood-bound)). The loss
we can compute contains the floor on top of this error, and under the
likelihood weighting the floor is troublesome. For the VP process
$g^2 = \beta$, and the weighted floor grows like $d/t$ as $t \to 0$, so its
integral down to $t = 0$ is infinite. Training therefore starts at a small
time $\varepsilon > 0$ (Exercise
[Weightings across noise levels](#ex_mdl-score-matching-diffusion-flow-weightings)).

Generation needs nothing new. The two samplers run with the learned field in
place of the exact score. For a forward SDE
$d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\, dt + g(t)\, d\mathbf{W}$ on
$[0, T]$, we start from the Gaussian that approximates $p_T$ and integrate
either the reverse-time SDE ([Time Reversal](#sec_mdl-time-reversal)) or the
probability-flow ODE ([The Probability-Flow ODE](#sec_mdl-probability-flow-ode)) from $t = T$ down to $0$:

$$
d\mathbf{X} = \big[\mathbf{f} - g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{X}, t)\big]\, dt + g\, d\bar{\mathbf{W}},
\qquad
\frac{d\mathbf{x}}{dt} = \mathbf{f} - \tfrac12 g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t),
$$

<p align="right">(38.6.11)</p>

<a id="eq_mdl-score-samplers" name="eq_mdl-score-samplers"></a>

where $\bar{\mathbf{W}}$ is a Brownian motion running backward in time. For
VP, $\mathbf{f} = -\tfrac12 \beta \mathbf{x}$ and $g^2 = \beta$.

A generative model is thus a triple: a forward process, a learned score, and
a sampler. [Figure: A two-moons distribution under the VP forward process at $t/T = 0$…](#fig_mdl-dyn-noising-denoising) shows the three at work
in two dimensions, the companion of the forward and reverse densities of
[Figure: The forward marginals of the running mixture…](#fig_mdl-dyn-forward-reverse).

![A two-moons distribution under the VP forward process at $t/T = 0$, $0.02$, and $1$ (top row, left to right), approaching an isotropic Gaussian. The bottom row traverses the same marginals in reverse, right to left; short arrows show the direction of the exact score $\nabla\log p_t$ of the noised data. At high noise the score is the pull toward the origin; at low noise it points toward the data.](img/mdl-dyn-noising-denoising.svg)

<a id="fig_mdl-dyn-noising-denoising" name="fig_mdl-dyn-noising-denoising"></a>

#### DDPM and the Variance-Preserving SDE <a id="sec_mdl-ddpm-discretized-sde" name="sec_mdl-ddpm-discretized-sde"></a>

The Denoising Diffusion Probabilistic Model (DDPM)
(Ho, 2020) is written in discrete time and looks at first like
a separate construction. It has three parts, a noising chain, a loss and a
sampler, and each turns out to be something we already have. The chain is a
Markov chain of $N = 1000$ noising steps with a schedule
$\beta_1, \ldots, \beta_N \in (0, 1)$,

$$
\mathbf{x}_t = \sqrt{1 - \beta_t}\; \mathbf{x}_{t-1} + \sqrt{\beta_t}\; \boldsymbol{\epsilon}_t,
\qquad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I})\ \textrm{i.i.d.},
$$

<p align="right">(38.6.12)</p>

<a id="eq_mdl-ddpm-forward" name="eq_mdl-ddpm-forward"></a>

which shrinks the state slightly and adds a little noise at each step. In
this subsection and the next, $t$ counts levels, $t = 0, 1, \ldots, N$, and
level $t$ stands for the time $t\, \Delta$ of the SDE, with $\Delta = T/N$.

How is the chain related to the VP-SDE? With
$\beta_t = \beta((t-1)\Delta)\, \Delta$ the step agrees to first order in
$\beta_t$ with the Euler–Maruyama step
$(1 - \tfrac12 \beta_t)\, \mathbf{x}_{t-1} + \sqrt{\beta_t}\, \boldsymbol{\epsilon}_t$
of the VP-SDE. More is true, and [The Euler--Maruyama Scheme](#sec_mdl-euler-maruyama) showed it
for a constant rate: the step is an *exact* transition of the VP process,
over an interval of almost the same length. Between any two times the VP kernel has the form we wrote from
time $0$, with the integral of $\beta$ taken between those times. Take an
interval on which $\int \beta(r)\, dr = -\log(1 - \beta_t)$. The mean
coefficient of its kernel is $e^{-\frac12 \int \beta} = \sqrt{1 - \beta_t}$
and the variance is $1 - (1 - \beta_t) = \beta_t$, the law of
[Eq. 38.6.12](#eq_mdl-ddpm-forward) given $\mathbf{x}_{t-1}$. For the largest step
of the standard schedule, $\beta_t = 0.02$, such an interval has
$\int \beta = 0.0202$ instead of $0.02$. The DDPM chain is therefore the VP
process observed at discrete times, and the law of $\mathbf{x}_t$ given
$\mathbf{x}_0$ is a VP kernel from time $0$. This is the result of the
subsection to remember; the DDPM training loss follows from it in two lines.
In DDPM's own notation the marginal can also be verified directly on the
chain, without the SDE.

**Proposition (the $\bar{\alpha}$-marginal).** *Let
$\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)$. Then conditionally on
$\mathbf{x}_0$,*

$$
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\; \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\; \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
$$

<p align="right">(38.6.13)</p>

<a id="eq_mdl-ddpm-marginal" name="eq_mdl-ddpm-marginal"></a>

**Proof.** Induction on $t$; the case $t = 0$ holds with $\bar\alpha_0 = 1$.
Assume [Eq. 38.6.13](#eq_mdl-ddpm-marginal) at $t - 1$ and substitute it into
[Eq. 38.6.12](#eq_mdl-ddpm-forward):

$$
\mathbf{x}_t
= \sqrt{(1 - \beta_t) \bar{\alpha}_{t-1}}\; \mathbf{x}_0
+ \sqrt{(1 - \beta_t) (1 - \bar{\alpha}_{t-1})}\; \boldsymbol{\epsilon}'
+ \sqrt{\beta_t}\; \boldsymbol{\epsilon}_t,
$$

with $\boldsymbol{\epsilon}'$ and $\boldsymbol{\epsilon}_t$ independent
standard Gaussians. A sum of independent Gaussians is Gaussian with the sum
of the variances,
$(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t)\bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t$,
and $(1 - \beta_t)\bar{\alpha}_{t-1} = \bar{\alpha}_t$. $\blacksquare$

In the kernel notation of the previous subsection, DDPM has
$\alpha_t = \sqrt{\bar{\alpha}_t}$ and $\sigma_t = \sqrt{1 - \bar{\alpha}_t}$.
Training therefore never simulates the chain. It jumps to any level in one
step by [Eq. 38.6.13](#eq_mdl-ddpm-marginal), and because the kernel is Gaussian,
DSM applies directly: the conditional score is
$-\boldsymbol{\epsilon}/\sigma_t$. Parameterize the score model through a
noise-prediction network,
$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$.
Then

$$
\left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t} \right\|^2
= \frac{1}{\sigma_t^2} \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \right\|^2,
$$

so the DDPM *simple loss*
$\tfrac12\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \|^2$
is the noise-conditional DSM loss [Eq. 38.6.10](#eq_mdl-ncsm-loss) with weight
$w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$. "Predict the noise you added" is
denoising score matching with a weight that cancels the $1/\sigma_t^2$
growth of the floor: every level contributes a loss of order $d$. (A warning
for readers of (Ho, 2020): the paper writes $\alpha_t$ for
$1 - \beta_t$, where our $\alpha_t$ is the signal coefficient
$\sqrt{\bar\alpha_t}$, and its simple loss lacks our factor $\tfrac12$.)

The third part is the sampler. *Ancestral sampling* steps through the levels
from $N$ down to $1$,

$$
\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\; \boldsymbol{\xi},
\qquad \boldsymbol{\xi} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

without the noise in the last step. To first order in $\beta_t$ this is
$\mathbf{x}_t + \tfrac12 \beta_t \mathbf{x}_t + \beta_t \mathbf{s}_{\boldsymbol{\theta}} + \sqrt{\beta_t}\, \boldsymbol{\xi}$,
the Euler–Maruyama step of the reverse SDE in [Eq. 38.6.11](#eq_mdl-score-samplers)
for the VP process. The model was first derived by a different route
(Sohl, 2015; Ho, 2020), as a bound on the log-likelihood of a
latent-variable model, the route that [Section 17.6](23_chapter_diffusion-models.md#sec_diffusion-design-space)
follows; it yields the same regression with a different weight on each
level.

The samplers below use the standard schedule, linear in $\beta_t$ from
$10^{-4}$ to $0.02$ over $N = 1000$ levels. The VP process is built for data
of unit variance, so from here on the mixture is *standardized*: divided by
$\sqrt{4.25}$, with modes at $\pm 2/\sqrt{4.25} = \pm 0.970$ and component
standard deviation $0.243$. Before any sampling, let us look at the schedule
itself. We print $\bar\alpha_t$ at three levels and, at the first and the
last level, the ratio $\sqrt{(1 - \bar\alpha_t)/\bar\alpha_t}$ of noise to
signal, which the next subsection uses as its time variable.

<a id="score-matching-diffusion-flow-ddpm-marginal" name="score-matching-diffusion-flow-ddpm-marginal"></a>

```python
N = 1000
beta = np.linspace(1e-4, 0.02, N)                       # the DDPM schedule
alpha_bar = np.cumprod(1.0 - beta)
sigma_bar = np.sqrt((1 - alpha_bar) / alpha_bar)        # noise scale of x_t / sqrt(alpha_bar)
print(f'alpha_bar at t = 10, 100, 1000: {alpha_bar[9]:.3f}, {alpha_bar[99]:.3f}, '
      f'{alpha_bar[-1]:.0e}; sigma_bar from {sigma_bar[0]:.2f} to {sigma_bar[-1]:.0f}')
```

The signal fades slowly at first and completely in the end. At $t = 100$,
$\bar{\alpha} = 0.897$ and the noised law is still bimodal, with modes at
$\pm\sqrt{0.897} \cdot 0.970 = \pm 0.92$ and component standard deviation
$\sqrt{0.897 \cdot 0.243^2 + 0.103} = 0.39$. At $t = N$,
$\bar\alpha_N \approx 4 \times 10^{-5}$, and the sample is a standard
Gaussian whatever the data were. From the first level to the last the ratio
of noise to signal grows from $0.01$ to $157$, by four orders of magnitude.

### Deterministic Sampling and Guidance <a id="sec_mdl-ddim-guidance" name="sec_mdl-ddim-guidance"></a>

Ancestral sampling calls the network once per level, $N = 1000$ times per
sample. Can the same network produce samples with far fewer calls? DDIM
does it, and the reason is a fact about ODE solvers. We prove it on exact
scores, then run DDIM once on fitted ones, and finally ask what a sampler
follows when it is steered toward a class.

#### Denoising Diffusion Implicit Models <a id="denoising-diffusion-implicit-models" name="denoising-diffusion-implicit-models"></a>

The probability-flow ODE is deterministic and smooth, so a coarse grid of
levels should suffice to integrate it. Denoising diffusion implicit models
(DDIM) (Song et al., 2020) realize this with an update that reuses
the trained noise-prediction network and skips levels. At level $t$, the
network's noise estimate gives a guess of the clean sample by inverting the
marginal [Eq. 38.6.13](#eq_mdl-ddpm-marginal),

$$
\hat{\mathbf{x}}_0
= \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\; \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{\bar{\alpha}_t}}.
$$

To move to any earlier level $t' < t$, DDIM rebuilds the sample from this
guess and the *same* noise estimate, with the coefficients of level $t'$:

$$
\mathbf{x}_{t'}
= \sqrt{\bar{\alpha}_{t'}}\; \hat{\mathbf{x}}_0
+ \sqrt{1 - \bar{\alpha}_{t'}}\; \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t).
$$

<p align="right">(38.6.14)</p>

<a id="eq_mdl-ddim-update" name="eq_mdl-ddim-update"></a>

The update is deterministic: no fresh noise enters. Read literally, it moves
a sample along the forward curve
$\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\epsilon}$
of the pair $(\hat{\mathbf{x}}_0, \boldsymbol{\epsilon}_{\boldsymbol{\theta}})$.
But a network trained by least squares returns the conditional mean
$\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, not the noise that
produced this sample, and the estimate changes from level to level. What,
then, does DDIM integrate, and how large an error does a long stride make?

A change of coordinates answers both questions. Divide by
$\sqrt{\bar\alpha_t}$. The rescaled point
$\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ equals
$\mathbf{x}_0 + \bar\sigma_t \boldsymbol{\epsilon}$ with
$\bar\sigma_t = \sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$, the ratio of
noise to signal that we printed with the schedule. In these coordinates the
VP process is a VE process, clean data plus noise of scale $\bar\sigma$,
which grows from $0.01$ at the first level to $157$ at the last. The schedule only
decides which values of $\bar\sigma$ the grid visits. On
$\bar{\mathbf{x}}_t$ and $\bar\sigma_t$ the bar marks the rescaled point and
its noise level; the bar on $\bar\alpha_t$ is DDPM's and means something
else.

**Proposition (DDIM is Euler's method).** *In the coordinates
$(\bar\sigma, \bar{\mathbf{x}})$ the DDIM update
[Eq. 38.6.14](#eq_mdl-ddim-update) reads*

$$
\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\, \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t),
$$

<p align="right">(38.6.15)</p>

<a id="eq_mdl-ddim-euler" name="eq_mdl-ddim-euler"></a>

*one Euler step of the ODE
$d\bar{\mathbf{x}}/d\bar\sigma = \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$.
If $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ is the exact noise prediction
$\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$,
this ODE is the probability-flow ODE of the VP process, written in the
coordinates $(\bar\sigma, \bar{\mathbf{x}})$.*

**Proof.** Step (i) is algebra; the substance is in (ii) and (iii), which
show that the probability-flow ODE takes this form in the new coordinates.
In (ii), $t$ is the continuous time of the SDE.

(i) Divide [Eq. 38.6.14](#eq_mdl-ddim-update) by $\sqrt{\bar\alpha_{t'}}$ and
substitute $\hat{\mathbf{x}}_0 = \bar{\mathbf{x}}_t - \bar\sigma_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$:
$\bar{\mathbf{x}}_{t'} = \hat{\mathbf{x}}_0 + \bar\sigma_{t'}\boldsymbol{\epsilon}_{\boldsymbol{\theta}} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$.

(ii) Change variables in the VP probability-flow ODE
$d\mathbf{x}/dt = -\tfrac12\beta\mathbf{x} - \tfrac12\beta\nabla_{\mathbf{x}}\log p_t$
of [Eq. 38.6.11](#eq_mdl-score-samplers), with $\alpha_t = \sqrt{\bar\alpha(t)}$ and
$\bar\alpha(t) = e^{-\int_0^t\beta}$. Let $\bar p_t$ be the density of
$\bar{\mathbf{x}}_t$; then $\nabla_{\mathbf{x}}\log p_t = \nabla_{\bar{\mathbf{x}}}\log\bar p_t/\sqrt{\bar\alpha}$.
Since $d\sqrt{\bar\alpha}/dt = -\tfrac12\beta\sqrt{\bar\alpha}$, the shrinkage
terms cancel and
$d\bar{\mathbf{x}}/dt = -\tfrac{\beta}{2\bar\alpha}\nabla\log\bar p_t$.
Since $\bar\sigma^2 = 1/\bar\alpha - 1$, we have
$d\bar\sigma/dt = \beta/(2\bar\alpha\bar\sigma)$, and dividing gives
$d\bar{\mathbf{x}}/d\bar\sigma = -\bar\sigma\, \nabla \log \bar p(\bar{\mathbf{x}})$.

(iii) Tweedie's formula for the kernel
$\mathcal{N}(\mathbf{x}_0, \bar\sigma^2\mathbf{I})$ reads
$\mathbb{E}[\mathbf{x}_0 \mid \bar{\mathbf{x}}] = \bar{\mathbf{x}} + \bar\sigma^2\nabla\log\bar p$,
so $\mathbb{E}[\boldsymbol{\epsilon} \mid \bar{\mathbf{x}}] = (\bar{\mathbf{x}} - \mathbb{E}[\mathbf{x}_0\mid\bar{\mathbf{x}}])/\bar\sigma = -\bar\sigma\nabla\log\bar p$,
the right-hand side of (ii). Conditioning on $\bar{\mathbf{x}}_t$ is the same
as conditioning on $\mathbf{x}_t$. $\blacksquare$

DDIM is therefore a first-order solver for the probability-flow ODE, in a
clock in which the noise level is the time. Its error is Euler's error: a
stride holds $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ fixed while the
exact $\hat{\boldsymbol{\epsilon}}$ changes along the trajectory. Two
corollaries mark the extremes of this error.

**Corollary (a point mass is integrated without error).** *If the data are a
single point $\mathbf{x}_0$, every DDIM stride with the exact
$\hat{\boldsymbol{\epsilon}}$ lands on the probability-flow trajectory,
whatever its length.* Here $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$,
and along a solution of $d\bar{\mathbf{x}}/d\bar\sigma = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$
the ratio $(\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ is constant. An
Euler step for a constant right-hand side is exact.

**Corollary (Gaussian data shrink).** *For data
$\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ the exact flow is the
identity, but one DDIM stride with the exact noise prediction multiplies every
sample by*

$$
\sqrt{\bar\alpha_t \bar\alpha_{t'}} + \sqrt{(1 - \bar\alpha_t)(1 - \bar\alpha_{t'})}
= \cos(\phi_t - \phi_{t'}),
\qquad \bar\alpha_t = \cos^2\phi_t,
$$

*which is below $1$ for every stride of positive length.* The VP process
leaves such data as they are: the marginal is
$\mathcal{N}(\mathbf{0}, \mathbf{I})$ at every level, the score is
$-\mathbf{x}$, and the probability-flow drift
$-\tfrac12 \beta \mathbf{x} - \tfrac12 \beta (-\mathbf{x})$ vanishes, so no
sample of the exact flow moves. By Tweedie,
$\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \sqrt{1 - \bar\alpha_t}\, \mathbf{x}_t$,
and substituting into [Eq. 38.6.14](#eq_mdl-ddim-update) gives the factor. Writing
$\bar\alpha_t = \cos^2\phi_t$ turns it into the cosine of the angle advanced.
In the bar coordinates the exact solution is
$\bar{\mathbf{x}} \propto \sqrt{1 + \bar\sigma^2}$, so
$\hat{\boldsymbol{\epsilon}} = \bar\sigma\bar{\mathbf{x}}/(1 + \bar\sigma^2)$
changes along it. Holding it fixed across a stride removes too much signal,
by the factor above.

The corollary gives the factor of one stride. Over a sampling run the
factors multiply, and we compute the product for 10, 50 and 999 equally
spaced strides of the DDPM schedule; 999 strides step through its 1,000
levels one at a time. How much of this error survives on data that are not
Gaussian? To see, DDIM runs on the standardized mixture with
its exact noise prediction
$\hat{\epsilon} = -\sqrt{1 - \bar\alpha_t}\, \nabla \log p_t$, where the
noised law at level $t$ has modes $\pm\sqrt{\bar\alpha_t}\, m$ and component
variance $\bar\alpha_t v_0 + 1 - \bar\alpha_t$, with $m = 0.970$ and
$v_0 = 0.243^2$ the clean values. We compare 10 and 50 strides with 999
from the same initial draws in two ways: by the mean distance between paired
endpoints, and by the Kolmogorov–Smirnov (KS) statistic of the two samples,
the largest gap between their empirical distribution functions.

<a id="mdl-score-matching-diffusion-flow-ddim-trading-noise-for-speed" name="mdl-score-matching-diffusion-flow-ddim-trading-noise-for-speed"></a>

```python
m, v0 = 2 / np.sqrt(4.25), 0.25 / 4.25                  # standardized: modes +-m, variance v0
def ks(a, b):                                           # two-sample Kolmogorov-Smirnov statistic
    q = np.sort(np.concatenate([a, b]))
    return np.abs(np.searchsorted(np.sort(a), q, 'right') / len(a)
                  - np.searchsorted(np.sort(b), q, 'right') / len(b)).max()
def strides(K):                                         # K equal strides from level N to level 1
    return np.linspace(N - 1, 0, K + 1).round().astype(int)
for K in (10, 50, 999):                                 # the Gaussian corollary
    a = alpha_bar[strides(K)]
    print(f'N(0,1) data, {K:4d} strides: every sample times '
          f'{np.prod(np.sqrt(a[:-1] * a[1:]) + np.sqrt((1 - a[:-1]) * (1 - a[1:]))):.3f}')
def eps_hat(xt, a, ws=(0.5, 0.5)):                      # exact noise prediction of the mixture
    means = (-np.sqrt(a) * m, np.sqrt(a) * m)
    return -np.sqrt(1 - a) * mixture_score(xt, a * v0 + 1 - a, means, ws)
def ddim(z, K, eps_fn):                                 # K DDIM strides from noise z
    xt, idx = z.copy(), strides(K)
    for t1, t2 in zip(idx[:-1], idx[1:]):
        a1, a2 = alpha_bar[t1], alpha_bar[t2]
        e = eps_fn(xt, a1)
        xt = np.sqrt(a2) * (xt - np.sqrt(1 - a1) * e) / np.sqrt(a1) + np.sqrt(1 - a2) * e
    return xt
z = rng.standard_normal(8000)                           # one draw, shared by every stride count
x_ref = ddim(z, 999, eps_hat)
for K in (10, 50):
    x_K = ddim(z, K, eps_hat)
    print(f'mixture, {K:3d} strides vs 999: mean |gap| {np.abs(x_K - x_ref).mean():.3f}, '
          f'KS {ks(x_K, x_ref):.3f}')
```

Ten strides shrink unit-variance Gaussian data by the factor $0.832$, fifty
by $0.964$, and 999 by $0.998$. These factors are deterministic and
measure the Euler error alone, since the noise prediction is exact. Five
times as many strides cut the shortfall from $0.17$ to $0.04$, as a
first-order method should. The mixture behaves the same way. Ten strides
land on average $0.08$ from the 999-stride result, on a scale where the
modes sit at $\pm 0.97$, and the KS statistic is $0.08$ as well. Fifty
strides reduce both numbers to about $0.02$.
[Figure: (a) Each forward pair $(x_0,\epsilon)$ of the standardized mixture…](#fig_mdl-dyn-ddim-strides) draws both experiments.

![(a) Each forward pair $(x_0,\epsilon)$ of the standardized mixture owns one curve; the blue pair crossed the valley. From the same noise end, DDIM with the exact noise prediction follows the probability-flow ODE (10 strides, dots; 999 strides, one per level, dashed) into the other mode: it never sees the sample's own curve. (b) For unit-variance Gaussian data the exact flow is the identity (dashed); ten DDIM strides with the exact noise prediction shrink every sample by $0.83$, the Euler error of the Gaussian corollary.](img/mdl-dyn-ddim-strides.svg)

<a id="fig_mdl-dyn-ddim-strides" name="fig_mdl-dyn-ddim-strides"></a>

Panel (a) answers the literal reading of the update. The sample travels
along the probability-flow trajectory through its noise end, not along the
forward curve that produced it. DDIM is the deterministic end of the family
of reverse processes ([Time Reversal](#sec_mdl-time-reversal)), whose members
reinject a chosen amount of noise and share the single-time marginals of the
forward process, so one trained network serves them all.
[Section 17.5](23_chapter_diffusion-models.md#sec_diffusion-samplers) chooses among them.

#### DDIM on Fitted Scores <a id="ddim-on-fitted-scores" name="ddim-on-fitted-scores"></a>

Every sampler so far was handed the exact score. We now learn one and sample
with it, on the data that defeated Langevin dynamics: the two standardized
modes at $-m$ and $+m$, reweighted so that the left one holds $0.8$ of the
mass and the right one $0.2$.

The model is the one that worked at a single level, the 17 fixed features,
now fitted separately at each of the 50 levels that a 50-stride DDIM run
visits. At each level we noise 4,096 clean draws four times and regress the
noise $\epsilon$ on the features of the noisy point, evaluated at
$\sqrt{4.25}\, x_t$ so that the bumps cover the standardized data as they
covered the original. A small weight decay
([Section 2.7](07_chapter_linear-regression.md#sec_weight_decay)) handles the bumps that no pair reaches at a
given level: least squares would leave their weights arbitrary, as it left
the fit at $x = 8$, and the penalty sets them to zero. DDIM then runs twice
from the noise of the previous cell, on the exact noise prediction of the
lopsided mixture and on the fitted one. If regression at every level learns
what a single level could not, both rows will show a light mode of mass
$0.2$.

<a id="mdl-score-matching-diffusion-flow-denoising-diffusion-implicit-models-1" name="mdl-score-matching-diffusion-flow-denoising-diffusion-implicit-models-1"></a>

```python
ws = (0.8, 0.2)                                         # the right mode is the light one
def draw(size):                                         # standardized modes +-m, weights ws
    return rng.normal(np.where(rng.random(size) < ws[0], -m, m), np.sqrt(v0))
x_pairs = np.repeat(draw(4096), 4)                      # four noisy copies per clean point
def fit_eps(a, x_pairs):                                # ridge least squares for eps at one level
    e = rng.standard_normal(x_pairs.size)
    F = features(np.sqrt(4.25) * (np.sqrt(a) * x_pairs + np.sqrt(1 - a) * e))
    return np.linalg.solve(F.T @ F + 1e-6 * e.size * np.eye(17), F.T @ e)
coef = {a: fit_eps(a, x_pairs) for a in alpha_bar[strides(50)[:-1]]}   # the levels DDIM visits
x_exact = ddim(z, 50, lambda q, a: eps_hat(q, a, ws))
x_fit = ddim(z, 50, lambda q, a: features(np.sqrt(4.25) * q) @ coef[a])
x_true = draw(8000)
for name, xs in (('exact', x_exact), ('fitted', x_fit)):
    L, R = xs[xs < 0], xs[xs > 0]
    print(f'{name:6s} scores: light mode {(xs > 0).mean():.3f}, means {L.mean():+.2f} '
          f'{R.mean():+.2f}, widths {L.std():.3f} {R.std():.3f}, KS to p0 {ks(xs, x_true):.2f}')
print(f'truth: light mode 0.2, means {-m:+.2f} {m:+.2f}, widths {np.sqrt(v0):.3f}; '
      f'KS between the clouds {ks(x_exact, x_fit):.2f}')
```

They do. Both rows put a fifth of the samples in the light mode, to within
a hundredth or two, where Langevin dynamics with the exact score of one
level left almost half. The fitted sampler never saw a density, a score or
the number $0.2$. It saw noisy points and the noise that made them.

The two rows start from the same noise, so what they share is the sampler's
error and what separates them is the fit's. They share a light mode a few
hundredths short of $0.97$ and a heavy mode that is slightly too narrow,
about $0.23$ against $0.243$. With the exact noise prediction the only error
is Euler's, so this is the error of fifty strides. It has the size the
Gaussian corollary led us to expect, a shrinkage of a few percent, where
fifty strides multiplied Gaussian data by $0.964$. The fit adds one visible
error of its own, a light mode of width $0.25$ to $0.28$ where the exact row
has about $0.24$. The two modes differ in nothing but their share of the data, so the
excess comes from there. Least squares spends its 17 weights where the pairs
are, and only a fifth of the pairs fall in the light mode. The KS statistics
agree. Either row is a few hundredths from fresh draws of the data, and the
two rows are no further from each other.

A diffusion model does not fit each level separately. Its network takes the
level as an input and shares its weights across levels (Exercise
[Learned noise prediction](#ex_mdl-score-matching-diffusion-flow-learned-noise)). The
regression, the sampler and the two kinds of error stay the same.

#### Guidance with Bayes' Rule <a id="guidance-with-bayes-rule" name="guidance-with-bayes-rule"></a>

A sampler for $p$ returns samples of every kind that $p$ contains. Often we
want one kind only: images of one class, or images that fit a caption.
*Guidance* steers a sampler toward a class $y$ by changing the score it
follows.
[Section 17.4](23_chapter_diffusion-models.md#sec_diffusion-images) builds guided samplers and measures them on
images. Here we keep the two facts that the mixture lets us check by hand:
guidance is Bayes' rule on scores, and with a scale above one the sampler
follows densities that no noised data could have.

On the standardized mixture with equal weights, let $y$ be "the right mode",
so that we want samples from the class $\mathcal{N}(m, v_0)$ alone, with
$m = 0.970$ and $v_0 = 0.243^2$. Bayes' rule at noise level $t$,
$p_t(\mathbf{x} \mid y) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})$,
becomes additive for scores, because the evidence $p(y)$ does not depend on
$\mathbf{x}$:

$$
\nabla_{\mathbf{x}} \log p_t(\mathbf{x} \mid y)
= \nabla_{\mathbf{x}} \log p_t(\mathbf{x})
+ \nabla_{\mathbf{x}} \log p_t(y \mid \mathbf{x}).
$$

<p align="right">(38.6.16)</p>

<a id="eq_mdl-guidance-bayes" name="eq_mdl-guidance-bayes"></a>

The conditional score is the unconditional score plus the gradient of a
classifier's log-probability, and every sampler of this section runs
unchanged with it. **Classifier guidance** (Dhariwal & Nichol, 2021)
takes the second term from a classifier
$p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)$ of noisy inputs and scales it
by a **guidance scale** $\gamma$:

$$
\begin{aligned}
\tilde{\mathbf{s}}(\mathbf{x}, t)
&= \nabla \log p_t(\mathbf{x}) + \gamma\, \nabla \log p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t), \\
\tilde{\mathbf{s}} &= \nabla \log \tilde p_t,\qquad
\tilde p_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)^{\gamma}.
\end{aligned}
$$

With $\gamma = 1$ this is Bayes' rule. With $\gamma > 1$ the guided field is
the score of a *tilted* density that raises the classifier's probability to
a power. **Classifier-free guidance (CFG)** (Ho & Salimans, 2022) reads
[Eq. 38.6.16](#eq_mdl-guidance-bayes) from right to left,
$\nabla \log p_t(y \mid \mathbf{x}) = \nabla \log p_t(\mathbf{x} \mid y) - \nabla \log p_t(\mathbf{x})$,
and so needs no classifier, only a conditional and an unconditional score
model $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)$ and
$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)$, which one
network can supply ([Classifier-Free Guidance](23_chapter_diffusion-models.md#subsec_diffusion-images-guided)):

$$
\tilde{\mathbf{s}}(\mathbf{x}, t)
= \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)
+ \gamma \left[ \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)
- \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing) \right],
$$

<p align="right">(38.6.17)</p>

<a id="eq_mdl-cfg" name="eq_mdl-cfg"></a>

equivalently $(1 - \gamma)\, \mathbf{s}_\varnothing + \gamma\, \mathbf{s}_y$,
which for $\gamma > 1$ extrapolates past the conditional score.

One fact limits the interpretation of $\gamma > 1$. The tilted density
$\tilde p_t$ is in general not the noised marginal of *any* clean
distribution. The marginal $p_t$ is the law of
$\sqrt{\bar\alpha_t}\, \mathbf{x}_0$ noised at scale $\sigma_t$, so by the
curvature bound [Eq. 38.6.8](#eq_mdl-noised-curvature) no eigenvalue of
$-\nabla^2 \log p_t$ exceeds $1/\sigma_t^2$, whatever the data. Raising the
classifier to the power $\gamma$ adds curvature, most of it midway between
the classes. For the mixture the bound fails there once
$\gamma > 1 + v_0 v_t/(\sigma_t^2 m^2)$, where
$v_t = \bar\alpha_t v_0 + \sigma_t^2$ is the variance of a noised class
(Exercise [Guided densities and noised marginals](#ex_mdl-score-matching-diffusion-flow-guided-marginals)).
This threshold is $1.0625$ at the noisiest levels and $1.09$ at $t = 100$.
At $\gamma = 3$ the bound holds only at about ten of the thousand levels,
the least noisy ones, and at $\gamma = 10$ at fewer still.

Why should we care? If the tilted densities were the noised marginals of one
clean distribution, a reverse chain run on their scores would end on that
distribution, as it did for $p$. They are not, so nothing tells us in
advance where a guided chain ends. Let us look. We run the ancestral chain
of [DDPM and the Variance-Preserving SDE](#sec_mdl-ddpm-discretized-sde) on exact scores, the unconditional
score of the mixture and the class-conditional score, that of the single
Gaussian $\mathcal{N}(\sqrt{\bar\alpha_t}\, m,\ v_t)$, combined by
[Eq. 38.6.17](#eq_mdl-cfg) at $\gamma \in \{1, 3, 10\}$.

<a id="mdl-score-matching-diffusion-flow-guidance-steering-with-bayes-rule" name="mdl-score-matching-diffusion-flow-guidance-steering-with-bayes-rule"></a>

```python
def cfg_sample(gamma, n=8000):                          # ancestral chain with the guided score
    xt = rng.standard_normal(n)
    for t in range(N - 1, -1, -1):
        a, b = alpha_bar[t], beta[t]
        v = a * v0 + 1 - a                              # noised component variance
        s_uncond = mixture_score(xt, v, (-np.sqrt(a) * m, np.sqrt(a) * m))
        s_cond = (np.sqrt(a) * m - xt) / v              # class y = the right mode
        xt = (xt + b * ((1 - gamma) * s_uncond + gamma * s_cond)) / np.sqrt(1 - b)
        if t > 0:
            xt = xt + np.sqrt(b) * rng.standard_normal(n)
    return xt
for gamma in (1.0, 3.0, 10.0):
    xs = cfg_sample(gamma)
    print(f'gamma = {gamma:4.1f}: mass right of 0 {(xs > 0).mean():.3f}, '
          f'mean {xs.mean():.3f}, std {xs.std():.3f}')
print(f'exact conditional: mean {m:.3f}, std {np.sqrt(v0):.3f}')
```

At $\gamma = 1$ the chain reproduces the class: all the mass lies right of
zero, where the unconditional mixture puts only half of it, and the mean and
standard deviation are within about $0.01$ of the exact $0.970$ and $0.243$.
At $\gamma = 3$ and $10$ there is no mass left to move between modes, so the
guidance moves the mode itself, to about $1.03$ and then to between $1.07$
and $1.08$, away from the class boundary. The width hardly changes and
stays within about $5\%$ of $0.24$.

This is where the broken bound shows. At the clean level the classes are
eight standard deviations apart and the classifier is certain, so the tilted
density there is the class itself, with mean $0.970$ for every $\gamma$. A
chain that followed the marginals of one forward process would end on it.
At $\gamma = 3$ and $10$ ours ends about $0.06$ and $0.1$ to its right,
because the densities whose scores it follows do not belong to one process.
The shift is produced at intermediate levels, where the noised classes
overlap (Exercise
[Guidance by noise level](#ex_mdl-score-matching-diffusion-flow-guidance-levels)). Guidance
with $\gamma > 1$ thus moves samples away from the other class, beyond where
the class itself sits. A class with a single Gaussian mode has little
diversity to lose; on images the loss is measurable
([Classifier-Free Guidance](23_chapter_diffusion-models.md#subsec_diffusion-images-guided)).

Guided or not, every sampler of this section evaluates the score many times,
because its paths curve. The Gaussian corollary showed that even the
simplest data bend them in DDIM's clock. We took the forward process for its
Gaussian kernels and never asked whether its paths are easy to follow. Which
paths from noise to data are straight?

### Summary <a id="summary-6" name="summary-6"></a>

A score needs no normalizing constant, and for noised data it is the
conditional mean of a target we know for every training pair,
$-\boldsymbol{\epsilon}/\sigma$. Least squares on noisy pairs therefore
learns it from samples alone, and its loss ends at the posterior-variance
floor, not at zero. One noise level is not enough: far from the data the fit
is arbitrary, and Langevin dynamics keeps the proportions of its start, with
almost half of its samples in a mode that holds a fifth. With scores at
every level of a forward process, the two best-known samplers discretize
equations we already had. DDPM is the variance-preserving SDE observed at
discrete times, with denoising score matching weighted by $\sigma_t^2$ as
its loss. DDIM is Euler's method for the probability-flow ODE in the
coordinates $(\bar\sigma, \bar{\mathbf{x}})$, exact for a point mass and too
contractive for Gaussian data. Run on scores fitted by least squares at
every level, DDIM returned the weights $0.8$ and $0.2$ that a single level
could not. Guidance is Bayes' rule on scores, and for $\gamma > 1$ it
follows densities that curve more sharply than any noised density can.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_mdl-score-matching-diffusion-flow-langevin-stationarity" name="ex_mdl-score-matching-diffusion-flow-langevin-stationarity"></a>[code] **Langevin discretization bias.** For the Gaussian target
   $p = \mathcal{N}(0, v)$, the Langevin sampler of [Eq. 38.6.9](#eq_mdl-langevin)
   with step $h$ is the linear recursion
   $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$.
    1. Find the step sizes for which the recursion has a stationary
       distribution, compute its variance, and expand the bias to first order
       in $h$.
    1. Treat each mode of the mixture in the cell that defines `langevin`
       as a separate Gaussian with
       $v = 0.25$, and predict the stationary $\mathbb{E}[X^2]$ at
       $h \in \{0.01, 0.1, 0.25, 0.5\}$. Compare each predicted bias with the
       Monte Carlo standard error of an estimate from 10,000 chains. Then run
       `langevin` for 2,000 steps at each of these step sizes from the
       initial points `rng.normal(0.0, 3.0, 10000)` of `warm`. From which
       step size on does the experiment resolve the bias?
    1. The Metropolis-adjusted Langevin algorithm (Roberts & Tweedie, 1996)
       removes the bias with an accept–reject test that needs the density
       ratio $p(\mathbf{x}') / p(\mathbf{x})$. Why can a sampler that has only
       a trained score network $\mathbf{s}_{\boldsymbol{\theta}}$ not apply
       this test directly?

1. <a id="ex_mdl-score-matching-diffusion-flow-annealing" name="ex_mdl-score-matching-diffusion-flow-annealing"></a>[code] **Annealing out of one mode.** In the cell that defines
   `langevin`, chains started in one mode of
   $0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ stay there,
   and the broad start leaves almost half of the mass on the right. Annealed
   Langevin dynamics first runs the sampler on smoothed densities $p_\sigma$,
   here the mixture with component variance $0.25 + \sigma^2$, for the
   decreasing sequence of noise levels $\sigma = 2, 1, 0.5, 0.25, 0.1, 0$.
    1. With equal weights, $p_\sigma$ has no valley for $\sigma \ge 1.94$, as
       the text found. With the weights $0.8$ and $0.2$ the valley closes
       sooner. Count the sign changes of `mixture_score` with
       `ws=(0.8, 0.2)` on a fine grid to find the smallest $\sigma$ without
       a valley. Which levels of the sequence have no valley?
    1. Run $300$ steps of `langevin` at each level of the sequence, passing
       the component variance $0.25 + \sigma^2$ as `var`, for 10,000 chains
       started at $-2$ and again for 10,000 chains started at $+2$. Do this
       once with the fixed step $h = 0.01$ and once with
       $h = 0.04\, (0.25 + \sigma^2)$, which equals $0.01$ at $\sigma = 0$.
       Report the fraction of chains with $X > 0$ at the end of each of the
       four runs. Which step rule forgets the start? Its fraction comes close
       to the target $0.2$ without reaching it. Compute the mass of
       $p_\sigma$ to the right of zero at each level, and say at which level
       the proportions were fixed.
    1. Song (2019) scale the step size of each level with
       $\sigma^2$. Use the contraction factor of the linear recursion in
       Exercise [Langevin discretization bias](#ex_mdl-score-matching-diffusion-flow-langevin-stationarity)
       to explain why the fixed step fails at the large noise levels.

1. <a id="ex_mdl-score-matching-diffusion-flow-bayes-risk-floor" name="ex_mdl-score-matching-diffusion-flow-bayes-risk-floor"></a>[code] **The Bayes-risk floor.** ● The cell that fits `w_ls` prints the
   mean squared error of the fit and of the exact score, both averages over
   the same 16,384 noisy pairs, and the population floor by quadrature.
    1. The text obtains the floor [Eq. 38.6.7](#eq_mdl-dsm-floor), the Bayes risk
       of the regression, from the lemma with $\mathbf{v} = \mathbf{0}$. Use
       Tweedie's formula [Eq. 38.6.6](#eq_mdl-tweedie) to show that it also equals
       $\mathbb{E}\, \operatorname{tr} \textrm{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] / \sigma^4$,
       and check that the two expressions agree for
       $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, v \mathbf{I})$. What does the
       floor do as $\sigma \to 0$ for data with a smooth density, and what
       for a training set of $n$ distinct points? What does the optimal
       denoiser of the training set return in that limit?
    1. The printed exact-score average is not the floor. Compute its standard
       error twice: from the 16,384 per-pair squared errors as if they were
       independent, and from the 4,096 averages over the four noisy copies
       of each clean point. Why do the two differ, and which one agrees with
       `errs.std()`, the standard deviation over twenty fresh draws that
       the text prints? Is the printed value consistent with the population
       floor? Then explain why the fit and the exact score, evaluated on the
       same pairs, differ from each other by far less than this standard
       error.

1. <a id="ex_mdl-score-matching-diffusion-flow-weightings" name="ex_mdl-score-matching-diffusion-flow-weightings"></a>**Weightings across noise levels.** ● Consider the VP-SDE with the linear
   schedule $\beta(t) = \beta_{\min} + t\, (\beta_{\max} - \beta_{\min})$ on
   $[0, 1]$, with $\beta_{\min} = 0.1$ and $\beta_{\max} = 20$, so that
   $\bar{\alpha}(t) = \exp\big(-\beta_{\min} t - \tfrac12 (\beta_{\max} - \beta_{\min}) t^2\big)$
   and $\sigma_t^2 = 1 - \bar{\alpha}(t)$. Let the data in $\mathbb{R}^d$
   have a smooth density, and assume that $\mathbb{E} \| \nabla \log p_t \|^2$
   stays bounded as $t \to 0$. Write $R(t)$ for the Bayes risk of the
   noise-conditional DSM loss [Eq. 38.6.10](#eq_mdl-ncsm-loss) at level $t$, the
   floor [Eq. 38.6.7](#eq_mdl-dsm-floor) with $\sigma_t$ in place of $\sigma$.
    1. Show that $R(t) \approx d / (\beta_{\min} t)$ as $t \to 0$.
    1. Find the behavior of $w(t)\, R(t)$ as $t \to 0$ for $w = 1$, for
       the DDPM weighting $w = \sigma_t^2$, and for the likelihood weighting
       $w = g^2 = \beta(t)$. For which weightings is
       $\int_0^1 w(t)\, R(t)\, dt$ finite, and which noise levels does
       each weighting emphasize?
    1. Training draws $t$ uniformly from $[\varepsilon, 1]$. For the likelihood
       weighting, show that the second moment of $w(t)\, R(t)$ under this
       draw grows like $1/\varepsilon$.
       Song et al. (2021) (Section 5.1) instead draw $t$ from
       the density proportional to $\beta(t) / \sigma_t^2$ on
       $[\varepsilon, 1]$ and multiply the DSM term at the drawn level by
       $c\, \sigma_t^2$, with the constant
       $c = \tfrac{1}{1 - \varepsilon} \int_\varepsilon^1 \beta(r) / \sigma_r^2\, dr$.
       Show that this estimate is unbiased for the likelihood-weighted loss
       and that its value at the optimum, $c\, \sigma_t^2\, R(t)$, stays
       bounded as $t \to 0$.

1. <a id="ex_mdl-score-matching-diffusion-flow-guidance-levels" name="ex_mdl-score-matching-diffusion-flow-guidance-levels"></a>[code] **Guidance by noise level.** ● In the cell that defines
   `cfg_sample`, raising $\gamma$ from $1$ to $10$ moves the mean of the
   guided samples from about $0.97$ to between $1.07$ and $1.08$.
    1. The text claims that at the clean level the tilted density is the
       class itself. Check it. At the last level of the chain, $t = 0$ in
       `cfg_sample`, the class posterior of the right mode is a logistic
       function of $x$. Write it, and compute by quadrature the mean of the
       tilted density proportional to $p_t(x)\, p_t(y \mid x)^{\gamma}$ at
       that level for $\gamma \in \{1, 3, 10\}$. How far is each mean from
       $m$, and how far are the printed means?
    1. Modify `cfg_sample` so that it uses $\gamma = 10$ only on the steps
       $t \ge 500$, only on $200 \le t < 500$, or only on $t < 200$, and
       $\gamma = 1$ on the others. Which band of noise levels produces the
       shift? Relate the answer to the separation
       $\sqrt{\bar{\alpha}_t}\, m / \sqrt{v_t}$ of the two noised classes,
       where $m$ and $v_0$ are the variables `m` and `v0`, and
       $v_t = \bar{\alpha}_t\, v_0 + 1 - \bar{\alpha}_t$ is the noised
       component variance, the variable `v` of `cfg_sample`.
    1. Kynkaanniemi et al. (2024) find on image models that
       guidance is harmful at high noise levels, largely unnecessary at low
       noise levels, and beneficial in between. Which parts of this pattern
       does the one-dimensional example reproduce, and which can it not
       exhibit?

1. <a id="ex_mdl-score-matching-diffusion-flow-guided-marginals" name="ex_mdl-score-matching-diffusion-flow-guided-marginals"></a>**Guided densities and noised marginals.** ● The guided field
   [Eq. 38.6.17](#eq_mdl-cfg) with $\gamma > 1$ is the score of the tilted density
   $\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})^{\gamma}$.
   Call a density a noised marginal at level $t$ if it is the law of
   $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$,
   with $\sigma_t^2 = 1 - \bar{\alpha}_t$, for some clean distribution of
   $\mathbf{x}_0$.
    1. Apply [Eq. 38.6.8](#eq_mdl-noised-curvature) to the clean variable
       $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0$ to show that a noised marginal
       $p_t$ has

       $$\nabla^2 \log p_t(\mathbf{x}) = -\frac{\mathbf{I}}{\sigma_t^2} + \frac{\bar{\alpha}_t}{\sigma_t^4} \textrm{Cov}\left[ \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x} \right].$$

       Conclude that no eigenvalue of $-\nabla^2 \log p_t$ exceeds
       $1 / \sigma_t^2$, whatever the clean distribution.
    1. In `cfg_sample`, the two noised classes are
       $\mathcal{N}(\pm \sqrt{\bar{\alpha}_t}\, m, v_t)$, where $m$ and $v_0$
       are the variables `m` and `v0`, and
       $v_t = \bar{\alpha}_t\, v_0 + \sigma_t^2$ is the noised component
       variance. The label $y$ names the right class. Show that
       $-(\log \tilde{p}_t)''(x) = 1/v_t + (\gamma - 1)\, a_t^2\, \varsigma(a_t x)\, (1 - \varsigma(a_t x))$,
       where $a_t = 2 \sqrt{\bar{\alpha}_t}\, m / v_t$ and
       $\varsigma(u) = 1 / (1 + e^{-u})$ is the logistic function.
    1. Find the smallest $\gamma$ for which $\tilde{p}_t$ violates the bound of
       (a) at some $x$. Evaluate it at the levels $t = 0$, $100$, and $500$ of
       `alpha_bar`, and find its limit as $t \to N$. What do the values say
       about the densities that the chain of `cfg_sample` follows at
       $\gamma = 3$?

1. <a id="ex_mdl-score-matching-diffusion-flow-likelihood-bound" name="ex_mdl-score-matching-diffusion-flow-likelihood-bound"></a>**Score error and likelihood.** ●● With the likelihood weighting
   $w = g^2$, the population score loss bounds the Kullback–Leibler
   divergence from the data to the model, by Theorem 1 of
   Song et al. (2021). The paper proves the bound with path
   measures; this problem derives it from the Fokker–Planck equation of
   [The Fokker--Planck Equation](#sec_mdl-fokker-planck), following
   Lu et al. (2022), who take this route for the SDE (their
   Proposition C.1) and for the probability-flow ODE (their Theorem 3.1).
   Let the forward SDE
   $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ have
   marginals $p_t$ on $[0, T]$. In reverse time $\bar t = T - t$, the exact
   reversal and the model are

   $$\begin{aligned}d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \nabla \log p_t \right] d\bar t + g\, d\mathbf{B}_{\bar t}, \\ d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) \right] d\bar t + g\, d\mathbf{B}_{\bar t},\end{aligned}$$

   evaluated at $t = T - \bar t$. The first has marginals $p_t$; the second,
   started from a prior $\pi$ at $\bar t = 0$, has marginals $q_t$. Assume that
   all densities are smooth and positive and decay fast enough for every
   integration by parts.
    1. Write both Fokker–Planck equations in $\bar t$ in the form
       $\partial_{\bar t} \rho = -\nabla \cdot (\rho\, \mathbf{u})$, and identify
       the velocities $\mathbf{u}_p$ and $\mathbf{u}_q$.
    1. Show that
       $\frac{d}{d\bar t} D_{\textrm{KL}}(p_t \,\|\, q_t) = \mathbb{E}_{p_t}\left[ (\mathbf{u}_p - \mathbf{u}_q)^\top \nabla \log (p_t / q_t) \right]$.
    1. Bound the right-hand side by
       $\tfrac12 g^2\, \mathbb{E}_{p_t} \| \mathbf{s}_{\boldsymbol{\theta}} - \nabla \log p_t \|^2$,
       integrate over $\bar t$, and obtain

       $$\begin{aligned}D_{\textrm{KL}}(p_0 \,\|\, q_0) &\le D_{\textrm{KL}}(p_T \,\|\, \pi) \\ &\quad + \frac12 \int_0^T g(t)^2\, \mathbb{E}_{p_t} \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \nabla \log p_t(\mathbf{x}) \right\|^2 dt.\end{aligned}$$

       Under which condition on $q_t$ is the bound of the derivative tight?
    1. Repeat (a) and (b) for the probability-flow ODE with
       $\mathbf{s}_{\boldsymbol{\theta}}$ in place of the score. Which term
       that made (c) possible is missing, and why does the score loss alone no
       longer bound $D_{\textrm{KL}}(p_0 \,\|\, q_0)$?

1. <a id="ex_mdl-score-matching-diffusion-flow-learned-noise" name="ex_mdl-score-matching-diffusion-flow-learned-noise"></a>[extended] **Learned noise prediction.** ●● The cell that defines
   `fit_eps` learns the noise prediction with 17 fixed features and a
   separate fit at each of $50$ levels. A diffusion model has one network for
   all levels. Build it for the same data, the draws `draw(size)` of the
   lopsided standardized mixture, under the DDPM schedule `beta` and
   `alpha_bar`.
    1. In the framework of your tab, train a noise-prediction network
       $\epsilon_{\boldsymbol{\theta}}(x_t, t)$ with input $(x_t, t/1000)$ and
       two hidden layers of $64$ tanh units, with Adam at learning rate
       $3\times10^{-3}$ for 4,000 steps on batches of $256$ fresh draws, on
       the simple loss with $t$ uniform over the 1,000 levels. Compute its
       root-mean-square error against the exact noise prediction
       `eps_hat(xt, a, ws)` on samples of $p_t$ at several levels $t$, and do
       the same for the fitted features of the text at the levels they were
       fitted for. Where is each error largest?
    1. Sample with `ddim` from the noise `z` at $K = 10$ and $K = 50$, and
       with the ancestral step of [DDPM and the Variance-Preserving SDE](#sec_mdl-ddpm-discretized-sde),
       the loop of `cfg_sample` with the network's score in place of the
       guided one. Compare each set of samples with `x_exact`, `x_fit` and
       `x_true` by the mass of the light mode, the widths of the two modes,
       and `ks`. Which sampler is most sensitive to the error of (a), and at
       which step of that sampler does the error enter?
    1. Retrain with the per-level weights that correspond to $w = 1$ and to
       the likelihood weighting $w = \beta$, that is, with the noise loss at
       level $t$ multiplied by $w(t) / (1 - \bar{\alpha}_t)$, and repeat (a)
       and (b). Exercise [Weightings across noise levels](#ex_mdl-score-matching-diffusion-flow-weightings)
       predicts which levels each weighting serves: do the errors agree?

   The deliverable is a table of the statistics of (b) for each weighting and
   sampler, together with a plot of the error of (a) against $t$.

[Discussions](https://d2l.discourse.group/t/36840)

## Flow Matching and Optimal Transport <a id="sec_mdl-flow-matching-transport" name="sec_mdl-flow-matching-transport"></a>

The samplers of the previous section call the score once per step, a
thousand times for the reverse chain and a few dozen for its deterministic
strides. They need so many steps because the paths from noise to data curve,
and a solver can follow a curved path only in short pieces. Nobody designed
those paths. They came with the noising process. Could we choose the path
from noise to data ourselves, and choose one along which a solver can take
long steps?

Picture two data points at $-2$ and $+2$ and a cloud of Gaussian noise that
must end on them. If every particle moved in a straight line at constant
speed toward its own point, one Euler step of length one would carry it there
exactly. But a velocity field is one function of position and time.
Particles bound for different points pass through the same place, and the
field there can point only one way.

Flow matching (Lipman et al., 2022) and rectified flow
(Liu et al., 2022) do choose: they prescribe the path and learn only
the velocity that moves mass along it. Which paths are cheapest is a much
older question, the problem of *optimal transport*. Gaspard Monge asked it
in 1781 about moving a pile of earth into a hole, and under squared distance
the cheapest motion turns out to be the one we just wished for, every
particle on a straight line at constant speed
(McCann, 1997; Benamou & Brenier, 2000).

One regression trains the velocity of any path assembled from simple pieces,
because that velocity is an average over particles and least squares learns
averages ([Flow Matching](#sec_mdl-flow-matching)). Straight pieces still give a
curved flow. Re-pairing noise with data straightens it
([Rectified Flow](#sec_mdl-rectified-flow)), and optimal transport says what the
re-pairing aims at ([Optimal Transport and Straightness](#sec_mdl-ot-connection)). Two parts can wait
for a second reading: the conversions between score, noise and velocity
that follow the definition of the Gaussian path in
[Score, Noise, and Velocity](#sec_mdl-score-velocity-dictionary), and the solver comparison of
[Sampling with a Learned Field](#sec_mdl-sampling-learned-dynamics).

> **One clock**
>
> Time runs as in the previous section, from the data at $t = 0$ to the noise,
> now at $t = 1$. This holds for scores and velocities alike: training noises
> the data forward in time, and every sampler integrates from $t = 1$ down to
> $t = 0$.
>
> The flow-matching papers cited in this section, and their code, run time the
> other way, from noise at $0$ to data at $1$
> ([Figure: One clock and the papers' clock](#fig_mdl-dyn-time-conventions)). To compare a formula with theirs,
> substitute $1 - t$ for their $t$, read their noise $\mathbf{x}_0$ as our
> $\boldsymbol{\epsilon}$ and their data $\mathbf{x}_1$ as our
> $\mathbf{x}_0$, and flip the sign of every velocity.

![One clock and the papers' clock. This book (top) puts the data at $t = 0$ and the noise at $t = 1$, noises the data forward in time, and samples by integrating a score or a velocity from $1$ to $0$. The flow-matching papers (bottom) put the noise at $0$ and the data at $1$ and sample forward. The endpoint densities are the same; the substitution $t \mapsto 1 - t$ converts one clock into the other and flips the sign of every velocity.](img/mdl-dyn-time-conventions.svg)

<a id="fig_mdl-dyn-time-conventions" name="fig_mdl-dyn-time-conventions"></a>

The data are $\mathbf{x}_0 \sim p_0$, and $p_t$ is a path of densities from
$p_0$ to the noise $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$. A sample
from the noise end has two names: $\boldsymbol{\epsilon}$ when it is
Gaussian noise, as in the previous section, and $\mathbf{x}_1$ in statements
about pairings, which hold for any two endpoint laws.

<a id="mdl-flow-matching-transport-flow-matching-and-optimal-transport" name="mdl-flow-matching-transport-flow-matching-and-optimal-transport"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Flow Matching <a id="sec_mdl-flow-matching" name="sec_mdl-flow-matching"></a>

#### Probability Paths and Velocity Fields <a id="probability-paths-and-velocity-fields" name="probability-paths-and-velocity-fields"></a>

Diffusion got its path from a noising process and then had to learn the
score to run that process backward. Here the path is ours to choose. A
**probability path** is a family of densities $(p_t)_{t \in [0, 1]}$ with
$p_0$ the data and $p_1$ the noise. A velocity field $\mathbf{u}_t$
*realizes* the path if the pair satisfies the continuity equation of
[The Continuity Equation and the Probability-Flow ODE](#sec_mdl-continuity-equation), which says that a density moved by a
velocity field changes by the net inflow of mass,

$$
\partial_t p_t + \nabla \cdot (p_t\, \mathbf{u}_t) = 0 .
$$

Then, for a Lipschitz field, integrating
$\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x})$ from a sample of $p_1$ at
$t = 1$ down to $t = 0$ yields a sample of $p_t$ at every time, and of the
data at $t = 0$. Note the direction. The field points the way the noising
goes, from data toward noise, and a sampler steps against it. If a network
$\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ approximates
$\mathbf{u}_t$, generation is an ODE solve from noise. Such a model is a
continuous normalizing flow ([Continuous Normalizing Flows](#sec_mdl-continuous-normalizing-flows))
run backward in time: its flow map from $t = 1$ to $t = 0$ is the
generator. Flow matching trains it without solving the ODE even once. The
natural objective is the **flow-matching loss**

$$
\mathcal{L}_{\mathrm{FM}}(\boldsymbol{\theta})
= \mathbb{E}_{t \sim \mathcal{U}[0,1],\ \mathbf{x} \sim p_t}
\left[\, \left\| \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \mathbf{u}_t(\mathbf{x}) \right\|^2 \right].
$$

<p align="right">(38.7.1)</p>

<a id="eq_mdl-fm-loss" name="eq_mdl-fm-loss"></a>

It is the mean squared error of the network against the true velocity,
averaged over time and over the cloud. As it stands it is of no use, because
it regresses on a field we cannot evaluate: $\mathbf{u}_t$ depends on the
whole data distribution.

We therefore build the path out of pieces we can write down. Let a
conditioning variable $\mathbf{z}$, drawn from a law $q$, be a data point,
or a pair of a noise point and a data point. For each value of $\mathbf{z}$,
pick a small moving blob $p_t(\mathbf{x} \mid \mathbf{z})$ that sits on the
data point at $t = 0$ and ends in the noise at $t = 1$: spread over all of
it if $\mathbf{z}$ is a data point, on its own noise point if $\mathbf{z}$
is a pair. Each blob comes with a velocity
$\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ that we know in closed form. The
path is the mixture of the blobs,
$p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}$,
and we write $\mathbf{x}_t$ for a particle of it: draw $\mathbf{z}$ from
$q$, then a point of its blob at time $t$. Which velocity moves the mixture?
Everything in this section rests on the answer.

**Proposition (the marginal velocity is a posterior mean).** *Suppose that
for each $\mathbf{z}$ the density $p_t(\cdot \mid \mathbf{z})$ is positive and
continuously differentiable in $(\mathbf{x}, t)$, that it satisfies the
continuity equation
$\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla \cdot \left( p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right)$
with a continuously differentiable velocity, and that the integrals below may
be differentiated under the integral sign. Define on $\{p_t > 0\}$ the*
**marginal velocity**

$$
\mathbf{u}_t(\mathbf{x})
= \mathbb{E}\left[ \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x} \right]
= \int \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\,
\frac{p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})}{p_t(\mathbf{x})}\, d\mathbf{z}.
$$

<p align="right">(38.7.2)</p>

<a id="eq_mdl-marginal-velocity" name="eq_mdl-marginal-velocity"></a>

*Then $(p_t, \mathbf{u}_t)$ satisfies the continuity equation.*

The velocity of the cloud at $\mathbf{x}$ is the average of the velocities of
the blobs that could have put a particle at $\mathbf{x}$, each weighted by how
likely it is to have done so.

**Proof.** Differentiate the mixture under the integral sign, substitute the
conditional continuity equation, and pull the divergence out of the integral:

$$
\begin{aligned}
\partial_t p_t(\mathbf{x})
&= \int \partial_t p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z} \\
&= -\nabla \cdot \int p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}
= -\nabla \cdot \left( p_t(\mathbf{x})\, \mathbf{u}_t(\mathbf{x}) \right).
\end{aligned}
$$

The last step multiplies and divides by $p_t(\mathbf{x})$ and recognizes
[Eq. 38.7.2](#eq_mdl-marginal-velocity). $\blacksquare$

Where only one blob passes, the marginal velocity is that blob's velocity.
Where several pass, it is their average, and this averaging is what will bend
the flow.

#### The Conditional Flow Matching Theorem <a id="the-conditional-flow-matching-theorem" name="the-conditional-flow-matching-theorem"></a>

The target of [Eq. 38.7.1](#eq_mdl-fm-loss) is the posterior mean
[Eq. 38.7.2](#eq_mdl-marginal-velocity) of a quantity we can compute for every
sample. By the regression lemma ([Denoising Score Matching](#sec_mdl-denoising-score-matching)), least
squares against a per-sample target fits its conditional mean. We may
therefore regress on the per-sample quantity, which is what the
**conditional flow matching** (CFM) loss does:

$$
\mathcal{L}_{\mathrm{CFM}}(\boldsymbol{\theta})
= \mathbb{E}_{t,\ \mathbf{z} \sim q,\ \mathbf{x} \sim p_t(\cdot \mid \mathbf{z})}
\left[\, \left\| \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right\|^2 \right].
$$

<p align="right">(38.7.3)</p>

<a id="eq_mdl-cfm-loss" name="eq_mdl-cfm-loss"></a>

It needs only a sample of $(t, \mathbf{z}, \mathbf{x})$ and the closed-form
conditional velocity.

**Theorem (CFM trains the marginal field).** *Let $\mathbf{u}_t$ be the
marginal velocity [Eq. 38.7.2](#eq_mdl-marginal-velocity) and suppose that
$\mathbb{E}\|\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\|^2 < \infty$. Then*

$$
\mathcal{L}_{\mathrm{CFM}}(\boldsymbol{\theta})
= \mathcal{L}_{\mathrm{FM}}(\boldsymbol{\theta}) + C
$$

*with $C$ independent of $\boldsymbol{\theta}$. In particular the two
objectives have the same gradients and the same minimizers*
(Lipman et al., 2022; Tong et al., 2023).

**Proof.** Apply the regression lemma with $X = (\mathbf{x}, t)$, where
$\mathbf{x} \sim p_t(\cdot \mid \mathbf{z})$, and
$Y = \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$, which is square-integrable by
hypothesis. The law of $X$ is $t \sim \mathcal{U}[0,1]$ and
$\mathbf{x} \sim p_t$, and the conditional mean of $Y$ given $X$ is the
marginal velocity, by its definition [Eq. 38.7.2](#eq_mdl-marginal-velocity). The
lemma splits $\mathcal{L}_{\mathrm{CFM}}$ into
$\mathbb{E}\| \mathbf{u}_{\boldsymbol{\theta}}(X) - \mathbf{u}_t(\mathbf{x}) \|^2 = \mathcal{L}_{\mathrm{FM}}$
and $C = \mathbb{E}\| Y - \mathbf{u}_t(\mathbf{x}) \|^2$, which does not
involve $\boldsymbol{\theta}$. $\blacksquare$

The proof is one line because the lemma does the work, and the theorem needs
no hypothesis on the path beyond a square-integrable target. It says only
that the regression has the right minimizer. That this minimizer carries
$p_1$ to $p_0$, when integrated from $t = 1$ to $t = 0$, is what the
proposition before it guarantees. The constant $C$ is the conditional
variance of the target. It measures how much the per-sample velocities
through a point disagree, so the CFM loss of a perfect field equals $C$, not
zero. We call $C$ the *floor* of the loss. Denoising score matching has the
same structure, with the score of the noising kernel as the per-sample
quantity and the marginal score as its posterior mean.

No solver appears in this loss, and no trajectory is integrated during
training. The model of [Neural ODEs](#sec_mdl-neural-odes) that was trained
through ten Euler steps hit its targets with ten steps and missed them when
it was integrated more finely: it had fitted a program of ten steps. What
this regression fits is a field, and the number of steps is chosen
afterwards.

#### Score, Noise, and Velocity <a id="sec_mdl-score-velocity-dictionary" name="sec_mdl-score-velocity-dictionary"></a>

The marginal-velocity proposition asks for blobs with known velocities, and
so far we have named none. The first family is one we already own. The
Gaussian paths of the previous section are probability paths of this kind,
and on them the velocity is not a new object. Suppose a network has been
trained to predict the noise, as diffusion models are. Do we need a second
training run to obtain a velocity? We do not. The score, the noise, the
clean point and the velocity are affine functions of one posterior mean, and
a network that has learned the noise has learned the other three.

Condition on a data point, $\mathbf{z} = \mathbf{x}_0$, and take the path

$$
\mathbf{x}_t = \alpha_t\, \mathbf{x}_0 + \sigma_t\, \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

<p align="right">(38.7.4)</p>

<a id="eq_mdl-gaussian-path" name="eq_mdl-gaussian-path"></a>

with smooth coefficients $(\alpha_t, \sigma_t)$, $(\alpha_0, \sigma_0) = (1, 0)$
and $(\alpha_1, \sigma_1) = (0, 1)$. The blob around $\alpha_t \mathbf{x}_0$
has width $\sigma_t$: at $t = 0$ it is the data point, at $t = 1$ the noise.
This is the noising kernel of the previous section, with the noise end
placed at $t = 1$.

Let us start with the smallest case, Gaussian data
$x_0 \sim \mathcal{N}(0, s_0^2)$ in one dimension on the cosine path
$\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$. The
marginal is $\mathcal{N}(0, s_t^2)$ with
$s_t^2 = \alpha_t^2 s_0^2 + \sigma_t^2$, the score is $-x/s_t^2$, and the
velocity is $u_t(x) = (\dot{s}_t/s_t)\, x$: a Gaussian cloud only stretches
or shrinks (Exercise [Kinetic energy of Gaussian paths](#ex_mdl-flow-matching-transport-kinetic-energy)).
With $s_0 = 2$ at $t = \tfrac12$ we get $s_t^2 = 2.5$, and a particle at $x$
has velocity $-0.94\, x$. The field points inward because noising shrinks
this cloud, from width $2$ at $t = 0$ to width $1$ at $t = 1$. A sampler
runs against it and stretches the cloud back to width $2$. With $s_0 = 1$
every $p_t$ is the standard Gaussian and the cloud never moves:
$u \equiv 0$.

**Proposition (score–velocity identity).** *For the Gaussian path
[Eq. 38.7.4](#eq_mdl-gaussian-path), at any $t$ with $\alpha_t, \sigma_t > 0$ and on
$\{p_t > 0\}$, the marginal velocity is an affine function of the marginal
score:*

$$
\mathbf{u}_t(\mathbf{x})
= \frac{\dot{\alpha}_t}{\alpha_t}\, \mathbf{x}
- \left( \sigma_t \dot{\sigma}_t - \sigma_t^2\, \frac{\dot{\alpha}_t}{\alpha_t} \right)
\nabla \log p_t(\mathbf{x}).
$$

<p align="right">(38.7.5)</p>

<a id="eq_mdl-score-velocity" name="eq_mdl-score-velocity"></a>

The velocity is a multiple of the position plus a multiple of the score, and
the schedule alone fixes both multiples. The data enter only through the
score. The bracket in front of the score equals
$\sigma_t^2\, \frac{d}{dt} \log(\sigma_t/\alpha_t)$, which is positive
whenever the ratio of noise to signal is growing, as it is on every path we
use. The identity can then be solved for the score, and each field
determines the other.

**Proof.** We show that both sides are affine in one posterior mean,
$\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$.
Differentiating the path gives the conditional velocity
$\dot{\mathbf{x}}_t = \dot{\alpha}_t \mathbf{x}_0 + \dot{\sigma}_t \boldsymbol{\epsilon}$,
and $\boldsymbol{\epsilon} = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$.
Taking the posterior mean as in [Eq. 38.7.2](#eq_mdl-marginal-velocity),

$$
\mathbf{u}_t(\mathbf{x})
= \frac{\dot{\sigma}_t}{\sigma_t}\, \mathbf{x}
+ \left( \dot{\alpha}_t - \alpha_t\, \frac{\dot{\sigma}_t}{\sigma_t} \right) \hat{\mathbf{x}}_0.
$$

The marginal score is the posterior mean of the scores of the kernels, which
is Tweedie's formula of the previous section. The kernel
$\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ has score
$(\alpha_t \mathbf{x}_0 - \mathbf{x})/\sigma_t^2$, so

$$
\begin{aligned}
\nabla \log p_t(\mathbf{x})
&= \mathbb{E}\left[ \frac{\alpha_t \mathbf{x}_0 - \mathbf{x}}{\sigma_t^2} \,\middle|\, \mathbf{x}_t = \mathbf{x} \right]
= \frac{\alpha_t \hat{\mathbf{x}}_0 - \mathbf{x}}{\sigma_t^2}, \\
\hat{\mathbf{x}}_0 &= \frac{\mathbf{x} + \sigma_t^2\, \nabla \log p_t(\mathbf{x})}{\alpha_t}.
\end{aligned}
$$

Substituting this $\hat{\mathbf{x}}_0$ into the velocity and collecting the
$\mathbf{x}$ and $\nabla \log p_t$ terms gives [Eq. 38.7.5](#eq_mdl-score-velocity).
$\blacksquare$

Two special cases are worth writing out. On a variance-preserving path,
$\alpha_t^2 + \sigma_t^2 = 1$, so
$\sigma_t \dot{\sigma}_t = -\alpha_t \dot{\alpha}_t$ and the coefficient of
the score collapses to $\dot{\alpha}_t/\alpha_t$:
$\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$.
For the variance-preserving SDE of the previous section,
$\alpha_t = \exp\big(-\tfrac12 \int_0^t \beta(s)\, ds\big)$, so
$\dot{\alpha}_t/\alpha_t = -\tfrac12 \beta(t)$ and the velocity is
$-\tfrac12 \beta(t) \big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$.
This is the probability-flow velocity
$\mathbf{f} - \tfrac12 g^2 \nabla \log p_t$ ([The Continuity Equation and the Probability-Flow ODE](#sec_mdl-continuity-equation))
with $\mathbf{f} = -\tfrac12 \beta\, \mathbf{x}$
and $g^2 = \beta$. On this path the flow-matching velocity and the
probability-flow ODE are the same field on the same clock. The cosine path
of the Gaussian example is variance-preserving too, so we can check the
form on it: $\nabla \log p_t = -x/s_t^2$ gives
$\frac{\dot\alpha_t}{\alpha_t}(1 - 1/s_t^2)\, x = \alpha_t \dot{\alpha}_t (s_0^2 - 1)\, x / s_t^2$,
the stretching rate $\dot{s}_t/s_t$ found above.

On the straight path $\alpha_t = 1 - t$, $\sigma_t = t$, which the rest of
the section uses, the identity reads
$\mathbf{u}_t(\mathbf{x}) = -\big(\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})\big)/(1 - t)$.

The same posterior mean underlies the targets that networks are trained on in
practice ([Table: Network targets on a Gaussian path](#tab_mdl-score-noise-velocity)).

Network targets on a Gaussian path. Each row gives the quantity a network predicts, the posterior mean it estimates, and its conversion from the score. The name $\mathbf{v}$-prediction comes from the literature; on the cosine path its target $\alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ is $2/\pi$ times the velocity target.

<a id="tab_mdl-score-noise-velocity" name="tab_mdl-score-noise-velocity"></a>

| Network predicts | Posterior mean | From the score $\mathbf{s} = \nabla \log p_t$ |
| :-- | :-- | :-- |
| score $\mathbf{s}_{\boldsymbol{\theta}}$ | $\nabla \log p_t(\mathbf{x})$ | $\mathbf{s}$ |
| noise $\hat{\boldsymbol{\epsilon}}$ | $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t = \mathbf{x}]$ | $-\sigma_t\, \mathbf{s}$ |
| clean point $\hat{\mathbf{x}}_0$ | $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $(\mathbf{x} + \sigma_t^2\, \mathbf{s})/\alpha_t$ |
| velocity $\mathbf{u}_{\boldsymbol{\theta}}$ | $\mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t = \mathbf{x}]$ | the identity [Eq. 38.7.5](#eq_mdl-score-velocity) |
| $\mathbf{v}$-prediction $\hat{\mathbf{v}}$ | $\mathbb{E}[\alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $-\tfrac{\sigma_t}{\alpha_t}\, \mathbf{x} - \sigma_t\, \tfrac{\alpha_t^2 + \sigma_t^2}{\alpha_t}\, \mathbf{s}$ |

Each row is a $t$-dependent affine function of the same posterior mean, so a
network trained on any row defines all of them. Which row is easiest to learn
is a separate question, about the variance of the training targets at the two
ends of the path (Exercise
[Conditioning of prediction targets](#ex_mdl-flow-matching-transport-target-conditioning)). A noise
predictor is therefore also a velocity field: the samplers of this section
apply to it after the conversion of
[Table: Network targets on a Gaussian path](#tab_mdl-score-noise-velocity).

#### Example: Two Points in One Dimension <a id="subsec_mdl-fm-two-point" name="subsec_mdl-fm-two-point"></a>

Before choosing among paths we work one case to the end. For the two-point
data set of the opening every object so far has a closed form, and the
closed form shows the failure that [Rectified Flow](#sec_mdl-rectified-flow)
repairs. The data are $x_0 = \pm a$ with probability $\tfrac12$ each, with
$a = 2$: the two modes of the chapter's running mixture with their width
removed. The noise is $\epsilon \sim \mathcal{N}(0, 1)$, drawn
independently of $x_0$. We take the Gaussian path with $\alpha_t = 1 - t$
and $\sigma_t = t$, which joins each data point to its noise point by a
straight line at constant speed: $x_t = (1 - t)\, x_0 + t\, \epsilon$, with
velocity $\dot{x}_t = \epsilon - x_0$.

Take the data point as the conditioning variable, $\mathbf{z} = x_0$. Given
$x_0$, the position $x_t$ is $\mathcal{N}((1 - t)\, x_0, t^2)$, a positive
density for $t > 0$, so the marginal-velocity proposition applies.
Eliminating
$\epsilon = (x - (1 - t)\, x_0)/t$ expresses the velocity as a function of
the current position, $u_t(x \mid x_0) = (x - x_0)/t$. Run backward in time,
the particle heads for its data point at the speed that arrives exactly at
$t = 0$.

To average this velocity we need the posterior of $x_0$ at a point $x$. The
posterior odds of $+a$ against $-a$ at $x$ are the ratio of the two Gaussian
densities. In the exponent the terms $x^2$ and $(1 - t)^2 a^2$ cancel and
only the cross term survives, so the odds are
$\exp\big(2 (1 - t)\, a x / t^2\big)$ and the posterior mean is
$\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big((1 - t)\, a x / t^2\big)$. The
marginal velocity is therefore

$$
u_t(x) = \frac{x - a \tanh\!\big(\frac{(1 - t)\, a x}{t^2}\big)}{t}.
$$

<p align="right">(38.7.6)</p>

<a id="eq_mdl-two-point-velocity" name="eq_mdl-two-point-velocity"></a>

Run backward in time, the cloud at $x$ heads for the average of the two
targets, weighted by how plausible each is from $x$, at the speed that
arrives on time. At $(t, x) = (0.5, 0.5)$ the velocity is $-2.86$; at
$(0.7, -1)$ it is $0.97$.
Three properties can be read off [Eq. 38.7.6](#eq_mdl-two-point-velocity), and
[Figure: Two data points at $\pm 2$ and standard Gaussian noise with…](#fig_mdl-dyn-two-point-flow) draws the first two.

* **At $t = 1$ the field is $u_1(x) = x$.** The noise sample carries no
  information about its target, so the posterior mean is the data mean $0$.
  One Euler step from $t = 1$ to $t = 0$, $x \mapsto x - u_1(x)$, sends
  *every* sample to $0$. This holds for any data under independent pairing:
  $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$,
  so one step of the exact field lands on the data mean.
* **The origin first attracts, then repels.** As $t$ falls, a sampler moves
  against $u_t$, so a positive slope at the origin pulls particles toward
  it and a negative slope pushes them away. The slope is
  $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$: $+0.56$ at
  $t = 0.9$, zero at $t^* = 2\sqrt{2} - 2 \approx 0.83$ (the root of
  $(1 - t)\, a^2 = t^2$), $-0.31$ at $t = 0.8$ and $-14$ at $t = 0.5$.
  Particles near $0$ drift toward $0$ until $t$ falls to $t^*$ and leave for
  a mode only later, so the flow chooses a mode late. Far from the origin the
  $\tanh$ saturates and $u_t \approx (x \mp a)/t$, the conditional velocity
  itself.
* **The floor is collected near the noise.** The target $\epsilon - x_0$ has
  mean square $a^2 + 1 = 5$. Of this,
  $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2 \approx 2.0$
  is floor, with
  $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$,
  and the remaining $3.0$ is the mean square of the marginal velocity.
  Nearly all of $C$ comes from $t > 0.5$, where the two blobs overlap and a
  position does not tell which point its particle is bound for. Below
  $t = 0.4$ it does, and only about a thousandth of the floor is collected
  there, although the conditional velocity $(x - x_0)/t$ grows without bound
  (Exercise [Late decisions](#ex_mdl-flow-matching-transport-late-decisions)).

![Two data points at $\pm 2$ and standard Gaussian noise with independent pairing; sampling runs from the noise at $t=1$ (right) to the data at $t=0$ (left). (a) Trajectories of the exact marginal flow over the one-standard-deviation bands of the two conditional blobs: until $t$ falls to $t^*=0.83$ every trajectory moves toward $0$, and those that start near $0$ leave for a mode only below $t\approx 0.6$. (b) The velocity $u_t(x)$ is $x$ at $t=1$, its slope at the origin turns negative and steep as $t$ falls, and it tends to $(x\mp 2)/t$ away from the origin.](img/mdl-dyn-two-point-flow.svg)

<a id="fig_mdl-dyn-two-point-flow" name="fig_mdl-dyn-two-point-flow"></a>

The cell takes the slope at the origin by a finite difference at the three
times of the second property. It then puts the first property to the test,
and asks what more steps would do. It integrates the exact field from
$t = 1$ to $t = 0$ with $1$, $2$, $4$ and $8$ equal Euler steps, starting
from the whole noise law, and prints how much of the mass lands within $0.1$
of a data point, together with the mean of $|x|$ at the end. The noise law is
a fine grid of starting points weighted by the Gaussian density, so nothing
in the output is random.

<a id="mdl-flow-matching-transport-example-two-points-in-one-dimension" name="mdl-flow-matching-transport-example-two-points-in-one-dimension"></a>

```python
a = 2.0                                       # data at -a and +a, noise N(0, 1)
def u_two_point(x, t):                        # closed form of the marginal velocity
    return (x - a * np.tanh((1 - t) * a * x / t**2)) / t

ts = np.array([0.9, 0.8, 0.5])
print('slope at the origin at t = 0.9, 0.8, 0.5:',
      ((u_two_point(1e-6, ts) - u_two_point(-1e-6, ts)) / 2e-6).round(2),
      '   t* =', round(2 * np.sqrt(2) - 2, 4))
x1 = np.linspace(-6, 6, 4001)                 # the noise law N(0, 1), as a weighted grid
w = np.exp(-x1**2 / 2) / np.exp(-x1**2 / 2).sum()
for K in (1, 2, 4, 8):                        # K equal Euler steps from t = 1 to t = 0
    x, ts = x1, np.linspace(1, 0, K + 1)
    for t, t_next in zip(ts[:-1], ts[1:]):
        x = x - (t - t_next) * u_two_point(x, t)
    print(f'{K} Euler step(s): mass within 0.1 of +-a {w @ (abs(abs(x) - a) < 0.1):.3f}, '
          f'mean |x| {w @ abs(x):.2f}')
```

The slopes are those of the formula. After one Euler step no mass at all
lies near a data point, and the mean of $|x|$ is $0$: every sample sits on
the data mean. So the wish of the opening fails at its first test. Every
conditional path is straight, yet the marginal flow is curved, and the one
long step we hoped to take collapses every sample onto the mean.

More steps repair the damage quickly. Two bring a little over a third of the
mass to a data point, four all but about one percent of it, and eight
practically all. So few suffice because the last step of any grid lands on
the posterior mean $a \tanh(\cdot)$, which is $\pm a$ wherever the earlier
steps have moved a particle far enough from the origin (Exercise
[Late decisions](#ex_mdl-flow-matching-transport-late-decisions)). But steps are what
we set out to save. How to pair noise with data so that the flow comes out
straight, and one step is enough, is the subject of
[Rectified Flow](#sec_mdl-rectified-flow).

### Rectified Flow <a id="sec_mdl-rectified-flow" name="sec_mdl-rectified-flow"></a>

#### Straight Paths and Their Crossings <a id="straight-paths-and-their-crossings" name="straight-paths-and-their-crossings"></a>

The two-point example used straight conditional paths. In $d$ dimensions the
same construction pairs a data sample $\mathbf{x}_0$ with a noise sample
$\boldsymbol{\epsilon}$, drawn independently, and joins them by a straight
line traversed at constant speed:

$$
\mathbf{x}_t = (1 - t)\, \mathbf{x}_0 + t\, \boldsymbol{\epsilon},
\qquad
\mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z}) = \dot{\mathbf{x}}_t = \boldsymbol{\epsilon} - \mathbf{x}_0,
\qquad \mathbf{z} = (\mathbf{x}_0, \boldsymbol{\epsilon}).
$$

<p align="right">(38.7.7)</p>

<a id="eq_mdl-rf-path" name="eq_mdl-rf-path"></a>

The conditional velocity does not depend on $t$, and the CFM loss
[Eq. 38.7.3](#eq_mdl-cfm-loss) becomes the **rectified flow** objective
(Liu et al., 2022; Lipman et al., 2022)

$$
\begin{aligned}
\mathcal{L}_{\mathrm{RF}}(\boldsymbol{\theta})
&= \mathbb{E}_{t,\ \mathbf{x}_0 \sim p_0,\ \boldsymbol{\epsilon} \sim p_1} \\
&\quad \left[\, \left\| \mathbf{u}_{\boldsymbol{\theta}}\big( (1 - t) \mathbf{x}_0 + t \boldsymbol{\epsilon},\ t \big)
- (\boldsymbol{\epsilon} - \mathbf{x}_0) \right\|^2 \right].
\end{aligned}
$$

<p align="right">(38.7.8)</p>

<a id="eq_mdl-rf-loss" name="eq_mdl-rf-loss"></a>

Training draws data and noise, interpolates between them, and regresses on
the difference. That is the whole algorithm. Its name looks ahead:
*rectified* means straightened, and straight is what the flow becomes once
the pairing has been repaired. The flow of independent pairs, as we just
saw, is not.

One technical point has to be settled. With Gaussian noise we could
condition on $\mathbf{x}_0$ alone, as in the two-point example, and the
marginal-velocity proposition would apply. Conditioning on the pair is what
lets us change the pairing later, but given the pair, a point sliding along
a line has no density, so the proposition does not apply as stated. Its
conclusion still holds, by the same computation applied to the expectation
$\mathbb{E}\,\varphi(\mathbf{x}_t)$ of a smooth test function $\varphi$
(Exercise [Reflow preserves marginals and can stall](#ex_mdl-flow-matching-transport-reflow-fixed-points)).

Why does the flow bend? Two segments that cross at $(\mathbf{x}, t)$ feed
the posterior mean [Eq. 38.7.2](#eq_mdl-marginal-velocity) two different
directions ([Figure: Three data–noise pairs in one dimension joined by straight segments…](#fig_mdl-dyn-fm-paths)). A function has one value at
each point, so the field averages them. An ODE whose field is Lipschitz in
$\mathbf{x}$ has exactly one trajectory through each point
([Existence and Uniqueness](#sec_mdl-ode-existence-uniqueness)), so two trajectories of the
learned flow can never meet. Where the segments cross, the trajectories bend
away from each other instead.

![Three data–noise pairs in one dimension joined by straight segments (dashed), two pairs of which cross (×). Where segments cross, the marginal velocity averages their directions, so the trajectories of its flow (solid), run from the noise at $t = 1$ to the data at $t = 0$, bend and never meet. Each trajectory ends on a different data point than its own segment, and the trajectories arrive in the order in which they started.](img/mdl-dyn-fm-paths.svg)

<a id="fig_mdl-dyn-fm-paths" name="fig_mdl-dyn-fm-paths"></a>

The goal is a field whose trajectories are straight lines traversed at
constant speed. Such a field is constant along each trajectory, so one Euler
step of any length is exact. The independent pairing is far from this limit.
The loss is minimized by the right field and the pieces are as straight as
pieces can be, so the one thing left to change is which noise point is
joined to which data point.

#### Example: Two Moons <a id="example-two-moons" name="example-two-moons"></a>

The two points had a formula, and the formula said that one step fails. How
many steps does a trained network need, on data that have no formula? We
take the two moons, two interleaved crescents in the plane, train a small
network on them, and count. To count we need a score for samples, and we use
the **squared energy distance** (Szekely & Rizzo, 2013) between laws $P$
and $Q$ with finite first moments,

$$
\mathcal{E}^2(P, Q) = 2\, \mathbb{E}\|X - Y\| - \mathbb{E}\|X - X'\| - \mathbb{E}\|Y - Y'\|,
$$

where $X, X' \sim P$ and $Y, Y' \sim Q$ are independent. It compares the
mean distance between a point of $P$ and a point of $Q$ with the mean
distances within each law. Székely and Rizzo call this expression itself
the energy distance; we call it squared because its square root is the
metric. It is a squared MMD ([Integral Probability Metrics and MMD](34_chapter_mdl-information-theory.md#sec_mdl-ipm-mmd)), and it is zero only
if $P = Q$. We estimate it from two samples by the unbiased U-statistic, and
every score quoted below is this squared distance.

The cell builds the data, standardized to zero mean and unit variance per
coordinate, a held-out sample of $2{,}048$ points, and one noise array
`z_eval` that every later comparison reuses. It then scores two references
against the held-out sample: a fresh sample of the data, and a point mass at
the data mean, which is what one Euler step of the exact field produces.

<a id="score-matching-diffusion-flow-two-moons" name="score-matching-diffusion-flow-two-moons"></a>

```python
def two_moons(n, rng, noise=0.07):
    t = rng.uniform(0.0, np.pi, n)
    m = rng.integers(0, 2, n)                      # which moon
    X = np.stack([np.cos(t) * (1 - 2 * m) + m,
                  np.sin(t) * (1 - 2 * m) + 0.5 * m], axis=1)
    return X + noise * rng.standard_normal((n, 2))

rng = np.random.default_rng()
raw = two_moons(8192, rng)
mu, sd = raw.mean(0), raw.std(0)
moons = (raw - mu) / sd                            # standardized training data
held_out = (two_moons(2048, rng) - mu) / sd
z_eval = rng.standard_normal((2048, 2))            # noise for every comparison

def energy_distance(a, b):                         # squared energy distance, U-statistic
    d = lambda u, v: np.linalg.norm(u[:, None, :] - v[None, :, :], axis=-1)
    n, m = len(a), len(b)
    return (2 * d(a, b).mean() - d(a, a).sum() / (n * (n - 1))
            - d(b, b).sum() / (m * (m - 1)))

print(f'fresh data sample vs held-out: {energy_distance(moons[:2048], held_out):+.4f}')
print(f'point mass at the data mean vs held-out: '
      f'{energy_distance(np.zeros((2048, 2)), held_out):.3f}')
```

Two samples of the same law score within a few thousandths of zero, which
is the resolution of the metric at this sample size. The point mass scores
about $0.9$.

The model is a small tanh network that takes $(\mathbf{x}, t)$ and returns a
velocity; `field` evaluates it. The function `train_rf` takes a sampler of
pairs, so that we can change the pairing later. It returns the network
together with its loss averaged over the last $500$ batches, because single
batches scatter, and over the two coordinates, so the printed value is
$\mathcal{L}_{\mathrm{RF}}/2$.

<a id="score-matching-diffusion-flow-cfm-train" name="score-matching-diffusion-flow-cfm-train"></a>

```python
def make_net():                         # 3 -> 256 -> 256 -> 2, Glorot weights, zero biases
    net = nn.Sequential(nn.Linear(3, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                        nn.Linear(256, 2))
    for layer in net[::2]:
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    return net

def field(net, x, t):                   # the time enters centered, as 2t - 1
    return net(torch.cat([x, 2 * t - 1], 1))

def train_rf(sample_pairs, steps=10000, batch=2048, tail=500):
    """Regress v(x_t, t) on eps - x0 (papers: -(x1 - x0) at time 1 - t).
    Return the net and the mean tail loss."""
    net = make_net()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)   # 3e-3 -> 0
    tail_sum = torch.zeros(())
    for step in range(steps):
        x0, eps = sample_pairs(batch)              # data, noise
        t = torch.rand(batch, 1)
        xt = (1 - t) * x0 + t * eps                # a point on each segment
        loss = ((field(net, xt, t) - (eps - x0))**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step >= steps - tail:
            tail_sum += loss.detach()              # stays on the device
    return net, (tail_sum / tail).item()
```

The first run pairs noise and data independently. By the CFM theorem its
loss cannot reach zero, and where it stops measures how much the segments
cross. The floor $C$ is the conditional variance of
$\boldsymbol{\epsilon} - \mathbf{x}_0$ given $\mathbf{x}_t$, averaged over
$t$. Can we know it before we train? For a finite data set we can, without
any network. Given $\mathbf{x}_t$, the posterior of $\mathbf{x}_0$ puts on
each training point $\mathbf{x}_0'$ a weight proportional to
$\exp\big(-\|\mathbf{x}_t - (1 - t)\, \mathbf{x}_0'\|^2 / 2t^2\big)$. The
target is $\boldsymbol{\epsilon} - \mathbf{x}_0 = (\mathbf{x}_t - \mathbf{x}_0)/t$,
so its conditional variance is the posterior variance of $\mathbf{x}_0$
divided by $t^2$. The function `pairing_floor` averages this quantity over
$4{,}000$ draws of $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ and halves it,
because `train_rf` reports its loss per coordinate.

<a id="mdl-flow-matching-transport-example-two-moons-2" name="mdl-flow-matching-transport-example-two-moons-2"></a>

```python
def pairing_floor(data, rng, m=4000, chunk=500):
    """Floor C of independent pairing, per coordinate: E Var(eps - x0 | x_t) / 2."""
    t = rng.uniform(0, 1, (m, 1))
    xt = (1 - t) * data[rng.integers(0, len(data), m)] + t * rng.standard_normal((m, 2))
    var = []
    for i in range(0, m, chunk):              # posterior of x0 over all training points
        ti, xi = t[i:i + chunk], xt[i:i + chunk]
        d2 = ((xi**2).sum(1, keepdims=True) - 2 * (1 - ti) * xi @ data.T
              + (1 - ti)**2 * (data**2).sum(1))           # |x_t - (1 - t) x0'|^2
        logw = -d2 / (2 * ti**2)
        r = np.exp(logw - logw.max(1, keepdims=True))
        r /= r.sum(1, keepdims=True)
        v = r @ (data**2).sum(1) - ((r @ data)**2).sum(1)  # Var(x0 | x_t), summed
        var.append(v / ti[:, 0]**2)           # eps - x0 = (x_t - x0) / t
    return np.concatenate(var).mean() / 2

print(f'floor of the independent pairing, per coordinate: {pairing_floor(moons, rng):.2f}')
```

The floor is about $1.37$ per coordinate, and the estimate moves in the
second decimal from one draw to the next. A perfect network would stop there.
Ours has two hidden layers of $256$ units and $10{,}000$ steps of $2{,}048$
pairs each to get close.

<a id="mdl-flow-matching-transport-example-two-moons-1" name="mdl-flow-matching-transport-example-two-moons-1"></a>

```python
data = torch.tensor(moons, dtype=torch.float32)
def independent_pairs(n):                       # random data rows, fresh noise
    return data[torch.randint(0, len(data), (n,))], torch.randn(n, 2)

net, plateau = train_rf(independent_pairs)
print(f'CFM loss, mean of the last 500 batches: {plateau:.2f}')
```

The loss settles at about $1.4$ per coordinate, within a few hundredths of
the floor. A loss of $1.4$ therefore does not mean a poor fit. Almost all of
it is the disagreement of crossing segments, which no network can remove. By
the CFM theorem only the excess over the floor is error of the field.

Those few hundredths are not as small as they look, though. The target has
mean square $2$ per coordinate, one each from the noise and the standardized
data, and $1.37$ of it is floor. The field itself therefore has a mean
square of only about $0.6$, and its error is a few percent of that. We
shall meet this error again in the samples.

Sampling integrates $\dot{\mathbf{x}} = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$
from $t = 1$ down to $0$ with Euler's method
([Section 38.2](#sec_mdl-euler-runge-kutta)): $K$ steps of length $1/K$, each of
which subtracts $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)/K$ at
$t = 1, 1 - 1/K, \ldots, 1/K$. The function `euler_path` returns the whole
trajectory, of shape `(steps + 1, n, 2)`; its last row is the sample.

<a id="score-matching-diffusion-flow-cfm-sample" name="score-matching-diffusion-flow-cfm-sample"></a>

```python
@torch.inference_mode()
def euler_path(net, z, steps):
    q = torch.tensor(z, dtype=torch.float32)
    path = [q]
    for k in range(steps):                     # t = 1, 1 - 1/steps, ..., 1/steps
        t = torch.full((len(z), 1), 1 - k / steps)
        q = q - field(net, q, t) / steps
        path.append(q)
    return torch.stack(path).numpy()
```

One step of the exact field would give the point mass that scored $0.9$. For
the trained field, the cell integrates the noise array `z_eval` with
$K = 1, 2, 4, \ldots, 64$ steps and plots the squared energy distance to the
held-out data on log–log axes. The estimate is unbiased, so at the
resolution of the metric it can turn negative; the plot clips it at
$10^{-3}$.

<a id="score-matching-diffusion-flow-steps-quality" name="score-matching-diffusion-flow-steps-quality"></a>

```python
steps_list = [1, 2, 4, 8, 16, 32, 64]
eds = [energy_distance(euler_path(net, z_eval, K)[-1], held_out) for K in steps_list]
print('  '.join(f'{K}: {e:.3f}' for K, e in zip(steps_list, eds)))
d2l.plot(steps_list, np.maximum(eds, 1e-3), 'Euler steps',
         'squared energy distance', xscale='log', yscale='log')
```

One step scores $0.7$ to $0.75$, the same order as the point mass at the
mean ($0.9$): the network has learned, imperfectly, the collapse that the
exact field performs at $t = 1$. Two steps score $0.16$ to $0.19$, four $0.03$
to $0.04$, eight about $0.01$ or less, and from sixteen steps on the score stays
within a few thousandths of zero. The decline is Euler's discretization
error. What remains is the error of the trained field, and it is as small as
the metric can resolve with $2{,}048$ points. More steps help, as they should
for a field fitted without a solver; the field trained through ten Euler
steps in [Neural ODEs](#sec_mdl-neural-odes) got worse when its steps were
refined.

A score is one number, and it is worth looking at what it summarizes. The
next cell draws the samples of $1$, $2$, $8$ and $32$ steps, and beside them
the held-out data.

<a id="score-matching-diffusion-flow-cfm-panels" name="score-matching-diffusion-flow-cfm-panels"></a>

```python
panels = [(f'{K} Euler step(s)', euler_path(net, z_eval, K)[-1]) for K in (1, 2, 8, 32)]
fig, axes = d2l.plt.subplots(1, 5, figsize=(12, 2.6), sharex=True, sharey=True)
for ax, (title, s) in zip(axes, panels + [('held-out data', held_out)]):
    d2l.plot(s[:, 0], s[:, 1], title, fmts=('.',),
             xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), axes=ax)
```

One step gives a blob around the mean and two a slanted band. Eight steps
spread the cloud into two crescents, with many points still strewn between
them. Thirty-two steps clear most of these and draw two separate moons, like
the data in the last panel. Set them beside the data, though, and they are
a little thicker, with a few points left in the gaps. More steps do not
remove them, so these flaws belong to the field and not to the solver:
they are what the few hundredths between the loss and its floor look like.

The score hardly registers these flaws. It compares mean distances between
points, so it reports where the mass lies long before it reports how sharp
the edges are, and a score at the resolution of the metric does not certify
samples as sharp as the data. What more steps do remove is the solver's
error, and by the score that takes sixteen to thirty-two network calls per
sample. This is the cost of the curvature that the independent pairing
builds into the flow.

#### Reflow <a id="subsec_mdl-reflow" name="subsec_mdl-reflow"></a>

The independent pairing is what bends the flow, and the trained model
supplies a better one. Run its ODE from fresh noise and pair each noise
point $\boldsymbol{\epsilon}$ with the endpoint
$\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ at which it arrives.
Trajectories of one flow never cross, so these pairs cross far less than
independent ones. Retraining the same architecture on the new pairs is
called **reflow** (Liu et al., 2022).

Does re-pairing do any harm? It could spoil the endpoint laws, or pair
points that lie farther apart than before. It does neither. How far a
pairing moves its points is measured by its *transport cost*
$\mathbb{E}\, c(\mathbf{x}_1 - \mathbf{x}_0)$, the mean over the pairs of a
convex function $c$ of the displacement, such as its squared length. In the
statement capitals denote random paths: $\mathbf{X}_t$ is the straight
segment of a pair, and $\mathbf{Z}_t$ the trajectory of the flow that starts
from the same noise point.

**Proposition (reflow keeps the marginals and lowers the transport cost).**
*Let the pair $(\mathbf{X}_0, \mathbf{X}_1)$ of a data point and a noise point have finite second moments, let $\mathbf{X}_t = (1 - t) \mathbf{X}_0 + t \mathbf{X}_1$,
let $\mathbf{u}_t$ be the marginal velocity of this straight path, and let
$\mathbf{Z}_t$ solve $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ backward in time from the noise end,
$\mathbf{Z}_1 = \mathbf{X}_1$. Assume that
$\mathbf{X}_t$ has a positive density for every $t > 0$ and that $\mathbf{u}_t$ is
continuously differentiable and Lipschitz in $\mathbf{x}$ with a constant
independent of $t$, so that this flow exists. Then
(i) $\mathbf{Z}_t$ has the law of $\mathbf{X}_t$ for every $t$, in particular $\mathbf{Z}_0 \sim p_0$;
(ii) for every convex function $c$,*

$$
\mathbb{E}\, c(\mathbf{Z}_1 - \mathbf{Z}_0) \;\le\; \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0).
$$

<p align="right">(38.7.9)</p>

<a id="eq_mdl-reflow-cost" name="eq_mdl-reflow-cost"></a>

**Proof.** (i) The law of $\mathbf{X}_t$ satisfies the continuity equation with
$\mathbf{u}_t$, by the marginal-velocity proposition with
$\mathbf{z} = (\mathbf{X}_0, \mathbf{X}_1)$ in the weak form that covers point masses
(Exercise [Reflow preserves marginals and can stall](#ex_mdl-flow-matching-transport-reflow-fixed-points)). The law of
$\mathbf{Z}_t$ satisfies it too, because $\mathbf{Z}_t$ moves with the field $\mathbf{u}_t$.
Both equal $p_1$ at $t = 1$, and two solutions of the continuity equation
with such a field that agree at one time agree at every time. This
uniqueness is the one step we do not prove in full:
[The Probability-Flow ODE](#sec_mdl-probability-flow-ode) gave the argument for smooth positive
densities, where along each trajectory both log-densities change at the rate
$-\nabla \cdot \mathbf{u}_t$, and we use it here without redoing it in the
weak form. (ii) Write the displacement as a time integral and apply Jensen's
inequality twice:

$$
\begin{aligned}
\mathbb{E}\, c(\mathbf{Z}_1 - \mathbf{Z}_0)
&= \mathbb{E}\, c\Big(\int_0^1 \mathbf{u}_t(\mathbf{Z}_t)\, dt\Big)
\le \int_0^1 \mathbb{E}\, c\big(\mathbf{u}_t(\mathbf{Z}_t)\big)\, dt \\
&= \int_0^1 \mathbb{E}\, c\big(\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]\big)\, dt
\le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0).
\end{aligned}
$$

The first inequality is Jensen's inequality for the time average. The
equality uses (i) to replace $\mathbf{Z}_t$ by $\mathbf{X}_t$ and then the definition of the
marginal velocity. The last inequality is the conditional Jensen inequality.
$\blacksquare$

With $c = \|\cdot\|^2$ the last step loses exactly the conditional variance,
so the cost falls at least by the floor of the old pairing:
$\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$.
The floor $C$, a nuisance in training, is the saving that one round of
reflow guarantees. Where no segments cross, the floor is zero and re-pairing
has nothing to gain.

The hypotheses are stronger than our examples allow. For the two points, and
for any finite training set paired independently with Gaussian noise, the
marginal field is Lipschitz on $[\delta, 1]$ for each $\delta > 0$ but not
up to $t = 0$: the slope $-14$ of the two-point field at $t = 0.5$ grows
without bound as $t \to 0$. The proof then covers the flow down to time
$\delta$ only: it gives (i) for $t \ge \delta$, and (ii) in the form
$\mathbb{E}\, c\big((\mathbf{Z}_1 - \mathbf{Z}_\delta)/(1 - \delta)\big) \le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0)$.
The limit $\delta \to 0$ we do not prove, and in this sense the examples
that follow go beyond the proposition.

For the two points the conclusion can be verified directly. A flow in one
dimension preserves order, so one round pairs each noise point $\epsilon$
with $a \operatorname{sign}(\epsilon)$ (Exercise
[One reflow round on two points](#ex_mdl-flow-matching-transport-reflow-two-points)). This pairing
costs $a^2 - 2a\sqrt{2/\pi} + 1 = 1.81$ against $a^2 + 1 = 5$ for the
independent one, and its segments never cross, so the second round has
$C = 0$ and its field is integrated exactly by one Euler step.

For the two moons, the cell draws $8{,}192$ fresh noise points, integrates
the trained model for $32$ steps to obtain their endpoints, and trains a new
network with `train_rf` on these fixed pairs.

<a id="mdl-score-matching-diffusion-flow-one-reflow-round-measured" name="mdl-score-matching-diffusion-flow-one-reflow-round-measured"></a>

```python
eps_pairs = rng.standard_normal((8192, 2))            # noise endpoints, kept
x0_pairs = euler_path(net, eps_pairs, 32)[-1]         # the model's own endpoints
X0, Eps = (torch.tensor(p, dtype=torch.float32) for p in (x0_pairs, eps_pairs))
def model_pairs(n):                                   # the same pairs, never re-paired
    i = torch.randint(0, len(X0), (n,))
    return X0[i], Eps[i]

net2, plateau2 = train_rf(model_pairs)
print(f'reflow loss, mean of the last 500 batches: {plateau2:.4f}')
```

The reflow loss settles below a thousandth, where the first loss
stopped at $1.4$, so the new segments almost never cross. A field without
crossings is nearly constant along its trajectories, and then a few Euler
steps should do. The next cell samples from both models with $1$, $2$ and
$32$ steps from the same noise array.

It also prints the mean squared length of the old and the new pairs, the
cost that the proposition bounds. The old pairs cost $4$: noise and
standardized data each have unit variance in each of two coordinates, and
for independent draws the variances add. The floor of the independent
pairing, summed over the two coordinates, is twice the value printed above,
about $2.75$. For the exact marginal flow the proposition therefore promises
new pairs that cost at most about $1.25$.

<a id="mdl-flow-matching-transport-reflow-1" name="mdl-flow-matching-transport-reflow-1"></a>

```python
for K in (1, 2, 32):
    e1 = energy_distance(euler_path(net, z_eval, K)[-1], held_out)
    e2 = energy_distance(euler_path(net2, z_eval, K)[-1], held_out)
    print(f'{K:2d} Euler step(s): squared energy distance  original {e1:.3f}'
          f'  reflowed {e2:.3f}')
x0_indep = moons[rng.integers(0, len(moons), len(eps_pairs))]
print(f'mean squared pair length: independent {np.mean(np.sum((eps_pairs - x0_indep)**2, 1)):.2f}'
      f', reflowed {np.mean(np.sum((eps_pairs - x0_pairs)**2, 1)):.2f}')
```

One Euler step of the reflowed model scores the same as thirty-two steps of
the original: a thousandth or two at most, the resolution of the metric,
where the original's single step scored about $0.7$. It could not have done
better. The reflowed network was trained to reproduce the original's
$32$-step endpoints, so it inherits the first model's error along with its
samples.

The mean squared length of the pairs drops from $4$ to about $0.3$, far
below the $1.25$ that the bound guarantees. The slack is in the first step of
the proof: Jensen's inequality for the time average is far from tight on the
curved trajectories of the first flow.

Straightness can be measured as well, by the mean distance of each $32$-step
trajectory from the chord joining its two ends.

<a id="mdl-flow-matching-transport-reflow-2" name="mdl-flow-matching-transport-reflow-2"></a>

```python
def chord_gap(P):                                     # P: (steps + 1, n, 2) trajectory
    chord = P[0] + (P[-1] - P[0]) * np.linspace(0, 1, len(P))[:, None, None]
    return np.linalg.norm(P - chord, axis=-1).mean()

print(f'mean distance from the chord: original {chord_gap(euler_path(net, z_eval, 32)):.3f}'
      f', reflowed {chord_gap(euler_path(net2, z_eval, 32)):.3f}')
```

The original trajectories wander about a quarter of a unit from their
chords. They set out toward the mean, where a single Euler step left them,
and turn out to the moons only later. The reflowed ones stay within half a
hundredth of theirs, about fifty times closer, which is why one step suffices. Reflow straightens a
flow, but it does not make it optimal. In more than one dimension a flow can
be straight and crossing-free and still move mass farther than it must.

### Optimal Transport and Straightness <a id="sec_mdl-ot-connection" name="sec_mdl-ot-connection"></a>

#### Couplings and the Wasserstein Distance <a id="couplings-and-the-wasserstein-distance" name="couplings-and-the-wasserstein-distance"></a>

Reflow lowered the transport cost. How low can it go, and is the flow of the
cheapest pairing straight? We restate the vocabulary of
[Optimal Transport and the Wasserstein Distance](34_chapter_mdl-information-theory.md#sec_mdl-optimal-transport). A
**coupling** $\pi$ of $p_0$ and $p_1$ is a joint law of pairs with these
marginals, a plan that says how much mass travels from each source point to
each target point. The **2-Wasserstein distance** is the cost of the
cheapest plan under squared distance,

$$
W_2^2(p_0, p_1) = \min_{\pi \in \Pi(p_0, p_1)}\ \mathbb{E}_{(\mathbf{x}_0, \mathbf{x}_1) \sim \pi}
\left[\, \| \mathbf{x}_1 - \mathbf{x}_0 \|^2 \right],
$$

<p align="right">(38.7.10)</p>

<a id="eq_mdl-w2" name="eq_mdl-w2"></a>

where $\Pi(p_0, p_1)$ is the set of couplings. So $W_2^2$ is the least mean
squared displacement that turns one law into the other.

What does the cheapest plan look like? When one of the two laws has a
density and both have finite second moments, it is unique and it does not
split mass: it is a map from the law with the density. For us that law is
the noise $p_1$, and the map from noise to data is the gradient of a convex
function, the *Brenier map*. This is Brenier's theorem
(Brenier, 1991), which we cite without proof. The data need no density:
the two points have none, and neither has a finite training set such as our
$8{,}192$ moons. On a line the theorem is easy to picture. The derivative of
a convex function of one variable never decreases, so the optimal map keeps
the points in order.

The smallest case is a Gaussian in one dimension, with data
$\mathcal{N}(m, s^2)$, $s > 0$, and noise $\mathcal{N}(0, 1)$. The sorted
pairing sends each quantile to the same quantile, $x_0 = m + s\epsilon$, and
costs $\mathbb{E}(m + s\epsilon - \epsilon)^2 = m^2 + (s - 1)^2$. The
independent pairing costs $\mathbb{E}(\epsilon - x_0)^2 = m^2 + 1 + s^2$. In
one dimension the sorted pairing is optimal for every convex cost: if two
pairs cross, swapping their targets does not increase the cost
(Exercise [One-dimensional transport](34_chapter_mdl-information-theory.md#ex_mdl-divergences-distances-eqref-eq-mdl-w1)d of
[Section 37.4](34_chapter_mdl-information-theory.md#sec_mdl-test-functions-transport)). Hence

$$
W_2^2\big(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)\big) = m^2 + (s - 1)^2 .
$$

<p align="right">(38.7.11)</p>

<a id="eq_mdl-w2-gaussian-1d" name="eq_mdl-w2-gaussian-1d"></a>

The distance separates the cost of shifting the mean from the cost of
stretching the width. Between $\mathcal{N}(0, 4)$ and $\mathcal{N}(0, 1)$ it
is $1$, against $5$ for independent pairs (panels (a) and (b) of
[Figure: Three ways to move a Gaussian](#fig_mdl-dyn-couplings-energy)): the independent pairing spends four
fifths of its cost moving mass past other mass.

This explains where the trajectories of [Figure: Three data–noise pairs in one dimension joined by straight segments…](#fig_mdl-dyn-fm-paths) end.
In one dimension the trajectories of a flow cannot cross, so a flow preserves
order, and the order-preserving pairing is the optimal one. On a line, one
round of reflow therefore reaches optimal transport
(Exercise [One reflow round on two points](#ex_mdl-flow-matching-transport-reflow-two-points)).

In two dimensions, freedom from crossings is not enough. Rotate a standard
Gaussian cloud about the origin by a quarter turn in unit time, with the
field that assigns to the point $(\xi_1, \xi_2)$ the velocity
$\tfrac{\pi}{2}\, (-\xi_2, \xi_1)$. No two
trajectories cross, and the cloud ends where it started, so
$W_2^2(p_0, p_1) = 0$. Yet every particle moves, at speed
$\tfrac{\pi}{2}\|\mathbf{x}\|$. It is a carousel: everyone travels, and the
crowd as a whole goes nowhere (panel (c) of
[Figure: Three ways to move a Gaussian](#fig_mdl-dyn-couplings-energy)).

Straightening the arcs does not cure this. Pair each $\mathbf{x}_0$ with its
quarter turn $\mathbf{R}\mathbf{x}_0$ and join the two by a segment. The
segments $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ never cross,
because that matrix is invertible for every $t$, and each is traversed at
constant speed. So $C = 0$ and reflow leaves the pairing unchanged, yet it
costs $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ against
$W_2^2 = 0$. On a line, crossings are the only way to waste motion. In the
plane a pairing can be straight, crossing-free and still wrong. Brenier's
theorem says what this one lacks. An optimal map is the gradient of a convex
function, and a quarter turn is not the gradient of anything: the derivative
of a gradient is a symmetric matrix, and $\mathbf{R}$ is not symmetric.

![Three ways to move a Gaussian. (a) Independent pairing of data $\mathcal{N}(0,4)$ at $t=0$ with noise $\mathcal{N}(0,1)$ at $t=1$, drawn for ten equally spaced quantile levels ($0.05, 0.15, \ldots, 0.95$): segments cross, and the mean squared displacement is $5$. (b) The sorted pairing $x_0=2\epsilon$ never crosses and costs $1$, the squared Wasserstein distance. (c) A standard Gaussian cloud in the plane, turned by a quarter. The arcs of the rotation (dashed) have kinetic energy $\pi^2/2$. The chords that pair each point with its quarter turn (arrows) are straight, never cross and cost $4$. The cloud ends where it started, so $W_2^2=0$: in two dimensions a straight, crossing-free pairing need not be optimal.](img/mdl-dyn-couplings-energy.svg)

<a id="fig_mdl-dyn-couplings-energy" name="fig_mdl-dyn-couplings-energy"></a>

A pairing records only where each particle ends. How should the motion in
between be charged? Consider one particle that travels from $\mathbf{x}_1$
to $\mathbf{x}_0$ in unit time along some path $\mathbf{x}_t$. By Jensen's
inequality for the time average,

$$
\int_0^1 \|\dot{\mathbf{x}}_t\|^2\, dt
\;\ge\; \Big\| \int_0^1 \dot{\mathbf{x}}_t\, dt \Big\|^2
= \|\mathbf{x}_1 - \mathbf{x}_0\|^2,
$$

with equality only if the velocity is constant. The integral of the squared
speed is smallest on the straight line at constant speed, and it charges for
every detour and every change of pace. Its mean over the particles is the
**kinetic energy** of a flow,
$\int_0^1 \mathbb{E}\|\mathbf{u}_t(\mathbf{x}_t)\|^2\, dt$. The carousel has
kinetic energy $(\pi/2)^2\, \mathbb{E}\|\mathbf{x}\|^2 = \pi^2/2 \approx 4.9$,
all of it wasted.

Kinetic energy also ranks flows with the same endpoints. Take three flows
between data $\mathcal{N}(0, 4)$ and noise $\mathcal{N}(0, 1)$: the straight
flow of the sorted pairing, the marginal flow of straight segments under the
independent pairing, and the cosine path of
[Score, Noise, and Velocity](#sec_mdl-score-velocity-dictionary). Which is cheapest, and does a
flow assembled from straight segments beat one that is not? All three have
Gaussian marginals $\mathcal{N}(0, s_t^2)$, so their velocity is
$(\dot{s}_t/s_t)\, x$ and the kinetic energy is $\int_0^1 \dot{s}_t^2\, dt$
(Exercise [Kinetic energy of Gaussian paths](#ex_mdl-flow-matching-transport-kinetic-energy)). The cell
first checks the two pairing costs, $5$ and $1$, by sorting samples.

<a id="mdl-flow-matching-transport-couplings-and-the-wasserstein-distance" name="mdl-flow-matching-transport-couplings-and-the-wasserstein-distance"></a>

```python
n = 200_000
x0, eps = 2 * rng.standard_normal(n), rng.standard_normal(n)
print(f'data N(0,4), noise N(0,1): independent pairing {np.mean((eps - x0)**2):.2f}, '
      f'sorted pairing {np.mean((np.sort(eps) - np.sort(x0))**2):.3f}')

def kinetic_energy(s, t):                    # marginals N(0, s_t^2): u_t(x) = (s'/s) x
    return np.sum(np.diff(s)**2 / np.diff(t))  # the integral of (ds/dt)^2

t = np.linspace(0, 1, 100_001)
for name, s in [('sorted, straight', 2 - t),
                ('independent, straight', np.sqrt(4 * (1 - t)**2 + t**2)),
                ('cosine path', np.sqrt(1 + 3 * np.cos(np.pi * t / 2)**2))]:
    print(f'{name:22s} kinetic energy {kinetic_energy(s, t):.3f}')
```

The sorted straight flow is cheapest, and its kinetic energy is $W_2^2 = 1$.
The surprise is the order of the other two. The straight segments of the
independent pairing produce a marginal flow that costs $1.86$, more than the
cosine path's $1.23$. Its variance $s_t^2 = 4(1 - t)^2 + t^2$ first shrinks,
as $t$ falls from $1$ to $0.8$, and then grows, so its particles move inward
and back out. Straight conditional segments under the wrong pairing do not
make a straight flow.

#### The Benamou–Brenier Theorem <a id="the-benamoubrenier-theorem" name="the-benamoubrenier-theorem"></a>

The cheapest of the three flows cost exactly $W_2^2$, the cost of the
cheapest pairing. This is no accident of Gaussians. The cheapest flow
between two laws always costs what the cheapest pairing costs, and it is the
flow that carries each pair of that pairing along its segment at constant
speed. This is the deepest fact of the section. It connects the static
problem [Eq. 38.7.10](#eq_mdl-w2), which pairs endpoints, to the objects that flow
matching trains, which are flows.

**Theorem (Benamou–Brenier).** *Let $p_0$ and $p_1$ have finite second
moments, and let one of them, here the noise $p_1$, have a density. Call a
pair $(p_t, \mathbf{u}_t)$ admissible if $\mathbf{u}_t$ is continuously differentiable and Lipschitz in
$\mathbf{x}$ with a constant independent of $t$, and the pair satisfies the
continuity equation with the endpoints $p_0$ and $p_1$.
(i) Every admissible pair has kinetic energy at least $W_2^2(p_0, p_1)$.
(ii) Join the pairs of an optimal coupling by straight segments. If the
marginal velocity of this path is admissible, its kinetic energy is
$W_2^2(p_0, p_1)$, so that, with the minimum over admissible
pairs,* (Benamou & Brenier, 2000)

$$
W_2^2(p_0, p_1)
= \min_{(p_t, \mathbf{u}_t)}\ \int_0^1 \int \| \mathbf{u}_t(\mathbf{x}) \|^2\, p_t(\mathbf{x})\, d\mathbf{x}\, dt .
$$

<p align="right">(38.7.12)</p>

<a id="eq_mdl-benamou-brenier" name="eq_mdl-benamou-brenier"></a>

The condition in (ii) is met, for example, when the Brenier map is a smooth
diffeomorphism whose derivative and inverse derivative are bounded. Without
it the equality still holds, with the minimum taken over weak solutions of
the continuity equation with square-integrable velocity. We do not prove
this general form, and our examples need it: the optimal field for the two
points has slope $1/t$ and is not admissible.

**Proof.** We bound the least kinetic energy by $W_2^2$ from below and from
above. Step II is the lower bound (i), and step III gives (ii).

I. *Every flow defines a coupling.* Let $\mathbf{Z}_t$ solve
$\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ backward in time from
$\mathbf{Z}_1 \sim p_1$.
By the uniqueness fact used in the reflow proposition, $\mathbf{Z}_t \sim p_t$
for every $t$, so $(\mathbf{Z}_0, \mathbf{Z}_1)$ is a coupling of $p_0$ and
$p_1$.

II. *Lower bound.* The cost of this coupling is at least $W_2^2$, and
Jensen's inequality for the time average bounds it by the kinetic energy:

$$
\begin{aligned}
W_2^2(p_0, p_1)
&\le \mathbb{E} \left\| \mathbf{Z}_1 - \mathbf{Z}_0 \right\|^2
= \mathbb{E} \left\| \int_0^1 \mathbf{u}_t(\mathbf{Z}_t)\, dt \right\|^2 \\
&\le \int_0^1 \mathbb{E} \left\| \mathbf{u}_t(\mathbf{Z}_t) \right\|^2 dt
= \int_0^1\!\! \int \|\mathbf{u}_t\|^2\, p_t\, d\mathbf{x}\, dt .
\end{aligned}
$$

III. *Upper bound.* Take an optimal coupling $\pi^\star$ and its straight
interpolation $\mathbf{X}_t = (1 - t)\mathbf{X}_0 + t\mathbf{X}_1$, with
marginal velocity
$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}]$.
By the marginal-velocity proposition in its weak form this pair satisfies
the continuity equation with the right endpoints, and by the conditional
Jensen inequality its kinetic energy is

$$
\int_0^1 \mathbb{E}\big\|\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]\big\|^2\, dt
\le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 = W_2^2(p_0, p_1).
$$

The two bounds meet. $\blacksquare$

What does the theorem say about the model? Train rectified flow on an
optimal pairing and the wish of the opening is granted: the floor is zero,
the exact field is constant along each trajectory, and one Euler step of
length one integrates it without error. Both properties are cases of
equality in the proof, whose two inequalities we met in the reflow
proposition. When the flow of an optimal coupling is admissible it attains
the lower bound, so the inequality in III is an equality for it and the
conditional variance is zero: the segments of an optimal coupling do not
cross. Jensen's inequality in II is tight only if each particle moves at
constant velocity, so every minimizer moves its particles along straight
lines at constant speed. The converse fails, as the quarter turn showed. A
flow can be straight, free of crossings and exact in one step without being
cheapest; it attains $W_2^2$ only if its pairing is optimal as well
(Exercise [Reflow preserves marginals and can stall](#ex_mdl-flow-matching-transport-reflow-fixed-points)).

An optimal coupling is the target, then, and practice has two approximations
to it. Reflow re-pairs by the model. A *minibatch optimal-transport* pairing
(Tong et al., 2023; Pooladian et al., 2023)
needs no trained model: before each training step it re-pairs the noise
and data points of the batch by the assignment of least total squared
distance. Exercise [Minibatch optimal-transport pairing](#ex_mdl-flow-matching-transport-minibatch-ot)
trains the two moons with this pairing and measures what it does to the loss
plateau, to the one-step score and to the length of the pairs. Neither
method finds the optimal coupling of the two laws. A batch plan depends on
the batch. Reflow stops at any pairing without crossings, optimal or not, as
the quarter turn showed, and it inherits the errors of the first model
besides.

### Sampling with a Learned Field <a id="sec_mdl-sampling-learned-dynamics" name="sec_mdl-sampling-learned-dynamics"></a>

Straightening the flow is one way to save network calls. The other is to use
the calls better: a solver of higher order, or steps placed where the path
moves. This is open to a learned score as well as to a learned velocity,
because the probability-flow ODE of
[Scores Across Noise Levels](#sec_mdl-score-based-generative-modeling) turns a score into a
velocity field, and on a variance-preserving path into the very field that
flow matching would learn. A sample costs one field evaluation per solver
stage, and the question is how to use a budget of them. We run one
experiment, on a field with no learning error, so that every error in it is
the solver's.

Heun's method is second order but evaluates the field twice per step. Is it
worth two evaluations? We take the probability-flow ODE with the *exact*
score of the running mixture, components at $\pm 2$ with variance $0.25$,
under the variance-preserving schedule with $\beta(t)$ rising linearly from
$0.1$ to $20$. The cell integrates from $t = 1$ to $t = 0$ with Euler and
with Heun's method ([Section 38.2](#sec_mdl-euler-runge-kutta)), and compares the
endpoints of $8{,}000$ starting points with a Heun solution of $800$ steps.
Both methods get the same budgets of $10$ to $80$ field evaluations (the
row NFE of the printed table, for "number of function evaluations"), spent
on two grids of times: equal steps in $t$, and the *squared* grid
$t_k = (1 - k/K)^2$ for $k = 0, \ldots, K$, whose steps shrink toward the
data end $t = 0$. Heun's error falls like the square of the step and Euler's
like the step, so with enough evaluations Heun must win. Are ten enough?

<a id="score-matching-diffusion-flow-euler-vs-heun" name="score-matching-diffusion-flow-euler-vs-heun"></a>

```python
bmin, bmax = 0.1, 20.0
beta_fn = lambda t: bmin + t * (bmax - bmin)            # VP noise schedule
abar_fn = lambda t: np.exp(-(bmin * t + 0.5 * (bmax - bmin) * t**2))
def score_vp(q, t, means=(-2.0, 2.0), var=0.25):        # exact mixture score
    a = abar_fn(t)
    v = a * var + (1 - a)
    w = np.stack([np.exp(-(q - np.sqrt(a) * m)**2 / (2 * v)) for m in means])
    return (w * np.stack([(np.sqrt(a) * m - q) / v
                          for m in means])).sum(0) / w.sum(0)
def pf_ode(q, t):                                       # probability-flow ODE
    return -0.5 * beta_fn(t) * (q + score_vp(q, t))
def solve(q, ts, heun=False):                           # steps along grid ts
    for t1, t2 in zip(ts[:-1], ts[1:]):
        h, d1 = t2 - t1, pf_ode(q, t1)
        q = q + 0.5 * h * (d1 + pf_ode(q + h * d1, t2)) if heun else q + h * d1
    return q
grids = {'uniform': lambda K: np.linspace(1, 0, K + 1),     # equal steps in t
         'squared': lambda K: np.linspace(1, 0, K + 1)**2}  # dense near t = 0
z = rng.standard_normal(8000)
ref = solve(z, grids['uniform'](800), heun=True)        # fine reference
nfes = [10, 20, 40, 80]                                 # Heun: n // 2 steps
errs = {f'{m}, {g}': [np.abs(solve(z, grid(n // k), k == 2) - ref).mean()
                      for n in nfes]
        for g, grid in grids.items() for m, k in (('Euler', 1), ('Heun', 2))}
print(f'{"NFE":16s}' + ''.join(f'{n:8d}' for n in nfes))
for name, e in errs.items():
    print(f'{name:16s}' + ''.join(f'{v:8.4f}' for v in e))
d2l.plot(nfes, list(errs.values()), 'field evaluations', 'mean endpoint error',
         legend=list(errs), xscale='log', yscale='log')
```

On the uniform grid the orders show in the rates. Each doubling of the
budget divides Euler's error by about two and Heun's by a factor that grows
from about three toward four. At equal cost, though, Heun loses at $10$
evaluations (about $0.08$ against Euler's $0.04$) and at $20$ (nearly
$0.03$ against $0.02$), and leads only from $40$. On the squared grid Heun
wins at every budget, and at $10$ evaluations its error, about $0.03$, is
below Euler's on either grid. Euler moves the other way: the squared grid
more than doubles its error. On this field, at small budgets, the grid
decides which solver wins.

How can a first-order method beat a second-order one? The endpoint error is
a sum of signed step errors, and signed errors can cancel. The next cell
measures how much. It takes the error of the $k$-th coarse step, started
from a point of the exact path, and multiplies it by the sensitivity of the
endpoint to a displacement at that time, read off a neighboring trajectory
of the exact flow. The product $c_k$ is the step's contribution to the
endpoint error, to first order. The cell prints two tables: the share
$|\sum_k c_k| / \sum_k |c_k|$ that survives the summation, and the total
$\sum_k |c_k|$ before any cancellation, averaged over the starting points.
Its last line says how much of each path's length lies between $t = 1$ and
$t = 0.5$.

<a id="mdl-flow-matching-transport-solver-order-at-equal-cost-1" name="mdl-flow-matching-transport-solver-order-at-equal-cost-1"></a>

```python
def exact_path(q, ts):                  # fine Heun path, and the gain dx(0)/dx(t)
    qs = [np.stack([q, q + 1e-6])]      # the path and a close neighbor
    for t1, t2 in zip(ts[:-1], ts[1:]):
        qs.append(solve(qs[-1], [t1, t2], heun=True))
    qs = np.array(qs)
    return qs[:, 0], (qs[-1, 1] - qs[-1, 0]) / (qs[:, 1] - qs[:, 0])

def step_errors(ts, qs, gain, steps, heun):   # c_k, shape (steps, starting points)
    j = np.arange(0, len(ts), (len(ts) - 1) // steps)    # coarse nodes
    return np.array([gain[b] * (solve(qs[a], ts[[a, b]], heun) - qs[b])
                     for a, b in zip(j[:-1], j[1:])])   # step error, carried to 0

paths = {g: exact_path(z, grid(400)) for g, grid in grids.items()}   # 400 fine steps
cs = {f'{m}, {g}': [step_errors(grids[g](400), qs, gain, n // k, k == 2) for n in nfes]
      for g, (qs, gain) in paths.items() for m, k in (('Euler', 1), ('Heun', 2))}
stats = {'surviving share': (lambda c: np.abs(c.sum(0)).mean() / np.abs(c).sum(0).mean(), '.2f'),
         'total of |c_k|': (lambda c: np.abs(c).sum(0).mean(), '.4f')}   # sum_k |c_k|
for title, (stat, fmt) in stats.items():
    print(f'{title:16s}' + ''.join(f'{n:8d}' for n in nfes))
    for name, c in cs.items():
        print(f'{name:16s}' + ''.join(f'{stat(c_n):8{fmt}}' for c_n in c))
d = np.abs(np.diff(paths['uniform'][0], axis=0))    # |fine step| along each path
share = (d[:200].sum(0) / d.sum(0)).mean()           # first 200 steps: t from 1 to 0.5
print(f'share of the path length covered by t = 0.5: {share:.2f}')
```

By $t = 0.5$ the paths have covered less than a tenth of their length,
because for most of that time the noised law is close to $\mathcal{N}(0, 1)$,
whose score cancels the drift. Equal steps in $t$ use half the budget on
that tenth, which is the reason for trying a crowded grid at all.

The shares explain Euler's lead. On equal steps only about an eighth of
Euler's step errors survives in the endpoint, at every budget, against more
than half of Heun's. Before cancellation Euler's step errors are the larger
ones: its totals in the second table are more than twice Heun's at every
budget. Had as large a share of them survived, Euler would have lost
everywhere. Its lead is cancellation, a property of this field on this grid
and not of the method. The squared grid takes it away: about a third of
Euler's step errors survives there, and a quarter to two fifths of Heun's.

Surprisingly, this is nearly all that the squared grid changes. The totals
hardly notice the grid. For Heun at $10$ evaluations the total is $0.13$ on
equal steps and $0.125$ on the squared grid, and the two stay within a few
percent of each other at every budget. Euler's total is even smaller on the
squared grid, by about a seventh at $10$ evaluations and a tenth at $80$,
and yet its endpoint error more than doubles. So crowding the steps made the
step errors only a little smaller in total. What it changed is how much of
them cancels, to Heun's gain and Euler's loss. The squared grid is cruder
than it looks: its step at time $t$ is about $2\sqrt{t}$ times the equal
step, shorter below $t = 1/4$ and longer above.

Samplers for image models crowd their steps toward the data as well, and
they tune how much by measurement (Karras et al., 2022), as
[Section 17.5](23_chapter_diffusion-models.md#sec_diffusion-samplers) describes. Our tables show why they
have to measure: a comparison of solvers on one grid is a statement about
that grid.

Two questions stay open. Nobody knows how to find the optimal pairing
cheaply in high dimension; reflow and batch re-pairing only approach it.
And the question the chapter began with, how few steps a model can take, is
still answered by trial for each new field: the number of steps and their
placement are tuned, not derived. [Chapter 17](23_chapter_diffusion-models.md#chap_diffusion) takes up both
questions for images.

### Summary <a id="summary-7" name="summary-7"></a>

The path from noise to data can be chosen. The velocity that realizes it is
the posterior mean of the velocities of per-sample paths, so conditional
flow matching trains it by least squares, with a loss floor $C$ that
measures how much those paths disagree. Every model of this section and the
previous one is trained this way: it fits a conditional mean of a per-sample
quantity that is known in closed form, and it samples with a solver. On a
Gaussian path the score, the noise and the velocity are affine in one
posterior mean, so one network can be read as any of them. Straight
conditional paths give a curved flow wherever segments cross; reflow
re-pairs noise with the flow's own endpoints, does not increase the
transport cost, and on the two moons lets one Euler step match thirty-two.
The cost cannot fall below the squared Wasserstein distance, the least
kinetic energy of any flow between the endpoints, which straight
constant-speed motion attains only under an optimal pairing. How many steps
a field needs also depends on where they are placed, because the grid
decides how much of the step errors cancels. On the exact field of the
running mixture, Heun's method loses to Euler below about $40$ evaluations
on a uniform grid and wins at every budget on a grid crowded toward the
data.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_mdl-score-matching-diffusion-flow-stochastic-interpolants" name="ex_mdl-score-matching-diffusion-flow-stochastic-interpolants"></a>**Stochastic interpolants.** ● Albergo et al. (2023)
   write the paths of this section and of the previous one as
   $\mathbf{x}_t = a_t \mathbf{x}_0 + b_t \mathbf{x}_1 + c_t \mathbf{w}$,
   where $(\mathbf{x}_0, \mathbf{x}_1)$ is drawn from a coupling of $p_0$
   and $p_1$, $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ is
   independent of both, and the smooth schedules satisfy $a_0 = b_1 = 1$ and
   $a_1 = b_0 = c_0 = c_1 = 0$. With a Gaussian $p_1$ the diffusion and
   rectified-flow paths are the one-sided case $c \equiv 0$; the latent term
   $c_t \mathbf{w}$ serves two-sided paths between arbitrary $p_0$ and $p_1$.
    1. Take $\mathbf{z} = (\mathbf{x}_0, \mathbf{x}_1, \mathbf{w})$ in the
       marginal velocity [Eq. 38.7.2](#eq_mdl-marginal-velocity). Show that it is
       $\mathbb{E}[\dot{a}_t \mathbf{x}_0 + \dot{b}_t \mathbf{x}_1 + \dot{c}_t \mathbf{w} \mid \mathbf{x}_t = \mathbf{x}]$,
       and write the corresponding CFM loss [Eq. 38.7.3](#eq_mdl-cfm-loss).
    1. Give schedules that recover rectified flow [Eq. 38.7.7](#eq_mdl-rf-path)
       and the cosine path, whose data and noise coefficients are
       $\cos \tfrac{\pi t}{2}$ and $\sin \tfrac{\pi t}{2}$, both with
       independent endpoints and $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. For $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$, independent
       endpoints, and $c_t > 0$, show that the interpolant has the same
       marginal velocity as the interpolant with $c \equiv 0$ and
       $\sqrt{b_t^2 + c_t^2}$ in place of $b_t$.
    1. For $c_t > 0$, show that
       $\nabla \log p_t(\mathbf{x}) = -\mathbb{E}[\mathbf{w} \mid \mathbf{x}_t = \mathbf{x}] / c_t$.
       What does interior noise provide when $p_1$ is an arbitrary
       distribution rather than a Gaussian?

1. <a id="ex_mdl-flow-matching-transport-late-decisions" name="ex_mdl-flow-matching-transport-late-decisions"></a>**Late decisions.** Take the two-point example with data $\pm a$.
    1. Give the point $+a$ the weight $w$ and the point $-a$ the weight
       $1 - w$. Repeat the derivation of [Eq. 38.7.6](#eq_mdl-two-point-velocity)
       and show that the posterior mean becomes
       $a \tanh\big((1 - t)\, a x/t^2 + \tfrac12 \log\tfrac{w}{1 - w}\big)$.
       Where does one Euler step from $t = 1$ to $t = 0$ land now?
    1. For equal weights, show that
       $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$
       and that, as $t$ falls, the origin turns from attracting to repelling
       at $t^* = \tfrac12\big(\sqrt{a^4 + 4a^2} - a^2\big)$, which is
       $2\sqrt{2} - 2 \approx 0.83$ for $a = 2$. How does $t^*$ behave as
       $a \to \infty$ and as $a \to 0$? Interpret both limits.
    1. Show that away from the origin the slope $\partial_x u_t$ tends to
       $1/t$, and that an Euler step from $t = h$ down to $t = 0$ lands
       exactly on $\pm a$ from any point where the $\tanh$ is saturated.
       Which part of the flow, then, limits a fixed-step solver, and at which
       times?
    1. The floor is
       $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2$ with
       $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$.
       Show that $C \le a^2 + 1$. Then explain why the times near $t = 0$
       contribute almost nothing to $C$ although the conditional velocity
       $(x - x_0)/t$ is unbounded there. Use the fact that the density of
       $x_t$ near $0$ is of order $e^{-(1 - t)^2 a^2/2t^2}/t$.

1. <a id="ex_mdl-flow-matching-transport-kinetic-energy" name="ex_mdl-flow-matching-transport-kinetic-energy"></a>**Kinetic energy of Gaussian paths.**
    1. Show that if $p_t = \mathcal{N}(0, s_t^2)$ in one dimension, the
       velocity $u_t(x) = (\dot{s}_t/s_t)\, x$ satisfies the continuity
       equation, and that its kinetic energy is $\int_0^1 \dot{s}_t^2\, dt$.
       Why does a Gaussian cloud need no other velocity?
    1. For data $\mathcal{N}(0, 4)$ and noise $\mathcal{N}(0, 1)$, write
       down $s_t$ for the three flows of the cell: the straight flow of the
       sorted pairing, the marginal flow of straight segments under the
       independent pairing, and the cosine path. Show that the first two
       kinetic energies are exactly $1$ and $5 - \pi$.
    1. Repeat the independent pairing for data $\mathcal{N}(0, 1)$. Show
       that its marginal flow has kinetic energy $2 - \pi/2 \approx 0.43$
       although $W_2^2 = 0$. Which pairing costs nothing, and what is its
       flow?

1. <a id="ex_mdl-flow-matching-transport-reflow-two-points" name="ex_mdl-flow-matching-transport-reflow-two-points"></a>[code] **One reflow round on two points.** Take data $\pm a$, noise
   $\mathcal{N}(0, 1)$, the independent pairing, and the marginal flow
   [Eq. 38.7.6](#eq_mdl-two-point-velocity) of the two-point example.
    1. Using the order-preservation proposition of
       [Order Preservation on the Line](#subsec_mdl-flow-order) and symmetry, show that
       the flow map from $t = 1$ to $t = 0$ is
       $\epsilon \mapsto a \operatorname{sign}(\epsilon)$, so one reflow
       round produces the sorted pairing.
    1. Show that its cost is $a^2 - 2a\sqrt{2/\pi} + 1$, about $1.81$ for
       $a = 2$, against $a^2 + 1 = 5$ for the independent pairing, and
       explain why this cost is $W_2^2$.
    1. Show that the reflowed segments $(1 - t)\, a \operatorname{sign}(\epsilon) + t\, \epsilon$
       never cross, so that the floor of the second round is $C = 0$, and
       write down its field. Is one Euler step of it exact?
    1. Integrate the closed-form field with RK4 from $20{,}000$ Gaussian
       draws at $t = 1$ down to $t = 10^{-3}$ (the slope of the field grows
       like $1/t$, so stop short of $0$), and check the endpoints and the
       cost.
    1. The floor of the independent pairing is $C \approx 2.03$ for $a = 2$.
       Compute it by quadrature from the formula in part (d) of Exercise
       [Late decisions](#ex_mdl-flow-matching-transport-late-decisions), and find the
       time above which $99\%$ of it is collected. Check the bound
       $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$ of the
       reflow proposition. How much slack does it leave here?

1. <a id="ex_mdl-flow-matching-transport-minibatch-ot" name="ex_mdl-flow-matching-transport-minibatch-ot"></a>[code] **Minibatch optimal-transport pairing.** Replace
   `independent_pairs` by a sampler that draws its batch in blocks of $256$
   noise points and $256$ data points and re-pairs each block by the
   assignment of least total squared distance
   (`scipy.optimize.linear_sum_assignment` on the $256 \times 256$ cost
   matrix), and train with `train_rf`.
    1. Report the loss plateau, the squared energy distance at $1$, $2$,
       $8$ and $32$ steps, and the mean squared pair length before and after
       re-pairing. Compare with the independent pairing and with reflow.
    1. Show that a re-paired noise point is still a standard Gaussian draw
       and a re-paired data point is still a draw from the data, so the
       marginal field still carries $p_1$ to $p_0$.
    1. Explain why the batch pairing is not an optimal coupling of the two
       distributions, and what happens as the block size grows. Which of
       the two re-pairing methods needs a trained model, and which inherits
       its errors?

1. <a id="ex_mdl-flow-matching-transport-target-conditioning" name="ex_mdl-flow-matching-transport-target-conditioning"></a>**Conditioning of prediction targets.** Take the Gaussian path
   [Eq. 38.7.4](#eq_mdl-gaussian-path) with one-dimensional data
   $x_0 \sim \mathcal{N}(0, 1)$ and the cosine path.
    1. Compute, as functions of $t$, the variances of the sampled training
       targets in [Table: Network targets on a Gaussian path](#tab_mdl-score-noise-velocity): the conditional
       score $-\epsilon/\sigma_t$, the noise $\epsilon$, the clean point
       $x_0$, the velocity $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$,
       and the $\mathbf{v}$-target $\alpha_t \epsilon - \sigma_t x_0$.
       Which blow up, and at which end of the path?
    1. A network trained on the noise outputs $\hat{\epsilon}$ with error
       $\delta$. Show that the implied clean point
       $(x - \sigma_t \hat{\epsilon})/\alpha_t$ carries the error
       $\sigma_t \delta/\alpha_t$, and that the noise implied by a clean-point
       prediction with error $\delta$ carries $\alpha_t \delta/\sigma_t$.
       At which end of the path is each amplified?
    1. Show that on the cosine path the velocity target equals $\pi/2$
       times the $\mathbf{v}$-target, so that $\mathbf{v}$-prediction is velocity prediction,
       and that the velocity implied by a noise prediction carries the error
       $\pi\delta/(2\alpha_t)$. Which parameterizations keep the error bounded
       at both ends?
    1. The conversions of [Table: Network targets on a Gaussian path](#tab_mdl-score-noise-velocity) hold for
       any data. Check [Eq. 38.7.5](#eq_mdl-score-velocity) numerically on the
       mixture $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$
       on the cosine path at $t = 0.4$. On a grid of points $x$, compute the
       marginal velocity once as the posterior mean of
       $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$, weighting each
       component by its posterior probability, and once from the score of
       the noised mixture. The two should agree to rounding error. Which
       numbers in the computation change when the mixture weights become
       $0.8$ and $0.2$, and which do not?

1. <a id="ex_mdl-flow-matching-transport-reflow-fixed-points" name="ex_mdl-flow-matching-transport-reflow-fixed-points"></a>**Reflow preserves marginals and can stall.**
    1. Prove part (i) of the reflow proposition in detail for the straight
       path, whose conditional laws are point masses. For a smooth test
       function $\varphi$ with compact support, show that
       $\frac{d}{dt}\mathbb{E}\,\varphi(\mathbf{X}_t) = \mathbb{E}\big[\nabla\varphi(\mathbf{X}_t) \cdot \mathbf{u}_t(\mathbf{X}_t)\big]$,
       which is the continuity equation in weak form. Where is the tower
       property used, and where the Lipschitz hypothesis?
    1. Let $\pi_k$ be the pairing after $k$ rounds. Show that
       $\mathbb{E}_{\pi_k}\|\mathbf{x}_1 - \mathbf{x}_0\|^2$ is non-increasing
       and bounded below by $W_2^2$, hence convergent.
    1. Show that if a round changes nothing, $\pi_{k+1} = \pi_k$, then $C = 0$
       for $\pi_k$. Identify the fixed point in one dimension.
    1. In two dimensions pair each $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
       with $\mathbf{R}\mathbf{x}_0$, where $\mathbf{R}$ is the quarter-turn
       rotation. Show that the segments
       $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ never cross
       (the matrix is invertible for every $t$, because its eigenvalues are
       $(1 - t) \pm \mathrm{i}\, t$), so that $C = 0$ and reflow changes
       nothing, while the cost is
       $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ against
       $W_2^2 = 0$. For which matrices $\mathbf{A}$ is the linear map
       $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ the gradient of a convex
       function, and hence an optimal pairing of
       $\mathcal{N}(\mathbf{0}, \mathbf{I})$ with its image?

1. <a id="ex_mdl-flow-matching-transport-stochastic-sampler" name="ex_mdl-flow-matching-transport-stochastic-sampler"></a>[code] **A stochastic sampler for a flow-matching model.** ●
    1. On the straight path $\alpha_t = 1 - t$, $\sigma_t = t$, invert
       [Eq. 38.7.5](#eq_mdl-score-velocity) to get
       $\nabla \log p_t(\mathbf{x}) = -\big(\mathbf{x} + (1 - t)\, \mathbf{u}_t(\mathbf{x})\big)/t$.
    1. Show that for every $g \ge 0$ the SDE
       $d\mathbf{X} = \big[\mathbf{u}_t(\mathbf{X}) - \tfrac12 g^2 \nabla \log p_t(\mathbf{X})\big] dt + g\, d\bar{\mathbf{W}}$,
       integrated from $t = 1$ down to $t = 0$ with a Brownian motion
       $\bar{\mathbf{W}}$ that runs backward in time, has the marginals
       $p_t$. Substitute $\tau = 1 - t$, write the Fokker–Planck equation in
       $\tau$, and use $\nabla \cdot (p \nabla \log p) = \Delta p$. Why does
       the score term enter with a minus sign here? A trained velocity field
       therefore defines a family of stochastic samplers.
    1. Implement the sampler with Euler–Maruyama for the trained two-moons
       field, with $g \in \{0, \tfrac12, 1\}$ and $K \in \{8, 32, 128\}$
       steps. Evaluate the score at $t = 1, 1 - 1/K, \ldots, 1/K$ only,
       because it is singular at $t = 0$, and report the squared energy
       distance of each run. Which $g$
       needs the fewest steps for a given quality, and does noise help at
       $K = 8$?
    1. Repeat for the reflowed field. Explain, from the straightness of its
       trajectories, why no one-step stochastic sample can match its one-step
       deterministic sample.

[Discussions](https://d2l.discourse.group/t/36869)

## Further Reading <a id="sec_mdl-dynamics-further-reading" name="sec_mdl-dynamics-further-reading"></a>

Seven sections took us from the trajectory of one point to a flow that turns
noise into data, and they passed a good many questions without stopping.
Which stochastic integral describes the noise in a physical system? What
becomes of the adjoint when the model is itself an SDE? Each entry below
takes up one such question and says where its answer is.

The practice of diffusion models
belongs to [Chapter 17](23_chapter_diffusion-models.md#chap_diffusion) and its further reading
([Further Reading](23_chapter_diffusion-models.md#sec_diffusion-further-reading)), so a method treated there gets a
pointer and no more. What remains is mathematics. We would read three
entries first: exponential integrators, one reason a diffusion sampler gets
by with few steps; Wasserstein gradient flows, which say what a diffusing
density descends; and Schrödinger bridges, the stochastic counterpart of an
optimal pairing. The rest answer questions a reader may or may not have. A
reader who stops at [Section 38.7](#sec_mdl-flow-matching-transport) misses nothing
that the rest of the book uses.

### Solvers <a id="solvers" name="solvers"></a>

#### Exponential Integrators <a id="exponential-integrators" name="exponential-integrators"></a>

The probability-flow ODE of the VP process with a learned score
([Scores Across Noise Levels](#sec_mdl-score-based-generative-modeling)),
$\dot{\mathbf x}=-\tfrac12\beta\,\mathbf x-\tfrac12\beta\,\mathbf s_{\boldsymbol\theta}(\mathbf x,t)$,
is semilinear: a linear term known in closed form plus a learned part. A
Runge--Kutta step discretizes both, so the linear term adds to its error
and, through the stability limit of [Stiffness and Implicit Methods](#sec_mdl-stiffness-implicit),
bounds its step, however smooth the learned part is. That is a waste, since
the linear term can be solved. An exponential integrator treats the learned
part as the input of a driven linear equation
([Linear Systems with an Input](#subsec_mdl-ode-driven-linear)): the variation-of-constants formula
carries the state through the linear term exactly, and only the integral of
the learned part is approximated.

Hold the learned part fixed over the step and the result is the zero-order
hold of that subsection, with the network's output as the input. The step
would be exact if that output did not change, and it is of first order
because it does. The chapter has taken this step once without the name:
dividing by $\sqrt{\bar\alpha_t}$ in [Deterministic Sampling and Guidance](#sec_mdl-ddim-guidance) removed
the linear term, and DDIM holds the noise prediction fixed over a stride.
DDIM is the exponential integrator of first order.

The samplers of this family differ in which output they hold (the score, the
noise prediction or the prediction of the clean point) and in which clock.
Methods of higher order replace the constant by a polynomial through several
predictions. Hochbruck & Ostermann (2010) survey the theory. The
diffusion samplers built on it include DEIS (Zhang & Chen, 2023) and
DPM-Solver (Lu et al., 2022). The second is the subject of
Exercise [A second-order sampler in log-SNR](23_chapter_diffusion-models.md#ex_samplers-dpm-solver) of
[Section 17.5](23_chapter_diffusion-models.md#sec_diffusion-samplers), and its successors are listed in
[Further Reading](23_chapter_diffusion-models.md#sec_diffusion-further-reading). For an SDE the same idea gives the
exponential Euler--Maruyama step of Exercise
[Exact transitions of linear SDEs](#ex_mdl-sdes-exact-vp-discretization) of [Section 38.4](#sec_mdl-sdes).

#### Geometric Integration and Leapfrog <a id="geometric-integration-and-leapfrog" name="geometric-integration-and-leapfrog"></a>

On a frictionless oscillator forward Euler gains energy at every step and
backward Euler loses it, so in a long run the first flies off and the second
comes to rest. A method of higher order only postpones this. *Geometric
integration* asks something else of a method: that it preserve a structure
of the exact flow, whether or not it follows the flow closely. A
*symplectic* method, such as symplectic Euler or leapfrog, preserves area in
the plane of position and momentum, as the exact flow does (with more
coordinates the area becomes a volume).

Backward error analysis then shows that such a method follows, up to an
error that is exponentially small in $1/h$, the exact flow of a slightly
different energy. Its error in the true energy therefore stays bounded over
very long times instead of growing with the horizon. Exercise
[Symplectic Euler and splitting](#ex_mdl-odes-solvers-symplectic-euler) of
[Section 38.2](#sec_mdl-euler-runge-kutta) finds the different energy for
symplectic Euler on the oscillator: its level sets are ellipses close to the
circles of the true one. Gradient descent has the same analysis with a loss
in place of the energy, and the term it adds to the loss is the implicit
gradient regularizer of Barrett & Dherin (2021) (Exercise
[Implicit gradient regularization](#ex_mdl-odes-solvers-implicit-gradient-regularization) of the same
section). Hairer et al. (2006) develop the theory.

Leapfrog is also the integrator inside Hamiltonian Monte Carlo
(Duane et al., 1987; Neal, 2011). This sampler proposes a
distant move by simulating a frictionless particle whose potential energy is
the negative log-density of the target, and accepts or rejects it by the
Metropolis rule ([Markov Chain Monte Carlo](33_chapter_mdl-probability-statistics.md#sec_mdl-bayes-mcmc)). The move can be accepted
because the energy error of leapfrog stays bounded. And since a leapfrog
step is reversible and preserves volume, the rule compares two energies and
needs no Jacobian.

### Continuous-Time Models <a id="continuous-time-models" name="continuous-time-models"></a>

#### Flows with Cheap Determinants <a id="flows-with-cheap-determinants" name="flows-with-cheap-determinants"></a>

Discrete normalizing flows restrict each layer so that the determinant of
its Jacobian is cheap, and [Continuous Normalizing Flows](#sec_mdl-continuous-normalizing-flows)
named the usual restriction, a triangular Jacobian, without saying how a
layer comes by one. A coupling layer (Dinh, 2014; Dinh, 2017)
leaves half of the coordinates unchanged and shifts and scales the other
half by functions of the first. Its Jacobian is triangular, and the layer is
inverted by a subtraction and a division. One layer changes only half of the
state, so many are stacked, and the halves trade places from layer to layer.

An invertible residual network (Behrmann et al., 2019)
restricts something else. A residual block is an Euler step
([Neural ODEs](#sec_mdl-neural-odes)), and a branch whose Lipschitz constant is
below one makes that step invertible, as the flow of a Lipschitz field is
([The Flow Map](#subsec_mdl-ode-flow-map)). The Jacobian keeps its general shape,
and its log-determinant is estimated by the power series of Exercise
[Log-determinant of a residual step](#ex_mdl-odes-solvers-residual-logdet) of
[Section 38.3](#sec_mdl-neural-odes-cnf).
Papamakarios et al. (2021) survey the families and what
each gives up.

#### Reversible Solvers and Regularized Flows <a id="reversible-solvers-and-regularized-flows" name="reversible-solvers-and-regularized-flows"></a>

The adjoint method of [The Adjoint Method](#sec_mdl-adjoint-method) saves memory by
rebuilding the forward states on the way back, and a contracting flow
amplifies the rounding error of that reconstruction. Rebuilding has a second
error, which needs no contraction. A backward step of the solver is close to
the inverse of a forward step but is not the inverse. The states that come
back are therefore not the ones that went out, and the gradient is not that
of the computation that was run. A reversible solver is built so that each
step can be undone algebraically, which removes this second error. Rounding
is still amplified, so for a stiff field checkpointing remains the safer
choice; Kidger (2022) (ch. 5) compares the two.

A flow trained by likelihood has no reason to be cheap to integrate: the
likelihood depends on where each point ends up, not on the route it took.
Finlay et al. (2020) therefore penalize the kinetic
energy $\int\mathbb{E}\|\mathbf f_{\boldsymbol\theta}\|^2\,dt$ during
training. Between two fixed endpoints the straight path at constant speed
has the least kinetic energy, so the penalty straightens the paths, and a
solver crosses a straight path in few steps. Flow matching pursues the same
goal through its straight regression targets and the pairing of noise with
data ([Optimal Transport and Straightness](#sec_mdl-ot-connection)).

#### Latent and Controlled Differential Equations <a id="latent-and-controlled-differential-equations" name="latent-and-controlled-differential-equations"></a>

The chapter's models map an initial state to a final one. A time series,
such as a patient's record, arrives at irregular times, and a model of it
should take in each observation as it comes. A latent ODE
(Rubanova et al., 2019) does half of this. It encodes the
observations into one initial state and decodes the trajectory at any set of
times, so an observation that arrives afterwards cannot change the course.

A neural controlled differential equation
(Kidger et al., 2020) lets every observation act. It drives
the state by the interpolated data path $\mathbf X_t$ itself,
$d\mathbf z=\mathbf f_{\boldsymbol\theta}(\mathbf z)\,d\mathbf X_t$, with a
matrix-valued $\mathbf f_{\boldsymbol\theta}$. The equation has the form of
an SDE with the data in place of the Brownian path, but the interpolated
path is smooth, so the integral is the ordinary one. Its Euler step,
$\mathbf z_{n+1}=\mathbf z_n+\mathbf f_{\boldsymbol\theta}(\mathbf z_n)(\mathbf X_{n+1}-\mathbf X_n)$,
is a recurrent network that reads the increments of the data.

#### Transformers as Interacting Particles <a id="transformers-as-interacting-particles" name="transformers-as-interacting-particles"></a>

A residual network moves one state by Euler steps
([Neural ODEs](#sec_mdl-neural-odes)). A transformer moves all the tokens of a
sequence at once, and attention makes the velocity of each token depend on
where the others are. The tokens are particles that interact.
Geshkovski et al. (2023) study this system in an
idealized model, in which layer normalization keeps every token on the unit
sphere, and show that the tokens gather into clusters as depth grows. The
one difference from the chapter is that the field depends on the density it
moves, so the continuity equation is no longer linear in the density.

### Noise <a id="noise" name="noise"></a>

#### Wasserstein Gradient Flows <a id="wasserstein-gradient-flows" name="wasserstein-gradient-flows"></a>

A point on a gradient flow descends its loss
([Gradient Descent as a Solver](#sec_mdl-gd-as-solver)). The density of a diffusion also moves
deterministically, by the Fokker--Planck equation. Does it descend anything?
It does when the drift is a gradient, $\mathbf f=-\nabla V$, and $g$ is
constant. The density then descends the free energy
$\mathcal F(p)=\int Vp\,d\mathbf x+\tfrac{g^2}2\int p\log p\,d\mathbf x$.
The first term is the mean potential energy, which is lowest when all the
mass sits at the bottom of $V$. The second is the negative entropy, which is
lowest when the mass is spread out. The drift serves the first and the noise
the second, and the two balance at the stationary density, which is
proportional to $e^{-2V/g^2}$.

Steepest descent depends on how distance is measured, and here the distance
between two densities has to be the Wasserstein-2 distance, which measures
the cost of transporting one into the other. The backward Euler step of
[Gradient Descent as a Solver](#sec_mdl-gd-as-solver) shows where the distance enters: for a convex
loss it minimizes
$\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$. The JKO
scheme (Jordan et al., 1998) is this step with densities in
place of points and the cost of transport in place of the squared distance,
$p_{k+1}=\arg\min_p\,\mathcal F(p)+\tfrac1{2\eta}W_2^2(p,p_k)$. As
$\eta\to0$ its steps converge to the solution of the Fokker--Planck
equation.

Langevin dynamics is the case to remember. Its drift is half the score of
its target and its noise has $g=1$ ([Sampling with a Score](#sec_mdl-langevin-sampling)).
Write $p_\infty$ for the target, to keep $p$ for the density of the cloud.
Then $V=-\tfrac12\log p_\infty$, and the free energy is
$\tfrac12D_{\textrm{KL}}(p\,\|\,p_\infty)$. A cloud of Langevin particles
runs gradient descent on its KL divergence to the target, with distance
measured by transport. This is why transport, from the continuity equation
to Benamou--Brenier (Benamou & Brenier, 2000), keeps reappearing in the
chapter.

#### Physical Noise and the Wong--Zakai Theorem <a id="physical-noise-and-the-wong-zakai-theorem" name="physical-noise-and-the-wong-zakai-theorem"></a>

[The Itô Integral](#sec_mdl-ito-integral) defines the Itô integral with the left
endpoint and notes that the midpoint rule, which defines the Stratonovich
integral, keeps the ordinary chain rule. Which of the two describes a
physical system? The noise in a physical system is not a Brownian path. It
has a short memory and a smooth path, and for a smooth path there is only
one integral, the ordinary one. Wong & Zakai (1965) proved that as such
paths approach a Brownian path, the solutions of the ordinary equations
converge to the Stratonovich solution. In one dimension the Stratonovich
reading of $dX=f\,dt+g\,dW$ is the Itô equation with the drift
$f+\tfrac12g\,\partial_xg$.

The two readings agree for the additive noise of diffusion models. For
multiplicative noise they differ, and the theorem says how to choose. An
equation that idealizes smooth physical noise is read as Stratonovich. A
model built in discrete time, whose coefficient cannot see the increment it
multiplies, is read as Itô, and a step of stochastic gradient descent is of
this kind.

#### Stochastic Gradient Descent as an SDE <a id="stochastic-gradient-descent-as-an-sde" name="stochastic-gradient-descent-as-an-sde"></a>

Gradient descent is forward Euler on the gradient flow
([Gradient Descent as a Solver](#sec_mdl-gd-as-solver)). Of what is stochastic gradient descent the
discretization? A minibatch gradient is the full gradient plus noise, with a
covariance $\boldsymbol\Sigma$ that shrinks as $1/B$ with the batch size
$B$. Li et al. (2017) propose the SDE
$d\boldsymbol\theta=-\nabla\mathcal L\,dt+\sqrt{\eta}\,\boldsymbol\Sigma^{1/2}d\mathbf W$.
Take an Euler--Maruyama step of length $\eta$. It multiplies the noise
coefficient by another $\sqrt\eta$, and the result is one step of stochastic
gradient descent with learning rate $\eta$.

The learning rate therefore appears twice, as the length of the step and
inside the noise. When $\boldsymbol\Sigma$ is the same multiple
$c\,\mathbf I$ of the identity everywhere, the free energy above applies
with $V=\mathcal L$ and $g^2=\eta c$, which weighs the entropy against the
loss. In this sense the learning rate is a temperature. On a quadratic loss
the iterates settle into the stationary Gaussian of an OU process
([The Ornstein--Uhlenbeck Process](#sec_mdl-ornstein-uhlenbeck)), whose variance grows with the ratio
$\eta/B$. Mandt et al. (2017) use this to run stochastic
gradient descent as an approximate posterior sampler. The model needs small
learning rates and nearly Gaussian gradient noise, and both assumptions can
fail in practice.

#### Neural SDEs <a id="neural-sdes" name="neural-sdes"></a>

What becomes of the adjoint when the learned model is itself an SDE, with a
learned drift and a learned noise amplitude $g$? It becomes a backward SDE
driven by the same Brownian path, which must be stored or regenerated from
its random seed (Li et al., 2020). The loss changes as well. The
output of such a model is random, so one endpoint cannot be compared with
one target. The training signal is a divergence between the laws of whole
paths, or a discriminator that compares them (Kidger, 2022).

Girsanov's theorem (Oksendal, 2003) gives this divergence in closed
form for two processes with the same $g$ and the drifts $\mathbf f$ and
$\mathbf f'$. The KL divergence between their path laws is the KL divergence
between their starting laws plus
$\tfrac12\int\mathbb{E}\|\mathbf f-\mathbf f'\|^2/g^2\,dt$, with the
expectation over paths of the first process. The condition on $g$ cannot be
dropped: two processes with different $g$ can be told apart from a single
path, by its quadratic variation ([Quadratic Variation](#sec_mdl-quadratic-variation)),
and the KL divergence between their path laws is infinite.

The laws of the endpoints cannot differ by more than the laws of the paths,
by the data-processing inequality of
[Data Processing](34_chapter_mdl-information-theory.md#subsec_mdl-f-div-data-processing). Applied to the exact and the
learned reverse drift of a diffusion model, Girsanov's formula therefore
gives the likelihood bound that Exercise
[Score error and likelihood](#ex_mdl-score-matching-diffusion-flow-likelihood-bound) of
[Section 38.6](#sec_mdl-score-matching-diffusion-flow) derives without path laws.

### Learned Generators <a id="learned-generators" name="learned-generators"></a>

Most of what follows the chapter in this direction is taught in
[Chapter 17](23_chapter_diffusion-models.md#chap_diffusion). Prediction targets, loss weightings and schedules
are in [Section 17.6](23_chapter_diffusion-models.md#sec_diffusion-design-space), where the logarithm of the
signal-to-noise ratio, $-2\log\bar\sigma_t$ in the notation of
[Deterministic Sampling and Guidance](#sec_mdl-ddim-guidance), orders the choices
(Kingma et al., 2021). Generation in one or a few steps is
in [Section 17.8](23_chapter_diffusion-models.md#sec_diffusion-few-step). Four topics lie beyond both chapters.

#### Sliced Score Matching <a id="sliced-score-matching" name="sliced-score-matching"></a>

[Learning the Score](#sec_mdl-score-matching) set implicit score matching aside for the
cost of its trace, and mentioned a way out that it did not take:
Hutchinson's estimate, one vector--Jacobian product per random direction.
Trained with that estimate, the method is called sliced score matching
(Song et al., 2019). It learns the score of the data themselves,
with no noise level to choose. A diffusion model has no use for this
advantage. It needs the scores of the noised data at every level, and
denoising score matching delivers those without a trace, which is why
denoising became the standard.

#### Score Error and Sampling Error <a id="score-error-and-sampling-error" name="score-error-and-sampling-error"></a>

Nearly every sampler of the chapter ran on an exact score, and a trained
score is exact nowhere. How good must it be? Good on average, and no more.
Chen et al. (2023) bound the total variation between the data
and the output of the discretized reverse SDE by a sum of three terms, and
the chapter has met each of them alone. The distance of $p_T$ from the
Gaussian at which the sampler starts decays like $e^{-T}$, and the
discretization error grows with the dimension and falls with the step;
[Time Reversal](#sec_mdl-time-reversal) measured both. The third term is the root
mean squared error of the score under the noised data, which is what a
denoising loss measures above its floor. The theorem says that nothing else
enters, and it asks little: a finite second moment of the data and Lipschitz
scores of the noised densities. A single mode is not required, so the two
modes that defeated Langevin dynamics in [Sampling with a Score](#sec_mdl-langevin-sampling)
are covered.

#### Schrödinger Bridges and Entropic Transport <a id="schrodinger-bridges-and-entropic-transport" name="schrodinger-bridges-and-entropic-transport"></a>

In 1931 Schrödinger asked a question about particles. A cloud that diffuses
freely is seen in one shape now and in another, improbable one later: what
is the most likely way it got there? For a large cloud of independent
particles the probability of seeing the cloud follow some other law of paths
falls exponentially, at a rate given by the KL divergence of that law from
the free diffusion. The answer is therefore the law of paths that is closest
in KL divergence to the free diffusion among those with the two given
marginals. It is called the *Schrödinger bridge*.

Set the bridge beside the minibatch pairing of
[Optimal Transport and Straightness](#sec_mdl-ot-connection). That pairing is an exact assignment on each
batch, and the generator it trains is an ODE. The bridge pairs its two ends
by the plan of entropy-regularized optimal transport, computed by the
Sinkhorn iterations of [Entropic Regularization and Sinkhorn Iterations](34_chapter_mdl-information-theory.md#subsec_mdl-sinkhorn)
(Cuturi, 2013; Peyre & Cuturi, 2019), and its generator is an SDE. As the
noise of the free diffusion shrinks, the plan tends to an optimal one.

Set beside a diffusion model, the bridge is the harder problem. A diffusion
model fixes its forward process, learns only the reverse, and reaches its
prior only approximately. The bridge joins two given laws in finite time, so
both directions must be learned. DeBortoli et al. (2021)
fit forward and backward diffusions in alternation, and the first round of
the alternation is the training of a diffusion model.
Albergo et al. (2023) reach both kinds of generator, ODE
and SDE, without solving a bridge problem. Take samples $\mathbf x_0$ and
$\mathbf x_1$ of any two distributions and an independent Gaussian
$\mathbf w$. The path $a_t\mathbf x_0+b_t\mathbf x_1+c_t\mathbf w$, with
$c_t$ zero at both ends, has marginals that an ODE or a family of SDEs can
generate (Exercise
[Stochastic interpolants](#ex_mdl-score-matching-diffusion-flow-stochastic-interpolants) of
[Section 38.7](#sec_mdl-flow-matching-transport)).

#### Straight Couplings and Optimal Couplings <a id="straight-couplings-and-optimal-couplings" name="straight-couplings-and-optimal-couplings"></a>

A pairing that reflow leaves unchanged has straight paths that do not cross,
and in more than one dimension it need not be optimal. The example of
[Optimal Transport and Straightness](#sec_mdl-ot-connection) pairs each point of a Gaussian cloud with
its quarter turn. The segments never cross, and they cost $4$ where
$W_2^2=0$. What that pairing has and an optimal one lacks is rotation. The
velocity field of an optimal flow is a gradient
(Benamou & Brenier, 2000), and a field that turns a cloud about the
origin is not.

Liu (2022) therefore restricts the velocity field to a gradient
$\nabla\phi_t$ and argues that the pairings this restricted reflow leaves
unchanged are the optimal ones. The statement needs more than it assumes.
Hertrich et al. (2025) prove it when the cloud in transit
covers all of space at every time, and give counterexamples in which the
cloud consists of separate pieces. So the restriction does not settle the
question that
[Optimal Transport and Straightness](#sec_mdl-ot-connection) left: how to find an optimal pairing by
training alone.

### General Dynamics and Generative Flow Resources <a id="general-dynamics-and-generative-flow-resources" name="general-dynamics-and-generative-flow-resources"></a>

One warning before opening the references below: the MIT notes and course, the
Flow Matching Guide, and the two flow-matching papers run time from noise at
$0$ to data at $1$, whereas this chapter runs it the other way
([Figure: One clock and the papers' clock](#fig_mdl-dyn-time-conventions)).

**Books and lecture notes**

- [Nonlinear Dynamics and Chaos — Steven Strogatz](https://www.stevenstrogatz.com/books/nonlinear-dynamics-and-chaos-with-applications-to-physics-biology-chemistry-and-engineering): a geometric introduction to flows, fixed points and their stability, the material of [Section 38.1](#sec_mdl-odes-solvers).
- [On Neural Differential Equations — Patrick Kidger (2022)](https://arxiv.org/abs/2202.02435): the book-length treatment of neural ODEs, controlled and stochastic differential equations, with the adjoint machinery of [Section 38.3](#sec_mdl-neural-odes-cnf) laid out in full and advice on choosing among the solvers of [Section 38.2](#sec_mdl-euler-runge-kutta).
- [Applied Stochastic Differential Equations — Särkkä & Solin](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf): an application-minded treatment of Itô calculus, SDEs and the Fokker--Planck equation for [Section 38.4](#sec_mdl-sdes) and [Section 38.5](#sec_mdl-fokker-planck-probability-flow); the authors provide the full PDF.
- [Stochastic Differential Equations: An Introduction with Applications — Bernt Øksendal](https://link.springer.com/book/10.1007/978-3-642-14394-6): a rigorous reference for Brownian motion, the Itô integral and existence theory, behind [Section 38.4](#sec_mdl-sdes).
- [Numerical Solution of Stochastic Differential Equations — Kloeden & Platen](https://link.springer.com/book/10.1007/978-3-662-12616-5): the reference on Euler--Maruyama, Milstein and higher-order schemes and their strong and weak orders, for the simulation part of [Section 38.4](#sec_mdl-sdes).
- [An Introduction to Flow Matching and Diffusion Models (MIT 6.S184 lecture notes) — Holderrieth & Erives](https://diffusion.csail.mit.edu/docs/lecture-notes.pdf): self-contained notes that derive diffusion and flow matching from SDEs and the continuity equation, companions to [Section 38.6](#sec_mdl-score-matching-diffusion-flow) and [Section 38.7](#sec_mdl-flow-matching-transport).

**Courses and tutorials**

- [MIT 6.S184: Generative AI with Stochastic Differential Equations](https://diffusion.csail.mit.edu/): lectures, slides and labs that build a diffusion model from first principles, following the route of [Section 38.5](#sec_mdl-fokker-planck-probability-flow) to [Section 38.7](#sec_mdl-flow-matching-transport); openly licensed.
- [Understanding Diffusion Models: A Unified Perspective — Calvin Luo (2022)](https://arxiv.org/abs/2208.11970): derives the variational and score-based views of diffusion side by side, for [Section 38.6](#sec_mdl-score-matching-diffusion-flow).
- [Flow Matching Guide and Code — Lipman et al. (2024)](https://arxiv.org/abs/2412.06264): a detailed reference on flow matching for [Section 38.7](#sec_mdl-flow-matching-transport), paired with the [`facebookresearch/flow_matching`](https://github.com/facebookresearch/flow_matching) PyTorch library.

**Foundational papers**

- [Neural Ordinary Differential Equations — Chen et al. (NeurIPS 2018)](https://arxiv.org/abs/1806.07366): parameterizes a network's dynamics as an ODE and trains it with the adjoint method, as in [Section 38.3](#sec_mdl-neural-odes-cnf).
- [Generative Modeling by Estimating Gradients of the Data Distribution — Song & Ermon (NeurIPS 2019)](https://arxiv.org/abs/1907.05600): score-based generation with denoising score matching and annealed Langevin sampling, for [Section 38.6](#sec_mdl-score-matching-diffusion-flow).
- [Denoising Diffusion Probabilistic Models — Ho, Jain & Abbeel (NeurIPS 2020)](https://arxiv.org/abs/2006.11239): the discrete-time DDPM formulation that [Section 38.6](#sec_mdl-score-matching-diffusion-flow) reads as a discretized SDE.
- [Score-Based Generative Modeling through SDEs — Song et al. (ICLR 2021)](https://arxiv.org/abs/2011.13456): unifies score matching and diffusion as forward and reverse SDEs and introduces the probability-flow ODE of [Section 38.5](#sec_mdl-fokker-planck-probability-flow).
- [Denoising Diffusion Implicit Models — Song, Meng & Ermon (ICLR 2021)](https://arxiv.org/abs/2010.02502): the deterministic sampler of [Section 38.6](#sec_mdl-score-matching-diffusion-flow), which reuses a trained DDPM with fewer steps.
- [Flow Matching for Generative Modeling — Lipman et al. (ICLR 2023)](https://arxiv.org/abs/2210.02747): simulation-free training of continuous flows by regressing conditional vector fields, the method of [Section 38.7](#sec_mdl-flow-matching-transport).
- [Flow Straight and Fast: Rectified Flow — Liu, Gong & Liu (ICLR 2023)](https://arxiv.org/abs/2209.03003): straight interpolation paths and reflow for few-step sampling, for [Section 38.7](#sec_mdl-flow-matching-transport).

**Blogs and visual explainers**

- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/): the author's walkthrough connecting score matching, Langevin dynamics and the SDE picture of [Section 38.6](#sec_mdl-score-matching-diffusion-flow), with figures.
- [What are Diffusion Models? — Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): a survey of diffusion from DDPM through score SDEs and guidance, updated through 2024, for [Section 38.6](#sec_mdl-score-matching-diffusion-flow).
- [Perspectives on Diffusion — Sander Dieleman](https://sander.ai/2023/07/20/perspectives.html): shows how a diffusion model is at once a denoiser, a score estimator, a reverse-SDE solver and a flow, the dictionary of [Score, Noise, and Velocity](#sec_mdl-score-velocity-dictionary).
- [The Annotated Diffusion Model — Hugging Face](https://huggingface.co/blog/annotated-diffusion): a line-by-line PyTorch implementation of DDPM that connects the mathematics of [Section 38.6](#sec_mdl-score-matching-diffusion-flow) to runnable code.

[Discussions](https://d2l.discourse.group/t/36870)
