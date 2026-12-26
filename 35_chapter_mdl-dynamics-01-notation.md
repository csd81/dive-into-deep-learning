# Dynamics: Differential Equations and Generative Flows — Part 1 of 8

Part 1 of 8 of [Dynamics: Differential Equations and Generative Flows](35_chapter_mdl-dynamics.md).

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
| $\mathbf x\_0$ | state at $t=0$: the start of a trajectory; for a noising process, a data point | [Section 38.1](#sec_mdl-odes-solvers) |
| $\mathbf f(\mathbf x,t)$ | vector field of an ODE; drift of an SDE | [Section 38.1](#sec_mdl-odes-solvers); [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes) |
| $\Phi\_t$; $\Phi\_{s\to t}$ | flow map, $\Phi\_t(\mathbf x\_0)=\mathbf x(t)$; the map from the state at time $s$ to the state at time $t$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $L$ | Lipschitz constant of $\mathbf f$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $T$ | final time (horizon) | [Section 38.1](#sec_mdl-odes-solvers) |
| $\mathbf A$; $\lambda\_j=a\_j+\mathrm i\\,b\_j$; $\mathbf V$, $\boldsymbol\Lambda$ | matrix of a linear field $\dot{\mathbf x}=\mathbf A\mathbf x$; its eigenvalues; matrix of eigenvectors, diagonal matrix of eigenvalues | [Section 38.1](#sec_mdl-odes-solvers) |
| $\lambda$ | an eigenvalue of $\mathbf A$ or of a Jacobian; for the reverse-time samplers, the multiple $\lambda g$ of the noise amplitude that they inject | [Section 38.1](#sec_mdl-odes-solvers); [Section 38.5](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck-probability-flow) |
| $\mathbf K$ | matrix $\left(\begin{smallmatrix}0&-1\\\\1&0\end{smallmatrix}\right)$ of the rotation $\dot{\mathbf x}=\mathbf K\mathbf x$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $\mathbf J$ | Jacobian of $\mathbf f$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $\mathbf x^\star$ | fixed point of a field, $\mathbf f(\mathbf x^\star)=\mathbf 0$; for a gradient flow, a critical point of the loss | [Section 38.1](#sec_mdl-odes-solvers) |
| $\mathbf u(t)$, $\mathbf B$ | an input and its matrix, in $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $h$, $t\_n=nh$, $\mathbf x\_n$ | step size (written $\Delta t$ in [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes) and [Section 38.5](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck-probability-flow)), time grid, state at $t\_n$ (exact, or a solver's iterate) | [Section 38.1](#sec_mdl-odes-solvers); [Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta) |
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | exact step with the input held over $h$, $\mathbf x\_{n+1}=\bar{\mathbf A}\mathbf x\_n+\bar{\mathbf B}\mathbf u\_n$ | [Section 38.1](#sec_mdl-odes-solvers) |
| $R(z)$, $z=h\lambda$ | stability function of a solver | [Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta) |
| $\varepsilon\_n$ | global error $\lVert\mathbf x\_n-\mathbf x(t\_n)\rVert$ | [Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta) |
| $\mathcal L$, $\eta$, $\mathbf H$ | loss, learning rate, Hessian | [Section 38.1](#sec_mdl-odes-solvers); [Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta) |
| $N$ | number of steps to the final time: solver steps $n=1,\ldots,N$ with $Nh=T$ (the first two sections write $n$ for this number as well); in [Section 38.6](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-matching-diffusion-flow) also the noise levels $t=1,\ldots,N$ of DDPM | [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf) |
| $\boldsymbol\theta$ | network parameters | [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf) |
| $\mathbf a(t)$ | adjoint state | [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf) |
| $p\_t$ | density of the state at time $t$ | [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf) |
| $\boldsymbol\epsilon$ | in [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf), the random probe of the trace estimator; from [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes) on, standard Gaussian noise, as in $\mathbf x\_t=\alpha\_t\mathbf x\_0+\sigma\_t\boldsymbol\epsilon$, which [Section 38.7](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#sec_mdl-flow-matching-transport) also writes $\mathbf x\_1$, the noise endpoint | [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf); [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes) |
| $\mathbf X\_t$ ($X\_t$ in one dimension) | state of a stochastic process at time $t$, a random variable; $\mathbf x$ is a value it takes | [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes) |
| $\mathbf W\_t$ | Brownian motion | [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes) |
| $g$, $g(t)$; $\mathbf G$ | noise amplitude of an SDE (its diffusion coefficient), constant or varying in time; noise matrix | [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes) |
| $\theta$ | rate of the OU process $dX=-\theta X\\,dt+g\\,dW$; in the scalar example of [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf), the parameter of $\dot x=\theta x$ | [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf); [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes) |
| $\alpha\_t$, $\sigma\_t$ | mean factor and standard deviation of $\mathbf X\_t$ given $\mathbf X\_0$; $\sigma\_t$ is the noise level | [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes) |
| $\phi$ | a smooth function of the state: the function in Itô's lemma and the test function behind the Fokker--Planck equation (elsewhere an angle) | [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes) |
| $\psi$ | a smooth scalar field, in the vector-calculus preliminaries | [Section 38.5](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck-probability-flow) |
| $\mathbf s\_t=\nabla\log p\_t$; $\mathbf s\_{\boldsymbol\theta}$ | score; learned score | [Section 38.5](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck-probability-flow); [Section 38.6](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-matching-diffusion-flow) |
| $\mathbf u\_t$; $\mathbf u\_{\boldsymbol\theta}$ | velocity that transports $p\_t$ (the probability-flow velocity), unrelated to the input $\mathbf u(t)$; learned velocity | [Section 38.5](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck-probability-flow); [Section 38.7](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#sec_mdl-flow-matching-transport) |
| $\mathbf j$ | probability current | [Section 38.5](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck-probability-flow) |
| $\bar t=T-t$ | reversed clock | [Section 38.5](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck-probability-flow) |
| $w\_k$, $r\_k(\mathbf x)$, $v\_k$ | mixture weights, responsibilities, component variances | [Section 38.5](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck-probability-flow) |
| $\beta(t)$; $\beta\_t$, $\bar\alpha\_t$ | rate of the variance-preserving SDE; noise schedule of DDPM, about $\beta(t)$ times the step (written $\beta\_k$ in [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes)), and its running product $\bar\alpha\_t=\prod\_{s\le t}(1-\beta\_s)$, which is our $\alpha\_t^2$ | [Section 38.4](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-sdes); [Section 38.6](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-matching-diffusion-flow) |
| $\bar{\mathbf x}\_t$, $\bar\sigma\_t$ | DDIM coordinates: the rescaled point $\mathbf x\_t/\sqrt{\bar\alpha\_t}$ and its ratio of noise to signal $\sqrt{(1-\bar\alpha\_t)/\bar\alpha\_t}$ | [Section 38.6](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-matching-diffusion-flow) |
| $w(t)$; $\gamma$ | weight of noise level $t$ in the loss; guidance scale | [Section 38.6](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-matching-diffusion-flow) |
| $\pi$ | coupling: a joint law of pairs of data and noise, also called a pairing | [Section 38.7](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#sec_mdl-flow-matching-transport) |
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
space model ([Section 12.4](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_ssm)) and the convergence of a training run are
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
the derivative in time. Its solution from $x(0)=x\_0$ is

$$
x(t)=e^{-t}x\_0,
$$

as differentiating shows: $\dot x=-e^{-t}x\_0=-x$. Each unit of time
multiplies the distance to the origin by $e^{-1}\approx0.37$.

Next comes *rotation*. In the plane, let the velocity be the position
turned by a right angle,

$$
\dot{\mathbf x}=\mathbf K\mathbf x,
\qquad
\mathbf K=\begin{pmatrix}0&-1\\\\1&0\end{pmatrix},
$$

that is $\dot x\_1=-x\_2$ and $\dot x\_2=x\_1$. The velocity is perpendicular to
the position, because $\mathbf x^\top\mathbf K\mathbf x=-x\_1x\_2+x\_2x\_1=0$, so
the length of $\mathbf x$ never changes:

$$
\frac{d}{dt}\\|\mathbf x\\|^2=2\\,\mathbf x^\top\dot{\mathbf x}
=2\\,\mathbf x^\top\mathbf K\mathbf x=0 .
$$

A point moves on a circle, and since its speed $\\|\mathbf K\mathbf x\\|$
equals its radius $\\|\mathbf x\\|$ it turns at one radian per unit of time:
one revolution takes $2\pi$.

Adding half of the decay to the rotation gives the equation that serves as
the running example of this section and the next two,

$$
\dot{\mathbf x}=\mathbf A\mathbf x,
\qquad
\mathbf A=-\tfrac12\mathbf I+\mathbf K
=\begin{pmatrix}-0.5&-1\\\\1&-0.5\end{pmatrix}.
$$

The rotation part does not change the length and the decay part shrinks it:
$\tfrac{d}{dt}\\|\mathbf x\\|^2=2\mathbf x^\top\mathbf A\mathbf x
=-\\|\mathbf x\\|^2$. This is the decay equation again, now for the squared
length, so $\\|\mathbf x(t)\\|^2=e^{-t}\\|\mathbf x\_0\\|^2$ and
$\\|\mathbf x(t)\\|=e^{-t/2}\\|\mathbf x\_0\\|$. A point loses length at rate
$\tfrac12$ while it turns at unit speed: it spirals into the origin
(Figure: An ODE as a velocity field). The eigenvalues of $\mathbf A$ are
$-0.5\pm\mathrm i$. Their real part, $-\tfrac12$, gives the decay and their
imaginary part, $\pm1$, the angular speed. This is no accident:
[Linear ODEs and Stability](#sec_mdl-linear-odes-stability) shows that every linear equation of
this kind is a sum of decays, growths and rotations, one for each eigenvalue.

![An ODE as a velocity field. The faint grid arrows are the field $\mathbf{f}(\mathbf{x})=\mathbf{A}\mathbf{x}$ with $\mathbf{A}=\left(\begin{smallmatrix}-0.5&-1\\\\1&-0.5\end{smallmatrix}\right)$ and eigenvalues $-0.5\pm\mathrm{i}$. The two coloured curves are trajectories: each follows the local arrow at every instant and spirals into the origin, the one point where the field vanishes (a fixed point).](img/mdl-dyn-ode-field.svg)

<a id="fig_mdl-dyn-ode-field" name="fig_mdl-dyn-ode-field"></a>

#### The Initial-Value Problem <a id="the-initial-value-problem" name="the-initial-value-problem"></a>

Most rules of motion are not linear, so we need a form that covers them all.
The general problem gives a velocity rule and a starting point:

$$
\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t), t),
\qquad \mathbf{x}(0) = \mathbf{x}\_0 .
$$

<p align="right">(38.1.1)</p>

<a id="eq_mdl-ode-ivp" name="eq_mdl-ode-ivp"></a>

Here $\mathbf x(t)\in\mathbb R^d$ is the state. The function
$\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ is a **vector field**:
it attaches an arrow to every point at every time. A **trajectory** is a
differentiable path whose tangent at each instant is the arrow at its current
position.

The vector $\mathbf x\_0$ is the **initial value**, and [Eq. 38.1.1](#eq_mdl-ode-ivp)
is called an **initial-value problem**. When $\mathbf f$ does not depend on
$t$, the system is **autonomous**: the arrows stay fixed and only the state
moves. Decay, rotation and the spiral are the autonomous fields
$\mathbf f(\mathbf x)=-\mathbf x$, $\mathbf K\mathbf x$ and
$\mathbf A\mathbf x$. A weather map is not autonomous, since the wind
changes while the balloon flies.

Integrating both sides from $0$ to $t$ ([Section 34.6](31_chapter_mdl-calculus-04-integral-calculus.md#sec_mdl-integral_calculus))
gives the equivalent **integral form**

$$
\mathbf{x}(t) = \mathbf{x}\_0 + \int\_0^t \mathbf{f}(\mathbf{x}(s), s)\\,ds .
$$

<p align="right">(38.1.2)</p>

<a id="eq_mdl-ode-integral-form" name="eq_mdl-ode-integral-form"></a>

The solution is the start plus the accumulated velocity. The unknown path
appears on both sides, so this is still an equation and not a formula, but
the existence proof below works with it.

#### Existence and Uniqueness <a id="sec_mdl-ode-existence-uniqueness" name="sec_mdl-ode-existence-uniqueness"></a>

Does an initial-value problem have a solution, and only one? Not always.
Consider $\dot x=\sqrt{|x|}$ from $x\_0=0$. The constant path $x\equiv0$
solves it. So does, for every waiting time $c\ge0$,

$$
x\_c(t) =
\begin{cases}
0, & t \le c, \\
(t - c)^2/4, & t \gt  c,
\end{cases}
$$

since $\dot x\_c=(t-c)/2=\sqrt{x\_c}$ for $t\gt c$. A particle at rest may leave
at any time. The solutions fan out from the axis, one for each departure
time (panel (a) of Figure: Two fields that the theorem below does not cover), and we shall call
this picture the *fan*. A model defined by this field would not assign one
output to its input. The cause is the slope of $\sqrt{|x|}$, which is unbounded at $0$: a
small displacement $x$ produces the much larger velocity $\sqrt{|x|}$.

![Two fields that the theorem below does not cover. (a) Solutions of $\dot{x} = \sqrt{|x|}$ through $x(0) = 0$: the constant solution $x \equiv 0$ and a parabolic solution $x\_c(t) = (t-c)^2/4$ for every departure time $c$. The slope of $\sqrt{|x|}$ is unbounded at the origin, so no constant bounds how fast the velocity changes there (the Lipschitz condition of the theorem fails), and the solution is not unique. (b) Solutions of $\dot x = x^2$ from $x\_0 = 2$, $1$ and $1/2$ (dots). Here the slope of the field is bounded near every point but not by one constant for all $x$, and each solution, $x\_0/(1 - x\_0 t)$, exists only up to the time $t = 1/x\_0$ (dashed), where it reaches infinity.](img/mdl-dyn-uniqueness-fan.svg)

<a id="fig_mdl-dyn-uniqueness-fan" name="fig_mdl-dyn-uniqueness-fan"></a>

For a well-behaved field a solution can be built by iterating the integral
form [Eq. 38.1.2](#eq_mdl-ode-integral-form): guess a path, read off the velocities
that the field prescribes along it, add them up from the start to obtain a
new path, and repeat. This is **Picard iteration**. For
$\dot x=x$ with $x\_0=1$, start from the constant path $\varphi\_0\equiv1$ and
set $\varphi\_{k+1}(t)=1+\int\_0^t\varphi\_k(s)\\,ds$:

$$
\varphi\_1(t) = 1 + t,
\qquad
\varphi\_2(t) = 1 + t + \tfrac{t^2}{2},
\qquad
\varphi\_3(t) = 1 + t + \tfrac{t^2}{2} + \tfrac{t^3}{6} .
$$

The iterates converge to the solution $e^t$. Here each iteration adds one
Taylor term of $e^t$; for other fields the iterates look different, but they
still converge, provided the field does not change too abruptly from point to
point. The theorem makes "too abruptly" precise.

**Theorem (Picard--Lindelöf).** *Let $\mathbf{f}(\mathbf{x}, t)$ be
continuous in $t$ and globally Lipschitz in $\mathbf{x}$: there is an $L$
with*

$$
\\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\\| \le L\\,\\|\mathbf{x} - \mathbf{y}\\|
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}, t.
$$

*Then the initial-value problem [Eq. 38.1.1](#eq_mdl-ode-ivp) has exactly one
solution on $[0, T]$, for every $\mathbf{x}\_0$ and every $T\gt 0$*
(Coddington & Levinson, 1955).

This is the theorem that allows a model to be defined by a field. The
constant $L$ bounds how fast the arrows may change from point to point.
Decay has $L=1$, and a linear field $\mathbf A\mathbf x$ has
$L=\\|\mathbf A\\|$, where the norm of a matrix is, here and in the rest of
the section, its spectral norm: the largest factor by which the matrix
stretches a vector ([Normal Matrices](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-normal-matrices)). The fan is what
happens when no such $L$ exists near $0$. The proof shows that the Picard
iterates converge, and that they converge to the only solution.

**Proof.** A continuous path $\boldsymbol\varphi$ on $[0,\delta]$ solves the
problem if and only if it is a fixed point of the **Picard operator**

$$
(P\boldsymbol{\varphi})(t) = \mathbf{x}\_0 + \int\_0^t \mathbf{f}(\boldsymbol{\varphi}(s), s)\\,ds .
$$

In words, $P$ is one round of Picard iteration: it reads the velocities along
a guessed path and adds them up from the start. (A solution satisfies the
integral form; conversely, a continuous fixed point is differentiable by the
fundamental theorem of calculus, with the right derivative and the right
start.)

The step that is not routine pulls the Lipschitz bound through the
integral. For two paths on $[0,\delta]$, write
$d(\boldsymbol\varphi,\boldsymbol\psi)=\max\_{t\le\delta}\\|\boldsymbol\varphi(t)-\boldsymbol\psi(t)\\|$.
Then for $t\le\delta$,

$$
\\|(P\boldsymbol{\varphi})(t) - (P\boldsymbol{\psi})(t)\\|
\le \int\_0^t L\\,\\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\\|\\,ds
\le L\\,\delta\\; d(\boldsymbol\varphi,\boldsymbol\psi) .
$$

With $\delta=1/(2L)$, every application of $P$ halves the distance between
two candidate paths.

Start from the constant path $\boldsymbol\varphi\_0\equiv\mathbf x\_0$ and set
$\boldsymbol\varphi\_{k+1}=P\boldsymbol\varphi\_k$. Consecutive iterates then
differ by at most $2^{-k}d(\boldsymbol\varphi\_1,\boldsymbol\varphi\_0)$, and
these differences add up like a geometric series. So the iterates converge
in the distance $d$, that is, uniformly on $[0,\delta]$, to a path
$\boldsymbol\varphi$. We take one fact from analysis on trust here: a uniform
limit of continuous paths is continuous. Since
$d(P\boldsymbol\varphi\_k,P\boldsymbol\varphi)\le\tfrac12d(\boldsymbol\varphi\_k,\boldsymbol\varphi)\to0$,
the paths $P\boldsymbol\varphi\_k=\boldsymbol\varphi\_{k+1}$ converge to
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
$-1/x(t)=t-1/x\_0$, and so

$$
x(t) = \frac{x\_0}{1 - x\_0 t},
$$

which from a start $x\_0\gt 0$ reaches infinity at the finite time $t=1/x\_0$
(panel (b) of Figure: Two fields that the theorem below does not cover). The last step of the
proof shows why the theorem does not cover it. On the interval
$|x|\le\rho$ the field is Lipschitz with $L=2\rho$, since
$|x^2-y^2|=|x+y|\\,|x-y|$. The restart length $1/(2L)=1/(4\rho)$ therefore
shrinks as the solution grows, and the restarts can add up to a finite time.
A field that is Lipschitz only on bounded sets guarantees a solution only
for a while.

#### The Flow Map <a id="subsec_mdl-ode-flow-map" name="subsec_mdl-ode-flow-map"></a>

A generative model moves a whole cloud of starting points at once, so we now
fix the field and vary the start. Let us take the simple case first, a field
that does not change in time; the wind returns at the end of the subsection.
For an autonomous, globally Lipschitz field, write

$$
\Phi\_t(\mathbf x\_0)=\mathbf x(t)
$$

for the state at time $t$ of the one trajectory started at $\mathbf x\_0$.
This **flow map** $\Phi\_t:\mathbb R^d\to\mathbb R^d$ moves all of space
forward by $t$ along the arrows.

For decay the flow map is $\Phi\_t(x)=e^{-t}x$. Flowing for $s$ and then for
$t$ gives $\Phi\_t(\Phi\_s(x))=e^{-t}e^{-s}x=e^{-(t+s)}x=\Phi\_{t+s}(x)$, and
$\Phi\_{-t}(x)=e^{t}x$ undoes $\Phi\_t$. The same law holds for every
autonomous field:

$$
\Phi\_0 = \mathrm{id},
\qquad
\Phi\_{t+s} = \Phi\_t \circ \Phi\_s .
$$

<p align="right">(38.1.3)</p>

<a id="eq_mdl-ode-flow-group" name="eq_mdl-ode-flow-group"></a>

The reason is that the arrows do not change with time: the path
$\tau\mapsto\mathbf x(s+\tau)$ starts at $\Phi\_s(\mathbf x\_0)$ and follows
the same arrows, so by uniqueness it is the trajectory from that point. The
decay example suggests that the law also holds for negative times. It does,
because running a field backward is the same theorem applied to a second
field.

**Corollary (the flow map is a bijection).** *Let $\mathbf f(\mathbf x)$ be
autonomous and globally Lipschitz. Then $\Phi\_t$ exists for every
$t\in\mathbb R$, and each $\Phi\_t$ is a bijection of $\mathbb R^d$ with
inverse $\Phi\_{-t}$. If instead $\mathbf f(\mathbf x,t)$ depends on time and
satisfies the hypotheses of the theorem, then for every $T\gt 0$ the map that
carries the state at time $0$ to the state at time $T$ is a bijection of
$\mathbb R^d$.*

**Proof.** The field $\mathbf g(\mathbf y)=-\mathbf f(\mathbf y)$ is Lipschitz
with the same $L$. A path $\mathbf x(t)$ solves $\dot{\mathbf x}=\mathbf f$ on
$[-T,0]$ if and only if $\mathbf y(s)=\mathbf x(-s)$ solves
$\dot{\mathbf y}=\mathbf g$ on $[0,T]$, since
$\dot{\mathbf y}(s)=-\dot{\mathbf x}(-s)=-\mathbf f(\mathbf y(s))$. The
theorem applied to $\mathbf g$ gives a unique solution backward in time for
every start, so $\Phi\_t$ is defined for all real $t$. The composition law
[Eq. 38.1.3](#eq_mdl-ode-flow-group), whose argument did not use the sign of $s$ or
$t$, then gives
$\Phi\_{-t}\circ\Phi\_t=\Phi\_t\circ\Phi\_{-t}=\Phi\_0=\mathrm{id}$.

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
duration. Write $\Phi\_{s\to t}(\mathbf x)$ for the state at time $t$ of the
trajectory that is at $\mathbf x$ at time $s$. Travelling from $s$ to $r$ and
on from $r$ to $t$ is travelling from $s$ to $t$, by the same uniqueness
argument as before:

$$
\Phi\_{s\to s} = \mathrm{id},
\qquad
\Phi\_{r\to t}\circ\Phi\_{s\to r} = \Phi\_{s\to t} .
$$

<p align="right">(38.1.4)</p>

<a id="eq_mdl-ode-two-time-flow" name="eq_mdl-ode-two-time-flow"></a>

The three times may come in any order, so $\Phi\_{t\to s}$ inverts
$\Phi\_{s\to t}$. For an autonomous field $\Phi\_{s\to t}=\Phi\_{t-s}$, and
[Eq. 38.1.4](#eq_mdl-ode-two-time-flow) is the old law. We keep the symbol $\Phi\_t$
for a field that depends on time, as short for $\Phi\_{0\to t}$. The
two-time law is not a formality: the few-step samplers of
[Section 17.8](23_chapter_diffusion-models-04-latent-diffusion-and-transformers.md#sec_diffusion-few-step) train a network to imitate
$\Phi\_{s\to t}$ itself, and some of them take the law as their training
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
$\mathbf f(\mathbf x)=\mathbf W\_2\tanh(\mathbf W\_1\mathbf x+\mathbf b\_1)+\mathbf b\_2$,
is globally Lipschitz, with $L$ at most the product of the weight norms and
the activations' constants ($\\|\mathbf W\_2\\|\\,\\|\mathbf W\_1\\|$ here). The
model of [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf), whose field may also depend on
time, is therefore well-posed, and by the corollary its map from input to
output is a bijection.

### Linear ODEs and Stability <a id="sec_mdl-linear-odes-stability" name="sec_mdl-linear-odes-stability"></a>

The last question of the opening, where the motion ends up, has a complete
answer for one family. Linear fields can be solved in closed form, and they
describe most other fields near a point where the field vanishes.

#### The Matrix Exponential <a id="the-matrix-exponential" name="the-matrix-exponential"></a>

The scalar equation $\dot x=ax$ is solved by $x(t)=e^{at}x\_0$. For a linear
system

$$
\dot{\mathbf{x}} = \mathbf A\mathbf{x},
\qquad
\mathbf{x}(0) = \mathbf{x}\_0,
\qquad \mathbf A \in \mathbb{R}^{d \times d},
$$

we look for the same form with a matrix in the exponent. For any square
matrix $\mathbf C$, define the **matrix exponential** by the power series that
defines $e^z$:

$$
e^{\mathbf C} = \sum\_{k=0}^{\infty} \frac{\mathbf C^k}{k!}
= \mathbf I + \mathbf C + \frac{\mathbf C^2}{2} + \frac{\mathbf C^3}{6} + \cdots .
$$

<p align="right">(38.1.5)</p>

<a id="eq_mdl-ode-matrix-exp-series" name="eq_mdl-ode-matrix-exp-series"></a>

The series converges for every matrix. Stretching by one matrix and then by
another stretches by at most the product of the two factors,
$\\|\mathbf C\mathbf D\\|\le\\|\mathbf C\\|\\,\\|\mathbf D\\|$, so
$\\|\mathbf C^k\\| \le \\|\mathbf C\\|^k$, and term by term the series is
dominated by the scalar series for $e^{\\|\mathbf C\\|}$, which converges.

**Proposition (the matrix exponential solves linear ODEs).**
*$\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}\_0$ is the unique solution of
$\dot{\mathbf{x}} = \mathbf A\mathbf{x}$, $\mathbf{x}(0) = \mathbf{x}\_0$.*

**Proof.** Differentiate the series [Eq. 38.1.5](#eq_mdl-ode-matrix-exp-series) with
$\mathbf C = \mathbf At$ term by term (legitimate: on any bounded $t$-interval
the differentiated series still converges uniformly, by the same domination):

$$
\frac{d}{dt} e^{\mathbf At}
= \sum\_{k=1}^{\infty} \frac{\mathbf A^k\\, t^{k-1}}{(k-1)!}
= \mathbf A \sum\_{j=0}^{\infty} \frac{(\mathbf At)^j}{j!}
= \mathbf A\\, e^{\mathbf At}.
$$

So $\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}\_0$ satisfies the ODE, and at
$t = 0$ the series collapses to $\mathbf I$, so $\mathbf{x}(0) = \mathbf{x}\_0$.
Uniqueness is Picard--Lindelöf: the field $\mathbf{x} \mapsto \mathbf A\mathbf{x}$
is Lipschitz with $L = \\|\mathbf A\\|$. $\blacksquare$

An infinite series of matrix powers is not yet a formula we can read. The
eigendecomposition turns it into $d$ scalar exponentials. Recall from
[Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions) that if $\mathbf A$ has $d$
independent eigenvectors $\mathbf v\_j$,
$\mathbf A\mathbf v\_j=\lambda\_j\mathbf v\_j$, then with
$\mathbf V=(\mathbf v\_1,\ldots,\mathbf v\_d)$ and
$\boldsymbol\Lambda=\mathrm{diag}(\lambda\_1,\ldots,\lambda\_d)$ we have
$\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$.

Powers then telescope,
$(\mathbf At)^k = \mathbf V (\boldsymbol\Lambda t)^k \mathbf V^{-1}$, because
each adjacent $\mathbf V^{-1} \mathbf V$ cancels, and summing the series
[Eq. 38.1.5](#eq_mdl-ode-matrix-exp-series) gives

$$
e^{\mathbf At} = \mathbf V e^{\boldsymbol\Lambda t} \mathbf V^{-1},
\qquad
e^{\boldsymbol\Lambda t} = \mathrm{diag}\\!\left(e^{\lambda\_1 t}, \ldots, e^{\lambda\_d t}\right).
$$

<p align="right">(38.1.6)</p>

<a id="eq_mdl-ode-matrix-exp-eig" name="eq_mdl-ode-matrix-exp-eig"></a>

The eigenvalue section quoted this formula and left its development to us.
It says that the system decouples. Expand the start in the eigenbasis,
$\mathbf{x}\_0 = \sum\_j c\_j \mathbf{v}\_j$; then

$$
\mathbf{x}(t) = \sum\_{j=1}^{d} c\_j\\, e^{\lambda\_j t}\\, \mathbf{v}\_j .
$$

Along each eigendirection the system is the scalar equation
$\dot{x} = \lambda\_j x$, evolving independently of the others.
Each term $c\_je^{\lambda\_jt}\mathbf v\_j$ is called a **mode** of the system.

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
=e^{-t/2}\left(\cos t\\,\mathbf I+\sin t\\,\mathbf K\right)
=e^{-t/2}\begin{pmatrix}\cos t&-\sin t\\\\\\sin t&\cos t\end{pmatrix}.
$$

The flow shrinks by $e^{-t/2}$ and turns by $t$ radians, as we found from the
field itself. From $\mathbf x\_0=(2,0)$ at $t=2$ the state is
$e^{-1}(2\cos2,\\,2\sin2)=(-0.306,\\,0.669)$, with length $2e^{-1}=0.736$. For this $\mathbf A$ the eigenvectors and eigenvalues
$-0.5\pm\mathrm i$ are complex, but the product
$\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ is real.

A word of caution: when the two matrices do not commute, the split fails.
For $\mathbf P=\left(\begin{smallmatrix}0&1\\\\0&0\end{smallmatrix}\right)$ and
$\mathbf Q=\mathbf P^\top$, which both square to zero,
$e^{\mathbf P}e^{\mathbf Q}=(\mathbf I+\mathbf P)(\mathbf I+\mathbf Q)
=\left(\begin{smallmatrix}2&1\\\\1&1\end{smallmatrix}\right)$,
whereas $e^{\mathbf P+\mathbf Q}$ has $\cosh1\approx1.54$ in both diagonal
entries.

There is a third route to $e^{\mathbf At}$, which needs neither a series nor
eigenvectors: the compound-interest limit $(\mathbf I+t\mathbf A/n)^n$ as
$n\to\infty$. Each factor moves the state along the field for the short time
$t/n$. How fast does the limit arrive? In the eigenbasis the product is
$\mathbf V\\,\mathrm{diag}\bigl((1+\lambda\_jt/n)^n\bigr)\mathbf V^{-1}$, so
it is enough to ask one eigenvalue. Since $\log(1+z)=z-z^2/2+\cdots$,

$$
\left(1+\frac{\lambda t}{n}\right)^{n}
=\exp\Bigl(n\log\bigl(1+\tfrac{\lambda t}{n}\bigr)\Bigr)
\approx e^{\lambda t}\left(1-\frac{(\lambda t)^2}{2n}\right),
$$

so each $(1+\lambda\_jt/n)^n$ tends to $e^{\lambda\_jt}$ and misses it by the
fraction $|\lambda\_jt|^2/(2n)$ of its size. For the spiral at $t=2$ this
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

The state $(-0.3062,\\,0.6690)$ and its length $0.735759$ agree with the
values computed by hand. The compounding converges at the predicted rate and
no faster: the largest entry of its error, multiplied by $n$, stays at
$0.90$ from $n=2^{10}$ to $n=2^{24}$. This is compound interest with a matrix
interest rate. It defines the exponential well and computes it badly. After
nearly seventeen million compounding periods the error is still
$5\times10^{-8}$.

#### Stability from Eigenvalues <a id="stability-from-eigenvalues" name="stability-from-eigenvalues"></a>

The decoupled form tells us at a glance whether a linear system settles down.
Write each eigenvalue as $\lambda\_j = a\_j + \mathrm i\\, b\_j$. Its mode has
magnitude $|e^{\lambda\_j t}| = e^{a\_j t}$, since
$e^{\mathrm i b\_jt}=\cos b\_jt+\mathrm i\sin b\_jt$ has modulus one. The real
part sets growth or decay; the imaginary part sets rotation. For a
diagonalizable $\mathbf A$ this gives the following classification.

* If $\mathrm{Re}\lambda\_j \lt  0$ for all $j$, every mode decays, and
  $\mathbf{x}(t) \to \mathbf{0}$ from every start: the origin is
  **asymptotically stable**. The slowest mode sets the decay rate
  $-\max\_j \mathrm{Re}\lambda\_j$.
* If $\mathrm{Re}\lambda\_j \gt  0$ for some $j$, that mode grows
  exponentially, and every start with a component along $\mathbf v\_j$
  escapes: the origin is **unstable**.
* In between, a mode with $\mathrm{Re}\lambda\_j=0$ neither grows nor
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
e^{(a\mathbf I+b\mathbf K)t}=e^{at}\left(\cos bt\\,\mathbf I+\sin bt\\,\mathbf K\right):
$$

scaling by $e^{at}$ composed with rotation by the angle $bt$. The same block,
iterated in discrete time instead of flowed, appears in
[Complex Eigenvalues](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-complex-rotation).

In two dimensions this leaves six pictures, and
Figure: Six planar linear systems draws one field of each kind. With
real eigenvalues the origin is a **stable node** (both negative), an
**unstable node** (both positive) or a **saddle** (one of each sign). With a
complex pair it is a **stable spiral**, an **unstable spiral** or, when the
real part is zero, a **center**. (A zero eigenvalue is left out: it gives a
whole line of points at rest.) The stable spiral is our running example.

![Six planar linear systems. Top row, real eigenvalues: a stable node (both negative), an unstable node (both positive) and a saddle (opposite signs), with the eigendirections dashed; trajectories enter or leave along them. Bottom row, a complex pair $a\pm\mathrm{i}b$: a stable spiral ($a\lt 0$), an unstable spiral ($a\gt 0$) and a center ($a=0$, closed orbits).](img/mdl-dyn-phase-portraits.svg)

<a id="fig_mdl-dyn-phase-portraits" name="fig_mdl-dyn-phase-portraits"></a>

In training we meet the top row most often. Gradient descent in continuous
time on a quadratic loss $\tfrac12\mathbf x^\top\mathbf H\mathbf x$ is the
linear field $\dot{\mathbf x}=-\mathbf H\mathbf x$, and a symmetric
$\mathbf H$ has real eigenvalues, so such a loss produces only nodes and
saddles. Rotation needs a field that is not a gradient, such as the two
players of the smallest GAN, who circle their equilibrium in a center
([Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence)).

When $\mathbf A$ has too few eigenvectors to be diagonalized, the modes
acquire polynomial factors $t^ke^{\lambda t}$. They change the verdict only
for eigenvalues on the imaginary axis, and Exercise
[A repeated eigenvalue](#ex_mdl-odes-solvers-repeated-eigenvalue) works out the smallest case.

#### Linear Systems with an Input <a id="subsec_mdl-ode-driven-linear" name="subsec_mdl-ode-driven-linear"></a>

So far nothing pushed the system from outside. The state of a state space
model that reads a sequence ([Section 12.4](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_ssm)) obeys a linear equation with
an input $\mathbf u(t)$, which enters the state through a matrix $\mathbf B$:

$$
\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t),
\qquad \mathbf x(0)=\mathbf x\_0 .
$$

The matrix exponential solves this equation as well, and one observation
finds the solution. Without the input, the quantity
$e^{-\mathbf At}\mathbf x(t)$ stands still at $\mathbf x\_0$: it is the state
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
\mathbf x(t)=e^{\mathbf At}\mathbf x\_0
+\int\_0^t e^{\mathbf A(t-s)}\\,\mathbf B\mathbf u(s)\\,ds .
$$

<p align="right">(38.1.7)</p>

<a id="eq_mdl-ode-variation-of-constants" name="eq_mdl-ode-variation-of-constants"></a>

This is the **variation of constants** formula, so called because the
constant $\mathbf x\_0$ of the free solution $e^{\mathbf At}\mathbf x\_0$ has
been allowed to vary in time. The state is the decayed start plus every past
input, each decayed for the time since it arrived.

A sequence model receives its input one sample per step, not at every
instant. So cut time into steps of length $h$, with grid times $t\_n=nh$ and
grid states $\mathbf x\_n=\mathbf x(t\_n)$, and suppose that the input is constant during
each step, $\mathbf u(s)=\mathbf u\_n$ for $s\in[t\_n,t\_n+h)$. This is called
a *zero-order hold*. Apply [Eq. 38.1.7](#eq_mdl-ode-variation-of-constants) to one
step, which starts from $\mathbf x\_n$ at time $t\_n$. The constant
$\mathbf u\_n$ comes out of the integral, and with $\tau=t\_{n+1}-s$ what
remains is $\int\_0^he^{\mathbf A\tau}d\tau$, the same matrix for every
step. The grid states therefore obey a linear recurrence, without any
approximation:

$$
\mathbf x\_{n+1}=\bar{\mathbf A}\\,\mathbf x\_n+\bar{\mathbf B}\\,\mathbf u\_n,
\qquad
\bar{\mathbf A}=e^{\mathbf Ah},
\qquad
\bar{\mathbf B}=\int\_0^h e^{\mathbf A\tau}\\,d\tau\\;\mathbf B
=\mathbf A^{-1}\bigl(e^{\mathbf Ah}-\mathbf I\bigr)\mathbf B ,
$$

<p align="right">(38.1.8)</p>

<a id="eq_mdl-ode-zoh" name="eq_mdl-ode-zoh"></a>

where the last form needs $\mathbf A$ to be invertible. In one dimension
these are $\bar a=e^{h\lambda}$ and $\bar b=(e^{h\lambda}-1)\\,b/\lambda$, the
coefficients on which the state space models of [Discretization](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#subsec_zoh) are
built (there the step is $\Delta$ and the state is $h$).

The point to remember is that
$|e^{h\lambda}|=e^{h\mathrm{Re}\lambda}\lt 1$ for every step $h\gt 0$
whenever $\mathrm{Re}\lambda\lt 0$: the exact recurrence is stable
whenever the equation is. Compare the factor $1+h\lambda$ of one compounding
period, which follows the field for a time $h$ without looking again. On
$\dot x=-50x$ with $h=0.05$ the exact factor is $e^{-2.5}=0.08$, while
$1+h\lambda=-1.5$ flips the sign of the state and enlarges it. Stepping along
the field in this way is Euler's method, and
[Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta) shows what the factor $-1.5$ does to a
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
[Discretization](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#subsec_zoh) rest on this fact. As long as the rates stay negative,
no step size that training might choose makes the recurrence grow.

#### Transient Growth <a id="subsec_mdl-ode-transient-growth" name="subsec_mdl-ode-transient-growth"></a>

One caveat to the verdict by eigenvalues is still owed. When every mode
decays, the state goes to zero, but its length $\\|\mathbf x(t)\\|$ need not
decrease on the way. A triangular matrix shows it:

$$
\dot{\mathbf x}=\begin{pmatrix}-1&10\\\\0&-2\end{pmatrix}\mathbf x,
\qquad \mathbf x\_0=(0,1),
$$

with eigenvalues $-1$ and $-2$, both negative. The second row involves only
$x\_2$, so $x\_2(t)=e^{-2t}$. The first row is then $\dot x\_1=-x\_1+10e^{-2t}$,
a decay equation with an input, and [Eq. 38.1.7](#eq_mdl-ode-variation-of-constants)
gives

$$
x\_1(t)=10\int\_0^te^{-(t-s)}e^{-2s}\\,ds=10\left(e^{-t}-e^{-2t}\right).
$$

The first coordinate starts at $0$ and rises until its derivative
$10(2e^{-2t}-e^{-t})$ vanishes, at $e^{-t}=\tfrac12$. There, at
$t=\log2\approx0.69$, it equals $10(\tfrac12-\tfrac14)=2.5$, and
$x\_2=\tfrac14$, so a state that started with length $1$ now has length
$\sqrt{2.5^2+0.25^2}\approx2.51$. From then on $x\_1$ decays, in the long run
like $10e^{-t}$, the rate of the slower mode
(Figure: The length $\\|\mathbf x(t)\\|$ of the state of the triangular system…).

![The length $\\|\mathbf x(t)\\|$ of the state of the triangular system, started at $\mathbf x\_0=(0,1)$, on a logarithmic axis. It rises to $2.51$ at $t=\log 2$ before it decays like $10e^{-t}$. Dashed: $\\|e^{\boldsymbol\Lambda t}\\|\_2=e^{-t}$ for $\boldsymbol\Lambda=\mathrm{diag}(-1,-2)$, the greatest length that a unit start can have at time $t$ under the diagonal matrix with the same eigenvalues. The two curves end with the same slope, which is all that the eigenvalues determine.](img/mdl-dyn-nonnormal-transient.svg)

<a id="fig_mdl-dyn-nonnormal-transient" name="fig_mdl-dyn-nonnormal-transient"></a>

The reason is the one of [Transient Growth](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-transient-growth), which treats
the discrete-time case in full: the eigenvectors $\mathbf v\_1=(1,0)$ and
$\mathbf v\_2=(0.995,\\,-0.0995)$ span lines only $5.7^\circ$ apart, so the
short vector $\mathbf x\_0=10.0\\,\mathbf v\_1-10.05\\,\mathbf v\_2$ is the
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
([Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus)) gives

$$
\dot{\boldsymbol{\delta}}
= \mathbf{f}(\mathbf{x}^\star + \boldsymbol{\delta})
= \mathbf J\\,\boldsymbol{\delta} + o(\\|\boldsymbol{\delta}\\|),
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
\dot\phi=\omega,\qquad \dot\omega=-\sin\phi-c\\,\omega,
\qquad
\mathbf J(\phi,\omega)=\begin{pmatrix}0&1\\\\-\cos\phi&-c\end{pmatrix}.
$$

The fixed points have $\omega=0$ and $\sin\phi=0$: the pendulum hanging at
$\phi=0$ and balanced upright at $\phi=\pi$.

* At the bottom, $\mathbf J$ has characteristic polynomial
  $\lambda^2+c\lambda+1$, with roots
  $\lambda=-c/2\pm\mathrm i\sqrt{1-c^2/4}$ for $c\lt 2$. At $c=0.5$ they are
  $-0.25\pm0.97\\,\mathrm i$, a stable spiral. This is the ring-down of a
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
$x(t)=x\_0/\sqrt{1+2x\_0^2t}\to0$; the second escapes to infinity at
$t=1/(2x\_0^2)$.

We could tell the two apart only because we could solve them. Lyapunov's
idea, from 1892, decides such cases without a solution: find a quantity that
the motion can only decrease. A **Lyapunov function** for a fixed point
$\mathbf x^\star$ is a continuously differentiable function $V$ of the state
with $V(\mathbf x^\star)=0$ and $V(\mathbf x)\gt 0$ at every other point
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
$V=\\|\mathbf x\\|^2$ obeyed $\dot V=-V$. For gradient descent in continuous
time the loss, measured from its value at an isolated minimum, is a Lyapunov
function near that minimum, since
$\tfrac{d}{dt}\mathcal L=\nabla\mathcal L^\top\dot{\mathbf x}=-\\|\nabla\mathcal L\\|^2$
(Exercise [A gradient flow cannot circle](#ex_mdl-odes-solvers-gradient-flow-orbits)). And the
pendulum has its energy $E=\tfrac12\omega^2+1-\cos\phi$, kinetic plus
potential, which is zero at the bottom and changes at the rate

$$
\dot E=\omega\\,\dot\omega+\sin\phi\\,\dot\phi
=\omega(-\sin\phi-c\\,\omega)+\omega\sin\phi=-c\\,\omega^2\le0 .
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
   $\alpha\gt 0$.
    1. For $0\lt \alpha\lt 1$, find every solution with $x(0)=0$, and check that
       $\alpha=\tfrac12$ gives the fan of Figure: Two fields that the theorem below does not cover.
       Which hypothesis of the Picard--Lindelöf theorem fails, and at which
       point?
    1. For $\alpha=1$ the theorem applies. What is $L$, and what is the
       solution from $x(0)=0$?
    1. For $\alpha\gt 1$ and $x\_0\gt 0$, solve the equation as the text solved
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
   $\mathbf{f}(\mathbf{x}) = \mathbf W\_2 \tanh(\mathbf W\_1\mathbf{x} + \mathbf{b}\_1) + \mathbf{b}\_2$,
   the kind of field that a Neural ODE integrates
   ([Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf)).
    1. Show that $\mathbf{f}$ is Lipschitz with constant
       $L = \\|\mathbf W\_2\\|\\,\\|\mathbf W\_1\\|$ in the spectral norm. Which
       property of $\tanh$ does the proof use? Does the bound change when
       $\tanh$ is replaced by ReLU?
    1. Let $\mathbf{x}(t)$ and $\mathbf{y}(t)$ be two trajectories of an
       autonomous field with Lipschitz constant $L$. Differentiate
       $\\|\mathbf{x}(t) - \mathbf{y}(t)\\|^2$ and show that

       $$
       e^{-Lt}\\|\mathbf{x}(0) - \mathbf{y}(0)\\|
       \le \\|\mathbf{x}(t) - \mathbf{y}(t)\\|
       \le e^{Lt}\\|\mathbf{x}(0) - \mathbf{y}(0)\\| .
       $$

       What does the lower bound imply for two trajectories that start at
       distinct points? What do the two bounds imply for the Lipschitz
       constants of $\Phi\_T$ and of its inverse?

1. <a id="ex_mdl-odes-solvers-repeated-eigenvalue" name="ex_mdl-odes-solvers-repeated-eigenvalue"></a>**A repeated eigenvalue.** The matrix
   $\mathbf A=\left(\begin{smallmatrix}\lambda&1\\\\0&\lambda\end{smallmatrix}\right)$
   with real $\lambda$ has a single eigenvalue and only one eigendirection,
   so [Eq. 38.1.6](#eq_mdl-ode-matrix-exp-eig) does not apply to it.
    1. Write $\mathbf A=\lambda\mathbf I+\mathbf N$ and use
       $\mathbf N^2=\mathbf 0$ to show that
       $e^{\mathbf At}=e^{\lambda t}\left(\begin{smallmatrix}1&t\\\\0&1\end{smallmatrix}\right)$.
       Why may the exponential be split here?
    1. From $\mathbf x\_0=(0,1)$ the first coordinate is $te^{\lambda t}$. For
       $\lambda\lt 0$, find its peak and the time at which it occurs. For which
       $\lambda$ does the factor $t$ change the verdict that the sign of
       $\lambda$ alone would give?
    1. Let the two eigenvalues of the matrix of
       [Transient Growth](#subsec_mdl-ode-transient-growth) approach each other. For
       $\left(\begin{smallmatrix}-1&10\\\\0&-1-\varepsilon\end{smallmatrix}\right)$
       and $\mathbf x\_0=(0,1)$, compute $x\_1(t)$ and its limit as
       $\varepsilon\to0$. What happens to the angle between the two
       eigendirections in this limit, and what does that say about a matrix
       that cannot be diagonalized?

1. <a id="ex_mdl-odes-solvers-zero-order-hold" name="ex_mdl-odes-solvers-zero-order-hold"></a>[code] **The zero-order hold.** Consider the scalar equation
   $\dot x=\lambda x+b\\,u(t)$ with $\lambda\lt 0$. (The exercise on
   discretization rules in [Section 12.4](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_ssm) compares the hold with three
   other ways to turn this equation into a recurrence.)
    1. Specialize [Eq. 38.1.8](#eq_mdl-ode-zoh) to one dimension to obtain
       $\bar a=e^{h\lambda}$ and $\bar b=(e^{h\lambda}-1)\\,b/\lambda$, and
       find the limit of $\bar b$ as $\lambda\to0$. Show that for a constant
       input the recurrence and the equation settle at the same value.
    1. On the samples $u(t\_n)$ of a moving input, the recurrence solves the
       equation driven by a staircase. Argue that the staircase is, on
       average, the input delayed by $h/2$, and conclude that to first order
       in $h$ the error at time $T$ has size
       $\tfrac h2\bigl|\int\_0^Te^{\lambda(T-s)}\\,b\\,u'(s)\\,ds\bigr|$.
       Evaluate this for $\lambda=-1$, $b=1$, $u=\sin$ and $T=2$. How close
       is it to the three errors that the cell of
       [Linear Systems with an Input](#subsec_mdl-ode-driven-linear) prints for $\lambda=-1$?
    1. Change the cell of that subsection so that it samples the input at
       the middle of each step, $u(t\_n+h/2)$. How does the error for
       $\lambda=-1$ fall with $h$ now, and why?

1. <a id="ex_mdl-odes-solvers-transient-growth" name="ex_mdl-odes-solvers-transient-growth"></a>[code] **Transient growth and nonnormality.** ● The text shows one matrix
   with transient growth. This exercise finds how the growth depends on the
   angle between the eigenvectors, and meets it again in momentum.
    1. For $\mathbf A\_\nu=\left(\begin{smallmatrix}-1&\nu\\\\0&-2\end{smallmatrix}\right)$
       and $\mathbf x\_0=(0,1)$, show that $x\_1(t)=\nu(e^{-t}-e^{-2t})$ and find
       the peak of $x\_1$ and the time at which it occurs. Find numerically the
       smallest $\nu$ for which $\\|\mathbf x(t)\\|$ ever exceeds
       $\\|\mathbf x\_0\\|$.
    1. Compute the angle between the two eigenvectors of $\mathbf A\_\nu$ as a
       function of $\nu$, express $\mathbf x\_0$ in the eigenbasis, and explain
       the growth as the cancellation of two large components.
    1. Compute $\max\_t\\|e^{\mathbf A\_\nu t}\\|\_2$ for $\nu=1,5,10,20$ numerically
       and compare it with the peak of the trajectory from $(0,1)$. Why can
       the first never be smaller than the second?
    1. Heavy-ball momentum on $\mathcal L(x)=\tfrac\lambda2x^2$ is the
       recurrence $x\_{k+1}=(1+\beta-\eta\lambda)x\_k-\beta x\_{k-1}$, which
       Exercise [Heavy ball as a discretized ODE](35_chapter_mdl-dynamics-02-numerical-solvers.md#ex_mdl-odes-solvers-heavy-ball-ode) of
       [Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta) derives from a damped oscillator.
       It is the linear map $(x\_{k+1},x\_k)=\mathbf M(x\_k,x\_{k-1})$ with
       $\mathbf M=\left(\begin{smallmatrix}1+\beta-\eta\lambda&-\beta\\\\1&0\end{smallmatrix}\right)$.
       Show that $\mathbf M$ is not normal, that is,
       $\mathbf M\mathbf M^\top\ne\mathbf M^\top\mathbf M$ (normal matrices
       have orthogonal eigenvectors and no transient growth,
       [Transient Growth](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-transient-growth)). For $\beta=0.9$, compute its
       eigenvalues at $\eta\lambda=0.1$ and at $\eta\lambda=3$, and check
       that their modulus is $\sqrt\beta\approx0.95$ in both cases. Run both
       from rest, $x\_0=x\_{-1}=1$. In which run does $\\|(x\_{k+1},x\_k)\\|$ grow
       before it decays, for how many steps and to what peak, and what
       happens to the loss in its first step? What does this say about
       reading the first iterations of a momentum run as divergence?

1. <a id="ex_mdl-odes-solvers-gradient-flow-orbits" name="ex_mdl-odes-solvers-gradient-flow-orbits"></a>**A gradient flow cannot circle.** Let $\mathcal L$ be twice continuously
   differentiable and bounded below, and consider the gradient flow
   $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$.
    1. Show that
       $\tfrac{d}{dt}\mathcal L(\mathbf x(t))=-\\|\nabla\mathcal L(\mathbf x(t))\\|^2$.
       Conclude that no trajectory returns to a point it has left, so that a
       gradient flow has no closed orbit and no center.
    1. Integrate the identity from $0$ to $T$ and show that
       $\min\_{t\le T}\\|\nabla\mathcal L(\mathbf x(t))\\|^2\le(\mathcal L(\mathbf x\_0)-\inf\mathcal L)/T$.
       Which assumptions on the loss did this bound not need?
    1. The game $\min\_{x\_1}\max\_{x\_2}x\_1x\_2$, in which $x\_1$ descends and
       $x\_2$ ascends the value $x\_1x\_2$, has the field $\dot x\_1=-x\_2$,
       $\dot x\_2=x\_1$: the rotation $\mathbf K$. Show that this field is not
       the negative gradient of any function. (Compare
       $\partial f\_1/\partial x\_2$ with $\partial f\_2/\partial x\_1$.) What
       does part (a) then say about the difference between training one loss
       and training two players against each other?

1. <a id="ex_mdl-odes-solvers-linearization-limits" name="ex_mdl-odes-solvers-linearization-limits"></a>**Limits of linearization.**
    1. The field $\dot x=x^2$ has Jacobian $0$ at the origin, like the two
       cubic fields of the text. Its solution in
       [Existence and Uniqueness](#sec_mdl-ode-existence-uniqueness) holds for every start
       $x\_0$. Find the starts from which the state approaches the origin. Is
       the origin stable, unstable, or stable from one side only? What does
       the Hartman--Grobman theorem say about the three fields?
    1. For the damped pendulum, find the damping $c$ at which the bottom rest
       point changes from a spiral to a node. Sketch the portrait near the
       bottom for $c=0.5$, $c=2$ and $c=4$, and describe how a released
       pendulum moves in each case.
    1. The loss $\mathcal L(w\_1,w\_2)=\tfrac12(w\_1w\_2-1)^2$ is that of the
       smallest deep linear network, a product of two weights fitted to the
       target $1$. Write down its gradient flow
       $\dot{\mathbf w}=-\nabla\mathcal L(\mathbf w)$, find all fixed points,
       and classify the origin. Show that at every point of the curve
       $w\_1w\_2=1$ the Jacobian has the eigenvalues $0$ and
       $-(w\_1^2+w\_2^2)$. Why can no point of a curve of fixed points be
       hyperbolic, and what does the negative eigenvalue still tell you?

[Discussions](https://d2l.discourse.group/t/36837)

