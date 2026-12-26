# Dynamics: Differential Equations and Generative Flows — Part 5 of 8

Part 5 of 8 of [Dynamics: Differential Equations and Generative Flows](35_chapter_mdl-dynamics.md).

## The Fokker--Planck Equation and Probability Flow <a id="sec_mdl-fokker-planck-probability-flow" name="sec_mdl-fokker-planck-probability-flow"></a>

The previous section simulated the Ornstein--Uhlenbeck process, the
stochastic differential equation $dX=-X\\,dt+\sqrt2\\,dW$ that pulls a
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
d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\\,dt + g(t)\\,d\mathbf{W},
$$

with a drift $\mathbf{f} : \mathbb{R}^d \times [0, T] \to \mathbb{R}^d$, a
scalar noise amplitude $g(t)$, a $d$-dimensional Brownian motion $\mathbf W$, and
a random start $\mathbf{X}\_0 \sim p\_0$. Over a short step the particle moves
by $\mathbf f\\,dt$ plus an independent Gaussian kick of variance $g^2\\,dt$ in
each coordinate.

One realization of the Brownian motion produces one path $\mathbf{X}\_t$,
different on every run. The object of this section is instead the density
$p\_t(\mathbf{x})$ of the random variable $\mathbf{X}\_t$, called the
**time-marginal**. It averages over both sources of randomness, the draw of
$\mathbf{X}\_0$ and the noise along the way, and this averaging makes it
deterministic.

Our running process is the Ornstein--Uhlenbeck (OU) process of
[The Ornstein--Uhlenbeck Process](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-ornstein-uhlenbeck), $dX = -\theta X\\,dt + g\\,dW$. Started
from a point $X\_0 = x\_0$, its marginal is the Gaussian kernel, which we write as

$$
X\_t \sim \mathcal{N}\big(\alpha\_t x\_0,\\; \sigma\_t^2\big),
\qquad \alpha\_t = e^{-\theta t},\quad
\sigma\_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right).
$$

<p align="right">(38.5.1)</p>

<a id="eq_mdl-dyn-ou-marginal" name="eq_mdl-dyn-ou-marginal"></a>

We take $\theta = 1$ and $g = \sqrt{2}$ throughout, so the variance saturates
at $g^2/(2\theta)=1$ and the stationary law is $\mathcal{N}(0, 1)$. The
drift moves the center of the cloud and the noise widens it; the
Fokker--Planck equation will turn both actions into operators on $p\_t$.

#### Simulated Marginals <a id="simulated-marginals" name="simulated-marginals"></a>

The SDE section compared the moments of such a cloud with the kernel. Here we
look at the whole histogram: $100{,}000$ particles start at $x\_0 = 2$ and move
by Euler--Maruyama steps of size $\Delta t = 0.002$
([The Euler--Maruyama Scheme](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-euler-maruyama)), and at $t=0.1$, $0.5$ and $2$ the cloud is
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
of $\mathbf X\_t$ over all paths can. Turning a statement about averages into
a statement about the density requires moving derivatives from the function
onto the density, and that needs three facts about fields in $\mathbb R^d$.

#### Divergence, Laplacian, and Integration by Parts <a id="sec_mdl-dyn-vector-calculus" name="sec_mdl-dyn-vector-calculus"></a>

All three are built from the gradient of
[Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus), and each has a physical meaning that
we will need again. Let $\mathbf{u} : \mathbb{R}^d \to \mathbb{R}^d$ be a
smooth vector field, which we picture as the velocity of a fluid, and
$\psi : \mathbb{R}^d \to \mathbb{R}$ a smooth scalar field.

**Divergence.** We want to know how much fluid leaves a small box per unit
time. The **divergence** of $\mathbf u$ is the scalar field

$$
\nabla \cdot \mathbf{u} = \sum\_{i=1}^d \frac{\partial u\_i}{\partial x\_i}.
$$

<p align="right">(38.5.2)</p>

<a id="eq_mdl-dyn-divergence" name="eq_mdl-dyn-divergence"></a>

It is the net rate at which fluid leaves an infinitesimal box around
$\mathbf{x}$, divided by the volume of the box: positive at a source, negative
at a sink. Two plane fields show the range. The expanding field
$\mathbf u=(x\_1,x\_2)$ has $\nabla\cdot\mathbf u=1+1=2$, so every box of area
$A$ loses fluid at the rate $2A$, wherever it sits. The rotation
$\mathbf u=(-x\_2,x\_1)$ has $\nabla\cdot\mathbf u=0+0=0$: fluid circulates, and
no box gains or loses any. A zero divergence therefore does not mean a zero
field. Figure: The divergence as net outflow, on the box of side $0.5$ centered at… checks both statements on one box.

![The divergence as net outflow, on the box of side $0.5$ centered at $(0.6,0.4)$. Each green arrow is the normal component of the field at the midpoint of a side, drawn away from the side for outflow and onto it for inflow. (a) For $\mathbf u=(x\_1,x\_2)$ fluid enters through the left and bottom sides and leaves through the right and top; the outflow exceeds the inflow by $2\times$ the area. (b) For the rotation $\mathbf u=(-x\_2,x\_1)$ the inflow through the right and bottom sides equals the outflow through the other two.](img/mdl-dyn-divergence-boxes.svg)

<a id="fig_mdl-dyn-divergence-boxes" name="fig_mdl-dyn-divergence-boxes"></a>

Summing the outflow of many small boxes cancels every interior face, which
leaves the flux through the outer boundary. This is the **divergence
theorem**: for a bounded region $\Omega$ with outward unit normal $\mathbf{n}$,

$$
\int\_\Omega \nabla \cdot \mathbf{u}\\; d\mathbf{x} = \oint\_{\partial\Omega} \mathbf{u} \cdot \mathbf{n}\\; dS.
$$

<p align="right">(38.5.3)</p>

<a id="eq_mdl-dyn-divergence-theorem" name="eq_mdl-dyn-divergence-theorem"></a>

The total divergence inside a region equals the net flow out through its
boundary. In one dimension it is the fundamental theorem of calculus,
$\int\_a^b u'(x)\\,dx = u(b) - u(a)$. We use the theorem without proof; it is
proved in any text on multivariable calculus.

**Laplacian.** We want a measure of how a function compares with its
surroundings. The **Laplacian** is the divergence of the gradient (in front of
a function, $\Delta$ is this operator and not an increment as in $\Delta t$),

$$
\Delta \psi = \nabla \cdot (\nabla \psi) = \sum\_{i=1}^d \frac{\partial^2 \psi}{\partial x\_i^2}.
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
$r=0.3$ the average is $1.09$). So $\Delta \psi \gt  0$ means that $\psi$ lies
below its neighborhood average. A zero Laplacian does not mean a constant
function: $\psi=x\_1^2-x\_2^2$ has $\Delta \psi=2-2=0$ and equals its average
over every circle.

**Integration by parts.** This is the $d$-dimensional form of the
one-dimensional rule of [Integration by Parts](31_chapter_mdl-calculus-04-integral-calculus.md#subsec_mdl-integration-by-parts), and it is
the tool that moves a derivative from one factor onto the other. If $\psi$
and $\mathbf{u}$ are smooth and $\psi\\,\mathbf u$ decays fast enough at
infinity (in this section, because $\psi$ vanishes outside a bounded set or
because both factors have Gaussian tails), then

$$
\int \psi\\, (\nabla \cdot \mathbf{u})\\; d\mathbf{x} = -\int \nabla \psi \cdot \mathbf{u}\\; d\mathbf{x}.
$$

<p align="right">(38.5.5)</p>

<a id="eq_mdl-dyn-integration-by-parts" name="eq_mdl-dyn-integration-by-parts"></a>

The derivative moves from $\mathbf u$ onto $\psi$, and the sign flips.

**Proof.** The product rule gives
$\nabla \cdot (\psi \mathbf{u}) = \nabla \psi \cdot \mathbf{u} + \psi\\, \nabla \cdot \mathbf{u}$.
Integrate both sides over a ball of radius $R$ and let $R \to \infty$. By the
divergence theorem the left side is the flux of $\psi\mathbf{u}$ through the
sphere of radius $R$, which tends to zero under the decay assumption.
$\blacksquare$

Applied twice, first with $\mathbf{u} = \nabla p$ and then with the roles
exchanged, it moves a whole Laplacian across the integral sign, and the two
signs cancel:
$\int \psi\\, \Delta p = -\int\nabla \psi\cdot\nabla p = \int p\\, \Delta \psi$.

#### From Itô's Lemma to the PDE <a id="from-ito-s-lemma-to-the-pde" name="from-ito-s-lemma-to-the-pde"></a>

We now derive the equation for $p\_t$. Throughout we assume that $\mathbf f$ is
continuously differentiable in $\mathbf x$ and continuous in $t$, that $g$ is
continuous, that $p\_t$ is smooth and positive, and that derivatives in $t$ may
be taken under the integral sign.

The idea is to look at the cloud through averages. If $\phi$ is a smooth bump
equal to $1$ on a small box and $0$ outside a slightly larger one, then
$\mathbb{E}[\phi(\mathbf{X}\_t)]$ is roughly the probability of the box.
Knowing how every such average changes over time determines how the density
changes. So take any smooth **test function** $\phi : \mathbb{R}^d \to \mathbb{R}$
that vanishes outside a bounded set.

Itô's lemma ([Itô's Lemma](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-ito-lemma)) is the chain rule for SDE paths.
For $d\mathbf X=\mathbf f\\,dt+\mathbf G\\,d\mathbf W$ it adds to the ordinary
chain rule the second-order term
$\tfrac12\sum\_{ij}(\mathbf G\mathbf G^\top)\_{ij}\\,\partial\_i\partial\_j\phi$,
because the squared Brownian increment $(dW)^2$ is of size $dt$ rather than
negligible. With
$\mathbf{G} = g(t)\\, \mathbf I$ that term is $\tfrac12 g^2$ times the
Laplacian of $\phi$:

$$
d\phi(\mathbf{X}\_t) = \left(\nabla\phi \cdot \mathbf{f} + \tfrac12 g^2 \Delta\phi\right) dt + g\\, \nabla\phi \cdot d\mathbf{W}.
$$

The function changes by a drift part, the chain rule plus the Laplacian
correction, and a noise part. Now take expectations. The Itô integral of
$g\nabla\phi$ has mean zero, because each Brownian increment is independent of
the integrand at the start of that increment ([The Itô Integral](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-ito-integral)).
The noise part drops out:

$$
\frac{d}{dt}\\, \mathbb{E}[\phi(\mathbf{X}\_t)] = \mathbb{E}\\!\left[\nabla\phi \cdot \mathbf{f} + \tfrac12 g^2 \Delta\phi\right].
$$

<p align="right">(38.5.6)</p>

<a id="eq_mdl-dyn-expectation-evolution" name="eq_mdl-dyn-expectation-evolution"></a>

The average of $\phi$ changes at the average of the rate that Itô's lemma
gave. Both sides are integrals against the marginal density. Writing
$\mathbb{E}[\\,\cdot\\,] = \int (\cdot)\\, p\_t(\mathbf{x})\\, d\mathbf{x}$ and
moving $d/dt$ under the integral,

$$
\int \phi\\; \partial\_t p\_t\\; d\mathbf{x} = \int (\nabla\phi \cdot \mathbf{f})\\, p\_t\\; d\mathbf{x} + \tfrac12 g^2 \int (\Delta\phi)\\, p\_t\\; d\mathbf{x}.
$$

The derivatives on the right still act on $\phi$; we move them onto $p\_t$ with
integration by parts [Eq. 38.5.5](#eq_mdl-dyn-integration-by-parts). Because $\phi$
vanishes outside a bounded set, no boundary terms appear and no decay of $p\_t$
is needed. The drift term needs one move, with $\psi=\phi$ and
$\mathbf u=\mathbf fp\_t$; the diffusion term needs two, and its signs cancel:

$$
\int (\nabla\phi\cdot\mathbf f)\\,p\_t\\,d\mathbf x=-\int\phi\\,\nabla\cdot(\mathbf f\\,p\_t)\\,d\mathbf x,
\qquad
\int(\Delta\phi)\\,p\_t\\,d\mathbf x=\int\phi\\,\Delta p\_t\\,d\mathbf x.
$$

Substituting both gives one integral against $\phi$:

$$
\int \phi\\, \Big(\partial\_t p\_t +\nabla \cdot (\mathbf{f}\\, p\_t) - \tfrac12 g^2 \Delta p\_t\Big)\\, d\mathbf{x}=0.
$$

This holds for every test function $\phi$. The bracket is continuous, and a
continuous function that integrates to zero against every bump is zero (a bump
placed where it is positive would give a positive integral). So the bracket
vanishes pointwise, and $p\_t$ solves the **Fokker--Planck equation**, also
called the *Kolmogorov forward equation*:

$$
\partial\_t p\_t(\mathbf{x}) = -\nabla \cdot \big(\mathbf{f}(\mathbf{x}, t)\\, p\_t(\mathbf{x})\big) + \tfrac12 g(t)^2\\, \Delta p\_t(\mathbf{x}).
$$

<p align="right">(38.5.7)</p>

<a id="eq_mdl-dyn-fokker-planck" name="eq_mdl-dyn-fokker-planck"></a>

The first term is the drift's contribution, the second the noise's. For a
matrix noise $\mathbf G\\,d\mathbf W$ the second term becomes
$\tfrac12\sum\_{ij}\partial\_i\partial\_j(a\_{ij}p\_t)$ with
$\mathbf a=\mathbf G\mathbf G^\top$; Exercise
[State-dependent noise](#ex_mdl-fokker-planck-probability-flow-state-dependent-noise) works out
what changes. Risken (1996) collects the many variants of the equation
used in physics.

The derivation gives one direction only: the marginal of the SDE solves the
equation. Later we need the converse, that a solution which starts from $p\_0$
*is* the marginal, and for this the equation must have only one solution. It
does under mild conditions, which every drift we use satisfies: $g\gt 0$, and a
drift that is Lipschitz in $\mathbf x$ uniformly in $t$, that is, with a
slope in $\mathbf x$ bounded by one constant for all $t$. Among probability
densities with a given initial law the solution is then unique
(Bogachev et al. (2015) give precise statements). We use
this uniqueness without proof, and say so where we do.

#### The Heat Equation and the Two Terms <a id="the-heat-equation-and-the-two-terms" name="the-heat-equation-and-the-two-terms"></a>

Switch the drift off. The Fokker--Planck equation is then the **heat
equation**,

$$
\mathbf{f} = \mathbf{0} : \qquad \partial\_t p\_t = \tfrac12 g^2\\, \Delta p\_t.
$$

<p align="right">(38.5.8)</p>

<a id="eq_mdl-dyn-heat-equation" name="eq_mdl-dyn-heat-equation"></a>

The density rises wherever it lies below its neighborhood average. Before any
general statement, we check it at one point. Take $g=1$, $d=1$ and
$p\_t=\mathcal N(0,t)$, the law of Brownian motion started at $0$. With
$p=e^{-x^2/(2t)}/\sqrt{2\pi t}$, direct differentiation gives
$\partial\_tp=p\\,\big(\tfrac{x^2}{2t^2}-\tfrac1{2t}\big)$ and
$\partial\_{xx}p=p\\,\big(\tfrac{x^2}{t^2}-\tfrac1t\big)$. At $x=0$, $t=1$:
$p=0.399$, $\partial\_tp=-0.1995$ and $\tfrac12\partial\_{xx}p=-0.1995$. The
peak sinks at the rate the Laplacian predicts.

More generally, a Gaussian $\mathcal N(\mathbf m,v\_t\mathbf I)$ solves the heat
equation when its variance grows as $v\_t=v\_0+g^2t$ for constant $g$, or as
$v\_t=v\_0+\int\_0^tg(\tau)^2\\,d\tau$ when $g$ changes with time. This is the
$\textrm{Var}(W\_t)=t$ law of Brownian motion. Noise alone is the
*variance-exploding* family of [Noise as a Forward Process](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-why-randomness), which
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
\partial\_t p = \theta\\, \partial\_x (x\\, p) + \tfrac12 g^2\\, \partial\_{xx} p.
$$

The unknown of a partial differential equation is a whole function, and one
rarely finds it by hand. Here we are lucky. It turns out that for a Gaussian
the equation collapses to two ordinary differential equations, one for the
mean and one for the variance.

**Proposition (Gaussian solutions of the OU equation).** *Let
$p(x, t) = \mathcal{N}(x; m(t), v(t))$ be a Gaussian density with
differentiable mean $m(t)$ and variance $v(t) \gt  0$. Then $p$ solves the OU
Fokker--Planck equation if and only if*

$$
\dot{m} = -\theta m, \qquad \dot{v} = g^2 - 2\theta v.
$$

<p align="right">(38.5.9)</p>

<a id="eq_mdl-dyn-moment-odes" name="eq_mdl-dyn-moment-odes"></a>

**Proof.** For a Gaussian, $\partial\_x p = -\frac{x - m}{v}\\, p$. Direct
differentiation turns each side of the PDE into $p$ times a quadratic
polynomial in $(x - m)$:

$$
\partial\_t p = p \left[\frac{\dot m}{v}(x - m) + \frac{\dot v}{2v^2}\big((x - m)^2 - v\big)\right],
$$

while, writing $x = (x - m) + m$ in the drift term,

$$
\theta\\, \partial\_x(x p) + \tfrac{g^2}{2} \partial\_{xx} p = p \left[-\frac{\theta m}{v}(x - m) + \Big(\frac{g^2}{2v^2} - \frac{\theta}{v}\Big)\big((x - m)^2 - v\big)\right].
$$

The functions $1, (x - m), (x - m)^2$ are linearly independent, so the two
sides agree for all $x$ only when the coefficients match:
$\dot{m} = -\theta m$ from the linear term and
$\dot{v} = g^2 - 2\theta v$ from the quadratic term (the constant term
repeats the latter). $\blacksquare$

The mean decays and the variance relaxes toward $g^2/(2\theta)$. Solving the
two ODEs from $m(0)=m\_0$, $v(0)=v\_0$ gives

$$
m(t)=m\_0e^{-\theta t},\qquad v(t)=v\_0e^{-2\theta t}+\frac{g^2}{2\theta}\big(1-e^{-2\theta t}\big).
$$

For a point start, $v\_0=0$, this is the kernel
[Eq. 38.5.1](#eq_mdl-dyn-ou-marginal) at every $t\gt 0$, so the transition density of
[The Ornstein--Uhlenbeck Process](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-ornstein-uhlenbeck) solves the Fokker--Planck equation.

The fixed point $\dot m = \dot v = 0$ is $m = 0$, $v = g^2/(2\theta)$: the
stationary Gaussian is the steady state $\partial\_t p = 0$ of the PDE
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
p\_0=\tfrac12\\,\mathcal N(-2,\\,0.25)+\tfrac12\\,\mathcal N(2,\\,0.25),
$$

two well-separated modes of standard deviation $0.5$. A draw from $p\_0$ picks
a component $\mathcal N(\mu\_k,v\_k)$ and then a point from it. By the kernel
[Eq. 38.5.1](#eq_mdl-dyn-ou-marginal), $X\_t$ is $\alpha\_tX\_0$ plus an independent
$\mathcal N(0,\sigma\_t^2)$ variable. Given the component, it is therefore a
sum of two independent Gaussians, with mean $\alpha\_t\mu\_k$ and variance
$\alpha\_t^2v\_k+\sigma\_t^2$, and averaging over the component gives the
marginal: the mixture of the evolved components. With $\theta=1$,
$g=\sqrt2$ it is the mixture of
$\mathcal N\big(\pm2e^{-t},\\,1-0.75\\,e^{-2t}\big)$, in closed form at every
time.

The same fact can be read off the Fokker--Planck equation, which is linear in
$p$. A mixture $w\_1p^{(1)}\_t+w\_2p^{(2)}\_t$ of solutions is therefore a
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
are evaluated on a grid at $t=0.25$, $1$ and $3$, with $\partial\_t$ by a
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

The residual is three to five orders of magnitude below $\partial\_tp$ at each
time ($4\times10^{-6}$ against $0.44$ at $t=0.25$; at $t=3$ the density barely
moves, and $10^{-6}$ stands against $3\times10^{-3}$), and the finer grid
divides it by four at all three times. What is left is truncation error. The
argument did not need this computation; the cell guards against a slip in the
code on which all later experiments rely.

### The Score Function <a id="sec_mdl-score-function" name="sec_mdl-score-function"></a>

The smoothing term of the Fokker--Planck equation will turn out to be
transport in disguise, and the velocity of that transport is built from one
field, the gradient of $\log p\_t$. The identity
$\nabla p=p\\,\nabla\log p$ puts it inside the Laplacian
([The Continuity Equation and the Probability-Flow ODE](#sec_mdl-continuity-equation)). Every construction from there on
needs this field, so we look at it first, with the mixture as the main
example.

#### Definition and Geometry <a id="definition-and-geometry" name="definition-and-geometry"></a>

The question is which direction, from a point $\mathbf x$, leads most quickly
toward more probable points. The **score** of a density $p\_t$ answers it:

$$
\mathbf{s}\_t(\mathbf{x}) = \nabla\_{\mathbf{x}} \log p\_t(\mathbf{x}).
$$

<p align="right">(38.5.10)</p>

<a id="eq_mdl-dyn-score-def" name="eq_mdl-dyn-score-def"></a>

The score is a vector field over data space that points uphill on the
log-density. The gradient is with respect to the input $\mathbf{x}$, not the
parameters of a model; [The Score and the Fisher Divergence](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-fisher-divergence) introduced this
data score and contrasted it with the parameter score of maximum likelihood.

The length of $\mathbf s\_t$ is the rate at which $\log p\_t$ increases,
$\\|\nabla p\_t\\|/p\_t$. It is therefore large where the density is small but
changing, in the tails and in the valleys between modes, and not where the
density is large. The score vanishes at the critical points of $p\_t$: modes,
minima and saddles, which its derivative tells apart.

Take a Gaussian first. For
$p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf I)$ the
log-density is $-\\|\mathbf{x} - \boldsymbol{\mu}\\|^2 / (2v) + \textrm{const}$,
so

$$
\nabla \log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}.
$$

<p align="right">(38.5.11)</p>

<a id="eq_mdl-dyn-gaussian-score" name="eq_mdl-dyn-gaussian-score"></a>

This is the linear spring of [The Score and the Fisher Divergence](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-fisher-divergence): it pulls
toward the mean, and it is stiffer for smaller variance. With $\mu=0$,
$v=0.25$ and $x=1$ it is $-4$, four times the pull at unit variance. For a
general covariance the spring is
$-\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu})$.
Figure: The score $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$ of a… shows the score field of a two-mode density
in two dimensions.

![The score $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$ of a two-component Gaussian mixture, drawn over density contours. The arrows point uphill and vanish at critical points; the orange points mark the two modes, and the symmetry point between them is another zero, with different curvature. Arrows have the true length $\\|\nabla p\\|/p$, capped at $4$ in the far tails, where it grows without bound; they are short near the modes and the saddle.](img/mdl-dyn-score-field.svg)

<a id="fig_mdl-dyn-score-field" name="fig_mdl-dyn-score-field"></a>

#### The Score of a Gaussian Mixture <a id="the-score-of-a-gaussian-mixture" name="the-score-of-a-gaussian-mixture"></a>

Our data density is a mixture, so we need its score in a form we can evaluate
and read. For $p(x) = \sum\_k w\_k\\, N\_k(x)$ with weights $w\_k$ and components
$N\_k(x)=\mathcal{N}(x; \mu\_k, v\_k)$, differentiate $\log p$ directly:

$$
\nabla \log p(x) = \frac{\sum\_k w\_k \nabla N\_k(x)}{\sum\_j w\_j N\_j(x)} = \sum\_k r\_k(x) \left(-\frac{x - \mu\_k}{v\_k}\right), \qquad r\_k(x) = \frac{w\_k N\_k(x)}{\sum\_j w\_j N\_j(x)}.
$$

<p align="right">(38.5.12)</p>

<a id="eq_mdl-dyn-mixture-score" name="eq_mdl-dyn-mixture-score"></a>

The mixture's score is a weighted average of the component springs. The weight
$r\_k(x)$ is the *responsibility* of component $k$, the posterior probability
that a point at $x$ came from it, as in [The Score and the Fisher Divergence](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-fisher-divergence).
For two components with equal weights, means $\pm\mu$ and a common variance
$v\_0$, the responsibilities reduce to a logistic function of $x$ and the
score has the closed form

$$
s\_0(x) = \frac{\mu \tanh\\!\left(\mu x / v\_0\right) - x}{v\_0}.
$$

<p align="right">(38.5.13)</p>

<a id="eq_mdl-dyn-tanh-score" name="eq_mdl-dyn-tanh-score"></a>

Near each mode $\tanh \to \pm 1$ and the score is the local spring
$-(x \mp \mu)/v\_0$. For the running mixture, $\mu=2$ and $v\_0=0.25$, it is
$s\_0(x)=8\tanh(8x)-4x$. At $x = 0$ the score vanishes, the third critical
point, and it grows from zero with slope

$$
s\_0'(0)=\frac{\mu^2-v\_0}{v\_0^2}=60.
$$

A positive slope means that $x=0$ is a minimum of the density, a repeller of
the uphill flow $\dot x=s\_0(x)$. The mixture has two modes exactly when
$\mu^2\gt v\_0$; for $\mu^2\le v\_0$ they merge into one (Exercise
[Mode merging](#ex_mdl-fokker-planck-probability-flow-mode-merging)).

In code we use the general formula [Eq. 38.5.12](#eq_mdl-dyn-mixture-score), with a
numerically stable softmax for the responsibilities, because the later
experiments need the score of $p\_t$ at every time. The tanh form, the zeros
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
$q\_t$ obey? Probability is neither created nor destroyed, so the mass inside a
fixed region $\Omega$ can change only by flowing across its boundary.
Particles cross a small patch of boundary at the rate density times velocity.
We call this flux density the **probability current**,
$\mathbf j=q\\,\mathbf u$: at each point it gives the rate, per unit area, at
which probability crosses a surface placed there. The mass balance of the
region is

$$
\frac{d}{dt} \int\_\Omega q\_t\\; d\mathbf{x} = -\oint\_{\partial\Omega} \mathbf j \cdot \mathbf{n}\\; dS = -\int\_\Omega \nabla \cdot (q\_t \mathbf{u})\\; d\mathbf{x},
$$

<p align="right">(38.5.14)</p>

<a id="eq_mdl-dyn-mass-balance" name="eq_mdl-dyn-mass-balance"></a>

where the divergence theorem [Eq. 38.5.3](#eq_mdl-dyn-divergence-theorem) turned the
boundary flux into a volume integral. The mass inside changes at minus the net
outflow. Since $\Omega$ is arbitrary, the integrands agree pointwise, which
gives the **continuity equation**:

$$
\partial\_t q\_t + \nabla \cdot (q\_t\\, \mathbf{u}) = 0.
$$

<p align="right">(38.5.15)</p>

<a id="eq_mdl-dyn-continuity" name="eq_mdl-dyn-continuity"></a>

The density at a point falls at the rate at which the current diverges there.
In one dimension the balance reads
$\partial\_t \int\_a^b q\\,dx = j(a) - j(b)$: what flows in at $a$ minus what
flows out at $b$.
Figure: The continuity equation as a flux balance draws it.

![The continuity equation as a flux balance. The velocity is here a constant drift $f$ and the density is written $p$: the density $p(x)$ (blue) is carried by $f$, giving the probability current $j(x)=f\\,p(x)$. On the window from $a$ to $b$ on the right flank of the bump, the mass inside (orange) grows at the rate $j(a)-j(b)$, the net inflow: more current enters at $a$ than leaves at $b$ because the density is higher at $a$.](img/mdl-dyn-fokker-planck-flux.svg)

<a id="fig_mdl-dyn-fokker-planck-flux" name="fig_mdl-dyn-fokker-planck-flux"></a>

The balance also says what happens at the edges of the domain. On all of
$\mathbb R^d$ we assume that the current decays at infinity. For the
Fokker--Planck equation this means that $\mathbf fp\_t$ and $\nabla p\_t$ decay,
which Gaussian tails ensure even though the OU drift grows linearly. Integrating
[Eq. 38.5.15](#eq_mdl-dyn-continuity) over $\mathbb{R}^d$ then gives
$\frac{d}{dt}\int q\_t = 0$: total probability is conserved. On a bounded
domain a *reflecting* boundary imposes $\mathbf j\cdot\mathbf n=0$, so mass is
conserved there too, while an *absorbing* boundary imposes $q=0$, and mass can
leave.

Two small cases show the equation at work in one dimension. For a translation,
$u=c$, the equation is $\partial\_tq+c\\,\partial\_xq=0$, solved by
$q\_t(x)=q\_0(x-ct)$: the profile slides without changing shape. For a
contraction, $u=-x$, every particle moves as $x(t)=x(0)e^{-t}$, the cloud
shrinks by the factor $e^{-t}$, and since the mass of each interval is
preserved, the density carried along each trajectory rises by $e^{t}$.

The contraction suggests a general rule for the density seen by a moving
particle. Expanding the divergence with the product rule,

$$
\nabla\cdot(q\\,\mathbf u)=\mathbf u\cdot\nabla q+q\\,\nabla\cdot\mathbf u,
$$

the continuity equation becomes $\partial\_tq+\mathbf u\cdot\nabla q=-q\\,\nabla\cdot\mathbf u$.
The left side is the rate of change of $q$ along a trajectory
$\mathbf x(t)$ of $\dot{\mathbf x}=\mathbf u$, by the chain rule. Dividing by
$q$,

$$
\frac{d}{dt}\log q\_t(\mathbf{x}(t)) = -\nabla \cdot \mathbf{u}(\mathbf{x}(t), t).
$$

<p align="right">(38.5.16)</p>

<a id="eq_mdl-dyn-log-density-rule" name="eq_mdl-dyn-log-density-rule"></a>

Along a trajectory the log-density falls at the rate of the local expansion.
For the contraction, $\nabla\cdot u=-1$ and the log-density rises at rate
$1$, as computed above. The trajectories of $\dot{\mathbf x}=\mathbf u$ are
called the **characteristics** of the continuity equation. The rule is the
instantaneous change of variables of [Continuous Normalizing Flows](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-continuous-normalizing-flows),
proved there along trajectories.

#### Diffusion as Transport <a id="diffusion-as-transport" name="diffusion-as-transport"></a>

The Fokker--Planck equation [Eq. 38.5.7](#eq_mdl-dyn-fokker-planck) is not yet a
continuity equation: next to the transport term $-\nabla \cdot (\mathbf{f} p)$
it has a Laplacian. The chain rule turns the Laplacian into a transport term.
It is a one-line calculation, and the most consequential one of the section.
Wherever $p \gt  0$,

$$
\nabla p = p\\, \nabla \log p,
$$

<p align="right">(38.5.17)</p>

<a id="eq_mdl-dyn-grad-log" name="eq_mdl-dyn-grad-log"></a>

which is the derivative of $\log p$ written backward, and therefore

$$
\tfrac12 g^2\\, \Delta p = \tfrac12 g^2\\, \nabla \cdot (\nabla p) = \nabla \cdot \big(p \cdot \tfrac12 g^2 \nabla \log p\big).
$$

<p align="right">(38.5.18)</p>

<a id="eq_mdl-dyn-diffusion-as-transport" name="eq_mdl-dyn-diffusion-as-transport"></a>

The diffusion term is the divergence of a current, the density times
$+\tfrac12 g^2\nabla\log p$. Moved to the left side of a continuity equation
it appears with a minus sign, as a velocity $-\tfrac12 g^2\nabla\log p$.

**Proposition (Fokker--Planck is a continuity equation).** *Wherever
$p\_t \gt  0$, the Fokker--Planck equation [Eq. 38.5.7](#eq_mdl-dyn-fokker-planck) is
equivalent to*

$$
\partial\_t p\_t + \nabla \cdot (p\_t\\, \mathbf{u}\_t) = 0, \qquad \mathbf{u}\_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\\, \nabla \log p\_t(\mathbf{x}).
$$

<p align="right">(38.5.19)</p>

<a id="eq_mdl-dyn-pf-velocity" name="eq_mdl-dyn-pf-velocity"></a>

**Proof.** Substitute [Eq. 38.5.18](#eq_mdl-dyn-diffusion-as-transport) into
[Eq. 38.5.7](#eq_mdl-dyn-fokker-planck) and merge the two divergences:

$$
\begin{aligned}
\partial\_t p
&= -\nabla \cdot (\mathbf{f} p) + \nabla \cdot \big(p \cdot \tfrac12 g^2 \nabla \log p\big) \\
&= -\nabla \cdot \big(p\\, [\mathbf{f} - \tfrac12 g^2 \nabla \log p]\big). \qquad \blacksquare
\end{aligned}
$$

At the level of densities, the SDE moves probability as if each particle
followed the velocity $\mathbf u\_t$: the drift plus a push down the
log-density gradient. The corresponding current is

$$
\mathbf j=\mathbf f\\,p\_t-\tfrac12g^2\\,\nabla p\_t=p\_t\\,\mathbf u\_t.
$$

<p align="right">(38.5.20)</p>

<a id="eq_mdl-dyn-probability-current" name="eq_mdl-dyn-probability-current"></a>

The heat equation shows what this velocity looks like. Take $\mathbf f=0$ and
$p\_t=\mathcal N(0,v\_t)$ in one dimension with $v\_t=v\_0+g^2t$. The score is
$-x/v\_t$, so

$$
u\_t(x)=-\tfrac12g^2\Big(-\frac{x}{v\_t}\Big)=\frac{g^2}{2v\_t}\\,x.
$$

The velocity points away from the center and is proportional to the distance
from it, and it weakens as the density widens. The ODE $\dot x=g^2x/(2v\_t)$
separates: $\frac{d}{dt}\log x=\frac{g^2}{2v\_t}=\frac12\frac{d}{dt}\log v\_t$,
so

$$
x(t)=x(0)\sqrt{v\_t/v\_0}.
$$

<p align="right">(38.5.21)</p>

<a id="eq_mdl-dyn-heat-pf-solution" name="eq_mdl-dyn-heat-pf-solution"></a>

Every particle is stretched by the same factor, and a Gaussian stretched by
$\sqrt{v\_t/v\_0}$ has variance $v\_t$, which is the variance that Brownian
motion produces. With $v\_0=g=1$ and $t=3$ every particle doubles its distance
from the center. A Brownian particle started at $x=1$ instead lands at $1$
plus a draw of standard deviation $\sqrt3\approx1.73$. The two processes
agree on the histogram at every time but move individual particles differently
(Figure: The heat equation $\partial\_tp=\frac12\partial\_{xx}p$ from…).

![The heat equation $\partial\_tp=\frac12\partial\_{xx}p$ from $p\_0=\mathcal N(0,1)$, solved as a flow. (a) The density at $t=0$ and at $t=3$, with the velocity $u\_0(x)=x/2$ drawn as arrows on the axis: outward and proportional to distance. The particle at $x=1$ moves to $x=2$ by $t=3$, and the density it carries halves. (b) Flow trajectories $x(0)\sqrt{1+t}$, smooth and never crossing, against three Brownian paths from $x=1$ and their one-standard-deviation envelope $1\pm\sqrt t$.](img/mdl-dyn-diffusion-outward-flow.svg)

<a id="fig_mdl-dyn-diffusion-outward-flow" name="fig_mdl-dyn-diffusion-outward-flow"></a>

There is a limit to this construction. As $v\_0\to0$ the velocity at small
times is $g^2x/(2g^2t)=x/(2t)$, which is unbounded as $t\to0$. A
deterministic flow can spread a point mass into a Gaussian only through a
field that blows up at the start, because a Lipschitz flow maps one point to
one point.

The next cell runs this example. From one draw of $20{,}000$ points of
$\mathcal N(0,1)$ it forms a Brownian cloud at $t=3$ (adding an independent
$\mathcal N(0,3)$ increment) and a flow cloud by integrating
$\dot x=x/(2(1+t))$ with Heun's method ([Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta)).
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
$\mathbf u\_t$ gives an ODE,

$$
\frac{d\mathbf{x}}{dt} = \mathbf{u}\_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\\, \nabla \log p\_t(\mathbf{x}),
$$

<p align="right">(38.5.22)</p>

<a id="eq_mdl-dyn-pf-ode" name="eq_mdl-dyn-pf-ode"></a>

the **probability-flow ODE** (Song, 2021). The next proposition is
the first of the two results that generative models take from this section.

**Proposition (the deterministic twin).** *Let $p\_t$ be the marginal density
of $d\mathbf{X} = \mathbf{f}\\,dt + g\\,d\mathbf{W}$,
$\mathbf{X}\_0 \sim p\_0$, assumed smooth and positive, so that it solves the
Fokker--Planck equation. Suppose that $\mathbf u\_t$ is
continuous in $t$, continuously differentiable in $\mathbf x$, and Lipschitz
in $\mathbf x$ with a constant that does not depend on $t$. Let
$\mathbf{x}(t)$ solve [Eq. 38.5.22](#eq_mdl-dyn-pf-ode) with
$\mathbf{x}(0) \sim p\_0$. Then $\mathbf{x}(t) \sim p\_t$ for every $t$: the ODE
and the SDE share all time-marginals.*

**Proof.** By the existence and uniqueness theorem of
[Existence and Uniqueness](35_chapter_mdl-dynamics-01-notation.md#sec_mdl-ode-existence-uniqueness), a field that is Lipschitz with a
constant independent of $t$ has exactly one trajectory through every point,
forward and backward, so its time-$t$ map is a bijection of $\mathbb R^d$. Let
$q\_t$ be the density of the ODE's state. There is no circle here: the field
$\mathbf{u}\_t$ is built from $p$, not from $q$, so it is a known velocity and
$q\_t$ obeys the continuity equation
$\partial\_t q + \nabla \cdot (q \mathbf{u}\_t)=0$. By the previous
proposition $p\_t$ solves the same equation, and both start from
$q\_0 = p\_0$. The derivation of the log-density rule
[Eq. 38.5.16](#eq_mdl-dyn-log-density-rule) used only this PDE, so along each
characteristic $\log q\_t$ and $\log p\_t$ change at the same rate
$-\nabla\cdot\mathbf u\_t$, and they start equal. Since the characteristics
reach every point, $q\_t = p\_t$ everywhere. $\blacksquare$

The Lipschitz hypothesis holds for the OU drift and for the score of a
Gaussian or a Gaussian mixture with positive component variances, whose
slope is bounded for $t$ in $[0,T]$.

The marginals agree; the paths do not. An SDE path is jagged and crosses
other paths. An ODE trajectory is smooth, and two trajectories never meet at
the same point at the same time, by uniqueness (panel (b) of
Figure: The heat equation $\partial\_tp=\frac12\partial\_{xx}p$ from…).

The ODE also gives a likelihood. Integrating the log-density rule
[Eq. 38.5.16](#eq_mdl-dyn-log-density-rule) with $q\_t=p\_t$ along a trajectory from $0$
to $T$ gives

$$
\log p\_0(\mathbf{x}(0)) = \log p\_T(\mathbf{x}(T)) + \int\_0^T \nabla \cdot \mathbf{u}\_t(\mathbf{x}(t))\\; dt.
$$

<p align="right">(38.5.23)</p>

<a id="eq_mdl-dyn-pf-likelihood" name="eq_mdl-dyn-pf-likelihood"></a>

The log-density of a data point is the log-density of its image at time $T$,
which is nearly Gaussian and easy to evaluate, plus the accumulated expansion
along the way. With a learned score in place of the exact one this is, up to
solver error, the log-density of the *model* defined by that field
(Song, 2021). It is one of the two numbers by which the likelihood
of a diffusion model is reported; the other is a variational bound
([Section 17.6](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-design-space)).

#### SDE and ODE Marginals Compared <a id="sde-and-ode-marginals-compared" name="sde-and-ode-marginals-compared"></a>

The heat flow was a stretch of one Gaussian. On the mixture the proposition
has more to do: the density changes shape, from two modes to one, and the
jagged and the smooth process must still agree on it at every time. From one
sample of $p\_0$ we launch two clouds of $20{,}000$ particles: one follows the
SDE with Euler--Maruyama steps, the other the probability-flow ODE with Heun
steps and the exact score. As a yardstick we compute the one-sample
Kolmogorov--Smirnov distance of each cloud to the exact CDF of $p\_t$, the
largest gap between the empirical and the exact CDF. For an exact sample of
size $n$ this distance exceeds $1.36/\sqrt n$ only $5\\%$ of the time. Before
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
is no alarm: the band is a $5\\%$ threshold, and an exact sample crosses it one
time in twenty. At $t=0.25$ the marginal is still bimodal, and both
histograms reproduce its two modes; by $t=1$ it has a single mode (the
merging time is $0.78$, Exercise
[Mode merging](#ex_mdl-fokker-planck-probability-flow-mode-merging)).

Now the guess. The ODE's distance is the same at all three times, to every
digit printed. A strictly increasing map that carries $p\_0$ to $p\_t$ carries
the sample's empirical CDF along with it, so the ODE cloud keeps the distance
its starting sample had and adds only solver error. The SDE cloud is redrawn
by the noise at every step, and its distance fluctuates.

### Time Reversal <a id="sec_mdl-time-reversal" name="sec_mdl-time-reversal"></a>

The forward SDE turns data into noise. Generation needs the process played
backward, from noise to data. This may sound impossible: the heat equation
cannot be solved backward from an arbitrary final density, because smoothing
destroys detail that nothing can restore. We do not solve it backward. The
forward family $p\_t$ is given, and we ask only for a process that visits it
in reverse order (Figure: The forward marginals of the running mixture…); its drift will
contain $\nabla\log p\_t$, which carries the destroyed detail. The
probability-flow ODE is one such process, integrated backward. For the SDE
the answer is less obvious: the backward process is again a diffusion, and
its drift carries twice the score correction of the ODE.

![The forward marginals of the running mixture $p\_0=\frac12\mathcal N(-2,0.25)+\frac12\mathcal N(2,0.25)$ under OU with $\theta=1$, $g=\sqrt2$, exact at every time. The reverse processes of this section run the same marginals from right to left. The flat top at $t\approx0.78$ is where the two modes merge.](img/mdl-dyn-forward-reverse.svg)

<a id="fig_mdl-dyn-forward-reverse" name="fig_mdl-dyn-forward-reverse"></a>

#### Bayes' Rule on an Infinitesimal Step <a id="bayes-rule-on-an-infinitesimal-step" name="bayes-rule-on-an-infinitesimal-step"></a>

To reverse one small step we use Bayes' rule to ask where a particle came
from. Over a short interval $\tau$ the forward step is the Euler--Maruyama
Gaussian ([The Euler--Maruyama Scheme](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-euler-maruyama)):

$$
p(\mathbf{x}\_{t+\tau} \mid \mathbf{x}\_t) \approx \mathcal{N}\big(\mathbf{x}\_{t+\tau};\\; \mathbf{x}\_t + \mathbf{f}(\mathbf{x}\_t, t)\\,\tau,\\; g^2 \tau\\, \mathbf I\big).
$$

Now condition on the endpoint $\mathbf{x}\_{t+\tau} = \mathbf{y}$. Bayes' rule
gives the probable starting points as the forward kernel reweighted by the
marginal at time $t$:

$$
p(\mathbf{x}\_t = \mathbf{x} \mid \mathbf{x}\_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\\; p\_t(\mathbf{x}).
$$

A starting point is likely if it could have reached $\mathbf y$ and if it was
likely to begin with. Take logarithms and expand $\log p\_t(\mathbf{x})$ around
the endpoint:
$\log p\_t(\mathbf{x}) \approx \log p\_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y}) \cdot \nabla \log p\_t(\mathbf{y})$.
The step $\mathbf x-\mathbf y$ is of size $\sqrt{\tau}$, so the neglected
quadratic term is of order $\tau$ and changes the posterior only at higher
order. To the same order we may evaluate $\mathbf f$ at $\mathbf y$ instead of
$\mathbf x$, since $\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)$ is of size
$\sqrt\tau$ and is multiplied by $\tau$. Now a linear term added to a
Gaussian exponent shifts the mean by the variance times the slope and leaves
the variance alone (complete the square). The exponent is
$-\\|\mathbf{x} - (\mathbf{y} - \mathbf{f}(\mathbf y,t)\\,\tau)\\|^2 / (2 g^2 \tau)$,
the variance is $g^2\tau$ and the slope is $\nabla \log p\_t(\mathbf{y})$:

$$
p(\mathbf{x} \mid \mathbf{y}) \approx \mathcal{N}\big(\mathbf{x};\\; \mathbf{y} - [\mathbf{f}(\mathbf{y}, t) - g^2 \nabla \log p\_t(\mathbf{y})]\\,\tau,\\; g^2 \tau\\, \mathbf I\big).
$$

<p align="right">(38.5.24)</p>

<a id="eq_mdl-dyn-reverse-step" name="eq_mdl-dyn-reverse-step"></a>

A backward step is a Gaussian kick of the same variance $g^2\tau$, whose
drift is the forward drift corrected by the full $g^2$ times the score. The
marginal $p\_t$ acts as a prior that bends the reversed step toward where the
data density was.

#### The Reverse-Time SDE <a id="the-reverse-time-sde" name="the-reverse-time-sde"></a>

The one-step calculation is a heuristic: it expands to first order and starts
from an approximate kernel. Anderson (1982) proved that it gives the
right answer for the whole process. We state his theorem without proof: the
time reversal of the diffusion $d\mathbf{X} = \mathbf{f}\\,dt + g\\,d\mathbf{W}$
is the **reverse-time SDE**

$$
d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\\, \nabla\_{\mathbf{x}} \log p\_t(\mathbf{X})\big]\\,dt + g(t)\\, d\bar{\mathbf{W}},
$$

<p align="right">(38.5.25)</p>

<a id="eq_mdl-dyn-reverse-sde" name="eq_mdl-dyn-reverse-sde"></a>

integrated from $t = T$ down to $t = 0$. Here $\bar{\mathbf{W}}$ is a Brownian
motion that runs backward in time; in a simulation it means a fresh Gaussian
increment at each backward step. Started from $\mathbf{X}\_T \sim p\_T$, the
process has marginal $p\_t$ at every intermediate time, and at $t=0$ it
delivers the data density. The theorem identifies the reversed process as a
whole; below we prove only the statement about marginals, which is the part
that sampling needs.

Read as steps, the display is the calculation of the previous subsection.
Going from $t+\tau$ down to $t$ is a step with $dt=-\tau$, so the particle
moves by $-[\mathbf f-g^2\nabla\log p\_t]\\,\tau$ plus a kick of variance
$g^2\tau$, and this is the Gaussian [Eq. 38.5.24](#eq_mdl-dyn-reverse-step). A clock
that runs forward is easier to compute with. In the **reversed clock**
$\bar t=T-t$ the same process is an ordinary SDE with drift
$-\mathbf f+g^2\\,\nabla\log p\_t$ and noise $g$: the drift changes sign with
the direction of time, and the noise does not care.

The smallest case can be checked by hand. Take OU at stationarity,
$p\_t=\mathcal N(0,1)$ for all $t$, with $\theta=1$, $g=\sqrt2$ and score
$-x$. The probability-flow velocity is
$-x-\tfrac12\cdot2\cdot(-x)=0$: the ODE particles do not move, so the cloud
stays $\mathcal N(0,1)$. In the reversed clock the reverse SDE has drift
$-f+g^2s\_t=x-2x=-x$ and noise $\sqrt2$, which is the same OU process.
Stationary OU is its own reverse.

With $\tfrac12g^2$ in place of $g^2$ the reverse drift would be
$x-x=0$, and the cloud would spread like Brownian motion instead of staying
put. So the reverse SDE needs the full factor $g^2$, twice the correction of
the ODE. A family of samplers explains the factor.

**Proposition (one family, marginals fixed).** *Let $p\_t$ be the marginal
density of the forward SDE, under the hypotheses of the deterministic-twin
proposition and with $\mathbf f$ Lipschitz in $\mathbf x$. For any
$\lambda \ge 0$, the reverse-time SDE with noise amplitude $\lambda g$ and
drift*

$$
\mathbf{b}\_\lambda = \mathbf{f} - \tfrac{1 + \lambda^2}{2}\\, g^2\\, \nabla \log p\_t
$$

<p align="right">(38.5.26)</p>

<a id="eq_mdl-dyn-reverse-family" name="eq_mdl-dyn-reverse-family"></a>

*has marginals $p\_t$ when started from $p\_T$. The choice $\lambda = 1$ is
Anderson's reverse SDE [Eq. 38.5.25](#eq_mdl-dyn-reverse-sde); the choice
$\lambda = 0$ is the probability-flow ODE [Eq. 38.5.22](#eq_mdl-dyn-pf-ode).*

The more noise a sampler injects, the larger its score correction.

**Proof.** Work in the reversed clock $\bar t = T - t$ and let
$q\_{\bar t} = p\_{T-\bar t}$, the density evolution played in reverse, so that
$\partial\_{\bar t} q = -\partial\_t p = \nabla \cdot (\mathbf{f} q) - \tfrac12 g^2 \Delta q$,
with $\mathbf f$ and $g$ evaluated at forward time $T-\bar t$. A process
$d\mathbf{Y} = \mathbf{b}'\\,d\bar t + \lambda g\\, d\mathbf{W}$ in the reversed
clock has its own Fokker--Planck equation
$\partial\_{\bar t} q = -\nabla \cdot (q\\, \mathbf{b}') + \tfrac{\lambda^2}{2} g^2 \Delta q$.
For the two to agree we need

$$
-\nabla \cdot (q\\, \mathbf{b}') = \nabla \cdot (\mathbf{f} q) - \tfrac{1 + \lambda^2}{2} g^2 \Delta q = \nabla \cdot \Big(q \Big[\mathbf{f} - \tfrac{1 + \lambda^2}{2} g^2 \nabla \log q\Big]\Big),
$$

where *both* Laplacians were converted to transport form with
[Eq. 38.5.18](#eq_mdl-dyn-diffusion-as-transport). The equation holds for
$\mathbf{b}' = -\mathbf{f} + \tfrac{1+\lambda^2}{2} g^2 \nabla \log q$. A
drift $\mathbf b'$ in the reversed clock is a drift $-\mathbf b'$ in forward
time, which gives [Eq. 38.5.26](#eq_mdl-dyn-reverse-family). It remains to pass from
equal evolution equations and the equal start $q\_0 = p\_T$ to equal marginals,
and this is the step that needs uniqueness. For $\lambda = 0$ it is the
argument along characteristics of the deterministic twin. For $\lambda \gt  0$
it is the uniqueness stated after [Eq. 38.5.7](#eq_mdl-dyn-fokker-planck), which we
did not prove; it applies because $\mathbf b'$ is Lipschitz when $\mathbf f$
and $\mathbf u\_t$ are. $\blacksquare$

The proof also explains the factor of two. A reverse process with noise
$\lambda g$ smooths its own density, so its drift must undo two smoothings.
One $\tfrac12 g^2 \nabla \log p\_t$ cancels the forward smoothing; that is the
whole correction of the probability-flow ODE, which injects no noise. A
further $\tfrac{\lambda^2}2 g^2 \nabla \log p\_t$ compensates the smoothing by
the reverse process's own noise. Anderson's $\lambda = 1$ contains both
halves. The marginals do not determine the drift, though: any other drift
with the same marginals differs from $\mathbf b'$ by a field $\mathbf w$ with
$\nabla\cdot(q\mathbf w)=0$, and Exercise
[Divergence-free velocity fields](#ex_mdl-fokker-planck-probability-flow-divergence-free) builds such
fields.

What is the freedom good for? Noise lets a sampler forget. An error in the
distribution of the state, from a start that is not quite $p\_T$ or from an
earlier step, is carried by the ODE all the way to $t=0$: its map is a
bijection and loses nothing. The noise of an SDE washes part of the error
out (Exercise
[Prior mismatch, ODE versus SDE](#ex_mdl-fokker-planck-probability-flow-prior-mismatch) makes both
statements exact). In exchange the score term is larger, and a long noisy
step adds error of its own. Diffusion-model samplers choose $\lambda$ with
this in mind ([Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers)). Whatever the choice, the
sampler needs the same field $\nabla\log p\_t$, so one estimate of the score
serves the whole family.

Figure: Reverse-time trajectories from the same four starting points at… shows three values of $\lambda$ on the
running mixture. The deterministic paths split toward the two modes near
$\bar t\approx2.2$, that is, near forward time $0.78$, where the marginal
stops being bimodal.

![Reverse-time trajectories from the same four starting points at $t=T$, using the exact score of the running mixture with drift $\mathbf{f} - \tfrac{1+\lambda^2}{2} g^2 \nabla \log p\_t$ and noise $\lambda g$. The probability-flow ODE ($\lambda = 0$) is deterministic; $\lambda = 0.5$ and Anderson's reverse SDE ($\lambda = 1$) add noise and a larger score correction. The three histograms at $t=0$, of $20{,}000$ particles each (right), agree with the data density $p\_0$.](img/mdl-dyn-lambda-family.svg)

<a id="fig_mdl-dyn-lambda-family" name="fig_mdl-dyn-lambda-family"></a>

#### Reverse-Time Sampling <a id="reverse-time-sampling" name="reverse-time-sampling"></a>

Let us generate data, with the exact score in place of a trained network. For
this one experiment we make the data lopsided. The modes keep their places
and widths, but four fifths of the mass go to the left:
$p\_0=0.8\\,\mathcal N(-2,0.25)+0.2\\,\mathcal N(2,0.25)$. A sampler that starts
from symmetric noise must then get the proportions right as well as the
modes, and that is a test it can fail.

We draw $20{,}000$ points from $\mathcal{N}(0, 1)$, which stands in for $p\_T$
at $T = 3$, and integrate Anderson's reverse SDE down to $t = 0$ with
Euler--Maruyama steps in the reversed clock. The cell first measures how far
$p\_T$ is from $\mathcal N(0,1)$, then compares the sample with the data: the
mass to the left of the origin, the means and widths of the modes, and the
KS distance to $p\_0$ beside that of an exact sample of the same size.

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
[The Score and the Fisher Divergence](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-fisher-divergence) found. Not at $t=3$ either. There the two
components are almost the same Gaussian, and the responsibility of the left
one is close to its weight, $0.8$, wherever a particle sits. But the two
springs nearly coincide as well: they differ by $2m\_t/v\_t$, for component
means $\mp m\_t$ and variance $v\_t$, which is $0.2$ at $t=3$ against $16$ at
$t=0$. Averaging two almost equal springs with the weights $0.8$ and $0.2$
gives a small steady push to the left and decides no particle's mode.

The weights act in between, while the modes separate. The two components are
equally responsible at the point $x^\ast\_t=v\_t\ln(0.8/0.2)/(2m\_t)$. A particle
to the left of this point more probably came from the left component, and
under the reverse process it will more probably end there. At $t=3$ the
watershed lies at $x^\ast\approx7$, far to the right of every particle. At
$t=1$ it has come in to $0.85$, so a particle at $x=+0.5$ is still more
likely to end on the left than on the right. At $t=0$ it sits at $0.09$, in
the valley, and by then the valley is empty. At high noise the weights are
everywhere and decide nothing; at low noise they would decide, and no
particle is there.

The start was not quite right, and it hardly mattered. With unequal weights
$p\_T$ has not forgotten the data altogether: its mean is
$-1.2\\,e^{-3}\approx-0.06$, and the first line shows a gap of up to $0.0145$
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
([The Euler--Maruyama Scheme](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-euler-maruyama)), so its output carries a bias
proportional to the step. The bias sits in the widths, but one run cannot
measure it there: the Monte Carlo error of a width estimated from $M$
samples is the width divided by $\sqrt{2M}$, about $0.003$ for the left mode
with its $16{,}000$ samples and $0.006$ for the right mode with $4{,}000$.

The bias can be isolated without sampling. For Gaussian data
$\mathcal N(2,0.25)$, the right mode alone, the marginal is a Gaussian
$\mathcal N(m\_t,v\_t)$ with score $-(x-m\_t)/v\_t$, so every reverse step is
affine in $x$, and the mean $m$ and the variance $V$ of the sampler's state
follow an exact recursion. With $\kappa\_t=\theta-g^2/v\_t$ the slope of the
reverse drift, it reads $m\leftarrow m+\Delta t\\,(\kappa\_tm+g^2m\_t/v\_t)$ and
$V\leftarrow(1+\kappa\_t\Delta t)^2V+g^2\Delta t$. Started from the exact
$p\_T$, the recursion has no error but the discretization. The cell evaluates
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
$\theta-g^2/v\_0=1-8=-7$ at $t=0$ against $-1$ near $t=T$, so each step errs
more. And an error made early in the reverse run is contracted by every
later step, through the factor $(1+\kappa\_t\Delta t)^2\lt 1$ of the recursion,
while an error made in the last steps reaches the output as it is. For
narrower data the slope $\theta-g^2/v\_0$ grows without bound, and the step
then meets the stability limit of [Stiffness and Implicit Methods](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-stiffness-implicit); here
we are far from it. Exercise
[Placing the steps](#ex_mdl-fokker-planck-probability-flow-step-placement) measures both
effects and looks for the best placement.

All of this rested on a score we could write down. The data were a
two-component mixture, and the only errors left were Euler--Maruyama's bias
and the small gap between $p\_T$ and $\mathcal N(0,1)$. Real data offer no
such formula, and computing $p\_t$ from the Fokker--Planck equation is out of
the question: a grid with $100$ cells per axis has $100^d$ unknowns, and $d$
counts pixels. The score has to be learned
([Section 38.6](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-matching-diffusion-flow)). For images we have samples
of $p\_0$ and nothing else.

### Summary <a id="summary-5" name="summary-5"></a>

The density of an SDE $d\mathbf X=\mathbf f\\,dt+g\\,d\mathbf W$ obeys the
Fokker--Planck equation $\partial\_tp=-\nabla\cdot(\mathbf fp)+\tfrac12g^2\Delta p$:
the drift transports the density and the noise smooths it. Because
$\nabla p=p\nabla\log p$, the smoothing is itself transport, with velocity
$-\tfrac12g^2\nabla\log p$, so the same density is moved by an ordinary
differential equation, the probability-flow ODE
$\dot{\mathbf x}=\mathbf f-\tfrac12g^2\nabla\log p\_t$. This ODE has the SDE's
marginals at every time, smooth trajectories that never cross, and a
likelihood. The same densities can be visited in reverse order, by a family
of processes with noise $\lambda g$ and drift
$\mathbf f-\tfrac{1+\lambda^2}2g^2\nabla\log p\_t$. One half of the score
correction undoes the forward smoothing and the rest compensates the
sampler's own noise, which is why Anderson's reverse SDE ($\lambda=1$) carries
twice the correction of the ODE ($\lambda=0$). We proved this for the
marginals, given uniqueness for the Fokker--Planck equation; Anderson's
theorem for the whole process is cited. Driven by the exact score, the
reverse SDE turned symmetric noise into a mixture with weights $0.8$ and
$0.2$, modes and proportions alike; the proportions are decided at
intermediate noise, while the modes separate. In all of these samplers the
only unknown is the score $\nabla\log p\_t$.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_mdl-fokker-planck-probability-flow-laplacian-averaging" name="ex_mdl-fokker-planck-probability-flow-laplacian-averaging"></a>**Laplacian as averaging.** Averaging a smooth $\psi$ over the sphere of
   radius $r$ centered at $\mathbf{x}$ gives
   $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$, as
   stated in [Divergence, Laplacian, and Integration by Parts](#sec_mdl-dyn-vector-calculus).
    1. Let $\mathbf{e}$ be uniformly distributed on the unit sphere of
       $\mathbb{R}^d$. Show by symmetry that $\mathbb{E}[e\_i] = 0$,
       $\mathbb{E}[e\_i e\_j] = \delta\_{ij}/d$ and
       $\mathbb{E}[e\_i e\_j e\_k] = 0$. Use these moments in a Taylor
       expansion of $\psi(\mathbf{x} + r\mathbf{e})$ to prove the averaging
       formula. Why does no $r^3$ term appear?
    1. In one dimension the sphere is the pair of points $x \pm \delta$.
       Show that one forward-Euler step of the heat equation
       $\partial\_t p = D\\,\partial\_{xx} p$, with $\partial\_{xx} p$ replaced
       by the centered difference $(p\_{i+1} - 2p\_i + p\_{i-1})/\delta^2$,
       sets each new $p\_i$ to a weighted combination of $p\_{i-1}$, $p\_i$
       and $p\_{i+1}$ whose weights sum to one. Find the largest step
       $\Delta t$ for which all three weights are nonnegative. Why can the
       iteration then never create a new maximum?

1. <a id="ex_mdl-fokker-planck-probability-flow-moments-weak-form" name="ex_mdl-fokker-planck-probability-flow-moments-weak-form"></a>**Moments from the weak form.** The evolution law
   [Eq. 38.5.6](#eq_mdl-dyn-expectation-evolution) was derived for test functions
   that vanish outside a bounded set. Assume that it also holds for
   polynomial $\phi$, which the Gaussian tails of this section's densities
   justify.
    1. For the one-dimensional OU process, insert $\phi(x) = x$ and
       $\phi(x) = x^2$ and derive ODEs for the mean $m(t)$ and the variance
       $v(t)$ of $X\_t$. Show that they are the moment ODEs
       [Eq. 38.5.9](#eq_mdl-dyn-moment-odes) for every initial law $p\_0$, Gaussian
       or not. Check this against `mixture_params` by computing the mean and
       the variance of the two-mode mixture at time $t$.
    1. For the linear SDE $d\mathbf{X} = \mathbf A\mathbf{X}\\,dt + g\\,d\mathbf{W}$
       in $\mathbb{R}^d$ with a constant matrix $\mathbf A$, use
       $\phi(\mathbf{x}) = x\_i$ and $\phi(\mathbf{x}) = x\_i x\_j$ to show that
       the mean and the covariance satisfy
       $\dot{\mathbf{m}} = \mathbf A\mathbf{m}$ and
       $\dot{\boldsymbol\Sigma} = \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^\top + g^2 \mathbf I$.
       Which matrix equation must a stationary covariance solve?

1. <a id="ex_mdl-fokker-planck-probability-flow-stationary-density" name="ex_mdl-fokker-planck-probability-flow-stationary-density"></a>**Stationary density from zero current.**
    1. Set $\partial\_t p = 0$ in the OU Fokker--Planck equation,
       $0 = \theta\\,\partial\_x(x p) + \tfrac12 g^2 \partial\_{xx} p$.
       Integrate once in $x$ and argue from decay at infinity that the
       constant of integration, which is minus the probability current
       [Eq. 38.5.20](#eq_mdl-dyn-probability-current), vanishes. Solve the
       resulting first-order ODE and show that
       $p\_\infty = \mathcal{N}(0, g^2/(2\theta))$ without assuming a
       Gaussian form.
    1. Repeat the argument for a general drift $f(x)$ with constant $g$, and
       express $p\_\infty$ through a potential $U$ with $f = -U'$. Conversely,
       given a density $p \propto e^{-E(x)}$, find the drift that makes $p$
       stationary and write it through the score of $p$.
    1. Apply the result to the double-well drift $f(x) = x - x^3$ with
       $g = \sqrt{2}$ and find the modes of $p\_\infty$. What goes wrong for
       the unstable drift $f(x) = \theta x$ with $\theta \gt  0$?

1. <a id="ex_mdl-fokker-planck-probability-flow-mode-merging" name="ex_mdl-fokker-planck-probability-flow-mode-merging"></a>**Mode merging.** Consider the symmetric two-component mixture with the
   score [Eq. 38.5.13](#eq_mdl-dyn-tanh-score).
    1. Derive [Eq. 38.5.13](#eq_mdl-dyn-tanh-score) from the responsibility
       formula [Eq. 38.5.12](#eq_mdl-dyn-mixture-score).
    1. Show that the score has three zeros when $\mu^2 \gt  v\_0$ and only the
       zero $x = 0$ when $\mu^2 \le v\_0$. Classify each zero as a local
       maximum or a local minimum of the density. (Hint: the slope at $0$ is
       $(\mu^2-v\_0)/v\_0^2$.)
    1. Under the OU process the mixture stays symmetric, with component
       means $\pm\mu e^{-\theta t}$ and the component variance computed by
       `mixture_params`. Find the time $t^\ast$ at which $p\_t$ stops being
       bimodal for the section's parameters, $\mu = 2$, $v\_0 = 0.25$,
       $\theta = 1$ and $g = \sqrt{2}$.
    1. What does the change at $t^\ast$ mean for a reverse-time sampler that
       starts from noise? (Biroli et al. (2024)
       analyze the high-dimensional counterpart of this symmetry breaking
       and call it speciation.)

1. <a id="ex_mdl-fokker-planck-probability-flow-state-dependent-noise" name="ex_mdl-fokker-planck-probability-flow-state-dependent-noise"></a>[code] **State-dependent noise.** ● For an SDE
   $d\mathbf X=\mathbf f\\,dt+\mathbf G(\mathbf X,t)\\,d\mathbf W$ with a
   matrix noise, write $\mathbf a=\mathbf G\mathbf G^\top$. Itô's correction
   is then $\tfrac12\sum\_{ij}a\_{ij}\\,\partial\_i\partial\_j\phi$, and two
   integrations by parts,
   $\int p\\,a\_{ij}\\,\partial\_i\partial\_j\phi=\int\phi\\,\partial\_i\partial\_j(a\_{ij}p)$,
   give $\partial\_tp=-\nabla\cdot\mathbf j$ with the current

   $$
   j\_i=f\_i\\,p-\tfrac12\sum\_k\partial\_k(a\_{ik}\\,p)
   $$

   and, dividing by $p$, the probability-flow velocity

   $$
   \mathbf u=\mathbf f-\tfrac12\\,\mathbf a\\,\nabla\log p-\tfrac12\\,\nabla\cdot\mathbf a,
   \qquad(\nabla\cdot\mathbf a)\_i=\sum\_k\partial\_ka\_{ik}.
   $$

   A constant matrix only replaces $g^2$ by $\mathbf a$ in the score term;
   a state-dependent $\mathbf a$ adds the last term. Now let
   $dX = g(X)\\,dW$ with no drift and a smooth positive $g$, on the circle
   $[0, 1)$ with periodic boundaries.
    1. Specialize the matrix current and the general velocity above
       to this SDE. Show
       that a stationary density has constant current, that periodicity
       forces the constant to vanish, and find $p\_\infty$.
    1. Replacing the constant $g^2$ of [Eq. 38.5.7](#eq_mdl-dyn-fokker-planck) by
       $g(x)^2$ gives the PDE $\partial\_t p = \tfrac12 g(x)^2\\,\partial\_{xx} p$.
       Which stationary density does this PDE predict?
    1. Simulate $50{,}000$ particles started from the uniform distribution
       with Euler--Maruyama, $g(x) = 1 + \tfrac12 \sin(2\pi x)$ and
       $\Delta t = 10^{-3}$ up to $t = 2$, wrapping positions modulo $1$.
       Compare the histogram with both predictions. Where do the particles
       accumulate, and why?

1. <a id="ex_mdl-fokker-planck-probability-flow-grid" name="ex_mdl-fokker-planck-probability-flow-grid"></a>[code] **Fokker--Planck on a grid.** ● Divide $[-6, 6]$ into $N$ cells
   of width $\delta = 12/N$ with centers $x\_i$, and let $p\_i(t)$
   approximate the density in cell $i$. A conservative discretization of
   the OU equation assigns to each interior face $x\_{i+1/2}$ the current

   $$j\_{i+1/2} = f(x\_{i+1/2})\\,\frac{p\_i + p\_{i+1}}{2} - \frac{g^2}{2}\\,\frac{p\_{i+1} - p\_i}{\delta},$$

   sets the current through the two outer faces to zero, and evolves
   $\dot{p}\_i = -(j\_{i+1/2} - j\_{i-1/2})/\delta$. This is a linear system
   $\dot{\mathbf{p}} = \mathbf F\mathbf{p}$.
    1. Show that $\sum\_i p\_i\\,\delta$ is conserved for every $\mathbf{p}$,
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
       $\Delta t \lt  2/\nu$ of [Stiffness and Implicit Methods](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-stiffness-implicit). How does the
       limit change when $\delta$ is halved? Compare it with the condition
       of Exercise [Laplacian as averaging](#ex_mdl-fokker-planck-probability-flow-laplacian-averaging)b.
    1. A grid with $100$ cells per axis in $d$ dimensions has $100^d$
       unknowns. Evaluate this count for $d = 2$ and for $d = 784$, the
       pixel count of a $28 \times 28$ image. What does it imply for how
       diffusion models use the Fokker--Planck equation?

   *Adapted from Sarkka & Solin (2019), Exercise 5.3.*

1. <a id="ex_mdl-fokker-planck-probability-flow-divergence-free" name="ex_mdl-fokker-planck-probability-flow-divergence-free"></a>**Divergence-free velocity fields.** ● Let $\mathbf R$ be a constant
   antisymmetric $d \times d$ matrix.
    1. Show that $\nabla \cdot (p\\,\mathbf R\nabla \log p) = 0$ for every
       smooth positive density $p$. Conclude that for every
       $\beta \in \mathbb{R}$ the ODE
       $\dot{\mathbf{x}} = \mathbf{u}\_t(\mathbf{x}) + \beta \mathbf R \nabla \log p\_t(\mathbf{x})$,
       with $\mathbf{u}\_t$ from [Eq. 38.5.19](#eq_mdl-dyn-pf-velocity), has the
       same marginals as the probability-flow ODE.
    1. Take the two-dimensional OU process at stationarity,
       $p\_t = \mathcal{N}(\mathbf{0}, \frac{g^2}{2\theta} \mathbf I)$ for
       all $t$, and $\mathbf R = \left(\begin{smallmatrix}0&-1\\\\1&0\end{smallmatrix}\right)$.
       Show that the probability-flow velocity vanishes, and describe the
       trajectories of the modified ODE.
    1. Now put the rotation into the SDE itself:
       $d\mathbf{X} = (-\theta \mathbf I + \beta \mathbf R)\mathbf{X}\\,dt + g\\,d\mathbf{W}$
       in $\mathbb{R}^2$. Use the covariance equation of Exercise
       [Moments from the weak form](#ex_mdl-fokker-planck-probability-flow-moments-weak-form)b to
       show that $\frac{g^2}{2\theta} \mathbf I$ is a stationary covariance
       for every $\beta$, so that the SDE has the same stationary density as
       in (b). Compute its stationary current, the current
       [Eq. 38.5.20](#eq_mdl-dyn-probability-current) of this SDE. Why does the argument of
       Exercise [Stationary density from zero current](#ex_mdl-fokker-planck-probability-flow-stationary-density)a,
       which forces a stationary current to vanish, fail in two dimensions?
    1. Suppose that $\mathbf{f} = -\nabla U$, so that $\mathbf{u}\_t$ is a
       gradient field. Among all velocity fields $\mathbf{w}$ whose
       continuity equation [Eq. 38.5.15](#eq_mdl-dyn-continuity) is solved by
       $p\_t$, show that $\mathbf{u}\_t$ has the smallest kinetic energy
       $\mathbb{E}\_{p\_t}\\|\mathbf{w}\\|^2$. The Benamou--Brenier formulation
       (Benamou & Brenier, 2000) minimizes the same energy over the path
       $p\_t$ as well.

1. <a id="ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step" name="ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step"></a>**Exact Gaussian reverse step.** ● Let $p\_t = \mathcal{N}(m\_t, v\_t)$ be a
   Gaussian OU marginal. Over a step $\tau$, the exact forward transition is
   $X\_{t+\tau} \mid X\_t = x \sim \mathcal{N}(\alpha\_\tau x, \sigma\_\tau^2)$
   with $\alpha\_\tau = e^{-\theta\tau}$ and
   $\sigma\_\tau^2 = \frac{g^2}{2\theta}(1 - e^{-2\theta\tau})$, by the
   kernel [Eq. 38.5.1](#eq_mdl-dyn-ou-marginal).
    1. Use Gaussian conditioning to show that

       $$X\_t \mid X\_{t+\tau} = y \\;\sim\\; \mathcal{N}\\!\left(\frac{\sigma\_\tau^2\\, m\_t + \alpha\_\tau v\_t\\, y}{v\_{t+\tau}},\\; \frac{\sigma\_\tau^2\\, v\_t}{v\_{t+\tau}}\right).$$

       Here $v\_{t+\tau} = \alpha\_\tau^2 v\_t + \sigma\_\tau^2$ is the marginal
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
       $c \in \\{0.1, 0.25, 0.5, 1, 2\\}$. Record the number of steps and
       the width excess. A tenfold refinement divides the bias from the
       refined part by ten. Use this to compute the share of the $600$-step
       bias that comes from the steps on $t \le c$. How many extra steps
       on $t \le 0.1$ do the work of the $900$ extra uniform steps of the
       text? The text names two reasons why these steps dominate. Measure
       each on the uniform grid: for the single step that leaves
       $t \in \\{0.1, 0.5, 3\\}$, compute the error in $V$ that it commits
       when it starts from the exact $v\_t$, and the factor by which the
       later steps multiply this error before $t = 0$.
    1. With a budget of $N = 1{,}500$ steps, try the grids
       $t\_i = T\\,(i/N)^\rho$ for $\rho \in \\{1, 1.5, 2, 3, 4, 6\\}$. Which
       $\rho$ gives the smallest excess? Why does a large $\rho$ do worse
       again?
    1. Is the bias on the squared grid, $\rho = 2$, still of first order in
       $1/N$? Check with $N = 750$, $1{,}500$ and $3{,}000$. What has the
       grid changed, the order or the constant?
    1. Repeat (b) for narrower data, $v\_0 = 0.01$, where the slope of the
       reverse drift at $t = 0$ is $1 - 2/0.01 = -199$, and compare each
       excess with the target width $0.1$. How does the best $\rho$ move?
       What does this suggest for data whose variance is small in some
       directions? ([Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers) crowds the steps of
       image samplers toward low noise with a power-law grid in the noise
       level.)

1. <a id="ex_mdl-fokker-planck-probability-flow-prior-mismatch" name="ex_mdl-fokker-planck-probability-flow-prior-mismatch"></a>[extended] **Prior mismatch, ODE versus SDE.** ●● Samplers start from
   the reference $q\_T = \mathcal{N}(0, 1)$ instead of the exact $p\_T$.
   This project compares how the reverse SDE and the reverse
   probability-flow ODE carry that mismatch to $t = 0$. Use the unequal
   weights $w=(0.8, 0.2)$ of the reverse sampler in
   [Time Reversal](#sec_mdl-time-reversal), which make $p\_T$ differ visibly from
   $q\_T$ for small $T$: pass `**uneven` to `p_t`, `score_t`, `mixture_cdf`
   and `sample_p0`, and
   `score=lambda x, t: score_t(x, t, **uneven)` to `pf_velocity`.
    1. Run Anderson's reverse SDE as in the text and the reverse-time
       probability-flow ODE with Heun steps, both from $q\_T$, for
       $T \in \\{0.25, 0.5, 1, 2, 3\\}$ with step $\Delta t = 0.005$. Record
       the fraction of samples with $x \lt  0$, whose target is $0.8$. The
       SDE at $T = 3$ is the run of the text.
    1. Anderson's theorem holds for the whole process: started at
       $X\_T = y$, the reverse SDE produces $X\_0 \sim p(x\_0 \mid x\_T = y)$.
       Use this to predict the SDE's left-mode mass as an expectation over
       $y \sim q\_T$ of a responsibility of $p\_T$
       ([Eq. 38.5.12](#eq_mdl-dyn-mixture-score)). For the ODE, use that its map
       from $x\_T$ to $x\_0$ is increasing and carries $p\_T$ to $p\_0$, and
       predict the left-mode mass from the standard normal CDF and the CDFs
       of $p\_T$ and $p\_0$. Evaluate both predictions by quadrature and
       compare them with the measurements.
    1. Let $q\_0$ be the law of a sampler's output. Use the data-processing
       inequality of [Total Variation, Pinsker's Inequality, and Data Processing](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-tv-pinsker) to prove that the ODE
       output satisfies $D\_{\textrm{KL}}(q\_0 \\| p\_0) = D\_{\textrm{KL}}(q\_T \\| p\_T)$,
       while the SDE output satisfies
       $D\_{\textrm{KL}}(q\_0 \\| p\_0) \le D\_{\textrm{KL}}(q\_T \\| p\_T)$.
    1. Compute $D\_{\textrm{KL}}(q\_T \\| p\_T)$ and the SDE's
       $D\_{\textrm{KL}}(q\_0 \\| p\_0)$ by quadrature for each $T$. The
       posterior $p(x\_0 \mid x\_T = y)$ is a two-component Gaussian mixture
       whose components follow from Exercise
       [Exact Gaussian reverse step](#ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step)a,
       so $q\_0$ is a one-dimensional integral over $y$. By what factor does
       the SDE shrink the mismatch at $T = 1$?
    1. Repeat the measurement of (a) at $T = 1$ for the samplers of the
       family [Eq. 38.5.26](#eq_mdl-dyn-reverse-family) with
       $\lambda \in \\{0, 0.5, 1, 2\\}$. Which sampler would you use when the
       forward horizon $T$ must be short? What limits how large $\lambda$
       can be at a fixed step size?

[Discussions](https://d2l.discourse.group/t/36839)

