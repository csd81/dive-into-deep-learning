# Diffusion Models — Part 3 of 4

Part 3 of 4 of [Diffusion Models](23_chapter_diffusion-models.md).

## Samplers, Inversion and Editing <a id="sec_diffusion-samplers" name="sec_diffusion-samplers"></a>

Every step of a diffusion sampler evaluates the score or velocity network once, so the computational cost of generating an image scales linearly with the number of steps. In [Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images), 50 Euler steps of the probability-flow ODE approached the Fréchet distance (FD) of the 1,000-step ancestral chain at one-twentieth the cost. Because the training regression of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) depends only on the marginal distributions of $\mathbf{x}\_t$ at single time points $t$ rather than on multi-step joint distributions, a single trained network supports a continuous family of stochastic and deterministic reverse processes (Song et al., 2020).

In this section we derive the *denoising diffusion implicit model* (DDIM) family, show that its deterministic member ($\eta = 0$) coincides with Euler's method on the probability-flow ODE in $(\bar{\mathbf{x}}, \bar\sigma)$ coordinates, and compare first-order (Euler/DDIM), second-order (Heun), and multistep (Adams--Bashforth / DPM-Solver++) solvers across step budgets and time grids. Finally, we use the invertibility of the deterministic ODE for image-to-noise inversion, latent interpolation, partial-noising edits, and zero-shot inpainting.

<a id="samplers-samplers-inversion-and-editing" name="samplers-samplers-inversion-and-editing"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="samplers-samplers-inversion-and-editing-1" name="samplers-samplers-inversion-and-editing-1"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

### Deterministic and Stochastic Samplers <a id="deterministic-and-stochastic-samplers" name="deterministic-and-stochastic-samplers"></a>

The two samplers of [Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration), the ancestral
chain and Euler's method, read the network in the same way, although one
adds fresh noise at every step and the other none. At a point
$\mathbf{x}\_t = \alpha\_t \mathbf{x}\_0 + \sigma\_t \boldsymbol\epsilon$ of a
Gaussian path the network gives an estimate $\hat{\mathbf{x}}\_0$ of the
clean point and an estimate $\hat{\boldsymbol\epsilon}$ of the noise, and
each determines the other:

$$\hat{\mathbf{x}}\_0 = \frac{\mathbf{x}\_t - \sigma\_t \hat{\boldsymbol\epsilon}}{\alpha\_t}.$$

<p align="right">(17.5.1)</p>

<a id="eq_diffusion-x0-hat" name="eq_diffusion-x0-hat"></a>

Whatever the network was trained to predict, `d2l.make_pred` of
[Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration) turns it into a function `pred(x,
alpha, sigma)` returning this pair at any noise level, and the samplers of
this section read nothing else.

#### The DDIM Family and Euler's Method <a id="the-ddim-family-and-euler-s-method" name="the-ddim-family-and-euler-s-method"></a>

Take a time $t$ and an earlier time $s \lt  t$. A sampler step from $t$ to $s$
must turn a point distributed like $\mathbf{x}\_t$ into one distributed like
$\mathbf{x}\_s$; the regression constrains nothing else. Write $\mathbf{x}\_t
= \alpha\_t \mathbf{x}\_0 + \sigma\_t \boldsymbol\epsilon$, choose a noise
scale $\tilde\sigma$ between $0$ and $\sigma\_s$, and set

$$\mathbf{x}\_s = \alpha\_s \mathbf{x}\_0 + \sqrt{\sigma\_s^2 - \tilde\sigma^2}\\, \boldsymbol\epsilon + \tilde\sigma\\, \boldsymbol\xi, \qquad \boldsymbol\xi \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),$$

<p align="right">(17.5.2)</p>

<a id="eq_diffusion-ddim-family" name="eq_diffusion-ddim-family"></a>

with $\boldsymbol\xi$ independent of $\boldsymbol\epsilon$. The two noise
variances add to $\sigma\_s^2$, so given $\mathbf{x}\_0$ the point
$\mathbf{x}\_s$ has its correct distribution for every $\tilde\sigma$, and
since $\boldsymbol\epsilon = (\mathbf{x}\_t - \alpha\_t \mathbf{x}\_0) /
\sigma\_t$, each $\tilde\sigma$ defines a step from $\mathbf{x}\_t$ to
$\mathbf{x}\_s$. A sampler uses the network's estimates in place of
$\mathbf{x}\_0$ and $\boldsymbol\epsilon$:

$$\mathbf{x}\_s = \alpha\_s \hat{\mathbf{x}}\_0 + \sqrt{\sigma\_s^2 - \tilde\sigma^2}\\, \hat{\boldsymbol\epsilon} + \tilde\sigma\\, \boldsymbol\xi.$$

<p align="right">(17.5.3)</p>

<a id="eq_diffusion-ddim-step" name="eq_diffusion-ddim-step"></a>

The step moves the predicted clean point to level $s$ together with the
predicted noise, and replaces part of that noise by fresh noise.
Song et al. (2020) measure the fresh part by a strength
$\eta \geq 0$,

$$\tilde\sigma = \eta\\, \sigma\_s \sqrt{1 - \kappa^2}, \qquad \kappa = \frac{\sigma\_s \alpha\_t}{\alpha\_s \sigma\_t}.$$

<p align="right">(17.5.4)</p>

<a id="eq_diffusion-ddim-eta" name="eq_diffusion-ddim-eta"></a>

Here $\kappa^2 = \mathrm{SNR}\_t / \mathrm{SNR}\_s \lt  1$, with $\mathrm{SNR} =
\alpha^2 / \sigma^2$. At $\eta = 1$, $\tilde\sigma^2$ is the variance of
$\mathbf{x}\_s$ given $\mathbf{x}\_t$ and $\mathbf{x}\_0$ under the noising
chain of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) (Exercise
[The forward step and the Markov member](#ex_samplers-forward-step)). The step then samples that chain's
posterior, with the estimates in place of the truth. At $\eta = 0$ no fresh
noise enters and the step is deterministic. This is the *denoising diffusion
implicit model* (DDIM), called implicit because it defines its samples by a
map from noise rather than by a chain of densities.

`ddim_sample` runs the DDIM family on the grid of `path.grid` with any
predictor `pred(x, alpha, sigma) -> (x0, eps)`, stopping at `t_end` (data by
default) so that a loop can act on the sample between levels.

<a id="samplers-ddim-is-euler-s-method" name="samplers-ddim-is-euler-s-method"></a>

```python
@torch.no_grad()  #@save
def ddim_sample(pred, x, path, steps, eta=0.0, *, t_start=1.0, t_end=0.0):
    """DDIM from x at t_start (1 is noise) to t_end; eta = 0 is deterministic.
    eta = 1 draws the posterior variance: not the ancestral sampler's."""
    a, s = path.grid(steps, t_start, t_end)
    for i in range(steps):
        x0, eps = pred(x, a[i], s[i])
        ratio = s[i + 1] * a[i] / (a[i + 1] * s[i])     # kappa of the text
        var = (eta * s[i + 1]) ** 2 * (1 - ratio ** 2)   # fresh noise
        x = a[i + 1] * x0 + math.sqrt(s[i + 1] ** 2 - var) * eps
        if var > 0:
            x = x + math.sqrt(var) * torch.randn_like(x)
    return x
```

How large an error does a long deterministic stride make? Take data that are
themselves standard Gaussian, on the variance-preserving path. Then
$\mathbf{x}\_t$ is standard Gaussian at every time, so the exact sampler
should move no point. The exact estimates are $\hat{\mathbf{x}}\_0 = \alpha\_t
\mathbf{x}\_t$ and $\hat{\boldsymbol\epsilon} = \sigma\_t \mathbf{x}\_t$, and
one deterministic stride from $t = 1$ to $t = 0$ returns $\hat{\mathbf{x}}\_0
= \alpha\_1 \mathbf{x}\_1$: with $\alpha\_1 \approx 0.0066$ the whole cloud
collapses onto its mean. The step holds the noise estimate fixed across the
stride, while along the exact trajectory it changes.

At $\eta = 0$ the step is $\mathbf{x}\_s = \alpha\_s \hat{\mathbf{x}}\_0 +
\sigma\_s \hat{\boldsymbol\epsilon}$, the step that `ode_sample` takes in
[Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration). In the coordinates $\bar{\mathbf{x}} =
\mathbf{x} / \alpha\_t$ and $\bar\sigma\_t = \sigma\_t / \alpha\_t$ derived
there it reads

$$\bar{\mathbf{x}}\_s = \bar{\mathbf{x}}\_t + (\bar\sigma\_s - \bar\sigma\_t)\\, \hat{\boldsymbol\epsilon},$$

one Euler step of the probability-flow ODE $d\bar{\mathbf{x}} / d\bar\sigma =
\hat{\boldsymbol\epsilon}$, and the ratio $\kappa$ above is simply
$\bar\sigma\_s / \bar\sigma\_t$. On every Gaussian path, then, DDIM is
Euler's method, and with $\eta = 0$ `ddim_sample` and `ode_sample` on the
same levels compute one function in two coordinate systems.
[Deterministic Sampling and Guidance](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-ddim-guidance) proves the equivalence, together with the two extreme cases: a single data point is
integrated without error by strides of any length, because
$\hat{\boldsymbol\epsilon}$ is then constant along each trajectory, and
Gaussian data shrink at every stride (Figure: (a) Each forward pair $(x\_0,\epsilon)$ of the standardized mixture…).

#### Fresh Noise and Long Steps <a id="fresh-noise-and-long-steps" name="fresh-noise-and-long-steps"></a>

If one network serves every $\eta$, which strength should we use? With
$f = \tilde\sigma^2 / \sigma\_s^2$, the step [Eq. 17.5.3](#eq_diffusion-ddim-step)
reads

$$\mathbf{x}\_s = \alpha\_s \hat{\mathbf{x}}\_0 + \sigma\_s \Big(\sqrt{1 - f}\\, \hat{\boldsymbol\epsilon} + \sqrt{f}\\, \boldsymbol\xi\Big), \qquad f = \eta^2 \Big(1 - \frac{\mathrm{SNR}\_t}{\mathrm{SNR}\_s}\Big).$$

Every member places the clean estimate at level $s$ in the same way; a
fraction $f$ of the accompanying noise variance is fresh. On a fine grid $f$
is small even at $\eta = 1$; on a grid of ten steps the $\eta = 1$ sampler
replaces most of the noise at every step.

There is a good argument for fresh noise. The ancestral step of
[Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration) splits, to first order, into a Langevin
step, which leaves the current distribution $p\_t$ in place and pulls stray
points back toward it, and an Euler step of the probability-flow ODE; every
reverse process that injects noise and keeps the marginals splits the same
way ([Time Reversal](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-time-reversal)). A stochastic sampler therefore keeps
pulling its state toward the model's distribution, and an error made at one
step may be partly forgotten at the next. A deterministic sampler carries
every error to the end.

There is an equally good argument against it. The Langevin pull is a
statement about short steps. Over a long step the exact reverse transition
is far from Gaussian (Exercise [Step size and Gaussian reversal](23_chapter_diffusion-models-02-sampling-by-integration.md#ex_gaussian-paths-gaussian-reversal)
of [Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration)), and a long stochastic step adds an
error of its own. The deterministic sampler should win at small budgets;
whether the stochastic one overtakes it once the steps are short, we measure
on images in [Quality against Evaluations on Images](#subsec_diffusion-samplers-quality).
Figure: The two ends of the DDIM family on the three-mode mixture with the… shows both ends of the family on the
mixture.

![The two ends of the DDIM family on the three-mode mixture with the exact predictor, 200 steps on the variance-preserving path from three starting points at $t = 1$ (circles) to $t = 0$ (crosses); training data in gray. (a) At $\eta = 0$ each start follows a smooth curve into a mode. (b) At $\eta = 1$ the paths are jagged, and here two of the three end in a different mode than in (a); the first half of each path, where noise dominates, is drawn faded. Both produce the same distribution at $t = 0$.](img/mdl-diffusion-two-samplers.svg)

<a id="fig_diffusion-two-samplers" name="fig_diffusion-two-samplers"></a>

Two stochastic samplers must be kept apart. The ancestral chain adds the
variance of the forward step, $\sigma\_t^2 - (\alpha\_t / \alpha\_s)^2
\sigma\_s^2$, while $\eta = 1$ adds the posterior variance, smaller by the
factor $\sigma\_s^2 / \sigma\_t^2$. Both move to the same mean. The ancestral
chain is therefore not a member of the family: the noise it keeps and the
noise it adds have variances that sum to more than $\sigma\_s^2$. Which
variance is right? Neither, in general. The posterior variance is exact when
the data are a single point, since then $\mathbf{x}\_t$ leaves no doubt about
$\mathbf{x}\_0$, and the forward-step variance is exact for standard Gaussian
data on the variance-preserving path. For data narrower than the noise, with
a variance per coordinate below one, the best Gaussian variance lies between
the two; for wider data it can exceed even the forward step's (Exercise
[The optimal reverse variance](#ex_samplers-optimal-variance)). On a thousand-step grid the factor
is close to one except in the last few steps, where both variances are tiny,
so the choice hardly matters; on fifty steps it does.

### Fewer Steps <a id="fewer-steps" name="fewer-steps"></a>

A first-order method makes an error proportional to its step size, so
skipping steps loses accuracy in a predictable way. We measure that loss
first where we can compute it exactly, then ask how much of it better
methods and better placed steps recover. A warning in advance: the numbers
we find on images belong to one small model and will not transfer to the
next one. The procedure that finds them will.

#### Skipping Steps on the Running Example <a id="skipping-steps-on-the-running-example" name="skipping-steps-on-the-running-example"></a>

We return to the three-mode mixture `mix` of
[Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising), whose posterior mean, and with it the
exact pair $(\hat{\mathbf{x}}\_0, \hat{\boldsymbol\epsilon})$, we can compute
at every level; `pred_exact` wraps that pair in the interface of the
samplers. We draw 20,000 starting points and as many data points, and print
the data's *spread*, the mean squared distance of a point to the nearest
mode center ([Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising)). Each mode has variance
$0.25$ per coordinate, so the spread is just under $0.5$.

<a id="samplers-skipping-steps-on-the-running-example-1" name="samplers-skipping-steps-on-the-running-example-1"></a>

```python
mix = d2l.GaussianMixture.three_modes()
vp, lin = d2l.GaussianPath.vp(), d2l.GaussianPath.linear()

def pred_exact(x, alpha, sigma):
    """The mixture's exact (x0, eps) at x = alpha x0 + sigma eps."""
    x0 = mix.posterior_mean(x, alpha, sigma)
    return x0, (x - alpha * x0) / sigma

torch.manual_seed(0)
z, data = torch.randn(20_000, 2), mix.sample(20_000)
print(f'data: spread {mix.summary(data)["spread"]:.3f}')
```

With the exact predictor, any difference between a ten-step sample and a
thousand-step sample from the same start is error of the strides, and for a
first-order method it should halve each time the number of steps doubles.
We run DDIM on the variance-preserving grid with 5 to 1,000 steps and print
the mean distance to the thousand-step samples and the spread; beside the
spread of $\eta = 0$ stand those of $\eta = 1$ and of the ancestral chain
from the same starts.

<a id="samplers-skipping-steps-on-the-running-example" name="samplers-skipping-steps-on-the-running-example"></a>

```python
samples = {n: d2l.ddim_sample(pred_exact, z, vp, n)
           for n in (5, 10, 20, 50, 200, 1000)}
spread = lambda pts: f'{mix.summary(pts)["spread"]:.3f}'
for n, x in samples.items():
    gap = (x - samples[1000]).norm(dim=1).mean()
    eta1 = d2l.ddim_sample(pred_exact, z, vp, n, eta=1.0)
    chain = d2l.ancestral_sample(pred_exact, z, vp, n)
    print(f'{n:4d} steps: distance to 1,000 steps {gap:.3f}, spread '
          f'{spread(x)} (eta = 1: {spread(eta1)}, ancestral: {spread(chain)})')
d2l.scatter_panels([samples[10][:2000], samples[200][:2000]],
                   ['10 steps', '200 steps'], data=data[:2000]);
```

The distance halves each time the number of steps doubles, as predicted:
about 0.4 at five steps, 0.2 at ten and 0.04 at fifty, on a scale where the
modes are about five units apart. The error also has a direction. With ten
steps the spread of the deterministic samples is about 0.38 against the
data's 0.47 to 0.48, and the clouds in the left panel are visibly tighter
than the data behind them. A stride holds the noise estimate at its value at
the start, which for Gaussian data always removes too much noise (Exercise
[Gaussian data](#ex_samplers-gaussian-data)), and once the noise is small enough to
tell the modes apart, each mode of the mixture behaves like Gaussian data
with variance $0.25$ per coordinate.

The stochastic samplers miss in both directions. With ten steps $\eta = 1$
contracts the modes further, to a spread of about 0.32, and the ancestral
chain spreads them to about 0.52, beyond the data. It is surprising at first
that $\eta = 1$, which adds noise, ends tighter than $\eta = 0$, which adds
none. Every member splits the same budget $\sigma\_s^2$ between kept noise
and fresh noise. For Gaussian data the clean estimate and the noise
estimate are both positive multiples of $\mathbf{x}\_t$, so the kept noise
lines up with the clean estimate and adds to its spread through a cross
term. Fresh noise is independent of both and adds its variance and nothing
more. Moving the budget from kept to fresh noise, as $\eta = 1$ does on a
coarse grid, therefore narrows the sample (Exercise
[Gaussian data](#ex_samplers-gaussian-data) proves it). The ancestral chain keeps as
much noise as $\eta = 1$ but adds fresh noise beyond the budget, and the
excess suits data as wide as the noise, not a mode narrower than the noise.
On fine grids all three samplers reach the data's spread. A statistic that
can err in either direction cannot rank samplers by its size, so on images
we use a score that penalizes error in either direction.

#### Second Order and the Step Grid <a id="second-order-and-the-step-grid" name="second-order-and-the-step-grid"></a>

Euler's method holds the slope fixed across a step, so its error over the
whole run falls only in proportion to the step size. Heun's method
([Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta)) takes the Euler step as a trial,
evaluates the slope again at the trial point, and moves with the average of
the two slopes:

$$
\begin{aligned}
\bar{\mathbf{x}}' &= \bar{\mathbf{x}}\_t + (\bar\sigma\_s - \bar\sigma\_t)\\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}\_t, \bar\sigma\_t), \\
\bar{\mathbf{x}}\_s &= \bar{\mathbf{x}}\_t + (\bar\sigma\_s - \bar\sigma\_t)\\, \frac{\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}\_t, \bar\sigma\_t) + \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}', \bar\sigma\_s)}{2}.
\end{aligned}
$$

Its error falls with the square of the step size, at two evaluations per
step. For standard Gaussian data the noise estimate is
$\hat{\boldsymbol\epsilon} = \bar\sigma \bar{\mathbf{x}} / (1 +
\bar\sigma^2)$, and the exact flow multiplies $\bar{\mathbf{x}}$ by
$\sqrt{(1 + \bar\sigma\_s^2) / (1 + \bar\sigma\_t^2)}$. From $\bar\sigma\_t =
1$ to $\bar\sigma\_s = 0.5$ the exact factor is $0.791$, Euler's step gives
$0.75$ and Heun's $0.80$: errors of $0.041$ and $0.009$, about a quarter of
the error for twice the evaluations. Two steps cannot take a second slope.
At $\bar\sigma = 0$ there is no noise left to estimate, and a step from
$\bar\sigma = \infty$ is infinitely long and can be written only in the
form $\hat{\mathbf{x}}\_0 + \bar\sigma\_s \hat{\boldsymbol\epsilon}$. The
last step, to $\bar\sigma = 0$, and a first step from $\bar\sigma = \infty$
are therefore Euler steps, and `heun_sample` spends $2n - 1$ evaluations
on $n$ steps, or $2n - 2$ from pure noise on the linear path.

Whether the second evaluation helps depends on where the steps are. On a
one-dimensional mixture with the exact field, Heun's method on an even grid
loses to Euler's below about forty evaluations, while on a grid crowded
toward the data it wins at every budget, and the same crowding more than
doubles the error of Euler's method
([Sampling with a Learned Field](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#sec_mdl-sampling-learned-dynamics)).
Karras et al. (2022) separated two choices that earlier
samplers had made together, the order of the method and the placement of its
steps, and crowd the steps by spacing $\bar\sigma^{1/\rho}$ evenly,

$$\bar\sigma\_i = \Big(\bar\sigma\_{\max}^{1/\rho} + \tfrac{i}{n - 1}\big(\bar\sigma\_{\min}^{1/\rho} - \bar\sigma\_{\max}^{1/\rho}\big)\Big)^{\rho}, \qquad i = 0, \ldots, n - 1,$$

followed by a last step to $\bar\sigma = 0$, with $\bar\sigma\_{\max} = 80$,
$\bar\sigma\_{\min} = 0.002$ and $\rho = 7$ for images in $[-1, 1]$. The grid
is a choice of the sampler, separate from the training path, since
`make_pred` translates any level to the network's own time. `edm_grid`
returns these levels and `heun_sample` takes Heun steps through any list of
levels. We print the ten-step grid of each of three choices: even in time
on the variance-preserving path, even in time on the linear path, and the
grid of Karras et al., which we call the EDM grid after their paper,
*Elucidating the Design Space of Diffusion-Based Generative Models*.

<a id="samplers-second-order-and-the-step-grid" name="samplers-second-order-and-the-step-grid"></a>

```python
def edm_grid(steps, sigma_max=80.0, sigma_min=0.002, rho=7):  #@save
    """Karras et al.'s levels sigma_bar: even in sigma_bar^(1/rho), then 0."""
    hi, lo = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
    return [(hi + i / (steps - 1) * (lo - hi)) ** rho
            for i in range(steps)] + [0.0]

@torch.no_grad()  #@save
def heun_sample(pred, x, sigma_bars):
    """Heun on d x_bar / d sigma_bar = eps: an Euler trial, then the average
    of the two slopes; from x at the first level to data, as ode_sample."""
    r0 = sigma_bars[0]
    xb = x if math.isinf(r0) else x * math.sqrt(1 + r0 ** 2)  # x / alpha
    for r_t, r_s in zip(sigma_bars[:-1], sigma_bars[1:]):
        x0, eps = d2l.pred_bar(pred, xb, r_t)
        x_next = x0 + r_s * eps                       # the Euler step
        if r_s > 0 and not math.isinf(r_t):           # no slope at 0 or inf
            x_next = xb + (r_s - r_t) * (
                eps + d2l.pred_bar(pred, x_next, r_s)[1]) / 2
        xb = x_next
    return xb

for name, levels in (('VP', vp.sigma_bars(10)), ('linear', lin.sigma_bars(10)),
                     ('EDM', d2l.edm_grid(10))):
    print(f'{name:7s}', ' '.join(f'{r:7.3g}' for r in levels))
```

Grids that are even in time look nothing alike in $\bar\sigma$. The
variance-preserving grid spends four of its ten steps between $152$ and
$6.1$ and reaches the data from $0.34$. The linear grid covers everything
above $9$ in a single step from infinity and spends seven steps between $4$
and $0.11$. The EDM grid starts at $80$, also spends four steps above $4$,
and crowds its last three levels below $0.12$. Which allocation suits a
model cannot be read off the levels; we measure it on images below.

#### Exponential Integrators and Multistep Solvers <a id="exponential-integrators-and-multistep-solvers" name="exponential-integrators-and-multistep-solvers"></a>

Heun's method needs a second evaluation per step for its second order. A
cheaper route starts from the coordinates we have been using, and it turns
out that we have been on it all along. In $\mathbf{x}$, the probability-flow
ODE has a part that is linear in $\mathbf{x}$ and owes nothing to the
network: on the variance-preserving path, for instance, the drift shrinks
$\mathbf{x}$ at the rate $\tfrac12\beta(t)$ whatever the score is, where
$\beta(t)$ is the rate of the noise schedule. The exact solution of this
linear part is an exponential decay, here the factor $\alpha\_t$, and
dividing by $\alpha\_t$ removes it. What remains, $d\bar{\mathbf{x}} /
d\bar\sigma = \hat{\boldsymbol\epsilon}$, contains only the network.
Integrating the linear part exactly and approximating only the network's
term is the idea of an *exponential integrator*
(Zhang & Chen, 2023; Lu et al., 2022). DDIM, which holds
$\hat{\boldsymbol\epsilon}$ constant over the step, is its first-order
member, so the change of coordinates that made DDIM look like Euler's method
was the main idea of these solvers. The higher-order members differ only in
how they let $\hat{\boldsymbol\epsilon}$ vary across the step. DPM-Solver
(Lu et al., 2022) evaluates it a second time, at the midpoint of
the step in $\log \bar\sigma$ (Exercise [A second-order sampler in log-SNR](#ex_samplers-dpm-solver)).

The second evaluation can be avoided. The previous step has already
evaluated $\hat{\boldsymbol\epsilon}$ at the level we just left, and a
*multistep* method reuses it: it extrapolates $\hat{\boldsymbol\epsilon}$
linearly from the last two estimates to the middle of the current step. With
$\Delta = \bar\sigma\_s - \bar\sigma\_t$ for the current step, $\Delta'$ for
the previous one, and $\hat{\boldsymbol\epsilon}\_t$,
$\hat{\boldsymbol\epsilon}'$ the estimates at their starts, the
second-order Adams--Bashforth step is

$$\bar{\mathbf{x}}\_s = \bar{\mathbf{x}}\_t + \Delta \Big(\hat{\boldsymbol\epsilon}\_t + \frac{\Delta}{2\Delta'}\big(\hat{\boldsymbol\epsilon}\_t - \hat{\boldsymbol\epsilon}'\big)\Big).$$

When the noise estimate does not change from one step to the next, this is
DDIM; otherwise the correction follows the change, at one evaluation per
step. The first step has no previous estimate and is an Euler step, and so
is the step after a start at $\bar\sigma = \infty$, where $\Delta'$ is
infinite. DPM-Solver++(2M) (Lu et al., 2025) applies the same idea
to the clean-image estimate and extrapolates in $\log \bar\sigma$; it and
its relatives are the usual choice at ten to twenty-five evaluations.
`multistep_sample` takes the step above through any list of levels.

<a id="samplers-second-order-and-the-step-grid-1" name="samplers-second-order-and-the-step-grid-1"></a>

```python
@torch.no_grad()
def multistep_sample(pred, x, sigma_bars):
    """Second-order Adams-Bashforth on d x_bar / d sigma_bar = eps: one
    evaluation per step, the slope extrapolated from the last two."""
    r = sigma_bars
    xb = x if math.isinf(r[0]) else x * math.sqrt(1 + r[0] ** 2)  # x / alpha
    eps_prev = 0
    for k in range(len(r) - 1):
        x0, eps = d2l.pred_bar(pred, xb, r[k])
        c = ((r[k + 1] - r[k]) ** 2 / (2 * (r[k] - r[k - 1]))
             if k > 0 and math.isfinite(r[k - 1]) else 0.0)  # 0: Euler
        xb = x0 + r[k + 1] * eps + c * (eps - eps_prev)
        eps_prev = eps
    return xb
```

#### Quality against Evaluations on Images <a id="subsec_diffusion-samplers-quality" name="subsec_diffusion-samplers-quality"></a>

On images the field is learned. We train the class-conditional U-Net of
[Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images) (about 1.2 million parameters) on the
velocity of the linear path for ten thousand updates, a few minutes on one
GPU. A tenth of its labels are replaced by a null label, and we sample from
the moving average of its weights. This one network serves the rest of the
section. Samplers without guidance ($\gamma = 1$ below) ask for every class
equally often (sample $i$ for class $i$ mod 10), guided ones ($\gamma \gt  1$)
also evaluate the null label, and inversion and editing give each image its
own label.

<a id="samplers-quality-against-evaluations-on-images-1" name="samplers-quality-against-evaluations-on-images-1"></a>

```python
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
loss = d2l.regression_loss(lin, 'velocity')

def batch_fn():
    i = torch.randint(0, len(X), (128,), device=X.device)
    drop = torch.rand(128, device=X.device) < 0.1   # label dropout
    return X[i], torch.where(drop, 10, y[i])        # 10 is the null label

def loss_fn(net, batch):  # the regression loss of the labeled field
    x0, c = batch
    return loss(d2l.conditional(net, c), x0)

torch.manual_seed(0)
net = d2l.UNet(ch=64, num_classes=10).to(X.device)
net, ema, _ = d2l.train_regression(net, loss_fn, batch_fn, 10_000)
```

We score 1,000 samples by their Fréchet distance (FD) to 1,000 test images
in `d2l.FeatureCNN` features ([Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images)). At this size
two sets of real images already score a little under 1 against each other,
and the score moves by 0.15 to 0.2 from one draw of images to the next
([A Reference Value for the Fréchet Distance](23_chapter_diffusion-models-02-sampling-by-integration.md#subsec_diffusion-fd-reference)). Every measurement is therefore
repeated on three draws of 1,000 noise images, shared by all samplers so
that every comparison is paired, and reported as the mean plus or minus half
the range; the floor compares the test images with three other real sets. A
difference within the half-ranges is not a difference. `fd_runs` also takes
a guidance scale $\gamma$, which we use in the next subsection; $\gamma = 1$
is the plain conditional field.

<a id="samplers-quality-against-evaluations-on-images-2" name="samplers-quality-against-evaluations-on-images-2"></a>

```python
cnn = d2l.fashion_feature_cnn(X, y)
features = lambda imgs: d2l.fd_features(cnn, imgs)
f_test = features(X_test[:1000])
floors = [d2l.fid_score(features(X_test[k:k + 1000]), f_test)
          for k in (1000, 2000, 3000)]
labels = torch.arange(1000, device=X.device) % 10   # sample i has class i % 10
gen = torch.Generator(X.device).manual_seed(1)
noises = [torch.randn(1000, 1, 28, 28, device=X.device, generator=gen)
          for _ in range(3)]                        # shared by every sampler

def fd_runs(sampler, n, gamma=1.0):
    """FD of sampler(pred, noise, n) on each noise draw, field cfg(gamma)."""
    pred = d2l.make_pred(d2l.cfg(ema, labels, gamma), lin, 'velocity')
    return [d2l.fid_score(features(sampler(pred, z, n).clamp(-1, 1)), f_test)
            for z in noises]

def mean_range(fds):  # the mean, plus or minus half the range of the draws
    return f'{np.mean(fds):5.2f}±{(max(fds) - min(fds)) / 2:.2f}'

print('floor, 1,000 real images against 1,000 others: FD', mean_range(floors))
```

The floor is about 0.9. The first table settles the question left open
above, on the variance-preserving path with even steps in time, so that DDIM
with $\eta = 0$ is Euler's method on the first grid printed above. If noise
corrects errors that a deterministic sampler carries to the end, $\eta = 1$
and the ancestral chain should close on $\eta = 0$ as the steps shorten and
overtake it before a thousand.

<a id="samplers-quality-against-evaluations-on-images-3" name="samplers-quality-against-evaluations-on-images-3"></a>

```python
vp_samplers = {  # the DDIM family and the ancestral chain, even steps on VP
    'DDIM, eta = 0': lambda p, z, n: d2l.ddim_sample(p, z, vp, n),
    'DDIM, eta = 1': lambda p, z, n: d2l.ddim_sample(p, z, vp, n, eta=1.0),
    'ancestral': lambda p, z, n: d2l.ancestral_sample(p, z, vp, n)}
steps = (10, 20, 50, 100, 200, 1000)
torch.manual_seed(2)  # the fresh noise of the stochastic samplers
fd_vp = {name: [fd_runs(f, n) for n in steps]
         for name, f in vp_samplers.items()}
print('steps        ', ''.join(f'{n:>11d}' for n in steps))
for name, row in fd_vp.items():
    print(f'{name:13s}', ''.join(f'{mean_range(v):>11s}' for v in row))
```

They close on it but never overtake it. Up to two hundred steps $\eta = 0$
scores between a third and nearly a half lower than $\eta = 1$ at every
budget, far outside the half-ranges; at a thousand the three end within
about 0.2 of each other, between about 1.3 and 1.5. On this model fresh
noise never helped: at no budget did a stochastic sampler beat $\eta = 0$
by more than the half-ranges, and at a thousand steps the ancestral chain
only ties it. Up to a hundred steps the ancestral chain loses most, with
about 8 to 11 at fifty steps, worse than DDIM at ten (a little over 5). Its
forward-step variance suits data as wide as the noise, but a garment is
nearly determined once the noise is small, and the excess variance should
show as speckle; the image rows at the end of the next subsection show it.
DDIM itself changes by about a tenth after a hundred steps, and at fifty it
is within about a third of the thousand-step chain at a twentieth of the
evaluations, which is the central result of Song et al. (2020).

The verdict on fresh noise belongs to this model, and it should not be
carried over to large ones. On ImageNet at $64 \times 64$ pixels
Karras et al. (2022) found that a small, tuned amount of
noise added before each Heun step improved on their deterministic sampler,
the predictor-corrector samplers of Song (2021) insert Langevin
steps between solver steps to the same effect, and Restart sampling
(Xu et al., 2023) gains most at large budgets. The mechanism is
the Langevin pull described above. A large model of hard data makes errors
that later noise can still correct, and given enough steps the correction
outweighs the variance that the noise adds.

The second table counts network evaluations rather than steps, since that is
what a sample costs. It runs Euler's method, Heun's method and the multistep
sampler at about 10 to 100 evaluations on three grids: the linear grid, the
EDM grid of Karras et al. with $\rho = 7$, and the same with $\rho = 3$,
which moves levels from the data end toward high noise. Heun's method takes
about half as many steps, and on the EDM grids, which start at a finite
level, one evaluation fewer than the budget.

<a id="samplers-quality-against-evaluations-on-images-6" name="samplers-quality-against-evaluations-on-images-6"></a>

```python
grids = {'linear': lin.sigma_bars, 'EDM': d2l.edm_grid,
         'EDM, rho = 3': lambda n: d2l.edm_grid(n, rho=3)}
solvers = {'Euler': d2l.ode_sample, 'Heun': d2l.heun_sample,
           'multistep': multistep_sample}
budgets = (10, 20, 50, 100)  # network evaluations per sample

def on_grid(solver, grid):  # a sampler (pred, noise, steps)
    return lambda p, z, n: solver(p, z, grid(n))

def num_steps(s, g, b):  # Heun skips its second slope only at sigma = inf, 0:
    # b // 2 + 1 steps on the linear grid (b evaluations, the first level is
    # infinite), b // 2 on the EDM grids (b - 1)
    return (b // 2 + (g == 'linear')) if s == 'Heun' else b

fd_ode = {(s, g): [fd_runs(on_grid(solver, grid), num_steps(s, g, b))
                   for b in budgets]
          for s, solver in solvers.items() for g, grid in grids.items()}
print('evaluations            ', ''.join(f'{b:>11d}' for b in budgets))
for (s, g), row in fd_ode.items():
    print(f'{s + ", " + g:23s}', ''.join(f'{mean_range(v):>11s}' for v in row))
```

Where do the two tables meet? The plot puts the first table's samplers and
the three solvers on the linear grid on one axis of network evaluations.

<a id="samplers-quality-against-evaluations-on-images-4" name="samplers-quality-against-evaluations-on-images-4"></a>

```python
curves = {**{name: (steps, row) for name, row in fd_vp.items()},
          **{f'{s}, linear': (budgets, fd_ode[s, 'linear']) for s in solvers}}
d2l.plot([x for x, _ in curves.values()] + [[10, 1000]],
         [[np.mean(v) for v in row] for _, row in curves.values()]
         + [[np.mean(floors)] * 2], 'network evaluations', 'FD',
         legend=list(curves) + ['floor'], xscale='log', yscale='log',
         figsize=(6, 4), fmts=('o-', 's-', '^-', 'v--', 'D--', 'x-.', 'k:'))
```

The second-order methods reach the model's asymptotic FD plateau ($\approx 1.1$–$1.3$, about $0.3$ above the finite-sample floor) first: Heun's method on the linear grid reaches $\approx 1.2$–$1.3$ at 20 function evaluations, the second-order multistep solver reaches it by 50, and Euler's method requires 50 to 100.

Step placement matters as much as solver order. At 10 evaluations, Euler's method scores $\approx 3.2$ on the linear grid, $\approx 5$ on the VP grid, and $\approx 6.5$ on the EDM ($\rho = 7$) grid, while Heun's method scores $\approx 1.6$ on the linear grid versus $12$–$15$ on EDM. Lowering $\rho$ to $3$ (which shifts steps from the data end toward high noise) degrades 10- and 20-evaluation performance even further. Above $\bar\sigma \approx 4$ (several times the pixel standard deviation $\approx 0.7$), the noisy image is nearly pure Gaussian noise and trajectories are almost straight; the linear grid crosses $\bar\sigma \gt  4$ in two steps ($\infty \to 9 \to 4$), whereas the 10-step EDM grid spends four steps there and leaves too few steps for the intermediate regime where garment structure forms.

#### Integration Error, Guidance and the Choice of a Sampler <a id="integration-error-guidance-and-the-choice-of-a-sampler" name="integration-error-guidance-and-the-choice-of-a-sampler"></a>

So far FD alone has judged the samplers, and FD scores a set of samples. It
does not say how far each sample lies from the point that an exact
integration of the field would reach from the same noise image. To see what
a solver loses beyond what FD notices, we integrate every noise image with
200 evaluations of Heun's method as a reference and measure each solver's
root-mean-square distance per pixel to it.

We do this for two fields, since guidance changes the field being
integrated. Classifier-free guidance
([Classifier-Free Guidance](23_chapter_diffusion-models-02-sampling-by-integration.md#subsec_diffusion-images-guided)) extrapolates from the unlabeled
to the labeled prediction, $\tilde{\mathbf{u}} = \mathbf{u}\_\varnothing +
\gamma(\mathbf{u}\_c - \mathbf{u}\_\varnothing)$, so $\gamma = 1$ is the
conditional field and each guided evaluation costs two network passes. A
field that extrapolates beyond both of its parts should also change faster
along a trajectory, and we expect every solver to need more evaluations to
follow it at $\gamma = 2$.

<a id="samplers-quality-against-evaluations-on-images-7" name="samplers-quality-against-evaluations-on-images-7"></a>

```python
def endpoints(solver, n, gamma):
    """Samples of a solver with n steps on the linear grid, per noise draw."""
    pred = d2l.make_pred(d2l.cfg(ema, labels, gamma), lin, 'velocity')
    return [solver(pred, z, lin.sigma_bars(n)).clamp(-1, 1) for z in noises]

for gamma in (1.0, 2.0):
    refs = endpoints(d2l.heun_sample, 101, gamma)    # 200 evaluations
    fds = [d2l.fid_score(features(x), f_test) for x in refs]
    print(f'gamma = {gamma:.0f}, reference: FD {mean_range(fds)}; '
          'FD and RMS distance to it')
    print('evaluations', ''.join(f'{b:>18d}' for b in (10, 20, 50)))
    for s, solver in solvers.items():
        cols = []
        for b in (10, 20, 50):
            xs = endpoints(solver, b // 2 + 1 if s == 'Heun' else b, gamma)
            fds = [d2l.fid_score(features(x), f_test) for x in xs]
            rms = np.mean([((x - r) ** 2).mean().sqrt().item()
                           for x, r in zip(xs, refs)])
            cols.append(f'  {mean_range(fds)} {rms:.3f}')
        print(f'  {s:9s}', ''.join(cols))
```

The two measures disagree, and the disagreement teaches something about FD.
At ten evaluations without guidance, Heun's samples lie farther from the
reference than Euler's (a distance of 0.12 to 0.13 against about 0.1), yet
their FD is half of Euler's (about 1.6 against about 3.2). FD scores the
distribution of the samples, not the error of each one: a solver can draw
the wrong garment for a given noise image and still draw a realistic set.

Guidance makes the field harder to follow, as expected. At $\gamma = 2$ the
reference itself scores about 2.1 to 2.3, since guidance trades realism for
agreement with the class. At twenty evaluations every solver is still 0.4
to 1 above it; by fifty the multistep sampler has reached the reference's
range or its edge, while Heun's method is 0.15 to 0.2 above it and Euler's
about 0.3. The distances confirm the prediction only in part. At twenty
evaluations Heun's distance to the reference is a third to a half larger
than without guidance, but Euler's and the multistep sampler's have moved
by a sixth or less, and at ten and twenty evaluations the multistep sampler
is the closest of the three. Under guidance, then, only the multistep sampler
reaches the plateau by fifty evaluations, a hundred network passes; Heun's
and Euler's methods need more, and the table does not say how many.

The integration error can also be seen. Below are eight images from each of
four samplers, from the same eight noise images and labels: the ancestral
chain with 50 steps, DDIM with 10 and with 50 steps, and Heun's method on
the linear grid with 20 evaluations.

<a id="samplers-quality-against-evaluations-on-images-5" name="samplers-quality-against-evaluations-on-images-5"></a>

```python
z8 = noises[0][:8]
pred8 = d2l.make_pred(d2l.conditional(ema, labels[:8]), lin, 'velocity')
rows = [d2l.ancestral_sample(pred8, z8, vp, 50),
        d2l.ddim_sample(pred8, z8, vp, 10), d2l.ddim_sample(pred8, z8, vp, 50),
        d2l.heun_sample(pred8, z8, lin.sigma_bars(11))]
d2l.show_gray(torch.cat(rows).clamp(-1, 1), 4, 8);
```

The three deterministic rows match column by column, since the
deterministic samplers approximate one map from noise to images; ten steps
smooth away details, such as prints and edges, that fifty steps and Heun's
method agree on. The ancestral row is grainy, with speckled backgrounds and
textures. This is the excess variance of the first table, made visible.

How, then, should we choose a sampler for a model we have not measured? Fix
a set of noise images and a score, start with a deterministic solver on the
grid of the model's own training path, and double the number of evaluations
until the score stops moving by more than its run-to-run range. What remains
is the model's error; the best a sampler can do is stop adding its own. On
this model the procedure stops where the curves of the plot level off,
about twenty evaluations for Heun's method, and fresh noise never helps.
Under guidance it stops later, at about fifty evaluations of the multistep
sampler, which with one evaluation per step and the smallest integration
error is the better default there. A grid taken from a paper should pass the
same test before it replaces the training grid. At ten evaluations no solver
has reached the plateau, and reaching it in one or two steps needs a
different kind of model ([Section 17.8](23_chapter_diffusion-models-04-latent-diffusion-and-transformers.md#sec_diffusion-few-step)).

### Inversion and Editing <a id="inversion-and-editing" name="inversion-and-editing"></a>

A deterministic sampler integrates a differential equation, and a
differential equation can be run in either direction. Running it backwards
gives each image a noise image, its *code*, from which the sampler
reproduces the image. Codes allow interpolation between images. The same
sampler, started from a partly noised image or constrained at every step,
edits and inpaints, all without retraining.

#### The Latent Code <a id="the-latent-code" name="the-latent-code"></a>

`ddim_invert` runs the deterministic sampler upward, from an image at
$t = 0$ toward noise. Each step goes from a level $t$ to the next level
$t' \gt  t$ by the Euler step

$$\bar{\mathbf{x}}\_{t'} = \bar{\mathbf{x}}\_t + (\bar\sigma\_{t'} - \bar\sigma\_t)\\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}\_t, \bar\sigma\_t),$$

with the noise estimate read at the lower end, the only point the encoder
has. The first step, at $\bar\sigma = 0$ where the predictor is undefined,
reads the image with the noise level of the next level instead.

<a id="samplers-the-latent-code" name="samplers-the-latent-code"></a>

```python
@torch.no_grad()  #@save
def ddim_invert(pred, x, path, steps, t_end=1.0):
    """Deterministic DDIM run backwards, from data x at t = 0 to t_end."""
    a, s = path.grid(steps, 0.0, t_end)
    for i in range(steps):
        j = max(i, 1)  # at t = 0 (sigma = 0) x is read at the next level
        eps = pred(x, a[j], s[j])[1]
        x = a[i + 1] * (x - s[i] * eps) / a[i] + s[i + 1] * eps
    return x
```

The decoder steps back down with
$\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}\_{t'}, \bar\sigma\_{t'})$, read at
the upper end. The two estimates differ by the change of
$\hat{\boldsymbol\epsilon}$ over a step, so the round trip is inexact even
with an exact field, and its error should shrink with the step size like any
first-order error. The round trip runs one field in both directions, so its
error is the error of the steps on that field, whether or not the field is
right. What the learned field can still do is change faster along its
trajectories than an exact field would; its round trip would then converge
more slowly than one through an exact field. We encode and decode 100 test
images, each with its own label, with 10 to 200 steps on the linear path,
and send the 20,000 mixture points through the same round trip with the
exact field.

<a id="samplers-the-latent-code-1" name="samplers-the-latent-code-1"></a>

```python
x0 = X_test[:100]
pred = d2l.make_pred(d2l.conditional(ema, y_test[:100]), lin, 'velocity')
codes = {n: d2l.ddim_invert(pred, x0, lin, n) for n in (10, 20, 50, 100, 200)}
recon = {n: d2l.ddim_sample(pred, code, lin, n) for n, code in codes.items()}
for n in codes:  # the mixture's points through its exact field, for contrast
    back = d2l.ddim_sample(pred_exact, d2l.ddim_invert(pred_exact, data, lin, n),
                           lin, n)
    print(f'{n:3d} steps: squared error per pixel '
          f'{((recon[n] - x0) ** 2).mean():.4f}, code std {codes[n].std():.2f}; '
          f'mixture {((back - data) ** 2).mean():.4f}')
d2l.show_gray(torch.cat([x0[:8], recon[10][:8], recon[50][:8]]), 3, 8);
```

Both round trips are inexact, and both errors fall steadily: from ten to a
hundred steps the root-mean-square error shrinks about sixfold in both, well
short of the tenfold of a first-order error, and from fifty steps on the
images' error falls at least as fast as the mixture's. The learned field is
therefore no rougher along its trajectories than an exact one, and what
remains is the error of the steps. At fifty steps it is 0.05 to 0.06 per
pixel on a scale from $-1$ to $1$, and the third row is close to the
originals; at ten steps it is about 0.19, and the second row loses detail
such as the check pattern of the last shirt.

The codes are less satisfactory. Their standard deviation is about 0.7 at
ten steps and still below 0.9 at two hundred, so a code that reproduces its
image is narrower than the noise the sampler was built to start from. A
code is therefore not a typical draw of standard Gaussian noise, and we
have to take care whenever we interpolate between codes or draw new ones
near them.

Methods that edit real photographs through their codes meet a second,
separate difficulty. Inversion follows the trajectory of one field, and a
guided sampler integrates a different one, so guided sampling from the code
leaves that trajectory and no longer returns the image. Null-text inversion
(Mokady et al., 2023) repairs this by optimizing the
null-label embedding at every step until the guided sampler reproduces the
image from its code.

Because the sampler is a continuous function of its code, we can move
between two images by interpolating between their codes. A straight line is
a poor path. Halfway between two codes of equal norm $r$ at an angle
$\omega$ the norm is $r \cos(\omega/2)$, smaller by a factor of about
$\sqrt{2}$ when the codes are nearly orthogonal, as independent noise images
are, and the decoder has never been started from so short a code. Spherical
interpolation moves along the great circle between the two codes instead,

$$
\begin{aligned}
\mathbf{z}\_u &= \frac{\sin\big((1 - u)\omega\big)\\, \mathbf{z}\_0 + \sin(u \omega)\\, \mathbf{z}\_1}{\sin \omega}, \\
\cos \omega &= \frac{\mathbf{z}\_0^\top \mathbf{z}\_1}{\\|\mathbf{z}\_0\\| \\|\mathbf{z}\_1\\|},
\end{aligned}
$$

which keeps the norm of the endpoints. We decode eight points between the
50-step codes of two ankle boots among the test images; one class for the
whole row lets the decoder use one label.

<a id="samplers-the-latent-code-2" name="samplers-the-latent-code-2"></a>

```python
i, j = torch.nonzero(y_test[:100] == y_test[0])[:2, 0]  # one class: one field
z0, z1 = codes[50][i], codes[50][j]
omega = torch.arccos(((z0 * z1).sum() / (z0.norm() * z1.norm())).clamp(-1, 1))
u = torch.linspace(0, 1, 8, device=z0.device).reshape(-1, 1, 1, 1)
zs = (torch.sin((1 - u) * omega) * z0 + torch.sin(u * omega) * z1
      ) / torch.sin(omega)
pred_i = d2l.make_pred(d2l.conditional(ema, y_test[i].repeat(8)), lin,
                       'velocity')
d2l.show_gray(d2l.ddim_sample(pred_i, zs, lin, 50), 1, 8);
```

The shape changes gradually from one boot to the other, but the middle
frames look more like an overlay of the two boots than like a third one.
Spherical interpolation keeps the codes at the right norm; nothing makes the
decoder map the codes between two boots to a third boot.

#### Editing by Partial Noising <a id="editing-by-partial-noising" name="editing-by-partial-noising"></a>

Inversion finds the noise that reproduces an image exactly. For editing we
want the opposite: a starting point that forgets the details of the input
and keeps its layout. Meng et al. (2022) therefore noise a rough
input $\mathbf{y}$, such as a sketch or a crude collage, directly with fresh
noise, to an intermediate time $t\_0$ with $\mathbf{x}\_{t\_0} = \alpha\_{t\_0}
\mathbf{y} + \sigma\_{t\_0} \boldsymbol\epsilon$, and run the sampler from
$t\_0$ back to the data. The noise hides the details of the input that real
images do not have, the sampler replaces them by details that real images
do have, and the coarse layout survives. The time $t\_0$ sets the balance
between fidelity to the input and realism. How good can that balance be?

Our rough inputs are the ten class-mean images, blurred silhouettes that no
real garment looks like, each noised a hundred times to $t\_0 \in \\{0.3,
0.5, 0.7, 1\\}$ and integrated back with 25 DDIM steps under its class label.
We print the squared distance per pixel to the input (fidelity) and the FD
of the 1,000 outputs (realism); the row $t\_0 = 0$ holds the inputs.

<a id="samplers-editing-by-partial-noising" name="samplers-editing-by-partial-noising"></a>

```python
means = torch.stack([X[y == c].mean(0) for c in range(10)])
inputs = means.repeat(100, 1, 1, 1)                  # 1,000 inputs, class i % 10
pred = d2l.make_pred(d2l.conditional(ema, labels), lin, 'velocity')
torch.manual_seed(2)
eps = torch.randn_like(inputs)
edits = {0.0: inputs}
for t0 in (0.3, 0.5, 0.7, 1.0):
    x_t0 = lin.sample(inputs, torch.full((1000,), t0, device=X.device), eps)
    edits[t0] = d2l.ddim_sample(pred, x_t0, lin, 25, t_start=t0).clamp(-1, 1)
for t0, x in edits.items():
    print(f't0 = {t0:.1f}: squared distance to the input '
          f'{((x - inputs) ** 2).mean():.3f}, '
          f'FD {d2l.fid_score(features(x), f_test):.2f}')
d2l.show_gray(torch.cat([x[:10] for x in edits.values()]), 5, 10);
```

The inputs score an FD of 85 to 87; as $t\_0$ grows, the distance to the
input grows and the FD falls. At $t\_0 = 0.3$ the outputs are sharper than
the mean images but blotchy, and their FD of about 30 is that of the
ten-step ancestral chain, far from any deterministic sampler's. At $0.5$
they look like garments with odd textures (11 to 12). Only at $0.7$ does
the FD, about 4, come near that of the ten-step deterministic samplers, and
by then the outline and pose are all that survive of the input. At $t\_0 = 1$
the input is gone: each output is a fresh sample of its class, with an FD
below 2, and since the two rows start from the same noise images, the rows
at $0.7$ and $1$ often look alike. For an input as crude as a class mean,
realism arrives only at a $t\_0$ that leaves little of the input.

#### Inpainting <a id="inpainting" name="inpainting"></a>

Suppose that we know part of an image, the upper half, say, and want the
model to fill in the rest. Write $\mathbf{m}$ for the mask that is one on
the known pixels and $\mathbf{y}$ for their values. At every level we know
what the known pixels of $\mathbf{x}\_s$ should look like: $\alpha\_s
\mathbf{y}$ plus noise of scale $\sigma\_s$. Replacement inpainting
(Song, 2021; Lugmayr et al., 2022) therefore takes each
sampler step as usual and then overwrites the known pixels with a fresh
noisy copy of $\mathbf{y}$ at the new level,

$$\mathbf{x}\_s \leftarrow \mathbf{m} \odot \big(\alpha\_s \mathbf{y} + \sigma\_s \boldsymbol\xi\big) + (\mathbf{1} - \mathbf{m}) \odot \mathbf{x}\_s.$$

Replacement is an approximation. Each step moves all pixels as if the known
ones were free, then overwrites the known ones with noise that knows nothing
of where the step took them. The unknown pixels learn about the known ones
only through the network's next look at the noisy image, so the sampler
does not draw them exactly from their distribution given the known pixels.
`inpaint` runs the sampler one step at a time to make room for the
overwrite.

<a id="samplers-inpainting-and-posterior-sampling-1" name="samplers-inpainting-and-posterior-sampling-1"></a>

```python
@torch.no_grad()
def inpaint(pred, known, mask, path, steps):
    """DDIM from noise that resets the known pixels (mask 1) at each level."""
    a, s = path.grid(steps)
    x = torch.randn_like(known)
    for i in range(steps):
        x0, eps = pred(x, a[i], s[i])
        x = a[i + 1] * x0 + s[i + 1] * eps            # one DDIM step, eta = 0
        noised = a[i + 1] * known + s[i + 1] * torch.randn_like(x)
        x = mask * noised + (1 - mask) * x            # keep the known pixels
    return x
```

We keep the upper half of eight test images and ask for three completions of
each, from different noise, under each image's label. The rows show the
known halves, the three completions and the originals.

<a id="samplers-inpainting-and-posterior-sampling-2" name="samplers-inpainting-and-posterior-sampling-2"></a>

```python
mask = torch.zeros(1, 1, 28, 28, device=X.device)
mask[..., :14, :] = 1                                # the upper half is known
pred = d2l.make_pred(d2l.conditional(ema, y_test[:8].repeat(3)), lin,
                     'velocity')
torch.manual_seed(3)
fills = inpaint(pred, X_test[:8].repeat(3, 1, 1, 1), mask, lin, 50)
d2l.show_gray(torch.cat([X_test[:8] * mask, fills, X_test[:8]]), 5, 8);
```

Most completions continue the known half into a plausible garment of its
class, and the three completions of one image differ. The approximation
shows at the seam: in several completions, the shirts most clearly, the
lower half takes a different texture or shade from the upper half (Exercise
[Inpainting with harmonization](#ex_samplers-repaint) measures and repairs this).

Every sampler in this section integrated the same trained field and differed
only in how. The field itself we have taken on trust: it came from an
unweighted squared error on a target we picked. The next section asks why
this loss is the right one, and what the choices of target, path and
weighting change.

### Summary <a id="summary-5" name="summary-5"></a>

Because training depends only on the marginal distribution of $\mathbf{x}\_t$ at each time $t$, a single trained network supports the entire DDIM sampler family parameterized by the stochasticity strength $\eta \ge 0$. At $\eta = 0$, DDIM is deterministic and coincides with Euler's method on the probability-flow ODE $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ in the rescaled coordinates $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha\_t, \sigma\_t/\alpha\_t)$. On our Fashion-MNIST model, deterministic ODE solvers consistently outperform stochastic samplers ($\eta = 1$ and the ancestral chain) at small and moderate budgets: Heun's second-order method on the linear grid reaches the model's FD plateau in about 20 evaluations, while the second-order Adams–Bashforth multistep solver reaches the guided plateau by 50 evaluations at one evaluation per step. Running the deterministic ODE backward (`ddim_invert`) maps any image to a latent noise code, supporting spherical latent interpolation, partial-noising image edits, and replacement inpainting without retraining.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_samplers-forward-step" name="ex_samplers-forward-step"></a>**The forward step and the Markov member.** ● Given $\mathbf{x}\_0$, draw
   $\mathbf{x}\_t = \alpha\_t \mathbf{x}\_0 + \sigma\_t \boldsymbol\epsilon$ and
   $\mathbf{x}\_s$ from [Eq. 17.5.2](#eq_diffusion-ddim-family) with the same
   $\boldsymbol\epsilon$.
    1. Compute the mean and the covariance of $\mathbf{x}\_t$ given
       $\mathbf{x}\_s$ and $\mathbf{x}\_0$ by conditioning the joint Gaussian.
    1. Show that the mean depends on $\mathbf{x}\_0$ unless $\tilde\sigma$
       takes its value at $\eta = 1$, and that the conditional is then the
       forward step $\mathbf{x}\_t = (\alpha\_t / \alpha\_s) \mathbf{x}\_s +
       \sqrt{\sigma\_t^2 - (\alpha\_t / \alpha\_s)^2 \sigma\_s^2}\\,
       \boldsymbol\nu$ of the noising chain of
       [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths), and conclude that this chain
       is the only member of the family whose forward process is Markov.
    1. Show that with $\tilde\sigma = 0$ at every step the forward process
       is $\mathbf{x}\_t = \alpha\_t \mathbf{x}\_0 + \sigma\_t
       \boldsymbol\epsilon$ with one $\boldsymbol\epsilon$ shared by all
       times. Why can the regression not tell these forward processes apart?
1. <a id="ex_samplers-gaussian-data" name="ex_samplers-gaussian-data"></a>**Gaussian data.** Let the data be one-dimensional with distribution
   $\mathcal{N}(0, v)$.
    1. In the coordinates $(\bar x, \bar\sigma)$, show that the exact noise
       estimate is $\hat\epsilon = \bar\sigma \bar x / (v + \bar\sigma^2)$,
       that one deterministic stride from $\bar\sigma$ to $\bar\sigma'$
       multiplies $\bar x$ by $(v + \bar\sigma \bar\sigma') / (v +
       \bar\sigma^2)$, and that the exact flow multiplies it by $\sqrt{(v +
       \bar\sigma'^2) / (v + \bar\sigma^2)}$.
    1. Show that the factor of the stride never exceeds the exact one, with
       equality only for $\bar\sigma' = \bar\sigma$. What does this imply for
       the variance of deterministic samples of Gaussian data on any grid?
    1. Now take any member of the family [Eq. 17.5.3](#eq_diffusion-ddim-step)
       with $0 \leq \eta \leq 1$ and exact estimates. Write the variance of
       $x\_s$ after one step from $x\_t \sim \mathcal{N}(0, \alpha\_t^2 v +
       \sigma\_t^2)$ as a function of $c = \sqrt{\sigma\_s^2 -
       \tilde\sigma^2}$, and show with the Cauchy--Schwarz inequality that it
       stays below the exact $\alpha\_s^2 v + \sigma\_s^2$ and falls as $\eta$
       grows. Which of the spreads printed in this section does this explain?
    1. Take $v = 0.25$, the variance of one coordinate of a mode of `mix`.
       Compute the standard deviation $s$ of deterministic samples from $x\_1
       \sim \mathcal{N}(0, 1)$ on the variance-preserving grids with 200,
       50, 20, 10 and 5 steps. Compare $2s^2$, the spread of a
       two-dimensional cloud with this standard deviation per coordinate,
       with the data's $0.5$ and with the spreads printed in this section.
       Does a Gaussian mode predict the mixture's contraction, more of it,
       or less?
1. <a id="ex_samplers-dpm-solver" name="ex_samplers-dpm-solver"></a>[extended] **A second-order sampler in log-SNR.** ●● DPM-Solver-2
   (Lu et al., 2022) takes a step from $\bar\sigma$ to
   $\bar\sigma'$ in two evaluations, the second at the midpoint
   $\bar\sigma\_m = \sqrt{\bar\sigma \bar\sigma'}$ in $\log \bar\sigma$:
   $\bar{\mathbf{x}}\_m = \bar{\mathbf{x}} + (\bar\sigma\_m - \bar\sigma)\\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ and
   $\bar{\mathbf{x}}' = \bar{\mathbf{x}} + (\bar\sigma' - \bar\sigma)\\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}\_m, \bar\sigma\_m)$.
    1. Let $h = \log(\bar\sigma / \bar\sigma')$. Write the exact change of
       $\bar{\mathbf{x}}$ over the step as an integral of
       $\hat{\boldsymbol\epsilon}$ along the trajectory, and show that the
       local error of the update is $O(\bar\sigma h^3)$ while that of the
       Euler step is $O(\bar\sigma h^2)$. Assume that
       $\hat{\boldsymbol\epsilon}$ is a smooth function of $\log \bar\sigma$
       along the trajectory and Lipschitz in $\mathbf{x} =
       \bar{\mathbf{x}} / \sqrt{1 + \bar\sigma^2}$, so with a constant of
       order $1/\bar\sigma$ in $\bar{\mathbf{x}}$ at large $\bar\sigma$.
    1. Implement the update with the interface `pred(x, alpha, sigma)`,
       using $\alpha = 1 / \sqrt{1 + \bar\sigma^2}$ and $\sigma = \bar\sigma
       \alpha$, and take the last step to $\bar\sigma = 0$ with Euler's
       method. Compare it with `ode_sample`, `heun_sample` and
       `multistep_sample` at about 11, 21 and 51 evaluations, on the mixture
       with `pred_exact` by the distance to a 1,000-step reference, and on
       images by the FD.
    1. Repeat with levels evenly spaced in $\log \bar\sigma$ between 80 and
       0.002. Which combination of method and grid is best at each budget?
1. <a id="ex_samplers-optimal-variance" name="ex_samplers-optimal-variance"></a>**The optimal reverse variance.** ● A stochastic step from $t$ to $s$ moves
   to the posterior mean $\alpha\_s \hat{\mathbf{x}}\_0 + \sigma\_s \kappa
   \hat{\boldsymbol\epsilon}$ and adds Gaussian noise of variance $v$ per
   coordinate. Ho (2020) tried the forward-step variance and
   the posterior variance; Bao et al. (2022) found the best $v$
   for any data. Assume exact estimates, and let $\bar e\_t =
   \mathbb{E}\\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\\|^2 / d$ be
   the error per coordinate of the exact noise estimate at time $t$ in $d$
   dimensions.
    1. Exercise [Step size and Gaussian reversal](23_chapter_diffusion-models-02-sampling-by-integration.md#ex_gaussian-paths-gaussian-reversal)a of
       [Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration) shows that the true reverse
       transition $q(\mathbf{x}\_s \mid \mathbf{x}\_t)$ has covariance $\tau^2
       \mathbf{I} + c^2 \textrm{Cov}(\mathbf{x}\_0 \mid \mathbf{x}\_t)$, where
       $c$ is the coefficient of $\mathbf{x}\_0$ in the mean of
       $q(\mathbf{x}\_s \mid \mathbf{x}\_t, \mathbf{x}\_0)$. Write that mean as
       $\alpha\_s \mathbf{x}\_0 + \sigma\_s \kappa \boldsymbol\epsilon$ with
       $\boldsymbol\epsilon = (\mathbf{x}\_t - \alpha\_t
       \mathbf{x}\_0)/\sigma\_t$, and conclude that $\tau^2 = \tilde\sigma^2$,
       the posterior variance, and $c = k = \alpha\_s - \sigma\_s \kappa\\,
       \alpha\_t / \sigma\_t$. What is the mean of the true reverse
       transition?
    1. Show that the $v$ that minimizes the expected KL divergence from
       $q(\mathbf{x}\_s \mid \mathbf{x}\_t)$ to the Gaussian step is
       $v^\star = \tilde\sigma^2 + k^2 \bar\sigma\_t^2 \bar e\_t$, and that
       $\bar e\_t = 1 - \sigma\_t^2\\, \mathbb{E}\\|\nabla \log
       p\_t(\mathbf{x}\_t)\\|^2 / d$, so that $v^\star$ follows from the score
       alone.
    1. Show that $v^\star$ is the posterior variance when the data are one
       point, and the forward-step variance when the data are standard
       Gaussian on the variance-preserving path.
    1. (Optional, code.) Estimate $\bar e\_t$ on the mixture with
       `pred_exact` on the 50-step variance-preserving grid, and compare the
       spread of 20,000 samples of the stochastic step with the three
       variances.
1. <a id="ex_samplers-repaint" name="ex_samplers-repaint"></a>[code] **Inpainting with harmonization.** ● The completions of `inpaint`
   can disagree with the known half along the boundary.
    1. Measure the seam: the mean absolute difference between rows 13 and 14
       of the completions, against the same quantity for real test images.
    1. RePaint (Lugmayr et al., 2022) lets the two halves
       exchange information: after each step from $t$ to $s$, it noises the
       result back to $t$ with the forward step and repeats the step, $r$
       times per level. Implement it with $r \in \\{1, 5, 10\\}$ at 50 levels
       and measure the seam again. What does each repetition cost?
    1. Draw five completions of one test image for each $r$. How varied are
       they?
1. <a id="ex_samplers-class-edit" name="ex_samplers-class-edit"></a>[code] **Editing toward another class.** Use the class-conditional model
   of this section and steer with
   `d2l.make_pred(d2l.cfg(ema, c, gamma), lin, 'velocity')`, where `c` holds
   one label per image.
    1. Noise 100 test images of trousers to $t\_0 \in \\{0.3, 0.5, 0.7, 0.9\\}$
       and integrate back with 25 DDIM steps toward the label of dresses, at
       $\gamma = 1$ and $\gamma = 2$. Report the fraction of outputs that
       `cnn` classifies as dresses and the squared distance per pixel to the
       input, as in the editing cell.
    1. From pure noise, sample with the label of trousers and $\gamma = 1$
       from $t = 1$ down to $t^\ast$, then with the label of dresses and the
       two scales of (a) down to $t = 0$ (`ddim_sample` takes `t_start` and
       `t_end`), for $t^\ast \in \\{0.3, 0.5, 0.7, 0.9\\}$. Plot the fraction
       classified as dresses against $t^\ast$, next to the curve of (a) against
       $t\_0$, and compare both with the commitment time of Exercise
       [Commitment time](23_chapter_diffusion-models-02-sampling-by-integration.md#ex_gaussian-paths-commitment-time) of
       [Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration) on the mixture.
    1. Show that with an exact network the two experiments at the same
       $\gamma$ and $t\_0 = t^\ast$ produce outputs with the same distribution.
       Which differences between the curves remain, and where do they come
       from?

    *Part (a) is adapted from Berkeley CS180/280A,
    [Project 5A](https://cal-cs180.github.io/fa25/hw/proj5/parta.html)
    (Fall 2025), Section 1.7.3.*

[Discussions](https://d2l.discourse.group/t/36890)

## Likelihood, Weighting and the Design Space <a id="sec_diffusion-design-space" name="sec_diffusion-design-space"></a>

In the preceding sections we trained diffusion and flow-matching models by unweighted squared error on noise or velocity targets and evaluated them by their samples. Unlike the adversarial models of [Chapter 16](22_chapter_generative-adversarial-networks.md#chap_gans), diffusion models also assign probability densities to data points: Sohl (2015) and Ho (2020) showed that the reverse Markov chain defines a latent-variable model whose evidence lower bound (ELBO) decomposes into a weighted sum of noise-prediction regressions across noise levels, while the probability-flow ODE defines an exact log-likelihood via the instantaneous change-of-variables formula (Song, 2021).

Furthermore, Kingma et al. (2021) and Kingma & Gao (2023) showed that when written in terms of the log signal-to-noise ratio $\lambda\_t = \log(\alpha\_t^2 / \sigma\_t^2)$, every standard diffusion and flow-matching objective reduces to the same integral of the noise-prediction error weighted by a function $w(\lambda)$. Alongside this loss weighting, Karras et al. (2022) (EDM) identified input/output preconditioning and the training noise-level distribution as independent design axes. In this section we derive the discrete and continuous ELBO, compare exact flow likelihoods and bounds on the three-mode mixture, unify published objectives by their implied log-SNR weightings $w(\lambda)$, and run a controlled one-factor ablation on Fashion-MNIST.

<a id="design-space-likelihood-weighting-and-the-design-space" name="design-space-likelihood-weighting-and-the-design-space"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="design-space-likelihood-weighting-and-the-design-space-1" name="design-space-likelihood-weighting-and-the-design-space-1"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

### The Likelihood Bound <a id="the-likelihood-bound" name="the-likelihood-bound"></a>

Let us first write the chain of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) as a generative model and bound its likelihood; the noise regression will then appear by itself.

#### The Chain as a Latent-Variable Model <a id="the-chain-as-a-latent-variable-model" name="the-chain-as-a-latent-variable-model"></a>

Step $k$ of the forward chain shrinks the current point and adds noise, $\mathbf{x}\_k = \sqrt{1 - \beta\_k}\\, \mathbf{x}\_{k-1} + \sqrt{\beta\_k}\\, \boldsymbol\epsilon\_k$, and the steps compose into one Gaussian draw, $\mathbf{x}\_k = \alpha\_k \mathbf{x}\_0 + \sigma\_k \boldsymbol\epsilon$ with $\alpha\_k^2 = \prod\_{j \le k}(1 - \beta\_j)$ and $\sigma\_k^2 = 1 - \alpha\_k^2$: the VP path at the times $t\_k = k/T$. We write $q$ for the distributions of this forward chain. The generative model runs it backward through learned Gaussian steps,

$$
\begin{aligned}
p\_{\boldsymbol\theta}(\mathbf{x}\_{0:T}) &= p(\mathbf{x}\_T) \prod\_{k=1}^{T} p\_{\boldsymbol\theta}(\mathbf{x}\_{k-1} \mid \mathbf{x}\_k), \\
p\_{\boldsymbol\theta}(\mathbf{x}\_{k-1} \mid \mathbf{x}\_k) &= \mathcal{N}\big(\boldsymbol\mu\_{\boldsymbol\theta}(\mathbf{x}\_k, k),\\, \nu\_k \mathbf{I}\big),
\end{aligned}
$$

<p align="right">(17.6.1)</p>

<a id="eq_diffusion-reverse-chain" name="eq_diffusion-reverse-chain"></a>

with $p(\mathbf{x}\_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, a mean $\boldsymbol\mu\_{\boldsymbol\theta}$ computed by a network, and fixed variances $\nu\_k$ ($\sigma\_k$ remains the path's noise scale).

The density of $\mathbf{x}\_0$ is this joint integrated over the latents $\mathbf{x}\_{1:T}$, an integral over $T$ copies of the data space that we cannot compute. Any distribution $q(\mathbf{x}\_{1:T} \mid \mathbf{x}\_0)$ over the latents turns it into an expectation, $p\_{\boldsymbol\theta}(\mathbf{x}\_0) = \mathbb{E}\_{q}\big[p\_{\boldsymbol\theta}(\mathbf{x}\_{0:T}) / q(\mathbf{x}\_{1:T} \mid \mathbf{x}\_0)\big]$, and since the logarithm is concave, the logarithm of an average is at least the average of the logarithms (Jensen's inequality). For the negative log-likelihood this gives an upper bound,

$$
\begin{aligned}
-\log p\_{\boldsymbol\theta}(\mathbf{x}\_0)
&= -\log \mathbb{E}\_{q}\\!\left[\frac{p\_{\boldsymbol\theta}(\mathbf{x}\_{0:T})}{q(\mathbf{x}\_{1:T} \mid \mathbf{x}\_0)}\right] \\
&\le \mathbb{E}\_{q(\mathbf{x}\_{1:T} \mid \mathbf{x}\_0)}\\!\left[-\log \frac{p\_{\boldsymbol\theta}(\mathbf{x}\_{0:T})}{q(\mathbf{x}\_{1:T} \mid \mathbf{x}\_0)}\right] =: L(\mathbf{x}\_0).
\end{aligned}
$$

<p align="right">(17.6.2)</p>

<a id="eq_diffusion-elbo" name="eq_diffusion-elbo"></a>

This is the *evidence lower bound* (ELBO) of variational inference ([Section 36.7](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-latent-em-elbo)) with its sign flipped. In most latent-variable models $q$ has to be learned so that it comes close to the true posterior; here the forward chain supplies it, and nothing about it is learned. The gap in the inequality is $D\_{\textrm{KL}}\big(q(\mathbf{x}\_{1:T} \mid \mathbf{x}\_0) \\,\\|\\, p\_{\boldsymbol\theta}(\mathbf{x}\_{1:T} \mid \mathbf{x}\_0)\big)$, so the bound is tight when the learned reverse chain, given $\mathbf{x}\_0$, retraces the forward chain. Averaged over the data, the bound is at least the cross-entropy $\mathbb{E}\_{p}[-\log p\_{\boldsymbol\theta}(\mathbf{x}\_0)] = H(p) + D\_{\textrm{KL}}(p \\,\\|\\, p\_{\boldsymbol\theta})$, so a model that drops a mode pays on every point of it.

To compare the two chains we substitute their factorizations, the product above for $p\_{\boldsymbol\theta}$ and $q(\mathbf{x}\_{1:T} \mid \mathbf{x}\_0) = \prod\_k q(\mathbf{x}\_k \mid \mathbf{x}\_{k-1})$, which splits the bound into one term per step:

$$
L(\mathbf{x}\_0) = \mathbb{E}\_q\Big[-\log p(\mathbf{x}\_T) - \sum\_{k=1}^{T} \log \frac{p\_{\boldsymbol\theta}(\mathbf{x}\_{k-1} \mid \mathbf{x}\_k)}{q(\mathbf{x}\_k \mid \mathbf{x}\_{k-1})}\Big].
$$

<p align="right">(17.6.3)</p>

<a id="eq_diffusion-elbo-steps" name="eq_diffusion-elbo-steps"></a>

The $k$-th term cannot yet be read as a divergence, since the learned step goes from $\mathbf{x}\_k$ to $\mathbf{x}\_{k-1}$ and the forward step the other way. Bayes' rule turns the forward step around. By the Markov property it does not change when we also condition on $\mathbf{x}\_0$, and then

$$
\begin{aligned}
q(\mathbf{x}\_k \mid \mathbf{x}\_{k-1}) &= q(\mathbf{x}\_k \mid \mathbf{x}\_{k-1}, \mathbf{x}\_0) \\
&= \frac{q(\mathbf{x}\_{k-1} \mid \mathbf{x}\_k, \mathbf{x}\_0)\\, q(\mathbf{x}\_k \mid \mathbf{x}\_0)}{q(\mathbf{x}\_{k-1} \mid \mathbf{x}\_0)}.
\end{aligned}
$$

Substituted for $k \ge 2$, the ratios of marginals telescope, $\prod\_{k=2}^{T} q(\mathbf{x}\_{k-1} \mid \mathbf{x}\_0) / q(\mathbf{x}\_k \mid \mathbf{x}\_0) = q(\mathbf{x}\_1 \mid \mathbf{x}\_0) / q(\mathbf{x}\_T \mid \mathbf{x}\_0)$, and the numerator cancels the forward step left over at $k = 1$. Each remaining logarithm is, in expectation, a divergence:

$$
\begin{aligned}
L(\mathbf{x}\_0)
&= \underbrace{D\_{\textrm{KL}}\big(q(\mathbf{x}\_T \mid \mathbf{x}\_0) \\,\\|\\, p(\mathbf{x}\_T)\big)}\_{L\_T} \\
&\quad + \sum\_{k=2}^{T} \underbrace{\mathbb{E}\_q\\, D\_{\textrm{KL}}\big(q(\mathbf{x}\_{k-1} \mid \mathbf{x}\_k, \mathbf{x}\_0) \\,\\|\\, p\_{\boldsymbol\theta}(\mathbf{x}\_{k-1} \mid \mathbf{x}\_k)\big)}\_{L\_{k-1}} \\
&\quad + \underbrace{\mathbb{E}\_q\big[-\log p\_{\boldsymbol\theta}(\mathbf{x}\_0 \mid \mathbf{x}\_1)\big]}\_{L\_0}.
\end{aligned}
$$

<p align="right">(17.6.4)</p>

<a id="eq_diffusion-elbo-terms" name="eq_diffusion-elbo-terms"></a>

The *prior term* $L\_T$ checks that the chain ends at the Gaussian the sampler starts from, the *denoising terms* $L\_{k-1}$ compare each learned step with the *forward posterior*, the reversal of step $k$ for a known clean point, and the *reconstruction term* $L\_0$ scores the last step. Conditioning on $\mathbf{x}\_0$ makes the forward posterior computable: as a product of two Gaussians in $\mathbf{x}\_{k-1}$, the forward step and $q(\mathbf{x}\_{k-1} \mid \mathbf{x}\_0)$, it is Gaussian (Exercise [The forward posterior](#ex_design-space-forward-posterior) completes the square),

$$
\begin{aligned}
q(\mathbf{x}\_{k-1} \mid \mathbf{x}\_k, \mathbf{x}\_0) &= \mathcal{N}\big(\tilde{\boldsymbol\mu}\_k, \tilde\beta\_k \mathbf{I}\big), \qquad
\tilde\beta\_k = \frac{\beta\_k\\, \sigma\_{k-1}^2}{\sigma\_k^2}, \\
\tilde{\boldsymbol\mu}\_k &= \frac{\alpha\_{k-1}\beta\_k}{\sigma\_k^2}\\, \mathbf{x}\_0 + \frac{\sqrt{1 - \beta\_k}\\, \sigma\_{k-1}^2}{\sigma\_k^2}\\, \mathbf{x}\_k.
\end{aligned}
$$

<p align="right">(17.6.5)</p>

<a id="eq_diffusion-posterior" name="eq_diffusion-posterior"></a>

The mean is a weighted average of where the clean point and the noisy point put $\mathbf{x}\_{k-1}$, and the variance is below the forward step's $\beta\_k$: knowing both ends pins the middle down.

The prior and denoising terms compare Gaussians, so one formula evaluates them. For isotropic Gaussians in $d$ dimensions,

$$
\begin{aligned}
&D\_{\textrm{KL}}\big(\mathcal{N}(\mathbf{m}\_1, v\_1 \mathbf{I}) \\,\\|\\, \mathcal{N}(\mathbf{m}\_2, v\_2 \mathbf{I})\big) \\
&\qquad = \frac{d}{2}\Big(\frac{v\_1}{v\_2} - 1 - \log\frac{v\_1}{v\_2}\Big) + \frac{\\|\mathbf{m}\_1 - \mathbf{m}\_2\\|^2}{2 v\_2},
\end{aligned}
$$

<p align="right">(17.6.6)</p>

<a id="eq_diffusion-gauss-kl" name="eq_diffusion-gauss-kl"></a>

a special case of the formula of [Quantifying the Fit in Nats](22_chapter_generative-adversarial-networks-01-notation.md#subsec_gan_fit). The first part charges a wrong variance, the second a wrong mean, measured in units of the second variance.

How large is each term? The smallest case can be worked by hand. Take one coordinate, data drawn from $\mathcal{N}(0, 1)$, a chain of $T = 2$ steps with $\beta\_1 = \beta\_2 = \tfrac12$, so that $\alpha\_1^2 = \tfrac12$ and $\alpha\_2^2 = \tfrac14$, and the best possible learned means. The prior term compares the chain's end $\mathcal{N}(\alpha\_2 x\_0, \tfrac34)$ with $\mathcal{N}(0, 1)$ and equals $x\_0^2/8 + 0.019$, or $0.144$ on average: two large steps leave much of $x\_0$ behind. The forward posterior of the second step has mean $\tfrac{\sqrt 2}{3}(x\_0 + x\_2)$ and variance $\tilde\beta\_2 = \tfrac13$, and the best learned step replaces $x\_0$ in that mean by its best guess from $x\_2$, which is still uncertain by a variance of $\tfrac34$. With $\nu\_k = \beta\_k$, the forward step's own variance, the expected bound is

$$
\mathbb{E}\\, L = \underbrace{0.144}\_{L\_2} + \underbrace{0.203}\_{L\_1} + \underbrace{1.072}\_{L\_0} = 1.419 = \tfrac12 \log(2\pi e),
$$

the true negative log-likelihood of $\mathcal{N}(0, 1)$: for Gaussian data and these variances, two steps already make the bound exact. The reconstruction term is the easiest to check. Given $x\_1$, the clean point is still uncertain by a variance of $\tfrac12$, which is just $\nu\_1$, so $L\_0 = \tfrac12 \log(2\pi \cdot \tfrac12) + \tfrac12 = 1.072$. With $\nu\_2 = \tilde\beta\_2$ instead, $L\_1$ grows to $0.25$ and the bound to $1.466$. The reason is worth remembering. The forward posterior knows $x\_0$, so its variance is small; the learned step from $x\_2$ does not, and its variance has to include that uncertainty too. At $T = 1000$ the prior term is nearly zero, each step is small, and the denoising terms carry the training signal.

#### From the Bound to Weighted Regression <a id="from-the-bound-to-weighted-regression" name="from-the-bound-to-weighted-regression"></a>

Each denoising term compares two Gaussians whose variances do not depend on the network, so by [Eq. 17.6.6](#eq_diffusion-gauss-kl) only the distance between the means involves $\boldsymbol\theta$:

$$
L\_{k-1} = \mathbb{E}\_q\Big[\frac{1}{2\nu\_k} \big\\|\tilde{\boldsymbol\mu}\_k(\mathbf{x}\_k, \mathbf{x}\_0) - \boldsymbol\mu\_{\boldsymbol\theta}(\mathbf{x}\_k, k)\big\\|^2\Big] + \textrm{const},
$$

<p align="right">(17.6.7)</p>

<a id="eq_diffusion-mean-matching" name="eq_diffusion-mean-matching"></a>

where the constant vanishes for $\nu\_k = \tilde\beta\_k$: each step asks the network for the mean of the forward posterior.

The network does not have to output that mean directly. Substituting $\mathbf{x}\_0 = (\mathbf{x}\_k - \sigma\_k \boldsymbol\epsilon)/\alpha\_k$ into [Eq. 17.6.5](#eq_diffusion-posterior) and using $\sigma\_k^2 = \beta\_k + (1 - \beta\_k)\sigma\_{k-1}^2$, the coefficients of $\mathbf{x}\_k$ combine into $1/\sqrt{1 - \beta\_k}$ and the mean becomes

$$
\tilde{\boldsymbol\mu}\_k = \frac{1}{\sqrt{1 - \beta\_k}}\Big(\mathbf{x}\_k - \frac{\beta\_k}{\sigma\_k}\\, \boldsymbol\epsilon\Big).
$$

<p align="right">(17.6.8)</p>

<a id="eq_diffusion-posterior-mean-eps" name="eq_diffusion-posterior-mean-eps"></a>

Everything here but $\boldsymbol\epsilon$ is known to a network that receives $\mathbf{x}\_k$ and $k$, so we let it predict the noise and form its mean the same way,

$$
\boldsymbol\mu\_{\boldsymbol\theta}(\mathbf{x}\_k, k) = \frac{1}{\sqrt{1 - \beta\_k}}\Big(\mathbf{x}\_k - \frac{\beta\_k}{\sigma\_k}\\, \hat{\boldsymbol\epsilon}\_{\boldsymbol\theta}(\mathbf{x}\_k, k)\Big),
$$

<p align="right">(17.6.9)</p>

<a id="eq_diffusion-mu-theta" name="eq_diffusion-mu-theta"></a>

and the difference of the two means is a multiple of the noise error:

$$
\begin{aligned}
L\_{k-1} &= \mathbb{E}\_{\mathbf{x}\_0, \boldsymbol\epsilon}\Big[\frac{\beta\_k^2}{2\nu\_k (1 - \beta\_k)\sigma\_k^2}\\, \big\\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\_{\boldsymbol\theta}(\alpha\_k \mathbf{x}\_0 + \sigma\_k \boldsymbol\epsilon, k)\big\\|^2\Big] \\
&\quad + \textrm{const}.
\end{aligned}
$$

<p align="right">(17.6.10)</p>

<a id="eq_diffusion-lt-eps" name="eq_diffusion-lt-eps"></a>

Each term of the bound is the noise regression of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) at one level, with a weight, for $\nu\_k = \tilde\beta\_k$ equal to $\beta\_k / (2(1 - \beta\_k)\sigma\_{k-1}^2)$. Over step $k$ the signal-to-noise ratio $\alpha\_k^2/\sigma\_k^2$ falls by the factor $\sigma\_k^2 / ((1 - \beta\_k)\sigma\_{k-1}^2) = 1 + \beta\_k/((1 - \beta\_k)\sigma\_{k-1}^2)$, so with $\lambda\_k = \log(\alpha\_k^2/\sigma\_k^2)$ the weight is

$$
\frac{\beta\_k}{2(1 - \beta\_k)\sigma\_{k-1}^2} = \tfrac12\big(e^{\lambda\_{k-1} - \lambda\_k} - 1\big) \approx \tfrac12(\lambda\_{k-1} - \lambda\_k).
$$

The bound charges every step by how much it lowers the log-SNR. The cell prints both weights along our VP chain ($T = 1000$), next to half the log-SNR step.

<a id="design-space-from-the-bound-to-weighted-regression" name="design-space-from-the-bound-to-weighted-regression"></a>

```python
vp = d2l.GaussianPath.vp()
a, s = vp.grid(1000)
a, s = [float(v) for v in a[::-1]], [float(v) for v in s[::-1]]  # k = 0..T
for k in (2, 10, 100, 500, 1000):
    beta = 1 - (a[k] / a[k - 1]) ** 2
    beta_tilde = beta * s[k - 1] ** 2 / s[k] ** 2
    weight = lambda nu: beta ** 2 / (2 * nu * (1 - beta) * s[k] ** 2)
    dlam = math.log((a[k - 1] * s[k]) ** 2 / (a[k] * s[k - 1]) ** 2)
    print(f'k = {k:4d}: weight {weight(beta):.4f} (nu = beta), '
          f'{weight(beta_tilde):.4f} (nu = beta_tilde), '
          f'half log-SNR step {dlam / 2:.4f}')
```

Where the steps are small, the weight for $\nu\_k = \tilde\beta\_k$ equals half the log-SNR step, and the weight for $\nu\_k = \beta\_k$ differs from it only at the start. Both are largest at the first steps, where the log-SNR drops fastest: twice the printed half-steps gives $0.78$ at $k = 2$ and $0.157$ at $k = 10$. No grid of equal time steps escapes this. Even a constant $\beta$ lowers the log-SNR by at least $\log(k/(k-1))$ at step $k$, which is $\log 2 \approx 0.69$ at $k = 2$ and $\log(10/9) \approx 0.105$ at $k = 10$; our $\beta$ grows along the chain, and our first steps drop by more. After the first few dozen steps both weights stay near $0.01$ or below. The simple loss of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths),

$$
L\_{\textrm{simple}}(\boldsymbol\theta) = \mathbb{E}\_{k,\\, \mathbf{x}\_0,\\, \boldsymbol\epsilon}\\, \big\\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\_{\boldsymbol\theta}(\alpha\_k \mathbf{x}\_0 + \sigma\_k \boldsymbol\epsilon, k)\big\\|^2,
$$

with $k$ uniform on $\\{1, \ldots, T\\}$, sets every weight to one and so neglects the least noisy steps relative to the bound. Ho (2020) found that it nevertheless gives better samples. Those steps hold the finest details of an image ([Noise Levels and Image Scales](#subsec_diffusion-design-space-scales)), which a likelihood counts in full and a viewer hardly notices.

As the steps shrink, the weighted sum becomes an integral over the log-SNR,

$$
L(\mathbf{x}\_0) \to \frac12 \int\_{\lambda\_{\min}}^{\lambda\_{\max}} \mathbb{E}\_{\boldsymbol\epsilon}\big\\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\_{\boldsymbol\theta}(\mathbf{x}\_\lambda, \lambda)\big\\|^2\\, d\lambda + L\_T + L\_0,
$$

<p align="right">(17.6.11)</p>

<a id="eq_diffusion-elbo-continuous" name="eq_diffusion-elbo-continuous"></a>

where $\mathbf{x}\_\lambda$ is the point of the path with log-SNR $\lambda$ (Kingma et al., 2021), from $\lambda\_{\max}$ at the smallest noise level to $\lambda\_{\min}$ at the path's end. In words, the bound is the noise error integrated over the log-SNR with weight one, plus the two end terms. The limit needs steps small in $\lambda$, which the chain's grid lacks at the data end: from the first step to the second the log-SNR falls by more than $\log 2$, whatever $T$ is. There the chain's bound is loose (Exercise [The weights of the bound](#ex_design-space-weights-of-the-bound)).

#### A Number for the Mixture <a id="a-number-for-the-mixture" name="a-number-for-the-mixture"></a>

Two numbers measure the likelihood of a trained network. The bound [Eq. 17.6.11](#eq_diffusion-elbo-continuous) belongs to the stochastic reverse process. The probability-flow ODE of [Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration) is a deterministic map from noise to data, and its density follows by a change of variables. For the exact field the two agree; for a trained network they need not. We train a noise predictor on the VP path with the mixture recipe of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) for $20{,}000$ steps.

<a id="design-space-a-number-for-the-mixture" name="design-space-a-number-for-the-mixture"></a>

```python
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)

torch.manual_seed(0)
_, ema, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(vp, 'eps'),
    lambda: mix.sample(512), 20_000, cosine=True, ema_half_life=700)
```

Along a trajectory of $d\mathbf{x}/dt = \mathbf{u}\_t(\mathbf{x})$ the log-density changes at the rate $-\nabla \cdot \mathbf{u}\_t$: where the flow spreads points apart, the density thins. This is the instantaneous change of variables of [Continuous Normalizing Flows](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-continuous-normalizing-flows). Integrating from a data point at a small time $t\_{\min}$ to $t = 1$, where the density is a standard Gaussian, gives

$$
\log p(\mathbf{x}\_{t\_{\min}}) = \log \mathcal{N}(\mathbf{x}\_1; \mathbf{0}, \mathbf{I}) + \int\_{t\_{\min}}^{1} \nabla \cdot \mathbf{u}\_t(\mathbf{x}\_t)\\, dt.
$$

`pf_nll` integrates the point and its accumulated divergence together on 100 steps that crowd toward the data, where the field changes fastest. It uses the classical fourth-order Runge--Kutta method ([Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta)), a relative of Heun's method of [Section 17.5](#sec_diffusion-samplers) that evaluates the field four times per step. The velocity comes from the noise prediction through the conversions of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths). The divergence is the trace of the $2 \times 2$ Jacobian, one forward-mode derivative per coordinate; in $d$ dimensions that is $d$ derivatives per evaluation, which is why an image needs a cheaper estimate (Exercise [Likelihoods in many dimensions](#ex_design-space-hutchinson)). We start at $t\_{\min} = 0.001$, where the noise is about $1\\%$ of the signal, and take the mixture's exact noise prediction as the reference.

<a id="design-space-a-number-for-the-mixture-1" name="design-space-a-number-for-the-mixture-1"></a>

```python
def eps_exact(x, t):
    """E[eps | x_t] of the mixture, from its posterior mean."""
    x0 = mix.posterior_mean(x, vp.alpha(t), vp.sigma(t))
    return vp.x0_eps('x0', x0, x, t)[1]

def pf_nll(eps_fn, path, x, t_min=1e-3, steps=100):
    """-log p(x) under the probability-flow ODE, RK4 from t_min to 1."""
    def f(x, t):                              # velocity and its divergence
        t = torch.full((len(x),), t, device=x.device)
        def u(x):                             # the velocity, by x0_eps, target
            x0, eps = path.x0_eps('eps', eps_fn(x, t), x, t)
            return path.target('velocity', x0, eps, t)
        e = torch.eye(x.shape[1], device=x.device)
        jvps = [torch.func.jvp(u, (x,), (e_i.expand_as(x),)) for e_i in e]
        return jvps[0][0], sum(j[1][:, i] for i, j in enumerate(jvps))
    ts = (t_min + (1 - t_min) * torch.linspace(0, 1, steps + 1) ** 2).tolist()
    div = torch.zeros(len(x), device=x.device)
    for ta, tb in zip(ts[:-1], ts[1:]):       # from the data to the noise
        h = tb - ta
        k1, d1 = f(x, ta)
        k2, d2 = f(x + h / 2 * k1, ta + h / 2)
        k3, d3 = f(x + h / 2 * k2, ta + h / 2)
        k4, d4 = f(x + h * k3, tb)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        div = div + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
    return (x ** 2).sum(1) / 2 + x.shape[1] / 2 * math.log(2 * math.pi) - div
```

We now draw 20,000 test points from `mix` and run `pf_nll` on the first 4,000
with both the exact noise predictor `eps_exact` and the trained network `ema`,
comparing their probability-flow negative log-likelihoods against the true
`-mix.log_prob(test)`:

<a id="design-space-a-number-for-the-mixture-2" name="design-space-a-number-for-the-mixture-2"></a>

```python
torch.manual_seed(1)
test = mix.sample(20_000)
nll = -mix.log_prob(test)
mean_se = lambda v: f'{v.mean():.4f} +- {v.std() / math.sqrt(len(v)):.4f}'
with torch.no_grad():
    pf_exact, pf_net = (pf_nll(f, vp, test[:4000]) for f in (eps_exact, ema))
print(f'true NLL {mean_se(nll[:4000])} nats')
print(f'flow, exact field - true: {mean_se(pf_exact - nll[:4000])}')
print(f'flow, network - exact field: {mean_se(pf_net - pf_exact)}')
```

The exact field's flow reproduces the true 2.5 nats per point to about four decimals, which checks the integrator. The trained network's negative log-likelihood lies within a few thousandths of a nat of it, a paired difference with a standard error of about a thousandth. The network has learned the density, not only how to sample from it.

The bound needs its two end terms. The prior term is about $\tfrac12 \alpha\_1^2 \\|\mathbf{x}\_0\\|^2 \approx 2 \cdot 10^{-4}$ nats. The last step outputs a Gaussian around $\hat{\mathbf{x}}\_0$ with the variance $e^{-\lambda\_{\max}} = \sigma^2/\alpha^2$ of the smallest noise level, and since $\mathbf{x}\_0 - \hat{\mathbf{x}}\_0 = (\sigma/\alpha)(\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)$,

$$
L\_0 = \frac{d}{2} \log\big(2\pi e^{-\lambda\_{\max}}\big) + \frac12\\, \mathbb{E}\big\\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\_{\boldsymbol\theta}(\mathbf{x}\_{t\_{\min}}, t\_{\min})\big\\|^2 .
$$

We can predict the split before the cell prints it. In two dimensions at a noise level of $0.01$ the first part is about $-7.3$ nats, the log-normalizer of a very narrow Gaussian. The second is about $1$, half the expected squared error of a network that cannot tell noise this small from the data's own variation, so $L\_0 \approx -6.3$. If the whole bound is near 2.5 nats, the integral alone must be about $2.5 + 6.3 \approx 8.8$ nats. Neither part is a likelihood; only the sum bounds one.

`bound` estimates the integral by Monte Carlo, with $\lambda$ uniform and stratified. Pinning the bound down to $0.01$ nats takes a few million network evaluations. The difference between two predictors takes far fewer when both see the same points, levels and noise, because most of the Monte Carlo noise is then common to both and cancels ([Paired Comparisons](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-paired-comparisons)); `bound` therefore evaluates a list of predictors on shared draws.

<a id="design-space-a-number-for-the-mixture-3" name="design-space-a-number-for-the-mixture-3"></a>

```python
@torch.no_grad()
def bound(eps_fns, path, x0, draws, t_min=1e-3):
    """Per-point bound on -log p(x0) for each eps(x, t), on shared draws,
    and its integral over the log-SNR alone."""
    n, d = x0.shape
    a1, s1 = (f(torch.tensor(1.0)).item() for f in (path.alpha, path.sigma))
    lam_max = path.log_snr(torch.tensor(t_min)).item()
    lam_min = 2 * math.log(a1 / s1)               # the end of the path
    scale = (lam_max - lam_min) / (2 * draws)
    prior = (((a1 * x0) ** 2).sum(1) / 2         # KL to N(0, I)
             + d / 2 * (s1 ** 2 - 1 - 2 * math.log(s1)))
    t = torch.full((n,), t_min, device=x0.device)
    eps = torch.randn_like(x0)
    x = path.sample(x0, t, eps)               # the reconstruction term
    ends = [prior + d / 2 * math.log(2 * math.pi / math.exp(lam_max))
            + ((f(x, t) - eps) ** 2).sum(1) / 2 for f in eps_fns]
    integrals = [torch.zeros(n, device=x0.device) for _ in eps_fns]
    for _ in range(draws):                    # log-SNR uniform, stratified
        u = (torch.randperm(n, device=x0.device)
             + torch.rand(n, device=x0.device)) / n
        t = path.time_at(lam_max - u * (lam_max - lam_min))
        eps = torch.randn_like(x0)
        x = path.sample(x0, t, eps)
        for i, f in enumerate(eps_fns):
            integrals[i] += scale * ((f(x, t) - eps) ** 2).sum(1)
    return [e + i for e, i in zip(ends, integrals)], integrals

(b_exact, b_net), (integral, _) = bound([eps_exact, ema], vp, test, 64)
print(f'exact field: integral {integral.mean():.2f} nats, '
      f'prior and reconstruction {(b_exact - integral).mean():.2f} nats')
print(f'bound, exact field - true: {mean_se(b_exact - nll)}')
print(f'bound, network - exact field: {mean_se(b_net - b_exact)}')
```

The cell confirms the prediction: an integral of about 8.75 nats and end terms of about $-6.3$. For the exact field the bound minus the true negative log-likelihood, paired point by point over all 20,000 test points, is zero within its standard error of $0.015$, so with the best possible predictor the continuous bound shows no gap at that precision. The network's bound lies about half a hundredth of a nat above the exact field's, a paired difference resolved to half a thousandth. Both measures agree: on the mixture this network is within half a hundredth of a nat of maximum likelihood.

#### The Simple Loss against the Bound <a id="the-simple-loss-against-the-bound" name="the-simple-loss-against-the-bound"></a>

That result does not yet answer the opening question. With capacity to spare, every weighting that covers all levels has the same minimizer, the exact noise prediction, so any of them would land this close. The weighting can matter only when the network is too small to be exact everywhere; it then decides where the error goes. We therefore train noise predictors with two weightings, the simple loss and the bound's own ($\lambda$ uniform, which `bound_loss` draws through `time_at`), at full width and with 32 hidden units, from two seeds each. Each of the eight models gets 10,000 steps, half the budget of the model above, to keep the experiment affordable. Before reading the result we can guess it. At full width the two weightings should nearly agree. At 32 units the bound-weighted model should have the lower bound, since that is what it is trained on. The simple loss spends far fewer of its draws on nearly clean points and more on the noisy levels, which every sample and every flow trajectory crosses, so it may do better there.

<a id="design-space-a-number-for-the-mixture-4" name="design-space-a-number-for-the-mixture-4"></a>

```python
def bound_loss(path, t_min=1e-3):
    """The noise regression with the log-SNR uniform: the bound's weighting."""
    lam_max, lam_min = (path.log_snr(torch.tensor(t)).item()
                        for t in (t_min, 1.0))
    def loss_fn(net, x0):
        u = torch.rand(len(x0), device=x0.device)
        t = path.time_at(lam_max - u * (lam_max - lam_min))
        eps = torch.randn_like(x0)
        return ((net(path.sample(x0, t, eps), t) - eps) ** 2).sum(1).mean()
    return loss_fn

losses = {'simple': d2l.regression_loss(vp, 'eps'), 'bound': bound_loss(vp)}
nets = {}
for width in (256, 32):
    for name, loss_fn in losses.items():
        for seed in (0, 1):
            torch.manual_seed(seed)
            nets[width, name, seed] = d2l.train_regression(
                d2l.TimeMLP(width, 3).to(device), loss_fn,
                lambda: mix.sample(512), 10_000, cosine=True,
                ema_half_life=700)[1]
```

Each model is scored three ways: by the bound and by the flow likelihood, each as a paired difference from the exact field on the test points, and by its samples, drawn with the ancestral chain from shared noise and scored under the true density. For the samples we report their mean negative log-likelihood under the true density and the fraction of strays, points more than three standard deviations from every mode; the data themselves score about 2.47 nats and 1%.

<a id="design-space-a-number-for-the-mixture-5" name="design-space-a-number-for-the-mixture-5"></a>

```python
b_all, _ = bound([eps_exact, *nets.values()], vp, test, 64)
torch.manual_seed(2)
z = torch.randn(20_000, 2, device=device)        # shared by every model
rows = {}
for (width, name, _), net, b_net in zip(nets, nets.values(), b_all[1:]):
    with torch.no_grad():
        flow = pf_nll(net, vp, test[:4000])
        torch.manual_seed(3)  # the same injected noise for every model
        x = d2l.ancestral_sample(d2l.make_pred(net, vp, 'eps'), z, vp, 1000)
    rows.setdefault((width, name), []).append(
        ((b_net - b_all[0]).mean(), (flow - pf_exact).mean(), mix.nll(x),
         mix.summary(x)['stray']))
print('width loss    bound - exact  flow - exact  samples: NLL  strays'
      '   (seeds 0, 1)')
for (width, name), (r0, r1) in rows.items():
    print(f'{width:5} {name:7}' + ''.join(
        f'{v0:7.4f}{v1:7.4f}' if i < 2 else f'{v0:7.3f}{v1:7.3f}'
        for i, (v0, v1) in enumerate(zip(r0, r1))))
print(f'data {"":36}{mix.nll(test):7.3f}{mix.summary(test)["stray"]:14.3f}')
```

At full width the weighting matters little. All four models lie within two hundredths of a nat of the exact field on both measures, and their samples cannot be told apart, with stray fractions close to the data's. Each weighting is already ahead on its own measure, though, by one to five thousandths of a nat on the bound and by half a hundredth to a hundredth on the flow. At 32 units the split grows and reaches the samples. The bound-weighted model has the lower bound, by one to two hundredths of a nat. The simple loss, which is no bound on the likelihood, nonetheless gives the better flow likelihood, its negative log-likelihood lower by one to two hundredths, and the better samples: a sample negative log-likelihood lower by two to six hundredths and fewer strays, about 1.5 to 1.8% against 2.0 to 2.3%. On this mixture, training on the bound did not give the small network its best likelihood. The likely reason is the one we guessed, where the draws go: uniform $\lambda$ on $[-10.05, 9.12]$ puts about $7/19$, more than a third, of the bound's draws above $\lambda = 2$, where the point is nearly clean, and uniform $t$ on our VP path puts about a tenth there.

So the answer to the opening question is no, with a qualification. The simple loss is not the likelihood bound but the bound's integrand under another weight. With capacity to spare the weight moves either likelihood by about a hundredth of a nat at most; with little capacity it decides between a better bound on one side and a better flow likelihood and better samples on the other.

### Objectives as Weightings <a id="objectives-as-weightings" name="objectives-as-weightings"></a>

The bound weights each unit of log-SNR equally, the simple loss each step of the chain, and flow matching regresses a velocity on another path. In a common variable these are one objective with three weightings.

#### The Log-SNR Form <a id="the-log-snr-form" name="the-log-snr-form"></a>

Each of our losses draws a time $t$, forms $\mathbf{x}\_t$, and takes the squared error of a target. At fixed $\mathbf{x}\_t$ every target is affine in the noise prediction, with a scalar slope that depends only on $t$, so each squared error is $c(t)\\, \\|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\\|^2$ for a factor $c(t)$ set by the target and the path. Changing the variable from $t$ to $\lambda$ gives the form of Kingma & Gao (2023),

$$
\begin{aligned}
\mathcal{L}\_w &= \frac12 \int\_{\lambda\_{\min}}^{\lambda\_{\max}} w(\lambda)\\, \mathbb{E}\big\\|\hat{\boldsymbol\epsilon}\_{\boldsymbol\theta}(\mathbf{x}\_\lambda, \lambda) - \boldsymbol\epsilon\big\\|^2\\, d\lambda, \\
w(\lambda) &= 2\\, c(t)\\, p(t) \left|\frac{dt}{d\lambda}\right|,
\end{aligned}
$$

<p align="right">(17.6.12)</p>

<a id="eq_diffusion-weighted-loss" name="eq_diffusion-weighted-loss"></a>

where $p(t)$ is the density of training times. A loss is thus described completely by one function, how much it cares about the noise error at each log-SNR. The bound [Eq. 17.6.11](#eq_diffusion-elbo-continuous) is the weighting $w \equiv 1$.

The expectation inside the integral does not depend on the path: at the same $\lambda$ two paths hold the same noisy point up to scale ([Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths)), so the network faces the same prediction problem. A schedule thus enters $\mathcal{L}\_w$ only through the weighting and the endpoints $\lambda\_{\min}$ and $\lambda\_{\max}$; for the bound, schedules with the same endpoints give the same loss (Kingma et al., 2021).

As the smallest worked case, take the noise loss with uniform $t$ on the linear path, $c = p = 1$. There $\sigma\_t/\alpha\_t = t/(1 - t) = e^{-\lambda/2}$, so $t = 1/(1 + e^{\lambda/2})$ and $|dt/d\lambda| = \tfrac18 \mathrm{sech}^2(\lambda/4)$. The weighting $w(\lambda) = \tfrac14 \mathrm{sech}^2(\lambda/4)$ is a bump centered at $\lambda = 0$, where signal and noise are equally strong, decaying like $e^{-|\lambda|/2}$ on both sides.

#### Weightings of Published Objectives <a id="weightings-of-published-objectives" name="weightings-of-published-objectives"></a>

The other objectives need two conversions. On the VP path the $\mathbf{v}$-target of Salimans & Ho (2022) satisfies $\hat{\mathbf{v}} - \mathbf{v} = (\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)/\alpha\_t$, so $c = 1/\alpha\_t^2 = 1 + e^{-\lambda}$. The velocity on the linear path satisfies the same relation, and there $1/\alpha\_t = 1 + e^{-\lambda/2}$. With uniform $t$ this gives the following weightings, each up to a constant factor (Exercise [The implied weighting](#ex_design-space-implied-weighting) derives them). The EDM row, which draws its own levels, uses the data's scale $\sigma\_{\mathrm{data}}$, defined with EDM below.

| objective | path and noise levels | $w(\lambda)$ |
|---|---|---|
| bound (ELBO) | any path | $1$ |
| noise, DDPM | VP, linear $\beta$, $t$ uniform | $\lvert dt/d\lambda\rvert$ |
| noise | linear, $t$ uniform | $\mathrm{sech}^2(\lambda/4)$, a bump at $\lambda = 0$ |
| noise | cosine, $t$ uniform | $\mathrm{sech}(\lambda/2)$ |
| $\mathbf{v}$ | cosine, $t$ uniform | $e^{-\lambda/2}$ |
| velocity (flow matching) | linear, $t$ uniform | $e^{-\lambda/2}$ |
| EDM | $\log(\sigma\_t/\alpha\_t) \sim \mathcal{N}(-1.2, 1.2^2)$ | $\mathcal{N}(\lambda; 2.4, 2.4^2)\\,(e^{-\lambda} + \sigma\_{\mathrm{data}}^2)$ |

Algebra of this kind is easy to get wrong by a factor, so let us have the computer check two rows and the peak of the DDPM weighting. `weighting` computes $w(\lambda)$ for uniform $t$ without any algebra: the factor $c(t)$ is the squared slope of a target in the predicted noise, which `x0_eps` and `target` give at a fixed $\mathbf{x}\_t$, and $d\lambda/dt$ comes by forward-mode differentiation, as in `rates`.

<a id="design-space-weightings-of-published-objectives" name="design-space-weightings-of-published-objectives"></a>

```python
def weighting(path, kind, lam):
    """w(lambda) = 2 c(t) |dt / dlambda| for t uniform, where c is the squared
    slope of the target in the predicted noise at a fixed x_t."""
    t = path.time_at(lam)
    x, zero, one = (torch.full((len(t), 1), v) for v in (0.0, 0.0, 1.0))
    def target(eps_hat):                       # the target that eps_hat implies
        return path.target(kind, *path.x0_eps('eps', eps_hat, x, t), t)
    c = ((target(one) - target(zero)) ** 2)[:, 0]
    dlam_dt = torch.func.jvp(path.log_snr, (t,), (torch.ones_like(t),))[1]
    return 2 * c / dlam_dt.abs()

lam = torch.linspace(-8, 8, 9)
w_u = weighting(d2l.GaussianPath.linear(), 'velocity', lam)
w_v = weighting(d2l.GaussianPath.cosine(), 'v', lam)
row = lambda name, w: print(f'{name:26}' + ''.join(f'{v:8.3f}' for v in w))
print(f'{"lambda":26}' + ''.join(f'{v:8.0f}' for v in lam.tolist()))
row('velocity, linear path', w_u.tolist())
row('  times e^(lambda / 2)', (w_u * (lam / 2).exp()).tolist())
row('v, cosine path', w_v.tolist())
row('  divided by the row above', (w_v / w_u).tolist())
fine = torch.linspace(-9, 9, 1801)
peak = fine[weighting(vp, 'eps', fine).argmax()]
print(f'noise, VP path: largest weight at lambda = {peak:.1f}')
```

The velocity weighting is $e^{-\lambda/2}$ to every printed digit, and the $\mathbf{v}$ weighting is the same curve times $0.64$ from $\lambda = -8$ to $4$. The constant, $0.642$ at the noisy end, is $2 \cdot 1.008/\pi$. Our cosine path is that of Nichol & Dhariwal (2021), $\alpha\_t \propto \cos\big(\tfrac{\pi}{2}(t + 0.008)/1.008\big)$ with a small offset of $0.008$ and rescaled to start at one, so its angle advances slightly more slowly than that of $\cos\frac{\pi t}{2}$. The offset matters only where the point is nearly clean, and there the ratio falls, to $0.62$ at $\lambda = 6$ and $0.53$ at $\lambda = 8$. Up to a constant and that clean end, then, $\mathbf{v}$-prediction on the cosine path and flow matching on the linear path are the same objective (Gao et al., 2024). The noise loss on the VP path peaks at $\lambda = -0.9$, a little on the noisy side of the point where signal and noise are equal. The velocity and noise models of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) differ in their weighting, not in what they learn (Figure: Diffusion objectives as weightings of the noise error over the log…).

![Diffusion objectives as weightings of the noise error over the log signal-to-noise ratio $\lambda$. (a) $w(\lambda)$ on a logarithmic scale: the bound is flat, the noise loss on the linear-$\beta$ VP path peaks near $\lambda \approx -1$, $\mathbf{v}$-prediction and flow matching share the curve $e^{-\lambda/2}$, and EDM's weighting (with the paper's $\sigma\_{\mathrm{data}} = 0.5$) is a bump. (b) The density of $\lambda$ under uniform $t$ on the three paths, and under the logit-normal times of Esser et al. (2024) on the linear path.](img/mdl-diffusion-weightings.svg)

<a id="fig_diffusion-weightings" name="fig_diffusion-weightings"></a>

Which of these weightings are likelihood bounds? Surprisingly, more than one. A weighting that is one below some level $\mu$ and zero above is the bound [Eq. 17.6.11](#eq_diffusion-elbo-continuous) for data noised to log-SNR $\mu$: such data start the path at $\mu$, so only the levels below $\mu$ remain in their bound. A weighting that falls monotonically in $\lambda$ is a positive mixture of such steps. Such an $\mathcal{L}\_w$ is therefore the bound for data augmented with Gaussian noise of a random level (Kingma & Gao, 2023). For $w = e^{-\lambda/2}$ the mixing density, $-w'(\mu) = \tfrac12 e^{-\mu/2}$, grows toward low log-SNR, so $\mathbf{v}$-prediction and flow matching are likelihood training of data noised to a random level, mostly a heavy one. They train the coarse structure that survives heavy noise and give the finest detail, which dominates a likelihood, little weight. DDPM's noise loss and EDM's weighting both peak, and they are not bounds of this kind at all.

#### The Time Distribution as Importance Sampling <a id="the-time-distribution-as-importance-sampling" name="the-time-distribution-as-importance-sampling"></a>

Training times enter [Eq. 17.6.12](#eq_diffusion-weighted-loss) only through the product $w(\lambda) = 2c\\, p\\, |dt/d\lambda|$. In principle the density of training times and the weighting are separate choices: for $\lambda$ drawn from any density $p(\lambda)$ that covers the range,

$$
\mathcal{L}\_w = \mathbb{E}\_{\lambda \sim p}\Big[\frac{w(\lambda)}{2\\, p(\lambda)}\\, \mathbb{E}\big\\|\hat{\boldsymbol\epsilon}\_{\boldsymbol\theta}(\mathbf{x}\_\lambda, \lambda) - \boldsymbol\epsilon\big\\|^2\Big],
$$

the importance-sampling identity of [Rejection and Importance Sampling](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayes-importance), so $p(\lambda)$ changes only the variance of the estimate. The choice still matters. Uniform $t$ on the linear-$\beta$ VP path spends almost half its draws below $\lambda = -3$ (panel (b) of Figure: Diffusion objectives as weightings of the noise error over the log…), where the bound's integrand is small: $\mathbf{x}\_t$ there is nearly the noise itself, and predicting the noise from it is easy. Nichol & Dhariwal (2021) moved to the cosine path for this reason. To estimate the bound itself, they also drew its steps by importance (Exercise [The weights of the bound](#ex_design-space-weights-of-the-bound)).

In practice nobody divides by $p(\lambda)$, so a time distribution is a weighting in disguise. A common one is the *logit-normal* of Esser et al. (2024), $t = 1/(1 + e^{-(m + s n)})$ with $n \sim \mathcal{N}(0, 1)$: the center $m$ moves the times along the path, the spread $s$ sets how tightly they cluster, and $m = 0$ concentrates them around $t = \tfrac12$. Used without division at $m = 0$, it multiplies the weighting of the loss by a bump around the middle of the path.

### The Design Space <a id="the-design-space" name="the-design-space"></a>

A diffusion paper fixes a path, a target, a weighting, the training levels, a network and a sampler. Karras et al. (2022) separated these choices and showed that most of them can be made independently, which is what lets us compare them one at a time.

One of these choices, the target, seems to have vanished in the previous part, where every target turned into a weighting of the same noise error. The weighting view says which function a loss is minimized by. It says nothing about how hard that function is for a finite network to output, or how much an error grows when one output is converted into another. Two losses with the same weighting can therefore train different networks (the last part of Exercise [The implied weighting](#ex_design-space-implied-weighting) looks for the difference), and what the network is asked to output still matters.

#### EDM's Table <a id="edm-s-table" name="edm-s-table"></a>

In the columns of Karras et al., who call their own method EDM, three models of [Table: The models of this chapter: the target and path that train the…](23_chapter_diffusion-models-02-sampling-by-integration.md#tab_diffusion_models) and EDM itself read as follows:

| method | training: path, levels, weighting | network output | sampler |
|---|---|---|---|
| DDPM | VP, linear $\beta$, $t$ uniform, simple loss | noise | ancestral chain, 1,000 steps |
| NCSN | $\mathbf{x}\_0 + \sigma\boldsymbol\epsilon$, geometric ladder of $\sigma$, weight $\sigma^2$ | score | annealed Langevin dynamics |
| flow matching | linear, $t$ uniform | velocity | Euler or an adaptive ODE solver |
| EDM | $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, weight $1/c\_{\mathrm{out}}^2$ | preconditioned clean image | Heun on the $\rho = 7$ grid |

NCSN (Song, 2019) ([Scores Across Noise Levels](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-based-generative-modeling)) never scales the data ($\alpha = 1$), the *variance-exploding* view. EDM works in these coordinates on every path, $\bar{\mathbf{x}} = \mathbf{x}/\alpha$ with noise level $\bar\sigma = \sigma/\alpha$, as `ode_sample` does.

EDM's new column is this parameterization: what the network outputs, and how its input and output are scaled. Two considerations decide it. The first is scale. The network $F$ shares its weights across noise levels, so it should see inputs and produce outputs of unit variance at every level. For data of zero mean and standard deviation $\sigma\_{\mathrm{data}}$, the denoiser is

$$
\begin{aligned}
D(\bar{\mathbf{x}}; \bar\sigma) &= c\_{\mathrm{skip}}\\, \bar{\mathbf{x}} + c\_{\mathrm{out}}\\, F(c\_{\mathrm{in}}\\, \bar{\mathbf{x}};\\, \bar\sigma), \\
c\_{\mathrm{in}} &= \frac{1}{\sqrt{\bar\sigma^2 + \sigma\_{\mathrm{data}}^2}}, \quad
c\_{\mathrm{skip}} = \frac{\sigma\_{\mathrm{data}}^2}{\bar\sigma^2 + \sigma\_{\mathrm{data}}^2}, \\
c\_{\mathrm{out}} &= \frac{\bar\sigma\\, \sigma\_{\mathrm{data}}}{\sqrt{\bar\sigma^2 + \sigma\_{\mathrm{data}}^2}},
\end{aligned}
$$

<p align="right">(17.6.13)</p>

<a id="eq_diffusion-edm-precond" name="eq_diffusion-edm-precond"></a>

and trains it on $\\|D - \mathbf{x}\_0\\|^2$ with weight $1/c\_{\mathrm{out}}^2$, which gives $F$ a unit-variance target too (Exercise [EDM's preconditioning](#ex_design-space-edm-preconditioning) derives the coefficients). At low noise the denoiser passes its input through ($c\_{\mathrm{skip}} \to 1$, $c\_{\mathrm{out}} \to 0$) and $F$ only corrects it; at high noise the output is $F$'s guess scaled to the data ($c\_{\mathrm{skip}} \to 0$, $c\_{\mathrm{out}} \to \sigma\_{\mathrm{data}}$). For data that are not centered the derivation goes through with the root mean square in place of $\sigma\_{\mathrm{data}}$, since every variance in it is then a second moment about zero. Karras et al. use $\sigma\_{\mathrm{data}} = 0.5$ for their natural images; we measure the value on our own data below.

The scale argument also shows what goes wrong with a bare noise predictor. It turns its output into a clean image by dividing by the signal coefficient, $\hat{\mathbf{x}}\_0 = (\mathbf{x}\_t - \sigma\_t \hat{\boldsymbol\epsilon})/\alpha\_t$, and on the VP path $\alpha\_1 \approx 0.007$, so near pure noise the division magnifies the noise error about 150-fold. The noise loss, nearly satisfied there by copying the input, has no reason to push its error below the one part in 150 that the division needs. EDM never divides by a small number.

The second consideration is what a finite network can represent. An image lies near a set of much lower dimension than its pixel count, while the noise fills every dimension. At high noise, where the network must produce a whole image from little signal, the clean image is the easier output, and there $c\_{\mathrm{skip}} \to 0$ and $F$ predicts a scaled clean image; at low noise $F$ predicts a multiple of the noise, a small correction to its input. Li & He (2026) take this argument to its limit: transformers on large pixel patches fail at predicting the noise or the velocity and work at predicting the clean image.

`EDM` wraps a network $F(\mathbf{x}, t)$ in this preconditioning in the coordinates of a path ($c\_{\mathrm{in}} \bar{\mathbf{x}} = \mathbf{x}/n$ with $n^2 = \sigma^2 + \alpha^2 \sigma\_{\mathrm{data}}^2$, finite even at $\alpha = 0$) and predicts the clean image; `edm_loss` draws the log-normal levels and applies the weight. Karras et al. also feed the network the noise level as $\tfrac14 \log \bar\sigma$. Our `EDM` passes the path's time $t$, like every other model of this chapter, so that the comparisons below change only the output.

<a id="design-space-edm-s-table" name="design-space-edm-s-table"></a>

```python
class EDM(nn.Module):
    """Karras et al.'s preconditioned denoiser on a path; returns x0-hat."""
    def __init__(self, net, path, sigma_data=0.5):
        super().__init__()
        self.net, self.path, self.sigma_data = net, path, sigma_data

    def forward(self, x, t):
        a = self.path.alpha(t).reshape(-1, 1, 1, 1)
        s = self.path.sigma(t).reshape(-1, 1, 1, 1)
        sd = self.sigma_data
        n = torch.sqrt(s ** 2 + (a * sd) ** 2)
        return a * sd ** 2 / n ** 2 * x + s * sd / n * self.net(x / n, t)

def edm_loss(edm, x0):
    """Log-normal noise levels sigma_bar, loss weight 1 / c_out^2."""
    sigma_bar = torch.exp(-1.2 + 1.2 * torch.randn(len(x0), device=x0.device))
    t = edm.path.time_at(-2 * torch.log(sigma_bar))
    x = edm.path.sample(x0, t, torch.randn_like(x0))
    sd = edm.sigma_data
    weight = (sigma_bar ** 2 + sd ** 2) / (sigma_bar * sd) ** 2
    return (weight.reshape(-1, 1, 1, 1) * (edm(x, t) - x0) ** 2).mean()
```

#### Noise Levels and Image Scales <a id="subsec_diffusion-design-space-scales" name="subsec_diffusion-design-space-scales"></a>

What does a noise level remove from an image? Under an orthonormal two-dimensional Fourier transform, white noise of standard deviation $\sigma$ has power $\sigma^2$ at every frequency, while images concentrate their power at low frequencies; a frequency is hidden once the noise power exceeds the image's. The cell plots the power of the test images, averaged over rings of radius $r$ cycles per image, against three noise levels.

<a id="design-space-noise-levels-are-scales" name="design-space-noise-levels-are-scales"></a>

```python
X, y, X_test, _ = d2l.load_fashion_mnist_pm1()
spec = torch.fft.fft2(X_test[:, 0], norm='ortho')  # noise: power sigma^2
k = torch.fft.fftfreq(28, 1 / 28, device=X.device)
ring = torch.sqrt(k[:, None] ** 2 + k ** 2).round().long().flatten()
power = (torch.bincount(ring, (spec.abs() ** 2).mean(0).flatten())
         / torch.bincount(ring))                  # the mean over each ring
r, power = torch.arange(1, 15), power[1:15].cpu()
d2l.plot(r, [power] + [torch.full((14,), s ** 2) for s in (0.1, 0.3, 1.0)],
         'cycles per image', 'power', xscale='log', yscale='log',
         legend=['images', 'noise, sigma = 0.1', 'sigma = 0.3', 'sigma = 1'])
for s in (0.1, 0.3, 0.5, 1.0, 2.0):
    hidden = (power < s ** 2).nonzero()
    print(f'sigma = {s}: noise dominates from', f'{r[hidden[0]].item()} cycles'
          if len(hidden) else 'no ring below 15')
```

The image power falls by three orders of magnitude from one to fourteen cycles per image. Noise at $\sigma = 0.1$ stays below it everywhere, $\sigma = 0.3$ hides the rings from about 9 cycles per image outward, and $\sigma = 1$ from about 4. Adding noise is thus a low-pass filter whose cutoff falls as $\sigma$ grows, and sampling runs from coarse to fine: the high-noise steps decide a garment's silhouette, the last steps its texture (Dieleman, 2024).

The same view explains why a schedule depends on the resolution. At $56 \times 56$ with the same per-pixel noise, averaging each $2 \times 2$ block recovers the $28 \times 28$ image while the four noise values average to variance $\sigma^2/4$: for the coarse structure the signal-to-noise ratio has grown fourfold, and a schedule tuned at one resolution is too easy at a higher one. Hoogeboom et al. (2023) shift $\lambda\_t$ down by the logarithm of the ratio of pixel counts (Exercise [Resolution and the schedule](#ex_design-space-resolution-schedule), Figure: Noise schedules on the log-SNR clock: $\lambda\_t$ against $t$ for the…).

![Noise schedules on the log-SNR clock: $\lambda\_t$ against $t$ for the linear-$\beta$ VP, cosine and linear paths, and the cosine path shifted for four times the side length ($\lambda\_t - \log 16$). The VP path ends at $\lambda \approx -10$, the others at $-\infty$. The band marks the log-SNR at which noise hides the image above 6 cycles per image on Fashion-MNIST.](img/mdl-diffusion-schedules.svg)

<a id="fig_diffusion-schedules" name="fig_diffusion-schedules"></a>

Block averaging also magnifies whatever signal the end of a schedule leaves behind. Our VP path ends at $\lambda \approx -10$, where the mean of all 784 pixels has a signal-to-noise ratio of at most $784\\, e^{-10} \approx 0.04$, far too little to read. Stable Diffusion's schedule stopped at a log-SNR of about $-5$ on latents of $64 \times 64$ values per channel, where the mean of a channel reaches $4096\\, e^{-5} \approx 28$. The model learned to rely on the brightness that survived, and since its sampler starts from noise of mean zero, it could not generate very bright or very dark images (Lin et al., 2024).

#### One-Factor Comparisons <a id="one-factor-comparisons" name="one-factor-comparisons"></a>

We can now test the choices on images, one at a time. The base is the recipe of [Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images), the velocity on the linear path with $t$ uniform, and each other row changes one thing:

| row | what changes against the base |
|---|---|
| `t logit-normal` | logit-normal times with $m = 0$, $s = 1$, the choice of Esser et al. (2024) |
| `t logit-normal, m = -0.5` | the same, centered at $t \approx 0.38$, nearer the data |
| `cosine path, v` | $\mathbf{v}$ on the cosine path, by the weightings table the base's objective |
| `t at EDM's levels` | EDM's log-normal noise levels, a control for the next row |
| `EDM, clean image` | EDM's preconditioned clean image, with its levels and weight |

Each model is an unconditional 64-channel `d2l.UNet`, trained for 5,000 updates, a third of the budget of [Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images), from two seeds; the base, the control and EDM, whose comparison is the hardest to read, get four. All are sampled from the same 5,000 noise images by Heun's method and scored by the Fréchet distance (FD) against 5,000 test images. The sampler raises a question of fairness. EDM's own paper samples on its $\rho = 7$ grid, but for a model trained with uniform times [Section 17.5](#sec_diffusion-samplers) found that grid no better than the linear one at this budget. It may still suit a model trained at EDM's levels, which the control row lets us check. A comparison on one grid could thus favor one recipe, so every model is sampled on both, EDM's grid (49 evaluations) and the linear grid (48). The cell first measures the pixels, for EDM's $\sigma\_{\mathrm{data}}$, and the floor of [A Reference Value for the Fréchet Distance](23_chapter_diffusion-models-02-sampling-by-integration.md#subsec_diffusion-fd-reference), the FD between two sets of real images.

<a id="design-space-a-recipe-ablation" name="design-space-a-recipe-ablation"></a>

```python
sigma_data = X.pow(2).mean().sqrt().item()     # root mean square of a pixel
print(f'pixels: mean {X.mean():.2f}, standard deviation {X.std():.2f}, '
      f'root mean square {sigma_data:.2f}')
cnn = d2l.fashion_feature_cnn(X, y)
f_test = d2l.fd_features(cnn, X_test[:5000])
floor = d2l.fid_score(f_test, d2l.fd_features(cnn, X_test[5000:]))
print(f'FD, real against real: {floor:.2f}')
```

Fashion-MNIST is mostly black background: the pixels have a mean of $-0.43$ and a root mean square of $0.83$, well above the paper's $0.5$, and the cell passes the measured value to `EDM`. Two sets of 5,000 real images score a little under $0.2$ against each other.

`logit_normal_loss` is `regression_loss` with logit-normal times in place of uniform ones. On the linear path $\bar\sigma = t/(1 - t)$, so $\log \bar\sigma = m + s n$: with $m = -1.2$ and $s = 1.2$ the velocity model trains at EDM's log-normal levels, and the row of that name differs from EDM's only in the parameterization and the weight. It is also a logit-normal centered further toward the data than the $m = -0.5$ row, at $t \approx 0.23$.

<a id="design-space-a-recipe-ablation-1" name="design-space-a-recipe-ablation-1"></a>

```python
def logit_normal_loss(path, kind, m=0.0, s=1.0):
    """regression_loss with logit-normal times t = sigmoid(m + s N(0, 1))."""
    def loss_fn(net, x0):
        t = torch.sigmoid(m + s * torch.randn(len(x0), device=x0.device))
        eps = torch.randn_like(x0)
        error = net(path.sample(x0, t, eps), t) - path.target(kind, x0, eps, t)
        return (error ** 2).flatten(1).sum(1).mean()
    return loss_fn

linear, cosine = d2l.GaussianPath.linear(), d2l.GaussianPath.cosine()
unet = lambda: d2l.UNet(ch=64)
recipes = {  # name: (path, kind of prediction, network, loss)
    'base: velocity, t uniform': (linear, 'velocity', unet,
                                  d2l.regression_loss(linear, 'velocity')),
    't logit-normal': (linear, 'velocity', unet,
                       logit_normal_loss(linear, 'velocity')),
    't logit-normal, m = -0.5': (linear, 'velocity', unet,
                                 logit_normal_loss(linear, 'velocity', -0.5)),
    'cosine path, v': (cosine, 'v', unet, d2l.regression_loss(cosine, 'v')),
    "t at EDM's levels": (linear, 'velocity', unet,  # ln sigma_bar = logit t
                          logit_normal_loss(linear, 'velocity', -1.2, 1.2)),
    'EDM, clean image': (linear, 'x0',
                         lambda: EDM(unet(), linear, sigma_data), edm_loss)}
grids = {'EDM grid': d2l.edm_grid(25),            # 49 network evaluations
         'linear grid': linear.sigma_bars(25)}    # 48 network evaluations
```

The loop trains each recipe, samples every model on both grids from the same noise and prints, for each row and grid, the mean FD over the seeds and then each seed's FD in parentheses. One result we can predict before the run. The $\mathbf{v}$-loss on the cosine path is the base's objective in other coordinates, so it should do no worse.

<a id="design-space-a-recipe-ablation-2" name="design-space-a-recipe-ablation-2"></a>

```python
batch_fn = lambda: X[torch.randint(0, len(X), (128,), device=X.device)]
torch.manual_seed(1)
z = torch.randn(5000, 1, 28, 28, device=device)  # the same noise for every run
four_seeds = ('base: velocity, t uniform', "t at EDM's levels",
              'EDM, clean image')         # to split EDM's gain
models, samples = {}, {}
print(f'{"FD: mean (each seed)":27} {"EDM grid":28} linear grid')
for name, (path, kind, make_net, loss_fn) in recipes.items():
    fd = {g: [] for g in grids}
    for seed in range(4 if name in four_seeds else 2):
        torch.manual_seed(seed)
        _, ema_img, _ = d2l.train_regression(make_net().to(device), loss_fn,
                                             batch_fn, 5_000)
        pred = d2l.make_pred(ema_img, path, kind)
        for g, levels in grids.items():
            x = torch.cat([d2l.heun_sample(pred, z_k, levels)
                           for z_k in z.split(1000)])
            fd[g].append(d2l.fid_score(d2l.fd_features(cnn, x), f_test))
            if seed == 0 and g == 'EDM grid':
                models[name], samples[name] = ema_img, x[:10]
    edm, lin = (f'{sum(fd[g]) / len(fd[g]):.2f} ('
                + ' '.join(f'{v:.2f}' for v in fd[g]) + ')' for g in grids)
    print(f'{name:27} {edm:28} {lin}')
```

At 5,000 updates (one-quarter the 20,000-step budget we will use for latent diffusion in [Section 17.7](23_chapter_diffusion-models-04-latent-diffusion-and-transformers.md#sec_diffusion-latent)), this table measures sample quality early in training across multiple seeds on two sampling grids:

1. **Sampling grid sensitivity:** Every velocity model trained on the linear path (including the control trained at EDM's noise levels) scores $0.3$–$1.3$ FD lower on the linear grid than on the EDM grid, whereas the preconditioned EDM model is insensitive to the grid choice. Training at EDM's levels does not by itself make its grid the better one.
2. **Training noise-level distribution:** Centering logit-normal training times at $m = 0$ ($t = 0.5$) degrades FD by $1.1$–$1.3$ on the EDM grid ($0.5$–$0.75$ on the linear grid) relative to uniform $t$. Shifting the logit-normal center toward the data ($m = -0.5$, $t \approx 0.38$) or using EDM's levels ($m = -1.2$, $t \approx 0.23$) eliminates this deficit.
3. **Target and preconditioning:** On the linear grid, the base velocity recipe, $\mathbf{v}$-prediction on the cosine path, and EDM achieve overlapping FD ranges across seeds.

The samples of the first seed on EDM's grid, one row per recipe in the order of the table, from the same ten noise images:

<a id="design-space-a-recipe-ablation-3" name="design-space-a-recipe-ablation-3"></a>

```python
d2l.show_gray(torch.cat(list(samples.values())), len(samples), 10);
```

In most columns all six recipes draw the same garment from the same noise, differing in detail; only in a few columns does a garment change its kind. The recipes learn nearly the same map from noise to image, as one posterior mean in different weightings should.

The per-level test loss locates the deficit of the centered logit-normal model. The cell evaluates it and the base at single noise levels, on the same 2,000 test images and noise.

<a id="design-space-a-recipe-ablation-4" name="design-space-a-recipe-ablation-4"></a>

```python
x0 = X_test[:2000]
torch.manual_seed(3)
eps = torch.randn_like(x0)
with torch.no_grad():
    for t in (0.01, 0.03, 0.1, 0.5, 0.9, 0.98):
        t = torch.full((len(x0),), t, device=device)
        x, target = linear.sample(x0, t, eps), linear.target(
            'velocity', x0, eps, t)
        loss = [((models[name](x, t) - target) ** 2).flatten(1).sum(1).mean()
                for name in ('base: velocity, t uniform', 't logit-normal')]
        print(f't = {t[0]:.2f}: loss {loss[0]:6.1f} (uniform), '
              f'{loss[1]:6.1f} (logit-normal)')
```

At $t = \tfrac12$, where most of its training times fall, the logit-normal model is slightly better than the base (a loss of 127 against 131); at $t = 0.01$ it is far worse (about 670 to 700 against 420 to 440). It draws fewer than one training time in three thousand below $t = 0.03$, where uniform times draw three in a hundred, and the last steps of every sampler use these levels to fix the fine detail. Esser et al. chose the center for the latents of much larger images; by the scale argument above, a $28 \times 28$ image decides its structure at less noise, and the shifted row moves the training levels there.

#### Choosing a Recipe <a id="choosing-a-recipe" name="choosing-a-recipe"></a>

For a new model, three design rules emerge from our analysis:

1. **Choose a well-conditioned target on a path that reaches pure noise ($\alpha\_1 = 0$):** Velocity prediction on the linear path, $\mathbf{v}$-prediction on the cosine path, and EDM preconditioning remain well scaled at both ends of $[0, 1]$, whereas bare noise prediction divides by $\alpha\_t \to 0$ when reconstructing $\hat{\mathbf{x}}\_0$ at high noise.
2. **Place training levels where spatial structure forms:** For $28 \times 28$ images, uniform $t$ or a logit-normal shifted toward low noise ($m \lt  0$) outperforms a $t = 0.5$-centered logit-normal; as image resolution increases by a factor $r$, shift log-SNR downward by $\log r^2$ ([Noise Levels and Image Scales](#subsec_diffusion-design-space-scales)).
3. **Choose the loss weighting for the samples, not for the bound:** The weighting $w(\lambda) \equiv 1$ trains the likelihood bound and spends much of its effort on low-noise fine detail. Weightings that discount high log-SNR, such as $w(\lambda) = e^{-\lambda/2}$ (flow matching and $\mathbf{v}$-prediction), are the ones that have given good image samples in practice (Kingma & Gao, 2023). On our mixture the bound weighting did not even give the small network its best flow likelihood.

The chapter's default, velocity regression on the linear path with uniform $t$ integrated on the linear grid, satisfies these criteria without extra hyperparameters. In [Section 17.7](23_chapter_diffusion-models-04-latent-diffusion-and-transformers.md#sec_diffusion-latent) we examine how to avoid spending network evaluations on high-frequency pixel detail by moving diffusion into a learned latent space.

### Summary <a id="summary-6" name="summary-6"></a>

Reversing the forward noising chain defines a latent-variable model whose negative log-likelihood is bounded by the ELBO, a sum of noise-prediction errors weighted by half the per-step log-SNR drop $\tfrac12(\lambda\_{k-1} - \lambda\_k)$, with continuous-time limit $\frac12 \int \mathbb{E}\\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\_{\boldsymbol\theta}\\|^2\\, d\lambda$. More generally, every standard diffusion and flow-matching objective can be written in log-SNR coordinates as $\mathcal{L}\_w = \frac12 \int w(\lambda)\\, \mathbb{E}\\|\hat{\boldsymbol\epsilon}\_{\boldsymbol\theta} - \boldsymbol\epsilon\\|^2\\, d\lambda$, where monotonically decreasing weightings $w(\lambda)$ correspond to likelihood bounds on noise-augmented data; in particular, flow matching on the linear path and $\mathbf{v}$-prediction on the cosine path share $w(\lambda) \propto e^{-\lambda/2}$. On the three-mode mixture, a trained network matches the exact oracle's negative log-likelihood within $0.005$ nats under both the continuous ELBO and the probability-flow ODE change-of-variables formula, while under constrained capacity $w(\lambda) \equiv 1$ yields a tighter ELBO whereas unweighted noise regression yields better flow likelihoods and fewer stray samples. Finally, EDM preconditioning scales network inputs, skip connections, and targets to unit variance across noise levels, and because white noise acts as a low-pass filter on natural images, increasing image resolution by a factor $r$ requires shifting the log-SNR schedule downward by $2 \log r$.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_design-space-weights-of-the-bound" name="ex_design-space-weights-of-the-bound"></a>[code] **The weights of the bound.** ● Let $\omega\_k$ be the weight in [Eq. 17.6.10](#eq_diffusion-lt-eps).
    1. Compute $\omega\_k$ for $\nu\_k = \beta\_k$ and for $\nu\_k = \tilde\beta\_k$ at every step $k = 2, \ldots, 1000$ of the VP chain and plot both on a logarithmic axis. What fraction of $\sum\_k \omega\_k$ lies on the steps $k \le 20$ for each choice? What fraction does the simple loss put there?
    1. Evaluate the chain's bound [Eq. 17.6.4](#eq_diffusion-elbo-terms) on the mixture with the exact noise predictor, $\nu\_k = \tilde\beta\_k$, and the reconstruction term of the text at the noise level of step 1. Compare it with the true negative log-likelihood and with the continuous bound of the text. By the two-step example of the text, which steps would you expect to contribute most of the excess, and why?
    1. A minibatch estimate of the chain's bound draws $k$ uniformly. Nichol & Dhariwal (2021) instead draw $k$ with probability $p\_k$ proportional to the root mean square of the per-sample value of $L\_{k-1}$ and divide the drawn term by $p\_k$. Why does this reduce the variance of the estimate? Which steps would such a sampler draw most often on the mixture?
1. <a id="ex_design-space-implied-weighting" name="ex_design-space-implied-weighting"></a>**The implied weighting.** Use [Eq. 17.6.12](#eq_diffusion-weighted-loss).
    1. Show that the velocity loss on the linear path with $t$ uniform has $w(\lambda) \propto e^{-\lambda/2}$, and that the $\mathbf{v}$-loss on the cosine path $\alpha\_t = \cos\frac{\pi t}{2}$, $\sigma\_t = \sin\frac{\pi t}{2}$ has the same weighting.
    1. Show that the noise loss on the cosine path with $t$ uniform has $w(\lambda) \propto \mathrm{sech}(\lambda/2)$, and compute $w$ for the noise loss and the $\mathbf{v}$-loss on the linear-$\beta$ VP path `vp`.
    1. Which of these weightings are monotone in $\lambda$? Which noise levels does the noise loss on the VP path downweight relative to the $\mathbf{v}$-loss on the same path, and by what factor at its last step?
    1. (Code.) By the first part, the $\mathbf{v}$-loss on the cosine path and the velocity loss on the linear path are one objective, yet the comparison of the text trains two different networks with them. Evaluate the two first-seed models of the comparison at single noise levels, as the last cell of the comparison does, after converting both outputs to noise predictions at the same $\lambda$ with `make_pred`. At which levels do they differ? The two paths feed the network the same point at different scales: which scale does each path's input have at $t = 1/2$, and how could the difference explain what you see?
1. <a id="ex_design-space-hutchinson" name="ex_design-space-hutchinson"></a>[code] **Likelihoods in many dimensions.** ● In $d$ dimensions the exact divergence in `pf_nll` takes $d$ forward-mode derivatives per evaluation. Replace it by the Hutchinson trace estimate $\mathbf{r}^\top (\partial \mathbf{u}/\partial \mathbf{x})\\, \mathbf{r}$ of [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf) with one Rademacher vector $\mathbf{r}$ per step, which takes one derivative (Grathwohl et al., 2018).
    1. Show that the resulting estimate of $\log p$ is unbiased. The variance of one probe is derived in the first part of Exercise [Variance of the Hutchinson estimator](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#ex_mdl-odes-solvers-hutchinson-variance) of [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf); measure the standard deviation of the estimate per point on the mixture, and compare it with the gap of a few thousandths of a nat between the trained network and the exact field. How many probes per step, or how many points, does resolving that gap take?
    1. Apply the estimate to the base model of the comparison (the velocity on the linear path) on 100 test images, after adding uniform noise of the width of one gray level, $2/255$, to each pixel. Report the result in bits per dimension, $\big(-\log p(\mathbf{x})/d + \log 127.5\big)/\log 2$, which counts the bits per pixel of the 8-bit image. A density that is uniform over the 256 gray levels scores exactly 8 bits; a working model scores far less, a few bits or fewer, and a value near or above 8 usually means a missing $\log 127.5$ or a sign error. What would 15,000 updates change?
1. <a id="ex_design-space-resolution-schedule" name="ex_design-space-resolution-schedule"></a>**Resolution and the schedule.** Write $\mathrm{SNR}\_t = \alpha\_t^2/\sigma\_t^2$ for data with unit variance per pixel.
    1. Show that multiplying the data by a constant $\kappa$ multiplies the ratio of signal to noise variance in $\mathbf{x}\_t$ by $\kappa^2$ at every $t$.
    1. Upsample each image to $28 r \times 28 r$ pixels by repeating every pixel in an $r \times r$ block, and noise the large image with the same schedule. Show that averaging the noisy image over the blocks gives the original image at the ratio $r^2\\, \mathrm{SNR}\_t$.
    1. For $r = 32$, an $896 \times 896$ image, compute $r^2\\, \mathrm{SNR}\_1$ for `vp`, and find the time of the $28 \times 28$ path with the same ratio. What does the result imply for an $896 \times 896$ model trained with this schedule, whose sampler starts from pure noise?
    1. Which shift of $\lambda\_t$ lets the averaged large image pass through the same ratios as the $28 \times 28$ model? Compare it with the shift of Hoogeboom et al. (2023).
    1. (Code.) Upsample Fashion-MNIST to $56 \times 56$ by repeating pixels, and train the base recipe of the comparison on it twice, once on the linear path and once with $\lambda\_t$ shifted by $-\log 4$, from two seeds each. Does the shift help by more than the seed spread, as the fourth part leads you to expect?
1. <a id="ex_design-space-forward-posterior" name="ex_design-space-forward-posterior"></a>**The forward posterior.** Derive [Eq. 17.6.5](#eq_diffusion-posterior).
    1. Write

       $$q(\mathbf{x}\_{k-1} \mid \mathbf{x}\_k, \mathbf{x}\_0) \propto q(\mathbf{x}\_k \mid \mathbf{x}\_{k-1})\\, q(\mathbf{x}\_{k-1} \mid \mathbf{x}\_0)$$

       as a product of two Gaussians in $\mathbf{x}\_{k-1}$, add their precisions, and combine their means in proportion to precision.
    1. Show that $\tilde\beta\_k \le \beta\_k$, with equality only if $\sigma\_{k-1}^2 = 1$. Where in the chain is $\tilde\beta\_k$ much smaller than $\beta\_k$?
    1. In the two-step example of the text, let the data be $\mathcal{N}(0, a^2)$. Show that the variance $\nu\_2$ that minimizes the bound is $\mathrm{Var}(x\_1 \mid x\_2)$, and that it equals $\tilde\beta\_2$ as $a \to 0$ and $\beta\_2$ at $a = 1$, the two choices of Ho (2020).
1. <a id="ex_design-space-edm-preconditioning" name="ex_design-space-edm-preconditioning"></a>**EDM's preconditioning.** ● Let $\mathbf{x}\_0$ have zero mean and per-coordinate variance $\sigma\_{\mathrm{data}}^2$, independent of the noise.
    1. Choose $c\_{\mathrm{in}}$ so that the input $c\_{\mathrm{in}}(\mathbf{x}\_0 + \bar\sigma\boldsymbol\epsilon)$ of $F$ has unit variance. Writing the training target of $F$ as $(\mathbf{x}\_0 - c\_{\mathrm{skip}}\\, \bar{\mathbf{x}})/c\_{\mathrm{out}}$, choose $c\_{\mathrm{skip}}$ to minimize its variance, and then $c\_{\mathrm{out}}$ to make that variance one. Check the result against [Eq. 17.6.13](#eq_diffusion-edm-precond). Repeat with second moments in place of variances for data whose mean is not zero, and show that $\sigma\_{\mathrm{data}}$ becomes the root mean square.
    1. Show that the loss $\\|D - \mathbf{x}\_0\\|^2 / c\_{\mathrm{out}}^2$ is $\\|F - \textrm{target}\\|^2$, and that, written as a noise loss, it is the noise error times $(e^{-\lambda} + \sigma\_{\mathrm{data}}^2)/\sigma\_{\mathrm{data}}^2$.
    1. With $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, show that EDM's weighting is $w(\lambda) \propto \mathcal{N}(\lambda; 2.4, 2.4^2)\\, (e^{-\lambda} + \sigma\_{\mathrm{data}}^2)$. Where is its peak? Kingma & Gao (2023) make it monotone by holding it at its peak value for all $\lambda$ below the peak. By the theorem of the text, what does the change make of EDM's objective?

[Discussions](https://d2l.discourse.group/t/36891)

