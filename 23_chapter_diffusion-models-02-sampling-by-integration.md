# Diffusion Models — Part 2 of 4

Part 2 of 4 of [Diffusion Models](23_chapter_diffusion-models.md).

## Sampling by Integration <a id="sec_diffusion-integration" name="sec_diffusion-integration"></a>

A network trained along a Gaussian path predicts, at every noise level $t \in [0, 1]$, the marginal velocity $\mathbf{u}\_t(\mathbf{x})$ (or equivalently the score $\nabla \log p\_t(\mathbf{x})$). Why does integrating this deterministic vector field backward from $\mathbf{x}\_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ at $t = 1$ to $t = 0$ produce samples distributed according to $p\_0$, with the exact mode weights $0.5, 0.3, 0.2$ that fixed-level Langevin chains missed?

The guarantee comes from the *continuity equation* of probability transport. Because each conditional Gaussian cloud $p\_t(\mathbf{x} \mid \mathbf{x}\_0)$ satisfies conservation of mass under its conditional velocity, averaging over $p(\mathbf{x}\_0)$ shows that the marginal density $p\_t$ is transported by the posterior-mean velocity $\mathbf{u}\_t(\mathbf{x})$. Song (2021) formulated deterministic sampling via this *probability-flow ODE*, while Ho (2020) sampled via a stochastic reverse Markov chain; as we will show, each ancestral step of DDPM decomposes to first order into an Euler step of the probability-flow ODE plus a Langevin step at the current noise level. In this section we derive both samplers, express the ODE in path-agnostic $(\bar{\mathbf{x}}, \bar\sigma)$ coordinates, and compare the trained networks against the exact oracle on the three-mode mixture.

<a id="integration-sampling-by-integration-1" name="integration-sampling-by-integration-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="integration-sampling-by-integration-2" name="integration-sampling-by-integration-2"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

Each section runs as a notebook of its own, so the cell below rebuilds what we need from [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths): the three-mode mixture and two of its paths, the variance-preserving (VP) path and the linear path. It also defines the exact posterior means $(\hat{\mathbf{x}}\_0, \hat{\boldsymbol\epsilon})$ of the mixture at any point and noise level, which the code calls `oracle`, as in the previous section. Then it retrains two networks, one for each sampler of this section: a velocity model on the linear path for the flow, and a noise model on the VP path for DDPM's chain. The recipe is that of the previous section with half as many steps, and twenty thousand steps suffice. To show this, the cell prints the mean training loss over the last thousand steps, to be compared with the floors of the previous section, about $4.9$ for the velocity and $0.54$ for the noise. Both trainings together take about a minute on one GPU.

<a id="integration-sampling-by-integration-3" name="integration-sampling-by-integration-3"></a>

```python
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)
vp, linear = d2l.GaussianPath.vp(), d2l.GaussianPath.linear()

def oracle(x, alpha, sigma):
    """The exact posterior means (x0_hat, eps_hat) of the mixture at x."""
    x0_hat = mix.posterior_mean(x, alpha, sigma)
    a, s = (torch.as_tensor(v, device=x.device).reshape(-1, 1)
            for v in (alpha, sigma))
    return x0_hat, (x - a * x0_hat) / s

num_steps = 20_000
torch.manual_seed(1)
_, ema_v, losses_v = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(linear, 'velocity'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
torch.manual_seed(2)
_, ema_eps, losses_eps = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(vp, 'eps'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
print(f'loss over the last 1,000 steps: velocity '
      f'{losses_v[-1000:].mean().item():.3f}, '
      f'noise {losses_eps[-1000:].mean().item():.3f}')
```

Both losses are at their floors: neither network has much left to learn from the regression. How close they come to the oracle where it matters, in the samples, is the subject of the last part of this section.

### Transport of Probability Mass <a id="transport-of-probability-mass" name="transport-of-probability-mass"></a>

Let us start with what a velocity field does to a density. Take a cloud of points distributed as $p\_t$ and let every point move for a short time with the velocity $\mathbf{u}\_t(\mathbf{x})$ at its position. No point is created or destroyed, so the density at $\mathbf{x}$ can change only by the mass that flows in minus the mass that flows out. The mass crossing a small window per unit time is the density times the velocity, $p\_t \mathbf{u}\_t$. What this flow carries out of a small box around $\mathbf{x}$, net and per unit volume, is its divergence $\nabla \cdot (p\_t \mathbf{u}\_t) = \sum\_i \partial (p\_t u\_{t,i}) / \partial x\_i$, and the density there falls at exactly that rate. This is the *continuity equation* of fluid mechanics:

$$
\frac{\partial p\_t(\mathbf{x})}{\partial t} = -\nabla \cdot \big(p\_t(\mathbf{x})\\, \mathbf{u}\_t(\mathbf{x})\big).
$$

When a density and a field satisfy it, points that follow the field keep the density of the path at every time, forward or backward. Does the marginal velocity of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) satisfy it together with $p\_t$?

Take one clean point $\mathbf{x}\_0$ first. Its noisy versions form the Gaussian cloud $\mathcal{N}(\alpha\_t \mathbf{x}\_0, \sigma\_t^2 \mathbf{I})$, and each point of the cloud moves with the conditional velocity $\dot\alpha\_t \mathbf{x}\_0 + \dot\sigma\_t \boldsymbol\epsilon$, where $\boldsymbol\epsilon = (\mathbf{x} - \alpha\_t \mathbf{x}\_0)/\sigma\_t$ is the noise that put it at $\mathbf{x}$. This field, call it $\mathbf{u}\_t(\mathbf{x} \mid \mathbf{x}\_0)$, moves this one cloud correctly: a point that keeps its noise $\boldsymbol\epsilon$ sits at $\alpha\_t \mathbf{x}\_0 + \sigma\_t \boldsymbol\epsilon$ at every time, a draw from the cloud, so the cloud and its field satisfy the continuity equation. The marginal density $p\_t$ is the average of the clouds over the data, and the equation is linear in the density, so averaging the clouds' equations gives one for $p\_t$ with the averaged mass flow on the right. By Bayes' rule, $p(\mathbf{x}\_0)\\, p\_t(\mathbf{x} \mid \mathbf{x}\_0) = p\_t(\mathbf{x})\\, p(\mathbf{x}\_0 \mid \mathbf{x}\_t = \mathbf{x})$, so this flow is

$$
\begin{aligned}
\mathbb{E}\_{\mathbf{x}\_0}\big[p\_t(\mathbf{x} \mid \mathbf{x}\_0)\\, \mathbf{u}\_t(\mathbf{x} \mid \mathbf{x}\_0)\big]
&= p\_t(\mathbf{x})\\, \mathbb{E}\big[\dot\alpha\_t \mathbf{x}\_0 + \dot\sigma\_t \boldsymbol\epsilon \\,\big|\\, \mathbf{x}\_t = \mathbf{x}\big] \\
&= p\_t(\mathbf{x})\\, \mathbf{u}\_t(\mathbf{x}).
\end{aligned}
$$

The posterior average in the middle is how the marginal velocity was defined. So the mass that all the clouds together carry across $\mathbf{x}$ is the density there times the marginal velocity, and $p\_t$ and $\mathbf{u}\_t$ satisfy the continuity equation. The samplers of the following sections rest on this result. [Section 38.7](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#sec_mdl-flow-matching-transport) proves it with the conditions it needs.

A reader may object that averaged velocities do not produce averaged trajectories, and the objection is right. The conditional paths (straight lines, on the linear path) pass through every point at every time and cross one another everywhere, while two trajectories of one field never meet at the same time, because a point has only one velocity at a given time. A sample that follows $\mathbf{u}\_t$ follows no conditional path at all. Figure: Conditional paths and trajectories on the linear path, for a mixture… draws both kinds of curve for a mixture of two Gaussians in one dimension: the noise drawn in orange belongs to a clean point in the right mode, and its trajectory ends in the left one. The argument above says nothing about single trajectories; it says that the field reproduces the *density* at every time, and the density is all a sampler needs.

![Conditional paths and trajectories on the linear path, for a mixture of two Gaussians in one dimension. Time runs from the data at $t = 0$ (bottom) to the noise at $t = 1$ (top), and the shading is the density $p\_t$. (a) The conditional paths of nine pairs of a clean point $\mathbf{x}\_0$ (cross) and a noise $\boldsymbol\epsilon$ (dot) are straight lines, and they cross. (b) The trajectories of the marginal field $\mathbf{u}\_t$ from the same nine noises never meet. The orange noise ends in the right mode along its conditional path and in the left mode along its trajectory.](img/mdl-diffusion-crossing-paths.svg)

<a id="fig_diffusion-crossing-paths" name="fig_diffusion-crossing-paths"></a>

This answers our question. Solved exactly, the flow cannot get the mode weights wrong, because it conserves mass at every instant: half of the noise must end in the mode of weight one half. The Langevin chains would have kept the data distribution in place once they reached it, but nothing carried them there across the valleys. The annealed ladder crossed the valleys at its coarse levels, where the noise fills them in, but how many levels and steps it needed was ours to guess. The flow starts from a density it knows, the standard Gaussian, and moves it into the data with a guarantee. Two things can still go wrong: our steps only approximate the solution, and our network only approximates the field. The rest of the section measures both.

The sampler, then, draws $\mathbf{x}$ from $p\_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ and solves the ordinary differential equation

$$
\frac{d\mathbf{x}}{dt} = \mathbf{u}\_t(\mathbf{x}), \qquad \textrm{from } t = 1 \textrm{ down to } t = 0.
$$

<p align="right">(17.3.1)</p>

<a id="eq_diffusion-flow-ode" name="eq_diffusion-flow-ode"></a>

At every time its solution is a draw from $p\_t$, and at $t = 0$ a draw from the data. Song (2021) called it the *probability-flow ODE* ([The Probability-Flow ODE](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-probability-flow-ode)). Nothing random happens after the start: the whole randomness of a sample lies in its starting point.

### Euler's Method on the Probability-Flow ODE <a id="euler-s-method-on-the-probability-flow-ode" name="euler-s-method-on-the-probability-flow-ode"></a>

An ODE is solved numerically by many small straight steps. *Euler's method* ([Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta)) cuts the time from $1$ to $0$ into $K$ equal steps and at each one moves the point against the velocity, $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}\_t(\mathbf{x})/K$ at $t = 1, 1 - 1/K, \ldots, 1/K$. How many steps does the flow need? General data are hard to reason about, so we start from data that make the answer obvious and build up, as Nakkiran et al. (2025) do.

#### From One Point to the Data Mean <a id="from-one-point-to-the-data-mean" name="from-one-point-to-the-data-mean"></a>

Let the data be a single point $\mathbf{x}\_0$. On the linear path ($\alpha\_t = 1 - t$, $\sigma\_t = t$) a point $\mathbf{x}$ at time $t$ carries the noise $\boldsymbol\epsilon = (\mathbf{x} - (1 - t)\mathbf{x}\_0)/t$ and moves with velocity $\boldsymbol\epsilon - \mathbf{x}\_0 = (\mathbf{x} - \mathbf{x}\_0)/t$. Every trajectory is a straight line into $\mathbf{x}\_0$ at constant speed, and a single Euler step of length one, $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}\_1(\mathbf{x}) = \mathbf{x}\_0$, is exact. With two data points the field is the posterior-weighted average of two such straight fields, and the trajectories bend where the posterior switches from one point to the other ([Example: Two Points in One Dimension](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#subsec_mdl-fm-two-point)).

Any distribution is a mixture of point masses, and its trajectories bend wherever the posterior is undecided. At $t = 1$ it is entirely undecided. A point of pure noise says nothing about the clean point it came from, so the posterior is the prior and

$$
\mathbf{u}\_1(\mathbf{x}) = \mathbb{E}\big[\boldsymbol\epsilon - \mathbf{x}\_0 \\,\big|\\, \mathbf{x}\_1 = \mathbf{x}\big] = \mathbf{x} - \mathbb{E}[\mathbf{x}\_0].
$$

One Euler step of length one therefore sends every start to the mean of the data. For our mixture we can predict the result before running anything: $0.5\\,(-2.5, -1.5) + 0.3\\,(2.5, -1.5) + 0.2\\,(0, 2.5) = (-0.5, -0.7)$, a point between the modes, more than four standard deviations from the nearest one. To see what more steps do, we run Euler's method on the exact field of the mixture on the linear path, `mix.velocity`, from five fixed starts, the origin and four points at distance $1.5$ from it, with one, ten and a hundred steps.

<a id="gaussian-paths-the-probability-flow-ode-and-euler-s-method" name="gaussian-paths-the-probability-flow-ode-and-euler-s-method"></a>

```python
@torch.no_grad()
def euler(net, x, steps):
    """Euler's method on dx/dt = net(x, t), from t = 1 down to t = 0."""
    for k in range(steps, 0, -1):
        t = torch.full((len(x),), k / steps, device=x.device)
        x = x - net(x, t) / steps
    return x

starts = torch.tensor([[0.0, 0.0], [1.5, 0.0], [-1.5, 0.0], [0.0, 1.5],
                       [0.0, -1.5]], device=device)
ends = torch.stack([starts] + [euler(mix.velocity, starts, steps)
                               for steps in (1, 10, 100)], 1)
print('start          1 step          10 steps        100 steps')
for row in ends.tolist():
    print('  '.join(f'({x:5.2f}, {y:5.2f})' for x, y in row))
```

The one-step column is the prediction: all five starts land on $(-0.50, -0.70)$, where no data lie. Ten steps already put every start inside a mode, within about $0.2$ of where a hundred steps end, and always on the near side, closer to the data mean; the coarse steps keep a little of the one-step error. Now look at *which* mode each start reaches. The origin, the start below it and the start to its left all end in the heaviest mode, the start on the right in the mode on the right, the one above in the top mode. This is the conservation of mass at work: half of the standard Gaussian must end in the mode of weight one half, so that mode collects the largest region of starts, here including the center of the Gaussian. Nor do the ends sit at the mode centers. The origin ends at $(-1.98, -1.30)$, about one standard deviation of a mode from its center. The flow is a map from noise to data, and every start has a sample of its own.

#### Coordinates for Every Path <a id="coordinates-for-every-path" name="coordinates-for-every-path"></a>

Euler steps in $t$ depend on the path. On the VP path the noise level is still $\sigma\_t = 0.96$ at $t = 0.5$ and has fallen to $0.32$ by $t = 0.1$ ([Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths)): the first half of the time removes almost no noise, and two thirds of it go in the next two fifths of the time. A step in $t$ moves at the rate it finds at its start, and on such a curve a long step misses badly (Exercise [One step in two coordinate systems](#ex_integration-coordinates)). The library's sampler therefore takes its steps in coordinates in which every Gaussian path looks the same. Divide the path by $\alpha\_t$:

$$
\bar{\mathbf{x}} = \frac{\mathbf{x}\_t}{\alpha\_t} = \mathbf{x}\_0 + \bar\sigma\\, \boldsymbol\epsilon,
\qquad \bar\sigma = \frac{\sigma\_t}{\alpha\_t}.
$$

In these coordinates the data keep their scale and only the noise grows, from $\bar\sigma = 0$ at the data to $\bar\sigma = \infty$ at pure noise. Every path becomes the variance-exploding (VE) path of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths), the one the annealed ladder walked down, and $\bar\sigma$ is its noise level. Karras et al. (2022) sample all paths this way. Here the bar means division by $\alpha\_t$, not the square it means in DDPM's $\bar\alpha\_t = \alpha\_t^2$ ([Table: Notation of the diffusion chapter](23_chapter_diffusion-models-01-denoising-and-the-score.md#tab_diffusion-notation)). Along one conditional path $\bar{\mathbf{x}}$ moves in a straight line in $\bar\sigma$ with slope $\boldsymbol\epsilon$. The marginal field is the posterior average of these slopes, the noise prediction:

$$
\frac{d\bar{\mathbf{x}}}{d\bar\sigma} = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}).
$$

Taking the posterior mean of the first equation gives $\bar{\mathbf{x}}\_t = \hat{\mathbf{x}}\_0 + \bar\sigma\_t \hat{\boldsymbol\epsilon}$, so an Euler step from $\bar\sigma\_t$ down to $\bar\sigma\_s$ is $\bar{\mathbf{x}}\_s = \bar{\mathbf{x}}\_t + (\bar\sigma\_s - \bar\sigma\_t)\hat{\boldsymbol\epsilon} = \hat{\mathbf{x}}\_0 + \bar\sigma\_s \hat{\boldsymbol\epsilon}$, and multiplied by $\alpha\_s$,

$$
\mathbf{x}\_s = \alpha\_s\\, \hat{\mathbf{x}}\_0 + \sigma\_s\\, \hat{\boldsymbol\epsilon}.
$$

Thus a step predicts the clean point and the noise, and places them at the next level. [Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers) will meet this update again under the name DDIM. On the linear path it is the Euler step in $t$ itself, as substituting $\mathbf{x}\_t = (1 - t)\hat{\mathbf{x}}\_0 + t\hat{\boldsymbol\epsilon}$ into $\mathbf{x}\_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}\_0)$ shows. On other paths it is a different method, and for data made of one point it is exact at any step length, where the Euler step in $t$ on the VP stride above is far off (Exercise [One step in two coordinate systems](#ex_integration-coordinates)).

`ode_sample` takes these steps through a list of levels $\bar\sigma$, which `sigma_bars` computes from the path's grid in $t$. At pure noise $\bar\sigma$ is infinite and $\bar{\mathbf{x}}$ undefined, but the step needs only $\hat{\mathbf{x}}\_0$ and $\hat{\boldsymbol\epsilon}$, which the predictor computes from the noise itself, so the first step starts from $\mathbf{x}$.

<a id="samplers-second-order-and-the-step-grid-2" name="samplers-second-order-and-the-step-grid-2"></a>

```python
@d2l.add_to_class(d2l.GaussianPath)  #@save
def sigma_bars(self, steps):
    """sigma_bar = sigma / alpha on the grid of steps; inf where alpha = 0."""
    a, s = self.grid(steps)
    return [s_k / a_k if a_k > 0 else math.inf for a_k, s_k in zip(a, s)]

def pred_bar(pred, xb, r):  #@save
    """pred at x = alpha x_bar, sigma_bar = r; at r = inf, x_bar is noise."""
    if math.isinf(r):
        return pred(xb, 0.0, 1.0)
    a = 1 / math.sqrt(1 + r ** 2)
    return pred(xb * a, a, r * a)

@torch.no_grad()  #@save
def ode_sample(pred, x, sigma_bars):
    """Euler (= DDIM) on d x_bar / d sigma_bar = eps, from x to data; x is the
    noisy point at the first level, unit-variance scale (noise if inf)."""
    r0 = sigma_bars[0]
    xb = x if math.isinf(r0) else x * math.sqrt(1 + r0 ** 2)  # x / alpha
    for r_t, r_s in zip(sigma_bars[:-1], sigma_bars[1:]):
        x0, eps = pred_bar(pred, xb, r_t)
        xb = x0 + r_s * eps                    # the Euler (= DDIM) step
    return xb
```

A sampler needs $\hat{\mathbf{x}}\_0$ and $\hat{\boldsymbol\epsilon}$ at any $(\alpha, \sigma)$, and `make_pred` turns a trained network of any kind into such a predictor. In this section each network runs on its own path, and `make_pred` only converts its prediction into the pair. Later sections run a network on another path's grid; then `make_pred` first finds the time on the network's own path with the same log-SNR (by bisection in `time_at`) and rescales the point to that path. A noise model has one blind spot. At pure noise, $\alpha = 0$, the clean point $\hat{\mathbf{x}}\_0 = (\mathbf{x} - \sigma\hat{\boldsymbol\epsilon})/\alpha$ is undefined, so a noise model cannot start a sampler on the linear path; on the VP path $\alpha$ stays positive, about $0.007$ at $t = 1$, and that is where we use it.

<a id="gaussian-paths-four-targets-one-oracle-1" name="gaussian-paths-four-targets-one-oracle-1"></a>

```python
@d2l.add_to_class(d2l.GaussianPath)  #@save
def time_at(self, log_snr):
    """The time with a given log-SNR, by bisection (lambda_t falls in t)."""
    lo, hi = torch.zeros_like(log_snr), torch.ones_like(log_snr)
    for _ in range(50):
        mid = (lo + hi) / 2
        later = self.log_snr(mid) > log_snr      # the answer lies after mid
        lo, hi = torch.where(later, mid, lo), torch.where(later, hi, mid)
    return (lo + hi) / 2

def make_pred(net, path, kind):  #@save
    """pred(x, alpha, sigma) -> (x0, eps) from net(x, t) of a kind on path."""
    def pred(x, alpha, sigma):
        log_snr = 2 * math.log(alpha / sigma) if alpha > 0 else -math.inf
        t = path.time_at(torch.tensor(log_snr, dtype=torch.float64))
        x = x * (path.sigma(t).item() / sigma)  # the same point on our path
        t = torch.full((len(x),), t.item(), device=x.device)
        return path.x0_eps(kind, net(x, t), x, t)
    return pred
```

#### The Learned Field <a id="the-learned-field" name="the-learned-field"></a>

Does the trained velocity network behave like the exact field, landing on the data mean after one step and in the modes after ten? We run it from $2{,}000$ standard Gaussian starts with one, ten and a hundred steps of `ode_sample`. Two more rows make the numbers readable: $2{,}000$ draws from the data themselves, the gray points of the plot, and the oracle taking the same ten steps from the same starts. Last, the cell runs `ode_sample` with the oracle against the plain Euler loop with `mix.velocity`. On the linear path the two take identical steps, so they should agree up to rounding.

<a id="gaussian-paths-the-probability-flow-ode-and-euler-s-method-1" name="gaussian-paths-the-probability-flow-ode-and-euler-s-method-1"></a>

```python
torch.manual_seed(3)
x_T = torch.randn(2000, 2, device=device)
pred_v = make_pred(ema_v, linear, 'velocity')
samples = [ode_sample(pred_v, x_T, linear.sigma_bars(steps))
           for steps in (1, 10, 100)]
data = mix.sample(2000)
print('one step: mean', [round(v, 3) for v in samples[0].mean(0).tolist()],
      'std', [round(v, 3) for v in samples[0].std(0).tolist()])
print(f'{"data":>18}:', mix.summary(data))
for steps, x in zip((10, 100), samples[1:]):
    print(f'{steps:>3} steps, network:', mix.summary(x))
print('  10 steps, oracle:',
      mix.summary(ode_sample(oracle, x_T, linear.sigma_bars(10))))
exact = (ode_sample(oracle, x_T, linear.sigma_bars(100))
         - euler(mix.velocity, x_T, 100)).abs().max().item()
print(f'ode_sample against the loop on the exact field: {exact:.0e}')
d2l.scatter_panels(samples, ['1 step', '10 steps', '100 steps'], data=data);
```

A single step collapses every initial point onto the data mean $\approx (-0.5, -0.7)$ (up to a small network approximation error of a few hundredths at $t = 1$). Ten Euler steps separate the three modes with weights near $0.5, 0.3, 0.2$, but leave $\approx 3\\%$ strays (versus $1.1\\%$–$1.5\\%$ for the true data) and slightly narrow the within-mode spread ($0.45$ versus $0.48$–$0.49$). Running 10 Euler steps with the exact `oracle` yields the same mode weights (within $0.003$) and a spread of $0.46$. The exact field narrows the modes almost as much as the network does, so the narrowing comes from the solver. The strays have two sources: the oracle leaves $2\\%$–$3\\%$, more than the data but fewer than the network, so the solver and the network both contribute. With 100 Euler steps, the learned network matches the true data's strays ($\approx 1.3\\%$), spread, and mode weights within Monte Carlo error, while `ode_sample` on the exact oracle matches the explicit Euler loop to single-precision floating-point accuracy ($10^{-4}$).

### The Ancestral Chain and the Reverse SDE <a id="the-ancestral-chain-and-the-reverse-sde" name="the-ancestral-chain-and-the-reverse-sde"></a>

DDPM samples differently. It runs the reverse chain of Figure: The graphical model of a diffusion model, one noisy step at a time, from $t = 1$ to $t = 0$. Why should a chain of noisy steps work at all, and how does it relate to the flow?

#### The Ancestral Step <a id="the-ancestral-step" name="the-ancestral-step"></a>

The reversal of a small forward step is nearly Gaussian (Sohl, 2015), and given the clean point it is exactly Gaussian. For $s \lt  t$, Bayes' rule makes $q(\mathbf{x}\_s \mid \mathbf{x}\_t, \mathbf{x}\_0)$ proportional to the product of two Gaussians in $\mathbf{x}\_s$, the forward step $q(\mathbf{x}\_t \mid \mathbf{x}\_s)$ and the noising $q(\mathbf{x}\_s \mid \mathbf{x}\_0)$, so it is Gaussian with a mean linear in $\mathbf{x}\_t$ and $\mathbf{x}\_0$. Ho et al.'s step puts $\hat{\mathbf{x}}\_0$ for $\mathbf{x}\_0$ in that mean and adds fresh noise with the variance $\beta = 1 - \alpha\_t^2/\alpha\_s^2$ that the forward step from $s$ to $t$ adds. It is called *ancestral* because each $\mathbf{x}\_s$ is drawn given its parent $\mathbf{x}\_t$, as in ancestral sampling of a graphical model. On the VP path, substituting $\hat{\mathbf{x}}\_0 = (\mathbf{x}\_t - \sigma\_t \hat{\boldsymbol\epsilon})/\alpha\_t$ and the score $\nabla \log p\_t = -\hat{\boldsymbol\epsilon}/\sigma\_t$ into the mean and simplifying, the step reads

$$
\mathbf{x}\_s = \frac{\mathbf{x}\_t + \beta\\, \nabla \log p\_t(\mathbf{x}\_t)}{\sqrt{1 - \beta}} + \sqrt{\beta}\\, \mathbf{z},
\qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
$$

<p align="right">(17.3.2)</p>

<a id="eq_diffusion-ancestral-score" name="eq_diffusion-ancestral-score"></a>

Is this a new sampler or the old one with noise added? It is instructive to expand $1/\sqrt{1 - \beta} \approx 1 + \beta/2$ and keep the terms of first order in $\beta$, together with the noise $\sqrt\beta\\, \mathbf{z}$. The step then splits into two:

$$
\begin{aligned}
\mathbf{x}\_s &\approx \Big[ \mathbf{x}\_t + \tfrac{\beta}{2} \nabla \log p\_t(\mathbf{x}\_t) + \sqrt{\beta}\\, \mathbf{z} \Big] \\
&\quad + \tfrac{\beta}{2} \big( \mathbf{x}\_t + \nabla \log p\_t(\mathbf{x}\_t) \big).
\end{aligned}
$$

The bracket is the Langevin step $\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2} \nabla \log p + \sqrt{h}\\, \boldsymbol\xi$ of [Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising) with step size $h = \beta$ on the density $p\_t$: it leaves $p\_t$ in place and pulls stray points back toward it. The second term is one Euler step of the probability-flow ODE from $t$ back to $s$. On the VP path the marginal velocity is $\mathbf{u}\_t = -\tfrac12 \beta(t)\\, (\mathbf{x} + \nabla \log p\_t)$: this is the score–velocity identity of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) with $\dot\alpha\_t/\alpha\_t = -\beta(t)/2$ and $\alpha\_t^2 + \sigma\_t^2 = 1$. Here $\beta(t) = 0.1 + 19.9\\, t$ is the rate of the VP schedule, and a short step has $\beta \approx \beta(t)\\, (t - s)$. The Euler step from $t$ back to $s$ therefore moves the point by $-(t - s)\\, \mathbf{u}\_t = \tfrac12 \beta(t)\\, (t - s)\\, (\mathbf{x}\_t + \nabla \log p\_t) \approx \tfrac{\beta}{2} (\mathbf{x}\_t + \nabla \log p\_t)$, which is the second term. An ancestral step is a flow step plus a Langevin correction at the current noise level. The chain does what the ODE does, and its Langevin half pulls points back toward $p\_t$, which can undo part of an earlier error; whether it does so in practice is measured in [Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers), where Figure: The two ends of the DDIM family on the three-mode mixture with the… draws deterministic and noisy trajectories from the same starting points.

#### The Reverse SDE <a id="the-reverse-sde" name="the-reverse-sde"></a>

In continuous time the reversal becomes exact. No code in this section needs that limit, but papers write their samplers in its notation, so it is worth one piece of notation. A *stochastic differential equation* (SDE) $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\\, dt + g(t)\\, d\mathbf{W}$ is shorthand for the limit, as $\Delta t \to 0$, of the steps

$$
\mathbf{x} \leftarrow \mathbf{x} + \mathbf{f}\\, \Delta t + g \sqrt{\Delta t}\\, \mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}):
$$

a deterministic *drift* $\mathbf{f}$ plus Gaussian noise whose variance grows in proportion to the time step. The forward chain of DDPM is such a step with $\Delta t = 1/T$, $\mathbf{f} = -\tfrac12 \beta(t)\\, \mathbf{x}$ and $g^2 = \beta(t)$, because $\sqrt{1 - \beta\_k} \approx 1 - \beta\_k/2$ and $\beta\_k \approx \beta(t)\\, \Delta t$. Anderson (1982) showed that such a process is reversed, from $t = 1$ down to $t = 0$, by the steps $\mathbf{x} \leftarrow \mathbf{x} - [\mathbf{f} - g^2 \nabla \log p\_t(\mathbf{x})]\\, \Delta t + g \sqrt{\Delta t}\\, \mathbf{z}$ in the limit $\Delta t \to 0$: in that limit they have the same marginals $p\_t$ as the forward process. Papers write the reversal as an SDE in which time runs backward,

$$
\begin{aligned}
d\mathbf{x} &= \big[ \mathbf{f} - g^2 \nabla \log p\_t(\mathbf{x}) \big]\\, dt + g\\, d\bar{\mathbf{W}}, \\
\textrm{with the same marginals as}\quad
\frac{d\mathbf{x}}{dt} &= \mathbf{f} - \tfrac12 g^2 \nabla \log p\_t(\mathbf{x}),
\end{aligned}
$$

<p align="right">(17.3.3)</p>

<a id="eq_diffusion-reverse" name="eq_diffusion-reverse"></a>

where $d\bar{\mathbf{W}}$ stands for the fresh noise of each backward step. Why do the two share their marginals? Their backward steps differ by $\tfrac12 g^2 \nabla \log p\_t\\, \Delta t + g \sqrt{\Delta t}\\, \mathbf{z}$, which is a Langevin step of size $h = g^2 \Delta t$ on $p\_t$, and a Langevin step leaves $p\_t$ in place: the split of the ancestral step, in continuous time. For the VP path the ODE on the right is $\mathbf{u}\_t = -\tfrac12 \beta(t)\\, (\mathbf{x} + \nabla \log p\_t)$, the probability-flow ODE [Eq. 17.3.1](#eq_diffusion-flow-ode) of that path. The reversed steps read $\mathbf{x} + \tfrac12 \beta(t) \Delta t\\, \mathbf{x} + \beta(t) \Delta t\\, \nabla \log p\_t + \sqrt{\beta(t) \Delta t}\\, \mathbf{z}$, which is the expanded ancestral step with $\beta = \beta(t)\\, \Delta t$: the ancestral chain is, to first order, the simplest discretization of the reverse SDE, the Euler--Maruyama method ([The Euler--Maruyama Scheme](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-euler-maruyama)). Between the ODE, which adds no noise, and the SDE lies a whole family of samplers with the same marginals: the more noise a sampler injects, the stronger the score term in its drift that pulls the extra spread back ([Time Reversal](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-time-reversal), Figure: Reverse-time trajectories from the same four starting points at…).

`ancestral_sample` takes the exact step, not its first-order form, on any path and with any predictor `pred(x, alpha, sigma) -> (x0, eps)`. It moves to the mean of $\mathbf{x}\_s$ given $\mathbf{x}\_t$ and $\hat{\mathbf{x}}\_0$, and adds noise with the variance $\sigma\_t^2 - (\alpha\_t/\alpha\_s)^2 \sigma\_s^2$ of the forward step from $s$ to $t$, which is $\beta$ on the VP path.

<a id="gaussian-paths-the-reverse-sde-and-the-ancestral-chain" name="gaussian-paths-the-reverse-sde-and-the-ancestral-chain"></a>

```python
@torch.no_grad()  #@save
def ancestral_sample(pred, x, path, steps, *, t_start=1.0):
    """Ho et al.'s sampler from x at t_start (1 is noise) to data at t = 0."""
    a, s = path.grid(steps, t_start)
    for i in range(steps):
        x0, eps = pred(x, a[i], s[i])
        ratio = s[i + 1] * a[i] / (a[i + 1] * s[i])
        x = a[i + 1] * x0 + s[i + 1] * ratio * eps      # the posterior mean
        if s[i + 1] > 0:                                # no noise at t = 0
            var = s[i] ** 2 - (a[i] / a[i + 1] * s[i + 1]) ** 2  # forward step
            x = x + math.sqrt(var) * torch.randn_like(x)
    return x
```

We run two hundred steps of the chain with the noise model, from the same $2{,}000$ starts as the flow. Ho et al. took a thousand steps for images; in the plane two hundred are plenty.

<a id="gaussian-paths-the-reverse-sde-and-the-ancestral-chain-1" name="gaussian-paths-the-reverse-sde-and-the-ancestral-chain-1"></a>

```python
pred_eps = make_pred(ema_eps, vp, 'eps')
print(mix.summary(ancestral_sample(pred_eps, x_T, vp, 200)))
```

The chain recovers the three modes with the right weights, up to the sampling error of $2{,}000$ points, and its strays stay at about one percent or below, like those of the flow at a hundred steps.

### Samples from Both Samplers <a id="samples-from-both-samplers" name="samples-from-both-samplers"></a>

So far each sampler ran once on $2{,}000$ points, too few to tell an error of the network from the luck of the draw. We now compare the network with the oracle under identical conditions: $20{,}000$ starts, two hundred ancestral steps of the noise model and a hundred Euler steps of the velocity model, each repeated with `oracle` in place of the network from the same starts and, for the chain, with the same injected noise. Every difference between a network row and its oracle row is then the network's doing. At this sample size a mode weight carries a standard error of about $0.0035$. The cell also counts the starts that network and oracle send to different modes.

<a id="gaussian-paths-samples-from-both-samplers" name="gaussian-paths-samples-from-both-samplers"></a>

```python
torch.manual_seed(5)
x_T = torch.randn(20_000, 2, device=device)
runs = {'data': mix.sample(20_000)}
for name, pred in (('network', pred_eps), ('oracle', oracle)):
    torch.manual_seed(6)                       # the same noise for both
    runs[f'ancestral, {name}'] = ancestral_sample(pred, x_T, vp, 200)
for name, pred in (('network', pred_v), ('oracle', oracle)):
    runs[f'Euler, {name}'] = ode_sample(pred, x_T, linear.sigma_bars(100))
for name, x in runs.items():
    print(f'{name:>18}:', mix.summary(x))
print('standard error of a weight:', [round(math.sqrt(w * (1 - w) / 20_000), 4)
                                      for w in mix.weights.tolist()])
mode = lambda x: ((x[:, None] - mix.means) ** 2).sum(-1).argmin(1)
for s in ('ancestral', 'Euler'):
    moved = mode(runs[s + ', network']) != mode(runs[s + ', oracle'])
    print(f'{s}: network and oracle end in different modes for '
          f'{moved.float().mean().item():.2%} of the starts')
d2l.scatter_panels([runs[k][:2000] for k in runs],
                   list(runs), lim=4.5, size=2.4);
```

In both samplers, the trained network and the exact oracle send only $0.2\\%$ to $0.5\\%$ of the 20,000 initial points to different modes, and every mode weight of a network run lies within $0.004$ of its paired oracle run (on the order of the binomial standard error $\approx 0.0035$). Both samplers also match the true data's spread (within $0.01$) and stray fraction ($\approx 1.1\\%$, the Gaussian tail beyond $3s$).

At 100–200 steps on the mixture, the deterministic ODE and the stochastic ancestral chain achieve virtually identical distributional accuracy. They differ in their structural properties: the probability-flow ODE defines a deterministic, invertible bijection between noise $\mathbf{x}\_1$ and data $\mathbf{x}\_0$, enabling latent interpolation and exact likelihood evaluation, whereas the ancestral chain injects Langevin noise that can damp discretization or score errors along the trajectory ([Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers)). [Table: The models of this chapter: the target and path that train the…](#tab_diffusion_models) summarizes how the major generative models of this chapter combine a path, a target, and a sampler.

The models of this chapter: the target and path that train the network, and the sampler that produces data.

<a id="tab_diffusion_models" name="tab_diffusion_models"></a>

| model | target and path | sampler | where |
|:--|:--|:--|:--|
| denoising score model | the score $-\boldsymbol\epsilon/\sigma$, at one level | Langevin dynamics | [Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising) |
| noise-conditional score network | the score at each level of a ladder on the VE path, weighted by $\tilde\sigma^2$ | annealed Langevin dynamics | [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) |
| DDPM | $\boldsymbol\epsilon$ on the VP path | the ancestral chain or the probability-flow ODE | [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths), here |
| flow matching, rectified flow | $\boldsymbol\epsilon - \mathbf{x}\_0$ on the linear path | Euler steps on the probability-flow ODE | [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths), here |
| $\mathbf{v}$-prediction | $\mathbf{v}$ on the cosine path | either | [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths), [Section 17.6](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-design-space) |
| EDM | the clean point on the VE path, rescaled per noise level | a second-order solver of the probability-flow ODE | [Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers), [Section 17.6](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-design-space) |

In [Section 17.4](#sec_diffusion-images) we move from two dimensions to $28 \times 28$ images, where no exact oracle is available and every function evaluation requires a forward pass through a convolutional U-Net.

### Summary <a id="summary-3" name="summary-3"></a>

The marginal velocity $\mathbf{u}\_t(\mathbf{x}) = \mathbb{E}[\dot\alpha\_t \mathbf{x}\_0 + \dot\sigma\_t \boldsymbol\epsilon \mid \mathbf{x}\_t = \mathbf{x}]$ satisfies the continuity equation $\partial\_t p\_t + \nabla \cdot (p\_t \mathbf{u}\_t) = 0$ with the marginal density $p\_t$, so integrating the probability-flow ODE $d\mathbf{x}/dt = \mathbf{u}\_t(\mathbf{x})$ from $t = 1$ to $t = 0$ transports $\mathcal{N}(\mathbf{0}, \mathbf{I})$ onto $p\_0$ while preserving mode weights. Although a single Euler step from $t = 1$ to $t = 0$ collapses every starting point onto the data mean $\mathbb{E}[\mathbf{x}\_0]$, working in the rescaled coordinates $\bar{\mathbf{x}} = \mathbf{x}/\alpha\_t$ and $\bar\sigma = \sigma\_t/\alpha\_t$ puts every Gaussian path into the common ODE $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$, whose Euler step reads $\mathbf{x}\_s = \alpha\_s \hat{\mathbf{x}}\_0 + \sigma\_s \hat{\boldsymbol\epsilon}$. To first order in the step variance $\beta$, DDPM's stochastic ancestral step decomposes into this probability-flow Euler step plus a Langevin step on $p\_t$, corresponding to an Euler–Maruyama discretization of Anderson's reverse-time SDE.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_integration-coordinates" name="ex_integration-coordinates"></a>**One step in two coordinate systems.**
    1. On the linear path, show that the step $\mathbf{x}\_s = \alpha\_s \hat{\mathbf{x}}\_0 + \sigma\_s \hat{\boldsymbol\epsilon}$ equals the Euler step $\mathbf{x}\_t - (t - s)\\, \mathbf{u}\_t(\mathbf{x}\_t)$ in $t$.
    1. Let the data be the single point $\mathbf{x}\_0 = \mathbf{0}$, on any Gaussian path. Show that $\hat{\boldsymbol\epsilon} = \mathbf{x}/\sigma\_t$, that the exact trajectory through $\mathbf{x}\_t$ is $\mathbf{x}\_s = (\sigma\_s/\sigma\_t)\\, \mathbf{x}\_t$, and that the step of the first part follows it exactly for every $s \lt  t$.
    1. On the VP path the marginal velocity of these data is $\mathbf{u}\_t(\mathbf{x}) = (\dot\sigma\_t/\sigma\_t)\\, \mathbf{x}$, with $d\sigma\_t^2/dt = \beta(t)\\, \alpha\_t^2$ and $\beta(t) = 0.1 + 19.9\\, t$. Take one step from $t = 0.5$, where $\alpha\_t \approx 0.28$ and $\sigma\_t \approx 0.96$, to $s = 0.1$, where $\sigma\_s \approx 0.32$. By what factor does the Euler step in $t$ multiply $\mathbf{x}$, and by what factor should it? What does this suggest about the coordinates in which a sampler with few steps should work?
1. <a id="ex_gaussian-paths-ancestral-first-order" name="ex_gaussian-paths-ancestral-first-order"></a>**The ancestral step to first order, for Gaussian data.** ● Let the data be $\mathcal{N}(\mathbf{0}, v\_0 \mathbf{I})$, so that on the VP path $p\_t = \mathcal{N}(\mathbf{0}, v\_t \mathbf{I})$ with $v\_t = \alpha\_t^2 v\_0 + \sigma\_t^2$.
    1. Show that one ancestral step [Eq. 17.3.2](#eq_diffusion-ancestral-score) from $t$ to $s$ with the exact score and $\beta = 1 - \alpha\_t^2/\alpha\_s^2$ maps $p\_t$ to $\mathcal{N}\big(\mathbf{0}, (v\_s + \delta)\mathbf{I}\big)$ with $\delta = \beta^2 (1/v\_t - 1)/(1 - \beta)$.
    1. For which data is the step exact? Is the variance too large or too small for data narrower than the standard Gaussian, such as one component of the mixture, $v\_0 = 0.25$?
    1. How does the error accumulated over the chain change when the grid is refined to twice as many steps, each with about half the $\beta$?
1. <a id="ex_gaussian-paths-gaussian-reversal" name="ex_gaussian-paths-gaussian-reversal"></a>**Step size and Gaussian reversal.** ● The ancestral chain uses Gaussian transitions, which are justified for small steps. This problem measures how small. Write $\sigma\_{t|s}^2 = \sigma\_t^2 - (\alpha\_t/\alpha\_s)^2 \sigma\_s^2$ for the variance of the forward step from $s$ to $t \gt  s$.
    1. Show that the exact reversal is the mixture $q(\mathbf{x}\_s \mid \mathbf{x}\_t) = \mathbb{E}\_{\mathbf{x}\_0 \mid \mathbf{x}\_t}\big[q(\mathbf{x}\_s \mid \mathbf{x}\_t, \mathbf{x}\_0)\big]$ and that its covariance is $\tau^2 \mathbf{I} + c^2\\, \textrm{Cov}[\mathbf{x}\_0 \mid \mathbf{x}\_t]$, where $\tau^2 = \sigma\_{t|s}^2 \sigma\_s^2/\sigma\_t^2$ is the variance of $q(\mathbf{x}\_s \mid \mathbf{x}\_t, \mathbf{x}\_0)$ and $c = \alpha\_s \sigma\_{t|s}^2/\sigma\_t^2$ is the coefficient of $\mathbf{x}\_0$ in its mean.
    1. Let the data be $\pm 1$ with equal probability in one dimension, and let $x\_t = 0$. Show that the reversal is the equal mixture of $\mathcal{N}(\pm c, \tau^2)$, which is bimodal exactly when $\zeta^2 = c^2/\tau^2$ exceeds one, and that $\zeta^2 = \alpha\_s^2 \sigma\_{t|s}^2 / (\sigma\_t^2 \sigma\_s^2)$. How does $\zeta$ shrink as the step $t - s$ is refined?
    1. Evaluate $\zeta$ on the VP path from $t = 0.5$ to $s = 0.495$, $0.45$ and $0.3$, and for one step from $t = 0.3$ to $s = 0$. Which reversals are bimodal? What does a Gaussian transition with the optimal mean produce at $x\_t = 0$ in the last case, and what should it produce?
1. <a id="ex_gaussian-paths-commitment-time" name="ex_gaussian-paths-commitment-time"></a>[code] **Commitment time.** ● When along the path does a sample decide its mode? Biroli et al. (2024) measure this by cloning: start at a point of $p\_t$, run two copies of the reverse chain with independent noise, and record whether they end in the same mode.
    1. Draw $2{,}000$ clean points, noise them to $\mathbf{x}\_t$ on the VP path for $t = 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1$, and run two copies of `ancestral_sample(pred_eps, x_t, vp, steps, t_start=t)` from each with about $200\\, t$ steps. Plot the fraction $\varphi(t)$ of pairs whose ends have the same nearest mean. Which value does $\varphi$ approach as $t \to 1$, and why?
    1. Let $\Lambda$ be the largest eigenvalue of the covariance of the data. Biroli et al. define the speciation time by $\alpha\_t^2 \Lambda = 1$, where the signal along the top principal direction stops dominating the noise. Compute it for the mixture and compare it with your curve and with the annealing ladder of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths), whose coarse levels decided the mode weights. Exercise [Late decisions](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#ex_mdl-flow-matching-transport-late-decisions) of [Section 38.7](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#sec_mdl-flow-matching-transport) and Exercise [Mode merging](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#ex_mdl-fokker-planck-probability-flow-mode-merging) of [Section 38.5](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck-probability-flow) work out the same question for two modes in one dimension.
1. <a id="ex_gaussian-paths-same-ratio-same-flow" name="ex_gaussian-paths-same-ratio-same-flow"></a>**Same ratio, same flow.** ● Let two Gaussian paths have coefficients related by $\alpha^B\_t = c\_t\\, \alpha^A\_t$ and $\sigma^B\_t = c\_t\\, \sigma^A\_t$ for a smooth positive function $c\_t$, so that they have the same log-SNR at every time.
    1. Show that $p^B\_t(\mathbf{y}) = c\_t^{-d}\\, p^A\_t(\mathbf{y}/c\_t)$. Use the score–velocity identity of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths), $\mathbf{u}\_t(\mathbf{x}) = (\dot\alpha\_t/\alpha\_t)\\, \mathbf{x} - \big(\sigma\_t \dot\sigma\_t - \sigma\_t^2 \dot\alpha\_t/\alpha\_t\big) \nabla \log p\_t(\mathbf{x})$, to show that $\mathbf{u}^B\_t(\mathbf{y}) = (\dot c\_t / c\_t)\\, \mathbf{y} + c\_t\\, \mathbf{u}^A\_t(\mathbf{y}/c\_t)$. Conclude that the trajectories of the probability-flow ODE are related by $\mathbf{y}\_t = c\_t\\, \mathbf{x}\_t$.
    1. Let $\tau(t)$ be increasing. Show that the path $p\_{\tau(t)}$ is generated by the field $\dot\tau(t)\\, \mathbf{u}\_{\tau(t)}$, with the same trajectories as $\mathbf{u}$.
    1. Find the change of time $\tau(t)$ for which the cosine path $(\cos\frac{\pi\tau}{2}, \sin\frac{\pi\tau}{2})$ at time $\tau(t)$ has the log-SNR of the linear path at time $t$, and show that $c\_t = 1/\sqrt{(1 - t)^2 + t^2}$. Where along the path is the rescaling largest?
    1. What does the probability-flow ODE of the cosine path do to data distributed as $\mathcal{N}(\mathbf{0}, \mathbf{I})$, and why? What does that of the linear path do to the same data?

[Discussions](https://d2l.discourse.group/t/36889)

## Diffusion for Images <a id="sec_diffusion-images" name="sec_diffusion-images"></a>

The velocity regression, probability-flow ODE, and ancestral chain of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) and [Section 17.3](#sec_diffusion-integration) apply in any dimension $d$. Scaling from the plane ($d = 2$) to $28 \times 28$ Fashion-MNIST images ($d = 784$) introduces four practical components:

1. **Architecture:** A multi-resolution U-Net (Ronneberger et al., 2015; Ho, 2020) that combines a coarse $7 \times 7$ bottleneck for global image structure with full-resolution skip connections for fine spatial detail, conditioned on time and class embeddings in every residual block.
2. **Training recipe:** Exponential moving averaging (EMA) of the model parameters and random *label dropout* during training so a single network learns both conditional and unconditional velocity fields.
3. **Evaluation:** The Fréchet distance (FD) (Heusel et al., 2017) between real and generated feature distributions extracted by a domain classifier, calibrated against its finite-sample reference floor.
4. **Guidance:** *Classifier-free guidance* (CFG) (Dhariwal & Nichol, 2021; Ho & Salimans, 2022), which extrapolates along the difference between the conditional and unconditional predictions to trade sample diversity for class typicality.

We implement and measure all four components on Fashion-MNIST using a 1.2M-parameter U-Net trainable on a single GPU.

<a id="image-diffusion-diffusion-models-for-images" name="image-diffusion-diffusion-models-for-images"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="image-diffusion-diffusion-for-images-1" name="image-diffusion-diffusion-for-images-1"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

### The Denoising U-Net <a id="the-denoising-u-net" name="the-denoising-u-net"></a>

#### Skips, Resolutions and the Time Embedding <a id="skips-resolutions-and-the-time-embedding" name="skips-resolutions-and-the-time-embedding"></a>

The network of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths), `TimeMLP`, took a
point and a time and returned a point of the same size. An image network
keeps this contract: a noisy image $\mathbf{x}\_t$ and the time $t$ in, a
prediction of the same shape out, here the velocity. Convolutions suit
images, but a stack of $3 \times 3$ convolutions at full resolution makes
each output pixel depend on a small window of the input, while at high noise
the network must decide from the whole image whether a blurred blob is a
shoe or a bag.

The U-Net works at several resolutions. An encoder halves the resolution
twice, from $28 \times 28$ to $14 \times 14$ to $7 \times 7$, and doubles the
channels once, from 64 to 128, so that a $3 \times 3$ convolution at the
bottom sees most of the image; a decoder upsamples back to $28 \times 28$.
The bottleneck alone would lose fine detail, the edge of a sleeve or the
stripes on a sneaker, so the decoder at each resolution also receives the
encoder's features at that resolution, concatenated to its own. These *skip
connections* give the network its U shape (Figure: The U-Net of this section).
Ronneberger et al. designed it to segment structures in microscope images,
a task that asks for one label per pixel: an output of the size of the input
that depends both on the whole image and on the detail at each pixel. A
denoiser asks for the same.

![The U-Net of this section. Two down-sampling stages, a bottleneck at $7 \times 7$, and two up-sampling stages, with skip connections that concatenate encoder features to decoder features at the same resolution. The time and the class label are embedded, passed through a small MLP, and added inside every block.](img/mdl-diffusion-unet.svg)

<a id="fig_diffusion-unet" name="fig_diffusion-unet"></a>

One network denoises at every noise level, and the best prediction changes
with the level: near $t = 0$ the clean image is almost the input, at $t = 1$
it can only be guessed as an average over many images. The time therefore
enters every block. `d2l.time_embedding` of [Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising)
maps $t$ to sines and cosines at 64 frequencies, spaced geometrically from 1
to 64 radians per unit of time. This is the construction of the positional
encodings of [Section 10.4](16_chapter_attention-02-positional-information.md#sec_positional-information), with frequencies chosen
for times between 0 and 1 instead of positions up to thousands, so that
nearby noise levels get clearly different features. A two-layer MLP turns
them into one vector, and each block adds a learned projection of that
vector to its feature maps, one bias per channel.

Each block applies two $3 \times 3$ convolutions with group normalization,
adds a projection of the conditioning embedding between them, and keeps a
residual connection around both. Group normalization computes its statistics
over groups of channels within one image, so unlike batch normalization it
does not mix the statistics of images at different noise levels.

<a id="image-diffusion-skips-resolutions-and-the-time-embedding-1" name="image-diffusion-skips-resolutions-and-the-time-embedding-1"></a>

```python
class UNetBlock(nn.Module):  #@save
    """Two 3x3 convolutions with group norm, a residual, and an embedding."""
    def __init__(self, c_in, c_out, emb_dim=None):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb_dim, c_out) if emb_dim else None
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = (nn.Conv2d(c_in, c_out, 1) if c_in != c_out
                     else nn.Identity())

    def forward(self, x, emb=None):
        h = self.conv1(F.silu(self.norm1(x)))
        if self.emb is not None:
            h = h + self.emb(emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)
```

The U-Net goes down to $7 \times 7$ with two stride-2 convolutions and back
up by nearest-neighbor up-sampling to the size of each skip.

<a id="image-diffusion-skips-resolutions-and-the-time-embedding-2" name="image-diffusion-skips-resolutions-and-the-time-embedding-2"></a>

```python
class UNet(nn.Module):  #@save
    """A small U-Net on an image x (n, c, h, w), times t (n,) and labels y.

    y = num_classes is the null label. cond (n, emb_dim), if given, is added
    to the time features; the flow map of the few-step section passes the
    embedding of its step size there. time_freqs: see time_embedding."""
    def __init__(self, ch=64, num_classes=None, in_channels=1,
                 out_channels=1, emb_dim=128, time_freqs=(1.0, 64.0)):
        super().__init__()
        self.emb_dim, self.num_classes = emb_dim, num_classes
        self.time_freqs = time_freqs
        self.label_emb = (nn.Embedding(num_classes + 1, emb_dim)
                          if num_classes else None)
        self.emb_mlp = d2l.make_mlp([emb_dim] * 3, nn.SiLU())
        self.inc = nn.Conv2d(in_channels, ch, 3, padding=1)
        self.down1 = UNetBlock(ch, ch, emb_dim)                   # 28 x 28
        self.pool1 = nn.Conv2d(ch, ch, 3, stride=2, padding=1)    # 14 x 14
        self.down2 = UNetBlock(ch, 2 * ch, emb_dim)
        self.pool2 = nn.Conv2d(2 * ch, 2 * ch, 3, stride=2, padding=1)  # 7 x 7
        self.mid = UNetBlock(2 * ch, 2 * ch, emb_dim)
        self.up1 = UNetBlock(4 * ch, ch, emb_dim)                 # 14 x 14
        self.up0 = UNetBlock(2 * ch, ch, emb_dim)                 # 28 x 28
        self.outc = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(),
                                  nn.Conv2d(ch, out_channels, 3, padding=1))

    def forward(self, x, t, y=None, cond=None):
        emb = d2l.time_embedding(t, self.emb_dim, self.time_freqs)
        if y is not None:
            emb = emb + self.label_emb(y)
        if cond is not None:
            emb = emb + cond
        emb = self.emb_mlp(emb)
        up = lambda h, skip: torch.cat([F.interpolate(
            h, size=skip.shape[-2:], mode='nearest-exact'), skip], 1)
        h1 = self.down1(self.inc(x), emb)
        h2 = self.down2(self.pool1(h1), emb)
        h = self.mid(self.pool2(h2), emb)
        h = self.up1(up(h, h2), emb)  # skip connection
        h = self.up0(up(h, h1), emb)  # skip connection
        return self.outc(h)
```

Where does such a network keep its parameters, and where does it compute?
A $3 \times 3$ convolution has the same weights at any resolution but runs
once per pixel, so the same layer costs sixteen times as much at
$28 \times 28$ as at $7 \times 7$. We build the network with 64 channels
at full resolution and ten classes, and count both at each resolution.

<a id="image-diffusion-skips-resolutions-and-the-time-embedding-3" name="image-diffusion-skips-resolutions-and-the-time-embedding-3"></a>

```python
torch.manual_seed(0)
dev = d2l.try_gpu()
net = UNet(ch=64, num_classes=10).to(dev)
levels = {28: ['inc', 'down1', 'up0', 'outc'], 14: ['pool1', 'down2', 'up1'],
          7: ['pool2', 'mid']}  # the blocks whose output has each size
for side, names in levels.items():
    params = [p for n in names for p in getattr(net, n).parameters()]
    kernels = sum(p.numel() for p in params if p.dim() == 4)  # convolutions
    print(f'{side} x {side}: {sum(p.numel() for p in params):,} parameters, '
          f'{kernels * side ** 2 / 1e6:.0f}M multiply-adds per image')
print(f'total: {d2l.num_params(net):,} parameters')
```

The two lower levels hold four fifths of the parameters and cost two fifths
of the arithmetic; the full-resolution level holds a sixth of the parameters
and costs more than half. At $7 \times 7$ the bottleneck has 38% of the
weights for 8% of the multiply-adds. Depth at low resolution is cheap, which
is why a U-Net puts its widest layers at the bottom. One evaluation of the
network costs about a quarter of a billion multiply-adds, a number to keep
in mind when we count how many evaluations a sample takes.

This is a deliberately bare U-Net. Its 1.2 million parameters are a
thirtieth of the 35.7 million of the CIFAR-10 model of
Ho (2020). That model works at four resolutions with two
residual blocks at each and adds self-attention at $16 \times 16$ and
dropout; its released code also sets the last convolution of every block to
zero at initialization, so that each block starts as its skip path. We use
none of these, and the samples below are still recognizable garments. Since
2024, most new large image generators have replaced the U-Net by a
transformer on patches of a compressed image, conditioned on a text prompt
rather than a class ([Section 17.7](23_chapter_diffusion-models-04-latent-diffusion-and-transformers.md#sec_diffusion-latent)); the rest of this
section carries over unchanged.

#### Conditioning on a Class <a id="conditioning-on-a-class" name="conditioning-on-a-class"></a>

A class label is one more input, and the U-Net already has a place for such
inputs: the embedding that every block adds to its features. A table with
one learned vector per class supplies the label's vector, which is added to
the time features before the MLP. The table has one extra row, the *null
label* $\varnothing$ (index 10 here), which stands for "no class given".

During training we replace each label by the null label with probability
$0.1$, a step called *label dropout*. The one network then learns two
predictions: $\mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}\_t, t, c)$, the
velocity of the images of class $c$, and
$\mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}\_t, t, \varnothing)$, the
velocity of all of Fashion-MNIST, trained on one example in ten. Why teach
a network to ignore the label it is given? Guidance, at the end of this
section ([Classifier-Free Guidance](#subsec_diffusion-images-guided)), needs the prediction
without a label as a baseline for the one with it, and label dropout
supplies it in the same network at almost no cost.
Ho & Salimans (2022) found dropout rates of $0.1$ and $0.2$ to work
better than $0.5$: a baseline needs less data than the predictions it
serves.

A sampler integrates a field of $(\mathbf{x}, t)$ alone. `conditional` fixes
the labels $c$ of a batch and turns the network into the field
$(\mathbf{x}, t) \mapsto \mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}, t, c)$.

<a id="image-diffusion-conditioning-on-a-class" name="image-diffusion-conditioning-on-a-class"></a>

```python
def conditional(net, c):  #@save
    """The field (x, t) -> net(x, t, c) with the labels c fixed."""
    return lambda x, t: net(x, t, c)
```

### Training and Sampling <a id="training-and-sampling" name="training-and-sampling"></a>

#### The Loss and the Cost <a id="the-loss-and-the-cost" name="the-loss-and-the-cost"></a>

The loss is that of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) with images in
place of points. We draw a clean image $\mathbf{x}\_0$ in $[-1, 1]$ with its
label, a time $t$ uniform on $[0, 1]$ and noise $\boldsymbol{\epsilon}$,
and form $\mathbf{x}\_t = (1 - t)\\, \mathbf{x}\_0 + t\\, \boldsymbol{\epsilon}$
on the linear path. The network's output is regressed onto the conditional
velocity $\boldsymbol{\epsilon} - \mathbf{x}\_0$, with the squared error
averaged over the pixels. The only addition is label dropout, which
`batch_fn` applies to each batch of 128 images.

<a id="image-diffusion-one-trainer-1" name="image-diffusion-one-trainer-1"></a>

```python
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
path = d2l.GaussianPath.linear()

def batch_fn():
    i = torch.randint(0, len(X), (128,), device=X.device)
    drop = torch.rand(128, device=X.device) < 0.1   # label dropout
    return X[i], torch.where(drop, 10, y[i])        # 10 is the null label

def loss_fn(net, batch):
    x0, c = batch
    t, eps = torch.rand(len(x0), device=x0.device), torch.randn_like(x0)
    x_t = path.sample(x0, t, eps)
    return ((net(x_t, t, c) - path.target('velocity', x0, eps, t)) ** 2).mean()
```

`d2l.train_regression` of [Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising) runs Adam on
this loss and returns the trained network, a moving average of its weights
and the losses. We use a constant learning rate of $10^{-3}$ for 15,000
updates; Ho (2020) trained with $2 \cdot 10^{-4}$ for 800,000
updates, more than fifty times as many.

Training is the cheaper part of this section. It passes $15{,}000 \times 128
\approx 1.9$ million images forward and backward through the network. The
samples we draw below, some with a thousand steps each, take about 20 million
evaluations: three and a half times the arithmetic of training, counting a
backward pass as two forward ones. Drawing samples from a diffusion model can
cost more than teaching it to draw them, and much of the rest of this chapter
is about cutting that cost. On an RTX 4090 the section runs in less than an
hour; on a CPU it would take many hours. A reader without a GPU can score
1,000 samples instead of 5,000 and read the result against the reference
value at 1,000 images, which we compute below.

<a id="image-diffusion-one-trainer-2" name="image-diffusion-one-trainer-2"></a>

```python
num_steps = 15_000
net, ema, losses = d2l.train_regression(net, loss_fn, batch_fn, num_steps)
d2l.plot(torch.arange(100, num_steps + 1, 100),
         losses.reshape(-1, 100).mean(1).cpu(), 'update', 'loss', yscale='log')
```

The loss per pixel, averaged over blocks of 100 updates, falls from about
0.5 to about 0.2, most of the way within the first thousand updates. It
levels off well above zero because its floor is the conditional variance of
the velocity target ([Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths)): at large $t$
many clean images are consistent with one noisy image.

#### Samples and Predictions <a id="samples-and-predictions" name="samples-and-predictions"></a>

To sample, `d2l.make_pred` of [Section 17.3](#sec_diffusion-integration) turns a
field into a predictor of the clean image and the noise, and
`d2l.ode_sample` integrates the probability-flow ODE from $t = 1$ to $t = 0$,
here with 50 Euler steps. `generate` takes the field as an argument,
`conditional` by default; guidance will pass another. It draws $n$ images,
the $i$-th of class $i \bmod 10$, in chunks. Its initial noise comes from a
seed, 0 unless we say otherwise, so two calls with the same seed differ only
in what we change between them.

<a id="image-diffusion-one-trainer-3" name="image-diffusion-one-trainer-3"></a>

```python
euler50 = lambda pred, x: d2l.ode_sample(pred, x, path.sigma_bars(50))

def generate(model, field=conditional, sampler=euler50, n=5000, chunk=500,
             seed=0):
    """n samples of field(model, c) from the noise of a seed; the i-th
    requests class i % 10."""
    gen = torch.Generator(dev).manual_seed(seed)
    z = torch.randn(n, 1, 28, 28, device=dev, generator=gen)
    c = torch.arange(n, device=z.device) % 10
    out = [sampler(d2l.make_pred(field(model, c_k), path, 'velocity'), z_k)
           for z_k, c_k in zip(z.split(chunk), c.split(chunk))]
    return torch.cat(out).clamp(-1, 1)

names = d2l.FashionMNIST().text_labels(range(10))
d2l.show_gray(generate(ema, n=40), 4, 10, titles=names + [''] * 30);
```

Each column holds four samples of one class. Most are recognizable members
of the requested class, with varied shapes, prints and shades; some are
malformed, and shirts, pullovers and coats are hard to tell apart, as among
real images.

A sampler asks the network the same question at every level of noise: which
clean image lies behind this one? To see what it can still answer at each
level, the first row below noises one test image, an ankle boot, at six
times on the linear path. The second row shows the clean image
$\hat{\mathbf{x}}\_0 = \mathbf{x}\_t - t\\, \mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}\_t, t, c)$
that the network implies at each of them, given the label. We can predict
both ends of the second row. At $t = 0$ the input is the image. At $t = 1$
it is pure noise, and a network trained with squared error predicts the
posterior mean ([Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising)) given what is left, the
label: the average training image of the class. The first two printed rows
give the root-mean-square distance per pixel of each $\hat{\mathbf{x}}\_0$
from the image and from that average.

The third row turns to the sampler itself. It starts from fresh noise and
takes the 50 Euler steps of `euler50` toward an ankle boot, and at
$t = 1, 0.8, \ldots, 0.2$ it records the clean image that the network
implies along the way. The column $t = 0$ holds the finished sample, and the
last printed row gives the distance of each prediction from it.

<a id="image-diffusion-one-trainer-4" name="image-diffusion-one-trainer-4"></a>

```python
torch.manual_seed(0)
ts = torch.linspace(0, 1, 6, device=dev)
x0, c = X_test[:1].expand(6, -1, -1, -1), y_test[:1].expand(6)
x_t = path.sample(x0, ts, torch.randn_like(x0[:1]).expand_as(x0))
with torch.no_grad():
    x0_hat = path.x0_eps('velocity', ema(x_t, ts, c), x_t, ts)[0]
rms = lambda a, b: ((a - b) ** 2).mean((1, 2, 3)).sqrt().tolist()
for name, ref in (('image', x0), ('class mean', X[y == c[0]].mean(0))):
    print(f'RMS from the {name}:', ' '.join(f'{e:.2f}' for e in rms(x0_hat, ref)))
x, grid, traj = torch.randn_like(x0[:1]), torch.linspace(1, 0, 51), []
with torch.no_grad():  # one sample of the class: 50 Euler steps from noise
    for i in range(50):
        t = grid[i].item()
        u = ema(x, torch.full((1,), t, device=dev), c[:1])
        if i % 10 == 0:                        # t = 1.0, 0.8, ..., 0.2
            traj.append(x - t * u)             # its predicted clean image
        x = x + (grid[i + 1].item() - t) * u
traj = torch.cat([x] + traj[::-1])             # from t = 0 (the sample) to 1
print('RMS from the sample:', ' '.join(f'{e:.2f}' for e in rms(traj, x)))
d2l.show_gray(torch.cat([x_t, x0_hat, traj]), 3, 6,
              titles=[f't = {t:.1f}' for t in ts.tolist()] + [''] * 12);
```

Both ends come out as predicted: at $t = 1$ the prediction lies within 0.07
of the average ankle boot and more than 0.4 from the image. In between, the
network sees better than our eyes. At $t = 0.6$ the boot is hard to find in
the noise, yet the prediction still has its outline and lies less than 0.2
from this boot against more than 0.4 from the average one. Detail
disappears first and the outline last.

A sampler visits the levels in the opposite order, and the third row shows
what that order does. At $t = 1$ the prediction is the blurred average boot,
0.3 to 0.4 away from the sample it will become. By $t = 0.6$ it lies within
0.12 to 0.14 of that sample and already has its final outline, while the
image it is computed from is still six parts noise to four parts boot. The
remaining steps sharpen the edges and add shading and texture. A sample
settles its shape early and its surface late; Exercise
[Guidance in a limited interval](#ex_image-diffusion-guidance-interval) puts this to use.

#### The Moving Average <a id="the-moving-average" name="the-moving-average"></a>

We sampled from `ema`, a moving average of the weights, not from the weights
of the last update. With a constant learning rate the iterates of Adam do
not settle: each update carries the noise of its minibatch, so the iterates
wander in a cloud around a good region, and an average of recent iterates
lies nearer its center (Polyak & Juditsky, 1992). `d2l.EMA` of
[Section 16.5](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_dcgan) keeps an exponential moving average. After every update
it moves the average a small step toward the current weights,

$$\bar{\boldsymbol{\theta}} \leftarrow \bar{\boldsymbol{\theta}} + \big(1 - 2^{-1/n\_{1/2}}\big)\\, (\boldsymbol{\theta} - \bar{\boldsymbol{\theta}}),$$

so that the weights of $n\_{1/2}$ updates ago count half as much as the
current ones; $n\_{1/2}$ is the *half-life*. We use $n\_{1/2} = 1000$, which
closes 0.07% of the gap at each update. Papers and libraries specify the
*decay* $2^{-1/n\_{1/2}}$ instead, here 0.9993, so it helps to translate.

The half-life has to suit the run. Too short, and the average keeps the
noise of the last steps; too long, and it reaches back to early weights
still far from the good region. Ho (2020) use a decay of
0.9999, a half-life of about 7,000 updates in a run of 800,000. How much the
average helps is the first thing we measure once we have a measure.

### Measuring Sample Quality <a id="measuring-sample-quality" name="measuring-sample-quality"></a>

#### Fréchet Distance in Learned Features <a id="frechet-distance-in-learned-features" name="frechet-distance-in-learned-features"></a>

A grid of forty samples shows whether samples look plausible. It cannot tell
whether 5,000 of them have the right variety, whether there are too many
bags and too few sandals, or which of two models that both look fine is
better. For that we need a number that compares the distribution of the
samples with that of real images.

Pixels are the wrong space for such a comparison: shifting a sneaker by two
pixels moves the image far in Euclidean distance without changing what it
shows. We therefore compare images in the feature space of a classifier,
where images of similar content lie close together. The *Fréchet distance*
(FD) of Heusel et al. (2017) fits Gaussians
$\mathcal{N}(\boldsymbol{\mu}\_p, \boldsymbol{\Sigma}\_p)$ and
$\mathcal{N}(\boldsymbol{\mu}\_q, \boldsymbol{\Sigma}\_q)$ to the features of
real and generated images and reports the squared Wasserstein-2 distance
between them, given in [Section 16.5](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_dcgan):

$$\mathrm{FD} = \\|\boldsymbol{\mu}\_p - \boldsymbol{\mu}\_q\\|^2 + \mathrm{tr}\Big(\boldsymbol{\Sigma}\_p + \boldsymbol{\Sigma}\_q - 2\big(\boldsymbol{\Sigma}\_p^{1/2} \boldsymbol{\Sigma}\_q \boldsymbol{\Sigma}\_p^{1/2}\big)^{1/2}\Big).$$

<p align="right">(17.4.1)</p>

<a id="eq_diffusion-fd" name="eq_diffusion-fd"></a>

The first term grows when the average sample differs from the average real
image, for example when one class is generated too often; the second when
the spread differs, for example when all generated coats look alike. Both
vanish only if the two Gaussians coincide.

Published scores, called FID, use the features of an Inception network
trained on ImageNet. As in [Section 16.5](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_dcgan), we train our own instead:
`d2l.FeatureCNN` ([Feature Networks for Image Scores](37_chapter_appendix-tools-for-deep-learning.md#subsec_utils_feature_cnn)), a small convolutional
classifier with 128 features, trained on Fashion-MNIST for 15 epochs with
the gray channel repeated three times. Because the feature network is our
own, we call the score FD and never compare it with published values.
`fashion_feature_cnn` trains it, and `fd_features` computes the features of
images, 1,000 at a time; the network's head assigns each image a class.

<a id="image-diffusion-fr-chet-distance-in-learned-features-1" name="image-diffusion-fr-chet-distance-in-learned-features-1"></a>

```python
def fashion_feature_cnn(X, y):  #@save
    """The feature network that judges Fashion-MNIST samples in this chapter."""
    cnn = d2l.FeatureCNN(resolution=28).to(X.device)
    d2l.train_feature_cnn(cnn, X.expand(-1, 3, -1, -1), y)
    return cnn

def fd_features(cnn, imgs):  #@save
    """Features of gray images (n, 1, 28, 28) in [-1, 1], on the CPU."""
    rgb = lambda x: x.clamp(-1, 1).expand(-1, 3, -1, -1)
    return d2l.batched(lambda x: cnn.features(rgb(x)), imgs).cpu()

cnn = fashion_feature_cnn(X, y)
f_test = fd_features(cnn, X_test)
c_test = cnn.head(f_test.to(dev)).argmax(1)
print(f'test accuracy {(c_test == y_test).float().mean():.3f}')
```

The feature network classifies about 93% of the test images correctly, so
its features separate the classes. `fd_and_agreement` computes the FD of a
set of samples against reference features, together with their *class
agreement*, the fraction of samples that the feature network assigns to the
requested class. We score 5,000 samples against the first 5,000 test
images.

<a id="image-diffusion-fr-chet-distance-in-learned-features-2" name="image-diffusion-fr-chet-distance-in-learned-features-2"></a>

```python
def fd_and_agreement(cnn, imgs, f_ref):
    """FD to the reference features, and the fraction of samples that the
    feature network assigns to the requested class i % 10."""
    f = fd_features(cnn, imgs)
    cls = cnn.head(f.to(imgs.device)).argmax(1)
    agree = (cls == torch.arange(len(imgs), device=cls.device) % 10)
    return d2l.fid_score(f, f_ref), agree.float().mean().item()

fd_ema, agree_ema = fd_and_agreement(cnn, generate(ema), f_test[:5000])
print(f'5,000 samples: FD {fd_ema:.2f}, class agreement {agree_ema:.3f}')
```

The samples score an FD of about 0.8, and the feature network assigns
nearly 90% of them to the class they asked for. Is an FD of 0.8 good? The
number depends on the feature network and on the number of images, and by
itself it says nothing; the next subsection supplies a scale.

#### A Reference Value for the Fréchet Distance <a id="subsec_diffusion-fd-reference" name="subsec_diffusion-fd-reference"></a>

Two sets of real images also have a positive FD. Their sample means and
covariances differ by chance, and the plug-in estimate of
[Eq. 17.4.1](#eq_diffusion-fd) is biased upward, mostly in the trace term, by an
amount roughly proportional to $1/n$ for $n$ images per set. To see how
large this is, we score five disjoint sets of real training images against
the first $n$ test images, the reference set of the samples, at
$n = 1{,}000$ and at $n = 5{,}000$. We call the result the *reference value*
of the FD at that size. If the bias goes as $1/n$, the value at 5,000 images
should be about a fifth of that at 1,000. Next to it we print the kernel
inception distance (KID) of Binkowski et al. (2018),
an unbiased estimate of the squared maximum mean discrepancy with a cubic
kernel on the same features ([Section 16.5](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_dcgan)), whose expected value for
two sets of real images is zero at every $n$.

<a id="image-diffusion-reading-the-number-1" name="image-diffusion-reading-the-number-1"></a>

```python
f_real = fd_features(cnn, X[:25_000])  # five disjoint sets of 5,000
for n in (1000, 5000):
    sets = [f_real[i * n:(i + 1) * n] for i in range(5)]
    fd = np.array([float(d2l.fid_score(f, f_test[:n])) for f in sets])
    kid = np.array([float(d2l.kid_score(f, f_test[:n])) for f in sets])
    print(f'{n:,} real images, five sets: FD {fd.mean():.2f} '
          f'({fd.min():.2f} to {fd.max():.2f}), KID {kid.mean():.4f} '
          f'({kid.min():.4f} to {kid.max():.4f})')
```

The prediction holds: the reference value is a little under 0.9 at 1,000
images and about 0.17 at 5,000, five times smaller. KID has no such bias,
but it is noisy: at 1,000 images its five values spread over a few
hundredths on both sides of zero, so that one value alone says little, and
at 5,000 over a few thousandths. Papers report the FD, so this chapter does
too, and corrects for its bias by comparison rather than by formula.

The rest of the chapter compares FDs only at the same number of images and
with the same feature network. It treats two FDs of 5,000 images that differ
by less than about 0.05, the spread of the five real sets, as equal; at
1,000 images that spread is 0.15 to 0.2. Later sections print the reference
value beside their scores as the *floor*, the score that a perfect generator
would reach on average.

Our samples, at about 0.8, lie about five times above the reference value
at 5,000 images; the gap is the error of our model. Yet two sets of 1,000
real images score about as much against each other. A Fréchet distance
without its number of images is meaningless.

With a scale in hand we can ask how much the moving average helps, and
whether a thousand-step sampler beats fifty Euler steps. The thousand-step
sampler is the ancestral chain of [Section 17.3](#sec_diffusion-integration), run
on the variance-preserving path of Ho (2020). Our network
was trained on the linear path, but that does not matter: `make_pred` finds
the time on the network's own path with the same signal-to-noise ratio and
rescales, so any trained network serves any path. The comparison is paired:
all three samplers start from the same initial noise, so differences between
noise draws do not enter it, and we repeat it for three draws.

<a id="image-diffusion-reading-the-number-2" name="image-diffusion-reading-the-number-2"></a>

```python
vp = d2l.GaussianPath.vp()
ancestral1000 = lambda pred, x: d2l.ancestral_sample(pred, x, vp, 1000)
```

Across three shared initial-noise seeds, we now generate 5,000 images from the
EMA weights with `euler50`, the raw final weights `net` with `euler50`, and the
EMA weights with `ancestral1000`, comparing their Fréchet distances against
`f_test[:5000]`:

<a id="image-diffusion-reading-the-number-3" name="image-diffusion-reading-the-number-3"></a>

```python
for seed in range(3):  # three draws of the initial noise
    fd = [fd_and_agreement(cnn, generate(model, sampler=sampler, seed=seed),
                           f_test[:5000])[0]
          for model, sampler in ((ema, euler50), (net, euler50),
                                 (ema, ancestral1000))]
    print(f'noise {seed}: Euler 50 average {fd[0]:.2f}, last weights '
          f'{fd[1]:.2f} ({fd[1] - fd[0]:+.2f}); chain with 1,000 steps '
          f'{fd[2]:.2f} ({fd[2] - fd[0]:+.2f})')
```

On this network the weights of the last update are worse than their average in
every draw, by 0.4 to 0.6, while the FD of the average moves by only a few
hundredths between draws. How much worse depends on where the last update
happened to land in its cloud, and another training run would land elsewhere.
An average over the last few thousand updates depends much less on such luck,
which is the reason to sample from it. The thousand-step chain scores 0.1 to
0.2 lower than fifty Euler steps, again in every draw. It changes the path,
the sampler and the number of steps at once, so it measures the combination,
not any one of the three. That is a modest gain for twenty times the
evaluations, and from here on we measure with fifty Euler steps.

### Guidance <a id="guidance" name="guidance"></a>

#### Bayes' Rule on Scores <a id="bayes-rule-on-scores" name="bayes-rule-on-scores"></a>

Our conditional samples already belong to their classes nearly 90% of the
time. Some do not: shirts, pullovers and coats were hard to tell apart. The
slider of the introduction asks for more, a sampler that follows the label
more closely than the trained network does. To see where such a sampler could
come from, let us look at what a label does to a score. Bayes' rule at time
$t$ reads $p\_t(\mathbf{x} \mid c) = p\_t(\mathbf{x})\\, p\_t(c \mid \mathbf{x})
/ p(c)$, where $p\_t(c \mid \mathbf{x})$ is the probability that a noisy image
$\mathbf{x}$ at time $t$ came from a clean image of class $c$, and $p(c)$
drops out of the gradient of the logarithm:

$$\nabla\_{\mathbf{x}} \log p\_t(\mathbf{x} \mid c) = \nabla\_{\mathbf{x}} \log p\_t(\mathbf{x}) + \nabla\_{\mathbf{x}} \log p\_t(c \mid \mathbf{x}).$$

<p align="right">(17.4.2)</p>

<a id="eq_diffusion-bayes-score" name="eq_diffusion-bayes-score"></a>

The score of the class is the score of all the data plus the gradient of a
classifier's log-probability. *Classifier guidance*
(Dhariwal & Nichol, 2021) supplies the second term with a separate
classifier $p\_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t)$ and multiplies it
by a *guidance scale* $\gamma$:

$$\tilde{\mathbf{s}}(\mathbf{x}, t) = \nabla\_{\mathbf{x}} \log p\_t(\mathbf{x}) + \gamma\\, \nabla\_{\mathbf{x}} \log p\_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t).$$

<p align="right">(17.4.3)</p>

<a id="eq_diffusion-classifier-guidance" name="eq_diffusion-classifier-guidance"></a>

With $\gamma = 1$ this is Bayes' rule; Dhariwal & Nichol (2021) found
that samples matched their classes much better with $\gamma \gt  1$. The
classifier must be trained on noisy images, since the sampler evaluates its
gradient at $\mathbf{x}\_t$, where a classifier of clean images gives
meaningless gradients. The appendix treats the rule on a one-dimensional
mixture ([Deterministic Sampling and Guidance](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-ddim-guidance)); Exercise
[A clean classifier as guide](#ex_image-diffusion-clean-classifier-guide) runs it on our images.

#### Classifier-Free Guidance <a id="subsec_diffusion-images-guided" name="subsec_diffusion-images-guided"></a>

Classifier guidance needs a second network trained on noisy images, with
its own errors. Ho & Salimans (2022) read
[Eq. 17.4.2](#eq_diffusion-bayes-score) from right to left instead:

$$\nabla\_{\mathbf{x}} \log p\_t(c \mid \mathbf{x}) = \nabla\_{\mathbf{x}} \log p\_t(\mathbf{x} \mid c) - \nabla\_{\mathbf{x}} \log p\_t(\mathbf{x}).$$

The classifier's gradient is the difference between the conditional and the
unconditional score, and a network trained with label dropout provides both.
Substituting its two scores $\mathbf{s}\_c$ and $\mathbf{s}\_\varnothing$ into
[Eq. 17.4.3](#eq_diffusion-classifier-guidance) gives the guided score
$\tilde{\mathbf{s}} = \mathbf{s}\_\varnothing + \gamma(\mathbf{s}\_c -
\mathbf{s}\_\varnothing)$: classifier guidance with the classifier implicit
in the network.

Our network predicts velocities, not scores, but at a fixed point
$(\mathbf{x}, t)$ the velocity is an affine function of the score. On the
linear path the dictionary of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) gives

$$\mathbf{u}\_t(\mathbf{x}) = -\frac{\mathbf{x} + t\\, \nabla\_{\mathbf{x}} \log p\_t(\mathbf{x})}{1 - t}.$$

The term $-\mathbf{x}/(1-t)$ does not depend on the label, and the weights
$1 - \gamma$ and $\gamma$ sum to one, so it passes through the combination
unchanged, and the guided velocity is the same combination of the two
velocities:

$$\tilde{\mathbf{u}}(\mathbf{x}, t) = \mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing) + \gamma \big(\mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}, t, c) - \mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)\big).$$

<p align="right">(17.4.4)</p>

<a id="eq_diffusion-cfg" name="eq_diffusion-cfg"></a>

`cfg` computes this rule. It evaluates the network on one doubled batch,
the images once with their labels and once with the null label, so a guided
sample costs two evaluations per step. At $\gamma = 1$ the rule reduces to
the conditional field, and `cfg` returns `conditional(net, c)` without the
second half of the batch.

<a id="image-diffusion-classifier-free-guidance" name="image-diffusion-classifier-free-guidance"></a>

```python
def cfg(net, c, gamma):  #@save
    """Classifier-free guidance: (x, t) -> u + gamma (u_c - u), u unlabeled.

    gamma is a Python number; at gamma = 1 this is conditional(net, c)."""
    if gamma == 1:
        return d2l.conditional(net, c)
    null = torch.full_like(c, net.num_classes)
    def guided(x, t):  # one doubled batch: labeled, then unlabeled
        out_c, out = net(torch.cat([x, x]), torch.cat([t, t]),
                         torch.cat([c, null])).chunk(2)
        return out + gamma * (out_c - out)
    return guided
```

The affine argument holds for every target of the dictionary (Exercise
[Equivalent guidance rules](#ex_image-diffusion-equivalent-guidance)). Ho & Salimans (2022)
write the rule as $(1 + w)\\, \mathbf{u}\_c - w\\, \mathbf{u}\_\varnothing$, so
their $w$ is our $\gamma - 1$. Figure: Classifier-free guidance on the three-mode mixture at one noise level draws the
rule on the running example: for $\gamma \gt  1$ the guided prediction lies on
the line through the unconditional and the conditional one, beyond the
conditional one.

![Classifier-free guidance on the three-mode mixture at one noise level. From a noisy point $\mathbf{x}\_t$, arrows point to the posterior mean $\hat{\mathbf{x}}\_0^{\varnothing}$ of all the data, to the posterior mean $\hat{\mathbf{x}}\_0^{c}$ given the top mode, and to the guided prediction $\hat{\mathbf{x}}\_0^{\varnothing} + \gamma(\hat{\mathbf{x}}\_0^{c} - \hat{\mathbf{x}}\_0^{\varnothing})$ at $\gamma = 2$, beyond $\hat{\mathbf{x}}\_0^{c}$. Contours show the noised density and the noised density of the top mode.](img/mdl-diffusion-guidance.svg)

<a id="fig_diffusion-guidance" name="fig_diffusion-guidance"></a>

To see what $\gamma$ does to the samples, we generate 5,000 samples at each
of seven scales from the same noise. The FD measures how well they cover the
distribution of real images, the class agreement how well they follow their
labels.

<a id="image-diffusion-classifier-free-guidance-1" name="image-diffusion-classifier-free-guidance-1"></a>

```python
guided = lambda gamma: lambda net, c: cfg(net, c, gamma)
samples = {gamma: generate(ema, guided(gamma))
           for gamma in (0.0, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)}
for gamma, imgs in samples.items():
    fd, agree = fd_and_agreement(cnn, imgs, f_test[:5000])
    print(f'gamma {gamma:.2f}: FD {fd:5.2f}, class agreement {agree:.3f}')
```

Without class conditioning ($\gamma = 0$), the class agreement is $10\\%$ (chance) and the FD rises to $2.7$–$2.8$, more than three times the conditional FD at $\gamma = 1$ ($\approx 0.8$, with nearly $90\\%$ class agreement). To separate how much of the $\gamma = 0$ FD increase comes from skewed class proportions versus degraded image quality within each class, the next cell compares the mean term $\\|\boldsymbol{\mu}\_p - \boldsymbol{\mu}\_q\\|^2$ of [Eq. 17.4.1](#eq_diffusion-fd), inspects the generated class histogram, and computes the FD of 5,000 real training images resampled to match the $\gamma = 0$ class proportions.

<a id="image-diffusion-classifier-free-guidance-3" name="image-diffusion-classifier-free-guidance-3"></a>

```python
for gamma in (0.0, 1.0):
    f = fd_features(cnn, samples[gamma])
    mean_term = ((f.mean(0) - f_test[:5000].mean(0)) ** 2).sum()
    print(f'gamma {gamma:.1f}: mean term {mean_term:.2f} of FD '
          f'{d2l.fid_score(f, f_test[:5000]):.2f}')
share = lambda cls: torch.bincount(cls, minlength=10) / len(cls)
cls = cnn.head(fd_features(cnn, samples[0.0]).to(dev)).argmax(1)
for name, s_test, s_0 in zip(names, share(c_test), share(cls)):
    print(f'{name:>11}: test images {s_test:.3f}, gamma 0 {s_0:.3f}')
# real training images, 5,000 in the class mix of the gamma = 0 samples
counts, y_real = torch.bincount(cls, minlength=10).tolist(), y[:25_000].cpu()
mixed = torch.cat([torch.nonzero(y_real == k)[:n, 0]
                   for k, n in enumerate(counts)])
for name, f in (('uniform', f_real[:5000]), ('gamma 0', f_real[mixed])):
    mean_term = ((f.mean(0) - f_test[:5000].mean(0)) ** 2).sum()
    print(f'real images, {name} class mix: mean term {mean_term:.2f} of FD '
          f'{d2l.fid_score(f, f_test[:5000]):.2f}')
```

Although the unconditional sampler overproduces pullovers ($13\\%$–$14\\%$) and underproduces sandals ($6\\%$–$7\\%$), imposing this same class skew on real images raises the FD by only $0.2$–$0.3$ (from $0.19$ to $0.4$–$0.5$), accounting for less than a sixth of the $1.9$ FD gap between $\gamma = 1$ and $\gamma = 0$. The remaining gap arises because the unconditional field $\mathbf{u}\_{\boldsymbol\theta}(\mathbf{x}\_t, t, \varnothing)$, trained on only $10\\%$ of the minibatches across all ten classes simultaneously, produces more malformed or ambiguous garments. Because [Eq. 17.4.4](#eq_diffusion-cfg) can be written as $\mathbf{u}\_c + (\gamma - 1)(\mathbf{u}\_c - \mathbf{u}\_\varnothing)$, any error in the unconditional baseline $\mathbf{u}\_\varnothing$ enters guided samples with weight $1 - \gamma$.

Increasing $\gamma$ beyond $1$ illustrates the diversity–typicality trade-off. Mild guidance ($\gamma = 1.25$) raises class agreement by about five percentage points (to $93\\%$–$94\\%$) without increasing the FD beyond run-to-run noise. For $\gamma \ge 1.5$, class agreement climbs past $96\\%$ (exceeding $99\\%$ at $\gamma = 3$ and $4$, higher than the classifier's accuracy on real test images), while the FD rises steadily to $5.5$–$6$ as within-class diversity collapses onto high-contrast canonical prototypes:

<a id="image-diffusion-classifier-free-guidance-2" name="image-diffusion-classifier-free-guidance-2"></a>

```python
for gamma in (0.0, 4.0):
    d2l.show_gray(generate(ema, guided(gamma), n=40), 4, 10,
                  titles=names + [''] * 30)
```

In practice, text-to-image systems use strong guidance scales because a human user evaluates individual images for prompt adherence and visual clarity rather than evaluating the covariance of a 5,000-sample batch.

#### The Distribution a Guided Sampler Follows <a id="the-distribution-a-guided-sampler-follows" name="the-distribution-a-guided-sampler-follows"></a>

At $\gamma = 1$ the sampler draws from the class and at $\gamma = 0$ from
all images; at any other scale the rule of [Eq. 17.4.4](#eq_diffusion-cfg) was
never derived from a distribution. Let us look for one anyway. The guided
score $\nabla \log p\_t(\mathbf{x}) + \gamma\\, \nabla \log p\_t(c \mid \mathbf{x})$
is the gradient of the logarithm of the *tilted* density

$$\tilde{p}\_t(\mathbf{x}) \propto p\_t(\mathbf{x})\\, p\_t(c \mid \mathbf{x})^{\gamma} \propto p\_t(\mathbf{x})^{1 - \gamma}\\, p\_t(\mathbf{x} \mid c)^{\gamma}.$$

For $\gamma \gt  1$ the classifier's probability is raised to a power, which
shifts mass toward the images about which the classifier is most certain;
equivalently, part of the unconditional density is divided out, which pushes
samples away from regions that the class shares with the others.

How large is this effect? The smallest case answers it in closed form. Let
the images of class $c$ be distributed as
$\mathcal{N}(\boldsymbol{\mu}\_c, s^2\mathbf{I})$, and caricature all images
together by one broader Gaussian $\mathcal{N}(\mathbf{0}, S^2\mathbf{I})$,
$S^2 \gt  s^2$. This is the boldest assumption of the section, since a mixture
of ten classes is no Gaussian; it is also the one that makes every answer
exact. The logarithm of a Gaussian is a quadratic, so the tilt of the
clean images, $\gamma \log p(\mathbf{x} \mid c) + (1 - \gamma) \log
p(\mathbf{x})$ up to a constant, is again the logarithm of a Gaussian.
Collecting its quadratic and linear terms gives the inverse variance $1/v$
and the mean,

$$\frac{1}{v} = \frac{\gamma}{s^2} - \frac{\gamma - 1}{S^2}, \qquad \textrm{mean} = \frac{\gamma v}{s^2}\\, \boldsymbol{\mu}\_c.$$

The class's inverse variance is counted $\gamma$ times and that of all images
subtracted $\gamma - 1$ times. For $\gamma \gt  1$ the result exceeds $1/s^2$ by
$(\gamma - 1)(1/s^2 - 1/S^2) \gt  0$, and the factor in front of
$\boldsymbol{\mu}\_c$ exceeds one: guidance narrows the class and pushes it
away from the mean of all images. In one dimension, with $\mu\_c = 1$,
$s = 0.5$ and $S^2 = 2$, the scale $\gamma = 4$ shrinks the standard
deviation of the class from 0.5 to 0.26 and moves its mean from 1 to 1.10.
This is the trade of variety for typicality, in a formula.

Does the guided sampler at least end at this narrower Gaussian? No, and the
difference is large. In one dimension the guided velocity of this example
is affine in $x$ at every $t$, so the probability-flow ODE carries a
Gaussian to a Gaussian, and its mean and variance can be integrated exactly.
It turns out that the sampler overshoots the tilt itself: started from pure
noise at $\gamma = 4$, it ends with mean 1.23 and standard deviation 0.02,
a class shrunk more than twentyfold, to less than a tenth of the width of
the tilted Gaussian.

The tilt at $t = 0$ is not the distribution the sampler follows, because the
tilted densities at $t \gt  0$ are not the noised versions of it, nor of any
other clean distribution. A density obtained by adding Gaussian noise of
variance $\sigma\_t^2$ cannot curve more sharply than the noise itself: no
eigenvalue of $-\nabla^2 \log p\_t$ exceeds $1/\sigma\_t^2$
([Denoising Score Matching](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-denoising-score-matching) has the proof). On the linear
path $\sigma\_t = t$, and the two Gaussians stay Gaussian, with variances
$(1 - t)^2 s^2 + t^2$ and $(1 - t)^2 S^2 + t^2$. The same calculation as at
$t = 0$ shows that the tilt breaks the bound near $t = 1$ whenever
$\gamma \gt  S^2/(S^2 - s^2)$, which is $8/7$ in our example. At
$\gamma = 1.5$ it does so for every $t$ above 0.47, and at $\gamma = 4$ for
every $t$ above 0.24 (Exercise [Guidance on Gaussian classes](#ex_image-diffusion-gaussian-guidance)).
Over much of its path the guided sampler follows fields that pull harder
than any noised distribution can, and their pull compounds from step to
step. The appendix finds the same for two classes in one dimension
([Deterministic Sampling and Guidance](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-ddim-guidance)).

Since the trouble lies at high noise,
Kynkaanniemi et al. (2024) switch guidance off there and
guide only in a middle range of noise levels, which keeps most of the gain
in agreement at a smaller loss of variety; Exercise
[Guidance in a limited interval](#ex_image-diffusion-guidance-interval) tries it on our model.
Karras et al. (2024) change the base instead:
they replace the unconditional prediction by a smaller or less trained
version of the conditional model, whose errors resemble those of the model
being guided, so that extrapolating away from it removes errors rather than
variety.

All of this is expensive. Each guided sample above cost a hundred network
evaluations, fifty steps of a doubled batch, and the thousand-step chain did
only a little better than fifty steps. How few evaluations are enough is
the question of [Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers).

### Summary <a id="summary-4" name="summary-4"></a>

A denoising U-Net pairs low-resolution bottleneck layers, which capture global context with most of the parameters and a fraction of the arithmetic, with full-resolution skip connections that preserve sharp spatial edges, injecting time and class embeddings into every residual block. Sampling from an exponential moving average (EMA) of the weights substantially reduces the Fréchet distance compared with using the final Adam iterate, while the Fréchet distance itself carries a positive $O(1/n)$ finite-sample bias and must always be read against the reference floor between disjoint real sets of the same size $n$. Finally, random label dropout trains conditional and unconditional fields inside a single network so that classifier-free guidance $\tilde{\mathbf{u}} = \mathbf{u}\_\varnothing + \gamma(\mathbf{u}\_c - \mathbf{u}\_\varnothing)$ can steer generation: mild scales ($\gamma \approx 1.25$) raise class agreement without hurting FD, whereas larger scales ($\gamma \gt  1.5$) trade sample diversity for typicality because high-noise tilted scores contract variance more sharply than any Gaussian-convolved density.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_image-diffusion-equivalent-guidance" name="ex_image-diffusion-equivalent-guidance"></a>**Equivalent guidance rules.** Suppose that the network's two velocities
   are exact, so that, by the dictionary of
   [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths), they are affine functions of the
   scores $\nabla \log p\_t(\mathbf{x} \mid c)$ and
   $\nabla \log p\_t(\mathbf{x})$, and that the classifier is the exact class
   posterior $p\_t(c \mid \mathbf{x})$ of the noisy images.
    1. Show that classifier guidance
       [Eq. 17.4.3](#eq_diffusion-classifier-guidance) at scale $\gamma$ and
       classifier-free guidance [Eq. 17.4.4](#eq_diffusion-cfg) at the same
       $\gamma$ produce the same guided velocity.
    1. Every target of the dictionary (the noise, the clean image, the score,
       $\mathbf{v}$ and the velocity) is, at a fixed $(\mathbf{x}, t)$, an
       affine function $a(\mathbf{x}, t) + b(t)\\, \hat{\mathbf{x}}\_0$ of the
       posterior mean $\hat{\mathbf{x}}\_0$. Show that applying the rule to
       any one target and converting gives the same guided prediction as
       applying it to any other. Which property of the weights $1 - \gamma$
       and $\gamma$ does the argument use?
    1. Would the rule still be the same for every target if a network
       predicted $\hat{\mathbf{x}}\_0$ clipped to $[-1, 1]$?
1. <a id="ex_image-diffusion-clean-classifier-guide" name="ex_image-diffusion-clean-classifier-guide"></a>[code] **A clean classifier as guide.** ● Classifier guidance needs a
   classifier of noisy images, but one can also steer with a classifier of
   clean images applied to the network's estimate of the clean image.
    1. Report the accuracy of the feature network `cnn` on test images noised
       to $\mathbf{x}\_t$ at $t \in \\{0.25, 0.5, 0.75\\}$ of the linear path.
       How do these accuracies explain why the text asks for a classifier
       trained on noisy images?
    1. Use the posterior mean $\hat{\mathbf{x}}\_0(\mathbf{x}\_t)$ of the
       unconditional prediction (`cfg(ema, c, 0.0)`) as the classifier's
       input instead, and add
       $\gamma\\, \nabla\_{\mathbf{x}\_t} \log p\_{\textrm{cnn}}(c \mid \hat{\mathbf{x}}\_0(\mathbf{x}\_t))$
       to the unconditional score, converted to a velocity with the
       dictionary. Sample 1,000 images at $\gamma \in \\{1, 3, 10\\}$ with
       50 Euler steps.
    1. Score the samples with `fd_and_agreement`. The class agreement is
       now measured by the same network that steered the sampler. Train a
       second `d2l.FeatureCNN` with another seed and score the samples with
       it as well. What does the comparison say about using a classifier
       both to guide and to evaluate?
1. <a id="ex_image-diffusion-guidance-interval" name="ex_image-diffusion-guidance-interval"></a>[code] **Guidance in a limited interval.**
   Kynkaanniemi et al. (2024) apply guidance only within
   an interval of noise levels and use $\gamma = 1$ elsewhere. They measure
   the noise level by $\bar\sigma\_t = \sigma\_t / \alpha\_t$ and found
   $0.28 \lt  \bar\sigma\_t \leq 2.9$ best for one of their ImageNet models.
    1. Find the times $t$ of the linear path at which $\bar\sigma\_t$ equals
       $0.28$ and $2.9$.
    1. Write a version of `cfg` that applies the scale $\gamma$ only for
       $t$ in a given interval. At $\gamma = 4$, compute the FD and the class
       agreement of 5,000 samples for guidance in the high-noise interval,
       the middle interval and the low-noise interval, and compare with
       guidance at every step and with $\gamma = 1$.
    1. Which interval accounts for most of the gain in agreement, and which
       for most of the rise in FD? Relate the answer to the time at which a
       sample commits to its class, Exercise
       [Commitment time](#ex_gaussian-paths-commitment-time) of
       [Section 17.3](#sec_diffusion-integration), and to the third row of the
       strip of predictions in this section. Exercise
       [Guidance by noise level](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#ex_mdl-score-matching-diffusion-flow-guidance-levels) of
       [Section 38.6](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-matching-diffusion-flow) asks the same question
       for two classes in one dimension.
1. <a id="ex_image-diffusion-skip-connections" name="ex_image-diffusion-skip-connections"></a>[code] **Skip connections.** Write a variant of `UNet` without its two
   skip connections, in which `up1` and `up0` receive only the upsampled
   features, so that their input widths shrink to `2 * ch` and `ch`.
    1. Before training, predict at which times $t$ the skip connections
       matter most and at which they hardly matter.
    1. Train both networks for 5,000 updates. For 1,000 test images,
       compute the squared error of the clean image implied by each
       network's velocity, $\hat{\mathbf{x}}\_0 = \mathbf{x}\_t - t\\, \hat{\mathbf{u}}$,
       at $t \in \\{0.1, 0.3, 0.5, 0.7, 0.9\\}$, and plot both curves.
    1. Compare the FD of 5,000 samples of each network. Does the error
       curve of (b) predict the difference?
1. <a id="ex_image-diffusion-thresholding" name="ex_image-diffusion-thresholding"></a>[code] **Thresholding the predicted image.** ● The guided velocity implies a
   clean image $\hat{\mathbf{x}}\_0 = \mathbf{x}\_t - t\\, \tilde{\mathbf{u}}$
   on the linear path. Saharia (2022) trace the
   saturated samples of large guidance scales to predictions
   $\hat{\mathbf{x}}\_0$ outside the range of the data.
    1. For $\gamma \in \\{1, 4, 16\\}$, record at every Euler step the fraction
       of pixels of $\hat{\mathbf{x}}\_0$ outside $[-1, 1]$ and plot it
       against $t$. Where along the path does the prediction leave the
       range, and how does $\gamma$ change this?
    1. *Static thresholding* clips $\hat{\mathbf{x}}\_0$ to $[-1, 1]$ before
       the step; *dynamic thresholding* sets, for each image, $m$ to the
       larger of $1$ and the 99.5th percentile of $|\hat{\mathbf{x}}\_0|$,
       clips to $[-m, m]$ and divides by $m$. Rewrite the Euler step to form
       the velocity from a thresholded $\hat{\mathbf{x}}\_0$, and implement
       both.
    1. Define the *saturation* of a set of images as the fraction of its
       pixels equal to $1$ after clamping. Compare saturation, FD and class
       agreement of the three samplers at $\gamma \in \\{4, 8, 16\\}$.
1. <a id="ex_image-diffusion-gaussian-guidance" name="ex_image-diffusion-gaussian-guidance"></a>**Guidance on Gaussian classes.** ● Take the Gaussian classes of this
   section: class $c$ distributed as
   $\mathcal{N}(\boldsymbol{\mu}\_c, s^2 \mathbf{I})$ and all images as
   $\mathcal{N}(\mathbf{0}, S^2 \mathbf{I})$ with $S^2 \gt  s^2$, noised on the
   linear path.
    1. Derive the inverse variance and the mean of the tilted Gaussian at
       $t = 0$ given in the text. Then show that at every $t$ the guided
       score $\gamma \nabla \log p\_t(\mathbf{x} \mid c) + (1 - \gamma) \nabla \log p\_t(\mathbf{x})$
       is the score of a Gaussian, find its variance, and show that it falls
       below $t^2$ near $t = 1$ exactly when $\gamma \gt  S^2/(S^2 - s^2)$.
    1. In one dimension, with $\mu\_c = 1$, $s^2 = 0.25$ and $S^2 = 2$, the
       guided velocity is affine in $x$ at every $t$. Write down the ODEs
       for the mean and the variance, integrate them from
       $\mathcal{N}(0, 1)$ at $t = 0.999$ to $t = 0$ for
       $\gamma \in \\{1, 2, 4\\}$, and check the text's endpoint at
       $\gamma = 4$ (mean 1.23, standard deviation 0.02). Compare each
       endpoint with the tilted Gaussian at $t = 0$, and explain the
       difference with the bound of the text.
    1. The truncation trick of Exercise
       [The truncation trick and the precision–recall trade-off](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#ex_conditional-biggan-s-truncation-trick) of
       [Section 16.6](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_conditional), applied to the
       generator $\boldsymbol{\mu}\_c + s \mathbf{z}$, and sampling from
       $p(\mathbf{x} \mid c)^{1/T}$ at a temperature $T \lt  1$ also narrow the
       class. Which of the three methods moves the class mean as well, and
       why?

[Discussions](https://d2l.discourse.group/t/36822)

