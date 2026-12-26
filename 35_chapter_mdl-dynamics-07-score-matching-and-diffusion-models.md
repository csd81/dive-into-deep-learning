# Dynamics: Differential Equations and Generative Flows — Part 7 of 8

Part 7 of 8 of [Dynamics: Differential Equations and Generative Flows](35_chapter_mdl-dynamics.md).

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_mdl-score-matching-diffusion-flow-langevin-stationarity" name="ex_mdl-score-matching-diffusion-flow-langevin-stationarity"></a>[code] **Langevin discretization bias.** For the Gaussian target
   $p = \mathcal{N}(0, v)$, the Langevin sampler of [Eq. 38.6.9](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#eq_mdl-langevin)
   with step $h$ is the linear recursion
   $x \leftarrow (1 - \tfrac{h}{2v})\\, x + \sqrt{h}\\, \xi$.
    1. Find the step sizes for which the recursion has a stationary
       distribution, compute its variance, and expand the bias to first order
       in $h$.
    1. Treat each mode of the mixture in the cell that defines `langevin`
       as a separate Gaussian with
       $v = 0.25$, and predict the stationary $\mathbb{E}[X^2]$ at
       $h \in \\{0.01, 0.1, 0.25, 0.5\\}$. Compare each predicted bias with the
       Monte Carlo standard error of an estimate from 10,000 chains. Then run
       `langevin` for 2,000 steps at each of these step sizes from the
       initial points `rng.normal(0.0, 3.0, 10000)` of `warm`. From which
       step size on does the experiment resolve the bias?
    1. The Metropolis-adjusted Langevin algorithm (Roberts & Tweedie, 1996)
       removes the bias with an accept–reject test that needs the density
       ratio $p(\mathbf{x}') / p(\mathbf{x})$. Why can a sampler that has only
       a trained score network $\mathbf{s}\_{\boldsymbol{\theta}}$ not apply
       this test directly?

1. <a id="ex_mdl-score-matching-diffusion-flow-annealing" name="ex_mdl-score-matching-diffusion-flow-annealing"></a>[code] **Annealing out of one mode.** In the cell that defines
   `langevin`, chains started in one mode of
   $0.8\\, \mathcal{N}(-2, 0.5^2) + 0.2\\, \mathcal{N}(2, 0.5^2)$ stay there,
   and the broad start leaves almost half of the mass on the right. Annealed
   Langevin dynamics first runs the sampler on smoothed densities $p\_\sigma$,
   here the mixture with component variance $0.25 + \sigma^2$, for the
   decreasing sequence of noise levels $\sigma = 2, 1, 0.5, 0.25, 0.1, 0$.
    1. With equal weights, $p\_\sigma$ has no valley for $\sigma \ge 1.94$, as
       the text found. With the weights $0.8$ and $0.2$ the valley closes
       sooner. Count the sign changes of `mixture_score` with
       `ws=(0.8, 0.2)` on a fine grid to find the smallest $\sigma$ without
       a valley. Which levels of the sequence have no valley?
    1. Run $300$ steps of `langevin` at each level of the sequence, passing
       the component variance $0.25 + \sigma^2$ as `var`, for 10,000 chains
       started at $-2$ and again for 10,000 chains started at $+2$. Do this
       once with the fixed step $h = 0.01$ and once with
       $h = 0.04\\, (0.25 + \sigma^2)$, which equals $0.01$ at $\sigma = 0$.
       Report the fraction of chains with $X \gt  0$ at the end of each of the
       four runs. Which step rule forgets the start? Its fraction comes close
       to the target $0.2$ without reaching it. Compute the mass of
       $p\_\sigma$ to the right of zero at each level, and say at which level
       the proportions were fixed.
    1. Song (2019) scale the step size of each level with
       $\sigma^2$. Use the contraction factor of the linear recursion in
       Exercise [Langevin discretization bias](#ex_mdl-score-matching-diffusion-flow-langevin-stationarity)
       to explain why the fixed step fails at the large noise levels.

1. <a id="ex_mdl-score-matching-diffusion-flow-bayes-risk-floor" name="ex_mdl-score-matching-diffusion-flow-bayes-risk-floor"></a>[code] **The Bayes-risk floor.** ● The cell that fits `w_ls` prints the
   mean squared error of the fit and of the exact score, both averages over
   the same 16,384 noisy pairs, and the population floor by quadrature.
    1. The text obtains the floor [Eq. 38.6.7](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#eq_mdl-dsm-floor), the Bayes risk
       of the regression, from the lemma with $\mathbf{v} = \mathbf{0}$. Use
       Tweedie's formula [Eq. 38.6.6](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#eq_mdl-tweedie) to show that it also equals
       $\mathbb{E}\\, \mathrm{tr} \textrm{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] / \sigma^4$,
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
   schedule $\beta(t) = \beta\_{\min} + t\\, (\beta\_{\max} - \beta\_{\min})$ on
   $[0, 1]$, with $\beta\_{\min} = 0.1$ and $\beta\_{\max} = 20$, so that
   $\bar{\alpha}(t) = \exp\big(-\beta\_{\min} t - \tfrac12 (\beta\_{\max} - \beta\_{\min}) t^2\big)$
   and $\sigma\_t^2 = 1 - \bar{\alpha}(t)$. Let the data in $\mathbb{R}^d$
   have a smooth density, and assume that $\mathbb{E} \\| \nabla \log p\_t \\|^2$
   stays bounded as $t \to 0$. Write $R(t)$ for the Bayes risk of the
   noise-conditional DSM loss [Eq. 38.6.10](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#eq_mdl-ncsm-loss) at level $t$, the
   floor [Eq. 38.6.7](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#eq_mdl-dsm-floor) with $\sigma\_t$ in place of $\sigma$.
    1. Show that $R(t) \approx d / (\beta\_{\min} t)$ as $t \to 0$.
    1. Find the behavior of $w(t)\\, R(t)$ as $t \to 0$ for $w = 1$, for
       the DDPM weighting $w = \sigma\_t^2$, and for the likelihood weighting
       $w = g^2 = \beta(t)$. For which weightings is
       $\int\_0^1 w(t)\\, R(t)\\, dt$ finite, and which noise levels does
       each weighting emphasize?
    1. Training draws $t$ uniformly from $[\varepsilon, 1]$. For the likelihood
       weighting, show that the second moment of $w(t)\\, R(t)$ under this
       draw grows like $1/\varepsilon$.
       Song et al. (2021) (Section 5.1) instead draw $t$ from
       the density proportional to $\beta(t) / \sigma\_t^2$ on
       $[\varepsilon, 1]$ and multiply the DSM term at the drawn level by
       $c\\, \sigma\_t^2$, with the constant
       $c = \tfrac{1}{1 - \varepsilon} \int\_\varepsilon^1 \beta(r) / \sigma\_r^2\\, dr$.
       Show that this estimate is unbiased for the likelihood-weighted loss
       and that its value at the optimum, $c\\, \sigma\_t^2\\, R(t)$, stays
       bounded as $t \to 0$.

1. <a id="ex_mdl-score-matching-diffusion-flow-guidance-levels" name="ex_mdl-score-matching-diffusion-flow-guidance-levels"></a>[code] **Guidance by noise level.** ● In the cell that defines
   `cfg_sample`, raising $\gamma$ from $1$ to $10$ moves the mean of the
   guided samples from about $0.97$ to between $1.07$ and $1.08$.
    1. The text claims that at the clean level the tilted density is the
       class itself. Check it. At the last level of the chain, $t = 0$ in
       `cfg_sample`, the class posterior of the right mode is a logistic
       function of $x$. Write it, and compute by quadrature the mean of the
       tilted density proportional to $p\_t(x)\\, p\_t(y \mid x)^{\gamma}$ at
       that level for $\gamma \in \\{1, 3, 10\\}$. How far is each mean from
       $m$, and how far are the printed means?
    1. Modify `cfg_sample` so that it uses $\gamma = 10$ only on the steps
       $t \ge 500$, only on $200 \le t \lt  500$, or only on $t \lt  200$, and
       $\gamma = 1$ on the others. Which band of noise levels produces the
       shift? Relate the answer to the separation
       $\sqrt{\bar{\alpha}\_t}\\, m / \sqrt{v\_t}$ of the two noised classes,
       where $m$ and $v\_0$ are the variables `m` and `v0`, and
       $v\_t = \bar{\alpha}\_t\\, v\_0 + 1 - \bar{\alpha}\_t$ is the noised
       component variance, the variable `v` of `cfg_sample`.
    1. Kynkaanniemi et al. (2024) find on image models that
       guidance is harmful at high noise levels, largely unnecessary at low
       noise levels, and beneficial in between. Which parts of this pattern
       does the one-dimensional example reproduce, and which can it not
       exhibit?

1. <a id="ex_mdl-score-matching-diffusion-flow-guided-marginals" name="ex_mdl-score-matching-diffusion-flow-guided-marginals"></a>**Guided densities and noised marginals.** ● The guided field
   [Eq. 38.6.17](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#eq_mdl-cfg) with $\gamma \gt  1$ is the score of the tilted density
   $\tilde{p}\_t(\mathbf{x}) \propto p\_t(\mathbf{x})\\, p\_t(y \mid \mathbf{x})^{\gamma}$.
   Call a density a noised marginal at level $t$ if it is the law of
   $\sqrt{\bar{\alpha}\_t}\\, \mathbf{x}\_0 + \sigma\_t \boldsymbol{\epsilon}$,
   with $\sigma\_t^2 = 1 - \bar{\alpha}\_t$, for some clean distribution of
   $\mathbf{x}\_0$.
    1. Apply [Eq. 38.6.8](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#eq_mdl-noised-curvature) to the clean variable
       $\sqrt{\bar{\alpha}\_t}\\, \mathbf{x}\_0$ to show that a noised marginal
       $p\_t$ has

       $$\nabla^2 \log p\_t(\mathbf{x}) = -\frac{\mathbf{I}}{\sigma\_t^2} + \frac{\bar{\alpha}\_t}{\sigma\_t^4} \textrm{Cov}\left[ \mathbf{x}\_0 \mid \mathbf{x}\_t = \mathbf{x} \right].$$

       Conclude that no eigenvalue of $-\nabla^2 \log p\_t$ exceeds
       $1 / \sigma\_t^2$, whatever the clean distribution.
    1. In `cfg_sample`, the two noised classes are
       $\mathcal{N}(\pm \sqrt{\bar{\alpha}\_t}\\, m, v\_t)$, where $m$ and $v\_0$
       are the variables `m` and `v0`, and
       $v\_t = \bar{\alpha}\_t\\, v\_0 + \sigma\_t^2$ is the noised component
       variance. The label $y$ names the right class. Show that
       $-(\log \tilde{p}\_t)''(x) = 1/v\_t + (\gamma - 1)\\, a\_t^2\\, \varsigma(a\_t x)\\, (1 - \varsigma(a\_t x))$,
       where $a\_t = 2 \sqrt{\bar{\alpha}\_t}\\, m / v\_t$ and
       $\varsigma(u) = 1 / (1 + e^{-u})$ is the logistic function.
    1. Find the smallest $\gamma$ for which $\tilde{p}\_t$ violates the bound of
       (a) at some $x$. Evaluate it at the levels $t = 0$, $100$, and $500$ of
       `alpha_bar`, and find its limit as $t \to N$. What do the values say
       about the densities that the chain of `cfg_sample` follows at
       $\gamma = 3$?

1. <a id="ex_mdl-score-matching-diffusion-flow-likelihood-bound" name="ex_mdl-score-matching-diffusion-flow-likelihood-bound"></a>**Score error and likelihood.** ●● With the likelihood weighting
   $w = g^2$, the population score loss bounds the Kullback–Leibler
   divergence from the data to the model, by Theorem 1 of
   Song et al. (2021). The paper proves the bound with path
   measures; this problem derives it from the Fokker–Planck equation of
   [The Fokker--Planck Equation](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck), following
   Lu et al. (2022), who take this route for the SDE (their
   Proposition C.1) and for the probability-flow ODE (their Theorem 3.1).
   Let the forward SDE
   $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\\, dt + g(t)\\, d\mathbf{W}$ have
   marginals $p\_t$ on $[0, T]$. In reverse time $\bar t = T - t$, the exact
   reversal and the model are

   $$\begin{aligned}d\mathbf{x} &= \left[ -\mathbf{f} + g^2\\, \nabla \log p\_t \right] d\bar t + g\\, d\mathbf{B}\_{\bar t}, \\\\ d\mathbf{x} &= \left[ -\mathbf{f} + g^2\\, \mathbf{s}\_{\boldsymbol{\theta}}(\mathbf{x}, t) \right] d\bar t + g\\, d\mathbf{B}\_{\bar t},\end{aligned}$$

   evaluated at $t = T - \bar t$. The first has marginals $p\_t$; the second,
   started from a prior $\pi$ at $\bar t = 0$, has marginals $q\_t$. Assume that
   all densities are smooth and positive and decay fast enough for every
   integration by parts.
    1. Write both Fokker–Planck equations in $\bar t$ in the form
       $\partial\_{\bar t} \rho = -\nabla \cdot (\rho\\, \mathbf{u})$, and identify
       the velocities $\mathbf{u}\_p$ and $\mathbf{u}\_q$.
    1. Show that
       $\frac{d}{d\bar t} D\_{\textrm{KL}}(p\_t \\,\\|\\, q\_t) = \mathbb{E}\_{p\_t}\left[ (\mathbf{u}\_p - \mathbf{u}\_q)^\top \nabla \log (p\_t / q\_t) \right]$.
    1. Bound the right-hand side by
       $\tfrac12 g^2\\, \mathbb{E}\_{p\_t} \\| \mathbf{s}\_{\boldsymbol{\theta}} - \nabla \log p\_t \\|^2$,
       integrate over $\bar t$, and obtain

       $$\begin{aligned}D\_{\textrm{KL}}(p\_0 \\,\\|\\, q\_0) &\le D\_{\textrm{KL}}(p\_T \\,\\|\\, \pi) \\\\ &\quad + \frac12 \int\_0^T g(t)^2\\, \mathbb{E}\_{p\_t} \left\\| \mathbf{s}\_{\boldsymbol{\theta}}(\mathbf{x}, t) - \nabla \log p\_t(\mathbf{x}) \right\\|^2 dt.\end{aligned}$$

       Under which condition on $q\_t$ is the bound of the derivative tight?
    1. Repeat (a) and (b) for the probability-flow ODE with
       $\mathbf{s}\_{\boldsymbol{\theta}}$ in place of the score. Which term
       that made (c) possible is missing, and why does the score loss alone no
       longer bound $D\_{\textrm{KL}}(p\_0 \\,\\|\\, q\_0)$?

1. <a id="ex_mdl-score-matching-diffusion-flow-learned-noise" name="ex_mdl-score-matching-diffusion-flow-learned-noise"></a>[extended] **Learned noise prediction.** ●● The cell that defines
   `fit_eps` learns the noise prediction with 17 fixed features and a
   separate fit at each of $50$ levels. A diffusion model has one network for
   all levels. Build it for the same data, the draws `draw(size)` of the
   lopsided standardized mixture, under the DDPM schedule `beta` and
   `alpha_bar`.
    1. In the framework of your tab, train a noise-prediction network
       $\epsilon\_{\boldsymbol{\theta}}(x\_t, t)$ with input $(x\_t, t/1000)$ and
       two hidden layers of $64$ tanh units, with Adam at learning rate
       $3\times10^{-3}$ for 4,000 steps on batches of $256$ fresh draws, on
       the simple loss with $t$ uniform over the 1,000 levels. Compute its
       root-mean-square error against the exact noise prediction
       `eps_hat(xt, a, ws)` on samples of $p\_t$ at several levels $t$, and do
       the same for the fitted features of the text at the levels they were
       fitted for. Where is each error largest?
    1. Sample with `ddim` from the noise `z` at $K = 10$ and $K = 50$, and
       with the ancestral step of [DDPM and the Variance-Preserving SDE](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-ddpm-discretized-sde),
       the loop of `cfg_sample` with the network's score in place of the
       guided one. Compare each set of samples with `x_exact`, `x_fit` and
       `x_true` by the mass of the light mode, the widths of the two modes,
       and `ks`. Which sampler is most sensitive to the error of (a), and at
       which step of that sampler does the error enter?
    1. Retrain with the per-level weights that correspond to $w = 1$ and to
       the likelihood weighting $w = \beta$, that is, with the noise loss at
       level $t$ multiplied by $w(t) / (1 - \bar{\alpha}\_t)$, and repeat (a)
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
> (Figure: One clock and the papers' clock). To compare a formula with theirs,
> substitute $1 - t$ for their $t$, read their noise $\mathbf{x}\_0$ as our
> $\boldsymbol{\epsilon}$ and their data $\mathbf{x}\_1$ as our
> $\mathbf{x}\_0$, and flip the sign of every velocity.

![One clock and the papers' clock. This book (top) puts the data at $t = 0$ and the noise at $t = 1$, noises the data forward in time, and samples by integrating a score or a velocity from $1$ to $0$. The flow-matching papers (bottom) put the noise at $0$ and the data at $1$ and sample forward. The endpoint densities are the same; the substitution $t \mapsto 1 - t$ converts one clock into the other and flips the sign of every velocity.](img/mdl-dyn-time-conventions.svg)

<a id="fig_mdl-dyn-time-conventions" name="fig_mdl-dyn-time-conventions"></a>

The data are $\mathbf{x}\_0 \sim p\_0$, and $p\_t$ is a path of densities from
$p\_0$ to the noise $p\_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$. A sample
from the noise end has two names: $\boldsymbol{\epsilon}$ when it is
Gaussian noise, as in the previous section, and $\mathbf{x}\_1$ in statements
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
**probability path** is a family of densities $(p\_t)\_{t \in [0, 1]}$ with
$p\_0$ the data and $p\_1$ the noise. A velocity field $\mathbf{u}\_t$
*realizes* the path if the pair satisfies the continuity equation of
[The Continuity Equation and the Probability-Flow ODE](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-continuity-equation), which says that a density moved by a
velocity field changes by the net inflow of mass,

$$
\partial\_t p\_t + \nabla \cdot (p\_t\\, \mathbf{u}\_t) = 0 .
$$

Then, for a Lipschitz field, integrating
$\dot{\mathbf{x}} = \mathbf{u}\_t(\mathbf{x})$ from a sample of $p\_1$ at
$t = 1$ down to $t = 0$ yields a sample of $p\_t$ at every time, and of the
data at $t = 0$. Note the direction. The field points the way the noising
goes, from data toward noise, and a sampler steps against it. If a network
$\mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}, t)$ approximates
$\mathbf{u}\_t$, generation is an ODE solve from noise. Such a model is a
continuous normalizing flow ([Continuous Normalizing Flows](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-continuous-normalizing-flows))
run backward in time: its flow map from $t = 1$ to $t = 0$ is the
generator. Flow matching trains it without solving the ODE even once. The
natural objective is the **flow-matching loss**

$$
\mathcal{L}\_{\mathrm{FM}}(\boldsymbol{\theta})
= \mathbb{E}\_{t \sim \mathcal{U}[0,1],\ \mathbf{x} \sim p\_t}
\left[\\, \left\\| \mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}, t) - \mathbf{u}\_t(\mathbf{x}) \right\\|^2 \right].
$$

<p align="right">(38.7.1)</p>

<a id="eq_mdl-fm-loss" name="eq_mdl-fm-loss"></a>

It is the mean squared error of the network against the true velocity,
averaged over time and over the cloud. As it stands it is of no use, because
it regresses on a field we cannot evaluate: $\mathbf{u}\_t$ depends on the
whole data distribution.

We therefore build the path out of pieces we can write down. Let a
conditioning variable $\mathbf{z}$, drawn from a law $q$, be a data point,
or a pair of a noise point and a data point. For each value of $\mathbf{z}$,
pick a small moving blob $p\_t(\mathbf{x} \mid \mathbf{z})$ that sits on the
data point at $t = 0$ and ends in the noise at $t = 1$: spread over all of
it if $\mathbf{z}$ is a data point, on its own noise point if $\mathbf{z}$
is a pair. Each blob comes with a velocity
$\mathbf{u}\_t(\mathbf{x} \mid \mathbf{z})$ that we know in closed form. The
path is the mixture of the blobs,
$p\_t(\mathbf{x}) = \int p\_t(\mathbf{x} \mid \mathbf{z})\\, q(\mathbf{z})\\, d\mathbf{z}$,
and we write $\mathbf{x}\_t$ for a particle of it: draw $\mathbf{z}$ from
$q$, then a point of its blob at time $t$. Which velocity moves the mixture?
Everything in this section rests on the answer.

**Proposition (the marginal velocity is a posterior mean).** *Suppose that
for each $\mathbf{z}$ the density $p\_t(\cdot \mid \mathbf{z})$ is positive and
continuously differentiable in $(\mathbf{x}, t)$, that it satisfies the
continuity equation
$\partial\_t p\_t(\mathbf{x} \mid \mathbf{z}) = -\nabla \cdot \left( p\_t(\mathbf{x} \mid \mathbf{z})\\, \mathbf{u}\_t(\mathbf{x} \mid \mathbf{z}) \right)$
with a continuously differentiable velocity, and that the integrals below may
be differentiated under the integral sign. Define on $\\{p\_t \gt  0\\}$ the*
**marginal velocity**

$$
\mathbf{u}\_t(\mathbf{x})
= \mathbb{E}\left[ \mathbf{u}\_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}\_t = \mathbf{x} \right]
= \int \mathbf{u}\_t(\mathbf{x} \mid \mathbf{z})\\,
\frac{p\_t(\mathbf{x} \mid \mathbf{z})\\, q(\mathbf{z})}{p\_t(\mathbf{x})}\\, d\mathbf{z}.
$$

<p align="right">(38.7.2)</p>

<a id="eq_mdl-marginal-velocity" name="eq_mdl-marginal-velocity"></a>

*Then $(p\_t, \mathbf{u}\_t)$ satisfies the continuity equation.*

The velocity of the cloud at $\mathbf{x}$ is the average of the velocities of
the blobs that could have put a particle at $\mathbf{x}$, each weighted by how
likely it is to have done so.

**Proof.** Differentiate the mixture under the integral sign, substitute the
conditional continuity equation, and pull the divergence out of the integral:

$$
\begin{aligned}
\partial\_t p\_t(\mathbf{x})
&= \int \partial\_t p\_t(\mathbf{x} \mid \mathbf{z})\\, q(\mathbf{z})\\, d\mathbf{z} \\
&= -\nabla \cdot \int p\_t(\mathbf{x} \mid \mathbf{z})\\, \mathbf{u}\_t(\mathbf{x} \mid \mathbf{z})\\, q(\mathbf{z})\\, d\mathbf{z}
= -\nabla \cdot \left( p\_t(\mathbf{x})\\, \mathbf{u}\_t(\mathbf{x}) \right).
\end{aligned}
$$

The last step multiplies and divides by $p\_t(\mathbf{x})$ and recognizes
[Eq. 38.7.2](#eq_mdl-marginal-velocity). $\blacksquare$

Where only one blob passes, the marginal velocity is that blob's velocity.
Where several pass, it is their average, and this averaging is what will bend
the flow.

#### The Conditional Flow Matching Theorem <a id="the-conditional-flow-matching-theorem" name="the-conditional-flow-matching-theorem"></a>

The target of [Eq. 38.7.1](#eq_mdl-fm-loss) is the posterior mean
[Eq. 38.7.2](#eq_mdl-marginal-velocity) of a quantity we can compute for every
sample. By the regression lemma ([Denoising Score Matching](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-denoising-score-matching)), least
squares against a per-sample target fits its conditional mean. We may
therefore regress on the per-sample quantity, which is what the
**conditional flow matching** (CFM) loss does:

$$
\mathcal{L}\_{\mathrm{CFM}}(\boldsymbol{\theta})
= \mathbb{E}\_{t,\ \mathbf{z} \sim q,\ \mathbf{x} \sim p\_t(\cdot \mid \mathbf{z})}
\left[\\, \left\\| \mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}, t) - \mathbf{u}\_t(\mathbf{x} \mid \mathbf{z}) \right\\|^2 \right].
$$

<p align="right">(38.7.3)</p>

<a id="eq_mdl-cfm-loss" name="eq_mdl-cfm-loss"></a>

It needs only a sample of $(t, \mathbf{z}, \mathbf{x})$ and the closed-form
conditional velocity.

**Theorem (CFM trains the marginal field).** *Let $\mathbf{u}\_t$ be the
marginal velocity [Eq. 38.7.2](#eq_mdl-marginal-velocity) and suppose that
$\mathbb{E}\\|\mathbf{u}\_t(\mathbf{x} \mid \mathbf{z})\\|^2 \lt  \infty$. Then*

$$
\mathcal{L}\_{\mathrm{CFM}}(\boldsymbol{\theta})
= \mathcal{L}\_{\mathrm{FM}}(\boldsymbol{\theta}) + C
$$

*with $C$ independent of $\boldsymbol{\theta}$. In particular the two
objectives have the same gradients and the same minimizers*
(Lipman et al., 2022; Tong et al., 2023).

**Proof.** Apply the regression lemma with $X = (\mathbf{x}, t)$, where
$\mathbf{x} \sim p\_t(\cdot \mid \mathbf{z})$, and
$Y = \mathbf{u}\_t(\mathbf{x} \mid \mathbf{z})$, which is square-integrable by
hypothesis. The law of $X$ is $t \sim \mathcal{U}[0,1]$ and
$\mathbf{x} \sim p\_t$, and the conditional mean of $Y$ given $X$ is the
marginal velocity, by its definition [Eq. 38.7.2](#eq_mdl-marginal-velocity). The
lemma splits $\mathcal{L}\_{\mathrm{CFM}}$ into
$\mathbb{E}\\| \mathbf{u}\_{\boldsymbol{\theta}}(X) - \mathbf{u}\_t(\mathbf{x}) \\|^2 = \mathcal{L}\_{\mathrm{FM}}$
and $C = \mathbb{E}\\| Y - \mathbf{u}\_t(\mathbf{x}) \\|^2$, which does not
involve $\boldsymbol{\theta}$. $\blacksquare$

The proof is one line because the lemma does the work, and the theorem needs
no hypothesis on the path beyond a square-integrable target. It says only
that the regression has the right minimizer. That this minimizer carries
$p\_1$ to $p\_0$, when integrated from $t = 1$ to $t = 0$, is what the
proposition before it guarantees. The constant $C$ is the conditional
variance of the target. It measures how much the per-sample velocities
through a point disagree, so the CFM loss of a perfect field equals $C$, not
zero. We call $C$ the *floor* of the loss. Denoising score matching has the
same structure, with the score of the noising kernel as the per-sample
quantity and the marginal score as its posterior mean.

No solver appears in this loss, and no trajectory is integrated during
training. The model of [Neural ODEs](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes) that was trained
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

Condition on a data point, $\mathbf{z} = \mathbf{x}\_0$, and take the path

$$
\mathbf{x}\_t = \alpha\_t\\, \mathbf{x}\_0 + \sigma\_t\\, \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

<p align="right">(38.7.4)</p>

<a id="eq_mdl-gaussian-path" name="eq_mdl-gaussian-path"></a>

with smooth coefficients $(\alpha\_t, \sigma\_t)$, $(\alpha\_0, \sigma\_0) = (1, 0)$
and $(\alpha\_1, \sigma\_1) = (0, 1)$. The blob around $\alpha\_t \mathbf{x}\_0$
has width $\sigma\_t$: at $t = 0$ it is the data point, at $t = 1$ the noise.
This is the noising kernel of the previous section, with the noise end
placed at $t = 1$.

Let us start with the smallest case, Gaussian data
$x\_0 \sim \mathcal{N}(0, s\_0^2)$ in one dimension on the cosine path
$\alpha\_t = \cos\frac{\pi t}{2}$, $\sigma\_t = \sin\frac{\pi t}{2}$. The
marginal is $\mathcal{N}(0, s\_t^2)$ with
$s\_t^2 = \alpha\_t^2 s\_0^2 + \sigma\_t^2$, the score is $-x/s\_t^2$, and the
velocity is $u\_t(x) = (\dot{s}\_t/s\_t)\\, x$: a Gaussian cloud only stretches
or shrinks (Exercise [Kinetic energy of Gaussian paths](#ex_mdl-flow-matching-transport-kinetic-energy)).
With $s\_0 = 2$ at $t = \tfrac12$ we get $s\_t^2 = 2.5$, and a particle at $x$
has velocity $-0.94\\, x$. The field points inward because noising shrinks
this cloud, from width $2$ at $t = 0$ to width $1$ at $t = 1$. A sampler
runs against it and stretches the cloud back to width $2$. With $s\_0 = 1$
every $p\_t$ is the standard Gaussian and the cloud never moves:
$u \equiv 0$.

**Proposition (score–velocity identity).** *For the Gaussian path
[Eq. 38.7.4](#eq_mdl-gaussian-path), at any $t$ with $\alpha\_t, \sigma\_t \gt  0$ and on
$\\{p\_t \gt  0\\}$, the marginal velocity is an affine function of the marginal
score:*

$$
\mathbf{u}\_t(\mathbf{x})
= \frac{\dot{\alpha}\_t}{\alpha\_t}\\, \mathbf{x}
- \left( \sigma\_t \dot{\sigma}\_t - \sigma\_t^2\\, \frac{\dot{\alpha}\_t}{\alpha\_t} \right)
\nabla \log p\_t(\mathbf{x}).
$$

<p align="right">(38.7.5)</p>

<a id="eq_mdl-score-velocity" name="eq_mdl-score-velocity"></a>

The velocity is a multiple of the position plus a multiple of the score, and
the schedule alone fixes both multiples. The data enter only through the
score. The bracket in front of the score equals
$\sigma\_t^2\\, \frac{d}{dt} \log(\sigma\_t/\alpha\_t)$, which is positive
whenever the ratio of noise to signal is growing, as it is on every path we
use. The identity can then be solved for the score, and each field
determines the other.

**Proof.** We show that both sides are affine in one posterior mean,
$\hat{\mathbf{x}}\_0 = \mathbb{E}[\mathbf{x}\_0 \mid \mathbf{x}\_t = \mathbf{x}]$.
Differentiating the path gives the conditional velocity
$\dot{\mathbf{x}}\_t = \dot{\alpha}\_t \mathbf{x}\_0 + \dot{\sigma}\_t \boldsymbol{\epsilon}$,
and $\boldsymbol{\epsilon} = (\mathbf{x} - \alpha\_t \mathbf{x}\_0)/\sigma\_t$.
Taking the posterior mean as in [Eq. 38.7.2](#eq_mdl-marginal-velocity),

$$
\mathbf{u}\_t(\mathbf{x})
= \frac{\dot{\sigma}\_t}{\sigma\_t}\\, \mathbf{x}
+ \left( \dot{\alpha}\_t - \alpha\_t\\, \frac{\dot{\sigma}\_t}{\sigma\_t} \right) \hat{\mathbf{x}}\_0.
$$

The marginal score is the posterior mean of the scores of the kernels, which
is Tweedie's formula of the previous section. The kernel
$\mathcal{N}(\alpha\_t \mathbf{x}\_0, \sigma\_t^2 \mathbf{I})$ has score
$(\alpha\_t \mathbf{x}\_0 - \mathbf{x})/\sigma\_t^2$, so

$$
\begin{aligned}
\nabla \log p\_t(\mathbf{x})
&= \mathbb{E}\left[ \frac{\alpha\_t \mathbf{x}\_0 - \mathbf{x}}{\sigma\_t^2} \\,\middle|\\, \mathbf{x}\_t = \mathbf{x} \right]
= \frac{\alpha\_t \hat{\mathbf{x}}\_0 - \mathbf{x}}{\sigma\_t^2}, \\
\hat{\mathbf{x}}\_0 &= \frac{\mathbf{x} + \sigma\_t^2\\, \nabla \log p\_t(\mathbf{x})}{\alpha\_t}.
\end{aligned}
$$

Substituting this $\hat{\mathbf{x}}\_0$ into the velocity and collecting the
$\mathbf{x}$ and $\nabla \log p\_t$ terms gives [Eq. 38.7.5](#eq_mdl-score-velocity).
$\blacksquare$

Two special cases are worth writing out. On a variance-preserving path,
$\alpha\_t^2 + \sigma\_t^2 = 1$, so
$\sigma\_t \dot{\sigma}\_t = -\alpha\_t \dot{\alpha}\_t$ and the coefficient of
the score collapses to $\dot{\alpha}\_t/\alpha\_t$:
$\mathbf{u}\_t(\mathbf{x}) = \frac{\dot{\alpha}\_t}{\alpha\_t}\big(\mathbf{x} + \nabla \log p\_t(\mathbf{x})\big)$.
For the variance-preserving SDE of the previous section,
$\alpha\_t = \exp\big(-\tfrac12 \int\_0^t \beta(s)\\, ds\big)$, so
$\dot{\alpha}\_t/\alpha\_t = -\tfrac12 \beta(t)$ and the velocity is
$-\tfrac12 \beta(t) \big(\mathbf{x} + \nabla \log p\_t(\mathbf{x})\big)$.
This is the probability-flow velocity
$\mathbf{f} - \tfrac12 g^2 \nabla \log p\_t$ ([The Continuity Equation and the Probability-Flow ODE](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-continuity-equation))
with $\mathbf{f} = -\tfrac12 \beta\\, \mathbf{x}$
and $g^2 = \beta$. On this path the flow-matching velocity and the
probability-flow ODE are the same field on the same clock. The cosine path
of the Gaussian example is variance-preserving too, so we can check the
form on it: $\nabla \log p\_t = -x/s\_t^2$ gives
$\frac{\dot\alpha\_t}{\alpha\_t}(1 - 1/s\_t^2)\\, x = \alpha\_t \dot{\alpha}\_t (s\_0^2 - 1)\\, x / s\_t^2$,
the stretching rate $\dot{s}\_t/s\_t$ found above.

On the straight path $\alpha\_t = 1 - t$, $\sigma\_t = t$, which the rest of
the section uses, the identity reads
$\mathbf{u}\_t(\mathbf{x}) = -\big(\mathbf{x} + t\\, \nabla \log p\_t(\mathbf{x})\big)/(1 - t)$.

The same posterior mean underlies the targets that networks are trained on in
practice ([Table: Network targets on a Gaussian path](#tab_mdl-score-noise-velocity)).

Network targets on a Gaussian path. Each row gives the quantity a network predicts, the posterior mean it estimates, and its conversion from the score. The name $\mathbf{v}$-prediction comes from the literature; on the cosine path its target $\alpha\_t\boldsymbol\epsilon - \sigma\_t\mathbf{x}\_0$ is $2/\pi$ times the velocity target.

<a id="tab_mdl-score-noise-velocity" name="tab_mdl-score-noise-velocity"></a>

| Network predicts | Posterior mean | From the score $\mathbf{s} = \nabla \log p\_t$ |
| :-- | :-- | :-- |
| score $\mathbf{s}\_{\boldsymbol{\theta}}$ | $\nabla \log p\_t(\mathbf{x})$ | $\mathbf{s}$ |
| noise $\hat{\boldsymbol{\epsilon}}$ | $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}\_t = \mathbf{x}]$ | $-\sigma\_t\\, \mathbf{s}$ |
| clean point $\hat{\mathbf{x}}\_0$ | $\mathbb{E}[\mathbf{x}\_0 \mid \mathbf{x}\_t = \mathbf{x}]$ | $(\mathbf{x} + \sigma\_t^2\\, \mathbf{s})/\alpha\_t$ |
| velocity $\mathbf{u}\_{\boldsymbol{\theta}}$ | $\mathbb{E}[\dot{\mathbf{x}}\_t \mid \mathbf{x}\_t = \mathbf{x}]$ | the identity [Eq. 38.7.5](#eq_mdl-score-velocity) |
| $\mathbf{v}$-prediction $\hat{\mathbf{v}}$ | $\mathbb{E}[\alpha\_t \boldsymbol{\epsilon} - \sigma\_t \mathbf{x}\_0 \mid \mathbf{x}\_t = \mathbf{x}]$ | $-\tfrac{\sigma\_t}{\alpha\_t}\\, \mathbf{x} - \sigma\_t\\, \tfrac{\alpha\_t^2 + \sigma\_t^2}{\alpha\_t}\\, \mathbf{s}$ |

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
repairs. The data are $x\_0 = \pm a$ with probability $\tfrac12$ each, with
$a = 2$: the two modes of the chapter's running mixture with their width
removed. The noise is $\epsilon \sim \mathcal{N}(0, 1)$, drawn
independently of $x\_0$. We take the Gaussian path with $\alpha\_t = 1 - t$
and $\sigma\_t = t$, which joins each data point to its noise point by a
straight line at constant speed: $x\_t = (1 - t)\\, x\_0 + t\\, \epsilon$, with
velocity $\dot{x}\_t = \epsilon - x\_0$.

Take the data point as the conditioning variable, $\mathbf{z} = x\_0$. Given
$x\_0$, the position $x\_t$ is $\mathcal{N}((1 - t)\\, x\_0, t^2)$, a positive
density for $t \gt  0$, so the marginal-velocity proposition applies.
Eliminating
$\epsilon = (x - (1 - t)\\, x\_0)/t$ expresses the velocity as a function of
the current position, $u\_t(x \mid x\_0) = (x - x\_0)/t$. Run backward in time,
the particle heads for its data point at the speed that arrives exactly at
$t = 0$.

To average this velocity we need the posterior of $x\_0$ at a point $x$. The
posterior odds of $+a$ against $-a$ at $x$ are the ratio of the two Gaussian
densities. In the exponent the terms $x^2$ and $(1 - t)^2 a^2$ cancel and
only the cross term survives, so the odds are
$\exp\big(2 (1 - t)\\, a x / t^2\big)$ and the posterior mean is
$\mathbb{E}[x\_0 \mid x\_t = x] = a \tanh\big((1 - t)\\, a x / t^2\big)$. The
marginal velocity is therefore

$$
u\_t(x) = \frac{x - a \tanh\\!\big(\frac{(1 - t)\\, a x}{t^2}\big)}{t}.
$$

<p align="right">(38.7.6)</p>

<a id="eq_mdl-two-point-velocity" name="eq_mdl-two-point-velocity"></a>

Run backward in time, the cloud at $x$ heads for the average of the two
targets, weighted by how plausible each is from $x$, at the speed that
arrives on time. At $(t, x) = (0.5, 0.5)$ the velocity is $-2.86$; at
$(0.7, -1)$ it is $0.97$.
Three properties can be read off [Eq. 38.7.6](#eq_mdl-two-point-velocity), and
Figure: Two data points at $\pm 2$ and standard Gaussian noise with… draws the first two.

* **At $t = 1$ the field is $u\_1(x) = x$.** The noise sample carries no
  information about its target, so the posterior mean is the data mean $0$.
  One Euler step from $t = 1$ to $t = 0$, $x \mapsto x - u\_1(x)$, sends
  *every* sample to $0$. This holds for any data under independent pairing:
  $\mathbf{u}\_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}\_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}\_0]$,
  so one step of the exact field lands on the data mean.
* **The origin first attracts, then repels.** As $t$ falls, a sampler moves
  against $u\_t$, so a positive slope at the origin pulls particles toward
  it and a negative slope pushes them away. The slope is
  $\partial\_x u\_t(0) = \big(1 - (1 - t)\\, a^2/t^2\big)/t$: $+0.56$ at
  $t = 0.9$, zero at $t^\ast = 2\sqrt{2} - 2 \approx 0.83$ (the root of
  $(1 - t)\\, a^2 = t^2$), $-0.31$ at $t = 0.8$ and $-14$ at $t = 0.5$.
  Particles near $0$ drift toward $0$ until $t$ falls to $t^\ast$ and leave for
  a mode only later, so the flow chooses a mode late. Far from the origin the
  $\tanh$ saturates and $u\_t \approx (x \mp a)/t$, the conditional velocity
  itself.
* **The floor is collected near the noise.** The target $\epsilon - x\_0$ has
  mean square $a^2 + 1 = 5$. Of this,
  $C = \mathbb{E}\_t \mathbb{E}\_x \textrm{Var}(x\_0 \mid x\_t)/t^2 \approx 2.0$
  is floor, with
  $\textrm{Var}(x\_0 \mid x\_t = x) = a^2 \mathrm{sech}^2\big((1 - t)\\, a x/t^2\big)$,
  and the remaining $3.0$ is the mean square of the marginal velocity.
  Nearly all of $C$ comes from $t \gt  0.5$, where the two blobs overlap and a
  position does not tell which point its particle is bound for. Below
  $t = 0.4$ it does, and only about a thousandth of the floor is collected
  there, although the conditional velocity $(x - x\_0)/t$ grows without bound
  (Exercise [Late decisions](#ex_mdl-flow-matching-transport-late-decisions)).

![Two data points at $\pm 2$ and standard Gaussian noise with independent pairing; sampling runs from the noise at $t=1$ (right) to the data at $t=0$ (left). (a) Trajectories of the exact marginal flow over the one-standard-deviation bands of the two conditional blobs: until $t$ falls to $t^\ast=0.83$ every trajectory moves toward $0$, and those that start near $0$ leave for a mode only below $t\approx 0.6$. (b) The velocity $u\_t(x)$ is $x$ at $t=1$, its slope at the origin turns negative and steep as $t$ falls, and it tends to $(x\mp 2)/t$ away from the origin.](img/mdl-dyn-two-point-flow.svg)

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
same construction pairs a data sample $\mathbf{x}\_0$ with a noise sample
$\boldsymbol{\epsilon}$, drawn independently, and joins them by a straight
line traversed at constant speed:

$$
\mathbf{x}\_t = (1 - t)\\, \mathbf{x}\_0 + t\\, \boldsymbol{\epsilon},
\qquad
\mathbf{u}\_t(\mathbf{x}\_t \mid \mathbf{z}) = \dot{\mathbf{x}}\_t = \boldsymbol{\epsilon} - \mathbf{x}\_0,
\qquad \mathbf{z} = (\mathbf{x}\_0, \boldsymbol{\epsilon}).
$$

<p align="right">(38.7.7)</p>

<a id="eq_mdl-rf-path" name="eq_mdl-rf-path"></a>

The conditional velocity does not depend on $t$, and the CFM loss
[Eq. 38.7.3](#eq_mdl-cfm-loss) becomes the **rectified flow** objective
(Liu et al., 2022; Lipman et al., 2022)

$$
\begin{aligned}
\mathcal{L}\_{\mathrm{RF}}(\boldsymbol{\theta})
&= \mathbb{E}\_{t,\ \mathbf{x}\_0 \sim p\_0,\ \boldsymbol{\epsilon} \sim p\_1} \\
&\quad \left[\\, \left\\| \mathbf{u}\_{\boldsymbol{\theta}}\big( (1 - t) \mathbf{x}\_0 + t \boldsymbol{\epsilon},\ t \big)
- (\boldsymbol{\epsilon} - \mathbf{x}\_0) \right\\|^2 \right].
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
condition on $\mathbf{x}\_0$ alone, as in the two-point example, and the
marginal-velocity proposition would apply. Conditioning on the pair is what
lets us change the pairing later, but given the pair, a point sliding along
a line has no density, so the proposition does not apply as stated. Its
conclusion still holds, by the same computation applied to the expectation
$\mathbb{E}\\,\varphi(\mathbf{x}\_t)$ of a smooth test function $\varphi$
(Exercise [Reflow preserves marginals and can stall](#ex_mdl-flow-matching-transport-reflow-fixed-points)).

Why does the flow bend? Two segments that cross at $(\mathbf{x}, t)$ feed
the posterior mean [Eq. 38.7.2](#eq_mdl-marginal-velocity) two different
directions (Figure: Three data–noise pairs in one dimension joined by straight segments…). A function has one value at
each point, so the field averages them. An ODE whose field is Lipschitz in
$\mathbf{x}$ has exactly one trajectory through each point
([Existence and Uniqueness](35_chapter_mdl-dynamics-01-notation.md#sec_mdl-ode-existence-uniqueness)), so two trajectories of the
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
\mathcal{E}^2(P, Q) = 2\\, \mathbb{E}\\|X - Y\\| - \mathbb{E}\\|X - X'\\| - \mathbb{E}\\|Y - Y'\\|,
$$

where $X, X' \sim P$ and $Y, Y' \sim Q$ are independent. It compares the
mean distance between a point of $P$ and a point of $Q$ with the mean
distances within each law. Székely and Rizzo call this expression itself
the energy distance; we call it squared because its square root is the
metric. It is a squared MMD ([Integral Probability Metrics and MMD](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-ipm-mmd)), and it is zero only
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
$\mathcal{L}\_{\mathrm{RF}}/2$.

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
$\boldsymbol{\epsilon} - \mathbf{x}\_0$ given $\mathbf{x}\_t$, averaged over
$t$. Can we know it before we train? For a finite data set we can, without
any network. Given $\mathbf{x}\_t$, the posterior of $\mathbf{x}\_0$ puts on
each training point $\mathbf{x}\_0'$ a weight proportional to
$\exp\big(-\\|\mathbf{x}\_t - (1 - t)\\, \mathbf{x}\_0'\\|^2 / 2t^2\big)$. The
target is $\boldsymbol{\epsilon} - \mathbf{x}\_0 = (\mathbf{x}\_t - \mathbf{x}\_0)/t$,
so its conditional variance is the posterior variance of $\mathbf{x}\_0$
divided by $t^2$. The function `pairing_floor` averages this quantity over
$4{,}000$ draws of $(t, \mathbf{x}\_0, \boldsymbol{\epsilon})$ and halves it,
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

Sampling integrates $\dot{\mathbf{x}} = \mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}, t)$
from $t = 1$ down to $0$ with Euler's method
([Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta)): $K$ steps of length $1/K$, each of
which subtracts $\mathbf{u}\_{\boldsymbol{\theta}}(\mathbf{x}, t)/K$ at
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
steps in [Neural ODEs](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes) got worse when its steps were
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
$\hat{\mathbf{x}}\_0(\boldsymbol{\epsilon})$ at which it arrives.
Trajectories of one flow never cross, so these pairs cross far less than
independent ones. Retraining the same architecture on the new pairs is
called **reflow** (Liu et al., 2022).

Does re-pairing do any harm? It could spoil the endpoint laws, or pair
points that lie farther apart than before. It does neither. How far a
pairing moves its points is measured by its *transport cost*
$\mathbb{E}\\, c(\mathbf{x}\_1 - \mathbf{x}\_0)$, the mean over the pairs of a
convex function $c$ of the displacement, such as its squared length. In the
statement capitals denote random paths: $\mathbf{X}\_t$ is the straight
segment of a pair, and $\mathbf{Z}\_t$ the trajectory of the flow that starts
from the same noise point.

**Proposition (reflow keeps the marginals and lowers the transport cost).**
*Let the pair $(\mathbf{X}\_0, \mathbf{X}\_1)$ of a data point and a noise point have finite second moments, let $\mathbf{X}\_t = (1 - t) \mathbf{X}\_0 + t \mathbf{X}\_1$,
let $\mathbf{u}\_t$ be the marginal velocity of this straight path, and let
$\mathbf{Z}\_t$ solve $\dot{\mathbf{Z}}\_t = \mathbf{u}\_t(\mathbf{Z}\_t)$ backward in time from the noise end,
$\mathbf{Z}\_1 = \mathbf{X}\_1$. Assume that
$\mathbf{X}\_t$ has a positive density for every $t \gt  0$ and that $\mathbf{u}\_t$ is
continuously differentiable and Lipschitz in $\mathbf{x}$ with a constant
independent of $t$, so that this flow exists. Then
(i) $\mathbf{Z}\_t$ has the law of $\mathbf{X}\_t$ for every $t$, in particular $\mathbf{Z}\_0 \sim p\_0$;
(ii) for every convex function $c$,*

$$
\mathbb{E}\\, c(\mathbf{Z}\_1 - \mathbf{Z}\_0) \\;\le\\; \mathbb{E}\\, c(\mathbf{X}\_1 - \mathbf{X}\_0).
$$

<p align="right">(38.7.9)</p>

<a id="eq_mdl-reflow-cost" name="eq_mdl-reflow-cost"></a>

**Proof.** (i) The law of $\mathbf{X}\_t$ satisfies the continuity equation with
$\mathbf{u}\_t$, by the marginal-velocity proposition with
$\mathbf{z} = (\mathbf{X}\_0, \mathbf{X}\_1)$ in the weak form that covers point masses
(Exercise [Reflow preserves marginals and can stall](#ex_mdl-flow-matching-transport-reflow-fixed-points)). The law of
$\mathbf{Z}\_t$ satisfies it too, because $\mathbf{Z}\_t$ moves with the field $\mathbf{u}\_t$.
Both equal $p\_1$ at $t = 1$, and two solutions of the continuity equation
with such a field that agree at one time agree at every time. This
uniqueness is the one step we do not prove in full:
[The Probability-Flow ODE](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-probability-flow-ode) gave the argument for smooth positive
densities, where along each trajectory both log-densities change at the rate
$-\nabla \cdot \mathbf{u}\_t$, and we use it here without redoing it in the
weak form. (ii) Write the displacement as a time integral and apply Jensen's
inequality twice:

$$
\begin{aligned}
\mathbb{E}\\, c(\mathbf{Z}\_1 - \mathbf{Z}\_0)
&= \mathbb{E}\\, c\Big(\int\_0^1 \mathbf{u}\_t(\mathbf{Z}\_t)\\, dt\Big)
\le \int\_0^1 \mathbb{E}\\, c\big(\mathbf{u}\_t(\mathbf{Z}\_t)\big)\\, dt \\
&= \int\_0^1 \mathbb{E}\\, c\big(\mathbb{E}[\mathbf{X}\_1 - \mathbf{X}\_0 \mid \mathbf{X}\_t]\big)\\, dt
\le \mathbb{E}\\, c(\mathbf{X}\_1 - \mathbf{X}\_0).
\end{aligned}
$$

The first inequality is Jensen's inequality for the time average. The
equality uses (i) to replace $\mathbf{Z}\_t$ by $\mathbf{X}\_t$ and then the definition of the
marginal velocity. The last inequality is the conditional Jensen inequality.
$\blacksquare$

With $c = \\|\cdot\\|^2$ the last step loses exactly the conditional variance,
so the cost falls at least by the floor of the old pairing:
$\mathbb{E}\\|\mathbf{Z}\_1 - \mathbf{Z}\_0\\|^2 \le \mathbb{E}\\|\mathbf{X}\_1 - \mathbf{X}\_0\\|^2 - C$.
The floor $C$, a nuisance in training, is the saving that one round of
reflow guarantees. Where no segments cross, the floor is zero and re-pairing
has nothing to gain.

The hypotheses are stronger than our examples allow. For the two points, and
for any finite training set paired independently with Gaussian noise, the
marginal field is Lipschitz on $[\delta, 1]$ for each $\delta \gt  0$ but not
up to $t = 0$: the slope $-14$ of the two-point field at $t = 0.5$ grows
without bound as $t \to 0$. The proof then covers the flow down to time
$\delta$ only: it gives (i) for $t \ge \delta$, and (ii) in the form
$\mathbb{E}\\, c\big((\mathbf{Z}\_1 - \mathbf{Z}\_\delta)/(1 - \delta)\big) \le \mathbb{E}\\, c(\mathbf{X}\_1 - \mathbf{X}\_0)$.
The limit $\delta \to 0$ we do not prove, and in this sense the examples
that follow go beyond the proposition.

For the two points the conclusion can be verified directly. A flow in one
dimension preserves order, so one round pairs each noise point $\epsilon$
with $a \mathrm{sign}(\epsilon)$ (Exercise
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
[Optimal Transport and the Wasserstein Distance](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-optimal-transport). A
**coupling** $\pi$ of $p\_0$ and $p\_1$ is a joint law of pairs with these
marginals, a plan that says how much mass travels from each source point to
each target point. The **2-Wasserstein distance** is the cost of the
cheapest plan under squared distance,

$$
W\_2^2(p\_0, p\_1) = \min\_{\pi \in \Pi(p\_0, p\_1)}\ \mathbb{E}\_{(\mathbf{x}\_0, \mathbf{x}\_1) \sim \pi}
\left[\\, \\| \mathbf{x}\_1 - \mathbf{x}\_0 \\|^2 \right],
$$

<p align="right">(38.7.10)</p>

<a id="eq_mdl-w2" name="eq_mdl-w2"></a>

where $\Pi(p\_0, p\_1)$ is the set of couplings. So $W\_2^2$ is the least mean
squared displacement that turns one law into the other.

What does the cheapest plan look like? When one of the two laws has a
density and both have finite second moments, it is unique and it does not
split mass: it is a map from the law with the density. For us that law is
the noise $p\_1$, and the map from noise to data is the gradient of a convex
function, the *Brenier map*. This is Brenier's theorem
(Brenier, 1991), which we cite without proof. The data need no density:
the two points have none, and neither has a finite training set such as our
$8{,}192$ moons. On a line the theorem is easy to picture. The derivative of
a convex function of one variable never decreases, so the optimal map keeps
the points in order.

The smallest case is a Gaussian in one dimension, with data
$\mathcal{N}(m, s^2)$, $s \gt  0$, and noise $\mathcal{N}(0, 1)$. The sorted
pairing sends each quantile to the same quantile, $x\_0 = m + s\epsilon$, and
costs $\mathbb{E}(m + s\epsilon - \epsilon)^2 = m^2 + (s - 1)^2$. The
independent pairing costs $\mathbb{E}(\epsilon - x\_0)^2 = m^2 + 1 + s^2$. In
one dimension the sorted pairing is optimal for every convex cost: if two
pairs cross, swapping their targets does not increase the cost
(Exercise [One-dimensional transport](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#ex_mdl-divergences-distances-eqref-eq-mdl-w1)d of
[Section 37.4](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-test-functions-transport)). Hence

$$
W\_2^2\big(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)\big) = m^2 + (s - 1)^2 .
$$

<p align="right">(38.7.11)</p>

<a id="eq_mdl-w2-gaussian-1d" name="eq_mdl-w2-gaussian-1d"></a>

The distance separates the cost of shifting the mean from the cost of
stretching the width. Between $\mathcal{N}(0, 4)$ and $\mathcal{N}(0, 1)$ it
is $1$, against $5$ for independent pairs (panels (a) and (b) of
Figure: Three ways to move a Gaussian): the independent pairing spends four
fifths of its cost moving mass past other mass.

This explains where the trajectories of Figure: Three data–noise pairs in one dimension joined by straight segments… end.
In one dimension the trajectories of a flow cannot cross, so a flow preserves
order, and the order-preserving pairing is the optimal one. On a line, one
round of reflow therefore reaches optimal transport
(Exercise [One reflow round on two points](#ex_mdl-flow-matching-transport-reflow-two-points)).

In two dimensions, freedom from crossings is not enough. Rotate a standard
Gaussian cloud about the origin by a quarter turn in unit time, with the
field that assigns to the point $(\xi\_1, \xi\_2)$ the velocity
$\tfrac{\pi}{2}\\, (-\xi\_2, \xi\_1)$. No two
trajectories cross, and the cloud ends where it started, so
$W\_2^2(p\_0, p\_1) = 0$. Yet every particle moves, at speed
$\tfrac{\pi}{2}\\|\mathbf{x}\\|$. It is a carousel: everyone travels, and the
crowd as a whole goes nowhere (panel (c) of
Figure: Three ways to move a Gaussian).

Straightening the arcs does not cure this. Pair each $\mathbf{x}\_0$ with its
quarter turn $\mathbf{R}\mathbf{x}\_0$ and join the two by a segment. The
segments $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}\_0$ never cross,
because that matrix is invertible for every $t$, and each is traversed at
constant speed. So $C = 0$ and reflow leaves the pairing unchanged, yet it
costs $\mathbb{E}\\|\mathbf{R}\mathbf{x}\_0 - \mathbf{x}\_0\\|^2 = 4$ against
$W\_2^2 = 0$. On a line, crossings are the only way to waste motion. In the
plane a pairing can be straight, crossing-free and still wrong. Brenier's
theorem says what this one lacks. An optimal map is the gradient of a convex
function, and a quarter turn is not the gradient of anything: the derivative
of a gradient is a symmetric matrix, and $\mathbf{R}$ is not symmetric.

![Three ways to move a Gaussian. (a) Independent pairing of data $\mathcal{N}(0,4)$ at $t=0$ with noise $\mathcal{N}(0,1)$ at $t=1$, drawn for ten equally spaced quantile levels ($0.05, 0.15, \ldots, 0.95$): segments cross, and the mean squared displacement is $5$. (b) The sorted pairing $x\_0=2\epsilon$ never crosses and costs $1$, the squared Wasserstein distance. (c) A standard Gaussian cloud in the plane, turned by a quarter. The arcs of the rotation (dashed) have kinetic energy $\pi^2/2$. The chords that pair each point with its quarter turn (arrows) are straight, never cross and cost $4$. The cloud ends where it started, so $W\_2^2=0$: in two dimensions a straight, crossing-free pairing need not be optimal.](img/mdl-dyn-couplings-energy.svg)

<a id="fig_mdl-dyn-couplings-energy" name="fig_mdl-dyn-couplings-energy"></a>

A pairing records only where each particle ends. How should the motion in
between be charged? Consider one particle that travels from $\mathbf{x}\_1$
to $\mathbf{x}\_0$ in unit time along some path $\mathbf{x}\_t$. By Jensen's
inequality for the time average,

$$
\int\_0^1 \\|\dot{\mathbf{x}}\_t\\|^2\\, dt
\\;\ge\\; \Big\\| \int\_0^1 \dot{\mathbf{x}}\_t\\, dt \Big\\|^2
= \\|\mathbf{x}\_1 - \mathbf{x}\_0\\|^2,
$$

with equality only if the velocity is constant. The integral of the squared
speed is smallest on the straight line at constant speed, and it charges for
every detour and every change of pace. Its mean over the particles is the
**kinetic energy** of a flow,
$\int\_0^1 \mathbb{E}\\|\mathbf{u}\_t(\mathbf{x}\_t)\\|^2\\, dt$. The carousel has
kinetic energy $(\pi/2)^2\\, \mathbb{E}\\|\mathbf{x}\\|^2 = \pi^2/2 \approx 4.9$,
all of it wasted.

Kinetic energy also ranks flows with the same endpoints. Take three flows
between data $\mathcal{N}(0, 4)$ and noise $\mathcal{N}(0, 1)$: the straight
flow of the sorted pairing, the marginal flow of straight segments under the
independent pairing, and the cosine path of
[Score, Noise, and Velocity](#sec_mdl-score-velocity-dictionary). Which is cheapest, and does a
flow assembled from straight segments beat one that is not? All three have
Gaussian marginals $\mathcal{N}(0, s\_t^2)$, so their velocity is
$(\dot{s}\_t/s\_t)\\, x$ and the kinetic energy is $\int\_0^1 \dot{s}\_t^2\\, dt$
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

The sorted straight flow is cheapest, and its kinetic energy is $W\_2^2 = 1$.
The surprise is the order of the other two. The straight segments of the
independent pairing produce a marginal flow that costs $1.86$, more than the
cosine path's $1.23$. Its variance $s\_t^2 = 4(1 - t)^2 + t^2$ first shrinks,
as $t$ falls from $1$ to $0.8$, and then grows, so its particles move inward
and back out. Straight conditional segments under the wrong pairing do not
make a straight flow.

#### The Benamou–Brenier Theorem <a id="the-benamoubrenier-theorem" name="the-benamoubrenier-theorem"></a>

The cheapest of the three flows cost exactly $W\_2^2$, the cost of the
cheapest pairing. This is no accident of Gaussians. The cheapest flow
between two laws always costs what the cheapest pairing costs, and it is the
flow that carries each pair of that pairing along its segment at constant
speed. This is the deepest fact of the section. It connects the static
problem [Eq. 38.7.10](#eq_mdl-w2), which pairs endpoints, to the objects that flow
matching trains, which are flows.

**Theorem (Benamou–Brenier).** *Let $p\_0$ and $p\_1$ have finite second
moments, and let one of them, here the noise $p\_1$, have a density. Call a
pair $(p\_t, \mathbf{u}\_t)$ admissible if $\mathbf{u}\_t$ is continuously differentiable and Lipschitz in
$\mathbf{x}$ with a constant independent of $t$, and the pair satisfies the
continuity equation with the endpoints $p\_0$ and $p\_1$.
(i) Every admissible pair has kinetic energy at least $W\_2^2(p\_0, p\_1)$.
(ii) Join the pairs of an optimal coupling by straight segments. If the
marginal velocity of this path is admissible, its kinetic energy is
$W\_2^2(p\_0, p\_1)$, so that, with the minimum over admissible
pairs,* (Benamou & Brenier, 2000)

$$
W\_2^2(p\_0, p\_1)
= \min\_{(p\_t, \mathbf{u}\_t)}\ \int\_0^1 \int \\| \mathbf{u}\_t(\mathbf{x}) \\|^2\\, p\_t(\mathbf{x})\\, d\mathbf{x}\\, dt .
$$

<p align="right">(38.7.12)</p>

<a id="eq_mdl-benamou-brenier" name="eq_mdl-benamou-brenier"></a>

The condition in (ii) is met, for example, when the Brenier map is a smooth
diffeomorphism whose derivative and inverse derivative are bounded. Without
it the equality still holds, with the minimum taken over weak solutions of
the continuity equation with square-integrable velocity. We do not prove
this general form, and our examples need it: the optimal field for the two
points has slope $1/t$ and is not admissible.

**Proof.** We bound the least kinetic energy by $W\_2^2$ from below and from
above. Step II is the lower bound (i), and step III gives (ii).

I. *Every flow defines a coupling.* Let $\mathbf{Z}\_t$ solve
$\dot{\mathbf{Z}}\_t = \mathbf{u}\_t(\mathbf{Z}\_t)$ backward in time from
$\mathbf{Z}\_1 \sim p\_1$.
By the uniqueness fact used in the reflow proposition, $\mathbf{Z}\_t \sim p\_t$
for every $t$, so $(\mathbf{Z}\_0, \mathbf{Z}\_1)$ is a coupling of $p\_0$ and
$p\_1$.

II. *Lower bound.* The cost of this coupling is at least $W\_2^2$, and
Jensen's inequality for the time average bounds it by the kinetic energy:

$$
\begin{aligned}
W\_2^2(p\_0, p\_1)
&\le \mathbb{E} \left\\| \mathbf{Z}\_1 - \mathbf{Z}\_0 \right\\|^2
= \mathbb{E} \left\\| \int\_0^1 \mathbf{u}\_t(\mathbf{Z}\_t)\\, dt \right\\|^2 \\
&\le \int\_0^1 \mathbb{E} \left\\| \mathbf{u}\_t(\mathbf{Z}\_t) \right\\|^2 dt
= \int\_0^1\\!\\! \int \\|\mathbf{u}\_t\\|^2\\, p\_t\\, d\mathbf{x}\\, dt .
\end{aligned}
$$

III. *Upper bound.* Take an optimal coupling $\pi^\star$ and its straight
interpolation $\mathbf{X}\_t = (1 - t)\mathbf{X}\_0 + t\mathbf{X}\_1$, with
marginal velocity
$\mathbf{u}\_t(\mathbf{x}) = \mathbb{E}[\mathbf{X}\_1 - \mathbf{X}\_0 \mid \mathbf{X}\_t = \mathbf{x}]$.
By the marginal-velocity proposition in its weak form this pair satisfies
the continuity equation with the right endpoints, and by the conditional
Jensen inequality its kinetic energy is

$$
\int\_0^1 \mathbb{E}\big\\|\mathbb{E}[\mathbf{X}\_1 - \mathbf{X}\_0 \mid \mathbf{X}\_t]\big\\|^2\\, dt
\le \mathbb{E}\\|\mathbf{X}\_1 - \mathbf{X}\_0\\|^2 = W\_2^2(p\_0, p\_1).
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
cheapest; it attains $W\_2^2$ only if its pairing is optimal as well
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
[Scores Across Noise Levels](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-based-generative-modeling) turns a score into a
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
with Heun's method ([Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta)), and compares the
endpoints of $8{,}000$ starting points with a Heun solution of $800$ steps.
Both methods get the same budgets of $10$ to $80$ field evaluations (the
row NFE of the printed table, for "number of function evaluations"), spent
on two grids of times: equal steps in $t$, and the *squared* grid
$t\_k = (1 - k/K)^2$ for $k = 0, \ldots, K$, whose steps shrink toward the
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
of the exact flow. The product $c\_k$ is the step's contribution to the
endpoint error, to first order. The cell prints two tables: the share
$|\sum\_k c\_k| / \sum\_k |c\_k|$ that survives the summation, and the total
$\sum\_k |c\_k|$ before any cancellation, averaged over the starting points.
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
[Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers) describes. Our tables show why they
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
   $\mathbf{x}\_t = a\_t \mathbf{x}\_0 + b\_t \mathbf{x}\_1 + c\_t \mathbf{w}$,
   where $(\mathbf{x}\_0, \mathbf{x}\_1)$ is drawn from a coupling of $p\_0$
   and $p\_1$, $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ is
   independent of both, and the smooth schedules satisfy $a\_0 = b\_1 = 1$ and
   $a\_1 = b\_0 = c\_0 = c\_1 = 0$. With a Gaussian $p\_1$ the diffusion and
   rectified-flow paths are the one-sided case $c \equiv 0$; the latent term
   $c\_t \mathbf{w}$ serves two-sided paths between arbitrary $p\_0$ and $p\_1$.
    1. Take $\mathbf{z} = (\mathbf{x}\_0, \mathbf{x}\_1, \mathbf{w})$ in the
       marginal velocity [Eq. 38.7.2](#eq_mdl-marginal-velocity). Show that it is
       $\mathbb{E}[\dot{a}\_t \mathbf{x}\_0 + \dot{b}\_t \mathbf{x}\_1 + \dot{c}\_t \mathbf{w} \mid \mathbf{x}\_t = \mathbf{x}]$,
       and write the corresponding CFM loss [Eq. 38.7.3](#eq_mdl-cfm-loss).
    1. Give schedules that recover rectified flow [Eq. 38.7.7](#eq_mdl-rf-path)
       and the cosine path, whose data and noise coefficients are
       $\cos \tfrac{\pi t}{2}$ and $\sin \tfrac{\pi t}{2}$, both with
       independent endpoints and $p\_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. For $p\_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$, independent
       endpoints, and $c\_t \gt  0$, show that the interpolant has the same
       marginal velocity as the interpolant with $c \equiv 0$ and
       $\sqrt{b\_t^2 + c\_t^2}$ in place of $b\_t$.
    1. For $c\_t \gt  0$, show that
       $\nabla \log p\_t(\mathbf{x}) = -\mathbb{E}[\mathbf{w} \mid \mathbf{x}\_t = \mathbf{x}] / c\_t$.
       What does interior noise provide when $p\_1$ is an arbitrary
       distribution rather than a Gaussian?

1. <a id="ex_mdl-flow-matching-transport-late-decisions" name="ex_mdl-flow-matching-transport-late-decisions"></a>**Late decisions.** Take the two-point example with data $\pm a$.
    1. Give the point $+a$ the weight $w$ and the point $-a$ the weight
       $1 - w$. Repeat the derivation of [Eq. 38.7.6](#eq_mdl-two-point-velocity)
       and show that the posterior mean becomes
       $a \tanh\big((1 - t)\\, a x/t^2 + \tfrac12 \log\tfrac{w}{1 - w}\big)$.
       Where does one Euler step from $t = 1$ to $t = 0$ land now?
    1. For equal weights, show that
       $\partial\_x u\_t(0) = \big(1 - (1 - t)\\, a^2/t^2\big)/t$
       and that, as $t$ falls, the origin turns from attracting to repelling
       at $t^\ast = \tfrac12\big(\sqrt{a^4 + 4a^2} - a^2\big)$, which is
       $2\sqrt{2} - 2 \approx 0.83$ for $a = 2$. How does $t^\ast$ behave as
       $a \to \infty$ and as $a \to 0$? Interpret both limits.
    1. Show that away from the origin the slope $\partial\_x u\_t$ tends to
       $1/t$, and that an Euler step from $t = h$ down to $t = 0$ lands
       exactly on $\pm a$ from any point where the $\tanh$ is saturated.
       Which part of the flow, then, limits a fixed-step solver, and at which
       times?
    1. The floor is
       $C = \mathbb{E}\_t \mathbb{E}\_x \textrm{Var}(x\_0 \mid x\_t)/t^2$ with
       $\textrm{Var}(x\_0 \mid x\_t = x) = a^2 \mathrm{sech}^2\big((1 - t)\\, a x/t^2\big)$.
       Show that $C \le a^2 + 1$. Then explain why the times near $t = 0$
       contribute almost nothing to $C$ although the conditional velocity
       $(x - x\_0)/t$ is unbounded there. Use the fact that the density of
       $x\_t$ near $0$ is of order $e^{-(1 - t)^2 a^2/2t^2}/t$.

1. <a id="ex_mdl-flow-matching-transport-kinetic-energy" name="ex_mdl-flow-matching-transport-kinetic-energy"></a>**Kinetic energy of Gaussian paths.**
    1. Show that if $p\_t = \mathcal{N}(0, s\_t^2)$ in one dimension, the
       velocity $u\_t(x) = (\dot{s}\_t/s\_t)\\, x$ satisfies the continuity
       equation, and that its kinetic energy is $\int\_0^1 \dot{s}\_t^2\\, dt$.
       Why does a Gaussian cloud need no other velocity?
    1. For data $\mathcal{N}(0, 4)$ and noise $\mathcal{N}(0, 1)$, write
       down $s\_t$ for the three flows of the cell: the straight flow of the
       sorted pairing, the marginal flow of straight segments under the
       independent pairing, and the cosine path. Show that the first two
       kinetic energies are exactly $1$ and $5 - \pi$.
    1. Repeat the independent pairing for data $\mathcal{N}(0, 1)$. Show
       that its marginal flow has kinetic energy $2 - \pi/2 \approx 0.43$
       although $W\_2^2 = 0$. Which pairing costs nothing, and what is its
       flow?

1. <a id="ex_mdl-flow-matching-transport-reflow-two-points" name="ex_mdl-flow-matching-transport-reflow-two-points"></a>[code] **One reflow round on two points.** Take data $\pm a$, noise
   $\mathcal{N}(0, 1)$, the independent pairing, and the marginal flow
   [Eq. 38.7.6](#eq_mdl-two-point-velocity) of the two-point example.
    1. Using the order-preservation proposition of
       [Order Preservation on the Line](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#subsec_mdl-flow-order) and symmetry, show that
       the flow map from $t = 1$ to $t = 0$ is
       $\epsilon \mapsto a \mathrm{sign}(\epsilon)$, so one reflow
       round produces the sorted pairing.
    1. Show that its cost is $a^2 - 2a\sqrt{2/\pi} + 1$, about $1.81$ for
       $a = 2$, against $a^2 + 1 = 5$ for the independent pairing, and
       explain why this cost is $W\_2^2$.
    1. Show that the reflowed segments $(1 - t)\\, a \mathrm{sign}(\epsilon) + t\\, \epsilon$
       never cross, so that the floor of the second round is $C = 0$, and
       write down its field. Is one Euler step of it exact?
    1. Integrate the closed-form field with RK4 from $20{,}000$ Gaussian
       draws at $t = 1$ down to $t = 10^{-3}$ (the slope of the field grows
       like $1/t$, so stop short of $0$), and check the endpoints and the
       cost.
    1. The floor of the independent pairing is $C \approx 2.03$ for $a = 2$.
       Compute it by quadrature from the formula in part (d) of Exercise
       [Late decisions](#ex_mdl-flow-matching-transport-late-decisions), and find the
       time above which $99\\%$ of it is collected. Check the bound
       $\mathbb{E}\\|\mathbf{Z}\_1 - \mathbf{Z}\_0\\|^2 \le \mathbb{E}\\|\mathbf{X}\_1 - \mathbf{X}\_0\\|^2 - C$ of the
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
       marginal field still carries $p\_1$ to $p\_0$.
    1. Explain why the batch pairing is not an optimal coupling of the two
       distributions, and what happens as the block size grows. Which of
       the two re-pairing methods needs a trained model, and which inherits
       its errors?

1. <a id="ex_mdl-flow-matching-transport-target-conditioning" name="ex_mdl-flow-matching-transport-target-conditioning"></a>**Conditioning of prediction targets.** Take the Gaussian path
   [Eq. 38.7.4](#eq_mdl-gaussian-path) with one-dimensional data
   $x\_0 \sim \mathcal{N}(0, 1)$ and the cosine path.
    1. Compute, as functions of $t$, the variances of the sampled training
       targets in [Table: Network targets on a Gaussian path](#tab_mdl-score-noise-velocity): the conditional
       score $-\epsilon/\sigma\_t$, the noise $\epsilon$, the clean point
       $x\_0$, the velocity $\dot{\alpha}\_t x\_0 + \dot{\sigma}\_t \epsilon$,
       and the $\mathbf{v}$-target $\alpha\_t \epsilon - \sigma\_t x\_0$.
       Which blow up, and at which end of the path?
    1. A network trained on the noise outputs $\hat{\epsilon}$ with error
       $\delta$. Show that the implied clean point
       $(x - \sigma\_t \hat{\epsilon})/\alpha\_t$ carries the error
       $\sigma\_t \delta/\alpha\_t$, and that the noise implied by a clean-point
       prediction with error $\delta$ carries $\alpha\_t \delta/\sigma\_t$.
       At which end of the path is each amplified?
    1. Show that on the cosine path the velocity target equals $\pi/2$
       times the $\mathbf{v}$-target, so that $\mathbf{v}$-prediction is velocity prediction,
       and that the velocity implied by a noise prediction carries the error
       $\pi\delta/(2\alpha\_t)$. Which parameterizations keep the error bounded
       at both ends?
    1. The conversions of [Table: Network targets on a Gaussian path](#tab_mdl-score-noise-velocity) hold for
       any data. Check [Eq. 38.7.5](#eq_mdl-score-velocity) numerically on the
       mixture $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$
       on the cosine path at $t = 0.4$. On a grid of points $x$, compute the
       marginal velocity once as the posterior mean of
       $\dot{\alpha}\_t x\_0 + \dot{\sigma}\_t \epsilon$, weighting each
       component by its posterior probability, and once from the score of
       the noised mixture. The two should agree to rounding error. Which
       numbers in the computation change when the mixture weights become
       $0.8$ and $0.2$, and which do not?

1. <a id="ex_mdl-flow-matching-transport-reflow-fixed-points" name="ex_mdl-flow-matching-transport-reflow-fixed-points"></a>**Reflow preserves marginals and can stall.**
    1. Prove part (i) of the reflow proposition in detail for the straight
       path, whose conditional laws are point masses. For a smooth test
       function $\varphi$ with compact support, show that
       $\frac{d}{dt}\mathbb{E}\\,\varphi(\mathbf{X}\_t) = \mathbb{E}\big[\nabla\varphi(\mathbf{X}\_t) \cdot \mathbf{u}\_t(\mathbf{X}\_t)\big]$,
       which is the continuity equation in weak form. Where is the tower
       property used, and where the Lipschitz hypothesis?
    1. Let $\pi\_k$ be the pairing after $k$ rounds. Show that
       $\mathbb{E}\_{\pi\_k}\\|\mathbf{x}\_1 - \mathbf{x}\_0\\|^2$ is non-increasing
       and bounded below by $W\_2^2$, hence convergent.
    1. Show that if a round changes nothing, $\pi\_{k+1} = \pi\_k$, then $C = 0$
       for $\pi\_k$. Identify the fixed point in one dimension.
    1. In two dimensions pair each $\mathbf{x}\_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
       with $\mathbf{R}\mathbf{x}\_0$, where $\mathbf{R}$ is the quarter-turn
       rotation. Show that the segments
       $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}\_0$ never cross
       (the matrix is invertible for every $t$, because its eigenvalues are
       $(1 - t) \pm \mathrm{i}\\, t$), so that $C = 0$ and reflow changes
       nothing, while the cost is
       $\mathbb{E}\\|\mathbf{R}\mathbf{x}\_0 - \mathbf{x}\_0\\|^2 = 4$ against
       $W\_2^2 = 0$. For which matrices $\mathbf{A}$ is the linear map
       $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ the gradient of a convex
       function, and hence an optimal pairing of
       $\mathcal{N}(\mathbf{0}, \mathbf{I})$ with its image?

1. <a id="ex_mdl-flow-matching-transport-stochastic-sampler" name="ex_mdl-flow-matching-transport-stochastic-sampler"></a>[code] **A stochastic sampler for a flow-matching model.** ●
    1. On the straight path $\alpha\_t = 1 - t$, $\sigma\_t = t$, invert
       [Eq. 38.7.5](#eq_mdl-score-velocity) to get
       $\nabla \log p\_t(\mathbf{x}) = -\big(\mathbf{x} + (1 - t)\\, \mathbf{u}\_t(\mathbf{x})\big)/t$.
    1. Show that for every $g \ge 0$ the SDE
       $d\mathbf{X} = \big[\mathbf{u}\_t(\mathbf{X}) - \tfrac12 g^2 \nabla \log p\_t(\mathbf{X})\big] dt + g\\, d\bar{\mathbf{W}}$,
       integrated from $t = 1$ down to $t = 0$ with a Brownian motion
       $\bar{\mathbf{W}}$ that runs backward in time, has the marginals
       $p\_t$. Substitute $\tau = 1 - t$, write the Fokker–Planck equation in
       $\tau$, and use $\nabla \cdot (p \nabla \log p) = \Delta p$. Why does
       the score term enter with a minus sign here? A trained velocity field
       therefore defines a family of stochastic samplers.
    1. Implement the sampler with Euler–Maruyama for the trained two-moons
       field, with $g \in \\{0, \tfrac12, 1\\}$ and $K \in \\{8, 32, 128\\}$
       steps. Evaluate the score at $t = 1, 1 - 1/K, \ldots, 1/K$ only,
       because it is singular at $t = 0$, and report the squared energy
       distance of each run. Which $g$
       needs the fewest steps for a given quality, and does noise help at
       $K = 8$?
    1. Repeat for the reflowed field. Explain, from the straightness of its
       trajectories, why no one-step stochastic sample can match its one-step
       deterministic sample.

[Discussions](https://d2l.discourse.group/t/36869)

