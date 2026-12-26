# Diffusion Models — Part 1 of 4

Part 1 of 4 of [Diffusion Models](23_chapter_diffusion-models.md).

## Denoising and the Score <a id="sec_diffusion-denoising" name="sec_diffusion-denoising"></a>

A network trained by squared error learns the conditional expectation of its target given its input ([Section 16.7](22_chapter_generative-adversarial-networks-03-adversarial-losses-beyond-gans.md#sec_gan_beyond)). When we corrupt a clean data point $\mathbf{x}\_0 \sim p$ with isotropic Gaussian noise $\sigma \boldsymbol\epsilon$ to form $\tilde{\mathbf{x}} = \mathbf{x}\_0 + \sigma \boldsymbol\epsilon$, the optimal least-squares denoiser is therefore the posterior mean $\mathbb{E}[\mathbf{x}\_0 \mid \tilde{\mathbf{x}}]$. By *Tweedie's formula* (Robbins, 1956; Miyasawa, 1961; Efron, 2011), this posterior mean is directly determined by the gradient of the log-density of the noised data, $\nabla\_{\tilde{\mathbf{x}}} \log p\_\sigma(\tilde{\mathbf{x}})$, known as the *score* function. Moreover, Vincent (2011) showed that regressing a network onto the score of the Gaussian perturbation kernel fits $\nabla\_{\tilde{\mathbf{x}}} \log p\_\sigma(\tilde{\mathbf{x}})$ without requiring access to the underlying data density $p$.

Learning the score rather than the density itself sidesteps the intractable normalizing constant required by energy-based models, while still providing the vector field needed to generate samples via gradient-based MCMC such as Langevin dynamics. In this section, we first introduce a two-dimensional Gaussian mixture on which the density, score, and posterior mean are exact at every noise level. We use this benchmark to verify Tweedie's formula, examine why a score model trained at any single noise level $\sigma$ cannot simultaneously resolve local mode structure and global mode weights, and finally apply single-level denoising to Fashion-MNIST images.

<a id="denoising-denoising-score-matching" name="denoising-denoising-score-matching"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="denoising-denoising-and-the-score-1" name="denoising-denoising-and-the-score-1"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

### The Running Example <a id="the-running-example" name="the-running-example"></a>

We want one distribution on which every quantity of the chapter is exact at every noise level, so that each learned field and sampler can be checked against the truth. A mixture of Gaussians in the plane will do. Ours has three components with means $(-2.5, -1.5)$, $(2.5, -1.5)$ and $(0, 2.5)$, mixture weights $\pi\_k = 0.5, 0.3, 0.2$, and a common standard deviation $s = 0.5$ per coordinate. The modes are far apart compared with their width, so the density has deep valleys between them, and the unequal weights give a sampler something to get wrong.

The *score* of a density $p$ is the gradient of its logarithm, $\nabla \log p(\mathbf{x})$, a vector field that points in the direction in which the density grows fastest. For the mixture $p(\mathbf{x}) = \sum\_k \pi\_k\\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu\_k, s^2\mathbf{I})$ it reads

$$
\begin{aligned}
\nabla \log p(\mathbf{x}) &= \sum\_k r\_k(\mathbf{x})\\, \frac{\boldsymbol\mu\_k - \mathbf{x}}{s^2}, \\
r\_k(\mathbf{x}) &= \frac{\pi\_k\\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu\_k, s^2\mathbf{I})}{p(\mathbf{x})}.
\end{aligned}
$$

<p align="right">(17.1.1)</p>

<a id="eq_diffusion-mixture-score" name="eq_diffusion-mixture-score"></a>

Each component pulls the point toward its own mean, and the pulls are averaged with the *responsibilities* $r\_k(\mathbf{x})$, the posterior probabilities that $\mathbf{x}$ was drawn from component $k$ (Figure: The score is the gradient of the log-density). The weights $\pi\_k$ enter only through the responsibilities. Near a mode one responsibility is close to one whatever the weights are, so the weights change the score only in the valleys, where few points lie. The remark looks harmless, but it will decide what a score model can learn.

![The score is the gradient of the log-density. Left: a bimodal density in one dimension (top) and its score (bottom), zero at both modes and at the valley between them. Right: the running example, with its density as shaded contours and its score field as arrows that point toward the modes (arrow lengths clipped).](img/mdl-diffusion-score-field.svg)

<a id="fig_diffusion-score-field" name="fig_diffusion-score-field"></a>

Noise keeps a mixture of Gaussians a mixture of Gaussians. Adding Gaussian noise of standard deviation $\sigma$ to a draw adds $\sigma^2$ to the variance of each component, so $s^2$ becomes $s^2 + \sigma^2$, and the density, score and posterior mean have closed forms at every noise level. The class below evaluates all three; its argument `alpha`, a scale on the clean point, stays at one until the next section.

<a id="denoising-the-running-example-1" name="denoising-the-running-example-1"></a>

```python
class GaussianMixture:  #@save
    """A mixture of isotropic Gaussians, exact at every noise level."""
    def __init__(self, means, weights, std, device=None):
        self.means = torch.tensor(means, dtype=torch.float32, device=device)
        self.weights = torch.tensor(weights, dtype=torch.float32,
                                    device=device)
        self.std = std

    @staticmethod
    def three_modes(device=None):
        """The chapter's running example, with mode weights 0.5/0.3/0.2."""
        return GaussianMixture([[-2.5, -1.5], [2.5, -1.5], [0.0, 2.5]],
                               [0.5, 0.3, 0.2], 0.5, device)

    def sample(self, n):
        """n draws from the mixture."""
        k = torch.multinomial(self.weights, n, replacement=True)
        return self.means[k] + self.std * torch.randn(
            n, self.means.shape[1], device=self.means.device)

    def _modes(self, x, alpha, sigma):
        """Per-mode log densities, offsets x - alpha mu_k, variances, alpha."""
        a, s = (torch.as_tensor(v, dtype=x.dtype, device=x.device)
                .reshape(-1, 1, 1) for v in (alpha, sigma))
        var = (a * self.std) ** 2 + s ** 2
        r = x[:, None] - a * self.means
        log_p = (torch.log(self.weights) - (r ** 2).sum(-1) / (2 * var[..., 0])
                 - x.shape[1] / 2 * torch.log(2 * torch.pi * var[..., 0]))
        return log_p, r, var, a

    def log_prob(self, x, alpha=1.0, sigma=0.0):
        """log p(x) for x = alpha x0 + sigma eps."""
        return torch.logsumexp(self._modes(x, alpha, sigma)[0], 1)

    def score(self, x, alpha=1.0, sigma=0.0):
        """The gradient of log p(x) for x = alpha x0 + sigma eps."""
        log_p, r, var, _ = self._modes(x, alpha, sigma)
        return -(torch.softmax(log_p, 1)[..., None] * r / var).sum(1)

    def posterior_mean(self, x, alpha, sigma):
        """E[x0 | x]; finite at alpha = 0 and at sigma = 0."""
        log_p, r, var, a = self._modes(x, alpha, sigma)
        return (torch.softmax(log_p, 1)[..., None]
                * (self.means + a * self.std ** 2 / var * r)).sum(1)
```

Throughout the chapter, samplers on this mixture are judged by the same yardsticks: the mean negative log-likelihood of their points under the true density, and three numbers from `summary`. The *mode weights* count each point at its nearest mean. The *strays* are the fraction of points farther than $3s = 1.5$ from every mean. The *spread* is the mean squared distance of the remaining points to their nearest mean; since it ignores the strays, it can never exceed $(3s)^2 = 2.25$, and a sampler that is far too wide shows up mainly as strays.

<a id="denoising-the-running-example-3" name="denoising-the-running-example-3"></a>

```python
@d2l.add_to_class(GaussianMixture)  #@save
def nll(self, x):
    """Mean negative log-likelihood of clean points, in nats."""
    return -self.log_prob(x).mean()

@d2l.add_to_class(GaussianMixture)  #@save
def summary(self, x):
    """Mode weights by nearest mean, stray fraction, spread of the rest."""
    d2 = ((x[:, None] - self.means) ** 2).sum(-1)
    near, k = d2.min(1)
    inside = near < (3 * self.std) ** 2
    weights = torch.bincount(k, minlength=len(self.weights)) / len(x)
    return dict(weights=[round(w, 3) for w in weights.tolist()],
                stray=round(1 - inside.float().mean().item(), 4),
                spread=round(near[inside].mean().item(), 3))
```

To compare 2D point clouds visually alongside these numerical summaries,
`scatter_panels` plots one or more sample sets side by side on shared axes
(optionally overlaying a reference dataset `data` in light gray):

<a id="denoising-the-running-example-2" name="denoising-the-running-example-2"></a>

```python
def scatter_panels(samples, titles=None, data=None, lim=4.5,  #@save
                   size=3.0):
    """Scatter 2-D point sets side by side on equal, shared axes."""
    _, axes = d2l.plt.subplots(1, len(samples), squeeze=False,
                               figsize=(size * len(samples), size))
    for i, (ax, pts) in enumerate(zip(axes[0], samples)):
        if data is not None:
            ax.scatter(*d2l.numpy(data).T, s=2, c='lightgray')
        ax.scatter(*d2l.numpy(pts).T, s=2)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal')
        if titles:
            ax.set_title(titles[i])
    return axes[0]
```

What should a perfect sampler print? The weights $0.5$, $0.3$ and $0.2$, up to sampling noise. In two dimensions the squared distance of a Gaussian draw from its mean is exponentially distributed with mean $2s^2 = 0.5$, so a fraction $e^{-(3s)^2/(2s^2)} = e^{-4.5} \approx 1\\%$ of the points stray, and the spread of the rest is a little below $0.5$. We check this on 2,000 draws, the training set of the section's two-dimensional experiments.

<a id="denoising-the-running-example-4" name="denoising-the-running-example-4"></a>

```python
torch.manual_seed(0)
mix = d2l.GaussianMixture.three_modes()
data = mix.sample(2000)
print(mix.summary(data), f'NLL {mix.nll(data):.3f}')
d2l.scatter_panels([data], ['2,000 draws']);
```

The draws print what we predicted. These are the values every sampler on the mixture aims for. The negative log-likelihood needs a word of care. About $2.5$ nats per point is the entropy of the mixture: no density model scores fresh data lower on average, and the points of a correct sampler score about this much under $p$. For a sampler it is a target, not a bound to beat: points crowded at the modes score less, and points in the valleys more.

### The Optimal Denoiser <a id="the-optimal-denoiser" name="the-optimal-denoiser"></a>

The regression of the opening has two natural targets, the clean point and a vector that points to it. The identity that links their minimizers is the most important result of this section.

#### Noise and the Regression Target <a id="noise-and-the-regression-target" name="noise-and-the-regression-target"></a>

Pick a noise level $\sigma \gt  0$, draw a clean point $\mathbf{x}\_0 \sim p$ and standard Gaussian noise $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, and form the noisy point $\tilde{\mathbf{x}} = \mathbf{x}\_0 + \sigma \boldsymbol\epsilon$. Its density $p\_\sigma$ is the data density blurred by a Gaussian of width $\sigma$, positive and smooth everywhere even when $p$ is not. A denoiser $D$ is trained to minimize $\mathbb{E}\\|D(\tilde{\mathbf{x}}) - \mathbf{x}\_0\\|^2$. Squared error is minimized by the conditional mean of the target given the input, the fact recalled at the start of this section ([Section 16.7](22_chapter_generative-adversarial-networks-03-adversarial-losses-beyond-gans.md#sec_gan_beyond)), so the optimal denoiser is the *posterior mean* $\mathbb{E}[\mathbf{x}\_0 \mid \tilde{\mathbf{x}}]$: the average of the clean points that could have produced $\tilde{\mathbf{x}}$, each weighted by how likely it is to have done so.

The same regression can aim at a different target. Given the clean point, the noisy point is Gaussian around it, and the score of this conditional density is

$$
\nabla\_{\tilde{\mathbf{x}}} \log p\_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}\_0)
= \frac{\mathbf{x}\_0 - \tilde{\mathbf{x}}}{\sigma^2}
= -\frac{\boldsymbol\epsilon}{\sigma},
$$

<p align="right">(17.1.2)</p>

<a id="eq_diffusion-conditional-score" name="eq_diffusion-conditional-score"></a>

a vector pointing from the noisy point back to the clean one. *Denoising score matching* regresses a vector field $\mathbf{s}\_{\boldsymbol\theta}$ onto it (Vincent, 2011):

$$
\begin{aligned}
J\_{\mathrm{DSM}}(\boldsymbol\theta)
&= \tfrac12\\, \mathbb{E}\_{\mathbf{x}\_0, \boldsymbol\epsilon}
\Big\\| \mathbf{s}\_{\boldsymbol\theta}(\mathbf{x}\_0 + \sigma \boldsymbol\epsilon) + \frac{\boldsymbol\epsilon}{\sigma} \Big\\|^2.
\end{aligned}
$$

<p align="right">(17.1.3)</p>

<a id="eq_diffusion-dsm" name="eq_diffusion-dsm"></a>

The minimizer is again a conditional mean, now of the conditional score, and Vincent's theorem identifies it: *the score of the noised data is the posterior mean of the conditional score*,

$$
\mathbb{E}\Big[ -\frac{\boldsymbol\epsilon}{\sigma} \\,\Big|\\, \tilde{\mathbf{x}} \Big] = \nabla \log p\_\sigma(\tilde{\mathbf{x}}).
$$

<p align="right">(17.1.4)</p>

<a id="eq_diffusion-posterior-mean-score" name="eq_diffusion-posterior-mean-score"></a>

The proof is two lines of Bayes' rule. The noisy density is the clean one blurred by the noise, $p\_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}\_0)\\, p\_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}\_0)\\, d\mathbf{x}\_0$. Differentiate under the integral, write the gradient of the kernel as the kernel times the gradient of its logarithm, and divide by $p\_\sigma(\tilde{\mathbf{x}})$:

$$
\begin{aligned}
\nabla \log p\_\sigma(\tilde{\mathbf{x}})
&= \int \frac{p(\mathbf{x}\_0)\\, p\_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}\_0)}{p\_\sigma(\tilde{\mathbf{x}})}\\, \nabla\_{\tilde{\mathbf{x}}} \log p\_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}\_0)\\, d\mathbf{x}\_0.
\end{aligned}
$$

The fraction is Bayes' rule for the posterior $p(\mathbf{x}\_0 \mid \tilde{\mathbf{x}})$, so the right-hand side is the posterior mean of the conditional score, which is [Eq. 17.1.4](#eq_diffusion-posterior-mean-score). Nothing in the two lines used that the noise is Gaussian; the conditions under which the gradient may move inside the integral are in [Denoising Score Matching](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-denoising-score-matching).

The regression on per-pair targets therefore fits the score of $p\_\sigma$, which we never wrote down. This is the reason the chapter can train generators by regression at all: we cannot evaluate the score of the data, but we can evaluate the score of the noise we added ourselves.

#### Tweedie's Formula <a id="tweedie-s-formula" name="tweedie-s-formula"></a>

The two regressions, onto the clean point and onto $-\boldsymbol\epsilon/\sigma$, have targets related by the map $\mathbf{x}\_0 \mapsto (\mathbf{x}\_0 - \tilde{\mathbf{x}})/\sigma^2$, which is affine once $\tilde{\mathbf{x}}$ is given, so their minimizers, two conditional means, are related by the same map. Solving for the posterior mean gives *Tweedie's formula* (Efron, 2011),

$$
\mathbb{E}[\mathbf{x}\_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\\, \nabla \log p\_\sigma(\tilde{\mathbf{x}}).
$$

<p align="right">(17.1.5)</p>

<a id="eq_diffusion-tweedie" name="eq_diffusion-tweedie"></a>

The best denoiser takes one step of size $\sigma^2$ up the score of the noisy density (Figure: Tweedie's formula for the mixture…). A denoiser, a score and a noise predictor are therefore three ways of writing one posterior mean:

$$
\begin{aligned}
\hat{\mathbf{x}}\_0(\tilde{\mathbf{x}}) &= \tilde{\mathbf{x}} + \sigma^2\\, \hat{\mathbf{s}}(\tilde{\mathbf{x}}), \\
\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}}) &= \frac{\tilde{\mathbf{x}} - \hat{\mathbf{x}}\_0(\tilde{\mathbf{x}})}{\sigma} = -\sigma\\, \hat{\mathbf{s}}(\tilde{\mathbf{x}}).
\end{aligned}
$$

<p align="right">(17.1.6)</p>

<a id="eq_diffusion-three-predictions" name="eq_diffusion-three-predictions"></a>

A network trained to output any one of the three gives the other two.

The smallest case shows what the step does. Let the data be Gaussian, $\mathcal{N}(\boldsymbol\mu, v\mathbf{I})$. Then $p\_\sigma = \mathcal{N}(\boldsymbol\mu, (v + \sigma^2)\mathbf{I})$ has the score $-(\tilde{\mathbf{x}} - \boldsymbol\mu)/(v + \sigma^2)$, and Tweedie's formula gives

$$
\mathbb{E}[\mathbf{x}\_0 \mid \tilde{\mathbf{x}}] = \boldsymbol\mu + \frac{v}{v + \sigma^2}\\, (\tilde{\mathbf{x}} - \boldsymbol\mu).
$$

The denoiser shrinks the noisy offset from the mean by the factor $v/(v + \sigma^2)$, and the posterior variance per coordinate is $v\sigma^2/(v + \sigma^2)$. With $v = s^2 = 0.25$ and $\sigma = 0.3$ the factor is $0.74$, and the squared error per coordinate falls from $\sigma^2 = 0.09$ to $0.066$. Away from the valleys the posterior mean of the running example is this shrinkage toward the nearest mean, so over the two coordinates of a point denoising should lower the squared error from $0.18$ to about $0.13$.

#### A Trained Score <a id="a-trained-score" name="a-trained-score"></a>

Does a learned score reach this best denoiser? To find out we need a network, and the chapter uses one small MLP for all its two-dimensional experiments. Besides the point it reads sines and cosines of the noise level (from the next section on, of a time $t \in [0, 1]$ along a path from data to noise). Here the level is fixed and these features do nothing. From the next section on, one network serves every level and must tell nearby levels apart, so the frequencies run from 1 to 64 radians per unit of $t$, and the fastest features complete about ten periods on $[0, 1]$. The positional encodings of [Section 10.4](16_chapter_attention-02-positional-information.md#sec_positional-information), built for integer token positions in the thousands, would be nearly constant or linear on this interval. The few-step generators of [Section 17.8](23_chapter_diffusion-models-04-latent-diffusion-and-transformers.md#sec_diffusion-few-step) lower the frequencies again, for a reason given there.

<a id="denoising-noise-and-the-regression-target" name="denoising-noise-and-the-regression-target"></a>

```python
def time_embedding(t, dim, freqs=(1.0, 64.0)):  #@save
    """Sines and cosines of t at dim / 2 frequencies, geometric from freqs[0]
    to freqs[1] radians per unit of t (t in [0, 1])."""
    f = torch.exp(torch.linspace(math.log(freqs[0]), math.log(freqs[1]),
                                 dim // 2, device=t.device))
    args = t.float()[:, None] * f
    return torch.cat([args.sin(), args.cos()], 1)

class TimeMLP(nn.Module):  #@save
    """An MLP on a point x and the time features of one or more times;
    time_freqs: see time_embedding."""
    def __init__(self, hidden=256, depth=3, *, dim=2, num_times=1,
                 time_dim=64, time_freqs=(1.0, 64.0)):
        super().__init__()
        self.time_dim, self.time_freqs = time_dim, time_freqs
        self.embed = d2l.make_mlp([time_dim * num_times, hidden, hidden],
                                  nn.SiLU())
        self.inp = nn.Linear(dim, hidden)
        self.body = nn.Sequential(  # depth layers, each after a SiLU
            nn.SiLU(), d2l.make_mlp([hidden] * depth + [dim], nn.SiLU()))

    def forward(self, x, *ts):
        feats = [time_embedding(t, self.time_dim, self.time_freqs) for t in ts]
        return self.body(self.inp(x) + self.embed(torch.cat(feats, 1)))
```

One training loop serves the whole chapter: Adam on a fresh minibatch with fresh noise at every step. It also keeps an exponential moving average (EMA) of the weights, which matters from [Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images) on; its docstring lists the other options.

<a id="gaussian-paths-experiments-on-the-running-example" name="gaussian-paths-experiments-on-the-running-example"></a>

```python
def train_regression(model, loss_fn, batch_fn, num_steps, *,  #@save
                     lr=1e-3, cosine=False, ema_half_life=1000,
                     compiled=True):
    """Adam on loss_fn(model, batch_fn()) -> (model, EMA model, losses).

    The learning rate is constant or, with cosine=True, decays to zero along
    a cosine. The EMA model averages the weights (d2l.EMA): the weights of
    ema_half_life updates ago count half as much as the current ones. On a
    GPU, Adam is fused into one kernel and, with compiled=True, the loss and
    its gradient run as CUDA graphs: the networks of this chapter are so
    small that launching their kernels one at a time would cost more time
    than running them."""
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=lr, fused=params[0].is_cuda)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, num_steps)
             if cosine else None)
    if compiled and params[0].is_cuda:  # loss and gradient as CUDA graphs
        loss_fn = torch.compile(loss_fn, mode='reduce-overhead',
                                dynamic=False)
    ema, losses = d2l.EMA(model, ema_half_life), []
    for _ in range(num_steps):
        loss = loss_fn(model, batch_fn())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched:
            sched.step()
        ema.update(model)
        losses.append(loss.detach().clone())  # the graph reuses its output
    return model, ema.model, torch.stack(losses)
```

For the mixture, a network with two hidden layers of 128 units minimizes [Eq. 17.1.3](#eq_diffusion-dsm) for 2,000 steps, each on 256 of the 2,000 training points with fresh noise, and we keep the trained score as a function of the point alone.

<a id="denoising-noise-and-the-regression-target-1" name="denoising-noise-and-the-regression-target-1"></a>

```python
def dsm_loss(net, x, sigma):
    """Denoising score matching at one noise level: regress onto -eps/sigma."""
    eps = torch.randn_like(x)
    s = net(x + sigma * eps, torch.full((len(x),), sigma))
    return 0.5 * ((s + eps / sigma) ** 2).sum(1).mean()

def fit_score(data, sigma, seed=1, num_steps=2000):
    """Train a score network at one noise level and return it as a function."""
    torch.manual_seed(seed)
    batch_fn = lambda: data[torch.randint(0, len(data), (256,))]
    net, _, _ = d2l.train_regression(
        d2l.TimeMLP(128, 2), lambda net, x: dsm_loss(net, x, sigma),
        batch_fn, num_steps)
    return lambda x: net(x, torch.full((len(x),), sigma)).detach()
```

At $\sigma = 0.3$ we noise 20,000 fresh points and compare three guesses of the clean point: the noisy point itself, the exact posterior mean, and Tweedie's step with the trained score.

<a id="denoising-tweedie-s-formula" name="denoising-tweedie-s-formula"></a>

```python
sigma = 0.3
score = fit_score(data, sigma)
x0 = mix.sample(20000)
xt = x0 + sigma * torch.randn_like(x0)
exact = mix.posterior_mean(xt, 1.0, sigma)
for name, x0_hat in (('noisy point', xt), ('posterior mean', exact),
                     ('Tweedie, trained score', xt + sigma ** 2 * score(xt))):
    print(f'{name}: squared error {((x0_hat - x0) ** 2).sum(1).mean():.4f}')
```

The exact posterior mean lowers the squared error from $0.18$ to about $0.13$, as the Gaussian case predicted, and Tweedie's step with the trained score comes within about one percent of it. After 2,000 steps on 2,000 points the network is a nearly optimal denoiser, and therefore a usable score.

As a score it is a little less good than that sounds. The score enters the denoiser multiplied by $\sigma^2 = 0.09$, and in expectation the excess error of Tweedie's step over the posterior mean is exactly $\sigma^4$ times the mean squared error of the score; the cross term vanishes because the error of the posterior mean averages to zero given $\tilde{\mathbf{x}}$. The gap of about $0.001$ thus stands for a score error $\tfrac12\mathbb{E}\\|\hat{\mathbf{s}} - \nabla \log p\_\sigma\\|^2$ of about $0.06$. A denoiser can look nearly perfect while its score is visibly off, and the score is what a sampler follows.

#### Scores and Normalizers <a id="scores-and-normalizers" name="scores-and-normalizers"></a>

Why learn a score rather than a density? A network with a scalar output $E\_{\boldsymbol\theta}$, called the *energy*, defines a density through an *energy-based model*,

$$
p\_{\boldsymbol\theta}(\mathbf{x}) = \frac{\exp(-E\_{\boldsymbol\theta}(\mathbf{x}))}{Z\_{\boldsymbol\theta}},
\qquad
Z\_{\boldsymbol\theta} = \int \exp(-E\_{\boldsymbol\theta}(\mathbf{x}))\\, d\mathbf{x}.
$$

<p align="right">(17.1.7)</p>

<a id="eq_diffusion-ebm" name="eq_diffusion-ebm"></a>

The normalizer is what makes learning meaningful: since the total mass is fixed, raising the density on the training points lowers it elsewhere. Unfortunately $Z\_{\boldsymbol\theta}$ is an integral over the whole input space that changes with every update, and the gradient of the log-likelihood contains $\nabla\_{\boldsymbol\theta} \log Z\_{\boldsymbol\theta} = -\mathbb{E}\_{p\_{\boldsymbol\theta}}[\nabla\_{\boldsymbol\theta} E\_{\boldsymbol\theta}]$, an expectation that has to be estimated by sampling from the model, in practice with a Markov chain. The score does not see $Z\_{\boldsymbol\theta}$ at all, because $Z\_{\boldsymbol\theta}$ does not depend on $\mathbf{x}$: $\nabla\_{\mathbf{x}} \log p\_{\boldsymbol\theta} = -\nabla\_{\mathbf{x}} E\_{\boldsymbol\theta}$.

A field $\mathbf{s}$ is compared with the data by the *Fisher divergence*, the mean squared distance between the two fields where the data lie:

$$
D\_{\mathrm{F}}(p, \mathbf{s}) = \tfrac12\\, \mathbb{E}\_{\mathbf{x} \sim p} \big\\| \mathbf{s}(\mathbf{x}) - \nabla \log p(\mathbf{x}) \big\\|^2.
$$

<p align="right">(17.1.8)</p>

<a id="eq_diffusion-esm" name="eq_diffusion-esm"></a>

It contains the unknown data score, which *Hyvärinen's identity* (Hyvarinen, 2005) removes by integration by parts: up to a constant, $D\_{\mathrm{F}}$ equals $\mathbb{E}\_{p}[\tfrac12\\|\mathbf{s}\\|^2 + \nabla \cdot \mathbf{s}]$, an average over data with no normalizer and no chain ([Learning the Score](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-matching)). Its second term, $\nabla \cdot \mathbf{s}$, the trace of the Jacobian of $\mathbf{s}$, costs one backward pass per input dimension, too many for images. Denoising removes that cost as well: by Vincent's theorem, [Eq. 17.1.3](#eq_diffusion-dsm) is the Fisher divergence to $p\_\sigma$ up to a constant.

### Limits of a Single Noise Level <a id="limits-of-a-single-noise-level" name="limits-of-a-single-noise-level"></a>

A denoiser trained at one noise level gives the score of one blurred distribution, $p\_\sigma$. To sample $p$ we want the score of $p$, so the first question is which $\sigma$ to choose.

#### Choosing the Noise Level <a id="choosing-the-noise-level" name="choosing-the-noise-level"></a>

A small noise level has two problems. The first is statistical. For data with a smooth density, such as the running example, the target $-\boldsymbol\epsilon/\sigma$ grows like $1/\sigma$ while the score it averages to stays bounded, so at small $\sigma$ the target is mostly noise and the network fits it poorly. Even the exact score leaves the variance of the target around its conditional mean in the loss, and in $d$ dimensions this floor grows like $d/\sigma^2$ as $\sigma$ shrinks ([Denoising Score Matching](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-denoising-score-matching)). A denoising loss that levels off well above zero is therefore no sign of a bad network.

The second problem matters most for images, which are believed to lie near a low-dimensional set inside pixel space (Bengio et al., 2013). Let us take the extreme case of data on a line in the plane. Noise thickens the line into a band across which $p\_\sigma$ is a Gaussian of variance $\sigma^2$, so the score across the band is $-\tilde{x}\_2/\sigma^2$ at distance $\tilde{x}\_2$ from the line (Exercise [Data on a line](#ex_denoising-data-on-a-line)). Its slope, $-1/\sigma^2$, grows without bound as $\sigma \to 0$. Across the band the target $-\epsilon\_2/\sigma$ equals this score exactly, so the trouble is not noise there: the network must represent a field that turns into a cliff across the data set, while along it the targets are mostly noise.

A large noise level has the opposite problem. The regression is well conditioned, but its answer is the score of $p\_\sigma$, not of $p$. For one Gaussian component $\mathcal{N}(\boldsymbol\mu, s^2\mathbf{I})$ in $d$ dimensions the two scores are $-(\mathbf{x} - \boldsymbol\mu)/(s^2 + \sigma^2)$ and $-(\mathbf{x} - \boldsymbol\mu)/s^2$, and averaging the squared norm of their difference over $p$ gives the bias

$$
\begin{aligned}
\tfrac12\\, \mathbb{E}\_p \big\\| \nabla \log p\_\sigma - \nabla \log p \big\\|^2
&= \frac{d\\, \sigma^4}{2 s^2 (s^2 + \sigma^2)^2}.
\end{aligned}
$$

The bias grows like $\sigma^4$ at first. For $s = 0.5$ and $d = 2$ it is $0.0004$ at $\sigma = 0.05$, $0.28$ at $\sigma = 0.3$ and $2.6$ at $\sigma = 1$, and the well-separated mixture has nearly the same values. Divided by the size of the clean score, $\tfrac12 \mathbb{E}\_p\\|\nabla \log p\\|^2 = d/(2s^2)$, it becomes $(\sigma^2/(s^2 + \sigma^2))^2$, which depends only on $\sigma/s$. The smoothed score stays within $10\\%$ of the clean one, in root-mean-square terms, while $\sigma \lt  s/3 \approx 0.17$, so we should expect the bias to start to matter near there.

Between the two problems there should be a best level. We train a network at each of seven levels from $0.05$ to $1$, with two seeds, and estimate the Fisher divergence [Eq. 17.1.8](#eq_diffusion-esm) of each from the clean score on 20,000 test points, next to the bias of the exact smoothed score.

<a id="denoising-the-loss-floor-and-the-noise-level" name="denoising-the-loss-floor-and-the-noise-level"></a>

```python
sigmas, seeds = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0], (1, 2)
scores = {(sg, seed): fit_score(data, sg, seed)
          for seed in seeds for sg in sigmas}
x_test = mix.sample(20000)
target = mix.score(x_test)                     # the clean score
def score_error(score, x, target):
    return 0.5 * ((score(x) - target) ** 2).sum(1).mean().item()
learned = {seed: [score_error(scores[sg, seed], x_test, target)
                  for sg in sigmas] for seed in seeds}
bias = [score_error(lambda x: mix.score(x, 1.0, sg), x_test, target)
        for sg in sigmas]
for seed in seeds:
    print(f'trained, seed {seed}:', [round(e, 3) for e in learned[seed]])
print('exact smoothed: ', [round(e, 4) for e in bias])
d2l.plot(sigmas, [*learned.values(), bias], 'sigma',
         'error against the clean score', xscale='log', yscale='log',
         legend=[f'network, seed {seed}' for seed in seeds]
         + ['exact score of p_sigma'])
```

The learned error traces a U. To the right it follows the bias line, within about $0.1$ from $\sigma = 0.5$ on: the networks fit their blurred targets well, and the targets are wrong. To the left it rises again although the bias vanishes, because the targets are mostly noise, and the second seed changes some errors there by half or more. The best level lies between $\sigma = 0.1$ and $0.2$, a fifth to two fifths of the component width and around the $s/3$ of the bias rule, at an error of about $0.15$ to $0.25$. That is the rule for a single level: measure $\sigma$ in units of the scale of the data, and take it as small as the network can still fit.

#### Blindness to Mode Weights <a id="blindness-to-mode-weights" name="blindness-to-mode-weights"></a>

An error of $0.2$ in the Fisher divergence sounds small, but small compared with what? Compare the running example with its equal-weight copy. A model with these wrong weights loses $0.07$ nats of likelihood per point, their Kullback--Leibler divergence. Its score, however, differs from the true one only through the responsibilities in [Eq. 17.1.1](#eq_diffusion-mixture-score), which differ only in the valleys, where $p$ is nearly zero, so the Fisher divergence, an average under $p$, barely sees the difference.

We compute both divergences by quadrature on a $721 \times 721$ grid rather than by sampling, because the Fisher integrand lives in the valleys, where few Monte Carlo draws land, and then repeat the comparison with both mixtures blurred by the same noise.

<a id="denoising-blindness-to-mode-weights" name="denoising-blindness-to-mode-weights"></a>

```python
mix_eq = d2l.GaussianMixture(mix.means.tolist(), [1 / 3] * 3, mix.std)
g = torch.linspace(-9, 9, 721)
grid = torch.stack(torch.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
area = (g[1] - g[0]) ** 2                      # of one grid cell
for sigma in (0.0, 0.5, 1.0):
    log_p = mix.log_prob(grid, 1.0, sigma)
    diff = mix.score(grid, 1.0, sigma) - mix_eq.score(grid, 1.0, sigma)
    fisher = area * (log_p.exp() * 0.5 * (diff ** 2).sum(1)).sum()
    kl = area * (log_p.exp()
                 * (log_p - mix_eq.log_prob(grid, 1.0, sigma))).sum()
    print(f'sigma = {sigma}: Fisher divergence {fisher:.1e}, KL {kl:.3f} nats')
```

Between the clean mixtures the Fisher divergence is about $10^{-5}$, four orders of magnitude below the errors of the trained networks, none of which fell below $0.1$, while the KL divergence is $0.07$ nats. A score model trained near the clean data therefore cannot learn the weights: a field with the wrong weights fits as well as one with the right weights ([The Score and the Fisher Divergence](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-fisher-divergence); Exercise [Score blindness to mixing weights](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#ex_mdl-divergences-distances-score-blindness) of [Section 37.5](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-scores)). A score can be excellent near the data and still know nothing about how often each mode occurs.

Noise makes the weights visible. As $\sigma$ grows, the components spread into the valleys (Figure: The running example blurred by Gaussian noise of growing standard…), the responsibilities differ where $p\_\sigma$ has mass, and the Fisher divergence rises to about $10^{-3}$ at $\sigma = 0.5$ and $10^{-2}$ at $\sigma = 1$, while the KL divergence barely changes. Even at $\sigma = 1$ this Fisher divergence is more than ten times smaller than any error in the sweep, so noise alone does not make the weights easy to learn. What it changes first is that chains can cross the valleys.

![The running example blurred by Gaussian noise of growing standard deviation $\sigma$; crosses mark the component means. As $\sigma$ grows, the valleys between the modes fill in, until at $\sigma = 2$ a single broad bump remains.](img/mdl-diffusion-noise-ladder.svg)

<a id="fig_diffusion-noise-ladder" name="fig_diffusion-noise-ladder"></a>

#### Sampling with a Score <a id="sampling-with-a-score" name="sampling-with-a-score"></a>

A score is enough to draw samples, and the simplest way to do it is more than a century old. Paul Langevin wrote down an equation of this kind in 1908 for a particle in a fluid, pushed by a force and kicked at random by the molecules around it. In discrete form, *Langevin dynamics* starts from any point and repeats

$$
\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2}\\, \mathbf{s}(\mathbf{x}) + \sqrt{h}\\, \boldsymbol\xi,
\qquad \boldsymbol\xi \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

<p align="right">(17.1.9)</p>

<a id="eq_diffusion-langevin" name="eq_diffusion-langevin"></a>

with a small step size $h$. The drift moves the point up the log-density, and the noise keeps it from collapsing onto a mode. In the continuous-time limit, $p$ is the stationary distribution whenever $\mathbf{s} = \nabla \log p$ ([Sampling with a Score](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-langevin-sampling)), and a chain run long enough forgets its start. The discrete update is slightly off: for a Gaussian of variance $v$ its stationary variance is $v/(1 - h/(4v))$, a five percent excess for our components at $h = 0.05$. Nothing in the update refers to a density, so any vector field can drive it, including a trained one that is not the gradient of anything.

<a id="denoising-sampling-with-a-score" name="denoising-sampling-with-a-score"></a>

```python
@torch.no_grad()  #@save
def langevin(score_fn, x, step, num_steps):
    """Langevin steps x <- x + step / 2 * score + sqrt(step) * noise."""
    for _ in range(num_steps):
        x = x + step / 2 * score_fn(x) + step ** 0.5 * torch.randn_like(x)
    return x
```

We start 2,000 chains from $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$, so that each mode receives about a third of them, and run 2,000 steps at $h = 0.05$ with five fields: the exact score of $p$; the exact scores of $p\_\sigma$ at $\sigma = 1$ and at $\sigma = 0.3$, printed as `p_1` and `p_0.3`; and the two networks of the sweep trained at $\sigma = 0.3$, used as if they were the score of $p$. The exact field at $0.3$ is the one the networks were trained to imitate, so it tells us which of their behavior is the noise level's and which is their own.

With the exact score of $p$, should the chains end with the weights $0.5$, $0.3$ and $0.2$? They should, if 2,000 steps are long enough for a chain to forget its start. The chains at $\sigma = 1$ should sample $p\_\sigma$, whose components have variance $s^2 + \sigma^2 = 1.25$ per coordinate, five times that of $p$. The calculation for the perfect sampler, with $2 \cdot 1.25$ in place of $2s^2$, predicts $e^{-2.25/2.5} \approx 41\\%$ strays and a spread near $1$, only about twice the data's.

<a id="denoising-sampling-with-a-score-1" name="denoising-sampling-with-a-score-1"></a>

```python
torch.manual_seed(2)
x_init = 3 * torch.randn(2000, 2)
fields = {'p': mix.score,                     # exact scores of p, p_1, p_0.3
          'p_1': lambda x: mix.score(x, 1, 1),
          'p_0.3': lambda x: mix.score(x, 1, 0.3),
          'net 0.3, seed 1': scores[0.3, 1],   # trained at sigma = 0.3
          'net 0.3, seed 2': scores[0.3, 2]}
samples = [d2l.langevin(f, x_init, 0.05, 2000) for f in fields.values()]
print(f'{"start":>15}:', mix.summary(x_init))
print(f'{"data":>15}:', mix.summary(data))
for name, x in zip(fields, samples):
    print(f'{name:>15}:', mix.summary(x))
d2l.scatter_panels(samples, list(fields), data=data, size=2.3);
```

The exact score of $p$ drives every chain into a mode with the right local spread, but the mode weights remain at their initial values ($\approx 1/3$ each). Because the valleys between modes lie 10 to 12 nats above the modes in $-\log p$, the expected Kramers escape time is on the order of $10^6$ steps at $h = 0.05$ (Exercise [Escaping a mode](#ex_denoising-escaping-mode)); 2,000 steps cannot mix across modes. Conversely, at $\sigma = 1$ the noise fills the valleys, allowing the chains to mix and recover the true weights ($0.5, 0.3, 0.2$), but they sample the wide distribution $p\_1$ (with component variance $s^2 + \sigma^2 = 1.25$, yielding $\approx 41\\%$ strays and a spread near $1$).

The networks trained at $\sigma = 0.3$ approximate the score of $p\_{0.3}$ (component variance $0.34$, $\approx 4\\%$ strays, and spread $\approx 0.6$). Although the exact score of $p\_{0.3}$ barely mixes across its 7-to-9-nat barriers in 2,000 steps (shifting the heaviest mode by at most $0.03$), the learned networks move more mass between modes because their approximation errors in the data-sparse valleys create artificial drift channels.

Thus, a single noise level faces a fundamental trade-off: small $\sigma$ preserves sharp modes but traps chains and leaves the Fisher divergence blind to mode weights, whereas large $\sigma$ mixes rapidly across modes but samples a heavily smoothed density. [Section 17.2](#sec_diffusion-gaussian-paths) resolves this by annealing across all noise levels from coarse to fine.

### Denoising Images <a id="denoising-images" name="denoising-images"></a>

Does any of this survive outside the plane? Nothing in the denoising loss depends on the dimension of the data, so it applies to images unchanged. What we lose is the yardstick: the posterior mean of images cannot be computed, so we compare the network with the best denoiser we can compute, a linear one. We use Fashion-MNIST ([Section 3.2](08_chapter_linear-classification-01-softmax-regression.md#sec_fashion_mnist)) with pixel values scaled to $[-1, 1]$, loaded and shown by two small helpers, and noise of standard deviation $\sigma = 0.5$. The network is four $3 \times 3$ convolutions with 32 channels and SiLU activations, trained by the same loop as the score network for 600 steps with minibatches of 128 images and fresh noise for each. We train it twice, from two seeds, so that whatever it achieves comes with a second run beside it. It predicts the noise $\boldsymbol\epsilon$, so by [Eq. 17.1.6](#eq_diffusion-three-predictions) its output divided by $-\sigma$ is a score of the noisy images in $784$ dimensions, obtained without ever writing down a density, and $\tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ is the denoised image.

<a id="denoising-denoising-images" name="denoising-denoising-images"></a>

```python
def load_fashion_mnist_pm1(binary=False):  #@save
    """Fashion-MNIST (X, y, X_test, y_test), images in [-1, 1] or binary."""
    data, device = d2l.FashionMNIST(), d2l.try_gpu()  # on the GPU if any
    def prep(X):  # (n, 1, 28, 28) floats or (n, 28, 28) binary pixels
        return (X > 127).long() if binary else X[:, None].float() / 127.5 - 1
    return (prep(data.train.data).to(device), data.train.targets.to(device),
            prep(data.val.data).to(device), data.val.targets.to(device))

def show_gray(imgs, num_rows, num_cols, titles=None, scale=1.0):  #@save
    """Show images (n, 1, h, w) in [-1, 1], or binary (n, h, w), in gray."""
    imgs = imgs.detach().cpu()
    imgs = ((imgs[:, 0] + 1) / 2).clamp(0, 1) if imgs.is_floating_point() \
        else imgs.float()
    return d2l.show_images(imgs[..., None].expand(-1, -1, -1, 3), num_rows,
                           num_cols, titles, scale)
```

With those helpers in place, we load the $[-1, 1]$ Fashion-MNIST images, define
the noise-prediction objective `noise_loss` at $\sigma = 0.5$, and train two
seeds of the four-layer convolutional denoiser for 600 steps with
`d2l.train_regression`:

<a id="denoising-denoising-images-1" name="denoising-denoising-images-1"></a>

```python
X, _, X_test, _ = d2l.load_fashion_mnist_pm1()
sigma = 0.5
def noise_loss(net, x, sigma):
    """Squared error of the predicted noise; the score is -net / sigma."""
    eps = torch.randn_like(x)
    return ((net(x + sigma * eps) - eps) ** 2).mean()

batch_fn = lambda: X[torch.randint(0, len(X), (128,), device=X.device)]
nets = {}
for seed in (0, 1):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.SiLU(),
                        nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                        nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                        nn.Conv2d(32, 1, 3, padding=1)).to(X.device)
    nets[seed], _, losses = d2l.train_regression(
        net, lambda net, x: noise_loss(net, x, sigma), batch_fn, 600)
    print(f'seed {seed}: last training loss {losses[-50:].mean():.3f}')
```

The loss, the squared error of the predicted noise per pixel, levels off near $0.12$ for both seeds, far above zero. Times $\sigma^2 = 0.25$ it is the squared error of the denoised image, about $0.03$ per pixel; the test below confirms this on images the network has not seen.

Now the reference, the best *linear* denoiser. If the images were Gaussian with mean $\boldsymbol\mu$ and covariance $\boldsymbol\Sigma$, Tweedie's formula would give the shrinkage of the Gaussian case above, along each eigenvector of $\boldsymbol\Sigma$ with its own factor $\lambda/(\lambda + \sigma^2)$:

$$
D\_{\mathrm{lin}}(\tilde{\mathbf{x}}) = \boldsymbol\mu + \boldsymbol\Sigma (\boldsymbol\Sigma + \sigma^2 \mathbf{I})^{-1} (\tilde{\mathbf{x}} - \boldsymbol\mu).
$$

<p align="right">(17.1.10)</p>

<a id="eq_diffusion-wiener" name="eq_diffusion-wiener"></a>

This *Wiener filter* keeps directions in which the images vary more than the noise and suppresses the others; it is the best affine denoiser for any distribution with this mean and covariance (Exercise [The best linear denoiser](#ex_denoising-linear-denoiser)). We estimate $\boldsymbol\mu$ and $\boldsymbol\Sigma$ from the 60,000 training images and compare the per-pixel squared error of the noisy input, the Wiener filter and both networks on 1,000 test images; beside each average the cell prints its standard error over the images. The rows of the figure show clean images, their noisy versions, the filter's output and that of the first network.

<a id="denoising-denoising-images-2" name="denoising-denoising-images-2"></a>

```python
Xf = X.reshape(len(X), -1)
mu = Xf.mean(0)
Sigma = (Xf - mu).T @ (Xf - mu) / len(Xf)      # (784, 784) pixel covariance
A = torch.linalg.solve(Sigma + sigma ** 2 * torch.eye(784, device=X.device),
                       Sigma)                  # (Sigma + sigma^2 I)^-1 Sigma
torch.manual_seed(1)
with torch.no_grad():
    x = X_test[:1000]
    xt = x + sigma * torch.randn_like(x)
    x_lin = (mu + (xt.reshape(1000, -1) - mu) @ A).reshape(x.shape)
    x_net = {seed: xt - sigma * net(xt)        # Tweedie: xt + sigma^2 * score
             for seed, net in nets.items()}
outputs = {'noisy': xt, 'Wiener': x_lin,
           **{f'network, seed {seed}': xh for seed, xh in x_net.items()}}
for name, xh in outputs.items():               # error of each of 1,000 images
    err = ((xh - x) ** 2).flatten(1).mean(1)
    print(f'{name:>16}: per-pixel squared error {err.mean():.4f} '
          f'(standard error {err.std() / math.sqrt(len(err)):.4f})')
d2l.show_gray(torch.cat([x[:8], xt[:8], x_lin[:8], x_net[0][:8]]), 4, 8);
```

The noisy input has a per-pixel squared error of $\sigma^2 = 0.25$, the optimal linear (Wiener) filter achieves $\approx 0.045$, and both four-layer convolutional networks reach $\approx 0.031$ ($30\\%$ lower error, separated by more than 20 standard errors). While the Wiener filter shrinks every image toward a single global linear subspace, leaving blurred edges and background grain, the convolutional network projects noisy points toward the nonlinear manifold of garment images (compare Exercise [Data on a line](#ex_denoising-data-on-a-line)). Because the posterior mean averages over all clean images consistent with $\tilde{\mathbf{x}}$, however, fine high-frequency texture destroyed by the noise is still replaced by a smooth average. Turning a denoiser into a sharpness-preserving generator requires integrating across noise levels ([Section 17.2](#sec_diffusion-gaussian-paths) and [Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration)).

### Summary <a id="summary" name="summary"></a>

Minimizing the squared denoising error $\mathbb{E}\\|D(\tilde{\mathbf{x}}) - \mathbf{x}\_0\\|^2$ for $\tilde{\mathbf{x}} = \mathbf{x}\_0 + \sigma\boldsymbol\epsilon$ recovers the posterior mean $\mathbb{E}[\mathbf{x}\_0 \mid \tilde{\mathbf{x}}]$. By Vincent's theorem and Tweedie's formula, $\mathbb{E}[\mathbf{x}\_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla\_{\tilde{\mathbf{x}}} \log p\_\sigma(\tilde{\mathbf{x}})$, so predicting the clean point $\hat{\mathbf{x}}\_0$, the noise $\hat{\boldsymbol\epsilon}$, and the score $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma$ are affine reparameterizations of a single conditional expectation. Learning the score avoids both the intractable normalizing constant $Z\_{\boldsymbol\theta}$ of energy-based models and the Jacobian trace $\nabla \cdot \mathbf{s}$ of explicit score matching. A single noise level $\sigma$, however, faces a sharp trade-off: small $\sigma$ produces high-variance targets, steep gradients near low-dimensional data manifolds, blindness of the Fisher divergence to mode weights, and non-mixing Langevin chains, whereas large $\sigma$ mixes rapidly and recovers mode weights but samples only the heavily smoothed density $p\_\sigma$.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_denoising-learning-without-normalization" name="ex_denoising-learning-without-normalization"></a>**Learning without normalization.** Consider the one-dimensional model
   $\tilde{p}(x) = \exp(-E(x))$ with $E(x) = (x - \mu)^2 / (2 \tau^2)$,
   fit to data $x\_1, \ldots, x\_n$ that take at least two distinct values.
    1. Maximize $\sum\_i \log \tilde{p}(x\_i)$ over $\mu$ and $\tau$ without
       normalizing. What does $\tilde{p}$ look like away from the data as the
       objective approaches its supremum?
    1. Repeat with the normalized model $\tilde{p} / Z$. Which term of the
       objective prevents the failure of the first part, and what is the
       maximizer?
    1. A network energy usually ends in a linear layer with an output bias
       $c$. Show that the normalized density [Eq. 17.1.7](#eq_diffusion-ebm) does
       not depend on $c$. What does gradient ascent on
       $-\sum\_i E\_{\boldsymbol{\theta}}(\mathbf{x}\_i)$ alone do to $c$?
1. <a id="ex_denoising-log-normal-weight" name="ex_denoising-log-normal-weight"></a>[code] **Estimating the normalizer.** A direct way to compute the
   normalizer $Z = \int e^{-E(\mathbf{x})}\\, d\mathbf{x}$ of an energy
   is importance sampling ([Rejection and Importance Sampling](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayes-importance)): draw
   $\mathbf{x}\_1, \ldots, \mathbf{x}\_n$ from a proposal $q$ and average the
   weights $w\_i = e^{-E(\mathbf{x}\_i)} / q(\mathbf{x}\_i)$, whose mean is
   $Z$. Take $E(\mathbf{x}) = \\|\mathbf{x} - \mathbf{m}\\|^2 / 2$, so that
   the target is $\mathcal{N}(\mathbf{m}, \mathbf{I})$ up to normalization,
   and the proposal $q = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. Derive
       $w / Z = \exp(\mathbf{m}^\top \mathbf{x} - \\|\mathbf{m}\\|^2 / 2)$ and
       show with the moment generating function of a Gaussian that
       $\mathbb{E}\_q[w / Z] = 1$ and
       $\mathbb{E}\_q[(w / Z)^2] = \exp(\\|\mathbf{m}\\|^2)$. Conclude that the
       relative standard error of the $n$-sample estimate is
       $\sqrt{(e^{\\|\mathbf{m}\\|^2} - 1) / n}$. How many samples give a
       relative error of $0.1$ when $\\|\mathbf{m}\\|^2 = 20$?
    1. Let $\mathbf{m}$ be the all-ones vector in $d$ dimensions, so that
       the proposal is only one standard deviation off in each coordinate.
       With $n = 10^5$, estimate $Z$ for $d \in \\{2, 4, 8, 16, 32\\}$, report
       the ratio of the estimate to the true $Z = (2\pi)^{d/2}$ and the
       *effective sample size* $(\sum\_i w\_i)^2 / \sum\_i w\_i^2$, and compare
       both with the predictions of the first part (the effective sample size
       should be close to $n\\, e^{-\\|\mathbf{m}\\|^2}$). Why does it exceed its prediction once
       $d$ is large, and what does this imply for it as a diagnostic?
    1. An image has hundreds of thousands of coordinates. What do your
       results say about estimating the normalizer of an energy-based model
       of images, and about training one by maximum likelihood?
1. <a id="ex_denoising-data-on-a-line" name="ex_denoising-data-on-a-line"></a>**Data on a line.** Let the data lie on the first coordinate axis of
   $\mathbb{R}^2$, $\mathbf{x}\_0 = (u, 0)$ with $u \sim q$ for a smooth positive
   density $q$ on $\mathbb{R}$, so that $p$ has no density on $\mathbb{R}^2$.
    1. Show that
       $p\_\sigma(\tilde{\mathbf{x}}) = q\_\sigma(\tilde{x}\_1)\\, \mathcal{N}(\tilde{x}\_2;\\, 0, \sigma^2)$,
       where $q\_\sigma$ is $q$ blurred by $\mathcal{N}(0, \sigma^2)$, and
       write the score $\nabla \log p\_\sigma$.
    1. Show that the second component of the score has mean square
       $1 / \sigma^2$ under $p\_\sigma$ and slope $-1 / \sigma^2$ in
       $\tilde{x}\_2$. What happens to both as $\sigma \to 0$, and what does
       this mean for a network that must represent the score at a small noise
       level?
    1. Apply Tweedie's formula [Eq. 17.1.5](#eq_diffusion-tweedie). What does the
       optimal denoiser do to each coordinate of $\tilde{\mathbf{x}}$, and
       which geometric operation does it perform?
    1. Let the data lie on a $k$-dimensional linear subspace of
       $\mathbb{R}^d$ instead. Compute the mean square of the component of the
       score orthogonal to the subspace.
1. <a id="ex_denoising-regression-identity" name="ex_denoising-regression-identity"></a>**Two-point data and the loss floor.** Let
   $p = \tfrac12 \delta\_{-1} + \tfrac12 \delta\_{+1}$ in one dimension,
   noised at level $\sigma$.
    1. Compute the posterior mean $\mathbb{E}[x\_0 \mid \tilde{x}]$ by Bayes'
       rule, and show that it equals
       $\tilde{x} + \sigma^2 \frac{d}{d\tilde{x}} \log p\_\sigma(\tilde{x})$,
       as Tweedie's formula [Eq. 17.1.5](#eq_diffusion-tweedie) requires.
    1. What does the optimal denoiser return for $\tilde{x} = 0$? Why is
       this the best answer under squared error even though it is not a
       possible clean value?
    1. Write the minimum of [Eq. 17.1.3](#eq_diffusion-dsm) as
       $\frac{1}{2 \sigma^4}\\, \mathbb{E}\big[\mathrm{tr} \textrm{Cov}(\mathbf{x}\_0 \mid \tilde{\mathbf{x}})\big]$,
       and show that it is positive for every data distribution that is not
       concentrated on a single point.
    1. For the two-point data, write the minimum as a one-dimensional
       integral over $\tilde{x}$ and evaluate it by quadrature for
       $\sigma \in \\{0.25, 0.5, 1, 2\\}$. Multiply each value by $2\sigma^2$ to
       express it in the units of the noise-prediction loss. Explain why this
       rescaled floor vanishes as $\sigma \to 0$, and why it also vanishes as
       $\sigma \to \infty$.
1. <a id="ex_denoising-linear-denoiser" name="ex_denoising-linear-denoiser"></a>[code] **The best linear denoiser.**
    1. Show that the Wiener filter [Eq. 17.1.10](#eq_diffusion-wiener) minimizes
       $\mathbb{E}\\|D(\tilde{\mathbf{x}}) - \mathbf{x}\_0\\|^2$ among all affine
       maps $D$ for every data distribution with mean $\boldsymbol{\mu}$ and
       covariance $\boldsymbol{\Sigma}$, and that its squared error per pixel
       is $\frac{1}{d} \sum\_i \sigma^2 \lambda\_i / (\lambda\_i + \sigma^2)$,
       where $\lambda\_1, \ldots, \lambda\_d$ are the eigenvalues of
       $\boldsymbol{\Sigma}$.
    1. Compute this prediction at $\sigma = 0.5$ from `Sigma` and compare it
       with the printed error of `x_lin`.
    1. Count the eigenvalues of `Sigma` above $\sigma^2$ for
       $\sigma \in \\{0.25, 0.5, 1\\}$, and plot a few of the corresponding
       eigenvectors as images. What does the filter keep at each noise level?
1. <a id="ex_denoising-escaping-mode" name="ex_denoising-escaping-mode"></a>[code] **Escaping a mode.** ● Model the valley between the two lower modes
   of the running example in one dimension by the equal mixture of
   $\mathcal{N}(-2.5, 0.25)$ and $\mathcal{N}(2.5, 0.25)$, with potential
   $U = -\log p$, wells at $a = \pm 2.5$, and the barrier at $b = 0$. When
   the barrier height $\Delta U = U(b) - U(a)$ is large compared with one,
   Kramers' formula (Kramers, 1940) gives the expected time for the
   diffusion $dX = -\tfrac12 U'(X)\\, dt + dW$, the continuous-time limit of
   [Eq. 17.1.9](#eq_diffusion-langevin), to pass from one well to the other:

   $$
   \tau \approx \frac{4 \pi}{\sqrt{U''(a)\\, |U''(b)|}}\\, e^{\Delta U}.
   $$

    1. Compute $\Delta U$, $U''(a)$ and $U''(b)$, and convert $\tau$ into a
       number of Langevin steps at $h = 0.05$.
    1. Mode 3 of the running example lies about $4.7$ from mode 1 (and from
       mode 2), closer than the $5$ between the two lower modes. Evaluate $U = -\log p$ of the running example along the
       segment between the two means, read off the barrier height, and
       estimate the crossing time in the same way. How many of 2,000 chains
       should cross from mode 1 to mode 3 in 2,000 steps?
    1. Repeat the first part for $p\_\sigma$ at $\sigma = 0.3$ and
       $\sigma = 1$, treating the result as an order of magnitude where
       $\Delta U$ is small, and use it to explain the weights of the
       $\sigma = 1$ chains. How many of 2,000 chains should cross in 2,000
       steps at $\sigma = 0.3$, and does the printed row of `p_0.3` agree?
       The networks trained at $\sigma = 0.3$ move at least twice as much
       mass. What does that say about the learned field between the modes?

[Discussions](https://d2l.discourse.group/t/36818)

## Gaussian Paths: Diffusion and Flow Matching <a id="sec_diffusion-gaussian-paths" name="sec_diffusion-gaussian-paths"></a>

As [Section 17.1](#sec_diffusion-denoising) showed, a single noise level $\sigma$ cannot serve both mixing and sharp generation: at small $\sigma$ Langevin chains are trapped in their initial modes, whereas at large $\sigma$ they mix across modes but sample a heavily blurred density. The remedy is to connect the data distribution at $t = 0$ to a unit Gaussian at $t = 1$ along a continuous *Gaussian path* $\mathbf{x}\_t = \alpha\_t \mathbf{x}\_0 + \sigma\_t \boldsymbol\epsilon$, and to walk from high noise down to zero noise.

Denoising diffusion probabilistic models (DDPM) (Ho, 2020), score-based models (Song, 2019; Song, 2021), and flow matching (Lipman et al., 2022; Liu et al., 2022; Albergo et al., 2023) all train a single time-conditioned network across levels $t \in [0, 1]$ by least-squares regression. Because every common training target (the clean point $\mathbf{x}\_0$, the noise $\boldsymbol\epsilon$, the score $\nabla \log p\_t(\mathbf{x}\_t)$, the velocity $\dot\alpha\_t \mathbf{x}\_0 + \dot\sigma\_t \boldsymbol\epsilon$, and the angular velocity $\mathbf{v} = \alpha\_t \boldsymbol\epsilon - \sigma\_t \mathbf{x}\_0$) is an affine function of $\mathbf{x}\_t$ and the posterior mean $\hat{\mathbf{x}}\_0(\mathbf{x}\_t) = \mathbb{E}[\mathbf{x}\_0 \mid \mathbf{x}\_t]$, a network trained on any one target determines all the others. In this section we define the standard Gaussian paths and their shared log signal-to-noise ratio (log-SNR) clock, verify annealed Langevin sampling on exact scores, derive conditional flow matching and the target conversion dictionary, and verify our trained networks against the exact loss floor on the three-mode mixture.

<a id="gaussian-paths-gaussian-paths-diffusion-and-flow-matching" name="gaussian-paths-gaussian-paths-diffusion-and-flow-matching"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="gaussian-paths-gaussian-paths-diffusion-and-flow-matching-1" name="gaussian-paths-gaussian-paths-diffusion-and-flow-matching-1"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

### Paths from Data to Noise <a id="paths-from-data-to-noise" name="paths-from-data-to-noise"></a>

A walk through all noise levels needs the levels in a row, each labeled by a time.

#### Signal, Noise and the Log-SNR <a id="signal-noise-and-the-log-snr" name="signal-noise-and-the-log-snr"></a>

The noisy point of the previous section, $\tilde{\mathbf{x}} = \mathbf{x}\_0 + \sigma\boldsymbol\epsilon$, becomes a path once $\sigma$ grows with time. This path keeps the data at full size and lets the noise grow until the data are negligible. Its variance grows without bound, hence the name *variance-exploding* (VE) path. A network on it sees inputs whose size grows with the noise, so one set of weights has to handle inputs of size one and, in Song and Ermon's model of CIFAR-10 images, inputs fifty times larger. Most models therefore shrink the data as the noise grows, which keeps every input near unit size. A *Gaussian path* is a pair of functions $\alpha\_t$ and $\sigma\_t$ on $t \in [0, 1]$ that defines the noisy point

$$
\mathbf{x}\_t = \alpha\_t\\, \mathbf{x}\_0 + \sigma\_t\\, \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

<p align="right">(17.2.1)</p>

<a id="eq_diffusion-gaussian-path" name="eq_diffusion-gaussian-path"></a>

starting from $(\alpha\_0, \sigma\_0) = (1, 0)$. Unlike the VE path, the two paths in common use end at pure noise, $(\alpha\_1, \sigma\_1) = (0, 1)$, or nearly so.

The *variance-preserving* (VP) path of DDPM (Ho, 2020) keeps $\alpha\_t^2 + \sigma\_t^2 = 1$, so data of unit variance keep unit variance. A rate $\beta(t) = \beta\_{\min} + (\beta\_{\max} - \beta\_{\min})\\, t$, growing linearly from $\beta\_{\min} = 0.1$ to $\beta\_{\max} = 20$, sets how fast it forgets the data. In each instant $dt$ the signal loses the fraction $\beta(t)\\, dt$ of its variance, so the surviving fraction is the exponential of minus the integrated rate:

$$
\begin{aligned}
\bar\alpha\_t &:= \alpha\_t^2 = \exp\Big(-\int\_0^t \beta(r)\\, dr\Big), \\
\log \bar\alpha\_t &= -\big(0.1\\, t + 9.95\\, t^2\big).
\end{aligned}
$$

The numbers $0.1$ and $20$ are not arbitrary. They are DDPM's first and last step variances, $10^{-4}$ and $0.02$, multiplied by its $1{,}000$ steps, and the next subsection shows how the steps become a rate. At the end of the path $\bar\alpha\_1 = e^{-10.05} \approx 4 \cdot 10^{-5}$, close enough to pure noise for any purpose. Followed through time, one point of the VP path performs an Ornstein--Uhlenbeck process, a random walk pulled toward the origin ([The Ornstein--Uhlenbeck Process](35_chapter_mdl-dynamics-04-stochastic-differential-equations.md#sec_mdl-ornstein-uhlenbeck)), on a clock that speeds up: the pull and the variance of the noise both scale with $\beta(t)$, which is two hundred times larger at the end than at the start.

The *linear* path of flow matching and rectified flow (Lipman et al., 2022; Liu et al., 2022; Albergo et al., 2023) draws a straight line from each clean point to its noise:

$$
\alpha\_t = 1 - t, \qquad \sigma\_t = t.
$$

<p align="right">(17.2.2)</p>

<a id="eq_diffusion-linear-path" name="eq_diffusion-linear-path"></a>

It is the simplest path that ends exactly at noise, and each example travels along its line at constant speed. That simplicity made it the path of the chapter's default model and of many image generators since 2024 (Esser et al., 2024).

When do two paths, at different times, tell a denoiser the same thing? What a denoiser can infer from $\mathbf{x}\_t$ depends only on the ratio of signal to noise, measured as the *log-SNR* $\lambda\_t = \log(\alpha\_t^2 / \sigma\_t^2)$. To see why, multiply a noisy point by $c = 1/(\alpha\_t + \sigma\_t)$. The coefficients of $c\alpha\_t \mathbf{x}\_0 + c\sigma\_t \boldsymbol\epsilon$ add up to one, so the result is a point of the linear path, at the time $\sigma\_t/(\alpha\_t + \sigma\_t)$, with the same ratio of signal to noise. Multiplying by a known number loses nothing, so the rescaled point carries the same information as $\mathbf{x}\_t$.

Two paths, read at times of equal $\lambda$, therefore hold the same information about the clean point, and the log-SNR is a clock that all paths share. It runs from $+\infty$ at the data down to $-\infty$ at pure noise. The linear path covers all of it, and the VP path stops near $\lambda = -10$. Choosing a path thus amounts to choosing how fast this clock runs, which decides where training and sampling spend their time.

`GaussianPath` holds $\alpha\_t$ and $\sigma\_t$, computes the log-SNR and draws $\mathbf{x}\_t$. Its constructors build the VP path, the linear path and a third path, the cosine path, which we meet below.

<a id="gaussian-paths-signal-noise-and-the-log-snr-clock" name="gaussian-paths-signal-noise-and-the-log-snr-clock"></a>

```python
class GaussianPath:  #@save
    """x_t = alpha(t) x0 + sigma(t) eps, data at t = 0 and noise at t = 1."""
    def __init__(self, alpha, sigma):
        self.alpha, self.sigma = alpha, sigma

    @staticmethod
    def vp(beta_min=0.1, beta_max=20.0):
        """Variance preserving, Ho et al.'s linear beta in continuous time."""
        log_abar = lambda t: -(beta_min * t + (beta_max - beta_min) * t**2 / 2)
        return GaussianPath(lambda t: torch.exp(log_abar(t) / 2),
                            lambda t: torch.sqrt(-torch.expm1(log_abar(t))))

    @staticmethod
    def linear():
        """The straight line of flow matching and rectified flow."""
        return GaussianPath(lambda t: 1 - t, lambda t: t)

    @staticmethod
    def cosine(s=0.008):
        """Variance preserving, Nichol and Dhariwal's cosine schedule."""
        c = lambda t: torch.cos(math.pi / 2 * (t + s) / (1 + s))
        g = lambda t: c(t) / c(torch.zeros_like(t))   # exactly 1 at t = 0
        # and exactly 0 at t = 1 (cos(pi/2) is not), keeping the slope
        f = lambda t: torch.where(t < 1, g(t), g(t) - g(t).detach())
        return GaussianPath(f, lambda t: torch.sqrt(1 - f(t) ** 2))

    def log_snr(self, t):
        """lambda_t = log(alpha_t^2 / sigma_t^2), falling from +inf at 0."""
        return 2 * (torch.log(self.alpha(t)) - torch.log(self.sigma(t)))

    def sample(self, x0, t, eps):
        """x_t for per-example times t of shape (n,)."""
        t = t.reshape(-1, *[1] * (x0.dim() - 1))
        return self.alpha(t) * x0 + self.sigma(t) * eps
```

At $t = 0.5$ the linear path holds signal and noise in equal parts, $\lambda = 0$. Where is the VP path?

<a id="gaussian-paths-signal-noise-and-the-log-snr-clock-1" name="gaussian-paths-signal-noise-and-the-log-snr-clock-1"></a>

```python
vp, linear = GaussianPath.vp(), GaussianPath.linear()
t = torch.tensor([0.1, 0.5, 0.9])
r2 = lambda v: [round(u, 2) for u in v.tolist()]
for name, path in (('vp', vp), ('linear', linear)):
    print(f'{name:>6}: alpha {r2(path.alpha(t))} sigma {r2(path.sigma(t))} '
          f'log-SNR {r2(path.log_snr(t))}')
```

Halfway in time the VP path is already mostly noise, with $\alpha = 0.28$ and $\lambda \approx -2.5$, and at $t = 0.9$ it keeps two percent of the signal against the linear path's ten. It crosses $\lambda = 0$ near $t = 0.26$ and so spends three quarters of its time where noise dominates (Figure: Two Gaussian paths on one clock).

![Two Gaussian paths on one clock. (a) The signal coefficient $\alpha\_t$ (solid) and the noise coefficient $\sigma\_t$ (dashed) of the variance-preserving path, with $\beta(t)$ rising from $0.1$ to $20$, and of the linear path. (b) Their log-SNR $\lambda\_t$, clipped to $[-10, 10]$. The variance-preserving path reaches the noisy regime much earlier.](img/mdl-diffusion-paths.svg)

<a id="fig_diffusion-paths" name="fig_diffusion-paths"></a>

For small images this is wasteful. Nichol & Dhariwal (2021) observed that on images of $32$ and $64$ pixels on a side the last stretch of DDPM's schedule contributes little, because the image is gone long before $t = 1$. Their *cosine path* sets $\alpha\_t = \cos\frac{\pi t}{2}$, up to a small offset near the data, and $\sigma\_t = \sin\frac{\pi t}{2}$. It is again a VP path, but its $\bar\alpha\_t$ falls almost linearly through the middle and changes slowly at both ends, so less time is spent where the image has already disappeared.

> **The Clock**
>
> Data sit at $t = 0$ and noise at $t = 1$ throughout the book, and every sampler runs from $t = 1$ down to $0$. Flow-matching papers reverse time (Figure: One clock and the papers' clock): substitute $1 - t$ for their $t$, read their noise $\mathbf{x}\_0$ as our $\boldsymbol\epsilon$ and their data $\mathbf{x}\_1$ as our $\mathbf{x}\_0$, and flip the sign of every velocity.

Papers on diffusion write the same quantities in several notations. [Table: Notation of the diffusion chapter](#tab_diffusion-notation) is for reference: it collects the symbols the chapter uses from here on and how papers write them. It can be skipped on a first reading and consulted when a paper's notation gets in the way.

Notation of the diffusion chapter. Later sections add a few symbols of their own where they arise.

<a id="tab_diffusion-notation" name="tab_diffusion-notation"></a>

| symbol | meaning | papers write |
|:--|:--|:--|
| $t \in [0, 1]$ | time along the path: data at $0$, noise at $1$ | data at $t = 1$ in flow matching; an integer step in DDPM |
| $\mathbf{x}\_0$, $\boldsymbol\epsilon$, $\mathbf{x}\_t$ | a clean point, standard Gaussian noise, the noisy point | $\mathbf{x}\_1$ for data, $\mathbf{x}\_0$ for noise in flow matching |
| $\alpha\_t$, $\sigma\_t$ | signal and noise coefficients of the path | $\sqrt{\bar\alpha\_t}$, $\sqrt{1 - \bar\alpha\_t}$ in DDPM, whose $\alpha\_t$ is $1 - \beta\_t$ |
| $\bar\alpha\_t = \alpha\_t^2$, $\beta(t)$ | squared signal coefficient of the VP path, its rate | |
| $k$, $T$, $\beta\_k$ | step of the DDPM chain, number of steps, variance added at step $k$ | $t$ for $k$ |
| $\lambda\_t$ | log-SNR, $\log(\alpha\_t^2 / \sigma\_t^2)$ | $-\gamma(t)$ in VDM |
| $\sigma$, $\tilde\sigma\_i$ | a noise level of the VE path; level $i$ of a ladder | $\sigma\_i$ for $\tilde\sigma\_i$ |
| $p\_t$, $\nabla \log p\_t$ | density of $\mathbf{x}\_t$, its score | |
| $\hat{\mathbf{x}}\_0$, $\hat{\boldsymbol\epsilon}$ | posterior means of $\mathbf{x}\_0$ and $\boldsymbol\epsilon$ given $\mathbf{x}\_t$; with a subscript $\boldsymbol\theta$, a network's predictions of them | $D\_{\boldsymbol\theta}$ (a denoiser), $\boldsymbol\epsilon\_{\boldsymbol\theta}$ |
| $\mathbf{u}\_t$, $\mathbf{u}\_{\boldsymbol\theta}$ | marginal velocity of the path; a network that predicts it | $u\_t$, $v\_t$ in flow matching, with the opposite sign |
| $\mathbf{v}$ | $\alpha\_t \boldsymbol\epsilon - \sigma\_t \mathbf{x}\_0$, the target of $\mathbf{v}$-prediction | |
| $\pi\_k$, $\boldsymbol\mu\_k$, $s$ | weights, means and standard deviation of the mixture's components (here $k$ indexes components) | |

#### The DDPM Chain <a id="the-ddpm-chain" name="the-ddpm-chain"></a>

The VP path was not born as a path. Ho (2020) defined a Markov chain of $T$ small steps, each shrinking the point a little and adding a little noise,

$$
\mathbf{x}\_k = \sqrt{1 - \beta\_k}\\, \mathbf{x}\_{k-1} + \sqrt{\beta\_k}\\, \boldsymbol{\epsilon}\_k,
\qquad k = 1, \ldots, T,
$$

<p align="right">(17.2.3)</p>

<a id="eq_diffusion-forward" name="eq_diffusion-forward"></a>

with independent standard Gaussians $\boldsymbol\epsilon\_k$ and step variances $\beta\_k \in (0, 1)$. Each step maps unit variance to unit variance, and because the noises are independent Gaussians, $k$ steps compose into a single draw,

$$
\mathbf{x}\_k = \sqrt{\bar\alpha\_k}\\, \mathbf{x}\_0 + \sqrt{1 - \bar\alpha\_k}\\, \boldsymbol{\epsilon},
\qquad \bar\alpha\_k = \prod\_{j=1}^{k} (1 - \beta\_j),
$$

<p align="right">(17.2.4)</p>

<a id="eq_diffusion-marginal" name="eq_diffusion-marginal"></a>

in which the surviving signal is the product of the factors of all steps so far ([DDPM and the Variance-Preserving SDE](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-ddpm-discretized-sde) gives the induction). This closed form is why training never simulates the chain: any $\mathbf{x}\_k$ is one Gaussian draw away from $\mathbf{x}\_0$.

Place the steps at the times $t\_k = k/T$ and choose $\beta\_k = 1 - \bar\alpha\_{t\_k} / \bar\alpha\_{t\_{k-1}}$. The product telescopes to $\bar\alpha\_{t\_k}$, and the chain is the VP path read on a grid. On a fine grid $\beta\_k \approx \beta(t\_k)/T$, so the step variances and the rate are one quantity, counted per step and per unit time. Figure: The graphical model of a diffusion model shows the forward chain and the reverse chain that generation runs.

![The graphical model of a diffusion model. The forward process (top) is a fixed Markov chain of Gaussian transitions from the data $\mathbf{x}\_0$ to noise $\mathbf{x}\_T$; the reverse process (bottom) is a learned chain of Gaussian transitions whose means a network predicts.](img/mdl-diffusion-forward-reverse.svg)

<a id="fig_diffusion-forward-reverse" name="fig_diffusion-forward-reverse"></a>

`grid` lists $\alpha$ and $\sigma$ at evenly spaced times from noise to data, the default grid of the chapter's samplers.

<a id="gaussian-paths-the-chain-view" name="gaussian-paths-the-chain-view"></a>

```python
@d2l.add_to_class(GaussianPath)  #@save
def grid(self, steps, t_start=1.0, t_end=0.0):
    """Lists of alpha and sigma at steps + 1 even times, t_start to t_end."""
    t = torch.linspace(t_start, t_end, steps + 1, dtype=torch.float64)
    return self.alpha(t).tolist(), self.sigma(t).tolist()
```

Which step variances does our path give for $T = 1000$? From $\beta\_k \approx \beta(t\_k)/T$ we expect about $10^{-4}$ for the first step and $0.02$ for the last. The grid lists the times from the noise end, so its first entries belong to the last step.

<a id="gaussian-paths-the-chain-view-1" name="gaussian-paths-the-chain-view-1"></a>

```python
a, _ = vp.grid(1000)
print(f'beta_1 = {1 - (a[-2] / a[-1]) ** 2:.1e}, '
      f'beta_T = {1 - (a[0] / a[1]) ** 2:.4f}, alpha_bar_T = {a[0] ** 2:.1e}')
```

The steps grow from $1.1 \cdot 10^{-4}$ to $0.0198$, close to the linear schedule of Ho et al., which runs from $10^{-4}$ to $0.02$. After a thousand steps a factor $\sqrt{\bar\alpha\_T} \approx 0.007$ of the data survives.

#### Annealing through Noise Levels <a id="annealing-through-noise-levels" name="annealing-through-noise-levels"></a>

Does a walk through many noise levels do what one level could not? The scores of the blurred mixture are known exactly, so we can test this before training any network, walking down the VE path of the previous section. We run the Langevin update $\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\nabla \log p(\mathbf{x}) + \sqrt{h}\\,\boldsymbol\xi$ of [Section 17.1](#sec_diffusion-denoising), with fresh Gaussian noise $\boldsymbol\xi$, down a *ladder* of ten noise levels $\tilde\sigma\_i$, evenly spaced in log scale from $3$ down to $0.05$. Each level takes $100$ steps on the exact score and starts where the previous level stopped. Its step size $h\_i = 0.1\\, \tilde\sigma\_i^2$ shrinks with the square of the level, so that the noise of each step, $\sqrt{h\_i} \approx 0.3\\, \tilde\sigma\_i$, stays a fixed fraction of the current blur.

The control spends the same $1{,}000$ steps at the finest level, with the step size $h = 0.05$ of the previous section. That step is two hundred times larger than the ladder's at the same level, which gives the control every chance to cross a valley. Both start from the same $2{,}000$ points drawn from $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$. If the idea is right, the ladder lands near the weights $0.5$, $0.3$ and $0.2$, and the control near a third each.

<a id="gaussian-paths-annealing-through-noise-levels" name="gaussian-paths-annealing-through-noise-levels"></a>

```python
torch.manual_seed(0)
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)
x_init = 3 * torch.randn(2000, 2, device=device)
x = x_init
for sig in torch.logspace(math.log10(3), math.log10(0.05), 10).tolist():
    x = d2l.langevin(lambda z: mix.score(z, 1.0, sig), x, 0.1 * sig ** 2, 100)
control = d2l.langevin(lambda z: mix.score(z, 1.0, 0.05), x_init, 0.05, 1000)
print('finest level only:', mix.summary(control))
print('ten levels:       ', mix.summary(x))
d2l.scatter_panels([control, x], ['finest level only', 'ten levels'],
                   data=mix.sample(2000));
```

The ladder lands within about $0.03$ of the weights, with one to two percent of strays, points far from every mode, against about one percent in the data themselves. The control has the right spread around each mode but keeps the weights of its starting points, about a third each. The proportions are decided at the coarse levels, where the smoothed density has no valleys; the fine levels only sharpen each mode. A diffusion model divides the work the same way along its path. No network took part, so this experiment tests the idea alone, and whatever goes wrong later is the fault of a network.

This *annealed Langevin dynamics* sampled the first generator of this kind, the noise-conditional score network of Song (2019). One network takes the noise level as an input and is trained by denoising score matching at every level of the ladder, weighted by $\tilde\sigma\_i^2$ ([Scores Across Noise Levels](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-score-based-generative-modeling)). Its levels, step sizes and step counts were set by hand, which in high dimensions is delicate (Exercise [Ladder spacing in high dimensions](#ex_gaussian-paths-ladder-spacing)). A path replaces the ten levels by a continuum, and one network must learn them all.

### Regression onto the Marginal Field <a id="regression-onto-the-marginal-field" name="regression-onto-the-marginal-field"></a>

One network is to serve every point of the path. We first decide what it should learn there, then find a regression that teaches it without knowing the answer.

#### Conditional Targets and Marginal Fields <a id="conditional-targets-and-marginal-fields" name="conditional-targets-and-marginal-fields"></a>

The network of the previous section learned, at one noise level, the score, and with it, through Tweedie's formula, the posterior mean of the clean point, $\hat{\mathbf{x}}\_0 = \mathbb{E}[\mathbf{x}\_0 \mid \mathbf{x}\_t]$. At every time this one object gives the score and tells a noisy point which way to move. It depends on the whole data distribution and is unknown. Condition on the clean point as well, and the problem becomes trivial: given $\mathbf{x}\_0$, the best guess of $\mathbf{x}\_0$ is $\mathbf{x}\_0$ itself.

A sampler will need to know which way to move a noisy point, so let us ask the network for that directly. One clean point and one draw of noise move with the *conditional velocity* $\dot{\mathbf{x}}\_t = \dot\alpha\_t \mathbf{x}\_0 + \dot\sigma\_t \boldsymbol\epsilon$, which on the linear path is the constant $\boldsymbol\epsilon - \mathbf{x}\_0$. Many such points pass through a given $\mathbf{x}$ at time $t$, each heading its own way, and the cloud as a whole moves there with their average velocity,

$$
\mathbf{u}\_t(\mathbf{x}) = \mathbb{E}\big[\dot\alpha\_t\\, \mathbf{x}\_0 + \dot\sigma\_t\\, \boldsymbol\epsilon \\,\big|\\, \mathbf{x}\_t = \mathbf{x}\big],
$$

<p align="right">(17.2.5)</p>

<a id="eq_diffusion-marginal-velocity" name="eq_diffusion-marginal-velocity"></a>

the *marginal velocity*. Where only one clean point can have produced $\mathbf{x}$, it is that point's velocity; where several can, it is their average, weighted by how likely each is.

For the mixture this field is exact. Given the mode, $\mathbf{x}\_0$ and $\boldsymbol\epsilon$ are jointly Gaussian with $\mathbf{x}\_t$, so their conditional means are linear in $\mathbf{x}\_t$, and `velocity` averages them over the modes with the modes' posterior probabilities.

<a id="gaussian-paths-conditional-targets-and-marginal-fields-1" name="gaussian-paths-conditional-targets-and-marginal-fields-1"></a>

```python
@d2l.add_to_class(d2l.GaussianMixture)  #@save
def velocity(self, x, t):
    """E[eps - x0 | x_t] on the linear path x_t = (1 - t) x0 + t eps."""
    log_p, r, var, a = self._modes(x, 1 - t, t)
    eps = (1 - a) * r / var                        # E[eps | x_t, mode k]
    x0 = self.means + a * self.std ** 2 / var * r  # E[x0 | x_t, mode k]
    return (torch.softmax(log_p, 1)[..., None] * (eps - x0)).sum(1)
```

For real data we cannot compute this field, yet we can learn it. Least squares recovers a conditional mean, so a conditional expectation is learned by regressing on the quantity inside it. This is how denoising score matching recovered the score. For the velocity the regression gives the *conditional flow matching* loss, which differs from the regression onto the unknown marginal field only by a constant $C$ that does not depend on the network:

$$
\begin{aligned}
&\mathbb{E}\_{t,\\, \mathbf{x}\_0,\\, \boldsymbol\epsilon}\\, \big\\| \mathbf{u}\_{\boldsymbol\theta}(\mathbf{x}\_t, t) - (\dot\alpha\_t \mathbf{x}\_0 + \dot\sigma\_t \boldsymbol\epsilon) \big\\|^2 \\
&\qquad = \mathbb{E}\_{t,\\, \mathbf{x}\_t}\\, \big\\| \mathbf{u}\_{\boldsymbol\theta}(\mathbf{x}\_t, t) - \mathbf{u}\_t(\mathbf{x}\_t) \big\\|^2 + C.
\end{aligned}
$$

<p align="right">(17.2.6)</p>

<a id="eq_diffusion-cfm-loss" name="eq_diffusion-cfm-loss"></a>

The two sides have the same minimizer, so a network trained on per-example velocities learns the marginal one ([Flow Matching](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#sec_mdl-flow-matching) gives the proof). We never need $\mathbf{u}\_t$ to learn it, just as the denoiser never needed the score. Figure: The conditional and the marginal views of the linear path on the… shows both views on the mixture. With $\mathbf{x}\_t = \mathbf{x}$ fixed, the conditional velocity $\boldsymbol\epsilon - \mathbf{x}\_0$ of the linear path equals $(\mathbf{x} - \mathbf{x}\_0)/t$, and the figure draws its negative, the direction in which a sampler moves.

![The conditional and the marginal views of the linear path on the mixture, computed exactly. (a) The conditional path of one clean point $\mathbf{x}\_0$ from the heaviest mode: circles of radius $2\sigma\_t$ around $\alpha\_t\mathbf{x}\_0$ at five times from $0$ to $1$. (b) The marginal path: contours of $p\_t$ at the same times. (c) The conditional field $-(\mathbf{x} - \mathbf{x}\_0)/t$ at $t = 0.5$, pointing toward that one point. (d) The marginal field $-\mathbf{u}\_{0.5}(\mathbf{x})$, the posterior average of the conditional fields.](img/mdl-diffusion-blueprint.svg)

<a id="fig_diffusion-blueprint" name="fig_diffusion-blueprint"></a>

`target` computes the per-example target on any path, and the training below asks it for the velocity. `rates` supplies $\dot\alpha\_t$ and $\dot\sigma\_t$ for it by forward-mode differentiation, so no path needs its derivatives written by hand. The other kinds, and `x0_eps`, which turns a prediction back into $(\hat{\mathbf{x}}\_0, \hat{\boldsymbol\epsilon})$, wait for the next subsection.

<a id="gaussian-paths-four-targets-one-oracle" name="gaussian-paths-four-targets-one-oracle"></a>

```python
@d2l.add_to_class(GaussianPath)  #@save
def rates(self, t):
    """The time derivatives (alpha'(t), sigma'(t)), by forward-mode AD."""
    ones = torch.ones_like(t)
    return (torch.func.jvp(self.alpha, (t,), (ones,))[1],
            torch.func.jvp(self.sigma, (t,), (ones,))[1])

@d2l.add_to_class(GaussianPath)  #@save
def target(self, kind, x0, eps, t):
    """The regression target of a kind: eps, x0, v, score or velocity."""
    t = t.reshape(-1, *[1] * (x0.dim() - 1))
    a, s = self.alpha(t), self.sigma(t)
    if kind == 'eps': return eps
    if kind == 'x0': return x0
    if kind == 'v': return a * eps - s * x0
    if kind == 'score': return -eps / s
    if kind != 'velocity': raise ValueError(f'unknown kind {kind!r}')
    da, ds = self.rates(t)                      # velocity = d x_t / dt
    return da * x0 + ds * eps

@d2l.add_to_class(GaussianPath)  #@save
def x0_eps(self, kind, out, x, t):
    """The (x0, eps) that a prediction `out` of a kind implies at (x, t)."""
    t = t.reshape(-1, *[1] * (x.dim() - 1))
    a, s = self.alpha(t), self.sigma(t)
    if kind == 'eps': return (x - s * out) / a, out
    if kind == 'x0': return out, (x - a * out) / s
    if kind == 'v': return ((a * x - s * out) / (a**2 + s**2),
                            (s * x + a * out) / (a**2 + s**2))
    if kind == 'score': return (x + s ** 2 * out) / a, -s * out
    if kind != 'velocity': raise ValueError(f'unknown kind {kind!r}')
    da, ds = self.rates(t)
    det = a * ds - s * da
    return (ds * x - s * out) / det, (a * out - da * x) / det
```

The method now fits in one cell. Each step draws $512$ fresh points from the mixture, with a time and a noise for each, and regresses `TimeMLP`, the small network of the previous section that reads the point and sinusoidal features of the time, onto the conditional velocity of the linear path. Training runs $40{,}000$ Adam steps with a cosine-decayed learning rate and keeps a moving average of the weights, with a half-life of $700$ steps. The averaged weights smooth out the noise of the last steps, and they are the ones we evaluate below. Since every batch is new, there is no training set to memorize, unlike the fixed $2{,}000$ points of the previous section (Exercise [The exact optimum memorizes](#ex_gaussian-paths-memorization) asks what happens when there is). Each network trains in a minute or two on one GPU.

<a id="gaussian-paths-conditional-targets-and-marginal-fields" name="gaussian-paths-conditional-targets-and-marginal-fields"></a>

```python
def regression_loss(path, kind):  #@save
    """Squared error of net(x_t, t) against the target of a kind, t ~ U(0, 1)."""
    def loss_fn(net, x0):
        t = torch.rand(len(x0), device=x0.device)
        eps = torch.randn_like(x0)
        error = net(path.sample(x0, t, eps), t) - path.target(kind, x0, eps, t)
        return (error ** 2).flatten(1).sum(1).mean()  # ||error||^2 per example
    return loss_fn

torch.manual_seed(1)
num_steps = 40_000
net_v, ema_v, losses_v = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), regression_loss(linear, 'velocity'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
d2l.plot(torch.arange(100) * num_steps // 100,
         losses_v.reshape(100, -1).mean(1).cpu(), 'step', 'loss')
```

Each point of the curve averages $400$ steps. The loss levels off near $5$ within a few thousand steps, far above zero. Is the network stuck? We will see that no network can do much better.

#### Equivalent Targets <a id="equivalent-targets" name="equivalent-targets"></a>

DDPM's network predicts the noise, and others predict the clean point. Does the choice change what the network learns? At a fixed $\mathbf{x}\_t$ these are not different quantities. Taking the posterior mean of both sides of [Eq. 17.2.1](#eq_diffusion-gaussian-path) gives $\mathbf{x}\_t = \alpha\_t \hat{\mathbf{x}}\_0 + \sigma\_t \hat{\boldsymbol\epsilon}$ with $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}\_t]$, so each determines the other.

The score is a third view of the same object. Tweedie's formula of the previous section says that $\mathbb{E}[\mathbf{x}\_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla \log p\_\sigma(\tilde{\mathbf{x}})$ for $\tilde{\mathbf{x}} = \mathbf{x}\_0 + \sigma\boldsymbol\epsilon$. We apply it with $\alpha\_t \mathbf{x}\_0$ in the role of the clean point and $\sigma\_t$ as the noise level. Then $\alpha\_t \hat{\mathbf{x}}\_0 = \mathbf{x}\_t + \sigma\_t^2 \nabla \log p\_t(\mathbf{x}\_t)$, and the score is

$$
\nabla \log p\_t(\mathbf{x}\_t) = \frac{\alpha\_t \hat{\mathbf{x}}\_0 - \mathbf{x}\_t}{\sigma\_t^2} = -\frac{\hat{\boldsymbol\epsilon}}{\sigma\_t}.
$$

<p align="right">(17.2.7)</p>

<a id="eq_diffusion-score-eps" name="eq_diffusion-score-eps"></a>

The score points from $\mathbf{x}\_t$ toward the scaled posterior mean, and it is the noise prediction divided by $-\sigma\_t$.

The marginal velocity [Eq. 17.2.5](#eq_diffusion-marginal-velocity) is $\dot\alpha\_t \hat{\mathbf{x}}\_0 + \dot\sigma\_t \hat{\boldsymbol\epsilon}$, and eliminating $\hat{\mathbf{x}}\_0$ between it and the score gives the score–velocity identity

$$
\mathbf{u}\_t(\mathbf{x}) = \frac{\dot\alpha\_t}{\alpha\_t}\\, \mathbf{x} - \Big(\sigma\_t \dot\sigma\_t - \sigma\_t^2 \frac{\dot\alpha\_t}{\alpha\_t}\Big) \nabla \log p\_t(\mathbf{x}).
$$

<p align="right">(17.2.8)</p>

<a id="eq_diffusion-score-velocity" name="eq_diffusion-score-velocity"></a>

On the linear path, where $\dot\alpha\_t = -1$ and $\dot\sigma\_t = 1$, it reads

$$
\mathbf{u}\_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}\_0 = -\frac{\mathbf{x} + t\\, \nabla \log p\_t(\mathbf{x})}{1 - t}.
$$

<p align="right">(17.2.9)</p>

<a id="eq_diffusion-linear-dictionary" name="eq_diffusion-linear-dictionary"></a>

The velocity is a known multiple of the point plus a known multiple of the score, both fixed by the path. A velocity model is a score model in disguise.

Many image models use a fifth target, *$\mathbf{v}$-prediction* (Salimans & Ho, 2022), with $\mathbf{v} = \alpha\_t \boldsymbol\epsilon - \sigma\_t \mathbf{x}\_0$. On a VP path we may write $\alpha\_t = \cos\phi\_t$ and $\sigma\_t = \sin\phi\_t$, and then $\mathbf{v} = d\mathbf{x}\_t/d\phi\_t$ is the velocity per unit of angle instead of per unit of time. On the cosine path without its small offset, $\phi\_t = \pi t/2$, and $\mathbf{v}$ is $2/\pi$ times the velocity (Exercise [From $\mathbf{v}$ to the velocity](#ex_gaussian-paths-v-to-velocity)). Salimans and Ho introduced it for samplers with very few steps, which query the network mostly at low signal-to-noise ratio. There a noise prediction yields the clean point only after division by a small $\alpha\_t$, while $\mathbf{v}$ yields it without any division.

All five targets are affine functions of $\mathbf{x}\_t$ and one posterior mean, with coefficients that depend only on the path and the time. We call the exact posterior mean the *oracle*, the predictor a perfect network would learn whatever its target, and the conversions between targets the *dictionary*. [Table: Network targets on a Gaussian path](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#tab_mdl-score-noise-velocity) lists the dictionary in full. `target` reads it in one direction, from $(\mathbf{x}\_0, \boldsymbol\epsilon)$ to a target of any kind, and `x0_eps`, defined beside it above, reads it back, from a prediction of any kind to $(\hat{\mathbf{x}}\_0, \hat{\boldsymbol\epsilon})$. A network trained on one target therefore defines all of them, and so does a network trained on another path, read at the time of equal log-SNR.

Let us watch the dictionary at one point. For the mixture, `oracle` returns the exact $\hat{\mathbf{x}}\_0$ and $\hat{\boldsymbol\epsilon}$, so any loss or sampler can use it in place of a network. At the point $(0.5, -0.5)$ of the VP path at $t = 0.5$, where $\alpha = 0.28$ and $\sigma = 0.96$, we print every target. The last line rescales the point by $1/(\alpha + \sigma)$ onto the linear path at equal log-SNR, $t = 0.773$, and evaluates the exact field `velocity` there, a different formula at a different point. It should return $\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}\_0$, which the first two lines let us compute in advance.

<a id="gaussian-paths-four-targets-one-oracle-3" name="gaussian-paths-four-targets-one-oracle-3"></a>

```python
def oracle(x, alpha, sigma):
    """The exact posterior means (x0_hat, eps_hat) of the mixture at x."""
    x0_hat = mix.posterior_mean(x, alpha, sigma)
    a, s = (torch.as_tensor(v, device=x.device).reshape(-1, 1)
            for v in (alpha, sigma))
    return x0_hat, (x - a * x0_hat) / s

x = torch.tensor([[0.5, -0.5]], device=device)   # one noisy point
t = torch.tensor([0.5], device=device)           # VP: alpha 0.28, sigma 0.96
x0_hat, eps_hat = oracle(x, vp.alpha(t), vp.sigma(t))
for kind in ('x0', 'eps', 'score', 'v', 'velocity'):
    print(f'{kind:>8} on vp:', r2(vp.target(kind, x0_hat, eps_hat, t)[0]))
c = 1 / (vp.alpha(t) + vp.sigma(t))     # linear path, same alpha / sigma
print(f'velocity on linear at t = {(c * vp.sigma(t)).item():.3f}:',
      r2(mix.velocity(c * x, c * vp.sigma(t))[0]),
      ' eps_hat - x0_hat:', r2((eps_hat - x0_hat)[0]))
```

The clean point is predicted at $(0.29, -0.98)$, inside the triangle of the three means $(-2.5, -1.5)$, $(2.5, -1.5)$ and $(0, 2.5)$ and near none of them, because at $\alpha = 0.28$ the posterior still spreads over all three modes. The score is the noise prediction divided by $-0.96$, and the field of the linear path returns $(0.15, 0.75) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}\_0$. Five targets on two paths come from one posterior mean.

Which target should we train, then? A network that reached the oracle would not care. A real network does not reach it, and two practical facts decide. First, a noise predictor says nothing about the clean point at pure noise, where $\hat{\mathbf{x}}\_0 = (\mathbf{x}\_t - \sigma\_t \hat{\boldsymbol\epsilon})/\alpha\_t$ divides by zero, so it belongs on a path whose $\alpha\_t$ stays positive, such as VP. Second, the targets weigh the times differently. On the linear path the velocity loss is the noise loss weighted by $1/(1 - t)^2$ and the clean-point loss weighted by $1/t^2$ (Exercise [Velocity, noise and clean-point targets](#ex_gaussian-paths-prediction-targets)), so equal squared errors in the velocity mean small errors of the noise near the noise end and small errors of the clean point near the data. In practice three pairs dominate: the velocity on the linear path, $\mathbf{v}$ on a cosine path and the noise on a VP path. None of the three is wrong, and the dictionary converts between them.

DDPM's *simple loss* (Ho, 2020) regresses onto the noise,

$$
\begin{aligned}
L\_{\textrm{simple}}(\boldsymbol\theta)
&= \mathbb{E}\_{t,\\, \mathbf{x}\_0,\\, \boldsymbol\epsilon}\\, \big\\| \boldsymbol\epsilon - \boldsymbol\epsilon\_{\boldsymbol\theta}(\alpha\_t \mathbf{x}\_0 + \sigma\_t \boldsymbol\epsilon,\\, t) \big\\|^2 .
\end{aligned}
$$

<p align="right">(17.2.10)</p>

<a id="eq_diffusion-simple-loss" name="eq_diffusion-simple-loss"></a>

The per-example score, that of the conditional density $\mathcal{N}(\alpha\_t \mathbf{x}\_0, \sigma\_t^2 \mathbf{I})$ of $\mathbf{x}\_t$ given $\mathbf{x}\_0$, is $-\boldsymbol\epsilon/\sigma\_t$, so the simple loss is denoising score matching at every level, weighted by $\sigma\_t^2$ ([DDPM and the Variance-Preserving SDE](35_chapter_mdl-dynamics-06-score-matching-and-diffusion-models.md#sec_mdl-ddpm-discretized-sde)). Ho et al. derived it from a variational bound on the likelihood and then dropped the bound's weights over $t$, because the samples looked better without them. Our second model makes DDPM's choice, the noise target on the VP path, and changes nothing else.

<a id="gaussian-paths-four-targets-one-oracle-2" name="gaussian-paths-four-targets-one-oracle-2"></a>

```python
torch.manual_seed(2)
net_eps, ema_eps, losses_eps = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), regression_loss(vp, 'eps'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
```

If both networks trained well, the dictionary says that they hold the same posterior mean despite their different paths and targets. The loss floor lets us check.

#### The Loss Floor <a id="the-loss-floor" name="the-loss-floor"></a>

Why did the velocity loss level off near $5$? A target contains the noise of its own example, which no network can predict from $\mathbf{x}\_t$. Even the oracle keeps the conditional variance of the target, averaged over the path. This *loss floor*, which the previous section met at one noise level, is the constant $C$ of [Eq. 17.2.6](#eq_diffusion-cfm-loss). Once $\mathbf{x}\_t$ is fixed, the noise is $(\mathbf{x}\_t - \alpha\_t \mathbf{x}\_0)/\sigma\_t$, so every target is $c\_t \mathbf{x}\_0$ plus a function of $\mathbf{x}\_t$, and its floor at time $t$ is

$$
c\_t^2\\; \mathbb{E}\\, \textrm{tr}\\, \textrm{Cov}[\mathbf{x}\_0 \mid \mathbf{x}\_t].
$$

The clean point has $c\_t = 1$, the noise $c\_t = -\alpha\_t/\sigma\_t$, the velocity of the linear path $c\_t = -1/t$. The targets differ only in how much they magnify one posterior variance.

Near the data we can predict the number. At $t = 0.1$ the modes are still far apart compared with the noise, so the posterior is that of a single Gaussian mode, with variance $s^2 \sigma\_t^2 / (\alpha\_t^2 s^2 + \sigma\_t^2)$ per coordinate. Multiplied by $c\_t^2$ and summed over the two coordinates, it gives the noise floor $2\alpha\_t^2 s^2/(\alpha\_t^2 s^2 + \sigma\_t^2)$ and the velocity floor $2 s^2/(\alpha\_t^2 s^2 + \sigma\_t^2)$ of the linear path, where $\sigma\_t = t$. With $s = 0.5$, the VP path ($\alpha = 0.95$, $\sigma = 0.32$) has a noise floor of about $1.37$, and the linear path ($\alpha = 0.9$, $\sigma = 0.1$) a velocity floor of $2.35$.

The cell measures each floor on a million draws, at three times and averaged over $t$, with its standard error. Any network's loss splits into the floor plus the mean squared distance between its prediction and the oracle's, because the oracle's error is uncorrelated with every function of $\mathbf{x}\_t$. The cell therefore measures the excess of the averaged network over the floor directly, as that distance (column `excess`), and prints the training loss of the last $1{,}000$ steps beside it (column `train loss`). The last line reads the velocity network as a noise predictor on the VP path: `eps_from_velocity` moves each point to the linear path at equal log-SNR, asks the velocity network there, and converts its answer to $\hat{\boldsymbol\epsilon}$ with `x0_eps`.

<a id="gaussian-paths-the-loss-floor" name="gaussian-paths-the-loss-floor"></a>

```python
@torch.no_grad()
def floor_and_excess(path, kind, net, x0, eps, t):
    """The floor E||target - E[target | x_t]||^2 with its standard error, and
    the network's loss minus the floor, E||net(x_t, t) - E[target | x_t]||^2."""
    x = path.sample(x0, t, eps)
    best = path.target(kind, *oracle(x, path.alpha(t), path.sigma(t)), t)
    err = ((path.target(kind, x0, eps, t) - best) ** 2).sum(1)
    out = torch.cat([net(x[i:i + 100_000], t[i:i + 100_000])  # in chunks
                     for i in range(0, len(x), 100_000)])
    return (err.mean().item(), err.std().item() / math.sqrt(len(err)),
            ((out - best) ** 2).sum(1).mean().item())

def eps_from_velocity(x, t):
    """ema_v as a noise predictor on the VP path, read at the linear-path
    time with the same alpha / sigma (the same posterior mean)."""
    c = 1 / (vp.alpha(t) + vp.sigma(t))
    t_lin, x_lin = c * vp.sigma(t), c[:, None] * x
    return linear.x0_eps('velocity', ema_v(x_lin, t_lin), x_lin, t_lin)[1]

n = 1_000_000
x0, eps = mix.sample(n), torch.randn(n, 2, device=device)
times = [torch.full((n,), t, device=device) for t in (0.1, 0.5, 0.9)]
times.append(torch.rand(n, device=device))             # t ~ U(0, 1)
print('target, path      t=0.1  t=0.5  t=0.9  t~U(0,1)    s.e.'
      '  train loss   excess')
for name, path, kind, net, losses in (
        ('noise, vp', vp, 'eps', ema_eps, losses_eps),
        ('velocity, linear', linear, 'velocity', ema_v, losses_v)):
    rows = [floor_and_excess(path, kind, net, x0, eps, t) for t in times]
    print(f'{name:16}' + ''.join(f'{r[0]:7.3f}' for r in rows[:3])
          + f'{rows[3][0]:10.3f}{rows[3][1]:8.4f}'
          + f'{losses[-1000:].mean().item():12.3f}{rows[3][2]:9.4f}')
floor, _, gap = floor_and_excess(vp, 'eps', eps_from_velocity, x0, eps,
                                 times[3])
print(f'velocity net read as a noise model on vp: loss {floor + gap:.3f},'
      f' excess {gap:.4f}')
```

The floors at $t = 0.1$ match our single-mode analytical estimate within $0.01$. Along the path the two floors move in opposite directions: the noise floor is largest near $t = 0$ (where small noise is indistinguishable from within-mode variance) and falls to $0.002$ at $t = 0.9$, whereas the velocity floor rises to $\approx 9$ at $t = 0.9$ before settling to $\mathrm{tr}\textrm{Cov}[\mathbf{x}\_0]$ at $t = 1$ (Exercise [The loss floor](#ex_gaussian-paths-loss-floor)). Averaged over $t \sim U(0, 1)$, the floors differ by an order of magnitude ($0.54$ for noise vs. $4.9$ for velocity) because of the target scaling $c\_t^2$ and the different clocks of the two paths.

Both trained networks reach their theoretical floors: the mean squared error against the exact oracle (`excess`) is $0.0002$ for the noise network and $0.001$ for the velocity network, well below the Monte Carlo standard error of the floor itself. Moreover, when the linear-path velocity network is queried as a VP noise predictor via `eps_from_velocity`, it achieves the exact same loss ($0.540$) and excess ($0.0002$) as the network trained directly on the VP noise target. Both networks have learned the same underlying posterior mean. (A raw score target $-\boldsymbol\epsilon/\sigma\_t$ divides the noise floor by $\sigma\_t^2$ and diverges as $t \to 0$, which is why score networks weight the DSM objective by $\sigma\_t^2$, reducing it to noise prediction.) Turning these learned fields into samples is the subject of [Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration).

### Summary <a id="summary-2" name="summary-2"></a>

A Gaussian path $\mathbf{x}\_t = \alpha\_t \mathbf{x}\_0 + \sigma\_t \boldsymbol\epsilon$ interpolates between clean data at $t = 0$ and Gaussian noise at $t = 1$, and all such paths share a canonical clock given by the log signal-to-noise ratio $\lambda\_t = \log(\alpha\_t^2 / \sigma\_t^2)$. Annealing across noise levels resolves the single-level dilemma because high-noise levels establish global mode weights across smoothed valleys while low-noise levels sharpen each mode. Regressing onto per-example conditional targets ($\mathbf{x}\_0$, $\boldsymbol\epsilon$, $-\boldsymbol\epsilon/\sigma\_t$, $\mathbf{v}$, or $\dot\alpha\_t \mathbf{x}\_0 + \dot\sigma\_t \boldsymbol\epsilon$) trains a network to output the corresponding conditional expectation given $\mathbf{x}\_t$; since all five targets are affine functions of $\mathbf{x}\_t$ and $\hat{\mathbf{x}}\_0 = \mathbb{E}[\mathbf{x}\_0 \mid \mathbf{x}\_t]$, a single trained predictor determines all five across any Gaussian path. Finally, every per-example regression objective has a positive loss floor $c\_t^2\\, \mathbb{E}\mathrm{tr}\textrm{Cov}[\mathbf{x}\_0 \mid \mathbf{x}\_t]$ arising from the unobserved noise realization, so predictor accuracy is measured by the excess loss above this floor rather than by the raw training loss.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_gaussian-paths-v-to-velocity" name="ex_gaussian-paths-v-to-velocity"></a>**From $\mathbf{v}$ to the velocity.** At the point $\mathbf{x} = (0.5, -0.5)$ of the VP path at $t = 0.5$, where $\alpha\_t = 0.28$ and $\sigma\_t = 0.96$, the text printed the exact prediction $\hat{\mathbf{v}} = (-0.15, 0.88)$.
    1. On a VP path $\alpha\_t^2 + \sigma\_t^2 = 1$. Show that $\hat{\mathbf{x}}\_0 = \alpha\_t \mathbf{x} - \sigma\_t \hat{\mathbf{v}}$ and $\hat{\boldsymbol\epsilon} = \sigma\_t \mathbf{x} + \alpha\_t \hat{\mathbf{v}}$, and recover the printed $\hat{\mathbf{x}}\_0$ and $\hat{\boldsymbol\epsilon}$ by hand. Rounding the inputs to two digits costs about $0.01$.
    1. Write $\alpha\_t = \cos\phi\_t$ and $\sigma\_t = \sin\phi\_t$. Show that the velocity is $\mathbf{u}\_t = \dot\phi\_t\\, \mathbf{v}$, so that $\mathbf{v}$ is the velocity per unit of angle, and deduce the factor $2/\pi$ of the cosine path.
    1. For the VP path of this section show that $\dot\phi\_t = \beta(t)\\, \alpha\_t / (2 \sigma\_t)$. Evaluate it at $t = 0.5$ and recover the printed velocity $(-0.22, 1.29)$ from $\hat{\mathbf{v}}$, to within the rounding of the first part.
1. <a id="ex_gaussian-paths-prediction-targets" name="ex_gaussian-paths-prediction-targets"></a>**Velocity, noise and clean-point targets.** On the linear path, take the posterior mean of $\mathbf{x}\_t = (1 - t)\mathbf{x}\_0 + t\boldsymbol\epsilon$.
    1. Show that the marginal velocity equals both $(\mathbf{x} - \hat{\mathbf{x}}\_0)/t$ and $(\hat{\boldsymbol\epsilon} - \mathbf{x})/(1 - t)$.
    1. By the first part, an error in $\hat{\mathbf{x}}\_0$ reaches the velocity divided by $t$, and an error in $\hat{\boldsymbol\epsilon}$ divided by $1 - t$. Near which end of the path is each prediction a poor source of the velocity, and how does this explain why a noise model is never queried at $\alpha = 0$? (Exercise [Conditioning of prediction targets](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#ex_mdl-flow-matching-transport-target-conditioning) of [Section 38.7](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#sec_mdl-flow-matching-transport) works out the propagation of errors between all targets on the cosine path.)
    1. Show that the velocity loss of $\mathbf{u}\_{\boldsymbol\theta} = (\mathbf{x} - \hat{\mathbf{x}}\_{0,\boldsymbol\theta})/t$ equals the clean-point loss $\mathbb{E}\\|\hat{\mathbf{x}}\_{0,\boldsymbol\theta} - \mathbf{x}\_0\\|^2$ weighted by $1/t^2$, and the velocity loss of $\mathbf{u}\_{\boldsymbol\theta} = (\hat{\boldsymbol\epsilon}\_{\boldsymbol\theta} - \mathbf{x})/(1 - t)$ equals the noise loss weighted by $1/(1 - t)^2$. Which times does flow matching emphasize relative to each of the two unweighted losses?
1. <a id="ex_gaussian-paths-loss-floor" name="ex_gaussian-paths-loss-floor"></a>[code] **The loss floor.** Use `oracle` and `floor_and_excess`.
    1. Plot the floor of the velocity target on the linear path and of the noise target on the VP path against $t$ on a grid in $(0, 1)$. Where is each largest? The printed training loss is a mean over $1{,}000$ minibatches of $512$ points; estimate its standard error from `losses_v`, and compare it with the gap between the printed training loss and the floor.
    1. Let $\boldsymbol\Sigma$ be the covariance matrix of the mixture, with eigenvalues $\kappa\_1, \kappa\_2$. For Gaussian data with this covariance, show that the velocity floor on the linear path at time $t$ is $\sum\_i \kappa\_i / \big((1 - t)^2 \kappa\_i + t^2\big)$. Add this curve to the plot, and explain why it cannot lie below the floor of the mixture. Why do the two floors agree at both ends of the path?
    1. The score target $-\boldsymbol\epsilon/\sigma\_t$ has the floor of the noise target divided by $\sigma\_t^2$. Evaluate it on the VP path at $t = 0.01$, $0.1$ and $0.5$, and explain why no network is trained on this target with $t$ uniform on $(0, 1)$.
    1. The noise model's training loss is about a tenth of the velocity model's. Is it the better model? At the VP times $t \in \\{0.1, 0.5, 0.9\\}$ measure each network's error against the oracle in a common unit, $\mathbb{E}\\|\hat{\mathbf{x}}\_0 - \hat{\mathbf{x}}\_0^\star\\|^2$, where $\hat{\mathbf{x}}\_0^\star$ comes from `oracle`. Convert `ema_eps` with `vp.x0_eps`, and `ema_v` with `eps_from_velocity` followed by $\hat{\mathbf{x}}\_0 = (\mathbf{x}\_t - \sigma\_t \hat{\boldsymbol\epsilon})/\alpha\_t$. Use the factors $c\_t$ of the text to explain why the raw losses differ so much. Which comparison ranks the two models: the raw losses, their excesses over the floors, or the errors in a common unit?

    *Part (d) is adapted from CMU 10-799, [Homework 2](https://kellyyutonghe.github.io/10799S26/assets/pdf/hw2.pdf) (Spring 2026), Question 3(a).*
1. <a id="ex_gaussian-paths-ladder-spacing" name="ex_gaussian-paths-ladder-spacing"></a>**Ladder spacing in high dimensions.** ● Let the data be a single point at the origin of $\mathbb{R}^d$, so that $p\_{\tilde\sigma} = \mathcal{N}(\mathbf{0}, \tilde\sigma^2 \mathbf{I})$, and let the ladder be geometric with ratio $q = \tilde\sigma\_{i-1}/\tilde\sigma\_i \gt  1$.
    1. Show that $r = \\|\mathbf{x}\\|$ for $\mathbf{x} \sim p\_{\tilde\sigma}$ satisfies $\mathbb{E}[r^2] = d\tilde\sigma^2$ and $\textrm{Var}[r^2] = 2d\tilde\sigma^4$, and conclude that $r$ is approximately $\mathcal{N}(\tilde\sigma\sqrt d, \tilde\sigma^2/2)$ for large $d$.
    1. A chain that leaves level $i - 1$ with a sample of $p\_{\tilde\sigma\_{i-1}}$ enters level $i$ at a radius that lies, with high probability, in $\tilde\sigma\_{i-1}(\sqrt d \pm 3/\sqrt 2)$. Show that $p\_{\tilde\sigma\_i}$ puts the mass $\Phi\big(\sqrt{2d}(q - 1) + 3q\big) - \Phi\big(\sqrt{2d}(q - 1) - 3q\big)$ on this interval, where $\Phi$ is the standard normal distribution function. Why does a mass near zero mean that the chain starts the level where the network has seen almost no training inputs?
    1. Song & Ermon (2020) choose $q$ so that this mass is about one half. Solve for $q$ at $d = 3072$, the dimension of CIFAR-10 images, and count the levels from $\tilde\sigma = 50$ down to $0.01$. Compare with the $232$ levels of their CIFAR-10 model.
    1. The top level must also be coarse enough to merge the modes. Two equal Gaussian components at $\pm\mu$ with variance $v$ have a single mode exactly when $\mu^2 \le v$ (Exercise [Mode merging](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#ex_mdl-fokker-planck-probability-flow-mode-merging) of [Section 38.5](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck-probability-flow)). Use this criterion on the two lower modes of the mixture to estimate the noise level at which they merge, and compare it with the ladder's top level of $3$.

5. <a id="ex_gaussian-paths-memorization" name="ex_gaussian-paths-memorization"></a>[code] **The exact optimum memorizes.** A finite training set is itself a distribution, a mixture of point masses, and its exact velocity field is known. Bertrand et al. (2025) take as their starting point that following this field from noise reproduces the training points, and ask why trained networks generalize instead.
    1. Draw $64$ points from the mixture and train `TimeMLP(256, 3)` with `regression_loss(linear, 'velocity')` on batches drawn from these points only.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` is the empirical distribution (also pass the `device`), and its `velocity` method is the exact field for $t \gt  0$. Follow it and the trained network from the same $2{,}000$ standard Gaussian starts, with $100$ straight steps $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}\_t(\mathbf{x})/100$ at $t = 1, 0.99, \ldots, 0.01$. For both sets of samples, plot the histogram of the distance to the nearest training point.
    1. Which field reproduces the training set, and which produces new points? Bertrand et al. argue that the noise in the regression targets is not what makes the network generalize. Repeat the first two parts with $1{,}024$ training points, and describe how the two histograms change.

[Discussions](https://d2l.discourse.group/t/36888)

