# Diffusion Models <a id="chap_diffusion" name="chap_diffusion"></a>

## Table of Contents

- [Denoising and the Score](#sec_diffusion-denoising)
  - [The Running Example](#the-running-example)
  - [The Optimal Denoiser](#the-optimal-denoiser)
    - [Noise and the Regression Target](#noise-and-the-regression-target)
    - [Tweedie's Formula](#tweedie-s-formula)
    - [A Trained Score](#a-trained-score)
    - [Scores and Normalizers](#scores-and-normalizers)
  - [Limits of a Single Noise Level](#limits-of-a-single-noise-level)
    - [Choosing the Noise Level](#choosing-the-noise-level)
    - [Blindness to Mode Weights](#blindness-to-mode-weights)
    - [Sampling with a Score](#sampling-with-a-score)
  - [Denoising Images](#denoising-images)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Gaussian Paths: Diffusion and Flow Matching](#sec_diffusion-gaussian-paths)
  - [Paths from Data to Noise](#paths-from-data-to-noise)
    - [Signal, Noise and the Log-SNR](#signal-noise-and-the-log-snr)
    - [The DDPM Chain](#the-ddpm-chain)
    - [Annealing through Noise Levels](#annealing-through-noise-levels)
  - [Regression onto the Marginal Field](#regression-onto-the-marginal-field)
    - [Conditional Targets and Marginal Fields](#conditional-targets-and-marginal-fields)
    - [Equivalent Targets](#equivalent-targets)
    - [The Loss Floor](#the-loss-floor)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Sampling by Integration](#sec_diffusion-integration)
  - [Transport of Probability Mass](#transport-of-probability-mass)
  - [Euler's Method on the Probability-Flow ODE](#euler-s-method-on-the-probability-flow-ode)
    - [From One Point to the Data Mean](#from-one-point-to-the-data-mean)
    - [Coordinates for Every Path](#coordinates-for-every-path)
    - [The Learned Field](#the-learned-field)
  - [The Ancestral Chain and the Reverse SDE](#the-ancestral-chain-and-the-reverse-sde)
    - [The Ancestral Step](#the-ancestral-step)
    - [The Reverse SDE](#the-reverse-sde)
  - [Samples from Both Samplers](#samples-from-both-samplers)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Diffusion for Images](#sec_diffusion-images)
  - [The Denoising U-Net](#the-denoising-u-net)
    - [Skips, Resolutions and the Time Embedding](#skips-resolutions-and-the-time-embedding)
    - [Conditioning on a Class](#conditioning-on-a-class)
  - [Training and Sampling](#training-and-sampling)
    - [The Loss and the Cost](#the-loss-and-the-cost)
    - [Samples and Predictions](#samples-and-predictions)
    - [The Moving Average](#the-moving-average)
  - [Measuring Sample Quality](#measuring-sample-quality)
    - [Fréchet Distance in Learned Features](#frechet-distance-in-learned-features)
    - [A Reference Value for the Fréchet Distance](#subsec_diffusion-fd-reference)
  - [Guidance](#guidance)
    - [Bayes' Rule on Scores](#bayes-rule-on-scores)
    - [Classifier-Free Guidance](#subsec_diffusion-images-guided)
    - [The Distribution a Guided Sampler Follows](#the-distribution-a-guided-sampler-follows)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Samplers, Inversion and Editing](#sec_diffusion-samplers)
  - [Deterministic and Stochastic Samplers](#deterministic-and-stochastic-samplers)
    - [The DDIM Family and Euler's Method](#the-ddim-family-and-euler-s-method)
    - [Fresh Noise and Long Steps](#fresh-noise-and-long-steps)
  - [Fewer Steps](#fewer-steps)
    - [Skipping Steps on the Running Example](#skipping-steps-on-the-running-example)
    - [Second Order and the Step Grid](#second-order-and-the-step-grid)
    - [Exponential Integrators and Multistep Solvers](#exponential-integrators-and-multistep-solvers)
    - [Quality against Evaluations on Images](#subsec_diffusion-samplers-quality)
    - [Integration Error, Guidance and the Choice of a Sampler](#integration-error-guidance-and-the-choice-of-a-sampler)
  - [Inversion and Editing](#inversion-and-editing)
    - [The Latent Code](#the-latent-code)
    - [Editing by Partial Noising](#editing-by-partial-noising)
    - [Inpainting](#inpainting)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Likelihood, Weighting and the Design Space](#sec_diffusion-design-space)
  - [The Likelihood Bound](#the-likelihood-bound)
    - [The Chain as a Latent-Variable Model](#the-chain-as-a-latent-variable-model)
    - [From the Bound to Weighted Regression](#from-the-bound-to-weighted-regression)
    - [A Number for the Mixture](#a-number-for-the-mixture)
    - [The Simple Loss against the Bound](#the-simple-loss-against-the-bound)
  - [Objectives as Weightings](#objectives-as-weightings)
    - [The Log-SNR Form](#the-log-snr-form)
    - [Weightings of Published Objectives](#weightings-of-published-objectives)
    - [The Time Distribution as Importance Sampling](#the-time-distribution-as-importance-sampling)
  - [The Design Space](#the-design-space)
    - [EDM's Table](#edm-s-table)
    - [Noise Levels and Image Scales](#subsec_diffusion-design-space-scales)
    - [One-Factor Comparisons](#one-factor-comparisons)
    - [Choosing a Recipe](#choosing-a-recipe)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Latent Diffusion and Transformers](#sec_diffusion-latent)
  - [Perceptual Compression](#perceptual-compression)
    - [The Cost of Pixels](#the-cost-of-pixels)
    - [The Autoencoder](#the-autoencoder)
  - [Diffusion in the Latent Space](#diffusion-in-the-latent-space)
    - [The Same Regression on Latents](#the-same-regression-on-latents)
    - [Decoder Tolerance and Model Error](#decoder-tolerance-and-model-error)
  - [The Transformer Backbone](#the-transformer-backbone)
    - [Patches and Tokens](#patches-and-tokens)
    - [Adaptive Layer Norm](#adaptive-layer-norm)
    - [Scaling with Compute](#scaling-with-compute)
  - [Choice of Representation and Backbone](#choice-of-representation-and-backbone)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Few-Step Generation](#sec_diffusion-few-step)
  - [Long Euler Steps](#long-euler-steps)
    - [Euler Steps on the Exact Field](#euler-steps-on-the-exact-field)
    - [Reflow](#reflow)
  - [Flow Maps](#flow-maps)
    - [The Integral of the Velocity](#the-integral-of-the-velocity)
    - [Consistency Models](#consistency-models)
    - [Average Velocity and the MeanFlow Identity](#average-velocity-and-the-meanflow-identity)
  - [Training Flow Maps](#training-flow-maps)
    - [The Three-Mode Mixture](#the-three-mode-mixture)
    - [Fashion-MNIST](#fashion-mnist)
  - [Distribution Matching](#distribution-matching)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)
- [Discrete Diffusion](#sec_diffusion-discrete)
  - [Corrupting Tokens](#corrupting-tokens)
    - [Transition Matrices](#transition-matrices)
    - [The Absorbing Kernel](#the-absorbing-kernel)
  - [The Masked Bound](#the-masked-bound)
    - [The Same Bound, a Different Target](#the-same-bound-a-different-target)
    - [The Posterior of the Absorbing Chain](#the-posterior-of-the-absorbing-chain)
    - [A Weighted Cross-Entropy](#subsec_diffusion-masked-ce)
  - [Sampling by Unmasking](#sampling-by-unmasking)
    - [Parallel Reveals and the Independence Error](#parallel-reveals-and-the-independence-error)
    - [Confidence-Ordered Reveals](#confidence-ordered-reveals)
  - [Trained Denoisers](#trained-denoisers)
    - [The Quantized Mixture](#the-quantized-mixture)
    - [Images as Binary Tokens](#subsec_diffusion-binary-images)
  - [Neighbors and Retrospect](#neighbors-and-retrospect)
    - [Diffusion and Autoregression](#subsec_diffusion-autoregression)
    - [Diffusion Models in Retrospect](#subsec_diffusion-retrospect)
  - [Summary](#summary-9)
  - [Exercises](#exercises-9)
- [Further Reading](#sec_diffusion-further-reading)
  - [Monographs, Courses and Code](#monographs-courses-and-code)
  - [Energy-Based Models and Score Matching](#energy-based-models-and-score-matching)
  - [Image Networks and Guidance](#image-networks-and-guidance)
  - [Evaluation, Memorization and Generalization](#evaluation-memorization-and-generalization)
  - [Samplers, Editing and Inverse Problems](#samplers-editing-and-inverse-problems)
  - [Schedules, Weighting and Likelihood](#schedules-weighting-and-likelihood)
  - [Latents, Text and Video](#latents-text-and-video)
  - [Few-Step Generation](#few-step-generation)
  - [Discrete Diffusion](#discrete-diffusion-3)
  - [Post-Training and Applications Beyond Vision and Text](#post-training-and-applications-beyond-vision-and-text)

The adversarial generators of [Chapter 16](22_chapter_generative-adversarial-networks.md#chap_gans) required a second network, a discriminator or critic, because a generator mapping noise to data has no direct regression target. Diffusion and flow-matching models construct a regression target by progressively corrupting each training example with Gaussian noise. Reversing a small Gaussian noise step requires estimating the conditional expectation of the clean data given the noisy observation.

This perspective unites three lines of work: non-equilibrium thermodynamics and denoising diffusion probabilistic models (DDPM) (Sohl, 2015; Ho, 2020), score-based generative modeling (Song, 2019; Song, 2021), and flow matching or stochastic interpolants (Lipman et al., 2022; Liu et al., 2022; Albergo et al., 2023). In all three formulations, a single neural network learns to predict the clean data (or equivalently the added noise, the score $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$, or the velocity along the path) at every noise level $t \in [0, 1]$, and a numerical sampler integrates those predictions from pure noise at $t = 1$ back to data at $t = 0$.

Replacing the adversarial minimax objective with regression resolves three limitations of GANs: training requires only a single network optimized by squared error, the weighted regression loss provides a variational bound on the log-likelihood (and an exact log-likelihood via the probability-flow ODE), and the likelihood objective penalizes missing modes. Throughout this chapter, our default formulation regresses the velocity along the linear path $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ (Esser et al., 2024), alongside DDPM's noise predictor on the variance-preserving path.

The first three sections develop the complete mathematical and algorithmic core on a two-dimensional mixture of three Gaussians, where the true density, score, posterior mean, and velocity field are available in closed form. [Section 17.4](#sec_diffusion-images) moves to Fashion-MNIST images, introducing the time-conditioned U-Net, Fréchet distance evaluation, and classifier-free guidance. The next four sections examine the sampler ([Section 17.5](#sec_diffusion-samplers)), the likelihood bound and design space ([Section 17.6](#sec_diffusion-design-space)), latent diffusion and transformer backbones ([Section 17.7](#sec_diffusion-latent)), and few-step distillation via flow maps ([Section 17.8](#sec_diffusion-few-step)). Finally, [Section 17.9](#sec_diffusion-discrete) extends diffusion to discrete tokens by replacing Gaussian noise with token masking. Longer mathematical proofs appear in [Chapter 38](35_chapter_mdl-dynamics.md#chap_mdl-dynamics), and external tutorials, courses, and reference implementations are collected in [Further Reading](#sec_diffusion-further-reading).

## Denoising and the Score <a id="sec_diffusion-denoising" name="sec_diffusion-denoising"></a>

A network trained by squared error learns the conditional expectation of its target given its input ([Section 16.7](22_chapter_generative-adversarial-networks.md#sec_gan_beyond)). When we corrupt a clean data point $\mathbf{x}_0 \sim p$ with isotropic Gaussian noise $\sigma \boldsymbol\epsilon$ to form $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$, the optimal least-squares denoiser is therefore the posterior mean $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$. By *Tweedie's formula* (Robbins, 1956; Miyasawa, 1961; Efron, 2011), this posterior mean is directly determined by the gradient of the log-density of the noised data, $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$, known as the *score* function. Moreover, Vincent (2011) showed that regressing a network onto the score of the Gaussian perturbation kernel fits $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ without requiring access to the underlying data density $p$.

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

We want one distribution on which every quantity of the chapter is exact at every noise level, so that each learned field and sampler can be checked against the truth. A mixture of Gaussians in the plane will do. Ours has three components with means $(-2.5, -1.5)$, $(2.5, -1.5)$ and $(0, 2.5)$, mixture weights $\pi_k = 0.5, 0.3, 0.2$, and a common standard deviation $s = 0.5$ per coordinate. The modes are far apart compared with their width, so the density has deep valleys between them, and the unequal weights give a sampler something to get wrong.

The *score* of a density $p$ is the gradient of its logarithm, $\nabla \log p(\mathbf{x})$, a vector field that points in the direction in which the density grows fastest. For the mixture $p(\mathbf{x}) = \sum_k \pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})$ it reads

$$
\begin{aligned}
\nabla \log p(\mathbf{x}) &= \sum_k r_k(\mathbf{x})\, \frac{\boldsymbol\mu_k - \mathbf{x}}{s^2}, \\
r_k(\mathbf{x}) &= \frac{\pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})}{p(\mathbf{x})}.
\end{aligned}
$$

<p align="right">(17.1.1)</p>

<a id="eq_diffusion-mixture-score" name="eq_diffusion-mixture-score"></a>

Each component pulls the point toward its own mean, and the pulls are averaged with the *responsibilities* $r_k(\mathbf{x})$, the posterior probabilities that $\mathbf{x}$ was drawn from component $k$ ([Figure: The score is the gradient of the log-density](#fig_diffusion-score-field)). The weights $\pi_k$ enter only through the responsibilities. Near a mode one responsibility is close to one whatever the weights are, so the weights change the score only in the valleys, where few points lie. The remark looks harmless, but it will decide what a score model can learn.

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

What should a perfect sampler print? The weights $0.5$, $0.3$ and $0.2$, up to sampling noise. In two dimensions the squared distance of a Gaussian draw from its mean is exponentially distributed with mean $2s^2 = 0.5$, so a fraction $e^{-(3s)^2/(2s^2)} = e^{-4.5} \approx 1\%$ of the points stray, and the spread of the rest is a little below $0.5$. We check this on 2,000 draws, the training set of the section's two-dimensional experiments.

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

Pick a noise level $\sigma > 0$, draw a clean point $\mathbf{x}_0 \sim p$ and standard Gaussian noise $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, and form the noisy point $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$. Its density $p_\sigma$ is the data density blurred by a Gaussian of width $\sigma$, positive and smooth everywhere even when $p$ is not. A denoiser $D$ is trained to minimize $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$. Squared error is minimized by the conditional mean of the target given the input, the fact recalled at the start of this section ([Section 16.7](22_chapter_generative-adversarial-networks.md#sec_gan_beyond)), so the optimal denoiser is the *posterior mean* $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$: the average of the clean points that could have produced $\tilde{\mathbf{x}}$, each weighted by how likely it is to have done so.

The same regression can aim at a different target. Given the clean point, the noisy point is Gaussian around it, and the score of this conditional density is

$$
\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)
= \frac{\mathbf{x}_0 - \tilde{\mathbf{x}}}{\sigma^2}
= -\frac{\boldsymbol\epsilon}{\sigma},
$$

<p align="right">(17.1.2)</p>

<a id="eq_diffusion-conditional-score" name="eq_diffusion-conditional-score"></a>

a vector pointing from the noisy point back to the clean one. *Denoising score matching* regresses a vector field $\mathbf{s}_{\boldsymbol\theta}$ onto it (Vincent, 2011):

$$
\begin{aligned}
J_{\mathrm{DSM}}(\boldsymbol\theta)
&= \tfrac12\, \mathbb{E}_{\mathbf{x}_0, \boldsymbol\epsilon}
\Big\| \mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma \boldsymbol\epsilon) + \frac{\boldsymbol\epsilon}{\sigma} \Big\|^2.
\end{aligned}
$$

<p align="right">(17.1.3)</p>

<a id="eq_diffusion-dsm" name="eq_diffusion-dsm"></a>

The minimizer is again a conditional mean, now of the conditional score, and Vincent's theorem identifies it: *the score of the noised data is the posterior mean of the conditional score*,

$$
\mathbb{E}\Big[ -\frac{\boldsymbol\epsilon}{\sigma} \,\Big|\, \tilde{\mathbf{x}} \Big] = \nabla \log p_\sigma(\tilde{\mathbf{x}}).
$$

<p align="right">(17.1.4)</p>

<a id="eq_diffusion-posterior-mean-score" name="eq_diffusion-posterior-mean-score"></a>

The proof is two lines of Bayes' rule. The noisy density is the clean one blurred by the noise, $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0$. Differentiate under the integral, write the gradient of the kernel as the kernel times the gradient of its logarithm, and divide by $p_\sigma(\tilde{\mathbf{x}})$:

$$
\begin{aligned}
\nabla \log p_\sigma(\tilde{\mathbf{x}})
&= \int \frac{p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)}{p_\sigma(\tilde{\mathbf{x}})}\, \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0.
\end{aligned}
$$

The fraction is Bayes' rule for the posterior $p(\mathbf{x}_0 \mid \tilde{\mathbf{x}})$, so the right-hand side is the posterior mean of the conditional score, which is [Eq. 17.1.4](#eq_diffusion-posterior-mean-score). Nothing in the two lines used that the noise is Gaussian; the conditions under which the gradient may move inside the integral are in [Denoising Score Matching](35_chapter_mdl-dynamics.md#sec_mdl-denoising-score-matching).

The regression on per-pair targets therefore fits the score of $p_\sigma$, which we never wrote down. This is the reason the chapter can train generators by regression at all: we cannot evaluate the score of the data, but we can evaluate the score of the noise we added ourselves.

#### Tweedie's Formula <a id="tweedie-s-formula" name="tweedie-s-formula"></a>

The two regressions, onto the clean point and onto $-\boldsymbol\epsilon/\sigma$, have targets related by the map $\mathbf{x}_0 \mapsto (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$, which is affine once $\tilde{\mathbf{x}}$ is given, so their minimizers, two conditional means, are related by the same map. Solving for the posterior mean gives *Tweedie's formula* (Efron, 2011),

$$
\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\, \nabla \log p_\sigma(\tilde{\mathbf{x}}).
$$

<p align="right">(17.1.5)</p>

<a id="eq_diffusion-tweedie" name="eq_diffusion-tweedie"></a>

The best denoiser takes one step of size $\sigma^2$ up the score of the noisy density ([Figure: Tweedie's formula for the mixture…](35_chapter_mdl-dynamics.md#fig_mdl-dyn-tweedie)). A denoiser, a score and a noise predictor are therefore three ways of writing one posterior mean:

$$
\begin{aligned}
\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) &= \tilde{\mathbf{x}} + \sigma^2\, \hat{\mathbf{s}}(\tilde{\mathbf{x}}), \\
\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}}) &= \frac{\tilde{\mathbf{x}} - \hat{\mathbf{x}}_0(\tilde{\mathbf{x}})}{\sigma} = -\sigma\, \hat{\mathbf{s}}(\tilde{\mathbf{x}}).
\end{aligned}
$$

<p align="right">(17.1.6)</p>

<a id="eq_diffusion-three-predictions" name="eq_diffusion-three-predictions"></a>

A network trained to output any one of the three gives the other two.

The smallest case shows what the step does. Let the data be Gaussian, $\mathcal{N}(\boldsymbol\mu, v\mathbf{I})$. Then $p_\sigma = \mathcal{N}(\boldsymbol\mu, (v + \sigma^2)\mathbf{I})$ has the score $-(\tilde{\mathbf{x}} - \boldsymbol\mu)/(v + \sigma^2)$, and Tweedie's formula gives

$$
\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \boldsymbol\mu + \frac{v}{v + \sigma^2}\, (\tilde{\mathbf{x}} - \boldsymbol\mu).
$$

The denoiser shrinks the noisy offset from the mean by the factor $v/(v + \sigma^2)$, and the posterior variance per coordinate is $v\sigma^2/(v + \sigma^2)$. With $v = s^2 = 0.25$ and $\sigma = 0.3$ the factor is $0.74$, and the squared error per coordinate falls from $\sigma^2 = 0.09$ to $0.066$. Away from the valleys the posterior mean of the running example is this shrinkage toward the nearest mean, so over the two coordinates of a point denoising should lower the squared error from $0.18$ to about $0.13$.

#### A Trained Score <a id="a-trained-score" name="a-trained-score"></a>

Does a learned score reach this best denoiser? To find out we need a network, and the chapter uses one small MLP for all its two-dimensional experiments. Besides the point it reads sines and cosines of the noise level (from the next section on, of a time $t \in [0, 1]$ along a path from data to noise). Here the level is fixed and these features do nothing. From the next section on, one network serves every level and must tell nearby levels apart, so the frequencies run from 1 to 64 radians per unit of $t$, and the fastest features complete about ten periods on $[0, 1]$. The positional encodings of [Section 10.4](16_chapter_attention.md#sec_positional-information), built for integer token positions in the thousands, would be nearly constant or linear on this interval. The few-step generators of [Section 17.8](#sec_diffusion-few-step) lower the frequencies again, for a reason given there.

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

One training loop serves the whole chapter: Adam on a fresh minibatch with fresh noise at every step. It also keeps an exponential moving average (EMA) of the weights, which matters from [Section 17.4](#sec_diffusion-images) on; its docstring lists the other options.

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

As a score it is a little less good than that sounds. The score enters the denoiser multiplied by $\sigma^2 = 0.09$, and in expectation the excess error of Tweedie's step over the posterior mean is exactly $\sigma^4$ times the mean squared error of the score; the cross term vanishes because the error of the posterior mean averages to zero given $\tilde{\mathbf{x}}$. The gap of about $0.001$ thus stands for a score error $\tfrac12\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$ of about $0.06$. A denoiser can look nearly perfect while its score is visibly off, and the score is what a sampler follows.

#### Scores and Normalizers <a id="scores-and-normalizers" name="scores-and-normalizers"></a>

Why learn a score rather than a density? A network with a scalar output $E_{\boldsymbol\theta}$, called the *energy*, defines a density through an *energy-based model*,

$$
p_{\boldsymbol\theta}(\mathbf{x}) = \frac{\exp(-E_{\boldsymbol\theta}(\mathbf{x}))}{Z_{\boldsymbol\theta}},
\qquad
Z_{\boldsymbol\theta} = \int \exp(-E_{\boldsymbol\theta}(\mathbf{x}))\, d\mathbf{x}.
$$

<p align="right">(17.1.7)</p>

<a id="eq_diffusion-ebm" name="eq_diffusion-ebm"></a>

The normalizer is what makes learning meaningful: since the total mass is fixed, raising the density on the training points lowers it elsewhere. Unfortunately $Z_{\boldsymbol\theta}$ is an integral over the whole input space that changes with every update, and the gradient of the log-likelihood contains $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$, an expectation that has to be estimated by sampling from the model, in practice with a Markov chain. The score does not see $Z_{\boldsymbol\theta}$ at all, because $Z_{\boldsymbol\theta}$ does not depend on $\mathbf{x}$: $\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta} = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}$.

A field $\mathbf{s}$ is compared with the data by the *Fisher divergence*, the mean squared distance between the two fields where the data lie:

$$
D_{\mathrm{F}}(p, \mathbf{s}) = \tfrac12\, \mathbb{E}_{\mathbf{x} \sim p} \big\| \mathbf{s}(\mathbf{x}) - \nabla \log p(\mathbf{x}) \big\|^2.
$$

<p align="right">(17.1.8)</p>

<a id="eq_diffusion-esm" name="eq_diffusion-esm"></a>

It contains the unknown data score, which *Hyvärinen's identity* (Hyvarinen, 2005) removes by integration by parts: up to a constant, $D_{\mathrm{F}}$ equals $\mathbb{E}_{p}[\tfrac12\|\mathbf{s}\|^2 + \nabla \cdot \mathbf{s}]$, an average over data with no normalizer and no chain ([Learning the Score](35_chapter_mdl-dynamics.md#sec_mdl-score-matching)). Its second term, $\nabla \cdot \mathbf{s}$, the trace of the Jacobian of $\mathbf{s}$, costs one backward pass per input dimension, too many for images. Denoising removes that cost as well: by Vincent's theorem, [Eq. 17.1.3](#eq_diffusion-dsm) is the Fisher divergence to $p_\sigma$ up to a constant.

### Limits of a Single Noise Level <a id="limits-of-a-single-noise-level" name="limits-of-a-single-noise-level"></a>

A denoiser trained at one noise level gives the score of one blurred distribution, $p_\sigma$. To sample $p$ we want the score of $p$, so the first question is which $\sigma$ to choose.

#### Choosing the Noise Level <a id="choosing-the-noise-level" name="choosing-the-noise-level"></a>

A small noise level has two problems. The first is statistical. For data with a smooth density, such as the running example, the target $-\boldsymbol\epsilon/\sigma$ grows like $1/\sigma$ while the score it averages to stays bounded, so at small $\sigma$ the target is mostly noise and the network fits it poorly. Even the exact score leaves the variance of the target around its conditional mean in the loss, and in $d$ dimensions this floor grows like $d/\sigma^2$ as $\sigma$ shrinks ([Denoising Score Matching](35_chapter_mdl-dynamics.md#sec_mdl-denoising-score-matching)). A denoising loss that levels off well above zero is therefore no sign of a bad network.

The second problem matters most for images, which are believed to lie near a low-dimensional set inside pixel space (Bengio et al., 2013). Let us take the extreme case of data on a line in the plane. Noise thickens the line into a band across which $p_\sigma$ is a Gaussian of variance $\sigma^2$, so the score across the band is $-\tilde{x}_2/\sigma^2$ at distance $\tilde{x}_2$ from the line (Exercise [Data on a line](#ex_denoising-data-on-a-line)). Its slope, $-1/\sigma^2$, grows without bound as $\sigma \to 0$. Across the band the target $-\epsilon_2/\sigma$ equals this score exactly, so the trouble is not noise there: the network must represent a field that turns into a cliff across the data set, while along it the targets are mostly noise.

A large noise level has the opposite problem. The regression is well conditioned, but its answer is the score of $p_\sigma$, not of $p$. For one Gaussian component $\mathcal{N}(\boldsymbol\mu, s^2\mathbf{I})$ in $d$ dimensions the two scores are $-(\mathbf{x} - \boldsymbol\mu)/(s^2 + \sigma^2)$ and $-(\mathbf{x} - \boldsymbol\mu)/s^2$, and averaging the squared norm of their difference over $p$ gives the bias

$$
\begin{aligned}
\tfrac12\, \mathbb{E}_p \big\| \nabla \log p_\sigma - \nabla \log p \big\|^2
&= \frac{d\, \sigma^4}{2 s^2 (s^2 + \sigma^2)^2}.
\end{aligned}
$$

The bias grows like $\sigma^4$ at first. For $s = 0.5$ and $d = 2$ it is $0.0004$ at $\sigma = 0.05$, $0.28$ at $\sigma = 0.3$ and $2.6$ at $\sigma = 1$, and the well-separated mixture has nearly the same values. Divided by the size of the clean score, $\tfrac12 \mathbb{E}_p\|\nabla \log p\|^2 = d/(2s^2)$, it becomes $(\sigma^2/(s^2 + \sigma^2))^2$, which depends only on $\sigma/s$. The smoothed score stays within $10\%$ of the clean one, in root-mean-square terms, while $\sigma < s/3 \approx 0.17$, so we should expect the bias to start to matter near there.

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

Between the clean mixtures the Fisher divergence is about $10^{-5}$, four orders of magnitude below the errors of the trained networks, none of which fell below $0.1$, while the KL divergence is $0.07$ nats. A score model trained near the clean data therefore cannot learn the weights: a field with the wrong weights fits as well as one with the right weights ([The Score and the Fisher Divergence](34_chapter_mdl-information-theory.md#sec_mdl-fisher-divergence); Exercise [Score blindness to mixing weights](34_chapter_mdl-information-theory.md#ex_mdl-divergences-distances-score-blindness) of [Section 37.5](34_chapter_mdl-information-theory.md#sec_mdl-scores)). A score can be excellent near the data and still know nothing about how often each mode occurs.

Noise makes the weights visible. As $\sigma$ grows, the components spread into the valleys ([Figure: The running example blurred by Gaussian noise of growing standard…](#fig_diffusion-noise-ladder)), the responsibilities differ where $p_\sigma$ has mass, and the Fisher divergence rises to about $10^{-3}$ at $\sigma = 0.5$ and $10^{-2}$ at $\sigma = 1$, while the KL divergence barely changes. Even at $\sigma = 1$ this Fisher divergence is more than ten times smaller than any error in the sweep, so noise alone does not make the weights easy to learn. What it changes first is that chains can cross the valleys.

![The running example blurred by Gaussian noise of growing standard deviation $\sigma$; crosses mark the component means. As $\sigma$ grows, the valleys between the modes fill in, until at $\sigma = 2$ a single broad bump remains.](img/mdl-diffusion-noise-ladder.svg)

<a id="fig_diffusion-noise-ladder" name="fig_diffusion-noise-ladder"></a>

#### Sampling with a Score <a id="sampling-with-a-score" name="sampling-with-a-score"></a>

A score is enough to draw samples, and the simplest way to do it is more than a century old. Paul Langevin wrote down an equation of this kind in 1908 for a particle in a fluid, pushed by a force and kicked at random by the molecules around it. In discrete form, *Langevin dynamics* starts from any point and repeats

$$
\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2}\, \mathbf{s}(\mathbf{x}) + \sqrt{h}\, \boldsymbol\xi,
\qquad \boldsymbol\xi \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

<p align="right">(17.1.9)</p>

<a id="eq_diffusion-langevin" name="eq_diffusion-langevin"></a>

with a small step size $h$. The drift moves the point up the log-density, and the noise keeps it from collapsing onto a mode. In the continuous-time limit, $p$ is the stationary distribution whenever $\mathbf{s} = \nabla \log p$ ([Sampling with a Score](35_chapter_mdl-dynamics.md#sec_mdl-langevin-sampling)), and a chain run long enough forgets its start. The discrete update is slightly off: for a Gaussian of variance $v$ its stationary variance is $v/(1 - h/(4v))$, a five percent excess for our components at $h = 0.05$. Nothing in the update refers to a density, so any vector field can drive it, including a trained one that is not the gradient of anything.

<a id="denoising-sampling-with-a-score" name="denoising-sampling-with-a-score"></a>

```python
@torch.no_grad()  #@save
def langevin(score_fn, x, step, num_steps):
    """Langevin steps x <- x + step / 2 * score + sqrt(step) * noise."""
    for _ in range(num_steps):
        x = x + step / 2 * score_fn(x) + step ** 0.5 * torch.randn_like(x)
    return x
```

We start 2,000 chains from $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$, so that each mode receives about a third of them, and run 2,000 steps at $h = 0.05$ with five fields: the exact score of $p$; the exact scores of $p_\sigma$ at $\sigma = 1$ and at $\sigma = 0.3$, printed as `p_1` and `p_0.3`; and the two networks of the sweep trained at $\sigma = 0.3$, used as if they were the score of $p$. The exact field at $0.3$ is the one the networks were trained to imitate, so it tells us which of their behavior is the noise level's and which is their own.

With the exact score of $p$, should the chains end with the weights $0.5$, $0.3$ and $0.2$? They should, if 2,000 steps are long enough for a chain to forget its start. The chains at $\sigma = 1$ should sample $p_\sigma$, whose components have variance $s^2 + \sigma^2 = 1.25$ per coordinate, five times that of $p$. The calculation for the perfect sampler, with $2 \cdot 1.25$ in place of $2s^2$, predicts $e^{-2.25/2.5} \approx 41\%$ strays and a spread near $1$, only about twice the data's.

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

The exact score of $p$ drives every chain into a mode with the right local spread, but the mode weights remain at their initial values ($\approx 1/3$ each). Because the valleys between modes lie 10 to 12 nats above the modes in $-\log p$, the expected Kramers escape time is on the order of $10^6$ steps at $h = 0.05$ (Exercise [Escaping a mode](#ex_denoising-escaping-mode)); 2,000 steps cannot mix across modes. Conversely, at $\sigma = 1$ the noise fills the valleys, allowing the chains to mix and recover the true weights ($0.5, 0.3, 0.2$), but they sample the wide distribution $p_1$ (with component variance $s^2 + \sigma^2 = 1.25$, yielding $\approx 41\%$ strays and a spread near $1$).

The networks trained at $\sigma = 0.3$ approximate the score of $p_{0.3}$ (component variance $0.34$, $\approx 4\%$ strays, and spread $\approx 0.6$). Although the exact score of $p_{0.3}$ barely mixes across its 7-to-9-nat barriers in 2,000 steps (shifting the heaviest mode by at most $0.03$), the learned networks move more mass between modes because their approximation errors in the data-sparse valleys create artificial drift channels.

Thus, a single noise level faces a fundamental trade-off: small $\sigma$ preserves sharp modes but traps chains and leaves the Fisher divergence blind to mode weights, whereas large $\sigma$ mixes rapidly across modes but samples a heavily smoothed density. [Section 17.2](#sec_diffusion-gaussian-paths) resolves this by annealing across all noise levels from coarse to fine.

### Denoising Images <a id="denoising-images" name="denoising-images"></a>

Does any of this survive outside the plane? Nothing in the denoising loss depends on the dimension of the data, so it applies to images unchanged. What we lose is the yardstick: the posterior mean of images cannot be computed, so we compare the network with the best denoiser we can compute, a linear one. We use Fashion-MNIST ([Section 3.2](08_chapter_linear-classification.md#sec_fashion_mnist)) with pixel values scaled to $[-1, 1]$, loaded and shown by two small helpers, and noise of standard deviation $\sigma = 0.5$. The network is four $3 \times 3$ convolutions with 32 channels and SiLU activations, trained by the same loop as the score network for 600 steps with minibatches of 128 images and fresh noise for each. We train it twice, from two seeds, so that whatever it achieves comes with a second run beside it. It predicts the noise $\boldsymbol\epsilon$, so by [Eq. 17.1.6](#eq_diffusion-three-predictions) its output divided by $-\sigma$ is a score of the noisy images in $784$ dimensions, obtained without ever writing down a density, and $\tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ is the denoised image.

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
D_{\mathrm{lin}}(\tilde{\mathbf{x}}) = \boldsymbol\mu + \boldsymbol\Sigma (\boldsymbol\Sigma + \sigma^2 \mathbf{I})^{-1} (\tilde{\mathbf{x}} - \boldsymbol\mu).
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

The noisy input has a per-pixel squared error of $\sigma^2 = 0.25$, the optimal linear (Wiener) filter achieves $\approx 0.045$, and both four-layer convolutional networks reach $\approx 0.031$ ($30\%$ lower error, separated by more than 20 standard errors). While the Wiener filter shrinks every image toward a single global linear subspace, leaving blurred edges and background grain, the convolutional network projects noisy points toward the nonlinear manifold of garment images (compare Exercise [Data on a line](#ex_denoising-data-on-a-line)). Because the posterior mean averages over all clean images consistent with $\tilde{\mathbf{x}}$, however, fine high-frequency texture destroyed by the noise is still replaced by a smooth average. Turning a denoiser into a sharpness-preserving generator requires integrating across noise levels ([Section 17.2](#sec_diffusion-gaussian-paths) and [Section 17.3](#sec_diffusion-integration)).

### Summary <a id="summary" name="summary"></a>

Minimizing the squared denoising error $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ for $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ recovers the posterior mean $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$. By Vincent's theorem and Tweedie's formula, $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$, so predicting the clean point $\hat{\mathbf{x}}_0$, the noise $\hat{\boldsymbol\epsilon}$, and the score $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma$ are affine reparameterizations of a single conditional expectation. Learning the score avoids both the intractable normalizing constant $Z_{\boldsymbol\theta}$ of energy-based models and the Jacobian trace $\nabla \cdot \mathbf{s}$ of explicit score matching. A single noise level $\sigma$, however, faces a sharp trade-off: small $\sigma$ produces high-variance targets, steep gradients near low-dimensional data manifolds, blindness of the Fisher divergence to mode weights, and non-mixing Langevin chains, whereas large $\sigma$ mixes rapidly and recovers mode weights but samples only the heavily smoothed density $p_\sigma$.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_denoising-learning-without-normalization" name="ex_denoising-learning-without-normalization"></a>**Learning without normalization.** Consider the one-dimensional model
   $\tilde{p}(x) = \exp(-E(x))$ with $E(x) = (x - \mu)^2 / (2 \tau^2)$,
   fit to data $x_1, \ldots, x_n$ that take at least two distinct values.
    1. Maximize $\sum_i \log \tilde{p}(x_i)$ over $\mu$ and $\tau$ without
       normalizing. What does $\tilde{p}$ look like away from the data as the
       objective approaches its supremum?
    1. Repeat with the normalized model $\tilde{p} / Z$. Which term of the
       objective prevents the failure of the first part, and what is the
       maximizer?
    1. A network energy usually ends in a linear layer with an output bias
       $c$. Show that the normalized density [Eq. 17.1.7](#eq_diffusion-ebm) does
       not depend on $c$. What does gradient ascent on
       $-\sum_i E_{\boldsymbol{\theta}}(\mathbf{x}_i)$ alone do to $c$?
1. <a id="ex_denoising-log-normal-weight" name="ex_denoising-log-normal-weight"></a>[code] **Estimating the normalizer.** A direct way to compute the
   normalizer $Z = \int e^{-E(\mathbf{x})}\, d\mathbf{x}$ of an energy
   is importance sampling ([Rejection and Importance Sampling](33_chapter_mdl-probability-statistics.md#sec_mdl-bayes-importance)): draw
   $\mathbf{x}_1, \ldots, \mathbf{x}_n$ from a proposal $q$ and average the
   weights $w_i = e^{-E(\mathbf{x}_i)} / q(\mathbf{x}_i)$, whose mean is
   $Z$. Take $E(\mathbf{x}) = \|\mathbf{x} - \mathbf{m}\|^2 / 2$, so that
   the target is $\mathcal{N}(\mathbf{m}, \mathbf{I})$ up to normalization,
   and the proposal $q = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. Derive
       $w / Z = \exp(\mathbf{m}^\top \mathbf{x} - \|\mathbf{m}\|^2 / 2)$ and
       show with the moment generating function of a Gaussian that
       $\mathbb{E}_q[w / Z] = 1$ and
       $\mathbb{E}_q[(w / Z)^2] = \exp(\|\mathbf{m}\|^2)$. Conclude that the
       relative standard error of the $n$-sample estimate is
       $\sqrt{(e^{\|\mathbf{m}\|^2} - 1) / n}$. How many samples give a
       relative error of $0.1$ when $\|\mathbf{m}\|^2 = 20$?
    1. Let $\mathbf{m}$ be the all-ones vector in $d$ dimensions, so that
       the proposal is only one standard deviation off in each coordinate.
       With $n = 10^5$, estimate $Z$ for $d \in \{2, 4, 8, 16, 32\}$, report
       the ratio of the estimate to the true $Z = (2\pi)^{d/2}$ and the
       *effective sample size* $(\sum_i w_i)^2 / \sum_i w_i^2$, and compare
       both with the predictions of the first part (the effective sample size
       should be close to $n\, e^{-\|\mathbf{m}\|^2}$). Why does it exceed its prediction once
       $d$ is large, and what does this imply for it as a diagnostic?
    1. An image has hundreds of thousands of coordinates. What do your
       results say about estimating the normalizer of an energy-based model
       of images, and about training one by maximum likelihood?
1. <a id="ex_denoising-data-on-a-line" name="ex_denoising-data-on-a-line"></a>**Data on a line.** Let the data lie on the first coordinate axis of
   $\mathbb{R}^2$, $\mathbf{x}_0 = (u, 0)$ with $u \sim q$ for a smooth positive
   density $q$ on $\mathbb{R}$, so that $p$ has no density on $\mathbb{R}^2$.
    1. Show that
       $p_\sigma(\tilde{\mathbf{x}}) = q_\sigma(\tilde{x}_1)\, \mathcal{N}(\tilde{x}_2;\, 0, \sigma^2)$,
       where $q_\sigma$ is $q$ blurred by $\mathcal{N}(0, \sigma^2)$, and
       write the score $\nabla \log p_\sigma$.
    1. Show that the second component of the score has mean square
       $1 / \sigma^2$ under $p_\sigma$ and slope $-1 / \sigma^2$ in
       $\tilde{x}_2$. What happens to both as $\sigma \to 0$, and what does
       this mean for a network that must represent the score at a small noise
       level?
    1. Apply Tweedie's formula [Eq. 17.1.5](#eq_diffusion-tweedie). What does the
       optimal denoiser do to each coordinate of $\tilde{\mathbf{x}}$, and
       which geometric operation does it perform?
    1. Let the data lie on a $k$-dimensional linear subspace of
       $\mathbb{R}^d$ instead. Compute the mean square of the component of the
       score orthogonal to the subspace.
1. <a id="ex_denoising-regression-identity" name="ex_denoising-regression-identity"></a>**Two-point data and the loss floor.** Let
   $p = \tfrac12 \delta_{-1} + \tfrac12 \delta_{+1}$ in one dimension,
   noised at level $\sigma$.
    1. Compute the posterior mean $\mathbb{E}[x_0 \mid \tilde{x}]$ by Bayes'
       rule, and show that it equals
       $\tilde{x} + \sigma^2 \frac{d}{d\tilde{x}} \log p_\sigma(\tilde{x})$,
       as Tweedie's formula [Eq. 17.1.5](#eq_diffusion-tweedie) requires.
    1. What does the optimal denoiser return for $\tilde{x} = 0$? Why is
       this the best answer under squared error even though it is not a
       possible clean value?
    1. Write the minimum of [Eq. 17.1.3](#eq_diffusion-dsm) as
       $\frac{1}{2 \sigma^4}\, \mathbb{E}\big[\operatorname{tr} \textrm{Cov}(\mathbf{x}_0 \mid \tilde{\mathbf{x}})\big]$,
       and show that it is positive for every data distribution that is not
       concentrated on a single point.
    1. For the two-point data, write the minimum as a one-dimensional
       integral over $\tilde{x}$ and evaluate it by quadrature for
       $\sigma \in \{0.25, 0.5, 1, 2\}$. Multiply each value by $2\sigma^2$ to
       express it in the units of the noise-prediction loss. Explain why this
       rescaled floor vanishes as $\sigma \to 0$, and why it also vanishes as
       $\sigma \to \infty$.
1. <a id="ex_denoising-linear-denoiser" name="ex_denoising-linear-denoiser"></a>[code] **The best linear denoiser.**
    1. Show that the Wiener filter [Eq. 17.1.10](#eq_diffusion-wiener) minimizes
       $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ among all affine
       maps $D$ for every data distribution with mean $\boldsymbol{\mu}$ and
       covariance $\boldsymbol{\Sigma}$, and that its squared error per pixel
       is $\frac{1}{d} \sum_i \sigma^2 \lambda_i / (\lambda_i + \sigma^2)$,
       where $\lambda_1, \ldots, \lambda_d$ are the eigenvalues of
       $\boldsymbol{\Sigma}$.
    1. Compute this prediction at $\sigma = 0.5$ from `Sigma` and compare it
       with the printed error of `x_lin`.
    1. Count the eigenvalues of `Sigma` above $\sigma^2$ for
       $\sigma \in \{0.25, 0.5, 1\}$, and plot a few of the corresponding
       eigenvectors as images. What does the filter keep at each noise level?
1. <a id="ex_denoising-escaping-mode" name="ex_denoising-escaping-mode"></a>[code] **Escaping a mode.** ● Model the valley between the two lower modes
   of the running example in one dimension by the equal mixture of
   $\mathcal{N}(-2.5, 0.25)$ and $\mathcal{N}(2.5, 0.25)$, with potential
   $U = -\log p$, wells at $a = \pm 2.5$, and the barrier at $b = 0$. When
   the barrier height $\Delta U = U(b) - U(a)$ is large compared with one,
   Kramers' formula (Kramers, 1940) gives the expected time for the
   diffusion $dX = -\tfrac12 U'(X)\, dt + dW$, the continuous-time limit of
   [Eq. 17.1.9](#eq_diffusion-langevin), to pass from one well to the other:

   $$
   \tau \approx \frac{4 \pi}{\sqrt{U''(a)\, |U''(b)|}}\, e^{\Delta U}.
   $$

    1. Compute $\Delta U$, $U''(a)$ and $U''(b)$, and convert $\tau$ into a
       number of Langevin steps at $h = 0.05$.
    1. Mode 3 of the running example lies about $4.7$ from mode 1 (and from
       mode 2), closer than the $5$ between the two lower modes. Evaluate $U = -\log p$ of the running example along the
       segment between the two means, read off the barrier height, and
       estimate the crossing time in the same way. How many of 2,000 chains
       should cross from mode 1 to mode 3 in 2,000 steps?
    1. Repeat the first part for $p_\sigma$ at $\sigma = 0.3$ and
       $\sigma = 1$, treating the result as an order of magnitude where
       $\Delta U$ is small, and use it to explain the weights of the
       $\sigma = 1$ chains. How many of 2,000 chains should cross in 2,000
       steps at $\sigma = 0.3$, and does the printed row of `p_0.3` agree?
       The networks trained at $\sigma = 0.3$ move at least twice as much
       mass. What does that say about the learned field between the modes?

[Discussions](https://d2l.discourse.group/t/36818)

## Gaussian Paths: Diffusion and Flow Matching <a id="sec_diffusion-gaussian-paths" name="sec_diffusion-gaussian-paths"></a>

As [Section 17.1](#sec_diffusion-denoising) showed, a single noise level $\sigma$ cannot serve both mixing and sharp generation: at small $\sigma$ Langevin chains are trapped in their initial modes, whereas at large $\sigma$ they mix across modes but sample a heavily blurred density. The remedy is to connect the data distribution at $t = 0$ to a unit Gaussian at $t = 1$ along a continuous *Gaussian path* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$, and to walk from high noise down to zero noise.

Denoising diffusion probabilistic models (DDPM) (Ho, 2020), score-based models (Song, 2019; Song, 2021), and flow matching (Lipman et al., 2022; Liu et al., 2022; Albergo et al., 2023) all train a single time-conditioned network across levels $t \in [0, 1]$ by least-squares regression. Because every common training target (the clean point $\mathbf{x}_0$, the noise $\boldsymbol\epsilon$, the score $\nabla \log p_t(\mathbf{x}_t)$, the velocity $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$, and the angular velocity $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$) is an affine function of $\mathbf{x}_t$ and the posterior mean $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$, a network trained on any one target determines all the others. In this section we define the standard Gaussian paths and their shared log signal-to-noise ratio (log-SNR) clock, verify annealed Langevin sampling on exact scores, derive conditional flow matching and the target conversion dictionary, and verify our trained networks against the exact loss floor on the three-mode mixture.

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

The noisy point of the previous section, $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$, becomes a path once $\sigma$ grows with time. This path keeps the data at full size and lets the noise grow until the data are negligible. Its variance grows without bound, hence the name *variance-exploding* (VE) path. A network on it sees inputs whose size grows with the noise, so one set of weights has to handle inputs of size one and, in Song and Ermon's model of CIFAR-10 images, inputs fifty times larger. Most models therefore shrink the data as the noise grows, which keeps every input near unit size. A *Gaussian path* is a pair of functions $\alpha_t$ and $\sigma_t$ on $t \in [0, 1]$ that defines the noisy point

$$
\mathbf{x}_t = \alpha_t\, \mathbf{x}_0 + \sigma_t\, \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

<p align="right">(17.2.1)</p>

<a id="eq_diffusion-gaussian-path" name="eq_diffusion-gaussian-path"></a>

starting from $(\alpha_0, \sigma_0) = (1, 0)$. Unlike the VE path, the two paths in common use end at pure noise, $(\alpha_1, \sigma_1) = (0, 1)$, or nearly so.

The *variance-preserving* (VP) path of DDPM (Ho, 2020) keeps $\alpha_t^2 + \sigma_t^2 = 1$, so data of unit variance keep unit variance. A rate $\beta(t) = \beta_{\min} + (\beta_{\max} - \beta_{\min})\, t$, growing linearly from $\beta_{\min} = 0.1$ to $\beta_{\max} = 20$, sets how fast it forgets the data. In each instant $dt$ the signal loses the fraction $\beta(t)\, dt$ of its variance, so the surviving fraction is the exponential of minus the integrated rate:

$$
\begin{aligned}
\bar\alpha_t &:= \alpha_t^2 = \exp\Big(-\int_0^t \beta(r)\, dr\Big), \\
\log \bar\alpha_t &= -\big(0.1\, t + 9.95\, t^2\big).
\end{aligned}
$$

The numbers $0.1$ and $20$ are not arbitrary. They are DDPM's first and last step variances, $10^{-4}$ and $0.02$, multiplied by its $1{,}000$ steps, and the next subsection shows how the steps become a rate. At the end of the path $\bar\alpha_1 = e^{-10.05} \approx 4 \cdot 10^{-5}$, close enough to pure noise for any purpose. Followed through time, one point of the VP path performs an Ornstein--Uhlenbeck process, a random walk pulled toward the origin ([The Ornstein--Uhlenbeck Process](35_chapter_mdl-dynamics.md#sec_mdl-ornstein-uhlenbeck)), on a clock that speeds up: the pull and the variance of the noise both scale with $\beta(t)$, which is two hundred times larger at the end than at the start.

The *linear* path of flow matching and rectified flow (Lipman et al., 2022; Liu et al., 2022; Albergo et al., 2023) draws a straight line from each clean point to its noise:

$$
\alpha_t = 1 - t, \qquad \sigma_t = t.
$$

<p align="right">(17.2.2)</p>

<a id="eq_diffusion-linear-path" name="eq_diffusion-linear-path"></a>

It is the simplest path that ends exactly at noise, and each example travels along its line at constant speed. That simplicity made it the path of the chapter's default model and of many image generators since 2024 (Esser et al., 2024).

When do two paths, at different times, tell a denoiser the same thing? What a denoiser can infer from $\mathbf{x}_t$ depends only on the ratio of signal to noise, measured as the *log-SNR* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$. To see why, multiply a noisy point by $c = 1/(\alpha_t + \sigma_t)$. The coefficients of $c\alpha_t \mathbf{x}_0 + c\sigma_t \boldsymbol\epsilon$ add up to one, so the result is a point of the linear path, at the time $\sigma_t/(\alpha_t + \sigma_t)$, with the same ratio of signal to noise. Multiplying by a known number loses nothing, so the rescaled point carries the same information as $\mathbf{x}_t$.

Two paths, read at times of equal $\lambda$, therefore hold the same information about the clean point, and the log-SNR is a clock that all paths share. It runs from $+\infty$ at the data down to $-\infty$ at pure noise. The linear path covers all of it, and the VP path stops near $\lambda = -10$. Choosing a path thus amounts to choosing how fast this clock runs, which decides where training and sampling spend their time.

`GaussianPath` holds $\alpha_t$ and $\sigma_t$, computes the log-SNR and draws $\mathbf{x}_t$. Its constructors build the VP path, the linear path and a third path, the cosine path, which we meet below.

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

Halfway in time the VP path is already mostly noise, with $\alpha = 0.28$ and $\lambda \approx -2.5$, and at $t = 0.9$ it keeps two percent of the signal against the linear path's ten. It crosses $\lambda = 0$ near $t = 0.26$ and so spends three quarters of its time where noise dominates ([Figure: Two Gaussian paths on one clock](#fig_diffusion-paths)).

![Two Gaussian paths on one clock. (a) The signal coefficient $\alpha_t$ (solid) and the noise coefficient $\sigma_t$ (dashed) of the variance-preserving path, with $\beta(t)$ rising from $0.1$ to $20$, and of the linear path. (b) Their log-SNR $\lambda_t$, clipped to $[-10, 10]$. The variance-preserving path reaches the noisy regime much earlier.](img/mdl-diffusion-paths.svg)

<a id="fig_diffusion-paths" name="fig_diffusion-paths"></a>

For small images this is wasteful. Nichol & Dhariwal (2021) observed that on images of $32$ and $64$ pixels on a side the last stretch of DDPM's schedule contributes little, because the image is gone long before $t = 1$. Their *cosine path* sets $\alpha_t = \cos\frac{\pi t}{2}$, up to a small offset near the data, and $\sigma_t = \sin\frac{\pi t}{2}$. It is again a VP path, but its $\bar\alpha_t$ falls almost linearly through the middle and changes slowly at both ends, so less time is spent where the image has already disappeared.

> **The Clock**
>
> Data sit at $t = 0$ and noise at $t = 1$ throughout the book, and every sampler runs from $t = 1$ down to $0$. Flow-matching papers reverse time ([Figure: One clock and the papers' clock](35_chapter_mdl-dynamics.md#fig_mdl-dyn-time-conventions)): substitute $1 - t$ for their $t$, read their noise $\mathbf{x}_0$ as our $\boldsymbol\epsilon$ and their data $\mathbf{x}_1$ as our $\mathbf{x}_0$, and flip the sign of every velocity.

Papers on diffusion write the same quantities in several notations. [Table: Notation of the diffusion chapter](#tab_diffusion-notation) is for reference: it collects the symbols the chapter uses from here on and how papers write them. It can be skipped on a first reading and consulted when a paper's notation gets in the way.

Notation of the diffusion chapter. Later sections add a few symbols of their own where they arise.

<a id="tab_diffusion-notation" name="tab_diffusion-notation"></a>

| symbol | meaning | papers write |
|:--|:--|:--|
| $t \in [0, 1]$ | time along the path: data at $0$, noise at $1$ | data at $t = 1$ in flow matching; an integer step in DDPM |
| $\mathbf{x}_0$, $\boldsymbol\epsilon$, $\mathbf{x}_t$ | a clean point, standard Gaussian noise, the noisy point | $\mathbf{x}_1$ for data, $\mathbf{x}_0$ for noise in flow matching |
| $\alpha_t$, $\sigma_t$ | signal and noise coefficients of the path | $\sqrt{\bar\alpha_t}$, $\sqrt{1 - \bar\alpha_t}$ in DDPM, whose $\alpha_t$ is $1 - \beta_t$ |
| $\bar\alpha_t = \alpha_t^2$, $\beta(t)$ | squared signal coefficient of the VP path, its rate | |
| $k$, $T$, $\beta_k$ | step of the DDPM chain, number of steps, variance added at step $k$ | $t$ for $k$ |
| $\lambda_t$ | log-SNR, $\log(\alpha_t^2 / \sigma_t^2)$ | $-\gamma(t)$ in VDM |
| $\sigma$, $\tilde\sigma_i$ | a noise level of the VE path; level $i$ of a ladder | $\sigma_i$ for $\tilde\sigma_i$ |
| $p_t$, $\nabla \log p_t$ | density of $\mathbf{x}_t$, its score | |
| $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$ | posterior means of $\mathbf{x}_0$ and $\boldsymbol\epsilon$ given $\mathbf{x}_t$; with a subscript $\boldsymbol\theta$, a network's predictions of them | $D_{\boldsymbol\theta}$ (a denoiser), $\boldsymbol\epsilon_{\boldsymbol\theta}$ |
| $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol\theta}$ | marginal velocity of the path; a network that predicts it | $u_t$, $v_t$ in flow matching, with the opposite sign |
| $\mathbf{v}$ | $\alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$, the target of $\mathbf{v}$-prediction | |
| $\pi_k$, $\boldsymbol\mu_k$, $s$ | weights, means and standard deviation of the mixture's components (here $k$ indexes components) | |

#### The DDPM Chain <a id="the-ddpm-chain" name="the-ddpm-chain"></a>

The VP path was not born as a path. Ho (2020) defined a Markov chain of $T$ small steps, each shrinking the point a little and adding a little noise,

$$
\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol{\epsilon}_k,
\qquad k = 1, \ldots, T,
$$

<p align="right">(17.2.3)</p>

<a id="eq_diffusion-forward" name="eq_diffusion-forward"></a>

with independent standard Gaussians $\boldsymbol\epsilon_k$ and step variances $\beta_k \in (0, 1)$. Each step maps unit variance to unit variance, and because the noises are independent Gaussians, $k$ steps compose into a single draw,

$$
\mathbf{x}_k = \sqrt{\bar\alpha_k}\, \mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\, \boldsymbol{\epsilon},
\qquad \bar\alpha_k = \prod_{j=1}^{k} (1 - \beta_j),
$$

<p align="right">(17.2.4)</p>

<a id="eq_diffusion-marginal" name="eq_diffusion-marginal"></a>

in which the surviving signal is the product of the factors of all steps so far ([DDPM and the Variance-Preserving SDE](35_chapter_mdl-dynamics.md#sec_mdl-ddpm-discretized-sde) gives the induction). This closed form is why training never simulates the chain: any $\mathbf{x}_k$ is one Gaussian draw away from $\mathbf{x}_0$.

Place the steps at the times $t_k = k/T$ and choose $\beta_k = 1 - \bar\alpha_{t_k} / \bar\alpha_{t_{k-1}}$. The product telescopes to $\bar\alpha_{t_k}$, and the chain is the VP path read on a grid. On a fine grid $\beta_k \approx \beta(t_k)/T$, so the step variances and the rate are one quantity, counted per step and per unit time. [Figure: The graphical model of a diffusion model](#fig_diffusion-forward-reverse) shows the forward chain and the reverse chain that generation runs.

![The graphical model of a diffusion model. The forward process (top) is a fixed Markov chain of Gaussian transitions from the data $\mathbf{x}_0$ to noise $\mathbf{x}_T$; the reverse process (bottom) is a learned chain of Gaussian transitions whose means a network predicts.](img/mdl-diffusion-forward-reverse.svg)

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

Which step variances does our path give for $T = 1000$? From $\beta_k \approx \beta(t_k)/T$ we expect about $10^{-4}$ for the first step and $0.02$ for the last. The grid lists the times from the noise end, so its first entries belong to the last step.

<a id="gaussian-paths-the-chain-view-1" name="gaussian-paths-the-chain-view-1"></a>

```python
a, _ = vp.grid(1000)
print(f'beta_1 = {1 - (a[-2] / a[-1]) ** 2:.1e}, '
      f'beta_T = {1 - (a[0] / a[1]) ** 2:.4f}, alpha_bar_T = {a[0] ** 2:.1e}')
```

The steps grow from $1.1 \cdot 10^{-4}$ to $0.0198$, close to the linear schedule of Ho et al., which runs from $10^{-4}$ to $0.02$. After a thousand steps a factor $\sqrt{\bar\alpha_T} \approx 0.007$ of the data survives.

#### Annealing through Noise Levels <a id="annealing-through-noise-levels" name="annealing-through-noise-levels"></a>

Does a walk through many noise levels do what one level could not? The scores of the blurred mixture are known exactly, so we can test this before training any network, walking down the VE path of the previous section. We run the Langevin update $\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\nabla \log p(\mathbf{x}) + \sqrt{h}\,\boldsymbol\xi$ of [Section 17.1](#sec_diffusion-denoising), with fresh Gaussian noise $\boldsymbol\xi$, down a *ladder* of ten noise levels $\tilde\sigma_i$, evenly spaced in log scale from $3$ down to $0.05$. Each level takes $100$ steps on the exact score and starts where the previous level stopped. Its step size $h_i = 0.1\, \tilde\sigma_i^2$ shrinks with the square of the level, so that the noise of each step, $\sqrt{h_i} \approx 0.3\, \tilde\sigma_i$, stays a fixed fraction of the current blur.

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

This *annealed Langevin dynamics* sampled the first generator of this kind, the noise-conditional score network of Song (2019). One network takes the noise level as an input and is trained by denoising score matching at every level of the ladder, weighted by $\tilde\sigma_i^2$ ([Scores Across Noise Levels](35_chapter_mdl-dynamics.md#sec_mdl-score-based-generative-modeling)). Its levels, step sizes and step counts were set by hand, which in high dimensions is delicate (Exercise [Ladder spacing in high dimensions](#ex_gaussian-paths-ladder-spacing)). A path replaces the ten levels by a continuum, and one network must learn them all.

### Regression onto the Marginal Field <a id="regression-onto-the-marginal-field" name="regression-onto-the-marginal-field"></a>

One network is to serve every point of the path. We first decide what it should learn there, then find a regression that teaches it without knowing the answer.

#### Conditional Targets and Marginal Fields <a id="conditional-targets-and-marginal-fields" name="conditional-targets-and-marginal-fields"></a>

The network of the previous section learned, at one noise level, the score, and with it, through Tweedie's formula, the posterior mean of the clean point, $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$. At every time this one object gives the score and tells a noisy point which way to move. It depends on the whole data distribution and is unknown. Condition on the clean point as well, and the problem becomes trivial: given $\mathbf{x}_0$, the best guess of $\mathbf{x}_0$ is $\mathbf{x}_0$ itself.

A sampler will need to know which way to move a noisy point, so let us ask the network for that directly. One clean point and one draw of noise move with the *conditional velocity* $\dot{\mathbf{x}}_t = \dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$, which on the linear path is the constant $\boldsymbol\epsilon - \mathbf{x}_0$. Many such points pass through a given $\mathbf{x}$ at time $t$, each heading its own way, and the cloud as a whole moves there with their average velocity,

$$
\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\dot\alpha_t\, \mathbf{x}_0 + \dot\sigma_t\, \boldsymbol\epsilon \,\big|\, \mathbf{x}_t = \mathbf{x}\big],
$$

<p align="right">(17.2.5)</p>

<a id="eq_diffusion-marginal-velocity" name="eq_diffusion-marginal-velocity"></a>

the *marginal velocity*. Where only one clean point can have produced $\mathbf{x}$, it is that point's velocity; where several can, it is their average, weighted by how likely each is.

For the mixture this field is exact. Given the mode, $\mathbf{x}_0$ and $\boldsymbol\epsilon$ are jointly Gaussian with $\mathbf{x}_t$, so their conditional means are linear in $\mathbf{x}_t$, and `velocity` averages them over the modes with the modes' posterior probabilities.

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
&\mathbb{E}_{t,\, \mathbf{x}_0,\, \boldsymbol\epsilon}\, \big\| \mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon) \big\|^2 \\
&\qquad = \mathbb{E}_{t,\, \mathbf{x}_t}\, \big\| \mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - \mathbf{u}_t(\mathbf{x}_t) \big\|^2 + C.
\end{aligned}
$$

<p align="right">(17.2.6)</p>

<a id="eq_diffusion-cfm-loss" name="eq_diffusion-cfm-loss"></a>

The two sides have the same minimizer, so a network trained on per-example velocities learns the marginal one ([Flow Matching](35_chapter_mdl-dynamics.md#sec_mdl-flow-matching) gives the proof). We never need $\mathbf{u}_t$ to learn it, just as the denoiser never needed the score. [Figure: The conditional and the marginal views of the linear path on the…](#fig_diffusion-blueprint) shows both views on the mixture. With $\mathbf{x}_t = \mathbf{x}$ fixed, the conditional velocity $\boldsymbol\epsilon - \mathbf{x}_0$ of the linear path equals $(\mathbf{x} - \mathbf{x}_0)/t$, and the figure draws its negative, the direction in which a sampler moves.

![The conditional and the marginal views of the linear path on the mixture, computed exactly. (a) The conditional path of one clean point $\mathbf{x}_0$ from the heaviest mode: circles of radius $2\sigma_t$ around $\alpha_t\mathbf{x}_0$ at five times from $0$ to $1$. (b) The marginal path: contours of $p_t$ at the same times. (c) The conditional field $-(\mathbf{x} - \mathbf{x}_0)/t$ at $t = 0.5$, pointing toward that one point. (d) The marginal field $-\mathbf{u}_{0.5}(\mathbf{x})$, the posterior average of the conditional fields.](img/mdl-diffusion-blueprint.svg)

<a id="fig_diffusion-blueprint" name="fig_diffusion-blueprint"></a>

`target` computes the per-example target on any path, and the training below asks it for the velocity. `rates` supplies $\dot\alpha_t$ and $\dot\sigma_t$ for it by forward-mode differentiation, so no path needs its derivatives written by hand. The other kinds, and `x0_eps`, which turns a prediction back into $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$, wait for the next subsection.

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

DDPM's network predicts the noise, and others predict the clean point. Does the choice change what the network learns? At a fixed $\mathbf{x}_t$ these are not different quantities. Taking the posterior mean of both sides of [Eq. 17.2.1](#eq_diffusion-gaussian-path) gives $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$ with $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$, so each determines the other.

The score is a third view of the same object. Tweedie's formula of the previous section says that $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla \log p_\sigma(\tilde{\mathbf{x}})$ for $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$. We apply it with $\alpha_t \mathbf{x}_0$ in the role of the clean point and $\sigma_t$ as the noise level. Then $\alpha_t \hat{\mathbf{x}}_0 = \mathbf{x}_t + \sigma_t^2 \nabla \log p_t(\mathbf{x}_t)$, and the score is

$$
\nabla \log p_t(\mathbf{x}_t) = \frac{\alpha_t \hat{\mathbf{x}}_0 - \mathbf{x}_t}{\sigma_t^2} = -\frac{\hat{\boldsymbol\epsilon}}{\sigma_t}.
$$

<p align="right">(17.2.7)</p>

<a id="eq_diffusion-score-eps" name="eq_diffusion-score-eps"></a>

The score points from $\mathbf{x}_t$ toward the scaled posterior mean, and it is the noise prediction divided by $-\sigma_t$.

The marginal velocity [Eq. 17.2.5](#eq_diffusion-marginal-velocity) is $\dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$, and eliminating $\hat{\mathbf{x}}_0$ between it and the score gives the score–velocity identity

$$
\mathbf{u}_t(\mathbf{x}) = \frac{\dot\alpha_t}{\alpha_t}\, \mathbf{x} - \Big(\sigma_t \dot\sigma_t - \sigma_t^2 \frac{\dot\alpha_t}{\alpha_t}\Big) \nabla \log p_t(\mathbf{x}).
$$

<p align="right">(17.2.8)</p>

<a id="eq_diffusion-score-velocity" name="eq_diffusion-score-velocity"></a>

On the linear path, where $\dot\alpha_t = -1$ and $\dot\sigma_t = 1$, it reads

$$
\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})}{1 - t}.
$$

<p align="right">(17.2.9)</p>

<a id="eq_diffusion-linear-dictionary" name="eq_diffusion-linear-dictionary"></a>

The velocity is a known multiple of the point plus a known multiple of the score, both fixed by the path. A velocity model is a score model in disguise.

Many image models use a fifth target, *$\mathbf{v}$-prediction* (Salimans & Ho, 2022), with $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$. On a VP path we may write $\alpha_t = \cos\phi_t$ and $\sigma_t = \sin\phi_t$, and then $\mathbf{v} = d\mathbf{x}_t/d\phi_t$ is the velocity per unit of angle instead of per unit of time. On the cosine path without its small offset, $\phi_t = \pi t/2$, and $\mathbf{v}$ is $2/\pi$ times the velocity (Exercise [From $\mathbf{v}$ to the velocity](#ex_gaussian-paths-v-to-velocity)). Salimans and Ho introduced it for samplers with very few steps, which query the network mostly at low signal-to-noise ratio. There a noise prediction yields the clean point only after division by a small $\alpha_t$, while $\mathbf{v}$ yields it without any division.

All five targets are affine functions of $\mathbf{x}_t$ and one posterior mean, with coefficients that depend only on the path and the time. We call the exact posterior mean the *oracle*, the predictor a perfect network would learn whatever its target, and the conversions between targets the *dictionary*. [Table: Network targets on a Gaussian path](35_chapter_mdl-dynamics.md#tab_mdl-score-noise-velocity) lists the dictionary in full. `target` reads it in one direction, from $(\mathbf{x}_0, \boldsymbol\epsilon)$ to a target of any kind, and `x0_eps`, defined beside it above, reads it back, from a prediction of any kind to $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$. A network trained on one target therefore defines all of them, and so does a network trained on another path, read at the time of equal log-SNR.

Let us watch the dictionary at one point. For the mixture, `oracle` returns the exact $\hat{\mathbf{x}}_0$ and $\hat{\boldsymbol\epsilon}$, so any loss or sampler can use it in place of a network. At the point $(0.5, -0.5)$ of the VP path at $t = 0.5$, where $\alpha = 0.28$ and $\sigma = 0.96$, we print every target. The last line rescales the point by $1/(\alpha + \sigma)$ onto the linear path at equal log-SNR, $t = 0.773$, and evaluates the exact field `velocity` there, a different formula at a different point. It should return $\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$, which the first two lines let us compute in advance.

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

The clean point is predicted at $(0.29, -0.98)$, inside the triangle of the three means $(-2.5, -1.5)$, $(2.5, -1.5)$ and $(0, 2.5)$ and near none of them, because at $\alpha = 0.28$ the posterior still spreads over all three modes. The score is the noise prediction divided by $-0.96$, and the field of the linear path returns $(0.15, 0.75) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$. Five targets on two paths come from one posterior mean.

Which target should we train, then? A network that reached the oracle would not care. A real network does not reach it, and two practical facts decide. First, a noise predictor says nothing about the clean point at pure noise, where $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ divides by zero, so it belongs on a path whose $\alpha_t$ stays positive, such as VP. Second, the targets weigh the times differently. On the linear path the velocity loss is the noise loss weighted by $1/(1 - t)^2$ and the clean-point loss weighted by $1/t^2$ (Exercise [Velocity, noise and clean-point targets](#ex_gaussian-paths-prediction-targets)), so equal squared errors in the velocity mean small errors of the noise near the noise end and small errors of the clean point near the data. In practice three pairs dominate: the velocity on the linear path, $\mathbf{v}$ on a cosine path and the noise on a VP path. None of the three is wrong, and the dictionary converts between them.

DDPM's *simple loss* (Ho, 2020) regresses onto the noise,

$$
\begin{aligned}
L_{\textrm{simple}}(\boldsymbol\theta)
&= \mathbb{E}_{t,\, \mathbf{x}_0,\, \boldsymbol\epsilon}\, \big\| \boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon,\, t) \big\|^2 .
\end{aligned}
$$

<p align="right">(17.2.10)</p>

<a id="eq_diffusion-simple-loss" name="eq_diffusion-simple-loss"></a>

The per-example score, that of the conditional density $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ of $\mathbf{x}_t$ given $\mathbf{x}_0$, is $-\boldsymbol\epsilon/\sigma_t$, so the simple loss is denoising score matching at every level, weighted by $\sigma_t^2$ ([DDPM and the Variance-Preserving SDE](35_chapter_mdl-dynamics.md#sec_mdl-ddpm-discretized-sde)). Ho et al. derived it from a variational bound on the likelihood and then dropped the bound's weights over $t$, because the samples looked better without them. Our second model makes DDPM's choice, the noise target on the VP path, and changes nothing else.

<a id="gaussian-paths-four-targets-one-oracle-2" name="gaussian-paths-four-targets-one-oracle-2"></a>

```python
torch.manual_seed(2)
net_eps, ema_eps, losses_eps = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), regression_loss(vp, 'eps'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
```

If both networks trained well, the dictionary says that they hold the same posterior mean despite their different paths and targets. The loss floor lets us check.

#### The Loss Floor <a id="the-loss-floor" name="the-loss-floor"></a>

Why did the velocity loss level off near $5$? A target contains the noise of its own example, which no network can predict from $\mathbf{x}_t$. Even the oracle keeps the conditional variance of the target, averaged over the path. This *loss floor*, which the previous section met at one noise level, is the constant $C$ of [Eq. 17.2.6](#eq_diffusion-cfm-loss). Once $\mathbf{x}_t$ is fixed, the noise is $(\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$, so every target is $c_t \mathbf{x}_0$ plus a function of $\mathbf{x}_t$, and its floor at time $t$ is

$$
c_t^2\; \mathbb{E}\, \textrm{tr}\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t].
$$

The clean point has $c_t = 1$, the noise $c_t = -\alpha_t/\sigma_t$, the velocity of the linear path $c_t = -1/t$. The targets differ only in how much they magnify one posterior variance.

Near the data we can predict the number. At $t = 0.1$ the modes are still far apart compared with the noise, so the posterior is that of a single Gaussian mode, with variance $s^2 \sigma_t^2 / (\alpha_t^2 s^2 + \sigma_t^2)$ per coordinate. Multiplied by $c_t^2$ and summed over the two coordinates, it gives the noise floor $2\alpha_t^2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ and the velocity floor $2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ of the linear path, where $\sigma_t = t$. With $s = 0.5$, the VP path ($\alpha = 0.95$, $\sigma = 0.32$) has a noise floor of about $1.37$, and the linear path ($\alpha = 0.9$, $\sigma = 0.1$) a velocity floor of $2.35$.

The cell measures each floor on a million draws, at three times and averaged over $t$, with its standard error. Any network's loss splits into the floor plus the mean squared distance between its prediction and the oracle's, because the oracle's error is uncorrelated with every function of $\mathbf{x}_t$. The cell therefore measures the excess of the averaged network over the floor directly, as that distance (column `excess`), and prints the training loss of the last $1{,}000$ steps beside it (column `train loss`). The last line reads the velocity network as a noise predictor on the VP path: `eps_from_velocity` moves each point to the linear path at equal log-SNR, asks the velocity network there, and converts its answer to $\hat{\boldsymbol\epsilon}$ with `x0_eps`.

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

The floors at $t = 0.1$ match our single-mode analytical estimate within $0.01$. Along the path the two floors move in opposite directions: the noise floor is largest near $t = 0$ (where small noise is indistinguishable from within-mode variance) and falls to $0.002$ at $t = 0.9$, whereas the velocity floor rises to $\approx 9$ at $t = 0.9$ before settling to $\operatorname{tr}\textrm{Cov}[\mathbf{x}_0]$ at $t = 1$ (Exercise [The loss floor](#ex_gaussian-paths-loss-floor)). Averaged over $t \sim U(0, 1)$, the floors differ by an order of magnitude ($0.54$ for noise vs. $4.9$ for velocity) because of the target scaling $c_t^2$ and the different clocks of the two paths.

Both trained networks reach their theoretical floors: the mean squared error against the exact oracle (`excess`) is $0.0002$ for the noise network and $0.001$ for the velocity network, well below the Monte Carlo standard error of the floor itself. Moreover, when the linear-path velocity network is queried as a VP noise predictor via `eps_from_velocity`, it achieves the exact same loss ($0.540$) and excess ($0.0002$) as the network trained directly on the VP noise target. Both networks have learned the same underlying posterior mean. (A raw score target $-\boldsymbol\epsilon/\sigma_t$ divides the noise floor by $\sigma_t^2$ and diverges as $t \to 0$, which is why score networks weight the DSM objective by $\sigma_t^2$, reducing it to noise prediction.) Turning these learned fields into samples is the subject of [Section 17.3](#sec_diffusion-integration).

### Summary <a id="summary-2" name="summary-2"></a>

A Gaussian path $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ interpolates between clean data at $t = 0$ and Gaussian noise at $t = 1$, and all such paths share a canonical clock given by the log signal-to-noise ratio $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$. Annealing across noise levels resolves the single-level dilemma because high-noise levels establish global mode weights across smoothed valleys while low-noise levels sharpen each mode. Regressing onto per-example conditional targets ($\mathbf{x}_0$, $\boldsymbol\epsilon$, $-\boldsymbol\epsilon/\sigma_t$, $\mathbf{v}$, or $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$) trains a network to output the corresponding conditional expectation given $\mathbf{x}_t$; since all five targets are affine functions of $\mathbf{x}_t$ and $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$, a single trained predictor determines all five across any Gaussian path. Finally, every per-example regression objective has a positive loss floor $c_t^2\, \mathbb{E}\operatorname{tr}\textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$ arising from the unobserved noise realization, so predictor accuracy is measured by the excess loss above this floor rather than by the raw training loss.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_gaussian-paths-v-to-velocity" name="ex_gaussian-paths-v-to-velocity"></a>**From $\mathbf{v}$ to the velocity.** At the point $\mathbf{x} = (0.5, -0.5)$ of the VP path at $t = 0.5$, where $\alpha_t = 0.28$ and $\sigma_t = 0.96$, the text printed the exact prediction $\hat{\mathbf{v}} = (-0.15, 0.88)$.
    1. On a VP path $\alpha_t^2 + \sigma_t^2 = 1$. Show that $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x} - \sigma_t \hat{\mathbf{v}}$ and $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x} + \alpha_t \hat{\mathbf{v}}$, and recover the printed $\hat{\mathbf{x}}_0$ and $\hat{\boldsymbol\epsilon}$ by hand. Rounding the inputs to two digits costs about $0.01$.
    1. Write $\alpha_t = \cos\phi_t$ and $\sigma_t = \sin\phi_t$. Show that the velocity is $\mathbf{u}_t = \dot\phi_t\, \mathbf{v}$, so that $\mathbf{v}$ is the velocity per unit of angle, and deduce the factor $2/\pi$ of the cosine path.
    1. For the VP path of this section show that $\dot\phi_t = \beta(t)\, \alpha_t / (2 \sigma_t)$. Evaluate it at $t = 0.5$ and recover the printed velocity $(-0.22, 1.29)$ from $\hat{\mathbf{v}}$, to within the rounding of the first part.
1. <a id="ex_gaussian-paths-prediction-targets" name="ex_gaussian-paths-prediction-targets"></a>**Velocity, noise and clean-point targets.** On the linear path, take the posterior mean of $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$.
    1. Show that the marginal velocity equals both $(\mathbf{x} - \hat{\mathbf{x}}_0)/t$ and $(\hat{\boldsymbol\epsilon} - \mathbf{x})/(1 - t)$.
    1. By the first part, an error in $\hat{\mathbf{x}}_0$ reaches the velocity divided by $t$, and an error in $\hat{\boldsymbol\epsilon}$ divided by $1 - t$. Near which end of the path is each prediction a poor source of the velocity, and how does this explain why a noise model is never queried at $\alpha = 0$? (Exercise [Conditioning of prediction targets](35_chapter_mdl-dynamics.md#ex_mdl-flow-matching-transport-target-conditioning) of [Section 38.7](35_chapter_mdl-dynamics.md#sec_mdl-flow-matching-transport) works out the propagation of errors between all targets on the cosine path.)
    1. Show that the velocity loss of $\mathbf{u}_{\boldsymbol\theta} = (\mathbf{x} - \hat{\mathbf{x}}_{0,\boldsymbol\theta})/t$ equals the clean-point loss $\mathbb{E}\|\hat{\mathbf{x}}_{0,\boldsymbol\theta} - \mathbf{x}_0\|^2$ weighted by $1/t^2$, and the velocity loss of $\mathbf{u}_{\boldsymbol\theta} = (\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \mathbf{x})/(1 - t)$ equals the noise loss weighted by $1/(1 - t)^2$. Which times does flow matching emphasize relative to each of the two unweighted losses?
1. <a id="ex_gaussian-paths-loss-floor" name="ex_gaussian-paths-loss-floor"></a>[code] **The loss floor.** Use `oracle` and `floor_and_excess`.
    1. Plot the floor of the velocity target on the linear path and of the noise target on the VP path against $t$ on a grid in $(0, 1)$. Where is each largest? The printed training loss is a mean over $1{,}000$ minibatches of $512$ points; estimate its standard error from `losses_v`, and compare it with the gap between the printed training loss and the floor.
    1. Let $\boldsymbol\Sigma$ be the covariance matrix of the mixture, with eigenvalues $\kappa_1, \kappa_2$. For Gaussian data with this covariance, show that the velocity floor on the linear path at time $t$ is $\sum_i \kappa_i / \big((1 - t)^2 \kappa_i + t^2\big)$. Add this curve to the plot, and explain why it cannot lie below the floor of the mixture. Why do the two floors agree at both ends of the path?
    1. The score target $-\boldsymbol\epsilon/\sigma_t$ has the floor of the noise target divided by $\sigma_t^2$. Evaluate it on the VP path at $t = 0.01$, $0.1$ and $0.5$, and explain why no network is trained on this target with $t$ uniform on $(0, 1)$.
    1. The noise model's training loss is about a tenth of the velocity model's. Is it the better model? At the VP times $t \in \{0.1, 0.5, 0.9\}$ measure each network's error against the oracle in a common unit, $\mathbb{E}\|\hat{\mathbf{x}}_0 - \hat{\mathbf{x}}_0^\star\|^2$, where $\hat{\mathbf{x}}_0^\star$ comes from `oracle`. Convert `ema_eps` with `vp.x0_eps`, and `ema_v` with `eps_from_velocity` followed by $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$. Use the factors $c_t$ of the text to explain why the raw losses differ so much. Which comparison ranks the two models: the raw losses, their excesses over the floors, or the errors in a common unit?

    *Part (d) is adapted from CMU 10-799, [Homework 2](https://kellyyutonghe.github.io/10799S26/assets/pdf/hw2.pdf) (Spring 2026), Question 3(a).*
1. <a id="ex_gaussian-paths-ladder-spacing" name="ex_gaussian-paths-ladder-spacing"></a>**Ladder spacing in high dimensions.** ● Let the data be a single point at the origin of $\mathbb{R}^d$, so that $p_{\tilde\sigma} = \mathcal{N}(\mathbf{0}, \tilde\sigma^2 \mathbf{I})$, and let the ladder be geometric with ratio $q = \tilde\sigma_{i-1}/\tilde\sigma_i > 1$.
    1. Show that $r = \|\mathbf{x}\|$ for $\mathbf{x} \sim p_{\tilde\sigma}$ satisfies $\mathbb{E}[r^2] = d\tilde\sigma^2$ and $\textrm{Var}[r^2] = 2d\tilde\sigma^4$, and conclude that $r$ is approximately $\mathcal{N}(\tilde\sigma\sqrt d, \tilde\sigma^2/2)$ for large $d$.
    1. A chain that leaves level $i - 1$ with a sample of $p_{\tilde\sigma_{i-1}}$ enters level $i$ at a radius that lies, with high probability, in $\tilde\sigma_{i-1}(\sqrt d \pm 3/\sqrt 2)$. Show that $p_{\tilde\sigma_i}$ puts the mass $\Phi\big(\sqrt{2d}(q - 1) + 3q\big) - \Phi\big(\sqrt{2d}(q - 1) - 3q\big)$ on this interval, where $\Phi$ is the standard normal distribution function. Why does a mass near zero mean that the chain starts the level where the network has seen almost no training inputs?
    1. Song & Ermon (2020) choose $q$ so that this mass is about one half. Solve for $q$ at $d = 3072$, the dimension of CIFAR-10 images, and count the levels from $\tilde\sigma = 50$ down to $0.01$. Compare with the $232$ levels of their CIFAR-10 model.
    1. The top level must also be coarse enough to merge the modes. Two equal Gaussian components at $\pm\mu$ with variance $v$ have a single mode exactly when $\mu^2 \le v$ (Exercise [Mode merging](35_chapter_mdl-dynamics.md#ex_mdl-fokker-planck-probability-flow-mode-merging) of [Section 38.5](35_chapter_mdl-dynamics.md#sec_mdl-fokker-planck-probability-flow)). Use this criterion on the two lower modes of the mixture to estimate the noise level at which they merge, and compare it with the ladder's top level of $3$.

5. <a id="ex_gaussian-paths-memorization" name="ex_gaussian-paths-memorization"></a>[code] **The exact optimum memorizes.** A finite training set is itself a distribution, a mixture of point masses, and its exact velocity field is known. Bertrand et al. (2025) take as their starting point that following this field from noise reproduces the training points, and ask why trained networks generalize instead.
    1. Draw $64$ points from the mixture and train `TimeMLP(256, 3)` with `regression_loss(linear, 'velocity')` on batches drawn from these points only.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` is the empirical distribution (also pass the `device`), and its `velocity` method is the exact field for $t > 0$. Follow it and the trained network from the same $2{,}000$ standard Gaussian starts, with $100$ straight steps $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$ at $t = 1, 0.99, \ldots, 0.01$. For both sets of samples, plot the histogram of the distance to the nearest training point.
    1. Which field reproduces the training set, and which produces new points? Bertrand et al. argue that the noise in the regression targets is not what makes the network generalize. Repeat the first two parts with $1{,}024$ training points, and describe how the two histograms change.

[Discussions](https://d2l.discourse.group/t/36888)

## Sampling by Integration <a id="sec_diffusion-integration" name="sec_diffusion-integration"></a>

A network trained along a Gaussian path predicts, at every noise level $t \in [0, 1]$, the marginal velocity $\mathbf{u}_t(\mathbf{x})$ (or equivalently the score $\nabla \log p_t(\mathbf{x})$). Why does integrating this deterministic vector field backward from $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ at $t = 1$ to $t = 0$ produce samples distributed according to $p_0$, with the exact mode weights $0.5, 0.3, 0.2$ that fixed-level Langevin chains missed?

The guarantee comes from the *continuity equation* of probability transport. Because each conditional Gaussian cloud $p_t(\mathbf{x} \mid \mathbf{x}_0)$ satisfies conservation of mass under its conditional velocity, averaging over $p(\mathbf{x}_0)$ shows that the marginal density $p_t$ is transported by the posterior-mean velocity $\mathbf{u}_t(\mathbf{x})$. Song (2021) formulated deterministic sampling via this *probability-flow ODE*, while Ho (2020) sampled via a stochastic reverse Markov chain; as we will show, each ancestral step of DDPM decomposes to first order into an Euler step of the probability-flow ODE plus a Langevin step at the current noise level. In this section we derive both samplers, express the ODE in path-agnostic $(\bar{\mathbf{x}}, \bar\sigma)$ coordinates, and compare the trained networks against the exact oracle on the three-mode mixture.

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

Each section runs as a notebook of its own, so the cell below rebuilds what we need from [Section 17.2](#sec_diffusion-gaussian-paths): the three-mode mixture and two of its paths, the variance-preserving (VP) path and the linear path. It also defines the exact posterior means $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ of the mixture at any point and noise level, which the code calls `oracle`, as in the previous section. Then it retrains two networks, one for each sampler of this section: a velocity model on the linear path for the flow, and a noise model on the VP path for DDPM's chain. The recipe is that of the previous section with half as many steps, and twenty thousand steps suffice. To show this, the cell prints the mean training loss over the last thousand steps, to be compared with the floors of the previous section, about $4.9$ for the velocity and $0.54$ for the noise. Both trainings together take about a minute on one GPU.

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

Let us start with what a velocity field does to a density. Take a cloud of points distributed as $p_t$ and let every point move for a short time with the velocity $\mathbf{u}_t(\mathbf{x})$ at its position. No point is created or destroyed, so the density at $\mathbf{x}$ can change only by the mass that flows in minus the mass that flows out. The mass crossing a small window per unit time is the density times the velocity, $p_t \mathbf{u}_t$. What this flow carries out of a small box around $\mathbf{x}$, net and per unit volume, is its divergence $\nabla \cdot (p_t \mathbf{u}_t) = \sum_i \partial (p_t u_{t,i}) / \partial x_i$, and the density there falls at exactly that rate. This is the *continuity equation* of fluid mechanics:

$$
\frac{\partial p_t(\mathbf{x})}{\partial t} = -\nabla \cdot \big(p_t(\mathbf{x})\, \mathbf{u}_t(\mathbf{x})\big).
$$

When a density and a field satisfy it, points that follow the field keep the density of the path at every time, forward or backward. Does the marginal velocity of [Section 17.2](#sec_diffusion-gaussian-paths) satisfy it together with $p_t$?

Take one clean point $\mathbf{x}_0$ first. Its noisy versions form the Gaussian cloud $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$, and each point of the cloud moves with the conditional velocity $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$, where $\boldsymbol\epsilon = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$ is the noise that put it at $\mathbf{x}$. This field, call it $\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)$, moves this one cloud correctly: a point that keeps its noise $\boldsymbol\epsilon$ sits at $\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ at every time, a draw from the cloud, so the cloud and its field satisfy the continuity equation. The marginal density $p_t$ is the average of the clouds over the data, and the equation is linear in the density, so averaging the clouds' equations gives one for $p_t$ with the averaged mass flow on the right. By Bayes' rule, $p(\mathbf{x}_0)\, p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})\, p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$, so this flow is

$$
\begin{aligned}
\mathbb{E}_{\mathbf{x}_0}\big[p_t(\mathbf{x} \mid \mathbf{x}_0)\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big]
&= p_t(\mathbf{x})\, \mathbb{E}\big[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \,\big|\, \mathbf{x}_t = \mathbf{x}\big] \\
&= p_t(\mathbf{x})\, \mathbf{u}_t(\mathbf{x}).
\end{aligned}
$$

The posterior average in the middle is how the marginal velocity was defined. So the mass that all the clouds together carry across $\mathbf{x}$ is the density there times the marginal velocity, and $p_t$ and $\mathbf{u}_t$ satisfy the continuity equation. The samplers of the following sections rest on this result. [Section 38.7](35_chapter_mdl-dynamics.md#sec_mdl-flow-matching-transport) proves it with the conditions it needs.

A reader may object that averaged velocities do not produce averaged trajectories, and the objection is right. The conditional paths (straight lines, on the linear path) pass through every point at every time and cross one another everywhere, while two trajectories of one field never meet at the same time, because a point has only one velocity at a given time. A sample that follows $\mathbf{u}_t$ follows no conditional path at all. [Figure: Conditional paths and trajectories on the linear path, for a mixture…](#fig_diffusion-crossing-paths) draws both kinds of curve for a mixture of two Gaussians in one dimension: the noise drawn in orange belongs to a clean point in the right mode, and its trajectory ends in the left one. The argument above says nothing about single trajectories; it says that the field reproduces the *density* at every time, and the density is all a sampler needs.

![Conditional paths and trajectories on the linear path, for a mixture of two Gaussians in one dimension. Time runs from the data at $t = 0$ (bottom) to the noise at $t = 1$ (top), and the shading is the density $p_t$. (a) The conditional paths of nine pairs of a clean point $\mathbf{x}_0$ (cross) and a noise $\boldsymbol\epsilon$ (dot) are straight lines, and they cross. (b) The trajectories of the marginal field $\mathbf{u}_t$ from the same nine noises never meet. The orange noise ends in the right mode along its conditional path and in the left mode along its trajectory.](img/mdl-diffusion-crossing-paths.svg)

<a id="fig_diffusion-crossing-paths" name="fig_diffusion-crossing-paths"></a>

This answers our question. Solved exactly, the flow cannot get the mode weights wrong, because it conserves mass at every instant: half of the noise must end in the mode of weight one half. The Langevin chains would have kept the data distribution in place once they reached it, but nothing carried them there across the valleys. The annealed ladder crossed the valleys at its coarse levels, where the noise fills them in, but how many levels and steps it needed was ours to guess. The flow starts from a density it knows, the standard Gaussian, and moves it into the data with a guarantee. Two things can still go wrong: our steps only approximate the solution, and our network only approximates the field. The rest of the section measures both.

The sampler, then, draws $\mathbf{x}$ from $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ and solves the ordinary differential equation

$$
\frac{d\mathbf{x}}{dt} = \mathbf{u}_t(\mathbf{x}), \qquad \textrm{from } t = 1 \textrm{ down to } t = 0.
$$

<p align="right">(17.3.1)</p>

<a id="eq_diffusion-flow-ode" name="eq_diffusion-flow-ode"></a>

At every time its solution is a draw from $p_t$, and at $t = 0$ a draw from the data. Song (2021) called it the *probability-flow ODE* ([The Probability-Flow ODE](35_chapter_mdl-dynamics.md#sec_mdl-probability-flow-ode)). Nothing random happens after the start: the whole randomness of a sample lies in its starting point.

### Euler's Method on the Probability-Flow ODE <a id="euler-s-method-on-the-probability-flow-ode" name="euler-s-method-on-the-probability-flow-ode"></a>

An ODE is solved numerically by many small straight steps. *Euler's method* ([Section 38.2](35_chapter_mdl-dynamics.md#sec_mdl-euler-runge-kutta)) cuts the time from $1$ to $0$ into $K$ equal steps and at each one moves the point against the velocity, $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/K$ at $t = 1, 1 - 1/K, \ldots, 1/K$. How many steps does the flow need? General data are hard to reason about, so we start from data that make the answer obvious and build up, as Nakkiran et al. (2025) do.

#### From One Point to the Data Mean <a id="from-one-point-to-the-data-mean" name="from-one-point-to-the-data-mean"></a>

Let the data be a single point $\mathbf{x}_0$. On the linear path ($\alpha_t = 1 - t$, $\sigma_t = t$) a point $\mathbf{x}$ at time $t$ carries the noise $\boldsymbol\epsilon = (\mathbf{x} - (1 - t)\mathbf{x}_0)/t$ and moves with velocity $\boldsymbol\epsilon - \mathbf{x}_0 = (\mathbf{x} - \mathbf{x}_0)/t$. Every trajectory is a straight line into $\mathbf{x}_0$ at constant speed, and a single Euler step of length one, $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbf{x}_0$, is exact. With two data points the field is the posterior-weighted average of two such straight fields, and the trajectories bend where the posterior switches from one point to the other ([Example: Two Points in One Dimension](35_chapter_mdl-dynamics.md#subsec_mdl-fm-two-point)).

Any distribution is a mixture of point masses, and its trajectories bend wherever the posterior is undecided. At $t = 1$ it is entirely undecided. A point of pure noise says nothing about the clean point it came from, so the posterior is the prior and

$$
\mathbf{u}_1(\mathbf{x}) = \mathbb{E}\big[\boldsymbol\epsilon - \mathbf{x}_0 \,\big|\, \mathbf{x}_1 = \mathbf{x}\big] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0].
$$

One Euler step of length one therefore sends every start to the mean of the data. For our mixture we can predict the result before running anything: $0.5\,(-2.5, -1.5) + 0.3\,(2.5, -1.5) + 0.2\,(0, 2.5) = (-0.5, -0.7)$, a point between the modes, more than four standard deviations from the nearest one. To see what more steps do, we run Euler's method on the exact field of the mixture on the linear path, `mix.velocity`, from five fixed starts, the origin and four points at distance $1.5$ from it, with one, ten and a hundred steps.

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

Euler steps in $t$ depend on the path. On the VP path the noise level is still $\sigma_t = 0.96$ at $t = 0.5$ and has fallen to $0.32$ by $t = 0.1$ ([Section 17.2](#sec_diffusion-gaussian-paths)): the first half of the time removes almost no noise, and two thirds of it go in the next two fifths of the time. A step in $t$ moves at the rate it finds at its start, and on such a curve a long step misses badly (Exercise [One step in two coordinate systems](#ex_integration-coordinates)). The library's sampler therefore takes its steps in coordinates in which every Gaussian path looks the same. Divide the path by $\alpha_t$:

$$
\bar{\mathbf{x}} = \frac{\mathbf{x}_t}{\alpha_t} = \mathbf{x}_0 + \bar\sigma\, \boldsymbol\epsilon,
\qquad \bar\sigma = \frac{\sigma_t}{\alpha_t}.
$$

In these coordinates the data keep their scale and only the noise grows, from $\bar\sigma = 0$ at the data to $\bar\sigma = \infty$ at pure noise. Every path becomes the variance-exploding (VE) path of [Section 17.2](#sec_diffusion-gaussian-paths), the one the annealed ladder walked down, and $\bar\sigma$ is its noise level. Karras et al. (2022) sample all paths this way. Here the bar means division by $\alpha_t$, not the square it means in DDPM's $\bar\alpha_t = \alpha_t^2$ ([Table: Notation of the diffusion chapter](#tab_diffusion-notation)). Along one conditional path $\bar{\mathbf{x}}$ moves in a straight line in $\bar\sigma$ with slope $\boldsymbol\epsilon$. The marginal field is the posterior average of these slopes, the noise prediction:

$$
\frac{d\bar{\mathbf{x}}}{d\bar\sigma} = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}).
$$

Taking the posterior mean of the first equation gives $\bar{\mathbf{x}}_t = \hat{\mathbf{x}}_0 + \bar\sigma_t \hat{\boldsymbol\epsilon}$, so an Euler step from $\bar\sigma_t$ down to $\bar\sigma_s$ is $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon} = \hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$, and multiplied by $\alpha_s$,

$$
\mathbf{x}_s = \alpha_s\, \hat{\mathbf{x}}_0 + \sigma_s\, \hat{\boldsymbol\epsilon}.
$$

Thus a step predicts the clean point and the noise, and places them at the next level. [Section 17.5](#sec_diffusion-samplers) will meet this update again under the name DDIM. On the linear path it is the Euler step in $t$ itself, as substituting $\mathbf{x}_t = (1 - t)\hat{\mathbf{x}}_0 + t\hat{\boldsymbol\epsilon}$ into $\mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$ shows. On other paths it is a different method, and for data made of one point it is exact at any step length, where the Euler step in $t$ on the VP stride above is far off (Exercise [One step in two coordinate systems](#ex_integration-coordinates)).

`ode_sample` takes these steps through a list of levels $\bar\sigma$, which `sigma_bars` computes from the path's grid in $t$. At pure noise $\bar\sigma$ is infinite and $\bar{\mathbf{x}}$ undefined, but the step needs only $\hat{\mathbf{x}}_0$ and $\hat{\boldsymbol\epsilon}$, which the predictor computes from the noise itself, so the first step starts from $\mathbf{x}$.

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

A sampler needs $\hat{\mathbf{x}}_0$ and $\hat{\boldsymbol\epsilon}$ at any $(\alpha, \sigma)$, and `make_pred` turns a trained network of any kind into such a predictor. In this section each network runs on its own path, and `make_pred` only converts its prediction into the pair. Later sections run a network on another path's grid; then `make_pred` first finds the time on the network's own path with the same log-SNR (by bisection in `time_at`) and rescales the point to that path. A noise model has one blind spot. At pure noise, $\alpha = 0$, the clean point $\hat{\mathbf{x}}_0 = (\mathbf{x} - \sigma\hat{\boldsymbol\epsilon})/\alpha$ is undefined, so a noise model cannot start a sampler on the linear path; on the VP path $\alpha$ stays positive, about $0.007$ at $t = 1$, and that is where we use it.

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

A single step collapses every initial point onto the data mean $\approx (-0.5, -0.7)$ (up to a small network approximation error of a few hundredths at $t = 1$). Ten Euler steps separate the three modes with weights near $0.5, 0.3, 0.2$, but leave $\approx 3\%$ strays (versus $1.1\%$–$1.5\%$ for the true data) and slightly narrow the within-mode spread ($0.45$ versus $0.48$–$0.49$). Running 10 Euler steps with the exact `oracle` yields the same mode weights (within $0.003$) and a spread of $0.46$. The exact field narrows the modes almost as much as the network does, so the narrowing comes from the solver. The strays have two sources: the oracle leaves $2\%$–$3\%$, more than the data but fewer than the network, so the solver and the network both contribute. With 100 Euler steps, the learned network matches the true data's strays ($\approx 1.3\%$), spread, and mode weights within Monte Carlo error, while `ode_sample` on the exact oracle matches the explicit Euler loop to single-precision floating-point accuracy ($10^{-4}$).

### The Ancestral Chain and the Reverse SDE <a id="the-ancestral-chain-and-the-reverse-sde" name="the-ancestral-chain-and-the-reverse-sde"></a>

DDPM samples differently. It runs the reverse chain of [Figure: The graphical model of a diffusion model](#fig_diffusion-forward-reverse), one noisy step at a time, from $t = 1$ to $t = 0$. Why should a chain of noisy steps work at all, and how does it relate to the flow?

#### The Ancestral Step <a id="the-ancestral-step" name="the-ancestral-step"></a>

The reversal of a small forward step is nearly Gaussian (Sohl, 2015), and given the clean point it is exactly Gaussian. For $s < t$, Bayes' rule makes $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ proportional to the product of two Gaussians in $\mathbf{x}_s$, the forward step $q(\mathbf{x}_t \mid \mathbf{x}_s)$ and the noising $q(\mathbf{x}_s \mid \mathbf{x}_0)$, so it is Gaussian with a mean linear in $\mathbf{x}_t$ and $\mathbf{x}_0$. Ho et al.'s step puts $\hat{\mathbf{x}}_0$ for $\mathbf{x}_0$ in that mean and adds fresh noise with the variance $\beta = 1 - \alpha_t^2/\alpha_s^2$ that the forward step from $s$ to $t$ adds. It is called *ancestral* because each $\mathbf{x}_s$ is drawn given its parent $\mathbf{x}_t$, as in ancestral sampling of a graphical model. On the VP path, substituting $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ and the score $\nabla \log p_t = -\hat{\boldsymbol\epsilon}/\sigma_t$ into the mean and simplifying, the step reads

$$
\mathbf{x}_s = \frac{\mathbf{x}_t + \beta\, \nabla \log p_t(\mathbf{x}_t)}{\sqrt{1 - \beta}} + \sqrt{\beta}\, \mathbf{z},
\qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
$$

<p align="right">(17.3.2)</p>

<a id="eq_diffusion-ancestral-score" name="eq_diffusion-ancestral-score"></a>

Is this a new sampler or the old one with noise added? It is instructive to expand $1/\sqrt{1 - \beta} \approx 1 + \beta/2$ and keep the terms of first order in $\beta$, together with the noise $\sqrt\beta\, \mathbf{z}$. The step then splits into two:

$$
\begin{aligned}
\mathbf{x}_s &\approx \Big[ \mathbf{x}_t + \tfrac{\beta}{2} \nabla \log p_t(\mathbf{x}_t) + \sqrt{\beta}\, \mathbf{z} \Big] \\
&\quad + \tfrac{\beta}{2} \big( \mathbf{x}_t + \nabla \log p_t(\mathbf{x}_t) \big).
\end{aligned}
$$

The bracket is the Langevin step $\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2} \nabla \log p + \sqrt{h}\, \boldsymbol\xi$ of [Section 17.1](#sec_diffusion-denoising) with step size $h = \beta$ on the density $p_t$: it leaves $p_t$ in place and pulls stray points back toward it. The second term is one Euler step of the probability-flow ODE from $t$ back to $s$. On the VP path the marginal velocity is $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$: this is the score–velocity identity of [Section 17.2](#sec_diffusion-gaussian-paths) with $\dot\alpha_t/\alpha_t = -\beta(t)/2$ and $\alpha_t^2 + \sigma_t^2 = 1$. Here $\beta(t) = 0.1 + 19.9\, t$ is the rate of the VP schedule, and a short step has $\beta \approx \beta(t)\, (t - s)$. The Euler step from $t$ back to $s$ therefore moves the point by $-(t - s)\, \mathbf{u}_t = \tfrac12 \beta(t)\, (t - s)\, (\mathbf{x}_t + \nabla \log p_t) \approx \tfrac{\beta}{2} (\mathbf{x}_t + \nabla \log p_t)$, which is the second term. An ancestral step is a flow step plus a Langevin correction at the current noise level. The chain does what the ODE does, and its Langevin half pulls points back toward $p_t$, which can undo part of an earlier error; whether it does so in practice is measured in [Section 17.5](#sec_diffusion-samplers), where [Figure: The two ends of the DDIM family on the three-mode mixture with the…](#fig_diffusion-two-samplers) draws deterministic and noisy trajectories from the same starting points.

#### The Reverse SDE <a id="the-reverse-sde" name="the-reverse-sde"></a>

In continuous time the reversal becomes exact. No code in this section needs that limit, but papers write their samplers in its notation, so it is worth one piece of notation. A *stochastic differential equation* (SDE) $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ is shorthand for the limit, as $\Delta t \to 0$, of the steps

$$
\mathbf{x} \leftarrow \mathbf{x} + \mathbf{f}\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}):
$$

a deterministic *drift* $\mathbf{f}$ plus Gaussian noise whose variance grows in proportion to the time step. The forward chain of DDPM is such a step with $\Delta t = 1/T$, $\mathbf{f} = -\tfrac12 \beta(t)\, \mathbf{x}$ and $g^2 = \beta(t)$, because $\sqrt{1 - \beta_k} \approx 1 - \beta_k/2$ and $\beta_k \approx \beta(t)\, \Delta t$. Anderson (1982) showed that such a process is reversed, from $t = 1$ down to $t = 0$, by the steps $\mathbf{x} \leftarrow \mathbf{x} - [\mathbf{f} - g^2 \nabla \log p_t(\mathbf{x})]\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ in the limit $\Delta t \to 0$: in that limit they have the same marginals $p_t$ as the forward process. Papers write the reversal as an SDE in which time runs backward,

$$
\begin{aligned}
d\mathbf{x} &= \big[ \mathbf{f} - g^2 \nabla \log p_t(\mathbf{x}) \big]\, dt + g\, d\bar{\mathbf{W}}, \\
\textrm{with the same marginals as}\quad
\frac{d\mathbf{x}}{dt} &= \mathbf{f} - \tfrac12 g^2 \nabla \log p_t(\mathbf{x}),
\end{aligned}
$$

<p align="right">(17.3.3)</p>

<a id="eq_diffusion-reverse" name="eq_diffusion-reverse"></a>

where $d\bar{\mathbf{W}}$ stands for the fresh noise of each backward step. Why do the two share their marginals? Their backward steps differ by $\tfrac12 g^2 \nabla \log p_t\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$, which is a Langevin step of size $h = g^2 \Delta t$ on $p_t$, and a Langevin step leaves $p_t$ in place: the split of the ancestral step, in continuous time. For the VP path the ODE on the right is $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$, the probability-flow ODE [Eq. 17.3.1](#eq_diffusion-flow-ode) of that path. The reversed steps read $\mathbf{x} + \tfrac12 \beta(t) \Delta t\, \mathbf{x} + \beta(t) \Delta t\, \nabla \log p_t + \sqrt{\beta(t) \Delta t}\, \mathbf{z}$, which is the expanded ancestral step with $\beta = \beta(t)\, \Delta t$: the ancestral chain is, to first order, the simplest discretization of the reverse SDE, the Euler--Maruyama method ([The Euler--Maruyama Scheme](35_chapter_mdl-dynamics.md#sec_mdl-euler-maruyama)). Between the ODE, which adds no noise, and the SDE lies a whole family of samplers with the same marginals: the more noise a sampler injects, the stronger the score term in its drift that pulls the extra spread back ([Time Reversal](35_chapter_mdl-dynamics.md#sec_mdl-time-reversal), [Figure: Reverse-time trajectories from the same four starting points at…](35_chapter_mdl-dynamics.md#fig_mdl-dyn-lambda-family)).

`ancestral_sample` takes the exact step, not its first-order form, on any path and with any predictor `pred(x, alpha, sigma) -> (x0, eps)`. It moves to the mean of $\mathbf{x}_s$ given $\mathbf{x}_t$ and $\hat{\mathbf{x}}_0$, and adds noise with the variance $\sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ of the forward step from $s$ to $t$, which is $\beta$ on the VP path.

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

In both samplers, the trained network and the exact oracle send only $0.2\%$ to $0.5\%$ of the 20,000 initial points to different modes, and every mode weight of a network run lies within $0.004$ of its paired oracle run (on the order of the binomial standard error $\approx 0.0035$). Both samplers also match the true data's spread (within $0.01$) and stray fraction ($\approx 1.1\%$, the Gaussian tail beyond $3s$).

At 100–200 steps on the mixture, the deterministic ODE and the stochastic ancestral chain achieve virtually identical distributional accuracy. They differ in their structural properties: the probability-flow ODE defines a deterministic, invertible bijection between noise $\mathbf{x}_1$ and data $\mathbf{x}_0$, enabling latent interpolation and exact likelihood evaluation, whereas the ancestral chain injects Langevin noise that can damp discretization or score errors along the trajectory ([Section 17.5](#sec_diffusion-samplers)). [Table: The models of this chapter: the target and path that train the…](#tab_diffusion_models) summarizes how the major generative models of this chapter combine a path, a target, and a sampler.

The models of this chapter: the target and path that train the network, and the sampler that produces data.

<a id="tab_diffusion_models" name="tab_diffusion_models"></a>

| model | target and path | sampler | where |
|:--|:--|:--|:--|
| denoising score model | the score $-\boldsymbol\epsilon/\sigma$, at one level | Langevin dynamics | [Section 17.1](#sec_diffusion-denoising) |
| noise-conditional score network | the score at each level of a ladder on the VE path, weighted by $\tilde\sigma^2$ | annealed Langevin dynamics | [Section 17.2](#sec_diffusion-gaussian-paths) |
| DDPM | $\boldsymbol\epsilon$ on the VP path | the ancestral chain or the probability-flow ODE | [Section 17.2](#sec_diffusion-gaussian-paths), here |
| flow matching, rectified flow | $\boldsymbol\epsilon - \mathbf{x}_0$ on the linear path | Euler steps on the probability-flow ODE | [Section 17.2](#sec_diffusion-gaussian-paths), here |
| $\mathbf{v}$-prediction | $\mathbf{v}$ on the cosine path | either | [Section 17.2](#sec_diffusion-gaussian-paths), [Section 17.6](#sec_diffusion-design-space) |
| EDM | the clean point on the VE path, rescaled per noise level | a second-order solver of the probability-flow ODE | [Section 17.5](#sec_diffusion-samplers), [Section 17.6](#sec_diffusion-design-space) |

In [Section 17.4](#sec_diffusion-images) we move from two dimensions to $28 \times 28$ images, where no exact oracle is available and every function evaluation requires a forward pass through a convolutional U-Net.

### Summary <a id="summary-3" name="summary-3"></a>

The marginal velocity $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \mid \mathbf{x}_t = \mathbf{x}]$ satisfies the continuity equation $\partial_t p_t + \nabla \cdot (p_t \mathbf{u}_t) = 0$ with the marginal density $p_t$, so integrating the probability-flow ODE $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ from $t = 1$ to $t = 0$ transports $\mathcal{N}(\mathbf{0}, \mathbf{I})$ onto $p_0$ while preserving mode weights. Although a single Euler step from $t = 1$ to $t = 0$ collapses every starting point onto the data mean $\mathbb{E}[\mathbf{x}_0]$, working in the rescaled coordinates $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ and $\bar\sigma = \sigma_t/\alpha_t$ puts every Gaussian path into the common ODE $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$, whose Euler step reads $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$. To first order in the step variance $\beta$, DDPM's stochastic ancestral step decomposes into this probability-flow Euler step plus a Langevin step on $p_t$, corresponding to an Euler–Maruyama discretization of Anderson's reverse-time SDE.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_integration-coordinates" name="ex_integration-coordinates"></a>**One step in two coordinate systems.**
    1. On the linear path, show that the step $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ equals the Euler step $\mathbf{x}_t - (t - s)\, \mathbf{u}_t(\mathbf{x}_t)$ in $t$.
    1. Let the data be the single point $\mathbf{x}_0 = \mathbf{0}$, on any Gaussian path. Show that $\hat{\boldsymbol\epsilon} = \mathbf{x}/\sigma_t$, that the exact trajectory through $\mathbf{x}_t$ is $\mathbf{x}_s = (\sigma_s/\sigma_t)\, \mathbf{x}_t$, and that the step of the first part follows it exactly for every $s < t$.
    1. On the VP path the marginal velocity of these data is $\mathbf{u}_t(\mathbf{x}) = (\dot\sigma_t/\sigma_t)\, \mathbf{x}$, with $d\sigma_t^2/dt = \beta(t)\, \alpha_t^2$ and $\beta(t) = 0.1 + 19.9\, t$. Take one step from $t = 0.5$, where $\alpha_t \approx 0.28$ and $\sigma_t \approx 0.96$, to $s = 0.1$, where $\sigma_s \approx 0.32$. By what factor does the Euler step in $t$ multiply $\mathbf{x}$, and by what factor should it? What does this suggest about the coordinates in which a sampler with few steps should work?
1. <a id="ex_gaussian-paths-ancestral-first-order" name="ex_gaussian-paths-ancestral-first-order"></a>**The ancestral step to first order, for Gaussian data.** ● Let the data be $\mathcal{N}(\mathbf{0}, v_0 \mathbf{I})$, so that on the VP path $p_t = \mathcal{N}(\mathbf{0}, v_t \mathbf{I})$ with $v_t = \alpha_t^2 v_0 + \sigma_t^2$.
    1. Show that one ancestral step [Eq. 17.3.2](#eq_diffusion-ancestral-score) from $t$ to $s$ with the exact score and $\beta = 1 - \alpha_t^2/\alpha_s^2$ maps $p_t$ to $\mathcal{N}\big(\mathbf{0}, (v_s + \delta)\mathbf{I}\big)$ with $\delta = \beta^2 (1/v_t - 1)/(1 - \beta)$.
    1. For which data is the step exact? Is the variance too large or too small for data narrower than the standard Gaussian, such as one component of the mixture, $v_0 = 0.25$?
    1. How does the error accumulated over the chain change when the grid is refined to twice as many steps, each with about half the $\beta$?
1. <a id="ex_gaussian-paths-gaussian-reversal" name="ex_gaussian-paths-gaussian-reversal"></a>**Step size and Gaussian reversal.** ● The ancestral chain uses Gaussian transitions, which are justified for small steps. This problem measures how small. Write $\sigma_{t|s}^2 = \sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ for the variance of the forward step from $s$ to $t > s$.
    1. Show that the exact reversal is the mixture $q(\mathbf{x}_s \mid \mathbf{x}_t) = \mathbb{E}_{\mathbf{x}_0 \mid \mathbf{x}_t}\big[q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)\big]$ and that its covariance is $\tau^2 \mathbf{I} + c^2\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$, where $\tau^2 = \sigma_{t|s}^2 \sigma_s^2/\sigma_t^2$ is the variance of $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ and $c = \alpha_s \sigma_{t|s}^2/\sigma_t^2$ is the coefficient of $\mathbf{x}_0$ in its mean.
    1. Let the data be $\pm 1$ with equal probability in one dimension, and let $x_t = 0$. Show that the reversal is the equal mixture of $\mathcal{N}(\pm c, \tau^2)$, which is bimodal exactly when $\zeta^2 = c^2/\tau^2$ exceeds one, and that $\zeta^2 = \alpha_s^2 \sigma_{t|s}^2 / (\sigma_t^2 \sigma_s^2)$. How does $\zeta$ shrink as the step $t - s$ is refined?
    1. Evaluate $\zeta$ on the VP path from $t = 0.5$ to $s = 0.495$, $0.45$ and $0.3$, and for one step from $t = 0.3$ to $s = 0$. Which reversals are bimodal? What does a Gaussian transition with the optimal mean produce at $x_t = 0$ in the last case, and what should it produce?
1. <a id="ex_gaussian-paths-commitment-time" name="ex_gaussian-paths-commitment-time"></a>[code] **Commitment time.** ● When along the path does a sample decide its mode? Biroli et al. (2024) measure this by cloning: start at a point of $p_t$, run two copies of the reverse chain with independent noise, and record whether they end in the same mode.
    1. Draw $2{,}000$ clean points, noise them to $\mathbf{x}_t$ on the VP path for $t = 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1$, and run two copies of `ancestral_sample(pred_eps, x_t, vp, steps, t_start=t)` from each with about $200\, t$ steps. Plot the fraction $\varphi(t)$ of pairs whose ends have the same nearest mean. Which value does $\varphi$ approach as $t \to 1$, and why?
    1. Let $\Lambda$ be the largest eigenvalue of the covariance of the data. Biroli et al. define the speciation time by $\alpha_t^2 \Lambda = 1$, where the signal along the top principal direction stops dominating the noise. Compute it for the mixture and compare it with your curve and with the annealing ladder of [Section 17.2](#sec_diffusion-gaussian-paths), whose coarse levels decided the mode weights. Exercise [Late decisions](35_chapter_mdl-dynamics.md#ex_mdl-flow-matching-transport-late-decisions) of [Section 38.7](35_chapter_mdl-dynamics.md#sec_mdl-flow-matching-transport) and Exercise [Mode merging](35_chapter_mdl-dynamics.md#ex_mdl-fokker-planck-probability-flow-mode-merging) of [Section 38.5](35_chapter_mdl-dynamics.md#sec_mdl-fokker-planck-probability-flow) work out the same question for two modes in one dimension.
1. <a id="ex_gaussian-paths-same-ratio-same-flow" name="ex_gaussian-paths-same-ratio-same-flow"></a>**Same ratio, same flow.** ● Let two Gaussian paths have coefficients related by $\alpha^B_t = c_t\, \alpha^A_t$ and $\sigma^B_t = c_t\, \sigma^A_t$ for a smooth positive function $c_t$, so that they have the same log-SNR at every time.
    1. Show that $p^B_t(\mathbf{y}) = c_t^{-d}\, p^A_t(\mathbf{y}/c_t)$. Use the score–velocity identity of [Section 17.2](#sec_diffusion-gaussian-paths), $\mathbf{u}_t(\mathbf{x}) = (\dot\alpha_t/\alpha_t)\, \mathbf{x} - \big(\sigma_t \dot\sigma_t - \sigma_t^2 \dot\alpha_t/\alpha_t\big) \nabla \log p_t(\mathbf{x})$, to show that $\mathbf{u}^B_t(\mathbf{y}) = (\dot c_t / c_t)\, \mathbf{y} + c_t\, \mathbf{u}^A_t(\mathbf{y}/c_t)$. Conclude that the trajectories of the probability-flow ODE are related by $\mathbf{y}_t = c_t\, \mathbf{x}_t$.
    1. Let $\tau(t)$ be increasing. Show that the path $p_{\tau(t)}$ is generated by the field $\dot\tau(t)\, \mathbf{u}_{\tau(t)}$, with the same trajectories as $\mathbf{u}$.
    1. Find the change of time $\tau(t)$ for which the cosine path $(\cos\frac{\pi\tau}{2}, \sin\frac{\pi\tau}{2})$ at time $\tau(t)$ has the log-SNR of the linear path at time $t$, and show that $c_t = 1/\sqrt{(1 - t)^2 + t^2}$. Where along the path is the rescaling largest?
    1. What does the probability-flow ODE of the cosine path do to data distributed as $\mathcal{N}(\mathbf{0}, \mathbf{I})$, and why? What does that of the linear path do to the same data?

[Discussions](https://d2l.discourse.group/t/36889)

## Diffusion for Images <a id="sec_diffusion-images" name="sec_diffusion-images"></a>

The velocity regression, probability-flow ODE, and ancestral chain of [Section 17.2](#sec_diffusion-gaussian-paths) and [Section 17.3](#sec_diffusion-integration) apply in any dimension $d$. Scaling from the plane ($d = 2$) to $28 \times 28$ Fashion-MNIST images ($d = 784$) introduces four practical components:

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

The network of [Section 17.2](#sec_diffusion-gaussian-paths), `TimeMLP`, took a
point and a time and returned a point of the same size. An image network
keeps this contract: a noisy image $\mathbf{x}_t$ and the time $t$ in, a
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
connections* give the network its U shape ([Figure: The U-Net of this section](#fig_diffusion-unet)).
Ronneberger et al. designed it to segment structures in microscope images,
a task that asks for one label per pixel: an output of the size of the input
that depends both on the whole image and on the detail at each pixel. A
denoiser asks for the same.

![The U-Net of this section. Two down-sampling stages, a bottleneck at $7 \times 7$, and two up-sampling stages, with skip connections that concatenate encoder features to decoder features at the same resolution. The time and the class label are embedded, passed through a small MLP, and added inside every block.](img/mdl-diffusion-unet.svg)

<a id="fig_diffusion-unet" name="fig_diffusion-unet"></a>

One network denoises at every noise level, and the best prediction changes
with the level: near $t = 0$ the clean image is almost the input, at $t = 1$
it can only be guessed as an average over many images. The time therefore
enters every block. `d2l.time_embedding` of [Section 17.1](#sec_diffusion-denoising)
maps $t$ to sines and cosines at 64 frequencies, spaced geometrically from 1
to 64 radians per unit of time. This is the construction of the positional
encodings of [Section 10.4](16_chapter_attention.md#sec_positional-information), with frequencies chosen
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
rather than a class ([Section 17.7](#sec_diffusion-latent)); the rest of this
section carries over unchanged.

#### Conditioning on a Class <a id="conditioning-on-a-class" name="conditioning-on-a-class"></a>

A class label is one more input, and the U-Net already has a place for such
inputs: the embedding that every block adds to its features. A table with
one learned vector per class supplies the label's vector, which is added to
the time features before the MLP. The table has one extra row, the *null
label* $\varnothing$ (index 10 here), which stands for "no class given".

During training we replace each label by the null label with probability
$0.1$, a step called *label dropout*. The one network then learns two
predictions: $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$, the
velocity of the images of class $c$, and
$\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, \varnothing)$, the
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
$(\mathbf{x}, t) \mapsto \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, c)$.

<a id="image-diffusion-conditioning-on-a-class" name="image-diffusion-conditioning-on-a-class"></a>

```python
def conditional(net, c):  #@save
    """The field (x, t) -> net(x, t, c) with the labels c fixed."""
    return lambda x, t: net(x, t, c)
```

### Training and Sampling <a id="training-and-sampling" name="training-and-sampling"></a>

#### The Loss and the Cost <a id="the-loss-and-the-cost" name="the-loss-and-the-cost"></a>

The loss is that of [Section 17.2](#sec_diffusion-gaussian-paths) with images in
place of points. We draw a clean image $\mathbf{x}_0$ in $[-1, 1]$ with its
label, a time $t$ uniform on $[0, 1]$ and noise $\boldsymbol{\epsilon}$,
and form $\mathbf{x}_t = (1 - t)\, \mathbf{x}_0 + t\, \boldsymbol{\epsilon}$
on the linear path. The network's output is regressed onto the conditional
velocity $\boldsymbol{\epsilon} - \mathbf{x}_0$, with the squared error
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

`d2l.train_regression` of [Section 17.1](#sec_diffusion-denoising) runs Adam on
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
the velocity target ([Section 17.2](#sec_diffusion-gaussian-paths)): at large $t$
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
$\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$
that the network implies at each of them, given the label. We can predict
both ends of the second row. At $t = 0$ the input is the image. At $t = 1$
it is pure noise, and a network trained with squared error predicts the
posterior mean ([Section 17.1](#sec_diffusion-denoising)) given what is left, the
label: the average training image of the class. The first two printed rows
give the root-mean-square distance per pixel of each $\hat{\mathbf{x}}_0$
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
[Section 16.5](22_chapter_generative-adversarial-networks.md#sec_dcgan) keeps an exponential moving average. After every update
it moves the average a small step toward the current weights,

$$\bar{\boldsymbol{\theta}} \leftarrow \bar{\boldsymbol{\theta}} + \big(1 - 2^{-1/n_{1/2}}\big)\, (\boldsymbol{\theta} - \bar{\boldsymbol{\theta}}),$$

so that the weights of $n_{1/2}$ updates ago count half as much as the
current ones; $n_{1/2}$ is the *half-life*. We use $n_{1/2} = 1000$, which
closes 0.07% of the gap at each update. Papers and libraries specify the
*decay* $2^{-1/n_{1/2}}$ instead, here 0.9993, so it helps to translate.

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
$\mathcal{N}(\boldsymbol{\mu}_p, \boldsymbol{\Sigma}_p)$ and
$\mathcal{N}(\boldsymbol{\mu}_q, \boldsymbol{\Sigma}_q)$ to the features of
real and generated images and reports the squared Wasserstein-2 distance
between them, given in [Section 16.5](22_chapter_generative-adversarial-networks.md#sec_dcgan):

$$\mathrm{FD} = \|\boldsymbol{\mu}_p - \boldsymbol{\mu}_q\|^2 + \mathrm{tr}\Big(\boldsymbol{\Sigma}_p + \boldsymbol{\Sigma}_q - 2\big(\boldsymbol{\Sigma}_p^{1/2} \boldsymbol{\Sigma}_q \boldsymbol{\Sigma}_p^{1/2}\big)^{1/2}\Big).$$

<p align="right">(17.4.1)</p>

<a id="eq_diffusion-fd" name="eq_diffusion-fd"></a>

The first term grows when the average sample differs from the average real
image, for example when one class is generated too often; the second when
the spread differs, for example when all generated coats look alike. Both
vanish only if the two Gaussians coincide.

Published scores, called FID, use the features of an Inception network
trained on ImageNet. As in [Section 16.5](22_chapter_generative-adversarial-networks.md#sec_dcgan), we train our own instead:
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
kernel on the same features ([Section 16.5](22_chapter_generative-adversarial-networks.md#sec_dcgan)), whose expected value for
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
$t$ reads $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\, p_t(c \mid \mathbf{x})
/ p(c)$, where $p_t(c \mid \mathbf{x})$ is the probability that a noisy image
$\mathbf{x}$ at time $t$ came from a clean image of class $c$, and $p(c)$
drops out of the gradient of the logarithm:

$$\nabla_{\mathbf{x}} \log p_t(\mathbf{x} \mid c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \nabla_{\mathbf{x}} \log p_t(c \mid \mathbf{x}).$$

<p align="right">(17.4.2)</p>

<a id="eq_diffusion-bayes-score" name="eq_diffusion-bayes-score"></a>

The score of the class is the score of all the data plus the gradient of a
classifier's log-probability. *Classifier guidance*
(Dhariwal & Nichol, 2021) supplies the second term with a separate
classifier $p_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t)$ and multiplies it
by a *guidance scale* $\gamma$:

$$\tilde{\mathbf{s}}(\mathbf{x}, t) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \gamma\, \nabla_{\mathbf{x}} \log p_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t).$$

<p align="right">(17.4.3)</p>

<a id="eq_diffusion-classifier-guidance" name="eq_diffusion-classifier-guidance"></a>

With $\gamma = 1$ this is Bayes' rule; Dhariwal & Nichol (2021) found
that samples matched their classes much better with $\gamma > 1$. The
classifier must be trained on noisy images, since the sampler evaluates its
gradient at $\mathbf{x}_t$, where a classifier of clean images gives
meaningless gradients. The appendix treats the rule on a one-dimensional
mixture ([Deterministic Sampling and Guidance](35_chapter_mdl-dynamics.md#sec_mdl-ddim-guidance)); Exercise
[A clean classifier as guide](#ex_image-diffusion-clean-classifier-guide) runs it on our images.

#### Classifier-Free Guidance <a id="subsec_diffusion-images-guided" name="subsec_diffusion-images-guided"></a>

Classifier guidance needs a second network trained on noisy images, with
its own errors. Ho & Salimans (2022) read
[Eq. 17.4.2](#eq_diffusion-bayes-score) from right to left instead:

$$\nabla_{\mathbf{x}} \log p_t(c \mid \mathbf{x}) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x} \mid c) - \nabla_{\mathbf{x}} \log p_t(\mathbf{x}).$$

The classifier's gradient is the difference between the conditional and the
unconditional score, and a network trained with label dropout provides both.
Substituting its two scores $\mathbf{s}_c$ and $\mathbf{s}_\varnothing$ into
[Eq. 17.4.3](#eq_diffusion-classifier-guidance) gives the guided score
$\tilde{\mathbf{s}} = \mathbf{s}_\varnothing + \gamma(\mathbf{s}_c -
\mathbf{s}_\varnothing)$: classifier guidance with the classifier implicit
in the network.

Our network predicts velocities, not scores, but at a fixed point
$(\mathbf{x}, t)$ the velocity is an affine function of the score. On the
linear path the dictionary of [Section 17.2](#sec_diffusion-gaussian-paths) gives

$$\mathbf{u}_t(\mathbf{x}) = -\frac{\mathbf{x} + t\, \nabla_{\mathbf{x}} \log p_t(\mathbf{x})}{1 - t}.$$

The term $-\mathbf{x}/(1-t)$ does not depend on the label, and the weights
$1 - \gamma$ and $\gamma$ sum to one, so it passes through the combination
unchanged, and the guided velocity is the same combination of the two
velocities:

$$\tilde{\mathbf{u}}(\mathbf{x}, t) = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing) + \gamma \big(\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, c) - \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)\big).$$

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
write the rule as $(1 + w)\, \mathbf{u}_c - w\, \mathbf{u}_\varnothing$, so
their $w$ is our $\gamma - 1$. [Figure: Classifier-free guidance on the three-mode mixture at one noise level](#fig_diffusion-guidance) draws the
rule on the running example: for $\gamma > 1$ the guided prediction lies on
the line through the unconditional and the conditional one, beyond the
conditional one.

![Classifier-free guidance on the three-mode mixture at one noise level. From a noisy point $\mathbf{x}_t$, arrows point to the posterior mean $\hat{\mathbf{x}}_0^{\varnothing}$ of all the data, to the posterior mean $\hat{\mathbf{x}}_0^{c}$ given the top mode, and to the guided prediction $\hat{\mathbf{x}}_0^{\varnothing} + \gamma(\hat{\mathbf{x}}_0^{c} - \hat{\mathbf{x}}_0^{\varnothing})$ at $\gamma = 2$, beyond $\hat{\mathbf{x}}_0^{c}$. Contours show the noised density and the noised density of the top mode.](img/mdl-diffusion-guidance.svg)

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

Without class conditioning ($\gamma = 0$), the class agreement is $10\%$ (chance) and the FD rises to $2.7$–$2.8$, more than three times the conditional FD at $\gamma = 1$ ($\approx 0.8$, with nearly $90\%$ class agreement). To separate how much of the $\gamma = 0$ FD increase comes from skewed class proportions versus degraded image quality within each class, the next cell compares the mean term $\|\boldsymbol{\mu}_p - \boldsymbol{\mu}_q\|^2$ of [Eq. 17.4.1](#eq_diffusion-fd), inspects the generated class histogram, and computes the FD of 5,000 real training images resampled to match the $\gamma = 0$ class proportions.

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

Although the unconditional sampler overproduces pullovers ($13\%$–$14\%$) and underproduces sandals ($6\%$–$7\%$), imposing this same class skew on real images raises the FD by only $0.2$–$0.3$ (from $0.19$ to $0.4$–$0.5$), accounting for less than a sixth of the $1.9$ FD gap between $\gamma = 1$ and $\gamma = 0$. The remaining gap arises because the unconditional field $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$, trained on only $10\%$ of the minibatches across all ten classes simultaneously, produces more malformed or ambiguous garments. Because [Eq. 17.4.4](#eq_diffusion-cfg) can be written as $\mathbf{u}_c + (\gamma - 1)(\mathbf{u}_c - \mathbf{u}_\varnothing)$, any error in the unconditional baseline $\mathbf{u}_\varnothing$ enters guided samples with weight $1 - \gamma$.

Increasing $\gamma$ beyond $1$ illustrates the diversity–typicality trade-off. Mild guidance ($\gamma = 1.25$) raises class agreement by about five percentage points (to $93\%$–$94\%$) without increasing the FD beyond run-to-run noise. For $\gamma \ge 1.5$, class agreement climbs past $96\%$ (exceeding $99\%$ at $\gamma = 3$ and $4$, higher than the classifier's accuracy on real test images), while the FD rises steadily to $5.5$–$6$ as within-class diversity collapses onto high-contrast canonical prototypes:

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
score $\nabla \log p_t(\mathbf{x}) + \gamma\, \nabla \log p_t(c \mid \mathbf{x})$
is the gradient of the logarithm of the *tilted* density

$$\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(c \mid \mathbf{x})^{\gamma} \propto p_t(\mathbf{x})^{1 - \gamma}\, p_t(\mathbf{x} \mid c)^{\gamma}.$$

For $\gamma > 1$ the classifier's probability is raised to a power, which
shifts mass toward the images about which the classifier is most certain;
equivalently, part of the unconditional density is divided out, which pushes
samples away from regions that the class shares with the others.

How large is this effect? The smallest case answers it in closed form. Let
the images of class $c$ be distributed as
$\mathcal{N}(\boldsymbol{\mu}_c, s^2\mathbf{I})$, and caricature all images
together by one broader Gaussian $\mathcal{N}(\mathbf{0}, S^2\mathbf{I})$,
$S^2 > s^2$. This is the boldest assumption of the section, since a mixture
of ten classes is no Gaussian; it is also the one that makes every answer
exact. The logarithm of a Gaussian is a quadratic, so the tilt of the
clean images, $\gamma \log p(\mathbf{x} \mid c) + (1 - \gamma) \log
p(\mathbf{x})$ up to a constant, is again the logarithm of a Gaussian.
Collecting its quadratic and linear terms gives the inverse variance $1/v$
and the mean,

$$\frac{1}{v} = \frac{\gamma}{s^2} - \frac{\gamma - 1}{S^2}, \qquad \textrm{mean} = \frac{\gamma v}{s^2}\, \boldsymbol{\mu}_c.$$

The class's inverse variance is counted $\gamma$ times and that of all images
subtracted $\gamma - 1$ times. For $\gamma > 1$ the result exceeds $1/s^2$ by
$(\gamma - 1)(1/s^2 - 1/S^2) > 0$, and the factor in front of
$\boldsymbol{\mu}_c$ exceeds one: guidance narrows the class and pushes it
away from the mean of all images. In one dimension, with $\mu_c = 1$,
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
tilted densities at $t > 0$ are not the noised versions of it, nor of any
other clean distribution. A density obtained by adding Gaussian noise of
variance $\sigma_t^2$ cannot curve more sharply than the noise itself: no
eigenvalue of $-\nabla^2 \log p_t$ exceeds $1/\sigma_t^2$
([Denoising Score Matching](35_chapter_mdl-dynamics.md#sec_mdl-denoising-score-matching) has the proof). On the linear
path $\sigma_t = t$, and the two Gaussians stay Gaussian, with variances
$(1 - t)^2 s^2 + t^2$ and $(1 - t)^2 S^2 + t^2$. The same calculation as at
$t = 0$ shows that the tilt breaks the bound near $t = 1$ whenever
$\gamma > S^2/(S^2 - s^2)$, which is $8/7$ in our example. At
$\gamma = 1.5$ it does so for every $t$ above 0.47, and at $\gamma = 4$ for
every $t$ above 0.24 (Exercise [Guidance on Gaussian classes](#ex_image-diffusion-gaussian-guidance)).
Over much of its path the guided sampler follows fields that pull harder
than any noised distribution can, and their pull compounds from step to
step. The appendix finds the same for two classes in one dimension
([Deterministic Sampling and Guidance](35_chapter_mdl-dynamics.md#sec_mdl-ddim-guidance)).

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
the question of [Section 17.5](#sec_diffusion-samplers).

### Summary <a id="summary-4" name="summary-4"></a>

A denoising U-Net pairs low-resolution bottleneck layers, which capture global context with most of the parameters and a fraction of the arithmetic, with full-resolution skip connections that preserve sharp spatial edges, injecting time and class embeddings into every residual block. Sampling from an exponential moving average (EMA) of the weights substantially reduces the Fréchet distance compared with using the final Adam iterate, while the Fréchet distance itself carries a positive $O(1/n)$ finite-sample bias and must always be read against the reference floor between disjoint real sets of the same size $n$. Finally, random label dropout trains conditional and unconditional fields inside a single network so that classifier-free guidance $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ can steer generation: mild scales ($\gamma \approx 1.25$) raise class agreement without hurting FD, whereas larger scales ($\gamma > 1.5$) trade sample diversity for typicality because high-noise tilted scores contract variance more sharply than any Gaussian-convolved density.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_image-diffusion-equivalent-guidance" name="ex_image-diffusion-equivalent-guidance"></a>**Equivalent guidance rules.** Suppose that the network's two velocities
   are exact, so that, by the dictionary of
   [Section 17.2](#sec_diffusion-gaussian-paths), they are affine functions of the
   scores $\nabla \log p_t(\mathbf{x} \mid c)$ and
   $\nabla \log p_t(\mathbf{x})$, and that the classifier is the exact class
   posterior $p_t(c \mid \mathbf{x})$ of the noisy images.
    1. Show that classifier guidance
       [Eq. 17.4.3](#eq_diffusion-classifier-guidance) at scale $\gamma$ and
       classifier-free guidance [Eq. 17.4.4](#eq_diffusion-cfg) at the same
       $\gamma$ produce the same guided velocity.
    1. Every target of the dictionary (the noise, the clean image, the score,
       $\mathbf{v}$ and the velocity) is, at a fixed $(\mathbf{x}, t)$, an
       affine function $a(\mathbf{x}, t) + b(t)\, \hat{\mathbf{x}}_0$ of the
       posterior mean $\hat{\mathbf{x}}_0$. Show that applying the rule to
       any one target and converting gives the same guided prediction as
       applying it to any other. Which property of the weights $1 - \gamma$
       and $\gamma$ does the argument use?
    1. Would the rule still be the same for every target if a network
       predicted $\hat{\mathbf{x}}_0$ clipped to $[-1, 1]$?
1. <a id="ex_image-diffusion-clean-classifier-guide" name="ex_image-diffusion-clean-classifier-guide"></a>[code] **A clean classifier as guide.** ● Classifier guidance needs a
   classifier of noisy images, but one can also steer with a classifier of
   clean images applied to the network's estimate of the clean image.
    1. Report the accuracy of the feature network `cnn` on test images noised
       to $\mathbf{x}_t$ at $t \in \{0.25, 0.5, 0.75\}$ of the linear path.
       How do these accuracies explain why the text asks for a classifier
       trained on noisy images?
    1. Use the posterior mean $\hat{\mathbf{x}}_0(\mathbf{x}_t)$ of the
       unconditional prediction (`cfg(ema, c, 0.0)`) as the classifier's
       input instead, and add
       $\gamma\, \nabla_{\mathbf{x}_t} \log p_{\textrm{cnn}}(c \mid \hat{\mathbf{x}}_0(\mathbf{x}_t))$
       to the unconditional score, converted to a velocity with the
       dictionary. Sample 1,000 images at $\gamma \in \{1, 3, 10\}$ with
       50 Euler steps.
    1. Score the samples with `fd_and_agreement`. The class agreement is
       now measured by the same network that steered the sampler. Train a
       second `d2l.FeatureCNN` with another seed and score the samples with
       it as well. What does the comparison say about using a classifier
       both to guide and to evaluate?
1. <a id="ex_image-diffusion-guidance-interval" name="ex_image-diffusion-guidance-interval"></a>[code] **Guidance in a limited interval.**
   Kynkaanniemi et al. (2024) apply guidance only within
   an interval of noise levels and use $\gamma = 1$ elsewhere. They measure
   the noise level by $\bar\sigma_t = \sigma_t / \alpha_t$ and found
   $0.28 < \bar\sigma_t \leq 2.9$ best for one of their ImageNet models.
    1. Find the times $t$ of the linear path at which $\bar\sigma_t$ equals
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
       [Guidance by noise level](35_chapter_mdl-dynamics.md#ex_mdl-score-matching-diffusion-flow-guidance-levels) of
       [Section 38.6](35_chapter_mdl-dynamics.md#sec_mdl-score-matching-diffusion-flow) asks the same question
       for two classes in one dimension.
1. <a id="ex_image-diffusion-skip-connections" name="ex_image-diffusion-skip-connections"></a>[code] **Skip connections.** Write a variant of `UNet` without its two
   skip connections, in which `up1` and `up0` receive only the upsampled
   features, so that their input widths shrink to `2 * ch` and `ch`.
    1. Before training, predict at which times $t$ the skip connections
       matter most and at which they hardly matter.
    1. Train both networks for 5,000 updates. For 1,000 test images,
       compute the squared error of the clean image implied by each
       network's velocity, $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \hat{\mathbf{u}}$,
       at $t \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$, and plot both curves.
    1. Compare the FD of 5,000 samples of each network. Does the error
       curve of (b) predict the difference?
1. <a id="ex_image-diffusion-thresholding" name="ex_image-diffusion-thresholding"></a>[code] **Thresholding the predicted image.** ● The guided velocity implies a
   clean image $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \tilde{\mathbf{u}}$
   on the linear path. Saharia (2022) trace the
   saturated samples of large guidance scales to predictions
   $\hat{\mathbf{x}}_0$ outside the range of the data.
    1. For $\gamma \in \{1, 4, 16\}$, record at every Euler step the fraction
       of pixels of $\hat{\mathbf{x}}_0$ outside $[-1, 1]$ and plot it
       against $t$. Where along the path does the prediction leave the
       range, and how does $\gamma$ change this?
    1. *Static thresholding* clips $\hat{\mathbf{x}}_0$ to $[-1, 1]$ before
       the step; *dynamic thresholding* sets, for each image, $m$ to the
       larger of $1$ and the 99.5th percentile of $|\hat{\mathbf{x}}_0|$,
       clips to $[-m, m]$ and divides by $m$. Rewrite the Euler step to form
       the velocity from a thresholded $\hat{\mathbf{x}}_0$, and implement
       both.
    1. Define the *saturation* of a set of images as the fraction of its
       pixels equal to $1$ after clamping. Compare saturation, FD and class
       agreement of the three samplers at $\gamma \in \{4, 8, 16\}$.
1. <a id="ex_image-diffusion-gaussian-guidance" name="ex_image-diffusion-gaussian-guidance"></a>**Guidance on Gaussian classes.** ● Take the Gaussian classes of this
   section: class $c$ distributed as
   $\mathcal{N}(\boldsymbol{\mu}_c, s^2 \mathbf{I})$ and all images as
   $\mathcal{N}(\mathbf{0}, S^2 \mathbf{I})$ with $S^2 > s^2$, noised on the
   linear path.
    1. Derive the inverse variance and the mean of the tilted Gaussian at
       $t = 0$ given in the text. Then show that at every $t$ the guided
       score $\gamma \nabla \log p_t(\mathbf{x} \mid c) + (1 - \gamma) \nabla \log p_t(\mathbf{x})$
       is the score of a Gaussian, find its variance, and show that it falls
       below $t^2$ near $t = 1$ exactly when $\gamma > S^2/(S^2 - s^2)$.
    1. In one dimension, with $\mu_c = 1$, $s^2 = 0.25$ and $S^2 = 2$, the
       guided velocity is affine in $x$ at every $t$. Write down the ODEs
       for the mean and the variance, integrate them from
       $\mathcal{N}(0, 1)$ at $t = 0.999$ to $t = 0$ for
       $\gamma \in \{1, 2, 4\}$, and check the text's endpoint at
       $\gamma = 4$ (mean 1.23, standard deviation 0.02). Compare each
       endpoint with the tilted Gaussian at $t = 0$, and explain the
       difference with the bound of the text.
    1. The truncation trick of Exercise
       [The truncation trick and the precision–recall trade-off](22_chapter_generative-adversarial-networks.md#ex_conditional-biggan-s-truncation-trick) of
       [Section 16.6](22_chapter_generative-adversarial-networks.md#sec_gan_conditional), applied to the
       generator $\boldsymbol{\mu}_c + s \mathbf{z}$, and sampling from
       $p(\mathbf{x} \mid c)^{1/T}$ at a temperature $T < 1$ also narrow the
       class. Which of the three methods moves the class mean as well, and
       why?

[Discussions](https://d2l.discourse.group/t/36822)

## Samplers, Inversion and Editing <a id="sec_diffusion-samplers" name="sec_diffusion-samplers"></a>

Every step of a diffusion sampler evaluates the score or velocity network once, so the computational cost of generating an image scales linearly with the number of steps. In [Section 17.4](#sec_diffusion-images), 50 Euler steps of the probability-flow ODE approached the Fréchet distance (FD) of the 1,000-step ancestral chain at one-twentieth the cost. Because the training regression of [Section 17.2](#sec_diffusion-gaussian-paths) depends only on the marginal distributions of $\mathbf{x}_t$ at single time points $t$ rather than on multi-step joint distributions, a single trained network supports a continuous family of stochastic and deterministic reverse processes (Song et al., 2020).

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

The two samplers of [Section 17.3](#sec_diffusion-integration), the ancestral
chain and Euler's method, read the network in the same way, although one
adds fresh noise at every step and the other none. At a point
$\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ of a
Gaussian path the network gives an estimate $\hat{\mathbf{x}}_0$ of the
clean point and an estimate $\hat{\boldsymbol\epsilon}$ of the noise, and
each determines the other:

$$\hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon}}{\alpha_t}.$$

<p align="right">(17.5.1)</p>

<a id="eq_diffusion-x0-hat" name="eq_diffusion-x0-hat"></a>

Whatever the network was trained to predict, `d2l.make_pred` of
[Section 17.3](#sec_diffusion-integration) turns it into a function `pred(x,
alpha, sigma)` returning this pair at any noise level, and the samplers of
this section read nothing else.

#### The DDIM Family and Euler's Method <a id="the-ddim-family-and-euler-s-method" name="the-ddim-family-and-euler-s-method"></a>

Take a time $t$ and an earlier time $s < t$. A sampler step from $t$ to $s$
must turn a point distributed like $\mathbf{x}_t$ into one distributed like
$\mathbf{x}_s$; the regression constrains nothing else. Write $\mathbf{x}_t
= \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$, choose a noise
scale $\tilde\sigma$ between $0$ and $\sigma_s$, and set

$$\mathbf{x}_s = \alpha_s \mathbf{x}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\, \boldsymbol\epsilon + \tilde\sigma\, \boldsymbol\xi, \qquad \boldsymbol\xi \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),$$

<p align="right">(17.5.2)</p>

<a id="eq_diffusion-ddim-family" name="eq_diffusion-ddim-family"></a>

with $\boldsymbol\xi$ independent of $\boldsymbol\epsilon$. The two noise
variances add to $\sigma_s^2$, so given $\mathbf{x}_0$ the point
$\mathbf{x}_s$ has its correct distribution for every $\tilde\sigma$, and
since $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t \mathbf{x}_0) /
\sigma_t$, each $\tilde\sigma$ defines a step from $\mathbf{x}_t$ to
$\mathbf{x}_s$. A sampler uses the network's estimates in place of
$\mathbf{x}_0$ and $\boldsymbol\epsilon$:

$$\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\, \hat{\boldsymbol\epsilon} + \tilde\sigma\, \boldsymbol\xi.$$

<p align="right">(17.5.3)</p>

<a id="eq_diffusion-ddim-step" name="eq_diffusion-ddim-step"></a>

The step moves the predicted clean point to level $s$ together with the
predicted noise, and replaces part of that noise by fresh noise.
Song et al. (2020) measure the fresh part by a strength
$\eta \geq 0$,

$$\tilde\sigma = \eta\, \sigma_s \sqrt{1 - \kappa^2}, \qquad \kappa = \frac{\sigma_s \alpha_t}{\alpha_s \sigma_t}.$$

<p align="right">(17.5.4)</p>

<a id="eq_diffusion-ddim-eta" name="eq_diffusion-ddim-eta"></a>

Here $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s < 1$, with $\mathrm{SNR} =
\alpha^2 / \sigma^2$. At $\eta = 1$, $\tilde\sigma^2$ is the variance of
$\mathbf{x}_s$ given $\mathbf{x}_t$ and $\mathbf{x}_0$ under the noising
chain of [Section 17.2](#sec_diffusion-gaussian-paths) (Exercise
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
$\mathbf{x}_t$ is standard Gaussian at every time, so the exact sampler
should move no point. The exact estimates are $\hat{\mathbf{x}}_0 = \alpha_t
\mathbf{x}_t$ and $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x}_t$, and
one deterministic stride from $t = 1$ to $t = 0$ returns $\hat{\mathbf{x}}_0
= \alpha_1 \mathbf{x}_1$: with $\alpha_1 \approx 0.0066$ the whole cloud
collapses onto its mean. The step holds the noise estimate fixed across the
stride, while along the exact trajectory it changes.

At $\eta = 0$ the step is $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 +
\sigma_s \hat{\boldsymbol\epsilon}$, the step that `ode_sample` takes in
[Section 17.3](#sec_diffusion-integration). In the coordinates $\bar{\mathbf{x}} =
\mathbf{x} / \alpha_t$ and $\bar\sigma_t = \sigma_t / \alpha_t$ derived
there it reads

$$\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\, \hat{\boldsymbol\epsilon},$$

one Euler step of the probability-flow ODE $d\bar{\mathbf{x}} / d\bar\sigma =
\hat{\boldsymbol\epsilon}$, and the ratio $\kappa$ above is simply
$\bar\sigma_s / \bar\sigma_t$. On every Gaussian path, then, DDIM is
Euler's method, and with $\eta = 0$ `ddim_sample` and `ode_sample` on the
same levels compute one function in two coordinate systems.
[Deterministic Sampling and Guidance](35_chapter_mdl-dynamics.md#sec_mdl-ddim-guidance) proves the equivalence, together with the two extreme cases: a single data point is
integrated without error by strides of any length, because
$\hat{\boldsymbol\epsilon}$ is then constant along each trajectory, and
Gaussian data shrink at every stride ([Figure: (a) Each forward pair $(x_0,\epsilon)$ of the standardized mixture…](35_chapter_mdl-dynamics.md#fig_mdl-dyn-ddim-strides)).

#### Fresh Noise and Long Steps <a id="fresh-noise-and-long-steps" name="fresh-noise-and-long-steps"></a>

If one network serves every $\eta$, which strength should we use? With
$f = \tilde\sigma^2 / \sigma_s^2$, the step [Eq. 17.5.3](#eq_diffusion-ddim-step)
reads

$$\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \Big(\sqrt{1 - f}\, \hat{\boldsymbol\epsilon} + \sqrt{f}\, \boldsymbol\xi\Big), \qquad f = \eta^2 \Big(1 - \frac{\mathrm{SNR}_t}{\mathrm{SNR}_s}\Big).$$

Every member places the clean estimate at level $s$ in the same way; a
fraction $f$ of the accompanying noise variance is fresh. On a fine grid $f$
is small even at $\eta = 1$; on a grid of ten steps the $\eta = 1$ sampler
replaces most of the noise at every step.

There is a good argument for fresh noise. The ancestral step of
[Section 17.3](#sec_diffusion-integration) splits, to first order, into a Langevin
step, which leaves the current distribution $p_t$ in place and pulls stray
points back toward it, and an Euler step of the probability-flow ODE; every
reverse process that injects noise and keeps the marginals splits the same
way ([Time Reversal](35_chapter_mdl-dynamics.md#sec_mdl-time-reversal)). A stochastic sampler therefore keeps
pulling its state toward the model's distribution, and an error made at one
step may be partly forgotten at the next. A deterministic sampler carries
every error to the end.

There is an equally good argument against it. The Langevin pull is a
statement about short steps. Over a long step the exact reverse transition
is far from Gaussian (Exercise [Step size and Gaussian reversal](#ex_gaussian-paths-gaussian-reversal)
of [Section 17.3](#sec_diffusion-integration)), and a long stochastic step adds an
error of its own. The deterministic sampler should win at small budgets;
whether the stochastic one overtakes it once the steps are short, we measure
on images in [Quality against Evaluations on Images](#subsec_diffusion-samplers-quality).
[Figure: The two ends of the DDIM family on the three-mode mixture with the…](#fig_diffusion-two-samplers) shows both ends of the family on the
mixture.

![The two ends of the DDIM family on the three-mode mixture with the exact predictor, 200 steps on the variance-preserving path from three starting points at $t = 1$ (circles) to $t = 0$ (crosses); training data in gray. (a) At $\eta = 0$ each start follows a smooth curve into a mode. (b) At $\eta = 1$ the paths are jagged, and here two of the three end in a different mode than in (a); the first half of each path, where noise dominates, is drawn faded. Both produce the same distribution at $t = 0$.](img/mdl-diffusion-two-samplers.svg)

<a id="fig_diffusion-two-samplers" name="fig_diffusion-two-samplers"></a>

Two stochastic samplers must be kept apart. The ancestral chain adds the
variance of the forward step, $\sigma_t^2 - (\alpha_t / \alpha_s)^2
\sigma_s^2$, while $\eta = 1$ adds the posterior variance, smaller by the
factor $\sigma_s^2 / \sigma_t^2$. Both move to the same mean. The ancestral
chain is therefore not a member of the family: the noise it keeps and the
noise it adds have variances that sum to more than $\sigma_s^2$. Which
variance is right? Neither, in general. The posterior variance is exact when
the data are a single point, since then $\mathbf{x}_t$ leaves no doubt about
$\mathbf{x}_0$, and the forward-step variance is exact for standard Gaussian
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
[Section 17.1](#sec_diffusion-denoising), whose posterior mean, and with it the
exact pair $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$, we can compute
at every level; `pred_exact` wraps that pair in the interface of the
samplers. We draw 20,000 starting points and as many data points, and print
the data's *spread*, the mean squared distance of a point to the nearest
mode center ([Section 17.1](#sec_diffusion-denoising)). Each mode has variance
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
none. Every member splits the same budget $\sigma_s^2$ between kept noise
and fresh noise. For Gaussian data the clean estimate and the noise
estimate are both positive multiples of $\mathbf{x}_t$, so the kept noise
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
([Section 38.2](35_chapter_mdl-dynamics.md#sec_mdl-euler-runge-kutta)) takes the Euler step as a trial,
evaluates the slope again at the trial point, and moves with the average of
the two slopes:

$$
\begin{aligned}
\bar{\mathbf{x}}' &= \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t), \\
\bar{\mathbf{x}}_s &= \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\, \frac{\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t) + \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}', \bar\sigma_s)}{2}.
\end{aligned}
$$

Its error falls with the square of the step size, at two evaluations per
step. For standard Gaussian data the noise estimate is
$\hat{\boldsymbol\epsilon} = \bar\sigma \bar{\mathbf{x}} / (1 +
\bar\sigma^2)$, and the exact flow multiplies $\bar{\mathbf{x}}$ by
$\sqrt{(1 + \bar\sigma_s^2) / (1 + \bar\sigma_t^2)}$. From $\bar\sigma_t =
1$ to $\bar\sigma_s = 0.5$ the exact factor is $0.791$, Euler's step gives
$0.75$ and Heun's $0.80$: errors of $0.041$ and $0.009$, about a quarter of
the error for twice the evaluations. Two steps cannot take a second slope.
At $\bar\sigma = 0$ there is no noise left to estimate, and a step from
$\bar\sigma = \infty$ is infinitely long and can be written only in the
form $\hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$. The
last step, to $\bar\sigma = 0$, and a first step from $\bar\sigma = \infty$
are therefore Euler steps, and `heun_sample` spends $2n - 1$ evaluations
on $n$ steps, or $2n - 2$ from pure noise on the linear path.

Whether the second evaluation helps depends on where the steps are. On a
one-dimensional mixture with the exact field, Heun's method on an even grid
loses to Euler's below about forty evaluations, while on a grid crowded
toward the data it wins at every budget, and the same crowding more than
doubles the error of Euler's method
([Sampling with a Learned Field](35_chapter_mdl-dynamics.md#sec_mdl-sampling-learned-dynamics)).
Karras et al. (2022) separated two choices that earlier
samplers had made together, the order of the method and the placement of its
steps, and crowd the steps by spacing $\bar\sigma^{1/\rho}$ evenly,

$$\bar\sigma_i = \Big(\bar\sigma_{\max}^{1/\rho} + \tfrac{i}{n - 1}\big(\bar\sigma_{\min}^{1/\rho} - \bar\sigma_{\max}^{1/\rho}\big)\Big)^{\rho}, \qquad i = 0, \ldots, n - 1,$$

followed by a last step to $\bar\sigma = 0$, with $\bar\sigma_{\max} = 80$,
$\bar\sigma_{\min} = 0.002$ and $\rho = 7$ for images in $[-1, 1]$. The grid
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
linear part is an exponential decay, here the factor $\alpha_t$, and
dividing by $\alpha_t$ removes it. What remains, $d\bar{\mathbf{x}} /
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
$\Delta = \bar\sigma_s - \bar\sigma_t$ for the current step, $\Delta'$ for
the previous one, and $\hat{\boldsymbol\epsilon}_t$,
$\hat{\boldsymbol\epsilon}'$ the estimates at their starts, the
second-order Adams--Bashforth step is

$$\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + \Delta \Big(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}\big(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}'\big)\Big).$$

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
[Section 17.4](#sec_diffusion-images) (about 1.2 million parameters) on the
velocity of the linear path for ten thousand updates, a few minutes on one
GPU. A tenth of its labels are replaced by a null label, and we sample from
the moving average of its weights. This one network serves the rest of the
section. Samplers without guidance ($\gamma = 1$ below) ask for every class
equally often (sample $i$ for class $i$ mod 10), guided ones ($\gamma > 1$)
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
in `d2l.FeatureCNN` features ([Section 17.4](#sec_diffusion-images)). At this size
two sets of real images already score a little under 1 against each other,
and the score moves by 0.15 to 0.2 from one draw of images to the next
([A Reference Value for the Fréchet Distance](#subsec_diffusion-fd-reference)). Every measurement is therefore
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

Step placement matters as much as solver order. At 10 evaluations, Euler's method scores $\approx 3.2$ on the linear grid, $\approx 5$ on the VP grid, and $\approx 6.5$ on the EDM ($\rho = 7$) grid, while Heun's method scores $\approx 1.6$ on the linear grid versus $12$–$15$ on EDM. Lowering $\rho$ to $3$ (which shifts steps from the data end toward high noise) degrades 10- and 20-evaluation performance even further. Above $\bar\sigma \approx 4$ (several times the pixel standard deviation $\approx 0.7$), the noisy image is nearly pure Gaussian noise and trajectories are almost straight; the linear grid crosses $\bar\sigma > 4$ in two steps ($\infty \to 9 \to 4$), whereas the 10-step EDM grid spends four steps there and leaves too few steps for the intermediate regime where garment structure forms.

#### Integration Error, Guidance and the Choice of a Sampler <a id="integration-error-guidance-and-the-choice-of-a-sampler" name="integration-error-guidance-and-the-choice-of-a-sampler"></a>

So far FD alone has judged the samplers, and FD scores a set of samples. It
does not say how far each sample lies from the point that an exact
integration of the field would reach from the same noise image. To see what
a solver loses beyond what FD notices, we integrate every noise image with
200 evaluations of Heun's method as a reference and measure each solver's
root-mean-square distance per pixel to it.

We do this for two fields, since guidance changes the field being
integrated. Classifier-free guidance
([Classifier-Free Guidance](#subsec_diffusion-images-guided)) extrapolates from the unlabeled
to the labeled prediction, $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing +
\gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$, so $\gamma = 1$ is the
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
different kind of model ([Section 17.8](#sec_diffusion-few-step)).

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
$t' > t$ by the Euler step

$$\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t),$$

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
$\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_{t'}, \bar\sigma_{t'})$, read at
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
\mathbf{z}_u &= \frac{\sin\big((1 - u)\omega\big)\, \mathbf{z}_0 + \sin(u \omega)\, \mathbf{z}_1}{\sin \omega}, \\
\cos \omega &= \frac{\mathbf{z}_0^\top \mathbf{z}_1}{\|\mathbf{z}_0\| \|\mathbf{z}_1\|},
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
noise, to an intermediate time $t_0$ with $\mathbf{x}_{t_0} = \alpha_{t_0}
\mathbf{y} + \sigma_{t_0} \boldsymbol\epsilon$, and run the sampler from
$t_0$ back to the data. The noise hides the details of the input that real
images do not have, the sampler replaces them by details that real images
do have, and the coarse layout survives. The time $t_0$ sets the balance
between fidelity to the input and realism. How good can that balance be?

Our rough inputs are the ten class-mean images, blurred silhouettes that no
real garment looks like, each noised a hundred times to $t_0 \in \{0.3,
0.5, 0.7, 1\}$ and integrated back with 25 DDIM steps under its class label.
We print the squared distance per pixel to the input (fidelity) and the FD
of the 1,000 outputs (realism); the row $t_0 = 0$ holds the inputs.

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

The inputs score an FD of 85 to 87; as $t_0$ grows, the distance to the
input grows and the FD falls. At $t_0 = 0.3$ the outputs are sharper than
the mean images but blotchy, and their FD of about 30 is that of the
ten-step ancestral chain, far from any deterministic sampler's. At $0.5$
they look like garments with odd textures (11 to 12). Only at $0.7$ does
the FD, about 4, come near that of the ten-step deterministic samplers, and
by then the outline and pose are all that survive of the input. At $t_0 = 1$
the input is gone: each output is a fresh sample of its class, with an FD
below 2, and since the two rows start from the same noise images, the rows
at $0.7$ and $1$ often look alike. For an input as crude as a class mean,
realism arrives only at a $t_0$ that leaves little of the input.

#### Inpainting <a id="inpainting" name="inpainting"></a>

Suppose that we know part of an image, the upper half, say, and want the
model to fill in the rest. Write $\mathbf{m}$ for the mask that is one on
the known pixels and $\mathbf{y}$ for their values. At every level we know
what the known pixels of $\mathbf{x}_s$ should look like: $\alpha_s
\mathbf{y}$ plus noise of scale $\sigma_s$. Replacement inpainting
(Song, 2021; Lugmayr et al., 2022) therefore takes each
sampler step as usual and then overwrites the known pixels with a fresh
noisy copy of $\mathbf{y}$ at the new level,

$$\mathbf{x}_s \leftarrow \mathbf{m} \odot \big(\alpha_s \mathbf{y} + \sigma_s \boldsymbol\xi\big) + (\mathbf{1} - \mathbf{m}) \odot \mathbf{x}_s.$$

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

Because training depends only on the marginal distribution of $\mathbf{x}_t$ at each time $t$, a single trained network supports the entire DDIM sampler family parameterized by the stochasticity strength $\eta \ge 0$. At $\eta = 0$, DDIM is deterministic and coincides with Euler's method on the probability-flow ODE $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ in the rescaled coordinates $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha_t, \sigma_t/\alpha_t)$. On our Fashion-MNIST model, deterministic ODE solvers consistently outperform stochastic samplers ($\eta = 1$ and the ancestral chain) at small and moderate budgets: Heun's second-order method on the linear grid reaches the model's FD plateau in about 20 evaluations, while the second-order Adams–Bashforth multistep solver reaches the guided plateau by 50 evaluations at one evaluation per step. Running the deterministic ODE backward (`ddim_invert`) maps any image to a latent noise code, supporting spherical latent interpolation, partial-noising image edits, and replacement inpainting without retraining.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_samplers-forward-step" name="ex_samplers-forward-step"></a>**The forward step and the Markov member.** ● Given $\mathbf{x}_0$, draw
   $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ and
   $\mathbf{x}_s$ from [Eq. 17.5.2](#eq_diffusion-ddim-family) with the same
   $\boldsymbol\epsilon$.
    1. Compute the mean and the covariance of $\mathbf{x}_t$ given
       $\mathbf{x}_s$ and $\mathbf{x}_0$ by conditioning the joint Gaussian.
    1. Show that the mean depends on $\mathbf{x}_0$ unless $\tilde\sigma$
       takes its value at $\eta = 1$, and that the conditional is then the
       forward step $\mathbf{x}_t = (\alpha_t / \alpha_s) \mathbf{x}_s +
       \sqrt{\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2}\,
       \boldsymbol\nu$ of the noising chain of
       [Section 17.2](#sec_diffusion-gaussian-paths), and conclude that this chain
       is the only member of the family whose forward process is Markov.
    1. Show that with $\tilde\sigma = 0$ at every step the forward process
       is $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t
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
       $x_s$ after one step from $x_t \sim \mathcal{N}(0, \alpha_t^2 v +
       \sigma_t^2)$ as a function of $c = \sqrt{\sigma_s^2 -
       \tilde\sigma^2}$, and show with the Cauchy--Schwarz inequality that it
       stays below the exact $\alpha_s^2 v + \sigma_s^2$ and falls as $\eta$
       grows. Which of the spreads printed in this section does this explain?
    1. Take $v = 0.25$, the variance of one coordinate of a mode of `mix`.
       Compute the standard deviation $s$ of deterministic samples from $x_1
       \sim \mathcal{N}(0, 1)$ on the variance-preserving grids with 200,
       50, 20, 10 and 5 steps. Compare $2s^2$, the spread of a
       two-dimensional cloud with this standard deviation per coordinate,
       with the data's $0.5$ and with the spreads printed in this section.
       Does a Gaussian mode predict the mixture's contraction, more of it,
       or less?
1. <a id="ex_samplers-dpm-solver" name="ex_samplers-dpm-solver"></a>[extended] **A second-order sampler in log-SNR.** ●● DPM-Solver-2
   (Lu et al., 2022) takes a step from $\bar\sigma$ to
   $\bar\sigma'$ in two evaluations, the second at the midpoint
   $\bar\sigma_m = \sqrt{\bar\sigma \bar\sigma'}$ in $\log \bar\sigma$:
   $\bar{\mathbf{x}}_m = \bar{\mathbf{x}} + (\bar\sigma_m - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ and
   $\bar{\mathbf{x}}' = \bar{\mathbf{x}} + (\bar\sigma' - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_m, \bar\sigma_m)$.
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
   to the posterior mean $\alpha_s \hat{\mathbf{x}}_0 + \sigma_s \kappa
   \hat{\boldsymbol\epsilon}$ and adds Gaussian noise of variance $v$ per
   coordinate. Ho (2020) tried the forward-step variance and
   the posterior variance; Bao et al. (2022) found the best $v$
   for any data. Assume exact estimates, and let $\bar e_t =
   \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 / d$ be
   the error per coordinate of the exact noise estimate at time $t$ in $d$
   dimensions.
    1. Exercise [Step size and Gaussian reversal](#ex_gaussian-paths-gaussian-reversal)a of
       [Section 17.3](#sec_diffusion-integration) shows that the true reverse
       transition $q(\mathbf{x}_s \mid \mathbf{x}_t)$ has covariance $\tau^2
       \mathbf{I} + c^2 \textrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)$, where
       $c$ is the coefficient of $\mathbf{x}_0$ in the mean of
       $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$. Write that mean as
       $\alpha_s \mathbf{x}_0 + \sigma_s \kappa \boldsymbol\epsilon$ with
       $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t
       \mathbf{x}_0)/\sigma_t$, and conclude that $\tau^2 = \tilde\sigma^2$,
       the posterior variance, and $c = k = \alpha_s - \sigma_s \kappa\,
       \alpha_t / \sigma_t$. What is the mean of the true reverse
       transition?
    1. Show that the $v$ that minimizes the expected KL divergence from
       $q(\mathbf{x}_s \mid \mathbf{x}_t)$ to the Gaussian step is
       $v^\star = \tilde\sigma^2 + k^2 \bar\sigma_t^2 \bar e_t$, and that
       $\bar e_t = 1 - \sigma_t^2\, \mathbb{E}\|\nabla \log
       p_t(\mathbf{x}_t)\|^2 / d$, so that $v^\star$ follows from the score
       alone.
    1. Show that $v^\star$ is the posterior variance when the data are one
       point, and the forward-step variance when the data are standard
       Gaussian on the variance-preserving path.
    1. (Optional, code.) Estimate $\bar e_t$ on the mixture with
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
       times per level. Implement it with $r \in \{1, 5, 10\}$ at 50 levels
       and measure the seam again. What does each repetition cost?
    1. Draw five completions of one test image for each $r$. How varied are
       they?
1. <a id="ex_samplers-class-edit" name="ex_samplers-class-edit"></a>[code] **Editing toward another class.** Use the class-conditional model
   of this section and steer with
   `d2l.make_pred(d2l.cfg(ema, c, gamma), lin, 'velocity')`, where `c` holds
   one label per image.
    1. Noise 100 test images of trousers to $t_0 \in \{0.3, 0.5, 0.7, 0.9\}$
       and integrate back with 25 DDIM steps toward the label of dresses, at
       $\gamma = 1$ and $\gamma = 2$. Report the fraction of outputs that
       `cnn` classifies as dresses and the squared distance per pixel to the
       input, as in the editing cell.
    1. From pure noise, sample with the label of trousers and $\gamma = 1$
       from $t = 1$ down to $t^*$, then with the label of dresses and the
       two scales of (a) down to $t = 0$ (`ddim_sample` takes `t_start` and
       `t_end`), for $t^* \in \{0.3, 0.5, 0.7, 0.9\}$. Plot the fraction
       classified as dresses against $t^*$, next to the curve of (a) against
       $t_0$, and compare both with the commitment time of Exercise
       [Commitment time](#ex_gaussian-paths-commitment-time) of
       [Section 17.3](#sec_diffusion-integration) on the mixture.
    1. Show that with an exact network the two experiments at the same
       $\gamma$ and $t_0 = t^*$ produce outputs with the same distribution.
       Which differences between the curves remain, and where do they come
       from?

    *Part (a) is adapted from Berkeley CS180/280A,
    [Project 5A](https://cal-cs180.github.io/fa25/hw/proj5/parta.html)
    (Fall 2025), Section 1.7.3.*

[Discussions](https://d2l.discourse.group/t/36890)

## Likelihood, Weighting and the Design Space <a id="sec_diffusion-design-space" name="sec_diffusion-design-space"></a>

In the preceding sections we trained diffusion and flow-matching models by unweighted squared error on noise or velocity targets and evaluated them by their samples. Unlike the adversarial models of [Chapter 16](22_chapter_generative-adversarial-networks.md#chap_gans), diffusion models also assign probability densities to data points: Sohl (2015) and Ho (2020) showed that the reverse Markov chain defines a latent-variable model whose evidence lower bound (ELBO) decomposes into a weighted sum of noise-prediction regressions across noise levels, while the probability-flow ODE defines an exact log-likelihood via the instantaneous change-of-variables formula (Song, 2021).

Furthermore, Kingma et al. (2021) and Kingma & Gao (2023) showed that when written in terms of the log signal-to-noise ratio $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$, every standard diffusion and flow-matching objective reduces to the same integral of the noise-prediction error weighted by a function $w(\lambda)$. Alongside this loss weighting, Karras et al. (2022) (EDM) identified input/output preconditioning and the training noise-level distribution as independent design axes. In this section we derive the discrete and continuous ELBO, compare exact flow likelihoods and bounds on the three-mode mixture, unify published objectives by their implied log-SNR weightings $w(\lambda)$, and run a controlled one-factor ablation on Fashion-MNIST.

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

Let us first write the chain of [Section 17.2](#sec_diffusion-gaussian-paths) as a generative model and bound its likelihood; the noise regression will then appear by itself.

#### The Chain as a Latent-Variable Model <a id="the-chain-as-a-latent-variable-model" name="the-chain-as-a-latent-variable-model"></a>

Step $k$ of the forward chain shrinks the current point and adds noise, $\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol\epsilon_k$, and the steps compose into one Gaussian draw, $\mathbf{x}_k = \alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon$ with $\alpha_k^2 = \prod_{j \le k}(1 - \beta_j)$ and $\sigma_k^2 = 1 - \alpha_k^2$: the VP path at the times $t_k = k/T$. We write $q$ for the distributions of this forward chain. The generative model runs it backward through learned Gaussian steps,

$$
\begin{aligned}
p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) &= p(\mathbf{x}_T) \prod_{k=1}^{T} p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k), \\
p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k) &= \mathcal{N}\big(\boldsymbol\mu_{\boldsymbol\theta}(\mathbf{x}_k, k),\, \nu_k \mathbf{I}\big),
\end{aligned}
$$

<p align="right">(17.6.1)</p>

<a id="eq_diffusion-reverse-chain" name="eq_diffusion-reverse-chain"></a>

with $p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, a mean $\boldsymbol\mu_{\boldsymbol\theta}$ computed by a network, and fixed variances $\nu_k$ ($\sigma_k$ remains the path's noise scale).

The density of $\mathbf{x}_0$ is this joint integrated over the latents $\mathbf{x}_{1:T}$, an integral over $T$ copies of the data space that we cannot compute. Any distribution $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)$ over the latents turns it into an expectation, $p_{\boldsymbol\theta}(\mathbf{x}_0) = \mathbb{E}_{q}\big[p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) / q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big]$, and since the logarithm is concave, the logarithm of an average is at least the average of the logarithms (Jensen's inequality). For the negative log-likelihood this gives an upper bound,

$$
\begin{aligned}
-\log p_{\boldsymbol\theta}(\mathbf{x}_0)
&= -\log \mathbb{E}_{q}\!\left[\frac{p_{\boldsymbol\theta}(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\right] \\
&\le \mathbb{E}_{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\!\left[-\log \frac{p_{\boldsymbol\theta}(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\right] =: L(\mathbf{x}_0).
\end{aligned}
$$

<p align="right">(17.6.2)</p>

<a id="eq_diffusion-elbo" name="eq_diffusion-elbo"></a>

This is the *evidence lower bound* (ELBO) of variational inference ([Section 36.7](33_chapter_mdl-probability-statistics.md#sec_mdl-latent-em-elbo)) with its sign flipped. In most latent-variable models $q$ has to be learned so that it comes close to the true posterior; here the forward chain supplies it, and nothing about it is learned. The gap in the inequality is $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$, so the bound is tight when the learned reverse chain, given $\mathbf{x}_0$, retraces the forward chain. Averaged over the data, the bound is at least the cross-entropy $\mathbb{E}_{p}[-\log p_{\boldsymbol\theta}(\mathbf{x}_0)] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$, so a model that drops a mode pays on every point of it.

To compare the two chains we substitute their factorizations, the product above for $p_{\boldsymbol\theta}$ and $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) = \prod_k q(\mathbf{x}_k \mid \mathbf{x}_{k-1})$, which splits the bound into one term per step:

$$
L(\mathbf{x}_0) = \mathbb{E}_q\Big[-\log p(\mathbf{x}_T) - \sum_{k=1}^{T} \log \frac{p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k)}{q(\mathbf{x}_k \mid \mathbf{x}_{k-1})}\Big].
$$

<p align="right">(17.6.3)</p>

<a id="eq_diffusion-elbo-steps" name="eq_diffusion-elbo-steps"></a>

The $k$-th term cannot yet be read as a divergence, since the learned step goes from $\mathbf{x}_k$ to $\mathbf{x}_{k-1}$ and the forward step the other way. Bayes' rule turns the forward step around. By the Markov property it does not change when we also condition on $\mathbf{x}_0$, and then

$$
\begin{aligned}
q(\mathbf{x}_k \mid \mathbf{x}_{k-1}) &= q(\mathbf{x}_k \mid \mathbf{x}_{k-1}, \mathbf{x}_0) \\
&= \frac{q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0)\, q(\mathbf{x}_k \mid \mathbf{x}_0)}{q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)}.
\end{aligned}
$$

Substituted for $k \ge 2$, the ratios of marginals telescope, $\prod_{k=2}^{T} q(\mathbf{x}_{k-1} \mid \mathbf{x}_0) / q(\mathbf{x}_k \mid \mathbf{x}_0) = q(\mathbf{x}_1 \mid \mathbf{x}_0) / q(\mathbf{x}_T \mid \mathbf{x}_0)$, and the numerator cancels the forward step left over at $k = 1$. Each remaining logarithm is, in expectation, a divergence:

$$
\begin{aligned}
L(\mathbf{x}_0)
&= \underbrace{D_{\textrm{KL}}\big(q(\mathbf{x}_T \mid \mathbf{x}_0) \,\|\, p(\mathbf{x}_T)\big)}_{L_T} \\
&\quad + \sum_{k=2}^{T} \underbrace{\mathbb{E}_q\, D_{\textrm{KL}}\big(q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k)\big)}_{L_{k-1}} \\
&\quad + \underbrace{\mathbb{E}_q\big[-\log p_{\boldsymbol\theta}(\mathbf{x}_0 \mid \mathbf{x}_1)\big]}_{L_0}.
\end{aligned}
$$

<p align="right">(17.6.4)</p>

<a id="eq_diffusion-elbo-terms" name="eq_diffusion-elbo-terms"></a>

The *prior term* $L_T$ checks that the chain ends at the Gaussian the sampler starts from, the *denoising terms* $L_{k-1}$ compare each learned step with the *forward posterior*, the reversal of step $k$ for a known clean point, and the *reconstruction term* $L_0$ scores the last step. Conditioning on $\mathbf{x}_0$ makes the forward posterior computable: as a product of two Gaussians in $\mathbf{x}_{k-1}$, the forward step and $q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$, it is Gaussian (Exercise [The forward posterior](#ex_design-space-forward-posterior) completes the square),

$$
\begin{aligned}
q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) &= \mathcal{N}\big(\tilde{\boldsymbol\mu}_k, \tilde\beta_k \mathbf{I}\big), \qquad
\tilde\beta_k = \frac{\beta_k\, \sigma_{k-1}^2}{\sigma_k^2}, \\
\tilde{\boldsymbol\mu}_k &= \frac{\alpha_{k-1}\beta_k}{\sigma_k^2}\, \mathbf{x}_0 + \frac{\sqrt{1 - \beta_k}\, \sigma_{k-1}^2}{\sigma_k^2}\, \mathbf{x}_k.
\end{aligned}
$$

<p align="right">(17.6.5)</p>

<a id="eq_diffusion-posterior" name="eq_diffusion-posterior"></a>

The mean is a weighted average of where the clean point and the noisy point put $\mathbf{x}_{k-1}$, and the variance is below the forward step's $\beta_k$: knowing both ends pins the middle down.

The prior and denoising terms compare Gaussians, so one formula evaluates them. For isotropic Gaussians in $d$ dimensions,

$$
\begin{aligned}
&D_{\textrm{KL}}\big(\mathcal{N}(\mathbf{m}_1, v_1 \mathbf{I}) \,\|\, \mathcal{N}(\mathbf{m}_2, v_2 \mathbf{I})\big) \\
&\qquad = \frac{d}{2}\Big(\frac{v_1}{v_2} - 1 - \log\frac{v_1}{v_2}\Big) + \frac{\|\mathbf{m}_1 - \mathbf{m}_2\|^2}{2 v_2},
\end{aligned}
$$

<p align="right">(17.6.6)</p>

<a id="eq_diffusion-gauss-kl" name="eq_diffusion-gauss-kl"></a>

a special case of the formula of [Quantifying the Fit in Nats](22_chapter_generative-adversarial-networks.md#subsec_gan_fit). The first part charges a wrong variance, the second a wrong mean, measured in units of the second variance.

How large is each term? The smallest case can be worked by hand. Take one coordinate, data drawn from $\mathcal{N}(0, 1)$, a chain of $T = 2$ steps with $\beta_1 = \beta_2 = \tfrac12$, so that $\alpha_1^2 = \tfrac12$ and $\alpha_2^2 = \tfrac14$, and the best possible learned means. The prior term compares the chain's end $\mathcal{N}(\alpha_2 x_0, \tfrac34)$ with $\mathcal{N}(0, 1)$ and equals $x_0^2/8 + 0.019$, or $0.144$ on average: two large steps leave much of $x_0$ behind. The forward posterior of the second step has mean $\tfrac{\sqrt 2}{3}(x_0 + x_2)$ and variance $\tilde\beta_2 = \tfrac13$, and the best learned step replaces $x_0$ in that mean by its best guess from $x_2$, which is still uncertain by a variance of $\tfrac34$. With $\nu_k = \beta_k$, the forward step's own variance, the expected bound is

$$
\mathbb{E}\, L = \underbrace{0.144}_{L_2} + \underbrace{0.203}_{L_1} + \underbrace{1.072}_{L_0} = 1.419 = \tfrac12 \log(2\pi e),
$$

the true negative log-likelihood of $\mathcal{N}(0, 1)$: for Gaussian data and these variances, two steps already make the bound exact. The reconstruction term is the easiest to check. Given $x_1$, the clean point is still uncertain by a variance of $\tfrac12$, which is just $\nu_1$, so $L_0 = \tfrac12 \log(2\pi \cdot \tfrac12) + \tfrac12 = 1.072$. With $\nu_2 = \tilde\beta_2$ instead, $L_1$ grows to $0.25$ and the bound to $1.466$. The reason is worth remembering. The forward posterior knows $x_0$, so its variance is small; the learned step from $x_2$ does not, and its variance has to include that uncertainty too. At $T = 1000$ the prior term is nearly zero, each step is small, and the denoising terms carry the training signal.

#### From the Bound to Weighted Regression <a id="from-the-bound-to-weighted-regression" name="from-the-bound-to-weighted-regression"></a>

Each denoising term compares two Gaussians whose variances do not depend on the network, so by [Eq. 17.6.6](#eq_diffusion-gauss-kl) only the distance between the means involves $\boldsymbol\theta$:

$$
L_{k-1} = \mathbb{E}_q\Big[\frac{1}{2\nu_k} \big\|\tilde{\boldsymbol\mu}_k(\mathbf{x}_k, \mathbf{x}_0) - \boldsymbol\mu_{\boldsymbol\theta}(\mathbf{x}_k, k)\big\|^2\Big] + \textrm{const},
$$

<p align="right">(17.6.7)</p>

<a id="eq_diffusion-mean-matching" name="eq_diffusion-mean-matching"></a>

where the constant vanishes for $\nu_k = \tilde\beta_k$: each step asks the network for the mean of the forward posterior.

The network does not have to output that mean directly. Substituting $\mathbf{x}_0 = (\mathbf{x}_k - \sigma_k \boldsymbol\epsilon)/\alpha_k$ into [Eq. 17.6.5](#eq_diffusion-posterior) and using $\sigma_k^2 = \beta_k + (1 - \beta_k)\sigma_{k-1}^2$, the coefficients of $\mathbf{x}_k$ combine into $1/\sqrt{1 - \beta_k}$ and the mean becomes

$$
\tilde{\boldsymbol\mu}_k = \frac{1}{\sqrt{1 - \beta_k}}\Big(\mathbf{x}_k - \frac{\beta_k}{\sigma_k}\, \boldsymbol\epsilon\Big).
$$

<p align="right">(17.6.8)</p>

<a id="eq_diffusion-posterior-mean-eps" name="eq_diffusion-posterior-mean-eps"></a>

Everything here but $\boldsymbol\epsilon$ is known to a network that receives $\mathbf{x}_k$ and $k$, so we let it predict the noise and form its mean the same way,

$$
\boldsymbol\mu_{\boldsymbol\theta}(\mathbf{x}_k, k) = \frac{1}{\sqrt{1 - \beta_k}}\Big(\mathbf{x}_k - \frac{\beta_k}{\sigma_k}\, \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_k, k)\Big),
$$

<p align="right">(17.6.9)</p>

<a id="eq_diffusion-mu-theta" name="eq_diffusion-mu-theta"></a>

and the difference of the two means is a multiple of the noise error:

$$
\begin{aligned}
L_{k-1} &= \mathbb{E}_{\mathbf{x}_0, \boldsymbol\epsilon}\Big[\frac{\beta_k^2}{2\nu_k (1 - \beta_k)\sigma_k^2}\, \big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon, k)\big\|^2\Big] \\
&\quad + \textrm{const}.
\end{aligned}
$$

<p align="right">(17.6.10)</p>

<a id="eq_diffusion-lt-eps" name="eq_diffusion-lt-eps"></a>

Each term of the bound is the noise regression of [Section 17.2](#sec_diffusion-gaussian-paths) at one level, with a weight, for $\nu_k = \tilde\beta_k$ equal to $\beta_k / (2(1 - \beta_k)\sigma_{k-1}^2)$. Over step $k$ the signal-to-noise ratio $\alpha_k^2/\sigma_k^2$ falls by the factor $\sigma_k^2 / ((1 - \beta_k)\sigma_{k-1}^2) = 1 + \beta_k/((1 - \beta_k)\sigma_{k-1}^2)$, so with $\lambda_k = \log(\alpha_k^2/\sigma_k^2)$ the weight is

$$
\frac{\beta_k}{2(1 - \beta_k)\sigma_{k-1}^2} = \tfrac12\big(e^{\lambda_{k-1} - \lambda_k} - 1\big) \approx \tfrac12(\lambda_{k-1} - \lambda_k).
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

Where the steps are small, the weight for $\nu_k = \tilde\beta_k$ equals half the log-SNR step, and the weight for $\nu_k = \beta_k$ differs from it only at the start. Both are largest at the first steps, where the log-SNR drops fastest: twice the printed half-steps gives $0.78$ at $k = 2$ and $0.157$ at $k = 10$. No grid of equal time steps escapes this. Even a constant $\beta$ lowers the log-SNR by at least $\log(k/(k-1))$ at step $k$, which is $\log 2 \approx 0.69$ at $k = 2$ and $\log(10/9) \approx 0.105$ at $k = 10$; our $\beta$ grows along the chain, and our first steps drop by more. After the first few dozen steps both weights stay near $0.01$ or below. The simple loss of [Section 17.2](#sec_diffusion-gaussian-paths),

$$
L_{\textrm{simple}}(\boldsymbol\theta) = \mathbb{E}_{k,\, \mathbf{x}_0,\, \boldsymbol\epsilon}\, \big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon, k)\big\|^2,
$$

with $k$ uniform on $\{1, \ldots, T\}$, sets every weight to one and so neglects the least noisy steps relative to the bound. Ho (2020) found that it nevertheless gives better samples. Those steps hold the finest details of an image ([Noise Levels and Image Scales](#subsec_diffusion-design-space-scales)), which a likelihood counts in full and a viewer hardly notices.

As the steps shrink, the weighted sum becomes an integral over the log-SNR,

$$
L(\mathbf{x}_0) \to \frac12 \int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}_{\boldsymbol\epsilon}\big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda)\big\|^2\, d\lambda + L_T + L_0,
$$

<p align="right">(17.6.11)</p>

<a id="eq_diffusion-elbo-continuous" name="eq_diffusion-elbo-continuous"></a>

where $\mathbf{x}_\lambda$ is the point of the path with log-SNR $\lambda$ (Kingma et al., 2021), from $\lambda_{\max}$ at the smallest noise level to $\lambda_{\min}$ at the path's end. In words, the bound is the noise error integrated over the log-SNR with weight one, plus the two end terms. The limit needs steps small in $\lambda$, which the chain's grid lacks at the data end: from the first step to the second the log-SNR falls by more than $\log 2$, whatever $T$ is. There the chain's bound is loose (Exercise [The weights of the bound](#ex_design-space-weights-of-the-bound)).

#### A Number for the Mixture <a id="a-number-for-the-mixture" name="a-number-for-the-mixture"></a>

Two numbers measure the likelihood of a trained network. The bound [Eq. 17.6.11](#eq_diffusion-elbo-continuous) belongs to the stochastic reverse process. The probability-flow ODE of [Section 17.3](#sec_diffusion-integration) is a deterministic map from noise to data, and its density follows by a change of variables. For the exact field the two agree; for a trained network they need not. We train a noise predictor on the VP path with the mixture recipe of [Section 17.2](#sec_diffusion-gaussian-paths) for $20{,}000$ steps.

<a id="design-space-a-number-for-the-mixture" name="design-space-a-number-for-the-mixture"></a>

```python
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)

torch.manual_seed(0)
_, ema, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(vp, 'eps'),
    lambda: mix.sample(512), 20_000, cosine=True, ema_half_life=700)
```

Along a trajectory of $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ the log-density changes at the rate $-\nabla \cdot \mathbf{u}_t$: where the flow spreads points apart, the density thins. This is the instantaneous change of variables of [Continuous Normalizing Flows](35_chapter_mdl-dynamics.md#sec_mdl-continuous-normalizing-flows). Integrating from a data point at a small time $t_{\min}$ to $t = 1$, where the density is a standard Gaussian, gives

$$
\log p(\mathbf{x}_{t_{\min}}) = \log \mathcal{N}(\mathbf{x}_1; \mathbf{0}, \mathbf{I}) + \int_{t_{\min}}^{1} \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\, dt.
$$

`pf_nll` integrates the point and its accumulated divergence together on 100 steps that crowd toward the data, where the field changes fastest. It uses the classical fourth-order Runge--Kutta method ([Section 38.2](35_chapter_mdl-dynamics.md#sec_mdl-euler-runge-kutta)), a relative of Heun's method of [Section 17.5](#sec_diffusion-samplers) that evaluates the field four times per step. The velocity comes from the noise prediction through the conversions of [Section 17.2](#sec_diffusion-gaussian-paths). The divergence is the trace of the $2 \times 2$ Jacobian, one forward-mode derivative per coordinate; in $d$ dimensions that is $d$ derivatives per evaluation, which is why an image needs a cheaper estimate (Exercise [Likelihoods in many dimensions](#ex_design-space-hutchinson)). We start at $t_{\min} = 0.001$, where the noise is about $1\%$ of the signal, and take the mixture's exact noise prediction as the reference.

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

The bound needs its two end terms. The prior term is about $\tfrac12 \alpha_1^2 \|\mathbf{x}_0\|^2 \approx 2 \cdot 10^{-4}$ nats. The last step outputs a Gaussian around $\hat{\mathbf{x}}_0$ with the variance $e^{-\lambda_{\max}} = \sigma^2/\alpha^2$ of the smallest noise level, and since $\mathbf{x}_0 - \hat{\mathbf{x}}_0 = (\sigma/\alpha)(\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)$,

$$
L_0 = \frac{d}{2} \log\big(2\pi e^{-\lambda_{\max}}\big) + \frac12\, \mathbb{E}\big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_{t_{\min}}, t_{\min})\big\|^2 .
$$

We can predict the split before the cell prints it. In two dimensions at a noise level of $0.01$ the first part is about $-7.3$ nats, the log-normalizer of a very narrow Gaussian. The second is about $1$, half the expected squared error of a network that cannot tell noise this small from the data's own variation, so $L_0 \approx -6.3$. If the whole bound is near 2.5 nats, the integral alone must be about $2.5 + 6.3 \approx 8.8$ nats. Neither part is a likelihood; only the sum bounds one.

`bound` estimates the integral by Monte Carlo, with $\lambda$ uniform and stratified. Pinning the bound down to $0.01$ nats takes a few million network evaluations. The difference between two predictors takes far fewer when both see the same points, levels and noise, because most of the Monte Carlo noise is then common to both and cancels ([Paired Comparisons](33_chapter_mdl-probability-statistics.md#subsec_mdl-paired-comparisons)); `bound` therefore evaluates a list of predictors on shared draws.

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

Each of our losses draws a time $t$, forms $\mathbf{x}_t$, and takes the squared error of a target. At fixed $\mathbf{x}_t$ every target is affine in the noise prediction, with a scalar slope that depends only on $t$, so each squared error is $c(t)\, \|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$ for a factor $c(t)$ set by the target and the path. Changing the variable from $t$ to $\lambda$ gives the form of Kingma & Gao (2023),

$$
\begin{aligned}
\mathcal{L}_w &= \frac12 \int_{\lambda_{\min}}^{\lambda_{\max}} w(\lambda)\, \mathbb{E}\big\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda) - \boldsymbol\epsilon\big\|^2\, d\lambda, \\
w(\lambda) &= 2\, c(t)\, p(t) \left|\frac{dt}{d\lambda}\right|,
\end{aligned}
$$

<p align="right">(17.6.12)</p>

<a id="eq_diffusion-weighted-loss" name="eq_diffusion-weighted-loss"></a>

where $p(t)$ is the density of training times. A loss is thus described completely by one function, how much it cares about the noise error at each log-SNR. The bound [Eq. 17.6.11](#eq_diffusion-elbo-continuous) is the weighting $w \equiv 1$.

The expectation inside the integral does not depend on the path: at the same $\lambda$ two paths hold the same noisy point up to scale ([Section 17.2](#sec_diffusion-gaussian-paths)), so the network faces the same prediction problem. A schedule thus enters $\mathcal{L}_w$ only through the weighting and the endpoints $\lambda_{\min}$ and $\lambda_{\max}$; for the bound, schedules with the same endpoints give the same loss (Kingma et al., 2021).

As the smallest worked case, take the noise loss with uniform $t$ on the linear path, $c = p = 1$. There $\sigma_t/\alpha_t = t/(1 - t) = e^{-\lambda/2}$, so $t = 1/(1 + e^{\lambda/2})$ and $|dt/d\lambda| = \tfrac18 \operatorname{sech}^2(\lambda/4)$. The weighting $w(\lambda) = \tfrac14 \operatorname{sech}^2(\lambda/4)$ is a bump centered at $\lambda = 0$, where signal and noise are equally strong, decaying like $e^{-|\lambda|/2}$ on both sides.

#### Weightings of Published Objectives <a id="weightings-of-published-objectives" name="weightings-of-published-objectives"></a>

The other objectives need two conversions. On the VP path the $\mathbf{v}$-target of Salimans & Ho (2022) satisfies $\hat{\mathbf{v}} - \mathbf{v} = (\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)/\alpha_t$, so $c = 1/\alpha_t^2 = 1 + e^{-\lambda}$. The velocity on the linear path satisfies the same relation, and there $1/\alpha_t = 1 + e^{-\lambda/2}$. With uniform $t$ this gives the following weightings, each up to a constant factor (Exercise [The implied weighting](#ex_design-space-implied-weighting) derives them). The EDM row, which draws its own levels, uses the data's scale $\sigma_{\mathrm{data}}$, defined with EDM below.

| objective | path and noise levels | $w(\lambda)$ |
|---|---|---|
| bound (ELBO) | any path | $1$ |
| noise, DDPM | VP, linear $\beta$, $t$ uniform | $\lvert dt/d\lambda\rvert$ |
| noise | linear, $t$ uniform | $\operatorname{sech}^2(\lambda/4)$, a bump at $\lambda = 0$ |
| noise | cosine, $t$ uniform | $\operatorname{sech}(\lambda/2)$ |
| $\mathbf{v}$ | cosine, $t$ uniform | $e^{-\lambda/2}$ |
| velocity (flow matching) | linear, $t$ uniform | $e^{-\lambda/2}$ |
| EDM | $\log(\sigma_t/\alpha_t) \sim \mathcal{N}(-1.2, 1.2^2)$ | $\mathcal{N}(\lambda; 2.4, 2.4^2)\,(e^{-\lambda} + \sigma_{\mathrm{data}}^2)$ |

Algebra of this kind is easy to get wrong by a factor, so let us have the computer check two rows and the peak of the DDPM weighting. `weighting` computes $w(\lambda)$ for uniform $t$ without any algebra: the factor $c(t)$ is the squared slope of a target in the predicted noise, which `x0_eps` and `target` give at a fixed $\mathbf{x}_t$, and $d\lambda/dt$ comes by forward-mode differentiation, as in `rates`.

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

The velocity weighting is $e^{-\lambda/2}$ to every printed digit, and the $\mathbf{v}$ weighting is the same curve times $0.64$ from $\lambda = -8$ to $4$. The constant, $0.642$ at the noisy end, is $2 \cdot 1.008/\pi$. Our cosine path is that of Nichol & Dhariwal (2021), $\alpha_t \propto \cos\big(\tfrac{\pi}{2}(t + 0.008)/1.008\big)$ with a small offset of $0.008$ and rescaled to start at one, so its angle advances slightly more slowly than that of $\cos\frac{\pi t}{2}$. The offset matters only where the point is nearly clean, and there the ratio falls, to $0.62$ at $\lambda = 6$ and $0.53$ at $\lambda = 8$. Up to a constant and that clean end, then, $\mathbf{v}$-prediction on the cosine path and flow matching on the linear path are the same objective (Gao et al., 2024). The noise loss on the VP path peaks at $\lambda = -0.9$, a little on the noisy side of the point where signal and noise are equal. The velocity and noise models of [Section 17.2](#sec_diffusion-gaussian-paths) differ in their weighting, not in what they learn ([Figure: Diffusion objectives as weightings of the noise error over the log…](#fig_diffusion-weightings)).

![Diffusion objectives as weightings of the noise error over the log signal-to-noise ratio $\lambda$. (a) $w(\lambda)$ on a logarithmic scale: the bound is flat, the noise loss on the linear-$\beta$ VP path peaks near $\lambda \approx -1$, $\mathbf{v}$-prediction and flow matching share the curve $e^{-\lambda/2}$, and EDM's weighting (with the paper's $\sigma_{\mathrm{data}} = 0.5$) is a bump. (b) The density of $\lambda$ under uniform $t$ on the three paths, and under the logit-normal times of Esser et al. (2024) on the linear path.](img/mdl-diffusion-weightings.svg)

<a id="fig_diffusion-weightings" name="fig_diffusion-weightings"></a>

Which of these weightings are likelihood bounds? Surprisingly, more than one. A weighting that is one below some level $\mu$ and zero above is the bound [Eq. 17.6.11](#eq_diffusion-elbo-continuous) for data noised to log-SNR $\mu$: such data start the path at $\mu$, so only the levels below $\mu$ remain in their bound. A weighting that falls monotonically in $\lambda$ is a positive mixture of such steps. Such an $\mathcal{L}_w$ is therefore the bound for data augmented with Gaussian noise of a random level (Kingma & Gao, 2023). For $w = e^{-\lambda/2}$ the mixing density, $-w'(\mu) = \tfrac12 e^{-\mu/2}$, grows toward low log-SNR, so $\mathbf{v}$-prediction and flow matching are likelihood training of data noised to a random level, mostly a heavy one. They train the coarse structure that survives heavy noise and give the finest detail, which dominates a likelihood, little weight. DDPM's noise loss and EDM's weighting both peak, and they are not bounds of this kind at all.

#### The Time Distribution as Importance Sampling <a id="the-time-distribution-as-importance-sampling" name="the-time-distribution-as-importance-sampling"></a>

Training times enter [Eq. 17.6.12](#eq_diffusion-weighted-loss) only through the product $w(\lambda) = 2c\, p\, |dt/d\lambda|$. In principle the density of training times and the weighting are separate choices: for $\lambda$ drawn from any density $p(\lambda)$ that covers the range,

$$
\mathcal{L}_w = \mathbb{E}_{\lambda \sim p}\Big[\frac{w(\lambda)}{2\, p(\lambda)}\, \mathbb{E}\big\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda) - \boldsymbol\epsilon\big\|^2\Big],
$$

the importance-sampling identity of [Rejection and Importance Sampling](33_chapter_mdl-probability-statistics.md#sec_mdl-bayes-importance), so $p(\lambda)$ changes only the variance of the estimate. The choice still matters. Uniform $t$ on the linear-$\beta$ VP path spends almost half its draws below $\lambda = -3$ (panel (b) of [Figure: Diffusion objectives as weightings of the noise error over the log…](#fig_diffusion-weightings)), where the bound's integrand is small: $\mathbf{x}_t$ there is nearly the noise itself, and predicting the noise from it is easy. Nichol & Dhariwal (2021) moved to the cosine path for this reason. To estimate the bound itself, they also drew its steps by importance (Exercise [The weights of the bound](#ex_design-space-weights-of-the-bound)).

In practice nobody divides by $p(\lambda)$, so a time distribution is a weighting in disguise. A common one is the *logit-normal* of Esser et al. (2024), $t = 1/(1 + e^{-(m + s n)})$ with $n \sim \mathcal{N}(0, 1)$: the center $m$ moves the times along the path, the spread $s$ sets how tightly they cluster, and $m = 0$ concentrates them around $t = \tfrac12$. Used without division at $m = 0$, it multiplies the weighting of the loss by a bump around the middle of the path.

### The Design Space <a id="the-design-space" name="the-design-space"></a>

A diffusion paper fixes a path, a target, a weighting, the training levels, a network and a sampler. Karras et al. (2022) separated these choices and showed that most of them can be made independently, which is what lets us compare them one at a time.

One of these choices, the target, seems to have vanished in the previous part, where every target turned into a weighting of the same noise error. The weighting view says which function a loss is minimized by. It says nothing about how hard that function is for a finite network to output, or how much an error grows when one output is converted into another. Two losses with the same weighting can therefore train different networks (the last part of Exercise [The implied weighting](#ex_design-space-implied-weighting) looks for the difference), and what the network is asked to output still matters.

#### EDM's Table <a id="edm-s-table" name="edm-s-table"></a>

In the columns of Karras et al., who call their own method EDM, three models of [Table: The models of this chapter: the target and path that train the…](#tab_diffusion_models) and EDM itself read as follows:

| method | training: path, levels, weighting | network output | sampler |
|---|---|---|---|
| DDPM | VP, linear $\beta$, $t$ uniform, simple loss | noise | ancestral chain, 1,000 steps |
| NCSN | $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$, geometric ladder of $\sigma$, weight $\sigma^2$ | score | annealed Langevin dynamics |
| flow matching | linear, $t$ uniform | velocity | Euler or an adaptive ODE solver |
| EDM | $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, weight $1/c_{\mathrm{out}}^2$ | preconditioned clean image | Heun on the $\rho = 7$ grid |

NCSN (Song, 2019) ([Scores Across Noise Levels](35_chapter_mdl-dynamics.md#sec_mdl-score-based-generative-modeling)) never scales the data ($\alpha = 1$), the *variance-exploding* view. EDM works in these coordinates on every path, $\bar{\mathbf{x}} = \mathbf{x}/\alpha$ with noise level $\bar\sigma = \sigma/\alpha$, as `ode_sample` does.

EDM's new column is this parameterization: what the network outputs, and how its input and output are scaled. Two considerations decide it. The first is scale. The network $F$ shares its weights across noise levels, so it should see inputs and produce outputs of unit variance at every level. For data of zero mean and standard deviation $\sigma_{\mathrm{data}}$, the denoiser is

$$
\begin{aligned}
D(\bar{\mathbf{x}}; \bar\sigma) &= c_{\mathrm{skip}}\, \bar{\mathbf{x}} + c_{\mathrm{out}}\, F(c_{\mathrm{in}}\, \bar{\mathbf{x}};\, \bar\sigma), \\
c_{\mathrm{in}} &= \frac{1}{\sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}}, \quad
c_{\mathrm{skip}} = \frac{\sigma_{\mathrm{data}}^2}{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}, \\
c_{\mathrm{out}} &= \frac{\bar\sigma\, \sigma_{\mathrm{data}}}{\sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}},
\end{aligned}
$$

<p align="right">(17.6.13)</p>

<a id="eq_diffusion-edm-precond" name="eq_diffusion-edm-precond"></a>

and trains it on $\|D - \mathbf{x}_0\|^2$ with weight $1/c_{\mathrm{out}}^2$, which gives $F$ a unit-variance target too (Exercise [EDM's preconditioning](#ex_design-space-edm-preconditioning) derives the coefficients). At low noise the denoiser passes its input through ($c_{\mathrm{skip}} \to 1$, $c_{\mathrm{out}} \to 0$) and $F$ only corrects it; at high noise the output is $F$'s guess scaled to the data ($c_{\mathrm{skip}} \to 0$, $c_{\mathrm{out}} \to \sigma_{\mathrm{data}}$). For data that are not centered the derivation goes through with the root mean square in place of $\sigma_{\mathrm{data}}$, since every variance in it is then a second moment about zero. Karras et al. use $\sigma_{\mathrm{data}} = 0.5$ for their natural images; we measure the value on our own data below.

The scale argument also shows what goes wrong with a bare noise predictor. It turns its output into a clean image by dividing by the signal coefficient, $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$, and on the VP path $\alpha_1 \approx 0.007$, so near pure noise the division magnifies the noise error about 150-fold. The noise loss, nearly satisfied there by copying the input, has no reason to push its error below the one part in 150 that the division needs. EDM never divides by a small number.

The second consideration is what a finite network can represent. An image lies near a set of much lower dimension than its pixel count, while the noise fills every dimension. At high noise, where the network must produce a whole image from little signal, the clean image is the easier output, and there $c_{\mathrm{skip}} \to 0$ and $F$ predicts a scaled clean image; at low noise $F$ predicts a multiple of the noise, a small correction to its input. Li & He (2026) take this argument to its limit: transformers on large pixel patches fail at predicting the noise or the velocity and work at predicting the clean image.

`EDM` wraps a network $F(\mathbf{x}, t)$ in this preconditioning in the coordinates of a path ($c_{\mathrm{in}} \bar{\mathbf{x}} = \mathbf{x}/n$ with $n^2 = \sigma^2 + \alpha^2 \sigma_{\mathrm{data}}^2$, finite even at $\alpha = 0$) and predicts the clean image; `edm_loss` draws the log-normal levels and applies the weight. Karras et al. also feed the network the noise level as $\tfrac14 \log \bar\sigma$. Our `EDM` passes the path's time $t$, like every other model of this chapter, so that the comparisons below change only the output.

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

The same view explains why a schedule depends on the resolution. At $56 \times 56$ with the same per-pixel noise, averaging each $2 \times 2$ block recovers the $28 \times 28$ image while the four noise values average to variance $\sigma^2/4$: for the coarse structure the signal-to-noise ratio has grown fourfold, and a schedule tuned at one resolution is too easy at a higher one. Hoogeboom et al. (2023) shift $\lambda_t$ down by the logarithm of the ratio of pixel counts (Exercise [Resolution and the schedule](#ex_design-space-resolution-schedule), [Figure: Noise schedules on the log-SNR clock: $\lambda_t$ against $t$ for the…](#fig_diffusion-schedules)).

![Noise schedules on the log-SNR clock: $\lambda_t$ against $t$ for the linear-$\beta$ VP, cosine and linear paths, and the cosine path shifted for four times the side length ($\lambda_t - \log 16$). The VP path ends at $\lambda \approx -10$, the others at $-\infty$. The band marks the log-SNR at which noise hides the image above 6 cycles per image on Fashion-MNIST.](img/mdl-diffusion-schedules.svg)

<a id="fig_diffusion-schedules" name="fig_diffusion-schedules"></a>

Block averaging also magnifies whatever signal the end of a schedule leaves behind. Our VP path ends at $\lambda \approx -10$, where the mean of all 784 pixels has a signal-to-noise ratio of at most $784\, e^{-10} \approx 0.04$, far too little to read. Stable Diffusion's schedule stopped at a log-SNR of about $-5$ on latents of $64 \times 64$ values per channel, where the mean of a channel reaches $4096\, e^{-5} \approx 28$. The model learned to rely on the brightness that survived, and since its sampler starts from noise of mean zero, it could not generate very bright or very dark images (Lin et al., 2024).

#### One-Factor Comparisons <a id="one-factor-comparisons" name="one-factor-comparisons"></a>

We can now test the choices on images, one at a time. The base is the recipe of [Section 17.4](#sec_diffusion-images), the velocity on the linear path with $t$ uniform, and each other row changes one thing:

| row | what changes against the base |
|---|---|
| `t logit-normal` | logit-normal times with $m = 0$, $s = 1$, the choice of Esser et al. (2024) |
| `t logit-normal, m = -0.5` | the same, centered at $t \approx 0.38$, nearer the data |
| `cosine path, v` | $\mathbf{v}$ on the cosine path, by the weightings table the base's objective |
| `t at EDM's levels` | EDM's log-normal noise levels, a control for the next row |
| `EDM, clean image` | EDM's preconditioned clean image, with its levels and weight |

Each model is an unconditional 64-channel `d2l.UNet`, trained for 5,000 updates, a third of the budget of [Section 17.4](#sec_diffusion-images), from two seeds; the base, the control and EDM, whose comparison is the hardest to read, get four. All are sampled from the same 5,000 noise images by Heun's method and scored by the Fréchet distance (FD) against 5,000 test images. The sampler raises a question of fairness. EDM's own paper samples on its $\rho = 7$ grid, but for a model trained with uniform times [Section 17.5](#sec_diffusion-samplers) found that grid no better than the linear one at this budget. It may still suit a model trained at EDM's levels, which the control row lets us check. A comparison on one grid could thus favor one recipe, so every model is sampled on both, EDM's grid (49 evaluations) and the linear grid (48). The cell first measures the pixels, for EDM's $\sigma_{\mathrm{data}}$, and the floor of [A Reference Value for the Fréchet Distance](#subsec_diffusion-fd-reference), the FD between two sets of real images.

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

At 5,000 updates (one-quarter the 20,000-step budget we will use for latent diffusion in [Section 17.7](#sec_diffusion-latent)), this table measures sample quality early in training across multiple seeds on two sampling grids:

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

1. **Choose a well-conditioned target on a path that reaches pure noise ($\alpha_1 = 0$):** Velocity prediction on the linear path, $\mathbf{v}$-prediction on the cosine path, and EDM preconditioning remain well scaled at both ends of $[0, 1]$, whereas bare noise prediction divides by $\alpha_t \to 0$ when reconstructing $\hat{\mathbf{x}}_0$ at high noise.
2. **Place training levels where spatial structure forms:** For $28 \times 28$ images, uniform $t$ or a logit-normal shifted toward low noise ($m < 0$) outperforms a $t = 0.5$-centered logit-normal; as image resolution increases by a factor $r$, shift log-SNR downward by $\log r^2$ ([Noise Levels and Image Scales](#subsec_diffusion-design-space-scales)).
3. **Choose the loss weighting for the samples, not for the bound:** The weighting $w(\lambda) \equiv 1$ trains the likelihood bound and spends much of its effort on low-noise fine detail. Weightings that discount high log-SNR, such as $w(\lambda) = e^{-\lambda/2}$ (flow matching and $\mathbf{v}$-prediction), are the ones that have given good image samples in practice (Kingma & Gao, 2023). On our mixture the bound weighting did not even give the small network its best flow likelihood.

The chapter's default, velocity regression on the linear path with uniform $t$ integrated on the linear grid, satisfies these criteria without extra hyperparameters. In [Section 17.7](#sec_diffusion-latent) we examine how to avoid spending network evaluations on high-frequency pixel detail by moving diffusion into a learned latent space.

### Summary <a id="summary-6" name="summary-6"></a>

Reversing the forward noising chain defines a latent-variable model whose negative log-likelihood is bounded by the ELBO, a sum of noise-prediction errors weighted by half the per-step log-SNR drop $\tfrac12(\lambda_{k-1} - \lambda_k)$, with continuous-time limit $\frac12 \int \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\, d\lambda$. More generally, every standard diffusion and flow-matching objective can be written in log-SNR coordinates as $\mathcal{L}_w = \frac12 \int w(\lambda)\, \mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\, d\lambda$, where monotonically decreasing weightings $w(\lambda)$ correspond to likelihood bounds on noise-augmented data; in particular, flow matching on the linear path and $\mathbf{v}$-prediction on the cosine path share $w(\lambda) \propto e^{-\lambda/2}$. On the three-mode mixture, a trained network matches the exact oracle's negative log-likelihood within $0.005$ nats under both the continuous ELBO and the probability-flow ODE change-of-variables formula, while under constrained capacity $w(\lambda) \equiv 1$ yields a tighter ELBO whereas unweighted noise regression yields better flow likelihoods and fewer stray samples. Finally, EDM preconditioning scales network inputs, skip connections, and targets to unit variance across noise levels, and because white noise acts as a low-pass filter on natural images, increasing image resolution by a factor $r$ requires shifting the log-SNR schedule downward by $2 \log r$.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_design-space-weights-of-the-bound" name="ex_design-space-weights-of-the-bound"></a>[code] **The weights of the bound.** ● Let $\omega_k$ be the weight in [Eq. 17.6.10](#eq_diffusion-lt-eps).
    1. Compute $\omega_k$ for $\nu_k = \beta_k$ and for $\nu_k = \tilde\beta_k$ at every step $k = 2, \ldots, 1000$ of the VP chain and plot both on a logarithmic axis. What fraction of $\sum_k \omega_k$ lies on the steps $k \le 20$ for each choice? What fraction does the simple loss put there?
    1. Evaluate the chain's bound [Eq. 17.6.4](#eq_diffusion-elbo-terms) on the mixture with the exact noise predictor, $\nu_k = \tilde\beta_k$, and the reconstruction term of the text at the noise level of step 1. Compare it with the true negative log-likelihood and with the continuous bound of the text. By the two-step example of the text, which steps would you expect to contribute most of the excess, and why?
    1. A minibatch estimate of the chain's bound draws $k$ uniformly. Nichol & Dhariwal (2021) instead draw $k$ with probability $p_k$ proportional to the root mean square of the per-sample value of $L_{k-1}$ and divide the drawn term by $p_k$. Why does this reduce the variance of the estimate? Which steps would such a sampler draw most often on the mixture?
1. <a id="ex_design-space-implied-weighting" name="ex_design-space-implied-weighting"></a>**The implied weighting.** Use [Eq. 17.6.12](#eq_diffusion-weighted-loss).
    1. Show that the velocity loss on the linear path with $t$ uniform has $w(\lambda) \propto e^{-\lambda/2}$, and that the $\mathbf{v}$-loss on the cosine path $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$ has the same weighting.
    1. Show that the noise loss on the cosine path with $t$ uniform has $w(\lambda) \propto \operatorname{sech}(\lambda/2)$, and compute $w$ for the noise loss and the $\mathbf{v}$-loss on the linear-$\beta$ VP path `vp`.
    1. Which of these weightings are monotone in $\lambda$? Which noise levels does the noise loss on the VP path downweight relative to the $\mathbf{v}$-loss on the same path, and by what factor at its last step?
    1. (Code.) By the first part, the $\mathbf{v}$-loss on the cosine path and the velocity loss on the linear path are one objective, yet the comparison of the text trains two different networks with them. Evaluate the two first-seed models of the comparison at single noise levels, as the last cell of the comparison does, after converting both outputs to noise predictions at the same $\lambda$ with `make_pred`. At which levels do they differ? The two paths feed the network the same point at different scales: which scale does each path's input have at $t = 1/2$, and how could the difference explain what you see?
1. <a id="ex_design-space-hutchinson" name="ex_design-space-hutchinson"></a>[code] **Likelihoods in many dimensions.** ● In $d$ dimensions the exact divergence in `pf_nll` takes $d$ forward-mode derivatives per evaluation. Replace it by the Hutchinson trace estimate $\mathbf{r}^\top (\partial \mathbf{u}/\partial \mathbf{x})\, \mathbf{r}$ of [Section 38.3](35_chapter_mdl-dynamics.md#sec_mdl-neural-odes-cnf) with one Rademacher vector $\mathbf{r}$ per step, which takes one derivative (Grathwohl et al., 2018).
    1. Show that the resulting estimate of $\log p$ is unbiased. The variance of one probe is derived in the first part of Exercise [Variance of the Hutchinson estimator](35_chapter_mdl-dynamics.md#ex_mdl-odes-solvers-hutchinson-variance) of [Section 38.3](35_chapter_mdl-dynamics.md#sec_mdl-neural-odes-cnf); measure the standard deviation of the estimate per point on the mixture, and compare it with the gap of a few thousandths of a nat between the trained network and the exact field. How many probes per step, or how many points, does resolving that gap take?
    1. Apply the estimate to the base model of the comparison (the velocity on the linear path) on 100 test images, after adding uniform noise of the width of one gray level, $2/255$, to each pixel. Report the result in bits per dimension, $\big(-\log p(\mathbf{x})/d + \log 127.5\big)/\log 2$, which counts the bits per pixel of the 8-bit image. A density that is uniform over the 256 gray levels scores exactly 8 bits; a working model scores far less, a few bits or fewer, and a value near or above 8 usually means a missing $\log 127.5$ or a sign error. What would 15,000 updates change?
1. <a id="ex_design-space-resolution-schedule" name="ex_design-space-resolution-schedule"></a>**Resolution and the schedule.** Write $\mathrm{SNR}_t = \alpha_t^2/\sigma_t^2$ for data with unit variance per pixel.
    1. Show that multiplying the data by a constant $\kappa$ multiplies the ratio of signal to noise variance in $\mathbf{x}_t$ by $\kappa^2$ at every $t$.
    1. Upsample each image to $28 r \times 28 r$ pixels by repeating every pixel in an $r \times r$ block, and noise the large image with the same schedule. Show that averaging the noisy image over the blocks gives the original image at the ratio $r^2\, \mathrm{SNR}_t$.
    1. For $r = 32$, an $896 \times 896$ image, compute $r^2\, \mathrm{SNR}_1$ for `vp`, and find the time of the $28 \times 28$ path with the same ratio. What does the result imply for an $896 \times 896$ model trained with this schedule, whose sampler starts from pure noise?
    1. Which shift of $\lambda_t$ lets the averaged large image pass through the same ratios as the $28 \times 28$ model? Compare it with the shift of Hoogeboom et al. (2023).
    1. (Code.) Upsample Fashion-MNIST to $56 \times 56$ by repeating pixels, and train the base recipe of the comparison on it twice, once on the linear path and once with $\lambda_t$ shifted by $-\log 4$, from two seeds each. Does the shift help by more than the seed spread, as the fourth part leads you to expect?
1. <a id="ex_design-space-forward-posterior" name="ex_design-space-forward-posterior"></a>**The forward posterior.** Derive [Eq. 17.6.5](#eq_diffusion-posterior).
    1. Write

       $$q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \propto q(\mathbf{x}_k \mid \mathbf{x}_{k-1})\, q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$$

       as a product of two Gaussians in $\mathbf{x}_{k-1}$, add their precisions, and combine their means in proportion to precision.
    1. Show that $\tilde\beta_k \le \beta_k$, with equality only if $\sigma_{k-1}^2 = 1$. Where in the chain is $\tilde\beta_k$ much smaller than $\beta_k$?
    1. In the two-step example of the text, let the data be $\mathcal{N}(0, a^2)$. Show that the variance $\nu_2$ that minimizes the bound is $\mathrm{Var}(x_1 \mid x_2)$, and that it equals $\tilde\beta_2$ as $a \to 0$ and $\beta_2$ at $a = 1$, the two choices of Ho (2020).
1. <a id="ex_design-space-edm-preconditioning" name="ex_design-space-edm-preconditioning"></a>**EDM's preconditioning.** ● Let $\mathbf{x}_0$ have zero mean and per-coordinate variance $\sigma_{\mathrm{data}}^2$, independent of the noise.
    1. Choose $c_{\mathrm{in}}$ so that the input $c_{\mathrm{in}}(\mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon)$ of $F$ has unit variance. Writing the training target of $F$ as $(\mathbf{x}_0 - c_{\mathrm{skip}}\, \bar{\mathbf{x}})/c_{\mathrm{out}}$, choose $c_{\mathrm{skip}}$ to minimize its variance, and then $c_{\mathrm{out}}$ to make that variance one. Check the result against [Eq. 17.6.13](#eq_diffusion-edm-precond). Repeat with second moments in place of variances for data whose mean is not zero, and show that $\sigma_{\mathrm{data}}$ becomes the root mean square.
    1. Show that the loss $\|D - \mathbf{x}_0\|^2 / c_{\mathrm{out}}^2$ is $\|F - \textrm{target}\|^2$, and that, written as a noise loss, it is the noise error times $(e^{-\lambda} + \sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2$.
    1. With $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, show that EDM's weighting is $w(\lambda) \propto \mathcal{N}(\lambda; 2.4, 2.4^2)\, (e^{-\lambda} + \sigma_{\mathrm{data}}^2)$. Where is its peak? Kingma & Gao (2023) make it monotone by holding it at its peak value for all $\lambda$ below the peak. By the theorem of the text, what does the change make of EDM's objective?

[Discussions](https://d2l.discourse.group/t/36891)

## Latent Diffusion and Transformers <a id="sec_diffusion-latent" name="sec_diffusion-latent"></a>

Running a diffusion model directly in pixel space evaluates the denoising network across every pixel at every sampling step. While $28 \times 28$ grayscale images contain only $784$ values, a $512 \times 512$ RGB photograph contains $786{,}432$, and as [Noise Levels and Image Scales](#subsec_diffusion-design-space-scales) showed, most of these high-frequency dimensions carry imperceptible fine texture. *Latent diffusion* (Rombach et al., 2022) separates perceptual compression from semantic generation: a variational autoencoder first compresses each image into a lower-dimensional spatial grid of *latents*, and the diffusion model trains and samples in this latent space at a fraction of the per-step FLOPs, running the decoder only once per generated sample.

A second architectural shift replaces the convolutional U-Net with a *diffusion transformer* (DiT) (Peebles & Xie, 2023) that processes the image or latent grid as a sequence of patch tokens modulated by adaptive layer normalization (`adaLN-Zero`). In this section we train a KL-regularized convolutional autoencoder on Fashion-MNIST, run velocity flow matching on its $7 \times 7 \times 4$ latents, diagnose the trade-off between decoder distortion and latent modelability (Dieleman, 2025), and compare U-Net and DiT backbones across compute scales.

<a id="latent-diffusion-latent-diffusion-and-transformers" name="latent-diffusion-latent-diffusion-and-transformers"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="latent-diffusion-latent-diffusion-and-transformers-1" name="latent-diffusion-latent-diffusion-and-transformers-1"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

### Perceptual Compression <a id="perceptual-compression" name="perceptual-compression"></a>

#### The Cost of Pixels <a id="the-cost-of-pixels" name="the-cost-of-pixels"></a>

Every sampling step evaluates the network on the whole image. A convolution
applies its kernel at every pixel, so the cost of a U-Net grows with the
number of pixels; attention compares every position with every other, so
its cost grows with their square. A $512 \times 512$ color image holds
$512 \cdot 512 \cdot 3 = 786{,}432$ numbers, and a sampler of fifty steps
touches each of them fifty times. Most of these numbers describe detail.
Write an image in a Fourier basis: the number of frequencies up to $k$
cycles per image grows like $k^2$, so most coordinates belong to fine
frequencies, and in [Noise Levels and Image Scales](#subsec_diffusion-design-space-scales) the
power of Fashion-MNIST images fell by three orders of magnitude from one to
fourteen cycles per image. The many fine coordinates carry little of the
image's power.

Rate–distortion theory gives us the vocabulary for what to throw away: for
each level of distortion, the rate–distortion function is the fewest bits
per image that a code needs ([Rate–Distortion](34_chapter_mdl-information-theory.md#subsec_mdl-rate-distortion)). Which
bits a viewer misses is a question about people, not about squared error,
and Rombach et al. (2022) answered it by observation: a
likelihood model of natural images spends most of its bits at the
low-distortion end of the curve, on details nobody perceives. They leave
this *perceptual compression* to an autoencoder, and the *semantic
compression*, the modeling of what the image shows, to the diffusion model.
The autoencoder of Stable Diffusion maps a $512 \times 512 \times 3$ image
to a $64 \times 64 \times 4$ latent, 48 times fewer numbers. Every diffusion
step works on the latent, and the decoder runs once per sample.

What makes a good latent? It must keep enough for the decoder to restore
the image and be easy for the diffusion model to learn, and the two pull
apart: a latent that stored every pixel would reconstruct perfectly and
be as hard to model as the pixels. Dieleman (2025) names the three
quantities of this trade. The *rate* is how many numbers the latent has, the
*distortion* is how much the decoder loses, and the *modelability* is how
well a generative model of the latents does. Our autoencoder maps 784
numbers to a $7 \times 7$ grid with four channels, a rate of 196 numbers
([Figure: Latent diffusion](#fig_diffusion-latent-pipeline)).

![Latent diffusion. The encoder maps an image to a smaller latent, the diffusion model trains and samples on latents, and the decoder maps a sampled latent back to an image. Top: our autoencoder, from $28 \times 28 \times 1$ (784 numbers) to $7 \times 7 \times 4$ (196). Bottom: Stable Diffusion's, from $512 \times 512 \times 3$ (786,432) to $64 \times 64 \times 4$ (16,384).](img/mdl-diffusion-latent-pipeline.svg)

<a id="fig_diffusion-latent-pipeline" name="fig_diffusion-latent-pipeline"></a>

#### The Autoencoder <a id="the-autoencoder" name="the-autoencoder"></a>

Modelability is the least obvious of the three, so let us say what a
diffusion model needs from a latent. It needs a known scale, against which
the noise of the Gaussian path is calibrated; no isolated outliers; and
nearby latents that decode to similar images, so that a slightly wrong
latent still gives a plausible image. An autoencoder trained only to
reconstruct guarantees none of this. Nothing stops it from storing its codes
at a scale of a thousand, or from decoding two neighboring codes to a shoe
and a shirt.

The variational autoencoder (Kingma & Welling, 2014) offers a remedy for
all three. The encoder outputs a mean $\boldsymbol\mu$ and a standard
deviation $\mathbf{s}$ for each of the 196 latent numbers, the latent is
drawn as $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$
with standard normal $\boldsymbol\xi$, and the decoder maps $\mathbf{z}$ to
a reconstruction $\hat{\mathbf{x}}$. The loss adds to the reconstruction
error a term that pulls each latent number toward a standard normal:

$$\mathcal{L}(\mathbf{x}) = \frac{1}{784}\,\|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \frac{\beta}{196} \sum_{j=1}^{196} \tfrac{1}{2}\left(\mu_j^2 + s_j^2 - 1 - \log s_j^2\right).$$

The sum is the Kullback–Leibler divergence
$D_{\mathrm{KL}}\big(\mathcal{N}(\boldsymbol\mu, \mathrm{diag}(\mathbf{s}^2))
\,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big)$, the term of the evidence
lower bound ([Section 36.7](33_chapter_mdl-probability-statistics.md#sec_mdl-latent-em-elbo)), and $\beta$ is its weight
(not the schedule's $\beta_k$). Read against the three needs, the loss does
two things. Pulling each $\mu_j$ toward zero and each $s_j$ toward one fixes
the scale and punishes outliers. Drawing $\mathbf{z}$ with noise of size
$\mathbf{s}$ during training shows the decoder codes that wander by about
$\mathbf{s}$, so it learns to decode them alike, which is the third need.

How much of this happens depends on $\beta$. With $\beta = 10^{-4}$, our
choice, the reconstruction stays in charge. At this weight the KL term fixes
the scale and keeps the encoder's noise from collapsing to zero, but it is
far too weak to make neighboring latents decode alike. Whether that matters
is not obvious, and we shall measure it below.

The autoencoders of large systems add more. They have usually trained with
a critic that scores image patches and with a perceptual loss, because
squared error averages plausible textures into a blur
([Section 16.7](22_chapter_generative-adversarial-networks.md#sec_gan_beyond)); a recent large autoencoder, ViTok-v2, dropped
the critic for a fixed perceptual loss when it scaled up
(Hansen-Estruch et al., 2026). Ours needs neither, since
it keeps a quarter of the numbers of a small grayscale image on a black
background, while Stable Diffusion's keeps a forty-eighth of a photograph.
Other autoencoders quantize the latent into discrete tokens
(Esser et al., 2021; Chang et al., 2022), which gives a
bounded code with no scale to calibrate and the kind of input that masked
diffusion ([Section 17.9](#sec_diffusion-discrete)) works on.

Our autoencoder stacks the residual blocks of the U-Net, without an
embedding, at widths 64 and 128; its encoder halves the resolution twice to
a $7 \times 7$ grid with a mean and a log variance per latent channel, and
its decoder mirrors it.

<a id="latent-diffusion-the-autoencoder" name="latent-diffusion-the-autoencoder"></a>

```python
class Autoencoder(nn.Module):  #@save
    """Residual convolutional autoencoder from 28x28x1 images to a 7x7
    Gaussian latent and back; returns the reconstruction and the KL term."""
    def __init__(self, latent_channels=4, ch=64, num_blocks=2):
        super().__init__()
        blocks = lambda a, b: [d2l.UNetBlock(a, b)] + [
            d2l.UNetBlock(b, b) for _ in range(num_blocks - 1)]
        down = lambda c: nn.Conv2d(c, c, 3, stride=2, padding=1)
        head = lambda a, b: [nn.GroupNorm(8, a), nn.SiLU(),
                             nn.Conv2d(a, b, 3, padding=1)]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1), *blocks(ch, ch),
            down(ch), *blocks(ch, 2 * ch),                       # 14 x 14
            down(2 * ch), *blocks(2 * ch, 2 * ch),               # 7 x 7
            *head(2 * ch, 2 * latent_channels))  # mean and log variance
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 2 * ch, 3, padding=1),
            *blocks(2 * ch, 2 * ch),
            nn.Upsample(scale_factor=2), *blocks(2 * ch, ch),    # 14 x 14
            nn.Upsample(scale_factor=2), *blocks(ch, ch),        # 28 x 28
            *head(ch, 1))

    def encode(self, x):
        mean, log_var = self.encoder(x).chunk(2, dim=1)
        return mean, log_var.clamp(-30, 20)

    def forward(self, x):
        mean, log_var = self.encode(x)
        z = mean + (0.5 * log_var).exp() * torch.randn_like(mean)
        kl = 0.5 * (mean ** 2 + log_var.exp() - 1 - log_var).mean()
        return self.decoder(z), kl
```

We train it for 20,000 updates with `d2l.train_regression` of
[Section 17.1](#sec_diffusion-denoising), which runs Adam on a loss and returns
the trained model, a moving average of its weights and the losses. The
learning rate decays to zero along a cosine, so the final weights need no
averaging. A word on cost before we start: this section trains two
autoencoders and fourteen diffusion models for 20,000 updates each, and on
one RTX 4090 the whole notebook runs for about an hour and a half, far
longer on a CPU.

<a id="latent-diffusion-the-autoencoder-1" name="latent-diffusion-the-autoencoder-1"></a>

```python
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
dev = X.device

def batch_fn():
    return X[torch.randint(0, len(X), (128,), device=dev)]

def ae_loss(ae, x, beta=1e-4):
    x_hat, kl = ae(x)
    return ((x_hat - x) ** 2).mean() + beta * kl

torch.manual_seed(1)
ae, _, _ = d2l.train_regression(d2l.Autoencoder().to(dev), ae_loss, batch_fn,
                                20_000, cosine=True)
print(f'{d2l.num_params(ae) / 1e6:.2f}M parameters')
```

The first row shows eight test images, the second the decoder's output for
their latent means.

<a id="latent-diffusion-the-autoencoder-2" name="latent-diffusion-the-autoencoder-2"></a>

```python
with torch.no_grad():
    x_hat = ae.decoder(ae.encode(X_test[:8])[0])
d2l.show_gray(torch.cat([X_test[:8], x_hat]), 2, 8);
```

The reconstructions are hard to tell from the originals. To measure them we
use the Fréchet distance (FD) of [Section 17.4](#sec_diffusion-images), the
distance between Gaussians fitted to the features that a small classifier,
`d2l.FeatureCNN`, extracts from two sets of images. Two sets of real images
differ by chance too, so we print the FD between two disjoint sets of 5,000
test images as the *floor*. All FDs in this section use 5,000 images; at
1,000 the floor is about five times higher
([A Reference Value for the Fréchet Distance](#subsec_diffusion-fd-reference)).

<a id="latent-diffusion-the-autoencoder-3" name="latent-diffusion-the-autoencoder-3"></a>

```python
cnn = d2l.fashion_feature_cnn(X, y)
f_ref = d2l.fd_features(cnn, X_test[:5000])

def fd(imgs):
    """FD of images against the first 5,000 test images."""
    return d2l.fid_score(d2l.fd_features(cnn, imgs), f_ref)

print(f'floor, the other 5,000 test images: FD {fd(X_test[5000:]):.2f}')
```

Using `fd`, we now encode and decode the remaining 5,000 test images
`X_test[5000:]` in batches to measure both the per-pixel squared reconstruction
error and the reconstruction Fréchet distance `fd_rec`:

<a id="latent-diffusion-the-autoencoder-4" name="latent-diffusion-the-autoencoder-4"></a>

```python
x_hat = d2l.batched(lambda x: ae.decoder(ae.encode(x)[0]), X_test[5000:])
fd_rec = fd(x_hat)
print(f'reconstructions: squared error {((x_hat - X_test[5000:]) ** 2).mean():.4f}'
      f' per pixel, FD {fd_rec:.2f}')
```

The reconstructions score an FD of 0.6 to 0.8 against the floor of 0.17, at
a squared error of about 0.004 per pixel. This is the autoencoder's
distortion, and it is also the score of a perfect latent model: if the
diffusion model drew latents exactly as the encoder produces them, the
decoder would turn them into reconstructions, up to the encoder's small
noise. Every latent model below is read against this number. It is a
reference rather than a lower bound, for a reason the perturbation test
below will show.

We encode the training set once and print the standard deviation of the
latents, the average of the encoder's $\mathbf{s}$, and the excess kurtosis
of all latent values, which is zero for a normal distribution and large
when a few values lie far out.

<a id="latent-diffusion-the-autoencoder-5" name="latent-diffusion-the-autoencoder-5"></a>

```python
encoded = d2l.batched(lambda x: torch.cat(ae.encode(x), 1), X)
mu, log_var = encoded.chunk(2, dim=1)       # mean and log variance
s = (0.5 * log_var).exp()
z = mu + s * torch.randn_like(mu)
scale = 1 / z.std().item()
kurtosis = (((z - z.mean()) * scale) ** 4).mean() - 3
print(f'latent std {z.std():.2f} (scale factor {scale:.2f}), encoder std '
      f'{s.mean():.3f}, excess kurtosis {kurtosis:.2f}')
```

The latents have a standard deviation slightly below one, so we multiply
them by a factor $c$ of about 1.05, which brings them to the unit variance
of the path's noise, and the excess kurtosis is near zero or negative:
there are no heavy tails. Two of the three needs are met. The encoder's
standard deviation is 0.02 to 0.03, so during training the decoder saw each
code blurred by about 3 percent of the latents' spread, and almost never by
more than a tenth. The third need, that slightly wrong latents decode to
plausible images, is the one this weak KL term does not supply.

### Diffusion in the Latent Space <a id="diffusion-in-the-latent-space" name="diffusion-in-the-latent-space"></a>

#### The Same Regression on Latents <a id="the-same-regression-on-latents" name="the-same-regression-on-latents"></a>

With the autoencoder fixed, nothing changes but the data, which is the
attraction of the scheme: everything the earlier sections built carries
over. Each batch draws the latents of 128 training images, $\mathbf{z}_0 =
c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi)$, fresh from the
encoder's distribution as Rombach et al. (2022) do. We
train on the linear path of [Section 17.2](#sec_diffusion-gaussian-paths): we form
$\mathbf{z}_t = (1 - t)\,\mathbf{z}_0 + t\,\boldsymbol\epsilon$ and regress
the network's output onto the velocity $\boldsymbol\epsilon - \mathbf{z}_0$.

The scale factor matters because the path mixes the data with noise of unit
variance. Latents with a standard deviation of five would shift the
log-SNR at every time by $\log 25$ (Exercise
[The scale of the latents](#ex_latent-scale-factor)), and Stable Diffusion multiplies its
latents by 0.18215 for this reason. The network is the U-Net of
[Section 17.4](#sec_diffusion-images) with four input and output channels, and one
`loss_fn` serves images and latents.

<a id="latent-diffusion-the-same-regression-on-latents-1" name="latent-diffusion-the-same-regression-on-latents-1"></a>

```python
path = d2l.GaussianPath.linear()
loss_fn = d2l.regression_loss(path, 'velocity')  # for images or latents

def latent_batch_fn():
    i = torch.randint(0, len(mu), (128,), device=dev)
    return (mu[i] + s[i] * torch.randn_like(mu[i])) * scale

torch.manual_seed(3)
_, unet_latent, _ = d2l.train_regression(
    d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
    latent_batch_fn, 20_000)
```

As a reference we train the same U-Net on pixels. Both runs take 20,000
updates, twice the budget of [Section 17.5](#sec_diffusion-samplers), because the
transformers below need longer runs and this pixel model is their reference
too.

<a id="latent-diffusion-the-same-regression-on-latents-2" name="latent-diffusion-the-same-regression-on-latents-2"></a>

```python
torch.manual_seed(4)
_, unet_pixel, _ = d2l.train_regression(d2l.UNet(ch=64).to(dev), loss_fn,
                                        batch_fn, 20_000)
```

`sample` draws 5,000 samples from fixed noise with 50 Euler steps of
`d2l.ode_sample` ([Section 17.3](#sec_diffusion-integration)), and `decode`
undoes the scale factor and decodes latents. The first row below holds
samples of the pixel model, the second decoded samples of the latent model.

<a id="latent-diffusion-the-same-regression-on-latents-3" name="latent-diffusion-the-same-regression-on-latents-3"></a>

```python
def sample(net, shape, n=5000):
    """n samples by 50 Euler steps from fixed noise, 1,000 at a time."""
    gen = torch.Generator(dev).manual_seed(0)
    noise = torch.randn(n, *shape, device=dev, generator=gen)
    pred = d2l.make_pred(net, path, 'velocity')
    return d2l.batched(lambda x: d2l.ode_sample(pred, x, path.sigma_bars(50)),
                       noise)

def decode(z):
    return d2l.batched(lambda z_k: ae.decoder(z_k / scale), z)

latent_shape, image_shape = (4, 7, 7), (1, 28, 28)
x_pixel = sample(unet_pixel, image_shape)
x_latent = decode(sample(unet_latent, latent_shape))
fd_pixel, fd_latent = fd(x_pixel), fd(x_latent)
print(f'FD: pixel U-Net {fd_pixel:.2f}, latent U-Net {fd_latent:.2f}')
d2l.show_gray(torch.cat([x_pixel[:8], x_latent[:8]]), 2, 8);
```

Both rows show recognizable garments. The latent model scores an FD of
about 2 (2.0 to 2.2), the pixel model about 1.5. Both are unconditional, as
are all models of this section, so neither can be compared with the
class-conditional 0.8 of [Section 17.4](#sec_diffusion-images).

What did the latent model save? `train_step_gflops` counts the
floating-point operations of one training step, forward and backward on 128
inputs, in billions (GFLOP).

<a id="latent-diffusion-the-same-regression-on-latents-5" name="latent-diffusion-the-same-regression-on-latents-5"></a>

```python
def train_step_gflops(net, loss_fn, shape, batch_size=128):  #@save
    """GFLOP of one training step, forward and backward, on a batch of zeros
    of the given shape."""
    # A local import, so that d2l needs nothing beyond its header's imports
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.zeros(batch_size, *shape, device=next(net.parameters()).device)
    with FlopCounterMode(display=False) as counter:
        loss_fn(net, x).backward()
    return counter.get_total_flops() / 1e9
```

Evaluating `train_step_gflops` on the four-channel latent U-Net
(`latent_shape`) and the single-channel pixel U-Net (`image_shape`) compares
their per-step arithmetic cost directly:

<a id="latent-diffusion-the-same-regression-on-latents-4" name="latent-diffusion-the-same-regression-on-latents-4"></a>

```python
gflops_latent = d2l.train_step_gflops(
    d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
    latent_shape)
gflops_pixel = d2l.train_step_gflops(d2l.UNet(ch=64).to(dev), loss_fn,
                                     image_shape)
print(f'GFLOP per training step: latent U-Net {gflops_latent:.0f}, '
      f'pixel U-Net {gflops_pixel:.0f}')
```

The latent U-Net needs about a dozen GFLOP per step, the pixel U-Net about
200. Every evaluation of the latent network, in training and at each
sampling step, costs less than a tenth of the arithmetic.

#### Decoder Tolerance and Model Error <a id="decoder-tolerance-and-model-error" name="decoder-tolerance-and-model-error"></a>

So the latent model is far cheaper and somewhat worse: its FD is about 1.4
times the pixel model's and about three times that of the reconstructions.
In Dieleman's terms, a rate of 196 numbers came with a distortion of 0.6 to
0.8, and the distance from there up to the samples measures modelability.
Where does that gap come from? Two causes suggest themselves. The latent
model may draw latents unlike the encoder's, which is its own error. Or it
may draw latents that are only slightly off, which a decoder trained on
codes moved by about 3 percent of the spread may turn into poor images. The
weak KL term makes the second cause plausible.

To tell the two apart, we build a decoder that tolerates wrong codes, check
that it does, and then train latent models on its latents. If intolerance
causes the gap, their samples should move toward the reconstructions. The
candidate is a second autoencoder, trained with ten times the KL weight.
The check decodes latents that are wrong on purpose: the latent means of
the other 5,000 test images plus Gaussian noise of $\sigma$ times the
latents' standard deviation. Let us predict the outcome first: the second
encoder should blur its codes more, so its decoder should tolerate larger
errors and reconstruct worse.

<a id="latent-diffusion-reading-the-result-1" name="latent-diffusion-reading-the-result-1"></a>

```python
torch.manual_seed(9)
ae_10, _, _ = d2l.train_regression(
    d2l.Autoencoder().to(dev), lambda ae, x: ae_loss(ae, x, beta=1e-3),
    batch_fn, 20_000, cosine=True)
```

`perturbed_decodes` prints the encoder's standard deviation in units of the
latents' standard deviation, the reconstruction error and FD, and for each
$\sigma$ the mean squared change of the decoded image and its FD.

<a id="latent-diffusion-reading-the-result-2" name="latent-diffusion-reading-the-result-2"></a>

```python
def perturbed_decodes(ae, x, sigmas=(0.1, 0.3, 0.5)):
    """Decode the latent means of x, and the means plus Gaussian noise of
    sigma times their standard deviation."""
    mu, log_var = d2l.batched(lambda x: torch.cat(ae.encode(x), 1),
                              x).chunk(2, dim=1)
    x_rec = d2l.batched(ae.decoder, mu)
    print(f'  encoder std {(0.5 * log_var).exp().mean() / mu.std():.3f}, '
          f'reconstructions: error {((x_rec - x) ** 2).mean():.4f}, '
          f'FD {fd(x_rec):.2f}')
    gen = torch.Generator(dev).manual_seed(0)
    eps = torch.randn(mu.shape, device=dev, generator=gen)
    for sigma in sigmas:
        x_noisy = d2l.batched(ae.decoder, mu + sigma * mu.std() * eps)
        print(f'  sigma {sigma}: change {((x_noisy - x_rec) ** 2).mean():.4f} '
              f'per pixel, FD {fd(x_noisy):.2f}')

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    print(f'beta {beta:g}')
    perturbed_decodes(model, X_test[5000:])
```

Both predictions hold. The tenfold weight makes the encoder blur each code
by about a fifth of the latents' spread, seven times as much as before, and
its reconstructions score about 0.3 worse. At half the spread the weak
decoder's FD jumps above 3, while the tolerant one stays near 1.3. Yet the
decoded images change by about as much in both, 0.053 to 0.055 per pixel
against 0.061 to 0.062. The stronger KL term has not taught the decoder to
ignore a wrong code. It has taught it to decode a wrong code into a
different but plausible garment, which is what a Fréchet distance rewards.

The printout holds a small surprise as well. For both autoencoders a little
noise lowers the FD below that of the reconstructions (at $\sigma = 0.1$ for
both, and further at $\sigma = 0.3$ for the tolerant one), although the
decoded images move away from the originals. A likely reason is that
decoding the mean of each code gives an image that is slightly too smooth,
an average over the codes the decoder saw in training, and that a little
noise restores some of the variety of real images; no cell here tests this.
Either way the printed numbers settle the point that matters: the
reconstruction FD is a reference, not a bound that no latent model can
pass.

Does the more tolerant decoder give better samples? `latent_unet_fd` runs
the recipe above on the latents of a given autoencoder, a latent U-Net
trained for 20,000 updates and sampled with 50 Euler steps, and returns the
FD of the decoded samples. We train two per autoencoder, from two seeds.

<a id="latent-diffusion-reading-the-result-3" name="latent-diffusion-reading-the-result-3"></a>

```python
def latent_unet_fd(ae, seed):
    """FD of a latent U-Net trained on the latents of ae as above."""
    mu, log_var = d2l.batched(lambda x: torch.cat(ae.encode(x), 1),
                              X).chunk(2, dim=1)
    s = (0.5 * log_var).exp()
    c = 1 / (mu + s * torch.randn_like(mu)).std()   # the scale factor

    def latent_batch():
        i = torch.randint(0, len(mu), (128,), device=dev)
        return (mu[i] + s[i] * torch.randn_like(mu[i])) * c

    torch.manual_seed(seed)
    _, net, _ = d2l.train_regression(
        d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
        latent_batch, 20_000)
    z = sample(net, latent_shape)
    return fd(d2l.batched(lambda z_k: ae.decoder(z_k / c), z))

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    fds = [latent_unet_fd(model, seed) for seed in (10, 11)]
    print(f'beta {beta:g}: latent U-Net FD {fds[0]:.2f} and {fds[1]:.2f}')
```

It does not. Every latent U-Net on the tenfold weight scores worse than
every one on the weak weight, by about half a point (0.4 to 0.8). That is at
least two and a half times the spread between the two seeds of either, and
the samples of the tenfold autoencoder also sit further above its own
reconstructions. If intolerance were the cause, the tolerant decoder would
have narrowed the gap; in no run did it. The perturbation test adds a second
clue. Noise of half the latents' spread costs the tolerant decoder an FD of
only about 1.3, yet the latent models on its latents score 2.6 to 2.8. So
whatever these models get wrong, it is not a small random error on the
right latents: their errors are larger than that, or of another kind. At
our scale the gap is the latent model's own error.

That does not let the autoencoder off the hook. The same U-Net, trained by
the same recipe, did clearly worse on the latents of one encoder than on
those of the other, so the encoder decides how hard the latent model's job
is. This is Dieleman's modelability, a property of the autoencoder that
only a trained diffusion model can measure. The KL weight is therefore a
real choice, and here the small one is the right one: the stronger KL term
made both the reconstructions and the samples worse. Exercise
[Width and weight of the autoencoder](#ex_latent-bottleneck) pushes the weight further in both directions.

What, then, makes a latent easy to model? Work since 2024 points less to
the KL weight than to what the latent represents. REPA
(Yu et al., 2025) adds a loss that aligns the hidden states of
the diffusion model with the features of a pretrained image encoder such as
DINOv2, and training reaches a given sample quality several times sooner.
Representation autoencoders (Zheng et al., 2026) go further and
drop the KL-regularized encoder altogether: a frozen pretrained encoder
supplies the latent, and only a decoder is trained to invert it. Such a
latent has far more channels than a compressive one, which the reasoning
above would count against it, and yet a diffusion model learns it more
easily. In these latents nearby points stand for similar objects rather
than similar pixels. A latent organized by meaning, it seems, matters more
than one that is merely small and smooth.

At $28 \times 28$ the trade is not attractive. The pixel model is cheap
anyway, the autoencoder needs a training run of its own, and the latent
samples score worse.

### The Transformer Backbone <a id="the-transformer-backbone" name="the-transformer-backbone"></a>

The U-Net builds in the assumptions of a convolutional network: nearby
pixels matter most, and the same features can appear anywhere. The vision
transformer of [Section 11.5](17_chapter_transformers.md#sec_vision-transformer) makes fewer of them, and on
image classification it trails convolutional networks when trained on
little data and overtakes them when pretrained on a great deal.
Peebles & Xie (2023) asked whether the same holds for diffusion.

#### Patches and Tokens <a id="patches-and-tokens" name="patches-and-tokens"></a>

The DiT reads its input as the vision transformer does. It cuts the image
into $p \times p$ patches, maps each to a vector of width $d$ by a linear
map (a convolution with kernel size and stride $p$), adds a learned position
embedding, and passes the tokens through pre-norm transformer blocks
([Section 11.1](17_chapter_transformers.md#sec_transformer-block)). With $p = 4$ a $28 \times 28$ image
becomes 49 tokens of 16 pixels each; on our latents with $p = 1$, each of
the 49 grid positions is a token of four numbers.

The output differs from a classifier's. A denoiser returns a prediction of
the shape of its input, so the DiT maps every token by a final linear layer
to the values of its patch and reassembles the patches. Each token predicts
the velocity of its own patch, informed through attention by all the
others. With one token per pixel the image would have 16 times as many
tokens, and attention would cost 256 times as much.

#### Adaptive Layer Norm <a id="adaptive-layer-norm" name="adaptive-layer-norm"></a>

The transformer also needs the time $t$, and possibly a label. The U-Net of
[Section 17.4](#sec_diffusion-images) solved this by adding a learned projection
of the embedded time and label to the feature maps of every block, one shift
per channel. Adaptive layer norm keeps the shift and adds a scale and a
gate.

A layer norm standardizes each token and applies a learned scale and shift.
In *adaptive layer norm* the scale $\mathbf{a}$ and the shift $\mathbf{b}$
are computed from the condition $\mathbf{c}$, the sum of a time embedding
and a label embedding, and the condition also sets a *gate* $\mathbf{g}$ on
each sublayer's output. One block computes

$$
\begin{aligned}
\mathbf{X} &\leftarrow \mathbf{X} + \mathbf{g}_1 \odot \mathrm{Attention}\big(\mathrm{LN}(\mathbf{X}) \odot (1 + \mathbf{a}_1) + \mathbf{b}_1\big),\\
\mathbf{X} &\leftarrow \mathbf{X} + \mathbf{g}_2 \odot \mathrm{MLP}\big(\mathrm{LN}(\mathbf{X}) \odot (1 + \mathbf{a}_2) + \mathbf{b}_2\big),
\end{aligned}
$$

where $\mathrm{LN}$ has no scale or shift of its own and the six vectors
come from one linear layer applied to $\mathrm{SiLU}(\mathbf{c})$, shared by
all tokens of an image. Thus one small matrix product per image turns each
feature of each sublayer up or down, differently at every noise level.

The linear layer starts at zero, hence the name *adaLN-Zero*. All gates are
then zero, every block computes the identity, and the final layer, also
zero, outputs zero. Training starts from a network that predicts zero
velocity everywhere, and each block comes into play as its gates grow
([Figure: The diffusion transformer](#fig_diffusion-dit-block)). Of everything in the block, the gates
that start at zero are the detail to remember. Peebles & Xie (2023)
compared this design with appending the condition as extra tokens, with
cross-attention to it, and with adaptive layer norm without the gates, and
adaLN-Zero gave the best samples of the four. Exercise
[Why start at zero](#ex_latent-zero-gate) shows what the zero start does to the first two
thousand updates.

A time or a label is one vector per image, which suits adaptive layer
norm. A caption is a sequence of vectors, one per token from a frozen text
encoder, and for it cross-attention is the natural route. In
*cross-attention* the $m$ image tokens supply the queries and the $n$
caption tokens the keys and values, so the output has one row per image
token, the image's shape (Rombach et al., 2022); the
multimodal DiT of Esser et al. (2024) instead puts image
and caption tokens into one sequence. Dropping the caption at random during
training makes the empty caption the null label of classifier-free guidance
([Classifier-Free Guidance](#subsec_diffusion-images-guided)).

![The diffusion transformer. Left: $4 \times 4$ patches become 49 tokens with learned positions. Middle: a DiT block; the condition $\mathbf{c}$, the sum of the time and label embeddings, sets a shift, a scale and a gate for each sublayer, and the gates start at zero. Right: a final adaptive layer norm and a zero-initialized linear layer map each token to its patch.](img/mdl-diffusion-dit-block.svg)

<a id="fig_diffusion-dit-block" name="fig_diffusion-dit-block"></a>

`DiTBlock` builds the block on the `ViTBlock` of
[Section 11.5](17_chapter_transformers.md#sec_vision-transformer), with `ada` as the linear map.

<a id="latent-diffusion-adaptive-layer-norm-1" name="latent-diffusion-adaptive-layer-norm-1"></a>

```python
class DiTBlock(d2l.ViTBlock):  #@save
    """ViTBlock with adaLN-Zero: the condition c sets a shift, a scale and a
    gate for each sublayer; the gates start at zero."""
    def __init__(self, num_hiddens, mlp_num_hiddens, num_heads):
        super().__init__(num_hiddens, mlp_num_hiddens, num_heads, dropout=0.0,
                         use_bias=True)
        ln = lambda: nn.LayerNorm(num_hiddens, elementwise_affine=False,
                                  eps=1e-6)
        self.norm1, self.norm2 = ln(), ln()
        self.ada = nn.Sequential(nn.SiLU(),
                                 nn.Linear(num_hiddens, 6 * num_hiddens))
        nn.init.zeros_(self.ada[1].weight), nn.init.zeros_(self.ada[1].bias)

    def forward(self, X, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = (
            self.ada(c)[:, None].chunk(6, dim=-1))
        X_mod = self.norm1(X) * (1 + scale1) + shift1
        X = X + gate1 * self.attention(X_mod, X_mod, X_mod)
        return X + gate2 * self.ffn(self.norm2(X) * (1 + scale2) + shift2)
```

`DiT` adds the patch embedding, the learned positions, the time and label
embeddings, and the final adaptive layer norm and linear layer.

<a id="latent-diffusion-adaptive-layer-norm-2" name="latent-diffusion-adaptive-layer-norm-2"></a>

```python
class DiT(nn.Module):  #@save
    """Diffusion transformer conditioned on a time t in [0, 1] and, with
    num_classes, on a label y; label num_classes means no label."""
    def __init__(self, img_size=28, patch_size=4, num_channels=1, width=256,
                 depth=6, num_heads=4, num_classes=None):
        super().__init__()
        self.width, self.num_classes = width, num_classes
        self.p, self.g = patch_size, img_size // patch_size
        self.patch = d2l.PatchEmbedding(img_size, patch_size, width,
                                        num_channels)
        self.pos = nn.Parameter(0.02 * torch.randn(1, self.g ** 2, width))
        self.time_mlp = d2l.make_mlp([width] * 3, nn.SiLU())
        self.label_emb = (nn.Embedding(num_classes + 1, width)
                          if num_classes else None)
        self.blks = nn.ModuleList([DiTBlock(width, 4 * width, num_heads)
                                   for _ in range(depth)])
        self.ln = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, patch_size ** 2 * num_channels)
        for m in (self.ada[1], self.out):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def forward(self, x, t, y=None):
        c = self.time_mlp(d2l.time_embedding(t, self.width))
        if y is not None:
            c = c + self.label_emb(y)
        X = self.patch(x) + self.pos
        for blk in self.blks:
            X = blk(X, c)
        shift, scale = self.ada(c)[:, None].chunk(2, dim=-1)
        X = self.out(self.ln(X) * (1 + scale) + shift)  # (n, g*g, p*p*c)
        n, g, p = len(x), self.g, self.p  # tokens back to pixels
        X = X.reshape(n, g, g, p, p, -1).permute(0, 5, 1, 3, 2, 4)
        return X.reshape(n, -1, g * p, g * p)
```

We build a DiT of width 256 and depth 6 with four heads, and pass eight
images and times through it.

<a id="latent-diffusion-adaptive-layer-norm-3" name="latent-diffusion-adaptive-layer-norm-3"></a>

```python
dit = d2l.DiT().to(dev)       # width 256, depth 6, 4 heads, 4 x 4 patches
x, t = X[:8], torch.rand(8, device=dev)
with torch.no_grad():
    tokens, out = dit.patch(x), dit(x, t)
print('images', tuple(x.shape), '-> tokens', tuple(tokens.shape),
      '-> output', tuple(out.shape))
print(f'parameters: DiT {d2l.num_params(dit) / 1e6:.2f}M, '
      f'U-Net {d2l.num_params(d2l.UNet(ch=64)) / 1e6:.2f}M')
print('output at initialization all zero:', bool((out == 0).all()))
```

The untrained output is exactly zero, as promised. The DiT has 7.39
million parameters, six times as many as the U-Net, yet the scaling run
below finds the two about equal in arithmetic per step. The difference lies
in how each uses its weights: a convolution applies a few weights at
every one of many positions, while the DiT applies many weights to only 49
tokens.

#### Scaling with Compute <a id="scaling-with-compute" name="scaling-with-compute"></a>

Is the transformer better than the U-Net? At one size the question has no
general answer, since a larger network of either kind beats a smaller one.
What matters is how each improves as it grows. Peebles & Xie (2023)
trained DiTs of four sizes with three patch sizes each. At a fixed number of
training steps, FID fell steadily as the network's arithmetic per forward
pass grew, whether it came from a larger network or from smaller patches.
Their largest model, trained for seven million steps, set a new best FID on
class-conditional ImageNet at $256 \times 256$.

We repeat the measurement at our scale, for both backbones. Two DiTs grow
in width and depth together, with 64 dimensions per head as in most of the
paper's models: DiT-S (width 128, depth 4, two heads) and DiT-M, the model
above. Two U-Nets double their channels, from `ch=32` to the `ch=64` of the
pixel model above. Each is trained on pixels with the same loss and recipe
for 20,000 updates, twice from different seeds, and we measure its size by
the FLOPs of one training step.

<a id="latent-diffusion-scaling-with-compute-1" name="latent-diffusion-scaling-with-compute-1"></a>

```python
sizes = {'DiT-S': dict(width=128, depth=4, num_heads=2),
         'DiT-M': dict(width=256, depth=6, num_heads=4)}
nets = {'DiT-S': lambda: d2l.DiT(**sizes['DiT-S']),
        'DiT-M': lambda: d2l.DiT(**sizes['DiT-M']),
        'U-Net 32': lambda: d2l.UNet(ch=32),
        'U-Net 64': lambda: d2l.UNet(ch=64)}
seeds = {'DiT-S': (5, 12), 'DiT-M': (6, 13), 'U-Net 32': (7, 14),
         'U-Net 64': (15,)}  # the first U-Net 64 is the pixel model above
runs = {name: dict(fd=[]) for name in nets}
runs['U-Net 64'].update(fd=[fd_pixel], imgs=x_pixel[:8])
for name, make_net in nets.items():
    for seed in seeds[name]:
        torch.manual_seed(seed)
        net = make_net().to(dev)
        _, ema, _ = d2l.train_regression(net, loss_fn, batch_fn, 20_000)
        imgs = sample(ema, image_shape)
        runs[name]['fd'].append(fd(imgs))
        runs[name].setdefault('imgs', imgs[:8])
    runs[name].update(params=d2l.num_params(net), gflops=d2l.train_step_gflops(
        net, loss_fn, image_shape))
for name, run in runs.items():
    print(f'{name:8} {run["params"] / 1e6:5.2f}M parameters '
          f'{run["gflops"]:4.0f} GFLOP per step   FD '
          + ', '.join(f'{v:.2f}' for v in run['fd']))
```

We plot the mean FD of the two runs of each model against its FLOPs per
step, on logarithmic axes.

<a id="latent-diffusion-scaling-with-compute-2" name="latent-diffusion-scaling-with-compute-2"></a>

```python
curves = [[runs['DiT-S'], runs['DiT-M']], [runs['U-Net 32'], runs['U-Net 64']]]
d2l.plot([[run['gflops'] for run in curve] for curve in curves],
         [[sum(run['fd']) / 2 for run in curve] for curve in curves],
         'GFLOP per training step', 'FD (5,000 samples)',
         legend=['DiT-S, DiT-M', 'U-Net ch=32, 64'], xscale='log',
         yscale='log', fmts=('o-', 'D-'))
```

Each difference below is at least twice the spread between the two runs of
each model it involves, so three readings are firm. The first is the
surprise. DiT-S has as many parameters as the U-Net with `ch=64`, 1.26
against 1.20 million, and three times its FD; DiT-M, with six times the
parameters, still trails it. On $28 \times 28$ garments the assumptions
built into a convolution are worth more than a sixfold increase in
parameters.

Measured by compute, the U-Net is still ahead at both levels, if by less.
At the small end the U-Net with `ch=32`, at about 50 GFLOP per step, scores
about 2.5, and DiT-S, at a third less arithmetic, 4.5 to 4.9. Near 200 GFLOP
the U-Net scores about 1.5 and DiT-M 1.7 to 1.9. Yet the transformer gains
more as it grows: 5.8 times the compute divides the DiT's FD by 2.5 to 2.8,
while four times the compute divides the U-Net's by about 1.65. Its line on
the plot is the steeper one.

The rows below show the first eight samples of DiT-S, DiT-M and the two
U-Nets, drawn from the same noise.

<a id="latent-diffusion-scaling-with-compute-3" name="latent-diffusion-scaling-with-compute-3"></a>

```python
d2l.show_gray(torch.cat([run['imgs'] for run in runs.values()]), 4, 8);
```

The four models mostly draw the same garment in each column, since each
integrates an ODE that sends a noise image to one image; in a column or two
the garment itself changes. Little in these eight columns would tell us
that the top row scores three times the FD of the bottom one. The Fréchet
distance compares thousands of samples through a classifier's features; our
eyes compare eight.

Our four points cannot show the claim that made the transformer the backbone at
scale: that it keeps improving over orders of magnitude of compute, by a recipe
as simple as making it wider and deeper. That trend is Peebles and Xie's, not
ours. Our plot shows the steeper slope but no crossing. What makes the transformer attractive beyond the
trend is that its arithmetic runs as large matrix products, so the methods that
train language models at scale carry over.

### Choice of Representation and Backbone <a id="choice-of-representation-and-backbone" name="choice-of-representation-and-backbone"></a>

The two halves of the section meet in one last experiment. Does the
transformer help in the latent space? We train DiT-M on the latents with
patches of size 1, so that it sees 49 tokens, as it did on pixels, and
spends the same arithmetic per step, twelve to seventeen times that of the
latent U-Net.

<a id="latent-diffusion-scaling-with-compute-4" name="latent-diffusion-scaling-with-compute-4"></a>

```python
torch.manual_seed(8)
net = d2l.DiT(img_size=7, patch_size=1, num_channels=4,
              **sizes['DiT-M']).to(dev)
_, dit_latent, _ = d2l.train_regression(net, loss_fn, latent_batch_fn, 20_000)
gflops = d2l.train_step_gflops(net, loss_fn, latent_shape)
print(f'latent DiT-M, {gflops:.0f} GFLOP per step: FD '
      f'{fd(decode(sample(dit_latent, latent_shape))):.2f}; latent U-Net '
      f'{fd_latent:.2f}; reconstructions {fd_rec:.2f}')
```

The latent DiT-M scores an FD of about 2 (1.8 to 2.2), about the same as
the latent U-Nets (1.9 to 2.2), and like them it lands at about three times
the reconstruction FD. Nor does the latent help the transformer here, since at equal compute the
latent DiT-M is no better than the pixel one, and the best pixel model beats
every latent model of the section.

When, then, is a latent worth its autoencoder? Its saving grows with the
number of pixels, and its costs, the autoencoder's distortion and a harder
modeling problem, do not. At $512 \times 512$ a U-Net on Stable Diffusion's
latent works on 64 times fewer positions, and its arithmetic falls by about
that factor: our pixel U-Net needed 13 to 18 times the arithmetic of the
latent one for sixteen times as many positions. The saving applies at every
training update and at every one of fifty sampling steps, and at that size
it outweighs the autoencoder's costs.

For a transformer the arithmetic is different. With patches of size 2 on the
$64 \times 64 \times 4$ latent a DiT sees 1,024 tokens; with patches of size 16
on the pixels it sees the same 1,024 tokens at almost the same cost (Exercise
[Tokens at high resolution](#ex_latent-compression-arithmetic)). The autoencoder saves the
transformer no tokens. It replaces a linear embedding of $16 \cdot 16 \cdot 3 =
768$ raw pixel values by a learned nonlinear one. A linear embedding of that
many values copes badly with noise, which fills all 768 dimensions while the
image lies near a set of much lower dimension. Two recent designs build pixel
transformers around this problem. Li & He (2026) keep the large patches
and predict the clean image rather than the noise or the velocity (Exercise
[Large patches and the clean-image target](#ex_latent-large-patches)), and hourglass transformers
(Crowson et al., 2024) take the U-Net's multi-resolution shape
and attend only locally at the fine levels, so that their cost grows only
linearly with the pixels.

In summary: for low-resolution images where pixel-space diffusion fits the compute budget, diffuse pixels directly with a U-Net. For high-resolution images, diffuse latents from a lightly KL-regularized autoencoder, treating the autoencoder as a core part of the generative pipeline that governs both reconstruction distortion and latent modelability, and use a DiT backbone when scaling across large compute budgets.

### Summary <a id="summary-7" name="summary-7"></a>

Latent diffusion compresses images via a KL-regularized autoencoder into a lower-dimensional spatial grid, rescales the latents to unit standard deviation, and runs standard diffusion or flow-matching regression in latent space. The autoencoder balances rate (latent dimension), distortion (reconstruction FD), and modelability (how easily the diffusion model learns the latent distribution): raising the KL weight $\beta$ makes the decoder more tolerant to random latent perturbations, yet degrades both reconstruction quality and generated sample FD. For the denoising backbone itself, a diffusion transformer (DiT) tokenizes the image or latent grid into patches and injects conditioning via `adaLN-Zero`, adaptive layer normalization with zero-initialized residual gates. At small compute budgets on $28 \times 28$ images, the convolutional U-Net outperforms DiT at equal FLOPs, whereas DiT exhibits a steeper improvement slope as compute per step scales.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_latent-scale-factor" name="ex_latent-scale-factor"></a>**The scale of the latents.** The linear path mixes the data with noise
   of unit variance.
    1. Suppose each latent value has standard deviation $\varsigma$ instead
       of one. Show that its signal-to-noise ratio at time $t$ is
       $\varsigma^2 (1 - t)^2 / t^2$, so that the log-SNR is shifted by
       $\log \varsigma^2$ at every time.
    1. At which time does a latent with $\varsigma = 5$ have the
       signal-to-noise ratio that a latent with $\varsigma = 1$ has at
       $t = \tfrac12$? What fraction of uniformly drawn training times then
       falls where the signal still dominates the noise?
    1. [code] Train the latent U-Net on latents multiplied by $5c$ instead
       of $c$, and compare the decoded FD. Relate the result to how the
       schedule shifts with resolution
       ([Noise Levels and Image Scales](#subsec_diffusion-design-space-scales)).
1. <a id="ex_latent-compression-arithmetic" name="ex_latent-compression-arithmetic"></a>**Tokens at high resolution.** The autoencoder of Stable Diffusion maps
   a $512 \times 512 \times 3$ image to $64 \times 64 \times 4$.
    1. How many tokens does a DiT see with patches of size 2 on the latent,
       and with patches of size 16 on the pixels? How many numbers does each
       token carry in the two cases?
    1. A DiT block of width $d$ has about $12 d^2$ weights, and a training
       step costs about six FLOPs per weight and token, plus the attention.
       Estimate the FLOPs of one training step on a batch of 256 for a DiT
       of width 1,152 and depth 28 on the latents with patch 2. How large is
       the attention part?
    1. Repeat the estimate for patch 16 on the pixels. How much of the
       step's cost does the autoencoder save the transformer, and how much
       does it save a U-Net, whose cost grows with the number of positions?
1. <a id="ex_latent-bottleneck" name="ex_latent-bottleneck"></a>[code] **Width and weight of the autoencoder.** The rate and the KL
   weight are the two settings of the autoencoder.
    1. Train autoencoders with 2, 4 and 8 latent channels, and report the
       reconstruction FD of each and the decoded FD of a latent U-Net
       trained on each. Which of the two numbers moves more, and does the
       gap between them close as the latent grows? What does this suggest
       about the four channels of Stable Diffusion's autoencoder, and the 16
       or more of later ones?
    1. Extend the perturbed-latent test of this section to
       $\beta \in \{0, 10^{-2}\}$, and print the latent standard deviation,
       the encoder's standard deviation and the excess kurtosis as well.
       With $\beta = 0$ nothing ties the scale of the latents to one. Why
       does the scale factor $c$ still make them usable?
    1. Train latent U-Nets on both new autoencoders. Does the ordering of
       the text, a smaller KL weight giving better samples, continue to
       $\beta = 0$?
1. <a id="ex_latent-zero-gate" name="ex_latent-zero-gate"></a>[code] **Why start at zero.** Replace the zero initialization of the
   `ada` layers in `d2l.DiTBlock` and `d2l.DiT` by the framework's default
   initialization.
    1. Print the size of the output of the untrained network for both
       initializations.
    1. Train both DiT-M models for 2,000 updates and plot their losses.
       Explain the difference through the identity at initialization.
1. <a id="ex_latent-cross-attention" name="ex_latent-cross-attention"></a>**Cross-attention as a lookup.** Image tokens
   $\mathbf{Y} \in \mathbb{R}^{m \times d}$ query caption tokens
   $\mathbf{X} \in \mathbb{R}^{n \times d}$: the queries are
   $\mathbf{Q} = \mathbf{Y}\mathbf{W}_q$, the keys
   $\mathbf{K} = \mathbf{X}\mathbf{W}_k$ and the values
   $\mathbf{V} = \mathbf{X}\mathbf{W}_v$, and the layer outputs
   $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$.
    1. Show that each image position receives a convex combination of the
       caption's value vectors. With an empty caption of one token, show that
       every position receives the same vector, so that the unconditional
       prediction of guidance sees cross-attention as a learned constant
       shift.
    1. Suppose that the values were computed from the image instead,
       $\mathbf{V} = \mathbf{Y}\mathbf{W}_v$. What goes wrong with the shapes
       when $m \neq n$, and what would such a layer compute when $m = n$?
    1. In cross-attention the caption's keys and values do not depend on
       $\mathbf{x}_t$; in a multimodal DiT the caption tokens are updated by
       the image tokens in every block. For a caption of 77 tokens, 1,024
       image tokens and 50 steps with guidance, which caption-side
       computations can a cross-attention model do once per sample, and
       what fraction of a multimodal DiT's token computations belongs to the
       caption?

    *Part (b) is adapted from CMU 10-423/623,
    [Generative AI](https://www.cs.cmu.edu/~mgormley/courses/10423/),
    Homework 4, Question 2.3 (Spring 2026).*
1. <a id="ex_latent-large-patches" name="ex_latent-large-patches"></a>[code] **Large patches and the clean-image target.** ● Train `DiT` on
   pixels with `patch_size=7`, so that each of its 16 tokens carries 49
   pixel values, at width 32 with one head and at width 256, for 10,000
   updates each. Give each width two output parameterizations under the
   same velocity loss: the network outputs the velocity, or it outputs
   $\hat{\mathbf{x}}_0$ and the velocity is formed as
   $(\mathbf{x}_t - \hat{\mathbf{x}}_0)/t$, with $t$ clamped below at
   $0.05$.
    1. Report the FD of the four models in a $2 \times 2$ table.
    1. Does the clean-image output help at width 32, where a token carries
       more values than the network has channels, and does the gap close at
       width 256?
    1. Explain the result with the argument of
       [Section 17.6](#sec_diffusion-design-space): an image lies near a set of
       much lower dimension than its pixel count, while the noise fills
       every dimension. Compare with the finding of Li & He (2026).

[Discussions](https://d2l.discourse.group/t/36892)

## Few-Step Generation <a id="sec_diffusion-few-step" name="sec_diffusion-few-step"></a>

A diffusion model draws a sample by calling its network again and again.
The samplers of [Section 17.5](#sec_diffusion-samplers) brought the thousand calls
of the ancestral chain down to about fifty, and the latent models of
[Section 17.7](#sec_diffusion-latent) made each call cheaper, but fifty is still
fifty, and the generator of a GAN ([Chapter 16](22_chapter_generative-adversarial-networks.md#chap_gans)) needed one. Why not
take a single long step? It fails, and not for lack of a good network: even
with the exact velocity field, one Euler step of the probability-flow ODE
sends every start to the mean of the data
([Section 17.3](#sec_diffusion-integration)). For a mixture of three blobs that
point lies between the blobs, where no data are.

A velocity tells the sampler which way to move; one step needs to know
where it will end up. So we let the network learn the solution of the ODE
instead of its right-hand side, a map from a point at one time to where its
trajectory is at an earlier time. Song et al. (2023)
learned the jump to the data by distilling a trained diffusion model, the
*teacher*, into a new network, the *student*, and called the student a
*consistency model*. Geng et al. (2025) learned jumps over any
interval from data alone and called the method *MeanFlow*. Training remains
a regression with one network, and the same noise always gives the same
sample, so a student can be compared with its teacher image by image.
[Section 16.7](22_chapter_generative-adversarial-networks.md#sec_gan_beyond) trained one-step generators against a critic
instead; we return to that route at the end. First we see what one and a
few Euler steps get wrong, then derive one loss for both methods and train
students on the running example and on Fashion-MNIST.

<a id="few-step-few-step-generation" name="few-step-few-step-generation"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="few-step-few-step-generation-2" name="few-step-few-step-generation-2"></a>

```python
import copy
```

<a id="few-step-few-step-generation-1" name="few-step-few-step-generation-1"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

### Long Euler Steps <a id="long-euler-steps" name="long-euler-steps"></a>

On an exact field a long Euler step makes one error: it follows the
tangent while the trajectory bends. At $t = 1$ this error is as large as it
can be: from every start the velocity points at the data mean, and a step
of length one lands there ([Section 17.3](#sec_diffusion-integration)). Later steps start from points that have begun to commit to a mode
and aim better, but each still cuts across the curve.

#### Euler Steps on the Exact Field <a id="euler-steps-on-the-exact-field" name="euler-steps-on-the-exact-field"></a>

[Section 17.3](#sec_diffusion-integration) showed one, ten and a hundred steps;
what do two and four leave? `mix.velocity` evaluates the exact field of the
mixture, `d2l.make_pred` turns it into the predictor that `d2l.ode_sample`
integrates, and we run Euler's method with 1, 2, 4 and 10 steps from the
same 20,000 Gaussian starts. The rows for two and four steps are the
baseline that the students of this section must beat.

<a id="few-step-the-average-where-the-data-are-not" name="few-step-the-average-where-the-data-are-not"></a>

```python
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)
lin = d2l.GaussianPath.linear()
pred_exact = d2l.make_pred(mix.velocity, lin, 'velocity')
torch.manual_seed(0)
z = torch.randn(20_000, 2, device=device)
euler = {n: d2l.ode_sample(pred_exact, z, lin.sigma_bars(n))
         for n in (1, 2, 4, 10)}
for n, x in euler.items():
    s = mix.summary(x)
    print(f'{n:2d} Euler steps: weights {s["weights"]}, '
          f'stray {s["stray"]:.1%}')
d2l.scatter_panels([x[:2000] for x in euler.values()],
                   [f'{n} steps' for n in euler], data=mix.sample(2000),
                   size=2.4);
```

One step puts every sample on the mean $(-0.5, -0.7)$, which `summary`
counts as stray and assigns to the nearest mode, the heaviest: hence the
weights 1/0/0. Two steps reach the modes but leave about a quarter of the
samples between them, with weights of about 0.64/0.22/0.14 instead of
0.5/0.3/0.2. The first half-step still aims at the mean, which lies
nearest to the heaviest mode, and that mode gains. Four steps still leave
about 6.5% of the samples stray, and ten about 2%, against about 1% for
the data themselves. With an exact field, the excess is the error of the
step.

#### Reflow <a id="reflow" name="reflow"></a>

Why do the trajectories bend at all? Each training example joins a data
point to an independently drawn noise vector by a straight segment, but
the segments of different examples cross. Where they cross, the field
averages their directions, and the trajectories, which cannot cross, bend
around each other ([Rectified Flow](35_chapter_mdl-dynamics.md#sec_mdl-rectified-flow)). The curvature comes
from the pairing of noise with data, not from the loss.

*Reflow* (Liu et al., 2022) changes the pairing. It pairs each noise
vector with the sample that a trained model reaches from it and trains the
network again on these pairs. Each new segment is the chord of one
trajectory of the old model, and since those trajectories never cross,
their chords rarely do. [Reflow](35_chapter_mdl-dynamics.md#subsec_mdl-reflow) proves that reflow
with the exact field keeps the data distribution and never increases the
transport cost, and on two-moons data one Euler step of the reflowed model
scores as well as many steps of the original.

A trained field weakens the guarantee. The new pairs end at the model's
samples, not at the data, so the reflowed model inherits the original's
errors: on two moons it reproduces the original's samples, their flaws
included ([Reflow](35_chapter_mdl-dynamics.md#subsec_mdl-reflow)), and an image model passes on
every defect of its samples in the same way. Each round also costs a
training run, and the best one-step results of Liu et al. (2022)
still came from distilling the reflowed model. The rest of this section
changes what the network outputs instead of how the data are paired.

### Flow Maps <a id="flow-maps" name="flow-maps"></a>

A velocity model says which way a trajectory points; a flow map says where
it arrives.

#### The Integral of the Velocity <a id="the-integral-of-the-velocity" name="the-integral-of-the-velocity"></a>

Run the probability-flow ODE $d\mathbf{x}_\tau / d\tau =
\mathbf{u}_\tau(\mathbf{x}_\tau)$ from a point $\mathbf{x}$ at time $t$
back to an earlier time $s \leq t$. The point where it arrives is the
*flow map* $\Phi_{t \to s}(\mathbf{x})$. For a field that is Lipschitz in
$\mathbf{x}$ the exact flow map is a bijection
([Vector Fields and Flows](35_chapter_mdl-dynamics.md#sec_mdl-vector-fields-trajectories)), and the sampler we want is
$\Phi_{1 \to 0}$.

Integrating the ODE along the trajectory $\mathbf{x}_\tau$ through
$\mathbf{x}_t$ writes the flow map as a displacement,

$$\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\, d\tau = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t),$$

<p align="right">(17.8.1)</p>

<a id="eq_diffusion-flow-map" name="eq_diffusion-flow-map"></a>

where $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ is the *average velocity* along
the trajectory between the two times. Euler's method replaces it by the
velocity at the start, $\mathbf{u}_t(\mathbf{x}_t)$, with an error that
grows with the step ([Section 38.2](35_chapter_mdl-dynamics.md#sec_mdl-euler-runge-kutta)). Over an interval
of length zero the two agree, $\bar{\mathbf{u}}(\mathbf{x}, t, t) =
\mathbf{u}_t(\mathbf{x})$, so a network for $\bar{\mathbf{u}}$ is a velocity
model with one more input, the end time.

The smallest case shows what the average velocity knows that the velocity
does not. Let the data be one-dimensional and Gaussian with mean $m$ and
standard deviation $\varsigma$. Then $x_t$ is Gaussian with mean $(1 - t)\,
m$ and standard deviation $k_t = \sqrt{(1 - t)^2 \varsigma^2 + t^2}$. In
one dimension trajectories cannot pass each other, so the flow keeps each
point's quantile, and for a Gaussian the quantile is fixed by the
standardized position $(x - (1 - t) m) / k_t$. The flow map is therefore
affine:

$$\Phi_{t \to s}(x) = (1 - s)\, m + \frac{k_s}{k_t} \big(x - (1 - t)\, m\big).$$

With $m = 2$ and $\varsigma = 0.5$ the full jump $\Phi_{1 \to 0}(x) = 2 +
0.5\, x$ sends standard Gaussian noise to the data $\mathcal{N}(2, 0.5^2)$,
with average velocity $\bar{u}(x, 0, 1) = 0.5\, x - 2$. The velocity at the
start is $u_1(x) = x - 2$, and its Euler step returns 2 for every $x$. The
average velocity removes only half of the noise, because half of the
noise's spread must survive as the spread of the data.

How can a network learn $\Phi$ when nobody can tell it the values? Through
an identity that only the true flow map satisfies, turned into a loss.
There is one identity for each way of moving the two times along a
trajectory ([Figure: The flow map](#fig_diffusion-flow-map)). Let $\mathbf{x}_\tau$ be the
trajectory through $\mathbf{x}$ at time $t$, and $s \leq r \leq t$.

The *compositional* identity says that two jumps make one,
$\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x})) = \Phi_{t \to s}(\mathbf{x})$.
A loss built on it needs no derivative, only the model at an intermediate
time, and its target is as accurate as the shorter jumps it is built from.
Progressive distillation (Salimans & Ho, 2022) and shortcut models
(Frans et al., 2025) use it.

The *Lagrangian* identity fixes the start and moves the end. The mapped
point then moves with the field, like a particle,
$\partial_s \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$.
A loss built on it needs the velocity at the point where the jump lands. A
training example gives its conditional velocity only at its own
$\mathbf{x}_t$, so a teacher must supply the velocity there, or the flow
map itself (Exercise [The Lagrangian loss](#ex_few-step-lagrangian)).

The *Eulerian* identity fixes the end and slides the start along the
trajectory: every point of one trajectory maps to the same place,

$$\frac{d}{dt} \Phi_{t \to s}(\mathbf{x}_t) = \partial_t \Phi_{t \to s}(\mathbf{x}_t) + \nabla_{\mathbf{x}} \Phi_{t \to s}(\mathbf{x}_t)\, \mathbf{u}_t(\mathbf{x}_t) = \mathbf{0}.$$

<p align="right">(17.8.2)</p>

<a id="eq_diffusion-eulerian" name="eq_diffusion-eulerian"></a>

A loss built on it needs one Jacobian-vector product and the velocity at
the start, where the training example has one, and its target involves a
single pair of times, with no intermediate time and no step size.

In the Gaussian example all three can be checked by hand: the ratios
$k_s / k_t$ compose; the point $\Phi_{t \to s}(x)$, followed as $s$ varies,
keeps its standardized position and so moves as a point of the flow does;
and the standardized position is constant along a trajectory.

![The flow map. Left: trajectories of the probability-flow ODE for a one-dimensional mixture of two Gaussians, from the noise at $t = 1$ (top) to the data at $t = 0$ (bottom); the chord from $(\mathbf{x}_t, t)$ to $(\mathbf{x}_s, s)$ is one jump of the flow map. Right, on one trajectory: two jumps through $r$ make one (compositional); the start fixed at $t$ and the end moving (Lagrangian); the end fixed at $s$ and the start moving (Eulerian).](img/mdl-diffusion-flow-map.svg)

<a id="fig_diffusion-flow-map" name="fig_diffusion-flow-map"></a>

Together with the condition at $s = t$, where the map is the identity and
its slope in $s$ is the velocity, each identity determines the flow map.
They differ only in what a loss must compute. Composition is the simplest;
the Eulerian identity is the only one that needs neither an intermediate
time nor a velocity where the jump lands; it needs one Jacobian-vector
product instead. Consistency models and MeanFlow both use the
Eulerian identity; Boffi et al. (2025) sort the
few-step methods by the identity they enforce.

#### Consistency Models <a id="consistency-models" name="consistency-models"></a>

The first flow-map method kept only the jump to the data. A *consistency
model* (Song et al., 2023) is a network $f(\mathbf{x}, t)$
trained to output $\Phi_{t \to 0}(\mathbf{x})$ at every time. Its training
condition is that the output does not change as the input moves along a
trajectory, $\frac{d}{dt} f(\mathbf{x}_t, t) = \mathbf{0}$ with
$f(\mathbf{x}, 0) = \mathbf{x}$, the Eulerian identity
[Eq. 17.8.2](#eq_diffusion-eulerian) at $s = 0$.

In *consistency distillation*, Song et al. let the teacher take one ODE
step between neighboring times of a grid, and require the student's outputs at the two points to agree. The output at
the earlier point serves as the target; it is held fixed and computed with
a moving average of the student's weights. As the grid is refined the
difference, divided by the step, becomes the derivative above, which
Lu & Song (2025) use directly. *Consistency training* needs no
teacher: it replaces the teacher's velocity by the velocity
$\boldsymbol\epsilon - \mathbf{x}_0$ of each training example's straight
segment, the conditional velocity of flow matching.

One evaluation of a consistency model gives a sample. A second cannot jump
from $t = 1$ to $t = 0.5$, because the model knows only where trajectories
end. It *re-noises* instead: the sample is moved back to $t = 0.5$ with
fresh noise, $\mathbf{x}_{0.5} = 0.5\, \mathbf{x}_0 + 0.5\,
\boldsymbol\epsilon'$, and mapped to the data again, from a point where
trajectories bend less. A flow map with both times needs no re-noising:
two evaluations are two jumps along one trajectory, and the sample still
depends on the starting noise alone.

#### Average Velocity and the MeanFlow Identity <a id="average-velocity-and-the-meanflow-identity" name="average-velocity-and-the-meanflow-identity"></a>

Writing the flow map through the average velocity
[Eq. 17.8.1](#eq_diffusion-flow-map) turns the Eulerian identity into a
regression target. Multiply the average velocity by the length of its
interval, which gives the integral of the velocity, and differentiate in
$t$ along the trajectory with $s$ held fixed:

$$\frac{d}{dt} \Big[(t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)\Big] = \frac{d}{dt} \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\, d\tau = \mathbf{u}_t(\mathbf{x}_t).$$

The product rule on the left gives the *MeanFlow identity* of
Geng et al. (2025),

$$\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \mathbf{u}_t(\mathbf{x}_t) - (t - s)\, \frac{d}{dt} \bar{\mathbf{u}}(\mathbf{x}_t, s, t).$$

<p align="right">(17.8.3)</p>

<a id="eq_diffusion-meanflow" name="eq_diffusion-meanflow"></a>

The average velocity is the velocity at the start, corrected by how fast
the average changes as the start slides along the trajectory. Substituting
[Eq. 17.8.1](#eq_diffusion-flow-map) into [Eq. 17.8.2](#eq_diffusion-eulerian) shows
that the two identities are the same. The total derivative is
$\partial_t \bar{\mathbf{u}} + (\nabla_{\mathbf{x}} \bar{\mathbf{u}})\,
\mathbf{u}_t$, the Jacobian-vector product of the network $(\mathbf{x}, t)
\mapsto \bar{\mathbf{u}}(\mathbf{x}, s, t)$ with the tangent
$(\mathbf{u}_t, 1)$, which forward-mode differentiation computes together
with the output at about the cost of a backward pass. A training step
thus costs about one backward pass more than a step of a velocity model,
plus one evaluation of the teacher when there is a teacher.

The identity becomes a loss by regressing the network onto its right-hand
side, computed from the network itself and held fixed. The marginal
velocity $\mathbf{u}_t$ is not available, but two substitutes are. A
teacher provides its estimate $\hat{\mathbf{u}}$ of
$\mathbf{u}_t(\mathbf{x}_t)$. Without one, the conditional velocity
$\boldsymbol\epsilon - \mathbf{x}_0$ of the training example serves, for
the reason that made flow matching work. The target is affine in the
velocity, directly and through the tangent of the Jacobian-vector product.
Averaged over the examples that could have produced $\mathbf{x}_t$, it is
therefore the target with $\mathbf{u}_t(\mathbf{x}_t)$ in place of the
conditional velocity, and squared error is minimized by that average.
Writing $\mathbf{u}_{\textrm{ref}}$ for the velocity we use, the *reference
velocity*, the loss at a training point is

$$
\begin{aligned}
\Big\| \bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) - \mathrm{sg}\Big[\mathbf{u}_{\textrm{ref}} - (t - s)\, \frac{d}{dt} \bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t)\Big] \Big\|^2,
\end{aligned}
$$

<p align="right">(17.8.4)</p>

<a id="eq_diffusion-flow-map-loss" name="eq_diffusion-flow-map-loss"></a>

where $\mathrm{sg}$, the *stop-gradient*, marks a quantity treated as a
constant when the loss is differentiated. It is required by the averaging
argument just made, which holds only if the network enters the loss
through the prediction alone. Differentiated through the target, the
network could lower the loss by reshaping the Jacobian inside the target,
which changes how much the target varies between examples, instead of by
satisfying the identity (Exercise [The stop-gradient and the weighting](#ex_few-step-stop-gradient)). Of
all the steps of the derivation this is the one a reimplementation most
easily gets wrong, since the code with and without it differs by a single
stop-gradient call.

The call is `.detach()`.

The loss leaves two choices: where $\mathbf{u}_{\textrm{ref}}$ comes from,
and whether the end time $s$ is free or fixed at zero. The main methods
fall into the four combinations, although some enforce the identity by
other means than this loss, and each adds details of its own that
[Further Reading](#sec_diffusion-further-reading) describes.

| velocity $\mathbf{u}_{\textrm{ref}}$ | one time, $s = 0$ | two times, $s \leq t$ |
|---|---|---|
| a teacher's $\hat{\mathbf{u}}$ | consistency distillation | flow-map distillation (Kim et al., 2024) |
| the example's $\boldsymbol\epsilon - \mathbf{x}_0$ | consistency training | MeanFlow |

<a id="tab_diffusion-flow-map-methods" name="tab_diffusion-flow-map-methods"></a>

At $s = 0$, [Eq. 17.8.1](#eq_diffusion-flow-map) reads $f(\mathbf{x}, t) =
\mathbf{x} - t\, \bar{\mathbf{u}}(\mathbf{x}, 0, t)$, so the top-left cell
is consistency distillation in the continuous-time form of
Lu & Song (2025). `flow_map_error` implements
[Eq. 17.8.4](#eq_diffusion-flow-map-loss) per example on the linear path for all
four: the network `u` computes $\bar{\mathbf{u}}$, `teacher=None` selects
the conditional velocity, and the caller chooses the times and averages.

<a id="few-step-average-velocity-and-the-meanflow-identity" name="few-step-average-velocity-and-the-meanflow-identity"></a>

```python
def flow_map_error(u, teacher, x0, eps, s, t):  #@save
    """Per-example squared error of the average velocity u(x_t, s, t) against
    the stop-gradient target v - (t - s) du/dt; v from teacher, or eps - x0."""
    x_t = d2l.GaussianPath.linear().sample(x0, t, eps)
    if teacher is None:
        v = eps - x0
    else:
        with torch.no_grad():
            v = teacher(x_t, t)
    u_t, du_dt = torch.func.jvp(lambda x, r: u(x, s, r), (x_t, t),
                                (v, torch.ones_like(t)))
    gap = (t - s).reshape(-1, *[1] * (x0.dim() - 1))
    target = (v - gap * du_dt).detach()
    return ((u_t - target) ** 2).flatten(1).sum(1)
```

The derivative in $t$ passes through the network's time features, which
is why the flow maps use slower ones than the rest of the chapter. A
feature $\sin(\omega t)$ has the derivative $\omega \cos(\omega t)$, so
each feature enters the target multiplied by its frequency. The other
networks see $t$ at frequencies up to 64 ([Section 17.1](#sec_diffusion-denoising));
the flow maps pass `time_freqs=slow`, frequencies from $10^{-4}$ to one,
which the code below defines as `slow`. Large frequencies put large factors
into the derivative (code that embeds $1000\, t$ multiplies it by up to a
thousand), a source of instability that Lu & Song (2025) report for
consistency models.

A flow map takes $\mathbf{x}_t$ to $\mathbf{x}_s$ in one jump,
$\mathbf{x}_s = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s,
t)$, so a few-step sampler cuts $[0, 1]$ into equal intervals and jumps
across each.

<a id="few-step-average-velocity-and-the-meanflow-identity-1" name="few-step-average-velocity-and-the-meanflow-identity-1"></a>

```python
@torch.inference_mode()
def flow_map_sample(u, x, steps, t_start=1.0):  #@save
    """Jump from x at t_start (1 is noise) to data at t = 0 in equal steps."""
    ts = torch.linspace(t_start, 0, steps + 1, device=x.device)
    for t, s in zip(ts[:-1], ts[1:]):
        x = x - (t - s) * u(x, s.expand(len(x)), t.expand(len(x)))
    return x
```

With the velocity $\mathbf{u}_t$ in place of $\bar{\mathbf{u}}$, the same
function is Euler's method, so one sampler serves the teacher and the
student. The jumps go one way only: every loss of this section draws
$s \leq t$, so inverting a sample, as [Section 17.5](#sec_diffusion-samplers)
inverted the ODE, would need the map trained in the other direction too.

For the image experiment at the end of the next section, the student
starts as a copy of the teacher's U-Net. The gap $t - s$ enters through
its own time embedding and a linear map initialized at zero, added to the
U-Net's embedding, so that at the start $\bar{\mathbf{u}}(\mathbf{x}, s, t)
= \hat{\mathbf{u}}(\mathbf{x}, t)$, the teacher's velocity.

<a id="few-step-average-velocity-and-the-meanflow-identity-2" name="few-step-average-velocity-and-the-meanflow-identity-2"></a>

```python
class UNetFlowMap(nn.Module):  #@save
    """u(x, s, t): a velocity U-Net, plus a zero-initialized input for the
    gap t - s. The caller passes a copy of the teacher's U-Net."""
    def __init__(self, unet):
        super().__init__()
        # the teacher is an EMA copy with gradients off; the student trains
        self.unet = unet.requires_grad_(True)
        self.gap = nn.Linear(unet.emb_dim, unet.emb_dim)
        nn.init.zeros_(self.gap.weight), nn.init.zeros_(self.gap.bias)

    def forward(self, x, s, t):
        gap = self.gap(d2l.time_embedding(t - s, self.unet.emb_dim,
                                          self.unet.time_freqs))
        return self.unet(x, t, cond=gap)
```

### Training Flow Maps <a id="training-flow-maps" name="training-flow-maps"></a>

#### The Three-Mode Mixture <a id="the-three-mode-mixture" name="the-three-mode-mixture"></a>

Does the loss work, and does it matter where the reference velocity comes
from? The mixture can answer both, because its exact field tells us what a
perfect sampler prints. The teacher is a velocity model trained as in
[Section 17.2](#sec_diffusion-gaussian-paths): a `TimeMLP`, which passes the point
and sine features of $t$ through layers of width 256, here trained for
20,000 steps.

<a id="few-step-on-the-running-example" name="few-step-on-the-running-example"></a>

```python
torch.manual_seed(1)
_, teacher, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(lin, 'velocity'),
    lambda: mix.sample(512), 20_000, cosine=True)
```

Three students fill three cells of [Table](#tab_diffusion-flow-map-methods).
All are `TimeMLP`s that see the start $t$ and the interval $t - s$,
trained like the teacher, six times each (seeds 2 to 7), so that we can
tell a property of a method from an accident of one run. The consistency
student draws $t$ uniformly, fixes $s = 0$ and uses the teacher's
velocity. The flow-map distillation student draws two uniform times, takes
the smaller as $s$, and uses the teacher's velocity too; the MeanFlow
student draws its times the same way and uses no teacher. The fourth cell,
consistency training, needs no student of its own: its two choices, one
time and the example's velocity, are each tested by another student.

What losses should we expect? A distilled student's target is a function
of the point and the times, so its loss can approach zero. MeanFlow's
target contains each example's own velocity twice, once as
$\mathbf{u}_{\textrm{ref}}$ and once as the direction of the tangent, and
its loss cannot fall below the variation of that target between examples
at the same point and times.

<a id="few-step-on-the-running-example-1" name="few-step-on-the-running-example-1"></a>

```python
class MLPFlowMap(d2l.TimeMLP):
    """u(x, s, t): a TimeMLP on the start t and the interval t - s."""
    def forward(self, x, s, t):
        return super().forward(x, t, t - s)

slow = (1e-4, 1.0)  # time features of a flow map, whose loss has a d/dt

def consistency_loss(u, x0):  # s = 0, the teacher's velocity
    t = torch.rand(len(x0), device=device)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0),
                              torch.zeros_like(t), t).mean()

def distillation_loss(u, x0):  # s < t, the teacher's velocity
    a, b = torch.rand(2, len(x0), device=device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0), s,
                              t).mean()

def meanflow_loss(u, x0):  # s < t, no teacher
    a, b = torch.rand(2, len(x0), device=device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    return d2l.flow_map_error(u, None, x0, torch.randn_like(x0), s, t).mean()

students = {}
for name, loss in (('consistency', consistency_loss),
                   ('distillation', distillation_loss),
                   ('MeanFlow', meanflow_loss)):
    final = []
    for seed in range(2, 8):
        torch.manual_seed(seed)
        _, students[name, seed], losses = d2l.train_regression(
            MLPFlowMap(256, 3, num_times=2, time_freqs=slow).to(device),
            loss, lambda: mix.sample(512), 20_000, cosine=True)
        final.append(float(losses[-1000:].mean()))
    print(f'{name:>12}, seeds 2 to 7: mean loss of the last 1,000 updates '
          f'{min(final):.3f} to {max(final):.3f}')
```

The distilled students end near zero, about 0.03 for the two-time student
and 0.06 to 0.08 for the consistency student. MeanFlow ends at 76 to 85
over its six runs, about a thousand times the consistency student's loss.
Most of that may be the floor, the disagreement between examples that no
network can remove; the cell does not measure the floor, so the number
says little about the student. MeanFlow runs are judged by their samples, not by their
losses.

All models now start from the 20,000 points of the Euler experiment: the
teacher with fifty Euler steps, the consistency student with one jump or
two with re-noising at $t = 0.5$, the two-time students with one, two or
four jumps. A fresh draw from the mixture shows what a perfect sampler
would print. A row of the table gives the largest error in the three
weights for each run, six for a student in the order of its seeds and one
for the data and the teacher. It then gives, as a range over the runs, the
strays, the samples farther than three standard deviations from every mode
center, and the spread, the mean squared distance of the samples that do
not stray to the center of their mode ([Section 17.1](#sec_diffusion-denoising)).

<a id="few-step-on-the-running-example-2" name="few-step-on-the-running-example-2"></a>

```python
def renoised_sample(u, z):
    """Two evaluations of a one-time map: jump, re-noise to t = 0.5, jump."""
    x = d2l.flow_map_sample(u, z, 1)
    half = torch.full((len(z),), 0.5, device=device)
    return d2l.flow_map_sample(u, lin.sample(x, half, torch.randn_like(x)), 1,
                               t_start=0.5)

def span(values, fmt):
    """'lo-hi' over the runs, or the one value if they print alike."""
    lo, hi = format(min(values), fmt), format(max(values), fmt)
    return lo if lo == hi else f'{lo}-{hi}'

def report(name, xs):
    """Each run's largest weight error; the range of strays and spreads."""
    stats, w_true = [mix.summary(x) for x in xs], mix.weights.tolist()
    err = ' '.join(
        f'{max(abs(w - w0) for w, w0 in zip(s["weights"], w_true)):.3f}'
        for s in stats)
    print(f'{name:>24}  {err:35}  {span([s["stray"] for s in stats], ".1%"):9}'
          f'  {span([s["spread"] for s in stats], ".3f")}')

torch.manual_seed(4)
samples = {'data': [mix.sample(len(z))],
           'teacher, 50 steps': [d2l.flow_map_sample(
               lambda x, s, t: teacher(x, t), z, 50)]}
for (name, seed), u in students.items():
    if name == 'consistency':  # a one-time map re-noises for a second step
        new = {'1': d2l.flow_map_sample(u, z, 1),
               '2 re-noised': renoised_sample(u, z)}
    else:
        new = {str(k): d2l.flow_map_sample(u, z, k) for k in (1, 2, 4)}
    for k, x in new.items():
        samples.setdefault(f'{name}, {k}', []).append(x)
print(f'{"":24}  {"largest weight error, each run":35}  {"stray":9}  spread')
for name, xs in samples.items():
    report(name, xs)
names = ['teacher, 50 steps', 'consistency, 1', 'distillation, 1',
         'MeanFlow, 1']
d2l.scatter_panels([samples[k][0][:2000] for k in names], names,
                   data=mix.sample(2000), size=2.4);
```

After one evaluation every run of every student puts its samples on the
three modes with weights within 0.007 of 0.5/0.3/0.2. A fresh draw of
20,000 points misses by 0.004 to 0.005, so one jump gets the weights right
to within about the noise of sampling, and the distilled two-time student
keeps them that close at two and four jumps. The fresh draw strays about 1%
of the time, the tail of each Gaussian beyond three standard deviations,
and the teacher with fifty steps about 1.5%. Both distilled students stray
about 2% after one evaluation and keep the data's spread, 0.45 to 0.46
against 0.47. A second evaluation brings their strays to the teacher's
level or below, whether it re-noises (1.2% to 1.5%) or jumps again (1.0% to
1.1%). On the mixture re-noising costs nothing these numbers can see; what
the second jump keeps is the pairing of each sample with its noise.
MeanFlow strays about 4% after one jump, and its panel shows a second
defect: the modes are too tight, with a spread of 0.31 to 0.34 after one
jump and 0.35 to 0.40 after two and four. That is also why its four jumps
stray no more often than the data themselves.

The six runs also show where a single run would mislead. The distilled
student's weights stay within 0.006 at two and four jumps in every run.
MeanFlow's do not: after four jumps one or two runs in six end 0.013 to
0.023 off, two to six times the miss of a fresh draw, while the others stay
within 0.010. MeanFlow's weights after several jumps thus depend on the
training run, and one run is no guide to them; the distilled student's do
not.

In this tab the drifting run is the one with seed 6, the fifth column of
the table: 0.023 off after four jumps.

The comparison locates the defect. The two-time students share the
network, the time pairs and the updates and differ only in the velocity
inside the target. Their spreads never overlap: every distilled run lies
more than 0.1 above every MeanFlow run after one jump and at least 0.06
above after two and four, while the six runs of one student span at most
0.013 (distilled) and about 0.04 (MeanFlow). In this experiment, then, the
contraction comes from training on the examples' velocities. Why a noisy
target ends in a map that is too tight rather than a noisy one, the runs do
not say. A student that has learned only part of the correction term of
[Eq. 17.8.3](#eq_diffusion-meanflow) is partly an Euler step, and Euler strides
contract the modes in just this way ([Section 17.5](#sec_diffusion-samplers)), but
that is a plausible reading, not a result. On the mixture a teacher is
worth having: training from data alone saves the teacher's run but leaves
the student a far noisier target to average.

#### Fashion-MNIST <a id="fashion-mnist" name="fashion-mnist"></a>

The image teacher is an unconditional velocity U-Net, `UNet(ch=64)` with
about 1.2 million parameters, trained for 10,000 updates with the slow
time features, since the student starts as a copy of it.
`train_regression` returns a moving average of the weights along with the
trained network, and that averaged network is the teacher.

<a id="few-step-on-images" name="few-step-on-images"></a>

```python
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()

def batch_fn():
    return X[torch.randint(0, len(X), (128,), device=X.device)]

torch.manual_seed(0)
_, teacher, _ = d2l.train_regression(  # the student copies these time features
    d2l.UNet(ch=64, time_freqs=slow).to(X.device),
    d2l.regression_loss(lin, 'velocity'), batch_fn, 10_000)
```

We score 1,000 samples by the Fréchet distance (FD) of
[Section 17.4](#sec_diffusion-images) against 1,000 test images: the distance
between Gaussians fitted to the features that a Fashion-MNIST classifier
extracts from the two sets. It is read against the floor of two disjoint
sets of 1,000 test images.

<a id="few-step-on-images-1" name="few-step-on-images-1"></a>

```python
cnn = d2l.fashion_feature_cnn(X, y)
features = lambda imgs: d2l.fd_features(cnn, imgs)
f_test = features(X_test[:1000])
floor = d2l.fid_score(features(X_test[1000:2000]), f_test)
print(f'floor, 1,000 real images against 1,000 others: FD {floor:.2f}')
```

The student is `UNetFlowMap`, defined above, on a copy of the teacher,
trained with the teacher's velocity and both times free. Half of the pairs
have $s = t$, where the target is the teacher's velocity itself: the
student starts as the teacher, and these pairs are meant to keep it from
forgetting the velocity while it learns to jump. The other half draw
$s < t$ as on the mixture. Starting from trained weights, the student
learns at a rate of $2 \cdot 10^{-4}$ for 5,000 updates of 128 images,
half the teacher's 10,000. We train two students from the same teacher,
with seeds 2 and 3, to see how much of the result belongs to the run.

<a id="few-step-on-images-2" name="few-step-on-images-2"></a>

```python
def student_loss(u, x0):
    a, b = torch.rand(2, len(x0), device=x0.device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    # half the pairs have s = t: the teacher's velocity as target
    s = torch.where(torch.rand(len(x0), device=x0.device) < 0.5, t, s)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0), s,
                              t).mean()

image_students = {}
for seed in (2, 3):
    torch.manual_seed(seed)
    _, image_students[seed], _ = d2l.train_regression(
        d2l.UNetFlowMap(copy.deepcopy(teacher)).to(X.device), student_loss,
        batch_fn, 5_000, lr=2e-4, ema_half_life=500,
        compiled=False)  # jvp through GroupNorm won't compile
```

From the same 1,000 noise images, the teacher takes 1 to 50 Euler steps
and each student 1, 2 or 4 jumps, and we plot FD against the number of
network evaluations. The teacher's single step should land on the mean
image, the pixel version of the mixture's failure, so its FD there should
dwarf every other point.

<a id="few-step-on-images-3" name="few-step-on-images-3"></a>

```python
torch.manual_seed(3)
noise = torch.randn(1000, 1, 28, 28, device=X.device)
velocity = lambda x, s, t: teacher(x, t)
ns_teacher, ns_student = (1, 2, 4, 10, 20, 50), (1, 2, 4)
images = {('teacher', n): d2l.flow_map_sample(velocity, noise, n)
          for n in ns_teacher}
images |= {(f'student {seed}', n): d2l.flow_map_sample(u, noise, n)
           for seed, u in image_students.items() for n in ns_student}
fd = {key: d2l.fid_score(features(x), f_test) for key, x in images.items()}
print('FD at evaluations' + ''.join(f'{n:8d}' for n in ns_teacher))
for name in ['teacher', *(f'student {seed}' for seed in image_students)]:
    print(f'{name:17}' + ''.join(f'{fd[name, n]:8.2f}' for n in ns_teacher
                                 if (name, n) in fd))
d2l.plot([ns_teacher, ns_student, ns_student, [1, 50]],
         [[fd['teacher', n] for n in ns_teacher],
          *[[fd[f'student {seed}', n] for n in ns_student]
            for seed in image_students], [floor, floor]],
         'network evaluations', 'FD', ylim=(0.5, 1e4), xscale='log',
         yscale='log', fmts=('o-', 's-', '^--', 'k:'),
         legend=['teacher, Euler', 'student, seed 2', 'student, seed 3',
                 'floor'], legend_loc='upper right')
```

The teacher's FD falls from about 145 to 170 at one Euler step and about
80 at two, to about 7 at ten and about 2.6 at fifty, against a floor of
about 0.8. The students lie far below this curve at small budgets: one jump
scores 11 to 12, between four and five times the teacher's fifty-step FD,
two jumps nearly twice it, and four 1.4 to 1.5 times, close to what the
teacher reaches in twenty steps. Read across the plot, two jumps of a
student land between the teacher's ten and twenty Euler steps, and one jump
between its four and ten. The two students agree to within a tenth of
their FD at every budget, so these readings hold for either of them.

A distilled student can at best reproduce its teacher's ODE, so its target
is the FD of the teacher's exact ODE, which fifty Euler steps approach from
above, not the floor. How much of the remaining gap is a matter of
training, our runs do not tell. Each student saw 640,000 images; published
students are trained on far more and come much closer to their teachers in
one step (Song et al., 2023; Lu & Song, 2025).

The rows below are drawn from the same eight noise images: the teacher
with fifty and with two Euler steps, and the student with seed 2 with one
and with two jumps.

<a id="few-step-on-images-4" name="few-step-on-images-4"></a>

```python
rows = [('teacher', 50), ('teacher', 2), ('student 2', 1), ('student 2', 2)]
d2l.show_gray(torch.cat([images[r][:8].clamp(-1, 1) for r in rows]), 4, 8);
```

The rows match column by column. Two Euler steps of the teacher draw gray
averages of garments, the mixture's failure in pixels, and in some columns
not even the kind of garment that fifty steps draw. The student, from the
same noise, draws the teacher's garment in almost every column after a
single evaluation. What one jump loses is detail: prints and stripes
smudge, an outline turns ragged here and there, and a few blotches appear.
A second jump brings most columns close to the teacher's fifty steps.

### Distribution Matching <a id="distribution-matching" name="distribution-matching"></a>

A flow map is bounded by the trajectories it learns from: a distilled
student by its teacher's ODE, and a student trained from data alone by how
well it learns the exact field, which on the mixture fell short in the
spread.

The other route trains a one-step generator
$g_{\boldsymbol\theta}(\mathbf{z})$ to match a distribution instead of a
trajectory. Fitted by squared error to a teacher's samples, such a
generator draws averages: a network that cannot reproduce the teacher's
long computation in one pass sees several noise vectors as alike, and
squared error rewards the mean of their images ([Section 16.7](22_chapter_generative-adversarial-networks.md#sec_gan_beyond)).
That section also gave two remedies: a critic against real images
(Sauer et al., 2023), and distribution matching
distillation (Yin et al., 2024), which needs no critic. The
latter noises the generator's samples, $\mathbf{x}_t = (1 - t)\,
g_{\boldsymbol\theta}(\mathbf{z}) + t\, \boldsymbol\epsilon$, and lowers
the Kullback-Leibler divergence of their law $q_{\boldsymbol\theta, t}$
from the noised data $p_t$. Its gradient is

$$
\begin{aligned}
&\nabla_{\boldsymbol\theta} D_{\textrm{KL}}(q_{\boldsymbol\theta, t} \,\|\, p_t) \\
&\qquad = \mathbb{E}\Big[\big(\nabla \log q_{\boldsymbol\theta, t}(\mathbf{x}_t) - \nabla \log p_t(\mathbf{x}_t)\big)^\top \frac{\partial \mathbf{x}_t}{\partial \boldsymbol\theta}\Big].
\end{aligned}
$$

<p align="right">(17.8.5)</p>

<a id="eq_diffusion-dmd-gradient" name="eq_diffusion-dmd-gradient"></a>

The gradient is the student's score minus the teacher's, so a descent step
moves each noised sample toward where the data have more mass than the
student puts there. The teacher supplies $\nabla \log p_t$, since on the
linear path the score is an affine function of the velocity
([Section 17.2](#sec_diffusion-gaussian-paths)), and a second diffusion model,
trained alongside on the student's own samples, supplies
$\nabla \log q_{\boldsymbol\theta, t}$
([Figure: Distribution matching distillation](#fig_diffusion-dmd)). Such a student is bounded by
its teacher's distribution rather than its trajectories; only a loss with
real images in it, a critic as in adversarial distillation or added to
distribution matching (Yin et al., 2024), lets a student
surpass its teacher ([Further Reading](22_chapter_generative-adversarial-networks.md#sec_gan-further-reading)). Neither variant
is trained along trajectories of the ODE, so the generator's sample for a
given noise vector need not be the teacher's, and inversion and editing
through the ODE no longer apply.

![Distribution matching distillation. The student maps noise $\mathbf{z}$ to a sample in one step, and the sample is noised to a time $t$. The frozen teacher supplies the score $\nabla \log p_t$ of the noised data at $\mathbf{x}_t$. A second diffusion model, trained alongside on the student's samples (orange), supplies the score $\nabla \log q_{\boldsymbol\theta, t}$ of the noised samples. The difference of the two scores is the gradient that reaches the student (red).](img/mdl-diffusion-dmd.svg)

<a id="fig_diffusion-dmd" name="fig_diffusion-dmd"></a>

What to pick follows from the budget. At fifty evaluations a teacher with
a good solver needs no second training run. When latency matters, distill
a two-time flow map from the teacher: on Fashion-MNIST two of its jumps
landed between the teacher's ten and twenty Euler steps. Without a teacher,
MeanFlow trains a flow map from data alone, but on the mixture, with the
plain squared error we used, it drew modes that are too tight; the
published recipe reweights the loss
(Exercise [The stop-gradient and the weighting](#ex_few-step-stop-gradient)). Distribution matching, with or without a critic,
also reaches one step, but gives up the map from noise to sample that
inversion and editing need.

Both routes start from the same object: a continuous path along which a
velocity or a score is defined. Neither exists when $\mathbf{x}$ is a
sequence of tokens, the subject of [Section 17.9](#sec_diffusion-discrete).

### Summary <a id="summary-8" name="summary-8"></a>

A single Euler step of the probability-flow ODE from $t = 1$ to $t = 0$ collapses every starting point onto the data mean $\mathbb{E}[\mathbf{x}_0]$ because it follows the initial tangent of a curved trajectory. A flow map $\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ instead predicts the integrated displacement along the ODE trajectory via the average velocity $\bar{\mathbf{u}}$, and differentiating in $t$ yields the Eulerian or MeanFlow identity $\bar{\mathbf{u}} = \mathbf{u}_t - (t - s)\, \frac{d}{dt}\bar{\mathbf{u}}$, which can be trained with a single forward-mode Jacobian-vector product and a stop-gradient target. Pairing the choice of reference velocity $\mathbf{u}_{\textrm{ref}}$ (a pretrained teacher $\hat{\mathbf{u}}$ versus the conditional velocity $\boldsymbol\epsilon - \mathbf{x}_0$) with the time domain ($s = 0$ versus $s \le t$) unifies consistency distillation, consistency training, flow-map distillation, and MeanFlow. On the three-mode mixture and Fashion-MNIST, flow-map distillation from a teacher preserves within-mode spread and matches 10–20 teacher Euler steps in 2–4 student jumps, whereas teacher-free MeanFlow trained with plain squared error on noisy per-example velocities contracts the modes of the mixture.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. <a id="ex_few-step-one-step-mean" name="ex_few-step-one-step-mean"></a>**One and two Euler steps.**
    1. A single step of the deterministic sampler from pure noise to $t = 0$
       returns $\mathbb{E}[\mathbf{x}_0]$ from every start, whatever the
       path ([Section 17.3](#sec_diffusion-integration)). Does the same hold for
       one Euler step in $t$, $\mathbf{x} - \mathbf{u}_1(\mathbf{x})$, on the
       cosine path $\alpha_t = \cos\frac{\pi t}{2}$,
       $\sigma_t = \sin\frac{\pi t}{2}$? What does that step return, and
       why does an Euler step in $t$ depend on the path when a step in
       $\bar\sigma$ does not?
    1. Let the data be the two points $\pm a$ in one dimension, with equal
       probability, on the linear path. Show that
       $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big(a (1 - t) x / t^2\big)$
       and that two Euler steps of length $\tfrac12$ map a start $x$ to
       $a \tanh(a x)$. [Example: Two Points in One Dimension](35_chapter_mdl-dynamics.md#subsec_mdl-fm-two-point) has the exact flow
       of this example.
    1. For $a = 2$, what fraction of the two-step samples lies within $0.1$
       of a data point? Where does the exact flow map $\Phi_{1 \to 0}$ send
       $x$?
1. <a id="ex_few-step-reflow" name="ex_few-step-reflow"></a>[code] **Reflow on the mixture.** ● Reflow (Liu et al., 2022)
   retrains a velocity model on pairs of a noise vector and the sample that
   the current model produces from it.
    1. Draw 20,000 noise vectors, integrate the teacher of this section with
       fifty Euler steps, and train a new `TimeMLP` on the pairs with the
       velocity loss and the teacher's settings.
    1. Report the weights and strays of the new model at 1, 2, 4 and 10
       Euler steps, and the mean distance of its fifty-step trajectories
       from their chords, next to the same quantities for the teacher.
    1. Which of the teacher's errors does reflow remove, which does it
       inherit, and which does it add? What would a second round do to each?
1. <a id="ex_few-step-lagrangian" name="ex_few-step-lagrangian"></a>**The Lagrangian loss.** ● Boffi et al. (2025)
   train flow maps with the Lagrangian identity.
    1. Substitute [Eq. 17.8.1](#eq_diffusion-flow-map) into $\partial_s
       \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$
       and derive an identity for $\bar{\mathbf{u}}$ that involves the
       velocity at the output of the jump.
    1. Why can the conditional velocity $\boldsymbol\epsilon - \mathbf{x}_0$
       not serve in this identity, so that a velocity model is needed? Show
       that the flow map's own velocity $\bar{\mathbf{u}}(\cdot, s, s)$ can
       serve, so that one network trains itself.
    1. [code] Train such a student on the mixture and compare it with the
       MeanFlow student in strays and in training cost per step.
1. <a id="ex_few-step-stop-gradient" name="ex_few-step-stop-gradient"></a>[code] **The stop-gradient and the weighting.** Two details of
   [Eq. 17.8.4](#eq_diffusion-flow-map-loss) decide what its minimizer is.
    1. Copy `flow_map_error` into a cell and remove the stop-gradient on
       the target. Train the MeanFlow student on the mixture with this loss
       and report its one-step weights, strays and spread. Write out the
       gradient of the loss with the target differentiated, and identify
       the term that the stop-gradient removes. What can the network change
       to lower this loss without satisfying [Eq. 17.8.3](#eq_diffusion-meanflow)?
    1. Song et al. compute the target with a moving average of the
       student's weights instead. Implement this with `d2l.EMA` and compare.
    1. MeanFlow's ImageNet recipe (Geng et al., 2025) divides
       each example's squared error $e$ by $e + c$, held fixed, with a small
       $c$, so that the gradient is that of $\log(e + c)$. Squared error is
       minimized by the conditional mean of the target; near which value
       does the weighted loss put its minimizer? Without a teacher the
       targets at a noisy point of the mixture spread over the three modes:
       predict the mode weights of one-jump samples, then train the MeanFlow
       student with this weight and $c = 10^{-3}$ and check.
    1. On a $28 \times 28$ image, $e$ sums 784 squared errors. Argue that
       it then varies far less between examples at the same $(s, t)$ than
       in two dimensions, so that the weight acts mostly as a weighting
       across times. What does the experiment on the mixture tell you about
       the recipe on images, and what does it not?
1. <a id="ex_few-step-guided-student" name="ex_few-step-guided-student"></a>[code] **A guided student.** ● Classifier-free guidance, as in
   [Classifier-Free Guidance](#subsec_diffusion-images-guided), evaluates the network twice
   per step. Meng et al. (2023) distill the guided velocity
   into one network, which halves the cost of every step before the number
   of steps is reduced. Train the class-conditional U-Net of
   [Section 17.4](#sec_diffusion-images) with `time_freqs=slow`, as this section's
   image teacher was trained, and distill it into a two-time student whose reference
   velocity $\mathbf{u}_{\textrm{ref}}$ is the guided velocity
   $\tilde{\mathbf{u}}$, `d2l.cfg(teacher, c, 2.0)`, for random labels $c$,
   with the label as an input of the student.
    1. Compare the FD and the agreement of the predicted class with the
       requested one for the teacher with fifty guided Euler steps and the
       student with one, two and four jumps.
    1. How many network evaluations does each sample cost in each case?
    1. Meng et al. also give the student the guidance strength as an input.
       How would you draw the strengths during training, and what does the
       student then offer that a student distilled at $\gamma = 2$ does not?
1. <a id="ex_few-step-matching-noised" name="ex_few-step-matching-noised"></a>**Matching noised distributions.** ● Distribution matching distillation
   (Yin et al., 2024) trains a one-step generator
   $\mathbf{x} = g_{\boldsymbol\theta}(\mathbf{z})$ along the gradient
   [Eq. 17.8.5](#eq_diffusion-dmd-gradient), where $q_{\boldsymbol\theta, t}$ is
   the law of the noised samples $\mathbf{x}_t$.
    1. Derive [Eq. 17.8.5](#eq_diffusion-dmd-gradient). Why does the term from
       the dependence of $q_{\boldsymbol\theta, t}$ itself on
       $\boldsymbol\theta$ vanish?
    1. In one dimension, let the generator be $m + b z$ with $b > 0$ and
       the data $\mathcal{N}(\mu, v)$. Write
       $D_{\textrm{KL}}(q_t \,\|\, p_t)$ on the linear path in closed form,
       and show that $m = \mu$, $b^2 = v$ is its only minimizer at every
       $t < 1$.
    1. Let the data be $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$.
       Evaluate $D_{\textrm{KL}}(q_t \,\|\, p_t)$ by quadrature on a grid of
       $(m, b)$ at $t \in \{0.1, 0.3, 0.5, 0.9\}$, and locate the minimizer
       at each $t$. Why is the minimum near $\log 2$ at small $t$? Relate the
       result to mode dropping in GANs ([Mode Dropping](22_chapter_generative-adversarial-networks.md#subsec_gan_mode_dropping))
       and to the merging of modes under noise (Exercise
       [Mode merging](35_chapter_mdl-dynamics.md#ex_mdl-fokker-planck-probability-flow-mode-merging) of [Section 38.5](35_chapter_mdl-dynamics.md#sec_mdl-fokker-planck-probability-flow)).
       What does a weighting of the levels toward large $t$ gain for a
       Gaussian generator, and what can no weighting gain for it?

[Discussions](https://d2l.discourse.group/t/36893)

## Discrete Diffusion <a id="sec_diffusion-discrete" name="sec_diffusion-discrete"></a>

Every model in the preceding sections relied on adding Gaussian noise to continuous vectors: points in $\mathbb{R}^2$, pixel intensities, or autoencoder latents. Discrete sequences such as text tokens, source code, or quantized image tokens cannot be perturbed by small additive real numbers. While autoregressive models ([Section 11.2](17_chapter_transformers.md#sec_gpt)) generate $L$ tokens in $L$ sequential forward passes from left to right, discrete diffusion models generate multiple tokens in parallel per network evaluation with bidirectional context.

To define diffusion on a finite vocabulary, Hoogeboom et al. (2021) and Austin et al. (2021) replaced Gaussian perturbation with a discrete-state Markov chain governed by transition matrices $\mathbf{Q}_t$. On text and discrete codes, the most effective corruption process is the *absorbing (masking) kernel*, which independently replaces tokens with a mask symbol $[\textrm{M}]$ until the sequence is completely erased. Under this absorbing chain, the variational lower bound of [Section 17.6](#sec_diffusion-design-space) simplifies to a weighted masked cross-entropy objective (Sahoo et al., 2024; Shi et al., 2024). In this section we derive the absorbing Markov chain and its variational bound, analyze the independence error incurred when unmasking multiple tokens in parallel on a quantized two-token version of the three-mode mixture and on binary Fashion-MNIST images, and connect masked diffusion to autoregressive and masked language models ([Section 11.4](17_chapter_transformers.md#sec_transformer) and [Section 11.2](17_chapter_transformers.md#sec_gpt)).

<a id="discrete-diffusion" name="discrete-diffusion"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="discrete-diffusion-1" name="discrete-diffusion-1"></a>

```python
from scipy.special import ndtr, xlogy
```

<a id="discrete-diffusion-2" name="discrete-diffusion-2"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

### Corrupting Tokens <a id="corrupting-tokens" name="corrupting-tokens"></a>

We ask of a forward process for tokens what the Gaussian chain of
[Section 17.2](#sec_diffusion-gaussian-paths) provided: marginals and posteriors
in closed form, and an end state that carries no information about the
data.

#### Transition Matrices <a id="transition-matrices" name="transition-matrices"></a>

First a change of notation. To match the papers on discrete diffusion,
$t = 1, \ldots, T$ is now an integer that counts steps, the role $k$
played for the Gaussian chain. The network still receives $t/T$, the time
on the chapter's clock.

Let a token take one of $K$ values, written as a one-hot row vector
$\mathbf{x} \in \{0, 1\}^K$. Noise for a token is a random change of its
value, given by *transition matrices* $\mathbf{Q}_t \in [0, 1]^{K \times K}$
whose rows sum to one: $[\mathbf{Q}_t]_{ij}$ is the probability of moving
from value $i$ to value $j$ at step $t$. These are
the row-stochastic matrices of Markov chain Monte Carlo
([Markov Chain Monte Carlo](33_chapter_mdl-probability-statistics.md#sec_mdl-bayes-mcmc)): a distribution is a row vector, multiplied
by $\mathbf{Q}_t$ from the right. Hence

$$
q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathrm{Cat}(\mathbf{x}_t;\ \mathbf{x}_{t-1} \mathbf{Q}_t),
$$

<p align="right">(17.9.1)</p>

<a id="eq_diffusion-discrete-forward" name="eq_diffusion-discrete-forward"></a>

where $\mathrm{Cat}(\mathbf{x}; \mathbf{p})$ is the categorical
distribution with probability vector $\mathbf{p}$, here the row of
$\mathbf{Q}_t$ selected by the current value. A sequence of $L$ tokens is
corrupted by running the chain at every position independently. Composing
two transitions multiplies their matrices, so by induction on $t$ the
marginal after $t$ steps is

$$
q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathrm{Cat}(\mathbf{x}_t;\ \mathbf{x}_0 \bar{\mathbf{Q}}_t),
\qquad \bar{\mathbf{Q}}_t = \mathbf{Q}_1 \mathbf{Q}_2 \cdots \mathbf{Q}_t.
$$

<p align="right">(17.9.2)</p>

<a id="eq_diffusion-discrete-marginal" name="eq_diffusion-discrete-marginal"></a>

The posterior of one step given both of its ends follows from Bayes' rule
and the Markov property,

$$
\begin{aligned}
q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)
&= \frac{q(\mathbf{x}_t \mid \mathbf{x}_{t-1})\, q(\mathbf{x}_{t-1} \mid \mathbf{x}_0)}{q(\mathbf{x}_t \mid \mathbf{x}_0)} \\
&= \mathrm{Cat}\!\left(\mathbf{x}_{t-1};\ \frac{\mathbf{x}_t \mathbf{Q}_t^\top \odot \mathbf{x}_0 \bar{\mathbf{Q}}_{t-1}}{\mathbf{x}_0 \bar{\mathbf{Q}}_t \mathbf{x}_t^\top}\right),
\end{aligned}
$$

<p align="right">(17.9.3)</p>

<a id="eq_diffusion-discrete-posterior" name="eq_diffusion-discrete-posterior"></a>

where $\odot$ is the elementwise product: each possible predecessor is
weighted by its probability given the start and by its probability of
leading to the observed $\mathbf{x}_t$.

A binary token that flips with probability $0.1$ at every step shows the
posterior at work. Here
$\mathbf{Q}_1 = \mathbf{Q}_2 = \left(\begin{smallmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{smallmatrix}\right)$.
Start from the first value, $\mathbf{x}_0 = (1, 0)$, and suppose that
after two steps the token shows the second value, $\mathbf{x}_2 = (0, 1)$.
This happens with probability $0.9 \cdot 0.1 + 0.1 \cdot 0.9 = 0.18$, the
denominator. For the middle state,
$\mathbf{x}_2 \mathbf{Q}_2^\top = (0.1, 0.9)$ and
$\mathbf{x}_0 \bar{\mathbf{Q}}_1 = (0.9, 0.1)$. Their elementwise product
is $(0.09, 0.09)$, and dividing by $0.18$ gives $(1/2, 1/2)$. The token
flipped once, and given both ends the flip is equally likely to have
happened at the first step or at the second.

#### The Absorbing Kernel <a id="the-absorbing-kernel" name="the-absorbing-kernel"></a>

The bound needs a closed form for $\bar{\mathbf{Q}}_t$, and the sampler a
known starting state. The *absorbing kernel* of
Austin et al. (2021) provides both. It enlarges the vocabulary by
one value, the *mask* $[\textrm{M}]$, and moves each token there with
probability $\beta_t$ at step $t$; a masked token stays masked:

$$
\mathbf{Q}_t = (1 - \beta_t)\, \mathbf{I} + \beta_t\, \mathbf{1} \mathbf{e}_{\textrm{M}}^\top,
$$

<p align="right">(17.9.4)</p>

<a id="eq_diffusion-absorbing-kernel" name="eq_diffusion-absorbing-kernel"></a>

with $\mathbf{1}$ the all-ones column vector and $\mathbf{e}_{\textrm{M}}$
the one-hot column vector of the mask, so that every row of
$\mathbf{1} \mathbf{e}_{\textrm{M}}^\top$ puts all its mass on the mask.

Products of such matrices collapse. Write
$\mathbf{P} = \mathbf{1} \mathbf{e}_{\textrm{M}}^\top$. Since
$\mathbf{e}_{\textrm{M}}^\top \mathbf{1} = 1$, we have
$\mathbf{P}^2 = \mathbf{P}$, and therefore
$(a\mathbf{I} + b\mathbf{P})(c\mathbf{I} + d\mathbf{P}) = ac\, \mathbf{I} + (ad + bc + bd)\, \mathbf{P}$.
When $a + b = c + d = 1$ the second coefficient equals $1 - ac$, so the
coefficient of $\mathbf{I}$ multiplies along the chain. Let
$\bar{\alpha}_t = \prod_{s \leq t} (1 - \beta_s)$, the same product as for
the Gaussian chain of [Section 17.2](#sec_diffusion-gaussian-paths). There it was
the squared weight of the clean point; here it has a more direct meaning,
the probability that a token survives $t$ steps without being masked. Then

$$
\bar{\mathbf{Q}}_t = \bar{\alpha}_t\, \mathbf{I} + (1 - \bar{\alpha}_t)\, \mathbf{1}\mathbf{e}_{\textrm{M}}^\top.
$$

<p align="right">(17.9.5)</p>

<a id="eq_diffusion-discrete-qbar" name="eq_diffusion-discrete-qbar"></a>

The chain never confuses one token with another; it only erases. A
schedule with $\bar{\alpha}_T = 0$ ends at the fully masked sequence
([Figure: The absorbing chain on nine tokens](#fig_diffusion-masking)), which carries no information about the
data, as the Gaussian chain ends at pure noise. The other common choice, the
*uniform kernel*, resamples a token uniformly from the vocabulary
(Hoogeboom et al., 2021) (Exercise
[The uniform kernel](#ex_discrete-diffusion-uniform-kernel)).

![The absorbing chain on nine tokens. Forward, each token is independently replaced by the mask (drawn as ?) with probability $\beta_t$ per step and stays masked; after $T$ steps every token is masked. Reverse, the model predicts masked tokens from the partially masked sequence, and a revealed token is never changed.](img/mdl-diffusion-masking.svg)

<a id="fig_diffusion-masking" name="fig_diffusion-masking"></a>

We use the absorbing kernel from now on. It gave the best likelihoods on
text in the comparisons of Austin et al., and its posterior is as simple
as a posterior can be. It also gives something up. In reverse the chain
only reveals, so the sampler commits to every token it writes, just as a
left-to-right model does. Chains that resample tokens, such as the uniform
kernel, and samplers that mask revealed tokens again, such as ReMDM
(Wang et al., 2025), can revise an early mistake
([Further Reading](#sec_diffusion-further-reading)).

### The Masked Bound <a id="the-masked-bound" name="the-masked-bound"></a>

To train a reverse chain we need a loss, and the variational bound of
[Section 17.6](#sec_diffusion-design-space) offers one.

#### The Same Bound, a Different Target <a id="the-same-bound-a-different-target" name="the-same-bound-a-different-target"></a>

The reverse model is a Markov chain
$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$, started from
the all-mask sequence. [Section 17.6](#sec_diffusion-design-space) bounded the
negative log-likelihood of such a chain by

$$
\begin{aligned}
-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0) \leq L_{\textrm{VLB}}
&= D_{\textrm{KL}}\big(q(\mathbf{x}_T \mid \mathbf{x}_0)\, \|\, p(\mathbf{x}_T)\big) \\
&\quad + \sum_{t=2}^{T} \mathbb{E}_q\Big[D_{\textrm{KL}}\big(q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)\, \|\, p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)\big)\Big] \\
&\quad + \mathbb{E}_q\big[-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0 \mid \mathbf{x}_1)\big].
\end{aligned}
$$

This is the negative of the evidence lower bound of
[Section 36.7](33_chapter_mdl-probability-statistics.md#sec_mdl-latent-em-elbo), with the forward chain as the
variational distribution. Its derivation used only the Markov property and Bayes' rule, so it holds for tokens as it stands.

What changes is the target. For Gaussian noise the network predicted the
noise, the velocity or the clean point, each an affine function of one
posterior mean $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$
([Section 17.1](#sec_diffusion-denoising)). For a one-hot token that posterior
mean is the vector of probabilities of the values the clean token might
have, so predicting that distribution is the discrete form of the
denoiser the chapter started from. Following
Austin et al. (2021), the network outputs, for each position
$i$, a distribution
$p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ over the clean
values given the whole corrupted sequence, and the reverse transition
averages the true posterior over this prediction,

$$
p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)
= \sum_{\hat{\mathbf{x}}_0} q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \hat{\mathbf{x}}_0)\, p_{\boldsymbol{\theta}}(\hat{\mathbf{x}}_0 \mid \mathbf{x}_t),
$$

<p align="right">(17.9.6)</p>

<a id="eq_diffusion-x0-parameterization" name="eq_diffusion-x0-parameterization"></a>

position by position, with the prediction at an unmasked position taken
to be the observed token. For a single token, a perfect prediction makes
this the true reverse transition (Exercise
[Two reverse parameterizations](#ex_discrete-diffusion-two-forms)a). For a sequence it falls short
in one respect: positions that revert in the same step are drawn
independently of one another, whereas the true reverse transition draws
them jointly. Much of this section is about what that shortfall costs.

#### The Posterior of the Absorbing Chain <a id="the-posterior-of-the-absorbing-chain" name="the-posterior-of-the-absorbing-chain"></a>

**Proposition (posterior of the absorbing chain).** *Under the absorbing
kernel with $\beta_1 > 0$, so that $\bar{\alpha}_t < 1$ for every
$t \geq 1$, consider one position with clean value $\mathbf{x}_0 \neq [\textrm{M}]$.
If $\mathbf{x}_t = \mathbf{x}_0$, then $\mathbf{x}_{t-1} = \mathbf{x}_0$
with probability one. If $\mathbf{x}_t = [\textrm{M}]$, then*

$$
\begin{aligned}
q(\mathbf{x}_{t-1} = \mathbf{x}_0 \mid \mathbf{x}_t = [\textrm{M}], \mathbf{x}_0) &= \frac{\bar{\alpha}_{t-1} - \bar{\alpha}_t}{1 - \bar{\alpha}_t}, \\
q(\mathbf{x}_{t-1} = [\textrm{M}] \mid \mathbf{x}_t = [\textrm{M}], \mathbf{x}_0) &= \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t},
\end{aligned}
$$

<p align="right">(17.9.7)</p>

<a id="eq_diffusion-masked-posterior" name="eq_diffusion-masked-posterior"></a>

*and no other value has positive probability.*

**Proof.** Evaluate [Eq. 17.9.3](#eq_diffusion-discrete-posterior) with
[Eq. 17.9.4](#eq_diffusion-absorbing-kernel) and
[Eq. 17.9.5](#eq_diffusion-discrete-qbar). The vector
$\mathbf{x}_0 \bar{\mathbf{Q}}_{t-1}$ puts mass $\bar{\alpha}_{t-1}$ on
$\mathbf{x}_0$ and $1 - \bar{\alpha}_{t-1}$ on the mask, so only these two
predecessors are possible. If $\mathbf{x}_t = \mathbf{x}_0$, the vector
$\mathbf{x}_t \mathbf{Q}_t^\top$ has the entry $1 - \beta_t$ at
$\mathbf{x}_0$ and the entry $0$ at the mask, because a mask never returns
to a token, and the posterior is a point mass. If
$\mathbf{x}_t = [\textrm{M}]$, the entries are $\beta_t$ at
$\mathbf{x}_0$ and $1$ at the mask, so the unnormalized posterior is
$\bar{\alpha}_{t-1}\beta_t$ on $\mathbf{x}_0$ and $1 - \bar{\alpha}_{t-1}$
on the mask. Their sum, $1 - \bar{\alpha}_{t-1}(1 - \beta_t) = 1 - \bar{\alpha}_t$,
is the denominator $q(\mathbf{x}_t = [\textrm{M}] \mid \mathbf{x}_0)$, and
$\bar{\alpha}_{t-1}\beta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$.
$\blacksquare$

One step back, a masked token either stays masked or reverts to its clean
value. The reverse model [Eq. 17.9.6](#eq_diffusion-x0-parameterization)
therefore copies the unmasked positions of $\mathbf{x}_t$ and replaces each
masked one, independently, by a draw from
$p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ with the
probability of reverting.

#### A Weighted Cross-Entropy <a id="subsec_diffusion-masked-ce" name="subsec_diffusion-masked-ce"></a>

The reverse model copies what is visible and fills only masks, so only the
masked positions can cost anything in the bound. The next result, found in
this form by Sahoo et al. (2024) and
Shi et al. (2024), is the central one of the section: what
they cost is a cross-entropy.

**Proposition (masked diffusion bound).** *For the absorbing kernel with
$\bar{\alpha}_0 = 1$, $\bar{\alpha}_t < 1$ for $t \geq 1$, and
$\bar{\alpha}_T = 0$, and the reverse model just described,*

$$
\begin{aligned}
L_{\textrm{VLB}}
&= \sum_{t=1}^{T} \frac{\bar{\alpha}_{t-1} - \bar{\alpha}_t}{1 - \bar{\alpha}_t}\;
\mathbb{E}_{q(\mathbf{x}_t \mid \mathbf{x}_0)}\Big[ \sum_{i \,:\, \mathbf{x}_t^i = [\textrm{M}]} -\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t) \Big].
\end{aligned}
$$

<p align="right">(17.9.8)</p>

<a id="eq_diffusion-masked-loss" name="eq_diffusion-masked-loss"></a>

**Proof.** The prior term vanishes: $\bar{\alpha}_T = 0$ makes
$q(\mathbf{x}_T \mid \mathbf{x}_0)$ the point mass on the all-mask
sequence, which is also $p(\mathbf{x}_T)$. Both
$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ and
$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ factorize
over positions, so each divergence is a sum of per-position divergences.
At an unmasked position both distributions are the same point mass and
the divergence is zero. At a masked position write
$w_t = (\bar{\alpha}_{t-1} - \bar{\alpha}_t) / (1 - \bar{\alpha}_t)$. The
true posterior puts $1 - w_t$ on the mask and $w_t$ on $\mathbf{x}_0^i$;
the model puts $1 - w_t$ on the mask and
$w_t\, p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ on the tokens;
hence

$$
\begin{aligned}
D_{\textrm{KL}}
&= (1 - w_t) \log \frac{1 - w_t}{1 - w_t}
+ w_t \log \frac{w_t}{w_t\, p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)} \\
&= -w_t \log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t).
\end{aligned}
$$

This accounts for $t = 2, \ldots, T$. The reconstruction term is
$\mathbb{E}[-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0 \mid \mathbf{x}_1)]$.
Since $w_1 = (1 - \bar{\alpha}_1)/(1 - \bar{\alpha}_1) = 1$, the model
replaces every position masked at step $1$ by a draw from
$p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_1)$ and copies the rest, so
this term equals the sum of
$-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_1)$ over the
masked positions, which is the $t = 1$ term of the sum. $\blacksquare$

This is the loss of a masked language model with two changes: the
masking rate ranges over all levels from nothing to everything instead of
staying at one value, and each level carries its own weight. Divided by
$\log 2$ and the number of tokens, the bound is a code length in bits per
token ([Section 37.2](34_chapter_mdl-information-theory.md#sec_mdl-coding-compression)), the unit in which we will
read it on images.

Under the *linear schedule* $\bar{\alpha}_t = 1 - t/T$, a fraction $t/T$
of the tokens is masked at step $t$, and $w_t = (1/T)/(t/T) = 1/t$. An
error on a heavily masked sequence counts less than the same error on a
lightly masked one. Since the number of masked positions grows in
proportion to $t$, every step carries the same expected weighted count of
masked positions, $L/T$ for $L$ tokens; the steps differ only in how hard
their masked tokens are to predict.

The sum is also a Riemann sum. Write
$\ell(\mathbf{x}_0, \mathbf{x})$ for the cross-entropy on the masked
positions of $\mathbf{x}$, the inner sum of
[Eq. 17.9.8](#eq_diffusion-masked-loss), and let $T \to \infty$ with
$\bar{\alpha}_t = \bar{\alpha}(t/T)$ for a decreasing function on the
chapter's clock, data at time $0$ and the all-mask sequence at time $1$.
Since $t$ now counts steps, we write $\tau = t/T$ for the time. Then
$w_t \approx -\bar{\alpha}'(\tau)/(T(1 - \bar{\alpha}(\tau)))$. Its factor
$1/T$ is the width $d\tau$ of one step, so the bound tends to

$$
\int_0^1 \frac{-\bar{\alpha}'(\tau)}{1 - \bar{\alpha}(\tau)}\, \mathbb{E}\big[\ell(\mathbf{x}_0, \mathbf{x}_\tau)\big]\, d\tau .
$$

Now substitute the masking probability $u = 1 - \bar{\alpha}(\tau)$ (in
this section $u$ is a probability, not a velocity). Since
$du = -\bar{\alpha}'(\tau)\, d\tau$, the integral becomes

$$
\int_0^1 \frac{1}{u}\, \mathbb{E}_u\big[\ell(\mathbf{x}_0, \mathbf{x})\big]\, du,
$$

where $\mathbb{E}_u$ masks each token independently with probability $u$.
For a network told the masking probability rather than the time, the
limit does not depend on the schedule, the discrete counterpart of the
schedule invariance of the Gaussian bound
([Section 17.6](#sec_diffusion-design-space))
(Kingma et al., 2021).

In fact the best network needs neither. Which positions are masked is
decided by coin flips that never look at the tokens. Once the input shows
which positions are masked and what the others hold, the time adds nothing
about the hidden tokens. The best prediction at a masked position, the
conditional of its token given the visible ones, therefore does not depend
on the time at all (Ou et al., 2025) (Exercise
[Time-agnostic predictions](#ex_discrete-diffusion-time-agnostic)).

Readers of recent papers will meet this limit in another form: a
*continuous-time Markov chain* that masks each surviving token at the rate
$-\bar{\alpha}'(\tau)/\bar{\alpha}(\tau)$
(Campbell et al., 2022), reversed with the help of ratios
of probabilities between sequences that differ in one token
(Lou et al., 2024). For the absorbing kernel such a ratio is a
known function of time times the clean conditional our network predicts
(Ou et al., 2025), so both views train the same object.

The function `masked_loss` estimates the bound with one step $t$ per
sequence, given the schedule `alpha_bar` (the values
$\bar{\alpha}_0, \ldots, \bar{\alpha}_T$) and the index `mask_id` of the mask; the
factor $T$ makes a uniformly drawn step unbiased for the sum over steps.
The sum runs over every axis after the first, so pairs of tokens and
images share the function. Our networks still receive $t/T$, to keep the
chapter's interfaces; Exercise [Time-agnostic predictions](#ex_discrete-diffusion-time-agnostic)
measures how little the trained pair model uses it.

<a id="discrete-diffusion-a-weighted-cross-entropy" name="discrete-diffusion-a-weighted-cross-entropy"></a>

```python
def masked_loss(model, x0, t, alpha_bar, mask_id):
    """One-draw estimate of the masked bound per sequence, in nats."""
    T = len(alpha_bar) - 1
    shape = (-1,) + (1,) * (x0.dim() - 1)      # broadcast over positions
    masked = (torch.rand(x0.shape, device=x0.device)
              < (1 - alpha_bar[t]).view(shape))  # with prob. 1 - abar_t
    logits = model(torch.where(masked, mask_id, x0), t / T)
    nll = -torch.log_softmax(logits, -1).gather(-1, x0[..., None])[..., 0]
    w = (alpha_bar[t - 1] - alpha_bar[t]) / (1 - alpha_bar[t])  # 1/t if linear
    return (T * w.view(shape) * nll * masked).flatten(1).sum(1)
```

### Sampling by Unmasking <a id="sampling-by-unmasking" name="sampling-by-unmasking"></a>

A trained network gives a distribution at every masked position.
Generation must decide which positions to fill, and when.

#### Parallel Reveals and the Independence Error <a id="parallel-reveals-and-the-independence-error" name="parallel-reveals-and-the-independence-error"></a>

Generation starts from the all-mask sequence. At step $t$, one forward
pass yields $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ at every
masked position; each masked position draws a candidate token and accepts
it with probability $w_t$. As with the Gaussian samplers of
[Section 17.5](#sec_diffusion-samplers), we would rather not spend $T$ network
evaluations, so we choose levels $T = t_0 > t_1 > \cdots > t_S = 0$ and
jump between them. Skipping levels composes kernels, and by the collapse
shown above a product of absorbing kernels is again absorbing. The coarser
chain therefore has the marginals [Eq. 17.9.5](#eq_diffusion-discrete-qbar) at
its levels, and the proposition applies to it unchanged: the function
`unmask` jumps from $t_k$ to $t_{k+1}$ by revealing each masked token
with probability
$(\bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}) / (1 - \bar{\alpha}_{t_k})$.

The reveal decisions never look at the network, so we can say in advance
when each token appears. The probabilities of staying masked,
$(1 - \bar{\alpha}_{t_{k+1}})/(1 - \bar{\alpha}_{t_k})$, multiply along
the jumps and telescope: a token is still masked at level $t_k$ with
probability $1 - \bar{\alpha}_{t_k}$, as under the forward chain. It is
therefore revealed in jump $k$, for $k = 0, \ldots, S - 1$, with
probability
$\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$, independently of
the other positions.

<a id="discrete-diffusion-parallel-reveals-and-the-independence-error" name="discrete-diffusion-parallel-reveals-and-the-independence-error"></a>

```python
@torch.inference_mode()
def unmask(model, shape, steps, alpha_bar, mask_id):
    """Reveal tokens from the all-mask state in `steps` jumps."""
    T = len(alpha_bar) - 1
    levels = torch.linspace(T, 0, steps + 1).round().long().tolist()
    z = torch.full(shape, mask_id, device=alpha_bar.device)
    for t, s in zip(levels[:-1], levels[1:]):
        logits = model(z, torch.full(shape[:1], t / T, device=z.device))
        draw = torch.distributions.Categorical(logits=logits).sample()
        p = (alpha_bar[s] - alpha_bar[t]) / (1 - alpha_bar[t])  # reveal prob.
        reveal = (z == mask_id) & (torch.rand(shape, device=z.device) < p)
        z = torch.where(reveal, draw, z)
    return z
```

The network's prediction is a product over positions. Tokens revealed in
the same jump are therefore drawn independently of one another, each from
its own predicted distribution, while tokens revealed in different jumps
are drawn one after another, each conditioned on those already revealed.
What does this independence cost? Let us start with the smallest case in
which it can cost anything: two tokens.

The chapter's running example supplies them. It is the mixture of three
Gaussians in the plane with means $(-2.5, -1.5)$, $(2.5, -1.5)$ and
$(0, 2.5)$, weights $0.5$, $0.3$ and $0.2$, and standard deviation $0.5$
([Section 17.1](#sec_diffusion-denoising)). Quantizing the plane onto a
$32 \times 32$ grid over $[-5, 5]^2$ turns each sample into a pair of
tokens, the indices of its cell along the two axes. The table $p$ of the
pairs has three blobs, one per mode. Its marginals $p^1$ and $p^2$ have
three bumps along the first axis but only two along the second, since two
modes share a height. The product of the marginals, $p^1 \otimes p^2$,
draws the two tokens independently and puts a blob at every crossing of a
bump of one with a bump of the other: six blobs, three of them where no
data lie.

Now take an *exact* network, whose prediction at each masked position is
the true conditional of that token given the unmasked ones. With $S$
equal jumps under the linear schedule, $\Delta_k = 1/S$ for every jump,
so both tokens are revealed in the same jump with probability
$S \cdot (1/S)^2 = 1/S$, and in that event the pair comes from
$p^1 \otimes p^2$. Otherwise one token is drawn from its marginal and the
other later from its conditional, and the pair comes from $p$. The
sampler draws from the mixture

$$
\left(1 - \tfrac{1}{S}\right) p + \tfrac{1}{S}\, p^1 \otimes p^2 .
$$

In total variation, half the summed absolute difference of two
probability tables, this mixture lies $\mathrm{TV}(p^1 \otimes p^2, p)/S$
from $p$. The error falls as one over the number of steps and grows with
the dependence between the tokens.

We can predict the one-step error before computing anything. The three
phantom blobs of the product receive
$0.5 \cdot 0.2 + 0.3 \cdot 0.2 + 0.2 \cdot 0.8 = 0.32$ of the mass, and if
no blobs overlapped this would be the total variation. Cell probabilities
factorize into one-dimensional Gaussian integrals, so the cell below
computes $p$ exactly, with its entropy, the mutual information of the two
tokens, and the error of an exact network's sampler for four step counts.

<a id="discrete-diffusion-parallel-reveals-and-the-independence-error-2" name="discrete-diffusion-parallel-reveals-and-the-independence-error-2"></a>

```python
mix = d2l.GaussianMixture.three_modes()
means, weights = np.float64(mix.means), np.float64(mix.weights)
K, T = 32, 32                 # vocabulary of each token; number of steps
edges = np.linspace(-5, 5, K + 1)
cdf = ndtr((edges - means[:, :, None]) / mix.std)  # (modes, axes, K + 1)
cdf[:, :, 0], cdf[:, :, -1] = 0, 1      # edge cells extend to infinity
cell = np.diff(cdf, axis=2)             # mass of each cell, per mode, axis
table = np.einsum('m,mi,mj->ij', weights, cell[:, 0], cell[:, 1])
p1, p2 = table.sum(1), table.sum(0)     # marginals of the two tokens
product = np.outer(p1, p2)
H = lambda p: -xlogy(p, p).sum()        # entropy in nats
tv = lambda p, q: np.abs(p - q).sum() / 2
mutual = H(p1) + H(p2) - H(table)
print(f'entropy {H(table):.3f} nats, mutual information {mutual:.3f} nats')
for S in (1, 2, 8, 32):
    print(f'{S:>2} steps, exact network: TV {tv(product, table) / S:.3f}')
```

The one-step sampler misplaces $0.314$ of the mass, a little less than
the predicted $0.32$ because neighboring blobs overlap slightly, and
thirty-two steps bring the error down to $0.010$.

#### Confidence-Ordered Reveals <a id="confidence-ordered-reveals" name="confidence-ordered-reveals"></a>

Many practical samplers do not reveal at random. MaskGIT
(Chang et al., 2022) and the diffusion language model LLaDA
(Nie et al., 2025) draw a candidate at every masked position,
keep the candidates that are most probable under their own predicted
distributions, and mask the others again. This *confidence remasking*
chooses which tokens to reveal from the values it has drawn. Is that
better than a random order? The two-token table answers without any
training. For two tokens, confidence remasking draws both from their
marginals, $A \sim p^1$ and $B \sim p^2$, keeps the draw that is more
probable under its own marginal, and redraws the other from its
conditional given the kept one. Its output table is

$$
\begin{aligned}
q(a, b) &= p^1(a)\, P\big(p^2(B) \leq p^1(a)\big)\, p(b \mid a) \\
&\quad + p^2(b)\, P\big(p^1(A) < p^2(b)\big)\, p(a \mid b),
\end{aligned}
$$

where the first term keeps the draw $a$ of the first token and the second
keeps the draw $b$ of the second. The cell compares this table with those
of one step, two random jumps, and a fixed order (first token from its
marginal, second from its conditional).

<a id="discrete-diffusion-diffusion-language-models-in-practice" name="discrete-diffusion-diffusion-language-models-in-practice"></a>

```python
c2 = table / p1[:, None]                # p(x2 | x1); each row sums to one
c1 = table / p2[None, :]                # p(x1 | x2); each column sums to one
keep1 = p1[:, None] >= p2[None, :]      # the draw of x1 is the likelier one
confidence = ((product * keep1).sum(1)[:, None] * c2
              + (product * ~keep1).sum(0)[None, :] * c1)
centers = (edges[:-1] + edges[1:]) / 2
grid = np.stack(np.meshgrid(centers, centers, indexing='ij'), -1)
mode = ((grid[:, :, None] - means) ** 2).sum(-1).argmin(-1)  # nearest mode
orders = {'one step': product, 'two random jumps': (product + table) / 2,
          'fixed order': p1[:, None] * c2, 'confidence': confidence}
print(f'{"order":>16} {"TV":>6} {"entropy":>8}  mass near the modes')
for name, q in orders.items():
    masses = ' '.join(f'{q[mode == k].sum():.3f}' for k in range(3))
    print(f'{name:>16} {tv(q, table):6.3f} {H(q):8.3f}  {masses}')
```

With exact conditionals, an order fixed before the tokens are drawn, left
to right or random, is exact when it reveals one token per step, as the
fixed order shows. Two random jumps reveal both tokens together half of
the time and halve the one-step error. Surprisingly, confidence
remasking, which also reveals one token per step but chooses its order
from the values it draws, lands farther from $p$ than two random jumps,
at $0.179$ against $0.157$. The formula shows why. A draw from a small
mode has a small marginal probability, so it tends to lose the comparison
and is the one redrawn, from a conditional given the winner that rarely
leads back to the small mode. The sampler seeks modes: the smallest mode
falls from $0.2$ to about $0.07$, and the entropy drops from $4.84$ to
$4.41$ nats. On text, lower entropy often reads as fluency, and with an
imperfect network it can help to reveal the easy positions first. But the
bound does not describe this sampler and cannot detect its bias. It
scores predictions under random masks, which is to say it describes the
random-order sampler.

### Trained Denoisers <a id="trained-denoisers" name="trained-denoisers"></a>

So far every number came from an exact table. We now train networks,
first on the pair, where every error can be attributed, then on images.

#### The Quantized Mixture <a id="the-quantized-mixture" name="the-quantized-mixture"></a>

The network for the pair takes the one-hot encoding of both tokens, with
the mask as a thirty-third value at index $K$, together with the time
$t/T$, and outputs logits over the $32$ clean values at each position. The
schedule is linear with $T = 32$ steps.

<a id="discrete-diffusion-the-quantized-mixture" name="discrete-diffusion-the-quantized-mixture"></a>

```python
class MaskedMLP(nn.Module):
    """Logits of both clean tokens of a pair, given the masked pair and t."""
    def __init__(self, K, hidden=256):
        super().__init__()
        self.K = K
        self.net = d2l.make_mlp([2 * (K + 1) + 1, hidden, hidden, 2 * K],
                                nn.SiLU())

    def forward(self, z, t):  # z: (n, 2) in {0, ..., K}, where K is the mask
        h = F.one_hot(z, self.K + 1).float().flatten(1)
        return self.net(torch.cat([h, t[:, None]], 1)).view(-1, 2, self.K)

def quantize(x):  # points in the plane to pairs of tokens in {0, ..., K - 1}
    return ((x + 5) / 10 * K).floor().long().clamp(0, K - 1)

alpha_bar = 1 - torch.arange(T + 1) / T     # the linear schedule
```

We train it with `d2l.train_regression`
([Section 17.1](#sec_diffusion-denoising)) on fresh draws from the mixture,
512 pairs per batch, each with a uniformly drawn step, with a learning rate
that decays along a cosine over 6,000 updates.

<a id="discrete-diffusion-the-quantized-mixture-2" name="discrete-diffusion-the-quantized-mixture-2"></a>

```python
torch.manual_seed(0)
batch_fn = lambda: (quantize(mix.sample(512)), torch.randint(1, T + 1, (512,)))
loss_fn = lambda model, batch: masked_loss(model, *batch, alpha_bar,
                                           mask_id=K).mean()
_, pair_model, _ = d2l.train_regression(MaskedMLP(K), loss_fn, batch_fn,
                                        6000, cosine=True)
```

With two positions, the expectation in the bound can be computed exactly.
At each step there are three mask patterns with at least one mask. A
pattern with $m$ masks has probability $u^m (1 - u)^{2 - m}$, where
$u = 1 - \bar{\alpha}_t$, and the 1,024 pairs are weighted by the table.
This average cannot fall below the entropy of the table, the smallest
average negative log-likelihood any model attains
([Section 37.1](34_chapter_mdl-information-theory.md#sec_mdl-information_theory)). How close can a network come?

Let us work it out for an exact network, writing $X^1$ and $X^2$ for the
two tokens of a pair drawn from the table. The bound scores each token at
the step in which the reverse chain reveals it: the weight $w_t$ times the
probability $1 - \bar{\alpha}_t$ that the token is masked at step $t$ is
$\bar{\alpha}_{t-1} - \bar{\alpha}_t$, the probability that the reverse
chain reveals it at step $t$. When the tokens are revealed in different
steps, the first is predicted from its marginal and
the second from its conditional given the first; together they cost
$H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$, nothing more. Two tokens
revealed in the same step are predicted independently from their
marginals and cost
$H(X^1) + H(X^2)$ instead of $H(X^1, X^2)$, an excess of the mutual
information $I(X^1; X^2)$ ([Section 37.6](34_chapter_mdl-information-theory.md#sec_mdl-mutual-information)). Under
the linear schedule each token is revealed at a given step with
probability $1/T$, so both are revealed in the same step with probability
$T \cdot (1/T)^2 = 1/T$, and an exact network attains

$$
H(X^1, X^2) + \frac{I(X^1; X^2)}{T}
$$

(Exercise [Floor of an exact network](#ex_discrete-diffusion-revealed-together) turns this
argument into a proof for every schedule). No network that predicts the
positions independently can go below this floor,
$4.840 + 0.479/32 \approx 4.855$ nats. As $T \to \infty$ no two tokens
are revealed in the same step, and the floor falls to the entropy.

<a id="discrete-diffusion-the-quantized-mixture-3" name="discrete-diffusion-the-quantized-mixture-3"></a>

```python
@torch.inference_mode()
def exact_bound(model, table, alpha_bar, mask_id):
    """The bound averaged over the table, summed exactly over t and masks."""
    T, K = len(alpha_bar) - 1, len(table)
    pairs = torch.cartesian_prod(torch.arange(K), torch.arange(K))
    p, total = torch.tensor(table.flatten(), dtype=torch.float32), 0.0
    for t in range(1, T + 1):
        u = 1 - alpha_bar[t]
        w = (alpha_bar[t - 1] - alpha_bar[t]) / u
        for masked in torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.bool):
            z, m = torch.where(masked, mask_id, pairs), masked.sum()
            logp = torch.log_softmax(model(z, torch.full((K * K,), t / T)), -1)
            nll = -(logp.gather(-1, pairs[..., None])[..., 0] * masked).sum(1)
            total += u ** m * (1 - u) ** (2 - m) * w * (p @ nll)
    return float(total)

bound = exact_bound(pair_model, table, alpha_bar, mask_id=K)
print(f'exact bound {bound:.3f} nats; '
      f'entropy {H(table):.3f}, floor {H(table) + mutual / T:.3f}')
```

The bound lies less than two hundredths of a nat above the entropy: the
model has learned the marginal of each token and its conditional given the
other. Almost all of the gap is the floor; the network's own excess over
the floor is of the order of a thousandth of a nat. The floor is not just
looseness of the bound: the thirty-two-step sampler of an exact network
models $(1 - 1/32)\, p + (1/32)\, p^1 \otimes p^2$ rather than $p$. The
bound and the sampler agree about what is lost.

Does the trained sampler lose the same? With two tokens its output table
can be summed instead of sampled. Each token is revealed in jump $k$ with
probability $\Delta_k$ (`pi` in the code), independently of the other.
Tokens revealed together are drawn from the network's two marginals at
that level, and a token revealed later from its
conditional given the first. `conditionals` reads these predictions from a
pair model, and `sampler_table` sums over the jumps; fed the true
marginals and conditionals, it must reproduce the exact network's errors
printed earlier.

<a id="discrete-diffusion-the-quantized-mixture-4" name="discrete-diffusion-the-quantized-mixture-4"></a>

```python
@torch.inference_mode()
def conditionals(model, tau):
    """A pair model's predictions at time tau: both marginals with both
    tokens masked, then c2[a, b] = q(x2 = b | x1 = a), c1[a, b] = q(x1 = a |
    x2 = b)."""
    K = model.K                                   # also the mask index
    a, m = torch.arange(K), torch.full((K,), K)
    z = torch.cat([torch.tensor([[K, K]]),        # both masked
                   torch.stack([a, m], 1),        # x1 = a revealed
                   torch.stack([m, a], 1)])       # x2 = a revealed
    q = torch.softmax(model(z, torch.full((2 * K + 1,), tau)), -1)
    q = q.double().numpy()                        # (2K + 1, 2, K)
    return q[0, 0], q[0, 1], q[1:K + 1, 1], q[K + 1:, 0].T
```

Given a function `cond` with the signature of `conditionals`, `sampler_table`
sums over all jump combinations to form the exact output distribution of the
$S$-step unmasking sampler, which we compare against the true joint `table` for
both `pair_model` and `exact` across $S \in \{32, 8, 2, 1\}$:

<a id="discrete-diffusion-the-quantized-mixture-1" name="discrete-diffusion-the-quantized-mixture-1"></a>

```python
def sampler_table(cond, steps, alpha_bar):
    """Exact output table of `unmask` on a pair; cond(t / T) returns the
    predictions at level t in the order of `conditionals`."""
    T = len(alpha_bar) - 1
    levels = [round(l) for l in np.linspace(T, 0, steps + 1)]
    pi = np.float64([float(alpha_bar[s] - alpha_bar[t])  # P(revealed in jump)
                     for t, s in zip(levels[:-1], levels[1:])])[:, None]
    q1, q2, c2, c1 = map(np.stack, zip(*[cond(t / T) for t in levels[:-1]]))
    before1 = np.cumsum(pi * q1, 0) - pi * q1     # revealed in earlier jumps
    before2 = np.cumsum(pi * q2, 0) - pi * q2
    return (np.einsum('j,ja,jb->ab', pi[:, 0] ** 2, q1, q2)   # same jump
            + np.einsum('ja,jab->ab', pi * before1, c2)       # x1 first
            + np.einsum('jb,jab->ab', pi * before2, c1))      # x2 first

exact = lambda tau: (p1, p2, c2, c1)  # the true marginals and conditionals
print('TV to the table: trained and exact network; TV between the two')
for S in (32, 8, 2, 1):
    q = sampler_table(lambda tau: conditionals(pair_model, tau), S, alpha_bar)
    q_exact = sampler_table(exact, S, alpha_bar)
    print(f'{S:>2} steps: trained {tv(q, table):.3f}, exact '
          f'{tv(q_exact, table):.3f}, between {tv(q, q_exact):.3f}')
```

The exact column reproduces $0.314/S$, and the trained sampler follows
it at every step count. The network's own error, the distance between the
trained and the exact table, is about $0.01$ for every $S$. This error
doubles the distance at thirty-two steps, $0.020$ against $0.010$, and
hardly matters at one or two. More steps cannot remove it; only a better
network can.

The panels below show 2,000 data pairs and 2,000 pairs from each sampler,
drawn with `unmask`, each placed at random inside its cell. The one-step
sampler fills the three phantom blobs, where the column of one mode
crosses the row of another.

<a id="discrete-diffusion-the-quantized-mixture-5" name="discrete-diffusion-the-quantized-mixture-5"></a>

```python
torch.manual_seed(1)
pairs = [quantize(mix.sample(2000))] + [
    unmask(pair_model, (2000, 2), S, alpha_bar, mask_id=K) for S in (32, 1)]
decode = lambda z: (z + torch.rand(len(z), 2)) / K * 10 - 5  # inside cell
d2l.scatter_panels([decode(z) for z in pairs], ['data', '32 steps', '1 step']);
```

#### Images as Binary Tokens <a id="subsec_diffusion-binary-images" name="subsec_diffusion-binary-images"></a>

Two tokens show the mechanism; an image shows it at scale. Masked
diffusion for images works on the discrete codes of a learned tokenizer
(Chang et al., 2022). Binary pixels stand in for such codes
here because they need no tokenizer. Thresholding Fashion-MNIST at half
intensity makes every pixel a token with two values, and a masked pixel
has a third. An image is then a sequence of 784 tokens on a grid, so the
network can be the chapter's U-Net ([Section 17.4](#sec_diffusion-images)); it
takes the one-hot encoding as three input channels and returns the logits
of the clean pixel as two output channels.
The loss and the sampler are those of the pair, with a linear schedule of
$T = 100$ steps and the mask at index 2.

<a id="discrete-diffusion-images-as-binary-tokens" name="discrete-diffusion-images-as-binary-tokens"></a>

```python
X, _, X_test, _ = d2l.load_fashion_mnist_pm1(binary=True)  # (n, 28, 28)
T_img = 100                                   # steps of the image chain
alpha_bar_img = 1 - torch.arange(T_img + 1, device=X.device) / T_img

class MaskedUNet(nn.Module):
    """d2l.UNet on one-hot pixels (black, white, mask); clean-pixel logits."""
    def __init__(self):
        super().__init__()
        self.unet = d2l.UNet(in_channels=3, out_channels=2)

    def forward(self, z, t):  # z: (n, 28, 28) in {0, 1, 2}
        x = F.one_hot(z, 3).float().permute(0, 3, 1, 2)
        return self.unet(x, t).permute(0, 2, 3, 1)  # (n, 28, 28, 2)
```

Training takes 6,000 updates on batches of 128 images, with a constant
learning rate and a moving average of the weights with a half-life of
1,000 updates.

<a id="discrete-diffusion-images-as-binary-tokens-2" name="discrete-diffusion-images-as-binary-tokens-2"></a>

```python
torch.manual_seed(2)
def batch_fn():
    i = torch.randint(0, len(X), (128,), device=X.device)
    return X[i], torch.randint(1, T_img + 1, (128,), device=X.device)

loss_fn = lambda model, batch: masked_loss(  # per pixel
    model, *batch, alpha_bar_img, mask_id=2).mean() / (28 * 28)
_, unet, _ = d2l.train_regression(MaskedUNet().to(X.device), loss_fn,
                                  batch_fn, 6000)
```

We estimate the bound on 1,000 held-out images, with one random mask per
image and level, and compare it with the cross-entropy of a model that
treats pixels as independent, using the frequency of white at each
position in the training set.

<a id="discrete-diffusion-images-as-binary-tokens-3" name="discrete-diffusion-images-as-binary-tokens-3"></a>

```python
X_eval = X_test[:1000]
with torch.inference_mode():
    bound = sum(masked_loss(unet, X_eval, torch.full_like(X_eval[:, 0, 0], t),
                            alpha_bar_img, mask_id=2).mean()
                for t in range(1, T_img + 1)) / T_img
white = X.float().mean(0).clamp(1e-6, 1 - 1e-6)  # frequency of white
indep = -torch.where(X_eval == 1, white.log(), (1 - white).log()).sum((1, 2))
bits = lambda nats: f'{nats / math.log(2) / (28 * 28):.3f} bits per pixel'
print(f'bound {bits(bound)}, independent pixels {bits(indep.mean())}')
```

The bound is about 0.17 bits per pixel, against about 0.70 for
independent pixels: read as code lengths, about 135 bits for a held-out
garment instead of about 550. Independent pixels are a weak yardstick,
admittedly, since almost any model that looks at a pixel's neighbors beats
them by a wide margin. What the run does establish is the size of the
gap: a model of the dependence between pixels saves at least three
quarters of the code length of independent pixels, and the network has
learned enough of that dependence to do so. The fair rival would be a
model of the same size that reveals the pixels one at a time in raster
order. We do not train one here;
[Diffusion and Autoregression](#subsec_diffusion-autoregression) reports how masked diffusion
and left-to-right models compare on text.

The sampler draws 1,000 images in a hundred steps; the grid shows the
first 48.

<a id="discrete-diffusion-images-as-binary-tokens-4" name="discrete-diffusion-images-as-binary-tokens-4"></a>

```python
torch.manual_seed(3)
z100 = unmask(unet, (1000, 28, 28), T_img, alpha_bar_img, mask_id=2)
d2l.show_gray(z100[:48], 6, 8, scale=0.8);
```

Most samples are recognizable binary garments, rougher than the
gray-level samples of the earlier sections; about one in five is a
fragment or nearly empty. Six thousand updates leave the U-Net
undertrained, which is acceptable here: the experiment is about the bound
and the number of steps, not about the best garment. Each of the hundred
jumps reveals about eight pixels, drawn from predictions that see every
pixel revealed in earlier jumps. The next grid uses four jumps of about
200 pixels each.

<a id="discrete-diffusion-images-as-binary-tokens-6" name="discrete-diffusion-images-as-binary-tokens-6"></a>

```python
z4 = unmask(unet, (1000, 28, 28), 4, alpha_bar_img, mask_id=2)
d2l.show_gray(z4[:48], 6, 8, scale=0.8);
```

No garment survives. The first jump draws its pixels independently from
predictions for an all-mask image, which know only where garments tend to
be, and every later jump conditions on this noise. What remains is a
garment's outline, more often an average garment's than any particular
one's, filled with texture.

To measure what four steps lose, we count *speckles*, pixels that differ
from all four of their neighbors, in 1,000 images of each kind, and print
each fraction with its standard error over the 1,000 images. A third
batch takes 784 jumps, one pixel per jump on average, to show what a
hundred steps still lose. The chain's hundred levels cannot carry that
many jumps: `unmask` rounds its levels to the chain's, and a jump between
two equal levels reveals nothing. These jumps therefore run on a linear
schedule of 784 levels of their own. Most of their times $k/784$ fall
between the hundred times the network was trained at (the last seven lie
below the smallest), and the number of masked pixels tells it the time in
any case.

<a id="discrete-diffusion-images-as-binary-tokens-7" name="discrete-diffusion-images-as-binary-tokens-7"></a>

```python
def speckles(z):
    """Per image, the fraction of interior pixels unlike all four neighbors."""
    c = z[:, 1:-1, 1:-1]
    unlike = ((c != z[:, :-2, 1:-1]) & (c != z[:, 2:, 1:-1])
              & (c != z[:, 1:-1, :-2]) & (c != z[:, 1:-1, 2:]))
    return unlike.float().mean((1, 2))

alpha_bar_784 = 1 - torch.arange(785, device=X.device) / 784  # 784 levels
z784 = unmask(unet, (1000, 28, 28), 784, alpha_bar_784, mask_id=2)
for name, z in (('data', X[:1000]), ('784 steps', z784), ('100 steps', z100),
                ('4 steps', z4)):
    per_image = speckles(z)
    print(f'{name:>9}: speckles {per_image.mean():.4f}, standard error over '
          f'the 1,000 images {per_image.std() / len(z) ** 0.5:.5f}')
```

The data have about four speckles per thousand interior pixels, and the
four-step samples about nine times as many: the image counterpart of the
phantom blobs of the one-step pair. The hundred-step samples have about
twice the data's count, and there two causes mix: about eight pixels
still appear per jump, and the network is imperfect after 6,000 updates.
The 784-step row pulls them apart. More jumps shrink the independence
error and leave the network's own error where it was, as on the pair, and
one pixel per jump removes two thirds to three quarters of the
hundred-step excess. Could the draw of the images alone produce that
drop? Both rows come from the same network, so the 1,000 images of each
are the only chance in the comparison. Each count is a mean over
independent images, with a standard error of 0.00016 to 0.0002, and the
difference of two such means has one of about 0.00026; the drop is about
ten times that. Most of what a hundred steps lose is therefore the
independence error, not the network. The rest, which leaves the 784-step
samples with about 1.3 times the data's speckles, still about four
standard errors of a difference above the data, is the network's own
error plus what little independence remains when a pixel seldom shares
its jump with a neighbor; Exercise
[Pairs revealed together](#ex_discrete-diffusion-pairs-revealed)e separates the two.

### Neighbors and Retrospect <a id="neighbors-and-retrospect" name="neighbors-and-retrospect"></a>

This section has treated masked diffusion on its own terms. Its
neighbors in the book are the language models of [Section 11.2](17_chapter_transformers.md#sec_gpt) and
[Section 11.4](17_chapter_transformers.md#sec_transformer), and its ancestors are the earlier sections of
this chapter.

#### Diffusion and Autoregression <a id="subsec_diffusion-autoregression" name="subsec_diffusion-autoregression"></a>

A reader who has trained the language model of [Section 11.2](17_chapter_transformers.md#sec_gpt) will
want to know how it relates to this one. The two-token tables answer, once
we sort samplers by the number of tokens they reveal per step.

Reveal one token per step in a fixed order, left to right, and the
sampler has the form of the language model of [Section 11.2](17_chapter_transformers.md#sec_gpt). Its
conditionals are the network's predictions at inputs with an unmasked
prefix and a masked rest.
On the pair this is the fixed-order row of the table of four orders, at
distance $0.000$ from $p$: with exact conditionals, a chain of one-token
reveals is exact, and its loss is the entropy.

Reveal one token per step in a uniformly random order, and the sampler is
an *order-agnostic autoregressive model* (Uria et al., 2014),
whose loss averages the negative log-likelihoods of all orders.
Hoogeboom et al. (2022) showed that this loss is the
continuous-time bound of [A Weighted Cross-Entropy](#subsec_diffusion-masked-ce) for a network
that ignores the time (Exercise [The order-agnostic bound](#ex_discrete-diffusion-order-agnostic)
derives it with a Beta integral), and Ou et al. (2025) that
ignoring the time loses nothing, since the best prediction for a masked
token depends only on the tokens already revealed. A masked diffusion model is thus trained as a
language model over all orders at once. For an exact network every order
gives the same joint likelihood, the entropy of the data, so its
continuous-time bound is tight. This is the floor of the pair seen from
the orders: as $T \to \infty$ no two tokens are revealed together, and
the excess $I/T$ vanishes.

Reveal several tokens per step, and the sampler incurs the independence
error: on the pair, $S$ jumps draw $1/S$ of the mass from the product of
the marginals, and a $T$-step bound rises by $I/T$. In exchange, $S$ network
evaluations generate $L$ tokens, where a left-to-right model needs $L$.

The two kinds of evaluation are not the same size, though. A left-to-right
model that caches its keys and values ([Section 11.3](17_chapter_transformers.md#sec_kv-cache)) processes
one new token per step. The denoiser has no causal mask, so a revealed
token changes the activations at every position, nothing can be cached,
and each evaluation is a full pass over all $L$ positions. Counted in
token passes the costs are about $L$ against $S L$. Parallel decoding
therefore saves sequential steps, and with them latency, while its total
arithmetic is typically higher. Fast-dLLM (Wu et al., 2026)
recovers part of it by reusing approximate caches across steps, and block
diffusion (Arriola et al., 2025) by decoding block after
block with an exact cache over the finished blocks.

At the far end stands BERT (Devlin et al., 2018), which hides
15% of the tokens of a text and predicts them from both sides; the masked
language model of [Section 11.4](17_chapter_transformers.md#sec_transformer) does the same, masking each
byte with probability 15%. Restricted to this single masking level, the
loss [Eq. 17.9.8](#eq_diffusion-masked-loss) becomes their masked-token
objective, the summed negative log-likelihood of the hidden tokens, up to
BERT's replacement of some masks by random or unchanged tokens. A masked
language model is thus a discrete diffusion model with one step
(Austin et al., 2021), though one that has seen a single
masking level; a sampler starting from the all-mask sequence would show
it inputs far from anything it was trained on.

Between these extremes sit today's diffusion language models, whose
denoiser is a transformer without the causal mask, with an extra
vocabulary entry for $[\textrm{M}]$ and no time input
(Nie et al., 2025). What do they gain? Not likelihood where data are plentiful: with fresh
data throughout, masked diffusion needs a constant factor more compute
than an autoregressive model to reach the same loss
(Nie et al., 2025). When data are scarce and repeated many times,
it can come out ahead (Prabhudesai et al., 2025), which the
authors attribute to the random masks acting as data augmentation. The
case for these models rests on parallel decoding, which writes many tokens
per network evaluation and so needs fewer sequential steps, and on infilling, which conditions on text on
both sides of a gap.

#### Diffusion Models in Retrospect <a id="subsec_diffusion-retrospect" name="subsec_diffusion-retrospect"></a>

Apart from its further reading, the chapter ends here, and with it the
Advanced part, so let us look back once. One idea carried every section:
a network that predicts the clean point from a noisy one, at every noise
level, is a generator, and a sampler turns its predictions into data by
integrating them. For tokens the noisy point became a partly erased
sequence, the prediction a distribution over the erased values and the
integration a sequence of reveals; the bound carried over unchanged.

Each part of that answer has a drawback, and a practitioner meets all of
them. The density arrives as a bound, and the weighting that gives the
best bound is not the one that gives the best samples
([Section 17.6](#sec_diffusion-design-space)). A regression replaces the
adversarial game of [Chapter 16](22_chapter_generative-adversarial-networks.md#chap_gans), but sampling calls the network
many times: a thousand for the original DDPM chain, a few tens with a
good solver ([Section 17.5](#sec_diffusion-samplers)), and a handful only after
a second training run that distills a student
([Section 17.8](#sec_diffusion-few-step)). A latent space makes large images
affordable but adds a second model, the autoencoder, trained first and
then frozen ([Section 17.7](#sec_diffusion-latent)). And for text, many tokens
per evaluation bring the independence error, and the sampler cannot take
back what it wrote.

Several questions remain open. Few-step students trained along their
teacher's trajectories still trail it. The students that match or pass
their teachers add a critic to distribution matching, and give up the map
from noise to sample ([Section 17.8](#sec_diffusion-few-step)). No single weighting is known to give both the best likelihood
and the best samples. Whether the compute gap between masked diffusion
and autoregression on text persists at the largest scales is being
decided by experiments far larger than any in this book.

### Summary <a id="summary-9" name="summary-9"></a>

Discrete diffusion corrupts categorical tokens via row-stochastic transition matrices $\mathbf{Q}_t$; under the absorbing kernel, each token survives $t$ steps with probability $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$ and is otherwise replaced by $[\textrm{M}]$. Its variational bound on the negative log-likelihood simplifies to a weighted sum of masked-token cross-entropies with weight $w_t = (\bar\alpha_{t-1} - \bar\alpha_t)/(1 - \bar\alpha_t)$ ($1/t$ under a linear schedule) and continuous-time limit $\int_0^1 \frac{1}{u}\, \mathbb{E}_u[\ell]\, du$, where independent masking renders the optimal clean-token distribution at a masked position time-agnostic. Because the reverse model factorizes across positions within each step, unmasking multiple tokens simultaneously incurs an independence error: on a two-token distribution $p$, $S$ equal linear jumps sample from $(1 - 1/S)p + (1/S)p^1 \otimes p^2$ with total variation error proportional to $1/S$, and the $T$-step bound floor exceeds the entropy $H(X^1, X^2)$ by $I(X^1; X^2)/T$. Viewed across unmasking schedules, masked diffusion connects classical sequence models: revealing one token per step left to right recovers autoregressive modeling ([Section 11.2](17_chapter_transformers.md#sec_gpt)), revealing one token per step in a random order recovers order-agnostic autoregression, and training at a single masking rate $u = 0.15$ recovers BERT ([Section 11.4](17_chapter_transformers.md#sec_transformer)).

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. <a id="ex_discrete-diffusion-uniform-kernel" name="ex_discrete-diffusion-uniform-kernel"></a>**The uniform kernel.** Let the forward chain use the uniform kernel
   $\mathbf{Q}_t = (1 - \beta_t)\, \mathbf{I} + \beta_t\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$
   with $\beta_t > 0$ at every step.
    1. Show that
       $\bar{\mathbf{Q}}_t = \bar{\alpha}_t\, \mathbf{I} + (1 - \bar{\alpha}_t)\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$
       and that $\mathbf{x}_t = \mathbf{x}_0$ with probability
       $\bar{\alpha}_t + (1 - \bar{\alpha}_t)/K$. A token that shows a
       value at step $t$ may therefore have been resampled. Which question
       about every position does a network have to answer under this
       kernel but not under the absorbing kernel?
    1. Derive the posterior
       $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ from
       [Eq. 17.9.3](#eq_diffusion-discrete-posterior), treating the cases
       $\mathbf{x}_t = \mathbf{x}_0$ and $\mathbf{x}_t \neq \mathbf{x}_0$
       separately. Show that for $t \geq 2$ every one of the $K$ values
       has positive probability, unlike under the two-point
       posterior [Eq. 17.9.7](#eq_diffusion-masked-posterior).
    1. The divergence terms of the bound compare this posterior with the
       reverse model at every position. Why are they more expensive to
       evaluate than the summand of [Eq. 17.9.8](#eq_diffusion-masked-loss)?

1. <a id="ex_discrete-diffusion-pairs-revealed" name="ex_discrete-diffusion-pairs-revealed"></a>[code] **Pairs revealed together.** Let the sampler use the levels
   $T = t_0 > t_1 > \cdots > t_S = 0$ under a schedule with
   $\bar{\alpha}_0 = 1$ and $\bar{\alpha}_T = 0$, and write
   $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$ for the
   increase of $\bar{\alpha}$ in jump $k$, where $k = 0, \ldots, S - 1$.
    1. In the coarser chain on the levels $t_k$, a token is
       revealed in jump $k$ with probability $\Delta_k$, independently of
       the other positions. Show that two tokens are revealed in the same
       jump with probability $\rho = \sum_k \Delta_k^2$, and that, among
       all $S$ increments that sum to one, equal increments
       $\Delta_k = 1/S$ minimize $\rho$.
    1. Show that with an exact network the sampler draws the two tokens
       of the quantized mixture from
       $(1 - \rho)\, p + \rho\, p^1 \otimes p^2$.
    1. For a sequence of $L$ tokens and equal increments, compute the
       expected number of pairs of tokens revealed in the same jump. How
       many steps keep it below one for $L = 1024$? Why does this count
       overstate the error of the sampler on text?
    1. A jump that reveals no token leaves the input of the next jump
       unchanged. A sampler whose network ignores the time, as the exact
       network does by Exercise [Time-agnostic predictions](#ex_discrete-diffusion-time-agnostic)a,
       can therefore draw the reveal decisions first and evaluate the
       network only in the jumps that reveal at least one token. Show that
       with $S$ equal jumps under the linear schedule the expected number
       of evaluations is $S\, (1 - (1 - 1/S)^L)$ for $L$ tokens. Evaluate
       it for the pair with $S = 32$, for the binary images with $S = 100$
       and $S = 784$, and for $L = S = 1024$.
    1. The 784-step samples of [Images as Binary Tokens](#subsec_diffusion-binary-images)
       keep a quarter to a third of the hundred-step excess of speckles.
       Show that with $S$ equal jumps an interior pixel shares its jump
       with at least one of its four neighbors with probability
       $1 - (1 - 1/S)^4$, and evaluate it for $S = 4$, $100$ and $784$.
       Then train `unet` for twice as many updates and count the speckles
       at 100 and at 784 jumps again. Which count falls, and what does that
       say about the share of the remaining excess that is the network's?

1. <a id="ex_discrete-diffusion-two-forms" name="ex_discrete-diffusion-two-forms"></a>**Two reverse parameterizations.** ● The reverse model
   [Eq. 17.9.6](#eq_diffusion-x0-parameterization) averages the posterior over
   the network's prediction. Austin et al. (2021) instead
   set

   $$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \propto \sum_{\hat{\mathbf{x}}_0} q(\mathbf{x}_{t-1}, \mathbf{x}_t \mid \hat{\mathbf{x}}_0)\, \tilde{p}_{\boldsymbol{\theta}}(\hat{\mathbf{x}}_0 \mid \mathbf{x}_t)$$

   for a network output $\tilde{p}_{\boldsymbol{\theta}}$, which
   reweights each candidate by $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$.
   For most kernels the two forms differ.
   Let $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ and
   $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ denote the conditionals of the
   forward process started from the data.
    1. Take a single token. Show that if the prediction in
       [Eq. 17.9.6](#eq_diffusion-x0-parameterization) equals
       $q(\mathbf{x}_0 \mid \mathbf{x}_t)$, the reverse model is the true
       reverse transition $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$, for
       every kernel.
    1. Show that under the absorbing kernel the weight
       $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$ is the same for every
       candidate at a masked position, so that the two forms agree.

1. <a id="ex_discrete-diffusion-time-agnostic" name="ex_discrete-diffusion-time-agnostic"></a>[code] **Time-agnostic predictions.** ● This section argued that under
   the absorbing kernel the best prediction at a masked position does not
   depend on $t$ (Ou et al., 2025).
    1. Write the argument as a short proof. Which property of the
       absorbing forward process does it use? Does the same hold for the
       uniform kernel?
    1. The masked language model of [Section 11.4](17_chapter_transformers.md#sec_transformer) masks each
       token independently with probability 15%. By (a), its exact
       predictions are those that the sampler needs at mask patterns of
       that density. For sequences of $L = 512$ tokens, find the range of
       masked fractions that such a model sees in training, say within
       three standard deviations of 15%. What fraction of the steps of a run from the all-mask sequence,
       with $S = 512$ equally spaced levels under the linear schedule, shows
       the network a masked fraction in this range?
    1. `MaskedMLP` receives the time as an input. Fix the pattern in which
       the first token is masked and the second is observed, and compute
       the predictions of `pair_model` for all 32 values of the second
       token at $t \in \{1, 16, 31\}$, that is, at time inputs $t/32$. Then
       compute two kinds of Kullback–Leibler divergence, each averaged over
       the marginal of the second token: that of the predictions at
       $t = 16$ and at $t = 31$ from those at $t = 1$, and that of the
       predictions at each $t$ from the exact conditionals of `table`
       (clamp probabilities at $10^{-12}$). What do the sizes of the two
       kinds say about the use that the trained network makes of its time
       input?

1. <a id="ex_discrete-diffusion-revealed-together" name="ex_discrete-diffusion-revealed-together"></a>[code] **Floor of an exact network.** ● Let a schedule with
   $\bar{\alpha}_0 = 1$ and $\bar{\alpha}_T = 0$ have the increments
   $\Delta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$, and consider the two
   tokens of the quantized mixture.
    1. Show that the bound [Eq. 17.9.8](#eq_diffusion-masked-loss) of an exact
       network, averaged over the true table, is

       $$H(X^1, X^2) + I(X^1; X^2) \sum_{t=1}^{T} \Delta_t^2.$$

       Write the term of step $t$ with the three mask patterns and their
       probabilities; a telescoping sum of $(1 - \bar{\alpha}_t)^2$
       evaluates the sum over $t$. Check that the linear schedule gives
       $H(X^1, X^2) + I(X^1; X^2)/T$.
    1. Evaluate the sum for the schedule $\bar{\alpha}_t = 1 - (t/T)^2$ in
       closed form and at $T = 32$, and compare the floor with that of the
       linear schedule. Why does the choice of schedule cease to matter as
       $T \to \infty$?
    1. Write a function with the call signature of `MaskedMLP` that
       returns the logarithms of the exact conditionals computed from
       `table`, and of the marginals where both tokens are masked (clamp
       probabilities at $10^{-12}$). Pass it to `exact_bound` with each of
       the two schedules as `alpha_bar`.
    1. Train `MaskedMLP` with `masked_loss` under the schedule of (b),
       with the settings used for `pair_model`, and compare its exact bound
       with its floor and with the exact bound of `pair_model`.

1. <a id="ex_discrete-diffusion-order-agnostic" name="ex_discrete-diffusion-order-agnostic"></a>**The order-agnostic bound.** ● Let a network ignore the time, as the
   exact network does by Exercise
   [Time-agnostic predictions](#ex_discrete-diffusion-time-agnostic)a, and write
   $\ell(i, U) = -\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_0^U)$
   for its loss at position $i$ when exactly the positions in the set $U$
   are unmasked. The continuous-time limit of the bound in
   [A Weighted Cross-Entropy](#subsec_diffusion-masked-ce), written as an integral over the
   masking probability $u$, is then a weighted sum of the losses
   $\ell(i, U)$ over $i \notin U$.
   Hoogeboom et al. (2022) and
   Ou et al. (2025) show that it equals the expected negative log-likelihood of an order-agnostic
   autoregressive model (Uria et al., 2014),

   $$\mathbb{E}_{\sigma} \Big[ \sum_{k=1}^{L} -\log p_{\boldsymbol{\theta}}\big(\mathbf{x}_0^{\sigma(k)} \mid \mathbf{x}_0^{\sigma(1)}, \ldots, \mathbf{x}_0^{\sigma(k-1)}\big) \Big],$$

   where $\sigma$ is a uniformly random permutation of the $L$ positions.
    1. Find the weight of $\ell(i, U)$ in the integral when
       $|U| = L - m$. The Beta integral
       $\int_0^1 u^{m-1} (1 - u)^{L-m}\, du = (m-1)!\, (L-m)! / L!$
       evaluates it.
    1. Find the probability that a random order reveals the positions of
       $U$ first and position $i$ next, and conclude that the two
       expressions agree.
    1. Every order gives the same value for an exact network. Which value
       is it? Compare with Exercise
       [Floor of an exact network](#ex_discrete-diffusion-revealed-together)a as
       $T \to \infty$.
    1. Use Jensen's inequality to show that the expression also bounds the
       negative log-likelihood of the model that draws an order uniformly
       at random and then samples the tokens in that order.

1. <a id="ex_discrete-diffusion-language-model" name="ex_discrete-diffusion-language-model"></a>[extended] **A masked diffusion language model.** ●●
   Prabhudesai et al. (2025) report that masked diffusion
   models make better use of repeated data than autoregressive models.
   This problem repeats the data on purpose. Use the character-level
   windows `d2l.TimeMachine(batch_size=64, num_steps=128,
   tokenization='char', num_train=100000, num_val=3000)` of
   [Section 8.2](13_chapter_recurrent-neural-networks.md#sec_text-sequence), whose 100,000 training windows start at
   the first 100,000 positions of *The Time Machine*; 2,000 updates on
   minibatches of 64 windows of 128 characters then pass over these
   positions about 160 times.
    1. Train the `GPT` of [Section 11.2](17_chapter_transformers.md#sec_gpt) on these windows for 2,000
       updates with its recipe, `LMOptimizer`, and record its training and
       validation losses every 200 updates. At which update does the
       validation loss reach its minimum, and what do the two losses do
       after it?
    1. Build the denoiser as a subclass of `d2l.GPT` with `vocab_size + 1`
       tokens, the last one the mask, and a forward pass that accepts the
       time and ignores it, as this section's argument allows. (Hint: to
       drop the causal mask, override the nested class `CausalAttention`
       and call the framework's fused attention without the mask.) Train
       it with `masked_loss` and the linear `alpha_bar` of $T = 128$ steps
       for 2,000 updates.
    1. Every 200 updates, estimate its bound in bits per character on the
       validation windows, with several masks per window. Plot it next to
       the validation loss of `GPT` in bits per character. Compare the
       best value of each curve and the update at which it is reached.
       Expect the denoiser's bound to stay well above the loss of `GPT`
       at every update before `GPT` begins to overfit: the gap is the
       cost that the scaling studies measure, not a bug.
    1. Continue training the denoiser to 8,000 updates if its bound still
       falls at update 2,000. Which model begins to overfit later? How
       does training on randomly masked windows change what the denoiser
       can memorize from a window it has seen many times?
    1. Sample windows with $S \in \{128, 32, 8\}$ steps and compare them
       with samples of `GPT`. Where do the few-step samples fail? Relate
       the failures to Exercise
       [Pairs revealed together](#ex_discrete-diffusion-pairs-revealed)c.

[Discussions](https://d2l.discourse.group/t/36825)

## Further Reading <a id="sec_diffusion-further-reading" name="sec_diffusion-further-reading"></a>

This section collects monographs, tutorials, reference implementations, and primary literature extending the methods developed in this chapter.

### Monographs, Courses and Code <a id="monographs-courses-and-code" name="monographs-courses-and-code"></a>

- [*The Principles of Diffusion Models*](https://arxiv.org/abs/2510.21890) (Lai et al., 2025) derives diffusion models along the variational, score-based, and flow-based routes and shows where they meet.
- The [notes, lectures, and labs](https://diffusion.csail.mit.edu/) of MIT's course 6.S184 (Holderrieth & Erives, 2025) cover flow matching, latent diffusion transformers, and discrete diffusion.
- [*Diffusion Meets Flow Matching*](https://diffusionflow.github.io/) (Gao et al., 2024) illustrates with interactive figures that DDIM and the Euler flow-matching sampler are equivalent under a schedule rescaling.
- The [*Flow Matching Guide and Code*](https://arxiv.org/abs/2412.06264) (Lipman et al., 2024) and its [library](https://github.com/facebookresearch/flow_matching) provide full proofs and reference code for [Section 17.2](#sec_diffusion-gaussian-paths).
- [*Step-by-Step Diffusion*](https://arxiv.org/abs/2406.08929) (Nakkiran et al., 2025) derives deterministic and stochastic samplers ([Section 17.3](#sec_diffusion-integration) and [Section 17.5](#sec_diffusion-samplers)) from elementary probability without stochastic calculus.
- Sander Dieleman's [blog](https://sander.ai/) examines frequency-space denoising (Dieleman, 2024), latent representations (Dieleman, 2025), flow maps (Dieleman, 2026), and continuous versus discrete diffusion for language (Dieleman, 2026b).
- Reference implementations include the [official DDPM repository](https://github.com/hojonathanho/diffusion) (Ho, 2020), the [Score SDE repository](https://github.com/yang-song/score_sde_pytorch) (Song, 2021), and the [MDLM repository](https://github.com/kuleshov-group/mdlm) (Sahoo et al., 2024).
- The [*Deep Generative Models* course](https://kuleshov-group.github.io/dgm-website/) (Kuleshov, 2023), Yang Song's [score-based tutorial](https://yang-song.net/blog/2021/score/) (Song, 2021), Lilian Weng's [*What Are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) (Weng, 2021), and Luo (2022) provide accessible reviews of score matching and variational diffusion.

Five primary papers are particularly foundational: Karras et al. (2022) (EDM) disentangle the sampler, preconditioning, and noise schedule; Esser et al. (2024) (Stable Diffusion 3) combine rectified flow with multimodal diffusion transformers; Lu et al. (2025) (DPM-Solver++) analyze high-order solvers under guidance; Lu & Song (2025) (sCM) stabilize continuous-time consistency models at scale; and Sahoo et al. (2024) (MDLM) give a clean formulation of masked discrete diffusion. Neighboring topics appear in [Further Reading](22_chapter_generative-adversarial-networks.md#sec_gan-further-reading) (adversarial and distribution-matching distillation, FID evaluation) and [Further Reading](35_chapter_mdl-dynamics.md#sec_mdl-dynamics-further-reading) (exponential integrators, score-error bounds, and Schrödinger bridges).

### Energy-Based Models and Score Matching <a id="energy-based-models-and-score-matching" name="energy-based-models-and-score-matching"></a>

**Training energy-based models.** Song & Kingma (2021) survey maximum-likelihood training for unnormalized densities. Contrastive divergence initializes short MCMC chains at the data (Hinton, 2002), which prevents mixing across separated modes ([Section 17.1](#sec_diffusion-denoising)), whereas persistent contrastive divergence maintains chain states across parameter updates (Tieleman, 2008; Du & Mordatch, 2019).

**Noise-contrastive estimation.** Rather than eliminating the normalizer by differentiation, Gutmann & Hyvarinen (2012) treat it as a learnable parameter and train the model via logistic regression against a known noise distribution.

**Limits of score matching.** The blindness of the Fisher divergence to mode weights across low-density valleys ([Section 17.1](#sec_diffusion-denoising)) is analyzed by Wenliang & Kanagawa (2020), and Koehler et al. (2022) bound the statistical efficiency of score matching via isoperimetric constants.

**Noise-ladder heuristics.** Song & Ermon (2020) gave four practical rules for geometric noise ladders ([Section 17.2](#sec_diffusion-gaussian-paths)): setting the maximum noise scale to the maximum pairwise training distance, choosing adjacent levels close enough that high-probability shells overlap (Exercise [Ladder spacing in high dimensions](#ex_gaussian-paths-ladder-spacing) of [Section 17.2](#sec_diffusion-gaussian-paths)), tuning the Langevin step size, and applying an exponential moving average to the weights.

**Empirical Bayes.** Tweedie's formula originated in empirical Bayes estimation (Robbins, 1956), and Efron (2011) popularized its use for correcting selection bias in high-dimensional estimation.

### Image Networks and Guidance <a id="image-networks-and-guidance" name="image-networks-and-guidance"></a>

**U-Net architectures at scale.** Dhariwal & Nichol (2021) (ADM) augmented the DDPM U-Net with multi-resolution attention, residual resampling, and adaptive group normalization. Karras et al. (2024) (EDM2) redesigned the U-Net to preserve activation and weight magnitudes and introduced post-hoc EMA reconstruction from periodic checkpoints.

**Guidance without saturation.** Large guidance scales can saturate pixel intensities (Exercise [Thresholding the predicted image](#ex_image-diffusion-thresholding) of [Section 17.4](#sec_diffusion-images)). Sadat et al. (2025) decompose the guidance update into components parallel and orthogonal to the conditional prediction, damping the parallel component to prevent saturation.

**Spatial conditioning.** ControlNet (Zhang et al., 2023) conditions a pretrained text-to-image model on spatial maps (edges, depth, pose) using a trainable copy of the encoder connected via zero-initialized layers.

### Evaluation, Memorization and Generalization <a id="evaluation-memorization-and-generalization" name="evaluation-memorization-and-generalization"></a>

**Prompt alignment.** Because Fréchet distance measures distributional similarity rather than prompt adherence, CLIPScore (Hessel et al., 2021) measures image-caption similarity in a joint embedding, while GenEval (Ghosh et al., 2023) verifies object counts, positions, and attributes with an object detector.

**Memorization.** Carlini et al. (2023) extract near-duplicates of training images from large text-to-image models, and Biroli et al. (2024) identify distinct dynamical regimes in the reverse process corresponding to class commitment (speciation) and training-point memorization (collapse).

**Generalization of denoisers.** Although the exact empirical minimizer of the denoising objective memorizes a finite training set, Bertrand et al. (2025) show that target noise alone does not explain generalization. Denoisers trained on disjoint subsets learn nearly identical score fields (Kadkhodaie et al., 2024), largely governed by convolutional locality and equivariance (Kamb & Ganguli, 2025); see Massias & Bertrand (2026) for a survey.

### Samplers, Editing and Inverse Problems <a id="samplers-editing-and-inverse-problems" name="samplers-editing-and-inverse-problems"></a>

**Solvers for guided sampling.** Large guidance scales destabilize high-order noise-prediction solvers (Exercise [A second-order sampler in log-SNR](#ex_samplers-dpm-solver) of [Section 17.5](#sec_diffusion-samplers)). DPM-Solver++ (Lu et al., 2025) instead parameterizes multistep updates in terms of the clean-image estimate, and UniPC (Zhao et al., 2023) adds a zero-overhead corrector step.

**Stochasticity in ODE solvers.** Karras et al. (2022) inject a small amount of noise before each Heun step, while Restart sampling (Xu et al., 2023) alternates deterministic ODE integration with larger forward-noise jumps to contract accumulated discretization error.

**Exact inversion.** Because DDIM inversion ([Section 17.5](#sec_diffusion-samplers)) accumulates discretization error under classifier-free guidance, null-text inversion (Mokady et al., 2023) optimizes the unconditional embedding around an unguided trajectory, while EDICT (Wallace et al., 2023) uses coupled affine transformations for exact invertibility.

**Inverse problems without retraining.** For linear inverse problems such as deblurring or super-resolution, Diffusion Posterior Sampling (DPS) (Chung et al., 2023) approximates the measurement likelihood gradient at the posterior mean $\hat{\mathbf{x}}_0(\mathbf{x}_t)$, and DDRM (Kawar et al., 2022) operates in the spectral domain of the measurement operator.

### Schedules, Weighting and Likelihood <a id="schedules-weighting-and-likelihood" name="schedules-weighting-and-likelihood"></a>

**Learned reverse variances.** Alongside the cosine schedule ([Section 17.2](#sec_diffusion-gaussian-paths)), Nichol & Dhariwal (2021) parameterize the reverse variance as a learned interpolation between $\tilde\beta_k$ and $\beta_k$ trained on the variational bound.

**Min-SNR weighting.** Hang et al. (2023) weight the clean-image squared error by $\min(\mathrm{SNR}_t, \gamma)$ (equivalently weighting the noise error by $\min(1, \gamma e^{-\lambda})$), preventing low-noise steps from dominating gradient updates.

**Likelihood optimization.** Variational diffusion models (VDM) (Kingma et al., 2021) optimize the noise schedule to minimize the variance of the ELBO estimator; Song et al. (2021) derive the likelihood-weighting schedule for continuous-time score matching; and Zheng et al. (2023) improve exact likelihood training and evaluation for the probability-flow ODE.

### Latents, Text and Video <a id="latents-text-and-video" name="latents-text-and-video"></a>

**Text conditioning.** Large text-to-image models condition on frozen CLIP (Radford, 2021) or T5 (Raffel, 2020) text encoders via cross-attention ([Section 17.7](#sec_diffusion-latent)) or joint image-text self-attention (Esser et al., 2024); Saharia (2022) showed that scaling the text encoder improves prompt alignment more than scaling the U-Net.

**Representation alignment and autoencoders.** REPA (Yu et al., 2025) accelerates latent DiT training by aligning intermediate hidden states with a pretrained vision encoder. Deep Compression Autoencoders (DC-AE) (Chen et al., 2025) increase spatial downsampling beyond $8\times$, while representation autoencoders (Zheng et al., 2026) pair a frozen semantic encoder (such as DINO) with a learned decoder.

**Video generation.** Video diffusion models apply 3D spatiotemporal autoencoders and factorized or joint attention over space and time (Ho et al., 2022; Blattmann et al., 2023; Polyak et al., 2024).

### Few-Step Generation <a id="few-step-generation" name="few-step-generation"></a>

**Progressive and guidance distillation.** Progressive distillation (Salimans & Ho, 2022) iteratively halves the step count of a teacher and introduced $\mathbf{v}$-prediction for numerical stability at low SNR. Meng et al. (2023) distill classifier-free guidance into a single pass conditioned on the guidance scale $\gamma$.

**Consistency and flow maps at scale.** Improved consistency training (iCT) (Song & Dhariwal, 2024) removes the teacher in discrete time, while sCM (Lu & Song, 2025) stabilizes continuous-time consistency training at ImageNet scale using trigonometric paths and tangent normalization. Improved MeanFlow (Geng et al., 2026) regresses directly onto instantaneous velocities, and Boffi et al. (2025) analyze self-distillation across Eulerian, Lagrangian, and compositional flow-map identities.

### Discrete Diffusion <a id="discrete-diffusion-3" name="discrete-diffusion-3"></a>

**Alternative kernels and remasking.** Discrete flow matching (Gat et al., 2024) formulates discrete generation via probability paths on the simplex. Uniform corruption kernels allow tokens to be revised at any step, and Sahoo et al. (2025) connect uniform discrete diffusion to thresholded Gaussian diffusion. ReMDM (Wang et al., 2025) introduces remasking into absorbing diffusion, and Kim et al. (2025) demonstrate the strong effect of confidence-ordered unmasking on reasoning tasks such as Sudoku.

**Diffusion language models.** LLaDA (Nie et al., 2025) trains an 8B masked diffusion language model from scratch, while Dream (Ye et al., 2025) initializes from an autoregressive checkpoint. Block diffusion (Arriola et al., 2025) combines autoregressive generation across blocks with parallel diffusion within blocks, and Fast-dLLM (Wu et al., 2026) adds KV-cache reuse ([Section 11.3](17_chapter_transformers.md#sec_kv-cache)). Zheng et al. (2025) caution that 32-bit Gumbel-max sampling artificially lowers the sampling temperature, which makes reported generative perplexity look better than it is, at the cost of sample entropy.

### Post-Training and Applications Beyond Vision and Text <a id="post-training-and-applications-beyond-vision-and-text" name="post-training-and-applications-beyond-vision-and-text"></a>

**Reinforcement learning and preference optimization.** DDPO (Black et al., 2024) and Flow-GRPO (Liu et al., 2025) apply policy-gradient updates ([Section 15.8](21_chapter_deep-reinforcement-learning.md#sec_rl_sequences)) to the stochastic reverse transitions of diffusion and flow models. Diffusion-DPO (Wallace et al., 2024) adapts direct preference optimization by substituting the diffusion ELBO for the intractable model log-likelihood.

**Audio, robotics and proteins.** DiffWave (Kong et al., 2021) applies diffusion to raw audio waveforms. Diffusion policies (Chi et al., 2023) model multimodal robot action trajectories conditioned on visual observations, avoiding the mode-averaging failure of direct MSE policy regression. Multimodal protein models (Campbell et al., 2024) jointly diffuse continuous 3D atomic coordinates and discrete amino-acid sequences.

[Discussions](https://d2l.discourse.group/t/36894)
