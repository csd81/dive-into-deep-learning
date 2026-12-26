# Generative Adversarial Networks — Part 3 of 3

Part 3 of 3 of [Generative Adversarial Networks](22_chapter_generative-adversarial-networks.md).

## Adversarial Losses Beyond GANs <a id="sec_gan_beyond" name="sec_gan_beyond"></a>

When predicting a single scalar such as a house price, minimizing mean squared error ($L\_2$ loss) is standard practice. On conditional image generation problems, such as super-resolution (mapping a low-resolution thumbnail $c$ to a high-resolution image $x$) or sketch-to-photo translation (pix2pix, Isola et al. (2017)), pixelwise $L\_2$ and $L\_1$ regression losses produce blurry outputs. Many distinct high-resolution textures correspond to the same low-resolution input, and minimizing pixelwise squared error forces the network to output their conditional average $\mathbb{E}[x \mid c]$, a blur that belongs to none of the plausible sharp images. Pairing the regression loss with a discriminator $D(x, c)$ that scores whether the output is a realistic image for condition $c$ restores sharp high-frequency detail.

This mechanism explains why adversarial losses remain widely used even though diffusion and flow-matching models ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)) have replaced standalone GANs for general image synthesis. A learned discriminator still trains one-step generators distilled from multi-step diffusion models, the image autoencoders (tokenizers) on which latent diffusion models operate, and neural audio vocoders that reconstruct speech waveforms from spectrograms. Below, we analyze the conditional-mean averaging effect on a minimal bimodal regression problem, demonstrate why one-step distillation from a high-noise denoising teacher collapses to the conditional mean without a discriminator, and summarize where adversarial losses are used in modern generative pipelines.

<a id="adversarial-losses-adversarial-losses-beyond-gans" name="adversarial-losses-adversarial-losses-beyond-gans"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Conditional Means and Multimodal Targets <a id="conditional-means-and-multimodal-targets" name="conditional-means-and-multimodal-targets"></a>

#### The Conditional-Mean Decomposition <a id="the-conditional-mean-decomposition" name="the-conditional-mean-decomposition"></a>

Let $g(c)$ be a deterministic predictor of $x$ given condition $c$, and let $\mu(c) = \mathbb{E}[x \mid c]$ denote the conditional mean. Adding and subtracting $\mu(c)$ inside $\mathbb{E}[\\|x - g(c)\\|^2]$ eliminates the cross term $2\\,\mathbb{E}[\langle x - \mu(c), \mu(c) - g(c) \rangle] = 0$ (by iterated expectation given $c$), leaving the orthogonal decomposition:

$$
\begin{aligned}
\mathbb{E}\big[(x - g(c))^2\big]
&= \mathbb{E}\big[(x - \mu(c))^2\big] + \mathbb{E}\big[(\mu(c) - g(c))^2\big].
\end{aligned}
$$

<p align="right">(16.7.1)</p>

<a id="eq_beyond_condmean" name="eq_beyond_condmean"></a>

The first term is the irreducible conditional variance $\mathrm{Var}(x \mid c)$, and the second is the squared distance between $g(c)$ and $\mu(c)$. Thus, squared error is uniquely minimized by the conditional mean $g^\star(c) = \mu(c)$. When $p(x \mid c)$ is unimodal and concentrated, $\mu(c)$ is a representative target; when $p(x \mid c)$ is multimodal, $\mu(c)$ falls in the low-density region between modes. Replacing $L\_2$ with $L\_1$ loss $\mathbb{E}[|x - g(c)|]$ merely replaces the conditional mean with the coordinate-wise conditional median (Exercise [Conditional mean versus conditional median ($L\_2$ vs. $L\_1$)](#ex_adversarial-losses-mean-and-median)), which likewise lies outside the support of a symmetric bimodal distribution.

#### A Bimodal Two-Band Benchmark <a id="subsec_gan_beyond_capacity" name="subsec_gan_beyond_capacity"></a>

Consider a 1D conditional distribution with $c \sim \textrm{Uniform}[-1, 1]$ and two parallel data bands separated by an empty corridor:

$$
\begin{aligned}
x &= c + b + 0.05\\,\xi, \\
b &\in \\{-1, +1\\} \textrm{ with probability } \tfrac12 \textrm{ each},
\quad \xi \sim \mathcal{N}(0, 1).
\end{aligned}
$$

<p align="right">(16.7.2)</p>

<a id="eq_beyond_twoband" name="eq_beyond_twoband"></a>

The conditional mean $\mu(c) = c$ runs down the empty corridor between the bands $x = c \pm 1$, achieving $\mathbb{E}[(x - \mu(c))^2] = 1 + 0.05^2 = 1.0025$. By contrast, a predictor that commits to the upper band $g(c) = c + 1$ has squared error $\tfrac12(0) + \tfrac12(2^2) + 0.05^2 = 2.0025$—twice as large. Squared error therefore penalizes committing to a valid data mode.

A conditional discriminator $D(x, c)$, however, estimates the log density ratio ([Section 16.6](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_conditional)):

$$
D^\star(x, c) = \log \frac{p(x, c)}{q(x, c)}.
$$

In the empty corridor where $p(x, c) \approx 0$, $D^\star(x, c)$ is strongly negative, so minimizing the non-saturating adversarial loss $-\log \sigma(D(\hat x, c))$ forces the predictor $\hat x = g(c)$ onto one of the high-density data bands.

We test this by training two identical 2-hidden-layer $\tanh$ MLPs (`g_mse` and `g_adv`) from the same initial weights: `g_mse` minimizes squared error, while `g_adv` trains against a leaky-ReLU discriminator $D(x, c)$ using `d2l.gan_loss_D` and `d2l.gan_loss_G` ([Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence)).

<a id="adversarial-losses-the-capacity-argument-1" name="adversarial-losses-the-capacity-argument-1"></a>

```python
def make_bands(n):
    """Draw n pairs (c, x) from the two bands x = c + b + 0.05 xi."""
    c = torch.rand(n, 1) * 2 - 1
    b = torch.randint(0, 2, (n, 1)) * 2.0 - 1.0
    return c, c + b + 0.05 * torch.randn(n, 1)

torch.manual_seed(0)
g_mse = d2l.make_mlp([1, 32, 32, 1], nn.Tanh())
g_adv = d2l.make_mlp([1, 32, 32, 1], nn.Tanh())
g_adv.load_state_dict(g_mse.state_dict())  # both students start alike
D = d2l.make_mlp([2, 32, 32, 1], nn.LeakyReLU(0.2))
c_data, x_data = make_bands(200)  # a data sample for the plot
```

The first student minimizes squared error with Adam, its learning rate decaying along a cosine from 0.01 to zero over 2,000 steps. We need no experiment to know where it ends: by [Eq. 16.7.1](#eq_beyond_condmean) it should follow the line $x = c$, one unit from each band. It is the control for the second student.

<a id="adversarial-losses-two-bands-1" name="adversarial-losses-two-bands-1"></a>

```python
def train_mse(g, num_steps=2000, batch_size=128, lr=0.01):
    opt = torch.optim.Adam(g.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, num_steps)
    for _ in range(num_steps):
        c, x = make_bands(batch_size)  # a fresh batch at every step
        opt.zero_grad()
        ((g(c) - x) ** 2).mean().backward()
        opt.step()
        sched.step()

train_mse(g_mse)
```

The second student plays the log-loss game, with the losses `d2l.gan_loss_D` and `d2l.gan_loss_G` of [Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence). At each step the critic takes one logistic-regression step on real pairs $(x, c)$ against predicted pairs $(\hat x, c)$, and then the student takes one step on $-\log \sigma\big(D(\hat x, c)\big)$ against the updated critic. The prediction enters the game with the data's observation noise, $\hat x = g(c) + 0.05\\,\xi'$ with a fresh $\xi' \sim \mathcal{N}(0, 1)$, so the two distributions differ in where they put their mass, not in how smooth they are. A game moves more slowly than a regression, so this student gets 8,000 steps; the squared-error student is at its optimum after 2,000, and more steps would not move it.

<a id="adversarial-losses-two-bands-2" name="adversarial-losses-two-bands-2"></a>

```python
def train_adversarial(g, D, num_steps=8000, batch_size=128):
    opt_G = torch.optim.Adam(g.parameters(), lr=1e-3)
    opt_D = torch.optim.Adam(D.parameters(), lr=2e-3)
    for _ in range(num_steps):
        c, x = make_bands(batch_size)
        x_hat = g(c) + 0.05 * torch.randn(batch_size, 1)  # the data's noise
        real, fake = torch.cat([c, x], 1), torch.cat([c, x_hat], 1)
        opt_D.zero_grad()
        d2l.gan_loss_D(D, real, fake.detach()).backward()
        opt_D.step()
        opt_G.zero_grad()
        d2l.gan_loss_G(D, real, fake).backward()
        opt_G.step()

train_adversarial(g_adv, D)
```

Three numbers summarize each student on a grid of 201 inputs: the mean distance from its curve to the nearer band, the mean distance to the conditional mean $x = c$, and the fraction of inputs at which the curve is more than 0.25 from both bands.

<a id="adversarial-losses-the-capacity-argument-2" name="adversarial-losses-the-capacity-argument-2"></a>

```python
cs = torch.linspace(-1, 1, 201).reshape(-1, 1)
with torch.no_grad():
    curves = {'squared error': g_mse(cs), 'adversarial': g_adv(cs)}
for name, x_hat in curves.items():
    to_band = torch.minimum((x_hat - cs - 1).abs(), (x_hat - cs + 1).abs())
    print(f'{name}: {to_band.mean():.2f} from the nearer band, '
          f'{(x_hat - cs).abs().mean():.2f} from x = c, '
          f'{(to_band > 0.25).float().mean():.0%} off the bands')
```

Plotting both learned curves in `curves` over the training sample
`(c_data, x_data)` alongside the dashed conditional mean $x = c$ makes the
difference between regression and adversarial training immediately visible:

<a id="adversarial-losses-the-capacity-argument-3" name="adversarial-losses-the-capacity-argument-3"></a>

```python
d2l.plot([c_data, cs, cs, cs],
         [x_data, curves['squared error'], curves['adversarial'], cs],
         '$c$', '$x$', ['data', 'squared-error student',
                        'adversarial student', '$x = c$'],
         ylim=(-2.2, 3.6), fmts=('C0.', 'C2-', 'C1-', 'k--'),
         figsize=(5.5, 3.2))
```

As predicted, the squared-error model `g_mse` tracks the conditional mean $\mu(c) = c$ down the empty corridor (about one unit from either band, with $100\\%$ of predictions off the bands). The adversarial model `g_adv` commits to valid data bands (a few hundredths from the nearest band on average, with at most $2\\%$ of points crossing the corridor).

Notice the fundamental perception–distortion trade-off (Blau & Michaeli, 2017): even an ideal stochastic sampler $\hat x \sim p(x \mid c)$ has expected squared error $2\\,\mathrm{Var}(x \mid c)$—twice the MSE (or $3\text{ dB}$ lower PSNR) of the blurry conditional mean $\mu(c)$ (Exercise [Perception–distortion trade-off of an ideal sampler](#ex_adversarial-losses-perfect-sampler)). Furthermore, because a deterministic function $g(c)$ can output only one value per input $c$, covering *both* bands simultaneously requires passing a stochastic latent variable $z$ alongside $c$: $\hat x = g(c, z)$ (Exercise [Adding a binary latent variable](#ex_adversarial-losses-latent-bit)).

### Discriminators in Diffusion Distillation <a id="discriminators-in-diffusion-distillation" name="discriminators-in-diffusion-distillation"></a>

#### Denoisers as Conditional Means <a id="denoisers-as-conditional-means" name="denoisers-as-conditional-means"></a>

Diffusion and flow-matching models ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)) train a denoiser network by squared error to predict clean data $x\_0$ from a noisy input $x\_\tau = x\_0 + \tau\xi$ ($\xi \sim \mathcal{N}(0, I)$). By [Eq. 16.7.1](#eq_beyond_condmean), the optimal denoiser computes the posterior conditional mean $\mathbb{E}[x\_0 \mid x\_\tau]$ ([Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising)). At large noise levels $\tau$, many clean images are consistent with $x\_\tau$, so $\mathbb{E}[x\_0 \mid x\_\tau]$ is a blurry average; multi-step samplers avoid returning this average by taking many small steps from high noise down to $\tau \to 0$.

When *distilling* a multi-step diffusion teacher into a fast one-step student generator ([Section 17.8](23_chapter_diffusion-models-04-latent-diffusion-and-transformers.md#sec_diffusion-few-step)), one common approach adds noise $\tau\xi$ to the student's output $\hat x$ and regresses $\hat x$ toward the frozen teacher's denoised estimate $\mathbb{E}[x\_0 \mid \hat x + \tau\xi]$. At high noise $\tau$, however, the teacher's denoised target is itself a conditional mean—pulling the one-step student back toward the blurry average unless an adversarial critic is included.

#### Closed-Form Distillation on the Two-Band Benchmark <a id="subsec_gan_beyond_distillation" name="subsec_gan_beyond_distillation"></a>

On the two-band problem [Eq. 16.7.2](#eq_beyond_twoband), the exact Bayes-optimal denoising teacher at noise level $\tau$ has a closed form. Given a noisy observation $\tilde x = x + \tau\xi$ of a point on band $b \in \\{-1, +1\\}$, $\tilde x \mid c, b \sim \mathcal{N}(c + b, \tau^2 + 0.05^2)$. By Bayes' rule, the posterior log-odds of $b = +1$ versus $b = -1$ are $2(\tilde x - c)/(\tau^2 + 0.05^2)$, giving the posterior mean band center:

$$
\mathbb{E}[c + b \mid \tilde x, c] \\;=\\; c + \tanh\Big(\frac{\tilde x - c}{\tau^2 + 0.05^2}\Big).
$$

<p align="right">(16.7.3)</p>

<a id="eq_beyond_teacher" name="eq_beyond_teacher"></a>

We now equip each student $g(c, z)$ with a 1D Gaussian latent $z \sim \mathcal{N}(0, 1)$ so it has the capacity to cover both bands, and compare three training objectives at teacher noise level $\tau = 2$:

1. *Regression only*: minimizing $\\|\hat x - \mathrm{stop\\_grad}(\text{teacher}(\hat x + \tau\xi, c, \tau))\\|^2$. Because the slope of [Eq. 16.7.3](#eq_beyond_teacher) in $\tilde x$ is at most $(\tau^2 + 0.05^2)^{-1} \approx \tfrac14 \lt  1$ at $\tau = 2$, the fixed-point equation $u = \mathbb{E}\_\xi[\tanh((u + \sqrt{\tau^2 + 0.05^2}\\,\xi)/(\tau^2 + 0.05^2))]$ for the offset $u = g(c, z) - c$ has the unique contraction fixed point $u = 0$ (the empty corridor).
2. *Critic only*: training $g(c, z)$ against a conditional discriminator $D(x, c)$ with `d2l.gan_loss_D` and `d2l.gan_loss_G`.
3. *Critic + regression*: summing the adversarial loss and the teacher regression loss with equal weight (as in Adversarial Diffusion Distillation, ADD, Sauer et al. (2023)).

<a id="adversarial-losses-distillation-on-two-bands-1" name="adversarial-losses-distillation-on-two-bands-1"></a>

```python
def teacher(x_tilde, c, tau):
    """Posterior mean of the band center c + b given x_tilde = x + tau xi."""
    return c + torch.tanh((x_tilde - c) / (tau ** 2 + 0.05 ** 2))

def train_student(g, D, lam, tau=2.0, num_steps=4000, batch_size=128):
    """Train g(c, z) on the critic's loss if D is given, plus lam times the
    squared error toward the teacher's estimate at noise level tau."""
    opt_G = torch.optim.Adam(g.parameters(), lr=1e-3)
    if D is not None:
        opt_D = torch.optim.Adam(D.parameters(), lr=2e-3)
    for _ in range(num_steps):
        c, x = make_bands(batch_size)
        z = torch.randn(batch_size, 1)  # the student's latent
        x_hat = g(torch.cat([c, z], 1)) + 0.05 * torch.randn(batch_size, 1)
        real, fake = torch.cat([c, x], 1), torch.cat([c, x_hat], 1)
        loss_G = 0
        if D is not None:
            opt_D.zero_grad()
            d2l.gan_loss_D(D, real, fake.detach()).backward()
            opt_D.step()
            loss_G = d2l.gan_loss_G(D, real, fake)
        with torch.no_grad():  # the teacher's estimate is a fixed target
            target = teacher(x_hat + tau * torch.randn(batch_size, 1), c, tau)
        loss_G = loss_G + lam * ((x_hat - target) ** 2).mean()
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()
```

A student is now a distribution of outputs at each $c$. The function `band_shares` evaluates it at the 201 inputs of the first experiment and at 64 evenly spaced quantiles of the latent, and returns the mean distance to the nearer band and the shares of outputs within 0.25 of the upper and of the lower band.

<a id="adversarial-losses-distillation-on-two-bands-2" name="adversarial-losses-distillation-on-two-bands-2"></a>

```python
def band_shares(g, cs):
    """Mean distance of g(c, z) to the nearer band, and its shares on the
    upper and the lower band, over the inputs cs and 64 quantiles z."""
    zs = torch.special.ndtri((torch.arange(64) + 0.5) / 64)
    c, z = (v.reshape(-1, 1) for v in torch.meshgrid(
        cs.flatten(), zs, indexing='ij'))
    with torch.no_grad():
        u = g(torch.cat([c, z], 1)) - c  # offset from the corridor
    to_band = torch.minimum((u - 1).abs(), (u + 1).abs())
    return (to_band.mean(), ((u - 1).abs() < 0.25).float().mean(),
            ((u + 1).abs() < 0.25).float().mean())
```

Each student trains from three seeds. Within a seed, the three students start from the same weights and see the same data.

<a id="adversarial-losses-distillation-on-two-bands-3" name="adversarial-losses-distillation-on-two-bands-3"></a>

```python
students = {'regression': (False, 1.0), 'critic': (True, 0.0),
            'critic + regression': (True, 1.0)}
for name, (has_critic, lam) in students.items():
    for seed in range(3):
        torch.manual_seed(seed)
        g = d2l.make_mlp([2, 32, 32, 1], nn.Tanh())
        D = d2l.make_mlp([2, 32, 32, 1], nn.LeakyReLU(0.2))
        train_student(g, D if has_critic else None, lam)
        dist, upper, lower = band_shares(g, cs)
        print(f'{name}, seed {seed}: {dist:.2f} from the nearer band, '
              f'{upper:.0%} upper, {lower:.0%} lower, '
              f'{1 - upper - lower:.0%} off the bands')
```

The three-seed results confirm the fixed-point analysis:

- *Regression onto the high-noise teacher* collapses $100\\%$ of outputs into the empty corridor (about one unit from either band), ignoring the latent $z$.
- *Critic only* and *Critic + regression* both place $98\text{--}99\\%$ of outputs directly on the two data bands (mean distance of a few hundredths, always below $0.1$), splitting probability mass evenly ($\sim 49\\% / 49\\%$) between the upper and lower bands via the latent $z$. Because the bands have narrow width $\sigma = 0.05$, the optimal critic's restoring slope ($\delta / 0.05^2 = 400\delta$) easily dominates the gentle inward pull of the high-noise teacher.

#### Distillation, Autoencoders, and Vocoders at Scale <a id="distillation-autoencoders-and-vocoders-at-scale" name="distillation-autoencoders-and-vocoders-at-scale"></a>

This combination of a regression or perceptual anchor with an adversarial discriminator appears across three major classes of modern generative systems:

1. **Adversarial Diffusion Distillation (ADD and DMD2):** ADD (Sauer et al., 2023) trains a one-step image generator by combining a denoising teacher regression loss with a discriminator built on frozen DINOv2 features, finding the same ordering as our experiment above (teacher regression alone produces blurry images, while adding the discriminator yields sharp one-step samples). Distribution Matching Distillation (DMD, Yin et al. (2024)) uses the difference between a frozen teacher's score $\nabla\_x \log p\_\tau$ and a fake-distribution diffusion model's score $\nabla\_x \log q\_\tau$ to descend $D\_{\textrm{KL}}(q\_\tau \\,\\|\\, p\_\tau)$. We have met this difference before: $\nabla\_x \log p\_\tau - \nabla\_x \log q\_\tau = \nabla\_x \lambda\_\tau$ is the input gradient of the optimal critic $\lambda\_\tau = \log(p\_\tau/q\_\tau)$ between the noised distributions. DMD's generator update is therefore the unweighted ($w = 1$) reverse-KL update of Exercise [Generator weights and their divergences](22_chapter_generative-adversarial-networks-01-notation.md#ex_gan-generator-weight-divergences), with the critic's slope supplied by two score networks instead of a discriminator. Since both distributions are noised, their supports overlap at every noise level $\tau \gt  0$, which is the instance noise of [Disjoint Supports and Vanishing Gradients](22_chapter_generative-adversarial-networks-01-notation.md#subsec_gan_disjoint_supports). DMD2 (Yin et al., 2024) adds an adversarial discriminator against real images so the one-step student can exceed the teacher's quality.
2. **Latent Image Autoencoders (Tokenizers):** Latent diffusion models ([Section 17.7](23_chapter_diffusion-models-04-latent-diffusion-and-transformers.md#sec_diffusion-latent)) compress images into a lower-dimensional latent space using an autoencoder (such as VQGAN or the Stable Diffusion VAE, Esser et al. (2021); Rombach et al. (2022)). Because the compressed latent code leaves fine-grained local texture underdetermined, training the decoder with pixelwise $L\_1/L\_2$ and perceptual (LPIPS) losses is augmented with a patch-level discriminator (PatchGAN) to ensure crisp high-frequency textures.
3. **Neural Speech Vocoders:** Text-to-speech pipelines typically predict a mel-spectrogram (which specifies frame-level frequency magnitudes but discards phase) and use a vocoder such as HiFi-GAN (Kong et al., 2020) to invert the spectrogram into an audio waveform. Because the expected value of a sinusoid $\sin(\omega n + \vartheta)$ over an unknown phase $\vartheta \sim \textrm{Uniform}[-a, a]$ shrinks in amplitude by $\sin(a)/a$ (vanishing completely for $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$, Exercise [Phase ambiguity and waveform averaging in speech vocoders](#ex_adversarial-losses-phase)), waveform regression collapses to silence; HiFi-GAN instead pairs a mel-spectrogram $L\_1$ loss and a feature-matching loss on discriminator activations with multi-period and multi-scale waveform discriminators.

### Comparing the Adversarial Objectives of This Chapter <a id="subsec_gan_beyond_verdict" name="subsec_gan_beyond_verdict"></a>

[Table: Summary of the adversarial objectives analyzed in this chapter](#tab_gan_games) synthesizes the six adversarial formulations studied across this chapter along three dimensions: what the optimal critic estimates, how it scores inputs, and how the critic function class is regularized.

Summary of the adversarial objectives analyzed in this chapter.

<a id="tab_gan_games" name="tab_gan_games"></a>

| objective | optimal critic estimate | scoring rule | critic constraint / regularization | behavior on disjoint supports (at optimal critic) |
|:--|:--|:--|:--|:--|
| log loss / $f$-GAN ([Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan), [Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)) | $\log(p/q)$, or $f'(p/q)$ | single-sample classification | unconstrained | saturates |
| hinge ([Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)) | $\mathrm{sign}\log(p/q)$ | margin classification | unconstrained (or spectral norm) | saturates (linear up to $2/\kappa$ with $\kappa$-Lipschitz critic) |
| MMD ([Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)) | kernel-smoothed $p - q$ (witness) | difference of means | RKHS unit ball | nonzero gradient within kernel bandwidth $s$ |
| Wasserstein-1 ([Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)) | Kantorovich potential | difference of means | 1-Lipschitz ball (e.g., WGAN-GP) | unit slope at any separation |
| RpGAN ([Section 16.3](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_relativistic)) | $\log(p/q) + c$ | pairwise Bradley–Terry ranking | unconstrained | saturates |
| R3GAN: RpGAN + $R\_1 + R\_2$ ([Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence)) | $\log(p/q)$ low-pass filtered below scale $2\sqrt{\gamma}$ | pairwise Bradley–Terry ranking | zero-centered input-gradient penalty on $p$ and $q$ | smooth interpolation across gaps via penalized network |

Compared to iterative diffusion and flow models ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)), adversarial generators offer single-pass inference and sharp outputs on underdetermined inverse problems, balanced against four inherent challenges: (i) no explicit likelihood evaluation, (ii) coupled two-network minimax dynamics requiring tuned gradient penalties, (iii) weak intrinsic penalty for dropped modes ([Mode Dropping](22_chapter_generative-adversarial-networks-01-notation.md#subsec_gan_mode_dropping)), and (iv) potential training instabilities at large scale (Brock et al., 2019). In the next chapter ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)), we turn to diffusion and flow-matching models, which replace minimax training with multi-step iterative denoising.

### Summary <a id="summary-7" name="summary-7"></a>

Minimizing squared error $\mathbb{E}[\\|x - g(c)\\|^2]$ drives a predictor toward the conditional mean $\mu(c) = \mathbb{E}[x \mid c]$ ([Eq. 16.7.1](#eq_beyond_condmean)), which averages across distinct modes whenever the target $x$ is ambiguous given $c$. Pairing the predictor with a conditional discriminator $D(x, c)$ that estimates $\log(p(x, c)/q(x, c))$ penalizes predictions in low-density corridors between modes and forces outputs onto the data manifold, trading up to a twofold increase in MSE ($3\text{ dB}$ in PSNR) for perceptual realism (Blau & Michaeli, 2017). Because a diffusion denoiser likewise computes the posterior mean $\mathbb{E}[x\_0 \mid x\_\tau]$, distilling a one-step generator by regressing directly onto a high-noise denoiser contracts predictions toward the blurry average unless an adversarial critic is included. For the same reason, adversarial discriminators remain essential components of latent image autoencoders, neural speech vocoders, and one-step distilled diffusion generators.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_adversarial-losses-perfect-sampler" name="ex_adversarial-losses-perfect-sampler"></a>**Perception–distortion trade-off of an ideal sampler.** Let $\hat x \sim p(x \mid c)$ be drawn independently of $x$ given $c$, so that the predictor matches the true conditional distribution $p(x \mid c)$ exactly (Blau & Michaeli, 2017).
    1. Use [Eq. 16.7.1](#eq_beyond_condmean) to prove that $\mathbb{E}\big[(x - \hat x)^2\big] = 2\\, \mathbb{E}\big[(x - \mu(c))^2\big]$. How many decibels of PSNR ($10 \log\_{10}(x\_{\max}^2 / \text{MSE})$) does an exact sampler lose relative to the conditional mean $\mu(c)$?
    1. On the two-band distribution [Eq. 16.7.2](#eq_beyond_twoband), compare the expected squared error of the exact sampler against $\mu(c) = c$ ($1.0025$) and the single-band predictor $g(c) = c + 1$ ($2.0025$). Which of the three cannot be distinguished from the true data by an optimal critic $D(x, c)$?
    1. Let $x \sim \mathcal{N}(0, 1)$ and $c = x + \tau\xi$ with independent $\xi \sim \mathcal{N}(0, 1)$. Show that the deterministic linear predictor $\hat x = c / \sqrt{1 + \tau^2}$ matches the marginal distribution $\mathcal{N}(0, 1)$ of $x$, and compute the ratio of its MSE to that of the conditional mean $\mathbb{E}[x \mid c]$ for $\tau \in \\{0.1, 1, 10\\}$.

1. <a id="ex_adversarial-losses-mean-and-median" name="ex_adversarial-losses-mean-and-median"></a>[code] **Conditional mean versus conditional median ($L\_2$ vs. $L\_1$).** Minimizing absolute error $\mathbb{E}[|x - g(c)|]$ yields a conditional median $x\_{\textrm{med}}(c)$ satisfying $P(x \leq x\_{\textrm{med}}(c) \mid c) = \tfrac12$.
    1. If the offset $b$ in [Eq. 16.7.2](#eq_beyond_twoband) takes values $(-1, 0, +1)$ with probabilities $(\tfrac13, \tfrac13, \tfrac13)$ or $(\tfrac14, \tfrac14, \tfrac12)$, find the conditional mean and conditional median in each case and state whether each lies on a data band.
    1. On the two-band problem with asymmetric prior $P(b = +1) = r$, compute the conditional mean as a function of $r$, show that for $r = \tfrac34$ the conditional median lies on the upper band, and characterize the $L\_1$ risk across the corridor $g(c) - c \in (-1, 1)$ when $r = \tfrac12$.
    1. Train a copy of `g_mse` using $L\_1$ loss on the settings from (a) and (b) and compare the learned curves with your analytical predictions.

1. <a id="ex_adversarial-losses-latent-bit" name="ex_adversarial-losses-latent-bit"></a>[code] **Adding a binary latent variable.** ● Augment the student in [A Bimodal Two-Band Benchmark](#subsec_gan_beyond_capacity) with an independent uniform binary latent $z \in \\{-1, +1\\}$ so that $\hat x = g(c, z)$, while the critic still scores $(x, c)$ pairs.
    1. Train one student with squared error and one adversarially, and check which bands $z = -1$ and $z = +1$ map to. Why does the squared-error student ignore $z$?
    1. Implicit Maximum Likelihood Estimation (IMLE, Li & Malik (2018)) minimizes $\mathbb{E}\_{(c, x)}[\min\_{z \in \\{-1, +1\\}} (g(c, z) - x)^2]$ without a critic. Train a student with this loss and explain why taking the minimum over $z$ for each data point forces both latent states to cover distinct bands.

1. <a id="ex_adversarial-losses-ddo-plays-log-loss" name="ex_adversarial-losses-ddo-plays-log-loss"></a>**Direct Discriminative Optimization (DDO).** DDO (Zheng et al., 2025) fine-tunes a likelihood model $q\_\theta$ against a frozen reference copy $q\_{\textrm{ref}}$ by parameterizing the critic directly as the log likelihood ratio $D\_\theta(x) = \log(q\_\theta(x) / q\_{\textrm{ref}}(x))$ and minimizing the logistic discriminator loss $J(\theta) = -\mathbb{E}\_{x \sim p}[\log \sigma(D\_\theta(x))] - \mathbb{E}\_{x \sim q\_{\textrm{ref}}}[\log \sigma(-D\_\theta(x))]$ starting from $\theta = \theta\_{\textrm{ref}}$.
    1. Show that if $q\_\theta = p$, then $D\_\theta(x)$ equals the optimal critic $D^\star(x)$ between $p$ and $q\_{\textrm{ref}}$.
    1. Using $\mathbb{E}\_{x \sim q\_\theta}[\nabla\_\theta \log q\_\theta(x)] = 0$, show that at initialization ($\theta = \theta\_{\textrm{ref}}$, where $D\_\theta(x) = 0$), the gradient $\nabla\_\theta J(\theta)$ equals $\tfrac12$ times the negative log-likelihood gradient $-\nabla\_\theta \mathbb{E}\_{x \sim p}[\log q\_\theta(x)]$.

1. <a id="ex_adversarial-losses-phase" name="ex_adversarial-losses-phase"></a>**Phase ambiguity and waveform averaging in speech vocoders.** Model a single audio frame of length $N$ as a sinusoid $x\_n = \sin(\omega n + \vartheta)$ for $n = 0, \ldots, N - 1$, where the frequency $\omega$ is known from the spectrogram and the phase $\vartheta \sim \textrm{Uniform}[-a, a]$ ($0 \lt  a \leq \pi$) is unobserved.
    1. Show that the conditional mean waveform $\mathbb{E}\_\vartheta[x\_n] = \frac{\sin a}{a}\sin(\omega n)$ has amplitude attenuated by $\frac{\sin a}{a}$ (vanishing to silence when $a = \pi$).
    1. For $\omega = 2\pi k / N$ ($0 \lt  k \lt  N/2$), show that the Discrete Fourier Transform magnitudes $|\hat x\_m|$ are independent of $\vartheta$.
    1. If two adjacent frames are generated with independent phases $\vartheta\_1 \neq \vartheta\_2$, frame-level DFT magnitude losses are zero on each frame individually. What artifact occurs at the frame boundary, and why does a time-domain waveform discriminator detect it?

[Discussions](https://d2l.discourse.group/t/36814)

## Further Reading <a id="sec_gan-further-reading" name="sec_gan-further-reading"></a>

This section connects the core concepts of the chapter (density-ratio estimation, divergence formulations, relativistic objectives, gradient penalties, and adversarial post-training) to the broader literature and open-source implementations.

### Recommended Entry Points and Codebases <a id="recommended-entry-points-and-codebases" name="recommended-entry-points-and-codebases"></a>

1. **Local Convergence and Gradient Penalties:** Mescheder et al. (2018) prove the local convergence theorem cited in [Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence), showing that zero-centered gradient penalties ($R\_1$ and $R\_2$) stabilize alternating gradient updates near equilibrium where weight clipping and one-centered penalties (WGAN-GP) fail. Their [GAN stability repository](https://github.com/LMescheder/GAN_stability) includes implementations of the Dirac-GAN and $R\_1$/$R\_2$ regularizers.
2. **Modernized GAN Baseline (R3GAN):** Huang et al. (2024) combine the relativistic pairing loss with $R\_1 + R\_2$ penalties and modern convolutional blocks, showing that a well-regularized objective eliminates many of the ad-hoc architectural stabilizers of earlier GANs ([official R3GAN repository](https://github.com/brownvc/R3GAN)).
3. **Evaluation Metrics (Precision, Recall, FID, KID):** Kynkaanniemi et al. (2019) introduce the $k$-NN precision and recall metrics of [Precision and Recall](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#subsec_gan_precision_recall), separating sample fidelity from mode coverage. The [StyleGAN3 repository](https://github.com/NVlabs/stylegan3) (Karras et al., 2021) provides reference implementations of full-scale FID, KID, precision, and recall.
4. **Adversarial Diffusion Distillation:** DMD2 (Yin et al., 2024) combines distribution-matching score distillation with a discriminator trained against real images, enabling a one-step student generator to outperform its multi-step diffusion teacher.
5. **Interactive Visualization and Historical Surveys:** The [NIPS 2016 tutorial](https://arxiv.org/abs/1701.00160) (Goodfellow, 2016) and the [ganhacks checklist](https://github.com/soumith/ganhacks) capture early GAN training heuristics, while [GAN Lab](https://poloclub.github.io/ganlab/) (Kahng et al., 2018) visualizes 2D generator and discriminator dynamics in the browser. In a large-scale benchmark, Lucic et al. (2018) demonstrate that many adversarial objectives ([Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)) achieve comparable FID when given equal hyperparameter tuning budgets.

### Objectives and Minimax Dynamics <a id="objectives-and-minimax-dynamics" name="objectives-and-minimax-dynamics"></a>

- **Least-Squares GAN (LSGAN) Coding Schemes:** [Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives) showed that the 0–1 least-squares discriminator evaluates $\tfrac14 \chi^2(p \\,\\|\\, m)$. Mao et al. (2017) analyze general target labels $b$ (real), $a$ (fake), and $c$ (generator target), showing that at the optimal critic the generator objective reduces to $\tfrac14 (a + b - 2c)^2 + \tfrac14 (b - a)^2 \chi^2(p \\,\\|\\, m)$—a positive multiple of the same $\chi^2$ divergence for any $b \neq a$.
- **Output Activations for $f$-GANs:** To ensure the critic output $t$ lies in the domain where the convex conjugate $f^\ast(t)$ is finite ([Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)), Nowozin et al. (2016) apply domain-specific output activations $t(v)$ to the raw network output $v$: identity for forward KL, $-e^{-v}$ for reverse KL ($t \lt  0$), and $\log 2 - \mathrm{softplus}(-v)$ for Jensen–Shannon ($t \lt  \log 2$).
- **General Relativistic Divergences:** Jolicoeur-Martineau (2020) proves that the calibrated optimal value of the relativistic pairing objective ([Section 16.3](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_relativistic)) defines a valid divergence for any concave payoff $\ell$ satisfying $\ell(0) = 0$, $\ell'(0) \neq 0$, and $\sup\_{t \gt  0} \ell(t) \gt  0$.
- **Optimization Algorithms for Bilinear Minimax Problems:** On the bilinear problem $\min\_\theta \max\_\psi \theta\psi$, simultaneous gradient descent of step size $h$ amplifies the distance to the origin by $\sqrt{1 + h^2}$ per step. The *extragradient* method (Korpelevich, 1976) evaluates the gradient at a lookahead trial point, contracting the distance by $\sqrt{1 - h^2 + h^4} \lt  1$ for $0 \lt  h \lt  1$. *Optimistic gradient descent* (Daskalakis et al., 2018) approximates the lookahead using the previous step's gradient, and negative momentum (Gidel et al., 2019) stabilizes alternating updates. While these methods modify the optimizer, large-scale image GANs instead modify the objective via $R\_1$/$R\_2$ gradient penalties ([Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence)).

### Fixed versus Learned Discrepancies <a id="fixed-versus-learned-discrepancies" name="fixed-versus-learned-discrepancies"></a>

Can a generator be trained directly against a fixed two-sample distance without a critic network? Generative Moment Matching Networks (Li et al., 2015) minimize fixed-kernel MMD ([Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)), Implicit Maximum Likelihood Estimation (IMLE) (Li & Malik, 2018) matches each real example to its nearest generated sample to prevent mode dropping, and Sliced Wasserstein generators (Deshpande et al., 2018) average 1D optimal transport distances across random projections. On natural images, however, fixed pixel-space kernels and random projections struggle to capture perceptual differences, motivating adversarial kernel learning in MMD-GAN (Li et al., 2017; Binkowski et al., 2018).

### Architectures, Feature Spaces, and Data Efficiency <a id="architectures-feature-spaces-and-data-efficiency" name="architectures-feature-spaces-and-data-efficiency"></a>

- **Architectural Evolution (2015–2021):** Between DCGAN (Radford et al., 2015) and R3GAN (Huang et al., 2024), architectural advances addressed training stability and high-resolution synthesis: progressive growing (Karras et al., 2017), spectral normalization and self-attention in SAGAN and BigGAN (Miyato et al., 2018; Zhang et al., 2019; Brock et al., 2019), and StyleGAN's latent mapping network, style modulation/demodulation, and alias-free resampling (Karras et al., 2019; Karras et al., 2020; Karras et al., 2021).
- **Feature Spaces and Metric Pitfalls:** Kynkaanniemi et al. (2023) show that Inception-v3 features are heavily shaped by ImageNet class boundaries, whereas self-supervised DINOv2 features align better with human perceptual judgments (Stein et al., 2023; Karras et al., 2024). In addition, aliased image resizing can distort FID (Parmar et al., 2022), and finite-sample FID bias scales as $O(1/n)$ with a model-dependent slope (Chong & Forsyth, 2020).
- **Pretrained Features in the Critic:** Projected GAN (Sauer et al., 2021) and StyleGAN-T (Sauer et al., 2023) apply lightweight discriminator heads on top of frozen pretrained vision backbones, accelerating convergence; when doing so, evaluation should always use an independent feature extractor.
- **Amortizing Gradient Penalties:** Because $R\_1$ and $R\_2$ require second-order backpropagation through the critic, StyleGAN2 evaluates the penalty only once every 16 minibatches (*lazy regularization*, Karras et al. (2020)), while large video diffusion post-training approximates $R\_1$ via finite differences under small Gaussian input perturbations (Lin et al., 2025).
- **Non-Leaking Data Augmentation:** On small datasets, critics rapidly memorize training images ([Section 16.5](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_dcgan)). Adaptive Discriminator Augmentation (ADA) (Karras et al., 2020) and DiffAugment (Zhao et al., 2020) apply invertible, *non-leaking* transformations to both real and generated images inside the gradient path, preventing critic overfitting without corrupting the target distribution.

### Conditioning, Translation, and Modern Hybrid Systems <a id="conditioning-translation-and-modern-hybrid-systems" name="conditioning-translation-and-modern-hybrid-systems"></a>

- **Feature Modulation Layers:** The channelwise affine modulation $a(c) \odot h + b(c)$ in [Section 16.6](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_conditional) appears as Conditional Batch Normalization (De-Vries et al., 2017), FiLM (Perez et al., 2018), Adaptive Instance Normalization (AdaIN) for style transfer (Huang & Belongie, 2017), and spatially varying SPADE for semantic image synthesis (Park et al., 2019).
- **Paired and Unpaired Image-to-Image Translation:** Pix2pix (Isola et al., 2017) pairs a U-Net generator with a patch-level discriminator (PatchGAN) to sharpen $L\_1$ reconstructions. CycleGAN (Zhu et al., 2017) extends translation to unpaired domains by enforcing cycle consistency ($F(G(x)) \approx x$), though cycle-consistent maps can hide source information in high-frequency steganographic perturbations when domains differ in entropy (Chu et al., 2017).
- **Tokenizers, Few-Step Distillation, and Vocoders:** In visual tokenizers (VQGAN, ViTok), adversarial decoder losses trade pixelwise PSNR for perceptual reconstruction quality (Esser et al., 2021; Hansen-Estruch et al., 2025; Hansen-Estruch et al., 2026). In diffusion distillation, LADD (Sauer et al., 2024) (used in FLUX.1-schnell, BlackForestLabs (2024)) and SDXL-Lightning (Lin et al., 2024) apply discriminators directly in latent or patch space, while MeanFlow (Geng et al., 2025) and continuous-time consistency models (Lu & Song, 2025) explore critic-free few-step regression objectives. In speech synthesis, RAF (Lee & Choi, 2026) upgrades BigVGAN (Lee et al., 2023) with the relativistic pairing objective of [Section 16.3](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_relativistic).
- **Likelihood Models as Implicit Critics (DDO):** Direct Discriminative Optimization (Zheng et al., 2025) fine-tunes a likelihood or diffusion model $q\_\theta$ against a frozen reference copy $q\_{\textrm{ref}}$ by parameterizing the critic itself as the log-likelihood ratio $D\_\theta(x) = \beta \log(q\_\theta(x) / q\_{\textrm{ref}}(x))$, eliminating a separate discriminator network (Exercise [Direct Discriminative Optimization (DDO)](#ex_adversarial-losses-ddo-plays-log-loss)).

[Discussions](https://d2l.discourse.group/t/36874)
