# Generative Adversarial Networks — Part 1 of 3

Part 1 of 3 of [Generative Adversarial Networks](22_chapter_generative-adversarial-networks.md).

## Notation <a id="notation" name="notation"></a>

[Table: Notation used in this chapter](#tab_gan_notation) summarizes the notation used across this chapter. Divergences and entropies are measured in nats and follow [Chapter 37](34_chapter_mdl-information-theory.md#chap_mdl-information-theory): $D\_{\textrm{KL}}$ denotes the Kullback–Leibler divergence, $\mathrm{JS}$ the Jensen–Shannon divergence, $H$ differential or discrete entropy, and $H\_b(t)$ the binary entropy of a Bernoulli distribution with parameter $t$.

Notation used in this chapter.

<a id="tab_gan_notation" name="tab_gan_notation"></a>

| symbol | meaning | first used | common alternative |
|:--|:--|:--|:--|
| $p$, $q$, $m = \tfrac12(p + q)$ | data, generator, and balanced mixture densities | [Section 16.1](#sec_basic_gan) | $p\_{\textrm{data}}$, $p\_g$ |
| $x \sim p$, $x' \sim q$; $y \in \\{0, 1\\}$ | real sample, generated sample, and source label ($1$ = real) | [Section 16.1](#sec_basic_gan) | |
| $z \in \mathbb{R}^{d\_z}$, $G$ | latent vector and generator network ($x' = G(z)$) | [Section 16.1](#sec_basic_gan) | |
| $D$; $V(D)$ | critic/discriminator realness logit; minimax value function | [Section 16.1](#sec_basic_gan) | |
| $\rho = p/q$, $\lambda = \log(p/q)$ | density ratio and log density ratio | [Section 16.1](#sec_basic_gan) | |
| $w\_{\textrm{sat}}$, $w\_{\textrm{ns}}$, $w\_{\textrm{Rp}}$ | per-sample generator gradient weights (saturating, non-saturating, relativistic) | [Section 16.1](#sec_basic_gan), [Section 16.3](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_relativistic) | |
| $\eta = p/(p + q)$ | Bayes class posterior $P(y = 1 \mid x)$ | [Section 16.2](#sec_gan_objectives) | |
| $\ell$, $L(\eta)$, $\Delta\_\ell(p, q)$ | margin payoff, conditional Bayes risk, and Bayes-risk gap | [Section 16.2](#sec_gan_objectives) | |
| $D\_f(p \\,\\|\\, q)$; $k(x, x')$ | $f$-divergence with convex function $f$; positive-definite kernel | [Section 16.2](#sec_gan_objectives) | |
| $\Phi(D)$, $d\_{\mathrm{Rp}}(p, q)$ | relativistic pairing objective and pairing divergence | [Section 16.3](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_relativistic) | |
| $R\_1$, $R\_2$; $\gamma$ | zero-centered gradient penalties at real and generated samples; penalty weight | [Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence) | |
| $c$, $e\_c$, $\phi(x)$ | conditioning variable, condition embedding, and feature representation | [Section 16.5](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_dcgan), [Section 16.6](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_conditional) | |

## Generative Adversarial Networks <a id="sec_basic_gan" name="sec_basic_gan"></a>

Goodfellow et al. (2014) introduced *generative adversarial networks* (GANs) by pairing a generator network with a binary classifier, called the *discriminator* or *critic*, that learns to distinguish real data from generated samples, much like the domain classifier used for covariate-shift correction in [Covariate Shift Correction](08_chapter_linear-classification-02-environment-and-distribution-shift.md#subsec_covariate-shift-correction).

Two fundamental questions arise immediately:

1. If a generator fools the discriminator, has it actually learned to match the data distribution $p$?
2. When the discriminator can easily separate generated samples from real data, does its gradient still guide the generator toward $p$?

Because the optimal discriminator for a fixed generator can be derived in closed form, we can answer both questions analytically. We then verify our analysis on a 2D Gaussian problem where exact densities and KL divergences are available in closed form, and finally train a multilayer perceptron generator on Fashion-MNIST images.

<a id="gan-generative-adversarial-networks" name="gan-generative-adversarial-networks"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### From Likelihood to Two-Sample Comparison <a id="from-likelihood-to-two-sample-comparison" name="from-likelihood-to-two-sample-comparison"></a>

#### Implicit Generators <a id="implicit-generators" name="implicit-generators"></a>

Maximum likelihood estimation requires evaluating the model's log-density $\log p\_\theta(x)$ at each observation. By contrast, the generators in this chapter are *implicit*: they sample a latent vector $z \sim \mathcal{N}(0, I\_{d\_z})$ and pass it through a deterministic network $x' = G(z)$. When the latent dimension $d\_z$ is smaller than the data dimension $d\_x$, generated samples lie on a low-dimensional manifold and do not admit a density with respect to Lebesgue measure on $\mathbb{R}^{d\_x}$. Even when $d\_z = d\_x$, computing the induced density via the change-of-variables formula requires $G$ to be invertible with a tractable Jacobian determinant.

Moreover, high test log-likelihood does not guarantee realistic samples (Theis et al., 2016). Consider a mixture of the true data distribution with uniform or Gaussian noise:

$$
\tilde p \\;=\\; 0.01\\, p\_{\textrm{data}} + 0.99\\, p\_{\textrm{noise}}.
$$

<p align="right">(16.1.1)</p>

<a id="eq_gan_noise_mixture" name="eq_gan_noise_mixture"></a>

Because $\tilde p(x) \geq 0.01\\, p\_{\textrm{data}}(x)$ everywhere, its expected log-likelihood falls short of the true data distribution by at most $\log 100 \approx 4.6$ nats—a negligible difference for images, whose log-likelihoods span thousands of nats. Yet 99% of samples drawn from $\tilde p$ are pure noise. Evaluating a sample generator therefore requires inspecting its samples directly.

#### Discriminating Real from Generated Samples <a id="discriminating-real-from-generated-samples" name="discriminating-real-from-generated-samples"></a>

A *two-sample test* checks whether two sets of samples come from the same distribution, and a natural way to implement one is to train a binary classifier to separate them. A GAN uses this classifier to provide gradients to the generator. Let $y \sim \textrm{Bernoulli}(\tfrac12)$ be a balanced source label: if $y = 1$, we draw $x \sim p$ from the data distribution; if $y = 0$, we draw $x \sim q$ from the generator distribution. The marginal distribution of $x$ is the balanced mixture $m = (p + q)/2$.

The *critic* (or *discriminator*) is a function $D: \mathcal{X} \to \mathbb{R}$ that outputs a *realness logit*, so that $\sigma(D(x)) = 1/(1 + e^{-D(x)})$ estimates the posterior probability $P(y = 1 \mid x)$. Following Goodfellow et al. (2014), our code uses `net_D` and `update_D` for the discriminator network, while the text also uses the term *critic* to encompass non-probabilistic scoring networks later in the chapter. (Note that a GAN critic is distinct from the value-function critic in actor–critic reinforcement learning, [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic).)

As shown in Figure: Adversarial training, training alternates between the two networks: the discriminator is updated to separate real minibatches from generated minibatches, and the generator is updated via gradients backpropagated through the discriminator to make its samples harder to classify as fake.

![Adversarial training. The generator $G$ maps latent draws $z$ to generated samples, and the critic $D$ scores both generated and real samples. The critic maximizes its score on real data and minimizes it on generated samples, while the generator uses gradients through $D$ to make the two distributions indistinguishable.](img/mdl-gan-architecture.svg)

<a id="fig_gan" name="fig_gan"></a>

### The Log-Loss Objective <a id="the-log-loss-objective" name="the-log-loss-objective"></a>

Training the discriminator by binary cross-entropy (log loss) on balanced real and generated samples yields the minimax value function of Goodfellow et al. (2014):

$$
V(D) \\;=\\; \mathbb{E}\_{x \sim p}\big[\log \sigma(D(x))\big] + \mathbb{E}\_{x' \sim q}\big[\log \sigma(-D(x'))\big].
$$

<p align="right">(16.1.2)</p>

<a id="eq_gan_V" name="eq_gan_V"></a>

The discriminator maximizes $V(D)$, while the generator affects only the second term and seeks to minimize $V(D)$, resulting in the minimax problem $\min\_G \max\_D V(D)$.

#### The Optimal Critic <a id="the-optimal-critic" name="the-optimal-critic"></a>

For a fixed generator distribution $q$, maximizing [Eq. 16.1.2](#eq_gan_V) decouples pointwise across $x$. At each point $x$, the integrand is $p(x) \log \sigma(D(x)) + q(x) \log \sigma(-D(x))$. Writing $u = \sigma(D(x)) \in (0, 1)$, maximizing the strictly concave function $p \log u + q \log(1-u)$ via the first-order condition $p/u = q/(1-u)$ gives the unique optimum:

$$
\begin{aligned}
\sigma(D^\star(x)) &= \frac{p(x)}{p(x) + q(x)} = P(y = 1 \mid x), \\
D^\star(x) &= \log \frac{p(x)}{q(x)} = \lambda(x).
\end{aligned}
$$

<p align="right">(16.1.3)</p>

<a id="eq_gan_dstar" name="eq_gan_dstar"></a>

Thus, the optimal discriminator outputs the Bayes posterior $P(y = 1 \mid x)$, and its logit $D^\star(x)$ equals the *log density ratio* $\lambda(x) = \log \rho(x)$, where $\rho(x) = p(x)/q(x)$. Even though $q(x)$ has no closed-form density, binary classification estimates $\log(p/q)$ directly from samples. Furthermore, the log-loss objective uniquely pins down the additive constant of $D^\star$: shifting $D^\star$ by any nonzero constant $b$ strictly decreases $V$ (Exercise [Excess loss and the additive constant](#ex_gan-log-loss-game-identifies)), so $D^\star(x) \gt  0$ precisely where $p(x) \gt  q(x)$.

For example, for two unit-variance Gaussians $p = \mathcal{N}(0, 1)$ and $q = \mathcal{N}(\mu, 1)$, the optimal logit is affine in $x$:

$$
\lambda(x) = -\frac{x^2}{2} + \frac{(x - \mu)^2}{2} = \mu \Big(\frac{\mu}{2} - x\Big),
$$

which changes sign at the midpoint $\mu/2$. When $p$ and $q$ have different covariance matrices, $\lambda(x)$ is quadratic in $x$ and requires a nonlinear discriminator.

#### Connection to Jensen–Shannon Divergence <a id="connection-to-jensenshannon-divergence" name="connection-to-jensenshannon-divergence"></a>

Substituting the optimal discriminator $\sigma(D^\star) = p/(2m)$ and $\sigma(-D^\star) = q/(2m)$ back into [Eq. 16.1.2](#eq_gan_V) reveals what the generator minimizes against an optimal discriminator:

$$
\begin{aligned}
V(D^\star) &= \int p \log \frac{p}{2m} + \int q \log \frac{q}{2m} \\
&= D\_{\textrm{KL}}(p \\,\\|\\, m) + D\_{\textrm{KL}}(q \\,\\|\\, m) - 2 \log 2 .
\end{aligned}
$$

Using the definition of the Jensen–Shannon divergence, $\mathrm{JS}(p, q) = \tfrac12 D\_{\textrm{KL}}(p \\,\\|\\, m) + \tfrac12 D\_{\textrm{KL}}(q \\,\\|\\, m)$, we obtain:

$$
\max\_D V(D) = 2\\,\mathrm{JS}(p, q) - 2 \log 2 .
$$

<p align="right">(16.1.4)</p>

<a id="eq_gan_js_value" name="eq_gan_js_value"></a>

Because $\mathrm{JS}(p, q) \geq 0$ with equality if and only if $q = p$, minimizing $\max\_D V(D)$ uniquely recovers the data distribution $q = p$ at the global minimum $-2\log 2$ (where $D^\star(x) = 0$ everywhere and the discriminator is reduced to random guessing).

Expanding $D\_{\textrm{KL}}(p \\,\\|\\, m)$ and $D\_{\textrm{KL}}(q \\,\\|\\, m)$ in terms of differential entropies provides an information-theoretic interpretation:

$$
\mathrm{JS}(p, q) \\;=\\; H(m) - \frac{H(p) + H(q)}{2} \\;=\\; I(x; y).
$$

<p align="right">(16.1.5)</p>

<a id="eq_gan_entropy_gap" name="eq_gan_entropy_gap"></a>

That is, $\mathrm{JS}(p, q)$ equals the mutual information $I(x; y)$ between a sample $x \sim m$ and its binary source label $y$. Because a binary label carries at most $\log 2$ nats of information, $0 \leq \mathrm{JS}(p, q) \leq \log 2$, reaching $\log 2$ whenever $p$ and $q$ have disjoint supports.

#### Disjoint Supports and Vanishing Gradients <a id="subsec_gan_disjoint_supports" name="subsec_gan_disjoint_supports"></a>

Because $\mathrm{JS}(p, q)$ saturates at $\log 2$, the minimax objective becomes constant whenever the supports of $p$ and $q$ do not overlap. For instance, if $p = \delta\_0$ and $q\_\theta = \delta\_\theta$ are point masses on $\mathbb{R}$, then $\mathrm{JS}(p, q\_\theta) = \log 2$ for every $\theta \neq 0$, yielding zero gradient with respect to $\theta$ no matter how close $\theta$ is to $0$. Even when supports overlap in their tails, as for $p = \mathcal{N}(0, 1)$ and $q = \mathcal{N}(\mu, 1)$, $\mathrm{JS}(p, q)$ equals $0.11$, $0.34$, and $0.63$ nats at $\mu = 1, 2, 4$, and at $\mu = 8$ it lies within $10^{-4}$ of $\log 2 \approx 0.6931$. Figure: The Jensen–Shannon divergence between $p = \mathcal{N}(0, 1)$ and… shows the whole curve: it is flat long before the two Gaussians stop overlapping in any formal sense.

![The Jensen–Shannon divergence between $p = \mathcal{N}(0, 1)$ and $q = \mathcal{N}(\mu, 1)$ as a function of the shift $\mu$. The divergence reaches its ceiling $\log 2$ within a few standard deviations. Beyond that the curve is flat, and a flat curve gives the generator no gradient.](img/mdl-gan-js-saturation.svg)

<a id="fig_gan_js_saturation" name="fig_gan_js_saturation"></a>

In high dimensions, disjoint supports are the norm rather than the exception: both natural images and the outputs of a generator $G: \mathbb{R}^{d\_z} \to \mathbb{R}^{d\_x}$ with $d\_z \ll d\_x$ concentrate on low-dimensional manifolds whose intersection typically has measure zero (Arjovsky & Bottou, 2017). When the discriminator separates them perfectly, the minimax value saturates.

The most direct remedy is to make the supports overlap. Suppose we add independent Gaussian noise of scale $s$ to every real and every generated sample before the discriminator sees it. The discriminator then compares two smoothed densities, which are positive everywhere. For the point masses above they are $\mathcal{N}(0, s^2)$ and $\mathcal{N}(\theta, s^2)$, and their divergence is the curve of Figure: The Jensen–Shannon divergence between $p = \mathcal{N}(0, 1)$ and… read at $\mu = \theta/s$: the generator receives a gradient as long as $\theta$ lies within a few multiples of $s$. This is *instance noise* (Sonderby et al., 2017; Arjovsky & Bottou, 2017). Unfortunately the generator now matches the blurred data rather than the data, so $s$ has to be annealed toward zero during training. The idea returns in [Section 16.7](22_chapter_generative-adversarial-networks-03-adversarial-losses-beyond-gans.md#sec_gan_beyond), where the samples are noised by a diffusion model.

### The Generator's Gradient <a id="the-generator-s-gradient" name="the-generator-s-gradient"></a>

In practice, the generator takes gradient steps against a fixed discriminator $D$ rather than minimizing $\max\_D V(D)$ directly. Let us examine the gradient of the generator objective.

#### Saturating versus Non-Saturating Weights <a id="saturating-versus-non-saturating-weights" name="saturating-versus-non-saturating-weights"></a>

In the literal minimax formulation, the generator minimizes $\mathbb{E}\_z[\log \sigma(-D(G(z)))]$ with respect to its parameters $\theta$. Using $\tfrac{d}{du} \log \sigma(-u) = -\sigma(u)$ and $x' = G(z)$, the gradient is:

$$
\begin{aligned}
&\nabla\_\theta \\, \mathbb{E}\_z\big[\log \sigma(-D(G(z)))\big] \\
&\qquad = -\\,\mathbb{E}\_z\big[\sigma(D(x'))\\, \nabla\_\theta D(G(z))\big].
\end{aligned}
$$

Each generated sample $x'$ is pushed uphill along $\nabla\_\theta D(G(z))$, weighted by $\sigma(D(x'))$—the discriminator's estimated probability that $x'$ is real. When the discriminator confidently rejects a sample ($D(x') \ll 0$), this weight $\sigma(D(x')) \approx e^{D(x')}$ becomes exponentially small, causing the generator gradient to *saturate* precisely when the generator most needs to improve.

To avoid this saturation, Goodfellow et al. (2014) trained the generator to maximize the log-probability of its samples being classified as real, minimizing $-\mathbb{E}\_z[\log \sigma(D(G(z)))]$. Since $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$, its gradient is:

$$
\begin{aligned}
&\nabla\_\theta \Big({-\mathbb{E}\_z\big[\log \sigma(D(G(z)))\big]}\Big) \\
&\qquad = -\\,\mathbb{E}\_z\big[\sigma(-D(x'))\\, \nabla\_\theta D(G(z))\big].
\end{aligned}
$$

Both objectives push each sample in the same direction $\nabla\_\theta D(G(z))$, differing only in the per-sample scalar weight:

$$
\begin{aligned}
w\_{\textrm{sat}}(x') &= \sigma(D(x')), \\
w\_{\textrm{ns}}(x') &= \sigma(-D(x')) = 1 - \sigma(D(x')).
\end{aligned}
$$

<p align="right">(16.1.6)</p>

<a id="eq_gan_weights" name="eq_gan_weights"></a>

As shown in Figure: Per-sample generator gradient weights as a function of the…, the *non-saturating* weight $w\_{\textrm{ns}}(x')$ approaches $1$ for confidently rejected samples ($D(x') \ll 0$), whereas $w\_{\textrm{sat}}(x')$ decays as $e^{D(x')}$ (a ratio of $w\_{\textrm{ns}}/w\_{\textrm{sat}} = e^{-D(x')}$, or $20\times$ at $D = -3$ and $148\times$ at $D = -5$).

![Per-sample generator gradient weights as a function of the discriminator logit $D(x')$ on a log scale. For confidently rejected samples ($D(x') \ll 0$), the saturating weight $\sigma(D)$ decays exponentially, whereas the non-saturating weight $\sigma(-D)$ remains near 1.](img/mdl-gan-weights.svg)

<a id="fig_gan_weights" name="fig_gan_weights"></a>

#### Effective Divergence of the Non-Saturating Loss <a id="effective-divergence-of-the-non-saturating-loss" name="effective-divergence-of-the-non-saturating-loss"></a>

What divergence does the non-saturating generator loss descend when the discriminator is held at its optimal response $D = \lambda = \log(p/q)$? Using $\log \sigma(-D) - \log \sigma(D) = -D$, we can decompose the non-saturating objective as:

$$
\begin{aligned}
&-\mathbb{E}\_{x'}\big[\log \sigma(D(x'))\big] \\
&\qquad = \mathbb{E}\_{x'}\big[-D(x')\big] - \mathbb{E}\_{x'}\big[\log \sigma(-D(x'))\big].
\end{aligned}
$$

With $D$ fixed at $\lambda$, the first term on the right has the same gradient with respect to $q$ as the reverse KL divergence $D\_{\textrm{KL}}(q \\,\\|\\, p) = \mathbb{E}\_q[\log(q/p)]$, while the second term is minus the minimax loss, whose gradient is by the envelope theorem that of $2\\,\mathrm{JS}(p, q) = D\_{\textrm{KL}}(p \\,\\|\\, m) + D\_{\textrm{KL}}(q \\,\\|\\, m)$ (Arjovsky & Bottou, 2017) (Exercise [Generator weights and their divergences](#ex_gan-generator-weight-divergences)). Combining the integrals using $\log(q/p) - \log(q/m) = \log(m/p)$ and $p + q = 2m$ yields:

$$
\begin{aligned}
&D\_{\textrm{KL}}(q \\,\\|\\, p) - D\_{\textrm{KL}}(p \\,\\|\\, m) - D\_{\textrm{KL}}(q \\,\\|\\, m) \\
&\qquad = \int q \log \frac{m}{p} + \int p \log \frac{m}{p} \\
&\qquad = \int (p + q) \log \frac{m}{p} \\;=\\; 2\\, D\_{\textrm{KL}}(m \\,\\|\\, p).
\end{aligned}
$$

<p align="right">(16.1.7)</p>

<a id="eq_gan_ns_divergence" name="eq_gan_ns_divergence"></a>

Thus, against an optimal critic, the non-saturating generator descends $2\\,D\_{\textrm{KL}}(m \\,\\|\\, p)$, the *softened reverse KL divergence* (Shannon et al., 2020), which shares the unique global minimum $q = p$.

Inspecting $2\\,D\_{\textrm{KL}}(m \\,\\|\\, p)$ reveals an asymmetry in how errors are penalized:

- Where $q(x) \gt  0$ but $p(x) = 0$ (spurious samples outside the data support), $m(x) \gt  0 = p(x)$ and $D\_{\textrm{KL}}(m \\,\\|\\, p) = \infty$, heavily penalizing unrealistic samples.
- Where $p(x) \gt  0$ but $q(x) = 0$ (dropped modes of the data), $m(x) = p(x)/2$ and the integrand contributes only $p(x) \log \tfrac12$, a small finite penalty.

#### Mode Dropping <a id="subsec_gan_mode_dropping" name="subsec_gan_mode_dropping"></a>

When a generator covers only a subset of the modes of a multimodal distribution $p$, it exhibits *mode dropping* (or *mode collapse*). Suppose $p$ is an equal mixture of two disjoint modes and $q$ matches one mode perfectly while omitting the other. On the covered mode, $p = q/2$, so $D\_{\textrm{KL}}(q \\,\\|\\, p) = \log 2 \approx 0.69$ nats, $\mathrm{JS}(p, q) \approx 0.22$ nats, and $2\\,D\_{\textrm{KL}}(m \\,\\|\\, p) \approx 0.26$ nats. Dropping half of the data distribution costs only a quarter of a nat. By contrast, maximum likelihood minimizes the forward KL divergence $D\_{\textrm{KL}}(p \\,\\|\\, q)$, which is infinite whenever any part of $p$ is assigned zero density.

Worse still, at the optimal discriminator response $D^\star(x) = \log(p(x)/q(x)) = -\log 2$ on the covered mode, $D^\star$ is constant across the support of $q$, so $\nabla\_\theta D^\star(G(z)) = 0$: the local gradient on the covered mode vanishes and provides no signal pointing toward the missing mode. Even with an imperfect discriminator that assigns, say, $D = 3$ to generated samples on the covered mode and $D = 5$ to real samples on the uncovered mode, each generated sample is weighted only against the fixed zero threshold via $\sigma(-3) \approx 0.05$, and the higher scores on the uncovered real mode never enter the generator update. [Section 16.3](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_relativistic) examines whether comparing generated scores directly against real scores helps address this.

### Verifying the Theory on a 2D Gaussian <a id="verifying-the-theory-on-a-2d-gaussian" name="verifying-the-theory-on-a-2d-gaussian"></a>

To test the theoretical predictions quantitatively, we first train a linear generator on 2D Gaussian data, where $p$, $q$, $\lambda(x) = \log(p(x)/q(x))$, and $D\_{\textrm{KL}}(q \\,\\|\\, p)$ can all be computed in closed form.

#### Alternating Update Rules <a id="alternating-update-rules" name="alternating-update-rules"></a>

We define `update_D`, `update_G`, and the alternating training loop `train_gan` once and save them to `d2l` for reuse across the chapter. First, `update_D` performs one discriminator step maximizing [Eq. 16.1.2](#eq_gan_V) (minimizing binary cross-entropy with label $1$ for real samples and $0$ for detached generated samples). Dividing the summed loss by the batch size estimates $-V(D)$, which equals $2\log 2 \approx 1.386$ when $D = 0$.

<a id="gan-the-update-rules-1" name="gan-the-update-rules-1"></a>

```python
#@save
def update_D(X, Z, net_D, net_G, trainer_D):
    """Update the critic; return its log loss summed over both batches
    (per sample, the sum of two means: 2 log 2 at equilibrium)."""
    trainer_D.zero_grad()
    real_Y = net_D(X)
    # The generator is the fixed player here: detach its output
    fake_Y = net_D(net_G(Z).detach())
    loss_D = (F.binary_cross_entropy_with_logits(
                  real_Y, torch.ones_like(real_Y), reduction='sum') +
              F.binary_cross_entropy_with_logits(
                  fake_Y, torch.zeros_like(fake_Y), reduction='sum'))
    loss_D.backward()
    trainer_D.step()
    return loss_D
```

Next, `update_G` performs one generator step minimizing the non-saturating loss $-\mathbb{E}[\log \sigma(D(G(z)))]$, implemented as binary cross-entropy on the recomputed discriminator scores `net_D(net_G(Z))` with target label $1$, which equals $\log 2 \approx 0.693$ per sample when $D = 0$:

<a id="gan-the-update-rules-2" name="gan-the-update-rules-2"></a>

```python
#@save
def update_G(Z, net_D, net_G, trainer_G):
    """Update the generator on the non-saturating loss; return its sum."""
    trainer_G.zero_grad()
    # net_D changed in its half-step, so recompute the scores
    fake_Y = net_D(net_G(Z))
    loss_G = F.binary_cross_entropy_with_logits(
        fake_Y, torch.ones_like(fake_Y), reduction='sum')
    loss_G.backward()  # also fills net_D's .grad (update_D zeroes it)
    trainer_G.step()
    return loss_G
```

`train_gan` alternates `update_D` and `step_G` across minibatches using Adam with $\beta\_1 = 0.5$ (Radford et al., 2015) so that momentum adapts quickly to the changing objective. It also supports an optional per-epoch callback `on_epoch` and exponential moving average `ema`.

<a id="gan-training-1" name="gan-training-1"></a>

```python
#@save
def train_gan(net_D, net_G, data_iter, num_epochs, latent_dim, lr_D, lr_G,
              step_G=update_G, seed=None, on_epoch=None, ema=None):
    """Alternate update_D and step_G over the minibatches with Adam
    (beta_1 = 0.5), calling ema.update(net_G) after every generator step
    and on_epoch(epoch) after each epoch if given; return each epoch's
    per-sample losses (loss_D, the sum of the critic's two batch means,
    and loss_G)."""
    if seed is not None:
        torch.manual_seed(seed)
    trainer_D = torch.optim.Adam(net_D.parameters(), lr=lr_D,
                                 betas=(0.5, 0.999))
    trainer_G = torch.optim.Adam(net_G.parameters(), lr=lr_G,
                                 betas=(0.5, 0.999))
    history = []
    for epoch in range(1, num_epochs + 1):
        loss_D, loss_G, n = 0, 0, 0  # summed on the device, read once
        for X, *_ in data_iter:  # labels, if any, are ignored
            Z = torch.randn(X.shape[0], latent_dim, device=X.device)
            loss_D += update_D(X, Z, net_D, net_G, trainer_D).detach()
            loss_G += step_G(Z, net_D, net_G, trainer_G).detach()
            if ema is not None:
                ema.update(net_G)
            n += X.shape[0]
        history.append(torch.stack([loss_D, loss_G]) / n)
        if on_epoch is not None:
            on_epoch(epoch)
    return torch.stack(history).cpu().numpy()
```

#### A Linear Generator with Known Densities <a id="subsec_gan_training" name="subsec_gan_training"></a>

We generate 1,000 training points from $x = z A + b$ with $z \sim \mathcal{N}(0, I\_2)$, so that the true data distribution is the tilted elliptical Gaussian $p = \mathcal{N}(b, A^\top A)$.

<a id="gan-data-and-models-1" name="gan-data-and-models-1"></a>

```python
torch.manual_seed(0)
Z = torch.normal(0.0, 1.0, (1000, 2))
A = torch.tensor([[1.0, 2.0], [-0.1, 0.5]])
b = torch.tensor([1.0, 2.0])
data = Z @ A + b
print(f'covariance of the data distribution:\n{A.T @ A}')
```

The generator is a single linear layer $G(z) = z A\_q + \mu\_q$, which induces the Gaussian distribution $q = \mathcal{N}(\mu\_q, A\_q^\top A\_q)$. Because the log density ratio between two Gaussians with different covariances is quadratic, the discriminator uses a 3-layer MLP with two hidden layers of 16 leaky ReLU units (negative slope $0.2$; Exercise [Saturating critic activations](#ex_gan-dead-critic) examines what happens when saturating $\tanh$ activations are used instead).

<a id="gan-data-and-models-2" name="gan-data-and-models-2"></a>

```python
def make_nets(seed=7):
    """The linear generator and the critic, all weights and offsets drawn
    from N(0, 0.02^2) by a generator seeded with seed."""
    gen = torch.Generator().manual_seed(seed)
    net_G = nn.Sequential(nn.Linear(2, 2))
    net_D = nn.Sequential(nn.Linear(2, 16), nn.LeakyReLU(0.2),
                          nn.Linear(16, 16), nn.LeakyReLU(0.2),
                          nn.Linear(16, 1))
    for w in [*net_G.parameters(), *net_D.parameters()]:
        nn.init.normal_(w, 0, 0.02, generator=gen)
    return net_G, net_D
```

We train for 20 epochs with batch size 8, setting `lr_D=0.05` and `lr_G=0.005` so the discriminator tracks its optimal response as the generator moves.

<a id="gan-training-2" name="gan-training-2"></a>

```python
data_iter = d2l.load_array((data,), batch_size=8)
net_G, net_D = make_nets()
history = train_gan(net_D, net_G, data_iter, num_epochs=20, latent_dim=2,
                    lr_D=0.05, lr_G=0.005, seed=1)
with torch.no_grad():
    fake = net_G(torch.normal(0, 1, (200, 2)))
```

We now plot the per-epoch critic and generator losses in `history` against
their theoretical equilibrium values ($2\log 2$ and $\log 2$) alongside a
scatter plot of real (`data`) and generated (`fake`) samples:

<a id="gan-training-3" name="gan-training-3"></a>

```python
fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3.2))
epochs = list(range(1, len(history) + 1))
d2l.plot(epochs, [history[:, 0], history[:, 1], [2 * math.log(2)] * len(epochs),
                  [math.log(2)] * len(epochs)],
         'epoch', 'loss',
         legend=['critic', 'generator', '2 log 2', 'log 2'],
         fmts=('C0-', 'C1--', 'C0:', 'C1:'), axes=axes[0])
d2l.plot([data[:100, 0], fake[:100, 0]], [data[:100, 1], fake[:100, 1]],
         legend=['real', 'generated'], fmts=('C0.', 'C1.'), axes=axes[1])
fig.tight_layout()
```

Within 10 epochs, the discriminator loss rises to the equilibrium value $2\log 2$, the generator loss settles to $\log 2$, and the generated point cloud matches the target ellipse.

#### Quantifying the Fit in Nats <a id="subsec_gan_fit" name="subsec_gan_fit"></a>

Because $G(z) = z A\_q + \mu\_q$ defines a Gaussian $q = \mathcal{N}(\mu\_q, \Sigma\_q)$ with $\Sigma\_q = A\_q^\top A\_q$, we can evaluate the exact KL divergence $D\_{\textrm{KL}}(q \\,\\|\\, p)$ in $d\_x$ dimensions (Kullback, 1959):

$$
\begin{aligned}
&D\_{\textrm{KL}}\big(\mathcal{N}(\mu\_0, \Sigma\_0) \\,\\|\\, \mathcal{N}(\mu\_1, \Sigma\_1)\big) \\
&\qquad = \tfrac12 \Big[ \mathrm{tr}(\Sigma\_1^{-1} \Sigma\_0)
+ (\mu\_1 - \mu\_0)^\top \Sigma\_1^{-1} (\mu\_1 - \mu\_0) \\
&\qquad\qquad - d\_x + \log \tfrac{\det \Sigma\_1}{\det \Sigma\_0} \Big].
\end{aligned}
$$

<p align="right">(16.1.8)</p>

<a id="eq_gan_mvn_kl" name="eq_gan_mvn_kl"></a>

<a id="gan-quantifying-the-fit" name="gan-quantifying-the-fit"></a>

```python
def generator_gaussian(net_G):
    A_qT, b_q = net_G[0].weight.detach(), net_G[0].bias.detach()
    return b_q, A_qT @ A_qT.T  # nn.Linear stores A_q.T

def kl_gaussians(mu0, S0, mu1, S1):
    diff = mu1 - mu0
    return 0.5 * (torch.trace(torch.linalg.solve(S1, S0))
                  + diff @ torch.linalg.solve(S1, diff) - len(mu0)
                  + torch.logdet(S1) - torch.logdet(S0))

mu_p, Sigma_p = b, A.T @ A
for name, net in [('at initialization', make_nets()[0]),
                  ('after training   ', net_G)]:
    mu_q, Sigma_q = generator_gaussian(net)
    print(f'KL(q || p) {name}: '
          f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.3f} nats')
```

Without ever evaluating the density of $q$, adversarial training reduces $D\_{\textrm{KL}}(q \\,\\|\\, p)$ from $\sim 8$ nats at initialization (dominated by the low entropy of the initial $\mathcal{N}(0, 0.02^2)$ weights) to a few hundredths of a nat.

#### Verifying the Learned Log Density Ratio <a id="subsec_gan_verify_critic" name="subsec_gan_verify_critic"></a>

To test whether a trained discriminator accurately recovers $\lambda(x) = \log(p(x)/q(x))$ ([Eq. 16.1.3](#eq_gan_dstar)), we fix a generator $q$ with $A\_q = [[1, 2], [-0.5, 0.5]]$ and $\mu\_q = (1.5, 1.5)$ ($D\_{\textrm{KL}}(q \\,\\|\\, p) \approx 3.4$ nats) and train a fresh discriminator against this frozen $q$ for 2,000 steps.

<a id="gan-verifying-the-optimal-critic-1" name="gan-verifying-the-optimal-critic-1"></a>

```python
net_G_q, net_D_q = make_nets()  # a fresh critic
with torch.no_grad():  # the hand-set generator; nn.Linear stores A_q.T
    net_G_q[0].weight.copy_(torch.tensor([[1.0, -0.5], [2.0, 0.5]]))
    net_G_q[0].bias.copy_(torch.tensor([1.5, 1.5]))
trainer_D = torch.optim.Adam(net_D_q.parameters(), lr=0.01)
torch.manual_seed(2)
for _ in range(2000):  # critic-only steps against the frozen generator
    X = data[torch.randint(0, len(data), (256,))]
    Zb = torch.normal(0, 1, (256, 2))
    update_D(X, Zb, net_D_q, net_G_q, trainer_D)
```

We evaluate both the discriminator logit $D(x)$ and the exact log density ratio $\lambda(x)$ across 200 real and 200 generated points, reporting their correlation and explained variance $R^2$.

<a id="gan-verifying-the-optimal-critic-2" name="gan-verifying-the-optimal-critic-2"></a>

```python
def gaussian_logpdf(x, mu, Sigma):
    diff = x - mu
    sol = torch.linalg.solve(Sigma, diff.T).T
    return -0.5 * ((diff * sol).sum(1)
                   + torch.logdet(2 * torch.pi * Sigma))

mu_q, Sigma_q = generator_gaussian(net_G_q)
with torch.no_grad():
    xs = torch.cat([data[:200], net_G_q(torch.normal(0, 1, (200, 2)))])
    lam = (gaussian_logpdf(xs, b, A.T @ A)
           - gaussian_logpdf(xs, mu_q, Sigma_q))
    D_out = net_D_q(xs).squeeze()
r2 = 1 - ((D_out - lam) ** 2).mean() / ((lam - lam.mean()) ** 2).mean()
print(f'correlation {torch.corrcoef(torch.stack([lam, D_out]))[0, 1]:.3f}, '
      f'R^2 {r2:.3f}')
```

Plotting the critic logits `D_out` against the exact log density ratio `lam`
across the 200 real and 200 generated samples visualizes how closely $D(x)$
tracks the identity line $D = \lambda$:

<a id="gan-the-learned-density-ratio-1" name="gan-the-learned-density-ratio-1"></a>

```python
lims = [float(lam.min()), float(lam.max())]
d2l.plot([lam[:200], lam[200:], lims], [D_out[:200], D_out[200:], lims],
         r'analytic $\lambda = \log(p/q)$', 'critic output $D$',
         legend=['at real samples', 'at generated samples', r'$D = \lambda$'],
         fmts=('C0.', 'C1.', 'k--'), figsize=(4.2, 3.4))
```

The learned logits closely track the true log density ratio ($\text{correlation} \approx 0.98$, $R^2 \gt  0.90$). Deviations appear only at extreme negative values of $\lambda$ (generated samples where $p(x) \approx 0$): the piecewise-linear leaky-ReLU network extrapolates linearly rather than quadratically into the tails, and because $\tfrac{d}{dD}[-\log \sigma(-D)] = \sigma(D) \ll 1$ when $D \ll 0$, the log loss exerts almost no gradient to steepen the discriminator further once it is already confident.

#### Saturating versus Non-Saturating Generator Loss <a id="subsec_gan_saturation" name="subsec_gan_saturation"></a>

To compare the saturating and non-saturating weights ([Eq. 16.1.6](#eq_gan_weights)) when the generator starts far from the data, we shift the initial generator bias by $(-6, 6)$ ($\sim 8$ units from the data mean, $D\_{\textrm{KL}}(q \\,\\|\\, p) \approx 345$ nats) and compare `update_G` against `update_G_saturating`, which minimizes $\mathbb{E}\_z[\log \sigma(-D(G(z)))]$ directly.

<a id="gan-saturating-and-non-saturating-losses-compared-2" name="gan-saturating-and-non-saturating-losses-compared-2"></a>

```python
def update_G_saturating(Z, net_D, net_G, trainer_G):
    trainer_G.zero_grad()
    fake_Y = net_D(net_G(Z))
    # log sigma(-D) is minus the cross-entropy under the label zero
    loss_G = -F.binary_cross_entropy_with_logits(
        fake_Y, torch.zeros_like(fake_Y), reduction='sum')
    loss_G.backward()
    trainer_G.step()
    return loss_G
```

We run three seeds for each generator objective from identical initializations and minibatches (`lr_G=0.01`, `lr_D=0.05`).

<a id="gan-saturating-versus-non-saturating-training-1" name="gan-saturating-versus-non-saturating-training-1"></a>

```python
def far_start():
    """make_nets with the generator's offset moved by (-6, 6)."""
    net_G, net_D = make_nets()
    with torch.no_grad():
        net_G[0].bias += torch.tensor([-6.0, 6.0])
    return net_G, net_D

mu_q, Sigma_q = generator_gaussian(far_start()[0])
print(f'start of every run: KL(q || p) = '
      f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.2f} nats')
torch.manual_seed(3)
Z_show = torch.randn(200, 2)  # one latent sample for every snapshot
runs = {}  # name: (losses, snapshots) of the first run, for the plot
for name, step in [('non-saturating', update_G),
                   ('saturating', update_G_saturating)]:
    kls = []
    for seed in (1, 2, 3):  # both arms see the same minibatches and draws
        net_G_ab, net_D_ab = far_start()
        snaps = {}  # epoch: generated samples
        hist = train_gan(net_D_ab, net_G_ab, data_iter, num_epochs=20,
                         latent_dim=2, lr_D=0.05, lr_G=0.01, step_G=step,
                         seed=seed, on_epoch=lambda epoch: snaps.update(
                             {epoch: net_G_ab(Z_show).detach()}))
        runs.setdefault(name, (hist, snaps))
        mu_q, Sigma_q = generator_gaussian(net_G_ab)
        kls.append(f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.2f}')
    print(f'{name}: final KL(q || p) = {", ".join(kls)} nats')
```

To see why the final KL divergences differ so starkly, we plot the generated
point clouds `snaps` at epochs 5 and 20 for each objective alongside their
critic loss trajectories:

<a id="gan-saturating-and-non-saturating-losses-compared-1" name="gan-saturating-and-non-saturating-losses-compared-1"></a>

```python
fig, axes = d2l.plt.subplots(1, 3, figsize=(10.5, 3.2))
for ax, (name, (hist, snaps)) in zip(axes[:2], runs.items()):
    d2l.plot([data[:150, 0], snaps[5][:, 0], snaps[20][:, 0]],
             [data[:150, 1], snaps[5][:, 1], snaps[20][:, 1]],
             legend=['real', 'epoch 5', 'epoch 20'],
             fmts=('C0.', 'C1+', 'C1.'), axes=ax)
    ax.set_title(name)
epochs = list(range(1, 21))
d2l.plot(epochs, [runs['non-saturating'][0][:, 0],
                  runs['saturating'][0][:, 0], [2 * math.log(2)] * 20],
         'epoch', 'critic loss', legend=['non-saturating', 'saturating',
                                         '2 log 2'],
         fmts=('-', '--', 'k:'), axes=axes[2])
fig.tight_layout()
```

In the first two epochs, both discriminators easily separate the distant generated points from the data, driving the discriminator loss near zero and $D(x') \ll 0$. Because $w\_{\textrm{sat}}(x') = \sigma(D(x')) \approx 0$, the saturating generator stalls completely (still $335\text{--}340$ nats from the data after 20 epochs). By contrast, the non-saturating weight $w\_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ preserves the discriminator's spatial gradient $\nabla\_\theta D(G(z))$, pulling the generator onto the data distribution within 20 epochs ($D\_{\textrm{KL}}(q \\,\\|\\, p)$ of a few hundredths of a nat). Note that $w\_{\textrm{ns}}$ only rescales $\nabla\_\theta D$; it relies on the leaky-ReLU discriminator having a nonzero spatial slope at $x'$.

### Training an MLP GAN on Fashion-MNIST <a id="subsec_gan_fashion_mnist" name="subsec_gan_fashion_mnist"></a>

On images, neither $p(x)$ nor $q(x)$ is known in closed form, so we must monitor sample quality and the training losses. As a first image experiment, we train two leaky-ReLU MLPs on the 60,000 $28 \times 28$ grayscale images of Fashion-MNIST ([Section 3.2](08_chapter_linear-classification-01-softmax-regression.md#sec_fashion_mnist)), scaled to $[-1, 1]$. The generator maps a 100-dimensional latent vector through hidden layers of 256 and 512 units to 784 pixels with a $\tanh$ output activation; the discriminator maps 784 pixels through 512 and 256 units to a single logit. We save the helper `make_mlp` for building simple MLPs in later sections.

<a id="gan-garments-from-noise-5" name="gan-garments-from-noise-5"></a>

```python
#@save
def make_mlp(sizes, act):
    """Linear layers of the given widths with the activation module act
    between them; weights uniform in +-1/sqrt(fan_in), zero biases."""
    layers = []
    for d_in, d_out in zip(sizes[:-1], sizes[1:]):
        linear = nn.Linear(d_in, d_out)  # weights uniform by default
        nn.init.zeros_(linear.bias)
        layers += [linear, act]
    return nn.Sequential(*layers[:-1])
```

Using `make_mlp`, we rescale the 60,000 Fashion-MNIST training images to
$784$-dimensional vectors in $[-1, 1]$, build the minibatch loader
`image_iter`, and instantiate the generator `net_G_img` (ending with `tanh`)
and discriminator `net_D_img`:

<a id="gan-garments-from-noise-1" name="gan-garments-from-noise-1"></a>

```python
torch.manual_seed(0)
fmnist = d2l.FashionMNIST()
# All 60,000 training images as rows of 784 pixels in [-1, 1]
images = fmnist.train.data.reshape(-1, 784).float() / 127.5 - 1
image_iter = d2l.load_array((images,), batch_size=64)
leaky = nn.LeakyReLU(0.2)
net_G_img = nn.Sequential(make_mlp([100, 256, 512, 784], leaky), nn.Tanh())
net_D_img = make_mlp([784, 512, 256, 1], leaky)
```

We train both networks with learning rate $2 \times 10^{-4}$ and batch size 64 for 20 epochs ($\sim 18{,}750$ steps).

<a id="gan-garments-from-noise-2" name="gan-garments-from-noise-2"></a>

```python
history_img = train_gan(net_D_img, net_G_img, image_iter, num_epochs=20,
                        latent_dim=100, lr_D=2e-4, lr_G=2e-4, seed=1)
print(f'last epoch: critic loss {history_img[-1, 0]:.2f}, '
      f'generator loss {history_img[-1, 1]:.2f}')
```

After training, we draw 30 latent vectors from $\mathcal{N}(0, I\_{100})$, pass
them through `net_G_img`, and reshape the outputs to $28 \times 28$ images to
inspect the generated garments:

<a id="gan-garments-from-noise-3" name="gan-garments-from-noise-3"></a>

```python
with torch.no_grad():
    fake_img = net_G_img(torch.randn(30, 100))
d2l.show_images(fake_img.reshape(30, 28, 28), 2, 15, scale=0.9, cmap='gray');
```

We also plot the per-epoch critic and generator losses in `history_img` against
the reference levels $2\log 2$ and $\log 2$:

<a id="gan-garments-from-noise-4" name="gan-garments-from-noise-4"></a>

```python
epochs = list(range(1, len(history_img) + 1))
fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3), sharex=True)
for ax, loss, ref, name, ref_name, fmt in zip(
        axes, history_img.T, (2 * math.log(2), math.log(2)),
        ('critic', 'generator'), ('2 log 2', 'log 2'), ('C0-', 'C1--')):
    d2l.plot(epochs, [loss, [ref] * len(epochs)], 'epoch', f'{name} loss',
             legend=[name, ref_name], fmts=(fmt, 'k:'), axes=ax)
fig.tight_layout()
```

The generated images capture recognizable garment silhouettes (shirts, trousers, shoes, bags), though with grainy pixel noise because an MLP lacks the spatial inductive bias of convolutions. Notice that even after 20 epochs, the discriminator loss ($\sim 1.05$) remains below its equilibrium value $2\log 2 \approx 1.39$ and the generator loss ($\sim 1.4$) above $\log 2 \approx 0.69$. Unlike the 2D Gaussian setting, loss curves alone on images cannot distinguish imperfect generation from discriminator overfitting (Exercise [Finite samples and critic capacity](#ex_gan-finite-sample-critic)) or reveal whether all garment categories are covered equally (Exercise [Class coverage of the Fashion-MNIST generator](#ex_gan-class-coverage)).

### Summary <a id="summary" name="summary"></a>

A generative adversarial network trains an implicit generator $x' = G(z)$ without an explicit likelihood by pairing it with a discriminator (or critic) $D$ that separates real data $x \sim p$ from generated samples $x' \sim q$. Under binary log loss, the optimal discriminator logit recovers the log density ratio $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, and the optimal value function reduces to $\max\_D V(D) = 2\\,\mathrm{JS}(p, q) - 2\log 2$, where $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ is the mutual information between a sample from $m = (p + q)/2$ and its source label. When generated samples are confidently rejected ($D(x') \ll 0$), the literal minimax generator weight $w\_{\textrm{sat}}(x') = \sigma(D(x'))$ vanishes exponentially, whereas the non-saturating generator loss $-\mathbb{E}[\log \sigma(D(G(z)))]$ maintains near-unit weight $w\_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$. Against an optimal discriminator, the non-saturating loss descends $2\\,D\_{\textrm{KL}}(m \\,\\|\\, p)$, which heavily penalizes out-of-support samples while assigning only a bounded penalty to dropped modes.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_gan-log-loss-game-identifies" name="ex_gan-log-loss-game-identifies"></a>**Excess loss and the additive constant.** Let $\eta = p / (p + q)$ and let $D\_{\textrm{b}}(a \\,\\|\\, u)$ be the KL divergence between Bernoulli distributions with parameters $a$ and $u$.
    1. Show that every critic satisfies $V(D^\star) - V(D) = 2\\, \mathbb{E}\_{m}\big[D\_{\textrm{b}}(\eta \\,\\|\\, \sigma(D))\big]$, so that $D^\star$ is the unique maximizer of [Eq. 16.1.2](#eq_gan_V) up to $m$-null sets.
    1. Conclude that $V(D^\star + b) \lt  V(D^\star)$ for every constant $b \neq 0$.
    1. Expand to second order in $b$ to show

       $$V(D^\star + b) - V(D^\star) = -\frac{b^2}{2} \int \frac{p q}{p + q}\\, dx + O(b^3),$$

       with coefficient in $[0, \tfrac12]$. When $p$ and $q$ are nearly disjoint, how tightly do finite samples pin down the additive constant of $D$?

1. <a id="ex_gan-measure-zero-supports" name="ex_gan-measure-zero-supports"></a>**Supports of measure zero.**
    1. A generator $G(z) = z v + \mu\_q$ with a 1D latent $z \in \mathbb{R}$ places its samples on a line in $\mathbb{R}^2$. Show that $\mathrm{JS}(p, q) = \log 2$ against the 2D Gaussian data distribution $p = \mathcal{N}(\mu\_p, A^\top A)$ for every $v$ and $\mu\_q$.
    1. Show that $\mathrm{JS}(\hat p, q) = \log 2$ for the empirical distribution $\hat p$ of the 1,000 training points and every continuous density $q$ (including $q = p$).
    1. For a $\kappa$-Lipschitz critic $D$, use Kantorovich–Rubinstein duality ([Optimal Transport and the Wasserstein Distance](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-optimal-transport)) to show that replacing $p$ by $\hat p$ in [Eq. 16.1.2](#eq_gan_V) changes $V(D)$ by at most $\kappa\\, W\_1(\hat p, p)$. Why does restricting the Lipschitz constant make training on empirical samples informative?

1. <a id="ex_gan-dead-critic" name="ex_gan-dead-critic"></a>[code] **Saturating critic activations.** ● Replace the leaky-ReLU activations in `make_nets` with $\tanh$ units and hidden widths of 5 and 3.
    1. Rerun the non-saturating arm of [Saturating versus Non-Saturating Generator Loss](#subsec_gan_saturation) for five seeds and record the final $D\_{\textrm{KL}}(q \\,\\|\\, p)$ and critic loss.
    1. For a stalled run, inspect the hidden activations and $\\|\nabla\_x D(x)\\|$ at real and generated samples. Why does saturating the critic's hidden units prevent the non-saturating generator loss from recovering?
    1. Both a converged generator ($q = p$) and a constant critic ($D(x) = 0$) yield a critic loss of $2\log 2$. Which diagnostic in this section distinguishes the two?

1. <a id="ex_gan-class-coverage" name="ex_gan-class-coverage"></a>[code] **Class coverage of the Fashion-MNIST generator.** ●
    1. Train LeNet ([Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet)) on Fashion-MNIST, classify 1,000 samples from `net_G_img`, and compare the predicted class histogram against the uniform data distribution.
    1. Repeat for generators trained for 5 and 40 epochs. Does longer training make the class distribution more uniform?
    1. How does forced classification into 10 classes bias the histogram when some generated images are blurry or ambiguous? Relate your findings to mode dropping ([Mode Dropping](#subsec_gan_mode_dropping)).

1. <a id="ex_gan-generator-weight-divergences" name="ex_gan-generator-weight-divergences"></a>**Generator weights and their divergences.** ●● A generator loss $\mathbb{E}\_z[g(D(G(z)))]$ with fixed critic $D$ has gradient $-\mathbb{E}\_z[w(D)\\, \nabla\_\theta D(G(z))]$ where $w = -g'$. Assume $D$ is held at the optimal log density ratio $\lambda = \log(p / q\_{\theta\_0})$ for the current generator $q\_{\theta\_0}$, and write $\rho = e^D = p / q\_{\theta\_0}$.
    1. Using $\int \nabla\_\theta q\_\theta = 0$, show that the unweighted loss $\mathbb{E}\_z[-D(G(z))]$ ($w = 1$) has gradient $\nabla\_\theta D\_{\textrm{KL}}(q\_\theta \\,\\|\\, p)$ at $\theta = \theta\_0$.
    1. For the $f$-divergence $D\_f(p \\,\\|\\, q\_\theta) = \mathbb{E}\_{q\_\theta}[f(p/q\_\theta)]$ ([The f-Divergence Template](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-divergences)), show that $\nabla\_\theta D\_f\big|\_{\theta\_0} = -\mathbb{E}\_z\big[\rho^2 f''(\rho)\\, \nabla\_\theta D(G(z))\big]$, so a weight function $w$ corresponds to the $f$-divergence satisfying $\rho^2 f''(\rho) = w(\log \rho)$.
    1. Identify the divergences corresponding to $w\_{\textrm{sat}}$, $w = 1$, $w(t) = e^t$ (Goodfellow, 2016), and $w\_{\textrm{ns}}$ (Theorem 2.5 of Arjovsky & Bottou (2017)).
    1. Use [Eq. 16.1.7](#eq_gan_ns_divergence) to evaluate $2\\,D\_{\textrm{KL}}(m \\,\\|\\, p)$ when $p$ has $K$ equal disjoint modes and $q$ covers only one of them, and compare its growth in $K$ with $D\_{\textrm{KL}}(q \\,\\|\\, p) = \log K$.

   *Adapted from Stefano Ermon and Aditya Grover's [CS236: Deep Generative Models](https://cs236.stanford.edu).*

1. <a id="ex_gan-finite-sample-critic" name="ex_gan-finite-sample-critic"></a>[extended] **Finite samples and critic capacity.** ●● When the sample size exceeds the number of critic parameters by a factor of $\tilde O(1/\epsilon^2)$, the empirical critic value concentrates within $\epsilon$ of its population value (Arora et al., 2017). Fix the generator to the true data distribution ($G(z) = z A + \mu\_p$, so $q = p$).
    1. Train 2-hidden-layer critics of width 4, 16, 128, and 1,024 on $n \in \\{100, 1000, 10000\\}$ fixed training points from $p$ (Adam at $10^{-3}$, 4,000 steps of batch size 256). Plot the generalization gap between the training loss and the population loss on fresh draws against parameter count.
    1. The Fashion-MNIST critic in [Training an MLP GAN on Fashion-MNIST](#subsec_gan_fashion_mnist) has $\sim 530{,}000$ parameters and trains on 60,000 images. Design and run a test using the Fashion-MNIST test set to check whether its sub-$2\log 2$ loss reflects memorization of the training set or genuine discrepancy between $p$ and $q$.

[Discussions](https://d2l.discourse.group/t/36808)

## Adversarial Objectives and Divergences <a id="sec_gan_objectives" name="sec_gan_objectives"></a>

Most GAN implementations offer several interchangeable training objectives: non-saturating logistic loss, least squares (LSGAN), hinge loss, and Wasserstein loss. [Section 16.1](#sec_basic_gan) analyzed the logistic objective, showing that its optimal discriminator recovers the log density ratio $\lambda(x) = \log(p(x)/q(x))$ and its minimax value is the Jensen–Shannon divergence—a quantity that saturates once the supports of $p$ and $q$ cease to overlap. What divergences do the other objectives measure? And when generated samples lie far from the data, does a vanishing gradient stem from the loss function, the critic architecture, or the underlying divergence?

Every objective in this family modifies either the scoring functions applied to the critic's outputs or the function class $\mathcal{T}$ over which the critic optimizes. Unconstrained critics paired with classification losses evaluate $f$-divergences, which depend only on the pointwise density ratio $p(x)/q(x)$. Constraining the critic to a smooth function class with linear payoffs instead yields *integral probability metrics* (IPMs), such as Maximum Mean Discrepancy (MMD) and the Wasserstein-1 distance ($W\_1$), which remain sensitive to spatial distances even when supports are disjoint. Below, we derive both families and compare their behavior on separated 1D Gaussians and a 2D Gaussian mixture.

<a id="objectives-adversarial-objectives-and-divergences" name="objectives-adversarial-objectives-and-divergences"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="objectives-adversarial-objectives-and-divergences-1" name="objectives-adversarial-objectives-and-divergences-1"></a>

```python
from torch.nn.functional import relu, softplus
```

### A General Template <a id="a-general-template" name="a-general-template"></a>

In [Section 16.1](#sec_basic_gan), the critic received $\log \sigma(D(x))$ on real samples $x \sim p$ and $\log \sigma(-D(x'))$ on generated samples $x' \sim q$. Replacing these log-likelihood terms with general payoff functions $\ell\_p$ and $\ell\_q$ over a critic class $\mathcal{T}$ yields the general adversarial discrepancy:

$$
\begin{aligned}
d(p, q) &= \sup\_{T \in \mathcal{T}} \Bigl\lbrace  \mathbb{E}\_{x \sim p}\big[\ell\_p(T(x))\big] \\
&\qquad\qquad + \mathbb{E}\_{x' \sim q}\big[\ell\_q(T(x'))\big] \Bigr\rbrace .
\end{aligned}
$$

<p align="right">(16.2.1)</p>

<a id="eq_gan_template" name="eq_gan_template"></a>

Setting $\ell\_p(t) = \log \sigma(t)$ and $\ell\_q(t) = \log \sigma(-t)$ with $\mathcal{T}$ unconstrained recovers $2\\,\mathrm{JS}(p, q) - 2\log 2$. Throughout this section, the critic maximizes the sum of expected payoffs (equivalently, minimizes the negative payoffs, which we refer to as the critic loss).

[Table: Taxonomy of adversarial objectives by critic input and function-class…](#tab_gan_objective_families) organizes the chapter's objectives along two axes: whether the critic scores individual samples or real–generated pairs, and whether the critic class $\mathcal{T}$ is unconstrained or regularized.

Taxonomy of adversarial objectives by critic input and function-class constraint.

<a id="tab_gan_objective_families" name="tab_gan_objective_families"></a>

| | unconstrained critic | constrained or penalized critic |
|:---|:---|:---|
| **single-sample critic** | classification losses (logistic, least squares, hinge) $\to$ $f$-divergences of $p/q$ | linear payoffs on an RKHS ball (MMD) or Lipschitz ball ($W\_1$); hinge loss with spectral normalization |
| **pairwise critic** | relativistic pairing loss (RpGAN, [Section 16.3](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_relativistic)) | pairing loss with zero-centered gradient penalties $R\_1 + R\_2$ (R3GAN, [Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence), [Section 16.5](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_dcgan)) |

Note that for any fixed critic $T$, the expectation inside [Eq. 16.2.1](#eq_gan_template) is linear in the distribution $q$. Because the supremum of a family of linear functionals is convex, $d(p, q)$ is always convex in the probability measure $q$ for fixed $p$. However, because the set of distributions $\\{q\_\theta\\}$ parameterized by a neural network $G\_\theta$ is not convex, convexity in distribution space does not imply convexity in the generator parameters $\theta$ (Exercise [Convexity in distribution space versus parameter space](#ex_objectives-convexity-parameterization)).

### Classification Losses and $f$-Divergences <a id="classification-losses-and-f-divergences" name="classification-losses-and-f-divergences"></a>

#### A Two-Outcome Example <a id="a-two-outcome-example" name="a-two-outcome-example"></a>

Consider a binary outcome space (heads and tails) with data distribution $p = (\tfrac34, \tfrac14)$ and generator distribution $q = (\tfrac14, \tfrac34)$, sampled with equal prior probability $\tfrac12$. Given an outcome, the Bayes posterior probability that it came from $p$ is $\eta = p/(p + q)$, which equals $\tfrac34$ for heads and $\tfrac14$ for tails. A blind prediction ($D = 0$) predicts $\tfrac12$ regardless of the outcome. The reduction in expected loss from observing the outcome depends on the classification loss:

- *Log loss*: the optimal prediction $\eta$ achieves binary entropy $H\_b(\tfrac34) = 0.562$ nats versus $\log 2 = 0.693$ nats for a blind guess, saving $0.131\text{ nats} = \mathrm{JS}(p, q)$.
- *Squared error* on probabilities: predicting $\eta$ achieves expected loss $\tfrac34 \cdot \tfrac14 = \tfrac{3}{16}$ versus $\tfrac14$ for predicting $\tfrac12$, saving $\tfrac{1}{16}$.
- *Hinge loss* on a score $t$: the optimal scores $t = +1$ (heads) and $t = -1$ (tails) achieve expected loss $2 \cdot \tfrac14 = \tfrac12$ versus $1$ at $t = 0$, saving $\tfrac12 = \mathrm{TV}(p, q) = \tfrac12 \sum |p - q|$.

Each loss assigns a different nonnegative divergence to the same pair $(p, q)$ based on the same posterior $\eta$. We now show that every margin-based classification loss defines an $f$-divergence.

#### The Bayes-Risk Gap <a id="the-bayes-risk-gap" name="the-bayes-risk-gap"></a>

Symmetric classification losses apply a single margin payoff $\ell$ to $D(x)$ on real samples and to $-D(x')$ on generated samples ($\ell\_p(t) = \ell(t)$, $\ell\_q(t) = \ell(-t)$):

$$
V\_\ell(D) \\;=\\; \mathbb{E}\_{x \sim p}\big[\ell(D(x))\big] + \mathbb{E}\_{x' \sim q}\big[\ell(-D(x'))\big].
$$

<p align="right">(16.2.2)</p>

<a id="eq_gan_margin" name="eq_gan_margin"></a>

Here the signed score $t$ ($+D(x)$ on real data, $-D(x')$ on generated data) is the classification *margin*. At each point $x$, $p(x)\ell(t) + q(x)\ell(-t) = 2m(x)\big[\eta(x)\ell(t) + (1 - \eta(x))\ell(-t)\big]$, where $m = (p+q)/2$ and $\eta(x) = p(x)/(p(x)+q(x))$. The minimum pointwise expected loss at posterior $\eta$ is the *conditional Bayes risk*:

$$
L(\eta) \\;=\\; \inf\_{t} \Bigl\lbrace  \eta \\, \big({-\ell(t)}\big) + (1 - \eta)\\, \big({-\ell(-t)}\big) \Bigr\rbrace .
$$

<p align="right">(16.2.3)</p>

<a id="eq_gan_bayes_risk" name="eq_gan_bayes_risk"></a>

As an infimum of affine functions of $\eta$, $L(\eta)$ is concave on $[0, 1]$. A constant critic ($t = 0$) achieves risk $L(\tfrac12)$. The reduction in risk from observing $x$ is the *Bayes-risk gap*:

$$
\Delta\_\ell(p, q) \\;=\\; L(\tfrac12) - \mathbb{E}\_{x \sim m}\big[L(\eta(x))\big],
$$

<p align="right">(16.2.4)</p>

<a id="eq_gan_bayes_gap" name="eq_gan_bayes_gap"></a>

which determines the optimal value $\sup\_D V\_\ell(D) = 2\Delta\_\ell(p, q) - 2L(\tfrac12)$. By Jensen's inequality and $\mathbb{E}\_m[\eta] = \tfrac12$, $\Delta\_\ell(p, q) \geq 0$.

#### Bayes-Risk Gaps as $f$-Divergences <a id="bayes-risk-gaps-as-f-divergences" name="bayes-risk-gaps-as-f-divergences"></a>

Recall from [The f-Divergence Template](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-divergences) that an $f$-divergence averages a convex function $f$ (with $f(1) = 0$) of the density ratio $\rho(x) = p(x)/q(x)$ under $q$: $D\_f(p \\,\\|\\, q) = \mathbb{E}\_{x \sim q}[f(\rho(x))]$.

**Proposition.** *If the conditional Bayes risk $L$ is finite on $[0, 1]$, then*

$$
\begin{aligned}
\Delta\_\ell(p, q) &= D\_f(p \\,\\|\\, q) \\
\textrm{with}\quad f(u) &= L(\tfrac12) - \frac{u+1}{2}\\, L\\!\left(\frac{u}{u+1}\right),
\end{aligned}
$$

*where $f$ is convex on $[0, \infty)$ with $f(1) = 0$.*

**Proof.** Substituting $u = \rho = p/q$ gives $m = q\\,(u+1)/2$ and $\eta = u/(u+1)$, so

$$
\mathbb{E}\_{x \sim m}\big[L(\eta(x))\big] = \int q \\, \frac{u+1}{2}\\, L\\!\left(\frac{u}{u+1}\right),
$$

and moving $L(\tfrac12) = \int q\\, L(\tfrac12)$ inside the integral yields $\Delta\_\ell(p, q) = \mathbb{E}\_q[f(\rho)]$. Writing the concave function $L(v) = \inf\_j \\{\alpha\_j v + \beta\_j\\}$ as the lower envelope of its tangent lines shows that $(u+1)L(u/(u+1)) = \inf\_j \\{\alpha\_j u + \beta\_j(u+1)\\}$ is concave in $u$; hence $f(u)$ is convex, and $f(1) = L(\tfrac12) - L(\tfrac12) = 0$. $\blacksquare$

Thus, every symmetric classification loss with an unconstrained critic evaluates an $f$-divergence, and its optimal critic $D^\star(x)$ is a monotone *link function* of the log density ratio $\lambda(x) = \log(p(x)/q(x))$.

#### Divergences of Common Classification Losses <a id="divergences-of-common-classification-losses" name="divergences-of-common-classification-losses"></a>

[Table: Classification losses with an unconstrained critic: margin loss…](#tab_gan_loss_divergences) summarizes four standard classification losses, their conditional Bayes risks $L(\eta)$, Bayes-risk gaps $\Delta\_\ell(p, q)$, optimal critic links $D^\star(\lambda)$, and the practical generator losses used with them.

Classification losses with an unconstrained critic: margin loss $-\ell(t)$, Bayes risk $L(\eta)$, Bayes-risk gap $\Delta\_\ell(p, q)$, optimal critic link $D^\star(\lambda)$, and practical generator loss on $D = D(x')$.

<a id="tab_gan_loss_divergences" name="tab_gan_loss_divergences"></a>

| loss | margin loss $-\ell(t)$ | Bayes risk $L(\eta)$ | gap $\Delta\_\ell(p,q)$ | optimal critic link | generator loss |
|:---|:---|:---|:---|:---|:---|
| logistic | $\log(1 + e^{-t})$ | $H\_b(\eta)$ | $\mathrm{JS}(p,q)$ | $\lambda$ | $-\log \sigma(D)$ |
| least squares (LSGAN) | $\tfrac14 (1 - t)^2$, $t = 2D - 1$ | $\eta(1-\eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac12 (D - 1)^2$ |
| squared hinge | $\max(0, 1 - t)^2$ | $4\eta(1-\eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda/2)$ | $-D$ |
| hinge | $\max(0, 1 - t)$ | $2\min(\eta, 1-\eta)$ | $\mathrm{TV}(p,q)$ | $\mathrm{sign} \lambda$ | $-D$ |

In LSGAN (Mao et al., 2017), the critic regresses onto targets $1$ (real) and $0$ (fake), which under $t = 2D - 1$ corresponds to squared margin loss $\tfrac14(1 - t)^2$ and evaluates one-quarter of the Vincze–Le Cam divergence $\chi^2(p \\,\\|\\, m) = \tfrac12 \int (p-q)^2/(p+q)$. The hinge loss (Lim & Ye, 2017) evaluates total variation $\mathrm{TV}(p, q) = \tfrac12 \int |p - q|$, and its optimal critic outputs $\mathrm{sign} \lambda$ (with any value in $[-1, 1]$ optimal at $\eta = \tfrac12$). The squared hinge loss shares the hinge margin and generator objective $-D(x')$, but its smooth link $\tanh(\lambda/2)$ preserves the magnitude of $\lambda$. In practice, each loss uses a non-saturating generator objective (final column) that shares the equilibrium $q = p$.

#### The Fenchel–Young Variational Bound ($f$-GAN) <a id="the-fenchelyoung-variational-bound-f-gan" name="the-fenchelyoung-variational-bound-f-gan"></a>

Because [Eq. 16.2.2](#eq_gan_margin) applies the same payoff to $D$ and $-D$, its Bayes risk satisfies $L(\eta) = L(1 - \eta)$, so every classification gap $\Delta\_\ell(p, q)$ is symmetric in $p$ and $q$ and bounded above by $L(\tfrac12)$ (Exercise [Symmetric $f$-divergences from classification losses](#ex_objectives-divergences-a-loss-can-reach)). Reaching asymmetric or unbounded $f$-divergences such as the forward KL divergence $D\_{\textrm{KL}}(p \\,\\|\\, q)$ requires asymmetric payoffs $\ell\_p \neq \ell\_q$.

Let $f^\ast(t) = \sup\_u \\{ut - f(u)\\}$ be the *convex conjugate* of a convex divergence function $f$. By the Fenchel–Young inequality, $f(u) \geq ut - f^\ast(t)$ for all $u, t$, with equality when $t = f'(u)$. Setting $u = \rho(x) = p(x)/q(x)$ and $t = T(x)$ and taking the expectation under $q$ (using $\mathbb{E}\_q[\rho\\, T] = \mathbb{E}\_p[T]$) yields the variational lower bound of $f$-GAN (Nowozin et al., 2016) ([The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-f-gan-dual)):

$$
D\_f(p \\,\\|\\, q) \\;\geq\\; \mathbb{E}\_{x \sim p}\big[T(x)\big] - \mathbb{E}\_{x' \sim q}\big[f^\ast(T(x'))\big].
$$

<p align="right">(16.2.5)</p>

<a id="eq_gan_fgan_bound" name="eq_gan_fgan_bound"></a>

This matches our template [Eq. 16.2.1](#eq_gan_template) with $\ell\_p(t) = t$ and $\ell\_q(t) = -f^\ast(t)$, and is tight at the optimal critic $T^\star(x) = f'(\rho(x))$ (Exercise [Jensen–Shannon convex conjugate](#ex_objectives-variational-bound-eqref-eq)). For the forward KL divergence, $f(u) = u \log u$ has conjugate $f^\ast(t) = e^{t-1}$ and optimal critic $T^\star(x) = 1 + \log \rho(x) = 1 + \lambda(x)$.

#### Verifying Critic Link Functions Empirically <a id="subsec_gan_objectives_critics" name="subsec_gan_objectives_critics"></a>

We now verify that critics trained under the logistic, least-squares, hinge, and forward-KL objectives learn their respective theoretical link functions of $\lambda(x)$: $\lambda$, $\sigma(\lambda)$, $\mathrm{sign} \lambda$, and $1 + \lambda$. We define $p$ as a uniform mixture of three 2D Gaussians and construct a perturbed 3-component mixture $q$ so that $\lambda(x)$ is known analytically everywhere.

<a id="objectives-one-testbed-four-losses-1" name="objectives-one-testbed-four-losses-1"></a>

```python
#@save
mu_p = np.array([[0.0, 2.4], [-2.1, -1.2], [2.1, -1.2]])     # data
A_p = np.stack([0.7 * np.eye(2)] * 3)

mu_q = np.array([[0.2, 2.6], [-2.3, -1.0], [2.0, -1.3]])     # hand-set q
A_q = np.stack([np.diag([0.8, 0.55]), np.diag([0.5, 0.6]),
                np.array([[0.65, 0.2], [-0.1, 0.7]])])

#@save
def mixture_logpdf(x, mus, As):
    """Log density of the uniform mixture of Gaussians N(mu_k, A_k^T A_k)."""
    comps = []
    for mu, A in zip(mus, As):
        Sigma, diff = A.T @ A, x - mu
        sol = np.linalg.solve(Sigma, diff.T).T
        comps.append(-0.5 * ((diff * sol).sum(1)
                             + np.linalg.slogdet(2 * np.pi * Sigma)[1]))
    return np.logaddexp.reduce(np.stack(comps) - np.log(len(mus)), axis=0)

#@save
def sample_mixture(n, mus, As, rng):
    """n draws from the uniform mixture of Gaussians mu_k + z A_k."""
    k = rng.integers(0, len(mus), n)
    z = rng.standard_normal((n, 2))
    return np.einsum('ni,nij->nj', z, As[k]) + mus[k]
```

On a fixed grid, quadrature gives $\mathrm{JS}(p, q)$ for any mixture $q$ of this form. Later in the section the same function scores a trained generator after every step.

<a id="objectives-js-by-quadrature" name="objectives-js-by-quadrature"></a>

```python
#@save
grid_1d = np.linspace(-7.0, 7.0, 281)
grid_2d = np.stack([g.ravel() for g in np.meshgrid(grid_1d, grid_1d)], axis=1)
cell_area = (grid_1d[1] - grid_1d[0]) ** 2

#@save
def js_mixtures(mus_q, As_q, mus_p=mu_p, As_p=A_p):
    """JS(p, q) between two known mixtures, p the data by default, by
    quadrature on grid_2d."""
    logp = mixture_logpdf(grid_2d, mus_p, As_p)
    logq = mixture_logpdf(grid_2d, mus_q, As_q)
    p, q = np.exp(logp), np.exp(logq)
    logm = np.log(np.maximum((p + q) / 2, 1e-300))
    return 0.5 * (p * (logp - logm) + q * (logq - logm)).sum() * cell_area

print(f'JS(p, q) for the hand-set q: {js_mixtures(mu_q, A_q):.3f} nats')
```

The hand-set $q$ is a few hundredths of a nat from the data, a mismatch of the size a generator meets late in training. The critic is a small leaky-ReLU network with two hidden layers of 64 units.

<a id="objectives-one-testbed-four-losses-3" name="objectives-one-testbed-four-losses-3"></a>

```python
#@save
TRUNC_STD = 0.8796  # standard deviation of N(0, 1) truncated at +-2

#@save
def make_critic():
    """Leaky-ReLU MLP with LeCun-normal weights and zero biases."""
    D = nn.Sequential(nn.Linear(2, 64), nn.LeakyReLU(0.2),
                      nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1))
    for layer in D[::2]:  # weight std 1/sqrt(fan_in) after truncation
        s = layer.in_features ** -0.5 / TRUNC_STD
        nn.init.trunc_normal_(layer.weight, std=s, a=-2 * s, b=2 * s)
        nn.init.zeros_(layer.bias)
    return D
```

Each loss is stored as a pair, the critic's loss and the generator's loss of [Table: Classification losses with an unconstrained critic: margin loss…](#tab_gan_loss_divergences), both written on the critic's scores `r` of a real batch and `f` of a generated one.

<a id="objectives-loss-pairs" name="objectives-loss-pairs"></a>

```python
losses = {  # name: (critic loss, generator loss), both on the scores r, f
    'logistic': (lambda r, f: (softplus(-r) + softplus(f)).mean(),
                 lambda r, f: softplus(-f).mean()),
    'least squares': (lambda r, f: ((r - 1) ** 2 + f ** 2).mean() / 2,
                      lambda r, f: ((f - 1) ** 2).mean() / 2),
    'hinge': (lambda r, f: (relu(1 - r) + relu(1 + f)).mean(),
              lambda r, f: -f.mean()),
    'squared hinge': (lambda r, f: (relu(1 - r) ** 2 + relu(1 + f) ** 2).mean(),
                      lambda r, f: -f.mean()),
}
```

A link describes the best response to a fixed $q$, so we train a fresh critic against the hand-set $q$ under three of the losses, and a fourth to maximize the forward-KL bound $\mathbb{E}\_p[T] - \mathbb{E}\_q[e^{T-1}]$.

<a id="objectives-what-each-critic-estimates" name="objectives-what-each-critic-estimates"></a>

```python
#@save
to_t = lambda a: torch.tensor(a, dtype=torch.float32)

def best_response(critic_loss, seed=0, steps=3000, batch=512, lr=1e-3):
    """Fresh critic trained against the fixed q, as a NumPy function."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    D = make_critic()
    opt = torch.optim.Adam(D.parameters(), lr)
    for _ in range(steps):
        X = to_t(sample_mixture(batch, mu_p, A_p, rng))
        Y = to_t(sample_mixture(batch, mu_q, A_q, rng))
        opt.zero_grad()
        critic_loss(D(X), D(Y)).backward()
        opt.step()
    return lambda x: D(to_t(x)).squeeze(-1).detach().numpy()

kl_dual = lambda r, f: -(r.mean() - torch.exp(f - 1).mean())
critics = {name: best_response(losses[name][0])
           for name in ('logistic', 'least squares', 'hinge')}
critics['forward KL'] = best_response(kl_dual)
```

We evaluate each trained critic at 300 points from $p$ and 300 from $q$, plotting its output against the true log density ratio $\lambda(x)$ alongside the theoretical link function (dashed curve).

<a id="objectives-critic-links-1" name="objectives-critic-links-1"></a>

```python
rng = np.random.default_rng(7)
pts = np.concatenate([sample_mixture(300, mu_p, A_p, rng),
                      sample_mixture(300, mu_q, A_q, rng)])
lam = mixture_logpdf(pts, mu_p, A_p) - mixture_logpdf(pts, mu_q, A_q)
lam_line = np.linspace(lam.min(), lam.max(), 200)
links = {'logistic': lambda l: l, 'least squares': lambda l: 1 / (1 + np.exp(-l)),
         'hinge': np.sign, 'forward KL': lambda l: 1 + l}
fig, axes = d2l.plt.subplots(1, 4, figsize=(12, 3))
for ax, (name, link) in zip(axes, links.items()):
    out = critics[name](pts)
    d2l.plot([lam[:300], lam[300:], lam_line],
             [out[:300], out[300:], link(lam_line)], xlabel=r'$\lambda$',
             fmts=('.', '.', 'k--'), axes=ax,
             legend=['x ~ p', "x' ~ q", 'link'] if name == 'logistic' else None)
    ax.set_title(name)
axes[0].set_ylabel('critic output')
fig.tight_layout()
```

All four networks track their predicted theoretical links of $\lambda(x)$: the identity $\lambda$, the sigmoid $\sigma(\lambda)$, the step function $\mathrm{sign} \lambda$, and the shifted identity $1 + \lambda$. Note the wider scatter of the hinge critic near $\lambda = 0$, where any output in $[-1, 1]$ achieves the minimum conditional risk.

### Integral Probability Metrics <a id="integral-probability-metrics" name="integral-probability-metrics"></a>

Whereas $f$-divergences pair an unconstrained critic with nonlinear payoffs, *integral probability metrics* (IPMs) use linear payoffs $\ell\_p(t) = t$ and $\ell\_q(t) = -t$ while restricting the critic to a symmetric function class $\mathcal{F}$ ([Integral Probability Metrics and MMD](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-ipm-mmd)):

$$
d\_{\mathcal{F}}(p, q) \\;=\\; \sup\_{T \in \mathcal{F}} \Bigl\lbrace  \mathbb{E}\_{x \sim p}\big[T(x)\big] - \mathbb{E}\_{x' \sim q}\big[T(x')\big] \Bigr\rbrace .
$$

<p align="right">(16.2.6)</p>

<a id="eq_gan_ipm" name="eq_gan_ipm"></a>

Without a constraint on $\mathcal{F}$, scaling $T$ by an arbitrary positive constant would send the difference of expectations to $+\infty$ whenever $p \neq q$. When $\mathcal{F}$ consists of smooth functions, $d\_{\mathcal{F}}(p, q)$ depends on the spatial geometry of $\mathcal{X}$ rather than just the pointwise ratio $p(x)/q(x)$.

#### Maximum Mean Discrepancy (MMD) <a id="maximum-mean-discrepancy-mmd" name="maximum-mean-discrepancy-mmd"></a>

Given a positive-definite kernel $k(x, x')$, such as the Gaussian RBF kernel $k(x, x') = \exp(-\\|x - x'\\|^2/(2s^2))$ with bandwidth $s$, choosing $\mathcal{F}$ to be the unit ball of the reproducing kernel Hilbert space (RKHS) associated with $k$ yields the *Maximum Mean Discrepancy* (Gretton et al., 2012) ([Integral Probability Metrics and MMD](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-ipm-mmd)), whose squared value has a closed form in terms of pairwise kernel expectations:

$$
\begin{aligned}
\mathrm{MMD}^2(p, q)
&= \mathbb{E}\_{x, \tilde x \sim p}\big[k(x, \tilde x)\big] + \mathbb{E}\_{x', \tilde x' \sim q}\big[k(x', \tilde x')\big] \\
&\quad - 2\\, \mathbb{E}\_{x \sim p,\\, x' \sim q}\big[k(x, x')\big].
\end{aligned}
$$

<p align="right">(16.2.7)</p>

<a id="eq_gan_mmd2" name="eq_gan_mmd2"></a>

The optimal test function (up to scaling) is the *witness function* $w(x) = \mathbb{E}\_{\tilde x \sim p}[k(x, \tilde x)] - \mathbb{E}\_{\tilde x' \sim q}[k(x, \tilde x')]$, which measures the difference between a point's average similarity to $p$ and its average similarity to $q$. Because [Eq. 16.2.7](#eq_gan_mmd2) requires no critic network, a generator can minimize the unbiased finite-sample estimator `mmd2_unbiased` directly (also used in [Section 16.5](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_dcgan) to compute KID).

<a id="objectives-maximum-mean-discrepancy" name="objectives-maximum-mean-discrepancy"></a>

```python
#@save
def mmd2_unbiased(K_pp, K_qq, K_pq):
    """Unbiased MMD^2 from the kernel matrices within p, within q, and
    across; the diagonals (a point with itself) are left out."""
    m, n = len(K_pp), len(K_qq)
    return ((K_pp.sum() - K_pp.diagonal().sum()) / (m * (m - 1))
            + (K_qq.sum() - K_qq.diagonal().sum()) / (n * (n - 1))
            - 2 * K_pq.mean())
```

#### Wasserstein-1 Distance ($W\_1$) <a id="wasserstein-1-distance-w1" name="wasserstein-1-distance-w1"></a>

Choosing $\mathcal{F}$ to be the class of *1-Lipschitz* functions ($|T(x) - T(y)| \leq \\|x - y\\|$ for all $x, y$) yields the *Wasserstein-1* (or *Earth Mover's*) distance via Kantorovich–Rubinstein duality ([Optimal Transport and the Wasserstein Distance](34_chapter_mdl-information-theory-04-test-functions-and-transport.md#sec_mdl-optimal-transport)):

$$
W\_1(p, q) \\;=\\; \inf\_{\pi \in \Pi(p, q)} \mathbb{E}\_{(x, x') \sim \pi}\big[\\|x - x'\\|\big],
$$

where $\Pi(p, q)$ is the set of joint transport plans with marginals $p$ and $q$. An optimal 1-Lipschitz critic (a *Kantorovich potential*) has unit gradient norm along the optimal transport rays from $q$ to $p$. In 1D, $W\_1(p, q) = \int\_{-\infty}^\infty |F\_p(t) - F\_q(t)|\\,dt$, so shifting a distribution by $\mu$ gives $W\_1(p, q) = |\mu|$ with constant unit slope at any separation.

In higher dimensions, Wasserstein GANs (WGANs) approximate the 1-Lipschitz constraint on a neural network critic $T$ via three main mechanisms:

1. *Weight clipping* (Arjovsky et al., 2017) clamps weights to $[-c, c]$, enforcing $\kappa$-Lipschitzness for an architecture-dependent constant $\kappa$ at the cost of restricting capacity.
2. *Gradient penalty* (WGAN-GP) (Gulrajani et al., 2017) adds $\gamma\\,\mathbb{E}[(\\|\nabla\_x T(\tilde x)\\| - 1)^2]$ at random interpolants $\tilde x = u x + (1-u)x'$ between real and generated samples.
3. *Spectral normalization* (Miyato et al., 2018) normalizes each weight matrix by its largest singular value $\sigma\_{\max}(W)$, bounding the Lipschitz constant of every linear layer by $1$.

Notice that the hinge loss bridges the two families: when $|D(x)| \leq 1$, its payoffs are linear, so an unconstrained hinge critic corresponds to the IPM over functions bounded by $|D(x)| \leq 1$ (evaluating $2\\,\mathrm{TV}(p, q) - 2$). Combining the hinge loss with spectral normalization (making $D$ both bounded and $\kappa$-Lipschitz, as in SAGAN and BigGAN) yields a critic whose value grows linearly like $\kappa\\,W\_1$ up to separation $2/\kappa$ before saturating.

#### Sample Complexity in High Dimensions <a id="subsec_gan_objectives_estimation" name="subsec_gan_objectives_estimation"></a>

Fixed-kernel MMD and empirical $W\_1$ differ sharply in sample complexity: the unbiased $\mathrm{MMD}^2$ estimator converges at the dimension-independent rate $O(n^{-1/2})$ (Gretton et al., 2012) (although the quantity being estimated, the $\mathrm{MMD}^2$ of a given shift under a fixed kernel, can itself shrink as the dimension grows (Ramdas et al., 2015)), whereas the plug-in empirical $W\_1$ distance in dimension $d\_x \gt  2$ suffers from the curse of dimensionality at rate $O(n^{-1/d\_x})$ (Weed & Bach, 2019). Meanwhile, variational $f$-divergence estimators can suffer from high variance when $\rho = p/q$ is large: for example, in the forward-KL dual bound, the variance of $e^{T^\star(x') - 1} = \rho(x')$ under $q$ equals $\chi^2(p \\,\\|\\, q)$, which can diverge even when $D\_{\textrm{KL}}(p \\,\\|\\, q) \lt  \infty$ (Exercise [Sample complexity and dimension](#ex_objectives-estimation-and-dimension)).

### Gradients Far from and Near the Data <a id="subsec_gan_objectives_gradients" name="subsec_gan_objectives_gradients"></a>

#### Divergence Slope versus Separation <a id="subsec_gan_objectives_separation" name="subsec_gan_objectives_separation"></a>

To see how the population divergences behave as two distributions separate, consider $p = \mathcal{N}(0, 1)$ and $q = \mathcal{N}(\mu, 1)$ as a function of the separation $\mu \gt  0$. Here $W\_1(p, q) = \mu$ has constant derivative $1$, $\mathrm{JS}(p, q)$ can be integrated numerically, and $\mathrm{MMD}^2(p, q)$ under the Gaussian RBF kernel of bandwidth $s$ has the exact Gaussian integral:

$$
\mathrm{MMD}^2(p, q) \\;=\\; \frac{2s}{\sqrt{s^2 + 2}} \left( 1 - \exp\\!\left( -\frac{\mu^2}{2(s^2 + 2)} \right) \right),
$$

<p align="right">(16.2.8)</p>

<a id="eq_gan_mmd_gauss" name="eq_gan_mmd_gauss"></a>

whose derivative with respect to $\mu$ peaks at $\mu = \sqrt{s^2 + 2}$ ($\approx 4.2$ for $s = 4$) before decaying as $e^{-\mu^2/(2(s^2+2))}$.

<a id="objectives-divergence-against-separation" name="objectives-divergence-against-separation"></a>

```python
xs = np.linspace(-10.0, 30.0, 8001)           # fixed quadrature grid

def normal_pdf(x, mu, sigma=1.0):
    return np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / np.sqrt(
        2 * np.pi * sigma ** 2)

def js_gap(p, q):
    """log 2 - JS(p, q) on xs, accurate even when tiny: the integral of
    (p log(1 + q/p) + q log(1 + p/q)) / 2, with log(1 + e^a) computed as
    logaddexp(0, a)."""
    a = np.log(q) - np.log(p)
    return 0.5 * np.trapezoid(p * np.logaddexp(0, a) + q * np.logaddexp(0, -a),
                              xs)

def js_1d(p, q):
    return np.log(2) - js_gap(p, q)

s = 4.0                                        # RBF kernel bandwidth
mus = np.linspace(0.1, 20.0, 200)              # separations mu
gaps = np.array([js_gap(normal_pdf(xs, 0.0), normal_pdf(xs, mu))
                 for mu in mus])
mmd2 = 2 * s / np.sqrt(s ** 2 + 2) * (1 - np.exp(-mus ** 2
                                                 / (2 * (s ** 2 + 2))))
slopes = [-np.gradient(gaps, mus), np.gradient(mmd2, mus),
          np.ones_like(mus)]                   # W1 = |mu| has slope one
for mu in (1.0, 7.0, 20.0):
    js = js_1d(normal_pdf(xs, 0.0), normal_pdf(xs, mu))
    print(f'mu = {mu:2.0f}: JS slope {np.interp(mu, mus, slopes[0]):.4g}, '
          f'JS / log 2 = {js / np.log(2):.4f}, '
          f'MMD^2 slope {np.interp(mu, mus, slopes[1]):.4g}')
peak = slopes[1].argmax()
print(f'MMD^2 slope peaks at mu = {mus[peak]:.1f} with {slopes[1][peak]:.3f}')
d2l.plot(mus, slopes, xlabel=r'separation $\mu$', ylabel='slope',
         legend=['JS', 'MMD$^2$', '$W_1$'], yscale='log', figsize=(5, 3))
```

As shown in the plot and Figure: Optimal critics when $p$ (blue) and $q$ (orange) have disjoint…, the derivative of $\mathrm{JS}(p, q)$ drops by over two orders of magnitude by $\mu = 7$ ($0.0013$ vs. $0.20$ at $\mu = 1$) and reaches $1.5 \times 10^{-22}$ at $\mu = 20$. By contrast, $W\_1$ maintains unit slope at every distance, and $\mathrm{MMD}^2$ maintains a strong gradient up to separations on the order of the kernel bandwidth $s$.

![Optimal critics when $p$ (blue) and $q$ (orange) have disjoint supports. Left: the JS optimal critic $\log(p/q)$ takes values $+\infty$ on $\mathrm{supp}(p)$ and $-\infty$ on $\mathrm{supp}(q)$, with zero slope on both. Middle: the $W\_1$ Kantorovich potential is a linear ramp of unit slope. Right: the MMD witness $\mathbb{E}\_p[k(x, \cdot)] - \mathbb{E}\_q[k(x, \cdot)]$ is a smooth difference of kernel bumps whose tail slopes toward $p$.](img/mdl-gan-critics-separated.svg)

<a id="fig_gan_critics_separated" name="fig_gan_critics_separated"></a>

#### Trained Critics from a Separated Start <a id="subsec_gan_objectives_separated_start" name="subsec_gan_objectives_separated_start"></a>

Theoretical divergence curves assume an optimal critic over all measurable functions. In practice, the critic is a finite neural network trained for a few steps per generator update. To test how trained critics behave from a distant initialization, we fit a 1D location generator $q\_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) starting at $\theta\_0 = 6$ to $p = \mathcal{N}(0, 1)$, updating $\theta$ by vanilla SGD (so step sizes directly reflect gradient magnitudes) against a 2-hidden-layer ReLU critic updated 5 times per generator step.

<a id="objectives-separated-start-losses" name="objectives-separated-start-losses"></a>

```python
def mmd2_loss(x, y, bandwidths=(0.5, 1.0, 2.0)):
    """Unbiased MMD^2 under the sum of RBF kernels of the given bandwidths."""
    def kernel(a, b):
        sq_dist = torch.cdist(a, b) ** 2
        return sum(torch.exp(-sq_dist / (2 * s ** 2)) for s in bandwidths)
    return mmd2_unbiased(kernel(x, x), kernel(y, y), kernel(x, y))

def mmd2_median(x, y):
    """MMD^2 with one RBF kernel, its bandwidth the median pairwise distance
    of the pooled batch, held constant in the gradient."""
    xy = torch.cat([x, y])
    return mmd2_loss(x, y, (torch.cdist(xy, xy).median().detach(),))

#@save
def gradient_penalty(D, X, fake, u, one_sided=False):
    """Mean (|D'(x)| - 1)^2 at the points u X + (1 - u) fake (inputs 1-D);
    one-sided, only slopes steeper than one pay: max(0, |D'(x)| - 1)^2."""
    x = (u * X + (1 - u) * fake).requires_grad_()
    grad, = torch.autograd.grad(D(x).sum(), x, create_graph=True)
    excess = grad.abs() - 1
    return ((excess.clamp(min=0) if one_sided else excess) ** 2).mean()
```

`train_shift` gives the critic five Adam steps for every generator step, which keeps it near its best response. The generator takes plain gradient steps with learning rate $0.01$: Adam would rescale every step to about its learning rate and hide the size of the gradient, which is what we want to see. The function records $\theta$ and the generator's gradient at every step. A positive `gp` adds the gradient penalty to the critic loss, and `one_sided=True` charges only slopes steeper than one, $\max(0, |T'| - 1)^2$; with `critic_loss` set to `None`, the generator minimizes `gen_loss` of the two batches.

<a id="objectives-separated-start-train" name="objectives-separated-start-train"></a>

```python
#@save
class Shift(nn.Module):
    """The generator x' = theta + z."""
    def __init__(self, theta0):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor(theta0))

    def forward(self, z):
        return self.theta + z

#@save
def train_shift(critic_loss, gen_loss, seed, gp=0.0, one_sided=False,
                theta0=6.0, steps=1500, n_critic=5, batch=256, lr_D=1e-2,
                lr_G=1e-2):
    """Fit x' = theta + z to N(0, 1) by plain gradient steps on theta; return
    theta0 and theta after every step, the gradient of every step, and the
    critic."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    G, D = Shift(theta0), d2l.make_mlp([1, 32, 32, 1], nn.ReLU())
    opt_G = torch.optim.SGD(G.parameters(), lr_G)
    opt_D = torch.optim.Adam(D.parameters(), lr_D, betas=(0.5, 0.9))
    n = n_critic if critic_loss else 0
    thetas, grads = [theta0], []
    for _ in range(steps):
        X, Z = (to_t(rng.standard_normal((n + 1, batch, 1))) for _ in range(2))
        U = to_t(rng.uniform(size=(n, batch, 1)))   # interpolation weights
        for i in range(n):
            fake = G(Z[i]).detach()
            loss = critic_loss(D(X[i]), D(fake))
            if gp:
                loss = loss + gp * gradient_penalty(D, X[i], fake, U[i],
                                                    one_sided)
            opt_D.zero_grad()
            loss.backward()
            opt_D.step()
        fake = G(Z[-1])
        loss = (gen_loss(X[-1], fake) if critic_loss is None
                else gen_loss(D(X[-1]), D(fake)))
        opt_G.zero_grad()
        loss.backward()
        grads.append(G.theta.grad.item())
        opt_G.step()
        thetas.append(G.theta.item())
    return np.array(thetas), np.array(grads), D
```

We compare six configurations across three seeds each: saturating logistic, non-saturating logistic, hinge, WGAN-GP ($\gamma = 10$, two-sided penalty $(|T'| - 1)^2$), WGAN-GP with a one-sided penalty $\max(0, |T'| - 1)^2$, and median-bandwidth MMD. For each run we report the median generator gradient magnitude over the first 100 steps, the trajectory of $\theta$, the *arrival* step (first step where $|\theta| \lt  0.5$), and the *farthest* excursion $\max |\theta|$ after arrival.

<a id="objectives-separated-start-runs" name="objectives-separated-start-runs"></a>

```python
w1 = (lambda r, f: f.mean() - r.mean(), lambda r, f: -f.mean())
arms = {'logistic, sat.': (losses['logistic'][0],
                           lambda r, f: -softplus(f).mean(), {}),
        'logistic, NS': (*losses['logistic'], {}),
        'hinge': (*losses['hinge'], {}),
        'W1 + GP': (*w1, dict(gp=10.0)),
        'W1 + 1-sided GP': (*w1, dict(gp=10.0, one_sided=True)),
        'MMD, median': (None, mmd2_median, {})}
steps, w1_runs = (0, 100, 300, 1000, 1500), []  # (arm, seed, theta, critic)
print(f'{"":17s}|grad|   theta at steps {", ".join(map(str, steps))}'
      '  arrival  farthest')
for name, (critic_loss, gen_loss, kwargs) in arms.items():
    for seed in range(3):
        thetas, grads, D = train_shift(critic_loss, gen_loss, seed, **kwargs)
        if name.startswith('W1'):
            w1_runs.append((name, seed, thetas[-1], D))
        hit = np.flatnonzero(np.abs(thetas) < 0.5)  # arrival: hit[0]
        print(f'{name:16s}{seed}{np.median(np.abs(grads[:100])):7.3f} '
              + ''.join(f'{thetas[t]:7.2f}' for t in steps)
              + (f'{hit[0]:9d}{np.abs(thetas[hit[0]:]).max():10.2f}'
                 if len(hit) else '  not reached'))
```

The results clarify how practical neural critics differ from unconstrained theoretical optima:

- **Saturating vs. non-saturating logistic:** As in [Section 16.1](#sec_basic_gan), the saturating generator gradient is tiny ($\sim 0.01$) and $\theta$ barely moves from $6.0$ to $5.76$, whereas the non-saturating generator receives a strong gradient ($\sim 3$) and reaches the target before step 400.
- **Hinge critic:** Although the theoretical optimal hinge critic $\mathrm{sign} \lambda$ has zero slope inside both clouds, a finite ReLU MLP interpolates smoothly across the gap with slope $1.1\text{--}1.7$, driving the generator to the target by steps $700\text{--}950$.
- **Median-bandwidth MMD:** Besides the saturating arm, this is the only one that has not arrived by step 1,500, where $\theta \approx 1.3$. The generator is slow here, but it has not stalled. Because the median heuristic keeps the bandwidth comparable to the separation, the gradient never vanishes. At $\sim 0.2$ it is about six times smaller than the slope of the $W\_1$ critics in the next item, and plain gradient steps of size $0.01$ need correspondingly longer.
- **Two-sided vs. one-sided WGAN-GP:** Both $W\_1$ arms pull the generator inward at slope $\approx 1.26$ (minimizing $-ad + 10(a-1)^2$ gives $a = 1 + d/20$) and arrive near step 500. After arrival, however, every two-sided `W1 + GP` run overshoots heavily (`farthest` $\gt  1$, up to $\gt  7$), whereas no one-sided run ever moves farther out than its arrival point (`farthest` $\le 0.5$), and by step 1,000 every one is within $0.06$ of the origin. Why? Once $\theta$ crosses $0$, the critic must reverse its slope from negative to positive. Because the two-sided penalty $(|T'| - 1)^2$ penalizes a flat critic ($T' = 0$) by $\gamma$, it creates a potential barrier at zero slope that traps the critic on the old slope sign ($1 - d/20$) or causes all ReLU units to die, as confirmed by inspecting the critic slopes and active ReLU counts at step 1,500 below:

<a id="objectives-separated-start-w1-critics" name="objectives-separated-start-w1-critics"></a>

```python
def slope_and_units(D, x):
    """D'(x) and, per hidden layer, the number of ReLU units active at x."""
    x = h = torch.tensor([[x]], dtype=torch.float32, requires_grad=True)
    active = []
    for layer in D:
        h = layer(h)
        if isinstance(layer, nn.ReLU):
            active.append(int((h > 0).sum()))
    slope, = torch.autograd.grad(h.sum(), x)
    return slope.item(), active

print(f"{'':19s}theta D'(theta)  active    D'(0)  active"
      '  (of 32 units per layer)')
for name, seed, theta, D in w1_runs:
    (s_t, a_t), (s_0, a_0) = (slope_and_units(D, x) for x in (theta, 0.0))
    print(f'{name:16s}{seed}{theta:7.2f}{s_t:10.2f}{a_t[0]:5d}{a_t[1]:3d}'
          f'{s_0:9.2f}{a_0[0]:5d}{a_0[1]:3d}')
```

The one-sided penalty $\max(0, |T'| - 1)^2$ imposes no penalty when $|T'| \leq 1$, allowing the critic to pass freely through zero slope as $\theta$ reaches the data. [Section 16.4](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_convergence) analyzes zero-centered penalties ($R\_1$ and $R\_2$) that actively pull the critic slope to zero at equilibrium.

#### Comparing Five Objectives on a 2D Gaussian Mixture <a id="subsec_gan_objectives_testbed" name="subsec_gan_objectives_testbed"></a>

Next, we compare five objectives when the generator and data supports overlap: non-saturating logistic, least squares, hinge, squared hinge, and multi-bandwidth MMD ($s \in \\{0.5, 1.0, 2.0\\}$). The generator `MixtureGenerator` parameterizes a 3-component Gaussian mixture initialized with displaced means `mu_0` and narrower scales `A_0 = 0.4 * I` ($\mathrm{JS}(p, q\_0) \approx 0.53$ nats).

<a id="objectives-five-losses-on-a-gaussian-mixture-1" name="objectives-five-losses-on-a-gaussian-mixture-1"></a>

```python
#@save
mu_0 = np.array([[1.0, -1.0], [-4.3, -2.0], [-1.0, 3.8]])  # off the modes
A_0 = np.stack([0.4 * np.eye(2)] * 3)      # below the data's scale of 0.7

print(f'JS(p, q) at the start: {js_mixtures(mu_0, A_0):.3f} nats')
```

The start is about half a nat from the data. The MMD arm minimizes the unbiased minibatch $\mathrm{MMD}^2$ under the sum of three RBF kernels with bandwidths $0.5$, $1$ and $2$, a kernel sensitive at several scales.

<a id="objectives-one-testbed-four-losses-2" name="objectives-one-testbed-four-losses-2"></a>

```python
#@save
class MixtureGenerator(nn.Module):
    """x = mu_k + z A_k for a uniformly drawn component k."""
    def __init__(self, mu, A):
        super().__init__()
        self.mu = nn.Parameter(to_t(mu))
        self.A = nn.Parameter(to_t(A))

    def forward(self, z, k):
        return torch.einsum('ni,nij->nj', z, self.A[k]) + self.mu[k]

    def params_np(self):
        return (self.mu.detach().numpy().copy(),
                self.A.detach().numpy().copy())

losses['MMD'] = (None, mmd2_loss)   # no critic: MMD^2 to the real batch
```

`train_toy` takes the two losses as arguments and alternates one critic step with one generator step. The MMD arm, stored with the critic loss `None`, takes only the generator step, on `mmd2_loss(X, fake)` instead of the critic's scores. Every 200 steps it records the exact $\mathrm{JS}(p, q\_t)$.

<a id="objectives-one-testbed-four-losses-4" name="objectives-one-testbed-four-losses-4"></a>

```python
#@save
def train_toy(critic_loss, gen_loss, seed=0, steps=6000, batch=256, lr=1e-3):
    """Fit a MixtureGenerator from (mu_0, A_0) to the data mixture, one
    critic step per generator step. The losses act on the critic's scores of
    the real and generated batch; with critic_loss None, gen_loss acts on the
    two batches. Returns the exact JS(p, q_t) every 200 steps."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    G, D = MixtureGenerator(mu_0, A_0), make_critic()
    opt_G = torch.optim.Adam(G.parameters(), lr)
    opt_D = torch.optim.Adam(D.parameters(), 2 * lr)
    trace = []
    for t in range(steps):
        X = to_t(sample_mixture(batch, mu_p, A_p, rng))
        z = to_t(rng.standard_normal((batch, 2)))
        k = torch.tensor(rng.integers(0, 3, batch))
        if critic_loss is not None:
            opt_D.zero_grad()
            critic_loss(D(X), D(G(z, k).detach())).backward()
            opt_D.step()
        opt_G.zero_grad()
        fake = G(z, k)
        loss = (gen_loss(X, fake) if critic_loss is None
                else gen_loss(D(X), D(fake)))
        loss.backward()
        opt_G.step()
        if t % 200 == 0:
            trace.append(js_mixtures(*G.params_np()))
    return np.array(trace)
```

For each of three seeds per objective, we report the median $\mathrm{JS}(p, q\_t)$ over the final 2,000 steps and the first step reaching $\mathrm{JS}(p, q\_t) \lt  0.1$ and $\lt  0.01$ nats.

<a id="objectives-one-testbed-four-losses-6" name="objectives-one-testbed-four-losses-6"></a>

```python
def first_below(trace, level):
    """First recorded step (one record per 200 steps) with JS below level."""
    hits = np.flatnonzero(trace < level)
    return f'{200 * hits[0]:6d}' if len(hits) else '   n/a'

runs = {name: [train_toy(*pair, seed=seed) for seed in range(3)]
        for name, pair in losses.items()}
print(f'{"three runs:":14s}{"median JS, last 2,000 steps":>27s}'
      f'{"first JS < 0.1":>21s}{"first JS < 0.01":>21s}')
for name, traces in runs.items():
    medians = [np.median(trace[-2000 // 200:]) for trace in traces]
    print(f'{name:14s}   ' + ''.join(f'{m:8.4f}' for m in medians)
          + '   ' + ''.join(first_below(trace, 0.1) for trace in traces)
          + '   ' + ''.join(first_below(trace, 0.01) for trace in traces))
d2l.plot(np.arange(len(runs['logistic'][0])) * 200,
         [traces[0] for traces in runs.values()], xlabel='step',
         ylabel='JS(p, q_t)', yscale='log', legend=list(runs), figsize=(5, 3))
```

All five objectives reduce $\mathrm{JS}(p, q\_t)$ from $0.53$ nats to a few thousandths of a nat or less. Direct MMD minimization (which does not track a moving critic) achieves the tightest final fit ($0.0001$ nats), while the hinge loss settles slightly higher ($0.003\text{--}0.007$ nats) than the smooth-link objectives (logistic, least squares, and squared hinge, all $\leq 0.0024$ nats; Exercise [Generator weights and critic lag on the Gaussian mixture](#ex_objectives-plateaus-lag)). Next, [Section 16.3](22_chapter_generative-adversarial-networks-02-relativistic-objectives.md#sec_gan_relativistic) examines critics that compare real and generated samples in pairs rather than scoring each sample in isolation.

### Summary <a id="summary-2" name="summary-2"></a>

Every single-sample adversarial objective takes a supremum of expected payoffs over a critic class $\mathcal{T}$ ([Eq. 16.2.1](#eq_gan_template)), making it convex in the distribution $q$ even though it remains nonconvex in the generator parameters $\theta$. With an unconstrained critic, symmetric margin classification losses evaluate the $f$-divergence determined by their Bayes-risk gap $\Delta\_\ell(p, q)$ ([Table: Classification losses with an unconstrained critic: margin loss…](#tab_gan_loss_divergences)), with optimal critics outputting monotone links of $\lambda = \log(p/q)$, while the Fenchel–Young variational bound ([Eq. 16.2.5](#eq_gan_fgan_bound)) extends this duality to asymmetric $f$-divergences. Replacing nonlinear payoffs with linear expectations over a constrained function class $\mathcal{F}$ instead defines integral probability metrics, notably Maximum Mean Discrepancy over an RKHS unit ball and Wasserstein-1 over 1-Lipschitz functions. When supports separate, $f$-divergences saturate whereas $W\_1$ maintains unit slope and $\mathrm{MMD}^2$ provides informative gradients up to the kernel bandwidth; in practice, finite neural critics interpolate smoothly across gaps whenever paired with a non-saturating generator loss.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_objectives-convexity-parameterization" name="ex_objectives-convexity-parameterization"></a>[code] **Convexity in distribution space versus parameter space.** Every objective of the form [Eq. 16.2.1](#eq_gan_template) is convex in $q$, but a parametric generator varies $\theta$ rather than $q$ directly. Use `normal_pdf`, `js_1d`, and `xs`.
    1. Let $p = \mathcal{N}(0, 1)$ and $q\_0 = \mathcal{N}(8, 1)$. Verify via second differences that $\mathrm{JS}(p, q\_t)$ is convex in $t \in [0, 1]$ along the linear mixture path $q\_t = (1 - t)\\, q\_0 + t\\, p$.
    1. Now let $p = 0.7\\, \mathcal{N}(-4, 1) + 0.3\\, \mathcal{N}(4, 1)$ and $q\_\theta = \mathcal{N}(\theta, 1)$. Plot $\mathrm{JS}(p, q\_\theta)$ for $\theta \in [-6, 6]$ and identify its local minima and maxima.
    1. Why do these nonconvex features in $\theta$ not contradict convexity in $q$?

1. <a id="ex_objectives-variational-bound-eqref-eq" name="ex_objectives-variational-bound-eqref-eq"></a>**Jensen–Shannon convex conjugate.** Twice the Jensen–Shannon divergence corresponds to the divergence function $f(u) = u \log u - (u + 1) \log \frac{u + 1}{2}$.
    1. Derive its convex conjugate $f^\ast(t) = -\log(2 - e^t)$ with domain $t \lt  \log 2$.
    1. Show that under the reparameterization $T(x) = \log(2 \sigma(D(x)))$, the optimal critic $T^\star = f'(\rho)$ corresponds to $D^\star = \lambda$, and the variational bound [Eq. 16.2.5](#eq_gan_fgan_bound) becomes $2 \log 2 + V(D)$, where $V(D)$ is the classic log-loss GAN objective of [Section 16.1](#sec_basic_gan).

1. <a id="ex_objectives-plateaus-lag" name="ex_objectives-plateaus-lag"></a>[code] **Generator weights and critic lag on the Gaussian mixture.** ● Use `train_toy` and the five objectives of [Comparing Five Objectives on a 2D Gaussian Mixture](#subsec_gan_objectives_testbed).
    1. Pair the logistic critic loss with the linear generator loss $-D(x')$ (weight $w = 1$) and compare it with the non-saturating loss $-\log \sigma(D(x'))$ across three seeds by the first step at which $\mathrm{JS}(p, q\_t) \lt  0.1$ nats. Explain the difference using their per-sample weights.
    1. Test whether the slightly higher final $\mathrm{JS}$ of the hinge loss is due to critic lag or minibatch noise by running two controls over three seeds: (i) 5 critic updates per generator update, and (ii) $4\times$ larger critic batch size.

1. <a id="ex_objectives-estimation-and-dimension" name="ex_objectives-estimation-and-dimension"></a>[code] **Sample complexity and dimension.** ● Let $p = \mathcal{N}(\mathbf{0}, \mathbf{I}\_{d\_x})$ and $q = \mathcal{N}(\boldsymbol{\mu}, \mathbf{I}\_{d\_x})$ with $\\|\boldsymbol{\mu}\\| = 1$, so $W\_1(p, q) = 1$ in every dimension $d\_x$.
    1. Estimate $W\_1$ from two samples of size $n$ via optimal linear assignment (`scipy.optimize.linear_sum_assignment`) for $d\_x \in \\{1, 2, 10, 50\\}$ and $n \in \\{100, 400, 1600\\}$, and plot the relative error against $n$ on log–log axes. Compare with the unbiased $\mathrm{MMD}^2$ estimator using an RBF kernel of bandwidth $s = \sqrt{d\_x}$.
    1. Measure the empirical $W\_1$ distance between two independent samples of size $n = 256$ drawn from the *same* distribution $p$ in dimension $d\_x = 50$.
    1. Evaluate the forward-KL variational bound [Eq. 16.2.5](#eq_gan_fgan_bound) for `critics['forward KL']` by quadrature on `grid_2d` and compare it with the true $D\_{\textrm{KL}}(p \\,\\|\\, q) \approx 0.16$ nats and with minibatch estimates of size 512. Why can a finite minibatch from $q$ overestimate the bound when $T(x')$ overshoots $1 + \lambda(x')$ in regions where $q(x')$ is small?

1. <a id="ex_objectives-divergences-a-loss-can-reach" name="ex_objectives-divergences-a-loss-can-reach"></a>**Symmetric $f$-divergences from classification losses.** ●● Every margin classification loss [Eq. 16.2.2](#eq_gan_margin) has a symmetric Bayes risk $L(\eta) = L(1 - \eta)$ and thus evaluates a symmetric $f$-divergence. Conversely (Nguyen et al. (2009), Corollary 3), let $f$ be convex on $(0, \infty)$ with $f(1) = 0$, $f(u) = u f(1/u)$, and $f(0) = \lim\_{u \to 0} f(u) \lt  \infty$, and define

   $$
   L(\eta) = 2 f(0) - 2 (1 - \eta)\\, f\\!\left( \frac{\eta}{1 - \eta} \right), \qquad 0 \lt  \eta \lt  1.
   $$

    1. Show that $L(\eta)$ is concave, symmetric about $\tfrac12$, vanishes as $\eta \to 0$ or $1$, and has Bayes-risk gap $\Delta\_\ell(p, q) = D\_f(p \\,\\|\\, q)$.
    1. For differentiable $L$ and $\hat\eta = \sigma(t)$, define the real-sample loss $-\ell(t) = L(\hat\eta) + (1 - \hat\eta) L'(\hat\eta)$. Show that $-\ell(-t) = L(\hat\eta) - \hat\eta L'(\hat\eta)$, that the conditional risk is minimized at $\hat\eta = \eta$ with value $L(\eta)$, and that $-\ell(t) \geq 0$.
    1. Verify that applying this construction to the Jensen–Shannon divergence recovers the logistic loss.

[Discussions](https://d2l.discourse.group/t/36809)

