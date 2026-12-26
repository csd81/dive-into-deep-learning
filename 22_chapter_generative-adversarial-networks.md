# Generative Adversarial Networks <a id="chap_gans" name="chap_gans"></a>

## Table of Contents

- [Notation](#notation)
- [Generative Adversarial Networks](#sec_basic_gan)
  - [From Likelihood to Two-Sample Comparison](#from-likelihood-to-two-sample-comparison)
    - [Implicit Generators](#implicit-generators)
    - [Discriminating Real from Generated Samples](#discriminating-real-from-generated-samples)
  - [The Log-Loss Objective](#the-log-loss-objective)
    - [The Optimal Critic](#the-optimal-critic)
    - [Connection to Jensen–Shannon Divergence](#connection-to-jensenshannon-divergence)
    - [Disjoint Supports and Vanishing Gradients](#subsec_gan_disjoint_supports)
  - [The Generator's Gradient](#the-generator-s-gradient)
    - [Saturating versus Non-Saturating Weights](#saturating-versus-non-saturating-weights)
    - [Effective Divergence of the Non-Saturating Loss](#effective-divergence-of-the-non-saturating-loss)
    - [Mode Dropping](#subsec_gan_mode_dropping)
  - [Verifying the Theory on a 2D Gaussian](#verifying-the-theory-on-a-2d-gaussian)
    - [Alternating Update Rules](#alternating-update-rules)
    - [A Linear Generator with Known Densities](#subsec_gan_training)
    - [Quantifying the Fit in Nats](#subsec_gan_fit)
    - [Verifying the Learned Log Density Ratio](#subsec_gan_verify_critic)
    - [Saturating versus Non-Saturating Generator Loss](#subsec_gan_saturation)
  - [Training an MLP GAN on Fashion-MNIST](#subsec_gan_fashion_mnist)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Adversarial Objectives and Divergences](#sec_gan_objectives)
  - [A General Template](#a-general-template)
  - [Classification Losses and $f$-Divergences](#classification-losses-and-f-divergences)
    - [A Two-Outcome Example](#a-two-outcome-example)
    - [The Bayes-Risk Gap](#the-bayes-risk-gap)
    - [Bayes-Risk Gaps as $f$-Divergences](#bayes-risk-gaps-as-f-divergences)
    - [Divergences of Common Classification Losses](#divergences-of-common-classification-losses)
    - [The Fenchel–Young Variational Bound ($f$-GAN)](#the-fenchelyoung-variational-bound-f-gan)
    - [Verifying Critic Link Functions Empirically](#subsec_gan_objectives_critics)
  - [Integral Probability Metrics](#integral-probability-metrics)
    - [Maximum Mean Discrepancy (MMD)](#maximum-mean-discrepancy-mmd)
    - [Wasserstein-1 Distance ($W_1$)](#wasserstein-1-distance-w1)
    - [Sample Complexity in High Dimensions](#subsec_gan_objectives_estimation)
  - [Gradients Far from and Near the Data](#subsec_gan_objectives_gradients)
    - [Divergence Slope versus Separation](#subsec_gan_objectives_separation)
    - [Trained Critics from a Separated Start](#subsec_gan_objectives_separated_start)
    - [Comparing Five Objectives on a 2D Gaussian Mixture](#subsec_gan_objectives_testbed)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Relativistic Objectives](#sec_gan_relativistic)
  - [Scoring Pairs](#scoring-pairs)
    - [The Bradley–Terry Pairing Critic](#the-bradleyterry-pairing-critic)
    - [Shift Invariance and the Optimal Critic](#subsec_gan_rp_optimal_critic)
  - [The Pairing Divergence](#the-pairing-divergence)
    - [A Two-State Example](#a-two-state-example)
    - [Lifting to Product Measures](#lifting-to-product-measures)
    - [Information Bounds](#subsec_gan_rp_bounds)
  - [Ranking and Mode Coverage](#ranking-and-mode-coverage)
    - [The Relativistic Rank Weight](#the-relativistic-rank-weight)
    - [Fixed-Pairing versus All-Pairs Landscapes](#subsec_gan_rp_landscapes)
    - [Saturating versus Non-Saturating Pairing in Training](#subsec_gan_rp_trained)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Gradient Penalties and Convergence](#sec_gan_convergence)
  - [The Dirac-GAN](#the-dirac-gan)
    - [A Two-Parameter Minimax System](#a-two-parameter-minimax-system)
    - [Undamped Oscillations in Continuous Time](#undamped-oscillations-in-continuous-time)
    - [Outward Spirals and Limit Cycles in Discrete Time](#outward-spirals-and-limit-cycles-in-discrete-time)
  - [Zero-Centered Gradient Penalties](#zero-centered-gradient-penalties)
    - [Damping the Dirac-GAN](#damping-the-dirac-gan)
    - [Phase Portraits](#phase-portraits)
    - [Local Convergence for General Networks and Comparison of Penalties](#local-convergence-for-general-networks-and-comparison-of-penalties)
  - [Effect of Gradient Penalties on the Value Function](#effect-of-gradient-penalties-on-the-value-function)
    - [Local Quadratic Approximation and Gaussian Shift](#local-quadratic-approximation-and-gaussian-shift)
    - [Dual Sobolev Norm and Low-Pass Filtering](#dual-sobolev-norm-and-low-pass-filtering)
  - [The R3GAN Recipe](#the-r3gan-recipe)
    - [Implementation of the Losses and Penalties](#implementation-of-the-losses-and-penalties)
    - [The Training Steps](#the-training-steps)
    - [Mode Coverage on a 25-Gaussian Grid](#subsec_gan_25_gaussians)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Adversarial Image Generation](#sec_dcgan)
  - [The DCGAN Architecture](#the-dcgan-architecture)
    - [The Pokémon Sprite Dataset](#the-pokemon-sprite-dataset)
    - [Transposed Convolutions and Batch Normalization](#transposed-convolutions-and-batch-normalization)
    - [Training with the Classic Loss](#training-with-the-classic-loss)
  - [A Normalization-Free Backbone](#subsec_gan_r3gan_principles)
    - [Architecture and Fan-In Initialization](#architecture-and-fan-in-initialization)
  - [A Controlled Loss Comparison](#a-controlled-loss-comparison)
    - [Three Experimental Arms](#three-experimental-arms)
    - [Training Traces and Generated Samples](#training-traces-and-generated-samples)
  - [Quantitative Evaluation Metrics](#quantitative-evaluation-metrics)
    - [FID and KID](#fid-and-kid)
    - [A Feature Network](#a-feature-network)
    - [Precision and Recall](#subsec_gan_precision_recall)
    - [Scoring the Runs](#scoring-the-runs)
  - [Latent Interpolation and Critic Overfitting](#latent-interpolation-and-critic-overfitting)
    - [Latent Space Interpolation](#latent-space-interpolation)
    - [Critic Overfitting and Non-Leaking Augmentation](#critic-overfitting-and-non-leaking-augmentation)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Conditional Generation](#sec_gan_conditional)
  - [The Conditional Objective](#the-conditional-objective)
    - [The Optimal Conditional Critic](#the-optimal-conditional-critic)
    - [Conditional versus Marginal Matching](#conditional-versus-marginal-matching)
  - [Conditioning Architectures](#conditioning-architectures)
    - [Three Conditioning Mechanisms](#three-conditioning-mechanisms)
    - [Deriving the Projection Head via Bayes' Rule](#deriving-the-projection-head-via-bayes-rule)
  - [Class-Conditional Generation on CIFAR-10](#class-conditional-generation-on-cifar-10)
    - [Conditional Generator and Projection Critic](#conditional-generator-and-projection-critic)
    - [Training with Same-Class Pairs](#training-with-same-class-pairs)
    - [Class-Conditioned Samples](#class-conditioned-samples)
  - [Evaluating a Conditional Generator](#evaluating-a-conditional-generator)
    - [Referee Classifier and Class Alignment](#referee-classifier-and-class-alignment)
    - [Fidelity and Within-Class Diversity](#fidelity-and-within-class-diversity)
    - [A Centroid-Prototype Baseline](#a-centroid-prototype-baseline)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Adversarial Losses Beyond GANs](#sec_gan_beyond)
  - [Conditional Means and Multimodal Targets](#conditional-means-and-multimodal-targets)
    - [The Conditional-Mean Decomposition](#the-conditional-mean-decomposition)
    - [A Bimodal Two-Band Benchmark](#subsec_gan_beyond_capacity)
  - [Discriminators in Diffusion Distillation](#discriminators-in-diffusion-distillation)
    - [Denoisers as Conditional Means](#denoisers-as-conditional-means)
    - [Closed-Form Distillation on the Two-Band Benchmark](#subsec_gan_beyond_distillation)
    - [Distillation, Autoencoders, and Vocoders at Scale](#distillation-autoencoders-and-vocoders-at-scale)
  - [Comparing the Adversarial Objectives of This Chapter](#subsec_gan_beyond_verdict)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Further Reading](#sec_gan-further-reading)
  - [Recommended Entry Points and Codebases](#recommended-entry-points-and-codebases)
  - [Objectives and Minimax Dynamics](#objectives-and-minimax-dynamics)
  - [Fixed versus Learned Discrepancies](#fixed-versus-learned-discrepancies)
  - [Architectures, Feature Spaces, and Data Efficiency](#architectures-feature-spaces-and-data-efficiency)
  - [Conditioning, Translation, and Modern Hybrid Systems](#conditioning-translation-and-modern-hybrid-systems)

Suppose we draw a 100-dimensional random vector $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and pass it through a neural network $G(\mathbf{z})$ to generate an image. Writing down such a generator network takes only a few lines of code; training it is the challenge. Unlike classifiers or autoregressive language models, which maximize the log-likelihood of observed labels or tokens, a direct generator defines an implicit distribution over images without an explicit density $q(\mathbf{x})$ to maximize. How can we train a generative model when we can sample from it, but cannot evaluate its likelihood?

We have already seen how a classifier can compare two distributions from samples alone. When correcting for covariate shift in [Covariate Shift Correction](08_chapter_linear-classification.md#subsec_covariate-shift-correction), we trained a binary classifier to distinguish training inputs from test inputs, and its optimal logit recovered the log density ratio between the two distributions. Goodfellow et al. (2014) turned this two-sample comparison into a generative training principle: in a *generative adversarial network* (GAN), a *discriminator* (or *critic*) $D$ is trained to distinguish real data from generated samples, while the *generator* $G$ is trained to produce samples that the discriminator cannot tell apart from real data. Through the discriminator's gradients, the generator learns where its samples are over- or under-represented relative to the data distribution, without either density ever being written down explicitly.

Although diffusion and flow-matching models ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)) have largely superseded standalone GANs for general-purpose image synthesis, adversarial objectives remain a core component of modern generative systems, training the latent autoencoders behind latent diffusion models, neural audio vocoders, and one-step generators distilled from multi-step diffusion teachers.

This chapter develops adversarial modeling in three stages. We begin with objectives and divergences: [Section 16.1](#sec_basic_gan) derives the optimal log-loss discriminator, its Jensen–Shannon divergence, and the non-saturating generator loss; [Section 16.2](#sec_gan_objectives) generalizes this framework to $f$-divergences and integral probability metrics (Maximum Mean Discrepancy and Wasserstein-1 distance); and [Section 16.3](#sec_gan_relativistic) introduces relativistic paired critics (RpGAN) based on Bradley–Terry ranking. Next, [Section 16.4](#sec_gan_convergence) studies minimax training dynamics on the Dirac-GAN, showing why unregularized updates rotate or spiral outward and how zero-centered gradient penalties ($R_1$ and $R_2$) stabilize the R3GAN recipe (Huang et al., 2024). Finally, [Section 16.5](#sec_dcgan) and [Section 16.6](#sec_gan_conditional) scale convolutional and projection-conditioned architectures to image synthesis alongside feature-space evaluation metrics (FID, KID, and $k$-NN precision and recall), while [Section 16.7](#sec_gan_beyond) explains how adversarial critics prevent conditional-mean blurring in diffusion distillation, image tokenizers, and speech vocoders.

## Notation <a id="notation" name="notation"></a>

[Table: Notation used in this chapter](#tab_gan_notation) summarizes the notation used across this chapter. Divergences and entropies are measured in nats and follow [Chapter 37](34_chapter_mdl-information-theory.md#chap_mdl-information-theory): $D_{\textrm{KL}}$ denotes the Kullback–Leibler divergence, $\mathrm{JS}$ the Jensen–Shannon divergence, $H$ differential or discrete entropy, and $H_b(t)$ the binary entropy of a Bernoulli distribution with parameter $t$.

Notation used in this chapter.

<a id="tab_gan_notation" name="tab_gan_notation"></a>

| symbol | meaning | first used | common alternative |
|:--|:--|:--|:--|
| $p$, $q$, $m = \tfrac12(p + q)$ | data, generator, and balanced mixture densities | [Section 16.1](#sec_basic_gan) | $p_{\textrm{data}}$, $p_g$ |
| $x \sim p$, $x' \sim q$; $y \in \{0, 1\}$ | real sample, generated sample, and source label ($1$ = real) | [Section 16.1](#sec_basic_gan) | |
| $z \in \mathbb{R}^{d_z}$, $G$ | latent vector and generator network ($x' = G(z)$) | [Section 16.1](#sec_basic_gan) | |
| $D$; $V(D)$ | critic/discriminator realness logit; minimax value function | [Section 16.1](#sec_basic_gan) | |
| $\rho = p/q$, $\lambda = \log(p/q)$ | density ratio and log density ratio | [Section 16.1](#sec_basic_gan) | |
| $w_{\textrm{sat}}$, $w_{\textrm{ns}}$, $w_{\textrm{Rp}}$ | per-sample generator gradient weights (saturating, non-saturating, relativistic) | [Section 16.1](#sec_basic_gan), [Section 16.3](#sec_gan_relativistic) | |
| $\eta = p/(p + q)$ | Bayes class posterior $P(y = 1 \mid x)$ | [Section 16.2](#sec_gan_objectives) | |
| $\ell$, $L(\eta)$, $\Delta_\ell(p, q)$ | margin payoff, conditional Bayes risk, and Bayes-risk gap | [Section 16.2](#sec_gan_objectives) | |
| $D_f(p \,\|\, q)$; $k(x, x')$ | $f$-divergence with convex function $f$; positive-definite kernel | [Section 16.2](#sec_gan_objectives) | |
| $\Phi(D)$, $d_{\mathrm{Rp}}(p, q)$ | relativistic pairing objective and pairing divergence | [Section 16.3](#sec_gan_relativistic) | |
| $R_1$, $R_2$; $\gamma$ | zero-centered gradient penalties at real and generated samples; penalty weight | [Section 16.4](#sec_gan_convergence) | |
| $c$, $e_c$, $\phi(x)$ | conditioning variable, condition embedding, and feature representation | [Section 16.5](#sec_dcgan), [Section 16.6](#sec_gan_conditional) | |

## Generative Adversarial Networks <a id="sec_basic_gan" name="sec_basic_gan"></a>

Goodfellow et al. (2014) introduced *generative adversarial networks* (GANs) by pairing a generator network with a binary classifier, called the *discriminator* or *critic*, that learns to distinguish real data from generated samples, much like the domain classifier used for covariate-shift correction in [Covariate Shift Correction](08_chapter_linear-classification.md#subsec_covariate-shift-correction).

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

Maximum likelihood estimation requires evaluating the model's log-density $\log p_\theta(x)$ at each observation. By contrast, the generators in this chapter are *implicit*: they sample a latent vector $z \sim \mathcal{N}(0, I_{d_z})$ and pass it through a deterministic network $x' = G(z)$. When the latent dimension $d_z$ is smaller than the data dimension $d_x$, generated samples lie on a low-dimensional manifold and do not admit a density with respect to Lebesgue measure on $\mathbb{R}^{d_x}$. Even when $d_z = d_x$, computing the induced density via the change-of-variables formula requires $G$ to be invertible with a tractable Jacobian determinant.

Moreover, high test log-likelihood does not guarantee realistic samples (Theis et al., 2016). Consider a mixture of the true data distribution with uniform or Gaussian noise:

$$
\tilde p \;=\; 0.01\, p_{\textrm{data}} + 0.99\, p_{\textrm{noise}}.
$$

<p align="right">(16.1.1)</p>

<a id="eq_gan_noise_mixture" name="eq_gan_noise_mixture"></a>

Because $\tilde p(x) \geq 0.01\, p_{\textrm{data}}(x)$ everywhere, its expected log-likelihood falls short of the true data distribution by at most $\log 100 \approx 4.6$ nats—a negligible difference for images, whose log-likelihoods span thousands of nats. Yet 99% of samples drawn from $\tilde p$ are pure noise. Evaluating a sample generator therefore requires inspecting its samples directly.

#### Discriminating Real from Generated Samples <a id="discriminating-real-from-generated-samples" name="discriminating-real-from-generated-samples"></a>

A *two-sample test* checks whether two sets of samples come from the same distribution, and a natural way to implement one is to train a binary classifier to separate them. A GAN uses this classifier to provide gradients to the generator. Let $y \sim \textrm{Bernoulli}(\tfrac12)$ be a balanced source label: if $y = 1$, we draw $x \sim p$ from the data distribution; if $y = 0$, we draw $x \sim q$ from the generator distribution. The marginal distribution of $x$ is the balanced mixture $m = (p + q)/2$.

The *critic* (or *discriminator*) is a function $D: \mathcal{X} \to \mathbb{R}$ that outputs a *realness logit*, so that $\sigma(D(x)) = 1/(1 + e^{-D(x)})$ estimates the posterior probability $P(y = 1 \mid x)$. Following Goodfellow et al. (2014), our code uses `net_D` and `update_D` for the discriminator network, while the text also uses the term *critic* to encompass non-probabilistic scoring networks later in the chapter. (Note that a GAN critic is distinct from the value-function critic in actor–critic reinforcement learning, [Section 15.1](21_chapter_deep-reinforcement-learning.md#sec_actorcritic).)

As shown in [Figure: Adversarial training](#fig_gan), training alternates between the two networks: the discriminator is updated to separate real minibatches from generated minibatches, and the generator is updated via gradients backpropagated through the discriminator to make its samples harder to classify as fake.

![Adversarial training. The generator $G$ maps latent draws $z$ to generated samples, and the critic $D$ scores both generated and real samples. The critic maximizes its score on real data and minimizes it on generated samples, while the generator uses gradients through $D$ to make the two distributions indistinguishable.](img/mdl-gan-architecture.svg)

<a id="fig_gan" name="fig_gan"></a>

### The Log-Loss Objective <a id="the-log-loss-objective" name="the-log-loss-objective"></a>

Training the discriminator by binary cross-entropy (log loss) on balanced real and generated samples yields the minimax value function of Goodfellow et al. (2014):

$$
V(D) \;=\; \mathbb{E}_{x \sim p}\big[\log \sigma(D(x))\big] + \mathbb{E}_{x' \sim q}\big[\log \sigma(-D(x'))\big].
$$

<p align="right">(16.1.2)</p>

<a id="eq_gan_V" name="eq_gan_V"></a>

The discriminator maximizes $V(D)$, while the generator affects only the second term and seeks to minimize $V(D)$, resulting in the minimax problem $\min_G \max_D V(D)$.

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

Thus, the optimal discriminator outputs the Bayes posterior $P(y = 1 \mid x)$, and its logit $D^\star(x)$ equals the *log density ratio* $\lambda(x) = \log \rho(x)$, where $\rho(x) = p(x)/q(x)$. Even though $q(x)$ has no closed-form density, binary classification estimates $\log(p/q)$ directly from samples. Furthermore, the log-loss objective uniquely pins down the additive constant of $D^\star$: shifting $D^\star$ by any nonzero constant $b$ strictly decreases $V$ (Exercise [Excess loss and the additive constant](#ex_gan-log-loss-game-identifies)), so $D^\star(x) > 0$ precisely where $p(x) > q(x)$.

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
&= D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m) - 2 \log 2 .
\end{aligned}
$$

Using the definition of the Jensen–Shannon divergence, $\mathrm{JS}(p, q) = \tfrac12 D_{\textrm{KL}}(p \,\|\, m) + \tfrac12 D_{\textrm{KL}}(q \,\|\, m)$, we obtain:

$$
\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2 \log 2 .
$$

<p align="right">(16.1.4)</p>

<a id="eq_gan_js_value" name="eq_gan_js_value"></a>

Because $\mathrm{JS}(p, q) \geq 0$ with equality if and only if $q = p$, minimizing $\max_D V(D)$ uniquely recovers the data distribution $q = p$ at the global minimum $-2\log 2$ (where $D^\star(x) = 0$ everywhere and the discriminator is reduced to random guessing).

Expanding $D_{\textrm{KL}}(p \,\|\, m)$ and $D_{\textrm{KL}}(q \,\|\, m)$ in terms of differential entropies provides an information-theoretic interpretation:

$$
\mathrm{JS}(p, q) \;=\; H(m) - \frac{H(p) + H(q)}{2} \;=\; I(x; y).
$$

<p align="right">(16.1.5)</p>

<a id="eq_gan_entropy_gap" name="eq_gan_entropy_gap"></a>

That is, $\mathrm{JS}(p, q)$ equals the mutual information $I(x; y)$ between a sample $x \sim m$ and its binary source label $y$. Because a binary label carries at most $\log 2$ nats of information, $0 \leq \mathrm{JS}(p, q) \leq \log 2$, reaching $\log 2$ whenever $p$ and $q$ have disjoint supports.

#### Disjoint Supports and Vanishing Gradients <a id="subsec_gan_disjoint_supports" name="subsec_gan_disjoint_supports"></a>

Because $\mathrm{JS}(p, q)$ saturates at $\log 2$, the minimax objective becomes constant whenever the supports of $p$ and $q$ do not overlap. For instance, if $p = \delta_0$ and $q_\theta = \delta_\theta$ are point masses on $\mathbb{R}$, then $\mathrm{JS}(p, q_\theta) = \log 2$ for every $\theta \neq 0$, yielding zero gradient with respect to $\theta$ no matter how close $\theta$ is to $0$. Even when supports overlap in their tails, as for $p = \mathcal{N}(0, 1)$ and $q = \mathcal{N}(\mu, 1)$, $\mathrm{JS}(p, q)$ equals $0.11$, $0.34$, and $0.63$ nats at $\mu = 1, 2, 4$, and at $\mu = 8$ it lies within $10^{-4}$ of $\log 2 \approx 0.6931$. [Figure: The Jensen–Shannon divergence between $p = \mathcal{N}(0, 1)$ and…](#fig_gan_js_saturation) shows the whole curve: it is flat long before the two Gaussians stop overlapping in any formal sense.

![The Jensen–Shannon divergence between $p = \mathcal{N}(0, 1)$ and $q = \mathcal{N}(\mu, 1)$ as a function of the shift $\mu$. The divergence reaches its ceiling $\log 2$ within a few standard deviations. Beyond that the curve is flat, and a flat curve gives the generator no gradient.](img/mdl-gan-js-saturation.svg)

<a id="fig_gan_js_saturation" name="fig_gan_js_saturation"></a>

In high dimensions, disjoint supports are the norm rather than the exception: both natural images and the outputs of a generator $G: \mathbb{R}^{d_z} \to \mathbb{R}^{d_x}$ with $d_z \ll d_x$ concentrate on low-dimensional manifolds whose intersection typically has measure zero (Arjovsky & Bottou, 2017). When the discriminator separates them perfectly, the minimax value saturates.

The most direct remedy is to make the supports overlap. Suppose we add independent Gaussian noise of scale $s$ to every real and every generated sample before the discriminator sees it. The discriminator then compares two smoothed densities, which are positive everywhere. For the point masses above they are $\mathcal{N}(0, s^2)$ and $\mathcal{N}(\theta, s^2)$, and their divergence is the curve of [Figure: The Jensen–Shannon divergence between $p = \mathcal{N}(0, 1)$ and…](#fig_gan_js_saturation) read at $\mu = \theta/s$: the generator receives a gradient as long as $\theta$ lies within a few multiples of $s$. This is *instance noise* (Sonderby et al., 2017; Arjovsky & Bottou, 2017). Unfortunately the generator now matches the blurred data rather than the data, so $s$ has to be annealed toward zero during training. The idea returns in [Section 16.7](#sec_gan_beyond), where the samples are noised by a diffusion model.

### The Generator's Gradient <a id="the-generator-s-gradient" name="the-generator-s-gradient"></a>

In practice, the generator takes gradient steps against a fixed discriminator $D$ rather than minimizing $\max_D V(D)$ directly. Let us examine the gradient of the generator objective.

#### Saturating versus Non-Saturating Weights <a id="saturating-versus-non-saturating-weights" name="saturating-versus-non-saturating-weights"></a>

In the literal minimax formulation, the generator minimizes $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ with respect to its parameters $\theta$. Using $\tfrac{d}{du} \log \sigma(-u) = -\sigma(u)$ and $x' = G(z)$, the gradient is:

$$
\begin{aligned}
&\nabla_\theta \, \mathbb{E}_z\big[\log \sigma(-D(G(z)))\big] \\
&\qquad = -\,\mathbb{E}_z\big[\sigma(D(x'))\, \nabla_\theta D(G(z))\big].
\end{aligned}
$$

Each generated sample $x'$ is pushed uphill along $\nabla_\theta D(G(z))$, weighted by $\sigma(D(x'))$—the discriminator's estimated probability that $x'$ is real. When the discriminator confidently rejects a sample ($D(x') \ll 0$), this weight $\sigma(D(x')) \approx e^{D(x')}$ becomes exponentially small, causing the generator gradient to *saturate* precisely when the generator most needs to improve.

To avoid this saturation, Goodfellow et al. (2014) trained the generator to maximize the log-probability of its samples being classified as real, minimizing $-\mathbb{E}_z[\log \sigma(D(G(z)))]$. Since $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$, its gradient is:

$$
\begin{aligned}
&\nabla_\theta \Big({-\mathbb{E}_z\big[\log \sigma(D(G(z)))\big]}\Big) \\
&\qquad = -\,\mathbb{E}_z\big[\sigma(-D(x'))\, \nabla_\theta D(G(z))\big].
\end{aligned}
$$

Both objectives push each sample in the same direction $\nabla_\theta D(G(z))$, differing only in the per-sample scalar weight:

$$
\begin{aligned}
w_{\textrm{sat}}(x') &= \sigma(D(x')), \\
w_{\textrm{ns}}(x') &= \sigma(-D(x')) = 1 - \sigma(D(x')).
\end{aligned}
$$

<p align="right">(16.1.6)</p>

<a id="eq_gan_weights" name="eq_gan_weights"></a>

As shown in [Figure: Per-sample generator gradient weights as a function of the…](#fig_gan_weights), the *non-saturating* weight $w_{\textrm{ns}}(x')$ approaches $1$ for confidently rejected samples ($D(x') \ll 0$), whereas $w_{\textrm{sat}}(x')$ decays as $e^{D(x')}$ (a ratio of $w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$, or $20\times$ at $D = -3$ and $148\times$ at $D = -5$).

![Per-sample generator gradient weights as a function of the discriminator logit $D(x')$ on a log scale. For confidently rejected samples ($D(x') \ll 0$), the saturating weight $\sigma(D)$ decays exponentially, whereas the non-saturating weight $\sigma(-D)$ remains near 1.](img/mdl-gan-weights.svg)

<a id="fig_gan_weights" name="fig_gan_weights"></a>

#### Effective Divergence of the Non-Saturating Loss <a id="effective-divergence-of-the-non-saturating-loss" name="effective-divergence-of-the-non-saturating-loss"></a>

What divergence does the non-saturating generator loss descend when the discriminator is held at its optimal response $D = \lambda = \log(p/q)$? Using $\log \sigma(-D) - \log \sigma(D) = -D$, we can decompose the non-saturating objective as:

$$
\begin{aligned}
&-\mathbb{E}_{x'}\big[\log \sigma(D(x'))\big] \\
&\qquad = \mathbb{E}_{x'}\big[-D(x')\big] - \mathbb{E}_{x'}\big[\log \sigma(-D(x'))\big].
\end{aligned}
$$

With $D$ fixed at $\lambda$, the first term on the right has the same gradient with respect to $q$ as the reverse KL divergence $D_{\textrm{KL}}(q \,\|\, p) = \mathbb{E}_q[\log(q/p)]$, while the second term is minus the minimax loss, whose gradient is by the envelope theorem that of $2\,\mathrm{JS}(p, q) = D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m)$ (Arjovsky & Bottou, 2017) (Exercise [Generator weights and their divergences](#ex_gan-generator-weight-divergences)). Combining the integrals using $\log(q/p) - \log(q/m) = \log(m/p)$ and $p + q = 2m$ yields:

$$
\begin{aligned}
&D_{\textrm{KL}}(q \,\|\, p) - D_{\textrm{KL}}(p \,\|\, m) - D_{\textrm{KL}}(q \,\|\, m) \\
&\qquad = \int q \log \frac{m}{p} + \int p \log \frac{m}{p} \\
&\qquad = \int (p + q) \log \frac{m}{p} \;=\; 2\, D_{\textrm{KL}}(m \,\|\, p).
\end{aligned}
$$

<p align="right">(16.1.7)</p>

<a id="eq_gan_ns_divergence" name="eq_gan_ns_divergence"></a>

Thus, against an optimal critic, the non-saturating generator descends $2\,D_{\textrm{KL}}(m \,\|\, p)$, the *softened reverse KL divergence* (Shannon et al., 2020), which shares the unique global minimum $q = p$.

Inspecting $2\,D_{\textrm{KL}}(m \,\|\, p)$ reveals an asymmetry in how errors are penalized:

- Where $q(x) > 0$ but $p(x) = 0$ (spurious samples outside the data support), $m(x) > 0 = p(x)$ and $D_{\textrm{KL}}(m \,\|\, p) = \infty$, heavily penalizing unrealistic samples.
- Where $p(x) > 0$ but $q(x) = 0$ (dropped modes of the data), $m(x) = p(x)/2$ and the integrand contributes only $p(x) \log \tfrac12$, a small finite penalty.

#### Mode Dropping <a id="subsec_gan_mode_dropping" name="subsec_gan_mode_dropping"></a>

When a generator covers only a subset of the modes of a multimodal distribution $p$, it exhibits *mode dropping* (or *mode collapse*). Suppose $p$ is an equal mixture of two disjoint modes and $q$ matches one mode perfectly while omitting the other. On the covered mode, $p = q/2$, so $D_{\textrm{KL}}(q \,\|\, p) = \log 2 \approx 0.69$ nats, $\mathrm{JS}(p, q) \approx 0.22$ nats, and $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.26$ nats. Dropping half of the data distribution costs only a quarter of a nat. By contrast, maximum likelihood minimizes the forward KL divergence $D_{\textrm{KL}}(p \,\|\, q)$, which is infinite whenever any part of $p$ is assigned zero density.

Worse still, at the optimal discriminator response $D^\star(x) = \log(p(x)/q(x)) = -\log 2$ on the covered mode, $D^\star$ is constant across the support of $q$, so $\nabla_\theta D^\star(G(z)) = 0$: the local gradient on the covered mode vanishes and provides no signal pointing toward the missing mode. Even with an imperfect discriminator that assigns, say, $D = 3$ to generated samples on the covered mode and $D = 5$ to real samples on the uncovered mode, each generated sample is weighted only against the fixed zero threshold via $\sigma(-3) \approx 0.05$, and the higher scores on the uncovered real mode never enter the generator update. [Section 16.3](#sec_gan_relativistic) examines whether comparing generated scores directly against real scores helps address this.

### Verifying the Theory on a 2D Gaussian <a id="verifying-the-theory-on-a-2d-gaussian" name="verifying-the-theory-on-a-2d-gaussian"></a>

To test the theoretical predictions quantitatively, we first train a linear generator on 2D Gaussian data, where $p$, $q$, $\lambda(x) = \log(p(x)/q(x))$, and $D_{\textrm{KL}}(q \,\|\, p)$ can all be computed in closed form.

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

`train_gan` alternates `update_D` and `step_G` across minibatches using Adam with $\beta_1 = 0.5$ (Radford et al., 2015) so that momentum adapts quickly to the changing objective. It also supports an optional per-epoch callback `on_epoch` and exponential moving average `ema`.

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

We generate 1,000 training points from $x = z A + b$ with $z \sim \mathcal{N}(0, I_2)$, so that the true data distribution is the tilted elliptical Gaussian $p = \mathcal{N}(b, A^\top A)$.

<a id="gan-data-and-models-1" name="gan-data-and-models-1"></a>

```python
torch.manual_seed(0)
Z = torch.normal(0.0, 1.0, (1000, 2))
A = torch.tensor([[1.0, 2.0], [-0.1, 0.5]])
b = torch.tensor([1.0, 2.0])
data = Z @ A + b
print(f'covariance of the data distribution:\n{A.T @ A}')
```

The generator is a single linear layer $G(z) = z A_q + \mu_q$, which induces the Gaussian distribution $q = \mathcal{N}(\mu_q, A_q^\top A_q)$. Because the log density ratio between two Gaussians with different covariances is quadratic, the discriminator uses a 3-layer MLP with two hidden layers of 16 leaky ReLU units (negative slope $0.2$; Exercise [Saturating critic activations](#ex_gan-dead-critic) examines what happens when saturating $\tanh$ activations are used instead).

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

Because $G(z) = z A_q + \mu_q$ defines a Gaussian $q = \mathcal{N}(\mu_q, \Sigma_q)$ with $\Sigma_q = A_q^\top A_q$, we can evaluate the exact KL divergence $D_{\textrm{KL}}(q \,\|\, p)$ in $d_x$ dimensions (Kullback, 1959):

$$
\begin{aligned}
&D_{\textrm{KL}}\big(\mathcal{N}(\mu_0, \Sigma_0) \,\|\, \mathcal{N}(\mu_1, \Sigma_1)\big) \\
&\qquad = \tfrac12 \Big[ \operatorname{tr}(\Sigma_1^{-1} \Sigma_0)
+ (\mu_1 - \mu_0)^\top \Sigma_1^{-1} (\mu_1 - \mu_0) \\
&\qquad\qquad - d_x + \log \tfrac{\det \Sigma_1}{\det \Sigma_0} \Big].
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

Without ever evaluating the density of $q$, adversarial training reduces $D_{\textrm{KL}}(q \,\|\, p)$ from $\sim 8$ nats at initialization (dominated by the low entropy of the initial $\mathcal{N}(0, 0.02^2)$ weights) to a few hundredths of a nat.

#### Verifying the Learned Log Density Ratio <a id="subsec_gan_verify_critic" name="subsec_gan_verify_critic"></a>

To test whether a trained discriminator accurately recovers $\lambda(x) = \log(p(x)/q(x))$ ([Eq. 16.1.3](#eq_gan_dstar)), we fix a generator $q$ with $A_q = [[1, 2], [-0.5, 0.5]]$ and $\mu_q = (1.5, 1.5)$ ($D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ nats) and train a fresh discriminator against this frozen $q$ for 2,000 steps.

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

The learned logits closely track the true log density ratio ($\text{correlation} \approx 0.98$, $R^2 > 0.90$). Deviations appear only at extreme negative values of $\lambda$ (generated samples where $p(x) \approx 0$): the piecewise-linear leaky-ReLU network extrapolates linearly rather than quadratically into the tails, and because $\tfrac{d}{dD}[-\log \sigma(-D)] = \sigma(D) \ll 1$ when $D \ll 0$, the log loss exerts almost no gradient to steepen the discriminator further once it is already confident.

#### Saturating versus Non-Saturating Generator Loss <a id="subsec_gan_saturation" name="subsec_gan_saturation"></a>

To compare the saturating and non-saturating weights ([Eq. 16.1.6](#eq_gan_weights)) when the generator starts far from the data, we shift the initial generator bias by $(-6, 6)$ ($\sim 8$ units from the data mean, $D_{\textrm{KL}}(q \,\|\, p) \approx 345$ nats) and compare `update_G` against `update_G_saturating`, which minimizes $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ directly.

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

In the first two epochs, both discriminators easily separate the distant generated points from the data, driving the discriminator loss near zero and $D(x') \ll 0$. Because $w_{\textrm{sat}}(x') = \sigma(D(x')) \approx 0$, the saturating generator stalls completely (still $335\text{--}340$ nats from the data after 20 epochs). By contrast, the non-saturating weight $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ preserves the discriminator's spatial gradient $\nabla_\theta D(G(z))$, pulling the generator onto the data distribution within 20 epochs ($D_{\textrm{KL}}(q \,\|\, p)$ of a few hundredths of a nat). Note that $w_{\textrm{ns}}$ only rescales $\nabla_\theta D$; it relies on the leaky-ReLU discriminator having a nonzero spatial slope at $x'$.

### Training an MLP GAN on Fashion-MNIST <a id="subsec_gan_fashion_mnist" name="subsec_gan_fashion_mnist"></a>

On images, neither $p(x)$ nor $q(x)$ is known in closed form, so we must monitor sample quality and the training losses. As a first image experiment, we train two leaky-ReLU MLPs on the 60,000 $28 \times 28$ grayscale images of Fashion-MNIST ([Section 3.2](08_chapter_linear-classification.md#sec_fashion_mnist)), scaled to $[-1, 1]$. The generator maps a 100-dimensional latent vector through hidden layers of 256 and 512 units to 784 pixels with a $\tanh$ output activation; the discriminator maps 784 pixels through 512 and 256 units to a single logit. We save the helper `make_mlp` for building simple MLPs in later sections.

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

After training, we draw 30 latent vectors from $\mathcal{N}(0, I_{100})$, pass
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

A generative adversarial network trains an implicit generator $x' = G(z)$ without an explicit likelihood by pairing it with a discriminator (or critic) $D$ that separates real data $x \sim p$ from generated samples $x' \sim q$. Under binary log loss, the optimal discriminator logit recovers the log density ratio $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, and the optimal value function reduces to $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$, where $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ is the mutual information between a sample from $m = (p + q)/2$ and its source label. When generated samples are confidently rejected ($D(x') \ll 0$), the literal minimax generator weight $w_{\textrm{sat}}(x') = \sigma(D(x'))$ vanishes exponentially, whereas the non-saturating generator loss $-\mathbb{E}[\log \sigma(D(G(z)))]$ maintains near-unit weight $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$. Against an optimal discriminator, the non-saturating loss descends $2\,D_{\textrm{KL}}(m \,\|\, p)$, which heavily penalizes out-of-support samples while assigning only a bounded penalty to dropped modes.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_gan-log-loss-game-identifies" name="ex_gan-log-loss-game-identifies"></a>**Excess loss and the additive constant.** Let $\eta = p / (p + q)$ and let $D_{\textrm{b}}(a \,\|\, u)$ be the KL divergence between Bernoulli distributions with parameters $a$ and $u$.
    1. Show that every critic satisfies $V(D^\star) - V(D) = 2\, \mathbb{E}_{m}\big[D_{\textrm{b}}(\eta \,\|\, \sigma(D))\big]$, so that $D^\star$ is the unique maximizer of [Eq. 16.1.2](#eq_gan_V) up to $m$-null sets.
    1. Conclude that $V(D^\star + b) < V(D^\star)$ for every constant $b \neq 0$.
    1. Expand to second order in $b$ to show

       $$V(D^\star + b) - V(D^\star) = -\frac{b^2}{2} \int \frac{p q}{p + q}\, dx + O(b^3),$$

       with coefficient in $[0, \tfrac12]$. When $p$ and $q$ are nearly disjoint, how tightly do finite samples pin down the additive constant of $D$?

1. <a id="ex_gan-measure-zero-supports" name="ex_gan-measure-zero-supports"></a>**Supports of measure zero.**
    1. A generator $G(z) = z v + \mu_q$ with a 1D latent $z \in \mathbb{R}$ places its samples on a line in $\mathbb{R}^2$. Show that $\mathrm{JS}(p, q) = \log 2$ against the 2D Gaussian data distribution $p = \mathcal{N}(\mu_p, A^\top A)$ for every $v$ and $\mu_q$.
    1. Show that $\mathrm{JS}(\hat p, q) = \log 2$ for the empirical distribution $\hat p$ of the 1,000 training points and every continuous density $q$ (including $q = p$).
    1. For a $\kappa$-Lipschitz critic $D$, use Kantorovich–Rubinstein duality ([Optimal Transport and the Wasserstein Distance](34_chapter_mdl-information-theory.md#sec_mdl-optimal-transport)) to show that replacing $p$ by $\hat p$ in [Eq. 16.1.2](#eq_gan_V) changes $V(D)$ by at most $\kappa\, W_1(\hat p, p)$. Why does restricting the Lipschitz constant make training on empirical samples informative?

1. <a id="ex_gan-dead-critic" name="ex_gan-dead-critic"></a>[code] **Saturating critic activations.** ● Replace the leaky-ReLU activations in `make_nets` with $\tanh$ units and hidden widths of 5 and 3.
    1. Rerun the non-saturating arm of [Saturating versus Non-Saturating Generator Loss](#subsec_gan_saturation) for five seeds and record the final $D_{\textrm{KL}}(q \,\|\, p)$ and critic loss.
    1. For a stalled run, inspect the hidden activations and $\|\nabla_x D(x)\|$ at real and generated samples. Why does saturating the critic's hidden units prevent the non-saturating generator loss from recovering?
    1. Both a converged generator ($q = p$) and a constant critic ($D(x) = 0$) yield a critic loss of $2\log 2$. Which diagnostic in this section distinguishes the two?

1. <a id="ex_gan-class-coverage" name="ex_gan-class-coverage"></a>[code] **Class coverage of the Fashion-MNIST generator.** ●
    1. Train LeNet ([Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet)) on Fashion-MNIST, classify 1,000 samples from `net_G_img`, and compare the predicted class histogram against the uniform data distribution.
    1. Repeat for generators trained for 5 and 40 epochs. Does longer training make the class distribution more uniform?
    1. How does forced classification into 10 classes bias the histogram when some generated images are blurry or ambiguous? Relate your findings to mode dropping ([Mode Dropping](#subsec_gan_mode_dropping)).

1. <a id="ex_gan-generator-weight-divergences" name="ex_gan-generator-weight-divergences"></a>**Generator weights and their divergences.** ●● A generator loss $\mathbb{E}_z[g(D(G(z)))]$ with fixed critic $D$ has gradient $-\mathbb{E}_z[w(D)\, \nabla_\theta D(G(z))]$ where $w = -g'$. Assume $D$ is held at the optimal log density ratio $\lambda = \log(p / q_{\theta_0})$ for the current generator $q_{\theta_0}$, and write $\rho = e^D = p / q_{\theta_0}$.
    1. Using $\int \nabla_\theta q_\theta = 0$, show that the unweighted loss $\mathbb{E}_z[-D(G(z))]$ ($w = 1$) has gradient $\nabla_\theta D_{\textrm{KL}}(q_\theta \,\|\, p)$ at $\theta = \theta_0$.
    1. For the $f$-divergence $D_f(p \,\|\, q_\theta) = \mathbb{E}_{q_\theta}[f(p/q_\theta)]$ ([The f-Divergence Template](34_chapter_mdl-information-theory.md#sec_mdl-f-divergences)), show that $\nabla_\theta D_f\big|_{\theta_0} = -\mathbb{E}_z\big[\rho^2 f''(\rho)\, \nabla_\theta D(G(z))\big]$, so a weight function $w$ corresponds to the $f$-divergence satisfying $\rho^2 f''(\rho) = w(\log \rho)$.
    1. Identify the divergences corresponding to $w_{\textrm{sat}}$, $w = 1$, $w(t) = e^t$ (Goodfellow, 2016), and $w_{\textrm{ns}}$ (Theorem 2.5 of Arjovsky & Bottou (2017)).
    1. Use [Eq. 16.1.7](#eq_gan_ns_divergence) to evaluate $2\,D_{\textrm{KL}}(m \,\|\, p)$ when $p$ has $K$ equal disjoint modes and $q$ covers only one of them, and compare its growth in $K$ with $D_{\textrm{KL}}(q \,\|\, p) = \log K$.

   *Adapted from Stefano Ermon and Aditya Grover's [CS236: Deep Generative Models](https://cs236.stanford.edu).*

1. <a id="ex_gan-finite-sample-critic" name="ex_gan-finite-sample-critic"></a>[extended] **Finite samples and critic capacity.** ●● When the sample size exceeds the number of critic parameters by a factor of $\tilde O(1/\epsilon^2)$, the empirical critic value concentrates within $\epsilon$ of its population value (Arora et al., 2017). Fix the generator to the true data distribution ($G(z) = z A + \mu_p$, so $q = p$).
    1. Train 2-hidden-layer critics of width 4, 16, 128, and 1,024 on $n \in \{100, 1000, 10000\}$ fixed training points from $p$ (Adam at $10^{-3}$, 4,000 steps of batch size 256). Plot the generalization gap between the training loss and the population loss on fresh draws against parameter count.
    1. The Fashion-MNIST critic in [Training an MLP GAN on Fashion-MNIST](#subsec_gan_fashion_mnist) has $\sim 530{,}000$ parameters and trains on 60,000 images. Design and run a test using the Fashion-MNIST test set to check whether its sub-$2\log 2$ loss reflects memorization of the training set or genuine discrepancy between $p$ and $q$.

[Discussions](https://d2l.discourse.group/t/36808)

## Adversarial Objectives and Divergences <a id="sec_gan_objectives" name="sec_gan_objectives"></a>

Most GAN implementations offer several interchangeable training objectives: non-saturating logistic loss, least squares (LSGAN), hinge loss, and Wasserstein loss. [Section 16.1](#sec_basic_gan) analyzed the logistic objective, showing that its optimal discriminator recovers the log density ratio $\lambda(x) = \log(p(x)/q(x))$ and its minimax value is the Jensen–Shannon divergence—a quantity that saturates once the supports of $p$ and $q$ cease to overlap. What divergences do the other objectives measure? And when generated samples lie far from the data, does a vanishing gradient stem from the loss function, the critic architecture, or the underlying divergence?

Every objective in this family modifies either the scoring functions applied to the critic's outputs or the function class $\mathcal{T}$ over which the critic optimizes. Unconstrained critics paired with classification losses evaluate $f$-divergences, which depend only on the pointwise density ratio $p(x)/q(x)$. Constraining the critic to a smooth function class with linear payoffs instead yields *integral probability metrics* (IPMs), such as Maximum Mean Discrepancy (MMD) and the Wasserstein-1 distance ($W_1$), which remain sensitive to spatial distances even when supports are disjoint. Below, we derive both families and compare their behavior on separated 1D Gaussians and a 2D Gaussian mixture.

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

In [Section 16.1](#sec_basic_gan), the critic received $\log \sigma(D(x))$ on real samples $x \sim p$ and $\log \sigma(-D(x'))$ on generated samples $x' \sim q$. Replacing these log-likelihood terms with general payoff functions $\ell_p$ and $\ell_q$ over a critic class $\mathcal{T}$ yields the general adversarial discrepancy:

$$
\begin{aligned}
d(p, q) &= \sup_{T \in \mathcal{T}} \Big\{ \mathbb{E}_{x \sim p}\big[\ell_p(T(x))\big] \\
&\qquad\qquad + \mathbb{E}_{x' \sim q}\big[\ell_q(T(x'))\big] \Big\}.
\end{aligned}
$$

<p align="right">(16.2.1)</p>

<a id="eq_gan_template" name="eq_gan_template"></a>

Setting $\ell_p(t) = \log \sigma(t)$ and $\ell_q(t) = \log \sigma(-t)$ with $\mathcal{T}$ unconstrained recovers $2\,\mathrm{JS}(p, q) - 2\log 2$. Throughout this section, the critic maximizes the sum of expected payoffs (equivalently, minimizes the negative payoffs, which we refer to as the critic loss).

[Table: Taxonomy of adversarial objectives by critic input and function-class…](#tab_gan_objective_families) organizes the chapter's objectives along two axes: whether the critic scores individual samples or real–generated pairs, and whether the critic class $\mathcal{T}$ is unconstrained or regularized.

Taxonomy of adversarial objectives by critic input and function-class constraint.

<a id="tab_gan_objective_families" name="tab_gan_objective_families"></a>

| | unconstrained critic | constrained or penalized critic |
|:---|:---|:---|
| **single-sample critic** | classification losses (logistic, least squares, hinge) $\to$ $f$-divergences of $p/q$ | linear payoffs on an RKHS ball (MMD) or Lipschitz ball ($W_1$); hinge loss with spectral normalization |
| **pairwise critic** | relativistic pairing loss (RpGAN, [Section 16.3](#sec_gan_relativistic)) | pairing loss with zero-centered gradient penalties $R_1 + R_2$ (R3GAN, [Section 16.4](#sec_gan_convergence), [Section 16.5](#sec_dcgan)) |

Note that for any fixed critic $T$, the expectation inside [Eq. 16.2.1](#eq_gan_template) is linear in the distribution $q$. Because the supremum of a family of linear functionals is convex, $d(p, q)$ is always convex in the probability measure $q$ for fixed $p$. However, because the set of distributions $\{q_\theta\}$ parameterized by a neural network $G_\theta$ is not convex, convexity in distribution space does not imply convexity in the generator parameters $\theta$ (Exercise [Convexity in distribution space versus parameter space](#ex_objectives-convexity-parameterization)).

### Classification Losses and $f$-Divergences <a id="classification-losses-and-f-divergences" name="classification-losses-and-f-divergences"></a>

#### A Two-Outcome Example <a id="a-two-outcome-example" name="a-two-outcome-example"></a>

Consider a binary outcome space (heads and tails) with data distribution $p = (\tfrac34, \tfrac14)$ and generator distribution $q = (\tfrac14, \tfrac34)$, sampled with equal prior probability $\tfrac12$. Given an outcome, the Bayes posterior probability that it came from $p$ is $\eta = p/(p + q)$, which equals $\tfrac34$ for heads and $\tfrac14$ for tails. A blind prediction ($D = 0$) predicts $\tfrac12$ regardless of the outcome. The reduction in expected loss from observing the outcome depends on the classification loss:

- *Log loss*: the optimal prediction $\eta$ achieves binary entropy $H_b(\tfrac34) = 0.562$ nats versus $\log 2 = 0.693$ nats for a blind guess, saving $0.131\text{ nats} = \mathrm{JS}(p, q)$.
- *Squared error* on probabilities: predicting $\eta$ achieves expected loss $\tfrac34 \cdot \tfrac14 = \tfrac{3}{16}$ versus $\tfrac14$ for predicting $\tfrac12$, saving $\tfrac{1}{16}$.
- *Hinge loss* on a score $t$: the optimal scores $t = +1$ (heads) and $t = -1$ (tails) achieve expected loss $2 \cdot \tfrac14 = \tfrac12$ versus $1$ at $t = 0$, saving $\tfrac12 = \mathrm{TV}(p, q) = \tfrac12 \sum |p - q|$.

Each loss assigns a different nonnegative divergence to the same pair $(p, q)$ based on the same posterior $\eta$. We now show that every margin-based classification loss defines an $f$-divergence.

#### The Bayes-Risk Gap <a id="the-bayes-risk-gap" name="the-bayes-risk-gap"></a>

Symmetric classification losses apply a single margin payoff $\ell$ to $D(x)$ on real samples and to $-D(x')$ on generated samples ($\ell_p(t) = \ell(t)$, $\ell_q(t) = \ell(-t)$):

$$
V_\ell(D) \;=\; \mathbb{E}_{x \sim p}\big[\ell(D(x))\big] + \mathbb{E}_{x' \sim q}\big[\ell(-D(x'))\big].
$$

<p align="right">(16.2.2)</p>

<a id="eq_gan_margin" name="eq_gan_margin"></a>

Here the signed score $t$ ($+D(x)$ on real data, $-D(x')$ on generated data) is the classification *margin*. At each point $x$, $p(x)\ell(t) + q(x)\ell(-t) = 2m(x)\big[\eta(x)\ell(t) + (1 - \eta(x))\ell(-t)\big]$, where $m = (p+q)/2$ and $\eta(x) = p(x)/(p(x)+q(x))$. The minimum pointwise expected loss at posterior $\eta$ is the *conditional Bayes risk*:

$$
L(\eta) \;=\; \inf_{t} \Big\{ \eta \, \big({-\ell(t)}\big) + (1 - \eta)\, \big({-\ell(-t)}\big) \Big\}.
$$

<p align="right">(16.2.3)</p>

<a id="eq_gan_bayes_risk" name="eq_gan_bayes_risk"></a>

As an infimum of affine functions of $\eta$, $L(\eta)$ is concave on $[0, 1]$. A constant critic ($t = 0$) achieves risk $L(\tfrac12)$. The reduction in risk from observing $x$ is the *Bayes-risk gap*:

$$
\Delta_\ell(p, q) \;=\; L(\tfrac12) - \mathbb{E}_{x \sim m}\big[L(\eta(x))\big],
$$

<p align="right">(16.2.4)</p>

<a id="eq_gan_bayes_gap" name="eq_gan_bayes_gap"></a>

which determines the optimal value $\sup_D V_\ell(D) = 2\Delta_\ell(p, q) - 2L(\tfrac12)$. By Jensen's inequality and $\mathbb{E}_m[\eta] = \tfrac12$, $\Delta_\ell(p, q) \geq 0$.

#### Bayes-Risk Gaps as $f$-Divergences <a id="bayes-risk-gaps-as-f-divergences" name="bayes-risk-gaps-as-f-divergences"></a>

Recall from [The f-Divergence Template](34_chapter_mdl-information-theory.md#sec_mdl-f-divergences) that an $f$-divergence averages a convex function $f$ (with $f(1) = 0$) of the density ratio $\rho(x) = p(x)/q(x)$ under $q$: $D_f(p \,\|\, q) = \mathbb{E}_{x \sim q}[f(\rho(x))]$.

**Proposition.** *If the conditional Bayes risk $L$ is finite on $[0, 1]$, then*

$$
\begin{aligned}
\Delta_\ell(p, q) &= D_f(p \,\|\, q) \\
\textrm{with}\quad f(u) &= L(\tfrac12) - \frac{u+1}{2}\, L\!\left(\frac{u}{u+1}\right),
\end{aligned}
$$

*where $f$ is convex on $[0, \infty)$ with $f(1) = 0$.*

**Proof.** Substituting $u = \rho = p/q$ gives $m = q\,(u+1)/2$ and $\eta = u/(u+1)$, so

$$
\mathbb{E}_{x \sim m}\big[L(\eta(x))\big] = \int q \, \frac{u+1}{2}\, L\!\left(\frac{u}{u+1}\right),
$$

and moving $L(\tfrac12) = \int q\, L(\tfrac12)$ inside the integral yields $\Delta_\ell(p, q) = \mathbb{E}_q[f(\rho)]$. Writing the concave function $L(v) = \inf_j \{\alpha_j v + \beta_j\}$ as the lower envelope of its tangent lines shows that $(u+1)L(u/(u+1)) = \inf_j \{\alpha_j u + \beta_j(u+1)\}$ is concave in $u$; hence $f(u)$ is convex, and $f(1) = L(\tfrac12) - L(\tfrac12) = 0$. $\blacksquare$

Thus, every symmetric classification loss with an unconstrained critic evaluates an $f$-divergence, and its optimal critic $D^\star(x)$ is a monotone *link function* of the log density ratio $\lambda(x) = \log(p(x)/q(x))$.

#### Divergences of Common Classification Losses <a id="divergences-of-common-classification-losses" name="divergences-of-common-classification-losses"></a>

[Table: Classification losses with an unconstrained critic: margin loss…](#tab_gan_loss_divergences) summarizes four standard classification losses, their conditional Bayes risks $L(\eta)$, Bayes-risk gaps $\Delta_\ell(p, q)$, optimal critic links $D^\star(\lambda)$, and the practical generator losses used with them.

Classification losses with an unconstrained critic: margin loss $-\ell(t)$, Bayes risk $L(\eta)$, Bayes-risk gap $\Delta_\ell(p, q)$, optimal critic link $D^\star(\lambda)$, and practical generator loss on $D = D(x')$.

<a id="tab_gan_loss_divergences" name="tab_gan_loss_divergences"></a>

| loss | margin loss $-\ell(t)$ | Bayes risk $L(\eta)$ | gap $\Delta_\ell(p,q)$ | optimal critic link | generator loss |
|:---|:---|:---|:---|:---|:---|
| logistic | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p,q)$ | $\lambda$ | $-\log \sigma(D)$ |
| least squares (LSGAN) | $\tfrac14 (1 - t)^2$, $t = 2D - 1$ | $\eta(1-\eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac12 (D - 1)^2$ |
| squared hinge | $\max(0, 1 - t)^2$ | $4\eta(1-\eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda/2)$ | $-D$ |
| hinge | $\max(0, 1 - t)$ | $2\min(\eta, 1-\eta)$ | $\mathrm{TV}(p,q)$ | $\operatorname{sign} \lambda$ | $-D$ |

In LSGAN (Mao et al., 2017), the critic regresses onto targets $1$ (real) and $0$ (fake), which under $t = 2D - 1$ corresponds to squared margin loss $\tfrac14(1 - t)^2$ and evaluates one-quarter of the Vincze–Le Cam divergence $\chi^2(p \,\|\, m) = \tfrac12 \int (p-q)^2/(p+q)$. The hinge loss (Lim & Ye, 2017) evaluates total variation $\mathrm{TV}(p, q) = \tfrac12 \int |p - q|$, and its optimal critic outputs $\operatorname{sign} \lambda$ (with any value in $[-1, 1]$ optimal at $\eta = \tfrac12$). The squared hinge loss shares the hinge margin and generator objective $-D(x')$, but its smooth link $\tanh(\lambda/2)$ preserves the magnitude of $\lambda$. In practice, each loss uses a non-saturating generator objective (final column) that shares the equilibrium $q = p$.

#### The Fenchel–Young Variational Bound ($f$-GAN) <a id="the-fenchelyoung-variational-bound-f-gan" name="the-fenchelyoung-variational-bound-f-gan"></a>

Because [Eq. 16.2.2](#eq_gan_margin) applies the same payoff to $D$ and $-D$, its Bayes risk satisfies $L(\eta) = L(1 - \eta)$, so every classification gap $\Delta_\ell(p, q)$ is symmetric in $p$ and $q$ and bounded above by $L(\tfrac12)$ (Exercise [Symmetric $f$-divergences from classification losses](#ex_objectives-divergences-a-loss-can-reach)). Reaching asymmetric or unbounded $f$-divergences such as the forward KL divergence $D_{\textrm{KL}}(p \,\|\, q)$ requires asymmetric payoffs $\ell_p \neq \ell_q$.

Let $f^*(t) = \sup_u \{ut - f(u)\}$ be the *convex conjugate* of a convex divergence function $f$. By the Fenchel–Young inequality, $f(u) \geq ut - f^*(t)$ for all $u, t$, with equality when $t = f'(u)$. Setting $u = \rho(x) = p(x)/q(x)$ and $t = T(x)$ and taking the expectation under $q$ (using $\mathbb{E}_q[\rho\, T] = \mathbb{E}_p[T]$) yields the variational lower bound of $f$-GAN (Nowozin et al., 2016) ([The Fenchel Conjugate and the Critic Bound](34_chapter_mdl-information-theory.md#sec_mdl-f-gan-dual)):

$$
D_f(p \,\|\, q) \;\geq\; \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[f^*(T(x'))\big].
$$

<p align="right">(16.2.5)</p>

<a id="eq_gan_fgan_bound" name="eq_gan_fgan_bound"></a>

This matches our template [Eq. 16.2.1](#eq_gan_template) with $\ell_p(t) = t$ and $\ell_q(t) = -f^*(t)$, and is tight at the optimal critic $T^\star(x) = f'(\rho(x))$ (Exercise [Jensen–Shannon convex conjugate](#ex_objectives-variational-bound-eqref-eq)). For the forward KL divergence, $f(u) = u \log u$ has conjugate $f^*(t) = e^{t-1}$ and optimal critic $T^\star(x) = 1 + \log \rho(x) = 1 + \lambda(x)$.

#### Verifying Critic Link Functions Empirically <a id="subsec_gan_objectives_critics" name="subsec_gan_objectives_critics"></a>

We now verify that critics trained under the logistic, least-squares, hinge, and forward-KL objectives learn their respective theoretical link functions of $\lambda(x)$: $\lambda$, $\sigma(\lambda)$, $\operatorname{sign} \lambda$, and $1 + \lambda$. We define $p$ as a uniform mixture of three 2D Gaussians and construct a perturbed 3-component mixture $q$ so that $\lambda(x)$ is known analytically everywhere.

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

A link describes the best response to a fixed $q$, so we train a fresh critic against the hand-set $q$ under three of the losses, and a fourth to maximize the forward-KL bound $\mathbb{E}_p[T] - \mathbb{E}_q[e^{T-1}]$.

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

All four networks track their predicted theoretical links of $\lambda(x)$: the identity $\lambda$, the sigmoid $\sigma(\lambda)$, the step function $\operatorname{sign} \lambda$, and the shifted identity $1 + \lambda$. Note the wider scatter of the hinge critic near $\lambda = 0$, where any output in $[-1, 1]$ achieves the minimum conditional risk.

### Integral Probability Metrics <a id="integral-probability-metrics" name="integral-probability-metrics"></a>

Whereas $f$-divergences pair an unconstrained critic with nonlinear payoffs, *integral probability metrics* (IPMs) use linear payoffs $\ell_p(t) = t$ and $\ell_q(t) = -t$ while restricting the critic to a symmetric function class $\mathcal{F}$ ([Integral Probability Metrics and MMD](34_chapter_mdl-information-theory.md#sec_mdl-ipm-mmd)):

$$
d_{\mathcal{F}}(p, q) \;=\; \sup_{T \in \mathcal{F}} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}.
$$

<p align="right">(16.2.6)</p>

<a id="eq_gan_ipm" name="eq_gan_ipm"></a>

Without a constraint on $\mathcal{F}$, scaling $T$ by an arbitrary positive constant would send the difference of expectations to $+\infty$ whenever $p \neq q$. When $\mathcal{F}$ consists of smooth functions, $d_{\mathcal{F}}(p, q)$ depends on the spatial geometry of $\mathcal{X}$ rather than just the pointwise ratio $p(x)/q(x)$.

#### Maximum Mean Discrepancy (MMD) <a id="maximum-mean-discrepancy-mmd" name="maximum-mean-discrepancy-mmd"></a>

Given a positive-definite kernel $k(x, x')$, such as the Gaussian RBF kernel $k(x, x') = \exp(-\|x - x'\|^2/(2s^2))$ with bandwidth $s$, choosing $\mathcal{F}$ to be the unit ball of the reproducing kernel Hilbert space (RKHS) associated with $k$ yields the *Maximum Mean Discrepancy* (Gretton et al., 2012) ([Integral Probability Metrics and MMD](34_chapter_mdl-information-theory.md#sec_mdl-ipm-mmd)), whose squared value has a closed form in terms of pairwise kernel expectations:

$$
\begin{aligned}
\mathrm{MMD}^2(p, q)
&= \mathbb{E}_{x, \tilde x \sim p}\big[k(x, \tilde x)\big] + \mathbb{E}_{x', \tilde x' \sim q}\big[k(x', \tilde x')\big] \\
&\quad - 2\, \mathbb{E}_{x \sim p,\, x' \sim q}\big[k(x, x')\big].
\end{aligned}
$$

<p align="right">(16.2.7)</p>

<a id="eq_gan_mmd2" name="eq_gan_mmd2"></a>

The optimal test function (up to scaling) is the *witness function* $w(x) = \mathbb{E}_{\tilde x \sim p}[k(x, \tilde x)] - \mathbb{E}_{\tilde x' \sim q}[k(x, \tilde x')]$, which measures the difference between a point's average similarity to $p$ and its average similarity to $q$. Because [Eq. 16.2.7](#eq_gan_mmd2) requires no critic network, a generator can minimize the unbiased finite-sample estimator `mmd2_unbiased` directly (also used in [Section 16.5](#sec_dcgan) to compute KID).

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

#### Wasserstein-1 Distance ($W_1$) <a id="wasserstein-1-distance-w1" name="wasserstein-1-distance-w1"></a>

Choosing $\mathcal{F}$ to be the class of *1-Lipschitz* functions ($|T(x) - T(y)| \leq \|x - y\|$ for all $x, y$) yields the *Wasserstein-1* (or *Earth Mover's*) distance via Kantorovich–Rubinstein duality ([Optimal Transport and the Wasserstein Distance](34_chapter_mdl-information-theory.md#sec_mdl-optimal-transport)):

$$
W_1(p, q) \;=\; \inf_{\pi \in \Pi(p, q)} \mathbb{E}_{(x, x') \sim \pi}\big[\|x - x'\|\big],
$$

where $\Pi(p, q)$ is the set of joint transport plans with marginals $p$ and $q$. An optimal 1-Lipschitz critic (a *Kantorovich potential*) has unit gradient norm along the optimal transport rays from $q$ to $p$. In 1D, $W_1(p, q) = \int_{-\infty}^\infty |F_p(t) - F_q(t)|\,dt$, so shifting a distribution by $\mu$ gives $W_1(p, q) = |\mu|$ with constant unit slope at any separation.

In higher dimensions, Wasserstein GANs (WGANs) approximate the 1-Lipschitz constraint on a neural network critic $T$ via three main mechanisms:

1. *Weight clipping* (Arjovsky et al., 2017) clamps weights to $[-c, c]$, enforcing $\kappa$-Lipschitzness for an architecture-dependent constant $\kappa$ at the cost of restricting capacity.
2. *Gradient penalty* (WGAN-GP) (Gulrajani et al., 2017) adds $\gamma\,\mathbb{E}[(\|\nabla_x T(\tilde x)\| - 1)^2]$ at random interpolants $\tilde x = u x + (1-u)x'$ between real and generated samples.
3. *Spectral normalization* (Miyato et al., 2018) normalizes each weight matrix by its largest singular value $\sigma_{\max}(W)$, bounding the Lipschitz constant of every linear layer by $1$.

Notice that the hinge loss bridges the two families: when $|D(x)| \leq 1$, its payoffs are linear, so an unconstrained hinge critic corresponds to the IPM over functions bounded by $|D(x)| \leq 1$ (evaluating $2\,\mathrm{TV}(p, q) - 2$). Combining the hinge loss with spectral normalization (making $D$ both bounded and $\kappa$-Lipschitz, as in SAGAN and BigGAN) yields a critic whose value grows linearly like $\kappa\,W_1$ up to separation $2/\kappa$ before saturating.

#### Sample Complexity in High Dimensions <a id="subsec_gan_objectives_estimation" name="subsec_gan_objectives_estimation"></a>

Fixed-kernel MMD and empirical $W_1$ differ sharply in sample complexity: the unbiased $\mathrm{MMD}^2$ estimator converges at the dimension-independent rate $O(n^{-1/2})$ (Gretton et al., 2012) (although the quantity being estimated, the $\mathrm{MMD}^2$ of a given shift under a fixed kernel, can itself shrink as the dimension grows (Ramdas et al., 2015)), whereas the plug-in empirical $W_1$ distance in dimension $d_x > 2$ suffers from the curse of dimensionality at rate $O(n^{-1/d_x})$ (Weed & Bach, 2019). Meanwhile, variational $f$-divergence estimators can suffer from high variance when $\rho = p/q$ is large: for example, in the forward-KL dual bound, the variance of $e^{T^\star(x') - 1} = \rho(x')$ under $q$ equals $\chi^2(p \,\|\, q)$, which can diverge even when $D_{\textrm{KL}}(p \,\|\, q) < \infty$ (Exercise [Sample complexity and dimension](#ex_objectives-estimation-and-dimension)).

### Gradients Far from and Near the Data <a id="subsec_gan_objectives_gradients" name="subsec_gan_objectives_gradients"></a>

#### Divergence Slope versus Separation <a id="subsec_gan_objectives_separation" name="subsec_gan_objectives_separation"></a>

To see how the population divergences behave as two distributions separate, consider $p = \mathcal{N}(0, 1)$ and $q = \mathcal{N}(\mu, 1)$ as a function of the separation $\mu > 0$. Here $W_1(p, q) = \mu$ has constant derivative $1$, $\mathrm{JS}(p, q)$ can be integrated numerically, and $\mathrm{MMD}^2(p, q)$ under the Gaussian RBF kernel of bandwidth $s$ has the exact Gaussian integral:

$$
\mathrm{MMD}^2(p, q) \;=\; \frac{2s}{\sqrt{s^2 + 2}} \left( 1 - \exp\!\left( -\frac{\mu^2}{2(s^2 + 2)} \right) \right),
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

As shown in the plot and [Figure: Optimal critics when $p$ (blue) and $q$ (orange) have disjoint…](#fig_gan_critics_separated), the derivative of $\mathrm{JS}(p, q)$ drops by over two orders of magnitude by $\mu = 7$ ($0.0013$ vs. $0.20$ at $\mu = 1$) and reaches $1.5 \times 10^{-22}$ at $\mu = 20$. By contrast, $W_1$ maintains unit slope at every distance, and $\mathrm{MMD}^2$ maintains a strong gradient up to separations on the order of the kernel bandwidth $s$.

![Optimal critics when $p$ (blue) and $q$ (orange) have disjoint supports. Left: the JS optimal critic $\log(p/q)$ takes values $+\infty$ on $\operatorname{supp}(p)$ and $-\infty$ on $\operatorname{supp}(q)$, with zero slope on both. Middle: the $W_1$ Kantorovich potential is a linear ramp of unit slope. Right: the MMD witness $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ is a smooth difference of kernel bumps whose tail slopes toward $p$.](img/mdl-gan-critics-separated.svg)

<a id="fig_gan_critics_separated" name="fig_gan_critics_separated"></a>

#### Trained Critics from a Separated Start <a id="subsec_gan_objectives_separated_start" name="subsec_gan_objectives_separated_start"></a>

Theoretical divergence curves assume an optimal critic over all measurable functions. In practice, the critic is a finite neural network trained for a few steps per generator update. To test how trained critics behave from a distant initialization, we fit a 1D location generator $q_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) starting at $\theta_0 = 6$ to $p = \mathcal{N}(0, 1)$, updating $\theta$ by vanilla SGD (so step sizes directly reflect gradient magnitudes) against a 2-hidden-layer ReLU critic updated 5 times per generator step.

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

We compare six configurations across three seeds each: saturating logistic, non-saturating logistic, hinge, WGAN-GP ($\gamma = 10$, two-sided penalty $(|T'| - 1)^2$), WGAN-GP with a one-sided penalty $\max(0, |T'| - 1)^2$, and median-bandwidth MMD. For each run we report the median generator gradient magnitude over the first 100 steps, the trajectory of $\theta$, the *arrival* step (first step where $|\theta| < 0.5$), and the *farthest* excursion $\max |\theta|$ after arrival.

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
- **Hinge critic:** Although the theoretical optimal hinge critic $\operatorname{sign} \lambda$ has zero slope inside both clouds, a finite ReLU MLP interpolates smoothly across the gap with slope $1.1\text{--}1.7$, driving the generator to the target by steps $700\text{--}950$.
- **Median-bandwidth MMD:** Besides the saturating arm, this is the only one that has not arrived by step 1,500, where $\theta \approx 1.3$. The generator is slow here, but it has not stalled. Because the median heuristic keeps the bandwidth comparable to the separation, the gradient never vanishes. At $\sim 0.2$ it is about six times smaller than the slope of the $W_1$ critics in the next item, and plain gradient steps of size $0.01$ need correspondingly longer.
- **Two-sided vs. one-sided WGAN-GP:** Both $W_1$ arms pull the generator inward at slope $\approx 1.26$ (minimizing $-ad + 10(a-1)^2$ gives $a = 1 + d/20$) and arrive near step 500. After arrival, however, every two-sided `W1 + GP` run overshoots heavily (`farthest` $> 1$, up to $> 7$), whereas no one-sided run ever moves farther out than its arrival point (`farthest` $\le 0.5$), and by step 1,000 every one is within $0.06$ of the origin. Why? Once $\theta$ crosses $0$, the critic must reverse its slope from negative to positive. Because the two-sided penalty $(|T'| - 1)^2$ penalizes a flat critic ($T' = 0$) by $\gamma$, it creates a potential barrier at zero slope that traps the critic on the old slope sign ($1 - d/20$) or causes all ReLU units to die, as confirmed by inspecting the critic slopes and active ReLU counts at step 1,500 below:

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

The one-sided penalty $\max(0, |T'| - 1)^2$ imposes no penalty when $|T'| \leq 1$, allowing the critic to pass freely through zero slope as $\theta$ reaches the data. [Section 16.4](#sec_gan_convergence) analyzes zero-centered penalties ($R_1$ and $R_2$) that actively pull the critic slope to zero at equilibrium.

#### Comparing Five Objectives on a 2D Gaussian Mixture <a id="subsec_gan_objectives_testbed" name="subsec_gan_objectives_testbed"></a>

Next, we compare five objectives when the generator and data supports overlap: non-saturating logistic, least squares, hinge, squared hinge, and multi-bandwidth MMD ($s \in \{0.5, 1.0, 2.0\}$). The generator `MixtureGenerator` parameterizes a 3-component Gaussian mixture initialized with displaced means `mu_0` and narrower scales `A_0 = 0.4 * I` ($\mathrm{JS}(p, q_0) \approx 0.53$ nats).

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

`train_toy` takes the two losses as arguments and alternates one critic step with one generator step. The MMD arm, stored with the critic loss `None`, takes only the generator step, on `mmd2_loss(X, fake)` instead of the critic's scores. Every 200 steps it records the exact $\mathrm{JS}(p, q_t)$.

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

For each of three seeds per objective, we report the median $\mathrm{JS}(p, q_t)$ over the final 2,000 steps and the first step reaching $\mathrm{JS}(p, q_t) < 0.1$ and $< 0.01$ nats.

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

All five objectives reduce $\mathrm{JS}(p, q_t)$ from $0.53$ nats to a few thousandths of a nat or less. Direct MMD minimization (which does not track a moving critic) achieves the tightest final fit ($0.0001$ nats), while the hinge loss settles slightly higher ($0.003\text{--}0.007$ nats) than the smooth-link objectives (logistic, least squares, and squared hinge, all $\leq 0.0024$ nats; Exercise [Generator weights and critic lag on the Gaussian mixture](#ex_objectives-plateaus-lag)). Next, [Section 16.3](#sec_gan_relativistic) examines critics that compare real and generated samples in pairs rather than scoring each sample in isolation.

### Summary <a id="summary-2" name="summary-2"></a>

Every single-sample adversarial objective takes a supremum of expected payoffs over a critic class $\mathcal{T}$ ([Eq. 16.2.1](#eq_gan_template)), making it convex in the distribution $q$ even though it remains nonconvex in the generator parameters $\theta$. With an unconstrained critic, symmetric margin classification losses evaluate the $f$-divergence determined by their Bayes-risk gap $\Delta_\ell(p, q)$ ([Table: Classification losses with an unconstrained critic: margin loss…](#tab_gan_loss_divergences)), with optimal critics outputting monotone links of $\lambda = \log(p/q)$, while the Fenchel–Young variational bound ([Eq. 16.2.5](#eq_gan_fgan_bound)) extends this duality to asymmetric $f$-divergences. Replacing nonlinear payoffs with linear expectations over a constrained function class $\mathcal{F}$ instead defines integral probability metrics, notably Maximum Mean Discrepancy over an RKHS unit ball and Wasserstein-1 over 1-Lipschitz functions. When supports separate, $f$-divergences saturate whereas $W_1$ maintains unit slope and $\mathrm{MMD}^2$ provides informative gradients up to the kernel bandwidth; in practice, finite neural critics interpolate smoothly across gaps whenever paired with a non-saturating generator loss.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_objectives-convexity-parameterization" name="ex_objectives-convexity-parameterization"></a>[code] **Convexity in distribution space versus parameter space.** Every objective of the form [Eq. 16.2.1](#eq_gan_template) is convex in $q$, but a parametric generator varies $\theta$ rather than $q$ directly. Use `normal_pdf`, `js_1d`, and `xs`.
    1. Let $p = \mathcal{N}(0, 1)$ and $q_0 = \mathcal{N}(8, 1)$. Verify via second differences that $\mathrm{JS}(p, q_t)$ is convex in $t \in [0, 1]$ along the linear mixture path $q_t = (1 - t)\, q_0 + t\, p$.
    1. Now let $p = 0.7\, \mathcal{N}(-4, 1) + 0.3\, \mathcal{N}(4, 1)$ and $q_\theta = \mathcal{N}(\theta, 1)$. Plot $\mathrm{JS}(p, q_\theta)$ for $\theta \in [-6, 6]$ and identify its local minima and maxima.
    1. Why do these nonconvex features in $\theta$ not contradict convexity in $q$?

1. <a id="ex_objectives-variational-bound-eqref-eq" name="ex_objectives-variational-bound-eqref-eq"></a>**Jensen–Shannon convex conjugate.** Twice the Jensen–Shannon divergence corresponds to the divergence function $f(u) = u \log u - (u + 1) \log \frac{u + 1}{2}$.
    1. Derive its convex conjugate $f^*(t) = -\log(2 - e^t)$ with domain $t < \log 2$.
    1. Show that under the reparameterization $T(x) = \log(2 \sigma(D(x)))$, the optimal critic $T^\star = f'(\rho)$ corresponds to $D^\star = \lambda$, and the variational bound [Eq. 16.2.5](#eq_gan_fgan_bound) becomes $2 \log 2 + V(D)$, where $V(D)$ is the classic log-loss GAN objective of [Section 16.1](#sec_basic_gan).

1. <a id="ex_objectives-plateaus-lag" name="ex_objectives-plateaus-lag"></a>[code] **Generator weights and critic lag on the Gaussian mixture.** ● Use `train_toy` and the five objectives of [Comparing Five Objectives on a 2D Gaussian Mixture](#subsec_gan_objectives_testbed).
    1. Pair the logistic critic loss with the linear generator loss $-D(x')$ (weight $w = 1$) and compare it with the non-saturating loss $-\log \sigma(D(x'))$ across three seeds by the first step at which $\mathrm{JS}(p, q_t) < 0.1$ nats. Explain the difference using their per-sample weights.
    1. Test whether the slightly higher final $\mathrm{JS}$ of the hinge loss is due to critic lag or minibatch noise by running two controls over three seeds: (i) 5 critic updates per generator update, and (ii) $4\times$ larger critic batch size.

1. <a id="ex_objectives-estimation-and-dimension" name="ex_objectives-estimation-and-dimension"></a>[code] **Sample complexity and dimension.** ● Let $p = \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_x})$ and $q = \mathcal{N}(\boldsymbol{\mu}, \mathbf{I}_{d_x})$ with $\|\boldsymbol{\mu}\| = 1$, so $W_1(p, q) = 1$ in every dimension $d_x$.
    1. Estimate $W_1$ from two samples of size $n$ via optimal linear assignment (`scipy.optimize.linear_sum_assignment`) for $d_x \in \{1, 2, 10, 50\}$ and $n \in \{100, 400, 1600\}$, and plot the relative error against $n$ on log–log axes. Compare with the unbiased $\mathrm{MMD}^2$ estimator using an RBF kernel of bandwidth $s = \sqrt{d_x}$.
    1. Measure the empirical $W_1$ distance between two independent samples of size $n = 256$ drawn from the *same* distribution $p$ in dimension $d_x = 50$.
    1. Evaluate the forward-KL variational bound [Eq. 16.2.5](#eq_gan_fgan_bound) for `critics['forward KL']` by quadrature on `grid_2d` and compare it with the true $D_{\textrm{KL}}(p \,\|\, q) \approx 0.16$ nats and with minibatch estimates of size 512. Why can a finite minibatch from $q$ overestimate the bound when $T(x')$ overshoots $1 + \lambda(x')$ in regions where $q(x')$ is small?

1. <a id="ex_objectives-divergences-a-loss-can-reach" name="ex_objectives-divergences-a-loss-can-reach"></a>**Symmetric $f$-divergences from classification losses.** ●● Every margin classification loss [Eq. 16.2.2](#eq_gan_margin) has a symmetric Bayes risk $L(\eta) = L(1 - \eta)$ and thus evaluates a symmetric $f$-divergence. Conversely (Nguyen et al. (2009), Corollary 3), let $f$ be convex on $(0, \infty)$ with $f(1) = 0$, $f(u) = u f(1/u)$, and $f(0) = \lim_{u \to 0} f(u) < \infty$, and define

   $$
   L(\eta) = 2 f(0) - 2 (1 - \eta)\, f\!\left( \frac{\eta}{1 - \eta} \right), \qquad 0 < \eta < 1.
   $$

    1. Show that $L(\eta)$ is concave, symmetric about $\tfrac12$, vanishes as $\eta \to 0$ or $1$, and has Bayes-risk gap $\Delta_\ell(p, q) = D_f(p \,\|\, q)$.
    1. For differentiable $L$ and $\hat\eta = \sigma(t)$, define the real-sample loss $-\ell(t) = L(\hat\eta) + (1 - \hat\eta) L'(\hat\eta)$. Show that $-\ell(-t) = L(\hat\eta) - \hat\eta L'(\hat\eta)$, that the conditional risk is minimized at $\hat\eta = \eta$ with value $L(\eta)$, and that $-\ell(t) \geq 0$.
    1. Verify that applying this construction to the Jensen–Shannon divergence recovers the logistic loss.

[Discussions](https://d2l.discourse.group/t/36809)

## Relativistic Objectives <a id="sec_gan_relativistic" name="sec_gan_relativistic"></a>

A standard classifier critic scores each sample against a fixed zero threshold ($D(x') > 0$). In many settings, however, pairwise comparisons are more natural than absolute scores—much like Bradley–Terry preference models ([Section 15.3](21_chapter_deep-reinforcement-learning.md#sec_regularized)), which turn the score difference between two candidates into a win probability. Jolicoeur-Martineau (2019) introduced *relativistic* GAN critics that take a real sample $x \sim p$ and a generated sample $x' \sim q$ and predict which one is real from their score difference $D(x) - D(x')$.

Because the R3GAN recipe that we build in [Section 16.4](#sec_gan_convergence) and use in the rest of the chapter relies on this pairwise objective, we analyze three questions here:

1. Does the optimal pairwise ranking critic still recover the log density ratio $\lambda(x) = \log(p(x)/q(x))$?
2. What divergence does the pairwise objective measure at its optimum, and how does it compare to $\mathrm{JS}(p, q)$?
3. Under what conditions does pairwise ranking eliminate mode-dropping local minima?

<a id="relativistic-relativistic-objectives" name="relativistic-relativistic-objectives"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="relativistic-relativistic-objectives-1" name="relativistic-relativistic-objectives-1"></a>

```python
import itertools
```

### Scoring Pairs <a id="scoring-pairs" name="scoring-pairs"></a>

#### The Bradley–Terry Pairing Critic <a id="the-bradleyterry-pairing-critic" name="the-bradleyterry-pairing-critic"></a>

Given an independent pair $(x, x')$ with $x \sim p$ and $x' \sim q$, the *relativistic pairing* objective (RpGAN, Jolicoeur-Martineau (2019); Jolicoeur-Martineau (2020)) models the probability that $x$ is more realistic than $x'$ via the Bradley–Terry likelihood $\sigma(D(x) - D(x'))$ (Bradley & Terry, 1952):

$$
\Phi(D) \;=\; \mathbb{E}_{x \sim p,\; x' \sim q}\big[\log \sigma\big(D(x) - D(x')\big)\big].
$$

<p align="right">(16.3.1)</p>

<a id="eq_gan_rp" name="eq_gan_rp"></a>

The critic maximizes $\Phi(D)$ (minimizes $-\Phi(D)$). On a minibatch, `rpgan_loss_D` averages $-\log \sigma(D(x_i) - D(x'_i)) = \operatorname{softplus}(D(x'_i) - D(x_i))$ over aligned pairs $(x_i, x'_i)$, while `rpgan_loss_G` implements the non-saturating generator loss by swapping the arguments:

<a id="relativistic-the-bradley-terry-critic" name="relativistic-the-bradley-terry-critic"></a>

```python
#@save
def rpgan_loss_D(critic, real, fake):
    """Relativistic pairing critic loss -E[log sigma(D(x) - D(x'))]."""
    return F.softplus(critic(fake) - critic(real)).mean()

#@save
def rpgan_loss_G(critic, real, fake):
    """Non-saturating pairing loss for the generator."""
    return F.softplus(critic(real) - critic(fake)).mean()
```

#### Shift Invariance and the Optimal Critic <a id="subsec_gan_rp_optimal_critic" name="subsec_gan_rp_optimal_critic"></a>

Unlike a single-sample classifier whose zero threshold is fixed by the log loss, a pairwise ranking objective depends only on differences $D(x) - D(x')$ ([Figure: Single-sample thresholding (left) versus pairwise difference scoring…](#fig_gan_pairing)). Adding any constant $b$ to $D$ leaves $\Phi(D + b) = \Phi(D)$ unchanged. Consequently, the sign of an individual score $D(x')$ is arbitrary; the natural accuracy metric is instead the pairwise ranking accuracy $P(D(x) > D(x'))$.

![Single-sample thresholding (left) versus pairwise difference scoring (right). Shifting all critic scores by a constant $b$ alters single-sample classification against zero, but leaves pairwise differences $D(x) - D(x')$ invariant.](img/mdl-gan-pairing.svg)

<a id="fig_gan_pairing" name="fig_gan_pairing"></a>

In the single-sample log-loss objective, maximizing $V(D)$ decoupled pointwise across $x$. In [Eq. 16.3.1](#eq_gan_rp), all points are coupled through the differences $D(x) - D(x')$, but concavity still yields a closed-form optimum.

**Proposition.** *$\Phi(D)$ is concave in $D$, and when $p$ and $q$ share the same support, it is maximized by $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, uniquely up to an additive constant.*

**Proof.** Because $D \mapsto D(x) - D(x')$ is linear and $\log \sigma$ is strictly concave, $\Phi(D)$ is concave in $D$ and strictly concave in the score differences. Taking the functional derivative of $\Phi(D)$ with respect to $D(t)$ (where $t$ appears both as the real sample $x$ and as the generated sample $x'$) and using $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$ gives:

$$
\begin{aligned}
\frac{\delta \Phi}{\delta D(t)}
&= p(t)\, \mathbb{E}_{x' \sim q}\big[\sigma(D(x') - D(t))\big] \\
&\quad - q(t)\, \mathbb{E}_{x \sim p}\big[\sigma(D(t) - D(x))\big].
\end{aligned}
$$

<p align="right">(16.3.2)</p>

<a id="eq_gan_rp_stationarity" name="eq_gan_rp_stationarity"></a>

Evaluating at $D = \lambda = \log \rho$ (where $\rho = p/q$) gives $\sigma(\lambda(x') - \lambda(t)) = \rho(x')/(\rho(x') + \rho(t))$. Using $q\rho = p$, both terms in [Eq. 16.3.2](#eq_gan_rp_stationarity) equal $p(t) \int \frac{p(x)}{\rho(x) + \rho(t)}\,dx$, so $\frac{\delta \Phi}{\delta D(t)} = 0$ everywhere. By strict concavity of $\log \sigma$ in the score differences, $D^\star = \lambda + c$ is the unique maximizer up to a constant shift $c$. $\blacksquare$

### The Pairing Divergence <a id="the-pairing-divergence" name="the-pairing-divergence"></a>

#### A Two-State Example <a id="a-two-state-example" name="a-two-state-example"></a>

To see how the optimal value of $\Phi(D)$ relates to the Jensen–Shannon divergence, consider a two-state space $\{0, 1\}$ with $p = (0.8, 0.2)$ and $q = (0.2, 0.8)$. An ordered pair $(a_1, a_2)$ drawn with the real sample first follows the product distribution $P(a_1, a_2) = p(a_1)q(a_2)$, whereas a pair with the real sample second follows $Q(a_1, a_2) = q(a_1)p(a_2)$:

| pair $(a_1, a_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ | $(1, 0)$ |
|:--|:--|:--|:--|:--|
| $P = p \otimes q$ (real first) | 0.16 | 0.16 | 0.64 | 0.04 |
| $Q = q \otimes p$ (real second) | 0.16 | 0.16 | 0.04 | 0.64 |

Tied pairs $(0, 0)$ and $(1, 1)$ carry no information about which element is real, while mixed pairs $(0, 1)$ and $(1, 0)$ identify the real element with posterior probability $0.64/(0.64 + 0.04) = 16/17 \approx 0.94$ (compared to $0.80$ from observing a single sample). At the optimal score difference $d = D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$, the gain over random guessing ($\Phi(0) = -\log 2$) is $\sup_D \Phi(D) + \log 2 = 0.68\big(\log 2 - H_b(\tfrac{1}{17})\big) \approx 0.319$ nats—which is $1.66\times$ larger than $\mathrm{JS}(p, q) = \log 2 - H_b(0.8) \approx 0.193$ nats, and exactly equal to $\mathrm{JS}(P, Q)$ between the two pair distributions $P$ and $Q$:

<a id="relativistic-two-atoms-by-hand" name="relativistic-two-atoms-by-hand"></a>

```python
def entropy(v):
    v = v[v > 0]                       # the convention 0 log 0 = 0
    return -(v * np.log(v)).sum()

def js(a, b):
    return entropy((a + b) / 2) - (entropy(a) + entropy(b)) / 2

p, q = np.array([0.8, 0.2]), np.array([0.2, 0.8])
P, Q = np.outer(p, q), np.outer(q, p)  # P[i, j]: real sample at i, generated at j
lam = np.log(p / q)                    # the optimal critic: lam[0] - lam[1] = log 16
U = lam[:, None] - lam[None, :]        # U[i, j] = D(i) - D(j)
phi = (P * -np.logaddexp(0, -U)).sum() # Phi = E_P[log sigma(D(a_1) - D(a_2))]
print(f'JS(p, q) = {js(p, q):.3f}   JS(P, Q) = {js(P.ravel(), Q.ravel()):.3f}   '
      f'sup Phi + log 2 = {phi + np.log(2):.3f}')
```

#### Lifting to Product Measures <a id="lifting-to-product-measures" name="lifting-to-product-measures"></a>

We can prove this equivalence in general by viewing the ordered pair $(a_1, a_2) \in \mathcal{X} \times \mathcal{X}$ as a single observation drawn either from $P = p \otimes q$ (real first) or from $Q = q \otimes p$ (real second), and considering the standard log-loss objective of [Section 16.1](#sec_basic_gan) on $\mathcal{X} \times \mathcal{X}$ with a pair critic $\mathcal{D}(a_1, a_2)$:

$$
\begin{aligned}
V_{P,Q}(\mathcal{D})
&= \mathbb{E}_{(a_1, a_2) \sim P}\big[\log \sigma(\mathcal{D}(a_1, a_2))\big] \\
&\quad + \mathbb{E}_{(a_1, a_2) \sim Q}\big[\log \sigma(-\mathcal{D}(a_1, a_2))\big].
\end{aligned}
$$

**Lemma (Lifting to Product Space).** *Let $P = p \otimes q$ and $Q = q \otimes p$. Then:*

1. *The log density ratio on the product space separates additively: $\log \frac{dP}{dQ}(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$.*
2. *Every antisymmetric difference critic $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ satisfies $V_{P,Q}(\mathcal{D}) = 2\,\Phi(D)$.*
3. *Restricting $\mathcal{D}$ to difference critics $D(a_1) - D(a_2)$ does not reduce the supremum: $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = \sup_{D} V_{P,Q}\big(D(a_1) - D(a_2)\big)$.*

**Proof.** (1) follows immediately from $\frac{dP}{dQ}(a_1, a_2) = \frac{p(a_1)q(a_2)}{q(a_1)p(a_2)} = \frac{\rho(a_1)}{\rho(a_2)}$. For (2), under $Q$ we have $(a_1, a_2) \sim q \otimes p$ and $-\mathcal{D}(a_1, a_2) = D(a_2) - D(a_1)$, so both expectations in $V_{P,Q}(\mathcal{D})$ equal $\Phi(D)$. For (3), the unconstrained maximizer of $V_{P,Q}(\mathcal{D})$ is $\mathcal{D}^\star(a_1, a_2) = \log \frac{dP}{dQ}(a_1, a_2)$, which by (1) already has the difference form $\lambda(a_1) - \lambda(a_2)$. $\blacksquare$

(Note that Property 3 relies specifically on the logarithmic link of the logistic payoff; for other payoffs such as least squares, the optimal pair critic is a nonlinear function of $\lambda(a_1) - \lambda(a_2)$ that is not additively separable; see Exercise [Separability of the pair critic](#ex_relativistic-separability-choice-loss-replace).)

**Theorem.** *The calibrated pairing divergence $d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2$ satisfies*

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q)
&= \mathrm{JS}\big(p \otimes q,\; q \otimes p\big) \\
&= H\Big(\tfrac{1}{2}\big(p \otimes q + q \otimes p\big)\Big) - H(p) - H(q).
\end{aligned}
$$

<p align="right">(16.3.3)</p>

<a id="eq_gan_rp_value" name="eq_gan_rp_value"></a>

**Proof.** Combining Parts 2 and 3 of the Lifting Lemma with the Jensen–Shannon minimax identity $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$ ([Section 16.1](#sec_basic_gan)) gives $2\sup_D \Phi(D) = \sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$, proving the first equality. Applying the entropy-gap identity $\mathrm{JS}(P, Q) = H(\tfrac{1}{2}(P + Q)) - \tfrac{1}{2}(H(P) + H(Q))$ ([Section 16.1](#sec_basic_gan)) and using $H(p \otimes q) = H(q \otimes p) = H(p) + H(q)$ yields the second equality. $\blacksquare$

Substituting $D^\star = \lambda$ directly into [Eq. 16.3.1](#eq_gan_rp) also yields the explicit expectation form:

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q)
&= \log 2 - \mathbb{E}_{x \sim p,\; x' \sim q}\Big[\log\Big(1 + \frac{q(x)\, p(x')}{p(x)\, q(x')}\Big)\Big],
\end{aligned}
$$

<p align="right">(16.3.4)</p>

<a id="eq_gan_rp_explicit" name="eq_gan_rp_explicit"></a>

and the mutual-information identity $\mathrm{JS}(P, Q) = I((a_1, a_2); y)$ ([Section 16.1](#sec_basic_gan)) on the pair space shows that for a randomly ordered pair $(a_1, a_2)$ with ordering label $y \in \{0, 1\}$,

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q) &= I\big((a_1, a_2);\, y\big) = \log 2 - H\big(y \mid a_1, a_2\big).
\end{aligned}
$$

<p align="right">(16.3.5)</p>

<a id="eq_gan_rp_mi" name="eq_gan_rp_mi"></a>

#### Information Bounds <a id="subsec_gan_rp_bounds" name="subsec_gan_rp_bounds"></a>

Using [Eq. 16.3.5](#eq_gan_rp_mi), we can relate $d_{\mathrm{Rp}}(p, q)$ directly to $\mathrm{JS}(p, q)$. Each marginal element $a_k$ of the randomly ordered pair has distribution $m = (p+q)/2$ and carries $I(a_k; y) = \mathrm{JS}(p, q)$ nats about the ordering label $y$, while $a_1$ and $a_2$ are conditionally independent given $y$ ($H(a_2 \mid a_1, y) = H(a_2 \mid y)$). By the chain rule of mutual information:

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q) &= I(a_1; y) + I(a_2; y \mid a_1) \\
&= I(a_1; y) + I(a_2; y) - I(a_1; a_2) \\
&= 2\, \mathrm{JS}(p, q) - I(a_1; a_2).
\end{aligned}
$$

Because $I(a_2; y \mid a_1) \geq 0$, $I(a_1; a_2) \geq 0$, and $d_{\mathrm{Rp}}(p, q) \leq \log 2$, we obtain the tight sandwich bounds:

$$
\begin{aligned}
\mathrm{JS}(p, q) &\leq d_{\mathrm{Rp}}(p, q) \leq \min\big(2\,\mathrm{JS}(p, q),\, \log 2\big).
\end{aligned}
$$

Near equilibrium ($q \to p$), $I(a_1; a_2)$ is fourth-order in $p - q$ while $\mathrm{JS}(p, q)$ is second-order, so $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$ (Exercise [Gap between $d_{\mathrm{Rp}}$ and $2\,\mathrm{JS}(p, q)$](#ex_relativistic-gap-twice-js)). When $p$ and $q$ have disjoint supports, both $\mathrm{JS}(p, q)$ and $d_{\mathrm{Rp}}(p, q)$ saturate at $\log 2$.

### Ranking and Mode Coverage <a id="ranking-and-mode-coverage" name="ranking-and-mode-coverage"></a>

#### The Relativistic Rank Weight <a id="the-relativistic-rank-weight" name="the-relativistic-rank-weight"></a>

Differentiating $\Phi(D)$ with respect to the generator parameters $\theta$ through $x' = G(z)$ yields:

$$
\begin{aligned}
\nabla_\theta \Phi &= -\,\mathbb{E}_{z}\big[w_{\textrm{Rp}}(G(z))\, \nabla_\theta D(G(z))\big], \\
w_{\textrm{Rp}}(x') &= \mathbb{E}_{x \sim p}\big[\sigma\big(D(x') - D(x)\big)\big].
\end{aligned}
$$

<p align="right">(16.3.6)</p>

<a id="eq_gan_rp_weights" name="eq_gan_rp_weights"></a>

In the saturating zero-sum formulation (minimizing $\Phi$), each generated sample is pushed along $\nabla_\theta D(G(z))$ with weight $w_{\textrm{Rp}}(x')$—the softened probability that $x'$ outranks a randomly drawn real sample $x \sim p$. In the non-saturating formulation (`rpgan_loss_G`, minimizing $-\mathbb{E}[\log \sigma(D(x') - D(x))]$), the weight becomes $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x) - D(x'))]$. Unlike the single-sample weights $\sigma(\pm D(x'))$, which compare $D(x')$ only against zero, the relativistic weight compares $D(x')$ against the distribution of real scores $D(x)$ and is invariant to constant shifts of $D$.

#### Fixed-Pairing versus All-Pairs Landscapes <a id="subsec_gan_rp_landscapes" name="subsec_gan_rp_landscapes"></a>

Does pairwise ranking eliminate mode-dropping local minima? Sun et al. (2020) analyzed the discrete setting of $n$ distinct real points $x_1, \ldots, x_n$ and $n$ freely movable generated points $x'_1, \ldots, x'_n$ evaluated at the exact best-response critic $D$:

$$
\begin{aligned}
\mathcal{E}_{\mathrm{GAN}} &= \sup_D \tfrac{1}{2n} \textstyle\sum_{i} \big[\log \sigma(D(x_i)) + \log \sigma(-D(x'_i))\big],\\
\mathcal{E}_{\mathrm{diag}} &= \sup_D \tfrac{1}{n} \textstyle\sum_{i} \log \sigma\big(D(x_i) - D(x'_i)\big),\\
\mathcal{E}_{\mathrm{all}} &= \sup_D \tfrac{1}{n^2} \textstyle\sum_{i, j} \log \sigma\big(D(x_i) - D(x'_j)\big).
\end{aligned}
$$

<p align="right">(16.3.7)</p>

<a id="eq_gan_rp_landscape" name="eq_gan_rp_landscape"></a>

Here $\mathcal{E}_{\mathrm{GAN}}$ is the classic single-sample objective, $\mathcal{E}_{\mathrm{diag}}$ is the *fixed-pairing* objective (where real point $x_i$ is permanently paired with generated point $x'_i$), and $\mathcal{E}_{\mathrm{all}}$ averages over all $n^2$ real–generated pairs. A configuration where all $x'_i$ land on real points but at least two coincide (leaving some real point uncovered) is called a *collision*. Sun et al. (2020) proved that every collision ($n^n - n!$ of them) is a strict local minimum of $\mathcal{E}_{\mathrm{GAN}}$, whereas $\mathcal{E}_{\mathrm{diag}}$ has a non-increasing escape path from every collision to the global minimum $-\log 2$.

We can verify this directly for $n = 2$ and $n = 3$. With empirical distributions $\hat p$ and $\hat q$, $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat p, \hat q) - \log 2$ and $\mathcal{E}_{\mathrm{all}} = \mathrm{JS}(\hat p \otimes \hat q, \hat q \otimes \hat p) - \log 2$, while $\mathcal{E}_{\mathrm{diag}}$ equals $-\log 2$ times the fraction of directed edges $i \to \text{gen}[i]$ that lie on a cycle (Exercise [Fixed coupling versus random re-pairing](#ex_relativistic-random-repairing)).

<a id="relativistic-paired-landscapes-1" name="relativistic-paired-landscapes-1"></a>

```python
def on_cycle(i, gen):
    """Does the arrow from real point i to its partner's position close a cycle?"""
    j = gen[i]
    for _ in range(len(gen)):
        if j == i:
            return True
        if j not in range(len(gen)):  # a position that holds no data point
            return False
        j = gen[j]                    # follow the arrow of the real point at j
    return False

def losses(gen):
    """Best-response classical, all-pairs and paired losses of a configuration."""
    n = len(gen)
    support = sorted(set(range(n)) | set(gen))
    p_hat = np.isin(support, range(n)) / n
    q_hat = np.array([gen.count(s) for s in support]) / n
    P, Q = np.outer(p_hat, q_hat).ravel(), np.outer(q_hat, p_hat).ravel()
    paired = -np.log(2) * np.mean([on_cycle(i, gen) for i in range(n)])
    return np.array([js(p_hat, q_hat) - np.log(2), js(P, Q) - np.log(2), paired])

print('gen         classical, all pairs, paired: nats, multiples of log 2')
for gen in ([0, 0], [0, 0.1]):   # both on x_1; then x'_2 steps off it
    value = losses(gen)
    print(f'{str(gen):12s}{np.round(value, 3)}  {np.round(value / np.log(2), 2)}')
```

Moving $x'_2$ from $0$ to $0.1$ raises the classical and all-pairs losses
(confirming that the collision `[0, 0]` is a strict local minimum for both)
while leaving the fixed-pairing loss unchanged at $-\frac{1}{2}\log 2$. To
check all $n^n$ configurations systematically, `count_bad_minima(n)` tests
every assignment against local perturbations from `small_moves(gen)`:

<a id="relativistic-paired-landscapes-2" name="relativistic-paired-landscapes-2"></a>

```python
def small_moves(gen):
    """Each generated point stays or steps to one of n fresh positions next to it."""
    n = len(gen)
    for steps in itertools.product(range(n + 1), repeat=n):
        if any(steps):
            yield [g + k / 10 if k else g for g, k in zip(gen, steps)]

def count_bad_minima(n):
    """Suboptimal strict local minima among the assignments, per loss."""
    best, count = losses(list(range(n))), np.zeros(3, dtype=int)
    for gen in itertools.product(range(n), repeat=n):
        value = losses(list(gen))
        rises = np.all([losses(m) > value + 1e-9 for m in small_moves(list(gen))],
                       axis=0)
        count += rises & (value > best + 1e-9)
    return count
```

Running `count_bad_minima` for $n \in \{2, 3\}$ compares the number of
suboptimal strict local minima under each objective against the theoretical
collision count $n^n - n!$:

<a id="relativistic-paired-landscapes-3" name="relativistic-paired-landscapes-3"></a>

```python
for n in (2, 3):
    c = count_bad_minima(n)
    print(f'n = {n}: classical {c[0]}, all pairs {c[1]}, paired {c[2]};  '
          f'n^n - n! = {n**n - math.factorial(n)}')
```

Crucially, the enumeration shows that while the fixed-coupling loss $\mathcal{E}_{\mathrm{diag}}$ has zero collision minima, the all-pairs loss $\mathcal{E}_{\mathrm{all}}$ has all $n^n - n!$ collision minima—just like $\mathcal{E}_{\mathrm{GAN}}$. Because standard minibatch training resamples independent real and generated minibatches at every step, its expected objective over random pairings is $\mathcal{E}_{\mathrm{all}}$, not $\mathcal{E}_{\mathrm{diag}}$ (Exercise [Fixed coupling versus random re-pairing](#ex_relativistic-random-repairing)). Thus, the landscape theorem of Sun et al. (2020) applies only to a fixed one-to-one coupling, and any mode-coverage benefit of minibatch RpGAN must be tested empirically ([Section 16.4](#sec_gan_convergence)).

#### Saturating versus Non-Saturating Pairing in Training <a id="subsec_gan_rp_trained" name="subsec_gan_rp_trained"></a>

Both the saturating generator loss ($\Phi$) and the non-saturating generator loss (`rpgan_loss_G`) share the global minimum $q = p$. When $p$ and $q$ already overlap, as on the 3-mode Gaussian mixture benchmark of [Comparing Five Objectives on a 2D Gaussian Mixture](#subsec_gan_objectives_testbed), both variants converge to within a few thousandths of a nat:

<a id="relativistic-pairing-on-the-mixture-testbed" name="relativistic-pairing-on-the-mixture-testbed"></a>

```python
scores = lambda s: s   # train_toy passes scores, so the critic is the identity
arms = {'non-saturating': (lambda r, f: d2l.rpgan_loss_D(scores, r, f),
                           lambda r, f: d2l.rpgan_loss_G(scores, r, f)),
        'saturating': (lambda r, f: d2l.rpgan_loss_D(scores, r, f),
                       lambda r, f: -d2l.rpgan_loss_D(scores, r, f))}

def first_step_below(trace, level=0.01, every=200):
    below = np.flatnonzero(trace < level)
    return f'{every * below[0]:5d}' if len(below) else ' none'

print('pairing critic; generator loss, runs 0, 1, 2')
for name, (critic_loss, gen_loss) in arms.items():
    traces = [d2l.train_toy(critic_loss, gen_loss, seed) for seed in range(3)]
    medians = ' '.join(f'{np.median(t[-2000 // 200:]):.4f}' for t in traces)
    firsts = ' '.join(first_step_below(t) for t in traces)
    print(f'{name:15s} median JS {medians}   first JS < 0.01 {firsts}')
```

Both arms fit, to a few thousandths of a nat or less. The non-saturating runs cross 0.01 nats between steps 2,200 and 2,600, as the logistic loss of [Section 16.2](#sec_gan_objectives) did, so pairing loses nothing in fit, and the saturating ones, whose weight is not small near the data, cross first, at step 1,800 in every run.

However, when the generator starts far from the data ($\theta_0 = 6$ in `d2l.train_shift` from [Trained Critics from a Separated Start](#subsec_gan_objectives_separated_start)), every generated sample is ranked far below every real sample ($D(x') \ll D(x)$), driving the saturating rank weight $w_{\textrm{Rp}}(x')$ to zero:

<a id="relativistic-pairing-on-the-separated-start" name="relativistic-pairing-on-the-separated-start"></a>

```python
steps = (0, 100, 300, 1000, 1500)
print(f'{"":20s}|gradient|   theta at steps {steps}   first |theta| < 0.5')
for name, (critic_loss, gen_loss) in arms.items():
    for seed in range(3):
        thetas, grads, _ = d2l.train_shift(critic_loss, gen_loss, seed)
        hit = np.flatnonzero(np.abs(thetas) < 0.5)
        print(f'{name:15s} {seed}   {np.median(np.abs(grads[:100])):8.3f}   '
              + ''.join(f'{thetas[t]:7.2f}' for t in steps) + '   '
              + (f'{hit[0]:5d}' if len(hit) else 'not reached'))
```

From $\theta_0 = 6$, the saturating pairing generator has a median gradient below $5 \times 10^{-4}$ and remains stuck at $\theta \approx 6.00$ after 1,500 steps, whereas the non-saturating pairing generator (`rpgan_loss_G`) receives gradients of $\sim 3$ and reaches $|\theta| < 0.5$ around step 330 across all seeds. We therefore use the non-saturating pairing loss throughout the rest of the chapter.

### Summary <a id="summary-3" name="summary-3"></a>

The relativistic pairing objective (RpGAN) maximizes the Bradley–Terry log-likelihood $\Phi(D) = \mathbb{E}_{x \sim p, x' \sim q}[\log \sigma(D(x) - D(x'))]$ of ranking a real sample above a generated sample, recovering the log density ratio $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ up to an additive constant. Lifting $(a_1, a_2)$ to the product space $\mathcal{X} \times \mathcal{X}$ shows that the calibrated optimal value $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ equals $\mathrm{JS}(p \otimes q, q \otimes p) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$, which satisfies $\mathrm{JS}(p, q) \leq d_{\mathrm{Rp}}(p, q) \leq \min(2\,\mathrm{JS}(p, q), \log 2)$. Although a permanent one-to-one coupling $\mathcal{E}_{\mathrm{diag}}$ eliminates discrete mode-dropping collision minima at the best-response critic, independent minibatch resampling averages back to the all-pairs objective $\mathcal{E}_{\mathrm{all}}$ and retains those minima. Finally, when generated samples lie far from the data, the saturating rank weight $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ vanishes, whereas the non-saturating weight $1 - w_{\textrm{Rp}}(x')$ stays near $1$ and preserves the generator gradient.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_relativistic-zero-sum-weights" name="ex_relativistic-zero-sum-weights"></a>[code] **Saturating and non-saturating rank weights.** Consider a 5-state discrete space with data distribution $p = (0.35, 0.25, 0.20, 0.12, 0.08)$ and generator distribution $q = (0.02, 0.05, 0.13, 0.30, 0.50)$.
    1. Using `js` from the two-state cell, compute $\mathrm{JS}(p, q)$ and $d_{\mathrm{Rp}}(p, q)$, verifying that $\mathrm{JS}(P, Q)$ on the 25 pair states matches $\sup_D \Phi(D) + \log 2$ at $D = \lambda$ ($\approx 0.234$ and $0.377$).
    1. Evaluate the saturating weight $w_{\mathrm{Rp}}$ ([Eq. 16.3.6](#eq_gan_rp_weights)) and non-saturating weight $1 - w_{\mathrm{Rp}}$ at each state under $D = \lambda$, and compare their $q$-expectations.
    1. At $D = \lambda$, show that $\mathbb{E}_{x' \sim q}[w_{\mathrm{Rp}}(x')] = \iint \frac{P Q}{P + Q}\, da_1\, da_2 \leq \tfrac12$, with equality if and only if $q = p$, and that it vanishes as the supports of $p$ and $q$ separate.
    1. Run `d2l.train_shift` with the pairing critic and both generator losses from initial offsets `theta0` $\in \{1, 2, 3, 4\}$ (three seeds each) to find the separation at which the saturating generator stalls.

1. <a id="ex_relativistic-gap-twice-js" name="ex_relativistic-gap-twice-js"></a>**Gap between $d_{\mathrm{Rp}}$ and $2\,\mathrm{JS}(p, q)$.** ● Consider the randomly ordered pair $(a_1, a_2)$ and its ordering label $y$ from [Eq. 16.3.5](#eq_gan_rp_mi).
    1. Show that $a_1$ and $a_2$ are conditionally independent given $y$ and that $I(a_k; y) = \mathrm{JS}(p, q)$ for $k \in \{1, 2\}$.
    1. When $p$ and $q$ have disjoint supports, compute $I(a_1; a_2)$ directly from the pair mixture $\tfrac12(P + Q)$ and verify that $I(a_1; a_2) = \mathrm{JS}(p, q) = \log 2$.
    1. For a local perturbation $q = p\,(1 + \epsilon v)$ with $\mathbb{E}_p[v] = 0$, show that $\mathrm{JS}(p, q) = \Theta(\epsilon^2)$ whereas $I(a_1; a_2) = \Theta(\epsilon^4)$, so $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) \to 2$ as $\epsilon \to 0$.
    1. Verify $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ numerically on the 5-state distribution of Exercise [Saturating and non-saturating rank weights](#ex_relativistic-zero-sum-weights).

1. <a id="ex_relativistic-two-gaussians" name="ex_relativistic-two-gaussians"></a>**Two Gaussians.** Let $p = \mathcal{N}(0, I_d)$ and $q = \mathcal{N}(\mu, I_d)$ on $\mathbb{R}^d$.
    1. Show that $\lambda(x)$ is affine in $x$ and that $u = \lambda(x') - \lambda(x)$ in [Eq. 16.3.4](#eq_gan_rp_explicit) is Gaussian; find its mean and variance.
    1. Express $\mathrm{JS}(p, q)$ in the same form and find the scaling constant $c$ for which $\mathrm{JS}\big(p, \mathcal{N}(c\mu, I_d)\big) = d_{\mathrm{Rp}}(p, q)$ for all $\mu$.
    1. Evaluate $d_{\mathrm{Rp}}(p, q)$ and $\mathrm{JS}(p, q)$ by 1D quadrature for $\|\mu\| \in \{0.1, 1, 2, 4\}$ and compare their ratio against the local and large-separation limits.

1. <a id="ex_relativistic-separability-choice-loss-replace" name="ex_relativistic-separability-choice-loss-replace"></a>**Separability of the pair critic.** ● Replace $\log \sigma$ in [Eq. 16.3.1](#eq_gan_rp) with a general concave payoff $\ell$, giving $\Phi_\ell(D) = \mathbb{E}_{x \sim p, x' \sim q}[\ell(D(x) - D(x'))]$.
    1. For the least-squares payoff $\ell(t) = -(1 - t)^2$, show that the unconstrained optimal pair critic on $\mathcal{X} \times \mathcal{X}$ is $2\eta - 1 = \tanh\big(\tfrac{\lambda(a_1) - \lambda(a_2)}{2}\big)$ with $\eta = P/(P + Q)$, which is not additively separable as $D(a_1) - D(a_2)$.
    1. On the 5-state example of Exercise [Saturating and non-saturating rank weights](#ex_relativistic-zero-sum-weights), compute the gap between the unconstrained pair optimum and $\sup_{D \in \mathbb{R}^5} 2\,\Phi_\ell(D)$.
    1. Under the logistic payoff with unbalanced ordering prior $\alpha \neq \tfrac12$, derive the Bayes-optimal pair critic and show how the difference class $D(a_1) - D(a_2)$ must be augmented to attain it.

1. <a id="ex_relativistic-random-repairing" name="ex_relativistic-random-repairing"></a>[code] **Fixed coupling versus random re-pairing.** ●●
    1. Prove the cycle rule used in `losses` for $\mathcal{E}_{\mathrm{diag}}$: on any directed acyclic edge, the critic can make $D(x_i) - D(x'_i) \to +\infty$ so its loss vanishes, whereas around a $k$-cycle the differences sum to zero and concavity of $\log \sigma$ gives a maximum of $-k\log 2$ at equal scores.
    1. Extend `count_bad_minima` to $n = 4$ (256 configurations) and verify the counts for $\mathcal{E}_{\mathrm{GAN}}$, $\mathcal{E}_{\mathrm{all}}$, and $\mathcal{E}_{\mathrm{diag}}$.
    1. Define the permutation-averaged best-response objective $\frac{1}{n!} \sum_\pi \sup_D \frac{1}{n} \sum_i \log \sigma(D(x_i) - D(x'_{\pi(i)}))$ and count its strict suboptimal local minima for $n = 3$. Compare this regime with a critic that adapts slowly across many random-pairing minibatches (which faces $\mathcal{E}_{\mathrm{all}}$).

[Discussions](https://d2l.discourse.group/t/36810)

## Gradient Penalties and Convergence <a id="sec_gan_convergence" name="sec_gan_convergence"></a>

In the Fashion-MNIST experiment of [Section 16.1](#sec_basic_gan), neither the discriminator loss nor the generator loss settled to its theoretical equilibrium value. Does alternating gradient descent converge slowly, or can it orbit an equilibrium indefinitely without reaching it? The population divergence analyses of [Section 16.1](#sec_basic_gan)–[Section 16.3](#sec_gan_relativistic) characterize the minimax objective when the critic is at its exact optimum $D^\star$, but in practice both networks take small simultaneous or alternating gradient steps, with each update shifting the other network's objective.

To analyze the dynamics of gradient training directly, Mescheder et al. (2018) introduced the *Dirac-GAN*—a minimal two-parameter problem consisting of a point-mass data distribution, a point-mass generator, and a linear critic. Even on this two-parameter system, unregularized gradient descent fails to converge, whereas penalizing the squared norm of the critic's input gradient ($R_1$ and $R_2$) makes the equilibrium locally asymptotically stable. Combining these zero-centered gradient penalties with the relativistic pairing objective of [Section 16.3](#sec_gan_relativistic) yields the R3GAN recipe (Huang et al., 2024) used across the remainder of this chapter.

<a id="convergence-gradient-penalties-and-convergence" name="convergence-gradient-penalties-and-convergence"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Dirac-GAN <a id="the-dirac-gan" name="the-dirac-gan"></a>

#### A Two-Parameter Minimax System <a id="a-two-parameter-minimax-system" name="a-two-parameter-minimax-system"></a>

Let the data distribution be a point mass at the origin, $p = \delta_0$, let the generator place a point mass at $\theta \in \mathbb{R}$, $q_\theta = \delta_\theta$ (so $q_\theta = p$ if and only if $\theta = 0$), and let the critic be linear without bias, $D_\psi(x) = \psi x$. Under the symmetric margin objective $V_\ell(D) = \mathbb{E}_{x \sim p}[\ell(D(x))] + \mathbb{E}_{x' \sim q}[\ell(-D(x'))]$ ([Section 16.2](#sec_gan_objectives)), both expectations reduce to single evaluations:

$$
\begin{aligned}
V(\theta, \psi) &= \ell\big(D_\psi(0)\big) + \ell\big({-D_\psi(\theta)}\big) \\
&= \ell(0) + \ell(-\psi\theta).
\end{aligned}
$$

<p align="right">(16.4.1)</p>

<a id="eq_gan_dirac_value" name="eq_gan_dirac_value"></a>

We take the logistic payoff $\ell(t) = \log \sigma(t)$, which satisfies $\ell'(t) = \sigma(-t) > 0$ and $\ell''(t) = -\sigma(t)\sigma(-t) < 0$, with $\ell'(0) = \tfrac12$ and $\ell''(0) = -\tfrac14$.

For any $\theta \neq 0$, the supports of $p$ and $q_\theta$ are disjoint: maximizing $V(\theta, \psi)$ over $\psi$ sends $\psi\theta \to -\infty$, yielding the constant $\sup_\psi V(\theta, \psi) = \ell(0)$ for all $\theta \neq 0$, which provides zero gradient with respect to $\theta$.

#### Undamped Oscillations in Continuous Time <a id="undamped-oscillations-in-continuous-time" name="undamped-oscillations-in-continuous-time"></a>

Instead of solving for $\sup_\psi V(\theta, \psi)$, gradient training updates $\theta$ and $\psi$ incrementally from their current values. The unique stationary point of [Eq. 16.4.1](#eq_gan_dirac_value) is the equilibrium $(\theta, \psi) = (0, 0)$. Under simultaneous continuous-time gradient flow ($\dot\theta = -\partial_\theta V$, $\dot\psi = +\partial_\psi V$),

$$
\begin{aligned}
\dot\theta &= -\partial_\theta V = \psi\, \ell'(-\psi\theta), \\
\dot\psi &= +\partial_\psi V = -\theta\, \ell'(-\psi\theta).
\end{aligned}
$$

<p align="right">(16.4.2)</p>

<a id="eq_gan_dirac_flow" name="eq_gan_dirac_flow"></a>

Because the velocity vector $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)\,(\psi, -\theta)$ is everywhere orthogonal to the state vector $(\theta, \psi)$, the squared distance to the origin is conserved:

$$
\begin{aligned}
\frac{d}{dt}\big(\theta^2 + \psi^2\big)
&= 2\theta\psi\,\ell'(-\psi\theta) - 2\psi\theta\,\ell'(-\psi\theta) = 0 .
\end{aligned}
$$

Every trajectory is a closed circle of constant radius around $(0, 0)$ for any strictly increasing payoff $\ell$: the generator parameter $\theta$ oscillates back and forth across $0$ without ever converging.

Linearizing [Eq. 16.4.2](#eq_gan_dirac_flow) around $(\theta, \psi) = (0, 0)$ ([Linearization at Fixed Points](35_chapter_mdl-dynamics.md#subsec_mdl-ode-linearization)) yields the Jacobian matrix and eigenvalues:

$$
J = \begin{pmatrix} 0 & \ell'(0) \\ -\ell'(0) & 0 \end{pmatrix},
\qquad
\nu_{1,2} = \pm\, i\, \ell'(0).
$$

<p align="right">(16.4.3)</p>

<a id="eq_gan_dirac_eigs" name="eq_gan_dirac_eigs"></a>

Purely imaginary eigenvalues correspond to a linear *center* (the bilinear saddle problem $\min_\theta \max_\psi \theta\psi$, Daskalakis et al. (2018)). Notice that the scalar factor $\ell'(-\psi\theta) = \sigma(D_\psi(\theta)) = w_{\textrm{sat}}$ multiplies both components simultaneously and therefore only rescales angular velocity along the circle.

#### Outward Spirals and Limit Cycles in Discrete Time <a id="outward-spirals-and-limit-cycles-in-discrete-time" name="outward-spirals-and-limit-cycles-in-discrete-time"></a>

In discrete time, simultaneous gradient descent with step size $h > 0$ updates $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$. Because $\mathbf{u}(\theta, \psi) \perp (\theta, \psi)$, the Pythagorean theorem gives:

$$
\begin{aligned}
\big\| (\theta, \psi) + h\, \mathbf{u} \big\|^2
&= \big\| (\theta, \psi) \big\|^2 + h^2 \big\| \mathbf{u} \big\|^2 .
\end{aligned}
$$

Thus, every simultaneous discrete step strictly *increases* the distance from the equilibrium for any $h > 0$, causing the iterates to spiral outward (Exercise [Discrete-time stability of the Dirac-GAN](#ex_convergence-discrete-simultaneous-update-dirac)).

Alternating gradient updates (updating $\psi$ first, then $\theta$ using the updated $\psi$) fare slightly better: near $(0, 0)$, each half-step is an area-preserving linear shear, so the composite Jacobian has determinant $1$. For $h\,\ell'(0) \leq 2$, both eigenvalues lie on the unit circle (Mescheder et al., 2018), so alternating iterates orbit within a bounded band around the origin without converging (Exercise [Alternating updates on the Dirac-GAN](#ex_convergence-alternating-updates)). Neither the non-saturating generator loss (which shares the same linearization $J$ at the origin) nor the relativistic pairing loss ($\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$, which has the identical gradient field) alters these local eigenvalues.

### Zero-Centered Gradient Penalties <a id="zero-centered-gradient-penalties" name="zero-centered-gradient-penalties"></a>

To make the equilibrium $(\theta, \psi) = (0, 0)$ locally asymptotically stable, we must shift the eigenvalues of the Jacobian from the imaginary axis into the open left half-plane $\operatorname{Re}(\nu) < 0$. Because the equilibrium critic must be flat ($\nabla_x D^\star(x) = 0$ when $q = p$), penalizing the squared norm of the critic's input gradient adds damping to the critic without shifting the equilibrium $q = p$.

Mescheder et al. (2018) define the two *zero-centered gradient penalties* $R_1$ (evaluated on real data $x \sim p$) and $R_2$ (evaluated on generated samples $x' \sim q$):

$$
\begin{aligned}
R_1 &= \frac{\gamma}{2}\, \mathbb{E}_{x \sim p}\Big[ \big\| \nabla_x D(x) \big\|^2 \Big], \\
R_2 &= \frac{\gamma}{2}\, \mathbb{E}_{x' \sim q}\Big[ \big\| \nabla_{x'} D(x') \big\|^2 \Big],
\end{aligned}
$$

<p align="right">(16.4.4)</p>

<a id="eq_gan_r1r2" name="eq_gan_r1r2"></a>

with penalty weight $\gamma > 0$. The critic maximizes $V_\ell(D) - R_1 - R_2$, while the generator objective is unchanged. Writing $m = (p + q)/2$, their sum is the expected squared gradient norm under the mixture distribution:

$$
\begin{aligned}
R_1 + R_2 &= \gamma\, \mathbb{E}_{x \sim m}\Big[ \big\| \nabla_x D(x) \big\|^2 \Big],
\qquad m = \frac{p + q}{2}.
\end{aligned}
$$

<p align="right">(16.4.5)</p>

<a id="eq_gan_r1r2_sum" name="eq_gan_r1r2_sum"></a>

#### Damping the Dirac-GAN <a id="damping-the-dirac-gan" name="damping-the-dirac-gan"></a>

For the linear critic $D_\psi(x) = \psi x$, we have $\nabla_x D_\psi(x) = \psi$ everywhere, so $R_1 = R_2 = \tfrac{\gamma}{2}\psi^2$. Subtracting $\tfrac{\gamma}{2}\psi^2$ from the critic objective adds a linear damping term $-\gamma\psi$ to $\dot\psi$ (or $-2\gamma\psi$ if both $R_1$ and $R_2$ are included):

$$
\dot\theta = \psi\,\ell'(-\psi\theta),
\qquad
\dot\psi = -\theta\,\ell'(-\psi\theta) - \gamma\psi .
$$

The Jacobian at $(0, 0)$ and its eigenvalues become:

$$
J_\gamma = \begin{pmatrix} 0 & \ell'(0) \\ -\ell'(0) & -\gamma \end{pmatrix},
\qquad
\nu_{1,2} \;=\; -\frac{\gamma}{2} \pm \sqrt{ \frac{\gamma^2}{4} - \ell'(0)^2 } .
$$

<p align="right">(16.4.6)</p>

<a id="eq_gan_dirac_pen" name="eq_gan_dirac_pen"></a>

For every $\gamma > 0$, both eigenvalues have strictly negative real part ($\operatorname{Re}(\nu_{1,2}) < 0$), so the equilibrium $(0, 0)$ is locally exponentially stable. The characteristic polynomial $\nu^2 + \gamma\nu + \ell'(0)^2 = 0$ is identical to that of a damped harmonic oscillator ([Linearization at Fixed Points](35_chapter_mdl-dynamics.md#subsec_mdl-ode-linearization)) with three regimes:

1. *Underdamped* ($\gamma < 2\ell'(0)$): complex-conjugate eigenvalues with real part $-\gamma/2$; trajectories spiral inward (converging under simultaneous Euler steps when $h < \gamma / \ell'(0)^2$, Exercise [Discrete-time stability of the Dirac-GAN](#ex_convergence-discrete-simultaneous-update-dirac)).
2. *Critically damped* ($\gamma = 2\ell'(0)$, i.e., $\gamma = 1$ for the logistic loss): repeated real eigenvalue $\nu = -\ell'(0)$, yielding the fastest non-oscillatory decay.
3. *Overdamped* ($\gamma > 2\ell'(0)$): two negative real eigenvalues, where the slow mode $\nu \approx -\ell'(0)^2/\gamma$ decays more slowly as $\gamma$ increases.

#### Phase Portraits <a id="phase-portraits" name="phase-portraits"></a>

We verify these four regimes by integrating [Eq. 16.4.2](#eq_gan_dirac_flow) from $(\theta_0, \psi_0) = (1, 1)$ (initial radius $\sqrt{2} \approx 1.41$) using fourth-order Runge–Kutta (`rk4_step`), simultaneous forward Euler (`euler_step`), and alternating gradient updates (`alt_step`).

<a id="convergence-phase-portraits" name="convergence-phase-portraits"></a>

```python
def dirac_field(theta, psi, gamma=0.0):
    """Simultaneous gradient field of the Dirac-GAN with the logistic loss."""
    w = 1.0 / (1.0 + np.exp(-psi * theta))      # l'(-psi theta) = w_sat
    return np.array([psi * w, -theta * w - gamma * psi])

def euler_step(x, h, gamma):                     # one simultaneous step
    return x + h * dirac_field(*x, gamma)

def alt_step(x, h, gamma):                       # critic first, then generator
    theta, psi = x
    psi = psi + h * dirac_field(theta, psi, gamma)[1]
    return np.array([theta + h * dirac_field(theta, psi, gamma)[0], psi])

def rk4_step(x, h, gamma):                       # one RK4 step of the ODE
    k1 = dirac_field(*x, gamma)
    k2 = dirac_field(*(x + h / 2 * k1), gamma)
    k3 = dirac_field(*(x + h / 2 * k2), gamma)
    k4 = dirac_field(*(x + h * k3), gamma)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

def trajectory(step, x0, h, steps, gamma=0.0):
    xs = [np.array(x0)]
    for _ in range(steps):
        xs.append(step(xs[-1], h, gamma))
    return np.stack(xs)
```

All paths start at the red dot, $(\theta, \psi) = (1, 1)$, at distance $\sqrt 2 \approx 1.41$ from the equilibrium at the black cross. The left panel shows the flow. The middle panel shows 300 simultaneous and 2,000 alternating steps of size $h = 0.2$. The right panel shows 300 simultaneous steps of the same size with the penalty, at $\gamma = 0.3$ in the underdamped regime and at the critical $\gamma = 1$.

<a id="convergence-phase-portraits-1" name="convergence-phase-portraits-1"></a>

```python
x0 = np.array([1.0, 1.0])
panels = {'flow': {'RK4': trajectory(rk4_step, x0, 0.05, 800)},
          'steps': {'simultaneous': trajectory(euler_step, x0, 0.2, 300),
                    'alternating': trajectory(alt_step, x0, 0.2, 2000)},
          'penalized': {
              'gamma = 0.3': trajectory(euler_step, x0, 0.2, 300, gamma=0.3),
              'gamma = 1': trajectory(euler_step, x0, 0.2, 300, gamma=1.0)}}
fig, axes = d2l.plt.subplots(1, 3, figsize=(9.5, 3.4))
for ax, (title, paths) in zip(axes, panels.items()):
    for name, P in paths.items():
        r = np.linalg.norm(P, axis=1)            # distance to the equilibrium
        late = r[len(r) // 2:]
        print(f'{title}, {name}: {r[0]:.3g} -> {r[-1]:.3g} in {len(r) - 1} '
              f'steps; second half in [{late.min():.3g}, {late.max():.3g}]')
    lim = 1.25 * max(np.abs(P).max() for P in paths.values())
    d2l.plot([P[:, 0] for P in paths.values()] + [x0[:1], [0.0]],
             [P[:, 1] for P in paths.values()] + [x0[1:], [0.0]],
             r'$\theta$', r'$\psi$', list(paths) if len(paths) > 1 else None,
             xlim=(-lim, lim), ylim=(-lim, lim), axes=ax,
             fmts=('C0-', 'C1-')[:len(paths)] + ('C3o', 'k+'),
             legend_loc='lower right' if title == 'penalized' else None)
    ax.set_title(title)
    ax.set_aspect('equal')
fig.tight_layout()
```

The phase portraits confirm all four predictions: the continuous flow (`RK4`) orbits on the circle of radius $1.41$, simultaneous Euler steps spiral outward to radius $2.87$ after 300 steps, alternating steps orbit inside $[1.34, 1.42]$, and adding the zero-centered penalty drives simultaneous Euler steps directly to the origin ($6.5 \times 10^{-4}$ at underdamped $\gamma = 0.3$, and $7 \times 10^{-12}$ at critically damped $\gamma = 1$).

#### Local Convergence for General Networks and Comparison of Penalties <a id="local-convergence-for-general-networks-and-comparison-of-penalties" name="local-convergence-for-general-networks-and-comparison-of-penalties"></a>

Mescheder et al. (2018) extended this local stability analysis from the two-parameter Dirac-GAN to general neural networks: near an equilibrium where the generator represents the data distribution $p$ and the critic is flat on $\operatorname{supp}(p)$, simultaneous and alternating gradient updates with $R_1$ or $R_2$ (and a strictly concave loss satisfying $\ell'(0) \neq 0, \ell''(0) < 0$) converge exponentially to the equilibrium manifold, provided the critic has sufficient local capacity to detect first-order generator perturbations (Huang et al. (2024) establish an analogous local theorem for the relativistic pairing objective).

This analysis also explains two practical design choices:

- **Zero-centered ($R_1, R_2$) vs. one-centered (WGAN-GP) penalties:** WGAN-GP penalizes $(\|\nabla_x D\| - 1)^2$, forcing the critic to maintain unit slope even when $q = p$. On the Dirac-GAN with linear payoff $\ell(t) = t$, the one-centered penalty prevents convergence to $\theta = 0$. For $\gamma \geq 2$ it parks the generator at $|\theta| = \gamma$, where the Wasserstein gradient balances the penalty; for smaller $\gamma$ the generator overshoots this point and keeps cycling (Exercise [One-centered penalty dynamics on the Dirac-GAN](#ex_convergence-one-centered-dynamics)).
- **Using both $R_1$ and $R_2$ vs. $R_1$ alone:** Near $q = p$, $R_1$ and $R_2$ are equivalent. Far from equilibrium, however, $R_1$ penalizes the critic's slope only at real data points $x \sim p$, leaving its slope at generated points $x' \sim q$ unconstrained (for example, $D_c(x) = -cx^2$ has zero slope at $p = \delta_0$ so $R_1 = 0$, allowing $c \to \infty$ and exploding generator gradients at $x' = 1$; Exercise [Penalizing $R_1$ alone versus $R_1 + R_2$](#ex_convergence-one-sided-penalty)). Adding $R_2$ bounds the critic's gradient at generated samples as well.

### Effect of Gradient Penalties on the Value Function <a id="effect-of-gradient-penalties-on-the-value-function" name="effect-of-gradient-penalties-on-the-value-function"></a>

How do the zero-centered penalties $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D\|^2]$ modify the divergence that the generator minimizes near equilibrium?

#### Local Quadratic Approximation and Gaussian Shift <a id="local-quadratic-approximation-and-gaussian-shift" name="local-quadratic-approximation-and-gaussian-shift"></a>

Near $q = p$, the optimal critic $D$ is small. Expanding $\ell(t) \approx \ell(0) + \ell'(0)t - \tfrac12|\ell''(0)|t^2$ to second order in $D$ inside $V_\ell(D)$ gives:

$$
\begin{aligned}
V_\ell(D) &\approx 2\ell(0) + \ell'(0)\, \langle p - q,\, D \rangle - |\ell''(0)| \int m\, D^2 ,
\end{aligned}
$$

where $\langle p - q, D \rangle = \mathbb{E}_p[D] - \mathbb{E}_q[D]$. Consider two unit-variance Gaussians $p = \mathcal{N}(0, 1)$ and $q = \mathcal{N}(\mu, 1)$ separated by a small shift $\mu$, and a linear critic $D(x) = cx$. To leading order in $\mu$, $\langle p - q, D \rangle = -c\mu$, $\int m\,D^2 \approx c^2$, and the penalty is $\gamma\int m\,\|\nabla_x D\|^2 = \gamma c^2$. Maximizing the concave quadratic $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ over $c$ yields the optimal slope $c^\star = -\frac{\ell'(0)\mu}{2(|\ell''(0)| + \gamma)}$ and value:

$$
\begin{aligned}
\frac{\ell'(0)^2 \mu^2}{4\,(|\ell''(0)| + \gamma)} &= \frac{\mu^2}{4 + 16\gamma} \\
&\text{for the logistic loss, at slope } c^\star = -\frac{\mu}{1 + 4\gamma} .
\end{aligned}
$$

Thus, the penalty shrinks both the critic's slope and the local value by the factor $1 + 4\gamma$. At $\gamma = 0$, we recover $\mu^2/4 \approx 2\,\mathrm{JS}(p, q)$; for large $\gamma$, the value scales as $\mu^2/(16\gamma) = \tfrac{\ell'(0)^2}{4\gamma} W_2(p, q)^2$. Below, we verify this closed-form approximation against the exact penalized optimum computed via Newton's method on a 1D grid.

<a id="convergence-a-gaussian-shift" name="convergence-a-gaussian-shift"></a>

```python
def penalized_value(p, q, gamma, x, newton_steps=30):
    """Value of the logistic game minus gamma E_m[D'^2], on a grid."""
    dx, m = x[1] - x[0], (p + q) / 2
    diff = np.diff(np.eye(len(x)), axis=0) / dx       # D -> D'
    K = 2 * gamma * dx * diff.T @ (((m[1:] + m[:-1]) / 2)[:, None] * diff)
    D = np.zeros_like(x)
    for _ in range(newton_steps):                     # Newton ascent on D
        s = 1 / (1 + np.exp(-D))                      # sigma(D)
        grad = (p * (1 - s) - q * s) * dx - K @ D     # gradient of the value
        neg_hess = np.diag(2 * m * s * (1 - s) * dx) + K  # minus its Hessian
        D = D + np.linalg.solve(neg_hess, grad)
    value = -(p * np.logaddexp(0, -D) + q * np.logaddexp(0, D)).sum() * dx
    return value - D @ K @ D / 2 + 2 * np.log(2)       # minus 2 l(0)

x = np.linspace(-8, 8, 401)
for mu in (0.2, 1, 3):
    p, q = [np.exp(-(x - c) ** 2 / 2) / np.sqrt(2 * np.pi) for c in (0, mu)]
    for gamma in (0, 0.01, 1, 10):
        exact = penalized_value(p, q, gamma, x)
        local = mu ** 2 / (4 + 16 * gamma)
        large = mu ** 2 / (16 * gamma) if gamma else np.inf
        print(f'mu {mu:>3}, gamma {gamma:>4}: exact {exact:.3e}, local '
              f'{local:.3e} ({local / exact:.2f}x), large-gamma {large:.3e} '
              f'({large / exact:.2f}x)')
```

For small shifts ($\mu = 0.2$), the quadratic formula $\mu^2/(4 + 16\gamma)$ matches the exact numerical solution to within 1% across all $\gamma$.

#### Dual Sobolev Norm and Low-Pass Filtering <a id="dual-sobolev-norm-and-low-pass-filtering" name="dual-sobolev-norm-and-low-pass-filtering"></a>

For general distributions $p$ and $q$ near equilibrium, integrating by parts writes the gradient penalty as $\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{L}_m D \rangle$, where $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$ is the $m$-weighted Laplacian. Maximizing the local quadratic approximation over all functions $D$ yields (Exercise [Local quadratic value and low-pass filtering](#ex_convergence-prove-eqref-eq-gan)):

$$
\begin{aligned}
&\sup_{D} \Big\{ \ell'(0)\, \langle p - q,\, D \rangle - |\ell''(0)| \int m\, D^2 - \gamma \int m\, \| \nabla_x D \|^2 \Big\} \\
&\qquad = \frac{\ell'(0)^2}{4}\, \big\langle p - q,\, \big(|\ell''(0)|\, m + \gamma \mathcal{L}_m\big)^{-1} (p - q) \big\rangle .
\end{aligned}
$$

<p align="right">(16.4.7)</p>

<a id="eq_gan_local_value" name="eq_gan_local_value"></a>

As $\gamma \to 0$, this reduces to $\tfrac{\ell'(0)^2}{4|\ell''(0)|} \int (p - q)^2/m \approx 2\,\mathrm{JS}(p, q)$. As $\gamma \to \infty$, it approaches a multiple of the squared *dual Sobolev norm* $\dot H^{-1}(m)$:

$$
\begin{aligned}
&\frac{\ell'(0)^2}{4\gamma}\, \big\| p - q \big\|^2_{\dot H^{-1}(m)}, \\
&\|v\|_{\dot H^{-1}(m)} = \sup\Big\{ \langle v, D\rangle : \int m \|\nabla_x D\|^2 \leq 1 \Big\}.
\end{aligned}
$$

<p align="right">(16.4.8)</p>

<a id="eq_gan_sobolev" name="eq_gan_sobolev"></a>

In regions where $m$ is approximately uniform, $\mathcal{L}_m$ multiplies a Fourier mode of wavenumber $\omega$ by $m\omega^2$, weighting that mode by $(|\ell''(0)| + \gamma\omega^2)^{-1}$ instead of $|\ell''(0)|^{-1}$. Thus, $R_1 + R_2$ acts as a spatial *low-pass filter* on $p - q$ with cutoff length scale $\sqrt{\gamma / |\ell''(0)|}$ ($2\sqrt{\gamma}$ for the logistic loss). Because $\nabla_x D$ has units of inverse length, $\gamma$ has units of squared length and scales with data resolution and norm. Note also that $R_1 + R_2$ penalizes $\nabla_x D$ only on the support of $m = (p+q)/2$; across empty space between disjoint supports, the gradient still relies on the smoothness of the neural network critic (Exercise [Penalized best response on the Dirac-GAN](#ex_convergence-penalized-best-response)).

### The R3GAN Recipe <a id="the-r3gan-recipe" name="the-r3gan-recipe"></a>

R3GAN (Huang et al., 2024) combines the relativistic pairing loss (`d2l.rpgan_loss_D` and `d2l.rpgan_loss_G` from [Section 16.3](#sec_gan_relativistic)) with both zero-centered gradient penalties $R_1$ and $R_2$.

#### Implementation of the Losses and Penalties <a id="implementation-of-the-losses-and-penalties" name="implementation-of-the-losses-and-penalties"></a>

For comparison, we also save `gan_loss_D` and `gan_loss_G` implementing the classic logistic discriminator loss and non-saturating generator loss of [Section 16.1](#sec_basic_gan) with the same `(critic, real, fake)` signature.

<a id="convergence-the-loss-in-code" name="convergence-the-loss-in-code"></a>

```python
#@save
def gan_loss_D(critic, real, fake):
    """Logistic critic loss -E[log sigma(D(x))] - E[log sigma(-D(x'))]: the
    sum of two batch means, 2 log 2 at equilibrium, as update_D."""
    return F.softplus(-critic(real)).mean() + F.softplus(critic(fake)).mean()

#@save
def gan_loss_G(critic, real, fake):
    """Non-saturating generator loss -E[log sigma(D(x'))]; real is unused."""
    return F.softplus(-critic(fake)).mean()
```

The penalty function returns the per-sample squared input gradients on both batches, before the factor $\gamma/2$. It differentiates the *sum* of the critic's scores with respect to the input batch: each score depends only on its own row, so one backward pass gives every sample's input gradient (batch normalization, which mixes rows, would break this). The input gradient stays in the autodiff graph, so the optimizer can differentiate the penalty with respect to the critic's parameters. The samples are held constant. The second differentiation makes a penalized critic step cost roughly two backward passes.

`create_graph=True` keeps the graph of the input gradient for the second differentiation, and `detach` makes the samples constants.

<a id="convergence-the-loss-in-code-2" name="convergence-the-loss-in-code-2"></a>

```python
#@save
def r1_r2_penalty(critic, real, fake):
    """Per-sample squared critic input gradients on real (R1) and fake (R2),
    before the gamma/2 scale."""
    def sq_grad_norm(x):
        x = x.detach().requires_grad_(True)
        grad, = torch.autograd.grad(critic(x).sum(), x, create_graph=True)
        return grad.reshape(x.shape[0], -1).pow(2).sum(dim=1)
    return sq_grad_norm(real), sq_grad_norm(fake)
```

#### The Training Steps <a id="the-training-steps" name="the-training-steps"></a>

A training loop alternates one step of each player. `critic_step` takes one optimizer step on the critic loss plus $\gamma/2$ times both penalties, with the generated batch held fixed, and returns the loss and the batch means of the squared input gradients at real and generated samples ($R_1$ and $R_2$ before the factor $\gamma/2$), so that a loop can log the critic's steepness. `generator_step` then takes one step on the generator loss against the updated critic. The optional labels `y` serve the conditional critic of [Section 16.6](#sec_gan_conditional).

<a id="convergence-the-loss-in-code-1" name="convergence-the-loss-in-code-1"></a>

```python
#@save
def critic_step(net_D, opt_D, loss_D, real, fake, gamma, y=None):
    """One critic step on loss_D + gamma/2 (R1 + R2); return the loss and
    the batch means of R1 and R2."""
    critic = net_D if y is None else lambda x: net_D(x, y)
    fake = fake.detach()  # the generator is held fixed
    r1, r2 = r1_r2_penalty(critic, real, fake)
    loss = loss_D(critic, real, fake)
    opt_D.zero_grad()
    (loss + gamma / 2 * (r1 + r2).mean()).backward()
    opt_D.step()
    return loss.detach(), r1.mean().detach(), r2.mean().detach()

#@save
def generator_step(net_G, opt_G, loss_G, net_D, real, z, y=None):
    """One generator step on loss_G against the critic; return the loss."""
    critic = net_D if y is None else lambda x: net_D(x, y)
    loss = loss_G(critic, real, net_G(z) if y is None else net_G(z, y))
    opt_G.zero_grad()
    loss.backward()
    opt_G.step()
    return loss.detach()
```

#### Mode Coverage on a 25-Gaussian Grid <a id="subsec_gan_25_gaussians" name="subsec_gan_25_gaussians"></a>

To test how $R_1 + R_2$ and pairwise ranking affect mode coverage in neural networks, we train a 3-layer MLP generator (64D latent, two hidden layers of 256 ReLU units) and a 3-layer leaky-ReLU MLP critic on a $5 \times 5$ grid of 2D Gaussians (spacing $2.0$, standard deviation $\sigma = 0.05$). We evaluate 10,000 generated samples by four metrics:

1. *Covered modes*: number of modes receiving at least $1/5$ of an equal share ($1/25$) of on-mode samples.
2. *On-mode fraction*: fraction of samples within $3\sigma = 0.15$ of the nearest mode center ($98.9\%$ for the true distribution).
3. *Mean distance* to the nearest center ($\approx 0.06$ for the true distribution).
4. *Critic steepness* $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$ at generated samples.

<a id="convergence-mode-coverage-on-25-gaussians-1" name="convergence-mode-coverage-on-25-gaussians-1"></a>

```python
def grid_centers(side=5, spacing=2.0):
    coords = (torch.arange(side, dtype=torch.float32) - (side - 1) / 2)
    gx, gy = torch.meshgrid(coords * spacing, coords * spacing, indexing='ij')
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)

def sample_modes(centers, n, width=0.05):
    idx = torch.randint(0, centers.shape[0], (n,), device=centers.device)
    return centers[idx] + width * torch.randn(n, 2, device=centers.device)
```

To score generated point clouds against the grid `centers`, `mode_stats`
assigns each sample to its nearest mode center and returns the count of covered
modes, the fraction of samples within $3\sigma$, and the mean distance to the
nearest center:

<a id="convergence-mode-coverage-on-25-gaussians-5" name="convergence-mode-coverage-on-25-gaussians-5"></a>

```python
def mode_stats(x, centers, width=0.05):
    """Modes covered (each holds a fifth of an even share of the on-mode
    samples), fraction within three widths, mean distance."""
    dist = np.linalg.norm(x[:, None] - centers[None], axis=-1)
    near, idx = dist.min(axis=1), dist.argmin(axis=1)
    on = near <= 3 * width
    counts = np.bincount(idx[on], minlength=len(centers))
    covered = (counts >= on.sum() / len(centers) / 5).sum()
    return covered, on.mean(), near.mean()
```

`train_grid` alternates `critic_step` and `generator_step` for 10,000 steps (batch size 1,024) using Adam with $\beta_1 = 0$ (following R3GAN, since positive first-moment momentum in a rotating vector field can reduce the stability region) and cosine learning-rate decay from $2 \times 10^{-3}$ to $2 \times 10^{-4}$.

<a id="convergence-mode-coverage-on-25-gaussians-3" name="convergence-mode-coverage-on-25-gaussians-3"></a>

```python
def train_grid(centers, loss_D, loss_G, gamma, steps=10000, lr=2e-3,
               batch=1024, latent=64, seed=0, checkpoints=8):
    """Alternate critic and generator steps; at each checkpoint record the
    on-mode fraction of 2,000 samples, and the critic loss and E_q|grad D|^2
    averaged over the steps since the previous checkpoint."""
    torch.manual_seed(seed)
    dev, grid = centers.device, centers.cpu().numpy()
    net_G = d2l.make_mlp([latent, 256, 256, 2], nn.ReLU()).to(dev)
    net_D = d2l.make_mlp([2, 256, 256, 1], nn.LeakyReLU(0.2)).to(dev)
    opt_G, opt_D = [torch.optim.Adam(net.parameters(),  # lr on the device
                                     torch.tensor(lr, device=dev),
                                     betas=(0.0, 0.99),
                                     capturable=dev.type == 'cuda')
                    for net in (net_G, net_D)]
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, lr / 10)
              for opt in (opt_G, opt_D)]
    logs, every = torch.zeros(2, device=dev), steps // checkpoints

    def step():
        real = sample_modes(centers, batch)
        with torch.no_grad():
            fake = net_G(torch.randn(batch, latent, device=dev))
        loss, _, grad_q = critic_step(net_D, opt_D, loss_D, real, fake, gamma)
        logs.add_(torch.stack([loss, grad_q]))  # summed on the device
        z = torch.randn(batch, latent, device=dev)
        generator_step(net_G, opt_G, loss_G, net_D,
                       sample_modes(centers, batch), z)

    step, trace = d2l.cuda_graphed(step, dev), []
    for t in range(1, steps + 1):
        step()
        for sched in scheds:
            sched.step()
        if t % every == 0:                   # checkpoint
            with torch.no_grad():
                x = net_G(torch.randn(2000, latent, device=dev)).cpu().numpy()
            trace.append((mode_stats(x, grid)[1], *(logs / every).tolist()))
            logs.zero_()
    return net_G, trace
```

We run a $2 \times 2$ factorial experiment crossing the two objectives (classic non-saturating `NS` vs. `pairing`) with $\gamma = 0$ (unpenalized) and $\gamma = 1$ ($R_1 + R_2$), over three seeds each, plus an overdamped run at $\gamma = 10$.

<a id="convergence-mode-coverage-on-25-gaussians-4" name="convergence-mode-coverage-on-25-gaussians-4"></a>

```python
centers, latent = grid_centers().to(d2l.try_gpu()), 64
ns, pairing = (gan_loss_D, gan_loss_G), (d2l.rpgan_loss_D, d2l.rpgan_loss_G)
arms = {'NS': (*ns, 0.0, 3), 'NS + R1 + R2': (*ns, 1.0, 3),
        'pairing': (*pairing, 0.0, 3), 'pairing + R1 + R2': (*pairing, 1.0, 3),
        'pairing + R1 + R2, gamma=10': (*pairing, 10.0, 1)}
runs = {name: [] for name in arms}               # per run: samples, trace
for name, (loss_D, loss_G, gamma, n_runs) in arms.items():
    for seed in range(n_runs):
        net_G, trace = train_grid(centers, loss_D, loss_G, gamma,
                                  latent=latent, seed=seed)
        with torch.no_grad():
            z = torch.randn(10000, latent, device=centers.device)
            runs[name].append((net_G(z).cpu().numpy(), trace))
grid = centers.cpu().numpy()
```

We now tabulate `mode_stats` on the 10,000 generated samples from each run
alongside the critic's final squared gradient norm
$\mathbb{E}_q[\|\nabla_x D(x')\|^2]$:

<a id="convergence-mode-coverage-on-25-gaussians-2" name="convergence-mode-coverage-on-25-gaussians-2"></a>

```python
print(f'{"arm":28} run  modes  on-mode  distance  E_q|grad D|^2')
for name, results in runs.items():
    for seed, (x, trace) in enumerate(results):
        modes, on, dist = mode_stats(x, grid)
        print(f'{name:28} {seed:3}  {modes:2}/25  {on:7.2f}  {dist:8.2f}'
              f'  {trace[-1][2]:13.1e}')
```

Plotting 3,000 generated samples from the first run of each of the four main
arms against the 25 mode centers (`grid`) shows the difference in mode coverage
directly:

<a id="convergence-mode-coverage-on-25-gaussians-7" name="convergence-mode-coverage-on-25-gaussians-7"></a>

```python
fig, axes = d2l.plt.subplots(1, 4, figsize=(10, 2.9))
for ax, name in zip(axes, list(runs)[:4]):
    x = runs[name][0][0][:3000]               # run 0; centers drawn last
    d2l.plot([x[:, 0], grid[:, 0]], [x[:, 1], grid[:, 1]],
             fmts=('C1.', 'C0x'), xlim=(-5, 5), ylim=(-5, 5), axes=ax)
    ax.set_title(name)
    ax.set_aspect('equal')
fig.tight_layout()
```

The results isolate the roles of the gradient penalties and the pairing loss:

- **Gradient penalties drive mode coverage:** Without penalties ($\gamma = 0$), critic gradients remain steep ($\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$) and mode coverage is unreliable (dropping to 12–25 modes depending on the seed). With $R_1 + R_2$ at $\gamma = 1$, critic gradients are damped by three orders of magnitude ($\sim 10^{-3}$) and every run covers all 25 modes under both `NS` and `pairing`.
- **Overdamping at large $\gamma$:** Increasing $\gamma$ to $10$ over-flattens the critic ($\sim 10^{-4}$), slowing convergence so that only 20–30% of samples land within $3\sigma$ of a mode after 10,000 steps.

Finally, inspecting the checkpoint traces shows why a calm critic loss curve must be interpreted with care:

<a id="convergence-mode-coverage-on-25-gaussians-6" name="convergence-mode-coverage-on-25-gaussians-6"></a>

```python
traces = {name: np.array(results[0][1]) for name, results in runs.items()}
for col, stat in enumerate(['on-mode fraction', 'critic loss']):
    print(f'{stat} of run 0 at every 1,250 steps')
    for name, trace in traces.items():         # trace: (checkpoint, stat)
        print(f'  {name:28}', ' '.join(f'{v:4.2f}' for v in trace[:, col]))
```

In the penalized runs, the critic loss sits near its equilibrium value ($2\log 2 \approx 1.39$ for `NS`, $\log 2 \approx 0.69$ for `pairing`) from the very first checkpoint, even when only 1–3% of generated samples lie on a mode, because the gradient penalty keeps $D(x)$ small everywhere. An equilibrium critic loss indicates a flat critic, not necessarily a converged generator.

### Summary <a id="summary-4" name="summary-4"></a>

On the two-parameter Dirac-GAN ($p = \delta_0, q_\theta = \delta_\theta, D_\psi(x) = \psi x$), continuous-time gradient flow orbits on circles of constant radius, simultaneous discrete steps spiral outward, and alternating discrete steps remain trapped in a bounded band. Subtracting the zero-centered gradient penalties $R_1 = \frac{\gamma}{2}\mathbb{E}_p[\|\nabla_x D(x)\|^2]$ and $R_2 = \frac{\gamma}{2}\mathbb{E}_q[\|\nabla_{x'} D(x')\|^2]$ shifts the Jacobian eigenvalues into the open left half-plane ($\operatorname{Re}(\nu_{1,2}) < 0$) for every $\gamma > 0$, rendering the equilibrium locally exponentially stable. Near equilibrium, $R_1 + R_2$ acts as a spatial low-pass filter on $p - q$ with cutoff length scale $2\sqrt{\gamma}$ under the logistic loss, interpolating between $2\,\mathrm{JS}(p, q)$ at large scales and the squared dual Sobolev norm $\|p - q\|_{\dot H^{-1}(m)}^2$ at fine scales. Empirically, on the 25-Gaussian grid, $R_1 + R_2$ at $\gamma = 1$ damps critic steepness by three orders of magnitude and yields full mode coverage under both classic logistic and relativistic pairing objectives.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_convergence-discrete-simultaneous-update-dirac" name="ex_convergence-discrete-simultaneous-update-dirac"></a>[code] **Discrete-time stability of the Dirac-GAN.** Simultaneous gradient descent with step size $h$ maps $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$.
    1. Show that at $\gamma = 0$, the Jacobian of the discrete update at $(0, 0)$ has eigenvalues $1 \pm i\,h\,\ell'(0)$, which have modulus $\sqrt{1 + h^2\ell'(0)^2} > 1$ for every $h > 0$.
    1. For $\gamma > 0$, the eigenvalues are $1 + h\nu_{1,2}$ with $\nu_{1,2}$ from [Eq. 16.4.6](#eq_gan_dirac_pen). Show that in the underdamped regime $\gamma < 2\ell'(0)$, the discrete update is locally stable ($|1 + h\nu_{1,2}| < 1$) if and only if $h < \gamma / \ell'(0)^2$.
    1. Verify this threshold at $\gamma = 0.3$ ($\ell'(0) = \tfrac12$, threshold $h = 1.2$) by running `trajectory(euler_step, (0.1, 0.1), h, 3000, gamma=0.3)` at $h = 1.1$ and $h = 1.3$.

1. <a id="ex_convergence-penalized-best-response" name="ex_convergence-penalized-best-response"></a>**Penalized best response on the Dirac-GAN.** Consider $V_\gamma(\theta) = \sup_\psi \{V(\theta, \psi) - \gamma\psi^2\}$ on the Dirac-GAN with $\ell = \log \sigma$.
    1. Show that for small $\theta$, the maximizing slope is $\psi^\star \approx -\ell'(0)\theta / (2\gamma)$ and $V_\gamma(\theta) = 2\ell(0) + \frac{\ell'(0)^2}{4\gamma}\theta^2 + O(\theta^4)$, matching [Eq. 16.4.8](#eq_gan_sobolev) with $W_2(\delta_0, \delta_\theta) = |\theta|$.
    1. Now let $D$ range over all differentiable functions penalized by $\gamma\int m\,\|\nabla_x D\|^2$. Show that for point masses $p = \delta_0$ and $q_\theta = \delta_\theta$ ($\theta \neq 0$), $\sup_D \{V_\ell(D) - R_1 - R_2\} = 2\sup_t \ell(t)$ is independent of $\theta$. Why does a finite neural network critic still provide a nonzero gradient across the gap?

1. <a id="ex_convergence-one-sided-penalty" name="ex_convergence-one-sided-penalty"></a>**Penalizing $R_1$ alone versus $R_1 + R_2$.** Let $p = \delta_0$, $q = \delta_1$, $\ell = \log \sigma$, and consider the quadratic critics $D_c(x) = -cx^2$ ($c \geq 0$).
    1. Evaluate $R_1$ and $R_2$ for $D_c$, and show that $V_\ell(D_c) - R_1$ is strictly increasing in $c$, so it has no finite maximizer.
    1. Show that under the non-saturating generator loss $-\log \sigma(D_c(x'))$, the generator gradient magnitude at $x' = 1$ grows unboundedly with $c$, whereas subtracting $R_1 + R_2$ yields a finite maximizer $c^\star < 1/(8\gamma)$.

1. <a id="ex_convergence-alternating-updates" name="ex_convergence-alternating-updates"></a>[code] **Alternating updates on the Dirac-GAN.** ● Alternating updates apply $\psi_{k+1} = \psi_k + h\,u_\psi(\theta_k, \psi_k)$ followed by $\theta_{k+1} = \theta_k + h\,u_\theta(\theta_k, \psi_{k+1})$.
    1. Linearize the combined update at $(0, 0)$ for $\gamma = 0$ and show that its Jacobian has determinant $1$, with eigenvalues on the unit circle if and only if $h\,\ell'(0) \leq 2$.
    1. Run `trajectory(alt_step, (0.1, 0.1), h, 10**5)` at $\gamma = 0$ for $h \in \{0.2, 1, 3, 5\}$, record the minimum and maximum radius over the final $10^4$ steps, and compare with $\gamma = 0.3$ at $h = 0.2$.

1. <a id="ex_convergence-prove-eqref-eq-gan" name="ex_convergence-prove-eqref-eq-gan"></a>[code] **Local quadratic value and low-pass filtering.** ● Write $\mathcal{A} = |\ell''(0)|\,m + \gamma\mathcal{L}_m$ with $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$.
    1. Using integration by parts, show that

       $$|\ell''(0)|\int m\,D^2 + \gamma\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{A}D \rangle$$

       and derive [Eq. 16.4.7](#eq_gan_local_value) by maximizing along rays $t D_0$ and applying Cauchy–Schwarz.
    1. Let $p = \mathcal{N}(0, 1)$ and $q(x) = p(x)(1 + 0.1\sin(\omega x))$. Using `penalized_value`, compute the ratio of the penalized value at $\gamma \in \{0.01, 0.1, 1\}$ to the unpenalized value at $\gamma = 0$ for $\omega \in \{0.5, 2, 8\}$, and compare against the uniform-$m$ Fourier attenuation factor $(1 + 4\gamma\omega^2)^{-1}$.

1. <a id="ex_convergence-one-centered-dynamics" name="ex_convergence-one-centered-dynamics"></a>[code] **One-centered penalty dynamics on the Dirac-GAN.** ● Consider the WGAN linear payoff $\ell(t) = t$ ($\ell'(0) = 1$) with the one-centered penalty $\frac{\gamma}{2}(|\psi| - 1)^2$ subtracted from the critic objective.
    1. Show that the simultaneous gradient field never vanishes for $\psi \neq 0$, and find the generator positions $\theta$ where its one-sided limits as $\psi \to 0^\pm$ vanish.
    1. Modify `dirac_field` to use the one-centered penalty and run `trajectory` from $(1, 1)$ with $h = 0.01$ for 40,000 steps at $\gamma = 1$ and $\gamma = 3$, verifying that at $\gamma = 3$ the generator stalls at $\theta = 3$.

[Discussions](https://d2l.discourse.group/t/36811)

## Adversarial Image Generation <a id="sec_dcgan" name="sec_dcgan"></a>

The multilayer perceptron in [Section 16.1](#sec_basic_gan) generated recognizable $28 \times 28$ Fashion-MNIST silhouettes, but its textures were grainy because fully connected layers ignore spatial locality. Generating a $64 \times 64$ RGB image requires producing $12{,}288$ pixel values from a 100-dimensional latent vector. Two questions arise:

1. What convolutional architectures train stably for adversarial image generation?
2. How can we evaluate and compare image generators quantitatively when no likelihood is available?

Convolutional generators and discriminators first scaled GANs to natural images with the Deep Convolutional GAN (DCGAN) of Radford et al. (2015). While diffusion models ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)) have since become the primary method for general-purpose image synthesis, convolutional discriminators and feature-space evaluation metrics remain central to modern image tokenizers and one-step distilled generators ([Section 16.7](#sec_gan_beyond)).

In this section, we train on a dataset of 40,597 $64 \times 64$ Pokémon sprites. We first implement the classic 2015 DCGAN architecture, and then construct a minimalist normalization-free convolutional backbone inspired by R3GAN (Huang et al., 2024). By training this normalization-free backbone under three objectives (unpenalized classic logistic loss, classic logistic loss with $R_1 + R_2$ penalties, and relativistic pairing loss with $R_1 + R_2$ penalties), we test whether zero-centered gradient penalties ([Section 16.4](#sec_gan_convergence)) replace batch normalization and other architectural heuristics. We then implement the standard feature-space evaluation metrics, namely Fréchet Distance (FID), Kernel Inception Distance (KID), and $k$-NN precision and recall, and examine latent space interpolation and discriminator overfitting.

<a id="dcgan-adversarial-image-generation" name="dcgan-adversarial-image-generation"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="dcgan-adversarial-image-generation-1" name="dcgan-adversarial-image-generation-1"></a>

```python
import torchvision
```

### The DCGAN Architecture <a id="the-dcgan-architecture" name="the-dcgan-architecture"></a>

DCGAN (Radford et al., 2015) retains the classic non-saturating logistic objective of [Section 16.1](#sec_basic_gan) and stabilizes convolutional training through a set of architectural conventions:

- Spatial upsampling in the generator uses *transposed convolutions* (fractional-strided convolutions), while downsampling in the discriminator uses strided convolutions instead of pooling layers.
- *Batch normalization* is applied after every convolution except the generator output layer and the discriminator input layer.
- The generator uses ReLU hidden activations and a $\tanh$ output activation (matching pixel values in $[-1, 1]$), whereas the discriminator uses leaky ReLU ($\text{slope} = 0.2$) throughout to prevent zero-gradient dead zones.
- Weights are initialized from $\mathcal{N}(0, 0.02^2)$, and Adam uses reduced momentum $\beta_1 = 0.5$.

#### The Pokémon Sprite Dataset <a id="the-pokemon-sprite-dataset" name="the-pokemon-sprite-dataset"></a>

Our dataset consists of 40,597 RGB sprites of 721 Pokémon species from [pokemondb.net](https://pokemondb.net/sprites), resized to $64 \times 64$ and scaled to $[-1, 1]$. Because the entire dataset fits in memory, `load_pokemon` decodes it into a single tensor.

<a id="dcgan-the-pokemon-sprites-1" name="dcgan-the-pokemon-sprites-1"></a>

```python
#@save
d2l.DATA_HUB['pokemon'] = (d2l.DATA_URL + 'pokemon.zip',
                           'c065c0e2593b8b161a2d7873e42418bf6a21106c')

#@save
def load_pokemon(resolution=64):
    """All Pokemon sprites as one (n, 3, h, w) tensor in [-1, 1]."""
    import warnings
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((resolution, resolution)),
        torchvision.transforms.PILToTensor()])
    dataset = torchvision.datasets.ImageFolder(
        d2l.download_extract('pokemon'), transform=transform)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=512, num_workers=d2l.get_dataloader_workers())
    with warnings.catch_warnings():  # palette sprites with transparency
        warnings.filterwarnings('ignore', message='Palette images')
        return torch.cat([X for X, _ in loader]).float() / 127.5 - 1

images = load_pokemon()
images.shape
```

A fixed permutation sets aside one tenth of the images, which are never used for training. They are the real sample against which generated images are scored, and they show whether the critic scores its training images higher than unseen ones. The split is by image, not by species, so variants of one species can fall on both sides, and a generator that copies a training sprite may land close to a held-out variant of it.

<a id="dcgan-the-pokemon-sprites-2" name="dcgan-the-pokemon-sprites-2"></a>

```python
device = d2l.try_gpu()
perm = np.random.default_rng(12345).permutation(len(images))
n_holdout = len(images) // 10
train_imgs = images[perm[n_holdout:]].to(device)
holdout_imgs = images[perm[:n_holdout]].to(device)
print(f'{len(train_imgs)} training and {len(holdout_imgs)} held-out images')
d2l.show_images(train_imgs[:20].cpu().permute(0, 2, 3, 1) / 2 + 0.5,
                num_rows=4, num_cols=5);
```

#### Transposed Convolutions and Batch Normalization <a id="transposed-convolutions-and-batch-normalization" name="transposed-convolutions-and-batch-normalization"></a>

To upsample a $1 \times 1$ feature map with 100 channels into a $64 \times 64$ image, DCGAN uses *transposed convolutions* ([Transposed Convolution](28_chapter_computer-vision.md#sec_transposed_conv)). A transposed convolution with kernel size $k$, stride $s$, and padding $p$ maps an $n \times n$ spatial grid to an output of side

$$s(n - 1) + k - 2p.$$

With $k = 4, s = 2, p = 1$, each layer doubles the spatial resolution ($n \to 2n$); for the initial layer ($k = 4, s = 1, p = 0$), a $1 \times 1$ input expands to $4 \times 4$. Conversely, a strided convolution with $k = 4, s = 2, p = 1$ halves the spatial resolution.

As shown in [Figure: The DCGAN architecture (Radford et al., 2015) (at base channel width…](#fig_gan_dcgan), the DCGAN generator chains five transposed convolutions across resolutions $1 \to 4 \to 8 \to 16 \to 32 \to 64$, halving the channel width at each stage before outputting 3 RGB channels. The discriminator mirrors this hierarchy with strided convolutions down to a single $1 \times 1$ logit.

![The DCGAN architecture (Radford et al., 2015) (at base channel width 512 and $4 \times 4$ kernels). The generator maps a 100D latent vector through transposed convolutions to a $64 \times 64$ RGB image; the critic reverses the hierarchy with strided convolutions. Batch normalization is used in every block except the generator output layer and critic input block.](img/mdl-gan-dcgan.svg)

<a id="fig_gan_dcgan" name="fig_gan_dcgan"></a>

<a id="dcgan-generator-1" name="dcgan-generator-1"></a>

```python
def G_block(c_in, c_out, stride=2, padding=1):
    """Transposed convolution (kernel 4), batch norm, ReLU."""
    return nn.Sequential(
        nn.ConvTranspose2d(c_in, c_out, 4, stride, padding, bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU())

def D_block(c_in, c_out, norm=True):
    """Strided convolution (kernel 4), batch norm, leaky ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 4, 2, 1, bias=False),
        nn.BatchNorm2d(c_out) if norm else nn.Identity(), nn.LeakyReLU(0.2))
```

Stacking four `G_block` stages with a final transposed convolution and `tanh`
forms `net_G`, while four `D_block` stages (omitting batch normalization in the
first block) and a $4 \times 4$ convolution form `net_D`; a forward pass on two
100-dimensional latent vectors verifies their output shapes:

<a id="dcgan-generator-3" name="dcgan-generator-3"></a>

```python
torch.manual_seed(0)
net_G = nn.Sequential(                                   # (100,)
    nn.Unflatten(1, (100, 1, 1)),                        # (100, 1, 1)
    G_block(100, 512, stride=1, padding=0),              # (512, 4, 4)
    G_block(512, 256), G_block(256, 128), G_block(128, 64),  # (64, 32, 32)
    nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False), nn.Tanh()).to(device)
net_D = nn.Sequential(                                   # (3, 64, 64)
    D_block(3, 64, norm=False),                          # (64, 32, 32)
    D_block(64, 128), D_block(128, 256), D_block(256, 512),  # (512, 4, 4)
    nn.Conv2d(512, 1, 4, bias=False)).to(device)         # (1, 1, 1)
X = net_G(torch.zeros(2, 100, device=device))
print(X.shape, net_D(X).shape)
```

#### Training with the Classic Loss <a id="training-with-the-classic-loss" name="training-with-the-classic-loss"></a>

The loop `d2l.train_gan` of [Section 16.1](#sec_basic_gan), which alternates a logistic-regression step of the critic with a non-saturating step of the generator, applies to images unchanged. We use the DCGAN settings with a larger minibatch, 256 images instead of the paper's 128: learning rate $2 \cdot 10^{-4}$, $\beta_1 = 0.5$, and convolution kernels drawn from $\mathcal{N}(0, 0.02^2)$. Batch-normalization scales start from $\mathcal{N}(1, 0.02^2)$ and offsets at zero, as in the authors' released code.

<a id="dcgan-training-with-the-classic-loss-1" name="dcgan-training-with-the-classic-loss-1"></a>

```python
def dcgan_init(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0, 0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1, 0.02)
        nn.init.zeros_(module.bias)

for net in (net_D, net_G):
    net.apply(dcgan_init)
dataset = torch.utils.data.TensorDataset(train_imgs)
# Sample whole minibatches of indices, so that the GPU tensor is indexed
# once per minibatch rather than once per image
sampler = torch.utils.data.BatchSampler(
    torch.utils.data.RandomSampler(dataset), 256, drop_last=True)
data_iter = torch.utils.data.DataLoader(dataset, sampler=sampler,
                                        batch_size=None)
```

We sample from an average of the generator's recent weights rather than from its last ones. `EMA` keeps an exponential moving average of the parameters, updated after every step as

$$\bar\theta \leftarrow \beta\, \bar\theta + (1 - \beta)\, \theta, \qquad \beta = 2^{-1/n_{1/2}},$$

so that the weight of a past step halves every $n_{1/2}$ steps, the *half-life*. The iterates of the game rotate around the equilibrium ([Section 16.4](#sec_gan_convergence)), so their average sits closer to it than they do. Batch-normalization statistics are not parameters, and the average copies them from the live network. The copies belong to the live weights, not to the averaged ones, so after training we re-estimate them.

<a id="dcgan-training-with-the-classic-loss-4" name="dcgan-training-with-the-classic-loss-4"></a>

```python
#@save
class EMA:
    """Exponential moving average of a model's parameters, given as a
    half-life in steps. Buffers such as batch-norm statistics are copied;
    the average is kept in evaluation mode."""
    def __init__(self, model, half_life):
        import copy  # the d2l library preamble does not import it
        self.model = copy.deepcopy(model).requires_grad_(False).eval()
        self.decay = 0.5 ** (1 / half_life)

    def update(self, model):
        with torch.no_grad():
            for avg, p in zip(self.model.parameters(), model.parameters()):
                avg.lerp_(p, 1 - self.decay)
            for avg, b in zip(self.model.buffers(), model.buffers()):
                avg.copy_(b)
```

The later runs of this section average over 32,000 images, a half-life of 500 steps at batch size 64. At batch size 256 the same 32,000 images take 125 steps, under a twentieth of this run's 2,840 steps (20 epochs of 142).

The printed critic loss is the sum of the two batch means of [Section 16.1](#sec_basic_gan), which equals $2 \log 2 \approx 1.39$ at the equilibrium; the generator's loss would equal $\log 2 \approx 0.69$ there.

<a id="dcgan-training-with-the-classic-loss-2" name="dcgan-training-with-the-classic-loss-2"></a>

```python
ema = EMA(net_G, half_life=125)  # 32,000 images, as in the later runs
history = d2l.train_gan(net_D, net_G, data_iter, num_epochs=20,
                        latent_dim=100, lr_D=0.0002, lr_G=0.0002, seed=1,
                        ema=ema)
loss_D, loss_G = history[-1]
print(f'last epoch: loss_D {loss_D:.3f}, loss_G {loss_G:.3f}')
```

The next cell re-estimates the batch-normalization statistics of the average by running the averaged generator in training mode on 100 fresh batches of latent codes. The running averages forget at rate 0.1 per batch, so the copied values keep a weight of $0.9^{100} \approx 3 \cdot 10^{-5}$, which is to say none.

<a id="dcgan-training-with-the-classic-loss-5" name="dcgan-training-with-the-classic-loss-5"></a>

```python
ema.model.train()  # batch-norm statistics for the averaged weights
with torch.no_grad():  # 100 batches; running averages forget at rate 0.1
    for _ in range(100):
        ema.model(torch.randn(256, 100, device=device))
ema.model.eval();
```

We sample in evaluation mode, so that each image depends only on its own latent code.

<a id="dcgan-training-with-the-classic-loss-3" name="dcgan-training-with-the-classic-loss-3"></a>

```python
with torch.no_grad():
    fake = ema.model(torch.randn(20, 100, device=device))
d2l.show_images(fake.cpu().permute(0, 2, 3, 1) / 2 + 0.5,
                num_rows=4, num_cols=5);
```

The generated sprites show diverse silhouettes and color palettes on white backgrounds, though with somewhat blotchy textures. Notice that the discriminator loss ($\sim 0.25\text{--}0.45$) remains well below $2\log 2 \approx 1.39$ without causing mode collapse.

### A Normalization-Free Backbone <a id="subsec_gan_r3gan_principles" name="subsec_gan_r3gan_principles"></a>

Over the years following DCGAN, large-scale image GANs accumulated numerous architectural stabilizers (StyleGAN2 (Karras et al., 2020) combined ten distinct techniques). R3GAN (Huang et al., 2024) demonstrated that once the objective is regularized with $R_1 + R_2$ gradient penalties and the relativistic pairing loss, those ad-hoc architectural devices can be removed. In particular, omitting batch normalization from the discriminator is essential when using $R_1$ and $R_2$, because batch normalization couples samples across a minibatch and invalidates per-sample input-gradient computation.

#### Architecture and Fan-In Initialization <a id="architecture-and-fan-in-initialization" name="architecture-and-fan-in-initialization"></a>

We build a minimalist convolutional backbone ([Figure: The normalization-free convolutional backbone](#fig_gan_backbone)) without normalization layers or output $\tanh$:

- The generator concatenates a learned $4 \times 4 \times 128$ constant tensor with a linear projection of $z$ ($4 \times 4 \times 100$, plus optional extra channels used for class conditioning in [Section 16.6](#sec_gan_conditional)) and upsamples four times ($4 \to 8 \to 16 \to 32 \to 64$) via bilinear interpolation followed by a $3 \times 3$ convolution and leaky ReLU ($\text{slope} = 0.2$). Bilinear upsampling followed by a $3 \times 3$ convolution avoids the checkerboard artifacts caused by uneven transposed-convolution overlap ([Figure: Overlap counts of a transposed convolution with stride 2](#fig_gan_transposed_overlap)) (Odena et al., 2016).
- The critic mirrors this structure with $3 \times 3$ convolutions, leaky ReLU, and bilinear downsampling down to a $4 \times 4$ feature map $\phi(x)$ followed by a linear head.
- To preserve activation variance across layers without batch normalization, all weights use He fan-in initialization (He et al., 2015) scaled for leaky ReLU of slope $0.2$: variance $2 / ((1 + 0.2^2)\,n_{\mathrm{in}})$.

![The normalization-free convolutional backbone. The generator combines a learned $4 \times 4 \times 128$ constant with a projected latent vector, then applies four stages of bilinear upsampling, $3 \times 3$ convolution, and leaky ReLU. The critic mirrors this hierarchy with bilinear downsampling to a linear head.](img/mdl-gan-backbone.svg)

<a id="fig_gan_backbone" name="fig_gan_backbone"></a>

![Overlap counts of a transposed convolution with stride 2. Each input pixel stamps one copy of the kernel onto the output, and each number counts the stamps that cover that output pixel, away from the borders. Two neighboring stamps are outlined. With a $3 \times 3$ kernel (left) the counts alternate between 4, 2 and 1, so even constant weights paint a checkerboard. With a $4 \times 4$ kernel (right), whose size is a multiple of the stride, every pixel is covered four times.](img/mdl-gan-transposed-overlap.svg)

<a id="fig_gan_transposed_overlap" name="fig_gan_transposed_overlap"></a>

<a id="dcgan-a-modern-minimal-backbone-1" name="dcgan-a-modern-minimal-backbone-1"></a>

```python
#@save
def fan_in_init(module):
    """Fan-in normal weights with the leaky-ReLU gain, zero offsets."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, a=0.2)
        nn.init.zeros_(module.bias)

#@save
class Generator(nn.Module):
    """Learned 4x4 constant + projected latent (+ extra 4x4 input maps),
    bilinearly upsampled to resolution x resolution; no normalization."""
    def __init__(self, latent_dim, resolution, base_ch, *, extra_ch=0,
                 const_ch=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.const = nn.Parameter(torch.randn(1, const_ch, 4, 4))
        self.z_proj = nn.Linear(latent_dim, 16 * latent_dim)
        self.mix = nn.Conv2d(const_ch + latent_dim + extra_ch, base_ch, 3,
                             padding=1)
        num_stages = int(np.log2(resolution / 4))       # 64: four doublings
        chans = [base_ch // 2 ** i for i in range(num_stages + 1)]
        self.stages = nn.ModuleList(
            [nn.Conv2d(c_in, c_out, 3, padding=1)
             for c_in, c_out in zip(chans[:-1], chans[1:])])
        self.to_rgb = nn.Conv2d(chans[-1], 3, 3, padding=1)
        self.act = nn.LeakyReLU(0.2)
        self.apply(fan_in_init)

    def forward(self, z, extra=None):
        zc = self.z_proj(z).reshape(-1, self.latent_dim, 4, 4)
        const = self.const.expand(z.shape[0], -1, -1, -1)
        maps = [const, zc] + ([] if extra is None else [extra])
        x = self.act(self.mix(torch.cat(maps, dim=1)))
        for conv in self.stages:                     # 4 -> 8 -> ... -> 64
            x = F.interpolate(x, scale_factor=2, mode='bilinear')
            x = self.act(conv(x))
        return self.to_rgb(x)                        # no tanh: raw output
```

The critic mirrors the generator. Four stages of convolution, leaky ReLU, and bilinear downsampling take a $64 \times 64$ image to $4 \times 4$, and a mixing convolution and a linear head return one score.

<a id="dcgan-a-modern-minimal-backbone-2" name="dcgan-a-modern-minimal-backbone-2"></a>

```python
#@save
class Discriminator(nn.Module):
    """Critic that mirrors the generator: conv + leaky ReLU + bilinear
    downsampling to a 4x4 feature map phi(x), then a linear head on the
    flattened map."""
    def __init__(self, resolution, base_ch):
        super().__init__()
        num_stages = int(np.log2(resolution / 4))
        chans = [3] + [base_ch * 2 ** i for i in range(num_stages)]
        self.stages = nn.ModuleList(
            [nn.Conv2d(c_in, c_out, 3, padding=1)
             for c_in, c_out in zip(chans[:-1], chans[1:])])
        self.mix = nn.Conv2d(chans[-1], 2 * chans[-1], 3, padding=1)
        self.head = nn.Linear(2 * chans[-1] * 4 * 4, 1)
        self.act = nn.LeakyReLU(0.2)
        self.apply(fan_in_init)

    def phi(self, x):
        for conv in self.stages:                     # 64 -> 32 -> ... -> 4
            x = F.interpolate(self.act(conv(x)), scale_factor=0.5,
                              mode='bilinear', antialias=True)
        return self.act(self.mix(x))

    def forward(self, x):
        return self.head(self.phi(x).flatten(1))

for net in (Generator(latent_dim=100, resolution=64, base_ch=512),
            Discriminator(resolution=64, base_ch=32)):
    print(f'{type(net).__name__}: {d2l.num_params(net)} parameters')
```

The generator has $\sim 2.8\text{M}$ parameters and the critic $\sim 1.6\text{M}$ parameters.

### A Controlled Loss Comparison <a id="a-controlled-loss-comparison" name="a-controlled-loss-comparison"></a>

#### Three Experimental Arms <a id="three-experimental-arms" name="three-experimental-arms"></a>

We train the normalization-free backbone three times from identical initial weights using Adam ($\beta_1 = 0, \beta_2 = 0.99, \text{lr} = 2 \times 10^{-4}$), batch size 64, random horizontal flips, and EMA ($\text{half-life} = 500$ steps), varying only the training objective:

$$L(D) + \frac{\gamma}{2}\Big(\mathbb{E}_x\big[\|\nabla_x D(x)\|^2\big] + \mathbb{E}_{x'}\big[\|\nabla_{x'} D(x')\|^2\big]\Big),$$

where $L(D)$ is either the classic logistic loss (`d2l.gan_loss_D`) or the relativistic pairing loss (`d2l.rpgan_loss_D`), and the generator uses the corresponding non-saturating loss:

| arm | critic loss | gradient penalty | steps |
|:--|:--|:--|--:|
| `NS` | classic logistic | $\gamma = 0$ (none) | 6,000 |
| `NS + R1 + R2` | classic logistic | $\gamma = 10$ | 12,000 |
| `RpGAN + R1 + R2` | relativistic pairing | $\gamma = 10$ | 12,000 |

Comparing the first two arms isolates the effect of the $R_1 + R_2$ gradient penalty (the unpenalized arm is stopped at 6,000 steps because it collapses well before then); comparing the second and third arms isolates the effect of pairwise ranking (Exercise [Gradient penalty weight and image resolution](#ex_dcgan-penalty-weight-resolution) analyzes how $\gamma$ scales with image resolution). Two saved helpers support the training loop: `sample_real` draws random minibatches with horizontal flips, and `pair_stats` computes pairwise ranking accuracy $\hat P(D(x) > D(x'))$ and the mean relativistic rank weight $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$.

<a id="dcgan-a-modern-minimal-backbone-3" name="dcgan-a-modern-minimal-backbone-3"></a>

```python
#@save
def sample_real(images, n, labels=None):
    """Draw a training batch with random horizontal flips; return it with
    its labels (None without labels)."""
    idx = torch.randint(0, len(images), (n,), device=images.device)
    batch = images[idx]
    flip = torch.rand(n, device=images.device) < 0.5
    batch = torch.where(flip.view(-1, 1, 1, 1), batch.flip(-1), batch)
    return batch, (None if labels is None else labels[idx])

#@save
def pair_stats(net_D, real, fake, y=None):
    """Ranking accuracy P(D(x) > D(x')) and mean rank weight
    E[sigma(D(x') - D(x))] over aligned (real, generated) pairs; given
    labels y, the critic is D(., y)."""
    critic = net_D if y is None else lambda x: net_D(x, y)
    with torch.no_grad():
        diff = critic(fake) - critic(real)
    return float((diff < 0).float().mean()), float(torch.sigmoid(diff).mean())
```

The saved loop `train_r3gan` alternates `d2l.critic_step` and `d2l.generator_step` of [Section 16.4](#sec_gan_convergence) on flipped real batches and updates the EMA generator after every step. The critic step returns the batch means of $R_1$ and $R_2$, so the critic's steepness on real images, $\mathbb{E}_x\|\nabla_x D(x)\|^2$, is logged in every arm (with weight $\gamma = 0$ in the first). Every 250 steps the loop also applies `pair_stats` to 256 fresh pairs:

<a id="dcgan-loss-a-b-on-one-backbone-1" name="dcgan-loss-a-b-on-one-backbone-1"></a>

```python
#@save
def train_r3gan(net_G, net_D, loss_D, loss_G, gamma, num_steps, images,
                labels=None, *, eval_images=None, eval_labels=None,
                eval_size=256, batch_size=64, lr=2e-4, half_life=500,
                log_every=250, seed=None):
    """Train with Adam (beta_1 = 0), alternating critic_step and
    generator_step on flipped real batches; a generated batch takes the
    labels of its real batch, if any. Every log_every steps, log the losses,
    R1, R2 and pair_stats on fresh pairs from eval_images (default: images).
    Return the EMA of the generator and the history, a dict of arrays."""
    if seed is not None:
        torch.manual_seed(seed)
    if eval_images is None:
        eval_images, eval_labels = images, labels
    opt_G, opt_D = [torch.optim.Adam(net.parameters(), lr, betas=(0.0, 0.99))
                    for net in (net_G, net_D)]
    noise = lambda n: torch.randn(n, net_G.latent_dim, device=images.device)
    generate = lambda z, y: net_G(z) if y is None else net_G(z, y)
    ema = EMA(net_G, half_life)
    history = {k: [] for k in ('step', 'loss_D', 'loss_G', 'R1', 'R2',
                               'accuracy', 'rank_weight')}
    for step in range(1, num_steps + 1):
        X, y = sample_real(images, batch_size, labels)
        with torch.no_grad():
            fake = generate(noise(batch_size), y)
        loss_d, r1, r2 = d2l.critic_step(net_D, opt_D, loss_D, X, fake,
                                         gamma, y)
        X, y = sample_real(images, batch_size, labels)
        loss_g = d2l.generator_step(net_G, opt_G, loss_G, net_D, X,
                                    noise(batch_size), y)
        ema.update(net_G)
        if step % log_every == 0:  # fresh pairs of real and generated images
            X, y = sample_real(eval_images, eval_size, eval_labels)
            with torch.no_grad():
                fake = generate(noise(eval_size), y)
            acc, weight = pair_stats(net_D, X, fake, y)
            logs = (step, loss_d, loss_g, r1, r2, acc, weight)
            for k, v in zip(history, logs):
                history[k].append(float(v))
    return ema.model, {k: np.array(v) for k, v in history.items()}
```

`train_arm` builds the two networks from the same seed in every arm, trains them, and returns the critic's train--holdout gap: the difference between its mean score on 1,024 training images and on 1,024 held-out images.

<a id="dcgan-three-arms-1" name="dcgan-three-arms-1"></a>

```python
def train_arm(loss_D, loss_G, gamma, num_steps):
    torch.manual_seed(0)  # the same initialization in every arm
    net_G = Generator(100, 64, 512).to(device)
    net_D = Discriminator(64, 32).to(device)
    ema_G, history = train_r3gan(net_G, net_D, loss_D, loss_G, gamma,
                                 num_steps, train_imgs, seed=1)
    with torch.no_grad():
        gap = (net_D(train_imgs[:1024]).mean()
               - net_D(holdout_imgs[:1024]).mean())
    return ema_G, history, float(gap)
```

A penalized step costs more than an unpenalized one, because the penalty differentiates the critic's input gradient a second time. After each run we print the critic's loss and penalty, averaged over the eight checks of the last 2,000 steps, and the train--holdout gap.

<a id="dcgan-loss-a-b-on-one-backbone-2" name="dcgan-loss-a-b-on-one-backbone-2"></a>

```python
arms = {'NS': (d2l.gan_loss_D, d2l.gan_loss_G, 0, 6000),
        'NS + R1 + R2': (d2l.gan_loss_D, d2l.gan_loss_G, 10, 12000),
        'RpGAN + R1 + R2': (d2l.rpgan_loss_D, d2l.rpgan_loss_G, 10, 12000)}
runs = {}
for name, (loss_D, loss_G, gamma, num_steps) in arms.items():
    ema_G, hist, gap = train_arm(loss_D, loss_G, gamma, num_steps)
    runs[name] = (ema_G, hist)
    loss, r1, r2 = (hist[k][-2000 // 250:].mean()  # the last 2,000 steps
                    for k in ('loss_D', 'R1', 'R2'))
    print(f'{name:16s} critic loss {loss:.2f}, '
          f'penalty {gamma / 2 * (r1 + r2):.3f}, train-holdout gap {gap:+.2f}')
```

Both penalized critics settle moderately below their equilibrium values ($1.04$ vs. $2\log 2 \approx 1.39$ for classic logistic; $0.47\text{--}0.51$ vs. $\log 2 \approx 0.69$ for pairing), whereas the unpenalized critic drops to $0.57\text{--}0.58$.

#### Training Traces and Generated Samples <a id="training-traces-and-generated-samples" name="training-traces-and-generated-samples"></a>

Plotting the critic's squared input gradient $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$, the pairwise ranking accuracy $\hat P(D(x) > D(x'))$, and the relativistic rank weight $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ every 250 steps shows how the gradient penalty stabilizes training:

<a id="dcgan-loss-a-b-on-one-backbone-4" name="dcgan-loss-a-b-on-one-backbone-4"></a>

```python
fig, axes = d2l.plt.subplots(1, 3, figsize=(12, 3.2))
hists = [hist for _, hist in runs.values()]
for ax, key, ylabel, yscale in zip(
        axes, ('R1', 'accuracy', 'rank_weight'),
        (r'$E\,\|\nabla_x D(x)\|^2$', 'ranking accuracy',
         r'rank weight $w_{\mathrm{Rp}}$'),
        ('log', 'linear', 'linear')):
    d2l.plot([h['step'] for h in hists], [h[key] for h in hists], 'step',
             ylabel, yscale=yscale, axes=ax)
axes[0].legend(list(runs), loc='center right')
fig.tight_layout()
```

Without $R_1 + R_2$, the critic's squared gradient norm climbs by two orders of magnitude (reaching $1\text{--}8$ vs. $\sim 0.01$ for the penalized critics). While all three critics order $> 90\%$ of pairs correctly, the penalized critics maintain a small score margin ($w_{\mathrm{Rp}} \in [0.25, 0.40]$, corresponding to a median logit difference around $0.7$), whereas the unpenalized critic drives $w_{\mathrm{Rp}}$ below $0.15$.

To compare sample quality visually, we first define a helper `tile_images` that
arranges a batch of images in $[-1, 1]$ into a single $[0, 1]$ grid:

<a id="dcgan-samples-of-the-three-arms-1" name="dcgan-samples-of-the-three-arms-1"></a>

```python
#@save
def tile_images(imgs, num_rows):
    """Tile images (n, 3, h, w) in [-1, 1] into one (rows * h, cols * w, 3)
    array in [0, 1]."""
    n, c, h, w = imgs.shape
    grid = (imgs.clamp(-1, 1) + 1) / 2
    grid = grid.reshape(num_rows, n // num_rows, c, h, w)
    grid = grid.permute(0, 3, 1, 4, 2)  # (rows, h, cols, w, c)
    return grid.reshape(num_rows * h, -1, c).cpu().numpy()
```

We now evaluate all four EMA generators—DCGAN and the three normalization-free
arms—on the same 64 latent vectors `z_show` and tile their outputs into
$8 \times 8$ grids:

<a id="dcgan-loss-a-b-on-one-backbone-3" name="dcgan-loss-a-b-on-one-backbone-3"></a>

```python
torch.manual_seed(42)
z_show = torch.randn(64, 100, device=device)
gens = {'DCGAN': ema.model,
        **{name: ema_G for name, (ema_G, _) in runs.items()}}
with torch.no_grad():
    grids = [tile_images(G(z_show), 8) for G in gens.values()]
d2l.show_images(grids, 1, 4, titles=list(gens), scale=3.4);
```

Without batch normalization or gradient penalties, the `NS` arm suffers complete mode collapse (producing a uniform gray texture across all 64 latent codes; see Exercise [Weight initialization and mode collapse](#ex_dcgan-rerun-arm-classic-loss)). Adding $R_1 + R_2$ (`NS + R1 + R2` and `RpGAN + R1 + R2`) prevents collapse and produces diverse, centered sprite silhouettes on clean white backgrounds.

### Quantitative Evaluation Metrics <a id="quantitative-evaluation-metrics" name="quantitative-evaluation-metrics"></a>

Visual inspection easily spots catastrophic collapse, but comparing two working generators requires quantitative metrics. Standard GAN evaluation embeds $n$ real images and $n$ generated images through a pretrained feature extractor $\phi(x) \in \mathbb{R}^d$ and measures the discrepancy between the two empirical feature distributions using closed-form distances from [Section 16.2](#sec_gan_objectives).

#### FID and KID <a id="fid-and-kid" name="fid-and-kid"></a>

1. **Fréchet Inception Distance (FID)** (Heusel et al., 2017) fits multivariate Gaussians $\mathcal{N}(\mu_p, \Sigma_p)$ and $\mathcal{N}(\mu_q, \Sigma_q)$ to the real and generated feature clouds and computes the squared Wasserstein-2 distance between them (Dowson & Landau, 1982; Givens & Shortt, 1984):

   $$
   \begin{aligned}
   \mathrm{FID}
   &= \big\| \mu_p - \mu_q \big\|^2 \\
   &\quad + \operatorname{tr}\!\Big( \Sigma_p + \Sigma_q
   - 2 \big( \Sigma_p^{1/2}\, \Sigma_q\, \Sigma_p^{1/2} \big)^{1/2} \Big).
   \end{aligned}
   $$

   <p align="right">(16.5.1)</p>

<a id="eq_gan_fid" name="eq_gan_fid"></a>

   FID depends only on the first two moments of the feature distribution, and its plug-in sample covariance estimator has a positive $O(1/n)$ bias at finite sample sizes (Exercise [Finite-sample bias of FID versus KID](#ex_dcgan-measure-finite-sample-bias)).

2. **Kernel Inception Distance (KID)** (Binkowski et al., 2018) computes the unbiased squared Maximum Mean Discrepancy (`d2l.mmd2_unbiased`, [Section 16.2](#sec_gan_objectives)) using the cubic polynomial kernel $k(u, v) = (u^\top v / d + 1)^3$, which compares feature moments up to order three (Exercise [Moments captured by FID and KID](#ex_dcgan-moments-fid-kid)):

   $$
   \begin{aligned}
   \widehat{\mathrm{MMD}}^2
   &= \frac{1}{n_p(n_p-1)} \sum_{i \neq i'} k\big(\phi(x_i), \phi(x_{i'})\big) \\
   &\quad + \frac{1}{n_q(n_q-1)} \sum_{j \neq j'} k\big(\phi(x'_j), \phi(x'_{j'})\big) \\
   &\quad - \frac{2}{n_p n_q} \sum_{i,j} k\big(\phi(x_i), \phi(x'_j)\big).
   \end{aligned}
   $$

   <p align="right">(16.5.2)</p>

<a id="eq_gan_kid" name="eq_gan_kid"></a>

<a id="dcgan-measuring-sample-quality" name="dcgan-measuring-sample-quality"></a>

```python
#@save
def fid_score(feat_p, feat_q):
    """Frechet distance between Gaussians fitted to two feature sets."""
    feat_p = np.asarray(feat_p, np.float64)
    feat_q = np.asarray(feat_q, np.float64)
    mu_p, mu_q = feat_p.mean(0), feat_q.mean(0)
    C_p = np.cov(feat_p, rowvar=False)
    C_q = np.cov(feat_q, rowvar=False)
    lam, U = np.linalg.eigh(C_p)
    sqrt_C_p = (U * np.sqrt(np.maximum(lam, 0))) @ U.T
    M = sqrt_C_p @ C_q @ sqrt_C_p
    cross = np.linalg.eigvalsh((M + M.T) / 2)   # symmetric up to rounding
    return (((mu_p - mu_q) ** 2).sum() + np.trace(C_p) + np.trace(C_q)
            - 2 * np.sqrt(np.maximum(cross, 0)).sum())

#@save
def kid_score(feat_p, feat_q):
    """Unbiased MMD^2 between two feature sets, cubic polynomial kernel."""
    d = feat_p.shape[1]
    kernel = lambda a, b: (a @ b.T / d + 1) ** 3
    return d2l.mmd2_unbiased(kernel(feat_p, feat_p), kernel(feat_q, feat_q),
                             kernel(feat_p, feat_q))
```

#### A Feature Network <a id="a-feature-network" name="a-feature-network"></a>

Standard benchmarks compute FID and KID using 2,048D features from an ImageNet-pretrained Inception-v3 network or self-supervised DINOv2 features (Stein et al., 2023; Oquab et al., 2024). To keep this notebook self-contained, we train a lightweight 3-block CIFAR-10 classifier `d2l.FeatureCNN` ([Feature Networks for Image Scores](37_chapter_appendix-tools-for-deep-learning.md#subsec_utils_feature_cnn)) at $32 \times 32$ resolution for 15 epochs and use its 128D penultimate layer as $\phi$ (downsampling the $64 \times 64$ sprites to $32 \times 32$ via $2 \times 2$ average pooling).

<a id="dcgan-a-feature-network-1" name="dcgan-a-feature-network-1"></a>

```python
#@save
def batched(f, X, batch_size=1000):
    """Apply f to X in batches, without gradients, and concatenate."""
    with torch.no_grad():
        return torch.cat([f(X_k) for X_k in X.split(batch_size)])
```

Using `batched` for memory-safe evaluation, we load CIFAR-10, train
`d2l.FeatureCNN` at $32 \times 32$ resolution with random 4-pixel shifts, and
verify its test-set classification accuracy:

<a id="dcgan-a-feature-network-trained-in-the-notebook-2" name="dcgan-a-feature-network-trained-in-the-notebook-2"></a>

```python
cifar_X, cifar_y, test_X, test_y = d2l.load_cifar10_arrays()
torch.manual_seed(0)
cnn = d2l.FeatureCNN(resolution=32).to(device)
d2l.train_feature_cnn(cnn, cifar_X, cifar_y, shift=4)
pred = batched(cnn, test_X).argmax(1)
print(f'CIFAR-10 test accuracy: {float((pred == test_y).float().mean()):.3f}')
```

#### Precision and Recall <a id="subsec_gan_precision_recall" name="subsec_gan_precision_recall"></a>

A single distance like FID or KID conflates two distinct failure modes: *poor fidelity* (generating unrealistic images outside the support of $p$) and *poor coverage* (mode dropping, failing to cover parts of $p$). Kynkaanniemi et al. (2019) separate them using $K$-nearest-neighbor balls in feature space. Around each real feature $\phi(x_i)$, let $B(\phi(x_i), r_i)$ be the Euclidean ball reaching its $K$-th nearest real neighbor; define $B(\phi(x'_j), r'_j)$ analogously among the generated features (we use $K = 3$). Then:

$$
\begin{aligned}
\mathrm{precision} &= \frac{1}{n_q} \sum_{j=1}^{n_q} \mathbb{1}\Big[\phi(x'_j) \in \textstyle\bigcup_i B\big(\phi(x_i), r_i\big)\Big], \\
\mathrm{recall} &= \frac{1}{n_p} \sum_{i=1}^{n_p} \mathbb{1}\Big[\phi(x_i) \in \textstyle\bigcup_j B\big(\phi(x'_j), r'_j\big)\Big].
\end{aligned}
$$

*Precision* is the fraction of generated samples that fall within the estimated real feature support, while *recall* is the fraction of real samples covered by the estimated generated feature support. When a generator collapses to a single output, its $K$-NN radii $r'_j$ shrink to zero, driving recall to $0$.

<a id="dcgan-precision-and-recall" name="dcgan-precision-and-recall"></a>

```python
#@save
def precision_recall(feat_real, feat_gen, k=3, chunk=1000):
    """k-NN precision and recall of two feature sets: the fraction of each
    set inside the union of the other set's balls, each ball reaching to its
    center's k-th nearest neighbor; return (precision, recall)."""
    P = np.asarray(feat_real, np.float64)
    Q = np.asarray(feat_gen, np.float64)
    def dists(A, B):  # (len(A), len(B)) Euclidean distances
        sq = (A ** 2).sum(1)[:, None] - 2 * A @ B.T + (B ** 2).sum(1)
        return np.sqrt(np.maximum(sq, 0))
    def chunks(A):
        return (A[i:i + chunk] for i in range(0, len(A), chunk))
    def radii(A):  # sorted distances start with the point itself, at 0
        return np.concatenate([np.partition(dists(a, A), k, axis=1)[:, k]
                               for a in chunks(A)])
    def covered(A, B, r_B):  # is each row of A inside some ball of B?
        return np.concatenate([(dists(a, B) <= r_B).any(1)
                               for a in chunks(A)])
    return (float(covered(Q, P, radii(P)).mean()),
            float(covered(P, Q, radii(Q)).mean()))
```

#### Scoring the Runs <a id="scoring-the-runs" name="scoring-the-runs"></a>

We score $n = 4{,}059$ samples of each generator, taken from its moving average, against all 4,059 held-out sprites. Each generator is scored on two draws of latent codes, so the second row shows how much a score moves when only the samples change. As a floor we score two disjoint sets of 4,059 training images against each other: any distance between them is estimator noise and, for FD, finite-sample bias. Because the feature network is our own, we call the scores FD and $\mathrm{MMD}^2$ rather than FID and KID; they cannot be compared with published values, which also use twelve times as many samples. The backbone has no tanh, so we clamp its outputs before scoring; the last two columns report the fractions of raw pixel values above $+1$ and below $-1$.

<a id="dcgan-scoring-the-runs-1" name="dcgan-scoring-the-runs-1"></a>

```python
features = lambda imgs: batched(  # 2 x 2 averages: 64 x 64 -> 32 x 32
    cnn.features, F.avg_pool2d(imgs, 2)).cpu().numpy()
n = len(holdout_imgs)
zs = []
for seed in (7, 8):  # a second latent draw gives the sampling range
    torch.manual_seed(seed)
    zs.append(torch.randn(n, 100, device=device))
z_score = zs[0]
feat_gen, out_of_range = {}, {}  # out_of_range: fractions above +1, below -1
for name, G in gens.items():
    for row, z in zip((name, '  second draw'), zs):
        x = batched(G, z)
        out_of_range[(name, row)] = (float((x > 1).float().mean()),
                                     float((x < -1).float().mean()))
        feat_gen[(name, row)] = features(x.clamp(-1, 1))
feat_real = features(holdout_imgs)
feat_a, feat_b = features(train_imgs[:n]), features(train_imgs[n:2 * n])
white = float((holdout_imgs == 1).float().mean())
```

Each feature set is compared with that of the held-out sprites; the first row is the floor.

<a id="dcgan-scoring-the-two-runs" name="dcgan-scoring-the-two-runs"></a>

```python
print(f'{"run":17s}{"FD":>7s}{"MMD^2":>8s}{"precision":>11s}{"recall":>8s}'
      f'{"> +1":>7s}{"< -1":>7s}')
scored = {(None, 'real vs. real'): (feat_a, feat_b),
          **{key: (feat_real, feat) for key, feat in feat_gen.items()}}
for key, (ref, feat) in scored.items():
    precision, recall = precision_recall(ref, feat)
    oor = ''.join(f'{v:7.3f}' for v in out_of_range.get(key, ()))
    print(f'{key[1]:17s}{fid_score(ref, feat):7.2f}{kid_score(ref, feat):8.3f}'
          f'{precision:11.2f}{recall:8.2f}{oor}')
print(f'real pixel values equal to +1: {white:.0%}')
```

The table highlights several key lessons:

1. **Real-versus-real baseline floor:** Two disjoint sets of $4{,}059$ real sprites score $\text{FD} \approx 0.2$ (due to finite-sample covariance bias), $\widehat{\mathrm{MMD}}^2 \approx 0.000$, and precision/recall of $0.95$. Evaluating a second draw of latent codes changes FD by $\leq 0.2$.
2. **Collapse vs. penalized training:** The collapsed unpenalized `NS` arm scores $\text{FD} \approx 64\text{--}72$ with $\text{recall} = 0.00$ and $\text{precision} \leq 0.07$. Adding $R_1 + R_2$ reduces FD by an order of magnitude ($\sim 3.5\text{--}5.5$) and raises precision to $\sim 0.35\text{--}0.4$ and recall to $\sim 0.4$.
3. **Feature-space sensitivity (DCGAN vs. penalized backbone):** Even though the penalized backbone produces cleaner visual outlines and white backgrounds at $64 \times 64$, the 2015 DCGAN achieves a lower FD ($\sim 2$) and $\widehat{\mathrm{MMD}}^2$ in our $32 \times 32$ CIFAR-10 classifier features, where $2 \times 2$ downsampling smooths out DCGAN's high-frequency blotches. Feature-space metrics always reflect the invariance and resolution of their underlying feature network.

### Latent Interpolation and Critic Overfitting <a id="latent-interpolation-and-critic-overfitting" name="latent-interpolation-and-critic-overfitting"></a>

#### Latent Space Interpolation <a id="latent-space-interpolation" name="latent-space-interpolation"></a>

To check that the generator has learned a smooth mapping from latent codes to images rather than memorizing discrete templates, we linearly interpolate between 64 pairs of latent vectors, $z_t = (1 - t)z_0 + t z_1$ for $t \in [0, 1]$, and compare the generated images $G(z_t)$ against pixelwise cross-fades $(1 - t)G(z_0) + t G(z_1)$.

<a id="dcgan-latent-interpolation" name="dcgan-latent-interpolation"></a>

```python
G = runs['RpGAN + R1 + R2'][0]
torch.manual_seed(0)
z0, z1 = torch.randn(2, 64, 1, 100, device=device)  # 64 pairs of codes
t = torch.linspace(0, 1, 8, device=device).view(1, 8, 1)
path = batched(G, ((1 - t) * z0 + t * z1).reshape(-1, 100)).clamp(-1, 1)
path = path.reshape(64, 8, 3, 64, 64)               # (pair, step, image)
t = t.view(1, 8, 1, 1, 1)
fade = (1 - t) * path[:, :1] + t * path[:, -1:]     # pixel cross-fades
inner = lambda x: features(x[:, 1:-1].flatten(0, 1))
print(f'precision of the inner steps: latent walk '
      f'{precision_recall(feat_real, inner(path))[0]:.2f}, '
      f'cross-fade {precision_recall(feat_real, inner(fade))[0]:.2f}')
d2l.show_images([tile_images(x[:8].flatten(0, 1), 8) for x in (path, fade)],
                1, 2, titles=['latent walk', 'pixel cross-fade'], scale=4.5);
```

The intermediate latent interpolants maintain the same feature precision ($\sim 0.35\text{--}0.38$) as random generator draws and transition smoothly in shape and color, whereas pixelwise cross-fades produce ghosted double exposures whose precision drops in half ($\sim 0.18\text{--}0.21$).

#### Critic Overfitting and Non-Leaking Augmentation <a id="critic-overfitting-and-non-leaking-augmentation" name="critic-overfitting-and-non-leaking-augmentation"></a>

With $1.6\text{M}$ parameters and $36{,}538$ training sprites, the critic sees each training image roughly 20 times over 12,000 steps. The penalized critics exhibit a very small train–holdout score gap ($+0.02$ to $+0.05$ compared to a real-versus-fake margin of $\sim 0.7$; Exercise [Scale-free critic overfitting statistics](#ex_dcgan-scale-free-overfitting-statistic)). On smaller datasets or longer runs, however, discriminator memorization can degrade FID (Karras et al., 2020). The standard remedy, Adaptive Discriminator Augmentation (ADA, Karras et al. (2020)) and DiffAugment (Zhao et al., 2020), applies invertible, *non-leaking* augmentations to both real and generated images inside the gradient path (whereas augmenting only real images, like our horizontal flips, trains the generator to match the augmented distribution; Exercise [Non-leaking data augmentations](#ex_dcgan-augmentation-leaks)).

### Summary <a id="summary-5" name="summary-5"></a>

DCGAN stabilizes convolutional adversarial training under the classic logistic loss through transposed and strided convolutions, batch normalization, small weight initialization ($\sigma = 0.02$), and Adam with $\beta_1 = 0.5$. Removing batch normalization and architectural stabilizers causes the unpenalized logistic loss to collapse completely, whereas adding zero-centered gradient penalties ($R_1 + R_2$) damps critic gradients by two orders of magnitude and allows a minimalist bilinear-resampling backbone to train reliably. Exponential moving averaging of the generator weights damps minimax oscillations further, provided batch-normalization running statistics are recalibrated when present. Finally, quantitative image evaluation compares real and generated feature clouds via Fréchet Distance ([Eq. 16.5.1](#eq_gan_fid)), Kernel Inception Distance ([Eq. 16.5.2](#eq_gan_kid)), and $K$-NN precision and recall, always calibrated against a real-versus-real finite-sample floor.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_dcgan-penalty-weight-resolution" name="ex_dcgan-penalty-weight-resolution"></a>**Gradient penalty weight and image resolution.** Because $\nabla_x D(x)$ has units of inverse length, the penalty weight $\gamma$ depends on image resolution and pixel scaling.
    1. Let $U$ upsample a $64 \times 64$ image $x$ to $128 \times 128$ by replicating each pixel into a $2 \times 2$ block, and let $A$ average each $2 \times 2$ block so that $D' = D \circ A$ satisfies $D'(Ux) = D(x)$. Express $\|\nabla D'(Ux)\|^2$ in terms of $\|\nabla D(x)\|^2$, and find the penalty weight $\gamma'$ that makes the $128 \times 128$ penalty equal to the $64 \times 64$ penalty.
    1. How must $\gamma$ be rescaled if pixel values are normalized to $[0, 1]$ instead of $[-1, 1]$?
    1. Relate your result in (a) to the heuristic $\gamma \propto r^2 / B$ (for resolution $r$ and batch size $B$) used in StyleGAN2-ADA (Karras et al., 2020).

1. <a id="ex_dcgan-scale-free-overfitting-statistic" name="ex_dcgan-scale-free-overfitting-statistic"></a>[code] **Scale-free critic overfitting statistics.** To compare critic memorization across objectives with different score scales, Karras et al. (2020) define

   $$
   \begin{aligned}
   r_v &= \frac{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]}{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{generated}}]}, \\
   r_t &= \mathbb{E}\big[\operatorname{sign}(D_{\textrm{train}})\big].
   \end{aligned}
   $$

    1. Show that $r_v$ is invariant to positive affine transformations $D \mapsto aD + c$ ($a > 0$), whereas the raw gap $\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]$ scales with $a$ and $r_t$ depends on the shift $c$.
    1. For a shift-invariant pairing critic, under what transformations of $D$ is $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ invariant, and what value does it take when training and held-out scores have identical distributions?
    1. Modify `train_arm` to return `net_D` and compute $r_v$ and $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ across 1,024 images for each of the three arms.

1. <a id="ex_dcgan-measure-finite-sample-bias" name="ex_dcgan-measure-finite-sample-bias"></a>[code] **Finite-sample bias of FID versus KID.**
    1. Compute the real-versus-real FD and $\widehat{\mathrm{MMD}}^2$ between two disjoint sets of $n$ training sprites for $n \in \{250, 500, 1000, 2000, 4059\}$ across five random splits each.
    1. Fit a linear regression of FD against $1/n$ and extrapolate to $1/n \to 0$ (Chong & Forsyth (2020)). How large is the finite-sample bias at $n = 500$ and $n = 4{,}059$?
    1. Repeat the $1/n$ linear fit for the `RpGAN + R1 + R2` generator against held-out sprites. Because the $1/n$ slope depends on the generator's feature covariance, explain how finite-sample bias at small $n$ can reverse the ranking of two generators.

1. <a id="ex_dcgan-rerun-arm-classic-loss" name="ex_dcgan-rerun-arm-classic-loss"></a>[code] **Weight initialization and mode collapse.** ● Define sample diversity as the mean pairwise feature distance of generated images on `z_show` divided by the mean pairwise feature distance of 64 held-out sprites.
    1. Log sample diversity and $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$ every 500 steps over 5,000 steps for the unpenalized `NS` arm under He fan-in initialization and under $\mathcal{N}(0, \sigma^2)$ initialization with $\sigma \in \{0.01, 0.02, 0.05\}$. Does the spike in critic gradient norm precede the drop in diversity?
    1. Repeat the fan-in run across three seeds and measure how much the collapse step varies from seed to seed.

1. <a id="ex_dcgan-moments-fid-kid" name="ex_dcgan-moments-fid-kid"></a>**Moments captured by FID and KID.** ●
    1. Expand the cubic KID kernel $k(u, v) = (u^\top v / d + 1)^3$ via the binomial theorem to show that the population $\mathrm{MMD}^2(p, q)$ equals

       $$\sum_{j=1}^{3} \binom{3}{j} d^{-j}\, \big\| \mathbb{E}_p[u^{\otimes j}] - \mathbb{E}_q[u^{\otimes j}] \big\|_F^2,$$

       and thus compares the first three moments of the feature distribution.
    1. In 1D ($d = 1$), compute the population FID and cubic-kernel $\mathrm{MMD}^2$ between $p = \mathcal{N}(0, 1)$ and (i) a shifted exponential distribution $X - 1$ with $X \sim \textrm{Exp}(1)$ (mean $0$, variance $1$, skewness $2$), and (ii) the symmetric mixture $\tfrac12\mathcal{N}(-a, 1 - a^2) + \tfrac12\mathcal{N}(a, 1 - a^2)$ ($0 < a < 1$).

1. <a id="ex_dcgan-augmentation-leaks" name="ex_dcgan-augmentation-leaks"></a>**Non-leaking data augmentations.** ● Let $F$ be the horizontal flip operator and $T_\rho r = (1 - \rho)r + \rho\,F_\# r$ be the distribution obtained by flipping samples from $r$ with probability $\rho$.
    1. When only real images are flipped with $\rho = \tfrac12$ (as in `sample_real`), the generator is trained toward $T_{1/2} p$. If a fraction $\alpha$ of true sprites face left without a right-facing counterpart, what fraction of samples from an optimal generator will face right?
    1. When $T_\rho$ is applied to both real and generated images inside the critic, use $F^2 = I$ to show that $T_\rho q = T_\rho p \implies q = p$ whenever $\rho \neq \tfrac12$ (*non-leaking*, Karras et al. (2020)), whereas at $\rho = \tfrac12$ any distribution sharing the flip-symmetrized density of $p$ is indistinguishable from $p$.

[Discussions](https://d2l.discourse.group/t/36812)

## Conditional Generation <a id="sec_gan_conditional" name="sec_gan_conditional"></a>

The generators in [Section 16.1](#sec_basic_gan) and [Section 16.5](#sec_dcgan) are *unconditional*: they draw random samples from the marginal data distribution $p(x)$ without any way to specify a desired class, text prompt, or input image. Shortly after the original GAN paper, Mirza & Osindero (2014) introduced *conditional GANs* (cGANs) by feeding a conditioning variable $c$ to both the generator $G(z, c)$ and the discriminator $D(x, c)$.

In this section, we address three questions:

1. What objective does the conditional formulation optimize, and what does its optimal critic estimate?
2. How should the conditioning variable $c$ be incorporated into the generator and discriminator architectures?
3. How do we evaluate a conditional generator separately for condition alignment, sample fidelity, and within-class diversity?

We illustrate these concepts by training and evaluating a class-conditional generator on the 10 classes of CIFAR-10.

<a id="conditional-conditional-generation" name="conditional-conditional-generation"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Conditional Objective <a id="the-conditional-objective" name="the-conditional-objective"></a>

#### The Optimal Conditional Critic <a id="the-optimal-conditional-critic" name="the-optimal-conditional-critic"></a>

Let data–condition pairs $(x, c) \sim p(x, c)$ be drawn from the joint data distribution, where $c$ may be a discrete class label, a text embedding, or an image. To match the condition marginal $p(c)$, we sample $c \sim p(c)$ from the real data and generate $x' = G(z, c) \sim q(\cdot \mid c)$, inducing the generated joint distribution $q(x, c) = p(c)\,q(x \mid c)$. The conditional log-loss objective applies the classic binary log-loss formulation ([Section 16.1](#sec_basic_gan)) to the pairs $(x, c)$:

$$
\begin{aligned}
V(D) &= \mathbb{E}_{(x, c) \sim p}\big[\log \sigma(D(x, c))\big] \\
&\quad + \mathbb{E}_{c \sim p(c),\; x' \sim q(\cdot \mid c)}\big[\log \sigma(-D(x', c))\big].
\end{aligned}
$$

<p align="right">(16.6.1)</p>

<a id="eq_gan_cond_V" name="eq_gan_cond_V"></a>

Because the pointwise optimization over $D(x, c)$ is identical to the unconditional derivation on the product space $\mathcal{X} \times \mathcal{C}$, the optimal conditional critic is the log ratio of the joint densities, from which the shared marginal $p(c)$ cancels:

$$
\begin{aligned}
D^\star(x, c)
&= \log \frac{p(x, c)}{q(x, c)}
= \log \frac{p(c)\, p(x \mid c)}{p(c)\, q(x \mid c)}
= \log \frac{p(x \mid c)}{q(x \mid c)} .
\end{aligned}
$$

<p align="right">(16.6.2)</p>

<a id="eq_gan_cond_dstar" name="eq_gan_cond_dstar"></a>

Thus, for each condition $c$, the optimal critic computes the log density ratio between the conditional distributions $p(\cdot \mid c)$ and $q(\cdot \mid c)$. Substituting $D^\star(x, c)$ back into [Eq. 16.6.1](#eq_gan_cond_V) yields the expected conditional Jensen–Shannon divergence:

$$
\begin{aligned}
\max_D V(D)
&= \mathbb{E}_{c \sim p(c)}\Big[\, 2\, \mathrm{JS}\big(p(\cdot \mid c),\, q(\cdot \mid c)\big) \Big] - 2 \log 2 .
\end{aligned}
$$

<p align="right">(16.6.3)</p>

<a id="eq_gan_cond_value" name="eq_gan_cond_value"></a>

This attains its global minimum $-2\log 2$ if and only if $q(\cdot \mid c) = p(\cdot \mid c)$ for every condition $c$ with $p(c) > 0$.

#### Conditional versus Marginal Matching <a id="conditional-versus-marginal-matching" name="conditional-versus-marginal-matching"></a>

Matching every conditional slice $q(\cdot \mid c) = p(\cdot \mid c)$ is strictly stronger than matching the marginal image distribution $q(x) = p(x)$. For example, suppose a CIFAR-10 generator produces realistic images but shifts all class labels cyclically ($q(\cdot \mid c) = p(\cdot \mid c + 1)$). Because all 10 classes have equal prior probability $p(c) = 1/10$, its marginal image distribution $q(x)$ matches $p(x)$ exactly, achieving the minimum unconditional divergence $\mathrm{JS}(p(x), q(x)) = 0$. In the conditional objective [Eq. 16.6.3](#eq_gan_cond_value), however, every slice is compared against a mismatched class ($\mathrm{JS}(p(\cdot \mid c), p(\cdot \mid c+1)) \approx \log 2$), yielding a near-maximal conditional divergence (Exercise [Two Gaussian slices with known densities](#ex_conditional-verify-decomposition-eqref-eq)).

Conversely, note that each condition $c$ is weighted by its prior frequency $p(c)$ in [Eq. 16.6.3](#eq_gan_cond_value): a rare condition with probability $p(c) = \epsilon$ contributes at most $2\epsilon \log 2$ to the objective, so imbalanced datasets often require class-balanced sampling to prevent the generator from ignoring rare classes.

### Conditioning Architectures <a id="conditioning-architectures" name="conditioning-architectures"></a>

#### Three Conditioning Mechanisms <a id="three-conditioning-mechanisms" name="three-conditioning-mechanisms"></a>

[Figure: Three conditioning mechanisms for GANs](#fig_gan_conditioning) illustrates the three primary ways to feed a condition $c$ into a generator or discriminator:

1. *Concatenation* (Mirza & Osindero, 2014) embeds $c$ into a vector $e_c$ and concatenates it with the latent vector $z$ (or broadcasts and concatenates it with spatial feature maps).
2. *Feature modulation* scales and shifts each channel of an intermediate feature map $h$ via learned functions of $c$: $a(c) \odot h + b(c)$. When $h$ is normalized first, this is *conditional batch normalization* (De-Vries et al., 2017; Brock et al., 2019) (or AdaIN / FiLM), injecting the condition at every resolution of the generator.
3. *Projection discriminator head* (Miyato & Koyama, 2018) takes the inner product of a class embedding $e_c$ with the discriminator's pooled feature vector $\phi(x)$ and adds an unconditional score $\psi_0(x)$.

![Three conditioning mechanisms for GANs. Left: concatenation appends an embedding $e_c$ to the input or feature map. Middle: feature modulation applies a condition-dependent channelwise scale and shift $a(c) \odot h + b(c)$. Right: the projection discriminator head computes $e_c^\top \phi(x) + \psi_0(x)$.](img/mdl-gan-conditioning.svg)

<a id="fig_gan_conditioning" name="fig_gan_conditioning"></a>

Below, we implement `Modulate` with per-class scale and shift embedding tables initialized to $a(c) = 1$ and $b(c) = 0$ (the identity mapping), and verify that a gradient step on class 3 updates only row 3 of the embedding tables.

<a id="conditional-three-ways-in-1" name="conditional-three-ways-in-1"></a>

```python
class Modulate(nn.Module):
    """Scale and shift each channel of h by a(c) and b(c), one row per class."""
    def __init__(self, num_classes, channels):
        super().__init__()
        self.a = nn.Embedding(num_classes, channels)
        self.b = nn.Embedding(num_classes, channels)
        nn.init.ones_(self.a.weight)   # a(c) = 1, b(c) = 0: the identity
        nn.init.zeros_(self.b.weight)

    def forward(self, h, c):
        return self.a(c)[:, :, None, None] * h + self.b(c)[:, :, None, None]
```

Before running the layer, we can predict two things. At initialization the output must equal the input, whatever the class. And a gradient step on a batch that requests only class 3 (cat, in the CIFAR-10 order used below) must change row 3 of each table and no other, because an embedding lookup passes gradient only to the rows it read. The check takes one such step toward the toy target $2h + 1$.

<a id="conditional-three-ways-in-2" name="conditional-three-ways-in-2"></a>

```python
torch.manual_seed(0)
mod = Modulate(10, 8)
h = torch.randn(10, 8, 4, 4)  # one feature map per class
with torch.no_grad():
    print('at initialization: max |out - h| =',
          float((mod(h, torch.arange(10)) - h).abs().max()))
a0, b0 = mod.a.weight.detach().clone(), mod.b.weight.detach().clone()
c3 = torch.full((10,), 3)  # a batch that requests class 3 only
loss = ((mod(h, c3) - (2 * h + 1)) ** 2).mean()
loss.backward()
torch.optim.SGD(mod.parameters(), lr=0.1).step()
rows = lambda w, w0: (w != w0).any(1).nonzero().flatten().tolist()
print('after one step on class 3: rows changed in a', rows(mod.a.weight, a0),
      'and in b', rows(mod.b.weight, b0))
```

#### Deriving the Projection Head via Bayes' Rule <a id="deriving-the-projection-head-via-bayes-rule" name="deriving-the-projection-head-via-bayes-rule"></a>

Applying Bayes' rule $p(x \mid c) = p(c \mid x)p(x)/p(c)$ to the numerator and denominator of [Eq. 16.6.2](#eq_gan_cond_dstar) (with shared prior $p(c)$) decomposes the optimal conditional critic into two terms:

$$
\log \frac{p(x \mid c)}{q(x \mid c)}
\;=\; \log \frac{p(c \mid x)}{q(c \mid x)} + \log \frac{p(x)}{q(x)} .
$$

<p align="right">(16.6.4)</p>

<a id="eq_gan_cond_bayes" name="eq_gan_cond_bayes"></a>

The first term measures *class alignment* (the log ratio of the real and generated class posteriors at $x$), while the second measures *unconditional sample realism*. If we model both class posteriors as softmax classifiers over a shared feature representation $\phi(x)$, namely $p(c \mid x) \propto \exp(u_c^\top \phi(x))$ and $q(c \mid x) \propto \exp(w_c^\top \phi(x))$, their log ratio is $(u_c - w_c)^\top \phi(x)$ plus a $c$-independent log-partition difference. Absorbing the log-partition difference and $\log(p(x)/q(x))$ into a single scalar head $\psi_0(x)$ and setting $e_c = u_c - w_c$ yields the *projection discriminator* of Miyato & Koyama (2018) (Exercise [Expressiveness of the projection discriminator head](#ex_conditional-projection-derivation-modeled-both); compare with the auxiliary classifier GAN in Exercise [Auxiliary Classifier GAN (AC-GAN) bias](#ex_conditional-auxiliary-classifier-bias)):

$$
D(x, c) \;=\; e_c^\top \phi(x) + \psi_0(x).
$$

<p align="right">(16.6.5)</p>

<a id="eq_gan_cond_projection" name="eq_gan_cond_projection"></a>

### Class-Conditional Generation on CIFAR-10 <a id="class-conditional-generation-on-cifar-10" name="class-conditional-generation-on-cifar-10"></a>

We now train a class-conditional generator on the 50,000 labeled $32 \times 32$ training images of CIFAR-10 (5,000 per class, loaded via `d2l.load_cifar10_arrays`).

<a id="conditional-class-conditional-cifar-10" name="conditional-class-conditional-cifar-10"></a>

```python
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']
device = d2l.try_gpu()
train_X, train_y, test_X, test_y = d2l.load_cifar10_arrays()
first = [int((train_y == c).nonzero()[0]) for c in range(10)]
d2l.show_images(train_X[first].cpu().permute(0, 2, 3, 1) / 2 + 0.5,
                num_rows=2, num_cols=5, titles=classes);
```

#### Conditional Generator and Projection Critic <a id="conditional-generator-and-projection-critic" name="conditional-generator-and-projection-critic"></a>

We extend `d2l.Generator` and `d2l.Discriminator` ([Section 16.5](#sec_dcgan)) at $32 \times 32$ resolution:

- `CondGenerator` passes a 64D unit-variance class embedding broadcast to $4 \times 4 \times 64$ into the generator's `extra` input slot (Exercise [Modulated generator versus input concatenation](#ex_conditional-modulated-generator) compares this input concatenation with per-block `Modulate` layers).
- `ProjectionCritic` sums the $4 \times 4$ feature map `self.phi(x)` spatially to obtain $\phi(x)$ and evaluates $e_c^\top \phi(x) + \psi_0(\phi(x))$ ([Eq. 16.6.5](#eq_gan_cond_projection)), initializing $e_c = 0$ so the critic starts as an unconditional discriminator.

<a id="conditional-a-conditional-backbone-at-32-by-32-1" name="conditional-a-conditional-backbone-at-32-by-32-1"></a>

```python
class CondGenerator(d2l.Generator):
    """The backbone generator with a class embedding as extra 4x4 maps."""
    def __init__(self, latent_dim, resolution, base_ch, embed_dim=64,
                 num_classes=10):
        super().__init__(latent_dim, resolution, base_ch, extra_ch=embed_dim)
        self.embed = nn.Embedding(num_classes, embed_dim)  # unit variance

    def forward(self, z, y):
        ec = self.embed(y)[:, :, None, None].expand(-1, -1, 4, 4)
        return super().forward(z, ec)
```

`ProjectionCritic` implements [Eq. 16.6.5](#eq_gan_cond_projection). The base class's `phi` returns the $4 \times 4$ feature map after the mixing convolution; summing it over positions gives $\phi(x)$. A linear head on $\phi(x)$ gives $\psi_0(x)$ and replaces the base head, which reads the flattened map, and a table holds one embedding $e_c$ per class. The table starts at zero, so the critic begins as an unconditional critic and learns the label term from the data.

<a id="conditional-a-conditional-backbone-at-32-by-32-2" name="conditional-a-conditional-backbone-at-32-by-32-2"></a>

```python
class ProjectionCritic(d2l.Discriminator):
    """The backbone critic with a projection head: e_c . phi(x) + psi_0(x)."""
    def __init__(self, resolution, base_ch, num_classes=10):
        super().__init__(resolution, base_ch)
        width = self.mix.out_channels
        self.head = nn.Linear(width, 1)  # psi_0 on the pooled features
        d2l.fan_in_init(self.head)
        self.embed = nn.Embedding(num_classes, width)
        nn.init.zeros_(self.embed.weight)  # start as an unconditional critic

    def forward(self, x, y):
        phi = self.phi(x).sum(dim=(2, 3))  # sum over the 4x4 positions
        return (self.embed(y) * phi).sum(dim=1) + self.head(phi).squeeze(-1)

net_G, net_D = CondGenerator(100, 32, 256), ProjectionCritic(32, 64)
print(net_G(torch.zeros(2, 100), torch.zeros(2, dtype=torch.long)).shape)
print(net_D(torch.zeros(2, 3, 32, 32),
            torch.zeros(2, dtype=torch.long)).shape)
```

#### Training with Same-Class Pairs <a id="training-with-same-class-pairs" name="training-with-same-class-pairs"></a>

We train with `d2l.train_r3gan` ([Section 16.5](#sec_dcgan)) for 15,000 steps using batch size 128 and gradient penalty weight $\gamma = 0.5$. In each minibatch, the generated images are conditioned on the exact class labels $y$ of the real minibatch, so the relativistic pairing loss $\log \sigma(D(x, c) - D(x', c))$ always compares a real image and a generated image of the *same* class $c$. Note that because comparisons are purely within-class, $D(x, c)$ is shift-invariant up to an independent additive constant $\zeta_c$ per class (Exercise [Using the projection critic as a classifier](#ex_conditional-critic-classifier)); the logged held-out pairwise ranking accuracy $\hat P(D(x, c) > D(x', c))$ on 512 test pairs is invariant to these per-class shifts.

<a id="conditional-training-with-the-chapter-s-loss-2" name="conditional-training-with-the-chapter-s-loss-2"></a>

```python
torch.manual_seed(0)  # the initialization
net_G = CondGenerator(100, 32, 256).to(device)
net_D = ProjectionCritic(32, 64).to(device)
gamma = 0.5
ema_G, history = d2l.train_r3gan(
    net_G, net_D, d2l.rpgan_loss_D, d2l.rpgan_loss_G, gamma, 15000, train_X,
    train_y, eval_images=test_X, eval_labels=test_y, eval_size=512,
    batch_size=128, seed=1)
```

We average the logs over the last 5,000 steps, and the pair accuracy also over the first 2,000.

<a id="conditional-training-with-the-chapter-s-loss-3" name="conditional-training-with-the-chapter-s-loss-3"></a>

```python
loss_D, loss_G, pen, acc = (np.mean(v[-5000 // 250:]) for v in (
    history['loss_D'], history['loss_G'], history['R1'] + history['R2'],
    history['accuracy']))
acc_early = history['accuracy'][history['step'] <= 2000].mean()
print(f'last 5,000 steps: critic loss {loss_D:.2f} (+ penalty '
      f'{gamma / 2 * pen:.3f}), generator loss {loss_G:.2f}, '
      f'pair accuracy {acc:.2f}')
print(f'first 2,000 steps: pair accuracy {acc_early:.2f}')
```

Plotting the full trajectories of `loss_D`, `loss_G`, and held-out `accuracy`
across all 15,000 steps shows how quickly the projection critic and conditional
generator settle into a steady game:

<a id="conditional-training-with-the-chapter-s-loss-4" name="conditional-training-with-the-chapter-s-loss-4"></a>

```python
steps = history['step']
fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3.2))
d2l.plot(steps, [history['loss_D'], history['loss_G'],
                 np.full_like(steps, np.log(2))], 'step', 'loss',
         legend=['critic (pairing part)', 'generator', 'log 2'],
         fmts=('-', '--', 'k:'), yscale='log', axes=axes[0])
d2l.plot(steps, [history['accuracy'], np.full_like(steps, 0.5)], 'step',
         'held-out pair accuracy', ylim=[0.3, 1], fmts=('-', 'k:'),
         axes=axes[1]);
```

After an initial transient, the critic's pairing loss stabilizes near $0.52$ (below $\log 2 \approx 0.69$) and held-out same-class pair ranking accuracy settles around $0.80$.

#### Class-Conditioned Samples <a id="class-conditioned-samples" name="class-conditioned-samples"></a>

Below, we generate 9 samples for each of the 10 CIFAR-10 classes from `ema_G`.

<a id="conditional-training-with-the-chapter-s-loss-5" name="conditional-training-with-the-chapter-s-loss-5"></a>

```python
torch.manual_seed(42)
z = torch.randn(90, 100, device=device)
y = torch.arange(10, device=device).repeat_interleave(9)  # nine per class
with torch.no_grad():
    imgs = ema_G(z, y)
panels = [d2l.tile_images(imgs[9 * c:9 * (c + 1)], 3) for c in range(10)]
d2l.show_images(panels, 2, 5, titles=classes, scale=2);
```

Each $3 \times 3$ panel reflects the visual characteristics of its requested class (e.g., blue skies and water for airplanes and ships, green foliage for frogs and deer, road backgrounds for automobiles and trucks) while varying pose and color across the 9 latent draws.

### Evaluating a Conditional Generator <a id="evaluating-a-conditional-generator" name="evaluating-a-conditional-generator"></a>

A conditional generator can fail along three distinct axes:

1. *Wrong class* (poor condition alignment),
2. *Unrealistic images* (poor sample fidelity), or
3. *Lack of within-class diversity* (mode dropping within each class).

As summarized in [Table: Sensitivity of evaluation metrics to conditional generation failure…](#tab_gan_cond_failures), no single metric captures all three failure modes. We therefore combine a *referee classifier* (measuring class alignment) with marginal feature distances (FD and $\mathrm{MMD}^2$) and *per-class* $K$-NN precision and recall.

Sensitivity of evaluation metrics to conditional generation failure modes.

<a id="tab_gan_cond_failures" name="tab_gan_cond_failures"></a>

| failure mode | class alignment | marginal FD, $\mathrm{MMD}^2$ | per-class precision | per-class recall |
|:--|:--|:--|:--|:--|
| wrong class | detects | blind | detects | detects |
| poor image fidelity | partial | detects | detects | partial |
| low within-class diversity | blind (may reward) | detects | blind (may reward) | detects |

#### Referee Classifier and Class Alignment <a id="referee-classifier-and-class-alignment" name="referee-classifier-and-class-alignment"></a>

We train the 3-block CIFAR-10 classifier `d2l.FeatureCNN` ([Section 16.5](#sec_dcgan)) for 15 epochs as our independent referee (achieving $\sim 78\%$ test accuracy) and use both its class predictions and its 128D penultimate feature layer.

<a id="conditional-measuring-condition-alignment-1" name="conditional-measuring-condition-alignment-1"></a>

```python
torch.manual_seed(0)
cnn = d2l.FeatureCNN(resolution=32).to(device)
d2l.train_feature_cnn(cnn, train_X, train_y, shift=4)
pred = d2l.batched(cnn, test_X).argmax(1)
cls_acc = [float((pred[test_y == c] == c).float().mean())
           for c in range(10)]
print(f'CIFAR-10 test accuracy: {float((pred == test_y).float().mean()):.3f}')
```

We generate 500 images per class from `ema_G` and compare the referee's classification accuracy on generated images (*alignment*) against its accuracy on real test images of each class.

<a id="conditional-alignment-per-class-1" name="conditional-alignment-per-class-1"></a>

```python
def generate(seed, n=500):
    """n images of each class from the EMA generator, in class order."""
    torch.manual_seed(seed)
    z = torch.randn(10 * n, 100, device=device)
    y = torch.arange(10, device=device).repeat_interleave(n)
    with torch.no_grad():
        return torch.cat([ema_G(z_k, y_k) for z_k, y_k in
                          zip(z.split(1000), y.split(1000))])

raw = generate(7)
gen = raw.clamp(-1, 1)
yg = np.repeat(np.arange(10), 500)  # the requested classes
pred_gen = d2l.batched(cnn, gen).argmax(1).cpu().numpy()
align = [float((pred_gen[yg == c] == c).mean()) for c in range(10)]
```

Tabulating `align` alongside the referee's accuracy `cls_acc` on real test
images for each of the 10 classes shows how well `ema_G` respects the requested
class label:

<a id="conditional-measuring-condition-alignment-2" name="conditional-measuring-condition-alignment-2"></a>

```python
print(f'{"class":12s}{"alignment":>11s}{"real":>7s}{"gap":>7s}')
for name, a, r in zip(classes + ['mean'], align + [np.mean(align)],
                      cls_acc + [np.mean(cls_acc)]):
    print(f'{name:12s}{a:11.2f}{r:7.2f}{a - r:+7.2f}')
```

Mean class alignment across the 10 classes is $0.72\text{--}0.74$, only $4\text{--}6$ percentage points below the referee's accuracy on real CIFAR-10 test images ($0.78$).

#### Fidelity and Within-Class Diversity <a id="fidelity-and-within-class-diversity" name="fidelity-and-within-class-diversity"></a>

Next, we split the 1,000 test images per class into a 500-image reference set (`f_real`) and a 500-image real floor set (`f_real2`), and compute marginal FD and $\mathrm{MMD}^2$ (`d2l.fid_score`, `d2l.kid_score`) as well as per-class $K$-NN precision and recall (`d2l.precision_recall` with $K = 3$).

<a id="conditional-fidelity-and-within-class-diversity-1" name="conditional-fidelity-and-within-class-diversity-1"></a>

```python
features = lambda imgs: d2l.batched(cnn.features, imgs).cpu().numpy()
out_of_range = float((raw.abs() > 1).float().mean())
idx = test_y.argsort(stable=True).reshape(10, 1000)  # row c: class c
f_real = features(test_X[idx[:, :500].flatten()])    # the reference
f_real2 = features(test_X[idx[:, 500:].flatten()])   # the floor
f_gen = features(gen)
f_gen2 = features(generate(8).clamp(-1, 1))          # a second draw
idx, pred_real = idx.cpu().numpy(), pred.cpu().numpy()
```

We now compare the marginal feature distance (`d2l.fid_score`) and squared MMD
(`d2l.kid_score`) against the reference set `f_real` for the real test floor
`f_real2` and both generated draws (`f_gen`, `f_gen2`), and check the fraction
of raw pixel values `out_of_range`:

<a id="conditional-measuring-condition-alignment-4" name="conditional-measuring-condition-alignment-4"></a>

```python
draws = {'real (the floor)': f_real2, 'generated': f_gen,
         'generated, second draw': f_gen2}
print(f'{"against the reference":24s}{"FD (CIFAR-CNN)":>16s}'
      f'{"MMD^2 (CIFAR-CNN)":>19s}')
for name, f in draws.items():
    print(f'{name:24s}{d2l.fid_score(f, f_real):16.2f}'
          f'{d2l.kid_score(f, f_real):19.3f}')
print(f'generated values outside [-1, 1]: {out_of_range:.3f}')
```

In FD the generated set lies ten to twelve times as far from the reference as the floor does, and the second draw moves FD by less than a tenth, so the distance belongs to the generator, not to the draw. In $\mathrm{MMD}^2$ the floor sits at zero within its noise and the generated set at about 0.11. About one raw value in a hundred lies outside $[-1, 1]$ before the clamp, so the clamp changes few pixels and hides little.

The distances fold every difference into one number. Per-class precision and recall separate two kinds of difference: generated images unlike any real image of their class, and real images unlike any generated one. Around each feature vector, draw a ball that reaches to its third-nearest neighbor in its own set ([Precision and Recall](#subsec_gan_precision_recall)). *Precision* is the fraction of generated images of class $c$ that fall inside some real ball of class $c$, and *recall* is the fraction of real images of class $c$ that fall inside some generated ball. The cell computes both for each class against the reference, prints their means over classes and the worst class, and ends with the within-class feature variance, the variance of the features within each class averaged over features and classes.

<a id="conditional-fidelity-and-within-class-diversity-2" name="conditional-fidelity-and-within-class-diversity-2"></a>

```python
by_class = lambda f: np.asarray(f).reshape(10, -1, f.shape[-1])

def pr_by_class(f):
    """Precision and recall of each class of f against the reference."""
    return np.array([d2l.precision_recall(r, g) for r, g in
                     zip(by_class(f_real), by_class(f))])

print(f'{"per class, k = 3":24s}{"precision":>10s}{"worst class":>17s}'
      f'{"recall":>8s}{"worst class":>17s}')
for name, f in draws.items():
    pr = pr_by_class(f)
    lo = pr.argmin(0)
    print(f'{name:24s}{pr[:, 0].mean():10.2f}{classes[lo[0]]:>12s}'
          f'{pr[lo[0], 0]:5.2f}{pr[:, 1].mean():8.2f}'
          f'{classes[lo[1]]:>12s}{pr[lo[1], 1]:5.2f}')
# Variance within each class, averaged over features and classes
cvar = lambda f: float(by_class(f).astype(np.float64).var(1).mean())
print(f'within-class feature variance: generated {cvar(f_gen):.3f}, '
      f'real {cvar(f_real):.3f}, the floor {cvar(f_real2):.3f}')
```

Per-class precision is actually *higher* for generated images ($0.90$) than for the real floor ($0.85$), indicating that generated features lie well inside the real class clusters, whereas per-class recall is substantially lower ($0.58$ vs. $0.83$, accompanied by a ~20% lower within-class feature variance), showing that the generator concentrates near the modes of each class rather than covering their full diversity.

#### A Centroid-Prototype Baseline <a id="a-centroid-prototype-baseline" name="a-centroid-prototype-baseline"></a>

To see why high alignment and high precision can mask a lack of diversity, we construct a *prototype baseline* by selecting the 100 real floor images per class whose features lie closest to their class centroid, and compare them against 100 random real floor images and 100 generated images per class.

<a id="conditional-a-prototype-baseline" name="conditional-a-prototype-baseline"></a>

```python
floor = by_class(f_real2)  # test images 500-999 of each class
dist = ((floor - floor.mean(1, keepdims=True)) ** 2).sum(-1)
near = np.argsort(dist, axis=1)[:, :100]  # 100 distinct images per class
rows = np.arange(10)[:, None]
sets = {  # 100 images per class: features and the referee's predictions
    'real, random': (floor[:, :100], pred_real[idx[:, 500:600]]),
    'real, nearest centroid': (floor[rows, near],
                               pred_real[idx[:, 500:][rows, near]]),
    'generated': (by_class(f_gen)[:, :100],
                  pred_gen.reshape(10, 500)[:, :100])}
print(f'{"100 per class":24s}{"alignment":>10s}{"FD":>7s}{"MMD^2":>8s}'
      f'{"precision":>10s}{"recall":>8s}')
for name, (f, p) in sets.items():
    f = f.reshape(1000, -1)
    prec, rec = pr_by_class(f).mean(0)
    print(f'{name:24s}{(p == rows).mean():10.2f}'
          f'{d2l.fid_score(f, f_real):7.2f}{d2l.kid_score(f, f_real):8.3f}'
          f'{prec:10.2f}{rec:8.2f}')
```

As predicted in [Table: Sensitivity of evaluation metrics to conditional generation failure…](#tab_gan_cond_failures), the nearest-centroid prototypes achieve near-perfect alignment (about $0.9$, higher than random real images) and precision (about $0.97$), but suffer from severely degraded recall (under $0.4$ vs. about $0.85$) and worse FD (about $3$ vs. $0.43$) because their feature covariance is artificially contracted. BigGAN's *truncation trick* deliberately trades recall for higher precision and alignment by truncating the latent distribution $z$ toward zero (Exercise [The truncation trick and the precision–recall trade-off](#ex_conditional-biggan-s-truncation-trick)).

### Summary <a id="summary-6" name="summary-6"></a>

Conditioning both the generator $G(z, c)$ and critic $D(x, c)$ on $c \sim p(c)$ yields the optimal slice-wise critic $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ and minimizes the expected conditional divergence $\mathbb{E}_{c \sim p(c)}[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$. Applying Bayes' rule decomposes $D^\star(x, c)$ into a class-alignment term $\log(p(c \mid x)/q(c \mid x))$ and an unconditional realism term $\log(p(x)/q(x))$, motivating the projection discriminator head $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$ (Miyato & Koyama, 2018). Evaluating a conditional generator requires separating condition alignment (via an independent referee classifier), sample fidelity (per-class precision), and within-class diversity (per-class recall and feature distances). Without a recall metric, a generator that emits only canonical class prototypes can achieve high classifier alignment and high precision while collapsing intra-class diversity.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_conditional-verify-decomposition-eqref-eq" name="ex_conditional-verify-decomposition-eqref-eq"></a>[code] **Two Gaussian slices with known densities.** Let $c \in \{1, 2\}$ be equiprobable with $p(\cdot \mid 1) = \mathcal{N}(-2, 1)$ and $p(\cdot \mid 2) = \mathcal{N}(2, 1)$, and suppose $q(\cdot \mid 1) = \mathcal{N}(0, 1)$ while $q(\cdot \mid 2) = \mathcal{N}(2, 1)$.
    1. Compute the theoretical value [Eq. 16.6.3](#eq_gan_cond_value) by 1D numerical quadrature.
    1. Train a small MLP critic on $(x, \text{one\_hot}(c))$ to maximize [Eq. 16.6.1](#eq_gan_cond_V), verify that its converged objective matches (a), and plot $D(x, c)$ against the exact log density ratio [Eq. 16.6.2](#eq_gan_cond_dstar) for both slices.
    1. Now suppose the generator swaps the two classes: $q(\cdot \mid 1) = \mathcal{N}(2, 1)$ and $q(\cdot \mid 2) = \mathcal{N}(-2, 1)$. Compute both the conditional value [Eq. 16.6.3](#eq_gan_cond_value) and the marginal unconditional value (ignoring $c$), and verify by training.

1. <a id="ex_conditional-projection-derivation-modeled-both" name="ex_conditional-projection-derivation-modeled-both"></a>**Expressiveness of the projection discriminator head.** The derivation of [Eq. 16.6.5](#eq_gan_cond_projection) assumed a shared feature map $\phi(x)$ for both $p(c \mid x)$ and $q(c \mid x)$.
    1. If $p(c \mid x) \propto \exp(u_c^\top \phi_p(x))$ and $q(c \mid x) \propto \exp(w_c^\top \phi_q(x))$ use distinct feature maps, show that the resulting optimal critic still has the projection form [Eq. 16.6.5](#eq_gan_cond_projection) over the concatenated feature vector $(\phi_p(x), \phi_q(x))$.
    1. For $K$ discrete classes, show that *any* function $D(x, c)$ can be written in the form $e_c^\top \phi(x) + \psi_0(x)$ whenever $\dim(\phi(x)) \geq K$.

1. <a id="ex_conditional-critic-classifier" name="ex_conditional-critic-classifier"></a>[short-code] **Using the projection critic as a classifier.** The trained projection critic `net_D` assigns ten scores $S_{ic} = D(x_i, c)$ to each image $x_i$.
    1. Use [Eq. 16.6.4](#eq_gan_cond_bayes) to express $D^\star(x, c) - D^\star(x, c')$ in terms of $p(c \mid x)$ and $q(c \mid x)$. Why does $\arg\max_c D^\star(x, c)$ differ from the Bayes classifier $\arg\max_c p(c \mid x)$?
    1. Because same-class pairing leaves an arbitrary per-class shift $\zeta_c$ in $D(x, c)$, estimate $\hat\zeta_c$ as the mean critic score on generated images of class $c$, and compare the classification accuracy on `test_X` of raw $\arg\max_c S_{ic}$ versus shift-corrected $\arg\max_c (S_{ic} - \hat\zeta_c)$.
    1. Why must the shift-corrected critic accuracy approach random guessing ($1/10$) as $q(\cdot \mid c) \to p(\cdot \mid c)$?

1. <a id="ex_conditional-modulated-generator" name="ex_conditional-modulated-generator"></a>[code] **Modulated generator versus input concatenation.** ● Build a conditional generator in which class information enters via a `Modulate` layer after every convolution block rather than input concatenation.
    1. At initialization ($a(c) = 1, b(c) = 0$), the modulated generator's output is independent of $c$. Trace how nonzero gradients with respect to $a(c)$ and $b(c)$ arise on the first generator step from the projection critic.
    1. Train both the modulated generator and `CondGenerator` for 4,000 steps across two seeds each, and compare their mean class alignment and per-class recall.

1. <a id="ex_conditional-biggan-s-truncation-trick" name="ex_conditional-biggan-s-truncation-trick"></a>[code] **The truncation trick and the precision–recall trade-off.** The truncation trick (Brock et al., 2019) samples each latent coordinate from a standard normal distribution truncated to $[-\tau, \tau]$.
    1. For a 100D latent vector and $\tau \in \{0.5, 1, 2\}$, compute the expected squared norm $\mathbb{E}[\|z\|^2]$ under truncated sampling and compare it with $\mathbb{E}[\|z\|^2] = 100$ during training.
    1. Evaluate `ema_G` under truncated sampling for $\tau \in \{0.5, 1, 2, \infty\}$ and report class alignment, per-class precision and recall, and FD against `f_real`. Verify that decreasing $\tau$ trades recall for higher alignment and precision, moving the generator toward the centroid-prototype regime.

   *Adapted from Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Problem 15.6.*

1. <a id="ex_conditional-auxiliary-classifier-bias" name="ex_conditional-auxiliary-classifier-bias"></a>**Auxiliary Classifier GAN (AC-GAN) bias.** ● An AC-GAN (Odena et al., 2017) trains an auxiliary classifier $C(c \mid x)$ and adds the cross-entropy $-\mathbb{E}_{c \sim p(c), x \sim q(\cdot \mid c)}[\log C(c \mid x)]$ to the generator loss.
    1. Show that this auxiliary generator loss equals

       $$\mathbb{E}_{x \sim q}\Big[H\big(q(\cdot \mid x)\big) + D_{\textrm{KL}}\big(q(\cdot \mid x) \,\|\, C(\cdot \mid x)\big)\Big].$$

    1. When $C(c \mid x) = p(c \mid x)$ and classes overlap ($H(p(\cdot \mid x)) > 0$), explain why minimizing this term encourages the generator to avoid overlapping regions of the data distribution, reducing within-class diversity compared to the projection discriminator ([Eq. 16.6.4](#eq_gan_cond_bayes)).

[Discussions](https://d2l.discourse.group/t/36813)

## Adversarial Losses Beyond GANs <a id="sec_gan_beyond" name="sec_gan_beyond"></a>

When predicting a single scalar such as a house price, minimizing mean squared error ($L_2$ loss) is standard practice. On conditional image generation problems, such as super-resolution (mapping a low-resolution thumbnail $c$ to a high-resolution image $x$) or sketch-to-photo translation (pix2pix, Isola et al. (2017)), pixelwise $L_2$ and $L_1$ regression losses produce blurry outputs. Many distinct high-resolution textures correspond to the same low-resolution input, and minimizing pixelwise squared error forces the network to output their conditional average $\mathbb{E}[x \mid c]$, a blur that belongs to none of the plausible sharp images. Pairing the regression loss with a discriminator $D(x, c)$ that scores whether the output is a realistic image for condition $c$ restores sharp high-frequency detail.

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

Let $g(c)$ be a deterministic predictor of $x$ given condition $c$, and let $\mu(c) = \mathbb{E}[x \mid c]$ denote the conditional mean. Adding and subtracting $\mu(c)$ inside $\mathbb{E}[\|x - g(c)\|^2]$ eliminates the cross term $2\,\mathbb{E}[\langle x - \mu(c), \mu(c) - g(c) \rangle] = 0$ (by iterated expectation given $c$), leaving the orthogonal decomposition:

$$
\begin{aligned}
\mathbb{E}\big[(x - g(c))^2\big]
&= \mathbb{E}\big[(x - \mu(c))^2\big] + \mathbb{E}\big[(\mu(c) - g(c))^2\big].
\end{aligned}
$$

<p align="right">(16.7.1)</p>

<a id="eq_beyond_condmean" name="eq_beyond_condmean"></a>

The first term is the irreducible conditional variance $\operatorname{Var}(x \mid c)$, and the second is the squared distance between $g(c)$ and $\mu(c)$. Thus, squared error is uniquely minimized by the conditional mean $g^\star(c) = \mu(c)$. When $p(x \mid c)$ is unimodal and concentrated, $\mu(c)$ is a representative target; when $p(x \mid c)$ is multimodal, $\mu(c)$ falls in the low-density region between modes. Replacing $L_2$ with $L_1$ loss $\mathbb{E}[|x - g(c)|]$ merely replaces the conditional mean with the coordinate-wise conditional median (Exercise [Conditional mean versus conditional median ($L_2$ vs. $L_1$)](#ex_adversarial-losses-mean-and-median)), which likewise lies outside the support of a symmetric bimodal distribution.

#### A Bimodal Two-Band Benchmark <a id="subsec_gan_beyond_capacity" name="subsec_gan_beyond_capacity"></a>

Consider a 1D conditional distribution with $c \sim \textrm{Uniform}[-1, 1]$ and two parallel data bands separated by an empty corridor:

$$
\begin{aligned}
x &= c + b + 0.05\,\xi, \\
b &\in \{-1, +1\} \textrm{ with probability } \tfrac12 \textrm{ each},
\quad \xi \sim \mathcal{N}(0, 1).
\end{aligned}
$$

<p align="right">(16.7.2)</p>

<a id="eq_beyond_twoband" name="eq_beyond_twoband"></a>

The conditional mean $\mu(c) = c$ runs down the empty corridor between the bands $x = c \pm 1$, achieving $\mathbb{E}[(x - \mu(c))^2] = 1 + 0.05^2 = 1.0025$. By contrast, a predictor that commits to the upper band $g(c) = c + 1$ has squared error $\tfrac12(0) + \tfrac12(2^2) + 0.05^2 = 2.0025$—twice as large. Squared error therefore penalizes committing to a valid data mode.

A conditional discriminator $D(x, c)$, however, estimates the log density ratio ([Section 16.6](#sec_gan_conditional)):

$$
D^\star(x, c) = \log \frac{p(x, c)}{q(x, c)}.
$$

In the empty corridor where $p(x, c) \approx 0$, $D^\star(x, c)$ is strongly negative, so minimizing the non-saturating adversarial loss $-\log \sigma(D(\hat x, c))$ forces the predictor $\hat x = g(c)$ onto one of the high-density data bands.

We test this by training two identical 2-hidden-layer $\tanh$ MLPs (`g_mse` and `g_adv`) from the same initial weights: `g_mse` minimizes squared error, while `g_adv` trains against a leaky-ReLU discriminator $D(x, c)$ using `d2l.gan_loss_D` and `d2l.gan_loss_G` ([Section 16.4](#sec_gan_convergence)).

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

The second student plays the log-loss game, with the losses `d2l.gan_loss_D` and `d2l.gan_loss_G` of [Section 16.4](#sec_gan_convergence). At each step the critic takes one logistic-regression step on real pairs $(x, c)$ against predicted pairs $(\hat x, c)$, and then the student takes one step on $-\log \sigma\big(D(\hat x, c)\big)$ against the updated critic. The prediction enters the game with the data's observation noise, $\hat x = g(c) + 0.05\,\xi'$ with a fresh $\xi' \sim \mathcal{N}(0, 1)$, so the two distributions differ in where they put their mass, not in how smooth they are. A game moves more slowly than a regression, so this student gets 8,000 steps; the squared-error student is at its optimum after 2,000, and more steps would not move it.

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

As predicted, the squared-error model `g_mse` tracks the conditional mean $\mu(c) = c$ down the empty corridor (about one unit from either band, with $100\%$ of predictions off the bands). The adversarial model `g_adv` commits to valid data bands (a few hundredths from the nearest band on average, with at most $2\%$ of points crossing the corridor).

Notice the fundamental perception–distortion trade-off (Blau & Michaeli, 2017): even an ideal stochastic sampler $\hat x \sim p(x \mid c)$ has expected squared error $2\,\operatorname{Var}(x \mid c)$—twice the MSE (or $3\text{ dB}$ lower PSNR) of the blurry conditional mean $\mu(c)$ (Exercise [Perception–distortion trade-off of an ideal sampler](#ex_adversarial-losses-perfect-sampler)). Furthermore, because a deterministic function $g(c)$ can output only one value per input $c$, covering *both* bands simultaneously requires passing a stochastic latent variable $z$ alongside $c$: $\hat x = g(c, z)$ (Exercise [Adding a binary latent variable](#ex_adversarial-losses-latent-bit)).

### Discriminators in Diffusion Distillation <a id="discriminators-in-diffusion-distillation" name="discriminators-in-diffusion-distillation"></a>

#### Denoisers as Conditional Means <a id="denoisers-as-conditional-means" name="denoisers-as-conditional-means"></a>

Diffusion and flow-matching models ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)) train a denoiser network by squared error to predict clean data $x_0$ from a noisy input $x_\tau = x_0 + \tau\xi$ ($\xi \sim \mathcal{N}(0, I)$). By [Eq. 16.7.1](#eq_beyond_condmean), the optimal denoiser computes the posterior conditional mean $\mathbb{E}[x_0 \mid x_\tau]$ ([Section 17.1](23_chapter_diffusion-models.md#sec_diffusion-denoising)). At large noise levels $\tau$, many clean images are consistent with $x_\tau$, so $\mathbb{E}[x_0 \mid x_\tau]$ is a blurry average; multi-step samplers avoid returning this average by taking many small steps from high noise down to $\tau \to 0$.

When *distilling* a multi-step diffusion teacher into a fast one-step student generator ([Section 17.8](23_chapter_diffusion-models.md#sec_diffusion-few-step)), one common approach adds noise $\tau\xi$ to the student's output $\hat x$ and regresses $\hat x$ toward the frozen teacher's denoised estimate $\mathbb{E}[x_0 \mid \hat x + \tau\xi]$. At high noise $\tau$, however, the teacher's denoised target is itself a conditional mean—pulling the one-step student back toward the blurry average unless an adversarial critic is included.

#### Closed-Form Distillation on the Two-Band Benchmark <a id="subsec_gan_beyond_distillation" name="subsec_gan_beyond_distillation"></a>

On the two-band problem [Eq. 16.7.2](#eq_beyond_twoband), the exact Bayes-optimal denoising teacher at noise level $\tau$ has a closed form. Given a noisy observation $\tilde x = x + \tau\xi$ of a point on band $b \in \{-1, +1\}$, $\tilde x \mid c, b \sim \mathcal{N}(c + b, \tau^2 + 0.05^2)$. By Bayes' rule, the posterior log-odds of $b = +1$ versus $b = -1$ are $2(\tilde x - c)/(\tau^2 + 0.05^2)$, giving the posterior mean band center:

$$
\mathbb{E}[c + b \mid \tilde x, c] \;=\; c + \tanh\Big(\frac{\tilde x - c}{\tau^2 + 0.05^2}\Big).
$$

<p align="right">(16.7.3)</p>

<a id="eq_beyond_teacher" name="eq_beyond_teacher"></a>

We now equip each student $g(c, z)$ with a 1D Gaussian latent $z \sim \mathcal{N}(0, 1)$ so it has the capacity to cover both bands, and compare three training objectives at teacher noise level $\tau = 2$:

1. *Regression only*: minimizing $\|\hat x - \operatorname{stop\_grad}(\text{teacher}(\hat x + \tau\xi, c, \tau))\|^2$. Because the slope of [Eq. 16.7.3](#eq_beyond_teacher) in $\tilde x$ is at most $(\tau^2 + 0.05^2)^{-1} \approx \tfrac14 < 1$ at $\tau = 2$, the fixed-point equation $u = \mathbb{E}_\xi[\tanh((u + \sqrt{\tau^2 + 0.05^2}\,\xi)/(\tau^2 + 0.05^2))]$ for the offset $u = g(c, z) - c$ has the unique contraction fixed point $u = 0$ (the empty corridor).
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

- *Regression onto the high-noise teacher* collapses $100\%$ of outputs into the empty corridor (about one unit from either band), ignoring the latent $z$.
- *Critic only* and *Critic + regression* both place $98\text{--}99\%$ of outputs directly on the two data bands (mean distance of a few hundredths, always below $0.1$), splitting probability mass evenly ($\sim 49\% / 49\%$) between the upper and lower bands via the latent $z$. Because the bands have narrow width $\sigma = 0.05$, the optimal critic's restoring slope ($\delta / 0.05^2 = 400\delta$) easily dominates the gentle inward pull of the high-noise teacher.

#### Distillation, Autoencoders, and Vocoders at Scale <a id="distillation-autoencoders-and-vocoders-at-scale" name="distillation-autoencoders-and-vocoders-at-scale"></a>

This combination of a regression or perceptual anchor with an adversarial discriminator appears across three major classes of modern generative systems:

1. **Adversarial Diffusion Distillation (ADD and DMD2):** ADD (Sauer et al., 2023) trains a one-step image generator by combining a denoising teacher regression loss with a discriminator built on frozen DINOv2 features, finding the same ordering as our experiment above (teacher regression alone produces blurry images, while adding the discriminator yields sharp one-step samples). Distribution Matching Distillation (DMD, Yin et al. (2024)) uses the difference between a frozen teacher's score $\nabla_x \log p_\tau$ and a fake-distribution diffusion model's score $\nabla_x \log q_\tau$ to descend $D_{\textrm{KL}}(q_\tau \,\|\, p_\tau)$. We have met this difference before: $\nabla_x \log p_\tau - \nabla_x \log q_\tau = \nabla_x \lambda_\tau$ is the input gradient of the optimal critic $\lambda_\tau = \log(p_\tau/q_\tau)$ between the noised distributions. DMD's generator update is therefore the unweighted ($w = 1$) reverse-KL update of Exercise [Generator weights and their divergences](#ex_gan-generator-weight-divergences), with the critic's slope supplied by two score networks instead of a discriminator. Since both distributions are noised, their supports overlap at every noise level $\tau > 0$, which is the instance noise of [Disjoint Supports and Vanishing Gradients](#subsec_gan_disjoint_supports). DMD2 (Yin et al., 2024) adds an adversarial discriminator against real images so the one-step student can exceed the teacher's quality.
2. **Latent Image Autoencoders (Tokenizers):** Latent diffusion models ([Section 17.7](23_chapter_diffusion-models.md#sec_diffusion-latent)) compress images into a lower-dimensional latent space using an autoencoder (such as VQGAN or the Stable Diffusion VAE, Esser et al. (2021); Rombach et al. (2022)). Because the compressed latent code leaves fine-grained local texture underdetermined, training the decoder with pixelwise $L_1/L_2$ and perceptual (LPIPS) losses is augmented with a patch-level discriminator (PatchGAN) to ensure crisp high-frequency textures.
3. **Neural Speech Vocoders:** Text-to-speech pipelines typically predict a mel-spectrogram (which specifies frame-level frequency magnitudes but discards phase) and use a vocoder such as HiFi-GAN (Kong et al., 2020) to invert the spectrogram into an audio waveform. Because the expected value of a sinusoid $\sin(\omega n + \vartheta)$ over an unknown phase $\vartheta \sim \textrm{Uniform}[-a, a]$ shrinks in amplitude by $\sin(a)/a$ (vanishing completely for $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$, Exercise [Phase ambiguity and waveform averaging in speech vocoders](#ex_adversarial-losses-phase)), waveform regression collapses to silence; HiFi-GAN instead pairs a mel-spectrogram $L_1$ loss and a feature-matching loss on discriminator activations with multi-period and multi-scale waveform discriminators.

### Comparing the Adversarial Objectives of This Chapter <a id="subsec_gan_beyond_verdict" name="subsec_gan_beyond_verdict"></a>

[Table: Summary of the adversarial objectives analyzed in this chapter](#tab_gan_games) synthesizes the six adversarial formulations studied across this chapter along three dimensions: what the optimal critic estimates, how it scores inputs, and how the critic function class is regularized.

Summary of the adversarial objectives analyzed in this chapter.

<a id="tab_gan_games" name="tab_gan_games"></a>

| objective | optimal critic estimate | scoring rule | critic constraint / regularization | behavior on disjoint supports (at optimal critic) |
|:--|:--|:--|:--|:--|
| log loss / $f$-GAN ([Section 16.1](#sec_basic_gan), [Section 16.2](#sec_gan_objectives)) | $\log(p/q)$, or $f'(p/q)$ | single-sample classification | unconstrained | saturates |
| hinge ([Section 16.2](#sec_gan_objectives)) | $\operatorname{sign}\log(p/q)$ | margin classification | unconstrained (or spectral norm) | saturates (linear up to $2/\kappa$ with $\kappa$-Lipschitz critic) |
| MMD ([Section 16.2](#sec_gan_objectives)) | kernel-smoothed $p - q$ (witness) | difference of means | RKHS unit ball | nonzero gradient within kernel bandwidth $s$ |
| Wasserstein-1 ([Section 16.2](#sec_gan_objectives)) | Kantorovich potential | difference of means | 1-Lipschitz ball (e.g., WGAN-GP) | unit slope at any separation |
| RpGAN ([Section 16.3](#sec_gan_relativistic)) | $\log(p/q) + c$ | pairwise Bradley–Terry ranking | unconstrained | saturates |
| R3GAN: RpGAN + $R_1 + R_2$ ([Section 16.4](#sec_gan_convergence)) | $\log(p/q)$ low-pass filtered below scale $2\sqrt{\gamma}$ | pairwise Bradley–Terry ranking | zero-centered input-gradient penalty on $p$ and $q$ | smooth interpolation across gaps via penalized network |

Compared to iterative diffusion and flow models ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)), adversarial generators offer single-pass inference and sharp outputs on underdetermined inverse problems, balanced against four inherent challenges: (i) no explicit likelihood evaluation, (ii) coupled two-network minimax dynamics requiring tuned gradient penalties, (iii) weak intrinsic penalty for dropped modes ([Mode Dropping](#subsec_gan_mode_dropping)), and (iv) potential training instabilities at large scale (Brock et al., 2019). In the next chapter ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)), we turn to diffusion and flow-matching models, which replace minimax training with multi-step iterative denoising.

### Summary <a id="summary-7" name="summary-7"></a>

Minimizing squared error $\mathbb{E}[\|x - g(c)\|^2]$ drives a predictor toward the conditional mean $\mu(c) = \mathbb{E}[x \mid c]$ ([Eq. 16.7.1](#eq_beyond_condmean)), which averages across distinct modes whenever the target $x$ is ambiguous given $c$. Pairing the predictor with a conditional discriminator $D(x, c)$ that estimates $\log(p(x, c)/q(x, c))$ penalizes predictions in low-density corridors between modes and forces outputs onto the data manifold, trading up to a twofold increase in MSE ($3\text{ dB}$ in PSNR) for perceptual realism (Blau & Michaeli, 2017). Because a diffusion denoiser likewise computes the posterior mean $\mathbb{E}[x_0 \mid x_\tau]$, distilling a one-step generator by regressing directly onto a high-noise denoiser contracts predictions toward the blurry average unless an adversarial critic is included. For the same reason, adversarial discriminators remain essential components of latent image autoencoders, neural speech vocoders, and one-step distilled diffusion generators.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_adversarial-losses-perfect-sampler" name="ex_adversarial-losses-perfect-sampler"></a>**Perception–distortion trade-off of an ideal sampler.** Let $\hat x \sim p(x \mid c)$ be drawn independently of $x$ given $c$, so that the predictor matches the true conditional distribution $p(x \mid c)$ exactly (Blau & Michaeli, 2017).
    1. Use [Eq. 16.7.1](#eq_beyond_condmean) to prove that $\mathbb{E}\big[(x - \hat x)^2\big] = 2\, \mathbb{E}\big[(x - \mu(c))^2\big]$. How many decibels of PSNR ($10 \log_{10}(x_{\max}^2 / \text{MSE})$) does an exact sampler lose relative to the conditional mean $\mu(c)$?
    1. On the two-band distribution [Eq. 16.7.2](#eq_beyond_twoband), compare the expected squared error of the exact sampler against $\mu(c) = c$ ($1.0025$) and the single-band predictor $g(c) = c + 1$ ($2.0025$). Which of the three cannot be distinguished from the true data by an optimal critic $D(x, c)$?
    1. Let $x \sim \mathcal{N}(0, 1)$ and $c = x + \tau\xi$ with independent $\xi \sim \mathcal{N}(0, 1)$. Show that the deterministic linear predictor $\hat x = c / \sqrt{1 + \tau^2}$ matches the marginal distribution $\mathcal{N}(0, 1)$ of $x$, and compute the ratio of its MSE to that of the conditional mean $\mathbb{E}[x \mid c]$ for $\tau \in \{0.1, 1, 10\}$.

1. <a id="ex_adversarial-losses-mean-and-median" name="ex_adversarial-losses-mean-and-median"></a>[code] **Conditional mean versus conditional median ($L_2$ vs. $L_1$).** Minimizing absolute error $\mathbb{E}[|x - g(c)|]$ yields a conditional median $x_{\textrm{med}}(c)$ satisfying $P(x \leq x_{\textrm{med}}(c) \mid c) = \tfrac12$.
    1. If the offset $b$ in [Eq. 16.7.2](#eq_beyond_twoband) takes values $(-1, 0, +1)$ with probabilities $(\tfrac13, \tfrac13, \tfrac13)$ or $(\tfrac14, \tfrac14, \tfrac12)$, find the conditional mean and conditional median in each case and state whether each lies on a data band.
    1. On the two-band problem with asymmetric prior $P(b = +1) = r$, compute the conditional mean as a function of $r$, show that for $r = \tfrac34$ the conditional median lies on the upper band, and characterize the $L_1$ risk across the corridor $g(c) - c \in (-1, 1)$ when $r = \tfrac12$.
    1. Train a copy of `g_mse` using $L_1$ loss on the settings from (a) and (b) and compare the learned curves with your analytical predictions.

1. <a id="ex_adversarial-losses-latent-bit" name="ex_adversarial-losses-latent-bit"></a>[code] **Adding a binary latent variable.** ● Augment the student in [A Bimodal Two-Band Benchmark](#subsec_gan_beyond_capacity) with an independent uniform binary latent $z \in \{-1, +1\}$ so that $\hat x = g(c, z)$, while the critic still scores $(x, c)$ pairs.
    1. Train one student with squared error and one adversarially, and check which bands $z = -1$ and $z = +1$ map to. Why does the squared-error student ignore $z$?
    1. Implicit Maximum Likelihood Estimation (IMLE, Li & Malik (2018)) minimizes $\mathbb{E}_{(c, x)}[\min_{z \in \{-1, +1\}} (g(c, z) - x)^2]$ without a critic. Train a student with this loss and explain why taking the minimum over $z$ for each data point forces both latent states to cover distinct bands.

1. <a id="ex_adversarial-losses-ddo-plays-log-loss" name="ex_adversarial-losses-ddo-plays-log-loss"></a>**Direct Discriminative Optimization (DDO).** DDO (Zheng et al., 2025) fine-tunes a likelihood model $q_\theta$ against a frozen reference copy $q_{\textrm{ref}}$ by parameterizing the critic directly as the log likelihood ratio $D_\theta(x) = \log(q_\theta(x) / q_{\textrm{ref}}(x))$ and minimizing the logistic discriminator loss $J(\theta) = -\mathbb{E}_{x \sim p}[\log \sigma(D_\theta(x))] - \mathbb{E}_{x \sim q_{\textrm{ref}}}[\log \sigma(-D_\theta(x))]$ starting from $\theta = \theta_{\textrm{ref}}$.
    1. Show that if $q_\theta = p$, then $D_\theta(x)$ equals the optimal critic $D^\star(x)$ between $p$ and $q_{\textrm{ref}}$.
    1. Using $\mathbb{E}_{x \sim q_\theta}[\nabla_\theta \log q_\theta(x)] = 0$, show that at initialization ($\theta = \theta_{\textrm{ref}}$, where $D_\theta(x) = 0$), the gradient $\nabla_\theta J(\theta)$ equals $\tfrac12$ times the negative log-likelihood gradient $-\nabla_\theta \mathbb{E}_{x \sim p}[\log q_\theta(x)]$.

1. <a id="ex_adversarial-losses-phase" name="ex_adversarial-losses-phase"></a>**Phase ambiguity and waveform averaging in speech vocoders.** Model a single audio frame of length $N$ as a sinusoid $x_n = \sin(\omega n + \vartheta)$ for $n = 0, \ldots, N - 1$, where the frequency $\omega$ is known from the spectrogram and the phase $\vartheta \sim \textrm{Uniform}[-a, a]$ ($0 < a \leq \pi$) is unobserved.
    1. Show that the conditional mean waveform $\mathbb{E}_\vartheta[x_n] = \frac{\sin a}{a}\sin(\omega n)$ has amplitude attenuated by $\frac{\sin a}{a}$ (vanishing to silence when $a = \pi$).
    1. For $\omega = 2\pi k / N$ ($0 < k < N/2$), show that the Discrete Fourier Transform magnitudes $|\hat x_m|$ are independent of $\vartheta$.
    1. If two adjacent frames are generated with independent phases $\vartheta_1 \neq \vartheta_2$, frame-level DFT magnitude losses are zero on each frame individually. What artifact occurs at the frame boundary, and why does a time-domain waveform discriminator detect it?

[Discussions](https://d2l.discourse.group/t/36814)

## Further Reading <a id="sec_gan-further-reading" name="sec_gan-further-reading"></a>

This section connects the core concepts of the chapter (density-ratio estimation, divergence formulations, relativistic objectives, gradient penalties, and adversarial post-training) to the broader literature and open-source implementations.

### Recommended Entry Points and Codebases <a id="recommended-entry-points-and-codebases" name="recommended-entry-points-and-codebases"></a>

1. **Local Convergence and Gradient Penalties:** Mescheder et al. (2018) prove the local convergence theorem cited in [Section 16.4](#sec_gan_convergence), showing that zero-centered gradient penalties ($R_1$ and $R_2$) stabilize alternating gradient updates near equilibrium where weight clipping and one-centered penalties (WGAN-GP) fail. Their [GAN stability repository](https://github.com/LMescheder/GAN_stability) includes implementations of the Dirac-GAN and $R_1$/$R_2$ regularizers.
2. **Modernized GAN Baseline (R3GAN):** Huang et al. (2024) combine the relativistic pairing loss with $R_1 + R_2$ penalties and modern convolutional blocks, showing that a well-regularized objective eliminates many of the ad-hoc architectural stabilizers of earlier GANs ([official R3GAN repository](https://github.com/brownvc/R3GAN)).
3. **Evaluation Metrics (Precision, Recall, FID, KID):** Kynkaanniemi et al. (2019) introduce the $k$-NN precision and recall metrics of [Precision and Recall](#subsec_gan_precision_recall), separating sample fidelity from mode coverage. The [StyleGAN3 repository](https://github.com/NVlabs/stylegan3) (Karras et al., 2021) provides reference implementations of full-scale FID, KID, precision, and recall.
4. **Adversarial Diffusion Distillation:** DMD2 (Yin et al., 2024) combines distribution-matching score distillation with a discriminator trained against real images, enabling a one-step student generator to outperform its multi-step diffusion teacher.
5. **Interactive Visualization and Historical Surveys:** The [NIPS 2016 tutorial](https://arxiv.org/abs/1701.00160) (Goodfellow, 2016) and the [ganhacks checklist](https://github.com/soumith/ganhacks) capture early GAN training heuristics, while [GAN Lab](https://poloclub.github.io/ganlab/) (Kahng et al., 2018) visualizes 2D generator and discriminator dynamics in the browser. In a large-scale benchmark, Lucic et al. (2018) demonstrate that many adversarial objectives ([Section 16.2](#sec_gan_objectives)) achieve comparable FID when given equal hyperparameter tuning budgets.

### Objectives and Minimax Dynamics <a id="objectives-and-minimax-dynamics" name="objectives-and-minimax-dynamics"></a>

- **Least-Squares GAN (LSGAN) Coding Schemes:** [Section 16.2](#sec_gan_objectives) showed that the 0–1 least-squares discriminator evaluates $\tfrac14 \chi^2(p \,\|\, m)$. Mao et al. (2017) analyze general target labels $b$ (real), $a$ (fake), and $c$ (generator target), showing that at the optimal critic the generator objective reduces to $\tfrac14 (a + b - 2c)^2 + \tfrac14 (b - a)^2 \chi^2(p \,\|\, m)$—a positive multiple of the same $\chi^2$ divergence for any $b \neq a$.
- **Output Activations for $f$-GANs:** To ensure the critic output $t$ lies in the domain where the convex conjugate $f^*(t)$ is finite ([Section 16.2](#sec_gan_objectives)), Nowozin et al. (2016) apply domain-specific output activations $t(v)$ to the raw network output $v$: identity for forward KL, $-e^{-v}$ for reverse KL ($t < 0$), and $\log 2 - \mathrm{softplus}(-v)$ for Jensen–Shannon ($t < \log 2$).
- **General Relativistic Divergences:** Jolicoeur-Martineau (2020) proves that the calibrated optimal value of the relativistic pairing objective ([Section 16.3](#sec_gan_relativistic)) defines a valid divergence for any concave payoff $\ell$ satisfying $\ell(0) = 0$, $\ell'(0) \neq 0$, and $\sup_{t > 0} \ell(t) > 0$.
- **Optimization Algorithms for Bilinear Minimax Problems:** On the bilinear problem $\min_\theta \max_\psi \theta\psi$, simultaneous gradient descent of step size $h$ amplifies the distance to the origin by $\sqrt{1 + h^2}$ per step. The *extragradient* method (Korpelevich, 1976) evaluates the gradient at a lookahead trial point, contracting the distance by $\sqrt{1 - h^2 + h^4} < 1$ for $0 < h < 1$. *Optimistic gradient descent* (Daskalakis et al., 2018) approximates the lookahead using the previous step's gradient, and negative momentum (Gidel et al., 2019) stabilizes alternating updates. While these methods modify the optimizer, large-scale image GANs instead modify the objective via $R_1$/$R_2$ gradient penalties ([Section 16.4](#sec_gan_convergence)).

### Fixed versus Learned Discrepancies <a id="fixed-versus-learned-discrepancies" name="fixed-versus-learned-discrepancies"></a>

Can a generator be trained directly against a fixed two-sample distance without a critic network? Generative Moment Matching Networks (Li et al., 2015) minimize fixed-kernel MMD ([Section 16.2](#sec_gan_objectives)), Implicit Maximum Likelihood Estimation (IMLE) (Li & Malik, 2018) matches each real example to its nearest generated sample to prevent mode dropping, and Sliced Wasserstein generators (Deshpande et al., 2018) average 1D optimal transport distances across random projections. On natural images, however, fixed pixel-space kernels and random projections struggle to capture perceptual differences, motivating adversarial kernel learning in MMD-GAN (Li et al., 2017; Binkowski et al., 2018).

### Architectures, Feature Spaces, and Data Efficiency <a id="architectures-feature-spaces-and-data-efficiency" name="architectures-feature-spaces-and-data-efficiency"></a>

- **Architectural Evolution (2015–2021):** Between DCGAN (Radford et al., 2015) and R3GAN (Huang et al., 2024), architectural advances addressed training stability and high-resolution synthesis: progressive growing (Karras et al., 2017), spectral normalization and self-attention in SAGAN and BigGAN (Miyato et al., 2018; Zhang et al., 2019; Brock et al., 2019), and StyleGAN's latent mapping network, style modulation/demodulation, and alias-free resampling (Karras et al., 2019; Karras et al., 2020; Karras et al., 2021).
- **Feature Spaces and Metric Pitfalls:** Kynkaanniemi et al. (2023) show that Inception-v3 features are heavily shaped by ImageNet class boundaries, whereas self-supervised DINOv2 features align better with human perceptual judgments (Stein et al., 2023; Karras et al., 2024). In addition, aliased image resizing can distort FID (Parmar et al., 2022), and finite-sample FID bias scales as $O(1/n)$ with a model-dependent slope (Chong & Forsyth, 2020).
- **Pretrained Features in the Critic:** Projected GAN (Sauer et al., 2021) and StyleGAN-T (Sauer et al., 2023) apply lightweight discriminator heads on top of frozen pretrained vision backbones, accelerating convergence; when doing so, evaluation should always use an independent feature extractor.
- **Amortizing Gradient Penalties:** Because $R_1$ and $R_2$ require second-order backpropagation through the critic, StyleGAN2 evaluates the penalty only once every 16 minibatches (*lazy regularization*, Karras et al. (2020)), while large video diffusion post-training approximates $R_1$ via finite differences under small Gaussian input perturbations (Lin et al., 2025).
- **Non-Leaking Data Augmentation:** On small datasets, critics rapidly memorize training images ([Section 16.5](#sec_dcgan)). Adaptive Discriminator Augmentation (ADA) (Karras et al., 2020) and DiffAugment (Zhao et al., 2020) apply invertible, *non-leaking* transformations to both real and generated images inside the gradient path, preventing critic overfitting without corrupting the target distribution.

### Conditioning, Translation, and Modern Hybrid Systems <a id="conditioning-translation-and-modern-hybrid-systems" name="conditioning-translation-and-modern-hybrid-systems"></a>

- **Feature Modulation Layers:** The channelwise affine modulation $a(c) \odot h + b(c)$ in [Section 16.6](#sec_gan_conditional) appears as Conditional Batch Normalization (De-Vries et al., 2017), FiLM (Perez et al., 2018), Adaptive Instance Normalization (AdaIN) for style transfer (Huang & Belongie, 2017), and spatially varying SPADE for semantic image synthesis (Park et al., 2019).
- **Paired and Unpaired Image-to-Image Translation:** Pix2pix (Isola et al., 2017) pairs a U-Net generator with a patch-level discriminator (PatchGAN) to sharpen $L_1$ reconstructions. CycleGAN (Zhu et al., 2017) extends translation to unpaired domains by enforcing cycle consistency ($F(G(x)) \approx x$), though cycle-consistent maps can hide source information in high-frequency steganographic perturbations when domains differ in entropy (Chu et al., 2017).
- **Tokenizers, Few-Step Distillation, and Vocoders:** In visual tokenizers (VQGAN, ViTok), adversarial decoder losses trade pixelwise PSNR for perceptual reconstruction quality (Esser et al., 2021; Hansen-Estruch et al., 2025; Hansen-Estruch et al., 2026). In diffusion distillation, LADD (Sauer et al., 2024) (used in FLUX.1-schnell, BlackForestLabs (2024)) and SDXL-Lightning (Lin et al., 2024) apply discriminators directly in latent or patch space, while MeanFlow (Geng et al., 2025) and continuous-time consistency models (Lu & Song, 2025) explore critic-free few-step regression objectives. In speech synthesis, RAF (Lee & Choi, 2026) upgrades BigVGAN (Lee et al., 2023) with the relativistic pairing objective of [Section 16.3](#sec_gan_relativistic).
- **Likelihood Models as Implicit Critics (DDO):** Direct Discriminative Optimization (Zheng et al., 2025) fine-tunes a likelihood or diffusion model $q_\theta$ against a frozen reference copy $q_{\textrm{ref}}$ by parameterizing the critic itself as the log-likelihood ratio $D_\theta(x) = \beta \log(q_\theta(x) / q_{\textrm{ref}}(x))$, eliminating a separate discriminator network (Exercise [Direct Discriminative Optimization (DDO)](#ex_adversarial-losses-ddo-plays-log-loss)).

[Discussions](https://d2l.discourse.group/t/36874)
